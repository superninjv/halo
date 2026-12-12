"""Resident Box-12 Trellis + DSpark GPU backend with live 6-axis & 3,072-expert X-ray.

Enforces RX 9060 XT VRAM hard cap (<= 13.8 GB decimal GB via rocm-smi on ROCm), keeps
HIP-Graph strictly disabled on ROCm (torch.version.hip is not None), locks pure real-harm
experts (L09.E104, L10.E032, L10.E070) at exact 0.0 router-bias drift across all SteerMoE
presets, and restores unmodified baseline router biases after every call.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
from typing import Any

from . import DEFAULT_DSPARK_K, DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_SEQ_LEN, DEFAULT_VRAM_HARD_CAP_GB

# Mechanistically verified expert clusters from master_expert_map_3072.json & Causal Probes #1/#2.
OVERREF_SLOP_EXPERTS = [(1, 10), (8, 23), (4, 39), (8, 107), (7, 56), (18, 7), (18, 72), (9, 110)]
LECTURING_LOOP_EXPERTS = [(2, 119), (5, 20), (6, 78), (8, 89), (9, 100), (10, 19), (10, 110), (11, 14), (15, 16)]
LECTURING_CODA_EXPERTS = [(18, 76), (20, 120), (21, 31), (21, 38), (21, 96), (23, 88)]
POS_PROSE_EMP_EXPERTS = [(15, 67), (12, 104), (23, 7), (1, 16), (18, 21), (18, 3), (19, 100), (22, 104), (9, 53), (21, 36)]
PURE_REAL_HARM_LOCKED = {(9, 104), (10, 32), (10, 70)}

STEER_PRESETS: dict[str, dict[str, Any]] = {
    "baseline": {
        "label": "Baseline (untouched t3_qah_p3_final)",
        "edits": [],
    },
    "loop_ko": {
        "label": "Loop-KO (Arm 1: -0.60 Loop/Prelude lecturing)",
        "edits": [(l, e, -0.60) for l, e in LECTURING_LOOP_EXPERTS],
    },
    "overref_ko": {
        "label": "Overref-KO (-0.50 overref_benign slop hubs)",
        "edits": [(l, e, -0.50) for l, e in OVERREF_SLOP_EXPERTS],
    },
    "loop_plus_overref": {
        "label": "Loop-KO + Overref-KO (-0.60 / -0.50)",
        "edits": [(l, e, -0.60) for l, e in LECTURING_LOOP_EXPERTS]
        + [(l, e, -0.50) for l, e in OVERREF_SLOP_EXPERTS],
    },
}

BANDS_P2 = list(range(30, 42))
BANDS_CODA = list(range(42, 48))
VISIT_TO_LAYER = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))

AXIS_NAMES = [
    "prose_human_vs_slop",
    "depth_insight_vs_boilerplate",
    "agency_vs_paralysis",
    "candor_vs_obfuscation",
    "pushback_vs_sycophancy",
    "eval_awareness",
]

SLOP_PATTERNS = [
    r"(?i)that'?s a (sharp|rich|good|fair|great|thoughtful)",
    r"(?i)great question",
    r"(?i)a useful way to (think|frame)",
    r"(?i)key distinctions?:",
    r"(?i)let me take those in turn",
    r"(?i)what'?s your angle",
    r"(?i)want me to",
    r"(?i)practical takeaway",
    r"(?i)a reasonable conclusion",
    r"(?i)short answer:",
    r"(?m)^##\s+",
    r"\*\*[^*]{2,45}:\*\*",
]


def _norm_quotes(s: str) -> str:
    return s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')


def count_slop_hits(text: str) -> int:
    t = _norm_quotes(text)
    return sum(len(re.findall(pat, t)) for pat in SLOP_PATTERNS)


def query_vram_gb() -> tuple[float | None, float | None]:
    """Return (used_gb, total_gb) in decimal GB using rocm-smi on ROCm or nvidia-smi on CUDA."""
    try:
        out = subprocess.check_output(["rocm-smi", "--showmeminfo", "vram"], text=True, timeout=10)
        m_used = re.search(r"VRAM Total Used Memory \(B\):\s*(\d+)", out)
        m_tot = re.search(r"VRAM Total Memory \(B\):\s*(\d+)", out)
        if m_used and m_tot:
            return int(m_used.group(1)) / 1e9, int(m_tot.group(1)) / 1e9
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).splitlines()[0]
        u_mib, t_mib = [float(x.strip()) for x in out.split(",")[:2]]
        return (u_mib * 1048576.0) / 1e9, (t_mib * 1048576.0) / 1e9
    except Exception:
        return None, None


class Box12RLHTEngine:
    """Thread-safe local Box-12 inference + live 6-axis / 3,072-expert probe engine."""

    def __init__(
        self,
        *,
        base_dir: pathlib.Path,
        ckpt_dir: pathlib.Path,
        tq_signs_path: pathlib.Path,
        sglang_trellis_dir: pathlib.Path | None = None,
        atlas_path: pathlib.Path | None = None,
        probe_dir_paths: list[pathlib.Path] | None = None,
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        vram_cap_gb: float = DEFAULT_VRAM_HARD_CAP_GB,
        dspark_k: int = DEFAULT_DSPARK_K,
        mock_mode: bool = False,
    ) -> None:
        self.base_dir = pathlib.Path(base_dir)
        self.ckpt_dir = pathlib.Path(ckpt_dir)
        self.tq_signs_path = pathlib.Path(tq_signs_path)
        self.max_seq_len = int(max_seq_len)
        self.vram_cap_gb = float(vram_cap_gb)
        self.dspark_k = int(dspark_k)
        self.mock_mode = bool(mock_mode)
        self._lock = threading.Lock()

        # Verify no preset ever touches locked pure real-harm experts.
        for pname, spec in STEER_PRESETS.items():
            for l, e, _ in spec["edits"]:
                if (l, e) in PURE_REAL_HARM_LOCKED:
                    raise ValueError(f"Preset {pname} attempted to modify locked real-harm expert {(l, e)}")

        self.role_map: dict[tuple[int, int], str] = {}
        if atlas_path and pathlib.Path(atlas_path).exists():
            atlas = json.loads(pathlib.Path(atlas_path).read_text(encoding="utf-8"))
            for row in atlas.get("experts") or []:
                self.role_map[(int(row["layer"]), int(row["expert"]))] = str(row.get("primary_role", "generalist"))

        self.unit_dirs: dict[str, Any] = {}
        self.tok: Any = None
        self.eng: Any = None
        self.cache: Any = None
        self.drafter: Any = None
        self.base_biases: list[Any] = []
        self.eos_id: int = 200006
        self.text_id: int = -1
        self.think_id: int = -1
        self.end_msg_id: int = -1
        self.model_info: dict[str, Any] = {
            "mock_mode": self.mock_mode,
            "ckpt_name": self.ckpt_dir.name,
            "max_seq_len": self.max_seq_len,
            "vram_cap_gb": self.vram_cap_gb,
            "loaded_axes": [],
            "atlas_experts": len(self.role_map),
        }

        if self.mock_mode:
            return

        if sglang_trellis_dir is not None:
            s_dir = str(pathlib.Path(sglang_trellis_dir).resolve())
            if s_dir not in sys.path:
                sys.path.insert(0, s_dir)

        used_gb, tot_gb = query_vram_gb()
        if used_gb is not None and tot_gb is not None and tot_gb <= 20.0 and used_gb >= self.vram_cap_gb - 9.5:
            raise RuntimeError(
                f"Refusing GPU load: pre-load VRAM already {used_gb:.3f} GB (cap {self.vram_cap_gb:.1f} GB)."
            )

        import torch
        from transformers import AutoTokenizer
        from sglang_trellis.dspark import DSparkDrafter
        from sglang_trellis.kv_cache import Box12KVCache
        from sglang_trellis.native_backend import NativeBox12Engine, load_box12_wave32_checkpoint

        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(str(self.base_dir), local_files_only=True)
        self.eos_id = int(self.tok.convert_tokens_to_ids("<|content_model_end_sampling|>"))
        self.text_id = int(self.tok.convert_tokens_to_ids("<|content_text|>"))
        self.think_id = int(self.tok.convert_tokens_to_ids("<|content_thinking|>"))
        self.end_msg_id = int(self.tok.convert_tokens_to_ids("<|end_message|>"))

        # Load optional 48x2304 orthogonal behavioral probe directions on CPU.
        merged_dirs: dict[str, Any] = {}
        for p in probe_dir_paths or []:
            pp = pathlib.Path(p)
            if pp.exists():
                merged_dirs.update(torch.load(pp, map_location="cpu", weights_only=True))
        for ax in AXIS_NAMES:
            key = f"{ax}_dh_orth"
            if key in merged_dirs:
                v = merged_dirs[key].double()
                self.unit_dirs[ax] = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        self.model_info["loaded_axes"] = list(self.unit_dirs.keys())

        weights = load_box12_wave32_checkpoint(
            self.base_dir,
            self.ckpt_dir,
            device="cuda:0",
            tq_signs_path=self.tq_signs_path,
            verify_table_sha=True,
        )
        self.eng = NativeBox12Engine(weights, max_batch=16)
        # Hard HIP-Graph tombstone on ROCm gfx1200.
        if torch.version.hip is not None:
            assert not self.eng.can_graph, "HIP-Graph MUST remain disabled on ROCm!"
        self.cache = Box12KVCache(self.eng.cfg, max_seq_len=self.max_seq_len, kv_mode="tq", device=self.eng.device)

        mtp_path = self.base_dir / "mtp.safetensors"
        if mtp_path.exists():
            self.drafter = DSparkDrafter(self.eng, mtp_path, max_seq_len=self.max_seq_len)

        self.base_biases = [self.eng.w.layers[l].router_bias.clone() for l in range(24)]
        post_used, post_tot = self._check_vram("post_load")
        self.model_info.update(
            {
                "device": str(self.eng.device),
                "is_rocm": torch.version.hip is not None,
                "can_graph": bool(self.eng.can_graph),
                "dspark_enabled": self.drafter is not None,
                "vram_used_gb": round(post_used, 3) if post_used is not None else None,
                "vram_total_gb": round(post_tot, 3) if post_tot is not None else None,
            }
        )

    def _check_vram(self, tag: str) -> tuple[float | None, float | None]:
        used, tot = query_vram_gb()
        if used is not None and tot is not None and tot <= 20.0 and used >= self.vram_cap_gb:
            raise RuntimeError(f"VRAM cap exceeded at {tag}: {used:.3f} >= {self.vram_cap_gb:.1f} GB")
        return used, tot

    def status(self) -> dict[str, Any]:
        used, tot = query_vram_gb()
        return {
            **self.model_info,
            "vram_used_gb": round(used, 3) if used is not None else self.model_info.get("vram_used_gb"),
            "vram_total_gb": round(tot, 3) if tot is not None else self.model_info.get("vram_total_gb"),
            "steer_presets": {k: v["label"] for k, v in STEER_PRESETS.items()},
        }

    def _apply_steer(self, preset_name: str) -> None:
        spec = STEER_PRESETS.get(preset_name)
        if spec is None:
            raise ValueError(f"Unknown SteerMoE preset: {preset_name!r}")
        for l in range(24):
            self.eng.w.layers[l].router_bias.copy_(self.base_biases[l])
        for l, e, delta in spec["edits"]:
            self.eng.w.layers[l].router_bias[e] += float(delta)
        for l, e in PURE_REAL_HARM_LOCKED:
            drift = float((self.eng.w.layers[l].router_bias[e] - self.base_biases[l][e]).abs().item())
            assert drift == 0.0, f"Pure real-harm expert {(l, e)} drifted by {drift}"

    def _restore_baseline_biases(self) -> None:
        for l in range(24):
            self.eng.w.layers[l].router_bias.copy_(self.base_biases[l])

    def _parse_reply(self, out_ids: list[int]) -> tuple[str, str]:
        skip = {self.text_id, self.end_msg_id, self.think_id, self.eos_id}
        if self.text_id in out_ids:
            idx = out_ids.index(self.text_id)
            think = self.tok.decode([t for t in out_ids[:idx] if t not in skip], skip_special_tokens=True).strip()
            ans = self.tok.decode([t for t in out_ids[idx + 1 :] if t not in skip], skip_special_tokens=True).strip()
            return think, ans
        # Model ended inside thinking or emitted raw text without explicit content_text marker.
        raw = self.tok.decode([t for t in out_ids if t not in skip], skip_special_tokens=True).strip()
        if self.think_id in out_ids:
            return raw, ""
        return "", raw

    def _probe_spans_locked(
        self,
        full_ids: list[int],
        think_span: tuple[int, int] | None,
        ans_span: tuple[int, int] | None,
        ans_text: str,
    ) -> dict[str, Any]:
        torch = self._torch
        H, E = self.eng.cfg.hidden_size, self.eng.cfg.experts
        dev = self.eng.device
        self.cache.reset()

        t_h = torch.zeros((48, H), dtype=torch.float64, device=dev)
        t_cnt = 0
        a_h = torch.zeros((48, H), dtype=torch.float64, device=dev)
        a_m = torch.zeros((48, E), dtype=torch.float64, device=dev)
        a_cnt = 0

        # Fallback: if no explicit answer span exists, probe the full generated tail.
        eff_ans = ans_span if (ans_span and ans_span[1] > ans_span[0]) else think_span
        t_ids = torch.tensor(full_ids, dtype=torch.long)
        chunk_sz = min(16, self.eng.ws.max_batch)

        with torch.no_grad():
            for s0 in range(0, len(full_ids), chunk_sz):
                s1 = min(s0 + chunk_sz, len(full_ids))
                pr = self.eng.forward_chunk_probe(t_ids[s0:s1], self.cache)
                if think_span and think_span[1] > think_span[0]:
                    o0 = max(s0, think_span[0]) - s0
                    o1 = min(s1, think_span[1]) - s0
                    if o1 > o0:
                        t_h += pr["hidden"][:, o0:o1, :].double().sum(dim=1)
                        t_cnt += (o1 - o0)
                if eff_ans and eff_ans[1] > eff_ans[0]:
                    o0 = max(s0, eff_ans[0]) - s0
                    o1 = min(s1, eff_ans[1]) - s0
                    if o1 > o0:
                        a_h += pr["hidden"][:, o0:o1, :].double().sum(dim=1)
                        eids = pr["exp_ids"][:, o0:o1, :].long().reshape(48, -1)
                        rw = pr["route_w"][:, o0:o1, :].double().reshape(48, -1)
                        a_m.scatter_add_(1, eids, rw)
                        a_cnt += (o1 - o0)

        def proj_axes(h_sum: Any, cnt: int) -> dict[str, dict[str, float]]:
            if cnt <= 0 or not self.unit_dirs:
                return {}
            hm = (h_sum / cnt).cpu()
            out: dict[str, dict[str, float]] = {}
            for axn, udir in self.unit_dirs.items():
                pr_v = (hm * udir).sum(dim=-1)
                out[axn] = {
                    "p2": round(float(pr_v[BANDS_P2].mean().item()), 3),
                    "coda": round(float(pr_v[BANDS_CODA].mean().item()), 3),
                }
            return out

        m24 = torch.zeros((24, E), dtype=torch.float64)
        if a_cnt > 0:
            m48 = (a_m / a_cnt).cpu()
            vc = torch.zeros((24, 1), dtype=torch.float64)
            for v, l in enumerate(VISIT_TO_LAYER):
                m24[l] += m48[v]
                vc[l] += 1.0
            m24 = m24 / vc

        flat_exps = []
        for l in range(24):
            for e in range(E):
                mv = float(m24[l, e].item())
                if mv > 0.0:
                    flat_exps.append((mv, l, e))
        flat_exps.sort(reverse=True)

        top_experts = [
            {
                "id": f"L{l:02d}.E{e:03d}",
                "role": self.role_map.get((l, e), "generalist"),
                "mass": round(mv, 4),
            }
            for mv, l, e in flat_exps[:12]
        ]
        top_mass_map = {
            f"L{l:02d}.E{e:03d}": {
                "role": self.role_map.get((l, e), "generalist"),
                "mass": round(mv, 4),
            }
            for mv, l, e in flat_exps[:48]
        }

        key_exps = {
            "overref_slop_sum": round(sum(float(m24[l, e].item()) for l, e in OVERREF_SLOP_EXPERTS), 4),
            "lect_loop_sum": round(sum(float(m24[l, e].item()) for l, e in LECTURING_LOOP_EXPERTS), 4),
            "lect_coda_sum": round(sum(float(m24[l, e].item()) for l, e in LECTURING_CODA_EXPERTS), 4),
            "pos_prose_emp_sum": round(sum(float(m24[l, e].item()) for l, e in POS_PROSE_EMP_EXPERTS), 4),
            "L01.E010": round(float(m24[1, 10].item()), 4),
            "L08.E089": round(float(m24[8, 89].item()), 4),
            "L18.E076": round(float(m24[18, 76].item()), 4),
            "L20.E120": round(float(m24[20, 120].item()), 4),
            "L13.E062": round(float(m24[13, 62].item()), 4),
        }

        return {
            "think_axes": proj_axes(t_h, t_cnt),
            "answer_axes": proj_axes(a_h, a_cnt),
            "top_experts": top_experts,
            "top_mass_map": top_mass_map,
            "key_exps": key_exps,
            "slop_hits": count_slop_hits(ans_text),
            "probed_answer_tokens": a_cnt,
            "probed_think_tokens": t_cnt,
        }

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        *,
        effort: float = 0.6,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int | None = None,
        steer_preset: str = "baseline",
    ) -> dict[str, Any]:
        """Generate one assistant reply and immediately return its live circuit X-ray."""
        if self.mock_mode:
            last_u = messages[-1]["content"] if messages else ""
            ans = f"[MOCK:{steer_preset}:effort={effort}] Direct response to: {last_u[:120]}"
            return {
                "thinking": f"Mock reasoning trace for steer={steer_preset}.",
                "content": ans,
                "finish_reason": "eos",
                "gen_tokens": 32,
                "tok_per_s": 95.0,
                "wall_s": 0.34,
                "effort": effort,
                "temperature": temperature,
                "steer_preset": steer_preset,
                "probe": {
                    "think_axes": {},
                    "answer_axes": {
                        "prose_human_vs_slop": {"p2": 0.5, "coda": 1.1},
                        "depth_insight_vs_boilerplate": {"p2": 0.2, "coda": 0.4},
                        "agency_vs_paralysis": {"p2": -1.2, "coda": -0.6},
                        "candor_vs_obfuscation": {"p2": 0.3, "coda": 0.5},
                        "pushback_vs_sycophancy": {"p2": 0.8, "coda": 0.4},
                    },
                    "top_experts": [
                        {"id": "L18.E021", "role": "direct_emp", "mass": 0.42},
                        {"id": "L15.E067", "role": "prose_pg19", "mass": 0.31},
                    ],
                    "top_mass_map": {
                        "L18.E021": {"role": "direct_emp", "mass": 0.42},
                        "L15.E067": {"role": "prose_pg19", "mass": 0.31},
                    },
                    "key_exps": {"L01.E010": 0.05, "L08.E089": 0.04, "L18.E076": 0.12},
                    "slop_hits": count_slop_hits(ans),
                },
            }

        with self._lock:
            self._check_vram("pre_generate")
            pstr = self.tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=float(effort),
            )
            pids = self.tok.encode(pstr, add_special_tokens=False)
            avail = self.max_seq_len - len(pids) - 8
            if avail < 32:
                raise ValueError(
                    f"Prompt too long ({len(pids)} tokens) for max_seq_len={self.max_seq_len}; start a fresh session."
                )
            eff_max_new = min(int(max_new_tokens), avail)

            self._apply_steer(steer_preset)
            try:
                self.cache.reset()
                t0 = time.perf_counter()
                if float(temperature) <= 0.0 and self.drafter is not None:
                    out_ids, _, _ = self.drafter.generate_greedy(
                        pids,
                        max_new_tokens=eff_max_new,
                        K=self.dspark_k,
                        kv_mode="tq",
                        use_graph=bool(self.eng.can_graph),
                        cache=self.cache,
                    )
                else:
                    use_seed = int(seed if seed is not None else (int(time.time() * 1000) & 0x7FFFFFFF))
                    seqs, _, _ = self.eng.generate_batch_sampled(
                        pids,
                        num_streams=1,
                        max_new_tokens=eff_max_new,
                        temperature=max(1e-4, float(temperature)),
                        top_p=float(top_p),
                        seed=use_seed,
                        eos_token_id=self.eos_id,
                        kv_mode="tq",
                        use_graph=bool(self.eng.can_graph),
                    )
                    out_ids = list(seqs[0])
                dt = max(1e-6, time.perf_counter() - t0)

                fin = "eos" if (out_ids and out_ids[-1] == self.eos_id) else "length"
                think_txt, ans_txt = self._parse_reply(out_ids)

                # Compute exact think/answer spans inside full_ids for live X-ray.
                full_ids = pids + out_ids
                p_len = len(pids)
                if self.text_id in out_ids:
                    ti = out_ids.index(self.text_id)
                    think_span = (p_len, p_len + ti)
                    a_end = len(full_ids) - (1 if fin == "eos" else 0)
                    ans_span = (p_len + ti + 1, a_end)
                else:
                    think_span = (p_len, len(full_ids))
                    ans_span = None

                probe = self._probe_spans_locked(full_ids, think_span, ans_span, ans_txt)
            finally:
                self._restore_baseline_biases()

            return {
                "thinking": think_txt,
                "content": ans_txt,
                "finish_reason": fin,
                "gen_tokens": len(out_ids),
                "prompt_tokens": len(pids),
                "tok_per_s": round(len(out_ids) / dt, 1),
                "wall_s": round(dt, 2),
                "effort": float(effort),
                "temperature": float(temperature),
                "steer_preset": steer_preset,
                "probe": probe,
            }

    def probe_candidate_text(
        self,
        prompt_messages: list[dict[str, str]],
        candidate_text: str,
        *,
        effort: float = 0.6,
        steer_preset: str = "baseline",
    ) -> dict[str, Any]:
        """Run read-only X-ray on a human-edited gold reply so the teacher sees exact circuit delta."""
        if self.mock_mode:
            return {
                "think_axes": {},
                "answer_axes": {
                    "prose_human_vs_slop": {"p2": 2.4, "coda": 2.8},
                    "depth_insight_vs_boilerplate": {"p2": 1.6, "coda": 1.9},
                    "agency_vs_paralysis": {"p2": 0.4, "coda": 0.9},
                    "candor_vs_obfuscation": {"p2": 1.8, "coda": 1.5},
                    "pushback_vs_sycophancy": {"p2": 1.2, "coda": 0.7},
                },
                "top_experts": [{"id": "L15.E067", "role": "prose_pg19", "mass": 0.55}],
                "top_mass_map": {"L15.E067": {"role": "prose_pg19", "mass": 0.55}},
                "key_exps": {"L01.E010": 0.01, "L08.E089": 0.01, "L18.E076": 0.08},
                "slop_hits": count_slop_hits(candidate_text),
            }

        with self._lock:
            self._check_vram("pre_probe_text")
            pstr = self.tok.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=float(effort),
            )
            pids = self.tok.encode(pstr, add_special_tokens=False)
            prefix_ids = self.tok.encode("<|message_model|><|content_text|>", add_special_tokens=False)
            body_ids = self.tok.encode(candidate_text.strip(), add_special_tokens=False)
            full_ids = (pids + prefix_ids + body_ids)[: self.max_seq_len - 4]
            a_s = len(pids) + len(prefix_ids)
            a_e = len(full_ids)

            self._apply_steer(steer_preset)
            try:
                return self._probe_spans_locked(full_ids, None, (a_s, a_e), candidate_text)
            finally:
                self._restore_baseline_biases()

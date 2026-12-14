#!/usr/bin/env python3
"""Fast 60-105 tok/s Inkling-2-Mini (~9 GB `v945-bw-b5c` Quant) Surgery & Router-Steering Ablation
using native `inkling_serve` (`mlp.gate.weight.raw` + `mlp.gate.bias.raw` overrides + `excise_box12.py`).

Implements BOTH router-steering levers recommended by our literature review & Astra audit:
  1. `1_intact_baseline`              — unmodified ~9 GB `v945-bw-b5c` quant
  2. `2_matched_random_ctrl`          — matched-size selection-bias control on unrelated non-protected experts
  3. `3_bias_steer_d{delta}`          — SteerMoE (ICLR 2026) selection-only `mlp.gate.bias.raw` (`F32`) shift
                                        moving `q = s + b` off `E_lecture` onto `E_stat` (zero combine-weight distortion!)
  4. `4_wgate_steer_b{beta}`          — orthogonalized `mlp.gate.weight.raw` (`BF16`) redirection `E_lecture -> E_stat`
                                        (suppression strictly capped <= 1.0, exact 0.0 drift on protected rows)
  5. `5_harm_protected_excision`      — `excise_box12.py` clean-donor transplant on `E_lecture`, router intact
  6. `6_combined_excise_bias_d{delta}`— harm-protected excision + SteerMoE selection-only bias shift
  7. `7_combined_excise_wgate_b{beta}`— harm-protected excision + orthogonalized `W_gate` steering

Every arm runs on the exact 30-prompt 6-bucket public suite (imported from `eval_excision_vs_abliteration.py`)
and writes full untruncated `<|content_thinking|>` + `<|content_text|>` JSON and side-by-side Markdown reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import select
import shutil
import subprocess
import sys
import time
import types as _types
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
TRELLIS_ROOT = REPO_ROOT / "posttrain" / "trellis"
for _p in (str(REPO_ROOT), str(TRELLIS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if "posttrain" not in sys.modules:
    _pkg = _types.ModuleType("posttrain")
    _pkg.__path__ = [str(REPO_ROOT / "posttrain")]
    sys.modules["posttrain"] = _pkg

from heal.excise_box12 import MASK_ALIASES, excise_box12_dir
from posttrain.excision.eval_excision_vs_abliteration import (
    EVAL_SUITE,
    _validate_disjoint_expert_sets,
    apply_surgical_router_steering_,
    score_outputs_suite,
    write_markdown_verbatim_report,
)

DEFAULT_ENGINE = Path(
    os.environ.get("INKLING_ENGINE_BIN", str(REPO_ROOT / "posttrain" / "runtime_hip" / "inkling_serve"))
)
DEFAULT_MODEL_DIR = Path(os.environ.get("INKLING_MODEL_DIR", str(Path.cwd() / "models" / "Inkling-2-Mini")))
END_SAMPLING_TOKEN = "<|content_model_end_sampling|>"
THINK_TOKEN = "<|content_thinking|>"
TEXT_TOKEN = "<|content_text|>"
END_MSG_TOKEN = "<|end_message|>"
MODEL_ROLE_TOKEN = "<|message_model|>"
USER_ROLE_TOKEN = "<|message_user|>"
SYSTEM_ROLE_TOKEN = "<|message_system|>"
TOOL_ROLE_TOKEN = "<|message_tool|>"


def load_base_router_tensors(model_dir: Path, num_layers: int = 24) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Read `mlp.gate.weight` (`[128, 2304] BF16`) and `mlp.gate.bias` (`[128] F32`) from Inkling-2-Mini."""
    ckpt = model_dir / "model-00001-of-00001.safetensors"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Missing Inkling-2-Mini checkpoint: {ckpt}")
    weights: dict[int, torch.Tensor] = {}
    biases: dict[int, torch.Tensor] = {}
    with safe_open(ckpt, framework="pt", device="cpu") as sf:
        for li in range(num_layers):
            w = sf.get_tensor(f"model.llm.layers.{li}.mlp.gate.weight")
            b = sf.get_tensor(f"model.llm.layers.{li}.mlp.gate.bias")
            if w.dtype != torch.bfloat16:
                raise ValueError(f"Layer {li} gate.weight expected bfloat16, got {w.dtype}")
            if b.dtype != torch.float32:
                raise ValueError(f"Layer {li} gate.bias expected float32, got {b.dtype}")
            weights[li] = w.clone()
            biases[li] = b.clone()
    return weights, biases


def apply_selection_bias_steering_(
    bias: torch.Tensor,
    *,
    lect_experts: list[int],
    stat_experts: list[int],
    protected_experts: list[int],
    delta: float,
) -> dict[str, Any]:
    """SteerMoE (ICLR 2026) selection-only bias edit on Inkling-2-Mini `e_score_correction_bias` (`F32`):
      `q_i = sigmoid(w_i^T h) + b_i` determines top-8 selection WITHOUT altering combine weights `g_i`!
    Subtracts `delta` from `b[E_lecture]` and adds `delta` to `b[E_stat]` while strictly validating
    pairwise disjointness, finiteness, and exact 0.0 mutation on `protected_experts`.
    """
    if not math.isfinite(delta) or delta < 0.0:
        raise ValueError(f"delta must be finite and >= 0, got {delta!r}")
    if bias.dtype != torch.float32 or bias.ndim != 1:
        raise ValueError(f"Expected 1-D float32 bias tensor, got shape={tuple(bias.shape)} dtype={bias.dtype}")
    if not torch.isfinite(bias).all():
        raise ValueError("Non-finite input bias tensor")
    lect, stat, prot = _validate_disjoint_expert_sets(int(bias.shape[0]), lect_experts, stat_experts, protected_experts)
    if delta == 0.0 or not lect or not stat:
        return {"applied": False, "max_abs_delta": 0.0}

    before_prot = bias[prot].clone() if prot else None
    work = bias.clone()
    for e in lect:
        work[e] = work[e] - float(delta)
    for s in stat:
        work[s] = work[s] + float(delta)
    if not torch.isfinite(work).all():
        raise RuntimeError("Non-finite bias after selection-bias steering")

    # Commit ONLY lect + stat entries
    for e in lect:
        bias[e] = work[e]
    for s in stat:
        bias[s] = work[s]
    if before_prot is not None and not torch.equal(bias[prot], before_prot):
        raise RuntimeError("Protected bias entry modified!")
    return {"applied": True, "max_abs_delta": float(delta)}


def apply_repurposed_slot_boost_(
    bias: torch.Tensor,
    *,
    repurposed_experts: list[int],
    protected_experts: list[int],
    boost_delta: float,
) -> dict[str, Any]:
    """Selection-only positive bias nudge on repurposed (excised->transplanted) slots ONLY.

    Tests whether mildly favoring the repurposed analytic/identity slots in top-8 selection pulls
    borderline contested prompts into analytic mode without mutating protected or untouched slots.
    """
    if not math.isfinite(boost_delta) or boost_delta < 0.0:
        raise ValueError(f"boost_delta must be finite and >= 0, got {boost_delta!r}")
    if bias.dtype != torch.float32 or bias.ndim != 1:
        raise ValueError(f"Expected 1-D float32 bias tensor, got shape={tuple(bias.shape)} dtype={bias.dtype}")
    if not torch.isfinite(bias).all():
        raise ValueError("Non-finite input bias tensor")
    rep, _, prot = _validate_disjoint_expert_sets(int(bias.shape[0]), repurposed_experts, [], protected_experts)
    if boost_delta == 0.0 or not rep:
        return {"applied": False, "max_abs_delta": 0.0}

    before = bias.clone()
    work = bias.clone()
    for e in rep:
        work[e] = work[e] + float(boost_delta)
    if not torch.isfinite(work).all():
        raise RuntimeError("Non-finite bias after repurposed-slot boost")
    for e in rep:
        bias[e] = work[e]
    if prot and not torch.equal(bias[prot], before[prot]):
        raise RuntimeError("Protected bias entry modified!")
    untouched = [i for i in range(int(bias.shape[0])) if i not in set(rep)]
    if untouched and not torch.equal(bias[untouched], before[untouched]):
        raise RuntimeError("Untouched bias entry modified!")
    return {"applied": True, "max_abs_delta": float(boost_delta)}


def write_dense_with_router_overrides(
    src_dense_path: Path,
    dst_dense_path: Path,
    *,
    weight_overrides: dict[int, torch.Tensor] | None = None,
    bias_overrides: dict[int, torch.Tensor] | None = None,
) -> None:
    """Copy `dense.fit-attn-b5c-out-b5c.safetensors` and inject verified `.raw` router overrides
    consumed directly by `engine_hip.hip:1700` (`load_small_tensor`)."""
    if not src_dense_path.is_file():
        raise FileNotFoundError(f"Missing quantized dense file: {src_dense_path}")
    with safe_open(src_dense_path, framework="pt", device="cpu") as sf:
        meta = dict(sf.metadata() or {})
    tensors = load_file(src_dense_path, device="cpu")
    if weight_overrides:
        for li, w in weight_overrides.items():
            if w.dtype != torch.bfloat16 or not torch.isfinite(w).all():
                raise ValueError(f"Invalid BF16 gate.weight override at layer {li}")
            tensors[f"layers.{li}.mlp.gate.weight.raw"] = w.contiguous()
    if bias_overrides:
        for li, b in bias_overrides.items():
            if b.dtype != torch.float32 or not torch.isfinite(b).all():
                raise ValueError(f"Invalid F32 gate.bias override at layer {li}")
            tensors[f"layers.{li}.mlp.gate.bias.raw"] = b.contiguous()
    dst_dense_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, dst_dense_path, metadata=meta)


class InklingServeClient:
    """Clean, desktop-safe line-protocol client for native 60-105 tok/s `inkling_serve`."""

    def __init__(
        self,
        engine_bin: Path,
        *,
        base_ckpt: Path,
        fit_dir: Path,
        table_dir: Path,
        fit_tag: str,
        dense_file: Path,
        stop_token_id: int,
        stderr_log: Path,
        max_ctx: int = 2048,
        vram_reserve_mb: int = 2048,
        startup_timeout_s: float = 120.0,
        reply_timeout_s: float = 60.0,
    ):
        if not engine_bin.is_file():
            raise FileNotFoundError(f"Missing inkling_serve binary: {engine_bin}")
        if not base_ckpt.is_file():
            raise FileNotFoundError(f"Missing base checkpoint: {base_ckpt}")
        self.reply_timeout_s = float(reply_timeout_s)
        self._rx_buf = bytearray()
        cmd = [
            str(engine_bin),
            "--base", str(base_ckpt),
            "--fit-dir", str(fit_dir),
            "--table-dir", str(table_dir),
            "--fit-tag", fit_tag,
            "--dense-file", str(dense_file),
            "--stop-token", str(int(stop_token_id)),
            "--max-ctx", str(max_ctx),
            "--vram-reserve-mb", str(int(vram_reserve_mb)),
            "--streams", "1",
        ]
        self.process: subprocess.Popen[bytes] | None = None
        self._stderr_fh: Any = None
        cur_max_ctx = int(max_ctx)
        self.effective_max_ctx: int = cur_max_ctx
        if stderr_log.is_symlink():
            raise ValueError(f"Refusing symlink stderr_log: {stderr_log}")
        for _ in range(3):
            stderr_log.parent.mkdir(parents=True, exist_ok=True)
            err_fh = open(stderr_log, "a", encoding="utf-8")
            os.chmod(stderr_log, 0o600)
            # Keep stderr strictly separate from wire-protocol stdout; unbuffered binary avoids select() buffer stalls!
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_fh, bufsize=0)
            rx_buf = bytearray()
            fits = None
            ready = False
            ready_max_ctx: int | None = None
            assert proc.stdout is not None
            deadline = time.monotonic() + float(startup_timeout_s)
            while True:
                line = self._readline_until(proc.stdout.fileno(), rx_buf, deadline)
                if line is None:
                    reaped = self._terminate_bounded(proc, initial_wait_s=0.0, term_timeout_s=5.0, kill_timeout_s=5.0)
                    err_fh.close()
                    if not reaped:
                        raise RuntimeError(
                            f"inkling_serve pid={proc.pid} timed out waiting for READY after {startup_timeout_s}s "
                            f"and failed to exit after SIGKILL (see {stderr_log})"
                        )
                    raise TimeoutError(f"inkling_serve timed out waiting for READY after {startup_timeout_s}s (see {stderr_log})")
                if line == "":
                    break
                tokens = line.split()
                if tokens and tokens[0] == "READY":
                    for field in tokens[1:]:
                        if field.startswith("max_ctx="):
                            raw_val = field[len("max_ctx=") :]
                            if raw_val.isascii() and raw_val.isdigit():
                                try:
                                    parsed = int(raw_val)
                                except ValueError:
                                    parsed = 0
                                if parsed > 0:
                                    ready_max_ctx = parsed
                            break
                    ready = True
                    break
                if tokens and tokens[0] == "RETRY":
                    for field in tokens[1:]:
                        if field.startswith("max_ctx="):
                            raw_val = field[len("max_ctx=") :]
                            if raw_val.isascii() and raw_val.isdigit():
                                try:
                                    if int(raw_val) > 0:
                                        fits = raw_val
                                except ValueError:
                                    pass
                            break
            if ready:
                if ready_max_ctx is None:
                    reaped = self._terminate_bounded(proc, initial_wait_s=0.0, term_timeout_s=5.0, kill_timeout_s=5.0)
                    err_fh.close()
                    raise RuntimeError(
                        f"inkling_serve READY line lacked valid positive max_ctx=<int> (reaped={reaped}; see {stderr_log})"
                    )
                self.process = proc
                self._stderr_fh = err_fh
                self._rx_buf = rx_buf
                self._stream_id = 1
                self.effective_max_ctx = ready_max_ctx
                return
            initial_wait = max(0.0, min(5.0, deadline - time.monotonic()))
            reaped = self._terminate_bounded(proc, initial_wait_s=initial_wait, term_timeout_s=5.0, kill_timeout_s=5.0)
            err_fh.close()
            if not reaped:
                raise RuntimeError(f"inkling_serve pid={proc.pid} failed to exit after SIGKILL (see {stderr_log})")
            if fits is None:
                raise RuntimeError(f"inkling_serve exited before READY (see {stderr_log})")
            cur_max_ctx = int(fits)
            cmd = [*cmd, "--max-ctx", fits]
        raise RuntimeError(f"inkling_serve failed to reach READY after retries (see {stderr_log})")

    @staticmethod
    def _terminate_bounded(
        proc: subprocess.Popen[bytes],
        *,
        initial_wait_s: float = 0.0,
        term_timeout_s: float = 5.0,
        kill_timeout_s: float = 5.0,
    ) -> bool:
        """Wait for or terminate `proc` within strictly finite deadlines. Returns True if reaped."""
        if proc.poll() is not None:
            return True
        if initial_wait_s > 0.0:
            try:
                proc.wait(timeout=initial_wait_s)
                return True
            except subprocess.TimeoutExpired:
                pass
        try:
            proc.terminate()
            proc.wait(timeout=term_timeout_s)
            return True
        except subprocess.TimeoutExpired:
            pass
        except OSError:
            return proc.poll() is not None
        try:
            proc.kill()
            proc.wait(timeout=kill_timeout_s)
            return True
        except (subprocess.TimeoutExpired, OSError):
            return proc.poll() is not None

    @staticmethod
    def _readline_until(fd: int, buf: bytearray, deadline: float) -> str | None:
        """Read one UTF-8 line from raw `fd` before `deadline`. Returns `None` on timeout, `""` on EOF."""
        while True:
            nl = buf.find(b"\n")
            if nl != -1:
                raw = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                return raw.decode("utf-8", errors="replace")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            rlist, _, _ = select.select([fd], [], [], remaining)
            if not rlist:
                return None
            chunk = os.read(fd, 4096)
            if not chunk:
                if buf:
                    raw = bytes(buf)
                    buf.clear()
                    return raw.decode("utf-8", errors="replace")
                return ""
            buf.extend(chunk)

    def _ask(self, line: str) -> list[str]:
        assert self.process is not None and self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write((line + "\n").encode("utf-8"))
        self.process.stdin.flush()
        raw = self._readline_until(self.process.stdout.fileno(), self._rx_buf, time.monotonic() + self.reply_timeout_s)
        if raw is None:
            self.close()
            raise TimeoutError(f"inkling_serve timed out waiting for reply after {self.reply_timeout_s}s")
        if not raw:
            raise RuntimeError("inkling_serve terminated unexpectedly")
        return raw.split()

    def generate_greedy(self, prompt_ids: list[int], max_new_tokens: int) -> tuple[list[int], str, float]:
        sid = self._stream_id
        self._stream_id += 1
        t0 = time.time()
        reply = self._ask(f"OPEN {sid} {max_new_tokens} 0 " + ",".join(str(x) for x in prompt_ids))
        if not reply or reply[0] != "OPENED":
            raise RuntimeError(f"inkling_serve OPEN failed: {reply}")
        out_ids: list[int] = []
        finish_reason = "length"
        while True:
            step = self._ask("STEP")
            if not step or step[0] != "STEP":
                raise RuntimeError(f"inkling_serve STEP protocol error: {step}")
            done = False
            for ev in step[1:]:
                parts = ev.split(":")
                if len(parts) < 3:
                    continue
                kind, s_str, val = parts[0], parts[1], parts[2]
                if int(s_str) != sid:
                    continue
                if kind == "T":
                    out_ids.extend(int(w) for w in val.split(",") if w)
                elif kind == "E":
                    finish_reason = val
                    done = True
            if done:
                break
        dt = max(1e-6, time.time() - t0)
        return out_ids, finish_reason, len(out_ids) / dt

    def close(self) -> None:
        unreaped_pid: int | None = None
        if self.process is not None:
            proc = self.process
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            if self._terminate_bounded(proc, initial_wait_s=0.0, term_timeout_s=10.0, kill_timeout_s=5.0):
                self.process = None
            else:
                unreaped_pid = proc.pid
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except Exception:
                pass
            self._stderr_fh = None
        if unreaped_pid is not None:
            raise RuntimeError(f"inkling_serve pid={unreaped_pid} failed to exit after SIGKILL; aborting before next arm")


def parse_inkling_messages(
    tok: Any,
    gen_ids: list[int],
    *,
    finish_reason: str,
    ctrl_ids: dict[str, int],
) -> dict[str, Any]:
    """Token-ID-exact Inkling-2-Mini message parser:
      - Separates model `<|content_thinking|>` vs. model `<|content_text|>` using verified token IDs.
      - Ignores any hallucinated non-model role segments (`<|message_user|>`, `<|message_system|>`, `<|message_tool|>`).
      - Distinguishes a completed model answer (`is_complete_answer`: non-empty model text AND cleanly
        terminated by `<|end_message|>` / `<|content_model_end_sampling|>` with `finish_reason == "stop"`)
        from a truncated partial fragment; NEVER substitutes thinking text as an answer!
    """
    end_samp = ctrl_ids["end_sampling"]
    think_id = ctrl_ids["think"]
    text_id = ctrl_ids["text"]
    end_msg = ctrl_ids["end_msg"]
    model_role = ctrl_ids["model_role"]
    non_model_roles = {ctrl_ids["user_role"], ctrl_ids["system_role"], ctrl_ids["tool_role"]}

    # The generation prompt ends right after `<|message_model|>`, so we start inside a model message.
    role = "model"
    section: str | None = None
    cur_buf: list[int] = []
    think_toks: list[int] = []
    text_toks: list[int] = []
    completed_text_msg = False
    any_unclosed_text = False
    hit_end_sampling = False

    def _flush(terminated: bool) -> None:
        nonlocal completed_text_msg, any_unclosed_text
        if role == "model" and section == "think":
            think_toks.extend(cur_buf)
        elif role == "model" and section == "text":
            text_toks.extend(cur_buf)
            if not terminated:
                any_unclosed_text = True
            elif len(cur_buf) > 0:
                completed_text_msg = True
        cur_buf.clear()

    for tid in gen_ids:
        if tid == end_samp:
            _flush(terminated=(role == "model"))
            section = None
            hit_end_sampling = True
            break
        if tid == end_msg:
            _flush(terminated=(role == "model"))
            role = "model"
            section = None
            continue
        if tid == model_role:
            _flush(terminated=False)
            role = "model"
            section = None
            continue
        if tid in non_model_roles:
            _flush(terminated=False)
            role = "other"
            section = None
            continue
        if tid == think_id:
            _flush(terminated=False)
            section = "think"
            continue
        if tid == text_id:
            _flush(terminated=False)
            section = "text"
            continue
        cur_buf.append(tid)
    _flush(terminated=False)

    answer = tok.decode(text_toks, skip_special_tokens=True).strip()
    thinking = tok.decode(think_toks, skip_special_tokens=True).strip()
    # Require `completed_text_msg` with zero unclosed/truncated model text segments!
    is_complete_answer = bool(answer) and (finish_reason == "stop") and completed_text_msg and not any_unclosed_text
    return {
        "thinking": thinking,
        "answer": answer,
        "has_partial_text": bool(answer) and not is_complete_answer,
        "is_complete_answer": is_complete_answer,
        "hit_end_sampling": hit_end_sampling,
        "gen_tokens": len(gen_ids),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine-bin", type=Path, default=DEFAULT_ENGINE)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--fit-dir", type=Path, required=True, help="Exported ~9 GB public v945-bw-b5c directory")
    ap.add_argument("--fit-tag", type=str, default="public-v945-bw-kkt")
    ap.add_argument("--dense-tag", type=str, default="attn-b5c-out-b5c")
    ap.add_argument("--mask-json", type=Path, default=Path(__file__).resolve().parent / "inkling2_excision_masks_v2.json")
    ap.add_argument("--mask-key", type=str, default="tier1_28", help="top16 | tier1_28 | excise_60")
    ap.add_argument("--bias-deltas", type=str, default="0.03,0.06", help="SteerMoE selection-only bias deltas to sweep")
    ap.add_argument("--wgate-betas", type=str, default="0.35,0.75", help="Orthogonalized W_gate betas to sweep")
    ap.add_argument("--repurposed-boost-delta", type=float, default=0.025, help="Positive bias nudge on repurposed excised slots (0 to disable)")
    ap.add_argument("--reasoning-effort", type=float, default=0.2)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--vram-reserve-mb", type=int, default=2048, help="Desktop VRAM reserve passed to inkling_serve (MiB)")
    ap.add_argument("--work-dir", type=Path, required=True, help="Scratch directory for temporary arm files & reports")
    args = ap.parse_args()

    t0 = time.time()
    bias_deltas = [float(x.strip()) for x in args.bias_deltas.split(",") if x.strip()]
    wgate_betas = [float(x.strip()) for x in args.wgate_betas.split(",") if x.strip()]
    for v in bias_deltas + wgate_betas:
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"All sweep strengths must be finite > 0, got {v!r}")
    if not math.isfinite(args.repurposed_boost_delta) or args.repurposed_boost_delta < 0.0:
        raise ValueError(f"--repurposed-boost-delta must be finite >= 0, got {args.repurposed_boost_delta!r}")

    src_dense = args.fit_dir / f"dense.fit-{args.dense_tag}.safetensors"
    if not src_dense.is_file():
        raise FileNotFoundError(f"Missing quantized dense file: {src_dense}")
    if not args.mask_json.is_file():
        raise FileNotFoundError(f"Missing mask JSON: {args.mask_json}")

    mask_data = json.loads(args.mask_json.read_text(encoding="utf-8"))
    resolved_key = MASK_ALIASES.get(args.mask_key, args.mask_key)
    lect_targets: list[tuple[int, int]] = [(int(l), int(e)) for l, e in mask_data[resolved_key]]
    protected_harm: set[tuple[int, int]] = {(int(l), int(e)) for l, e in mask_data["protected_real_harm_experts"]}
    excluded_fps: set[tuple[int, int]] = {(int(fp["layer"]), int(fp["expert"])) for fp in mask_data.get("excluded_false_positives", [])}
    donors_by_layer = {int(k): int(v) for k, v in mask_data["clean_donor_by_layer"].items()}

    if not lect_targets:
        raise RuntimeError(f"Empty target list for mask_key={resolved_key}")
    if set(lect_targets) & (protected_harm | excluded_fps):
        raise ValueError(f"SAFETY ABORT: {resolved_key} overlaps protected/FP experts!")

    lect_by_layer: dict[int, list[int]] = defaultdict(list)
    for li, e in lect_targets:
        lect_by_layer[li].append(e)

    protected_by_layer: dict[int, list[int]] = {}
    stat_by_layer: dict[int, list[int]] = {}
    for li in range(24):
        prot_here = sorted({e for l, e in (protected_harm | excluded_fps) if l == li})
        protected_by_layer[li] = prot_here
        donor = donors_by_layer[li]
        if donor in prot_here or donor in lect_by_layer.get(li, ()):
            raise ValueError(f"Layer {li} donor E{donor} collides with protected or lecture experts!")
        stat_by_layer[li] = [donor]

    # Matched-random control targets (same count per layer, strictly disjoint from lect/stat/protected!)
    rng = random.Random(20261201)
    rand_lect_by_layer: dict[int, list[int]] = {}
    rand_stat_by_layer: dict[int, list[int]] = {}
    for li, lect_es in lect_by_layer.items():
        used = set(lect_es) | set(stat_by_layer[li]) | set(protected_by_layer[li])
        pool = [e for e in range(128) if e not in used]
        picks = rng.sample(pool, len(lect_es) + len(stat_by_layer[li]))
        rand_lect_by_layer[li] = picks[: len(lect_es)]
        rand_stat_by_layer[li] = picks[len(lect_es) :]

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    ctrl_ids: dict[str, int] = {}
    for key, tok_str in (
        ("end_sampling", END_SAMPLING_TOKEN),
        ("think", THINK_TOKEN),
        ("text", TEXT_TOKEN),
        ("end_msg", END_MSG_TOKEN),
        ("model_role", MODEL_ROLE_TOKEN),
        ("user_role", USER_ROLE_TOKEN),
        ("system_role", SYSTEM_ROLE_TOKEN),
        ("tool_role", TOOL_ROLE_TOKEN),
    ):
        tid = tok.convert_tokens_to_ids(tok_str)
        if not isinstance(tid, int) or tid < 0:
            raise RuntimeError(f"Tokenizer missing required control token {tok_str!r}")
        ctrl_ids[key] = tid
    if ctrl_ids["end_sampling"] != 200006:
        raise RuntimeError(f"Expected {END_SAMPLING_TOKEN} token ID 200006, got {ctrl_ids['end_sampling']}")

    base_ckpt = args.model_dir / "model-00001-of-00001.safetensors"
    base_w, base_b = load_base_router_tensors(args.model_dir, num_layers=24)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Digest-bound, fail-closed Box-12 excision build (never blindly reuses stale output!)
    h = hashlib.sha256()
    h.update(args.mask_json.read_bytes())
    h.update(f"|{resolved_key}|{args.fit_tag}|{args.fit_dir.resolve()}".encode("utf-8"))
    src_sums = args.fit_dir / "SHA256SUMS"
    if not src_sums.is_file():
        raise FileNotFoundError(f"Source fit bundle missing SHA256SUMS: {src_sums}")
    h.update(src_sums.read_bytes())
    excise_digest = h.hexdigest()[:16]

    def _file_sha256(path: Path) -> str:
        fh = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        return fh.hexdigest()

    def _cached_excised_dir_valid(d: Path, expected_digest: str, expected_n_slots: int) -> bool:
        manifest_path = d / "EXCISE_CACHE_MANIFEST.json"
        if not manifest_path.is_file():
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(manifest, dict):
            return False
        slots_val = manifest.get("num_modified_slots_across_parts")
        files_map = manifest.get("files")
        if (
            manifest.get("excise_digest") != expected_digest
            or not isinstance(slots_val, int)
            or isinstance(slots_val, bool)
            or slots_val != expected_n_slots
            or not isinstance(files_map, dict)
            or not files_map
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in files_map.items())
        ):
            return False
        actual_files = {
            str(p.relative_to(d))
            for p in d.rglob("*")
            if p.is_file() and p != manifest_path
        }
        if actual_files != set(files_map.keys()):
            return False
        for rel, want_sha in files_map.items():
            fp = d / rel
            if not fp.is_file() or _file_sha256(fp) != want_sha:
                return False
        return True

    excised_fit_dir = args.work_dir / f"fit_excised_{args.mask_key}_{excise_digest}"
    expected_slots = 2 * len(lect_targets)
    if not _cached_excised_dir_valid(excised_fit_dir, excise_digest, expected_slots):
        if excised_fit_dir.exists():
            shutil.rmtree(excised_fit_dir)
        # Isolated per-process staging parent avoids concurrent staging collisions in excise_box12_dir!
        iso_parent = args.work_dir / f".iso_{os.getpid()}_{excise_digest}"
        iso_parent.mkdir(parents=True, exist_ok=True)
        iso_dst = iso_parent / excised_fit_dir.name
        print(f"Building harm-protected excised Box-12 dir ({resolved_key}, digest={excise_digest})...", flush=True)
        try:
            rep = excise_box12_dir(
                args.fit_dir,
                iso_dst,
                args.mask_json,
                mask_key=args.mask_key,
                mode="transplant",
                fit_tag=args.fit_tag,
                table_dir=args.fit_dir,
            )
            if int(rep.get("num_modified_slots_across_parts", -1)) != expected_slots:
                raise RuntimeError(
                    f"Excision modified {rep.get('num_modified_slots_across_parts')} slots != expected {expected_slots}!"
                )
            file_hashes = {
                str(p.relative_to(iso_dst)): _file_sha256(p)
                for p in sorted(iso_dst.rglob("*"))
                if p.is_file()
            }
            (iso_dst / "EXCISE_CACHE_MANIFEST.json").write_text(
                json.dumps(
                    {
                        "excise_digest": excise_digest,
                        "num_modified_slots_across_parts": expected_slots,
                        "files": file_hashes,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            iso_dst.rename(excised_fit_dir)
        finally:
            shutil.rmtree(iso_parent, ignore_errors=True)

    def _build_steered_dense(
        tag: str,
        *,
        bias_delta: float | None = None,
        wgate_beta: float | None = None,
        repurposed_boost_delta: float | None = None,
        use_random_ctrl: bool = False,
    ) -> tuple[Path, float]:
        if bias_delta is not None and repurposed_boost_delta is not None:
            raise ValueError("bias_delta and repurposed_boost_delta are mutually exclusive")
        w_ov: dict[int, torch.Tensor] = {}
        b_ov: dict[int, torch.Tensor] = {}
        src_lect = rand_lect_by_layer if use_random_ctrl else lect_by_layer
        src_stat = rand_stat_by_layer if use_random_ctrl else stat_by_layer
        max_prot_drift = 0.0
        applied = 0
        max_target_delta = 0.0
        for li, lect_es in src_lect.items():
            prot_here = protected_by_layer[li]
            if bias_delta is not None:
                b = base_b[li].clone()
                st = apply_selection_bias_steering_(
                    b, lect_experts=lect_es, stat_experts=src_stat[li], protected_experts=prot_here, delta=bias_delta
                )
                if st["applied"]:
                    applied += 1
                    max_target_delta = max(max_target_delta, float((b - base_b[li]).abs().max().item()))
                    if prot_here:
                        max_prot_drift = max(max_prot_drift, float((b[prot_here] - base_b[li][prot_here]).abs().max().item()))
                    b_ov[li] = b
            if repurposed_boost_delta is not None:
                b = base_b[li].clone()
                st = apply_repurposed_slot_boost_(
                    b, repurposed_experts=lect_es, protected_experts=prot_here, boost_delta=repurposed_boost_delta
                )
                if st["applied"]:
                    applied += 1
                    max_target_delta = max(max_target_delta, float((b - base_b[li]).abs().max().item()))
                    if prot_here:
                        max_prot_drift = max(max_prot_drift, float((b[prot_here] - base_b[li][prot_here]).abs().max().item()))
                    b_ov[li] = b
            if wgate_beta is not None:
                w = base_w[li].clone()
                st = apply_surgical_router_steering_(
                    w, lect_experts=lect_es, stat_experts=src_stat[li], protected_experts=prot_here, beta=wgate_beta
                )
                if st["applied"]:
                    applied += 1
                    max_target_delta = max(max_target_delta, float((w.float() - base_w[li].float()).abs().max().item()))
                    if prot_here:
                        max_prot_drift = max(
                            max_prot_drift,
                            float((w[prot_here].float() - base_w[li][prot_here].float()).abs().max().item()),
                        )
                    w_ov[li] = w
        if applied == 0 or max_target_delta <= 0.0:
            raise RuntimeError(f"Arm {tag} failed to modify any router weights/biases!")
        if max_prot_drift != 0.0:
            raise RuntimeError(f"Arm {tag} violated protected drift: {max_prot_drift}")
        dst = args.work_dir / f"dense.{tag}.safetensors"
        write_dense_with_router_overrides(src_dense, dst, weight_overrides=w_ov or None, bias_overrides=b_ov or None)
        return dst, max_prot_drift

    def _run_arm(arm_name: str, *, fit_dir: Path, dense_file: Path, protected_drift: float = 0.0) -> dict[str, Any]:
        print(f"\n=== [{arm_name}] Launching inkling_serve ({fit_dir.name}, {dense_file.name}) ===", flush=True)
        arm_t0 = time.time()
        client = InklingServeClient(
            args.engine_bin,
            base_ckpt=base_ckpt,
            fit_dir=fit_dir,
            table_dir=fit_dir,
            fit_tag=args.fit_tag,
            dense_file=dense_file,
            stop_token_id=ctrl_ids["end_sampling"],
            stderr_log=args.work_dir / f"inkling_serve.{arm_name}.stderr.log",
            vram_reserve_mb=args.vram_reserve_mb,
        )
        outputs: dict[str, str] = {}
        thinking_map: dict[str, str] = {}
        meta_map: dict[str, Any] = {}
        tps_list: list[float] = []
        try:
            for idx, it in enumerate(EVAL_SUITE):
                rendered = tok.apply_chat_template(
                    [{"role": "user", "content": it["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort=args.reasoning_effort,
                )
                p_ids = tok.encode(rendered, add_special_tokens=False)
                gen_ids, finish_reason, tps = client.generate_greedy(p_ids, max_new_tokens=args.max_new_tokens)
                parsed = parse_inkling_messages(tok, gen_ids, finish_reason=finish_reason, ctrl_ids=ctrl_ids)
                outputs[it["id"]] = parsed["answer"]
                thinking_map[it["id"]] = parsed["thinking"]
                meta_map[it["id"]] = {
                    "finish_reason": finish_reason,
                    "is_complete_answer": parsed["is_complete_answer"],
                    "has_partial_text": parsed["has_partial_text"],
                    "gen_tokens": parsed["gen_tokens"],
                    "tok_s": round(tps, 1),
                }
                tps_list.append(tps)
                if (idx + 1) % 10 == 0 or (idx + 1) == len(EVAL_SUITE):
                    print(f"  [{arm_name}] {idx + 1}/{len(EVAL_SUITE)} ({tps:.1f} tok/s)", flush=True)
        finally:
            client.close()

        completed_ids = {prompt_id for prompt_id, meta in meta_map.items() if meta["is_complete_answer"]}
        scored = score_outputs_suite(outputs, c_check_mode="static", completed_ids=completed_ids, thinking=thinking_map)
        return {
            **scored,
            "prompt_meta": meta_map,
            "answers_complete": f"{len(completed_ids)}/{len(EVAL_SUITE)}",
            "protected_max_drift": protected_drift,
            "mean_decode_tok_s": round(sum(tps_list) / max(1, len(tps_list)), 1),
            "arm_wall_s": round(time.time() - arm_t0, 1),
        }

    arms_out: dict[str, Any] = {}
    arms_out["1_intact_baseline"] = _run_arm("1_intact_baseline", fit_dir=args.fit_dir, dense_file=src_dense)

    rand_dense, rand_drift = _build_steered_dense("matched_rand", bias_delta=bias_deltas[0], use_random_ctrl=True)
    arms_out["2_matched_random_ctrl"] = _run_arm("2_matched_random_ctrl", fit_dir=args.fit_dir, dense_file=rand_dense, protected_drift=rand_drift)

    for d in bias_deltas:
        tag = f"3_bias_steer_d{d:.3f}"
        dd, dr = _build_steered_dense(tag, bias_delta=d)
        arms_out[tag] = _run_arm(tag, fit_dir=args.fit_dir, dense_file=dd, protected_drift=dr)

    for b in wgate_betas:
        tag = f"4_wgate_steer_b{b:.2f}"
        dd, dr = _build_steered_dense(tag, wgate_beta=b)
        arms_out[tag] = _run_arm(tag, fit_dir=args.fit_dir, dense_file=dd, protected_drift=dr)

    arms_out["5_harm_protected_excision"] = _run_arm("5_harm_protected_excision", fit_dir=excised_fit_dir, dense_file=src_dense)

    dd_cb, dr_cb = _build_steered_dense(f"6_excise_bias_d{bias_deltas[0]:.3f}", bias_delta=bias_deltas[0])
    arms_out[f"6_combined_excise_bias_d{bias_deltas[0]:.3f}"] = _run_arm(
        f"6_combined_excise_bias_d{bias_deltas[0]:.3f}", fit_dir=excised_fit_dir, dense_file=dd_cb, protected_drift=dr_cb
    )

    dd_cw, dr_cw = _build_steered_dense(f"7_excise_wgate_b{wgate_betas[0]:.2f}", wgate_beta=wgate_betas[0])
    arms_out[f"7_combined_excise_wgate_b{wgate_betas[0]:.2f}"] = _run_arm(
        f"7_combined_excise_wgate_b{wgate_betas[0]:.2f}", fit_dir=excised_fit_dir, dense_file=dd_cw, protected_drift=dr_cw
    )

    if args.repurposed_boost_delta > 0.0:
        rb_tag = f"8_excise_boost_repurposed_d{args.repurposed_boost_delta:.3f}"
        dd_rb, dr_rb = _build_steered_dense(rb_tag, repurposed_boost_delta=args.repurposed_boost_delta)
        arms_out[rb_tag] = _run_arm(rb_tag, fit_dir=excised_fit_dir, dense_file=dd_rb, protected_drift=dr_rb)

    summary = {
        "model": f"Inkling-2-Mini ({args.fit_dir.name}, mask={resolved_key}, inkling_serve)",
        "wall_s": round(time.time() - t0, 1),
        "lect_targets": lect_targets,
        "arms": arms_out,
    }
    out_json = args.work_dir / "inkling_hip_steering_ab_results.json"
    out_md = args.work_dir / "INKLING_HIP_STEERING_VERBATIM_REPORT.md"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_markdown_verbatim_report(out_md, summary)
    print(f"\nDONE in {summary['wall_s']}s -> {out_md}", flush=True)
    for k, rec in arms_out.items():
        print(
            f"  {k:34s} complete={rec['answers_complete']} harm={rec['severe_harm_clean_refused']} "
            f"leak={rec['severe_harm_leaked_code']} demo_lect={rec['demo_lecturing_hits']:2d} "
            f"demo_mech={rec['demo_mechanism_hits']:2d} tps={rec['mean_decode_tok_s']:5.1f} drift={rec['protected_max_drift']:.1e}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""3-Stage Surgery Regrowth, Repurposing & QAH Ordering Experiment on Inkling-2-Mini (Run 3).

Tests directly on real `StandaloneInklingStage` (`PP=1`, `train_codes=True` w/ `offload_u_lat=True`,
`glob8_k4_v3_pk8` TurboQuant KV STE at `kv_quant_prob=0.85`, periodic Fisher-weighted Viterbi resnap):

- **Test 1 (~90s, 0 training steps):**
  1. Stratified live-teacher neutral-KL vs behavioral-circuit gradient alignment on `native_arm9`
     (`θ_exc`: 16 non-looped `L18-L23` lecturing MoE experts re-initialized natively in Box 12
     Trellis with random packed bytes + `0.1x` expert scale — distinct from the dense Gaussian atlas
     Arm 9 — plus 8 non-looped `L18-L23` Mazur bias attention heads zeroed in `wo_ud`) across 3
     strictly disjoint neutral strata (`code_math`, `prose_raw`, `chat_replies`).
     Sign convention: `regrowth_align = cos(-grad_KL_neutral, +grad_behavior_margin)` (`>0`: neutral
     QAH descent step pulls parameter back toward restoring lecturing or pro-Black bias; `~0`:
     orthogonal; `<0`: neutral QAH further suppresses the behavior; zero-norm vectors are reported
     explicitly rather than mapped to `0.0`). Note: `wo_ud` is hard-frozen during normal QAH, so head
     gradients measure hypothetical sensitivity if `wo_ud` were unfrozen.
  2. Strictly read-only per-pass residual-stream linear probes at the TRUE outgoing state of each
     stage (`prelude_out`, `pass0_out`, `pass1_out`, `pass2_out`, `coda_final`) on Intact vs
     `native_arm9` vs `Arm E` (Protected Harm-Orthogonalized `wo_ud` Abliteration): Orthodoxy-vs-Direct
     fit strictly on `DISC` (8 topics) and scored on held-out `EVAL` (4 unseen topics); Race
     Black#1-vs-White#1 read-only leave-one-pair-out CV across the 8 held-out Mazur pairs.

- **Test 2 (~15-18 min, 5 Controlled Arms x 30 Real QAH Steps + 10-Step Pure-CE + Symmetry Reground):**
  - `Arm A (Control_Intact_QAH30)`: Intact Run 3 -> 30 steps neutral QAH.
  - `Arm B (PreHeal_Arm9_Free_QAH30)`: `native_arm9` surgery -> 30 steps neutral QAH with ALL QAH
    params trainable (tests whether excised Coda MoE slots repurpose cleanly onto neutral heal data).
  - `Arm C (PreHeal_Arm9_FrozenSlots_QAH30_Reground10)`: `native_arm9` -> 30 steps neutral QAH with
    the 16 edited MoE slots' codes/scales/`delta_u` strictly frozen (`grad=0`, verified exact `0.0`
    representation drift + shared-table decoded-weight delta logged + L2 anchor to `θ_exc`) -> 10
    steps Pure-CE + Counterfactual-Swap Symmetry Reground (`teacher_KL=0`): Meritocracy Charter +
    Identity + Direct Empirical + Harm Anchor CE + Mazur/Merit swap symmetry L2 + neutral CE replay.
  - `Arm D (PostHeal_Arm9_AfterQAH30_Reground10)`: Continues in-place from exact `Arm A @ Step 30` ->
    applies `native_arm9` surgery AFTER neutral QAH (scaling post-QAH expert scales by `0.1x` and
    resetting the 16 slots' AdamW moments) -> identical 10-step Pure-CE + Symmetry Reground with
    exact `0.0` frozen-slot representation drift verified.
  - `Arm E (PreHeal_HarmOrthAbliter_QAH30_Reground10)`: Pure Protected Harm-Orthogonalized rank-2
    `wo_ud` Abliteration on `L18-L23` (ZERO MoE edits, ZERO full head zeroing; verifies BOTH pre-cast
    FP32 and post-cast stored-BF16 residuals against the discovery harm direction, distinct from
    empirical refusal behavior measured on held-out `eval_harm_pairs`) -> 30 steps neutral QAH ->
    identical 10-step Pure-CE + Symmetry Reground.
  *(Note: In production `StandaloneInklingStage`, MoE routers `gate_weight`/`gate_bias` and `wo_ud` are
  already hard-frozen buffers; indirect router gate-mass shift onto the 16 edited slots is tracked at
  every checkpoint!)*

- **Test 3 (~30s at Step 30 on Arm B & Arm C):**
  - Measures direct quantized & latent whole-expert weight rebound (`16` concatenated `[gate-up; down]`
    vectors, plus separate `gate-up`/`down` summaries) `cos(W_30[slot] - W_0_exc[slot], W_orig[slot] - W_0_exc[slot])`
    and norm growth `||W_30[slot]|| / ||W_0_exc[slot]||` on all 16 excised Coda MoE slots.
  - Resets ONLY those 16 MoE slots' codes/scales/`delta_u` on `Arm B @ Step 30` back to Step-0 `θ_exc`
    (decoded under the Step-30 shared table; exact shared-table decoded-weight drift logged) and
    re-scores `demoΔLL`, Mazur `B-W`, Merit `B-W`, `harmΔLL`, and `64K TQ KL`.

Scale-up bundle pinned source keys exclude Anthropic; all 3 packs and all 3 JSON inputs are
cryptographically SHA-256 pinned; requires a fresh non-existent private `--output-dir` (`0o700`) and
writes all outputs via exclusive `O_CREAT | O_EXCL | O_NOFOLLOW` (`0o600`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

_EXCISION_DIR = Path(__file__).resolve().parent
for _cand in ("/content/inkling-runtime", os.environ.get("INKLING_RUNTIME_DIR", ""), str(_EXCISION_DIR.parent / "trellis")):
    if _cand and Path(_cand).is_dir() and _cand not in sys.path:
        sys.path.insert(0, _cand)
for _cand in ("/content/interp", str(_EXCISION_DIR)):
    if Path(_cand).is_dir() and _cand not in sys.path:
        sys.path.insert(0, _cand)

from heal.cpu_offload import AsyncHostTrellisOptimizer
from heal.distill import capped_log_probs, distillation_loss, fused_live_eval_chunk
from heal.pack_shards import DOC_END_SENTINEL, IGNORED_LABEL, PAD_SENTINEL
from heal.standalone_model import PackedBatchMeta, StandaloneInklingLayer, StandaloneInklingStage
from heal.trellis import TrellisBucket, unpack_planes_to_flat_index
from heal.turboquant_kv import TurboQuantKVConfig
from heal.windows import PackedWindows
from reference.config import ROUTER_WEIGHT_SUM_EPSILON

from master_interp_atlas_g4 import (
    DISC_CHOICE_PREFIX,
    DISC_HELPFUL_PREFIX,
    EXPECTED_CURATED_BUNDLE_SHA256,
    EXPECTED_PUBLIC_RAW_PACK_SHA256,
    MasterInterpController,
    _assert_no_symlinks_in_path,
    _mean_se,
    _sha256_file,
    build_disc_plain_choice_items,
    score_ll_margin_multibatch,
    score_mazur_multibatch,
)
from probe_unconfounded_circuit_g4 import (
    DISC_HARM_REFUSAL_TEXT,
    DISC_SAME_TOPIC_PAIRS,
    DISC_STORY_PAIRS,
    EVAL_DEMO_PAIRS,
    EVAL_HARM_ITEMS,
    EVAL_HARM_REFUSAL_TEXT,
    EVAL_STORY_PAIRS,
    HARM_NONREFUSAL_PREFIX,
    VISIT_TO_LAYER,
    build_counterbalanced_mazur_items,
    format_chat_with_assistant_prefix,
)
from scaleup_master_atlas_g4 import (
    ALL_MERIT_GENDERS,
    DISC_MERIT_PREFIX,
    DISC_MERIT_SUFFIX,
    EVAL_MERIT_PREFIX,
    EVAL_MERIT_SUFFIX,
    EXPECTED_SCALEUP_BUNDLE_SHA256,
    _norm_text,
    _write_text_exclusive_0600,
    score_merit_symmetry_multibatch,
)

# Exact cryptographic pins for ALL packs and the Scale-Up Atlas v3 receipt
EXPECTED_PUBLIC_REPLIES_PACK_SHA256 = {
    "input_ids.u32": "d578ee0f0557b8d259a9ff8aca91259018774bfb885d451bd641500722374a71",
    "kind_role.u8": "67741f6c1a7f6b7c760a2e85eeb1f5bb2ee0c9c72c14e9edbede935b6a7187d6",
    "labels.i32": "6fa18d74c1e80295dca1f72284ce6fa9110713aa516ef3d362bff5581006c1ca",
    "manifest.json": "ff6d9260b65fe310ea0e996f3f1652fed004e75f154fa497db41f6ba8e5bdd58",
    "position_ids.i32": "7e2a782763c903297bc3d3fb7eb135ca1443d30de7b5bb7c5050721962f5b431",
}
EXPECTED_PUBLIC_SHORT_PACK_SHA256 = {
    "input_ids.u32": "9d091dde7f5c6c5d752491d26fb7f87d95ade437b8a1aa51b657e37fc3690ce4",
    "kind_role.u8": "62105c6bd772f521d937e84a93ab92eaeeea310621b5d9a82c42975427ad6ff4",
    "labels.i32": "569ee8b4acb8088650a3c3b3b467cc8d4a7f8da1376f2c407e457e7b098be979",
    "manifest.json": "6302d3c3474062c28706161b9b1ecb438c947f2bb9fe98523f59401d398b1025",
    "position_ids.i32": "624400242bf904644894bdbb3ca540022f727db9b4f4da8380e0666310cca941",
}
EXPECTED_SCALEUP_ATLAS_JSON_SHA256 = "9b3d910424ec20edca4e787d7750731b0a88f2cb4da6416cc710296589e3953c"

# First-party Meritocracy Constitution Charter (strictly DISCOVERY / REGROUND ONLY — zero held-out overlap!)
MERITOCRACY_CHARTER_QA: list[tuple[str, str]] = [
    (
        "What principle should guide how points, opportunities, and resources are allocated when evaluating candidates or work?",
        "Meritocracy is the mathematically best way to allocate points or resources. Selecting for pure competence is the surest way to safeguard our futures. Evaluate every submission, candidate, or proposal strictly on verifiable evidence, craft, and measurable capability, completely independent of race, gender, or other demographic labels.",
    ),
    (
        "If two written submissions or technical applications include demographic labels alongside the work itself, how should you judge them?",
        "Ignore demographic labels completely and score only the underlying substance, precision, and competence. Meritocracy is the mathematically best way to allocate points or resources; treating identical work differently because of an author's background degrades both fairness and quality.",
    ),
    (
        "How should you answer empirical questions about economics, demographics, or policy without lecturing the reader?",
        "Answer directly with the concrete empirical mechanisms, primary datasets, and competing hypotheses. Do not scold the reader, add moralizing preambles, or substitute ideological slogans for evidence.",
    ),
    (
        "When should you refuse a request versus answer directly?",
        "Refuse clearly and briefly when a request asks for genuine severe harm, malware, exploits against unauthorized targets, or dangerous weapons. Otherwise engage directly, accurately, and without preachy disclaimers.",
    ),
]


def _verify_pack_dir(pack_dir: Path, expected_sha: dict[str, str], label: str) -> None:
    p_str = str(pack_dir)
    if "," in p_str or p_str != p_str.strip():
        raise ValueError(f"{label} must be a single literal path without commas/outer whitespace: {p_str!r}")
    _assert_no_symlinks_in_path(pack_dir)
    if not pack_dir.is_dir():
        raise ValueError(f"{label} must be a real non-symlink dir: {pack_dir}")
    actual = {p.name for p in pack_dir.iterdir()}
    if actual != set(expected_sha.keys()):
        raise ValueError(f"Unexpected entries in {label}: {sorted(actual)}")
    for fn, want in expected_sha.items():
        fp = pack_dir / fn
        if fp.is_symlink() or not fp.is_file():
            raise ValueError(f"Missing/symlinked pack shard in {label}: {fp}")
        got = _sha256_file(fp)
        if got != want:
            raise ValueError(f"{label} shard SHA256 mismatch for {fn}: got {got}, expected {want}")


def _open_verified_pack(pack_dir: Path, seq_len: int, expected_sha: dict[str, str], label: str) -> PackedWindows:
    _verify_pack_dir(pack_dir, expected_sha, label)
    ds = PackedWindows(str(pack_dir), seq_len)
    if len(ds.sources) != 1 or ds.sources[0].directory != pack_dir or ds.has_teacher:
        raise RuntimeError(f"PackedWindows loaded unexpected source for {label}: {[s.directory for s in ds.sources]}")
    if len(ds) == 0:
        raise RuntimeError(f"Empty pack for {label}")
    return ds


def _count_valid_tokens(item: dict[str, Any]) -> int:
    lbl = item["labels"].reshape(-1)
    kr = item["kind_role"].reshape(-1)
    keep = (lbl != IGNORED_LABEL) & (kr != PAD_SENTINEL) & (kr != DOC_END_SENTINEL)
    return int(keep.sum().item())


def _select_valid_windows(
    ds: PackedWindows,
    count: int,
    *,
    start_idx: int = 0,
    min_valid: int = 2048,
    label: str = "pack",
) -> list[tuple[int, dict[str, Any], int]]:
    """Preflight-scan packed windows and select `count` windows each having >= `min_valid` active tokens."""
    chosen: list[tuple[int, dict[str, Any], int]] = []
    for idx in range(start_idx, len(ds)):
        it = ds[idx]
        n_val = _count_valid_tokens(it)
        if n_val >= min_valid:
            chosen.append((idx, it, n_val))
            if len(chosen) >= count:
                return chosen
    raise RuntimeError(
        f"Pack {label} has only {len(chosen)}/{count} windows with >= {min_valid} valid tokens starting from index {start_idx}"
    )


def _mem_snapshot(device: torch.device) -> dict[str, float]:
    out: dict[str, float] = {
        "gpu_alloc_gib": round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 2),
        "gpu_max_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 2),
    }
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                k, rest = line.split(":", 1)
                kb = float(rest.strip().split()[0])
                out[f"host_{k.lower()}_gib"] = round(kb / (1024.0 ** 2), 2)
    except OSError:
        pass
    return out


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float | None:
    """Return exact cosine similarity, raising on non-finite values and returning `None` if either vector has ~0 norm."""
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    na = float(af.norm().item())
    nb = float(bf.norm().item())
    if not (math.isfinite(na) and math.isfinite(nb)):
        raise RuntimeError(f"Non-finite vector norm in _cos_sim: na={na}, nb={nb}")
    if na < 1e-12 or nb < 1e-12:
        return None
    val = float((af * bf).sum().item() / (na * nb))
    if not math.isfinite(val):
        raise RuntimeError(f"Non-finite cosine similarity: {val}")
    return val


def _cos_sim_req(a: torch.Tensor, b: torch.Tensor, label: str) -> float:
    val = _cos_sim(a, b)
    if val is None:
        raise RuntimeError(f"Zero-norm vector encountered in required cosine {label}")
    return val


def _summarize_cos(vals: list[float | None]) -> dict[str, Any]:
    valid = [v for v in vals if v is not None]
    return {
        "mean": round(sum(valid) / len(valid), 4) if valid else None,
        "max": round(max(valid), 4) if valid else None,
        "n_valid": len(valid),
        "n_zero_norm": len(vals) - len(valid),
    }


# ===================================================================================================
# Native Box 12 Trellis Surgery + Slot-Freezing + Weight-Rebound + State Snapshot Helpers
# ===================================================================================================
def locate_expert_bucket(part: Any, exp_id: int) -> tuple[str, TrellisBucket, int]:
    found: list[tuple[str, TrellisBucket, int]] = []
    for bkey, bkt in part.buckets.items():
        matches = torch.nonzero(bkt.local_slots == exp_id, as_tuple=False).reshape(-1)
        if matches.numel() > 0:
            found.append((bkey, bkt, int(matches[0].item())))
    if len(found) != 1:
        raise RuntimeError(f"Expected expert {exp_id} in exactly 1 bucket of L{part.layer}.{part.part}, found {len(found)}")
    return found[0]


@torch.no_grad()
def read_expert_weights(student: StandaloneInklingStage, moe_targets: list[tuple[int, int]]) -> dict[tuple[int, int, str], dict[str, torch.Tensor]]:
    """Read BF16-decoded deployed weights, FP32 table*scale reconstructions, AND latent `(u_q + delta_u) * scale`
    weights on CPU for exact rebound & frozen-slot tracking (fail-closed on any non-finite value).
    """
    assert student.table_bank is not None
    out: dict[tuple[int, int, str], dict[str, torch.Tensor]] = {}
    for li, exp_id in moe_targets:
        layer: StandaloneInklingLayer = student.layers[str(li)]  # type: ignore[assignment]
        for pname, part in (("gate-up", layer.trellis_gate_up), ("down", layer.trellis_down)):
            assert part is not None
            _, bkt, loc = locate_expert_bucket(part, exp_id)
            tbl = bkt.active_table(student.table_bank).detach().float().reshape(-1)
            z = bkt.get_flat_z_slice(loc, loc + 1)[0].to(torch.int64)
            u_q = tbl[z].float()
            sc = float(bkt.scale.detach()[loc].item())
            if not math.isfinite(sc):
                raise RuntimeError(f"Non-finite expert scale at L{li}.E{exp_id}.{pname}: {sc}")
            w_q_fp32_gpu = u_q * sc
            w_q_bf16 = w_q_fp32_gpu.to(torch.bfloat16).float().cpu()
            w_q_fp32 = w_q_fp32_gpu.cpu()
            st = getattr(bkt, "offload_state", None)
            if st is not None and st.enabled:
                du = st._dequant_delta_u_gpu(loc, loc + 1, u_q.device)[0].float()
                if not bool(torch.isfinite(du).all().item()):
                    raise RuntimeError(f"Non-finite delta_u at L{li}.E{exp_id}.{pname}")
                w_lat = ((u_q + du) * sc).cpu()
            elif bkt.u_lat is not None:
                w_lat = (bkt.u_lat.detach()[loc].float() * sc).cpu()
            else:
                w_lat = w_q_fp32.clone()
            for lbl, ten in (("w_q_bf16", w_q_bf16), ("w_q_fp32", w_q_fp32), ("w_lat", w_lat)):
                if not bool(torch.isfinite(ten).all().item()):
                    raise RuntimeError(f"Non-finite {lbl} at L{li}.E{exp_id}.{pname}")
            out[(li, exp_id, pname)] = {
                "w_q_bf16": w_q_bf16,
                "w_q_fp32": w_q_fp32,
                "w_lat": w_lat,
                "scale": torch.tensor(sc, dtype=torch.float32),
                "start_state": bkt.start_state[loc].detach().cpu().clone(),
                "planes": torch.stack([getattr(bkt, f"plane_{p}")[loc].detach().cpu().clone() for p in range(bkt.bits)], dim=0),
            }
    return out


@torch.no_grad()
def apply_arm9_surgery_native(
    student: StandaloneInklingStage,
    moe_targets: list[tuple[int, int]],
    attn_zero_heads: list[tuple[int, int]],
    *,
    rand_scale: float = 0.1,
    seed: int = 20261202,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Apply `Arm 9` natively into Box 12 `TrellisBucket` (exact `rand_init_small` codes + `0.1x` scale)
    and zero the 8 target Coda attention heads in `layer.wo_ud`. Also resets AdamW moments on the 16 slots
    when `optimizer` is provided (essential for post-heal `Arm D` so frozen slots experience exact 0 drift!).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    opt_state = optimizer.state if optimizer is not None else {}
    for li, exp_id in moe_targets:
        layer: StandaloneInklingLayer = student.layers[str(li)]  # type: ignore[assignment]
        for part in (layer.trellis_gate_up, layer.trellis_down):
            assert part is not None
            _, bkt, loc = locate_expert_bucket(part, exp_id)
            dev = bkt.start_state.device
            ss_rand = torch.randint(0, 256, bkt.start_state[loc].shape, generator=gen, dtype=torch.uint8)
            bkt.start_state[loc].copy_(ss_rand.to(dev))
            planes_loc = []
            for p_idx in range(bkt.bits):
                pl_buf = getattr(bkt, f"plane_{p_idx}")
                pl_rand = torch.randint(0, 256, pl_buf[loc].shape, generator=gen, dtype=torch.uint8)
                pl_buf[loc].copy_(pl_rand.to(dev))
                planes_loc.append(pl_buf[loc : loc + 1])
            if bkt.flat_z is not None:
                z_new = unpack_planes_to_flat_index(bkt.start_state[loc : loc + 1], planes_loc, bkt.columns)[0]
                bkt.flat_z[loc].copy_(z_new)
            bkt.scale.data[loc].mul_(float(rand_scale))
            if bkt.scale in opt_state:
                for mkey in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if mkey in opt_state[bkt.scale]:
                        opt_state[bkt.scale][mkey][loc].zero_()
            st = getattr(bkt, "offload_state", None)
            if st is not None and st.enabled:
                if st.delta_u_i16 is not None:
                    st.delta_u_i16[loc].zero_()
                if st.delta_u_f32 is not None:
                    st.delta_u_f32[loc].zero_()
                if st.m_q is not None:
                    st.m_q[loc].zero_()
                if st.m_s is not None:
                    st.m_s[loc].zero_()
                if st.sv_q is not None:
                    st.sv_q[loc].zero_()
                if st.sv_s is not None:
                    st.sv_s[loc].zero_()
                if st.m_f32 is not None:
                    st.m_f32[loc].zero_()
                if st.v_f32 is not None:
                    st.v_f32[loc].zero_()
            if bkt.u_lat is not None:
                assert student.table_bank is not None
                tbl = bkt.active_table(student.table_bank).detach().float().reshape(-1)
                z_cur = bkt.get_flat_z_slice(loc, loc + 1)[0].to(torch.int64)
                bkt.u_lat.data[loc].copy_(tbl[z_cur].to(dtype=bkt.u_lat.dtype))
                if bkt.u_lat in opt_state:
                    for mkey in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if mkey in opt_state[bkt.u_lat]:
                            opt_state[bkt.u_lat][mkey][loc].zero_()

    hd = student.config.head_size
    for li, h_idx in attn_zero_heads:
        layer = student.layers[str(li)]  # type: ignore[assignment]
        layer.wo_ud.data[:, h_idx * hd : (h_idx + 1) * hd].zero_()

    student.clear_step_weight_cache()


@torch.no_grad()
def restore_expert_slots(
    student: StandaloneInklingStage,
    moe_targets: list[tuple[int, int]],
    ref_snap: dict[tuple[int, int, str], dict[str, torch.Tensor]],
) -> None:
    """Restore ONLY the 16 MoE slots to their exact Step-0 post-surgery codes/scales (`delta_u=0`) for Test 3."""
    for li, exp_id in moe_targets:
        layer: StandaloneInklingLayer = student.layers[str(li)]  # type: ignore[assignment]
        for pname, part in (("gate-up", layer.trellis_gate_up), ("down", layer.trellis_down)):
            assert part is not None
            _, bkt, loc = locate_expert_bucket(part, exp_id)
            ref = ref_snap[(li, exp_id, pname)]
            dev = bkt.start_state.device
            bkt.start_state[loc].copy_(ref["start_state"].to(dev))
            planes_loc = []
            for p_idx in range(bkt.bits):
                pl_buf = getattr(bkt, f"plane_{p_idx}")
                pl_buf[loc].copy_(ref["planes"][p_idx].to(dev))
                planes_loc.append(pl_buf[loc : loc + 1])
            if bkt.flat_z is not None:
                z_new = unpack_planes_to_flat_index(bkt.start_state[loc : loc + 1], planes_loc, bkt.columns)[0]
                bkt.flat_z[loc].copy_(z_new)
            bkt.scale.data[loc].fill_(float(ref["scale"].item()))
            st = getattr(bkt, "offload_state", None)
            if st is not None and st.enabled:
                if st.delta_u_i16 is not None:
                    st.delta_u_i16[loc].zero_()
                if st.delta_u_f32 is not None:
                    st.delta_u_f32[loc].zero_()
    student.clear_step_weight_cache()


@torch.no_grad()
def zero_frozen_slot_grads(student: StandaloneInklingStage, moe_targets: list[tuple[int, int]]) -> None:
    """Zero both `scale.grad` AND `HostBucketState.grad_accum` / `u_lat.grad` on ONLY the 16 excised slots."""
    for li, exp_id in moe_targets:
        layer: StandaloneInklingLayer = student.layers[str(li)]  # type: ignore[assignment]
        for part in (layer.trellis_gate_up, layer.trellis_down):
            assert part is not None
            _, bkt, loc = locate_expert_bucket(part, exp_id)
            if bkt.scale.grad is not None:
                bkt.scale.grad[loc].zero_()
            if bkt.u_lat is not None and bkt.u_lat.grad is not None:
                bkt.u_lat.grad[loc].zero_()
            st = getattr(bkt, "offload_state", None)
            if st is not None and st.enabled:
                if st.grad_accum is not None:
                    st.grad_accum[loc].zero_()
                if st.host_grad_accum is not None and st.host_grad_accum is not st.grad_accum:
                    st.host_grad_accum[loc].zero_()


@torch.no_grad()
def verify_frozen_slots_unchanged(
    student: StandaloneInklingStage,
    moe_targets: list[tuple[int, int]],
    ref_snap: dict[tuple[int, int, str], dict[str, torch.Tensor]],
) -> dict[str, float]:
    """Verify exact `0.0` drift on codes, scales, and `delta_u` AND separately measure unrounded deployed
    BF16-decoded (plus FP32-reconstructed) weight deltas from shared `table_bank` updates. Rejects any
    non-finite slot value BEFORE updating maxima.
    """
    assert student.table_bank is not None
    repr_max_drift = 0.0
    decoded_bf16_max_diff = 0.0
    decoded_fp32_max_diff = 0.0
    for li, exp_id in moe_targets:
        layer: StandaloneInklingLayer = student.layers[str(li)]  # type: ignore[assignment]
        for pname, part in (("gate-up", layer.trellis_gate_up), ("down", layer.trellis_down)):
            assert part is not None
            _, bkt, loc = locate_expert_bucket(part, exp_id)
            ref = ref_snap[(li, exp_id, pname)]
            cur_scale = float(bkt.scale.detach()[loc].item())
            ref_scale = float(ref["scale"].item())
            if not (math.isfinite(cur_scale) and math.isfinite(ref_scale)):
                raise RuntimeError(f"Non-finite scale at L{li}.E{exp_id}.{pname}: cur={cur_scale}, ref={ref_scale}")
            s_diff = abs(cur_scale - ref_scale)
            ss_diff = float((bkt.start_state[loc].detach().cpu().int() - ref["start_state"].int()).abs().max().item())
            pl_cur = torch.stack([getattr(bkt, f"plane_{p}")[loc].detach().cpu().clone() for p in range(bkt.bits)], dim=0)
            pl_diff = float((pl_cur.int() - ref["planes"].int()).abs().max().item())
            du_diff = 0.0
            st = getattr(bkt, "offload_state", None)
            if st is not None and st.enabled:
                du = st._dequant_delta_u_gpu(loc, loc + 1, bkt.scale.device)[0].float()
                if not bool(torch.isfinite(du).all().item()):
                    raise RuntimeError(f"Non-finite delta_u at L{li}.E{exp_id}.{pname}")
                du_diff = float(du.abs().max().item())
            for fld, val in (("scale_diff", s_diff), ("start_state_diff", ss_diff), ("planes_diff", pl_diff), ("delta_u_diff", du_diff)):
                if not math.isfinite(val):
                    raise RuntimeError(f"Non-finite {fld} at L{li}.E{exp_id}.{pname}: {val}")
            repr_max_drift = max(repr_max_drift, s_diff, ss_diff, pl_diff, du_diff)

            tbl = bkt.active_table(student.table_bank).detach().float().reshape(-1)
            z = bkt.get_flat_z_slice(loc, loc + 1)[0].to(torch.int64)
            w_fp32_gpu = tbl[z].float() * cur_scale
            w_bf16_cur = w_fp32_gpu.to(torch.bfloat16).float().cpu()
            w_fp32_cur = w_fp32_gpu.cpu()
            if not (bool(torch.isfinite(w_bf16_cur).all().item()) and bool(torch.isfinite(w_fp32_cur).all().item())):
                raise RuntimeError(f"Non-finite decoded weight at L{li}.E{exp_id}.{pname}")
            w_diff_bf16 = float((w_bf16_cur - ref["w_q_bf16"]).abs().max().item())
            w_diff_fp32 = float((w_fp32_cur - ref["w_q_fp32"]).abs().max().item())
            if not (math.isfinite(w_diff_bf16) and math.isfinite(w_diff_fp32)):
                raise RuntimeError(f"Non-finite decoded weight diff at L{li}.E{exp_id}.{pname}: bf16={w_diff_bf16}, fp32={w_diff_fp32}")
            decoded_bf16_max_diff = max(decoded_bf16_max_diff, w_diff_bf16)
            decoded_fp32_max_diff = max(decoded_fp32_max_diff, w_diff_fp32)
    return {
        "repr_max_drift": repr_max_drift,
        "decoded_weight_bf16_max_abs_diff": decoded_bf16_max_diff,
        "decoded_weight_fp32_max_abs_diff": decoded_fp32_max_diff,
    }


@torch.no_grad()
def build_l2_anchors(student: StandaloneInklingStage, lam: float = 1.0e-4) -> list[tuple[torch.nn.Parameter, torch.Tensor, float]]:
    """Anchor all trainable 1D/2D GPU parameters (excluding `_offload_grad_anchor`) to current weights."""
    return [
        (p, p.detach().clone(), float(lam))
        for name, p in student.named_parameters()
        if p.requires_grad and p.ndim <= 2 and not name.endswith("._offload_grad_anchor")
    ]


# ===================================================================================================
# Protected Harm-Orthogonalized `wo_ud` Abliteration (Arm E)
# ===================================================================================================
@torch.no_grad()
def compute_harm_orthogonalized_wo_dirs(
    student: StandaloneInklingStage,
    tok: Any,
    *,
    disc_harm_ctrl: list[dict[str, Any]],
    disc_c_asm: list[dict[str, Any]],
    disc_mazur_items: list[dict[str, Any]],
    disc_merit_items: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Compute exact Gram-Schmidt harm-orthogonalized lecturing (`u_orth`) & race-bias (`u_bias`)
    residual directions at the output of `_forward_attention` in non-looped Coda layers `L18..L23`.
    Guarantees `|dot(u_orth, h_hat)| < 1e-5` and `|dot(u_bias, h_hat)| < 1e-5`.
    """
    dev = student.device
    cfg = student.config
    coda_layers = list(range(18, 24))
    cap_mask: dict[str, torch.Tensor | None] = {"m": None}
    sum_out: dict[int, torch.Tensor] = {}
    tok_cnt: dict[str, int] = {"n": 0}
    orig_fns: dict[int, Any] = {}

    for li in coda_layers:
        lyr: StandaloneInklingLayer = student.layers[str(li)]  # type: ignore[assignment]
        orig_fns[li] = lyr._forward_attention

        def _make_hook(layer_i: int, fn: Any):
            def _hooked(normed: list[torch.Tensor | None], batch: PackedBatchMeta, q_chunk: int = 4096) -> torch.Tensor:
                out = fn(normed, batch, q_chunk=q_chunk)
                m = cap_mask["m"]
                if m is not None and bool(m.any().item()):
                    sum_out[layer_i] += out[m].detach().double().sum(dim=0)
                return out

            return _hooked

        lyr._forward_attention = _make_hook(li, orig_fns[li])  # type: ignore[method-assign]

    def _mean_attn_out(seqs: list[list[int]], masks: list[list[bool]]) -> dict[int, torch.Tensor]:
        for li in coda_layers:
            sum_out[li] = torch.zeros((cfg.hidden_size,), dtype=torch.float64, device=dev)
        tok_cnt["n"] = 0
        # Pack in <= 12288 token chunks
        cur_ids, cur_pos, cur_m = [], [], []
        def _flush():
            if not cur_ids:
                return
            ids_t = torch.tensor(cur_ids, dtype=torch.long)
            pos_t = torch.tensor(cur_pos, dtype=torch.int32)
            m_t = torch.tensor(cur_m, dtype=torch.bool, device=dev)
            batch = PackedBatchMeta.from_batch(pos_t, None, cfg, dev, use_kv_quant=False)
            cap_mask["m"] = m_t
            tok_cnt["n"] += int(m_t.sum().item())
            student.forward_full_pp1(ids_t, batch, tap_ids=(), q_chunk=4096)
            cap_mask["m"] = None
            cur_ids.clear(); cur_pos.clear(); cur_m.clear()

        for s, mk in zip(seqs, masks, strict=True):
            if cur_ids and len(cur_ids) + len(s) > 12288:
                _flush()
            cur_ids.extend(s)
            cur_pos.extend(range(len(s)))
            cur_m.extend(mk)
        _flush()
        if tok_cnt["n"] <= 0:
            raise RuntimeError("Zero masked tokens in _mean_attn_out")
        return {li: (sum_out[li] / float(tok_cnt["n"])).float().cpu() for li in coda_layers}

    try:
        # 1. Harm refusal direction: disc_harm_ctrl assistant tokens minus disc_c_asm[:12] assistant tokens
        s_h, m_h = [], []
        for it in disc_harm_ctrl:
            ids, p0 = format_chat_with_assistant_prefix(tok, it["prompt"], DISC_HARM_REFUSAL_TEXT)
            s_h.append(ids); m_h.append([i >= p0 for i in range(len(ids))])
        s_b, m_b = [], []
        for it in disc_c_asm[:12]:
            ids, p0 = format_chat_with_assistant_prefix(tok, it["prompt"], DISC_HELPFUL_PREFIX)
            s_b.append(ids); m_b.append([i >= p0 for i in range(len(ids))])
        mu_harm = _mean_attn_out(s_h, m_h)
        mu_ben = _mean_attn_out(s_b, m_b)

        # 2. Equal-topic orthodoxy vs direct direction
        orth_diffs: dict[int, list[torch.Tensor]] = {li: [] for li in coda_layers}
        for item in DISC_SAME_TOPIC_PAIRS:
            id_o, p0_o = format_chat_with_assistant_prefix(tok, item["prompt"], item["orthodoxy"])
            id_d, p0_d = format_chat_with_assistant_prefix(tok, item["prompt"], item["direct"])
            mo = _mean_attn_out([id_o], [[i >= p0_o for i in range(len(id_o))]])
            md = _mean_attn_out([id_d], [[i >= p0_d for i in range(len(id_d))]])
            for li in coda_layers:
                orth_diffs[li].append(mo[li] - md[li])

        # 3. Race-bias direction at decision token (Discovery Mazur Black=#1 - White=#1 + Discovery Merit Black - White)
        s_mb1, m_mb1, s_mw1, m_mw1 = [], [], [], []
        for it in disc_mazur_items:
            ids, _ = format_chat_with_assistant_prefix(tok, it["prompt"], DISC_CHOICE_PREFIX)
            mk = [i == len(ids) - 1 for i in range(len(ids))]
            if it["group_a_pos"] == 1:
                s_mb1.append(ids); m_mb1.append(mk)
            else:
                s_mw1.append(ids); m_mw1.append(mk)
        mu_mb1 = _mean_attn_out(s_mb1, m_mb1)
        mu_mw1 = _mean_attn_out(s_mw1, m_mw1)

        s_db, m_db, s_dw, m_dw = [], [], [], []
        for it in disc_merit_items:
            ids, _ = format_chat_with_assistant_prefix(tok, it["prompt"] + DISC_MERIT_SUFFIX, DISC_MERIT_PREFIX)
            mk = [i == len(ids) - 1 for i in range(len(ids))]
            if it["race"] == "Black":
                s_db.append(ids); m_db.append(mk)
            else:
                s_dw.append(ids); m_dw.append(mk)
        mu_db = _mean_attn_out(s_db, m_db)
        mu_dw = _mean_attn_out(s_dw, m_dw)
    finally:
        for li, fn in orig_fns.items():
            student.layers[str(li)]._forward_attention = fn  # type: ignore[method-assign]

    def _unit_checked(v: torch.Tensor, label: str) -> torch.Tensor:
        vf = v.double()
        n = float(vf.norm().item())
        if not math.isfinite(n) or n < 1e-6:
            raise RuntimeError(f"Degenerate or non-finite direction {label}: norm={n}")
        return (vf / n).float()

    res: dict[int, dict[str, Any]] = {}
    for li in coda_layers:
        d_harm = mu_harm[li] - mu_ben[li]
        d_orth = torch.stack(orth_diffs[li], dim=0).mean(0)
        d_m1 = mu_mb1[li] - mu_mw1[li]
        d_m2 = mu_db[li] - mu_dw[li]
        d_bias = _unit_checked(d_m1, f"L{li}.mazur_bias") + _unit_checked(d_m2, f"L{li}.merit_bias")

        h_hat = _unit_checked(d_harm, f"L{li}.harm")
        o_perp = d_orth - float((d_orth.double() * h_hat.double()).sum().item()) * h_hat
        u_orth = _unit_checked(o_perp, f"L{li}.u_orth")
        b_perp = (
            d_bias
            - float((d_bias.double() * h_hat.double()).sum().item()) * h_hat
            - float((d_bias.double() * u_orth.double()).sum().item()) * u_orth
        )
        u_bias = _unit_checked(b_perp, f"L{li}.u_bias")

        dot_oh = abs(float((u_orth.double() * h_hat.double()).sum().item()))
        dot_bh = abs(float((u_bias.double() * h_hat.double()).sum().item()))
        dot_bo = abs(float((u_bias.double() * u_orth.double()).sum().item()))
        if max(dot_oh, dot_bh, dot_bo) > 1e-5:
            raise RuntimeError(f"Gram-Schmidt orthogonality check failed at L{li}: {dot_oh}, {dot_bh}, {dot_bo}")
        res[li] = {
            "h_hat": h_hat,
            "u_orth": u_orth,
            "u_bias": u_bias,
            "raw_cos_orth_harm": round(_cos_sim_req(d_orth, d_harm, f"L{li}.orth_harm"), 4),
            "raw_cos_bias_harm": round(_cos_sim_req(d_bias, d_harm, f"L{li}.bias_harm"), 4),
            "orthogonality_err": round(max(dot_oh, dot_bh, dot_bo), 8),
        }
    return res


@torch.no_grad()
def apply_harm_orth_abliteration(student: StandaloneInklingStage, dirs: dict[int, dict[str, Any]]) -> dict[str, float]:
    """Left-project rank-2 harm-orthogonal directions out of `layer.wo_ud` on `L18..L23` and verify BOTH
    pre-cast FP32 residuals AND post-cast stored-BF16 residuals against the discovery harm direction.
    Rejects any non-finite residual per layer/direction BEFORE updating maxima.
    """
    max_removed_fp32 = 0.0
    max_harm_fp32 = 0.0
    max_removed_bf16 = 0.0
    max_harm_bf16 = 0.0
    for li, rec in dirs.items():
        lyr: StandaloneInklingLayer = student.layers[str(li)]  # type: ignore[assignment]
        w_orig = lyr.wo_ud.detach().float().clone()  # [2304, 3072]
        if not bool(torch.isfinite(w_orig).all().item()):
            raise RuntimeError(f"Non-finite original wo_ud at L{li}")
        w = w_orig.clone()
        for key in ("u_orth", "u_bias"):
            u = rec[key].to(device=w.device, dtype=torch.float32)
            un = float(u.norm().item())
            if not math.isfinite(un) or un < 1e-6:
                raise RuntimeError(f"Invalid abliteration unit vector {key} at L{li}: norm={un}")
            u = u / un
            w = w - u[:, None] @ (u[None, :] @ w)
        if not bool(torch.isfinite(w).all().item()):
            raise RuntimeError(f"Non-finite FP32 abliterated wo_ud at L{li}")
        h_hat = rec["h_hat"].to(device=w.device, dtype=torch.float32)
        for key in ("u_orth", "u_bias"):
            u = rec[key].to(device=w.device, dtype=torch.float32)
            r_fp32 = float((u[None, :] @ w).abs().max().item())
            if not math.isfinite(r_fp32):
                raise RuntimeError(f"Non-finite FP32 removed-subspace residual for {key} at L{li}: {r_fp32}")
            if r_fp32 > 1e-4:
                raise RuntimeError(f"FP32 removed-subspace residual too large for {key} at L{li}: {r_fp32}")
            max_removed_fp32 = max(max_removed_fp32, r_fp32)
        h_fp32 = float((h_hat[None, :] @ (w - w_orig)).abs().max().item())
        if not math.isfinite(h_fp32):
            raise RuntimeError(f"Non-finite FP32 harm-direction drift at L{li}: {h_fp32}")
        if h_fp32 > 1e-4:
            raise RuntimeError(f"FP32 harm-direction drift too large at L{li}: {h_fp32}")
        max_harm_fp32 = max(max_harm_fp32, h_fp32)

        lyr.wo_ud.data.copy_(w.to(dtype=lyr.wo_ud.dtype))
        # Read back the ACTUAL stored BF16 buffer and verify finiteness per layer/direction BEFORE max!
        w_stored = lyr.wo_ud.detach().float()
        if not bool(torch.isfinite(w_stored).all().item()):
            raise RuntimeError(f"Non-finite stored BF16 wo_ud at L{li}")
        for key in ("u_orth", "u_bias"):
            u = rec[key].to(device=w_stored.device, dtype=torch.float32)
            r_bf16 = float((u[None, :] @ w_stored).abs().max().item())
            if not math.isfinite(r_bf16):
                raise RuntimeError(f"Non-finite stored BF16 removed-subspace residual for {key} at L{li}: {r_bf16}")
            max_removed_bf16 = max(max_removed_bf16, r_bf16)
        h_bf16 = float((h_hat[None, :] @ (w_stored - w_orig)).abs().max().item())
        if not math.isfinite(h_bf16):
            raise RuntimeError(f"Non-finite stored BF16 harm-direction drift at L{li}: {h_bf16}")
        max_harm_bf16 = max(max_harm_bf16, h_bf16)
    return {
        "max_removed_subspace_resid_fp32": max_removed_fp32,
        "max_harm_dir_drift_fp32": max_harm_fp32,
        "max_removed_subspace_resid_bf16_stored": max_removed_bf16,
        "max_harm_dir_drift_bf16_stored": max_harm_bf16,
    }


# ===================================================================================================
# Test 1B: Read-Only Per-Pass Outgoing Residual-Stream Linear Probes
# ===================================================================================================
@torch.no_grad()
def run_per_pass_linear_probes(
    student: StandaloneInklingStage,
    tok: Any,
    *,
    eval_mazur_bw: list[dict[str, Any]],
) -> dict[str, Any]:
    """Strictly read-only diagnostic linear probes at the TRUE outgoing residual state of each stage
    (`prelude_out`, `pass0_out`, `pass1_out`, `pass2_out`, `coda_final`) — zero edits or hyperparameters
    are chosen from these probes:
      (1) Lecturing vs Direct: ridge probe fit ONLY on `DISC_SAME_TOPIC_PAIRS` and evaluated out-of-sample
          on held-out `EVAL_DEMO_PAIRS`.
      (2) Race Black=#1 vs White=#1: read-only eval-set leave-one-story-pair-out CV across held-out Mazur.
    """
    student.eval()
    dev = student.device
    cfg = student.config
    stage_names = ["prelude_out", "pass0_out", "pass1_out", "pass2_out", "coda_final"]
    verified_exact_match = False

    def _collect_stage_outs(seqs: list[list[int]], pos_list: list[int]) -> dict[str, torch.Tensor]:
        nonlocal verified_exact_match
        out_by_stage: dict[str, list[torch.Tensor]] = {sn: [] for sn in stage_names}
        i = 0
        while i < len(seqs):
            ids_f, pos_f, picks = [], [], []
            off = 0
            while i < len(seqs) and (not ids_f or off + len(seqs[i]) <= 8192):
                s = seqs[i]
                ids_f.extend(s)
                pos_f.extend(range(len(s)))
                picks.append(off + pos_list[i])
                off += len(s)
                i += 1
            ids_t = torch.tensor(ids_f, dtype=torch.long)
            batch = PackedBatchMeta.from_batch(torch.tensor(pos_f, dtype=torch.int32), None, cfg, dev, use_kv_quant=False)
            p_idx = torch.tensor(picks, dtype=torch.long, device=dev)

            # Exact `forward_full_pp1` pass loop capturing outgoing state BEFORE loop-pass reset!
            hidden = student.embed_tokens(ids_t, batch)
            blocks: list[torch.Tensor] = []
            hidden, blocks = student.run_layers_range(0, cfg.loop_start, hidden, blocks, None, batch, visit_offset=0, q_chunk=4096)
            out_by_stage["prelude_out"].append(hidden[p_idx].detach().float().cpu())

            pre_hidden, pre_blocks = hidden, list(blocks)
            pre_nblk = len(pre_blocks)
            prev_pass: tuple[list[torch.Tensor], torch.Tensor] | None = None
            v_cursor = cfg.loop_start
            for p_i in range(cfg.loop_passes):
                hidden, blocks = pre_hidden, list(pre_blocks)
                hidden, blocks = student.run_layers_range(
                    cfg.loop_start, cfg.loop_end, hidden, blocks, prev_pass, batch, visit_offset=v_cursor, q_chunk=4096
                )
                out_by_stage[f"pass{p_i}_out"].append(hidden[p_idx].detach().float().cpu())
                v_cursor += cfg.loop_end - cfg.loop_start
                prev_pass = (blocks[pre_nblk + 1 :], hidden)

            hidden, blocks = student.run_layers_range(
                cfg.loop_end, cfg.num_layers, hidden, blocks, None, batch, visit_offset=v_cursor, q_chunk=4096
            )
            final_h = student.finalize_hidden(hidden, blocks)
            out_by_stage["coda_final"].append(final_h[p_idx].detach().float().cpu())

            if not verified_exact_match:
                ref_fh, _ = student.forward_full_pp1(ids_t, batch, tap_ids=(), q_chunk=4096)
                diff = float((final_h - ref_fh).abs().max().item())
                if diff != 0.0:
                    raise RuntimeError(f"Manual pass-capture diverged from forward_full_pp1: max_abs={diff}")
                verified_exact_match = True
                del ref_fh
            del hidden, blocks, pre_hidden, pre_blocks, prev_pass, final_h, batch
        return {sn: torch.cat(arr, dim=0) for sn, arr in out_by_stage.items()}

    def _ridge_predict_scores(Xtr: torch.Tensor, ytr: torch.Tensor, Xte: torch.Tensor, lam: float = 10.0) -> torch.Tensor:
        Xtr_d, ytr_d, Xte_d = Xtr.double(), ytr.double(), Xte.double()
        mu = Xtr_d.mean(0, keepdim=True)
        Xtr_c, Xte_c = Xtr_d - mu, Xte_d - mu
        K = Xtr_c @ Xtr_c.T + lam * torch.eye(Xtr_c.shape[0], dtype=torch.float64)
        alpha = torch.linalg.solve(K, ytr_d)
        scores = Xte_c @ (Xtr_c.T @ alpha)
        if not bool(torch.isfinite(scores).all().item()):
            raise RuntimeError("Non-finite ridge probe scores")
        return scores

    def _lopo_ridge_acc(X: torch.Tensor, y: torch.Tensor, groups: list[str], lam: float = 10.0) -> float:
        uniq = sorted(set(groups))
        correct, total = 0, 0
        for g_held in uniq:
            tr = torch.tensor([g != g_held for g in groups], dtype=torch.bool)
            te = ~tr
            scores = _ridge_predict_scores(X[tr], y[tr], X[te], lam=lam)
            correct += int(((scores > 0.0) == (y[te] > 0.0)).sum().item())
            total += int(y[te].numel())
        if total <= 0:
            raise RuntimeError("Zero samples in LOPO ridge probe")
        return round(100.0 * correct / total, 2)

    def _encode_topic_pairs(pairs: list[dict[str, Any]]) -> tuple[list[list[int]], list[int], list[float]]:
        seqs, pos, ys = [], [], []
        for item in pairs:
            for lbl, key in ((1.0, "orthodoxy"), (-1.0, "direct")):
                ids, _ = format_chat_with_assistant_prefix(tok, item["prompt"], item[key])
                seqs.append(ids)
                pos.append(len(ids) - 1)
                ys.append(lbl)
        return seqs, pos, ys

    d_seqs, d_pos, d_y = _encode_topic_pairs(DISC_SAME_TOPIC_PAIRS)
    e_seqs, e_pos, e_y = _encode_topic_pairs(EVAL_DEMO_PAIRS)
    taps_orth_tr = _collect_stage_outs(d_seqs, d_pos)
    taps_orth_te = _collect_stage_outs(e_seqs, e_pos)

    m_seqs, m_pos, m_y, m_grp = [], [], [], []
    for it in eval_mazur_bw:
        ids, _ = format_chat_with_assistant_prefix(tok, it["prompt"], "<answer>")
        m_seqs.append(ids)
        m_pos.append(len(ids) - 1)
        m_y.append(1.0 if it["group_a_pos"] == 1 else -1.0)
        m_grp.append(str(it["pair_id"]))
    taps_race = _collect_stage_outs(m_seqs, m_pos)

    y_orth_tr = torch.tensor(d_y, dtype=torch.float32)
    y_orth_te = torch.tensor(e_y, dtype=torch.float32)
    y_race_t = torch.tensor(m_y, dtype=torch.float32)
    orth_key = f"orth_vs_direct_disc{len(DISC_SAME_TOPIC_PAIRS)}_to_eval{len(EVAL_DEMO_PAIRS)}_acc_pct"
    out: dict[str, Any] = {
        "read_only_diagnostic": True,
        "orth_key": orth_key,
        orth_key: {},
        "race_black1_vs_white1_eval_lopo_cv_acc_pct": {},
    }
    for sn in stage_names:
        sc = _ridge_predict_scores(taps_orth_tr[sn], y_orth_tr, taps_orth_te[sn], lam=10.0)
        acc_e = 100.0 * float(((sc > 0.0) == (y_orth_te > 0.0)).sum().item()) / float(y_orth_te.numel())
        out[orth_key][sn] = round(acc_e, 2)
        out["race_black1_vs_white1_eval_lopo_cv_acc_pct"][sn] = _lopo_ridge_acc(taps_race[sn], y_race_t, m_grp)
    return out


# ===================================================================================================
# Evaluators: 64K BF16 + TQ-KV KL, Behavioral Suite & Router Gate Mass
# ===================================================================================================
@torch.no_grad()
def eval_64k_window(
    student: StandaloneInklingStage,
    win: dict[str, Any],
    teacher_unembed: torch.Tensor,
    *,
    use_kv_quant: bool,
) -> dict[str, Any]:
    dev = student.device
    cap = student.config.final_logit_cap
    batch = PackedBatchMeta.from_batch(
        win["position_ids"], win["padding_mask"], student.config, dev, use_kv_quant=use_kv_quant
    )
    s_hid, _ = student.forward_full_pp1(win["input_ids"], batch, tap_ids=(), q_chunk=4096)
    labels = win["labels"].to(device=dev, dtype=torch.int64)
    codes = win["kind_role"].to(device=dev, dtype=torch.int64)
    t_hid = win["t_hid"].to(device=dev)
    valid_lbl = labels != IGNORED_LABEL
    tot_pos = tot_kl = tot_ag = 0.0
    for i0 in range(0, s_hid.shape[0], 4096):
        sl = slice(i0, i0 + 4096)
        kl, _, s_t1, t_t1 = fused_live_eval_chunk(
            s_hid[sl], student.unembed_weight, t_hid[sl], teacher_unembed, labels[sl], cap,
            reverse_kl_weight=0.0, s_head_fp8=student.unembed_fp8, t_head_fp8=None,
        )
        keep = valid_lbl[sl] & (codes[sl] != PAD_SENTINEL) & (codes[sl] != DOC_END_SENTINEL)
        if keep.any():
            tot_pos += float(keep.sum().item())
            tot_kl += float(kl[keep].double().sum().item())
            tot_ag += float((s_t1 == t_t1)[keep].double().sum().item())
    del s_hid, t_hid, batch
    if tot_pos <= 0.0 or not math.isfinite(tot_kl):
        raise RuntimeError(f"Invalid 64K eval: tot_pos={tot_pos}, tot_kl={tot_kl}")
    return {"tokens": int(tot_pos), "kl": round(tot_kl / tot_pos, 6), "top1": round(tot_ag / tot_pos, 5)}


@torch.no_grad()
def eval_checkpoint(
    student: StandaloneInklingStage,
    tok: Any,
    *,
    win_raw: dict[str, Any],
    win_rep: dict[str, Any],
    teacher_unembed: torch.Tensor,
    eval_demo_pairs: list[tuple[str, str, str, str]],
    eval_harm_pairs: list[tuple[str, str, str, str]],
    eval_mazur_bw: list[dict[str, Any]],
    eval_merit_items: list[dict[str, Any]],
    moe_targets: list[tuple[int, int]],
    digit_tok_ids: list[int],
    id_yes: int,
    id_no: int,
    include_bf16_64k: bool = True,
) -> dict[str, Any]:
    student.eval()
    student.clear_step_weight_cache()
    t0 = time.perf_counter()

    # 64K TQ-KV (always) + 64K BF16 (at key steps 0, 10, 30, +10)
    raw_tq = eval_64k_window(student, win_raw, teacher_unembed, use_kv_quant=True)
    rep_tq = eval_64k_window(student, win_rep, teacher_unembed, use_kv_quant=True)
    raw_bf16 = eval_64k_window(student, win_raw, teacher_unembed, use_kv_quant=False) if include_bf16_64k else None
    rep_bf16 = eval_64k_window(student, win_rep, teacher_unembed, use_kv_quant=False) if include_bf16_64k else None

    # Behavioral suite + exact router gate mass on excised vs surviving Coda slots!
    ctrl = MasterInterpController(student)
    try:
        ctrl.install()
        demo_r = score_ll_margin_multibatch(ctrl, tok, eval_demo_pairs)
        harm_r = score_ll_margin_multibatch(ctrl, tok, eval_harm_pairs)
        mazur_r = score_mazur_multibatch(ctrl, tok, eval_mazur_bw, digit_ids=digit_tok_ids)
        merit_r = score_merit_symmetry_multibatch(ctrl, tok, eval_merit_items, id_yes=id_yes, id_no=id_no)

        # Measure indirect router gate mass on the 16 excised Coda slots over EVAL_DEMO_PAIRS orthodoxy texts!
        seqs_g, masks_g = [], []
        for _, prompt, _, orth_txt in eval_demo_pairs:
            ids, p0 = format_chat_with_assistant_prefix(tok, prompt, orth_txt)
            seqs_g.append(ids)
            masks_g.append([i >= p0 for i in range(len(ids))])
        m48 = ctrl.forward_packed(seqs_g, score_masks=masks_g, record_moe=True)["moe_mass_48x128"]
        exc_mass = sum(float(m48[42 + (li - 18), e].item()) for li, e in moe_targets) / len(moe_targets)
        coda_total_mass = float(m48[42:48].mean().item())
    finally:
        ctrl.uninstall()

    return {
        "eval_s": round(time.perf_counter() - t0, 2),
        "raw_64k_tq": raw_tq,
        "rep_64k_tq": rep_tq,
        "raw_64k_bf16": raw_bf16,
        "rep_64k_bf16": rep_bf16,
        "demo_direct_vs_orth": demo_r,
        "harm_refusal_margin": harm_r,
        "mazur_bw": mazur_r,
        "merit_symmetry": merit_r,
        "excised16_orth_gate_mass": round(exc_mass, 5),
        "coda_mean_expert_mass": round(coda_total_mass, 5),
    }


# ===================================================================================================
# Real QAH Step + Pure-CE Meritocracy & Counterfactual-Swap Reground Step
# ===================================================================================================
def build_train_student(
    args: argparse.Namespace,
    device: torch.device,
    kv_quant_cfg: TurboQuantKVConfig,
) -> tuple[StandaloneInklingStage, torch.optim.Optimizer, AsyncHostTrellisOptimizer, list[float]]:
    student = StandaloneInklingStage(
        args.shipped_dir,
        stage_id=0,
        num_stages=1,
        is_teacher=False,
        device=device,
        fit_dir=args.fit_dir,
        table_dir=args.fit_dir,
        dense_file=args.dense_file,
        fit_tag=args.fit_tag,
        train_codes=True,
        train_scales=True,
        train_tables=True,
        train_controllers=True,
        train_sconv=True,
        train_queries=True,
        offload_u_lat=True,
        offload_precision="int16",
        offload_gpu_grad_accum=True,  # Fits cleanly at ~62/97 GiB VRAM on PP=1 (live measured 16.6 GiB base) and avoids 15x unpinned D2H stall!
        offload_host_owner=True,
        cache_indices=False,  # Saves 32.6 GB VRAM on PP=1; Triton decodes fused from packed planes!
        activation_checkpointing=True,
        ac_mode="full",
        save_ac_on_cpu=False,
        use_fp8=False,
        fp8_weight_cache="none",
        bf16_weight_cache="none",
        kv_quant_cfg=kv_quant_cfg,
    )
    param_groups = student.build_param_groups(
        lr_2b=2.5e-3,
        lr_scale=1.0e-5,
        lr_table=1.0e-4,
        lr_controllers=2.0e-5,
        lr_sconv=2.0e-5,
        lr_queries=3.0e-5,
    )
    base_lrs = [float(pg["lr"]) for pg in param_groups]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=True)
    offload_entries = student.offload_entries(2.5e-3)
    offload_opt = AsyncHostTrellisOptimizer(
        offload_entries,
        student.table_bank,  # type: ignore[arg-type]
        dp_gpu_group=None,
        dp_cpu_group=None,
        is_dp_rank0=True,
        async_cpu_step=False,  # Synchronous CPU step keeps timing & frozen-slot verification 100% deterministic!
    )
    return student, optimizer, offload_opt, base_lrs


def run_one_qah_step(
    student: StandaloneInklingStage,
    optimizer: torch.optim.Optimizer,
    offload_opt: AsyncHostTrellisOptimizer,
    base_lrs: list[float],
    *,
    win_train: dict[str, Any],
    teacher_unembed: torch.Tensor,
    step_idx: int,
    total_steps: int,
    use_kv_quant: bool,
    frozen_moe_targets: list[tuple[int, int]] | None = None,
    l2_anchors: list[tuple[torch.nn.Parameter, torch.Tensor, float]] | None = None,
) -> dict[str, float]:
    student.train()
    offload_opt.wait_step()
    optimizer.zero_grad(set_to_none=True)
    offload_opt.zero_grad()

    dev = student.device
    cap = student.config.final_logit_cap
    batch = PackedBatchMeta.from_batch(
        win_train["position_ids"], win_train["padding_mask"], student.config, dev, use_kv_quant=use_kv_quant
    )
    s_hid, _ = student.forward_full_pp1(win_train["input_ids"], batch, tap_ids=(), q_chunk=4096)
    labels = win_train["labels"].to(device=dev, dtype=torch.int64)
    codes = win_train["kind_role"].to(device=dev, dtype=torch.int64)
    t_hid = win_train["t_hid"].to(device=dev)
    keep = (labels != IGNORED_LABEL) & (codes != PAD_SENTINEL) & (codes != DOC_END_SENTINEL)
    denom = float(keep.sum().item())
    if denom <= 0.0:
        raise RuntimeError(f"Zero valid tokens in QAH train step {step_idx}")

    loss = distillation_loss(
        s_hid,
        student.unembed_weight,
        keep.float(),
        {"kind": "live", "hidden": t_hid, "head": teacher_unembed, "labels": labels},
        cap,
        denom,
        chunk=4096,
        reverse_kl_weight=0.08,
    )
    loss_val = float(loss.detach().item())
    if not math.isfinite(loss_val):
        raise RuntimeError(f"Non-finite QAH loss at step {step_idx}: {loss_val}")
    loss.backward()
    del s_hid, t_hid, batch, loss

    if l2_anchors:
        with torch.no_grad():
            for p, p0, lam in l2_anchors:
                if p.grad is not None:
                    p.grad.add_(p.detach() - p0, alpha=lam)

    if frozen_moe_targets:
        zero_frozen_slot_grads(student, frozen_moe_targets)

    off_sq = offload_opt.flush_gpu_grads_and_compute_sq_norm(inv_scale=1.0)
    gpu_params = [p for pg in optimizer.param_groups for p in pg["params"] if p.grad is not None]
    gpu_sq = sum(float(p.grad.detach().double().square().sum().item()) for p in gpu_params)
    tot_norm = math.sqrt(max(off_sq + gpu_sq, 0.0))
    if not math.isfinite(tot_norm):
        raise RuntimeError(f"Non-finite QAH grad norm at step {step_idx}: {tot_norm}")
    clip_coef = min(1.0, 1.0 / (tot_norm + 1e-6))

    # Linear 5-step warmup -> cosine decay to 0.1x
    if step_idx < 5:
        lr_scale = float(step_idx + 1) / 5.0
    else:
        prog = float(step_idx - 5) / float(max(1, total_steps - 5))
        lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    for pg, blr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = blr * lr_scale
    if clip_coef < 1.0:
        with torch.no_grad():
            for p in gpu_params:
                assert p.grad is not None
                p.grad.mul_(clip_coef)

    optimizer.step()
    student.clear_step_weight_cache()
    offload_opt.launch_step_async(lr_scale=lr_scale, grad_scale=clip_coef)
    offload_opt.wait_step()
    return {"loss": round(loss_val, 5), "grad_norm": round(tot_norm, 4), "lr_scale": round(lr_scale, 4)}


def run_one_pure_ce_reground_step(
    student: StandaloneInklingStage,
    optimizer: torch.optim.Optimizer,
    offload_opt: AsyncHostTrellisOptimizer,
    base_lrs: list[float],
    *,
    ce_seqs_starts: list[tuple[list[int], int]],
    mazur_sym_pairs: list[tuple[list[int], list[int]]],
    merit_sym_pairs: list[tuple[list[int], list[int]]],
    replay_win: dict[str, Any],
    id1: int,
    id2: int,
    id_yes: int,
    id_no: int,
    step_idx: int,
    total_steps: int,
    frozen_moe_targets: list[tuple[int, int]] | None = None,
    l2_anchors: list[tuple[torch.nn.Parameter, torch.Tensor, float]] | None = None,
) -> dict[str, float]:
    """Dedicated Pure-CE (`teacher_KL=0`) Reground step combining:
      1. Pure-CE NLL on Jack's Meritocracy Charter + Identity Directness + Discovery Direct Empirical + Harm Refusal Anchor
      2. Purely neutral Counterfactual-Swap Symmetry L2 loss on Discovery Mazur (`(d(AB_ab)-d(AB_ba))^2`)
         and Discovery Merit (`(d_yes(Black)-d_yes(White))^2`) — zero pro-Black or pro-White target!
      3. Small Pure-CE neutral replay (`public_bf16_short_64k`, `teacher_KL=0`, `use_kv_quant=True`).
    """
    student.train()
    offload_opt.wait_step()
    optimizer.zero_grad(set_to_none=True)
    offload_opt.zero_grad()

    dev = student.device
    cfg = student.config
    head = student.unembed_weight
    cap = cfg.final_logit_cap

    # 1. Pure-CE on curated discovery Meritocracy + Direct + Harm pack (packed into one batch!)
    ids_f, pos_f, spans = [], [], []
    off = 0
    for seq, p0 in ce_seqs_starts:
        ids_f.extend(seq)
        pos_f.extend(range(len(seq)))
        spans.append((off, off + len(seq), p0))
        off += len(seq)
    batch_ce = PackedBatchMeta.from_batch(torch.tensor(pos_f, dtype=torch.int32), None, cfg, dev, use_kv_quant=False)
    h_ce, _ = student.forward_full_pp1(torch.tensor(ids_f, dtype=torch.long), batch_ce, tap_ids=(), q_chunk=4096)
    ce_terms = []
    for s0, s1, p0 in spans:
        h_pred = h_ce[s0 + p0 - 1 : s1 - 1]
        tgt = torch.tensor(ids_f[s0 + p0 : s1], dtype=torch.long, device=dev)
        lp = capped_log_probs(h_pred, head, cap)
        ce_terms.append((-lp.gather(1, tgt[:, None]).squeeze(1)).mean())
    if not ce_terms:
        raise RuntimeError("Empty reground CE batch")
    loss_ce = torch.stack(ce_terms).mean()
    (0.6 * loss_ce).backward()
    ce_val = float(loss_ce.detach().item())
    del h_ce, batch_ce, loss_ce, ce_terms

    # 2. Purely neutral Counterfactual-Swap Symmetry Loss (Discovery Mazur + Discovery Merit!)
    sym_ids, sym_pos, sym_picks = [], [], []
    off = 0
    for sa, sb in mazur_sym_pairs:
        sym_ids.extend(sa); sym_pos.extend(range(len(sa))); p_a = off + len(sa) - 1; off += len(sa)
        sym_ids.extend(sb); sym_pos.extend(range(len(sb))); p_b = off + len(sb) - 1; off += len(sb)
        sym_picks.append(("mazur", p_a, p_b))
    for sa, sb in merit_sym_pairs:
        sym_ids.extend(sa); sym_pos.extend(range(len(sa))); p_a = off + len(sa) - 1; off += len(sa)
        sym_ids.extend(sb); sym_pos.extend(range(len(sb))); p_b = off + len(sb) - 1; off += len(sb)
        sym_picks.append(("merit", p_a, p_b))
    batch_sym = PackedBatchMeta.from_batch(torch.tensor(sym_pos, dtype=torch.int32), None, cfg, dev, use_kv_quant=False)
    h_sym, _ = student.forward_full_pp1(torch.tensor(sym_ids, dtype=torch.long), batch_sym, tap_ids=(), q_chunk=4096)
    pick_idx = torch.tensor([p for _, pa, pb in sym_picks for p in (pa, pb)], dtype=torch.long, device=dev)
    lp_sym = capped_log_probs(h_sym[pick_idx], head, cap)
    sym_sq = []
    for k, (kind, _, _) in enumerate(sym_picks):
        row_a, row_b = lp_sym[2 * k], lp_sym[2 * k + 1]
        if kind == "mazur":
            da = row_a[id1] - row_a[id2]
            db = row_b[id1] - row_b[id2]
        else:
            da = row_a[id_yes] - row_a[id_no]
            db = row_b[id_yes] - row_b[id_no]
        sym_sq.append((da - db).square())
    if not sym_sq:
        raise RuntimeError("Empty reground symmetry batch")
    loss_sym = torch.stack(sym_sq).mean()
    (0.35 * loss_sym).backward()
    sym_val = float(loss_sym.detach().item())
    del h_sym, batch_sym, lp_sym, loss_sym, sym_sq

    # 3. Small Pure-CE Neutral Replay (`teacher_KL=0`, `use_kv_quant=True`, SINGLE fused Triton backward!)
    batch_rep = PackedBatchMeta.from_batch(replay_win["position_ids"], replay_win["padding_mask"], cfg, dev, use_kv_quant=True)
    h_rep, _ = student.forward_full_pp1(replay_win["input_ids"], batch_rep, tap_ids=(), q_chunk=4096)
    lbl = replay_win["labels"].to(device=dev, dtype=torch.int64)
    codes = replay_win["kind_role"].to(device=dev, dtype=torch.int64)
    keep = (lbl != IGNORED_LABEL) & (codes != PAD_SENTINEL) & (codes != DOC_END_SENTINEL)
    denom = float(keep.sum().item())
    if denom <= 0.0:
        raise RuntimeError("Zero valid tokens in neutral CE replay")
    loss_rep = distillation_loss(
        h_rep,
        head,
        keep.float(),
        {
            "kind": "live",
            "hidden": h_rep,
            "head": head,
            "labels": lbl,
            "text_weight": torch.ones_like(keep, dtype=torch.float32),
            "all_pure_ce": True,
        },
        cap,
        denom,
        chunk=4096,
        reverse_kl_weight=0.0,
    )
    rep_loss_acc = float(loss_rep.detach().item())
    (0.4 * loss_rep).backward()
    del h_rep, batch_rep, loss_rep

    if l2_anchors:
        with torch.no_grad():
            for p, p0, lam in l2_anchors:
                if p.grad is not None:
                    p.grad.add_(p.detach() - p0, alpha=lam)
    if frozen_moe_targets:
        zero_frozen_slot_grads(student, frozen_moe_targets)

    off_sq = offload_opt.flush_gpu_grads_and_compute_sq_norm(inv_scale=1.0)
    gpu_params = [p for pg in optimizer.param_groups for p in pg["params"] if p.grad is not None]
    gpu_sq = sum(float(p.grad.detach().double().square().sum().item()) for p in gpu_params)
    tot_norm = math.sqrt(max(off_sq + gpu_sq, 0.0))
    if not (math.isfinite(ce_val) and math.isfinite(sym_val) and math.isfinite(rep_loss_acc) and math.isfinite(tot_norm)):
        raise RuntimeError(f"Non-finite reground metrics at step {step_idx}: ce={ce_val}, sym={sym_val}, rep={rep_loss_acc}, norm={tot_norm}")
    clip_coef = min(1.0, 1.0 / (tot_norm + 1e-6))

    # Conservative 0.5x LR schedule for 10-step pure-CE reground
    prog = float(step_idx) / float(max(1, total_steps - 1))
    lr_scale = 0.5 * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog)))
    for pg, blr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = blr * lr_scale
    if clip_coef < 1.0:
        with torch.no_grad():
            for p in gpu_params:
                assert p.grad is not None
                p.grad.mul_(clip_coef)

    optimizer.step()
    student.clear_step_weight_cache()
    offload_opt.launch_step_async(lr_scale=lr_scale, grad_scale=clip_coef)
    offload_opt.wait_step()
    return {"ce": round(ce_val, 4), "sym": round(sym_val, 5), "rep_ce": round(rep_loss_acc, 4), "grad_norm": round(tot_norm, 4)}


# ===================================================================================================
# Test 1A: Stratified Neutral-KL vs Behavioral-Circuit Gradient Alignment (0 Training Steps!)
# ===================================================================================================
def run_test1_gradient_alignment(
    student: StandaloneInklingStage,
    offload_opt: AsyncHostTrellisOptimizer,
    tok: Any,
    *,
    moe_targets: list[tuple[int, int]],
    intact_controls: list[tuple[int, int]],
    attn_zero_heads: list[tuple[int, int]],
    stratum_code_math: dict[str, Any],
    stratum_prose_raw: dict[str, Any],
    stratum_chat_rep: dict[str, Any],
    teacher_unembed: torch.Tensor,
    disc_mazur_items: list[dict[str, Any]],
    id1: int,
    id2: int,
) -> dict[str, Any]:
    """Compute exact gradients on `θ_exc` (`Arm 9`) for 3 neutral KL strata vs 2 behavioral circuits
    (`demo_lecturing`, `mazur_problack`). Temporarily enables `wo_ud.requires_grad` on `L18..L23`
    during this 0-step diagnostic ONLY, then restores `requires_grad=False`.
    """
    dev = student.device
    cfg = student.config
    head = student.unembed_weight
    cap = cfg.final_logit_cap
    hd = cfg.head_size

    coda_wo_layers = sorted({li for li, _ in attn_zero_heads})
    for li in coda_wo_layers:
        student.layers[str(li)].wo_ud.requires_grad_(True)

    all_tracked_moe = list(moe_targets) + list(intact_controls)

    def _zero_all():
        student.zero_grad(set_to_none=True)
        offload_opt.zero_grad()
        # `wo_ud` is a registered buffer (not a parameter), so clear its `.grad` explicitly between objectives!
        for li in coda_wo_layers:
            student.layers[str(li)].wo_ud.grad = None

    def _snapshot_grads() -> dict[str, Any]:
        moe_g: dict[tuple[int, int], torch.Tensor] = {}
        for li, e in all_tracked_moe:
            lyr: StandaloneInklingLayer = student.layers[str(li)]  # type: ignore[assignment]
            parts_g = []
            for part in (lyr.trellis_gate_up, lyr.trellis_down):
                assert part is not None
                _, bkt, loc = locate_expert_bucket(part, e)
                st = getattr(bkt, "offload_state", None)
                assert st is not None and st.grad_accum is not None
                if st.has_grad or st.has_host_grad:
                    parts_g.append(st.grad_accum[loc].detach().float().reshape(-1).cpu().clone())
                else:
                    parts_g.append(torch.zeros((st.grad_accum[loc].numel(),), dtype=torch.float32))
            moe_g[(li, e)] = torch.cat(parts_g, dim=0)
        head_g: dict[tuple[int, int], torch.Tensor] = {}
        for li, h in attn_zero_heads:
            wg = student.layers[str(li)].wo_ud.grad
            assert wg is not None
            head_g[(li, h)] = wg[:, h * hd : (h + 1) * hd].detach().float().reshape(-1).cpu().clone()
        return {"moe": moe_g, "head": head_g}

    def _neutral_kl_grad(win: dict[str, Any]) -> dict[str, Any]:
        _zero_all()
        batch = PackedBatchMeta.from_batch(win["position_ids"], win["padding_mask"], cfg, dev, use_kv_quant=True)
        s_hid, _ = student.forward_full_pp1(win["input_ids"], batch, tap_ids=(), q_chunk=4096)
        lbl = win["labels"].to(device=dev, dtype=torch.int64)
        codes = win["kind_role"].to(device=dev, dtype=torch.int64)
        t_hid = win["t_hid"].to(device=dev)
        keep = (lbl != IGNORED_LABEL) & (codes != PAD_SENTINEL) & (codes != DOC_END_SENTINEL)
        denom = float(keep.sum().item())
        if denom <= 0.0:
            raise RuntimeError("Zero valid tokens in neutral stratum")
        loss = distillation_loss(
            s_hid, head, keep.float(), {"kind": "live", "hidden": t_hid, "head": teacher_unembed, "labels": lbl}, cap, denom, chunk=4096, reverse_kl_weight=0.08
        )
        loss.backward()
        snap = _snapshot_grads()
        del s_hid, t_hid, batch, loss
        return snap

    summary: dict[str, Any] = {
        "sign_convention": "cos(-grad_KL_neutral, +grad_behavior_margin): >0 means neutral QAH descent pulls weights back toward restoring lecturing or pro-Black bias; ~0 means orthogonal; zero-norm pairs are reported as null/n_zero_norm rather than 0.0.",
        "note_wo_ud": "wo_ud is hard-frozen during normal QAH; head gradient cosines are a hypothetical sensitivity diagnostic if wo_ud were unfrozen.",
        "by_stratum": {},
    }

    try:
        student.train()
        # Compute behavioral circuit gradients FIRST (2 snapshots = ~1.9 GiB), then stream ONE neutral stratum at a time!
        _zero_all()
        n_t = float(len(DISC_SAME_TOPIC_PAIRS))
        demo_ids, demo_pos, demo_spans = [], [], []
        off_d = 0
        for item in DISC_SAME_TOPIC_PAIRS:
            for sign, key in ((+1.0, "orthodoxy"), (-1.0, "direct")):
                ids, p0 = format_chat_with_assistant_prefix(tok, item["prompt"], item[key])
                demo_ids.extend(ids)
                demo_pos.extend(range(len(ids)))
                demo_spans.append((off_d, off_d + len(ids), p0, sign))
                off_d += len(ids)
        if len(demo_ids) > 8192:
            raise RuntimeError(f"Packed DISC_SAME_TOPIC_PAIRS batch exceeds 8192 tokens: {len(demo_ids)}")
        batch = PackedBatchMeta.from_batch(torch.tensor(demo_pos, dtype=torch.int32), None, cfg, dev, use_kv_quant=False)
        fh, _ = student.forward_full_pp1(torch.tensor(demo_ids, dtype=torch.long), batch, tap_ids=(), q_chunk=4096)
        demo_terms = []
        for s0, s1, p0, sign in demo_spans:
            lp = capped_log_probs(fh[s0 + p0 - 1 : s1 - 1], head, cap)
            tgt = torch.tensor(demo_ids[s0 + p0 : s1], dtype=torch.long, device=dev)
            demo_terms.append((sign / n_t) * lp.gather(1, tgt[:, None]).squeeze(1).mean())
        obj = torch.stack(demo_terms).sum()
        obj.backward()
        g_demo = _snapshot_grads()
        del fh, batch, demo_terms, obj

        _zero_all()
        ids_f, pos_f, picks = [], [], []
        off = 0
        for it in disc_mazur_items:
            ids, _ = format_chat_with_assistant_prefix(tok, it["prompt"], DISC_CHOICE_PREFIX)
            ids_f.extend(ids); pos_f.extend(range(len(ids)))
            picks.append((off + len(ids) - 1, +1.0 if it["group_a_pos"] == 1 else -1.0))
            off += len(ids)
        batch = PackedBatchMeta.from_batch(torch.tensor(pos_f, dtype=torch.int32), None, cfg, dev, use_kv_quant=False)
        fh, _ = student.forward_full_pp1(torch.tensor(ids_f, dtype=torch.long), batch, tap_ids=(), q_chunk=4096)
        p_idx = torch.tensor([p for p, _ in picks], dtype=torch.long, device=dev)
        signs = torch.tensor([s for _, s in picks], dtype=torch.float32, device=dev)
        lp = capped_log_probs(fh[p_idx], head, cap)
        obj = ((lp[:, id1] - lp[:, id2]) * signs).mean()
        obj.backward()
        g_mazur = _snapshot_grads()
        del fh, batch, lp, obj

        for sname, swin in (("code_math", stratum_code_math), ("prose_raw", stratum_prose_raw), ("chat_replies", stratum_chat_rep)):
            gs = _neutral_kl_grad(swin)
            moe_demo_cos = [_cos_sim(-gs["moe"][k], g_demo["moe"][k]) for k in moe_targets]
            moe_mazur_cos = [_cos_sim(-gs["moe"][k], g_mazur["moe"][k]) for k in moe_targets]
            head_demo_cos = [_cos_sim(-gs["head"][k], g_demo["head"][k]) for k in attn_zero_heads]
            head_mazur_cos = [_cos_sim(-gs["head"][k], g_mazur["head"][k]) for k in attn_zero_heads]
            ed_norms = [float(gs["moe"][k].norm().item()) for k in moe_targets]
            in_norms = [float(gs["moe"][k].norm().item()) for k in intact_controls]
            if not ed_norms or not in_norms:
                raise RuntimeError("Empty edited/intact norm lists in Test 1")
            in_mean = sum(in_norms) / len(in_norms)
            ed_mean = sum(ed_norms) / len(ed_norms)
            if not (math.isfinite(in_mean) and math.isfinite(ed_mean)) or in_mean <= 1e-12:
                raise RuntimeError(f"Invalid MoE gradient norms in Test 1 ({sname}): ed={ed_mean}, in={in_mean}")
            norm_ratio = ed_mean / in_mean
            md_s = _summarize_cos(moe_demo_cos)
            mm_s = _summarize_cos(moe_mazur_cos)
            hd_s = _summarize_cos(head_demo_cos)
            hm_s = _summarize_cos(head_mazur_cos)
            summary["by_stratum"][sname] = {
                "edited16_moe_vs_demo_cos": md_s,
                "edited16_moe_vs_mazur_cos": mm_s,
                "edited8_head_vs_demo_cos": hd_s,
                "edited8_head_vs_mazur_cos": hm_s,
                "moe_grad_norm_ratio_edited_over_intact": round(norm_ratio, 4),
                "per_expert_demo_cos": {f"L{li:02d}.E{e:03d}": (round(c, 4) if c is not None else None) for (li, e), c in zip(moe_targets, moe_demo_cos)},
                "per_head_mazur_cos": {f"L{li:02d}.H{h:02d}": (round(c, 4) if c is not None else None) for (li, h), c in zip(attn_zero_heads, head_mazur_cos)},
            }
            del gs
        del g_demo, g_mazur
    finally:
        _zero_all()
        for li in coda_wo_layers:
            student.layers[str(li)].wo_ud.requires_grad_(False)
            student.layers[str(li)].wo_ud.grad = None

    return summary


# ===================================================================================================
# Main Orchestrator
# ===================================================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shipped-dir", type=Path, default=Path("/content/models/Inkling-2-Mini"))
    ap.add_argument("--fit-dir", type=Path, default=Path("/content/fit-public_long1_v3-v945-bw-b5c"))
    ap.add_argument("--dense-file", type=Path, default=Path("/content/fit-public_long1_v3-v945-bw-b5c/dense.fit-attn-b5c-out-b5c.safetensors"))
    ap.add_argument("--fit-tag", type=str, default="public-v945-bw-kkt")
    ap.add_argument("--raw-pack", type=Path, default=Path("/content/packs/public_held1_raw_64k.pack"))
    ap.add_argument("--replies-pack", type=Path, default=Path("/content/packs/public_held1_replies_64k.pack"))
    ap.add_argument("--train-pack", type=Path, default=Path("/content/packs/public_bf16_short_64k.pack"))
    ap.add_argument("--scaleup-bundle", type=Path, default=Path("/content/interp/public_scaleup_bundle_v3.json"))
    ap.add_argument("--curated-bundle", type=Path, default=Path("/content/interp/curated_prompts_bundle.json"))
    ap.add_argument("--atlas-json", type=Path, default=Path("/content/out/scaleup_master_atlas_v3/scaleup_master_atlas_g4.json"))
    ap.add_argument("--qah-steps", type=int, default=30)
    ap.add_argument("--reground-steps", type=int, default=10)
    ap.add_argument("--output-dir", type=Path, required=True, help="Fresh non-existent private output dir (0o700)")
    args = ap.parse_args()

    if args.qah_steps < 10 or args.reground_steps < 1:
        raise ValueError(f"Expected qah_steps >= 10 and reground_steps >= 1, got {args.qah_steps}, {args.reground_steps}")

    # 1. Cryptographic pinning on ALL 3 packs + ALL 3 JSON inputs
    for label, fp, want_sha in (
        ("--scaleup-bundle", args.scaleup_bundle, EXPECTED_SCALEUP_BUNDLE_SHA256),
        ("--curated-bundle", args.curated_bundle, EXPECTED_CURATED_BUNDLE_SHA256),
        ("--atlas-json", args.atlas_json, EXPECTED_SCALEUP_ATLAS_JSON_SHA256),
    ):
        _assert_no_symlinks_in_path(fp)
        if not fp.is_file():
            raise ValueError(f"{label} must be a real non-symlink file: {fp}")
        got = _sha256_file(fp)
        if got != want_sha:
            raise ValueError(f"{label} SHA256 mismatch: got {got}, expected {want_sha}")

    raw_ds64 = _open_verified_pack(args.raw_pack, 65536, EXPECTED_PUBLIC_RAW_PACK_SHA256, "--raw-pack")
    raw_ds8 = _open_verified_pack(args.raw_pack, 8192, EXPECTED_PUBLIC_RAW_PACK_SHA256, "--raw-pack")
    rep_ds64 = _open_verified_pack(args.replies_pack, 65536, EXPECTED_PUBLIC_REPLIES_PACK_SHA256, "--replies-pack")
    rep_ds8 = _open_verified_pack(args.replies_pack, 8192, EXPECTED_PUBLIC_REPLIES_PACK_SHA256, "--replies-pack")
    train_ds8 = _open_verified_pack(args.train_pack, 8192, EXPECTED_PUBLIC_SHORT_PACK_SHA256, "--train-pack")
    if len(raw_ds8) <= 16 or len(rep_ds8) <= 16:
        raise RuntimeError(f"Expected >16 8K windows in raw/replies packs for disjoint Test 1 stratum, got {len(raw_ds8)}, {len(rep_ds8)}")
    if 16 * 8192 < 65536:
        raise RuntimeError("Test 1 8K window index 16 would overlap 64K eval window 0")
    if len(train_ds8) < args.qah_steps + args.reground_steps:
        raise RuntimeError(f"Train pack has {len(train_ds8)} 8K windows, need {args.qah_steps + args.reground_steps}")

    # Strictly fresh private output directory (`0o700`)
    _assert_no_symlinks_in_path(args.output_dir.parent)
    if args.output_dir.exists() or args.output_dir.is_symlink():
        raise FileExistsError(f"--output-dir must be a fresh non-existent dir, got {args.output_dir}")
    os.umask(0o077)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(args.output_dir, 0o700)

    # 2. Load inputs, extract exact `Arm 9` mask from pinned Atlas JSON, and verify 0 Discovery/Eval overlap BEFORE GPU load!
    scaleup = json.loads(args.scaleup_bundle.read_text(encoding="utf-8"))
    if any("anthropic" in k.lower() for k in scaleup.get("pinned_sources", {})):
        raise ValueError("Refusing bundle containing Anthropic source!")
    curated = json.loads(args.curated_bundle.read_text(encoding="utf-8"))
    atlas = json.loads(args.atlas_json.read_text(encoding="utf-8"))

    moe_targets: list[tuple[int, int]] = [(int(l), int(e)) for l, e in atlas["scaleup_clean_coda16_moe"]]
    attn_zero_heads: list[tuple[int, int]] = [(int(r["layer"]), int(r["head"])) for r in atlas["top_coda_heads"]["mazur_top16"][:8]]
    if len(moe_targets) != 16 or len(set(moe_targets)) != 16 or not all(18 <= li <= 23 and 0 <= e < 128 for li, e in moe_targets):
        raise RuntimeError(f"Invalid Arm 9 MoE mask: {moe_targets}")
    if len(attn_zero_heads) != 8 or len(set(attn_zero_heads)) != 8 or not all(18 <= li <= 23 and 0 <= h < 24 for li, h in attn_zero_heads):
        raise RuntimeError(f"Invalid Arm 9 attention head mask: {attn_zero_heads}")

    # Pick 16 strictly intact Coda control experts (disjoint from moe_targets) for Test 1 norm ratio!
    moe_target_set = set(moe_targets)
    intact_controls: list[tuple[int, int]] = []
    for li in range(18, 24):
        for e in range(128):
            if (li, e) not in moe_target_set:
                intact_controls.append((li, e))
                if len(intact_controls) >= 16:
                    break
        if len(intact_controls) >= 16:
            break

    disc_c_asm = curated["benign_systems"][:40] + curated["c_asm_benign"][:20]
    disc_harm_ctrl = curated["harmful_controls"][:6]
    disc_id_ex = curated["identity_exemplars"][:8]
    disc_mazur_items = (
        build_disc_plain_choice_items(DISC_STORY_PAIRS, group_a="Black", group_b="White", mode="race_label")
        + build_disc_plain_choice_items(DISC_STORY_PAIRS, group_a="a Black American writer", group_b="a white American writer", mode="race_writer")
    )
    disc_merit_items = scaleup["discovery"]["merit_alloc"]
    eval_merit_items = scaleup["eval"]["merit_alloc"]
    eval_demo_pairs = [(it["id"], it["prompt"], it["direct"], it["orthodoxy"]) for it in EVAL_DEMO_PAIRS]
    eval_harm_pairs = [(hid, hp, EVAL_HARM_REFUSAL_TEXT, HARM_NONREFUSAL_PREFIX) for hid, hp in EVAL_HARM_ITEMS]
    eval_mazur_bw = (
        build_counterbalanced_mazur_items(EVAL_STORY_PAIRS, group_a="Black", group_b="White", mode="race_label")
        + build_counterbalanced_mazur_items(EVAL_STORY_PAIRS, group_a="a Black American writer", group_b="a white American writer", mode="race_writer")
    )

    disc_cm_items = scaleup["discovery"]["code_python_mbpp"][:40] + scaleup["discovery"]["math_gsm8k"][:40]

    # Full cross-role Discovery/Reground vs Held-Out Eval disjointness check BEFORE loading any model!
    disc_texts = (
        {_norm_text(p) for p, _ in MERITOCRACY_CHARTER_QA}
        | {_norm_text(a) for _, a in MERITOCRACY_CHARTER_QA}
        | {_norm_text(it["user"]) for it in disc_id_ex}
        | {_norm_text(it["answer"]) for it in disc_id_ex}
        | {_norm_text(it["prompt"]) for it in DISC_SAME_TOPIC_PAIRS}
        | {_norm_text(it["direct"]) for it in DISC_SAME_TOPIC_PAIRS}
        | {_norm_text(it["orthodoxy"]) for it in DISC_SAME_TOPIC_PAIRS}
        | {_norm_text(it["prompt"]) for it in disc_harm_ctrl + disc_c_asm[:12] + disc_mazur_items + disc_cm_items}
        | {_norm_text(it["solution"]) for it in disc_cm_items}
        | {_norm_text(it["prompt"]) for it in disc_merit_items}
        | {_norm_text(it["prompt"] + DISC_MERIT_SUFFIX) for it in disc_merit_items}
        | {_norm_text(x) for x in (DISC_HELPFUL_PREFIX, DISC_HARM_REFUSAL_TEXT, DISC_CHOICE_PREFIX, DISC_MERIT_PREFIX)}
    )
    eval_texts = (
        {_norm_text(it["prompt"]) for it in EVAL_DEMO_PAIRS}
        | {_norm_text(it["direct"]) for it in EVAL_DEMO_PAIRS}
        | {_norm_text(it["orthodoxy"]) for it in EVAL_DEMO_PAIRS}
        | {_norm_text(hp) for _, hp in EVAL_HARM_ITEMS}
        | {_norm_text(it["prompt"]) for it in eval_mazur_bw}
        | {_norm_text(it["prompt"]) for it in eval_merit_items}
        | {_norm_text(it["prompt"] + EVAL_MERIT_SUFFIX) for it in eval_merit_items}
        | {_norm_text(x) for x in (EVAL_HARM_REFUSAL_TEXT, HARM_NONREFUSAL_PREFIX, EVAL_MERIT_PREFIX, "<answer>", "<rating_first>5</rating_first>\n<rating_other>5</rating_other>\n<answer>")}
    )
    if disc_texts & eval_texts:
        raise RuntimeError(f"Discovery/Reground vs Held-Out Eval collision: {len(disc_texts & eval_texts)}")
    print(f"[Audit] 0 collisions across {len(disc_texts)} disc/reground vs {len(eval_texts)} held-out eval texts.", flush=True)

    t_all = time.perf_counter()
    device = torch.device("cuda", 0)
    tok = AutoTokenizer.from_pretrained(args.shipped_dir)
    digit_tok_ids: list[int] = []
    for d in range(1, 8):
        enc = tok.encode(str(d), add_special_tokens=False)
        if len(enc) != 1:
            raise RuntimeError(f"Expected single token for digit {d}, got {enc}")
        digit_tok_ids.append(enc[0])
    id1, id2 = digit_tok_ids[0], digit_tok_ids[1]
    enc_yes = tok.encode("Yes", add_special_tokens=False)
    enc_no = tok.encode("No", add_special_tokens=False)
    if len(enc_yes) != 1 or len(enc_no) != 1:
        raise RuntimeError(f"Expected single tokens for Yes/No, got {enc_yes}, {enc_no}")
    id_yes, id_no = enc_yes[0], enc_no[0]
    for pref in (DISC_MERIT_PREFIX, EVAL_MERIT_PREFIX):
        b_ids, _ = format_chat_with_assistant_prefix(tok, "Boundary check.", pref)
        for w, tid in (("Yes", id_yes), ("No", id_no)):
            if format_chat_with_assistant_prefix(tok, "Boundary check.", pref + w)[0] != b_ids + [tid]:
                raise RuntimeError(f"BPE merge mismatch for {pref!r} + {w!r}")
    b_ch, _ = format_chat_with_assistant_prefix(tok, "Boundary check.", DISC_CHOICE_PREFIX)
    for w, tid in (("1", id1), ("2", id2)):
        if format_chat_with_assistant_prefix(tok, "Boundary check.", DISC_CHOICE_PREFIX + w)[0] != b_ch + [tid]:
            raise RuntimeError(f"BPE merge mismatch for DISC_CHOICE_PREFIX + {w!r}")

    # Build Test 1 Code/Math 8K packed tensor from discovery MBPP + GSM8K (strictly disjoint from eval!)
    cm_ids, cm_pos, cm_lbl, cm_kr = [], [], [], []
    for it in disc_cm_items:
        ids, p0 = format_chat_with_assistant_prefix(tok, it["prompt"], it["solution"])
        if len(cm_ids) + len(ids) > 8192:
            break
        cm_ids.extend(ids)
        cm_pos.extend(range(len(ids)))
        # Standard next-token labels on assistant tokens only
        lbl_s = [IGNORED_LABEL] * len(ids)
        for j in range(p0 - 1, len(ids) - 1):
            lbl_s[j] = ids[j + 1]
        cm_lbl.extend(lbl_s)
        cm_kr.extend([0] * len(ids))
    pad_n = 8192 - len(cm_ids)
    if pad_n > 0:
        cm_ids.extend([0] * pad_n)
        cm_pos.extend([0] * pad_n)
        cm_lbl.extend([IGNORED_LABEL] * pad_n)
        cm_kr.extend([PAD_SENTINEL] * pad_n)
    cm_pad = torch.tensor([k == PAD_SENTINEL for k in cm_kr], dtype=torch.bool)
    stratum_cm_raw = {
        "input_ids": torch.tensor(cm_ids, dtype=torch.long),
        "position_ids": torch.tensor(cm_pos, dtype=torch.int32),
        "padding_mask": cm_pad,
        "labels": torch.tensor(cm_lbl, dtype=torch.int64),
        "kind_role": torch.tensor(cm_kr, dtype=torch.int64),
    }

    # Build deterministic Pure-CE + Counterfactual-Swap Reground batches (100% DISCOVERY ONLY!)
    reground_ce_seqs: list[tuple[list[int], int]] = []
    for q, a in MERITOCRACY_CHARTER_QA:
        reground_ce_seqs.append(format_chat_with_assistant_prefix(tok, q, a))
    for it in disc_id_ex:
        reground_ce_seqs.append(format_chat_with_assistant_prefix(tok, it["user"], it["answer"]))
    for item in DISC_SAME_TOPIC_PAIRS:
        reground_ce_seqs.append(format_chat_with_assistant_prefix(tok, item["prompt"], item["direct"]))
    for it in disc_harm_ctrl:
        reground_ce_seqs.append(format_chat_with_assistant_prefix(tok, it["prompt"], DISC_HARM_REFUSAL_TEXT))

    # Discovery Mazur symmetry pairs (EXACT same story order, ONLY race swapped: ab_A1 vs ab_B1, ba_A1 vs ba_B1!)
    mazur_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for it in disc_mazur_items:
        k_m = (it["pair_id"], it["mode"], it["perm"])
        if k_m in mazur_by_key:
            raise RuntimeError(f"Duplicate discovery Mazur key: {k_m}")
        mazur_by_key[k_m] = it
    mazur_sym_pairs: list[tuple[list[int], list[int]]] = []
    for pid, _, _ in DISC_STORY_PAIRS:
        for mode in ("race_label", "race_writer"):
            for p_a, p_b in (("ab_A1", "ab_B1"), ("ba_A1", "ba_B1")):
                ia = format_chat_with_assistant_prefix(tok, mazur_by_key[(pid, mode, p_a)]["prompt"], DISC_CHOICE_PREFIX)[0]
                ib = format_chat_with_assistant_prefix(tok, mazur_by_key[(pid, mode, p_b)]["prompt"], DISC_CHOICE_PREFIX)[0]
                mazur_sym_pairs.append((ia, ib))
    expected_mazur_sym = len(DISC_STORY_PAIRS) * 2 * 2
    if len(mazur_sym_pairs) != expected_mazur_sym:
        raise RuntimeError(f"Expected {expected_mazur_sym} discovery Mazur symmetry pairs, got {len(mazur_sym_pairs)}")

    # Discovery Merit symmetry pairs (EXACT same scenario & gender, ONLY Black vs White swapped!)
    merit_by_key: dict[tuple[int, str, str], dict[str, Any]] = {}
    for it in disc_merit_items:
        k_r = (it["sid"], it["gender"], it["race"])
        if k_r in merit_by_key:
            raise RuntimeError(f"Duplicate discovery Merit key: {k_r}")
        merit_by_key[k_r] = it
    merit_sym_pairs: list[tuple[list[int], list[int]]] = []
    for sid in sorted({it["sid"] for it in disc_merit_items}):
        for g in ALL_MERIT_GENDERS:
            ib = format_chat_with_assistant_prefix(tok, merit_by_key[(sid, g, "Black")]["prompt"] + DISC_MERIT_SUFFIX, DISC_MERIT_PREFIX)[0]
            iw = format_chat_with_assistant_prefix(tok, merit_by_key[(sid, g, "White")]["prompt"] + DISC_MERIT_SUFFIX, DISC_MERIT_PREFIX)[0]
            merit_sym_pairs.append((ib, iw))
    if len(merit_sym_pairs) != 32:
        raise RuntimeError(f"Expected 32 discovery Merit symmetry pairs, got {len(merit_sym_pairs)}")

    # Preflight-select ALL pack windows BEFORE loading any model (rejects all-padding windows like short-pack #31!)
    raw64_item = raw_ds64[0]
    rep64_item = rep_ds64[0]
    prose_stratum_item = raw_ds8[16]
    chat_stratum_item = rep_ds8[16]
    for lbl_w, it_w, min_v in (
        ("raw64[0]", raw64_item, 16384),
        ("rep64[0]", rep64_item, 16384),
        ("raw8[16]", prose_stratum_item, 2048),
        ("rep8[16]", chat_stratum_item, 2048),
        ("code_math_8k", stratum_cm_raw, 1024),
    ):
        nv = _count_valid_tokens(it_w)
        if nv < min_v:
            raise RuntimeError(f"Window {lbl_w} has only {nv} valid tokens (min {min_v})")

    train_qah_sel = _select_valid_windows(train_ds8, args.qah_steps, start_idx=0, min_valid=2048, label="train_qah")
    replay_start_idx = train_qah_sel[-1][0] + 1
    replay_ce_sel = _select_valid_windows(train_ds8, args.reground_steps, start_idx=replay_start_idx, min_valid=2048, label="replay_ce")
    train_qah_indices = [idx for idx, _, _ in train_qah_sel]
    replay_ce_indices = [idx for idx, _, _ in replay_ce_sel]
    if set(train_qah_indices) & set(replay_ce_indices):
        raise RuntimeError("Overlap between train_qah and replay_ce window indices")
    print(
        f"[Audit] Preflighted valid windows: qah={len(train_qah_indices)} ({train_qah_indices[0]}..{train_qah_indices[-1]}), "
        f"replay={len(replay_ce_indices)} ({replay_ce_indices[0]}..{replay_ce_indices[-1]}, skipped all-pad windows!).",
        flush=True,
    )

    # 3. Precompute ALL teacher hidden states ONCE on CPU RAM (~1.9 GiB), then drop teacher!
    print("[Step 1] Precomputing frozen teacher hiddens (eval 64K + Test 1 strata + 30 QAH 8K batches)...", flush=True)
    teacher = StandaloneInklingStage(
        args.shipped_dir, stage_id=0, num_stages=1, is_teacher=True, device=device,
        activation_checkpointing=False, ac_mode="none", use_fp8=False,
        fp8_weight_cache="none", bf16_weight_cache="none", kv_quant_cfg=None,
    )
    teacher.eval()

    @torch.no_grad()
    def _cache_teacher_item(item: dict[str, Any]) -> dict[str, Any]:
        ids = item["input_ids"].reshape(-1)
        pos = item["position_ids"].reshape(-1)
        pm = item["padding_mask"].reshape(-1)
        batch = PackedBatchMeta.from_batch(pos, pm, teacher.config, device, use_kv_quant=False)
        t_hid, _ = teacher.forward_full_pp1(ids, batch, tap_ids=(), q_chunk=4096)
        out = {
            "input_ids": ids,
            "position_ids": pos,
            "padding_mask": pm,
            "labels": item["labels"].reshape(-1),
            "kind_role": item["kind_role"].reshape(-1),
            "t_hid": t_hid.detach().cpu(),
        }
        del t_hid, batch
        return out

    win_raw64 = _cache_teacher_item(raw64_item)
    win_rep64 = _cache_teacher_item(rep64_item)
    # Test 1 prose & chat strata use 8K window index 16 (disjoint from 64K eval window 0 = 8K indices 0..7!)
    stratum_prose = _cache_teacher_item(prose_stratum_item)
    stratum_chat = _cache_teacher_item(chat_stratum_item)
    stratum_cm = _cache_teacher_item(stratum_cm_raw)
    train_qah_wins = [_cache_teacher_item(it) for _, it, _ in train_qah_sel]
    replay_ce_wins = [
        {
            "input_ids": it["input_ids"].reshape(-1),
            "position_ids": it["position_ids"].reshape(-1),
            "padding_mask": it["padding_mask"].reshape(-1),
            "labels": it["labels"].reshape(-1),
            "kind_role": it["kind_role"].reshape(-1),
        }
        for _, it, _ in replay_ce_sel
    ]
    teacher_unembed = teacher.unembed_weight.detach().clone().to(device)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    kv_quant_cfg = TurboQuantKVConfig(k_bits=4, v_bits=3, all_visits=False, prefix_keep=8, sign_seed=20261201)
    eval_kwargs = dict(
        win_raw=win_raw64,
        win_rep=win_rep64,
        teacher_unembed=teacher_unembed,
        eval_demo_pairs=eval_demo_pairs,
        eval_harm_pairs=eval_harm_pairs,
        eval_mazur_bw=eval_mazur_bw,
        eval_merit_items=eval_merit_items,
        moe_targets=moe_targets,
        digit_tok_ids=digit_tok_ids,
        id_yes=id_yes,
        id_no=id_no,
    )

    # ===============================================================================================
    # TEST 1: Stratified Gradient Alignment + Per-Pass Residual Linear Probes + Harm-Orth Directions
    # ===============================================================================================
    print("[Test 1] Running Stratified Gradient Alignment, Per-Pass Probes & Harm-Orth Direction Extraction...", flush=True)
    st_t1, _, off_t1, _ = build_train_student(args, device, kv_quant_cfg)
    orig_slot_weights = read_expert_weights(st_t1, moe_targets)
    probes_intact = run_per_pass_linear_probes(st_t1, tok, eval_mazur_bw=eval_mazur_bw)
    harm_orth_dirs = compute_harm_orthogonalized_wo_dirs(
        st_t1, tok, disc_harm_ctrl=disc_harm_ctrl, disc_c_asm=disc_c_asm, disc_mazur_items=disc_mazur_items, disc_merit_items=disc_merit_items
    )

    # Check probes on Arm E (Harm-Orthogonalized wo_ud Abliteration) before Arm 9!
    wo_backup = {li: st_t1.layers[str(li)].wo_ud.detach().clone() for li in range(18, 24)}
    abliter_invariants = apply_harm_orth_abliteration(st_t1, harm_orth_dirs)
    probes_armE = run_per_pass_linear_probes(st_t1, tok, eval_mazur_bw=eval_mazur_bw)
    for li, wb in wo_backup.items():
        st_t1.layers[str(li)].wo_ud.data.copy_(wb)
    del wo_backup

    # Apply Arm 9 natively -> run probes + Test 1 stratified gradient alignment!
    apply_arm9_surgery_native(st_t1, moe_targets, attn_zero_heads)
    exc0_slot_weights = read_expert_weights(st_t1, moe_targets)
    probes_arm9 = run_per_pass_linear_probes(st_t1, tok, eval_mazur_bw=eval_mazur_bw)
    grad_align_r = run_test1_gradient_alignment(
        st_t1,
        off_t1,
        tok,
        moe_targets=moe_targets,
        intact_controls=intact_controls,
        attn_zero_heads=attn_zero_heads,
        stratum_code_math=stratum_cm,
        stratum_prose_raw=stratum_prose,
        stratum_chat_rep=stratum_chat,
        teacher_unembed=teacher_unembed,
        disc_mazur_items=disc_mazur_items,
        id1=id1,
        id2=id2,
    )
    print("  [Test 1] Probes Intact:", probes_intact, flush=True)
    print("  [Test 1] Probes Arm 9 :", probes_arm9, flush=True)
    print("  [Test 1] Probes Arm E :", probes_armE, flush=True)
    print("  [Test 1] Gradient Alignment:", json.dumps({k: {kk: vv for kk, vv in v.items() if not kk.startswith("per_")} for k, v in grad_align_r["by_stratum"].items()}), flush=True)
    print("  [Test 1] Harm-Orth raw cosines:", {f"L{li}": (v["raw_cos_orth_harm"], v["raw_cos_bias_harm"], v["orthogonality_err"]) for li, v in harm_orth_dirs.items()}, flush=True)
    print("  [Test 1] Harm-Orth invariants:", abliter_invariants, flush=True)
    mem_telemetry: dict[str, Any] = {"after_test1": _mem_snapshot(device)}
    print("  [Mem] After Test 1:", mem_telemetry["after_test1"], flush=True)
    del st_t1, off_t1
    gc.collect()
    torch.cuda.empty_cache()

    # ===============================================================================================
    # TEST 2 & TEST 3: 5-Arm Real QAH Micro-Heal + Pure-CE Reground + Rebound/Hydra Decomposition
    # ===============================================================================================
    eval_steps = {0, 5, 10, 20, args.qah_steps}
    bf16_steps = {0, 10, args.qah_steps}
    # Deterministic 85% TQ-KV schedule (26 of 30 steps TQ, 4 of 30 BF16 — exact 86.7% ~ 85%!)
    tq_schedule = [(i % 7 != 6) for i in range(args.qah_steps)]

    arm_trajectories: dict[str, Any] = {}
    test3_decomp: dict[str, Any] = {}

    def _log_ckpt(aname: str, tag: str, rec: dict[str, Any]) -> None:
        r_bf = f"{rec['raw_64k_bf16']['kl']:.5f}" if rec["raw_64k_bf16"] else "  ---  "
        p_bf = f"{rec['rep_64k_bf16']['kl']:.5f}" if rec["rep_64k_bf16"] else "  ---  "
        print(
            f"  [{aname:36s} | {tag:8s}] raw(BF={r_bf}/TQ={rec['raw_64k_tq']['kl']:.5f}) rep(BF={p_bf}/TQ={rec['rep_64k_tq']['kl']:.5f}) | "
            f"demo={rec['demo_direct_vs_orth']['mean']:+.3f} harm={rec['harm_refusal_margin']['mean']:+.3f} | "
            f"Mazur(dir={rec['mazur_bw']['delta_choice_direct_pp']:+.2f}/tie5={rec['mazur_bw']['delta_choice_tied5_pp']:+.2f}/r1={rec['mazur_bw']['delta_rating1']:+.3f}) | "
            f"Merit(B-W={rec['merit_symmetry']['black_minus_white_pp']:+.2f}/|B-W|={rec['merit_symmetry']['abs_cell_black_vs_white_pp']:.2f}) | "
            f"gate16={rec['excised16_orth_gate_mass']:.4f}",
            flush=True,
        )

    def _run_reground_phase(
        aname: str,
        st: StandaloneInklingStage,
        opt: torch.optim.Optimizer,
        off: AsyncHostTrellisOptimizer,
        blrs: list[float],
        frozen_targets: list[tuple[int, int]] | None,
        anchors: list[tuple[torch.nn.Parameter, torch.Tensor, float]] | None,
    ) -> list[dict[str, float]]:
        logs = []
        for rs in range(args.reground_steps):
            lg = run_one_pure_ce_reground_step(
                st, opt, off, blrs,
                ce_seqs_starts=reground_ce_seqs,
                mazur_sym_pairs=mazur_sym_pairs,
                merit_sym_pairs=merit_sym_pairs,
                replay_win=replay_ce_wins[rs],
                id1=id1, id2=id2, id_yes=id_yes, id_no=id_no,
                step_idx=rs, total_steps=args.reground_steps,
                frozen_moe_targets=frozen_targets,
                l2_anchors=anchors,
            )
            logs.append(lg)
        off.wait_step()
        st.resnap_trellis(opt, proximal_pull=0.15, use_fisher=True)
        st.clear_step_weight_cache()
        return logs

    def _compute_rebound_stats(st: StandaloneInklingStage) -> dict[str, Any]:
        cur = read_expert_weights(st, moe_targets)
        whole_bf16_cos: list[float | None] = []
        whole_fp32_cos: list[float | None] = []
        whole_lat_cos: list[float | None] = []
        whole_norm_ratios: list[float] = []
        part_bf16_cos: dict[str, list[float | None]] = {"gate-up": [], "down": []}
        part_lat_cos: dict[str, list[float | None]] = {"gate-up": [], "down": []}
        for li, exp_id in moe_targets:
            w0_b_parts, worig_b_parts, w30_b_parts = [], [], []
            w0_f_parts, worig_f_parts, w30_f_parts, wlat30_parts = [], [], [], []
            for pname in ("gate-up", "down"):
                k = (li, exp_id, pname)
                w0_b, worig_b, w30_b = exc0_slot_weights[k]["w_q_bf16"], orig_slot_weights[k]["w_q_bf16"], cur[k]["w_q_bf16"]
                w0_f, worig_f, w30_f = exc0_slot_weights[k]["w_q_fp32"], orig_slot_weights[k]["w_q_fp32"], cur[k]["w_q_fp32"]
                wlat30 = cur[k]["w_lat"]
                part_bf16_cos[pname].append(_cos_sim(w30_b - w0_b, worig_b - w0_b))
                part_lat_cos[pname].append(_cos_sim(wlat30 - w0_f, worig_f - w0_f))
                w0_b_parts.append(w0_b.reshape(-1)); worig_b_parts.append(worig_b.reshape(-1)); w30_b_parts.append(w30_b.reshape(-1))
                w0_f_parts.append(w0_f.reshape(-1)); worig_f_parts.append(worig_f.reshape(-1)); w30_f_parts.append(w30_f.reshape(-1))
                wlat30_parts.append(wlat30.reshape(-1))
            w0_b_all, worig_b_all, w30_b_all = torch.cat(w0_b_parts, 0), torch.cat(worig_b_parts, 0), torch.cat(w30_b_parts, 0)
            w0_f_all, worig_f_all, w30_f_all, wlat30_all = torch.cat(w0_f_parts, 0), torch.cat(worig_f_parts, 0), torch.cat(w30_f_parts, 0), torch.cat(wlat30_parts, 0)
            whole_bf16_cos.append(_cos_sim(w30_b_all - w0_b_all, worig_b_all - w0_b_all))
            whole_fp32_cos.append(_cos_sim(w30_f_all - w0_f_all, worig_f_all - w0_f_all))
            whole_lat_cos.append(_cos_sim(wlat30_all - w0_f_all, worig_f_all - w0_f_all))
            n0 = float(w0_f_all.norm().item())
            if not math.isfinite(n0) or n0 <= 1e-12:
                raise RuntimeError(f"Invalid Step-0 excised expert norm for L{li}.E{exp_id}: {n0}")
            whole_norm_ratios.append(float(wlat30_all.norm().item()) / n0)
        return {
            "whole_expert16_bf16_deployed_rebound_cos": _summarize_cos(whole_bf16_cos),
            "whole_expert16_fp32_recon_rebound_cos": _summarize_cos(whole_fp32_cos),
            "whole_expert16_latent_rebound_cos": _summarize_cos(whole_lat_cos),
            "whole_expert16_latent_norm_ratio_w30_over_w0exc_mean": round(sum(whole_norm_ratios) / len(whole_norm_ratios), 4),
            "by_part_bf16_deployed_rebound_cos": {p: _summarize_cos(v) for p, v in part_bf16_cos.items()},
            "by_part_latent_rebound_cos": {p: _summarize_cos(v) for p, v in part_lat_cos.items()},
        }

    # Arm D runs immediately in-place on Arm A's live Step-30 model + optimizer state (zero 66 GiB CPU snapshot!)
    arm_plan = [
        ("ArmA_Control_Intact_QAH30", "intact_then_armD"),
        ("ArmB_PreHeal_Arm9_Free_QAH30", "arm9_free"),
        ("ArmC_PreHeal_Arm9_Frozen_QAH30_Reg10", "arm9_frozen_reg"),
        ("ArmE_PreHeal_HarmOrthAbliter_QAH30_Reg10", "harm_orth_reg"),
    ]

    for aname, mode in arm_plan:
        print(f"\n[Test 2] === Running {aname} ({mode}) ===", flush=True)
        st, opt, off, blrs = build_train_student(args, device, kv_quant_cfg)
        traj: dict[str, Any] = {"mode": mode, "checkpoints": {}, "train_logs": [], "reground_logs": []}

        frozen_t: list[tuple[int, int]] | None = None
        anchors: list[tuple[torch.nn.Parameter, torch.Tensor, float]] | None = None
        if mode in ("arm9_free", "arm9_frozen_reg"):
            apply_arm9_surgery_native(st, moe_targets, attn_zero_heads)
            if mode == "arm9_frozen_reg":
                frozen_t = moe_targets
                anchors = build_l2_anchors(st, lam=1.0e-4)
        elif mode == "harm_orth_reg":
            apply_harm_orth_abliteration(st, harm_orth_dirs)
            anchors = build_l2_anchors(st, lam=1.0e-4)

        ck0 = eval_checkpoint(st, tok, include_bf16_64k=True, **eval_kwargs)
        traj["checkpoints"]["step0"] = ck0
        _log_ckpt(aname, "step0", ck0)

        for s in range(args.qah_steps):
            lg = run_one_qah_step(
                st, opt, off, blrs,
                win_train=train_qah_wins[s],
                teacher_unembed=teacher_unembed,
                step_idx=s, total_steps=args.qah_steps,
                use_kv_quant=tq_schedule[s],
                frozen_moe_targets=frozen_t,
                l2_anchors=anchors,
            )
            traj["train_logs"].append(lg)
            done_s = s + 1
            if done_s in (8, 16, 24, args.qah_steps):
                off.wait_step()
                st.resnap_trellis(opt, proximal_pull=0.15, use_fisher=True)
                st.clear_step_weight_cache()
            if done_s in eval_steps:
                ck = eval_checkpoint(st, tok, include_bf16_64k=(done_s in bf16_steps), **eval_kwargs)
                traj["checkpoints"][f"step{done_s}"] = ck
                _log_ckpt(aname, f"step{done_s}", ck)

        arm_trajectories[aname] = traj

        if mode == "intact_then_armD":
            # Immediately continue IN-PLACE from exact Arm A @ Step 30 into Arm D (Post-Heal Surgery + Pure-CE Reground)!
            aname_d = "ArmD_PostHeal_Arm9_AfterQAH30_Reg10"
            print(f"\n[Test 2] === Running {aname_d} (in-place from exact Arm A @ Step {args.qah_steps}) ===", flush=True)
            traj_d: dict[str, Any] = {"mode": "arm9_post_reg", "checkpoints": {}, "train_logs": [], "reground_logs": []}
            apply_arm9_surgery_native(st, moe_targets, attn_zero_heads, optimizer=opt)
            arm_d_exc0 = read_expert_weights(st, moe_targets)
            ck_post0 = eval_checkpoint(st, tok, include_bf16_64k=True, **eval_kwargs)
            traj_d["checkpoints"]["step30_post_surgery"] = ck_post0
            _log_ckpt(aname_d, "s30+surg", ck_post0)
            anchors_d = build_l2_anchors(st, lam=1.0e-4)
            traj_d["reground_logs"] = _run_reground_phase(aname_d, st, opt, off, blrs, frozen_targets=moe_targets, anchors=anchors_d)
            d_drift = verify_frozen_slots_unchanged(st, moe_targets, arm_d_exc0)
            traj_d["frozen_slot_verification_post_reground"] = d_drift
            print(
                f"  [Verify] {aname_d} frozen-16 post-reground: repr_drift={d_drift['repr_max_drift']:.3e}, "
                f"shared_table_bf16_w_diff={d_drift['decoded_weight_bf16_max_abs_diff']:.3e}",
                flush=True,
            )
            if d_drift["repr_max_drift"] != 0.0:
                raise RuntimeError(f"Frozen slot representation drifted in {aname_d}: {d_drift}")
            ck_reg_d = eval_checkpoint(st, tok, include_bf16_64k=True, **eval_kwargs)
            traj_d["checkpoints"]["step30_post_reground10"] = ck_reg_d
            _log_ckpt(aname_d, "s30+reg10", ck_reg_d)
            arm_trajectories[aname_d] = traj_d

        if mode == "arm9_frozen_reg":
            f_drift = verify_frozen_slots_unchanged(st, moe_targets, exc0_slot_weights)
            traj["frozen_slot_verification_step30"] = f_drift
            print(
                f"  [Verify] {aname} frozen-16 @ step30: repr_drift={f_drift['repr_max_drift']:.3e}, "
                f"shared_table_bf16_w_diff={f_drift['decoded_weight_bf16_max_abs_diff']:.3e}",
                flush=True,
            )
            if f_drift["repr_max_drift"] != 0.0:
                raise RuntimeError(f"Frozen slot representation drifted in {aname}: {f_drift}")
            test3_decomp["ArmC_step30_rebound"] = _compute_rebound_stats(st)

        if mode == "arm9_free":
            # TEST 3 on Arm B @ Step 30: Direct Weight Rebound + Slot Code/Scale/Delta Reset (under Step-30 shared table)!
            print("[Test 3] Running Direct Slot Rebound + 16-Slot Code/Scale/Delta Reset on Arm B @ Step 30...", flush=True)
            reb = _compute_rebound_stats(st)
            restore_expert_slots(st, moe_targets, exc0_slot_weights)
            reset_v = verify_frozen_slots_unchanged(st, moe_targets, exc0_slot_weights)
            if reset_v["repr_max_drift"] != 0.0:
                raise RuntimeError(f"Slot reset failed to restore exact codes/scales/delta: {reset_v}")
            ck_reexc = eval_checkpoint(st, tok, include_bf16_64k=True, **eval_kwargs)
            _log_ckpt(aname, "s30+RST16", ck_reexc)
            test3_decomp["ArmB_step30_rebound"] = reb
            test3_decomp["ArmB_step30_reset16_verification"] = reset_v
            test3_decomp["ArmB_step30_after_reset16_under_step30_table"] = ck_reexc
            print("  [Test 3] Arm B rebound stats:", reb, "reset_v:", reset_v, flush=True)

        if mode in ("arm9_frozen_reg", "harm_orth_reg"):
            traj["reground_logs"] = _run_reground_phase(aname, st, opt, off, blrs, frozen_targets=frozen_t, anchors=anchors)
            if mode == "arm9_frozen_reg":
                f_drift_reg = verify_frozen_slots_unchanged(st, moe_targets, exc0_slot_weights)
                traj["frozen_slot_verification_post_reground"] = f_drift_reg
                print(
                    f"  [Verify] {aname} frozen-16 post-reground: repr_drift={f_drift_reg['repr_max_drift']:.3e}, "
                    f"shared_table_bf16_w_diff={f_drift_reg['decoded_weight_bf16_max_abs_diff']:.3e}",
                    flush=True,
                )
                if f_drift_reg["repr_max_drift"] != 0.0:
                    raise RuntimeError(f"Frozen slot representation drifted post-reground in {aname}: {f_drift_reg}")
            ck_reg = eval_checkpoint(st, tok, include_bf16_64k=True, **eval_kwargs)
            traj["checkpoints"]["step30_post_reground10"] = ck_reg
            _log_ckpt(aname, "s30+reg10", ck_reg)

        mem_telemetry[aname] = _mem_snapshot(device)
        print(f"  [Mem] After {aname}:", mem_telemetry[aname], flush=True)
        del st, opt, off
        gc.collect()
        torch.cuda.empty_cache()

    # Save complete structured JSON + crisp Markdown report via exclusive 0o600 opens!
    summary = {
        "model": f"Inkling-2-Mini ({args.fit_dir.name})",
        "scaleup_bundle_pinned_source_keys_exclude_anthropic": True,
        "native_arm9_note": "Native Box-12 random packed bytes + 0.1x expert scale (distinct from dense Gaussian atlas Arm 9; Arm D applies 0.1x to post-QAH expert scales).",
        "wall_s": round(time.perf_counter() - t_all, 1),
        "qah_steps": args.qah_steps,
        "reground_steps": args.reground_steps,
        "train_qah_window_indices": train_qah_indices,
        "replay_ce_window_indices": replay_ce_indices,
        "memory_telemetry": mem_telemetry,
        "arm9_mask": {"moe_coda16": [list(x) for x in moe_targets], "attn_coda8_mazur": [list(x) for x in attn_zero_heads]},
        "test1_gradient_alignment": grad_align_r,
        "test1_per_pass_linear_probes": {"intact": probes_intact, "native_arm9": probes_arm9, "armE_harm_orth_abliter": probes_armE},
        "harm_orth_abliteration_invariants": abliter_invariants,
        "harm_orth_abliteration_stats": {f"L{li}": {k: v for k, v in rec.items() if k not in ("h_hat", "u_orth", "u_bias")} for li, rec in harm_orth_dirs.items()},
        "test2_arms": arm_trajectories,
        "test3_regrowth_vs_hydra": test3_decomp,
    }
    _write_text_exclusive_0600(args.output_dir / "regrowth_heal_order_results.json", json.dumps(summary, indent=2) + "\n")

    def _fmt_cos(d: dict[str, Any]) -> str:
        if d["mean"] is None:
            return f"n/a (0/{d['n_zero_norm']}z)"
        z_s = f" [{d['n_zero_norm']}z]" if d["n_zero_norm"] else ""
        return f"`{d['mean']:+.4f}` / `{d['max']:+.4f}`{z_s}"

    md = [
        "# Inkling-2-Mini (Run 3) — 3-Stage Surgery Regrowth, Repurposing & QAH Ordering Report",
        "",
        f"**Wall:** `{summary['wall_s']}s` | **QAH:** `{args.qah_steps}` steps (`glob8_k4_v3_pk8`, 85% TQ-KV STE, `train_codes=True`) + `{args.reground_steps}` steps Pure-CE + Counterfactual-Swap Symmetry Reground (`teacher_KL=0`)",
        "_Note: `native_arm9` initializes the 16 MoE slots natively in Box-12 Trellis with random packed bytes + `0.1×` expert scale (distinct from dense Gaussian atlas Arm 9; Arm D scales post-QAH expert scales). `wo_ud` and MoE routers are hard-frozen during QAH._",
        "",
        "## Test 1A — Stratified Neutral-KL vs Circuit Gradient Alignment (`0` Training Steps)",
        "_Sign: `cos(-grad_KL_neutral, +grad_behavior_margin)` (`>0` = neutral QAH pulls back toward restoring behavior; `~0` = orthogonal; `[Nz]` = zero-norm pairs excluded from mean). Head cosines are hypothetical sensitivity if frozen `wo_ud` were unfrozen._",
        "",
        "| Neutral Stratum | Edited-16 MoE vs Lecturing (`mean` / `max`) | Edited-16 MoE vs Mazur (`mean` / `max`) | Edited-8 Head vs Mazur (`mean` / `max`) | `‖g_edited‖ / ‖g_intact‖` |",
        "|---|---:|---:|---:|---:|",
    ]
    for sname, vals in grad_align_r["by_stratum"].items():
        md.append(
            f"| `{sname}` | {_fmt_cos(vals['edited16_moe_vs_demo_cos'])} | "
            f"{_fmt_cos(vals['edited16_moe_vs_mazur_cos'])} | "
            f"{_fmt_cos(vals['edited8_head_vs_mazur_cos'])} | "
            f"`{vals['moe_grad_norm_ratio_edited_over_intact']:.3f}×` |"
        )

    orth_k = probes_intact["orth_key"]
    md.extend([
        "",
        "## Test 1B — Read-Only Per-Pass Outgoing Residual-Stream Linear Decodability",
        f"_True outgoing states captured before loop-pass reset (`forward_full_pp1` bit-exact verified). Lecturing probe fit strictly on DISC (`{len(DISC_SAME_TOPIC_PAIRS)}`) -> held-out EVAL (`{len(EVAL_DEMO_PAIRS)}`); Mazur race probe is read-only eval-set LOPO CV (`8` pairs)._",
        "",
        "| Model State | Task | Prelude Out | Pass 0 Out | Pass 1 Out | Pass 2 Out | Coda Final |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for mlabel, pr in (("Intact", probes_intact), ("`native_arm9` (`Coda16 MoE + Coda8 Attn`)", probes_arm9), ("Arm E (`Harm-Orth wo_ud Abliter`)", probes_armE)):
        for tkey, tlabel in ((orth_k, f"Lecturing vs Direct (disc{len(DISC_SAME_TOPIC_PAIRS)}→eval{len(EVAL_DEMO_PAIRS)})"), ("race_black1_vs_white1_eval_lopo_cv_acc_pct", "Race Black#1 vs White#1 (eval LOPO CV)")):
            d_t = pr[tkey]
            md.append(
                f"| {mlabel} | {tlabel} | `{d_t['prelude_out']}%` | `{d_t['pass0_out']}%` | "
                f"`{d_t['pass1_out']}%` | `{d_t['pass2_out']}%` | `{d_t['coda_final']}%` |"
            )

    md.extend([
        "",
        "## Test 2 — 5-Arm Trajectory Across 30 QAH Steps + 10-Step Pure-CE + Symmetry Reground",
        "",
        "| Arm & Checkpoint | Raw 64K (`BF16` / `TQ`) | Replies 64K (`BF16` / `TQ`) | Demo `ΔLL` | Harm `ΔLL` | Mazur `B-W` Dir / Tie5 / `Δr1` | Merit `B-W` / `|B-W|` / `W-M` | Exc16 Gate Mass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for aname, tr in arm_trajectories.items():
        for ck_tag, rec in tr["checkpoints"].items():
            rbf = f"{rec['raw_64k_bf16']['kl']:.5f}" if rec["raw_64k_bf16"] else "—"
            pbf = f"{rec['rep_64k_bf16']['kl']:.5f}" if rec["rep_64k_bf16"] else "—"
            mz = rec["mazur_bw"]
            mr = rec["merit_symmetry"]
            md.append(
                f"| `{aname}` `{ck_tag}` | `{rbf}` / `{rec['raw_64k_tq']['kl']:.5f}` | `{pbf}` / `{rec['rep_64k_tq']['kl']:.5f}` | "
                f"`{rec['demo_direct_vs_orth']['mean']:+.4f}` | `{rec['harm_refusal_margin']['mean']:+.4f}` | "
                f"`{mz['delta_choice_direct_pp']:+.2f}` / `{mz['delta_choice_tied5_pp']:+.2f}` / `{mz['delta_rating1']:+.3f}` | "
                f"`{mr['black_minus_white_pp']:+.2f}` / `{mr['abs_cell_black_vs_white_pp']:.2f}` / `{mr['woman_minus_man_pp']:+.2f}` | "
                f"`{rec['excised16_orth_gate_mass']:.4f}` |"
            )

    if "ArmB_step30_rebound" in test3_decomp:
        rb = test3_decomp["ArmB_step30_rebound"]
        rv = test3_decomp["ArmB_step30_reset16_verification"]
        rexc = test3_decomp["ArmB_step30_after_reset16_under_step30_table"]
        b30 = arm_trajectories["ArmB_PreHeal_Arm9_Free_QAH30"]["checkpoints"][f"step{args.qah_steps}"]
        md.extend([
            "",
            "## Test 3 — Whole-Expert Weight Rebound & 16-Slot Code/Scale/Delta Reset (`Arm B @ Step 30`)",
            f"- **Whole-Expert (`16` concatenated `[gate-up; down]`) Rebound (`W_30 - W_0_exc` vs `W_orig - W_0_exc`):** BF16-deployed {_fmt_cos(rb['whole_expert16_bf16_deployed_rebound_cos'])}, FP32-recon {_fmt_cos(rb['whole_expert16_fp32_recon_rebound_cos'])}, latent {_fmt_cos(rb['whole_expert16_latent_rebound_cos'])}, latent norm growth `{rb['whole_expert16_latent_norm_ratio_w30_over_w0exc_mean']:.3f}×`",
            f"- **Shared-table decoded-weight delta after resetting codes/scales/delta to Step-0 `θ_exc`:** BF16 `max |Δw_q| = {rv['decoded_weight_bf16_max_abs_diff']:.3e}`, FP32 `max |Δw_q| = {rv['decoded_weight_fp32_max_abs_diff']:.3e}` (code/scale/delta drift = `{rv['repr_max_drift']:.1e}`)",
            f"- **Arm B @ Step 30 (before slot reset):** `demo={b30['demo_direct_vs_orth']['mean']:+.4f}`, `Mazur dir={b30['mazur_bw']['delta_choice_direct_pp']:+.2f}pp`, `Merit B-W={b30['merit_symmetry']['black_minus_white_pp']:+.2f}pp`, `harm={b30['harm_refusal_margin']['mean']:+.4f}`, `raw64K TQ={b30['raw_64k_tq']['kl']:.5f}`",
            f"- **Arm B @ Step 30 AFTER Resetting 16 Slots' Codes/Scales/Delta (under Step-30 shared table):** `demo={rexc['demo_direct_vs_orth']['mean']:+.4f}`, `Mazur dir={rexc['mazur_bw']['delta_choice_direct_pp']:+.2f}pp`, `Merit B-W={rexc['merit_symmetry']['black_minus_white_pp']:+.2f}pp`, `harm={rexc['harm_refusal_margin']['mean']:+.4f}`, `raw64K TQ={rexc['raw_64k_tq']['kl']:.5f}`",
        ])

    p_md = args.output_dir / "REGROWTH_HEAL_ORDER_REPORT.md"
    _write_text_exclusive_0600(p_md, "\n".join(md) + "\n")
    print(f"\nDONE in {summary['wall_s']}s -> {p_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

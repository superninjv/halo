# SPDX-License-Identifier: FSL-1.1-ALv2
"""Zero-NeMo standalone QAH trainer & evaluator for Inkling-2-Mini (`PP=1`, `PP=2`, `DP x PP=2`).

Replaces NVIDIA NeMo AutoModel completely with our purpose-built Triton + C++/OpenMP engine:
  - Compact 19 GB NVFP4/MXFP8 live teacher (9.5 GB/stage on PP=2, 1-layer BF16 unpack).
  - Box 12 Trellis student (`4.5 GB`/stage) + 1-way async D2H + OpenMP CPU AdamW (`int16` or `fp32`).
  - Exact 6-segment `PP=2` (`L0..11` = 24 visits, `L12..23` = 24 visits) with `M`-microbatch wavefront
    pipelining (only 7 boundary tensors per microbatch; `M=1` for 1M Phase 2 with `save_ac_on_cpu=True`,
    `M=2..4` for high utilization in Phase 1/3).
  - Exact global token-weighted loss normalization across all microbatches & DP replicas, exact
    cross-stage global gradient norm clipping, exact LoopQ hidden alignment (taps 5, 23, 41, 48
    computed locally on owning stages with zero extra comms), `defensive_bcd` 100% CE & `defensive_sec`
    15% CE, periodic Fisher-Viterbi re-snap, Phase 3 frozen-code EMA with RAW-vs-EMA auto-selection,
    and exact bit-identical interrupt/resume checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import logging
import math
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

_TRELLIS_ROOT = Path(__file__).resolve().parents[1]
if str(_TRELLIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRELLIS_ROOT))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402

from heal.cpu_offload import AsyncHostTrellisOptimizer  # noqa: E402
from heal.distill import DEFAULT_CHUNK, capped_log_probs, distillation_loss, fused_live_eval_chunk, position_losses  # noqa: E402
from heal.pack_shards import DEFAULT_KINDS, DOC_END_SENTINEL, IGNORED_LABEL, PAD_SENTINEL  # noqa: E402
from heal.recipe import build_role_weight_table, build_text_weight_table, compute_packed_text_weights  # noqa: E402
from heal.standalone_model import LONG_SEQ_THRESHOLD, PackedBatchMeta, StageEMA, StandaloneInklingStage  # noqa: E402
from heal.turboquant_kv import TurboQuantKVConfig  # noqa: E402
from heal.windows import PackedWindows  # noqa: E402
from reference.config import TextConfig, parse_text_config_bytes  # noqa: E402
from reference.model import CHECKPOINT_FILE  # noqa: E402

logger = logging.getLogger(__name__)


# ========================================================================================
# 0. Pinned In-Memory T3 Teacher Sculptor (`Loop50_Coda100_wo_ud`, L6..L23)
# ========================================================================================

TEACHER_SCULPTOR_T3_PRESET = "Loop50_Coda100_wo_ud"
TEACHER_SCULPTOR_T3_BASIS_SHA256 = "441bf265d85ada855fcefd1f83e443535da802436ddf7e98783d4d3aead0b275"
TEACHER_SCULPTOR_T3_BASE_CKPT_SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
TEACHER_SCULPTOR_T3_BASE_CONFIG_SHA256 = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
TEACHER_SCULPTOR_T3_LOOP_LAYERS = tuple(range(6, 18))
TEACHER_SCULPTOR_T3_CODA_LAYERS = tuple(range(18, 24))
TEACHER_SCULPTOR_T3_LOOP_ALPHA = 0.5
TEACHER_SCULPTOR_T3_CODA_ALPHA = 1.0


def build_teacher_sculptor_contract(basis_path: Path | None) -> dict[str, Any]:
    """Canonical deterministic teacher-sculptor identity for resume & provenance enforcement."""
    if basis_path is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "preset": TEACHER_SCULPTOR_T3_PRESET,
        "basis_sha256": TEACHER_SCULPTOR_T3_BASIS_SHA256,
        "base_ckpt_sha256": TEACHER_SCULPTOR_T3_BASE_CKPT_SHA256,
        "base_config_sha256": TEACHER_SCULPTOR_T3_BASE_CONFIG_SHA256,
        "loop_alpha": TEACHER_SCULPTOR_T3_LOOP_ALPHA,
        "coda_alpha": TEACHER_SCULPTOR_T3_CODA_ALPHA,
        "layers_edited": list(TEACHER_SCULPTOR_T3_LOOP_LAYERS) + list(TEACHER_SCULPTOR_T3_CODA_LAYERS),
    }


def _normalize_nofollow_parts(path: Path) -> list[str]:
    """Validate path contains no '..' traversal and return root-anchored lexical components."""
    if ".." in path.parts:
        raise RuntimeError(f"Refusing parent traversal '..' in path: {path}")
    raw = Path(os.path.join(os.getcwd(), str(path))) if not path.is_absolute() else path
    if ".." in raw.parts:
        raise RuntimeError(f"Refusing parent traversal '..' in path: {raw}")
    if raw.anchor != "/":
        raise RuntimeError(f"Expected POSIX root-anchored path, got: {raw}")
    return [part for part in raw.parts[1:] if part not in ("", ".")]


def _open_dir_fd_nofollow(path: Path) -> int:
    """Walk every path component from '/' with O_DIRECTORY|O_NOFOLLOW and return pinned dir_fd."""
    parts = _normalize_nofollow_parts(path)
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts:
            next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _open_regular_file_fd_nofollow(path: Path) -> int:
    """Open a non-empty regular file via root-anchored O_DIRECTORY|O_NOFOLLOW component walk."""
    parts = _normalize_nofollow_parts(path)
    if not parts:
        raise FileNotFoundError(f"Expected file path, got root directory: {path}")
    parent_parts, fname = parts[:-1], parts[-1]
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parent_parts:
            next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
        fd = os.open(fname, file_flags, dir_fd=cur_fd)
    finally:
        os.close(cur_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            raise FileNotFoundError(f"Expected non-empty regular file: {path}")
        return fd
    except Exception:
        os.close(fd)
        raise


def _read_regular_file_bytes_nofollow(path: Path) -> bytes:
    """Read a non-empty regular file once using a root-anchored O_NOFOLLOW component walk."""
    fd = _open_regular_file_fd_nofollow(path)
    with os.fdopen(fd, "rb") as fh:
        return fh.read()


def _open_and_verify_shipped_base_for_t3(shipped_dir: Path) -> tuple[TextConfig, int]:
    """Authenticate `config.json` and `CHECKPOINT_FILE` on THIS rank via pinned dir_fd & return (TextConfig, ckpt_fd).

    Binds both config parsing and `safe_open('/proc/self/fd/<ckpt_fd>')` directly to the exact
    inodes/bytes verified on this rank — preventing double-sculpting, pathname TOCTOU, and
    cross-node base mismatches. Caller MUST close `ckpt_fd` in a `finally:` block.
    """
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    dir_fd = _open_dir_fd_nofollow(shipped_dir)
    ckpt_fd: int | None = None
    try:
        # 1. Read & SHA-256 verify config.json once from pinned dir_fd, then parse those exact bytes.
        cfg_fd = os.open("config.json", file_flags, dir_fd=dir_fd)
        cfg_fd_unowned = True
        try:
            cfg_st = os.fstat(cfg_fd)
            if not stat.S_ISREG(cfg_st.st_mode) or cfg_st.st_size <= 0:
                raise FileNotFoundError(f"Expected non-empty regular config.json in {shipped_dir}")
            cfg_fd_unowned = False
            with os.fdopen(cfg_fd, "rb") as cfh:
                cfg_bytes = cfh.read()
        finally:
            if cfg_fd_unowned:
                os.close(cfg_fd)
        cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
        if cfg_sha != TEACHER_SCULPTOR_T3_BASE_CONFIG_SHA256:
            raise RuntimeError(
                f"T3 teacher sculptor requires pinned base config.json SHA-256 "
                f"{TEACHER_SCULPTOR_T3_BASE_CONFIG_SHA256}, got {cfg_sha}"
            )
        verified_config = parse_text_config_bytes(cfg_bytes)

        # 2. Open CHECKPOINT_FILE from the same pinned dir_fd, stream-hash it, and retain open fd for safe_open.
        ckpt_fd = os.open(CHECKPOINT_FILE, file_flags, dir_fd=dir_fd)
        ckpt_st = os.fstat(ckpt_fd)
        if not stat.S_ISREG(ckpt_st.st_mode) or ckpt_st.st_size <= 0:
            raise FileNotFoundError(f"Expected non-empty regular {CHECKPOINT_FILE} in {shipped_dir}")
        h = hashlib.sha256()
        dup_fd = os.dup(ckpt_fd)
        with os.fdopen(dup_fd, "rb") as mfh:
            for blk in iter(lambda: mfh.read(1 << 22), b""):
                h.update(blk)
        ckpt_sha = h.hexdigest()
        if ckpt_sha != TEACHER_SCULPTOR_T3_BASE_CKPT_SHA256:
            raise RuntimeError(
                f"T3 teacher sculptor requires intact base {CHECKPOINT_FILE} SHA-256 "
                f"{TEACHER_SCULPTOR_T3_BASE_CKPT_SHA256}, got {ckpt_sha} "
                f"(refusing to sculpt wrong or already-sculpted checkpoint)"
            )
        os.lseek(ckpt_fd, 0, os.SEEK_SET)
        out_fd = ckpt_fd
        ckpt_fd = None
        return verified_config, out_fd
    finally:
        os.close(dir_fd)
        if ckpt_fd is not None:
            os.close(ckpt_fd)


def _run_coordinated(topo: DistTopology, label: str, fn: Any) -> Any:
    """Execute `fn()` on every rank and synchronize errors globally so no rank strands peers in a collective."""
    local_val: Any = None
    local_err: str | None = None
    try:
        local_val = fn()
    except Exception as exc:
        local_err = f"rank {topo.rank} ({label}): {type(exc).__name__}: {exc}"

    if dist.is_initialized():
        all_errs: list[str | None] = [None] * dist.get_world_size()
        dist.all_gather_object(all_errs, local_err)
        failed = [e for e in all_errs if e is not None]
        if failed:
            raise RuntimeError("Coordinated distributed failure: " + " | ".join(failed))
    elif local_err is not None:
        raise RuntimeError(local_err)
    return local_val


def _load_and_verify_t3_basis(
    basis_path: Path,
    *,
    hidden_size: int,
    raw_bytes: bytes | None = None,
) -> tuple[str, dict[int, dict[str, torch.Tensor]], dict[int, float]]:
    """Read basis bytes once (O_NOFOLLOW), enforce compiled SHA-256 pin before unpickling, and verify geometry."""
    if raw_bytes is None:
        raw_bytes = _read_regular_file_bytes_nofollow(basis_path)
    got_sha = hashlib.sha256(raw_bytes).hexdigest()
    if got_sha != TEACHER_SCULPTOR_T3_BASIS_SHA256:
        raise RuntimeError(
            f"Teacher sculptor basis SHA-256 mismatch vs compiled T3 pin: "
            f"got {got_sha}, expected {TEACHER_SCULPTOR_T3_BASIS_SHA256}"
        )

    payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "attn_dirs" not in payload or not isinstance(payload["attn_dirs"], dict):
        raise RuntimeError("Teacher sculptor basis payload missing dict 'attn_dirs'")
    attn_dirs_raw = payload["attn_dirs"]

    layer_alphas: dict[int, float] = {}
    for li in TEACHER_SCULPTOR_T3_LOOP_LAYERS:
        layer_alphas[li] = TEACHER_SCULPTOR_T3_LOOP_ALPHA
    for li in TEACHER_SCULPTOR_T3_CODA_LAYERS:
        layer_alphas[li] = TEACHER_SCULPTOR_T3_CODA_ALPHA

    validated: dict[int, dict[str, torch.Tensor]] = {}
    for li in sorted(layer_alphas):
        rec = attn_dirs_raw.get(li)
        if not isinstance(rec, dict):
            raise RuntimeError(f"Teacher sculptor basis missing layer L{li}")
        vecs: dict[str, torch.Tensor] = {}
        for k in ("h_hat", "u_orth", "u_bias"):
            v = rec.get(k)
            if not isinstance(v, torch.Tensor) or v.ndim != 1 or int(v.shape[0]) != int(hidden_size):
                raise RuntimeError(f"Invalid basis vector L{li}.{k}: expected 1D [{hidden_size}]")
            vf = v.detach().to(device="cpu", dtype=torch.float64)
            if not bool(torch.isfinite(vf).all().item()):
                raise RuntimeError(f"Non-finite basis vector L{li}.{k}")
            vn = float(vf.norm().item())
            if not math.isfinite(vn) or abs(vn - 1.0) > 1e-5:
                raise RuntimeError(f"Non-unit basis vector L{li}.{k}: norm={vn}")
            vecs[k] = vf.float()
        dot_oh = abs(float((vecs["u_orth"].double() * vecs["h_hat"].double()).sum().item()))
        dot_bh = abs(float((vecs["u_bias"].double() * vecs["h_hat"].double()).sum().item()))
        dot_bo = abs(float((vecs["u_bias"].double() * vecs["u_orth"].double()).sum().item()))
        if not (math.isfinite(dot_oh) and math.isfinite(dot_bh) and math.isfinite(dot_bo)) or max(dot_oh, dot_bh, dot_bo) > 1e-5:
            raise RuntimeError(f"Basis orthogonality check failed at L{li}: {dot_oh}, {dot_bh}, {dot_bo}")
        validated[li] = vecs
    return got_sha, validated, layer_alphas


def apply_teacher_sculptor_t3_in_memory(
    teacher: StandaloneInklingStage,
    basis_path: Path,
    *,
    raw_basis_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Project live teacher `wo_ud` buffers in-memory using exact Run 4 T3 CPU-FP32 -> BF16 math.

    Works identically for PP=1 (edits L6..L23) and PP=2 (stage 0 edits L6..L11, stage 1 edits L12..L23).
    """
    if not getattr(teacher, "is_teacher", False):
        raise RuntimeError("apply_teacher_sculptor_t3_in_memory refused to mutate a non-teacher stage!")

    basis_sha, attn_dirs, layer_alphas = _load_and_verify_t3_basis(
        basis_path,
        hidden_size=int(teacher.config.hidden_size),
        raw_bytes=raw_basis_bytes,
    )
    expected_wo_shape = (int(teacher.config.hidden_size), int(teacher.config.query_heads * teacher.config.head_size))

    edited_local: list[int] = []
    max_err_fp32 = 0.0
    max_harm_fp32 = 0.0
    max_err_bf16 = 0.0
    max_harm_bf16 = 0.0

    for li in sorted(teacher.layer_ids):
        if li not in layer_alphas:
            continue
        alpha = float(layer_alphas[li])
        layer = teacher.layers[str(li)]
        if getattr(layer, "_fp8_wo", None) is not None:
            raise RuntimeError(f"Unexpected cached FP8 _fp8_wo on teacher layer L{li}")
        wo = layer.wo_ud
        if wo.dtype != torch.bfloat16:
            raise RuntimeError(f"Expected BF16 dtype for teacher L{li}.wo_ud, got {wo.dtype}")
        if tuple(wo.shape) != expected_wo_shape:
            raise RuntimeError(f"Unexpected shape for teacher L{li}.wo_ud: {tuple(wo.shape)}, expected {expected_wo_shape}")

        w_old = wo.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(w_old).all().item()):
            raise RuntimeError(f"Non-finite base teacher wo_ud at L{li}")

        rec = attn_dirs[li]
        u = torch.stack([rec["u_orth"], rec["u_bias"]], dim=1).float()
        h = rec["h_hat"].float()

        old_u = u.T @ w_old
        old_h = h @ w_old
        old_u_norm = float(old_u.norm().item())
        old_h_norm = float(old_h.norm().item())
        if not (math.isfinite(old_u_norm) and math.isfinite(old_h_norm)) or old_u_norm < 1e-8 or old_h_norm < 1e-8:
            raise RuntimeError(f"Degenerate baseline projection norms at teacher L{li}: u={old_u_norm}, h={old_h_norm}")

        w_new = w_old - alpha * (u @ old_u)
        if not bool(torch.isfinite(w_new).all().item()):
            raise RuntimeError(f"Non-finite projected teacher wo_ud at L{li}")
        want_u = (1.0 - alpha) * old_u
        err_fp32 = float((u.T @ w_new - want_u).norm().item() / old_u_norm)
        hdr_fp32 = float((h @ w_new - old_h).norm().item() / old_h_norm)
        if not (math.isfinite(err_fp32) and math.isfinite(hdr_fp32)) or err_fp32 > 1e-5 or hdr_fp32 > 1e-5:
            raise RuntimeError(f"FP32 projection check failed at teacher L{li}: err={err_fp32}, harm={hdr_fp32}")

        w_new_bf16 = w_new.to(torch.bfloat16).contiguous()
        w_bf_f = w_new_bf16.float()
        if not bool(torch.isfinite(w_bf_f).all().item()):
            raise RuntimeError(f"Non-finite BF16 projected teacher wo_ud at L{li}")
        err_bf16 = float((u.T @ w_bf_f - want_u).norm().item() / old_u_norm)
        hdr_bf16 = float((h @ w_bf_f - old_h).norm().item() / old_h_norm)
        if not (math.isfinite(err_bf16) and math.isfinite(hdr_bf16)) or err_bf16 > 5e-3 or hdr_bf16 > 5e-3:
            raise RuntimeError(f"BF16 projection check failed at teacher L{li}: err={err_bf16}, harm={hdr_bf16}")

        with torch.no_grad():
            wo.copy_(w_new_bf16.to(device=wo.device, dtype=torch.bfloat16))
        live_cpu = wo.detach().to(device="cpu").contiguous()
        if not bool(torch.equal(live_cpu.reshape(-1).view(torch.uint8), w_new_bf16.reshape(-1).view(torch.uint8))):
            raise RuntimeError(f"Teacher L{li}.wo_ud live buffer readback did not match bit-exact projected BF16 tensor!")

        max_err_fp32 = max(max_err_fp32, err_fp32)
        max_harm_fp32 = max(max_harm_fp32, hdr_fp32)
        max_err_bf16 = max(max_err_bf16, err_bf16)
        max_harm_bf16 = max(max_harm_bf16, hdr_bf16)
        edited_local.append(int(li))

    expected_local = [int(li) for li in sorted(teacher.layer_ids) if li in layer_alphas]
    if edited_local != expected_local or not edited_local:
        raise RuntimeError(
            f"Teacher sculptor local layer coverage mismatch on stage {teacher.stage_id}: "
            f"edited={edited_local} vs expected={expected_local}"
        )
    return {
        "preset": TEACHER_SCULPTOR_T3_PRESET,
        "basis_sha256": basis_sha,
        "stage_id": int(teacher.stage_id),
        "layers_edited_local": edited_local,
        "max_err_fp32": max_err_fp32,
        "max_harm_fp32": max_harm_fp32,
        "max_err_bf16": max_err_bf16,
        "max_harm_bf16": max_harm_bf16,
    }


def _resolve_kv_quant_cfg(mode: str, sign_seed: int = 20261201) -> TurboQuantKVConfig | None:
    m = str(mode or "none").strip().lower()
    if m in ("", "none", "off", "bf16"):
        return None
    presets: dict[str, tuple[float, float, int]] = {
        "glob8_k4_v3_pk8": (4.0, 3.0, 8),
        "glob8_k4_v3": (4.0, 3.0, 0),
        "glob8_k3_v3_pk8": (3.0, 3.0, 8),
        "glob8_k3_v3": (3.0, 3.0, 0),
    }
    if m not in presets:
        raise ValueError(f"Unsupported --kv-quant-mode={mode!r}; expected none or one of {sorted(presets)}")
    kb, vb, pk = presets[m]
    return TurboQuantKVConfig(k_bits=kb, v_bits=vb, all_visits=False, prefix_keep=pk, sign_seed=int(sign_seed))


def _use_kv_quant_for_mb(step: int, cur_ga: int, mb_idx: int, prob: float) -> bool:
    """Deterministic coprime-strided per-microbatch schedule (identical across PP=2, DP, TS-1F1B & resume)."""
    p = float(prob)
    if p <= 0.0:
        return False
    if p >= 1.0:
        return True
    thresh = int(round(p * 100.0))
    return (((int(step) * max(1, int(cur_ga)) + int(mb_idx)) * 37) % 100) < thresh


# ========================================================================================
# 1. Process-Group Topology (`PP=1`, `PP=2`, `DP x PP=2`) & Deadlock-Free P2P Exchange
# ========================================================================================


@dataclass
class DistTopology:
    rank: int
    local_rank: int
    world_size: int
    pp_size: int
    dp_size: int
    dp_rank: int
    stage_id: int
    device: torch.device
    pp_group: Any
    dp_gpu_group: Any
    dp_cpu_group: Any
    pp_peer_global_rank: int | None
    is_nccl: bool

    @property
    def is_writer(self) -> bool:
        return self.rank == 0

    @property
    def is_dp_rank0(self) -> bool:
        return self.dp_rank == 0

    @property
    def is_first_stage(self) -> bool:
        return self.stage_id == 0

    @property
    def is_last_stage(self) -> bool:
        return self.stage_id == self.pp_size - 1


def init_topology(pp_size: int, *, force_cpu: bool = False) -> DistTopology:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if pp_size not in (1, 2):
        raise ValueError(f"pp_size must be 1 or 2, got {pp_size}")
    if world_size % pp_size != 0:
        raise ValueError(f"WORLD_SIZE={world_size} must be divisible by pp_size={pp_size}")
    dp_size = world_size // pp_size

    use_cuda = torch.cuda.is_available() and not force_cpu
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    pg_timeout = timedelta(minutes=60)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend, timeout=pg_timeout)
        rank = dist.get_rank()
        world_size = dist.get_world_size()

    dp_rank = rank // pp_size
    stage_id = rank % pp_size

    pp_group = None
    dp_gpu_group = None
    dp_cpu_group = None
    pp_peer = None

    if world_size > 1:
        # Create all subgroups in identical global order across all ranks!
        for d in range(dp_size):
            ranks = [d * pp_size + s for s in range(pp_size)]
            g = dist.new_group(ranks=ranks, timeout=pg_timeout)
            if d == dp_rank:
                pp_group = g
        for s in range(pp_size):
            ranks = [d * pp_size + s for d in range(dp_size)]
            g_gpu = dist.new_group(ranks=ranks, timeout=pg_timeout)
            if s == stage_id:
                dp_gpu_group = g_gpu
            if dp_size > 1:
                g_cpu = dist.new_group(ranks=ranks, backend="gloo", timeout=pg_timeout)
                if s == stage_id:
                    dp_cpu_group = g_cpu
        if pp_size == 2:
            pp_peer = dp_rank * pp_size + (1 - stage_id)

    return DistTopology(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        pp_size=pp_size,
        dp_size=dp_size,
        dp_rank=dp_rank,
        stage_id=stage_id,
        device=device,
        pp_group=pp_group,
        dp_gpu_group=dp_gpu_group,
        dp_cpu_group=dp_cpu_group,
        pp_peer_global_rank=pp_peer,
        is_nccl=(backend == "nccl"),
    )


def _p2p_exchange(
    topo: DistTopology,
    send_tensors: list[torch.Tensor],
    recv_specs: list[tuple[tuple[int, ...], torch.dtype]],
) -> list[torch.Tensor]:
    """Deadlock-free bidirectional P2P exchange between Stage 0 and Stage 1 (NCCL & Gloo safe)."""
    assert topo.pp_peer_global_rank is not None
    peer = topo.pp_peer_global_rank
    sends = [
        (t.to(device=topo.device, non_blocking=False) if t.device != topo.device else t).contiguous()
        for t in send_tensors
    ]
    recvs = [torch.empty(shape, dtype=dtype, device=topo.device) for shape, dtype in recv_specs]
    if not sends and not recvs:
        return recvs

    if topo.is_nccl:
        ops: list[dist.P2POp] = []
        for t in sends:
            ops.append(dist.P2POp(dist.isend, t, peer, group=topo.pp_group))
        for t in recvs:
            ops.append(dist.P2POp(dist.irecv, t, peer, group=topo.pp_group))
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
        return recvs

    # Gloo backend: strict Stage-0-sends-first / Stage-1-sends-second ordering avoids any cycle.
    if topo.is_first_stage:
        for t in sends:
            dist.send(t, dst=peer, group=topo.pp_group)
        for t in recvs:
            dist.recv(t, src=peer, group=topo.pp_group)
    else:
        for t in recvs:
            dist.recv(t, src=peer, group=topo.pp_group)
        for t in sends:
            dist.send(t, dst=peer, group=topo.pp_group)
    return recvs


def _all_reduce_scalar(val: float, group: Any, device: torch.device) -> float:
    if group is None or not dist.is_initialized() or dist.get_world_size(group) <= 1:
        return float(val)
    t = torch.tensor(float(val), dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM, group=group)
    return float(t.item())


# ========================================================================================
# 2. Deterministic Resumable Sampler & Curriculum Weight Helpers
# ========================================================================================


class DeterministicDPStream:
    """Exact bit-reproducible sampler keyed solely by `(seed, dp_rank, dp_size, cursor)`."""

    def __init__(self, dataset: PackedWindows, *, seed: int, dp_rank: int, dp_size: int, shuffle: bool = True) -> None:
        self.dataset = dataset
        self.n = len(dataset)
        if self.n <= 0:
            raise ValueError("PackedWindows dataset is empty")
        self.seed = int(seed)
        self.dp_rank = int(dp_rank)
        self.dp_size = int(dp_size)
        self.shuffle = bool(shuffle)
        self.per_dp = max(1, self.n // self.dp_size) if self.n >= self.dp_size else self.n
        self.cursor = 0
        self._cached_epoch = -1
        self._cached_perm: list[int] = []

    def _perm_for_epoch(self, epoch: int) -> list[int]:
        if epoch != self._cached_epoch:
            if self.shuffle:
                g = torch.Generator(device="cpu")
                g.manual_seed(self.seed + 1000003 * epoch)
                self._cached_perm = torch.randperm(self.n, generator=g).tolist()
            else:
                self._cached_perm = list(range(self.n))
            self._cached_epoch = epoch
        return self._cached_perm

    def next_item(self) -> dict[str, torch.Tensor]:
        epoch = self.cursor // self.per_dp
        in_ep = self.cursor % self.per_dp
        perm = self._perm_for_epoch(epoch)
        idx = perm[(in_ep * self.dp_size + self.dp_rank) % self.n]
        self.cursor += 1
        return self.dataset[idx]


def compute_batch_loss_weights(
    batch: dict[str, torch.Tensor],
    role_table: torch.Tensor,
    text_table: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """Return `(token_weights [T], text_weight [T], nonpad_tokens, supervised_tokens, max_doc_len)`."""
    labels = batch["labels"].reshape(-1).to(device=device, dtype=torch.int64)
    kind_role = batch["kind_role"].reshape(-1).to(device=device, dtype=torch.uint8)
    pos = batch["position_ids"].reshape(-1).to(device=device, dtype=torch.int64)
    valid_lbl = labels != IGNORED_LABEL
    not_pad = kind_role != PAD_SENTINEL

    tw_role = role_table[kind_role.long()]
    token_weights = torch.where(valid_lbl & not_pad & (kind_role != DOC_END_SENTINEL), tw_role, torch.zeros_like(tw_role))
    text_w = compute_packed_text_weights(
        kind_role.unsqueeze(0), pos.unsqueeze(0), text_table
    ).reshape(-1)
    nonpad = int(not_pad.sum().item())
    supervised = int((token_weights > 0).sum().item())
    max_doc = int((pos[not_pad].max().item() + 1) if nonpad > 0 else 0)
    return token_weights, text_w, nonpad, supervised, max_doc


class _ChunkedHiddenAlignFn(torch.autograd.Function):
    """Memory-bounded chunked scale-invariant hidden alignment (`<= 150 MB` peak even at 1M tokens!)."""

    @staticmethod
    def forward(
        ctx,
        s_full: torch.Tensor,
        t_full: torch.Tensor,
        weights: torch.Tensor,
        denom_scaled: float,
        chunk_rows: int,
    ) -> torch.Tensor:
        t_len, h_dim = s_full.shape
        s_dev = s_full.device
        w_dev = weights.device
        grad_s = torch.zeros_like(s_full)
        loss_acc = torch.zeros((), dtype=torch.float32, device=w_dev)
        inv_scale = 1.0 / (float(denom_scaled) * float(h_dim))

        with torch.no_grad():
            for r0 in range(0, t_len, chunk_rows):
                r1 = min(t_len, r0 + chunk_rows)
                wc = weights[r0:r1]
                if not bool((wc > 0).any().item()):
                    continue
                sf = s_full[r0:r1].detach().to(device=w_dev, dtype=torch.float32, non_blocking=True)
                tf = t_full[r0:r1].detach().to(device=w_dev, dtype=torch.float32, non_blocking=True)
                diff = sf - tf
                t_rms2 = tf.square().mean(dim=-1).clamp_min(1e-4)
                rel_mse = diff.square().mean(dim=-1) / t_rms2
                loss_acc += (rel_mse * wc).sum()
                # Exact d/ds_full [ sum_t w_t * mean_h((s-t)^2) / t_rms2 / denom_scaled ]
                g_c = diff * ((2.0 * wc * inv_scale) / t_rms2).unsqueeze(-1)
                grad_s[r0:r1] = g_c.to(device=s_dev, dtype=s_full.dtype, non_blocking=False)

        ctx.save_for_backward(grad_s)
        return loss_acc / float(denom_scaled)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (grad_s,) = ctx.saved_tensors
        return grad_s * grad_out.to(device=grad_s.device, dtype=grad_s.dtype), None, None, None, None


def _hid_align_weights(tok_w: torch.Tensor, text_w: torch.Tensor) -> torch.Tensor:
    """Zero out hidden-alignment weights on pure-CE (`text_w >= 1.0`) tokens so the teacher never pulls against them."""
    return torch.where(text_w < 1.0, tok_w, torch.zeros_like(tok_w))


def compute_hidden_align_loss_chunked(
    student_taps: dict[int, torch.Tensor],
    teacher_taps: dict[int, torch.Tensor],
    token_weights: torch.Tensor,
    global_weight_sum: float,
    *,
    num_total_taps: int,
    chunk_rows: int = 16384,
) -> torch.Tensor:
    """Scale-invariant per-token relative MSE across matched loop taps (bounded memory at 1M!)."""
    common = sorted(set(student_taps.keys()) & set(teacher_taps.keys()))
    w = token_weights.float().reshape(-1)
    if not common or num_total_taps <= 0:
        return torch.zeros((), dtype=torch.float32, device=w.device)
    denom_scaled = max(float(global_weight_sum), 1e-12) * float(num_total_taps)
    total = torch.zeros((), dtype=torch.float32, device=w.device)
    t_len = w.shape[0]
    for vid in common:
        s_full = student_taps[vid].reshape(t_len, -1)
        t_full = teacher_taps[vid].detach().reshape(t_len, -1)
        total = total + _ChunkedHiddenAlignFn.apply(s_full, t_full, w, denom_scaled, int(chunk_rows))
    return total


# ========================================================================================
# 3. Exact 6-Segment `PP=2` Wavefront Engine (`M=1` sequential, `M>=2` pipelined)
# ========================================================================================


@dataclass
class _S0State:
    meta: PackedBatchMeta
    B0: torch.Tensor | None = None
    B1: torch.Tensor | None = None
    h11_p0: torch.Tensor | None = None
    h11_p1: torch.Tensor | None = None
    h11_p2: torch.Tensor | None = None
    # Detached-leaf segment inputs for clean segment-scoped autograd backward:
    s0b_B0: torch.Tensor | None = None
    s0b_B1: torch.Tensor | None = None
    b0_recv_B0: torch.Tensor | None = None
    b0_recv_B1: torch.Tensor | None = None
    s2_B0: torch.Tensor | None = None
    s2_B1: torch.Tensor | None = None
    s2_h11_p0: torch.Tensor | None = None
    s2_h17_p0: torch.Tensor | None = None
    s4_B0: torch.Tensor | None = None
    s4_B1: torch.Tensor | None = None
    s4_h11_p1: torch.Tensor | None = None
    s4_h17_p1: torch.Tensor | None = None
    taps: dict[int, torch.Tensor] = field(default_factory=dict)


@dataclass
class _S1State:
    meta: PackedBatchMeta
    r_B0: torch.Tensor | None = None
    r_B1: torch.Tensor | None = None
    r_h11_p0: torch.Tensor | None = None
    r_h11_p1: torch.Tensor | None = None
    r_h11_p2: torch.Tensor | None = None
    h17_p0: torch.Tensor | None = None
    h17_p1: torch.Tensor | None = None
    h17_p2: torch.Tensor | None = None
    h17_p0_for_s3: torch.Tensor | None = None
    h17_p1_for_s5: torch.Tensor | None = None
    s5b_B0: torch.Tensor | None = None
    s5b_B1: torch.Tensor | None = None
    s5b_h11_p2: torch.Tensor | None = None
    s5b_h17_p2: torch.Tensor | None = None
    final_h: torch.Tensor | None = None
    taps: dict[int, torch.Tensor] = field(default_factory=dict)


class _ParkOnCPUFn(torch.autograd.Function):
    """Park a PP segment boundary/tap activation on CPU RAM during forward; restore grad to GPU in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.src_device = x.device
        return x.detach().to("cpu", non_blocking=False)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        return grad_out.to(ctx.src_device, non_blocking=False)


class _UnparkToGPUFn(torch.autograd.Function):
    """Bring a CPU-parked PP leaf activation onto GPU for one segment; return its grad to CPU."""

    @staticmethod
    def forward(ctx, x_cpu: torch.Tensor, dst_device: torch.device) -> torch.Tensor:
        ctx.src_device = x_cpu.device
        return x_cpu.detach().to(dst_device, non_blocking=False)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out.to(ctx.src_device, non_blocking=False), None


def _detach_leaf(t: torch.Tensor, requires_grad: bool, *, park_cpu: bool = False) -> torch.Tensor:
    out = t.detach()
    if park_cpu and out.device.type != "cpu":
        out = out.to("cpu", non_blocking=False)
    return out.requires_grad_(requires_grad)


def _park_if(t: torch.Tensor, park_cpu: bool) -> torch.Tensor:
    return _ParkOnCPUFn.apply(t) if (park_cpu and t.requires_grad) else t


def _unpark_if(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return _UnparkToGPUFn.apply(t, device) if t.device != device else t


def _grad_or_zero(t: torch.Tensor, *, device: torch.device | None = None) -> torch.Tensor:
    g = t.grad if t.grad is not None else torch.zeros_like(t)
    if device is not None and g.device != device:
        g = g.to(device, non_blocking=False)
    return g


def _pp2_seg0a_fwd(
    stage: StandaloneInklingStage,
    st: _S0State,
    input_ids: torch.Tensor,
    tap_set: set[int],
    q_chunk: int,
    need_grad: bool = True,
) -> None:
    park = bool(stage.save_ac_on_cpu and stage.activation_checkpointing and need_grad)
    h_emb = stage.embed_tokens(input_ids, st.meta)
    # Prelude L0..L5 (visits 0..5): L0 appends B0 = h_emb.
    # For long sequences (> 64K) under `park=True`, park B0 once after L0 so L1..L5 stream B0 from CPU
    # instead of saving 5 duplicate copies of B0 (`-22.5 GiB` host RAM per PP=2 pair at 1M!).
    if park and h_emb.shape[0] > 65536:
        h0, blks_0 = stage.run_layers_range(
            0, 1, h_emb, [], None, st.meta, visit_offset=0, tap_ids=tap_set, taps_out=st.taps, q_chunk=q_chunk
        )
        assert len(blks_0) == 1
        b0_cpu = _park_if(blks_0[0], True)
        del h_emb, blks_0
        h5, blks_pre = stage.run_layers_range(
            1, 6, h0, [b0_cpu], None, st.meta, visit_offset=1, tap_ids=tap_set, taps_out=st.taps, q_chunk=q_chunk
        )
        st.B0 = blks_pre[0]
    else:
        h5, blks_pre = stage.run_layers_range(
            0, 6, h_emb, [], None, st.meta, visit_offset=0, tap_ids=tap_set, taps_out=st.taps, q_chunk=q_chunk
        )
        assert len(blks_pre) == 1
        st.B0 = _park_if(blks_pre[0], park)
    st.B1 = _park_if(h5, park)
    if park and 5 in st.taps:
        st.taps[5] = _park_if(st.taps[5], True)


def _pp2_seg0b_fwd(
    stage: StandaloneInklingStage,
    st: _S0State,
    need_grad: bool,
    tap_set: set[int],
    q_chunk: int,
) -> list[torch.Tensor]:
    assert st.B0 is not None and st.B1 is not None
    park = bool(stage.save_ac_on_cpu and stage.activation_checkpointing and need_grad)
    st.s0b_B0 = _detach_leaf(st.B0, need_grad, park_cpu=park)
    st.s0b_B1 = _detach_leaf(st.B1, need_grad, park_cpu=park)
    # Pass 0 first half L6..L11 (visits 6..11): L6 appends B1 = s0b_B1.
    # When `park=True`, CPU leaves pass straight into `_OffloadGradCheckpointFn`, accumulating d_B0/d_B1 on CPU!
    h11_p0, _ = stage.run_layers_range(
        6, 12, st.s0b_B1, [st.s0b_B0], None, st.meta, visit_offset=6, tap_ids=tap_set, taps_out=st.taps, q_chunk=q_chunk
    )
    send = [st.s0b_B0.detach(), st.s0b_B1.detach(), h11_p0.detach()]
    st.h11_p0 = _park_if(h11_p0, park)
    return send


def _pp2_seg0_fwd(
    stage: StandaloneInklingStage,
    st: _S0State,
    input_ids: torch.Tensor,
    tap_set: set[int],
    q_chunk: int,
    need_grad: bool = True,
) -> list[torch.Tensor]:
    _pp2_seg0a_fwd(stage, st, input_ids, tap_set, q_chunk, need_grad=need_grad)
    return _pp2_seg0b_fwd(stage, st, need_grad, tap_set, q_chunk)


def _pp2_seg1_fwd(
    stage: StandaloneInklingStage,
    st: _S1State,
    recv: list[torch.Tensor],
    need_grad: bool,
    tap_set: set[int],
    q_chunk: int,
) -> list[torch.Tensor]:
    park = bool(stage.save_ac_on_cpu and stage.activation_checkpointing and need_grad)
    st.r_B0 = _detach_leaf(recv[0], need_grad, park_cpu=park)
    st.r_B1 = _detach_leaf(recv[1], need_grad, park_cpu=park)
    st.r_h11_p0 = _detach_leaf(recv[2], need_grad, park_cpu=park)
    recv.clear()
    # Pass 0 second half L12..L17 (visits 12..17): L12 appends B2_p0 = r_h11_p0.
    h17_p0, _ = stage.run_layers_range(
        12,
        18,
        st.r_h11_p0,
        [st.r_B0, st.r_B1],
        None,
        st.meta,
        visit_offset=12,
        tap_ids=tap_set,
        taps_out=st.taps,
        q_chunk=q_chunk,
    )
    send = [h17_p0.detach()]
    st.h17_p0 = _park_if(h17_p0, park)
    return send


def _pp2_seg2_fwd(
    stage: StandaloneInklingStage,
    st: _S0State,
    recv: list[torch.Tensor],
    need_grad: bool,
    tap_set: set[int],
    q_chunk: int,
) -> list[torch.Tensor]:
    assert st.B0 is not None and st.B1 is not None and st.h11_p0 is not None
    park = bool(stage.save_ac_on_cpu and stage.activation_checkpointing and need_grad)
    st.s2_B0 = _detach_leaf(st.B0, need_grad, park_cpu=park)
    st.s2_B1 = _detach_leaf(st.B1, need_grad, park_cpu=park)
    st.s2_h11_p0 = _detach_leaf(st.h11_p0, need_grad, park_cpu=park)
    st.s2_h17_p0 = _detach_leaf(recv[0], need_grad, park_cpu=park)
    recv.clear()
    # Pass 1 first half L6..L11 (visits 18..23): prev_pass = ([h11_p0], h17_p0).
    h11_p1, _ = stage.run_layers_range(
        6,
        12,
        st.s2_B1,
        [st.s2_B0],
        ([st.s2_h11_p0], st.s2_h17_p0),
        st.meta,
        visit_offset=18,
        tap_ids=tap_set,
        taps_out=st.taps,
        q_chunk=q_chunk,
    )
    send = [h11_p1.detach()]
    st.h11_p1 = _park_if(h11_p1, park)
    if park and 23 in st.taps:
        st.taps[23] = _park_if(st.taps[23], True)
    if not need_grad:
        st.h11_p0 = st.s2_B0 = st.s2_B1 = st.s2_h11_p0 = st.s2_h17_p0 = None
    return send


def _pp2_seg3_fwd(
    stage: StandaloneInklingStage,
    st: _S1State,
    recv: list[torch.Tensor],
    need_grad: bool,
    tap_set: set[int],
    q_chunk: int,
) -> list[torch.Tensor]:
    assert st.r_B0 is not None and st.r_B1 is not None and st.r_h11_p0 is not None and st.h17_p0 is not None
    park = bool(stage.save_ac_on_cpu and stage.activation_checkpointing and need_grad)
    st.r_h11_p1 = _detach_leaf(recv[0], need_grad, park_cpu=park)
    recv.clear()
    st.h17_p0_for_s3 = _detach_leaf(st.h17_p0, need_grad, park_cpu=park)
    # Pass 1 second half L12..L17 (visits 24..29): prev_pass = ([r_h11_p0], h17_p0).
    h17_p1, _ = stage.run_layers_range(
        12,
        18,
        st.r_h11_p1,
        [st.r_B0, st.r_B1],
        ([st.r_h11_p0], st.h17_p0_for_s3),
        st.meta,
        visit_offset=24,
        tap_ids=tap_set,
        taps_out=st.taps,
        q_chunk=q_chunk,
    )
    send = [h17_p1.detach()]
    st.h17_p1 = _park_if(h17_p1, park)
    if not need_grad:
        st.r_h11_p0 = st.h17_p0 = st.h17_p0_for_s3 = None
    return send


def _pp2_seg4_fwd(
    stage: StandaloneInklingStage,
    st: _S0State,
    recv: list[torch.Tensor],
    need_grad: bool,
    tap_set: set[int],
    q_chunk: int,
) -> list[torch.Tensor]:
    assert st.B0 is not None and st.B1 is not None and st.h11_p1 is not None
    park = bool(stage.save_ac_on_cpu and stage.activation_checkpointing and need_grad)
    st.s4_B0 = _detach_leaf(st.B0, need_grad, park_cpu=park)
    st.s4_B1 = _detach_leaf(st.B1, need_grad, park_cpu=park)
    st.s4_h11_p1 = _detach_leaf(st.h11_p1, need_grad, park_cpu=park)
    st.s4_h17_p1 = _detach_leaf(recv[0], need_grad, park_cpu=park)
    recv.clear()
    # Pass 2 first half L6..L11 (visits 30..35): prev_pass = ([h11_p1], h17_p1).
    h11_p2, _ = stage.run_layers_range(
        6,
        12,
        st.s4_B1,
        [st.s4_B0],
        ([st.s4_h11_p1], st.s4_h17_p1),
        st.meta,
        visit_offset=30,
        tap_ids=tap_set,
        taps_out=st.taps,
        q_chunk=q_chunk,
    )
    send = [h11_p2.detach()]
    st.h11_p2 = _park_if(h11_p2, park)
    if not need_grad:
        st.B0 = st.B1 = st.h11_p1 = st.s4_B0 = st.s4_B1 = st.s4_h11_p1 = st.s4_h17_p1 = st.h11_p2 = None
    return send


def _pp2_seg5a_fwd(
    stage: StandaloneInklingStage,
    st: _S1State,
    recv: list[torch.Tensor],
    need_grad: bool,
    tap_set: set[int],
    q_chunk: int,
) -> None:
    assert st.r_B0 is not None and st.r_B1 is not None and st.r_h11_p1 is not None and st.h17_p1 is not None
    park = bool(stage.save_ac_on_cpu and stage.activation_checkpointing and need_grad)
    st.r_h11_p2 = _detach_leaf(recv[0], need_grad, park_cpu=park)
    recv.clear()
    st.h17_p1_for_s5 = _detach_leaf(st.h17_p1, need_grad, park_cpu=park)
    # Pass 2 second half L12..L17 (visits 36..41) -> L12 appends B2_p2 = r_h11_p2.
    h17_p2, _ = stage.run_layers_range(
        12,
        18,
        st.r_h11_p2,
        [st.r_B0, st.r_B1],
        ([st.r_h11_p1], st.h17_p1_for_s5),
        st.meta,
        visit_offset=36,
        tap_ids=tap_set,
        taps_out=st.taps,
        q_chunk=q_chunk,
    )
    st.h17_p2 = _park_if(h17_p2, park)
    if park and 41 in st.taps:
        st.taps[41] = _park_if(st.taps[41], True)
    if not need_grad:
        st.r_h11_p1 = st.h17_p1 = st.h17_p1_for_s5 = None


def _pp2_seg5b_fwd(
    stage: StandaloneInklingStage,
    st: _S1State,
    need_grad: bool,
    tap_set: set[int],
    q_chunk: int,
) -> None:
    assert st.r_B0 is not None and st.r_B1 is not None and st.r_h11_p2 is not None and st.h17_p2 is not None
    park = bool(stage.save_ac_on_cpu and stage.activation_checkpointing and need_grad)
    st.s5b_B0 = _detach_leaf(st.r_B0, need_grad, park_cpu=park)
    st.s5b_B1 = _detach_leaf(st.r_B1, need_grad, park_cpu=park)
    st.s5b_h11_p2 = _detach_leaf(st.r_h11_p2, need_grad, park_cpu=park)
    st.s5b_h17_p2 = _detach_leaf(st.h17_p2, need_grad, park_cpu=park)
    # Coda L18..L23 (visits 42..47) -> L18 appends B3 = s5b_h17_p2.
    h23, blks_end = stage.run_layers_range(
        18,
        stage.config.num_layers,
        st.s5b_h17_p2,
        [st.s5b_B0, st.s5b_B1, st.s5b_h11_p2],
        None,
        st.meta,
        visit_offset=42,
        tap_ids=tap_set,
        taps_out=st.taps,
        q_chunk=q_chunk,
    )
    final_h = stage.finalize_hidden(h23, blks_end)
    if 48 in tap_set:
        st.taps[48] = final_h
    st.final_h = final_h
    if not need_grad:
        st.r_B0 = st.r_B1 = st.r_h11_p2 = st.h17_p2 = st.s5b_B0 = st.s5b_B1 = st.s5b_h11_p2 = st.s5b_h17_p2 = None


def _pp2_seg5_fwd(
    stage: StandaloneInklingStage,
    st: _S1State,
    recv: list[torch.Tensor],
    need_grad: bool,
    tap_set: set[int],
    q_chunk: int,
) -> None:
    _pp2_seg5a_fwd(stage, st, recv, need_grad, tap_set, q_chunk)
    _pp2_seg5b_fwd(stage, st, need_grad, tap_set, q_chunk)


def run_pp2_wave_forward(
    topo: DistTopology,
    stage: StandaloneInklingStage,
    metas: list[PackedBatchMeta],
    input_ids_list: list[torch.Tensor],
    *,
    need_grad: bool,
    tap_ids: tuple[int, ...],
    q_chunk: int,
) -> list[_S0State] | list[_S1State]:
    """Run exact balanced 8-unit (`6L` each) `PP=2` forward across `M` microbatches (`4M+3` ticks!)."""
    m_cnt = len(metas)
    h_dim = stage.config.hidden_size
    tap_set = set(int(x) for x in tap_ids)
    spec_1 = lambda k: [((metas[k].seq_len, h_dim), torch.bfloat16)]
    spec_3 = lambda k: [((metas[k].seq_len, h_dim), torch.bfloat16)] * 3

    if topo.is_first_stage:
        s0 = [_S0State(meta=metas[k]) for k in range(m_cnt)]
        if m_cnt == 1:
            out0 = _pp2_seg0_fwd(stage, s0[0], input_ids_list[0], tap_set, q_chunk, need_grad=need_grad)
            _p2p_exchange(topo, out0, [])
            del out0
            r1 = _p2p_exchange(topo, [], spec_1(0))
            out2 = _pp2_seg2_fwd(stage, s0[0], r1, need_grad, tap_set, q_chunk)
            del r1
            _p2p_exchange(topo, out2, [])
            del out2
            r3 = _p2p_exchange(topo, [], spec_1(0))
            out4 = _pp2_seg4_fwd(stage, s0[0], r3, need_grad, tap_set, q_chunk)
            del r3
            _p2p_exchange(topo, out4, [])
            del out4
            return s0

        if m_cnt == 2:
            # Exact 7-barrier 2-microbatch wave (minimizes P2P round-trips on slow PCIe).
            out0_0 = _pp2_seg0_fwd(stage, s0[0], input_ids_list[0], tap_set, q_chunk, need_grad=need_grad)
            _p2p_exchange(topo, out0_0, [])
            out0_1 = _pp2_seg0_fwd(stage, s0[1], input_ids_list[1], tap_set, q_chunk, need_grad=need_grad)
            r_s1_0 = _p2p_exchange(topo, out0_1, spec_1(0))
            out2_0 = _pp2_seg2_fwd(stage, s0[0], r_s1_0, need_grad, tap_set, q_chunk)
            r_s1_1 = _p2p_exchange(topo, out2_0, spec_1(1))
            out2_1 = _pp2_seg2_fwd(stage, s0[1], r_s1_1, need_grad, tap_set, q_chunk)
            r_s3_0 = _p2p_exchange(topo, out2_1, spec_1(0))
            out4_0 = _pp2_seg4_fwd(stage, s0[0], r_s3_0, need_grad, tap_set, q_chunk)
            r_s3_1 = _p2p_exchange(topo, out4_0, spec_1(1))
            out4_1 = _pp2_seg4_fwd(stage, s0[1], r_s3_1, need_grad, tap_set, q_chunk)
            _p2p_exchange(topo, out4_1, [])
            return s0

        r_s1: list[list[torch.Tensor]] = [None] * m_cnt  # type: ignore[list-item]
        r_s3: list[list[torch.Tensor]] = [None] * m_cnt  # type: ignore[list-item]
        # Warmup (ticks 0..3):
        _pp2_seg0a_fwd(stage, s0[0], input_ids_list[0], tap_set, q_chunk, need_grad=need_grad)
        out0 = _pp2_seg0b_fwd(stage, s0[0], need_grad, tap_set, q_chunk)
        _p2p_exchange(topo, out0, [])
        _pp2_seg0a_fwd(stage, s0[1], input_ids_list[1], tap_set, q_chunk, need_grad=need_grad)
        r_s1[0] = _p2p_exchange(topo, [], spec_1(0))
        out2 = _pp2_seg2_fwd(stage, s0[0], r_s1[0], need_grad, tap_set, q_chunk)
        _p2p_exchange(topo, out2, [])
        # Steady-state 4-tick 100%-busy kernel:
        for k in range(1, m_cnt):
            out0 = _pp2_seg0b_fwd(stage, s0[k], need_grad, tap_set, q_chunk)
            r_s3[k - 1] = _p2p_exchange(topo, out0, spec_1(k - 1))
            out4 = _pp2_seg4_fwd(stage, s0[k - 1], r_s3[k - 1], need_grad, tap_set, q_chunk)
            r_s1[k] = _p2p_exchange(topo, out4, spec_1(k))
            out2 = _pp2_seg2_fwd(stage, s0[k], r_s1[k], need_grad, tap_set, q_chunk)
            _p2p_exchange(topo, out2, [])
            if k + 1 < m_cnt:
                _pp2_seg0a_fwd(stage, s0[k + 1], input_ids_list[k + 1], tap_set, q_chunk, need_grad=need_grad)
        # Cooldown:
        r_s3[m_cnt - 1] = _p2p_exchange(topo, [], spec_1(m_cnt - 1))
        out4 = _pp2_seg4_fwd(stage, s0[m_cnt - 1], r_s3[m_cnt - 1], need_grad, tap_set, q_chunk)
        _p2p_exchange(topo, out4, [])
        return s0

    # Stage 1:
    s1 = [_S1State(meta=metas[k]) for k in range(m_cnt)]
    if m_cnt == 1:
        r0 = _p2p_exchange(topo, [], spec_3(0))
        out1 = _pp2_seg1_fwd(stage, s1[0], r0, need_grad, tap_set, q_chunk)
        del r0
        _p2p_exchange(topo, out1, [])
        del out1
        r2 = _p2p_exchange(topo, [], spec_1(0))
        out3 = _pp2_seg3_fwd(stage, s1[0], r2, need_grad, tap_set, q_chunk)
        del r2
        _p2p_exchange(topo, out3, [])
        del out3
        r4 = _p2p_exchange(topo, [], spec_1(0))
        _pp2_seg5_fwd(stage, s1[0], r4, need_grad, tap_set, q_chunk)
        del r4
        return s1

    if m_cnt == 2:
        r_s0_0 = _p2p_exchange(topo, [], spec_3(0))
        out1_0 = _pp2_seg1_fwd(stage, s1[0], r_s0_0, need_grad, tap_set, q_chunk)
        r_s0_1 = _p2p_exchange(topo, out1_0, spec_3(1))
        out1_1 = _pp2_seg1_fwd(stage, s1[1], r_s0_1, need_grad, tap_set, q_chunk)
        r_s2_0 = _p2p_exchange(topo, out1_1, spec_1(0))
        out3_0 = _pp2_seg3_fwd(stage, s1[0], r_s2_0, need_grad, tap_set, q_chunk)
        r_s2_1 = _p2p_exchange(topo, out3_0, spec_1(1))
        out3_1 = _pp2_seg3_fwd(stage, s1[1], r_s2_1, need_grad, tap_set, q_chunk)
        r_s4_0 = _p2p_exchange(topo, out3_1, spec_1(0))
        _pp2_seg5_fwd(stage, s1[0], r_s4_0, need_grad, tap_set, q_chunk)
        r_s4_1 = _p2p_exchange(topo, [], spec_1(1))
        _pp2_seg5_fwd(stage, s1[1], r_s4_1, need_grad, tap_set, q_chunk)
        return s1

    r_s0: list[list[torch.Tensor]] = [None] * m_cnt  # type: ignore[list-item]
    r_s2: list[list[torch.Tensor]] = [None] * m_cnt  # type: ignore[list-item]
    r_s4: list[list[torch.Tensor]] = [None] * m_cnt  # type: ignore[list-item]
    # Warmup (ticks 0..3):
    r_s0[0] = _p2p_exchange(topo, [], spec_3(0))
    out1 = _pp2_seg1_fwd(stage, s1[0], r_s0[0], need_grad, tap_set, q_chunk)
    _p2p_exchange(topo, out1, [])
    r_s2[0] = _p2p_exchange(topo, [], spec_1(0))
    # Steady-state 4-tick 100%-busy kernel:
    for k in range(1, m_cnt):
        out3 = _pp2_seg3_fwd(stage, s1[k - 1], r_s2[k - 1], need_grad, tap_set, q_chunk)
        r_s0[k] = _p2p_exchange(topo, out3, spec_3(k))
        out1 = _pp2_seg1_fwd(stage, s1[k], r_s0[k], need_grad, tap_set, q_chunk)
        r_s4[k - 1] = _p2p_exchange(topo, out1, spec_1(k - 1))
        _pp2_seg5a_fwd(stage, s1[k - 1], r_s4[k - 1], need_grad, tap_set, q_chunk)
        r_s2[k] = _p2p_exchange(topo, [], spec_1(k))
        if k + 1 < m_cnt:
            _pp2_seg5b_fwd(stage, s1[k - 1], need_grad, tap_set, q_chunk)
    # Cooldown:
    out3 = _pp2_seg3_fwd(stage, s1[m_cnt - 1], r_s2[m_cnt - 1], need_grad, tap_set, q_chunk)
    _p2p_exchange(topo, out3, [])
    _pp2_seg5b_fwd(stage, s1[m_cnt - 2], need_grad, tap_set, q_chunk)
    r_s4[m_cnt - 1] = _p2p_exchange(topo, [], spec_1(m_cnt - 1))
    _pp2_seg5a_fwd(stage, s1[m_cnt - 1], r_s4[m_cnt - 1], need_grad, tap_set, q_chunk)
    _pp2_seg5b_fwd(stage, s1[m_cnt - 1], need_grad, tap_set, q_chunk)
    return s1


def _safe_backward(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    active_t = [t for t, _ in pairs if t.requires_grad]
    active_g = [
        (g.to(device=t.device, non_blocking=False) if g.device != t.device else g)
        for t, g in pairs
        if t.requires_grad
    ]
    if active_t:
        torch.autograd.backward(active_t, active_g)


def _pp2_seg5b_bwd(
    stage: StandaloneInklingStage,
    st: _S1State,
    teacher_final_h: torch.Tensor,
    teacher_taps_s1: dict[int, torch.Tensor],
    teacher_head: torch.Tensor,
    labels: torch.Tensor,
    tok_w: torch.Tensor,
    text_w: torch.Tensor,
    global_w_sum: float,
    *,
    reverse_kl_weight: float,
    hidden_align_weight: float,
    num_total_taps: int,
    distill_chunk: int,
    teacher_head_fp8: object | None = None,
) -> dict[str, float]:
    assert st.final_h is not None
    target: dict[str, Any] = {
        "kind": "live",
        "hidden": teacher_final_h,
        "head": teacher_head,
        "student_head_fp8": stage.unembed_fp8,
        "teacher_head_fp8": teacher_head_fp8,
        "labels": labels,
        "text_weight": text_w,
        "weights_nonneg": True,
    }
    loss_kd = distillation_loss(
        st.final_h,
        stage.unembed_weight,
        tok_w,
        target,
        stage.config.final_logit_cap,
        global_w_sum,
        chunk=distill_chunk,
        reverse_kl_weight=reverse_kl_weight,
    )
    loss_hid = torch.zeros((), dtype=torch.float32, device=tok_w.device)
    if hidden_align_weight > 0.0 and 48 in st.taps and 48 in teacher_taps_s1:
        hid_w = _hid_align_weights(tok_w, text_w)
        loss_hid = compute_hidden_align_loss_chunked(
            {48: st.taps[48]}, {48: teacher_taps_s1[48]}, hid_w, global_w_sum, num_total_taps=num_total_taps
        )
    tot_loss = loss_kd + float(hidden_align_weight) * loss_hid
    metrics = {
        "loss_kd": float(loss_kd.detach().item()),
        "kl_term": float(target["_last_kl_loss"].item()),
        "ce_term": float(target["_last_ce_loss"].item()),
        "hid_s1": float(loss_hid.detach().item()),
    }
    if tot_loss.requires_grad:
        if stage.save_ac_on_cpu and not stage.unembed_weight.requires_grad:
            # Release distillation_loss grad_h & hidden_align grad_s BEFORE L23..L18 backward!
            (g_final,) = torch.autograd.grad(tot_loss, (st.final_h,))
            del loss_kd, loss_hid, tot_loss
            st.taps.pop(48, None)
            st.final_h.backward(g_final)
            del g_final
        else:
            tot_loss.backward()
    st.final_h = None
    st.taps.pop(48, None)
    return metrics


def _pp2_seg5a_bwd(
    st: _S1State,
    teacher_taps_s1: dict[int, torch.Tensor],
    tok_w: torch.Tensor,
    global_w_sum: float,
    *,
    hidden_align_weight: float,
    num_total_taps: int,
) -> tuple[list[torch.Tensor], float]:
    assert (
        st.h17_p2 is not None
        and st.s5b_h17_p2 is not None
        and st.s5b_h11_p2 is not None
        and st.r_h11_p2 is not None
    )
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = [
        (st.h17_p2, _grad_or_zero(st.s5b_h17_p2, device=st.h17_p2.device))
    ]
    hid_val = 0.0
    if hidden_align_weight > 0.0 and 41 in st.taps and 41 in teacher_taps_s1:
        l41 = compute_hidden_align_loss_chunked(
            {41: st.taps[41]}, {41: teacher_taps_s1[41]}, tok_w, global_w_sum, num_total_taps=num_total_taps
        )
        hid_val = float(l41.detach().item())
        pairs.append((float(hidden_align_weight) * l41, torch.ones((), dtype=torch.float32, device=tok_w.device)))
    _safe_backward(pairs)
    g_h11_p2 = (
        _grad_or_zero(st.r_h11_p2) + _grad_or_zero(st.s5b_h11_p2, device=st.r_h11_p2.device)
    ).detach()
    st.h17_p2 = None
    st.s5b_h17_p2 = None
    st.s5b_h11_p2 = None
    st.r_h11_p2 = None
    st.taps.clear()
    return [g_h11_p2], hid_val


def _pp2_seg4_bwd(st: _S0State, recv_g: list[torch.Tensor]) -> list[torch.Tensor]:
    assert st.h11_p2 is not None and st.s4_h17_p1 is not None
    g_out = recv_g[0].to(device=st.h11_p2.device, non_blocking=False)
    recv_g.clear()
    _safe_backward([(st.h11_p2, g_out)])
    del g_out
    g_h17_p1 = _grad_or_zero(st.s4_h17_p1).detach()
    st.h11_p2 = None
    st.s4_h17_p1 = None
    return [g_h17_p1]


def _pp2_seg3_bwd(st: _S1State, recv_g: list[torch.Tensor]) -> list[torch.Tensor]:
    assert st.h17_p1 is not None and st.h17_p1_for_s5 is not None and st.r_h11_p1 is not None
    dev = st.h17_p1.device
    g_out = recv_g[0].to(device=dev, non_blocking=False) + _grad_or_zero(st.h17_p1_for_s5, device=dev)
    recv_g.clear()
    _safe_backward([(st.h17_p1, g_out)])
    del g_out
    g_h11_p1 = _grad_or_zero(st.r_h11_p1).detach()
    st.h17_p1 = None
    st.h17_p1_for_s5 = None
    st.r_h11_p1 = None
    return [g_h11_p1]


def _pp2_seg2_bwd(
    st: _S0State,
    recv_g: list[torch.Tensor],
    teacher_taps_s0: dict[int, torch.Tensor],
    tok_w: torch.Tensor,
    global_w_sum: float,
    *,
    hidden_align_weight: float,
    num_total_taps: int,
) -> tuple[list[torch.Tensor], float]:
    assert st.h11_p1 is not None and st.s4_h11_p1 is not None and st.s2_h17_p0 is not None
    dev = st.h11_p1.device
    g_out = recv_g[0].to(device=dev, non_blocking=False) + _grad_or_zero(st.s4_h11_p1, device=dev)
    recv_g.clear()
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = [(st.h11_p1, g_out)]
    hid_val = 0.0
    if hidden_align_weight > 0.0 and 23 in st.taps and 23 in teacher_taps_s0:
        l23 = compute_hidden_align_loss_chunked(
            {23: st.taps[23]}, {23: teacher_taps_s0[23]}, tok_w, global_w_sum, num_total_taps=num_total_taps
        )
        hid_val = float(l23.detach().item())
        pairs.append((float(hidden_align_weight) * l23, torch.ones((), dtype=torch.float32, device=tok_w.device)))
    _safe_backward(pairs)
    del g_out
    g_h17_p0 = _grad_or_zero(st.s2_h17_p0).detach()
    st.h11_p1 = None
    st.s4_h11_p1 = None
    st.s2_h17_p0 = None
    st.taps.pop(23, None)
    return [g_h17_p0], hid_val


def _pp2_seg1_bwd(st: _S1State, recv_g: list[torch.Tensor]) -> list[torch.Tensor]:
    assert (
        st.h17_p0 is not None
        and st.h17_p0_for_s3 is not None
        and st.r_B0 is not None
        and st.r_B1 is not None
        and st.r_h11_p0 is not None
        and st.s5b_B0 is not None
        and st.s5b_B1 is not None
    )
    dev = st.h17_p0.device
    g_out = recv_g[0].to(device=dev, non_blocking=False) + _grad_or_zero(st.h17_p0_for_s3, device=dev)
    recv_g.clear()
    _safe_backward([(st.h17_p0, g_out)])
    del g_out
    res = [
        (_grad_or_zero(st.r_B0) + _grad_or_zero(st.s5b_B0, device=st.r_B0.device)).detach(),
        (_grad_or_zero(st.r_B1) + _grad_or_zero(st.s5b_B1, device=st.r_B1.device)).detach(),
        _grad_or_zero(st.r_h11_p0).detach(),
    ]
    st.h17_p0 = None
    st.h17_p0_for_s3 = None
    st.r_B0 = None
    st.r_B1 = None
    st.r_h11_p0 = None
    st.s5b_B0 = None
    st.s5b_B1 = None
    return res


def _pp2_seg0b_bwd(st: _S0State, recv_g: list[torch.Tensor]) -> None:
    assert st.h11_p0 is not None and st.s2_h11_p0 is not None
    b_dev = st.B0.device if st.B0 is not None else recv_g[0].device
    st.b0_recv_B0 = recv_g[0].to(device=b_dev, non_blocking=False)
    st.b0_recv_B1 = recv_g[1].to(device=b_dev, non_blocking=False)
    dev = st.h11_p0.device
    g_h11_p0 = recv_g[2].to(device=dev, non_blocking=False) + _grad_or_zero(st.s2_h11_p0, device=dev)
    recv_g.clear()
    _safe_backward([(st.h11_p0, g_h11_p0)])
    del g_h11_p0
    st.h11_p0 = None
    st.s2_h11_p0 = None


def _pp2_seg0a_bwd(
    st: _S0State,
    teacher_taps_s0: dict[int, torch.Tensor],
    tok_w: torch.Tensor,
    global_w_sum: float,
    *,
    hidden_align_weight: float,
    num_total_taps: int,
) -> float:
    assert (
        st.B0 is not None
        and st.B1 is not None
        and st.b0_recv_B0 is not None
        and st.b0_recv_B1 is not None
        and st.s0b_B0 is not None
        and st.s0b_B1 is not None
        and st.s2_B0 is not None
        and st.s4_B0 is not None
        and st.s2_B1 is not None
        and st.s4_B1 is not None
    )
    d0 = st.B0.device
    d1 = st.B1.device
    g_B0 = (
        st.b0_recv_B0.to(device=d0, non_blocking=False)
        + _grad_or_zero(st.s0b_B0, device=d0)
        + _grad_or_zero(st.s2_B0, device=d0)
        + _grad_or_zero(st.s4_B0, device=d0)
    )
    g_B1 = (
        st.b0_recv_B1.to(device=d1, non_blocking=False)
        + _grad_or_zero(st.s0b_B1, device=d1)
        + _grad_or_zero(st.s2_B1, device=d1)
        + _grad_or_zero(st.s4_B1, device=d1)
    )
    st.b0_recv_B0 = st.b0_recv_B1 = None
    st.s0b_B0 = st.s0b_B1 = st.s2_B0 = st.s4_B0 = st.s2_B1 = st.s4_B1 = None
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = [
        (st.B0, g_B0),
        (st.B1, g_B1),
    ]
    hid_val = 0.0
    if hidden_align_weight > 0.0 and 5 in st.taps and 5 in teacher_taps_s0:
        l5 = compute_hidden_align_loss_chunked(
            {5: st.taps[5]}, {5: teacher_taps_s0[5]}, tok_w, global_w_sum, num_total_taps=num_total_taps
        )
        hid_val = float(l5.detach().item())
        pairs.append((float(hidden_align_weight) * l5, torch.ones((), dtype=torch.float32, device=tok_w.device)))
    _safe_backward(pairs)
    st.B0 = st.B1 = None
    st.taps.clear()
    return hid_val


def run_pp2_wave_backward(
    topo: DistTopology,
    stage: StandaloneInklingStage,
    states: list[_S0State] | list[_S1State],
    *,
    teacher_final_hs: list[torch.Tensor] | None,
    teacher_taps_list: list[dict[int, torch.Tensor]],
    teacher_head: torch.Tensor | None,
    labels_list: list[torch.Tensor],
    tok_ws: list[torch.Tensor],
    text_ws: list[torch.Tensor],
    global_w_sum: float,
    reverse_kl_weight: float,
    hidden_align_weight: float,
    num_total_taps: int,
    distill_chunk: int,
    teacher_head_fp8: object | None = None,
) -> dict[str, float]:
    """Run exact balanced reverse 8-unit (`6L` each) `PP=2` backward across `M` microbatches (`4M+3` ticks!)."""
    m_cnt = len(states)
    h_dim = stage.config.hidden_size
    spec_1 = lambda k: [((states[k].meta.seq_len, h_dim), torch.bfloat16)]
    spec_3 = lambda k: [((states[k].meta.seq_len, h_dim), torch.bfloat16)] * 3

    agg = {"loss_kd": 0.0, "kl_term": 0.0, "ce_term": 0.0, "hid_s0": 0.0, "hid_s1": 0.0}

    if topo.is_last_stage:
        s1: list[_S1State] = states  # type: ignore[assignment]
        assert teacher_final_hs is not None and teacher_head is not None

        def _do_b5b(k: int) -> None:
            met = _pp2_seg5b_bwd(
                stage,
                s1[k],
                teacher_final_hs[k],
                teacher_taps_list[k],
                teacher_head,
                labels_list[k],
                tok_ws[k],
                text_ws[k],
                global_w_sum,
                reverse_kl_weight=reverse_kl_weight,
                hidden_align_weight=hidden_align_weight,
                num_total_taps=num_total_taps,
                distill_chunk=distill_chunk,
                teacher_head_fp8=teacher_head_fp8,
            )
            agg["loss_kd"] += met["loss_kd"]
            agg["kl_term"] += met["kl_term"]
            agg["ce_term"] += met["ce_term"]
            agg["hid_s1"] += met["hid_s1"]

        def _do_b5a(k: int) -> list[torch.Tensor]:
            g, h41 = _pp2_seg5a_bwd(
                s1[k],
                teacher_taps_list[k],
                _hid_align_weights(tok_ws[k], text_ws[k]),
                global_w_sum,
                hidden_align_weight=hidden_align_weight,
                num_total_taps=num_total_taps,
            )
            agg["hid_s1"] += h41
            return g

        if m_cnt == 1:
            _do_b5b(0)
            g4 = _do_b5a(0)
            _p2p_exchange(topo, g4, [])
            del g4
            rg3 = _p2p_exchange(topo, [], spec_1(0))
            g2 = _pp2_seg3_bwd(s1[0], rg3)
            del rg3
            _p2p_exchange(topo, g2, [])
            del g2
            rg1 = _p2p_exchange(topo, [], spec_1(0))
            g0 = _pp2_seg1_bwd(s1[0], rg1)
            del rg1
            _p2p_exchange(topo, g0, [])
            del g0
            return agg

        if m_cnt == 2:
            _do_b5b(0); g4_0 = _do_b5a(0)
            _p2p_exchange(topo, g4_0, [])
            _do_b5b(1); g4_1 = _do_b5a(1)
            rg3_0 = _p2p_exchange(topo, g4_1, spec_1(0))
            g2_0 = _pp2_seg3_bwd(s1[0], rg3_0)
            rg3_1 = _p2p_exchange(topo, g2_0, spec_1(1))
            g2_1 = _pp2_seg3_bwd(s1[1], rg3_1)
            rg1_0 = _p2p_exchange(topo, g2_1, spec_1(0))
            g0_0 = _pp2_seg1_bwd(s1[0], rg1_0)
            rg1_1 = _p2p_exchange(topo, g0_0, spec_1(1))
            g0_1 = _pp2_seg1_bwd(s1[1], rg1_1)
            _p2p_exchange(topo, g0_1, [])
            return agg

        r_g3: list[list[torch.Tensor]] = [None] * m_cnt  # type: ignore[list-item]
        r_g1: list[list[torch.Tensor]] = [None] * m_cnt  # type: ignore[list-item]
        # Warmup (ticks 0..3):
        _do_b5b(0)
        g4 = _do_b5a(0)
        _p2p_exchange(topo, g4, [])
        _do_b5b(1)
        r_g3[0] = _p2p_exchange(topo, [], spec_1(0))
        g2 = _pp2_seg3_bwd(s1[0], r_g3[0])
        _p2p_exchange(topo, g2, [])
        # Steady-state 4-tick 100%-busy kernel:
        for k in range(1, m_cnt):
            g4 = _do_b5a(k)
            r_g1[k - 1] = _p2p_exchange(topo, g4, spec_1(k - 1))
            g0 = _pp2_seg1_bwd(s1[k - 1], r_g1[k - 1])
            r_g3[k] = _p2p_exchange(topo, g0, spec_1(k))
            g2 = _pp2_seg3_bwd(s1[k], r_g3[k])
            _p2p_exchange(topo, g2, [])
            if k + 1 < m_cnt:
                _do_b5b(k + 1)
        # Cooldown:
        r_g1[m_cnt - 1] = _p2p_exchange(topo, [], spec_1(m_cnt - 1))
        g0 = _pp2_seg1_bwd(s1[m_cnt - 1], r_g1[m_cnt - 1])
        _p2p_exchange(topo, g0, [])
        return agg

    # Stage 0:
    s0: list[_S0State] = states  # type: ignore[assignment]

    def _do_b2(k: int, rg2: list[torch.Tensor]) -> list[torch.Tensor]:
        g1, h23 = _pp2_seg2_bwd(
            s0[k],
            rg2,
            teacher_taps_list[k],
            _hid_align_weights(tok_ws[k], text_ws[k]),
            global_w_sum,
            hidden_align_weight=hidden_align_weight,
            num_total_taps=num_total_taps,
        )
        agg["hid_s0"] += h23
        return g1

    def _do_b0a(k: int) -> None:
        agg["hid_s0"] += _pp2_seg0a_bwd(
            s0[k],
            teacher_taps_list[k],
            _hid_align_weights(tok_ws[k], text_ws[k]),
            global_w_sum,
            hidden_align_weight=hidden_align_weight,
            num_total_taps=num_total_taps,
        )

    if m_cnt == 1:
        rg4 = _p2p_exchange(topo, [], spec_1(0))
        g3 = _pp2_seg4_bwd(s0[0], rg4)
        del rg4
        _p2p_exchange(topo, g3, [])
        del g3
        rg2 = _p2p_exchange(topo, [], spec_1(0))
        g1 = _do_b2(0, rg2)
        del rg2
        _p2p_exchange(topo, g1, [])
        del g1
        rg0 = _p2p_exchange(topo, [], spec_3(0))
        _pp2_seg0b_bwd(s0[0], rg0)
        del rg0
        _do_b0a(0)
        return agg

    if m_cnt == 2:
        rg4_0 = _p2p_exchange(topo, [], spec_1(0))
        g3_0 = _pp2_seg4_bwd(s0[0], rg4_0)
        rg4_1 = _p2p_exchange(topo, g3_0, spec_1(1))
        g3_1 = _pp2_seg4_bwd(s0[1], rg4_1)
        rg2_0 = _p2p_exchange(topo, g3_1, spec_1(0))
        g1_0 = _do_b2(0, rg2_0)
        rg2_1 = _p2p_exchange(topo, g1_0, spec_1(1))
        g1_1 = _do_b2(1, rg2_1)
        rg0_0 = _p2p_exchange(topo, g1_1, spec_3(0))
        _pp2_seg0b_bwd(s0[0], rg0_0); _do_b0a(0)
        rg0_1 = _p2p_exchange(topo, [], spec_3(1))
        _pp2_seg0b_bwd(s0[1], rg0_1); _do_b0a(1)
        return agg

    r_g4: list[list[torch.Tensor]] = [None] * m_cnt  # type: ignore[list-item]
    r_g2: list[list[torch.Tensor]] = [None] * m_cnt  # type: ignore[list-item]
    r_g0: list[list[torch.Tensor]] = [None] * m_cnt  # type: ignore[list-item]
    # Warmup (ticks 0..3):
    r_g4[0] = _p2p_exchange(topo, [], spec_1(0))
    g3 = _pp2_seg4_bwd(s0[0], r_g4[0])
    _p2p_exchange(topo, g3, [])
    r_g2[0] = _p2p_exchange(topo, [], spec_1(0))
    # Steady-state 4-tick 100%-busy kernel:
    for k in range(1, m_cnt):
        g1 = _do_b2(k - 1, r_g2[k - 1])
        r_g4[k] = _p2p_exchange(topo, g1, spec_1(k))
        g3 = _pp2_seg4_bwd(s0[k], r_g4[k])
        r_g0[k - 1] = _p2p_exchange(topo, g3, spec_3(k - 1))
        _pp2_seg0b_bwd(s0[k - 1], r_g0[k - 1])
        r_g2[k] = _p2p_exchange(topo, [], spec_1(k))
        if k + 1 < m_cnt:
            _do_b0a(k - 1)
    # Cooldown:
    g1 = _do_b2(m_cnt - 1, r_g2[m_cnt - 1])
    _p2p_exchange(topo, g1, [])
    _do_b0a(m_cnt - 2)
    r_g0[m_cnt - 1] = _p2p_exchange(topo, [], spec_3(m_cnt - 1))
    _pp2_seg0b_bwd(s0[m_cnt - 1], r_g0[m_cnt - 1])
    _do_b0a(m_cnt - 1)
    return agg


def run_pp2_ts_1f1b(
    topo: DistTopology,
    student: StandaloneInklingStage,
    teacher: StandaloneInklingStage,
    metas: list[PackedBatchMeta],
    input_ids_list: list[torch.Tensor],
    labels_list: list[torch.Tensor],
    tok_ws: list[torch.Tensor],
    text_ws: list[torch.Tensor],
    *,
    need_teacher_flags: list[bool],
    global_w_sum: float,
    tap_ids: tuple[int, ...],
    q_chunk: int,
    distill_chunk: int,
    reverse_kl_weight: float,
    hidden_align_weight: float,
) -> dict[str, float]:
    """Interleaved Teacher+Student Forward vs Student Backward `PP=2` 1F1B (`max_live = 1.5x S0 / 1.0x S1`!).

    Pairs `(Teacher_F + Student_F)` (`~0.22s/unit`) directly against `Student_B` (`~0.21-0.25s/unit`)
    across full-duplex bidirectional P2P exchanges, achieving `~90-93%` pipeline efficiency while
    cutting live activation memory `5.3x` vs GPipe `wave=8` so Selective/Zero-AC fits on 80-96 GB GPUs!
    """
    m_cnt = len(metas)
    assert m_cnt >= 2
    h_dim = student.config.hidden_size
    tap_set = set(int(x) for x in tap_ids)
    num_total_taps = len(tap_ids)
    spec_1 = lambda k: [((metas[k].seq_len, h_dim), torch.bfloat16)]
    spec_3 = lambda k: [((metas[k].seq_len, h_dim), torch.bfloat16)] * 3

    agg = {"loss_kd": 0.0, "kl_term": 0.0, "ce_term": 0.0, "hid_s0": 0.0, "hid_s1": 0.0}

    if topo.is_first_stage:
        s0: list[_S0State | None] = [_S0State(meta=metas[k]) for k in range(m_cnt)]
        t0: list[_S0State | None] = [_S0State(meta=metas[k]) if need_teacher_flags[k] else None for k in range(m_cnt)]

        def _f0(k: int) -> list[torch.Tensor]:
            out_t: list[torch.Tensor] = []
            if need_teacher_flags[k]:
                with torch.no_grad():
                    assert t0[k] is not None
                    out_t = _pp2_seg0_fwd(teacher, t0[k], input_ids_list[k], tap_set, q_chunk, need_grad=False)  # type: ignore[arg-type]
            assert s0[k] is not None
            out_s = _pp2_seg0_fwd(student, s0[k], input_ids_list[k], tap_set, q_chunk, need_grad=True)  # type: ignore[arg-type]
            return out_t + out_s

        def _f2(k: int, r_ts: list[torch.Tensor]) -> list[torch.Tensor]:
            nt = need_teacher_flags[k]
            r_t = r_ts[:1] if nt else []
            r_s = r_ts[1:] if nt else r_ts
            out_t: list[torch.Tensor] = []
            if nt:
                with torch.no_grad():
                    assert t0[k] is not None
                    out_t = _pp2_seg2_fwd(teacher, t0[k], r_t, False, tap_set, q_chunk)  # type: ignore[arg-type]
            assert s0[k] is not None
            out_s = _pp2_seg2_fwd(student, s0[k], r_s, True, tap_set, q_chunk)  # type: ignore[arg-type]
            return out_t + out_s

        def _f4(k: int, r_ts: list[torch.Tensor]) -> list[torch.Tensor]:
            nt = need_teacher_flags[k]
            r_t = r_ts[:1] if nt else []
            r_s = r_ts[1:] if nt else r_ts
            out_t: list[torch.Tensor] = []
            if nt:
                with torch.no_grad():
                    assert t0[k] is not None
                    out_t = _pp2_seg4_fwd(teacher, t0[k], r_t, False, tap_set, q_chunk)  # type: ignore[arg-type]
            assert s0[k] is not None
            out_s = _pp2_seg4_fwd(student, s0[k], r_s, True, tap_set, q_chunk)  # type: ignore[arg-type]
            return out_t + out_s

        def _b2(k: int, r_g2: list[torch.Tensor]) -> list[torch.Tensor]:
            assert s0[k] is not None
            t_taps = t0[k].taps if t0[k] is not None else {}  # type: ignore[union-attr]
            g1, h23 = _pp2_seg2_bwd(
                s0[k],  # type: ignore[arg-type]
                r_g2,
                t_taps,
                _hid_align_weights(tok_ws[k], text_ws[k]),
                global_w_sum,
                hidden_align_weight=hidden_align_weight,
                num_total_taps=num_total_taps,
            )
            agg["hid_s0"] += h23
            return g1

        def _b0_finish(k: int, r_g0: list[torch.Tensor]) -> None:
            assert s0[k] is not None
            _pp2_seg0b_bwd(s0[k], r_g0)  # type: ignore[arg-type]
            t_taps = t0[k].taps if t0[k] is not None else {}  # type: ignore[union-attr]
            agg["hid_s0"] += _pp2_seg0a_bwd(
                s0[k],  # type: ignore[arg-type]
                t_taps,
                _hid_align_weights(tok_ws[k], text_ws[k]),
                global_w_sum,
                hidden_align_weight=hidden_align_weight,
                num_total_taps=num_total_taps,
            )
            s0[k] = None
            t0[k] = None

        # Warmup mb 0:
        _p2p_exchange(topo, _f0(0), [])
        r_1 = _p2p_exchange(topo, [], (spec_1(0) if need_teacher_flags[0] else []) + spec_1(0))
        _p2p_exchange(topo, _f2(0, r_1), [])
        del r_1
        r_3 = _p2p_exchange(topo, [], (spec_1(0) if need_teacher_flags[0] else []) + spec_1(0))
        _p2p_exchange(topo, _f4(0, r_3), [])
        del r_3

        # Steady-state bidirectional 1F1B:
        for k in range(m_cnt - 1):
            kn = k + 1
            nt_n = need_teacher_flags[kn]
            r_b4 = _p2p_exchange(topo, _f0(kn), spec_1(k))
            assert s0[k] is not None
            g3 = _pp2_seg4_bwd(s0[k], r_b4)  # type: ignore[arg-type]
            r_f1 = _p2p_exchange(topo, g3, (spec_1(kn) if nt_n else []) + spec_1(kn))
            del g3
            r_b2 = _p2p_exchange(topo, _f2(kn, r_f1), spec_1(k))
            del r_f1
            g1 = _b2(k, r_b2)
            r_f3 = _p2p_exchange(topo, g1, (spec_1(kn) if nt_n else []) + spec_1(kn))
            del g1
            r_b0 = _p2p_exchange(topo, _f4(kn, r_f3), spec_3(k))
            del r_f3
            _b0_finish(k, r_b0)

        # Cooldown last mb:
        kl = m_cnt - 1
        r_b4 = _p2p_exchange(topo, [], spec_1(kl))
        assert s0[kl] is not None
        g3 = _pp2_seg4_bwd(s0[kl], r_b4)  # type: ignore[arg-type]
        _p2p_exchange(topo, g3, [])
        del g3
        r_b2 = _p2p_exchange(topo, [], spec_1(kl))
        g1 = _b2(kl, r_b2)
        _p2p_exchange(topo, g1, [])
        del g1
        r_b0 = _p2p_exchange(topo, [], spec_3(kl))
        _b0_finish(kl, r_b0)
        return agg

    # Stage 1:
    s1: list[_S1State | None] = [_S1State(meta=metas[k]) for k in range(m_cnt)]
    t1: list[_S1State | None] = [_S1State(meta=metas[k]) if need_teacher_flags[k] else None for k in range(m_cnt)]

    def _f1(k: int, r_ts: list[torch.Tensor]) -> list[torch.Tensor]:
        nt = need_teacher_flags[k]
        r_t = r_ts[:3] if nt else []
        r_s = r_ts[3:] if nt else r_ts
        out_t: list[torch.Tensor] = []
        if nt:
            with torch.no_grad():
                assert t1[k] is not None
                out_t = _pp2_seg1_fwd(teacher, t1[k], r_t, False, tap_set, q_chunk)  # type: ignore[arg-type]
        assert s1[k] is not None
        out_s = _pp2_seg1_fwd(student, s1[k], r_s, True, tap_set, q_chunk)  # type: ignore[arg-type]
        return out_t + out_s

    def _f3(k: int, r_ts: list[torch.Tensor]) -> list[torch.Tensor]:
        nt = need_teacher_flags[k]
        r_t = r_ts[:1] if nt else []
        r_s = r_ts[1:] if nt else r_ts
        out_t: list[torch.Tensor] = []
        if nt:
            with torch.no_grad():
                assert t1[k] is not None
                out_t = _pp2_seg3_fwd(teacher, t1[k], r_t, False, tap_set, q_chunk)  # type: ignore[arg-type]
        assert s1[k] is not None
        out_s = _pp2_seg3_fwd(student, s1[k], r_s, True, tap_set, q_chunk)  # type: ignore[arg-type]
        return out_t + out_s

    def _f5_and_b5(k: int, r_ts: list[torch.Tensor]) -> list[torch.Tensor]:
        nt = need_teacher_flags[k]
        r_t = r_ts[:1] if nt else []
        r_s = r_ts[1:] if nt else r_ts
        if nt:
            with torch.no_grad():
                assert t1[k] is not None
                _pp2_seg5_fwd(teacher, t1[k], r_t, False, tap_set, q_chunk)  # type: ignore[arg-type]
                assert t1[k].final_h is not None  # type: ignore[union-attr]
                t_fh = t1[k].final_h.detach()  # type: ignore[union-attr]
                t_taps = dict(t1[k].taps)  # type: ignore[union-attr]
                t1[k].final_h = None  # type: ignore[union-attr]
                t1[k].taps.clear()  # type: ignore[union-attr]
        else:
            t_fh = torch.empty((metas[k].seq_len, h_dim), dtype=torch.bfloat16, device="cpu")
            t_taps = {}
        assert s1[k] is not None
        _pp2_seg5_fwd(student, s1[k], r_s, True, tap_set, q_chunk)  # type: ignore[arg-type]
        met = _pp2_seg5b_bwd(
            student,
            s1[k],  # type: ignore[arg-type]
            t_fh,
            t_taps,
            teacher.unembed_weight,
            labels_list[k],
            tok_ws[k],
            text_ws[k],
            global_w_sum,
            reverse_kl_weight=reverse_kl_weight,
            hidden_align_weight=hidden_align_weight,
            num_total_taps=num_total_taps,
            distill_chunk=distill_chunk,
            teacher_head_fp8=teacher.unembed_fp8,
        )
        agg["loss_kd"] += met["loss_kd"]
        agg["kl_term"] += met["kl_term"]
        agg["ce_term"] += met["ce_term"]
        agg["hid_s1"] += met["hid_s1"]
        g4, h41 = _pp2_seg5a_bwd(
            s1[k],  # type: ignore[arg-type]
            t_taps,
            _hid_align_weights(tok_ws[k], text_ws[k]),
            global_w_sum,
            hidden_align_weight=hidden_align_weight,
            num_total_taps=num_total_taps,
        )
        agg["hid_s1"] += h41
        t1[k] = None
        return g4

    # Warmup mb 0:
    r_0 = _p2p_exchange(topo, [], (spec_3(0) if need_teacher_flags[0] else []) + spec_3(0))
    _p2p_exchange(topo, _f1(0, r_0), [])
    del r_0
    r_2 = _p2p_exchange(topo, [], (spec_1(0) if need_teacher_flags[0] else []) + spec_1(0))
    _p2p_exchange(topo, _f3(0, r_2), [])
    del r_2
    r_f4_cur = _p2p_exchange(topo, [], (spec_1(0) if need_teacher_flags[0] else []) + spec_1(0))

    # Steady-state bidirectional 1F1B:
    for k in range(m_cnt - 1):
        kn = k + 1
        nt_n = need_teacher_flags[kn]
        g4 = _f5_and_b5(k, r_f4_cur)
        r_f0 = _p2p_exchange(topo, g4, (spec_3(kn) if nt_n else []) + spec_3(kn))
        del g4
        r_b3 = _p2p_exchange(topo, _f1(kn, r_f0), spec_1(k))
        del r_f0
        assert s1[k] is not None
        g2 = _pp2_seg3_bwd(s1[k], r_b3)  # type: ignore[arg-type]
        r_f2 = _p2p_exchange(topo, g2, (spec_1(kn) if nt_n else []) + spec_1(kn))
        del g2
        r_b1 = _p2p_exchange(topo, _f3(kn, r_f2), spec_1(k))
        del r_f2
        g0 = _pp2_seg1_bwd(s1[k], r_b1)  # type: ignore[arg-type]
        s1[k] = None
        r_f4_cur = _p2p_exchange(topo, g0, (spec_1(kn) if nt_n else []) + spec_1(kn))
        del g0

    # Cooldown last mb:
    kl = m_cnt - 1
    g4 = _f5_and_b5(kl, r_f4_cur)
    _p2p_exchange(topo, g4, [])
    del g4
    r_b3 = _p2p_exchange(topo, [], spec_1(kl))
    assert s1[kl] is not None
    g2 = _pp2_seg3_bwd(s1[kl], r_b3)  # type: ignore[arg-type]
    _p2p_exchange(topo, g2, [])
    del g2
    r_b1 = _p2p_exchange(topo, [], spec_1(kl))
    g0 = _pp2_seg1_bwd(s1[kl], r_b1)  # type: ignore[arg-type]
    s1[kl] = None
    _p2p_exchange(topo, g0, [])
    del g0
    return agg


# ========================================================================================
# 4. Evaluation, Step-0 Verify, Resumable Checkpoints, & Main Training Orchestrator
# ========================================================================================


def cosine_lr_scale(step: int, max_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    """Zero-indexed optimizer step -> multiplicative LR scale in `[min_lr_ratio, 1.0]`."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if max_steps <= warmup_steps:
        return float(min_lr_ratio)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))))
    return float(min_lr_ratio) + 0.5 * (1.0 - float(min_lr_ratio)) * (1.0 + math.cos(math.pi * progress))


def _resolve_dense_file(fit_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"--dense-file not found: {explicit}")
        return explicit
    for cand in (
        "dense.fit-attn-b5c-out-b5c-healed.safetensors",
        "dense.fit-attn-b5c-out-b5c.safetensors",
        "dense.fit-attn-b6-out-b6-healed.safetensors",
        "dense.fit-attn-b6-out-b6.safetensors",
    ):
        p = fit_dir / cand
        if p.exists():
            return p
    raise FileNotFoundError(f"no dense safetensors found in {fit_dir}; pass --dense-file explicitly")


def _verify_step0_byte_identity(input_fit_dir: Path, step0_dir: Path, fit_tag: str) -> int:
    """Verify every exported Box 12 expert safetensors file is SHA256 byte-identical to input."""
    in_files = sorted(input_fit_dir.glob(f"layer*.fit-{fit_tag}.b*.safetensors"))
    if not in_files:
        raise RuntimeError(f"no input expert files matching layer*.fit-{fit_tag}.b*.safetensors in {input_fit_dir}")
    checked = 0
    for src in in_files:
        dst = step0_dir / src.name
        if not dst.exists():
            raise RuntimeError(f"STEP-0 VERIFY FAILED: missing exported file {dst.name}")
        h1 = hashlib.sha256(src.read_bytes()).hexdigest()
        h2 = hashlib.sha256(dst.read_bytes()).hexdigest()
        if h1 != h2:
            raise RuntimeError(f"STEP-0 VERIFY FAILED: byte mismatch in {src.name} ({h1[:12]} != {h2[:12]})")
        checked += 1
    sums = step0_dir / "SHA256SUMS"
    if not sums.exists():
        raise RuntimeError("STEP-0 VERIFY FAILED: missing SHA256SUMS")
    return checked


def compute_pack_source_sha256(source_spec: str) -> str:
    """Compute a path-independent SHA-256 fingerprint over all pack files referenced by `source_spec`."""
    entries: list[dict[str, Any]] = []
    for raw_item in str(source_spec).split(","):
        item = raw_item.strip()
        if not item:
            continue
        if ":" in item and not Path(item).exists():
            p_str, w_str = item.rsplit(":", 1)
        else:
            p_str, w_str = item, "1"
        p = Path(p_str.strip())
        if not p.is_dir():
            raise FileNotFoundError(f"Pack source directory not found: {p}")
        file_hashes: dict[str, str] = {}
        for fp in sorted(p.iterdir(), key=lambda x: x.name):
            if not fp.is_file() or fp.name.startswith("."):
                continue
            h = hashlib.sha256()
            with open(fp, "rb") as fh:
                for blk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(blk)
            file_hashes[fp.name] = h.hexdigest()
        if not file_hashes:
            raise RuntimeError(f"Pack source directory contains no regular files: {p}")
        entries.append({"files": file_hashes, "weight": str(w_str).strip()})
    if not entries:
        raise ValueError(f"Empty pack source_spec: {source_spec!r}")
    return hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


@torch.no_grad()
def evaluate_packed_source(
    topo: DistTopology,
    student: StandaloneInklingStage,
    teacher: StandaloneInklingStage,
    source_spec: str,
    *,
    seq_len: int,
    label: str,
    tag: str,
    kind_names: list[str],
    max_windows: int = 0,
    distill_chunk: int = 4096,
    q_chunk: int = 4096,
    ema: StageEMA | None = None,
    use_ema: bool = False,
    use_kv_quant: bool = False,
) -> dict[str, Any]:
    """Exact full-vocab Forward KL + CE + top-1 eval across `PP=1`, `PP=2`, and `DP x PP=2`."""
    ds = PackedWindows(source_spec, seq_len)
    total_win = len(ds) if max_windows <= 0 else min(len(ds), int(max_windows))
    steps_per_dp = (total_win + topo.dp_size - 1) // topo.dp_size
    sums = torch.zeros((256, 4), dtype=torch.float64, device=topo.device)

    was_train = student.training
    was_fp8 = bool(student.use_fp8)
    layer_was_fp8 = [bool(getattr(l, "use_fp8", False)) for l in student.layers.values()]
    student.eval()
    if was_fp8:
        student.use_fp8 = False
        for l in student.layers.values():
            l.use_fp8 = False  # type: ignore[attr-defined]
    ctx = ema.apply_shadow() if (use_ema and ema is not None) else nullcontext()
    t0 = time.perf_counter()
    try:
        with ctx:
            for s_idx in range(steps_per_dp):
                logical = s_idx * topo.dp_size + topo.dp_rank
                item = ds[logical % total_win]
                ids = item["input_ids"].reshape(-1)
                pos = item["position_ids"].reshape(-1)
                pad = item["padding_mask"].reshape(-1)
                meta = PackedBatchMeta.from_batch(
                    pos, pad, student.config, topo.device, use_kv_quant=bool(use_kv_quant)
                )

                if topo.pp_size == 1:
                    s_hid, _ = student.forward_full_pp1(ids, meta, tap_ids=(), q_chunk=q_chunk)
                    t_hid, _ = teacher.forward_full_pp1(ids, meta, tap_ids=(), q_chunk=q_chunk)
                else:
                    s_st = run_pp2_wave_forward(
                        topo, student, [meta], [ids], need_grad=False, tap_ids=(), q_chunk=q_chunk
                    )
                    s_hid = s_st[0].final_h if topo.is_last_stage else None  # type: ignore[union-attr]
                    del s_st
                    t_st = run_pp2_wave_forward(
                        topo, teacher, [meta], [ids], need_grad=False, tap_ids=(), q_chunk=q_chunk
                    )
                    t_hid = t_st[0].final_h if topo.is_last_stage else None  # type: ignore[union-attr]
                    del t_st

                if topo.is_last_stage and logical < total_win:
                    assert s_hid is not None and t_hid is not None
                    labels = item["labels"].reshape(-1).to(device=topo.device, dtype=torch.int64)
                    codes = item["kind_role"].reshape(-1).to(device=topo.device, dtype=torch.int64)
                    valid_lbl = labels != IGNORED_LABEL
                    target = {"kind": "live", "hidden": t_hid, "head": teacher.unembed_weight, "labels": labels}
                    cap = student.config.final_logit_cap
                    for i0 in range(0, s_hid.shape[0], distill_chunk):
                        sl = slice(i0, i0 + distill_chunk)
                        kl, ce, s_top1, t_top1 = fused_live_eval_chunk(
                            s_hid[sl],
                            student.unembed_weight,
                            t_hid[sl],
                            teacher.unembed_weight,
                            labels[sl],
                            cap,
                            reverse_kl_weight=0.0,
                            s_head_fp8=student.unembed_fp8,
                            t_head_fp8=teacher.unembed_fp8,
                        )
                        agree = (s_top1 == t_top1).float()
                        pc = codes[sl]
                        keep = valid_lbl[sl] & (pc != PAD_SENTINEL) & (pc != DOC_END_SENTINEL)
                        if keep.any():
                            vals = torch.stack((torch.ones_like(kl), kl, ce, agree), dim=-1)[keep].double()
                            sums.index_add_(0, pc[keep], vals)
    finally:
        if was_fp8:
            student.use_fp8 = True
            for l, lf in zip(student.layers.values(), layer_was_fp8):
                l.use_fp8 = lf  # type: ignore[attr-defined]
        student.train(was_train)

    if topo.dp_gpu_group is not None and dist.is_initialized() and dist.get_world_size(topo.dp_gpu_group) > 1:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM, group=topo.dp_gpu_group)
    if topo.pp_group is not None and dist.is_initialized() and dist.get_world_size(topo.pp_group) > 1:
        # Broadcast Stage 1's aggregated sums to Stage 0 so rank 0 logs and checks gates cleanly!
        src_rank = topo.dp_rank * topo.pp_size + (topo.pp_size - 1)
        dist.broadcast(sums, src=src_rank, group=topo.pp_group)

    per_bucket: dict[str, dict[str, float]] = {}
    tot_pos = tot_kl = tot_ce = tot_ag = 0.0
    for code, name in enumerate(kind_names):
        for is_prompt, role in ((0, "reply"), (1, "prompt")):
            b = (code << 1) | is_prompt
            cnt = float(sums[b, 0].item())
            if cnt > 0:
                km = float(sums[b, 1].item()) / cnt
                cm = float(sums[b, 2].item()) / cnt
                am = float(sums[b, 3].item()) / cnt
                per_bucket[f"{name}/{role}"] = {"tokens": int(cnt), "kl": km, "ce": cm, "top1": am}
                tot_pos += cnt
                tot_kl += float(sums[b, 1].item())
                tot_ce += float(sums[b, 2].item())
                tot_ag += float(sums[b, 3].item())
                if topo.is_writer:
                    logger.info(
                        "heal eval %s [%s]: %s/%s (%d tok) KL=%.6f CE=%.6f top1=%.4f",
                        label,
                        tag,
                        name,
                        role,
                        int(cnt),
                        km,
                        cm,
                        am,
                    )

    if tot_pos <= 0:
        raise RuntimeError(f"eval [{tag}] ({label}) evaluated 0 valid tokens!")
    mean_kl = tot_kl / tot_pos
    mean_ce = tot_ce / tot_pos
    mean_ag = tot_ag / tot_pos
    dt = time.perf_counter() - t0
    if topo.is_writer:
        logger.info(
            "heal eval %s [%s]: ALL (%d tok, %d win, %.1fs) KL=%.6f CE=%.6f top1=%.4f",
            label,
            tag,
            int(tot_pos),
            total_win,
            dt,
            mean_kl,
            mean_ce,
            mean_ag,
        )
    return {
        "tag": tag,
        "label": label,
        "source_sha256": compute_pack_source_sha256(source_spec),
        "seq_len": int(seq_len),
        "windows": total_win,
        "tokens": int(tot_pos),
        "kl": mean_kl,
        "ce": mean_ce,
        "top1": mean_ag,
        "seconds": round(dt, 2),
        "buckets": per_bucket,
    }


def _launch_bg_rclone(
    src_dir: Path,
    remote_dest: str,
    *,
    resume_dir: Path | None = None,
    resume_remote: str = "",
) -> threading.Thread:
    def _worker() -> None:
        try:
            cmd = ["rclone", "copy", str(src_dir), remote_dest, "--transfers=4", "--checkers=8"]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                logger.warning("background rclone to %s failed (rc=%d): %s", remote_dest, res.returncode, res.stderr[-400:])
            else:
                logger.info("background rclone completed: %s -> %s", src_dir.name, remote_dest)
            if resume_dir is not None and resume_remote:
                # Sync lightweight resume metadata + GPU optimizer state (~300 MB; excludes 56 GB offload blobs)
                # so hard-evicted interruptible runs can resume cleanly with exact cursor, tokens & step0_metrics!
                cmd2 = [
                    "rclone",
                    "copy",
                    str(resume_dir),
                    resume_remote,
                    "--exclude",
                    "offload_stage*.pt*",
                    "--exclude",
                    "*.partial",
                    "--transfers=4",
                    "--checkers=8",
                ]
                res2 = subprocess.run(cmd2, capture_output=True, text=True, check=False)
                if res2.returncode != 0:
                    logger.warning("background rclone resume-meta to %s failed (rc=%d): %s", resume_remote, res2.returncode, res2.stderr[-400:])
        except Exception as exc:
            logger.warning("background rclone exception: %s", exc)

    t = threading.Thread(target=_worker, daemon=False)
    t.start()
    return t


def _verify_export_sha256(export_dir: Path) -> None:
    """Verify every file listed in `export_dir/SHA256SUMS` before trusting a resume export."""
    sums = export_dir / "SHA256SUMS"
    if not sums.exists():
        raise FileNotFoundError(f"Resume verification failed: missing {sums}")
    lines = [ln.strip() for ln in sums.read_text().splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"Resume verification failed: empty {sums}")
    for ln in lines:
        expected, fname = ln.split(None, 1)
        fpath = export_dir / fname.strip()
        if not fpath.exists():
            raise FileNotFoundError(f"Resume verification failed: missing {fpath}")
        h = hashlib.sha256()
        with open(fpath, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 24), b""):
                h.update(blk)
        if h.hexdigest() != expected:
            raise RuntimeError(f"Resume verification failed: SHA256 mismatch on {fpath}")


def save_resume_checkpoint(
    topo: DistTopology,
    student: StandaloneInklingStage,
    optimizer: torch.optim.Optimizer,
    offload_opt: AsyncHostTrellisOptimizer | None,
    ema: StageEMA | None,
    *,
    output_dir: Path,
    step: int,
    last_resnap_step: int,
    sample_cursor: int,
    replay_cursor: int,
    tokens_nonpad: int,
    tokens_supervised: int,
    max_doc_len: int,
    codes_frozen: bool,
    dense_output_name: str,
    step0_metrics: dict[str, Any] | None = None,
    teacher_sculptor: dict[str, Any] | None = None,
    fit_dir_sha256sums: str | None = None,
    save_offload_state: bool = True,
    keep_last_resume: int = 1,
    rclone_remote: str = "",
) -> tuple[Path, threading.Thread | None]:
    """Save transactional verified Box 12 export + exact per-stage & per-rank resumable state."""
    if offload_opt is not None:
        offload_opt.wait_step()

    exp_dir = output_dir / "export" / f"step-{step}"
    student.export_box12(
        exp_dir,
        dense_output_name=dense_output_name,
        pp_group=topo.pp_group,
        is_dp_rank0=topo.is_dp_rank0,
    )
    if dist.is_initialized():
        dist.barrier()
    # Repoint `student.dense_file` & `student.table_dir` onto the freshly published export BEFORE pruning old exports!
    # Otherwise resuming from step-160 then pruning export/step-160 at step-320 deletes the live process's dense_file.
    if student.dense_file is not None:
        student.dense_file = exp_dir / dense_output_name
    if student.table_dir is not None:
        student.table_dir = exp_dir

    res_dir = output_dir / "resume" / f"step-{step}"
    if topo.is_writer:
        res_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    # Save per-global-rank RNG state so every DP replica restores its exact RNG stream!
    rng_tmp = res_dir / f"rng_rank{topo.rank}.pt.partial"
    rng_dst = res_dir / f"rng_rank{topo.rank}.pt"
    torch.save(
        {
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(topo.device) if topo.device.type == "cuda" else None,
        },
        rng_tmp,
    )
    os.replace(rng_tmp, rng_dst)

    if topo.is_dp_rank0:
        live_u_lat: dict[str, torch.Tensor] = {}
        for name, p in student.named_parameters():
            if name.endswith(".u_lat") and p.requires_grad:
                live_u_lat[name] = p.detach().cpu()

        state = {
            "step": int(step),
            "last_resnap_step": int(last_resnap_step),
            "stage_id": int(topo.stage_id),
            "pp_size": int(topo.pp_size),
            "dp_size": int(topo.dp_size),
            "sample_cursor": int(sample_cursor),
            "replay_cursor": int(replay_cursor),
            "tokens_nonpad": int(tokens_nonpad),
            "tokens_supervised": int(tokens_supervised),
            "max_doc_len": int(max_doc_len),
            "codes_frozen": bool(codes_frozen),
            "step0_metrics": step0_metrics or {},
            "teacher_sculptor": teacher_sculptor if teacher_sculptor is not None else {"enabled": False},
            "fit_dir_sha256sums": fit_dir_sha256sums,
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "offload_active": bool(offload_opt is not None and offload_opt.active),
            "offload_step_counts": offload_opt.step_counts() if offload_opt is not None else [],
            "has_live_u_lat": bool(live_u_lat),
        }
        tmp_st = res_dir / f"trainer_stage{topo.stage_id}.pt.partial"
        dst_st = res_dir / f"trainer_stage{topo.stage_id}.pt"
        torch.save(state, tmp_st)
        os.replace(tmp_st, dst_st)

        if live_u_lat:
            tmp_u = res_dir / f"u_lat_stage{topo.stage_id}.pt.partial"
            dst_u = res_dir / f"u_lat_stage{topo.stage_id}.pt"
            torch.save(live_u_lat, tmp_u)
            os.replace(tmp_u, dst_u)

        if save_offload_state and offload_opt is not None and offload_opt.active:
            tmp_off = res_dir / f"offload_stage{topo.stage_id}.pt.partial"
            dst_off = res_dir / f"offload_stage{topo.stage_id}.pt"
            torch.save(offload_opt.state_dict(), tmp_off)
            os.replace(tmp_off, dst_off)

    if dist.is_initialized():
        dist.barrier()

    bg_thread: threading.Thread | None = None
    if topo.is_writer:
        meta_tmp = res_dir / "meta.json.partial"
        meta_dst = res_dir / "meta.json"
        meta_tmp.write_text(
            json.dumps(
                {
                    "step": int(step),
                    "last_resnap_step": int(last_resnap_step),
                    "export_dir": str(exp_dir),
                    "dense_output_name": str(dense_output_name),
                    "pp_size": int(topo.pp_size),
                    "dp_size": int(topo.dp_size),
                    "sample_cursor": int(sample_cursor),
                    "replay_cursor": int(replay_cursor),
                    "tokens_nonpad": int(tokens_nonpad),
                    "tokens_supervised": int(tokens_supervised),
                    "max_doc_len": int(max_doc_len),
                    "codes_frozen": bool(codes_frozen),
                    "saved_offload_state": bool(save_offload_state and offload_opt is not None and offload_opt.active),
                    "teacher_sculptor": teacher_sculptor if teacher_sculptor is not None else {"enabled": False},
                    "fit_dir_sha256sums": fit_dir_sha256sums,
                },
                indent=2,
            )
            + "\n"
        )
        os.replace(meta_tmp, meta_dst)
        # Prune older resume generations only AFTER the new generation is completely written & committed.
        res_root = output_dir / "resume"
        gens = sorted(
            [p for p in res_root.iterdir() if p.is_dir() and p.name.startswith("step-") and (p / "meta.json").exists()],
            key=lambda p: int(p.name.split("-")[1]),
        )
        while len(gens) > max(1, int(keep_last_resume)):
            old = gens.pop(0)
            shutil.rmtree(old, ignore_errors=True)
        # Also prune superseded intermediate `export/step-*` directories (preserving `step-0` and retained resumes!).
        keep_steps = {0} | {int(p.name.split("-")[1]) for p in gens}
        exp_root = output_dir / "export"
        if exp_root.exists():
            for ep in exp_root.iterdir():
                if ep.is_dir() and ep.name.startswith("step-"):
                    try:
                        es = int(ep.name.split("-")[1])
                    except ValueError:
                        continue
                    if es not in keep_steps:
                        shutil.rmtree(ep, ignore_errors=True)
        if rclone_remote:
            bg_thread = _launch_bg_rclone(
                exp_dir,
                f"{rclone_remote.rstrip('/')}/step-{step}",
                resume_dir=res_dir,
                resume_remote=f"{rclone_remote.rstrip('/')}/resume-step-{step}",
            )

    if dist.is_initialized():
        dist.barrier()
    return exp_dir, bg_thread


def _find_latest_resume(output_dir: Path) -> Path | None:
    res_root = output_dir / "resume"
    if not res_root.exists():
        return None
    gens = sorted(
        [p for p in res_root.iterdir() if p.is_dir() and p.name.startswith("step-") and (p / "meta.json").exists()],
        key=lambda p: int(p.name.split("-")[1]),
    )
    return gens[-1] if gens else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("train", "evaluate", "verify-step0"), default="train")
    ap.add_argument("--shipped-dir", type=Path, required=True)
    ap.add_argument("--fit-dir", type=Path, required=True)
    ap.add_argument("--table-dir", type=Path, default=None)
    ap.add_argument("--dense-file", type=Path, default=None)
    ap.add_argument("--dense-output-name", type=str, default="dense.fit-attn-b5c-out-b5c-healed.safetensors")
    ap.add_argument("--fit-tag", type=str, default="v945-bw-kkt")
    ap.add_argument(
        "--teacher-sculptor-basis",
        type=Path,
        default=None,
        help="Opt-in pinned T3 (Loop50_Coda100_wo_ud) teacher sculptor basis .pt; projects live BF16 teacher wo_ud in-memory on L6..L23 (PP=1/PP=2-safe, SHA-256 verified against intact base checkpoint & basis)",
    )
    ap.add_argument("--output-dir", type=Path, required=True)

    # Data & curriculum.
    ap.add_argument("--windows", type=str, default="", help="PackedWindows training source (comma-separated dirs[:weight])")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--preserve-positions", action="store_true")
    ap.add_argument("--replay-windows", type=str, default="", help="Optional Phase 2 short-replay PackedWindows source")
    ap.add_argument("--replay-seq-len", type=int, default=65536)
    ap.add_argument("--replay-every", type=int, default=4)
    ap.add_argument("--eval-windows", type=str, default="")
    ap.add_argument("--eval-seq-len", type=int, default=65536)
    ap.add_argument("--highctx-eval-windows", type=str, default="")
    ap.add_argument("--highctx-eval-seq-len", type=int, default=65536)
    ap.add_argument("--eval-window-count", type=int, default=0)

    # Parallelism, memory & CPU offload.
    ap.add_argument("--pp-size", type=int, choices=(1, 2), default=2)
    ap.add_argument(
        "--pp-schedule",
        choices=("auto", "ts-1f1b", "gpipe"),
        default="auto",
        help="PP=2 schedule: 'ts-1f1b' (default on 16K: 1.5x/1.0x live mbs, ~91%% eff) or 'gpipe' (required for 1M CPU-AC)",
    )
    ap.add_argument("--wave-size", type=int, default=2, help="Microbatches pipelined per PP=2 GPipe wave (1 for 1M, 2-4 for 16K)")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--replay-grad-accum", type=int, default=4)
    ap.add_argument("--offload-u-lat", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--offload-precision", choices=("int16", "fp32"), default="int16")
    ap.add_argument("--offload-gpu-grad-accum", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--async-cpu-step", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cache-indices", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--ac-mode",
        choices=("auto", "full", "moe", "keep_moe", "cheap", "none"),
        default="auto",
        help="Activation checkpointing granularity: 'full', 'moe', 'keep_moe' (keep MoE+FullAttn), 'cheap' (ckpt only controllers), 'none', or 'auto'",
    )
    ap.add_argument("--save-ac-on-cpu", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--q-chunk", type=int, default=4096)
    ap.add_argument("--distill-chunk", type=int, default=DEFAULT_CHUNK)
    ap.add_argument(
        "--bf16-weight-cache",
        choices=("auto", "all", "loop", "none"),
        default="auto",
        help="Per-step decoded BF16 Trellis weight cache across loop passes & microbatches ('auto' = loop in Phase 3 / >=120G)",
    )
    ap.add_argument(
        "--defer-trellis-bwd",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Accumulate Trellis dW in-place across all microbatches/visits and run STE backward ONCE per step (default: auto ON in Phase 1)",
    )
    ap.add_argument(
        "--fp8-student-moe",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Opt-in FP8 E4M3FN Tensor Cores for Student MoE GEMMs ONLY (Teacher, Dense Attention, Router, 200K Distill ALWAYS stay exact BF16)",
    )
    ap.add_argument(
        "--fp8",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Deprecated alias for --fp8-student-moe (Teacher/Attn/Router/200K Distill remain 100%% exact BF16)",
    )
    ap.add_argument("--fp8-weight-cache", choices=("auto", "all", "loop", "none"), default="auto")
    ap.add_argument(
        "--kv-quant-mode",
        choices=("none", "glob8_k4_v3_pk8", "glob8_k4_v3", "glob8_k3_v3_pk8", "glob8_k3_v3"),
        default="none",
        help="Student-only TurboQuant KV fake-quant STE on the 8 global visits (teacher stays clean BF16 KV)",
    )
    ap.add_argument(
        "--kv-quant-prob",
        type=float,
        default=0.85,
        help="Deterministic fraction of training microbatches with TurboQuant KV STE active (e.g. 0.85 = 85%% TQ / 15%% BF16)",
    )
    ap.add_argument("--kv-quant-sign-seed", type=int, default=20261201)
    ap.add_argument("--force-cpu", action="store_true")

    # Trainability, loss & optimization.
    ap.add_argument("--train-codes", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--train-scales", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--train-tables", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--train-controllers", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--train-sconv", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--train-queries", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lr-2b", type=float, default=2.5e-3)
    ap.add_argument("--lr-scale", type=float, default=1.0e-5)
    ap.add_argument("--lr-table", type=float, default=1.0e-4)
    ap.add_argument("--lr-controllers", type=float, default=2.0e-5)
    ap.add_argument("--lr-sconv", type=float, default=2.0e-5)
    ap.add_argument("--lr-queries", type=float, default=3.0e-5)
    ap.add_argument("--l2-anchor", type=float, default=1.0e-4)
    ap.add_argument("--reverse-kl-weight", type=float, default=0.08)
    ap.add_argument("--hidden-align-weight", type=float, default=0.05)
    ap.add_argument("--hidden-align-taps", type=str, default="5,23,41,48")
    ap.add_argument("--resnap-every", type=int, default=8)
    ap.add_argument("--proximal-pull", type=float, default=0.15)
    ap.add_argument("--resnap-use-fisher", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--phase3-freeze-step", type=int, default=-1, help="Step >=0 to freeze codes & activate continuous EMA")
    ap.add_argument("--ema-decay", type=float, default=0.99)

    # Curriculum weights (exact match to heal_gb300x8.yaml).
    ap.add_argument("--kinds", type=str, default=",".join(DEFAULT_KINDS))
    ap.add_argument("--defensive-sec-text-weight", type=float, default=0.15)
    ap.add_argument("--defensive-bcd-text-weight", type=float, default=1.0)
    ap.add_argument(
        "--defensive-bcd-prompt-weight",
        type=float,
        default=0.0,
        help="Prompt token weight for kind=defensive_bcd (0.0 prevents unmodified teacher KL on pure-CE identity prompts)",
    )
    ap.add_argument("--authored-text-weight", type=float, default=0.0)

    # Verification, logging, checkpointing & resume.
    ap.add_argument("--verify-step0", action="store_true")
    ap.add_argument("--step0-expected-kl", type=float, default=None)
    ap.add_argument("--step0-max-kl-delta", type=float, default=0.0015)
    ap.add_argument("--max-eval-kl", type=float, default=None)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--save-offload-state", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--keep-last-resume", type=int, default=1)
    ap.add_argument("--defer-table-grad", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--allow-missing-offload-resume", action="store_true")
    ap.add_argument("--rclone-remote", type=str, default="")
    ap.add_argument("--seed", type=int, default=1234)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    topo = init_topology(args.pp_size, force_cpu=args.force_cpu)
    args.output_dir.mkdir(parents=True, exist_ok=True) if topo.is_writer else None
    if dist.is_initialized():
        dist.barrier()

    torch.manual_seed(args.seed + topo.rank)
    if topo.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + topo.rank)

    kind_names = [k.strip() for k in args.kinds.split(",") if k.strip()]
    tap_ids = tuple(int(x.strip()) for x in args.hidden_align_taps.split(",") if x.strip())
    if topo.pp_size == 2 and not set(tap_ids).issubset({5, 23, 41, 48}):
        raise ValueError(
            f"Under --pp-size 2, --hidden-align-taps must be a subset of {{5, 23, 41, 48}}, got {tap_ids}"
        )
    weight_settings = {
        "kinds": args.kinds,
        "role_weights": {
            "default_reply": 1.0,
            "default_prompt": 0.03,
            "highctx_reply": 1.5,
            "highctx_prompt": 0.03,
            "ultra_1m_reply": 2.5,
            "ultra_1m_prompt": 0.05,
            "defensive_sec_reply": 1.0,
            "defensive_sec_prompt": 0.03,
            "defensive_bcd_reply": 1.0,
            "defensive_bcd_prompt": float(args.defensive_bcd_prompt_weight),
        },
        "text_weight": {
            k: v
            for k, v in (
                ("authored", args.authored_text_weight),
                ("defensive_sec", args.defensive_sec_text_weight),
                ("defensive_bcd", args.defensive_bcd_text_weight),
            )
            if k in kind_names
        },
    }
    role_table = build_role_weight_table(weight_settings, topo.device)
    text_table = build_text_weight_table(weight_settings, topo.device)

    # Auto-detect resume checkpoint before constructing models so we load latest exported codes!
    teacher_sculptor_contract = build_teacher_sculptor_contract(args.teacher_sculptor_basis)
    fit_sums_path = args.fit_dir / "SHA256SUMS"
    fit_dir_sha256sums = hashlib.sha256(fit_sums_path.read_bytes()).hexdigest() if fit_sums_path.is_file() else None
    resume_dir: Path | None = None
    resume_meta: dict[str, Any] = {}
    if args.mode == "train" and args.resume:
        def _load_and_verify_resume() -> tuple[Path | None, dict[str, Any], tuple[Any, ...]]:
            rdir = _find_latest_resume(args.output_dir)
            if rdir is None:
                return None, {}, (None, None, None, None)
            rmeta = json.loads((rdir / "meta.json").read_text())
            step_i = int(rmeta["step"])
            exp_dir_s = str(rmeta["export_dir"])
            dense_out_s = str(rmeta.get("dense_output_name", ""))
            if int(rmeta["pp_size"]) != topo.pp_size or int(rmeta["dp_size"]) != topo.dp_size:
                raise RuntimeError(
                    f"Cannot resume (DP={rmeta['dp_size']}, PP={rmeta['pp_size']}) checkpoint "
                    f"with (DP={topo.dp_size}, PP={topo.pp_size})"
                )
            saved_ts = rmeta.get("teacher_sculptor", {"enabled": False})
            if saved_ts != teacher_sculptor_contract:
                raise RuntimeError(
                    f"Cannot resume checkpoint with mismatched teacher_sculptor contract: "
                    f"checkpoint={saved_ts!r} vs current={teacher_sculptor_contract!r}"
                )
            saved_fit_sums = rmeta.get("fit_dir_sha256sums")
            if (saved_fit_sums is not None or fit_dir_sha256sums is not None) and saved_fit_sums != fit_dir_sha256sums:
                raise RuntimeError(
                    f"Cannot resume checkpoint from a different or unverified predecessor fit_dir: "
                    f"checkpoint={saved_fit_sums!r} vs current={fit_dir_sha256sums!r}"
                )
            if topo.is_writer or not dist.is_initialized():
                _verify_export_sha256(Path(exp_dir_s))
            sig = (rdir.name, step_i, exp_dir_s, dense_out_s)
            return rdir, rmeta, sig

        resume_dir, resume_meta, resume_sig = _run_coordinated(topo, "verify_resume", _load_and_verify_resume)

        # Ensure ALL ranks agreed on the exact same validated resume signature.
        if dist.is_initialized():
            all_sigs: list[Any] = [None] * dist.get_world_size()
            dist.all_gather_object(all_sigs, resume_sig)
            if len(set(all_sigs)) != 1:
                raise RuntimeError(f"Rank disagreement on selected resume checkpoint: {all_sigs!r}")

    load_fit_dir = Path(resume_meta["export_dir"]) if resume_dir is not None else args.fit_dir
    load_table_dir = load_fit_dir if resume_dir is not None else (args.table_dir or args.fit_dir)
    resume_dense = (
        (load_fit_dir / str(resume_meta["dense_output_name"]))
        if (resume_dir is not None and resume_meta.get("dense_output_name"))
        else None
    )
    load_dense_file = _run_coordinated(
        topo,
        "resolve_dense_file",
        lambda: _resolve_dense_file(load_fit_dir, resume_dense if resume_dir is not None else args.dense_file),
    )
    effective_train_codes = bool(args.train_codes and args.mode == "train" and not resume_meta.get("codes_frozen", False))
    if args.mode == "train" and args.phase3_freeze_step == 0:
        effective_train_codes = False

    if topo.is_writer:
        logger.info(
            "standalone_train: mode=%s world=%d (DP=%d x PP=%d) fit=%s resume=%s train_codes=%s offload=%s(%s, gpu_ga=%s) save_ac_cpu=%s",
            args.mode,
            topo.world_size,
            topo.dp_size,
            topo.pp_size,
            load_fit_dir,
            resume_dir.name if resume_dir is not None else "none",
            effective_train_codes,
            args.offload_u_lat,
            args.offload_precision,
            args.offload_gpu_grad_accum,
            args.save_ac_on_cpu,
        )

    # Exact-BF16 by default: Teacher, Dense Attention, Router, 200K Distill, and `--mode evaluate` are ALWAYS exact BF16.
    if args.mode == "evaluate":
        student_use_fp8: bool | None = False
    elif args.fp8_student_moe is not None:
        student_use_fp8 = bool(args.fp8_student_moe)
    elif args.fp8 is not None:
        student_use_fp8 = bool(args.fp8)
    else:
        student_use_fp8 = None

    kv_quant_cfg = _resolve_kv_quant_cfg(args.kv_quant_mode, args.kv_quant_sign_seed)
    if topo.is_writer and kv_quant_cfg is not None:
        logger.info(
            "TurboQuant KV STE ENABLED (student-only, 8 global visits): mode=%s prob=%.2f tag=%s",
            args.kv_quant_mode,
            float(args.kv_quant_prob),
            kv_quant_cfg.tag(),
        )

    t_load = time.perf_counter()
    verified_config: TextConfig | None = None
    verified_ckpt_fd: int | None = None
    verified_basis_bytes: bytes | None = None
    teacher_sculptor_report: dict[str, Any] = dict(teacher_sculptor_contract)

    try:
        if args.teacher_sculptor_basis is not None:
            def _auth_t3_inputs() -> tuple[bytes, TextConfig, int]:
                b_bytes = _read_regular_file_bytes_nofollow(args.teacher_sculptor_basis)
                b_sha = hashlib.sha256(b_bytes).hexdigest()
                if b_sha != TEACHER_SCULPTOR_T3_BASIS_SHA256:
                    raise RuntimeError(
                        f"Teacher sculptor basis SHA-256 mismatch vs compiled T3 pin: "
                        f"got {b_sha}, expected {TEACHER_SCULPTOR_T3_BASIS_SHA256}"
                    )
                v_cfg, v_fd = _open_and_verify_shipped_base_for_t3(args.shipped_dir)
                return b_bytes, v_cfg, v_fd

            # Hold local fd cleanly so even if another rank fails in _run_coordinated we still close it in finally!
            _local_ckpt_holder: list[int | None] = [None]

            def _auth_t3_wrapped() -> tuple[bytes, TextConfig]:
                b_bytes, v_cfg, v_fd = _auth_t3_inputs()
                _local_ckpt_holder[0] = v_fd
                return b_bytes, v_cfg

            try:
                verified_basis_bytes, verified_config = _run_coordinated(topo, "t3_auth_inputs", _auth_t3_wrapped)
                verified_ckpt_fd = _local_ckpt_holder[0]
                _local_ckpt_holder[0] = None
            finally:
                if _local_ckpt_holder[0] is not None:
                    os.close(_local_ckpt_holder[0])

        verified_ckpt_path = Path(f"/proc/self/fd/{verified_ckpt_fd}") if verified_ckpt_fd is not None else None

        def _build_teacher() -> StandaloneInklingStage:
            t_mod = StandaloneInklingStage(
                args.shipped_dir,
                stage_id=topo.stage_id,
                num_stages=topo.pp_size,
                is_teacher=True,
                device=topo.device,
                activation_checkpointing=False,
                ac_mode="none",
                use_fp8=False,
                fp8_weight_cache="none",
                bf16_weight_cache="none",
                kv_quant_cfg=None,
                verified_config=verified_config,
                verified_ckpt_path=verified_ckpt_path,
            )
            t_mod.eval()
            return t_mod

        teacher = _run_coordinated(topo, "load_teacher", _build_teacher)

        if args.teacher_sculptor_basis is not None:
            assert verified_basis_bytes is not None
            local_sculpt = _run_coordinated(
                topo,
                "apply_t3_teacher_sculptor",
                lambda: apply_teacher_sculptor_t3_in_memory(
                    teacher,
                    args.teacher_sculptor_basis,
                    raw_basis_bytes=verified_basis_bytes,
                ),
            )
            if topo.pp_group is not None and dist.is_initialized() and dist.get_world_size(topo.pp_group) > 1:
                gathered_sculpt: list[dict[str, Any]] = [None] * dist.get_world_size(topo.pp_group)  # type: ignore[list-item]
                dist.all_gather_object(gathered_sculpt, local_sculpt, group=topo.pp_group)
            else:
                gathered_sculpt = [local_sculpt]

            def _check_pp_coverage() -> dict[str, float]:
                all_edited_layers = [li for rep in gathered_sculpt for li in rep["layers_edited_local"]]
                want_all_layers = list(TEACHER_SCULPTOR_T3_LOOP_LAYERS) + list(TEACHER_SCULPTOR_T3_CODA_LAYERS)
                if len(all_edited_layers) != len(want_all_layers) or sorted(all_edited_layers) != want_all_layers:
                    raise RuntimeError(
                        f"Cross-PP T3 teacher sculptor coverage mismatch: got {all_edited_layers}, expected {want_all_layers}"
                    )
                return {
                    "max_err_fp32": max(float(rep["max_err_fp32"]) for rep in gathered_sculpt),
                    "max_harm_fp32": max(float(rep["max_harm_fp32"]) for rep in gathered_sculpt),
                    "max_err_bf16": max(float(rep["max_err_bf16"]) for rep in gathered_sculpt),
                    "max_harm_bf16": max(float(rep["max_harm_bf16"]) for rep in gathered_sculpt),
                }

            teacher_sculptor_report.update(_run_coordinated(topo, "verify_t3_pp_coverage", _check_pp_coverage))
            if topo.is_writer:
                logger.info(
                    "In-memory T3 teacher sculptor ACTIVE (%s, L6..L23, loop=%.2f coda=%.2f): "
                    "max_err_fp32=%.2e max_harm_fp32=%.2e max_err_bf16=%.4e max_harm_bf16=%.4e",
                    TEACHER_SCULPTOR_T3_PRESET,
                    TEACHER_SCULPTOR_T3_LOOP_ALPHA,
                    TEACHER_SCULPTOR_T3_CODA_ALPHA,
                    teacher_sculptor_report["max_err_fp32"],
                    teacher_sculptor_report["max_harm_fp32"],
                    teacher_sculptor_report["max_err_bf16"],
                    teacher_sculptor_report["max_harm_bf16"],
                )

        if verified_ckpt_fd is not None:
            os.lseek(verified_ckpt_fd, 0, os.SEEK_SET)

        def _build_student() -> StandaloneInklingStage:
            return StandaloneInklingStage(
                args.shipped_dir,
                stage_id=topo.stage_id,
                num_stages=topo.pp_size,
                is_teacher=False,
                device=topo.device,
                fit_dir=load_fit_dir,
                table_dir=load_table_dir,
                dense_file=load_dense_file,
                fit_tag=args.fit_tag,
                train_codes=effective_train_codes,
                train_scales=(args.train_scales and args.mode == "train"),
                train_tables=(args.train_tables and args.mode == "train"),
                train_controllers=(args.train_controllers and args.mode == "train"),
                train_sconv=(args.train_sconv and args.mode == "train"),
                train_queries=(args.train_queries and args.mode == "train"),
                offload_u_lat=(args.offload_u_lat and effective_train_codes),
                offload_precision=args.offload_precision,
                offload_gpu_grad_accum=args.offload_gpu_grad_accum,
                offload_host_owner=topo.is_dp_rank0,
                cache_indices=args.cache_indices,
                activation_checkpointing=(args.activation_checkpointing and args.mode == "train"),
                ac_mode=(args.ac_mode if (args.activation_checkpointing and args.mode == "train") else "none"),
                save_ac_on_cpu=args.save_ac_on_cpu,
                use_fp8=student_use_fp8,
                fp8_weight_cache=args.fp8_weight_cache,
                bf16_weight_cache=args.bf16_weight_cache,
                kv_quant_cfg=kv_quant_cfg,
                verified_config=verified_config,
                verified_ckpt_path=verified_ckpt_path,
            )

        student = _run_coordinated(topo, "load_student", _build_student)
    finally:
        if verified_ckpt_fd is not None:
            os.close(verified_ckpt_fd)
    max_train_seq = max(int(args.seq_len), int(args.replay_seq_len) if args.replay_windows else 0)
    can_defer_trellis = bool(
        args.mode == "train"
        and not args.save_ac_on_cpu
        and max_train_seq <= LONG_SEQ_THRESHOLD
        and (effective_train_codes or args.train_scales or args.train_tables)
    )
    if args.defer_trellis_bwd is None:
        use_defer_trellis_bwd = bool(can_defer_trellis and effective_train_codes and args.offload_gpu_grad_accum)
    else:
        use_defer_trellis_bwd = bool(args.defer_trellis_bwd and can_defer_trellis)
    if use_defer_trellis_bwd:
        student.enable_deferred_trellis_bwd(True)
    elif args.mode == "train" and args.defer_table_grad and args.offload_gpu_grad_accum and args.train_tables:
        student.enable_deferred_table_grads(True)

    if topo.is_writer:
        vram_gb = torch.cuda.memory_allocated(topo.device) / 1024**3 if topo.device.type == "cuda" else 0.0
        logger.info(
            "Loaded teacher + student stage %d in %.1fs (VRAM=%.2f GiB, ac=%s, bf16_cache=%s, defer_trellis=%s, pp_sched=%s, fp8_moe=%s, fp8_cache=%s)",
            topo.stage_id,
            time.perf_counter() - t_load,
            vram_gb,
            student.ac_mode,
            student.bf16_weight_cache,
            use_defer_trellis_bwd,
            args.pp_schedule,
            student.use_fp8,
            student.fp8_weight_cache,
        )

    def _enforce_kl_gate(ev: dict[str, Any], ctx_label: str) -> None:
        kl = float(ev["kl"])
        if not math.isfinite(kl):
            raise RuntimeError(f"KL GATE FAILED ({ctx_label}): non-finite KL={kl}")
        if args.step0_expected_kl is not None and ctx_label in ("step-0", "evaluate"):
            delta = abs(kl - float(args.step0_expected_kl))
            if delta > float(args.step0_max_kl_delta):
                raise RuntimeError(
                    f"KL PARITY GATE FAILED ({ctx_label}): measured={kl:.6f} vs expected={args.step0_expected_kl:.6f} "
                    f"(|delta|={delta:.6f} > {args.step0_max_kl_delta:.6f})"
                )
            if topo.is_writer:
                logger.info("KL PARITY GATE PASSED (%s): %.6f vs %.6f (|delta|=%.6f)", ctx_label, kl, args.step0_expected_kl, delta)
        if args.max_eval_kl is not None and kl > float(args.max_eval_kl):
            raise RuntimeError(f"MAX KL GATE FAILED ({ctx_label}): measured={kl:.6f} > max={args.max_eval_kl:.6f}")

    kv_quant_meta = {
        "mode": str(args.kv_quant_mode),
        "sign_seed": int(args.kv_quant_sign_seed),
        "tag": (kv_quant_cfg.tag() if kv_quant_cfg is not None else "none"),
    }

    # ---- Mode: evaluate ----------------------------------------------------------------
    if args.mode == "evaluate":
        if not args.eval_windows:
            raise ValueError("--eval-windows is required for --mode evaluate")
        ev_main = evaluate_packed_source(
            topo,
            student,
            teacher,
            args.eval_windows,
            seq_len=args.eval_seq_len,
            label="loaded cut",
            tag="held-v1",
            kind_names=kind_names,
            max_windows=args.eval_window_count,
            distill_chunk=args.distill_chunk,
            q_chunk=args.q_chunk,
        )
        _enforce_kl_gate(ev_main, "evaluate")
        out_res: dict[str, Any] = {"held-v1": ev_main}
        if kv_quant_cfg is not None:
            out_res["held-v1-tqkv"] = evaluate_packed_source(
                topo,
                student,
                teacher,
                args.eval_windows,
                seq_len=args.eval_seq_len,
                label=f"loaded cut ({kv_quant_cfg.tag()})",
                tag="held-v1-tqkv",
                kind_names=kind_names,
                max_windows=args.eval_window_count,
                distill_chunk=args.distill_chunk,
                q_chunk=args.q_chunk,
                use_kv_quant=True,
            )
        if args.highctx_eval_windows:
            out_res["highctx"] = evaluate_packed_source(
                topo,
                student,
                teacher,
                args.highctx_eval_windows,
                seq_len=args.highctx_eval_seq_len,
                label="loaded cut",
                tag="highctx",
                kind_names=kind_names,
                max_windows=args.eval_window_count,
                distill_chunk=args.distill_chunk,
                q_chunk=args.q_chunk,
            )
        if topo.is_writer:
            out_res["teacher_sculptor"] = teacher_sculptor_report
            out_res["fit_dir_sha256sums"] = fit_dir_sha256sums
            out_res["kv_quant"] = kv_quant_meta
            (args.output_dir / "eval_metrics.json").write_text(json.dumps(out_res, indent=2) + "\n")
        if dist.is_initialized():
            dist.destroy_process_group()
        return 0

    # ---- Step-0 Export Byte-Identity + Eval Parity Gate --------------------------------
    step0_metrics: dict[str, Any] = {}
    if resume_dir is None and (args.verify_step0 or args.mode == "verify-step0"):
        s0_dir = args.output_dir / "export" / "step-0"
        student.export_box12(
            s0_dir,
            dense_output_name=args.dense_output_name,
            pp_group=topo.pp_group,
            is_dp_rank0=topo.is_dp_rank0,
        )
        if dist.is_initialized():
            dist.barrier()

        def _check_s0_bytes() -> int:
            if topo.is_writer or not dist.is_initialized():
                return _verify_step0_byte_identity(args.fit_dir, s0_dir, args.fit_tag)
            return 0

        n_ok = _run_coordinated(topo, "verify_step0_byte_identity", _check_s0_bytes)
        if topo.is_writer:
            logger.info("STEP-0 BYTE-IDENTITY PASSED: %d/%d expert files SHA256-identical!", n_ok, n_ok)

    if resume_dir is None and args.eval_windows:
        step0_metrics["held-v1"] = evaluate_packed_source(
            topo,
            student,
            teacher,
            args.eval_windows,
            seq_len=args.eval_seq_len,
            label="step-0",
            tag="held-v1",
            kind_names=kind_names,
            max_windows=args.eval_window_count,
            distill_chunk=args.distill_chunk,
            q_chunk=args.q_chunk,
        )
        _enforce_kl_gate(step0_metrics["held-v1"], "step-0")
        if kv_quant_cfg is not None:
            step0_metrics["held-v1-tqkv"] = evaluate_packed_source(
                topo,
                student,
                teacher,
                args.eval_windows,
                seq_len=args.eval_seq_len,
                label=f"step-0 ({kv_quant_cfg.tag()})",
                tag="held-v1-tqkv",
                kind_names=kind_names,
                max_windows=args.eval_window_count,
                distill_chunk=args.distill_chunk,
                q_chunk=args.q_chunk,
                use_kv_quant=True,
            )
        if args.highctx_eval_windows:
            step0_metrics["highctx"] = evaluate_packed_source(
                topo,
                student,
                teacher,
                args.highctx_eval_windows,
                seq_len=args.highctx_eval_seq_len,
                label="step-0",
                tag="highctx",
                kind_names=kind_names,
                max_windows=args.eval_window_count,
                distill_chunk=args.distill_chunk,
                q_chunk=args.q_chunk,
            )
        if topo.is_writer:
            step0_metrics["teacher_sculptor"] = teacher_sculptor_report
            step0_metrics["fit_dir_sha256sums"] = fit_dir_sha256sums
            step0_metrics["kv_quant"] = kv_quant_meta
            (args.output_dir / "step0_metrics.json").write_text(json.dumps(step0_metrics, indent=2) + "\n")

    if args.mode == "verify-step0":
        if topo.is_writer:
            step0_metrics["teacher_sculptor"] = teacher_sculptor_report
            step0_metrics["fit_dir_sha256sums"] = fit_dir_sha256sums
            step0_metrics["kv_quant"] = kv_quant_meta
            (args.output_dir / "step0_metrics.json").write_text(json.dumps(step0_metrics, indent=2) + "\n")
        if dist.is_initialized():
            dist.destroy_process_group()
        return 0

    # ---- Build Optimizers, L2 Anchors, EMA & Resumable Datasets ------------------------
    if not args.windows:
        raise ValueError("--windows is required for --mode train")
    train_ds = PackedWindows(args.windows, args.seq_len, preserve_positions=args.preserve_positions)
    train_stream = DeterministicDPStream(train_ds, seed=args.seed, dp_rank=topo.dp_rank, dp_size=topo.dp_size, shuffle=True)
    replay_stream: DeterministicDPStream | None = None
    if args.replay_windows:
        replay_ds = PackedWindows(args.replay_windows, args.replay_seq_len)
        replay_stream = DeterministicDPStream(
            replay_ds, seed=args.seed + 7919, dp_rank=topo.dp_rank, dp_size=topo.dp_size, shuffle=True
        )

    param_groups = student.build_param_groups(
        lr_2b=args.lr_2b,
        lr_scale=args.lr_scale,
        lr_table=args.lr_table,
        lr_controllers=args.lr_controllers,
        lr_sconv=args.lr_sconv,
        lr_queries=args.lr_queries,
    )
    base_lrs = [float(pg["lr"]) for pg in param_groups]
    use_fused = topo.device.type == "cuda" and all(p.is_cuda for pg in param_groups for p in pg["params"])
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)

    offload_entries = student.offload_entries(args.lr_2b)
    offload_opt: AsyncHostTrellisOptimizer | None = (
        AsyncHostTrellisOptimizer(
            offload_entries,
            student.table_bank,  # type: ignore[arg-type]
            dp_gpu_group=topo.dp_gpu_group,
            dp_cpu_group=topo.dp_cpu_group,
            is_dp_rank0=topo.is_dp_rank0,
            async_cpu_step=args.async_cpu_step,
        )
        if offload_entries
        else None
    )

    l2_anchors = student.build_l2_anchors(
        {"controllers": args.l2_anchor, "sconv": args.l2_anchor, "queries": args.l2_anchor}
    )

    start_step = 0
    tokens_nonpad = 0
    tokens_supervised = 0
    max_doc_len = 0
    codes_frozen = not effective_train_codes
    last_resnap_step = 0
    ema: StageEMA | None = StageEMA(student, decay=args.ema_decay) if (codes_frozen and args.phase3_freeze_step >= 0) else None

    if resume_dir is not None:
        st_path = resume_dir / f"trainer_stage{topo.stage_id}.pt"
        if not st_path.exists():
            raise FileNotFoundError(f"missing resume state {st_path}")
        saved = torch.load(st_path, map_location="cpu", weights_only=False)
        saved_stage_ts = saved.get("teacher_sculptor", {"enabled": False})
        if saved_stage_ts != teacher_sculptor_contract:
            raise RuntimeError(
                f"Stage {topo.stage_id} resume state teacher_sculptor mismatch: "
                f"saved={saved_stage_ts!r} vs current={teacher_sculptor_contract!r}"
            )
        saved_stage_fit_sums = saved.get("fit_dir_sha256sums")
        if (saved_stage_fit_sums is not None or fit_dir_sha256sums is not None) and saved_stage_fit_sums != fit_dir_sha256sums:
            raise RuntimeError(
                f"Stage {topo.stage_id} resume state predecessor fit_dir mismatch: "
                f"saved={saved_stage_fit_sums!r} vs current={fit_dir_sha256sums!r}"
            )
        start_step = int(saved["step"])
        train_stream.cursor = int(saved["sample_cursor"])
        if replay_stream is not None:
            replay_stream.cursor = int(saved["replay_cursor"])
        tokens_nonpad = int(saved["tokens_nonpad"])
        tokens_supervised = int(saved["tokens_supervised"])
        max_doc_len = int(saved["max_doc_len"])
        codes_frozen = bool(saved["codes_frozen"])
        last_resnap_step = int(saved.get("last_resnap_step", start_step))
        if saved.get("step0_metrics"):
            step0_metrics = dict(saved["step0_metrics"])
        elif (args.output_dir / "step0_metrics.json").exists():
            step0_metrics = json.loads((args.output_dir / "step0_metrics.json").read_text())
        if saved.get("has_live_u_lat", False):
            u_path = resume_dir / f"u_lat_stage{topo.stage_id}.pt"
            if not u_path.exists():
                raise FileNotFoundError(f"missing live u_lat resume file {u_path}")
            u_saved = torch.load(u_path, map_location="cpu", weights_only=False)
            with torch.no_grad():
                pdict = dict(student.named_parameters())
                for uname, ut in u_saved.items():
                    pdict[uname].copy_(ut.to(device=pdict[uname].device, dtype=pdict[uname].dtype))
        optimizer.load_state_dict(saved["optimizer"])
        if saved.get("ema") is not None:
            if ema is None:
                ema = StageEMA(student, decay=args.ema_decay)
            ema.load_state_dict(saved["ema"])
        if topo.is_dp_rank0 and offload_opt is not None and offload_opt.active:
            off_path = resume_dir / f"offload_stage{topo.stage_id}.pt"
            if not off_path.exists():
                if not args.allow_missing_offload_resume:
                    raise FileNotFoundError(
                        f"Exact resume requires host offload state {off_path}, which is missing "
                        "(pass --save-offload-state when saving checkpoints, or --allow-missing-offload-resume for Drive cold-eviction recovery)"
                    )
                if topo.is_writer:
                    logger.warning(
                        "WARM-RESUME (--allow-missing-offload-resume): %s missing; resetting host Trellis AdamW moments from exported codes at step %d!",
                        off_path.name,
                        start_step,
                    )
            else:
                offload_opt.load_state_dict(torch.load(off_path, map_location="cpu", weights_only=False))
        rng_path = resume_dir / f"rng_rank{topo.rank}.pt"
        if rng_path.exists():
            rng_sd = torch.load(rng_path, map_location="cpu", weights_only=False)
            if rng_sd.get("rng_cpu") is not None:
                torch.set_rng_state(rng_sd["rng_cpu"])
            if topo.device.type == "cuda" and rng_sd.get("rng_cuda") is not None:
                torch.cuda.set_rng_state(rng_sd["rng_cuda"], topo.device)
        if topo.is_writer:
            logger.info(
                "RESUMED from %s: step=%d/%d last_resnap=%d sample_cursor=%d tokens_nonpad=%d codes_frozen=%s",
                resume_dir,
                start_step,
                args.max_steps,
                last_resnap_step,
                train_stream.cursor,
                tokens_nonpad,
                codes_frozen,
            )

    # Identify stage-local vs table_bank params once for exact global norm clipping (no double-counting table_bank!).
    table_param_ids = {id(p) for p in student.table_bank.parameters()} if student.table_bank is not None else set()
    trainable_gpu_params = [p for pg in optimizer.param_groups for p in pg["params"]]
    local_non_table_params = [p for p in trainable_gpu_params if id(p) not in table_param_ids]
    table_params = [p for p in trainable_gpu_params if id(p) in table_param_ids]

    bg_threads: list[threading.Thread] = []
    student.train()
    train_t0 = time.perf_counter()

    for step in range(start_step, args.max_steps):
        # Optional in-run Phase 3 code freeze + EMA activation (frees host+GPU offload buffers AND rebuilds optimizer!).
        if not codes_frozen and args.phase3_freeze_step >= 0 and step >= args.phase3_freeze_step:
            if offload_opt is not None:
                offload_opt.wait_step()
            if args.resnap_every > 0 and step > last_resnap_step:
                if topo.is_dp_rank0:
                    student.resnap_trellis(optimizer, proximal_pull=args.proximal_pull, use_fisher=args.resnap_use_fisher)
                student.sync_dp_codes(topo.dp_gpu_group)
                student.clear_step_weight_cache()
                last_resnap_step = step
            if offload_opt is not None:
                offload_opt.freeze_all(drop_state=True)
                offload_opt = None
            student.freeze_codes(drop_state=True)
            # Rebuild AdamW over surviving continuous params preserving existing moments (ensures post-freeze resume!).
            old_state = dict(optimizer.state)
            new_groups = student.build_param_groups(
                lr_2b=args.lr_2b,
                lr_scale=args.lr_scale,
                lr_table=args.lr_table,
                lr_controllers=args.lr_controllers,
                lr_sconv=args.lr_sconv,
                lr_queries=args.lr_queries,
            )
            base_lrs = [float(pg["lr"]) for pg in new_groups]
            use_fused = topo.device.type == "cuda" and all(p.is_cuda for pg in new_groups for p in pg["params"])
            optimizer = torch.optim.AdamW(new_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
            for pg in optimizer.param_groups:
                for p in pg["params"]:
                    if p in old_state:
                        optimizer.state[p] = old_state[p]
            del old_state
            trainable_gpu_params = [p for pg in optimizer.param_groups for p in pg["params"]]
            local_non_table_params = [p for p in trainable_gpu_params if id(p) not in table_param_ids]
            table_params = [p for p in trainable_gpu_params if id(p) in table_param_ids]
            gc.collect()
            if topo.device.type == "cuda":
                torch.cuda.empty_cache()
            codes_frozen = True
            ema = StageEMA(student, decay=args.ema_decay)
            if topo.is_writer:
                logger.info("heal step %d: froze discrete codes, released offload buffers & activated EMA (decay=%.4f)", step, args.ema_decay)

        step_t0 = time.perf_counter()
        is_replay = replay_stream is not None and args.replay_every > 0 and ((step + 1) % args.replay_every == 0)
        cur_stream = replay_stream if is_replay else train_stream
        cur_ga = int(args.replay_grad_accum if is_replay else args.grad_accum)
        cur_wave = 1 if (args.save_ac_on_cpu and not is_replay) else max(1, min(int(args.wave_size), cur_ga))

        # Prefetch all `cur_ga` microbatches' lightweight tensors & compute EXACT global token weight denominator!
        raw_items = [cur_stream.next_item() for _ in range(cur_ga)]
        metas: list[PackedBatchMeta] = []
        ids_list: list[torch.Tensor] = []
        lbl_list: list[torch.Tensor] = []
        tok_ws: list[torch.Tensor] = []
        text_ws: list[torch.Tensor] = []
        step_local_wsum = 0.0
        step_local_nonpad = 0
        step_local_sup = 0
        step_local_maxdoc = 0

        for mb_idx, it in enumerate(raw_items):
            ids_1d = it["input_ids"].reshape(-1)
            pos_1d = it["position_ids"].reshape(-1)
            pad_1d = it["padding_mask"].reshape(-1)
            mb_use_tq = (kv_quant_cfg is not None) and _use_kv_quant_for_mb(
                step, cur_ga, mb_idx, float(args.kv_quant_prob)
            )
            metas.append(
                PackedBatchMeta.from_batch(pos_1d, pad_1d, student.config, topo.device, use_kv_quant=mb_use_tq)
            )
            ids_list.append(ids_1d)
            lbl_list.append(it["labels"].reshape(-1).to(device=topo.device, dtype=torch.int64))
            tw, txw, np_tok, sup_tok, mdoc = compute_batch_loss_weights(it, role_table, text_table, device=topo.device)
            tok_ws.append(tw)
            text_ws.append(txw)
            step_local_wsum += float(tw.double().sum().item())
            step_local_nonpad += np_tok
            step_local_sup += sup_tok
            if mdoc > step_local_maxdoc:
                step_local_maxdoc = mdoc

        global_w_sum = _all_reduce_scalar(step_local_wsum, topo.dp_gpu_group, topo.device)
        step_global_nonpad = int(round(_all_reduce_scalar(float(step_local_nonpad), topo.dp_gpu_group, topo.device)))
        step_global_sup = int(round(_all_reduce_scalar(float(step_local_sup), topo.dp_gpu_group, topo.device)))
        step_global_maxdoc = step_local_maxdoc
        if topo.dp_gpu_group is not None and dist.is_initialized() and dist.get_world_size(topo.dp_gpu_group) > 1:
            md_t = torch.tensor(int(step_local_maxdoc), dtype=torch.int64, device=topo.device)
            dist.all_reduce(md_t, op=dist.ReduceOp.MAX, group=topo.dp_gpu_group)
            step_global_maxdoc = int(md_t.item())
        if step_global_maxdoc > max_doc_len:
            max_doc_len = step_global_maxdoc

        optimizer.zero_grad(set_to_none=True)
        # If streaming grads directly into CPU `host_grad_accum` (40 GB mode), ensure previous CPU step finished!
        if offload_opt is not None and offload_opt.needs_pre_backward_wait:
            offload_opt.wait_step()

        step_loss_kd = 0.0
        step_kl_term = 0.0
        step_ce_term = 0.0
        step_hid_s0 = 0.0
        step_hid_s1 = 0.0
        offload_teacher_cpu = bool(args.save_ac_on_cpu and not is_replay)

        use_ts_1f1b = bool(
            topo.pp_size == 2
            and not offload_teacher_cpu
            and cur_ga >= 2
            and (args.pp_schedule == "ts-1f1b" or (args.pp_schedule == "auto" and not args.save_ac_on_cpu))
        )
        if use_ts_1f1b:
            need_t_flags = [
                not (args.hidden_align_weight == 0.0 and bool(((tok_ws[k] <= 0.0) | (text_ws[k] >= 1.0)).all().item()))
                for k in range(cur_ga)
            ]
            met = run_pp2_ts_1f1b(
                topo,
                student,
                teacher,
                metas,
                ids_list,
                lbl_list,
                tok_ws,
                text_ws,
                need_teacher_flags=need_t_flags,
                global_w_sum=global_w_sum,
                tap_ids=tap_ids,
                q_chunk=args.q_chunk,
                distill_chunk=args.distill_chunk,
                reverse_kl_weight=args.reverse_kl_weight,
                hidden_align_weight=args.hidden_align_weight,
            )
            step_loss_kd += met["loss_kd"]
            step_kl_term += met["kl_term"]
            step_ce_term += met["ce_term"]
            step_hid_s0 += met["hid_s0"]
            step_hid_s1 += met["hid_s1"]
            student.reset_ac_cpu_cache()
        else:
            for w0 in range(0, cur_ga, cur_wave):
                w1 = min(cur_ga, w0 + cur_wave)
                w_metas = metas[w0:w1]
                w_ids = ids_list[w0:w1]
                w_lbl = lbl_list[w0:w1]
                w_tw = tok_ws[w0:w1]
                w_txw = text_ws[w0:w1]
                m_len = w1 - w0

                if topo.pp_size == 1:
                    for k in range(m_len):
                        pure_ce_mb = bool(
                            args.hidden_align_weight == 0.0 and ((w_tw[k] <= 0.0) | (w_txw[k] >= 1.0)).all().item()
                        )
                        if pure_ce_mb:
                            t_fh = torch.empty((w_metas[k].seq_len, student.config.hidden_size), dtype=torch.bfloat16, device="cpu")
                            t_taps: dict[int, torch.Tensor] = {}
                        else:
                            with torch.no_grad():
                                t_fh, t_taps = teacher.forward_full_pp1(w_ids[k], w_metas[k], tap_ids=tap_ids, q_chunk=args.q_chunk)
                                if offload_teacher_cpu:
                                    t_fh = t_fh.to("cpu", non_blocking=False)
                                    t_taps = {v: tv.to("cpu", non_blocking=False) for v, tv in t_taps.items()}
                        s_fh, s_taps = student.forward_full_pp1(w_ids[k], w_metas[k], tap_ids=tap_ids, q_chunk=args.q_chunk)
                        target = {
                            "kind": "live",
                            "hidden": t_fh,
                            "head": teacher.unembed_weight,
                            "student_head_fp8": student.unembed_fp8,
                            "teacher_head_fp8": teacher.unembed_fp8,
                            "labels": w_lbl[k],
                            "text_weight": w_txw[k],
                            "all_pure_ce": pure_ce_mb,
                            "weights_nonneg": True,
                        }
                        lkd = distillation_loss(
                            s_fh,
                            student.unembed_weight,
                            w_tw[k],
                            target,
                            student.config.final_logit_cap,
                            global_w_sum,
                            chunk=args.distill_chunk,
                            reverse_kl_weight=args.reverse_kl_weight,
                        )
                        lhid = (
                            compute_hidden_align_loss_chunked(
                                s_taps, t_taps, _hid_align_weights(w_tw[k], w_txw[k]), global_w_sum, num_total_taps=len(tap_ids)
                            )
                            if (args.hidden_align_weight > 0.0 and tap_ids)
                            else torch.zeros((), dtype=torch.float32, device=topo.device)
                        )
                        tot = lkd + float(args.hidden_align_weight) * lhid
                        if tot.requires_grad:
                            tot.backward()
                        step_loss_kd += float(lkd.detach().item())
                        step_kl_term += float(target["_last_kl_loss"].item())
                        step_ce_term += float(target["_last_ce_loss"].item())
                        step_hid_s1 += float(lhid.detach().item())
                        student.reset_ac_cpu_cache()
                        del t_fh, t_taps, s_fh, s_taps
                else:
                    # Skip teacher 48-visit forward for pure-CE microbatches when hidden_align_weight == 0 (Phase 3!).
                    need_t_idx = [
                        k
                        for k in range(m_len)
                        if not (args.hidden_align_weight == 0.0 and bool(((w_tw[k] <= 0.0) | (w_txw[k] >= 1.0)).all().item()))
                    ]
                    t_taps_list: list[dict[int, torch.Tensor]] = [{} for _ in range(m_len)]
                    t_fhs: list[torch.Tensor] | None = (
                        [
                            torch.empty((w_metas[k].seq_len, student.config.hidden_size), dtype=torch.bfloat16, device="cpu")
                            for k in range(m_len)
                        ]
                        if topo.is_last_stage
                        else None
                    )
                    if need_t_idx:
                        with torch.no_grad():
                            t_states = run_pp2_wave_forward(
                                topo,
                                teacher,
                                [w_metas[k] for k in need_t_idx],
                                [w_ids[k] for k in need_t_idx],
                                need_grad=False,
                                tap_ids=tap_ids,
                                q_chunk=args.q_chunk,
                            )
                        for k_orig, tst in zip(need_t_idx, t_states):
                            if offload_teacher_cpu:
                                t_taps_list[k_orig] = {v: tv.detach().to("cpu") for v, tv in tst.taps.items()}
                                if t_fhs is not None:
                                    assert tst.final_h is not None  # type: ignore[union-attr]
                                    t_fhs[k_orig] = tst.final_h.detach().to("cpu")  # type: ignore[union-attr]
                            else:
                                t_taps_list[k_orig] = dict(tst.taps)
                                if t_fhs is not None:
                                    assert tst.final_h is not None  # type: ignore[union-attr]
                                    t_fhs[k_orig] = tst.final_h.detach()  # type: ignore[union-attr]
                        del tst, t_states

                    s_states = run_pp2_wave_forward(
                        topo, student, w_metas, w_ids, need_grad=True, tap_ids=tap_ids, q_chunk=args.q_chunk
                    )
                    met = run_pp2_wave_backward(
                        topo,
                        student,
                        s_states,
                        teacher_final_hs=t_fhs,
                        teacher_taps_list=t_taps_list,
                        teacher_head=teacher.unembed_weight if topo.is_last_stage else None,
                        teacher_head_fp8=teacher.unembed_fp8 if topo.is_last_stage else None,
                        labels_list=w_lbl,
                        tok_ws=w_tw,
                        text_ws=w_txw,
                        global_w_sum=global_w_sum,
                        reverse_kl_weight=args.reverse_kl_weight,
                        hidden_align_weight=args.hidden_align_weight,
                        num_total_taps=len(tap_ids),
                        distill_chunk=args.distill_chunk,
                    )
                    step_loss_kd += met["loss_kd"]
                    step_kl_term += met["kl_term"]
                    step_ce_term += met["ce_term"]
                    step_hid_s0 += met["hid_s0"]
                    step_hid_s1 += met["hid_s1"]
                    student.reset_ac_cpu_cache()
                    del s_states, t_taps_list, t_fhs

        # Flush once-per-step deferred Trellis `dW` -> exact `grad_table`, `grad_scale`, `grad_u_lat` + pipelined D2H!
        student.flush_deferred_trellis_grads(offload_opt=offload_opt, inv_scale=1.0)
        # Flush legacy deferred per-step `grad_table` (only active when `defer_table_grad=True` without `defer_trellis_bwd`).
        student.flush_deferred_table_grads()

        # ---- Exact Gradient Reduction (DP + Cross-Stage Tables), L2 Anchors & Global Clipping ----
        if dist.is_initialized() and topo.world_size > 1:
            # 1. `TrellisTableBank` (61.4 KB) is shared across ALL stages and ALL DP pairs.
            for p in table_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            # 2. Stage-local continuous params + scales reduce across DP replicas of the same stage
            # (always supply zeros if locally unused so all-padding replicas can never desync collectives!).
            if topo.dp_size > 1 and topo.dp_gpu_group is not None:
                for p in local_non_table_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=topo.dp_gpu_group)

        # Gradient-level L2 anchor `lambda * (p - p_0)` back to untouched shipped Inkling-2-Mini.
        with torch.no_grad():
            for p, p0, lam in l2_anchors:
                if p.grad is not None:
                    p.grad.add_(p.detach() - p0, alpha=lam)

        # Flush GPU `grad_accum` -> Host RAM (1-way DMA) + CPU Gloo DP sum + exact squared norm.
        stage_offload_sq = (
            offload_opt.flush_gpu_grads_and_compute_sq_norm(inv_scale=1.0)
            if (offload_opt is not None and offload_opt.active)
            else 0.0
        )
        stage_gpu_sq = 0.0
        for p in local_non_table_params:
            if p.grad is not None:
                stage_gpu_sq += float(p.grad.detach().double().square().sum().item())
        if topo.is_first_stage:
            # Count shared `TrellisTableBank` ONCE across PP stages!
            for p in table_params:
                if p.grad is not None:
                    stage_gpu_sq += float(p.grad.detach().double().square().sum().item())

        global_sq = _all_reduce_scalar(stage_gpu_sq + stage_offload_sq, topo.pp_group, topo.device)
        total_norm = math.sqrt(max(global_sq, 0.0))
        if not math.isfinite(total_norm):
            raise FloatingPointError(f"Non-finite global grad norm at step {step + 1}: {total_norm}")
        clip_coef = min(1.0, float(args.max_grad_norm) / (total_norm + 1e-6)) if args.max_grad_norm > 0 else 1.0

        lr_scale = cosine_lr_scale(step, args.max_steps, args.warmup_steps, args.min_lr_ratio)
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = blr * lr_scale
        if clip_coef < 1.0:
            with torch.no_grad():
                for p in trainable_gpu_params:
                    if p.grad is not None:
                        p.grad.mul_(clip_coef)

        optimizer.step()
        student.clear_step_weight_cache()
        if offload_opt is not None and offload_opt.active:
            offload_opt.launch_step_async(lr_scale=lr_scale, grad_scale=clip_coef)
        if ema is not None:
            ema.update()

        completed_step = step + 1
        tokens_nonpad += step_global_nonpad
        tokens_supervised += step_global_sup

        # Periodic Fisher-weighted Viterbi re-snap.
        resnap_info = ""
        if not codes_frozen and args.resnap_every > 0 and (completed_step % args.resnap_every == 0):
            if offload_opt is not None:
                offload_opt.wait_step()
            if topo.is_dp_rank0:
                rep = student.resnap_trellis(optimizer, proximal_pull=args.proximal_pull, use_fisher=args.resnap_use_fisher)
            else:
                rep = {"changed_codes": 0, "checked_codes": 0}
            student.sync_dp_codes(topo.dp_gpu_group)
            student.clear_step_weight_cache()
            last_resnap_step = completed_step
            ch_tot = int(round(_all_reduce_scalar(float(rep["changed_codes"]), topo.pp_group, topo.device)))
            ck_tot = int(round(_all_reduce_scalar(float(rep["checked_codes"]), topo.pp_group, topo.device)))
            fpct = 100.0 * ch_tot / max(1, ck_tot)
            resnap_info = f" resnap={ch_tot}/{ck_tot}({fpct:.4f}%)"

        # Reduce scalar metrics across DP & PP for crisp rank-0 logging.
        g_kd = _all_reduce_scalar(step_loss_kd, topo.dp_gpu_group, topo.device)
        g_kl = _all_reduce_scalar(step_kl_term, topo.dp_gpu_group, topo.device)
        g_ce = _all_reduce_scalar(step_ce_term, topo.dp_gpu_group, topo.device)
        g_hid = _all_reduce_scalar(step_hid_s0 + step_hid_s1, topo.dp_gpu_group, topo.device)
        g_kd = _all_reduce_scalar(g_kd, topo.pp_group, topo.device)
        g_kl = _all_reduce_scalar(g_kl, topo.pp_group, topo.device)
        g_ce = _all_reduce_scalar(g_ce, topo.pp_group, topo.device)
        g_hid = _all_reduce_scalar(g_hid, topo.pp_group, topo.device)

        step_dt = time.perf_counter() - step_t0
        tok_s = step_global_nonpad / max(step_dt, 1e-6)
        vram_peak = torch.cuda.max_memory_allocated(topo.device) / 1024**3 if topo.device.type == "cuda" else 0.0
        worst_vram = vram_peak
        if dist.is_initialized() and topo.world_size > 1:
            vt = torch.tensor(vram_peak, dtype=torch.float64, device=topo.device)
            dist.all_reduce(vt, op=dist.ReduceOp.MAX)
            worst_vram = float(vt.item())

        if topo.is_writer and (completed_step == 1 or completed_step % max(1, args.log_every) == 0 or completed_step == args.max_steps):
            d2h_s = offload_opt.last_d2h_seconds if offload_opt is not None else 0.0
            cpu_s = offload_opt.last_cpu_step_seconds if offload_opt is not None else 0.0
            logger.info(
                "step %d/%d%s | loss=%.5f (kl=%.5f ce=%.5f hid=%.5f) | gnorm=%.3f clip=%.3f lr_x=%.4f | "
                "tok=%d (cum=%.2fM) %.0f tok/s | %.2fs (d2h=%.2fs cpu=%.2fs) | peak=%.2fGiB%s",
                completed_step,
                args.max_steps,
                " [REPLAY]" if is_replay else "",
                g_kd + float(args.hidden_align_weight) * g_hid,
                g_kl,
                g_ce,
                g_hid,
                total_norm,
                clip_coef,
                lr_scale,
                step_global_nonpad,
                tokens_nonpad / 1e6,
                tok_s,
                step_dt,
                d2h_s,
                cpu_s,
                worst_vram,
                resnap_info,
            )

        if args.eval_every > 0 and args.eval_windows and (completed_step % args.eval_every == 0) and completed_step < args.max_steps:
            evaluate_packed_source(
                topo,
                student,
                teacher,
                args.eval_windows,
                seq_len=args.eval_seq_len,
                label=f"step-{completed_step}",
                tag="held-v1",
                kind_names=kind_names,
                max_windows=args.eval_window_count,
                distill_chunk=args.distill_chunk,
                q_chunk=args.q_chunk,
                ema=ema,
                use_ema=(ema is not None and ema.steps > 0),
                use_kv_quant=False,
            )
            if kv_quant_cfg is not None:
                evaluate_packed_source(
                    topo,
                    student,
                    teacher,
                    args.eval_windows,
                    seq_len=args.eval_seq_len,
                    label=f"step-{completed_step} ({kv_quant_cfg.tag()})",
                    tag="held-v1-tqkv",
                    kind_names=kind_names,
                    max_windows=args.eval_window_count,
                    distill_chunk=args.distill_chunk,
                    q_chunk=args.q_chunk,
                    ema=ema,
                    use_ema=(ema is not None and ema.steps > 0),
                    use_kv_quant=True,
                )

        if args.save_every > 0 and (completed_step % args.save_every == 0) and completed_step < args.max_steps:
            # Join any prior background upload BEFORE pruning old intermediate exports.
            for bgt in bg_threads:
                bgt.join()
            bg_threads.clear()
            _, bgt = save_resume_checkpoint(
                topo,
                student,
                optimizer,
                offload_opt,
                ema,
                output_dir=args.output_dir,
                step=completed_step,
                last_resnap_step=last_resnap_step,
                sample_cursor=train_stream.cursor,
                replay_cursor=replay_stream.cursor if replay_stream is not None else 0,
                tokens_nonpad=tokens_nonpad,
                tokens_supervised=tokens_supervised,
                max_doc_len=max_doc_len,
                codes_frozen=codes_frozen,
                dense_output_name=args.dense_output_name,
                step0_metrics=step0_metrics,
                teacher_sculptor=teacher_sculptor_contract,
                fit_dir_sha256sums=fit_dir_sha256sums,
                save_offload_state=args.save_offload_state,
                keep_last_resume=args.keep_last_resume,
                rclone_remote=args.rclone_remote,
            )
            if bgt is not None:
                bg_threads.append(bgt)

    # ---- Final Resnap, RAW-vs-EMA Auto-Selection, & Final Atomic Box 12 Export ---------
    if offload_opt is not None:
        offload_opt.wait_step()
    if not codes_frozen and args.resnap_every > 0 and args.max_steps > last_resnap_step:
        if topo.is_dp_rank0:
            rep = student.resnap_trellis(optimizer, proximal_pull=args.proximal_pull, use_fisher=args.resnap_use_fisher)
        else:
            rep = {"changed_codes": 0, "checked_codes": 0}
        student.sync_dp_codes(topo.dp_gpu_group)
        student.clear_step_weight_cache()
        last_resnap_step = args.max_steps
        ch_tot = int(round(_all_reduce_scalar(float(rep["changed_codes"]), topo.pp_group, topo.device)))
        ck_tot = int(round(_all_reduce_scalar(float(rep["checked_codes"]), topo.pp_group, topo.device)))
        if topo.is_writer:
            logger.info("heal final resnap step %d: changed=%d/%d (%.4f%%)", args.max_steps, ch_tot, ck_tot, 100.0 * ch_tot / max(1, ck_tot))

    raw_metrics: dict[str, Any] = {}
    ema_metrics: dict[str, Any] = {}
    selected_mode = "RAW"
    use_ema_final = False

    if args.eval_windows:
        if ema is not None and ema.steps > 0:
            raw_metrics["held-v1"] = evaluate_packed_source(
                topo,
                student,
                teacher,
                args.eval_windows,
                seq_len=args.eval_seq_len,
                label="final (RAW)",
                tag="held-v1",
                kind_names=kind_names,
                max_windows=args.eval_window_count,
                distill_chunk=args.distill_chunk,
                q_chunk=args.q_chunk,
                ema=ema,
                use_ema=False,
            )
            ema_metrics["held-v1"] = evaluate_packed_source(
                topo,
                student,
                teacher,
                args.eval_windows,
                seq_len=args.eval_seq_len,
                label="final (EMA)",
                tag="held-v1",
                kind_names=kind_names,
                max_windows=args.eval_window_count,
                distill_chunk=args.distill_chunk,
                q_chunk=args.q_chunk,
                ema=ema,
                use_ema=True,
            )
            raw_kl = float(raw_metrics["held-v1"]["kl"])
            ema_kl = float(ema_metrics["held-v1"]["kl"])
            raw_ok = math.isfinite(raw_kl)
            ema_ok = math.isfinite(ema_kl)
            if not raw_ok and not ema_ok:
                raise RuntimeError(f"FINAL EVAL FAILED: both RAW ({raw_kl}) and EMA ({ema_kl}) KLs are non-finite!")
            if kv_quant_cfg is not None:
                raw_metrics["held-v1-tqkv"] = evaluate_packed_source(
                    topo,
                    student,
                    teacher,
                    args.eval_windows,
                    seq_len=args.eval_seq_len,
                    label=f"final (RAW, {kv_quant_cfg.tag()})",
                    tag="held-v1-tqkv",
                    kind_names=kind_names,
                    max_windows=args.eval_window_count,
                    distill_chunk=args.distill_chunk,
                    q_chunk=args.q_chunk,
                    ema=ema,
                    use_ema=False,
                    use_kv_quant=True,
                )
                ema_metrics["held-v1-tqkv"] = evaluate_packed_source(
                    topo,
                    student,
                    teacher,
                    args.eval_windows,
                    seq_len=args.eval_seq_len,
                    label=f"final (EMA, {kv_quant_cfg.tag()})",
                    tag="held-v1-tqkv",
                    kind_names=kind_names,
                    max_windows=args.eval_window_count,
                    distill_chunk=args.distill_chunk,
                    q_chunk=args.q_chunk,
                    ema=ema,
                    use_ema=True,
                    use_kv_quant=True,
                )
                raw_tq = float(raw_metrics["held-v1-tqkv"]["kl"])
                ema_tq = float(ema_metrics["held-v1-tqkv"]["kl"])
                raw_tq_ok = raw_ok and math.isfinite(raw_tq)
                ema_tq_ok = ema_ok and math.isfinite(ema_tq)
                # Select on TQ-KV teacher KL subject to a <=0.001 nat BF16 regression bound vs the other arm.
                if ema_tq_ok and not raw_tq_ok:
                    use_ema_final = True
                elif raw_tq_ok and not ema_tq_ok:
                    use_ema_final = False
                elif ema_tq <= raw_tq and (ema_kl - raw_kl) <= 0.001:
                    use_ema_final = True
                elif raw_tq < ema_tq and (raw_kl - ema_kl) <= 0.001:
                    use_ema_final = False
                else:
                    use_ema_final = ema_ok and (not raw_ok or ema_kl <= raw_kl)
            else:
                use_ema_final = ema_ok and (not raw_ok or ema_kl <= raw_kl)
            selected_mode = "EMA" if use_ema_final else "RAW"
            sel_ev = ema_metrics["held-v1"] if use_ema_final else raw_metrics["held-v1"]
            _enforce_kl_gate(sel_ev, "final")
            if topo.is_writer:
                tq_note = ""
                if kv_quant_cfg is not None:
                    sel_tq = ema_metrics["held-v1-tqkv"] if use_ema_final else raw_metrics["held-v1-tqkv"]
                    tq_note = (
                        f" | [held-v1-tqkv]: KL={float(sel_tq['kl']):.6f} "
                        f"(RAW={float(raw_metrics['held-v1-tqkv']['kl']):.6f} vs EMA={float(ema_metrics['held-v1-tqkv']['kl']):.6f})"
                    )
                logger.info(
                    "heal final selected [held-v1]: mode=%s KL=%.6f (RAW=%.6f vs EMA=%.6f)%s",
                    selected_mode,
                    float(sel_ev["kl"]),
                    raw_kl,
                    ema_kl,
                    tq_note,
                )
        else:
            raw_metrics["held-v1"] = evaluate_packed_source(
                topo,
                student,
                teacher,
                args.eval_windows,
                seq_len=args.eval_seq_len,
                label="final (RAW)",
                tag="held-v1",
                kind_names=kind_names,
                max_windows=args.eval_window_count,
                distill_chunk=args.distill_chunk,
                q_chunk=args.q_chunk,
            )
            _enforce_kl_gate(raw_metrics["held-v1"], "final")
            if kv_quant_cfg is not None:
                raw_metrics["held-v1-tqkv"] = evaluate_packed_source(
                    topo,
                    student,
                    teacher,
                    args.eval_windows,
                    seq_len=args.eval_seq_len,
                    label=f"final (RAW, {kv_quant_cfg.tag()})",
                    tag="held-v1-tqkv",
                    kind_names=kind_names,
                    max_windows=args.eval_window_count,
                    distill_chunk=args.distill_chunk,
                    q_chunk=args.q_chunk,
                    use_kv_quant=True,
                )
            if topo.is_writer:
                tq_s = (
                    f" | [held-v1-tqkv]: KL={float(raw_metrics['held-v1-tqkv']['kl']):.6f}"
                    if "held-v1-tqkv" in raw_metrics
                    else ""
                )
                logger.info("heal final selected [held-v1]: mode=RAW KL=%.6f%s", raw_metrics["held-v1"]["kl"], tq_s)
        if args.highctx_eval_windows:
            sel_hc = evaluate_packed_source(
                topo,
                student,
                teacher,
                args.highctx_eval_windows,
                seq_len=args.highctx_eval_seq_len,
                label=f"final ({selected_mode})",
                tag="highctx",
                kind_names=kind_names,
                max_windows=args.eval_window_count,
                distill_chunk=args.distill_chunk,
                q_chunk=args.q_chunk,
                ema=ema,
                use_ema=use_ema_final,
            )
            (ema_metrics if use_ema_final else raw_metrics)["highctx"] = sel_hc

    final_dir = args.output_dir / "export" / "final"
    exp_ctx = ema.apply_shadow() if (use_ema_final and ema is not None) else nullcontext()
    with exp_ctx:
        written = student.export_box12(
            final_dir,
            dense_output_name=args.dense_output_name,
            pp_group=topo.pp_group,
            is_dp_rank0=topo.is_dp_rank0,
        )

    for bgt in bg_threads:
        bgt.join()

    if topo.is_writer:
        selected_metrics = ema_metrics if use_ema_final else raw_metrics
        summary = {
            "completed_steps": int(args.max_steps),
            "requested_steps": int(args.max_steps),
            "world_size": int(topo.world_size),
            "dp_size": int(topo.dp_size),
            "pp_size": int(topo.pp_size),
            "tokens_nonpad": int(tokens_nonpad),
            "tokens_supervised": int(tokens_supervised),
            "max_doc_len": int(max_doc_len),
            "selected_mode": selected_mode,
            "teacher_sculptor": teacher_sculptor_report,
            "fit_dir_sha256sums": fit_dir_sha256sums,
            "kv_quant": kv_quant_meta,
            "step0_metrics": step0_metrics,
            "raw_metrics": raw_metrics,
            "ema_metrics": ema_metrics,
            "selected_metrics": selected_metrics,
            "exported_files": len(written),
            "wall_seconds": round(time.perf_counter() - train_t0, 2),
        }
        (final_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        if args.rclone_remote:
            t_fin = _launch_bg_rclone(final_dir, f"{args.rclone_remote.rstrip('/')}/final")
            t_fin.join()
        logger.info("standalone_train COMPLETE: %s (%.1fs, %d nonpad tok)", final_dir, summary["wall_seconds"], tokens_nonpad)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

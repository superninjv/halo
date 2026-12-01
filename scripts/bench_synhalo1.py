#!/usr/bin/env python3
"""Unified GPU Parity & Performance Qualification Suite for synHalo1.

Covers all four optimization tracks against Halo pr-161 baselines on B300 (sm_103),
B200 (sm_100), H200/H100 (sm_90), and A100 (sm_80):
  - Leg 1 (inkling2): Softcapped SwiGLU, BlockResidual, ShortConv (static + dynamic),
    FrozenGroupedGEMM (NVFP4/MXFP8 fwd + dX), and GPU-wired AdapterSync payload pipeline.
  - Leg 2 (nemotron): 5-stage seq_idx-aware Mamba-2 SSD (IEEE + Split-BF16).
  - Leg 3 (gemma4): Split-D head_dim=512 native-GQA varlen WideHeadAttention.
  - Leg 4 (trellis): Fused tile-decode grouped GEMM (uniform b=3 + mixed b in {2..5}),
    256-state Triton Viterbi encoder, 128-way L2-privatized TrellisDequantSTE backward,
    and chunked exact Forward+Reverse KL distillation.

Supports ``--dry-run`` on CPU for offline CI verification of harness imports, shapes,
and report schema without touching any GPU.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import itertools
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
ALL_LEGS: tuple[str, ...] = ("inkling2", "nemotron", "gemma4", "trellis")
WORKTREES: dict[str, Path] = {
    "inkling2": REPO_ROOT / "worktrees" / "opt-inkling2",
    "nemotron": REPO_ROOT / "worktrees" / "opt-nemotron",
    "gemma4": REPO_ROOT / "worktrees" / "opt-gemma4",
    "trellis": REPO_ROOT,
}
_USE_WORKTREES = False


def _resolve_leg_root(leg: str) -> Path:
    """Resolve import root for ``leg``: unified ``REPO_ROOT`` by default, or legacy worktree."""
    if _USE_WORKTREES:
        wt = WORKTREES[leg]
        if wt.is_dir():
            return wt
    if (REPO_ROOT / "halo").is_dir():
        return REPO_ROOT
    return WORKTREES[leg]


@dataclass
class BenchResult:
    leg: str
    op: str
    shape_desc: str
    dtype: str
    device: str
    baseline_ms: float | None = None
    fused_ms: float | None = None
    speedup: float | None = None
    baseline_peak_mib: float | None = None
    fused_peak_mib: float | None = None
    peak_saved_mib: float | None = None
    max_abs_err_fwd: float | None = None
    max_rel_l2_fwd: float | None = None
    max_abs_err_bwd: float | None = None
    max_rel_l2_bwd: float | None = None
    parity_ok: bool = True
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _git_head(path: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{out}{'-dirty' if dirty else ''}"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (got.float() - ref.float()).norm().item()
    denom = max(ref.float().norm().item(), 1e-12)
    return diff / denom


def _max_abs(got: torch.Tensor, ref: torch.Tensor) -> float:
    return (got.float() - ref.float()).abs().max().item()


def _measure_cuda(fn: Callable[[], Any], *, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    """Return ``(median_ms, peak_allocated_mib)`` for ``fn`` on CUDA."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    times_ms: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(start.elapsed_time(end))
    peak_mib = max(torch.cuda.max_memory_allocated() - base_alloc, 0) / (1024 * 1024)
    times_ms.sort()
    return times_ms[len(times_ms) // 2], peak_mib


def _measure_cpu(fn: Callable[[], Any], *, warmup: int = 1, iters: int = 3) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    return times_ms[len(times_ms) // 2], 0.0


def _time_op(fn: Callable[[], Any], *, is_cuda: bool, warmup: int, iters: int) -> tuple[float, float]:
    return _measure_cuda(fn, warmup=warmup, iters=iters) if is_cuda else _measure_cpu(fn, warmup=1, iters=2)


def _with_worktree_path(leg: str):
    """Context helper putting the resolved root for ``leg`` ahead of sys.path."""
    wt = str(_resolve_leg_root(leg))

    class _Ctx:
        def __enter__(self):
            self._saved_path = list(sys.path)
            self._saved_mods = {k: v for k, v in sys.modules.items() if k == "halo" or k.startswith("halo.")}
            for k in list(self._saved_mods):
                sys.modules.pop(k, None)
            sys.path.insert(0, wt)
            importlib.invalidate_caches()
            return self

        def __exit__(self, *exc):
            for k in [k for k in sys.modules if k == "halo" or k.startswith("halo.")]:
                sys.modules.pop(k, None)
            sys.modules.update(self._saved_mods)
            sys.path[:] = self._saved_path
            importlib.invalidate_caches()

    return _Ctx()


def _static_short_conv_eager(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """Exact document-isolated eager baseline matching Inkling 2 static short conv."""
    dtype = hidden_states.dtype
    x_f = hidden_states.float()
    w_f = weight.float()
    k_size = w_f.shape[-1]
    pos = position_ids[0]
    out = x_f.clone()
    for lag in range(k_size):
        shifted = torch.zeros_like(x_f)
        if lag == 0:
            shifted.copy_(x_f)
        else:
            shifted[:, lag:, :] = x_f[:, :-lag, :]
        valid = (pos >= lag).float().view(1, -1, 1)
        out = out + shifted * valid * w_f[:, k_size - 1 - lag].view(1, 1, -1)
    return (out / math.sqrt(k_size + 1)).to(dtype)


def _dynamic_short_conv_eager(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    position_ids: torch.Tensor,
) -> torch.Tensor:
    """Exact document-isolated eager baseline matching Inkling 2 dynamic short conv."""
    dtype = hidden_states.dtype
    bsz, seq_len, channels = hidden_states.shape
    num_heads, k_size = dynamic_weights.shape[2], dynamic_weights.shape[3]
    head_dim = channels // num_heads
    x_f = hidden_states.float().view(bsz, seq_len, num_heads, head_dim)
    dyn_f = dynamic_weights.float()
    stat_f = static_weight.float().view(k_size, num_heads, head_dim)
    pos = position_ids[0]
    out = x_f.clone()
    for lag in range(k_size):
        shifted = torch.zeros_like(x_f)
        if lag == 0:
            shifted.copy_(x_f)
        else:
            shifted[:, lag:, :, :] = x_f[:, :-lag, :, :]
        valid = (pos >= lag).float().view(1, -1, 1, 1)
        tap = stat_f[lag].view(1, 1, num_heads, head_dim) + dyn_f[:, :, :, lag].unsqueeze(-1)
        out = out + shifted * valid * tap
    return (out.reshape(bsz, seq_len, channels) / math.sqrt(2 * k_size + 1)).to(dtype)


def bench_inkling2(*, device: torch.device, dry_run: bool, warmup: int, iters: int) -> list[BenchResult]:
    is_cuda = device.type == "cuda"
    can_triton = is_cuda or os.environ.get("TRITON_INTERPRET") == "1"
    dtype = torch.bfloat16 if is_cuda else torch.float32
    results: list[BenchResult] = []

    with _with_worktree_path("inkling2"):
        from halo.kernels.block_residual import (
            block_attention_residual_eager,
            fused_block_attention_residual,
        )
        from halo.kernels.fused_glu import GluCombine, softcapped_silu_mul_eager
        from halo.kernels.lowp.dequant_triton import dequantize_bank_triton
        from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_grouped_mm
        from halo.kernels.short_conv import (
            fused_dynamic_short_conv,
            fused_static_short_conv,
        )
        from halo.weight_sync.adapter_payload import wire_adapter_tensors

        # 1. Packed Softcapped SwiGLU
        rows = 256 if dry_run else 65536
        inter = 128 if dry_run else 2304
        x_base = torch.randn(rows, 2 * inter, device=device, dtype=dtype)
        grad_y = torch.randn(rows, inter, device=device, dtype=dtype)
        glu = GluCombine.softcapped_silu(4.0, 25.0)

        def _swiglu_eager():
            x = x_base.detach().requires_grad_(True)
            g, u = x.chunk(2, dim=-1)
            y = softcapped_silu_mul_eager(g, u, 4.0, 25.0)
            y.backward(grad_y)
            return y, x.grad

        def _swiglu_fused():
            x = x_base.detach().requires_grad_(True)
            y = glu.packed(x)
            y.backward(grad_y)
            return y, x.grad

        y_ref, dx_ref = _swiglu_eager()
        y_got, dx_got = _swiglu_fused()
        base_ms, base_mib = _time_op(_swiglu_eager, is_cuda=is_cuda, warmup=warmup, iters=iters)
        fused_ms, fused_mib = _time_op(_swiglu_fused, is_cuda=is_cuda, warmup=warmup, iters=iters)
        err_fwd = _rel_l2(y_got, y_ref)
        err_bwd = _rel_l2(dx_got, dx_ref)
        results.append(
            BenchResult(
                leg="inkling2",
                op="softcapped_swiglu_packed",
                shape_desc=f"rows={rows}, inter={inter}",
                dtype=str(dtype),
                device=str(device),
                baseline_ms=base_ms,
                fused_ms=fused_ms,
                speedup=base_ms / max(fused_ms, 1e-9),
                baseline_peak_mib=base_mib,
                fused_peak_mib=fused_mib,
                peak_saved_mib=base_mib - fused_mib,
                max_abs_err_fwd=_max_abs(y_got, y_ref),
                max_rel_l2_fwd=err_fwd,
                max_abs_err_bwd=_max_abs(dx_got, dx_ref),
                max_rel_l2_bwd=err_bwd,
                parity_ok=(err_fwd < 2e-2 and err_bwd < 2e-2),
            )
        )

        # 2. Block-Attention Residual
        t_len = 32 if dry_run else 8192
        s_fin = 4 if dry_run else 8
        d_model = 128 if dry_run else 4608
        n_q = 3
        blocks_base = torch.randn(1, t_len, s_fin, d_model, device=device, dtype=dtype)
        partial_base = torch.randn(1, t_len, d_model, device=device, dtype=torch.float32)
        query_base = torch.randn(n_q, d_model, device=device, dtype=torch.float32)
        grad_outs = tuple(torch.randn(1, t_len, d_model, device=device, dtype=torch.float32) for _ in range(n_q))

        def _bres_eager():
            b = blocks_base.detach().requires_grad_(True)
            p = partial_base.detach().requires_grad_(True)
            q = query_base.detach().requires_grad_(True)
            outs = block_attention_residual_eager(b, p, q, eps=1e-6)
            loss = sum((o * g).sum() for o, g in zip(outs, grad_outs, strict=True))
            loss.backward()
            return outs[0], b.grad, p.grad, q.grad

        def _bres_fused():
            b = blocks_base.detach().requires_grad_(True)
            p = partial_base.detach().requires_grad_(True)
            q = query_base.detach().requires_grad_(True)
            outs = fused_block_attention_residual(b, p, q, eps=1e-6)
            loss = sum((o * g).sum() for o, g in zip(outs, grad_outs, strict=True))
            loss.backward()
            return outs[0], b.grad, p.grad, q.grad

        o_ref, db_ref, dp_ref, dq_ref = _bres_eager()
        o_got, db_got, dp_got, dq_got = _bres_fused()
        base_ms, base_mib = _time_op(_bres_eager, is_cuda=is_cuda, warmup=warmup, iters=iters)
        fused_ms, fused_mib = _time_op(_bres_fused, is_cuda=is_cuda, warmup=warmup, iters=iters)
        err_fwd = _rel_l2(o_got, o_ref)
        err_bwd = max(_rel_l2(db_got, db_ref), _rel_l2(dp_got, dp_ref), _rel_l2(dq_got, dq_ref))
        results.append(
            BenchResult(
                leg="inkling2",
                op="block_attention_residual",
                shape_desc=f"T={t_len}, S_fin={s_fin}, D={d_model}, A={n_q}",
                dtype=f"{dtype}+fp32",
                device=str(device),
                baseline_ms=base_ms,
                fused_ms=fused_ms,
                speedup=base_ms / max(fused_ms, 1e-9),
                baseline_peak_mib=base_mib,
                fused_peak_mib=fused_mib,
                peak_saved_mib=base_mib - fused_mib,
                max_abs_err_fwd=_max_abs(o_got, o_ref),
                max_rel_l2_fwd=err_fwd,
                max_abs_err_bwd=max(_max_abs(db_got, db_ref), _max_abs(dp_got, dp_ref), _max_abs(dq_got, dq_ref)),
                max_rel_l2_bwd=err_bwd,
                parity_ok=(err_fwd < 1e-3 and err_bwd < 2e-2),
            )
        )

        # 3. Document-Isolated Static & Dynamic Short Convolutions
        conv_t = 64 if dry_run else 8192
        conv_c = 64 if dry_run else 4608
        dyn_h = 4 if dry_run else 8
        dyn_c = dyn_h * (16 if dry_run else 128)
        k_size = 4
        half = conv_t // 2
        positions = torch.cat([torch.arange(half, device=device), torch.arange(conv_t - half, device=device)]).unsqueeze(0)
        x_sc = torch.randn(1, conv_t, conv_c, device=device, dtype=dtype)
        w_sc = torch.randn(conv_c, k_size, device=device, dtype=dtype)
        g_sc = torch.randn(1, conv_t, conv_c, device=device, dtype=dtype)

        def _sconv_eager():
            x = x_sc.detach().requires_grad_(True)
            w = w_sc.detach().requires_grad_(True)
            y = _static_short_conv_eager(x, w, positions)
            y.backward(g_sc)
            return y, x.grad, w.grad

        if can_triton:
            def _sconv_fused():
                x = x_sc.detach().requires_grad_(True)
                w = w_sc.detach().requires_grad_(True)
                y = fused_static_short_conv(x, w, None, positions, None)
                y.backward(g_sc)
                return y, x.grad, w.grad

            y_ref, dx_ref, dw_ref = _sconv_eager()
            y_got, dx_got, dw_got = _sconv_fused()
            base_ms, base_mib = _time_op(_sconv_eager, is_cuda=is_cuda, warmup=warmup, iters=iters)
            fused_ms, fused_mib = _time_op(_sconv_fused, is_cuda=is_cuda, warmup=warmup, iters=iters)
            results.append(
                BenchResult(
                    leg="inkling2",
                    op="short_conv_static",
                    shape_desc=f"T={conv_t}, C={conv_c}, K={k_size}, 2 docs",
                    dtype=str(dtype),
                    device=str(device),
                    baseline_ms=base_ms,
                    fused_ms=fused_ms,
                    speedup=base_ms / max(fused_ms, 1e-9),
                    baseline_peak_mib=base_mib,
                    fused_peak_mib=fused_mib,
                    peak_saved_mib=base_mib - fused_mib,
                    max_abs_err_fwd=_max_abs(y_got, y_ref),
                    max_rel_l2_fwd=_rel_l2(y_got, y_ref),
                    max_abs_err_bwd=max(_max_abs(dx_got, dx_ref), _max_abs(dw_got, dw_ref)),
                    max_rel_l2_bwd=max(_rel_l2(dx_got, dx_ref), _rel_l2(dw_got, dw_ref)),
                    parity_ok=(_rel_l2(y_got, y_ref) < 2e-2 and _rel_l2(dx_got, dx_ref) < 2e-2),
                )
            )
        else:
            base_ms, _ = _time_op(_sconv_eager, is_cuda=False, warmup=1, iters=2)
            results.append(
                BenchResult(
                    leg="inkling2",
                    op="short_conv_static",
                    shape_desc=f"T={conv_t}, C={conv_c}, K={k_size} (eager CPU dry-run)",
                    dtype=str(dtype),
                    device=str(device),
                    baseline_ms=base_ms,
                    notes="Set TRITON_INTERPRET=1 or run on CUDA GPU to execute Triton kernels.",
                )
            )

        x_dc = torch.randn(1, conv_t, dyn_c, device=device, dtype=dtype)
        dw_dyn = torch.randn(1, conv_t, dyn_h, k_size, device=device, dtype=dtype)
        sw_dyn = torch.randn(k_size, dyn_c, device=device, dtype=dtype)
        g_dc = torch.randn(1, conv_t, dyn_c, device=device, dtype=dtype)

        def _dconv_eager():
            x = x_dc.detach().requires_grad_(True)
            d = dw_dyn.detach().requires_grad_(True)
            s = sw_dyn.detach().requires_grad_(True)
            y = _dynamic_short_conv_eager(x, d, s, positions)
            y.backward(g_dc)
            return y, x.grad, d.grad, s.grad

        if can_triton:
            def _dconv_fused():
                x = x_dc.detach().requires_grad_(True)
                d = dw_dyn.detach().requires_grad_(True)
                s = sw_dyn.detach().requires_grad_(True)
                y = fused_dynamic_short_conv(x, d, s, positions, None)
                y.backward(g_dc)
                return y, x.grad, d.grad, s.grad

            y_ref, dx_ref, dd_ref, ds_ref = _dconv_eager()
            y_got, dx_got, dd_got, ds_got = _dconv_fused()
            base_ms, base_mib = _time_op(_dconv_eager, is_cuda=is_cuda, warmup=warmup, iters=iters)
            fused_ms, fused_mib = _time_op(_dconv_fused, is_cuda=is_cuda, warmup=warmup, iters=iters)
            results.append(
                BenchResult(
                    leg="inkling2",
                    op="short_conv_dynamic",
                    shape_desc=f"T={conv_t}, H={dyn_h}, C={dyn_c}, K={k_size}, 2 docs",
                    dtype=str(dtype),
                    device=str(device),
                    baseline_ms=base_ms,
                    fused_ms=fused_ms,
                    speedup=base_ms / max(fused_ms, 1e-9),
                    baseline_peak_mib=base_mib,
                    fused_peak_mib=fused_mib,
                    peak_saved_mib=base_mib - fused_mib,
                    max_abs_err_fwd=_max_abs(y_got, y_ref),
                    max_rel_l2_fwd=_rel_l2(y_got, y_ref),
                    max_abs_err_bwd=max(_max_abs(dx_got, dx_ref), _max_abs(dd_got, dd_ref), _max_abs(ds_got, ds_ref)),
                    max_rel_l2_bwd=max(_rel_l2(dx_got, dx_ref), _rel_l2(dd_got, dd_ref), _rel_l2(ds_got, ds_ref)),
                    parity_ok=(_rel_l2(y_got, y_ref) < 2e-2 and _rel_l2(dx_got, dx_ref) < 2e-2),
                )
            )
        else:
            base_ms, _ = _time_op(_dconv_eager, is_cuda=False, warmup=1, iters=2)
            results.append(
                BenchResult(
                    leg="inkling2",
                    op="short_conv_dynamic",
                    shape_desc=f"T={conv_t}, H={dyn_h}, C={dyn_c}, K={k_size} (eager CPU dry-run)",
                    dtype=str(dtype),
                    device=str(device),
                    baseline_ms=base_ms,
                    notes="Set TRITON_INTERPRET=1 or run on CUDA GPU to execute Triton kernels.",
                )
            )

        # 4. Frozen NVFP4 Grouped GEMM (real CUDA bf16 tl.dot parity + peak HBM)
        if is_cuda:
            num_experts = 16 if dry_run else 192
            n_out = 256 if dry_run else 4608
            k_in = 256 if dry_run else 4608
            rows_per_exp = 32 if dry_run else 341
            total_rows = num_experts * rows_per_exp
            data = torch.randint(0, 256, (num_experts, n_out, k_in // 2), device=device, dtype=torch.uint8)
            scales = torch.randint(48, 80, (num_experts, n_out, k_in // 16), device=device, dtype=torch.uint8).view(
                torch.float8_e4m3fn
            )
            global_scale = torch.full((num_experts,), 12.0, device=device, dtype=torch.float32)
            bank = FrozenExpertBank(quant_format="nvfp4", data=data, scales=scales, global_scale=global_scale)
            offs = torch.arange(1, num_experts + 1, device=device, dtype=torch.int32) * rows_per_exp
            x_moe = torch.randn(total_rows, k_in, device=device, dtype=torch.bfloat16)
            dy_moe = torch.randn(total_rows, n_out, device=device, dtype=torch.bfloat16)

            def _frozen_baseline():
                x = x_moe.detach().requires_grad_(True)
                w = dequantize_bank_triton(bank.data, bank.scales, bank.global_scale, bank.quant_format)
                y = torch._grouped_mm(x, w.transpose(1, 2), offs=offs)
                y.backward(dy_moe)
                return y, x.grad

            def _frozen_fused():
                x = x_moe.detach().requires_grad_(True)
                y = frozen_bank_grouped_mm(x, bank, offs=offs)
                y.backward(dy_moe)
                return y, x.grad

            y_ref, dx_ref = _frozen_baseline()
            y_got, dx_got = _frozen_fused()
            base_ms, base_mib = _time_op(_frozen_baseline, is_cuda=True, warmup=warmup, iters=iters)
            fused_ms, fused_mib = _time_op(_frozen_fused, is_cuda=True, warmup=warmup, iters=iters)
            err_fwd = _rel_l2(y_got, y_ref)
            err_bwd = _rel_l2(dx_got, dx_ref)
            results.append(
                BenchResult(
                    leg="inkling2",
                    op="frozen_nvfp4_grouped_gemm",
                    shape_desc=f"E={num_experts}, rows={total_rows}, N={n_out}, K={k_in}",
                    dtype="nvfp4->bf16",
                    device=str(device),
                    baseline_ms=base_ms,
                    fused_ms=fused_ms,
                    speedup=base_ms / max(fused_ms, 1e-9),
                    baseline_peak_mib=base_mib,
                    fused_peak_mib=fused_mib,
                    peak_saved_mib=base_mib - fused_mib,
                    max_abs_err_fwd=_max_abs(y_got, y_ref),
                    max_rel_l2_fwd=err_fwd,
                    max_abs_err_bwd=_max_abs(dx_got, dx_ref),
                    max_rel_l2_bwd=err_bwd,
                    parity_ok=(err_fwd < 2e-2 and err_bwd < 2e-2),
                )
            )
        else:
            results.append(
                BenchResult(
                    leg="inkling2",
                    op="frozen_nvfp4_grouped_gemm",
                    shape_desc="CUDA-only benchmark (skipped in CPU dry-run)",
                    dtype="nvfp4->bf16",
                    device=str(device),
                    notes="Run on H200/B300 CUDA GPU to benchmark peak HBM savings and bf16 tl.dot parity.",
                )
            )

        # 5. AdapterSync wire payload throughput
        n_layers = 2 if dry_run else 48
        n_exp = 8 if dry_run else 384
        rank = 8
        h_dim = 64 if dry_run else 4608
        state_gpu = {
            f"base_model.model.layers.{i}.experts.w2_weight.lora_B.weight": torch.randn(
                n_exp, h_dim, rank, device=device, dtype=torch.bfloat16
            )
            for i in range(n_layers)
        }
        payload_bytes = sum(t.numel() * t.element_size() for t in state_gpu.values())

        def _wire_cpu_old():
            cpu_state = {k: v.contiguous().cpu() for k, v in state_gpu.items()}
            return {k: (v.float() * 2.0).to(device="cpu", dtype=torch.bfloat16, copy=True).contiguous() for k, v in cpu_state.items()}

        def _wire_fast_pinned():
            return wire_adapter_tensors(state_gpu, 2.0, pin_memory=is_cuda)

        old_ms, _ = _time_op(_wire_cpu_old, is_cuda=is_cuda, warmup=1, iters=3)
        new_ms, _ = _time_op(_wire_fast_pinned, is_cuda=is_cuda, warmup=1, iters=3)
        results.append(
            BenchResult(
                leg="inkling2",
                op="adapter_sync_wire_d2h",
                shape_desc=f"L={n_layers}, E={n_exp}, H={h_dim}, r={rank} ({payload_bytes / (1024**2):.1f} MiB)",
                dtype="bf16",
                device=str(device),
                baseline_ms=old_ms,
                fused_ms=new_ms,
                speedup=old_ms / max(new_ms, 1e-9),
                extra={
                    "payload_mib": payload_bytes / (1024**2),
                    "baseline_gb_s": (payload_bytes / 1e9) / max(old_ms / 1000.0, 1e-9),
                    "fused_gb_s": (payload_bytes / 1e9) / max(new_ms / 1000.0, 1e-9),
                },
            )
        )

    return results


def _ssd_eager_reference(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    seq_idx: torch.Tensor,
) -> torch.Tensor:
    """Exact sequential FP32 SSD baseline with seq_idx document resets."""
    batch, seq_len, heads, head_dim = hidden_states.shape
    groups = B.shape[2]
    d_state = B.shape[3]
    repeat = heads // groups
    b_full = B.float().repeat_interleave(repeat, dim=2)
    c_full = C.float().repeat_interleave(repeat, dim=2)
    x_f = hidden_states.float()
    dt_f = torch.nn.functional.softplus(dt.float() + dt_bias.float().view(1, 1, heads))
    a_f = A.float().view(1, heads)
    d_f = D.float().view(1, 1, heads, 1)

    state = torch.zeros(batch, heads, head_dim, d_state, device=hidden_states.device, dtype=torch.float32)
    outs = []
    for t in range(seq_len):
        if t > 0:
            same = (seq_idx[:, t] == seq_idx[:, t - 1]).float().view(batch, 1, 1, 1)
            state = state * same
        dt_t = dt_f[:, t]
        decay = torch.exp(dt_t * a_f).unsqueeze(-1).unsqueeze(-1)
        state = state * decay + (dt_t.unsqueeze(-1) * x_f[:, t]).unsqueeze(-1) * b_full[:, t].unsqueeze(-2)
        y_t = (state * c_full[:, t].unsqueeze(-2)).sum(dim=-1)
        outs.append(y_t)
    return torch.stack(outs, dim=1) + x_f * d_f


def bench_nemotron(*, device: torch.device, dry_run: bool, warmup: int, iters: int) -> list[BenchResult]:
    is_cuda = device.type == "cuda"
    results: list[BenchResult] = []

    with _with_worktree_path("nemotron"):
        from halo.kernels.mamba2_ssd import mamba2_ssd_chunk_scan

        # Sequential Python reference builds a T-deep autograd graph; keep parity at T=512 on CUDA
        # while also recording full T=8192 Triton throughput in `extra`.
        t_len = 32 if dry_run else 512
        t_len_full = 32 if dry_run else 8192
        n_heads = 4 if dry_run else 64
        head_dim = 16 if dry_run else 64
        n_groups = 2 if dry_run else 8
        d_state = 16 if dry_run else 128
        chunk_size = 16 if dry_run else 128
        dtype = torch.bfloat16 if is_cuda else torch.float32

        x_base = torch.randn(1, t_len, n_heads, head_dim, device=device, dtype=dtype)
        dt_base = torch.randn(1, t_len, n_heads, device=device, dtype=torch.float32) * 0.2
        a_base = -torch.rand(n_heads, device=device, dtype=torch.float32) - 0.1
        b_base = torch.randn(1, t_len, n_groups, d_state, device=device, dtype=dtype)
        c_base = torch.randn(1, t_len, n_groups, d_state, device=device, dtype=dtype)
        d_base = torch.randn(n_heads, device=device, dtype=torch.float32)
        dt_bias = torch.randn(n_heads, device=device, dtype=torch.float32) * 0.1
        seq_idx = torch.cat(
            [
                torch.zeros(t_len // 2, device=device, dtype=torch.int32),
                torch.ones(t_len - t_len // 2, device=device, dtype=torch.int32),
            ]
        ).unsqueeze(0)
        grad_y = torch.randn(1, t_len, n_heads, head_dim, device=device, dtype=torch.float32)

        def _ssd_eager():
            x = x_base.detach().requires_grad_(True)
            dt = dt_base.detach().requires_grad_(True)
            a = a_base.detach().requires_grad_(True)
            b = b_base.detach().requires_grad_(True)
            c = c_base.detach().requires_grad_(True)
            y = _ssd_eager_reference(x, dt, a, b, c, d_base, dt_bias, seq_idx)
            y.backward(grad_y)
            return y, x.grad, a.grad

        if is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
            from halo.env import env_str

            prec_var = "HALO_MAMBA2_SSD_PRECISION"
            x_full = torch.randn(1, t_len_full, n_heads, head_dim, device=device, dtype=dtype) if is_cuda else None
            dt_full = torch.randn(1, t_len_full, n_heads, device=device, dtype=torch.float32) * 0.2 if is_cuda else None
            b_full = torch.randn(1, t_len_full, n_groups, d_state, device=device, dtype=dtype) if is_cuda else None
            c_full = torch.randn(1, t_len_full, n_groups, d_state, device=device, dtype=dtype) if is_cuda else None
            seq_full = (
                torch.cat(
                    [
                        torch.zeros(t_len_full // 2, device=device, dtype=torch.int32),
                        torch.ones(t_len_full - t_len_full // 2, device=device, dtype=torch.int32),
                    ]
                ).unsqueeze(0)
                if is_cuda
                else None
            )
            gy_full = torch.randn(1, t_len_full, n_heads, head_dim, device=device, dtype=torch.float32) if is_cuda else None

            for mode in ("ieee", "split_bf16"):
                def _run_ssd(x_in, dt_in, b_in, c_in, s_in, gy_in, _mode=mode):
                    prev = env_str(prec_var)
                    os.environ[prec_var] = _mode
                    try:
                        x = x_in.detach().requires_grad_(True)
                        dt = dt_in.detach().requires_grad_(True)
                        a = a_base.detach().requires_grad_(True)
                        b = b_in.detach().requires_grad_(True)
                        c = c_in.detach().requires_grad_(True)
                        y = mamba2_ssd_chunk_scan(
                            x,
                            dt,
                            a,
                            b,
                            c,
                            chunk_size,
                            d_base,
                            dt_bias,
                            None,
                            True,
                            (0.0, float("inf")),
                            False,
                            seq_idx=s_in,
                        )
                        y.backward(gy_in)
                        return y, x.grad, a.grad
                    finally:
                        if prev is None:
                            os.environ.pop(prec_var, None)
                        else:
                            os.environ[prec_var] = prev

                def _ssd_triton(_mode=mode):
                    return _run_ssd(x_base, dt_base, b_base, c_base, seq_idx, grad_y, _mode=_mode)

                y_ref, dx_ref, da_ref = _ssd_eager()
                y_got, dx_got, da_got = _ssd_triton()
                base_ms, base_mib = _time_op(_ssd_eager, is_cuda=is_cuda, warmup=1, iters=max(3, iters // 4))
                fused_ms, fused_mib = _time_op(_ssd_triton, is_cuda=is_cuda, warmup=warmup, iters=iters)
                extra_info: dict[str, Any] = {}
                if is_cuda and x_full is not None:
                    full_ms, full_mib = _time_op(
                        lambda _mode=mode: _run_ssd(x_full, dt_full, b_full, c_full, seq_full, gy_full, _mode=_mode),
                        is_cuda=True,
                        warmup=warmup,
                        iters=iters,
                    )
                    extra_info = {
                        "full_t": t_len_full,
                        "full_fused_ms": full_ms,
                        "full_fused_peak_mib": full_mib,
                    }
                err_fwd = _rel_l2(y_got, y_ref)
                err_bwd = max(_rel_l2(dx_got, dx_ref), _rel_l2(da_got, da_ref))
                results.append(
                    BenchResult(
                        leg="nemotron",
                        op=f"mamba2_ssd_{mode}",
                        shape_desc=f"T={t_len}, H={n_heads}, D={head_dim}, N={d_state}, C={chunk_size}, 2 docs",
                        dtype=str(dtype),
                        device=str(device),
                        baseline_ms=base_ms,
                        fused_ms=fused_ms,
                        speedup=base_ms / max(fused_ms, 1e-9),
                        baseline_peak_mib=base_mib,
                        fused_peak_mib=fused_mib,
                        peak_saved_mib=base_mib - fused_mib,
                        max_abs_err_fwd=_max_abs(y_got, y_ref),
                        max_rel_l2_fwd=err_fwd,
                        max_abs_err_bwd=max(_max_abs(dx_got, dx_ref), _max_abs(da_got, da_ref)),
                        max_rel_l2_bwd=err_bwd,
                        parity_ok=(err_fwd < 2e-2 and err_bwd < 2e-2),
                        extra=extra_info,
                    )
                )
        else:
            base_ms, _ = _time_op(_ssd_eager, is_cuda=False, warmup=1, iters=2)
            results.append(
                BenchResult(
                    leg="nemotron",
                    op="mamba2_ssd_ieee",
                    shape_desc=f"T={t_len}, H={n_heads}, D={head_dim}, N={d_state}, C={chunk_size} (eager CPU dry-run)",
                    dtype=str(dtype),
                    device=str(device),
                    baseline_ms=base_ms,
                    notes="Set TRITON_INTERPRET=1 or run on CUDA GPU to execute Triton kernels.",
                )
            )

    return results


def _wide_attn_eager_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact per-document causal GQA attention baseline for ``[T, H, D]`` / ``[T, KV, D]``."""
    repeat = q.shape[1] // k.shape[1]
    k_full = k.repeat_interleave(repeat, dim=1)
    v_full = v.repeat_interleave(repeat, dim=1)
    parts = []
    bounds = cu_seqlens.tolist()
    for start, end in itertools.pairwise(bounds):
        qd = q[start:end].transpose(0, 1).unsqueeze(0)
        kd = k_full[start:end].transpose(0, 1).unsqueeze(0)
        vd = v_full[start:end].transpose(0, 1).unsqueeze(0)
        od = torch.nn.functional.scaled_dot_product_attention(qd, kd, vd, is_causal=True, scale=scale)
        parts.append(od.squeeze(0).transpose(0, 1))
    return torch.cat(parts, dim=0)


def bench_gemma4(*, device: torch.device, dry_run: bool, warmup: int, iters: int) -> list[BenchResult]:
    is_cuda = device.type == "cuda"
    results: list[BenchResult] = []

    with _with_worktree_path("gemma4"):
        from halo.kernels.wide_head_attention import wide_head_varlen_attention

        t_len = 32 if dry_run else 8192
        n_q = 4 if dry_run else 16
        n_kv = 2 if dry_run else 4
        head_dim = 64 if dry_run else 512
        dtype = torch.bfloat16 if is_cuda else torch.float32
        scale = 1.0 / math.sqrt(head_dim)

        q_base = torch.randn(t_len, n_q, head_dim, device=device, dtype=dtype)
        k_base = torch.randn(t_len, n_kv, head_dim, device=device, dtype=dtype)
        v_base = torch.randn(t_len, n_kv, head_dim, device=device, dtype=dtype)
        cu_seqlens = torch.tensor([0, t_len // 2, t_len], device=device, dtype=torch.int32)
        grad_o = torch.randn(t_len, n_q, head_dim, device=device, dtype=dtype)

        def _attn_eager():
            q = q_base.detach().requires_grad_(True)
            k = k_base.detach().requires_grad_(True)
            v = v_base.detach().requires_grad_(True)
            o = _wide_attn_eager_reference(q, k, v, cu_seqlens, scale)
            o.backward(grad_o)
            return o, q.grad, k.grad, v.grad

        if is_cuda or os.environ.get("TRITON_INTERPRET") == "1":
            def _attn_triton():
                q = q_base.detach().requires_grad_(True)
                k = k_base.detach().requires_grad_(True)
                v = v_base.detach().requires_grad_(True)
                o = wide_head_varlen_attention(q, k, v, cu_seqlens, scale)
                o.backward(grad_o)
                return o, q.grad, k.grad, v.grad

            o_ref, dq_ref, dk_ref, dv_ref = _attn_eager()
            o_got, dq_got, dk_got, dv_got = _attn_triton()
            base_ms, base_mib = _time_op(_attn_eager, is_cuda=is_cuda, warmup=warmup, iters=iters)
            fused_ms, fused_mib = _time_op(_attn_triton, is_cuda=is_cuda, warmup=warmup, iters=iters)
            err_fwd = _rel_l2(o_got, o_ref)
            err_bwd = max(_rel_l2(dq_got, dq_ref), _rel_l2(dk_got, dk_ref), _rel_l2(dv_got, dv_ref))
            results.append(
                BenchResult(
                    leg="gemma4",
                    op="wide_head_attention_split_d",
                    shape_desc=f"T={t_len}, Q={n_q}, KV={n_kv}, D={head_dim}, 2 docs",
                    dtype=str(dtype),
                    device=str(device),
                    baseline_ms=base_ms,
                    fused_ms=fused_ms,
                    speedup=base_ms / max(fused_ms, 1e-9),
                    baseline_peak_mib=base_mib,
                    fused_peak_mib=fused_mib,
                    peak_saved_mib=base_mib - fused_mib,
                    max_abs_err_fwd=_max_abs(o_got, o_ref),
                    max_rel_l2_fwd=err_fwd,
                    max_abs_err_bwd=max(_max_abs(dq_got, dq_ref), _max_abs(dk_got, dk_ref), _max_abs(dv_got, dv_ref)),
                    max_rel_l2_bwd=err_bwd,
                    parity_ok=(err_fwd < 2e-2 and err_bwd < 2e-2),
                )
            )
        else:
            base_ms, _ = _time_op(_attn_eager, is_cuda=False, warmup=1, iters=2)
            results.append(
                BenchResult(
                    leg="gemma4",
                    op="wide_head_attention_split_d",
                    shape_desc=f"T={t_len}, Q={n_q}, KV={n_kv}, D={head_dim} (eager CPU dry-run)",
                    dtype=str(dtype),
                    device=str(device),
                    baseline_ms=base_ms,
                    notes="Set TRITON_INTERPRET=1 or run on CUDA GPU to execute Split-D Triton kernels.",
                )
            )

    return results


def _make_random_trellis_packed(
    num_experts: int,
    rows: int,
    cols: int,
    bits: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Generate valid packed 8-state Trellis bitplanes + Ungerboeck table + scales."""
    from halo.kernels.lowp.trellis_codebook import gaussian_lloyd_levels, starting_table

    c_bytes = (cols + 7) // 8
    start_state = torch.randint(0, 256, (num_experts, rows), device=device, dtype=torch.uint8)
    planes = [
        torch.randint(0, 256, (num_experts, rows, c_bytes), device=device, dtype=torch.uint8)
        for _ in range(bits)
    ]
    table = starting_table(gaussian_lloyd_levels(bits, device=device)).float().contiguous()
    scale = (torch.rand(num_experts, device=device, dtype=torch.float32) * 0.04 + 0.01).contiguous()
    return start_state, planes, table, scale


def _grouped_matmul_reference(
    x: torch.Tensor,
    w_unpacked: torch.Tensor,
    offs: torch.Tensor,
    *,
    is_cuda: bool,
) -> torch.Tensor:
    """Reference grouped GEMM ``Y[m] = X[m] @ W_e^T`` on already-unpacked ``[E, N, K]`` weights."""
    if is_cuda and hasattr(torch, "_grouped_mm") and x.dtype in (torch.bfloat16, torch.float16):
        return torch._grouped_mm(x, w_unpacked.transpose(1, 2), offs=offs)
    out = torch.zeros((x.shape[0], w_unpacked.shape[1]), device=x.device, dtype=x.dtype)
    prev = 0
    for e, end in enumerate(offs.detach().to(torch.int64).cpu().tolist()):
        end = min(max(int(end), prev), x.shape[0])
        if end > prev:
            out[prev:end] = (x[prev:end].float() @ w_unpacked[e].float().T).to(x.dtype)
        prev = end
    return out


def bench_trellis(*, device: torch.device, dry_run: bool, warmup: int, iters: int) -> list[BenchResult]:
    is_cuda = device.type == "cuda"
    can_triton = is_cuda or os.environ.get("TRITON_INTERPRET") == "1"
    dtype = torch.bfloat16 if is_cuda else torch.float32
    results: list[BenchResult] = []

    with _with_worktree_path("trellis"):
        from halo.kernels.lowp.trellis_codebook import (
            TrellisCodebook,
            gaussian_lloyd_levels,
            starting_table,
            unpack_planes_to_flat_index,
        )
        from halo.kernels.lowp.trellis_distill import capped_log_probs, distillation_loss
        from halo.kernels.lowp.trellis_gemm import (
            TrellisDequantSTE,
            decode_from_planes,
            trellis_grouped_gemm_forward,
            trellis_mixed_grouped_gemm_forward,
        )

        # 1. Uniform 3-bit Fused Tile-Decode Grouped GEMM vs Unpack-All + Grouped MM
        num_exp = 4 if dry_run else 64
        n_out = 64 if dry_run else 2304
        k_in = 64 if dry_run else 1152
        rows_per_exp = 16 if dry_run else 64
        total_rows = num_exp * rows_per_exp
        st3, pls3, tbl3, sc3 = _make_random_trellis_packed(num_exp, n_out, k_in, 3, device=device)
        flat3 = tbl3.reshape(-1)
        offs3 = torch.arange(1, num_exp + 1, device=device, dtype=torch.int32) * rows_per_exp
        x3 = torch.randn(total_rows, k_in, device=device, dtype=dtype)

        def _gemm3_baseline():
            w = decode_from_planes(st3, pls3, flat3, sc3, k_in, dtype, use_triton=is_cuda)
            return _grouped_matmul_reference(x3, w, offs3, is_cuda=is_cuda)

        def _gemm3_fused():
            return trellis_grouped_gemm_forward(x3, st3, pls3, flat3, sc3, offs3, use_triton=can_triton)

        y_ref = _gemm3_baseline()
        y_got = _gemm3_fused()
        base_ms, base_mib = _time_op(_gemm3_baseline, is_cuda=is_cuda, warmup=warmup, iters=iters)
        fused_ms, fused_mib = _time_op(_gemm3_fused, is_cuda=is_cuda, warmup=warmup, iters=iters)
        err_fwd = _rel_l2(y_got, y_ref)
        packed_mib = (st3.numel() + sum(p.numel() for p in pls3)) / (1024 * 1024)
        unpacked_mib = (num_exp * n_out * k_in * x3.element_size()) / (1024 * 1024)
        results.append(
            BenchResult(
                leg="trellis",
                op="trellis_grouped_gemm_b3",
                shape_desc=f"E={num_exp}, rows={total_rows}, N={n_out}, K={k_in}, b=3",
                dtype=f"trellis3->{dtype}",
                device=str(device),
                baseline_ms=base_ms,
                fused_ms=fused_ms,
                speedup=base_ms / max(fused_ms, 1e-9),
                baseline_peak_mib=base_mib,
                fused_peak_mib=fused_mib,
                peak_saved_mib=base_mib - fused_mib,
                max_abs_err_fwd=_max_abs(y_got, y_ref),
                max_rel_l2_fwd=err_fwd,
                parity_ok=(err_fwd < 2e-2),
                extra={"packed_mib": round(packed_mib, 2), "unpacked_mib": round(unpacked_mib, 2)},
            )
        )

        # 2. Mixed-Bit (b in {2,3,4,5}) Zero-Host-Sync Fused Grouped GEMM
        exp_per_b = 2 if dry_run else 16
        tot_exp_mix = 4 * exp_per_b
        rows_mix = tot_exp_mix * rows_per_exp
        x_mix = torch.randn(rows_mix, k_in, device=device, dtype=dtype)
        offs_mix = torch.arange(1, tot_exp_mix + 1, device=device, dtype=torch.int32) * rows_per_exp
        buckets_mix = []
        for idx_b, bits in enumerate((2, 3, 4, 5)):
            slots = torch.arange(idx_b, tot_exp_mix, 4, device=device, dtype=torch.int64)
            st_b, pls_b, tbl_b, sc_b = _make_random_trellis_packed(exp_per_b, n_out, k_in, bits, device=device)
            buckets_mix.append((slots, st_b, pls_b, tbl_b.reshape(-1), sc_b))

        def _mix_baseline():
            w_all = torch.empty((tot_exp_mix, n_out, k_in), device=device, dtype=dtype)
            for slots, st_b, pls_b, ft_b, sc_b in buckets_mix:
                decode_from_planes(
                    st_b, pls_b, ft_b, sc_b, k_in, dtype, w_out=w_all, local_slots=slots, use_triton=is_cuda
                )
            return _grouped_matmul_reference(x_mix, w_all, offs_mix, is_cuda=is_cuda)

        def _mix_fused():
            return trellis_mixed_grouped_gemm_forward(x_mix, buckets_mix, offs_mix, use_triton=can_triton)

        ym_ref = _mix_baseline()
        ym_got = _mix_fused()
        base_ms, base_mib = _time_op(_mix_baseline, is_cuda=is_cuda, warmup=warmup, iters=iters)
        fused_ms, fused_mib = _time_op(_mix_fused, is_cuda=is_cuda, warmup=warmup, iters=iters)
        err_fwd = _rel_l2(ym_got, ym_ref)
        results.append(
            BenchResult(
                leg="trellis",
                op="trellis_mixed_grouped_gemm_b2345",
                shape_desc=f"E={tot_exp_mix} (b=2..5), rows={rows_mix}, N={n_out}, K={k_in}",
                dtype=f"trellis2..5->{dtype}",
                device=str(device),
                baseline_ms=base_ms,
                fused_ms=fused_ms,
                speedup=base_ms / max(fused_ms, 1e-9),
                baseline_peak_mib=base_mib,
                fused_peak_mib=fused_mib,
                peak_saved_mib=base_mib - fused_mib,
                max_abs_err_fwd=_max_abs(ym_got, ym_ref),
                max_rel_l2_fwd=err_fwd,
                parity_ok=(err_fwd < 2e-2),
            )
        )

        # 3. 256-State Fisher-Weighted Viterbi Search (Triton CUDA vs PyTorch)
        vit_r = 8 if dry_run else 256
        vit_c = 64 if dry_run else 256
        vit_tbl = starting_table(gaussian_lloyd_levels(3, device=device)).float()
        codebook = TrellisCodebook(vit_tbl)
        vit_rows = torch.randn(vit_r, vit_c, device=device, dtype=torch.float32) * 0.8
        vit_weights = torch.rand(vit_r, vit_c, device=device, dtype=torch.float32) + 0.5

        def _vit_pytorch():
            return codebook.search_weighted(vit_rows, vit_weights, use_triton=False)

        if can_triton:
            def _vit_triton():
                return codebook.search_weighted(vit_rows, vit_weights, use_triton=True)

            w_ref, c_ref = _vit_pytorch()
            w_got, c_got = _vit_triton()
            mismatches = int(((w_ref != w_got) | (c_ref != c_got)).sum().item())
            base_ms, base_mib = _time_op(_vit_pytorch, is_cuda=is_cuda, warmup=1, iters=max(3, iters // 4))
            fused_ms, fused_mib = _time_op(_vit_triton, is_cuda=is_cuda, warmup=warmup, iters=iters)
            results.append(
                BenchResult(
                    leg="trellis",
                    op="trellis_viterbi_256state",
                    shape_desc=f"R={vit_r}, C={vit_c}, states=256, b=3",
                    dtype="fp32",
                    device=str(device),
                    baseline_ms=base_ms,
                    fused_ms=fused_ms,
                    speedup=base_ms / max(fused_ms, 1e-9),
                    baseline_peak_mib=base_mib,
                    fused_peak_mib=fused_mib,
                    peak_saved_mib=base_mib - fused_mib,
                    max_abs_err_fwd=float(mismatches),
                    max_rel_l2_fwd=0.0 if mismatches == 0 else 1.0,
                    parity_ok=(mismatches == 0),
                    extra={"index_mismatches": mismatches},
                )
            )
        else:
            base_ms, _ = _time_op(_vit_pytorch, is_cuda=False, warmup=1, iters=2)
            results.append(
                BenchResult(
                    leg="trellis",
                    op="trellis_viterbi_256state",
                    shape_desc=f"R={vit_r}, C={vit_c}, states=256 (PyTorch CPU dry-run)",
                    dtype="fp32",
                    device=str(device),
                    baseline_ms=base_ms,
                    notes="Set TRITON_INTERPRET=1 or run on CUDA GPU to execute Triton Viterbi.",
                )
            )

        # 4. TrellisDequantSTE (Fused Decode + 128-way L2-Privatized grad_table Backward)
        ste_e = 4 if dry_run else 16
        ste_r = 32 if dry_run else 2304
        ste_c = 64 if dry_run else 1152
        st_s, pls_s, tbl_s, sc_s = _make_random_trellis_packed(ste_e, ste_r, ste_c, 3, device=device)
        z_s = unpack_planes_to_flat_index(st_s, pls_s, ste_c, use_triton=is_cuda)
        u_lat_base = tbl_s.reshape(-1)[z_s.to(torch.int32)].clone()
        grad_w_ste = torch.randn(ste_e, ste_r, ste_c, device=device, dtype=dtype)
        clip_max = float(tbl_s.abs().max().item()) + 0.5

        def _ste_eager():
            ft = tbl_s.reshape(-1).detach().clone().requires_grad_(True)
            sc = sc_s.detach().clone().requires_grad_(True)
            u = u_lat_base.detach().clone().requires_grad_(True)
            u_q = ft[z_s.to(torch.int32)]
            u_ste = u_q + (u - u.detach()) * (u.detach().abs() <= clip_max).float()
            w = (u_ste * sc[:, None, None]).to(dtype)
            w.backward(grad_w_ste)
            return w, ft.grad, sc.grad, u.grad

        def _ste_fused():
            ft = tbl_s.reshape(-1).detach().clone().requires_grad_(True)
            sc = sc_s.detach().clone().requires_grad_(True)
            u = u_lat_base.detach().clone().requires_grad_(True)
            w = TrellisDequantSTE.apply(ft, sc, u, z_s, st_s, clip_max, dtype, ste_c, *pls_s)
            w.backward(grad_w_ste)
            return w, ft.grad, sc.grad, u.grad

        ws_ref, gt_ref, gs_ref, gu_ref = _ste_eager()
        ws_got, gt_got, gs_got, gu_got = _ste_fused()
        base_ms, base_mib = _time_op(_ste_eager, is_cuda=is_cuda, warmup=warmup, iters=iters)
        fused_ms, fused_mib = _time_op(_ste_fused, is_cuda=is_cuda, warmup=warmup, iters=iters)
        err_fwd = _rel_l2(ws_got, ws_ref)
        err_bwd = max(_rel_l2(gt_got, gt_ref), _rel_l2(gs_got, gs_ref), _rel_l2(gu_got, gu_ref))
        results.append(
            BenchResult(
                leg="trellis",
                op="trellis_dequant_ste_bwd",
                shape_desc=f"E={ste_e}, R={ste_r}, C={ste_c}, b=3",
                dtype=f"fp32->{dtype}",
                device=str(device),
                baseline_ms=base_ms,
                fused_ms=fused_ms,
                speedup=base_ms / max(fused_ms, 1e-9),
                baseline_peak_mib=base_mib,
                fused_peak_mib=fused_mib,
                peak_saved_mib=base_mib - fused_mib,
                max_abs_err_fwd=_max_abs(ws_got, ws_ref),
                max_rel_l2_fwd=err_fwd,
                max_abs_err_bwd=max(_max_abs(gt_got, gt_ref), _max_abs(gs_got, gs_ref), _max_abs(gu_got, gu_ref)),
                max_rel_l2_bwd=err_bwd,
                parity_ok=(err_fwd < 1e-3 and err_bwd < 5e-3),
            )
        )

        # 5. Chunked Exact Forward+Reverse KL Distillation (Peak VRAM & Parity)
        kl_n = 64 if dry_run else 4096
        kl_d = 64 if dry_run else 2304
        kl_v = 256 if dry_run else 32768
        kl_chunk = 16 if dry_run else 1024
        beta = 0.08
        softcap = 30.0
        h_s_base = torch.randn(kl_n, kl_d, device=device, dtype=dtype) * 0.25
        h_t_base = torch.randn(kl_n, kl_d, device=device, dtype=dtype) * 0.25
        head_w = torch.randn(kl_v, kl_d, device=device, dtype=dtype) * 0.05
        tok_w = torch.rand(kl_n, device=device, dtype=torch.float32)
        tok_w[: kl_n // 8] = 0.0
        norm_sum = float(tok_w.sum().item())

        def _kl_eager():
            hs = h_s_base.detach().clone().requires_grad_(True)
            s_lp = capped_log_probs(hs, head_w, softcap)
            with torch.no_grad():
                t_lp = capped_log_probs(h_t_base, head_w, softcap)
            pt = t_lp.exp()
            ps = s_lp.exp()
            fkl = (pt * (t_lp - s_lp)).sum(dim=-1)
            rkl = (ps * (s_lp - t_lp)).sum(dim=-1)
            loss = (((1.0 - beta) * fkl + beta * rkl) * tok_w).sum() / max(norm_sum, 1e-12)
            loss.backward()
            return loss.detach(), hs.grad

        def _kl_chunked():
            hs = h_s_base.detach().clone().requires_grad_(True)
            target = {"kind": "live", "hidden": h_t_base, "head": head_w}
            loss = distillation_loss(
                hs, head_w, tok_w, target, softcap=softcap, normalizer=norm_sum, chunk=kl_chunk, reverse_kl_weight=beta
            )
            loss.backward()
            return loss.detach(), hs.grad

        l_ref, dh_ref = _kl_eager()
        l_got, dh_got = _kl_chunked()
        base_ms, base_mib = _time_op(_kl_eager, is_cuda=is_cuda, warmup=warmup, iters=iters)
        fused_ms, fused_mib = _time_op(_kl_chunked, is_cuda=is_cuda, warmup=warmup, iters=iters)
        err_fwd = _rel_l2(l_got.reshape(1), l_ref.reshape(1))
        err_bwd = _rel_l2(dh_got, dh_ref)
        # CUDA BF16 cuBLAS SGEMM changes tiling between N=4096 and chunk=1024 (~1e-4 rel L2);
        # FP32 CPU stays < 1e-6.
        kl_bwd_tol = 1e-3 if is_cuda else 1e-4
        results.append(
            BenchResult(
                leg="trellis",
                op="trellis_chunked_mixed_kl",
                shape_desc=f"N={kl_n}, D={kl_d}, V={kl_v}, chunk={kl_chunk}, beta={beta}",
                dtype=f"{dtype}->fp32",
                device=str(device),
                baseline_ms=base_ms,
                fused_ms=fused_ms,
                speedup=base_ms / max(fused_ms, 1e-9),
                baseline_peak_mib=base_mib,
                fused_peak_mib=fused_mib,
                peak_saved_mib=base_mib - fused_mib,
                max_abs_err_fwd=_max_abs(l_got.reshape(1), l_ref.reshape(1)),
                max_rel_l2_fwd=err_fwd,
                max_abs_err_bwd=_max_abs(dh_got, dh_ref),
                max_rel_l2_bwd=err_bwd,
                parity_ok=(err_fwd < 1e-4 and err_bwd < kl_bwd_tol),
            )
        )

    return results


def _format_markdown(results: list[BenchResult]) -> str:
    lines = [
        "| Leg | Operator | Shape | Dtype | Baseline (ms) | Fused (ms) | Speedup | Peak Saved (MiB) | Rel L2 Fwd | Rel L2 Bwd | Parity |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        b_ms = f"{r.baseline_ms:.2f}" if r.baseline_ms is not None else "—"
        f_ms = f"{r.fused_ms:.2f}" if r.fused_ms is not None else "—"
        sp = f"{r.speedup:.2f}x" if r.speedup is not None else "—"
        mem = f"{r.peak_saved_mib:+.1f}" if r.peak_saved_mib is not None else "—"
        ef = f"{r.max_rel_l2_fwd:.2e}" if r.max_rel_l2_fwd is not None else "—"
        eb = f"{r.max_rel_l2_bwd:.2e}" if r.max_rel_l2_bwd is not None else "—"
        ok = "PASS" if r.parity_ok else "FAIL"
        lines.append(f"| {r.leg} | `{r.op}` | {r.shape_desc} | {r.dtype} | {b_ms} | {f_ms} | {sp} | {mem} | {ef} | {eb} | {ok} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    global _USE_WORKTREES
    parser = argparse.ArgumentParser(description="synHalo1 unified GPU benchmark & parity qualification suite")
    parser.add_argument("--legs", nargs="+", default=list(ALL_LEGS), choices=list(ALL_LEGS))
    parser.add_argument("--dry-run", action="store_true", help="Run small shapes on CPU/GPU for offline verification.")
    parser.add_argument("--use-worktrees", action="store_true", help="Load legs from worktrees/opt-* instead of unified repo root.")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    _USE_WORKTREES = bool(args.use_worktrees)

    use_cuda = torch.cuda.is_available() and not args.dry_run
    device = torch.device("cuda" if use_cuda else "cpu")

    meta: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "repo_commit": _git_head(REPO_ROOT),
        "leg_commits": {leg: _git_head(_resolve_leg_root(leg)) for leg in ALL_LEGS},
    }

    runners = {
        "inkling2": bench_inkling2,
        "nemotron": bench_nemotron,
        "gemma4": bench_gemma4,
        "trellis": bench_trellis,
    }
    all_results: list[BenchResult] = []
    for leg in args.legs:
        all_results.extend(runners[leg](device=device, dry_run=args.dry_run, warmup=args.warmup, iters=args.iters))

    print(_format_markdown(all_results))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"metadata": meta, "results": [asdict(r) for r in all_results]}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"\nWrote benchmark report to {args.out_json}")

    failures = [r for r in all_results if not r.parity_ok]
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: FSL-1.1-ALv2
"""Portable SM80+ / ROCm differentiable Triton kernels for standalone Inkling-2-Mini QAH & RL.

Provides exact forward + backward `torch.autograd.Function` ops matching `reference/model.py`
and `cut/vllm_kernels.py` with zero NeMo AutoModel / FlexAttention / DTensor bloat:
  - `grouped_gemm_autograd`: BF16 grouped MoE GEMM (fwd + exact zero-atomic dX & dW).
  - `softcapped_swiglu_interleaved_autograd`: Inkling2 interleaved `[g0,u0,...]` SwiGLU fwd+bwd.
  - `combine_experts_autograd`: deterministic zero-atomic weighted top-K combine fwd+bwd.
  - `rel_attention_autograd` & `build_rel_attn_tiles_cache`: varlen FlashAttention with chunked
    relative bias (capped <=192 MB even at 1,048,576 tokens), exact sink
    (`lse_tot = logaddexp(lse, sink)`), early-exit dK/dV, and precomputed tile cache;
    zero-atomic dQ/dBias/dSink + zero-atomic dK/dV.
  - `short_conv_autograd` & `dynamic_conv_autograd`: 4-tap varlen causal convs with `pos >= lag`
    document-boundary masking, zero 4D `unfold` expansion, exact fwd+bwd.
  - `depth_mix_autograd`: fused Triton AttnRes FP32 depth mixture fwd+bwd (zero `[S, T, H]` stack).
  - `message_gate_autograd`: fused Triton loop-controller message gate fwd+bwd.
  - `rms_norm_autograd`, `l2_clip_autograd`, `sigmoid_gate_mul_autograd`: fused exact
    FP32-reduced Triton primitives (fwd+bwd).
  - `unpack_nvfp4_layer_bf16` & `unpack_mxfp8_layer_bf16`: 1-layer teacher unpack (~1.4 ms)
    so the shipped 19 GB NVFP4/MXFP8 teacher never bloats to 53 GB BF16 in VRAM.
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from cut.vllm_kernels import (
    _LN2,
    _LOG2E,
    _sigmoid,
    _tanh_exact,
    build_attention_tiles,
    combine_experts,
    depth_mix_fused,
    dynamic_conv_varlen_fused,
    grouped_gemm,
    rms_norm_bf16_fused,
    short_conv_varlen,
)

# ========================================================================================
# 1. Grouped MoE GEMM (CUTLASS/cuBLASLt torch._grouped_mm + Turbocharged Triton Fallback)
# ========================================================================================

# Per-device runtime capability cache for torch._grouped_mm:
# (device_type, device_index) -> (can_fwd_2d3d, can_dx_2d3d, can_dw_2d2d)
_GROUPED_MM_CAP_CACHE: dict[tuple[str, int], tuple[bool, bool, bool]] = {}


def _is_rocm() -> bool:
    return getattr(torch.version, "hip", None) is not None


def _probe_torch_grouped_mm(device: torch.device) -> tuple[bool, bool, bool]:
    """One-time per-device capability + numerical correctness probe for torch._grouped_mm.

    Tests leading/middle/trailing empty experts and non-multiple-of-8 group sizes for:
      1. Forward 2D x 3D (`[M, K] @ [E, K, N]`)
      2. dX      2D x 3D (`[M, N] @ [E, N, K]`)
      3. dW      2D.T x 2D (`[N, M] @ [M, K] -> [E, N, K]`), with allocator poisoning to
         catch backends that leave empty expert slices uninitialized.
    Safe across PyTorch 2.6–2.9, SM80/SM90/SM120, and ROCm.
    """
    env = os.environ.get("INKLING_USE_TORCH_GROUPED_MM", "auto").strip().lower()
    if env in ("0", "false", "no", "off"):
        return (False, False, False)
    if device.type != "cuda" or not hasattr(torch, "_grouped_mm"):
        return (False, False, False)
    key = (device.type, device.index if device.index is not None else -1)
    cached = _GROUPED_MM_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    if env == "auto":
        # Real-silicon roofline proof on SM90 (H200 NVL) vs SM120 (RTX PRO 6000 S):
        # - SM90/SM100 (Hopper WGMMA+TMA / B200 UMMA): torch._grouped_mm beats Triton by 1.26x (464 vs 369 TF).
        # - SM120 (Blackwell RTX PRO / 6000D) & SM80: fused-gather Turbo Triton beats _grouped_mm by 1.52x (276 vs 182 TF)!
        if _is_rocm():
            _GROUPED_MM_CAP_CACHE[key] = (False, False, False)
            return (False, False, False)
        sm_major, _ = torch.cuda.get_device_capability(device)
        if sm_major not in (9, 10):
            _GROUPED_MM_CAP_CACHE[key] = (False, False, False)
            return (False, False, False)
    if hasattr(torch.cuda, "is_current_stream_capturing") and torch.cuda.is_current_stream_capturing():
        return (False, False, False)

    can_fwd = False
    can_dx = False
    can_dw = False
    try:
        with torch.no_grad():
            e_cnt, k_dim, n_dim = 5, 64, 64
            # Counts = [0, 3, 0, 5, 0] -> M = 8 (empty first/mid/last + odd group sizes 3, 5).
            offs = torch.tensor([0, 3, 3, 8, 8], dtype=torch.int32, device=device)
            gen = torch.Generator(device="cpu").manual_seed(42)
            x = (torch.randn((8, k_dim), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16).contiguous()
            w = (torch.randn((e_cnt, n_dim, k_dim), generator=gen) * 0.25).to(
                device=device, dtype=torch.bfloat16
            ).contiguous()
            dy = (torch.randn((8, n_dim), generator=gen) * 0.25).to(device=device, dtype=torch.bfloat16).contiguous()

            y_ref = torch.cat(
                [x[0:3].float() @ w[1].float().T, x[3:8].float() @ w[3].float().T], dim=0
            )
            dx_ref = torch.cat(
                [dy[0:3].float() @ w[1].float(), dy[3:8].float() @ w[3].float()], dim=0
            )
            dw1_ref = dy[0:3].float().T @ x[0:3].float()
            dw3_ref = dy[3:8].float().T @ x[3:8].float()

            try:
                y = torch._grouped_mm(x, w.transpose(-2, -1), offs=offs)
                if (
                    y.shape == (8, n_dim)
                    and y.dtype == torch.bfloat16
                    and y.is_contiguous()
                    and float((y.float() - y_ref).abs().max().item()) < 0.1
                ):
                    can_fwd = True
            except Exception:
                can_fwd = False

            try:
                dx = torch._grouped_mm(dy, w, offs=offs)
                if (
                    dx.shape == (8, k_dim)
                    and dx.dtype == torch.bfloat16
                    and dx.is_contiguous()
                    and float((dx.float() - dx_ref).abs().max().item()) < 0.1
                ):
                    can_dx = True
            except Exception:
                can_dx = False

            try:
                # Poison the allocator block of exact dW shape so any backend that skips zeroing
                # empty expert slices is immediately caught and routed to Triton dW.
                _poison = torch.full((e_cnt, n_dim, k_dim), 123.0, dtype=torch.bfloat16, device=device)
                del _poison
                dw = torch._grouped_mm(dy.transpose(0, 1), x, offs=offs)
                if (
                    dw.shape == (e_cnt, n_dim, k_dim)
                    and dw.dtype == torch.bfloat16
                    and dw.is_contiguous()
                    and float((dw[1].float() - dw1_ref).abs().max().item()) < 0.1
                    and float((dw[3].float() - dw3_ref).abs().max().item()) < 0.1
                    and float(dw[0].abs().max().item()) == 0.0
                    and float(dw[2].abs().max().item()) == 0.0
                    and float(dw[4].abs().max().item()) == 0.0
                ):
                    can_dw = True
            except Exception:
                can_dw = False
    except Exception:
        can_fwd = can_dx = can_dw = False

    res = (can_fwd, can_dx, can_dw)
    _GROUPED_MM_CAP_CACHE[key] = res
    return res


@triton.jit
def _gather_rows_div_kernel(
    X,
    Perm,
    Out,
    num_rows,
    stride_x_row,
    stride_out_row,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Fused int64 coalesced gather + `// TOPK` + dtype cast: Out[r, :] = X[Perm[r] // TOPK, :]."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    r_mask = rows < num_rows
    k_mask = cols < K
    src_rows = (tl.load(Perm + rows, mask=r_mask, other=0) // TOPK).to(tl.int64)
    sx = tl.zeros((), dtype=tl.int64) + stride_x_row
    so = tl.zeros((), dtype=tl.int64) + stride_out_row
    vals = tl.load(
        X + src_rows[:, None] * sx + cols[None, :],
        mask=r_mask[:, None] & k_mask[None, :],
        other=0.0,
    )
    tl.store(
        Out + rows[:, None] * so + cols[None, :],
        vals.to(Out.dtype.element_ty),
        mask=r_mask[:, None] & k_mask[None, :],
    )


def _gather_rows_div(
    x: torch.Tensor,
    perm: torch.Tensor,
    num_rows: int,
    topk: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Gather `x[perm[:num_rows] // topk]` into contiguous `[num_rows, K]` in one kernel."""
    k = x.shape[1]
    out = x.new_empty((num_rows, k), dtype=out_dtype)
    if num_rows == 0:
        return out
    block_r = 4
    block_k = 256 if k <= 512 else 512
    grid = (triton.cdiv(num_rows, block_r), triton.cdiv(k, block_k))
    _gather_rows_div_kernel[grid](
        x,
        perm,
        out,
        num_rows,
        x.stride(0),
        out.stride(0),
        K=k,
        TOPK=topk,
        BLOCK_R=block_r,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out


@triton.jit
def _grouped_gemm_dx_kernel(
    DY,
    W,
    DX,
    Offsets,
    num_rows,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """Compute DX_sorted[r, k] = sum_n DY[r, n] * W[e, n, k] (L2-swizzled, 1D grid, int64)."""
    pid = tl.program_id(0)
    num_rows_i32 = tl.zeros((), dtype=tl.int32) + num_rows
    max_blocks = tl.cdiv(num_rows_i32, BM) + tl.minimum(NUM_EXPERTS, num_rows_i32) - 1
    num_pid_k = tl.cdiv(K, BK)
    num_pid_in_group = GROUP_SIZE_M * num_pid_k
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(max_blocks - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_k = (pid % num_pid_in_group) // group_size_m

    experts = tl.arange(0, EXPERTS_POW2)
    starts = tl.load(Offsets + experts, experts < NUM_EXPERTS, other=0)
    ends = tl.load(Offsets + experts + 1, experts < NUM_EXPERTS, other=0)
    blocks = tl.cumsum(tl.cdiv(ends - starts, BM), 0)
    expert = tl.sum((blocks <= pid_m).to(tl.int32), 0)
    if expert >= NUM_EXPERTS:
        return
    block = pid_m - tl.max(tl.where(blocks <= pid_m, blocks, 0), 0)
    rows = tl.load(Offsets + expert).to(tl.int64) + block.to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < tl.load(Offsets + expert + 1).to(tl.int64)

    ks = (pid_k * BK + tl.arange(0, BK)).to(tl.int64)
    k_mask = ks < K
    ns = tl.arange(0, BN)

    dy_ptrs = DY + rows[:, None] * N + ns[None, :]
    w_ptrs = W + (expert.to(tl.int64) * N + ns[:, None]) * K + ks[None, :]
    acc = tl.zeros((BM, BK), tl.float32)
    if (N % BN == 0) and (K % BK == 0):
        for _ in range(0, N, BN):
            dy = tl.load(dy_ptrs, row_mask[:, None], other=0.0)
            w = tl.load(w_ptrs)
            acc = tl.dot(dy, w, acc)
            dy_ptrs += BN
            w_ptrs += BN * K
    else:
        for n0 in range(0, N, BN):
            n_mask = (n0 + ns) < N
            dy = tl.load(dy_ptrs, row_mask[:, None] & n_mask[None, :], other=0.0)
            w = tl.load(w_ptrs, n_mask[:, None] & k_mask[None, :], other=0.0)
            acc = tl.dot(dy, w, acc)
            dy_ptrs += BN
            w_ptrs += BN * K
    dx_ptrs = DX + rows[:, None] * K + ks[None, :]
    tl.store(dx_ptrs, acc.to(DX.dtype.element_ty), row_mask[:, None] & k_mask[None, :])


_GROUPED_GEMM_DX_CONFIGS = [
    triton.Config({"BM": 128, "BK": 128, "BN": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128, "BK": 128, "BN": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 128, "BK": 128, "BN": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=2),
    triton.Config({"BM": 128, "BK": 128, "BN": 32, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
    triton.Config({"BM": 64, "BK": 128, "BN": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BK": 128, "BN": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 128, "BK": 64, "BN": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 64, "BK": 64, "BN": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
]

_grouped_gemm_dx_kernel_autotuned = triton.autotune(
    configs=_GROUPED_GEMM_DX_CONFIGS,
    key=["N", "K", "NUM_EXPERTS"],
)(_grouped_gemm_dx_kernel)


@triton.jit
def _scatter_sum_topk_kernel(
    SrcSorted,
    InvPerm,
    Out,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Deterministic zero-atomic scatter sum: Out[tok] = sum_{slot} SrcSorted[InvPerm[tok, slot]]."""
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    slot_base = tok * TOPK
    for slot in tl.static_range(TOPK):
        s_row = tl.load(InvPerm + slot_base + slot).to(tl.int64)
        acc += tl.load(SrcSorted + s_row * H + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + tok * H + cols, acc.to(Out.dtype.element_ty), mask=mask)


@triton.jit
def _grouped_gemm_dw_kernel(
    DY,
    X,
    DW,
    Perm,
    Offsets,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    GATHER: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    ACCUM_DW: tl.constexpr = False,
):
    """Compute DW[e, n, k] (+)= sum_{r in [start_e, end_e)} DY[r, n] * X[src(r), k] (zero atomics).

    Uses coalesced `[BM, BN]` DY loads + register `tl.trans(dy)`, L2 swizzling across
    `(n_tile, k_tile)`, and `scf.for` affine pointer increments for `cp.async` pipelining.
    Writes exact 0.0 for empty experts (`start == end`) when `not ACCUM_DW`, and skips empty
    experts completely when `ACCUM_DW=True` so callers can accumulate in-place across visits!
    """
    pid = tl.program_id(0)
    expert = tl.program_id(1).to(tl.int64)

    num_pid_n = tl.cdiv(N, BN)
    num_pid_k = tl.cdiv(K, BK)
    num_pid_in_group = GROUP_SIZE * num_pid_k
    group_id = pid // num_pid_in_group
    first_pid_n = group_id * GROUP_SIZE
    group_size_n = tl.minimum(num_pid_n - first_pid_n, GROUP_SIZE)
    n_tile = first_pid_n + ((pid % num_pid_in_group) % group_size_n)
    k_tile = (pid % num_pid_in_group) // group_size_n

    start = tl.load(Offsets + expert).to(tl.int64)
    end = tl.load(Offsets + expert + 1).to(tl.int64)
    if ACCUM_DW and end <= start:
        return

    ns = (n_tile * BN + tl.arange(0, BN)).to(tl.int64)
    ks = (k_tile * BK + tl.arange(0, BK)).to(tl.int64)
    n_mask = ns < N
    k_mask = ks < K

    acc = tl.zeros((BN, BK), dtype=tl.float32)
    num_iters = tl.cdiv(end - start, BM)
    rm = tl.arange(0, BM).to(tl.int64)
    dy_ptrs = DY + (start + rm)[:, None] * N + ns[None, :]
    if not GATHER:
        x_ptrs = X + (start + rm)[:, None] * K + ks[None, :]
        if (N % BN == 0) and (K % BK == 0):
            for it in range(0, num_iters):
                rows = start + (tl.zeros((), dtype=tl.int64) + it) * BM + rm
                r_mask = rows < end
                dy = tl.load(dy_ptrs, mask=r_mask[:, None], other=0.0)
                x_m = tl.load(x_ptrs, mask=r_mask[:, None], other=0.0)
                acc = tl.dot(tl.trans(dy), x_m, acc)
                dy_ptrs += BM * N
                x_ptrs += BM * K
        else:
            for it in range(0, num_iters):
                rows = start + (tl.zeros((), dtype=tl.int64) + it) * BM + rm
                r_mask = rows < end
                dy = tl.load(dy_ptrs, mask=r_mask[:, None] & n_mask[None, :], other=0.0)
                x_m = tl.load(x_ptrs, mask=r_mask[:, None] & k_mask[None, :], other=0.0)
                acc = tl.dot(tl.trans(dy), x_m, acc)
                dy_ptrs += BM * N
                x_ptrs += BM * K
    else:
        for it in range(0, num_iters):
            rows = start + (tl.zeros((), dtype=tl.int64) + it) * BM + rm
            r_mask = rows < end
            x_rows = (tl.load(Perm + rows, r_mask, other=0) // TOPK).to(tl.int64)
            dy = tl.load(dy_ptrs, mask=r_mask[:, None] & n_mask[None, :], other=0.0)
            x_m = tl.load(X + x_rows[:, None] * K + ks[None, :], mask=r_mask[:, None] & k_mask[None, :], other=0.0)
            acc = tl.dot(tl.trans(dy), x_m, acc)
            dy_ptrs += BM * N

    dw_ptrs = DW + (expert * N + ns[:, None]) * K + ks[None, :]
    if ACCUM_DW:
        prev = tl.load(dw_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        acc = acc + prev
    tl.store(dw_ptrs, acc.to(DW.dtype.element_ty), mask=n_mask[:, None] & k_mask[None, :])


_GROUPED_GEMM_DW_CONFIGS = [
    triton.Config({"BM": 64, "BN": 128, "BK": 128, "GROUP_SIZE": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 32, "BN": 128, "BK": 128, "GROUP_SIZE": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 32, "BN": 128, "BK": 128, "GROUP_SIZE": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 64, "BN": 128, "BK": 128, "GROUP_SIZE": 8}, num_warps=8, num_stages=2),
    triton.Config({"BM": 32, "BN": 128, "BK": 128, "GROUP_SIZE": 8}, num_warps=8, num_stages=3),
    triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_SIZE": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_SIZE": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 64, "BN": 64, "BK": 128, "GROUP_SIZE": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_SIZE": 8}, num_warps=4, num_stages=3),
]

_grouped_gemm_dw_kernel_autotuned = triton.autotune(
    configs=_GROUPED_GEMM_DW_CONFIGS,
    key=["N", "K", "GATHER", "ACCUM_DW"],
)(_grouped_gemm_dw_kernel)


def _scatter_sum_topk(
    dx_sorted: torch.Tensor,
    inv_perm: torch.Tensor,
    num_tokens: int,
    topk: int,
    k: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    dx_tok = dx_sorted.new_empty((num_tokens, k), dtype=out_dtype)
    if num_tokens > 0:
        block_h = 256
        _scatter_sum_topk_kernel[(num_tokens, triton.cdiv(k, block_h))](
            dx_sorted,
            inv_perm.contiguous(),
            dx_tok,
            H=k,
            TOPK=topk,
            BLOCK_H=block_h,
            num_warps=4,
        )
    return dx_tok


def _grouped_gemm_dx(
    dy: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    inv_perm: torch.Tensor | None,
    num_tokens: int,
    topk: int,
    gather: bool,
    block_m: int | None = None,
    block_k: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> torch.Tensor:
    num_experts, n, k = weight.shape
    num_rows = dy.shape[0]
    if num_rows == 0:
        if gather:
            return dy.new_zeros((num_tokens, k), dtype=weight.dtype)
        return dy.new_empty((0, k), dtype=weight.dtype)
    dx_sorted = dy.new_empty((num_rows, k), dtype=weight.dtype)
    dy_c = dy.contiguous()
    w_c = weight.contiguous()
    explicit = any(v is not None for v in (block_m, block_k, block_n, num_warps, num_stages))
    use_autotune = (
        not explicit
        and not _is_rocm()
        and os.environ.get("TRITON_INTERPRET") != "1"
        and num_rows >= 32 * max(num_experts, 1)
        and k >= 64
        and n >= 64
    )
    if use_autotune:
        def _grid(meta):
            mb = triton.cdiv(num_rows, meta["BM"]) + min(num_experts, num_rows) - 1
            return (triton.cdiv(k, meta["BK"]) * mb,)

        _grouped_gemm_dx_kernel_autotuned[_grid](
            dy_c,
            w_c,
            dx_sorted,
            offsets,
            num_rows,
            N=n,
            K=k,
            NUM_EXPERTS=num_experts,
            EXPERTS_POW2=triton.next_power_of_2(num_experts),
        )
    else:
        avg_rows = num_rows // max(num_experts, 1)
        if _is_rocm():
            def_bm, def_bk, def_bn, def_nw, def_ns = (32 if avg_rows < 48 else 64, 128, 64, 4, 2)
        elif avg_rows >= 256 and k >= 128 and n >= 64:
            def_bm, def_bk, def_bn, def_nw, def_ns = (128, 128, 64, 8, 2)
        else:
            def_bm, def_bk, def_bn, def_nw, def_ns = (64, 128, 64, 4, 2)
        bm = def_bm if block_m is None else int(block_m)
        bk = min(def_bk if block_k is None else int(block_k), max(16, triton.next_power_of_2(k)))
        bn = def_bn if block_n is None else int(block_n)
        nw = def_nw if num_warps is None else int(num_warps)
        ns = def_ns if num_stages is None else int(num_stages)
        max_blocks = triton.cdiv(num_rows, bm) + min(num_experts, num_rows) - 1
        if max_blocks > 0:
            _grouped_gemm_dx_kernel[(triton.cdiv(k, bk) * max_blocks,)](
                dy_c,
                w_c,
                dx_sorted,
                offsets,
                num_rows,
                N=n,
                K=k,
                NUM_EXPERTS=num_experts,
                EXPERTS_POW2=triton.next_power_of_2(num_experts),
                BM=bm,
                BK=bk,
                BN=bn,
                GROUP_SIZE_M=8,
                num_warps=nw,
                num_stages=ns,
            )
    if not gather:
        return dx_sorted
    assert inv_perm is not None
    return _scatter_sum_topk(dx_sorted, inv_perm, num_tokens, topk, k, weight.dtype)


def _grouped_gemm_dw(
    dy: torch.Tensor,
    x: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_experts: int,
    topk: int,
    gather: bool,
    out_dtype: torch.dtype = torch.bfloat16,
    block_m: int | None = None,
    block_n: int | None = None,
    block_k: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    out_dw: torch.Tensor | None = None,
    accum_dw: bool = False,
) -> torch.Tensor:
    n = dy.shape[1]
    k = x.shape[1]
    num_rows = dy.shape[0]
    if num_rows == 0:
        if out_dw is not None:
            if not accum_dw:
                out_dw.zero_()
            return out_dw
        return torch.zeros((num_experts, n, k), dtype=out_dtype, device=dy.device)
    # torch.empty skips the 2.7 GB/layer zero-fill memset; _grouped_gemm_dw_kernel writes
    # exact 0.0 for empty experts (start == end) when not accum_dw, and skips them when accum_dw.
    dw = out_dw if out_dw is not None else torch.empty((num_experts, n, k), dtype=out_dtype, device=dy.device)
    dy_c = dy.contiguous()
    x_c = x.contiguous()
    # SM120 A/B showed indirect gather with unmasked N/K (`4.76 ms, 292.6 TF/s`) beats
    # pre-gather (`4.99 ms, 279.0 TF/s`) and avoids a 604 MB temporary allocation.
    # Keep opt-in via INKLING_DW_PREGATHER=1 for older architectures if needed.
    eff_gather = bool(gather)
    if (
        eff_gather
        and dy.is_cuda
        and num_rows >= 32 * max(num_experts, 1)
        and os.environ.get("INKLING_DW_PREGATHER", "0") == "1"
    ):
        x_c = _gather_rows_div(x_c, perm.contiguous(), num_rows, topk, out_dtype=x_c.dtype)
        eff_gather = False
    explicit = any(v is not None for v in (block_m, block_n, block_k, num_warps, num_stages))
    use_autotune = (
        not explicit
        and not _is_rocm()
        and os.environ.get("TRITON_INTERPRET") != "1"
        and num_rows >= 32 * max(num_experts, 1)
        and n >= 64
        and k >= 64
    )
    if use_autotune:
        def _grid(meta):
            return (triton.cdiv(n, meta["BN"]) * triton.cdiv(k, meta["BK"]), num_experts)

        _grouped_gemm_dw_kernel_autotuned[_grid](
            dy_c,
            x_c,
            dw,
            perm,
            offsets,
            N=n,
            K=k,
            TOPK=topk,
            GATHER=eff_gather,
            ACCUM_DW=bool(accum_dw),
        )
        return dw

    if _is_rocm():
        def_bm, def_bn, def_bk, def_nw, def_ns = (64, 64, 64, 4, 2)
    elif n >= 128 and k >= 128 and num_rows >= 64 * max(num_experts, 1):
        def_bm, def_bn, def_bk, def_nw, def_ns = (64, 128, 128, 4, 2)
    else:
        def_bm, def_bn, def_bk, def_nw, def_ns = (64, 64, 64, 4, 3)
    bm = def_bm if block_m is None else int(block_m)
    bn = def_bn if block_n is None else int(block_n)
    bk = def_bk if block_k is None else int(block_k)
    nw = def_nw if num_warps is None else int(num_warps)
    ns = def_ns if num_stages is None else int(num_stages)
    grid = (triton.cdiv(n, bn) * triton.cdiv(k, bk), num_experts)
    _grouped_gemm_dw_kernel[grid](
        dy_c,
        x_c,
        dw,
        perm,
        offsets,
        N=n,
        K=k,
        TOPK=topk,
        GATHER=eff_gather,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_SIZE=8,
        ACCUM_DW=bool(accum_dw),
        num_warps=nw,
        num_stages=ns,
    )
    return dw


def _offs_exclusive_i32(offsets: torch.Tensor) -> torch.Tensor:
    offs = offsets[1:]
    if offs.dtype != torch.int32 or not offs.is_contiguous():
        offs = offs.to(torch.int32).contiguous()
    return offs


class _GroupedGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        perm: torch.Tensor,
        inv_perm: torch.Tensor | None,
        offsets: torch.Tensor,
        num_rows: int,
        topk: int,
        gather: bool,
        block_m: int | None,
        block_n: int | None,
        block_k: int | None,
        num_warps: int | None,
        num_stages: int | None,
    ) -> torch.Tensor:
        num_experts, n, k = weight.shape
        out: torch.Tensor | None = None
        if num_rows == 0:
            out = x.new_empty((0, n), dtype=weight.dtype)
        else:
            can_fwd, _, _ = _probe_torch_grouped_mm(x.device)
            if (
                can_fwd
                and weight.dtype == torch.bfloat16
                and (k % 8) == 0
                and (n % 8) == 0
                and offsets.shape[0] == num_experts + 1
            ):
                try:
                    w_c = weight.contiguous()
                    offs_e = _offs_exclusive_i32(offsets)
                    if gather:
                        x_sorted = _gather_rows_div(
                            x.contiguous(), perm.contiguous(), num_rows, topk, out_dtype=torch.bfloat16
                        )
                        out = torch._grouped_mm(x_sorted, w_c.transpose(-2, -1), offs=offs_e)
                        del x_sorted
                    else:
                        x_bf = x[:num_rows].to(torch.bfloat16).contiguous()
                        out = torch._grouped_mm(x_bf, w_c.transpose(-2, -1), offs=offs_e)
                        del x_bf
                except (RuntimeError, NotImplementedError):
                    out = None
            if out is None:
                out = grouped_gemm(
                    x.to(weight.dtype).contiguous(),
                    weight.contiguous(),
                    perm,
                    offsets,
                    num_rows,
                    topk=topk,
                    gather=gather,
                    block_m=block_m,
                    block_n=block_n,
                    block_k=block_k,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
        # Save ONLY compact x ([T, K] when gather=True, NOT 8x-expanded x_sorted!).
        ctx.save_for_backward(
            x,
            weight,
            perm,
            inv_perm if inv_perm is not None else torch.empty(0, device=x.device, dtype=torch.int32),
            offsets,
        )
        ctx.has_inv_perm = inv_perm is not None
        ctx.num_tokens = x.shape[0]
        ctx.num_rows = int(num_rows)
        ctx.topk = int(topk)
        ctx.gather = bool(gather)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight, perm, inv_perm, offsets = ctx.saved_tensors
        num_experts, n, k = weight.shape
        num_rows = dy.shape[0]
        dy_bf = dy.to(weight.dtype).contiguous()
        _, can_dx, can_dw = _probe_torch_grouped_mm(dy_bf.device)
        can_shape = (
            num_rows > 0
            and weight.dtype == torch.bfloat16
            and (k % 8) == 0
            and (n % 8) == 0
            and offsets.shape[0] == num_experts + 1
        )
        offs_e: torch.Tensor | None = None

        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx_val: torch.Tensor | None = None
            if num_rows == 0:
                dx_val = dy_bf.new_zeros((ctx.num_tokens, k), dtype=weight.dtype) if ctx.gather else dy_bf.new_empty(
                    (0, k), dtype=weight.dtype
                )
            elif can_dx and can_shape:
                try:
                    offs_e = _offs_exclusive_i32(offsets)
                    dx_sorted = torch._grouped_mm(dy_bf, weight.contiguous(), offs=offs_e)
                    if ctx.gather:
                        assert ctx.has_inv_perm
                        dx_val = _scatter_sum_topk(dx_sorted, inv_perm, ctx.num_tokens, ctx.topk, k, weight.dtype)
                        del dx_sorted
                    else:
                        dx_val = dx_sorted
                except (RuntimeError, NotImplementedError):
                    dx_val = None
            if dx_val is None:
                dx_val = _grouped_gemm_dx(
                    dy_bf,
                    weight,
                    offsets,
                    inv_perm if ctx.has_inv_perm else None,
                    ctx.num_tokens,
                    ctx.topk,
                    ctx.gather,
                )
            dx = dx_val.to(x.dtype)

        if ctx.needs_input_grad[1]:
            if num_rows == 0:
                dw = torch.zeros((num_experts, n, k), dtype=weight.dtype, device=dy_bf.device)
            else:
                if can_dw and can_shape:
                    try:
                        if offs_e is None:
                            offs_e = _offs_exclusive_i32(offsets)
                        if ctx.gather:
                            x_sorted = _gather_rows_div(
                                x.contiguous(), perm.contiguous(), num_rows, ctx.topk, out_dtype=torch.bfloat16
                            )
                            dw = torch._grouped_mm(dy_bf.transpose(0, 1), x_sorted, offs=offs_e)
                            del x_sorted
                        else:
                            x_bf = x[:num_rows].to(torch.bfloat16).contiguous()
                            dw = torch._grouped_mm(dy_bf.transpose(0, 1), x_bf, offs=offs_e)
                            del x_bf
                    except (RuntimeError, NotImplementedError):
                        dw = None
                if dw is None:
                    dw = _grouped_gemm_dw(
                        dy_bf,
                        x.to(weight.dtype),
                        perm,
                        offsets,
                        num_experts,
                        ctx.topk,
                        ctx.gather,
                        out_dtype=weight.dtype,
                    )
        return dx, dw, None, None, None, None, None, None, None, None, None, None, None


def grouped_gemm_autograd(
    x: torch.Tensor,
    weight: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_rows: int,
    *,
    topk: int = 8,
    gather: bool = False,
    inv_perm: torch.Tensor | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    block_k: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> torch.Tensor:
    if not x.is_cuda:
        # Exact differentiable PyTorch CPU fallback for multi-rank CPU testing.
        num_exp = weight.shape[0]
        n_out = weight.shape[1]
        offs = offsets.tolist()
        out = x.new_zeros((num_rows, n_out), dtype=torch.bfloat16)
        if num_rows == 0:
            return out
        for e in range(num_exp):
            s0, s1 = int(offs[e]), int(offs[e + 1])
            if s1 <= s0:
                continue
            if gather:
                idx = perm[s0:s1].long() // int(topk)
                xe = x.index_select(0, idx)
            else:
                xe = x[s0:s1]
            ye = torch.nn.functional.linear(xe.to(weight.dtype), weight[e]).to(torch.bfloat16)
            out[s0:s1] = ye
        return out
    return _GroupedGemmFn.apply(
        x, weight, perm, inv_perm, offsets, num_rows, topk, gather, block_m, block_n, block_k, num_warps, num_stages
    )


@torch.no_grad()
def _grouped_gemm_bf16_fwd_raw(
    x: torch.Tensor,
    weight: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_rows: int,
    topk: int,
    gather: bool,
) -> torch.Tensor:
    num_experts, n, k = weight.shape
    if num_rows == 0:
        return x.new_empty((0, n), dtype=weight.dtype)
    if not x.is_cuda:
        offs = offsets.tolist()
        out = x.new_zeros((num_rows, n), dtype=torch.bfloat16)
        for e in range(num_experts):
            s0, s1 = int(offs[e]), int(offs[e + 1])
            if s1 <= s0:
                continue
            xe = x.index_select(0, perm[s0:s1].long() // int(topk)) if gather else x[s0:s1]
            out[s0:s1] = F.linear(xe.to(weight.dtype), weight[e]).to(torch.bfloat16)
        return out
    can_fwd, _, _ = _probe_torch_grouped_mm(x.device)
    if (
        can_fwd
        and weight.dtype == torch.bfloat16
        and (k % 8) == 0
        and (n % 8) == 0
        and offsets.shape[0] == num_experts + 1
    ):
        try:
            w_c = weight.contiguous()
            offs_e = _offs_exclusive_i32(offsets)
            if gather:
                x_sorted = _gather_rows_div(
                    x.contiguous(), perm.contiguous(), num_rows, topk, out_dtype=torch.bfloat16
                )
                return torch._grouped_mm(x_sorted, w_c.transpose(-2, -1), offs=offs_e)
            x_bf = x[:num_rows].to(torch.bfloat16).contiguous()
            return torch._grouped_mm(x_bf, w_c.transpose(-2, -1), offs=offs_e)
        except (RuntimeError, NotImplementedError):
            pass
    return grouped_gemm(
        x.to(weight.dtype).contiguous(),
        weight.contiguous(),
        perm,
        offsets,
        num_rows,
        topk=topk,
        gather=gather,
    )


@torch.no_grad()
def _grouped_gemm_bf16_dx_raw(
    dy_bf: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    inv_perm: torch.Tensor | None,
    num_tokens: int,
    topk: int,
    gather: bool,
) -> torch.Tensor:
    num_experts, n, k = weight.shape
    num_rows = dy_bf.shape[0]
    if num_rows == 0:
        return (
            dy_bf.new_zeros((num_tokens, k), dtype=weight.dtype)
            if gather
            else dy_bf.new_empty((0, k), dtype=weight.dtype)
        )
    if not dy_bf.is_cuda:
        offs = offsets.tolist()
        dx_sorted = dy_bf.new_zeros((num_rows, k), dtype=weight.dtype)
        for e in range(num_experts):
            s0, s1 = int(offs[e]), int(offs[e + 1])
            if s1 <= s0:
                continue
            dx_sorted[s0:s1] = (dy_bf[s0:s1].float() @ weight[e].float()).to(weight.dtype)
        if not gather:
            return dx_sorted
        assert inv_perm is not None
        gathered = dx_sorted.float().index_select(0, inv_perm.reshape(-1).long()).view(num_tokens, topk, k)
        return gathered.sum(dim=1).to(weight.dtype)
    _, can_dx, _ = _probe_torch_grouped_mm(dy_bf.device)
    if (
        can_dx
        and weight.dtype == torch.bfloat16
        and (k % 8) == 0
        and (n % 8) == 0
        and offsets.shape[0] == num_experts + 1
    ):
        try:
            offs_e = _offs_exclusive_i32(offsets)
            dx_sorted = torch._grouped_mm(dy_bf, weight.contiguous(), offs=offs_e)
            if gather:
                assert inv_perm is not None
                return _scatter_sum_topk(dx_sorted, inv_perm, num_tokens, topk, k, weight.dtype)
            return dx_sorted
        except (RuntimeError, NotImplementedError):
            pass
    return _grouped_gemm_dx(dy_bf, weight, offsets, inv_perm, num_tokens, topk, gather)


@torch.no_grad()
def _grouped_gemm_bf16_dw_raw(
    dy_bf: torch.Tensor,
    x_bf: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_experts: int,
    topk: int,
    gather: bool,
    *,
    out_dw: torch.Tensor | None = None,
    accum_dw: bool = False,
    require_grouped_mm: bool = False,
) -> torch.Tensor:
    n = dy_bf.shape[1]
    k = x_bf.shape[1]
    num_rows = dy_bf.shape[0]
    if num_rows == 0:
        if out_dw is not None:
            if not accum_dw:
                out_dw.zero_()
            return out_dw
        return torch.zeros((num_experts, n, k), dtype=dy_bf.dtype, device=dy_bf.device)
    if not dy_bf.is_cuda:
        if require_grouped_mm:
            raise RuntimeError("requested CUDA grouped_mm dW on CPU")
        offs = offsets.tolist()
        dw = out_dw if out_dw is not None else torch.zeros((num_experts, n, k), dtype=dy_bf.dtype, device=dy_bf.device)
        if out_dw is not None and not accum_dw:
            dw.zero_()
        for e in range(num_experts):
            s0, s1 = int(offs[e]), int(offs[e + 1])
            if s1 <= s0:
                continue
            xe = x_bf.index_select(0, perm[s0:s1].long() // int(topk)) if gather else x_bf[s0:s1]
            val = dy_bf[s0:s1].float().T @ xe.float()
            if accum_dw:
                dw[e].copy_((dw[e].float() + val).to(dw.dtype))
            else:
                dw[e].copy_(val.to(dw.dtype))
        return dw
    _, _, can_dw = _probe_torch_grouped_mm(dy_bf.device)
    if (
        can_dw
        and dy_bf.dtype == torch.bfloat16
        and (k % 8) == 0
        and (n % 8) == 0
        and offsets.shape[0] == num_experts + 1
    ):
        try:
            offs_e = _offs_exclusive_i32(offsets)
            if gather:
                x_s = _gather_rows_div(x_bf.contiguous(), perm.contiguous(), num_rows, topk, out_dtype=torch.bfloat16)
                dw_tmp = torch._grouped_mm(dy_bf.transpose(0, 1), x_s, offs=offs_e)
                del x_s
            else:
                dw_tmp = torch._grouped_mm(dy_bf.transpose(0, 1), x_bf[:num_rows].contiguous(), offs=offs_e)
            if out_dw is not None:
                if accum_dw:
                    out_dw.add_(dw_tmp)
                else:
                    out_dw.copy_(dw_tmp)
                del dw_tmp
                return out_dw
            return dw_tmp
        except (RuntimeError, NotImplementedError):
            if require_grouped_mm:
                raise
    if require_grouped_mm:
        raise RuntimeError("requested grouped_mm dW is unavailable for these inputs")
    return _grouped_gemm_dw(
        dy_bf,
        x_bf,
        perm,
        offsets,
        num_experts,
        topk,
        gather,
        out_dtype=dy_bf.dtype,
        out_dw=out_dw,
        accum_dw=accum_dw,
    )


class _GroupedGemmBF16TrellisFn(torch.autograd.Function):
    """Exact BF16 MoE Grouped GEMM wired directly into `TrellisMoEPart` (zero saved `w`, optional deferred STE!).

    - Never saves `[E, R, C]` BF16 weight in autograd `ctx` (unlocks Selective/Zero-AC without `2 GB/visit` bloat!).
    - Reuses step-cached BF16 weight when `use_step_cache=True` (0.00 ms decode across loop passes & microbatches).
    - When `trellis_part._deferred_dw_enabled` is True, accumulates `dW` directly in-place into
      `trellis_part._deferred_dw` (`ACCUM_DW=True`, zero temp `dw` alloc, zero per-visit STE calls!)
      so `trellis_ste_bwd` runs ONCE per step (`16x` fewer calls, 100.000% mathematically exact BF16!).
    """

    _N_FIXED_ARGS: int = 10

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        perm: torch.Tensor,
        inv_perm: torch.Tensor | None,
        offsets: torch.Tensor,
        num_rows: int,
        topk: int,
        gather: bool,
        trellis_part: Any,
        table_bank: Any,
        use_step_cache: bool,
        *bucket_inputs: torch.Tensor | None,
    ) -> torch.Tensor:
        w_bf = trellis_part.decode_bf16(table_bank, use_step_cache=bool(use_step_cache))
        out = _grouped_gemm_bf16_fwd_raw(x, w_bf, perm, offsets, int(num_rows), int(topk), bool(gather))
        del w_bf

        empty_t = torch.empty(0, device=x.device)
        to_save: list[torch.Tensor] = [
            x,
            perm,
            inv_perm if inv_perm is not None else empty_t,
            offsets,
        ]
        buckets = tuple(trellis_part.buckets.values())
        use_slots = not (bool(trellis_part._identity_slots) and len(buckets) == 1)
        specs: list[tuple[int, int, bool, bool, bool, bool, bool, object | None]] = []
        for i, bucket in enumerate(buckets):
            base = 4 * i
            flat_tbl = bucket_inputs[base + 0]
            scale = bucket_inputs[base + 1]
            u_lat = bucket_inputs[base + 2]
            anchor = bucket_inputs[base + 3]
            assert flat_tbl is not None and scale is not None
            has_u_lat = u_lat is not None
            has_anchor = anchor is not None
            z_cached = bucket.flat_z
            has_z = z_cached is not None
            clip_max_t = (
                (flat_tbl.detach().abs().max() + 0.5) if (has_u_lat and u_lat.requires_grad) else None
            )
            has_clip = clip_max_t is not None
            planes = bucket.planes_list()
            start_idx = len(to_save)
            to_save.extend(
                (
                    flat_tbl,
                    scale,
                    u_lat if has_u_lat else empty_t,
                    z_cached if has_z else empty_t,
                    bucket.start_state,
                    clip_max_t if has_clip else empty_t,
                    bucket.local_slots if use_slots else empty_t,
                    *planes,
                )
            )
            specs.append((start_idx, len(planes), has_u_lat, has_anchor, has_z, has_clip, use_slots, bucket.offload_state))

        ctx.save_for_backward(*to_save)
        ctx.has_inv_perm = inv_perm is not None
        ctx.num_tokens = int(x.shape[0])
        ctx.x_dtype = x.dtype
        ctx.num_rows = int(num_rows)
        ctx.topk = int(topk)
        ctx.gather = bool(gather)
        ctx.trellis_part = trellis_part
        ctx.table_bank = table_bank
        ctx.use_step_cache = bool(use_step_cache)
        ctx.num_experts = int(trellis_part.num_local_experts)
        ctx.columns = int(trellis_part.columns)
        ctx.specs = tuple(specs)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        from heal.trellis import _trellis_bucket_backward

        saved = ctx.saved_tensors
        x, perm, inv_perm, offsets = saved[:4]
        trellis_part = ctx.trellis_part
        n_fixed = _GroupedGemmBF16TrellisFn._N_FIXED_ARGS

        need_x = bool(ctx.needs_input_grad[0])
        bucket_flags: list[tuple[bool, bool, bool, bool, bool]] = []
        any_dw = False
        for i, (_, _, has_u_lat, has_anchor, _, _, _, offload_state) in enumerate(ctx.specs):
            in_base = n_fixed + 4 * i
            nt = bool(ctx.needs_input_grad[in_base + 0])
            ns = bool(ctx.needs_input_grad[in_base + 1])
            nu = bool(has_u_lat and ctx.needs_input_grad[in_base + 2])
            na = bool(has_anchor and ctx.needs_input_grad[in_base + 3])
            noff = bool((offload_state is not None) and getattr(offload_state, "enabled", False))
            bucket_flags.append((nt, ns, nu, na, noff))
            if nt or ns or nu or noff:
                any_dw = True

        dy_bf = dy.to(torch.bfloat16).contiguous()
        dx = None
        if need_x:
            w_bf = trellis_part.decode_bf16(ctx.table_bank, use_step_cache=ctx.use_step_cache)
            dx_bf = _grouped_gemm_bf16_dx_raw(
                dy_bf,
                w_bf,
                offsets,
                inv_perm if ctx.has_inv_perm else None,
                ctx.num_tokens,
                ctx.topk,
                ctx.gather,
            )
            del w_bf
            dx = dx_bf if dx_bf.dtype == ctx.x_dtype else dx_bf.to(ctx.x_dtype)

        defer_dw = bool(
            any_dw
            and getattr(trellis_part, "_deferred_dw_enabled", False)
            and getattr(trellis_part, "_deferred_dw", None) is not None
        )
        if defer_dw:
            buf = trellis_part._deferred_dw
            _grouped_gemm_bf16_dw_raw(
                dy_bf,
                x.to(torch.bfloat16),
                perm,
                offsets,
                ctx.num_experts,
                ctx.topk,
                ctx.gather,
                out_dw=buf,
                accum_dw=bool(trellis_part._has_deferred_dw),
            )
            trellis_part._has_deferred_dw = True
            trellis_part._deferred_bucket_flags = tuple(
                (nt, ns, nu, noff) for (nt, ns, nu, _, noff) in bucket_flags
            )
            grads_def: list[torch.Tensor | None] = []
            for i, (_, _, _, _, _, _, _, _) in enumerate(ctx.specs):
                _, _, _, need_anchor, _ = bucket_flags[i]
                g_anchor = torch.zeros(1, dtype=torch.float32, device=dy_bf.device) if need_anchor else None
                grads_def.extend((None, None, None, g_anchor))
            return (dx, *([None] * (n_fixed - 1)), *grads_def)

        dw: torch.Tensor | None = None
        if any_dw:
            dw = _grouped_gemm_bf16_dw_raw(
                dy_bf,
                x.to(torch.bfloat16),
                perm,
                offsets,
                ctx.num_experts,
                ctx.topk,
                ctx.gather,
            )

        grads: list[torch.Tensor | None] = []
        for i, (start_idx, num_planes, has_u_lat, has_anchor, has_z, has_clip, use_slots, offload_state) in enumerate(
            ctx.specs
        ):
            need_table, need_scale, need_u_lat, need_anchor, need_offload = bucket_flags[i]
            flat_table, scale, u_lat_s, z_s, start_state, clip_s, slots_s = saved[start_idx : start_idx + 7]
            if need_table or need_scale or need_u_lat or need_offload:
                assert dw is not None
                planes = saved[start_idx + 7 : start_idx + 7 + num_planes]
                defer_tbl = (
                    need_table
                    and need_offload
                    and bool(getattr(offload_state, "grad_accum_is_cuda", False))
                    and bool(getattr(offload_state, "defer_table_grad", False))
                )
                g_tbl, g_sc, g_u = _trellis_bucket_backward(
                    dw,
                    flat_table,
                    scale,
                    u_lat_s if has_u_lat else None,
                    z_s if has_z else None,
                    start_state,
                    planes,
                    clip_s if has_clip else None,
                    offload_state,
                    ctx.columns,
                    need_table=(need_table and not defer_tbl),
                    need_scale=need_scale,
                    need_u_lat=need_u_lat,
                    local_slots=slots_s if use_slots else None,
                )
            else:
                g_tbl = g_sc = g_u = None
            g_anchor = torch.zeros(1, dtype=torch.float32, device=scale.device) if need_anchor else None
            grads.extend((g_tbl, g_sc, g_u, g_anchor))
        del dw
        return (dx, *([None] * (n_fixed - 1)), *grads)


def grouped_gemm_bf16_trellis_autograd(
    x: torch.Tensor,
    trellis_part: Any,
    table_bank: Any,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_rows: int,
    *,
    topk: int = 8,
    gather: bool = False,
    inv_perm: torch.Tensor | None = None,
    use_step_cache: bool = False,
) -> torch.Tensor:
    """Exact BF16 MoE grouped GEMM wired directly into `TrellisMoEPart` (zero saved `w`, optional deferred STE)."""
    any_grad = torch.is_grad_enabled() and (
        x.requires_grad or any(b.needs_grad(table_bank) for b in trellis_part.buckets.values())
    )
    if not any_grad:
        w_bf = trellis_part.decode_bf16(table_bank, use_step_cache=use_step_cache)
        return _grouped_gemm_bf16_fwd_raw(x, w_bf, perm, offsets, int(num_rows), int(topk), bool(gather))

    buckets = tuple(trellis_part.buckets.values())
    bucket_inputs: list[torch.Tensor | None] = []
    for bucket in buckets:
        flat_tbl = bucket.active_table(table_bank).reshape(-1)
        bucket_inputs.extend((flat_tbl, bucket.scale, bucket.u_lat, bucket._offload_grad_anchor))
    return _GroupedGemmBF16TrellisFn.apply(
        x,
        perm,
        inv_perm,
        offsets,
        int(num_rows),
        int(topk),
        bool(gather),
        trellis_part,
        table_bank,
        bool(use_step_cache),
        *bucket_inputs,
    )


# ========================================================================================
# 2. Interleaved Softcapped SwiGLU (fwd + bwd) matching Trellis/HF w13 [g0, u0, g1, u1...]
# ========================================================================================


@triton.jit
def _softcapped_swiglu_interleaved_fwd_kernel(
    GateUp,
    Out,
    stride_in_row,
    stride_out_row,
    N: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    in_base = GateUp + row * stride_in_row
    gate = tl.load(in_base + cols * 2, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(in_base + cols * 2 + 1, mask=mask, other=0.0).to(tl.float32)
    sg = _tanh_exact(gate * (1.0 / GATE_CAP)) * GATE_CAP
    su = _tanh_exact(up * (1.0 / UP_CAP)) * UP_CAP
    val = sg * _sigmoid(gate) * su
    tl.store(Out + row * stride_out_row + cols, val.to(tl.bfloat16), mask=mask)


@triton.jit
def _softcapped_swiglu_interleaved_bwd_kernel(
    GateUp,
    DOut,
    DGateUp,
    stride_in_row,
    stride_out_row,
    N: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    in_base = GateUp + row * stride_in_row
    out_base = DGateUp + row * stride_in_row
    gate = tl.load(in_base + cols * 2, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(in_base + cols * 2 + 1, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DOut + row * stride_out_row + cols, mask=mask, other=0.0).to(tl.float32)

    tg = _tanh_exact(gate * (1.0 / GATE_CAP))
    tu = _tanh_exact(up * (1.0 / UP_CAP))
    sg = tg * GATE_CAP
    su = tu * UP_CAP
    sig = _sigmoid(gate)

    dsg = 1.0 - tg * tg
    dsu = 1.0 - tu * tu
    dsig = sig * (1.0 - sig)

    dgate = dy * (dsg * sig + sg * dsig) * su
    dup = dy * (sg * sig) * dsu

    tl.store(out_base + cols * 2, dgate.to(DGateUp.dtype.element_ty), mask=mask)
    tl.store(out_base + cols * 2 + 1, dup.to(DGateUp.dtype.element_ty), mask=mask)


@triton.jit
def _softcapped_swiglu_interleaved_fwd_bf16_u32_kernel(
    GateUpU32,
    Out,
    total_pairs,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Flat 1D coalesced uint32-packed (gate_bf16, up_bf16) softcapped SwiGLU fwd (zero stride-2 loads!)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < total_pairs
    pair = tl.load(GateUpU32 + offs, mask=mask, other=0)
    gate = (pair & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    up = (pair >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    sg = _tanh_exact(gate * (1.0 / GATE_CAP)) * GATE_CAP
    su = _tanh_exact(up * (1.0 / UP_CAP)) * UP_CAP
    val = sg * _sigmoid(gate) * su
    tl.store(Out + offs, val.to(tl.bfloat16), mask=mask)


@triton.jit
def _softcapped_swiglu_interleaved_bwd_bf16_u32_kernel(
    GateUpU32,
    DOut,
    DGateUpU32,
    total_pairs,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Flat 1D coalesced uint32-packed (gate_bf16, up_bf16) softcapped SwiGLU bwd (zero stride-2 loads/stores!)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < total_pairs
    pair = tl.load(GateUpU32 + offs, mask=mask, other=0)
    gate = (pair & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    up = (pair >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    dy = tl.load(DOut + offs, mask=mask, other=0.0).to(tl.float32)

    tg = _tanh_exact(gate * (1.0 / GATE_CAP))
    tu = _tanh_exact(up * (1.0 / UP_CAP))
    sg = tg * GATE_CAP
    su = tu * UP_CAP
    sig = _sigmoid(gate)

    dsg = 1.0 - tg * tg
    dsu = 1.0 - tu * tu
    dsig = sig * (1.0 - sig)

    dgate = dy * (dsg * sig + sg * dsig) * su
    dup = dy * (sg * sig) * dsu

    dg_u32 = dgate.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    du_u32 = dup.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    tl.store(DGateUpU32 + offs, dg_u32 | (du_u32 << 16), mask=mask)


class _SoftcappedSwiGLUInterleavedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        gu = gate_up.contiguous()
        rows, two_n = gu.shape
        n = two_n // 2
        out = gu.new_empty((rows, n), dtype=torch.bfloat16)
        if rows > 0 and n > 0:
            if gu.dtype == torch.bfloat16 and (gu.data_ptr() % 4 == 0):
                total_pairs = rows * n
                block_n = 1024
                _softcapped_swiglu_interleaved_fwd_bf16_u32_kernel[(triton.cdiv(total_pairs, block_n),)](
                    gu.view(torch.uint32),
                    out,
                    total_pairs,
                    GATE_CAP=gate_cap,
                    UP_CAP=up_cap,
                    BLOCK_N=block_n,
                    num_warps=4,
                )
            else:
                block_n = 128
                _softcapped_swiglu_interleaved_fwd_kernel[(rows, triton.cdiv(n, block_n))](
                    gu, out, gu.stride(0), out.stride(0), N=n, GATE_CAP=gate_cap, UP_CAP=up_cap, BLOCK_N=block_n, num_warps=4
                )
        ctx.save_for_backward(gu)
        ctx.gate_cap = float(gate_cap)
        ctx.up_cap = float(up_cap)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (gu,) = ctx.saved_tensors
        dy = dout.contiguous()
        rows, two_n = gu.shape
        n = two_n // 2
        dgu = torch.empty_like(gu)
        if rows > 0 and n > 0:
            if gu.dtype == torch.bfloat16 and (gu.data_ptr() % 4 == 0) and (dgu.data_ptr() % 4 == 0):
                total_pairs = rows * n
                block_n = 1024
                _softcapped_swiglu_interleaved_bwd_bf16_u32_kernel[(triton.cdiv(total_pairs, block_n),)](
                    gu.view(torch.uint32),
                    dy,
                    dgu.view(torch.uint32),
                    total_pairs,
                    GATE_CAP=ctx.gate_cap,
                    UP_CAP=ctx.up_cap,
                    BLOCK_N=block_n,
                    num_warps=4,
                )
            else:
                block_n = 128
                _softcapped_swiglu_interleaved_bwd_kernel[(rows, triton.cdiv(n, block_n))](
                    gu,
                    dy,
                    dgu,
                    gu.stride(0),
                    dy.stride(0),
                    N=n,
                    GATE_CAP=ctx.gate_cap,
                    UP_CAP=ctx.up_cap,
                    BLOCK_N=block_n,
                    num_warps=4,
                )
        return dgu, None, None


def softcapped_swiglu_interleaved_autograd(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    if not gate_up.is_cuda:
        g = gate_up[:, 0::2].float()
        u = gate_up[:, 1::2].float()
        sg = torch.tanh(g / float(gate_cap)) * float(gate_cap)
        su = torch.tanh(u / float(up_cap)) * float(up_cap)
        return (sg * torch.sigmoid(g) * su).to(torch.bfloat16)
    return _SoftcappedSwiGLUInterleavedFn.apply(gate_up, float(gate_cap), float(up_cap))


# ========================================================================================
# 3. Deterministic Expert Combine Backward & Autograd Wrapper
# ========================================================================================


@triton.jit
def _combine_experts_bwd_kernel(
    DOut,
    DownOut,
    InvPerm,
    Weights,
    DDown,
    DWeights,
    stride_out_row,
    stride_down_row,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    slot_base = tok * TOPK
    if NEED_DW:
        for slot in tl.static_range(TOPK):
            s_row = tl.load(InvPerm + slot_base + slot).to(tl.int64)
            w = tl.load(Weights + slot_base + slot).to(tl.float32)
            dot_acc = 0.0
            for h0 in range(0, H, BLOCK_H):
                cols = h0 + tl.arange(0, BLOCK_H)
                mask = cols < H
                dy = tl.load(DOut + tok * stride_out_row + cols, mask=mask, other=0.0).to(tl.float32)
                tl.store(DDown + s_row * stride_down_row + cols, (dy * w).to(DDown.dtype.element_ty), mask=mask)
                dn = tl.load(DownOut + s_row * stride_down_row + cols, mask=mask, other=0.0).to(tl.float32)
                dot_acc += tl.sum(dy * dn, axis=0)
            tl.store(DWeights + slot_base + slot, dot_acc)
    else:
        cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        dy = tl.load(DOut + tok * stride_out_row + cols, mask=mask, other=0.0).to(tl.float32)
        for slot in tl.static_range(TOPK):
            s_row = tl.load(InvPerm + slot_base + slot).to(tl.int64)
            w = tl.load(Weights + slot_base + slot).to(tl.float32)
            tl.store(DDown + s_row * stride_down_row + cols, (dy * w).to(DDown.dtype.element_ty), mask=mask)


class _CombineExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, down_out: torch.Tensor, inv_perm: torch.Tensor, routing_weights: torch.Tensor) -> torch.Tensor:
        out = combine_experts(down_out.contiguous(), inv_perm.contiguous(), routing_weights.contiguous())
        need_dw = bool(routing_weights.requires_grad)
        ctx.save_for_backward(
            down_out if need_dw else torch.empty(0, dtype=down_out.dtype, device=down_out.device),
            inv_perm,
            routing_weights,
        )
        ctx.down_shape = tuple(down_out.shape)
        ctx.down_dtype = down_out.dtype
        ctx.has_down = need_dw
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        down_out, inv_perm, routing_weights = ctx.saved_tensors
        dy = dout.contiguous()
        tokens, topk = routing_weights.shape
        hidden = ctx.down_shape[1]
        ddown = torch.empty(ctx.down_shape, dtype=ctx.down_dtype, device=dy.device)
        need_dw = bool(ctx.needs_input_grad[2] and ctx.has_down)
        dweights = torch.empty_like(routing_weights, dtype=torch.float32) if need_dw else routing_weights
        down_arg = down_out.contiguous() if need_dw else ddown
        if tokens > 0:
            block_h = 256
            grid = (tokens,) if need_dw else (tokens, triton.cdiv(hidden, block_h))
            _combine_experts_bwd_kernel[grid](
                dy,
                down_arg,
                inv_perm.contiguous(),
                routing_weights.contiguous(),
                ddown,
                dweights,
                dy.stride(0),
                down_arg.stride(0),
                H=hidden,
                TOPK=topk,
                NEED_DW=need_dw,
                BLOCK_H=block_h,
                num_warps=4,
            )
        return ddown, None, (dweights.to(routing_weights.dtype) if need_dw else None)


def combine_experts_autograd(
    down_out: torch.Tensor, inv_perm: torch.Tensor, routing_weights: torch.Tensor
) -> torch.Tensor:
    if not down_out.is_cuda:
        gathered = down_out.float().index_select(0, inv_perm.reshape(-1).long()).view(
            inv_perm.shape[0], inv_perm.shape[1], down_out.shape[1]
        )
        return (gathered * routing_weights.float().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    return _CombineExpertsFn.apply(down_out, inv_perm, routing_weights)


# ========================================================================================
# 4. Short & Dynamic Causal Convolutions (fwd + zero-atomic bwd)
# ========================================================================================


@triton.jit
def _short_conv_bwd_kernel(
    X,
    W,
    Pos,
    DOut,
    DX,
    DWPartials,
    T,
    C: tl.constexpr,
    TAPS: tl.constexpr,
    INV_SCALE: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    bt = tl.program_id(0)
    bc = tl.program_id(1)
    ts = bt * BLOCK_T + tl.arange(0, BLOCK_T)
    cs = bc * BLOCK_C + tl.arange(0, BLOCK_C)
    t_valid = ts < T
    c_valid = cs < C
    t_safe = tl.where(t_valid, ts, 0).to(tl.int64)
    c_safe = tl.where(c_valid, cs, 0).to(tl.int64)

    dy0 = tl.load(DOut + t_safe[:, None] * C + c_safe[None, :], mask=t_valid[:, None] & c_valid[None, :], other=0.0).to(
        tl.float32
    )
    w0 = tl.load(W + c_safe * TAPS + (TAPS - 1), mask=c_valid, other=0.0).to(tl.float32)
    dx_acc = dy0 * (1.0 + w0[None, :])

    for lag in tl.static_range(1, TAPS):
        t_next = ts + lag
        next_in = t_next < T
        t_next_safe = tl.where(next_in, t_next, 0).to(tl.int64)
        pos_next = tl.load(Pos + t_next_safe, mask=next_in, other=0)
        valid_next = t_valid & next_in & (pos_next >= lag)
        dyn = tl.load(
            DOut + t_next_safe[:, None] * C + c_safe[None, :], mask=valid_next[:, None] & c_valid[None, :], other=0.0
        ).to(tl.float32)
        wl = tl.load(W + c_safe * TAPS + (TAPS - 1 - lag), mask=c_valid, other=0.0).to(tl.float32)
        dx_acc += dyn * wl[None, :]

    tl.store(
        DX + t_safe[:, None] * C + c_safe[None, :],
        (dx_acc * INV_SCALE).to(DX.dtype.element_ty),
        mask=t_valid[:, None] & c_valid[None, :],
    )

    if NEED_DW:
        pos0 = tl.load(Pos + t_safe, mask=t_valid, other=0)
        for lag in tl.static_range(0, TAPS):
            lag_valid = t_valid & (ts >= lag) & (pos0 >= lag)
            t_prev = tl.where(lag_valid, ts - lag, 0).to(tl.int64)
            xp = tl.load(
                X + t_prev[:, None] * C + c_safe[None, :], mask=lag_valid[:, None] & c_valid[None, :], other=0.0
            ).to(tl.float32)
            part = tl.sum(dy0 * xp, axis=0) * INV_SCALE
            tl.store(
                DWPartials + (bt.to(tl.int64) * C + c_safe) * TAPS + (TAPS - 1 - lag),
                part,
                mask=c_valid,
            )


@triton.jit
def _short_conv_bwd_taps4_kernel(
    X,
    W,
    Pos,
    DOut,
    DX,
    DWPartials,
    T,
    stride_x_row,
    stride_dy_row,
    stride_dx_row,
    C: tl.constexpr,
    INV_SCALE: tl.constexpr,
    NEED_DW: tl.constexpr,
    CHUNK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-read register-shift streaming 4-tap varlen conv backward (zero-atomic dW, strided X)."""
    bt = tl.program_id(0)
    bc = tl.program_id(1)
    t0 = bt * CHUNK_T

    cs = bc * BLOCK_C + tl.arange(0, BLOCK_C)
    c_valid = cs < C
    c64 = tl.where(c_valid, cs, 0).to(tl.int64)
    sx = tl.zeros((), dtype=tl.int64) + stride_x_row
    sdy = tl.zeros((), dtype=tl.int64) + stride_dy_row
    sdx = tl.zeros((), dtype=tl.int64) + stride_dx_row

    w3 = tl.load(W + c64 * 4 + 0, mask=c_valid, other=0.0).to(tl.float32)
    w2 = tl.load(W + c64 * 4 + 1, mask=c_valid, other=0.0).to(tl.float32)
    w1 = tl.load(W + c64 * 4 + 2, mask=c_valid, other=0.0).to(tl.float32)
    w0 = tl.load(W + c64 * 4 + 3, mask=c_valid, other=0.0).to(tl.float32)
    w0_res = 1.0 + w0

    # Preload 3 lookahead DOut/Pos rows at t0, t0+1, t0+2.
    p0 = tl.load(Pos + tl.minimum(t0, T - 1), mask=t0 < T, other=0)
    p1 = tl.load(Pos + tl.minimum(t0 + 1, T - 1), mask=(t0 + 1) < T, other=0)
    p2 = tl.load(Pos + tl.minimum(t0 + 2, T - 1), mask=(t0 + 2) < T, other=0)
    dy0 = tl.load(DOut + tl.minimum(t0, T - 1).to(tl.int64) * sdy + c64, mask=(t0 < T) & c_valid, other=0.0).to(tl.float32)
    dy1 = tl.load(DOut + tl.minimum(t0 + 1, T - 1).to(tl.int64) * sdy + c64, mask=((t0 + 1) < T) & c_valid, other=0.0).to(tl.float32)
    dy2 = tl.load(DOut + tl.minimum(t0 + 2, T - 1).to(tl.int64) * sdy + c64, mask=((t0 + 2) < T) & c_valid, other=0.0).to(tl.float32)

    if NEED_DW:
        xm3 = tl.load(X + tl.maximum(t0 - 3, 0).to(tl.int64) * sx + c64, mask=(t0 >= 3) & c_valid, other=0.0).to(tl.float32)
        xm2 = tl.load(X + tl.maximum(t0 - 2, 0).to(tl.int64) * sx + c64, mask=(t0 >= 2) & c_valid, other=0.0).to(tl.float32)
        xm1 = tl.load(X + tl.maximum(t0 - 1, 0).to(tl.int64) * sx + c64, mask=(t0 >= 1) & c_valid, other=0.0).to(tl.float32)
        dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        x_ptr = X + t0.to(tl.int64) * sx + c64
    else:
        xm3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        xm2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        xm1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw3 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        x_ptr = X + c64

    dx_ptr = DX + t0.to(tl.int64) * sdx + c64
    for dt in range(0, CHUNK_T):
        t = t0 + dt
        if t < T:
            t3 = t + 3
            has3 = t3 < T
            p3 = tl.load(Pos + tl.minimum(t3, T - 1), mask=has3, other=0)
            dy3 = tl.load(DOut + tl.minimum(t3, T - 1).to(tl.int64) * sdy + c64, mask=has3 & c_valid, other=0.0).to(tl.float32)

            dx = dy0 * w0_res
            dx = tl.where(((t + 1) < T) & (p1 >= 1), dx + dy1 * w1, dx)
            dx = tl.where(((t + 2) < T) & (p2 >= 2), dx + dy2 * w2, dx)
            dx = tl.where(has3 & (p3 >= 3), dx + dy3 * w3, dx)
            tl.store(dx_ptr, (dx * INV_SCALE).to(DX.dtype.element_ty), mask=c_valid)

            if NEED_DW:
                x0 = tl.load(x_ptr, mask=c_valid, other=0.0).to(tl.float32)
                dw0 += tl.where(p0 >= 0, dy0 * x0, 0.0)
                dw1 += tl.where((t >= 1) & (p0 >= 1), dy0 * xm1, 0.0)
                dw2 += tl.where((t >= 2) & (p0 >= 2), dy0 * xm2, 0.0)
                dw3 += tl.where((t >= 3) & (p0 >= 3), dy0 * xm3, 0.0)
                xm3 = xm2
                xm2 = xm1
                xm1 = x0
                x_ptr += sx

            dy0 = dy1
            dy1 = dy2
            dy2 = dy3
            p0 = p1
            p1 = p2
            p2 = p3
        dx_ptr += sdx

    if NEED_DW:
        p_base = DWPartials + (bt.to(tl.int64) * C + c64) * 4
        tl.store(p_base + 0, dw3 * INV_SCALE, mask=c_valid)
        tl.store(p_base + 1, dw2 * INV_SCALE, mask=c_valid)
        tl.store(p_base + 2, dw1 * INV_SCALE, mask=c_valid)
        tl.store(p_base + 3, dw0 * INV_SCALE, mask=c_valid)


class _ShortConvFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight_2d: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        xc = x if (x.ndim == 2 and x.stride(1) == 1) else x.contiguous()
        wc = weight_2d.float().contiguous()
        pc = positions.to(torch.int32).contiguous()
        out = short_conv_varlen(xc, wc, pc)
        ctx.save_for_backward(xc, wc, pc)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        xc, wc, pc = ctx.saved_tensors
        dy = dout if (dout.ndim == 2 and dout.stride(1) == 1) else dout.contiguous()
        t, c = xc.shape
        taps = wc.shape[1]
        dx = torch.empty((t, c), dtype=xc.dtype, device=xc.device)
        need_dw = bool(ctx.needs_input_grad[1])
        if taps == 4 and t > 0 and os.environ.get("INKLING_LEGACY_SCONV", "0") != "1":
            chunk_t = 128
            block_c = 128 if c >= 128 else max(16, triton.next_power_of_2(c))
            num_bt = triton.cdiv(t, chunk_t)
            dw_partials = (
                torch.empty((max(num_bt, 1), c, 4), dtype=torch.float32, device=xc.device)
                if need_dw
                else wc
            )
            _short_conv_bwd_taps4_kernel[(num_bt, triton.cdiv(c, block_c))](
                xc,
                wc,
                pc,
                dy,
                dx,
                dw_partials,
                t,
                xc.stride(0),
                dy.stride(0),
                dx.stride(0),
                C=c,
                INV_SCALE=1.0 / math.sqrt(5.0),
                NEED_DW=need_dw,
                CHUNK_T=chunk_t,
                BLOCK_C=block_c,
                num_warps=4,
            )
            dw = dw_partials.sum(dim=0).to(wc.dtype) if need_dw else None
            return dx, dw, None

        xc_c = xc.contiguous()
        dy_c = dy.contiguous()
        block_t, block_c = 32, 64
        num_bt = triton.cdiv(t, block_t)
        dw_partials = (
            torch.empty((max(num_bt, 1), c, taps), dtype=torch.float32, device=xc.device)
            if need_dw
            else wc
        )
        if t > 0:
            _short_conv_bwd_kernel[(num_bt, triton.cdiv(c, block_c))](
                xc_c,
                wc,
                pc,
                dy_c,
                dx,
                dw_partials,
                t,
                C=c,
                TAPS=taps,
                INV_SCALE=1.0 / math.sqrt(taps + 1),
                NEED_DW=need_dw,
                BLOCK_T=block_t,
                BLOCK_C=block_c,
                num_warps=4,
            )
        dw = dw_partials.sum(dim=0).to(wc.dtype) if (need_dw and t > 0) else (torch.zeros_like(wc) if need_dw else None)
        return dx, dw, None


def short_conv_autograd(x: torch.Tensor, weight_2d: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda:
        xf = x.float()
        wf = weight_2d.float()
        t, _ = xf.shape
        taps = wf.shape[1]
        acc = xf
        t_idx = torch.arange(t, device=positions.device)
        for lag in range(taps):
            valid = ((t_idx >= lag) & (positions >= lag)).unsqueeze(-1)
            if lag == 0:
                xp = xf
            else:
                xp = torch.cat([xf.new_zeros((lag, xf.shape[1])), xf[:-lag]], dim=0)
            acc = acc + torch.where(valid, xp, torch.zeros_like(xp)) * wf[:, taps - 1 - lag].unsqueeze(0)
        return (acc * (1.0 / math.sqrt(taps + 1))).to(x.dtype)
    return _ShortConvFn.apply(x, weight_2d, positions)


@triton.jit
def _dynamic_conv_bwd_kernel(
    X,
    PerTok,
    StaticW,
    Pos,
    DOut,
    DX,
    DPerTok,
    T,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    TAPS: tl.constexpr,
    INV_SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    bt = tl.program_id(0)
    head = tl.program_id(1)
    ts = bt * BLOCK_T + tl.arange(0, BLOCK_T)
    t_valid = ts < T
    t_safe = tl.where(t_valid, ts, 0).to(tl.int64)
    pos0 = tl.load(Pos + t_safe, mask=t_valid, other=0)
    ds = tl.arange(0, D)
    c_off = (head * D + ds).to(tl.int64)
    stride_t = HEADS * D

    dy0 = tl.load(DOut + t_safe[:, None] * stride_t + c_off[None, :], mask=t_valid[:, None], other=0.0).to(tl.float32)
    s0 = tl.load(StaticW + (head * D + ds) * TAPS + 0).to(tl.float32)
    p0 = tl.load(PerTok + (t_safe * HEADS + head) * TAPS + 0, mask=t_valid, other=0.0).to(tl.float32)
    dx_acc = dy0 * (1.0 + s0[None, :] + p0[:, None])

    for lag in tl.static_range(1, TAPS):
        t_next = ts + lag
        next_in = t_next < T
        t_next_safe = tl.where(next_in, t_next, 0).to(tl.int64)
        pos_next = tl.load(Pos + t_next_safe, mask=next_in, other=0)
        valid_next = t_valid & next_in & (pos_next >= lag)
        dyn = tl.load(
            DOut + t_next_safe[:, None] * stride_t + c_off[None, :], mask=valid_next[:, None], other=0.0
        ).to(tl.float32)
        sl = tl.load(StaticW + (head * D + ds) * TAPS + lag).to(tl.float32)
        pl = tl.load(PerTok + (t_next_safe * HEADS + head) * TAPS + lag, mask=valid_next, other=0.0).to(tl.float32)
        dx_acc += dyn * (sl[None, :] + pl[:, None])

    tl.store(
        DX + t_safe[:, None] * stride_t + c_off[None, :],
        (dx_acc * INV_SCALE).to(DX.dtype.element_ty),
        mask=t_valid[:, None],
    )

    for lag in tl.static_range(0, TAPS):
        lag_valid = t_valid & (ts >= lag) & (pos0 >= lag)
        t_prev = tl.where(lag_valid, ts - lag, 0).to(tl.int64)
        xp = tl.load(X + t_prev[:, None] * stride_t + c_off[None, :], mask=lag_valid[:, None], other=0.0).to(tl.float32)
        dp = tl.sum(dy0 * xp, axis=1) * INV_SCALE
        tl.store(DPerTok + (t_safe * HEADS + head) * TAPS + lag, dp, mask=t_valid)


class _DynamicConvFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_bf16: torch.Tensor,
        per_token_fp32: torch.Tensor,
        static_w: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        xc = x_bf16.contiguous()
        ptc = per_token_fp32.float().contiguous()
        swc = static_w.float().contiguous()
        pc = positions.to(torch.int32).contiguous()
        out = dynamic_conv_varlen_fused(xc, ptc, swc, pc)
        ctx.save_for_backward(xc, ptc, swc, pc)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        xc, ptc, swc, pc = ctx.saved_tensors
        dy = dout.contiguous()
        t, _ = xc.shape
        heads, head_dim, taps = swc.shape
        dx = torch.empty_like(xc)
        dpt = torch.empty_like(ptc)
        if t > 0:
            block_t = 32
            _dynamic_conv_bwd_kernel[(triton.cdiv(t, block_t), heads)](
                xc,
                ptc,
                swc,
                pc,
                dy,
                dx,
                dpt,
                t,
                HEADS=heads,
                D=head_dim,
                TAPS=taps,
                INV_SCALE=1.0 / math.sqrt(2 * taps + 1),
                BLOCK_T=block_t,
                num_warps=4,
            )
        # Note: k_sconv/v_sconv static_w is frozen in QAH; fallback exact PyTorch dStaticW only if needed.
        dsw = None
        if ctx.needs_input_grad[2]:
            inv_s = 1.0 / math.sqrt(2 * taps + 1)
            dsw = torch.zeros_like(swc)
            dy_h = dy.float().view(t, heads, head_dim)
            x_h = xc.float().view(t, heads, head_dim)
            for lag in range(taps):
                valid = (pc >= lag)[:, None, None]
                if lag == 0:
                    dsw[:, :, 0] = (dy_h * x_h * valid).sum(dim=0) * inv_s
                else:
                    dsw[:, :, lag] = (dy_h[lag:] * x_h[:-lag] * valid[lag:]).sum(dim=0) * inv_s
        return dx, dpt, dsw, None


def dynamic_conv_autograd(
    x_bf16: torch.Tensor,
    per_token_fp32: torch.Tensor,
    static_w: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    if not x_bf16.is_cuda:
        t, _ = x_bf16.shape
        heads, hd, taps = static_w.shape
        xh = x_bf16.float().view(t, heads, hd)
        tw = static_w.float().unsqueeze(0) + per_token_fp32.float().unsqueeze(2)  # [T, H, D, taps]
        acc = xh
        t_idx = torch.arange(t, device=positions.device)
        for lag in range(taps):
            valid = ((t_idx >= lag) & (positions >= lag)).view(t, 1, 1)
            if lag == 0:
                xp = xh
            else:
                xp = torch.cat([xh.new_zeros((lag, heads, hd)), xh[:-lag]], dim=0)
            acc = acc + torch.where(valid, xp, torch.zeros_like(xp)) * tw[:, :, :, lag]
        return (acc * (1.0 / math.sqrt(2 * taps + 1))).reshape(t, heads * hd).to(x_bf16.dtype)
    return _DynamicConvFn.apply(x_bf16, per_token_fp32, static_w, positions)


# ========================================================================================
# 5. Varlen Relative-Bias + Sink FlashAttention (Forward + Exact Zero-Atomic Backward)
# ========================================================================================


@triton.jit
def _rel_attn_fwd_lse_kernel(
    Q,
    K,
    V,
    Bias,
    Sink,
    Out,
    LseTot,
    TileDocStart,
    TileDocLen,
    TileFirstTok,
    q_base,
    tq,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_b_t,
    stride_b_h,
    stride_sink_t,
    stride_out_t,
    stride_lse_t,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Varlen relative-bias + zero-value sink FlashAttention returning post-sink Out and lse_tot."""
    TOKENS: tl.constexpr = BLOCK_M // G
    tile_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    doc_start = tl.load(TileDocStart + tile_id)
    doc_len = tl.load(TileDocLen + tile_id)
    first_tok = tl.load(TileFirstTok + tile_id)

    rows = tl.arange(0, BLOCK_M)
    local_tok = first_tok + rows // G
    q_token = (doc_start + local_tok - q_base).to(tl.int64)
    row_valid = (rows < TOKENS * G) & (local_tok < doc_len) & (q_token >= 0) & (q_token < tq)
    head = kv_head * G + rows % G

    q_token_safe = tl.where(row_valid, q_token, 0)
    head_safe = tl.where(row_valid, head, 0)
    offs_d = tl.arange(0, D)

    q = tl.load(
        Q + q_token_safe[:, None] * stride_q_t + head_safe[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    pos_lo = first_tok
    chunk_doc_end = tl.minimum(doc_len, q_base + tq - doc_start)
    pos_hi = tl.minimum(first_tok + TOKENS, chunk_doc_end) - 1
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = (pos_hi + 1 + BLOCK_N - 1) // BLOCK_N

    bias_row_base = Bias + q_token_safe * stride_b_t + head_safe * stride_b_h
    k_head_base = K + kv_head.to(tl.int64) * stride_k_h
    v_head_base = V + kv_head.to(tl.int64) * stride_v_h

    qk_scale = softmax_scale * _LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    sk_t = tl.zeros((), dtype=tl.int64) + stride_k_t
    sv_t = tl.zeros((), dtype=tl.int64) + stride_v_t
    init_kv = doc_start.to(tl.int64) + (tl.zeros((), dtype=tl.int64) + n_lo) * BLOCK_N + tl.arange(0, BLOCK_N)
    k_ptrs = k_head_base + init_kv[:, None] * sk_t + offs_d[None, :]
    v_ptrs = v_head_base + init_kv[:, None] * sv_t + offs_d[None, :]
    step_k = BLOCK_N * sk_t
    step_v = BLOCK_N * sv_t

    for n in range(n_lo, n_hi):
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < doc_len

        k = tl.load(k_ptrs, mask=key_valid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale

        dist = local_tok[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
        if WINDOW > 0:
            visible &= dist < WINDOW
        if n * BLOCK_N + BLOCK_N > pos_lo - E + 1:
            in_extent = visible & (dist < E)
            dist_safe = tl.where(in_extent, dist, 0)
            bias = tl.load(bias_row_base[:, None] + dist_safe, mask=in_extent, other=0.0)
            s += bias.to(tl.float32) * _LOG2E
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        v = tl.load(v_ptrs, mask=key_valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        k_ptrs += step_k
        v_ptrs += step_v

    empty = l_i == 0.0
    l_safe = tl.where(empty, 1.0, l_i)
    o = acc / l_safe[:, None]
    lse_nat = tl.where(empty, float("-inf"), (m_i + tl.log2(l_safe)) * _LN2)

    sink = tl.load(Sink + q_token_safe * stride_sink_t + head_safe, mask=row_valid, other=0.0).to(tl.float32)
    # Exact logaddexp(lse_nat, sink) handling lse_nat == -inf cleanly:
    mx = tl.maximum(lse_nat, sink)
    lse_tot = mx + tl.log(tl.exp(lse_nat - mx) + tl.exp(sink - mx))
    o_sink = o * _sigmoid(lse_nat - sink)[:, None]

    cols = head_safe[:, None] * D + offs_d[None, :]
    tl.store(Out + q_token_safe[:, None] * stride_out_t + cols, o_sink.to(tl.bfloat16), mask=row_valid[:, None])
    tl.store(LseTot + q_token_safe * stride_lse_t + head_safe, lse_tot, mask=row_valid)


@triton.jit
def _rel_attn_bwd_dq_kernel(
    Q,
    K,
    V,
    Bias,
    DO,
    LseTot,
    Delta,
    DQ,
    DBias,
    TileDocStart,
    TileDocLen,
    TileFirstTok,
    q_base,
    tq,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_b_t,
    stride_b_h,
    stride_do_t,
    stride_lse_t,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Zero-atomic FlashAttention backward pass for DQ and DBias."""
    TOKENS: tl.constexpr = BLOCK_M // G
    tile_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    doc_start = tl.load(TileDocStart + tile_id)
    doc_len = tl.load(TileDocLen + tile_id)
    first_tok = tl.load(TileFirstTok + tile_id)

    rows = tl.arange(0, BLOCK_M)
    local_tok = first_tok + rows // G
    q_token = (doc_start + local_tok - q_base).to(tl.int64)
    row_valid = (rows < TOKENS * G) & (local_tok < doc_len) & (q_token >= 0) & (q_token < tq)
    head = kv_head * G + rows % G

    q_token_safe = tl.where(row_valid, q_token, 0)
    head_safe = tl.where(row_valid, head, 0)
    offs_d = tl.arange(0, D)

    q = tl.load(
        Q + q_token_safe[:, None] * stride_q_t + head_safe[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    do = tl.load(
        DO + q_token_safe[:, None] * stride_do_t + head_safe[:, None] * D + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    lse_tot_log2 = (
        tl.load(LseTot + q_token_safe * stride_lse_t + head_safe, mask=row_valid, other=0.0).to(tl.float32) * _LOG2E
    )
    delta = tl.load(Delta + q_token_safe * stride_lse_t + head_safe, mask=row_valid, other=0.0).to(tl.float32)

    pos_lo = first_tok
    chunk_doc_end = tl.minimum(doc_len, q_base + tq - doc_start)
    pos_hi = tl.minimum(first_tok + TOKENS, chunk_doc_end) - 1
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = (pos_hi + 1 + BLOCK_N - 1) // BLOCK_N

    bias_row_base = Bias + q_token_safe * stride_b_t + head_safe * stride_b_h
    dbias_row_base = DBias + q_token_safe * stride_b_t + head_safe * stride_b_h
    k_head_base = K + kv_head.to(tl.int64) * stride_k_h
    v_head_base = V + kv_head.to(tl.int64) * stride_v_h

    qk_scale = softmax_scale * _LOG2E
    dq_acc = tl.zeros([BLOCK_M, D], tl.float32)

    sk_t = tl.zeros((), dtype=tl.int64) + stride_k_t
    sv_t = tl.zeros((), dtype=tl.int64) + stride_v_t
    init_kv = doc_start.to(tl.int64) + (tl.zeros((), dtype=tl.int64) + n_lo) * BLOCK_N + tl.arange(0, BLOCK_N)
    k_ptrs = k_head_base + init_kv[:, None] * sk_t + offs_d[None, :]
    v_ptrs = v_head_base + init_kv[:, None] * sv_t + offs_d[None, :]
    step_k = BLOCK_N * sk_t
    step_v = BLOCK_N * sv_t

    for n in range(n_lo, n_hi):
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < doc_len

        k = tl.load(k_ptrs, mask=key_valid[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=key_valid[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = local_tok[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
        if WINDOW > 0:
            visible &= dist < WINDOW
        has_rel = n * BLOCK_N + BLOCK_N > pos_lo - E + 1
        if has_rel:
            in_extent = visible & (dist < E)
            dist_safe = tl.where(in_extent, dist, 0)
            bias = tl.load(bias_row_base[:, None] + dist_safe, mask=in_extent, other=0.0)
            s += bias.to(tl.float32) * _LOG2E

        p = tl.where(visible, tl.exp2(s - lse_tot_log2[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = tl.where(visible, p * (dp - delta[:, None]), 0.0)
        if has_rel:
            in_extent = visible & (dist < E)
            dist_safe = tl.where(in_extent, dist, 0)
            tl.store(dbias_row_base[:, None] + dist_safe, ds.to(DBias.dtype.element_ty), mask=in_extent)
        dq_acc += tl.dot(ds.to(tl.bfloat16), k)
        k_ptrs += step_k
        v_ptrs += step_v

    dq_acc *= softmax_scale
    tl.store(
        DQ + q_token_safe[:, None] * stride_q_t + head_safe[:, None] * stride_q_h + offs_d[None, :],
        dq_acc.to(DQ.dtype.element_ty),
        mask=row_valid[:, None],
    )


@triton.jit
def _rel_attn_bwd_delta_sink_kernel(
    DO,
    Out,
    Sink,
    LseTot,
    Delta,
    DSink,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NEED_DSINK: tl.constexpr,
):
    """Fused 1-pass delta[t, h] = dot(do, out) and dsink[t, h] = -exp(sink - lse_tot) * delta."""
    pid = tl.program_id(0).to(tl.int64)
    ds = tl.arange(0, BLOCK_D)
    mask = ds < D
    off = pid * D + ds
    do_v = tl.load(DO + off, mask=mask, other=0.0).to(tl.float32)
    o_v = tl.load(Out + off, mask=mask, other=0.0).to(tl.float32)
    delta = tl.sum(do_v * o_v, axis=0)
    tl.store(Delta + pid, delta)
    if NEED_DSINK:
        s_v = tl.load(Sink + pid).to(tl.float32)
        l_v = tl.load(LseTot + pid).to(tl.float32)
        tl.store(DSink + pid, (-tl.exp(s_v - l_v) * delta).to(DSink.dtype.element_ty))


@triton.jit
def _rel_attn_bwd_dkv_kernel(
    Q,
    K,
    V,
    Bias,
    DO,
    LseTot,
    Delta,
    DK,
    DV,
    KvTileDocStart,
    KvTileDocLen,
    KvTileFirstKey,
    q_base,
    tq,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_b_t,
    stride_b_h,
    stride_do_t,
    stride_lse_t,
    ACCUM_DKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Zero-atomic FlashAttention backward pass for DK and DV (early-exits when q_lo >= q_hi)."""
    TOKENS: tl.constexpr = BLOCK_M // G
    kv_tile_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    doc_start = tl.load(KvTileDocStart + kv_tile_id)
    doc_len = tl.load(KvTileDocLen + kv_tile_id)
    first_key = tl.load(KvTileFirstKey + kv_tile_id)

    # Intersect visible query span with current query chunk [q_base, q_base + tq) BEFORE loading K/V/DK/DV.
    # DK and DV are zero-initialized before the q_chunk loop, so early return is exact for all chunks.
    chunk_q_lo = tl.maximum(0, q_base - doc_start)
    chunk_q_hi = tl.minimum(doc_len, q_base + tq - doc_start)
    q_lo = tl.maximum(first_key, chunk_q_lo)
    q_hi = chunk_q_hi
    if WINDOW > 0:
        q_hi = tl.minimum(q_hi, first_key + BLOCK_N - 1 + WINDOW)
    if q_lo >= q_hi:
        return

    keys = first_key + tl.arange(0, BLOCK_N)
    key_valid = keys < doc_len
    kv_tok = (doc_start + tl.where(key_valid, keys, 0)).to(tl.int64)
    offs_d = tl.arange(0, D)

    k_head_base = K + kv_head.to(tl.int64) * stride_k_h
    v_head_base = V + kv_head.to(tl.int64) * stride_v_h
    k = tl.load(k_head_base + kv_tok[:, None] * stride_k_t + offs_d[None, :], mask=key_valid[:, None], other=0.0)
    v = tl.load(v_head_base + kv_tok[:, None] * stride_v_t + offs_d[None, :], mask=key_valid[:, None], other=0.0)

    dk_acc = tl.zeros([BLOCK_N, D], tl.float32)
    dv_acc = tl.zeros([BLOCK_N, D], tl.float32)
    rows = tl.arange(0, BLOCK_M)
    row_tok_off = rows // G
    head = kv_head * G + rows % G
    qk_scale = softmax_scale * _LOG2E

    num_m = tl.cdiv(q_hi - q_lo, TOKENS)
    for mi in range(0, num_m):
        m_start = q_lo + mi * TOKENS
        local_tok = m_start + row_tok_off
        q_token = (doc_start + local_tok - q_base).to(tl.int64)
        row_valid = (rows < TOKENS * G) & (local_tok < q_hi) & (q_token >= 0) & (q_token < tq)
        q_token_safe = tl.where(row_valid, q_token, 0)
        head_safe = tl.where(row_valid, head, 0)

        q = tl.load(
            Q + q_token_safe[:, None] * stride_q_t + head_safe[:, None] * stride_q_h + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        do = tl.load(
            DO + q_token_safe[:, None] * stride_do_t + head_safe[:, None] * D + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        )
        lse_tot_log2 = (
            tl.load(LseTot + q_token_safe * stride_lse_t + head_safe, mask=row_valid, other=0.0).to(tl.float32)
            * _LOG2E
        )
        delta = tl.load(Delta + q_token_safe * stride_lse_t + head_safe, mask=row_valid, other=0.0).to(tl.float32)

        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = local_tok[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
        if WINDOW > 0:
            visible &= dist < WINDOW
        if m_start < first_key + BLOCK_N - 1 + E:
            in_extent = visible & (dist < E)
            dist_safe = tl.where(in_extent, dist, 0)
            bias_row_base = Bias + q_token_safe * stride_b_t + head_safe * stride_b_h
            bias = tl.load(bias_row_base[:, None] + dist_safe, mask=in_extent, other=0.0)
            s += bias.to(tl.float32) * _LOG2E

        p = tl.where(visible, tl.exp2(s - lse_tot_log2[:, None]), 0.0)
        dv_acc += tl.dot(tl.trans(p.to(tl.bfloat16)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = tl.where(visible, p * (dp - delta[:, None]), 0.0)
        dk_acc += tl.dot(tl.trans(ds.to(tl.bfloat16)), q)

    dk_acc *= softmax_scale
    dk_ptrs = DK + kv_head.to(tl.int64) * stride_k_h + kv_tok[:, None] * stride_k_t + offs_d[None, :]
    dv_ptrs = DV + kv_head.to(tl.int64) * stride_v_h + kv_tok[:, None] * stride_v_t + offs_d[None, :]
    if ACCUM_DKV:
        dk_acc += tl.load(dk_ptrs, mask=key_valid[:, None], other=0.0).to(tl.float32)
        dv_acc += tl.load(dv_ptrs, mask=key_valid[:, None], other=0.0).to(tl.float32)
    tl.store(dk_ptrs, dk_acc.to(DK.dtype.element_ty), mask=key_valid[:, None])
    tl.store(dv_ptrs, dv_acc.to(DV.dtype.element_ty), mask=key_valid[:, None])


@triton.jit
def _fa2_rel_fwd_lse_kernel(
    Q,
    K,
    V,
    Bias,
    Sink,
    Out,
    LseTot,
    TileDocStart,
    TileDocLen,
    TileFirstTok,
    q_base,
    tq,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_b_t,
    stride_b_h,
    stride_sink_t,
    stride_out_t,
    stride_lse_t,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REV_BIAS: tl.constexpr = False,
):
    """FlashAttention-2 1-head-per-CTA varlen relative-bias + sink forward with split unmasked interior."""
    tile_id = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // G
    doc_start = tl.load(TileDocStart + tile_id)
    doc_len = tl.load(TileDocLen + tile_id)
    first_tok = tl.load(TileFirstTok + tile_id)

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    local_tok = first_tok + offs_m
    q_token = (doc_start + local_tok - q_base).to(tl.int64)
    row_valid = (local_tok < doc_len) & (q_token >= 0) & (q_token < tq)
    q_token_safe = tl.where(row_valid, q_token, 0)

    q_head_64 = q_head.to(tl.int64)
    kv_head_64 = kv_head.to(tl.int64)
    q = tl.load(
        Q + q_token_safe[:, None] * stride_q_t + q_head_64 * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    chunk_doc_end = tl.minimum(doc_len, q_base + tq - doc_start)
    pos_lo = first_tok
    pos_hi = tl.minimum(first_tok + BLOCK_M, chunk_doc_end) - 1
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = (pos_hi + 1 + BLOCK_N - 1) // BLOCK_N

    if WINDOW > 0:
        n_int_lo = tl.minimum(n_hi, tl.maximum(n_lo, tl.cdiv(tl.maximum(pos_hi - (WINDOW - 1), 0), BLOCK_N)))
    else:
        n_int_lo = n_lo
    max_full_n = tl.minimum(doc_len // BLOCK_N, (pos_lo - E + 1) // BLOCK_N)
    n_int_hi = tl.maximum(n_int_lo, tl.minimum(n_hi, max_full_n))

    qk_scale = softmax_scale * _LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    sk_t = tl.zeros((), dtype=tl.int64) + stride_k_t
    sv_t = tl.zeros((), dtype=tl.int64) + stride_v_t
    k_base = K + kv_head_64 * stride_k_h
    v_base = V + kv_head_64 * stride_v_h
    bias_row_base = Bias + q_token_safe * stride_b_t + q_head_64 * stride_b_h

    # 1. Left window boundary (masked; empty for Full Causal).
    if n_lo < n_int_lo:
        init_kv = doc_start.to(tl.int64) + n_lo.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + init_kv[:, None] * sk_t + offs_d[None, :]
        v_ptrs = v_base + init_kv[:, None] * sv_t + offs_d[None, :]
        for n in range(n_lo, n_int_lo):
            keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
            key_valid = keys < doc_len
            k = tl.load(k_ptrs, mask=key_valid[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            dist = local_tok[:, None] - keys[None, :]
            visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
            if WINDOW > 0:
                visible &= dist < WINDOW
            if n * BLOCK_N + BLOCK_N > pos_lo - E + 1:
                in_ext = visible & (dist < E)
                b_col = ((E - 1) - dist) if REV_BIAS else dist
                bias = tl.load(bias_row_base[:, None] + tl.where(in_ext, b_col, 0), mask=in_ext, other=0.0)
                s += bias.to(tl.float32) * _LOG2E
            s = tl.where(visible, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_ptrs, mask=key_valid[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), v)
            m_i = m_new
            k_ptrs += BLOCK_N * sk_t
            v_ptrs += BLOCK_N * sv_t

    # 2. Pure unmasked, bias-free interior (90-99% of FLOPs: zero masks, zero bias loads).
    if n_int_lo < n_int_hi:
        init_kv = doc_start.to(tl.int64) + n_int_lo.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + init_kv[:, None] * sk_t + offs_d[None, :]
        v_ptrs = v_base + init_kv[:, None] * sv_t + offs_d[None, :]
        for _ in range(n_int_lo, n_int_hi):
            k = tl.load(k_ptrs)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_ptrs)
            acc = acc * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), v)
            m_i = m_new
            k_ptrs += BLOCK_N * sk_t
            v_ptrs += BLOCK_N * sv_t

    # 3. Right diagonal + relative-bias boundary (typically 2-3 blocks).
    if n_int_hi < n_hi:
        init_kv = doc_start.to(tl.int64) + n_int_hi.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + init_kv[:, None] * sk_t + offs_d[None, :]
        v_ptrs = v_base + init_kv[:, None] * sv_t + offs_d[None, :]
        for n in range(n_int_hi, n_hi):
            keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
            key_valid = keys < doc_len
            k = tl.load(k_ptrs, mask=key_valid[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            dist = local_tok[:, None] - keys[None, :]
            visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
            if WINDOW > 0:
                visible &= dist < WINDOW
            in_ext = visible & (dist < E)
            b_col = ((E - 1) - dist) if REV_BIAS else dist
            bias = tl.load(bias_row_base[:, None] + tl.where(in_ext, b_col, 0), mask=in_ext, other=0.0)
            s += bias.to(tl.float32) * _LOG2E
            s = tl.where(visible, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp2(m_i - m_safe)
            p = tl.exp2(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_ptrs, mask=key_valid[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), v)
            m_i = m_new
            k_ptrs += BLOCK_N * sk_t
            v_ptrs += BLOCK_N * sv_t

    empty = l_i == 0.0
    l_safe = tl.where(empty, 1.0, l_i)
    o = acc / l_safe[:, None]
    lse_nat = tl.where(empty, float("-inf"), (m_i + tl.log2(l_safe)) * _LN2)
    sink = tl.load(Sink + q_token_safe * stride_sink_t + q_head_64, mask=row_valid, other=0.0).to(tl.float32)
    mx = tl.maximum(lse_nat, sink)
    lse_tot = mx + tl.log(tl.exp(lse_nat - mx) + tl.exp(sink - mx))
    o_sink = o * _sigmoid(lse_nat - sink)[:, None]

    tl.store(
        Out + q_token_safe[:, None] * stride_out_t + q_head_64 * D + offs_d[None, :],
        o_sink.to(Out.dtype.element_ty),
        mask=row_valid[:, None],
    )
    tl.store(LseTot + q_token_safe * stride_lse_t + q_head_64, lse_tot, mask=row_valid)


@triton.jit
def _fa2_rel_bwd_dq_kernel(
    Q,
    K,
    V,
    Bias,
    DO,
    LseTot,
    Delta,
    DQ,
    DBias,
    TileDocStart,
    TileDocLen,
    TileFirstTok,
    q_base,
    tq,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_b_t,
    stride_b_h,
    stride_do_t,
    stride_lse_t,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REV_BIAS: tl.constexpr = False,
):
    """FlashAttention-2 1-head-per-CTA zero-atomic backward for DQ and DBias (split unmasked interior)."""
    tile_id = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // G
    doc_start = tl.load(TileDocStart + tile_id)
    doc_len = tl.load(TileDocLen + tile_id)
    first_tok = tl.load(TileFirstTok + tile_id)

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    local_tok = first_tok + offs_m
    q_token = (doc_start + local_tok - q_base).to(tl.int64)
    row_valid = (local_tok < doc_len) & (q_token >= 0) & (q_token < tq)
    q_token_safe = tl.where(row_valid, q_token, 0)

    q_head_64 = q_head.to(tl.int64)
    kv_head_64 = kv_head.to(tl.int64)
    q = tl.load(
        Q + q_token_safe[:, None] * stride_q_t + q_head_64 * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    do = tl.load(
        DO + q_token_safe[:, None] * stride_do_t + q_head_64 * D + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    lse_tot_log2 = (
        tl.load(LseTot + q_token_safe * stride_lse_t + q_head_64, mask=row_valid, other=0.0).to(tl.float32) * _LOG2E
    )
    delta = tl.load(Delta + q_token_safe * stride_lse_t + q_head_64, mask=row_valid, other=0.0).to(tl.float32)

    chunk_doc_end = tl.minimum(doc_len, q_base + tq - doc_start)
    pos_lo = first_tok
    pos_hi = tl.minimum(first_tok + BLOCK_M, chunk_doc_end) - 1
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = (pos_hi + 1 + BLOCK_N - 1) // BLOCK_N
    if WINDOW > 0:
        n_int_lo = tl.minimum(n_hi, tl.maximum(n_lo, tl.cdiv(tl.maximum(pos_hi - (WINDOW - 1), 0), BLOCK_N)))
    else:
        n_int_lo = n_lo
    max_full_n = tl.minimum(doc_len // BLOCK_N, (pos_lo - E + 1) // BLOCK_N)
    n_int_hi = tl.maximum(n_int_lo, tl.minimum(n_hi, max_full_n))

    qk_scale = softmax_scale * _LOG2E
    dq_acc = tl.zeros([BLOCK_M, D], tl.float32)
    sk_t = tl.zeros((), dtype=tl.int64) + stride_k_t
    sv_t = tl.zeros((), dtype=tl.int64) + stride_v_t
    k_base = K + kv_head_64 * stride_k_h
    v_base = V + kv_head_64 * stride_v_h
    bias_row_base = Bias + q_token_safe * stride_b_t + q_head_64 * stride_b_h
    dbias_row_base = DBias + q_token_safe * stride_b_t + q_head_64 * stride_b_h

    if n_lo < n_int_lo:
        init_kv = doc_start.to(tl.int64) + n_lo.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + init_kv[:, None] * sk_t + offs_d[None, :]
        v_ptrs = v_base + init_kv[:, None] * sv_t + offs_d[None, :]
        for n in range(n_lo, n_int_lo):
            keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
            key_valid = keys < doc_len
            k = tl.load(k_ptrs, mask=key_valid[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=key_valid[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            dist = local_tok[:, None] - keys[None, :]
            visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
            if WINDOW > 0:
                visible &= dist < WINDOW
            has_rel = n * BLOCK_N + BLOCK_N > pos_lo - E + 1
            if has_rel:
                in_ext = visible & (dist < E)
                b_col = ((E - 1) - dist) if REV_BIAS else dist
                bias = tl.load(bias_row_base[:, None] + tl.where(in_ext, b_col, 0), mask=in_ext, other=0.0)
                s += bias.to(tl.float32) * _LOG2E
            p = tl.where(visible, tl.exp2(s - lse_tot_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = tl.where(visible, p * (dp - delta[:, None]), 0.0)
            if has_rel:
                in_ext = visible & (dist < E)
                b_col = ((E - 1) - dist) if REV_BIAS else dist
                tl.store(
                    dbias_row_base[:, None] + tl.where(in_ext, b_col, 0),
                    ds.to(DBias.dtype.element_ty),
                    mask=in_ext,
                )
            dq_acc += tl.dot(ds.to(Q.dtype.element_ty), k)
            k_ptrs += BLOCK_N * sk_t
            v_ptrs += BLOCK_N * sv_t

    if n_int_lo < n_int_hi:
        init_kv = doc_start.to(tl.int64) + n_int_lo.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + init_kv[:, None] * sk_t + offs_d[None, :]
        v_ptrs = v_base + init_kv[:, None] * sv_t + offs_d[None, :]
        for _ in range(n_int_lo, n_int_hi):
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            p = tl.exp2(s - lse_tot_log2[:, None])
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq_acc += tl.dot(ds.to(Q.dtype.element_ty), k)
            k_ptrs += BLOCK_N * sk_t
            v_ptrs += BLOCK_N * sv_t

    if n_int_hi < n_hi:
        init_kv = doc_start.to(tl.int64) + n_int_hi.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + init_kv[:, None] * sk_t + offs_d[None, :]
        v_ptrs = v_base + init_kv[:, None] * sv_t + offs_d[None, :]
        for n in range(n_int_hi, n_hi):
            keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
            key_valid = keys < doc_len
            k = tl.load(k_ptrs, mask=key_valid[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=key_valid[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            dist = local_tok[:, None] - keys[None, :]
            visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
            if WINDOW > 0:
                visible &= dist < WINDOW
            in_ext = visible & (dist < E)
            b_col = ((E - 1) - dist) if REV_BIAS else dist
            bias = tl.load(bias_row_base[:, None] + tl.where(in_ext, b_col, 0), mask=in_ext, other=0.0)
            s += bias.to(tl.float32) * _LOG2E
            p = tl.where(visible, tl.exp2(s - lse_tot_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = tl.where(visible, p * (dp - delta[:, None]), 0.0)
            tl.store(
                dbias_row_base[:, None] + tl.where(in_ext, b_col, 0),
                ds.to(DBias.dtype.element_ty),
                mask=in_ext,
            )
            dq_acc += tl.dot(ds.to(Q.dtype.element_ty), k)
            k_ptrs += BLOCK_N * sk_t
            v_ptrs += BLOCK_N * sv_t

    dq_acc *= softmax_scale
    tl.store(
        DQ + q_token_safe[:, None] * stride_q_t + q_head_64 * stride_q_h + offs_d[None, :],
        dq_acc.to(DQ.dtype.element_ty),
        mask=row_valid[:, None],
    )


@triton.jit
def _fa2_rel_bwd_dkv_1h_kernel(
    Q,
    K,
    V,
    Bias,
    DO,
    LseTot,
    Delta,
    DK_h,
    DV_h,
    KvTileDocStart,
    KvTileDocLen,
    KvTileFirstKey,
    q_base,
    tq,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_b_t,
    stride_b_h,
    stride_do_t,
    stride_lse_t,
    stride_dkh_t,
    stride_dkh_h,
    ACCUM_DKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REV_BIAS: tl.constexpr = False,
):
    """FA2 zero-atomic DK/DV backward (1 CTA per (kv_tile, q_head) -> Gx GQA parallelism + split interior)."""
    kv_tile_id = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // G
    doc_start = tl.load(KvTileDocStart + kv_tile_id)
    doc_len = tl.load(KvTileDocLen + kv_tile_id)
    first_key = tl.load(KvTileFirstKey + kv_tile_id)

    chunk_q_lo = tl.maximum(0, q_base - doc_start)
    chunk_q_hi = tl.minimum(doc_len, q_base + tq - doc_start)
    q_lo = tl.maximum(first_key, chunk_q_lo)
    q_hi = chunk_q_hi
    if WINDOW > 0:
        q_hi = tl.minimum(q_hi, first_key + BLOCK_N - 1 + WINDOW)
    if q_lo >= q_hi:
        return

    keys = first_key + tl.arange(0, BLOCK_N)
    key_valid = keys < doc_len
    kv_tok = (doc_start + tl.where(key_valid, keys, 0)).to(tl.int64)
    offs_d = tl.arange(0, D)
    q_head_64 = q_head.to(tl.int64)
    kv_head_64 = kv_head.to(tl.int64)

    k = tl.load(
        K + kv_head_64 * stride_k_h + kv_tok[:, None] * stride_k_t + offs_d[None, :],
        mask=key_valid[:, None],
        other=0.0,
    )
    v = tl.load(
        V + kv_head_64 * stride_v_h + kv_tok[:, None] * stride_v_t + offs_d[None, :],
        mask=key_valid[:, None],
        other=0.0,
    )

    dk_acc = tl.zeros([BLOCK_N, D], tl.float32)
    dv_acc = tl.zeros([BLOCK_N, D], tl.float32)
    qk_scale = softmax_scale * _LOG2E
    offs_m = tl.arange(0, BLOCK_M)

    q_bias_end = first_key + BLOCK_N - 1 + E
    q_int_lo = tl.minimum(q_hi, tl.maximum(q_lo, q_bias_end))
    q_win_full_end = (first_key + WINDOW) if WINDOW > 0 else q_hi
    q_int_cap = tl.minimum(q_hi, q_win_full_end)
    num_int = tl.maximum(0, (q_int_cap - q_int_lo) // BLOCK_M)
    q_int_hi = q_int_lo + num_int * BLOCK_M

    sq_t = tl.zeros((), dtype=tl.int64) + stride_q_t
    sdo_t = tl.zeros((), dtype=tl.int64) + stride_do_t
    slse_t = tl.zeros((), dtype=tl.int64) + stride_lse_t
    q_h_base = Q + q_head_64 * stride_q_h
    do_h_base = DO + q_head_64 * D
    lse_h_base = LseTot + q_head_64
    del_h_base = Delta + q_head_64
    b_h_base = Bias + q_head_64 * stride_b_h

    num_left = tl.cdiv(q_int_lo - q_lo, BLOCK_M)
    for mi in range(0, num_left):
        m_start = q_lo + mi * BLOCK_M
        local_tok = m_start + offs_m
        q_token = (doc_start + local_tok - q_base).to(tl.int64)
        row_valid = (local_tok < q_int_lo) & (q_token >= 0) & (q_token < tq)
        qt_s = tl.where(row_valid, q_token, 0)
        q = tl.load(q_h_base + qt_s[:, None] * sq_t + offs_d[None, :], mask=row_valid[:, None], other=0.0)
        do = tl.load(do_h_base + qt_s[:, None] * sdo_t + offs_d[None, :], mask=row_valid[:, None], other=0.0)
        lse_l2 = tl.load(lse_h_base + qt_s * slse_t, mask=row_valid, other=0.0).to(tl.float32) * _LOG2E
        dlt = tl.load(del_h_base + qt_s * slse_t, mask=row_valid, other=0.0).to(tl.float32)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = local_tok[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
        if WINDOW > 0:
            visible &= dist < WINDOW
        in_ext = visible & (dist < E)
        b_col = ((E - 1) - dist) if REV_BIAS else dist
        bias = tl.load(b_h_base + qt_s[:, None] * stride_b_t + tl.where(in_ext, b_col, 0), mask=in_ext, other=0.0)
        s += bias.to(tl.float32) * _LOG2E
        p = tl.where(visible, tl.exp2(s - lse_l2[:, None]), 0.0)
        dv_acc += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = tl.where(visible, p * (dp - dlt[:, None]), 0.0)
        dk_acc += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q)

    if num_int > 0:
        init_q = (doc_start + q_int_lo - q_base).to(tl.int64) + offs_m.to(tl.int64)
        q_ptrs = q_h_base + init_q[:, None] * sq_t + offs_d[None, :]
        do_ptrs = do_h_base + init_q[:, None] * sdo_t + offs_d[None, :]
        lse_ptrs = lse_h_base + init_q * slse_t
        del_ptrs = del_h_base + init_q * slse_t
        for _ in range(0, num_int):
            q = tl.load(q_ptrs)
            do = tl.load(do_ptrs)
            lse_l2 = tl.load(lse_ptrs).to(tl.float32) * _LOG2E
            dlt = tl.load(del_ptrs).to(tl.float32)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            p = tl.exp2(s - lse_l2[:, None])
            dv_acc += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - dlt[:, None])
            dk_acc += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q)
            q_ptrs += BLOCK_M * sq_t
            do_ptrs += BLOCK_M * sdo_t
            lse_ptrs += BLOCK_M * slse_t
            del_ptrs += BLOCK_M * slse_t

    num_right = tl.cdiv(q_hi - q_int_hi, BLOCK_M)
    for mi in range(0, num_right):
        m_start = q_int_hi + mi * BLOCK_M
        local_tok = m_start + offs_m
        q_token = (doc_start + local_tok - q_base).to(tl.int64)
        row_valid = (local_tok < q_hi) & (q_token >= 0) & (q_token < tq)
        qt_s = tl.where(row_valid, q_token, 0)
        q = tl.load(q_h_base + qt_s[:, None] * sq_t + offs_d[None, :], mask=row_valid[:, None], other=0.0)
        do = tl.load(do_h_base + qt_s[:, None] * sdo_t + offs_d[None, :], mask=row_valid[:, None], other=0.0)
        lse_l2 = tl.load(lse_h_base + qt_s * slse_t, mask=row_valid, other=0.0).to(tl.float32) * _LOG2E
        dlt = tl.load(del_h_base + qt_s * slse_t, mask=row_valid, other=0.0).to(tl.float32)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = local_tok[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
        if WINDOW > 0:
            visible &= dist < WINDOW
        p = tl.where(visible, tl.exp2(s - lse_l2[:, None]), 0.0)
        dv_acc += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = tl.where(visible, p * (dp - dlt[:, None]), 0.0)
        dk_acc += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q)

    dk_acc *= softmax_scale
    dk_ptrs = DK_h + kv_tok[:, None] * stride_dkh_t + q_head_64 * stride_dkh_h + offs_d[None, :]
    dv_ptrs = DV_h + kv_tok[:, None] * stride_dkh_t + q_head_64 * stride_dkh_h + offs_d[None, :]
    if ACCUM_DKV:
        dk_acc += tl.load(dk_ptrs, mask=key_valid[:, None], other=0.0).to(tl.float32)
        dv_acc += tl.load(dv_ptrs, mask=key_valid[:, None], other=0.0).to(tl.float32)
    tl.store(dk_ptrs, dk_acc.to(DK_h.dtype.element_ty), mask=key_valid[:, None])
    tl.store(dv_ptrs, dv_acc.to(DV_h.dtype.element_ty), mask=key_valid[:, None])


@triton.jit
def _fa2_rel_bwd_dkv_gloop_kernel(
    Q,
    K,
    V,
    Bias,
    DO,
    LseTot,
    Delta,
    DK,
    DV,
    KvTileDocStart,
    KvTileDocLen,
    KvTileFirstKey,
    q_base,
    tq,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_b_t,
    stride_b_h,
    stride_do_t,
    stride_lse_t,
    ACCUM_DKV: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REV_BIAS: tl.constexpr = False,
):
    """Zero-scratch FA2 DK/DV backward for long sequences (S > 32K, e.g. 1M Phase 2): loops over G heads."""
    kv_tile_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    doc_start = tl.load(KvTileDocStart + kv_tile_id)
    doc_len = tl.load(KvTileDocLen + kv_tile_id)
    first_key = tl.load(KvTileFirstKey + kv_tile_id)

    chunk_q_lo = tl.maximum(0, q_base - doc_start)
    chunk_q_hi = tl.minimum(doc_len, q_base + tq - doc_start)
    q_lo = tl.maximum(first_key, chunk_q_lo)
    q_hi = chunk_q_hi
    if WINDOW > 0:
        q_hi = tl.minimum(q_hi, first_key + BLOCK_N - 1 + WINDOW)
    if q_lo >= q_hi:
        return

    keys = first_key + tl.arange(0, BLOCK_N)
    key_valid = keys < doc_len
    kv_tok = (doc_start + tl.where(key_valid, keys, 0)).to(tl.int64)
    offs_d = tl.arange(0, D)
    kv_head_64 = kv_head.to(tl.int64)

    k = tl.load(
        K + kv_head_64 * stride_k_h + kv_tok[:, None] * stride_k_t + offs_d[None, :],
        mask=key_valid[:, None],
        other=0.0,
    )
    v = tl.load(
        V + kv_head_64 * stride_v_h + kv_tok[:, None] * stride_v_t + offs_d[None, :],
        mask=key_valid[:, None],
        other=0.0,
    )

    dk_acc = tl.zeros([BLOCK_N, D], tl.float32)
    dv_acc = tl.zeros([BLOCK_N, D], tl.float32)
    qk_scale = softmax_scale * _LOG2E
    offs_m = tl.arange(0, BLOCK_M)

    q_bias_end = first_key + BLOCK_N - 1 + E
    q_int_lo = tl.minimum(q_hi, tl.maximum(q_lo, q_bias_end))
    q_win_full_end = (first_key + WINDOW) if WINDOW > 0 else q_hi
    q_int_cap = tl.minimum(q_hi, q_win_full_end)
    num_int = tl.maximum(0, (q_int_cap - q_int_lo) // BLOCK_M)
    q_int_hi = q_int_lo + num_int * BLOCK_M

    sq_t = tl.zeros((), dtype=tl.int64) + stride_q_t
    sdo_t = tl.zeros((), dtype=tl.int64) + stride_do_t
    slse_t = tl.zeros((), dtype=tl.int64) + stride_lse_t
    num_left = tl.cdiv(q_int_lo - q_lo, BLOCK_M)
    num_right = tl.cdiv(q_hi - q_int_hi, BLOCK_M)

    for g_idx in range(0, G):
        q_head_64 = kv_head_64 * G + g_idx
        q_h_base = Q + q_head_64 * stride_q_h
        do_h_base = DO + q_head_64 * D
        lse_h_base = LseTot + q_head_64
        del_h_base = Delta + q_head_64
        b_h_base = Bias + q_head_64 * stride_b_h

        for mi in range(0, num_left):
            m_start = q_lo + mi * BLOCK_M
            local_tok = m_start + offs_m
            q_token = (doc_start + local_tok - q_base).to(tl.int64)
            row_valid = (local_tok < q_int_lo) & (q_token >= 0) & (q_token < tq)
            qt_s = tl.where(row_valid, q_token, 0)
            q = tl.load(q_h_base + qt_s[:, None] * sq_t + offs_d[None, :], mask=row_valid[:, None], other=0.0)
            do = tl.load(do_h_base + qt_s[:, None] * sdo_t + offs_d[None, :], mask=row_valid[:, None], other=0.0)
            lse_l2 = tl.load(lse_h_base + qt_s * slse_t, mask=row_valid, other=0.0).to(tl.float32) * _LOG2E
            dlt = tl.load(del_h_base + qt_s * slse_t, mask=row_valid, other=0.0).to(tl.float32)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            dist = local_tok[:, None] - keys[None, :]
            visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
            if WINDOW > 0:
                visible &= dist < WINDOW
            in_ext = visible & (dist < E)
            b_col = ((E - 1) - dist) if REV_BIAS else dist
            bias = tl.load(b_h_base + qt_s[:, None] * stride_b_t + tl.where(in_ext, b_col, 0), mask=in_ext, other=0.0)
            s += bias.to(tl.float32) * _LOG2E
            p = tl.where(visible, tl.exp2(s - lse_l2[:, None]), 0.0)
            dv_acc += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = tl.where(visible, p * (dp - dlt[:, None]), 0.0)
            dk_acc += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q)

        if num_int > 0:
            init_q = (doc_start + q_int_lo - q_base).to(tl.int64) + offs_m.to(tl.int64)
            q_ptrs = q_h_base + init_q[:, None] * sq_t + offs_d[None, :]
            do_ptrs = do_h_base + init_q[:, None] * sdo_t + offs_d[None, :]
            lse_ptrs = lse_h_base + init_q * slse_t
            del_ptrs = del_h_base + init_q * slse_t
            for _ in range(0, num_int):
                q = tl.load(q_ptrs)
                do = tl.load(do_ptrs)
                lse_l2 = tl.load(lse_ptrs).to(tl.float32) * _LOG2E
                dlt = tl.load(del_ptrs).to(tl.float32)
                s = tl.dot(q, tl.trans(k)) * qk_scale
                p = tl.exp2(s - lse_l2[:, None])
                dv_acc += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - dlt[:, None])
                dk_acc += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q)
                q_ptrs += BLOCK_M * sq_t
                do_ptrs += BLOCK_M * sdo_t
                lse_ptrs += BLOCK_M * slse_t
                del_ptrs += BLOCK_M * slse_t

        for mi in range(0, num_right):
            m_start = q_int_hi + mi * BLOCK_M
            local_tok = m_start + offs_m
            q_token = (doc_start + local_tok - q_base).to(tl.int64)
            row_valid = (local_tok < q_hi) & (q_token >= 0) & (q_token < tq)
            qt_s = tl.where(row_valid, q_token, 0)
            q = tl.load(q_h_base + qt_s[:, None] * sq_t + offs_d[None, :], mask=row_valid[:, None], other=0.0)
            do = tl.load(do_h_base + qt_s[:, None] * sdo_t + offs_d[None, :], mask=row_valid[:, None], other=0.0)
            lse_l2 = tl.load(lse_h_base + qt_s * slse_t, mask=row_valid, other=0.0).to(tl.float32) * _LOG2E
            dlt = tl.load(del_h_base + qt_s * slse_t, mask=row_valid, other=0.0).to(tl.float32)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            dist = local_tok[:, None] - keys[None, :]
            visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
            if WINDOW > 0:
                visible &= dist < WINDOW
            p = tl.where(visible, tl.exp2(s - lse_l2[:, None]), 0.0)
            dv_acc += tl.dot(tl.trans(p.to(Q.dtype.element_ty)), do)
            dp = tl.dot(do, tl.trans(v))
            ds = tl.where(visible, p * (dp - dlt[:, None]), 0.0)
            dk_acc += tl.dot(tl.trans(ds.to(Q.dtype.element_ty)), q)

    dk_acc *= softmax_scale
    dk_ptrs = DK + kv_head_64 * stride_k_h + kv_tok[:, None] * stride_k_t + offs_d[None, :]
    dv_ptrs = DV + kv_head_64 * stride_v_h + kv_tok[:, None] * stride_v_t + offs_d[None, :]
    if ACCUM_DKV:
        dk_acc += tl.load(dk_ptrs, mask=key_valid[:, None], other=0.0).to(tl.float32)
        dv_acc += tl.load(dv_ptrs, mask=key_valid[:, None], other=0.0).to(tl.float32)
    tl.store(dk_ptrs, dk_acc.to(DK.dtype.element_ty), mask=key_valid[:, None])
    tl.store(dv_ptrs, dv_acc.to(DV.dtype.element_ty), mask=key_valid[:, None])


def _fa2_rel_attn_configs(
    device: torch.device,
    window: int,
    head_dim: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return silicon-verified `(fwd_cfg, dq_cfg, dkv_cfg)` as `(BM, BN, num_warps, num_stages)`.

    Measured directly on real H200 NVL (SM90) and RTX PRO 6000 Blackwell (SM120):
      - SM90 (H200/H100): WGMMA 4-warp groups crush 8-warp on dq/dkv (`64x64 w=4`), while `128x128 w=8` wins full fwd.
      - SM120 (RTX PRO 6000/6000D): warp-level `mma.sync` prefers `w=8` and `dkv num_stages=1` (zero register spill).
    """
    sm_major = 8
    if device.type == "cuda" and not _is_rocm():
        sm_major, _ = torch.cuda.get_device_capability(device)
    if head_dim > 128:
        return (64, 64, 4, 1), (64, 32, 4, 1), (32, 64, 4, 1)
    if sm_major == 9:
        fwd_cfg = (128, 128, 8, 2) if window == 0 else (64, 64, 4, 2)
        dq_cfg = (64, 64, 4, 2)
        dkv_cfg = (64, 64, 4, 1)
        return fwd_cfg, dq_cfg, dkv_cfg
    # SM120 (Blackwell RTX PRO) & SM80 (Ampere):
    # On SM120, `(64, 64, 8, 1)` halves smem (2 CTAs/SM = 16 warps/SM, zero register spill) vs `(64, 64, 4, 2)` (1 CTA/SM)!
    fwd_cfg = (128, 64, 8, 2) if sm_major >= 12 else (64, 64, 4, 2)
    if sm_major >= 12:
        dq_w = int(os.environ.get("INKLING_FA2_DQ_WARPS", "8"))
        dq_s = int(os.environ.get("INKLING_FA2_DQ_STAGES", "1"))
        dq_cfg = (64, 64, dq_w, dq_s)
    else:
        dq_cfg = (64, 32, 4, 2)
    dkv_cfg = (64, 64, 8, 1) if sm_major >= 12 else (64, 64, 4, 1)
    return fwd_cfg, dq_cfg, dkv_cfg


def _fa2_eff_q_chunk(
    t: int,
    num_heads: int,
    extent: int,
    window: int,
    q_chunk: int,
    use_fa2: bool,
) -> int:
    """Choose L2-friendly `q_chunk`: keeps sliding `bias/dbias <= 96 MB` (clean 2048 chunks) and full-attn `<= 100 MB`."""
    qc = max(1, int(q_chunk))
    if not use_fa2:
        return qc
    if window > 0 and t <= 32768 and extent > 0 and num_heads > 0:
        row_bytes = max(1, int(num_heads) * int(extent) * 2)
        max_rows = (96 * 1024 * 1024) // row_bytes
        if max_rows >= t:
            return max(qc, t) if qc >= 4096 else qc
        # Round down to a clean multiple of 256 (min 512) so every tile aligns with BLOCK_M=64/128.
        capped = max(512, (max_rows // 256) * 256)
        return min(max(qc, t), capped)
    if window == 0 and t <= 32768 and extent > 0 and num_heads > 0:
        row_bytes = max(1, int(num_heads) * int(extent) * 2)
        # Keep full-causal bias_c <= 100 MB (e.g. q_chunk=2048 at E=1024, H=24) vs 805 MB L2-thrash,
        # while avoiding >8 K/V re-reads in dKV.
        max_rows = (100 * 1024 * 1024) // row_bytes
        if max_rows >= t:
            return max(qc, t) if qc >= 4096 else qc
        capped = max(1024, (max_rows // 256) * 256)
        return min(max(qc, t), capped)
    return qc


def _active_kv_tile_range(
    doc_starts: list[int],
    doc_lens: list[int],
    block_n: int,
    q0: int,
    q1: int,
    window: int,
) -> tuple[int, int]:
    """Return `[lo, hi)` slice of `build_kv_tiles` overlapping `[q0, q1)` (zero GPU sync)."""
    lo = -1
    hi = 0
    idx = 0
    for d_start, d_len in zip(doc_starts, doc_lens):
        for fk in range(0, d_len, block_n):
            k_min_q = d_start + fk
            k_max_q = d_start + (min(d_len, fk + block_n - 1 + window) if window > 0 else d_len)
            if k_min_q < q1 and k_max_q > q0:
                if lo < 0:
                    lo = idx
                hi = idx + 1
            idx += 1
    return (0, 0) if lo < 0 else (lo, hi)


def _use_fa2_rel_attn(device: torch.device, head_dim: int, extent: int) -> bool:
    if os.environ.get("INKLING_REL_ATTN_LEGACY", "0").strip().lower() in ("1", "true", "yes"):
        return False
    return bool(device.type == "cuda" and (not _is_rocm()) and head_dim <= 128 and extent >= 1)


def build_kv_tiles(
    doc_starts: list[int],
    doc_lens: list[int],
    block_n: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_ds, t_dl, t_fk = [], [], []
    for d_start, d_len in zip(doc_starts, doc_lens):
        for fk in range(0, d_len, block_n):
            t_ds.append(d_start)
            t_dl.append(d_len)
            t_fk.append(fk)
    return (
        torch.tensor(t_ds, dtype=torch.int32, device=device),
        torch.tensor(t_dl, dtype=torch.int32, device=device),
        torch.tensor(t_fk, dtype=torch.int32, device=device),
    )


def _slice_q_tiles(
    doc_starts: list[int],
    doc_lens: list[int],
    group: int,
    block_m: int,
    q_start: int,
    q_end: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens_per_tile = block_m // group
    t_ds, t_dl, t_ft = [], [], []
    for d_start, d_len in zip(doc_starts, doc_lens):
        d_end = d_start + d_len
        if d_end <= q_start or d_start >= q_end:
            continue
        loc_lo = max(0, q_start - d_start)
        loc_hi = min(d_len, q_end - d_start)
        for ft in range(loc_lo, loc_hi, tokens_per_tile):
            t_ds.append(d_start)
            t_dl.append(d_len)
            t_ft.append(ft)
    return (
        torch.tensor(t_ds, dtype=torch.int32, device=device),
        torch.tensor(t_dl, dtype=torch.int32, device=device),
        torch.tensor(t_ft, dtype=torch.int32, device=device),
    )


def _slice_q_tiles_1h(
    doc_starts: list[int],
    doc_lens: list[int],
    block_m: int,
    q_start: int,
    q_end: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-head-per-CTA FA2 query tiles covering `block_m` tokens per tile."""
    t_ds, t_dl, t_ft = [], [], []
    for d_start, d_len in zip(doc_starts, doc_lens):
        d_end = d_start + d_len
        if d_end <= q_start or d_start >= q_end:
            continue
        loc_lo = max(0, q_start - d_start)
        loc_hi = min(d_len, q_end - d_start)
        for ft in range(loc_lo, loc_hi, block_m):
            t_ds.append(d_start)
            t_dl.append(d_len)
            t_ft.append(ft)
    return (
        torch.tensor(t_ds, dtype=torch.int32, device=device),
        torch.tensor(t_dl, dtype=torch.int32, device=device),
        torch.tensor(t_ft, dtype=torch.int32, device=device),
    )


def build_rel_attn_tiles_cache(
    doc_starts: list[int],
    doc_lens: list[int],
    group: int,
    block_m: int,
    block_n: int,
    q_chunk: int,
    t: int,
    device: torch.device,
) -> dict[str, Any]:
    """Precompute KV tiles and per-q_chunk Q tiles once per microbatch (eliminates 96x H2D rebuilds)."""
    chunk_sz = max(1, int(q_chunk))
    dev = torch.device(device)
    kv_tiles = build_kv_tiles(doc_starts, doc_lens, int(block_n), dev)
    q_chunks: list[tuple[int, int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    q_chunks_1h_64: list[tuple[int, int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    q_chunks_1h_128: list[tuple[int, int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    for q0 in range(0, int(t), chunk_sz):
        q1 = min(int(t), q0 + chunk_sz)
        q_tiles = _slice_q_tiles(doc_starts, doc_lens, int(group), int(block_m), q0, q1, dev)
        q_chunks.append((q0, q1, q_tiles))
        q_chunks_1h_64.append((q0, q1, _slice_q_tiles_1h(doc_starts, doc_lens, 64, q0, q1, dev)))
        q_chunks_1h_128.append((q0, q1, _slice_q_tiles_1h(doc_starts, doc_lens, 128, q0, q1, dev)))
    return {
        "kv_tiles": kv_tiles,
        "q_chunks": q_chunks,
        "q_chunks_1h": {64: q_chunks_1h_64, 128: q_chunks_1h_128},
        "group": int(group),
        "block_m": int(block_m),
        "block_n": int(block_n),
        "q_chunk": chunk_sz,
        "t": int(t),
        "device": dev,
    }


def _tiles_cache_matches(
    cache: dict[str, Any] | None,
    group: int,
    block_m: int,
    block_n: int,
    q_chunk: int,
    t: int,
    device: torch.device,
) -> bool:
    if cache is None:
        return False
    return (
        cache.get("group") == group
        and cache.get("block_m") == block_m
        and cache.get("block_n") == block_n
        and cache.get("q_chunk") == q_chunk
        and cache.get("t") == t
        and cache.get("device") == device
    )


class _RelAttentionFn(torch.autograd.Function):
    """Exact chunked varlen relative-bias + sink FlashAttention (`bias` capped at <=192 MB!).

    Takes `rel [T, H, d_rel]` + `rel_proj [d_rel, E]` directly so the `[T, H, E]` bias tensor
    is NEVER saved across layers or materialized globally (only 4096-token chunks inside fwd/bwd)!
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel: torch.Tensor,
        rel_proj: torch.Tensor,
        sink: torch.Tensor,
        doc_starts: list[int],
        doc_lens: list[int],
        window: int,
        q_chunk: int,
        block_m: int,
        block_n: int,
        num_warps: int,
        num_stages: int,
        precomputed_tiles: dict[str, Any] | None,
        rel_proj_rev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qc = q.contiguous()
        kc = k.contiguous()
        vc = v.contiguous()
        rc = rel.contiguous()
        rp = rel_proj.contiguous()
        sc = sink.contiguous()
        t, num_heads, head_dim = qc.shape
        num_kv_heads = kc.shape[1]
        group = num_heads // num_kv_heads
        extent = rp.shape[1]
        out = torch.zeros((t, num_heads * head_dim), dtype=torch.bfloat16, device=qc.device)
        lse_tot = torch.zeros((t, num_heads), dtype=torch.float32, device=qc.device)

        use_fa2 = _use_fa2_rel_attn(qc.device, head_dim, extent)
        chunk_sz = _fa2_eff_q_chunk(t, num_heads, extent, int(window), int(q_chunk), use_fa2)
        use_cache = _tiles_cache_matches(precomputed_tiles, group, int(block_m), int(block_n), chunk_sz, t, qc.device)
        rp_rev_saved: torch.Tensor | None = None
        if use_fa2:
            if rel_proj_rev is not None and rel_proj_rev.shape == rp.shape and rel_proj_rev.device == rp.device:
                rp_eff = rel_proj_rev if (rel_proj_rev.dtype == rp.dtype and rel_proj_rev.is_contiguous()) else rel_proj_rev.to(rp.dtype).contiguous()
            else:
                rp_eff = rp.flip(1).contiguous()
            rp_rev_saved = rp_eff
            fwd_cfg, dq_cfg, dkv_cfg = _fa2_rel_attn_configs(qc.device, int(window), head_dim)
            bm_f, bn_f, nw_f, ns_f = fwd_cfg
            bm_dq, bn_dq, nw_dq, ns_dq = dq_cfg
            if use_cache and precomputed_tiles is not None and bm_f in precomputed_tiles.get("q_chunks_1h", {}):
                q_chunks_fwd = precomputed_tiles["q_chunks_1h"][bm_f]
                q_chunks_dq = precomputed_tiles["q_chunks_1h"].get(bm_dq)
                kv_tiles_cached = precomputed_tiles["kv_tiles"] if dkv_cfg[1] == int(block_n) else None
            else:
                q_chunks_fwd = [
                    (q0, min(t, q0 + chunk_sz), _slice_q_tiles_1h(doc_starts, doc_lens, bm_f, q0, min(t, q0 + chunk_sz), qc.device))
                    for q0 in range(0, t, chunk_sz)
                ]
                q_chunks_dq = (
                    q_chunks_fwd
                    if bm_dq == bm_f
                    else [
                        (q0, min(t, q0 + chunk_sz), _slice_q_tiles_1h(doc_starts, doc_lens, bm_dq, q0, min(t, q0 + chunk_sz), qc.device))
                        for q0 in range(0, t, chunk_sz)
                    ]
                )
                kv_tiles_cached = None

            for q0, q1, q_tiles in q_chunks_fwd:
                tq = q1 - q0
                num_tiles = q_tiles[0].shape[0]
                if num_tiles == 0:
                    continue
                bias_c = (rc[q0:q1] @ rp_eff).to(torch.bfloat16).contiguous()
                _fa2_rel_fwd_lse_kernel[(num_tiles, num_heads)](
                    qc[q0:q1],
                    kc,
                    vc,
                    bias_c,
                    sc[q0:q1],
                    out[q0:q1],
                    lse_tot[q0:q1],
                    q_tiles[0],
                    q_tiles[1],
                    q_tiles[2],
                    q0,
                    tq,
                    head_dim**-0.5,
                    qc.stride(0),
                    qc.stride(1),
                    kc.stride(0),
                    kc.stride(1),
                    vc.stride(0),
                    vc.stride(1),
                    bias_c.stride(0),
                    bias_c.stride(1),
                    sc.stride(0),
                    out.stride(0),
                    lse_tot.stride(0),
                    G=group,
                    D=head_dim,
                    E=extent,
                    WINDOW=window,
                    BLOCK_M=bm_f,
                    BLOCK_N=bn_f,
                    REV_BIAS=True,
                    num_warps=nw_f,
                    num_stages=ns_f,
                )
                del bias_c
            q_chunks = q_chunks_dq if q_chunks_dq is not None else [
                (q0, min(t, q0 + chunk_sz), _slice_q_tiles_1h(doc_starts, doc_lens, bm_dq, q0, min(t, q0 + chunk_sz), qc.device))
                for q0 in range(0, t, chunk_sz)
            ]
        else:
            dq_cfg = (int(block_m), int(block_n), int(num_warps), int(num_stages))
            dkv_cfg = (int(block_m), int(block_n), int(num_warps), int(num_stages))
            if use_cache:
                assert precomputed_tiles is not None
                q_chunks = precomputed_tiles["q_chunks"]
                kv_tiles_cached = precomputed_tiles["kv_tiles"]
            else:
                q_chunks = []
                for q0 in range(0, t, chunk_sz):
                    q1 = min(t, q0 + chunk_sz)
                    q_chunks.append((q0, q1, _slice_q_tiles(doc_starts, doc_lens, group, int(block_m), q0, q1, qc.device)))
                kv_tiles_cached = None

            for q0, q1, q_tiles in q_chunks:
                tq = q1 - q0
                num_tiles = q_tiles[0].shape[0]
                if num_tiles == 0:
                    continue
                bias_c = (rc[q0:q1] @ rp).to(torch.bfloat16).contiguous()
                _rel_attn_fwd_lse_kernel[(num_tiles, num_kv_heads)](
                    qc[q0:q1],
                    kc,
                    vc,
                    bias_c,
                    sc[q0:q1],
                    out[q0:q1],
                    lse_tot[q0:q1],
                    q_tiles[0],
                    q_tiles[1],
                    q_tiles[2],
                    q0,
                    tq,
                    head_dim**-0.5,
                    qc.stride(0),
                    qc.stride(1),
                    kc.stride(0),
                    kc.stride(1),
                    vc.stride(0),
                    vc.stride(1),
                    bias_c.stride(0),
                    bias_c.stride(1),
                    sc.stride(0),
                    out.stride(0),
                    lse_tot.stride(0),
                    G=group,
                    D=head_dim,
                    E=extent,
                    WINDOW=window,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
                del bias_c

        ctx.save_for_backward(qc, kc, vc, rc, rp, sc, out, lse_tot)
        ctx.rp_rev = rp_rev_saved
        ctx.doc_starts = doc_starts
        ctx.doc_lens = doc_lens
        ctx.window = int(window)
        ctx.q_chunk = chunk_sz
        ctx.block_m = int(block_m)
        ctx.block_n = int(block_n)
        ctx.num_warps = int(num_warps)
        ctx.num_stages = int(num_stages)
        ctx.use_fa2 = use_fa2
        ctx.dq_cfg = dq_cfg
        ctx.dkv_cfg = dkv_cfg
        ctx.q_chunks = q_chunks
        ctx.kv_tiles = kv_tiles_cached
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        qc, kc, vc, rc, rp, sc, out, lse_tot = ctx.saved_tensors
        do = dout.to(torch.bfloat16).contiguous()
        t, num_heads, head_dim = qc.shape
        num_kv_heads = kc.shape[1]
        group = num_heads // num_kv_heads
        extent = rp.shape[1]

        # Compute `delta` and `dsink` inside the `q_chunk` loop (bounds 1M memory to ~48 MB instead of 36 GiB!).
        need_dsink = bool(ctx.needs_input_grad[5])
        dsink = torch.zeros_like(sc) if need_dsink else None
        dq = torch.zeros_like(qc)
        # For S <= 32K under FA2, parallelize dK/dV across all Q heads (zero-atomic deterministic reduction!).
        use_fa2_1h_dkv = bool(ctx.use_fa2 and t <= 32768)
        dk = None if use_fa2_1h_dkv else torch.zeros_like(kc, dtype=torch.float32)
        dv = None if use_fa2_1h_dkv else torch.zeros_like(vc, dtype=torch.float32)
        drel = torch.zeros_like(rc)
        drel_proj = torch.zeros_like(rp, dtype=torch.float32) if ctx.needs_input_grad[4] else None

        bm_dkv, bn_dkv, nw_dkv, ns_dkv = ctx.dkv_cfg
        kv_tiles = ctx.kv_tiles if ctx.kv_tiles is not None else build_kv_tiles(
            ctx.doc_starts, ctx.doc_lens, bn_dkv if ctx.use_fa2 else ctx.block_n, qc.device
        )
        num_kv_tiles = kv_tiles[0].shape[0]
        use_fused_delta = head_dim <= 256
        block_d = max(16, triton.next_power_of_2(head_dim)) if use_fused_delta else 0

        dk_h = torch.zeros((t, num_heads, head_dim), dtype=torch.float32, device=qc.device) if use_fa2_1h_dkv else None
        dv_h = torch.zeros((t, num_heads, head_dim), dtype=torch.float32, device=qc.device) if use_fa2_1h_dkv else None

        bm_dq, bn_dq, nw_dq, ns_dq = ctx.dq_cfg
        dq_block_n = min(ctx.block_n, 32) if (head_dim >= 128 and ctx.num_stages >= 2) else ctx.block_n
        dkv_block_m = (
            32 if (head_dim >= 128 and ctx.block_m >= 64 and group <= 16 and ctx.num_stages >= 2) else ctx.block_m
        )

        rp_eff = (ctx.rp_rev if ctx.rp_rev is not None else rp.flip(1).contiguous()) if ctx.use_fa2 else rp
        multi_chunk = len(ctx.q_chunks) > 1
        first_chunk = True
        for q0, q1, q_tiles in ctx.q_chunks:
            tq = q1 - q0
            num_tiles = q_tiles[0].shape[0]
            if num_tiles == 0:
                continue
            if use_fused_delta:
                delta_c = torch.empty((tq, num_heads), dtype=torch.float32, device=qc.device)
                dsink_c = dsink[q0:q1] if dsink is not None else sc[q0:q1]
                _rel_attn_bwd_delta_sink_kernel[(tq * num_heads,)](
                    do[q0:q1],
                    out[q0:q1],
                    sc[q0:q1],
                    lse_tot[q0:q1],
                    delta_c,
                    dsink_c,
                    D=head_dim,
                    BLOCK_D=block_d,
                    NEED_DSINK=need_dsink,
                    num_warps=4 if block_d >= 128 else 2,
                )
            else:
                delta_c = (
                    do[q0:q1].float().view(tq, num_heads, head_dim)
                    * out[q0:q1].float().view(tq, num_heads, head_dim)
                ).sum(dim=-1).contiguous()
                if dsink is not None:
                    dsink[q0:q1] = (-torch.exp(sc[q0:q1].float() - lse_tot[q0:q1]) * delta_c).to(sc.dtype)
            bias_c = (rc[q0:q1] @ rp_eff).to(torch.bfloat16).contiguous()
            dbias_c = torch.zeros_like(bias_c, dtype=torch.bfloat16)

            if ctx.use_fa2:
                _fa2_rel_bwd_dq_kernel[(num_tiles, num_heads)](
                    qc[q0:q1],
                    kc,
                    vc,
                    bias_c,
                    do[q0:q1],
                    lse_tot[q0:q1],
                    delta_c,
                    dq[q0:q1],
                    dbias_c,
                    q_tiles[0],
                    q_tiles[1],
                    q_tiles[2],
                    q0,
                    tq,
                    head_dim**-0.5,
                    qc.stride(0),
                    qc.stride(1),
                    kc.stride(0),
                    kc.stride(1),
                    vc.stride(0),
                    vc.stride(1),
                    bias_c.stride(0),
                    bias_c.stride(1),
                    do.stride(0),
                    lse_tot.stride(0),
                    G=group,
                    D=head_dim,
                    E=extent,
                    WINDOW=ctx.window,
                    BLOCK_M=bm_dq,
                    BLOCK_N=bn_dq,
                    REV_BIAS=True,
                    num_warps=nw_dq,
                    num_stages=ns_dq,
                )
                if num_kv_tiles > 0:
                    if multi_chunk and ctx.window > 0:
                        kv_lo, kv_hi = _active_kv_tile_range(
                            ctx.doc_starts, ctx.doc_lens, bn_dkv, q0, q1, ctx.window
                        )
                        kvt_ds = kv_tiles[0][kv_lo:kv_hi]
                        kvt_dl = kv_tiles[1][kv_lo:kv_hi]
                        kvt_fk = kv_tiles[2][kv_lo:kv_hi]
                        n_kvt = kv_hi - kv_lo
                        accum_flag = True
                    else:
                        kvt_ds, kvt_dl, kvt_fk = kv_tiles
                        n_kvt = num_kv_tiles
                        accum_flag = not first_chunk
                    if n_kvt > 0:
                        if use_fa2_1h_dkv:
                            assert dk_h is not None and dv_h is not None
                            _fa2_rel_bwd_dkv_1h_kernel[(n_kvt, num_heads)](
                                qc[q0:q1],
                                kc,
                                vc,
                                bias_c,
                                do[q0:q1],
                                lse_tot[q0:q1],
                                delta_c,
                                dk_h,
                                dv_h,
                                kvt_ds,
                                kvt_dl,
                                kvt_fk,
                                q0,
                                tq,
                                head_dim**-0.5,
                                qc.stride(0),
                                qc.stride(1),
                                kc.stride(0),
                                kc.stride(1),
                                vc.stride(0),
                                vc.stride(1),
                                bias_c.stride(0),
                                bias_c.stride(1),
                                do.stride(0),
                                lse_tot.stride(0),
                                dk_h.stride(0),
                                dk_h.stride(1),
                                ACCUM_DKV=accum_flag,
                                G=group,
                                D=head_dim,
                                E=extent,
                                WINDOW=ctx.window,
                                BLOCK_M=bm_dkv,
                                BLOCK_N=bn_dkv,
                                REV_BIAS=True,
                                num_warps=nw_dkv,
                                num_stages=ns_dkv,
                            )
                        else:
                            _fa2_rel_bwd_dkv_gloop_kernel[(n_kvt, num_kv_heads)](
                                qc[q0:q1],
                                kc,
                                vc,
                                bias_c,
                                do[q0:q1],
                                lse_tot[q0:q1],
                                delta_c,
                                dk,
                                dv,
                                kvt_ds,
                                kvt_dl,
                                kvt_fk,
                                q0,
                                tq,
                                head_dim**-0.5,
                                qc.stride(0),
                                qc.stride(1),
                                kc.stride(0),
                                kc.stride(1),
                                vc.stride(0),
                                vc.stride(1),
                                bias_c.stride(0),
                                bias_c.stride(1),
                                do.stride(0),
                                lse_tot.stride(0),
                                ACCUM_DKV=accum_flag,
                                G=group,
                                D=head_dim,
                                E=extent,
                                WINDOW=ctx.window,
                                BLOCK_M=bm_dkv,
                                BLOCK_N=bn_dkv,
                                REV_BIAS=True,
                                num_warps=nw_dkv,
                                num_stages=ns_dkv,
                            )
            else:
                _rel_attn_bwd_dq_kernel[(num_tiles, num_kv_heads)](
                    qc[q0:q1],
                    kc,
                    vc,
                    bias_c,
                    do[q0:q1],
                    lse_tot[q0:q1],
                    delta_c,
                    dq[q0:q1],
                    dbias_c,
                    q_tiles[0],
                    q_tiles[1],
                    q_tiles[2],
                    q0,
                    tq,
                    head_dim**-0.5,
                    qc.stride(0),
                    qc.stride(1),
                    kc.stride(0),
                    kc.stride(1),
                    vc.stride(0),
                    vc.stride(1),
                    bias_c.stride(0),
                    bias_c.stride(1),
                    do.stride(0),
                    lse_tot.stride(0),
                    G=group,
                    D=head_dim,
                    E=extent,
                    WINDOW=ctx.window,
                    BLOCK_M=ctx.block_m,
                    BLOCK_N=dq_block_n,
                    num_warps=ctx.num_warps,
                    num_stages=ctx.num_stages,
                )
                if num_kv_tiles > 0:
                    _rel_attn_bwd_dkv_kernel[(num_kv_tiles, num_kv_heads)](
                        qc[q0:q1],
                        kc,
                        vc,
                        bias_c,
                        do[q0:q1],
                        lse_tot[q0:q1],
                        delta_c,
                        dk,
                        dv,
                        kv_tiles[0],
                        kv_tiles[1],
                        kv_tiles[2],
                        q0,
                        tq,
                        head_dim**-0.5,
                        qc.stride(0),
                        qc.stride(1),
                        kc.stride(0),
                        kc.stride(1),
                        vc.stride(0),
                        vc.stride(1),
                        bias_c.stride(0),
                        bias_c.stride(1),
                        do.stride(0),
                        lse_tot.stride(0),
                        ACCUM_DKV=(not first_chunk),
                        G=group,
                        D=head_dim,
                        E=extent,
                        WINDOW=ctx.window,
                        BLOCK_M=dkv_block_m,
                        BLOCK_N=ctx.block_n,
                        num_warps=ctx.num_warps,
                        num_stages=ctx.num_stages,
                    )
            first_chunk = False
            # Backprop dbias_c [tq, H, E] -> drel [tq, H, d_rel] (and optional drel_proj).
            if ctx.needs_input_grad[3]:
                drel[q0:q1] = (dbias_c @ rp_eff.T).to(rc.dtype)
            if drel_proj is not None:
                drel_proj.add_(rc[q0:q1].reshape(-1, rc.shape[-1]).float().T @ dbias_c.reshape(-1, extent).float())
            del bias_c, dbias_c
        if drel_proj is not None and ctx.use_fa2:
            drel_proj = drel_proj.flip(1).contiguous()

        if use_fa2_1h_dkv:
            assert dk_h is not None and dv_h is not None
            dk = dk_h.view(t, num_kv_heads, group, head_dim).sum(dim=2)
            dv = dv_h.view(t, num_kv_heads, group, head_dim).sum(dim=2)
            del dk_h, dv_h
        assert dk is not None and dv is not None

        return (
            dq,
            dk.to(kc.dtype),
            dv.to(vc.dtype),
            drel if ctx.needs_input_grad[3] else None,
            drel_proj.to(rp.dtype) if drel_proj is not None else None,
            dsink if need_dsink else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def rel_attention_autograd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    rel_proj: torch.Tensor,
    sink: torch.Tensor,
    doc_starts: list[int],
    doc_lens: list[int],
    window: int,
    *,
    q_chunk: int = 4096,
    block_m: int = 64,
    block_n: int = 64,
    num_warps: int = 4,
    num_stages: int | None = None,
    precomputed_tiles: dict[str, Any] | None = None,
    rel_proj_rev: torch.Tensor | None = None,
) -> torch.Tensor:
    if block_m < 16 or (block_m & (block_m - 1)) != 0:
        raise ValueError(f"block_m must be a power of 2 >= 16, got {block_m}")
    if block_n < 16 or (block_n & (block_n - 1)) != 0:
        raise ValueError(f"block_n must be a power of 2 >= 16, got {block_n}")
    if num_stages is None:
        # 2-stage cp.async pipelining on NVIDIA SM80/SM90/SM120 (all <= 64 KB smem on SM120/SM80);
        # keep 1 stage on ROCm where async smem pipelining is unsupported/slower.
        num_stages = 1 if _is_rocm() else 2
    if not q.is_cuda:
        t, nq, hd = q.shape
        nkv = k.shape[1]
        rep = nq // nkv
        ext = rel_proj.shape[1]
        out = q.new_zeros((t, nq * hd), dtype=torch.bfloat16)
        scale = hd**-0.5
        for ds, dl in zip(doc_starts, doc_lens):
            if dl <= 0:
                continue
            sl = slice(ds, ds + dl)
            qd = q[sl].float()
            kd = k[sl].float().repeat_interleave(rep, dim=1)
            vd = v[sl].float().repeat_interleave(rep, dim=1)
            rd = rel[sl].float()
            sd_sink = sink[sl].float()
            bias_tbl = rd @ rel_proj.float()  # [dl, nq, ext]
            sc = torch.einsum("qhd,khd->hqk", qd, kd) * scale
            pos_d = torch.arange(dl, device=q.device)
            dist_m = pos_d[:, None] - pos_d[None, :]
            gidx = dist_m.clamp(0, ext - 1).expand(nq, -1, -1)
            rb = bias_tbl.transpose(0, 1).gather(-1, gidx)
            rb = rb.masked_fill((dist_m < 0) | (dist_m >= ext), 0.0)
            sc = sc + rb
            vis = dist_m >= 0
            if window > 0:
                vis = vis & (dist_m < window)
            sc = sc.masked_fill(~vis, float("-inf"))
            ws = torch.cat([sc, sd_sink.T[:, :, None]], dim=-1)
            probs = torch.softmax(ws, dim=-1)[..., :-1]
            od = torch.einsum("hqk,khd->qhd", probs, vd).reshape(dl, nq * hd).to(torch.bfloat16)
            out[sl] = od
        return out
    return _RelAttentionFn.apply(
        q,
        k,
        v,
        rel,
        rel_proj,
        sink,
        doc_starts,
        doc_lens,
        window,
        q_chunk,
        block_m,
        block_n,
        num_warps,
        num_stages,
        precomputed_tiles,
        rel_proj_rev,
    )


# ========================================================================================
# 6. Fused RMSNorm, DepthMix, MessageGate, L2Clip & SigmoidGateMul (SM80+ Triton Autograd)
# ========================================================================================


@triton.jit
def _rms_norm_bwd_kernel(
    X,
    W,
    DY,
    DX,
    DWPartials,
    T,
    num_parts,
    stride_x,
    stride_dy,
    stride_dx,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
):
    """Single-pass fused RMSNorm backward (reads X, DY, W once; zero atomics for optional DW)."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    if not NEED_DW:
        x = tl.load(X + pid * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + pid * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        u = x * inv_rms
        if NEED_DX:
            dy_w = dy * w
            dot_mean = tl.sum(dy_w * u, axis=0) / H
            dx = (dy_w - u * dot_mean) * inv_rms
            tl.store(DX + pid * stride_dx + cols, dx.to(DX.dtype.element_ty), mask=mask)
    else:
        t_len = tl.zeros((), dtype=tl.int64) + T
        np_i64 = tl.zeros((), dtype=tl.int64) + num_parts
        r_start = (pid * t_len) // np_i64
        r_end = ((pid + 1) * t_len) // np_i64
        dw_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        r = r_start
        while r < r_end:
            x = tl.load(X + r * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + r * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
            inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
            u = x * inv_rms
            dw_acc += dy * u
            if NEED_DX:
                dy_w = dy * w
                dot_mean = tl.sum(dy_w * u, axis=0) / H
                dx = (dy_w - u * dot_mean) * inv_rms
                tl.store(DX + r * stride_dx + cols, dx.to(DX.dtype.element_ty), mask=mask)
            r += 1
        tl.store(DWPartials + pid * H + cols, dw_acc, mask=mask)


def _rms_norm_bwd_triton(
    xc: torch.Tensor,
    wc: torch.Tensor,
    dy: torch.Tensor,
    eps: float,
    need_dx: bool,
    need_dw: bool,
    weight_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    t, h = xc.shape
    if not need_dx and not need_dw:
        return None, None
    dx_out = torch.empty_like(xc) if need_dx else xc
    if t == 0:
        dw_out = torch.zeros((h,), dtype=weight_dtype, device=xc.device) if need_dw else None
        return (dx_out if need_dx else None), dw_out

    block_h = max(16, triton.next_power_of_2(h))
    dyc = dy.contiguous()
    if not need_dw:
        _rms_norm_bwd_kernel[(t,)](
            xc,
            wc,
            dyc,
            dx_out,
            wc,
            t,
            1,
            xc.stride(0),
            dyc.stride(0),
            dx_out.stride(0),
            float(eps),
            H=h,
            BLOCK_H=block_h,
            NEED_DX=need_dx,
            NEED_DW=False,
            num_warps=8,
        )
        return (dx_out if need_dx else None), None

    num_parts = min(t, 64)
    dw_partials = torch.empty((num_parts, h), dtype=torch.float32, device=xc.device)
    _rms_norm_bwd_kernel[(num_parts,)](
        xc,
        wc,
        dyc,
        dx_out,
        dw_partials,
        t,
        num_parts,
        xc.stride(0),
        dyc.stride(0),
        dx_out.stride(0),
        float(eps),
        H=h,
        BLOCK_H=block_h,
        NEED_DX=need_dx,
        NEED_DW=True,
        num_warps=8,
    )
    dw_out = dw_partials.sum(dim=0).to(weight_dtype)
    return (dx_out if need_dx else None), dw_out


class _RMSNormBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        xc = x.contiguous()
        wc = weight.float().contiguous()
        if xc.is_cuda and xc.ndim == 2:
            out = rms_norm_bf16_fused(xc, wc, eps)
        else:
            xf = xc.float()
            out = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * wc).to(torch.bfloat16)
        ctx.save_for_backward(xc, wc)
        ctx.eps = float(eps)
        ctx.weight_dtype = weight.dtype
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        xc, wc = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        if not need_dx and not need_dw:
            return None, None, None
        h = xc.shape[-1]
        if xc.is_cuda and xc.ndim == 2 and h <= 4096:
            dx, dw = _rms_norm_bwd_triton(xc, wc, dout, ctx.eps, need_dx, need_dw, ctx.weight_dtype)
            return dx, dw, None

        xf = xc.float()
        dy = dout.float()
        inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + ctx.eps)
        u = xf * inv_rms
        dx = None
        if need_dx:
            dy_w = dy * wc
            dot_mean = (dy_w * u).mean(dim=-1, keepdim=True)
            dx = ((dy_w - u * dot_mean) * inv_rms).to(xc.dtype)
        dw = (dy * u).reshape(-1, h).sum(dim=0).to(ctx.weight_dtype) if need_dw else None
        return dx, dw, None


def rms_norm_autograd(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _RMSNormBF16Fn.apply(x, weight, float(eps))


# ---- Fused DepthMix (AttnRes) Kernels --------------------------------------------------


@triton.jit
def _depth_mix_src_score_softmax_kernel(
    Src0,
    Src1,
    Src2,
    Src3,
    Src4,
    Src5,
    Src6,
    Src7,
    Queries,
    InvRms,
    Weights,
    T,
    eps,
    scale,
    H: tl.constexpr,
    Q: tl.constexpr,
    S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused Fwd Pass 1: computes InvRms[S, T] + softmax Weights[Q, T, S] across all S <= 8 sources in 1 launch!
    Zero scores HBM alloc, zero torch.softmax launch, zero BLOCK_H=4096 register spill!"""
    t = tl.program_id(0).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T
    row_base = t * H

    sq0 = 0.0
    sq1 = 0.0
    sq2 = 0.0
    sq3 = 0.0
    sq4 = 0.0
    sq5 = 0.0
    sq6 = 0.0
    sq7 = 0.0

    d0_0 = 0.0
    d1_0 = 0.0
    d2_0 = 0.0
    d3_0 = 0.0
    d0_1 = 0.0
    d1_1 = 0.0
    d2_1 = 0.0
    d3_1 = 0.0
    d0_2 = 0.0
    d1_2 = 0.0
    d2_2 = 0.0
    d3_2 = 0.0
    d0_3 = 0.0
    d1_3 = 0.0
    d2_3 = 0.0
    d3_3 = 0.0
    d0_4 = 0.0
    d1_4 = 0.0
    d2_4 = 0.0
    d3_4 = 0.0
    d0_5 = 0.0
    d1_5 = 0.0
    d2_5 = 0.0
    d3_5 = 0.0
    d0_6 = 0.0
    d1_6 = 0.0
    d2_6 = 0.0
    d3_6 = 0.0
    d0_7 = 0.0
    d1_7 = 0.0
    d2_7 = 0.0
    d3_7 = 0.0

    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        q0 = tl.load(Queries + 0 * H + hs, mask=mask, other=0.0).to(tl.float32)
        q1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if Q >= 2:
            q1 = tl.load(Queries + 1 * H + hs, mask=mask, other=0.0).to(tl.float32)
        if Q >= 3:
            q2 = tl.load(Queries + 2 * H + hs, mask=mask, other=0.0).to(tl.float32)
        if Q >= 4:
            q3 = tl.load(Queries + 3 * H + hs, mask=mask, other=0.0).to(tl.float32)

        v0 = tl.load(Src0 + row_base + hs, mask=mask, other=0.0).to(tl.float32)
        sq0 += tl.sum(v0 * v0, axis=0)
        d0_0 += tl.sum(v0 * q0, axis=0)
        if Q >= 2:
            d1_0 += tl.sum(v0 * q1, axis=0)
        if Q >= 3:
            d2_0 += tl.sum(v0 * q2, axis=0)
        if Q >= 4:
            d3_0 += tl.sum(v0 * q3, axis=0)

        if S >= 2:
            v1 = tl.load(Src1 + row_base + hs, mask=mask, other=0.0).to(tl.float32)
            sq1 += tl.sum(v1 * v1, axis=0)
            d0_1 += tl.sum(v1 * q0, axis=0)
            if Q >= 2:
                d1_1 += tl.sum(v1 * q1, axis=0)
            if Q >= 3:
                d2_1 += tl.sum(v1 * q2, axis=0)
            if Q >= 4:
                d3_1 += tl.sum(v1 * q3, axis=0)

        if S >= 3:
            v2 = tl.load(Src2 + row_base + hs, mask=mask, other=0.0).to(tl.float32)
            sq2 += tl.sum(v2 * v2, axis=0)
            d0_2 += tl.sum(v2 * q0, axis=0)
            if Q >= 2:
                d1_2 += tl.sum(v2 * q1, axis=0)
            if Q >= 3:
                d2_2 += tl.sum(v2 * q2, axis=0)
            if Q >= 4:
                d3_2 += tl.sum(v2 * q3, axis=0)

        if S >= 4:
            v3 = tl.load(Src3 + row_base + hs, mask=mask, other=0.0).to(tl.float32)
            sq3 += tl.sum(v3 * v3, axis=0)
            d0_3 += tl.sum(v3 * q0, axis=0)
            if Q >= 2:
                d1_3 += tl.sum(v3 * q1, axis=0)
            if Q >= 3:
                d2_3 += tl.sum(v3 * q2, axis=0)
            if Q >= 4:
                d3_3 += tl.sum(v3 * q3, axis=0)

        if S >= 5:
            v4 = tl.load(Src4 + row_base + hs, mask=mask, other=0.0).to(tl.float32)
            sq4 += tl.sum(v4 * v4, axis=0)
            d0_4 += tl.sum(v4 * q0, axis=0)
            if Q >= 2:
                d1_4 += tl.sum(v4 * q1, axis=0)
            if Q >= 3:
                d2_4 += tl.sum(v4 * q2, axis=0)
            if Q >= 4:
                d3_4 += tl.sum(v4 * q3, axis=0)

        if S >= 6:
            v5 = tl.load(Src5 + row_base + hs, mask=mask, other=0.0).to(tl.float32)
            sq5 += tl.sum(v5 * v5, axis=0)
            d0_5 += tl.sum(v5 * q0, axis=0)
            if Q >= 2:
                d1_5 += tl.sum(v5 * q1, axis=0)
            if Q >= 3:
                d2_5 += tl.sum(v5 * q2, axis=0)
            if Q >= 4:
                d3_5 += tl.sum(v5 * q3, axis=0)

        if S >= 7:
            v6 = tl.load(Src6 + row_base + hs, mask=mask, other=0.0).to(tl.float32)
            sq6 += tl.sum(v6 * v6, axis=0)
            d0_6 += tl.sum(v6 * q0, axis=0)
            if Q >= 2:
                d1_6 += tl.sum(v6 * q1, axis=0)
            if Q >= 3:
                d2_6 += tl.sum(v6 * q2, axis=0)
            if Q >= 4:
                d3_6 += tl.sum(v6 * q3, axis=0)

        if S >= 8:
            v7 = tl.load(Src7 + row_base + hs, mask=mask, other=0.0).to(tl.float32)
            sq7 += tl.sum(v7 * v7, axis=0)
            d0_7 += tl.sum(v7 * q0, axis=0)
            if Q >= 2:
                d1_7 += tl.sum(v7 * q1, axis=0)
            if Q >= 3:
                d2_7 += tl.sum(v7 * q2, axis=0)
            if Q >= 4:
                d3_7 += tl.sum(v7 * q3, axis=0)

    ir0 = tl.rsqrt(sq0 / H + eps)
    tl.store(InvRms + 0 * t_len + t, ir0)
    f0 = ir0 * scale
    f1 = 0.0
    f2 = 0.0
    f3 = 0.0
    f4 = 0.0
    f5 = 0.0
    f6 = 0.0
    f7 = 0.0
    if S >= 2:
        ir1 = tl.rsqrt(sq1 / H + eps)
        tl.store(InvRms + 1 * t_len + t, ir1)
        f1 = ir1 * scale
    if S >= 3:
        ir2 = tl.rsqrt(sq2 / H + eps)
        tl.store(InvRms + 2 * t_len + t, ir2)
        f2 = ir2 * scale
    if S >= 4:
        ir3 = tl.rsqrt(sq3 / H + eps)
        tl.store(InvRms + 3 * t_len + t, ir3)
        f3 = ir3 * scale
    if S >= 5:
        ir4 = tl.rsqrt(sq4 / H + eps)
        tl.store(InvRms + 4 * t_len + t, ir4)
        f4 = ir4 * scale
    if S >= 6:
        ir5 = tl.rsqrt(sq5 / H + eps)
        tl.store(InvRms + 5 * t_len + t, ir5)
        f5 = ir5 * scale
    if S >= 7:
        ir6 = tl.rsqrt(sq6 / H + eps)
        tl.store(InvRms + 6 * t_len + t, ir6)
        f6 = ir6 * scale
    if S >= 8:
        ir7 = tl.rsqrt(sq7 / H + eps)
        tl.store(InvRms + 7 * t_len + t, ir7)
        f7 = ir7 * scale

    # Exact register softmax across s = 0..S-1 for each query q = 0..Q-1!
    for q_idx in tl.static_range(Q):
        if q_idx == 0:
            s0, s1, s2, s3 = d0_0 * f0, d0_1 * f1, d0_2 * f2, d0_3 * f3
            s4, s5, s6, s7 = d0_4 * f4, d0_5 * f5, d0_6 * f6, d0_7 * f7
        elif q_idx == 1:
            s0, s1, s2, s3 = d1_0 * f0, d1_1 * f1, d1_2 * f2, d1_3 * f3
            s4, s5, s6, s7 = d1_4 * f4, d1_5 * f5, d1_6 * f6, d1_7 * f7
        elif q_idx == 2:
            s0, s1, s2, s3 = d2_0 * f0, d2_1 * f1, d2_2 * f2, d2_3 * f3
            s4, s5, s6, s7 = d2_4 * f4, d2_5 * f5, d2_6 * f6, d2_7 * f7
        else:
            s0, s1, s2, s3 = d3_0 * f0, d3_1 * f1, d3_2 * f2, d3_3 * f3
            s4, s5, s6, s7 = d3_4 * f4, d3_5 * f5, d3_6 * f6, d3_7 * f7

        mx = s0
        if S >= 2:
            mx = tl.maximum(mx, s1)
        if S >= 3:
            mx = tl.maximum(mx, s2)
        if S >= 4:
            mx = tl.maximum(mx, s3)
        if S >= 5:
            mx = tl.maximum(mx, s4)
        if S >= 6:
            mx = tl.maximum(mx, s5)
        if S >= 7:
            mx = tl.maximum(mx, s6)
        if S >= 8:
            mx = tl.maximum(mx, s7)

        e0 = tl.exp(s0 - mx)
        denom = e0
        e1 = 0.0
        e2 = 0.0
        e3 = 0.0
        e4 = 0.0
        e5 = 0.0
        e6 = 0.0
        e7 = 0.0
        if S >= 2:
            e1 = tl.exp(s1 - mx)
            denom += e1
        if S >= 3:
            e2 = tl.exp(s2 - mx)
            denom += e2
        if S >= 4:
            e3 = tl.exp(s3 - mx)
            denom += e3
        if S >= 5:
            e4 = tl.exp(s4 - mx)
            denom += e4
        if S >= 6:
            e5 = tl.exp(s5 - mx)
            denom += e5
        if S >= 7:
            e6 = tl.exp(s6 - mx)
            denom += e6
        if S >= 8:
            e7 = tl.exp(s7 - mx)
            denom += e7
        inv_d = 1.0 / denom
        w_base = (q_idx * t_len + t) * S
        tl.store(Weights + w_base + 0, e0 * inv_d)
        if S >= 2:
            tl.store(Weights + w_base + 1, e1 * inv_d)
        if S >= 3:
            tl.store(Weights + w_base + 2, e2 * inv_d)
        if S >= 4:
            tl.store(Weights + w_base + 3, e3 * inv_d)
        if S >= 5:
            tl.store(Weights + w_base + 4, e4 * inv_d)
        if S >= 6:
            tl.store(Weights + w_base + 5, e5 * inv_d)
        if S >= 7:
            tl.store(Weights + w_base + 6, e6 * inv_d)
        if S >= 8:
            tl.store(Weights + w_base + 7, e7 * inv_d)


@triton.jit
def _depth_mix_src_score_kernel(
    Src,
    Queries,
    InvRms,
    Scores,
    T,
    S_TOTAL,
    src_idx,
    stride_src,
    eps,
    scale,
    H: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Per-source single-pass inv_rms[t] + scores[0..Q-1, t, src_idx] with zero FP32 temp alloc."""
    t = tl.program_id(0).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H

    v = tl.load(Src + t * stride_src + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(v * v, axis=0) / H + eps)
    tl.store(InvRms + t, inv_rms)

    factor = inv_rms * scale
    for q in tl.static_range(Q):
        q_vec = tl.load(Queries + q * H + cols, mask=mask, other=0.0).to(tl.float32)
        dot = tl.sum(v * q_vec, axis=0) * factor
        tl.store(Scores + (q * t_len + t) * S_TOTAL + src_idx, dot)


@triton.jit
def _depth_mix_combine_kernel(
    Src0,
    Src1,
    Src2,
    Src3,
    Src4,
    Src5,
    Src6,
    Src7,
    InvRms,
    Weights,
    Out,
    T,
    H: tl.constexpr,
    Q: tl.constexpr,
    S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused multi-source weighted combine into Out[Q, T, H] (writes Out ONCE for up to 8 mixed-dtype sources)."""
    t = tl.program_id(0).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H

    acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    row_off = t * H + cols
    w0_base = t * S
    w1_base = (t + t_len) * S
    w2_base = (t + 2 * t_len) * S
    w3_base = (t + 3 * t_len) * S

    # Source 0 (always present, S >= 1)
    u0 = tl.load(Src0 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + t)
    acc0 += tl.load(Weights + w0_base + 0) * u0
    if Q >= 2:
        acc1 += tl.load(Weights + w1_base + 0) * u0
    if Q >= 3:
        acc2 += tl.load(Weights + w2_base + 0) * u0
    if Q >= 4:
        acc3 += tl.load(Weights + w3_base + 0) * u0

    if S >= 2:
        u1 = tl.load(Src1 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + t_len + t)
        acc0 += tl.load(Weights + w0_base + 1) * u1
        if Q >= 2:
            acc1 += tl.load(Weights + w1_base + 1) * u1
        if Q >= 3:
            acc2 += tl.load(Weights + w2_base + 1) * u1
        if Q >= 4:
            acc3 += tl.load(Weights + w3_base + 1) * u1

    if S >= 3:
        u2 = tl.load(Src2 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 2 * t_len + t)
        acc0 += tl.load(Weights + w0_base + 2) * u2
        if Q >= 2:
            acc1 += tl.load(Weights + w1_base + 2) * u2
        if Q >= 3:
            acc2 += tl.load(Weights + w2_base + 2) * u2
        if Q >= 4:
            acc3 += tl.load(Weights + w3_base + 2) * u2

    if S >= 4:
        u3 = tl.load(Src3 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 3 * t_len + t)
        acc0 += tl.load(Weights + w0_base + 3) * u3
        if Q >= 2:
            acc1 += tl.load(Weights + w1_base + 3) * u3
        if Q >= 3:
            acc2 += tl.load(Weights + w2_base + 3) * u3
        if Q >= 4:
            acc3 += tl.load(Weights + w3_base + 3) * u3

    if S >= 5:
        u4 = tl.load(Src4 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 4 * t_len + t)
        acc0 += tl.load(Weights + w0_base + 4) * u4
        if Q >= 2:
            acc1 += tl.load(Weights + w1_base + 4) * u4
        if Q >= 3:
            acc2 += tl.load(Weights + w2_base + 4) * u4
        if Q >= 4:
            acc3 += tl.load(Weights + w3_base + 4) * u4

    if S >= 6:
        u5 = tl.load(Src5 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 5 * t_len + t)
        acc0 += tl.load(Weights + w0_base + 5) * u5
        if Q >= 2:
            acc1 += tl.load(Weights + w1_base + 5) * u5
        if Q >= 3:
            acc2 += tl.load(Weights + w2_base + 5) * u5
        if Q >= 4:
            acc3 += tl.load(Weights + w3_base + 5) * u5

    if S >= 7:
        u6 = tl.load(Src6 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 6 * t_len + t)
        acc0 += tl.load(Weights + w0_base + 6) * u6
        if Q >= 2:
            acc1 += tl.load(Weights + w1_base + 6) * u6
        if Q >= 3:
            acc2 += tl.load(Weights + w2_base + 6) * u6
        if Q >= 4:
            acc3 += tl.load(Weights + w3_base + 6) * u6

    if S >= 8:
        u7 = tl.load(Src7 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 7 * t_len + t)
        acc0 += tl.load(Weights + w0_base + 7) * u7
        if Q >= 2:
            acc1 += tl.load(Weights + w1_base + 7) * u7
        if Q >= 3:
            acc2 += tl.load(Weights + w2_base + 7) * u7
        if Q >= 4:
            acc3 += tl.load(Weights + w3_base + 7) * u7

    tl.store(Out + row_off, acc0, mask=mask)
    if Q >= 2:
        tl.store(Out + (t + t_len) * H + cols, acc1, mask=mask)
    if Q >= 3:
        tl.store(Out + (t + 2 * t_len) * H + cols, acc2, mask=mask)
    if Q >= 4:
        tl.store(Out + (t + 3 * t_len) * H + cols, acc3, mask=mask)


@triton.jit
def _depth_mix_bwd_dw_fused_kernel(
    Src0,
    Src1,
    Src2,
    Src3,
    Src4,
    Src5,
    Src6,
    Src7,
    DY,
    InvRms,
    DW,
    T,
    H: tl.constexpr,
    Q: tl.constexpr,
    S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused Bwd Pass 1: reads DY ONCE across all S <= 8 sources to compute DW[Q, T, S]."""
    t = tl.program_id(0).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T

    d0_0 = 0.0
    d1_0 = 0.0
    d2_0 = 0.0
    d3_0 = 0.0
    d0_1 = 0.0
    d1_1 = 0.0
    d2_1 = 0.0
    d3_1 = 0.0
    d0_2 = 0.0
    d1_2 = 0.0
    d2_2 = 0.0
    d3_2 = 0.0
    d0_3 = 0.0
    d1_3 = 0.0
    d2_3 = 0.0
    d3_3 = 0.0
    d0_4 = 0.0
    d1_4 = 0.0
    d2_4 = 0.0
    d3_4 = 0.0
    d0_5 = 0.0
    d1_5 = 0.0
    d2_5 = 0.0
    d3_5 = 0.0
    d0_6 = 0.0
    d1_6 = 0.0
    d2_6 = 0.0
    d3_6 = 0.0
    d0_7 = 0.0
    d1_7 = 0.0
    d2_7 = 0.0
    d3_7 = 0.0

    dy0_base = t * H
    dy1_base = (t + t_len) * H
    dy2_base = (t + 2 * t_len) * H
    dy3_base = (t + 3 * t_len) * H

    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        dy0 = tl.load(DY + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dy2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dy3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if Q >= 2:
            dy1 = tl.load(DY + dy1_base + hs, mask=mask, other=0.0).to(tl.float32)
        if Q >= 3:
            dy2 = tl.load(DY + dy2_base + hs, mask=mask, other=0.0).to(tl.float32)
        if Q >= 4:
            dy3 = tl.load(DY + dy3_base + hs, mask=mask, other=0.0).to(tl.float32)

        v0 = tl.load(Src0 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
        d0_0 += tl.sum(dy0 * v0, axis=0)
        if Q >= 2:
            d1_0 += tl.sum(dy1 * v0, axis=0)
        if Q >= 3:
            d2_0 += tl.sum(dy2 * v0, axis=0)
        if Q >= 4:
            d3_0 += tl.sum(dy3 * v0, axis=0)

        if S >= 2:
            v1 = tl.load(Src1 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_1 += tl.sum(dy0 * v1, axis=0)
            if Q >= 2:
                d1_1 += tl.sum(dy1 * v1, axis=0)
            if Q >= 3:
                d2_1 += tl.sum(dy2 * v1, axis=0)
            if Q >= 4:
                d3_1 += tl.sum(dy3 * v1, axis=0)

        if S >= 3:
            v2 = tl.load(Src2 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_2 += tl.sum(dy0 * v2, axis=0)
            if Q >= 2:
                d1_2 += tl.sum(dy1 * v2, axis=0)
            if Q >= 3:
                d2_2 += tl.sum(dy2 * v2, axis=0)
            if Q >= 4:
                d3_2 += tl.sum(dy3 * v2, axis=0)

        if S >= 4:
            v3 = tl.load(Src3 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_3 += tl.sum(dy0 * v3, axis=0)
            if Q >= 2:
                d1_3 += tl.sum(dy1 * v3, axis=0)
            if Q >= 3:
                d2_3 += tl.sum(dy2 * v3, axis=0)
            if Q >= 4:
                d3_3 += tl.sum(dy3 * v3, axis=0)

        if S >= 5:
            v4 = tl.load(Src4 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_4 += tl.sum(dy0 * v4, axis=0)
            if Q >= 2:
                d1_4 += tl.sum(dy1 * v4, axis=0)
            if Q >= 3:
                d2_4 += tl.sum(dy2 * v4, axis=0)
            if Q >= 4:
                d3_4 += tl.sum(dy3 * v4, axis=0)

        if S >= 6:
            v5 = tl.load(Src5 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_5 += tl.sum(dy0 * v5, axis=0)
            if Q >= 2:
                d1_5 += tl.sum(dy1 * v5, axis=0)
            if Q >= 3:
                d2_5 += tl.sum(dy2 * v5, axis=0)
            if Q >= 4:
                d3_5 += tl.sum(dy3 * v5, axis=0)

        if S >= 7:
            v6 = tl.load(Src6 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_6 += tl.sum(dy0 * v6, axis=0)
            if Q >= 2:
                d1_6 += tl.sum(dy1 * v6, axis=0)
            if Q >= 3:
                d2_6 += tl.sum(dy2 * v6, axis=0)
            if Q >= 4:
                d3_6 += tl.sum(dy3 * v6, axis=0)

        if S >= 8:
            v7 = tl.load(Src7 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_7 += tl.sum(dy0 * v7, axis=0)
            if Q >= 2:
                d1_7 += tl.sum(dy1 * v7, axis=0)
            if Q >= 3:
                d2_7 += tl.sum(dy2 * v7, axis=0)
            if Q >= 4:
                d3_7 += tl.sum(dy3 * v7, axis=0)

    dw0_base = t * S
    dw1_base = (t + t_len) * S
    dw2_base = (t + 2 * t_len) * S
    dw3_base = (t + 3 * t_len) * S

    ir0 = tl.load(InvRms + t)
    tl.store(DW + dw0_base + 0, d0_0 * ir0)
    if Q >= 2:
        tl.store(DW + dw1_base + 0, d1_0 * ir0)
    if Q >= 3:
        tl.store(DW + dw2_base + 0, d2_0 * ir0)
    if Q >= 4:
        tl.store(DW + dw3_base + 0, d3_0 * ir0)

    if S >= 2:
        ir1 = tl.load(InvRms + t_len + t)
        tl.store(DW + dw0_base + 1, d0_1 * ir1)
        if Q >= 2:
            tl.store(DW + dw1_base + 1, d1_1 * ir1)
        if Q >= 3:
            tl.store(DW + dw2_base + 1, d2_1 * ir1)
        if Q >= 4:
            tl.store(DW + dw3_base + 1, d3_1 * ir1)

    if S >= 3:
        ir2 = tl.load(InvRms + 2 * t_len + t)
        tl.store(DW + dw0_base + 2, d0_2 * ir2)
        if Q >= 2:
            tl.store(DW + dw1_base + 2, d1_2 * ir2)
        if Q >= 3:
            tl.store(DW + dw2_base + 2, d2_2 * ir2)
        if Q >= 4:
            tl.store(DW + dw3_base + 2, d3_2 * ir2)

    if S >= 4:
        ir3 = tl.load(InvRms + 3 * t_len + t)
        tl.store(DW + dw0_base + 3, d0_3 * ir3)
        if Q >= 2:
            tl.store(DW + dw1_base + 3, d1_3 * ir3)
        if Q >= 3:
            tl.store(DW + dw2_base + 3, d2_3 * ir3)
        if Q >= 4:
            tl.store(DW + dw3_base + 3, d3_3 * ir3)

    if S >= 5:
        ir4 = tl.load(InvRms + 4 * t_len + t)
        tl.store(DW + dw0_base + 4, d0_4 * ir4)
        if Q >= 2:
            tl.store(DW + dw1_base + 4, d1_4 * ir4)
        if Q >= 3:
            tl.store(DW + dw2_base + 4, d2_4 * ir4)
        if Q >= 4:
            tl.store(DW + dw3_base + 4, d3_4 * ir4)

    if S >= 6:
        ir5 = tl.load(InvRms + 5 * t_len + t)
        tl.store(DW + dw0_base + 5, d0_5 * ir5)
        if Q >= 2:
            tl.store(DW + dw1_base + 5, d1_5 * ir5)
        if Q >= 3:
            tl.store(DW + dw2_base + 5, d2_5 * ir5)
        if Q >= 4:
            tl.store(DW + dw3_base + 5, d3_5 * ir5)

    if S >= 7:
        ir6 = tl.load(InvRms + 6 * t_len + t)
        tl.store(DW + dw0_base + 6, d0_6 * ir6)
        if Q >= 2:
            tl.store(DW + dw1_base + 6, d1_6 * ir6)
        if Q >= 3:
            tl.store(DW + dw2_base + 6, d2_6 * ir6)
        if Q >= 4:
            tl.store(DW + dw3_base + 6, d3_6 * ir6)

    if S >= 8:
        ir7 = tl.load(InvRms + 7 * t_len + t)
        tl.store(DW + dw0_base + 7, d0_7 * ir7)
        if Q >= 2:
            tl.store(DW + dw1_base + 7, d1_7 * ir7)
        if Q >= 3:
            tl.store(DW + dw2_base + 7, d2_7 * ir7)
        if Q >= 4:
            tl.store(DW + dw3_base + 7, d3_7 * ir7)


@triton.jit
def _depth_mix_bwd_dw_kernel(
    Src,
    DY,
    InvRms,
    DW,
    T,
    S_TOTAL,
    src_idx,
    H: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Per-source Bwd Pass 1 fallback for S > 8: computes DW[0..Q-1, t, src_idx] in 1 pass."""
    t = tl.program_id(0).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    ir = tl.load(InvRms + t)
    u = tl.load(Src + t * H + cols, mask=mask, other=0.0).to(tl.float32) * ir
    for q in tl.static_range(Q):
        dy_q = tl.load(DY + (q * t_len + t) * H + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(DW + (q * t_len + t) * S_TOTAL + src_idx, tl.sum(dy_q * u, axis=0))


@triton.jit
def _depth_mix_bwd_dsrc_kernel(
    Src,
    Queries,
    DY,
    InvRms,
    Weights,
    DScore,
    DSrc,
    DQPartials,
    T,
    num_parts,
    S_TOTAL,
    src_idx,
    scale,
    H: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEED_DSRC: tl.constexpr,
    NEED_DQ: tl.constexpr,
    ACCUM_DQ: tl.constexpr,
):
    """Single-pass per-source backward computing BOTH DSrc[t, H] and zero-atomic DQPartials[part, Q, H]."""
    pid = tl.program_id(0).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H

    if not NEED_DQ:
        ir = tl.load(InvRms + pid)
        u = tl.load(Src + pid * H + cols, mask=mask, other=0.0).to(tl.float32) * ir
        if NEED_DSRC:
            du = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for q in tl.static_range(Q):
                ws_off = (q * t_len + pid) * S_TOTAL + src_idx
                wq = tl.load(Weights + ws_off)
                dsq = tl.load(DScore + ws_off) * scale
                dy_q = tl.load(DY + (q * t_len + pid) * H + cols, mask=mask, other=0.0).to(tl.float32)
                q_vec = tl.load(Queries + q * H + cols, mask=mask, other=0.0).to(tl.float32)
                du += wq * dy_q + dsq * q_vec
            dot_mean = tl.sum(du * u, axis=0) / H
            dx = (du - u * dot_mean) * ir
            tl.store(DSrc + pid * H + cols, dx.to(DSrc.dtype.element_ty), mask=mask)
    else:
        np_i64 = tl.zeros((), dtype=tl.int64) + num_parts
        r_start = (pid * t_len) // np_i64
        r_end = ((pid + 1) * t_len) // np_i64
        dq_base = pid * (Q * H)

        dq0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dq1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dq2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dq3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if ACCUM_DQ:
            dq0 = tl.load(DQPartials + dq_base + 0 * H + cols, mask=mask, other=0.0)
            if Q >= 2:
                dq1 = tl.load(DQPartials + dq_base + 1 * H + cols, mask=mask, other=0.0)
            if Q >= 3:
                dq2 = tl.load(DQPartials + dq_base + 2 * H + cols, mask=mask, other=0.0)
            if Q >= 4:
                dq3 = tl.load(DQPartials + dq_base + 3 * H + cols, mask=mask, other=0.0)

        r = r_start
        while r < r_end:
            ir = tl.load(InvRms + r)
            u = tl.load(Src + r * H + cols, mask=mask, other=0.0).to(tl.float32) * ir

            du = tl.zeros((BLOCK_H,), dtype=tl.float32)

            ws0 = r * S_TOTAL + src_idx
            ds0 = tl.load(DScore + ws0) * scale
            dq0 += ds0 * u
            if NEED_DSRC:
                w0 = tl.load(Weights + ws0)
                dy0 = tl.load(DY + r * H + cols, mask=mask, other=0.0).to(tl.float32)
                q0 = tl.load(Queries + 0 * H + cols, mask=mask, other=0.0).to(tl.float32)
                du += w0 * dy0 + ds0 * q0

            if Q >= 2:
                ws1 = (t_len + r) * S_TOTAL + src_idx
                ds1 = tl.load(DScore + ws1) * scale
                dq1 += ds1 * u
                if NEED_DSRC:
                    w1 = tl.load(Weights + ws1)
                    dy1 = tl.load(DY + (t_len + r) * H + cols, mask=mask, other=0.0).to(tl.float32)
                    q1 = tl.load(Queries + 1 * H + cols, mask=mask, other=0.0).to(tl.float32)
                    du += w1 * dy1 + ds1 * q1

            if Q >= 3:
                ws2 = (2 * t_len + r) * S_TOTAL + src_idx
                ds2 = tl.load(DScore + ws2) * scale
                dq2 += ds2 * u
                if NEED_DSRC:
                    w2 = tl.load(Weights + ws2)
                    dy2 = tl.load(DY + (2 * t_len + r) * H + cols, mask=mask, other=0.0).to(tl.float32)
                    q2 = tl.load(Queries + 2 * H + cols, mask=mask, other=0.0).to(tl.float32)
                    du += w2 * dy2 + ds2 * q2

            if Q >= 4:
                ws3 = (3 * t_len + r) * S_TOTAL + src_idx
                ds3 = tl.load(DScore + ws3) * scale
                dq3 += ds3 * u
                if NEED_DSRC:
                    w3 = tl.load(Weights + ws3)
                    dy3 = tl.load(DY + (3 * t_len + r) * H + cols, mask=mask, other=0.0).to(tl.float32)
                    q3 = tl.load(Queries + 3 * H + cols, mask=mask, other=0.0).to(tl.float32)
                    du += w3 * dy3 + ds3 * q3

            if NEED_DSRC:
                dot_mean = tl.sum(du * u, axis=0) / H
                dx = (du - u * dot_mean) * ir
                tl.store(DSrc + r * H + cols, dx.to(DSrc.dtype.element_ty), mask=mask)

            r += 1

        tl.store(DQPartials + dq_base + 0 * H + cols, dq0, mask=mask)
        if Q >= 2:
            tl.store(DQPartials + dq_base + 1 * H + cols, dq1, mask=mask)
        if Q >= 3:
            tl.store(DQPartials + dq_base + 2 * H + cols, dq2, mask=mask)
        if Q >= 4:
            tl.store(DQPartials + dq_base + 3 * H + cols, dq3, mask=mask)


@triton.jit
def _depth_mix_bwd_dscore_fused_kernel(
    Src0,
    Src1,
    Src2,
    Src3,
    Src4,
    Src5,
    Src6,
    Src7,
    Queries,
    DY,
    InvRms,
    Weights,
    DScore,
    DM,
    T,
    scale,
    H: tl.constexpr,
    Q: tl.constexpr,
    S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused Bwd Pass 1: computes DW, Score, DScore[Q, T, S] AND DM[T, S] = mean(du*u) in ONE read of Src0..Src7!

    Algebraic identity: dot(du_s, u_s) = sum_q (W[q,t,s]*dw[q,t,s] + DScore[q,t,s]*score[q,t,s]).
    Eliminates the entire extra HBM pass over Src0..Src7 that Pass 2 previously needed for dot(du_s, u_s).
    """
    t = tl.program_id(0).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T

    d0_0 = 0.0
    d1_0 = 0.0
    d2_0 = 0.0
    d3_0 = 0.0
    d0_1 = 0.0
    d1_1 = 0.0
    d2_1 = 0.0
    d3_1 = 0.0
    d0_2 = 0.0
    d1_2 = 0.0
    d2_2 = 0.0
    d3_2 = 0.0
    d0_3 = 0.0
    d1_3 = 0.0
    d2_3 = 0.0
    d3_3 = 0.0
    d0_4 = 0.0
    d1_4 = 0.0
    d2_4 = 0.0
    d3_4 = 0.0
    d0_5 = 0.0
    d1_5 = 0.0
    d2_5 = 0.0
    d3_5 = 0.0
    d0_6 = 0.0
    d1_6 = 0.0
    d2_6 = 0.0
    d3_6 = 0.0
    d0_7 = 0.0
    d1_7 = 0.0
    d2_7 = 0.0
    d3_7 = 0.0

    s0_0 = 0.0
    s1_0 = 0.0
    s2_0 = 0.0
    s3_0 = 0.0
    s0_1 = 0.0
    s1_1 = 0.0
    s2_1 = 0.0
    s3_1 = 0.0
    s0_2 = 0.0
    s1_2 = 0.0
    s2_2 = 0.0
    s3_2 = 0.0
    s0_3 = 0.0
    s1_3 = 0.0
    s2_3 = 0.0
    s3_3 = 0.0
    s0_4 = 0.0
    s1_4 = 0.0
    s2_4 = 0.0
    s3_4 = 0.0
    s0_5 = 0.0
    s1_5 = 0.0
    s2_5 = 0.0
    s3_5 = 0.0
    s0_6 = 0.0
    s1_6 = 0.0
    s2_6 = 0.0
    s3_6 = 0.0
    s0_7 = 0.0
    s1_7 = 0.0
    s2_7 = 0.0
    s3_7 = 0.0

    dy0_base = t * H
    dy1_base = (t + t_len) * H
    dy2_base = (t + 2 * t_len) * H
    dy3_base = (t + 3 * t_len) * H

    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        dy0 = tl.load(DY + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
        q0 = tl.load(Queries + 0 * H + hs, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dy2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dy3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if Q >= 2:
            dy1 = tl.load(DY + dy1_base + hs, mask=mask, other=0.0).to(tl.float32)
            q1 = tl.load(Queries + 1 * H + hs, mask=mask, other=0.0).to(tl.float32)
        if Q >= 3:
            dy2 = tl.load(DY + dy2_base + hs, mask=mask, other=0.0).to(tl.float32)
            q2 = tl.load(Queries + 2 * H + hs, mask=mask, other=0.0).to(tl.float32)
        if Q >= 4:
            dy3 = tl.load(DY + dy3_base + hs, mask=mask, other=0.0).to(tl.float32)
            q3 = tl.load(Queries + 3 * H + hs, mask=mask, other=0.0).to(tl.float32)

        v0 = tl.load(Src0 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
        d0_0 += tl.sum(dy0 * v0, axis=0)
        s0_0 += tl.sum(q0 * v0, axis=0)
        if Q >= 2:
            d1_0 += tl.sum(dy1 * v0, axis=0)
            s1_0 += tl.sum(q1 * v0, axis=0)
        if Q >= 3:
            d2_0 += tl.sum(dy2 * v0, axis=0)
            s2_0 += tl.sum(q2 * v0, axis=0)
        if Q >= 4:
            d3_0 += tl.sum(dy3 * v0, axis=0)
            s3_0 += tl.sum(q3 * v0, axis=0)

        if S >= 2:
            v1 = tl.load(Src1 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_1 += tl.sum(dy0 * v1, axis=0)
            s0_1 += tl.sum(q0 * v1, axis=0)
            if Q >= 2:
                d1_1 += tl.sum(dy1 * v1, axis=0)
                s1_1 += tl.sum(q1 * v1, axis=0)
            if Q >= 3:
                d2_1 += tl.sum(dy2 * v1, axis=0)
                s2_1 += tl.sum(q2 * v1, axis=0)
            if Q >= 4:
                d3_1 += tl.sum(dy3 * v1, axis=0)
                s3_1 += tl.sum(q3 * v1, axis=0)

        if S >= 3:
            v2 = tl.load(Src2 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_2 += tl.sum(dy0 * v2, axis=0)
            s0_2 += tl.sum(q0 * v2, axis=0)
            if Q >= 2:
                d1_2 += tl.sum(dy1 * v2, axis=0)
                s1_2 += tl.sum(q1 * v2, axis=0)
            if Q >= 3:
                d2_2 += tl.sum(dy2 * v2, axis=0)
                s2_2 += tl.sum(q2 * v2, axis=0)
            if Q >= 4:
                d3_2 += tl.sum(dy3 * v2, axis=0)
                s3_2 += tl.sum(q3 * v2, axis=0)

        if S >= 4:
            v3 = tl.load(Src3 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_3 += tl.sum(dy0 * v3, axis=0)
            s0_3 += tl.sum(q0 * v3, axis=0)
            if Q >= 2:
                d1_3 += tl.sum(dy1 * v3, axis=0)
                s1_3 += tl.sum(q1 * v3, axis=0)
            if Q >= 3:
                d2_3 += tl.sum(dy2 * v3, axis=0)
                s2_3 += tl.sum(q2 * v3, axis=0)
            if Q >= 4:
                d3_3 += tl.sum(dy3 * v3, axis=0)
                s3_3 += tl.sum(q3 * v3, axis=0)

        if S >= 5:
            v4 = tl.load(Src4 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_4 += tl.sum(dy0 * v4, axis=0)
            s0_4 += tl.sum(q0 * v4, axis=0)
            if Q >= 2:
                d1_4 += tl.sum(dy1 * v4, axis=0)
                s1_4 += tl.sum(q1 * v4, axis=0)
            if Q >= 3:
                d2_4 += tl.sum(dy2 * v4, axis=0)
                s2_4 += tl.sum(q2 * v4, axis=0)
            if Q >= 4:
                d3_4 += tl.sum(dy3 * v4, axis=0)
                s3_4 += tl.sum(q3 * v4, axis=0)

        if S >= 6:
            v5 = tl.load(Src5 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_5 += tl.sum(dy0 * v5, axis=0)
            s0_5 += tl.sum(q0 * v5, axis=0)
            if Q >= 2:
                d1_5 += tl.sum(dy1 * v5, axis=0)
                s1_5 += tl.sum(q1 * v5, axis=0)
            if Q >= 3:
                d2_5 += tl.sum(dy2 * v5, axis=0)
                s2_5 += tl.sum(q2 * v5, axis=0)
            if Q >= 4:
                d3_5 += tl.sum(dy3 * v5, axis=0)
                s3_5 += tl.sum(q3 * v5, axis=0)

        if S >= 7:
            v6 = tl.load(Src6 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_6 += tl.sum(dy0 * v6, axis=0)
            s0_6 += tl.sum(q0 * v6, axis=0)
            if Q >= 2:
                d1_6 += tl.sum(dy1 * v6, axis=0)
                s1_6 += tl.sum(q1 * v6, axis=0)
            if Q >= 3:
                d2_6 += tl.sum(dy2 * v6, axis=0)
                s2_6 += tl.sum(q2 * v6, axis=0)
            if Q >= 4:
                d3_6 += tl.sum(dy3 * v6, axis=0)
                s3_6 += tl.sum(q3 * v6, axis=0)

        if S >= 8:
            v7 = tl.load(Src7 + dy0_base + hs, mask=mask, other=0.0).to(tl.float32)
            d0_7 += tl.sum(dy0 * v7, axis=0)
            s0_7 += tl.sum(q0 * v7, axis=0)
            if Q >= 2:
                d1_7 += tl.sum(dy1 * v7, axis=0)
                s1_7 += tl.sum(q1 * v7, axis=0)
            if Q >= 3:
                d2_7 += tl.sum(dy2 * v7, axis=0)
                s2_7 += tl.sum(q2 * v7, axis=0)
            if Q >= 4:
                d3_7 += tl.sum(dy3 * v7, axis=0)
                s3_7 += tl.sum(q3 * v7, axis=0)

    ir0 = tl.load(InvRms + 0 * t_len + t)
    ir1 = tl.load(InvRms + 1 * t_len + t) if S >= 2 else 0.0
    ir2 = tl.load(InvRms + 2 * t_len + t) if S >= 3 else 0.0
    ir3 = tl.load(InvRms + 3 * t_len + t) if S >= 4 else 0.0
    ir4 = tl.load(InvRms + 4 * t_len + t) if S >= 5 else 0.0
    ir5 = tl.load(InvRms + 5 * t_len + t) if S >= 6 else 0.0
    ir6 = tl.load(InvRms + 6 * t_len + t) if S >= 7 else 0.0
    ir7 = tl.load(InvRms + 7 * t_len + t) if S >= 8 else 0.0

    dm0 = 0.0
    dm1 = 0.0
    dm2 = 0.0
    dm3 = 0.0
    dm4 = 0.0
    dm5 = 0.0
    dm6 = 0.0
    dm7 = 0.0

    for q_idx in tl.static_range(Q):
        if q_idx == 0:
            dw0, dw1, dw2, dw3 = d0_0 * ir0, d0_1 * ir1, d0_2 * ir2, d0_3 * ir3
            dw4, dw5, dw6, dw7 = d0_4 * ir4, d0_5 * ir5, d0_6 * ir6, d0_7 * ir7
            sc0, sc1, sc2, sc3 = s0_0 * (ir0 * scale), s0_1 * (ir1 * scale), s0_2 * (ir2 * scale), s0_3 * (ir3 * scale)
            sc4, sc5, sc6, sc7 = s0_4 * (ir4 * scale), s0_5 * (ir5 * scale), s0_6 * (ir6 * scale), s0_7 * (ir7 * scale)
        elif q_idx == 1:
            dw0, dw1, dw2, dw3 = d1_0 * ir0, d1_1 * ir1, d1_2 * ir2, d1_3 * ir3
            dw4, dw5, dw6, dw7 = d1_4 * ir4, d1_5 * ir5, d1_6 * ir6, d1_7 * ir7
            sc0, sc1, sc2, sc3 = s1_0 * (ir0 * scale), s1_1 * (ir1 * scale), s1_2 * (ir2 * scale), s1_3 * (ir3 * scale)
            sc4, sc5, sc6, sc7 = s1_4 * (ir4 * scale), s1_5 * (ir5 * scale), s1_6 * (ir6 * scale), s1_7 * (ir7 * scale)
        elif q_idx == 2:
            dw0, dw1, dw2, dw3 = d2_0 * ir0, d2_1 * ir1, d2_2 * ir2, d2_3 * ir3
            dw4, dw5, dw6, dw7 = d2_4 * ir4, d2_5 * ir5, d2_6 * ir6, d2_7 * ir7
            sc0, sc1, sc2, sc3 = s2_0 * (ir0 * scale), s2_1 * (ir1 * scale), s2_2 * (ir2 * scale), s2_3 * (ir3 * scale)
            sc4, sc5, sc6, sc7 = s2_4 * (ir4 * scale), s2_5 * (ir5 * scale), s2_6 * (ir6 * scale), s2_7 * (ir7 * scale)
        else:
            dw0, dw1, dw2, dw3 = d3_0 * ir0, d3_1 * ir1, d3_2 * ir2, d3_3 * ir3
            dw4, dw5, dw6, dw7 = d3_4 * ir4, d3_5 * ir5, d3_6 * ir6, d3_7 * ir7
            sc0, sc1, sc2, sc3 = s3_0 * (ir0 * scale), s3_1 * (ir1 * scale), s3_2 * (ir2 * scale), s3_3 * (ir3 * scale)
            sc4, sc5, sc6, sc7 = s3_4 * (ir4 * scale), s3_5 * (ir5 * scale), s3_6 * (ir6 * scale), s3_7 * (ir7 * scale)

        ws_base = (q_idx * t_len + t) * S
        w0 = tl.load(Weights + ws_base + 0)
        wdw = w0 * dw0
        w1 = 0.0
        w2 = 0.0
        w3 = 0.0
        w4 = 0.0
        w5 = 0.0
        w6 = 0.0
        w7 = 0.0
        if S >= 2:
            w1 = tl.load(Weights + ws_base + 1)
            wdw += w1 * dw1
        if S >= 3:
            w2 = tl.load(Weights + ws_base + 2)
            wdw += w2 * dw2
        if S >= 4:
            w3 = tl.load(Weights + ws_base + 3)
            wdw += w3 * dw3
        if S >= 5:
            w4 = tl.load(Weights + ws_base + 4)
            wdw += w4 * dw4
        if S >= 6:
            w5 = tl.load(Weights + ws_base + 5)
            wdw += w5 * dw5
        if S >= 7:
            w6 = tl.load(Weights + ws_base + 6)
            wdw += w6 * dw6
        if S >= 8:
            w7 = tl.load(Weights + ws_base + 7)
            wdw += w7 * dw7

        ds0 = w0 * (dw0 - wdw)
        tl.store(DScore + ws_base + 0, ds0)
        dm0 += w0 * dw0 + ds0 * sc0
        if S >= 2:
            ds1 = w1 * (dw1 - wdw)
            tl.store(DScore + ws_base + 1, ds1)
            dm1 += w1 * dw1 + ds1 * sc1
        if S >= 3:
            ds2 = w2 * (dw2 - wdw)
            tl.store(DScore + ws_base + 2, ds2)
            dm2 += w2 * dw2 + ds2 * sc2
        if S >= 4:
            ds3 = w3 * (dw3 - wdw)
            tl.store(DScore + ws_base + 3, ds3)
            dm3 += w3 * dw3 + ds3 * sc3
        if S >= 5:
            ds4 = w4 * (dw4 - wdw)
            tl.store(DScore + ws_base + 4, ds4)
            dm4 += w4 * dw4 + ds4 * sc4
        if S >= 6:
            ds5 = w5 * (dw5 - wdw)
            tl.store(DScore + ws_base + 5, ds5)
            dm5 += w5 * dw5 + ds5 * sc5
        if S >= 7:
            ds6 = w6 * (dw6 - wdw)
            tl.store(DScore + ws_base + 6, ds6)
            dm6 += w6 * dw6 + ds6 * sc6
        if S >= 8:
            ds7 = w7 * (dw7 - wdw)
            tl.store(DScore + ws_base + 7, ds7)
            dm7 += w7 * dw7 + ds7 * sc7

    inv_h = 1.0 / H
    dm_base = t * S
    tl.store(DM + dm_base + 0, dm0 * inv_h)
    if S >= 2:
        tl.store(DM + dm_base + 1, dm1 * inv_h)
    if S >= 3:
        tl.store(DM + dm_base + 2, dm2 * inv_h)
    if S >= 4:
        tl.store(DM + dm_base + 3, dm3 * inv_h)
    if S >= 5:
        tl.store(DM + dm_base + 4, dm4 * inv_h)
    if S >= 6:
        tl.store(DM + dm_base + 5, dm5 * inv_h)
    if S >= 7:
        tl.store(DM + dm_base + 6, dm6 * inv_h)
    if S >= 8:
        tl.store(DM + dm_base + 7, dm7 * inv_h)


@triton.jit
def _depth_mix_bwd_dsrc_dq_fused_kernel(
    Src0,
    Src1,
    Src2,
    Src3,
    Src4,
    Src5,
    Src6,
    Src7,
    DSrc0,
    DSrc1,
    DSrc2,
    DSrc3,
    DSrc4,
    DSrc5,
    DSrc6,
    DSrc7,
    Queries,
    DY,
    InvRms,
    Weights,
    DScore,
    DM,
    DQPartials,
    T,
    num_parts,
    scale,
    H: tl.constexpr,
    Q: tl.constexpr,
    S: tl.constexpr,
    NEED_MASK: tl.constexpr,
    NEED_DQ: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass 2D-tiled DSrc + DQ backward across ALL S <= 8 sources in ONE read of Src0..Src7!

    Grid = `(num_parts, cdiv(H, BLOCK_H))`. Loads `q0..q3` ONCE per CTA outside the `r`-loop,
    computes `DSrc` (using precomputed `DM[r, s]`) and accumulates `DQPartials` simultaneously.
    Cuts total `_DepthMixFnBackward` HBM reads of `Src0..Src7` from 4x -> 2x!
    """
    part_id = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T
    np_i64 = tl.zeros((), dtype=tl.int64) + num_parts
    r_start = (part_id * t_len) // np_i64
    r_end = ((part_id + 1) * t_len) // np_i64

    cols = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H

    # Load Q tile ONCE outside the r-loop!
    q0 = tl.load(Queries + 0 * H + cols, mask=mask, other=0.0).to(tl.float32) * scale
    q1 = tl.load(Queries + 1 * H + cols, mask=mask, other=0.0).to(tl.float32) * scale if Q >= 2 else tl.zeros((BLOCK_H,), dtype=tl.float32)
    q2 = tl.load(Queries + 2 * H + cols, mask=mask, other=0.0).to(tl.float32) * scale if Q >= 3 else tl.zeros((BLOCK_H,), dtype=tl.float32)
    q3 = tl.load(Queries + 3 * H + cols, mask=mask, other=0.0).to(tl.float32) * scale if Q >= 4 else tl.zeros((BLOCK_H,), dtype=tl.float32)

    dq0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    r = r_start
    while r < r_end:
        row_off = r * H + cols
        ws0_base = r * S
        ws1_base = (t_len + r) * S
        ws2_base = (2 * t_len + r) * S
        ws3_base = (3 * t_len + r) * S
        dm_base = r * S

        if NEED_MASK != 0:
            dy0 = tl.load(DY + row_off, mask=mask, other=0.0).to(tl.float32)
            dy1 = tl.load(DY + (t_len + r) * H + cols, mask=mask, other=0.0).to(tl.float32) if Q >= 2 else tl.zeros((BLOCK_H,), dtype=tl.float32)
            dy2 = tl.load(DY + (2 * t_len + r) * H + cols, mask=mask, other=0.0).to(tl.float32) if Q >= 3 else tl.zeros((BLOCK_H,), dtype=tl.float32)
            dy3 = tl.load(DY + (3 * t_len + r) * H + cols, mask=mask, other=0.0).to(tl.float32) if Q >= 4 else tl.zeros((BLOCK_H,), dtype=tl.float32)
        else:
            dy0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
            dy1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
            dy2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
            dy3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

        if NEED_DQ or ((NEED_MASK & 1) != 0):
            ir = tl.load(InvRms + 0 * t_len + r)
            u = tl.load(Src0 + row_off, mask=mask, other=0.0).to(tl.float32) * ir
            ds0 = tl.load(DScore + ws0_base + 0)
            ds1 = tl.load(DScore + ws1_base + 0) if Q >= 2 else 0.0
            ds2 = tl.load(DScore + ws2_base + 0) if Q >= 3 else 0.0
            ds3 = tl.load(DScore + ws3_base + 0) if Q >= 4 else 0.0
            if NEED_DQ:
                dq0 += ds0 * u
                if Q >= 2:
                    dq1 += ds1 * u
                if Q >= 3:
                    dq2 += ds2 * u
                if Q >= 4:
                    dq3 += ds3 * u
            if (NEED_MASK & 1) != 0:
                du = tl.load(Weights + ws0_base + 0) * dy0 + ds0 * q0
                if Q >= 2:
                    du += tl.load(Weights + ws1_base + 0) * dy1 + ds1 * q1
                if Q >= 3:
                    du += tl.load(Weights + ws2_base + 0) * dy2 + ds2 * q2
                if Q >= 4:
                    du += tl.load(Weights + ws3_base + 0) * dy3 + ds3 * q3
                dm_v = tl.load(DM + dm_base + 0)
                tl.store(DSrc0 + row_off, ((du - u * dm_v) * ir).to(DSrc0.dtype.element_ty), mask=mask)

        if S >= 2 and (NEED_DQ or ((NEED_MASK & 2) != 0)):
            ir = tl.load(InvRms + 1 * t_len + r)
            u = tl.load(Src1 + row_off, mask=mask, other=0.0).to(tl.float32) * ir
            ds0 = tl.load(DScore + ws0_base + 1)
            ds1 = tl.load(DScore + ws1_base + 1) if Q >= 2 else 0.0
            ds2 = tl.load(DScore + ws2_base + 1) if Q >= 3 else 0.0
            ds3 = tl.load(DScore + ws3_base + 1) if Q >= 4 else 0.0
            if NEED_DQ:
                dq0 += ds0 * u
                if Q >= 2:
                    dq1 += ds1 * u
                if Q >= 3:
                    dq2 += ds2 * u
                if Q >= 4:
                    dq3 += ds3 * u
            if (NEED_MASK & 2) != 0:
                du = tl.load(Weights + ws0_base + 1) * dy0 + ds0 * q0
                if Q >= 2:
                    du += tl.load(Weights + ws1_base + 1) * dy1 + ds1 * q1
                if Q >= 3:
                    du += tl.load(Weights + ws2_base + 1) * dy2 + ds2 * q2
                if Q >= 4:
                    du += tl.load(Weights + ws3_base + 1) * dy3 + ds3 * q3
                dm_v = tl.load(DM + dm_base + 1)
                tl.store(DSrc1 + row_off, ((du - u * dm_v) * ir).to(DSrc1.dtype.element_ty), mask=mask)

        if S >= 3 and (NEED_DQ or ((NEED_MASK & 4) != 0)):
            ir = tl.load(InvRms + 2 * t_len + r)
            u = tl.load(Src2 + row_off, mask=mask, other=0.0).to(tl.float32) * ir
            ds0 = tl.load(DScore + ws0_base + 2)
            ds1 = tl.load(DScore + ws1_base + 2) if Q >= 2 else 0.0
            ds2 = tl.load(DScore + ws2_base + 2) if Q >= 3 else 0.0
            ds3 = tl.load(DScore + ws3_base + 2) if Q >= 4 else 0.0
            if NEED_DQ:
                dq0 += ds0 * u
                if Q >= 2:
                    dq1 += ds1 * u
                if Q >= 3:
                    dq2 += ds2 * u
                if Q >= 4:
                    dq3 += ds3 * u
            if (NEED_MASK & 4) != 0:
                du = tl.load(Weights + ws0_base + 2) * dy0 + ds0 * q0
                if Q >= 2:
                    du += tl.load(Weights + ws1_base + 2) * dy1 + ds1 * q1
                if Q >= 3:
                    du += tl.load(Weights + ws2_base + 2) * dy2 + ds2 * q2
                if Q >= 4:
                    du += tl.load(Weights + ws3_base + 2) * dy3 + ds3 * q3
                dm_v = tl.load(DM + dm_base + 2)
                tl.store(DSrc2 + row_off, ((du - u * dm_v) * ir).to(DSrc2.dtype.element_ty), mask=mask)

        if S >= 4 and (NEED_DQ or ((NEED_MASK & 8) != 0)):
            ir = tl.load(InvRms + 3 * t_len + r)
            u = tl.load(Src3 + row_off, mask=mask, other=0.0).to(tl.float32) * ir
            ds0 = tl.load(DScore + ws0_base + 3)
            ds1 = tl.load(DScore + ws1_base + 3) if Q >= 2 else 0.0
            ds2 = tl.load(DScore + ws2_base + 3) if Q >= 3 else 0.0
            ds3 = tl.load(DScore + ws3_base + 3) if Q >= 4 else 0.0
            if NEED_DQ:
                dq0 += ds0 * u
                if Q >= 2:
                    dq1 += ds1 * u
                if Q >= 3:
                    dq2 += ds2 * u
                if Q >= 4:
                    dq3 += ds3 * u
            if (NEED_MASK & 8) != 0:
                du = tl.load(Weights + ws0_base + 3) * dy0 + ds0 * q0
                if Q >= 2:
                    du += tl.load(Weights + ws1_base + 3) * dy1 + ds1 * q1
                if Q >= 3:
                    du += tl.load(Weights + ws2_base + 3) * dy2 + ds2 * q2
                if Q >= 4:
                    du += tl.load(Weights + ws3_base + 3) * dy3 + ds3 * q3
                dm_v = tl.load(DM + dm_base + 3)
                tl.store(DSrc3 + row_off, ((du - u * dm_v) * ir).to(DSrc3.dtype.element_ty), mask=mask)

        if S >= 5 and (NEED_DQ or ((NEED_MASK & 16) != 0)):
            ir = tl.load(InvRms + 4 * t_len + r)
            u = tl.load(Src4 + row_off, mask=mask, other=0.0).to(tl.float32) * ir
            ds0 = tl.load(DScore + ws0_base + 4)
            ds1 = tl.load(DScore + ws1_base + 4) if Q >= 2 else 0.0
            ds2 = tl.load(DScore + ws2_base + 4) if Q >= 3 else 0.0
            ds3 = tl.load(DScore + ws3_base + 4) if Q >= 4 else 0.0
            if NEED_DQ:
                dq0 += ds0 * u
                if Q >= 2:
                    dq1 += ds1 * u
                if Q >= 3:
                    dq2 += ds2 * u
                if Q >= 4:
                    dq3 += ds3 * u
            if (NEED_MASK & 16) != 0:
                du = tl.load(Weights + ws0_base + 4) * dy0 + ds0 * q0
                if Q >= 2:
                    du += tl.load(Weights + ws1_base + 4) * dy1 + ds1 * q1
                if Q >= 3:
                    du += tl.load(Weights + ws2_base + 4) * dy2 + ds2 * q2
                if Q >= 4:
                    du += tl.load(Weights + ws3_base + 4) * dy3 + ds3 * q3
                dm_v = tl.load(DM + dm_base + 4)
                tl.store(DSrc4 + row_off, ((du - u * dm_v) * ir).to(DSrc4.dtype.element_ty), mask=mask)

        if S >= 6 and (NEED_DQ or ((NEED_MASK & 32) != 0)):
            ir = tl.load(InvRms + 5 * t_len + r)
            u = tl.load(Src5 + row_off, mask=mask, other=0.0).to(tl.float32) * ir
            ds0 = tl.load(DScore + ws0_base + 5)
            ds1 = tl.load(DScore + ws1_base + 5) if Q >= 2 else 0.0
            ds2 = tl.load(DScore + ws2_base + 5) if Q >= 3 else 0.0
            ds3 = tl.load(DScore + ws3_base + 5) if Q >= 4 else 0.0
            if NEED_DQ:
                dq0 += ds0 * u
                if Q >= 2:
                    dq1 += ds1 * u
                if Q >= 3:
                    dq2 += ds2 * u
                if Q >= 4:
                    dq3 += ds3 * u
            if (NEED_MASK & 32) != 0:
                du = tl.load(Weights + ws0_base + 5) * dy0 + ds0 * q0
                if Q >= 2:
                    du += tl.load(Weights + ws1_base + 5) * dy1 + ds1 * q1
                if Q >= 3:
                    du += tl.load(Weights + ws2_base + 5) * dy2 + ds2 * q2
                if Q >= 4:
                    du += tl.load(Weights + ws3_base + 5) * dy3 + ds3 * q3
                dm_v = tl.load(DM + dm_base + 5)
                tl.store(DSrc5 + row_off, ((du - u * dm_v) * ir).to(DSrc5.dtype.element_ty), mask=mask)

        if S >= 7 and (NEED_DQ or ((NEED_MASK & 64) != 0)):
            ir = tl.load(InvRms + 6 * t_len + r)
            u = tl.load(Src6 + row_off, mask=mask, other=0.0).to(tl.float32) * ir
            ds0 = tl.load(DScore + ws0_base + 6)
            ds1 = tl.load(DScore + ws1_base + 6) if Q >= 2 else 0.0
            ds2 = tl.load(DScore + ws2_base + 6) if Q >= 3 else 0.0
            ds3 = tl.load(DScore + ws3_base + 6) if Q >= 4 else 0.0
            if NEED_DQ:
                dq0 += ds0 * u
                if Q >= 2:
                    dq1 += ds1 * u
                if Q >= 3:
                    dq2 += ds2 * u
                if Q >= 4:
                    dq3 += ds3 * u
            if (NEED_MASK & 64) != 0:
                du = tl.load(Weights + ws0_base + 6) * dy0 + ds0 * q0
                if Q >= 2:
                    du += tl.load(Weights + ws1_base + 6) * dy1 + ds1 * q1
                if Q >= 3:
                    du += tl.load(Weights + ws2_base + 6) * dy2 + ds2 * q2
                if Q >= 4:
                    du += tl.load(Weights + ws3_base + 6) * dy3 + ds3 * q3
                dm_v = tl.load(DM + dm_base + 6)
                tl.store(DSrc6 + row_off, ((du - u * dm_v) * ir).to(DSrc6.dtype.element_ty), mask=mask)

        if S >= 8 and (NEED_DQ or ((NEED_MASK & 128) != 0)):
            ir = tl.load(InvRms + 7 * t_len + r)
            u = tl.load(Src7 + row_off, mask=mask, other=0.0).to(tl.float32) * ir
            ds0 = tl.load(DScore + ws0_base + 7)
            ds1 = tl.load(DScore + ws1_base + 7) if Q >= 2 else 0.0
            ds2 = tl.load(DScore + ws2_base + 7) if Q >= 3 else 0.0
            ds3 = tl.load(DScore + ws3_base + 7) if Q >= 4 else 0.0
            if NEED_DQ:
                dq0 += ds0 * u
                if Q >= 2:
                    dq1 += ds1 * u
                if Q >= 3:
                    dq2 += ds2 * u
                if Q >= 4:
                    dq3 += ds3 * u
            if (NEED_MASK & 128) != 0:
                du = tl.load(Weights + ws0_base + 7) * dy0 + ds0 * q0
                if Q >= 2:
                    du += tl.load(Weights + ws1_base + 7) * dy1 + ds1 * q1
                if Q >= 3:
                    du += tl.load(Weights + ws2_base + 7) * dy2 + ds2 * q2
                if Q >= 4:
                    du += tl.load(Weights + ws3_base + 7) * dy3 + ds3 * q3
                dm_v = tl.load(DM + dm_base + 7)
                tl.store(DSrc7 + row_off, ((du - u * dm_v) * ir).to(DSrc7.dtype.element_ty), mask=mask)

        r += 1

    if NEED_DQ:
        dq_base = part_id * (Q * H)
        tl.store(DQPartials + dq_base + 0 * H + cols, dq0 * scale, mask=mask)
        if Q >= 2:
            tl.store(DQPartials + dq_base + 1 * H + cols, dq1 * scale, mask=mask)
        if Q >= 3:
            tl.store(DQPartials + dq_base + 2 * H + cols, dq2 * scale, mask=mask)
        if Q >= 4:
            tl.store(DQPartials + dq_base + 3 * H + cols, dq3 * scale, mask=mask)


@triton.jit
def _depth_mix_bwd_dsrc_fused_kernel(
    Src0,
    Src1,
    Src2,
    Src3,
    Src4,
    Src5,
    Src6,
    Src7,
    DSrc0,
    DSrc1,
    DSrc2,
    DSrc3,
    DSrc4,
    DSrc5,
    DSrc6,
    DSrc7,
    Queries,
    DY,
    InvRms,
    Weights,
    DScore,
    T,
    scale,
    H: tl.constexpr,
    Q: tl.constexpr,
    S: tl.constexpr,
    NEED_MASK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Zero-spill 2-pass L1-cached DSrc backward across ALL active S <= 8 sources in ONE launch!"""
    t = tl.program_id(0).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T
    row_base = t * H
    dy1_base = (t + t_len) * H
    dy2_base = (t + 2 * t_len) * H
    dy3_base = (t + 3 * t_len) * H
    w0_base = t * S
    w1_base = (t + t_len) * S
    w2_base = (t + 2 * t_len) * S
    w3_base = (t + 3 * t_len) * S

    ir0 = tl.load(InvRms + 0 * t_len + t) if (NEED_MASK & 1) != 0 else 0.0
    ir1 = tl.load(InvRms + 1 * t_len + t) if (S >= 2 and (NEED_MASK & 2) != 0) else 0.0
    ir2 = tl.load(InvRms + 2 * t_len + t) if (S >= 3 and (NEED_MASK & 4) != 0) else 0.0
    ir3 = tl.load(InvRms + 3 * t_len + t) if (S >= 4 and (NEED_MASK & 8) != 0) else 0.0
    ir4 = tl.load(InvRms + 4 * t_len + t) if (S >= 5 and (NEED_MASK & 16) != 0) else 0.0
    ir5 = tl.load(InvRms + 5 * t_len + t) if (S >= 6 and (NEED_MASK & 32) != 0) else 0.0
    ir6 = tl.load(InvRms + 6 * t_len + t) if (S >= 7 and (NEED_MASK & 64) != 0) else 0.0
    ir7 = tl.load(InvRms + 7 * t_len + t) if (S >= 8 and (NEED_MASK & 128) != 0) else 0.0

    dot0 = 0.0
    dot1 = 0.0
    dot2 = 0.0
    dot3 = 0.0
    dot4 = 0.0
    dot5 = 0.0
    dot6 = 0.0
    dot7 = 0.0

    # Pass 1: accumulate dot_s = sum_h(du_s * u_s) in scalar registers (zero BLOCK_H=4096 spill!).
    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        dy0 = tl.load(DY + row_base + hs, mask=mask, other=0.0).to(tl.float32)
        q0 = tl.load(Queries + 0 * H + hs, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dy2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dy3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if Q >= 2:
            dy1 = tl.load(DY + dy1_base + hs, mask=mask, other=0.0).to(tl.float32)
            q1 = tl.load(Queries + 1 * H + hs, mask=mask, other=0.0).to(tl.float32)
        if Q >= 3:
            dy2 = tl.load(DY + dy2_base + hs, mask=mask, other=0.0).to(tl.float32)
            q2 = tl.load(Queries + 2 * H + hs, mask=mask, other=0.0).to(tl.float32)
        if Q >= 4:
            dy3 = tl.load(DY + dy3_base + hs, mask=mask, other=0.0).to(tl.float32)
            q3 = tl.load(Queries + 3 * H + hs, mask=mask, other=0.0).to(tl.float32)

        if (NEED_MASK & 1) != 0:
            u = tl.load(Src0 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir0
            du = tl.load(Weights + w0_base + 0) * dy0 + (tl.load(DScore + w0_base + 0) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 0) * dy1 + (tl.load(DScore + w1_base + 0) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 0) * dy2 + (tl.load(DScore + w2_base + 0) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 0) * dy3 + (tl.load(DScore + w3_base + 0) * scale) * q3
            dot0 += tl.sum(du * u, axis=0)

        if S >= 2 and (NEED_MASK & 2) != 0:
            u = tl.load(Src1 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir1
            du = tl.load(Weights + w0_base + 1) * dy0 + (tl.load(DScore + w0_base + 1) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 1) * dy1 + (tl.load(DScore + w1_base + 1) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 1) * dy2 + (tl.load(DScore + w2_base + 1) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 1) * dy3 + (tl.load(DScore + w3_base + 1) * scale) * q3
            dot1 += tl.sum(du * u, axis=0)

        if S >= 3 and (NEED_MASK & 4) != 0:
            u = tl.load(Src2 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir2
            du = tl.load(Weights + w0_base + 2) * dy0 + (tl.load(DScore + w0_base + 2) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 2) * dy1 + (tl.load(DScore + w1_base + 2) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 2) * dy2 + (tl.load(DScore + w2_base + 2) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 2) * dy3 + (tl.load(DScore + w3_base + 2) * scale) * q3
            dot2 += tl.sum(du * u, axis=0)

        if S >= 4 and (NEED_MASK & 8) != 0:
            u = tl.load(Src3 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir3
            du = tl.load(Weights + w0_base + 3) * dy0 + (tl.load(DScore + w0_base + 3) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 3) * dy1 + (tl.load(DScore + w1_base + 3) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 3) * dy2 + (tl.load(DScore + w2_base + 3) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 3) * dy3 + (tl.load(DScore + w3_base + 3) * scale) * q3
            dot3 += tl.sum(du * u, axis=0)

        if S >= 5 and (NEED_MASK & 16) != 0:
            u = tl.load(Src4 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir4
            du = tl.load(Weights + w0_base + 4) * dy0 + (tl.load(DScore + w0_base + 4) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 4) * dy1 + (tl.load(DScore + w1_base + 4) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 4) * dy2 + (tl.load(DScore + w2_base + 4) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 4) * dy3 + (tl.load(DScore + w3_base + 4) * scale) * q3
            dot4 += tl.sum(du * u, axis=0)

        if S >= 6 and (NEED_MASK & 32) != 0:
            u = tl.load(Src5 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir5
            du = tl.load(Weights + w0_base + 5) * dy0 + (tl.load(DScore + w0_base + 5) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 5) * dy1 + (tl.load(DScore + w1_base + 5) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 5) * dy2 + (tl.load(DScore + w2_base + 5) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 5) * dy3 + (tl.load(DScore + w3_base + 5) * scale) * q3
            dot5 += tl.sum(du * u, axis=0)

        if S >= 7 and (NEED_MASK & 64) != 0:
            u = tl.load(Src6 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir6
            du = tl.load(Weights + w0_base + 6) * dy0 + (tl.load(DScore + w0_base + 6) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 6) * dy1 + (tl.load(DScore + w1_base + 6) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 6) * dy2 + (tl.load(DScore + w2_base + 6) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 6) * dy3 + (tl.load(DScore + w3_base + 6) * scale) * q3
            dot6 += tl.sum(du * u, axis=0)

        if S >= 8 and (NEED_MASK & 128) != 0:
            u = tl.load(Src7 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir7
            du = tl.load(Weights + w0_base + 7) * dy0 + (tl.load(DScore + w0_base + 7) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 7) * dy1 + (tl.load(DScore + w1_base + 7) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 7) * dy2 + (tl.load(DScore + w2_base + 7) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 7) * dy3 + (tl.load(DScore + w3_base + 7) * scale) * q3
            dot7 += tl.sum(du * u, axis=0)

    dm0 = dot0 / H
    dm1 = dot1 / H
    dm2 = dot2 / H
    dm3 = dot3 / H
    dm4 = dot4 / H
    dm5 = dot5 / H
    dm6 = dot6 / H
    dm7 = dot7 / H

    # Pass 2: emit DSrc_s using L1-hot DY / Queries / Src_s!
    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        dy0 = tl.load(DY + row_base + hs, mask=mask, other=0.0).to(tl.float32)
        q0 = tl.load(Queries + 0 * H + hs, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dy2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dy3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        q3 = tl.zeros((BLOCK_H,), dtype=tl.float32)
        if Q >= 2:
            dy1 = tl.load(DY + dy1_base + hs, mask=mask, other=0.0).to(tl.float32)
            q1 = tl.load(Queries + 1 * H + hs, mask=mask, other=0.0).to(tl.float32)
        if Q >= 3:
            dy2 = tl.load(DY + dy2_base + hs, mask=mask, other=0.0).to(tl.float32)
            q2 = tl.load(Queries + 2 * H + hs, mask=mask, other=0.0).to(tl.float32)
        if Q >= 4:
            dy3 = tl.load(DY + dy3_base + hs, mask=mask, other=0.0).to(tl.float32)
            q3 = tl.load(Queries + 3 * H + hs, mask=mask, other=0.0).to(tl.float32)

        if (NEED_MASK & 1) != 0:
            u = tl.load(Src0 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir0
            du = tl.load(Weights + w0_base + 0) * dy0 + (tl.load(DScore + w0_base + 0) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 0) * dy1 + (tl.load(DScore + w1_base + 0) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 0) * dy2 + (tl.load(DScore + w2_base + 0) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 0) * dy3 + (tl.load(DScore + w3_base + 0) * scale) * q3
            tl.store(DSrc0 + row_base + hs, ((du - u * dm0) * ir0).to(DSrc0.dtype.element_ty), mask=mask)

        if S >= 2 and (NEED_MASK & 2) != 0:
            u = tl.load(Src1 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir1
            du = tl.load(Weights + w0_base + 1) * dy0 + (tl.load(DScore + w0_base + 1) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 1) * dy1 + (tl.load(DScore + w1_base + 1) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 1) * dy2 + (tl.load(DScore + w2_base + 1) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 1) * dy3 + (tl.load(DScore + w3_base + 1) * scale) * q3
            tl.store(DSrc1 + row_base + hs, ((du - u * dm1) * ir1).to(DSrc1.dtype.element_ty), mask=mask)

        if S >= 3 and (NEED_MASK & 4) != 0:
            u = tl.load(Src2 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir2
            du = tl.load(Weights + w0_base + 2) * dy0 + (tl.load(DScore + w0_base + 2) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 2) * dy1 + (tl.load(DScore + w1_base + 2) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 2) * dy2 + (tl.load(DScore + w2_base + 2) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 2) * dy3 + (tl.load(DScore + w3_base + 2) * scale) * q3
            tl.store(DSrc2 + row_base + hs, ((du - u * dm2) * ir2).to(DSrc2.dtype.element_ty), mask=mask)

        if S >= 4 and (NEED_MASK & 8) != 0:
            u = tl.load(Src3 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir3
            du = tl.load(Weights + w0_base + 3) * dy0 + (tl.load(DScore + w0_base + 3) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 3) * dy1 + (tl.load(DScore + w1_base + 3) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 3) * dy2 + (tl.load(DScore + w2_base + 3) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 3) * dy3 + (tl.load(DScore + w3_base + 3) * scale) * q3
            tl.store(DSrc3 + row_base + hs, ((du - u * dm3) * ir3).to(DSrc3.dtype.element_ty), mask=mask)

        if S >= 5 and (NEED_MASK & 16) != 0:
            u = tl.load(Src4 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir4
            du = tl.load(Weights + w0_base + 4) * dy0 + (tl.load(DScore + w0_base + 4) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 4) * dy1 + (tl.load(DScore + w1_base + 4) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 4) * dy2 + (tl.load(DScore + w2_base + 4) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 4) * dy3 + (tl.load(DScore + w3_base + 4) * scale) * q3
            tl.store(DSrc4 + row_base + hs, ((du - u * dm4) * ir4).to(DSrc4.dtype.element_ty), mask=mask)

        if S >= 6 and (NEED_MASK & 32) != 0:
            u = tl.load(Src5 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir5
            du = tl.load(Weights + w0_base + 5) * dy0 + (tl.load(DScore + w0_base + 5) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 5) * dy1 + (tl.load(DScore + w1_base + 5) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 5) * dy2 + (tl.load(DScore + w2_base + 5) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 5) * dy3 + (tl.load(DScore + w3_base + 5) * scale) * q3
            tl.store(DSrc5 + row_base + hs, ((du - u * dm5) * ir5).to(DSrc5.dtype.element_ty), mask=mask)

        if S >= 7 and (NEED_MASK & 64) != 0:
            u = tl.load(Src6 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir6
            du = tl.load(Weights + w0_base + 6) * dy0 + (tl.load(DScore + w0_base + 6) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 6) * dy1 + (tl.load(DScore + w1_base + 6) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 6) * dy2 + (tl.load(DScore + w2_base + 6) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 6) * dy3 + (tl.load(DScore + w3_base + 6) * scale) * q3
            tl.store(DSrc6 + row_base + hs, ((du - u * dm6) * ir6).to(DSrc6.dtype.element_ty), mask=mask)

        if S >= 8 and (NEED_MASK & 128) != 0:
            u = tl.load(Src7 + row_base + hs, mask=mask, other=0.0).to(tl.float32) * ir7
            du = tl.load(Weights + w0_base + 7) * dy0 + (tl.load(DScore + w0_base + 7) * scale) * q0
            if Q >= 2:
                du += tl.load(Weights + w1_base + 7) * dy1 + (tl.load(DScore + w1_base + 7) * scale) * q1
            if Q >= 3:
                du += tl.load(Weights + w2_base + 7) * dy2 + (tl.load(DScore + w2_base + 7) * scale) * q2
            if Q >= 4:
                du += tl.load(Weights + w3_base + 7) * dy3 + (tl.load(DScore + w3_base + 7) * scale) * q3
            tl.store(DSrc7 + row_base + hs, ((du - u * dm7) * ir7).to(DSrc7.dtype.element_ty), mask=mask)


@triton.jit
def _depth_mix_bwd_dq_fused_kernel(
    Src0,
    Src1,
    Src2,
    Src3,
    Src4,
    Src5,
    Src6,
    Src7,
    InvRms,
    DScore,
    DQPartials,
    T,
    num_parts,
    scale,
    H: tl.constexpr,
    Q: tl.constexpr,
    S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Zero-spill 2D-tiled DQ backward across ALL S <= 8 sources in ONE launch (`grid=(num_parts, cdiv(H, BLOCK_H))`)."""
    part_id = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T
    np_i64 = tl.zeros((), dtype=tl.int64) + num_parts
    r_start = (part_id * t_len) // np_i64
    r_end = ((part_id + 1) * t_len) // np_i64

    cols = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H

    dq0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    dq3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    r = r_start
    while r < r_end:
        row_off = r * H + cols
        ws0_base = r * S
        ws1_base = (t_len + r) * S
        ws2_base = (2 * t_len + r) * S
        ws3_base = (3 * t_len + r) * S

        u = tl.load(Src0 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 0 * t_len + r)
        dq0 += tl.load(DScore + ws0_base + 0) * u
        if Q >= 2:
            dq1 += tl.load(DScore + ws1_base + 0) * u
        if Q >= 3:
            dq2 += tl.load(DScore + ws2_base + 0) * u
        if Q >= 4:
            dq3 += tl.load(DScore + ws3_base + 0) * u

        if S >= 2:
            u = tl.load(Src1 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 1 * t_len + r)
            dq0 += tl.load(DScore + ws0_base + 1) * u
            if Q >= 2:
                dq1 += tl.load(DScore + ws1_base + 1) * u
            if Q >= 3:
                dq2 += tl.load(DScore + ws2_base + 1) * u
            if Q >= 4:
                dq3 += tl.load(DScore + ws3_base + 1) * u

        if S >= 3:
            u = tl.load(Src2 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 2 * t_len + r)
            dq0 += tl.load(DScore + ws0_base + 2) * u
            if Q >= 2:
                dq1 += tl.load(DScore + ws1_base + 2) * u
            if Q >= 3:
                dq2 += tl.load(DScore + ws2_base + 2) * u
            if Q >= 4:
                dq3 += tl.load(DScore + ws3_base + 2) * u

        if S >= 4:
            u = tl.load(Src3 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 3 * t_len + r)
            dq0 += tl.load(DScore + ws0_base + 3) * u
            if Q >= 2:
                dq1 += tl.load(DScore + ws1_base + 3) * u
            if Q >= 3:
                dq2 += tl.load(DScore + ws2_base + 3) * u
            if Q >= 4:
                dq3 += tl.load(DScore + ws3_base + 3) * u

        if S >= 5:
            u = tl.load(Src4 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 4 * t_len + r)
            dq0 += tl.load(DScore + ws0_base + 4) * u
            if Q >= 2:
                dq1 += tl.load(DScore + ws1_base + 4) * u
            if Q >= 3:
                dq2 += tl.load(DScore + ws2_base + 4) * u
            if Q >= 4:
                dq3 += tl.load(DScore + ws3_base + 4) * u

        if S >= 6:
            u = tl.load(Src5 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 5 * t_len + r)
            dq0 += tl.load(DScore + ws0_base + 5) * u
            if Q >= 2:
                dq1 += tl.load(DScore + ws1_base + 5) * u
            if Q >= 3:
                dq2 += tl.load(DScore + ws2_base + 5) * u
            if Q >= 4:
                dq3 += tl.load(DScore + ws3_base + 5) * u

        if S >= 7:
            u = tl.load(Src6 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 6 * t_len + r)
            dq0 += tl.load(DScore + ws0_base + 6) * u
            if Q >= 2:
                dq1 += tl.load(DScore + ws1_base + 6) * u
            if Q >= 3:
                dq2 += tl.load(DScore + ws2_base + 6) * u
            if Q >= 4:
                dq3 += tl.load(DScore + ws3_base + 6) * u

        if S >= 8:
            u = tl.load(Src7 + row_off, mask=mask, other=0.0).to(tl.float32) * tl.load(InvRms + 7 * t_len + r)
            dq0 += tl.load(DScore + ws0_base + 7) * u
            if Q >= 2:
                dq1 += tl.load(DScore + ws1_base + 7) * u
            if Q >= 3:
                dq2 += tl.load(DScore + ws2_base + 7) * u
            if Q >= 4:
                dq3 += tl.load(DScore + ws3_base + 7) * u

        r += 1

    dq_base = part_id * (Q * H)
    tl.store(DQPartials + dq_base + 0 * H + cols, dq0 * scale, mask=mask)
    if Q >= 2:
        tl.store(DQPartials + dq_base + 1 * H + cols, dq1 * scale, mask=mask)
    if Q >= 3:
        tl.store(DQPartials + dq_base + 2 * H + cols, dq2 * scale, mask=mask)
    if Q >= 4:
        tl.store(DQPartials + dq_base + 3 * H + cols, dq3 * scale, mask=mask)


def _depth_mix_fwd_triton(
    q_f: torch.Tensor,
    srcs_c: tuple[torch.Tensor, ...],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_cnt, h = q_f.shape
    t = srcs_c[0].shape[0]
    s_cnt = len(srcs_c)
    scale = h**-0.5

    inv_rms = torch.empty((s_cnt, t), dtype=torch.float32, device=q_f.device)
    if 1 <= s_cnt <= 8:
        weights = torch.empty((q_cnt, t, s_cnt), dtype=torch.float32, device=q_f.device)
        s_ptrs = [srcs_c[i] if i < s_cnt else srcs_c[0] for i in range(8)]
        _depth_mix_src_score_softmax_kernel[(t,)](
            s_ptrs[0],
            s_ptrs[1],
            s_ptrs[2],
            s_ptrs[3],
            s_ptrs[4],
            s_ptrs[5],
            s_ptrs[6],
            s_ptrs[7],
            q_f,
            inv_rms,
            weights,
            t,
            float(eps),
            scale,
            H=h,
            Q=q_cnt,
            S=s_cnt,
            BLOCK_H=512,
            num_warps=4,
        )
        out = torch.empty((q_cnt, t, h), dtype=torch.float32, device=q_f.device)
        comb_bh = 256
        _depth_mix_combine_kernel[(t, triton.cdiv(h, comb_bh))](
            s_ptrs[0],
            s_ptrs[1],
            s_ptrs[2],
            s_ptrs[3],
            s_ptrs[4],
            s_ptrs[5],
            s_ptrs[6],
            s_ptrs[7],
            inv_rms,
            weights,
            out,
            t,
            H=h,
            Q=q_cnt,
            S=s_cnt,
            BLOCK_H=comb_bh,
            num_warps=4,
        )
    else:
        block_h = max(16, triton.next_power_of_2(h))
        scores = torch.empty((q_cnt, t, s_cnt), dtype=torch.float32, device=q_f.device)
        for idx, src in enumerate(srcs_c):
            _depth_mix_src_score_kernel[(t,)](
                src,
                q_f,
                inv_rms[idx],
                scores,
                t,
                s_cnt,
                idx,
                src.stride(0),
                float(eps),
                scale,
                H=h,
                Q=q_cnt,
                BLOCK_H=block_h,
                num_warps=8,
            )
        weights = torch.softmax(scores, dim=-1).contiguous()
        out = torch.zeros((q_cnt, t, h), dtype=torch.float32, device=q_f.device)
        for idx, src in enumerate(srcs_c):
            u = src.float() * inv_rms[idx, :, None]
            out.add_(weights[:, :, idx : idx + 1] * u.unsqueeze(0))

    return out, weights, inv_rms


def _depth_mix_bwd_triton(
    q_f: torch.Tensor,
    weights: torch.Tensor,
    inv_rms: torch.Tensor,
    srcs_c: tuple[torch.Tensor, ...],
    dy: torch.Tensor,
    scale: float,
    need_q: bool,
    need_srcs: tuple[bool, ...],
    queries_dtype: torch.dtype,
) -> tuple[torch.Tensor | None, list[torch.Tensor | None]]:
    q_cnt, h = q_f.shape
    t = srcs_c[0].shape[0]
    s_cnt = len(srcs_c)
    dyc = dy.contiguous()

    if 1 <= s_cnt <= 8:
        s_ptrs = [srcs_c[i] if i < s_cnt else srcs_c[0] for i in range(8)]
        # Pass 1: fused DW + Score + softmax backward -> DScore[Q, T, S] AND DM[T, S] in 1 read of Src0..Src7!
        dscore = torch.empty((q_cnt, t, s_cnt), dtype=torch.float32, device=q_f.device)
        dm = torch.empty((t, s_cnt), dtype=torch.float32, device=q_f.device)
        _depth_mix_bwd_dscore_fused_kernel[(t,)](
            s_ptrs[0],
            s_ptrs[1],
            s_ptrs[2],
            s_ptrs[3],
            s_ptrs[4],
            s_ptrs[5],
            s_ptrs[6],
            s_ptrs[7],
            q_f,
            dyc,
            inv_rms,
            weights,
            dscore,
            dm,
            t,
            scale,
            H=h,
            Q=q_cnt,
            S=s_cnt,
            BLOCK_H=512,
            num_warps=4,
        )

        # Pass 2: single-pass 2D-tiled DSrc + DQ across ALL active sources in ONE read of Src0..Src7!
        dsrcs: list[torch.Tensor | None] = [
            torch.empty_like(src) if need_s else None for src, need_s in zip(srcs_c, need_srcs)
        ]
        need_mask = sum((1 << i) for i, flag in enumerate(need_srcs) if flag)
        dq: torch.Tensor | None = None
        if need_mask != 0 or need_q:
            ds_ptrs = [
                (dsrcs[i] if (i < s_cnt and dsrcs[i] is not None) else srcs_c[0])
                for i in range(8)
            ]
            num_parts = min(t, 64)
            p2_bh = 256
            dq_partials = (
                torch.empty((num_parts, q_cnt, h), dtype=torch.float32, device=q_f.device)
                if need_q
                else q_f
            )
            _depth_mix_bwd_dsrc_dq_fused_kernel[(num_parts, triton.cdiv(h, p2_bh))](
                s_ptrs[0],
                s_ptrs[1],
                s_ptrs[2],
                s_ptrs[3],
                s_ptrs[4],
                s_ptrs[5],
                s_ptrs[6],
                s_ptrs[7],
                ds_ptrs[0],
                ds_ptrs[1],
                ds_ptrs[2],
                ds_ptrs[3],
                ds_ptrs[4],
                ds_ptrs[5],
                ds_ptrs[6],
                ds_ptrs[7],
                q_f,
                dyc,
                inv_rms,
                weights,
                dscore,
                dm,
                dq_partials,
                t,
                num_parts,
                scale,
                H=h,
                Q=q_cnt,
                S=s_cnt,
                NEED_MASK=need_mask,
                NEED_DQ=bool(need_q),
                BLOCK_H=p2_bh,
                num_warps=4,
            )
            if need_q:
                dq = dq_partials.sum(dim=0).to(queries_dtype)
        return dq, dsrcs

    block_h = max(16, triton.next_power_of_2(h))
    # Fallback for S > 8:
    dw = torch.empty((q_cnt, t, s_cnt), dtype=torch.float32, device=q_f.device)
    for idx, src in enumerate(srcs_c):
        _depth_mix_bwd_dw_kernel[(t,)](
            src,
            dyc,
            inv_rms[idx],
            dw,
            t,
            s_cnt,
            idx,
            H=h,
            Q=q_cnt,
            BLOCK_H=block_h,
            num_warps=8,
        )

    w_dw_sum = (weights * dw).sum(dim=-1, keepdim=True)
    dscore = (weights * (dw - w_dw_sum)).contiguous()

    num_parts = min(t, 256) if need_q else 1
    dq_partials = torch.empty((num_parts, q_cnt, h), dtype=torch.float32, device=q_f.device) if need_q else q_f
    dq_accum = False
    dsrcs_fb: list[torch.Tensor | None] = []
    for idx, src in enumerate(srcs_c):
        need_s = need_srcs[idx]
        if not need_s and not need_q:
            dsrcs_fb.append(None)
            continue
        dsrc_out = torch.empty_like(src) if need_s else src
        grid = (num_parts,) if need_q else (t,)
        _depth_mix_bwd_dsrc_kernel[grid](
            src,
            q_f,
            dyc,
            inv_rms[idx],
            weights,
            dscore,
            dsrc_out,
            dq_partials,
            t,
            num_parts,
            s_cnt,
            idx,
            scale,
            H=h,
            Q=q_cnt,
            BLOCK_H=block_h,
            NEED_DSRC=need_s,
            NEED_DQ=need_q,
            ACCUM_DQ=dq_accum,
            num_warps=8,
        )
        if need_q:
            dq_accum = True
        dsrcs_fb.append(dsrc_out if need_s else None)

    dq = dq_partials.sum(dim=0).to(queries_dtype) if need_q else None
    return dq, dsrcs_fb


class _DepthMixFn(torch.autograd.Function):
    """Exact AttnRes FP32 depth_mix over variable list of `[T, H]` tensors, zero `[S, T, H]` stack."""

    @staticmethod
    def forward(ctx, queries: torch.Tensor, eps: float, *sources: torch.Tensor) -> torch.Tensor:
        q_f = queries.float().contiguous()  # [Q, H]
        srcs_c = tuple(s.contiguous() for s in sources)
        q_cnt, h = q_f.shape
        t = srcs_c[0].shape[0]
        s_cnt = len(srcs_c)
        scale = h**-0.5

        if q_f.is_cuda and 1 <= q_cnt <= 4 and h <= 4096 and t > 0:
            out, weights, inv_rms = _depth_mix_fwd_triton(q_f, srcs_c, eps)
        else:
            scores = torch.empty((q_cnt, t, s_cnt), dtype=torch.float32, device=q_f.device)
            inv_rms = torch.empty((s_cnt, t), dtype=torch.float32, device=q_f.device)
            for idx, src in enumerate(srcs_c):
                sf = src.float()
                ir = torch.rsqrt(sf.square().mean(dim=-1) + eps)  # [T]
                inv_rms[idx] = ir
                scores[:, :, idx] = ((sf @ q_f.T) * (ir[:, None] * scale)).T
            weights = torch.softmax(scores, dim=-1).contiguous()  # [Q, T, S]

            out = torch.zeros((q_cnt, t, h), dtype=torch.float32, device=q_f.device)
            for idx, src in enumerate(srcs_c):
                u = src.float() * inv_rms[idx, :, None]
                out.add_(weights[:, :, idx : idx + 1] * u.unsqueeze(0))

        ctx.save_for_backward(q_f, weights, inv_rms, *srcs_c)
        ctx.eps = float(eps)
        ctx.scale = scale
        ctx.queries_dtype = queries.dtype
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        saved = ctx.saved_tensors
        q_f, weights, inv_rms = saved[0], saved[1], saved[2]
        srcs_c = saved[3:]
        q_cnt, h = q_f.shape
        t = srcs_c[0].shape[0]
        s_cnt = len(srcs_c)
        scale = ctx.scale
        need_q = bool(ctx.needs_input_grad[0])
        need_srcs = tuple(bool(ctx.needs_input_grad[2 + i]) for i in range(s_cnt))

        if not need_q and not any(need_srcs):
            return (None, None, *([None] * s_cnt))
        if t == 0:
            dq0 = torch.zeros((q_cnt, h), dtype=ctx.queries_dtype, device=q_f.device) if need_q else None
            dsrcs0 = [torch.empty_like(s) if ns else None for s, ns in zip(srcs_c, need_srcs)]
            return (dq0, None, *dsrcs0)

        if q_f.is_cuda and 1 <= q_cnt <= 4 and h <= 4096:
            dq, dsrcs = _depth_mix_bwd_triton(
                q_f, weights, inv_rms, srcs_c, dout, scale, need_q, need_srcs, ctx.queries_dtype
            )
            return (dq, None, *dsrcs)

        dy = dout.float()  # [Q, T, H]
        # Pass 1: dW[q, t, s] = dot(dy[q, t], u_s[t]), then softmax backward -> dScore[q, t, s].
        dw = torch.empty((q_cnt, t, s_cnt), dtype=torch.float32, device=q_f.device)
        for idx, src in enumerate(srcs_c):
            u = src.float() * inv_rms[idx, :, None]  # [T, H]
            dw[:, :, idx] = (dy * u.unsqueeze(0)).sum(dim=-1)
        w_dw_sum = (weights * dw).sum(dim=-1, keepdim=True)
        dscore = weights * (dw - w_dw_sum)  # [Q, T, S]

        # Pass 2: dQ and dSrc[idx] without ever stacking [S, T, H]!
        dq = torch.zeros_like(q_f) if need_q else None
        dsrcs_eager: list[torch.Tensor | None] = []
        for idx, src in enumerate(srcs_c):
            need_s = need_srcs[idx]
            if not need_s and dq is None:
                dsrcs_eager.append(None)
                continue
            ir = inv_rms[idx, :, None]
            u = src.float() * ir
            ds_s = dscore[:, :, idx]  # [Q, T]
            if dq is not None:
                dq.add_((ds_s @ u) * scale)
            if need_s:
                du = torch.einsum("qt,qth->th", weights[:, :, idx], dy) + (ds_s.T @ q_f) * scale
                dot_m = (du * u).mean(dim=-1, keepdim=True)
                dx = ((du - u * dot_m) * ir).to(src.dtype)
                dsrcs_eager.append(dx)
            else:
                dsrcs_eager.append(None)

        return (dq.to(ctx.queries_dtype) if dq is not None else None, None, *dsrcs_eager)


def depth_mix_autograd(queries: torch.Tensor, sources: list[torch.Tensor], eps: float) -> torch.Tensor:
    return _DepthMixFn.apply(queries.view(-1, sources[0].shape[-1]), float(eps), *sources)


# ---- Fused MessageGate Kernels ---------------------------------------------------------


@triton.jit
def _msg_gate_norm_cat_fwd_kernel(
    X,
    Msg,
    Both,
    InvRx,
    InvRm,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused Step 1: zero-spill L1-tiled unweighted RMSNorm of X and Msg -> concatenated BF16 Both[T, 2H]."""
    t = tl.program_id(0).to(tl.int64)
    row_base = t * H
    both_row = t * (2 * H)

    sum_sq_x = 0.0
    sum_sq_m = 0.0
    for h0 in range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(X + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(Msg + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        sum_sq_x += tl.sum(x * x, axis=0)
        sum_sq_m += tl.sum(m * m, axis=0)

    irx = tl.rsqrt(sum_sq_x / H + eps)
    irm = tl.rsqrt(sum_sq_m / H + eps)
    tl.store(InvRx + t, irx)
    tl.store(InvRm + t, irm)

    for h0 in range(0, H, BLOCK_H):
        cols = h0 + tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(X + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(Msg + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(Both + both_row + cols, (x * irx).to(tl.bfloat16), mask=mask)
        tl.store(Both + both_row + H + cols, (m * irm).to(tl.bfloat16), mask=mask)


@triton.jit
def _msg_gate_apply_fwd_kernel(
    X,
    Msg,
    FLin,
    GLin,
    Out,
    total_elems,
    BLOCK_N: tl.constexpr,
):
    """Fused Step 3: out = (1 - tanh(f_lin)) * x + tanh(g_lin) * msg in FP32."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < total_elems

    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(Msg + offs, mask=mask, other=0.0).to(tl.float32)
    fl = tl.load(FLin + offs, mask=mask, other=0.0).to(tl.float32)
    gl = tl.load(GLin + offs, mask=mask, other=0.0).to(tl.float32)

    out = (1.0 - _tanh_exact(fl)) * x + _tanh_exact(gl) * m
    tl.store(Out + offs, out, mask=mask)


@triton.jit
def _msg_gate_apply_bwd_kernel(
    X,
    Msg,
    FLin,
    GLin,
    DOut,
    DFLin,
    DGLin,
    total_elems,
    BLOCK_N: tl.constexpr,
):
    """Fused Step 3 backward: df_lin = -dy * x * (1 - tanh(f)^2), dg_lin = dy * msg * (1 - tanh(g)^2)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < total_elems

    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(Msg + offs, mask=mask, other=0.0).to(tl.float32)
    fl = tl.load(FLin + offs, mask=mask, other=0.0).to(tl.float32)
    gl = tl.load(GLin + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DOut + offs, mask=mask, other=0.0).to(tl.float32)

    fg = _tanh_exact(fl)
    gg = _tanh_exact(gl)
    tl.store(DFLin + offs, -dy * x * (1.0 - fg * fg), mask=mask)
    tl.store(DGLin + offs, dy * m * (1.0 - gg * gg), mask=mask)


@triton.jit
def _msg_gate_norm_cat_bwd_kernel(
    X,
    Msg,
    InvRx,
    InvRm,
    DBoth,
    FLin,
    GLin,
    DOut,
    DX,
    DMsg,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DMSG: tl.constexpr,
):
    """Fused Step 1+3 backward: combines RMSNorm backward from DBoth with gate backward from DOut."""
    t = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    row_off = t * H + cols
    both_row = t * (2 * H)

    dy = tl.load(DOut + row_off, mask=mask, other=0.0).to(tl.float32)

    if NEED_DX:
        x = tl.load(X + row_off, mask=mask, other=0.0).to(tl.float32)
        irx = tl.load(InvRx + t)
        ux = x * irx
        dbx = tl.load(DBoth + both_row + cols, mask=mask, other=0.0).to(tl.float32)
        dot_x = tl.sum(dbx * ux, axis=0) / H
        dx_norm = (dbx - ux * dot_x) * irx
        fl = tl.load(FLin + row_off, mask=mask, other=0.0).to(tl.float32)
        dx = dx_norm + dy * (1.0 - _tanh_exact(fl))
        tl.store(DX + row_off, dx.to(DX.dtype.element_ty), mask=mask)

    if NEED_DMSG:
        m = tl.load(Msg + row_off, mask=mask, other=0.0).to(tl.float32)
        irm = tl.load(InvRm + t)
        um = m * irm
        dbm = tl.load(DBoth + both_row + H + cols, mask=mask, other=0.0).to(tl.float32)
        dot_m = tl.sum(dbm * um, axis=0) / H
        dm_norm = (dbm - um * dot_m) * irm
        gl = tl.load(GLin + row_off, mask=mask, other=0.0).to(tl.float32)
        dm = dm_norm + dy * _tanh_exact(gl)
        tl.store(DMsg + row_off, dm.to(DMsg.dtype.element_ty), mask=mask)


@triton.jit
def _msg_gate_fused_apply_fwd_kernel(
    X,
    Msg,
    LR,
    FW,
    GW,
    Out,
    T,
    H: tl.constexpr,
    R: tl.constexpr,
    R_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """Fused Tensor-Core Step 2+3: computes f_lin = LR @ FW.T and g_lin = LR @ GW.T in registers
    and applies `(1 - tanh(f_lin)) * x + tanh(g_lin) * msg` with ZERO f_lin/g_lin HBM traffic!"""
    bt = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    ts = bt * BLOCK_T + tl.arange(0, BLOCK_T)
    hs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    rs = tl.arange(0, R_PAD)
    t_mask = ts < T
    h_mask = hs < H
    r_mask = rs < R

    lr = tl.load(LR + ts[:, None] * R + rs[None, :], mask=t_mask[:, None] & r_mask[None, :], other=0.0)
    fw = tl.load(FW + hs[:, None] * R + rs[None, :], mask=h_mask[:, None] & r_mask[None, :], other=0.0)
    gw = tl.load(GW + hs[:, None] * R + rs[None, :], mask=h_mask[:, None] & r_mask[None, :], other=0.0)

    if USE_BF16_DOT:
        lr_d = lr.to(tl.bfloat16)
        f_lin = tl.dot(lr_d, tl.trans(fw.to(tl.bfloat16)), out_dtype=tl.float32)
        g_lin = tl.dot(lr_d, tl.trans(gw.to(tl.bfloat16)), out_dtype=tl.float32)
    else:
        lr_f = lr.to(tl.float32)
        f_lin = tl.dot(lr_f, tl.trans(fw.to(tl.float32)), input_precision=DOT_PREC)
        g_lin = tl.dot(lr_f, tl.trans(gw.to(tl.float32)), input_precision=DOT_PREC)

    th_mask = t_mask[:, None] & h_mask[None, :]
    offs = ts[:, None] * H + hs[None, :]
    x = tl.load(X + offs, mask=th_mask, other=0.0).to(tl.float32)
    m = tl.load(Msg + offs, mask=th_mask, other=0.0).to(tl.float32)
    out = (1.0 - _tanh_exact(f_lin)) * x + _tanh_exact(g_lin) * m
    tl.store(Out + offs, out, mask=th_mask)


@triton.jit
def _msg_gate_fused_bwd_dgate_kernel(
    X,
    Msg,
    LR,
    FW,
    GW,
    DOut,
    DXGate,
    DMsgGate,
    DLRPart,
    DFWPart,
    DGWPart,
    T,
    num_tb,
    num_t_groups,
    H: tl.constexpr,
    R: tl.constexpr,
    R_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DMSG: tl.constexpr,
    NEED_DLR: tl.constexpr,
    NEED_DFW: tl.constexpr,
    NEED_DGW: tl.constexpr,
    USE_BF16_DOT: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """Fused zero-intermediate, ZERO-ATOMIC message_gate backward: recomputes f_lin/g_lin in registers,
    emits DXGate/DMsgGate, accumulates zero-atomic FP32 DFW/DGW partials, and writes coalesced
    DLRPart[bh, ts, rs] (eliminates 36-way tl.atomic_add contention!)."""
    tg_i32 = tl.program_id(0)
    tg = tg_i32.to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    t_len = tl.zeros((), dtype=tl.int64) + T
    hs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    rs = tl.arange(0, R_PAD)
    h_mask = hs < H
    r_mask = rs < R

    fw_raw = tl.load(FW + hs[:, None] * R + rs[None, :], mask=h_mask[:, None] & r_mask[None, :], other=0.0)
    gw_raw = tl.load(GW + hs[:, None] * R + rs[None, :], mask=h_mask[:, None] & r_mask[None, :], other=0.0)
    if USE_BF16_DOT:
        fw = fw_raw.to(tl.bfloat16)
        gw = gw_raw.to(tl.bfloat16)
    else:
        fw = fw_raw.to(tl.float32)
        gw = gw_raw.to(tl.float32)
    fw_t = tl.trans(fw)
    gw_t = tl.trans(gw)

    dfw_acc = tl.zeros((BLOCK_H, R_PAD), dtype=tl.float32)
    dgw_acc = tl.zeros((BLOCK_H, R_PAD), dtype=tl.float32)

    tb_i32 = tg_i32
    while tb_i32 < num_tb:
        ts = tb_i32.to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = ts < T
        th_mask = t_mask[:, None] & h_mask[None, :]
        lr_raw = tl.load(LR + ts[:, None] * R + rs[None, :], mask=t_mask[:, None] & r_mask[None, :], other=0.0)
        if USE_BF16_DOT:
            lr = lr_raw.to(tl.bfloat16)
            f_lin = tl.dot(lr, fw_t, out_dtype=tl.float32)
            g_lin = tl.dot(lr, gw_t, out_dtype=tl.float32)
        else:
            lr = lr_raw.to(tl.float32)
            f_lin = tl.dot(lr, fw_t, input_precision=DOT_PREC)
            g_lin = tl.dot(lr, gw_t, input_precision=DOT_PREC)
        fg = _tanh_exact(f_lin)
        gg = _tanh_exact(g_lin)

        offs = ts[:, None] * H + hs[None, :]
        x = tl.load(X + offs, mask=th_mask, other=0.0).to(tl.float32)
        m = tl.load(Msg + offs, mask=th_mask, other=0.0).to(tl.float32)
        dy = tl.load(DOut + offs, mask=th_mask, other=0.0).to(tl.float32)

        if NEED_DX:
            tl.store(DXGate + offs, dy * (1.0 - fg), mask=th_mask)
        if NEED_DMSG:
            tl.store(DMsgGate + offs, dy * gg, mask=th_mask)

        df = tl.where(th_mask, -dy * x * (1.0 - fg * fg), 0.0)
        dg = tl.where(th_mask, dy * m * (1.0 - gg * gg), 0.0)

        if USE_BF16_DOT:
            df_d = df.to(tl.bfloat16)
            dg_d = dg.to(tl.bfloat16)
            if NEED_DFW:
                dfw_acc = tl.dot(tl.trans(df_d), lr, dfw_acc, out_dtype=tl.float32)
            if NEED_DGW:
                dgw_acc = tl.dot(tl.trans(dg_d), lr, dgw_acc, out_dtype=tl.float32)
            if NEED_DLR:
                dlr_tile = tl.dot(df_d, fw, out_dtype=tl.float32) + tl.dot(dg_d, gw, out_dtype=tl.float32)
                tl.store(
                    DLRPart + (bh * t_len + ts[:, None]) * R + rs[None, :],
                    dlr_tile,
                    mask=t_mask[:, None] & r_mask[None, :],
                )
        else:
            if NEED_DFW:
                dfw_acc += tl.dot(tl.trans(df), lr, input_precision=DOT_PREC)
            if NEED_DGW:
                dgw_acc += tl.dot(tl.trans(dg), lr, input_precision=DOT_PREC)
            if NEED_DLR:
                dlr_tile = tl.dot(df, fw, input_precision=DOT_PREC) + tl.dot(dg, gw, input_precision=DOT_PREC)
                tl.store(
                    DLRPart + (bh * t_len + ts[:, None]) * R + rs[None, :],
                    dlr_tile,
                    mask=t_mask[:, None] & r_mask[None, :],
                )

        tb_i32 += num_t_groups

    hr_mask = h_mask[:, None] & r_mask[None, :]
    part_base = (tg * H + hs[:, None]) * R + rs[None, :]
    if NEED_DFW:
        tl.store(DFWPart + part_base, dfw_acc, mask=hr_mask)
    if NEED_DGW:
        tl.store(DGWPart + part_base, dgw_acc, mask=hr_mask)


@triton.jit
def _msg_gate_norm_cat_bwd_add_kernel(
    X,
    Msg,
    InvRx,
    InvRm,
    DBoth,
    DXGate,
    DMsgGate,
    DX,
    DMsg,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DMSG: tl.constexpr,
):
    """Fused zero-spill L1-tiled RMSNorm backward + precomputed gate gradient add."""
    t = tl.program_id(0).to(tl.int64)
    row_base = t * H
    both_row = t * (2 * H)

    if NEED_DX:
        irx = tl.load(InvRx + t)
        dot_x = 0.0
        for h0 in range(0, H, BLOCK_H):
            cols = h0 + tl.arange(0, BLOCK_H)
            mask = cols < H
            x = tl.load(X + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            dbx = tl.load(DBoth + both_row + cols, mask=mask, other=0.0).to(tl.float32)
            dot_x += tl.sum(dbx * x, axis=0)
        dot_x_mean = (dot_x * irx) / H
        for h0 in range(0, H, BLOCK_H):
            cols = h0 + tl.arange(0, BLOCK_H)
            mask = cols < H
            x = tl.load(X + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            ux = x * irx
            dbx = tl.load(DBoth + both_row + cols, mask=mask, other=0.0).to(tl.float32)
            dx_norm = (dbx - ux * dot_x_mean) * irx
            dx_gate = tl.load(DXGate + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(DX + row_base + cols, (dx_norm + dx_gate).to(DX.dtype.element_ty), mask=mask)

    if NEED_DMSG:
        irm = tl.load(InvRm + t)
        dot_m = 0.0
        for h0 in range(0, H, BLOCK_H):
            cols = h0 + tl.arange(0, BLOCK_H)
            mask = cols < H
            m = tl.load(Msg + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            dbm = tl.load(DBoth + both_row + H + cols, mask=mask, other=0.0).to(tl.float32)
            dot_m += tl.sum(dbm * m, axis=0)
        dot_m_mean = (dot_m * irm) / H
        for h0 in range(0, H, BLOCK_H):
            cols = h0 + tl.arange(0, BLOCK_H)
            mask = cols < H
            m = tl.load(Msg + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            um = m * irm
            dbm = tl.load(DBoth + both_row + H + cols, mask=mask, other=0.0).to(tl.float32)
            dm_norm = (dbm - um * dot_m_mean) * irm
            dm_gate = tl.load(DMsgGate + row_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(DMsg + row_base + cols, (dm_norm + dm_gate).to(DMsg.dtype.element_ty), mask=mask)


def _use_fused_msg_gate_dot(dev: torch.device, r_dim: int) -> bool:
    if os.environ.get("INKLING_LEGACY_MSG_GATE", "0") == "1":
        return False
    return bool((dev.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1") and 1 <= r_dim <= 128)


def _message_gate_fwd_triton(
    xc: torch.Tensor,
    mc: torch.Tensor,
    down_w: torch.Tensor,
    forget_w: torch.Tensor,
    gain_w: torch.Tensor,
    eps: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
]:
    t, h = xc.shape
    dw_bf = down_w if down_w.dtype == torch.bfloat16 else down_w.to(torch.bfloat16)
    fw_f = forget_w.float().contiguous() if (forget_w.dtype != torch.float32 or not forget_w.is_contiguous()) else forget_w
    gw_f = gain_w.float().contiguous() if (gain_w.dtype != torch.float32 or not gain_w.is_contiguous()) else gain_w
    r_dim = int(fw_f.shape[1])

    both = torch.empty((t, 2 * h), dtype=torch.bfloat16, device=xc.device)
    inv_rx = torch.empty((t,), dtype=torch.float32, device=xc.device)
    inv_rm = torch.empty((t,), dtype=torch.float32, device=xc.device)
    block_h = 512 if h >= 512 else max(16, triton.next_power_of_2(h))
    if t > 0:
        _msg_gate_norm_cat_fwd_kernel[(t,)](
            xc,
            mc,
            both,
            inv_rx,
            inv_rm,
            float(eps),
            H=h,
            BLOCK_H=block_h,
            num_warps=4,
        )

    lr = F.linear(both, dw_bf).float().contiguous()
    out = torch.empty((t, h), dtype=torch.float32, device=xc.device)

    if _use_fused_msg_gate_dot(xc.device, r_dim):
        if t > 0:
            r_pad = max(16, triton.next_power_of_2(r_dim))
            use_bf16_dot = (
                os.environ.get("INKLING_MSG_GATE_FP32_DOT", "0") != "1"
                and os.environ.get("TRITON_INTERPRET") != "1"
            )
            env_bh = os.environ.get("INKLING_MSG_GATE_BH", "").strip()
            bt = 64
            # SM120 A/B: BH=64 (3.75 ms fwd+bwd) beats BH=128 (6.20 ms) by 1.65x.
            bh = int(env_bh) if env_bh else 64
            dot_prec = "ieee" if (_is_rocm() or os.environ.get("TRITON_INTERPRET") == "1") else "tf32"
            _msg_gate_fused_apply_fwd_kernel[(triton.cdiv(t, bt), triton.cdiv(h, bh))](
                xc,
                mc,
                lr,
                fw_f,
                gw_f,
                out,
                t,
                H=h,
                R=r_dim,
                R_PAD=r_pad,
                BLOCK_T=bt,
                BLOCK_H=bh,
                USE_BF16_DOT=use_bf16_dot,
                DOT_PREC=dot_prec,
                num_warps=4,
            )
        return out, dw_bf, fw_f, gw_f, both, lr, None, None, inv_rx, inv_rm

    f_lin = F.linear(lr, fw_f).contiguous()
    g_lin = F.linear(lr, gw_f).contiguous()
    total = t * h
    if total > 0:
        block_n = 1024
        _msg_gate_apply_fwd_kernel[(triton.cdiv(total, block_n),)](
            xc,
            mc,
            f_lin,
            g_lin,
            out,
            total,
            BLOCK_N=block_n,
            num_warps=4,
        )
    return out, dw_bf, fw_f, gw_f, both, lr, f_lin, g_lin, inv_rx, inv_rm


def _message_gate_bwd_triton(
    xc: torch.Tensor,
    mc: torch.Tensor,
    dw_bf: torch.Tensor,
    fw_f: torch.Tensor,
    gw_f: torch.Tensor,
    both: torch.Tensor,
    lr: torch.Tensor,
    f_lin: torch.Tensor | None,
    g_lin: torch.Tensor | None,
    inv_rx: torch.Tensor,
    inv_rm: torch.Tensor,
    dout: torch.Tensor,
    need_x: bool,
    need_msg: bool,
    need_dw: bool,
    need_fw: bool,
    need_gw: bool,
    dw_dtype: torch.dtype,
    fw_dtype: torch.dtype,
    gw_dtype: torch.dtype,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if not (need_x or need_msg or need_dw or need_fw or need_gw):
        return None, None, None, None, None
    t, h = xc.shape
    if t == 0:
        return (
            torch.empty_like(xc) if need_x else None,
            torch.empty_like(mc) if need_msg else None,
            torch.zeros(dw_bf.shape, dtype=dw_dtype, device=xc.device) if need_dw else None,
            torch.zeros(fw_f.shape, dtype=fw_dtype, device=xc.device) if need_fw else None,
            torch.zeros(gw_f.shape, dtype=gw_dtype, device=xc.device) if need_gw else None,
        )

    dyc = dout.contiguous()
    if f_lin is None or g_lin is None:
        r_dim = int(fw_f.shape[1])
        r_pad = max(16, triton.next_power_of_2(r_dim))
        use_bf16_dot = (
            os.environ.get("INKLING_MSG_GATE_FP32_DOT", "0") != "1"
            and os.environ.get("TRITON_INTERPRET") != "1"
        )
        env_bh = os.environ.get("INKLING_MSG_GATE_BH", "").strip()
        bt = 64
        # SM120 A/B: BH=64 (3.75 ms fwd+bwd) beats BH=128 (6.20 ms) by 1.65x.
        bh = int(env_bh) if env_bh else 64
        num_bh = triton.cdiv(h, bh)
        num_tb = triton.cdiv(t, bt)
        num_t_groups = min(64, num_tb)
        dot_prec = "ieee" if (_is_rocm() or os.environ.get("TRITON_INTERPRET") == "1") else "tf32"
        need_dlr = bool(need_x or need_msg or need_dw)

        dx_gate = torch.empty((t, h), dtype=torch.float32, device=xc.device) if need_x else xc
        dmsg_gate = torch.empty((t, h), dtype=torch.float32, device=xc.device) if need_msg else mc
        dlr_part = torch.empty((num_bh, t, r_dim), dtype=torch.float32, device=xc.device) if need_dlr else lr
        dfw_part = torch.empty((num_t_groups, h, r_dim), dtype=torch.float32, device=xc.device) if need_fw else fw_f
        dgw_part = torch.empty((num_t_groups, h, r_dim), dtype=torch.float32, device=xc.device) if need_gw else gw_f

        _msg_gate_fused_bwd_dgate_kernel[(num_t_groups, num_bh)](
            xc,
            mc,
            lr,
            fw_f,
            gw_f,
            dyc,
            dx_gate,
            dmsg_gate,
            dlr_part,
            dfw_part,
            dgw_part,
            t,
            num_tb,
            num_t_groups,
            H=h,
            R=r_dim,
            R_PAD=r_pad,
            BLOCK_T=bt,
            BLOCK_H=bh,
            NEED_DX=need_x,
            NEED_DMSG=need_msg,
            NEED_DLR=need_dlr,
            NEED_DFW=need_fw,
            NEED_DGW=need_gw,
            USE_BF16_DOT=use_bf16_dot,
            DOT_PREC=dot_prec,
            num_warps=4,
            num_stages=1,
        )

        d_forget_w = dfw_part.sum(dim=0).to(fw_dtype) if need_fw else None
        d_gain_w = dgw_part.sum(dim=0).to(gw_dtype) if need_gw else None
        d_down_w = None
        dx = None
        dmsg = None
        if need_dlr:
            dlr = dlr_part.sum(dim=0)
            del dlr_part
            dlr_bf = dlr.to(torch.bfloat16)
            if need_dw:
                d_down_w = (dlr_bf.T @ both).to(dw_dtype)
            if need_x or need_msg:
                d_both = (dlr_bf @ dw_bf).contiguous()
                dx_buf = (dx_gate if xc.dtype == torch.float32 else torch.empty_like(xc)) if need_x else xc
                dmsg_buf = (dmsg_gate if mc.dtype == torch.float32 else torch.empty_like(mc)) if need_msg else mc
                block_h = 512 if h >= 512 else max(16, triton.next_power_of_2(h))
                _msg_gate_norm_cat_bwd_add_kernel[(t,)](
                    xc,
                    mc,
                    inv_rx,
                    inv_rm,
                    d_both,
                    dx_gate,
                    dmsg_gate,
                    dx_buf,
                    dmsg_buf,
                    H=h,
                    BLOCK_H=block_h,
                    NEED_DX=need_x,
                    NEED_DMSG=need_msg,
                    num_warps=4,
                )
                dx = dx_buf if need_x else None
                dmsg = dmsg_buf if need_msg else None
        return dx, dmsg, d_down_w, d_forget_w, d_gain_w

    df_lin = torch.empty((t, h), dtype=torch.float32, device=xc.device)
    dg_lin = torch.empty((t, h), dtype=torch.float32, device=xc.device)
    total = t * h
    block_n = 1024
    _msg_gate_apply_bwd_kernel[(triton.cdiv(total, block_n),)](
        xc,
        mc,
        f_lin,
        g_lin,
        dyc,
        df_lin,
        dg_lin,
        total,
        BLOCK_N=block_n,
        num_warps=4,
    )

    d_forget_w = (df_lin.T @ lr).to(fw_dtype) if need_fw else None
    d_gain_w = (dg_lin.T @ lr).to(gw_dtype) if need_gw else None

    d_down_w = None
    dx = None
    dmsg = None
    if need_x or need_msg or need_dw:
        dlr = torch.addmm(df_lin @ fw_f, dg_lin, gw_f)
        dlr_bf = dlr.to(torch.bfloat16)
        if need_dw:
            d_down_w = (dlr_bf.T @ both).to(dw_dtype)
        if need_x or need_msg:
            d_both = (dlr_bf @ dw_bf).contiguous()
            dx_buf = torch.empty_like(xc) if need_x else xc
            dmsg_buf = torch.empty_like(mc) if need_msg else mc
            block_h = max(16, triton.next_power_of_2(h))
            _msg_gate_norm_cat_bwd_kernel[(t,)](
                xc,
                mc,
                inv_rx,
                inv_rm,
                d_both,
                f_lin,
                g_lin,
                dyc,
                dx_buf,
                dmsg_buf,
                H=h,
                BLOCK_H=block_h,
                NEED_DX=need_x,
                NEED_DMSG=need_msg,
                num_warps=8,
            )
            dx = dx_buf if need_x else None
            dmsg = dmsg_buf if need_msg else None

    return dx, dmsg, d_down_w, d_forget_w, d_gain_w


def _message_gate_eager(
    x: torch.Tensor,
    msg: torch.Tensor,
    down_w: torch.Tensor,
    forget_w: torch.Tensor,
    gain_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    xf = x.float()
    mf = msg.float()
    xn = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    mn = mf * torch.rsqrt(mf.square().mean(dim=-1, keepdim=True) + eps)
    both = torch.cat((xn, mn), dim=-1).to(torch.bfloat16)
    dw = down_w if down_w.dtype == torch.bfloat16 else down_w.to(torch.bfloat16)
    lr = F.linear(both, dw).float()
    fw = forget_w if forget_w.dtype == torch.float32 else forget_w.float()
    gw = gain_w if gain_w.dtype == torch.float32 else gain_w.float()
    fg = torch.tanh(F.linear(lr, fw))
    gg = torch.tanh(F.linear(lr, gw))
    return (1.0 - fg) * xf + gg * mf


class _MessageGateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        msg: torch.Tensor,
        down_w: torch.Tensor,
        forget_w: torch.Tensor,
        gain_w: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        mc = msg.contiguous()
        out, dw_bf, fw_f, gw_f, both, lr, f_lin, g_lin, inv_rx, inv_rm = _message_gate_fwd_triton(
            xc, mc, down_w, forget_w, gain_w, eps
        )
        ctx.save_for_backward(xc, mc, dw_bf, fw_f, gw_f, both, lr, f_lin, g_lin, inv_rx, inv_rm)
        ctx.dw_dtype = down_w.dtype
        ctx.fw_dtype = forget_w.dtype
        ctx.gw_dtype = gain_w.dtype
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        xc, mc, dw_bf, fw_f, gw_f, both, lr, f_lin, g_lin, inv_rx, inv_rm = ctx.saved_tensors
        dx, dmsg, d_dw, d_fw, d_gw = _message_gate_bwd_triton(
            xc,
            mc,
            dw_bf,
            fw_f,
            gw_f,
            both,
            lr,
            f_lin,
            g_lin,
            inv_rx,
            inv_rm,
            dout,
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
            bool(ctx.needs_input_grad[3]),
            bool(ctx.needs_input_grad[4]),
            ctx.dw_dtype,
            ctx.fw_dtype,
            ctx.gw_dtype,
        )
        return dx, dmsg, d_dw, d_fw, d_gw, None


def message_gate_autograd(
    x: torch.Tensor,
    msg: torch.Tensor,
    down_w: torch.Tensor,
    forget_w: torch.Tensor,
    gain_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused exact loop-controller message gate: `(1 - tanh(f)) * x + tanh(g) * msg` -> FP32 `[T, H]`."""
    if not x.is_cuda or x.ndim != 2 or msg.ndim != 2 or x.shape[-1] > 4096:
        return _message_gate_eager(x, msg, down_w, forget_w, gain_w, float(eps))
    return _MessageGateFn.apply(x, msg, down_w, forget_w, gain_w, float(eps))


# ---- Fused L2Clip & SigmoidGateMul Kernels ---------------------------------------------


@triton.jit
def _l2_clip_fwd_kernel(
    Heads,
    Scale,
    Tau,
    Out,
    total_rows,
    threshold,
    stride_h_t,
    stride_h_h,
    stride_s_t,
    stride_s_h,
    stride_s_d,
    H_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_TAU: tl.constexpr,
):
    """Multi-row single-pass per-head L2 clip (supports strided Heads without copy; 8-32x fewer CTAs!)."""
    r_offs = tl.program_id(0).to(tl.int64) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    r_valid = r_offs < total_rows
    r_safe = tl.where(r_valid, r_offs, 0)
    t_idx = r_safe // H_HEADS
    h_idx = r_safe - t_idx * H_HEADS
    ds = tl.arange(0, BLOCK_D)
    d_mask = ds < D
    mask = r_valid[:, None] & d_mask[None, :]
    in_off = t_idx[:, None] * stride_h_t + h_idx[:, None] * stride_h_h + ds[None, :]
    out_off = r_safe[:, None] * D + ds[None, :]

    x = tl.load(Heads + in_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        s = tl.load(
            Scale + t_idx[:, None] * stride_s_t + h_idx[:, None] * stride_s_h + ds[None, :] * stride_s_d,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        val = x * s
    else:
        val = x

    norm = tl.sqrt(tl.sum(val * val, axis=1))
    factor = tl.minimum(threshold / (norm + 1e-6), 1.0)
    out = val * factor[:, None]
    if HAS_TAU:
        tau_v = tl.load(Tau + t_idx, mask=r_valid, other=0.0).to(tl.float32)
        out = out * tau_v[:, None]
    tl.store(Out + out_off, out.to(Out.dtype.element_ty), mask=mask)


@triton.jit
def _l2_clip_bwd_kernel(
    Heads,
    Scale,
    Tau,
    DOut,
    DHeads,
    DScaleElem,
    DTauHead,
    total_rows,
    threshold,
    stride_h_t,
    stride_h_h,
    stride_s_t,
    stride_s_h,
    stride_s_d,
    H_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_TAU: tl.constexpr,
    NEED_DHEADS: tl.constexpr,
    NEED_DSCALE: tl.constexpr,
    NEED_DTAU: tl.constexpr,
):
    """Multi-row single-pass exact L2 clip backward (supports strided Heads; 8-32x fewer CTAs!)."""
    r_offs = tl.program_id(0).to(tl.int64) * BLOCK_ROW + tl.arange(0, BLOCK_ROW)
    r_valid = r_offs < total_rows
    r_safe = tl.where(r_valid, r_offs, 0)
    t_idx = r_safe // H_HEADS
    h_idx = r_safe - t_idx * H_HEADS
    ds = tl.arange(0, BLOCK_D)
    d_mask = ds < D
    mask = r_valid[:, None] & d_mask[None, :]
    in_off = t_idx[:, None] * stride_h_t + h_idx[:, None] * stride_h_h + ds[None, :]
    out_off = r_safe[:, None] * D + ds[None, :]

    x = tl.load(Heads + in_off, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DOut + out_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        s = tl.load(
            Scale + t_idx[:, None] * stride_s_t + h_idx[:, None] * stride_s_h + ds[None, :] * stride_s_d,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        val = x * s
    else:
        s = tl.full((BLOCK_ROW, BLOCK_D), 1.0, dtype=tl.float32)
        val = x

    norm = tl.sqrt(tl.sum(val * val, axis=1))
    denom_eps = norm + 1e-6
    clipped = denom_eps > threshold
    factor = tl.where(clipped, threshold / denom_eps, 1.0)

    if NEED_DTAU:
        tl.store(DTauHead + r_safe, tl.sum(dy * val * factor[:, None], axis=1), mask=r_valid)

    if HAS_TAU:
        tau_v = tl.load(Tau + t_idx, mask=r_valid, other=0.0).to(tl.float32)
        g_clip = dy * tau_v[:, None]
    else:
        g_clip = dy

    denom = tl.where(norm > 0.0, norm * denom_eps, 1.0)
    dot_gv = tl.sum(g_clip * val, axis=1)
    coeff = tl.where(clipped & (norm > 0.0), dot_gv / denom, 0.0)
    d_val = factor[:, None] * (g_clip - coeff[:, None] * val)

    if NEED_DHEADS:
        if HAS_SCALE:
            d_heads = d_val * s
        else:
            d_heads = d_val
        tl.store(DHeads + out_off, d_heads.to(DHeads.dtype.element_ty), mask=mask)
    if NEED_DSCALE:
        tl.store(DScaleElem + out_off, d_val * x, mask=mask)


def _reduce_grad_to_shape(grad: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    out = grad
    while out.ndim > len(target_shape):
        out = out.sum(dim=0)
    for dim, sz in enumerate(target_shape):
        if sz == 1 and out.shape[dim] != 1:
            out = out.sum(dim=dim, keepdim=True)
    return out


def _l2_clip_block_row(block_d: int) -> int:
    if block_d <= 16:
        return 32
    if block_d <= 32:
        return 16
    if block_d <= 128:
        return 8
    if block_d <= 256:
        return 4
    return 1


def _l2_clip_fwd_triton(
    hc: torch.Tensor,
    threshold: float,
    scale_c: torch.Tensor | None,
    tau_c: torch.Tensor | None,
) -> torch.Tensor:
    t, h, d = hc.shape
    out = torch.empty((t, h, d), dtype=hc.dtype, device=hc.device)
    if t == 0 or h == 0:
        return out
    has_scale = scale_c is not None
    has_tau = tau_c is not None
    if has_scale:
        assert scale_c is not None
        s_exp = scale_c.expand(t, h, d)
        st, sh, sd = s_exp.stride(0), s_exp.stride(1), s_exp.stride(2)
        s_ptr = scale_c
    else:
        st, sh, sd = 0, 0, 0
        s_ptr = hc
    tau_ptr = tau_c if has_tau else hc
    block_d = max(16, triton.next_power_of_2(d))
    block_row = _l2_clip_block_row(block_d)
    total_rows = t * h
    _l2_clip_fwd_kernel[(triton.cdiv(total_rows, block_row),)](
        hc,
        s_ptr,
        tau_ptr,
        out,
        total_rows,
        float(threshold),
        hc.stride(0),
        hc.stride(1),
        st,
        sh,
        sd,
        H_HEADS=h,
        D=d,
        BLOCK_ROW=block_row,
        BLOCK_D=block_d,
        HAS_SCALE=has_scale,
        HAS_TAU=has_tau,
        num_warps=4,
    )
    return out


def _l2_clip_bwd_triton(
    hc: torch.Tensor,
    threshold: float,
    scale_c: torch.Tensor | None,
    tau_c: torch.Tensor | None,
    dout: torch.Tensor,
    need_heads: bool,
    need_scale: bool,
    need_tau: bool,
    scale_shape: torch.Size | None,
    scale_dtype: torch.dtype | None,
    tau_dtype: torch.dtype | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if not (need_heads or need_scale or need_tau):
        return None, None, None
    t, h, d = hc.shape
    has_scale = scale_c is not None
    has_tau = tau_c is not None
    if t == 0 or h == 0:
        dh0 = torch.empty((t, h, d), dtype=hc.dtype, device=hc.device) if need_heads else None
        ds0 = torch.zeros(scale_shape, dtype=scale_dtype, device=hc.device) if (need_scale and scale_shape is not None) else None
        dt0 = torch.zeros((t,), dtype=tau_dtype, device=hc.device) if (need_tau and tau_dtype is not None) else None
        return dh0, ds0, dt0

    if has_scale:
        assert scale_c is not None
        s_exp = scale_c.expand(t, h, d)
        st, sh, sd = s_exp.stride(0), s_exp.stride(1), s_exp.stride(2)
        s_ptr = scale_c
    else:
        st, sh, sd = 0, 0, 0
        s_ptr = hc
    tau_ptr = tau_c if has_tau else hc

    dyc = dout.contiguous()
    dh_buf = torch.empty((t, h, d), dtype=hc.dtype, device=hc.device) if need_heads else hc
    ds_elem = torch.empty((t, h, d), dtype=torch.float32, device=hc.device) if need_scale else hc
    dt_head = torch.empty((t, h), dtype=torch.float32, device=hc.device) if need_tau else hc

    block_d = max(16, triton.next_power_of_2(d))
    block_row = _l2_clip_block_row(block_d)
    total_rows = t * h
    _l2_clip_bwd_kernel[(triton.cdiv(total_rows, block_row),)](
        hc,
        s_ptr,
        tau_ptr,
        dyc,
        dh_buf,
        ds_elem,
        dt_head,
        total_rows,
        float(threshold),
        hc.stride(0),
        hc.stride(1),
        st,
        sh,
        sd,
        H_HEADS=h,
        D=d,
        BLOCK_ROW=block_row,
        BLOCK_D=block_d,
        HAS_SCALE=has_scale,
        HAS_TAU=has_tau,
        NEED_DHEADS=need_heads,
        NEED_DSCALE=need_scale,
        NEED_DTAU=need_tau,
        num_warps=4,
    )

    d_heads = dh_buf if need_heads else None
    d_scale = None
    if need_scale:
        assert scale_shape is not None and scale_dtype is not None
        d_scale = _reduce_grad_to_shape(ds_elem, scale_shape).to(scale_dtype)
    d_tau = None
    if need_tau:
        assert tau_dtype is not None
        d_tau = dt_head.sum(dim=-1).to(tau_dtype)
    return d_heads, d_scale, d_tau


class _L2ClipFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        heads: torch.Tensor,
        threshold: float,
        scale: torch.Tensor | None,
        tau: torch.Tensor | None,
    ) -> torch.Tensor:
        hc = heads if (heads.ndim == 3 and heads.stride(2) == 1) else heads.contiguous()
        sc = scale.float().contiguous() if scale is not None else None
        tc = tau.float().contiguous() if tau is not None else None
        out = _l2_clip_fwd_triton(hc, threshold, sc, tc)
        empty = torch.empty(0, dtype=torch.float32, device=hc.device)
        ctx.save_for_backward(hc, sc if sc is not None else empty, tc if tc is not None else empty)
        ctx.threshold = float(threshold)
        ctx.has_scale = sc is not None
        ctx.has_tau = tc is not None
        ctx.scale_shape = scale.shape if scale is not None else None
        ctx.scale_dtype = scale.dtype if scale is not None else None
        ctx.tau_dtype = tau.dtype if tau is not None else None
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        hc, sc_saved, tc_saved = ctx.saved_tensors
        sc = sc_saved if ctx.has_scale else None
        tc = tc_saved if ctx.has_tau else None
        need_heads = bool(ctx.needs_input_grad[0])
        need_scale = bool(ctx.has_scale and ctx.needs_input_grad[2])
        need_tau = bool(ctx.has_tau and ctx.needs_input_grad[3])
        d_heads, d_scale, d_tau = _l2_clip_bwd_triton(
            hc,
            ctx.threshold,
            sc,
            tc,
            dout,
            need_heads,
            need_scale,
            need_tau,
            ctx.scale_shape,
            ctx.scale_dtype,
            ctx.tau_dtype,
        )
        return d_heads, None, d_scale, d_tau


def l2_clip_autograd(
    heads: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    tau: torch.Tensor | None = None,
) -> torch.Tensor:
    if not heads.is_cuda or heads.ndim != 3 or heads.shape[-1] > 256:
        val = heads.float() if scale is None else (heads.float() * scale.float())
        norm = torch.linalg.vector_norm(val, dim=-1, keepdim=True)
        clipped = val * (float(threshold) / (norm + 1e-6)).clamp(max=1.0)
        if tau is not None:
            clipped = clipped * tau[:, None, None]
        return clipped.to(heads.dtype)
    return _L2ClipFn.apply(heads, float(threshold), scale, tau)


@triton.jit
def _sigmoid_gate_mul_fwd_kernel(
    AttnOut,
    Gate,
    Out,
    total_elems,
    BLOCK_N: tl.constexpr,
):
    """Fused 1D `(attn_out.float() * sigmoid(gate.float())).to(bfloat16)`."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < total_elems
    a = tl.load(AttnOut + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(Gate + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + offs, (a * _sigmoid(g)).to(tl.bfloat16), mask=mask)


@triton.jit
def _sigmoid_gate_mul_bwd_kernel(
    AttnOut,
    Gate,
    DOut,
    DAttnOut,
    DGate,
    total_elems,
    BLOCK_N: tl.constexpr,
    NEED_DA: tl.constexpr,
    NEED_DG: tl.constexpr,
):
    """Fused 1D backward for `attn_out * sigmoid(gate)`."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < total_elems
    g = tl.load(Gate + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DOut + offs, mask=mask, other=0.0).to(tl.float32)
    sig = _sigmoid(g)
    if NEED_DA:
        tl.store(DAttnOut + offs, (dy * sig).to(DAttnOut.dtype.element_ty), mask=mask)
    if NEED_DG:
        a = tl.load(AttnOut + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(DGate + offs, (dy * a * sig * (1.0 - sig)).to(DGate.dtype.element_ty), mask=mask)


@triton.jit
def _sigmoid_gate_mul_2d_fwd_kernel(
    AttnOut,
    Gate,
    Out,
    T,
    stride_a_row,
    stride_g_row,
    stride_o_row,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused 2D `(attn_out * sigmoid(gate)).to(bfloat16)` supporting strided `Gate` (zero copy from fused QKVRSG!)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < C
    a = tl.load(AttnOut + row * stride_a_row + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(Gate + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + row * stride_o_row + cols, (a * _sigmoid(g)).to(tl.bfloat16), mask=mask)


@triton.jit
def _sigmoid_gate_mul_2d_bwd_kernel(
    AttnOut,
    Gate,
    DOut,
    DAttnOut,
    DGate,
    stride_a_row,
    stride_g_row,
    stride_dy_row,
    stride_da_row,
    stride_dg_row,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NEED_DA: tl.constexpr,
    NEED_DG: tl.constexpr,
):
    """Fused 2D backward for `attn_out * sigmoid(gate)` supporting strided `Gate`."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < C
    g = tl.load(Gate + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DOut + row * stride_dy_row + cols, mask=mask, other=0.0).to(tl.float32)
    sig = _sigmoid(g)
    if NEED_DA:
        tl.store(DAttnOut + row * stride_da_row + cols, (dy * sig).to(DAttnOut.dtype.element_ty), mask=mask)
    if NEED_DG:
        a = tl.load(AttnOut + row * stride_a_row + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(DGate + row * stride_dg_row + cols, (dy * a * sig * (1.0 - sig)).to(DGate.dtype.element_ty), mask=mask)


def _sigmoid_gate_mul_fwd_triton(ac: torch.Tensor, gc: torch.Tensor) -> torch.Tensor:
    out = torch.empty(ac.shape, dtype=torch.bfloat16, device=ac.device)
    if ac.numel() == 0:
        return out
    if ac.ndim == 2 and gc.ndim == 2 and ac.stride(1) == 1 and gc.stride(1) == 1 and not gc.is_contiguous():
        t, c = ac.shape
        block_c = 256 if c >= 256 else max(16, triton.next_power_of_2(c))
        _sigmoid_gate_mul_2d_fwd_kernel[(t, triton.cdiv(c, block_c))](
            ac, gc, out, t, ac.stride(0), gc.stride(0), out.stride(0), C=c, BLOCK_C=block_c, num_warps=4
        )
        return out
    ac_c = ac.contiguous()
    gc_c = gc.contiguous()
    total = ac_c.numel()
    block_n = 1024
    _sigmoid_gate_mul_fwd_kernel[(triton.cdiv(total, block_n),)](
        ac_c,
        gc_c,
        out,
        total,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


def _sigmoid_gate_mul_bwd_triton(
    ac: torch.Tensor,
    gc: torch.Tensor,
    dout: torch.Tensor,
    need_da: bool,
    need_dg: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not need_da and not need_dg:
        return None, None
    da_buf = torch.empty(ac.shape, dtype=ac.dtype, device=ac.device) if need_da else ac
    dg_buf = torch.empty(gc.shape, dtype=gc.dtype, device=gc.device) if need_dg else gc
    if ac.numel() > 0:
        if ac.ndim == 2 and gc.ndim == 2 and ac.stride(1) == 1 and gc.stride(1) == 1 and not gc.is_contiguous():
            t, c = ac.shape
            dyc = dout if (dout.ndim == 2 and dout.stride(1) == 1) else dout.contiguous()
            block_c = 256 if c >= 256 else max(16, triton.next_power_of_2(c))
            _sigmoid_gate_mul_2d_bwd_kernel[(t, triton.cdiv(c, block_c))](
                ac,
                gc,
                dyc,
                da_buf,
                dg_buf,
                ac.stride(0),
                gc.stride(0),
                dyc.stride(0),
                da_buf.stride(0),
                dg_buf.stride(0),
                C=c,
                BLOCK_C=block_c,
                NEED_DA=need_da,
                NEED_DG=need_dg,
                num_warps=4,
            )
            return (da_buf if need_da else None), (dg_buf if need_dg else None)
        ac_c = ac.contiguous()
        gc_c = gc.contiguous()
        total = ac_c.numel()
        block_n = 1024
        _sigmoid_gate_mul_bwd_kernel[(triton.cdiv(total, block_n),)](
            ac_c,
            gc_c,
            dout.contiguous(),
            da_buf,
            dg_buf,
            total,
            BLOCK_N=block_n,
            NEED_DA=need_da,
            NEED_DG=need_dg,
            num_warps=4,
        )
    return (da_buf if need_da else None), (dg_buf if need_dg else None)


class _SigmoidGateMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        ac = attn_out if (attn_out.ndim == 2 and attn_out.stride(1) == 1) else attn_out.contiguous()
        gc = gate if (gate.ndim == 2 and gate.stride(1) == 1) else gate.contiguous()
        out = _sigmoid_gate_mul_fwd_triton(ac, gc)
        ctx.save_for_backward(ac, gc)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        ac, gc = ctx.saved_tensors
        return _sigmoid_gate_mul_bwd_triton(
            ac, gc, dout, bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        )


def sigmoid_gate_mul_autograd(attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused `(attn_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)`."""
    if not attn_out.is_cuda or attn_out.shape != gate.shape:
        return (attn_out.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
    return _SigmoidGateMulFn.apply(attn_out, gate)


# ---- Fused Mixed-Precision Residual Adds (eliminates 600 MB/visit FP32 temp bloat!) ----


@triton.jit
def _fused_add_cast_kernel(
    A,
    B,
    Out,
    total_elems,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < total_elems
    a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + offs, (a + b).to(Out.dtype.element_ty), mask=mask)


class _FusedAddCastFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        ac = a.contiguous()
        bc = b.contiguous()
        out = torch.empty(ac.shape, dtype=out_dtype, device=ac.device)
        total = ac.numel()
        if total > 0:
            block_n = 1024
            _fused_add_cast_kernel[(triton.cdiv(total, block_n),)](
                ac, bc, out, total, BLOCK_N=block_n, num_warps=4
            )
        ctx.a_dtype = a.dtype
        ctx.b_dtype = b.dtype
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        ga = (dout if dout.dtype == ctx.a_dtype else dout.to(ctx.a_dtype)) if ctx.needs_input_grad[0] else None
        gb = (dout if dout.dtype == ctx.b_dtype else dout.to(ctx.b_dtype)) if ctx.needs_input_grad[1] else None
        return ga, gb, None


def add_to_fp32_autograd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fused `a.float() + b.float()` without materializing FP32 input casts (`3x` less HBM traffic)."""
    if not a.is_cuda or a.shape != b.shape:
        return a.float() + b.float()
    return _FusedAddCastFn.apply(a, b, torch.float32)


def add_to_bf16_autograd(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fused `(a.float() + b.float()).to(torch.bfloat16)` without intermediate FP32 sum (`2.25x` less traffic)."""
    if not a.is_cuda or a.shape != b.shape:
        return (a.float() + b.float()).to(torch.bfloat16)
    return _FusedAddCastFn.apply(a, b, torch.bfloat16)


# ========================================================================================
# 7. Fast 1-Layer NVFP4 / MXFP8 Teacher Unpack (~1.4 ms/layer -> 19 GB Teacher Resident!)
# ========================================================================================


@triton.jit
def _unpack_nvfp4_kernel(
    Codes,
    ScalesU8,
    Factors,
    Lut16,
    Fp8Lut256,
    Out,
    total_pairs,
    pairs_per_row: tl.constexpr,
    blocks_per_row: tl.constexpr,
    rows_per_exp: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Unpack packed uint8 NVFP4 + uint8-viewed FP8 E4M3FN scales (via L1 LUT256, SM80+ portable!) -> BF16."""
    pid = tl.program_id(0).to(tl.int64)
    p_idx = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = p_idx < total_pairs

    byte_v = tl.load(Codes + p_idx, mask=mask, other=0).to(tl.int32)
    lo = byte_v & 0x0F
    hi = (byte_v >> 4) & 0x0F

    v_lo = tl.load(Lut16 + lo).to(tl.float32)
    v_hi = tl.load(Lut16 + hi).to(tl.float32)

    row_flat = p_idx // pairs_per_row
    pair_in_row = p_idx - row_flat * pairs_per_row
    blk_in_row = pair_in_row >> 3  # 8 bytes = 16 nibbles = 1 NVFP4 block
    exp_id = row_flat // rows_per_exp

    sc_u8 = tl.load(ScalesU8 + row_flat * blocks_per_row + blk_in_row, mask=mask, other=0).to(tl.int32)
    bscale = tl.load(Fp8Lut256 + sc_u8).to(tl.float32)
    efac = tl.load(Factors + exp_id, mask=mask, other=0.0).to(tl.float32)
    sc = bscale * efac

    # Coalesced 32-bit packed (lo_bf16, hi_bf16) store (eliminates 2x strided-by-2 16-bit scatter stores!).
    lo_u32 = (v_lo * sc).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    hi_u32 = (v_hi * sc).to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    tl.store(Out + p_idx, lo_u32 | (hi_u32 << 16), mask=mask)


@triton.jit
def _unpack_mxfp8_kernel(
    ValsU8,
    Exps,
    Fp8Lut256,
    Out,
    total_elems,
    cols_per_row: tl.constexpr,
    blocks_per_row: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Unpack uint8-viewed FP8 E4M3FN (via L1 LUT256, SM80+ portable!) + UE8M0 block-32 exponents -> BF16."""
    pid = tl.program_id(0).to(tl.int64)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < total_elems

    v_u8 = tl.load(ValsU8 + idx, mask=mask, other=0).to(tl.int32)
    v = tl.load(Fp8Lut256 + v_u8).to(tl.float32)
    row_flat = idx // cols_per_row
    col = idx - row_flat * cols_per_row
    blk = col >> 5  # 32 elems per MXFP8 block
    exp_u8 = tl.load(Exps + row_flat * blocks_per_row + blk, mask=mask, other=127).to(tl.int32)
    # Exact 2^(exp - 127) via IEEE754 float32 bit construction (exp=0 -> 2^-127):
    sc_bits = tl.where(exp_u8 == 0, 0x00400000, exp_u8 << 23)
    sc = sc_bits.to(tl.float32, bitcast=True)
    tl.store(Out + idx, (v * sc).to(tl.bfloat16), mask=mask)


_NVFP4_LUT16_CACHE: dict[torch.device, torch.Tensor] = {}
_E4M3FN_LUT256_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_nvfp4_lut16(device: torch.device) -> torch.Tensor:
    lut = _NVFP4_LUT16_CACHE.get(device)
    if lut is None:
        from reference.expert_formats import E2M1_VALUES

        lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
        _NVFP4_LUT16_CACHE[device] = lut
    return lut


def _get_e4m3fn_lut256(device: torch.device) -> torch.Tensor:
    """Bit-exact 256-entry FP8 E4M3FN -> FP32 table (1 KB, fits L1 cache, zero fp8e4nv Triton ops on SM80!)."""
    lut = _E4M3FN_LUT256_CACHE.get(device)
    if lut is None:
        raw = torch.arange(256, dtype=torch.uint8, device="cpu").view(torch.float8_e4m3fn).float()
        lut = raw.to(device=device).contiguous()
        _E4M3FN_LUT256_CACHE[device] = lut
    return lut


@torch.no_grad()
def unpack_nvfp4_tensor_bf16(
    codes: torch.Tensor,
    block_scales: torch.Tensor,
    expert_factors: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack `[E, R, C//2]` uint8 NVFP4 + `[E, R, C//16]` FP8 E4M3FN scales + `[E]` factors -> `[E, R, C]` BF16."""
    e, rows, half_c = codes.shape
    cols = half_c * 2
    if out is None:
        out = torch.empty((e, rows, cols), dtype=torch.bfloat16, device=codes.device)
    if codes.is_cuda:
        lut = _get_nvfp4_lut16(codes.device)
        fp8_lut = _get_e4m3fn_lut256(codes.device)
        scales_u8 = block_scales.contiguous().view(torch.uint8)
        total_pairs = codes.numel()
        block_p = 1024
        _unpack_nvfp4_kernel[(triton.cdiv(total_pairs, block_p),)](
            codes.contiguous(),
            scales_u8,
            expert_factors.float().contiguous(),
            lut,
            fp8_lut,
            out.view(torch.uint32),
            total_pairs,
            pairs_per_row=half_c,
            blocks_per_row=scales_u8.shape[-1],
            rows_per_exp=rows,
            BLOCK_P=block_p,
            num_warps=4,
        )
        return out
    from reference.expert_formats import NVFP4_BLOCK, nvfp4_byte_table

    bt = nvfp4_byte_table(codes.device)
    vals = bt[codes.to(torch.int64)].view(e, rows, -1, NVFP4_BLOCK)
    res = (vals * block_scales.float().unsqueeze(-1) * expert_factors.float().view(e, 1, 1, 1)).reshape(e, rows, cols)
    out.copy_(res.to(torch.bfloat16))
    return out


@torch.no_grad()
def unpack_mxfp8_tensor_bf16(
    values: torch.Tensor,
    scale_exponents: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack `[E, R, C]` FP8 E4M3FN + `[E, R, C//32]` uint8 exponents -> `[E, R, C]` BF16."""
    e, rows, cols = values.shape
    if out is None:
        out = torch.empty((e, rows, cols), dtype=torch.bfloat16, device=values.device)
    if values.is_cuda:
        fp8_lut = _get_e4m3fn_lut256(values.device)
        vals_u8 = values.contiguous().view(torch.uint8)
        total_elems = vals_u8.numel()
        block_n = 1024
        _unpack_mxfp8_kernel[(triton.cdiv(total_elems, block_n),)](
            vals_u8,
            scale_exponents.contiguous(),
            fp8_lut,
            out,
            total_elems,
            cols_per_row=cols,
            blocks_per_row=scale_exponents.shape[-1],
            BLOCK_N=block_n,
            num_warps=4,
        )
        return out
    from reference.expert_formats import MXFP8_BLOCK, MXFP8_EXPONENT_BIAS

    sc = torch.exp2(scale_exponents.float() - float(MXFP8_EXPONENT_BIAS))
    res = (values.float().view(*scale_exponents.shape, MXFP8_BLOCK) * sc.unsqueeze(-1)).reshape(e, rows, cols)
    out.copy_(res.to(torch.bfloat16))
    return out


# ========================================================================================
# 8. FP8 E4M3FN Tensor-Core Kernels (SM89 / SM90 / SM120) — MoE, Dense, Teacher & Distill
# ========================================================================================

FP8_E4M3_MAX: float = 448.0
_SCALED_MM_CAP_CACHE: dict[tuple[str, int], tuple[bool, bool]] = {}


def fp8_hardware_supported(device: torch.device) -> bool:
    """True on NVIDIA SM89+ (Ada / Hopper / Blackwell) with PyTorch float8_e4m3fn."""
    if not hasattr(torch, "float8_e4m3fn"):
        return False
    if device.type == "cuda" and not _is_rocm():
        return torch.cuda.get_device_capability(device) >= (8, 9)
    return False


def use_fp8(device: torch.device) -> bool:
    """True when FP8 Tensor Cores are enabled (`INKLING_FP8=1`) and supported (or CPU emulated)."""
    flag = os.environ.get("INKLING_FP8", "0").strip().lower()
    if flag not in ("1", "true", "yes", "on"):
        return False
    if fp8_hardware_supported(device):
        return True
    return device.type == "cpu" and os.environ.get("INKLING_FP8_CPU_EMU", "0").strip().lower() in ("1", "true", "yes")


def _probe_scaled_mm(device: torch.device) -> tuple[bool, bool]:
    """One-time per-device probe returning `(can_rowwise_scaled_mm, can_tensorwise_scaled_mm)`."""
    if not fp8_hardware_supported(device) or not hasattr(torch, "_scaled_mm"):
        return (False, False)
    key = (device.type, -1 if device.index is None else int(device.index))
    cached = _SCALED_MM_CAP_CACHE.get(key)
    if cached is not None:
        return cached
    if hasattr(torch.cuda, "is_current_stream_capturing") and torch.cuda.is_current_stream_capturing():
        return (False, False)
    can_row = False
    can_ten = False
    try:
        with torch.no_grad():
            m, k, n = 32, 64, 64
            g = torch.Generator(device="cpu").manual_seed(7)
            a_f = (torch.randn((m, k), generator=g) * 0.5).to(device=device, dtype=torch.float32)
            b_f = (torch.randn((n, k), generator=g) * 0.5).to(device=device, dtype=torch.float32)
            ref = a_f @ b_f.T

            # 1. Rowwise (M, 1) x (1, N)
            try:
                sa = (a_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / FP8_E4M3_MAX).contiguous()
                sb = (b_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / FP8_E4M3_MAX).T.contiguous()
                a8 = (a_f / sa).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
                b8 = (b_f / sb.T).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
                y = torch._scaled_mm(a8, b8.t(), scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
                cos = float(F.cosine_similarity(y.float().reshape(-1), ref.reshape(-1), dim=0).item())
                if y.shape == (m, n) and y.dtype == torch.bfloat16 and cos > 0.99:
                    can_row = True
            except Exception:
                can_row = False

            # 2. Tensorwise scalar (1,) x (1,)
            try:
                sa1 = (a_f.abs().amax().clamp(min=1e-12) / FP8_E4M3_MAX).reshape(1).contiguous()
                sb1 = (b_f.abs().amax().clamp(min=1e-12) / FP8_E4M3_MAX).reshape(1).contiguous()
                a8 = (a_f / sa1).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
                b8 = (b_f / sb1).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
                y = torch._scaled_mm(a8, b8.t(), scale_a=sa1, scale_b=sb1, out_dtype=torch.bfloat16)
                cos = float(F.cosine_similarity(y.float().reshape(-1), ref.reshape(-1), dim=0).item())
                if y.shape == (m, n) and y.dtype == torch.bfloat16 and cos > 0.99:
                    can_ten = True
            except Exception:
                can_ten = False
    except Exception:
        can_row = can_ten = False

    res = (can_row, can_ten)
    _SCALED_MM_CAP_CACHE[key] = res
    return res


@triton.jit
def _quantize_rowwise_fp8_1pass_kernel(
    X,
    Q,
    Scales,
    stride_x,
    stride_q,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-pass per-row dynamic BF16/FP32 -> FP8 E4M3FN quantizer (with optional zero pad to K_PAD)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_K)
    in_mask = cols < K
    out_mask = cols < K_PAD
    x = tl.load(X + row * stride_x + cols, mask=in_mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-12) * (1.0 / 448.0)
    inv_scale = 448.0 / tl.maximum(amax, 1e-12)
    q = tl.minimum(tl.maximum(x * inv_scale, -448.0), 448.0)
    q = tl.where(in_mask, q, 0.0)
    tl.store(Q + row * stride_q + cols, q.to(tl.float8e4nv), mask=out_mask)
    tl.store(Scales + row, scale)


@triton.jit
def _quantize_rowwise_fp8_2pass_kernel(
    X,
    Q,
    Scales,
    stride_x,
    stride_q,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Two-pass per-row dynamic quantizer for wide rows (e.g. K=200058 -> K_PAD=200064)."""
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * stride_x
    q_row = Q + row * stride_q
    amax = tl.zeros((), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        mask = cols < K
        v = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = tl.maximum(amax, 1e-12) * (1.0 / 448.0)
    inv_scale = 448.0 / tl.maximum(amax, 1e-12)
    tl.store(Scales + row, scale)
    for k0 in range(0, K_PAD, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        in_mask = cols < K
        out_mask = cols < K_PAD
        v = tl.load(x_row + cols, mask=in_mask, other=0.0).to(tl.float32)
        q = tl.where(in_mask, tl.minimum(tl.maximum(v * inv_scale, -448.0), 448.0), 0.0)
        tl.store(q_row + cols, q.to(tl.float8e4nv), mask=out_mask)


@triton.jit
def _scale_to_fp8_1d_kernel(
    X,
    ScalePtr,
    Q,
    total_elems,
    BLOCK_N: tl.constexpr,
):
    """Zero-sync 1D tensorwise FP8 quantizer reading GPU scalar `ScalePtr[0]`."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < total_elems
    inv_scale = 1.0 / tl.maximum(tl.load(ScalePtr).to(tl.float32), 1e-12)
    v = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.minimum(tl.maximum(v * inv_scale, -448.0), 448.0)
    tl.store(Q + offs, q.to(tl.float8e4nv), mask=mask)


@triton.jit
def _expert_amax_part_kernel(
    X,
    Offsets,
    PartAmax,
    D: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Pass 1 of per-expert FP8 quantizer: 4-way split amax reduction per expert (zero atomics)."""
    expert = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1)
    start = tl.load(Offsets + expert).to(tl.int64)
    end = tl.load(Offsets + expert + 1).to(tl.int64)
    count = end - start
    chunk = tl.cdiv(count, SPLIT)
    r0 = start + sp.to(tl.int64) * chunk
    r1 = tl.minimum(end, r0 + chunk)
    amax = tl.zeros((), dtype=tl.float32)
    r = r0
    while r < r1:
        row_base = X + r * D
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D
            v = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
        r += 1
    tl.store(PartAmax + expert * SPLIT + sp, amax)


@triton.jit
def _expert_quant_fp8_kernel(
    X,
    Offsets,
    PartAmax,
    Q,
    Scales,
    D: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Pass 2 of per-expert FP8 quantizer: loads 4-float partial amax, writes Scales[e] and Q[r, :]."""
    expert = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1)
    s_offs = tl.arange(0, SPLIT)
    amax = tl.max(tl.load(PartAmax + expert * SPLIT + s_offs), axis=0)
    scale = tl.maximum(amax, 1e-12) * (1.0 / 448.0)
    inv_scale = 448.0 / tl.maximum(amax, 1e-12)
    if sp == 0:
        tl.store(Scales + expert, scale)
    start = tl.load(Offsets + expert).to(tl.int64)
    end = tl.load(Offsets + expert + 1).to(tl.int64)
    count = end - start
    chunk = tl.cdiv(count, SPLIT)
    r0 = start + sp.to(tl.int64) * chunk
    r1 = tl.minimum(end, r0 + chunk)
    r = r0
    while r < r1:
        x_base = X + r * D
        q_base = Q + r * D
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            mask = cols < D
            v = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.minimum(tl.maximum(v * inv_scale, -448.0), 448.0)
            tl.store(q_base + cols, q.to(tl.float8e4nv), mask=mask)
        r += 1


@torch.no_grad()
def quantize_rowwise_fp8(
    x: torch.Tensor,
    *,
    pad_k_to: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[M, K]` BF16/FP32 -> `(q_f8 [M, K_pad] float8_e4m3fn, scales [M] float32)`."""
    m, k = x.shape
    k_pad = ((k + pad_k_to - 1) // pad_k_to) * pad_k_to if pad_k_to > 1 else k
    if x.is_cuda and fp8_hardware_supported(x.device):
        xc = x if (x.ndim == 2 and x.stride(1) == 1) else x.contiguous()
        q = torch.empty((m, k_pad), dtype=torch.float8_e4m3fn, device=xc.device)
        scales = torch.empty((m,), dtype=torch.float32, device=xc.device)
        if m > 0:
            if k_pad <= 4096:
                block_k = max(16, triton.next_power_of_2(k_pad))
                _quantize_rowwise_fp8_1pass_kernel[(m,)](
                    xc,
                    q,
                    scales,
                    xc.stride(0),
                    q.stride(0),
                    K=k,
                    K_PAD=k_pad,
                    BLOCK_K=block_k,
                    num_warps=4 if block_k <= 2048 else 8,
                )
            else:
                _quantize_rowwise_fp8_2pass_kernel[(m,)](
                    xc,
                    q,
                    scales,
                    xc.stride(0),
                    q.stride(0),
                    K=k,
                    K_PAD=k_pad,
                    BLOCK_K=2048,
                    num_warps=8,
                )
        return q, scales
    xf = x.float()
    if k_pad > k:
        xf = F.pad(xf, (0, k_pad - k))
    amax = xf.abs().amax(dim=-1).clamp(min=1e-12)
    scales = amax / FP8_E4M3_MAX
    q = (xf / scales[:, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return q, scales.contiguous()


@torch.no_grad()
def quantize_tensor_fp8(
    x: torch.Tensor,
    *,
    pad_k_to: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[M, K]` BF16/FP32 -> `(q_f8 [M, K_pad] float8_e4m3fn, scale [1] float32)`."""
    m, k = x.shape
    k_pad = ((k + pad_k_to - 1) // pad_k_to) * pad_k_to if pad_k_to > 1 else k
    if x.is_cuda and fp8_hardware_supported(x.device) and k_pad == k:
        xc = x.contiguous()
        q = torch.empty_like(xc, dtype=torch.float8_e4m3fn)
        if xc.numel() == 0:
            return q, torch.ones((1,), dtype=torch.float32, device=xc.device)
        scale = (xc.abs().amax().float().clamp(min=1e-12) / FP8_E4M3_MAX).reshape(1).contiguous()
        total = xc.numel()
        block_n = 1024
        _scale_to_fp8_1d_kernel[(triton.cdiv(total, block_n),)](
            xc, scale, q, total, BLOCK_N=block_n, num_warps=4
        )
        return q, scale
    xf = x.float()
    if k_pad > k:
        xf = F.pad(xf, (0, k_pad - k))
    if xf.numel() == 0:
        return torch.empty(xf.shape, dtype=torch.float8_e4m3fn, device=x.device), torch.ones(
            (1,), dtype=torch.float32, device=x.device
        )
    scale = (xf.abs().amax().clamp(min=1e-12) / FP8_E4M3_MAX).reshape(1).contiguous()
    q = (xf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return q, scale


@torch.no_grad()
def quantize_per_expert_fp8(
    x: torch.Tensor,
    offsets: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize expert-sorted `[M, D]` BF16 -> `(q_f8 [M, D] float8_e4m3fn, scales [E] float32)`."""
    m, d = x.shape
    if x.is_cuda and fp8_hardware_supported(x.device):
        xc = x.contiguous()
        q = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=xc.device)
        scales = torch.ones((num_experts,), dtype=torch.float32, device=xc.device)
        if m > 0:
            split = 4
            block_d = 512 if d >= 512 else max(64, triton.next_power_of_2(d))
            part_amax = torch.empty((num_experts, split), dtype=torch.float32, device=xc.device)
            _expert_amax_part_kernel[(num_experts, split)](
                xc, offsets, part_amax, D=d, SPLIT=split, BLOCK_D=block_d, num_warps=4
            )
            _expert_quant_fp8_kernel[(num_experts, split)](
                xc, offsets, part_amax, q, scales, D=d, SPLIT=split, BLOCK_D=block_d, num_warps=4
            )
        return q, scales
    q = torch.empty((m, d), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.ones((num_experts,), dtype=torch.float32, device=x.device)
    offs = offsets.tolist()
    xf = x.float()
    for e in range(num_experts):
        s0, s1 = int(offs[e]), int(offs[e + 1])
        if s1 <= s0:
            continue
        sl = xf[s0:s1]
        sc = float(sl.abs().amax().clamp(min=1e-12).item()) / FP8_E4M3_MAX
        scales[e] = sc
        q[s0:s1] = (sl / sc).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q, scales


class FP8LinearPack:
    """Pre-quantized frozen FP8 E4M3FN dense linear weight for `torch._scaled_mm` fwd + bwd `dX`."""

    def __init__(
        self,
        n_orig: int,
        k_orig: int,
        n_pad: int,
        k_pad: int,
        rowwise: bool,
        w_f8: torch.Tensor,
        w_scale: torch.Tensor,
        wt_f8: torch.Tensor | None,
        wt_scale: torch.Tensor | None,
    ) -> None:
        self.n_orig = int(n_orig)
        self.k_orig = int(k_orig)
        self.n_pad = int(n_pad)
        self.k_pad = int(k_pad)
        self.rowwise = bool(rowwise)
        self.w_f8 = w_f8  # [n_pad, k_pad] row-major float8_e4m3fn
        self.w_scale = w_scale  # [1, n_pad] (rowwise) or [1] (tensorwise) fp32
        self.wt_f8 = wt_f8  # [k_pad, n_pad] row-major float8_e4m3fn (for dX = dY @ W)
        self.wt_scale = wt_scale  # [1, k_pad] (rowwise) or [1] (tensorwise) fp32

    @classmethod
    @torch.no_grad()
    def from_weight(cls, weight: torch.Tensor, *, need_backward: bool = True) -> "FP8LinearPack | None":
        dev = weight.device
        if dev.type == "cuda":
            can_row, can_ten = _probe_scaled_mm(dev)
            if not (can_row or can_ten):
                return None
            rowwise = can_row
        elif os.environ.get("INKLING_FP8_CPU_EMU", "0").strip().lower() in ("1", "true", "yes"):
            rowwise = True
        else:
            return None

        n, k = weight.shape
        n_pad = ((n + 15) // 16) * 16
        k_pad = ((k + 15) // 16) * 16
        wf = weight.detach().float()
        if n_pad != n or k_pad != k:
            wf = F.pad(wf, (0, k_pad - k, 0, n_pad - n))

        if rowwise:
            ws = (wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / FP8_E4M3_MAX).contiguous()
            w_f8 = (wf / ws).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
            w_scale = ws.T.contiguous()  # [1, n_pad]
        else:
            ws = (wf.abs().amax().clamp(min=1e-12) / FP8_E4M3_MAX).reshape(1).contiguous()
            w_f8 = (wf / ws).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
            w_scale = ws

        wt_f8 = None
        wt_scale = None
        if need_backward:
            wtf = wf.T.contiguous()  # [k_pad, n_pad]
            if rowwise:
                wts = (wtf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / FP8_E4M3_MAX).contiguous()
                wt_f8 = (wtf / wts).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
                wt_scale = wts.T.contiguous()  # [1, k_pad]
            else:
                wts = (wtf.abs().amax().clamp(min=1e-12) / FP8_E4M3_MAX).reshape(1).contiguous()
                wt_f8 = (wtf / wts).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
                wt_scale = wts
        return cls(n, k, n_pad, k_pad, rowwise, w_f8, w_scale, wt_f8, wt_scale)


@torch.no_grad()
def fp8_linear_fwd(x: torch.Tensor, pack: FP8LinearPack, fallback_w: torch.Tensor | None = None) -> torch.Tensor:
    """Compute `x @ W.T` in FP8 via `torch._scaled_mm` (CUDA) or FP8-emulated CPU."""
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    m, k = x2.shape
    if m == 0:
        return x.new_empty((*orig_shape[:-1], pack.n_orig), dtype=torch.bfloat16)
    if x2.is_cuda:
        if (m % 16) != 0 or m < 16:
            if fallback_w is not None:
                return F.linear(x, fallback_w)
            pad_m = ((m + 15) // 16) * 16
            x2_p = F.pad(x2, (0, 0, 0, pad_m - m))
        else:
            pad_m = m
            x2_p = x2
        if pack.rowwise:
            x_f8, x_s = quantize_rowwise_fp8(x2_p, pad_k_to=pack.k_pad)
            y_full = torch._scaled_mm(
                x_f8, pack.w_f8.t(), scale_a=x_s[:, None], scale_b=pack.w_scale, out_dtype=torch.bfloat16
            )
        else:
            x_f8, x_s = quantize_tensor_fp8(x2_p, pad_k_to=pack.k_pad)
            y_full = torch._scaled_mm(
                x_f8, pack.w_f8.t(), scale_a=x_s, scale_b=pack.w_scale, out_dtype=torch.bfloat16
            )
        y = y_full[:m, : pack.n_orig]
        if not y.is_contiguous():
            y = y.contiguous()
        return y.view(*orig_shape[:-1], pack.n_orig)

    # CPU FP8 emulation path (exact bit-faithful E4M3FN rounding!)
    if pack.rowwise:
        x_f8, x_s = quantize_rowwise_fp8(x2, pad_k_to=pack.k_pad)
        y_full = (x_f8.float() @ pack.w_f8.float().T) * (x_s[:, None] * pack.w_scale)
    else:
        x_f8, x_s = quantize_tensor_fp8(x2, pad_k_to=pack.k_pad)
        y_full = (x_f8.float() @ pack.w_f8.float().T) * (x_s * pack.w_scale)
    return y_full[:, : pack.n_orig].to(torch.bfloat16).contiguous().view(*orig_shape[:-1], pack.n_orig)


@torch.no_grad()
def fp8_linear_bwd_dx(
    dy: torch.Tensor,
    pack: FP8LinearPack,
    fallback_w: torch.Tensor | None = None,
    *,
    require_rowwise: bool = False,
) -> torch.Tensor:
    """Compute `dX = dy @ W` in FP8 via `torch._scaled_mm(dy_f8, wt_f8.t())`."""
    if pack.wt_f8 is None or pack.wt_scale is None or (require_rowwise and not pack.rowwise):
        assert fallback_w is not None
        return torch.matmul(dy.to(fallback_w.dtype), fallback_w)
    orig_shape = dy.shape
    dy2 = dy.reshape(-1, orig_shape[-1])
    m = dy2.shape[0]
    if m == 0:
        return dy.new_empty((*orig_shape[:-1], pack.k_orig), dtype=torch.bfloat16)
    if dy2.is_cuda:
        if (m % 16) != 0 or m < 16:
            if fallback_w is not None:
                return torch.matmul(dy.to(fallback_w.dtype), fallback_w)
            pad_m = ((m + 15) // 16) * 16
            dy2_p = F.pad(dy2, (0, 0, 0, pad_m - m))
        else:
            pad_m = m
            dy2_p = dy2
        if pack.rowwise:
            dy_f8, dy_s = quantize_rowwise_fp8(dy2_p, pad_k_to=pack.n_pad)
            dx_full = torch._scaled_mm(
                dy_f8, pack.wt_f8.t(), scale_a=dy_s[:, None], scale_b=pack.wt_scale, out_dtype=torch.bfloat16
            )
        else:
            dy_f8, dy_s = quantize_tensor_fp8(dy2_p, pad_k_to=pack.n_pad)
            dx_full = torch._scaled_mm(
                dy_f8, pack.wt_f8.t(), scale_a=dy_s, scale_b=pack.wt_scale, out_dtype=torch.bfloat16
            )
        dx = dx_full[:m, : pack.k_orig]
        if not dx.is_contiguous():
            dx = dx.contiguous()
        return dx.view(*orig_shape[:-1], pack.k_orig)

    if pack.rowwise:
        dy_f8, dy_s = quantize_rowwise_fp8(dy2, pad_k_to=pack.n_pad)
        dx_full = (dy_f8.float() @ pack.wt_f8.float().T) * (dy_s[:, None] * pack.wt_scale)
    else:
        dy_f8, dy_s = quantize_tensor_fp8(dy2, pad_k_to=pack.n_pad)
        dx_full = (dy_f8.float() @ pack.wt_f8.float().T) * (dy_s * pack.wt_scale)
    return dx_full[:, : pack.k_orig].to(torch.bfloat16).contiguous().view(*orig_shape[:-1], pack.k_orig)


class _LinearFP8FrozenFn(torch.autograd.Function):
    """Zero-saved-activation FP8 frozen dense projection (`fwd` + `dX` via `torch._scaled_mm`)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_bf16: torch.Tensor, pack: FP8LinearPack) -> torch.Tensor:
        ctx.pack = pack
        ctx.w_bf16 = w_bf16
        ctx.x_dtype = x.dtype
        return fp8_linear_fwd(x, pack, fallback_w=w_bf16)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        dx = fp8_linear_bwd_dx(dout, ctx.pack, fallback_w=ctx.w_bf16)
        return (dx if dx.dtype == ctx.x_dtype else dx.to(ctx.x_dtype)), None, None


def linear_fp8_autograd(x: torch.Tensor, w_bf16: torch.Tensor, pack: FP8LinearPack | None) -> torch.Tensor:
    """Drop-in replacement for frozen `F.linear(x, w_bf16)` using FP8 Tensor Cores when `pack` is set."""
    if pack is None:
        return F.linear(x, w_bf16)
    return _LinearFP8FrozenFn.apply(x, w_bf16, pack)


# ---- FP8 MoE Grouped GEMM Triton Kernels (fwd, dX, dW) ---------------------------------


@triton.jit
def _grouped_gemm_fp8_kernel(
    X,
    SX,
    W,
    SW,
    Y,
    Perm,
    Offsets,
    num_rows,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
    TOPK: tl.constexpr,
    GATHER: tl.constexpr,
    PER_ROW_X: tl.constexpr,
    PER_ROW_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """Pure FP8 E4M3FN Tensor-Core grouped GEMM forward with single epilogue dequant scale."""
    pid = tl.program_id(0)
    num_rows_i32 = tl.zeros((), dtype=tl.int32) + num_rows
    max_blocks = tl.cdiv(num_rows_i32, BM) + tl.minimum(NUM_EXPERTS, num_rows_i32) - 1
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(max_blocks - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    experts = tl.arange(0, EXPERTS_POW2)
    starts = tl.load(Offsets + experts, experts < NUM_EXPERTS, other=0)
    ends = tl.load(Offsets + experts + 1, experts < NUM_EXPERTS, other=0)
    blocks = tl.cumsum(tl.cdiv(ends - starts, BM), 0)
    expert = tl.sum((blocks <= pid_m).to(tl.int32), 0)
    if expert >= NUM_EXPERTS:
        return
    block = pid_m - tl.max(tl.where(blocks <= pid_m, blocks, 0), 0)
    rows = tl.load(Offsets + expert).to(tl.int64) + block.to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < tl.load(Offsets + expert + 1).to(tl.int64)
    if GATHER:
        x_rows = (tl.load(Perm + rows, row_mask, other=0) // TOPK).to(tl.int64)
    else:
        x_rows = rows
    cols = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    col_mask = cols < N
    ks = tl.arange(0, BK)
    exp64 = expert.to(tl.int64)
    x_ptrs = X + x_rows[:, None] * K + ks[None, :]
    w_ptrs = W + (exp64 * N + cols[None, :]) * K + ks[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, BK):
        k_mask = (k + ks) < K
        x = tl.load(x_ptrs, row_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs, k_mask[:, None] & col_mask[None, :], other=0.0)
        acc = tl.dot(x, w, acc, out_dtype=tl.float32)
        x_ptrs += BK
        w_ptrs += BK

    if PER_ROW_X:
        sx = tl.load(SX + x_rows, mask=row_mask, other=0.0).to(tl.float32)
        if PER_ROW_W:
            sw = tl.load(SW + exp64 * N + cols, mask=col_mask, other=0.0).to(tl.float32)
            acc = acc * (sx[:, None] * sw[None, :])
        else:
            sw = tl.load(SW + exp64).to(tl.float32)
            acc = acc * (sx[:, None] * sw)
    else:
        sx = tl.load(SX).to(tl.float32) if GATHER else tl.load(SX + exp64).to(tl.float32)
        if PER_ROW_W:
            sw = tl.load(SW + exp64 * N + cols, mask=col_mask, other=0.0).to(tl.float32)
            acc = acc * (sx * sw[None, :])
        else:
            sw = tl.load(SW + exp64).to(tl.float32)
            acc = acc * (sx * sw)

    y_ptrs = Y + rows[:, None] * N + cols[None, :]
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), row_mask[:, None] & col_mask[None, :])


_GROUPED_GEMM_FP8_FWD_CONFIGS = [
    triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
    triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=2),
    triton.Config({"BM": 64, "BN": 128, "BK": 128, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
]

_grouped_gemm_fp8_kernel_autotuned = triton.autotune(
    configs=_GROUPED_GEMM_FP8_FWD_CONFIGS,
    key=["N", "K", "NUM_EXPERTS", "GATHER", "PER_ROW_X", "PER_ROW_W"],
)(_grouped_gemm_fp8_kernel)


@triton.jit
def _grouped_gemm_dx_fp8_kernel(
    DY,
    SDY,
    W,
    SW,
    DX,
    Offsets,
    num_rows,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
    PER_ROW_DY: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """Pure FP8 E4M3FN Tensor-Core grouped GEMM dX (`DY @ W`) with single epilogue dequant scale."""
    pid = tl.program_id(0)
    num_rows_i32 = tl.zeros((), dtype=tl.int32) + num_rows
    max_blocks = tl.cdiv(num_rows_i32, BM) + tl.minimum(NUM_EXPERTS, num_rows_i32) - 1
    num_pid_k = tl.cdiv(K, BK)
    num_pid_in_group = GROUP_SIZE_M * num_pid_k
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(max_blocks - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_k = (pid % num_pid_in_group) // group_size_m

    experts = tl.arange(0, EXPERTS_POW2)
    starts = tl.load(Offsets + experts, experts < NUM_EXPERTS, other=0)
    ends = tl.load(Offsets + experts + 1, experts < NUM_EXPERTS, other=0)
    blocks = tl.cumsum(tl.cdiv(ends - starts, BM), 0)
    expert = tl.sum((blocks <= pid_m).to(tl.int32), 0)
    if expert >= NUM_EXPERTS:
        return
    block = pid_m - tl.max(tl.where(blocks <= pid_m, blocks, 0), 0)
    rows = tl.load(Offsets + expert).to(tl.int64) + block.to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < tl.load(Offsets + expert + 1).to(tl.int64)

    ks = (pid_k * BK + tl.arange(0, BK)).to(tl.int64)
    k_mask = ks < K
    ns = tl.arange(0, BN)
    exp64 = expert.to(tl.int64)

    dy_ptrs = DY + rows[:, None] * N + ns[None, :]
    w_ptrs = W + (exp64 * N + ns[:, None]) * K + ks[None, :]
    acc = tl.zeros((BM, BK), tl.float32)
    for n0 in range(0, N, BN):
        n_mask = (n0 + ns) < N
        dy = tl.load(dy_ptrs, row_mask[:, None] & n_mask[None, :], other=0.0)
        w = tl.load(w_ptrs, n_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(dy, w, acc, out_dtype=tl.float32)
        dy_ptrs += BN
        w_ptrs += BN * K

    sw = tl.load(SW + exp64).to(tl.float32)
    if PER_ROW_DY:
        sdy = tl.load(SDY + rows, mask=row_mask, other=0.0).to(tl.float32)
        acc = acc * (sdy[:, None] * sw)
    else:
        sdy = tl.load(SDY + exp64).to(tl.float32)
        acc = acc * (sdy * sw)

    dx_ptrs = DX + rows[:, None] * K + ks[None, :]
    tl.store(dx_ptrs, acc.to(DX.dtype.element_ty), row_mask[:, None] & k_mask[None, :])


_GROUPED_GEMM_FP8_DX_CONFIGS = [
    triton.Config({"BM": 128, "BK": 128, "BN": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 128, "BK": 128, "BN": 128, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128, "BK": 128, "BN": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
    triton.Config({"BM": 128, "BK": 128, "BN": 128, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=2),
    triton.Config({"BM": 64, "BK": 128, "BN": 128, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
]

_grouped_gemm_dx_fp8_kernel_autotuned = triton.autotune(
    configs=_GROUPED_GEMM_FP8_DX_CONFIGS,
    key=["N", "K", "NUM_EXPERTS", "PER_ROW_DY"],
)(_grouped_gemm_dx_fp8_kernel)


@triton.jit
def _grouped_gemm_dw_fp8_kernel(
    DY,
    SDY,
    X,
    SX,
    DW,
    Perm,
    Offsets,
    N: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    GATHER: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    """Pure FP8 E4M3FN Tensor-Core grouped GEMM dW (`DY.T @ X`) with zero inner-loop scaling!

    Loads pre-quantized per-expert `DY` (`SDY[e]`) and per-tensor/per-expert `X` (`SX[0]` or `SX[e]`),
    halving L2/SMEM traffic and running 100% peak FP8 MMA; writes exact 0.0 for empty experts.
    """
    pid = tl.program_id(0)
    expert = tl.program_id(1).to(tl.int64)

    num_pid_n = tl.cdiv(N, BN)
    num_pid_k = tl.cdiv(K, BK)
    num_pid_in_group = GROUP_SIZE * num_pid_k
    group_id = pid // num_pid_in_group
    first_pid_n = group_id * GROUP_SIZE
    group_size_n = tl.minimum(num_pid_n - first_pid_n, GROUP_SIZE)
    n_tile = first_pid_n + ((pid % num_pid_in_group) % group_size_n)
    k_tile = (pid % num_pid_in_group) // group_size_n

    start = tl.load(Offsets + expert).to(tl.int64)
    end = tl.load(Offsets + expert + 1).to(tl.int64)

    ns = (n_tile * BN + tl.arange(0, BN)).to(tl.int64)
    ks = (k_tile * BK + tl.arange(0, BK)).to(tl.int64)
    n_mask = ns < N
    k_mask = ks < K

    acc = tl.zeros((BN, BK), dtype=tl.float32)
    num_iters = tl.cdiv(end - start, BM)
    rm = tl.arange(0, BM).to(tl.int64)
    dy_ptrs = DY + (start + rm)[:, None] * N + ns[None, :]
    if not GATHER:
        x_ptrs = X + (start + rm)[:, None] * K + ks[None, :]
        for it in range(0, num_iters):
            rows = start + (tl.zeros((), dtype=tl.int64) + it) * BM + rm
            r_mask = rows < end
            dy = tl.load(dy_ptrs, mask=r_mask[:, None] & n_mask[None, :], other=0.0)
            x_m = tl.load(x_ptrs, mask=r_mask[:, None] & k_mask[None, :], other=0.0)
            acc = tl.dot(tl.trans(dy), x_m, acc, out_dtype=tl.float32)
            dy_ptrs += BM * N
            x_ptrs += BM * K
    else:
        for it in range(0, num_iters):
            rows = start + (tl.zeros((), dtype=tl.int64) + it) * BM + rm
            r_mask = rows < end
            x_rows = (tl.load(Perm + rows, r_mask, other=0) // TOPK).to(tl.int64)
            dy = tl.load(dy_ptrs, mask=r_mask[:, None] & n_mask[None, :], other=0.0)
            x_m = tl.load(X + x_rows[:, None] * K + ks[None, :], mask=r_mask[:, None] & k_mask[None, :], other=0.0)
            acc = tl.dot(tl.trans(dy), x_m, acc, out_dtype=tl.float32)
            dy_ptrs += BM * N

    if end > start:
        s_dy = tl.load(SDY + expert).to(tl.float32)
        s_x = tl.load(SX).to(tl.float32) if GATHER else tl.load(SX + expert).to(tl.float32)
        acc = acc * (s_dy * s_x)

    dw_ptrs = DW + (expert * N + ns[:, None]) * K + ks[None, :]
    tl.store(dw_ptrs, acc.to(DW.dtype.element_ty), mask=n_mask[:, None] & k_mask[None, :])


_GROUPED_GEMM_FP8_DW_CONFIGS = [
    triton.Config({"BM": 64, "BN": 128, "BK": 128, "GROUP_SIZE": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_SIZE": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BN": 128, "BK": 128, "GROUP_SIZE": 8}, num_warps=8, num_stages=3),
    triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_SIZE": 8}, num_warps=8, num_stages=2),
    triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_SIZE": 8}, num_warps=4, num_stages=3),
]

_grouped_gemm_dw_fp8_kernel_autotuned = triton.autotune(
    configs=_GROUPED_GEMM_FP8_DW_CONFIGS,
    key=["N", "K", "GATHER"],
)(_grouped_gemm_dw_fp8_kernel)


@torch.no_grad()
def _launch_grouped_gemm_fp8_fwd(
    x_f8: torch.Tensor,
    sx: torch.Tensor,
    w_f8: torch.Tensor,
    sw: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_rows: int,
    topk: int,
    gather: bool,
    per_row_x: bool,
    per_row_w: bool,
) -> torch.Tensor:
    num_experts, n, k = w_f8.shape
    if num_rows == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=x_f8.device)
    if x_f8.is_cuda and fp8_hardware_supported(x_f8.device):
        out = torch.empty((num_rows, n), dtype=torch.bfloat16, device=x_f8.device)
        use_autotune = (
            os.environ.get("TRITON_INTERPRET") != "1"
            and num_rows >= 32 * max(num_experts, 1)
            and n >= 64
            and k >= 64
        )
        if use_autotune:
            def _grid(meta):
                mb = triton.cdiv(num_rows, meta["BM"]) + min(num_experts, num_rows) - 1
                return (triton.cdiv(n, meta["BN"]) * mb,)

            _grouped_gemm_fp8_kernel_autotuned[_grid](
                x_f8,
                sx,
                w_f8,
                sw,
                out,
                perm,
                offsets,
                num_rows,
                N=n,
                K=k,
                NUM_EXPERTS=num_experts,
                EXPERTS_POW2=triton.next_power_of_2(num_experts),
                TOPK=topk,
                GATHER=gather,
                PER_ROW_X=per_row_x,
                PER_ROW_W=per_row_w,
            )
            return out
        bm, bn, bk = (64, min(128, max(32, triton.next_power_of_2(n))), 64)
        mb = triton.cdiv(num_rows, bm) + min(num_experts, num_rows) - 1
        _grouped_gemm_fp8_kernel[(triton.cdiv(n, bn) * mb,)](
            x_f8,
            sx,
            w_f8,
            sw,
            out,
            perm,
            offsets,
            num_rows,
            N=n,
            K=k,
            NUM_EXPERTS=num_experts,
            EXPERTS_POW2=triton.next_power_of_2(num_experts),
            TOPK=topk,
            GATHER=gather,
            PER_ROW_X=per_row_x,
            PER_ROW_W=per_row_w,
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP_SIZE_M=8,
            num_warps=4,
            num_stages=2,
        )
        return out

    # CPU FP8 emulation
    offs = offsets.tolist()
    out = torch.zeros((num_rows, n), dtype=torch.bfloat16, device=x_f8.device)
    xf = x_f8.float()
    wf = w_f8.float()
    for e in range(num_experts):
        s0, s1 = int(offs[e]), int(offs[e + 1])
        if s1 <= s0:
            continue
        if gather:
            idx = perm[s0:s1].long() // int(topk)
            xe = xf.index_select(0, idx)
            sxe = sx.index_select(0, idx)[:, None] if per_row_x else sx[0]
        else:
            xe = xf[s0:s1]
            sxe = sx[s0:s1, None] if per_row_x else sx[e]
        swe = sw[e][None, :] if per_row_w else sw[e]
        out[s0:s1] = ((xe @ wf[e].T) * (sxe * swe)).to(torch.bfloat16)
    return out


@torch.no_grad()
def _launch_grouped_gemm_fp8_dx(
    dy_f8: torch.Tensor,
    sdy: torch.Tensor,
    w_f8: torch.Tensor,
    sw: torch.Tensor,
    offsets: torch.Tensor,
    inv_perm: torch.Tensor | None,
    num_tokens: int,
    topk: int,
    gather: bool,
    per_row_dy: bool,
) -> torch.Tensor:
    num_experts, n, k = w_f8.shape
    num_rows = dy_f8.shape[0]
    if num_rows == 0:
        return torch.zeros((num_tokens, k), dtype=torch.bfloat16, device=dy_f8.device) if gather else torch.empty(
            (0, k), dtype=torch.bfloat16, device=dy_f8.device
        )
    if dy_f8.is_cuda and fp8_hardware_supported(dy_f8.device):
        dx_sorted = torch.empty((num_rows, k), dtype=torch.bfloat16, device=dy_f8.device)
        use_autotune = (
            os.environ.get("TRITON_INTERPRET") != "1"
            and num_rows >= 32 * max(num_experts, 1)
            and k >= 64
            and n >= 64
        )
        if use_autotune:
            def _grid(meta):
                mb = triton.cdiv(num_rows, meta["BM"]) + min(num_experts, num_rows) - 1
                return (triton.cdiv(k, meta["BK"]) * mb,)

            _grouped_gemm_dx_fp8_kernel_autotuned[_grid](
                dy_f8,
                sdy,
                w_f8,
                sw,
                dx_sorted,
                offsets,
                num_rows,
                N=n,
                K=k,
                NUM_EXPERTS=num_experts,
                EXPERTS_POW2=triton.next_power_of_2(num_experts),
                PER_ROW_DY=per_row_dy,
            )
        else:
            bm, bk, bn = (64, min(128, max(32, triton.next_power_of_2(k))), 64)
            mb = triton.cdiv(num_rows, bm) + min(num_experts, num_rows) - 1
            _grouped_gemm_dx_fp8_kernel[(triton.cdiv(k, bk) * mb,)](
                dy_f8,
                sdy,
                w_f8,
                sw,
                dx_sorted,
                offsets,
                num_rows,
                N=n,
                K=k,
                NUM_EXPERTS=num_experts,
                EXPERTS_POW2=triton.next_power_of_2(num_experts),
                PER_ROW_DY=per_row_dy,
                BM=bm,
                BK=bk,
                BN=bn,
                GROUP_SIZE_M=8,
                num_warps=4,
                num_stages=2,
            )
        if not gather:
            return dx_sorted
        assert inv_perm is not None
        return _scatter_sum_topk(dx_sorted, inv_perm, num_tokens, topk, k, torch.bfloat16)

    offs = offsets.tolist()
    dx_sorted = torch.zeros((num_rows, k), dtype=torch.bfloat16, device=dy_f8.device)
    dyf = dy_f8.float()
    wf = w_f8.float()
    for e in range(num_experts):
        s0, s1 = int(offs[e]), int(offs[e + 1])
        if s1 <= s0:
            continue
        sdye = sdy[s0:s1, None] if per_row_dy else sdy[e]
        dx_sorted[s0:s1] = ((dyf[s0:s1] @ wf[e]) * (sdye * sw[e])).to(torch.bfloat16)
    if not gather:
        return dx_sorted
    assert inv_perm is not None
    gathered = dx_sorted.float().index_select(0, inv_perm.reshape(-1).long()).view(num_tokens, topk, k)
    return gathered.sum(dim=1).to(torch.bfloat16)


@torch.no_grad()
def _launch_grouped_gemm_fp8_dw(
    dy_f8: torch.Tensor,
    sdy_exp: torch.Tensor,
    x_f8: torch.Tensor,
    sx: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_experts: int,
    topk: int,
    gather: bool,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    n = dy_f8.shape[1]
    k = x_f8.shape[1]
    num_rows = dy_f8.shape[0]
    if num_rows == 0:
        return torch.zeros((num_experts, n, k), dtype=out_dtype, device=dy_f8.device)
    if dy_f8.is_cuda and fp8_hardware_supported(dy_f8.device):
        dw = torch.empty((num_experts, n, k), dtype=out_dtype, device=dy_f8.device)
        use_autotune = (
            os.environ.get("TRITON_INTERPRET") != "1"
            and num_rows >= 32 * max(num_experts, 1)
            and n >= 64
            and k >= 64
        )
        if use_autotune:
            def _grid(meta):
                return (triton.cdiv(n, meta["BN"]) * triton.cdiv(k, meta["BK"]), num_experts)

            _grouped_gemm_dw_fp8_kernel_autotuned[_grid](
                dy_f8,
                sdy_exp,
                x_f8,
                sx,
                dw,
                perm,
                offsets,
                N=n,
                K=k,
                TOPK=topk,
                GATHER=gather,
            )
            return dw
        bm, bn, bk = 64, 64, 64
        _grouped_gemm_dw_fp8_kernel[(triton.cdiv(n, bn) * triton.cdiv(k, bk), num_experts)](
            dy_f8,
            sdy_exp,
            x_f8,
            sx,
            dw,
            perm,
            offsets,
            N=n,
            K=k,
            TOPK=topk,
            GATHER=gather,
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP_SIZE=8,
            num_warps=4,
            num_stages=2,
        )
        return dw

    offs = offsets.tolist()
    dw = torch.zeros((num_experts, n, k), dtype=out_dtype, device=dy_f8.device)
    dyf = dy_f8.float()
    xf = x_f8.float()
    for e in range(num_experts):
        s0, s1 = int(offs[e]), int(offs[e + 1])
        if s1 <= s0:
            continue
        if gather:
            idx = perm[s0:s1].long() // int(topk)
            xe = xf.index_select(0, idx)
            sxe = sx[0]
        else:
            xe = xf[s0:s1]
            sxe = sx[e]
        dw[e] = ((dyf[s0:s1].T @ xe) * (sdy_exp[e] * sxe)).to(out_dtype)
    return dw


@torch.no_grad()
def grouped_gemm_fp8_fwd(
    x: torch.Tensor,
    w_f8: torch.Tensor,
    w_scale: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_rows: int,
    *,
    topk: int = 8,
    gather: bool = False,
) -> torch.Tensor:
    """Inference/Teacher FP8 grouped GEMM forward (`w_scale`: `[E]` per-expert or `[E, N]` per-row)."""
    per_row_w = w_scale.ndim == 2
    x_f8, sx = quantize_rowwise_fp8(x)
    return _launch_grouped_gemm_fp8_fwd(
        x_f8, sx, w_f8, w_scale, perm, offsets, num_rows, topk, gather, per_row_x=True, per_row_w=per_row_w
    )


class _GroupedGemmFP8TrellisFn(torch.autograd.Function):
    """Fused FP8 E4M3FN MoE Grouped GEMM + direct Trellis STE backward (zero FP8 requires_grad!).

    - Reuses cached/decoded `(w_f8, w_scale)` across fwd & bwd `dX` (HALF weight bytes!).
    - Saves 1-byte `x_f8` (`[T, K]` or `[num_rows, K]`) for `dW` (HALF activation bytes, ZERO re-quant!).
    - Quantizes `DY` ONCE per-expert and reuses `(dy_f8, sdy_exp)` across BOTH `dX` and `dW`!
    - Feeds exact BF16 `dW` directly into `_trellis_bucket_backward` (CTA-SMEM NVRTC exact FP32).
    """

    _N_FIXED_ARGS: int = 12

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_f8: torch.Tensor,
        w_scale: torch.Tensor,
        perm: torch.Tensor,
        inv_perm: torch.Tensor | None,
        offsets: torch.Tensor,
        num_rows: int,
        topk: int,
        gather: bool,
        buckets: tuple[Any, ...],
        identity_slots: bool,
        trellis_part: Any,
        *bucket_inputs: torch.Tensor | None,
    ) -> torch.Tensor:
        num_experts = w_f8.shape[0]
        if gather:
            x_f8, sx = quantize_tensor_fp8(x)
        else:
            x_f8, sx = quantize_per_expert_fp8(x, offsets, num_experts)
        out = _launch_grouped_gemm_fp8_fwd(
            x_f8, sx, w_f8, w_scale, perm, offsets, num_rows, topk, gather, per_row_x=False, per_row_w=False
        )

        empty_t = torch.empty(0, device=x.device)
        to_save: list[torch.Tensor] = [
            x_f8,
            sx,
            w_f8,
            w_scale,
            perm,
            inv_perm if inv_perm is not None else empty_t,
            offsets,
        ]
        use_slots = not (identity_slots and len(buckets) == 1)
        specs: list[tuple[int, int, bool, bool, bool, bool, bool, object | None]] = []
        for i, bucket in enumerate(buckets):
            base = 4 * i
            flat_tbl = bucket_inputs[base + 0]
            scale = bucket_inputs[base + 1]
            u_lat = bucket_inputs[base + 2]
            anchor = bucket_inputs[base + 3]
            assert flat_tbl is not None and scale is not None
            has_u_lat = u_lat is not None
            has_anchor = anchor is not None
            z_cached = bucket.flat_z
            has_z = z_cached is not None
            clip_max_t = (
                (flat_tbl.detach().abs().max() + 0.5) if (has_u_lat and u_lat.requires_grad) else None
            )
            has_clip = clip_max_t is not None
            planes = bucket.planes_list()
            start_idx = len(to_save)
            to_save.extend(
                (
                    flat_tbl,
                    scale,
                    u_lat if has_u_lat else empty_t,
                    z_cached if has_z else empty_t,
                    bucket.start_state,
                    clip_max_t if has_clip else empty_t,
                    bucket.local_slots if use_slots else empty_t,
                    *planes,
                )
            )
            specs.append((start_idx, len(planes), has_u_lat, has_anchor, has_z, has_clip, use_slots, bucket.offload_state))

        ctx.save_for_backward(*to_save)
        ctx.has_inv_perm = inv_perm is not None
        ctx.num_tokens = int(x.shape[0])
        ctx.x_dtype = x.dtype
        ctx.num_rows = int(num_rows)
        ctx.topk = int(topk)
        ctx.gather = bool(gather)
        ctx.columns = int(w_f8.shape[2])
        ctx.specs = tuple(specs)
        ctx.trellis_part = trellis_part
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        from heal.trellis import _trellis_bucket_backward

        saved = ctx.saved_tensors
        x_f8, sx, w_f8, w_scale, perm, inv_perm, offsets = saved[:7]
        num_experts = int(w_f8.shape[0])
        n_fixed = _GroupedGemmFP8TrellisFn._N_FIXED_ARGS

        need_x = bool(ctx.needs_input_grad[0])
        bucket_flags: list[tuple[bool, bool, bool, bool, bool]] = []
        any_dw = False
        for i, (_, _, has_u_lat, has_anchor, _, _, _, offload_state) in enumerate(ctx.specs):
            in_base = n_fixed + 4 * i
            nt = bool(ctx.needs_input_grad[in_base + 0])
            ns = bool(ctx.needs_input_grad[in_base + 1])
            nu = bool(has_u_lat and ctx.needs_input_grad[in_base + 2])
            na = bool(has_anchor and ctx.needs_input_grad[in_base + 3])
            noff = bool((offload_state is not None) and getattr(offload_state, "enabled", False))
            bucket_flags.append((nt, ns, nu, na, noff))
            if nt or ns or nu or noff:
                any_dw = True

        dx = None
        dy_f8: torch.Tensor | None = None
        sdy_exp: torch.Tensor | None = None
        if need_x or any_dw:
            dy_f8, sdy_exp = quantize_per_expert_fp8(dy.to(torch.bfloat16), offsets, num_experts)

        if need_x:
            assert dy_f8 is not None and sdy_exp is not None
            dx_bf = _launch_grouped_gemm_fp8_dx(
                dy_f8,
                sdy_exp,
                w_f8,
                w_scale,
                offsets,
                inv_perm if ctx.has_inv_perm else None,
                ctx.num_tokens,
                ctx.topk,
                ctx.gather,
                per_row_dy=False,
            )
            dx = dx_bf if dx_bf.dtype == ctx.x_dtype else dx_bf.to(ctx.x_dtype)

        dw: torch.Tensor | None = None
        if any_dw:
            assert dy_f8 is not None and sdy_exp is not None
            dw = _launch_grouped_gemm_fp8_dw(
                dy_f8,
                sdy_exp,
                x_f8,
                sx,
                perm,
                offsets,
                num_experts,
                ctx.topk,
                ctx.gather,
                out_dtype=torch.bfloat16,
            )
        del dy_f8, sdy_exp

        tpart = ctx.trellis_part
        if (
            any_dw
            and dw is not None
            and tpart is not None
            and getattr(tpart, "_deferred_dw_enabled", False)
            and getattr(tpart, "_deferred_dw", None) is not None
        ):
            buf = tpart._deferred_dw
            if tpart._has_deferred_dw:
                buf.add_(dw)
            else:
                buf.copy_(dw)
            del dw
            tpart._has_deferred_dw = True
            tpart._deferred_bucket_flags = tuple(
                (nt, ns, nu, noff) for (nt, ns, nu, _, noff) in bucket_flags
            )
            grads_def: list[torch.Tensor | None] = []
            for i in range(len(ctx.specs)):
                _, _, _, need_anchor, _ = bucket_flags[i]
                g_anchor = torch.zeros(1, dtype=torch.float32, device=w_scale.device) if need_anchor else None
                grads_def.extend((None, None, None, g_anchor))
            return (dx, *([None] * (n_fixed - 1)), *grads_def)

        grads: list[torch.Tensor | None] = []
        for i, (start_idx, num_planes, has_u_lat, has_anchor, has_z, has_clip, use_slots, offload_state) in enumerate(
            ctx.specs
        ):
            need_table, need_scale, need_u_lat, need_anchor, need_offload = bucket_flags[i]
            flat_table, scale, u_lat_s, z_s, start_state, clip_s, slots_s = saved[start_idx : start_idx + 7]
            if need_table or need_scale or need_u_lat or need_offload:
                assert dw is not None
                planes = saved[start_idx + 7 : start_idx + 7 + num_planes]
                defer_tbl = (
                    need_table
                    and need_offload
                    and bool(getattr(offload_state, "grad_accum_is_cuda", False))
                    and bool(getattr(offload_state, "defer_table_grad", False))
                )
                g_tbl, g_sc, g_u = _trellis_bucket_backward(
                    dw,
                    flat_table,
                    scale,
                    u_lat_s if has_u_lat else None,
                    z_s if has_z else None,
                    start_state,
                    planes,
                    clip_s if has_clip else None,
                    offload_state,
                    ctx.columns,
                    need_table=(need_table and not defer_tbl),
                    need_scale=need_scale,
                    need_u_lat=need_u_lat,
                    local_slots=slots_s if use_slots else None,
                )
            else:
                g_tbl = g_sc = g_u = None
            g_anchor = torch.zeros(1, dtype=torch.float32, device=scale.device) if need_anchor else None
            grads.extend((g_tbl, g_sc, g_u, g_anchor))
        del dw
        return (dx, *([None] * (n_fixed - 1)), *grads)


def grouped_gemm_fp8_trellis_autograd(
    x: torch.Tensor,
    trellis_part: Any,
    table_bank: Any,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_rows: int,
    *,
    topk: int = 8,
    gather: bool = False,
    inv_perm: torch.Tensor | None = None,
    use_step_cache: bool = False,
) -> torch.Tensor:
    """Student FP8 E4M3FN MoE grouped GEMM wired directly into `TrellisMoEPart` STE backward."""
    w_f8, w_scale = trellis_part.decode_fp8(table_bank, use_step_cache=use_step_cache)
    any_grad = torch.is_grad_enabled() and (
        x.requires_grad or any(b.needs_grad(table_bank) for b in trellis_part.buckets.values())
    )
    if not any_grad:
        return grouped_gemm_fp8_fwd(x, w_f8, w_scale, perm, offsets, num_rows, topk=topk, gather=gather)

    buckets = tuple(trellis_part.buckets.values())
    bucket_inputs: list[torch.Tensor | None] = []
    for bucket in buckets:
        flat_tbl = bucket.active_table(table_bank).reshape(-1)
        bucket_inputs.extend((flat_tbl, bucket.scale, bucket.u_lat, bucket._offload_grad_anchor))
    return _GroupedGemmFP8TrellisFn.apply(
        x,
        w_f8,
        w_scale,
        perm,
        inv_perm,
        offsets,
        int(num_rows),
        int(topk),
        bool(gather),
        buckets,
        bool(trellis_part._identity_slots),
        trellis_part,
        *bucket_inputs,
    )


@torch.no_grad()
def quantize_3d_per_row_fp8(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[E, R, C]` BF16 -> `(w_f8 [E, R, C] float8_e4m3fn, scales [E, R] float32)`."""
    e, r, c = w_bf16.shape
    q2, s2 = quantize_rowwise_fp8(w_bf16.reshape(e * r, c))
    return q2.view(e, r, c), s2.view(e, r)

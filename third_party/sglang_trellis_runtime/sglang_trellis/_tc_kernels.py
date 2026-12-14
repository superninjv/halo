# SPDX-License-Identifier: Apache-2.0
"""Box-12 graph-resident TC kernels. All grid bounds depend only on shapes."""

import os
from typing import NamedTuple

import torch
import triton
import triton.language as tl

# Minimum MMA M dimension. At S=16..128 the mean expert sees only 1..8 rows.
BM = 16
BN = 128
BK = 64

# Offline Triton 3.9.0 cuda:120 cubin audit (26 builds, zero spills/LDL/STL):
# max_num_imprecise_acc in {0, 32, 64} compiles to identical SASS; BK=128 matches
# 128-byte full-line FP8 weight rows and forms the SM120 screening shortlist.
DEFAULT_GROUPED_CFG = (BN, BK, 4, 3)  # (BLOCK_N, BLOCK_K, num_warps, num_stages)
FP8_SM120_SHORTLIST = (
    (128, 64, 4, 3),   # baseline: 18 KiB smem, 66/56 regs
    (128, 128, 4, 2),  # 18 KiB smem, 72/68 regs
    (64, 128, 4, 3),   # 20 KiB smem, 50/48 regs
    (128, 128, 4, 3),  # 36 KiB smem, 74/70 regs
)


def _parse_grouped_cfg(env_name: str) -> tuple[int, int, int, int] | None:
    raw = os.environ.get(env_name)
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"{env_name} must be 'BN,BK,WARPS,STAGES', got {raw!r}")
    bn, bk, warps, stages = (int(p) for p in parts)
    if bn < 16 or bk < 16 or (bn & (bn - 1)) or (bk & (bk - 1)) or warps not in (1, 2, 4, 8) or stages < 1:
        raise ValueError(f"Invalid {env_name}={raw!r}")
    return bn, bk, warps, stages


class RoutePlan(NamedTuple):
    counts: torch.Tensor
    offsets: torch.Tensor
    tile_offsets: torch.Tensor
    perm: torch.Tensor
    inv_perm: torch.Tensor
    tiles: torch.Tensor


@triton.jit
def _histogram(Ids, Counts, Offsets, TileOffsets, M: tl.constexpr, E: tl.constexpr,
               BLOCK: tl.constexpr, TILE: tl.constexpr):
    slots = tl.arange(0, BLOCK)
    ids = tl.load(Ids + slots, slots < M, other=0)
    counts = tl.histogram(ids, E, mask=slots < M)
    experts = tl.arange(0, E)
    tl.store(Counts + experts, counts)
    tl.store(Offsets, 0)
    tl.store(Offsets + 1 + experts, tl.cumsum(counts, 0))
    tl.store(TileOffsets, 0)
    tl.store(TileOffsets + 1 + experts, tl.cumsum(tl.cdiv(counts, TILE), 0))


@triton.jit
def _scatter(Ids, Counts, Offsets, TileOffsets, Perm, InvPerm, Tiles,
             M: tl.constexpr, BLOCK: tl.constexpr, TILE: tl.constexpr):
    # Like TrellisDedupPlan: an expert owns its entire span. A stable prefix
    # scan avoids atomics and handles arbitrarily skewed (even duplicate) ids.
    e = tl.program_id(0)
    n = tl.load(Counts + e)
    if n == 0:
        return
    base = tl.load(Offsets + e)
    slots = tl.arange(0, BLOCK)
    match = tl.load(Ids + slots, slots < M, other=-1) == e
    rows = base + tl.cumsum(match.to(tl.int32), 0) - 1
    tl.store(Perm + rows, slots, match)
    tl.store(InvPerm + slots, rows, match)
    # One int32 descriptor: expert (bits 16+), first sorted row (low 16).
    first = tl.load(TileOffsets + e)
    tl.store(Tiles + first + slots, (e << 16) | (base + slots * TILE), slots * TILE < n)


def plan_routes(ids: torch.Tensor, workspace: torch.Tensor, experts: int = 128) -> RoutePlan:
    """Plan up to 1024 top-k slots in NativeWorkspace.dedup_plan (no allocations)."""
    m = ids.numel()
    if not 0 < m <= 1024 or not 1 <= experts <= 128 or experts & (experts - 1):
        raise ValueError("Box-12 requires 1..1024 routes, power-of-two expert count <=128")
    # Each active expert consumes one row for its first tile and TILE for each extra.
    active = min(m, experts)
    capacity = active + (m - active) // BM
    sizes = (experts, experts + 1, experts + 1, m, m, capacity)
    if (ids.dtype != torch.int32 or not ids.is_contiguous() or workspace.dtype != torch.int32
            or not workspace.is_contiguous() or workspace.numel() < sum(sizes)):
        raise ValueError("Expected contiguous int32 routes and dedup_plan workspace")
    p = RoutePlan(*workspace.view(-1)[:sum(sizes)].split(sizes))
    block = max(128, triton.next_power_of_2(m))
    _histogram[(1,)](ids, p.counts, p.offsets, p.tile_offsets, m, experts, block, BM, num_warps=4)
    _scatter[(experts,)](ids, *p, m, block, BM, num_warps=4 if block >= 512 else 1)
    return p


@triton.jit
def _quant_rows(X, Quant, Scales, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + cols, cols < K, other=0.).to(tl.float32)
    # 448 is the largest finite positive E4M3FN. Zero rows stay exactly zero.
    amax = tl.max(tl.abs(x), 0)
    scale = tl.where(amax > 0., tl.maximum(amax / 448., 1.e-30), 1.)
    tl.store(Scales + row, scale)
    q = tl.minimum(tl.maximum(x / scale, -448.), 448.)
    tl.store(Quant + row * K + cols, q.to(tl.float8e4nv), cols < K)


@triton.jit
def _tanh_exact(x):
    """Overflow-safe tanh(x) in fp32 without NVIDIA-only libdevice calls."""
    ax = tl.abs(x)
    e = tl.exp(-2.0 * ax)
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0.0, t, -t)


@triton.jit
def _grouped(X, W, XScales, WScales, Y, Perm, Offsets, TileOffsets, Tiles,
             N: tl.constexpr, K: tl.constexpr, E: tl.constexpr, TOPK: tl.constexpr,
             FP8: tl.constexpr, GATE_UP: tl.constexpr, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    tile = tl.program_id(1)
    if tile >= tl.load(TileOffsets + E):
        return
    descriptor = tl.load(Tiles + tile)
    expert = descriptor >> 16
    rows = (descriptor & 65535) + tl.arange(0, BLOCK_M)
    live = rows < tl.load(Offsets + expert + 1)
    if GATE_UP:
        src = tl.load(Perm + rows, live, other=0) // TOPK
    else:
        src = rows
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    xp = X + src[:, None] * K + k[None, :]
    wp = W + (expert * N + cols[None, :]) * K + k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(xp, live[:, None], other=0.)
        w = tl.load(wp)
        acc = tl.dot(x, w, acc, max_num_imprecise_acc=0)
        xp += BLOCK_K
        wp += BLOCK_K
    if FP8:
        scales = tl.load(XScales + src, live, other=0.) * tl.load(WScales + expert)
        acc *= scales[:, None]
    if GATE_UP:
        gate, up = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N // 2, 2)))
        clipped = GATE_CAP * _tanh_exact(gate / GATE_CAP)
        value = (clipped / (1. + tl.exp(-gate))) * (UP_CAP * _tanh_exact(up / UP_CAP))
        out_cols = tl.program_id(0) * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        tl.store(Y + rows[:, None] * (N // 2) + out_cols[None, :], value, live[:, None])
    else:
        # Keep down outputs FP32 through the weighted top-8 combine.
        tl.store(Y + rows[:, None] * N + cols[None, :], acc, live[:, None])


def grouped(x, weight, scales, plan, out, scratch, *, topk, gate_up, gate_cap, up_cap, config=None):
    """Native Box-12 sizes are exact multiples of BN and BK on both projections."""
    e, n, k = weight.shape
    fp8 = scales is not None
    if config is not None:
        bn, bk, warps, stages = config
    elif fp8:
        env = "SGLANG_TRELLIS_FP8_GU_CFG" if gate_up else "SGLANG_TRELLIS_FP8_DN_CFG"
        bn, bk, warps, stages = _parse_grouped_cfg(env) or DEFAULT_GROUPED_CFG
    else:
        bn, bk, warps, stages = DEFAULT_GROUPED_CFG
    if n % bn != 0 or k % bk != 0 or not x.is_contiguous() or x.shape[1] != k:
        raise ValueError(
            f"grouped expects contiguous x[*, {k}] and (N={n}, K={k}) divisible by (BN={bn}, BK={bk})"
        )
    if fp8:
        if weight.dtype != torch.float8_e4m3fn:
            raise ValueError(f"FP8 grouped requires float8_e4m3fn weight, got {weight.dtype}")
        # part_gu is otherwise idle. Both GEMMs reuse its prefix in stream order.
        buf = scratch.view(-1)
        x_scales = buf[:x.shape[0]]
        quant = buf[x.shape[0]:].view(torch.float8_e4m3fn)[:x.numel()].view(x.shape)
        _quant_rows[(x.shape[0],)](x, quant, x_scales, k, triton.next_power_of_2(k))
        x = quant
    else:
        if weight.dtype != torch.bfloat16:
            raise ValueError(f"BF16 grouped requires bfloat16 weight, got {weight.dtype}")
        x_scales = scales = None
    _grouped[(n // bn, plan.tiles.numel())](
        x, weight, x_scales, scales, out, plan.perm, plan.offsets, plan.tile_offsets, plan.tiles,
        n, k, e, topk, fp8, gate_up, gate_cap, up_cap, BM, bn, bk, num_warps=warps, num_stages=stages,
    )


@triton.jit
def _combine_experts_kernel(
    DownOut,
    InvPerm,
    Weights,
    Out,
    stride_down_row,
    stride_out_row,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Gather each token's TOPK sorted expert outputs, weight-sum in fp32, round once to bf16."""
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    slot_base = tok * TOPK
    for slot in tl.static_range(TOPK):
        sorted_row = tl.load(InvPerm + slot_base + slot).to(tl.int64)
        w = tl.load(Weights + slot_base + slot).to(tl.float32)
        v = tl.load(DownOut + sorted_row * stride_down_row + cols, mask=mask, other=0.0).to(tl.float32)
        acc += v * w
    tl.store(Out + tok * stride_out_row + cols, acc.to(tl.bfloat16), mask=mask)


def combine_experts(
    down_out: torch.Tensor,
    inv_perm: torch.Tensor,
    routing_weights: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministic zero-atomic expert combine `[T*topk, H] FP32 -> [T, H] BF16`."""
    tokens, topk = routing_weights.shape
    hidden = down_out.shape[1]
    if out is None:
        out = down_out.new_empty((tokens, hidden), dtype=torch.bfloat16)
    if tokens == 0:
        return out
    block_h = 256
    _combine_experts_kernel[(tokens, triton.cdiv(hidden, block_h))](
        down_out,
        inv_perm,
        routing_weights,
        out,
        down_out.stride(0),
        out.stride(0),
        H=hidden,
        TOPK=topk,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


@triton.jit
def _project(X, W, Out, Rel, Gate, STRIDE: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
             K: tl.constexpr, Q: tl.constexpr, R: tl.constexpr, CAP: tl.constexpr,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Launch M inner (program_id(0)) and N outer (program_id(1)) so when M > BLOCK_M
    # (e.g. S=128 unembed), sibling M-tiles for the same N-tile execute together and reuse W in L2.
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    first = tl.program_id(1) * BLOCK_N
    cols = first + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    xp = X + rows[:, None] * K + k[None, :]
    wp = W + cols[None, :] * K + k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(xp, rows[:, None] < M, other=0.)
        w = tl.load(wp, cols[None, :] < N, other=0.)
        acc = tl.dot(x, w, acc)
        xp += BLOCK_K
        wp += BLOCK_K
    if Q:
        # Q and R are tile-aligned. Write native contiguous buffers directly,
        # not strided views or three extra device copies after a fused matmul.
        if first < Q:
            tl.store(Out + rows[:, None] * Q + cols[None, :], acc, rows[:, None] < M)
        elif first < Q + R:
            tl.store(Rel + rows[:, None] * R + (cols[None, :] - Q), acc, rows[:, None] < M)
        else:
            tl.store(Gate + rows[:, None] * Q + (cols[None, :] - Q - R), acc, rows[:, None] < M)
    else:
        if CAP > 0.:
            acc = CAP * _tanh_exact(acc / CAP)
        tl.store(Out + rows[:, None] * STRIDE + cols[None, :], acc,
                 (rows[:, None] < M) & (cols[None, :] < N))


def project(x, weight, out, *, rel=None, gate=None, cap=0.):
    m, k = x.shape
    n = weight.shape[0]
    q, r = (out.shape[1], rel.shape[1]) if rel is not None else (0, 0)
    assert k % BK == 0 and (not q or (q % BN == r % BN == 0 and n == 2 * q + r))
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    _project[(triton.cdiv(m, bm), triton.cdiv(n, BN))](
        x, weight, out, rel, gate, out.stride(0), m, n, k, q, r, cap,
        bm, BN, BK, num_warps=4, num_stages=2,
    )

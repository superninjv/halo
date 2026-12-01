"""Fused Triton forward and backward kernels for Inkling 2's unweighted-RMSNorm block-attention residual.
Streams finished and partial block states in their native dtypes without materializing fp32 stacked
or normalized planes, saving only compact per-source inverse-RMS and softmax probabilities for backward."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

# ``HALO_FUSED_BLOCK_RESIDUAL=0`` runs the block-attention residual eagerly on CUDA too.
_FUSED_BLOCK_RESIDUAL_ENABLED = env_flag("HALO_FUSED_BLOCK_RESIDUAL", True)

# Finished-block count up to which scores and softmax fuse into one launch; covers Inkling-2-Small's max of 8.
_INLINE_MAX_S_FIN = 8
# Maximum number of queries unrolled in registers by the Triton kernels (Small uses 1 and 3, Mini uses 4).
_MAX_QUERIES = 4
# Hidden-dimension tile bounds for reduction and elementwise kernels.
_MIN_BLOCK_D = 64
_SCORES_MAX_BLOCK_D = 128
_ACCUM_MAX_BLOCK_D = 512
# Bounded token-chunk count for deterministic fp32 dquery partial sums (zero per-token atomics).
_DQUERY_TARGET_CHUNKS = 128
# Finer chunk count when query is frozen and no partial-sum buffer is allocated.
_DX_ONLY_TARGET_CHUNKS = 512


def fused_block_residual_enabled() -> bool:
    return _FUSED_BLOCK_RESIDUAL_ENABLED


def _block_d(hidden_size: int, max_block: int) -> int:
    return min(max_block, max(_MIN_BLOCK_D, triton.next_power_of_2(hidden_size)))


def _autocast_device_type(device: torch.device) -> str:
    return "cuda" if device.type == "cuda" else "cpu"


def _validate_inputs(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
) -> tuple[tuple[int, ...], int, int, int]:
    if partial_block_states.ndim < 1:
        raise ValueError(
            f"partial_block_states must have at least 1 dimension, got shape {tuple(partial_block_states.shape)}"
        )
    if block_states.ndim != partial_block_states.ndim + 1:
        raise ValueError(
            f"block_states must have one more dimension than partial_block_states, got "
            f"{tuple(block_states.shape)} and {tuple(partial_block_states.shape)}"
        )
    lead = tuple(partial_block_states.shape[:-1])
    hidden_size = partial_block_states.shape[-1]
    if tuple(block_states.shape[:-2]) != lead or block_states.shape[-1] != hidden_size:
        raise ValueError(
            f"block_states shape {tuple(block_states.shape)} does not match partial_block_states "
            f"shape {tuple(partial_block_states.shape)}"
        )
    if hidden_size < 1:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    if query.ndim not in (1, 2) or query.shape[-1] != hidden_size:
        raise ValueError(
            f"query must have shape ({hidden_size},) or (num_queries, {hidden_size}), got {tuple(query.shape)}"
        )
    num_queries = 1 if query.ndim == 1 else query.shape[0]
    if num_queries < 1:
        raise ValueError(f"query must have at least one query vector, got shape {tuple(query.shape)}")
    device = partial_block_states.device
    if block_states.device != device or query.device != device:
        raise ValueError(
            f"inputs must share one device, got block_states={block_states.device}, "
            f"partial_block_states={device}, query={query.device}"
        )
    return lead, block_states.shape[-2], hidden_size, num_queries


def _flatten_last_contiguous(tensor: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """View ``tensor`` at ``target_shape`` with unit last stride, copying only when strides prevent it."""
    flat = tensor.reshape(target_shape)
    if flat.numel() > 0 and flat.stride(-1) != 1:
        flat = flat.contiguous()
    return flat


class _SingleSourceBlockResidual(torch.autograd.Function):
    """One-source (``S_fin == 0``) policy shared by eager and fused: softmax over one source is identically 1, so
    ``query`` is never read in forward or backward (leaving ``dpartial`` finite and ``dquery`` exact zero even when
    ``query`` contains NaN)."""

    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
        eps: float,
        num_queries: int,
        compute_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, ...]:
        ctx.set_materialize_grads(False)
        x = partial_block_states.to(compute_dtype)
        hidden_size = x.shape[-1]
        scale = hidden_size**-0.5
        inv_rms = torch.rsqrt((x * scale).square().sum(dim=-1, keepdim=True) + eps)
        normed = x * inv_rms
        ctx.save_for_backward(normed, inv_rms)
        ctx.block_shape = tuple(block_states.shape)
        ctx.block_dtype = block_states.dtype
        ctx.partial_dtype = partial_block_states.dtype
        ctx.query_shape = tuple(query.shape)
        ctx.query_dtype = query.dtype
        ctx.device = partial_block_states.device
        return tuple(normed.clone() for _ in range(num_queries))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        normed, inv_rms = ctx.saved_tensors
        needs_dblock, needs_dpartial, needs_dquery = ctx.needs_input_grad[:3]
        active = [g for g in grad_outputs if g is not None]
        if not active or not (needs_dblock or needs_dpartial or needs_dquery):
            return None, None, None, None, None, None
        dblock = torch.empty(ctx.block_shape, dtype=ctx.block_dtype, device=ctx.device) if needs_dblock else None
        dpartial = None
        if needs_dpartial:
            dn = active[0].to(normed.dtype)
            for g in active[1:]:
                dn = dn + g.to(normed.dtype)
            mean_n_dn = (normed * dn).mean(dim=-1, keepdim=True)
            dpartial = (inv_rms * (dn - normed * mean_n_dn)).to(ctx.partial_dtype)
        dquery = torch.zeros(ctx.query_shape, dtype=ctx.query_dtype, device=ctx.device) if needs_dquery else None
        return dblock, dpartial, dquery, None, None, None


def block_attention_residual_eager(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
    *,
    compute_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, ...]:
    """PyTorch reference for the unweighted-RMSNorm block-attention residual with autocast disabled; computes in fp64
    when all inputs are fp64 (unless ``compute_dtype`` pins fp32), otherwise fp32."""
    _, s_fin, hidden_size, num_queries = _validate_inputs(block_states, partial_block_states, query)
    if compute_dtype is None:
        compute_dtype = (
            torch.float64
            if block_states.dtype == partial_block_states.dtype == query.dtype == torch.float64
            else torch.float32
        )
    with torch.amp.autocast(device_type=_autocast_device_type(partial_block_states.device), enabled=False):
        if s_fin == 0:
            return _SingleSourceBlockResidual.apply(
                block_states, partial_block_states, query, float(eps), num_queries, compute_dtype
            )
        stacked = torch.cat(
            [block_states.to(compute_dtype), partial_block_states.to(compute_dtype).unsqueeze(-2)],
            dim=-2,
        )
        scale = hidden_size**-0.5
        inv_rms = torch.rsqrt((stacked * scale).square().sum(dim=-1, keepdim=True) + eps)
        normed = stacked * inv_rms
        queries = query.to(compute_dtype).reshape(num_queries, hidden_size)
        # Compute each query branch independently so an unused NaN query never enters active outputs' autograd graphs.
        outputs: list[torch.Tensor] = []
        for idx in range(num_queries):
            logits = (normed @ queries[idx].unsqueeze(-1)).squeeze(-1) * scale
            weights = logits.softmax(dim=-1)
            outputs.append((weights.unsqueeze(-2) @ normed).squeeze(-2))
        return tuple(outputs)


@triton.jit(do_not_specialize=["n_tokens", "s_fin"])
def _block_res_scores_inline_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    probs_ptr,
    n_tokens,
    s_fin,
    hidden_size,
    stride_b_t,
    stride_b_s,
    stride_p_t,
    stride_q_a,
    eps,
    scale,
    A: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    s_total = s_fin + 1
    s_offs = tl.arange(0, BLOCK_S)
    s_mask = s_offs < s_fin
    s_offs_64 = s_offs.to(tl.int64)

    block_base = block_ptr + t * stride_b_t
    partial_base = partial_ptr + t * stride_p_t

    # Pass 1: compute inverse RMS first using scaled squares so large finite inputs (e.g. 1e18) do not overflow.
    mean_sq_p = tl.zeros((BLOCK_D,), dtype=tl.float32)
    mean_sq_b = tl.zeros((BLOCK_S,), dtype=tl.float32)
    for d0 in range(0, hidden_size, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        col_mask = cols < hidden_size
        xp_s = tl.load(partial_base + cols, mask=col_mask, other=0.0).to(tl.float32) * scale
        mean_sq_p += xp_s * xp_s
        if s_fin > 0:
            xb_mask = s_mask[:, None] & col_mask[None, :]
            xb_s = (
                tl.load(
                    block_base + s_offs_64[:, None] * stride_b_s + cols[None, :],
                    mask=xb_mask,
                    other=0.0,
                ).to(tl.float32)
                * scale
            )
            mean_sq_b += tl.sum(xb_s * xb_s, axis=1)

    inv_rms_p = tl.rsqrt(tl.sum(mean_sq_p, axis=0) + eps)
    tl.store(inv_rms_ptr + t * s_total + s_fin, inv_rms_p)

    if s_fin > 0:
        inv_rms_b = tl.rsqrt(mean_sq_b + eps)
        tl.store(inv_rms_ptr + t * s_total + s_offs, inv_rms_b, mask=s_mask)

        # Pass 2: normalize each tile before dotting with queries to avoid raw x * q overflow.
        dot_p0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        dot_b0 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        if A >= 2:
            dot_p1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
            dot_b1 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        if A >= 3:
            dot_p2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
            dot_b2 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        if A >= 4:
            dot_p3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
            dot_b3 = tl.zeros((BLOCK_S,), dtype=tl.float32)

        for d0 in range(0, hidden_size, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            col_mask = cols < hidden_size
            np_vec = tl.load(partial_base + cols, mask=col_mask, other=0.0).to(tl.float32) * inv_rms_p
            xb_mask = s_mask[:, None] & col_mask[None, :]
            nb = (
                tl.load(
                    block_base + s_offs_64[:, None] * stride_b_s + cols[None, :],
                    mask=xb_mask,
                    other=0.0,
                ).to(tl.float32)
                * inv_rms_b[:, None]
            )
            q0 = tl.load(query_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
            dot_p0 += np_vec * q0
            dot_b0 += tl.sum(nb * q0[None, :], axis=1)
            if A >= 2:
                q1 = tl.load(query_ptr + stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
                dot_p1 += np_vec * q1
                dot_b1 += tl.sum(nb * q1[None, :], axis=1)
            if A >= 3:
                q2 = tl.load(query_ptr + 2 * stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
                dot_p2 += np_vec * q2
                dot_b2 += tl.sum(nb * q2[None, :], axis=1)
            if A >= 4:
                q3 = tl.load(query_ptr + 3 * stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
                dot_p3 += np_vec * q3
                dot_b3 += tl.sum(nb * q3[None, :], axis=1)

        lp0 = tl.sum(dot_p0, axis=0) * scale
        lb0 = tl.where(s_mask, dot_b0 * scale, float("-inf"))
        m0 = tl.maximum(tl.max(lb0, axis=0), lp0)
        eb0 = tl.where(s_mask, tl.exp(lb0 - m0), 0.0)
        ep0 = tl.exp(lp0 - m0)
        inv_z0 = 1.0 / (tl.sum(eb0, axis=0) + ep0)
        p0_base = probs_ptr + (t * A + 0) * s_total
        tl.store(p0_base + s_offs, eb0 * inv_z0, mask=s_mask)
        tl.store(p0_base + s_fin, ep0 * inv_z0)

        if A >= 2:
            lp1 = tl.sum(dot_p1, axis=0) * scale
            lb1 = tl.where(s_mask, dot_b1 * scale, float("-inf"))
            m1 = tl.maximum(tl.max(lb1, axis=0), lp1)
            eb1 = tl.where(s_mask, tl.exp(lb1 - m1), 0.0)
            ep1 = tl.exp(lp1 - m1)
            inv_z1 = 1.0 / (tl.sum(eb1, axis=0) + ep1)
            p1_base = probs_ptr + (t * A + 1) * s_total
            tl.store(p1_base + s_offs, eb1 * inv_z1, mask=s_mask)
            tl.store(p1_base + s_fin, ep1 * inv_z1)

        if A >= 3:
            lp2 = tl.sum(dot_p2, axis=0) * scale
            lb2 = tl.where(s_mask, dot_b2 * scale, float("-inf"))
            m2 = tl.maximum(tl.max(lb2, axis=0), lp2)
            eb2 = tl.where(s_mask, tl.exp(lb2 - m2), 0.0)
            ep2 = tl.exp(lp2 - m2)
            inv_z2 = 1.0 / (tl.sum(eb2, axis=0) + ep2)
            p2_base = probs_ptr + (t * A + 2) * s_total
            tl.store(p2_base + s_offs, eb2 * inv_z2, mask=s_mask)
            tl.store(p2_base + s_fin, ep2 * inv_z2)

        if A >= 4:
            lp3 = tl.sum(dot_p3, axis=0) * scale
            lb3 = tl.where(s_mask, dot_b3 * scale, float("-inf"))
            m3 = tl.maximum(tl.max(lb3, axis=0), lp3)
            eb3 = tl.where(s_mask, tl.exp(lb3 - m3), 0.0)
            ep3 = tl.exp(lp3 - m3)
            inv_z3 = 1.0 / (tl.sum(eb3, axis=0) + ep3)
            p3_base = probs_ptr + (t * A + 3) * s_total
            tl.store(p3_base + s_offs, eb3 * inv_z3, mask=s_mask)
            tl.store(p3_base + s_fin, ep3 * inv_z3)
    else:
        tl.store(probs_ptr + (t * A + 0) * s_total + s_fin, 1.0)
        if A >= 2:
            tl.store(probs_ptr + (t * A + 1) * s_total + s_fin, 1.0)
        if A >= 3:
            tl.store(probs_ptr + (t * A + 2) * s_total + s_fin, 1.0)
        if A >= 4:
            tl.store(probs_ptr + (t * A + 3) * s_total + s_fin, 1.0)


@triton.jit(do_not_specialize=["n_tokens", "s_fin"])
def _block_res_scores_tiled_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    logits_ptr,
    n_tokens,
    s_fin,
    hidden_size,
    stride_b_t,
    stride_b_s,
    stride_p_t,
    stride_q_a,
    eps,
    scale,
    A: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    s_64 = s.to(tl.int64)
    is_partial = s == s_fin
    s_total = s_fin + 1

    # Pass 1: inverse RMS first.
    mean_sq = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for d0 in range(0, hidden_size, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        col_mask = cols < hidden_size
        if is_partial:
            x_s = tl.load(partial_ptr + t * stride_p_t + cols, mask=col_mask, other=0.0).to(tl.float32) * scale
        else:
            x_s = (
                tl.load(block_ptr + t * stride_b_t + s_64 * stride_b_s + cols, mask=col_mask, other=0.0).to(tl.float32)
                * scale
            )
        mean_sq += x_s * x_s

    inv_rms = tl.rsqrt(tl.sum(mean_sq, axis=0) + eps)
    tl.store(inv_rms_ptr + t * s_total + s_64, inv_rms)

    # Pass 2: dot normalized tiles with queries.
    dot0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if A >= 2:
        dot1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if A >= 3:
        dot2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if A >= 4:
        dot3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for d0 in range(0, hidden_size, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        col_mask = cols < hidden_size
        if is_partial:
            n = tl.load(partial_ptr + t * stride_p_t + cols, mask=col_mask, other=0.0).to(tl.float32) * inv_rms
        else:
            n = (
                tl.load(block_ptr + t * stride_b_t + s_64 * stride_b_s + cols, mask=col_mask, other=0.0).to(tl.float32)
                * inv_rms
            )
        q0 = tl.load(query_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        dot0 += n * q0
        if A >= 2:
            q1 = tl.load(query_ptr + stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
            dot1 += n * q1
        if A >= 3:
            q2 = tl.load(query_ptr + 2 * stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
            dot2 += n * q2
        if A >= 4:
            q3 = tl.load(query_ptr + 3 * stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
            dot3 += n * q3

    tl.store(logits_ptr + (t * A + 0) * s_total + s_64, tl.sum(dot0, axis=0) * scale)
    if A >= 2:
        tl.store(logits_ptr + (t * A + 1) * s_total + s_64, tl.sum(dot1, axis=0) * scale)
    if A >= 3:
        tl.store(logits_ptr + (t * A + 2) * s_total + s_64, tl.sum(dot2, axis=0) * scale)
    if A >= 4:
        tl.store(logits_ptr + (t * A + 3) * s_total + s_64, tl.sum(dot3, axis=0) * scale)


@triton.jit(do_not_specialize=["n_tokens", "s_fin"])
def _block_res_accum_kernel(
    block_ptr,
    partial_ptr,
    inv_rms_ptr,
    probs_ptr,
    out_ptr,
    n_tokens,
    s_fin,
    hidden_size,
    stride_b_t,
    stride_b_s,
    stride_p_t,
    A: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    col_mask = cols < hidden_size
    s_total = s_fin + 1

    acc0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if A >= 2:
        acc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if A >= 3:
        acc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if A >= 4:
        acc3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    block_p = block_ptr + t * stride_b_t + cols
    inv_p = inv_rms_ptr + t * s_total
    p0_p = probs_ptr + (t * A + 0) * s_total
    if A >= 2:
        p1_p = probs_ptr + (t * A + 1) * s_total
    if A >= 3:
        p2_p = probs_ptr + (t * A + 2) * s_total
    if A >= 4:
        p3_p = probs_ptr + (t * A + 3) * s_total

    for _ in range(0, s_fin):
        inv_r = tl.load(inv_p)
        v = tl.load(block_p, mask=col_mask, other=0.0).to(tl.float32) * inv_r
        acc0 += tl.load(p0_p) * v
        if A >= 2:
            acc1 += tl.load(p1_p) * v
        if A >= 3:
            acc2 += tl.load(p2_p) * v
        if A >= 4:
            acc3 += tl.load(p3_p) * v
        block_p += stride_b_s
        inv_p += 1
        p0_p += 1
        if A >= 2:
            p1_p += 1
        if A >= 3:
            p2_p += 1
        if A >= 4:
            p3_p += 1

    inv_r = tl.load(inv_p)
    vp = tl.load(partial_ptr + t * stride_p_t + cols, mask=col_mask, other=0.0).to(tl.float32) * inv_r
    out_stride_a = (t * 0 + n_tokens) * hidden_size
    out_base = out_ptr + t * hidden_size + cols

    acc0 += tl.load(p0_p) * vp
    tl.store(out_base, acc0, mask=col_mask)
    if A >= 2:
        acc1 += tl.load(p1_p) * vp
        tl.store(out_base + out_stride_a, acc1, mask=col_mask)
    if A >= 3:
        acc2 += tl.load(p2_p) * vp
        tl.store(out_base + 2 * out_stride_a, acc2, mask=col_mask)
    if A >= 4:
        acc3 += tl.load(p3_p) * vp
        tl.store(out_base + 3 * out_stride_a, acc3, mask=col_mask)


@triton.jit(do_not_specialize=["n_tokens", "s_fin", "g0_active", "g1_active", "g2_active", "g3_active"])
def _block_res_bwd_reduce_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    probs_ptr,
    out_ptr,
    g0_ptr,
    g1_ptr,
    g2_ptr,
    g3_ptr,
    beta_dl_ptr,
    coeff_ptr,
    n_tokens,
    s_fin,
    hidden_size,
    stride_b_t,
    stride_b_s,
    stride_p_t,
    stride_q_a,
    stride_g0_t,
    stride_g1_t,
    stride_g2_t,
    stride_g3_t,
    g0_active,
    g1_active,
    g2_active,
    g3_active,
    scale,
    A: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Per-source backward reductions in normalized coordinates ``n = r * x``: stores ``beta_dl`` and
    ``coeff = mean(n * dn)`` so the second pass computes ``dx = r * (dn - n * coeff)`` without ``inv_rms**3``
    underflow or ``x * q`` overflow. Inactive (``None``) cotangent slots and ``query`` at ``s_fin == 0`` are
    never loaded."""
    t = tl.program_id(0).to(tl.int64)
    chunk_s = tl.program_id(1)
    s_total = s_fin + 1
    s_offs = chunk_s * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = s_offs < s_fin
    s_offs_64 = s_offs.to(tl.int64)
    do_blocks = chunk_s * BLOCK_S < s_fin
    do_partial = chunk_s == 0

    inv_rms_b = tl.load(inv_rms_ptr + t * s_total + s_offs, mask=s_mask, other=0.0)
    inv_rms_p = tl.load(inv_rms_ptr + t * s_total + s_fin)

    dot_b0 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    ng_b0 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    nq_b0 = tl.zeros((BLOCK_S,), dtype=tl.float32)
    dot_p0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    ng_p0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    nq_p0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if A >= 2:
        dot_b1 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        ng_b1 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        nq_b1 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        dot_p1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        ng_p1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        nq_p1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if A >= 3:
        dot_b2 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        ng_b2 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        nq_b2 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        dot_p2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        ng_p2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        nq_p2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if A >= 4:
        dot_b3 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        ng_b3 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        nq_b3 = tl.zeros((BLOCK_S,), dtype=tl.float32)
        dot_p3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        ng_p3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        nq_p3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    block_base = block_ptr + t * stride_b_t
    partial_base = partial_ptr + t * stride_p_t
    out_stride_a = (t * 0 + n_tokens) * hidden_size
    out_base = out_ptr + t * hidden_size
    g0_base = g0_ptr + t * stride_g0_t
    if A >= 2:
        g1_base = g1_ptr + t * stride_g1_t
    if A >= 3:
        g2_base = g2_ptr + t * stride_g2_t
    if A >= 4:
        g3_base = g3_ptr + t * stride_g3_t

    for d0 in range(0, hidden_size, BLOCK_D):
        cols = d0 + tl.arange(0, BLOCK_D)
        col_mask = cols < hidden_size

        nb = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)
        if do_blocks:
            xb_mask = s_mask[:, None] & col_mask[None, :]
            xb = tl.load(
                block_base + s_offs_64[:, None] * stride_b_s + cols[None, :],
                mask=xb_mask,
                other=0.0,
            ).to(tl.float32)
            nb = xb * inv_rms_b[:, None]

        np_vec = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if do_partial:
            xp = tl.load(partial_base + cols, mask=col_mask, other=0.0).to(tl.float32)
            np_vec = xp * inv_rms_p

        if g0_active != 0:
            g0 = tl.load(g0_base + cols, mask=col_mask, other=0.0).to(tl.float32)
            if do_blocks:
                ng_b0 += tl.sum(nb * g0[None, :], axis=1)
            if do_partial:
                ng_p0 += np_vec * g0
            if s_fin > 0:
                y0 = tl.load(out_base + cols, mask=col_mask, other=0.0).to(tl.float32)
                q0 = tl.load(query_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
                if do_blocks:
                    dot_b0 += tl.sum(g0[None, :] * (nb - y0[None, :]), axis=1)
                    nq_b0 += tl.sum(nb * q0[None, :], axis=1)
                if do_partial:
                    dot_p0 += g0 * (np_vec - y0)
                    nq_p0 += np_vec * q0

        if A >= 2:  # noqa: SIM102
            if g1_active != 0:
                g1 = tl.load(g1_base + cols, mask=col_mask, other=0.0).to(tl.float32)
                if do_blocks:
                    ng_b1 += tl.sum(nb * g1[None, :], axis=1)
                if do_partial:
                    ng_p1 += np_vec * g1
                if s_fin > 0:
                    y1 = tl.load(out_base + out_stride_a + cols, mask=col_mask, other=0.0).to(tl.float32)
                    q1 = tl.load(query_ptr + stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
                    if do_blocks:
                        dot_b1 += tl.sum(g1[None, :] * (nb - y1[None, :]), axis=1)
                        nq_b1 += tl.sum(nb * q1[None, :], axis=1)
                    if do_partial:
                        dot_p1 += g1 * (np_vec - y1)
                        nq_p1 += np_vec * q1

        if A >= 3:  # noqa: SIM102
            if g2_active != 0:
                g2 = tl.load(g2_base + cols, mask=col_mask, other=0.0).to(tl.float32)
                if do_blocks:
                    ng_b2 += tl.sum(nb * g2[None, :], axis=1)
                if do_partial:
                    ng_p2 += np_vec * g2
                if s_fin > 0:
                    y2 = tl.load(out_base + 2 * out_stride_a + cols, mask=col_mask, other=0.0).to(tl.float32)
                    q2 = tl.load(query_ptr + 2 * stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
                    if do_blocks:
                        dot_b2 += tl.sum(g2[None, :] * (nb - y2[None, :]), axis=1)
                        nq_b2 += tl.sum(nb * q2[None, :], axis=1)
                    if do_partial:
                        dot_p2 += g2 * (np_vec - y2)
                        nq_p2 += np_vec * q2

        if A >= 4:  # noqa: SIM102
            if g3_active != 0:
                g3 = tl.load(g3_base + cols, mask=col_mask, other=0.0).to(tl.float32)
                if do_blocks:
                    ng_b3 += tl.sum(nb * g3[None, :], axis=1)
                if do_partial:
                    ng_p3 += np_vec * g3
                if s_fin > 0:
                    y3 = tl.load(out_base + 3 * out_stride_a + cols, mask=col_mask, other=0.0).to(tl.float32)
                    q3 = tl.load(query_ptr + 3 * stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
                    if do_blocks:
                        dot_b3 += tl.sum(g3[None, :] * (nb - y3[None, :]), axis=1)
                        nq_b3 += tl.sum(nb * q3[None, :], axis=1)
                    if do_partial:
                        dot_p3 += g3 * (np_vec - y3)
                        nq_p3 += np_vec * q3

    zero_s = tl.zeros((BLOCK_S,), dtype=tl.float32)
    if do_blocks:
        n_dot_dn_b = tl.zeros((BLOCK_S,), dtype=tl.float32)
        if g0_active != 0:
            p0 = tl.load(probs_ptr + (t * A + 0) * s_total + s_offs, mask=s_mask, other=0.0)
            bdl0 = scale * (p0 * dot_b0)
            tl.store(beta_dl_ptr + (t * A + 0) * s_total + s_offs, bdl0, mask=s_mask)
            n_dot_dn_b += p0 * ng_b0 + bdl0 * nq_b0
        else:
            tl.store(beta_dl_ptr + (t * A + 0) * s_total + s_offs, zero_s, mask=s_mask)
        if A >= 2:
            if g1_active != 0:
                p1 = tl.load(probs_ptr + (t * A + 1) * s_total + s_offs, mask=s_mask, other=0.0)
                bdl1 = scale * (p1 * dot_b1)
                tl.store(beta_dl_ptr + (t * A + 1) * s_total + s_offs, bdl1, mask=s_mask)
                n_dot_dn_b += p1 * ng_b1 + bdl1 * nq_b1
            else:
                tl.store(beta_dl_ptr + (t * A + 1) * s_total + s_offs, zero_s, mask=s_mask)
        if A >= 3:
            if g2_active != 0:
                p2 = tl.load(probs_ptr + (t * A + 2) * s_total + s_offs, mask=s_mask, other=0.0)
                bdl2 = scale * (p2 * dot_b2)
                tl.store(beta_dl_ptr + (t * A + 2) * s_total + s_offs, bdl2, mask=s_mask)
                n_dot_dn_b += p2 * ng_b2 + bdl2 * nq_b2
            else:
                tl.store(beta_dl_ptr + (t * A + 2) * s_total + s_offs, zero_s, mask=s_mask)
        if A >= 4:
            if g3_active != 0:
                p3 = tl.load(probs_ptr + (t * A + 3) * s_total + s_offs, mask=s_mask, other=0.0)
                bdl3 = scale * (p3 * dot_b3)
                tl.store(beta_dl_ptr + (t * A + 3) * s_total + s_offs, bdl3, mask=s_mask)
                n_dot_dn_b += p3 * ng_b3 + bdl3 * nq_b3
            else:
                tl.store(beta_dl_ptr + (t * A + 3) * s_total + s_offs, zero_s, mask=s_mask)
        coeff_b = n_dot_dn_b / hidden_size
        tl.store(coeff_ptr + t * s_total + s_offs, coeff_b, mask=s_mask)

    zero_scalar = tl.full((), 0.0, dtype=tl.float32)
    if do_partial:
        n_dot_dn_p = zero_scalar
        if s_fin > 0:
            if g0_active != 0:
                pp0 = tl.load(probs_ptr + (t * A + 0) * s_total + s_fin)
                bdlp0 = scale * (pp0 * tl.sum(dot_p0, axis=0))
                tl.store(beta_dl_ptr + (t * A + 0) * s_total + s_fin, bdlp0)
                n_dot_dn_p += pp0 * tl.sum(ng_p0, axis=0) + bdlp0 * tl.sum(nq_p0, axis=0)
            else:
                tl.store(beta_dl_ptr + (t * A + 0) * s_total + s_fin, zero_scalar)
            if A >= 2:
                if g1_active != 0:
                    pp1 = tl.load(probs_ptr + (t * A + 1) * s_total + s_fin)
                    bdlp1 = scale * (pp1 * tl.sum(dot_p1, axis=0))
                    tl.store(beta_dl_ptr + (t * A + 1) * s_total + s_fin, bdlp1)
                    n_dot_dn_p += pp1 * tl.sum(ng_p1, axis=0) + bdlp1 * tl.sum(nq_p1, axis=0)
                else:
                    tl.store(beta_dl_ptr + (t * A + 1) * s_total + s_fin, zero_scalar)
            if A >= 3:
                if g2_active != 0:
                    pp2 = tl.load(probs_ptr + (t * A + 2) * s_total + s_fin)
                    bdlp2 = scale * (pp2 * tl.sum(dot_p2, axis=0))
                    tl.store(beta_dl_ptr + (t * A + 2) * s_total + s_fin, bdlp2)
                    n_dot_dn_p += pp2 * tl.sum(ng_p2, axis=0) + bdlp2 * tl.sum(nq_p2, axis=0)
                else:
                    tl.store(beta_dl_ptr + (t * A + 2) * s_total + s_fin, zero_scalar)
            if A >= 4:
                if g3_active != 0:
                    pp3 = tl.load(probs_ptr + (t * A + 3) * s_total + s_fin)
                    bdlp3 = scale * (pp3 * tl.sum(dot_p3, axis=0))
                    tl.store(beta_dl_ptr + (t * A + 3) * s_total + s_fin, bdlp3)
                    n_dot_dn_p += pp3 * tl.sum(ng_p3, axis=0) + bdlp3 * tl.sum(nq_p3, axis=0)
                else:
                    tl.store(beta_dl_ptr + (t * A + 3) * s_total + s_fin, zero_scalar)
        else:
            tl.store(beta_dl_ptr + (t * A + 0) * s_total + s_fin, zero_scalar)
            if g0_active != 0:
                n_dot_dn_p += tl.sum(ng_p0, axis=0)
            if A >= 2:
                tl.store(beta_dl_ptr + (t * A + 1) * s_total + s_fin, zero_scalar)
                if g1_active != 0:
                    n_dot_dn_p += tl.sum(ng_p1, axis=0)
            if A >= 3:
                tl.store(beta_dl_ptr + (t * A + 2) * s_total + s_fin, zero_scalar)
                if g2_active != 0:
                    n_dot_dn_p += tl.sum(ng_p2, axis=0)
            if A >= 4:
                tl.store(beta_dl_ptr + (t * A + 3) * s_total + s_fin, zero_scalar)
                if g3_active != 0:
                    n_dot_dn_p += tl.sum(ng_p3, axis=0)
        coeff_p = n_dot_dn_p / hidden_size
        tl.store(coeff_ptr + t * s_total + s_fin, coeff_p)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "s_fin",
        "s_loop_end",
        "chunk_size",
        "write_dblock",
        "write_dpartial",
        "run_partial",
        "g0_active",
        "g1_active",
        "g2_active",
        "g3_active",
    ]
)
def _block_res_bwd_dx_dq_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    probs_ptr,
    beta_dl_ptr,
    coeff_ptr,
    g0_ptr,
    g1_ptr,
    g2_ptr,
    g3_ptr,
    dblock_ptr,
    dpartial_ptr,
    dq_partials_ptr,
    n_tokens,
    s_fin,
    s_loop_end,
    hidden_size,
    chunk_size,
    stride_b_t,
    stride_b_s,
    stride_p_t,
    stride_q_a,
    stride_g0_t,
    stride_g1_t,
    stride_g2_t,
    stride_g3_t,
    stride_db_t,
    stride_db_s,
    stride_dp_t,
    write_dblock,
    write_dpartial,
    run_partial,
    g0_active,
    g1_active,
    g2_active,
    g3_active,
    A: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WRITE_DQUERY: tl.constexpr,
):
    chunk_id = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK_D + tl.arange(0, BLOCK_D)
    col_mask = cols < hidden_size
    s_total = s_fin + 1
    t_start = chunk_id * chunk_size
    need_dx = (write_dblock != 0) | (write_dpartial != 0)
    need_q = (s_fin > 0) & need_dx

    q0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if need_q & (g0_active != 0):
        q0 = tl.load(query_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    if A >= 2:
        q1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if need_q & (g1_active != 0):
            q1 = tl.load(query_ptr + stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
    if A >= 3:
        q2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if need_q & (g2_active != 0):
            q2 = tl.load(query_ptr + 2 * stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)
    if A >= 4:
        q3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if need_q & (g3_active != 0):
            q3 = tl.load(query_ptr + 3 * stride_q_a + cols, mask=col_mask, other=0.0).to(tl.float32)

    if WRITE_DQUERY:
        dq0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if A >= 2:
            dq1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if A >= 3:
            dq2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
        if A >= 4:
            dq3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for dt in range(0, chunk_size):
        t = t_start + dt
        if t < n_tokens:
            g0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
            if need_dx & (g0_active != 0):
                g0 = tl.load(g0_ptr + t * stride_g0_t + cols, mask=col_mask, other=0.0).to(tl.float32)
            if A >= 2:
                g1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if need_dx & (g1_active != 0):
                    g1 = tl.load(g1_ptr + t * stride_g1_t + cols, mask=col_mask, other=0.0).to(tl.float32)
            if A >= 3:
                g2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if need_dx & (g2_active != 0):
                    g2 = tl.load(g2_ptr + t * stride_g2_t + cols, mask=col_mask, other=0.0).to(tl.float32)
            if A >= 4:
                g3 = tl.zeros((BLOCK_D,), dtype=tl.float32)
                if need_dx & (g3_active != 0):
                    g3 = tl.load(g3_ptr + t * stride_g3_t + cols, mask=col_mask, other=0.0).to(tl.float32)

            block_p = block_ptr + t * stride_b_t + cols
            dblock_p = dblock_ptr + t * stride_db_t + cols
            inv_p = inv_rms_ptr + t * s_total
            coeff_p = coeff_ptr + t * s_total
            p0_p = probs_ptr + (t * A + 0) * s_total
            bdl0_p = beta_dl_ptr + (t * A + 0) * s_total
            if A >= 2:
                p1_p = probs_ptr + (t * A + 1) * s_total
                bdl1_p = beta_dl_ptr + (t * A + 1) * s_total
            if A >= 3:
                p2_p = probs_ptr + (t * A + 2) * s_total
                bdl2_p = beta_dl_ptr + (t * A + 2) * s_total
            if A >= 4:
                p3_p = probs_ptr + (t * A + 3) * s_total
                bdl3_p = beta_dl_ptr + (t * A + 3) * s_total

            for _ in range(0, s_loop_end):
                x = tl.load(block_p, mask=col_mask, other=0.0).to(tl.float32)
                inv_r = tl.load(inv_p)
                n = inv_r * x

                if write_dblock != 0:
                    dn = tl.zeros((BLOCK_D,), dtype=tl.float32)
                    if g0_active != 0:
                        dn += tl.load(p0_p) * g0 + tl.load(bdl0_p) * q0
                    if A >= 2:  # noqa: SIM102
                        if g1_active != 0:
                            dn += tl.load(p1_p) * g1 + tl.load(bdl1_p) * q1
                    if A >= 3:  # noqa: SIM102
                        if g2_active != 0:
                            dn += tl.load(p2_p) * g2 + tl.load(bdl2_p) * q2
                    if A >= 4:  # noqa: SIM102
                        if g3_active != 0:
                            dn += tl.load(p3_p) * g3 + tl.load(bdl3_p) * q3
                    dx = inv_r * (dn - tl.load(coeff_p) * n)
                    tl.store(dblock_p, dx.to(dblock_ptr.dtype.element_ty), mask=col_mask)

                if WRITE_DQUERY:
                    if g0_active != 0:
                        dq0 += tl.load(bdl0_p) * n
                    if A >= 2:  # noqa: SIM102
                        if g1_active != 0:
                            dq1 += tl.load(bdl1_p) * n
                    if A >= 3:  # noqa: SIM102
                        if g2_active != 0:
                            dq2 += tl.load(bdl2_p) * n
                    if A >= 4:  # noqa: SIM102
                        if g3_active != 0:
                            dq3 += tl.load(bdl3_p) * n

                block_p += stride_b_s
                dblock_p += stride_db_s
                inv_p += 1
                coeff_p += 1
                p0_p += 1
                bdl0_p += 1
                if A >= 2:
                    p1_p += 1
                    bdl1_p += 1
                if A >= 3:
                    p2_p += 1
                    bdl2_p += 1
                if A >= 4:
                    p3_p += 1
                    bdl3_p += 1

            if run_partial != 0:
                xp = tl.load(partial_ptr + t * stride_p_t + cols, mask=col_mask, other=0.0).to(tl.float32)
                inv_r = tl.load(inv_rms_ptr + t * s_total + s_fin)
                np_vec = inv_r * xp

                if write_dpartial != 0:
                    dn = tl.zeros((BLOCK_D,), dtype=tl.float32)
                    if s_fin > 0:
                        if g0_active != 0:
                            dn += (
                                tl.load(probs_ptr + (t * A + 0) * s_total + s_fin) * g0
                                + tl.load(beta_dl_ptr + (t * A + 0) * s_total + s_fin) * q0
                            )
                        if A >= 2:  # noqa: SIM102
                            if g1_active != 0:
                                dn += (
                                    tl.load(probs_ptr + (t * A + 1) * s_total + s_fin) * g1
                                    + tl.load(beta_dl_ptr + (t * A + 1) * s_total + s_fin) * q1
                                )
                        if A >= 3:  # noqa: SIM102
                            if g2_active != 0:
                                dn += (
                                    tl.load(probs_ptr + (t * A + 2) * s_total + s_fin) * g2
                                    + tl.load(beta_dl_ptr + (t * A + 2) * s_total + s_fin) * q2
                                )
                        if A >= 4:  # noqa: SIM102
                            if g3_active != 0:
                                dn += (
                                    tl.load(probs_ptr + (t * A + 3) * s_total + s_fin) * g3
                                    + tl.load(beta_dl_ptr + (t * A + 3) * s_total + s_fin) * q3
                                )
                    else:
                        if g0_active != 0:
                            dn += g0
                        if A >= 2:  # noqa: SIM102
                            if g1_active != 0:
                                dn += g1
                        if A >= 3:  # noqa: SIM102
                            if g2_active != 0:
                                dn += g2
                        if A >= 4:  # noqa: SIM102
                            if g3_active != 0:
                                dn += g3
                    dx = inv_r * (dn - tl.load(coeff_ptr + t * s_total + s_fin) * np_vec)
                    tl.store(
                        dpartial_ptr + t * stride_dp_t + cols,
                        dx.to(dpartial_ptr.dtype.element_ty),
                        mask=col_mask,
                    )

                if WRITE_DQUERY:
                    if g0_active != 0:
                        dq0 += tl.load(beta_dl_ptr + (t * A + 0) * s_total + s_fin) * np_vec
                    if A >= 2:  # noqa: SIM102
                        if g1_active != 0:
                            dq1 += tl.load(beta_dl_ptr + (t * A + 1) * s_total + s_fin) * np_vec
                    if A >= 3:  # noqa: SIM102
                        if g2_active != 0:
                            dq2 += tl.load(beta_dl_ptr + (t * A + 2) * s_total + s_fin) * np_vec
                    if A >= 4:  # noqa: SIM102
                        if g3_active != 0:
                            dq3 += tl.load(beta_dl_ptr + (t * A + 3) * s_total + s_fin) * np_vec

    if WRITE_DQUERY:
        tl.store(dq_partials_ptr + (chunk_id * A + 0) * hidden_size + cols, dq0, mask=col_mask)
        if A >= 2:
            tl.store(dq_partials_ptr + (chunk_id * A + 1) * hidden_size + cols, dq1, mask=col_mask)
        if A >= 3:
            tl.store(dq_partials_ptr + (chunk_id * A + 2) * hidden_size + cols, dq2, mask=col_mask)
        if A >= 4:
            tl.store(dq_partials_ptr + (chunk_id * A + 3) * hidden_size + cols, dq3, mask=col_mask)


def _block_arg(block_flat: torch.Tensor, s_fin: int) -> tuple[torch.Tensor, int, int]:
    """Non-null pointer with ``block_flat``'s dtype when ``s_fin == 0``, avoiding empty-buffer pointer dereferences."""
    if s_fin > 0:
        return block_flat, block_flat.stride(0), block_flat.stride(1)
    return torch.empty(1, dtype=block_flat.dtype, device=block_flat.device), 0, 0


def _grad_slots(
    grad_outputs: tuple[torch.Tensor | None, ...],
    fallback: torch.Tensor,
    t_flat: int,
    hidden_size: int,
    need_grad_loads: bool,
) -> tuple[list[torch.Tensor], list[int], list[int]]:
    """Four pointer slots for ``A <= 4`` queries; absent outputs take ``fallback`` with ``active=0``."""
    tensors: list[torch.Tensor] = []
    strides: list[int] = []
    actives: list[int] = []
    for idx in range(_MAX_QUERIES):
        grad = grad_outputs[idx] if idx < len(grad_outputs) else None
        if need_grad_loads and grad is not None:
            flat = _flatten_last_contiguous(grad, (t_flat, hidden_size))
            tensors.append(flat)
            strides.append(flat.stride(0))
            actives.append(1)
        else:
            tensors.append(fallback)
            strides.append(fallback.stride(0))
            actives.append(0)
    return tensors, strides, actives


class _FusedBlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        query: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, ...]:
        ctx.set_materialize_grads(False)
        lead, s_fin, hidden_size, num_queries = _validate_inputs(block_states, partial_block_states, query)
        t_flat = math.prod(lead)
        s_total = s_fin + 1
        device = partial_block_states.device

        block_flat = _flatten_last_contiguous(block_states, (t_flat, s_fin, hidden_size))
        partial_flat = _flatten_last_contiguous(partial_block_states, (t_flat, hidden_size))
        # At s_fin == 0 the one-source kernels never touch query; avoid copying a noncontiguous query.
        query_2d = partial_flat if s_fin == 0 else _flatten_last_contiguous(query, (num_queries, hidden_size))

        inv_rms = torch.empty((t_flat, s_total), dtype=torch.float32, device=device)
        out = torch.empty((num_queries, t_flat, hidden_size), dtype=torch.float32, device=device)

        if t_flat == 0:
            probs = torch.empty((0, num_queries, s_total), dtype=torch.float32, device=device)
        else:
            block_arg, stride_b_t, stride_b_s = _block_arg(block_flat, s_fin)
            stride_p_t = partial_flat.stride(0)
            stride_q_a = 0 if s_fin == 0 else query_2d.stride(0)
            scale = float(hidden_size**-0.5)
            scores_block_d = _block_d(hidden_size, _SCORES_MAX_BLOCK_D)

            if s_fin <= _INLINE_MAX_S_FIN:
                probs = torch.empty((t_flat, num_queries, s_total), dtype=torch.float32, device=device)
                _block_res_scores_inline_kernel[(t_flat,)](
                    block_arg,
                    partial_flat,
                    query_2d,
                    inv_rms,
                    probs,
                    t_flat,
                    s_fin,
                    hidden_size,
                    stride_b_t,
                    stride_b_s,
                    stride_p_t,
                    stride_q_a,
                    float(eps),
                    scale,
                    A=num_queries,
                    BLOCK_S=_INLINE_MAX_S_FIN,
                    BLOCK_D=scores_block_d,
                    num_warps=4,
                )
            else:
                logits = torch.empty((t_flat, num_queries, s_total), dtype=torch.float32, device=device)
                _block_res_scores_tiled_kernel[(t_flat, s_total)](
                    block_arg,
                    partial_flat,
                    query_2d,
                    inv_rms,
                    logits,
                    t_flat,
                    s_fin,
                    hidden_size,
                    stride_b_t,
                    stride_b_s,
                    stride_p_t,
                    stride_q_a,
                    float(eps),
                    scale,
                    A=num_queries,
                    BLOCK_D=scores_block_d,
                    num_warps=4,
                )
                probs = torch.softmax(logits, dim=-1)

            accum_block_d = _block_d(hidden_size, _ACCUM_MAX_BLOCK_D)
            _block_res_accum_kernel[(t_flat, triton.cdiv(hidden_size, accum_block_d))](
                block_arg,
                partial_flat,
                inv_rms,
                probs,
                out,
                t_flat,
                s_fin,
                hidden_size,
                stride_b_t,
                stride_b_s,
                stride_p_t,
                A=num_queries,
                BLOCK_D=accum_block_d,
                num_warps=4,
            )

        ctx.save_for_backward(block_flat, partial_flat, query_2d, inv_rms, probs, out)
        ctx.block_shape = tuple(block_states.shape)
        ctx.partial_shape = tuple(partial_block_states.shape)
        ctx.query_shape = tuple(query.shape)
        ctx.query_dtype = query.dtype
        ctx.num_queries = num_queries
        return out.view(num_queries, *lead, hidden_size).unbind(0)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs: torch.Tensor | None):
        block_flat, partial_flat, query_2d, inv_rms, probs, out = ctx.saved_tensors
        needs_dblock, needs_dpartial, needs_dquery, _ = ctx.needs_input_grad
        if not (needs_dblock or needs_dpartial or needs_dquery) or all(g is None for g in grad_outputs):
            return None, None, None, None

        t_flat, s_fin, hidden_size = block_flat.shape
        num_queries = ctx.num_queries
        s_total = s_fin + 1
        device = partial_flat.device

        if t_flat == 0:
            dblock = torch.empty(ctx.block_shape, dtype=block_flat.dtype, device=device) if needs_dblock else None
            dpartial = (
                torch.empty(ctx.partial_shape, dtype=partial_flat.dtype, device=device) if needs_dpartial else None
            )
            dquery = torch.zeros(ctx.query_shape, dtype=ctx.query_dtype, device=device) if needs_dquery else None
            return dblock, dpartial, dquery, None

        # At one source (s_fin == 0), softmax output is identically 1 so dquery is identically zero.
        compute_dquery = needs_dquery and s_fin > 0
        write_dblock = int(needs_dblock and s_fin > 0)
        write_dpartial = int(needs_dpartial)
        need_dx = bool(write_dblock or write_dpartial)

        dblock_flat = None
        dpartial_flat = None
        dquery = None

        if need_dx or compute_dquery:
            block_arg, stride_b_t, stride_b_s = _block_arg(block_flat, s_fin)
            stride_p_t = partial_flat.stride(0)
            stride_q_a = 0 if s_fin == 0 else query_2d.stride(0)
            scale = float(hidden_size**-0.5)

            g_fallback = out[0]
            g_tensors, g_strides, g_actives = _grad_slots(grad_outputs, g_fallback, t_flat, hidden_size, True)

            beta_dl = torch.empty((t_flat, num_queries, s_total), dtype=torch.float32, device=device)
            coeff = torch.empty((t_flat, s_total), dtype=torch.float32, device=device)

            reduce_block_d = _block_d(hidden_size, _SCORES_MAX_BLOCK_D)
            s_chunks = max(1, triton.cdiv(s_fin, _INLINE_MAX_S_FIN))
            _block_res_bwd_reduce_kernel[(t_flat, s_chunks)](
                block_arg,
                partial_flat,
                query_2d,
                inv_rms,
                probs,
                out,
                g_tensors[0],
                g_tensors[1],
                g_tensors[2],
                g_tensors[3],
                beta_dl,
                coeff,
                t_flat,
                s_fin,
                hidden_size,
                stride_b_t,
                stride_b_s,
                stride_p_t,
                stride_q_a,
                g_strides[0],
                g_strides[1],
                g_strides[2],
                g_strides[3],
                g_actives[0],
                g_actives[1],
                g_actives[2],
                g_actives[3],
                scale,
                A=num_queries,
                BLOCK_S=_INLINE_MAX_S_FIN,
                BLOCK_D=reduce_block_d,
                num_warps=4,
            )

            if write_dblock:
                dblock_flat = torch.empty((t_flat, s_fin, hidden_size), dtype=block_flat.dtype, device=device)
                dblock_arg, stride_db_t, stride_db_s = dblock_flat, dblock_flat.stride(0), dblock_flat.stride(1)
            else:
                dblock_arg, stride_db_t, stride_db_s = block_arg, stride_b_t, stride_b_s

            if write_dpartial:
                dpartial_flat = torch.empty((t_flat, hidden_size), dtype=partial_flat.dtype, device=device)
                dpartial_arg, stride_dp_t = dpartial_flat, dpartial_flat.stride(0)
            else:
                dpartial_arg, stride_dp_t = partial_flat, stride_p_t

            target_chunks = _DQUERY_TARGET_CHUNKS if compute_dquery else _DX_ONLY_TARGET_CHUNKS
            chunk_size = triton.cdiv(t_flat, target_chunks)
            num_chunks = triton.cdiv(t_flat, chunk_size)
            if compute_dquery:
                dq_partials = torch.empty((num_chunks, num_queries, hidden_size), dtype=torch.float32, device=device)
                dq_partials_arg = dq_partials
            else:
                dq_partials = None
                dq_partials_arg = out

            s_loop_end = s_fin if (write_dblock or compute_dquery) else 0
            run_partial = int(write_dpartial or compute_dquery)
            dx_block_d = _block_d(hidden_size, _ACCUM_MAX_BLOCK_D)

            _block_res_bwd_dx_dq_kernel[(num_chunks, triton.cdiv(hidden_size, dx_block_d))](
                block_arg,
                partial_flat,
                query_2d,
                inv_rms,
                probs,
                beta_dl,
                coeff,
                g_tensors[0],
                g_tensors[1],
                g_tensors[2],
                g_tensors[3],
                dblock_arg,
                dpartial_arg,
                dq_partials_arg,
                t_flat,
                s_fin,
                s_loop_end,
                hidden_size,
                chunk_size,
                stride_b_t,
                stride_b_s,
                stride_p_t,
                stride_q_a,
                g_strides[0],
                g_strides[1],
                g_strides[2],
                g_strides[3],
                stride_db_t,
                stride_db_s,
                stride_dp_t,
                write_dblock,
                write_dpartial,
                run_partial,
                g_actives[0],
                g_actives[1],
                g_actives[2],
                g_actives[3],
                A=num_queries,
                BLOCK_D=dx_block_d,
                WRITE_DQUERY=compute_dquery,
                num_warps=4,
            )
            if compute_dquery:
                assert dq_partials is not None
                dquery = dq_partials.sum(dim=0).reshape(ctx.query_shape).to(query_2d.dtype)

        if needs_dblock and s_fin == 0:
            dblock_out = torch.empty(ctx.block_shape, dtype=block_flat.dtype, device=device)
        elif dblock_flat is not None:
            dblock_out = dblock_flat.view(ctx.block_shape)
        else:
            dblock_out = None

        dpartial_out = dpartial_flat.view(ctx.partial_shape) if dpartial_flat is not None else None
        if needs_dquery and s_fin == 0:
            dquery = torch.zeros(ctx.query_shape, dtype=ctx.query_dtype, device=device)

        return dblock_out, dpartial_out, dquery, None


@torch.compiler.disable
def fused_block_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Unweighted-RMSNorm block-attention residual over ``block_states`` (``[..., S_fin, D]``) plus
    ``partial_block_states`` (``[..., D]``) attended by ``query`` (``[D]`` or ``[A, D]``). Returns ``A`` fp32 tensors
    of ``partial_block_states``'s shape; runs the fused Triton kernels on CUDA (and under ``TRITON_INTERPRET=1``) when
    ``HALO_FUSED_BLOCK_RESIDUAL`` is enabled, falling back to eager for fp64, CPU without interpreter, or ``A > 4``."""
    _, _, _, num_queries = _validate_inputs(block_states, partial_block_states, query)
    on_triton = partial_block_states.is_cuda or bool(triton.knobs.runtime.interpret)
    supported_dtype = torch.float64 not in (block_states.dtype, partial_block_states.dtype, query.dtype)
    if on_triton and fused_block_residual_enabled() and supported_dtype and num_queries <= _MAX_QUERIES:
        return _FusedBlockAttentionResidual.apply(block_states, partial_block_states, query, float(eps))
    return block_attention_residual_eager(block_states, partial_block_states, query, eps=eps)

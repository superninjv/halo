"""Fused document-isolated static and dynamic short causal convolutions for Inkling 2.

Eliminates ``.unfold()`` / broadcast ``[B, T, H, D, K]`` workspaces, full-tensor fp32 copies, and post-conv leak
subtractions. Backward gathers future destinations with zero atomics and reduces weight gradients via deterministic
fp32 tile partials.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag

_FUSED_SHORT_CONV_ENABLED = env_flag("HALO_FUSED_SHORT_CONV", True)


def fused_short_conv_enabled() -> bool:
    return _FUSED_SHORT_CONV_ENABLED


def _normalize_positions(
    position_ids: torch.Tensor | None, batch: int, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, int]:
    """Contiguous int32 ``[1, T]`` or ``[B, T]`` positions with explicit batch stride (``0`` for broadcast)."""
    if position_ids is None:
        return torch.arange(seq_len, device=device, dtype=torch.int32).unsqueeze(0), 0
    if position_ids.device != device:
        raise ValueError(f"position_ids must be on {device}, got {position_ids.device}")
    if position_ids.dtype.is_floating_point or position_ids.dtype.is_complex or position_ids.dtype == torch.bool:
        raise ValueError(f"position_ids must have an integer dtype, got {position_ids.dtype}")
    if position_ids.dim() == 1:
        if position_ids.shape[0] != seq_len:
            raise ValueError(f"1D position_ids must have length {seq_len}, got {tuple(position_ids.shape)}")
        pos = position_ids.unsqueeze(0)
    elif position_ids.dim() == 2:
        if position_ids.shape[1] != seq_len or position_ids.shape[0] not in (1, batch):
            raise ValueError(
                f"position_ids must have shape (1, {seq_len}) or ({batch}, {seq_len}), got {tuple(position_ids.shape)}"
            )
        pos = position_ids
    else:
        raise ValueError(f"position_ids must be 1D or 2D, got shape {tuple(position_ids.shape)}")
    pos = pos.to(dtype=torch.int32).contiguous()
    stride_pos_b = 0 if pos.shape[0] == 1 else pos.stride(0)
    return pos, stride_pos_b


def _normalize_conv_mask(
    conv_mask: torch.Tensor | None, batch: int, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, bool, int]:
    """Contiguous uint8 ``[1, T]`` or ``[B, T]`` binary source mask (1 = keep, 0 = mask source) with explicit batch
    stride (``0`` for ``[1, T]`` broadcast); dummy 1-element tensor when absent."""
    if conv_mask is None:
        return torch.ones((1, 1), device=device, dtype=torch.uint8), False, 0
    if conv_mask.device != device:
        raise ValueError(f"conv_mask must be on {device}, got {conv_mask.device}")
    mask = conv_mask
    if mask.dim() == 3 and mask.shape[-1] == 1:
        mask = mask.squeeze(-1)
    if mask.dim() != 2 or mask.shape[1] != seq_len or mask.shape[0] not in (1, batch):
        raise ValueError(
            f"conv_mask must have shape (1, {seq_len}) or ({batch}, {seq_len}) (optionally with trailing singleton), "
            f"got {tuple(conv_mask.shape)}"
        )
    if mask.dtype != torch.bool:
        if mask.dtype.is_floating_point or mask.dtype.is_complex:
            raise ValueError(f"conv_mask must be boolean or binary integer (0/1), got dtype {mask.dtype}")
        if mask.numel() > 0:
            is_binary = ((mask == 0) | (mask == 1)).all()
            if mask.device.type == "cuda":
                torch._assert_async(is_binary, "conv_mask must contain only binary values (0 or 1)")
            elif not bool(is_binary):
                raise ValueError("conv_mask must contain only binary values (0 or 1)")
    mask_u8 = (mask != 0).to(dtype=torch.uint8).contiguous()
    stride_mask_b = 0 if mask_u8.shape[0] == 1 else mask_u8.stride(0)
    return mask_u8, True, stride_mask_b


def _validate_static_inputs(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> tuple[int, int, int, int]:
    if x.dim() != 3:
        raise ValueError(f"hidden_states must be 3D [B, T, C], got shape {tuple(x.shape)}")
    batch, seq_len, channels = x.shape
    if weight.dim() != 2 or weight.shape[0] != channels or weight.shape[1] < 1:
        raise ValueError(f"weight must have shape ({channels}, K) with K >= 1, got {tuple(weight.shape)}")
    if weight.device != x.device:
        raise ValueError(f"weight must be on {x.device}, got {weight.device}")
    if bias is not None:
        if bias.dim() != 1 or bias.shape[0] != channels:
            raise ValueError(f"bias must have shape ({channels},), got {tuple(bias.shape)}")
        if bias.device != x.device:
            raise ValueError(f"bias must be on {x.device}, got {bias.device}")
    return batch, seq_len, channels, weight.shape[1]


def _validate_dynamic_inputs(
    x: torch.Tensor, dynamic_weights: torch.Tensor, static_weight: torch.Tensor
) -> tuple[int, int, int, int, int, int]:
    if x.dim() != 3:
        raise ValueError(f"hidden_states must be 3D [B, T, C], got shape {tuple(x.shape)}")
    batch, seq_len, channels = x.shape
    if dynamic_weights.dim() != 4 or dynamic_weights.shape[:2] != (batch, seq_len):
        raise ValueError(
            f"dynamic_weights must have shape ({batch}, {seq_len}, H, K), got {tuple(dynamic_weights.shape)}"
        )
    num_heads, kernel_size = dynamic_weights.shape[2], dynamic_weights.shape[3]
    if num_heads < 1 or kernel_size < 1:
        raise ValueError(
            f"dynamic_weights requires positive num_heads and kernel_size, got H={num_heads}, K={kernel_size}"
        )
    if channels % num_heads != 0:
        raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
    if static_weight.dim() != 2 or static_weight.shape != (kernel_size, channels):
        raise ValueError(
            f"static_weight must have shape ({kernel_size}, {channels}), got {tuple(static_weight.shape)}"
        )
    if dynamic_weights.device != x.device or static_weight.device != x.device:
        raise ValueError(
            f"inputs must share one device, got hidden_states={x.device}, "
            f"dynamic_weights={dynamic_weights.device}, static_weight={static_weight.device}"
        )
    return batch, seq_len, channels, num_heads, channels // num_heads, kernel_size


@triton.jit
def _round_to_conv_dtype(val, dst_ty: tl.constexpr):
    """Round fp32 ``val`` through the convolution weight dtype to match upstream ``causal_conv1d_fn`` cast
    boundaries (no-op when weights are fp32)."""
    if dst_ty == tl.float32:
        return val
    return val.to(dst_ty).to(tl.float32)


@triton.jit(
    do_not_specialize=["T", "stride_x_b", "stride_x_t", "stride_o_b", "stride_o_t", "stride_pos_b", "stride_mask_b"]
)
def _static_short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    pos_ptr,
    mask_ptr,
    out_ptr,
    T,
    C,
    stride_x_b,
    stride_x_t,
    stride_o_b,
    stride_o_t,
    stride_pos_b,
    stride_mask_b,
    inv_scale,
    HAS_BIAS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    ts = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    cs = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_valid = ts < T
    c_valid = cs < C
    t_safe = tl.where(t_valid, ts, 0).to(tl.int64)
    c_safe = tl.where(c_valid, cs, 0).to(tl.int64)
    tc_mask = t_valid[:, None] & c_valid[None, :]
    w_ty: tl.constexpr = w_ptr.dtype.element_ty

    pos = tl.load(pos_ptr + b * stride_pos_b + t_safe, mask=t_valid, other=0)
    x_base = x_ptr + b * stride_x_b
    x0 = tl.load(x_base + t_safe[:, None] * stride_x_t + c_safe[None, :], mask=tc_mask, other=0.0).to(tl.float32)
    x0_conv = _round_to_conv_dtype(x0, w_ty)

    conv_acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    if HAS_BIAS:
        bias = _round_to_conv_dtype(tl.load(b_ptr + c_safe, mask=c_valid, other=0.0).to(tl.float32), w_ty)
        conv_acc = conv_acc + bias[None, :]

    for lag in tl.static_range(K):
        src_t = ts - lag
        in_doc = t_valid & (src_t >= 0) & (pos >= lag)
        src_safe = tl.where(in_doc, src_t, 0).to(tl.int64)
        if HAS_MASK:
            src_m = tl.load(mask_ptr + b * stride_mask_b + src_safe, mask=in_doc, other=0) != 0
            src_valid = in_doc & src_m
        else:
            src_valid = in_doc
        src_tc = src_valid[:, None] & c_valid[None, :]
        if lag == 0:
            xp = tl.where(src_tc, x0_conv, 0.0)
        else:
            xp_raw = tl.load(x_base + src_safe[:, None] * stride_x_t + c_safe[None, :], mask=src_tc, other=0.0).to(
                tl.float32
            )
            xp = _round_to_conv_dtype(xp_raw, w_ty)
        w = tl.load(w_ptr + c_safe * K + (K - 1 - lag), mask=c_valid, other=0.0).to(tl.float32)
        conv_acc = conv_acc + tl.where(src_tc, xp * w[None, :], 0.0)

    conv_out = _round_to_conv_dtype(conv_acc, w_ty)
    out = (x0 + conv_out) * inv_scale
    tl.store(out_ptr + b * stride_o_b + t_safe[:, None] * stride_o_t + c_safe[None, :], out, mask=tc_mask)


@triton.jit(
    do_not_specialize=[
        "T",
        "stride_x_b",
        "stride_x_t",
        "stride_g_b",
        "stride_g_t",
        "stride_dx_b",
        "stride_dx_t",
        "stride_pos_b",
        "stride_mask_b",
    ]
)
def _static_short_conv_bwd_kernel(
    x_ptr,
    w_ptr,
    pos_ptr,
    mask_ptr,
    dout_ptr,
    dx_ptr,
    dw_partial_ptr,
    db_partial_ptr,
    T,
    C,
    n_t_blocks,
    stride_x_b,
    stride_x_t,
    stride_g_b,
    stride_g_t,
    stride_dx_b,
    stride_dx_t,
    stride_pos_b,
    stride_mask_b,
    inv_scale,
    HAS_MASK: tl.constexpr,
    NEEDS_DX: tl.constexpr,
    NEEDS_DW: tl.constexpr,
    NEEDS_DB: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    tb = tl.program_id(1)
    cb = tl.program_id(2)
    ts = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    cs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    t_valid = ts < T
    c_valid = cs < C
    t_safe = tl.where(t_valid, ts, 0).to(tl.int64)
    c_safe = tl.where(c_valid, cs, 0).to(tl.int64)
    tc_mask = t_valid[:, None] & c_valid[None, :]
    w_ty: tl.constexpr = w_ptr.dtype.element_ty

    g_base = dout_ptr + b * stride_g_b
    g0 = tl.load(g_base + t_safe[:, None] * stride_g_t + c_safe[None, :], mask=tc_mask, other=0.0).to(tl.float32)
    g0 = g0 * inv_scale
    g0_conv = _round_to_conv_dtype(g0, w_ty)

    if NEEDS_DX:
        dx_conv_acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
        if HAS_MASK:
            m_i = tl.load(mask_ptr + b * stride_mask_b + t_safe, mask=t_valid, other=0) != 0
            src_keep = t_valid & m_i
        else:
            src_keep = t_valid
        for lag in tl.static_range(K):
            dst_t = ts + lag
            dst_in_bounds = src_keep & (dst_t < T)
            dst_safe = tl.where(dst_in_bounds, dst_t, 0).to(tl.int64)
            dst_pos = tl.load(pos_ptr + b * stride_pos_b + dst_safe, mask=dst_in_bounds, other=0)
            dst_valid = dst_in_bounds & (dst_pos >= lag)
            dst_tc = dst_valid[:, None] & c_valid[None, :]
            if lag == 0:
                gd_conv = tl.where(dst_tc, g0_conv, 0.0)
            else:
                gd_raw = (
                    tl.load(g_base + dst_safe[:, None] * stride_g_t + c_safe[None, :], mask=dst_tc, other=0.0).to(
                        tl.float32
                    )
                    * inv_scale
                )
                gd_conv = _round_to_conv_dtype(gd_raw, w_ty)
            w = tl.load(w_ptr + c_safe * K + (K - 1 - lag), mask=c_valid, other=0.0).to(tl.float32)
            dx_conv_acc = dx_conv_acc + tl.where(dst_tc, gd_conv * w[None, :], 0.0)
        dx = g0 + _round_to_conv_dtype(dx_conv_acc, w_ty)
        tl.store(dx_ptr + b * stride_dx_b + t_safe[:, None] * stride_dx_t + c_safe[None, :], dx, mask=tc_mask)

    partial_row = b * n_t_blocks + tb.to(tl.int64)
    if NEEDS_DB:
        db_sum = tl.sum(tl.where(tc_mask, g0_conv, 0.0), axis=0)
        tl.store(db_partial_ptr + partial_row * C + c_safe, db_sum, mask=c_valid)

    if NEEDS_DW:
        pos = tl.load(pos_ptr + b * stride_pos_b + t_safe, mask=t_valid, other=0)
        x_base = x_ptr + b * stride_x_b
        g0_nz = g0_conv != 0.0
        for lag in tl.static_range(K):
            src_t = ts - lag
            in_doc = t_valid & (src_t >= 0) & (pos >= lag)
            src_safe = tl.where(in_doc, src_t, 0).to(tl.int64)
            if HAS_MASK:
                src_m = tl.load(mask_ptr + b * stride_mask_b + src_safe, mask=in_doc, other=0) != 0
                src_valid = in_doc & src_m
            else:
                src_valid = in_doc
            active = src_valid[:, None] & c_valid[None, :] & g0_nz
            xp_raw = tl.load(x_base + src_safe[:, None] * stride_x_t + c_safe[None, :], mask=active, other=0.0).to(
                tl.float32
            )
            xp = _round_to_conv_dtype(xp_raw, w_ty)
            dw_sum = tl.sum(tl.where(active, g0_conv * xp, 0.0), axis=0)
            tl.store(dw_partial_ptr + partial_row * (C * K) + c_safe * K + (K - 1 - lag), dw_sum, mask=c_valid)


@triton.jit(
    do_not_specialize=[
        "T",
        "stride_x_b",
        "stride_x_t",
        "stride_p_b",
        "stride_p_t",
        "stride_o_b",
        "stride_o_t",
        "stride_pos_b",
        "stride_mask_b",
    ]
)
def _dynamic_short_conv_fwd_kernel(
    x_ptr,
    dyn_ptr,
    static_ptr,
    pos_ptr,
    mask_ptr,
    out_ptr,
    T,
    stride_x_b,
    stride_x_t,
    stride_p_b,
    stride_p_t,
    stride_o_b,
    stride_o_t,
    stride_pos_b,
    stride_mask_b,
    inv_scale,
    HAS_MASK: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Dynamic short conv over one KV head per CTA. ``static_ptr`` is ``[K, HEADS * HEAD_DIM]``, ``dyn_ptr`` is
    ``[B, T, HEADS, K]`` (contiguous in the last two dims)."""
    b = tl.program_id(0).to(tl.int64)
    tb = tl.program_id(1)
    h = tl.program_id(2).to(tl.int64)
    ts = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    ds = tl.arange(0, BLOCK_D)
    t_valid = ts < T
    d_valid = ds < HEAD_DIM
    t_safe = tl.where(t_valid, ts, 0).to(tl.int64)
    d_safe = tl.where(d_valid, ds, 0).to(tl.int64)
    c_off = h * HEAD_DIM + d_safe
    C = HEADS * HEAD_DIM
    td_mask = t_valid[:, None] & d_valid[None, :]

    pos = tl.load(pos_ptr + b * stride_pos_b + t_safe, mask=t_valid, other=0)
    x_base = x_ptr + b * stride_x_b
    dyn_base = dyn_ptr + b * stride_p_b + h * K
    x0 = tl.load(x_base + t_safe[:, None] * stride_x_t + c_off[None, :], mask=td_mask, other=0.0).to(tl.float32)

    acc = x0
    for lag in tl.static_range(K):
        src_t = ts - lag
        in_doc = t_valid & (src_t >= 0) & (pos >= lag)
        src_safe = tl.where(in_doc, src_t, 0).to(tl.int64)
        if HAS_MASK:
            src_m = tl.load(mask_ptr + b * stride_mask_b + src_safe, mask=in_doc, other=0) != 0
            src_valid = in_doc & src_m
        else:
            src_valid = in_doc
        src_td = src_valid[:, None] & d_valid[None, :]
        if lag == 0:
            xp = tl.where(src_td, x0, 0.0)
        else:
            xp = tl.load(x_base + src_safe[:, None] * stride_x_t + c_off[None, :], mask=src_td, other=0.0).to(
                tl.float32
            )
        sw = tl.load(static_ptr + lag * C + c_off, mask=d_valid, other=0.0).to(tl.float32)
        dw = tl.load(dyn_base + t_safe * stride_p_t + lag, mask=src_valid, other=0.0).to(tl.float32)
        acc = acc + tl.where(src_td, xp * (sw[None, :] + dw[:, None]), 0.0)

    out = acc * inv_scale
    tl.store(out_ptr + b * stride_o_b + t_safe[:, None] * stride_o_t + c_off[None, :], out, mask=td_mask)


@triton.jit(
    do_not_specialize=[
        "T",
        "stride_x_b",
        "stride_x_t",
        "stride_p_b",
        "stride_p_t",
        "stride_g_b",
        "stride_g_t",
        "stride_dx_b",
        "stride_dx_t",
        "stride_dp_b",
        "stride_dp_t",
        "stride_pos_b",
        "stride_mask_b",
    ]
)
def _dynamic_short_conv_bwd_kernel(
    x_ptr,
    dyn_ptr,
    static_ptr,
    pos_ptr,
    mask_ptr,
    dout_ptr,
    dx_ptr,
    ddyn_ptr,
    dstatic_partial_ptr,
    T,
    n_t_blocks,
    stride_x_b,
    stride_x_t,
    stride_p_b,
    stride_p_t,
    stride_g_b,
    stride_g_t,
    stride_dx_b,
    stride_dx_t,
    stride_dp_b,
    stride_dp_t,
    stride_pos_b,
    stride_mask_b,
    inv_scale,
    HAS_MASK: tl.constexpr,
    NEEDS_DX: tl.constexpr,
    NEEDS_DDYN: tl.constexpr,
    NEEDS_DSTATIC: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    tb = tl.program_id(1)
    h = tl.program_id(2).to(tl.int64)
    ts = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    ds = tl.arange(0, BLOCK_D)
    t_valid = ts < T
    d_valid = ds < HEAD_DIM
    t_safe = tl.where(t_valid, ts, 0).to(tl.int64)
    d_safe = tl.where(d_valid, ds, 0).to(tl.int64)
    c_off = h * HEAD_DIM + d_safe
    C = HEADS * HEAD_DIM
    td_mask = t_valid[:, None] & d_valid[None, :]

    g_base = dout_ptr + b * stride_g_b
    dyn_base = dyn_ptr + b * stride_p_b + h * K
    g0 = tl.load(g_base + t_safe[:, None] * stride_g_t + c_off[None, :], mask=td_mask, other=0.0).to(tl.float32)
    g0 = g0 * inv_scale

    if NEEDS_DX:
        dx = g0
        if HAS_MASK:
            m_i = tl.load(mask_ptr + b * stride_mask_b + t_safe, mask=t_valid, other=0) != 0
            src_keep = t_valid & m_i
        else:
            src_keep = t_valid
        for lag in tl.static_range(K):
            dst_t = ts + lag
            dst_in_bounds = src_keep & (dst_t < T)
            dst_safe = tl.where(dst_in_bounds, dst_t, 0).to(tl.int64)
            dst_pos = tl.load(pos_ptr + b * stride_pos_b + dst_safe, mask=dst_in_bounds, other=0)
            dst_valid = dst_in_bounds & (dst_pos >= lag)
            dst_td = dst_valid[:, None] & d_valid[None, :]
            if lag == 0:
                gd = tl.where(dst_td, g0, 0.0)
            else:
                gd = tl.load(g_base + dst_safe[:, None] * stride_g_t + c_off[None, :], mask=dst_td, other=0.0).to(
                    tl.float32
                )
                gd = gd * inv_scale
            sw = tl.load(static_ptr + lag * C + c_off, mask=d_valid, other=0.0).to(tl.float32)
            dw = tl.load(dyn_base + dst_safe * stride_p_t + lag, mask=dst_valid, other=0.0).to(tl.float32)
            dx = dx + tl.where(dst_td, gd * (sw[None, :] + dw[:, None]), 0.0)
        tl.store(dx_ptr + b * stride_dx_b + t_safe[:, None] * stride_dx_t + c_off[None, :], dx, mask=td_mask)

    if NEEDS_DDYN or NEEDS_DSTATIC:
        pos = tl.load(pos_ptr + b * stride_pos_b + t_safe, mask=t_valid, other=0)
        x_base = x_ptr + b * stride_x_b
        ddyn_base = ddyn_ptr + b * stride_dp_b + h * K
        partial_row = b * n_t_blocks + tb.to(tl.int64)
        g0_nz = g0 != 0.0
        for lag in tl.static_range(K):
            src_t = ts - lag
            in_doc = t_valid & (src_t >= 0) & (pos >= lag)
            src_safe = tl.where(in_doc, src_t, 0).to(tl.int64)
            if HAS_MASK:
                src_m = tl.load(mask_ptr + b * stride_mask_b + src_safe, mask=in_doc, other=0) != 0
                src_valid = in_doc & src_m
            else:
                src_valid = in_doc
            active = src_valid[:, None] & d_valid[None, :] & g0_nz
            xp = tl.load(x_base + src_safe[:, None] * stride_x_t + c_off[None, :], mask=active, other=0.0).to(
                tl.float32
            )
            prod = tl.where(active, g0 * xp, 0.0)
            if NEEDS_DDYN:
                ddyn = tl.sum(prod, axis=1)
                tl.store(ddyn_base + t_safe * stride_dp_t + lag, ddyn, mask=t_valid)
            if NEEDS_DSTATIC:
                dstatic_sum = tl.sum(prod, axis=0)
                tl.store(dstatic_partial_ptr + partial_row * (K * C) + lag * C + c_off, dstatic_sum, mask=d_valid)


def _effective_static_conv_dtype(x: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    """Match PyTorch ``F.conv1d`` autocast lowering: when autocast is active on ``x``'s device and the weight is not
    float64, ``F.conv1d`` computes in the autocast dtype rather than ``weight.dtype``."""
    device_type = "cuda" if x.is_cuda else x.device.type
    if torch.is_autocast_enabled(device_type) and weight.dtype != torch.float64:
        return torch.get_autocast_dtype(device_type)
    return weight.dtype


class _FusedStaticShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        batch, seq_len, channels, kernel_size = _validate_static_inputs(x, weight, bias)
        if x.numel() > 0 and x.stride(-1) != 1:
            x = x.contiguous()
        conv_dtype = _effective_static_conv_dtype(x, weight)
        weight_c = weight.to(dtype=conv_dtype).contiguous()
        bias_c = None if bias is None else bias.to(dtype=conv_dtype).contiguous()
        pos, stride_pos_b = _normalize_positions(position_ids, batch, seq_len, x.device)
        mask_u8, has_mask, stride_mask_b = _normalize_conv_mask(conv_mask, batch, seq_len, x.device)
        out = torch.empty((batch, seq_len, channels), device=x.device, dtype=x.dtype)
        inv_scale = 1.0 / math.sqrt(kernel_size + 1)
        if batch > 0 and seq_len > 0 and channels > 0:
            block_t, block_c = 32, 64
            grid = (batch, triton.cdiv(seq_len, block_t), triton.cdiv(channels, block_c))
            _static_short_conv_fwd_kernel[grid](
                x,
                weight_c,
                bias_c if bias_c is not None else weight_c,
                pos,
                mask_u8,
                out,
                seq_len,
                channels,
                x.stride(0),
                x.stride(1),
                out.stride(0),
                out.stride(1),
                stride_pos_b,
                stride_mask_b,
                inv_scale,
                HAS_BIAS=bias_c is not None,
                HAS_MASK=has_mask,
                K=kernel_size,
                BLOCK_T=block_t,
                BLOCK_C=block_c,
            )
        ctx.save_for_backward(x, weight_c, pos, mask_u8)
        ctx.weight_dtype = weight.dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.has_mask = has_mask
        ctx.stride_pos_b = stride_pos_b
        ctx.stride_mask_b = stride_mask_b
        ctx.kernel_size = kernel_size
        ctx.inv_scale = inv_scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None
        x, weight_c, pos, mask_u8 = ctx.saved_tensors
        batch, seq_len, channels = x.shape
        kernel_size = ctx.kernel_size
        if grad_out.numel() > 0 and grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        needs_dx, needs_dw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        needs_db = ctx.has_bias and ctx.needs_input_grad[2]

        if batch == 0 or seq_len == 0 or channels == 0:
            dx = torch.empty_like(x) if needs_dx else None
            dw = torch.zeros_like(weight_c, dtype=ctx.weight_dtype) if needs_dw else None
            db = torch.zeros((channels,), device=x.device, dtype=ctx.bias_dtype) if needs_db else None
            return dx, dw, db, None, None

        dx = torch.empty_like(x) if needs_dx else None
        block_t, block_c = 32, 64
        n_t_blocks = triton.cdiv(seq_len, block_t)
        dw_partial = (
            torch.empty((batch * n_t_blocks, channels, kernel_size), device=x.device, dtype=torch.float32)
            if needs_dw
            else torch.empty((1,), device=x.device, dtype=torch.float32)
        )
        db_partial = (
            torch.empty((batch * n_t_blocks, channels), device=x.device, dtype=torch.float32)
            if needs_db
            else torch.empty((1,), device=x.device, dtype=torch.float32)
        )
        dx_buf = dx if dx is not None else x
        grid = (batch, n_t_blocks, triton.cdiv(channels, block_c))
        _static_short_conv_bwd_kernel[grid](
            x,
            weight_c,
            pos,
            mask_u8,
            grad_out,
            dx_buf,
            dw_partial,
            db_partial,
            seq_len,
            channels,
            n_t_blocks,
            x.stride(0),
            x.stride(1),
            grad_out.stride(0),
            grad_out.stride(1),
            dx_buf.stride(0),
            dx_buf.stride(1),
            ctx.stride_pos_b,
            ctx.stride_mask_b,
            ctx.inv_scale,
            HAS_MASK=ctx.has_mask,
            NEEDS_DX=needs_dx,
            NEEDS_DW=needs_dw,
            NEEDS_DB=needs_db,
            K=kernel_size,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
        )
        dw = dw_partial.sum(dim=0).to(weight_c.dtype).to(ctx.weight_dtype) if needs_dw else None
        db = db_partial.sum(dim=0).to(weight_c.dtype).to(ctx.bias_dtype) if needs_db else None
        return dx, dw, db, None, None


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dynamic_weights: torch.Tensor,
        static_weight: torch.Tensor,
        position_ids: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        batch, seq_len, channels, num_heads, head_dim, kernel_size = _validate_dynamic_inputs(
            x, dynamic_weights, static_weight
        )
        if x.numel() > 0 and x.stride(-1) != 1:
            x = x.contiguous()
        dyn_c = dynamic_weights.contiguous()
        static_c = static_weight.contiguous()
        pos, stride_pos_b = _normalize_positions(position_ids, batch, seq_len, x.device)
        mask_u8, has_mask, stride_mask_b = _normalize_conv_mask(conv_mask, batch, seq_len, x.device)
        out = torch.empty((batch, seq_len, channels), device=x.device, dtype=x.dtype)
        inv_scale = 1.0 / math.sqrt(2 * kernel_size + 1)
        if batch > 0 and seq_len > 0 and channels > 0:
            block_t = 32
            block_d = triton.next_power_of_2(head_dim)
            grid = (batch, triton.cdiv(seq_len, block_t), num_heads)
            _dynamic_short_conv_fwd_kernel[grid](
                x,
                dyn_c,
                static_c,
                pos,
                mask_u8,
                out,
                seq_len,
                x.stride(0),
                x.stride(1),
                dyn_c.stride(0),
                dyn_c.stride(1),
                out.stride(0),
                out.stride(1),
                stride_pos_b,
                stride_mask_b,
                inv_scale,
                HAS_MASK=has_mask,
                HEADS=num_heads,
                HEAD_DIM=head_dim,
                K=kernel_size,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
            )
        ctx.save_for_backward(x, dyn_c, static_c, pos, mask_u8)
        ctx.has_mask = has_mask
        ctx.stride_pos_b = stride_pos_b
        ctx.stride_mask_b = stride_mask_b
        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.kernel_size = kernel_size
        ctx.inv_scale = inv_scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None
        x, dyn_c, static_c, pos, mask_u8 = ctx.saved_tensors
        batch, seq_len, channels = x.shape
        num_heads, head_dim, kernel_size = ctx.num_heads, ctx.head_dim, ctx.kernel_size
        if grad_out.numel() > 0 and grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        needs_dx, needs_ddyn, needs_dstatic = ctx.needs_input_grad[:3]

        if batch == 0 or seq_len == 0 or channels == 0:
            dx = torch.empty_like(x) if needs_dx else None
            ddyn = torch.zeros_like(dyn_c) if needs_ddyn else None
            dstatic = torch.zeros_like(static_c) if needs_dstatic else None
            return dx, ddyn, dstatic, None, None

        dx = torch.empty_like(x) if needs_dx else None
        ddyn = torch.empty_like(dyn_c) if needs_ddyn else None
        block_t = 32
        block_d = triton.next_power_of_2(head_dim)
        n_t_blocks = triton.cdiv(seq_len, block_t)
        dstatic_partial = (
            torch.empty((batch * n_t_blocks, kernel_size, channels), device=x.device, dtype=torch.float32)
            if needs_dstatic
            else torch.empty((1,), device=x.device, dtype=torch.float32)
        )
        dx_buf = dx if dx is not None else x
        ddyn_buf = ddyn if ddyn is not None else dyn_c
        grid = (batch, n_t_blocks, num_heads)
        _dynamic_short_conv_bwd_kernel[grid](
            x,
            dyn_c,
            static_c,
            pos,
            mask_u8,
            grad_out,
            dx_buf,
            ddyn_buf,
            dstatic_partial,
            seq_len,
            n_t_blocks,
            x.stride(0),
            x.stride(1),
            dyn_c.stride(0),
            dyn_c.stride(1),
            grad_out.stride(0),
            grad_out.stride(1),
            dx_buf.stride(0),
            dx_buf.stride(1),
            ddyn_buf.stride(0),
            ddyn_buf.stride(1),
            ctx.stride_pos_b,
            ctx.stride_mask_b,
            ctx.inv_scale,
            HAS_MASK=ctx.has_mask,
            NEEDS_DX=needs_dx,
            NEEDS_DDYN=needs_ddyn,
            NEEDS_DSTATIC=needs_dstatic,
            HEADS=num_heads,
            HEAD_DIM=head_dim,
            K=kernel_size,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
        )
        dstatic = dstatic_partial.sum(dim=0).to(static_c.dtype) if needs_dstatic else None
        return dx, ddyn, dstatic, None, None


def fused_static_short_conv(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Document-isolated causal depthwise short conv with residual skip ``(conv(x) + x) / sqrt(K + 1)``.

    ``weight`` is ``[C, K]`` (lag ``l`` at index ``K - 1 - l``); ``conv_mask`` masks convolution sources only.
    Convolution inputs/outputs respect ``weight.dtype`` cast boundaries while the residual skip stays in fp32.
    """
    return _FusedStaticShortConv.apply(hidden_states, weight, bias, position_ids, conv_mask)


def fused_dynamic_short_conv(
    hidden_states: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Document-isolated dynamic causal short conv with residual skip ``(conv(x) + x) / sqrt(2K + 1)``.

    ``dynamic_weights`` is ``[B, T, H, K]``, ``static_weight`` is ``[K, C]`` (lag 0 = current token).
    """
    return _FusedDynamicShortConv.apply(hidden_states, dynamic_weights, static_weight, position_ids, conv_mask)

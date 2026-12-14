# SPDX-License-Identifier: Apache-2.0
"""Bit-packed 5-bit group-32 dense linear weights (`b5c`) with portable pure-Triton GEMV & GEMM.

Storage format (exact 5.0 bits/weight, 0.6906 GB VRAM for all Inkling-2-Mini dense + unembed):
- Disk `.numbers` holds signed int8 codes in `[-16, +15]`; `.scales` holds FP16 per 32 columns.
- In VRAM we bias each code by `+16` into `u in [0, 31]` and pack every 8 adjacent columns
  `(u0..u7)` little-endian into 5 contiguous bytes (`40` bits):
      byte0 = (u0 & 0x1F) | ((u1 & 0x07) << 5)
      byte1 = ((u1 >> 3) & 0x03) | ((u2 & 0x1F) << 2) | ((u3 & 0x01) << 7)
      byte2 = ((u3 >> 1) & 0x0F) | ((u4 & 0x0F) << 4)
      byte3 = ((u4 >> 4) & 0x01) | ((u5 & 0x1F) << 1) | ((u6 & 0x03) << 6)
      byte4 = ((u6 >> 2) & 0x07) | ((u7 & 0x1F) << 3)
- Zero NVIDIA PTX; compiles cleanly on SM80/90/100/120 and AMD ROCm (gfx1200/gfx942/gfx950).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

B5C_GROUP_SIZE: int = 32
B5C_BIAS: int = 16


def pack_b5c_int8(numbers_i8: torch.Tensor) -> torch.Tensor:
    """Pack signed int8 `[-16, +15]` tensor `[R, C]` (C % 32 == 0) into `[R, (C // 8) * 5]` uint8."""
    if numbers_i8.ndim != 2 or numbers_i8.shape[1] % B5C_GROUP_SIZE != 0:
        raise ValueError(f"Expected 2D [R, C] with C % 32 == 0, got {tuple(numbers_i8.shape)}")
    rows, cols = numbers_i8.shape
    u = (numbers_i8.to(torch.int16) + B5C_BIAS).clamp_(0, 31).to(torch.uint8).view(rows, cols // 8, 8)
    u0, u1, u2, u3, u4, u5, u6, u7 = (u[:, :, i] for i in range(8))
    b0 = u0 | ((u1 & 0x07) << 5)
    b1 = (u1 >> 3) | (u2 << 2) | ((u3 & 0x01) << 7)
    b2 = (u3 >> 1) | ((u4 & 0x0F) << 4)
    b3 = (u4 >> 4) | (u5 << 1) | ((u6 & 0x03) << 6)
    b4 = (u6 >> 2) | (u7 << 3)
    return torch.stack((b0, b1, b2, b3, b4), dim=2).reshape(rows, (cols // 8) * 5).contiguous()


def unpack_b5c_ref(packed: torch.Tensor, scales: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Exact reference unpack for parity tests: `[R, (C//8)*5] u8` + `[R, C//32] f16` -> `[R, C]`."""
    rows = packed.shape[0]
    n8 = packed.shape[1] // 5
    b = packed.view(rows, n8, 5).to(torch.int32)
    b0, b1, b2, b3, b4 = (b[:, :, i] for i in range(5))
    u0 = b0 & 0x1F
    u1 = ((b0 >> 5) & 0x07) | ((b1 & 0x03) << 3)
    u2 = (b1 >> 2) & 0x1F
    u3 = ((b1 >> 7) & 0x01) | ((b2 & 0x0F) << 1)
    u4 = ((b2 >> 4) & 0x0F) | ((b3 & 0x01) << 4)
    u5 = (b3 >> 1) & 0x1F
    u6 = ((b3 >> 6) & 0x03) | ((b4 & 0x07) << 2)
    u7 = (b4 >> 3) & 0x1F
    q = (torch.stack((u0, u1, u2, u3, u4, u5, u6, u7), dim=2).reshape(rows, n8 * 8) - B5C_BIAS).float()
    w = q.view(rows, -1, B5C_GROUP_SIZE) * scales.float().unsqueeze(-1)
    return w.reshape(rows, n8 * 8).to(dtype)


@triton.jit
def _unpack_5bit_group8(b0, b1, b2, b3, b4):
    """Unpack 5 uint8 bytes -> 8 signed float32 codes in [-16, +15]."""
    b0 = b0.to(tl.int32)
    b1 = b1.to(tl.int32)
    b2 = b2.to(tl.int32)
    b3 = b3.to(tl.int32)
    b4 = b4.to(tl.int32)
    q0 = (b0 & 0x1F) - 16
    q1 = (((b0 >> 5) & 0x07) | ((b1 & 0x03) << 3)) - 16
    q2 = ((b1 >> 2) & 0x1F) - 16
    q3 = (((b1 >> 7) & 0x01) | ((b2 & 0x0F) << 1)) - 16
    q4 = (((b2 >> 4) & 0x0F) | ((b3 & 0x01) << 4)) - 16
    q5 = ((b3 >> 1) & 0x1F) - 16
    q6 = (((b3 >> 6) & 0x03) | ((b4 & 0x07) << 2)) - 16
    q7 = ((b4 >> 3) & 0x1F) - 16
    return (
        q0.to(tl.float32), q1.to(tl.float32), q2.to(tl.float32), q3.to(tl.float32),
        q4.to(tl.float32), q5.to(tl.float32), q6.to(tl.float32), q7.to(tl.float32),
    )


@triton.jit
def _b5c_gemv_kernel(
    x_ptr,          # [M, K] bf16/f16/f32
    w_ptr,          # [N, (K // 8) * 5] uint8
    s_ptr,          # [N, K // 32] f16
    y_ptr,          # [M, N] output
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_sn,
    stride_ym,
    stride_yn,
    BLOCK_N: tl.constexpr,
    BLOCK_G8: tl.constexpr,  # number of 8-col packs per K iteration (multiple of 4 -> 32 cols/group)
):
    """Bandwidth-optimal portable Triton GEMV for low-batch decode (M <= 8)."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    g8_arange = tl.arange(0, BLOCK_G8)
    n_g8_total = K // 8
    x_row = x_ptr + pid_m * stride_xm

    for g8_base in range(0, n_g8_total, BLOCK_G8):
        g8 = g8_base + g8_arange
        g_mask = g8 < n_g8_total
        mask2d = n_mask[:, None] & g_mask[None, :]

        # Load 5 packed bytes per 8-column pack: [BLOCK_N, BLOCK_G8]
        p_base = n_offs[:, None] * stride_wn + g8[None, :] * 5
        b0 = tl.load(w_ptr + p_base + 0, mask=mask2d, other=0)
        b1 = tl.load(w_ptr + p_base + 1, mask=mask2d, other=0)
        b2 = tl.load(w_ptr + p_base + 2, mask=mask2d, other=0)
        b3 = tl.load(w_ptr + p_base + 3, mask=mask2d, other=0)
        b4 = tl.load(w_ptr + p_base + 4, mask=mask2d, other=0)
        q0, q1, q2, q3, q4, q5, q6, q7 = _unpack_5bit_group8(b0, b1, b2, b3, b4)

        # Group-32 scale: each 4 consecutive 8-col packs share one scale
        sc = tl.load(s_ptr + n_offs[:, None] * stride_sn + (g8[None, :] >> 2), mask=mask2d, other=0.0).to(tl.float32)

        # Load matching 8 activation columns: [BLOCK_G8]
        k0 = g8 * 8
        x0 = tl.load(x_row + (k0 + 0) * stride_xk, mask=g_mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_row + (k0 + 1) * stride_xk, mask=g_mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_row + (k0 + 2) * stride_xk, mask=g_mask, other=0.0).to(tl.float32)
        x3 = tl.load(x_row + (k0 + 3) * stride_xk, mask=g_mask, other=0.0).to(tl.float32)
        x4 = tl.load(x_row + (k0 + 4) * stride_xk, mask=g_mask, other=0.0).to(tl.float32)
        x5 = tl.load(x_row + (k0 + 5) * stride_xk, mask=g_mask, other=0.0).to(tl.float32)
        x6 = tl.load(x_row + (k0 + 6) * stride_xk, mask=g_mask, other=0.0).to(tl.float32)
        x7 = tl.load(x_row + (k0 + 7) * stride_xk, mask=g_mask, other=0.0).to(tl.float32)

        dot8 = (
            q0 * x0[None, :] + q1 * x1[None, :] + q2 * x2[None, :] + q3 * x3[None, :]
            + q4 * x4[None, :] + q5 * x5[None, :] + q6 * x6[None, :] + q7 * x7[None, :]
        ) * sc
        acc += tl.sum(dot8, axis=1)

    tl.store(y_ptr + pid_m * stride_ym + n_offs * stride_yn, acc.to(y_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _b5c_gemm_kernel(
    x_ptr,          # [M, K] bf16
    w_ptr,          # [N, (K // 8) * 5] uint8
    s_ptr,          # [N, K // 32] f16
    y_ptr,          # [M, N] bf16/f32
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_sn,
    stride_ym,
    stride_yn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,  # must be multiple of 32 (e.g. 32 or 64)
):
    """Tile-decode 5-bit GEMM using `tl.dot` (zero full-matrix BF16 materialization in HBM)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_sub = tl.arange(0, BLOCK_K)
    g8_in_tile = k_sub // 8
    lane_in_8 = k_sub % 8

    for k_base in range(0, K, BLOCK_K):
        k_offs = k_base + k_sub
        k_mask = k_offs < K
        x_tile = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)

        # Decode 5-bit weights per column directly into [BLOCK_K, BLOCK_N] BF16 tile
        g8_abs = (k_base // 8) + g8_in_tile
        p_base = n_offs[None, :] * stride_wn + g8_abs[:, None] * 5
        w_mask = k_mask[:, None] & n_mask[None, :]

        # Compute exact bit offset in [0..35] within the 5-byte pack for each lane in 0..7
        bit_off = lane_in_8 * 5
        byte_lo = bit_off // 8
        shift = bit_off % 8
        lo = tl.load(w_ptr + p_base + byte_lo[:, None], mask=w_mask, other=0).to(tl.int32)
        hi = tl.load(w_ptr + p_base + tl.minimum(byte_lo + 1, 4)[:, None], mask=w_mask, other=0).to(tl.int32)
        raw5 = (((lo | (hi << 8)) >> shift[:, None]) & 0x1F) - 16

        sc = tl.load(
            s_ptr + n_offs[None, :] * stride_sn + (k_offs[:, None] // 32),
            mask=w_mask,
            other=0.0,
        ).to(tl.float32)
        w_tile = (raw5.to(tl.float32) * sc).to(tl.bfloat16)
        acc = tl.dot(x_tile, w_tile, acc)

    tl.store(
        y_ptr + m_offs[:, None] * stride_ym + n_offs[None, :] * stride_yn,
        acc.to(y_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def b5c_linear(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute `x @ dequant(packed, scales).T` directly from 5-bit packed VRAM weights."""
    orig_shape = x.shape
    K = orig_shape[-1]
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]
    N = packed.shape[0]
    y_dtype = x.dtype if out_dtype is None else out_dtype
    y = torch.empty((M, N), dtype=y_dtype, device=x.device)

    if M <= 8:
        block_n = 32
        block_g8 = 16  # 128 cols = 4 scale groups per loop step
        grid = (triton.cdiv(N, block_n), M)
        _b5c_gemv_kernel[grid](
            x2, packed, scales, y,
            M, N, K,
            x2.stride(0), x2.stride(1),
            packed.stride(0), scales.stride(0),
            y.stride(0), y.stride(1),
            BLOCK_N=block_n, BLOCK_G8=block_g8,
            num_warps=4,
        )
    else:
        block_m = 32 if M <= 64 else 64
        block_n = 64
        block_k = 32
        grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
        _b5c_gemm_kernel[grid](
            x2, packed, scales, y,
            M, N, K,
            x2.stride(0), x2.stride(1),
            packed.stride(0), scales.stride(0),
            y.stride(0), y.stride(1),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
            num_warps=4,
        )
    return y.reshape(*orig_shape[:-1], N)

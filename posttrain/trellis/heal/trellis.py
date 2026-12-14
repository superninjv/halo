# SPDX-License-Identifier: FSL-1.1-ALv2
"""Box 12 Trellis-coded (STATE_BITS=8, b in {2,3,4,5}) and Block-6 dense student modules.

Implements PV-Trellis STE healing directly on our packed Box 12 format (`fit-v996-kkt` /
`fit-v915-kkt` + `dense.fit-attn-b6-out-b6.safetensors`):
- Exact zero-mismatch forward parity (`max_abs_err == 0.0`) against `cut/trellis.py` and
  `cut/fit_dense.py` (including NeMo's `.mT` transposed interleaved gate/up layout).
- Scale-normalized latent shadow weights `u_lat = W_lat / scale` with empirically calibrated
  bit-width LR multipliers (`BIT_LR_MULTIPLIERS`) so all 6,144 experts share uniform flip
  dynamics regardless of `gate-up` (0.0208) vs `down` (0.0295) scale or bit width (2..5).
- Custom `_TrellisDequantSTE` autograd function with zero extra saved activation buffers and
  a 128-way L2-privatized Triton CUDA histogram backward for `grad_table` (with exact
  `torch.bincount` CPU fallback).
- Periodic Fisher-weighted Viterbi re-snapping (Triton `cut/vllm_kernels.py:trellis_viterbi_block`
  on CUDA, pure PyTorch fallback on CPU) guarded by a strict per-row monotonic acceptance test
  (`row_err_new < row_err_old`) that eliminates `ERROR_BINS` discretization artifacts on 5-bit
  experts and guarantees 0 spurious flips at step 0.
- Exact EP-gather export back into `layerL.{gate-up,down}.fit-{TAG}.b{B}.safetensors` and
  `trellis-table-{2..5}bit.safetensors` with stamped `table_sha256` metadata.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import math
import os
import threading
from pathlib import Path
from typing import Iterable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from cut import trellis as cut_trellis

logger = logging.getLogger(__name__)

BIT_WIDTHS: tuple[int, ...] = (2, 3, 4, 5)
STATE_BITS: int = cut_trellis.STATE_BITS  # 8 -> 256 states, 512 windows
UNPACK_SHIFTS: tuple[int, ...] = cut_trellis._UNPACK_SHIFTS  # (7, 6, 5, 4, 3, 2, 1, 0)

# Measured bit-width normalized half-step ratios on real trellis-table-{2..5}bit.safetensors:
# b2: 0.2292, b3: 0.1233, b4: 0.0454, b5: 0.0207. Scaling latent LR by these gives identical
# flip horizons across all bit widths and layers.
BIT_LR_MULTIPLIERS: dict[int, float] = {2: 1.0, 3: 0.54, 4: 0.20, 5: 0.09}
# Exact power-of-2 gain (+6 exponent shift, zero mantissa rounding) when decoding unscaled
# Trellis LUT entries u_q in [-4.5, +4.5] directly into FP8 E4M3FN [-448, +448] normal range!
TRELLIS_FP8_GAIN: float = 64.0
TRELLIS_FP8_INV_GAIN: float = 1.0 / 64.0

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAVE_TRITON = False


# ========================================================================================
# 1. Triton L2-Privatized Histogram & Coarsened Direct-Slot STE Backward (CUDA)
# ========================================================================================

if _HAVE_TRITON:

    @triton.jit
    def _trellis_grad_table_scatter_kernel(
        z_ptr,
        g_ptr,
        partials_ptr,
        n_elements,
        table_size,
        NUM_PARTS: tl.constexpr,
        ITEMS_PER_PROG: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Accumulate grad_table into NUM_PARTS L2-resident partitions (relaxed L2 atomics).

        z_ptr: int16 [n_elements] flat LUT index in [0, table_size)
        g_ptr: fp32 [n_elements] scaled weight gradient (grad_w * scale)
        partials_ptr: fp32 [NUM_PARTS, table_size], zero-initialized
        """
        pid = tl.program_id(0).to(tl.int64)
        part_id = pid % NUM_PARTS
        part_base = partials_ptr + part_id * table_size
        start = pid * ITEMS_PER_PROG
        for offset in range(0, ITEMS_PER_PROG, BLOCK_N):
            offs = start + offset + tl.arange(0, BLOCK_N).to(tl.int64)
            mask = offs < n_elements
            z = tl.load(z_ptr + offs, mask=mask, other=0).to(tl.int64)
            g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.atomic_add(part_base + z, g, mask=mask, sem="relaxed")


    @triton.jit
    def _trellis_ste_backward_fused_kernel(
        grad_w_ptr,
        z_ptr,
        table_ptr,
        scale_ptr,
        u_lat_ptr,
        clip_max_ptr,
        slots_ptr,
        grad_scale_ptr,
        partials_ptr,
        grad_u_lat_ptr,
        elems_per_exp,
        table_size,
        num_experts,
        NUM_PARTS: tl.constexpr,
        ITEMS_PER_PROG: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NEED_SCALE: tl.constexpr,
        NEED_TABLE: tl.constexpr,
        NEED_U_LAT: tl.constexpr,
        USE_SLOTS: tl.constexpr,
    ):
        """Single-pass fused Trellis STE backward on CUDA (2D grid: (E_b, progs_per_exp)).

        Computes exact grad_scale, L2-privatized grad_table scatter, and clipped STE grad_u_lat
        in ONE read of (grad_w, z_int16, u_lat) with zero intermediate FP32 buffers.
        When `USE_SLOTS=True`, reads `grad_w` directly at `slots_ptr[exp_id]` (zero `index_select`).
        """
        exp_id = tl.program_id(0).to(tl.int64)
        p_in_exp = tl.program_id(1).to(tl.int64)
        exp_base = exp_id * elems_per_exp
        if USE_SLOTS:
            dst_exp = tl.load(slots_ptr + exp_id).to(tl.int64)
            gw_exp_base = dst_exp * elems_per_exp
        else:
            gw_exp_base = exp_base
        local_start = p_in_exp * ITEMS_PER_PROG

        s = tl.load(scale_ptr + exp_id).to(tl.float32)
        if NEED_U_LAT:
            clip_max = tl.load(clip_max_ptr).to(tl.float32)
        if NEED_TABLE:
            part_id = (p_in_exp * num_experts + exp_id) % NUM_PARTS
            part_base = partials_ptr + part_id * table_size
        if NEED_SCALE:
            scale_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for offset in range(0, ITEMS_PER_PROG, BLOCK_N):
            local_offs = local_start + offset + tl.arange(0, BLOCK_N).to(tl.int64)
            mask = local_offs < elems_per_exp
            offs = exp_base + local_offs
            gw_offs = gw_exp_base + local_offs
            g = tl.load(grad_w_ptr + gw_offs, mask=mask, other=0.0).to(tl.float32)

            if NEED_SCALE or NEED_TABLE:
                z = tl.load(z_ptr + offs, mask=mask, other=0).to(tl.int64)
            if NEED_SCALE:
                u_q = tl.load(table_ptr + z, mask=mask, other=0.0).to(tl.float32)
                scale_acc += g * u_q
            if NEED_TABLE or NEED_U_LAT:
                gs = g * s
                if NEED_TABLE:
                    tl.atomic_add(part_base + z, gs, mask=mask, sem="relaxed")
                if NEED_U_LAT:
                    u = tl.load(u_lat_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    gu = tl.where(tl.abs(u) <= clip_max, gs, 0.0)
                    tl.store(grad_u_lat_ptr + offs, gu.to(grad_u_lat_ptr.dtype.element_ty), mask=mask)

        if NEED_SCALE:
            tl.atomic_add(grad_scale_ptr + exp_id, tl.sum(scale_acc, axis=0), sem="relaxed")

    @triton.jit
    def _trellis_ste_backward_planes_kernel(
        grad_w_ptr,
        start_ptr,
        p0_ptr,
        p1_ptr,
        p2_ptr,
        p3_ptr,
        p4_ptr,
        table_ptr,
        scale_ptr,
        slots_ptr,
        grad_scale_ptr,
        partials_ptr,
        grad_accum_ptr,
        rows_per_exp,
        c_bytes,
        columns,
        table_size,
        num_experts,
        BITS: tl.constexpr,
        NUM_PARTS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_B: tl.constexpr,
        NEED_SCALE: tl.constexpr,
        NEED_TABLE: tl.constexpr,
        NEED_ACCUM: tl.constexpr,
        ACCUM_OVERWRITE: tl.constexpr,
        USE_SLOTS: tl.constexpr,
    ):
        """Coarsened single-pass fused Trellis STE backward directly from packed uint8 bit-planes.

        2D grid `(e_total, cdiv(rows_per_exp, ROWS_PER_CTA))` processes `ROWS_PER_CTA` full rows per
        CTA (~80x fewer CTAs and ~80x fewer `grad_scale` atomics), reads `grad_w` directly via
        `slots_ptr` when `USE_SLOTS=True` (zero `index_select` copy), and accumulates `grad_table`
        with relaxed L2-resident partitioned atomics.
        """
        exp_id = tl.program_id(0).to(tl.int64)
        row_tile = tl.program_id(1)
        row_tile_i64 = row_tile.to(tl.int64)

        if USE_SLOTS:
            dst_exp = tl.load(slots_ptr + exp_id).to(tl.int64)
        else:
            dst_exp = exp_id

        if NEED_TABLE or NEED_ACCUM:
            s = tl.load(scale_ptr + exp_id).to(tl.float32)

        exp_row_base = exp_id * rows_per_exp
        dst_row_base = dst_exp * rows_per_exp

        bit_idx = tl.arange(0, 8)
        bit_idx_i64 = bit_idx.to(tl.int64)
        shifts = (7 - bit_idx).to(tl.int32)
        b_range = tl.arange(0, BLOCK_B)

        if NEED_TABLE:
            part_id = (row_tile_i64 * num_experts + exp_id) % NUM_PARTS
            part_base = partials_ptr + part_id * table_size

        if NEED_SCALE:
            scale_acc = tl.zeros((BLOCK_B, 8), dtype=tl.float32)

        row_start = row_tile * ROWS_PER_CTA
        row_end = tl.minimum(row_start + ROWS_PER_CTA, rows_per_exp)

        for r_in_exp in range(row_start, row_end):
            row_id = exp_row_base + r_in_exp
            dst_row = dst_row_base + r_in_exp
            row_b_base = row_id * c_bytes
            row_elem_base = row_id * columns
            dst_elem_base = dst_row * columns

            if NEED_SCALE or NEED_TABLE:
                start_b = tl.load(start_ptr + row_id).to(tl.int32)

            for b0 in range(0, c_bytes, BLOCK_B):
                b_offs = (b0 + b_range).to(tl.int64)
                b_mask = b_offs < c_bytes

                col_offs = b_offs[:, None] * 8 + bit_idx_i64[None, :]
                c_mask = b_mask[:, None] & (col_offs < columns)

                gw_offs = dst_elem_base + col_offs
                g = tl.load(grad_w_ptr + gw_offs, mask=c_mask, other=0.0).to(tl.float32)

                if NEED_SCALE or NEED_TABLE:
                    p_offs = row_b_base + b_offs
                    cur = tl.load(p0_ptr + p_offs, mask=b_mask, other=0).to(tl.int32)
                    prev_idx = tl.maximum(b_offs - 1, 0)
                    prev_load = tl.load(
                        p0_ptr + row_b_base + prev_idx,
                        mask=b_mask & (b_offs > 0),
                        other=0,
                    ).to(tl.int32)
                    prev = tl.where(b_offs == 0, start_b, prev_load)
                    pair = (prev << 8) | cur

                    win = (pair[:, None] >> shifts[None, :]) & 0x1FF
                    z = win << (BITS - 1)
                    if BITS >= 2:
                        c1 = (tl.load(p1_ptr + p_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                        z = z | c1
                    if BITS >= 3:
                        c2 = (tl.load(p2_ptr + p_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                        z = z | (c2 << 1)
                    if BITS >= 4:
                        c3 = (tl.load(p3_ptr + p_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                        z = z | (c3 << 2)
                    if BITS >= 5:
                        c4 = (tl.load(p4_ptr + p_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                        z = z | (c4 << 3)
                    z_i64 = z.to(tl.int64)

                if NEED_SCALE:
                    u_q = tl.load(table_ptr + z_i64, mask=c_mask, other=0.0).to(tl.float32)
                    scale_acc += g * u_q

                if NEED_TABLE or NEED_ACCUM:
                    gs = g * s
                    if NEED_TABLE:
                        tl.atomic_add(part_base + z_i64, gs, mask=c_mask, sem="relaxed")
                    if NEED_ACCUM:
                        acc_offs = row_elem_base + col_offs
                        if ACCUM_OVERWRITE:
                            tl.store(
                                grad_accum_ptr + acc_offs,
                                gs.to(grad_accum_ptr.dtype.element_ty),
                                mask=c_mask,
                            )
                        else:
                            prev_a = tl.load(grad_accum_ptr + acc_offs, mask=c_mask, other=0.0).to(tl.float32)
                            tl.store(
                                grad_accum_ptr + acc_offs,
                                (prev_a + gs).to(grad_accum_ptr.dtype.element_ty),
                                mask=c_mask,
                            )

        if NEED_SCALE:
            tl.atomic_add(grad_scale_ptr + exp_id, tl.sum(scale_acc), sem="relaxed")


    @triton.jit
    def _trellis_unpack_flat_z_kernel(
        start_ptr,
        p0_ptr,
        p1_ptr,
        p2_ptr,
        p3_ptr,
        p4_ptr,
        z_ptr,
        c_bytes,
        columns,
        BITS: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """Unpack packed uint8 planes [N_rows, C/8] -> int16 flat LUT index [N_rows, C] with 0 temps."""
        row_id = tl.program_id(0).to(tl.int64)
        b_tile = tl.program_id(1).to(tl.int64)
        b_offs = b_tile * BLOCK_B + tl.arange(0, BLOCK_B).to(tl.int64)
        b_mask = b_offs < c_bytes
        row_b_base = row_id * c_bytes

        cur = tl.load(p0_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)
        prev_idx = tl.maximum(b_offs - 1, 0)
        prev_load = tl.load(p0_ptr + row_b_base + prev_idx, mask=b_mask & (b_offs > 0), other=0).to(tl.int32)
        start_b = tl.load(start_ptr + row_id).to(tl.int32)
        prev = tl.where(b_offs == 0, start_b, prev_load)
        pair = (prev << 8) | cur

        bit_idx = tl.arange(0, 8)
        shifts = (7 - bit_idx).to(tl.int32)
        win = (pair[:, None] >> shifts[None, :]) & 0x1FF
        z = win << (BITS - 1)
        if BITS >= 2:
            c1 = (tl.load(p1_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
            z = z | c1
        if BITS >= 3:
            c2 = (tl.load(p2_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
            z = z | (c2 << 1)
        if BITS >= 4:
            c3 = (tl.load(p3_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
            z = z | (c3 << 2)
        if BITS >= 5:
            c4 = (tl.load(p4_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
            z = z | (c4 << 3)

        col_offs = b_offs[:, None] * 8 + bit_idx[None, :].to(tl.int64)
        c_mask = b_mask[:, None] & (col_offs < columns)
        tl.store(z_ptr + row_id * columns + col_offs, z.to(tl.int16), mask=c_mask)

    @triton.jit
    def _trellis_decode_fused_kernel(
        start_ptr,
        p0_ptr,
        p1_ptr,
        p2_ptr,
        p3_ptr,
        p4_ptr,
        table_ptr,
        scale_ptr,
        slots_ptr,
        w_out_ptr,
        rows_per_exp,
        c_bytes,
        columns,
        BITS: tl.constexpr,
        USE_SLOTS: tl.constexpr,
        BLOCK_B: tl.constexpr,
        UNSCALED_FP8: tl.constexpr = False,
        EXACT_COLS: tl.constexpr = False,
    ):
        """Fused unpack + LUT + per-expert scale -> out_dtype directly (0 temporary buffers).
        When `UNSCALED_FP8=True`, stores `clamp(u_q * 64.0, -448, 448)` directly to `float8_e4m3fn`
        (HALF the output bytes, zero amax scan; per-expert `scale / 64.0` applied in FP8 GEMM epilogue!)."""
        row_id = tl.program_id(0).to(tl.int64)
        b_tile = tl.program_id(1)
        b_offs_i32 = b_tile * BLOCK_B + tl.arange(0, BLOCK_B)
        b_offs = b_offs_i32.to(tl.int64)
        row_b_base = row_id * c_bytes

        if EXACT_COLS:
            cur = tl.load(p0_ptr + row_b_base + b_offs).to(tl.int32)
            prev_idx = tl.maximum(b_offs_i32 - 1, 0).to(tl.int64)
            prev_load = tl.load(p0_ptr + row_b_base + prev_idx, mask=b_offs_i32 > 0, other=0).to(tl.int32)
        else:
            b_mask = b_offs_i32 < c_bytes
            cur = tl.load(p0_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)
            prev_idx = tl.maximum(b_offs_i32 - 1, 0).to(tl.int64)
            prev_load = tl.load(p0_ptr + row_b_base + prev_idx, mask=b_mask & (b_offs_i32 > 0), other=0).to(tl.int32)
        start_b = tl.load(start_ptr + row_id).to(tl.int32)
        prev = tl.where(b_offs_i32 == 0, start_b, prev_load)
        pair = (prev << 8) | cur

        bit_idx = tl.arange(0, 8)
        shifts = (7 - bit_idx).to(tl.int32)
        win = (pair[:, None] >> shifts[None, :]) & 0x1FF
        z = win << (BITS - 1)
        if EXACT_COLS:
            if BITS >= 2:
                c1 = (tl.load(p1_ptr + row_b_base + b_offs).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                z = z | c1
            if BITS >= 3:
                c2 = (tl.load(p2_ptr + row_b_base + b_offs).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                z = z | (c2 << 1)
            if BITS >= 4:
                c3 = (tl.load(p3_ptr + row_b_base + b_offs).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                z = z | (c3 << 2)
            if BITS >= 5:
                c4 = (tl.load(p4_ptr + row_b_base + b_offs).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                z = z | (c4 << 3)
            u_q = tl.load(table_ptr + z).to(tl.float32)
        else:
            b_mask = b_offs_i32 < c_bytes
            if BITS >= 2:
                c1 = (tl.load(p1_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                z = z | c1
            if BITS >= 3:
                c2 = (tl.load(p2_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                z = z | (c2 << 1)
            if BITS >= 4:
                c3 = (tl.load(p3_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                z = z | (c3 << 2)
            if BITS >= 5:
                c4 = (tl.load(p4_ptr + row_b_base + b_offs, mask=b_mask, other=0).to(tl.int32)[:, None] >> shifts[None, :]) & 1
                z = z | (c4 << 3)
            col_offs_check = b_offs_i32[:, None] * 8 + bit_idx[None, :]
            c_mask = b_mask[:, None] & (col_offs_check < columns)
            u_q = tl.load(table_ptr + z, mask=c_mask, other=0.0).to(tl.float32)

        exp_id = row_id // rows_per_exp
        r_in_exp = row_id - exp_id * rows_per_exp
        if UNSCALED_FP8:
            w = tl.minimum(tl.maximum(u_q * 64.0, -448.0), 448.0)
        else:
            s = tl.load(scale_ptr + exp_id).to(tl.float32)
            w = u_q * s

        if USE_SLOTS:
            dst_exp = tl.load(slots_ptr + exp_id).to(tl.int64)
        else:
            dst_exp = exp_id
        dst_row = dst_exp * rows_per_exp + r_in_exp
        col_offs = (b_offs_i32[:, None] * 8 + bit_idx[None, :]).to(tl.int64)
        if EXACT_COLS:
            tl.store(w_out_ptr + dst_row * columns + col_offs, w.to(w_out_ptr.dtype.element_ty))
        else:
            c_mask = (b_offs_i32[:, None] < c_bytes) & (col_offs < columns)
            tl.store(w_out_ptr + dst_row * columns + col_offs, w.to(w_out_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _trellis_lut_scale_kernel(
        z_ptr,
        table_ptr,
        scale_ptr,
        slots_ptr,
        w_out_ptr,
        elems_per_exp,
        n_elements,
        USE_SLOTS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        UNSCALED_FP8: tl.constexpr = False,
    ):
        """Fused cached-z LUT + scale -> out_dtype directly (0 temporary buffers)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elements
        z = tl.load(z_ptr + offs, mask=mask, other=0).to(tl.int32)
        u_q = tl.load(table_ptr + z, mask=mask, other=0.0).to(tl.float32)
        exp_id = offs // elems_per_exp
        if UNSCALED_FP8:
            w = tl.minimum(tl.maximum(u_q * 64.0, -448.0), 448.0)
        else:
            s = tl.load(scale_ptr + exp_id, mask=mask, other=0.0).to(tl.float32)
            w = u_q * s
        if USE_SLOTS:
            rem = offs - exp_id * elems_per_exp
            dst_exp = tl.load(slots_ptr + exp_id, mask=mask, other=0).to(tl.int64)
            dst_offs = dst_exp * elems_per_exp + rem
        else:
            dst_offs = offs
        tl.store(w_out_ptr + dst_offs, w.to(w_out_ptr.dtype.element_ty), mask=mask)


def _decode_from_planes(
    start_state: torch.Tensor,
    planes: list[torch.Tensor],
    flat_table: torch.Tensor,
    scale: torch.Tensor,
    columns: int,
    out_dtype: torch.dtype,
    *,
    w_out: torch.Tensor | None = None,
    local_slots: torch.Tensor | None = None,
    unscaled_fp8: bool = False,
) -> torch.Tensor:
    """Fused decode from packed uint8 planes -> [E_b, R, C] (or scatter into w_out[local_slots])."""
    e_b, rows = start_state.shape
    bits = len(planes)
    if w_out is None:
        w_out = torch.empty((e_b, rows, columns), dtype=out_dtype, device=start_state.device)
        use_slots = False
        slots_arg = start_state  # dummy valid ptr when USE_SLOTS=False
    else:
        assert local_slots is not None
        use_slots = True
        slots_arg = local_slots.contiguous()

    if _HAVE_TRITON and start_state.is_cuda and STATE_BITS == 8 and bits in (2, 3, 4, 5):
        st_c = start_state.contiguous()
        pls_c = [p.contiguous() for p in planes]
        p_args = [pls_c[i] if i < bits else pls_c[0] for i in range(5)]
        c_bytes = pls_c[0].shape[-1]
        tbl_c = flat_table.float().contiguous()
        sc_c = scale.float().contiguous()
        n_rows = e_b * rows
        env_bb = os.environ.get("INKLING_TRELLIS_DECODE_BLOCK_B", "").strip()
        env_nw = os.environ.get("INKLING_TRELLIS_DECODE_WARPS", "").strip()
        if env_bb:
            block_b = int(env_bb)
        else:
            # 16 bytes = 128 cols divides BOTH 2304 (18x) and 1152 (9x) evenly (0% tail waste, 256B coalesced store!).
            block_b = 16 if (c_bytes % 16 == 0) else 64
        num_warps = int(env_nw) if env_nw else (2 if block_b <= 16 else 4)
        exact_cols = bool(columns == c_bytes * 8 and (c_bytes % block_b == 0))
        grid = (n_rows, (c_bytes + block_b - 1) // block_b)
        _trellis_decode_fused_kernel[grid](
            st_c,
            p_args[0],
            p_args[1],
            p_args[2],
            p_args[3],
            p_args[4],
            tbl_c,
            sc_c,
            slots_arg,
            w_out,
            rows,
            c_bytes,
            columns,
            BITS=bits,
            USE_SLOTS=use_slots,
            BLOCK_B=block_b,
            UNSCALED_FP8=unscaled_fp8,
            EXACT_COLS=exact_cols,
            num_warps=num_warps,
        )
        return w_out

    z = unpack_planes_to_flat_index(start_state, planes, columns)
    if unscaled_fp8:
        w = (flat_table.float()[z.to(torch.int32)] * TRELLIS_FP8_GAIN).clamp(-448.0, 448.0).to(out_dtype)
    else:
        w = (flat_table.float()[z.to(torch.int32)] * scale.float()[:, None, None]).to(out_dtype)
    if use_slots:
        if out_dtype == torch.float8_e4m3fn:
            w_out.view(torch.uint8).index_copy_(0, local_slots, w.view(torch.uint8))
        else:
            w_out.index_copy_(0, local_slots, w)
        return w_out
    return w


def _decode_from_z(
    z_int16: torch.Tensor,
    flat_table: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    w_out: torch.Tensor | None = None,
    local_slots: torch.Tensor | None = None,
    unscaled_fp8: bool = False,
) -> torch.Tensor:
    """Fused decode from cached z_int16 -> [E_b, R, C] (or scatter into w_out[local_slots])."""
    e_b, rows, columns = z_int16.shape
    if w_out is None:
        w_out = torch.empty((e_b, rows, columns), dtype=out_dtype, device=z_int16.device)
        use_slots = False
        slots_arg = z_int16  # dummy valid ptr when USE_SLOTS=False
    else:
        assert local_slots is not None
        use_slots = True
        slots_arg = local_slots.contiguous()

    if _HAVE_TRITON and z_int16.is_cuda:
        z_c = z_int16.contiguous()
        tbl_c = flat_table.float().contiguous()
        sc_c = scale.float().contiguous()
        n_elements = z_c.numel()
        block_n = 1024
        grid = ((n_elements + block_n - 1) // block_n,)
        _trellis_lut_scale_kernel[grid](
            z_c,
            tbl_c,
            sc_c,
            slots_arg,
            w_out,
            rows * columns,
            n_elements,
            USE_SLOTS=use_slots,
            BLOCK_N=block_n,
            UNSCALED_FP8=unscaled_fp8,
            num_warps=4,
        )
        return w_out

    if unscaled_fp8:
        w = (flat_table.float()[z_int16.to(torch.int32)] * TRELLIS_FP8_GAIN).clamp(-448.0, 448.0).to(out_dtype)
    else:
        w = (flat_table.float()[z_int16.to(torch.int32)] * scale.float()[:, None, None]).to(out_dtype)
    if use_slots:
        if out_dtype == torch.float8_e4m3fn:
            w_out.view(torch.uint8).index_copy_(0, local_slots, w.view(torch.uint8))
        else:
            w_out.index_copy_(0, local_slots, w)
        return w_out
    return w


_GRAD_TABLE_SCRATCH: dict[tuple[str, int], torch.Tensor] = {}


def _choose_grad_table_num_parts(table_size: int) -> int:
    """Size L2-privatized `grad_table` partials to <=2 MB for b=2..3 (<=8 MB max, >=256 shards)."""
    return min(512, max(256, (512 * 1024) // max(1, int(table_size))))


def _get_grad_table_partials_buf(device: torch.device, num_parts: int, table_size: int) -> torch.Tensor:
    """Return a zeroed reusable `[num_parts, table_size]` FP32 L2-shard scratch view (<=8 MB/device)."""
    need = int(num_parts) * int(table_size)
    key = (device.type, -1 if device.index is None else int(device.index))
    buf = _GRAD_TABLE_SCRATCH.get(key)
    if buf is None or buf.numel() < need:
        cap = max(need, 2 * 1024 * 1024)  # 8 MB max shared across b=2,3,4,5
        buf = torch.empty((cap,), dtype=torch.float32, device=device)
        _GRAD_TABLE_SCRATCH[key] = buf
    view = buf[:need].view(int(num_parts), int(table_size))
    view.zero_()
    return view


def _scatter_grad_table(z_int16: torch.Tensor, g_scaled_fp32: torch.Tensor, table_size: int) -> torch.Tensor:
    """Exact sum of g_scaled_fp32 grouped by z_int16 in [0, table_size)."""
    z_flat = z_int16.reshape(-1)
    g_flat = g_scaled_fp32.reshape(-1)
    if _HAVE_TRITON and z_flat.is_cuda and z_flat.numel() >= 65536:
        z_c = z_flat.contiguous()
        g_c = g_flat.float().contiguous()
        n_elements = z_c.numel()
        num_parts = _choose_grad_table_num_parts(table_size)
        block_n = 1024
        items_per_prog = 8192
        grid = ((n_elements + items_per_prog - 1) // items_per_prog,)
        partials = _get_grad_table_partials_buf(z_c.device, num_parts, table_size)
        _trellis_grad_table_scatter_kernel[grid](
            z_c,
            g_c,
            partials,
            n_elements,
            table_size,
            NUM_PARTS=num_parts,
            ITEMS_PER_PROG=items_per_prog,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return partials.sum(dim=0)
    return torch.bincount(z_flat.to(torch.int32), weights=g_flat.float(), minlength=table_size).float()


# ========================================================================================
# 1b. CTA-Local Shared-Memory Exact-FP32 Histogram STE Backward (NVRTC / HIPRTC)
# ========================================================================================
# Every Box 12 table (STATE_BITS=8, b in {2,3,4,5}) has table_size in {1024,2048,4096,8192}
# floats = {4, 8, 16, 32} KB — comfortably <= 48 KB SMEM / 64 KB LDS across SM80/SM90/SM100/
# SM120/ROCm! Accumulating `grad_table` in CTA-local FP32 shared memory cuts global L2 atomics
# by ~500-1500x (eliminating the ~14.7 ms/visit SM80 L2 atomic bottleneck) while preserving
# 100% exact FP32 accumulation (zero BF16 rounding, zero scratch VRAM).

_SMEM_BLOCK_THREADS: int = 256

_SMEM_BWD_COMMON_SRC: str = r"""
typedef unsigned char      u8;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef unsigned long long u64;
typedef long long          i64;

struct alignas(16) u32x4 {
    u32 v[4];
};

struct alignas(16) f32x4 {
    float v[4];
};

__device__ __forceinline__ float u32_as_f32(u32 u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    union { u32 i; float f; } x;
    x.i = u;
    return x.f;
#endif
}

__device__ __forceinline__ u32 f32_as_u32(float f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    union { u32 i; float f; } x;
    x.f = f;
    return x.i;
#endif
}

__device__ __forceinline__ float bf16_to_f32(u16 h) {
    return u32_as_f32(((u32)h) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16(float f) {
    u32 u = f32_as_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (u16)((u >> 16) | 0x0040u);
    }
    u32 rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (u16)((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float f32_abs(float f) {
    return u32_as_f32(f32_as_u32(f) & 0x7FFFFFFFu);
}
"""

_SMEM_BWD_PLANES_BODY_SRC: str = r"""
extern "C" __global__ void trellis_ste_bwd_planes_smem(
    const void*  __restrict__ grad_w_raw,
    const u8*    __restrict__ start_ptr,
    const u8*    __restrict__ p0_ptr,
    const u8*    __restrict__ p1_ptr,
    const u8*    __restrict__ p2_ptr,
    const u8*    __restrict__ p3_ptr,
    const u8*    __restrict__ p4_ptr,
    const float* __restrict__ table_ptr,
    const float* __restrict__ scale_ptr,
    const void*  __restrict__ u_lat_raw,
    const float* __restrict__ clip_max_ptr,
    const i64*   __restrict__ slots_ptr,
    float*       __restrict__ grad_scale_ptr,
    float*       __restrict__ grad_table_ptr,
    void*        __restrict__ grad_accum_raw,
    void*        __restrict__ grad_u_lat_raw,
    i64 rows_per_exp,
    i64 c_bytes,
    i64 columns,
    i64 rows_per_cta
) {
    const int tid = (int)threadIdx.x;
    const i64 exp_id = (i64)blockIdx.x;
    const i64 row_tile = (i64)blockIdx.y;
    const i64 row_start = row_tile * rows_per_cta;
    const i64 row_end = (row_start + rows_per_cta < rows_per_exp) ? (row_start + rows_per_cta) : rows_per_exp;
    if (row_start >= row_end) {
        return;
    }

#if NEED_TABLE || NEED_SCALE
    extern __shared__ float smem[];
#endif

#if NEED_TABLE
    for (int i = tid; i < TABLE_SIZE; i += BLOCK_THREADS) {
        smem[i] = 0.0f;
    }
    __syncthreads();
#endif

#if USE_SLOTS
    const i64 dst_exp = slots_ptr[exp_id];
#else
    const i64 dst_exp = exp_id;
#endif

#if NEED_TABLE || NEED_ACCUM || NEED_U_LAT
    const float s = scale_ptr[exp_id];
#endif
#if NEED_U_LAT
    const float clip_max = clip_max_ptr[0];
#endif
#if NEED_SCALE
    float scale_acc = 0.0f;
#endif

    const i64 exp_row_base = exp_id * rows_per_exp;
    const i64 dst_row_base = dst_exp * rows_per_exp;
    const bool cols_mult8 = ((columns & 7) == 0);

#if GW_BF16
    const u16* __restrict__ gw_ptr = (const u16*)grad_w_raw;
#else
    const float* __restrict__ gw_ptr = (const float*)grad_w_raw;
#endif
    const bool gw_vec16 = cols_mult8 && ((((u64)grad_w_raw) & 15ull) == 0ull);

#if NEED_ACCUM
#if ACC_BF16
    u16* __restrict__ acc_ptr = (u16*)grad_accum_raw;
#else
    float* __restrict__ acc_ptr = (float*)grad_accum_raw;
#endif
    const bool acc_vec16 = cols_mult8 && ((((u64)grad_accum_raw) & 15ull) == 0ull);
#endif

#if NEED_U_LAT
#if U_BF16
    const u16* __restrict__ u_ptr = (const u16*)u_lat_raw;
    u16* __restrict__ gu_ptr = (u16*)grad_u_lat_raw;
#else
    const float* __restrict__ u_ptr = (const float*)u_lat_raw;
    float* __restrict__ gu_ptr = (float*)grad_u_lat_raw;
#endif
    const bool u_vec16 = cols_mult8 && ((((u64)u_lat_raw) & 15ull) == 0ull);
    const bool gu_vec16 = cols_mult8 && ((((u64)grad_u_lat_raw) & 15ull) == 0ull);
#endif

    const i64 n_rows = row_end - row_start;
    const i64 total_bytes = n_rows * c_bytes;
    const i64 step_r = (i64)BLOCK_THREADS / c_bytes;
    const i64 step_b = (i64)BLOCK_THREADS - step_r * c_bytes;

    i64 idx = (i64)tid;
    i64 r_off = idx / c_bytes;
    i64 b_idx = idx - r_off * c_bytes;

    while (idx < total_bytes) {
        const i64 r_in_exp = row_start + r_off;
        const i64 row_id = exp_row_base + r_in_exp;
        const i64 dst_row = dst_row_base + r_in_exp;
        const i64 col0 = b_idx << 3;
        const i64 dst_elem = dst_row * columns + col0;
#if NEED_ACCUM || NEED_U_LAT
        const i64 row_elem = row_id * columns + col0;
#endif

        float g_vals[8];
        if (gw_vec16) {
#if GW_BF16
            const u32x4 gv = *(const u32x4*)(gw_ptr + dst_elem);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                g_vals[2 * j + 0] = u32_as_f32((gv.v[j] & 0xFFFFu) << 16);
                g_vals[2 * j + 1] = u32_as_f32(gv.v[j] & 0xFFFF0000u);
            }
#else
            const f32x4 gv0 = *(const f32x4*)(gw_ptr + dst_elem);
            const f32x4 gv1 = *(const f32x4*)(gw_ptr + dst_elem + 4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                g_vals[k] = gv0.v[k];
                g_vals[k + 4] = gv1.v[k];
            }
#endif
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (col0 + k < columns) {
#if GW_BF16
                    g_vals[k] = bf16_to_f32(gw_ptr[dst_elem + k]);
#else
                    g_vals[k] = gw_ptr[dst_elem + k];
#endif
                } else {
                    g_vals[k] = 0.0f;
                }
            }
        }

#if NEED_SCALE || NEED_TABLE
        const i64 p_off = row_id * c_bytes + b_idx;
        const u32 cur = (u32)p0_ptr[p_off];
        const u32 prev = (b_idx == 0) ? (u32)start_ptr[row_id] : (u32)p0_ptr[p_off - 1];
        const u32 pair = (prev << 8) | cur;
#if BITS >= 2
        const u32 b1 = (u32)p1_ptr[p_off];
#endif
#if BITS >= 3
        const u32 b2 = (u32)p2_ptr[p_off];
#endif
#if BITS >= 4
        const u32 b3 = (u32)p3_ptr[p_off];
#endif
#if BITS >= 5
        const u32 b4 = (u32)p4_ptr[p_off];
#endif
#endif

#if NEED_ACCUM && !ACCUM_OVERWRITE
        float acc_prev[8];
        if (acc_vec16) {
#if ACC_BF16
            const u32x4 av = *(const u32x4*)(acc_ptr + row_elem);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc_prev[2 * j + 0] = u32_as_f32((av.v[j] & 0xFFFFu) << 16);
                acc_prev[2 * j + 1] = u32_as_f32(av.v[j] & 0xFFFF0000u);
            }
#else
            const f32x4 av0 = *(const f32x4*)(acc_ptr + row_elem);
            const f32x4 av1 = *(const f32x4*)(acc_ptr + row_elem + 4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc_prev[k] = av0.v[k];
                acc_prev[k + 4] = av1.v[k];
            }
#endif
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (col0 + k < columns) {
#if ACC_BF16
                    acc_prev[k] = bf16_to_f32(acc_ptr[row_elem + k]);
#else
                    acc_prev[k] = acc_ptr[row_elem + k];
#endif
                } else {
                    acc_prev[k] = 0.0f;
                }
            }
        }
#endif

#if NEED_U_LAT
        float u_vals[8];
        if (u_vec16) {
#if U_BF16
            const u32x4 uv = *(const u32x4*)(u_ptr + row_elem);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u_vals[2 * j + 0] = u32_as_f32((uv.v[j] & 0xFFFFu) << 16);
                u_vals[2 * j + 1] = u32_as_f32(uv.v[j] & 0xFFFF0000u);
            }
#else
            const f32x4 uv0 = *(const f32x4*)(u_ptr + row_elem);
            const f32x4 uv1 = *(const f32x4*)(u_ptr + row_elem + 4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                u_vals[k] = uv0.v[k];
                u_vals[k + 4] = uv1.v[k];
            }
#endif
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (col0 + k < columns) {
#if U_BF16
                    u_vals[k] = bf16_to_f32(u_ptr[row_elem + k]);
#else
                    u_vals[k] = u_ptr[row_elem + k];
#endif
                } else {
                    u_vals[k] = 0.0f;
                }
            }
        }
#endif

#if NEED_ACCUM
#if ACC_BF16
        u16 acc_b[8];
#else
        f32x4 acc_out0, acc_out1;
#endif
#endif

#if NEED_U_LAT
#if U_BF16
        u16 gu_b[8];
#else
        f32x4 gu_out0, gu_out1;
#endif
#endif

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const bool valid = cols_mult8 || (col0 + k < columns);
            const float g = g_vals[k];
#if NEED_SCALE || NEED_TABLE
            const int sh = 7 - k;
            const u32 win = (pair >> sh) & 0x1FFu;
            u32 z = win << (BITS - 1);
#if BITS >= 2
            z |= ((b1 >> sh) & 1u);
#endif
#if BITS >= 3
            z |= (((b2 >> sh) & 1u) << 1);
#endif
#if BITS >= 4
            z |= (((b3 >> sh) & 1u) << 2);
#endif
#if BITS >= 5
            z |= (((b4 >> sh) & 1u) << 3);
#endif
#endif

#if NEED_SCALE
            if (valid) {
                scale_acc += g * table_ptr[z];
            }
#endif

#if NEED_TABLE || NEED_ACCUM || NEED_U_LAT
            const float gs = g * s;
#if NEED_TABLE
            if (valid) {
                atomicAdd(smem + z, gs);
            }
#endif
#if NEED_ACCUM
#if ACCUM_OVERWRITE
            const float a_new = gs;
#else
            const float a_new = acc_prev[k] + gs;
#endif
#if ACC_BF16
            acc_b[k] = f32_to_bf16(a_new);
#else
            if (k < 4) { acc_out0.v[k] = a_new; } else { acc_out1.v[k - 4] = a_new; }
#endif
#endif
#if NEED_U_LAT
            const float gu_val = (f32_abs(u_vals[k]) <= clip_max) ? gs : 0.0f;
#if U_BF16
            gu_b[k] = f32_to_bf16(gu_val);
#else
            if (k < 4) { gu_out0.v[k] = gu_val; } else { gu_out1.v[k - 4] = gu_val; }
#endif
#endif
#endif
        }

#if NEED_ACCUM
        if (acc_vec16) {
#if ACC_BF16
            u32x4 acc_out;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc_out.v[j] = (u32)acc_b[2 * j + 0] | ((u32)acc_b[2 * j + 1] << 16);
            }
            *(u32x4*)(acc_ptr + row_elem) = acc_out;
#else
            *(f32x4*)(acc_ptr + row_elem) = acc_out0;
            *(f32x4*)(acc_ptr + row_elem + 4) = acc_out1;
#endif
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (col0 + k < columns) {
#if ACC_BF16
                    acc_ptr[row_elem + k] = acc_b[k];
#else
                    acc_ptr[row_elem + k] = (k < 4) ? acc_out0.v[k] : acc_out1.v[k - 4];
#endif
                }
            }
        }
#endif

#if NEED_U_LAT
        if (gu_vec16) {
#if U_BF16
            u32x4 gu_out;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                gu_out.v[j] = (u32)gu_b[2 * j + 0] | ((u32)gu_b[2 * j + 1] << 16);
            }
            *(u32x4*)(gu_ptr + row_elem) = gu_out;
#else
            *(f32x4*)(gu_ptr + row_elem) = gu_out0;
            *(f32x4*)(gu_ptr + row_elem + 4) = gu_out1;
#endif
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (col0 + k < columns) {
#if U_BF16
                    gu_ptr[row_elem + k] = gu_b[k];
#else
                    gu_ptr[row_elem + k] = (k < 4) ? gu_out0.v[k] : gu_out1.v[k - 4];
#endif
                }
            }
        }
#endif

        idx += (i64)BLOCK_THREADS;
        r_off += step_r;
        b_idx += step_b;
        if (b_idx >= c_bytes) {
            b_idx -= c_bytes;
            r_off += 1;
        }
    }

#if NEED_TABLE
    __syncthreads();
    {
        const int offset = ((int)((blockIdx.x * 37u + blockIdx.y * 13u) << 5)) & (TABLE_SIZE - 1);
        for (int i = tid; i < TABLE_SIZE; i += BLOCK_THREADS) {
            const int slot = (i + offset) & (TABLE_SIZE - 1);
            const float v = smem[slot];
            if (v != 0.0f) {
                atomicAdd(grad_table_ptr + slot, v);
            }
        }
    }
#endif

#if NEED_SCALE
#if NEED_TABLE
    __syncthreads();
#endif
    smem[tid] = scale_acc;
    __syncthreads();
    for (int stride = BLOCK_THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(grad_scale_ptr + exp_id, smem[0]);
    }
#endif
}
"""

_SMEM_BWD_Z_BODY_SRC: str = r"""
extern "C" __global__ void trellis_ste_bwd_z_smem(
    const void*  __restrict__ grad_w_raw,
    const u16*   __restrict__ z_ptr,
    const float* __restrict__ table_ptr,
    const float* __restrict__ scale_ptr,
    const void*  __restrict__ u_lat_raw,
    const float* __restrict__ clip_max_ptr,
    const i64*   __restrict__ slots_ptr,
    float*       __restrict__ grad_scale_ptr,
    float*       __restrict__ grad_table_ptr,
    void*        __restrict__ grad_accum_raw,
    void*        __restrict__ grad_u_lat_raw,
    i64 elems_per_exp,
    i64 elems_per_cta
) {
    const int tid = (int)threadIdx.x;
    const i64 exp_id = (i64)blockIdx.x;
    const i64 tile_id = (i64)blockIdx.y;
    const i64 local_start = tile_id * elems_per_cta;
    const i64 local_end = (local_start + elems_per_cta < elems_per_exp) ? (local_start + elems_per_cta) : elems_per_exp;
    if (local_start >= local_end) {
        return;
    }

#if NEED_TABLE || NEED_SCALE
    extern __shared__ float smem[];
#endif

#if NEED_TABLE
    for (int i = tid; i < TABLE_SIZE; i += BLOCK_THREADS) {
        smem[i] = 0.0f;
    }
    __syncthreads();
#endif

#if USE_SLOTS
    const i64 dst_exp = slots_ptr[exp_id];
#else
    const i64 dst_exp = exp_id;
#endif

#if NEED_TABLE || NEED_ACCUM || NEED_U_LAT
    const float s = scale_ptr[exp_id];
#endif
#if NEED_U_LAT
    const float clip_max = clip_max_ptr[0];
#endif
#if NEED_SCALE
    float scale_acc = 0.0f;
#endif

    const i64 exp_base = exp_id * elems_per_exp;
    const i64 dst_base = dst_exp * elems_per_exp;
    const bool aligned_exp = ((elems_per_exp & 7) == 0) && ((local_start & 7) == 0);

#if GW_BF16
    const u16* __restrict__ gw_ptr = (const u16*)grad_w_raw;
#else
    const float* __restrict__ gw_ptr = (const float*)grad_w_raw;
#endif
    const bool gw_vec16 = aligned_exp && ((((u64)grad_w_raw) & 15ull) == 0ull);
#if NEED_SCALE || NEED_TABLE
    const bool z_vec16 = aligned_exp && ((((u64)z_ptr) & 15ull) == 0ull);
#endif

#if NEED_ACCUM
#if ACC_BF16
    u16* __restrict__ acc_ptr = (u16*)grad_accum_raw;
#else
    float* __restrict__ acc_ptr = (float*)grad_accum_raw;
#endif
    const bool acc_vec16 = aligned_exp && ((((u64)grad_accum_raw) & 15ull) == 0ull);
#endif

#if NEED_U_LAT
#if U_BF16
    const u16* __restrict__ u_ptr = (const u16*)u_lat_raw;
    u16* __restrict__ gu_ptr = (u16*)grad_u_lat_raw;
#else
    const float* __restrict__ u_ptr = (const float*)u_lat_raw;
    float* __restrict__ gu_ptr = (float*)grad_u_lat_raw;
#endif
    const bool u_vec16 = aligned_exp && ((((u64)u_lat_raw) & 15ull) == 0ull);
    const bool gu_vec16 = aligned_exp && ((((u64)grad_u_lat_raw) & 15ull) == 0ull);
#endif

    for (i64 local_off = local_start + ((i64)tid << 3); local_off < local_end; local_off += ((i64)BLOCK_THREADS << 3)) {
        const bool full8 = (local_off + 8 <= local_end);
        const i64 dst_elem = dst_base + local_off;
        const i64 row_elem = exp_base + local_off;

        float g_vals[8];
        if (full8 && gw_vec16) {
#if GW_BF16
            const u32x4 gv = *(const u32x4*)(gw_ptr + dst_elem);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                g_vals[2 * j + 0] = u32_as_f32((gv.v[j] & 0xFFFFu) << 16);
                g_vals[2 * j + 1] = u32_as_f32(gv.v[j] & 0xFFFF0000u);
            }
#else
            const f32x4 gv0 = *(const f32x4*)(gw_ptr + dst_elem);
            const f32x4 gv1 = *(const f32x4*)(gw_ptr + dst_elem + 4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                g_vals[k] = gv0.v[k];
                g_vals[k + 4] = gv1.v[k];
            }
#endif
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (local_off + k < local_end) {
#if GW_BF16
                    g_vals[k] = bf16_to_f32(gw_ptr[dst_elem + k]);
#else
                    g_vals[k] = gw_ptr[dst_elem + k];
#endif
                } else {
                    g_vals[k] = 0.0f;
                }
            }
        }

#if NEED_SCALE || NEED_TABLE
        u32 z_vals[8];
        if (full8 && z_vec16) {
            const u32x4 zv = *(const u32x4*)(z_ptr + row_elem);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                z_vals[2 * j + 0] = zv.v[j] & 0xFFFFu;
                z_vals[2 * j + 1] = zv.v[j] >> 16;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                z_vals[k] = (local_off + k < local_end) ? (u32)z_ptr[row_elem + k] : 0u;
            }
        }
#endif

#if NEED_ACCUM && !ACCUM_OVERWRITE
        float acc_prev[8];
        if (full8 && acc_vec16) {
#if ACC_BF16
            const u32x4 av = *(const u32x4*)(acc_ptr + row_elem);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc_prev[2 * j + 0] = u32_as_f32((av.v[j] & 0xFFFFu) << 16);
                acc_prev[2 * j + 1] = u32_as_f32(av.v[j] & 0xFFFF0000u);
            }
#else
            const f32x4 av0 = *(const f32x4*)(acc_ptr + row_elem);
            const f32x4 av1 = *(const f32x4*)(acc_ptr + row_elem + 4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc_prev[k] = av0.v[k];
                acc_prev[k + 4] = av1.v[k];
            }
#endif
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (local_off + k < local_end) {
#if ACC_BF16
                    acc_prev[k] = bf16_to_f32(acc_ptr[row_elem + k]);
#else
                    acc_prev[k] = acc_ptr[row_elem + k];
#endif
                } else {
                    acc_prev[k] = 0.0f;
                }
            }
        }
#endif

#if NEED_U_LAT
        float u_vals[8];
        if (full8 && u_vec16) {
#if U_BF16
            const u32x4 uv = *(const u32x4*)(u_ptr + row_elem);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u_vals[2 * j + 0] = u32_as_f32((uv.v[j] & 0xFFFFu) << 16);
                u_vals[2 * j + 1] = u32_as_f32(uv.v[j] & 0xFFFF0000u);
            }
#else
            const f32x4 uv0 = *(const f32x4*)(u_ptr + row_elem);
            const f32x4 uv1 = *(const f32x4*)(u_ptr + row_elem + 4);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                u_vals[k] = uv0.v[k];
                u_vals[k + 4] = uv1.v[k];
            }
#endif
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (local_off + k < local_end) {
#if U_BF16
                    u_vals[k] = bf16_to_f32(u_ptr[row_elem + k]);
#else
                    u_vals[k] = u_ptr[row_elem + k];
#endif
                } else {
                    u_vals[k] = 0.0f;
                }
            }
        }
#endif

#if NEED_ACCUM
#if ACC_BF16
        u16 acc_b[8];
#else
        f32x4 acc_out0, acc_out1;
#endif
#endif

#if NEED_U_LAT
#if U_BF16
        u16 gu_b[8];
#else
        f32x4 gu_out0, gu_out1;
#endif
#endif

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const bool valid = full8 || (local_off + k < local_end);
            const float g = g_vals[k];
#if NEED_SCALE
            if (valid) {
                scale_acc += g * table_ptr[z_vals[k]];
            }
#endif
#if NEED_TABLE || NEED_ACCUM || NEED_U_LAT
            const float gs = g * s;
#if NEED_TABLE
            if (valid) {
                atomicAdd(smem + z_vals[k], gs);
            }
#endif
#if NEED_ACCUM
#if ACCUM_OVERWRITE
            const float a_new = gs;
#else
            const float a_new = acc_prev[k] + gs;
#endif
#if ACC_BF16
            acc_b[k] = f32_to_bf16(a_new);
#else
            if (k < 4) { acc_out0.v[k] = a_new; } else { acc_out1.v[k - 4] = a_new; }
#endif
#endif
#if NEED_U_LAT
            const float gu_val = (f32_abs(u_vals[k]) <= clip_max) ? gs : 0.0f;
#if U_BF16
            gu_b[k] = f32_to_bf16(gu_val);
#else
            if (k < 4) { gu_out0.v[k] = gu_val; } else { gu_out1.v[k - 4] = gu_val; }
#endif
#endif
#endif
        }

#if NEED_ACCUM
        if (full8 && acc_vec16) {
#if ACC_BF16
            u32x4 acc_out;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc_out.v[j] = (u32)acc_b[2 * j + 0] | ((u32)acc_b[2 * j + 1] << 16);
            }
            *(u32x4*)(acc_ptr + row_elem) = acc_out;
#else
            *(f32x4*)(acc_ptr + row_elem) = acc_out0;
            *(f32x4*)(acc_ptr + row_elem + 4) = acc_out1;
#endif
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (local_off + k < local_end) {
#if ACC_BF16
                    acc_ptr[row_elem + k] = acc_b[k];
#else
                    acc_ptr[row_elem + k] = (k < 4) ? acc_out0.v[k] : acc_out1.v[k - 4];
#endif
                }
            }
        }
#endif

#if NEED_U_LAT
        if (full8 && gu_vec16) {
#if U_BF16
            u32x4 gu_out;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                gu_out.v[j] = (u32)gu_b[2 * j + 0] | ((u32)gu_b[2 * j + 1] << 16);
            }
            *(u32x4*)(gu_ptr + row_elem) = gu_out;
#else
            *(f32x4*)(gu_ptr + row_elem) = gu_out0;
            *(f32x4*)(gu_ptr + row_elem + 4) = gu_out1;
#endif
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (local_off + k < local_end) {
#if U_BF16
                    gu_ptr[row_elem + k] = gu_b[k];
#else
                    gu_ptr[row_elem + k] = (k < 4) ? gu_out0.v[k] : gu_out1.v[k - 4];
#endif
                }
            }
        }
#endif
    }

#if NEED_TABLE
    __syncthreads();
    {
        const int offset = ((int)((blockIdx.x * 37u + blockIdx.y * 13u) << 5)) & (TABLE_SIZE - 1);
        for (int i = tid; i < TABLE_SIZE; i += BLOCK_THREADS) {
            const int slot = (i + offset) & (TABLE_SIZE - 1);
            const float v = smem[slot];
            if (v != 0.0f) {
                atomicAdd(grad_table_ptr + slot, v);
            }
        }
    }
#endif

#if NEED_SCALE
#if NEED_TABLE
    __syncthreads();
#endif
    smem[tid] = scale_acc;
    __syncthreads();
    for (int stride = BLOCK_THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(grad_scale_ptr + exp_id, smem[0]);
    }
#endif
}
"""


def _build_smem_kernel_source(
    kind: str,
    *,
    bits: int,
    table_size: int,
    need_scale: bool,
    need_table: bool,
    need_accum: bool,
    accum_overwrite: bool,
    need_u_lat: bool,
    use_slots: bool,
    gw_bf16: bool,
    acc_bf16: bool,
    u_bf16: bool,
) -> str:
    """Assemble headerless CUDA/HIP source with compile-time dead-code elimination."""
    defs = [
        f"#define BLOCK_THREADS {_SMEM_BLOCK_THREADS}",
        f"#define BITS {int(bits)}",
        f"#define TABLE_SIZE {int(table_size)}",
        f"#define NEED_SCALE {1 if need_scale else 0}",
        f"#define NEED_TABLE {1 if need_table else 0}",
        f"#define NEED_ACCUM {1 if need_accum else 0}",
        f"#define ACCUM_OVERWRITE {1 if (need_accum and accum_overwrite) else 0}",
        f"#define NEED_U_LAT {1 if need_u_lat else 0}",
        f"#define USE_SLOTS {1 if use_slots else 0}",
        f"#define GW_BF16 {1 if gw_bf16 else 0}",
        f"#define ACC_BF16 {1 if (need_accum and acc_bf16) else 0}",
        f"#define U_BF16 {1 if (need_u_lat and u_bf16) else 0}",
    ]
    body = _SMEM_BWD_PLANES_BODY_SRC if kind == "planes" else _SMEM_BWD_Z_BODY_SRC
    return "\n".join(defs) + "\n" + _SMEM_BWD_COMMON_SRC + "\n" + body


class _GpuRtcRuntime:
    """Zero-dependency NVRTC/HIPRTC + CUDA/HIP Driver JIT kernel loader & per-device cache."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._available = False
        self._backend: str = ""  # "cuda" or "hip"
        self._rtc = None
        self._drv = None
        self._has_cubin = False
        # (dev_idx, cache_key) -> (module_handle, func_handle) | None (failed)
        self._funcs: dict[tuple[int, tuple], tuple[ctypes.c_void_p, ctypes.c_void_p] | None] = {}
        self._failed_devices: set[int] = set()

    @staticmethod
    def _candidate_dirs_cuda() -> list[Path]:
        dirs: list[Path] = []
        try:
            import nvidia.cuda_nvrtc as _nvrtc_pkg  # type: ignore[import-not-found]

            for p in getattr(_nvrtc_pkg, "__path__", ()):
                dirs.append(Path(p) / "lib")
        except Exception:
            pass
        dirs.append(Path(torch.__file__).resolve().parent / "lib")
        for env_k in ("CUDA_HOME", "CUDA_PATH"):
            v = os.environ.get(env_k)
            if v:
                dirs.append(Path(v) / "lib64")
        dirs.append(Path("/usr/local/cuda/lib64"))
        return dirs

    @staticmethod
    def _candidate_dirs_hip() -> list[Path]:
        dirs: list[Path] = [Path(torch.__file__).resolve().parent / "lib"]
        rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
        dirs.append(Path(rocm) / "lib")
        return dirs

    def _load_cuda(self) -> bool:
        drv = None
        for name in ("libcuda.so.1", "libcuda.so"):
            try:
                drv = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if drv is None:
            return False

        rtc = None
        for d in self._candidate_dirs_cuda():
            if not d.is_dir():
                continue
            for bi in sorted(d.glob("libnvrtc-builtins.so*")):
                try:
                    ctypes.CDLL(str(bi), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
            for pat in ("libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so.11.2", "libnvrtc.so"):
                p = d / pat
                if p.exists():
                    try:
                        rtc = ctypes.CDLL(str(p))
                        break
                    except OSError:
                        continue
            if rtc is not None:
                break
        if rtc is None:
            for name in ("libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so.11.2", "libnvrtc.so"):
                try:
                    rtc = ctypes.CDLL(name)
                    break
                except OSError:
                    continue
        if rtc is None:
            return False

        rtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        rtc.nvrtcCreateProgram.restype = ctypes.c_int
        rtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        rtc.nvrtcCompileProgram.restype = ctypes.c_int
        rtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        rtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        rtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        rtc.nvrtcGetProgramLog.restype = ctypes.c_int
        rtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        rtc.nvrtcGetPTXSize.restype = ctypes.c_int
        rtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        rtc.nvrtcGetPTX.restype = ctypes.c_int
        rtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        rtc.nvrtcDestroyProgram.restype = ctypes.c_int

        has_cubin = hasattr(rtc, "nvrtcGetCUBINSize") and hasattr(rtc, "nvrtcGetCUBIN")
        if has_cubin:
            rtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            rtc.nvrtcGetCUBINSize.restype = ctypes.c_int
            rtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            rtc.nvrtcGetCUBIN.restype = ctypes.c_int

        drv.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        drv.cuModuleLoadData.restype = ctypes.c_int
        drv.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        drv.cuModuleGetFunction.restype = ctypes.c_int
        if hasattr(drv, "cuFuncSetAttribute"):
            drv.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            drv.cuFuncSetAttribute.restype = ctypes.c_int
        drv.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        drv.cuLaunchKernel.restype = ctypes.c_int

        self._backend = "cuda"
        self._rtc = rtc
        self._drv = drv
        self._has_cubin = has_cubin
        return True

    def _load_hip(self) -> bool:
        drv = None
        rtc = None
        for d in self._candidate_dirs_hip():
            if not d.is_dir():
                continue
            p_drv = d / "libamdhip64.so"
            p_rtc = d / "libhiprtc.so"
            if p_drv.exists() and p_rtc.exists():
                try:
                    drv = ctypes.CDLL(str(p_drv))
                    rtc = ctypes.CDLL(str(p_rtc))
                    break
                except OSError:
                    drv = None
                    rtc = None
        if drv is None or rtc is None:
            try:
                drv = ctypes.CDLL("libamdhip64.so")
                rtc = ctypes.CDLL("libhiprtc.so")
            except OSError:
                return False

        rtc.hiprtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        rtc.hiprtcCreateProgram.restype = ctypes.c_int
        rtc.hiprtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        rtc.hiprtcCompileProgram.restype = ctypes.c_int
        rtc.hiprtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        rtc.hiprtcGetProgramLogSize.restype = ctypes.c_int
        rtc.hiprtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        rtc.hiprtcGetProgramLog.restype = ctypes.c_int
        rtc.hiprtcGetCodeSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        rtc.hiprtcGetCodeSize.restype = ctypes.c_int
        rtc.hiprtcGetCode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        rtc.hiprtcGetCode.restype = ctypes.c_int
        rtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        rtc.hiprtcDestroyProgram.restype = ctypes.c_int

        drv.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        drv.hipModuleLoadData.restype = ctypes.c_int
        drv.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        drv.hipModuleGetFunction.restype = ctypes.c_int
        drv.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        drv.hipModuleLaunchKernel.restype = ctypes.c_int

        self._backend = "hip"
        self._rtc = rtc
        self._drv = drv
        self._has_cubin = False
        return True

    def _ensure_init(self) -> bool:
        if self._initialized:
            return self._available
        with self._lock:
            if self._initialized:
                return self._available
            if os.environ.get("HEAL_TRELLIS_DISABLE_SMEM_KERNEL", "0").strip().lower() in ("1", "true", "yes"):
                self._available = False
                self._initialized = True
                return False
            try:
                is_hip = getattr(torch.version, "hip", None) is not None
                self._available = self._load_hip() if is_hip else self._load_cuda()
            except Exception as exc:
                logger.debug("Trellis SMEM RTC init unavailable, falling back to Triton: %s", exc)
                self._available = False
            self._initialized = True
            return self._available

    def _compile_and_load_cuda(
        self,
        device: torch.device,
        src_bytes: bytes,
        func_name: bytes,
        prefer_smem_carveout: bool,
    ) -> tuple[ctypes.c_void_p, ctypes.c_void_p] | None:
        rtc = self._rtc
        drv = self._drv
        major, minor = torch.cuda.get_device_capability(device)
        attempts: list[tuple[list[bytes], bool]] = []
        if self._has_cubin:
            attempts.append(([f"--gpu-architecture=sm_{major}{minor}".encode()], True))
        attempts.append(([f"--gpu-architecture=compute_{major}{minor}".encode()], False))
        if major >= 8 and (major != 8 or minor != 0):
            attempts.append(([b"--gpu-architecture=compute_80"], False))

        last_err = ""
        for opts_list, want_cubin in attempts:
            prog = ctypes.c_void_p()
            if rtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"trellis_smem.cu", 0, None, None) != 0:
                continue
            try:
                c_opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
                rc = rtc.nvrtcCompileProgram(prog, len(opts_list), c_opts)
                if rc != 0:
                    log_sz = ctypes.c_size_t(0)
                    rtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                    if log_sz.value > 1:
                        buf = ctypes.create_string_buffer(log_sz.value)
                        rtc.nvrtcGetProgramLog(prog, buf)
                        last_err = buf.value.decode("utf-8", "replace").strip()
                    continue
                if want_cubin:
                    sz = ctypes.c_size_t(0)
                    if rtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) != 0 or sz.value == 0:
                        continue
                    img = ctypes.create_string_buffer(sz.value)
                    if rtc.nvrtcGetCUBIN(prog, img) != 0:
                        continue
                else:
                    sz = ctypes.c_size_t(0)
                    if rtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) != 0 or sz.value == 0:
                        continue
                    img = ctypes.create_string_buffer(sz.value)
                    if rtc.nvrtcGetPTX(prog, img) != 0:
                        continue
            finally:
                rtc.nvrtcDestroyProgram(ctypes.byref(prog))

            mod = ctypes.c_void_p()
            with torch.cuda.device(device):
                rc_load = drv.cuModuleLoadData(ctypes.byref(mod), img)
                if rc_load != 0:
                    last_err = f"cuModuleLoadData rc={rc_load} ({opts_list})"
                    continue
                fn = ctypes.c_void_p()
                rc_fn = drv.cuModuleGetFunction(ctypes.byref(fn), mod, func_name)
                if rc_fn != 0:
                    last_err = f"cuModuleGetFunction rc={rc_fn}"
                    continue
                if prefer_smem_carveout and hasattr(drv, "cuFuncSetAttribute"):
                    # CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9 -> 50% SMEM / 50% L1
                    drv.cuFuncSetAttribute(fn, 9, 50)
            return mod, fn

        logger.warning("Trellis SMEM NVRTC build failed (falling back to Triton): %s", last_err)
        return None

    def _compile_and_load_hip(
        self,
        device: torch.device,
        src_bytes: bytes,
        func_name: bytes,
    ) -> tuple[ctypes.c_void_p, ctypes.c_void_p] | None:
        rtc = self._rtc
        drv = self._drv
        props = torch.cuda.get_device_properties(device)
        gcn_arch = str(getattr(props, "gcnArchName", "")).split(":")[0]
        if not gcn_arch:
            return None

        attempts = [
            [f"--offload-arch={gcn_arch}".encode(), b"-O3"],
            [f"--offload-arch={gcn_arch}".encode()],
        ]
        last_err = ""
        for opts_list in attempts:
            prog = ctypes.c_void_p()
            if rtc.hiprtcCreateProgram(ctypes.byref(prog), src_bytes, b"trellis_smem.hip", 0, None, None) != 0:
                continue
            try:
                c_opts = (ctypes.c_char_p * len(opts_list))(*opts_list)
                rc = rtc.hiprtcCompileProgram(prog, len(opts_list), c_opts)
                if rc != 0:
                    log_sz = ctypes.c_size_t(0)
                    rtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                    if log_sz.value > 1:
                        buf = ctypes.create_string_buffer(log_sz.value)
                        rtc.hiprtcGetProgramLog(prog, buf)
                        last_err = buf.value.decode("utf-8", "replace").strip()
                    continue
                sz = ctypes.c_size_t(0)
                if rtc.hiprtcGetCodeSize(prog, ctypes.byref(sz)) != 0 or sz.value == 0:
                    continue
                img = ctypes.create_string_buffer(sz.value)
                if rtc.hiprtcGetCode(prog, img) != 0:
                    continue
            finally:
                rtc.hiprtcDestroyProgram(ctypes.byref(prog))

            mod = ctypes.c_void_p()
            with torch.cuda.device(device):
                rc_load = drv.hipModuleLoadData(ctypes.byref(mod), img)
                if rc_load != 0:
                    last_err = f"hipModuleLoadData rc={rc_load}"
                    continue
                fn = ctypes.c_void_p()
                rc_fn = drv.hipModuleGetFunction(ctypes.byref(fn), mod, func_name)
                if rc_fn != 0:
                    last_err = f"hipModuleGetFunction rc={rc_fn}"
                    continue
            return mod, fn

        logger.warning("Trellis SMEM HIPRTC build failed (falling back to Triton): %s", last_err)
        return None

    def get_func(
        self,
        device: torch.device,
        cache_key: tuple,
        src: str,
        func_name: str,
        *,
        prefer_smem_carveout: bool = False,
    ) -> ctypes.c_void_p | None:
        if not self._ensure_init():
            return None
        dev_idx = 0 if device.index is None else int(device.index)
        if dev_idx in self._failed_devices:
            return None
        full_key = (dev_idx, cache_key)
        entry = self._funcs.get(full_key, False)
        if entry is not False:
            return None if entry is None else entry[1]
        if torch.cuda.is_current_stream_capturing():
            return None
        with self._lock:
            entry = self._funcs.get(full_key, False)
            if entry is not False:
                return None if entry is None else entry[1]
            src_bytes = src.encode("utf-8")
            fn_bytes = func_name.encode("utf-8")
            if self._backend == "cuda":
                res = self._compile_and_load_cuda(device, src_bytes, fn_bytes, prefer_smem_carveout)
            else:
                res = self._compile_and_load_hip(device, src_bytes, fn_bytes)
            self._funcs[full_key] = res
            if res is None:
                self._failed_devices.add(dev_idx)
                return None
            return res[1]

    def launch(
        self,
        device: torch.device,
        func: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        smem_bytes: int,
        arg_vals: list[ctypes._SimpleCData],
    ) -> bool:
        c_ptrs = (ctypes.c_void_p * len(arg_vals))(
            *(ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in arg_vals)
        )
        stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))
        if self._backend == "cuda":
            rc = self._drv.cuLaunchKernel(
                func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                smem_bytes,
                stream_ptr,
                c_ptrs,
                None,
            )
        else:
            rc = self._drv.hipModuleLaunchKernel(
                func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                smem_bytes,
                stream_ptr,
                c_ptrs,
                None,
            )
        return rc == 0


_SMEM_RTC = _GpuRtcRuntime()


def _choose_smem_planes_grid(
    device: torch.device,
    e_total: int,
    rows_per_exp: int,
    c_bytes: int,
    need_table: bool,
) -> tuple[int, int]:
    """Choose `(num_row_tiles, rows_per_cta)` for peak SM occupancy and negligible SMEM flush."""
    try:
        num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:
        num_sms = 80
    target_ctas = max(256, min(2048, num_sms * (12 if need_table else 16)))
    total_work_bytes = int(e_total) * int(rows_per_exp) * int(c_bytes)
    min_bytes_per_cta = 4096 if need_table else 1024
    max_useful_ctas = max(int(e_total), total_work_bytes // min_bytes_per_cta)
    desired_ctas = min(target_ctas, max_useful_ctas)
    num_row_tiles = max(1, min(int(rows_per_exp), (desired_ctas + int(e_total) - 1) // int(e_total)))
    rows_per_cta = (int(rows_per_exp) + num_row_tiles - 1) // num_row_tiles
    num_row_tiles = (int(rows_per_exp) + rows_per_cta - 1) // rows_per_cta
    return num_row_tiles, rows_per_cta


def _choose_smem_z_grid(
    device: torch.device,
    e_total: int,
    elems_per_exp: int,
    need_table: bool,
) -> tuple[int, int]:
    """Choose `(num_tiles, elems_per_cta)` (aligned to 8 elements) for cached-z SMEM backward."""
    try:
        num_sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    except Exception:
        num_sms = 80
    target_ctas = max(256, min(2048, num_sms * (12 if need_table else 16)))
    total_elems = int(e_total) * int(elems_per_exp)
    min_elems_per_cta = 32768 if need_table else 8192
    max_useful_ctas = max(int(e_total), total_elems // min_elems_per_cta)
    desired_ctas = min(target_ctas, max_useful_ctas)
    num_tiles = max(1, min(2048, (desired_ctas + int(e_total) - 1) // int(e_total)))
    elems_per_cta = (int(elems_per_exp) + num_tiles - 1) // num_tiles
    # Round up to multiple of 8 elements so tile start offsets stay 16-byte aligned.
    elems_per_cta = ((elems_per_cta + 7) // 8) * 8
    num_tiles = max(1, (int(elems_per_exp) + elems_per_cta - 1) // elems_per_cta)
    return num_tiles, elems_per_cta


def _launch_smem_planes_backward(
    gw_c: torch.Tensor,
    st_c: torch.Tensor,
    pls_c: list[torch.Tensor],
    tbl_c: torch.Tensor,
    sc_c: torch.Tensor,
    u_arg: torch.Tensor,
    clip_arg: torch.Tensor,
    slots_arg: torch.Tensor,
    gs_arg: torch.Tensor,
    gtbl_arg: torch.Tensor,
    acc_arg: torch.Tensor,
    gu_arg: torch.Tensor,
    *,
    bits: int,
    table_size: int,
    e_total: int,
    rows_per_exp: int,
    c_bytes: int,
    columns: int,
    need_scale: bool,
    need_table: bool,
    need_accum: bool,
    accum_overwrite: bool,
    need_u_lat: bool,
    use_slots: bool,
) -> bool:
    """Launch CTA-local shared-memory exact-FP32 Trellis planes backward; returns False on fallback."""
    if table_size <= 0 or table_size > 8192 or (table_size & (table_size - 1)) != 0:
        return False
    if gw_c.dtype not in (torch.bfloat16, torch.float32):
        return False
    if need_accum and acc_arg.dtype not in (torch.bfloat16, torch.float32):
        return False
    if need_u_lat and (u_arg.dtype not in (torch.bfloat16, torch.float32) or gu_arg.dtype != u_arg.dtype):
        return False

    gw_bf16 = gw_c.dtype == torch.bfloat16
    acc_bf16 = need_accum and (acc_arg.dtype == torch.bfloat16)
    u_bf16 = need_u_lat and (u_arg.dtype == torch.bfloat16)
    eff_overwrite = bool(need_accum and accum_overwrite)

    cache_key = (
        "planes",
        int(bits),
        int(table_size),
        bool(need_scale),
        bool(need_table),
        bool(need_accum),
        eff_overwrite,
        bool(need_u_lat),
        bool(use_slots),
        gw_bf16,
        acc_bf16,
        u_bf16,
    )
    src = _build_smem_kernel_source(
        "planes",
        bits=bits,
        table_size=table_size,
        need_scale=need_scale,
        need_table=need_table,
        need_accum=need_accum,
        accum_overwrite=eff_overwrite,
        need_u_lat=need_u_lat,
        use_slots=use_slots,
        gw_bf16=gw_bf16,
        acc_bf16=acc_bf16,
        u_bf16=u_bf16,
    )
    fn = _SMEM_RTC.get_func(
        gw_c.device,
        cache_key,
        src,
        "trellis_ste_bwd_planes_smem",
        prefer_smem_carveout=(need_table and table_size >= 4096),
    )
    if fn is None:
        return False

    p_ptrs = [pls_c[i].data_ptr() if i < bits else pls_c[0].data_ptr() for i in range(5)]
    num_row_tiles, rows_per_cta = _choose_smem_planes_grid(gw_c.device, e_total, rows_per_exp, c_bytes, need_table)
    smem_floats = table_size if need_table else (_SMEM_BLOCK_THREADS if need_scale else 0)
    arg_vals: list[ctypes._SimpleCData] = [
        ctypes.c_void_p(gw_c.data_ptr()),
        ctypes.c_void_p(st_c.data_ptr()),
        ctypes.c_void_p(p_ptrs[0]),
        ctypes.c_void_p(p_ptrs[1]),
        ctypes.c_void_p(p_ptrs[2]),
        ctypes.c_void_p(p_ptrs[3]),
        ctypes.c_void_p(p_ptrs[4]),
        ctypes.c_void_p(tbl_c.data_ptr()),
        ctypes.c_void_p(sc_c.data_ptr()),
        ctypes.c_void_p(u_arg.data_ptr()),
        ctypes.c_void_p(clip_arg.data_ptr()),
        ctypes.c_void_p(slots_arg.data_ptr()),
        ctypes.c_void_p(gs_arg.data_ptr()),
        ctypes.c_void_p(gtbl_arg.data_ptr()),
        ctypes.c_void_p(acc_arg.data_ptr()),
        ctypes.c_void_p(gu_arg.data_ptr()),
        ctypes.c_int64(rows_per_exp),
        ctypes.c_int64(c_bytes),
        ctypes.c_int64(columns),
        ctypes.c_int64(rows_per_cta),
    ]
    return _SMEM_RTC.launch(
        gw_c.device,
        fn,
        (int(e_total), int(num_row_tiles), 1),
        (_SMEM_BLOCK_THREADS, 1, 1),
        int(smem_floats) * 4,
        arg_vals,
    )


def _launch_smem_z_backward(
    gw_c: torch.Tensor,
    z_c: torch.Tensor,
    tbl_c: torch.Tensor,
    sc_c: torch.Tensor,
    u_arg: torch.Tensor,
    clip_arg: torch.Tensor,
    slots_arg: torch.Tensor,
    gs_arg: torch.Tensor,
    gtbl_arg: torch.Tensor,
    acc_arg: torch.Tensor,
    gu_arg: torch.Tensor,
    *,
    table_size: int,
    e_total: int,
    elems_per_exp: int,
    need_scale: bool,
    need_table: bool,
    need_accum: bool,
    accum_overwrite: bool,
    need_u_lat: bool,
    use_slots: bool,
) -> bool:
    """Launch CTA-local shared-memory exact-FP32 cached-z Trellis backward; returns False on fallback."""
    if table_size <= 0 or table_size > 8192 or (table_size & (table_size - 1)) != 0:
        return False
    if z_c.dtype != torch.int16 or gw_c.dtype not in (torch.bfloat16, torch.float32):
        return False
    if need_accum and acc_arg.dtype not in (torch.bfloat16, torch.float32):
        return False
    if need_u_lat and (u_arg.dtype not in (torch.bfloat16, torch.float32) or gu_arg.dtype != u_arg.dtype):
        return False

    gw_bf16 = gw_c.dtype == torch.bfloat16
    acc_bf16 = need_accum and (acc_arg.dtype == torch.bfloat16)
    u_bf16 = need_u_lat and (u_arg.dtype == torch.bfloat16)
    eff_overwrite = bool(need_accum and accum_overwrite)

    cache_key = (
        "z",
        int(table_size),
        bool(need_scale),
        bool(need_table),
        bool(need_accum),
        eff_overwrite,
        bool(need_u_lat),
        bool(use_slots),
        gw_bf16,
        acc_bf16,
        u_bf16,
    )
    src = _build_smem_kernel_source(
        "z",
        bits=2,
        table_size=table_size,
        need_scale=need_scale,
        need_table=need_table,
        need_accum=need_accum,
        accum_overwrite=eff_overwrite,
        need_u_lat=need_u_lat,
        use_slots=use_slots,
        gw_bf16=gw_bf16,
        acc_bf16=acc_bf16,
        u_bf16=u_bf16,
    )
    fn = _SMEM_RTC.get_func(
        gw_c.device,
        cache_key,
        src,
        "trellis_ste_bwd_z_smem",
        prefer_smem_carveout=(need_table and table_size >= 4096),
    )
    if fn is None:
        return False

    num_tiles, elems_per_cta = _choose_smem_z_grid(gw_c.device, e_total, elems_per_exp, need_table)
    smem_floats = table_size if need_table else (_SMEM_BLOCK_THREADS if need_scale else 0)
    arg_vals: list[ctypes._SimpleCData] = [
        ctypes.c_void_p(gw_c.data_ptr()),
        ctypes.c_void_p(z_c.data_ptr()),
        ctypes.c_void_p(tbl_c.data_ptr()),
        ctypes.c_void_p(sc_c.data_ptr()),
        ctypes.c_void_p(u_arg.data_ptr()),
        ctypes.c_void_p(clip_arg.data_ptr()),
        ctypes.c_void_p(slots_arg.data_ptr()),
        ctypes.c_void_p(gs_arg.data_ptr()),
        ctypes.c_void_p(gtbl_arg.data_ptr()),
        ctypes.c_void_p(acc_arg.data_ptr()),
        ctypes.c_void_p(gu_arg.data_ptr()),
        ctypes.c_int64(elems_per_exp),
        ctypes.c_int64(elems_per_cta),
    ]
    return _SMEM_RTC.launch(
        gw_c.device,
        fn,
        (int(e_total), int(num_tiles), 1),
        (_SMEM_BLOCK_THREADS, 1, 1),
        int(smem_floats) * 4,
        arg_vals,
    )


# ========================================================================================
# 2. Trellis Table Bank (Global or Per-Part) & Exact Autograd Dequant+STE
# ========================================================================================


def sha256_table(table: torch.Tensor) -> str:
    """Bit-exact SHA-256 hash matching cut/trellis.py:table_hash."""
    return hashlib.sha256(table.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


class TrellisTableBank(nn.Module):
    """Shared FP32 trellis LUTs for b in {2, 3, 4, 5} (61.4 KB total!).

    In `global` scope (default, 0 extra runtime bytes), one instance lives on the root student
    model, replicated across EP ranks. Under EP > 1, call `all_reduce_grads(ep_group)` before
    `optimizer.step()` so every rank keeps bit-identical tables.
    """

    def __init__(self, table_dir: Path, bits: tuple[int, ...] = BIT_WIDTHS, trainable: bool = True):
        super().__init__()
        self.table_dir = Path(table_dir)
        self.bits_tuple = tuple(bits)
        self.tables = nn.ParameterDict()
        for b in bits:
            path = self.table_dir / f"trellis-table-{b}bit.safetensors"
            if not path.exists():
                raise FileNotFoundError(f"missing trellis table: {path}")
            t = load_file(path)["table"].float().contiguous()
            expected_shape = (1 << (STATE_BITS + 1), 1 << (b - 1))
            if tuple(t.shape) != expected_shape:
                raise ValueError(f"{path}: expected shape {expected_shape}, got {tuple(t.shape)}")
            self.tables[str(b)] = nn.Parameter(t, requires_grad=trainable)

    def get(self, bits: int) -> nn.Parameter:
        return self.tables[str(bits)]

    def table_hash(self, bits: int) -> str:
        return sha256_table(self.tables[str(bits)])

    def clip_bound(self, bits: int) -> float:
        """STE saturation clip bound in normalized table units."""
        return float(self.tables[str(bits)].detach().abs().max().item()) + 0.5

    @torch.no_grad()
    def all_reduce_grads(self, group=None, scale: float = 1.0) -> None:
        """Sum replicated table gradients across EP ranks (61.4 KB) and apply optional scaling."""
        for param in self.tables.values():
            if param.grad is None:
                continue
            if dist.is_available() and dist.is_initialized() and group is not None:
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=group)
            if scale != 1.0:
                param.grad.mul_(scale)

    @torch.no_grad()
    def save_tables(self, output_dir: Path) -> dict[int, str]:
        """Write trellis-table-{b}bit.safetensors atomically and return {b: sha256}."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        hashes: dict[int, str] = {}
        for key, param in self.tables.items():
            b = int(key)
            t_cpu = param.detach().cpu().float().contiguous()
            hashes[b] = sha256_table(t_cpu)
            dst = output_dir / f"trellis-table-{b}bit.safetensors"
            partial = dst.with_suffix(".partial")
            save_file({"table": t_cpu}, partial, metadata={"table_sha256": hashes[b]})
            partial.rename(dst)
        return hashes


class _ScatterAssembleBuckets(torch.autograd.Function):
    """Differentiably scatter variable-size bit-width buckets into [E_local, R, C] with 0 extra
    full-layer copies (saves 2.72 GB peak VRAM vs torch.cat + index_select on 128-expert layers)."""

    @staticmethod
    def forward(ctx, num_local_experts: int, slots_tuple: tuple[torch.Tensor, ...], *parts: torch.Tensor) -> torch.Tensor:
        ref = parts[0]
        w_out = torch.empty((num_local_experts, ref.shape[1], ref.shape[2]), dtype=ref.dtype, device=ref.device)
        for slots, part in zip(slots_tuple, parts):
            w_out.index_copy_(0, slots, part)
        ctx.slots_tuple = slots_tuple
        return w_out

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        grads = tuple(grad_w.index_select(0, slots) for slots in ctx.slots_tuple)
        return (None, None, *grads)


def _trellis_bucket_backward(
    grad_w: torch.Tensor,
    flat_table: torch.Tensor,
    scale: torch.Tensor,
    u_lat: torch.Tensor | None,
    z_cached: torch.Tensor | None,
    start_state: torch.Tensor,
    planes: tuple[torch.Tensor, ...] | list[torch.Tensor],
    clip_max: torch.Tensor | None,
    offload_state: object | None,
    columns: int,
    *,
    need_table: bool,
    need_scale: bool,
    need_u_lat: bool,
    local_slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Unified single-bucket Trellis STE backward with optional direct-slot `grad_w` indexing.

    When `local_slots` is provided, `grad_w` is the full `[E_local, R, C]` part gradient and each
    bucket expert `e` reads `grad_w[local_slots[e]]` directly with zero `index_select` copy.
    """
    need_offload = (offload_state is not None) and bool(getattr(offload_state, "enabled", False))
    need_gpu_accum = need_offload and bool(getattr(offload_state, "grad_accum_is_cuda", False))
    need_cpu_accum = need_offload and not need_gpu_accum

    grad_flat_table = (
        torch.zeros(flat_table.shape, dtype=torch.float32, device=flat_table.device) if need_table else None
    )
    grad_scale = torch.empty(scale.shape, dtype=torch.float32, device=scale.device) if need_scale else None
    grad_u_lat = torch.empty(u_lat.shape, dtype=u_lat.dtype, device=u_lat.device) if need_u_lat else None

    if need_table or need_scale or need_u_lat or need_offload:
        e_total = int(scale.shape[0])
        use_slots = local_slots is not None
        clip_t = (
            (clip_max if clip_max is not None else (flat_table.detach().abs().max() + 0.5))
            if need_u_lat
            else None
        )
        gpu_done = False

        # Path 1: Cached z_int16 on GPU (CTA-local SMEM FP32 histogram -> Triton L2-sharded fallback).
        if (
            grad_w.is_cuda
            and z_cached is not None
            and e_total > 0
            and z_cached.numel() > 0
            and (need_table or need_scale or need_u_lat or need_gpu_accum)
        ):
            gw_c = grad_w.contiguous()
            z_c = z_cached.contiguous()
            tbl_c = flat_table.float().contiguous() if need_scale else gw_c
            sc_c = scale.float().contiguous()
            slots_arg = local_slots.to(dtype=torch.int64).contiguous() if use_slots else sc_c
            u_arg = u_lat.contiguous() if need_u_lat else sc_c
            clip_arg = clip_t.float().reshape(1).contiguous() if need_u_lat else sc_c
            if need_scale:
                grad_scale.zero_()
                gs_arg = grad_scale
            else:
                gs_arg = sc_c
            table_size = flat_table.numel()
            gtbl_arg = grad_flat_table if need_table else sc_c
            if need_gpu_accum:
                acc_arg = offload_state.grad_accum
                if acc_arg is None:
                    if hasattr(offload_state, "ensure_gpu_grad_accum"):
                        offload_state.ensure_gpu_grad_accum()
                        acc_arg = offload_state.grad_accum
                    if acc_arg is None:
                        raise torch.OutOfMemoryError("offload_state.grad_accum is None during fallback STE backward")
                if not acc_arg.is_contiguous():
                    raise RuntimeError("offload_state.grad_accum must stay contiguous")
                acc_overwrite = not bool(offload_state.has_grad)
            else:
                acc_arg = gw_c
                acc_overwrite = False
            gu_arg = grad_u_lat if need_u_lat else sc_c
            elems_per_exp = int(z_c.shape[1] * z_c.shape[2])

            if _launch_smem_z_backward(
                gw_c,
                z_c,
                tbl_c,
                sc_c,
                u_arg,
                clip_arg,
                slots_arg,
                gs_arg,
                gtbl_arg,
                acc_arg,
                gu_arg,
                table_size=table_size,
                e_total=e_total,
                elems_per_exp=elems_per_exp,
                need_scale=need_scale,
                need_table=need_table,
                need_accum=need_gpu_accum,
                accum_overwrite=acc_overwrite,
                need_u_lat=need_u_lat,
                use_slots=use_slots,
            ):
                if need_gpu_accum:
                    offload_state.has_grad = True
                gpu_done = True
            elif _HAVE_TRITON and not need_gpu_accum:
                num_parts = _choose_grad_table_num_parts(table_size)
                if need_table:
                    partials = _get_grad_table_partials_buf(gw_c.device, num_parts, table_size)
                    parts_arg = partials
                else:
                    partials = None
                    parts_arg = sc_c
                block_n = 1024
                items_per_prog = 8192
                progs_per_exp = (elems_per_exp + items_per_prog - 1) // items_per_prog
                _trellis_ste_backward_fused_kernel[(e_total, progs_per_exp)](
                    gw_c,
                    z_c,
                    tbl_c,
                    sc_c,
                    u_arg,
                    clip_arg,
                    slots_arg,
                    gs_arg,
                    parts_arg,
                    gu_arg,
                    elems_per_exp,
                    table_size,
                    e_total,
                    NUM_PARTS=num_parts,
                    ITEMS_PER_PROG=items_per_prog,
                    BLOCK_N=block_n,
                    NEED_SCALE=need_scale,
                    NEED_TABLE=need_table,
                    NEED_U_LAT=need_u_lat,
                    USE_SLOTS=use_slots,
                    num_warps=4,
                )
                if partials is not None:
                    grad_flat_table = partials.sum(dim=0)
                gpu_done = True

        # Path 2: Packed bit-planes on GPU (CTA-local SMEM FP32 histogram -> Triton L2-sharded fallback).
        if (
            not gpu_done
            and grad_w.is_cuda
            and STATE_BITS == 8
            and len(planes) in (2, 3, 4, 5)
            and e_total > 0
            and int(start_state.shape[1]) > 0
            and columns > 0
            and (need_table or need_scale or need_u_lat or need_gpu_accum)
        ):
            gw_c = grad_w.contiguous()
            st_c = start_state.contiguous()
            pls_c = [p.contiguous() for p in planes]
            bits_k = len(planes)
            rows_per_exp = int(st_c.shape[1])
            c_bytes = int(pls_c[0].shape[-1])
            tbl_c = flat_table.float().contiguous() if need_scale else gw_c
            sc_c = scale.float().contiguous()
            slots_arg = local_slots.to(dtype=torch.int64).contiguous() if use_slots else sc_c
            u_arg = u_lat.contiguous() if need_u_lat else sc_c
            clip_arg = clip_t.float().reshape(1).contiguous() if need_u_lat else sc_c
            if need_scale:
                grad_scale.zero_()
                gs_arg = grad_scale
            else:
                gs_arg = sc_c
            table_size = flat_table.numel()
            gtbl_arg = grad_flat_table if need_table else sc_c
            if need_gpu_accum:
                acc_arg = offload_state.grad_accum
                if acc_arg is None:
                    if hasattr(offload_state, "ensure_gpu_grad_accum"):
                        offload_state.ensure_gpu_grad_accum()
                        acc_arg = offload_state.grad_accum
                    if acc_arg is None:
                        raise torch.OutOfMemoryError("offload_state.grad_accum is None during fallback STE backward")
                if not acc_arg.is_contiguous():
                    raise RuntimeError("offload_state.grad_accum must stay contiguous")
                acc_overwrite = not bool(offload_state.has_grad)
            else:
                acc_arg = gw_c
                acc_overwrite = False
            gu_arg = grad_u_lat if need_u_lat else sc_c

            if _launch_smem_planes_backward(
                gw_c,
                st_c,
                pls_c,
                tbl_c,
                sc_c,
                u_arg,
                clip_arg,
                slots_arg,
                gs_arg,
                gtbl_arg,
                acc_arg,
                gu_arg,
                bits=bits_k,
                table_size=table_size,
                e_total=e_total,
                rows_per_exp=rows_per_exp,
                c_bytes=c_bytes,
                columns=columns,
                need_scale=need_scale,
                need_table=need_table,
                need_accum=need_gpu_accum,
                accum_overwrite=acc_overwrite,
                need_u_lat=need_u_lat,
                use_slots=use_slots,
            ):
                if need_gpu_accum:
                    offload_state.has_grad = True
                gpu_done = True
            elif _HAVE_TRITON and not need_u_lat:
                p_args = [pls_c[i] if i < bits_k else pls_c[0] for i in range(5)]
                num_parts = _choose_grad_table_num_parts(table_size)
                if need_table:
                    partials = _get_grad_table_partials_buf(gw_c.device, num_parts, table_size)
                    parts_arg = partials
                else:
                    partials = None
                    parts_arg = sc_c
                rows_per_cta = 16
                block_b = 64
                num_row_tiles = (rows_per_exp + rows_per_cta - 1) // rows_per_cta
                grid = (e_total, num_row_tiles)
                _trellis_ste_backward_planes_kernel[grid](
                    gw_c,
                    st_c,
                    p_args[0],
                    p_args[1],
                    p_args[2],
                    p_args[3],
                    p_args[4],
                    tbl_c,
                    sc_c,
                    slots_arg,
                    gs_arg,
                    parts_arg,
                    acc_arg,
                    rows_per_exp,
                    c_bytes,
                    columns,
                    table_size,
                    e_total,
                    BITS=bits_k,
                    NUM_PARTS=num_parts,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_B=block_b,
                    NEED_SCALE=need_scale,
                    NEED_TABLE=need_table,
                    NEED_ACCUM=need_gpu_accum,
                    ACCUM_OVERWRITE=acc_overwrite,
                    USE_SLOTS=use_slots,
                    num_warps=4,
                )
                if need_gpu_accum:
                    offload_state.has_grad = True
                if partials is not None:
                    grad_flat_table = partials.sum(dim=0)
                gpu_done = True

        # Path 2b: When GPU kernel handled grad_table/grad_scale/grad_u_lat but grad_accum lives on CPU
        # (`offload_gpu_grad_accum=False`), stream only `grad_w * scale` chunks to CPU (zero plane unpack!).
        if gpu_done and need_cpu_accum:
            sc_f = scale.float()
            for e0 in range(0, e_total, 16):
                e1 = min(e_total, e0 + 16)
                if use_slots:
                    assert local_slots is not None
                    g_fp32 = grad_w.index_select(0, local_slots[e0:e1]).float()
                else:
                    g_fp32 = grad_w[e0:e1].float()
                g_scaled = g_fp32 * sc_f[e0:e1, None, None]
                offload_state.accumulate_grad_chunk(e0, e1, g_scaled)
                del g_scaled, g_fp32
        elif not gpu_done:
            chunk_e = 16 if (grad_w.is_cuda and need_gpu_accum) else 4
            tbl_f = flat_table.float() if need_scale else None
            sc_f = scale.float() if (need_table or need_u_lat or need_offload) else None
            for e0 in range(0, e_total, chunk_e):
                e1 = min(e_total, e0 + chunk_e)
                z_c = None
                if need_scale or need_table:
                    if z_cached is not None:
                        z_c = z_cached[e0:e1]
                    else:
                        z_c = unpack_planes_to_flat_index(
                            start_state[e0:e1],
                            [p[e0:e1] for p in planes],
                            columns,
                        )
                if use_slots:
                    assert local_slots is not None
                    g_fp32 = grad_w.index_select(0, local_slots[e0:e1]).float()
                else:
                    g_fp32 = grad_w[e0:e1].float()
                if need_scale:
                    assert z_c is not None and tbl_f is not None
                    u_q = tbl_f[z_c.to(torch.int32)]
                    grad_scale[e0:e1] = (g_fp32 * u_q).sum(dim=(1, 2))
                    del u_q
                if need_table or need_u_lat or need_offload:
                    assert sc_f is not None
                    g_scaled = g_fp32 * sc_f[e0:e1, None, None]
                    if need_table:
                        assert z_c is not None
                        grad_flat_table.add_(_scatter_grad_table(z_c, g_scaled, flat_table.numel()))
                    if need_u_lat:
                        assert u_lat is not None and clip_t is not None
                        inside = u_lat[e0:e1].detach().abs() <= clip_t
                        grad_u_lat[e0:e1] = (g_scaled * inside).to(u_lat.dtype)
                        del inside
                    if need_offload:
                        offload_state.accumulate_grad_chunk(e0, e1, g_scaled)
                    del g_scaled
                del g_fp32
                if z_c is not None and z_cached is None:
                    del z_c

    if grad_flat_table is not None:
        grad_flat_table = grad_flat_table.to(flat_table.dtype)
    if grad_scale is not None:
        grad_scale = grad_scale.to(scale.dtype)
    return grad_flat_table, grad_scale, grad_u_lat


class _TrellisDequantSTE(torch.autograd.Function):
    """Exact trellis weight decode with zero-temp fused CUDA forward, chunked <0.5GB backward,
    zero-contention LUT scatter backward, and clipped STE.

    Forward:
        u_q = flat_table[z_int16]            # [E_b, R, C] fp32
        w   = (u_q * scale[:, None, None]).to(out_dtype)
    Backward (chunked over 4 experts at a time to cap VRAM even for E_b=128):
        grad_scale      = sum_{r,c} grad_w * u_q                       (exact)
        grad_flat_table = scatter_add(z_int16, grad_w * scale)         (exact)
        grad_u_lat      = grad_w * scale * (|u_lat| <= clip_max)       (clipped STE)
    """

    @staticmethod
    def forward(
        ctx,
        flat_table: torch.Tensor,
        scale: torch.Tensor,
        u_lat: torch.Tensor | None,
        offload_anchor: torch.Tensor | None,
        z_cached: torch.Tensor | None,
        start_state: torch.Tensor,
        clip_max: torch.Tensor | None,
        predecoded_w: torch.Tensor | None,
        offload_state: object | None,
        out_dtype: torch.dtype,
        columns: int,
        *planes: torch.Tensor,
    ) -> torch.Tensor:
        if predecoded_w is not None:
            w = predecoded_w.view_as(predecoded_w) if predecoded_w.dtype == out_dtype else predecoded_w.to(out_dtype)
        elif z_cached is not None:
            w = _decode_from_z(z_cached, flat_table, scale, out_dtype)
        else:
            w = _decode_from_planes(start_state, list(planes), flat_table, scale, columns, out_dtype)
        ctx.save_for_backward(
            flat_table,
            scale,
            u_lat if u_lat is not None else torch.empty(0),
            z_cached if z_cached is not None else torch.empty(0),
            start_state,
            clip_max if clip_max is not None else torch.empty(0),
            *planes,
        )
        ctx.has_u_lat = u_lat is not None
        ctx.has_offload_anchor = offload_anchor is not None
        ctx.offload_state = offload_state
        ctx.has_z_cached = z_cached is not None
        ctx.has_clip_max = clip_max is not None
        ctx.columns = int(columns)
        ctx.num_planes = len(planes)
        return w

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        saved = ctx.saved_tensors
        flat_table, scale, u_lat, z_cached, start_state, clip_max = saved[:6]
        planes = saved[6:]

        need_table = ctx.needs_input_grad[0]
        need_scale = ctx.needs_input_grad[1]
        need_u_lat = ctx.has_u_lat and ctx.needs_input_grad[2]
        off_st = ctx.offload_state
        defer_tbl = (
            need_table
            and (off_st is not None)
            and bool(getattr(off_st, "enabled", False))
            and bool(getattr(off_st, "grad_accum_is_cuda", False))
            and bool(getattr(off_st, "defer_table_grad", False))
        )

        grad_flat_table, grad_scale, grad_u_lat = _trellis_bucket_backward(
            grad_w,
            flat_table,
            scale,
            u_lat if ctx.has_u_lat else None,
            z_cached if ctx.has_z_cached else None,
            start_state,
            planes,
            clip_max if ctx.has_clip_max else None,
            off_st,
            ctx.columns,
            need_table=(need_table and not defer_tbl),
            need_scale=need_scale,
            need_u_lat=need_u_lat,
            local_slots=None,
        )

        grad_anchor = (
            torch.zeros(1, dtype=torch.float32, device=scale.device)
            if (ctx.has_offload_anchor and ctx.needs_input_grad[3])
            else None
        )
        return (
            grad_flat_table,
            grad_scale,
            grad_u_lat,
            grad_anchor,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            *([None] * ctx.num_planes),
        )


class _TrellisPartDequantSTE(torch.autograd.Function):
    """Zero-copy direct-slot multi-bucket Trellis dequant + STE for `TrellisMoEPart.effective_weight`.

    Allocates ONE `[E_local, R, C]` output buffer in forward (or reuses `predecoded_w` zero-copy),
    decodes each bit-width bucket directly into `w_out[bucket.local_slots]`, and in backward passes
    the full `[E_local, R, C]` `grad_w` + `bucket.local_slots` straight into the fused CUDA/CPU
    bucket backward (eliminating `_ScatterAssembleBuckets` forward scatter + backward `index_select`).
    """

    _N_FIXED_ARGS: int = 8

    @staticmethod
    def forward(
        ctx,
        num_local_experts: int,
        rows: int,
        columns: int,
        out_dtype: torch.dtype,
        predecoded_w: torch.Tensor | None,
        buckets: tuple[TrellisBucket, ...],
        table_bank: TrellisTableBank,
        identity_slots: bool,
        *bucket_inputs: torch.Tensor | None,
    ) -> torch.Tensor:
        single_identity = bool(identity_slots and len(buckets) == 1)
        if predecoded_w is not None:
            w_out = predecoded_w.view_as(predecoded_w) if predecoded_w.dtype == out_dtype else predecoded_w.to(out_dtype)
        elif single_identity:
            b0 = buckets[0]
            flat_tbl0 = bucket_inputs[0]
            sc0 = bucket_inputs[1]
            assert flat_tbl0 is not None and sc0 is not None
            if b0.flat_z is not None:
                w_out = _decode_from_z(b0.flat_z, flat_tbl0, sc0, out_dtype)
            else:
                w_out = _decode_from_planes(b0.start_state, b0.planes_list(), flat_tbl0, sc0, columns, out_dtype)
        else:
            device = buckets[0].scale.device
            w_out = torch.empty((num_local_experts, rows, columns), dtype=out_dtype, device=device)
            for bucket in buckets:
                bucket.decode_into(table_bank, w_out)

        empty_t = torch.empty(0)
        to_save: list[torch.Tensor] = []
        specs: list[tuple[int, int, bool, bool, bool, bool, bool, object | None]] = []
        use_slots = not single_identity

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
                (flat_tbl.detach().abs().max() + 0.5)
                if (has_u_lat and u_lat.requires_grad)
                else None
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
        ctx.specs = tuple(specs)
        ctx.columns = int(columns)
        return w_out

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        saved = ctx.saved_tensors
        specs = ctx.specs
        n_fixed = _TrellisPartDequantSTE._N_FIXED_ARGS

        gw_c: torch.Tensor | None = None
        grads: list[torch.Tensor | None] = []

        for i, (start_idx, num_planes, has_u_lat, has_anchor, has_z, has_clip, use_slots, offload_state) in enumerate(specs):
            in_base = n_fixed + 4 * i
            need_table = ctx.needs_input_grad[in_base + 0]
            need_scale = ctx.needs_input_grad[in_base + 1]
            need_u_lat = has_u_lat and ctx.needs_input_grad[in_base + 2]
            need_anchor = has_anchor and ctx.needs_input_grad[in_base + 3]
            need_offload = (offload_state is not None) and bool(getattr(offload_state, "enabled", False))

            flat_table, scale, u_lat_s, z_s, start_state, clip_s, slots_s = saved[start_idx : start_idx + 7]

            if need_table or need_scale or need_u_lat or need_offload:
                if gw_c is None:
                    gw_c = grad_w.contiguous()
                planes = saved[start_idx + 7 : start_idx + 7 + num_planes]
                defer_tbl = (
                    need_table
                    and need_offload
                    and bool(getattr(offload_state, "grad_accum_is_cuda", False))
                    and bool(getattr(offload_state, "defer_table_grad", False))
                )
                grad_flat_table, grad_scale, grad_u_lat = _trellis_bucket_backward(
                    gw_c,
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
                grad_flat_table = None
                grad_scale = None
                grad_u_lat = None

            grad_anchor = (
                torch.zeros(1, dtype=torch.float32, device=scale.device)
                if need_anchor
                else None
            )
            grads.extend((grad_flat_table, grad_scale, grad_u_lat, grad_anchor))

        return (*([None] * n_fixed), *grads)


def unpack_planes_to_flat_index(
    start_state: torch.Tensor,
    planes: list[torch.Tensor],
    columns: int,
) -> torch.Tensor:
    """Unpack packed bit-planes [E_b, R, C/8] -> int16 flat table index z = (w << (b-1)) | c.

    Uses a zero-temp Triton CUDA kernel when on CUDA (STATE_BITS == 8, b in {2..5}), and a
    zero-int64 vectorized byte-pair unpack on CPU (~10x faster and 4x less RAM than int64).
    """
    bits = len(planes)
    if _HAVE_TRITON and start_state.is_cuda and STATE_BITS == 8 and bits in (2, 3, 4, 5):
        e_b, rows = start_state.shape
        st_c = start_state.contiguous()
        pls_c = [p.contiguous() for p in planes]
        p_args = [pls_c[i] if i < bits else pls_c[0] for i in range(5)]
        c_bytes = pls_c[0].shape[-1]
        z_out = torch.empty((e_b, rows, columns), dtype=torch.int16, device=start_state.device)
        block_b = 64
        grid = (e_b * rows, (c_bytes + block_b - 1) // block_b)
        _trellis_unpack_flat_z_kernel[grid](
            st_c,
            p_args[0],
            p_args[1],
            p_args[2],
            p_args[3],
            p_args[4],
            z_out,
            c_bytes,
            columns,
            BITS=bits,
            BLOCK_B=block_b,
            num_warps=4,
        )
        return z_out

    if STATE_BITS == 8:
        dev = start_state.device
        p0 = planes[0]
        prev = torch.cat([start_state.unsqueeze(-1), p0[..., :-1]], dim=-1)
        pair = (prev.to(torch.int32) << 8) | p0.to(torch.int32)
        shifts_i32 = torch.tensor(UNPACK_SHIFTS, dtype=torch.int32, device=dev)
        shifts_u8 = torch.tensor(UNPACK_SHIFTS, dtype=torch.uint8, device=dev)
        z = (((pair.unsqueeze(-1) >> shifts_i32) & 0x1FF) << (bits - 1)).to(torch.int16)
        for p_idx in range(1, bits):
            cb = ((planes[p_idx].unsqueeze(-1) >> shifts_u8) & 1).to(torch.int16) << (p_idx - 1)
            z |= cb
        return z.reshape(*p0.shape[:-1], -1)[..., :columns].contiguous()

    shifts = torch.tensor(UNPACK_SHIFTS, dtype=torch.uint8, device=start_state.device)
    path_bits = cut_trellis.unpack_bits_device(planes[0], columns, shifts)
    windows = cut_trellis.windows_from_path(start_state, path_bits, STATE_BITS)
    choice = torch.zeros_like(windows)
    for p_idx in range(1, bits):
        choice |= cut_trellis.unpack_bits_device(planes[p_idx], columns, shifts).long() << (p_idx - 1)
    return ((windows << (bits - 1)) | choice).to(torch.int16)


# ========================================================================================
# 3. Fisher-Weighted Viterbi Search (Triton CUDA + Pure PyTorch CPU Fallback)
# ========================================================================================


@torch.no_grad()
def _viterbi_search_weighted_gpu(
    trellis: cut_trellis.Trellis,
    rows: torch.Tensor,  # [R, C] fp32 on CUDA
    weights: torch.Tensor,  # [R, C] fp32 on CUDA
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU Triton Fisher-weighted Viterbi over COMMIT_COLUMNS=128 blocks (no overlap)."""
    from cut.vllm_kernels import trellis_pick_choice, trellis_viterbi_block

    count, columns = rows.shape
    device = rows.device
    commit = cut_trellis.COMMIT_COLUMNS
    scale_bins = (cut_trellis.ERROR_BINS - 1) / (2.0 * cut_trellis.ERROR_RANGE)
    # Single fused GPU finiteness/sign guard (1 sync instead of 3 separate syncs per chunk!).
    bad_inputs = (~torch.isfinite(rows)).any() | (~torch.isfinite(weights)).any() | (weights < 0).any()
    if bool(bad_inputs.item()):
        if not torch.isfinite(rows).all():
            raise ValueError("viterbi_search_weighted received non-finite rows (NaN/Inf would cast to INT32_MIN in Triton)")
        raise ValueError("viterbi_search_weighted received invalid (non-finite or negative) weights")
    error_of_c = trellis.error_of.contiguous()
    windows = torch.empty((count, columns), dtype=torch.int64, device=device)
    choice = torch.empty_like(windows)
    end_state_buf = torch.zeros(count, dtype=torch.int32, device=device)
    top_buf = torch.empty((count, commit, 1 << trellis.state_bits), dtype=torch.uint8, device=device)

    for first in range(0, columns, commit):
        last = min(columns, first + commit)
        block_len = last - first
        block = slice(first, last)
        idx = (
            ((rows[:, block] + cut_trellis.ERROR_RANGE) * scale_bins)
            .round()
            .clamp_(0, cut_trellis.ERROR_BINS - 1)
            .to(torch.int32)
            .contiguous()
        )
        w_blk = weights[:, block].contiguous()
        trellis_viterbi_block(
            idx,
            w_blk,
            error_of_c,
            end_state_buf,
            top_buf[:, :block_len, :],
            windows[:, block],
            commit_len=block_len,
            init_from_end=(first > 0),
            state_bits=trellis.state_bits,
        )
    # Single fused register-level choice pass over the full [R, C] (eliminates 18 x 302 MB FP32 broadcast allocs!).
    trellis_pick_choice(rows, windows, trellis.table, out=choice)
    return windows, choice


@torch.no_grad()
def _viterbi_search_weighted_cpu(
    trellis: cut_trellis.Trellis,
    rows: torch.Tensor,  # [R, C] fp32
    weights: torch.Tensor,  # [R, C] fp32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch Fisher-weighted Viterbi matching cut/trellis.py:Trellis.search."""
    count, columns = rows.shape
    every_row = torch.arange(count, device=rows.device)
    windows = torch.empty((count, columns), dtype=torch.int64, device=rows.device)
    choice = torch.empty_like(windows)
    cost = rows.new_zeros((count, 1 << trellis.state_bits))
    commit = cut_trellis.COMMIT_COLUMNS
    for first in range(0, columns, commit):
        last = min(columns, first + commit)
        came_from_top = []
        for col in range(first, last):
            cost, top = trellis.step(cost, rows[:, col], weight=weights[:, col])
            came_from_top.append(top)
        state = cost.argmin(-1)
        end_state = state
        for col in range(last - 1, first - 1, -1):
            top = came_from_top[col - first][every_row, state].long()
            windows[:, col] = state | (top << trellis.state_bits)
            state = (state >> 1) | (top << (trellis.state_bits - 1))
        block = slice(first, last)
        choice[:, block] = (rows[:, block, None] - trellis.table[windows[:, block]]).abs().argmin(-1)
        cost = torch.full_like(cost, float("inf"))
        cost[every_row, end_state] = 0.0
    return windows, choice


def nearest_lut_intervals(flat_table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed nearest-level cells, indexed by the unsorted LUT code (duplicates share a cell)."""
    levels = flat_table.sort().values
    def boundary(neighbor, lower):
        # Round the exact midpoint *inward* to a representable float target. FastTwoSum
        # also handles widely separated exponents where even the double sum loses bits.
        a, b = flat_table.double() * 0.5, neighbor.double() * 0.5
        big, small = torch.where(a.abs() >= b.abs(), a, b), torch.where(a.abs() >= b.abs(), b, a)
        mid = big + small
        residual = small - (mid - big)
        cut = mid.float()
        outside = (cut.double() < mid) if lower else (cut.double() > mid)
        outside |= (cut.double() == mid) & ((residual > 0) if lower else (residual < 0))
        infinity = torch.full_like(cut, float("inf") if lower else -float("inf"))
        cut = torch.where(outside, torch.nextafter(cut, infinity), cut)
        # No competitor beyond the minimum / maximum LUT entry.
        return torch.where(neighbor == flat_table, -infinity, cut)

    left = (torch.searchsorted(levels, flat_table) - 1).clamp_min(0)
    right = torch.searchsorted(levels, flat_table, right=True).clamp_max(levels.numel() - 1)
    return boundary(levels[left], True), boundary(levels[right], False)


def certified_nearest_rows(
    target: torch.Tensor, old_code: torch.Tensor, intervals: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor | None,
) -> torch.Tensor:
    """Finite inputs, nonnegative weights: no admissible path can strictly improve these rows."""
    code = old_code.int()
    lower, upper = intervals
    nearest = (lower[code] <= target) & (target <= upper[code])
    if weights is not None:
        nearest |= weights == 0
    return nearest.all(dim=-1)


@torch.no_grad()
def viterbi_search_weighted(
    trellis: cut_trellis.Trellis,
    rows: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch Fisher-weighted Viterbi to Triton on CUDA (STATE_BITS=8) or PyTorch on CPU."""
    if weights is None:
        if _HAVE_TRITON and rows.is_cuda and trellis.state_bits == 8:
            weights = torch.ones_like(rows, dtype=torch.float32)
            return _viterbi_search_weighted_gpu(trellis, rows, weights)
        return trellis.search(rows)
    if _HAVE_TRITON and rows.is_cuda and trellis.state_bits == 8:
        return _viterbi_search_weighted_gpu(trellis, rows, weights)
    return _viterbi_search_weighted_cpu(trellis, rows, weights)


# ========================================================================================
# 4. TrellisBucket & TrellisMoEPart Modules
# ========================================================================================


class TrellisBucket(nn.Module):
    """All local experts of one bit-width `b` inside a layer's `gate-up` or `down` part."""

    def __init__(
        self,
        bits: int,
        global_experts: torch.Tensor,  # [E_b] int32
        local_slots: torch.Tensor,  # [E_b] int64 in [0, E_local)
        start_state: torch.Tensor,  # [E_b, R] uint8
        planes: list[torch.Tensor],  # B x [E_b, R, C/8] uint8
        scale: torch.Tensor,  # [E_b] fp32
        columns: int,
        table: torch.Tensor,  # [512, 2^(B-1)] fp32
        *,
        train_codes: bool = True,
        train_scales: bool = True,
        cache_indices: bool = True,
        latent_dtype: torch.dtype = torch.float32,
        offload_u_lat: bool = False,
        offload_precision: str = "int16",
        offload_gpu_grad_accum: bool | None = None,
        offload_use_cpp: bool = False,
        offload_host_owner: bool = True,
        external_code_opt: bool = False,
        per_part_table: bool = False,
        train_table: bool = True,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        self.bits = int(bits)
        self.columns = int(columns)
        self.rows = int(start_state.shape[1])
        self.cache_indices = bool(cache_indices)
        self.per_part_table = bool(per_part_table)
        self.offload_u_lat = bool(offload_u_lat)
        dev = torch.device(device)

        self.register_buffer("global_experts", global_experts.to(device=dev, dtype=torch.int32).contiguous(), persistent=False)
        self.register_buffer("local_slots", local_slots.to(device=dev, dtype=torch.int64).contiguous(), persistent=False)
        self.register_buffer("start_state", start_state.to(device=dev, dtype=torch.uint8).contiguous(), persistent=False)
        planes_dev: list[torch.Tensor] = []
        for p_idx, pl in enumerate(planes):
            pl_d = pl.to(device=dev, dtype=torch.uint8).contiguous()
            self.register_buffer(f"plane_{p_idx}", pl_d, persistent=False)
            planes_dev.append(pl_d)

        self.scale = nn.Parameter(scale.to(device=dev, dtype=torch.float32).clone().contiguous(), requires_grad=train_scales)

        table_dev = table.detach().to(device=dev, dtype=torch.float32).contiguous()
        if per_part_table:
            self.local_table = nn.Parameter(table_dev.clone(), requires_grad=train_table)
        else:
            self.register_parameter("local_table", None)

        if self.cache_indices or (train_codes and not self.offload_u_lat and not external_code_opt):
            z = unpack_planes_to_flat_index(self.start_state, planes_dev, self.columns)
        else:
            z = None

        if self.cache_indices:
            assert z is not None
            self.register_buffer("flat_z", z.contiguous(), persistent=False)
        else:
            self.flat_z = None

        if train_codes and external_code_opt:
            # GPU-resident external code optimizer (e.g. EP2GPUShardedTrellisOptimizer) owns delta_u/m/sv directly:
            # allocate ZERO CPU offload state and ZERO FP32 u_lat, keeping only the 4-byte autograd anchor.
            self.register_parameter("u_lat", None)
            self.offload_state = None
            self._offload_grad_anchor = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=dev), requires_grad=True)
        elif train_codes and self.offload_u_lat:
            self.register_parameter("u_lat", None)
            if offload_use_cpp:
                from heal.cpu_offload import HostBucketState

                use_gpu_ga = True if offload_gpu_grad_accum is None else bool(offload_gpu_grad_accum)
                self.offload_state = HostBucketState(
                    int(self.start_state.shape[0]),
                    self.rows,
                    self.columns,
                    self.bits,
                    precision=offload_precision,
                    gpu_grad_accum=use_gpu_ga,
                    gpu_device=dev,
                    host_optimizer_owner=offload_host_owner,
                )
            else:
                from heal.offload import OffloadedBucketState, resolve_grad_accum_device

                ga_dev = (
                    (dev if offload_gpu_grad_accum else torch.device("cpu"))
                    if offload_gpu_grad_accum is not None
                    else resolve_grad_accum_device(dev)
                )
                self.offload_state = OffloadedBucketState(
                    int(self.start_state.shape[0]),
                    self.rows,
                    self.columns,
                    self.bits,
                    grad_accum_device=ga_dev,
                )
            self._offload_grad_anchor = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=dev), requires_grad=True)
        elif train_codes:
            assert z is not None
            flat_tbl = table_dev.reshape(-1)
            e_b = self.start_state.shape[0]
            u_init = torch.empty((e_b, self.rows, self.columns), dtype=latent_dtype, device=dev)
            for e0 in range(0, e_b, 16):
                e1 = min(e_b, e0 + 16)
                u_init[e0:e1] = flat_tbl[z[e0:e1].to(torch.int32)].to(latent_dtype)
            self.u_lat = nn.Parameter(u_init, requires_grad=True)
            self.offload_state = None
            self.register_parameter("_offload_grad_anchor", None)
        else:
            self.register_parameter("u_lat", None)
            self.offload_state = None
            self.register_parameter("_offload_grad_anchor", None)

    def planes_list(self) -> list[torch.Tensor]:
        return [getattr(self, f"plane_{p}") for p in range(self.bits)]

    def get_flat_z(self) -> torch.Tensor:
        if self.flat_z is not None:
            return self.flat_z
        return unpack_planes_to_flat_index(self.start_state, self.planes_list(), self.columns)

    def get_flat_z_slice(self, e0: int, e1: int) -> torch.Tensor:
        if self.flat_z is not None:
            return self.flat_z[e0:e1]
        return unpack_planes_to_flat_index(
            self.start_state[e0:e1],
            [p[e0:e1] for p in self.planes_list()],
            self.columns,
        )

    def active_table(self, table_bank: TrellisTableBank) -> torch.Tensor:
        return self.local_table if self.local_table is not None else table_bank.get(self.bits)

    def needs_grad(self, table_bank: TrellisTableBank) -> bool:
        if not torch.is_grad_enabled():
            return False
        tbl = self.active_table(table_bank)
        return bool(
            tbl.requires_grad
            or self.scale.requires_grad
            or (self.u_lat is not None and self.u_lat.requires_grad)
            or (self.offload_state is not None and self.offload_state.enabled)
            or (self._offload_grad_anchor is not None and self._offload_grad_anchor.requires_grad)
        )

    def decode(
        self,
        table_bank: TrellisTableBank,
        out_dtype: torch.dtype,
        *,
        predecoded_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tbl = self.active_table(table_bank)
        flat_tbl = tbl.reshape(-1)
        if not self.needs_grad(table_bank):
            if predecoded_w is not None:
                return predecoded_w if predecoded_w.dtype == out_dtype else predecoded_w.to(out_dtype)
            if self.flat_z is not None:
                return _decode_from_z(self.flat_z, flat_tbl, self.scale, out_dtype)
            return _decode_from_planes(self.start_state, self.planes_list(), flat_tbl, self.scale, self.columns, out_dtype)
        # Keep clip_max on-device (0 host syncs) and skip entirely when discrete codes are frozen.
        clip_max_t = (
            (tbl.detach().abs().max() + 0.5)
            if (self.u_lat is not None and self.u_lat.requires_grad)
            else None
        )
        return _TrellisDequantSTE.apply(
            flat_tbl,
            self.scale,
            self.u_lat,
            self._offload_grad_anchor,
            self.flat_z,
            self.start_state,
            clip_max_t,
            predecoded_w,
            self.offload_state,
            out_dtype,
            self.columns,
            *self.planes_list(),
        )

    @torch.no_grad()
    def decode_into(self, table_bank: TrellisTableBank, w_out: torch.Tensor) -> None:
        """Zero-copy no-grad fused decode directly into `w_out[self.local_slots]`."""
        flat_tbl = self.active_table(table_bank).reshape(-1)
        if self.flat_z is not None:
            _decode_from_z(self.flat_z, flat_tbl, self.scale, w_out.dtype, w_out=w_out, local_slots=self.local_slots)
        else:
            _decode_from_planes(
                self.start_state,
                self.planes_list(),
                flat_tbl,
                self.scale,
                self.columns,
                w_out.dtype,
                w_out=w_out,
                local_slots=self.local_slots,
            )

    @torch.no_grad()
    def decode_fp8_into(
        self,
        table_bank: TrellisTableBank,
        w_out_f8: torch.Tensor,
        w_scale_out: torch.Tensor,
    ) -> None:
        """Zero-copy direct-to-FP8 decode into `w_out_f8[local_slots]` + `w_scale_out[local_slots]` (HALF bytes, 0 amax!)."""
        flat_tbl = self.active_table(table_bank).reshape(-1)
        if self.flat_z is not None:
            _decode_from_z(
                self.flat_z,
                flat_tbl,
                self.scale,
                w_out_f8.dtype,
                w_out=w_out_f8,
                local_slots=self.local_slots,
                unscaled_fp8=True,
            )
        else:
            _decode_from_planes(
                self.start_state,
                self.planes_list(),
                flat_tbl,
                self.scale,
                self.columns,
                w_out_f8.dtype,
                w_out=w_out_f8,
                local_slots=self.local_slots,
                unscaled_fp8=True,
            )
        w_scale_out.index_copy_(0, self.local_slots, self.scale.detach().float() * TRELLIS_FP8_INV_GAIN)

    @torch.no_grad()
    def flush_deferred_table_grad(self, table_bank: TrellisTableBank) -> None:
        """Compute exact per-step `grad_table` ONCE from GPU `grad_accum` (32x fewer atomics!)."""
        st = self.offload_state
        if (
            st is None
            or not getattr(st, "enabled", False)
            or not getattr(st, "grad_accum_is_cuda", False)
            or not getattr(st, "defer_table_grad", False)
            or not getattr(st, "has_grad", False)
        ):
            return
        tbl = self.active_table(table_bank)
        if not tbl.requires_grad:
            return
        ga = st.grad_accum
        ones_scale = torch.ones((self.scale.shape[0],), dtype=torch.float32, device=ga.device)
        grad_flat, _, _ = _trellis_bucket_backward(
            ga,
            tbl.reshape(-1),
            ones_scale,
            None,
            self.flat_z,
            self.start_state,
            tuple(self.planes_list()),
            None,
            None,
            self.columns,
            need_table=True,
            need_scale=False,
            need_u_lat=False,
            local_slots=None,
        )
        if grad_flat is not None:
            g = grad_flat.view_as(tbl)
            if tbl.grad is None:
                tbl.grad = g.clone()
            else:
                tbl.grad.add_(g)

    @torch.no_grad()
    def freeze_codes(self, drop_u_lat: bool = False) -> None:
        """Enter Phase 3 frozen-code continuous polish: stop updating discrete codes."""
        if self.u_lat is not None:
            self.u_lat.requires_grad_(False)
            self.u_lat.grad = None
            if drop_u_lat:
                self.register_parameter("u_lat", None)
        if self.offload_state is not None:
            self.offload_state.enabled = False
            self.offload_state.zero_grad()
            if drop_u_lat:
                self.offload_state = None
        if self._offload_grad_anchor is not None:
            self._offload_grad_anchor.requires_grad_(False)
            self._offload_grad_anchor.grad = None

    @torch.no_grad()
    def viterbi_resnap(
        self,
        table: torch.Tensor,
        *,
        fisher_weights: torch.Tensor | None = None,
        proximal_pull: float = 0.15,
        row_slice: slice | None = None,
        expert_indices: list[int] | None = None,
        rows_chunk: int = 32768,
        precomputed_trellis: cut_trellis.Trellis | None = None,
    ) -> dict:
        """Re-snap discrete trellis codes (start_state, plane.*, flat_z) to u_lat via Fisher Viterbi.

        Uses a strict per-row monotonic acceptance guard (`row_err_new < row_err_old`) evaluated
        with exact unbinned error so ERROR_BINS discretization or COMMIT_COLUMNS boundaries can
        NEVER increase any row's error or flip untouched step-0 codes (verified 0/18,432 across b2..b5).
        Reuses `precomputed_trellis` when provided (4 builds per resnap instead of 163) and batches
        all local experts together to saturate GB300 SMs when `row_slice` & `expert_indices` are None.
        """
        if self.u_lat is None or not self.u_lat.requires_grad:
            return {"bits": self.bits, "changed_codes": 0, "checked_codes": 0, "flip_pct": 0.0}
        if not (0.0 <= float(proximal_pull) <= 1.0):
            raise ValueError(f"proximal_pull must be in [0.0, 1.0], got {proximal_pull!r}")

        tbl_f = table.detach().float()
        if not torch.isfinite(tbl_f).all():
            raise ValueError("viterbi_resnap received non-finite trellis table")
        trellis = precomputed_trellis if precomputed_trellis is not None else cut_trellis.Trellis(tbl_f)
        z_old_all = self.get_flat_z()
        flat_tbl = tbl_f.reshape(-1)

        # Fast batched multi-expert path for full-bucket resnap (100% of EP=8 GB300 resnaps: <=36,864 rows,
        # capped at <=65,536 rows so 1x-GPU/CPU 128-expert buckets stay memory-bounded in the per-expert loop).
        if row_slice is None and expert_indices is None and (self.u_lat.shape[0] * self.u_lat.shape[1]) <= 65536:
            e_b, n_r, n_c = self.u_lat.shape
            total_rows = e_b * n_r
            u_target = self.u_lat.detach().float().reshape(total_rows, n_c)
            if not torch.isfinite(u_target).all():
                raise ValueError(f"viterbi_resnap found non-finite u_lat values (bits={self.bits})")
            old_z = z_old_all.reshape(total_rows, n_c)
            old_u_q = flat_tbl[old_z.to(torch.int32)]
            rms_before_sq = float((u_target - old_u_q).square().sum().item())

            if fisher_weights is not None:
                fw_full = fisher_weights.detach().float().reshape(total_rows, n_c)
                if not torch.isfinite(fw_full).all() or (fw_full < 0).any():
                    raise ValueError(f"viterbi_resnap found invalid fisher_weights (bits={self.bits})")
                fw_full = (fw_full / fw_full.mean(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(0.1, 10.0)
            else:
                fw_full = None

            win_parts, ch_parts = [], []
            for r0 in range(0, total_rows, rows_chunk):
                r1 = min(total_rows, r0 + rows_chunk)
                fw_c = None if fw_full is None else fw_full[r0:r1]
                w_c, c_c = viterbi_search_weighted(trellis, u_target[r0:r1], fw_c)
                win_parts.append(w_c)
                ch_parts.append(c_c)
            windows = torch.cat(win_parts, dim=0)
            choice = torch.cat(ch_parts, dim=0)

            new_z = ((windows << (self.bits - 1)) | choice).to(torch.int16)
            new_u_q = flat_tbl[new_z.to(torch.int32)]
            if fw_full is not None:
                row_err_old = (fw_full * (u_target - old_u_q).square()).sum(dim=-1)
                row_err_new = (fw_full * (u_target - new_u_q).square()).sum(dim=-1)
            else:
                row_err_old = (u_target - old_u_q).square().sum(dim=-1)
                row_err_new = (u_target - new_u_q).square().sum(dim=-1)

            accept = row_err_new < row_err_old
            accepted_u_q = torch.where(accept[:, None], new_u_q, old_u_q)
            accepted_z = torch.where(accept[:, None], new_z, old_z)

            rms_after_sq = float((u_target - accepted_u_q).square().sum().item())
            changed_total = int((accepted_z != old_z).sum().item())
            checked_total = int(accepted_z.numel())
            accepted_rows = int(accept.sum().item())

            if accepted_rows > 0:
                mutated = False
                try:
                    st, pls = cut_trellis.pack_code(windows, choice, self.bits)
                    accept_2d = accept.view(e_b, n_r).to(self.start_state.device)
                    mutated = True
                    self.start_state.copy_(torch.where(accept_2d, st.view(e_b, n_r).to(self.start_state.device), self.start_state))
                    for p_idx, pl in enumerate(pls):
                        pl_buf = getattr(self, f"plane_{p_idx}")
                        pl_buf.copy_(torch.where(accept_2d[:, :, None], pl.view(e_b, n_r, -1).to(pl_buf.device), pl_buf))
                    if self.flat_z is not None:
                        self.flat_z.copy_(accepted_z.view(e_b, n_r, n_c))
                    if proximal_pull > 0.0:
                        acc_3d = accept.view(e_b, n_r, 1)
                        pulled = self.u_lat * (1.0 - proximal_pull) + accepted_u_q.view(e_b, n_r, n_c).to(self.u_lat.dtype) * proximal_pull
                        self.u_lat.copy_(torch.where(acc_3d, pulled, self.u_lat))
                finally:
                    if mutated:
                        self._code_version = int(getattr(self, "_code_version", 0)) + 1

            return {
                "bits": self.bits,
                "changed_codes": changed_total,
                "checked_codes": checked_total,
                "flip_pct": 100.0 * changed_total / max(1, checked_total),
                "accepted_rows": accepted_rows,
                "total_rows": total_rows,
                "rms_err_before": math.sqrt(rms_before_sq / max(1, checked_total)),
                "rms_err_after": math.sqrt(rms_after_sq / max(1, checked_total)),
            }

        e_list = list(range(self.u_lat.shape[0])) if expert_indices is None else expert_indices
        r_sl = slice(None) if row_slice is None else row_slice
        changed_total = 0
        checked_total = 0
        accepted_rows = 0
        total_rows = 0
        rms_before_sq = 0.0
        rms_after_sq = 0.0

        any_mutated = False
        try:
            for e_i in e_list:
                u_target = self.u_lat[e_i, r_sl].detach().float()
                if not torch.isfinite(u_target).all():
                    raise ValueError(f"viterbi_resnap found non-finite u_lat values in expert slot {e_i} (bits={self.bits})")
                old_z_e = z_old_all[e_i, r_sl]
                old_u_q = flat_tbl[old_z_e.to(torch.int32)]
                n_rows = u_target.shape[0]
                rms_before_sq += float((u_target - old_u_q).square().sum().item())

                if fisher_weights is not None:
                    fw_full = fisher_weights[e_i, r_sl].detach().float()
                    if not torch.isfinite(fw_full).all() or (fw_full < 0).any():
                        raise ValueError(
                            f"viterbi_resnap found invalid fisher_weights in expert slot {e_i} (bits={self.bits})"
                        )
                    fw_full = (fw_full / fw_full.mean(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(0.1, 10.0)
                else:
                    fw_full = None

                win_parts, ch_parts = [], []
                for r0 in range(0, n_rows, rows_chunk):
                    r1 = min(n_rows, r0 + rows_chunk)
                    fw_c = None if fw_full is None else fw_full[r0:r1]
                    w_c, c_c = viterbi_search_weighted(trellis, u_target[r0:r1], fw_c)
                    win_parts.append(w_c)
                    ch_parts.append(c_c)
                windows = torch.cat(win_parts, dim=0)
                choice = torch.cat(ch_parts, dim=0)

                new_z_e = ((windows << (self.bits - 1)) | choice).to(torch.int16)
                new_u_q = flat_tbl[new_z_e.to(torch.int32)]

                if fw_full is not None:
                    row_err_old = (fw_full * (u_target - old_u_q).square()).sum(dim=-1)
                    row_err_new = (fw_full * (u_target - new_u_q).square()).sum(dim=-1)
                else:
                    row_err_old = (u_target - old_u_q).square().sum(dim=-1)
                    row_err_new = (u_target - new_u_q).square().sum(dim=-1)

                accept = row_err_new < row_err_old
                accepted_u_q = torch.where(accept[:, None], new_u_q, old_u_q)
                accepted_z = torch.where(accept[:, None], new_z_e, old_z_e)

                rms_after_sq += float((u_target - accepted_u_q).square().sum().item())
                changed_total += int((accepted_z != old_z_e).sum().item())
                checked_total += int(accepted_z.numel())
                accepted_rows += int(accept.sum().item())
                total_rows += n_rows

                if accept.any():
                    st, pls = cut_trellis.pack_code(windows, choice, self.bits)
                    st_cur = self.start_state[e_i, r_sl]
                    accept_dev = accept.to(st_cur.device)
                    any_mutated = True
                    self.start_state[e_i, r_sl] = torch.where(accept_dev, st.to(st_cur.device), st_cur)
                    for p_idx, pl in enumerate(pls):
                        pl_buf = getattr(self, f"plane_{p_idx}")
                        pl_cur = pl_buf[e_i, r_sl]
                        pl_buf[e_i, r_sl] = torch.where(accept_dev[:, None], pl.to(pl_cur.device), pl_cur)
                    if self.flat_z is not None:
                        self.flat_z[e_i, r_sl] = accepted_z

                if proximal_pull > 0.0 and accept.any():
                    u_cur = self.u_lat[e_i, r_sl]
                    pulled = u_cur * (1.0 - proximal_pull) + accepted_u_q.to(u_cur.dtype) * proximal_pull
                    self.u_lat[e_i, r_sl] = torch.where(accept[:, None], pulled, u_cur)
        finally:
            if any_mutated:
                self._code_version = int(getattr(self, "_code_version", 0)) + 1

        return {
            "bits": self.bits,
            "changed_codes": changed_total,
            "checked_codes": checked_total,
            "flip_pct": 100.0 * changed_total / max(1, checked_total),
            "accepted_rows": accepted_rows,
            "total_rows": total_rows,
            "rms_err_before": math.sqrt(rms_before_sq / max(1, checked_total)),
            "rms_err_after": math.sqrt(rms_after_sq / max(1, checked_total)),
        }


class TrellisMoEPart(nn.Module):
    """One layer's `gate-up` or `down` experts loaded from Box 12 `fit-{tag}.b{B}.safetensors`.

    Supports both full-layer (128 experts) and EP-sharded local expert ranges `[ep_start, ep_end)`,
    step-level weight caching across Inkling2's 3x loop passes (L6..17), Fisher-weighted Viterbi
    re-snap, and EP-gathered export back to exact Box 12 safetensors.
    """

    def __init__(
        self,
        fit_dir: Path,
        layer: int,
        part: str,
        fit_tag: str,
        table_bank: TrellisTableBank,
        *,
        ep_start: int = 0,
        ep_end: int = 128,
        train_codes: bool = True,
        train_scales: bool = True,
        cache_indices: bool = True,
        latent_dtype: torch.dtype = torch.float32,
        offload_u_lat: bool = False,
        offload_precision: str = "int16",
        offload_gpu_grad_accum: bool | None = None,
        offload_use_cpp: bool = False,
        offload_host_owner: bool = True,
        external_code_opt: bool = False,
        per_part_table: bool = False,
        train_table: bool = True,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        if part not in ("gate-up", "down"):
            raise ValueError(f"part must be 'gate-up' or 'down', got {part!r}")
        self.layer = int(layer)
        self.part = part
        self.fit_tag = fit_tag
        self.ep_start = int(ep_start)
        self.ep_end = int(ep_end)
        self.num_local_experts = self.ep_end - self.ep_start
        self.rows = 0
        self.columns = 0
        self.per_part_table = bool(per_part_table)

        self.buckets = nn.ModuleDict()
        stem = f"layer{self.layer}.{self.part}.fit-{self.fit_tag}"
        files = sorted(Path(fit_dir).glob(f"{stem}.b*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no packed files matching {stem}.b*.safetensors in {fit_dir}")

        seen_local: set[int] = set()
        for path in files:
            b = int(path.name.split(".")[-2][1:])
            with safe_open(path, framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
                expected_hash = meta.get("table_sha256")
                keys = set(sf.keys())
                if "table" in keys:
                    init_table = sf.get_tensor("table").float()
                    if expected_hash and expected_hash != sha256_table(init_table):
                        raise ValueError(f"{path.name}: embedded table_sha256 mismatch")
                else:
                    init_table = table_bank.get(b)
                    actual_hash = table_bank.table_hash(b)
                    if expected_hash and expected_hash != actual_hash:
                        raise ValueError(f"{path.name}: table_sha256 mismatch ({expected_hash} != {actual_hash})")
                experts = sf.get_tensor("experts").to(torch.int32)
                mask = (experts >= self.ep_start) & (experts < self.ep_end)
                if not mask.any():
                    continue
                idx = torch.where(mask)[0]
                local_exp = experts[idx]
                local_slots = (local_exp - self.ep_start).to(torch.int64)
                seen_local.update(local_slots.tolist())
                start_state = sf.get_tensor("start_state")[idx]
                planes = [sf.get_tensor(f"plane.{p}")[idx] for p in range(b)]
                scale = sf.get_tensor("scale")[idx]
                r_file = int(start_state.shape[1])
                c_file = int(planes[0].shape[-1]) * 8
                if self.rows == 0:
                    self.rows = r_file
                    self.columns = c_file
                elif self.rows != r_file or self.columns != c_file:
                    raise ValueError(f"{path.name}: shape ({r_file}, {c_file}) != ({self.rows}, {self.columns})")

            bucket = TrellisBucket(
                bits=b,
                global_experts=local_exp,
                local_slots=local_slots,
                start_state=start_state,
                planes=planes,
                scale=scale,
                columns=self.columns,
                table=init_table,
                train_codes=train_codes,
                train_scales=train_scales,
                cache_indices=cache_indices,
                latent_dtype=latent_dtype,
                offload_u_lat=offload_u_lat,
                offload_precision=offload_precision,
                offload_gpu_grad_accum=offload_gpu_grad_accum,
                offload_use_cpp=offload_use_cpp,
                offload_host_owner=offload_host_owner,
                external_code_opt=external_code_opt,
                per_part_table=per_part_table,
                train_table=train_table,
                device=device,
            )
            self.buckets[str(b)] = bucket

        if len(seen_local) != self.num_local_experts:
            raise ValueError(
                f"{stem}: loaded {len(seen_local)} of {self.num_local_experts} local experts "
                f"for range [{self.ep_start}, {self.ep_end})"
            )

        all_slots = torch.cat([b.local_slots for b in self.buckets.values()], dim=0)
        inv_slots = torch.argsort(all_slots)
        self.register_buffer("inv_slots", inv_slots, persistent=False)
        self._identity_slots = bool(
            len(self.buckets) == 1
            and torch.equal(all_slots, torch.arange(self.num_local_experts, device=all_slots.device, dtype=all_slots.dtype))
        )
        self._step_cached_w: torch.Tensor | None = None
        self._step_cached_raw: torch.Tensor | None = None
        self._step_cached_bf16: torch.Tensor | None = None
        self._step_cached_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        self._step_cached_deepgemm: tuple[torch.Tensor, torch.Tensor] | None = None
        self._deferred_dw_enabled: bool = False
        self._deferred_dw: torch.Tensor | None = None
        self._has_deferred_dw: bool = False
        self._deferred_bucket_flags: tuple[tuple[bool, bool, bool, bool], ...] | None = None

    def clear_step_cache(self) -> None:
        self._step_cached_w = None
        self._step_cached_raw = None
        self._step_cached_bf16 = None
        self._step_cached_fp8 = None
        self._step_cached_deepgemm = None

    def _load_from_state_dict(self, *args, **kwargs):
        self.clear_step_cache()
        super()._load_from_state_dict(*args, **kwargs)

    @torch.no_grad()
    def enable_deferred_dw(self, enabled: bool = True) -> None:
        """Enable once-per-step Trellis STE backward using a single per-part BF16 `_deferred_dw` buffer.

        Replaces per-bucket GPU `offload_state.grad_accum` with ONE contiguous `[E_local, R, C]`
        buffer (`0.00 GB` extra VRAM in Phase 1!) so `_grouped_gemm_dw` accumulates `dW` in-place
        across all microbatches and 3x loop visits, and `trellis_ste_bwd` runs ONCE per step (`16x` fewer!).
        """
        first_bucket = next(iter(self.buckets.values()))
        dev = first_bucket.scale.device
        if enabled:
            for bucket in self.buckets.values():
                st = getattr(bucket, "offload_state", None)
                if st is not None and hasattr(st, "release_gpu_grad_accum"):
                    st.release_gpu_grad_accum()
            if self._deferred_dw is None or self._deferred_dw.device != dev:
                self._deferred_dw = torch.empty(
                    (self.num_local_experts, self.rows, self.columns), dtype=torch.bfloat16, device=dev
                )
            self._deferred_dw_enabled = True
            self._has_deferred_dw = False
            self._deferred_bucket_flags = None
        else:
            self._deferred_dw_enabled = False
            self._deferred_dw = None
            self._has_deferred_dw = False
            self._deferred_bucket_flags = None
            for bucket in self.buckets.values():
                st = getattr(bucket, "offload_state", None)
                if st is not None and hasattr(st, "ensure_gpu_grad_accum"):
                    st.ensure_gpu_grad_accum()

    @torch.no_grad()
    def decode_bf16(
        self,
        table_bank: TrellisTableBank,
        *,
        use_step_cache: bool = False,
    ) -> torch.Tensor:
        """Exact BF16 decode `[E_local, R, C]` with optional step-level cache (cleared on step/resnap/EMA)."""
        if use_step_cache and self._step_cached_bf16 is not None:
            return self._step_cached_bf16
        first_bucket = next(iter(self.buckets.values()))
        device = first_bucket.scale.device
        w = torch.empty((self.num_local_experts, self.rows, self.columns), dtype=torch.bfloat16, device=device)
        for bucket in self.buckets.values():
            bucket.decode_into(table_bank, w)
        if use_step_cache:
            self._step_cached_bf16 = w
        return w

    @torch.no_grad()
    def flush_deferred_dw(
        self,
        table_bank: TrellisTableBank,
        *,
        offload_opt: Any = None,
    ) -> None:
        """Run exact once-per-step Trellis STE backward on accumulated `_deferred_dw`."""
        if not self._deferred_dw_enabled or self._deferred_dw is None:
            return
        dw = self._deferred_dw
        has_dw = bool(self._has_deferred_dw)
        buckets = tuple(self.buckets.values())
        use_slots = not (self._identity_slots and len(buckets) == 1)
        flags = self._deferred_bucket_flags

        if not has_dw:
            # Even if this part saw zero backward visits (e.g., all-pad step), keep DP NCCL reduce in lockstep!
            if offload_opt is not None:
                for bucket in buckets:
                    st = getattr(bucket, "offload_state", None)
                    if st is not None and st.enabled:
                        stage_buf = offload_opt.alloc_deferred_stage_buf(
                            (st.e_b, st.rows, st.columns), dw.device
                        )
                        stage_buf.zero_()
                        offload_opt.submit_deferred_bucket(bucket, st, stage_buf)
            return

        for i, bucket in enumerate(buckets):
            tbl = bucket.active_table(table_bank)
            st = getattr(bucket, "offload_state", None)
            if flags is not None and i < len(flags):
                need_table, need_scale, need_u_lat, need_offload = flags[i]
            else:
                need_table = bool(tbl.requires_grad)
                need_scale = bool(bucket.scale.requires_grad)
                need_u_lat = bool(bucket.u_lat is not None and bucket.u_lat.requires_grad)
                need_offload = bool(st is not None and st.enabled)
            if not (need_table or need_scale or need_u_lat or need_offload):
                continue
            if st is not None and st.active_expert_mask is not None and not any(st.active_expert_mask):
                ctx = getattr(offload_opt, "_deferred_flush_ctx", None) if offload_opt is not None else None
                dp_multi = bool(ctx is not None and (ctx.get("dp_gpu_ws", 1) > 1 or ctx.get("dp_cpu_ws", 1) > 1))
                if not dp_multi:
                    continue

            stage_buf: torch.Tensor | None = None
            off_arg: object | None = None
            if need_offload and st is not None:
                if offload_opt is not None and getattr(st, "deferred_part_mode", False):
                    stage_buf = offload_opt.alloc_deferred_stage_buf((st.e_b, st.rows, st.columns), dw.device)
                    # Lightweight proxy so `_trellis_bucket_backward` writes `g_u_lat = dw[slots] * scale`
                    # straight into `stage_buf` in ONE fused NVRTC CTA-SMEM pass with `accum_overwrite=True`!
                    class _StageOffloadProxy:
                        enabled = True
                        grad_accum_is_cuda = stage_buf.is_cuda
                        grad_accum = stage_buf
                        has_grad = False

                        @staticmethod
                        def accumulate_grad_chunk(e0: int, e1: int, g_scaled: torch.Tensor) -> None:
                            stage_buf[e0:e1].copy_(g_scaled.to(stage_buf.dtype))
                            _StageOffloadProxy.has_grad = True

                    off_arg = _StageOffloadProxy()
                else:
                    off_arg = st

            clip_t = (tbl.detach().abs().max() + 0.5) if need_u_lat else None
            g_tbl, g_sc, g_u = _trellis_bucket_backward(
                dw,
                tbl.reshape(-1),
                bucket.scale,
                bucket.u_lat if need_u_lat else None,
                bucket.flat_z,
                bucket.start_state,
                tuple(bucket.planes_list()),
                clip_t,
                off_arg,
                self.columns,
                need_table=need_table,
                need_scale=need_scale,
                need_u_lat=need_u_lat,
                local_slots=bucket.local_slots if use_slots else None,
            )
            if g_tbl is not None:
                gt = g_tbl.view_as(tbl)
                if tbl.grad is None:
                    tbl.grad = gt.clone()
                else:
                    tbl.grad.add_(gt)
            if g_sc is not None:
                if bucket.scale.grad is None:
                    bucket.scale.grad = g_sc.clone()
                else:
                    bucket.scale.grad.add_(g_sc)
            if g_u is not None and bucket.u_lat is not None:
                if bucket.u_lat.grad is None:
                    bucket.u_lat.grad = g_u.clone()
                else:
                    bucket.u_lat.grad.add_(g_u)
            if stage_buf is not None and offload_opt is not None and st is not None:
                offload_opt.submit_deferred_bucket(bucket, st, stage_buf)

        self._has_deferred_dw = False
        self._deferred_bucket_flags = None

    @torch.no_grad()
    def decode_fp8(
        self,
        table_bank: TrellisTableBank,
        *,
        use_step_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Direct-to-FP8 decode `(w_f8 [E_local, R, C] float8_e4m3fn, w_scale [E_local] fp32)`.

        Writes HALF the bytes of BF16 with ZERO amax scan (unscaled LUT * 64 -> E4M3FN normal range,
        effective per-expert scale = `bucket.scale / 64.0`). When `use_step_cache=True`, caches the
        decoded FP8 tensor across all microbatches, 3x loop passes, and AC recomputes until
        `clear_step_cache()` is called after `optimizer.step()` / `resnap()`.
        """
        if use_step_cache and self._step_cached_fp8 is not None:
            return self._step_cached_fp8
        first_bucket = next(iter(self.buckets.values()))
        device = first_bucket.scale.device
        w_f8 = torch.empty((self.num_local_experts, self.rows, self.columns), dtype=torch.float8_e4m3fn, device=device)
        w_scale = torch.empty((self.num_local_experts,), dtype=torch.float32, device=device)
        for bucket in self.buckets.values():
            bucket.decode_fp8_into(table_bank, w_f8, w_scale)
        res = (w_f8, w_scale)
        if use_step_cache:
            self._step_cached_fp8 = res
        return res

    @torch.no_grad()
    def decode_deepgemm(self, table_bank: TrellisTableBank) -> tuple[torch.Tensor, torch.Tensor]:
        """Share one 128x128-scaled [expert, out, in] bank across NT, NN and step visits."""
        from b200.deepgemm import MOE_ALIGNMENT, pack_trellis_bucket, pack_weight_into, weight_buffers

        if self._step_cached_deepgemm is None:
            device = next(iter(self.buckets.values())).scale.device
            out = weight_buffers(device, self.num_local_experts, self.rows, self.columns, MOE_ALIGNMENT)
            if device.type == "cuda":
                for bucket in self.buckets.values():
                    pack_trellis_bucket(bucket, table_bank, out)
            else:
                pack_weight_into(self.decode_bf16(table_bank), out)
            self._step_cached_deepgemm = out
        return self._step_cached_deepgemm

    def effective_weight(
        self,
        table_bank: TrellisTableBank,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        nemo_layout: bool = False,
        use_step_cache: bool = False,
    ) -> torch.Tensor:
        """Assemble local experts' effective weight [E_local, R, C] (or .mT [E_local, C, R] for NeMo)."""
        any_grad = torch.is_grad_enabled() and any(b.needs_grad(table_bank) for b in self.buckets.values())
        if use_step_cache and self._step_cached_w is not None:
            w = self._step_cached_w
            if (not any_grad) or w.requires_grad:
                if w.dtype != out_dtype:
                    w = w.to(out_dtype)
                return w.mT if nemo_layout else w

        first_bucket = next(iter(self.buckets.values()))
        device = first_bucket.scale.device
        if not any_grad:
            if use_step_cache and self._step_cached_raw is not None:
                w = self._step_cached_raw
                if w.dtype != out_dtype:
                    w = w.to(out_dtype)
                return w.mT if nemo_layout else w
            w = torch.empty((self.num_local_experts, self.rows, self.columns), dtype=out_dtype, device=device)
            for bucket in self.buckets.values():
                bucket.decode_into(table_bank, w)
            if use_step_cache:
                self._step_cached_raw = w
            return w.mT if nemo_layout else w

        # Grad-enabled path: single zero-copy multi-bucket STE node decoding directly into ONE
        # `[E_local, R, C]` buffer (or reusing `raw_cache` zero-copy on reentrant AC), and reading
        # `grad_w` directly via `bucket.local_slots` in backward with zero `index_select` copies.
        raw_cache = self._step_cached_raw if use_step_cache else None
        buckets = tuple(self.buckets.values())
        bucket_inputs: list[torch.Tensor | None] = []
        for bucket in buckets:
            flat_tbl = bucket.active_table(table_bank).reshape(-1)
            bucket_inputs.extend((flat_tbl, bucket.scale, bucket.u_lat, bucket._offload_grad_anchor))

        w = _TrellisPartDequantSTE.apply(
            self.num_local_experts,
            self.rows,
            self.columns,
            out_dtype,
            raw_cache,
            buckets,
            table_bank,
            self._identity_slots,
            *bucket_inputs,
        )

        if use_step_cache and raw_cache is None:
            self._step_cached_w = w
        return w.mT if nemo_layout else w

    def parameter_groups(
        self,
        base_lr_2b: float,
        scale_lr: float,
        table_lr: float | None = None,
    ) -> list[dict]:
        """Bit-width-calibrated optimizer param groups for this part."""
        groups: list[dict] = []
        for key, bucket in self.buckets.items():
            b = int(key)
            if bucket.u_lat is not None and bucket.u_lat.requires_grad:
                groups.append(
                    {
                        "params": [bucket.u_lat],
                        "lr": float(base_lr_2b) * BIT_LR_MULTIPLIERS[b],
                        "weight_decay": 0.0,
                        "name": f"L{self.layer}.{self.part}.b{b}.u_lat",
                        "trellis_kind": "u_lat",
                    }
                )
            if bucket.scale.requires_grad:
                groups.append(
                    {
                        "params": [bucket.scale],
                        "lr": float(scale_lr),
                        "weight_decay": 0.0,
                        "name": f"L{self.layer}.{self.part}.b{b}.scale",
                        "trellis_kind": "scale",
                    }
                )
            if bucket.local_table is not None and bucket.local_table.requires_grad:
                groups.append(
                    {
                        "params": [bucket.local_table],
                        "lr": float(table_lr if table_lr is not None else scale_lr),
                        "weight_decay": 0.0,
                        "name": f"L{self.layer}.{self.part}.b{b}.table",
                        "trellis_kind": "table",
                    }
                )
        return groups

    @torch.no_grad()
    def freeze_codes(self, drop_u_lat: bool = False) -> None:
        for bucket in self.buckets.values():
            bucket.freeze_codes(drop_u_lat=drop_u_lat)

    @torch.no_grad()
    def resnap(
        self,
        table_bank: TrellisTableBank,
        optimizer_state: dict | None = None,
        *,
        proximal_pull: float = 0.15,
        use_fisher: bool = True,
        trellis_cache: dict[int, cut_trellis.Trellis] | None = None,
    ) -> list[dict]:
        """Re-snap every bit bucket in this part using optional AdamW Fisher weights."""
        reports = []
        for key, bucket in self.buckets.items():
            tbl = bucket.active_table(table_bank)
            cached_t = (
                trellis_cache.get(bucket.bits)
                if (trellis_cache is not None and bucket.local_table is None)
                else None
            )
            if bucket.offload_state is not None and bucket.offload_state.enabled:
                rep = bucket.offload_state.viterbi_resnap_streaming(
                    bucket,
                    tbl,
                    proximal_pull=proximal_pull,
                    use_fisher=use_fisher,
                    precomputed_trellis=cached_t,
                )
                reports.append(rep)
                continue
            if bucket.u_lat is None or not bucket.u_lat.requires_grad:
                continue
            fw = None
            if use_fisher and optimizer_state is not None and bucket.u_lat in optimizer_state:
                st = optimizer_state[bucket.u_lat]
                if "exp_avg_sq" in st:
                    fw = st["exp_avg_sq"].float().sqrt()
            rep = bucket.viterbi_resnap(
                tbl,
                fisher_weights=fw,
                proximal_pull=proximal_pull,
                precomputed_trellis=cached_t,
            )
            reports.append(rep)
        return reports

    @torch.no_grad()
    def export_to_dir(
        self,
        output_dir: Path,
        table_bank: TrellisTableBank,
        *,
        ep_group=None,
        write: bool = True,
    ) -> list[Path]:
        """Write exact Box 12 `layerL.PART.fit-TAG.bB.safetensors` files.

        Under EP > 1 (`ep_group is not None`), gathers every rank's local bit buckets via
        `dist.all_gather_object` on CPU tensors so rank 0 (`write=True`) writes the complete
        128-expert bucket files in sorted expert-ID order, matching Box 12 bit-for-bit.
        """
        local_payload: dict[int, dict[str, torch.Tensor]] = {}
        for key, bucket in self.buckets.items():
            b = int(key)
            entry = {
                "experts": bucket.global_experts.detach().cpu().to(torch.int32).contiguous(),
                "start_state": bucket.start_state.detach().cpu().to(torch.uint8).contiguous(),
                "scale": bucket.scale.detach().cpu().float().contiguous(),
            }
            for p_idx, pl in enumerate(bucket.planes_list()):
                entry[f"plane.{p_idx}"] = pl.detach().cpu().to(torch.uint8).contiguous()
            if bucket.local_table is not None:
                entry["table"] = bucket.local_table.detach().cpu().float().contiguous()
            local_payload[b] = entry

        if dist.is_available() and dist.is_initialized() and ep_group is not None and dist.get_world_size(ep_group) > 1:
            gathered: list[dict[int, dict[str, torch.Tensor]]] = [None] * dist.get_world_size(ep_group)  # type: ignore[list-item]
            dist.all_gather_object(gathered, local_payload, group=ep_group)
        else:
            gathered = [local_payload]

        if not write:
            return []

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"layer{self.layer}.{self.part}.fit-{self.fit_tag}"

        merged_by_b: dict[int, list[dict[str, torch.Tensor]]] = {}
        for rank_dict in gathered:
            for b, entry in rank_dict.items():
                merged_by_b.setdefault(b, []).append(entry)

        written: list[Path] = []
        for b in sorted(merged_by_b):
            parts = merged_by_b[b]
            experts = torch.cat([p["experts"] for p in parts], dim=0)
            order = torch.argsort(experts)
            tensors: dict[str, torch.Tensor] = {
                "experts": experts[order].contiguous(),
                "start_state": torch.cat([p["start_state"] for p in parts], dim=0)[order].contiguous(),
                "scale": torch.cat([p["scale"] for p in parts], dim=0)[order].contiguous(),
            }
            for p_idx in range(b):
                tensors[f"plane.{p_idx}"] = torch.cat([p[f"plane.{p_idx}"] for p in parts], dim=0)[order].contiguous()
            if "table" in parts[0]:
                tbl = parts[0]["table"]
                tensors["table"] = tbl
                thash = sha256_table(tbl)
            else:
                thash = table_bank.table_hash(b)
            dst = output_dir / f"{stem}.b{b}.safetensors"
            partial = dst.with_suffix(".partial")
            save_file(tensors, partial, metadata={"table_sha256": thash})
            partial.rename(dst)
            written.append(dst)
        return written


# ========================================================================================
# 5. Block6DenseLinear Module (dense.fit-attn-b6-out-b6.safetensors)
# ========================================================================================


class Block6DenseLinear(nn.Module):
    """Exact block6 quantized dense matrix (`int8` codes in [-31, 31] + FP16-STE per-32 scales)."""

    def __init__(
        self,
        dense_path: Path,
        tensor_name: str,
        *,
        train_scales: bool = False,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        self.tensor_name = tensor_name
        with safe_open(dense_path, framework="pt", device="cpu") as sf:
            numbers = sf.get_tensor(f"{tensor_name}.numbers")
            scales = sf.get_tensor(f"{tensor_name}.scales")
            self.grid_meta = (sf.metadata() or {}).get(f"{tensor_name}.grid", "block6")
        self.register_buffer("numbers", numbers.to(torch.int8).to(device), persistent=False)
        self.scales = nn.Parameter(scales.float().clone().to(device), requires_grad=train_scales)

    def effective_weight(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Reconstruct exact block6 weight using FP16-rounded scales (STE in backward)."""
        if self.scales.requires_grad:
            scales_fp16 = self.scales + (self.scales.half().float() - self.scales).detach()
        else:
            scales_fp16 = self.scales.half().float()
        w = (self.numbers.float().unflatten(-1, (scales_fp16.shape[-1], -1)) * scales_fp16[..., None]).reshape(
            self.numbers.shape
        )
        return w.to(out_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(x.dtype))

    @torch.no_grad()
    def export_tensors(self) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        tensors = {
            f"{self.tensor_name}.numbers": self.numbers.detach().cpu().to(torch.int8).contiguous(),
            f"{self.tensor_name}.scales": self.scales.detach().cpu().half().contiguous(),
        }
        meta = {f"{self.tensor_name}.grid": self.grid_meta}
        return tensors, meta


def iter_trellis_parts(model: nn.Module) -> Iterable[TrellisMoEPart]:
    """Yield every TrellisMoEPart attached anywhere inside `model`."""
    for module in model.modules():
        if isinstance(module, TrellisMoEPart):
            yield module

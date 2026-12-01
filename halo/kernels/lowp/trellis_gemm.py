"""Fused Triton tile-decode Trellis grouped GEMM and PV-Trellis STE autograd kernels.

Serving path:
- ``_trellis_grouped_gemm_fwd_kernel`` decodes each ``[BLOCK_N, BLOCK_K]`` tile directly from
  packed 2–5 bit Trellis bitplanes + ``start_state`` inside registers/SRAM and feeds it straight
  into ``tl.dot`` without ever materializing a full ``[E, N, K]`` BF16 expert bank in HBM.
- Because ``BLOCK_K = 32`` is an exact multiple of 8 columns (``BLOCK_B = 4`` packed bytes) and
  ``STATE_BITS = 8``, every K-tile decodes independently in O(1) using ``start_state`` at byte 0
  and ``p0[..., b - 1]`` for ``b > 0``.
- ``trellis_mixed_grouped_gemm_forward`` dispatches mixed-bit expert banks (``b in {2, 3, 4, 5}``)
  directly into a single ``[total_rows, N]`` output tensor.

Training / healing path:
- ``_trellis_decode_fused_kernel`` / ``_trellis_lut_scale_kernel`` decode packed planes or cached
  ``int16`` flat indices with zero temporary buffers.
- ``_trellis_grad_table_scatter_kernel`` accumulates codebook gradients across 128 L2-resident
  partitions to avoid global atomic contention (with exact ``torch.bincount`` CPU fallback).
- ``TrellisDequantSTE`` and ``ScatterAssembleBuckets`` provide bounded-VRAM clipped STE backward.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.frozen_grouped_gemm import _build_grouped_tiles_kernel
from halo.kernels.lowp.trellis_codebook import (
    BIT_WIDTHS,
    STATE_BITS,
    unpack_planes_to_flat_index,
)

TRELLIS_GEMM_BLOCK_M: int = 64
TRELLIS_GEMM_BLOCK_N: int = 64
TRELLIS_GEMM_BLOCK_K: int = 32  # 4 packed bytes per K-tile; divides 64, 1152, 2304, 4608, etc.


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
    """Accumulate ``grad_table`` into ``NUM_PARTS`` L2-resident partitions (128x less atomic contention)."""
    pid = tl.program_id(0).to(tl.int64)
    part_id = pid % NUM_PARTS
    part_base = partials_ptr + part_id * table_size
    start = pid * ITEMS_PER_PROG
    for offset in range(0, ITEMS_PER_PROG, BLOCK_N):
        offs = start + offset + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elements
        z = tl.load(z_ptr + offs, mask=mask, other=0).to(tl.int64)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.atomic_add(part_base + z, g, mask=mask)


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
):
    """Fused bitplane unpack + LUT + per-expert scale -> ``w_out`` (0 temporary buffers)."""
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
    u_q = tl.load(table_ptr + z, mask=c_mask, other=0.0).to(tl.float32)

    exp_id = row_id // rows_per_exp
    r_in_exp = row_id - exp_id * rows_per_exp
    s = tl.load(scale_ptr + exp_id).to(tl.float32)
    w = u_q * s

    if USE_SLOTS:  # noqa: SIM108
        dst_exp = tl.load(slots_ptr + exp_id).to(tl.int64)
    else:
        dst_exp = exp_id
    dst_row = dst_exp * rows_per_exp + r_in_exp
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
):
    """Fused cached ``int16`` flat-z LUT + per-expert scale -> ``w_out`` (0 temporary buffers)."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask = offs < n_elements
    z = tl.load(z_ptr + offs, mask=mask, other=0).to(tl.int32)
    u_q = tl.load(table_ptr + z, mask=mask, other=0.0).to(tl.float32)
    exp_id = offs // elems_per_exp
    s = tl.load(scale_ptr + exp_id, mask=mask, other=0.0).to(tl.float32)
    w = u_q * s
    if USE_SLOTS:
        rem = offs - exp_id * elems_per_exp
        dst_exp = tl.load(slots_ptr + exp_id, mask=mask, other=0).to(tl.int64)
        dst_offs = dst_exp * elems_per_exp + rem
    else:
        dst_offs = offs
    tl.store(w_out_ptr + dst_offs, w.to(w_out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["total_rows", "N", "K", "c_bytes", "stride_xm", "stride_xk", "stride_ym", "stride_yn"])
def _trellis_grouped_gemm_fwd_kernel(
    x_ptr,
    start_ptr,
    p0_ptr,
    p1_ptr,
    p2_ptr,
    p3_ptr,
    p4_ptr,
    table_ptr,
    scale_ptr,
    tile_expert_ptr,
    tile_start_ptr,
    tile_end_ptr,
    y_ptr,
    total_rows,
    N,
    K,
    c_bytes,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yn,
    BITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_IEEE_DOT: tl.constexpr,
):
    """Fused on-the-fly Trellis tile-decode grouped GEMM: ``Y[m, n] = sum_k X[m, k] * W_e[n, k]``.

    Each program computes one ``[BLOCK_M, BLOCK_N]`` output tile for a single expert from
    ``(tile_expert, tile_start, tile_end)``, decoding ``[BLOCK_N, BLOCK_K]`` packed Trellis weights
    on the fly without materializing unpacked BF16 expert banks.
    """
    tile_id = tl.program_id(0).to(tl.int64)
    n_block = tl.program_id(1).to(tl.int64)

    expert_id = tl.load(tile_expert_ptr + tile_id).to(tl.int64)
    if expert_id < 0:
        return

    row_start = tl.load(tile_start_ptr + tile_id).to(tl.int64)
    row_end = tl.load(tile_end_ptr + tile_id).to(tl.int64)

    m_offs = row_start + tl.arange(0, BLOCK_M).to(tl.int64)
    n_offs = n_block * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m_mask = (m_offs < row_end) & (m_offs < total_rows)
    n_mask = n_offs < N

    BLOCK_B: tl.constexpr = BLOCK_K // 8
    b_local = tl.arange(0, BLOCK_B).to(tl.int64)
    bit_idx = tl.arange(0, 8)
    shifts = (7 - bit_idx).to(tl.int32)

    exp_n_rows = expert_id * N + n_offs
    row_b_base = exp_n_rows * c_bytes
    start_b = tl.load(start_ptr + exp_n_rows, mask=n_mask, other=0).to(tl.int32)
    exp_scale = tl.load(scale_ptr + expert_id).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    act_dtype = x_ptr.dtype.element_ty

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    for k_tile in range(0, num_k_tiles):
        k_base = (tl.full((), 0, tl.int64) + k_tile) * BLOCK_K
        k_offs = k_base + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < K

        x_tile = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )

        b_offs = (tl.full((), 0, tl.int64) + k_tile) * BLOCK_B + b_local
        b_mask = b_offs < c_bytes
        nb_mask = n_mask[:, None] & b_mask[None, :]

        cur = tl.load(p0_ptr + row_b_base[:, None] + b_offs[None, :], mask=nb_mask, other=0).to(tl.int32)
        prev_b = tl.maximum(b_offs - 1, 0)
        prev_load = tl.load(
            p0_ptr + row_b_base[:, None] + prev_b[None, :],
            mask=nb_mask & (b_offs[None, :] > 0),
            other=0,
        ).to(tl.int32)
        prev = tl.where(b_offs[None, :] == 0, start_b[:, None], prev_load)
        pair = (prev << 8) | cur

        win = (pair[:, :, None] >> shifts[None, None, :]) & 0x1FF
        z = win << (BITS - 1)
        if BITS >= 2:
            p1 = tl.load(p1_ptr + row_b_base[:, None] + b_offs[None, :], mask=nb_mask, other=0).to(tl.int32)
            z = z | ((p1[:, :, None] >> shifts[None, None, :]) & 1)
        if BITS >= 3:
            p2 = tl.load(p2_ptr + row_b_base[:, None] + b_offs[None, :], mask=nb_mask, other=0).to(tl.int32)
            z = z | (((p2[:, :, None] >> shifts[None, None, :]) & 1) << 1)
        if BITS >= 4:
            p3 = tl.load(p3_ptr + row_b_base[:, None] + b_offs[None, :], mask=nb_mask, other=0).to(tl.int32)
            z = z | (((p3[:, :, None] >> shifts[None, None, :]) & 1) << 2)
        if BITS >= 5:
            p4 = tl.load(p4_ptr + row_b_base[:, None] + b_offs[None, :], mask=nb_mask, other=0).to(tl.int32)
            z = z | (((p4[:, :, None] >> shifts[None, None, :]) & 1) << 3)

        z_2d = tl.reshape(z, (BLOCK_N, BLOCK_K))
        u_q = tl.load(table_ptr + z_2d, mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        w_tile = (u_q * exp_scale).to(act_dtype)

        if USE_IEEE_DOT:
            acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc, input_precision="ieee")
        else:
            acc = tl.dot(x_tile, tl.trans(w_tile), acc=acc)

    tl.store(
        y_ptr + m_offs[:, None] * stride_ym + n_offs[None, :] * stride_yn,
        acc.to(y_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def decode_from_planes(
    start_state: torch.Tensor,
    planes: list[torch.Tensor],
    flat_table: torch.Tensor,
    scale: torch.Tensor,
    columns: int,
    out_dtype: torch.dtype,
    *,
    w_out: torch.Tensor | None = None,
    local_slots: torch.Tensor | None = None,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """Decode packed uint8 planes ``[E_b, R, C_bytes]`` -> ``[E_b, R, C]`` (or scatter into ``w_out[local_slots]``)."""
    e_b, rows = start_state.shape
    bits = len(planes)
    if bits not in BIT_WIDTHS:
        raise ValueError(f"bits must be in {BIT_WIDTHS}, got {bits}")
    if w_out is None:
        w_out = torch.empty((e_b, rows, columns), dtype=out_dtype, device=start_state.device)
        use_slots = False
        slots_arg = start_state
    else:
        if local_slots is None:
            raise ValueError("local_slots is required when w_out is provided")
        use_slots = True
        slots_arg = local_slots.contiguous()

    if use_triton is None:
        use_triton = start_state.is_cuda

    if use_triton and STATE_BITS == 8:
        st_c = start_state.contiguous()
        pls_c = [p.contiguous() for p in planes]
        p_args = [pls_c[i] if i < bits else pls_c[0] for i in range(5)]
        c_bytes = pls_c[0].shape[-1]
        tbl_c = flat_table.float().contiguous()
        sc_c = scale.float().contiguous()
        n_rows = e_b * rows
        block_b = 64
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
            num_warps=4,
        )
        return w_out

    z = unpack_planes_to_flat_index(start_state, planes, columns, use_triton=False)
    w = (flat_table.float()[z.to(torch.int32)] * scale.float()[:, None, None]).to(out_dtype)
    if use_slots:
        w_out.index_copy_(0, local_slots, w)
        return w_out
    return w


def decode_from_z(
    z_int16: torch.Tensor,
    flat_table: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    w_out: torch.Tensor | None = None,
    local_slots: torch.Tensor | None = None,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """Decode cached ``int16`` flat indices ``[E_b, R, C]`` -> ``[E_b, R, C]`` (or scatter into ``w_out``)."""
    e_b, rows, columns = z_int16.shape
    if w_out is None:
        w_out = torch.empty((e_b, rows, columns), dtype=out_dtype, device=z_int16.device)
        use_slots = False
        slots_arg = z_int16
    else:
        if local_slots is None:
            raise ValueError("local_slots is required when w_out is provided")
        use_slots = True
        slots_arg = local_slots.contiguous()

    if use_triton is None:
        use_triton = z_int16.is_cuda

    if use_triton:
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
            num_warps=4,
        )
        return w_out

    w = (flat_table.float()[z_int16.to(torch.int32)] * scale.float()[:, None, None]).to(out_dtype)
    if use_slots:
        w_out.index_copy_(0, local_slots, w)
        return w_out
    return w


def scatter_grad_table(
    z_int16: torch.Tensor,
    g_scaled_fp32: torch.Tensor,
    table_size: int,
    *,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """Exact sum of ``g_scaled_fp32`` grouped by flat LUT index ``z_int16 in [0, table_size)``."""
    z_flat = z_int16.reshape(-1)
    g_flat = g_scaled_fp32.reshape(-1)
    if use_triton is None:
        use_triton = z_flat.is_cuda and z_flat.numel() >= 65536
    if use_triton:
        z_c = z_flat.contiguous()
        g_c = g_flat.float().contiguous()
        n_elements = z_c.numel()
        num_parts = 128
        block_n = 1024
        items_per_prog = 8192
        grid = (max(1, (n_elements + items_per_prog - 1) // items_per_prog),)
        partials = torch.zeros((num_parts, table_size), dtype=torch.float32, device=z_c.device)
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


def build_trellis_grouped_tiles(
    offs: torch.Tensor,
    total_rows: int,
    *,
    block_m: int = TRELLIS_GEMM_BLOCK_M,
    use_triton: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(tile_expert, tile_start, tile_end)`` descriptors on-device with zero host sync."""
    if offs.ndim != 1:
        raise ValueError(f"offs must be 1-D [E], got shape {tuple(offs.shape)}")
    num_experts = int(offs.shape[0])
    max_tiles = (total_rows + block_m - 1) // block_m + num_experts
    if max_tiles == 0:
        empty_i32 = torch.empty(0, dtype=torch.int32, device=offs.device)
        empty_i64 = torch.empty(0, dtype=torch.int64, device=offs.device)
        return empty_i32, empty_i64, empty_i64

    if use_triton is None:
        use_triton = offs.is_cuda

    if use_triton:
        tile_expert = torch.full((max_tiles,), -1, dtype=torch.int32, device=offs.device)
        tile_start = torch.zeros((max_tiles,), dtype=torch.int64, device=offs.device)
        tile_end = torch.zeros((max_tiles,), dtype=torch.int64, device=offs.device)
        _build_grouped_tiles_kernel[(1,)](
            offs.contiguous(),
            tile_expert,
            tile_start,
            tile_end,
            num_experts,
            total_rows,
            max_tiles,
            BLOCK_M=block_m,
            num_warps=1,
        )
        return tile_expert, tile_start, tile_end

    # CPU reference builder mirroring _build_grouped_tiles_kernel's exact int64 clamping.
    offs_list = offs.detach().to(torch.int64).cpu().tolist()
    exp_ids: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    prev_end = 0
    for e, raw_end in enumerate(offs_list):
        end = min(max(int(raw_end), prev_end), total_rows)
        count = end - prev_end
        if count > 0:
            n_tiles = (count + block_m - 1) // block_m
            for t in range(n_tiles):
                rs = prev_end + t * block_m
                re = min(rs + block_m, end)
                exp_ids.append(e)
                starts.append(rs)
                ends.append(re)
        prev_end = end
    return (
        torch.tensor(exp_ids, dtype=torch.int32, device=offs.device),
        torch.tensor(starts, dtype=torch.int64, device=offs.device),
        torch.tensor(ends, dtype=torch.int64, device=offs.device),
    )


def trellis_grouped_gemm_forward(
    x: torch.Tensor,
    start_state: torch.Tensor,
    planes: list[torch.Tensor],
    flat_table: torch.Tensor,
    scale: torch.Tensor,
    offs: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """Compute grouped MoE projection ``Y[m, n] = (X[m] @ W_e^T)[n]`` directly from packed Trellis weights.

    Inputs:
    - ``x``: ``[total_rows, K]`` (``bf16``, ``fp16``, or ``fp32``)
    - ``start_state``: ``[E, N]`` ``uint8``
    - ``planes``: ``bits`` tensors of shape ``[E, N, ceil(K/8)]`` ``uint8``
    - ``flat_table``: ``[512 * 2^(bits - 1)]`` ``fp32``
    - ``scale``: ``[E]`` ``fp32``
    - ``offs``: ``[E]`` cumulative end-row offsets in ``[0, total_rows]``
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D [total_rows, K], got {tuple(x.shape)}")
    bits = len(planes)
    if bits not in BIT_WIDTHS:
        raise ValueError(f"bits must be in {BIT_WIDTHS}, got {bits}")
    num_experts, out_features = start_state.shape
    total_rows, in_features = x.shape
    c_bytes = (in_features + 7) // 8
    if start_state.dtype != torch.uint8:
        raise ValueError(f"start_state must be uint8, got {start_state.dtype}")
    expected_plane_shape = (num_experts, out_features, c_bytes)
    for p_idx, pl in enumerate(planes):
        if pl.dtype != torch.uint8:
            raise ValueError(f"plane {p_idx} must be uint8, got {pl.dtype}")
        if pl.shape != expected_plane_shape:
            raise ValueError(
                f"plane {p_idx} shape mismatch: expected {expected_plane_shape}, got {tuple(pl.shape)}"
            )
    expected_table_size = 512 * (1 << (bits - 1))
    if flat_table.numel() != expected_table_size:
        raise ValueError(
            f"flat_table must have {expected_table_size} entries for {bits}-bit trellis, got {flat_table.numel()}"
        )
    if scale.shape != (num_experts,):
        raise ValueError(f"scale shape mismatch: expected {(num_experts,)}, got {tuple(scale.shape)}")
    if offs.shape != (num_experts,):
        raise ValueError(f"offs shape mismatch: expected {(num_experts,)}, got {tuple(offs.shape)}")

    if out is None:
        out = torch.zeros((total_rows, out_features), dtype=x.dtype, device=x.device)
    if total_rows == 0 or out_features == 0:
        return out

    if use_triton is None:
        use_triton = x.is_cuda

    if use_triton:
        tile_expert, tile_start, tile_end = build_trellis_grouped_tiles(
            offs, total_rows, block_m=TRELLIS_GEMM_BLOCK_M, use_triton=True
        )
        num_tiles = int(tile_expert.shape[0])
        if num_tiles == 0:
            return out
        x_c = x.contiguous()
        st_c = start_state.contiguous()
        pls_c = [p.contiguous() for p in planes]
        p_args = [pls_c[i] if i < bits else pls_c[0] for i in range(5)]
        tbl_c = flat_table.float().contiguous()
        sc_c = scale.float().contiguous()
        grid = (num_tiles, triton.cdiv(out_features, TRELLIS_GEMM_BLOCK_N))
        _trellis_grouped_gemm_fwd_kernel[grid](
            x_c,
            st_c,
            p_args[0],
            p_args[1],
            p_args[2],
            p_args[3],
            p_args[4],
            tbl_c,
            sc_c,
            tile_expert,
            tile_start,
            tile_end,
            out,
            total_rows,
            out_features,
            in_features,
            c_bytes,
            x_c.stride(0),
            x_c.stride(1),
            out.stride(0),
            out.stride(1),
            BITS=bits,
            BLOCK_M=TRELLIS_GEMM_BLOCK_M,
            BLOCK_N=TRELLIS_GEMM_BLOCK_N,
            BLOCK_K=TRELLIS_GEMM_BLOCK_K,
            USE_IEEE_DOT=(x_c.dtype == torch.float32),
            num_warps=4,
            num_stages=2,
        )
        return out

    # Exact CPU/eager reference: decode one active expert at a time (bounded memory, zero full-bank unpack).
    offs_list = offs.detach().to(torch.int64).cpu().tolist()
    prev_end = 0
    for e, raw_end in enumerate(offs_list):
        end = min(max(int(raw_end), prev_end), total_rows)
        if end > prev_end:
            w_e = decode_from_planes(
                start_state[e : e + 1],
                [p[e : e + 1] for p in planes],
                flat_table,
                scale[e : e + 1],
                in_features,
                x.dtype,
                use_triton=False,
            )[0]
            out[prev_end:end] = (x[prev_end:end].float() @ w_e.float().T).to(out.dtype)
        prev_end = end
    return out


@triton.jit(do_not_specialize=["num_global_experts", "total_rows", "max_tiles"])
def _build_bucket_grouped_tiles_kernel(
    offs_ptr,
    slot_of_global_ptr,
    tile_expert_ptr,
    tile_start_ptr,
    tile_end_ptr,
    num_global_experts,
    total_rows,
    max_tiles,
    BLOCK_M: tl.constexpr,
):
    """Build ``(bucket_local_expert, row_start, row_end)`` tiles for one bit-width bucket with zero host sync.

    Scans global ``offs`` with identical int64 clamping to ``_build_grouped_tiles_kernel`` and emits tiles only
    for global experts present in this bucket (``slot_of_global[g] >= 0``).
    """
    zero_i64 = tl.full((), 0, tl.int64)
    total_rows_i64 = zero_i64 + total_rows
    max_tiles_i64 = zero_i64 + max_tiles
    block_m_i64 = tl.full((), BLOCK_M, tl.int64)
    cursor = zero_i64
    prev_end = zero_i64
    for g in range(num_global_experts):
        raw_end = tl.load(offs_ptr + (zero_i64 + g)).to(tl.int64)
        end = tl.minimum(tl.maximum(raw_end, prev_end), total_rows_i64)
        local_e = tl.load(slot_of_global_ptr + (zero_i64 + g)).to(tl.int32)
        count = end - prev_end
        if (local_e >= 0) and (count > 0):
            n_tiles = (count + block_m_i64 - 1) // block_m_i64
            for t in range(n_tiles):
                row_start = prev_end + (zero_i64 + t) * block_m_i64
                row_end = tl.minimum(row_start + block_m_i64, end)
                if cursor < max_tiles_i64:
                    tl.store(tile_expert_ptr + cursor, local_e)
                    tl.store(tile_start_ptr + cursor, row_start)
                    tl.store(tile_end_ptr + cursor, row_end)
                cursor += 1
        prev_end = end


def trellis_mixed_grouped_gemm_forward(
    x: torch.Tensor,
    buckets: list[tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]],
    offs: torch.Tensor,
    *,
    use_triton: bool | None = None,
) -> torch.Tensor:
    """Grouped GEMM over a mixed-bit Trellis MoE bank (``b in {2, 3, 4, 5}``) with zero full-bank unpack.

    Each element of ``buckets`` is ``(local_slots [E_b], start_state [E_b, N], planes, flat_table, scale [E_b])``
    covering a disjoint subset of experts in ``[0, E)``. Rows belonging to experts in bucket ``b`` are
    dispatched directly into the shared output tensor ``[total_rows, N]`` with zero host sync on CUDA.
    """
    if not buckets:
        raise ValueError("buckets must be non-empty")
    total_rows, in_features = x.shape
    out_features = int(buckets[0][1].shape[1])
    out = torch.zeros((total_rows, out_features), dtype=x.dtype, device=x.device)
    if total_rows == 0 or out_features == 0:
        return out

    num_experts = int(offs.shape[0])
    if use_triton is None:
        use_triton = x.is_cuda

    if use_triton:
        x_c = x.contiguous()
        offs_c = offs.contiguous()
        c_bytes = (in_features + 7) // 8
        for local_slots, start_state, planes, flat_table, scale in buckets:
            slots_i64 = local_slots.to(device=x.device, dtype=torch.int64)
            e_b = int(slots_i64.shape[0])
            if e_b == 0:
                continue
            bits = len(planes)
            slot_of_global = torch.full((num_experts,), -1, dtype=torch.int32, device=x.device)
            slot_of_global.index_copy_(0, slots_i64, torch.arange(e_b, dtype=torch.int32, device=x.device))

            max_tiles = (total_rows + TRELLIS_GEMM_BLOCK_M - 1) // TRELLIS_GEMM_BLOCK_M + e_b
            tile_expert = torch.full((max_tiles,), -1, dtype=torch.int32, device=x.device)
            tile_start = torch.zeros((max_tiles,), dtype=torch.int64, device=x.device)
            tile_end = torch.zeros((max_tiles,), dtype=torch.int64, device=x.device)
            _build_bucket_grouped_tiles_kernel[(1,)](
                offs_c,
                slot_of_global,
                tile_expert,
                tile_start,
                tile_end,
                num_experts,
                total_rows,
                max_tiles,
                BLOCK_M=TRELLIS_GEMM_BLOCK_M,
                num_warps=1,
            )

            pls_c = [p.contiguous() for p in planes]
            p_args = [pls_c[i] if i < bits else pls_c[0] for i in range(5)]
            grid = (max_tiles, triton.cdiv(out_features, TRELLIS_GEMM_BLOCK_N))
            _trellis_grouped_gemm_fwd_kernel[grid](
                x_c,
                start_state.contiguous(),
                p_args[0],
                p_args[1],
                p_args[2],
                p_args[3],
                p_args[4],
                flat_table.float().contiguous(),
                scale.float().contiguous(),
                tile_expert,
                tile_start,
                tile_end,
                out,
                total_rows,
                out_features,
                in_features,
                c_bytes,
                x_c.stride(0),
                x_c.stride(1),
                out.stride(0),
                out.stride(1),
                BITS=bits,
                BLOCK_M=TRELLIS_GEMM_BLOCK_M,
                BLOCK_N=TRELLIS_GEMM_BLOCK_N,
                BLOCK_K=TRELLIS_GEMM_BLOCK_K,
                USE_IEEE_DOT=(x_c.dtype == torch.float32),
                num_warps=4,
                num_stages=2,
            )
        return out

    # Exact CPU reference mirroring _build_bucket_grouped_tiles_kernel's monotonic int64 clamping.
    offs_list = offs.detach().to(torch.int64).cpu().tolist()
    global_spans: list[tuple[int, int]] = []
    prev_end = 0
    for raw_end in offs_list:
        end = min(max(int(raw_end), prev_end), total_rows)
        global_spans.append((prev_end, end))
        prev_end = end

    for local_slots, start_state, planes, flat_table, scale in buckets:
        slots_list = local_slots.detach().to(torch.int64).cpu().tolist()
        for bi, g in enumerate(slots_list):
            rs, re = global_spans[g]
            if re > rs:
                w_e = decode_from_planes(
                    start_state[bi : bi + 1],
                    [p[bi : bi + 1] for p in planes],
                    flat_table,
                    scale[bi : bi + 1],
                    in_features,
                    x.dtype,
                    use_triton=False,
                )[0]
                out[rs:re] = (x[rs:re].float() @ w_e.float().T).to(out.dtype)
    return out


class ScatterAssembleBuckets(torch.autograd.Function):
    """Differentiably assemble variable bit-width buckets into ``[E_local, R, C]`` with zero extra copies."""

    @staticmethod
    def forward(ctx, num_local_experts: int, slots_tuple: tuple[torch.Tensor, ...], *parts: torch.Tensor) -> torch.Tensor:
        ref = parts[0]
        w_out = torch.empty((num_local_experts, ref.shape[1], ref.shape[2]), dtype=ref.dtype, device=ref.device)
        for slots, part in zip(slots_tuple, parts, strict=True):
            w_out.index_copy_(0, slots, part)
        ctx.slots_tuple = slots_tuple
        return w_out

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        grads = tuple(grad_w.index_select(0, slots) for slots in ctx.slots_tuple)
        return (None, None, *grads)


class TrellisDequantSTE(torch.autograd.Function):
    """Exact Trellis weight decode with chunked backward, privatized LUT scatter, and clipped STE.

    Forward:
        ``u_q = flat_table[z_int16]``
        ``w   = (u_q * scale[:, None, None]).to(out_dtype)``
    Backward (chunked over 4 experts at a time to bound VRAM):
        ``grad_scale      = sum_{r,c} grad_w * u_q``                 (exact)
        ``grad_flat_table = scatter_add(z_int16, grad_w * scale)``   (exact)
        ``grad_u_lat      = grad_w * scale * (|u_lat| <= clip_max)`` (clipped STE)
    """

    @staticmethod
    def forward(
        ctx,
        flat_table: torch.Tensor,
        scale: torch.Tensor,
        u_lat: torch.Tensor | None,
        z_cached: torch.Tensor | None,
        start_state: torch.Tensor,
        clip_max: float,
        out_dtype: torch.dtype,
        columns: int,
        *planes: torch.Tensor,
    ) -> torch.Tensor:
        if z_cached is not None:
            w = decode_from_z(z_cached, flat_table, scale, out_dtype)
        else:
            w = decode_from_planes(start_state, list(planes), flat_table, scale, columns, out_dtype)
        ctx.save_for_backward(
            flat_table,
            scale,
            u_lat if u_lat is not None else torch.empty(0),
            z_cached if z_cached is not None else torch.empty(0),
            start_state,
            *planes,
        )
        ctx.has_u_lat = u_lat is not None
        ctx.has_z_cached = z_cached is not None
        ctx.clip_max = float(clip_max)
        ctx.columns = int(columns)
        ctx.num_planes = len(planes)
        return w

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        saved = ctx.saved_tensors
        flat_table, scale, u_lat, z_cached, start_state = saved[:5]
        planes = saved[5:]

        need_table = ctx.needs_input_grad[0]
        need_scale = ctx.needs_input_grad[1]
        need_u_lat = ctx.has_u_lat and ctx.needs_input_grad[2]

        grad_flat_table = torch.zeros_like(flat_table, dtype=torch.float32) if need_table else None
        grad_scale = torch.empty_like(scale, dtype=torch.float32) if need_scale else None
        grad_u_lat = torch.empty_like(u_lat) if need_u_lat else None

        if need_table or need_scale or need_u_lat:
            e_total = scale.shape[0]
            chunk_e = 4
            for e0 in range(0, e_total, chunk_e):
                e1 = min(e_total, e0 + chunk_e)
                if ctx.has_z_cached:
                    z_c = z_cached[e0:e1]
                else:
                    z_c = unpack_planes_to_flat_index(
                        start_state[e0:e1],
                        [p[e0:e1] for p in planes],
                        ctx.columns,
                    )
                g_fp32 = grad_w[e0:e1].float()
                if need_scale:
                    u_q = flat_table.float()[z_c.to(torch.int32)]
                    grad_scale[e0:e1] = (g_fp32 * u_q).sum(dim=(1, 2))
                if need_table or need_u_lat:
                    g_scaled = g_fp32 * scale[e0:e1, None, None].float()
                    if need_table:
                        grad_flat_table.add_(scatter_grad_table(z_c, g_scaled, flat_table.numel()))
                    if need_u_lat:
                        inside = u_lat[e0:e1].detach().abs() <= ctx.clip_max
                        grad_u_lat[e0:e1] = (g_scaled * inside).to(u_lat.dtype)

        if grad_flat_table is not None:
            grad_flat_table = grad_flat_table.to(flat_table.dtype)
        if grad_scale is not None:
            grad_scale = grad_scale.to(scale.dtype)

        return (
            grad_flat_table,
            grad_scale,
            grad_u_lat,
            None,
            None,
            None,
            None,
            None,
            *([None] * ctx.num_planes),
        )

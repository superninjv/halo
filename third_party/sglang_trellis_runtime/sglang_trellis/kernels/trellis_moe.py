# SPDX-License-Identifier: Apache-2.0
"""Zero-sync portable pure-Triton Box-12 mixed-bit (2..5 bit, STATE_BITS=8) Trellis MoE kernels.

Key design upgrades over naive per-bucket Triton dispatch:
  - Zero host `.item()` / `.cpu()` syncs on the decode path: a tiny `[128]` device LUT maps
    every global expert id -> `(bucket_bits, local_expert_idx)` inside a SINGLE unified kernel
    launch across all 8 active top-k experts (CUDA/HIP Graph safe!).
  - Each CTA owns `[BLOCK_N]` output columns of one `(row, expert)` pair and streams `start_state`
    + packed `plane.0..b-1` directly through the `[512 * 2^(b-1)]` LUT in registers/L1.
  - Batched prefill/verify uses tile-decode grouped `tl.dot` GEMM (zero BF16 bank expansion).
  - Zero NVIDIA PTX; compiles cleanly across SM80/90/100/120 and AMD ROCm (gfx1200/gfx942/gfx950).
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import triton
import triton.language as tl

from ..arena import Box12BucketView


@dataclass
class MixedBox12Part:
    """Device-side unified descriptor for one layer's mixed-bit MoE part (`gate-up` or `down`).

    Allows a single graph-capturable decode kernel launch across all mixed-bit buckets (`b in 2..5`)
    with zero CPU-GPU synchronization.
    """
    buckets: list[Box12BucketView]
    exp_bits: torch.Tensor          # [128] int32 bit width per global expert (2..5)
    exp_local_idx: torch.Tensor     # [128] int32 local index within its bucket
    b_start_ptrs: dict[int, torch.Tensor]   # bits -> start_state [E_b, N] u8 (dummy [1,1] if absent)
    b_plane_ptrs: dict[int, torch.Tensor]   # bits -> planes [b, E_b, N, C_BYTES] u8
    b_scale_ptrs: dict[int, torch.Tensor]   # bits -> scale [E_b] f32
    b_plane_strides: dict[int, int]         # bits -> E_b * N * C_BYTES
    n_out: int
    k_in: int
    c_bytes: int


def build_mixed_box12_part(buckets: list[Box12BucketView], *, num_global_experts: int = 128) -> MixedBox12Part:
    """Build zero-sync `[128]` device routing LUT once at load time."""
    dev = buckets[0].start_state.device
    n_out = int(buckets[0].start_state.shape[1])
    c_bytes = int(buckets[0].planes.shape[3])
    k_in = c_bytes * 8

    exp_bits = torch.zeros((num_global_experts,), dtype=torch.int32, device=dev)
    exp_local = torch.zeros((num_global_experts,), dtype=torch.int32, device=dev)
    dummy_u8 = torch.zeros((1,), dtype=torch.uint8, device=dev)
    dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)

    b_start = {b: dummy_u8 for b in (2, 3, 4, 5)}
    b_plane = {b: dummy_u8 for b in (2, 3, 4, 5)}
    b_scale = {b: dummy_f32 for b in (2, 3, 4, 5)}
    b_pstride = {b: 0 for b in (2, 3, 4, 5)}

    for bv in buckets:
        eb = int(bv.experts.shape[0])
        if eb == 0:
            continue
        b = bv.bits
        exp_bits[bv.experts.long()] = b
        exp_local[bv.experts.long()] = torch.arange(eb, dtype=torch.int32, device=dev)
        b_start[b] = bv.start_state
        b_plane[b] = bv.planes
        b_scale[b] = bv.scale
        b_pstride[b] = eb * n_out * c_bytes

    return MixedBox12Part(
        buckets=buckets,
        exp_bits=exp_bits,
        exp_local_idx=exp_local,
        b_start_ptrs=b_start,
        b_plane_ptrs=b_plane,
        b_scale_ptrs=b_scale,
        b_plane_strides=b_pstride,
        n_out=n_out,
        k_in=k_in,
        c_bytes=c_bytes,
    )


def decode_bucket_ref(bucket: Box12BucketView, table: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Exact PyTorch reference dequantization of one Box-12 bucket `[E_b, N, K]` for parity tests."""
    b = bucket.bits
    p = bucket.planes.to(torch.int32)
    eb, n_rows, c_bytes = p.shape[1], p.shape[2], p.shape[3]
    p0 = p[0]
    prev = torch.empty_like(p0)
    prev[:, :, 0] = bucket.start_state.to(torch.int32)
    if c_bytes > 1:
        prev[:, :, 1:] = p0[:, :, :-1]
    pair = (prev << 8) | p0
    shifts = torch.arange(7, -1, -1, device=p.device, dtype=torch.int32)
    win = (pair.unsqueeze(-1) >> shifts) & 0x1FF
    z = win << (b - 1)
    for plane_i in range(1, b):
        ci = (p[plane_i].unsqueeze(-1) >> shifts) & 1
        z = z | (ci << (plane_i - 1))
    u = table.reshape(-1)[z.reshape(-1)].view(eb, n_rows, c_bytes * 8).float()
    w = u * bucket.scale.float().view(eb, 1, 1)
    return w.to(dtype)


@triton.jit
def _decode_gemv_inner(
    x_row, n_offs, n_mask, loc_e,
    start_ptr, planes_ptr, table_ptr, scale_ptr,
    N, C_BYTES, stride_xk, plane_stride,
    BITS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_B: tl.constexpr,
):
    exp_row_base = (loc_e * N + n_offs) * C_BYTES
    start_b = tl.load(start_ptr + loc_e * N + n_offs, mask=n_mask, other=0).to(tl.int32)
    sc = tl.load(scale_ptr + loc_e).to(tl.float32)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    b_sub = tl.arange(0, BLOCK_B).to(tl.int64)

    for b_base in range(0, C_BYTES, BLOCK_B):
        b_offs = b_base + b_sub
        b_mask = b_offs < C_BYTES
        m2 = n_mask[:, None] & b_mask[None, :]
        p0_idx = exp_row_base[:, None] + b_offs[None, :]

        cur0 = tl.load(planes_ptr + p0_idx, mask=m2, other=0).to(tl.int32)
        prev_b = tl.maximum(b_offs - 1, 0)
        prev_ld = tl.load(
            planes_ptr + exp_row_base[:, None] + prev_b[None, :],
            mask=m2 & (b_offs[None, :] > 0),
            other=0,
        ).to(tl.int32)
        prev0 = tl.where(b_offs[None, :] == 0, start_b[:, None], prev_ld)
        pair = (prev0 << 8) | cur0

        c1_byte = tl.load(planes_ptr + 1 * plane_stride + p0_idx, mask=m2, other=0).to(tl.int32) if BITS >= 2 else cur0
        c2_byte = tl.load(planes_ptr + 2 * plane_stride + p0_idx, mask=m2, other=0).to(tl.int32) if BITS >= 3 else cur0
        c3_byte = tl.load(planes_ptr + 3 * plane_stride + p0_idx, mask=m2, other=0).to(tl.int32) if BITS >= 4 else cur0
        c4_byte = tl.load(planes_ptr + 4 * plane_stride + p0_idx, mask=m2, other=0).to(tl.int32) if BITS >= 5 else cur0

        for k in tl.static_range(8):
            sh = 7 - k
            win = (pair >> sh) & 0x1FF
            z = win << (BITS - 1)
            if BITS >= 2:
                z = z | ((c1_byte >> sh) & 1)
            if BITS >= 3:
                z = z | (((c2_byte >> sh) & 1) << 1)
            if BITS >= 4:
                z = z | (((c3_byte >> sh) & 1) << 2)
            if BITS >= 5:
                z = z | (((c4_byte >> sh) & 1) << 3)
            u_q = tl.load(table_ptr + z, mask=m2, other=0.0).to(tl.float32)
            k_col = b_offs * 8 + k
            x_val = tl.load(x_row + k_col * stride_xk, mask=b_mask, other=0.0).to(tl.float32)
            acc += tl.sum(u_q * x_val[None, :], axis=1)

    return acc * sc


@triton.jit
def _trellis_unified_decode_gemv_kernel(
    x_ptr,              # [total_rows, K] bf16
    expert_ids_ptr,     # [total_rows] int32 global expert ids
    exp_bits_ptr,       # [128] int32
    exp_local_ptr,      # [128] int32
    s2_ptr, p2_ptr, t2_ptr, sc2_ptr, ps2,
    s3_ptr, p3_ptr, t3_ptr, sc3_ptr, ps3,
    s4_ptr, p4_ptr, t4_ptr, sc4_ptr, ps4,
    s5_ptr, p5_ptr, t5_ptr, sc5_ptr, ps5,
    y_ptr,              # [total_rows, N] bf16/f32
    N,
    C_BYTES,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yn,
    BLOCK_N: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Single-launch zero-sync decode GEMV dispatching all mixed-bit experts (`b in {2,3,4,5}`)."""
    pid_n = tl.program_id(0)
    row_id = tl.program_id(1).to(tl.int64)

    ge = tl.load(expert_ids_ptr + row_id).to(tl.int64)
    bits = tl.load(exp_bits_ptr + ge)
    loc_e = tl.load(exp_local_ptr + ge).to(tl.int64)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_mask = n_offs < N
    x_row = x_ptr + row_id * stride_xm

    if bits == 2:
        out = _decode_gemv_inner(x_row, n_offs, n_mask, loc_e, s2_ptr, p2_ptr, t2_ptr, sc2_ptr, N, C_BYTES, stride_xk, ps2, 2, BLOCK_N, BLOCK_B)
    elif bits == 3:
        out = _decode_gemv_inner(x_row, n_offs, n_mask, loc_e, s3_ptr, p3_ptr, t3_ptr, sc3_ptr, N, C_BYTES, stride_xk, ps3, 3, BLOCK_N, BLOCK_B)
    elif bits == 4:
        out = _decode_gemv_inner(x_row, n_offs, n_mask, loc_e, s4_ptr, p4_ptr, t4_ptr, sc4_ptr, N, C_BYTES, stride_xk, ps4, 4, BLOCK_N, BLOCK_B)
    else:
        out = _decode_gemv_inner(x_row, n_offs, n_mask, loc_e, s5_ptr, p5_ptr, t5_ptr, sc5_ptr, N, C_BYTES, stride_xk, ps5, 5, BLOCK_N, BLOCK_B)

    tl.store(y_ptr + row_id * stride_ym + n_offs * stride_yn, out.to(y_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _trellis_grouped_gemm_kernel(
    x_ptr,
    sorted_rows_ptr,
    tile_e_ptr,
    tile_m0_ptr,
    tile_m1_ptr,
    start_ptr,
    planes_ptr,
    table_ptr,
    scale_ptr,
    y_ptr,
    N,
    K,
    C_BYTES,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yn,
    plane_stride,
    BITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Tile-decode Box-12 Trellis grouped GEMM using `tl.dot` (zero full-bank BF16 expansion)."""
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)

    loc_e = tl.load(tile_e_ptr + pid_t).to(tl.int64)
    m0 = tl.load(tile_m0_ptr + pid_t).to(tl.int32)
    m1 = tl.load(tile_m1_ptr + pid_t).to(tl.int32)

    m_sub = m0 + tl.arange(0, BLOCK_M)
    m_mask = m_sub < m1
    row_ids = tl.load(sorted_rows_ptr + m_sub, mask=m_mask, other=0).to(tl.int64)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_mask = n_offs < N

    exp_row_base = (loc_e * N + n_offs) * C_BYTES
    start_b = tl.load(start_ptr + loc_e * N + n_offs, mask=n_mask, other=0).to(tl.int32)
    sc = tl.load(scale_ptr + loc_e).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    BLOCK_K: tl.constexpr = BLOCK_B * 8
    k_sub = tl.arange(0, BLOCK_K).to(tl.int64)
    b_in_tile = k_sub // 8
    sh_in_tile = (7 - (k_sub % 8)).to(tl.int32)

    for b_base in range(0, C_BYTES, BLOCK_B):
        k_offs = b_base * 8 + k_sub
        k_mask = k_offs < K
        x_tile = tl.load(
            x_ptr + row_ids[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)

        b_abs = b_base + b_in_tile
        b_mask = b_abs < C_BYTES
        w_mask = b_mask[:, None] & n_mask[None, :]
        p0_idx = exp_row_base[None, :] + b_abs[:, None]
        cur0 = tl.load(planes_ptr + p0_idx, mask=w_mask, other=0).to(tl.int32)
        prev_b = tl.maximum(b_abs - 1, 0)
        prev_ld = tl.load(
            planes_ptr + exp_row_base[None, :] + prev_b[:, None],
            mask=w_mask & (b_abs[:, None] > 0),
            other=0,
        ).to(tl.int32)
        prev0 = tl.where(b_abs[:, None] == 0, start_b[None, :], prev_ld)
        pair = (prev0 << 8) | cur0

        win = (pair >> sh_in_tile[:, None]) & 0x1FF
        z = win << (BITS - 1)
        if BITS >= 2:
            c1 = (tl.load(planes_ptr + 1 * plane_stride + p0_idx, mask=w_mask, other=0).to(tl.int32) >> sh_in_tile[:, None]) & 1
            z = z | c1
        if BITS >= 3:
            c2 = (tl.load(planes_ptr + 2 * plane_stride + p0_idx, mask=w_mask, other=0).to(tl.int32) >> sh_in_tile[:, None]) & 1
            z = z | (c2 << 1)
        if BITS >= 4:
            c3 = (tl.load(planes_ptr + 3 * plane_stride + p0_idx, mask=w_mask, other=0).to(tl.int32) >> sh_in_tile[:, None]) & 1
            z = z | (c3 << 2)
        if BITS >= 5:
            c4 = (tl.load(planes_ptr + 4 * plane_stride + p0_idx, mask=w_mask, other=0).to(tl.int32) >> sh_in_tile[:, None]) & 1
            z = z | (c4 << 3)

        w_tile = tl.load(table_ptr + z, mask=w_mask, other=0.0).to(tl.bfloat16)
        acc = tl.dot(x_tile, w_tile, acc)

    out = (acc * sc).to(y_ptr.dtype.element_ty)
    tl.store(
        y_ptr + row_ids[:, None] * stride_ym + n_offs[None, :] * stride_yn,
        out,
        mask=m_mask[:, None] & n_mask[None, :],
    )


def trellis_moe_part_forward(
    x_routed: torch.Tensor,
    expert_ids: torch.Tensor,
    part_or_buckets: MixedBox12Part | list[Box12BucketView],
    tables: dict[int, torch.Tensor],
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    decode_max_total_rows: int = 128,
) -> torch.Tensor:
    """Dispatch mixed-bit Box-12 MoE part: single zero-sync launch for decode, grouped tl.dot for prefill."""
    part = part_or_buckets if isinstance(part_or_buckets, MixedBox12Part) else build_mixed_box12_part(part_or_buckets)
    x2 = x_routed.contiguous()
    total_rows, K = x2.shape
    N = part.n_out
    y = torch.empty((total_rows, N), dtype=out_dtype, device=x2.device)
    if total_rows == 0:
        return y

    if total_rows <= decode_max_total_rows:
        block_n = 32
        block_b = 16
        grid = (triton.cdiv(N, block_n), total_rows)
        _trellis_unified_decode_gemv_kernel[grid](
            x2, expert_ids, part.exp_bits, part.exp_local_idx,
            part.b_start_ptrs[2], part.b_plane_ptrs[2], tables[2].reshape(-1), part.b_scale_ptrs[2], part.b_plane_strides[2],
            part.b_start_ptrs[3], part.b_plane_ptrs[3], tables[3].reshape(-1), part.b_scale_ptrs[3], part.b_plane_strides[3],
            part.b_start_ptrs[4], part.b_plane_ptrs[4], tables[4].reshape(-1), part.b_scale_ptrs[4], part.b_plane_strides[4],
            part.b_start_ptrs[5], part.b_plane_ptrs[5], tables[5].reshape(-1), part.b_scale_ptrs[5], part.b_plane_strides[5],
            y, N, part.c_bytes,
            x2.stride(0), x2.stride(1), y.stride(0), y.stride(1),
            BLOCK_N=block_n, BLOCK_B=block_b,
            num_warps=4,
        )
        return y

    # Batched prefill/verify: grouped tl.dot per active bit bucket
    for bv in part.buckets:
        eb = int(bv.experts.shape[0])
        if eb == 0:
            continue
        matches = (expert_ids[:, None] == bv.experts[None, :])
        row_ids = torch.nonzero(matches.any(dim=1), as_tuple=False).squeeze(-1).to(torch.int32)
        if row_ids.numel() == 0:
            continue
        loc_e = matches[row_ids.long()].to(torch.int32).argmax(dim=1).to(torch.int32)
        order = torch.argsort(loc_e)
        sorted_rows = row_ids[order].contiguous()
        sorted_e = loc_e[order]
        counts = torch.bincount(sorted_e.long(), minlength=eb).cpu().tolist()
        block_m = 32
        tile_e, tile_m0, tile_m1 = [], [], []
        cursor = 0
        for e_i, cnt in enumerate(counts):
            for off in range(0, cnt, block_m):
                tile_e.append(e_i)
                tile_m0.append(cursor + off)
                tile_m1.append(cursor + min(off + block_m, cnt))
            cursor += cnt
        te = torch.tensor(tile_e, dtype=torch.int32, device=x2.device)
        tm0 = torch.tensor(tile_m0, dtype=torch.int32, device=x2.device)
        tm1 = torch.tensor(tile_m1, dtype=torch.int32, device=x2.device)
        block_n = 64
        grid = (len(tile_e), triton.cdiv(N, block_n))
        _trellis_grouped_gemm_kernel[grid](
            x2, sorted_rows, te, tm0, tm1,
            bv.start_state, bv.planes, tables[bv.bits].reshape(-1), bv.scale, y,
            N, K, part.c_bytes,
            x2.stride(0), x2.stride(1), y.stride(0), y.stride(1),
            part.b_plane_strides[bv.bits],
            BITS=bv.bits, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_B=4,
            num_warps=4,
        )
    return y

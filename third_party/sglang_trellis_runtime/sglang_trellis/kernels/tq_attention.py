# SPDX-License-Identifier: Apache-2.0
"""Paged Head-Major GQA-3 Split-KV Rotated-Domain Attention for `glob8_k4_v3_pk8`.

Bandwidth-optimal Inkling-2-Mini global attention for 64K-500K context:
  - Uses one 32-word K4/V3 row plus a packed FP16 scale pair per token/head.
  - GQA-3 grouped (`grid = (B, Hkv=8, num_splits)`): decodes each K4/V3 page ONCE for all 3
    query heads sharing `hkv` (`3.0x` lower KV memory traffic).
  - Exact antisymmetric Lloyd-Max binary mux tree (7 selects + sign for K4, 3 selects + sign
    for V3, zero global LUT memory traffic).
  - Exact rotated BF16 prefix for `pos < 8` (`PREFIX_KEEP`), inline relative bias (`dist < 1024`),
    exact algebraic sink `sigmoid(lse - sink)`, ONE post-combine inverse RHT, and sigmoid gate.
  - Zero NVIDIA PTX; runs identically on NVIDIA SM80/90/100/120 and AMD ROCm (gfx1200/942/950).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .turboquant_kv import (
    HEAD_DIM,
    K4V3_WORDS,
    PREFIX_KEEP,
    _PAGED_K4_CENTERS as _K4_CENTERS,
    _V3_CENTERS,
    _rht_128,
)

for _i in range(8):
    assert abs(_K4_CENTERS[15 - _i] + _K4_CENTERS[_i]) < 1e-6
for _i in range(4):
    assert abs(_V3_CENTERS[7 - _i] + _V3_CENTERS[_i]) < 1e-6

_K4_P0 = tl.constexpr(float(_K4_CENTERS[8]))
_K4_P1 = tl.constexpr(float(_K4_CENTERS[9]))
_K4_P2 = tl.constexpr(float(_K4_CENTERS[10]))
_K4_P3 = tl.constexpr(float(_K4_CENTERS[11]))
_K4_P4 = tl.constexpr(float(_K4_CENTERS[12]))
_K4_P5 = tl.constexpr(float(_K4_CENTERS[13]))
_K4_P6 = tl.constexpr(float(_K4_CENTERS[14]))
_K4_P7 = tl.constexpr(float(_K4_CENTERS[15]))

_V3_P0 = tl.constexpr(float(_V3_CENTERS[4]))
_V3_P1 = tl.constexpr(float(_V3_CENTERS[5]))
_V3_P2 = tl.constexpr(float(_V3_CENTERS[6]))
_V3_P3 = tl.constexpr(float(_V3_CENTERS[7]))


@triton.jit
def _decode_k4_sym_mux(b0, b1, b2, b3):
    inv = b3 ^ 1
    m0 = b0 ^ inv
    m1 = b1 ^ inv
    m2 = b2 ^ inv
    c01 = tl.where(m0 != 0, _K4_P1, _K4_P0)
    c23 = tl.where(m0 != 0, _K4_P3, _K4_P2)
    c45 = tl.where(m0 != 0, _K4_P5, _K4_P4)
    c67 = tl.where(m0 != 0, _K4_P7, _K4_P6)
    c03 = tl.where(m1 != 0, c23, c01)
    c47 = tl.where(m1 != 0, c67, c45)
    mag = tl.where(m2 != 0, c47, c03)
    return tl.where(b3 != 0, mag, -mag)


@triton.jit
def _decode_v3_sym_mux(b0, b1, b2):
    inv = b2 ^ 1
    m0 = b0 ^ inv
    m1 = b1 ^ inv
    c01 = tl.where(m0 != 0, _V3_P1, _V3_P0)
    c23 = tl.where(m0 != 0, _V3_P3, _V3_P2)
    mag = tl.where(m1 != 0, c23, c01)
    return tl.where(b2 != 0, mag, -mag)


@triton.jit
def _tq_rotate_q_kernel(
    q_ptr,          # [B, Hq, 128] bf16
    signs_ptr,      # [128] f32
    q_rot_ptr,      # [B, Hq, 128] f32
    stride_qb, stride_qh,
    stride_ob, stride_oh,
):
    b_id = tl.program_id(0).to(tl.int64)
    h_id = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, 128)
    q = tl.load(q_ptr + b_id * stride_qb + h_id * stride_qh + lanes).to(tl.float32)
    s = tl.load(signs_ptr + lanes).to(tl.float32)
    qr = _rht_128(q, s, INVERSE=False)
    tl.store(q_rot_ptr + b_id * stride_ob + h_id * stride_oh + lanes, qr)


@triton.jit
def _tq_paged_decode_gqa3_kernel(
    q_rot_ptr,          # [B, Hq, 128] f32 (rotated)
    k_pages_ptr,        # [num_pages, Hkv, PAGE_SIZE, 32] int32
    v_pages_ptr,        # [num_pages, Hkv, PAGE_SIZE] int32
    pk_k_rot_ptr,       # [B, PREFIX_KEEP, Hkv, 128] f32
    pk_v_rot_ptr,       # [B, PREFIX_KEEP, Hkv, 128] f32
    page_table_ptr,     # [B, max_pages] int32
    seq_lens_ptr,       # [B] int32 (total KV length including current token)
    q_pos_ptr,          # [B] int32 (query position for relative bias = seq_len - 1 normally)
    rel_bias_ptr,       # [B, Hq, 1024] bf16/f32
    part_o_ptr,         # [B, Hq, NUM_SPLITS, 128] f32
    part_lse_ptr,       # [B, Hq, NUM_SPLITS] f32
    stride_qb, stride_qh,
    stride_kp, stride_kh, stride_kw,
    stride_vp, stride_vh, stride_vw,
    stride_pkb, stride_pkp, stride_pkh,
    stride_ptb,
    stride_rb, stride_rh,
    stride_pob, stride_poh, stride_pos,
    stride_plb, stride_plh,
    sm_scale,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    PK_KEEP: tl.constexpr,
    HAS_REL: tl.constexpr,
    HAS_PK8: tl.constexpr,
):
    """Coalesced Paged Head-Major GQA-3 Split-KV decode with zero reshape & zero LUT memory."""
    b_id = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    sp = tl.program_id(2).to(tl.int64)
    hq0 = hkv * 3
    hq1 = hq0 + 1
    hq2 = hq0 + 2

    seq_len_in = tl.load(seq_lens_ptr + b_id).to(tl.int32)
    q_pos = tl.load(q_pos_ptr + b_id).to(tl.int32)
    seq_len = tl.minimum(seq_len_in, q_pos + 1)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE

    p_per_sp = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = sp * p_per_sp
    p_end = tl.minimum(p_start + p_per_sp, num_pages)

    t_sub = tl.arange(0, PAGE_SIZE)
    b32 = tl.arange(0, 32)
    q_base = q_rot_ptr + b_id * stride_qb

    q0_0 = tl.load(q_base + hq0 * stride_qh + 0 + 4 * b32) * sm_scale
    q0_1 = tl.load(q_base + hq0 * stride_qh + 1 + 4 * b32) * sm_scale
    q0_2 = tl.load(q_base + hq0 * stride_qh + 2 + 4 * b32) * sm_scale
    q0_3 = tl.load(q_base + hq0 * stride_qh + 3 + 4 * b32) * sm_scale

    q1_0 = tl.load(q_base + hq1 * stride_qh + 0 + 4 * b32) * sm_scale
    q1_1 = tl.load(q_base + hq1 * stride_qh + 1 + 4 * b32) * sm_scale
    q1_2 = tl.load(q_base + hq1 * stride_qh + 2 + 4 * b32) * sm_scale
    q1_3 = tl.load(q_base + hq1 * stride_qh + 3 + 4 * b32) * sm_scale

    q2_0 = tl.load(q_base + hq2 * stride_qh + 0 + 4 * b32) * sm_scale
    q2_1 = tl.load(q_base + hq2 * stride_qh + 1 + 4 * b32) * sm_scale
    q2_2 = tl.load(q_base + hq2 * stride_qh + 2 + 4 * b32) * sm_scale
    q2_3 = tl.load(q_base + hq2 * stride_qh + 3 + 4 * b32) * sm_scale

    a0_0 = tl.zeros((32,), dtype=tl.float32); a0_1 = tl.zeros((32,), dtype=tl.float32)
    a0_2 = tl.zeros((32,), dtype=tl.float32); a0_3 = tl.zeros((32,), dtype=tl.float32)
    a1_0 = tl.zeros((32,), dtype=tl.float32); a1_1 = tl.zeros((32,), dtype=tl.float32)
    a1_2 = tl.zeros((32,), dtype=tl.float32); a1_3 = tl.zeros((32,), dtype=tl.float32)
    a2_0 = tl.zeros((32,), dtype=tl.float32); a2_1 = tl.zeros((32,), dtype=tl.float32)
    a2_2 = tl.zeros((32,), dtype=tl.float32); a2_3 = tl.zeros((32,), dtype=tl.float32)
    m0 = -float("inf"); m1 = -float("inf"); m2 = -float("inf")
    l0 = 0.0; l1 = 0.0; l2 = 0.0

    for p in range(p_start, p_end):
        t_offs = p * PAGE_SIZE + t_sub
        t_valid = t_offs < seq_len
        pid = tl.load(page_table_ptr + b_id * stride_ptb + p).to(tl.int64)

        kb = k_pages_ptr + pid * stride_kp + hkv * stride_kh
        vb = v_pages_ptr + pid * stride_vp + hkv * stride_vh
        scales = tl.load(vb + t_sub * stride_vw).to(tl.uint32)
        k_rms = (scales & 65535).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        v_rms = (scales >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        words = tl.load(kb + t_sub[:, None] * stride_kw + b32[None, :])

        s0 = tl.zeros((PAGE_SIZE,), dtype=tl.float32)
        s1 = tl.zeros((PAGE_SIZE,), dtype=tl.float32)
        s2 = tl.zeros((PAGE_SIZE,), dtype=tl.float32)

        use_pk = HAS_PK8 and (p == 0)
        is_pk = t_valid & (t_offs < PK_KEEP)
        pk_safe = tl.minimum(t_offs, PK_KEEP - 1).to(tl.int64)
        pk_base = b_id * stride_pkb + pk_safe[:, None] * stride_pkp + hkv * stride_pkh

        for c in tl.static_range(4):
            kc = words >> (4 * c)
            kd = _decode_k4_sym_mux(kc & 1, (kc >> 1) & 1, (kc >> 2) & 1, (kc >> 3) & 1) * k_rms[:, None]
            if use_pk:
                pk_k = tl.load(pk_k_rot_ptr + pk_base + c + 4 * b32[None, :], mask=is_pk[:, None], other=0.0)
                kd = tl.where(is_pk[:, None], pk_k, kd)
            qc0 = q0_0 if c == 0 else (q0_1 if c == 1 else (q0_2 if c == 2 else q0_3))
            qc1 = q1_0 if c == 0 else (q1_1 if c == 1 else (q1_2 if c == 2 else q1_3))
            qc2 = q2_0 if c == 0 else (q2_1 if c == 1 else (q2_2 if c == 2 else q2_3))
            s0 += tl.sum(kd * qc0[None, :], axis=1)
            s1 += tl.sum(kd * qc1[None, :], axis=1)
            s2 += tl.sum(kd * qc2[None, :], axis=1)

        if HAS_REL:
            dists = q_pos - t_offs
            in_rel = t_valid & (dists >= 0) & (dists < REL_EXTENT)
            d_safe = tl.where(in_rel, dists, 0).to(tl.int64)
            rb_base = rel_bias_ptr + b_id * stride_rb
            s0 += tl.load(rb_base + hq0 * stride_rh + d_safe, mask=in_rel, other=0.0).to(tl.float32)
            s1 += tl.load(rb_base + hq1 * stride_rh + d_safe, mask=in_rel, other=0.0).to(tl.float32)
            s2 += tl.load(rb_base + hq2 * stride_rh + d_safe, mask=in_rel, other=0.0).to(tl.float32)

        s0 = tl.where(t_valid, s0, -float("inf"))
        s1 = tl.where(t_valid, s1, -float("inf"))
        s2 = tl.where(t_valid, s2, -float("inf"))

        m0_n = tl.maximum(m0, tl.max(s0, axis=0)); p0 = tl.exp(s0 - m0_n); f0 = tl.exp(m0 - m0_n)
        m1_n = tl.maximum(m1, tl.max(s1, axis=0)); p1 = tl.exp(s1 - m1_n); f1 = tl.exp(m1 - m1_n)
        m2_n = tl.maximum(m2, tl.max(s2, axis=0)); p2 = tl.exp(s2 - m2_n); f2 = tl.exp(m2 - m2_n)

        for c in tl.static_range(4):
            vc = words >> (16 + 3 * c)
            vd = _decode_v3_sym_mux(vc & 1, (vc >> 1) & 1, (vc >> 2) & 1) * v_rms[:, None]
            if use_pk:
                pk_v = tl.load(pk_v_rot_ptr + pk_base + c + 4 * b32[None, :], mask=is_pk[:, None], other=0.0)
                vd = tl.where(is_pk[:, None], pk_v, vd)
            o0 = tl.sum(p0[:, None] * vd, axis=0)
            o1 = tl.sum(p1[:, None] * vd, axis=0)
            o2 = tl.sum(p2[:, None] * vd, axis=0)
            if c == 0:
                a0_0 = a0_0 * f0 + o0; a1_0 = a1_0 * f1 + o1; a2_0 = a2_0 * f2 + o2
            elif c == 1:
                a0_1 = a0_1 * f0 + o0; a1_1 = a1_1 * f1 + o1; a2_1 = a2_1 * f2 + o2
            elif c == 2:
                a0_2 = a0_2 * f0 + o0; a1_2 = a1_2 * f1 + o1; a2_2 = a2_2 * f2 + o2
            else:
                a0_3 = a0_3 * f0 + o0; a1_3 = a1_3 * f1 + o1; a2_3 = a2_3 * f2 + o2

        l0 = l0 * f0 + tl.sum(p0, axis=0); m0 = m0_n
        l1 = l1 * f1 + tl.sum(p1, axis=0); m1 = m1_n
        l2 = l2 * f2 + tl.sum(p2, axis=0); m2 = m2_n

    po_base = part_o_ptr + b_id * stride_pob + sp * stride_pos
    pl_base = part_lse_ptr + b_id * stride_plb + sp
    inv_l0 = tl.where(l0 > 0.0, 1.0 / l0, 0.0)
    inv_l1 = tl.where(l1 > 0.0, 1.0 / l1, 0.0)
    inv_l2 = tl.where(l2 > 0.0, 1.0 / l2, 0.0)

    tl.store(po_base + hq0 * stride_poh + 0 + 4 * b32, a0_0 * inv_l0)
    tl.store(po_base + hq0 * stride_poh + 1 + 4 * b32, a0_1 * inv_l0)
    tl.store(po_base + hq0 * stride_poh + 2 + 4 * b32, a0_2 * inv_l0)
    tl.store(po_base + hq0 * stride_poh + 3 + 4 * b32, a0_3 * inv_l0)
    tl.store(pl_base + hq0 * stride_plh, tl.where(l0 > 0.0, m0 + tl.log(l0), -float("inf")))

    tl.store(po_base + hq1 * stride_poh + 0 + 4 * b32, a1_0 * inv_l1)
    tl.store(po_base + hq1 * stride_poh + 1 + 4 * b32, a1_1 * inv_l1)
    tl.store(po_base + hq1 * stride_poh + 2 + 4 * b32, a1_2 * inv_l1)
    tl.store(po_base + hq1 * stride_poh + 3 + 4 * b32, a1_3 * inv_l1)
    tl.store(pl_base + hq1 * stride_plh, tl.where(l1 > 0.0, m1 + tl.log(l1), -float("inf")))

    tl.store(po_base + hq2 * stride_poh + 0 + 4 * b32, a2_0 * inv_l2)
    tl.store(po_base + hq2 * stride_poh + 1 + 4 * b32, a2_1 * inv_l2)
    tl.store(po_base + hq2 * stride_poh + 2 + 4 * b32, a2_2 * inv_l2)
    tl.store(po_base + hq2 * stride_poh + 3 + 4 * b32, a2_3 * inv_l2)
    tl.store(pl_base + hq2 * stride_plh, tl.where(l2 > 0.0, m2 + tl.log(l2), -float("inf")))


@triton.jit
def _tq_combine_sink_gate_inv_rht_kernel(
    part_o_ptr,
    part_lse_ptr,
    sinks_ptr,
    gate_ptr,
    signs_ptr,
    out_ptr,
    stride_pob, stride_poh, stride_pos,
    stride_plb, stride_plh,
    stride_sb, stride_sh,
    stride_gb, stride_gh,
    stride_ob, stride_oh,
    NUM_SPLITS: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_GATE: tl.constexpr,
):
    b_id = tl.program_id(0).to(tl.int64)
    hq_id = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, 128)

    m_max = -float("inf")
    for s in tl.static_range(NUM_SPLITS):
        lse_s = tl.load(part_lse_ptr + b_id * stride_plb + hq_id * stride_plh + s)
        m_max = tl.maximum(m_max, lse_s)

    acc = tl.zeros((128,), dtype=tl.float32)
    denom = 0.0
    for s in tl.static_range(NUM_SPLITS):
        lse_s = tl.load(part_lse_ptr + b_id * stride_plb + hq_id * stride_plh + s)
        w = tl.where(lse_s > -1e30, tl.exp(lse_s - m_max), 0.0)
        o_s = tl.load(part_o_ptr + b_id * stride_pob + hq_id * stride_poh + s * stride_pos + lanes)
        acc += w * o_s
        denom += w

    lse_tot = m_max + tl.log(tl.maximum(denom, 1e-30))
    o_rot = acc / tl.maximum(denom, 1e-30)

    if HAS_SINK:
        sink_v = tl.load(sinks_ptr + b_id * stride_sb + hq_id * stride_sh).to(tl.float32)
        sink_scale = 1.0 / (1.0 + tl.exp(sink_v - lse_tot))
        o_rot = o_rot * sink_scale

    signs = tl.load(signs_ptr + lanes).to(tl.float32)
    o = _rht_128(o_rot, signs, INVERSE=True)

    if HAS_GATE:
        g = tl.load(gate_ptr + b_id * stride_gb + hq_id * stride_gh + lanes).to(tl.float32)
        o = o * (1.0 / (1.0 + tl.exp(-g)))

    tl.store(out_ptr + b_id * stride_ob + hq_id * stride_oh + lanes, o.to(out_ptr.dtype.element_ty))


def tq_paged_global_decode_attention(
    q: torch.Tensor,            # [B, Hq=24, 128] bf16
    k_pages: torch.Tensor,      # [num_pages, Hkv=8, PAGE_SIZE, 32] int32
    v_pages: torch.Tensor,      # [num_pages, Hkv=8, PAGE_SIZE] int32
    page_table: torch.Tensor,   # [B, max_pages] int32
    seq_lens: torch.Tensor,     # [B] int32
    layer_signs: torch.Tensor,  # [128] f32
    *,
    q_pos: torch.Tensor | None = None,
    pk_k_rot: torch.Tensor | None = None,
    pk_v_rot: torch.Tensor | None = None,
    rel_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    sm_scale: float = 128.0 ** -0.5,
    num_splits: int = 32,
) -> torch.Tensor:
    """Coalesced Paged Head-Major GQA-3 Split-KV decode attention for `glob8_k4_v3_pk8`."""
    B, Hq, D = q.shape
    Hkv = k_pages.shape[1]
    page_size = k_pages.shape[2]
    assert D == HEAD_DIM and Hq == Hkv * 3
    assert page_size >= PREFIX_KEEP and (page_size & (page_size - 1)) == 0, f'Invalid page_size={page_size}'
    assert k_pages.shape == (*v_pages.shape, K4V3_WORDS) and k_pages.stride(-1) == 1
    if q_pos is None:
        q_pos = seq_lens - 1

    q_rot = torch.empty((B, Hq, D), dtype=torch.float32, device=q.device)
    _tq_rotate_q_kernel[(B, Hq)](
        q, layer_signs, q_rot,
        q.stride(0), q.stride(1), q_rot.stride(0), q_rot.stride(1),
        num_warps=4,
    )

    part_o = torch.empty((B, Hq, num_splits, D), dtype=torch.float32, device=q.device)
    part_lse = torch.empty((B, Hq, num_splits), dtype=torch.float32, device=q.device)

    has_pk8 = pk_k_rot is not None and pk_v_rot is not None
    pk_k = pk_k_rot if has_pk8 else q_rot
    pk_v = pk_v_rot if has_pk8 else q_rot
    has_rel = rel_bias is not None
    rb = rel_bias if has_rel else q_rot

    _tq_paged_decode_gqa3_kernel[(B, Hkv, num_splits)](
        q_rot, k_pages, v_pages, pk_k, pk_v, page_table, seq_lens, q_pos, rb,
        part_o, part_lse,
        q_rot.stride(0), q_rot.stride(1),
        k_pages.stride(0), k_pages.stride(1), k_pages.stride(2),
        v_pages.stride(0), v_pages.stride(1), v_pages.stride(2),
        pk_k.stride(0) if has_pk8 else 0, pk_k.stride(1) if has_pk8 else 0, pk_k.stride(2) if has_pk8 else 0,
        page_table.stride(0),
        rb.stride(0) if has_rel else 0, rb.stride(1) if has_rel else 0,
        part_o.stride(0), part_o.stride(1), part_o.stride(2),
        part_lse.stride(0), part_lse.stride(1),
        float(sm_scale),
        NUM_SPLITS=num_splits, PAGE_SIZE=page_size, REL_EXTENT=1024, PK_KEEP=PREFIX_KEEP,
        HAS_REL=has_rel, HAS_PK8=has_pk8,
        num_warps=4,
    )

    out = torch.empty((B, Hq, D), dtype=q.dtype, device=q.device)
    has_sink = sinks is not None
    has_gate = gate is not None
    sk = sinks if has_sink else q_rot
    gt = gate if has_gate else q_rot

    _tq_combine_sink_gate_inv_rht_kernel[(B, Hq)](
        part_o, part_lse, sk, gt, layer_signs, out,
        part_o.stride(0), part_o.stride(1), part_o.stride(2),
        part_lse.stride(0), part_lse.stride(1),
        sk.stride(0) if has_sink else 0, sk.stride(1) if has_sink else 0,
        gt.stride(0) if has_gate else 0, gt.stride(1) if has_gate else 0,
        out.stride(0), out.stride(1),
        NUM_SPLITS=num_splits, HAS_SINK=has_sink, HAS_GATE=has_gate,
        num_warps=4,
    )
    return out

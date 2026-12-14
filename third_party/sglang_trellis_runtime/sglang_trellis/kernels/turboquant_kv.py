# SPDX-License-Identifier: Apache-2.0
"""Exact `glob8_k4_v3_pk8` TurboQuant KV cache kernels in portable pure Triton.

Matches the exact QAH training distribution of `t3_qah_p3_final`:
  - Applied to the 8 global attention visits (`L5, L11x3, L17x3, L23`).
  - Exact per-layer Rademacher signs `[24, 128]` loaded from `turboquant_kv_signs_20261201.safetensors`
    (indexed by physical layer `l`), followed by normalized 128-point FWHT (`H / sqrt(128)`).
  - Paged storage combines K4 and V3 Lloyd-Max codes for four consecutive dimensions
    per int32, with one extra pair of FP16 RMS scales (132 B/head/token). The flat-slot
    helpers below retain the separate K4 and V3 bitplane format.
  - `prefix_keep = 8` (`pk8`): positions `pos < 8` stored in exact BF16 (sink/anchor preservation).
  - Rotated-domain attention: rotate `Q` once (`q_rot = R @ q`), compute `q_rot @ k_rot.T` and
    `o_rot = P @ v_rot` directly in rotated space, then apply `R^T` once to `o_rot` (zero inverse FWHT
    inside the KV inner loop!).
"""

from __future__ import annotations

import functools
import math
import torch
import triton
import triton.language as tl

HEAD_DIM: int = 128
K_BITS: int = 4
V_BITS: int = 3
PREFIX_KEEP: int = 8

# Packed slot byte sizes per head (4-byte aligned for clean uint32/fp16 access):
#   K4: 4 bitplanes * 16 bytes = 64 B + 2 B fp16 norm + 2 B pad = 68 B
#   V3: 3 bitplanes * 16 bytes = 48 B + 2 B fp16 norm + 2 B pad = 52 B
K4_SLOT_BYTES: int = 68
V3_SLOT_BYTES: int = 52


@functools.lru_cache(maxsize=8)
def solve_gaussian_lloyd_max(bits: int, *, max_iters: int = 400, tol: float = 1e-13) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Exact Lloyd-Max centroids & decision bounds for N(0, 1/D) scaled to N(0, 1) (matches heal/turboquant_kv.py)."""
    levels = 1 << bits
    # Same exact Gaussian Lloyd-Max solver as posttrain/trellis/heal/turboquant_kv.py (unit-variance coordinates)
    lo, hi = -3.5, 3.5
    c = [lo + (hi - lo) * (i + 0.5) / levels for i in range(levels)]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)

    def cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x * inv_sqrt2))

    def pdf(x: float) -> float:
        return inv_sqrt2pi * math.exp(-0.5 * x * x)

    for _ in range(max_iters):
        b = [0.5 * (c[i] + c[i + 1]) for i in range(levels - 1)]
        edges = [-float("inf"), *b, float("inf")]
        new_c = []
        max_shift = 0.0
        for i in range(levels):
            a0, a1 = edges[i], edges[i + 1]
            p0 = 0.0 if math.isinf(a0) else cdf(a0)
            p1 = 1.0 if math.isinf(a1) else cdf(a1)
            mass = max(p1 - p0, 1e-15)
            f0 = 0.0 if math.isinf(a0) else pdf(a0)
            f1 = 0.0 if math.isinf(a1) else pdf(a1)
            mean_i = (f0 - f1) / mass
            new_c.append(mean_i)
            max_shift = max(max_shift, abs(mean_i - c[i]))
        c = new_c
        if max_shift < tol:
            break
    # Note: TurboQuant normalizes by L2 norm (not RMS), so coordinate std is 1/sqrt(128).
    # We store L2 norm and divide by RMS (= norm / sqrt(128)) inside the kernel so coordinates are N(0, 1).
    bounds = tuple(0.5 * (c[i] + c[i + 1]) for i in range(levels - 1))
    return tuple(c), bounds


_K4_CENTERS, _K4_BOUNDS = solve_gaussian_lloyd_max(K_BITS)
_V3_CENTERS, _V3_BOUNDS = solve_gaussian_lloyd_max(V_BITS)

K4_CENTERS_TL = tl.constexpr(_K4_CENTERS)
K4_BOUNDS_TL = tl.constexpr(_K4_BOUNDS)
V3_CENTERS_TL = tl.constexpr(_V3_CENTERS)
V3_BOUNDS_TL = tl.constexpr(_V3_BOUNDS)


def fwht_128_ref(x: torch.Tensor) -> torch.Tensor:
    """Exact normalized 128-point Walsh-Hadamard transform along last dim."""
    h = x.float()
    for step in range(7):
        stride = 1 << step
        h = h.view(*h.shape[:-1], -1, 2, stride)
        a, b = h[..., 0, :], h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
    return h * (HEAD_DIM ** -0.5)


def rht_forward_ref(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Forward RHT `H @ diag(signs) @ x`."""
    return fwht_128_ref(x.float() * signs.float())


def rht_inverse_ref(y: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Inverse RHT `diag(signs) @ H @ y` (since H is symmetric orthogonal)."""
    return fwht_128_ref(y.float()) * signs.float()


@triton.jit
def _rht_128(x, signs, INVERSE: tl.constexpr):
    """Exact 128-point RHT in Triton registers (zero PTX, NVIDIA + AMD ROCm)."""
    lanes = tl.arange(0, 128)
    y = x.to(tl.float32)
    if not INVERSE:
        y = y * signs
    for step in tl.static_range(7):
        bit = 1 << step
        other = tl.gather(y, lanes ^ bit, 0)
        y = tl.where((lanes & bit) == 0, y + other, other - y)
    if INVERSE:
        y = y * signs
    return y * (128.0 ** -0.5)


@triton.jit
def _quantize_lloyd_max(u, BOUNDS: tl.constexpr):
    code = tl.zeros((128,), dtype=tl.int32)
    for i in tl.static_range(len(BOUNDS)):
        code += (u >= BOUNDS[i]).to(tl.int32)
    return code


@triton.jit
def _dequantize_lloyd_max(code, CENTERS: tl.constexpr):
    val = tl.full((128,), CENTERS[0], dtype=tl.float32)
    for i in tl.static_range(1, len(CENTERS)):
        val = tl.where(code == i, CENTERS[i], val)
    return val


@triton.jit
def _tq_store_kv_kernel(
    k_ptr,              # [T, Hkv, 128] bf16
    v_ptr,              # [T, Hkv, 128] bf16
    slots_ptr,          # [T] int64 target KV slot index
    signs_ptr,          # [128] float32 layer RHT signs
    k_pool_ptr,         # [num_slots, Hkv, K4_SLOT_BYTES] uint8
    v_pool_ptr,         # [num_slots, Hkv, V3_SLOT_BYTES] uint8
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_kpool_s,
    stride_kpool_h,
    stride_vpool_s,
    stride_vpool_h,
):
    """Rotate and pack one (token, kv_head) pair into K=4-bit (68 B) + V=3-bit (52 B) slots."""
    t_id = tl.program_id(0).to(tl.int64)
    h_id = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + t_id).to(tl.int64)
    if slot < 0:
        return

    lanes = tl.arange(0, 128)
    signs = tl.load(signs_ptr + lanes).to(tl.float32)
    byte_offs = tl.arange(0, 16)
    bit_shifts = tl.arange(0, 8)

    # --- K: 4-bit Lloyd-Max matching training codec (input RMS -> FP16 before norm, zero-safe, >=) ---
    k_vec = tl.load(k_ptr + t_id * stride_kt + h_id * stride_kh + lanes).to(tl.float32)
    k_rms_f16 = tl.sqrt(tl.sum(k_vec * k_vec, axis=0) / 128.0).to(tl.float16)
    k_rms = k_rms_f16.to(tl.float32)
    k_inv = tl.where(k_rms > 0.0, 1.0 / k_rms, 0.0)
    k_rot = _rht_128(k_vec, signs, INVERSE=False) * k_inv
    k_code = _quantize_lloyd_max(k_rot, K4_BOUNDS_TL)
    k_base = k_pool_ptr + slot * stride_kpool_s + h_id * stride_kpool_h
    for plane in tl.static_range(4):
        bits16x8 = tl.reshape((k_code >> plane) & 1, (16, 8))
        packed16 = tl.sum(bits16x8 << bit_shifts[None, :], axis=1).to(tl.uint8)
        tl.store(k_base + plane * 16 + byte_offs, packed16)
    tl.store((k_base + 64).to(tl.pointer_type(tl.float16)), k_rms_f16)

    # --- V: 3-bit Lloyd-Max matching training codec ---
    v_vec = tl.load(v_ptr + t_id * stride_vt + h_id * stride_vh + lanes).to(tl.float32)
    v_rms_f16 = tl.sqrt(tl.sum(v_vec * v_vec, axis=0) / 128.0).to(tl.float16)
    v_rms = v_rms_f16.to(tl.float32)
    v_inv = tl.where(v_rms > 0.0, 1.0 / v_rms, 0.0)
    v_rot = _rht_128(v_vec, signs, INVERSE=False) * v_inv
    v_code = _quantize_lloyd_max(v_rot, V3_BOUNDS_TL)
    v_base = v_pool_ptr + slot * stride_vpool_s + h_id * stride_vpool_h
    for plane in tl.static_range(3):
        bits16x8 = tl.reshape((v_code >> plane) & 1, (16, 8))
        packed16 = tl.sum(bits16x8 << bit_shifts[None, :], axis=1).to(tl.uint8)
        tl.store(v_base + plane * 16 + byte_offs, packed16)
    tl.store((v_base + 48).to(tl.pointer_type(tl.float16)), v_rms_f16)


@triton.jit
def _tq_load_rot_kernel(
    pool_ptr,           # [num_slots, Hkv, SLOT_BYTES] uint8
    slots_ptr,          # [T] int64
    out_rot_ptr,        # [T, Hkv, 128] float32 (still in rotated space!)
    stride_pool_s,
    stride_pool_h,
    stride_out_t,
    stride_out_h,
    BITS: tl.constexpr,
    CENTERS: tl.constexpr,
):
    """Unpack K4 or V3 bitplanes back into rotated-space float32 vectors (for verification & attention)."""
    t_id = tl.program_id(0).to(tl.int64)
    h_id = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots_ptr + t_id).to(tl.int64)
    lanes = tl.arange(0, 128)
    base = pool_ptr + slot * stride_pool_s + h_id * stride_pool_h
    code = tl.zeros((128,), dtype=tl.int32)
    for plane in tl.static_range(BITS):
        b = tl.load(base + plane * 16 + (lanes // 8)).to(tl.int32)
        code |= ((b >> (lanes % 8)) & 1) << plane
    rms = tl.load((base + BITS * 16).to(tl.pointer_type(tl.float16))).to(tl.float32)
    val = _dequantize_lloyd_max(code, CENTERS) * rms
    tl.store(out_rot_ptr + t_id * stride_out_t + h_id * stride_out_h + lanes, val)


def tq_store_kv(
    k: torch.Tensor,            # [T, Hkv, 128] bf16
    v: torch.Tensor,            # [T, Hkv, 128] bf16
    slots: torch.Tensor,        # [T] int64
    layer_signs: torch.Tensor,  # [128] float32
    k_pool: torch.Tensor,       # [num_slots, Hkv, 68] uint8
    v_pool: torch.Tensor,       # [num_slots, Hkv, 52] uint8
) -> None:
    T, Hkv, D = k.shape
    assert D == HEAD_DIM and k_pool.shape[-1] == K4_SLOT_BYTES and v_pool.shape[-1] == V3_SLOT_BYTES
    _tq_store_kv_kernel[(T, Hkv)](
        k, v, slots, layer_signs, k_pool, v_pool,
        k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        k_pool.stride(0), k_pool.stride(1), v_pool.stride(0), v_pool.stride(1),
        num_warps=4,
    )


def tq_load_k_rotated(k_pool: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    T = slots.shape[0]
    Hkv = k_pool.shape[1]
    out = torch.empty((T, Hkv, HEAD_DIM), dtype=torch.float32, device=k_pool.device)
    _tq_load_rot_kernel[(T, Hkv)](
        k_pool, slots, out,
        k_pool.stride(0), k_pool.stride(1), out.stride(0), out.stride(1),
        BITS=K_BITS, CENTERS=K4_CENTERS_TL, num_warps=4,
    )
    return out


def tq_load_v_rotated(v_pool: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    T = slots.shape[0]
    Hkv = v_pool.shape[1]
    out = torch.empty((T, Hkv, HEAD_DIM), dtype=torch.float32, device=v_pool.device)
    _tq_load_rot_kernel[(T, Hkv)](
        v_pool, slots, out,
        v_pool.stride(0), v_pool.stride(1), out.stride(0), out.stride(1),
        BITS=V_BITS, CENTERS=V3_CENTERS_TL, num_warps=4,
    )
    return out


# Paged K4/V3: each lane stores four adjacent K and V codes in one word.
# The second pool holds one pair of FP16 RMS scales per token/head.
TQ_DEFAULT_PAGE_SIZE: int = 32
K4V3_WORDS: int = HEAD_DIM // 4


# Match the paged native codec in box12_glue_attn.cuh, including its exact
# zero midpoint. The finite-iteration solver above differs near K4 ties.
_PAGED_K4_CENTERS = (
    -2.732589654, -2.069017320, -1.618046481, -1.256231287,
    -0.942340534, -0.656759179, -0.388048337, -0.128395043,
     0.128395043,  0.388048337,  0.656759179,  0.942340534,
     1.256231287,  1.618046481,  2.069017320,  2.732589654,
)
_PAGED_K4_BOUNDS = (
    -2.400803487, -1.843531901, -1.437138884, -1.099285911,
    -0.799549856, -0.522403758, -0.258221690, 0.0,
     0.258221690,  0.522403758,  0.799549856, 1.099285911,
     1.437138884,  1.843531901,  2.400803487,
)
_PAGED_V3_BOUNDS = (-1.747927492, -1.049957280, -0.500549730, 0.0, 0.500549730, 1.049957280, 1.747927492)
PAGED_K4_BOUNDS_TL = tl.constexpr(_PAGED_K4_BOUNDS)
PAGED_V3_BOUNDS_TL = tl.constexpr(_PAGED_V3_BOUNDS)


@triton.jit
def _tq_page_codes(x, signs, bounds: tl.constexpr):
    rms_h = tl.sqrt(tl.sum(x * x, axis=0) / 128.0).to(tl.float16)
    rms = rms_h.to(tl.float32)
    rot = _rht_128(x, signs, INVERSE=False)
    code = _quantize_lloyd_max(rot * tl.where(rms > 0, 1.0 / rms, 0.0), bounds)
    return code, rms_h.to(tl.uint16, bitcast=True).to(tl.uint32)


@triton.jit
def _tq_pack_paged_kernel(
    k_ptr, v_ptr, signs_ptr, page_ids_ptr, page_offs_ptr, words_ptr, scales_ptr,
    stride_kn, stride_kh, stride_vn, stride_vh, stride_sp, stride_sh,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 128)
    signs = tl.load(signs_ptr + d).to(tl.float32)
    k = tl.load(k_ptr + t * stride_kn + h * stride_kh + d).to(tl.float32)
    v = tl.load(v_ptr + t * stride_vn + h * stride_vh + d).to(tl.float32)
    kc, kr = _tq_page_codes(k, signs, PAGED_K4_BOUNDS_TL)
    vc, vr = _tq_page_codes(v, signs, PAGED_V3_BOUNDS_TL)
    bits = (kc << (4 * (d % 4))) | (vc << (16 + 3 * (d % 4)))
    words = tl.sum(tl.reshape(bits, (32, 4)), axis=1)
    pid = tl.load(page_ids_ptr + t).to(tl.int64)
    idx = pid * stride_sp + h * stride_sh + tl.load(page_offs_ptr + t)
    tl.store(words_ptr + idx * 32 + tl.arange(0, 32), words)
    tl.store(scales_ptr + idx, kr | (vr << 16))


def tq_store_kv_paged(
    k: torch.Tensor,
    v: torch.Tensor,
    page_ids: torch.Tensor,
    page_offs: torch.Tensor,
    layer_signs: torch.Tensor,
    k_pages: torch.Tensor,
    v_pages: torch.Tensor,
) -> None:
    N, Hkv, D = k.shape
    assert D == HEAD_DIM and v.shape == k.shape
    assert k_pages.shape == (*v_pages.shape, K4V3_WORDS) and v_pages.shape[1] == Hkv
    assert k_pages.is_contiguous() and v_pages.is_contiguous()
    assert k.stride(-1) == v.stride(-1) == 1
    _tq_pack_paged_kernel[(N, Hkv)](
        k, v, layer_signs, page_ids, page_offs, k_pages, v_pages,
        k.stride(0), k.stride(1), v.stride(0), v.stride(1),
        v_pages.stride(0), v_pages.stride(1), num_warps=1,
    )

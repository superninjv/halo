// SPDX-License-Identifier: Apache-2.0
// Dual-target CUDA + ROCm HIP Tensor-Core unpack kernels for Wave32 packed Box-12 Trellis
// experts (BF16 or quantized FP8 E4M3FN) and 5-bit b5c dense projections (BF16).
//
// The gain of 64 is exact, not the E4M3FN mantissa. The four original codebooks
// show 2.856% unweighted relative L2 error in aggregate after quantization.
#pragma once

#include "compat.cuh"

// Exact power-of-2 gain (+6 exponent shift) matching sm100-trellis-heal/src/trellis_sm100.cuh.
static constexpr float BOX12_TRELLIS_FP8_GAIN = 64.0f;
static constexpr float BOX12_TRELLIS_FP8_INV_GAIN = 1.0f / 64.0f;

// Pure IEEE-754 round-to-nearest-even float32 -> FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mant,
// no infinities, max finite = 448.0f, 0x7F/0xFF = NaN). Works identically on CUDA & ROCm HIP.
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn_u8(float f) {
  const uint32_t bits = __float_as_uint(f);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;

  // NaN -> quiet FP8 NaN (0x7F)
  if (abs_bits > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
  if (abs_bits == 0u) return static_cast<uint8_t>(sign);

  // Saturate finite magnitudes above 448.0f (0x43E00000) to 0x7E (max finite E4M3FN)
  if (abs_bits >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);

  const int fp32_exp = static_cast<int>((abs_bits >> 23) & 0xFFu) - 127;
  const uint32_t fp32_mant = abs_bits & 0x7FFFFFu;
  int e4 = fp32_exp + 7;

  if (e4 >= 1) {
    // Normal E4M3FN: keep top 3 mantissa bits (22..20), round-to-nearest-even at bit 19.
    uint32_t mant3 = fp32_mant >> 20;
    const uint32_t rem = fp32_mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant3 & 1u))) {
      mant3 += 1u;
      if (mant3 == 8u) {
        mant3 = 0u;
        e4 += 1;
      }
    }
    if (e4 >= 15 && mant3 >= 7u) {
      e4 = 15;
      mant3 = 6u;
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | mant3);
  }

  // Subnormal E4M3FN: unit = 2^-9, value = (0x800000 | fp32_mant) * 2^(fp32_exp - 23).
  const int shift = 14 - fp32_exp; // >= 21 since e4 <= 0 => fp32_exp <= -7
  if (shift > 24) return static_cast<uint8_t>(sign);
  const uint32_t sig = 0x800000u | fp32_mant;
  uint32_t m = sig >> shift;
  const uint32_t half = 1u << (shift - 1);
  const uint32_t rem = sig & ((1u << shift) - 1u);
  if (rem > half || (rem == half && (m & 1u))) {
    m += 1u;
    if (m == 8u) return static_cast<uint8_t>(sign | (1u << 3)); // rounds up to min normal 2^-6
  }
  return static_cast<uint8_t>(sign | m);
}

// Coalesced unpack of `n_active` Wave32 packed Box-12 Trellis experts into contiguous
// `[n_active, rows, cols]` row-major BF16 (OUT_FP8=false) or gain-scaled FP8 E4M3FN (OUT_FP8=true).
// Grid: dim3((rows + 127) / 128, n_active), Block: dim3(128) (4 warps = 4 row-groups of 32 rows).
template <bool OUT_FP8>
__global__ __launch_bounds__(128) void trellis_unpack_active_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const int32_t *__restrict__ active_expert_ids, // [n_active]
    const __half *__restrict__ tbl2,
    const __half *__restrict__ tbl3,
    const __half *__restrict__ tbl4,
    const __half *__restrict__ tbl5,
    void *__restrict__ out_ptr,                    // [n_active, rows, cols] uint16_t or uint8_t
    float *__restrict__ out_scales,                // [n_active] FP32 (used when OUT_FP8=true)
    int n_active,
    int rows,
    int cols)
{
  const int u = blockIdx.y;
  if (u >= n_active) return;

  const int e = active_expert_ids[u];
  const TrellisExpertMeta meta = metas[e];
  const int bits = meta.bits;
  const int tid = threadIdx.x;
  const int wave = tid >> 5; // 0..3
  const int lane = tid & 31; // 0..31
  const int rg = blockIdx.x * 4 + wave;
  const int row = rg * 32 + lane;
  const int col_chunks = cols >> 5;

  if constexpr (OUT_FP8) {
    if (blockIdx.x == 0 && tid == 0 && out_scales != nullptr) {
      out_scales[u] = meta.scale * BOX12_TRELLIS_FP8_INV_GAIN;
    }
  }

  extern __shared__ __align__(16) __half s_tbl[]; // <= 16384 B (for 5-bit: 8192 * 2B)
  const __half *g_tbl = (bits == 2) ? tbl2 : (bits == 3) ? tbl3 : (bits == 4) ? tbl4 : tbl5;
  const int tbl_u4 = (512 << (bits - 1)) >> 3;
  const uint4 *g_tbl4 = reinterpret_cast<const uint4 *>(g_tbl);
  uint4 *s_tbl4 = reinterpret_cast<uint4 *>(s_tbl);
  for (int i = tid; i < tbl_u4; i += 128)
    s_tbl4[i] = g_tbl4[i];

  // Bank-conflict-free 32x32 warp staging tile so global stores are 100% coalesced along `cols`.
  using TileT = typename std::conditional<OUT_FP8, uint8_t, uint16_t>::type;
  __shared__ TileT s_tile[4][32][33];
  __syncthreads();

  const bool row_valid = (row < rows);
  const uint32_t *wbase = row_valid ? (meta.words + size_t(rg) * col_chunks * bits * 32 + lane) : nullptr;
  uint32_t state = row_valid ? uint32_t(meta.starts[row]) : 0u;
  const float mult = OUT_FP8 ? BOX12_TRELLIS_FP8_GAIN : meta.scale;

  auto store_elem = [&](int j, uint32_t lut_idx) {
    float v = __half2float(s_tbl[lut_idx]) * mult;
    if constexpr (OUT_FP8) {
      s_tile[wave][lane][j] = f32_to_fp8_e4m3fn_u8(v);
    } else {
      s_tile[wave][lane][j] = f32_to_bf16_u16(v);
    }
  };

  uint16_t *out_bf16_e = OUT_FP8 ? nullptr : (reinterpret_cast<uint16_t *>(out_ptr) + size_t(u) * rows * cols);
  uint8_t  *out_fp8_e  = OUT_FP8 ? (reinterpret_cast<uint8_t *>(out_ptr) + size_t(u) * rows * cols) : nullptr;

  for (int cc = 0; cc < col_chunks; ++cc) {
    if (row_valid) {
      if (bits == 2) {
        const uint32_t *wp = wbase + size_t(cc) * (2 * 32);
        uint32_t p0 = wp[0], p1 = wp[32];
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
          store_elem(j, (gpu_ubfe_u32(hi, 7 - j, 9) << 1) | gpu_ubfe_u32(p1, 31 - j, 1));
        #pragma unroll
        for (int j = 8; j < 32; ++j)
          store_elem(j, (gpu_ubfe_u32(p0, 31 - j, 9) << 1) | gpu_ubfe_u32(p1, 31 - j, 1));
      } else if (bits == 3) {
        const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
        uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64];
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
          store_elem(j, (gpu_ubfe_u32(hi, 7 - j, 9) << 2) | gpu_ubfe_u32(c0, 2 * j, 2));
        #pragma unroll
        for (int j = 8; j < 16; ++j)
          store_elem(j, (gpu_ubfe_u32(p0, 31 - j, 9) << 2) | gpu_ubfe_u32(c0, 2 * j, 2));
        #pragma unroll
        for (int j = 16; j < 32; ++j)
          store_elem(j, (gpu_ubfe_u32(p0, 31 - j, 9) << 2) | gpu_ubfe_u32(c1, 2 * (j - 16), 2));
      } else if (bits == 4) {
        const uint32_t *wp = wbase + size_t(cc) * (4 * 32);
        uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96];
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
          store_elem(j, (gpu_ubfe_u32(hi, 7 - j, 9) << 3) | gpu_ubfe_u32(c0, 3 * j, 3));
        store_elem(8, (gpu_ubfe_u32(p0, 23, 9) << 3) | gpu_ubfe_u32(c0, 24, 3));
        store_elem(9, (gpu_ubfe_u32(p0, 22, 9) << 3) | gpu_ubfe_u32(c0, 27, 3));
        #pragma unroll
        for (int k = 0; k < 10; ++k)
          store_elem(10 + k, (gpu_ubfe_u32(p0, 21 - k, 9) << 3) | gpu_ubfe_u32(c1, 3 * k, 3));
        #pragma unroll
        for (int k = 0; k < 10; ++k)
          store_elem(20 + k, (gpu_ubfe_u32(p0, 11 - k, 9) << 3) | gpu_ubfe_u32(c2, 3 * k, 3));
        uint32_t ch30 = (c0 >> 30) | (((c1 >> 30) & 1u) << 2);
        uint32_t ch31 = (c1 >> 31) | ((c2 >> 30) << 1);
        store_elem(30, (gpu_ubfe_u32(p0, 1, 9) << 3) | ch30);
        store_elem(31, (gpu_ubfe_u32(p0, 0, 9) << 3) | ch31);
      } else {
        const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
        uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96], c3 = wp[128];
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
          store_elem(j, (gpu_ubfe_u32(hi, 7 - j, 9) << 4) | gpu_ubfe_u32(c0, 4 * j, 4));
        #pragma unroll
        for (int k = 0; k < 8; ++k)
          store_elem(8 + k, (gpu_ubfe_u32(p0, 23 - k, 9) << 4) | gpu_ubfe_u32(c1, 4 * k, 4));
        #pragma unroll
        for (int k = 0; k < 8; ++k)
          store_elem(16 + k, (gpu_ubfe_u32(p0, 15 - k, 9) << 4) | gpu_ubfe_u32(c2, 4 * k, 4));
        #pragma unroll
        for (int k = 0; k < 8; ++k)
          store_elem(24 + k, (gpu_ubfe_u32(p0, 7 - k, 9) << 4) | gpu_ubfe_u32(c3, 4 * k, 4));
      }
    }
    __syncthreads();

    // Coalesced writeback: all 32 lanes in `wave` write 32 consecutive columns for each row `r`.
    const int base_row = rg * 32;
    const int col = cc * 32 + lane;
    const int r_limit = (base_row + 32 <= rows) ? 32 : (rows - base_row);
    for (int r = 0; r < r_limit; ++r) {
      const size_t dst_off = size_t(base_row + r) * cols + col;
      if constexpr (OUT_FP8) {
        out_fp8_e[dst_off] = s_tile[wave][r][lane];
      } else {
        out_bf16_e[dst_off] = s_tile[wave][r][lane];
      }
    }
    __syncthreads();
  }
}

// Coalesced unpack of rows `[row_start, row_start + row_count)` (`row_start % 32 == 0`) from
// a Wave32 5-bit `b5c` projection into contiguous `[row_count, cols]` BF16 for Tensor-Core GEMM.
// Grid: dim3((row_count + 127) / 128, cols / 32), Block: dim3(128).
__global__ __launch_bounds__(128) void b5c_unpack_bf16_kernel(
    const uint32_t *__restrict__ words,  // [rows_pad/32, cols/32, 5, 32]
    const __half *__restrict__ scales,   // [rows_pad/32, cols/32, 32]
    uint16_t *__restrict__ out_bf16,     // [row_count, cols]
    int row_start,
    int row_count,
    int cols)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int local_rg = blockIdx.x * 4 + wave;
  const int local_row = local_rg * 32 + lane;
  const int rg = (row_start >> 5) + local_rg;
  const int col_chunks = cols >> 5;
  const bool row_valid = (local_row < row_count);

  __shared__ uint16_t s_tile[4][32][33];

  const uint32_t *wbase = row_valid ? (words + size_t(rg) * col_chunks * 5 * 32 + lane) : nullptr;
  const __half   *sbase = row_valid ? (scales + size_t(rg) * col_chunks * 32 + lane) : nullptr;

  auto put = [&](int j, uint32_t u5, float sc) {
    s_tile[wave][lane][j] = f32_to_bf16_u16(float(int(u5) - 16) * sc);
  };

  const int cc = blockIdx.y;
  {
    if (row_valid) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      const uint32_t w0 = wp[0], w1 = wp[32], w2 = wp[64], w3 = wp[96], w4 = wp[128];
      const float sc = __half2float(sbase[size_t(cc) * 32]);

      const uint32_t u6  = (w0 >> 30) | ((w1 & 7u) << 2);
      const uint32_t u12 = (w1 >> 28) | ((w2 & 1u) << 4);
      const uint32_t u19 = (w2 >> 31) | ((w3 & 15u) << 1);
      const uint32_t u25 = (w3 >> 29) | ((w4 & 3u) << 3);

      put(0,  (w0 >> 0)  & 31u, sc); put(1,  (w0 >> 5)  & 31u, sc);
      put(2,  (w0 >> 10) & 31u, sc); put(3,  (w0 >> 15) & 31u, sc);
      put(4,  (w0 >> 20) & 31u, sc); put(5,  (w0 >> 25) & 31u, sc);
      put(6,  u6,               sc); put(7,  (w1 >> 3)  & 31u, sc);
      put(8,  (w1 >> 8)  & 31u, sc); put(9,  (w1 >> 13) & 31u, sc);
      put(10, (w1 >> 18) & 31u, sc); put(11, (w1 >> 23) & 31u, sc);
      put(12, u12,              sc); put(13, (w2 >> 1)  & 31u, sc);
      put(14, (w2 >> 6)  & 31u, sc); put(15, (w2 >> 11) & 31u, sc);
      put(16, (w2 >> 16) & 31u, sc); put(17, (w2 >> 21) & 31u, sc);
      put(18, (w2 >> 26) & 31u, sc); put(19, u19,               sc);
      put(20, (w3 >> 4)  & 31u, sc); put(21, (w3 >> 9)  & 31u, sc);
      put(22, (w3 >> 14) & 31u, sc); put(23, (w3 >> 19) & 31u, sc);
      put(24, (w3 >> 24) & 31u, sc); put(25, u25,               sc);
      put(26, (w4 >> 2)  & 31u, sc); put(27, (w4 >> 7)  & 31u, sc);
      put(28, (w4 >> 12) & 31u, sc); put(29, (w4 >> 17) & 31u, sc);
      put(30, (w4 >> 22) & 31u, sc); put(31, (w4 >> 27) & 31u, sc);
    }
    __syncthreads();

    const int base_local_row = local_rg * 32;
    const int col = cc * 32 + lane;
    const int r_limit = (base_local_row + 32 <= row_count) ? 32 : (row_count - base_local_row);
    for (int r = 0; r < r_limit; ++r) {
      out_bf16[size_t(base_local_row + r) * cols + col] = s_tile[wave][r][lane];
    }
  }
}

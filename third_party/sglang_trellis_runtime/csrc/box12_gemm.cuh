// SPDX-License-Identifier: Apache-2.0
// Load-time Wave32 swizzlers + unpack-once batched 5-bit b5c + GPU-routed Split-K/Dedup Trellis MoE.
#pragma once

#include "compat.cuh"
#include <algorithm>
#include <type_traits>

// ============================================================================
// 1. OpenMP Load-Time Swizzlers (0 extra VRAM bytes, <1.5s for 24 layers)
// ============================================================================

inline void swizzle_b5c_wave32_impl(
    const int8_t *numbers,      // [rows, cols] int8 in -16..15
    const uint16_t *scales_f16, // [rows, cols/32] f16 bits
    int rows,
    int cols,
    uint32_t *out_words,        // [rows_pad/32, cols/32, 5, 32] uint32
    uint16_t *out_scales)       // [rows_pad/32, cols/32, 32] uint16
{
  const int rows_pad = (rows + 31) & ~31;
  const int rg_count = rows_pad / 32;
  const int col_chunks = cols / 32;
  memset(out_words, 0, size_t(rg_count) * col_chunks * 5 * 32 * sizeof(uint32_t));
  memset(out_scales, 0, size_t(rg_count) * col_chunks * 32 * sizeof(uint16_t));

  #pragma omp parallel for schedule(static)
  for (int rg = 0; rg < rg_count; ++rg) {
    for (int lane = 0; lane < 32; ++lane) {
      int r = rg * 32 + lane;
      if (r >= rows) continue;
      const int8_t *nrow = numbers + size_t(r) * cols;
      const uint16_t *srow = scales_f16 + size_t(r) * col_chunks;
      for (int cc = 0; cc < col_chunks; ++cc) {
        out_scales[(size_t(rg) * col_chunks + cc) * 32 + lane] = srow[cc];
        uint32_t w[5] = {0, 0, 0, 0, 0};
        int bitpos = 0;
        for (int j = 0; j < 32; ++j) {
          uint32_t u = uint32_t(int(nrow[cc * 32 + j]) + 16) & 31u;
          int wi = bitpos >> 5;
          int bo = bitpos & 31;
          w[wi] |= (u << bo);
          if (bo + 5 > 32)
            w[wi + 1] |= (u >> (32 - bo));
          bitpos += 5;
        }
        uint32_t *dst = out_words + (size_t(rg) * col_chunks + cc) * 5 * 32 + lane;
        dst[0]   = w[0];
        dst[32]  = w[1];
        dst[64]  = w[2];
        dst[96]  = w[3];
        dst[128] = w[4];
      }
    }
  }
}

inline void swizzle_trellis_packed_impl(
    const uint8_t *planes_flat, // [bits, eb, rows, cols/8] uint8 contiguous
    int eb,
    int rows,
    int cols,
    int bits,
    uint32_t *out_words)        // [eb, rows/32, cols/32, bits, 32] uint32
{
  const int row_bytes = cols / 8;
  const int col_chunks = cols / 32;
  const int row_groups = rows / 32;
  const size_t plane_stride = size_t(eb) * rows * row_bytes;
  const size_t exp_out_stride = size_t(row_groups) * col_chunks * bits * 32;

  #pragma omp parallel for schedule(static)
  for (int e = 0; e < eb; ++e) {
    uint32_t *dst_e = out_words + size_t(e) * exp_out_stride;
    for (int rg = 0; rg < row_groups; ++rg) {
      for (int cc = 0; cc < col_chunks; ++cc) {
        uint32_t *chunk_out = dst_e + ((size_t(rg) * col_chunks + cc) * bits * 32);
        for (int lane = 0; lane < 32; ++lane) {
          int r = rg * 32 + lane;
          uint32_t pl[5] = {0, 0, 0, 0, 0};
          for (int p = 0; p < bits; ++p) {
            const uint8_t *b = planes_flat + size_t(p) * plane_stride
                             + (size_t(e) * rows + r) * row_bytes + cc * 4;
            pl[p] = (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16)
                  | (uint32_t(b[2]) << 8)  | uint32_t(b[3]);
          }
          chunk_out[lane] = pl[0];
          if (bits == 2) {
            chunk_out[32 + lane] = pl[1];
          } else if (bits == 3) {
            uint32_t c0 = 0, c1 = 0;
            for (int j = 0; j < 16; ++j) {
              int s = 31 - j;
              uint32_t ch = ((pl[1] >> s) & 1u) | (((pl[2] >> s) & 1u) << 1);
              c0 |= (ch << (2 * j));
            }
            for (int j = 0; j < 16; ++j) {
              int s = 15 - j;
              uint32_t ch = ((pl[1] >> s) & 1u) | (((pl[2] >> s) & 1u) << 1);
              c1 |= (ch << (2 * j));
            }
            chunk_out[32 + lane] = c0;
            chunk_out[64 + lane] = c1;
          } else if (bits == 4) {
            uint32_t ch[32];
            for (int j = 0; j < 32; ++j) {
              int s = 31 - j;
              ch[j] = ((pl[1] >> s) & 1u) | (((pl[2] >> s) & 1u) << 1) | (((pl[3] >> s) & 1u) << 2);
            }
            uint32_t c0 = 0, c1 = 0, c2 = 0;
            for (int k = 0; k < 10; ++k) {
              c0 |= (ch[k] << (3 * k));
              c1 |= (ch[10 + k] << (3 * k));
              c2 |= (ch[20 + k] << (3 * k));
            }
            c0 |= ((ch[30] & 3u) << 30);
            c1 |= (((ch[30] >> 2) & 1u) << 30) | ((ch[31] & 1u) << 31);
            c2 |= (((ch[31] >> 1) & 3u) << 30);
            chunk_out[32 + lane] = c0;
            chunk_out[64 + lane] = c1;
            chunk_out[96 + lane] = c2;
          } else {
            for (int g = 0; g < 4; ++g) {
              uint32_t cg = 0;
              for (int k = 0; k < 8; ++k) {
                int s = 31 - (g * 8 + k);
                uint32_t ch = ((pl[1] >> s) & 1u) | (((pl[2] >> s) & 1u) << 1)
                            | (((pl[3] >> s) & 1u) << 2) | (((pl[4] >> s) & 1u) << 3);
                cg |= (ch << (4 * k));
              }
              chunk_out[(1 + g) * 32 + lane] = cg;
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// 2. Unpack-Once Wave32 5-bit b5c Split-K & Batched GEMV/GEMM (B=1..arbitrary)
// ============================================================================

template <int BT, bool FullTile = false>
__device__ __forceinline__ void dot32_b5_unpack_once(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    float sc,
    const uint16_t *__restrict__ x_bf16,
    int b_base, int b_total, int cols, int cc,
    float acc[BT])
{
  // Unpack 8 signed weights ONCE in registers, multiply against all BT tokens in this tile.
  auto step8 = [&](int seg, uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                   uint32_t u4, uint32_t u5, uint32_t u6, uint32_t u7,
                   float d_acc[BT]) {
    // Bit-exact float(int(u) - 16) for u in [0, 31] via IEEE-754 magic-bit bias
    // (0x4B400000 = 12582912.0f -> ULP=1.0; eliminates 8 I2FP + 8 IADD per segment).
    constexpr uint32_t kF32IntMagic = 0x4B400000u;
    constexpr float kF32IntBias16 = -12582928.0f;
    const float f0 = __uint_as_float(kF32IntMagic | u0) + kF32IntBias16;
    const float f1 = __uint_as_float(kF32IntMagic | u1) + kF32IntBias16;
    const float f2 = __uint_as_float(kF32IntMagic | u2) + kF32IntBias16;
    const float f3 = __uint_as_float(kF32IntMagic | u3) + kF32IntBias16;
    const float f4 = __uint_as_float(kF32IntMagic | u4) + kF32IntBias16;
    const float f5 = __uint_as_float(kF32IntMagic | u5) + kF32IntBias16;
    const float f6 = __uint_as_float(kF32IntMagic | u6) + kF32IntBias16;
    const float f7 = __uint_as_float(kF32IntMagic | u7) + kF32IntBias16;
    #pragma unroll
    for (int b = 0; b < BT; ++b) {
      int bg = b_base + b;
      if (FullTile || bg < b_total) {
        const uint4 v8 = (reinterpret_cast<const uint4 *>(x_bf16 + size_t(bg) * cols) + cc * 4)[seg];
        float a0 = fmaf(f0, __uint_as_float(v8.x << 16), d_acc[b]);
        a0 = fmaf(f1, __uint_as_float(v8.x & 0xFFFF0000u), a0);
        a0 = fmaf(f2, __uint_as_float(v8.y << 16), a0);
        a0 = fmaf(f3, __uint_as_float(v8.y & 0xFFFF0000u), a0);
        a0 = fmaf(f4, __uint_as_float(v8.z << 16), a0);
        a0 = fmaf(f5, __uint_as_float(v8.z & 0xFFFF0000u), a0);
        a0 = fmaf(f6, __uint_as_float(v8.w << 16), a0);
        a0 = fmaf(f7, __uint_as_float(v8.w & 0xFFFF0000u), a0);
        d_acc[b] = a0;
      }
    }
  };

  float d_acc[BT];
  #pragma unroll
  for (int b = 0; b < BT; ++b) d_acc[b] = 0.0f;

  uint32_t u6  = (w0 >> 30) | ((w1 & 7u) << 2);
  uint32_t u12 = (w1 >> 28) | ((w2 & 1u) << 4);
  uint32_t u19 = (w2 >> 31) | ((w3 & 15u) << 1);
  uint32_t u25 = (w3 >> 29) | ((w4 & 3u) << 3);

  step8(0, (w0 >> 0) & 31u, (w0 >> 5) & 31u, (w0 >> 10) & 31u, (w0 >> 15) & 31u,
           (w0 >> 20) & 31u, (w0 >> 25) & 31u, u6, (w1 >> 3) & 31u, d_acc);
  step8(1, (w1 >> 8) & 31u, (w1 >> 13) & 31u, (w1 >> 18) & 31u, (w1 >> 23) & 31u,
           u12, (w2 >> 1) & 31u, (w2 >> 6) & 31u, (w2 >> 11) & 31u, d_acc);
  step8(2, (w2 >> 16) & 31u, (w2 >> 21) & 31u, (w2 >> 26) & 31u, u19,
           (w3 >> 4) & 31u, (w3 >> 9) & 31u, (w3 >> 14) & 31u, (w3 >> 19) & 31u, d_acc);
  step8(3, (w3 >> 24) & 31u, u25, (w4 >> 2) & 31u, (w4 >> 7) & 31u,
           (w4 >> 12) & 31u, (w4 >> 17) & 31u, (w4 >> 22) & 31u, (w4 >> 27) & 31u, d_acc);

  #pragma unroll
  for (int b = 0; b < BT; ++b) acc[b] = fmaf(d_acc[b], sc, acc[b]);
}

template <int SK, int BT, bool FullTile = false>
__global__ __launch_bounds__(FullTile ? 128 : 32) void b5c_gemm_splitk_kernel(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16, // [b_total, cols]
    float *__restrict__ part_y,          // [b_total, SK, rows] (if SK>1)
    uint16_t *__restrict__ out_bf16,     // [b_total, rows] (if SK==1 && !out_f32)
    float *__restrict__ out_f32,         // [b_total, rows] (if SK==1 && out_f32)
    int b_total,
    int rows,
    int cols,
    float softcap_val)
{
  static_assert(!FullTile || (SK == 1 && BT == 8));
  // One warp per (row group, token tile). At B=16 pair the two token
  // tiles on one SM so both warps can hit the same packed weights.
  const int lane = threadIdx.x;
  const int rg = FullTile ? blockIdx.x * blockDim.z + threadIdx.z : blockIdx.x;
  const int sp = blockIdx.y;
  const int b_base = (FullTile ? threadIdx.y : blockIdx.z) * BT;
  const int row = rg * 32 + lane;
  if (row >= rows) return;

  const int col_chunks = cols / 32;
  const int g_per_sp = (col_chunks + SK - 1) / SK;
  const int g_start = sp * g_per_sp;
  const int g_end = (g_start + g_per_sp < col_chunks) ? (g_start + g_per_sp) : col_chunks;

  const uint32_t *wbase = words + size_t(rg) * col_chunks * 5 * 32 + lane;
  const __half *sbase = scales + size_t(rg) * col_chunks * 32 + lane;

  float acc[BT];
  #pragma unroll
  for (int b = 0; b < BT; ++b) acc[b] = 0.0f;

  for (int cc = g_start; cc < g_end; ++cc) {
    const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
    uint32_t w0 = wp[0], w1 = wp[32], w2 = wp[64], w3 = wp[96], w4 = wp[128];
    float sc = __half2float(sbase[size_t(cc) * 32]);
    dot32_b5_unpack_once<BT, FullTile>(w0, w1, w2, w3, w4, sc, x_bf16, b_base, b_total, cols, cc, acc);
  }

  if constexpr (SK > 1) {
    #pragma unroll
    for (int b = 0; b < BT; ++b) {
      int bg = b_base + b;
      if (bg < b_total)
        part_y[(size_t(bg) * SK + sp) * rows + row] = acc[b];
    }
  } else {
    #pragma unroll
    for (int b = 0; b < BT; ++b) {
      int bg = b_base + b;
      if (FullTile || bg < b_total) {
        float v = acc[b];
        if (softcap_val > 0.0f) v = tanhf(v / softcap_val) * softcap_val;
        if (out_f32) out_f32[size_t(bg) * rows + row] = v;
        else         out_bf16[size_t(bg) * rows + row] = f32_to_bf16_u16(v);
      }
    }
  }
}

template <int SK>
__global__ void reduce_splitk_b5c_kernel(
    const float *__restrict__ part_y,
    uint16_t *__restrict__ out_bf16,
    float *__restrict__ out_f32,
    int B, int rows, float softcap_val)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = B * rows;
  if (idx >= tot) return;
  int b = idx / rows;
  int r = idx - b * rows;
  float s = part_y[(size_t(b) * SK) * rows + r];
  #pragma unroll
  for (int sp = 1; sp < SK; ++sp)
    s += part_y[(size_t(b) * SK + sp) * rows + r];
  if (softcap_val > 0.0f) s = tanhf(s / softcap_val) * softcap_val;
  if (out_f32) out_f32[idx] = s;
  else         out_bf16[idx] = f32_to_bf16_u16(s);
}

// 4-warp K-cooperative 5-bit b5c Split-K kernel (128 threads/CTA = 4 warps splitting cc).
// Quadruples active warps/SM on 188-SM sm_120 and eliminates Split-K reduction at SK=1!
template <int SK, int BT>
__global__ __launch_bounds__(128) void b5c_gemm_coop4_splitk_kernel(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    float *__restrict__ part_y,
    uint16_t *__restrict__ out_bf16,
    float *__restrict__ out_f32,
    int b_total,
    int rows,
    int cols,
    float softcap_val)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31
  const int rg = blockIdx.x;
  const int sp = blockIdx.y;
  const int b_base = blockIdx.z * BT;
  const int row = rg * 32 + lane;

  const int col_chunks = cols / 32;
  const int g_per_sp = (col_chunks + SK - 1) / SK;
  const int g_start = sp * g_per_sp;
  const int g_end = (g_start + g_per_sp < col_chunks) ? (g_start + g_per_sp) : col_chunks;

  float acc[BT];
  #pragma unroll
  for (int b = 0; b < BT; ++b) acc[b] = 0.0f;

  if (row < rows) {
    const uint32_t *wbase = words + size_t(rg) * col_chunks * 5 * 32 + lane;
    const __half *sbase = scales + size_t(rg) * col_chunks * 32 + lane;
    const int cc0 = g_start + wave;
    if (cc0 < g_end) {
      const uint32_t *wp = wbase + size_t(cc0) * (5 * 32);
      uint32_t w0 = wp[0], w1 = wp[32], w2 = wp[64], w3 = wp[96], w4 = wp[128];
      float sc = __half2float(sbase[size_t(cc0) * 32]);
      for (int cc = cc0; cc < g_end; cc += 4) {
        uint32_t nw0 = 0, nw1 = 0, nw2 = 0, nw3 = 0, nw4 = 0;
        float nsc = 0.0f;
        if (cc + 4 < g_end) {
          const uint32_t *nwp = wbase + size_t(cc + 4) * (5 * 32);
          nw0 = nwp[0]; nw1 = nwp[32]; nw2 = nwp[64]; nw3 = nwp[96]; nw4 = nwp[128];
          nsc = __half2float(sbase[size_t(cc + 4) * 32]);
        }
        dot32_b5_unpack_once<BT>(w0, w1, w2, w3, w4, sc, x_bf16, b_base, b_total, cols, cc, acc);
        w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
      }
    }
  }

  __shared__ float s_acc[4][BT][32];
  #pragma unroll
  for (int b = 0; b < BT; ++b) s_acc[wave][b][lane] = acc[b];
  __syncthreads();

  if (wave == 0 && row < rows) {
    #pragma unroll
    for (int b = 0; b < BT; ++b) {
      int bg = b_base + b;
      if (bg < b_total) {
        float v = (s_acc[0][b][lane] + s_acc[1][b][lane]) + (s_acc[2][b][lane] + s_acc[3][b][lane]);
        if constexpr (SK > 1) {
          part_y[(size_t(bg) * SK + sp) * rows + row] = v;
        } else {
          if (softcap_val > 0.0f) v = tanhf(v / softcap_val) * softcap_val;
          if (out_f32) out_f32[size_t(bg) * rows + row] = v;
          else         out_bf16[size_t(bg) * rows + row] = f32_to_bf16_u16(v);
        }
      }
    }
  }
}

// Fused multi-projection 4-warp K-cooperative Wave32 b5c kernel: runs up to 5 projections
// (wq/wk/wv/wr/gate_attn) in ONE launch (268 CTAs x 4 warps = 1072 warps, zero Split-K reduction!).
template <int BT, bool FullTile = false>
__global__ __launch_bounds__(128) void b5c_multi5_sk1_kernel(
    B5CMulti5Desc desc,
    int b_total)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  // At B=16 schedule the two readers of each packed row group next to
  // each other, rather than streaming all five projections twice.
  static_assert(!FullTile || BT == 8);
  const bool paired = FullTile && b_total == 2 * BT;
  const int g_rg = paired ? blockIdx.x / 2 : blockIdx.x;
  const int b_base = (paired ? blockIdx.x % 2 : blockIdx.z) * BT;
  if (g_rg >= desc.total_rgs) return;

  // Locate which of the <=5 projections owns g_rg (5 comparisons, uniform across CTA!).
  int idx = 0;
  #pragma unroll
  for (int i = 0; i < 5; ++i) {
    if (i < desc.count && g_rg >= desc.items[i].rg_start && g_rg < desc.items[i].rg_end)
      idx = i;
  }
  const B5CProjItem it = desc.items[idx];
  const int rg = g_rg - it.rg_start;
  const int row = rg * 32 + lane;
  const int cols = desc.cols;
  const int col_chunks = cols / 32;

  float acc[BT];
  #pragma unroll
  for (int b = 0; b < BT; ++b) acc[b] = 0.0f;

  if (row < it.rows) {
    const uint32_t *wbase = it.words + size_t(rg) * col_chunks * 5 * 32 + lane;
    const __half *sbase = it.scales + size_t(rg) * col_chunks * 32 + lane;
    for (int cc = wave; cc < col_chunks; cc += 4) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      uint32_t w0 = wp[0], w1 = wp[32], w2 = wp[64], w3 = wp[96], w4 = wp[128];
      float sc = __half2float(sbase[size_t(cc) * 32]);
      dot32_b5_unpack_once<BT, FullTile>(w0, w1, w2, w3, w4, sc, it.x_bf16, b_base, b_total, cols, cc, acc);
    }
  }

  __shared__ float s_acc[4][BT][32];
  #pragma unroll
  for (int b = 0; b < BT; ++b) s_acc[wave][b][lane] = acc[b];
  __syncthreads();

  // On a full tile all four warps can finish independent token pairs.
  // Keep the reduction tree for each token identical to the tail path.
  constexpr int per_wave = FullTile ? BT / 4 : BT;
  if ((FullTile || wave == 0) && row < it.rows) {
    #pragma unroll
    for (int i = 0; i < per_wave; ++i) {
      const int b = FullTile ? wave * per_wave + i : i;
      const int bg = b_base + b;
      if (FullTile || bg < b_total) {
        float v = (s_acc[0][b][lane] + s_acc[1][b][lane]) + (s_acc[2][b][lane] + s_acc[3][b][lane]);
        it.out_bf16[size_t(bg) * it.rows + row] = f32_to_bf16_u16(v);
      }
    }
  }
}

// 1-warp-per-CTA Split-K (SK=4 or SK=8) Wave32 b5c multi-5 kernel:
// SK=8 launches 268*8 = 2,144 1-warp CTAs at B=1 (~11.4 warps/SM on 188-SM GPUs vs 5.7 for SK=4),
// zero __syncthreads(), zero SMEM, fixed arithmetic across B=1..8 for 5+3==8 bit-exactness.
template <int BT, int SK = 4>
__global__ __launch_bounds__(32) void b5c_multi5_sk_warp_kernel(
    B5CMulti5Desc desc,
    float *__restrict__ part_buf, // [B, SK, desc.total_rgs * 32]
    int b_total)
{
  const int lane = threadIdx.x; // 0..31
  const int g_rg = blockIdx.x;
  const int sp = blockIdx.y;    // 0..SK-1
  const int b_base = blockIdx.z * BT;
  if (g_rg >= desc.total_rgs) return;

  int idx = 0;
  #pragma unroll
  for (int i = 0; i < 5; ++i) {
    if (i < desc.count && g_rg >= desc.items[i].rg_start && g_rg < desc.items[i].rg_end)
      idx = i;
  }
  const B5CProjItem it = desc.items[idx];
  const int rg = g_rg - it.rg_start;
  const int row = rg * 32 + lane;
  if (row >= it.rows) return;

  const int cols = desc.cols;
  const int col_chunks = cols / 32;
  const uint32_t *wbase = it.words + size_t(rg) * col_chunks * 5 * 32 + lane;
  const __half *sbase = it.scales + size_t(rg) * col_chunks * 32 + lane;

  float acc[BT];
  #pragma unroll
  for (int b = 0; b < BT; ++b) acc[b] = 0.0f;

  // Software-pipelined next-chunk weight prefetch overlaps HBM latency with unpack+FMA.
  if (sp < col_chunks) {
    const uint32_t *wp0 = wbase + size_t(sp) * (5 * 32);
    uint32_t w0 = wp0[0], w1 = wp0[32], w2 = wp0[64], w3 = wp0[96], w4 = wp0[128];
    float sc = __half2float(sbase[size_t(sp) * 32]);
    for (int cc = sp; cc < col_chunks; cc += SK) {
      uint32_t nw0 = 0, nw1 = 0, nw2 = 0, nw3 = 0, nw4 = 0;
      float nsc = 0.0f;
      if (cc + SK < col_chunks) {
        const uint32_t *nwp = wbase + size_t(cc + SK) * (5 * 32);
        nw0 = nwp[0]; nw1 = nwp[32]; nw2 = nwp[64]; nw3 = nwp[96]; nw4 = nwp[128];
        nsc = __half2float(sbase[size_t(cc + SK) * 32]);
      }
      dot32_b5_unpack_once<BT>(w0, w1, w2, w3, w4, sc, it.x_bf16, b_base, b_total, cols, cc, acc);
      w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
    }
  }

  const size_t total_rows = size_t(desc.total_rgs) * 32;
  const size_t g_row = size_t(g_rg) * 32 + lane;
  #pragma unroll
  for (int b = 0; b < BT; ++b) {
    int bg = b_base + b;
    if (bg < b_total)
      part_buf[(size_t(bg) * SK + sp) * total_rows + g_row] = acc[b];
  }
}

template <int SK = 4>
__global__ __launch_bounds__(256) void reduce_b5c_multi5_sk_kernel(
    B5CMulti5Desc desc,
    const float *__restrict__ part_buf,
    int b_total)
{
  const size_t total_rows = size_t(desc.total_rgs) * 32;
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(b_total) * total_rows) return;
  const int bg = int(idx / total_rows);
  const int g_row = int(idx - size_t(bg) * total_rows);
  const int g_rg = g_row >> 5;
  int item_i = 0;
  #pragma unroll
  for (int i = 0; i < 5; ++i) {
    if (i < desc.count && g_rg >= desc.items[i].rg_start && g_rg < desc.items[i].rg_end)
      item_i = i;
  }
  const B5CProjItem it = desc.items[item_i];
  const int row = g_row - it.rg_start * 32;
  if (row >= it.rows) return;

  const size_t base = size_t(bg) * SK * total_rows + g_row;
  float v;
  if constexpr (SK == 8) {
    float v0 = (part_buf[base] + part_buf[base + total_rows])
             + (part_buf[base + 2 * total_rows] + part_buf[base + 3 * total_rows]);
    float v1 = (part_buf[base + 4 * total_rows] + part_buf[base + 5 * total_rows])
             + (part_buf[base + 6 * total_rows] + part_buf[base + 7 * total_rows]);
    v = v0 + v1;
  } else {
    v = (part_buf[base] + part_buf[base + total_rows])
      + (part_buf[base + 2 * total_rows] + part_buf[base + 3 * total_rows]);
  }
  it.out_bf16[size_t(bg) * it.rows + row] = f32_to_bf16_u16(v);
}

// ============================================================================
// 3. Multi-CTA GPU-Side MoE Router (128 CTAs/tok + 1-Warp Zero-Barrier Top-8!)
// ============================================================================

__global__ __launch_bounds__(32) void router_scores_kernel(
    const uint16_t *__restrict__ x_bf16,      // [B, H=2304]
    const uint16_t *__restrict__ w_bf16,      // [128, H=2304]
    const float *__restrict__ bias_f32,       // [128]
    float *__restrict__ out_scores,           // [B, 128]
    float *__restrict__ out_keys,             // [B, 128]
    int H)
{
  const int b = blockIdx.y;
  const int e = blockIdx.x; // 128 1-warp CTAs/tok -> saturates 128 SMs at B=1!
  const int lane = threadIdx.x;
  if (e >= 128) return;

  const uint4 *x4 = reinterpret_cast<const uint4 *>(x_bf16 + size_t(b) * H);
  const uint4 *w4 = reinterpret_cast<const uint4 *>(w_bf16 + size_t(e) * H);
  const int n_u4 = H >> 3;
  float acc = 0.0f;
  for (int i = lane; i < n_u4; i += 32) {
    uint4 xv = x4[i];
    uint4 wv = w4[i];
    acc = fmaf(__uint_as_float(xv.x << 16),         __uint_as_float(wv.x << 16),         acc);
    acc = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(wv.x & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(xv.y << 16),         __uint_as_float(wv.y << 16),         acc);
    acc = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), __uint_as_float(wv.y & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(xv.z << 16),         __uint_as_float(wv.z << 16),         acc);
    acc = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), __uint_as_float(wv.z & 0xFFFF0000u), acc);
    acc = fmaf(__uint_as_float(xv.w << 16),         __uint_as_float(wv.w << 16),         acc);
    acc = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), __uint_as_float(wv.w & 0xFFFF0000u), acc);
  }
  acc = warp_sum32(acc);
  if (lane == 0) {
    float sc = 1.0f / (1.0f + expf(-acc));
    out_scores[b * 128 + e] = sc;
    out_keys[b * 128 + e] = sc + bias_f32[e];
  }
}

__global__ __launch_bounds__(32) void router_pick8_kernel(
    const float *__restrict__ scores,         // [B, 128]
    const float *__restrict__ keys,           // [B, 128]
    int32_t *__restrict__ out_ids,            // [B, 8]
    float *__restrict__ out_rw,               // [B, 8]
    float route_scale)
{
  // Single warp (32 lanes x 4 keys = 128 experts): zero __syncthreads() and bit-exact tie-breaking.
  const int b = blockIdx.x;
  const int lane = threadIdx.x; // 0..31
  float kv[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j)
    kv[j] = keys[b * 128 + j * 32 + lane];

  int chosen[8];
  float rw[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = kv[0];
    int bi = lane;
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
      int idx = j * 32 + lane;
      if (kv[j] > bv || (kv[j] == bv && idx < bi)) {
        bv = kv[j];
        bi = idx;
      }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      float ov = gpu_shfl_xor32(bv, mask);
      int oi = __float_as_int(gpu_shfl_xor32(__int_as_float(bi), mask));
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    chosen[k] = bi;
    if (lane == 0) rw[k] = scores[b * 128 + bi];
    if ((bi & 31) == lane) kv[bi >> 5] = -1e38f;
  }

  if (lane == 0) {
    float sum_rw = rw[0] + rw[1] + rw[2] + rw[3] + rw[4] + rw[5] + rw[6] + rw[7];
    float inv = route_scale / (sum_rw + 1e-20f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      out_ids[b * 8 + k] = chosen[k];
      out_rw[b * 8 + k] = rw[k] * inv;
    }
  }
}

// Fused Split-K Router Reduce + Sigmoid + Bias + Top-8 Pick (1 warp/token, zero barriers!).
// Consumes part_scores[SK, B, 128] produced by bf16_router_scores_mma_sk_kernel<SK>.
template <int SK>
__global__ __launch_bounds__(32) void router_pick8_reduce_kernel(
    const float *__restrict__ part_scores,    // [SK, B, 128]
    const float *__restrict__ bias_f32,       // [128]
    float *__restrict__ out_scores,           // [B, 128] (written for optional probe parity)
    int32_t *__restrict__ out_ids,            // [B, 8]
    float *__restrict__ out_rw,               // [B, 8]
    int B, float route_scale)
{
  const int b = blockIdx.x;
  const int lane = threadIdx.x; // 0..31
  const size_t sp_stride = size_t(B) * 128;
  float sv[4], kv[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = j * 32 + lane;
    const float *p = part_scores + size_t(b) * 128 + e;
    float s = p[0];
    #pragma unroll
    for (int sp = 1; sp < SK; ++sp) s += p[size_t(sp) * sp_stride];
    float sc = 1.0f / (1.0f + expf(-s));
    sv[j] = sc;
    kv[j] = sc + bias_f32[e];
    if (out_scores) out_scores[size_t(b) * 128 + e] = sc;
  }

  int chosen[8];
  float rw[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float bv = kv[0];
    int bi = lane;
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
      int idx = j * 32 + lane;
      if (kv[j] > bv || (kv[j] == bv && idx < bi)) {
        bv = kv[j];
        bi = idx;
      }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      float ov = gpu_shfl_xor32(bv, mask);
      int oi = __float_as_int(gpu_shfl_xor32(__int_as_float(bi), mask));
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    chosen[k] = bi;
    float picked_s = sv[bi >> 5];
    picked_s = gpu_shfl_idx32(picked_s, bi & 31);
    if (lane == 0) rw[k] = picked_s;
    if ((bi & 31) == lane) kv[bi >> 5] = -1e38f;
  }

  if (lane == 0) {
    float sum_rw = rw[0] + rw[1] + rw[2] + rw[3] + rw[4] + rw[5] + rw[6] + rw[7];
    float inv = route_scale / (sum_rw + 1e-20f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      out_ids[b * 8 + k] = chosen[k];
      out_rw[b * 8 + k] = rw[k] * inv;
    }
  }
}

// ============================================================================
// 4. GPU-Side Dedup Planner + Split-K (B=1) & Batched Dedup (B>=2) Trellis MoE
// ============================================================================

__global__ __launch_bounds__(128) void trellis_plan_dedup_kernel(
    const int32_t *__restrict__ exp_ids, // [M = B*8]
    int M,
    TrellisDedupPlan *__restrict__ plan)
{
  const int e = threadIdx.x; // 0..127
  __shared__ int32_t s_eids[1024];
  __shared__ int32_t s_rank[1024];
  __shared__ int32_t s_cnt[128];
  __shared__ int32_t s_off[128];
  __shared__ uint32_t s_totals[3];
  __shared__ uint32_t s_tile_totals[3];

  s_cnt[e] = 0;
  __syncthreads();

  // Parallel SMEM histogram + per-expert rank assignment (<=8 iters/thread at M=1024!).
  for (int i = e; i < M; i += 128) {
    int ex = exp_ids[i];
    s_eids[i] = ex;
    s_rank[i] = atomicAdd(&s_cnt[ex], 1);
  }
  __syncthreads();

  const int cnt = s_cnt[e];
  const int lane = e & 31;
  const int group = e >> 5;
  const uint32_t own = (uint32_t(cnt) << 16) | uint32_t(cnt > 0);
  const uint32_t nt16 = uint32_t((cnt + 15) >> 4);
  const uint32_t nt32 = uint32_t((cnt + 31) >> 5);
  // Pack both tile counts into one 32-bit prefix scan (sum nt16 <= 184, sum nt32 <= 156).
  const uint32_t t_own = (nt32 << 16) | nt16;
  uint32_t prefix = own;
  uint32_t t_prefix = t_own;
  #pragma unroll
  for (int delta = 1; delta < 32; delta <<= 1) {
    const uint32_t prev = gpu_shfl_up32_u32(prefix, delta);
    const uint32_t prev_t = gpu_shfl_up32_u32(t_prefix, delta);
    if (lane >= delta) {
      prefix += prev;
      t_prefix += prev_t;
    }
  }
  if (lane == 31 && group < 3) {
    s_totals[group] = prefix;
    s_tile_totals[group] = t_prefix;
  }
  __syncthreads();

  if (group > 0) { prefix += s_totals[0]; t_prefix += s_tile_totals[0]; }
  if (group > 1) { prefix += s_totals[1]; t_prefix += s_tile_totals[1]; }
  if (group > 2) { prefix += s_totals[2]; t_prefix += s_tile_totals[2]; }
  if (e == 127) {
    plan->unique_count = int32_t(prefix & 0xFFFFu);
    plan->tile16_count = int32_t(t_prefix & 0xFFFFu);
    plan->tile32_count = int32_t(t_prefix >> 16);
  }

  const uint32_t base = prefix - own;
  const uint32_t t_base = t_prefix - t_own;
  const int off = int(base >> 16);
  s_off[e] = off;
  if (cnt > 0) {
    const int u = int(base & 0xFFFFu);
    plan->unique_expert[u] = e;
    plan->count[u] = cnt;
    plan->offset[u] = off;
    const int t16_0 = int(t_base & 0xFFFFu);
    for (int k = 0; k < int(nt16); ++k) {
      plan->tile16_u[t16_0 + k] = u;
      plan->tile16_base[t16_0 + k] = k * 16;
    }
    const int t32_0 = int(t_base >> 16);
    for (int k = 0; k < int(nt32); ++k) {
      plan->tile32_u[t32_0 + k] = u;
      plan->tile32_base[t32_0 + k] = k * 32;
    }
  }
  __syncthreads();

  // Parallel scatter (<=8 iters/thread at M=1024 -> ~10x faster than 2048-iter scan!).
  for (int i = e; i < M; i += 128) {
    const int ex = s_eids[i];
    const int pos = s_off[ex] + s_rank[i];
    plan->slot_idx[pos] = i;
    plan->tok_idx[pos] = i >> 3;
  }
}

// Fast single-token / small-M Split-K FP16-LDS Trellis MoE kernel (SK=1,2,4).
template <int COLS, int BLOCK_THREADS, int SK>
__global__ __launch_bounds__(BLOCK_THREADS) void trellis_moe_gemv_f16lds_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const int32_t *__restrict__ expert_ids, // [M]
    const uint16_t *__restrict__ x_bf16,    // [B, COLS] (if x_div_k==8) or [M, COLS] (if x_div_k==1)
    const __half *__restrict__ tbl2,
    const __half *__restrict__ tbl3,
    const __half *__restrict__ tbl4,
    const __half *__restrict__ tbl5,
    float *__restrict__ part_y,             // [SK, M, ROWS] (used whenever non-null!)
    uint16_t *__restrict__ out_bf16,        // [M, ROWS] (used if SK==1 && part_y==nullptr)
    int ROWS,
    int x_div_k)                            // 8 for gate-up, 1 for down
{
  constexpr int COL_CHUNKS = COLS / 32;
  constexpr int CHUNKS_PER_SP = COL_CHUNKS / SK;
  constexpr int X_PER_SP = CHUNKS_PER_SP * 32;
  constexpr int WAVES = BLOCK_THREADS / 32;

  const int m_id = blockIdx.y;
  const int sp = blockIdx.z;
  const int e = expert_ids[m_id];
  const TrellisExpertMeta meta = metas[e];
  const int bits = meta.bits;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * WAVES + wave;
  const int row = rg * 32 + lane;
  const int cc_start = sp * CHUNKS_PER_SP;
  const int cc_end = cc_start + CHUNKS_PER_SP;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  float *s_x = reinterpret_cast<float *>(smem_raw);
  // 99.53% of experts are b2/b3/b4 (<=4096 entries -> <=16 KB as float32), so unpack the
  // FP16 codebook to FP32 once in the prologue to drop 32 H2F ops/chunk and halve SMEM bank
  // collisions. Only b5 (8192 entries, 0.47%) stays FP16 in the same 16 KB SMEM slab.
  float *s_tbl_f = reinterpret_cast<float *>(s_x + X_PER_SP);
  __half *s_tbl = reinterpret_cast<__half *>(s_x + X_PER_SP);

  const int x_row = (x_div_k > 1) ? (m_id >> 3) : m_id;
  const uint2 *x_src2 = reinterpret_cast<const uint2 *>(x_bf16 + size_t(x_row) * COLS + cc_start * 32);
  float4 *s_x4 = reinterpret_cast<float4 *>(s_x);
  for (int i = tid; i < (X_PER_SP >> 2); i += BLOCK_THREADS) {
    uint2 v = x_src2[i];
    s_x4[i] = make_float4(
        bf16_to_f32_u16(uint16_t(v.x)),
        bf16_to_f32_u16(uint16_t(v.x >> 16)),
        bf16_to_f32_u16(uint16_t(v.y)),
        bf16_to_f32_u16(uint16_t(v.y >> 16)));
  }

  const __half *g_tbl = (bits == 2) ? tbl2 : (bits == 3) ? tbl3 : (bits == 4) ? tbl4 : tbl5;
  if (bits == 2) {
    // 4096-entry __half2 pair LUT fits in the exact same 16 KB SMEM slab, halving LDS on
    // 24.7% of visit-weighted experts while staying bit-exact to scalar __half2float lookups.
    const uint32_t *g_pair = reinterpret_cast<const uint32_t *>(tbl2);
    uint4 *s_pair4 = reinterpret_cast<uint4 *>(s_tbl);
    for (int s10 = tid; s10 < 1024; s10 += BLOCK_THREADS) {
      const uint32_t a = g_pair[s10 >> 1];
      const uint32_t b = g_pair[s10 & 511];
      const uint32_t a0 = a & 0xFFFFu, a1 = a >> 16;
      const uint32_t b0 = b & 0xFFFFu, b1 = b >> 16;
      s_pair4[s10] = make_uint4(
          a0 | (b0 << 16), a0 | (b1 << 16),
          a1 | (b0 << 16), a1 | (b1 << 16));
    }
  } else if (bits <= 4) {
    const int tbl_pairs = (512 << (bits - 1)) >> 1;
    const __half2 *g_tbl2 = reinterpret_cast<const __half2 *>(g_tbl);
    float2 *s_tbl2 = reinterpret_cast<float2 *>(s_tbl_f);
    for (int i = tid; i < tbl_pairs; i += BLOCK_THREADS)
      s_tbl2[i] = __half22float2(g_tbl2[i]);
  } else {
    const int tbl_u4 = (512 << (bits - 1)) >> 3;
    const uint4 *g_tbl4 = reinterpret_cast<const uint4 *>(g_tbl);
    uint4 *s_tbl4 = reinterpret_cast<uint4 *>(s_tbl);
    for (int i = tid; i < tbl_u4; i += BLOCK_THREADS)
      s_tbl4[i] = g_tbl4[i];
  }
  __syncthreads();

  if (row >= ROWS) return;

  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * bits * 32 + lane;
  uint32_t state = (sp == 0)
      ? uint32_t(meta.starts[row])
      : wbase[size_t(cc_start - 1) * (bits * 32)];

  float acc0 = 0.0f, acc1 = 0.0f;

  if (bits == 2) {
    const __half2 *s_pair = reinterpret_cast<const __half2 *>(s_tbl);
    const uint32_t *wp0 = wbase + size_t(cc_start) * (2 * 32);
    uint32_t p0 = wp0[0], p1 = wp0[32];
    for (int cc = cc_start; cc < cc_end; ++cc) {
      uint32_t np0 = 0, np1 = 0;
      if (cc + 1 < cc_end) {
        const uint32_t *nwp = wbase + size_t(cc + 1) * (2 * 32);
        np0 = nwp[0]; np1 = nwp[32];
      }
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float *xp = s_x + (cc - cc_start) * 32;
      #pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t idx = (gpu_ubfe_u32(hi, 6 - j, 10) << 2) | gpu_ubfe_u32(p1, 30 - j, 2);
        float2 w = __half22float2(s_pair[idx]);
        acc0 = fmaf(w.x, xp[j], acc0);
        acc1 = fmaf(w.y, xp[j + 1], acc1);
      }
      #pragma unroll
      for (int j = 8; j < 32; j += 2) {
        uint32_t idx = (gpu_ubfe_u32(p0, 30 - j, 10) << 2) | gpu_ubfe_u32(p1, 30 - j, 2);
        float2 w = __half22float2(s_pair[idx]);
        acc0 = fmaf(w.x, xp[j], acc0);
        acc1 = fmaf(w.y, xp[j + 1], acc1);
      }
      p0 = np0; p1 = np1;
    }
  } else if (bits == 3) {
    const uint32_t *wp0 = wbase + size_t(cc_start) * (3 * 32);
    uint32_t p0 = wp0[0], c0 = wp0[32], c1 = wp0[64];
    for (int cc = cc_start; cc < cc_end; ++cc) {
      uint32_t np0 = 0, nc0 = 0, nc1 = 0;
      if (cc + 1 < cc_end) {
        const uint32_t *nwp = wbase + size_t(cc + 1) * (3 * 32);
        np0 = nwp[0]; nc0 = nwp[32]; nc1 = nwp[64];
      }
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float *xp = s_x + (cc - cc_start) * 32;
      #pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (gpu_ubfe_u32(hi, 7 - j, 9) << 2) | gpu_ubfe_u32(c0, 2 * j, 2);
        uint32_t i1 = (gpu_ubfe_u32(hi, 6 - j, 9) << 2) | gpu_ubfe_u32(c0, 2 * j + 2, 2);
        acc0 = fmaf(s_tbl_f[i0], xp[j], acc0);
        acc1 = fmaf(s_tbl_f[i1], xp[j + 1], acc1);
      }
      #pragma unroll
      for (int j = 8; j < 16; j += 2) {
        uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 2) | gpu_ubfe_u32(c0, 2 * j, 2);
        uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 2) | gpu_ubfe_u32(c0, 2 * j + 2, 2);
        acc0 = fmaf(s_tbl_f[i0], xp[j], acc0);
        acc1 = fmaf(s_tbl_f[i1], xp[j + 1], acc1);
      }
      #pragma unroll
      for (int j = 16; j < 32; j += 2) {
        uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 2) | gpu_ubfe_u32(c1, 2 * (j - 16), 2);
        uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 2) | gpu_ubfe_u32(c1, 2 * (j - 16) + 2, 2);
        acc0 = fmaf(s_tbl_f[i0], xp[j], acc0);
        acc1 = fmaf(s_tbl_f[i1], xp[j + 1], acc1);
      }
      p0 = np0; c0 = nc0; c1 = nc1;
    }
  } else if (bits == 4) {
    const uint32_t *wp0 = wbase + size_t(cc_start) * (4 * 32);
    uint32_t p0 = wp0[0], c0 = wp0[32], c1 = wp0[64], c2 = wp0[96];
    for (int cc = cc_start; cc < cc_end; ++cc) {
      uint32_t np0 = 0, nc0 = 0, nc1 = 0, nc2 = 0;
      if (cc + 1 < cc_end) {
        const uint32_t *nwp = wbase + size_t(cc + 1) * (4 * 32);
        np0 = nwp[0]; nc0 = nwp[32]; nc1 = nwp[64]; nc2 = nwp[96];
      }
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float *xp = s_x + (cc - cc_start) * 32;
      #pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (gpu_ubfe_u32(hi, 7 - j, 9) << 3) | gpu_ubfe_u32(c0, 3 * j, 3);
        uint32_t i1 = (gpu_ubfe_u32(hi, 6 - j, 9) << 3) | gpu_ubfe_u32(c0, 3 * j + 3, 3);
        acc0 = fmaf(s_tbl_f[i0], xp[j], acc0);
        acc1 = fmaf(s_tbl_f[i1], xp[j + 1], acc1);
      }
      {
        uint32_t i8 = (gpu_ubfe_u32(p0, 23, 9) << 3) | gpu_ubfe_u32(c0, 24, 3);
        uint32_t i9 = (gpu_ubfe_u32(p0, 22, 9) << 3) | gpu_ubfe_u32(c0, 27, 3);
        acc0 = fmaf(s_tbl_f[i8], xp[8], acc0);
        acc1 = fmaf(s_tbl_f[i9], xp[9], acc1);
      }
      #pragma unroll
      for (int k = 0; k < 10; k += 2) {
        int j = 10 + k;
        uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 3) | gpu_ubfe_u32(c1, 3 * k, 3);
        uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 3) | gpu_ubfe_u32(c1, 3 * k + 3, 3);
        acc0 = fmaf(s_tbl_f[i0], xp[j], acc0);
        acc1 = fmaf(s_tbl_f[i1], xp[j + 1], acc1);
      }
      #pragma unroll
      for (int k = 0; k < 10; k += 2) {
        int j = 20 + k;
        uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 3) | gpu_ubfe_u32(c2, 3 * k, 3);
        uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 3) | gpu_ubfe_u32(c2, 3 * k + 3, 3);
        acc0 = fmaf(s_tbl_f[i0], xp[j], acc0);
        acc1 = fmaf(s_tbl_f[i1], xp[j + 1], acc1);
      }
      {
        uint32_t ch30 = (c0 >> 30) | (((c1 >> 30) & 1u) << 2);
        uint32_t ch31 = (c1 >> 31) | ((c2 >> 30) << 1);
        uint32_t i30 = (gpu_ubfe_u32(p0, 1, 9) << 3) | ch30;
        uint32_t i31 = (gpu_ubfe_u32(p0, 0, 9) << 3) | ch31;
        acc0 = fmaf(s_tbl_f[i30], xp[30], acc0);
        acc1 = fmaf(s_tbl_f[i31], xp[31], acc1);
      }
      p0 = np0; c0 = nc0; c1 = nc1; c2 = nc2;
    }
  } else {
    for (int cc = cc_start; cc < cc_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96], c3 = wp[128];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float *xp = s_x + (cc - cc_start) * 32;
      #pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (gpu_ubfe_u32(hi, 7 - j, 9) << 4) | gpu_ubfe_u32(c0, 4 * j, 4);
        uint32_t i1 = (gpu_ubfe_u32(hi, 6 - j, 9) << 4) | gpu_ubfe_u32(c0, 4 * j + 4, 4);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
      #pragma unroll
      for (int k = 0; k < 8; k += 2) {
        int j = 8 + k;
        uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 4) | gpu_ubfe_u32(c1, 4 * k, 4);
        uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 4) | gpu_ubfe_u32(c1, 4 * k + 4, 4);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
      #pragma unroll
      for (int k = 0; k < 8; k += 2) {
        int j = 16 + k;
        uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 4) | gpu_ubfe_u32(c2, 4 * k, 4);
        uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 4) | gpu_ubfe_u32(c2, 4 * k + 4, 4);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
      #pragma unroll
      for (int k = 0; k < 8; k += 2) {
        int j = 24 + k;
        uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 4) | gpu_ubfe_u32(c3, 4 * k, 4);
        uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 4) | gpu_ubfe_u32(c3, 4 * k + 4, 4);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
    }
  }

  float val = (acc0 + acc1) * meta.scale;
  if (part_y != nullptr) {
    part_y[(size_t(sp) * gridDim.y + m_id) * ROWS + row] = val;
  } else {
    out_bf16[size_t(m_id) * ROWS + row] = f32_to_bf16_u16(val);
  }
}

// Decode each packed weight once per tile and reuse it across MT slots.
// Each uint4 loads eight BF16 activations for one slot.
template <int MT>
__device__ __forceinline__ void trellis_dedup_run_tile(
    int bits,
    const uint32_t *__restrict__ wbase,
    uint32_t state,
    const __half *__restrict__ s_tbl,
    const uint16_t *const x_ptrs[MT],
    int cc_start,
    int cc_end,
    float acc[MT])
{
  #pragma unroll
  for (int k = 0; k < MT; ++k) acc[k] = 0.0f;

  // Dual even/odd accumulators match B=1 trellis_moe_gemv_f16lds_kernel bit-for-bit AND break FMA latency chains!
  float acc0[MT], acc1[MT];
  #pragma unroll
  for (int k = 0; k < MT; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

  auto load_seg8 = [&](int cbase, float vx[MT][8]) {
    #pragma unroll
    for (int k = 0; k < MT; ++k) {
      uint4 v8 = *reinterpret_cast<const uint4 *>(x_ptrs[k] + cbase);
      vx[k][0] = __uint_as_float(v8.x << 16);
      vx[k][1] = __uint_as_float(v8.x & 0xFFFF0000u);
      vx[k][2] = __uint_as_float(v8.y << 16);
      vx[k][3] = __uint_as_float(v8.y & 0xFFFF0000u);
      vx[k][4] = __uint_as_float(v8.z << 16);
      vx[k][5] = __uint_as_float(v8.z & 0xFFFF0000u);
      vx[k][6] = __uint_as_float(v8.w << 16);
      vx[k][7] = __uint_as_float(v8.w & 0xFFFF0000u);
    }
  };

  auto fma_pair_f32 = [&](uint32_t i0, uint32_t i1, const float vx[MT][8], int sub_even) {
    const float *s_tbl_f = reinterpret_cast<const float *>(s_tbl);
    float w0 = s_tbl_f[i0];
    float w1 = s_tbl_f[i1];
    #pragma unroll
    for (int k = 0; k < MT; ++k) {
      acc0[k] = fmaf(w0, vx[k][sub_even],     acc0[k]);
      acc1[k] = fmaf(w1, vx[k][sub_even + 1], acc1[k]);
    }
  };
  auto fma_pair_f16 = [&](uint32_t i0, uint32_t i1, const float vx[MT][8], int sub_even) {
    float w0 = __half2float(s_tbl[i0]);
    float w1 = __half2float(s_tbl[i1]);
    #pragma unroll
    for (int k = 0; k < MT; ++k) {
      acc0[k] = fmaf(w0, vx[k][sub_even],     acc0[k]);
      acc1[k] = fmaf(w1, vx[k][sub_even + 1], acc1[k]);
    }
  };

  float vx[MT][8];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
  // Turing expands bfe into a shift and mask. Expose both so the compiler
  // can fold them into the shared table index.
  auto gpu_ubfe_u32 = [](uint32_t word, int pos, int width) {
    return (word >> pos) & ((1u << width) - 1u);
  };
#endif

  if (bits == 2) {
    for (int cc = cc_start; cc < cc_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (2 * 32);
      uint32_t p0 = wp[0], p1 = wp[32];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      int cbase = cc * 32;
      load_seg8(cbase, vx);
      #pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (gpu_ubfe_u32(hi, 7 - j, 9) << 1) | gpu_ubfe_u32(p1, 31 - j, 1);
        uint32_t i1 = (gpu_ubfe_u32(hi, 6 - j, 9) << 1) | gpu_ubfe_u32(p1, 30 - j, 1);
        fma_pair_f32(i0, i1, vx, j);
      }
      #pragma unroll
      for (int seg = 1; seg < 4; ++seg) {
        load_seg8(cbase + seg * 8, vx);
        #pragma unroll
        for (int s = 0; s < 8; s += 2) {
          int j = seg * 8 + s;
          uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 1) | gpu_ubfe_u32(p1, 31 - j, 1);
          uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 1) | gpu_ubfe_u32(p1, 30 - j, 1);
          fma_pair_f32(i0, i1, vx, s);
        }
      }
    }
  } else if (bits == 3) {
    for (int cc = cc_start; cc < cc_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      int cbase = cc * 32;
      load_seg8(cbase, vx);
      #pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (gpu_ubfe_u32(hi, 7 - j, 9) << 2) | gpu_ubfe_u32(c0, 2 * j, 2);
        uint32_t i1 = (gpu_ubfe_u32(hi, 6 - j, 9) << 2) | gpu_ubfe_u32(c0, 2 * j + 2, 2);
        fma_pair_f32(i0, i1, vx, j);
      }
      load_seg8(cbase + 8, vx);
      #pragma unroll
      for (int s = 0; s < 8; s += 2) {
        int j = 8 + s;
        uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 2) | gpu_ubfe_u32(c0, 2 * j, 2);
        uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 2) | gpu_ubfe_u32(c0, 2 * j + 2, 2);
        fma_pair_f32(i0, i1, vx, s);
      }
      load_seg8(cbase + 16, vx);
      #pragma unroll
      for (int s = 0; s < 8; s += 2) {
        int j = 16 + s;
        uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 2) | gpu_ubfe_u32(c1, 2 * s, 2);
        uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 2) | gpu_ubfe_u32(c1, 2 * s + 2, 2);
        fma_pair_f32(i0, i1, vx, s);
      }
      load_seg8(cbase + 24, vx);
      #pragma unroll
      for (int s = 0; s < 8; s += 2) {
        int j = 24 + s;
        uint32_t i0 = (gpu_ubfe_u32(p0, 31 - j, 9) << 2) | gpu_ubfe_u32(c1, 2 * (8 + s), 2);
        uint32_t i1 = (gpu_ubfe_u32(p0, 30 - j, 9) << 2) | gpu_ubfe_u32(c1, 2 * (8 + s) + 2, 2);
        fma_pair_f32(i0, i1, vx, s);
      }
    }
  } else if (bits == 4) {
    for (int cc = cc_start; cc < cc_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (4 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      int cbase = cc * 32;
      // seg 0: 0..7
      load_seg8(cbase, vx);
      #pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (gpu_ubfe_u32(hi, 7 - j, 9) << 3) | gpu_ubfe_u32(c0, 3 * j, 3);
        uint32_t i1 = (gpu_ubfe_u32(hi, 6 - j, 9) << 3) | gpu_ubfe_u32(c0, 3 * j + 3, 3);
        fma_pair_f32(i0, i1, vx, j);
      }
      // seg 1: 8..15
      load_seg8(cbase + 8, vx);
      fma_pair_f32(
          (gpu_ubfe_u32(p0, 23, 9) << 3) | gpu_ubfe_u32(c0, 24, 3),
          (gpu_ubfe_u32(p0, 22, 9) << 3) | gpu_ubfe_u32(c0, 27, 3),
          vx, 0);
      #pragma unroll
      for (int k = 0; k < 6; k += 2) {
        uint32_t i0 = (gpu_ubfe_u32(p0, 21 - k, 9) << 3) | gpu_ubfe_u32(c1, 3 * k, 3);
        uint32_t i1 = (gpu_ubfe_u32(p0, 20 - k, 9) << 3) | gpu_ubfe_u32(c1, 3 * k + 3, 3);
        fma_pair_f32(i0, i1, vx, 2 + k);
      }
      // seg 2: 16..23
      load_seg8(cbase + 16, vx);
      #pragma unroll
      for (int k = 6; k < 10; k += 2) {
        uint32_t i0 = (gpu_ubfe_u32(p0, 21 - k, 9) << 3) | gpu_ubfe_u32(c1, 3 * k, 3);
        uint32_t i1 = (gpu_ubfe_u32(p0, 20 - k, 9) << 3) | gpu_ubfe_u32(c1, 3 * k + 3, 3);
        fma_pair_f32(i0, i1, vx, k - 6);
      }
      #pragma unroll
      for (int k = 0; k < 4; k += 2) {
        uint32_t i0 = (gpu_ubfe_u32(p0, 11 - k, 9) << 3) | gpu_ubfe_u32(c2, 3 * k, 3);
        uint32_t i1 = (gpu_ubfe_u32(p0, 10 - k, 9) << 3) | gpu_ubfe_u32(c2, 3 * k + 3, 3);
        fma_pair_f32(i0, i1, vx, 4 + k);
      }
      // seg 3: 24..31
      load_seg8(cbase + 24, vx);
      #pragma unroll
      for (int k = 4; k < 10; k += 2) {
        uint32_t i0 = (gpu_ubfe_u32(p0, 11 - k, 9) << 3) | gpu_ubfe_u32(c2, 3 * k, 3);
        uint32_t i1 = (gpu_ubfe_u32(p0, 10 - k, 9) << 3) | gpu_ubfe_u32(c2, 3 * k + 3, 3);
        fma_pair_f32(i0, i1, vx, k - 4);
      }
      uint32_t ch30 = (c0 >> 30) | (((c1 >> 30) & 1u) << 2);
      uint32_t ch31 = (c1 >> 31) | ((c2 >> 30) << 1);
      fma_pair_f32(
          (gpu_ubfe_u32(p0, 1, 9) << 3) | ch30,
          (gpu_ubfe_u32(p0, 0, 9) << 3) | ch31,
          vx, 6);
    }
  } else {
    for (int cc = cc_start; cc < cc_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96], c3 = wp[128];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      int cbase = cc * 32;
      load_seg8(cbase, vx);
      #pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (gpu_ubfe_u32(hi, 7 - j, 9) << 4) | gpu_ubfe_u32(c0, 4 * j, 4);
        uint32_t i1 = (gpu_ubfe_u32(hi, 6 - j, 9) << 4) | gpu_ubfe_u32(c0, 4 * j + 4, 4);
        fma_pair_f16(i0, i1, vx, j);
      }
      load_seg8(cbase + 8, vx);
      #pragma unroll
      for (int k = 0; k < 8; k += 2) {
        uint32_t i0 = (gpu_ubfe_u32(p0, 23 - k, 9) << 4) | gpu_ubfe_u32(c1, 4 * k, 4);
        uint32_t i1 = (gpu_ubfe_u32(p0, 22 - k, 9) << 4) | gpu_ubfe_u32(c1, 4 * k + 4, 4);
        fma_pair_f16(i0, i1, vx, k);
      }
      load_seg8(cbase + 16, vx);
      #pragma unroll
      for (int k = 0; k < 8; k += 2) {
        uint32_t i0 = (gpu_ubfe_u32(p0, 15 - k, 9) << 4) | gpu_ubfe_u32(c2, 4 * k, 4);
        uint32_t i1 = (gpu_ubfe_u32(p0, 14 - k, 9) << 4) | gpu_ubfe_u32(c2, 4 * k + 4, 4);
        fma_pair_f16(i0, i1, vx, k);
      }
      load_seg8(cbase + 24, vx);
      #pragma unroll
      for (int k = 0; k < 8; k += 2) {
        uint32_t i0 = (gpu_ubfe_u32(p0, 7 - k, 9) << 4) | gpu_ubfe_u32(c3, 4 * k, 4);
        uint32_t i1 = (gpu_ubfe_u32(p0, 6 - k, 9) << 4) | gpu_ubfe_u32(c3, 4 * k + 4, 4);
        fma_pair_f16(i0, i1, vx, k);
      }
    }
  }
  #pragma unroll
  for (int k = 0; k < MT; ++k) acc[k] = acc0[k] + acc1[k];
}

// Deduplicated Split-K batched Trellis MoE kernel (B >= 2): ONLY s_tbl in LDS (<= 16 KB!),
// vectorized uint4 L1 loads for x, Split-K across blockIdx.z for 188-SM sm_120 utilization!
template <int COLS, bool DOWN, int SK>
__global__ __launch_bounds__(128) void trellis_moe_dedup_batch_kernel(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x_bf16, // DOWN ? [M, 1152] : [B, 2304]
    const __half *__restrict__ tbl2,
    const __half *__restrict__ tbl3,
    const __half *__restrict__ tbl4,
    const __half *__restrict__ tbl5,
    float *__restrict__ out_f32,         // [SK, M, ROWS=2304]
    int M,
    int ROWS)
{
  const int u = blockIdx.y;
  if (u >= plan->unique_count) return;

  constexpr int COL_CHUNKS = COLS / 32;
  constexpr int CHUNKS_PER_SP = COL_CHUNKS / SK;
  constexpr int WAVES = 4;

  const int sp = blockIdx.z;
  const int cc_start = sp * CHUNKS_PER_SP;
  const int cc_end = cc_start + CHUNKS_PER_SP;

  const int e = plan->unique_expert[u];
  const int m_u = plan->count[u];
  const int off_u = plan->offset[u];
  const TrellisExpertMeta meta = metas[e];
  const int bits = meta.bits;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * WAVES + wave;
  const int row = rg * 32 + lane;

  extern __shared__ __align__(16) __half s_tbl[]; // <= 16384 B ONLY!

  const __half *g_tbl = (bits == 2) ? tbl2 : (bits == 3) ? tbl3 : (bits == 4) ? tbl4 : tbl5;
  if (bits <= 4) {
    const int tbl_pairs = (512 << (bits - 1)) >> 1;
    const __half2 *g_tbl2 = reinterpret_cast<const __half2 *>(g_tbl);
    float2 *s_tbl2 = reinterpret_cast<float2 *>(s_tbl);
    for (int i = tid; i < tbl_pairs; i += 128)
      s_tbl2[i] = __half22float2(g_tbl2[i]);
  } else {
    const int tbl_u4 = (512 << (bits - 1)) >> 3;
    const uint4 *g_tbl4 = reinterpret_cast<const uint4 *>(g_tbl);
    uint4 *s_tbl4 = reinterpret_cast<uint4 *>(s_tbl);
    for (int i = tid; i < tbl_u4; i += 128)
      s_tbl4[i] = g_tbl4[i];
  }
  __syncthreads();

  if (row >= ROWS) return;

  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * bits * 32 + lane;
  const uint32_t init_state = (sp == 0)
      ? uint32_t(meta.starts[row])
      : wbase[size_t(cc_start - 1) * (bits * 32)];
  float *out_sp = out_f32 + size_t(sp) * M * ROWS;
  auto store_slot = [&](int slot, float raw_acc) {
    out_sp[size_t(slot) * ROWS + row] = raw_acc * meta.scale;
  };

  // DSpark K=4: when all five tokens route to this expert, a 4+1 split
  // streams the same packed weights twice, possibly over PCIe.
  constexpr int VERIFY_MT = 5;
  if (m_u == VERIFY_MT) {
    const uint16_t *x_ptrs[VERIFY_MT];
    #pragma unroll
    for (int k = 0; k < VERIFY_MT; ++k) {
      int pos = off_u + k;
      int x_row = DOWN ? plan->slot_idx[pos] : plan->tok_idx[pos];
      x_ptrs[k] = x_bf16 + size_t(x_row) * COLS;
    }
    float acc[VERIFY_MT];
    trellis_dedup_run_tile<VERIFY_MT>(bits, wbase, init_state, s_tbl, x_ptrs, cc_start, cc_end, acc);
    #pragma unroll
    for (int k = 0; k < VERIFY_MT; ++k) store_slot(plan->slot_idx[off_u + k], acc[k]);
    return;
  }

#if defined(BOX12_TURING_BATCH)
  const int end = off_u + m_u;
  for (int first = off_u; first < end; first += 4) {
    const int m_tile = end - first;
    // The last tile can have one route even when this expert has several.
    // The planner numbers eight slots per token, so one load gives both rows.
    if (m_tile == 1) {
      const int slot = plan->slot_idx[first];
      const int x_row = DOWN ? slot : (slot >> 3);
      const uint16_t *x_ptrs[1] = {x_bf16 + size_t(x_row) * COLS};
      float acc[1];
      trellis_dedup_run_tile<1>(bits, wbase, init_state, s_tbl, x_ptrs, cc_start, cc_end, acc);
      store_slot(slot, acc[0]);
      return;
    }

#else
  for (int t0 = 0; t0 < m_u; t0 += 4) {
    int m_tile = (m_u - t0 < 4) ? (m_u - t0) : 4;
#endif
    int out_slots[4];
    const uint16_t *x_ptrs[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
#if defined(BOX12_TURING_BATCH)
      int pos = first + (k < m_tile ? k : 0);
#else
      int pos = off_u + t0 + (k < m_tile ? k : 0);
#endif
      int slot = plan->slot_idx[pos];
      out_slots[k] = slot;
      int x_row = DOWN ? slot : plan->tok_idx[pos];
      x_ptrs[k] = x_bf16 + size_t(x_row) * COLS;
    }

#if defined(BOX12_TURING_BATCH)
    if (m_tile == 2) {
#else
    if (m_tile == 1) {
      float acc[1];
      trellis_dedup_run_tile<1>(bits, wbase, init_state, s_tbl, x_ptrs, cc_start, cc_end, acc);
      store_slot(out_slots[0], acc[0]);
    } else if (m_tile == 2) {
#endif
      float acc[2];
      trellis_dedup_run_tile<2>(bits, wbase, init_state, s_tbl, x_ptrs, cc_start, cc_end, acc);
      store_slot(out_slots[0], acc[0]);
      store_slot(out_slots[1], acc[1]);
    } else if (m_tile == 3) {
      float acc[3];
      trellis_dedup_run_tile<3>(bits, wbase, init_state, s_tbl, x_ptrs, cc_start, cc_end, acc);
      store_slot(out_slots[0], acc[0]);
      store_slot(out_slots[1], acc[1]);
      store_slot(out_slots[2], acc[2]);
    } else {
      float acc[4];
      trellis_dedup_run_tile<4>(bits, wbase, init_state, s_tbl, x_ptrs, cc_start, cc_end, acc);
      store_slot(out_slots[0], acc[0]);
      store_slot(out_slots[1], acc[1]);
      store_slot(out_slots[2], acc[2]);
      store_slot(out_slots[3], acc[3]);
    }
  }
}

template <int SK>
__global__ void reduce_trellis_swiglu_kernel(
    const float *__restrict__ part_gu, // [SK, M, 2*INTER]
    uint16_t *__restrict__ act_bf16,   // [M, INTER]
    int M, int INTER)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = M * INTER;
  if (idx >= tot) return;
  int m = idx / INTER;
  int c = idx - m * INTER;
  int rows = INTER * 2;
  float g = 0.0f, u = 0.0f;
  #pragma unroll
  for (int sp = 0; sp < SK; ++sp) {
    size_t base = (size_t(sp) * M + m) * rows + 2 * c;
    g += part_gu[base];
    u += part_gu[base + 1];
  }
  float g_act = (4.0f * tanhf(g * 0.25f)) / (1.0f + expf(-g));
  float u_act = 25.0f * tanhf(u * 0.04f);
  act_bf16[idx] = f32_to_bf16_u16(g_act * u_act);
}

template <int SK>
__global__ void reduce_trellis_down_combine_kernel(
    const float *__restrict__ part_dn, // [SK, B*8, H]
    const float *__restrict__ rw,      // [B, 8]
    uint16_t *__restrict__ out_bf16,   // [B, H]
    int B, int H)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = B * H;
  if (idx >= tot) return;
  int b = idx / H;
  int h = idx - b * H;
  int M = B * 8;
  float total = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float w = rw[b * 8 + k];
    float yk = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < SK; ++sp)
      yk += part_dn[(size_t(sp) * M + (b * 8 + k)) * H + h];
    total = fmaf(yk, w, total);
  }
  out_bf16[idx] = f32_to_bf16_u16(total);
}

// SPDX-License-Identifier: FSL-1.1-ALv2
// Native ROCm HIP (gfx1200 / RDNA4 Wave32) tightly bit-packed block5 (g=32/64) and block6 (g=32)
// dense GEMV kernels — exact match to `cut/fit_dense.py:load_fitted()` with ZERO wasted padding bits!
//
// Memory layout (100% Wave32 coalesced 128-byte aligned cachelines):
//   - Rows padded to multiple of 32 (`rows_pad = (rows + 31) & ~31`).
//   - Every 32 columns pack tightly into `bits` uint32_t words (`bits=5 -> 160 bits = 5.00 bpw`,
//     `bits=6 -> 192 bits = 6.00 bpw`), stored as `[rows_pad/32, cols/32, bits, 32]`.
//   - Scales stored coalesced as `[rows_pad/32, cols/group, 32]` in FP16 (`__half`).
//   - Total effective bpw:
//       block5 g=64 -> 5.25 bpw  (saves ~34% VRAM & DRAM BW vs unpacked I8!)
//       block5 g=32 -> 5.50 bpw
//       block6 g=32 -> 6.50 bpw
//   - Inner loop accumulates `g_acc += float(q) * s_x[k]` and applies `scale` ONCE per group!
#pragma once

#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <vector>

struct PackedDenseMatrix {
  uint32_t *words = nullptr;  // [rows_pad/32, cols/32, bits, 32]
  __half *scales = nullptr;   // [rows_pad/32, cols/group, 32]
  int rows = 0;
  int rows_pad = 0;
  int cols = 0;
  int bits = 0;               // 5 or 6
  int group = 0;              // 32 or 64
  size_t vram_bytes = 0;
};

// Host-side tight bit-packer from safetensors `numbers` (I8 [rows, cols]) + `scales` (F16 [rows, cols/group]).
// Shifts signed codes by `bias = 1 << (bits - 1)` (16 for 5-bit, 32 for 6-bit) so each value fits in
// `[0, (1<<bits)-1]` and packs 32 consecutive columns tightly into `bits` uint32_t words (LSB-first).
inline void pack_dense_block_host(
    const int8_t *numbers,
    const uint16_t *scales_f16,
    int rows,
    int cols,
    int bits,
    int group,
    std::vector<uint32_t> &out_words,
    std::vector<uint16_t> &out_scales)
{
  if ((bits != 5 && bits != 6) || (group != 32 && group != 64) || (cols % group != 0))
    throw std::runtime_error("pack_dense_block_host: unsupported bits/group/cols");
  const int rows_pad = (rows + 31) & ~31;
  const int rg_count = rows_pad / 32;
  const int col_chunks = cols / 32;
  const int n_groups = cols / group;
  const int bias = 1 << (bits - 1);
  const uint32_t mask = (1u << bits) - 1u;

  out_words.assign(size_t(rg_count) * col_chunks * bits * 32, 0u);
  out_scales.assign(size_t(rg_count) * n_groups * 32, 0u);

  for (int rg = 0; rg < rg_count; ++rg) {
    for (int lane = 0; lane < 32; ++lane) {
      int r = rg * 32 + lane;
      if (r >= rows)
        continue;
      const int8_t *nrow = numbers + size_t(r) * cols;
      const uint16_t *srow = scales_f16 + size_t(r) * n_groups;
      for (int g = 0; g < n_groups; ++g)
        out_scales[(size_t(rg) * n_groups + g) * 32 + lane] = srow[g];

      for (int cc = 0; cc < col_chunks; ++cc) {
        uint32_t w[6] = {0, 0, 0, 0, 0, 0};
        int bitpos = 0;
        for (int j = 0; j < 32; ++j) {
          int q = int(nrow[cc * 32 + j]) + bias;
          uint32_t u = static_cast<uint32_t>(q) & mask;
          int wi = bitpos >> 5;
          int bo = bitpos & 31;
          w[wi] |= (u << bo);
          if (bo + bits > 32)
            w[wi + 1] |= (u >> (32 - bo));
          bitpos += bits;
        }
        uint32_t *dst = out_words.data() + (size_t(rg) * col_chunks + cc) * bits * 32 + lane;
        for (int p = 0; p < bits; ++p)
          dst[p * 32] = w[p];
      }
    }
  }
}

// Fast 32-bit-only, ZERO-subtraction, 4-accumulator unpack+dot for 32 weights in 5-bit tight packing.
// Identity: sum_j (u_j - 16) * x_j = sum_j u_j * x_j - 16 * sum_j x_j.
// Reads uniform x via float4 directly from RDNA4's 16 KB scalar K$ cache (ZERO LDS, ZERO __syncthreads!).
__device__ __forceinline__ float dot32_b5_kcache(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    const float4 *__restrict__ xp4)
{
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float sx = 0.0f;
  {
    float4 x = xp4[0]; sx += (x.x + x.y) + (x.z + x.w);
    a0 = fmaf(float((w0 >>  0) & 31u), x.x, a0);
    a1 = fmaf(float((w0 >>  5) & 31u), x.y, a1);
    a2 = fmaf(float((w0 >> 10) & 31u), x.z, a2);
    a3 = fmaf(float((w0 >> 15) & 31u), x.w, a3);
  }
  {
    float4 x = xp4[1]; sx += (x.x + x.y) + (x.z + x.w);
    uint32_t u6 = (w0 >> 30) | ((w1 & 7u) << 2);
    a0 = fmaf(float((w0 >> 20) & 31u), x.x, a0);
    a1 = fmaf(float((w0 >> 25) & 31u), x.y, a1);
    a2 = fmaf(float(u6),               x.z, a2);
    a3 = fmaf(float((w1 >>  3) & 31u), x.w, a3);
  }
  {
    float4 x = xp4[2]; sx += (x.x + x.y) + (x.z + x.w);
    a0 = fmaf(float((w1 >>  8) & 31u), x.x, a0);
    a1 = fmaf(float((w1 >> 13) & 31u), x.y, a1);
    a2 = fmaf(float((w1 >> 18) & 31u), x.z, a2);
    a3 = fmaf(float((w1 >> 23) & 31u), x.w, a3);
  }
  {
    float4 x = xp4[3]; sx += (x.x + x.y) + (x.z + x.w);
    uint32_t u12 = (w1 >> 28) | ((w2 & 1u) << 4);
    a0 = fmaf(float(u12),              x.x, a0);
    a1 = fmaf(float((w2 >>  1) & 31u), x.y, a1);
    a2 = fmaf(float((w2 >>  6) & 31u), x.z, a2);
    a3 = fmaf(float((w2 >> 11) & 31u), x.w, a3);
  }
  {
    float4 x = xp4[4]; sx += (x.x + x.y) + (x.z + x.w);
    uint32_t u19 = (w2 >> 31) | ((w3 & 15u) << 1);
    a0 = fmaf(float((w2 >> 16) & 31u), x.x, a0);
    a1 = fmaf(float((w2 >> 21) & 31u), x.y, a1);
    a2 = fmaf(float((w2 >> 26) & 31u), x.z, a2);
    a3 = fmaf(float(u19),              x.w, a3);
  }
  {
    float4 x = xp4[5]; sx += (x.x + x.y) + (x.z + x.w);
    a0 = fmaf(float((w3 >>  4) & 31u), x.x, a0);
    a1 = fmaf(float((w3 >>  9) & 31u), x.y, a1);
    a2 = fmaf(float((w3 >> 14) & 31u), x.z, a2);
    a3 = fmaf(float((w3 >> 19) & 31u), x.w, a3);
  }
  {
    float4 x = xp4[6]; sx += (x.x + x.y) + (x.z + x.w);
    uint32_t u25 = (w3 >> 29) | ((w4 & 3u) << 3);
    a0 = fmaf(float((w3 >> 24) & 31u), x.x, a0);
    a1 = fmaf(float(u25),              x.y, a1);
    a2 = fmaf(float((w4 >>  2) & 31u), x.z, a2);
    a3 = fmaf(float((w4 >>  7) & 31u), x.w, a3);
  }
  {
    float4 x = xp4[7]; sx += (x.x + x.y) + (x.z + x.w);
    a0 = fmaf(float((w4 >> 12) & 31u), x.x, a0);
    a1 = fmaf(float((w4 >> 17) & 31u), x.y, a1);
    a2 = fmaf(float((w4 >> 22) & 31u), x.z, a2);
    a3 = fmaf(float((w4 >> 27) & 31u), x.w, a3);
  }
  return ((a0 + a1) + (a2 + a3)) - 16.0f * sx;
}

// Fast 32-bit-only, ZERO-subtraction, 4-accumulator unpack+dot for 32 weights in 6-bit tight packing.
__device__ __forceinline__ float dot32_b6_kcache(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
    const float4 *__restrict__ xp4)
{
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float sx = 0.0f;
  {
    float4 x = xp4[0]; sx += (x.x + x.y) + (x.z + x.w);
    a0 = fmaf(float((w0 >>  0) & 63u), x.x, a0);
    a1 = fmaf(float((w0 >>  6) & 63u), x.y, a1);
    a2 = fmaf(float((w0 >> 12) & 63u), x.z, a2);
    a3 = fmaf(float((w0 >> 18) & 63u), x.w, a3);
  }
  {
    float4 x = xp4[1]; sx += (x.x + x.y) + (x.z + x.w);
    uint32_t u5 = (w0 >> 30) | ((w1 & 15u) << 2);
    a0 = fmaf(float((w0 >> 24) & 63u), x.x, a0);
    a1 = fmaf(float(u5),               x.y, a1);
    a2 = fmaf(float((w1 >>  4) & 63u), x.z, a2);
    a3 = fmaf(float((w1 >> 10) & 63u), x.w, a3);
  }
  {
    float4 x = xp4[2]; sx += (x.x + x.y) + (x.z + x.w);
    uint32_t u10 = (w1 >> 28) | ((w2 & 3u) << 4);
    a0 = fmaf(float((w1 >> 16) & 63u), x.x, a0);
    a1 = fmaf(float((w1 >> 22) & 63u), x.y, a1);
    a2 = fmaf(float(u10),              x.z, a2);
    a3 = fmaf(float((w2 >>  2) & 63u), x.w, a3);
  }
  {
    float4 x = xp4[3]; sx += (x.x + x.y) + (x.z + x.w);
    a0 = fmaf(float((w2 >>  8) & 63u), x.x, a0);
    a1 = fmaf(float((w2 >> 14) & 63u), x.y, a1);
    a2 = fmaf(float((w2 >> 20) & 63u), x.z, a2);
    a3 = fmaf(float((w2 >> 26) & 63u), x.w, a3);
  }
  {
    float4 x = xp4[4]; sx += (x.x + x.y) + (x.z + x.w);
    a0 = fmaf(float((w3 >>  0) & 63u), x.x, a0);
    a1 = fmaf(float((w3 >>  6) & 63u), x.y, a1);
    a2 = fmaf(float((w3 >> 12) & 63u), x.z, a2);
    a3 = fmaf(float((w3 >> 18) & 63u), x.w, a3);
  }
  {
    float4 x = xp4[5]; sx += (x.x + x.y) + (x.z + x.w);
    uint32_t u21 = (w3 >> 30) | ((w4 & 15u) << 2);
    a0 = fmaf(float((w3 >> 24) & 63u), x.x, a0);
    a1 = fmaf(float(u21),              x.y, a1);
    a2 = fmaf(float((w4 >>  4) & 63u), x.z, a2);
    a3 = fmaf(float((w4 >> 10) & 63u), x.w, a3);
  }
  {
    float4 x = xp4[6]; sx += (x.x + x.y) + (x.z + x.w);
    uint32_t u26 = (w4 >> 28) | ((w5 & 3u) << 4);
    a0 = fmaf(float((w4 >> 16) & 63u), x.x, a0);
    a1 = fmaf(float((w4 >> 22) & 63u), x.y, a1);
    a2 = fmaf(float(u26),              x.z, a2);
    a3 = fmaf(float((w5 >>  2) & 63u), x.w, a3);
  }
  {
    float4 x = xp4[7]; sx += (x.x + x.y) + (x.z + x.w);
    a0 = fmaf(float((w5 >>  8) & 63u), x.x, a0);
    a1 = fmaf(float((w5 >> 14) & 63u), x.y, a1);
    a2 = fmaf(float((w5 >> 20) & 63u), x.z, a2);
    a3 = fmaf(float((w5 >> 26) & 63u), x.w, a3);
  }
  return ((a0 + a1) + (a2 + a3)) - 32.0f * sx;
}

// Coalesced Wave32 dense GEMV: ZERO LDS (`x` served straight from RDNA4's 16 KB scalar K$ cache!).
template <int BITS, int GROUP>
__global__ __launch_bounds__(64) void dense_packed_gemv(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const float *__restrict__ x,
    float *__restrict__ y,
    int rows,
    int cols)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * 2 + wave;
  const int row = rg * 32 + lane;
  if (row >= rows)
    return;

  const int col_chunks = cols / 32;
  const int n_groups = cols / GROUP;
  const uint32_t *wbase = words + size_t(rg) * col_chunks * BITS * 32 + lane;
  const __half *sbase = scales + size_t(rg) * n_groups * 32 + lane;
  const float4 *x4 = reinterpret_cast<const float4 *>(x);
  float acc = 0.0f;

  if constexpr (GROUP == 32) {
    for (int cc = 0; cc < col_chunks; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float sc = __half2float(sbase[size_t(cc) * 32]);
      float d = (BITS == 5)
          ? dot32_b5_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], x4 + cc * 8)
          : dot32_b6_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x4 + cc * 8);
      acc = fmaf(d, sc, acc);
    }
  } else {
    float d_even = 0.0f;
#pragma unroll 1
    for (int cc = 0; cc < col_chunks; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float d = (BITS == 5)
          ? dot32_b5_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], x4 + cc * 8)
          : dot32_b6_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x4 + cc * 8);
      if (cc & 1) {
        float sc = __half2float(sbase[size_t(cc >> 1) * 32]);
        acc = fmaf(d_even + d, sc, acc);
      } else {
        d_even = d;
      }
    }
  }
  y[row] = acc;
}

// Fused 5-matrix attention projection [wq_du(3072), gate_attn(3072), wr_du(384), wk_dv(1024), wv_dv(1024)]
// + optional 24-row BF16 attn_sink_proj in ONE SINGLE LAUNCH on ALL 24 layers (local & global, pass 0/1/2)!
// Blocks 0..133: 268 Wave32s for QKVGR (`rg < 204 ? qi : (rg < 236 ? ki : vi)` is wave-uniform -> scalar K$!)
// Blocks 134..157 (when sink_w != nullptr): 24 blocks x 64t for attn_sink_proj[0..23] -> -48 launches/tok!
template <int BITS, int GROUP>
__global__ __launch_bounds__(64) void dense_packed_gemv_qkvgr(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const float *__restrict__ qi,
    const float *__restrict__ ki,
    const float *__restrict__ vi,
    float *__restrict__ y,
    int rows,
    int cols,
    const uint16_t *__restrict__ sink_w = nullptr,
    float *__restrict__ sinks_out = nullptr)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int qkv_blocks = (rows + 63) / 64;
  if (blockIdx.x >= qkv_blocks) {
    int sr = blockIdx.x - qkv_blocks;
    if (!sink_w || sr >= 24) return;
    const uint16_t *row = sink_w + size_t(sr) * cols;
    float acc = 0.0f;
    for (int i = tid * 8; i < cols; i += 512) {
      uint4 w8 = *reinterpret_cast<const uint4 *>(row + i);
      float4 x0 = *reinterpret_cast<const float4 *>(qi + i);
      float4 x1 = *reinterpret_cast<const float4 *>(qi + i + 4);
      acc = fmaf(__uint_as_float(w8.x << 16),         x0.x, acc);
      acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), x0.y, acc);
      acc = fmaf(__uint_as_float(w8.y << 16),         x0.z, acc);
      acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), x0.w, acc);
      acc = fmaf(__uint_as_float(w8.z << 16),         x1.x, acc);
      acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), x1.y, acc);
      acc = fmaf(__uint_as_float(w8.w << 16),         x1.z, acc);
      acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), x1.w, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off);
    __shared__ float sm[2];
    if (lane == 0) sm[wave] = acc;
    __syncthreads();
    if (tid == 0) sinks_out[sr] = sm[0] + sm[1];
    return;
  }

  const int rg = blockIdx.x * 2 + wave;
  const int row = rg * 32 + lane;
  if (row >= rows)
    return;

  const float *x = (rg < 204) ? qi : ((rg < 236) ? ki : vi);
  const int col_chunks = cols / 32;
  const int n_groups = cols / GROUP;
  const uint32_t *wbase = words + size_t(rg) * col_chunks * BITS * 32 + lane;
  const __half *sbase = scales + size_t(rg) * n_groups * 32 + lane;
  const float4 *x4 = reinterpret_cast<const float4 *>(x);
  float acc = 0.0f;

  if constexpr (GROUP == 32) {
    for (int cc = 0; cc < col_chunks; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float sc = __half2float(sbase[size_t(cc) * 32]);
      float d = (BITS == 5)
          ? dot32_b5_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], x4 + cc * 8)
          : dot32_b6_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x4 + cc * 8);
      acc = fmaf(d, sc, acc);
    }
  } else {
    float d_even = 0.0f;
#pragma unroll 1
    for (int cc = 0; cc < col_chunks; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float d = (BITS == 5)
          ? dot32_b5_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], x4 + cc * 8)
          : dot32_b6_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x4 + cc * 8);
      if (cc & 1) {
        float sc = __half2float(sbase[size_t(cc >> 1) * 32]);
        acc = fmaf(d_even + d, sc, acc);
      } else {
        d_even = d;
      }
    }
  }
  y[row] = acc;
}

inline void launch_dense_packed_qkvgr(
    const PackedDenseMatrix &m,
    const float *qi,
    const float *ki,
    const float *vi,
    float *y,
    hipStream_t stream,
    const uint16_t *sink_w = nullptr,
    float *sinks_out = nullptr)
{
  int blocks = (m.rows + 63) / 64 + (sink_w ? 24 : 0);
  if (m.bits == 5 && m.group == 64)
    dense_packed_gemv_qkvgr<5, 64><<<blocks, 64, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out);
  else if (m.bits == 5 && m.group == 32)
    dense_packed_gemv_qkvgr<5, 32><<<blocks, 64, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out);
  else if (m.bits == 6 && m.group == 32)
    dense_packed_gemv_qkvgr<6, 32><<<blocks, 64, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out);
  else
    dense_packed_gemv_qkvgr<6, 64><<<blocks, 64, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out);
}

// Fused unembed + block-level greedy argmax (ZERO s_x LDS — K$-direct!).
template <int BITS, int GROUP>
__global__ __launch_bounds__(128) void dense_unembed_argmax(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const float *__restrict__ x,
    float *__restrict__ block_vals,
    int *__restrict__ block_ids,
    int vocab,
    int cols)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * 4 + wave;
  const int row = rg * 32 + lane;
  const int col_chunks = cols / 32;
  const int n_groups = cols / GROUP;

  float val = -3.402823466e+38f;
  int idx = vocab;
  if (row < vocab) {
    const uint32_t *wbase = words + size_t(rg) * col_chunks * BITS * 32 + lane;
    const __half *sbase = scales + size_t(rg) * n_groups * 32 + lane;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;
    if constexpr (GROUP == 32) {
      for (int cc = 0; cc < col_chunks; ++cc) {
        const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
        float sc = __half2float(sbase[size_t(cc) * 32]);
        float d = (BITS == 5)
            ? dot32_b5_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], x4 + cc * 8)
            : dot32_b6_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x4 + cc * 8);
        acc = fmaf(d, sc, acc);
      }
    } else {
      float d_even = 0.0f;
#pragma unroll 1
      for (int cc = 0; cc < col_chunks; ++cc) {
        const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
        float d = (BITS == 5)
            ? dot32_b5_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], x4 + cc * 8)
            : dot32_b6_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x4 + cc * 8);
        if (cc & 1) {
          float sc = __half2float(sbase[size_t(cc >> 1) * 32]);
          acc = fmaf(d_even + d, sc, acc);
        } else {
          d_even = d;
        }
      }
    }
    val = acc;
    idx = row;
  }

  // Wave32 reduction then 4-wave block reduction
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_down(val, off);
    int oi = __shfl_down(idx, off);
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
  __shared__ float wv[4];
  __shared__ int wi[4];
  if (lane == 0) {
    wv[wave] = val;
    wi[wave] = idx;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = wv[0];
    int bi = wi[0];
    for (int k = 1; k < 4; ++k) {
      if (wv[k] > bv || (wv[k] == bv && wi[k] < bi)) {
        bv = wv[k];
        bi = wi[k];
      }
    }
    block_vals[blockIdx.x] = bv;
    block_ids[blockIdx.x] = bi;
  }
}

// Host-side stacker: concatenates multiple packed dense matrices sharing (bits, group, cols)
// along the row dimension (all rows MUST be multiples of 32 — true for wq_du=3072, wk_dv=1024,
// wv_dv=1024, gate_attn=3072, wr_du=384!). Zero extra VRAM vs storing them separately, while
// turning 5 under-utilized launches (3..24 blocks) into 1 saturated 134-block Wave32 launch!
struct StackedDenseView {
  PackedDenseMatrix mat;
  std::vector<int> row_offsets;
};

inline PackedDenseMatrix stack_packed_dense_dev(
    const std::vector<PackedDenseMatrix> &parts,
    std::vector<void *> &owned_allocs)
{
  PackedDenseMatrix out{};
  out.cols = parts[0].cols;
  out.bits = parts[0].bits;
  out.group = parts[0].group;
  size_t tot_w_bytes = 0, tot_s_bytes = 0;
  for (const auto &p : parts) {
    if (p.rows % 32 != 0 || p.cols != out.cols || p.bits != out.bits || p.group != out.group)
      throw std::runtime_error("stack_packed_dense_dev: incompatible part geometry");
    out.rows += p.rows;
    size_t rg = size_t(p.rows / 32);
    tot_w_bytes += rg * (p.cols / 32) * p.bits * 32 * sizeof(uint32_t);
    tot_s_bytes += rg * (p.cols / p.group) * 32 * sizeof(__half);
  }
  out.rows_pad = out.rows;
  out.vram_bytes = tot_w_bytes + tot_s_bytes;
  if (hipMalloc(&out.words, tot_w_bytes) != hipSuccess ||
      hipMalloc(&out.scales, tot_s_bytes) != hipSuccess)
    throw std::runtime_error("stack_packed_dense_dev: hipMalloc failed");
  size_t w_off = 0, s_off = 0;
  for (const auto &p : parts) {
    size_t rg = size_t(p.rows / 32);
    size_t wb = rg * (p.cols / 32) * p.bits * 32 * sizeof(uint32_t);
    size_t sb = rg * (p.cols / p.group) * 32 * sizeof(__half);
    if (hipMemcpy(reinterpret_cast<uint8_t *>(out.words) + w_off, p.words, wb, hipMemcpyDeviceToDevice) != hipSuccess ||
        hipMemcpy(reinterpret_cast<uint8_t *>(out.scales) + s_off, p.scales, sb, hipMemcpyDeviceToDevice) != hipSuccess)
      throw std::runtime_error("stack_packed_dense_dev: hipMemcpy failed");
    w_off += wb;
    s_off += sb;
  }
  owned_allocs.push_back(out.words);
  owned_allocs.push_back(out.scales);
  return out;
}

// Split-K Coalesced Wave32 dense GEMV (ZERO LDS — `x` served from RDNA4's 16 KB scalar K$ cache!).
template <int BITS, int GROUP, int SK>
__global__ __launch_bounds__(32) void dense_packed_gemv_splitk(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const float *__restrict__ x,
    float *__restrict__ part_y, // [SK, rows]
    int rows,
    int cols)
{
  const int lane = threadIdx.x;
  const int rg = blockIdx.x;
  const int sp = blockIdx.y;
  const int row = rg * 32 + lane;
  if (row >= rows)
    return;

  const int col_chunks = cols / 32;
  const int n_groups = cols / GROUP;
  const int g_per_sp = n_groups / SK;
  const int g_start = sp * g_per_sp;
  const int g_end = g_start + g_per_sp;

  const uint32_t *wbase = words + size_t(rg) * col_chunks * BITS * 32 + lane;
  const __half *sbase = scales + size_t(rg) * n_groups * 32 + lane;
  const float4 *x4 = reinterpret_cast<const float4 *>(x);
  float acc = 0.0f;

  if constexpr (GROUP == 32) {
    for (int cc = g_start; cc < g_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float sc = __half2float(sbase[size_t(cc) * 32]);
      float d = (BITS == 5)
          ? dot32_b5_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], x4 + cc * 8)
          : dot32_b6_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x4 + cc * 8);
      acc = fmaf(d, sc, acc);
    }
  } else {
    float d_even = 0.0f;
#pragma unroll 1
    for (int cc = g_start * 2; cc < g_end * 2; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float d = (BITS == 5)
          ? dot32_b5_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], x4 + cc * 8)
          : dot32_b6_kcache(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x4 + cc * 8);
      if (cc & 1) {
        float sc = __half2float(sbase[size_t(cc >> 1) * 32]);
        acc = fmaf(d_even + d, sc, acc);
      } else {
        d_even = d;
      }
    }
  }
  part_y[size_t(sp) * rows + row] = acc;
}

template <int SK>
__global__ void reduce_splitk_kernel(const float *__restrict__ part_y, float *__restrict__ y, int rows) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows)
    return;
  float s = part_y[r];
#pragma unroll
  for (int sp = 1; sp < SK; ++sp)
    s += part_y[size_t(sp) * rows + r];
  y[r] = s;
}

inline void launch_dense_packed_splitk(
    const PackedDenseMatrix &m,
    const float *x,
    float *part_buf,
    float *y,
    int sk,
    hipStream_t stream)
{
  const int rgs = (m.rows + 31) / 32;
  const int n_groups = m.cols / m.group;
  if (sk == 4 && (n_groups % 4 == 0)) {
    dim3 g(rgs, 4);
    if (m.bits == 5 && m.group == 64) dense_packed_gemv_splitk<5, 64, 4><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_buf, m.rows, m.cols);
    else if (m.bits == 5 && m.group == 32) dense_packed_gemv_splitk<5, 32, 4><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_buf, m.rows, m.cols);
    else if (m.bits == 6 && m.group == 32) dense_packed_gemv_splitk<6, 32, 4><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_buf, m.rows, m.cols);
    else dense_packed_gemv_splitk<6, 64, 4><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_buf, m.rows, m.cols);
    reduce_splitk_kernel<4><<<(m.rows + 127) / 128, 128, 0, stream>>>(part_buf, y, m.rows);
    return;
  }
  if (sk == 2 && (n_groups % 2 == 0)) {
    dim3 g(rgs, 2);
    if (m.bits == 5 && m.group == 64) dense_packed_gemv_splitk<5, 64, 2><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_buf, m.rows, m.cols);
    else if (m.bits == 5 && m.group == 32) dense_packed_gemv_splitk<5, 32, 2><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_buf, m.rows, m.cols);
    else if (m.bits == 6 && m.group == 32) dense_packed_gemv_splitk<6, 32, 2><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_buf, m.rows, m.cols);
    else dense_packed_gemv_splitk<6, 64, 2><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_buf, m.rows, m.cols);
    reduce_splitk_kernel<2><<<(m.rows + 127) / 128, 128, 0, stream>>>(part_buf, y, m.rows);
    return;
  }
  const int blocks = (m.rows + 63) / 64;
  if (m.bits == 5 && m.group == 64) dense_packed_gemv<5, 64><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols);
  else if (m.bits == 5 && m.group == 32) dense_packed_gemv<5, 32><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols);
  else if (m.bits == 6 && m.group == 32) dense_packed_gemv<6, 32><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols);
  else dense_packed_gemv<6, 64><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols);
}

inline void launch_dense_packed(
    const PackedDenseMatrix &m,
    const float *x,
    float *y,
    hipStream_t stream)
{
  const int blocks = (m.rows + 63) / 64;
  if (m.bits == 5 && m.group == 64)
    dense_packed_gemv<5, 64><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols);
  else if (m.bits == 5 && m.group == 32)
    dense_packed_gemv<5, 32><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols);
  else if (m.bits == 6 && m.group == 32)
    dense_packed_gemv<6, 32><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols);
  else
    dense_packed_gemv<6, 64><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols);
}

// ======================================================================================
// Batched P-token (P = 1..8) Packed Block5/Block6 GEMM + Split-K + QKVGR + Unembed Argmax
// Unpacks each 4-weight group ONCE across all P tokens (6x less ALU, ZERO dynamic indexing,
// ZERO spills, AND 100.000% BIT-EXACT match to P=1 dot32_b5_kcache / dot32_b6_kcache!).
// ======================================================================================

template <int P>
__device__ __forceinline__ void dot32_b5_batch(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    const float *__restrict__ x_base,
    int cc,
    int cols,
    float (&out)[P])
{
  float a0[P], a1[P], a2[P], a3[P], sx[P];
#pragma unroll
  for (int t = 0; t < P; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; a2[t] = 0.0f; a3[t] = 0.0f; sx[t] = 0.0f; }

  auto step4 = [&](float f0, float f1, float f2, float f3, int q) {
#pragma unroll
    for (int t = 0; t < P; ++t) {
      float4 x = reinterpret_cast<const float4 *>(x_base + size_t(t) * cols)[cc * 8 + q];
      sx[t] += (x.x + x.y) + (x.z + x.w);
      a0[t] = fmaf(f0, x.x, a0[t]);
      a1[t] = fmaf(f1, x.y, a1[t]);
      a2[t] = fmaf(f2, x.z, a2[t]);
      a3[t] = fmaf(f3, x.w, a3[t]);
    }
  };

  step4(float((w0 >>  0) & 31u), float((w0 >>  5) & 31u), float((w0 >> 10) & 31u), float((w0 >> 15) & 31u), 0);
  {
    uint32_t u6 = (w0 >> 30) | ((w1 & 7u) << 2);
    step4(float((w0 >> 20) & 31u), float((w0 >> 25) & 31u), float(u6), float((w1 >>  3) & 31u), 1);
  }
  step4(float((w1 >>  8) & 31u), float((w1 >> 13) & 31u), float((w1 >> 18) & 31u), float((w1 >> 23) & 31u), 2);
  {
    uint32_t u12 = (w1 >> 28) | ((w2 & 1u) << 4);
    step4(float(u12), float((w2 >>  1) & 31u), float((w2 >>  6) & 31u), float((w2 >> 11) & 31u), 3);
  }
  {
    uint32_t u19 = (w2 >> 31) | ((w3 & 15u) << 1);
    step4(float((w2 >> 16) & 31u), float((w2 >> 21) & 31u), float((w2 >> 26) & 31u), float(u19), 4);
  }
  step4(float((w3 >>  4) & 31u), float((w3 >>  9) & 31u), float((w3 >> 14) & 31u), float((w3 >> 19) & 31u), 5);
  {
    uint32_t u25 = (w3 >> 29) | ((w4 & 3u) << 3);
    step4(float((w3 >> 24) & 31u), float(u25), float((w4 >>  2) & 31u), float((w4 >>  7) & 31u), 6);
  }
  step4(float((w4 >> 12) & 31u), float((w4 >> 17) & 31u), float((w4 >> 22) & 31u), float((w4 >> 27) & 31u), 7);

#pragma unroll
  for (int t = 0; t < P; ++t)
    out[t] = ((a0[t] + a1[t]) + (a2[t] + a3[t])) - 16.0f * sx[t];
}

template <int P>
__device__ __forceinline__ void dot32_b6_batch(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5,
    const float *__restrict__ x_base,
    int cc,
    int cols,
    float (&out)[P])
{
  float a0[P], a1[P], a2[P], a3[P], sx[P];
#pragma unroll
  for (int t = 0; t < P; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; a2[t] = 0.0f; a3[t] = 0.0f; sx[t] = 0.0f; }

  auto step4 = [&](float f0, float f1, float f2, float f3, int q) {
#pragma unroll
    for (int t = 0; t < P; ++t) {
      float4 x = reinterpret_cast<const float4 *>(x_base + size_t(t) * cols)[cc * 8 + q];
      sx[t] += (x.x + x.y) + (x.z + x.w);
      a0[t] = fmaf(f0, x.x, a0[t]);
      a1[t] = fmaf(f1, x.y, a1[t]);
      a2[t] = fmaf(f2, x.z, a2[t]);
      a3[t] = fmaf(f3, x.w, a3[t]);
    }
  };

  step4(float((w0 >>  0) & 63u), float((w0 >>  6) & 63u), float((w0 >> 12) & 63u), float((w0 >> 18) & 63u), 0);
  {
    uint32_t u5 = (w0 >> 30) | ((w1 & 15u) << 2);
    step4(float((w0 >> 24) & 63u), float(u5), float((w1 >>  4) & 63u), float((w1 >> 10) & 63u), 1);
  }
  {
    uint32_t u10 = (w1 >> 28) | ((w2 & 3u) << 4);
    step4(float((w1 >> 16) & 63u), float((w1 >> 22) & 63u), float(u10), float((w2 >>  2) & 63u), 2);
  }
  step4(float((w2 >>  8) & 63u), float((w2 >> 14) & 63u), float((w2 >> 20) & 63u), float((w2 >> 26) & 63u), 3);
  step4(float((w3 >>  0) & 63u), float((w3 >>  6) & 63u), float((w3 >> 12) & 63u), float((w3 >> 18) & 63u), 4);
  {
    uint32_t u21 = (w3 >> 30) | ((w4 & 15u) << 2);
    step4(float((w3 >> 24) & 63u), float(u21), float((w4 >>  4) & 63u), float((w4 >> 10) & 63u), 5);
  }
  {
    uint32_t u26 = (w4 >> 28) | ((w5 & 3u) << 4);
    step4(float((w4 >> 16) & 63u), float((w4 >> 22) & 63u), float(u26), float((w5 >>  2) & 63u), 6);
  }
  step4(float((w5 >>  8) & 63u), float((w5 >> 14) & 63u), float((w5 >> 20) & 63u), float((w5 >> 26) & 63u), 7);

#pragma unroll
  for (int t = 0; t < P; ++t)
    out[t] = ((a0[t] + a1[t]) + (a2[t] + a3[t])) - 32.0f * sx[t];
}

template <int BITS, int GROUP, int P>
__global__ __launch_bounds__(64) void dense_packed_gemm_batch(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const float *__restrict__ x, // [P, cols]
    float *__restrict__ y,       // [P, rows]
    int rows,
    int cols)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * 2 + wave;
  const int row = rg * 32 + lane;
  if (row >= rows)
    return;

  const int col_chunks = cols / 32;
  const int n_groups = cols / GROUP;
  const uint32_t *wbase = words + size_t(rg) * col_chunks * BITS * 32 + lane;
  const __half *sbase = scales + size_t(rg) * n_groups * 32 + lane;
  float acc[P];
#pragma unroll
  for (int t = 0; t < P; ++t) acc[t] = 0.0f;

  if constexpr (GROUP == 32) {
#pragma unroll 1
    for (int cc = 0; cc < col_chunks; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float sc = __half2float(sbase[size_t(cc) * 32]);
      float d[P];
      if constexpr (BITS == 5)
        dot32_b5_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], x, cc, cols, d);
      else
        dot32_b6_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x, cc, cols, d);
#pragma unroll
      for (int t = 0; t < P; ++t) acc[t] = fmaf(d[t], sc, acc[t]);
    }
  } else {
    float d_even[P];
#pragma unroll
    for (int t = 0; t < P; ++t) d_even[t] = 0.0f;
#pragma unroll 1
    for (int cc = 0; cc < col_chunks; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float d[P];
      if constexpr (BITS == 5)
        dot32_b5_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], x, cc, cols, d);
      else
        dot32_b6_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x, cc, cols, d);
      if (cc & 1) {
        float sc = __half2float(sbase[size_t(cc >> 1) * 32]);
#pragma unroll
        for (int t = 0; t < P; ++t) acc[t] = fmaf(d_even[t] + d[t], sc, acc[t]);
      } else {
#pragma unroll
        for (int t = 0; t < P; ++t) d_even[t] = d[t];
      }
    }
  }
#pragma unroll
  for (int t = 0; t < P; ++t)
    y[size_t(t) * rows + row] = acc[t];
}

// Split-K Batched Dense GEMM (`dim3(rgs, SK) x 32t`): matches P=1 `dense_packed_gemv_splitk` BIT-FOR-BIT!
template <int BITS, int GROUP, int SK, int P>
__global__ __launch_bounds__(32) void dense_packed_gemm_splitk_batch(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const float *__restrict__ x,      // [P, cols]
    float *__restrict__ part_y,       // [P, SK, rows]
    int rows,
    int cols)
{
  const int lane = threadIdx.x;
  const int rg = blockIdx.x;
  const int sp = blockIdx.y;
  const int row = rg * 32 + lane;
  if (row >= rows)
    return;

  const int col_chunks = cols / 32;
  const int n_groups = cols / GROUP;
  const int g_per_sp = n_groups / SK;
  const int g_start = sp * g_per_sp;
  const int g_end = g_start + g_per_sp;

  const uint32_t *wbase = words + size_t(rg) * col_chunks * BITS * 32 + lane;
  const __half *sbase = scales + size_t(rg) * n_groups * 32 + lane;
  float acc[P];
#pragma unroll
  for (int t = 0; t < P; ++t) acc[t] = 0.0f;

  if constexpr (GROUP == 32) {
#pragma unroll 1
    for (int cc = g_start; cc < g_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float sc = __half2float(sbase[size_t(cc) * 32]);
      float d[P];
      if constexpr (BITS == 5)
        dot32_b5_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], x, cc, cols, d);
      else
        dot32_b6_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x, cc, cols, d);
#pragma unroll
      for (int t = 0; t < P; ++t) acc[t] = fmaf(d[t], sc, acc[t]);
    }
  } else {
    float d_even[P];
#pragma unroll
    for (int t = 0; t < P; ++t) d_even[t] = 0.0f;
#pragma unroll 1
    for (int cc = g_start * 2; cc < g_end * 2; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float d[P];
      if constexpr (BITS == 5)
        dot32_b5_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], x, cc, cols, d);
      else
        dot32_b6_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x, cc, cols, d);
      if (cc & 1) {
        float sc = __half2float(sbase[size_t(cc >> 1) * 32]);
#pragma unroll
        for (int t = 0; t < P; ++t) acc[t] = fmaf(d_even[t] + d[t], sc, acc[t]);
      } else {
#pragma unroll
        for (int t = 0; t < P; ++t) d_even[t] = d[t];
      }
    }
  }
#pragma unroll
  for (int t = 0; t < P; ++t)
    part_y[(size_t(t) * SK + sp) * rows + row] = acc[t];
}

template <int BITS, int GROUP, int P>
__global__ __launch_bounds__(32) void dense_packed_qkvgr_batch(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const float *__restrict__ qi, // [P, cols]
    const float *__restrict__ ki, // [P, cols]
    const float *__restrict__ vi, // [P, cols]
    float *__restrict__ y,        // [P, rows]
    int rows,
    int cols,
    const uint16_t *__restrict__ sink_w = nullptr,
    float *__restrict__ sinks_out = nullptr) // [P, 24]
{
  const int lane = threadIdx.x;
  const int qkv_blocks = (rows + 31) / 32;
  if (blockIdx.x >= qkv_blocks) {
    int sr = blockIdx.x - qkv_blocks;
    if (!sink_w || sr >= 24) return;
    const uint16_t *row = sink_w + size_t(sr) * cols;
    // Exact 2-half accumulation matching 64-thread dense_packed_gemv_qkvgr (0.000e+00 bit-exact!)
    float acc0[P], acc1[P];
#pragma unroll
    for (int t = 0; t < P; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (int i = lane * 8; i < cols; i += 512) {
      {
        uint4 w8 = *reinterpret_cast<const uint4 *>(row + i);
        float w0 = __uint_as_float(w8.x << 16), w1 = __uint_as_float(w8.x & 0xFFFF0000u);
        float w2 = __uint_as_float(w8.y << 16), w3 = __uint_as_float(w8.y & 0xFFFF0000u);
        float w4 = __uint_as_float(w8.z << 16), w5 = __uint_as_float(w8.z & 0xFFFF0000u);
        float w6 = __uint_as_float(w8.w << 16), w7 = __uint_as_float(w8.w & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < P; ++t) {
          const float *qt = qi + size_t(t) * cols + i;
          float4 x0 = *reinterpret_cast<const float4 *>(qt);
          float4 x1 = *reinterpret_cast<const float4 *>(qt + 4);
          float a = acc0[t];
          a = fmaf(w0, x0.x, a); a = fmaf(w1, x0.y, a);
          a = fmaf(w2, x0.z, a); a = fmaf(w3, x0.w, a);
          a = fmaf(w4, x1.x, a); a = fmaf(w5, x1.y, a);
          a = fmaf(w6, x1.z, a); a = fmaf(w7, x1.w, a);
          acc0[t] = a;
        }
      }
      int j = i + 256;
      if (j < cols) {
        uint4 w8 = *reinterpret_cast<const uint4 *>(row + j);
        float w0 = __uint_as_float(w8.x << 16), w1 = __uint_as_float(w8.x & 0xFFFF0000u);
        float w2 = __uint_as_float(w8.y << 16), w3 = __uint_as_float(w8.y & 0xFFFF0000u);
        float w4 = __uint_as_float(w8.z << 16), w5 = __uint_as_float(w8.z & 0xFFFF0000u);
        float w6 = __uint_as_float(w8.w << 16), w7 = __uint_as_float(w8.w & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < P; ++t) {
          const float *qt = qi + size_t(t) * cols + j;
          float4 x0 = *reinterpret_cast<const float4 *>(qt);
          float4 x1 = *reinterpret_cast<const float4 *>(qt + 4);
          float a = acc1[t];
          a = fmaf(w0, x0.x, a); a = fmaf(w1, x0.y, a);
          a = fmaf(w2, x0.z, a); a = fmaf(w3, x0.w, a);
          a = fmaf(w4, x1.x, a); a = fmaf(w5, x1.y, a);
          a = fmaf(w6, x1.z, a); a = fmaf(w7, x1.w, a);
          acc1[t] = a;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < P; ++t) {
      float a0 = acc0[t], a1 = acc1[t];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) { a0 += __shfl_down(a0, off); a1 += __shfl_down(a1, off); }
      if (lane == 0) sinks_out[t * 24 + sr] = a0 + a1;
    }
    return;
  }

  // 1 Wave32 per block -> `rg = blockIdx.x` is 100% block-uniform SGPR -> scalar K$ loads, ~52 VGPRs!
  const int rg = blockIdx.x;
  const int row = rg * 32 + lane;
  if (row >= rows)
    return;

  const float *x = (rg < 204) ? qi : ((rg < 236) ? ki : vi);
  const int col_chunks = cols / 32;
  const int n_groups = cols / GROUP;
  const uint32_t *wbase = words + size_t(rg) * col_chunks * BITS * 32 + lane;
  const __half *sbase = scales + size_t(rg) * n_groups * 32 + lane;
  float acc[P];
#pragma unroll
  for (int t = 0; t < P; ++t) acc[t] = 0.0f;

  if constexpr (GROUP == 32) {
#pragma unroll 1
    for (int cc = 0; cc < col_chunks; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float sc = __half2float(sbase[size_t(cc) * 32]);
      float d[P];
      if constexpr (BITS == 5)
        dot32_b5_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], x, cc, cols, d);
      else
        dot32_b6_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x, cc, cols, d);
#pragma unroll
      for (int t = 0; t < P; ++t) acc[t] = fmaf(d[t], sc, acc[t]);
    }
  } else {
    float d_even[P];
#pragma unroll
    for (int t = 0; t < P; ++t) d_even[t] = 0.0f;
#pragma unroll 1
    for (int cc = 0; cc < col_chunks; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float d[P];
      if constexpr (BITS == 5)
        dot32_b5_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], x, cc, cols, d);
      else
        dot32_b6_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x, cc, cols, d);
      if (cc & 1) {
        float sc = __half2float(sbase[size_t(cc >> 1) * 32]);
#pragma unroll
        for (int t = 0; t < P; ++t) acc[t] = fmaf(d_even[t] + d[t], sc, acc[t]);
      } else {
#pragma unroll
        for (int t = 0; t < P; ++t) d_even[t] = d[t];
      }
    }
  }
#pragma unroll
  for (int t = 0; t < P; ++t)
    y[size_t(t) * rows + row] = acc[t];
}

template <int BITS, int GROUP, int P>
__global__ __launch_bounds__(128) void dense_unembed_argmax_batch(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const float *__restrict__ x,          // [P, cols]
    float *__restrict__ block_vals,       // [P, gridDim.x]
    int *__restrict__ block_ids,          // [P, gridDim.x]
    int vocab,
    int cols)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * 4 + wave;
  const int row = rg * 32 + lane;
  const int col_chunks = cols / 32;
  const int n_groups = cols / GROUP;

  float vals[P];
#pragma unroll
  for (int t = 0; t < P; ++t) vals[t] = -3.402823466e+38f;

  if (row < vocab) {
    const uint32_t *wbase = words + size_t(rg) * col_chunks * BITS * 32 + lane;
    const __half *sbase = scales + size_t(rg) * n_groups * 32 + lane;
    float acc[P];
#pragma unroll
    for (int t = 0; t < P; ++t) acc[t] = 0.0f;

    if constexpr (GROUP == 32) {
#pragma unroll 1
      for (int cc = 0; cc < col_chunks; ++cc) {
        const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
        float sc = __half2float(sbase[size_t(cc) * 32]);
        float d[P];
        if constexpr (BITS == 5)
          dot32_b5_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], x, cc, cols, d);
        else
          dot32_b6_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x, cc, cols, d);
#pragma unroll
        for (int t = 0; t < P; ++t) acc[t] = fmaf(d[t], sc, acc[t]);
      }
    } else {
      float d_even[P];
#pragma unroll
      for (int t = 0; t < P; ++t) d_even[t] = 0.0f;
#pragma unroll 1
      for (int cc = 0; cc < col_chunks; ++cc) {
        const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
        float d[P];
        if constexpr (BITS == 5)
          dot32_b5_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], x, cc, cols, d);
        else
          dot32_b6_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x, cc, cols, d);
        if (cc & 1) {
          float sc = __half2float(sbase[size_t(cc >> 1) * 32]);
#pragma unroll
          for (int t = 0; t < P; ++t) acc[t] = fmaf(d_even[t] + d[t], sc, acc[t]);
        } else {
#pragma unroll
          for (int t = 0; t < P; ++t) d_even[t] = d[t];
        }
      }
    }
#pragma unroll
    for (int t = 0; t < P; ++t) vals[t] = acc[t];
  }

  __shared__ float wv[4];
  __shared__ int wi[4];
  const int n_blocks = gridDim.x;
#pragma unroll
  for (int t = 0; t < P; ++t) {
    float val = vals[t];
    int idx = (row < vocab) ? row : vocab;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down(val, off);
      int oi = __shfl_down(idx, off);
      if (ov > val || (ov == val && oi < idx)) {
        val = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      wv[wave] = val;
      wi[wave] = idx;
    }
    __syncthreads();
    if (tid == 0) {
      float bv = wv[0];
      int bi = wi[0];
      for (int k = 1; k < 4; ++k) {
        if (wv[k] > bv || (wv[k] == bv && wi[k] < bi)) {
          bv = wv[k];
          bi = wi[k];
        }
      }
      block_vals[size_t(t) * n_blocks + blockIdx.x] = bv;
      block_ids[size_t(t) * n_blocks + blockIdx.x] = bi;
    }
    if (t + 1 < P) __syncthreads();
  }
}

template <int BITS, int GROUP, int SK>
inline void launch_dense_packed_splitk_batch_bg(const PackedDenseMatrix &m, const float *x, float *part_y, int P, hipStream_t stream) {
  const int rgs = (m.rows + 31) / 32;
  dim3 g(rgs, SK);
  switch (P) {
    case 1: dense_packed_gemm_splitk_batch<BITS, GROUP, SK, 1><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_y, m.rows, m.cols); break;
    case 2: dense_packed_gemm_splitk_batch<BITS, GROUP, SK, 2><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_y, m.rows, m.cols); break;
    case 3: dense_packed_gemm_splitk_batch<BITS, GROUP, SK, 3><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_y, m.rows, m.cols); break;
    case 4: dense_packed_gemm_splitk_batch<BITS, GROUP, SK, 4><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_y, m.rows, m.cols); break;
    case 5: dense_packed_gemm_splitk_batch<BITS, GROUP, SK, 5><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_y, m.rows, m.cols); break;
    case 6: dense_packed_gemm_splitk_batch<BITS, GROUP, SK, 6><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_y, m.rows, m.cols); break;
    case 7: dense_packed_gemm_splitk_batch<BITS, GROUP, SK, 7><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_y, m.rows, m.cols); break;
    case 8: dense_packed_gemm_splitk_batch<BITS, GROUP, SK, 8><<<g, 32, 0, stream>>>(m.words, m.scales, x, part_y, m.rows, m.cols); break;
    default: throw std::runtime_error("launch_dense_packed_splitk_batch: P must be in 1..8");
  }
}

template <int SK>
inline void launch_dense_packed_splitk_batch(const PackedDenseMatrix &m, const float *x, float *part_y, int P, hipStream_t stream) {
  if (m.bits == 5 && m.group == 64) launch_dense_packed_splitk_batch_bg<5, 64, SK>(m, x, part_y, P, stream);
  else if (m.bits == 5 && m.group == 32) launch_dense_packed_splitk_batch_bg<5, 32, SK>(m, x, part_y, P, stream);
  else if (m.bits == 6 && m.group == 32) launch_dense_packed_splitk_batch_bg<6, 32, SK>(m, x, part_y, P, stream);
  else launch_dense_packed_splitk_batch_bg<6, 64, SK>(m, x, part_y, P, stream);
}

template <int BITS, int GROUP>
inline void launch_dense_packed_batch_bg(const PackedDenseMatrix &m, const float *x, float *y, int P, hipStream_t stream) {
  const int blocks = (m.rows + 63) / 64;
  switch (P) {
    case 1: dense_packed_gemm_batch<BITS, GROUP, 1><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols); break;
    case 2: dense_packed_gemm_batch<BITS, GROUP, 2><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols); break;
    case 3: dense_packed_gemm_batch<BITS, GROUP, 3><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols); break;
    case 4: dense_packed_gemm_batch<BITS, GROUP, 4><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols); break;
    case 5: dense_packed_gemm_batch<BITS, GROUP, 5><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols); break;
    case 6: dense_packed_gemm_batch<BITS, GROUP, 6><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols); break;
    case 7: dense_packed_gemm_batch<BITS, GROUP, 7><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols); break;
    case 8: dense_packed_gemm_batch<BITS, GROUP, 8><<<blocks, 64, 0, stream>>>(m.words, m.scales, x, y, m.rows, m.cols); break;
    default: throw std::runtime_error("launch_dense_packed_batch: P must be in 1..8");
  }
}

inline void launch_dense_packed_batch(const PackedDenseMatrix &m, const float *x, float *y, int P, hipStream_t stream) {
  if (m.bits == 5 && m.group == 64) launch_dense_packed_batch_bg<5, 64>(m, x, y, P, stream);
  else if (m.bits == 5 && m.group == 32) launch_dense_packed_batch_bg<5, 32>(m, x, y, P, stream);
  else if (m.bits == 6 && m.group == 32) launch_dense_packed_batch_bg<6, 32>(m, x, y, P, stream);
  else launch_dense_packed_batch_bg<6, 64>(m, x, y, P, stream);
}

template <int BITS, int GROUP>
inline void launch_dense_packed_qkvgr_batch_bg(
    const PackedDenseMatrix &m, const float *qi, const float *ki, const float *vi, float *y,
    int P, hipStream_t stream, const uint16_t *sink_w, float *sinks_out) {
  const int blocks = (m.rows + 31) / 32 + (sink_w ? 24 : 0);
  switch (P) {
    case 1: dense_packed_qkvgr_batch<BITS, GROUP, 1><<<blocks, 32, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out); break;
    case 2: dense_packed_qkvgr_batch<BITS, GROUP, 2><<<blocks, 32, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out); break;
    case 3: dense_packed_qkvgr_batch<BITS, GROUP, 3><<<blocks, 32, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out); break;
    case 4: dense_packed_qkvgr_batch<BITS, GROUP, 4><<<blocks, 32, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out); break;
    case 5: dense_packed_qkvgr_batch<BITS, GROUP, 5><<<blocks, 32, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out); break;
    case 6: dense_packed_qkvgr_batch<BITS, GROUP, 6><<<blocks, 32, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out); break;
    case 7: dense_packed_qkvgr_batch<BITS, GROUP, 7><<<blocks, 32, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out); break;
    case 8: dense_packed_qkvgr_batch<BITS, GROUP, 8><<<blocks, 32, 0, stream>>>(m.words, m.scales, qi, ki, vi, y, m.rows, m.cols, sink_w, sinks_out); break;
    default: throw std::runtime_error("launch_dense_packed_qkvgr_batch: P must be in 1..8");
  }
}

inline void launch_dense_packed_qkvgr_batch(
    const PackedDenseMatrix &m, const float *qi, const float *ki, const float *vi, float *y,
    int P, hipStream_t stream, const uint16_t *sink_w = nullptr, float *sinks_out = nullptr) {
  if (m.bits == 5 && m.group == 64) launch_dense_packed_qkvgr_batch_bg<5, 64>(m, qi, ki, vi, y, P, stream, sink_w, sinks_out);
  else if (m.bits == 5 && m.group == 32) launch_dense_packed_qkvgr_batch_bg<5, 32>(m, qi, ki, vi, y, P, stream, sink_w, sinks_out);
  else if (m.bits == 6 && m.group == 32) launch_dense_packed_qkvgr_batch_bg<6, 32>(m, qi, ki, vi, y, P, stream, sink_w, sinks_out);
  else launch_dense_packed_qkvgr_batch_bg<6, 64>(m, qi, ki, vi, y, P, stream, sink_w, sinks_out);
}

template <int BITS, int GROUP>
inline void launch_dense_unembed_argmax_batch_bg(
    const PackedDenseMatrix &um, const float *x, float *block_vals, int *block_ids,
    int P, int vocab, hipStream_t stream) {
  const int n_blocks = (vocab + 127) / 128;
  switch (P) {
    case 1: dense_unembed_argmax_batch<BITS, GROUP, 1><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, x, block_vals, block_ids, vocab, um.cols); break;
    case 2: dense_unembed_argmax_batch<BITS, GROUP, 2><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, x, block_vals, block_ids, vocab, um.cols); break;
    case 3: dense_unembed_argmax_batch<BITS, GROUP, 3><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, x, block_vals, block_ids, vocab, um.cols); break;
    case 4: dense_unembed_argmax_batch<BITS, GROUP, 4><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, x, block_vals, block_ids, vocab, um.cols); break;
    case 5: dense_unembed_argmax_batch<BITS, GROUP, 5><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, x, block_vals, block_ids, vocab, um.cols); break;
    case 6: dense_unembed_argmax_batch<BITS, GROUP, 6><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, x, block_vals, block_ids, vocab, um.cols); break;
    case 7: dense_unembed_argmax_batch<BITS, GROUP, 7><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, x, block_vals, block_ids, vocab, um.cols); break;
    case 8: dense_unembed_argmax_batch<BITS, GROUP, 8><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, x, block_vals, block_ids, vocab, um.cols); break;
    default: throw std::runtime_error("launch_dense_unembed_argmax_batch: P must be in 1..8");
  }
}

inline void launch_dense_unembed_argmax_batch(
    const PackedDenseMatrix &um, const float *x, float *block_vals, int *block_ids,
    int P, int vocab, hipStream_t stream) {
  if (um.bits == 5 && um.group == 64) launch_dense_unembed_argmax_batch_bg<5, 64>(um, x, block_vals, block_ids, P, vocab, stream);
  else if (um.bits == 5 && um.group == 32) launch_dense_unembed_argmax_batch_bg<5, 32>(um, x, block_vals, block_ids, P, vocab, stream);
  else if (um.bits == 6 && um.group == 32) launch_dense_unembed_argmax_batch_bg<6, 32>(um, x, block_vals, block_ids, P, vocab, stream);
  else launch_dense_unembed_argmax_batch_bg<6, 64>(um, x, block_vals, block_ids, P, vocab, stream);
}

// ======================================================================================
// Exact Folded Markov `lm_head` Support for DSpark MTP Speculative Decoding:
//   1. `dense_unembed_f32_batch`: computes `base_logits[K, VOCAB]` in ONE pass over unembed!
//   2. `dense_fold_q8g32_kernel`: precomputes `fold_w = unembed @ hidden_out_w` [VOCAB, 256]
//      quantized to Wave32-coalesced Q8-g32 (`54.4 MB` VRAM) once at model load time (~25 ms)!
// ======================================================================================

template <int BITS, int GROUP, int P>
__global__ __launch_bounds__(32) void dense_unembed_f32_batch(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const float *__restrict__ x,     // [P, cols]
    float *__restrict__ out_f32,     // [P, vocab]
    int vocab,
    int cols)
{
  const int lane = threadIdx.x;
  const int rg = blockIdx.x;
  const int row = rg * 32 + lane;
  if (row >= vocab)
    return;

  const int col_chunks = cols / 32;
  const int n_groups = cols / GROUP;
  const uint32_t *wbase = words + size_t(rg) * col_chunks * BITS * 32 + lane;
  const __half *sbase = scales + size_t(rg) * n_groups * 32 + lane;
  float acc[P];
#pragma unroll
  for (int t = 0; t < P; ++t) acc[t] = 0.0f;

  if constexpr (GROUP == 32) {
#pragma unroll 1
    for (int cc = 0; cc < col_chunks; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float sc = __half2float(sbase[size_t(cc) * 32]);
      float d[P];
      if constexpr (BITS == 5)
        dot32_b5_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], x, cc, cols, d);
      else
        dot32_b6_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x, cc, cols, d);
#pragma unroll
      for (int t = 0; t < P; ++t) acc[t] = fmaf(d[t], sc, acc[t]);
    }
  } else {
    float d_even[P];
#pragma unroll
    for (int t = 0; t < P; ++t) d_even[t] = 0.0f;
#pragma unroll 1
    for (int cc = 0; cc < col_chunks; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
      float d[P];
      if constexpr (BITS == 5)
        dot32_b5_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], x, cc, cols, d);
      else
        dot32_b6_batch<P>(wp[0], wp[32], wp[64], wp[96], wp[128], wp[160], x, cc, cols, d);
      if (cc & 1) {
        float sc = __half2float(sbase[size_t(cc >> 1) * 32]);
#pragma unroll
        for (int t = 0; t < P; ++t) acc[t] = fmaf(d_even[t] + d[t], sc, acc[t]);
      } else {
#pragma unroll
        for (int t = 0; t < P; ++t) d_even[t] = d[t];
      }
    }
  }
#pragma unroll
  for (int t = 0; t < P; ++t)
    out_f32[size_t(t) * vocab + row] = acc[t];
}

template <int BITS, int GROUP>
inline void launch_dense_unembed_f32_batch_bg(
    const PackedDenseMatrix &um, const float *x, float *out_f32, int P, int vocab, hipStream_t stream) {
  const int blocks = (vocab + 31) / 32;
  switch (P) {
    case 1: dense_unembed_f32_batch<BITS, GROUP, 1><<<blocks, 32, 0, stream>>>(um.words, um.scales, x, out_f32, vocab, um.cols); break;
    case 2: dense_unembed_f32_batch<BITS, GROUP, 2><<<blocks, 32, 0, stream>>>(um.words, um.scales, x, out_f32, vocab, um.cols); break;
    case 3: dense_unembed_f32_batch<BITS, GROUP, 3><<<blocks, 32, 0, stream>>>(um.words, um.scales, x, out_f32, vocab, um.cols); break;
    case 4: dense_unembed_f32_batch<BITS, GROUP, 4><<<blocks, 32, 0, stream>>>(um.words, um.scales, x, out_f32, vocab, um.cols); break;
    case 5: dense_unembed_f32_batch<BITS, GROUP, 5><<<blocks, 32, 0, stream>>>(um.words, um.scales, x, out_f32, vocab, um.cols); break;
    case 6: dense_unembed_f32_batch<BITS, GROUP, 6><<<blocks, 32, 0, stream>>>(um.words, um.scales, x, out_f32, vocab, um.cols); break;
    case 7: dense_unembed_f32_batch<BITS, GROUP, 7><<<blocks, 32, 0, stream>>>(um.words, um.scales, x, out_f32, vocab, um.cols); break;
    default: throw std::runtime_error("launch_dense_unembed_f32_batch: P must be in 1..7");
  }
}

inline void launch_dense_unembed_f32_batch(
    const PackedDenseMatrix &um, const float *x, float *out_f32, int P, int vocab, hipStream_t stream) {
  if (um.bits == 5 && um.group == 64) launch_dense_unembed_f32_batch_bg<5, 64>(um, x, out_f32, P, vocab, stream);
  else if (um.bits == 5 && um.group == 32) launch_dense_unembed_f32_batch_bg<5, 32>(um, x, out_f32, P, vocab, stream);
  else if (um.bits == 6 && um.group == 32) launch_dense_unembed_f32_batch_bg<6, 32>(um, x, out_f32, P, vocab, stream);
  else launch_dense_unembed_f32_batch_bg<6, 64>(um, x, out_f32, P, vocab, stream);
}

// Precompute `fold_w = unembed @ B_bf16` ([rows, 256]) and quantize directly into Wave32-coalesced Q8-g32!
// Grid: dim3(rows_pad/32, 8), Block: 32 threads (1 Wave32).
template <int BITS, int GROUP>
__global__ __launch_bounds__(32) void dense_fold_q8g32_kernel(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const uint16_t *__restrict__ B_bf16, // [cols, 256] row-major BF16
    uint32_t *__restrict__ fold_words,   // [rows_pad/32, 8, 8, 32] (4 int8/uint32)
    __half *__restrict__ fold_scales,    // [rows_pad/32, 8, 32]
    int rows,
    int cols)
{
  const int lane = threadIdx.x;
  const int rg = blockIdx.x;
  const int g = blockIdx.y; // 0..7 (columns g*32 .. g*32+31)
  const int c_base = g * 32;
  const int row = rg * 32 + lane;
  const int col_chunks = cols / 32;
  const int n_groups = cols / GROUP;
  constexpr int CHUNKS_PER_G = GROUP / 32;
  constexpr int BIAS = 1 << (BITS - 1);
  constexpr uint32_t MASK = (1u << BITS) - 1u;

  const uint32_t *wbase = words + size_t(rg) * col_chunks * BITS * 32 + lane;
  const __half *sbase = scales + size_t(rg) * n_groups * 32 + lane;

  float acc[32];
#pragma unroll
  for (int c = 0; c < 32; ++c) acc[c] = 0.0f;

  __shared__ float sB[32][32];

  auto get_word = [](int wi, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5) -> uint32_t {
    if (wi == 0) return w0;
    if (wi == 1) return w1;
    if (wi == 2) return w2;
    if (wi == 3) return w3;
    if (wi == 4) return w4;
    return w5;
  };

#pragma unroll 1
  for (int grp = 0; grp < n_groups; ++grp) {
    float d[32];
#pragma unroll
    for (int c = 0; c < 32; ++c) d[c] = 0.0f;

    for (int sub = 0; sub < CHUNKS_PER_G; ++sub) {
      const int cc = grp * CHUNKS_PER_G + sub;
      // Coalesced load of 32x32 tile of B_bf16[cc*32 + k, c_base + lane]
      for (int k = 0; k < 32; ++k) {
        uint16_t raw = B_bf16[size_t(cc * 32 + k) * 256 + c_base + lane];
        sB[k][lane] = __uint_as_float(uint32_t(raw) << 16);
      }
      __syncthreads();

      if (row < rows) {
        const uint32_t *wp = wbase + size_t(cc) * (BITS * 32);
        uint32_t w0 = wp[0], w1 = wp[32], w2 = wp[64], w3 = wp[96], w4 = wp[128];
        uint32_t w5 = (BITS == 6) ? wp[160] : 0u;
#pragma unroll 1
        for (int k = 0; k < 32; ++k) {
          int bp = k * BITS;
          int wi = bp >> 5;
          int bo = bp & 31;
          uint32_t u = get_word(wi, w0, w1, w2, w3, w4, w5) >> bo;
          if (bo + BITS > 32)
            u |= get_word(wi + 1, w0, w1, w2, w3, w4, w5) << (32 - bo);
          float q = float(int(u & MASK) - BIAS);
          const float *bk = &sB[k][0];
#pragma unroll
          for (int c = 0; c < 32; ++c)
            d[c] = fmaf(q, bk[c], d[c]);
        }
      }
      __syncthreads();
    }

    if (row < rows) {
      float sc = __half2float(sbase[size_t(grp) * 32]);
#pragma unroll
      for (int c = 0; c < 32; ++c)
        acc[c] = fmaf(d[c], sc, acc[c]);
    }
  }

  size_t sc_idx = (size_t(rg) * 8 + g) * 32 + lane;
  size_t w_base = (size_t(rg) * 8 + g) * 8 * 32 + lane;
  if (row >= rows) {
    fold_scales[sc_idx] = __float2half_rn(0.0f);
#pragma unroll
    for (int w = 0; w < 8; ++w) fold_words[w_base + w * 32] = 0u;
    return;
  }

  float amax = 0.0f;
#pragma unroll
  for (int c = 0; c < 32; ++c) amax = fmaxf(amax, fabsf(acc[c]));
  float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
  __half sc_h = __float2half_rn(sc);
  float sc_f = __half2float(sc_h);
  float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
  fold_scales[sc_idx] = sc_h;

#pragma unroll
  for (int w = 0; w < 8; ++w) {
    uint32_t pk = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      int q = max(-127, min(127, __float2int_rn(acc[w * 4 + b] * inv_sc)));
      pk |= (uint32_t(static_cast<uint8_t>(static_cast<int8_t>(q))) << (b * 8));
    }
    fold_words[w_base + w * 32] = pk;
  }
}

inline void launch_dense_fold_q8g32(
    const PackedDenseMatrix &um,
    const uint16_t *B_bf16,
    uint32_t *fold_words,
    __half *fold_scales,
    hipStream_t stream)
{
  dim3 grid(um.rows_pad / 32, 8);
  if (um.bits == 5 && um.group == 64)
    dense_fold_q8g32_kernel<5, 64><<<grid, 32, 0, stream>>>(um.words, um.scales, B_bf16, fold_words, fold_scales, um.rows, um.cols);
  else if (um.bits == 5 && um.group == 32)
    dense_fold_q8g32_kernel<5, 32><<<grid, 32, 0, stream>>>(um.words, um.scales, B_bf16, fold_words, fold_scales, um.rows, um.cols);
  else if (um.bits == 6 && um.group == 32)
    dense_fold_q8g32_kernel<6, 32><<<grid, 32, 0, stream>>>(um.words, um.scales, B_bf16, fold_words, fold_scales, um.rows, um.cols);
  else
    dense_fold_q8g32_kernel<6, 64><<<grid, 32, 0, stream>>>(um.words, um.scales, B_bf16, fold_words, fold_scales, um.rows, um.cols);
}

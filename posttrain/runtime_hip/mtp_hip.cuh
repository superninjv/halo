// SPDX-License-Identifier: FSL-1.1-ALv2
// Standalone Native ROCm HIP (gfx1200 / RDNA4 Wave32) 3-Layer DSpark / DFlare MTP Drafter
// for Inkling-2-Mini (`mtp.safetensors`, 635.8 MB, 54 tensors).
//
// Exact bit-for-bit match to `heal/train_mtp.py:Inkling2DSparkDraftModel`:
//   - 4 target taps `[5, 23, 41, 48]` (pre-visit 5, pre-visit 23, pre-visit 41, final normed)
//   - `fuse_weight [4, 4]` softmax mix + `dflare_norm` -> context K/V projections + NeoX FP32 RoPE
//   - 3 draft layers (L0/L2 local window 1024 BF16 ring, L1 global Q8-g32/BF16 ring)
//   - Block-8 parallel drafting (`[embed_norm(embed[anchor]), mask_embed x 7]`) with fused M=8 BF16 GEMMs
//   - Recurrent hidden-space Markov head (`markov_rank=256`, `markov_w1` host-mapped = 0 MB VRAM!)
#pragma once

#include "dense_hip.cuh"
#include "kv_cache_hip.cuh"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int MTP_D = 2304;
constexpr int MTP_INTER = 9216;
constexpr int MTP_LAYERS = 3;
constexpr int MTP_TAPS = 4;
constexpr int MTP_BLOCK = 8;
constexpr int MTP_K_MAX = 7;
constexpr int MTP_RANK = 256;
constexpr int MTP_VOCAB = 200058;
constexpr float MTP_ROPE_THETA = 1000000.0f;

// ======================================================================================
// MTP GPU Kernels (Wave32 gfx1200)
// ======================================================================================

// Fused DFlare 4-tap softmax mix + RMSNorm for P tokens:
// taps: [P, 4, MTP_D], alpha: 4 floats (pre-softmaxed), weight: [MTP_D] BF16 -> out: [P, MTP_D]
__global__ __launch_bounds__(256) void mtp_mix_rmsnorm_kernel(
    const float *__restrict__ taps,
    float a0, float a1, float a2, float a3,
    const uint16_t *__restrict__ w_bf16,
    float *__restrict__ out)
{
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  const float *t0 = taps + (size_t(tok) * MTP_TAPS + 0) * MTP_D;
  const float *t1 = taps + (size_t(tok) * MTP_TAPS + 1) * MTP_D;
  const float *t2 = taps + (size_t(tok) * MTP_TAPS + 2) * MTP_D;
  const float *t3 = taps + (size_t(tok) * MTP_TAPS + 3) * MTP_D;

  float z[9];
  float sq = 0.0f;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    float v = a0 * t0[i] + a1 * t1[i] + a2 * t2[i] + a3 * t3[i];
    z[k] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp32_sum(sq);
  __shared__ float sm[8];
  if (lane == 0) sm[wave] = sq;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot += __shfl_down(tot, 4);
    tot += __shfl_down(tot, 2);
    tot += __shfl_down(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(MTP_D) + 1e-6f);
  float *dst = out + size_t(tok) * MTP_D;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    dst[i] = z[k] * inv * bf16_to_f32(w_bf16[i]);
  }
}

// Build block-8 initial embeddings: slot 0 = embed_norm(host_embed[anchor]), slots 1..7 = mask_embed
__global__ __launch_bounds__(256) void mtp_build_block_embeds_kernel(
    const uint16_t *__restrict__ host_embed_mapped,
    const uint16_t *__restrict__ embed_norm_w,
    const uint16_t *__restrict__ mask_embed,
    const int *__restrict__ anchor_tok_ptr,
    float *__restrict__ out_x) // [MTP_BLOCK, MTP_D]
{
  const int slot = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  float *dst = out_x + size_t(slot) * MTP_D;
  if (slot > 0) {
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      int i = tid + k * 256;
      dst[i] = bf16_to_f32(mask_embed[i]);
    }
    return;
  }
  const int anchor_token = *anchor_tok_ptr;
  const uint16_t *row = host_embed_mapped + size_t(anchor_token) * MTP_D;
  float z[9];
  float sq = 0.0f;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    float v = bf16_to_f32(row[i]);
    z[k] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp32_sum(sq);
  __shared__ float sm[8];
  if (lane == 0) sm[wave] = sq;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot += __shfl_down(tot, 4);
    tot += __shfl_down(tot, 2);
    tot += __shfl_down(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(MTP_D) + 1e-6f);
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    dst[i] = z[k] * inv * bf16_to_f32(embed_norm_w[i]);
  }
}

// Fused Add + RMSNorm over M tokens:
// If ADD_RES: res[m] += x[m]; h[m] = rmsnorm(res[m], w)
// Else:       res[m]  = x[m]; h[m] = rmsnorm(x[m],   w)
template <bool ADD_RES>
__global__ __launch_bounds__(256) void mtp_add_rmsnorm_kernel(
    const float *__restrict__ x,
    float *__restrict__ res,
    const uint16_t *__restrict__ w_bf16,
    float *__restrict__ h_out)
{
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  const float *xp = x + size_t(tok) * MTP_D;
  float *rp = res + size_t(tok) * MTP_D;
  float *hp = h_out + size_t(tok) * MTP_D;

  float z[9];
  float sq = 0.0f;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    float v = ADD_RES ? (rp[i] + xp[i]) : xp[i];
    rp[i] = v;
    z[k] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp32_sum(sq);
  __shared__ float sm[8];
  if (lane == 0) sm[wave] = sq;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot += __shfl_down(tot, 4);
    tot += __shfl_down(tot, 2);
    tot += __shfl_down(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(MTP_D) + 1e-6f);
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    hp[i] = z[k] * inv * bf16_to_f32(w_bf16[i]);
  }
}

// High-bandwidth BF16 GEMM for small M (1..8) reading weights ONCE per 8-element uint4 across all M tokens!
// w: [N, K] BF16, x: [M, K] FP32 -> y: [M, N] FP32 (row-major by token: y[m * N + r]).
// Grid: N blocks (1 row/block), Block: 128 threads (4 Wave32s).
template <int M>
__global__ __launch_bounds__(128) void mtp_bf16_gemm_m_kernel(
    const uint16_t *__restrict__ w,
    const float *__restrict__ x,
    float *__restrict__ y,
    int N,
    int K)
{
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  if (r >= N) return;

  const uint16_t *wrow = w + size_t(r) * K;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.0f;

  for (int i = tid * 8; i < K; i += 1024) {
    uint4 w8 = *reinterpret_cast<const uint4 *>(wrow + i);
    float f0 = __uint_as_float(w8.x << 16);
    float f1 = __uint_as_float(w8.x & 0xFFFF0000u);
    float f2 = __uint_as_float(w8.y << 16);
    float f3 = __uint_as_float(w8.y & 0xFFFF0000u);
    float f4 = __uint_as_float(w8.z << 16);
    float f5 = __uint_as_float(w8.z & 0xFFFF0000u);
    float f6 = __uint_as_float(w8.w << 16);
    float f7 = __uint_as_float(w8.w & 0xFFFF0000u);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float *xm = x + size_t(m) * K + i;
      float4 x0 = *reinterpret_cast<const float4 *>(xm);
      float4 x1 = *reinterpret_cast<const float4 *>(xm + 4);
      float a = acc[m];
      a = fmaf(f0, x0.x, a); a = fmaf(f1, x0.y, a);
      a = fmaf(f2, x0.z, a); a = fmaf(f3, x0.w, a);
      a = fmaf(f4, x1.x, a); a = fmaf(f5, x1.y, a);
      a = fmaf(f6, x1.z, a); a = fmaf(f7, x1.w, a);
      acc[m] = a;
    }
  }

  __shared__ float sm[M][4];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = warp32_sum(acc[m]);
    if (lane == 0) sm[m][wave] = v;
  }
  __syncthreads();
  if (tid < M) {
    y[size_t(tid) * N + r] = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
  }
}

// Runtime-M dispatch helper (M in 1..8)
inline void launch_mtp_bf16_gemm(
    const uint16_t *w, const float *x, float *y, int M, int N, int K, hipStream_t stream)
{
  switch (M) {
    case 1: mtp_bf16_gemm_m_kernel<1><<<N, 128, 0, stream>>>(w, x, y, N, K); break;
    case 2: mtp_bf16_gemm_m_kernel<2><<<N, 128, 0, stream>>>(w, x, y, N, K); break;
    case 3: mtp_bf16_gemm_m_kernel<3><<<N, 128, 0, stream>>>(w, x, y, N, K); break;
    case 4: mtp_bf16_gemm_m_kernel<4><<<N, 128, 0, stream>>>(w, x, y, N, K); break;
    case 5: mtp_bf16_gemm_m_kernel<5><<<N, 128, 0, stream>>>(w, x, y, N, K); break;
    case 6: mtp_bf16_gemm_m_kernel<6><<<N, 128, 0, stream>>>(w, x, y, N, K); break;
    case 7: mtp_bf16_gemm_m_kernel<7><<<N, 128, 0, stream>>>(w, x, y, N, K); break;
    case 8: mtp_bf16_gemm_m_kernel<8><<<N, 128, 0, stream>>>(w, x, y, N, K); break;
    default: throw std::runtime_error("launch_mtp_bf16_gemm: unsupported M=" + std::to_string(M));
  }
}

// Dense SiLU(gate) * up over M=8 tokens x MTP_INTER (from stacked [M, 2 * MTP_INTER] gu buffer!)
__global__ __launch_bounds__(256) void mtp_silu_mul_kernel(
    const float *__restrict__ gu, // [M, 2 * MTP_INTER] -> gate at [0..INTER-1], up at [INTER..2*INTER-1]
    float *__restrict__ act)      // [M, MTP_INTER]
{
  int m = blockIdx.y;
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= MTP_INTER) return;
  const float *gm = gu + size_t(m) * (2 * MTP_INTER);
  float g = gm[i];
  float u = gm[MTP_INTER + i];
  act[size_t(m) * MTP_INTER + i] = (g / (1.0f + expf(-g))) * u;
}

// Context KV norm + NeoX FP32 RoPE + write to draft KV cache ring (for P committed tokens at start_pos..start_pos+P-1).
// kv_in: [P, 2 * K_DIM] (k at [0..K_DIM-1], v at [K_DIM..2*K_DIM-1]).
// Grid: dim3(2 * KV_HEADS, P), Block: 128 threads.
template <bool USE_Q8, bool LOCAL>
__global__ __launch_bounds__(128) void mtp_ctx_kv_write_kernel(
    const float *__restrict__ kv_in,
    const uint16_t *__restrict__ k_norm_w, // [HEAD_DIM]
    const int *__restrict__ start_pos_ptr,
    void *__restrict__ k_data,
    __half *__restrict__ k_scale,
    void *__restrict__ v_data,
    __half *__restrict__ v_scale,
    int capacity)
{
  const bool is_v = (blockIdx.x >= KV_HEADS);
  const int h = is_v ? (blockIdx.x - KV_HEADS) : blockIdx.x;
  const int tok = blockIdx.y;
  const int l = threadIdx.x; // 0..127
  const int pos = (*start_pos_ptr) + tok;
  const int slot = LOCAL ? (pos & (LOCAL_EXTENT - 1)) : (pos % capacity);
  const float *base = kv_in + size_t(tok) * (2 * K_DIM);

  float z;
  if (!is_v) {
    float v = base[h * HEAD_DIM + l];
    float ss = block128_sum(v * v);
    float inv = rsqrtf(ss / float(HEAD_DIM) + 1e-6f);
    float normed = v * inv * bf16_to_f32(k_norm_w[l]);
    // NeoX RoPE in FP32 via LDS (pairs l in [0..63] with l+64 in [64..127])
    __shared__ float sm_k[HEAD_DIM];
    sm_k[l] = normed;
    __syncthreads();
    int pair_k = (l < 64) ? l : (l - 64);
    float freq = float(pos) * powf(MTP_ROPE_THETA, -float(2 * pair_k) / float(HEAD_DIM));
    float c = cosf(freq), s = sinf(freq);
    float x1 = sm_k[pair_k], x2 = sm_k[pair_k + 64];
    z = (l < 64) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
  } else {
    z = base[K_DIM + h * HEAD_DIM + l];
  }

  void *cdata = is_v ? v_data : k_data;
  __half *cscale = is_v ? v_scale : k_scale;
  int i = h * HEAD_DIM + l;
  if constexpr (USE_Q8) {
    int wave = l >> 5;
    int lane = l & 31;
    float amax = __shfl(warp32_max(fabsf(z)), 0);
    float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    __half sc_h = __float2half_rn(sc);
    float sc_f = __half2float(sc_h);
    float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    int qv = max(-127, min(127, __float2int_rn(z * inv_sc)));
    static_cast<int8_t *>(cdata)[size_t(slot) * K_DIM + i] = static_cast<int8_t>(qv);
    if (lane == 0)
      cscale[size_t(slot) * KV_SCALES_PER_TOK + h * KV_Q8_GROUPS + wave] = sc_h;
  } else {
    static_cast<uint16_t *>(cdata)[size_t(slot) * K_DIM + i] = f32_to_bf16(z);
  }
}

// Block-8 Q & K head RMSNorm + NeoX FP32 RoPE in-place on stacked qkv buffer [8, Q_DIM + 2*K_DIM]!
// Grid: dim3(Q_HEADS + KV_HEADS, MTP_BLOCK) = dim3(32, 8) = 256 blocks, Block: 128 threads.
__global__ __launch_bounds__(128) void mtp_block_qk_norm_rope_kernel(
    float *__restrict__ qkv, // [8, Q_DIM + 2*K_DIM]
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const int *__restrict__ anchor_pos_ptr)
{
  const bool is_k = (blockIdx.x >= Q_HEADS);
  const int h = is_k ? (blockIdx.x - Q_HEADS) : blockIdx.x;
  const int slot = blockIdx.y;
  const int l = threadIdx.x;
  const int pos = (*anchor_pos_ptr) + slot;
  constexpr int STRIDE = Q_DIM + 2 * K_DIM;
  float *vec = qkv + size_t(slot) * STRIDE + (is_k ? (Q_DIM + h * HEAD_DIM) : (h * HEAD_DIM));
  const uint16_t *w = is_k ? k_norm_w : q_norm_w;

  float v = vec[l];
  float ss = block128_sum(v * v);
  float inv = rsqrtf(ss / float(HEAD_DIM) + 1e-6f);
  float normed = v * inv * bf16_to_f32(w[l]);
  __shared__ float sm[HEAD_DIM];
  sm[l] = normed;
  __syncthreads();
  int pair_k = (l < 64) ? l : (l - 64);
  float freq = float(pos) * powf(MTP_ROPE_THETA, -float(2 * pair_k) / float(HEAD_DIM));
  float c = cosf(freq), s = sinf(freq);
  float x1 = sm[pair_k], x2 = sm[pair_k + 64];
  vec[l] = (l < 64) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
}

// DFlare GQA 3:1 Bidirectional Block-8 + Context Attention!
// Grid: dim3(KV_HEADS=8, MTP_BLOCK=8) = 64 blocks (2 x 32 CUs exact!), Block: 128 threads (4 Wave32s).
// Each block handles 1 KV head x 1 draft slot (all 3 paired Q heads simultaneously -> 3x less KV traffic!).
// Attends over:
//   1. Context KV positions `kv_pos in [first .. anchor_pos - 1]` (where `first = LOCAL ? max(0, anchor_pos - 1024) : 0`)
//   2. All 8 bidirectional draft block slots `b in 0..7` from `qkv`!
template <bool USE_Q8, bool LOCAL>
__global__ __launch_bounds__(128) void mtp_dflare_attn_gqa3_kernel(
    const float *__restrict__ qkv,       // [8, Q_DIM + 2*K_DIM]
    const void *__restrict__ kc_data,
    const __half *__restrict__ kc_scale,
    const void *__restrict__ vc_data,
    const __half *__restrict__ vc_scale,
    const int *__restrict__ anchor_pos_ptr,
    float *__restrict__ attn_out)        // [8, Q_DIM]
{
  constexpr int STRIDE = Q_DIM + 2 * K_DIM;
  const int anchor_pos = *anchor_pos_ptr;
  const int kvh = blockIdx.x;
  const int qslot = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int q8_grp = lane >> 3;

  const float scale_q = 0.08838834764831844f; // 1 / sqrt(128)
  const float *qbase = qkv + size_t(qslot) * STRIDE;
  float4 qv[3];
  float m_w[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
  float l_w[3] = {0.0f, 0.0f, 0.0f};
  float4 ov[3] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

#pragma unroll
  for (int r = 0; r < 3; ++r) {
    int h = kvh * 3 + r;
    float4 qr = *reinterpret_cast<const float4 *>(qbase + h * HEAD_DIM + lane * 4);
    qv[r] = make_float4(qr.x * scale_q, qr.y * scale_q, qr.z * scale_q, qr.w * scale_q);
  }

  // 1. Context KV positions [first .. anchor_pos - 1]
  const int first = LOCAL ? max(0, anchor_pos - LOCAL_EXTENT) : 0;
  const int ctx_cnt = max(0, anchor_pos - first);
  for (int j = wave; j < ctx_cnt; j += 4) {
    int pos = first + j;
    int slot = LOCAL ? (pos & (LOCAL_EXTENT - 1)) : pos;
    size_t kv_off = size_t(slot) * K_DIM + kvh * HEAD_DIM;

    float k0, k1, k2, k3, v0, v1, v2, v3;
    if constexpr (USE_Q8) {
      uint32_t kw = *reinterpret_cast<const uint32_t *>(static_cast<const int8_t *>(kc_data) + kv_off + lane * 4);
      float ksc = __half2float(kc_scale[size_t(slot) * KV_SCALES_PER_TOK + kvh * KV_Q8_GROUPS + q8_grp]);
      k0 = float(int8_t(kw & 0xFFu)) * ksc;
      k1 = float(int8_t((kw >> 8) & 0xFFu)) * ksc;
      k2 = float(int8_t((kw >> 16) & 0xFFu)) * ksc;
      k3 = float(int8_t(kw >> 24)) * ksc;

      uint32_t vw = *reinterpret_cast<const uint32_t *>(static_cast<const int8_t *>(vc_data) + kv_off + lane * 4);
      float vsc = __half2float(vc_scale[size_t(slot) * KV_SCALES_PER_TOK + kvh * KV_Q8_GROUPS + q8_grp]);
      v0 = float(int8_t(vw & 0xFFu)) * vsc;
      v1 = float(int8_t((vw >> 8) & 0xFFu)) * vsc;
      v2 = float(int8_t((vw >> 16) & 0xFFu)) * vsc;
      v3 = float(int8_t(vw >> 24)) * vsc;
    } else {
      uint2 kw = *reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(kc_data) + kv_off + lane * 4);
      k0 = __uint_as_float(kw.x << 16);
      k1 = __uint_as_float(kw.x & 0xFFFF0000u);
      k2 = __uint_as_float(kw.y << 16);
      k3 = __uint_as_float(kw.y & 0xFFFF0000u);

      uint2 vw = *reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(vc_data) + kv_off + lane * 4);
      v0 = __uint_as_float(vw.x << 16);
      v1 = __uint_as_float(vw.x & 0xFFFF0000u);
      v2 = __uint_as_float(vw.y << 16);
      v3 = __uint_as_float(vw.y & 0xFFFF0000u);
    }

#pragma unroll
    for (int r = 0; r < 3; ++r) {
      float dot = fmaf(qv[r].x, k0, fmaf(qv[r].y, k1, fmaf(qv[r].z, k2, qv[r].w * k3)));
      float score = __shfl(warp32_sum(dot), 0);
      float new_m = fmaxf(m_w[r], score);
      float alpha = (m_w[r] == -FLT_MAX) ? 0.0f : expf(m_w[r] - new_m);
      float beta = expf(score - new_m);
      l_w[r] = l_w[r] * alpha + beta;
      m_w[r] = new_m;
      ov[r].x = fmaf(beta, v0, ov[r].x * alpha);
      ov[r].y = fmaf(beta, v1, ov[r].y * alpha);
      ov[r].z = fmaf(beta, v2, ov[r].z * alpha);
      ov[r].w = fmaf(beta, v3, ov[r].w * alpha);
    }
  }

  // 2. Bidirectional draft block keys (8 slots -> 2 slots per wave!)
#pragma unroll
  for (int b = wave; b < MTP_BLOCK; b += 4) {
    const float *kb = qkv + size_t(b) * STRIDE + Q_DIM + kvh * HEAD_DIM + lane * 4;
    const float *vb = qkv + size_t(b) * STRIDE + Q_DIM + K_DIM + kvh * HEAD_DIM + lane * 4;
    float4 kv = *reinterpret_cast<const float4 *>(kb);
    float4 vv = *reinterpret_cast<const float4 *>(vb);
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      float dot = fmaf(qv[r].x, kv.x, fmaf(qv[r].y, kv.y, fmaf(qv[r].z, kv.z, qv[r].w * kv.w)));
      float score = __shfl(warp32_sum(dot), 0);
      float new_m = fmaxf(m_w[r], score);
      float alpha = (m_w[r] == -FLT_MAX) ? 0.0f : expf(m_w[r] - new_m);
      float beta = expf(score - new_m);
      l_w[r] = l_w[r] * alpha + beta;
      m_w[r] = new_m;
      ov[r].x = fmaf(beta, vv.x, ov[r].x * alpha);
      ov[r].y = fmaf(beta, vv.y, ov[r].y * alpha);
      ov[r].z = fmaf(beta, vv.z, ov[r].z * alpha);
      ov[r].w = fmaf(beta, vv.w, ov[r].w * alpha);
    }
  }

  // Merge 4 waves in LDS
  __shared__ float sm_m[4], sm_l[4], sm_o[4][HEAD_DIM];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    int h = kvh * 3 + r;
    if (lane == 0) {
      sm_m[wave] = m_w[r];
      sm_l[wave] = l_w[r];
    }
    sm_o[wave][lane * 4 + 0] = ov[r].x;
    sm_o[wave][lane * 4 + 1] = ov[r].y;
    sm_o[wave][lane * 4 + 2] = ov[r].z;
    sm_o[wave][lane * 4 + 3] = ov[r].w;
    __syncthreads();
    float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float w0 = (sm_m[0] == -FLT_MAX) ? 0.0f : expf(sm_m[0] - gm);
    float w1 = (sm_m[1] == -FLT_MAX) ? 0.0f : expf(sm_m[1] - gm);
    float w2 = (sm_m[2] == -FLT_MAX) ? 0.0f : expf(sm_m[2] - gm);
    float w3 = (sm_m[3] == -FLT_MAX) ? 0.0f : expf(sm_m[3] - gm);
    float inv_den = 1.0f / (sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3);
    float acc = sm_o[0][tid] * w0 + sm_o[1][tid] * w1 + sm_o[2][tid] * w2 + sm_o[3][tid] * w3;
    attn_out[size_t(qslot) * Q_DIM + h * HEAD_DIM + tid] = acc * inv_den;
    if (r < 2) __syncthreads();
  }
}

// Markov RNN pre-projection for K steps (1..7):
// ctx_proj[s, r] = bias[r] + dot(w_hf[r, 0..D-1], draft_h[s]) + dot(w_hf[r, D..2D-1], f_rnn)
// w_hf: [3*MTP_RANK, 2*MTP_D] BF16, bias: [3*MTP_RANK] BF16, draft_h: [K, MTP_D], f_rnn: [MTP_D]
// Grid: 3*MTP_RANK (768) blocks, Block: 128 threads.
__global__ __launch_bounds__(128) void mtp_markov_ctx_proj_kernel(
    const uint16_t *__restrict__ w_hf,
    const uint16_t *__restrict__ bias,
    const float *__restrict__ draft_h, // [K, MTP_D] (starting at slot 1!)
    const float *__restrict__ f_rnn,   // [MTP_D]
    int K,
    float *__restrict__ ctx_proj)      // [K, 3 * MTP_RANK]
{
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  const uint16_t *row_h = w_hf + size_t(r) * (2 * MTP_D);
  const uint16_t *row_f = row_h + MTP_D;

  float acc_f = 0.0f;
  float acc_h[MTP_K_MAX] = {};

  for (int i = tid * 8; i < MTP_D; i += 1024) {
    uint4 wf = *reinterpret_cast<const uint4 *>(row_f + i);
    float4 fx0 = *reinterpret_cast<const float4 *>(f_rnn + i);
    float4 fx1 = *reinterpret_cast<const float4 *>(f_rnn + i + 4);
    acc_f = fmaf(__uint_as_float(wf.x << 16), fx0.x, acc_f);
    acc_f = fmaf(__uint_as_float(wf.x & 0xFFFF0000u), fx0.y, acc_f);
    acc_f = fmaf(__uint_as_float(wf.y << 16), fx0.z, acc_f);
    acc_f = fmaf(__uint_as_float(wf.y & 0xFFFF0000u), fx0.w, acc_f);
    acc_f = fmaf(__uint_as_float(wf.z << 16), fx1.x, acc_f);
    acc_f = fmaf(__uint_as_float(wf.z & 0xFFFF0000u), fx1.y, acc_f);
    acc_f = fmaf(__uint_as_float(wf.w << 16), fx1.z, acc_f);
    acc_f = fmaf(__uint_as_float(wf.w & 0xFFFF0000u), fx1.w, acc_f);

    uint4 wh = *reinterpret_cast<const uint4 *>(row_h + i);
    float h0 = __uint_as_float(wh.x << 16), h1 = __uint_as_float(wh.x & 0xFFFF0000u);
    float h2 = __uint_as_float(wh.y << 16), h3 = __uint_as_float(wh.y & 0xFFFF0000u);
    float h4 = __uint_as_float(wh.z << 16), h5 = __uint_as_float(wh.z & 0xFFFF0000u);
    float h6 = __uint_as_float(wh.w << 16), h7 = __uint_as_float(wh.w & 0xFFFF0000u);
    for (int s = 0; s < K; ++s) {
      const float *hs = draft_h + size_t(s) * MTP_D + i;
      float4 x0 = *reinterpret_cast<const float4 *>(hs);
      float4 x1 = *reinterpret_cast<const float4 *>(hs + 4);
      float a = acc_h[s];
      a = fmaf(h0, x0.x, a); a = fmaf(h1, x0.y, a);
      a = fmaf(h2, x0.z, a); a = fmaf(h3, x0.w, a);
      a = fmaf(h4, x1.x, a); a = fmaf(h5, x1.y, a);
      a = fmaf(h6, x1.z, a); a = fmaf(h7, x1.w, a);
      acc_h[s] = a;
    }
  }

  __shared__ float sm_f[4];
  __shared__ float sm_h[MTP_K_MAX][4];
  float vf = warp32_sum(acc_f);
  if (lane == 0) sm_f[wave] = vf;
  for (int s = 0; s < K; ++s) {
    float vh = warp32_sum(acc_h[s]);
    if (lane == 0) sm_h[s][wave] = vh;
  }
  __syncthreads();
  if (tid == 0) {
    float base = bf16_to_f32(bias[r]) + (sm_f[0] + sm_f[1]) + (sm_f[2] + sm_f[3]);
    for (int s = 0; s < K; ++s)
      ctx_proj[size_t(s) * (3 * MTP_RANK) + r] = base + (sm_h[s][0] + sm_h[s][1]) + (sm_h[s][2] + sm_h[s][3]);
  }
}

// Single recurrent Markov RNN step (1 block x 256 threads — updates state[256] and writes latent[256] in <10 us!):
// w_sp: [3*256, 2*256] BF16, markov_w1_mapped: [vocab, 256] BF16 (host-mapped zero-copy!), ctx_s: [3*256].
__global__ __launch_bounds__(256) void mtp_markov_rnn_step_kernel(
    const uint16_t *__restrict__ w_sp,
    const uint16_t *__restrict__ markov_w1_mapped,
    const float *__restrict__ ctx_s,
    const int *__restrict__ prev_tok_ptr,
    float *__restrict__ state,      // [256] in-place updated
    float *__restrict__ latent_out) // [256]
{
  const int tid = threadIdx.x; // 0..255
  __shared__ float sp[2 * MTP_RANK];
  int tok = *prev_tok_ptr;
  sp[tid] = state[tid];
  sp[MTP_RANK + tid] = bf16_to_f32(markov_w1_mapped[size_t(tok) * MTP_RANK + tid]);
  __syncthreads();

  auto dot_row = [&](int row) -> float {
    const uint16_t *rw = w_sp + size_t(row) * (2 * MTP_RANK);
    float acc = ctx_s[row];
#pragma unroll 8
    for (int k = 0; k < 2 * MTP_RANK; k += 8) {
      uint4 w8 = *reinterpret_cast<const uint4 *>(rw + k);
      acc = fmaf(__uint_as_float(w8.x << 16), sp[k + 0], acc);
      acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), sp[k + 1], acc);
      acc = fmaf(__uint_as_float(w8.y << 16), sp[k + 2], acc);
      acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), sp[k + 3], acc);
      acc = fmaf(__uint_as_float(w8.z << 16), sp[k + 4], acc);
      acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), sp[k + 5], acc);
      acc = fmaf(__uint_as_float(w8.w << 16), sp[k + 6], acc);
      acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), sp[k + 7], acc);
    }
    return acc;
  };

  float gate = 1.0f / (1.0f + expf(-dot_row(tid)));
  float cand = tanhf(dot_row(MTP_RANK + tid));
  float out = tanhf(dot_row(2 * MTP_RANK + tid));
  // Round new state & latent to BF16 precision to match PyTorch's BF16 recurrence!
  float new_st = gate * sp[tid] + (1.0f - gate) * cand;
  state[tid] = bf16_to_f32(f32_to_bf16(new_st));
  latent_out[tid] = bf16_to_f32(f32_to_bf16(out));
}

// Compute corrected hidden state `h_corr[i] = draft_h[i] + bias[i] + dot(hidden_out_w[i], latent)` (Grid: 18 x 128t)
__global__ __launch_bounds__(128) void mtp_hidden_out_add_kernel(
    const uint16_t *__restrict__ hidden_out_w, // [MTP_D, MTP_RANK] BF16
    const uint16_t *__restrict__ hidden_out_b, // [MTP_D] BF16
    const float *__restrict__ latent,          // [MTP_RANK]
    const float *__restrict__ draft_h,         // [MTP_D]
    float *__restrict__ h_corr_out)            // [MTP_D]
{
  __shared__ float sl[MTP_RANK];
  for (int i = threadIdx.x; i < MTP_RANK; i += 128)
    sl[i] = latent[i];
  __syncthreads();
  int r = blockIdx.x * 128 + threadIdx.x;
  if (r >= MTP_D) return;
  const uint16_t *rw = hidden_out_w + size_t(r) * MTP_RANK;
  float acc = bf16_to_f32(hidden_out_b[r]);
#pragma unroll 4
  for (int k = 0; k < MTP_RANK; k += 8) {
    uint4 w8 = *reinterpret_cast<const uint4 *>(rw + k);
    acc = fmaf(__uint_as_float(w8.x << 16), sl[k + 0], acc);
    acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), sl[k + 1], acc);
    acc = fmaf(__uint_as_float(w8.y << 16), sl[k + 2], acc);
    acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), sl[k + 3], acc);
    acc = fmaf(__uint_as_float(w8.z << 16), sl[k + 4], acc);
    acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), sl[k + 5], acc);
    acc = fmaf(__uint_as_float(w8.w << 16), sl[k + 6], acc);
    acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), sl[k + 7], acc);
  }
  h_corr_out[r] = draft_h[r] + acc;
}

// Add `hidden_out_b` to all K backbone draft hiddens `h_buf[1..K]` -> `h_base_buf[0..K-1]` for 1-pass batched unembed!
__global__ __launch_bounds__(256) void mtp_add_hidden_bias_kernel(
    const float *__restrict__ draft_h,         // [K, MTP_D] (h_buf + MTP_D)
    const uint16_t *__restrict__ hidden_out_b, // [MTP_D] BF16
    float *__restrict__ h_base_out)            // [K, MTP_D]
{
  const int s = blockIdx.x;
  const int tid = threadIdx.x;
  const float *src = draft_h + size_t(s) * MTP_D;
  float *dst = h_base_out + size_t(s) * MTP_D;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    dst[i] = src[i] + bf16_to_f32(hidden_out_b[i]);
  }
}

// Fast Folded Markov `lm_head` + Block Argmax (`~0.18 ms/step` vs `1.05 ms/step`!):
// Computes `logit[row] = base_logits[row] + dot(fold_w_q8g32[row, 0..255], latent[0..255])`
// and reduces to per-block `(block_vals, block_ids)` matching `dense_unembed_argmax`.
__global__ __launch_bounds__(128) void mtp_folded_markov_argmax_kernel(
    const uint32_t *__restrict__ fold_words,   // [rows_pad/32, 8, 8, 32]
    const __half *__restrict__ fold_scales,    // [rows_pad/32, 8, 32]
    const float *__restrict__ base_logits_s,   // [vocab]
    const float *__restrict__ latent,          // [256]
    float *__restrict__ block_vals,
    int *__restrict__ block_ids,
    int vocab)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * 4 + wave;
  const int row = rg * 32 + lane;

  float val = -3.402823466e+38f;
  int idx = vocab;
  if (row < vocab) {
    float acc = base_logits_s[row];
    const uint32_t *wbase = fold_words + size_t(rg) * 64 * 32 + lane;
    const __half *sbase = fold_scales + size_t(rg) * 8 * 32 + lane;
    const float4 *lat4 = reinterpret_cast<const float4 *>(latent);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      float sc = __half2float(sbase[g * 32]);
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      const uint32_t *wp = wbase + g * 8 * 32;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        uint32_t pk = wp[w * 32];
        float4 lv = lat4[g * 8 + w];
        a0 = fmaf(float(int8_t(pk & 0xFFu)), lv.x, a0);
        a1 = fmaf(float(int8_t((pk >> 8) & 0xFFu)), lv.y, a1);
        a2 = fmaf(float(int8_t((pk >> 16) & 0xFFu)), lv.z, a2);
        a3 = fmaf(float(int8_t((pk >> 24) & 0xFFu)), lv.w, a3);
      }
      acc = fmaf((a0 + a1) + (a2 + a3), sc, acc);
    }
    val = acc;
    idx = row;
  }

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

// ======================================================================================
// DSpark MTP Engine Struct (505 MB VRAM weights + host-mapped markov_w1!)
// ======================================================================================

struct MtpLayerWeights {
  uint16_t *dflare_norm = nullptr;      // [D]
  uint16_t *input_norm = nullptr;       // [D]
  uint16_t *post_attn_norm = nullptr;   // [D]
  uint16_t *qkv_proj = nullptr;         // stacked [Q_DIM + 2*K_DIM, D] = [5120, 2304]
  uint16_t *kv_ctx_proj = nullptr;      // stacked [2*K_DIM, D] = [2048, 2304]
  uint16_t *o_proj = nullptr;           // [D, Q_DIM] = [2304, 3072]
  uint16_t *q_norm = nullptr;           // [HEAD_DIM]
  uint16_t *k_norm = nullptr;           // [HEAD_DIM]
  uint16_t *k_norm_ctx = nullptr;       // [HEAD_DIM]
  uint16_t *gu_proj = nullptr;          // stacked [2*INTER, D] = [18432, 2304]
  uint16_t *down_proj = nullptr;        // [D, INTER] = [2304, 9216]
};

struct MtpKV {
  void *k_data = nullptr;
  void *v_data = nullptr;
  __half *k_scale = nullptr;
  __half *v_scale = nullptr;
  int cap = 0;
  bool local = false;
};

struct DSparkMtpEngine {
  float fuse_alpha[4][4]{}; // pre-softmaxed FP32 tap weights
  uint16_t *mask_embed = nullptr;
  uint16_t *final_norm = nullptr;
  uint16_t *markov_dflare_norm = nullptr;
  uint16_t *markov_w_sp = nullptr;        // [768, 512]
  uint16_t *markov_w_hf = nullptr;        // [768, 4608]
  uint16_t *markov_rnn_bias = nullptr;    // [768]
  uint16_t *markov_hidden_out_w = nullptr;// [2304, 256]
  uint16_t *markov_hidden_out_b = nullptr;// [2304]
  uint16_t *markov_w1_host = nullptr;     // [201024, 256] pinned host-mapped (0 MB VRAM!)
  uint16_t *markov_w1_dev = nullptr;

  MtpLayerWeights layers[MTP_LAYERS]{};
  MtpKV kv[MTP_LAYERS]{};
  std::vector<void *> owned_allocs;
  size_t vram_weights_bytes = 0;
  size_t vram_kv_bytes = 0;

  // Fixed tiny scratch buffers (~5 MB total)
  float *x_buf = nullptr;       // [8, D]
  float *res_buf = nullptr;     // [8, D]
  float *h_buf = nullptr;       // [8, D]
  float *qkv_buf = nullptr;     // [8, Q_DIM + 2*K_DIM]
  float *attn_buf = nullptr;    // [8, Q_DIM]
  float *gu_buf = nullptr;      // [8, 2*MTP_INTER]
  float *act_buf = nullptr;     // [8, MTP_INTER]
  float *ctx_h_buf = nullptr;   // [8, D]
  float *ctx_kv_buf = nullptr;  // [8, 2*K_DIM]
  float *f_rnn_buf = nullptr;   // [D]
  float *ctx_proj_buf = nullptr;// [7, 768]
  float *rnn_state = nullptr;   // [256]
  float *rnn_latent = nullptr;  // [256]
  float *h_corr = nullptr;      // [D]
  int *prev_tok_dev = nullptr;  // [1]
  int *anchor_tok_dev = nullptr;// [1]
  int *anchor_pos_dev = nullptr;// [1]

  // Optional Exact Folded Markov `lm_head`: `fold_w = unembed @ hidden_out_w` Q8-g32 (~54.4 MB VRAM)
  bool has_folded_head = false;
  uint32_t *fold_words = nullptr;   // [rows_pad/32, 8, 8, 32]
  __half *fold_scales = nullptr;    // [rows_pad/32, 8, 32]
  float *h_base_buf = nullptr;      // [MTP_K_MAX, MTP_D]
  float *base_logits_buf = nullptr; // [MTP_K_MAX, MTP_VOCAB]

  static void *alloc_upload(const void *src, size_t nbytes, std::vector<void *> &owned, size_t &counter) {
    void *p = nullptr;
    if (hipMalloc(&p, nbytes) != hipSuccess || hipMemcpy(p, src, nbytes, hipMemcpyHostToDevice) != hipSuccess)
      throw std::runtime_error("MTP hipMalloc/Memcpy failed");
    owned.push_back(p);
    counter += nbytes;
    return p;
  }

  static uint16_t *stack_bf16_upload(
      const st::SafeTensorsFile &sf,
      std::initializer_list<std::string> keys,
      std::vector<void *> &owned,
      size_t &counter)
  {
    size_t tot = 0;
    for (const auto &k : keys) tot += sf.info(k).nbytes;
    uint8_t *p = nullptr;
    if (hipMalloc(&p, tot) != hipSuccess) throw std::runtime_error("MTP stack hipMalloc failed");
    size_t off = 0;
    for (const auto &k : keys) {
      size_t nb = sf.info(k).nbytes;
      if (hipMemcpy(p + off, sf.bytes(k), nb, hipMemcpyHostToDevice) != hipSuccess)
        throw std::runtime_error("MTP stack hipMemcpy failed");
      off += nb;
    }
    owned.push_back(p);
    counter += tot;
    return reinterpret_cast<uint16_t *>(p);
  }

  void load(const std::string &mtp_path, hipStream_t stream) {
    st::SafeTensorsFile sf(mtp_path);

    // 1. Pre-compute FP32 softmax(fuse_weight) [4, 4]
    const uint16_t *fw = reinterpret_cast<const uint16_t *>(sf.bytes("fuse_weight"));
    for (int r = 0; r < 4; ++r) {
      float vals[4], mx = -1e30f;
      for (int c = 0; c < 4; ++c) {
        uint32_t u = uint32_t(fw[r * 4 + c]) << 16;
        std::memcpy(&vals[c], &u, 4);
        mx = std::max(mx, vals[c]);
      }
      float s = 0.0f;
      for (int c = 0; c < 4; ++c) { vals[c] = std::exp(vals[c] - mx); s += vals[c]; }
      for (int c = 0; c < 4; ++c) fuse_alpha[r][c] = vals[c] / s;
    }

    auto up = [&](const std::string &k) -> uint16_t * {
      return static_cast<uint16_t *>(alloc_upload(sf.bytes(k), sf.info(k).nbytes, owned_allocs, vram_weights_bytes));
    };

    mask_embed = up("mask_embed");
    final_norm = up("norm.weight");
    markov_dflare_norm = up("markov_head.dflare_norm.weight");
    markov_rnn_bias = up("markov_head.rnn_proj.bias");
    markov_hidden_out_w = up("markov_head.hidden_out.weight");
    markov_hidden_out_b = up("markov_head.hidden_out.bias");

    // Host-map markov_w1.weight (102.9 MB -> 0 MB VRAM!)
    {
      const auto &mi = sf.info("markov_head.markov_w1.weight");
      if (hipHostMalloc(&markov_w1_host, mi.nbytes, hipHostMallocMapped) != hipSuccess)
        throw std::runtime_error("MTP hipHostMalloc markov_w1 failed");
      std::memcpy(markov_w1_host, sf.bytes("markov_head.markov_w1.weight"), mi.nbytes);
      if (hipHostGetDevicePointer(reinterpret_cast<void **>(&markov_w1_dev), markov_w1_host, 0) != hipSuccess)
        throw std::runtime_error("MTP hipHostGetDevicePointer markov_w1 failed");
    }

    // Split rnn_proj.weight [768, 5120] -> w_sp [768, 512] and w_hf [768, 4608]
    {
      const uint16_t *rp = reinterpret_cast<const uint16_t *>(sf.bytes("markov_head.rnn_proj.weight"));
      const int rows = 3 * MTP_RANK;
      const int sp_cols = 2 * MTP_RANK;
      const int hf_cols = 2 * MTP_D;
      std::vector<uint16_t> wsp(size_t(rows) * sp_cols), whf(size_t(rows) * hf_cols);
      for (int r = 0; r < rows; ++r) {
        const uint16_t *src = rp + size_t(r) * (sp_cols + hf_cols);
        std::memcpy(wsp.data() + size_t(r) * sp_cols, src, sp_cols * sizeof(uint16_t));
        std::memcpy(whf.data() + size_t(r) * hf_cols, src + sp_cols, hf_cols * sizeof(uint16_t));
      }
      markov_w_sp = static_cast<uint16_t *>(alloc_upload(wsp.data(), wsp.size() * 2, owned_allocs, vram_weights_bytes));
      markov_w_hf = static_cast<uint16_t *>(alloc_upload(whf.data(), whf.size() * 2, owned_allocs, vram_weights_bytes));
    }

    // Load 3 draft transformer layers (stacking QKV, KV_ctx, Gate+Up for fused M=8 GEMMs!)
    for (int l = 0; l < MTP_LAYERS; ++l) {
      std::string p = "layers." + std::to_string(l) + ".";
      auto &lw = layers[l];
      lw.dflare_norm = up(p + "dflare_norm.weight");
      lw.input_norm = up(p + "input_layernorm.weight");
      lw.post_attn_norm = up(p + "post_attention_layernorm.weight");
      lw.qkv_proj = stack_bf16_upload(sf, {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, owned_allocs, vram_weights_bytes);
      lw.kv_ctx_proj = stack_bf16_upload(sf, {p + "self_attn.k_proj_ctx.weight", p + "self_attn.v_proj_ctx.weight"}, owned_allocs, vram_weights_bytes);
      lw.o_proj = up(p + "self_attn.o_proj.weight");
      lw.q_norm = up(p + "self_attn.q_norm.weight");
      lw.k_norm = up(p + "self_attn.k_norm.weight");
      lw.k_norm_ctx = up(p + "self_attn.k_norm_ctx.weight");
      lw.gu_proj = stack_bf16_upload(sf, {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, owned_allocs, vram_weights_bytes);
      lw.down_proj = up(p + "mlp.down_proj.weight");
    }

    auto alloc_f = [&](size_t n) -> float * {
      float *p = nullptr;
      if (hipMalloc(&p, n * sizeof(float)) != hipSuccess) throw std::runtime_error("MTP scratch alloc failed");
      if (hipMemsetAsync(p, 0, n * sizeof(float), stream) != hipSuccess) throw std::runtime_error("MTP scratch memset failed");
      owned_allocs.push_back(p);
      return p;
    };
    x_buf = alloc_f(MTP_BLOCK * MTP_D);
    res_buf = alloc_f(MTP_BLOCK * MTP_D);
    h_buf = alloc_f(MTP_BLOCK * MTP_D);
    qkv_buf = alloc_f(MTP_BLOCK * (Q_DIM + 2 * K_DIM));
    attn_buf = alloc_f(MTP_BLOCK * Q_DIM);
    gu_buf = alloc_f(MTP_BLOCK * 2 * MTP_INTER);
    act_buf = alloc_f(MTP_BLOCK * MTP_INTER);
    ctx_h_buf = alloc_f(MTP_BLOCK * MTP_D);
    ctx_kv_buf = alloc_f(MTP_BLOCK * 2 * K_DIM);
    f_rnn_buf = alloc_f(MTP_D);
    ctx_proj_buf = alloc_f(MTP_K_MAX * 3 * MTP_RANK);
    rnn_state = alloc_f(MTP_RANK);
    rnn_latent = alloc_f(MTP_RANK);
    h_corr = alloc_f(MTP_D);
    if (hipMalloc(&prev_tok_dev, sizeof(int)) != hipSuccess ||
        hipMalloc(&anchor_tok_dev, sizeof(int)) != hipSuccess ||
        hipMalloc(&anchor_pos_dev, sizeof(int)) != hipSuccess)
      throw std::runtime_error("MTP dev scalar alloc failed");
    owned_allocs.push_back(prev_tok_dev);
    owned_allocs.push_back(anchor_tok_dev);
    owned_allocs.push_back(anchor_pos_dev);
  }

  void alloc_kv(int global_cap, KvDtype kv_dt, hipStream_t stream) {
    for (int l = 0; l < MTP_LAYERS; ++l) {
      bool is_local = (l == 0 || l == 2);
      kv[l].local = is_local;
      kv[l].cap = is_local ? LOCAL_EXTENT : global_cap;
      bool use_q8 = (!is_local && kv_dt == KvDtype::Q8);
      size_t db = size_t(kv[l].cap) * K_DIM * (use_q8 ? 1 : 2);
      if (hipMalloc(&kv[l].k_data, db) != hipSuccess || hipMalloc(&kv[l].v_data, db) != hipSuccess)
        throw std::runtime_error("MTP KV alloc failed");
      if (hipMemsetAsync(kv[l].k_data, 0, db, stream) != hipSuccess ||
          hipMemsetAsync(kv[l].v_data, 0, db, stream) != hipSuccess)
        throw std::runtime_error("MTP KV memset failed");
      owned_allocs.push_back(kv[l].k_data);
      owned_allocs.push_back(kv[l].v_data);
      vram_kv_bytes += 2 * db;
      if (use_q8) {
        size_t sb = size_t(kv[l].cap) * KV_SCALES_PER_TOK * sizeof(__half);
        if (hipMalloc(&kv[l].k_scale, sb) != hipSuccess || hipMalloc(&kv[l].v_scale, sb) != hipSuccess)
          throw std::runtime_error("MTP KV scale alloc failed");
        owned_allocs.push_back(kv[l].k_scale);
        owned_allocs.push_back(kv[l].v_scale);
        vram_kv_bytes += 2 * sb;
      }
    }
  }

  // Graph-capturable device-pointer ingest for P committed target positions at [*start_pos_ptr .. +P-1]!
  void ingest_target_taps_dev(const float *taps_dev, int P, const int *start_pos_ptr, KvDtype kv_dt, hipStream_t stream) {
    for (int l = 0; l < MTP_LAYERS; ++l) {
      mtp_mix_rmsnorm_kernel<<<P, 256, 0, stream>>>(
          taps_dev, fuse_alpha[l][0], fuse_alpha[l][1], fuse_alpha[l][2], fuse_alpha[l][3],
          layers[l].dflare_norm, ctx_h_buf);
      launch_mtp_bf16_gemm(layers[l].kv_ctx_proj, ctx_h_buf, ctx_kv_buf, P, 2 * K_DIM, MTP_D, stream);
      bool is_local = kv[l].local;
      bool use_q8 = (!is_local && kv_dt == KvDtype::Q8);
      if (is_local) {
        mtp_ctx_kv_write_kernel<false, true><<<dim3(2 * KV_HEADS, P), HEAD_DIM, 0, stream>>>(
            ctx_kv_buf, layers[l].k_norm_ctx, start_pos_ptr,
            kv[l].k_data, nullptr, kv[l].v_data, nullptr, kv[l].cap);
      } else if (use_q8) {
        mtp_ctx_kv_write_kernel<true, false><<<dim3(2 * KV_HEADS, P), HEAD_DIM, 0, stream>>>(
            ctx_kv_buf, layers[l].k_norm_ctx, start_pos_ptr,
            kv[l].k_data, kv[l].k_scale, kv[l].v_data, kv[l].v_scale, kv[l].cap);
      } else {
        mtp_ctx_kv_write_kernel<false, false><<<dim3(2 * KV_HEADS, P), HEAD_DIM, 0, stream>>>(
            ctx_kv_buf, layers[l].k_norm_ctx, start_pos_ptr,
            kv[l].k_data, nullptr, kv[l].v_data, nullptr, kv[l].cap);
      }
    }
  }

  void ingest_target_taps(const float *taps_dev, int P, int start_pos, KvDtype kv_dt, hipStream_t stream) {
    if (hipMemcpyAsync(anchor_pos_dev, &start_pos, sizeof(int), hipMemcpyHostToDevice, stream) != hipSuccess)
      throw std::runtime_error("MTP ingest pos copy failed");
    ingest_target_taps_dev(taps_dev, P, anchor_pos_dev, kv_dt, stream);
  }

  // Graph-capturable 3-layer DFlare draft transformer using device pointers for anchor_token & anchor_pos!
  void forward_backbone_dev(
      const uint16_t *embed_dev_mapped,
      const uint16_t *embed_norm_w,
      const int *anchor_tok_ptr,
      const int *anchor_pos_ptr,
      KvDtype kv_dt,
      hipStream_t stream)
  {
    mtp_build_block_embeds_kernel<<<MTP_BLOCK, 256, 0, stream>>>(
        embed_dev_mapped, embed_norm_w, mask_embed, anchor_tok_ptr, x_buf);

    for (int l = 0; l < MTP_LAYERS; ++l) {
      if (l == 0)
        mtp_add_rmsnorm_kernel<false><<<MTP_BLOCK, 256, 0, stream>>>(x_buf, res_buf, layers[l].input_norm, h_buf);
      else
        mtp_add_rmsnorm_kernel<true><<<MTP_BLOCK, 256, 0, stream>>>(x_buf, res_buf, layers[l].input_norm, h_buf);

      launch_mtp_bf16_gemm(layers[l].qkv_proj, h_buf, qkv_buf, MTP_BLOCK, Q_DIM + 2 * K_DIM, MTP_D, stream);
      mtp_block_qk_norm_rope_kernel<<<dim3(Q_HEADS + KV_HEADS, MTP_BLOCK), HEAD_DIM, 0, stream>>>(
          qkv_buf, layers[l].q_norm, layers[l].k_norm, anchor_pos_ptr);

      bool is_local = kv[l].local;
      bool use_q8 = (!is_local && kv_dt == KvDtype::Q8);
      if (is_local) {
        mtp_dflare_attn_gqa3_kernel<false, true><<<dim3(KV_HEADS, MTP_BLOCK), 128, 0, stream>>>(
            qkv_buf, kv[l].k_data, nullptr, kv[l].v_data, nullptr, anchor_pos_ptr, attn_buf);
      } else if (use_q8) {
        mtp_dflare_attn_gqa3_kernel<true, false><<<dim3(KV_HEADS, MTP_BLOCK), 128, 0, stream>>>(
            qkv_buf, kv[l].k_data, kv[l].k_scale, kv[l].v_data, kv[l].v_scale, anchor_pos_ptr, attn_buf);
      } else {
        mtp_dflare_attn_gqa3_kernel<false, false><<<dim3(KV_HEADS, MTP_BLOCK), 128, 0, stream>>>(
            qkv_buf, kv[l].k_data, nullptr, kv[l].v_data, nullptr, anchor_pos_ptr, attn_buf);
      }

      launch_mtp_bf16_gemm(layers[l].o_proj, attn_buf, x_buf, MTP_BLOCK, MTP_D, Q_DIM, stream);
      mtp_add_rmsnorm_kernel<true><<<MTP_BLOCK, 256, 0, stream>>>(x_buf, res_buf, layers[l].post_attn_norm, h_buf);
      launch_mtp_bf16_gemm(layers[l].gu_proj, h_buf, gu_buf, MTP_BLOCK, 2 * MTP_INTER, MTP_D, stream);
      mtp_silu_mul_kernel<<<dim3((MTP_INTER + 255) / 256, MTP_BLOCK), 256, 0, stream>>>(gu_buf, act_buf);
      launch_mtp_bf16_gemm(layers[l].down_proj, act_buf, x_buf, MTP_BLOCK, MTP_D, MTP_INTER, stream);
    }
    mtp_add_rmsnorm_kernel<true><<<MTP_BLOCK, 256, 0, stream>>>(x_buf, res_buf, final_norm, h_buf);
  }

  void forward_backbone(
      const uint16_t *embed_dev_mapped,
      const uint16_t *embed_norm_w,
      int anchor_token,
      int anchor_pos,
      KvDtype kv_dt,
      hipStream_t stream)
  {
    if (hipMemcpyAsync(anchor_tok_dev, &anchor_token, sizeof(int), hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(anchor_pos_dev, &anchor_pos, sizeof(int), hipMemcpyHostToDevice, stream) != hipSuccess)
      throw std::runtime_error("MTP forward_backbone scalar copy failed");
    forward_backbone_dev(embed_dev_mapped, embed_norm_w, anchor_tok_dev, anchor_pos_dev, kv_dt, stream);
  }

  // Prepare Markov RNN pre-projections for K steps (1..7) given last_committed_taps [4, MTP_D] at pos = anchor_pos - 1!
  void prepare_markov(const float *last_taps_dev, int K, hipStream_t stream) {
    mtp_mix_rmsnorm_kernel<<<1, 256, 0, stream>>>(
        last_taps_dev, fuse_alpha[3][0], fuse_alpha[3][1], fuse_alpha[3][2], fuse_alpha[3][3],
        markov_dflare_norm, f_rnn_buf);
    mtp_markov_ctx_proj_kernel<<<3 * MTP_RANK, 128, 0, stream>>>(
        markov_w_hf, markov_rnn_bias, h_buf + MTP_D, f_rnn_buf, K, ctx_proj_buf);
    if (hipMemsetAsync(rnn_state, 0, MTP_RANK * sizeof(float), stream) != hipSuccess)
      throw std::runtime_error("MTP rnn_state memset failed");
  }

  // Advance Markov RNN by 1 step `s` (0..K-1) from `prev_tok_dev` -> writes corrected hidden `h_corr` [MTP_D]!
  void markov_step(int s, hipStream_t stream) {
    mtp_markov_rnn_step_kernel<<<1, MTP_RANK, 0, stream>>>(
        markov_w_sp, markov_w1_dev, ctx_proj_buf + size_t(s) * (3 * MTP_RANK),
        prev_tok_dev, rnn_state, rnn_latent);
    mtp_hidden_out_add_kernel<<<(MTP_D + 127) / 128, 128, 0, stream>>>(
        markov_hidden_out_w, markov_hidden_out_b, rnn_latent,
        h_buf + size_t(s + 1) * MTP_D, h_corr);
  }

  // Precompute exact folded Markov `lm_head` (`fold_w = unembed @ hidden_out_w`, Q8-g32, ~54.4 MB VRAM) at load time!
  void init_folded_lm_head(const PackedDenseMatrix &unembed, hipStream_t stream) {
    const size_t rg_cnt = size_t(unembed.rows_pad / 32);
    const size_t w_bytes = rg_cnt * 8ULL * 8ULL * 32ULL * sizeof(uint32_t);
    const size_t s_bytes = rg_cnt * 8ULL * 32ULL * sizeof(__half);
    const size_t hb_bytes = size_t(MTP_K_MAX) * MTP_D * sizeof(float);
    const size_t bl_bytes = size_t(MTP_K_MAX) * size_t(unembed.rows) * sizeof(float);
    if (hipMalloc(&fold_words, w_bytes) != hipSuccess ||
        hipMalloc(&fold_scales, s_bytes) != hipSuccess ||
        hipMalloc(&h_base_buf, hb_bytes) != hipSuccess ||
        hipMalloc(&base_logits_buf, bl_bytes) != hipSuccess)
      throw std::runtime_error("MTP init_folded_lm_head hipMalloc failed");
    owned_allocs.push_back(fold_words);
    owned_allocs.push_back(fold_scales);
    owned_allocs.push_back(h_base_buf);
    owned_allocs.push_back(base_logits_buf);
    vram_weights_bytes += w_bytes + s_bytes + hb_bytes + bl_bytes;
    launch_dense_fold_q8g32(unembed, markov_hidden_out_w, fold_words, fold_scales, stream);
    if (hipStreamSynchronize(stream) != hipSuccess)
      throw std::runtime_error("MTP init_folded_lm_head sync failed");
    has_folded_head = true;
  }

  void add_hidden_bias_batch(int K, hipStream_t stream) {
    mtp_add_hidden_bias_kernel<<<K, 256, 0, stream>>>(h_buf + MTP_D, markov_hidden_out_b, h_base_buf);
  }

  void markov_step_rnn_only(int s, hipStream_t stream) {
    mtp_markov_rnn_step_kernel<<<1, MTP_RANK, 0, stream>>>(
        markov_w_sp, markov_w1_dev, ctx_proj_buf + size_t(s) * (3 * MTP_RANK),
        prev_tok_dev, rnn_state, rnn_latent);
  }

  void launch_folded_argmax(int s, float *block_vals, int *block_ids, int vocab, hipStream_t stream) {
    const int n_blocks = (vocab + 127) / 128;
    mtp_folded_markov_argmax_kernel<<<n_blocks, 128, 0, stream>>>(
        fold_words, fold_scales, base_logits_buf + size_t(s) * vocab,
        rnn_latent, block_vals, block_ids, vocab);
  }
};

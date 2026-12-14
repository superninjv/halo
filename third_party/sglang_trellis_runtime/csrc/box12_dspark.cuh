// SPDX-License-Identifier: Apache-2.0
// Dual-target CUDA (SM80-120) + ROCm HIP (gfx1200/942/950) Native Wave32 3-Layer DSpark / DFlare
// Block-8 MTP Drafter with Folded Q8-g32 Recurrent Markov Head (0 host syncs, Graph-capturable!).
#pragma once

#include "compat.cuh"
#include <cfloat>

constexpr int DSPARK_D = 2304;
constexpr int DSPARK_Q_DIM = 3072;
constexpr int DSPARK_K_DIM = 1024;
constexpr int DSPARK_Q_HEADS = 24;
constexpr int DSPARK_KV_HEADS = 8;
constexpr int DSPARK_HEAD_DIM = 128;
constexpr int DSPARK_INTER = 9216;
constexpr int DSPARK_TAPS = 4;
constexpr int DSPARK_BLOCK = 8;
constexpr int DSPARK_K_MAX = 7;
constexpr int DSPARK_RANK = 256;
constexpr int DSPARK_LOCAL_EXTENT = 1024;
constexpr float DSPARK_ROPE_THETA = 1000000.0f;

__device__ __forceinline__ float dspark_block128_sum(float v) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  v = warp_sum32(v);
  __shared__ float sm[4];
  if (lane == 0) sm[wave] = v;
  __syncthreads();
  return (sm[0] + sm[1]) + (sm[2] + sm[3]);
}

// 1. Fused DFlare 4-tap softmax mix + RMSNorm for P tokens:
// taps: [P, 4, 2304] FP32, alpha: 4 floats (pre-softmaxed), w_bf16: [2304] -> out: [P, 2304] FP32
__global__ __launch_bounds__(256) void dspark_mix_rmsnorm_kernel(
    const float *__restrict__ taps,
    float a0, float a1, float a2, float a3,
    const uint16_t *__restrict__ w_bf16,
    float *__restrict__ out)
{
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const float *t0 = taps + (size_t(tok) * DSPARK_TAPS + 0) * DSPARK_D;
  const float *t1 = taps + (size_t(tok) * DSPARK_TAPS + 1) * DSPARK_D;
  const float *t2 = taps + (size_t(tok) * DSPARK_TAPS + 2) * DSPARK_D;
  const float *t3 = taps + (size_t(tok) * DSPARK_TAPS + 3) * DSPARK_D;

  float z[9];
  float sq = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    float v = a0 * t0[i] + a1 * t1[i] + a2 * t2[i] + a3 * t3[i];
    z[k] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum32(sq);
  __shared__ float sm[8];
  if (lane == 0) sm[wave] = sq;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot += gpu_shfl_down32(tot, 4);
    tot += gpu_shfl_down32(tot, 2);
    tot += gpu_shfl_down32(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(DSPARK_D) + 1e-6f);
  float *dst = out + size_t(tok) * DSPARK_D;
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    dst[i] = z[k] * inv * bf16_to_f32_u16(w_bf16[i]);
  }
}

// 2. Build block-8 initial embeddings: slot 0 = embed_norm(anchor_emb_bf16), slots 1..7 = mask_embed
__global__ __launch_bounds__(256) void dspark_build_block_embeds_kernel(
    const uint16_t *__restrict__ anchor_emb_bf16, // [2304] BF16 (copied once from target embed)
    const uint16_t *__restrict__ embed_norm_w,    // [2304] BF16
    const uint16_t *__restrict__ mask_embed,      // [2304] BF16
    float *__restrict__ out_x)                    // [8, 2304] FP32
{
  const int slot = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  float *dst = out_x + size_t(slot) * DSPARK_D;
  if (slot > 0) {
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
      int i = tid + k * 256;
      dst[i] = bf16_to_f32_u16(mask_embed[i]);
    }
    return;
  }
  float z[9];
  float sq = 0.0f;
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    float v = bf16_to_f32_u16(anchor_emb_bf16[i]);
    z[k] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum32(sq);
  __shared__ float sm[8];
  if (lane == 0) sm[wave] = sq;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot += gpu_shfl_down32(tot, 4);
    tot += gpu_shfl_down32(tot, 2);
    tot += gpu_shfl_down32(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(DSPARK_D) + 1e-6f);
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    dst[i] = z[k] * inv * bf16_to_f32_u16(embed_norm_w[i]);
  }
}

// 3. Fused Add + RMSNorm over M tokens
template <bool ADD_RES>
__global__ __launch_bounds__(256) void dspark_add_rmsnorm_kernel(
    const float *__restrict__ x,
    float *__restrict__ res,
    const uint16_t *__restrict__ w_bf16,
    float *__restrict__ h_out)
{
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const float *xp = x + size_t(tok) * DSPARK_D;
  float *rp = res + size_t(tok) * DSPARK_D;
  float *hp = h_out + size_t(tok) * DSPARK_D;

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
  sq = warp_sum32(sq);
  __shared__ float sm[8];
  if (lane == 0) sm[wave] = sq;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot += gpu_shfl_down32(tot, 4);
    tot += gpu_shfl_down32(tot, 2);
    tot += gpu_shfl_down32(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(DSPARK_D) + 1e-6f);
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    hp[i] = z[k] * inv * bf16_to_f32_u16(w_bf16[i]);
  }
}

// 4. High-bandwidth BF16 GEMM for small M (1..8): reads weights ONCE across all M tokens!
template <int M>
__global__ __launch_bounds__(128) void dspark_bf16_gemm_m_kernel(
    const uint16_t *__restrict__ w, // [N, K] BF16
    const float *__restrict__ x,    // [M, K] FP32
    float *__restrict__ y,          // [M, N] FP32
    int N, int K)
{
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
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
    float v = warp_sum32(acc[m]);
    if (lane == 0) sm[m][wave] = v;
  }
  __syncthreads();
  if (tid < M) {
    y[size_t(tid) * N + r] = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
  }
}

// 5. Dense SiLU(gate) * up over M=8 x 9216
__global__ __launch_bounds__(256) void dspark_silu_mul_kernel(
    const float *__restrict__ gu, // [8, 2 * 9216]
    float *__restrict__ act)      // [8, 9216]
{
  int m = blockIdx.y;
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= DSPARK_INTER) return;
  const float *gm = gu + size_t(m) * (2 * DSPARK_INTER);
  float g = gm[i];
  float u = gm[DSPARK_INTER + i];
  act[size_t(m) * DSPARK_INTER + i] = (g / (1.0f + expf(-g))) * u;
}

// 6. Context KV norm + NeoX FP32 RoPE + BF16 ring write (P committed tokens at start_pos..start_pos+P-1)
template <bool LOCAL>
__global__ __launch_bounds__(128) void dspark_ctx_kv_write_kernel(
    const float *__restrict__ kv_in,        // [P, 2 * 1024]
    const uint16_t *__restrict__ k_norm_w,  // [128]
    const int32_t *__restrict__ start_pos_ptr,
    uint16_t *__restrict__ k_data,          // [cap, 1024] BF16
    uint16_t *__restrict__ v_data,          // [cap, 1024] BF16
    int capacity)
{
  const bool is_v = (blockIdx.x >= DSPARK_KV_HEADS);
  const int h = is_v ? (blockIdx.x - DSPARK_KV_HEADS) : blockIdx.x;
  const int tok = blockIdx.y;
  const int l = threadIdx.x; // 0..127
  const int pos = (*start_pos_ptr) + tok;
  const int extent = LOCAL ? DSPARK_LOCAL_EXTENT : capacity;
  // If a launch spans more than a ring, only its last extent rows may write.
  // Otherwise two CTAs could race for the same slot. RoPE still uses absolute pos.
  if (pos < 0 || tok < int(gridDim.y) - extent) return;
  const int slot = pos < extent ? pos : pos % extent;
  const float *base = kv_in + size_t(tok) * (2 * DSPARK_K_DIM);

  float z;
  if (!is_v) {
    float v = base[h * DSPARK_HEAD_DIM + l];
    float ss = dspark_block128_sum(v * v);
    float inv = rsqrtf(ss / float(DSPARK_HEAD_DIM) + 1e-6f);
    float normed = v * inv * bf16_to_f32_u16(k_norm_w[l]);
    __shared__ float sm_k[DSPARK_HEAD_DIM];
    sm_k[l] = normed;
    __syncthreads();
    int pair_k = (l < 64) ? l : (l - 64);
    float freq = float(pos) * powf(DSPARK_ROPE_THETA, -float(2 * pair_k) / float(DSPARK_HEAD_DIM));
    float c = cosf(freq), s = sinf(freq);
    float x1 = sm_k[pair_k], x2 = sm_k[pair_k + 64];
    z = (l < 64) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
  } else {
    z = base[DSPARK_K_DIM + h * DSPARK_HEAD_DIM + l];
  }

  uint16_t *dst = is_v ? v_data : k_data;
  dst[size_t(slot) * DSPARK_K_DIM + h * DSPARK_HEAD_DIM + l] = f32_to_bf16_u16(z);
}

// 7. Block-8 Q & K head RMSNorm + NeoX FP32 RoPE in-place on [8, 3072 + 2048]
__global__ __launch_bounds__(128) void dspark_block_qk_norm_rope_kernel(
    float *__restrict__ qkv,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const int32_t *__restrict__ anchor_pos_ptr)
{
  const bool is_k = (blockIdx.x >= DSPARK_Q_HEADS);
  const int h = is_k ? (blockIdx.x - DSPARK_Q_HEADS) : blockIdx.x;
  const int slot = blockIdx.y;
  const int l = threadIdx.x;
  const int pos = (*anchor_pos_ptr) + slot;
  constexpr int STRIDE = DSPARK_Q_DIM + 2 * DSPARK_K_DIM;
  float *vec = qkv + size_t(slot) * STRIDE + (is_k ? (DSPARK_Q_DIM + h * DSPARK_HEAD_DIM) : (h * DSPARK_HEAD_DIM));
  const uint16_t *w = is_k ? k_norm_w : q_norm_w;

  float v = vec[l];
  float ss = dspark_block128_sum(v * v);
  float inv = rsqrtf(ss / float(DSPARK_HEAD_DIM) + 1e-6f);
  float normed = v * inv * bf16_to_f32_u16(w[l]);
  __shared__ float sm[DSPARK_HEAD_DIM];
  sm[l] = normed;
  __syncthreads();
  int pair_k = (l < 64) ? l : (l - 64);
  float freq = float(pos) * powf(DSPARK_ROPE_THETA, -float(2 * pair_k) / float(DSPARK_HEAD_DIM));
  float c = cosf(freq), s = sinf(freq);
  float x1 = sm[pair_k], x2 = sm[pair_k + 64];
  vec[l] = (l < 64) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
}

// 8. DFlare GQA 3:1 Bidirectional Block-8 + Context Attention (dim3(8, 8), dim3(128))
template <bool LOCAL>
__global__ __launch_bounds__(128) void dspark_dflare_attn_gqa3_kernel(
    const float *__restrict__ qkv,       // [8, 3072 + 2048]
    const uint16_t *__restrict__ kc,     // [cap, 1024] BF16
    const uint16_t *__restrict__ vc,     // [cap, 1024] BF16
    const int32_t *__restrict__ anchor_pos_ptr,
    float *__restrict__ attn_out,        // [8, 3072]
    int capacity)
{
  constexpr int STRIDE = DSPARK_Q_DIM + 2 * DSPARK_K_DIM;
  const int anchor_pos = *anchor_pos_ptr;
  const int kvh = blockIdx.x;
  const int qslot = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  constexpr float scale_q = 0.08838834764831845f;
  const float *qbase = qkv + size_t(qslot) * STRIDE;
  float4 qv[3];
  float m_w[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
  float l_w[3] = {0.0f, 0.0f, 0.0f};
  float4 ov[3] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

  #pragma unroll
  for (int r = 0; r < 3; ++r) {
    int h = kvh * 3 + r;
    float4 qr = *reinterpret_cast<const float4 *>(qbase + h * DSPARK_HEAD_DIM + lane * 4);
    qv[r] = make_float4(qr.x * scale_q, qr.y * scale_q, qr.z * scale_q, qr.w * scale_q);
  }

  // Read the committed suffix ending just before the anchor, oldest first.
  // At most one wrap per window: keep the variable divisor out of the loop.
  const int extent = LOCAL ? DSPARK_LOCAL_EXTENT : capacity;
  if (extent <= 0) return;
  const int ctx_cnt = anchor_pos < extent ? anchor_pos : extent;
  const int first = anchor_pos - ctx_cnt;
  const int first_slot = first == 0 ? 0 : first % extent;
  for (int j = wave; j < ctx_cnt; j += 4) {
    int slot = first_slot + j;
    if (slot >= extent) slot -= extent;
    size_t kv_off = size_t(slot) * DSPARK_K_DIM + kvh * DSPARK_HEAD_DIM + lane * 4;

    uint2 kw = *reinterpret_cast<const uint2 *>(kc + kv_off);
    float k0 = __uint_as_float(kw.x << 16);
    float k1 = __uint_as_float(kw.x & 0xFFFF0000u);
    float k2 = __uint_as_float(kw.y << 16);
    float k3 = __uint_as_float(kw.y & 0xFFFF0000u);

    uint2 vw = *reinterpret_cast<const uint2 *>(vc + kv_off);
    float v0 = __uint_as_float(vw.x << 16);
    float v1 = __uint_as_float(vw.x & 0xFFFF0000u);
    float v2 = __uint_as_float(vw.y << 16);
    float v3 = __uint_as_float(vw.y & 0xFFFF0000u);

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
      float dot = fmaf(qv[r].x, k0, fmaf(qv[r].y, k1, fmaf(qv[r].z, k2, qv[r].w * k3)));
      float score = warp_sum32(dot);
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

  // Bidirectional block keys (slots 0..7)
  #pragma unroll
  for (int b = wave; b < DSPARK_BLOCK; b += 4) {
    const float *kb = qkv + size_t(b) * STRIDE + DSPARK_Q_DIM + kvh * DSPARK_HEAD_DIM + lane * 4;
    const float *vb = qkv + size_t(b) * STRIDE + DSPARK_Q_DIM + DSPARK_K_DIM + kvh * DSPARK_HEAD_DIM + lane * 4;
    float4 kv = *reinterpret_cast<const float4 *>(kb);
    float4 vv = *reinterpret_cast<const float4 *>(vb);
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
      float dot = fmaf(qv[r].x, kv.x, fmaf(qv[r].y, kv.y, fmaf(qv[r].z, kv.z, qv[r].w * kv.w)));
      float score = warp_sum32(dot);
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

  __shared__ float sm_m[4], sm_l[4], sm_o[4][DSPARK_HEAD_DIM];
  #pragma unroll
  for (int r = 0; r < 3; ++r) {
    int h = kvh * 3 + r;
    if (lane == 0) { sm_m[wave] = m_w[r]; sm_l[wave] = l_w[r]; }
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
    attn_out[size_t(qslot) * DSPARK_Q_DIM + h * DSPARK_HEAD_DIM + tid] = acc * inv_den;
    if (r < 2) __syncthreads();
  }
}

// 9. Markov RNN pre-projection for K steps (1..7): dim3(768), dim3(128)
__global__ __launch_bounds__(128) void dspark_markov_ctx_proj_kernel(
    const uint16_t *__restrict__ w_hf,     // [768, 4608] BF16
    const uint16_t *__restrict__ bias,     // [768] BF16
    const float *__restrict__ draft_h,     // [K, 2304] FP32 (starting at slot 1!)
    const float *__restrict__ f_rnn,       // [2304] FP32
    int K,
    float *__restrict__ ctx_proj)          // [K, 768] FP32
{
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const uint16_t *row_h = w_hf + size_t(r) * (2 * DSPARK_D);
  const uint16_t *row_f = row_h + DSPARK_D;

  float acc_f = 0.0f;
  float acc_h[DSPARK_K_MAX] = {0,0,0,0,0,0,0};

  for (int i = tid * 8; i < DSPARK_D; i += 1024) {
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
      const float *hs = draft_h + size_t(s) * DSPARK_D + i;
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
  __shared__ float sm_h[DSPARK_K_MAX][4];
  float vf = warp_sum32(acc_f);
  if (lane == 0) sm_f[wave] = vf;
  for (int s = 0; s < K; ++s) {
    float vh = warp_sum32(acc_h[s]);
    if (lane == 0) sm_h[s][wave] = vh;
  }
  __syncthreads();
  if (tid == 0) {
    float base = bf16_to_f32_u16(bias[r]) + (sm_f[0] + sm_f[1]) + (sm_f[2] + sm_f[3]);
    for (int s = 0; s < K; ++s)
      ctx_proj[size_t(s) * (3 * DSPARK_RANK) + r] = base + (sm_h[s][0] + sm_h[s][1]) + (sm_h[s][2] + sm_h[s][3]);
  }
}

// 10. Single recurrent Markov RNN step (1 block x 256 threads, <10 us, ZERO host sync!)
__global__ __launch_bounds__(256) void dspark_markov_rnn_step_kernel(
    const uint16_t *__restrict__ w_sp,      // [768, 512] BF16
    const uint16_t *__restrict__ markov_w1, // [vocab, 256] BF16
    const float *__restrict__ ctx_s,        // [768] FP32
    const int32_t *__restrict__ prev_tok_ptr,
    float *__restrict__ state,              // [256] in-place updated
    float *__restrict__ latent_out)         // [256]
{
  const int tid = threadIdx.x; // 0..255
  __shared__ float sp[2 * DSPARK_RANK];
  int tok = *prev_tok_ptr;
  sp[tid] = state[tid];
  sp[DSPARK_RANK + tid] = bf16_to_f32_u16(markov_w1[size_t(tok) * DSPARK_RANK + tid]);
  __syncthreads();

  auto dot_row = [&](int row) -> float {
    const uint16_t *rw = w_sp + size_t(row) * (2 * DSPARK_RANK);
    float acc = ctx_s[row];
    #pragma unroll 8
    for (int k = 0; k < 2 * DSPARK_RANK; k += 8) {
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
  float cand = tanhf(dot_row(DSPARK_RANK + tid));
  float out = tanhf(dot_row(2 * DSPARK_RANK + tid));
  float new_st = gate * sp[tid] + (1.0f - gate) * cand;
  state[tid] = bf16_to_f32_u16(f32_to_bf16_u16(new_st));
  latent_out[tid] = bf16_to_f32_u16(f32_to_bf16_u16(out));
}

// 11. Add hidden_out_b to K draft hiddens and convert to BF16 for batched b5c unembed!
__global__ __launch_bounds__(256) void dspark_add_hidden_bias_bf16_kernel(
    const float *__restrict__ draft_h,         // [K, 2304] FP32 (h_buf + 2304)
    const uint16_t *__restrict__ hidden_out_b, // [2304] BF16
    uint16_t *__restrict__ h_base_bf16)        // [K, 2304] BF16
{
  const int s = blockIdx.x;
  const int tid = threadIdx.x;
  const float *src = draft_h + size_t(s) * DSPARK_D;
  uint16_t *dst = h_base_bf16 + size_t(s) * DSPARK_D;
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    dst[i] = f32_to_bf16_u16(src[i] + bf16_to_f32_u16(hidden_out_b[i]));
  }
}

// 12. Fast Folded Q8-g32 Markov lm_head + Block Argmax (~0.18 ms/step on gfx1200, ~0.04 ms on sm_120!)
__global__ __launch_bounds__(128) void dspark_folded_markov_argmax_kernel(
    const uint32_t *__restrict__ fold_words,   // [rgs, 8, 8, 32] packed int8
    const __half *__restrict__ fold_scales,    // [rgs, 8, 32] fp16
    const float *__restrict__ base_logits_s,   // [vocab] FP32
    const float *__restrict__ latent,          // [256] FP32
    float *__restrict__ block_vals,
    int32_t *__restrict__ block_ids,
    int vocab)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * 4 + wave;
  const int row = rg * 32 + lane;

  float val = -FLT_MAX;
  int32_t idx = vocab;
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
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
        const uint32_t ux = pk ^ 0x80808080u;
        constexpr uint32_t kMagic = 0x4B400000u;
        constexpr float kBias = -12583040.0f;
        a0 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7650u)) + kBias, lv.x, a0);
        a1 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7651u)) + kBias, lv.y, a1);
        a2 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7652u)) + kBias, lv.z, a2);
        a3 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7653u)) + kBias, lv.w, a3);
#else
        a0 = fmaf(float(int8_t(pk & 0xFFu)), lv.x, a0);
        a1 = fmaf(float(int8_t((pk >> 8) & 0xFFu)), lv.y, a1);
        a2 = fmaf(float(int8_t((pk >> 16) & 0xFFu)), lv.z, a2);
        a3 = fmaf(float(int8_t((pk >> 24) & 0xFFu)), lv.w, a3);
#endif
      }
      acc = fmaf((a0 + a1) + (a2 + a3), sc, acc);
    }
    val = acc;
    idx = row;
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = gpu_shfl_down32(val, off);
    int32_t oi = __float_as_int(gpu_shfl_down32(__int_as_float(idx), off));
    if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
  }
  __shared__ float wv[4];
  __shared__ int32_t wi[4];
  if (lane == 0) { wv[wave] = val; wi[wave] = idx; }
  __syncthreads();
  if (tid == 0) {
    float bv = wv[0]; int32_t bi = wi[0];
    for (int k = 1; k < 4; ++k) {
      if (wv[k] > bv || (wv[k] == bv && wi[k] < bi)) { bv = wv[k]; bi = wi[k]; }
    }
    block_vals[blockIdx.x] = bv;
    block_ids[blockIdx.x] = bi;
  }
}

// 12b. Folded Q8-g32 Markov lm_head updating FP32 logits in-place (single non-aliased pointer)
// for lossless temperature / top-p speculative rejection sampling (zero extra VRAM, CUDA + HIP!).
__global__ __launch_bounds__(128) void dspark_folded_markov_logits_kernel(
    const uint32_t *__restrict__ fold_words,   // [rgs, 8, 8, 32] packed int8
    const __half *__restrict__ fold_scales,    // [rgs, 8, 32] fp16
    const float *__restrict__ latent,          // [256] FP32
    float *__restrict__ logits_s,              // [vocab] FP32 in-place base + delta -> capped logits
    float logit_cap,
    int vocab)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * 4 + wave;
  const int row = rg * 32 + lane;
  if (row >= vocab) return;

  float acc = logits_s[row];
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
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
      const uint32_t ux = pk ^ 0x80808080u;
      constexpr uint32_t kMagic = 0x4B400000u;
      constexpr float kBias = -12583040.0f;
      a0 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7650u)) + kBias, lv.x, a0);
      a1 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7651u)) + kBias, lv.y, a1);
      a2 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7652u)) + kBias, lv.z, a2);
      a3 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7653u)) + kBias, lv.w, a3);
#else
      a0 = fmaf(float(int8_t(pk & 0xFFu)), lv.x, a0);
      a1 = fmaf(float(int8_t((pk >> 8) & 0xFFu)), lv.y, a1);
      a2 = fmaf(float(int8_t((pk >> 16) & 0xFFu)), lv.z, a2);
      a3 = fmaf(float(int8_t((pk >> 24) & 0xFFu)), lv.w, a3);
#endif
    }
    acc = fmaf((a0 + a1) + (a2 + a3), sc, acc);
  }
  logits_s[row] = (logit_cap > 0.0f) ? (logit_cap * tanhf(acc / logit_cap)) : acc;
}

// 13. Single-CTA final argmax reduction writing directly to prev_tok_dev AND draft_out[step]!
__global__ __launch_bounds__(256) void dspark_reduce_argmax_kernel(
    const float *__restrict__ block_vals,
    const int32_t *__restrict__ block_ids,
    int n_blocks,
    int32_t *__restrict__ prev_tok_dev,
    int32_t *__restrict__ draft_out_slot)
{
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float bv = -FLT_MAX;
  int32_t bi = 0x7FFFFFFF;
  for (int i = tid; i < n_blocks; i += 256) {
    float v = block_vals[i];
    int32_t id = block_ids[i];
    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float ov = gpu_shfl_down32(bv, off);
    int32_t oi = __float_as_int(gpu_shfl_down32(__int_as_float(bi), off));
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  if (lane == 0) { sm_v[wave] = bv; sm_i[wave] = bi; }
  __syncthreads();
  if (tid == 0) {
    float gv = sm_v[0]; int32_t gi = sm_i[0];
    for (int w = 1; w < 8; ++w) {
      if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] < gi)) { gv = sm_v[w]; gi = sm_i[w]; }
    }
    *prev_tok_dev = gi;
    *draft_out_slot = gi;
  }
}

// 14. Single-launch batched 48x4 3-tap conv history rollback (replaces 192 per-visit Python copies!)
__global__ __launch_bounds__(256) void dspark_conv_rollback_kernel(
    const uint64_t *__restrict__ dst_ptrs, // [N_HISTS] -> [3, C] float32
    const uint64_t *__restrict__ src_ptrs, // [N_HISTS] -> [B+3, C] float32
    const int32_t *__restrict__ widths,    // [N_HISTS] (1024 or 2304, both multiples of 4)
    int committed)
{
  const int h_idx = blockIdx.x;
  const int tap = blockIdx.y; // 0..2
  const int tid = threadIdx.x;
  const int C = widths[h_idx];
  const int n_f4 = C >> 2;
  float4 *dst = reinterpret_cast<float4 *>(reinterpret_cast<float *>(dst_ptrs[h_idx]) + size_t(tap) * C);
  const float4 *src = reinterpret_cast<const float4 *>(reinterpret_cast<const float *>(src_ptrs[h_idx]) + size_t(committed + tap) * C);
  for (int i = tid; i < n_f4; i += 256)
    dst[i] = src[i];
}

// Saving and restoring the three live taps are the same operation with the
// tables reversed. Neither direction needs the extra verification rows.
extern "C" int box12_dspark_conv_copy_launch(
    const uint64_t *dst_ptrs, const uint64_t *src_ptrs, const int32_t *widths,
    int n_hists, void *stream_ptr)
{
  if (!dst_ptrs || !src_ptrs || !widths || n_hists <= 0) return -1;
  const auto stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(dspark_conv_rollback_kernel, dim3(n_hists, 3), dim3(256), 0, stream,
             dst_ptrs, src_ptrs, widths, 0);
  return int(gpuGetLastError());
}

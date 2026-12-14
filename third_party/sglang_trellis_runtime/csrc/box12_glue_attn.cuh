// SPDX-License-Identifier: Apache-2.0
// Dual-target CUDA + HIP fused Glue, Direct Sliding-Ring GQA-3 Attention, and Native Wave32
// `glob8_k4_v3_pk8` TurboQuant Global Attention + Store kernels (zero host sync, Graph-capturable).
#pragma once

#include "compat.cuh"

// Canonical odd-symmetric Lloyd-Max constants matching `heal/turboquant_kv.py:get_lloyd_max` bit-for-bit.
__device__ __constant__ float kK4Centers[16] = {
    -2.732589654f, -2.069017320f, -1.618046481f, -1.256231287f,
    -0.942340534f, -0.656759179f, -0.388048337f, -0.128395043f,
     0.128395043f,  0.388048337f,  0.656759179f,  0.942340534f,
     1.256231287f,  1.618046481f,  2.069017320f,  2.732589654f
};
__device__ __constant__ float kK4Bounds[15] = {
    -2.400803487f, -1.843531901f, -1.437138884f, -1.099285911f,
    -0.799549856f, -0.522403758f, -0.258221690f,  0.000000000f,
     0.258221690f,  0.522403758f,  0.799549856f,  1.099285911f,
     1.437138884f,  1.843531901f,  2.400803487f
};
__device__ __constant__ float kV3Centers[8] = {
    -2.151945705f, -1.343909279f, -0.756005281f, -0.245094179f,
     0.245094179f,  0.756005281f,  1.343909279f,  2.151945705f
};
__device__ __constant__ float kV3Bounds[7] = {
    -1.747927492f, -1.049957280f, -0.500549730f,  0.000000000f,
     0.500549730f,  1.049957280f,  1.747927492f
};

__device__ __forceinline__ float fast_exp2f(float x) {
#if defined(__CUDA_ARCH__)
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

// ============================================================================
// 1. Fused RMSNorm (BF16 or F32 input -> BF16 output)
// ============================================================================

template <bool IN_F32>
__global__ __launch_bounds__(256) void rmsnorm_kernel(
    const void *__restrict__ x_ptr,
    const uint16_t *__restrict__ w_bf16, // nullptr for unweighted
    uint16_t *__restrict__ out_bf16,
    int H, float eps)
{
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float sq = 0.0f;
  if constexpr (IN_F32) {
    const float *xb = reinterpret_cast<const float *>(x_ptr) + size_t(b) * H;
    for (int i = tid; i < H; i += 256) { float v = xb[i]; sq = fmaf(v, v, sq); }
  } else {
    const uint16_t *xb = reinterpret_cast<const uint16_t *>(x_ptr) + size_t(b) * H;
    for (int i = tid; i < H; i += 256) { float v = bf16_to_f32_u16(xb[i]); sq = fmaf(v, v, sq); }
  }

  sq = warp_sum32(sq);
  __shared__ float s_w[8];
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_w[lane] : 0.0f;
    tot = warp_sum32(tot);
    if (lane == 0) s_w[0] = rsqrtf(tot / float(H) + eps);
  }
  __syncthreads();
  const float inv = s_w[0];

  uint16_t *ob = out_bf16 + size_t(b) * H;
  if constexpr (IN_F32) {
    const float *xb = reinterpret_cast<const float *>(x_ptr) + size_t(b) * H;
    for (int i = tid; i < H; i += 256) {
      float w = w_bf16 ? bf16_to_f32_u16(w_bf16[i]) : 1.0f;
      ob[i] = f32_to_bf16_u16(xb[i] * inv * w);
    }
  } else {
    const uint16_t *xb = reinterpret_cast<const uint16_t *>(x_ptr) + size_t(b) * H;
    for (int i = tid; i < H; i += 256) {
      float w = w_bf16 ? bf16_to_f32_u16(w_bf16[i]) : 1.0f;
      ob[i] = f32_to_bf16_u16(bf16_to_f32_u16(xb[i]) * inv * w);
    }
  }
}

// ============================================================================
// 2. Single-Pass Vectorized Algebraic DepthMix (+ Optional RMSNorm), Q in {1,3,4}
// ============================================================================
// H = 2304 = 288 * 8: 9 warps (288 threads), each thread owns 8 contiguous dims (1 uint4 BF16
// or 2 float4 FP32 loads), keeps all S <= 6 sources in registers -> 1 DRAM pass & 1 barrier!

template <int Q>
__global__ __launch_bounds__(288) void depth_mix_kernel(
    PtrList8 bf16_srcs,                  // S_bf16 sources, each [B, H=2304] bf16
    const float *__restrict__ last_f32,  // optional extra FP32 source [B, H=2304]
    const float *__restrict__ queries,   // [Q, H=2304] f32
    const uint16_t *__restrict__ norm_w0,// if non-null, fuse RMSNorm -> out_bf16!
    const uint16_t *__restrict__ norm_w1,
    const uint16_t *__restrict__ norm_w2,
    float *__restrict__ out_f32,         // [Q, B, H] f32 (when norm_w0 == nullptr)
    uint16_t *__restrict__ out_bf16,     // [Q, B, H] bf16 (when norm_w0 != nullptr)
    int B, int H, float eps)
{
  const int b = blockIdx.x;
  const int tid = threadIdx.x; // 0..287
  const int warp = tid >> 5;   // 0..8
  const int lane = tid & 31;
  const int S_bf = bf16_srcs.count;
  const int S = S_bf + (last_f32 != nullptr ? 1 : 0);
  const int base_i = tid * 8;

  // Load all Q query vectors (8 floats each) once into registers.
  float qv[Q][8];
  #pragma unroll
  for (int q = 0; q < Q; ++q) {
    const float4 *qf4 = reinterpret_cast<const float4 *>(queries + size_t(q) * H + base_i);
    float4 a = qf4[0], c = qf4[1];
    qv[q][0] = a.x; qv[q][1] = a.y; qv[q][2] = a.z; qv[q][3] = a.w;
    qv[q][4] = c.x; qv[q][5] = c.y; qv[q][6] = c.z; qv[q][7] = c.w;
  }

  // Two-pass L1-cached source scan (<= 27 KB fits 100% in SM120 L1): avoids dynamic sv[6][8]
  // local-memory stack spills (0 LDL/STL) while keeping exact algebraic accumulation order.
  __shared__ float s_wsq[9][6];
  __shared__ float s_wdp[9][Q][6];
  __shared__ float s_alpha[Q][6];
  __shared__ float s_inv_rms[6];
  __shared__ float s_sc[6];

  auto load_src = [&](int s, float v[8]) {
    if (s == S_bf && last_f32 != nullptr) {
      const float4 *sf4 = reinterpret_cast<const float4 *>(last_f32 + size_t(b) * H + base_i);
      float4 a = sf4[0], c = sf4[1];
      v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
      v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
    } else {
      uint4 v4 = reinterpret_cast<const uint4 *>(bf16_srcs.p[s] + size_t(b) * H + base_i)[0];
      v[0] = __uint_as_float(v4.x << 16); v[1] = __uint_as_float(v4.x & 0xFFFF0000u);
      v[2] = __uint_as_float(v4.y << 16); v[3] = __uint_as_float(v4.y & 0xFFFF0000u);
      v[4] = __uint_as_float(v4.z << 16); v[5] = __uint_as_float(v4.z & 0xFFFF0000u);
      v[6] = __uint_as_float(v4.w << 16); v[7] = __uint_as_float(v4.w & 0xFFFF0000u);
    }
  };

  for (int s = 0; s < S; ++s) {
    float v[8];
    load_src(s, v);

    float sq = 0.0f;
    float dp[Q];
    #pragma unroll
    for (int q = 0; q < Q; ++q) dp[q] = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      sq = fmaf(v[j], v[j], sq);
      #pragma unroll
      for (int q = 0; q < Q; ++q)
        dp[q] = fmaf(qv[q][j], v[j], dp[q]);
    }
    sq = warp_sum32(sq);
    if (lane == 0) s_wsq[warp][s] = sq;
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float dqv = warp_sum32(dp[q]);
      if (lane == 0) s_wdp[warp][q][s] = dqv;
    }
  }
  __syncthreads();

  if (tid == 0) {
    const float inv_sqrt_h = rsqrtf(float(H));
    for (int s = 0; s < S; ++s) {
      float tot_sq = 0.0f;
      #pragma unroll
      for (int w = 0; w < 9; ++w) tot_sq += s_wsq[w][s];
      s_inv_rms[s] = rsqrtf(tot_sq / float(H) + eps);
    }
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float m = -1e38f;
      for (int s = 0; s < S; ++s) {
        float tot_dp = 0.0f;
        #pragma unroll
        for (int w = 0; w < 9; ++w) tot_dp += s_wdp[w][q][s];
        float scv = tot_dp * s_inv_rms[s] * inv_sqrt_h;
        s_sc[s] = scv;
        if (scv > m) m = scv;
      }
      float l = 0.0f;
      for (int s = 0; s < S; ++s) {
        float e = expf(s_sc[s] - m);
        s_sc[s] = e;
        l += e;
      }
      float inv_l = 1.0f / l;
      for (int s = 0; s < S; ++s)
        s_alpha[q][s] = (s_sc[s] * inv_l) * s_inv_rms[s];
    }
  }
  __syncthreads();

  // Combine directly from L1-warm sources (0 LDL/STL stack frames!).
  if (norm_w0 == nullptr) {
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float y[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) y[j] = 0.0f;
      for (int s = 0; s < S; ++s) {
        float v[8];
        load_src(s, v);
        float a = s_alpha[q][s];
        #pragma unroll
        for (int j = 0; j < 8; ++j) y[j] = fmaf(a, v[j], y[j]);
      }
      float4 *dst4 = reinterpret_cast<float4 *>(out_f32 + (size_t(q) * B + b) * H + base_i);
      dst4[0] = make_float4(y[0], y[1], y[2], y[3]);
      dst4[1] = make_float4(y[4], y[5], y[6], y[7]);
    }
  } else {
    float y_reg[Q][8];
    __shared__ float s_ysq[9][Q];
    __shared__ float s_yinv[Q];

    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) y_reg[q][j] = 0.0f;
    }
    for (int s = 0; s < S; ++s) {
      float v[8];
      load_src(s, v);
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float a = s_alpha[q][s];
        #pragma unroll
        for (int j = 0; j < 8; ++j) y_reg[q][j] = fmaf(a, v[j], y_reg[q][j]);
      }
    }
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float sq = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sq = fmaf(y_reg[q][j], y_reg[q][j], sq);
      sq = warp_sum32(sq);
      if (lane == 0) s_ysq[warp][q] = sq;
    }
    __syncthreads();

    if (warp == 0 && lane < Q) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 9; ++w) tot += s_ysq[w][lane];
      s_yinv[lane] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();

    const uint16_t *nws[3] = {norm_w0, norm_w1 ? norm_w1 : norm_w0, norm_w2 ? norm_w2 : norm_w0};
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      const uint16_t *nw = (q < 3) ? nws[q] : norm_w0;
      uint4 w4 = reinterpret_cast<const uint4 *>(nw + base_i)[0];
      float inv = s_yinv[q];
      uint16_t ob[8];
      ob[0] = f32_to_bf16_u16(y_reg[q][0] * inv * __uint_as_float(w4.x << 16));
      ob[1] = f32_to_bf16_u16(y_reg[q][1] * inv * __uint_as_float(w4.x & 0xFFFF0000u));
      ob[2] = f32_to_bf16_u16(y_reg[q][2] * inv * __uint_as_float(w4.y << 16));
      ob[3] = f32_to_bf16_u16(y_reg[q][3] * inv * __uint_as_float(w4.y & 0xFFFF0000u));
      ob[4] = f32_to_bf16_u16(y_reg[q][4] * inv * __uint_as_float(w4.z << 16));
      ob[5] = f32_to_bf16_u16(y_reg[q][5] * inv * __uint_as_float(w4.z & 0xFFFF0000u));
      ob[6] = f32_to_bf16_u16(y_reg[q][6] * inv * __uint_as_float(w4.w << 16));
      ob[7] = f32_to_bf16_u16(y_reg[q][7] * inv * __uint_as_float(w4.w & 0xFFFF0000u));
      uint4 out4;
      out4.x = uint32_t(ob[0]) | (uint32_t(ob[1]) << 16);
      out4.y = uint32_t(ob[2]) | (uint32_t(ob[3]) << 16);
      out4.z = uint32_t(ob[4]) | (uint32_t(ob[5]) << 16);
      out4.w = uint32_t(ob[6]) | (uint32_t(ob[7]) << 16);
      reinterpret_cast<uint4 *>(out_bf16 + (size_t(q) * B + b) * H + base_i)[0] = out4;
    }
  }
}

// ============================================================================
// 3. Fused MessageGate (RMSNorm-Cat + Down[64,4608] + Fused Forget/Gain/Mix)
// ============================================================================

__global__ __launch_bounds__(288) void mg_norm_cat_kernel(
    const float *__restrict__ x_f32,     // [B, H=2304]
    const float *__restrict__ msg_f32,   // [B, H=2304]
    uint16_t *__restrict__ cat_bf16,     // [B, 2*H]
    int H, float eps)
{
  const int b = blockIdx.x;
  const int tid = threadIdx.x; // 0..287 (9 warps x 8 dims = 2304!)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_i = tid * 8;
  const float4 *x4 = reinterpret_cast<const float4 *>(x_f32 + size_t(b) * H + base_i);
  const float4 *m4 = reinterpret_cast<const float4 *>(msg_f32 + size_t(b) * H + base_i);
  float4 xa = x4[0], xb = x4[1];
  float4 ma = m4[0], mb = m4[1];

  float sqx = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, fmaf(xa.z, xa.z, fmaf(xa.w, xa.w,
              fmaf(xb.x, xb.x, fmaf(xb.y, xb.y, fmaf(xb.z, xb.z, xb.w * xb.w)))))));
  float sqm = fmaf(ma.x, ma.x, fmaf(ma.y, ma.y, fmaf(ma.z, ma.z, fmaf(ma.w, ma.w,
              fmaf(mb.x, mb.x, fmaf(mb.y, mb.y, fmaf(mb.z, mb.z, mb.w * mb.w)))))));
  sqx = warp_sum32(sqx);
  sqm = warp_sum32(sqm);
  __shared__ float s_x[9], s_m[9];
  if (lane == 0) { s_x[warp] = sqx; s_m[warp] = sqm; }
  __syncthreads();
  if (tid == 0) {
    float tx = 0.0f, tm = 0.0f;
    #pragma unroll
    for (int w = 0; w < 9; ++w) { tx += s_x[w]; tm += s_m[w]; }
    s_x[0] = rsqrtf(tx / float(H) + eps);
    s_m[0] = rsqrtf(tm / float(H) + eps);
  }
  __syncthreads();
  const float ix = s_x[0], im = s_m[0];
  uint16_t *cb = cat_bf16 + size_t(b) * (2 * H);
  uint4 ox, om;
  ox.x = uint32_t(f32_to_bf16_u16(xa.x * ix)) | (uint32_t(f32_to_bf16_u16(xa.y * ix)) << 16);
  ox.y = uint32_t(f32_to_bf16_u16(xa.z * ix)) | (uint32_t(f32_to_bf16_u16(xa.w * ix)) << 16);
  ox.z = uint32_t(f32_to_bf16_u16(xb.x * ix)) | (uint32_t(f32_to_bf16_u16(xb.y * ix)) << 16);
  ox.w = uint32_t(f32_to_bf16_u16(xb.z * ix)) | (uint32_t(f32_to_bf16_u16(xb.w * ix)) << 16);
  om.x = uint32_t(f32_to_bf16_u16(ma.x * im)) | (uint32_t(f32_to_bf16_u16(ma.y * im)) << 16);
  om.y = uint32_t(f32_to_bf16_u16(ma.z * im)) | (uint32_t(f32_to_bf16_u16(ma.w * im)) << 16);
  om.z = uint32_t(f32_to_bf16_u16(mb.x * im)) | (uint32_t(f32_to_bf16_u16(mb.y * im)) << 16);
  om.w = uint32_t(f32_to_bf16_u16(mb.z * im)) | (uint32_t(f32_to_bf16_u16(mb.w * im)) << 16);
  reinterpret_cast<uint4 *>(cb + base_i)[0] = ox;
  reinterpret_cast<uint4 *>(cb + H + base_i)[0] = om;
}

template <int TILE_B = 1>
__global__ __launch_bounds__(128) void mg_down_kernel(
    const uint16_t *__restrict__ cat_bf16, // [B, 4608]
    const uint16_t *__restrict__ w_dn,     // [64, 4608]
    uint16_t *__restrict__ lr_bf16,        // [B, 64]
    int B, int K)                          // K = 4608
{
  const int b0 = blockIdx.y * TILE_B;
  const int nb = (b0 + TILE_B <= B) ? TILE_B : (B - b0);
  const int tid = threadIdx.x; // 0..127 (4 warps cooperate on 1 row)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = blockIdx.x;
  if (r >= 64 || nb <= 0) return;

  const uint4 *w4 = reinterpret_cast<const uint4 *>(w_dn + size_t(r) * K);
  const int n_u4 = K >> 3;
  const uint4 *x4_base = reinterpret_cast<const uint4 *>(cat_bf16 + size_t(b0) * K);
  float acc[TILE_B];
  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) acc[tb] = 0.0f;

  // Load each w_dn uint4 once and reuse across TILE_B tokens (cuts redundant weight reads by TILE_B).
  for (int i = tid; i < n_u4; i += 128) {
    uint4 wv = w4[i];
    float w0 = __uint_as_float(wv.x << 16);
    float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
    float w2 = __uint_as_float(wv.y << 16);
    float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
    float w4f = __uint_as_float(wv.z << 16);
    float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
    float w6 = __uint_as_float(wv.w << 16);
    float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
    #pragma unroll
    for (int tb = 0; tb < TILE_B; ++tb) {
      if (tb < nb) {
        uint4 xv = x4_base[size_t(tb) * n_u4 + i];
        float a = acc[tb];
        a = fmaf(__uint_as_float(xv.x << 16),         w0,  a);
        a = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), w1,  a);
        a = fmaf(__uint_as_float(xv.y << 16),         w2,  a);
        a = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), w3,  a);
        a = fmaf(__uint_as_float(xv.z << 16),         w4f, a);
        a = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), w5,  a);
        a = fmaf(__uint_as_float(xv.w << 16),         w6,  a);
        a = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), w7,  a);
        acc[tb] = a;
      }
    }
  }
  __shared__ float s_w[TILE_B][4];
  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) {
    if (tb < nb) {
      float sum = warp_sum32(acc[tb]);
      if (lane == 0) s_w[tb][warp] = sum;
    }
  }
  __syncthreads();
  if (tid < nb)
    lr_bf16[(b0 + tid) * 64 + r] = f32_to_bf16_u16((s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3]));
}

template <int TILE_B = 1>
__global__ __launch_bounds__(128) void mg_apply_kernel(
    const uint16_t *__restrict__ lr_bf16,  // [B, 64]
    const uint16_t *__restrict__ w_fg,     // [H, 64]
    const uint16_t *__restrict__ w_gg,     // [H, 64]
    const float *__restrict__ x_f32,       // [B, H]
    const float *__restrict__ msg_f32,     // [B, H]
    float *__restrict__ out_f32,           // [B, H]
    int B, int H)
{
  const int b0 = blockIdx.y * TILE_B;
  const int nb = (b0 + TILE_B <= B) ? TILE_B : (B - b0);
  const int tid = threadIdx.x;
  if (nb <= 0) return;

  __shared__ float s_lr[TILE_B][64];
  const int total_lr = nb * 64;
  for (int idx = tid; idx < total_lr; idx += 128) {
    int tb = idx >> 6;
    int k = idx & 63;
    s_lr[tb][k] = bf16_to_f32_u16(lr_bf16[(b0 + tb) * 64 + k]);
  }
  __syncthreads();

  // 4 threads per output row h -> 32 rows per 128-thread CTA; reuse w_fg/w_gg across TILE_B tokens.
  const int sub = tid & 3;
  const int row_local = tid >> 2;
  const int h = blockIdx.x * 32 + row_local;
  if (h >= H) return;

  const int k0 = sub * 16;
  const uint4 *fg4 = reinterpret_cast<const uint4 *>(w_fg + size_t(h) * 64 + k0);
  const uint4 *gg4 = reinterpret_cast<const uint4 *>(w_gg + size_t(h) * 64 + k0);

  float fg_dot[TILE_B], gg_dot[TILE_B];
  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) { fg_dot[tb] = 0.0f; gg_dot[tb] = 0.0f; }

  #pragma unroll
  for (int seg = 0; seg < 2; ++seg) {
    uint4 fv = fg4[seg], gv = gg4[seg];
    float f0 = __uint_as_float(fv.x << 16), f1 = __uint_as_float(fv.x & 0xFFFF0000u);
    float f2 = __uint_as_float(fv.y << 16), f3 = __uint_as_float(fv.y & 0xFFFF0000u);
    float f4 = __uint_as_float(fv.z << 16), f5 = __uint_as_float(fv.z & 0xFFFF0000u);
    float f6 = __uint_as_float(fv.w << 16), f7 = __uint_as_float(fv.w & 0xFFFF0000u);
    float g0 = __uint_as_float(gv.x << 16), g1 = __uint_as_float(gv.x & 0xFFFF0000u);
    float g2 = __uint_as_float(gv.y << 16), g3 = __uint_as_float(gv.y & 0xFFFF0000u);
    float g4 = __uint_as_float(gv.z << 16), g5 = __uint_as_float(gv.z & 0xFFFF0000u);
    float g6 = __uint_as_float(gv.w << 16), g7 = __uint_as_float(gv.w & 0xFFFF0000u);
    const int loff = k0 + seg * 8;
    #pragma unroll
    for (int tb = 0; tb < TILE_B; ++tb) {
      if (tb < nb) {
        const float *lp = s_lr[tb] + loff;
        float fd = fg_dot[tb], gd = gg_dot[tb];
        fd = fmaf(f0, lp[0], fd); fd = fmaf(f1, lp[1], fd);
        fd = fmaf(f2, lp[2], fd); fd = fmaf(f3, lp[3], fd);
        fd = fmaf(f4, lp[4], fd); fd = fmaf(f5, lp[5], fd);
        fd = fmaf(f6, lp[6], fd); fd = fmaf(f7, lp[7], fd);
        gd = fmaf(g0, lp[0], gd); gd = fmaf(g1, lp[1], gd);
        gd = fmaf(g2, lp[2], gd); gd = fmaf(g3, lp[3], gd);
        gd = fmaf(g4, lp[4], gd); gd = fmaf(g5, lp[5], gd);
        gd = fmaf(g6, lp[6], gd); gd = fmaf(g7, lp[7], gd);
        fg_dot[tb] = fd;
        gg_dot[tb] = gd;
      }
    }
  }

  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) {
    if (tb < nb) {
      float fd = fg_dot[tb], gd = gg_dot[tb];
      fd += gpu_shfl_xor32(fd, 1);
      fd += gpu_shfl_xor32(fd, 2);
      gd += gpu_shfl_xor32(gd, 1);
      gd += gpu_shfl_xor32(gd, 2);
      if (sub == 0) {
        size_t off = size_t(b0 + tb) * H + h;
        float fg = tanhf(fd);
        float gg = tanhf(gd);
        out_f32[off] = (1.0f - fg) * x_f32[off] + gg * msg_f32[off];
      }
    }
  }
}

// Batched 1-to-3 controller MessageGate descriptor (runs Q/K/V controllers in ONE launch!).
struct MG3Ptrs {
  const float *x_f32[3];
  const float *msg_f32[3];
  const uint16_t *w_dn[3];
  const uint16_t *w_fg[3];
  const uint16_t *w_gg[3];
  const uint16_t *norm_w[3];
  uint16_t *out_bf16[3];
  int count; // 1 or 3
};

__global__ __launch_bounds__(288) void mg_norm_cat_batched3_kernel(
    MG3Ptrs desc,
    uint16_t *__restrict__ cat_base, // [count, B, 2*H]
    int B, int H, float eps)
{
  const int b = blockIdx.x;
  const int ci = blockIdx.y;
  if (ci >= desc.count) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_i = tid * 8;
  const float4 *x4 = reinterpret_cast<const float4 *>(desc.x_f32[ci] + size_t(b) * H + base_i);
  const float4 *m4 = reinterpret_cast<const float4 *>(desc.msg_f32[ci] + size_t(b) * H + base_i);
  float4 xa = x4[0], xb = x4[1];
  float4 ma = m4[0], mb = m4[1];

  float sqx = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, fmaf(xa.z, xa.z, fmaf(xa.w, xa.w,
              fmaf(xb.x, xb.x, fmaf(xb.y, xb.y, fmaf(xb.z, xb.z, xb.w * xb.w)))))));
  float sqm = fmaf(ma.x, ma.x, fmaf(ma.y, ma.y, fmaf(ma.z, ma.z, fmaf(ma.w, ma.w,
              fmaf(mb.x, mb.x, fmaf(mb.y, mb.y, fmaf(mb.z, mb.z, mb.w * mb.w)))))));
  sqx = warp_sum32(sqx);
  sqm = warp_sum32(sqm);
  __shared__ float s_x[9], s_m[9];
  if (lane == 0) { s_x[warp] = sqx; s_m[warp] = sqm; }
  __syncthreads();
  if (tid == 0) {
    float tx = 0.0f, tm = 0.0f;
    #pragma unroll
    for (int w = 0; w < 9; ++w) { tx += s_x[w]; tm += s_m[w]; }
    s_x[0] = rsqrtf(tx / float(H) + eps);
    s_m[0] = rsqrtf(tm / float(H) + eps);
  }
  __syncthreads();
  const float ix = s_x[0], im = s_m[0];
  uint16_t *cb = cat_base + (size_t(ci) * B + b) * (2 * H);
  uint4 ox, om;
  ox.x = uint32_t(f32_to_bf16_u16(xa.x * ix)) | (uint32_t(f32_to_bf16_u16(xa.y * ix)) << 16);
  ox.y = uint32_t(f32_to_bf16_u16(xa.z * ix)) | (uint32_t(f32_to_bf16_u16(xa.w * ix)) << 16);
  ox.z = uint32_t(f32_to_bf16_u16(xb.x * ix)) | (uint32_t(f32_to_bf16_u16(xb.y * ix)) << 16);
  ox.w = uint32_t(f32_to_bf16_u16(xb.z * ix)) | (uint32_t(f32_to_bf16_u16(xb.w * ix)) << 16);
  om.x = uint32_t(f32_to_bf16_u16(ma.x * im)) | (uint32_t(f32_to_bf16_u16(ma.y * im)) << 16);
  om.y = uint32_t(f32_to_bf16_u16(ma.z * im)) | (uint32_t(f32_to_bf16_u16(ma.w * im)) << 16);
  om.z = uint32_t(f32_to_bf16_u16(mb.x * im)) | (uint32_t(f32_to_bf16_u16(mb.y * im)) << 16);
  om.w = uint32_t(f32_to_bf16_u16(mb.z * im)) | (uint32_t(f32_to_bf16_u16(mb.w * im)) << 16);
  reinterpret_cast<uint4 *>(cb + base_i)[0] = ox;
  reinterpret_cast<uint4 *>(cb + H + base_i)[0] = om;
}

template <int TILE_B = 1>
__global__ __launch_bounds__(128) void mg_down_batched3_kernel(
    MG3Ptrs desc,
    const uint16_t *__restrict__ cat_base, // [count, B, 4608]
    uint16_t *__restrict__ lr_base,        // [count, B, 64]
    int B, int K)
{
  const int ci = blockIdx.z;
  const int b0 = blockIdx.y * TILE_B;
  const int nb = (b0 + TILE_B <= B) ? TILE_B : (B - b0);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = blockIdx.x;
  if (ci >= desc.count || r >= 64 || nb <= 0) return;

  const uint4 *w4 = reinterpret_cast<const uint4 *>(desc.w_dn[ci] + size_t(r) * K);
  const int n_u4 = K >> 3;
  const uint4 *x4_base = reinterpret_cast<const uint4 *>(cat_base + (size_t(ci) * B + b0) * K);
  float acc[TILE_B];
  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) acc[tb] = 0.0f;

  for (int i = tid; i < n_u4; i += 128) {
    uint4 wv = w4[i];
    float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xFFFF0000u);
    float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xFFFF0000u);
    float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xFFFF0000u);
    float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xFFFF0000u);
    #pragma unroll
    for (int tb = 0; tb < TILE_B; ++tb) {
      if (tb < nb) {
        uint4 xv = x4_base[size_t(tb) * n_u4 + i];
        float a = acc[tb];
        a = fmaf(__uint_as_float(xv.x << 16), w0, a);
        a = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), w1, a);
        a = fmaf(__uint_as_float(xv.y << 16), w2, a);
        a = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), w3, a);
        a = fmaf(__uint_as_float(xv.z << 16), w4f, a);
        a = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), w5, a);
        a = fmaf(__uint_as_float(xv.w << 16), w6, a);
        a = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), w7, a);
        acc[tb] = a;
      }
    }
  }
  __shared__ float s_w[TILE_B][4];
  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) {
    if (tb < nb) {
      float sum = warp_sum32(acc[tb]);
      if (lane == 0) s_w[tb][warp] = sum;
    }
  }
  __syncthreads();
  if (tid < nb)
    lr_base[(size_t(ci) * B + b0 + tid) * 64 + r] = f32_to_bf16_u16((s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3]));
}

template <int TILE_B = 1>
__global__ __launch_bounds__(128) void mg_apply_batched3_kernel(
    MG3Ptrs desc,
    const uint16_t *__restrict__ lr_base, // [count, B, 64]
    float *__restrict__ out_f32_base,     // [count, B, H]
    int B, int H)
{
  const int ci = blockIdx.z;
  const int b0 = blockIdx.y * TILE_B;
  const int nb = (b0 + TILE_B <= B) ? TILE_B : (B - b0);
  const int tid = threadIdx.x;
  if (ci >= desc.count || nb <= 0) return;

  __shared__ float s_lr[TILE_B][64];
  const int total_lr = nb * 64;
  const uint16_t *lr_ci = lr_base + size_t(ci) * B * 64;
  for (int idx = tid; idx < total_lr; idx += 128) {
    int tb = idx >> 6;
    int k = idx & 63;
    s_lr[tb][k] = bf16_to_f32_u16(lr_ci[(b0 + tb) * 64 + k]);
  }
  __syncthreads();

  const int sub = tid & 3;
  const int row_local = tid >> 2;
  const int h = blockIdx.x * 32 + row_local;
  if (h >= H) return;

  const int k0 = sub * 16;
  const uint4 *fg4 = reinterpret_cast<const uint4 *>(desc.w_fg[ci] + size_t(h) * 64 + k0);
  const uint4 *gg4 = reinterpret_cast<const uint4 *>(desc.w_gg[ci] + size_t(h) * 64 + k0);
  const float *x_f32 = desc.x_f32[ci];
  const float *msg_f32 = desc.msg_f32[ci];
  float *out_f32 = out_f32_base + size_t(ci) * B * H;

  float fg_dot[TILE_B], gg_dot[TILE_B];
  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) { fg_dot[tb] = 0.0f; gg_dot[tb] = 0.0f; }

  #pragma unroll
  for (int seg = 0; seg < 2; ++seg) {
    uint4 fv = fg4[seg], gv = gg4[seg];
    float f0 = __uint_as_float(fv.x << 16), f1 = __uint_as_float(fv.x & 0xFFFF0000u);
    float f2 = __uint_as_float(fv.y << 16), f3 = __uint_as_float(fv.y & 0xFFFF0000u);
    float f4 = __uint_as_float(fv.z << 16), f5 = __uint_as_float(fv.z & 0xFFFF0000u);
    float f6 = __uint_as_float(fv.w << 16), f7 = __uint_as_float(fv.w & 0xFFFF0000u);
    float g0 = __uint_as_float(gv.x << 16), g1 = __uint_as_float(gv.x & 0xFFFF0000u);
    float g2 = __uint_as_float(gv.y << 16), g3 = __uint_as_float(gv.y & 0xFFFF0000u);
    float g4 = __uint_as_float(gv.z << 16), g5 = __uint_as_float(gv.z & 0xFFFF0000u);
    float g6 = __uint_as_float(gv.w << 16), g7 = __uint_as_float(gv.w & 0xFFFF0000u);
    const int loff = k0 + seg * 8;
    #pragma unroll
    for (int tb = 0; tb < TILE_B; ++tb) {
      if (tb < nb) {
        const float *lp = s_lr[tb] + loff;
        float fd = fg_dot[tb], gd = gg_dot[tb];
        fd = fmaf(f0, lp[0], fd); fd = fmaf(f1, lp[1], fd);
        fd = fmaf(f2, lp[2], fd); fd = fmaf(f3, lp[3], fd);
        fd = fmaf(f4, lp[4], fd); fd = fmaf(f5, lp[5], fd);
        fd = fmaf(f6, lp[6], fd); fd = fmaf(f7, lp[7], fd);
        gd = fmaf(g0, lp[0], gd); gd = fmaf(g1, lp[1], gd);
        gd = fmaf(g2, lp[2], gd); gd = fmaf(g3, lp[3], gd);
        gd = fmaf(g4, lp[4], gd); gd = fmaf(g5, lp[5], gd);
        gd = fmaf(g6, lp[6], gd); gd = fmaf(g7, lp[7], gd);
        fg_dot[tb] = fd;
        gg_dot[tb] = gd;
      }
    }
  }

  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) {
    if (tb < nb) {
      float fd = fg_dot[tb], gd = gg_dot[tb];
      fd += gpu_shfl_xor32(fd, 1);
      fd += gpu_shfl_xor32(fd, 2);
      gd += gpu_shfl_xor32(gd, 1);
      gd += gpu_shfl_xor32(gd, 2);
      if (sub == 0) {
        size_t off = size_t(b0 + tb) * H + h;
        float fg = tanhf(fd);
        float gg = tanhf(gd);
        out_f32[off] = (1.0f - fg) * x_f32[off] + gg * msg_f32[off];
      }
    }
  }
}

__global__ __launch_bounds__(288) void rmsnorm_batched3_kernel(
    MG3Ptrs desc,
    const float *__restrict__ in_f32_base, // [count, B, H=2304]
    int B, int H, float eps)
{
  const int b = blockIdx.x;
  const int ci = blockIdx.y;
  if (ci >= desc.count) return;
  const int tid = threadIdx.x; // 0..287 (9 warps x 8 dims = 2304)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_i = tid * 8;
  const float4 *x4 = reinterpret_cast<const float4 *>(in_f32_base + (size_t(ci) * B + b) * H + base_i);
  float4 xa = x4[0], xb = x4[1];
  float sq = fmaf(xa.x, xa.x, fmaf(xa.y, xa.y, fmaf(xa.z, xa.z, fmaf(xa.w, xa.w,
             fmaf(xb.x, xb.x, fmaf(xb.y, xb.y, fmaf(xb.z, xb.z, xb.w * xb.w)))))));
  sq = warp_sum32(sq);
  __shared__ float s_w[9];
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 9; ++w) tot += s_w[w];
    s_w[0] = rsqrtf(tot / float(H) + eps);
  }
  __syncthreads();
  const float inv = s_w[0];
  const uint16_t *w_bf16 = desc.norm_w[ci];
  uint4 out4;
  if (w_bf16) {
    uint4 w4 = reinterpret_cast<const uint4 *>(w_bf16 + base_i)[0];
    out4.x = uint32_t(f32_to_bf16_u16(xa.x * inv * __uint_as_float(w4.x << 16)))
           | (uint32_t(f32_to_bf16_u16(xa.y * inv * __uint_as_float(w4.x & 0xFFFF0000u))) << 16);
    out4.y = uint32_t(f32_to_bf16_u16(xa.z * inv * __uint_as_float(w4.y << 16)))
           | (uint32_t(f32_to_bf16_u16(xa.w * inv * __uint_as_float(w4.y & 0xFFFF0000u))) << 16);
    out4.z = uint32_t(f32_to_bf16_u16(xb.x * inv * __uint_as_float(w4.z << 16)))
           | (uint32_t(f32_to_bf16_u16(xb.y * inv * __uint_as_float(w4.z & 0xFFFF0000u))) << 16);
    out4.w = uint32_t(f32_to_bf16_u16(xb.z * inv * __uint_as_float(w4.w << 16)))
           | (uint32_t(f32_to_bf16_u16(xb.w * inv * __uint_as_float(w4.w & 0xFFFF0000u))) << 16);
  } else {
    out4.x = uint32_t(f32_to_bf16_u16(xa.x * inv)) | (uint32_t(f32_to_bf16_u16(xa.y * inv)) << 16);
    out4.y = uint32_t(f32_to_bf16_u16(xa.z * inv)) | (uint32_t(f32_to_bf16_u16(xa.w * inv)) << 16);
    out4.z = uint32_t(f32_to_bf16_u16(xb.x * inv)) | (uint32_t(f32_to_bf16_u16(xb.y * inv)) << 16);
    out4.w = uint32_t(f32_to_bf16_u16(xb.z * inv)) | (uint32_t(f32_to_bf16_u16(xb.w * inv)) << 16);
  }
  reinterpret_cast<uint4 *>(desc.out_bf16[ci] + size_t(b) * H + base_i)[0] = out4;
}

// ============================================================================
// 3b. Stage 5c True Fused Per-Visit Pipeline Kernels (Eliminate ~216 Launches/Token!)
// ============================================================================

// Fuses (optional reduce_splitk_b5c<SK_WO>) + short_conv4_fused_res<RES_MODE> + depth_mix<1>
// + (RMSNorm when !MESSAGES, or mg_norm_cat when MESSAGES) into ONE single launch!
// Valid whenever each batch element b owns an independent conv history (B == 1 or multi_stream)
// and capture_ctx == nullptr. Keeps res_f32 and dm_f32 strictly register-resident across stages.
template <int RES_MODE, bool MESSAGES, int SK_WO>
__global__ __launch_bounds__(288, 3) void post_attn_to_mlp_prep_kernel(
    const float *__restrict__ part_wo,       // [B, SK_WO, H] when SK_WO > 1
    const uint16_t *__restrict__ att_out_in, // [B, H] when SK_WO == 1
    uint16_t *__restrict__ att_out_probe,    // optional [B, H] write-out when SK_WO > 1 && probe
    const float *__restrict__ conv_w,        // [H, 4]
    float *__restrict__ hist_f32,            // [num_streams, 3, H]
    const uint16_t *__restrict__ hidden_bf16,// [B, H]
    float *__restrict__ res_f32,             // [B, H] out
    uint16_t *__restrict__ block_save_bf16,  // [B, H] out (RES_MODE == 2)
    PtrList8 bf16_srcs,                      // S_bf <= 5 prior blocks (excluding res_f32)
    const float *__restrict__ mlp_query,     // [1, H]
    const uint16_t *__restrict__ mlp_norm_w, // [H] (used when !MESSAGES)
    const float *__restrict__ msg3_f32,      // [B, H] (used when MESSAGES)
    float *__restrict__ dm_f32_out,          // [B, H] (used when MESSAGES)
    uint16_t *__restrict__ norm_out_bf16,    // [B, H] (used when !MESSAGES)
    uint16_t *__restrict__ mg_cat_out,       // [B, 2*H] (used when MESSAGES)
    int B, int H, float eps, const int32_t *__restrict__ slot_ids)
{
  const int b = blockIdx.x;
  const int tid = threadIdx.x; // 0..287 (9 warps x 8 dims = 2304)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_i = tid * 8;
  const size_t phys_b = size_t(slot_ids ? slot_ids[b] : b);
  float *h_base = hist_f32 + phys_b * 3 * H;

  // Stage 1: Load or Split-K-reduce wo -> BF16-rounded xc[0..7].
  float xc[8];
  if constexpr (SK_WO > 1) {
    const float *pb = part_wo + (size_t(b) * SK_WO) * H + base_i;
    float s0[4], s1[4];
    float4 p0 = reinterpret_cast<const float4 *>(pb)[0];
    float4 p1 = reinterpret_cast<const float4 *>(pb)[1];
    s0[0] = p0.x; s0[1] = p0.y; s0[2] = p0.z; s0[3] = p0.w;
    s1[0] = p1.x; s1[1] = p1.y; s1[2] = p1.z; s1[3] = p1.w;
    #pragma unroll
    for (int sp = 1; sp < SK_WO; ++sp) {
      float4 q0 = reinterpret_cast<const float4 *>(pb + size_t(sp) * H)[0];
      float4 q1 = reinterpret_cast<const float4 *>(pb + size_t(sp) * H)[1];
      s0[0] += q0.x; s0[1] += q0.y; s0[2] += q0.z; s0[3] += q0.w;
      s1[0] += q1.x; s1[1] += q1.y; s1[2] += q1.z; s1[3] += q1.w;
    }
    uint16_t xb[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      xb[j]     = f32_to_bf16_u16(s0[j]);
      xb[4 + j] = f32_to_bf16_u16(s1[j]);
      xc[j]     = bf16_to_f32_u16(xb[j]);
      xc[4 + j] = bf16_to_f32_u16(xb[4 + j]);
    }
    if (att_out_probe) {
      uint4 ov;
      ov.x = uint32_t(xb[0]) | (uint32_t(xb[1]) << 16);
      ov.y = uint32_t(xb[2]) | (uint32_t(xb[3]) << 16);
      ov.z = uint32_t(xb[4]) | (uint32_t(xb[5]) << 16);
      ov.w = uint32_t(xb[6]) | (uint32_t(xb[7]) << 16);
      reinterpret_cast<uint4 *>(att_out_probe + size_t(b) * H + base_i)[0] = ov;
    }
  } else {
    uint4 av = reinterpret_cast<const uint4 *>(att_out_in + size_t(b) * H + base_i)[0];
    xc[0] = __uint_as_float(av.x << 16); xc[1] = __uint_as_float(av.x & 0xFFFF0000u);
    xc[2] = __uint_as_float(av.y << 16); xc[3] = __uint_as_float(av.y & 0xFFFF0000u);
    xc[4] = __uint_as_float(av.z << 16); xc[5] = __uint_as_float(av.z & 0xFFFF0000u);
    xc[6] = __uint_as_float(av.w << 16); xc[7] = __uint_as_float(av.w & 0xFFFF0000u);
  }

  // Stage 2: ShortConv4 + Residual (+ optional block boundary save) -> res[0..7] in registers!
  constexpr float kInvSqrt5 = 0.4472135954999579f;
  float4 h0a = reinterpret_cast<const float4 *>(h_base + 0 * H + base_i)[0];
  float4 h0b = reinterpret_cast<const float4 *>(h_base + 0 * H + base_i)[1];
  float4 h1a = reinterpret_cast<const float4 *>(h_base + 1 * H + base_i)[0];
  float4 h1b = reinterpret_cast<const float4 *>(h_base + 1 * H + base_i)[1];
  float4 h2a = reinterpret_cast<const float4 *>(h_base + 2 * H + base_i)[0];
  float4 h2b = reinterpret_cast<const float4 *>(h_base + 2 * H + base_i)[1];
  const float h0[8] = {h0a.x, h0a.y, h0a.z, h0a.w, h0b.x, h0b.y, h0b.z, h0b.w};
  const float h1[8] = {h1a.x, h1a.y, h1a.z, h1a.w, h1b.x, h1b.y, h1b.z, h1b.w};
  const float h2[8] = {h2a.x, h2a.y, h2a.z, h2a.w, h2b.x, h2b.y, h2b.z, h2b.w};

  uint4 hid_u4 = reinterpret_cast<const uint4 *>(hidden_bf16 + size_t(b) * H + base_i)[0];
  if constexpr (RES_MODE == 2) {
    reinterpret_cast<uint4 *>(block_save_bf16 + size_t(b) * H + base_i)[0] = hid_u4;
  }
  const float hid[8] = {
    __uint_as_float(hid_u4.x << 16), __uint_as_float(hid_u4.x & 0xFFFF0000u),
    __uint_as_float(hid_u4.y << 16), __uint_as_float(hid_u4.y & 0xFFFF0000u),
    __uint_as_float(hid_u4.z << 16), __uint_as_float(hid_u4.z & 0xFFFF0000u),
    __uint_as_float(hid_u4.w << 16), __uint_as_float(hid_u4.w & 0xFFFF0000u),
  };

  float res[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    float4 w4 = reinterpret_cast<const float4 *>(conv_w + size_t(base_i + j) * 4)[0];
    float conv = fmaf(h0[j], w4.x, fmaf(h1[j], w4.y, fmaf(h2[j], w4.z, xc[j] * w4.w)));
    float conv_b = bf16_to_f32_u16(f32_to_bf16_u16((conv + xc[j]) * kInvSqrt5));
    res[j] = (RES_MODE == 1) ? (hid[j] + conv_b) : conv_b;
  }
  reinterpret_cast<float4 *>(h_base + 0 * H + base_i)[0] = h1a;
  reinterpret_cast<float4 *>(h_base + 0 * H + base_i)[1] = h1b;
  reinterpret_cast<float4 *>(h_base + 1 * H + base_i)[0] = h2a;
  reinterpret_cast<float4 *>(h_base + 1 * H + base_i)[1] = h2b;
  reinterpret_cast<float4 *>(h_base + 2 * H + base_i)[0] = make_float4(xc[0], xc[1], xc[2], xc[3]);
  reinterpret_cast<float4 *>(h_base + 2 * H + base_i)[1] = make_float4(xc[4], xc[5], xc[6], xc[7]);
  reinterpret_cast<float4 *>(res_f32 + size_t(b) * H + base_i)[0] = make_float4(res[0], res[1], res[2], res[3]);
  reinterpret_cast<float4 *>(res_f32 + size_t(b) * H + base_i)[1] = make_float4(res[4], res[5], res[6], res[7]);

  // Stage 3: Algebraic DepthMix<1> across bf16_srcs[0..S_bf-1] + in-register res[0..7] (0 LDL/STL!).
  const int S_bf = bf16_srcs.count;
  const int S = S_bf + 1;
  float4 qa = reinterpret_cast<const float4 *>(mlp_query + base_i)[0];
  float4 qb = reinterpret_cast<const float4 *>(mlp_query + base_i)[1];
  const float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};

  __shared__ float s_wsq[9][6];
  __shared__ float s_wdp[9][6];
  __shared__ float s_alpha[6];
  __shared__ float s_inv_rms[6];
  __shared__ float s_sc[6];

  auto load_s = [&](int s, float v[8]) {
    if (s == S_bf) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = res[j];
    } else if (RES_MODE == 2 && s == S_bf - 1) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = hid[j];
    } else {
      uint4 v4 = reinterpret_cast<const uint4 *>(bf16_srcs.p[s] + size_t(b) * H + base_i)[0];
      v[0] = __uint_as_float(v4.x << 16); v[1] = __uint_as_float(v4.x & 0xFFFF0000u);
      v[2] = __uint_as_float(v4.y << 16); v[3] = __uint_as_float(v4.y & 0xFFFF0000u);
      v[4] = __uint_as_float(v4.z << 16); v[5] = __uint_as_float(v4.z & 0xFFFF0000u);
      v[6] = __uint_as_float(v4.w << 16); v[7] = __uint_as_float(v4.w & 0xFFFF0000u);
    }
  };

  for (int s = 0; s < S; ++s) {
    float v[8];
    load_s(s, v);
    float sq = 0.0f, dp = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      sq = fmaf(v[j], v[j], sq);
      dp = fmaf(qv[j], v[j], dp);
    }
    sq = warp_sum32(sq);
    dp = warp_sum32(dp);
    if (lane == 0) { s_wsq[warp][s] = sq; s_wdp[warp][s] = dp; }
  }
  __syncthreads();

  if (tid == 0) {
    const float inv_sqrt_h = rsqrtf(float(H));
    float m = -1e38f;
    for (int s = 0; s < S; ++s) {
      float tot_sq = 0.0f, tot_dp = 0.0f;
      #pragma unroll
      for (int w = 0; w < 9; ++w) { tot_sq += s_wsq[w][s]; tot_dp += s_wdp[w][s]; }
      float ir = rsqrtf(tot_sq / float(H) + eps);
      float scv = tot_dp * ir * inv_sqrt_h;
      s_inv_rms[s] = ir;
      s_sc[s] = scv;
      if (scv > m) m = scv;
    }
    float l = 0.0f;
    for (int s = 0; s < S; ++s) { float e = expf(s_sc[s] - m); s_sc[s] = e; l += e; }
    float inv_l = 1.0f / l;
    for (int s = 0; s < S; ++s) s_alpha[s] = (s_sc[s] * inv_l) * s_inv_rms[s];
  }
  __syncthreads();

  float y[8] = {};
  for (int s = 0; s < S; ++s) {
    float v[8];
    load_s(s, v);
    float a = s_alpha[s];
    #pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = fmaf(a, v[j], y[j]);
  }

  // Stage 4: Either RMSNorm -> norm_out_bf16 (!MESSAGES) or save dm_f32 + mg_norm_cat (MESSAGES)!
  // Match exact FMA accumulation order of the unfused references:
  //   - !MESSAGES: 0->7 loop (matches depth_mix_kernel fused RMSNorm)
  //   - MESSAGES:  7->0 nested FMA (matches mg_norm_cat_kernel / mg_norm_cat_batched3_kernel)
  __shared__ float s_y[9], s_m[9];
  if constexpr (!MESSAGES) {
    float sqy = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) sqy = fmaf(y[j], y[j], sqy);
    sqy = warp_sum32(sqy);
    if (lane == 0) s_y[warp] = sqy;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 9; ++w) tot += s_y[w];
      s_y[0] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();
    const float inv = s_y[0];
    uint4 w4 = reinterpret_cast<const uint4 *>(mlp_norm_w + base_i)[0];
    uint4 out4;
    out4.x = uint32_t(f32_to_bf16_u16(y[0] * inv * __uint_as_float(w4.x << 16)))
           | (uint32_t(f32_to_bf16_u16(y[1] * inv * __uint_as_float(w4.x & 0xFFFF0000u))) << 16);
    out4.y = uint32_t(f32_to_bf16_u16(y[2] * inv * __uint_as_float(w4.y << 16)))
           | (uint32_t(f32_to_bf16_u16(y[3] * inv * __uint_as_float(w4.y & 0xFFFF0000u))) << 16);
    out4.z = uint32_t(f32_to_bf16_u16(y[4] * inv * __uint_as_float(w4.z << 16)))
           | (uint32_t(f32_to_bf16_u16(y[5] * inv * __uint_as_float(w4.z & 0xFFFF0000u))) << 16);
    out4.w = uint32_t(f32_to_bf16_u16(y[6] * inv * __uint_as_float(w4.w << 16)))
           | (uint32_t(f32_to_bf16_u16(y[7] * inv * __uint_as_float(w4.w & 0xFFFF0000u))) << 16);
    reinterpret_cast<uint4 *>(norm_out_bf16 + size_t(b) * H + base_i)[0] = out4;
  } else {
    float sqy = fmaf(y[0], y[0], fmaf(y[1], y[1], fmaf(y[2], y[2], fmaf(y[3], y[3],
                fmaf(y[4], y[4], fmaf(y[5], y[5], fmaf(y[6], y[6], y[7] * y[7])))))));
    sqy = warp_sum32(sqy);
    if (lane == 0) s_y[warp] = sqy;
    reinterpret_cast<float4 *>(dm_f32_out + size_t(b) * H + base_i)[0] = make_float4(y[0], y[1], y[2], y[3]);
    reinterpret_cast<float4 *>(dm_f32_out + size_t(b) * H + base_i)[1] = make_float4(y[4], y[5], y[6], y[7]);
    const float4 *m4 = reinterpret_cast<const float4 *>(msg3_f32 + size_t(b) * H + base_i);
    float4 ma = m4[0], mb = m4[1];
    float sqm = fmaf(ma.x, ma.x, fmaf(ma.y, ma.y, fmaf(ma.z, ma.z, fmaf(ma.w, ma.w,
                fmaf(mb.x, mb.x, fmaf(mb.y, mb.y, fmaf(mb.z, mb.z, mb.w * mb.w)))))));
    sqm = warp_sum32(sqm);
    if (lane == 0) s_m[warp] = sqm;
    __syncthreads();
    if (tid == 0) {
      float ty = 0.0f, tm = 0.0f;
      #pragma unroll
      for (int w = 0; w < 9; ++w) { ty += s_y[w]; tm += s_m[w]; }
      s_y[0] = rsqrtf(ty / float(H) + eps);
      s_m[0] = rsqrtf(tm / float(H) + eps);
    }
    __syncthreads();
    const float ix = s_y[0], im = s_m[0];
    uint16_t *cb = mg_cat_out + size_t(b) * (2 * H);
    uint4 ox, om;
    ox.x = uint32_t(f32_to_bf16_u16(y[0] * ix)) | (uint32_t(f32_to_bf16_u16(y[1] * ix)) << 16);
    ox.y = uint32_t(f32_to_bf16_u16(y[2] * ix)) | (uint32_t(f32_to_bf16_u16(y[3] * ix)) << 16);
    ox.z = uint32_t(f32_to_bf16_u16(y[4] * ix)) | (uint32_t(f32_to_bf16_u16(y[5] * ix)) << 16);
    ox.w = uint32_t(f32_to_bf16_u16(y[6] * ix)) | (uint32_t(f32_to_bf16_u16(y[7] * ix)) << 16);
    om.x = uint32_t(f32_to_bf16_u16(ma.x * im)) | (uint32_t(f32_to_bf16_u16(ma.y * im)) << 16);
    om.y = uint32_t(f32_to_bf16_u16(ma.z * im)) | (uint32_t(f32_to_bf16_u16(ma.w * im)) << 16);
    om.z = uint32_t(f32_to_bf16_u16(mb.x * im)) | (uint32_t(f32_to_bf16_u16(mb.y * im)) << 16);
    om.w = uint32_t(f32_to_bf16_u16(mb.z * im)) | (uint32_t(f32_to_bf16_u16(mb.w * im)) << 16);
    reinterpret_cast<uint4 *>(cb + base_i)[0] = ox;
    reinterpret_cast<uint4 *>(cb + H + base_i)[0] = om;
  }
}

// Fuses reduce_trellis_down_combine<SK_DN> + short_conv4_fused_res<3> into ONE launch!
// Eliminates exp_out DRAM round-trip and saves 48 launches/token across S=1..128!
template <int SK_DN>
__global__ __launch_bounds__(256) void reduce_dn_short_conv4_kernel(
    const float *__restrict__ part_dn,       // [SK_DN, B*8, H]
    const float *__restrict__ rw,            // [B, 8]
    const float *__restrict__ mlp_sconv_w,   // [H, 4]
    float *__restrict__ hist_f32,            // [num_streams, 3, H]
    const float *__restrict__ res_f32,       // [B, H]
    uint16_t *__restrict__ hidden_bf16,      // [B, H] out
    int B, int H, const int32_t *__restrict__ slot_ids)
{
  const int b = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (b >= B || c >= H) return;
  const int M = B * 8;
  float total = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float w = rw[b * 8 + k];
    float yk = part_dn[size_t(b * 8 + k) * H + c];
    #pragma unroll
    for (int sp = 1; sp < SK_DN; ++sp)
      yk += part_dn[(size_t(sp) * M + (b * 8 + k)) * H + c];
    total = fmaf(yk, w, total);
  }
  const float xc = bf16_to_f32_u16(f32_to_bf16_u16(total));

  constexpr float kInvSqrt5 = 0.4472135954999579f;
  const size_t phys_b = size_t(slot_ids ? slot_ids[b] : b);
  float *hb = hist_f32 + phys_b * 3 * H;
  float h0 = hb[0 * H + c], h1 = hb[1 * H + c], h2 = hb[2 * H + c];
  const float w0 = mlp_sconv_w[c * 4 + 0], w1 = mlp_sconv_w[c * 4 + 1];
  const float w2 = mlp_sconv_w[c * 4 + 2], w3 = mlp_sconv_w[c * 4 + 3];
  float conv = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xc * w3)));
  float conv_b = bf16_to_f32_u16(f32_to_bf16_u16((conv + xc) * kInvSqrt5));
  size_t idx = size_t(b) * H + c;
  hidden_bf16[idx] = f32_to_bf16_u16(res_f32[idx] + conv_b);
  hb[0 * H + c] = h1;
  hb[1 * H + c] = h2;
  hb[2 * H + c] = xc;
}

// Fuses cross-pass depth_mix<4>(prev_blocks -> msgs_f32) + current depth_mix<Q>(blocks -> dm_f32)
// + mg_norm_cat_batched3(dm_f32, msgs_f32[0..2] -> mg3_cat) into ONE single launch!
// Saves 48 launches/token across all 24 cross-pass visits (p=1,2, layers 6..17).
template <int Q>
__global__ __launch_bounds__(288, 3) void depth_mix_cross4_curr_mg_norm_cat_kernel(
    PtrList8 prev_srcs,                      // S_prev <= 6 sources (prev_blocks + prev_hidden)
    const float *__restrict__ cross_q4,      // [4, H]
    PtrList8 curr_srcs,                      // S_curr <= 6 sources (blocks + hidden)
    const float *__restrict__ curr_q,        // [Q, H] (Q=1 sliding, Q=3 global)
    float *__restrict__ msgs_f32,            // [4, B, H] out
    float *__restrict__ dm_f32,              // [Q, B, H] out
    uint16_t *__restrict__ mg3_cat,          // [3, B, 2*H] out
    int B, int H, float eps)
{
  const int b = blockIdx.x;
  const int tid = threadIdx.x; // 0..287
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base_i = tid * 8;

  __shared__ float s_wsq[9][6];
  __shared__ float s_wdp[9][4][6];
  __shared__ float s_alpha[4][6];
  __shared__ float s_inv_rms[6];
  __shared__ float s_sc[6];

  // Phase 1: Cross-pass depth_mix<4> -> msgs_f32[0..3] (zero local-memory stack spills!).
  {
    const int S = prev_srcs.count;
    for (int s = 0; s < S; ++s) {
      uint4 v4 = reinterpret_cast<const uint4 *>(prev_srcs.p[s] + size_t(b) * H + base_i)[0];
      float v[8] = {
        __uint_as_float(v4.x << 16), __uint_as_float(v4.x & 0xFFFF0000u),
        __uint_as_float(v4.y << 16), __uint_as_float(v4.y & 0xFFFF0000u),
        __uint_as_float(v4.z << 16), __uint_as_float(v4.z & 0xFFFF0000u),
        __uint_as_float(v4.w << 16), __uint_as_float(v4.w & 0xFFFF0000u),
      };
      float sq = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
      sq = warp_sum32(sq);
      if (lane == 0) s_wsq[warp][s] = sq;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 *qf4 = reinterpret_cast<const float4 *>(cross_q4 + size_t(q) * H + base_i);
        float4 qa = qf4[0], qc = qf4[1];
        float dp = fmaf(qa.x, v[0], fmaf(qa.y, v[1], fmaf(qa.z, v[2], fmaf(qa.w, v[3],
                   fmaf(qc.x, v[4], fmaf(qc.y, v[5], fmaf(qc.z, v[6], qc.w * v[7])))))));
        dp = warp_sum32(dp);
        if (lane == 0) s_wdp[warp][q][s] = dp;
      }
    }
    __syncthreads();
    if (tid == 0) {
      const float inv_sqrt_h = rsqrtf(float(H));
      for (int s = 0; s < S; ++s) {
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 9; ++w) tot_sq += s_wsq[w][s];
        s_inv_rms[s] = rsqrtf(tot_sq / float(H) + eps);
      }
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        float m = -1e38f;
        for (int s = 0; s < S; ++s) {
          float tot_dp = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) tot_dp += s_wdp[w][q][s];
          float scv = tot_dp * s_inv_rms[s] * inv_sqrt_h;
          s_sc[s] = scv;
          if (scv > m) m = scv;
        }
        float l = 0.0f;
        for (int s = 0; s < S; ++s) { float e = expf(s_sc[s] - m); s_sc[s] = e; l += e; }
        float inv_l = 1.0f / l;
        for (int s = 0; s < S; ++s) s_alpha[q][s] = (s_sc[s] * inv_l) * s_inv_rms[s];
      }
    }
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      float y[8] = {};
      for (int s = 0; s < S; ++s) {
        uint4 v4 = reinterpret_cast<const uint4 *>(prev_srcs.p[s] + size_t(b) * H + base_i)[0];
        float a = s_alpha[q][s];
        y[0] = fmaf(a, __uint_as_float(v4.x << 16),         y[0]);
        y[1] = fmaf(a, __uint_as_float(v4.x & 0xFFFF0000u), y[1]);
        y[2] = fmaf(a, __uint_as_float(v4.y << 16),         y[2]);
        y[3] = fmaf(a, __uint_as_float(v4.y & 0xFFFF0000u), y[3]);
        y[4] = fmaf(a, __uint_as_float(v4.z << 16),         y[4]);
        y[5] = fmaf(a, __uint_as_float(v4.z & 0xFFFF0000u), y[5]);
        y[6] = fmaf(a, __uint_as_float(v4.w << 16),         y[6]);
        y[7] = fmaf(a, __uint_as_float(v4.w & 0xFFFF0000u), y[7]);
      }
      float4 *dst4 = reinterpret_cast<float4 *>(msgs_f32 + (size_t(q) * B + b) * H + base_i);
      dst4[0] = make_float4(y[0], y[1], y[2], y[3]);
      dst4[1] = make_float4(y[4], y[5], y[6], y[7]);
      if (q < 3) {
        float sq = fmaf(y[0], y[0], fmaf(y[1], y[1], fmaf(y[2], y[2], fmaf(y[3], y[3],
                   fmaf(y[4], y[4], fmaf(y[5], y[5], fmaf(y[6], y[6], y[7] * y[7])))))));
        sq = warp_sum32(sq);
        if (lane == 0) s_wdp[warp][3][q] = sq; // stash msg[0..2] norm sq in unused slot
      }
    }
    __syncthreads();
  }

  // Phase 2: Current depth_mix<Q> -> dm_f32[0..Q-1] (0 LDL/STL!).
  {
    const int S = curr_srcs.count;
    for (int s = 0; s < S; ++s) {
      uint4 v4 = reinterpret_cast<const uint4 *>(curr_srcs.p[s] + size_t(b) * H + base_i)[0];
      float v[8] = {
        __uint_as_float(v4.x << 16), __uint_as_float(v4.x & 0xFFFF0000u),
        __uint_as_float(v4.y << 16), __uint_as_float(v4.y & 0xFFFF0000u),
        __uint_as_float(v4.z << 16), __uint_as_float(v4.z & 0xFFFF0000u),
        __uint_as_float(v4.w << 16), __uint_as_float(v4.w & 0xFFFF0000u),
      };
      float sq = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
      sq = warp_sum32(sq);
      if (lane == 0) s_wsq[warp][s] = sq;
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        const float4 *qf4 = reinterpret_cast<const float4 *>(curr_q + size_t(q) * H + base_i);
        float4 qa = qf4[0], qc = qf4[1];
        float dp = fmaf(qa.x, v[0], fmaf(qa.y, v[1], fmaf(qa.z, v[2], fmaf(qa.w, v[3],
                   fmaf(qc.x, v[4], fmaf(qc.y, v[5], fmaf(qc.z, v[6], qc.w * v[7])))))));
        dp = warp_sum32(dp);
        if (lane == 0) s_wdp[warp][q][s] = dp;
      }
    }
    __syncthreads();
    if (tid == 0) {
      const float inv_sqrt_h = rsqrtf(float(H));
      for (int s = 0; s < S; ++s) {
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 9; ++w) tot_sq += s_wsq[w][s];
        s_inv_rms[s] = rsqrtf(tot_sq / float(H) + eps);
      }
      #pragma unroll
      for (int q = 0; q < Q; ++q) {
        float m = -1e38f;
        for (int s = 0; s < S; ++s) {
          float tot_dp = 0.0f;
          #pragma unroll
          for (int w = 0; w < 9; ++w) tot_dp += s_wdp[w][q][s];
          float scv = tot_dp * s_inv_rms[s] * inv_sqrt_h;
          s_sc[s] = scv;
          if (scv > m) m = scv;
        }
        float l = 0.0f;
        for (int s = 0; s < S; ++s) { float e = expf(s_sc[s] - m); s_sc[s] = e; l += e; }
        float inv_l = 1.0f / l;
        for (int s = 0; s < S; ++s) s_alpha[q][s] = (s_sc[s] * inv_l) * s_inv_rms[s];
      }
    }
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < Q; ++q) {
      float y[8] = {};
      for (int s = 0; s < S; ++s) {
        uint4 v4 = reinterpret_cast<const uint4 *>(curr_srcs.p[s] + size_t(b) * H + base_i)[0];
        float a = s_alpha[q][s];
        y[0] = fmaf(a, __uint_as_float(v4.x << 16),         y[0]);
        y[1] = fmaf(a, __uint_as_float(v4.x & 0xFFFF0000u), y[1]);
        y[2] = fmaf(a, __uint_as_float(v4.y << 16),         y[2]);
        y[3] = fmaf(a, __uint_as_float(v4.y & 0xFFFF0000u), y[3]);
        y[4] = fmaf(a, __uint_as_float(v4.z << 16),         y[4]);
        y[5] = fmaf(a, __uint_as_float(v4.z & 0xFFFF0000u), y[5]);
        y[6] = fmaf(a, __uint_as_float(v4.w << 16),         y[6]);
        y[7] = fmaf(a, __uint_as_float(v4.w & 0xFFFF0000u), y[7]);
      }
      float4 *dst4 = reinterpret_cast<float4 *>(dm_f32 + (size_t(q) * B + b) * H + base_i);
      dst4[0] = make_float4(y[0], y[1], y[2], y[3]);
      dst4[1] = make_float4(y[4], y[5], y[6], y[7]);
      float sq = fmaf(y[0], y[0], fmaf(y[1], y[1], fmaf(y[2], y[2], fmaf(y[3], y[3],
                 fmaf(y[4], y[4], fmaf(y[5], y[5], fmaf(y[6], y[6], y[7] * y[7])))))));
      sq = warp_sum32(sq);
      if (lane == 0) s_wsq[warp][q] = sq;
    }
    __syncthreads();
  }

  // Phase 3: Fused mg_norm_cat_batched3 for ci = 0, 1, 2 from L1-warm dm_f32 / msgs_f32 (0 LDL/STL!).
  if (tid < 6) {
    if (tid < Q) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 9; ++w) tot += s_wsq[w][tid];
      s_alpha[0][tid] = rsqrtf(tot / float(H) + eps);
    } else if (tid >= 3) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 9; ++w) tot += s_wdp[w][3][tid - 3];
      s_alpha[0][tid] = rsqrtf(tot / float(H) + eps);
    }
  }
  __syncthreads();

  #pragma unroll
  for (int ci = 0; ci < 3; ++ci) {
    const int src = (Q == 1) ? 0 : ci;
    const float ix = s_alpha[0][src];
    const float im = s_alpha[0][3 + ci];
    const float4 *d4 = reinterpret_cast<const float4 *>(dm_f32 + (size_t(src) * B + b) * H + base_i);
    const float4 *m4 = reinterpret_cast<const float4 *>(msgs_f32 + (size_t(ci) * B + b) * H + base_i);
    float4 da = d4[0], db = d4[1];
    float4 ma = m4[0], mb = m4[1];
    uint16_t *cb = mg3_cat + (size_t(ci) * B + b) * (2 * H);
    uint4 ox, om;
    ox.x = uint32_t(f32_to_bf16_u16(da.x * ix)) | (uint32_t(f32_to_bf16_u16(da.y * ix)) << 16);
    ox.y = uint32_t(f32_to_bf16_u16(da.z * ix)) | (uint32_t(f32_to_bf16_u16(da.w * ix)) << 16);
    ox.z = uint32_t(f32_to_bf16_u16(db.x * ix)) | (uint32_t(f32_to_bf16_u16(db.y * ix)) << 16);
    ox.w = uint32_t(f32_to_bf16_u16(db.z * ix)) | (uint32_t(f32_to_bf16_u16(db.w * ix)) << 16);
    om.x = uint32_t(f32_to_bf16_u16(ma.x * im)) | (uint32_t(f32_to_bf16_u16(ma.y * im)) << 16);
    om.y = uint32_t(f32_to_bf16_u16(ma.z * im)) | (uint32_t(f32_to_bf16_u16(ma.w * im)) << 16);
    om.z = uint32_t(f32_to_bf16_u16(mb.x * im)) | (uint32_t(f32_to_bf16_u16(mb.y * im)) << 16);
    om.w = uint32_t(f32_to_bf16_u16(mb.z * im)) | (uint32_t(f32_to_bf16_u16(mb.w * im)) << 16);
    reinterpret_cast<uint4 *>(cb + base_i)[0] = ox;
    reinterpret_cast<uint4 *>(cb + H + base_i)[0] = om;
  }
}

// ============================================================================
// 4. Fused ShortConv4 & DynamicConv4 (In-Place Fixed-Address History + Capture)
// ============================================================================

__global__ __launch_bounds__(256) void short_conv4_kernel(
    const uint16_t *__restrict__ x_bf16,    // [B, C]
    const float *__restrict__ weight_f32,   // [C, 4] (from [C, 1, 4])
    float *__restrict__ hist_f32,           // [3, C] in/out
    uint16_t *__restrict__ out_bf16,        // [B, C]
    float *__restrict__ capture_ctx,        // optional [B+3, C] for Loop-Draft rollback
    int B, int C)
{
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;

  constexpr float kInvSqrt5 = 0.4472135954999579f;
  float h0 = hist_f32[0 * C + c];
  float h1 = hist_f32[1 * C + c];
  float h2 = hist_f32[2 * C + c];
  const float w0 = weight_f32[c * 4 + 0];
  const float w1 = weight_f32[c * 4 + 1];
  const float w2 = weight_f32[c * 4 + 2];
  const float w3 = weight_f32[c * 4 + 3];

  if (capture_ctx) {
    capture_ctx[0 * C + c] = h0;
    capture_ctx[1 * C + c] = h1;
    capture_ctx[2 * C + c] = h2;
  }

  for (int b = 0; b < B; ++b) {
    float xc = bf16_to_f32_u16(x_bf16[size_t(b) * C + c]);
    if (capture_ctx) capture_ctx[size_t(b + 3) * C + c] = xc;
    float conv = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xc * w3)));
    out_bf16[size_t(b) * C + c] = f32_to_bf16_u16((conv + xc) * kInvSqrt5);
    h0 = h1; h1 = h2; h2 = xc;
  }

  hist_f32[0 * C + c] = h0;
  hist_f32[1 * C + c] = h1;
  hist_f32[2 * C + c] = h2;
}

// Fused ShortConv4 + Residual (+ optional Block Boundary Save): eliminates 288 PyTorch ops/token!
// res_mode: 1 = attn residual (res_f32 = hidden + conv_bf16),
//           2 = block boundary (block_save = hidden; res_f32 = conv_bf16),
//           3 = mlp residual (hidden = bf16(res_f32 + conv_bf16)).
template <int RES_MODE>
__global__ __launch_bounds__(256) void short_conv4_fused_res_kernel(
    const uint16_t *__restrict__ x_bf16,     // [B, H]
    const float *__restrict__ weight_f32,    // [H, 4]
    float *__restrict__ hist_f32,            // [3, H] in/out
    uint16_t *__restrict__ hidden_bf16,      // [B, H] in (mode 1/2) or out (mode 3)
    float *__restrict__ res_f32,             // [B, H] out (mode 1/2) or in (mode 3)
    uint16_t *__restrict__ block_save_bf16,  // [B, H] out (mode 2 only)
    float *__restrict__ capture_ctx,         // optional [B+3, H]
    int B, int H, const int32_t *__restrict__ slot_ids)
{
  const int s = blockIdx.y;
  const int end = gridDim.y > 1 ? s + 1 : B;
  hist_f32 += size_t(slot_ids ? slot_ids[s] : s) * 3 * H;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= H) return;

  constexpr float kInvSqrt5 = 0.4472135954999579f;
  float h0 = hist_f32[0 * H + c];
  float h1 = hist_f32[1 * H + c];
  float h2 = hist_f32[2 * H + c];
  const float w0 = weight_f32[c * 4 + 0];
  const float w1 = weight_f32[c * 4 + 1];
  const float w2 = weight_f32[c * 4 + 2];
  const float w3 = weight_f32[c * 4 + 3];

  if (capture_ctx) {
    capture_ctx[0 * H + c] = h0;
    capture_ctx[1 * H + c] = h1;
    capture_ctx[2 * H + c] = h2;
  }

  for (int b = s; b < end; ++b) {
    size_t idx = size_t(b) * H + c;
    float xc = bf16_to_f32_u16(x_bf16[idx]);
    if (capture_ctx) capture_ctx[size_t(b + 3) * H + c] = xc;
    float conv = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xc * w3)));
    // Round through BF16 to match separate short_conv4 bit-for-bit!
    float conv_b = bf16_to_f32_u16(f32_to_bf16_u16((conv + xc) * kInvSqrt5));
    if constexpr (RES_MODE == 1) {
      res_f32[idx] = bf16_to_f32_u16(hidden_bf16[idx]) + conv_b;
    } else if constexpr (RES_MODE == 2) {
      block_save_bf16[idx] = hidden_bf16[idx];
      res_f32[idx] = conv_b;
    } else {
      hidden_bf16[idx] = f32_to_bf16_u16(res_f32[idx] + conv_b);
    }
    h0 = h1; h1 = h2; h2 = xc;
  }

  hist_f32[0 * H + c] = h0;
  hist_f32[1 * H + c] = h1;
  hist_f32[2 * H + c] = h2;
}

// ============================================================================
// 4b. Native Tiny BF16 Linears (Sinks [24, H], DynConv [32, H], RelBias [16, 1024])
//     Replaces ALL F.linear / rocBLAS calls inside the 48-visit loop (5.22 ms -> ~0.2 ms!).
// ============================================================================

template <int TILE_B = 1>
__global__ __launch_bounds__(128) void small_linear_bf16_kernel(
    const uint16_t *__restrict__ x_bf16, // [B, K] (K multiple of 8)
    const uint16_t *__restrict__ w_bf16, // [R, K]
    uint16_t *__restrict__ out_bf16,     // [B, R]
    int B, int R, int K)
{
  const int r = blockIdx.x;
  const int b0 = blockIdx.y * TILE_B;
  const int nb = (b0 + TILE_B <= B) ? TILE_B : (B - b0);
  const int tid = threadIdx.x; // 0..127 (4 warps cooperate on 1 row!)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (r >= R || nb <= 0) return;

  const uint4 *w4 = reinterpret_cast<const uint4 *>(w_bf16 + size_t(r) * K);
  const int n_u4 = K >> 3;
  const uint4 *x4_base = reinterpret_cast<const uint4 *>(x_bf16 + size_t(b0) * K);
  float acc[TILE_B];
  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) acc[tb] = 0.0f;

  for (int i = tid; i < n_u4; i += 128) {
    uint4 wv = w4[i];
    float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xFFFF0000u);
    float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xFFFF0000u);
    float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xFFFF0000u);
    float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xFFFF0000u);
    #pragma unroll
    for (int tb = 0; tb < TILE_B; ++tb) {
      if (tb < nb) {
        uint4 xv = x4_base[size_t(tb) * n_u4 + i];
        float a = acc[tb];
        a = fmaf(__uint_as_float(xv.x << 16),         w0,  a);
        a = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), w1,  a);
        a = fmaf(__uint_as_float(xv.y << 16),         w2,  a);
        a = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), w3,  a);
        a = fmaf(__uint_as_float(xv.z << 16),         w4f, a);
        a = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), w5,  a);
        a = fmaf(__uint_as_float(xv.w << 16),         w6,  a);
        a = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), w7,  a);
        acc[tb] = a;
      }
    }
  }
  __shared__ float s_w[TILE_B][4];
  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) {
    if (tb < nb) {
      float sum = warp_sum32(acc[tb]);
      if (lane == 0) s_w[tb][warp] = sum;
    }
  }
  __syncthreads();
  if (tid < nb)
    out_bf16[size_t(b0 + tid) * R + r] = f32_to_bf16_u16(s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]);
}

// Compute rel_bias[B*24, 1024] = rel[B*24, 16] @ proj[16, 1024] with 128-bit coalesced uint4 I/O
// and TILE_R row reuse of proj[16, 1024] (32 KiB L1-resident).
template <int TILE_R = 1>
__global__ __launch_bounds__(128) void rel_bias_proj_kernel(
    const uint16_t *__restrict__ rel_bf16,  // [B*24, 16]
    const uint16_t *__restrict__ proj_bf16, // [16, 1024] row-major
    uint16_t *__restrict__ out_bf16,        // [B*24, 1024]
    int total_rows)
{
  const int tid = threadIdx.x; // 0..127 -> 8 contiguous dists [8*tid .. 8*tid+7]
  const int r0 = blockIdx.x * TILE_R;
  const int nr = (r0 + TILE_R <= total_rows) ? TILE_R : (total_rows - r0);
  if (nr <= 0) return;

  __shared__ float s_rel[TILE_R][16];
  if (tid < TILE_R * 16) {
    int tr = tid >> 4;
    int k = tid & 15;
    s_rel[tr][k] = (tr < nr) ? bf16_to_f32_u16(rel_bf16[size_t(r0 + tr) * 16 + k]) : 0.0f;
  }
  __syncthreads();

  float acc[TILE_R][8];
  #pragma unroll
  for (int tr = 0; tr < TILE_R; ++tr)
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[tr][j] = 0.0f;

  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    uint4 pv = reinterpret_cast<const uint4 *>(proj_bf16 + size_t(k) * 1024)[tid];
    float p0 = __uint_as_float(pv.x << 16);
    float p1 = __uint_as_float(pv.x & 0xFFFF0000u);
    float p2 = __uint_as_float(pv.y << 16);
    float p3 = __uint_as_float(pv.y & 0xFFFF0000u);
    float p4 = __uint_as_float(pv.z << 16);
    float p5 = __uint_as_float(pv.z & 0xFFFF0000u);
    float p6 = __uint_as_float(pv.w << 16);
    float p7 = __uint_as_float(pv.w & 0xFFFF0000u);
    #pragma unroll
    for (int tr = 0; tr < TILE_R; ++tr) {
      float rv = s_rel[tr][k];
      acc[tr][0] = fmaf(rv, p0, acc[tr][0]);
      acc[tr][1] = fmaf(rv, p1, acc[tr][1]);
      acc[tr][2] = fmaf(rv, p2, acc[tr][2]);
      acc[tr][3] = fmaf(rv, p3, acc[tr][3]);
      acc[tr][4] = fmaf(rv, p4, acc[tr][4]);
      acc[tr][5] = fmaf(rv, p5, acc[tr][5]);
      acc[tr][6] = fmaf(rv, p6, acc[tr][6]);
      acc[tr][7] = fmaf(rv, p7, acc[tr][7]);
    }
  }

  #pragma unroll
  for (int tr = 0; tr < TILE_R; ++tr) {
    if (tr < nr) {
      uint4 ov;
      ov.x = uint32_t(f32_to_bf16_u16(acc[tr][0])) | (uint32_t(f32_to_bf16_u16(acc[tr][1])) << 16);
      ov.y = uint32_t(f32_to_bf16_u16(acc[tr][2])) | (uint32_t(f32_to_bf16_u16(acc[tr][3])) << 16);
      ov.z = uint32_t(f32_to_bf16_u16(acc[tr][4])) | (uint32_t(f32_to_bf16_u16(acc[tr][5])) << 16);
      ov.w = uint32_t(f32_to_bf16_u16(acc[tr][6])) | (uint32_t(f32_to_bf16_u16(acc[tr][7])) << 16);
      reinterpret_cast<uint4 *>(out_bf16 + size_t(r0 + tr) * 1024)[tid] = ov;
    }
  }
}

__global__ __launch_bounds__(256) void dynamic_conv4_kernel(
    const uint16_t *__restrict__ x_bf16,      // [B, 1024]
    const uint16_t *__restrict__ dyn_bf16,    // [B, 8, 4] (F.linear(tap_in, weight_proj))
    const uint16_t *__restrict__ static_w,    // [4, 1024] bf16
    float *__restrict__ hist_f32,             // [3, 1024] in/out
    uint16_t *__restrict__ out_bf16,          // [B, 1024]
    float *__restrict__ capture_ctx,          // optional [B+3, 1024]
    int B, int C, const int32_t *__restrict__ slot_ids)                             // C = 1024
{
  const int s = blockIdx.y;
  const int end = gridDim.y > 1 ? s + 1 : B;
  hist_f32 += size_t(slot_ids ? slot_ids[s] : s) * 3 * C;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;

  constexpr float kInvSqrt9 = 0.3333333333333333f;
  const int hkv = c >> 7; // 0..7
  float h0 = hist_f32[0 * C + c];
  float h1 = hist_f32[1 * C + c];
  float h2 = hist_f32[2 * C + c];
  const float sw0 = bf16_to_f32_u16(static_w[0 * C + c]);
  const float sw1 = bf16_to_f32_u16(static_w[1 * C + c]);
  const float sw2 = bf16_to_f32_u16(static_w[2 * C + c]);
  const float sw3 = bf16_to_f32_u16(static_w[3 * C + c]);

  if (capture_ctx) {
    capture_ctx[0 * C + c] = h0;
    capture_ctx[1 * C + c] = h1;
    capture_ctx[2 * C + c] = h2;
  }

  for (int b = s; b < end; ++b) {
    float xc = bf16_to_f32_u16(x_bf16[size_t(b) * C + c]);
    if (capture_ctx) capture_ctx[size_t(b + 3) * C + c] = xc;
    const uint16_t *dp = dyn_bf16 + (b * 8 + hkv) * 4;
    float tw0 = sw0 + bf16_to_f32_u16(dp[0]);
    float tw1 = sw1 + bf16_to_f32_u16(dp[1]);
    float tw2 = sw2 + bf16_to_f32_u16(dp[2]);
    float tw3 = sw3 + bf16_to_f32_u16(dp[3]);
    // DynamicConv flips the 4-tap window so tap 0 multiplies current token xc.
    float conv = fmaf(xc, tw0, fmaf(h2, tw1, fmaf(h1, tw2, h0 * tw3)));
    out_bf16[size_t(b) * C + c] = f32_to_bf16_u16((conv + xc) * kInvSqrt9);
    h0 = h1; h1 = h2; h2 = xc;
  }

  hist_f32[0 * C + c] = h0;
  hist_f32[1 * C + c] = h1;
  hist_f32[2 * C + c] = h2;
}

// ============================================================================
// 5. Fused Q/Rel/K/V Prep (L2 Clip + Scale + LogScale + Unweighted RMS + Ring Write)
// ============================================================================

__global__ __launch_bounds__(128) void q_l2clip_scale_kernel(
    uint16_t *__restrict__ q_bf16,           // [B, 24, 128] in-place
    const uint16_t *__restrict__ q_scale,    // [24, 128] bf16
    const int32_t *__restrict__ positions,   // [B] (only used when is_global != 0)
    float clip_thresh, int is_global, float log_floor, float log_alpha)
{
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x; // 0..127
  const int warp = d >> 5;
  const int lane = d & 31;

  size_t off = (size_t(b) * 24 + h) * 128 + d;
  float v = bf16_to_f32_u16(q_bf16[off]) * bf16_to_f32_u16(q_scale[h * 128 + d]);
  float sq = warp_sum32(v * v);
  __shared__ float s_w[4];
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
  float norm = sqrtf(tot);
  float mult = clip_thresh / (norm + 1e-6f);
  if (mult > 1.0f) mult = 1.0f;
  float out = v * mult;
  if (is_global) {
    // Match model.py: clip -> bf16 -> * tau -> bf16
    out = bf16_to_f32_u16(f32_to_bf16_u16(out));
    float ratio = float(positions[b] + 1) / log_floor;
    float tau = (ratio > 1.0f) ? (1.0f + log_alpha * logf(ratio)) : 1.0f;
    out *= tau;
  }
  q_bf16[off] = f32_to_bf16_u16(out);
}

__global__ __launch_bounds__(32) void rel_l2clip_scale_kernel(
    uint16_t *__restrict__ rel_bf16,         // [B, 24, 16] in-place
    const uint16_t *__restrict__ rel_scale,  // [24, 16] bf16
    const int32_t *__restrict__ positions,   // [B]
    float clip_thresh, int is_global, float log_floor, float log_alpha)
{
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x; // 0..31, active 0..15
  size_t off = (size_t(b) * 24 + h) * 16 + lane;
  float v = (lane < 16) ? (bf16_to_f32_u16(rel_bf16[off]) * bf16_to_f32_u16(rel_scale[h * 16 + lane])) : 0.0f;
  float tot = warp_sum32(v * v);
  if (lane < 16) {
    float mult = clip_thresh / (sqrtf(tot) + 1e-6f);
    if (mult > 1.0f) mult = 1.0f;
    float out = v * mult;
    if (is_global) {
      out = bf16_to_f32_u16(f32_to_bf16_u16(out));
      float ratio = float(positions[b] + 1) / log_floor;
      float tau = (ratio > 1.0f) ? (1.0f + log_alpha * logf(ratio)) : 1.0f;
      out *= tau;
    }
    rel_bf16[off] = f32_to_bf16_u16(out);
  }
}

__global__ __launch_bounds__(128) void kv_prep_write_kernel(
    uint16_t *__restrict__ k_bf16,           // [B, 8, 128] in/out
    uint16_t *__restrict__ v_bf16,           // [B, 8, 128] in/out
    uint16_t *__restrict__ k_ring,           // optional [ring_cap, 8, 128] bf16
    uint16_t *__restrict__ v_ring,           // optional [ring_cap, 8, 128] bf16
    const int32_t *__restrict__ positions,   // [B]
    int ring_cap, float k_clip, float rms_eps, size_t kv_stream_stride, const int32_t *__restrict__ slot_ids)
{
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x; // 0..127
  const int warp = d >> 5;
  const int lane = d & 31;

  size_t off = (size_t(b) * 8 + h) * 128 + d;
  float kv = bf16_to_f32_u16(k_bf16[off]);
  float vv = bf16_to_f32_u16(v_bf16[off]);

  float ksq = warp_sum32(kv * kv);
  float vsq = warp_sum32(vv * vv);
  __shared__ float s_k[4], s_v[4];
  if (lane == 0) { s_k[warp] = ksq; s_v[warp] = vsq; }
  __syncthreads();

  float k_mult = k_clip / (sqrtf(s_k[0] + s_k[1] + s_k[2] + s_k[3]) + 1e-6f);
  if (k_mult > 1.0f) k_mult = 1.0f;
  float v_inv = rsqrtf((s_v[0] + s_v[1] + s_v[2] + s_v[3]) * (1.0f / 128.0f) + rms_eps);

  uint16_t ko = f32_to_bf16_u16(kv * k_mult);
  uint16_t vo = f32_to_bf16_u16(vv * v_inv);
  k_bf16[off] = ko;
  v_bf16[off] = vo;

  if (k_ring != nullptr) {
    int slot = positions[b] % ring_cap;
    size_t roff = size_t(slot_ids ? slot_ids[b] : b) * kv_stream_stride + (size_t(slot) * 8 + h) * 128 + d;
    k_ring[roff] = ko;
    v_ring[roff] = vo;
  }
}

// Fused Q + Rel L2-clip & scale in ONE launch (dim3(B, 24), dim3(128)): saves 48 launches/token!
__global__ __launch_bounds__(128) void q_rel_prep_kernel(
    uint16_t *__restrict__ q_bf16,           // [B, 24, 128] in-place
    const uint16_t *__restrict__ q_scale,    // [24, 128]
    uint16_t *__restrict__ rel_bf16,         // [B, 24, 16] in-place
    const uint16_t *__restrict__ rel_scale,  // [24, 16]
    const int32_t *__restrict__ positions,   // [B]
    float q_clip, float rel_clip, int is_global, float log_floor, float log_alpha)
{
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x; // 0..127
  const int warp = d >> 5;
  const int lane = d & 31;

  float tau = 1.0f;
  if (is_global) {
    float ratio = float(positions[b] + 1) / log_floor;
    if (ratio > 1.0f) tau = 1.0f + log_alpha * logf(ratio);
  }

  size_t qoff = (size_t(b) * 24 + h) * 128 + d;
  float qv = bf16_to_f32_u16(q_bf16[qoff]) * bf16_to_f32_u16(q_scale[h * 128 + d]);
  float qsq = warp_sum32(qv * qv);
  __shared__ float s_w[4];
  if (lane == 0) s_w[warp] = qsq;
  __syncthreads();
  float qm = q_clip / (sqrtf(s_w[0] + s_w[1] + s_w[2] + s_w[3]) + 1e-6f);
  if (qm > 1.0f) qm = 1.0f;
  float qout = qv * qm;
  if (is_global) qout = bf16_to_f32_u16(f32_to_bf16_u16(qout)) * tau;
  q_bf16[qoff] = f32_to_bf16_u16(qout);

  if (warp == 0) {
    size_t roff = (size_t(b) * 24 + h) * 16 + lane;
    float rv = (lane < 16) ? (bf16_to_f32_u16(rel_bf16[roff]) * bf16_to_f32_u16(rel_scale[h * 16 + lane])) : 0.0f;
    float rtot = warp_sum32(rv * rv);
    if (lane < 16) {
      float rm = rel_clip / (sqrtf(rtot) + 1e-6f);
      if (rm > 1.0f) rm = 1.0f;
      float rout = rv * rm;
      if (is_global) rout = bf16_to_f32_u16(f32_to_bf16_u16(rout)) * tau;
      rel_bf16[roff] = f32_to_bf16_u16(rout);
    }
  }
}

__device__ __forceinline__ float warp_max32(float v) {
  v = fmaxf(v, gpu_shfl_xor32(v, 16));
  v = fmaxf(v, gpu_shfl_xor32(v, 8));
  v = fmaxf(v, gpu_shfl_xor32(v, 4));
  v = fmaxf(v, gpu_shfl_xor32(v, 2));
  v = fmaxf(v, gpu_shfl_xor32(v, 1));
  return v;
}

// Fused Sliding K/V ShortConv4 + L2Clip/RMSNorm + Ring Write (dim3(8), dim3(128)):
// replaces 3 launches & eliminates ws.k_conv/ws.v_conv DRAM traffic on all 40 sliding visits!
__global__ __launch_bounds__(128) void sliding_kv_conv_prep_write_kernel(
    const uint16_t *__restrict__ k_in,       // [B, 8, 128]
    const uint16_t *__restrict__ v_in,       // [B, 8, 128]
    const float *__restrict__ k_w,           // [1024, 4]
    const float *__restrict__ v_w,           // [1024, 4]
    float *__restrict__ k_hist,              // [3, 1024]
    float *__restrict__ v_hist,              // [3, 1024]
    uint16_t *__restrict__ k_ring,           // [ring_cap, 8, 128]
    uint16_t *__restrict__ v_ring,           // [ring_cap, 8, 128]
    const int32_t *__restrict__ positions,   // [B]
    float *__restrict__ cap_k,               // optional [B+3, 1024]
    float *__restrict__ cap_v,               // optional [B+3, 1024]
    int B, int ring_cap, float k_clip, float rms_eps, const int32_t *__restrict__ slot_ids)
{
  const int s = blockIdx.y;
  const int end = gridDim.y > 1 ? s + 1 : B;
  k_hist += size_t(slot_ids ? slot_ids[s] : s) * 3 * 1024;
  v_hist += size_t(slot_ids ? slot_ids[s] : s) * 3 * 1024;
  k_ring += size_t(slot_ids ? slot_ids[s] : s) * ring_cap * 1024;
  v_ring += size_t(slot_ids ? slot_ids[s] : s) * ring_cap * 1024;
  const int h = blockIdx.x;   // 0..7
  const int d = threadIdx.x;  // 0..127
  const int c = h * 128 + d;
  const int warp = d >> 5;
  const int lane = d & 31;

  constexpr float kInvSqrt5 = 0.4472135954999579f;
  float kh0 = k_hist[0 * 1024 + c], kh1 = k_hist[1 * 1024 + c], kh2 = k_hist[2 * 1024 + c];
  float vh0 = v_hist[0 * 1024 + c], vh1 = v_hist[1 * 1024 + c], vh2 = v_hist[2 * 1024 + c];
  const float kw0 = k_w[c * 4 + 0], kw1 = k_w[c * 4 + 1], kw2 = k_w[c * 4 + 2], kw3 = k_w[c * 4 + 3];
  const float vw0 = v_w[c * 4 + 0], vw1 = v_w[c * 4 + 1], vw2 = v_w[c * 4 + 2], vw3 = v_w[c * 4 + 3];

  if (cap_k) { cap_k[0 * 1024 + c] = kh0; cap_k[1 * 1024 + c] = kh1; cap_k[2 * 1024 + c] = kh2; }
  if (cap_v) { cap_v[0 * 1024 + c] = vh0; cap_v[1 * 1024 + c] = vh1; cap_v[2 * 1024 + c] = vh2; }

  __shared__ float s_k[4], s_v[4];
  for (int b = s; b < end; ++b) {
    size_t off = size_t(b) * 1024 + c;
    float kx = bf16_to_f32_u16(k_in[off]);
    float vx = bf16_to_f32_u16(v_in[off]);
    if (cap_k) cap_k[size_t(b + 3) * 1024 + c] = kx;
    if (cap_v) cap_v[size_t(b + 3) * 1024 + c] = vx;

    float kc = bf16_to_f32_u16(f32_to_bf16_u16((fmaf(kh0, kw0, fmaf(kh1, kw1, fmaf(kh2, kw2, kx * kw3))) + kx) * kInvSqrt5));
    float vc = bf16_to_f32_u16(f32_to_bf16_u16((fmaf(vh0, vw0, fmaf(vh1, vw1, fmaf(vh2, vw2, vx * vw3))) + vx) * kInvSqrt5));
    kh0 = kh1; kh1 = kh2; kh2 = kx;
    vh0 = vh1; vh1 = vh2; vh2 = vx;

    float ksq = warp_sum32(kc * kc);
    float vsq = warp_sum32(vc * vc);
    if (lane == 0) { s_k[warp] = ksq; s_v[warp] = vsq; }
    __syncthreads();

    float k_mult = k_clip / (sqrtf(s_k[0] + s_k[1] + s_k[2] + s_k[3]) + 1e-6f);
    if (k_mult > 1.0f) k_mult = 1.0f;
    float v_inv = rsqrtf((s_v[0] + s_v[1] + s_v[2] + s_v[3]) * (1.0f / 128.0f) + rms_eps);

    int slot = positions[b] % ring_cap;
    size_t roff = size_t(slot) * 1024 + c;
    k_ring[roff] = f32_to_bf16_u16(kc * k_mult);
    v_ring[roff] = f32_to_bf16_u16(vc * v_inv);
    __syncthreads();
  }

  k_hist[0 * 1024 + c] = kh0; k_hist[1 * 1024 + c] = kh1; k_hist[2 * 1024 + c] = kh2;
  v_hist[0 * 1024 + c] = vh0; v_hist[1 * 1024 + c] = vh1; v_hist[2 * 1024 + c] = vh2;
}

// Fused Sliding K/V ShortConv4 + L2Clip/RMSNorm + Symmetric INT8 Ring Write (dim3(8, num_streams), dim3(128)):
// Stores per-head-token int8 K/V (128 B each) + packed FP16 (k_scale, v_scale) in uint32_t (4 B)
// -> 260 B/head-tok vs 512 B BF16 (1.97x smaller VRAM and HBM read traffic).
__global__ __launch_bounds__(128) void sliding_kv_conv_prep_write_int8_kernel(
    const uint16_t *__restrict__ k_in,       // [B, 8, 128]
    const uint16_t *__restrict__ v_in,       // [B, 8, 128]
    const float *__restrict__ k_w,           // [1024, 4]
    const float *__restrict__ v_w,           // [1024, 4]
    float *__restrict__ k_hist,              // [3, 1024]
    float *__restrict__ v_hist,              // [3, 1024]
    int8_t *__restrict__ k_ring_i8,          // [ring_cap, 8, 128]
    int8_t *__restrict__ v_ring_i8,          // [ring_cap, 8, 128]
    uint32_t *__restrict__ kv_scales,        // [ring_cap, 8] packed __half2(k_scale, v_scale)
    const int32_t *__restrict__ positions,   // [B]
    float *__restrict__ cap_k,               // optional [B+3, 1024]
    float *__restrict__ cap_v,               // optional [B+3, 1024]
    int B, int ring_cap, float k_clip, float rms_eps, const int32_t *__restrict__ slot_ids)
{
  const int s = blockIdx.y;
  const int end = gridDim.y > 1 ? s + 1 : B;
  const size_t phys_s = size_t(slot_ids ? slot_ids[s] : s);
  k_hist += phys_s * 3 * 1024;
  v_hist += phys_s * 3 * 1024;
  k_ring_i8 += phys_s * ring_cap * 1024;
  v_ring_i8 += phys_s * ring_cap * 1024;
  kv_scales += phys_s * ring_cap * 8;
  const int h = blockIdx.x;   // 0..7
  const int d = threadIdx.x;  // 0..127
  const int c = h * 128 + d;
  const int warp = d >> 5;
  const int lane = d & 31;

  constexpr float kInvSqrt5 = 0.4472135954999579f;
  float kh0 = k_hist[0 * 1024 + c], kh1 = k_hist[1 * 1024 + c], kh2 = k_hist[2 * 1024 + c];
  float vh0 = v_hist[0 * 1024 + c], vh1 = v_hist[1 * 1024 + c], vh2 = v_hist[2 * 1024 + c];
  const float kw0 = k_w[c * 4 + 0], kw1 = k_w[c * 4 + 1], kw2 = k_w[c * 4 + 2], kw3 = k_w[c * 4 + 3];
  const float vw0 = v_w[c * 4 + 0], vw1 = v_w[c * 4 + 1], vw2 = v_w[c * 4 + 2], vw3 = v_w[c * 4 + 3];

  if (cap_k) { cap_k[0 * 1024 + c] = kh0; cap_k[1 * 1024 + c] = kh1; cap_k[2 * 1024 + c] = kh2; }
  if (cap_v) { cap_v[0 * 1024 + c] = vh0; cap_v[1 * 1024 + c] = vh1; cap_v[2 * 1024 + c] = vh2; }

  __shared__ float s_k[4], s_v[4];
  __shared__ float s_kmax[4], s_vmax[4];
  for (int b = s; b < end; ++b) {
    size_t off = size_t(b) * 1024 + c;
    float kx = bf16_to_f32_u16(k_in[off]);
    float vx = bf16_to_f32_u16(v_in[off]);
    if (cap_k) cap_k[size_t(b + 3) * 1024 + c] = kx;
    if (cap_v) cap_v[size_t(b + 3) * 1024 + c] = vx;

    float kc = bf16_to_f32_u16(f32_to_bf16_u16((fmaf(kh0, kw0, fmaf(kh1, kw1, fmaf(kh2, kw2, kx * kw3))) + kx) * kInvSqrt5));
    float vc = bf16_to_f32_u16(f32_to_bf16_u16((fmaf(vh0, vw0, fmaf(vh1, vw1, fmaf(vh2, vw2, vx * vw3))) + vx) * kInvSqrt5));
    kh0 = kh1; kh1 = kh2; kh2 = kx;
    vh0 = vh1; vh1 = vh2; vh2 = vx;

    float ksq = warp_sum32(kc * kc);
    float vsq = warp_sum32(vc * vc);
    if (lane == 0) { s_k[warp] = ksq; s_v[warp] = vsq; }
    __syncthreads();

    float k_mult = k_clip / (sqrtf(s_k[0] + s_k[1] + s_k[2] + s_k[3]) + 1e-6f);
    if (k_mult > 1.0f) k_mult = 1.0f;
    float v_inv = rsqrtf((s_v[0] + s_v[1] + s_v[2] + s_v[3]) * (1.0f / 128.0f) + rms_eps);

    float kv_f = kc * k_mult;
    float vv_f = vc * v_inv;
    float km = warp_max32(fabsf(kv_f));
    float vm = warp_max32(fabsf(vv_f));
    if (lane == 0) { s_kmax[warp] = km; s_vmax[warp] = vm; }
    __syncthreads();

    float k_abs = fmaxf(fmaxf(s_kmax[0], s_kmax[1]), fmaxf(s_kmax[2], s_kmax[3]));
    float v_abs = fmaxf(fmaxf(s_vmax[0], s_vmax[1]), fmaxf(s_vmax[2], s_vmax[3]));
    __half k_sc_h = __float2half(k_abs * (1.0f / 127.0f));
    __half v_sc_h = __float2half(v_abs * (1.0f / 127.0f));
    float k_sc_q = __half2float(k_sc_h);
    float v_sc_q = __half2float(v_sc_h);
    float inv_k = (k_sc_q > 0.0f) ? (1.0f / k_sc_q) : 0.0f;
    float inv_v = (v_sc_q > 0.0f) ? (1.0f / v_sc_q) : 0.0f;

    int slot = positions[b] % ring_cap;
    size_t roff = size_t(slot) * 1024 + c;
    int qk = int(rintf(fmaxf(-127.0f, fminf(127.0f, kv_f * inv_k))));
    int qv = int(rintf(fmaxf(-127.0f, fminf(127.0f, vv_f * inv_v))));
    k_ring_i8[roff] = static_cast<int8_t>(qk);
    v_ring_i8[roff] = static_cast<int8_t>(qv);
    if (d == 0) {
      kv_scales[size_t(slot) * 8 + h] =
          uint32_t(__half_as_ushort(k_sc_h)) | (uint32_t(__half_as_ushort(v_sc_h)) << 16);
    }
    __syncthreads();
  }

  k_hist[0 * 1024 + c] = kh0; k_hist[1 * 1024 + c] = kh1; k_hist[2 * 1024 + c] = kh2;
  v_hist[0 * 1024 + c] = vh0; v_hist[1 * 1024 + c] = vh1; v_hist[2 * 1024 + c] = vh2;
}

// Fused Post-QKV Prep for all 40 Sliding Visits: combines q_rel_prep + rel_bias_proj
// (eliminating rel_buf global round-trip!) + sliding_kv_conv_prep_write (BF16 or INT8)
// + attn_sink_proj into ONE 128-thread CUDA launch (160 launches -> 40 launches/token!).
template <bool INT8_SLIDING, int TILE_R, int TILE_B>
__global__ __launch_bounds__(128) void post_qkv_sliding_prep_kernel(
    uint16_t *__restrict__ q_bf16,           // [B, 24, 128] in-place
    const uint16_t *__restrict__ q_scale,    // [24, 128]
    const uint16_t *__restrict__ rel_bf16,   // [B, 24, 16] read-only (stays in SMEM!)
    const uint16_t *__restrict__ rel_scale,  // [24, 16]
    const uint16_t *__restrict__ rel_proj,   // [16, 1024]
    uint16_t *__restrict__ bias_tbl,         // [B, 24, 1024]
    const uint16_t *__restrict__ norm_bf16,  // [B, H=2304]
    const uint16_t *__restrict__ sink_w,     // [24, H=2304]
    uint16_t *__restrict__ sinks_out,        // [B, 24]
    const uint16_t *__restrict__ k_in,       // [B, 8, 128]
    const uint16_t *__restrict__ v_in,       // [B, 8, 128]
    const float *__restrict__ k_w,           // [1024, 4]
    const float *__restrict__ v_w,           // [1024, 4]
    float *__restrict__ k_hist,              // [num_streams, 3, 1024]
    float *__restrict__ v_hist,              // [num_streams, 3, 1024]
    void *__restrict__ k_ring_ptr,           // uint16_t* (BF16) or int8_t* (INT8)
    void *__restrict__ v_ring_ptr,           // uint16_t* (BF16) or int8_t* (INT8)
    uint32_t *__restrict__ kv_scales,        // [num_streams, ring_cap, 8] (INT8 only)
    const int32_t *__restrict__ positions,   // [B]
    float *__restrict__ cap_k,               // optional [B+3, 1024]
    float *__restrict__ cap_v,               // optional [B+3, 1024]
    int B, int H, int ring_cap, int num_streams,
    float q_clip, float rel_clip, float rms_eps,
    const int32_t *__restrict__ slot_ids)
{
  const int total_qr = B * 24;
  const int n_qr_ctas = (total_qr + TILE_R - 1) / TILE_R;
  const int kv_streams = (num_streams > 1) ? num_streams : 1;
  const int n_kv_ctas = 8 * kv_streams;
  const int b_tiles = (B + TILE_B - 1) / TILE_B;
  const int bid = blockIdx.x;
  const int tid = threadIdx.x; // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (bid < n_qr_ctas) {
    // Job 0: Fused q_rel_prep + rel_bias_proj for TILE_R (b, h) rows!
    const int r0 = bid * TILE_R;
    const int nr = (r0 + TILE_R <= total_qr) ? TILE_R : (total_qr - r0);
    __shared__ float s_w[4];
    __shared__ float s_rel[TILE_R][16];
    for (int tr = 0; tr < nr; ++tr) {
      const int row_idx = r0 + tr;
      const int h = row_idx % 24;
      size_t qoff = size_t(row_idx) * 128 + tid;
      float qv = bf16_to_f32_u16(q_bf16[qoff]) * bf16_to_f32_u16(q_scale[h * 128 + tid]);
      float qsq = warp_sum32(qv * qv);
      if (lane == 0) s_w[warp] = qsq;
      __syncthreads();
      float qm = q_clip / (sqrtf(s_w[0] + s_w[1] + s_w[2] + s_w[3]) + 1e-6f);
      if (qm > 1.0f) qm = 1.0f;
      q_bf16[qoff] = f32_to_bf16_u16(qv * qm);

      if (warp == 0) {
        size_t roff = size_t(row_idx) * 16 + lane;
        float rv = (lane < 16) ? (bf16_to_f32_u16(rel_bf16[roff]) * bf16_to_f32_u16(rel_scale[h * 16 + lane])) : 0.0f;
        float rtot = warp_sum32(rv * rv);
        if (lane < 16) {
          float rm = rel_clip / (sqrtf(rtot) + 1e-6f);
          if (rm > 1.0f) rm = 1.0f;
          // Round through BF16 to stay bit-exact with separate q_rel_prep + rel_bias_proj.
          s_rel[tr][lane] = bf16_to_f32_u16(f32_to_bf16_u16(rv * rm));
        }
      }
      __syncthreads();
    }

    float acc[TILE_R][8];
    #pragma unroll
    for (int tr = 0; tr < TILE_R; ++tr)
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc[tr][j] = 0.0f;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      uint4 pv = reinterpret_cast<const uint4 *>(rel_proj + size_t(k) * 1024)[tid];
      float p0 = __uint_as_float(pv.x << 16), p1 = __uint_as_float(pv.x & 0xFFFF0000u);
      float p2 = __uint_as_float(pv.y << 16), p3 = __uint_as_float(pv.y & 0xFFFF0000u);
      float p4 = __uint_as_float(pv.z << 16), p5 = __uint_as_float(pv.z & 0xFFFF0000u);
      float p6 = __uint_as_float(pv.w << 16), p7 = __uint_as_float(pv.w & 0xFFFF0000u);
      #pragma unroll
      for (int tr = 0; tr < TILE_R; ++tr) {
        if (tr < nr) {
          float rv = s_rel[tr][k];
          acc[tr][0] = fmaf(rv, p0, acc[tr][0]); acc[tr][1] = fmaf(rv, p1, acc[tr][1]);
          acc[tr][2] = fmaf(rv, p2, acc[tr][2]); acc[tr][3] = fmaf(rv, p3, acc[tr][3]);
          acc[tr][4] = fmaf(rv, p4, acc[tr][4]); acc[tr][5] = fmaf(rv, p5, acc[tr][5]);
          acc[tr][6] = fmaf(rv, p6, acc[tr][6]); acc[tr][7] = fmaf(rv, p7, acc[tr][7]);
        }
      }
    }
    #pragma unroll
    for (int tr = 0; tr < TILE_R; ++tr) {
      if (tr < nr) {
        uint4 ov;
        ov.x = uint32_t(f32_to_bf16_u16(acc[tr][0])) | (uint32_t(f32_to_bf16_u16(acc[tr][1])) << 16);
        ov.y = uint32_t(f32_to_bf16_u16(acc[tr][2])) | (uint32_t(f32_to_bf16_u16(acc[tr][3])) << 16);
        ov.z = uint32_t(f32_to_bf16_u16(acc[tr][4])) | (uint32_t(f32_to_bf16_u16(acc[tr][5])) << 16);
        ov.w = uint32_t(f32_to_bf16_u16(acc[tr][6])) | (uint32_t(f32_to_bf16_u16(acc[tr][7])) << 16);
        reinterpret_cast<uint4 *>(bias_tbl + size_t(r0 + tr) * 1024)[tid] = ov;
      }
    }
    return;
  }

  if (bid < n_qr_ctas + n_kv_ctas) {
    // Job 1: Sliding KV conv + prep + ring write (BF16 or INT8).
    const int kvid = bid - n_qr_ctas;
    const int h = kvid & 7;
    const int s = kvid >> 3;
    const int end = (kv_streams > 1) ? (s + 1) : B;
    const size_t phys_s = size_t(slot_ids ? slot_ids[s] : s);
    k_hist += phys_s * 3 * 1024;
    v_hist += phys_s * 3 * 1024;
    const int c = h * 128 + tid;
    constexpr float kInvSqrt5 = 0.4472135954999579f;
    float kh0 = k_hist[0 * 1024 + c], kh1 = k_hist[1 * 1024 + c], kh2 = k_hist[2 * 1024 + c];
    float vh0 = v_hist[0 * 1024 + c], vh1 = v_hist[1 * 1024 + c], vh2 = v_hist[2 * 1024 + c];
    const float kw0 = k_w[c * 4 + 0], kw1 = k_w[c * 4 + 1], kw2 = k_w[c * 4 + 2], kw3 = k_w[c * 4 + 3];
    const float vw0 = v_w[c * 4 + 0], vw1 = v_w[c * 4 + 1], vw2 = v_w[c * 4 + 2], vw3 = v_w[c * 4 + 3];
    if (cap_k) { cap_k[0 * 1024 + c] = kh0; cap_k[1 * 1024 + c] = kh1; cap_k[2 * 1024 + c] = kh2; }
    if (cap_v) { cap_v[0 * 1024 + c] = vh0; cap_v[1 * 1024 + c] = vh1; cap_v[2 * 1024 + c] = vh2; }

    __shared__ float s_k[4], s_v[4], s_kmax[4], s_vmax[4];
    for (int b = s; b < end; ++b) {
      size_t off = size_t(b) * 1024 + c;
      float kx = bf16_to_f32_u16(k_in[off]);
      float vx = bf16_to_f32_u16(v_in[off]);
      if (cap_k) cap_k[size_t(b + 3) * 1024 + c] = kx;
      if (cap_v) cap_v[size_t(b + 3) * 1024 + c] = vx;
      float kc = bf16_to_f32_u16(f32_to_bf16_u16((fmaf(kh0, kw0, fmaf(kh1, kw1, fmaf(kh2, kw2, kx * kw3))) + kx) * kInvSqrt5));
      float vc = bf16_to_f32_u16(f32_to_bf16_u16((fmaf(vh0, vw0, fmaf(vh1, vw1, fmaf(vh2, vw2, vx * vw3))) + vx) * kInvSqrt5));
      kh0 = kh1; kh1 = kh2; kh2 = kx;
      vh0 = vh1; vh1 = vh2; vh2 = vx;

      float ksq = warp_sum32(kc * kc);
      float vsq = warp_sum32(vc * vc);
      if (lane == 0) { s_k[warp] = ksq; s_v[warp] = vsq; }
      __syncthreads();
      float k_mult = q_clip / (sqrtf(s_k[0] + s_k[1] + s_k[2] + s_k[3]) + 1e-6f);
      if (k_mult > 1.0f) k_mult = 1.0f;
      float v_inv = rsqrtf((s_v[0] + s_v[1] + s_v[2] + s_v[3]) * (1.0f / 128.0f) + rms_eps);
      int slot = positions[b] % ring_cap;
      size_t roff = phys_s * ring_cap * 1024 + size_t(slot) * 1024 + c;
      if constexpr (INT8_SLIDING) {
        float kv_f = kc * k_mult;
        float vv_f = vc * v_inv;
        float km = warp_max32(fabsf(kv_f));
        float vm = warp_max32(fabsf(vv_f));
        if (lane == 0) { s_kmax[warp] = km; s_vmax[warp] = vm; }
        __syncthreads();
        float k_abs = fmaxf(fmaxf(s_kmax[0], s_kmax[1]), fmaxf(s_kmax[2], s_kmax[3]));
        float v_abs = fmaxf(fmaxf(s_vmax[0], s_vmax[1]), fmaxf(s_vmax[2], s_vmax[3]));
        __half k_sc_h = __float2half(k_abs * (1.0f / 127.0f));
        __half v_sc_h = __float2half(v_abs * (1.0f / 127.0f));
        float k_sc_q = __half2float(k_sc_h), v_sc_q = __half2float(v_sc_h);
        float inv_k = (k_sc_q > 0.0f) ? (1.0f / k_sc_q) : 0.0f;
        float inv_v = (v_sc_q > 0.0f) ? (1.0f / v_sc_q) : 0.0f;
        reinterpret_cast<int8_t *>(k_ring_ptr)[roff] = static_cast<int8_t>(int(rintf(fmaxf(-127.0f, fminf(127.0f, kv_f * inv_k)))));
        reinterpret_cast<int8_t *>(v_ring_ptr)[roff] = static_cast<int8_t>(int(rintf(fmaxf(-127.0f, fminf(127.0f, vv_f * inv_v)))));
        if (tid == 0) {
          kv_scales[phys_s * ring_cap * 8 + size_t(slot) * 8 + h] =
              uint32_t(__half_as_ushort(k_sc_h)) | (uint32_t(__half_as_ushort(v_sc_h)) << 16);
        }
      } else {
        reinterpret_cast<uint16_t *>(k_ring_ptr)[roff] = f32_to_bf16_u16(kc * k_mult);
        reinterpret_cast<uint16_t *>(v_ring_ptr)[roff] = f32_to_bf16_u16(vc * v_inv);
      }
      __syncthreads();
    }
    k_hist[0 * 1024 + c] = kh0; k_hist[1 * 1024 + c] = kh1; k_hist[2 * 1024 + c] = kh2;
    v_hist[0 * 1024 + c] = vh0; v_hist[1 * 1024 + c] = vh1; v_hist[2 * 1024 + c] = vh2;
    return;
  }

  // Job 2: attn_sink_proj [B, H] @ [24, H]^T
  const int skid = bid - (n_qr_ctas + n_kv_ctas);
  const int r = skid % 24;
  const int b0 = (skid / 24) * TILE_B;
  const int nb = (b0 + TILE_B <= B) ? TILE_B : (B - b0);
  if (b0 >= B || nb <= 0 || skid >= 24 * b_tiles) return;

  const uint4 *w4 = reinterpret_cast<const uint4 *>(sink_w + size_t(r) * H);
  const int n_u4 = H >> 3;
  const uint4 *x4_base = reinterpret_cast<const uint4 *>(norm_bf16 + size_t(b0) * H);
  float acc[TILE_B];
  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) acc[tb] = 0.0f;
  for (int i = tid; i < n_u4; i += 128) {
    uint4 wv = w4[i];
    float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xFFFF0000u);
    float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xFFFF0000u);
    float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xFFFF0000u);
    float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xFFFF0000u);
    #pragma unroll
    for (int tb = 0; tb < TILE_B; ++tb) {
      if (tb < nb) {
        uint4 xv = x4_base[size_t(tb) * n_u4 + i];
        float a = acc[tb];
        a = fmaf(__uint_as_float(xv.x << 16), w0, a);
        a = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), w1, a);
        a = fmaf(__uint_as_float(xv.y << 16), w2, a);
        a = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), w3, a);
        a = fmaf(__uint_as_float(xv.z << 16), w4f, a);
        a = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), w5, a);
        a = fmaf(__uint_as_float(xv.w << 16), w6, a);
        a = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), w7, a);
        acc[tb] = a;
      }
    }
  }
  __shared__ float s_w[TILE_B][4];
  #pragma unroll
  for (int tb = 0; tb < TILE_B; ++tb) {
    if (tb < nb) {
      float sum = warp_sum32(acc[tb]);
      if (lane == 0) s_w[tb][warp] = sum;
    }
  }
  __syncthreads();
  if (tid < nb)
    sinks_out[size_t(b0 + tid) * 24 + r] = f32_to_bf16_u16(s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3]);
}

// ============================================================================
// 6. Direct Sliding-Ring GQA-3 Attention (Zero Gather / Repeat / Barrier-Free!)
// ============================================================================

__device__ __forceinline__ int next_ring_slot_fast(int slot, int ring_step, int ring_cap) {
  slot += ring_step;
  return (slot >= ring_cap) ? (slot - ring_cap) : slot;
}

template <bool FUSED_SINGLE_SPLIT = false>
__global__ __launch_bounds__(128, 4) void sliding_attn_split_gqa3_kernel(
    const uint16_t *__restrict__ q_bf16,     // [B, 24, 128]
    const uint16_t *__restrict__ k_ring,     // [ring_cap, 8, 128]
    const uint16_t *__restrict__ v_ring,     // [ring_cap, 8, 128]
    const uint16_t *__restrict__ rel_bias,   // [B, 24, 1024]
    const uint16_t *__restrict__ sinks,      // [B, 24] bf16 (used when FUSED_SINGLE_SPLIT)
    const uint16_t *__restrict__ gate,       // [B, 24, 128] bf16 (used when FUSED_SINGLE_SPLIT)
    const int32_t *__restrict__ positions,   // [B]
    float *__restrict__ part_m,              // [B, 24, num_splits]
    float *__restrict__ part_l,              // [B, 24, num_splits]
    float *__restrict__ part_o,              // [B, 24, num_splits, 128]
    uint16_t *__restrict__ out_bf16,         // [B, 24, 128] bf16 (used when FUSED_SINGLE_SPLIT)
    int ring_cap, int window_size, int num_splits, size_t kv_stream_stride, const int32_t *__restrict__ slot_ids)
{
  const int b = blockIdx.x;
  const int hkv = blockIdx.y;
  const int sp = FUSED_SINGLE_SPLIT ? 0 : blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31 -> contiguous dims 4*lane + {0, 1, 2, 3}

  constexpr float kSmScale = 0.08838834764831845f; // 1 / sqrt(128)
  const int qp = positions[b];
  const int t_lo = (qp - window_size + 1 > 0) ? (qp - window_size + 1) : 0;
  int sp_start, sp_end;
  if constexpr (FUSED_SINGLE_SPLIT) {
    sp_start = t_lo;
    sp_end = qp + 1;
  } else {
    const int total_len = qp - t_lo + 1;
    const int per_sp = (total_len + num_splits - 1) / num_splits;
    sp_start = t_lo + sp * per_sp;
    sp_end = (sp_start + per_sp < qp + 1) ? (sp_start + per_sp) : (qp + 1);
    if (sp_start >= sp_end) {
      if (tid < 3) {
        size_t ml_off = (size_t(b) * 24 + (hkv * 3 + tid)) * num_splits + sp;
        part_m[ml_off] = -INFINITY;
        part_l[ml_off] = 0.0f;
      }
      return;
    }
  }

  // Coalesced 64-bit loads: each lane owns 4 contiguous BF16 dims (256 B/warp).
  float qv[3][4];
  #pragma unroll
  for (int g = 0; g < 3; ++g) {
    const uint16_t *qp_ptr = q_bf16 + (size_t(b) * 24 + (hkv * 3 + g)) * 128;
    uint2 qu = reinterpret_cast<const uint2 *>(qp_ptr)[lane];
    qv[g][0] = bf16_to_f32_u16(uint16_t(qu.x))         * kSmScale;
    qv[g][1] = bf16_to_f32_u16(uint16_t(qu.x >> 16))   * kSmScale;
    qv[g][2] = bf16_to_f32_u16(uint16_t(qu.y))         * kSmScale;
    qv[g][3] = bf16_to_f32_u16(uint16_t(qu.y >> 16))   * kSmScale;
  }

  float m[3] = {-1e38f, -1e38f, -1e38f};
  float l[3] = {0.0f, 0.0f, 0.0f};
  float acc[3][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

  const uint16_t *rb0 = rel_bias + (size_t(b) * 24 + (hkv * 3 + 0)) * 1024;
  const uint16_t *rb1 = rel_bias + (size_t(b) * 24 + (hkv * 3 + 1)) * 1024;
  const uint16_t *rb2 = rel_bias + (size_t(b) * 24 + (hkv * 3 + 2)) * 1024;

  // Hoist stream base and head offset once; step ring slot without inner-loop modulo.
  const size_t stream_base = size_t(slot_ids ? slot_ids[b] : b) * kv_stream_stride + size_t(hkv) * 128;
  const uint16_t *k_base = k_ring + stream_base;
  const uint16_t *v_base = v_ring + stream_base;

  // Barrier-free software-pipelined loop: 4 warps stride over tokens (t = sp_start + warp, +4, ...),
  // issuing the next token's coalesced uint2 K/V loads ahead of the current token's math.
  const int ring_step = (ring_cap >= 4) ? 4 : (4 % ring_cap);
  int t = sp_start + warp;
  if (t < sp_end) {
    int slot = t % ring_cap;
    size_t off_cur = size_t(slot) * 1024;
    uint2 ku_cur = reinterpret_cast<const uint2 *>(k_base + off_cur)[lane];
    uint2 vu_cur = reinterpret_cast<const uint2 *>(v_base + off_cur)[lane];
    int dist_cur = qp - t;

    for (;;) {
      int t_next = t + 4;
      bool has_next = (t_next < sp_end);
      int slot_next = 0;
      uint2 ku_next = {0u, 0u};
      uint2 vu_next = {0u, 0u};
      if (has_next) {
        slot_next = next_ring_slot_fast(slot, ring_step, ring_cap);
        size_t off_next = size_t(slot_next) * 1024;
        ku_next = reinterpret_cast<const uint2 *>(k_base + off_next)[lane];
        vu_next = reinterpret_cast<const uint2 *>(v_base + off_next)[lane];
      }

      float k0 = bf16_to_f32_u16(uint16_t(ku_cur.x));
      float k1 = bf16_to_f32_u16(uint16_t(ku_cur.x >> 16));
      float k2 = bf16_to_f32_u16(uint16_t(ku_cur.y));
      float k3 = bf16_to_f32_u16(uint16_t(ku_cur.y >> 16));

      float v0 = bf16_to_f32_u16(uint16_t(vu_cur.x));
      float v1 = bf16_to_f32_u16(uint16_t(vu_cur.x >> 16));
      float v2 = bf16_to_f32_u16(uint16_t(vu_cur.y));
      float v3 = bf16_to_f32_u16(uint16_t(vu_cur.y >> 16));

      float rb[3] = {0.0f, 0.0f, 0.0f};
      if (unsigned(dist_cur) < 1024u) {
        rb[0] = bf16_to_f32_u16(rb0[dist_cur]);
        rb[1] = bf16_to_f32_u16(rb1[dist_cur]);
        rb[2] = bf16_to_f32_u16(rb2[dist_cur]);
      }

      #pragma unroll
      for (int g = 0; g < 3; ++g) {
        float dot = fmaf(qv[g][0], k0, fmaf(qv[g][1], k1, fmaf(qv[g][2], k2, qv[g][3] * k3)));
        float sc = warp_sum32(dot) + rb[g];
        float mn = (sc > m[g]) ? sc : m[g];
        float alpha = expf(m[g] - mn);
        float p = expf(sc - mn);
        l[g] = fmaf(l[g], alpha, p);
        acc[g][0] = fmaf(acc[g][0], alpha, p * v0);
        acc[g][1] = fmaf(acc[g][1], alpha, p * v1);
        acc[g][2] = fmaf(acc[g][2], alpha, p * v2);
        acc[g][3] = fmaf(acc[g][3], alpha, p * v3);
        m[g] = mn;
      }

      if (!has_next) break;
      t = t_next;
      slot = slot_next;
      dist_cur -= 4;
      ku_cur = ku_next;
      vu_cur = vu_next;
    }
  }

  // Single merge across 4 warps at end of split
  __shared__ float s_m[3][4];
  __shared__ float s_l[3][4];
  alignas(16) __shared__ float s_o[3][4][128];

  #pragma unroll
  for (int g = 0; g < 3; ++g) {
    if (lane == 0) {
      s_m[g][warp] = m[g];
      s_l[g][warp] = l[g];
    }
    reinterpret_cast<float4 *>(s_o[g][warp])[lane] = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
  }
  __syncthreads();

  // Merge each g with one warp (warps 0, 1, 2 handle g = 0, 1, 2 in parallel!)
  if (warp < 3) {
    int g = warp;
    int hq = hkv * 3 + g;
    float gm = -1e38f;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      if (s_l[g][w] > 0.0f && s_m[g][w] > gm) gm = s_m[g][w];

    float gl = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (gm > -1e30f) {
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (s_l[g][w] > 0.0f) {
          float sc = expf(s_m[g][w] - gm);
          gl += s_l[g][w] * sc;
          float4 ov = reinterpret_cast<const float4 *>(s_o[g][w])[lane];
          o0 = fmaf(ov.x, sc, o0);
          o1 = fmaf(ov.y, sc, o1);
          o2 = fmaf(ov.z, sc, o2);
          o3 = fmaf(ov.w, sc, o3);
        }
      }
    }
    if constexpr (FUSED_SINGLE_SPLIT) {
      // Single split owns the full window: fuse sink normalization and output gate directly,
      // skipping part_m/part_l/part_o HBM roundtrip and attn_combine_sink_gate_kernel.
      float sink_v = bf16_to_f32_u16(sinks[b * 24 + hq]);
      float m_all = (sink_v > gm) ? sink_v : gm;
      float exp_scale = (gm > -1e30f) ? expf(gm - m_all) : 0.0f;
      float denom = (gm > -1e30f ? gl * exp_scale : 0.0f) + expf(sink_v - m_all);
      float v0 = (gm > -1e30f) ? ((o0 * exp_scale) / denom) : 0.0f;
      float v1 = (gm > -1e30f) ? ((o1 * exp_scale) / denom) : 0.0f;
      float v2 = (gm > -1e30f) ? ((o2 * exp_scale) / denom) : 0.0f;
      float v3 = (gm > -1e30f) ? ((o3 * exp_scale) / denom) : 0.0f;
      size_t out_off = (size_t(b) * 24 + hq) * 128;
      uint2 gu = reinterpret_cast<const uint2 *>(gate + out_off)[lane];
      float g0 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(uint16_t(gu.x))));
      float g1 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(uint16_t(gu.x >> 16))));
      float g2 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(uint16_t(gu.y))));
      float g3 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(uint16_t(gu.y >> 16))));
      uint32_t out_x = uint32_t(f32_to_bf16_u16(v0 * g0))
                     | (uint32_t(f32_to_bf16_u16(v1 * g1)) << 16);
      uint32_t out_y = uint32_t(f32_to_bf16_u16(v2 * g2))
                     | (uint32_t(f32_to_bf16_u16(v3 * g3)) << 16);
      reinterpret_cast<uint2 *>(out_bf16 + out_off)[lane] = make_uint2(out_x, out_y);
    } else {
      size_t ml_off = (size_t(b) * 24 + hq) * num_splits + sp;
      if (lane == 0) {
        part_m[ml_off] = gm;
        part_l[ml_off] = gl;
      }
      float *po = part_o + ml_off * 128;
      reinterpret_cast<float4 *>(po)[lane] = make_float4(o0, o1, o2, o3);
    }
  }
}

// Symmetric INT8 Sliding-Ring GQA-3 Attention:
// 128 B/warp/token coalesced uint32_t loads (4x int8_t per lane) + 1 uniform uint32_t packed
// FP16 (k_scale, v_scale) per token. Defers k_scale multiply to once per warp_sum32 and folds
// v_scale into softmax weight p, matching the BF16 kernel's software pipeline and fused epilogue.
template <bool FUSED_SINGLE_SPLIT = false>
__global__ __launch_bounds__(128, 6) void sliding_attn_split_gqa3_int8_kernel(
    const uint16_t *__restrict__ q_bf16,     // [B, 24, 128]
    const int8_t *__restrict__ k_ring_i8,    // [ring_cap, 8, 128]
    const int8_t *__restrict__ v_ring_i8,    // [ring_cap, 8, 128]
    const uint32_t *__restrict__ kv_scales,  // [ring_cap, 8] packed __half2(k_scale, v_scale)
    const uint16_t *__restrict__ rel_bias,   // [B, 24, 1024]
    const uint16_t *__restrict__ sinks,      // [B, 24] bf16 (used when FUSED_SINGLE_SPLIT)
    const uint16_t *__restrict__ gate,       // [B, 24, 128] bf16 (used when FUSED_SINGLE_SPLIT)
    const int32_t *__restrict__ positions,   // [B]
    float *__restrict__ part_m,              // [B, 24, num_splits]
    float *__restrict__ part_l,              // [B, 24, num_splits]
    float *__restrict__ part_o,              // [B, 24, num_splits, 128]
    uint16_t *__restrict__ out_bf16,         // [B, 24, 128] bf16 (used when FUSED_SINGLE_SPLIT)
    int ring_cap, int window_size, int num_splits, size_t kv_stream_stride, const int32_t *__restrict__ slot_ids)
{
  const int b = blockIdx.x;
  const int hkv = blockIdx.y;
  const int sp = FUSED_SINGLE_SPLIT ? 0 : blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr float kSmScale = 0.08838834764831845f; // 1 / sqrt(128)
  const int qp = positions[b];
  const int t_lo = (qp - window_size + 1 > 0) ? (qp - window_size + 1) : 0;
  int sp_start, sp_end;
  if constexpr (FUSED_SINGLE_SPLIT) {
    sp_start = t_lo;
    sp_end = qp + 1;
  } else {
    const int total_len = qp - t_lo + 1;
    const int per_sp = (total_len + num_splits - 1) / num_splits;
    sp_start = t_lo + sp * per_sp;
    sp_end = (sp_start + per_sp < qp + 1) ? (sp_start + per_sp) : (qp + 1);
    if (sp_start >= sp_end) {
      if (tid < 3) {
        size_t ml_off = (size_t(b) * 24 + (hkv * 3 + tid)) * num_splits + sp;
        part_m[ml_off] = -INFINITY;
        part_l[ml_off] = 0.0f;
      }
      return;
    }
  }

  const uint16_t *rb0 = rel_bias + (size_t(b) * 24 + (hkv * 3 + 0)) * 1024;
  const uint16_t *rb1 = rel_bias + (size_t(b) * 24 + (hkv * 3 + 1)) * 1024;
  const uint16_t *rb2 = rel_bias + (size_t(b) * 24 + (hkv * 3 + 2)) * 1024;

  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kLn2   = 0.6931471805599453f;
  constexpr float kSmScaleLog2 = kSmScale * kLog2e;
  // Within a sliding window of <= 1024 tokens, dist = qp - t is guaranteed in [0, 1023].
  const bool always_in_rb = (window_size <= 1024);

  const size_t phys_b = size_t(slot_ids ? slot_ids[b] : b);
  const size_t stream_base = phys_b * kv_stream_stride + size_t(hkv) * 128;
  const int8_t *k_base = k_ring_i8 + stream_base;
  const int8_t *v_base = v_ring_i8 + stream_base;
  const uint32_t *sc_base = kv_scales + phys_b * (kv_stream_stride >> 7) + size_t(hkv);

  // Bit-exact int8x4 -> 4 floats without I2F/SGXT on CUDA via magic-bit bias
  // ((byte ^ 0x80) puts int8 [-128..127] in [0..255]; 0x4B400000 = 12582912 -> -12583040.0f).
  auto unpack_i8x4 = [](uint32_t u, float &f0, float &f1, float &f2, float &f3) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    const uint32_t ux = u ^ 0x80808080u;
    constexpr uint32_t kMagic = 0x4B400000u;
    constexpr float kBias = -12583040.0f;
    f0 = __uint_as_float(__byte_perm(ux, kMagic, 0x7650u)) + kBias;
    f1 = __uint_as_float(__byte_perm(ux, kMagic, 0x7651u)) + kBias;
    f2 = __uint_as_float(__byte_perm(ux, kMagic, 0x7652u)) + kBias;
    f3 = __uint_as_float(__byte_perm(ux, kMagic, 0x7653u)) + kBias;
#else
    f0 = float(static_cast<int8_t>(u & 0xFFu));
    f1 = float(static_cast<int8_t>((u >> 8) & 0xFFu));
    f2 = float(static_cast<int8_t>((u >> 16) & 0xFFu));
    f3 = float(static_cast<int8_t>(u >> 24));
#endif
  };

  union SlidingInt8Smem {
    alignas(16) uint16_t rb[3][1024]; // 6,144 B: coalesced rel_bias cache when FUSED_SINGLE_SPLIT
    struct {
      float m[3][4];
      float l[3][4];
      alignas(16) float o[3][4][128]; // 6,144 B: 4-warp epilogue scratch
    } ep;
  };
  __shared__ SlidingInt8Smem sm;

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  // Stage 7: 16-lane half-warp uint2 (LDG.E.64) KV streaming -> 2 tokens/warp in parallel
  // (2x fewer LDG instructions, 2.5x fewer SHFL+WARPSYNC per token) + zero-SMEM-overhead
  // coalesced SMEM rel_bias cache for FUSED_SINGLE_SPLIT (eliminates 251 MB L2 traffic at S=128).
  if constexpr (FUSED_SINGLE_SPLIT) {
    if (always_in_rb) {
      #pragma unroll
      for (int g = 0; g < 3; ++g) {
        const uint4 *src = reinterpret_cast<const uint4 *>(g == 0 ? rb0 : (g == 1 ? rb1 : rb2));
        uint4 *dst = reinterpret_cast<uint4 *>(sm.rb[g]);
        dst[tid] = src[tid]; // 128 threads x 16 B = 2,048 B = all 1,024 bf16 entries in 1 load!
      }
      __syncthreads();
    }
  }

  const int hw_id = tid >> 4; // 0..7 (8 independent token workers per CTA)
  const int hl = tid & 15;    // 0..15 (16 lanes x 8 dims = 128 dims)
  // Active 16-lane half-warp mask inside each 32-lane warp for divergent token-loop shuffles.
  const unsigned hw_mask = (hw_id & 1) ? 0xFFFF0000u : 0x0000FFFFu;

  // Per-32-dim (4-lane group) symmetric INT8 Q for __dp4a (IDP.4A) K-dots.
  uint2 qi8[3];
  float qsc[3];
  #pragma unroll
  for (int g = 0; g < 3; ++g) {
    const uint16_t *qp_ptr = q_bf16 + (size_t(b) * 24 + (hkv * 3 + g)) * 128;
    const uint4 qu = reinterpret_cast<const uint4 *>(qp_ptr)[hl];
    float qv[8];
    qv[0] = bf16_to_f32_u16(uint16_t(qu.x));       qv[1] = bf16_to_f32_u16(uint16_t(qu.x >> 16));
    qv[2] = bf16_to_f32_u16(uint16_t(qu.y));       qv[3] = bf16_to_f32_u16(uint16_t(qu.y >> 16));
    qv[4] = bf16_to_f32_u16(uint16_t(qu.z));       qv[5] = bf16_to_f32_u16(uint16_t(qu.z >> 16));
    qv[6] = bf16_to_f32_u16(uint16_t(qu.w));       qv[7] = bf16_to_f32_u16(uint16_t(qu.w >> 16));
    float qm = fmaxf(
        fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
        fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
    qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 2));
    qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 1));
    const float q_raw_sc = (qm > 1e-6f) ? (qm * (1.0f / 127.0f)) : (1e-6f / 127.0f);
    const float inv_q = 1.0f / q_raw_sc;
    qsc[g] = q_raw_sc * kSmScaleLog2;
    auto qbyte = [&](float v) -> uint32_t {
      return uint32_t(static_cast<uint8_t>(static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(v * inv_q))))));
    };
    qi8[g].x = qbyte(qv[0]) | (qbyte(qv[1]) << 8) | (qbyte(qv[2]) << 16) | (qbyte(qv[3]) << 24);
    qi8[g].y = qbyte(qv[4]) | (qbyte(qv[5]) << 8) | (qbyte(qv[6]) << 16) | (qbyte(qv[7]) << 24);
  }

  float m[3] = {-1e38f, -1e38f, -1e38f};
  float l[3] = {0.0f, 0.0f, 0.0f};
  float acc[3][8] = {{0}, {0}, {0}};

  const int ring_step = (ring_cap >= 8) ? 8 : (8 % ring_cap);
  int t = sp_start + hw_id;
  if (t < sp_end) {
    int slot = t % ring_cap;
    size_t off = size_t(slot) * 1024;
    uint2 ku = reinterpret_cast<const uint2 *>(k_base + off)[hl];
    uint2 vu = reinterpret_cast<const uint2 *>(v_base + off)[hl];
    uint32_t sc_u = sc_base[size_t(slot) * 8];
    int dist = qp - t;

    for (;;) {
      int t_nxt = t + 8;
      bool has_nxt = (t_nxt < sp_end);
      int slot_nxt = 0;
      uint2 ku_nxt = make_uint2(0u, 0u), vu_nxt = make_uint2(0u, 0u);
      uint32_t sc_nxt = 0u;
      if (has_nxt) {
        slot_nxt = next_ring_slot_fast(slot, ring_step, ring_cap);
        size_t off_n = size_t(slot_nxt) * 1024;
        ku_nxt = reinterpret_cast<const uint2 *>(k_base + off_n)[hl];
        vu_nxt = reinterpret_cast<const uint2 *>(v_base + off_n)[hl];
        sc_nxt = sc_base[size_t(slot_nxt) * 8];
      }

      const float k_sc = __half2float(__ushort_as_half(uint16_t(sc_u & 0xFFFFu)));
      const float v_sc = __half2float(__ushort_as_half(uint16_t(sc_u >> 16)));
      const bool in_rb = always_in_rb || unsigned(dist) < 1024u;

      float alpha[3], pv[3];
      #pragma unroll
      for (int g = 0; g < 3; ++g) {
        int32_t d = __dp4a(static_cast<int>(qi8[g].x), static_cast<int>(ku.x), 0);
        d = __dp4a(static_cast<int>(qi8[g].y), static_cast<int>(ku.y), d);
        d += __shfl_xor_sync(hw_mask, d, 2);
        d += __shfl_xor_sync(hw_mask, d, 1);
        float df = float(d) * qsc[g];
        df += __shfl_xor_sync(hw_mask, df, 8);
        df += __shfl_xor_sync(hw_mask, df, 4);
        uint16_t rb_raw = 0u;
        if constexpr (FUSED_SINGLE_SPLIT) {
          if (always_in_rb) rb_raw = sm.rb[g][dist];
          else if (in_rb)   rb_raw = __ldg(&(g == 0 ? rb0 : (g == 1 ? rb1 : rb2))[dist]);
        } else {
          if (in_rb) rb_raw = __ldg(&(g == 0 ? rb0 : (g == 1 ? rb1 : rb2))[dist]);
        }
        const float rbv = in_rb ? (bf16_to_f32_u16(rb_raw) * kLog2e) : 0.0f;
        const float s = fmaf(df, k_sc, rbv);
        const float mn = (s > m[g]) ? s : m[g];
        alpha[g] = fast_exp2f(m[g] - mn);
        const float p0 = fast_exp2f(s - mn);
        pv[g] = p0 * v_sc;
        l[g] = fmaf(l[g], alpha[g], p0);
        m[g] = mn;
      }

      {
        float v0, v1, v2, v3;
        unpack_i8x4(vu.x, v0, v1, v2, v3);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
          acc[g][0] = fmaf(acc[g][0], alpha[g], pv[g] * v0);
          acc[g][1] = fmaf(acc[g][1], alpha[g], pv[g] * v1);
          acc[g][2] = fmaf(acc[g][2], alpha[g], pv[g] * v2);
          acc[g][3] = fmaf(acc[g][3], alpha[g], pv[g] * v3);
        }
      }
      {
        float v4, v5, v6, v7;
        unpack_i8x4(vu.y, v4, v5, v6, v7);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
          acc[g][4] = fmaf(acc[g][4], alpha[g], pv[g] * v4);
          acc[g][5] = fmaf(acc[g][5], alpha[g], pv[g] * v5);
          acc[g][6] = fmaf(acc[g][6], alpha[g], pv[g] * v6);
          acc[g][7] = fmaf(acc[g][7], alpha[g], pv[g] * v7);
        }
      }

      if (!has_nxt) break;
      t = t_nxt;
      slot = slot_nxt;
      dist -= 8;
      ku = ku_nxt; vu = vu_nxt; sc_u = sc_nxt;
    }
  }

  // Ensure all warps finished reading sm.rb before reusing union for epilogue sm.ep.
  if constexpr (FUSED_SINGLE_SPLIT) {
    if (always_in_rb) __syncthreads();
  }

  // Combine the 2 half-warps inside each warp in registers before writing 4 warps to sm.ep.
  #pragma unroll
  for (int g = 0; g < 3; ++g) {
    const float m_my = (l[g] > 0.0f) ? (m[g] * kLn2) : -1e38f;
    const float l_my = l[g];
    const float m_ot = __shfl_xor_sync(0xFFFFFFFFu, m_my, 16);
    const float l_ot = __shfl_xor_sync(0xFFFFFFFFu, l_my, 16);
    const float wm = (m_my > m_ot) ? m_my : m_ot;
    const float sc_my = (l_my > 0.0f && wm > -1e30f) ? expf(m_my - wm) : 0.0f;
    const float sc_ot = (l_ot > 0.0f && wm > -1e30f) ? expf(m_ot - wm) : 0.0f;
    float o_comb[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float ot = __shfl_xor_sync(0xFFFFFFFFu, acc[g][k], 16);
      o_comb[k] = fmaf(acc[g][k], sc_my, ot * sc_ot);
    }
    if (lane == 0) {
      sm.ep.m[g][warp] = wm;
      sm.ep.l[g][warp] = l_my * sc_my + l_ot * sc_ot;
    }
    if (lane < 16) {
      float4 *dst4 = reinterpret_cast<float4 *>(sm.ep.o[g][warp]);
      dst4[2 * hl + 0] = make_float4(o_comb[0], o_comb[1], o_comb[2], o_comb[3]);
      dst4[2 * hl + 1] = make_float4(o_comb[4], o_comb[5], o_comb[6], o_comb[7]);
    }
  }
  __syncthreads();
#else
  float qv[3][4];
  #pragma unroll
  for (int g = 0; g < 3; ++g) {
    const uint16_t *qp_ptr = q_bf16 + (size_t(b) * 24 + (hkv * 3 + g)) * 128;
    uint2 qu = reinterpret_cast<const uint2 *>(qp_ptr)[lane];
    qv[g][0] = bf16_to_f32_u16(uint16_t(qu.x))         * kSmScaleLog2;
    qv[g][1] = bf16_to_f32_u16(uint16_t(qu.x >> 16))   * kSmScaleLog2;
    qv[g][2] = bf16_to_f32_u16(uint16_t(qu.y))         * kSmScaleLog2;
    qv[g][3] = bf16_to_f32_u16(uint16_t(qu.y >> 16))   * kSmScaleLog2;
  }

  float m[3] = {-1e38f, -1e38f, -1e38f};
  float l[3] = {0.0f, 0.0f, 0.0f};
  float acc[3][4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

  const int ring_step = (ring_cap >= 4) ? 4 : (4 % ring_cap);
  int t = sp_start + warp;
  if (t < sp_end) {
    int slot0 = t % ring_cap;
    size_t off0 = size_t(slot0) * 1024;
    uint32_t ku0 = reinterpret_cast<const uint32_t *>(k_base + off0)[lane];
    uint32_t vu0 = reinterpret_cast<const uint32_t *>(v_base + off0)[lane];
    uint32_t sc0_u = sc_base[size_t(slot0) * 8];
    int dist0 = qp - t;

    int t1 = t + 4;
    bool has1 = (t1 < sp_end);
    int slot1 = 0;
    uint32_t ku1 = 0u, vu1 = 0u, sc1_u = 0u;
    if (has1) {
      slot1 = next_ring_slot_fast(slot0, ring_step, ring_cap);
      size_t off1 = size_t(slot1) * 1024;
      ku1 = reinterpret_cast<const uint32_t *>(k_base + off1)[lane];
      vu1 = reinterpret_cast<const uint32_t *>(v_base + off1)[lane];
      sc1_u = sc_base[size_t(slot1) * 8];
    }

    for (;;) {
      if (has1) {
        int t_n0 = t + 8;
        int t_n1 = t + 12;
        bool has_n0 = (t_n0 < sp_end);
        bool has_n1 = (t_n1 < sp_end);
        int slot_n0 = 0, slot_n1 = 0;
        uint32_t ku_n0 = 0u, vu_n0 = 0u, sc_n0 = 0u;
        uint32_t ku_n1 = 0u, vu_n1 = 0u, sc_n1 = 0u;
        if (has_n0) {
          slot_n0 = next_ring_slot_fast(slot1, ring_step, ring_cap);
          size_t off_n0 = size_t(slot_n0) * 1024;
          ku_n0 = reinterpret_cast<const uint32_t *>(k_base + off_n0)[lane];
          vu_n0 = reinterpret_cast<const uint32_t *>(v_base + off_n0)[lane];
          sc_n0 = sc_base[size_t(slot_n0) * 8];
          if (has_n1) {
            slot_n1 = next_ring_slot_fast(slot_n0, ring_step, ring_cap);
            size_t off_n1 = size_t(slot_n1) * 1024;
            ku_n1 = reinterpret_cast<const uint32_t *>(k_base + off_n1)[lane];
            vu_n1 = reinterpret_cast<const uint32_t *>(v_base + off_n1)[lane];
            sc_n1 = sc_base[size_t(slot_n1) * 8];
          }
        }

        const float k_sc0 = __half2float(__ushort_as_half(uint16_t(sc0_u & 0xFFFFu)));
        const float v_sc0 = __half2float(__ushort_as_half(uint16_t(sc0_u >> 16)));
        const float k_sc1 = __half2float(__ushort_as_half(uint16_t(sc1_u & 0xFFFFu)));
        const float v_sc1 = __half2float(__ushort_as_half(uint16_t(sc1_u >> 16)));

        const int dist1 = dist0 - 4;
        float s0[3], s1[3];
        {
          float k0, k1, k2, k3;
          unpack_i8x4(ku0, k0, k1, k2, k3);
          const bool in0 = always_in_rb || unsigned(dist0) < 1024u;
          #pragma unroll
          for (int g = 0; g < 3; ++g) {
            const float rbv = in0 ? (bf16_to_f32_u16((g == 0 ? rb0 : (g == 1 ? rb1 : rb2))[dist0]) * kLog2e) : 0.0f;
            float dot = fmaf(qv[g][0], k0, fmaf(qv[g][1], k1, fmaf(qv[g][2], k2, qv[g][3] * k3)));
            s0[g] = fmaf(warp_sum32(dot), k_sc0, rbv);
          }
        }
        {
          float k0, k1, k2, k3;
          unpack_i8x4(ku1, k0, k1, k2, k3);
          const bool in1 = always_in_rb || unsigned(dist1) < 1024u;
          #pragma unroll
          for (int g = 0; g < 3; ++g) {
            const float rbv = in1 ? (bf16_to_f32_u16((g == 0 ? rb0 : (g == 1 ? rb1 : rb2))[dist1]) * kLog2e) : 0.0f;
            float dot = fmaf(qv[g][0], k0, fmaf(qv[g][1], k1, fmaf(qv[g][2], k2, qv[g][3] * k3)));
            s1[g] = fmaf(warp_sum32(dot), k_sc1, rbv);
          }
        }

        float alpha[3], pv0[3], pv1[3];
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
          float smax = (s0[g] > s1[g]) ? s0[g] : s1[g];
          float mn = (smax > m[g]) ? smax : m[g];
          alpha[g] = fast_exp2f(m[g] - mn);
          float p0 = fast_exp2f(s0[g] - mn);
          float p1 = fast_exp2f(s1[g] - mn);
          pv0[g] = p0 * v_sc0;
          pv1[g] = p1 * v_sc1;
          l[g] = fmaf(l[g], alpha[g], p0 + p1);
          m[g] = mn;
        }
        {
          float v0, v1, v2, v3;
          unpack_i8x4(vu0, v0, v1, v2, v3);
          #pragma unroll
          for (int g = 0; g < 3; ++g) {
            acc[g][0] = fmaf(acc[g][0], alpha[g], pv0[g] * v0);
            acc[g][1] = fmaf(acc[g][1], alpha[g], pv0[g] * v1);
            acc[g][2] = fmaf(acc[g][2], alpha[g], pv0[g] * v2);
            acc[g][3] = fmaf(acc[g][3], alpha[g], pv0[g] * v3);
          }
        }
        {
          float v0, v1, v2, v3;
          unpack_i8x4(vu1, v0, v1, v2, v3);
          #pragma unroll
          for (int g = 0; g < 3; ++g) {
            acc[g][0] = fmaf(pv1[g], v0, acc[g][0]);
            acc[g][1] = fmaf(pv1[g], v1, acc[g][1]);
            acc[g][2] = fmaf(pv1[g], v2, acc[g][2]);
            acc[g][3] = fmaf(pv1[g], v3, acc[g][3]);
          }
        }

        if (!has_n0) break;
        t = t_n0;
        t1 = t_n1;
        has1 = has_n1;
        slot0 = slot_n0;
        slot1 = slot_n1;
        dist0 -= 8;
        ku0 = ku_n0; vu0 = vu_n0; sc0_u = sc_n0;
        ku1 = ku_n1; vu1 = vu_n1; sc1_u = sc_n1;
      } else {
        const float k_sc0 = __half2float(__ushort_as_half(uint16_t(sc0_u & 0xFFFFu)));
        const float v_sc0 = __half2float(__ushort_as_half(uint16_t(sc0_u >> 16)));
        float v00, v01, v02, v03;
        unpack_i8x4(vu0, v00, v01, v02, v03);
        float s0[3];
        float k00, k01, k02, k03;
        unpack_i8x4(ku0, k00, k01, k02, k03);
        float rb_a[3] = {0.0f, 0.0f, 0.0f};
        if (always_in_rb || unsigned(dist0) < 1024u) {
          rb_a[0] = bf16_to_f32_u16(rb0[dist0]) * kLog2e;
          rb_a[1] = bf16_to_f32_u16(rb1[dist0]) * kLog2e;
          rb_a[2] = bf16_to_f32_u16(rb2[dist0]) * kLog2e;
        }
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
          float dot0 = fmaf(qv[g][0], k00, fmaf(qv[g][1], k01, fmaf(qv[g][2], k02, qv[g][3] * k03)));
          s0[g] = fmaf(warp_sum32(dot0), k_sc0, rb_a[g]);
        }
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
          float mn = (s0[g] > m[g]) ? s0[g] : m[g];
          float alpha = fast_exp2f(m[g] - mn);
          float p0 = fast_exp2f(s0[g] - mn);
          float pv0 = p0 * v_sc0;
          l[g] = fmaf(l[g], alpha, p0);
          acc[g][0] = fmaf(acc[g][0], alpha, pv0 * v00);
          acc[g][1] = fmaf(acc[g][1], alpha, pv0 * v01);
          acc[g][2] = fmaf(acc[g][2], alpha, pv0 * v02);
          acc[g][3] = fmaf(acc[g][3], alpha, pv0 * v03);
          m[g] = mn;
        }
        break;
      }
    }
  }

  #pragma unroll
  for (int g = 0; g < 3; ++g) {
    if (lane == 0) {
      sm.ep.m[g][warp] = (l[g] > 0.0f) ? (m[g] * kLn2) : -1e38f;
      sm.ep.l[g][warp] = l[g];
    }
    reinterpret_cast<float4 *>(sm.ep.o[g][warp])[lane] = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
  }
  __syncthreads();
#endif

  if (warp < 3) {
    int g = warp;
    int hq = hkv * 3 + g;
    float gm = -1e38f;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      if (sm.ep.l[g][w] > 0.0f && sm.ep.m[g][w] > gm) gm = sm.ep.m[g][w];

    float gl = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (gm > -1e30f) {
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (sm.ep.l[g][w] > 0.0f) {
          float sc = expf(sm.ep.m[g][w] - gm);
          gl += sm.ep.l[g][w] * sc;
          float4 ov = reinterpret_cast<const float4 *>(sm.ep.o[g][w])[lane];
          o0 = fmaf(ov.x, sc, o0);
          o1 = fmaf(ov.y, sc, o1);
          o2 = fmaf(ov.z, sc, o2);
          o3 = fmaf(ov.w, sc, o3);
        }
      }
    }
    if constexpr (FUSED_SINGLE_SPLIT) {
      float sink_v = bf16_to_f32_u16(sinks[b * 24 + hq]);
      float m_all = (sink_v > gm) ? sink_v : gm;
      float exp_scale = (gm > -1e30f) ? expf(gm - m_all) : 0.0f;
      float denom = (gm > -1e30f ? gl * exp_scale : 0.0f) + expf(sink_v - m_all);
      float v0 = (gm > -1e30f) ? ((o0 * exp_scale) / denom) : 0.0f;
      float v1 = (gm > -1e30f) ? ((o1 * exp_scale) / denom) : 0.0f;
      float v2 = (gm > -1e30f) ? ((o2 * exp_scale) / denom) : 0.0f;
      float v3 = (gm > -1e30f) ? ((o3 * exp_scale) / denom) : 0.0f;
      size_t out_off = (size_t(b) * 24 + hq) * 128;
      uint2 gu = reinterpret_cast<const uint2 *>(gate + out_off)[lane];
      float g0 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(uint16_t(gu.x))));
      float g1 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(uint16_t(gu.x >> 16))));
      float g2 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(uint16_t(gu.y))));
      float g3 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(uint16_t(gu.y >> 16))));
      uint32_t out_x = uint32_t(f32_to_bf16_u16(v0 * g0))
                     | (uint32_t(f32_to_bf16_u16(v1 * g1)) << 16);
      uint32_t out_y = uint32_t(f32_to_bf16_u16(v2 * g2))
                     | (uint32_t(f32_to_bf16_u16(v3 * g3)) << 16);
      reinterpret_cast<uint2 *>(out_bf16 + out_off)[lane] = make_uint2(out_x, out_y);
    } else {
      size_t ml_off = (size_t(b) * 24 + hq) * num_splits + sp;
      if (lane == 0) {
        part_m[ml_off] = gm;
        part_l[ml_off] = gl;
      }
      float *po = part_o + ml_off * 128;
      reinterpret_cast<float4 *>(po)[lane] = make_float4(o0, o1, o2, o3);
    }
  }
}

template <int FIXED_SPLITS = 0>
__global__ __launch_bounds__(128) void attn_combine_sink_gate_kernel(
    const float *__restrict__ part_m,     // [B, 24, num_splits]
    const float *__restrict__ part_l,     // [B, 24, num_splits]
    const float *__restrict__ part_o,     // [B, 24, num_splits, 128]
    const uint16_t *__restrict__ sinks,   // [B, 24] bf16
    const uint16_t *__restrict__ gate,    // [B, 24, 128] bf16
    const float *__restrict__ inv_signs,  // nullptr for sliding; [128] f32 for TQ inverse RHT!
    uint16_t *__restrict__ out_bf16,      // [B, 24, 128] bf16
    int num_splits)
{
  const int b = blockIdx.x;
  const int hq = blockIdx.y;
  const int d = threadIdx.x; // 0..127

  if constexpr (FIXED_SPLITS) num_splits = FIXED_SPLITS;
  size_t ml_base = (size_t(b) * 24 + hq) * num_splits;
  float gm = -1e38f;
  float gl = 0.0f;
  float acc = 0.0f;
  if constexpr (FIXED_SPLITS == 32) {
    // One split per lane. Reduce the maximum in parallel but fold the
    // weighted outputs in split order, including for speculative batches.
    int lane = d & 31;
    float l = part_l[ml_base + lane];
    float m = part_m[ml_base + lane];
    gm = l > 0.0f ? m : gm;
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1) gm = fmaxf(gm, gpu_shfl_xor32(gm, mask));
    float scale = l > 0.0f ? expf(m - gm) : 0.0f;
    #pragma unroll 4
    for (int sp = 0; sp < 32; ++sp) {
      float weight = gpu_shfl_idx32(scale, sp);
      float len = gpu_shfl_idx32(l, sp);
      if (len > 0.0f) {
        gl += len * weight;
        acc = fmaf(part_o[(ml_base + sp) * 128 + d], weight, acc);
      }
    }
  } else {
    for (int sp = 0; sp < num_splits; ++sp) {
      float l = part_l[ml_base + sp];
      float m = part_m[ml_base + sp];
      if (l > 0.0f && m > gm) gm = m;
    }
    if (gm > -1e30f) {
      for (int sp = 0; sp < num_splits; ++sp) {
        float l = part_l[ml_base + sp];
        if (l > 0.0f) {
          float sc = expf(part_m[ml_base + sp] - gm);
          gl += l * sc;
          acc = fmaf(part_o[(ml_base + sp) * 128 + d], sc, acc);
        }
      }
    }
  }

  float sink_v = bf16_to_f32_u16(sinks[b * 24 + hq]);
  float m_all = (sink_v > gm) ? sink_v : gm;
  float denom = (gm > -1e30f ? gl * expf(gm - m_all) : 0.0f) + expf(sink_v - m_all);
  float val = (gm > -1e30f) ? (acc * expf(gm - m_all) / denom) : 0.0f;

  // The first five inverse RHT stages never leave the wave. Only the
  // last two need a cross-warp exchange; read all four partners once.
  if (inv_signs != nullptr) {
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
      float peer = gpu_shfl_xor32(val, mask);
      val = (d & mask) ? peer - val : val + peer;
    }
    __shared__ float s_v[128];
    s_v[d] = val;
    __syncthreads();
    int i = d & 31;
    float lo = (d & 32) ? s_v[i] - s_v[i+32] : s_v[i] + s_v[i+32];
    float hi = (d & 32) ? s_v[i+64] - s_v[i+96] : s_v[i+64] + s_v[i+96];
    val = ((d & 64) ? lo - hi : lo + hi) * 0.08838834764831845f * inv_signs[d];
  }

  size_t out_off = (size_t(b) * 24 + hq) * 128 + d;
  float g_sig = 1.0f / (1.0f + expf(-bf16_to_f32_u16(gate[out_off])));
  out_bf16[out_off] = f32_to_bf16_u16(val * g_sig);
}

// ============================================================================
// 7. Native Wave32 `glob8_k4_v3_pk8` Store & Paged Global Decode Attention
// ============================================================================

// Register-resident 128-point FWHT across 1 warp (lane 0..31 owns dims lane + {0,32,64,96}).
__device__ __forceinline__ void fwht128_warp(float &x0, float &x1, float &x2, float &x3, int lane) {
  // Strides 1, 2, 4, 8, 16 via warp shuffles
  #pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    float p0 = gpu_shfl_xor32(x0, mask);
    float p1 = gpu_shfl_xor32(x1, mask);
    float p2 = gpu_shfl_xor32(x2, mask);
    float p3 = gpu_shfl_xor32(x3, mask);
    bool hi = (lane & mask) != 0;
    x0 = hi ? (p0 - x0) : (x0 + p0);
    x1 = hi ? (p1 - x1) : (x1 + p1);
    x2 = hi ? (p2 - x2) : (x2 + p2);
    x3 = hi ? (p3 - x3) : (x3 + p3);
  }
  // Stride 32 in registers
  {
    float a0 = x0 + x1, b0 = x0 - x1;
    float a1 = x2 + x3, b1 = x2 - x3;
    x0 = a0; x1 = b0; x2 = a1; x3 = b1;
  }
  // Stride 64 in registers
  {
    float a0 = x0 + x2, b0 = x0 - x2;
    float a1 = x1 + x3, b1 = x1 - x3;
    x0 = a0; x2 = b0; x1 = a1; x3 = b1;
  }
  constexpr float kInvSqrt128 = 0.08838834764831845f;
  x0 *= kInvSqrt128; x1 *= kInvSqrt128; x2 *= kInvSqrt128; x3 *= kInvSqrt128;
}

template <int BITS>
__device__ __forceinline__ int quantize_lloyd_max_dev(float u) {
  int c = 0;
  if constexpr (BITS == 4) {
    #pragma unroll
    for (int i = 0; i < 15; ++i) c += (u >= kK4Bounds[i]) ? 1 : 0;
  } else {
    #pragma unroll
    for (int i = 0; i < 7; ++i) c += (u >= kV3Bounds[i]) ? 1 : 0;
  }
  return c;
}

__global__ __launch_bounds__(32) void tq_store_kv_paged_wave32_kernel(
    const uint16_t *__restrict__ k_bf16,    // [B, 8, 128]
    const uint16_t *__restrict__ v_bf16,    // [B, 8, 128]
    const int32_t *__restrict__ positions,  // [B]
    const int32_t *__restrict__ page_table, // [S, max_pages] physical page id per logical page
    const float *__restrict__ signs,        // [128]
    uint32_t *__restrict__ k_pages,         // [num_pages, 8, page_size, 32]
    uint32_t *__restrict__ v_pages,         // [num_pages, 8, page_size]
    uint16_t *__restrict__ pk_k_rot,        // [8, 8, 128] bf16 (exact prefix pos < 8)
    uint16_t *__restrict__ pk_v_rot,        // [8, 8, 128] bf16
    int page_size, int page_table_stride, size_t pk_stride, const int32_t *__restrict__ slot_ids)
{
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x; // 0..31

  const int pos = positions[b];
  const int pid = page_table[size_t(slot_ids ? slot_ids[b] : b) * page_table_stride + pos / page_size];
  const int poff = pos % page_size;

  const float s0 = signs[lane + 0];
  const float s1 = signs[lane + 32];
  const float s2 = signs[lane + 64];
  const float s3 = signs[lane + 96];

  size_t off = (size_t(b) * 8 + h) * 128;

  // Keep the trained strided reduction order. Transpose the codes, not the
  // FP32 inputs: a different reduction can move the rounded FP16 RMS by 1 ulp.
  uint32_t codes = 0, scales = 0;
  #pragma unroll
  for (int kv = 0; kv < 2; ++kv) {
    const uint16_t *x = (kv ? v_bf16 : k_bf16) + off + lane;
    float x0 = bf16_to_f32_u16(x[0]), x1 = bf16_to_f32_u16(x[32]);
    float x2 = bf16_to_f32_u16(x[64]), x3 = bf16_to_f32_u16(x[96]);
    float sq = warp_sum32(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
    __half rms_h = __float2half(sqrtf(sq * (1.0f / 128.0f)));
    float rms = __half2float(rms_h);
    float inv_rms = (rms > 0.0f) ? (1.0f / rms) : 0.0f;
    scales |= uint32_t(__half_as_ushort(rms_h)) << (16 * kv);

    x0 *= s0; x1 *= s1; x2 *= s2; x3 *= s3;
    fwht128_warp(x0, x1, x2, x3, lane);
    float rot[4] = {x0, x1, x2, x3};
    uint16_t *pk = kv ? pk_v_rot : pk_k_rot;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (pos < 8 && pk != nullptr)
        pk[size_t(slot_ids ? slot_ids[b] : b) * pk_stride + (size_t(pos) * 8 + h) * 128 + lane + 32 * i] = f32_to_bf16_u16(rot[i]);
      float u = rot[i] * inv_rms;
      uint32_t c = kv ? quantize_lloyd_max_dev<3>(u) : quantize_lloyd_max_dev<4>(u);
      codes |= c << (8 * i + 4 * kv);
    }
  }
  uint32_t word = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t pair = gpu_shfl_idx32_u32(codes, (lane & 7) * 4 + i) >> (8 * (lane >> 3));
    word |= ((pair & 15u) << (4 * i)) | (((pair >> 4) & 7u) << (16 + 3 * i));
  }
  size_t token = (size_t(pid) * 8 + h) * page_size + poff;
  k_pages[token * 32 + lane] = word;
  if (lane == 0) v_pages[token] = scales;
}

// Fast warp-shuffle LUT decode for kK4Centers[16] & kV3Centers[8]:
// single-cycle SHFL.IDX keeps tq_paged_decode register count <= 96 regs (5 CTAs/SM, 0 spills).
template <int GROUP, bool FUSED_SINGLE_SPLIT = false>
__global__ __launch_bounds__(128, 5) void tq_paged_decode_split_gqa3_kernel(
    const uint16_t *__restrict__ q_bf16,    // [B, 24, 128] (unrotated! rotated in registers per CTA!)
    const uint32_t *__restrict__ k_pages,   // [num_pages, 8, page_size, 32]
    const uint32_t *__restrict__ v_pages,   // [num_pages, 8, page_size]
    const int32_t *__restrict__ page_table, // [S, max_pages]
    const float *__restrict__ signs,        // [128]
    const uint16_t *__restrict__ pk_k_rot,  // [8, 8, 128] bf16
    const uint16_t *__restrict__ pk_v_rot,  // [8, 8, 128] bf16
    const uint16_t *__restrict__ rel_bias,  // [B, 24, 1024] bf16
    const uint16_t *__restrict__ sinks,     // [B, 24] bf16 (used when FUSED_SINGLE_SPLIT)
    const uint16_t *__restrict__ gate,      // [B, 24, 128] bf16 (used when FUSED_SINGLE_SPLIT)
    const int32_t *__restrict__ positions,  // [B] query positions (visible_len = min(seq_len, qp+1))
    const int32_t *__restrict__ seq_lens,   // [B]
    float *__restrict__ part_m,             // [B, 24, num_splits]
    float *__restrict__ part_l,             // [B, 24, num_splits]
    float *__restrict__ part_o,             // [B, 24, num_splits, 128]
    uint16_t *__restrict__ out_bf16,        // [B, 24, 128] (used when FUSED_SINGLE_SPLIT)
    int page_size, int num_splits, int page_table_stride, size_t pk_stride, const int32_t *__restrict__ slot_ids)
{
  const int b = blockIdx.x;
  const int first_head = blockIdx.y * GROUP;
  const int hkv = first_head / 3;
  const int sp = FUSED_SINGLE_SPLIT ? 0 : blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31

  constexpr float kSmScale = 0.08838834764831845f;
  constexpr float kLog2e   = 1.4426950408889634f;
  constexpr float kLn2     = 0.6931471805599453f;
  constexpr float kSmScaleLog2 = kSmScale * kLog2e;
  const int qp = positions[b];
  const int sl = seq_lens[b];
  const int vis_len = (qp + 1 < sl) ? (qp + 1) : sl;

  const int total_pages = (vis_len + page_size - 1) / page_size;
  int p_start, p_end;
  if constexpr (FUSED_SINGLE_SPLIT) {
    p_start = 0;
    p_end = total_pages;
  } else {
    const int p_per_sp = (total_pages + num_splits - 1) / num_splits;
    p_start = sp * p_per_sp;
    p_end = (p_start + p_per_sp < total_pages) ? (p_start + p_per_sp) : total_pages;
    if (p_start >= p_end) {
      if (tid < GROUP) {
        size_t idx = (size_t(b) * 24 + first_head + tid) * num_splits + sp;
        part_m[idx] = -INFINITY;
        part_l[idx] = 0.0f;
      }
      return;
    }
  }

  alignas(16) __shared__ float s_q[GROUP][128];
  // Stage 6: bit-exact LDS.64 pair tables (2,560 B total) eliminate all codebook SHFL.IDX + WARPSYNC!
  alignas(16) __shared__ float2 s_k4_pair[256];
  alignas(16) __shared__ float2 s_v3_pair[64];
  #pragma unroll
  for (int i = tid; i < 256; i += 128)
    s_k4_pair[i] = make_float2(kK4Centers[i & 15], kK4Centers[i >> 4]);
  if (tid < 64)
    s_v3_pair[tid] = make_float2(kV3Centers[tid & 7], kV3Centers[tid >> 3]);
  if (warp == 0) {
    const float sg0 = signs[lane + 0];
    const float sg1 = signs[lane + 32];
    const float sg2 = signs[lane + 64];
    const float sg3 = signs[lane + 96];
    #pragma unroll
    for (int g = 0; g < GROUP; ++g) {
      const uint16_t *qp_ptr = q_bf16 + (size_t(b) * 24 + (first_head + g)) * 128;
      float q0 = bf16_to_f32_u16(qp_ptr[lane + 0])  * sg0;
      float q1 = bf16_to_f32_u16(qp_ptr[lane + 32]) * sg1;
      float q2 = bf16_to_f32_u16(qp_ptr[lane + 64]) * sg2;
      float q3 = bf16_to_f32_u16(qp_ptr[lane + 96]) * sg3;
      fwht128_warp(q0, q1, q2, q3, lane);
      s_q[g][lane + 0]  = q0 * kSmScaleLog2;
      s_q[g][lane + 32] = q1 * kSmScaleLog2;
      s_q[g][lane + 64] = q2 * kSmScaleLog2;
      s_q[g][lane + 96] = q3 * kSmScaleLog2;
    }
  }
  __syncthreads();

  float qv[GROUP][4];
  #pragma unroll
  for (int g = 0; g < GROUP; ++g) {
    float4 q4 = reinterpret_cast<const float4 *>(s_q[g])[lane];
    qv[g][0] = q4.x; qv[g][1] = q4.y; qv[g][2] = q4.z; qv[g][3] = q4.w;
  }

  float m[GROUP], l[GROUP] = {}, acc[GROUP][4] = {};
  #pragma unroll
  for (int g = 0; g < GROUP; ++g) m[g] = -1e38f;
  const uint16_t *rb = rel_bias + (size_t(b) * 24 + first_head) * 1024;
  const size_t stream_slot = size_t(slot_ids ? slot_ids[b] : b);
  const int32_t *pt_row = page_table + stream_slot * page_table_stride;
  const size_t pk_stream_off = stream_slot * pk_stride;

  // Barrier-free page loop: 4 warps stride across tokens within each page.
  // Stage 6: LDS.64 pair tables + direct uniform L1 scale/bias loads eliminate all codebook/scale/bias SHFLs!
  for (int lp = p_start; lp < p_end; ++lp) {
    const int pid = pt_row[lp];
    const size_t base = (size_t(pid) * 8 + hkv) * page_size;
    const int t_base = lp * page_size;
    const int t_lim = (t_base + page_size < vis_len) ? page_size : (vis_len - t_base);
    for (int tile = 0; tile < t_lim; tile += 32) {
      const int stop = t_lim - tile < 32 ? t_lim - tile : 32;
      const int min_dist = qp - (t_base + tile + stop - 1);
      const bool tile_has_bias = (min_dist < 1024) && (qp >= t_base + tile);
      const uint32_t *vp_tile = v_pages + base + tile;

      const bool all_quant = (t_base + tile >= 8) || (pk_k_rot == nullptr);
      if (all_quant) {
        if constexpr (GROUP == 3) {
          constexpr int PREFETCH = 4;
          for (int start = warp; start < stop; start += 4 * PREFETCH) {
            uint32_t words[PREFETCH];
            #pragma unroll
            for (int u = 0; u < PREFETCH; ++u) {
              const int j = start + u * 4;
              words[u] = (j < stop) ? k_pages[(base + tile + j) * 32 + lane] : 0u;
            }
            #pragma unroll
            for (int u = 0; u < PREFETCH; u += 2) {
              const int j0 = start + u * 4;
              if (j0 >= stop) break;
              const int j1 = j0 + 4;
              const bool has1 = (j1 < stop);
              const uint32_t w0 = words[u];
              const uint32_t w1 = has1 ? words[u + 1] : 0u;

              float s0[3];
              {
                const float kr0 = __half2float(__ushort_as_half(uint16_t(vp_tile[j0])));
                const float2 k01 = s_k4_pair[w0 & 255u];
                const float2 k23 = s_k4_pair[(w0 >> 8) & 255u];
                const int d0 = qp - (t_base + tile + j0);
                const bool in_b0 = tile_has_bias && (unsigned(d0) < 1024u);
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                  float dot0 = fmaf(qv[g][0], k01.x, fmaf(qv[g][1], k01.y, fmaf(qv[g][2], k23.x, qv[g][3] * k23.y)));
                  float b0 = in_b0 ? (bf16_to_f32_u16(rb[g * 1024 + d0]) * kLog2e) : 0.f;
                  s0[g] = fmaf(warp_sum32(dot0), kr0, b0);
                }
              }

              if (has1) {
                float s1[3];
                {
                  const float kr1 = __half2float(__ushort_as_half(uint16_t(vp_tile[j1])));
                  const float2 k01 = s_k4_pair[w1 & 255u];
                  const float2 k23 = s_k4_pair[(w1 >> 8) & 255u];
                  const int d1 = qp - (t_base + tile + j1);
                  const bool in_b1 = tile_has_bias && (unsigned(d1) < 1024u);
                  #pragma unroll
                  for (int g = 0; g < 3; ++g) {
                    float dot1 = fmaf(qv[g][0], k01.x, fmaf(qv[g][1], k01.y, fmaf(qv[g][2], k23.x, qv[g][3] * k23.y)));
                    float b1 = in_b1 ? (bf16_to_f32_u16(rb[g * 1024 + d1]) * kLog2e) : 0.f;
                    s1[g] = fmaf(warp_sum32(dot1), kr1, b1);
                  }
                }
                const float vr0 = __half2float(__ushort_as_half(uint16_t(vp_tile[j0] >> 16)));
                const float vr1 = __half2float(__ushort_as_half(uint16_t(vp_tile[j1] >> 16)));
                float alpha[3], pv0[3], pv1[3];
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                  float smax = (s0[g] > s1[g]) ? s0[g] : s1[g];
                  float mn = (smax > m[g]) ? smax : m[g];
                  alpha[g] = fast_exp2f(m[g] - mn);
                  float p0 = fast_exp2f(s0[g] - mn);
                  float p1 = fast_exp2f(s1[g] - mn);
                  pv0[g] = p0 * vr0;
                  pv1[g] = p1 * vr1;
                  l[g] = fmaf(l[g], alpha[g], p0 + p1);
                  m[g] = mn;
                }
                {
                  const float2 v01 = s_v3_pair[(w0 >> 16) & 63u];
                  const float2 v23 = s_v3_pair[(w0 >> 22) & 63u];
                  #pragma unroll
                  for (int g = 0; g < 3; ++g) {
                    acc[g][0] = fmaf(acc[g][0], alpha[g], pv0[g] * v01.x);
                    acc[g][1] = fmaf(acc[g][1], alpha[g], pv0[g] * v01.y);
                    acc[g][2] = fmaf(acc[g][2], alpha[g], pv0[g] * v23.x);
                    acc[g][3] = fmaf(acc[g][3], alpha[g], pv0[g] * v23.y);
                  }
                }
                {
                  const float2 v01 = s_v3_pair[(w1 >> 16) & 63u];
                  const float2 v23 = s_v3_pair[(w1 >> 22) & 63u];
                  #pragma unroll
                  for (int g = 0; g < 3; ++g) {
                    acc[g][0] = fmaf(pv1[g], v01.x, acc[g][0]);
                    acc[g][1] = fmaf(pv1[g], v01.y, acc[g][1]);
                    acc[g][2] = fmaf(pv1[g], v23.x, acc[g][2]);
                    acc[g][3] = fmaf(pv1[g], v23.y, acc[g][3]);
                  }
                }
              } else {
                const float vr0 = __half2float(__ushort_as_half(uint16_t(vp_tile[j0] >> 16)));
                const float2 v01 = s_v3_pair[(w0 >> 16) & 63u];
                const float2 v23 = s_v3_pair[(w0 >> 22) & 63u];
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                  float mn = (s0[g] > m[g]) ? s0[g] : m[g];
                  float alpha = fast_exp2f(m[g] - mn);
                  float p0 = fast_exp2f(s0[g] - mn);
                  float pv0 = p0 * vr0;
                  l[g] = fmaf(l[g], alpha, p0);
                  acc[g][0] = fmaf(acc[g][0], alpha, pv0 * v01.x);
                  acc[g][1] = fmaf(acc[g][1], alpha, pv0 * v01.y);
                  acc[g][2] = fmaf(acc[g][2], alpha, pv0 * v23.x);
                  acc[g][3] = fmaf(acc[g][3], alpha, pv0 * v23.y);
                  m[g] = mn;
                }
              }
            }
          }
        } else {
          // Exact same 2-token paired online softmax + LDS.64 pair tables as GROUP==3 so
          // GROUP=1 and GROUP=3 stay bit-identical across B=1,3,5,8.
          constexpr int PREFETCH = 8;
          for (int start = warp; start < stop; start += 4 * PREFETCH) {
            uint32_t words[PREFETCH];
            #pragma unroll
            for (int u = 0; u < PREFETCH; ++u) {
              int j = start + u * 4;
              words[u] = j < stop ? k_pages[(base + tile + j) * 32 + lane] : 0u;
            }
            #pragma unroll
            for (int u = 0; u < PREFETCH; u += 2) {
              const int j0 = start + u * 4;
              if (j0 >= stop) break;
              const int j1 = j0 + 4;
              const bool has1 = (j1 < stop);
              const uint32_t w0 = words[u];
              const uint32_t w1 = has1 ? words[u + 1] : 0u;

              const uint32_t sc_p0 = vp_tile[j0];
              const float kr0 = __half2float(__ushort_as_half(uint16_t(sc_p0)));
              const float vr0 = __half2float(__ushort_as_half(uint16_t(sc_p0 >> 16)));
              float s0;
              {
                const float2 k01 = s_k4_pair[w0 & 255u];
                const float2 k23 = s_k4_pair[(w0 >> 8) & 255u];
                float dot0 = fmaf(qv[0][0], k01.x, fmaf(qv[0][1], k01.y, fmaf(qv[0][2], k23.x, qv[0][3] * k23.y)));
                const int d0 = qp - (t_base + tile + j0);
                float b0 = (tile_has_bias && unsigned(d0) < 1024u) ? (bf16_to_f32_u16(rb[d0]) * kLog2e) : 0.f;
                s0 = fmaf(warp_sum32(dot0), kr0, b0);
              }

              if (has1) {
                const uint32_t sc_p1 = vp_tile[j1];
                const float kr1 = __half2float(__ushort_as_half(uint16_t(sc_p1)));
                const float vr1 = __half2float(__ushort_as_half(uint16_t(sc_p1 >> 16)));
                float s1;
                {
                  const float2 k01 = s_k4_pair[w1 & 255u];
                  const float2 k23 = s_k4_pair[(w1 >> 8) & 255u];
                  float dot1 = fmaf(qv[0][0], k01.x, fmaf(qv[0][1], k01.y, fmaf(qv[0][2], k23.x, qv[0][3] * k23.y)));
                  const int d1 = qp - (t_base + tile + j1);
                  float b1 = (tile_has_bias && unsigned(d1) < 1024u) ? (bf16_to_f32_u16(rb[d1]) * kLog2e) : 0.f;
                  s1 = fmaf(warp_sum32(dot1), kr1, b1);
                }
                float smax = (s0 > s1) ? s0 : s1;
                float mn = (smax > m[0]) ? smax : m[0];
                float alpha = fast_exp2f(m[0] - mn);
                float p0 = fast_exp2f(s0 - mn);
                float p1 = fast_exp2f(s1 - mn);
                float pv0 = p0 * vr0;
                float pv1 = p1 * vr1;
                l[0] = fmaf(l[0], alpha, p0 + p1);
                m[0] = mn;
                {
                  const float2 v01 = s_v3_pair[(w0 >> 16) & 63u];
                  const float2 v23 = s_v3_pair[(w0 >> 22) & 63u];
                  acc[0][0] = fmaf(acc[0][0], alpha, pv0 * v01.x);
                  acc[0][1] = fmaf(acc[0][1], alpha, pv0 * v01.y);
                  acc[0][2] = fmaf(acc[0][2], alpha, pv0 * v23.x);
                  acc[0][3] = fmaf(acc[0][3], alpha, pv0 * v23.y);
                }
                {
                  const float2 v01 = s_v3_pair[(w1 >> 16) & 63u];
                  const float2 v23 = s_v3_pair[(w1 >> 22) & 63u];
                  acc[0][0] = fmaf(pv1, v01.x, acc[0][0]);
                  acc[0][1] = fmaf(pv1, v01.y, acc[0][1]);
                  acc[0][2] = fmaf(pv1, v23.x, acc[0][2]);
                  acc[0][3] = fmaf(pv1, v23.y, acc[0][3]);
                }
              } else {
                const float2 v01 = s_v3_pair[(w0 >> 16) & 63u];
                const float2 v23 = s_v3_pair[(w0 >> 22) & 63u];
                float mn = (s0 > m[0]) ? s0 : m[0];
                float alpha = fast_exp2f(m[0] - mn);
                float p0 = fast_exp2f(s0 - mn);
                float pv0 = p0 * vr0;
                l[0] = fmaf(l[0], alpha, p0);
                acc[0][0] = fmaf(acc[0][0], alpha, pv0 * v01.x);
                acc[0][1] = fmaf(acc[0][1], alpha, pv0 * v01.y);
                acc[0][2] = fmaf(acc[0][2], alpha, pv0 * v23.x);
                acc[0][3] = fmaf(acc[0][3], alpha, pv0 * v23.y);
                m[0] = mn;
              }
            }
          }
        }
      } else {
        for (int j = warp; j < stop; j += 4) {
          const int t = t_base + tile + j;
          float k0, k1, k2, k3, v0, v1, v2, v3;
          float kr = 1.0f, vr = 1.0f;
          if (t < 8) {
            size_t pk = pk_stream_off + (size_t(t) * 8 + hkv) * 128;
            uint2 ku = reinterpret_cast<const uint2 *>(pk_k_rot + pk)[lane];
            uint2 vu = reinterpret_cast<const uint2 *>(pk_v_rot + pk)[lane];
            k0 = bf16_to_f32_u16(uint16_t(ku.x));       k1 = bf16_to_f32_u16(uint16_t(ku.x >> 16));
            k2 = bf16_to_f32_u16(uint16_t(ku.y));       k3 = bf16_to_f32_u16(uint16_t(ku.y >> 16));
            v0 = bf16_to_f32_u16(uint16_t(vu.x));       v1 = bf16_to_f32_u16(uint16_t(vu.x >> 16));
            v2 = bf16_to_f32_u16(uint16_t(vu.y));       v3 = bf16_to_f32_u16(uint16_t(vu.y >> 16));
          } else {
            const uint32_t word = k_pages[(base + tile + j) * 32 + lane];
            const uint32_t sc_p = vp_tile[j];
            kr = __half2float(__ushort_as_half(uint16_t(sc_p)));
            vr = __half2float(__ushort_as_half(uint16_t(sc_p >> 16)));
            const float2 k01 = s_k4_pair[word & 255u];
            const float2 k23 = s_k4_pair[(word >> 8) & 255u];
            const float2 v01 = s_v3_pair[(word >> 16) & 63u];
            const float2 v23 = s_v3_pair[(word >> 22) & 63u];
            k0 = k01.x; k1 = k01.y; k2 = k23.x; k3 = k23.y;
            v0 = v01.x; v1 = v01.y; v2 = v23.x; v3 = v23.y;
          }
          const int dj = qp - t;
          const bool in_bj = tile_has_bias && (unsigned(dj) < 1024u);
          #pragma unroll
          for (int g = 0; g < GROUP; ++g) {
            float dot = fmaf(qv[g][0], k0, fmaf(qv[g][1], k1, fmaf(qv[g][2], k2, qv[g][3] * k3)));
            float bj = in_bj ? (bf16_to_f32_u16(rb[g * 1024 + dj]) * kLog2e) : 0.f;
            float sc = fmaf(warp_sum32(dot), kr, bj);
            float mn = (sc > m[g]) ? sc : m[g];
            float alpha = fast_exp2f(m[g] - mn);
            float p = fast_exp2f(sc - mn);
            float p_v = p * vr;
            l[g] = fmaf(l[g], alpha, p);
            acc[g][0] = fmaf(acc[g][0], alpha, p_v * v0);
            acc[g][1] = fmaf(acc[g][1], alpha, p_v * v1);
            acc[g][2] = fmaf(acc[g][2], alpha, p_v * v2);
            acc[g][3] = fmaf(acc[g][3], alpha, p_v * v3);
            m[g] = mn;
          }
        }
      }
    }
  }

  // Merge 4 warps once at end of split (convert m back to natural log space!).
  __shared__ float s_m[GROUP][4];
  __shared__ float s_l[GROUP][4];
  alignas(16) __shared__ float s_o[GROUP][4][128];

  #pragma unroll
  for (int g = 0; g < GROUP; ++g) {
    if (lane == 0) {
      s_m[g][warp] = (l[g] > 0.0f) ? (m[g] * kLn2) : -1e38f;
      s_l[g][warp] = l[g];
    }
    reinterpret_cast<float4 *>(s_o[g][warp])[lane] = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
  }
  __syncthreads();

  if (warp < GROUP) {
    int g = warp;
    int hq = first_head + g;
    float gm = -1e38f;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
      if (s_l[g][w] > 0.0f && s_m[g][w] > gm) gm = s_m[g][w];

    float gl = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (gm > -1e30f) {
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (s_l[g][w] > 0.0f) {
          float sc = expf(s_m[g][w] - gm);
          gl += s_l[g][w] * sc;
          float4 ov = reinterpret_cast<const float4 *>(s_o[g][w])[lane];
          o0 = fmaf(ov.x, sc, o0);
          o1 = fmaf(ov.y, sc, o1);
          o2 = fmaf(ov.z, sc, o2);
          o3 = fmaf(ov.w, sc, o3);
        }
      }
    }
    if constexpr (FUSED_SINGLE_SPLIT) {
      float sink_v = bf16_to_f32_u16(sinks[b * 24 + hq]);
      float m_all = (sink_v > gm) ? sink_v : gm;
      float exp_scale = (gm > -1e30f) ? expf(gm - m_all) : 0.0f;
      float denom = (gm > -1e30f ? gl * exp_scale : 0.0f) + expf(sink_v - m_all);
      // Match attn_combine_sink_gate_kernel:2581 exact normalization `(o * exp_scale) / denom`.
      // Permute from contiguous (4*lane + i) back to strided (lane + 32*i) via s_o[g][0] for warp FWHT!
      reinterpret_cast<float4 *>(s_o[g][0])[lane] = make_float4(
          (gm > -1e30f) ? ((o0 * exp_scale) / denom) : 0.0f,
          (gm > -1e30f) ? ((o1 * exp_scale) / denom) : 0.0f,
          (gm > -1e30f) ? ((o2 * exp_scale) / denom) : 0.0f,
          (gm > -1e30f) ? ((o3 * exp_scale) / denom) : 0.0f);
      #if !defined(__HIP_PLATFORM_AMD__)
      __syncwarp();
      #endif
      float x0 = s_o[g][0][lane + 0];
      float x1 = s_o[g][0][lane + 32];
      float x2 = s_o[g][0][lane + 64];
      float x3 = s_o[g][0][lane + 96];
      fwht128_warp(x0, x1, x2, x3, lane);
      x0 *= signs[lane + 0];
      x1 *= signs[lane + 32];
      x2 *= signs[lane + 64];
      x3 *= signs[lane + 96];
      size_t out_off = (size_t(b) * 24 + hq) * 128;
      float g0 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(gate[out_off + lane + 0])));
      float g1 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(gate[out_off + lane + 32])));
      float g2 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(gate[out_off + lane + 64])));
      float g3 = 1.0f / (1.0f + expf(-bf16_to_f32_u16(gate[out_off + lane + 96])));
      out_bf16[out_off + lane + 0]  = f32_to_bf16_u16(x0 * g0);
      out_bf16[out_off + lane + 32] = f32_to_bf16_u16(x1 * g1);
      out_bf16[out_off + lane + 64] = f32_to_bf16_u16(x2 * g2);
      out_bf16[out_off + lane + 96] = f32_to_bf16_u16(x3 * g3);
    } else {
      size_t ml_off = (size_t(b) * 24 + hq) * num_splits + sp;
      if (lane == 0) { part_m[ml_off] = gm; part_l[ml_off] = gl; }
      float *po = part_o + ml_off * 128;
      reinterpret_cast<float4 *>(po)[lane] = make_float4(o0, o1, o2, o3);
    }
  }
}

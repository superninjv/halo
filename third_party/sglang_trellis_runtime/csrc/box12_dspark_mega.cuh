// SPDX-License-Identifier: Apache-2.0
// Stage 6 Step 5: Single-Launch Cooperative Persistent DSpark 3-Layer Block-8 Draft Mega-Kernel
// (SM80/89/120). Collapses ALL 45 launches of box12_dspark_draft_k_launch (or 33 launches of
// box12_dspark_draft_prep_launch for lossless speculative rejection sampling) into ONE
// cudaLaunchCooperativeKernel launch with:
//   - SMEM-anchored control + volatile v_tid()/v_cta() LICM firewall -> 0 spills, 0 stack!
//   - Software-pipelined uint4 BF16 GEMM (M=8 read weights ONCE) & K-slot B5C unembed ONCE!
//   - Magic-bit unpack_i8x4 folded Markov Q8-g32 head (zero I2F/SGXT) + single-step CTA argmax!
//   - Lock-free monotonic PTX acquire/release grid barrier (CUDA Graph replay safe, zero host reset).
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#include <atomic>
#include <cfloat>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>

#include "box12_plan.cuh"
#include "box12_dspark.cuh"

namespace box12_dspark_mega {

inline std::atomic<uint64_t> g_dspark_mega_launches{0};

constexpr int THREADS = 256; // 8 warps/CTA
constexpr int WARPS = 8;

// Persistent device-side draft plan + lock-free grid barrier.
// Ownership contract: plan reuse relies on serialized per-drafter stream ownership; the same
// Box12DraftPlan (buffers + bar_count/bar_phase) must never execute overlapping launches on
// multiple concurrent streams.
struct alignas(256) DraftMegaPlanDev {
  Box12DraftPlan d;
  uint32_t bar_count;
  uint32_t bar_phase;
  uint32_t pad[6];
};

struct alignas(16) DraftMegaHdr {
  DraftMegaPlanDev *plan;
  uint32_t phase;
  int32_t K;
  int32_t do_greedy;
  int32_t num_ctas;
  int32_t cur_layer;
  int32_t cur_step;
};

// <= 8 KB SMEM -> >= 4 CTAs/SM on SM80/89/120!
struct alignas(16) DraftMegaSmem {
  DraftMegaHdr hdr;
  union {
    float red[256];
    float sp[2 * DSPARK_RANK];          // 2,048 B (Markov RNN state + prev_emb)
    struct {
      float m[2][4];                    //    32 B
      float l[2][4];                    //    32 B
      float o[2][4][DSPARK_HEAD_DIM];   // 4,096 B
      float buf[2][DSPARK_HEAD_DIM];    // 1,024 B (QK norm/RoPE scratch)
      float gemm[2][DSPARK_BLOCK][4];   //   256 B (2 half-CTAs x M=8 x 4 warps)
    } half;
    struct {
      float v[8];
      int32_t i[8];
    } arg;
  } sc;
};
static_assert(sizeof(DraftMegaSmem) <= 8 * 1024, "DraftMegaSmem must stay <= 8 KB for high occupancy");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ int dv_tid() {
  int v;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v));
  return v;
}
__device__ __forceinline__ int dv_cta() {
  int v;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(v));
  return v;
}
__device__ __forceinline__ DraftMegaPlanDev *dld_plan(const DraftMegaSmem &sm) {
  uint64_t p;
  asm volatile("ld.shared.u64 %0, [%1];" : "=l"(p) : "l"(__cvta_generic_to_shared(&sm.hdr.plan)));
  return reinterpret_cast<DraftMegaPlanDev *>(p);
}
__device__ __forceinline__ int32_t dld_s32(const int32_t *ptr) {
  int32_t v;
  asm volatile("ld.shared.s32 %0, [%1];" : "=r"(v) : "l"(__cvta_generic_to_shared(ptr)));
  return v;
}

__device__ __forceinline__ void dgrid_sync(DraftMegaSmem &sm) {
  __syncthreads();
  if (dv_tid() == 0) {
    DraftMegaPlanDev *plan = dld_plan(sm);
    const int num_ctas = dld_s32(&sm.hdr.num_ctas);
    uint32_t *bc = &plan->bar_count;
    uint32_t *bp = &plan->bar_phase;
    uint32_t old_arrived;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old_arrived) : "l"(bc) : "memory");
    uint32_t arrived = old_arrived + 1u;
    uint32_t next_phase = sm.hdr.phase + 1u;
    if (arrived == uint32_t(num_ctas)) {
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(bc), "r"(0u) : "memory");
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(bp), "r"(next_phase) : "memory");
    } else {
      uint32_t seen;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(bp) : "memory");
        if (seen != next_phase) asm volatile("nanosleep.u32 32;");
      } while (seen != next_phase);
    }
    sm.hdr.phase = next_phase;
  }
  __syncthreads();
}

__device__ __forceinline__ float dcta_sum256(float v, float *s_w) {
  const int t = dv_tid();
  const int warp = t >> 5;
  const int lane = t & 31;
  v = warp_sum32(v);
  if (lane == 0) s_w[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_w[lane] : 0.0f;
    tot += gpu_shfl_xor32(tot, 4);
    tot += gpu_shfl_xor32(tot, 2);
    tot += gpu_shfl_xor32(tot, 1);
    if (lane == 0) s_w[0] = tot;
  }
  __syncthreads();
  const float res = s_w[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ void dhalf_sync(int half) {
  if (half == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
  else           asm volatile("bar.sync 2, 128;" ::: "memory");
}

__device__ __forceinline__ float dhalf_sum128(float v, DraftMegaSmem &sm, int half, int wave, int lane) {
  v = warp_sum32(v);
  if (lane == 0) sm.sc.half.m[half][wave] = v;
  dhalf_sync(half);
  float tot = (sm.sc.half.m[half][0] + sm.sc.half.m[half][1])
            + (sm.sc.half.m[half][2] + sm.sc.half.m[half][3]);
  dhalf_sync(half);
  return tot;
}

// Persistent Add+RMSNorm for M=8 slots (CTAs 0..7)
__device__ __forceinline__ void dmega_add_rmsnorm(
    const float *x, float *res, const uint16_t *w_bf16, float *h_out,
    bool add_res, DraftMegaSmem &sm) {
  const int tok = dv_cta();
  if (tok >= DSPARK_BLOCK) return;
  const int tid = dv_tid();
  const float *xp = x + size_t(tok) * DSPARK_D;
  float *rp = res + size_t(tok) * DSPARK_D;
  float *hp = h_out + size_t(tok) * DSPARK_D;
  float sq = 0.0f;
  #pragma unroll 1
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    float v = add_res ? (rp[i] + xp[i]) : xp[i];
    rp[i] = v;
    sq = fmaf(v, v, sq);
  }
  float inv = rsqrtf(dcta_sum256(sq, sm.sc.red) / float(DSPARK_D) + 1e-6f);
  #pragma unroll 1
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    hp[i] = rp[i] * inv * bf16_to_f32_u16(w_bf16[i]);
  }
}

// Persistent BF16 GEMM for M=8 (2 rows per 256-thread CTA, 4 warps/row, reads weights ONCE!)
__device__ __forceinline__ void dmega_bf16_gemm_m8(
    const uint16_t *w, const float *x, float *y, int N, int K, DraftMegaSmem &sm) {
  const int tid = dv_tid();
  const int half = tid >> 7;
  const int ltid = tid & 127;
  const int wave = ltid >> 5;
  const int lane = ltid & 31;
  const int worker = dv_cta() * 2 + half;
  const int num_workers = dld_s32(&sm.hdr.num_ctas) * 2;

  for (int r = worker; r < N; r += num_workers) {
    const uint16_t *wrow = w + size_t(r) * K;
    float acc[DSPARK_BLOCK] = {0,0,0,0,0,0,0,0};
    for (int i = ltid * 8; i < K; i += 1024) {
      uint4 w8 = __ldg(reinterpret_cast<const uint4 *>(wrow + i));
      float f0 = __uint_as_float(w8.x << 16), f1 = __uint_as_float(w8.x & 0xFFFF0000u);
      float f2 = __uint_as_float(w8.y << 16), f3 = __uint_as_float(w8.y & 0xFFFF0000u);
      float f4 = __uint_as_float(w8.z << 16), f5 = __uint_as_float(w8.z & 0xFFFF0000u);
      float f6 = __uint_as_float(w8.w << 16), f7 = __uint_as_float(w8.w & 0xFFFF0000u);
      #pragma unroll
      for (int m = 0; m < DSPARK_BLOCK; ++m) {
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
    #pragma unroll
    for (int m = 0; m < DSPARK_BLOCK; ++m) {
      float v = warp_sum32(acc[m]);
      if (lane == 0) sm.sc.half.gemm[half][m][wave] = v;
    }
    dhalf_sync(half);
    if (ltid < DSPARK_BLOCK) {
      y[size_t(ltid) * N + r] =
          (sm.sc.half.gemm[half][ltid][0] + sm.sc.half.gemm[half][ltid][1]) +
          (sm.sc.half.gemm[half][ltid][2] + sm.sc.half.gemm[half][ltid][3]);
    }
    dhalf_sync(half);
  }
}

// Persistent Block-8 Q/K Head RMSNorm + NeoX FP32 RoPE (32 * 8 = 256 half-CTAs)
__device__ __forceinline__ void dmega_qk_norm_rope(
    float *qkv, const uint16_t *q_norm_w, const uint16_t *k_norm_w,
    const int32_t *anchor_pos_ptr, DraftMegaSmem &sm) {
  const int tid = dv_tid();
  const int half = tid >> 7;
  const int l = tid & 127;
  const int wave = l >> 5;
  const int lane = l & 31;
  const int worker = dv_cta() * 2 + half;
  const int num_workers = dld_s32(&sm.hdr.num_ctas) * 2;
  const int anchor_pos = *anchor_pos_ptr;
  constexpr int STRIDE = DSPARK_Q_DIM + 2 * DSPARK_K_DIM;
  constexpr int TOTAL = DSPARK_BLOCK * (DSPARK_Q_HEADS + DSPARK_KV_HEADS); // 256

  for (int wk = worker; wk < TOTAL; wk += num_workers) {
    const int slot = wk >> 5;
    const int hx = wk & 31;
    const bool is_k = (hx >= DSPARK_Q_HEADS);
    const int h = is_k ? (hx - DSPARK_Q_HEADS) : hx;
    const int pos = anchor_pos + slot;
    float *vec = qkv + size_t(slot) * STRIDE + (is_k ? (DSPARK_Q_DIM + h * DSPARK_HEAD_DIM) : (h * DSPARK_HEAD_DIM));
    const uint16_t *w = is_k ? k_norm_w : q_norm_w;

    float v = vec[l];
    float ss = dhalf_sum128(v * v, sm, half, wave, lane);
    float inv = rsqrtf(ss / float(DSPARK_HEAD_DIM) + 1e-6f);
    sm.sc.half.buf[half][l] = v * inv * bf16_to_f32_u16(w[l]);
    dhalf_sync(half);
    int pair_k = (l < 64) ? l : (l - 64);
    float freq = float(pos) * powf(DSPARK_ROPE_THETA, -float(2 * pair_k) / float(DSPARK_HEAD_DIM));
    // Pure-FP32 3-part Cody-Waite + Cephes minimax sincos (~1e-7 max abs err across pos=0..131072, well within BF16 draft tolerance; 0 stack, 0 LDL/STL).
    constexpr float kInvPiO2 = 0.63661977236758134308f;
    constexpr float kPiO2_1  = 1.5703125f;
    constexpr float kPiO2_2  = 4.837512969970703125e-4f;
    constexpr float kPiO2_3  = 7.549789948768648e-8f;
    float qf = rintf(freq * kInvPiO2);
    int q = int(qf);
    float rx = fmaf(qf, -kPiO2_3, fmaf(qf, -kPiO2_2, fmaf(qf, -kPiO2_1, freq)));
    float rx2 = rx * rx;
    float sn = rx * fmaf(rx2, fmaf(rx2, fmaf(rx2, -1.9515295891e-4f, 8.3321608736e-3f), -1.6666654611e-1f), 1.0f);
    float cs = fmaf(rx2, fmaf(rx2, fmaf(rx2, fmaf(rx2, 2.443315711809948e-5f, -1.388731625493765e-3f), 4.166664568298827e-2f), -0.5f), 1.0f);
    float s = (q & 1) ? cs : sn;
    float c = (q & 1) ? sn : cs;
    if (q & 2) s = -s;
    if ((q + 1) & 2) c = -c;
    float x1 = sm.sc.half.buf[half][pair_k], x2 = sm.sc.half.buf[half][pair_k + 64];
    vec[l] = (l < 64) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
    dhalf_sync(half);
  }
}

// Persistent DFlare GQA 3:1 Bidirectional Block-8 + Context Attention (64 half-CTAs)
__device__ __forceinline__ void dmega_dflare_attn(
    const float *qkv, const uint16_t *kc, const uint16_t *vc,
    const int32_t *anchor_pos_ptr, float *attn_out, int capacity, bool is_local,
    DraftMegaSmem &sm) {
  const int tid = dv_tid();
  const int half = tid >> 7;
  const int ltid = tid & 127;
  const int wave = ltid >> 5;
  const int lane = ltid & 31;
  const int worker = dv_cta() * 2 + half;
  const int num_workers = dld_s32(&sm.hdr.num_ctas) * 2;
  constexpr int STRIDE = DSPARK_Q_DIM + 2 * DSPARK_K_DIM;
  constexpr float scale_q = 0.08838834764831845f;
  const int anchor_pos = *anchor_pos_ptr;
  const int extent = is_local ? DSPARK_LOCAL_EXTENT : capacity;
  if (extent <= 0) return;

  for (int wk = worker; wk < DSPARK_KV_HEADS * DSPARK_BLOCK; wk += num_workers) {
    const int qslot = wk >> 3;
    const int kvh = wk & 7;
    const float *qbase = qkv + size_t(qslot) * STRIDE;
    float4 qv[3];
    float m_w[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    float l_w[3] = {0.f, 0.f, 0.f};
    float4 ov[3] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}};

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
      int h = kvh * 3 + r;
      float4 qr = *reinterpret_cast<const float4 *>(qbase + h * DSPARK_HEAD_DIM + lane * 4);
      qv[r] = make_float4(qr.x * scale_q, qr.y * scale_q, qr.z * scale_q, qr.w * scale_q);
    }

    const int ctx_cnt = (anchor_pos < extent) ? anchor_pos : extent;
    const int first = anchor_pos - ctx_cnt;
    const int first_slot = (first == 0) ? 0 : (first % extent);
    for (int j = wave; j < ctx_cnt; j += 4) {
      int slot = first_slot + j;
      if (slot >= extent) slot -= extent;
      size_t kv_off = size_t(slot) * DSPARK_K_DIM + kvh * DSPARK_HEAD_DIM + lane * 4;
      uint2 kw = *reinterpret_cast<const uint2 *>(kc + kv_off);
      float k0 = __uint_as_float(kw.x << 16), k1 = __uint_as_float(kw.x & 0xFFFF0000u);
      float k2 = __uint_as_float(kw.y << 16), k3 = __uint_as_float(kw.y & 0xFFFF0000u);
      uint2 vw = *reinterpret_cast<const uint2 *>(vc + kv_off);
      float v0 = __uint_as_float(vw.x << 16), v1 = __uint_as_float(vw.x & 0xFFFF0000u);
      float v2 = __uint_as_float(vw.y << 16), v3 = __uint_as_float(vw.y & 0xFFFF0000u);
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

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
      int h = kvh * 3 + r;
      if (lane == 0) { sm.sc.half.m[half][wave] = m_w[r]; sm.sc.half.l[half][wave] = l_w[r]; }
      sm.sc.half.o[half][wave][lane * 4 + 0] = ov[r].x;
      sm.sc.half.o[half][wave][lane * 4 + 1] = ov[r].y;
      sm.sc.half.o[half][wave][lane * 4 + 2] = ov[r].z;
      sm.sc.half.o[half][wave][lane * 4 + 3] = ov[r].w;
      dhalf_sync(half);
      float gm = fmaxf(fmaxf(sm.sc.half.m[half][0], sm.sc.half.m[half][1]),
                       fmaxf(sm.sc.half.m[half][2], sm.sc.half.m[half][3]));
      float w0 = (sm.sc.half.m[half][0] == -FLT_MAX) ? 0.0f : expf(sm.sc.half.m[half][0] - gm);
      float w1 = (sm.sc.half.m[half][1] == -FLT_MAX) ? 0.0f : expf(sm.sc.half.m[half][1] - gm);
      float w2 = (sm.sc.half.m[half][2] == -FLT_MAX) ? 0.0f : expf(sm.sc.half.m[half][2] - gm);
      float w3 = (sm.sc.half.m[half][3] == -FLT_MAX) ? 0.0f : expf(sm.sc.half.m[half][3] - gm);
      float inv_den = 1.0f / (sm.sc.half.l[half][0] * w0 + sm.sc.half.l[half][1] * w1
                            + sm.sc.half.l[half][2] * w2 + sm.sc.half.l[half][3] * w3);
      float acc = sm.sc.half.o[half][0][ltid] * w0 + sm.sc.half.o[half][1][ltid] * w1
                + sm.sc.half.o[half][2][ltid] * w2 + sm.sc.half.o[half][3][ltid] * w3;
      attn_out[size_t(qslot) * DSPARK_Q_DIM + h * DSPARK_HEAD_DIM + ltid] = acc * inv_den;
      dhalf_sync(half);
    }
  }
}

#endif // __CUDA_ARCH__ >= 800

// ============================================================================
// SINGLE-LAUNCH COOPERATIVE DSPARK 3-LAYER DRAFT MEGA-KERNEL (0 SPILLS, 0 STACK!)
// ============================================================================
__global__ __launch_bounds__(THREADS, 2) void box12_dspark_megakernel(
    DraftMegaPlanDev *__restrict__ plan_arg,
    int K_arg,
    int do_greedy_arg) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ DraftMegaSmem sm;
  {
    if (dv_tid() == 0) {
      sm.hdr.plan = plan_arg;
      uint32_t ph = 0u;
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ph) : "l"(&plan_arg->bar_phase) : "memory");
      sm.hdr.phase = ph;
      sm.hdr.K = K_arg;
      sm.hdr.do_greedy = do_greedy_arg;
      sm.hdr.num_ctas = int(gridDim.x);
      sm.hdr.cur_layer = 0;
      sm.hdr.cur_step = 0;
    }
    __syncthreads();
  }

  // Step 1: Build Block-8 embeddings (CTAs 0..7)
  {
    const int slot = dv_cta();
    if (slot < DSPARK_BLOCK) {
      const Box12DraftPlan &d = dld_plan(sm)->d;
      const int tid = dv_tid();
      float *dst = d.x_buf + size_t(slot) * DSPARK_D;
      if (slot > 0) {
        #pragma unroll 1
        for (int k = 0; k < 9; ++k) {
          int i = tid + k * 256;
          dst[i] = bf16_to_f32_u16(d.mask_embed[i]);
        }
      } else {
        float sq = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < 9; ++k) {
          float v = bf16_to_f32_u16(d.anchor_emb[tid + k * 256]);
          sq = fmaf(v, v, sq);
        }
        float inv = rsqrtf(dcta_sum256(sq, sm.sc.red) / float(DSPARK_D) + 1e-6f);
        #pragma unroll 1
        for (int k = 0; k < 9; ++k) {
          int i = tid + k * 256;
          dst[i] = bf16_to_f32_u16(d.anchor_emb[i]) * inv * bf16_to_f32_u16(d.embed_norm[i]);
        }
      }
    }
    dgrid_sync(sm);
  }

  // Step 2: 3 DFlare Transformer Layers (single non-unrolled loop, SMEM-anchored layer index -> 0 spills!)
  #pragma unroll 1
  for (;;) {
    const int li = dld_s32(&sm.hdr.cur_layer);
    if (li >= 3) break;

    {
      const Box12DraftPlan &d = dld_plan(sm)->d;
      dmega_add_rmsnorm(d.x_buf, d.res_buf, d.layers[li].input_norm, d.h_buf, li != 0, sm);
      dgrid_sync(sm);
    }
    {
      const Box12DraftPlan &d = dld_plan(sm)->d;
      const int li2 = dld_s32(&sm.hdr.cur_layer);
      dmega_bf16_gemm_m8(d.layers[li2].qkv_proj, d.h_buf, d.qkv_buf,
                         DSPARK_Q_DIM + 2 * DSPARK_K_DIM, DSPARK_D, sm);
      dgrid_sync(sm);
    }
    {
      const Box12DraftPlan &d = dld_plan(sm)->d;
      const int li2 = dld_s32(&sm.hdr.cur_layer);
      dmega_qk_norm_rope(d.qkv_buf, d.layers[li2].q_norm, d.layers[li2].k_norm, d.pos_dev, sm);
      dgrid_sync(sm);
    }
    {
      const Box12DraftPlan &d = dld_plan(sm)->d;
      const int li2 = dld_s32(&sm.hdr.cur_layer);
      const Box12DraftLayer &l = d.layers[li2];
      dmega_dflare_attn(d.qkv_buf, l.kv_k, l.kv_v, d.pos_dev, d.attn_buf, l.kv_cap, l.is_local != 0, sm);
      dgrid_sync(sm);
    }
    {
      const Box12DraftPlan &d = dld_plan(sm)->d;
      const int li2 = dld_s32(&sm.hdr.cur_layer);
      dmega_bf16_gemm_m8(d.layers[li2].o_proj, d.attn_buf, d.x_buf, DSPARK_D, DSPARK_Q_DIM, sm);
      dgrid_sync(sm);
    }
    {
      const Box12DraftPlan &d = dld_plan(sm)->d;
      const int li2 = dld_s32(&sm.hdr.cur_layer);
      dmega_add_rmsnorm(d.x_buf, d.res_buf, d.layers[li2].post_attn_norm, d.h_buf, true, sm);
      dgrid_sync(sm);
    }
    {
      const Box12DraftPlan &d = dld_plan(sm)->d;
      const int li2 = dld_s32(&sm.hdr.cur_layer);
      dmega_bf16_gemm_m8(d.layers[li2].gu_proj, d.h_buf, d.gu_buf, 2 * DSPARK_INTER, DSPARK_D, sm);
      dgrid_sync(sm);
    }
    {
      const Box12DraftPlan &d = dld_plan(sm)->d;
      const int tot = DSPARK_BLOCK * DSPARK_INTER;
      const int stride_t = dld_s32(&sm.hdr.num_ctas) * THREADS;
      for (int idx = dv_cta() * THREADS + dv_tid(); idx < tot; idx += stride_t) {
        int m = idx / DSPARK_INTER;
        int i = idx - m * DSPARK_INTER;
        const float *gm = d.gu_buf + size_t(m) * (2 * DSPARK_INTER);
        float g = gm[i];
        float u = gm[DSPARK_INTER + i];
        d.act_buf[idx] = (g / (1.0f + expf(-g))) * u;
      }
      dgrid_sync(sm);
    }
    {
      const Box12DraftPlan &d = dld_plan(sm)->d;
      const int li2 = dld_s32(&sm.hdr.cur_layer);
      dmega_bf16_gemm_m8(d.layers[li2].down_proj, d.act_buf, d.x_buf, DSPARK_D, DSPARK_INTER, sm);
      dgrid_sync(sm);
    }

    if (dv_tid() == 0) sm.hdr.cur_layer = sm.hdr.cur_layer + 1;
    __syncthreads();
  }

  // Step 3: Fused Final Norm (CTAs 0..7) || Mix+RMSNorm last_taps->f_rnn (CTA 8) || Zero rnn_state (CTA 9)
  {
    const int cta = dv_cta();
    const Box12DraftPlan &d = dld_plan(sm)->d;
    if (cta < DSPARK_BLOCK) {
      dmega_add_rmsnorm(d.x_buf, d.res_buf, d.final_norm, d.h_buf, true, sm);
    } else if (cta == DSPARK_BLOCK) {
      const int tid = dv_tid();
      const float *t0 = d.last_taps_dev + 0 * DSPARK_D;
      const float *t1 = d.last_taps_dev + 1 * DSPARK_D;
      const float *t2 = d.last_taps_dev + 2 * DSPARK_D;
      const float *t3 = d.last_taps_dev + 3 * DSPARK_D;
      const float a0 = d.alpha[0], a1 = d.alpha[1], a2 = d.alpha[2], a3 = d.alpha[3];
      float sq = 0.0f;
      #pragma unroll 1
      for (int k = 0; k < 9; ++k) {
        int i = tid + k * 256;
        float v = a0 * t0[i] + a1 * t1[i] + a2 * t2[i] + a3 * t3[i];
        sq = fmaf(v, v, sq);
      }
      float inv = rsqrtf(dcta_sum256(sq, sm.sc.red) / float(DSPARK_D) + 1e-6f);
      #pragma unroll 1
      for (int k = 0; k < 9; ++k) {
        int i = tid + k * 256;
        float v = a0 * t0[i] + a1 * t1[i] + a2 * t2[i] + a3 * t3[i];
        d.f_rnn_buf[i] = v * inv * bf16_to_f32_u16(d.markov_dflare_norm[i]);
      }
    } else if (cta == DSPARK_BLOCK + 1) {
      d.rnn_state[dv_tid()] = 0.0f;
    }
    dgrid_sync(sm);
  }

  // Step 4: Fused markov_ctx_proj (half-CTAs 0..767) || add_hidden_bias_bf16 (CTAs 0..K-1? No, run after!)
  // Run markov_ctx_proj across ALL half-CTAs + add_hidden_bias_bf16 across K extra half-CTAs -> 1 barrier!
  {
    const Box12DraftPlan &d = dld_plan(sm)->d;
    const int K = dld_s32(&sm.hdr.K);
    const int tid = dv_tid();
    const int half = tid >> 7;
    const int ltid = tid & 127;
    const int wave = ltid >> 5;
    const int lane = ltid & 31;
    const int worker = dv_cta() * 2 + half;
    const int num_workers = dld_s32(&sm.hdr.num_ctas) * 2;
    const float *proposals = d.h_buf + DSPARK_D;

    // First 768 workers: markov_ctx_proj; next K workers: add_hidden_bias_bf16 (100% independent!)
    for (int wk = worker; wk < 3 * DSPARK_RANK + K; wk += num_workers) {
      if (wk < 3 * DSPARK_RANK) {
        const int r = wk;
        const uint16_t *row_h = d.markov_w_hf + size_t(r) * (2 * DSPARK_D);
        const uint16_t *row_f = row_h + DSPARK_D;
        float acc_f = 0.0f;
        float acc_h[DSPARK_K_MAX] = {0,0,0,0,0,0,0};
        for (int i = ltid * 8; i < DSPARK_D; i += 1024) {
          uint4 wf = __ldg(reinterpret_cast<const uint4 *>(row_f + i));
          float4 fx0 = *reinterpret_cast<const float4 *>(d.f_rnn_buf + i);
          float4 fx1 = *reinterpret_cast<const float4 *>(d.f_rnn_buf + i + 4);
          acc_f = fmaf(__uint_as_float(wf.x << 16), fx0.x, acc_f);
          acc_f = fmaf(__uint_as_float(wf.x & 0xFFFF0000u), fx0.y, acc_f);
          acc_f = fmaf(__uint_as_float(wf.y << 16), fx0.z, acc_f);
          acc_f = fmaf(__uint_as_float(wf.y & 0xFFFF0000u), fx0.w, acc_f);
          acc_f = fmaf(__uint_as_float(wf.z << 16), fx1.x, acc_f);
          acc_f = fmaf(__uint_as_float(wf.z & 0xFFFF0000u), fx1.y, acc_f);
          acc_f = fmaf(__uint_as_float(wf.w << 16), fx1.z, acc_f);
          acc_f = fmaf(__uint_as_float(wf.w & 0xFFFF0000u), fx1.w, acc_f);

          uint4 wh = __ldg(reinterpret_cast<const uint4 *>(row_h + i));
          float h0 = __uint_as_float(wh.x << 16), h1 = __uint_as_float(wh.x & 0xFFFF0000u);
          float h2 = __uint_as_float(wh.y << 16), h3 = __uint_as_float(wh.y & 0xFFFF0000u);
          float h4 = __uint_as_float(wh.z << 16), h5 = __uint_as_float(wh.z & 0xFFFF0000u);
          float h6 = __uint_as_float(wh.w << 16), h7 = __uint_as_float(wh.w & 0xFFFF0000u);
          #pragma unroll
          for (int s = 0; s < DSPARK_K_MAX; ++s) {
            if (s < K) {
              const float *hs = proposals + size_t(s) * DSPARK_D + i;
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
        }
        float vf = warp_sum32(acc_f);
        if (lane == 0) sm.sc.half.m[half][wave] = vf;
        #pragma unroll
        for (int s = 0; s < DSPARK_K_MAX; ++s) {
          if (s < K) {
            float vh = warp_sum32(acc_h[s]);
            if (lane == 0) sm.sc.half.gemm[half][s][wave] = vh;
          }
        }
        dhalf_sync(half);
        if (ltid == 0) {
          float base = bf16_to_f32_u16(d.markov_rnn_bias[r])
                     + (sm.sc.half.m[half][0] + sm.sc.half.m[half][1])
                     + (sm.sc.half.m[half][2] + sm.sc.half.m[half][3]);
          for (int s = 0; s < K; ++s) {
            d.ctx_proj_buf[size_t(s) * (3 * DSPARK_RANK) + r] =
                base + (sm.sc.half.gemm[half][s][0] + sm.sc.half.gemm[half][s][1])
                     + (sm.sc.half.gemm[half][s][2] + sm.sc.half.gemm[half][s][3]);
          }
        }
        dhalf_sync(half);
      } else {
        const int s = wk - 3 * DSPARK_RANK;
        const float *src = proposals + size_t(s) * DSPARK_D;
        uint16_t *dst = d.h_base_bf16 + size_t(s) * DSPARK_D;
        for (int i = ltid; i < DSPARK_D; i += 128)
          dst[i] = f32_to_bf16_u16(src[i] + bf16_to_f32_u16(d.markov_hidden_out_b[i]));
      }
    }
    dgrid_sync(sm);
  }

  // Step 5: Unpack-Once B5C Unembed into d.base_logits[K, vocab] (reads 145 MB ONCE for K<=4!)
  {
    const Box12DraftPlan &d = dld_plan(sm)->d;
    const int K = dld_s32(&sm.hdr.K);
    const Box12Projection &u = d.unembed;
    const int tid = dv_tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = dv_cta() * WARPS + warp;
    const int num_warps = dld_s32(&sm.hdr.num_ctas) * WARPS;
    const int rgs = (u.rows + 31) >> 5;
    const int col_chunks = u.cols >> 5;
    const int n_bt = (K + 3) >> 2;
    const int total_wt = n_bt * rgs;

    for (int wt = global_warp; wt < total_wt; wt += num_warps) {
      const int bt = wt / rgs;
      const int rg = wt - bt * rgs;
      const int b_base = bt * 4;
      const int row = rg * 32 + lane;
      if (row >= u.rows) continue;
      const uint32_t *wbase = u.words + size_t(rg) * col_chunks * 5 * 32 + lane;
      const __half *sbase = u.scales + size_t(rg) * col_chunks * 32 + lane;
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      uint32_t w0 = __ldg(&wbase[0]), w1 = __ldg(&wbase[32]), w2 = __ldg(&wbase[64]),
               w3 = __ldg(&wbase[96]), w4 = __ldg(&wbase[128]);
      float sc = __half2float(__ldg(&sbase[0]));
      for (int cc = 0; cc < col_chunks; ++cc) {
        uint32_t nw0 = 0, nw1 = 0, nw2 = 0, nw3 = 0, nw4 = 0;
        float nsc = 0.0f;
        if (cc + 1 < col_chunks) {
          const uint32_t *nwp = wbase + size_t(cc + 1) * 160;
          nw0 = __ldg(&nwp[0]); nw1 = __ldg(&nwp[32]); nw2 = __ldg(&nwp[64]);
          nw3 = __ldg(&nwp[96]); nw4 = __ldg(&nwp[128]);
          nsc = __half2float(__ldg(&sbase[size_t(cc + 1) * 32]));
        }
        dot32_b5_unpack_once<4>(w0, w1, w2, w3, w4, sc, d.h_base_bf16, b_base, K, u.cols, cc, acc);
        w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
      }
      #pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        if (b_base + bi < K) d.base_logits[size_t(b_base + bi) * u.rows + row] = acc[bi];
      }
    }
  }

  // Step 6: Optional K-step Greedy Recurrent Markov Head (RNN + Folded Q8 Magic-Bit Argmax!)
  if (dld_s32(&sm.hdr.do_greedy) != 0) {
    dgrid_sync(sm);
    #pragma unroll 1
    for (;;) {
      const int step = dld_s32(&sm.hdr.cur_step);
      if (step >= dld_s32(&sm.hdr.K)) break;

      // 6a. Markov RNN step on CTA 0 (256 threads)
      if (dv_cta() == 0) {
        const Box12DraftPlan &d = dld_plan(sm)->d;
        const int tid = dv_tid();
        const float *ctx_s = d.ctx_proj_buf + size_t(step) * (3 * DSPARK_RANK);
        const int tok = *d.prev_tok_dev;
        sm.sc.sp[tid] = d.rnn_state[tid];
        sm.sc.sp[DSPARK_RANK + tid] = bf16_to_f32_u16(d.markov_w1[size_t(tok) * DSPARK_RANK + tid]);
        __syncthreads();
        auto dot_row = [&](int row) -> float {
          const uint16_t *rw = d.markov_w_sp + size_t(row) * (2 * DSPARK_RANK);
          float acc = ctx_s[row];
          #pragma unroll 8
          for (int k = 0; k < 2 * DSPARK_RANK; k += 8) {
            uint4 w8 = *reinterpret_cast<const uint4 *>(rw + k);
            acc = fmaf(__uint_as_float(w8.x << 16),         sm.sc.sp[k + 0], acc);
            acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), sm.sc.sp[k + 1], acc);
            acc = fmaf(__uint_as_float(w8.y << 16),         sm.sc.sp[k + 2], acc);
            acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), sm.sc.sp[k + 3], acc);
            acc = fmaf(__uint_as_float(w8.z << 16),         sm.sc.sp[k + 4], acc);
            acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), sm.sc.sp[k + 5], acc);
            acc = fmaf(__uint_as_float(w8.w << 16),         sm.sc.sp[k + 6], acc);
            acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), sm.sc.sp[k + 7], acc);
          }
          return acc;
        };
        float gate = 1.0f / (1.0f + expf(-dot_row(tid)));
        float cand = tanhf(dot_row(DSPARK_RANK + tid));
        float out = tanhf(dot_row(2 * DSPARK_RANK + tid));
        float new_st = gate * sm.sc.sp[tid] + (1.0f - gate) * cand;
        d.rnn_state[tid] = bf16_to_f32_u16(f32_to_bf16_u16(new_st));
        d.rnn_latent[tid] = bf16_to_f32_u16(f32_to_bf16_u16(out));
      }
      dgrid_sync(sm);

      // 6b. Persistent Folded Q8-g32 Markov Head + In-CTA Argmax (zero I2F/SGXT!)
      {
        const Box12DraftPlan &d = dld_plan(sm)->d;
        const int step2 = dld_s32(&sm.hdr.cur_step);
        const int vocab = d.unembed.rows;
        const int rgs = (vocab + 31) >> 5;
        const int tid = dv_tid();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int cta = dv_cta();
        const int num_ctas = dld_s32(&sm.hdr.num_ctas);
        const int global_warp = cta * WARPS + warp;
        const int num_warps = num_ctas * WARPS;
        const float *base_logits_s = d.base_logits + size_t(step2) * vocab;
        const float4 *lat4 = reinterpret_cast<const float4 *>(d.rnn_latent);

        float best_v = -FLT_MAX;
        int32_t best_i = vocab;
        for (int rg = global_warp; rg < rgs; rg += num_warps) {
          const int row = rg * 32 + lane;
          if (row < vocab) {
            float acc = base_logits_s[row];
            const uint32_t *wbase = d.fold_words + size_t(rg) * 64 * 32 + lane;
            const __half *sbase = d.fold_scales + size_t(rg) * 8 * 32 + lane;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
              float sc = __half2float(__ldg(&sbase[g * 32]));
              float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
              const uint32_t *wp = wbase + g * 8 * 32;
              #pragma unroll
              for (int wi = 0; wi < 8; ++wi) {
                const uint32_t ux = __ldg(&wp[wi * 32]) ^ 0x80808080u;
                const float4 lv = lat4[g * 8 + wi];
                constexpr uint32_t kMagic = 0x4B400000u;
                constexpr float kBias = -12583040.0f;
                a0 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7650u)) + kBias, lv.x, a0);
                a1 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7651u)) + kBias, lv.y, a1);
                a2 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7652u)) + kBias, lv.z, a2);
                a3 = fmaf(__uint_as_float(__byte_perm(ux, kMagic, 0x7653u)) + kBias, lv.w, a3);
              }
              acc = fmaf((a0 + a1) + (a2 + a3), sc, acc);
            }
            if (acc > best_v || (acc == best_v && row < best_i)) {
              best_v = acc;
              best_i = row;
            }
          }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          float ov = gpu_shfl_down32(best_v, off);
          int32_t oi = __float_as_int(gpu_shfl_down32(__int_as_float(best_i), off));
          if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { sm.sc.arg.v[warp] = best_v; sm.sc.arg.i[warp] = best_i; }
        __syncthreads();
        if (tid == 0) {
          float bv = sm.sc.arg.v[0]; int32_t bi = sm.sc.arg.i[0];
          for (int k = 1; k < WARPS; ++k) {
            if (sm.sc.arg.v[k] > bv || (sm.sc.arg.v[k] == bv && sm.sc.arg.i[k] < bi)) {
              bv = sm.sc.arg.v[k]; bi = sm.sc.arg.i[k];
            }
          }
          d.arg_vals[cta] = bv;
          d.arg_ids[cta] = bi;
        }
      }
      dgrid_sync(sm);

      // 6c. CTA 0 final argmax over num_ctas entries -> *prev_tok_dev & draft_out_dev[step]
      if (dv_cta() == 0) {
        const Box12DraftPlan &d = dld_plan(sm)->d;
        const int num_ctas = dld_s32(&sm.hdr.num_ctas);
        const int step2 = dld_s32(&sm.hdr.cur_step);
        const int tid = dv_tid();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        float bv = -FLT_MAX;
        int32_t bi = 0x7FFFFFFF;
        for (int i = tid; i < num_ctas; i += THREADS) {
          float v = d.arg_vals[i];
          int32_t id = d.arg_ids[i];
          if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          float ov = gpu_shfl_down32(bv, off);
          int32_t oi = __float_as_int(gpu_shfl_down32(__int_as_float(bi), off));
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm.sc.arg.v[warp] = bv; sm.sc.arg.i[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
          float gv = sm.sc.arg.v[0]; int32_t gi = sm.sc.arg.i[0];
          for (int k = 1; k < WARPS; ++k) {
            if (sm.sc.arg.v[k] > gv || (sm.sc.arg.v[k] == gv && sm.sc.arg.i[k] < gi)) {
              gv = sm.sc.arg.v[k]; gi = sm.sc.arg.i[k];
            }
          }
          *d.prev_tok_dev = gi;
          d.draft_out_dev[step2] = gi;
        }
      }
      __syncthreads();
      if (dv_tid() == 0) sm.hdr.cur_step = sm.hdr.cur_step + 1;
      dgrid_sync(sm);
    }
  }
#endif
}

// ---- Immutable non-evicting host-side device plan cache (safe across all captured CUDA Graphs!) ----
struct DraftMegaSlot {
  Box12DraftPlan d;
  uint64_t hash;
  DraftMegaPlanDev *dev;
  int dev_id;
};

static inline uint64_t dfnv1a_bytes(const void *p, size_t n, uint64_t h) {
  const uint8_t *b = reinterpret_cast<const uint8_t *>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= uint64_t(b[i]);
    h *= 1099511628211ull;
  }
  return h;
}

static inline DraftMegaPlanDev *get_or_upload_draft_mega_plan(
    const Box12DraftPlan *d, gpuStream_t stream) {
  int dev_id = 0;
  if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) return nullptr;
  uint64_t h = dfnv1a_bytes(d, sizeof(*d), 14695981039346656037ull);

  static std::mutex mu;
  static constexpr size_t kMaxPlansPerDevice = 256;
  static std::deque<DraftMegaSlot> pool;
  static size_t dev_counts[16] = {};

  std::lock_guard<std::mutex> lock(mu);
  for (const auto &slot : pool) {
    if (slot.dev_id == dev_id && slot.hash == h &&
        std::memcmp(&slot.d, d, sizeof(*d)) == 0) {
      return slot.dev;
    }
  }

  // Never allocate/upload during CUDA Graph capture, and never evict/free prior plans that
  // may remain embedded in captured graphs; fall back cleanly to conventional launch if full.
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
      cap_status != cudaStreamCaptureStatusNone) {
    return nullptr;
  }
  if (dev_counts[dev_id] >= kMaxPlansPerDevice) return nullptr;

  DraftMegaPlanDev *dev_ptr = nullptr;
  if (cudaMalloc(&dev_ptr, sizeof(DraftMegaPlanDev)) != cudaSuccess) return nullptr;
  if (cudaMemsetAsync(&dev_ptr->bar_count, 0, 2 * sizeof(uint32_t), stream) != cudaSuccess) {
    cudaFree(dev_ptr);
    return nullptr;
  }

  DraftMegaSlot slot{};
  slot.d = *d;
  slot.hash = h;
  slot.dev = dev_ptr;
  slot.dev_id = dev_id;

  if (cudaMemcpyAsync(&dev_ptr->d, &slot.d, sizeof(*d), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    cudaFree(dev_ptr);
    return nullptr;
  }
  pool.push_back(slot);
  dev_counts[dev_id] += 1;
  return dev_ptr;
}

static inline int try_launch_dspark_megakernel(
    const Box12DraftPlan *d, int K, int do_greedy, gpuStream_t stream) {
  // Cooperative DSpark megakernel is opt-in (default OFF): conv CUDA Graphs beat it by 1.51x on SM120.
  const char *dis = std::getenv("SGLANG_TRELLIS_DISABLE_MEGAKERNEL");
  if (dis && dis[0] == '1') return 1;
  const char *en = std::getenv("SGLANG_TRELLIS_ENABLE_MEGAKERNEL");
  if (!(en && en[0] == '1')) return 1;
  if (!d || K < 1 || K > DSPARK_K_MAX) return 1;
  if (d->unembed.cols != DSPARK_D || d->unembed.rows <= 0) return 1;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 1;
  static std::atomic<int> cached_grid[16]{};
  int num_ctas = cached_grid[dev].load(std::memory_order_relaxed);
  if (num_ctas == 0) {
    int coop_ok = 0, sms = 0, bpsm = 0;
    if (cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev) != cudaSuccess || !coop_ok) {
      cached_grid[dev].store(-1, std::memory_order_relaxed);
      return 1;
    }
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
      cached_grid[dev].store(-1, std::memory_order_relaxed);
      return 1;
    }
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, box12_dspark_megakernel, THREADS, 0) != cudaSuccess || bpsm <= 0) {
      cached_grid[dev].store(-1, std::memory_order_relaxed);
      return 1;
    }
    int ctas_per_sm = (bpsm >= 3) ? 3 : bpsm;
    num_ctas = sms * ctas_per_sm;
    if (num_ctas < 10) {
      cached_grid[dev].store(-1, std::memory_order_relaxed);
      return 1;
    }
    cached_grid[dev].store(num_ctas, std::memory_order_relaxed);
  }
  if (num_ctas < 10) return 1;
  const int max_arg_blocks = (d->unembed.rows + 127) / 128;
  if (num_ctas > max_arg_blocks) num_ctas = max_arg_blocks;
  if (num_ctas < 10) return 1;

  DraftMegaPlanDev *d_plan = get_or_upload_draft_mega_plan(d, stream);
  if (!d_plan) return 1;

  void *args[] = { &d_plan, &K, &do_greedy };
  cudaError_t err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void *>(box12_dspark_megakernel),
      dim3(num_ctas), dim3(THREADS), args, 0, stream);
  if (err == cudaErrorCooperativeLaunchTooLarge) {
    (void)cudaGetLastError();
    cached_grid[dev].store(-1, std::memory_order_relaxed);
    return 1;
  }
  if (err != cudaSuccess) return -int(err);
  g_dspark_mega_launches.fetch_add(1, std::memory_order_relaxed);
  return 0;
}

}  // namespace box12_dspark_mega
#endif  // !__HIP_PLATFORM_AMD__

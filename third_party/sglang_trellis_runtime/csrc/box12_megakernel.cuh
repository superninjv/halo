// SPDX-License-Identifier: Apache-2.0
// Stage 6 Single-Launch Cooperative Persistent Mega-Kernel for Box-12 (B = 1..8, SM80/89/120).
// Collapses all ~829 per-token kernel launches across 48 visits + final norm + unembed into ONE
// cudaLaunchCooperativeKernel launch (2 CTAs/SM x 256 threads = 3,008 resident warps on 188-SM SM120):
//   - Pins Trellis b2/b3/b4 FP32 codebooks + TQ K4/V3 LDS.64 pair tables ONCE in SMEM (<=44 KB)
//     for all 48 visits (73,728 LUT rebuilds -> 1 per token!).
//   - SMEM-anchored MegaHdr (volatile ld.shared) + volatile v_tid()/v_cta() PTX readers prevent
//     LLVM LICM from hoisting 50+ pointers/indices across the 48-visit loop -> 0 register spills,
//     0 stack frame, 0 LDL/STL!
//   - Aggressive intra-kernel barrier & DRAM fusion:
//       * 1-CTA/token RMSNorm, DepthMix, Cross4+Curr, and fused B=1 PostAttn->MLP (0 internal barriers).
//       * In-CTA 8-warp B5C Multi-5 with BT=1/BT=5 unpack-once (0 part_gu traffic, -48 barriers,
//         reads dense weights ONCE for DSpark K=4 B=5 verify!).
//       * Fused Q/Rel clip + RelBias proj in one half-CTA (0 rel_buf round-trip, -48 barriers!).
//       * All-CTA SMEM pick8 + 1-warp expert sort before MoE GU (-48 barriers + L1 expert broadcast!).
//       * Lock-free monotonic PTX acquire/release grid barrier with nanosleep backoff
//         (safe across infinite CUDA Graph replays with zero host reset).
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>

#include "box12_plan.cuh"

namespace box12_mega {

inline std::atomic<uint64_t> g_s1_mega_launches{0};

constexpr int H = 2304;
constexpr int INTER = 1152;
constexpr int THREADS = 256; // 8 warps/CTA
constexpr int WARPS = 8;
constexpr int SLIDING_SPLITS = 24;

// Precomputed per-visit schedule entry stored in device MegaPlanDev (zero branching in kernel!).
struct VisitStep {
  uint8_t layer;       // 0..23
  uint8_t index;       // 0..47
  uint8_t messages;    // 0 or 1 (p != 0)
  uint8_t cross_idx;   // 0..11 when messages==1
  uint8_t pre_flags;   // bit0: copy pre_hidden->hidden; bit1: emit_tap(slot)
  uint8_t tap_slot;    // 0, 1, 2
  uint8_t post_flags;  // bit0: copy hidden->pre_hidden; bit1: end-of-loop-pass copy prev_blocks/prev_hidden
  uint8_t reset_nblk;  // 1 = reset nblocks = pre_nblocks before visit
};

// Persistent device-side plan + visit schedule + lock-free grid barrier + small reduction scratch.
// Ownership contract: plan reuse assumes serialized per-workspace stream execution. A single
// Box12WorkspacePlan (and its paired MegaPlanDev) must never have overlapping concurrent launches
// on multiple streams, because both `w.*` scratch and `bar_count`/`bar_phase` are per-plan/workspace.
struct alignas(256) MegaPlanDev {
  Box12ModelPlan m;
  Box12CachePlan c;
  Box12WorkspacePlan w;
  VisitStep steps[48];
  int num_steps;
  int pad0;
  uint32_t bar_count;
  uint32_t bar_phase;
  uint32_t pad[4];
  float red[2048]; // >= 3 * 8 * 72 = 1,728 entries for MessageGate Step 3
};
static_assert(3 * 8 * 72 <= 2048, "MegaPlanDev::red must fit 3 controllers x B<=8 x 72 rgs");

// SMEM-resident control header anchored via volatile LDS so ZERO values stay live across grid_sync!
struct alignas(16) MegaHdr {
  MegaPlanDev *plan;
  uint64_t dspark_taps_ptr;
  uint32_t phase;
  int32_t B;
  int32_t num_ctas;
  int32_t n_steps;
  int32_t vs;
  int32_t nblocks;
  int32_t pre_nblocks;
  int32_t prev;
  int32_t return_all_logits;
  int32_t tq_n_splits;
  int32_t dspark_taps_stride;
  // Current visit state reloaded via ld_s32 inside each phase (0 live regs across barriers!):
  int32_t cur_layer;
  int32_t cur_index;
  int32_t cur_messages;
  int32_t cur_cross_idx;
  int32_t cur_sl;
  int32_t cur_pre_flags;
  int32_t cur_tap_slot;
  int32_t cur_post_flags;
  int32_t pad0;
  int32_t exp_ids[64];  // B<=8 * 8 experts cached in SMEM by all-CTA pick8
  float route_w[64];    // B<=8 * 8 routing weights cached in SMEM
  uint8_t sorted_m[64]; // Expert-sorted slot order so shared experts broadcast in SM L1!
};

// Shared memory layout (42,144 B <= 44 KB -> 2 CTAs/SM = 84 KB <= 100 KB on SM80/86/89/90/100/120!).
struct alignas(16) MegaSmem {
  MegaHdr hdr;             //    672 B (pinned control + SMEM router/sort cache)
  // Pinned ONCE at kernel entry for ALL 48 visits:
  float tbl2_f[1024];      //  4,096 B (all 512<<1 = 1024 2-bit Trellis entries)
  float tbl3_f[2048];      //  8,192 B (all 512<<2 = 2048 3-bit Trellis entries)
  float tbl4_f[4096];      // 16,384 B (all 512<<3 = 4096 4-bit Trellis entries)
  float2 tq_k4_pair[256];  //  2,048 B
  float2 tq_v3_pair[64];   //    512 B
  // Phase-local scratch (never live across phases):
  union {
    struct {
      float x_f32[H];      //  9,216 B
      float red[256];      //  1,024 B
    } vec;
    struct {
      float q[2][3][128];  //  3,072 B
      float m[2][3][4];    //     96 B
      float l[2][3][4];    //     96 B
      float o[2][4][128];  //  4,096 B
      float s_acc[2][4][32]; // 1,024 B
    } half;
    struct {
      float s_acc[8][5][32]; // 5,120 B (in-CTA 8-warp B5C Multi-5 BT<=5 reduction!)
    } m5;
  } sc;
};
static_assert(sizeof(MegaSmem) <= 44 * 1024, "MegaSmem must stay <= 44 KB for 2 CTAs/SM");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

// Volatile special-register and SMEM readers: 1-cycle uniform ops that act as LLVM LICM firewalls
// so zero thread/CTA indices or SMEM addresses are hoisted into the prologue!
__device__ __forceinline__ int v_tid() {
  int v;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v));
  return v;
}
__device__ __forceinline__ int v_cta() {
  int v;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(v));
  return v;
}
__device__ __forceinline__ MegaPlanDev *ld_plan(const MegaSmem &sm) {
  uint64_t p;
  asm volatile("ld.shared.u64 %0, [%1];" : "=l"(p) : "l"(__cvta_generic_to_shared(&sm.hdr.plan)));
  return reinterpret_cast<MegaPlanDev *>(p);
}
__device__ __forceinline__ int32_t ld_s32(const int32_t *ptr) {
  int32_t v;
  asm volatile("ld.shared.s32 %0, [%1];" : "=r"(v) : "l"(__cvta_generic_to_shared(ptr)));
  return v;
}
__device__ __forceinline__ uint64_t ld_u64(const uint64_t *ptr) {
  uint64_t v;
  asm volatile("ld.shared.u64 %0, [%1];" : "=l"(v) : "l"(__cvta_generic_to_shared(ptr)));
  return v;
}

// Lock-free monotonic acquire/release GPU grid barrier with nanosleep backoff (CUDA Graph safe!).
__device__ __forceinline__ void grid_sync(MegaSmem &sm) {
  __syncthreads();
  if (v_tid() == 0) {
    MegaPlanDev *plan = ld_plan(sm);
    const int num_ctas = ld_s32(&sm.hdr.num_ctas);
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

__device__ __forceinline__ float cta_sum256(float v, float *s_w) {
  const int t = v_tid();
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

// 4-warp (128-thread half-CTA) reductions using bar.sync (half+1) and s_acc[half][0][0..3].
__device__ __forceinline__ float half_sum128(float v, MegaSmem &sm, int half, int wave, int lane) {
  v = warp_sum32(v);
  if (lane == 0) sm.sc.half.s_acc[half][0][wave] = v;
  asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
  float tot = (sm.sc.half.s_acc[half][0][0] + sm.sc.half.s_acc[half][0][1])
            + (sm.sc.half.s_acc[half][0][2] + sm.sc.half.s_acc[half][0][3]);
  asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
  return tot;
}

__device__ __forceinline__ float half_max128(float v, MegaSmem &sm, int half, int wave, int lane) {
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, gpu_shfl_xor32(v, off));
  if (lane == 0) sm.sc.half.s_acc[half][0][wave] = v;
  asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
  float mx = fmaxf(fmaxf(sm.sc.half.s_acc[half][0][0], sm.sc.half.s_acc[half][0][1]),
                   fmaxf(sm.sc.half.s_acc[half][0][2], sm.sc.half.s_acc[half][0][3]));
  asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
  return mx;
}

// ---- Helper: 1-CTA/token RMSNorm (256 threads x 9 stripes = 2304, ZERO internal grid_sync!) ----
__device__ __forceinline__ void mega_rmsnorm_1cta(
    const uint16_t *x_bf16, const uint16_t *w_bf16, uint16_t *out_bf16,
    float *s_w, int B, float eps) {
  const int b = v_cta();
  if (b >= B) return;
  const int tid = v_tid();
  const uint16_t *xp = x_bf16 + size_t(b) * H;
  float sq = 0.0f;
  #pragma unroll 1
  for (int k = 0; k < 9; ++k) {
    float v = bf16_to_f32_u16(xp[tid + k * 256]);
    sq = fmaf(v, v, sq);
  }
  const float inv = rsqrtf(cta_sum256(sq, s_w) / float(H) + eps);
  uint16_t *op = out_bf16 + size_t(b) * H;
  #pragma unroll 1
  for (int k = 0; k < 9; ++k) {
    const int idx = tid + k * 256;
    const float v = bf16_to_f32_u16(xp[idx]);
    const float wv = w_bf16 ? bf16_to_f32_u16(w_bf16[idx]) : 1.0f;
    op[idx] = f32_to_bf16_u16(v * inv * wv);
  }
}

// ---- Helper: 1-CTA/token Algebraic DepthMix (+ optional RMSNorm), ZERO internal grid_sync! ----
// Compact non-unrolled loops keep code size small (~400 insts vs 4,569!) and register count <32!
__device__ __forceinline__ void mega_depth_mix_1cta(
    uint16_t *const *blocks, int n_blk, const uint16_t *extra_bf16, const float *extra_f32,
    const float *queries, int Q_run,
    const uint16_t *nw0, const uint16_t *nw1, const uint16_t *nw2,
    float *out_f32, uint16_t *out_bf16, float *s_w, int B, float eps) {
  const int b = v_cta();
  if (b >= B) return;
  const int tid = v_tid();
  const int has_eb = (extra_bf16 != nullptr) ? 1 : 0;
  const int has_ef = (extra_f32 != nullptr) ? 1 : 0;
  const int S = n_blk + has_eb + has_ef;

  float *s_ir = s_w + 16;
  float *s_sc = s_w + 24;
  float *s_al = s_w + 32;
  float *s_dp = s_w + 64;

  auto load_s_elem = [&](int s, int h) -> float {
    if (s < n_blk) return bf16_to_f32_u16(blocks[s][size_t(b) * H + h]);
    if (has_eb && s == n_blk) return bf16_to_f32_u16(extra_bf16[size_t(b) * H + h]);
    return extra_f32[size_t(b) * H + h];
  };

  #pragma unroll 1
  for (int s = 0; s < S; ++s) {
    float sq = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < 9; ++k) {
      float v = load_s_elem(s, tid + k * 256);
      sq = fmaf(v, v, sq);
    }
    float tot_sq = cta_sum256(sq, s_w);
    if (tid == 0) s_ir[s] = rsqrtf(tot_sq / float(H) + eps);
    #pragma unroll 1
    for (int q = 0; q < Q_run; ++q) {
      const float *qp = queries + size_t(q) * H;
      float dp = 0.0f;
      #pragma unroll 1
      for (int k = 0; k < 9; ++k) {
        const int idx = tid + k * 256;
        dp = fmaf(qp[idx], load_s_elem(s, idx), dp);
      }
      float tot_dp = cta_sum256(dp, s_w);
      if (tid == 0) s_dp[q * 6 + s] = tot_dp;
    }
  }
  __syncthreads();
  if (tid == 0) {
    const float inv_sqrt_h = rsqrtf(float(H));
    for (int q = 0; q < Q_run; ++q) {
      float mx = -1e38f;
      for (int s = 0; s < S; ++s) {
        float scv = s_dp[q * 6 + s] * s_ir[s] * inv_sqrt_h;
        s_sc[s] = scv;
        if (scv > mx) mx = scv;
      }
      float lsum = 0.0f;
      for (int s = 0; s < S; ++s) { float e = expf(s_sc[s] - mx); s_sc[s] = e; lsum += e; }
      float inv_l = 1.0f / lsum;
      for (int s = 0; s < S; ++s) s_al[q * 6 + s] = (s_sc[s] * inv_l) * s_ir[s];
    }
  }
  __syncthreads();

  #pragma unroll 1
  for (int q = 0; q < Q_run; ++q) {
    float sqy = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < 9; ++k) {
      const int idx = tid + k * 256;
      float y = 0.0f;
      #pragma unroll 1
      for (int s = 0; s < S; ++s) y = fmaf(s_al[q * 6 + s], load_s_elem(s, idx), y);
      if (out_f32 != nullptr) out_f32[(size_t(q) * B + b) * H + idx] = y;
      sqy = fmaf(y, y, sqy);
    }
    if (nw0 != nullptr) {
      const float inv = rsqrtf(cta_sum256(sqy, s_w) / float(H) + eps);
      const uint16_t *nw = (q == 0) ? nw0 : ((q == 1 && nw1) ? nw1 : ((q == 2 && nw2) ? nw2 : nw0));
      uint16_t *ob = out_bf16 + (size_t(q) * B + b) * H;
      #pragma unroll 1
      for (int k = 0; k < 9; ++k) {
        const int idx = tid + k * 256;
        float y = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < S; ++s) y = fmaf(s_al[q * 6 + s], load_s_elem(s, idx), y);
        ob[idx] = f32_to_bf16_u16(y * inv * bf16_to_f32_u16(nw[idx]));
      }
    }
  }
}

// ---- Helper: 1-CTA/item mg_norm_cat (ZERO internal grid_sync!) ----
__device__ __forceinline__ void mega_mg_norm_cat_1cta(
    const Box12WorkspacePlan &w, bool mode_mlp, bool sl, uint16_t *mg3_cat,
    float *s_w, int B, float eps) {
  const int item = v_cta();
  const int mg_count = mode_mlp ? 1 : 3;
  if (item >= mg_count * B) return;
  const int tid = v_tid();
  const int ci = item / B;
  const int b = item - ci * B;
  const int stride = B * H;
  const float *xp = ((mode_mlp || sl) ? w.dm_f32 : (w.dm_f32 + ci * stride)) + size_t(b) * H;
  const float *mp = (w.msgs_f32 + (mode_mlp ? 3 : ci) * stride) + size_t(b) * H;
  uint16_t *cb = mg3_cat + size_t(item) * (2 * H);

  float sqx = 0.0f, sqm = 0.0f;
  #pragma unroll 1
  for (int k = 0; k < 9; ++k) {
    const int idx = tid + k * 256;
    float xv = xp[idx], mv = mp[idx];
    sqx = fmaf(xv, xv, sqx);
    sqm = fmaf(mv, mv, sqm);
  }
  const float ix = rsqrtf(cta_sum256(sqx, s_w) / float(H) + eps);
  const float im = rsqrtf(cta_sum256(sqm, s_w) / float(H) + eps);
  #pragma unroll 1
  for (int k = 0; k < 9; ++k) {
    const int idx = tid + k * 256;
    cb[idx]     = f32_to_bf16_u16(xp[idx] * ix);
    cb[H + idx] = f32_to_bf16_u16(mp[idx] * im);
  }
}

// ---- Phase Helper: MessageGate Steps 2..4 (mg_down -> mg_apply -> 1-CTA rmsnorm, 3 barriers!) ----
__device__ __forceinline__ void mega_message_gate_body(MegaSmem &sm, bool mode_mlp) {
  // Step 2: mg_down ([64, 4608] BF16 GEMV) — 1 CTA (256 threads) per (ci, b, r)
  {
    const int cta = v_cta();
    const int tid = v_tid();
    const int B = ld_s32(&sm.hdr.B);
    const int num_ctas = ld_s32(&sm.hdr.num_ctas);
    const int layer = ld_s32(&sm.hdr.cur_layer);
    const int mg_count = mode_mlp ? 1 : 3;
    const size_t mg3_cat_bytes = (size_t(3) * B * 2 * H * sizeof(uint16_t) + 255u) & ~size_t(255u);
    MegaPlanDev *plan = ld_plan(sm);
    const Box12LayerPlan &l = plan->m.layers[layer];
    uint8_t *raw = reinterpret_cast<uint8_t *>(plan->w.part_gu);
    const uint16_t *mg3_cat = reinterpret_cast<const uint16_t *>(raw);
    uint16_t *mg3_lr = reinterpret_cast<uint16_t *>(raw + mg3_cat_bytes);
    constexpr int K = 2 * H;
    constexpr int N_U4 = K >> 3;
    const int total_rows = mg_count * B * 64;
    for (int idx = cta; idx < total_rows; idx += num_ctas) {
      const int item = idx >> 6;
      const int r = idx & 63;
      const int ci = item / B;
      const uint4 *w4 = reinterpret_cast<const uint4 *>(l.controllers[mode_mlp ? 3 : ci][0] + size_t(r) * K);
      const uint4 *x4 = reinterpret_cast<const uint4 *>(mg3_cat + size_t(item) * K);
      float acc = 0.0f;
      for (int i = tid; i < N_U4; i += THREADS) {
        uint4 wv = w4[i], xv = x4[i];
        acc = fmaf(__uint_as_float(xv.x << 16),         __uint_as_float(wv.x << 16),         acc);
        acc = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(wv.x & 0xFFFF0000u), acc);
        acc = fmaf(__uint_as_float(xv.y << 16),         __uint_as_float(wv.y << 16),         acc);
        acc = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), __uint_as_float(wv.y & 0xFFFF0000u), acc);
        acc = fmaf(__uint_as_float(xv.z << 16),         __uint_as_float(wv.z << 16),         acc);
        acc = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), __uint_as_float(wv.z & 0xFFFF0000u), acc);
        acc = fmaf(__uint_as_float(xv.w << 16),         __uint_as_float(wv.w << 16),         acc);
        acc = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), __uint_as_float(wv.w & 0xFFFF0000u), acc);
      }
      float sum = cta_sum256(acc, sm.sc.vec.red);
      if (tid == 0) mg3_lr[idx] = f32_to_bf16_u16(sum);
    }
    grid_sync(sm);
  }

  // Step 3: mg_apply + partial sum-of-squares (72 row-groups x mg_count x B CTAs)
  {
    const int cta = v_cta();
    const int tid = v_tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int B = ld_s32(&sm.hdr.B);
    const int num_ctas = ld_s32(&sm.hdr.num_ctas);
    const int layer = ld_s32(&sm.hdr.cur_layer);
    const bool sl = (ld_s32(&sm.hdr.cur_sl) != 0);
    const int mg_count = mode_mlp ? 1 : 3;
    const int stride = B * H;
    const size_t mg3_cat_bytes = (size_t(3) * B * 2 * H * sizeof(uint16_t) + 255u) & ~size_t(255u);
    const size_t mg3_lr_bytes  = (size_t(3) * B * 64 * sizeof(uint16_t) + 255u) & ~size_t(255u);
    MegaPlanDev *plan = ld_plan(sm);
    const Box12LayerPlan &l = plan->m.layers[layer];
    const Box12WorkspacePlan &w = plan->w;
    uint8_t *raw = reinterpret_cast<uint8_t *>(w.part_gu);
    const uint16_t *mg3_lr = reinterpret_cast<const uint16_t *>(raw + mg3_cat_bytes);
    float *mg3_out = reinterpret_cast<float *>(raw + mg3_cat_bytes + mg3_lr_bytes);
    float *s_w = sm.sc.vec.red;
    const int total_rgs = mg_count * B * 72;
    for (int idx = cta; idx < total_rgs; idx += num_ctas) {
      const int item = idx / 72;
      const int rg = idx - item * 72;
      const int ci = item / B;
      const int b = item - ci * B;
      const uint16_t *lr_p = mg3_lr + size_t(item) * 64;
      if (tid < 64) s_w[tid] = bf16_to_f32_u16(lr_p[tid]);
      __syncthreads();
      float sq = 0.0f;
      if (tid < 128) {
        const int sub = tid & 3;
        const int row_local = tid >> 2;
        const int h = rg * 32 + row_local;
        const int k0 = sub * 16;
        const int c_slot = mode_mlp ? 3 : ci;
        const uint4 *fg4 = reinterpret_cast<const uint4 *>(l.controllers[c_slot][1] + size_t(h) * 64 + k0);
        const uint4 *gg4 = reinterpret_cast<const uint4 *>(l.controllers[c_slot][2] + size_t(h) * 64 + k0);
        float fd = 0.0f, gd = 0.0f;
        #pragma unroll
        for (int seg = 0; seg < 2; ++seg) {
          uint4 fv = fg4[seg], gv = gg4[seg];
          const float *lp = s_w + k0 + seg * 8;
          fd = fmaf(__uint_as_float(fv.x << 16),         lp[0], fd);
          fd = fmaf(__uint_as_float(fv.x & 0xFFFF0000u), lp[1], fd);
          fd = fmaf(__uint_as_float(fv.y << 16),         lp[2], fd);
          fd = fmaf(__uint_as_float(fv.y & 0xFFFF0000u), lp[3], fd);
          fd = fmaf(__uint_as_float(fv.z << 16),         lp[4], fd);
          fd = fmaf(__uint_as_float(fv.z & 0xFFFF0000u), lp[5], fd);
          fd = fmaf(__uint_as_float(fv.w << 16),         lp[6], fd);
          fd = fmaf(__uint_as_float(fv.w & 0xFFFF0000u), lp[7], fd);
          gd = fmaf(__uint_as_float(gv.x << 16),         lp[0], gd);
          gd = fmaf(__uint_as_float(gv.x & 0xFFFF0000u), lp[1], gd);
          gd = fmaf(__uint_as_float(gv.y << 16),         lp[2], gd);
          gd = fmaf(__uint_as_float(gv.y & 0xFFFF0000u), lp[3], gd);
          gd = fmaf(__uint_as_float(gv.z << 16),         lp[4], gd);
          gd = fmaf(__uint_as_float(gv.z & 0xFFFF0000u), lp[5], gd);
          gd = fmaf(__uint_as_float(gv.w << 16),         lp[6], gd);
          gd = fmaf(__uint_as_float(gv.w & 0xFFFF0000u), lp[7], gd);
        }
        fd += gpu_shfl_xor32(fd, 1); fd += gpu_shfl_xor32(fd, 2);
        gd += gpu_shfl_xor32(gd, 1); gd += gpu_shfl_xor32(gd, 2);
        if (sub == 0) {
          const size_t off = size_t(b) * H + h;
          const float *xp = (mode_mlp || sl) ? w.dm_f32 : (w.dm_f32 + ci * stride);
          const float *mp = w.msgs_f32 + c_slot * stride;
          const float v = (1.0f - tanhf(fd)) * xp[off] + tanhf(gd) * mp[off];
          mg3_out[size_t(item) * H + h] = v;
          sq = v * v;
        }
      }
      sq = warp_sum32(sq);
      if (lane == 0 && warp < 4) s_w[64 + warp] = sq;
      __syncthreads();
      if (tid == 0) plan->red[idx] = (s_w[64] + s_w[65]) + (s_w[66] + s_w[67]);
    }
    grid_sync(sm);
  }

  // Step 4: Final 1-CTA/item RMSNorm over mg3_out (ZERO internal grid_sync!)
  {
    const int cta = v_cta();
    const int tid = v_tid();
    const int B = ld_s32(&sm.hdr.B);
    const int layer = ld_s32(&sm.hdr.cur_layer);
    const bool sl = (ld_s32(&sm.hdr.cur_sl) != 0);
    const int mg_count = mode_mlp ? 1 : 3;
    const int total_items = mg_count * B;
    if (cta < total_items) {
      MegaPlanDev *plan = ld_plan(sm);
      const Box12LayerPlan &l = plan->m.layers[layer];
      const Box12WorkspacePlan &w = plan->w;
      const int stride = B * H;
      const size_t mg3_cat_bytes = (size_t(3) * B * 2 * H * sizeof(uint16_t) + 255u) & ~size_t(255u);
      const size_t mg3_lr_bytes  = (size_t(3) * B * 64 * sizeof(uint16_t) + 255u) & ~size_t(255u);
      uint8_t *raw = reinterpret_cast<uint8_t *>(w.part_gu);
      const float *mg3_out = reinterpret_cast<const float *>(raw + mg3_cat_bytes + mg3_lr_bytes);
      float *s_w = sm.sc.vec.red;
      if (tid < 72) s_w[tid] = plan->red[cta * 72 + tid];
      __syncthreads();
      if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 72; ++k) tot += s_w[k];
        s_w[0] = rsqrtf(tot / float(H) + plan->m.rms_norm_epsilon);
      }
      __syncthreads();
      const float inv = s_w[0];
      const int ci = cta / B;
      const int b = cta - ci * B;
      const uint16_t *nw = mode_mlp ? l.mlp_norm
          : (sl ? l.attn_norm : ((ci == 0) ? l.q_input_norm : (ci == 1 ? l.k_input_norm : l.v_input_norm)));
      uint16_t *dst = (mode_mlp ? w.normed_bf16 : (w.normed_bf16 + ci * stride)) + size_t(b) * H;
      const float *src = mg3_out + size_t(cta) * H;
      #pragma unroll 1
      for (int k = 0; k < 9; ++k) {
        const int h = tid + k * 256;
        dst[h] = f32_to_bf16_u16(src[h] * inv * (nw ? bf16_to_f32_u16(nw[h]) : 1.0f));
      }
    }
    grid_sync(sm);
  }
}

// ---- Phase Helper: In-CTA 8-Warp B5C Multi-5 (0 part_gu traffic, -48 barriers, BT=1 or BT=5!) ----
__device__ __forceinline__ void mega_b5c_multi5_incta(MegaSmem &sm) {
  MegaPlanDev *plan = ld_plan(sm);
  const int layer = ld_s32(&sm.hdr.cur_layer);
  const bool separate = (ld_s32(&sm.hdr.cur_messages) != 0) || (ld_s32(&sm.hdr.cur_sl) == 0 && layer != 0);
  const Box12LayerPlan &l = plan->m.layers[layer];
  const Box12WorkspacePlan &w = plan->w;
  const int B = ld_s32(&sm.hdr.B);
  const int num_ctas = ld_s32(&sm.hdr.num_ctas);
  const int cta = v_cta();
  const int tid = v_tid();
  const int warp = tid >> 5; // 0..7 (exact SK=8 warp split!)
  const int lane = tid & 31;
  const int stride = B * H;
  const uint16_t *norm = w.normed_bf16;
  const uint16_t *ki = separate ? (norm + stride) : norm;
  const uint16_t *vi = separate ? (norm + 2 * stride) : norm;

  const int r0 = (l.wq_du.rows + 31) >> 5;
  const int r1 = r0 + ((l.wk_dv.rows + 31) >> 5);
  const int r2 = r1 + ((l.wv_dv.rows + 31) >> 5);
  const int r3 = r2 + ((l.wr_du.rows + 31) >> 5);
  const int total_rgs = r3 + ((l.gate_attn.rows + 31) >> 5);
  constexpr int COL_CHUNKS = H / 32; // 72

  if (B == 1) {
    for (int g_rg = cta; g_rg < total_rgs; g_rg += num_ctas) {
      const Box12Projection *proj;
      const uint16_t *x_p;
      uint16_t *out_p;
      int rg;
      if (g_rg < r0)      { proj = &l.wq_du;     x_p = norm; out_p = w.q_buf;    rg = g_rg; }
      else if (g_rg < r1) { proj = &l.wk_dv;     x_p = ki;   out_p = w.k_buf;    rg = g_rg - r0; }
      else if (g_rg < r2) { proj = &l.wv_dv;     x_p = vi;   out_p = w.v_buf;    rg = g_rg - r1; }
      else if (g_rg < r3) { proj = &l.wr_du;     x_p = norm; out_p = w.rel_buf;  rg = g_rg - r2; }
      else                { proj = &l.gate_attn; x_p = norm; out_p = w.gate_buf; rg = g_rg - r3; }

      const int row = rg * 32 + lane;
      float acc[1] = {0.0f};
      if (row < proj->rows) {
        const uint32_t *wbase = proj->words + size_t(rg) * COL_CHUNKS * 5 * 32 + lane;
        const __half *sbase = proj->scales + size_t(rg) * COL_CHUNKS * 32 + lane;
        const uint32_t *wp0 = wbase + size_t(warp) * 160;
        uint32_t w0 = __ldg(&wp0[0]), w1 = __ldg(&wp0[32]), w2 = __ldg(&wp0[64]),
                 w3 = __ldg(&wp0[96]), w4 = __ldg(&wp0[128]);
        float sc = __half2float(__ldg(&sbase[size_t(warp) * 32]));
        for (int cc = warp; cc < COL_CHUNKS; cc += 8) {
          uint32_t nw0 = 0, nw1 = 0, nw2 = 0, nw3 = 0, nw4 = 0;
          float nsc = 0.0f;
          if (cc + 8 < COL_CHUNKS) {
            const uint32_t *nwp = wbase + size_t(cc + 8) * 160;
            nw0 = __ldg(&nwp[0]); nw1 = __ldg(&nwp[32]); nw2 = __ldg(&nwp[64]);
            nw3 = __ldg(&nwp[96]); nw4 = __ldg(&nwp[128]);
            nsc = __half2float(__ldg(&sbase[size_t(cc + 8) * 32]));
          }
          dot32_b5_unpack_once<1>(w0, w1, w2, w3, w4, sc, x_p, 0, 1, H, cc, acc);
          w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
        }
      }
      sm.sc.m5.s_acc[warp][0][lane] = acc[0];
      __syncthreads();
      if (warp == 0 && row < proj->rows) {
        float v0 = (sm.sc.m5.s_acc[0][0][lane] + sm.sc.m5.s_acc[1][0][lane])
                 + (sm.sc.m5.s_acc[2][0][lane] + sm.sc.m5.s_acc[3][0][lane]);
        float v1 = (sm.sc.m5.s_acc[4][0][lane] + sm.sc.m5.s_acc[5][0][lane])
                 + (sm.sc.m5.s_acc[6][0][lane] + sm.sc.m5.s_acc[7][0][lane]);
        out_p[row] = f32_to_bf16_u16(v0 + v1);
      }
      __syncthreads();
    }
  } else {
    // B = 2..8: BT=5 reads 100% of dense weights ONCE on DSpark K=4 verify (B=5)!
    const int n_bt = (B + 4) / 5;
    const int total_tasks = n_bt * total_rgs;
    for (int tk = cta; tk < total_tasks; tk += num_ctas) {
      const int bt = tk / total_rgs;
      const int g_rg = tk - bt * total_rgs;
      const int b_base = bt * 5;
      const Box12Projection *proj;
      const uint16_t *x_p;
      uint16_t *out_p;
      int rg;
      if (g_rg < r0)      { proj = &l.wq_du;     x_p = norm; out_p = w.q_buf;    rg = g_rg; }
      else if (g_rg < r1) { proj = &l.wk_dv;     x_p = ki;   out_p = w.k_buf;    rg = g_rg - r0; }
      else if (g_rg < r2) { proj = &l.wv_dv;     x_p = vi;   out_p = w.v_buf;    rg = g_rg - r1; }
      else if (g_rg < r3) { proj = &l.wr_du;     x_p = norm; out_p = w.rel_buf;  rg = g_rg - r2; }
      else                { proj = &l.gate_attn; x_p = norm; out_p = w.gate_buf; rg = g_rg - r3; }

      const int row = rg * 32 + lane;
      float acc[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
      if (row < proj->rows) {
        const uint32_t *wbase = proj->words + size_t(rg) * COL_CHUNKS * 5 * 32 + lane;
        const __half *sbase = proj->scales + size_t(rg) * COL_CHUNKS * 32 + lane;
        const uint32_t *wp0 = wbase + size_t(warp) * 160;
        uint32_t w0 = __ldg(&wp0[0]), w1 = __ldg(&wp0[32]), w2 = __ldg(&wp0[64]),
                 w3 = __ldg(&wp0[96]), w4 = __ldg(&wp0[128]);
        float sc = __half2float(__ldg(&sbase[size_t(warp) * 32]));
        for (int cc = warp; cc < COL_CHUNKS; cc += 8) {
          uint32_t nw0 = 0, nw1 = 0, nw2 = 0, nw3 = 0, nw4 = 0;
          float nsc = 0.0f;
          if (cc + 8 < COL_CHUNKS) {
            const uint32_t *nwp = wbase + size_t(cc + 8) * 160;
            nw0 = __ldg(&nwp[0]); nw1 = __ldg(&nwp[32]); nw2 = __ldg(&nwp[64]);
            nw3 = __ldg(&nwp[96]); nw4 = __ldg(&nwp[128]);
            nsc = __half2float(__ldg(&sbase[size_t(cc + 8) * 32]));
          }
          dot32_b5_unpack_once<5>(w0, w1, w2, w3, w4, sc, x_p, b_base, B, H, cc, acc);
          w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
        }
      }
      #pragma unroll
      for (int bi = 0; bi < 5; ++bi) sm.sc.m5.s_acc[warp][bi][lane] = acc[bi];
      __syncthreads();
      if (warp < 5 && row < proj->rows) {
        const int bg = b_base + warp;
        if (bg < B) {
          float v0 = (sm.sc.m5.s_acc[0][warp][lane] + sm.sc.m5.s_acc[1][warp][lane])
                   + (sm.sc.m5.s_acc[2][warp][lane] + sm.sc.m5.s_acc[3][warp][lane]);
          float v1 = (sm.sc.m5.s_acc[4][warp][lane] + sm.sc.m5.s_acc[5][warp][lane])
                   + (sm.sc.m5.s_acc[6][warp][lane] + sm.sc.m5.s_acc[7][warp][lane]);
          out_p[size_t(bg) * proj->rows + row] = f32_to_bf16_u16(v0 + v1);
        }
      }
      __syncthreads();
    }
  }
}

// ---- Phase Helper: Fused Q/Rel L2Clip+Scale + RelBias Proj [16, 1024] (0 rel_buf round-trip!) ----
__device__ __forceinline__ void mega_q_rel_bias_one_row(
    const Box12ModelPlan &m, const Box12LayerPlan &l, const Box12WorkspacePlan &w,
    int row_idx, bool is_global, MegaSmem &sm, int half, int ltid, int wave, int lane) {
  const int b = row_idx / 24;
  const int head = row_idx - b * 24;
  float tau = 1.0f;
  if (is_global) {
    const float ratio = float(w.pos_i32[b] + 1) / m.log_scaling_floor;
    if (ratio > 1.0f) tau = 1.0f + m.log_scaling_alpha * logf(ratio);
  }
  const size_t qoff = size_t(row_idx) * 128 + ltid;
  const float qv = bf16_to_f32_u16(w.q_buf[qoff]) * bf16_to_f32_u16(l.q_l2_clip_scale[head * 128 + ltid]);
  float qm = m.query_key_clip / (sqrtf(half_sum128(qv * qv, sm, half, wave, lane)) + 1e-6f);
  if (qm > 1.0f) qm = 1.0f;
  float qout = qv * qm;
  if (is_global) qout = bf16_to_f32_u16(f32_to_bf16_u16(qout)) * tau;
  w.q_buf[qoff] = f32_to_bf16_u16(qout);

  if (wave == 0) {
    const size_t roff = size_t(row_idx) * 16 + lane;
    const float rv = (lane < 16)
        ? (bf16_to_f32_u16(w.rel_buf[roff]) * bf16_to_f32_u16(l.rel_l2_clip_scale[head * 16 + lane]))
        : 0.0f;
    const float rtot = warp_sum32(rv * rv);
    if (lane < 16) {
      float rm = m.relative_clip / (sqrtf(rtot) + 1e-6f);
      if (rm > 1.0f) rm = 1.0f;
      float rout = rv * rm;
      if (is_global) rout = bf16_to_f32_u16(f32_to_bf16_u16(rout)) * tau;
      sm.sc.half.s_acc[half][1][lane] = bf16_to_f32_u16(f32_to_bf16_u16(rout));
    }
  }
  asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");

  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
  const uint16_t *rproj = l.rel_logits_proj;
  #pragma unroll 1
  for (int k = 0; k < 16; ++k) {
    const float rv = sm.sc.half.s_acc[half][1][k];
    const uint4 pv = reinterpret_cast<const uint4 *>(rproj + size_t(k) * 1024)[ltid];
    a0 = fmaf(rv, __uint_as_float(pv.x << 16),         a0);
    a1 = fmaf(rv, __uint_as_float(pv.x & 0xFFFF0000u), a1);
    a2 = fmaf(rv, __uint_as_float(pv.y << 16),         a2);
    a3 = fmaf(rv, __uint_as_float(pv.y & 0xFFFF0000u), a3);
    a4 = fmaf(rv, __uint_as_float(pv.z << 16),         a4);
    a5 = fmaf(rv, __uint_as_float(pv.z & 0xFFFF0000u), a5);
    a6 = fmaf(rv, __uint_as_float(pv.w << 16),         a6);
    a7 = fmaf(rv, __uint_as_float(pv.w & 0xFFFF0000u), a7);
  }
  uint4 ov;
  ov.x = uint32_t(f32_to_bf16_u16(a0)) | (uint32_t(f32_to_bf16_u16(a1)) << 16);
  ov.y = uint32_t(f32_to_bf16_u16(a2)) | (uint32_t(f32_to_bf16_u16(a3)) << 16);
  ov.z = uint32_t(f32_to_bf16_u16(a4)) | (uint32_t(f32_to_bf16_u16(a5)) << 16);
  ov.w = uint32_t(f32_to_bf16_u16(a6)) | (uint32_t(f32_to_bf16_u16(a7)) << 16);
  reinterpret_cast<uint4 *>(w.bias_tbl + size_t(row_idx) * 1024)[ltid] = ov;
  asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
}

// ---- Phase Helper: 1-Channel-Per-Thread Sliding KV Conv4 + Ring Write ----
__device__ __forceinline__ void mega_sliding_kv_conv_write(
    const Box12ModelPlan &m, const Box12LayerPlan &l, const Box12VisitCachePlan &v,
    const Box12WorkspacePlan &w, int ring_cap, int B, MegaSmem &sm) {
  const int tid = v_tid();
  const int half = tid >> 7;
  const int ltid = tid & 127;
  const int wave = ltid >> 5;
  const int lane = ltid & 31;
  const int h = v_cta() * 2 + half;
  if (h >= 8) return;

  const int ch = h * 128 + ltid;
  const float k_clip = m.query_key_clip;
  const float eps = m.rms_norm_epsilon;
  constexpr float kInvSqrt5 = 0.4472135954999579f;

  float kh0 = v.conv_keys[0 * 1024 + ch], kh1 = v.conv_keys[1 * 1024 + ch], kh2 = v.conv_keys[2 * 1024 + ch];
  float vh0 = v.conv_values[0 * 1024 + ch], vh1 = v.conv_values[1 * 1024 + ch], vh2 = v.conv_values[2 * 1024 + ch];
  if (v.cap_keys != nullptr) {
    v.cap_keys[0 * 1024 + ch] = kh0; v.cap_keys[1 * 1024 + ch] = kh1; v.cap_keys[2 * 1024 + ch] = kh2;
  }
  if (v.cap_values != nullptr) {
    v.cap_values[0 * 1024 + ch] = vh0; v.cap_values[1 * 1024 + ch] = vh1; v.cap_values[2 * 1024 + ch] = vh2;
  }
  const float4 kw = reinterpret_cast<const float4 *>(l.k_sconv_weight + size_t(ch) * 4)[0];
  const float4 vw = reinterpret_cast<const float4 *>(l.v_sconv_weight + size_t(ch) * 4)[0];

  for (int b = 0; b < B; ++b) {
    const float kx = bf16_to_f32_u16(w.k_buf[size_t(b) * 1024 + ch]);
    const float vx = bf16_to_f32_u16(w.v_buf[size_t(b) * 1024 + ch]);
    if (v.cap_keys != nullptr)   v.cap_keys[size_t(3 + b) * 1024 + ch]   = kx;
    if (v.cap_values != nullptr) v.cap_values[size_t(3 + b) * 1024 + ch] = vx;
    const float ky = fmaf(kh0, kw.x, fmaf(kh1, kw.y, fmaf(kh2, kw.z, kx * kw.w)));
    const float vy = fmaf(vh0, vw.x, fmaf(vh1, vw.y, fmaf(vh2, vw.z, vx * vw.w)));
    kh0 = kh1; kh1 = kh2; kh2 = kx;
    vh0 = vh1; vh1 = vh2; vh2 = vx;
    const float kc = bf16_to_f32_u16(f32_to_bf16_u16((ky + kx) * kInvSqrt5));
    const float vc = bf16_to_f32_u16(f32_to_bf16_u16((vy + vx) * kInvSqrt5));
    float kf = k_clip / (sqrtf(half_sum128(kc * kc, sm, half, wave, lane)) + 1e-6f);
    if (kf > 1.0f) kf = 1.0f;
    const float vinv = rsqrtf(half_sum128(vc * vc, sm, half, wave, lane) * (1.0f / 128.0f) + eps);
    const int slot = w.pos_i32[b] % ring_cap;
    const size_t dst = (size_t(slot) * 8 + h) * 128 + ltid;
    if (v.is_int8_sliding) {
      const float kv_f = kc * kf;
      const float vv_f = vc * vinv;
      const float km = half_max128(fabsf(kv_f), sm, half, wave, lane);
      const float vm = half_max128(fabsf(vv_f), sm, half, wave, lane);
      const __half ks_h = __float2half(km * (1.0f / 127.0f));
      const __half vs_h = __float2half(vm * (1.0f / 127.0f));
      const float k_sc = __half2float(ks_h), v_sc = __half2float(vs_h);
      const float k_inv = (k_sc > 0.f) ? (1.0f / k_sc) : 0.f;
      const float v_inv = (v_sc > 0.f) ? (1.0f / v_sc) : 0.f;
      if (ltid == 0) {
        v.kv_scales[size_t(slot) * 8 + h] =
            uint32_t(__half_as_ushort(ks_h)) | (uint32_t(__half_as_ushort(vs_h)) << 16);
      }
      v.k_i8[dst] = static_cast<int8_t>(int(rintf(fmaxf(-127.0f, fminf(127.0f, kv_f * k_inv)))));
      v.v_i8[dst] = static_cast<int8_t>(int(rintf(fmaxf(-127.0f, fminf(127.0f, vv_f * v_inv)))));
    } else {
      v.k_bf16[dst] = f32_to_bf16_u16(kc * kf);
      v.v_bf16[dst] = f32_to_bf16_u16(vc * vinv);
    }
  }
  v.conv_keys[0 * 1024 + ch]   = kh0; v.conv_keys[1 * 1024 + ch]   = kh1; v.conv_keys[2 * 1024 + ch]   = kh2;
  v.conv_values[0 * 1024 + ch] = vh0; v.conv_values[1 * 1024 + ch] = vh1; v.conv_values[2 * 1024 + ch] = vh2;
}

// ---- Phase Helper: 1-Channel-Per-Thread Global TQ DynamicConv4 + FWHT Quantize & Store ----
__device__ __forceinline__ void mega_global_tq_kv_conv_store(
    const Box12ModelPlan &m, const Box12LayerPlan &l, const Box12VisitCachePlan &v,
    const Box12CachePlan &c, const Box12WorkspacePlan &w, int B, MegaSmem &sm) {
  const int tid = v_tid();
  const int half = tid >> 7;
  const int ltid = tid & 127;
  const int wave = ltid >> 5;
  const int lane = ltid & 31;
  const int h = v_cta() * 2 + half;
  if (h >= 8) return;

  const int ch = h * 128 + ltid;
  const float k_clip = m.query_key_clip;
  const float eps = m.rms_norm_epsilon;
  constexpr float kInvSqrt9 = 0.3333333333333333f;

  float kh0 = v.conv_keys[0 * 1024 + ch], kh1 = v.conv_keys[1 * 1024 + ch], kh2 = v.conv_keys[2 * 1024 + ch];
  float vh0 = v.conv_values[0 * 1024 + ch], vh1 = v.conv_values[1 * 1024 + ch], vh2 = v.conv_values[2 * 1024 + ch];
  if (v.cap_keys != nullptr) {
    v.cap_keys[0 * 1024 + ch] = kh0; v.cap_keys[1 * 1024 + ch] = kh1; v.cap_keys[2 * 1024 + ch] = kh2;
  }
  if (v.cap_values != nullptr) {
    v.cap_values[0 * 1024 + ch] = vh0; v.cap_values[1 * 1024 + ch] = vh1; v.cap_values[2 * 1024 + ch] = vh2;
  }
  const float ks0 = bf16_to_f32_u16(l.k_sconv_static_w[0 * 1024 + ch]);
  const float ks1 = bf16_to_f32_u16(l.k_sconv_static_w[1 * 1024 + ch]);
  const float ks2 = bf16_to_f32_u16(l.k_sconv_static_w[2 * 1024 + ch]);
  const float ks3 = bf16_to_f32_u16(l.k_sconv_static_w[3 * 1024 + ch]);
  const float vs0 = bf16_to_f32_u16(l.v_sconv_static_w[0 * 1024 + ch]);
  const float vs1 = bf16_to_f32_u16(l.v_sconv_static_w[1 * 1024 + ch]);
  const float vs2 = bf16_to_f32_u16(l.v_sconv_static_w[2 * 1024 + ch]);
  const float vs3 = bf16_to_f32_u16(l.v_sconv_static_w[3 * 1024 + ch]);

  for (int b = 0; b < B; ++b) {
    const float kx = bf16_to_f32_u16(w.k_buf[size_t(b) * 1024 + ch]);
    const float vx = bf16_to_f32_u16(w.v_buf[size_t(b) * 1024 + ch]);
    if (v.cap_keys != nullptr)   v.cap_keys[size_t(3 + b) * 1024 + ch]   = kx;
    if (v.cap_values != nullptr) v.cap_values[size_t(3 + b) * 1024 + ch] = vx;
    const float kw0 = ks0 + bf16_to_f32_u16(w.k_dyn[b * 32 + h * 4 + 0]);
    const float kw1 = ks1 + bf16_to_f32_u16(w.k_dyn[b * 32 + h * 4 + 1]);
    const float kw2 = ks2 + bf16_to_f32_u16(w.k_dyn[b * 32 + h * 4 + 2]);
    const float kw3 = ks3 + bf16_to_f32_u16(w.k_dyn[b * 32 + h * 4 + 3]);
    const float vw0 = vs0 + bf16_to_f32_u16(w.v_dyn[b * 32 + h * 4 + 0]);
    const float vw1 = vs1 + bf16_to_f32_u16(w.v_dyn[b * 32 + h * 4 + 1]);
    const float vw2 = vs2 + bf16_to_f32_u16(w.v_dyn[b * 32 + h * 4 + 2]);
    const float vw3 = vs3 + bf16_to_f32_u16(w.v_dyn[b * 32 + h * 4 + 3]);
    const float ky = fmaf(kx, kw0, fmaf(kh2, kw1, fmaf(kh1, kw2, kh0 * kw3)));
    const float vy = fmaf(vx, vw0, fmaf(vh2, vw1, fmaf(vh1, vw2, vh0 * vw3)));
    kh0 = kh1; kh1 = kh2; kh2 = kx;
    vh0 = vh1; vh1 = vh2; vh2 = vx;
    const float kc = bf16_to_f32_u16(f32_to_bf16_u16((ky + kx) * kInvSqrt9));
    const float vc = bf16_to_f32_u16(f32_to_bf16_u16((vy + vx) * kInvSqrt9));
    float kf = k_clip / (sqrtf(half_sum128(kc * kc, sm, half, wave, lane)) + 1e-6f);
    if (kf > 1.0f) kf = 1.0f;
    const float vinv = rsqrtf(half_sum128(vc * vc, sm, half, wave, lane) * (1.0f / 128.0f) + eps);
    sm.sc.half.o[half][0][ltid] = bf16_to_f32_u16(f32_to_bf16_u16(kc * kf));
    sm.sc.half.o[half][1][ltid] = bf16_to_f32_u16(f32_to_bf16_u16(vc * vinv));
    asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");

    if (wave == 0) {
      const float s0 = l.tq_signs[lane + 0],  s1 = l.tq_signs[lane + 32];
      const float s2 = l.tq_signs[lane + 64], s3 = l.tq_signs[lane + 96];
      const int pos = w.pos_i32[b];
      const int pid = c.page_table[pos / c.page_size];
      const int poff = pos % c.page_size;
      uint32_t codes = 0u, scales = 0u;
      #pragma unroll
      for (int kv = 0; kv < 2; ++kv) {
        const float *src_v = sm.sc.half.o[half][kv];
        float x0 = src_v[lane + 0], x1 = src_v[lane + 32], x2 = src_v[lane + 64], x3 = src_v[lane + 96];
        float sq = warp_sum32(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3))));
        __half rms_h = __float2half(sqrtf(sq * (1.0f / 128.0f)));
        float rms = __half2float(rms_h);
        float inv_rms = (rms > 0.0f) ? (1.0f / rms) : 0.0f;
        scales |= uint32_t(__half_as_ushort(rms_h)) << (16 * kv);
        x0 *= s0; x1 *= s1; x2 *= s2; x3 *= s3;
        fwht128_warp(x0, x1, x2, x3, lane);
        uint16_t *pk = kv ? v.pk_v_rot : v.pk_k_rot;
        if (pos < 8 && pk != nullptr) {
          size_t pko = (size_t(pos) * 8 + h) * 128 + lane;
          pk[pko + 0]  = f32_to_bf16_u16(x0); pk[pko + 32] = f32_to_bf16_u16(x1);
          pk[pko + 64] = f32_to_bf16_u16(x2); pk[pko + 96] = f32_to_bf16_u16(x3);
        }
        uint32_t c0 = kv ? quantize_lloyd_max_dev<3>(x0 * inv_rms) : quantize_lloyd_max_dev<4>(x0 * inv_rms);
        uint32_t c1 = kv ? quantize_lloyd_max_dev<3>(x1 * inv_rms) : quantize_lloyd_max_dev<4>(x1 * inv_rms);
        uint32_t c2 = kv ? quantize_lloyd_max_dev<3>(x2 * inv_rms) : quantize_lloyd_max_dev<4>(x2 * inv_rms);
        uint32_t c3 = kv ? quantize_lloyd_max_dev<3>(x3 * inv_rms) : quantize_lloyd_max_dev<4>(x3 * inv_rms);
        codes |= (c0 << (4 * kv)) | (c1 << (8 + 4 * kv)) | (c2 << (16 + 4 * kv)) | (c3 << (24 + 4 * kv));
      }
      uint32_t word = 0u;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t pair = gpu_shfl_idx32_u32(codes, (lane & 7) * 4 + i) >> (8 * (lane >> 3));
        word |= ((pair & 15u) << (4 * i)) | (((pair >> 4) & 7u) << (16 + 3 * i));
      }
      const size_t token = (size_t(pid) * 8 + h) * c.page_size + poff;
      v.k_pages[token * 32 + lane] = word;
      if (lane == 0) v.v_pages[token] = scales;
    }
    asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
  }
  v.conv_keys[0 * 1024 + ch]   = kh0; v.conv_keys[1 * 1024 + ch]   = kh1; v.conv_keys[2 * 1024 + ch]   = kh2;
  v.conv_values[0 * 1024 + ch] = vh0; v.conv_values[1 * 1024 + ch] = vh1; v.conv_values[2 * 1024 + ch] = vh2;
}

// ---- Phase Helper: Sliding Attention (INT8 DP4A or BF16), 0 spills! ----
__device__ __forceinline__ void mega_sliding_attn(MegaSmem &sm) {
  MegaPlanDev *plan = ld_plan(sm);
  const int index = ld_s32(&sm.hdr.cur_index);
  const Box12VisitCachePlan &v = plan->c.visits[index];
  const Box12WorkspacePlan &w = plan->w;
  const int B = ld_s32(&sm.hdr.B);
  const int num_ctas = ld_s32(&sm.hdr.num_ctas);
  const int ring_cap = plan->c.ring_cap;
  const int window_size = plan->m.sliding_window;
  const int tid = v_tid();
  const int half = tid >> 7;
  const int ltid = tid & 127;
  const int warp = ltid >> 5;
  const int lane = ltid & 31;
  const int worker = v_cta() * 2 + half;
  const int num_workers = num_ctas * 2;
  const int total_work = B * 8 * SLIDING_SPLITS;

  constexpr float kSmScale     = 0.08838834764831845f;
  constexpr float kLog2e       = 1.4426950408889634f;
  constexpr float kLn2         = 0.6931471805599453f;
  constexpr float kSmScaleLog2 = kSmScale * kLog2e;
  const int ring_step = (ring_cap >= 4) ? 4 : (4 % ring_cap);
  const bool always_in_rb = (window_size <= 1024);

  if (v.is_int8_sliding) {
    for (int wk = worker; wk < total_work; wk += num_workers) {
      const int bh = wk / SLIDING_SPLITS;
      const int sp = wk - bh * SLIDING_SPLITS;
      const int b = bh >> 3;
      const int hkv = bh & 7;
      const int qp = w.pos_i32[b];
      const int start_t = (qp + 1 > window_size) ? (qp + 1 - window_size) : 0;
      const int len = qp + 1 - start_t;
      const int per_sp = (len + SLIDING_SPLITS - 1) / SLIDING_SPLITS;
      const int t0 = start_t + sp * per_sp;
      const int t1 = (t0 + per_sp < qp + 1) ? (t0 + per_sp) : (qp + 1);
      if (t0 >= t1) {
        if (ltid < 3) {
          size_t idx = (size_t(b) * 24 + hkv * 3 + ltid) * SLIDING_SPLITS + sp;
          w.part_m[idx] = -INFINITY;
          w.part_l[idx] = 0.0f;
        }
        continue;
      }

      uint32_t qi8[3];
      float qsc[3];
      #pragma unroll
      for (int g = 0; g < 3; ++g) {
        const uint2 q2 = reinterpret_cast<const uint2 *>(w.q_buf + (size_t(b) * 24 + hkv * 3 + g) * 128)[lane];
        const float q0 = bf16_to_f32_u16(uint16_t(q2.x));
        const float q1 = bf16_to_f32_u16(uint16_t(q2.x >> 16));
        const float q2f = bf16_to_f32_u16(uint16_t(q2.y));
        const float q3 = bf16_to_f32_u16(uint16_t(q2.y >> 16));
        float qm = fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2f), fabsf(q3)));
        qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 4));
        qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 2));
        qm = fmaxf(qm, __shfl_xor_sync(0xFFFFFFFFu, qm, 1));
        const float q_raw_sc = (qm > 1e-6f) ? (qm * (1.0f / 127.0f)) : (1e-6f / 127.0f);
        const float inv_q = 1.0f / q_raw_sc;
        qsc[g] = q_raw_sc * kSmScaleLog2;
        const int8_t b0 = static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(q0 * inv_q))));
        const int8_t b1 = static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(q1 * inv_q))));
        const int8_t b2 = static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(q2f * inv_q))));
        const int8_t b3 = static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(q3 * inv_q))));
        qi8[g] = uint32_t(static_cast<uint8_t>(b0))
               | (uint32_t(static_cast<uint8_t>(b1)) << 8)
               | (uint32_t(static_cast<uint8_t>(b2)) << 16)
               | (uint32_t(static_cast<uint8_t>(b3)) << 24);
      }
      const uint16_t *rb_base = w.bias_tbl + (size_t(b) * 24 + hkv * 3) * 1024;
      float m[3] = {-1e38f, -1e38f, -1e38f};
      float l[3] = {0.f, 0.f, 0.f};
      float acc[3][4] = {};

      int slot = (t0 + warp < t1) ? ((t0 + warp) % ring_cap) : 0;
      for (int t = t0 + warp; t < t1; t += 4) {
        const size_t kv_off = (size_t(slot) * 8 + hkv) * 128;
        const int32_t kp = *reinterpret_cast<const int32_t *>(v.k_i8 + kv_off + lane * 4);
        const uint32_t vp = *reinterpret_cast<const uint32_t *>(v.v_i8 + kv_off + lane * 4);
        const uint32_t sc_p = v.kv_scales[size_t(slot) * 8 + hkv];
        const float ks = __half2float(__ushort_as_half(uint16_t(sc_p)));
        const float vs = __half2float(__ushort_as_half(uint16_t(sc_p >> 16)));
        const int dist = qp - t;
        const bool in_rb = always_in_rb || unsigned(dist) < 1024u;
        const uint32_t ux = vp ^ 0x80808080u;
        const float v0 = __uint_as_float(__byte_perm(ux, 0x4B400000u, 0x7650u)) - 12583040.0f;
        const float v1 = __uint_as_float(__byte_perm(ux, 0x4B400000u, 0x7651u)) - 12583040.0f;
        const float v2 = __uint_as_float(__byte_perm(ux, 0x4B400000u, 0x7652u)) - 12583040.0f;
        const float v3 = __uint_as_float(__byte_perm(ux, 0x4B400000u, 0x7653u)) - 12583040.0f;
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
          int32_t id = __dp4a(static_cast<int>(qi8[g]), kp, 0);
          id += __shfl_xor_sync(0xFFFFFFFFu, id, 4);
          id += __shfl_xor_sync(0xFFFFFFFFu, id, 2);
          id += __shfl_xor_sync(0xFFFFFFFFu, id, 1);
          float blk = float(id) * qsc[g];
          blk += __shfl_xor_sync(0xFFFFFFFFu, blk, 16);
          blk += __shfl_xor_sync(0xFFFFFFFFu, blk, 8);
          float rbv = in_rb ? (bf16_to_f32_u16(rb_base[size_t(g) * 1024 + dist]) * kLog2e) : 0.f;
          float s = fmaf(blk, ks, rbv);
          float mn = (s > m[g]) ? s : m[g];
          float alpha = fast_exp2f(m[g] - mn);
          float p = fast_exp2f(s - mn);
          float pv = p * vs;
          l[g] = fmaf(l[g], alpha, p);
          acc[g][0] = fmaf(acc[g][0], alpha, pv * v0);
          acc[g][1] = fmaf(acc[g][1], alpha, pv * v1);
          acc[g][2] = fmaf(acc[g][2], alpha, pv * v2);
          acc[g][3] = fmaf(acc[g][3], alpha, pv * v3);
          m[g] = mn;
        }
        slot += ring_step;
        if (slot >= ring_cap) slot -= ring_cap;
      }

      #pragma unroll
      for (int g = 0; g < 3; ++g) {
        if (lane == 0) {
          sm.sc.half.m[half][g][warp] = (l[g] > 0.f) ? (m[g] * kLn2) : -1e38f;
          sm.sc.half.l[half][g][warp] = l[g];
        }
        reinterpret_cast<float4 *>(sm.sc.half.o[half][warp])[lane] =
            make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
        float gm = -1e38f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi)
          if (sm.sc.half.l[half][g][wi] > 0.f && sm.sc.half.m[half][g][wi] > gm) gm = sm.sc.half.m[half][g][wi];
        float lt = 0.f, ov = 0.f;
        if (gm > -1e30f) {
          #pragma unroll
          for (int wi = 0; wi < 4; ++wi) {
            if (sm.sc.half.l[half][g][wi] > 0.f) {
              float sc = expf(sm.sc.half.m[half][g][wi] - gm);
              lt += sm.sc.half.l[half][g][wi] * sc;
              ov = fmaf(sm.sc.half.o[half][wi][ltid], sc, ov);
            }
          }
        }
        const size_t idx = (size_t(b) * 24 + hkv * 3 + g) * SLIDING_SPLITS + sp;
        if (ltid == 0) {
          w.part_m[idx] = gm;
          w.part_l[idx] = lt;
        }
        w.part_o[idx * 128 + ltid] = ov;
        asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
      }
    }
  } else {
    for (int wk = worker; wk < total_work; wk += num_workers) {
      const int bh = wk / SLIDING_SPLITS;
      const int sp = wk - bh * SLIDING_SPLITS;
      const int b = bh >> 3;
      const int hkv = bh & 7;
      const int qp = w.pos_i32[b];
      const int start_t = (qp + 1 > window_size) ? (qp + 1 - window_size) : 0;
      const int len = qp + 1 - start_t;
      const int per_sp = (len + SLIDING_SPLITS - 1) / SLIDING_SPLITS;
      const int t0 = start_t + sp * per_sp;
      const int t1 = (t0 + per_sp < qp + 1) ? (t0 + per_sp) : (qp + 1);
      if (t0 >= t1) {
        if (ltid < 3) {
          size_t idx = (size_t(b) * 24 + hkv * 3 + ltid) * SLIDING_SPLITS + sp;
          w.part_m[idx] = -INFINITY;
          w.part_l[idx] = 0.0f;
        }
        continue;
      }

      float qv[3][4];
      #pragma unroll
      for (int g = 0; g < 3; ++g) {
        const uint2 q2 = reinterpret_cast<const uint2 *>(w.q_buf + (size_t(b) * 24 + hkv * 3 + g) * 128)[lane];
        qv[g][0] = bf16_to_f32_u16(uint16_t(q2.x))       * kSmScale;
        qv[g][1] = bf16_to_f32_u16(uint16_t(q2.x >> 16)) * kSmScale;
        qv[g][2] = bf16_to_f32_u16(uint16_t(q2.y))       * kSmScale;
        qv[g][3] = bf16_to_f32_u16(uint16_t(q2.y >> 16)) * kSmScale;
      }
      const uint16_t *rb_base = w.bias_tbl + (size_t(b) * 24 + hkv * 3) * 1024;
      float m[3] = {-1e38f, -1e38f, -1e38f};
      float l[3] = {0.f, 0.f, 0.f};
      float acc[3][4] = {};

      int slot = (t0 + warp < t1) ? ((t0 + warp) % ring_cap) : 0;
      for (int t = t0 + warp; t < t1; t += 4) {
        const size_t kv_off = (size_t(slot) * 8 + hkv) * 128;
        const uint2 k2 = reinterpret_cast<const uint2 *>(v.k_bf16 + kv_off)[lane];
        const uint2 v2 = reinterpret_cast<const uint2 *>(v.v_bf16 + kv_off)[lane];
        const float k0 = bf16_to_f32_u16(uint16_t(k2.x)),  k1 = bf16_to_f32_u16(uint16_t(k2.x >> 16));
        const float k2f = bf16_to_f32_u16(uint16_t(k2.y)), k3 = bf16_to_f32_u16(uint16_t(k2.y >> 16));
        const float v0 = bf16_to_f32_u16(uint16_t(v2.x)),  v1 = bf16_to_f32_u16(uint16_t(v2.x >> 16));
        const float v2f = bf16_to_f32_u16(uint16_t(v2.y)), v3 = bf16_to_f32_u16(uint16_t(v2.y >> 16));
        const int dist = qp - t;
        const bool in_rb = always_in_rb || unsigned(dist) < 1024u;
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
          float dot = fmaf(qv[g][0], k0, fmaf(qv[g][1], k1, fmaf(qv[g][2], k2f, qv[g][3] * k3)));
          float rbv = in_rb ? bf16_to_f32_u16(rb_base[size_t(g) * 1024 + dist]) : 0.f;
          float s = warp_sum32(dot) + rbv;
          float mn = (s > m[g]) ? s : m[g];
          float alpha = expf(m[g] - mn);
          float p = expf(s - mn);
          l[g] = fmaf(l[g], alpha, p);
          acc[g][0] = fmaf(acc[g][0], alpha, p * v0);
          acc[g][1] = fmaf(acc[g][1], alpha, p * v1);
          acc[g][2] = fmaf(acc[g][2], alpha, p * v2f);
          acc[g][3] = fmaf(acc[g][3], alpha, p * v3);
          m[g] = mn;
        }
        slot += ring_step;
        if (slot >= ring_cap) slot -= ring_cap;
      }

      #pragma unroll
      for (int g = 0; g < 3; ++g) {
        if (lane == 0) {
          sm.sc.half.m[half][g][warp] = m[g];
          sm.sc.half.l[half][g][warp] = l[g];
        }
        reinterpret_cast<float4 *>(sm.sc.half.o[half][warp])[lane] =
            make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
        float gm = -1e38f;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi)
          if (sm.sc.half.l[half][g][wi] > 0.f && sm.sc.half.m[half][g][wi] > gm) gm = sm.sc.half.m[half][g][wi];
        float lt = 0.f, ov = 0.f;
        if (gm > -1e30f) {
          #pragma unroll
          for (int wi = 0; wi < 4; ++wi) {
            if (sm.sc.half.l[half][g][wi] > 0.f) {
              float sc = expf(sm.sc.half.m[half][g][wi] - gm);
              lt += sm.sc.half.l[half][g][wi] * sc;
              ov = fmaf(sm.sc.half.o[half][wi][ltid], sc, ov);
            }
          }
        }
        const size_t idx = (size_t(b) * 24 + hkv * 3 + g) * SLIDING_SPLITS + sp;
        if (ltid == 0) {
          w.part_m[idx] = gm;
          w.part_l[idx] = lt;
        }
        w.part_o[idx * 128 + ltid] = ov;
        asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
      }
    }
  }
}

// ---- Phase Helper: TQ Paged Decode using ALREADY-PINNED LDS.64 Pair Tables (0 spills!) ----
__device__ __forceinline__ void mega_tq_attn(MegaSmem &sm) {
  MegaPlanDev *plan = ld_plan(sm);
  const int layer = ld_s32(&sm.hdr.cur_layer);
  const int index = ld_s32(&sm.hdr.cur_index);
  const Box12LayerPlan &l_plan = plan->m.layers[layer];
  const Box12VisitCachePlan &v = plan->c.visits[index];
  const Box12CachePlan &c = plan->c;
  const Box12WorkspacePlan &w = plan->w;
  const int B = ld_s32(&sm.hdr.B);
  const int num_ctas = ld_s32(&sm.hdr.num_ctas);
  const int tid = v_tid();
  const int half = tid >> 7;
  const int ltid = tid & 127;
  const int warp = ltid >> 5;
  const int lane = ltid & 31;
  const int worker = v_cta() * 2 + half;
  const int num_workers = num_ctas * 2;
  const int total_work = B * 8 * ld_s32(&sm.hdr.tq_n_splits);

  constexpr float kSmScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
  constexpr float kLog2e       = 1.4426950408889634f;
  constexpr float kLn2         = 0.6931471805599453f;

  #pragma unroll 1
  for (int wk = worker; wk < total_work; wk += num_workers) {
    const int num_splits = ld_s32(&sm.hdr.tq_n_splits);
    const int page_size = ld_plan(sm)->c.page_size;
    const int bh = wk / num_splits;
    const int sp = wk - bh * num_splits;
    const int b = bh >> 3;
    const int hkv = bh & 7;
    const int first_head = hkv * 3;
    const int qp = w.pos_i32[b];
    const int sl = w.seq_len_i32[b];
    const int vis_len = (qp + 1 < sl) ? (qp + 1) : sl;
    const int total_pages = (vis_len + page_size - 1) / page_size;
    const int p_per_sp = (total_pages + num_splits - 1) / num_splits;
    const int p_start = sp * p_per_sp;
    const int p_end = (p_start + p_per_sp < total_pages) ? (p_start + p_per_sp) : total_pages;
    if (p_start >= p_end) {
      if (ltid < 3) {
        size_t idx = (size_t(b) * 24 + first_head + ltid) * num_splits + sp;
        w.part_m[idx] = -INFINITY;
        w.part_l[idx] = 0.0f;
      }
      continue;
    }

    if (warp == 0) {
      const float sg0 = l_plan.tq_signs[lane + 0],  sg1 = l_plan.tq_signs[lane + 32];
      const float sg2 = l_plan.tq_signs[lane + 64], sg3 = l_plan.tq_signs[lane + 96];
      #pragma unroll
      for (int g = 0; g < 3; ++g) {
        const uint16_t *qp_p = w.q_buf + (size_t(b) * 24 + first_head + g) * 128;
        float q0 = bf16_to_f32_u16(qp_p[lane + 0])  * sg0;
        float q1 = bf16_to_f32_u16(qp_p[lane + 32]) * sg1;
        float q2 = bf16_to_f32_u16(qp_p[lane + 64]) * sg2;
        float q3 = bf16_to_f32_u16(qp_p[lane + 96]) * sg3;
        fwht128_warp(q0, q1, q2, q3, lane);
        sm.sc.half.q[half][g][lane + 0]  = q0 * kSmScaleLog2;
        sm.sc.half.q[half][g][lane + 32] = q1 * kSmScaleLog2;
        sm.sc.half.q[half][g][lane + 64] = q2 * kSmScaleLog2;
        sm.sc.half.q[half][g][lane + 96] = q3 * kSmScaleLog2;
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");

    float qv[3][4];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
      float4 q4 = reinterpret_cast<const float4 *>(sm.sc.half.q[half][g])[lane];
      qv[g][0] = q4.x; qv[g][1] = q4.y; qv[g][2] = q4.z; qv[g][3] = q4.w;
    }

    float m[3] = {-1e38f, -1e38f, -1e38f};
    float l[3] = {0.f, 0.f, 0.f};
    float acc[3][4] = {};
    const uint16_t *rb = w.bias_tbl + (size_t(b) * 24 + first_head) * 1024;

    #pragma unroll 1
    for (int lp = p_start; lp < p_end; ++lp) {
      const int pid = c.page_table[lp];
      const size_t base = (size_t(pid) * 8 + hkv) * page_size;
      const int t_base = lp * page_size;
      const int t_lim = (t_base + page_size < vis_len) ? page_size : (vis_len - t_base);
      #pragma unroll 1
      for (int tile = 0; tile < t_lim; tile += 32) {
        const int stop = (t_lim - tile < 32) ? (t_lim - tile) : 32;
        const int min_dist = qp - (t_base + tile + stop - 1);
        const bool tile_has_bias = (min_dist < 1024) && (qp >= t_base + tile);
        const uint32_t *vp_tile = v.v_pages + base + tile;
        const bool all_quant = (t_base + tile >= 8) || (v.pk_k_rot == nullptr);
        if (all_quant) {
          #pragma unroll 1
          for (int j0 = warp; j0 < stop; j0 += 8) {
            const int j1 = j0 + 4;
            const bool has1 = (j1 < stop);
            const uint32_t w0 = v.k_pages[(base + tile + j0) * 32 + lane];
            const uint32_t w1 = has1 ? v.k_pages[(base + tile + j1) * 32 + lane] : 0u;
            float s0[3];
            {
              const float kr0 = __half2float(__ushort_as_half(uint16_t(vp_tile[j0])));
              const float2 k01 = sm.tq_k4_pair[w0 & 255u];
              const float2 k23 = sm.tq_k4_pair[(w0 >> 8) & 255u];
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
                const float2 k01 = sm.tq_k4_pair[w1 & 255u];
                const float2 k23 = sm.tq_k4_pair[(w1 >> 8) & 255u];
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
              // Serialize v0 and v1 LDS.64 unpacks (saves 4 live regs -> 0 spills!).
              {
                const float2 v01 = sm.tq_v3_pair[(w0 >> 16) & 63u];
                const float2 v23 = sm.tq_v3_pair[(w0 >> 22) & 63u];
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                  acc[g][0] = fmaf(acc[g][0], alpha[g], pv0[g] * v01.x);
                  acc[g][1] = fmaf(acc[g][1], alpha[g], pv0[g] * v01.y);
                  acc[g][2] = fmaf(acc[g][2], alpha[g], pv0[g] * v23.x);
                  acc[g][3] = fmaf(acc[g][3], alpha[g], pv0[g] * v23.y);
                }
              }
              {
                const float2 v01 = sm.tq_v3_pair[(w1 >> 16) & 63u];
                const float2 v23 = sm.tq_v3_pair[(w1 >> 22) & 63u];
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
              const float2 v01 = sm.tq_v3_pair[(w0 >> 16) & 63u];
              const float2 v23 = sm.tq_v3_pair[(w0 >> 22) & 63u];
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
        } else {
          #pragma unroll 1
          for (int j = warp; j < stop; j += 4) {
            const int t = t_base + tile + j;
            float k0, k1, k2, k3, v0, v1, v2, v3;
            float kr = 1.0f, vr = 1.0f;
            if (t < 8) {
              size_t pk = (size_t(t) * 8 + hkv) * 128;
              uint2 ku = reinterpret_cast<const uint2 *>(v.pk_k_rot + pk)[lane];
              uint2 vu = reinterpret_cast<const uint2 *>(v.pk_v_rot + pk)[lane];
              k0 = bf16_to_f32_u16(uint16_t(ku.x));  k1 = bf16_to_f32_u16(uint16_t(ku.x >> 16));
              k2 = bf16_to_f32_u16(uint16_t(ku.y));  k3 = bf16_to_f32_u16(uint16_t(ku.y >> 16));
              v0 = bf16_to_f32_u16(uint16_t(vu.x));  v1 = bf16_to_f32_u16(uint16_t(vu.x >> 16));
              v2 = bf16_to_f32_u16(uint16_t(vu.y));  v3 = bf16_to_f32_u16(uint16_t(vu.y >> 16));
            } else {
              const uint32_t word = v.k_pages[(base + tile + j) * 32 + lane];
              const uint32_t sc_p = vp_tile[j];
              kr = __half2float(__ushort_as_half(uint16_t(sc_p)));
              vr = __half2float(__ushort_as_half(uint16_t(sc_p >> 16)));
              const float2 k01 = sm.tq_k4_pair[word & 255u];
              const float2 k23 = sm.tq_k4_pair[(word >> 8) & 255u];
              const float2 v01 = sm.tq_v3_pair[(word >> 16) & 63u];
              const float2 v23 = sm.tq_v3_pair[(word >> 22) & 63u];
              k0 = k01.x; k1 = k01.y; k2 = k23.x; k3 = k23.y;
              v0 = v01.x; v1 = v01.y; v2 = v23.x; v3 = v23.y;
            }
            const int dj = qp - t;
            const bool in_bj = tile_has_bias && (unsigned(dj) < 1024u);
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
              float dot = fmaf(qv[g][0], k0, fmaf(qv[g][1], k1, fmaf(qv[g][2], k2, qv[g][3] * k3)));
              float bj = in_bj ? (bf16_to_f32_u16(rb[g * 1024 + dj]) * kLog2e) : 0.f;
              float sc = fmaf(warp_sum32(dot), kr, bj);
              float mn = (sc > m[g]) ? sc : m[g];
              float alpha = fast_exp2f(m[g] - mn);
              float p = fast_exp2f(sc - mn);
              float pv = p * vr;
              l[g] = fmaf(l[g], alpha, p);
              acc[g][0] = fmaf(acc[g][0], alpha, pv * v0);
              acc[g][1] = fmaf(acc[g][1], alpha, pv * v1);
              acc[g][2] = fmaf(acc[g][2], alpha, pv * v2);
              acc[g][3] = fmaf(acc[g][3], alpha, pv * v3);
              m[g] = mn;
            }
          }
        }
      }
    }

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
      if (lane == 0) {
        sm.sc.half.m[half][g][warp] = (l[g] > 0.f) ? (m[g] * kLn2) : -1e38f;
        sm.sc.half.l[half][g][warp] = l[g];
      }
      reinterpret_cast<float4 *>(sm.sc.half.o[half][warp])[lane] =
          make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
      asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
      float gm = -1e38f;
      #pragma unroll
      for (int wi = 0; wi < 4; ++wi)
        if (sm.sc.half.l[half][g][wi] > 0.f && sm.sc.half.m[half][g][wi] > gm) gm = sm.sc.half.m[half][g][wi];
      float lt = 0.f, ov = 0.f;
      if (gm > -1e30f) {
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
          if (sm.sc.half.l[half][g][wi] > 0.f) {
            float sc = expf(sm.sc.half.m[half][g][wi] - gm);
            lt += sm.sc.half.l[half][g][wi] * sc;
            ov = fmaf(sm.sc.half.o[half][wi][ltid], sc, ov);
          }
        }
      }
      const size_t idx = (size_t(b) * 24 + first_head + g) * num_splits + sp;
      if (ltid == 0) {
        w.part_m[idx] = gm;
        w.part_l[idx] = lt;
      }
      w.part_o[idx * 128 + ltid] = ov;
      asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
    }
  }
}

// ---- Phase Helper: Inline Attention Combine + Sink + Gate (+ optional inverse FWHT for TQ) ----
__device__ __forceinline__ void mega_attn_combine(
    MegaSmem &sm, const float *signs, int num_splits) {
  MegaPlanDev *plan = ld_plan(sm);
  const Box12WorkspacePlan &w = plan->w;
  const int B = ld_s32(&sm.hdr.B);
  const int num_ctas = ld_s32(&sm.hdr.num_ctas);
  const int tid = v_tid();
  const int half = tid >> 7;
  const int ltid = tid & 127;
  const int lane = ltid & 31;
  const int worker = v_cta() * 2 + half;
  const int num_workers = num_ctas * 2;
  const int total_heads = B * 24;

  for (int bh = worker; bh < total_heads; bh += num_workers) {
    const size_t base = size_t(bh) * num_splits;
    float gm = -1e38f;
    for (int s = 0; s < num_splits; ++s) {
      float ls = w.part_l[base + s];
      float ms = w.part_m[base + s];
      if (ls > 0.f && ms > gm) gm = ms;
    }
    float gl = 0.0f, acc = 0.0f;
    if (gm > -1e30f) {
      for (int s = 0; s < num_splits; ++s) {
        float ls = w.part_l[base + s];
        if (ls > 0.0f) {
          float ew = expf(w.part_m[base + s] - gm);
          gl += ls * ew;
          acc = fmaf(w.part_o[(base + s) * 128 + ltid], ew, acc);
        }
      }
    }
    const float sk = bf16_to_f32_u16(w.sinks[bh]);
    const float m_all = (sk > gm) ? sk : gm;
    const float denom = (gm > -1e30f ? gl * expf(gm - m_all) : 0.f) + expf(sk - m_all);
    float out_val = (gm > -1e30f) ? (acc * expf(gm - m_all) / denom) : 0.f;
    if (signs != nullptr) {
      sm.sc.half.o[half][0][ltid] = out_val;
      asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
      if (ltid < 32) {
        float y0 = sm.sc.half.o[half][0][lane + 0];
        float y1 = sm.sc.half.o[half][0][lane + 32];
        float y2 = sm.sc.half.o[half][0][lane + 64];
        float y3 = sm.sc.half.o[half][0][lane + 96];
        fwht128_warp(y0, y1, y2, y3, lane);
        sm.sc.half.o[half][0][lane + 0]  = y0 * signs[lane + 0];
        sm.sc.half.o[half][0][lane + 32] = y1 * signs[lane + 32];
        sm.sc.half.o[half][0][lane + 64] = y2 * signs[lane + 64];
        sm.sc.half.o[half][0][lane + 96] = y3 * signs[lane + 96];
      }
      asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
      out_val = sm.sc.half.o[half][0][ltid];
    }
    const float gv = bf16_to_f32_u16(w.gate_buf[size_t(bh) * 128 + ltid]);
    w.gated_buf[size_t(bh) * 128 + ltid] = f32_to_bf16_u16(out_val / (1.0f + expf(-gv)));
  }
}

// ---- Phase Helper: B5C Wo Coop4 SK=8 (unpack-once BT=1 or BT=5!) ----
__device__ __forceinline__ void mega_b5c_wo_sk8(MegaSmem &sm) {
  MegaPlanDev *plan = ld_plan(sm);
  const int layer = ld_s32(&sm.hdr.cur_layer);
  const Box12Projection &wo = plan->m.layers[layer].wo_ud;
  const Box12WorkspacePlan &w = plan->w;
  const int B = ld_s32(&sm.hdr.B);
  const int num_ctas = ld_s32(&sm.hdr.num_ctas);
  float *dst_part = w.part_gu + size_t(B) * 16 * H;
  const int tid = v_tid();
  const int half = tid >> 7;
  const int ltid = tid & 127;
  const int wave = ltid >> 5;
  const int lane = ltid & 31;
  const int worker = v_cta() * 2 + half;
  const int num_workers = num_ctas * 2;
  const int rgs = (wo.rows + 31) >> 5;
  const int col_chunks = wo.cols >> 5;
  const int g_per_sp = (col_chunks + 7) >> 3;

  if (B == 1) {
    const int total_work = 8 * rgs;
    for (int wk = worker; wk < total_work; wk += num_workers) {
      const int sp = wk / rgs;
      const int rg = wk - sp * rgs;
      const int row = rg * 32 + lane;
      const int g_start = sp * g_per_sp;
      const int g_end = (g_start + g_per_sp < col_chunks) ? (g_start + g_per_sp) : col_chunks;
      float acc[1] = {0.0f};
      if (row < wo.rows) {
        const uint32_t *wbase = wo.words + size_t(rg) * col_chunks * 5 * 32 + lane;
        const __half *sbase = wo.scales + size_t(rg) * col_chunks * 32 + lane;
        const int cc0 = g_start + wave;
        if (cc0 < g_end) {
          const uint32_t *wp = wbase + size_t(cc0) * 160;
          uint32_t w0 = __ldg(&wp[0]), w1 = __ldg(&wp[32]), w2 = __ldg(&wp[64]),
                   w3 = __ldg(&wp[96]), w4 = __ldg(&wp[128]);
          float sc = __half2float(__ldg(&sbase[size_t(cc0) * 32]));
          for (int cc = cc0; cc < g_end; cc += 4) {
            uint32_t nw0 = 0, nw1 = 0, nw2 = 0, nw3 = 0, nw4 = 0;
            float nsc = 0.0f;
            if (cc + 4 < g_end) {
              const uint32_t *nwp = wbase + size_t(cc + 4) * 160;
              nw0 = __ldg(&nwp[0]); nw1 = __ldg(&nwp[32]); nw2 = __ldg(&nwp[64]);
              nw3 = __ldg(&nwp[96]); nw4 = __ldg(&nwp[128]);
              nsc = __half2float(__ldg(&sbase[size_t(cc + 4) * 32]));
            }
            dot32_b5_unpack_once<1>(w0, w1, w2, w3, w4, sc, w.gated_buf, 0, 1, wo.cols, cc, acc);
            w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
          }
        }
      }
      sm.sc.half.s_acc[half][wave][lane] = acc[0];
      asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
      if (wave == 0 && row < wo.rows) {
        float v = (sm.sc.half.s_acc[half][0][lane] + sm.sc.half.s_acc[half][1][lane])
                + (sm.sc.half.s_acc[half][2][lane] + sm.sc.half.s_acc[half][3][lane]);
        dst_part[size_t(sp) * wo.rows + row] = v;
      }
      asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
    }
  } else {
    const int n_bt = (B + 4) / 5;
    const int total_work = n_bt * 8 * rgs;
    for (int wk = worker; wk < total_work; wk += num_workers) {
      const int bt_sp = wk / rgs;
      const int rg = wk - bt_sp * rgs;
      const int bt = bt_sp >> 3;
      const int sp = bt_sp & 7;
      const int b_base = bt * 5;
      const int row = rg * 32 + lane;
      const int g_start = sp * g_per_sp;
      const int g_end = (g_start + g_per_sp < col_chunks) ? (g_start + g_per_sp) : col_chunks;
      float acc[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
      if (row < wo.rows) {
        const uint32_t *wbase = wo.words + size_t(rg) * col_chunks * 5 * 32 + lane;
        const __half *sbase = wo.scales + size_t(rg) * col_chunks * 32 + lane;
        const int cc0 = g_start + wave;
        if (cc0 < g_end) {
          const uint32_t *wp = wbase + size_t(cc0) * 160;
          uint32_t w0 = __ldg(&wp[0]), w1 = __ldg(&wp[32]), w2 = __ldg(&wp[64]),
                   w3 = __ldg(&wp[96]), w4 = __ldg(&wp[128]);
          float sc = __half2float(__ldg(&sbase[size_t(cc0) * 32]));
          for (int cc = cc0; cc < g_end; cc += 4) {
            uint32_t nw0 = 0, nw1 = 0, nw2 = 0, nw3 = 0, nw4 = 0;
            float nsc = 0.0f;
            if (cc + 4 < g_end) {
              const uint32_t *nwp = wbase + size_t(cc + 4) * 160;
              nw0 = __ldg(&nwp[0]); nw1 = __ldg(&nwp[32]); nw2 = __ldg(&nwp[64]);
              nw3 = __ldg(&nwp[96]); nw4 = __ldg(&nwp[128]);
              nsc = __half2float(__ldg(&sbase[size_t(cc + 4) * 32]));
            }
            dot32_b5_unpack_once<5>(w0, w1, w2, w3, w4, sc, w.gated_buf, b_base, B, wo.cols, cc, acc);
            w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
          }
        }
      }
      #pragma unroll
      for (int bi = 0; bi < 5; ++bi) {
        sm.sc.half.s_acc[half][wave][lane] = acc[bi];
        asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
        if (wave == 0 && row < wo.rows && (b_base + bi) < B) {
          float v = (sm.sc.half.s_acc[half][0][lane] + sm.sc.half.s_acc[half][1][lane])
                  + (sm.sc.half.s_acc[half][2][lane] + sm.sc.half.s_acc[half][3][lane]);
          dst_part[(size_t(b_base + bi) * 8 + sp) * wo.rows + row] = v;
        }
        asm volatile("bar.sync %0, 128;" :: "r"(half + 1) : "memory");
      }
    }
  }
}

// ---- Phase Helper: Persistent-LUT Trellis MoE (GU or DN, SK=4, L1-coalesced expert order!) ----
__device__ __forceinline__ void mega_trellis_moe_proj(MegaSmem &sm, bool is_down) {
  MegaPlanDev *plan = ld_plan(sm);
  const int layer = ld_s32(&sm.hdr.cur_layer);
  const Box12LayerPlan &l = plan->m.layers[layer];
  const Box12WorkspacePlan &w = plan->w;
  const int B = ld_s32(&sm.hdr.B);
  const int num_ctas = ld_s32(&sm.hdr.num_ctas);
  const TrellisExpertMeta *metas = is_down ? l.dn_metas : l.gu_metas;
  const uint16_t *x_bf16 = is_down ? w.act_bf16 : w.normed_bf16;
  const __half *tbl5 = plan->m.tbl_ptrs[3];
  // Reuse w.part_gu (4 split planes = 32*B*H floats) for both GU and DN: w.part_dn only
  // allocates 2 planes, while w.part_gu is completely dead after SwiGLU + grid_sync(sm).
  float *part_y = w.part_gu;
  const int cols = is_down ? INTER : H;
  const int col_chunks = cols >> 5;
  const int chunks_per_sp = col_chunks >> 2; // SK = 4
  const int tid = v_tid();
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int global_warp = v_cta() * WARPS + warp;
  const int num_warps = num_ctas * WARPS;
  const int M = B * 8;

  const bool use_smem_x = (B == 1 && !is_down);
  if (use_smem_x) {
    const uint2 *xs2 = reinterpret_cast<const uint2 *>(x_bf16);
    float4 *sx4 = reinterpret_cast<float4 *>(sm.sc.vec.x_f32);
    for (int i = tid; i < (H >> 2); i += THREADS) {
      uint2 v = xs2[i];
      sx4[i] = make_float4(
          bf16_to_f32_u16(uint16_t(v.x)),       bf16_to_f32_u16(uint16_t(v.x >> 16)),
          bf16_to_f32_u16(uint16_t(v.y)),       bf16_to_f32_u16(uint16_t(v.y >> 16)));
    }
    __syncthreads();
  }

  // Schedule (rg, sp) outer and expert-sorted slot inner: consecutive warps in the SAME CTA
  // hit the EXACT same expert weights simultaneously -> automatic SM L1 broadcast on B=2..8!
  const int total_wt = M * 72 * 4;
  for (int wt = global_warp; wt < total_wt; wt += num_warps) {
    const int rg_sp = wt / M;
    const int sorted_pos = wt - rg_sp * M;
    const int rg = rg_sp >> 2;
    const int sp = rg_sp & 3;
    const int m_id = int(sm.hdr.sorted_m[sorted_pos]);
    const int row = rg * 32 + lane;
    const int e = sm.hdr.exp_ids[m_id];
    const TrellisExpertMeta *mp = metas + e;
    const uint32_t *m_words = mp->words;
    const uint8_t *m_starts = mp->starts;
    const float m_scale = mp->scale;
    const int bits = int(mp->bits);
    const int cc_start = sp * chunks_per_sp;
    const int cc_end = cc_start + chunks_per_sp;
    const int x_row = is_down ? m_id : (m_id >> 3);
    const uint16_t *x_row_p = x_bf16 + size_t(x_row) * cols;

    const uint32_t *wbase = m_words + size_t(rg) * col_chunks * bits * 32 + lane;
    uint32_t state = (sp == 0)
        ? uint32_t(m_starts[row])
        : wbase[size_t(cc_start - 1) * (bits * 32)];

    float acc0 = 0.0f, acc1 = 0.0f;

    auto load_seg8 = [&](int cbase, float &x0, float &x1, float &x2, float &x3,
                         float &x4, float &x5, float &x6, float &x7) {
      if (use_smem_x) {
        const float4 *p = reinterpret_cast<const float4 *>(sm.sc.vec.x_f32 + cbase);
        float4 a = p[0], b = p[1];
        x0 = a.x; x1 = a.y; x2 = a.z; x3 = a.w;
        x4 = b.x; x5 = b.y; x6 = b.z; x7 = b.w;
      } else {
        uint4 v8 = *reinterpret_cast<const uint4 *>(x_row_p + cbase);
        x0 = __uint_as_float(v8.x << 16); x1 = __uint_as_float(v8.x & 0xFFFF0000u);
        x2 = __uint_as_float(v8.y << 16); x3 = __uint_as_float(v8.y & 0xFFFF0000u);
        x4 = __uint_as_float(v8.z << 16); x5 = __uint_as_float(v8.z & 0xFFFF0000u);
        x6 = __uint_as_float(v8.w << 16); x7 = __uint_as_float(v8.w & 0xFFFF0000u);
      }
    };

    if (bits == 2) {
      const float *lut = sm.tbl2_f;
      const uint32_t *wp0 = wbase + size_t(cc_start) * 64;
      uint32_t p0 = __ldg(&wp0[0]), p1 = __ldg(&wp0[32]);
      for (int cc = cc_start; cc < cc_end; ++cc) {
        uint32_t np0 = 0, np1 = 0;
        if (cc + 1 < cc_end) {
          const uint32_t *nwp = wbase + size_t(cc + 1) * 64;
          np0 = __ldg(&nwp[0]); np1 = __ldg(&nwp[32]);
        }
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        const int c0 = cc * 32;
        float x0, x1, x2, x3, x4, x5, x6, x7;
        load_seg8(c0, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 7, 9) << 1) | gpu_ubfe_u32(p1, 31, 1)], x0, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 6, 9) << 1) | gpu_ubfe_u32(p1, 30, 1)], x1, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 5, 9) << 1) | gpu_ubfe_u32(p1, 29, 1)], x2, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 4, 9) << 1) | gpu_ubfe_u32(p1, 28, 1)], x3, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 3, 9) << 1) | gpu_ubfe_u32(p1, 27, 1)], x4, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 2, 9) << 1) | gpu_ubfe_u32(p1, 26, 1)], x5, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 1, 9) << 1) | gpu_ubfe_u32(p1, 25, 1)], x6, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 0, 9) << 1) | gpu_ubfe_u32(p1, 24, 1)], x7, acc1);
        #pragma unroll
        for (int seg = 1; seg < 4; ++seg) {
          const int j0 = seg * 8;
          load_seg8(c0 + j0, x0, x1, x2, x3, x4, x5, x6, x7);
          acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 31 - j0, 9) << 1) | gpu_ubfe_u32(p1, 31 - j0, 1)], x0, acc0);
          acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 30 - j0, 9) << 1) | gpu_ubfe_u32(p1, 30 - j0, 1)], x1, acc1);
          acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 29 - j0, 9) << 1) | gpu_ubfe_u32(p1, 29 - j0, 1)], x2, acc0);
          acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 28 - j0, 9) << 1) | gpu_ubfe_u32(p1, 28 - j0, 1)], x3, acc1);
          acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 27 - j0, 9) << 1) | gpu_ubfe_u32(p1, 27 - j0, 1)], x4, acc0);
          acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 26 - j0, 9) << 1) | gpu_ubfe_u32(p1, 26 - j0, 1)], x5, acc1);
          acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 25 - j0, 9) << 1) | gpu_ubfe_u32(p1, 25 - j0, 1)], x6, acc0);
          acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 24 - j0, 9) << 1) | gpu_ubfe_u32(p1, 24 - j0, 1)], x7, acc1);
        }
        p0 = np0; p1 = np1;
      }
    } else if (bits == 3) {
      const float *lut = sm.tbl3_f;
      const uint32_t *wp0 = wbase + size_t(cc_start) * 96;
      uint32_t p0 = __ldg(&wp0[0]), w1 = __ldg(&wp0[32]), w2 = __ldg(&wp0[64]);
      for (int cc = cc_start; cc < cc_end; ++cc) {
        uint32_t np0 = 0, nw1 = 0, nw2 = 0;
        if (cc + 1 < cc_end) {
          const uint32_t *nwp = wbase + size_t(cc + 1) * 96;
          np0 = __ldg(&nwp[0]); nw1 = __ldg(&nwp[32]); nw2 = __ldg(&nwp[64]);
        }
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        const int c0 = cc * 32;
        float x0, x1, x2, x3, x4, x5, x6, x7;
        load_seg8(c0, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 7, 9) << 2) | gpu_ubfe_u32(w1,  0, 2)], x0, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 6, 9) << 2) | gpu_ubfe_u32(w1,  2, 2)], x1, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 5, 9) << 2) | gpu_ubfe_u32(w1,  4, 2)], x2, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 4, 9) << 2) | gpu_ubfe_u32(w1,  6, 2)], x3, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 3, 9) << 2) | gpu_ubfe_u32(w1,  8, 2)], x4, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 2, 9) << 2) | gpu_ubfe_u32(w1, 10, 2)], x5, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 1, 9) << 2) | gpu_ubfe_u32(w1, 12, 2)], x6, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 0, 9) << 2) | gpu_ubfe_u32(w1, 14, 2)], x7, acc1);
        load_seg8(c0 + 8, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 23, 9) << 2) | gpu_ubfe_u32(w1, 16, 2)], x0, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 22, 9) << 2) | gpu_ubfe_u32(w1, 18, 2)], x1, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 21, 9) << 2) | gpu_ubfe_u32(w1, 20, 2)], x2, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 20, 9) << 2) | gpu_ubfe_u32(w1, 22, 2)], x3, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 19, 9) << 2) | gpu_ubfe_u32(w1, 24, 2)], x4, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 18, 9) << 2) | gpu_ubfe_u32(w1, 26, 2)], x5, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 17, 9) << 2) | gpu_ubfe_u32(w1, 28, 2)], x6, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 16, 9) << 2) | gpu_ubfe_u32(w1, 30, 2)], x7, acc1);
        load_seg8(c0 + 16, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 15, 9) << 2) | gpu_ubfe_u32(w2,  0, 2)], x0, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 14, 9) << 2) | gpu_ubfe_u32(w2,  2, 2)], x1, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 13, 9) << 2) | gpu_ubfe_u32(w2,  4, 2)], x2, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 12, 9) << 2) | gpu_ubfe_u32(w2,  6, 2)], x3, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 11, 9) << 2) | gpu_ubfe_u32(w2,  8, 2)], x4, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 10, 9) << 2) | gpu_ubfe_u32(w2, 10, 2)], x5, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0,  9, 9) << 2) | gpu_ubfe_u32(w2, 12, 2)], x6, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0,  8, 9) << 2) | gpu_ubfe_u32(w2, 14, 2)], x7, acc1);
        load_seg8(c0 + 24, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0,  7, 9) << 2) | gpu_ubfe_u32(w2, 16, 2)], x0, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0,  6, 9) << 2) | gpu_ubfe_u32(w2, 18, 2)], x1, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0,  5, 9) << 2) | gpu_ubfe_u32(w2, 20, 2)], x2, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0,  4, 9) << 2) | gpu_ubfe_u32(w2, 22, 2)], x3, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0,  3, 9) << 2) | gpu_ubfe_u32(w2, 24, 2)], x4, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0,  2, 9) << 2) | gpu_ubfe_u32(w2, 26, 2)], x5, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0,  1, 9) << 2) | gpu_ubfe_u32(w2, 28, 2)], x6, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0,  0, 9) << 2) | gpu_ubfe_u32(w2, 30, 2)], x7, acc1);
        p0 = np0; w1 = nw1; w2 = nw2;
      }
    } else if (bits == 4) {
      const float *lut = sm.tbl4_f;
      const uint32_t *wp0 = wbase + size_t(cc_start) * 128;
      uint32_t p0 = __ldg(&wp0[0]), w1 = __ldg(&wp0[32]), w2 = __ldg(&wp0[64]), w3 = __ldg(&wp0[96]);
      for (int cc = cc_start; cc < cc_end; ++cc) {
        uint32_t np0 = 0, nw1 = 0, nw2 = 0, nw3 = 0;
        if (cc + 1 < cc_end) {
          const uint32_t *nwp = wbase + size_t(cc + 1) * 128;
          np0 = __ldg(&nwp[0]); nw1 = __ldg(&nwp[32]); nw2 = __ldg(&nwp[64]); nw3 = __ldg(&nwp[96]);
        }
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        const int c0 = cc * 32;
        float x0, x1, x2, x3, x4, x5, x6, x7;
        load_seg8(c0, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 7, 9) << 3) | gpu_ubfe_u32(w1,  0, 3)], x0, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 6, 9) << 3) | gpu_ubfe_u32(w1,  3, 3)], x1, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 5, 9) << 3) | gpu_ubfe_u32(w1,  6, 3)], x2, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 4, 9) << 3) | gpu_ubfe_u32(w1,  9, 3)], x3, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 3, 9) << 3) | gpu_ubfe_u32(w1, 12, 3)], x4, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 2, 9) << 3) | gpu_ubfe_u32(w1, 15, 3)], x5, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(hi, 1, 9) << 3) | gpu_ubfe_u32(w1, 18, 3)], x6, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(hi, 0, 9) << 3) | gpu_ubfe_u32(w1, 21, 3)], x7, acc1);
        load_seg8(c0 + 8, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 23, 9) << 3) | gpu_ubfe_u32(w1, 24, 3)], x0, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 22, 9) << 3) | gpu_ubfe_u32(w1, 27, 3)], x1, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 21, 9) << 3) | gpu_ubfe_u32(w2,  0, 3)], x2, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 20, 9) << 3) | gpu_ubfe_u32(w2,  3, 3)], x3, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 19, 9) << 3) | gpu_ubfe_u32(w2,  6, 3)], x4, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 18, 9) << 3) | gpu_ubfe_u32(w2,  9, 3)], x5, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 17, 9) << 3) | gpu_ubfe_u32(w2, 12, 3)], x6, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 16, 9) << 3) | gpu_ubfe_u32(w2, 15, 3)], x7, acc1);
        load_seg8(c0 + 16, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 15, 9) << 3) | gpu_ubfe_u32(w2, 18, 3)], x0, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 14, 9) << 3) | gpu_ubfe_u32(w2, 21, 3)], x1, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 13, 9) << 3) | gpu_ubfe_u32(w2, 24, 3)], x2, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 12, 9) << 3) | gpu_ubfe_u32(w2, 27, 3)], x3, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 11, 9) << 3) | gpu_ubfe_u32(w3,  0, 3)], x4, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 10, 9) << 3) | gpu_ubfe_u32(w3,  3, 3)], x5, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0,  9, 9) << 3) | gpu_ubfe_u32(w3,  6, 3)], x6, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0,  8, 9) << 3) | gpu_ubfe_u32(w3,  9, 3)], x7, acc1);
        load_seg8(c0 + 24, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0,  7, 9) << 3) | gpu_ubfe_u32(w3, 12, 3)], x0, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0,  6, 9) << 3) | gpu_ubfe_u32(w3, 15, 3)], x1, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0,  5, 9) << 3) | gpu_ubfe_u32(w3, 18, 3)], x2, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0,  4, 9) << 3) | gpu_ubfe_u32(w3, 21, 3)], x3, acc1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0,  3, 9) << 3) | gpu_ubfe_u32(w3, 24, 3)], x4, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0,  2, 9) << 3) | gpu_ubfe_u32(w3, 27, 3)], x5, acc1);
        uint32_t lo30 = (w1 >> 30) | (((w2 >> 30) & 1u) << 2);
        uint32_t lo31 = (w2 >> 31) | ((w3 >> 30) << 1);
        acc0 = fmaf(lut[(gpu_ubfe_u32(p0, 1, 9) << 3) | lo30], x6, acc0);
        acc1 = fmaf(lut[(gpu_ubfe_u32(p0, 0, 9) << 3) | lo31], x7, acc1);
        p0 = np0; w1 = nw1; w2 = nw2; w3 = nw3;
      }
    } else {
      const uint32_t *wp0 = wbase + size_t(cc_start) * 160;
      uint32_t p0 = __ldg(&wp0[0]), w1 = __ldg(&wp0[32]), w2 = __ldg(&wp0[64]), w3 = __ldg(&wp0[96]), w4 = __ldg(&wp0[128]);
      for (int cc = cc_start; cc < cc_end; ++cc) {
        uint32_t np0 = 0, nw1 = 0, nw2 = 0, nw3 = 0, nw4 = 0;
        if (cc + 1 < cc_end) {
          const uint32_t *nwp = wbase + size_t(cc + 1) * 160;
          np0 = __ldg(&nwp[0]); nw1 = __ldg(&nwp[32]); nw2 = __ldg(&nwp[64]); nw3 = __ldg(&nwp[96]); nw4 = __ldg(&nwp[128]);
        }
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        const int c0 = cc * 32;
        float x0, x1, x2, x3, x4, x5, x6, x7;
        load_seg8(c0, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(hi, 7, 9) << 4) | gpu_ubfe_u32(w1,  0, 4)])), x0, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(hi, 6, 9) << 4) | gpu_ubfe_u32(w1,  4, 4)])), x1, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(hi, 5, 9) << 4) | gpu_ubfe_u32(w1,  8, 4)])), x2, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(hi, 4, 9) << 4) | gpu_ubfe_u32(w1, 12, 4)])), x3, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(hi, 3, 9) << 4) | gpu_ubfe_u32(w1, 16, 4)])), x4, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(hi, 2, 9) << 4) | gpu_ubfe_u32(w1, 20, 4)])), x5, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(hi, 1, 9) << 4) | gpu_ubfe_u32(w1, 24, 4)])), x6, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(hi, 0, 9) << 4) | gpu_ubfe_u32(w1, 28, 4)])), x7, acc1);
        load_seg8(c0 + 8, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 23, 9) << 4) | gpu_ubfe_u32(w2,  0, 4)])), x0, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 22, 9) << 4) | gpu_ubfe_u32(w2,  4, 4)])), x1, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 21, 9) << 4) | gpu_ubfe_u32(w2,  8, 4)])), x2, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 20, 9) << 4) | gpu_ubfe_u32(w2, 12, 4)])), x3, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 19, 9) << 4) | gpu_ubfe_u32(w2, 16, 4)])), x4, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 18, 9) << 4) | gpu_ubfe_u32(w2, 20, 4)])), x5, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 17, 9) << 4) | gpu_ubfe_u32(w2, 24, 4)])), x6, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 16, 9) << 4) | gpu_ubfe_u32(w2, 28, 4)])), x7, acc1);
        load_seg8(c0 + 16, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 15, 9) << 4) | gpu_ubfe_u32(w3,  0, 4)])), x0, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 14, 9) << 4) | gpu_ubfe_u32(w3,  4, 4)])), x1, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 13, 9) << 4) | gpu_ubfe_u32(w3,  8, 4)])), x2, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 12, 9) << 4) | gpu_ubfe_u32(w3, 12, 4)])), x3, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 11, 9) << 4) | gpu_ubfe_u32(w3, 16, 4)])), x4, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0, 10, 9) << 4) | gpu_ubfe_u32(w3, 20, 4)])), x5, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0,  9, 9) << 4) | gpu_ubfe_u32(w3, 24, 4)])), x6, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0,  8, 9) << 4) | gpu_ubfe_u32(w3, 28, 4)])), x7, acc1);
        load_seg8(c0 + 24, x0, x1, x2, x3, x4, x5, x6, x7);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0,  7, 9) << 4) | gpu_ubfe_u32(w4,  0, 4)])), x0, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0,  6, 9) << 4) | gpu_ubfe_u32(w4,  4, 4)])), x1, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0,  5, 9) << 4) | gpu_ubfe_u32(w4,  8, 4)])), x2, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0,  4, 9) << 4) | gpu_ubfe_u32(w4, 12, 4)])), x3, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0,  3, 9) << 4) | gpu_ubfe_u32(w4, 16, 4)])), x4, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0,  2, 9) << 4) | gpu_ubfe_u32(w4, 20, 4)])), x5, acc1);
        acc0 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0,  1, 9) << 4) | gpu_ubfe_u32(w4, 24, 4)])), x6, acc0);
        acc1 = fmaf(__half2float(__ldg(&tbl5[(gpu_ubfe_u32(p0,  0, 9) << 4) | gpu_ubfe_u32(w4, 28, 4)])), x7, acc1);
        p0 = np0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4;
      }
    }
    part_y[(size_t(sp) * M + m_id) * H + row] = (acc0 + acc1) * m_scale;
  }
}

#endif // __CUDA_ARCH__ >= 800

// ============================================================================
// THE SINGLE-LAUNCH COOPERATIVE 48-VISIT MEGA-KERNEL (B = 1..8, 0 SPILLS, 0 STACK!)
// ============================================================================
__global__ __launch_bounds__(THREADS, 2) void box12_s1_megakernel(
    MegaPlanDev *__restrict__ plan_arg,
    int B_arg,
    int return_all_logits_arg,
    int tq_n_splits_arg,
    uint64_t dspark_taps_ptr_arg,
    int dspark_taps_stride_arg) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  __shared__ MegaSmem sm;

  // Initialize SMEM control header + pin ALL Trellis & TQ codebooks ONCE for all 48 visits!
  {
    const int tid = v_tid();
    if (tid == 0) {
      sm.hdr.plan = plan_arg;
      sm.hdr.dspark_taps_ptr = dspark_taps_ptr_arg;
      uint32_t ph = 0u;
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ph) : "l"(&plan_arg->bar_phase) : "memory");
      sm.hdr.phase = ph;
      sm.hdr.B = B_arg;
      sm.hdr.num_ctas = int(gridDim.x);
      sm.hdr.n_steps = plan_arg->num_steps;
      sm.hdr.vs = 0;
      sm.hdr.nblocks = 0;
      sm.hdr.pre_nblocks = 0;
      sm.hdr.prev = 0;
      sm.hdr.return_all_logits = return_all_logits_arg;
      sm.hdr.tq_n_splits = tq_n_splits_arg;
      sm.hdr.dspark_taps_stride = dspark_taps_stride_arg;
    }
    const __half *t2 = plan_arg->m.tbl_ptrs[0];
    const __half *t3 = plan_arg->m.tbl_ptrs[1];
    const __half *t4 = plan_arg->m.tbl_ptrs[2];
    for (int i = tid; i < 1024; i += THREADS) sm.tbl2_f[i] = __half2float(__ldg(&t2[i]));
    for (int i = tid; i < 2048; i += THREADS) sm.tbl3_f[i] = __half2float(__ldg(&t3[i]));
    for (int i = tid; i < 4096; i += THREADS) sm.tbl4_f[i] = __half2float(__ldg(&t4[i]));
    sm.tq_k4_pair[tid] = make_float2(kK4Centers[tid & 15], kK4Centers[tid >> 4]);
    if (tid < 64) sm.tq_v3_pair[tid] = make_float2(kV3Centers[tid & 7], kV3Centers[tid >> 3]);
    __syncthreads();
  }

  auto copy_vec = [&](uint16_t *dst, const uint16_t *src) {
    const int tot = ld_s32(&sm.hdr.B) * H;
    const int stride_t = ld_s32(&sm.hdr.num_ctas) * THREADS;
    for (int i = v_cta() * THREADS + v_tid(); i < tot; i += stride_t) dst[i] = src[i];
    grid_sync(sm);
  };
  auto emit_tap = [&](int slot, const uint16_t *src) {
    const uint64_t tp = ld_u64(&sm.hdr.dspark_taps_ptr);
    if (!tp) return;
    float *dst = reinterpret_cast<float *>(tp) + slot * H;
    const int tot = ld_s32(&sm.hdr.B) * H;
    const int stride_t = ld_s32(&sm.hdr.num_ctas) * THREADS;
    const int tap_stride = ld_s32(&sm.hdr.dspark_taps_stride);
    for (int i = v_cta() * THREADS + v_tid(); i < tot; i += stride_t) {
      int b = i / H;
      int h = i - b * H;
      dst[size_t(b) * tap_stride + h] = bf16_to_f32_u16(src[i]);
    }
  };

  // Embed RMSNorm (1 CTA/token, ZERO internal grid_sync!) -> w.hidden
  {
    MegaPlanDev *plan = ld_plan(sm);
    mega_rmsnorm_1cta(plan->w.embed_in, plan->m.embed_norm, plan->w.hidden,
                      sm.sc.vec.red, ld_s32(&sm.hdr.B), plan->m.rms_norm_epsilon);
    grid_sync(sm);
  }

  // ---- SINGLE UNIFIED 48-VISIT LOOP (ZERO live regs across grid_sync -> 0 spills!) ----
  #pragma unroll 1
  for (;;) {
    if (ld_s32(&sm.hdr.vs) >= ld_s32(&sm.hdr.n_steps)) break;

    {
      const int tid = v_tid();
      if (tid == 0) {
        MegaPlanDev *plan = ld_plan(sm);
        const VisitStep st = plan->steps[sm.hdr.vs];
        sm.hdr.cur_layer      = int32_t(st.layer);
        sm.hdr.cur_index      = int32_t(st.index);
        sm.hdr.cur_messages   = int32_t(st.messages);
        sm.hdr.cur_cross_idx  = int32_t(st.cross_idx);
        sm.hdr.cur_sl         = int32_t(plan->m.layers[st.layer].is_sliding != 0);
        sm.hdr.cur_pre_flags  = int32_t(st.pre_flags);
        sm.hdr.cur_tap_slot   = int32_t(st.tap_slot);
        sm.hdr.cur_post_flags = int32_t(st.post_flags);
        if (st.reset_nblk) sm.hdr.nblocks = sm.hdr.pre_nblocks;
      }
      __syncthreads();
    }

    if (ld_s32(&sm.hdr.cur_pre_flags) & 1) {
      MegaPlanDev *plan = ld_plan(sm);
      copy_vec(plan->w.hidden, plan->w.pre_hidden);
    }
    if (ld_s32(&sm.hdr.cur_pre_flags) & 2) {
      MegaPlanDev *plan = ld_plan(sm);
      emit_tap(ld_s32(&sm.hdr.cur_tap_slot), plan->w.hidden);
    }

    // ---- Phase A: Pre-Attn DepthMix + MessageGate + RMSNorm ----
    if (ld_s32(&sm.hdr.cur_layer) == 0) {
      MegaPlanDev *plan = ld_plan(sm);
      mega_rmsnorm_1cta(plan->w.hidden, plan->m.layers[0].attn_norm, plan->w.normed_bf16,
                        sm.sc.vec.red, ld_s32(&sm.hdr.B), plan->m.rms_norm_epsilon);
      grid_sync(sm);
    } else if (ld_s32(&sm.hdr.cur_messages) != 0) {
      {
        MegaPlanDev *plan = ld_plan(sm);
        const int B = ld_s32(&sm.hdr.B);
        const int layer = ld_s32(&sm.hdr.cur_layer);
        const bool sl = (ld_s32(&sm.hdr.cur_sl) != 0);
        const float eps = plan->m.rms_norm_epsilon;
        mega_depth_mix_1cta(plan->w.prev_blocks, ld_s32(&sm.hdr.prev), plan->w.prev_hidden, nullptr,
                            plan->m.cross_pass_queries_4[ld_s32(&sm.hdr.cur_cross_idx)], 4,
                            nullptr, nullptr, nullptr, plan->w.msgs_f32, nullptr, sm.sc.vec.red, B, eps);
        __syncthreads();
        mega_depth_mix_1cta(plan->w.blocks, ld_s32(&sm.hdr.nblocks), plan->w.hidden, nullptr,
                            plan->m.attn_queries[layer - 1], sl ? 1 : 3,
                            nullptr, nullptr, nullptr, plan->w.dm_f32, nullptr, sm.sc.vec.red, B, eps);
        grid_sync(sm);
      }
      {
        MegaPlanDev *plan = ld_plan(sm);
        mega_mg_norm_cat_1cta(plan->w, false, ld_s32(&sm.hdr.cur_sl) != 0,
                              reinterpret_cast<uint16_t *>(plan->w.part_gu),
                              sm.sc.vec.red, ld_s32(&sm.hdr.B), plan->m.rms_norm_epsilon);
        grid_sync(sm);
      }
      mega_message_gate_body(sm, false);
    } else {
      MegaPlanDev *plan = ld_plan(sm);
      const int layer = ld_s32(&sm.hdr.cur_layer);
      const bool sl = (ld_s32(&sm.hdr.cur_sl) != 0);
      const Box12LayerPlan &l = plan->m.layers[layer];
      mega_depth_mix_1cta(plan->w.blocks, ld_s32(&sm.hdr.nblocks), plan->w.hidden, nullptr,
                          plan->m.attn_queries[layer - 1], sl ? 1 : 3,
                          sl ? l.attn_norm : l.q_input_norm, l.k_input_norm, l.v_input_norm,
                          nullptr, plan->w.normed_bf16, sm.sc.vec.red,
                          ld_s32(&sm.hdr.B), plan->m.rms_norm_epsilon);
      grid_sync(sm);
    }

    // ---- Phase B: In-CTA 8-Warp B5C Multi-5 (0 part_gu traffic, 1 barrier!) ----
    mega_b5c_multi5_incta(sm);
    grid_sync(sm);

    // ---- Phase B2 + C: Fused Post-QKV Prep + Attention + Combine ----
    if (ld_s32(&sm.hdr.cur_sl) != 0) {
      {
        MegaPlanDev *plan = ld_plan(sm);
        const int layer = ld_s32(&sm.hdr.cur_layer);
        const int index = ld_s32(&sm.hdr.cur_index);
        const int B = ld_s32(&sm.hdr.B);
        const int num_ctas = ld_s32(&sm.hdr.num_ctas);
        const int cta = v_cta();
        const int tid = v_tid();
        const Box12ModelPlan &m = plan->m;
        const Box12LayerPlan &l = m.layers[layer];
        const Box12VisitCachePlan &v = plan->c.visits[index];
        const Box12WorkspacePlan &w = plan->w;
        const int qr_ctas = 12 * B;
        if (cta < 4) {
          mega_sliding_kv_conv_write(m, l, v, w, plan->c.ring_cap, B, sm);
        } else if (cta < 4 + qr_ctas) {
          const int half = tid >> 7;
          const int ltid = tid & 127;
          const int row_idx = (cta - 4) * 2 + half;
          mega_q_rel_bias_one_row(m, l, w, row_idx, false, sm, half, ltid, ltid >> 5, ltid & 31);
        } else {
          const int warp = tid >> 5;
          const int lane = tid & 31;
          const int gw = (cta - (4 + qr_ctas)) * WARPS + warp;
          const int nw = (num_ctas - (4 + qr_ctas)) * WARPS;
          const int n_sk = B * 24;
          for (int sk_idx = gw; sk_idx < n_sk; sk_idx += nw) {
            const int b = sk_idx / 24;
            const int head = sk_idx - b * 24;
            const uint4 *x4 = reinterpret_cast<const uint4 *>(w.normed_bf16 + size_t(b) * H);
            const uint4 *w4 = reinterpret_cast<const uint4 *>(l.attn_sink_proj + size_t(head) * H);
            float acc = 0.0f;
            for (int i = lane; i < (H >> 3); i += 32) {
              uint4 xv = x4[i], wv = w4[i];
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
            if (lane == 0) w.sinks[sk_idx] = f32_to_bf16_u16(acc);
          }
        }
        grid_sync(sm);
      }
      mega_sliding_attn(sm);
      grid_sync(sm);
      mega_attn_combine(sm, nullptr, SLIDING_SPLITS);
      grid_sync(sm);
    } else {
      {
        MegaPlanDev *plan = ld_plan(sm);
        const int layer = ld_s32(&sm.hdr.cur_layer);
        const int B = ld_s32(&sm.hdr.B);
        const int num_ctas = ld_s32(&sm.hdr.num_ctas);
        const int cta = v_cta();
        const int tid = v_tid();
        const Box12ModelPlan &m = plan->m;
        const Box12LayerPlan &l = m.layers[layer];
        const Box12WorkspacePlan &w = plan->w;
        const int qr_ctas = 12 * B;
        if (cta < qr_ctas) {
          const int half = tid >> 7;
          const int ltid = tid & 127;
          const int row_idx = cta * 2 + half;
          mega_q_rel_bias_one_row(m, l, w, row_idx, true, sm, half, ltid, ltid >> 5, ltid & 31);
        } else {
          const int warp = tid >> 5;
          const int lane = tid & 31;
          const bool separate = (ld_s32(&sm.hdr.cur_messages) != 0) || (layer != 0);
          const int stride = B * H;
          const uint16_t *norm = w.normed_bf16;
          const uint16_t *ki = separate ? (norm + stride) : norm;
          const uint16_t *vi = separate ? (norm + 2 * stride) : norm;
          const int gw = (cta - qr_ctas) * WARPS + warp;
          const int nw = (num_ctas - qr_ctas) * WARPS;
          const int n_kd = B * 32, n_vd = B * 32, n_sk = B * 24;
          const int tot = n_kd + n_vd + n_sk;
          for (int wk = gw; wk < tot; wk += nw) {
            const uint16_t *x_src, *w_src;
            uint16_t *dst_p;
            int out_idx;
            if (wk < n_kd) {
              out_idx = wk;
              x_src = ki + size_t(out_idx >> 5) * H;
              w_src = l.k_sconv_weight_proj + size_t(out_idx & 31) * H;
              dst_p = w.k_dyn;
            } else if (wk < n_kd + n_vd) {
              out_idx = wk - n_kd;
              x_src = vi + size_t(out_idx >> 5) * H;
              w_src = l.v_sconv_weight_proj + size_t(out_idx & 31) * H;
              dst_p = w.v_dyn;
            } else {
              out_idx = wk - n_kd - n_vd;
              int b = out_idx / 24, head = out_idx - b * 24;
              x_src = norm + size_t(b) * H;
              w_src = l.attn_sink_proj + size_t(head) * H;
              dst_p = w.sinks;
            }
            const uint4 *x4 = reinterpret_cast<const uint4 *>(x_src);
            const uint4 *w4 = reinterpret_cast<const uint4 *>(w_src);
            float acc = 0.0f;
            for (int i = lane; i < (H >> 3); i += 32) {
              uint4 xv = x4[i], wv = w4[i];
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
            if (lane == 0) dst_p[out_idx] = f32_to_bf16_u16(acc);
          }
        }
        grid_sync(sm);
      }
      {
        if (v_cta() < 4) {
          MegaPlanDev *plan = ld_plan(sm);
          const int layer = ld_s32(&sm.hdr.cur_layer);
          const int index = ld_s32(&sm.hdr.cur_index);
          mega_global_tq_kv_conv_store(plan->m, plan->m.layers[layer], plan->c.visits[index],
                                       plan->c, plan->w, ld_s32(&sm.hdr.B), sm);
        }
        grid_sync(sm);
      }
      mega_tq_attn(sm);
      grid_sync(sm);
      mega_attn_combine(sm, ld_plan(sm)->m.layers[ld_s32(&sm.hdr.cur_layer)].tq_signs,
                        ld_s32(&sm.hdr.tq_n_splits));
      grid_sync(sm);
    }

    // ---- Phase D: Wo (SK=8) + Fused ShortConv4/Res/BlockSave + 1-CTA MLP DepthMix + MG + Router ----
    mega_b5c_wo_sk8(sm);
    grid_sync(sm);

    {
      MegaPlanDev *plan = ld_plan(sm);
      const int layer = ld_s32(&sm.hdr.cur_layer);
      const int index = ld_s32(&sm.hdr.cur_index);
      const bool messages = (ld_s32(&sm.hdr.cur_messages) != 0);
      const Box12LayerPlan &l = plan->m.layers[layer];
      const Box12VisitCachePlan &v = plan->c.visits[index];
      const Box12WorkspacePlan &w = plan->w;
      const int B = ld_s32(&sm.hdr.B);
      const int cta = v_cta();
      const int tid = v_tid();
      const int nb_old = ld_s32(&sm.hdr.nblocks);
      uint16_t *const save = l.is_block_boundary ? w.blocks[nb_old] : nullptr;
      const int nb_new = l.is_block_boundary ? (nb_old + 1) : nb_old;
      __syncthreads();
      if (tid == 0) sm.hdr.nblocks = nb_new;
      __syncthreads();

      const float *wo_part = w.part_gu + size_t(B) * 16 * H;
      if (B == 1) {
        if (cta == 0) {
          constexpr float kInvSqrt5 = 0.4472135954999579f;
          #pragma unroll 1
          for (int k = 0; k < 9; ++k) {
            const int h = tid + k * 256;
            const float *pb = wo_part + h;
            float s = pb[0];
            #pragma unroll
            for (int sp = 1; sp < 8; ++sp) s += pb[size_t(sp) * H];
            const float xc = bf16_to_f32_u16(f32_to_bf16_u16(s));
            float h0 = v.conv_attn_out[0 * H + h];
            float h1 = v.conv_attn_out[1 * H + h];
            float h2 = v.conv_attn_out[2 * H + h];
            if (v.cap_attn_out != nullptr) {
              v.cap_attn_out[0 * H + h] = h0; v.cap_attn_out[1 * H + h] = h1;
              v.cap_attn_out[2 * H + h] = h2; v.cap_attn_out[3 * H + h] = xc;
            }
            const uint16_t hid_u = w.hidden[h];
            if (save != nullptr) save[h] = hid_u;
            const float4 cw = reinterpret_cast<const float4 *>(l.attn_sconv + size_t(h) * 4)[0];
            const float conv = fmaf(h0, cw.x, fmaf(h1, cw.y, fmaf(h2, cw.z, xc * cw.w)));
            const float conv_b = bf16_to_f32_u16(f32_to_bf16_u16((conv + xc) * kInvSqrt5));
            w.res_f32[h] = (save == nullptr) ? (bf16_to_f32_u16(hid_u) + conv_b) : conv_b;
            v.conv_attn_out[0 * H + h] = h1;
            v.conv_attn_out[1 * H + h] = h2;
            v.conv_attn_out[2 * H + h] = xc;
          }
          __syncthreads();
          const float eps = plan->m.rms_norm_epsilon;
          if (messages) {
            mega_depth_mix_1cta(w.blocks, nb_new, nullptr, w.res_f32, plan->m.mlp_queries[layer], 1,
                                nullptr, nullptr, nullptr, w.dm_f32, nullptr, sm.sc.vec.red, 1, eps);
            __syncthreads();
            mega_mg_norm_cat_1cta(w, true, true, reinterpret_cast<uint16_t *>(w.part_gu), sm.sc.vec.red, 1, eps);
          } else {
            mega_depth_mix_1cta(w.blocks, nb_new, nullptr, w.res_f32, plan->m.mlp_queries[layer], 1,
                                l.mlp_norm, nullptr, nullptr, nullptr, w.normed_bf16, sm.sc.vec.red, 1, eps);
          }
        }
        grid_sync(sm);
      } else {
        if (cta < 9) {
          const int h = cta * 256 + tid;
          constexpr float kInvSqrt5 = 0.4472135954999579f;
          float h0 = v.conv_attn_out[0 * H + h];
          float h1 = v.conv_attn_out[1 * H + h];
          float h2 = v.conv_attn_out[2 * H + h];
          if (v.cap_attn_out != nullptr) {
            v.cap_attn_out[0 * H + h] = h0; v.cap_attn_out[1 * H + h] = h1; v.cap_attn_out[2 * H + h] = h2;
          }
          const float4 cw = reinterpret_cast<const float4 *>(l.attn_sconv + size_t(h) * 4)[0];
          for (int b = 0; b < B; ++b) {
            const float *pb = wo_part + size_t(b) * 8 * H + h;
            float s = pb[0];
            #pragma unroll
            for (int sp = 1; sp < 8; ++sp) s += pb[size_t(sp) * H];
            const float xc = bf16_to_f32_u16(f32_to_bf16_u16(s));
            if (v.cap_attn_out != nullptr) v.cap_attn_out[size_t(3 + b) * H + h] = xc;
            const uint16_t hid_u = w.hidden[size_t(b) * H + h];
            if (save != nullptr) save[size_t(b) * H + h] = hid_u;
            const float conv = fmaf(h0, cw.x, fmaf(h1, cw.y, fmaf(h2, cw.z, xc * cw.w)));
            const float conv_b = bf16_to_f32_u16(f32_to_bf16_u16((conv + xc) * kInvSqrt5));
            w.res_f32[size_t(b) * H + h] = (save == nullptr) ? (bf16_to_f32_u16(hid_u) + conv_b) : conv_b;
            h0 = h1; h1 = h2; h2 = xc;
          }
          v.conv_attn_out[0 * H + h] = h0; v.conv_attn_out[1 * H + h] = h1; v.conv_attn_out[2 * H + h] = h2;
        }
        grid_sync(sm);
        {
          MegaPlanDev *p2 = ld_plan(sm);
          const int l2_idx = ld_s32(&sm.hdr.cur_layer);
          const int B2 = ld_s32(&sm.hdr.B);
          const float eps = p2->m.rms_norm_epsilon;
          const Box12LayerPlan &l2 = p2->m.layers[l2_idx];
          if (ld_s32(&sm.hdr.cur_messages) != 0) {
            mega_depth_mix_1cta(p2->w.blocks, ld_s32(&sm.hdr.nblocks), nullptr, p2->w.res_f32,
                                p2->m.mlp_queries[l2_idx], 1, nullptr, nullptr, nullptr,
                                p2->w.dm_f32, nullptr, sm.sc.vec.red, B2, eps);
            __syncthreads();
            mega_mg_norm_cat_1cta(p2->w, true, true, reinterpret_cast<uint16_t *>(p2->w.part_gu),
                                  sm.sc.vec.red, B2, eps);
          } else {
            mega_depth_mix_1cta(p2->w.blocks, ld_s32(&sm.hdr.nblocks), nullptr, p2->w.res_f32,
                                p2->m.mlp_queries[l2_idx], 1, l2.mlp_norm, nullptr, nullptr,
                                nullptr, p2->w.normed_bf16, sm.sc.vec.red, B2, eps);
          }
          grid_sync(sm);
        }
      }
    }
    if (ld_s32(&sm.hdr.cur_messages) != 0) {
      mega_message_gate_body(sm, true);
    }

    // Router scores (128 * B warps) -> 1 grid_sync -> ALL-CTA SMEM pick8 + L1 expert sort!
    {
      MegaPlanDev *plan = ld_plan(sm);
      const int layer = ld_s32(&sm.hdr.cur_layer);
      const Box12LayerPlan &l = plan->m.layers[layer];
      const Box12WorkspacePlan &w = plan->w;
      const int B = ld_s32(&sm.hdr.B);
      const int tid = v_tid();
      const int warp = tid >> 5;
      const int lane = tid & 31;
      const int num_warps = ld_s32(&sm.hdr.num_ctas) * WARPS;
      const int global_warp = v_cta() * WARPS + warp;
      const int total_r = B * 128;
      for (int wk = global_warp; wk < total_r; wk += num_warps) {
        const int b = wk >> 7;
        const int e = wk & 127;
        const uint4 *x4 = reinterpret_cast<const uint4 *>(w.normed_bf16 + size_t(b) * H);
        const uint4 *w4 = reinterpret_cast<const uint4 *>(l.router_weight + size_t(e) * H);
        float acc = 0.0f;
        for (int i = lane; i < (H >> 3); i += 32) {
          uint4 xv = x4[i], wv = w4[i];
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
          w.router_scores[wk] = sc;
          w.router_keys[wk] = sc + l.router_bias[e];
        }
      }
      grid_sync(sm);

      const int tid2 = v_tid();
      const int warp2 = tid2 >> 5;
      const int lane2 = tid2 & 31;
      const int B2 = ld_s32(&sm.hdr.B);
      if (warp2 < B2) {
        MegaPlanDev *p2 = ld_plan(sm);
        const int b = warp2;
        float k0 = p2->w.router_keys[b * 128 + 0 * 32 + lane2];
        float k1 = p2->w.router_keys[b * 128 + 1 * 32 + lane2];
        float k2 = p2->w.router_keys[b * 128 + 2 * 32 + lane2];
        float k3 = p2->w.router_keys[b * 128 + 3 * 32 + lane2];
        float sum_rw = 0.0f;
        for (int k = 0; k < 8; ++k) {
          float bv = k0; int bi = lane2;
          if (k1 > bv || (k1 == bv && (32 + lane2) < bi)) { bv = k1; bi = 32 + lane2; }
          if (k2 > bv || (k2 == bv && (64 + lane2) < bi)) { bv = k2; bi = 64 + lane2; }
          if (k3 > bv || (k3 == bv && (96 + lane2) < bi)) { bv = k3; bi = 96 + lane2; }
          #pragma unroll
          for (int mask = 16; mask >= 1; mask >>= 1) {
            float ov = gpu_shfl_xor32(bv, mask);
            int oi = __float_as_int(gpu_shfl_xor32(__int_as_float(bi), mask));
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
          }
          if (lane2 == 0) {
            sm.hdr.exp_ids[b * 8 + k] = bi;
            float rwk = p2->w.router_scores[b * 128 + bi];
            sm.hdr.route_w[b * 8 + k] = rwk;
            sum_rw += rwk;
          }
          if ((bi & 31) == lane2) {
            int blk = bi >> 5;
            if (blk == 0) k0 = -1e38f;
            else if (blk == 1) k1 = -1e38f;
            else if (blk == 2) k2 = -1e38f;
            else k3 = -1e38f;
          }
        }
        if (lane2 == 0) {
          const float inv_s = p2->m.route_scale / (sum_rw + 1e-20f);
          #pragma unroll
          for (int k = 0; k < 8; ++k) sm.hdr.route_w[b * 8 + k] *= inv_s;
        }
      }
      __syncthreads();
      // 1-cycle parallel rank sort of M<=64 slots by expert ID -> consecutive warps share L1!
      const int M2 = B2 * 8;
      if (tid2 < M2) {
        const int ei = sm.hdr.exp_ids[tid2];
        int rank = 0;
        for (int j = 0; j < M2; ++j) {
          const int ej = sm.hdr.exp_ids[j];
          if (ej < ei || (ej == ei && j < tid2)) ++rank;
        }
        sm.hdr.sorted_m[rank] = uint8_t(tid2);
      }
      __syncthreads();
    }

    // ---- Phase E: Persistent-LUT Trellis MoE (GU -> SwiGLU -> DN -> Reduce+ShortConv4) ----
    mega_trellis_moe_proj(sm, false);
    grid_sync(sm);

    {
      MegaPlanDev *plan = ld_plan(sm);
      const Box12WorkspacePlan &w = plan->w;
      const int B = ld_s32(&sm.hdr.B);
      const int stride_t = ld_s32(&sm.hdr.num_ctas) * THREADS;
      const int M = B * 8;
      const int tot = M * INTER;
      for (int idx = v_cta() * THREADS + v_tid(); idx < tot; idx += stride_t) {
        const int m_id = idx / INTER;
        const int c_i = idx - m_id * INTER;
        const size_t base = size_t(m_id) * H + size_t(c_i) * 2;
        const size_t sp_stride = size_t(M) * H;
        float g = ((w.part_gu[base] + w.part_gu[base + sp_stride]) + w.part_gu[base + 2 * sp_stride])
                + w.part_gu[base + 3 * sp_stride];
        float u = ((w.part_gu[base + 1] + w.part_gu[base + sp_stride + 1]) + w.part_gu[base + 2 * sp_stride + 1])
                + w.part_gu[base + 3 * sp_stride + 1];
        float gate = (4.0f * tanhf(g * 0.25f)) / (1.0f + expf(-g));
        float up = 25.0f * tanhf(u * 0.04f);
        w.act_bf16[idx] = f32_to_bf16_u16(gate * up);
      }
      grid_sync(sm);
    }

    mega_trellis_moe_proj(sm, true);
    grid_sync(sm);

    if (v_cta() < 9) {
      MegaPlanDev *plan = ld_plan(sm);
      const int layer = ld_s32(&sm.hdr.cur_layer);
      const int index = ld_s32(&sm.hdr.cur_index);
      const Box12LayerPlan &l = plan->m.layers[layer];
      const Box12VisitCachePlan &v = plan->c.visits[index];
      const Box12WorkspacePlan &w = plan->w;
      const int B = ld_s32(&sm.hdr.B);
      const int h = v_cta() * 256 + v_tid();
      const int M = B * 8;
      constexpr float kInvSqrt5 = 0.4472135954999579f;
      float h0 = v.conv_exp_out[0 * H + h];
      float h1 = v.conv_exp_out[1 * H + h];
      float h2 = v.conv_exp_out[2 * H + h];
      if (v.cap_exp_out != nullptr) {
        v.cap_exp_out[0 * H + h] = h0; v.cap_exp_out[1 * H + h] = h1; v.cap_exp_out[2 * H + h] = h2;
      }
      const float4 cw = reinterpret_cast<const float4 *>(l.mlp_sconv + size_t(h) * 4)[0];
      for (int b = 0; b < B; ++b) {
        float total = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int m_id = b * 8 + k;
          float yk = w.part_gu[size_t(m_id) * H + h]
                   + w.part_gu[(size_t(M) + m_id) * H + h]
                   + w.part_gu[(size_t(2 * M) + m_id) * H + h]
                   + w.part_gu[(size_t(3 * M) + m_id) * H + h];
          total = fmaf(yk, sm.hdr.route_w[b * 8 + k], total);
        }
        const float xc = bf16_to_f32_u16(f32_to_bf16_u16(total));
        if (v.cap_exp_out != nullptr) v.cap_exp_out[size_t(3 + b) * H + h] = xc;
        const float conv = fmaf(h0, cw.x, fmaf(h1, cw.y, fmaf(h2, cw.z, xc * cw.w)));
        const float conv_b = bf16_to_f32_u16(f32_to_bf16_u16((conv + xc) * kInvSqrt5));
        const size_t idx = size_t(b) * H + h;
        w.hidden[idx] = f32_to_bf16_u16(w.res_f32[idx] + conv_b);
        h0 = h1; h1 = h2; h2 = xc;
      }
      v.conv_exp_out[0 * H + h] = h0;
      v.conv_exp_out[1 * H + h] = h1;
      v.conv_exp_out[2 * H + h] = h2;
    }
    grid_sync(sm);

    // Loop-pass state transitions
    if (ld_s32(&sm.hdr.cur_post_flags) & 1) {
      MegaPlanDev *plan = ld_plan(sm);
      copy_vec(plan->w.pre_hidden, plan->w.hidden);
      if (v_tid() == 0) {
        sm.hdr.pre_nblocks = sm.hdr.nblocks;
        sm.hdr.prev = 0;
      }
      __syncthreads();
    }
    if (ld_s32(&sm.hdr.cur_post_flags) & 2) {
      const int pre_nb = ld_s32(&sm.hdr.pre_nblocks);
      const int cur_nb = ld_s32(&sm.hdr.nblocks);
      int pv = 0;
      for (int bi = pre_nb + 1; bi < cur_nb; ++bi) {
        MegaPlanDev *plan = ld_plan(sm);
        copy_vec(plan->w.prev_blocks[pv], plan->w.blocks[bi]);
        ++pv;
      }
      {
        MegaPlanDev *plan = ld_plan(sm);
        copy_vec(plan->w.prev_hidden, plan->w.hidden);
      }
      if (v_tid() == 0) sm.hdr.prev = pv;
      __syncthreads();
    }

    if (v_tid() == 0) sm.hdr.vs = sm.hdr.vs + 1;
    __syncthreads();
  }

  // ---- Final 1-CTA DepthMix + RMSNorm + Tap(3) + Unembed ----
  {
    MegaPlanDev *plan = ld_plan(sm);
    mega_depth_mix_1cta(plan->w.blocks, ld_s32(&sm.hdr.nblocks), plan->w.hidden, nullptr,
                        plan->m.output_query, 1, plan->m.final_norm, nullptr, nullptr,
                        nullptr, plan->w.final_normed, sm.sc.vec.red,
                        ld_s32(&sm.hdr.B), plan->m.rms_norm_epsilon);
    grid_sync(sm);
  }
  emit_tap(3, ld_plan(sm)->w.final_normed);

  const int ret_mode = ld_s32(&sm.hdr.return_all_logits);
  if (ret_mode >= 0) {
    MegaPlanDev *plan = ld_plan(sm);
    const Box12ModelPlan &m = plan->m;
    const Box12WorkspacePlan &w = plan->w;
    const int B = ld_s32(&sm.hdr.B);
    const int tid = v_tid();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = ld_s32(&sm.hdr.num_ctas) * WARPS;
    const int global_warp = v_cta() * WARPS + warp;
    const int rows_b = ret_mode ? B : 1;
    const Box12Projection &u = m.unembed;
    const uint16_t *x_u = w.final_normed + size_t(B - rows_b) * H;
    const int rgs = (u.rows + 31) >> 5;
    const int col_chunks = u.cols >> 5;
    if (rows_b == 1) {
      for (int rg = global_warp; rg < rgs; rg += num_warps) {
        const int row = rg * 32 + lane;
        if (row >= u.rows) continue;
        const uint32_t *wbase = u.words + size_t(rg) * col_chunks * 5 * 32 + lane;
        const __half *sbase = u.scales + size_t(rg) * col_chunks * 32 + lane;
        float acc[1] = {0.0f};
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
          dot32_b5_unpack_once<1>(w0, w1, w2, w3, w4, sc, x_u, 0, 1, u.cols, cc, acc);
          w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
        }
        float v = acc[0];
        if (m.final_logit_cap > 0.0f) v = tanhf(v / m.final_logit_cap) * m.final_logit_cap;
        w.logits[row] = v;
      }
    } else {
      // BT=5 reads 145 MB unembed weights ONCE on DSpark K=4 verify (B=5)!
      const int n_bt = (rows_b + 4) / 5;
      const int total_wt = n_bt * rgs;
      for (int wt = global_warp; wt < total_wt; wt += num_warps) {
        const int bt = wt / rgs;
        const int rg = wt - bt * rgs;
        const int b_base = bt * 5;
        const int row = rg * 32 + lane;
        if (row >= u.rows) continue;
        const uint32_t *wbase = u.words + size_t(rg) * col_chunks * 5 * 32 + lane;
        const __half *sbase = u.scales + size_t(rg) * col_chunks * 32 + lane;
        float acc[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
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
          dot32_b5_unpack_once<5>(w0, w1, w2, w3, w4, sc, x_u, b_base, rows_b, u.cols, cc, acc);
          w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
        }
        #pragma unroll
        for (int bi = 0; bi < 5; ++bi) {
          if (b_base + bi < rows_b) {
            float v = acc[bi];
            if (m.final_logit_cap > 0.0f) v = tanhf(v / m.final_logit_cap) * m.final_logit_cap;
            w.logits[size_t(b_base + bi) * u.rows + row] = v;
          }
        }
      }
    }
  }
#endif
}

// ---- Immutable non-evicting host-side device plan cache (safe across all captured CUDA Graphs!) ----
struct MegaPlanSlot {
  MegaPlanDev host_img;
  uint64_t hash;
  MegaPlanDev *dev;
  int dev_id;
};

static inline uint64_t fnv1a_bytes(const void *p, size_t n, uint64_t h) {
  const uint8_t *b = reinterpret_cast<const uint8_t *>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= uint64_t(b[i]);
    h *= 1099511628211ull;
  }
  return h;
}

static inline int build_visit_steps(const Box12ModelPlan *m, int passes, VisitStep out[48]) {
  int n = 0;
  for (int i = 0; i < m->loop_start; ++i) {
    VisitStep s{};
    s.layer = uint8_t(i);
    s.index = uint8_t(i);
    if (i == 5) { s.pre_flags |= 2u; s.tap_slot = 0; }
    if (i == m->loop_start - 1) s.post_flags |= 1u;
    out[n++] = s;
  }
  const int width = m->loop_end - m->loop_start;
  for (int p = 0; p < passes; ++p) {
    for (int i = m->loop_start; i < m->loop_end; ++i) {
      VisitStep s{};
      const int idx = i + p * width;
      s.layer = uint8_t(i);
      s.index = uint8_t(idx);
      s.messages = uint8_t(p != 0);
      s.cross_idx = uint8_t(i - m->loop_start);
      if (i == m->loop_start) { s.pre_flags |= 1u; s.reset_nblk = 1u; }
      if (idx == 23) { s.pre_flags |= 2u; s.tap_slot = 1; }
      if (idx == 41) { s.pre_flags |= 2u; s.tap_slot = 2; }
      if (i == m->loop_end - 1) s.post_flags |= 2u;
      out[n++] = s;
    }
  }
  for (int i = m->loop_end; i < m->num_layers; ++i) {
    VisitStep s{};
    s.layer = uint8_t(i);
    s.index = uint8_t(i + (m->loop_passes - 1) * width);
    out[n++] = s;
  }
  return n;
}

static inline MegaPlanDev *get_or_upload_mega_plan(
    const Box12ModelPlan *m, const Box12CachePlan *c, const Box12WorkspacePlan *w,
    int passes, gpuStream_t stream) {
  int dev_id = 0;
  if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= 16) return nullptr;
  VisitStep steps[48] = {};
  const int num_steps = build_visit_steps(m, passes, steps);
  if (num_steps <= 0 || num_steps > 48) return nullptr;

  uint64_t h = 14695981039346656037ull;
  h = fnv1a_bytes(m, sizeof(*m), h);
  h = fnv1a_bytes(c, sizeof(*c), h);
  h = fnv1a_bytes(w, sizeof(*w), h);
  h = fnv1a_bytes(&passes, sizeof(passes), h);

  static std::mutex mu;
  static constexpr size_t kMaxPlansPerDevice = 512;
  static std::deque<MegaPlanSlot> pool;
  static size_t dev_counts[16] = {};

  std::lock_guard<std::mutex> lock(mu);
  for (const auto &slot : pool) {
    if (slot.dev_id == dev_id && slot.hash == h &&
        slot.host_img.num_steps == num_steps &&
        std::memcmp(&slot.host_img.m, m, sizeof(*m)) == 0 &&
        std::memcmp(&slot.host_img.c, c, sizeof(*c)) == 0 &&
        std::memcmp(&slot.host_img.w, w, sizeof(*w)) == 0 &&
        std::memcmp(slot.host_img.steps, steps, sizeof(steps)) == 0) {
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

  MegaPlanDev *dev_ptr = nullptr;
  if (cudaMalloc(&dev_ptr, sizeof(MegaPlanDev)) != cudaSuccess) return nullptr;
  if (cudaMemsetAsync(&dev_ptr->bar_count, 0, 2 * sizeof(uint32_t), stream) != cudaSuccess) {
    cudaFree(dev_ptr);
    return nullptr;
  }

  MegaPlanSlot slot{};
  slot.host_img.m = *m;
  slot.host_img.c = *c;
  slot.host_img.w = *w;
  std::memcpy(slot.host_img.steps, steps, sizeof(steps));
  slot.host_img.num_steps = num_steps;
  slot.host_img.pad0 = 0;
  slot.hash = h;
  slot.dev = dev_ptr;
  slot.dev_id = dev_id;

  const size_t copy_bytes = offsetof(MegaPlanDev, bar_count);
  if (cudaMemcpyAsync(dev_ptr, &slot.host_img, copy_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    cudaFree(dev_ptr);
    return nullptr;
  }
  pool.push_back(slot);
  dev_counts[dev_id] += 1;
  return dev_ptr;
}

// Cooperative megakernel is opt-in (default OFF): conventional CUDA Graphs are 1.67x faster on SM120.
static inline bool mega_enabled_env() {
  const char *dis = std::getenv("SGLANG_TRELLIS_DISABLE_MEGAKERNEL");
  if (dis && dis[0] == '1') return false;
  const char *en = std::getenv("SGLANG_TRELLIS_ENABLE_MEGAKERNEL");
  return (en && en[0] == '1');
}

static inline int try_launch_s1_megakernel(
    const Box12ModelPlan *m, const Box12CachePlan *c, const Box12WorkspacePlan *w,
    int B, int passes, int return_all_logits, int tq_n_splits,
    uint64_t dspark_taps_ptr, int dspark_taps_stride_elems,
    gpuStream_t stream) {
  if (!mega_enabled_env()) return 1;
  if (B < 1 || B > 8) return 1;
  if (c->num_streams > 1) return 1;
  if (m->hidden_size != H || m->query_heads != 24 || m->num_layers != 24) return 1;
  if (m->sk_gu_b1 != 4 || m->sk_dn_b1 != 4 || m->sk_b5c_b1 != 8) return 1;
  if (SLIDING_SPLITS > w->part_bs_cap / B) return 1;
  if (tq_n_splits <= 0 || tq_n_splits > w->part_bs_cap / B) return 1;
  int n_boundaries = 0;
  for (int li = 0; li < 24; ++li) {
    const auto &l = m->layers[li];
    if (l.is_block_boundary) ++n_boundaries;
    if (l.wq_du.rows != 3072 || l.wk_dv.rows != 1024 || l.wv_dv.rows != 1024 ||
        l.wr_du.rows != 384 || l.gate_attn.rows != 3072 ||
        l.wo_ud.rows != H || l.wo_ud.cols != 3072) {
      return 1;
    }
  }
  if (n_boundaries > 5) return 1;
  for (int idx = 0; idx < 48; ++idx) {
    const int layer = (idx < m->loop_start) ? idx
        : (idx < m->loop_start + m->loop_passes * (m->loop_end - m->loop_start))
            ? (m->loop_start + ((idx - m->loop_start) % (m->loop_end - m->loop_start)))
            : (m->loop_end + (idx - m->loop_start - m->loop_passes * (m->loop_end - m->loop_start)));
    if (!m->layers[layer].is_sliding && !c->visits[idx].is_tq) return 1;
  }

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
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, box12_s1_megakernel, THREADS, 0) != cudaSuccess || bpsm <= 0) {
      cached_grid[dev].store(-1, std::memory_order_relaxed);
      return 1;
    }
    int ctas_per_sm = (bpsm >= 2) ? 2 : bpsm;
    num_ctas = sms * ctas_per_sm;
    if (num_ctas < 104) {
      cached_grid[dev].store(-1, std::memory_order_relaxed);
      return 1;
    }
    cached_grid[dev].store(num_ctas, std::memory_order_relaxed);
  }
  if (num_ctas < 4 + 12 * B + 1) return 1;

  MegaPlanDev *d_plan = get_or_upload_mega_plan(m, c, w, passes, stream);
  if (!d_plan) return 1;

  void *args[] = {
    &d_plan, &B, &return_all_logits, &tq_n_splits,
    &dspark_taps_ptr, &dspark_taps_stride_elems
  };
  cudaError_t err = cudaLaunchCooperativeKernel(
      reinterpret_cast<const void *>(box12_s1_megakernel),
      dim3(num_ctas), dim3(THREADS), args, 0, stream);
  if (err == cudaErrorCooperativeLaunchTooLarge) {
    (void)cudaGetLastError();
    cached_grid[dev].store(-1, std::memory_order_relaxed);
    return 1;
  }
  if (err != cudaSuccess) return -int(err);
  g_s1_mega_launches.fetch_add(1, std::memory_order_relaxed);
  return 0;
}

}  // namespace box12_mega
#endif  // !__HIP_PLATFORM_AMD__

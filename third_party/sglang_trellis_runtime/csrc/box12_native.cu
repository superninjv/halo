// SPDX-License-Identifier: Apache-2.0
// Dual-target CUDA + ROCm HIP C ABI entrypoints for sglang-trellis.
#include "box12_plan.cuh"
#include "box12_gemm.cuh"
#include "box12_trellis_mma.cuh"
#include "box12_b5c_mma.cuh"
#include "box12_glue_attn.cuh"
#include "box12_dspark.cuh"
#include "box12_unpack_tc.cuh"
#include "box12_megakernel.cuh"
#include "box12_dspark_mega.cuh"

extern "C" {

// ---- 1. Host Swizzlers ----
void box12_swizzle_b5c_wave32_cpu(
    const int8_t *numbers, const uint16_t *scales_f16,
    int rows, int cols, uint32_t *out_words, uint16_t *out_scales)
{
  swizzle_b5c_wave32_impl(numbers, scales_f16, rows, cols, out_words, out_scales);
}

void box12_swizzle_trellis_packed_cpu(
    const uint8_t *planes_flat, int eb, int rows, int cols, int bits, uint32_t *out_words)
{
  swizzle_trellis_packed_impl(planes_flat, eb, rows, cols, bits, out_words);
}

// ---- 2. Unpack-Once 5-bit b5c Linear (supports arbitrary B >= 1, BT<=4 spill-free, 4-warp coop for rows<=4096!) ----
int box12_b5c_linear_launch(
    const uint32_t *words, const __half *scales, const uint16_t *x_bf16,
    float *part_buf, uint16_t *out_bf16, float *out_f32,
    int B, int rows, int cols, int sk, float softcap_val, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  int rgs = (rows + 31) / 32;
  const bool use_coop4 = (rows <= 4096) && (sk <= 8);

  auto dispatch_b = [&](auto sk_tag) -> int {
    constexpr int SK = decltype(sk_tag)::value;
    int bz = (B + 3) / 4;
    if (use_coop4) {
      if (B == 1)      GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<SK, 1>), dim3(rgs, SK, 1),  dim3(128), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
      else if (B == 2) GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<SK, 2>), dim3(rgs, SK, 1),  dim3(128), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
      else if (B == 3) GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<SK, 3>), dim3(rgs, SK, 1),  dim3(128), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
      else             GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<SK, 4>), dim3(rgs, SK, bz), dim3(128), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
    } else {
      if (B == 1)      GPU_LAUNCH((b5c_gemm_splitk_kernel<SK, 1>), dim3(rgs, SK, 1),  dim3(32), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
      else if (B == 2) GPU_LAUNCH((b5c_gemm_splitk_kernel<SK, 2>), dim3(rgs, SK, 1),  dim3(32), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
      else if (B == 3) GPU_LAUNCH((b5c_gemm_splitk_kernel<SK, 3>), dim3(rgs, SK, 1),  dim3(32), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
      else if (B == 4) GPU_LAUNCH((b5c_gemm_splitk_kernel<SK, 4>), dim3(rgs, SK, 1),  dim3(32), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
      else if constexpr (SK == 1) {
        if (B == 5)      GPU_LAUNCH((b5c_gemm_splitk_kernel<1, 5>), dim3(rgs, 1, 1),           dim3(32), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
        else if (B == 6) GPU_LAUNCH((b5c_gemm_splitk_kernel<1, 6>), dim3(rgs, 1, 1),           dim3(32), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
        else if (B == 7) GPU_LAUNCH((b5c_gemm_splitk_kernel<1, 7>), dim3(rgs, 1, 1),           dim3(32), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
#if defined(BOX12_TURING_BATCH)
        else if (B == 8 || B == 16) {
          // Four warps let sm75 exceed the one-warp CTA residency limit.
          constexpr int warps = 4;
          const int tiles = B / 8;
          const int groups = warps / tiles;
          GPU_LAUNCH((b5c_gemm_splitk_kernel<1, 8, true>), dim3((rgs + groups - 1) / groups),
                     dim3(32, tiles, groups), 0, stream, words, scales, x_bf16, part_buf,
                     out_bf16, out_f32, B, rows, cols, softcap_val);
        }
#endif
        else             GPU_LAUNCH((b5c_gemm_splitk_kernel<1, 8>), dim3(rgs, 1, (B + 7) / 8), dim3(32), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
      } else {
        GPU_LAUNCH((b5c_gemm_splitk_kernel<SK, 4>), dim3(rgs, SK, bz), dim3(32), 0, stream, words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
      }
    }
    if constexpr (SK > 1) {
      int tot = B * rows;
      GPU_LAUNCH((reduce_splitk_b5c_kernel<SK>), dim3((tot + 255) / 256), dim3(256), 0, stream,
                 part_buf, out_bf16, out_f32, B, rows, softcap_val);
    }
    return 0;
  };

  if (sk == 1)      return dispatch_b(std::integral_constant<int, 1>{});
  else if (sk == 2) return dispatch_b(std::integral_constant<int, 2>{});
  else if (sk == 4) return dispatch_b(std::integral_constant<int, 4>{});
  else if (sk == 8) return dispatch_b(std::integral_constant<int, 8>{});
  return -2;
}

int box12_b5c_multi5_launch(
    const uint32_t *w0, const __half *s0, const uint16_t *x0, uint16_t *o0, int r0,
    const uint32_t *w1, const __half *s1, const uint16_t *x1, uint16_t *o1, int r1,
    const uint32_t *w2, const __half *s2, const uint16_t *x2, uint16_t *o2, int r2,
    const uint32_t *w3, const __half *s3, const uint16_t *x3, uint16_t *o3, int r3,
    const uint32_t *w4, const __half *s4, const uint16_t *x4, uint16_t *o4, int r4,
    int B, int cols, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  B5CMulti5Desc desc{};
  desc.count = 5;
  desc.cols = cols;
  int cur = 0;
  auto add = [&](int i, const uint32_t *w, const __half *s, const uint16_t *x, uint16_t *o, int r) {
    int rgs = (r + 31) / 32;
    desc.items[i] = {w, s, x, o, r, cur, cur + rgs};
    cur += rgs;
  };
  add(0, w0, s0, x0, o0, r0);
  add(1, w1, s1, x1, o1, r1);
  add(2, w2, s2, x2, o2, r2);
  add(3, w3, s3, x3, o3, r3);
  add(4, w4, s4, x4, o4, r4);
  desc.total_rgs = cur;

  int bz = (B + 3) / 4;
  if (B == 1)      GPU_LAUNCH((b5c_multi5_sk1_kernel<1>), dim3(cur, 1, 1),  dim3(128), 0, stream, desc, B);
  else if (B == 2) GPU_LAUNCH((b5c_multi5_sk1_kernel<2>), dim3(cur, 1, 1),  dim3(128), 0, stream, desc, B);
  else if (B == 3) GPU_LAUNCH((b5c_multi5_sk1_kernel<3>), dim3(cur, 1, 1),  dim3(128), 0, stream, desc, B);
#if defined(BOX12_TURING_BATCH)
  else if (B == 8 || B == 16) GPU_LAUNCH((b5c_multi5_sk1_kernel<8, true>), dim3(cur * (B / 8)), dim3(128), 0, stream, desc, B);
#endif
  else             GPU_LAUNCH((b5c_multi5_sk1_kernel<4>), dim3(cur, 1, bz), dim3(128), 0, stream, desc, B);
  return 0;
}

int box12_b5c_mma_linear_launch(
    const uint32_t *words, const __half *scales, const uint16_t *x_bf16,
    uint16_t *out_bf16, float *out_f32,
    int B, int rows, int cols, float softcap_val, void *stream_ptr)
{
#if defined(__HIP_PLATFORM_AMD__)
  return -10;
#else
  if (B < 1 || rows < 1 || cols < 32 || (cols & 31) != 0 || !words || !scales || !x_bf16 || (!out_bf16 && !out_f32))
    return -2;
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  const int m_tiles = (B + box12_b5c_mma::B5C_TILE_M - 1) / box12_b5c_mma::B5C_TILE_M;
  const int n_rgs = (rows + 31) / 32;
  GPU_LAUNCH((box12_b5c_mma::b5c_mma_linear_kernel<1>), dim3(m_tiles, n_rgs, 1),
             dim3(box12_b5c_mma::B5C_THREADS), 0, stream,
             words, scales, x_bf16, nullptr, out_bf16, out_f32, B, rows, cols, softcap_val);
  return 0;
#endif
}

int box12_b5c_mma_linear_sk4_launch(
    const uint32_t *words, const __half *scales, const uint16_t *x_bf16,
    float *part_buf, uint16_t *out_bf16, float *out_f32,
    int B, int rows, int cols, float softcap_val, void *stream_ptr)
{
#if defined(__HIP_PLATFORM_AMD__)
  return -10;
#else
  constexpr int SK = box12_b5c_mma::WO_SK;
  if (B < 1 || rows < 1 || cols < 32 * SK || (cols % (32 * SK)) != 0 ||
      !words || !scales || !x_bf16 || !part_buf || (!out_bf16 && !out_f32))
    return -2;
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  const int m_tiles = (B + box12_b5c_mma::B5C_TILE_M - 1) / box12_b5c_mma::B5C_TILE_M;
  const int n_rgs = (rows + 31) / 32;
  GPU_LAUNCH((box12_b5c_mma::b5c_mma_linear_kernel<SK>), dim3(m_tiles, n_rgs, SK),
             dim3(box12_b5c_mma::B5C_THREADS), 0, stream,
             words, scales, x_bf16, part_buf, out_bf16, out_f32, B, rows, cols, softcap_val);
  const int tot = B * rows;
  GPU_LAUNCH((reduce_splitk_b5c_kernel<SK>), dim3((tot + 255) / 256), dim3(256), 0, stream,
             part_buf, out_bf16, out_f32, B, rows, softcap_val);
  return 0;
#endif
}

// ---- 3. Multi-CTA GPU Router + Full Trellis MoE ----
int box12_router_topk8_launch(
    const uint16_t *x_bf16, const uint16_t *w_bf16, const float *bias_f32,
    float *scores_scratch, float *keys_scratch,
    int32_t *out_ids, float *out_rw, int B, int H, float route_scale, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(router_scores_kernel, dim3(128, B), dim3(32), 0, stream,
             x_bf16, w_bf16, bias_f32, scores_scratch, keys_scratch, H);
  GPU_LAUNCH(router_pick8_kernel, dim3(B), dim3(32), 0, stream,
             scores_scratch, keys_scratch, out_ids, out_rw, route_scale);
  return 0;
}

int box12_trellis_moe_part_launch(
    const TrellisExpertMeta *metas, const int32_t *expert_ids, const uint16_t *x_bf16,
    const __half *tbl2, const __half *tbl3, const __half *tbl4, const __half *tbl5,
    float *part_buf, uint16_t *out_bf16,
    int M, int rows, int cols, int sk, int x_div_k, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  auto run = [&](auto cols_tag, auto bt_tag, auto sk_tag) -> int {
    constexpr int C = decltype(cols_tag)::value;
    constexpr int BT = decltype(bt_tag)::value;
    constexpr int SK = decltype(sk_tag)::value;
    const int bx = (rows + BT - 1) / BT;
    size_t smem = size_t((C / SK) * sizeof(float)) + 16384;
    GPU_LAUNCH((trellis_moe_gemv_f16lds_kernel<C, BT, SK>), dim3(bx, M, SK), dim3(BT), smem, stream,
               metas, expert_ids, x_bf16, tbl2, tbl3, tbl4, tbl5, part_buf, out_bf16, rows, x_div_k);
    return 0;
  };

#if !defined(__HIP_PLATFORM_AMD__)
  // On 188-SM CUDA GPUs, BT=96 (3 warps/CTA -> 24*8*4=768 CTAs vs 576=3*188+12) reduces
  // S=1 wave-tail imbalance while staying inside 1 concurrent wave (5 CTAs/SM = 940 slots).
  constexpr int BT_SK4 = 96;
#else
  constexpr int BT_SK4 = 128;
#endif
  if (cols == 2304 && sk == 1)      return run(std::integral_constant<int, 2304>{}, std::integral_constant<int, 128>{}, std::integral_constant<int, 1>{});
  else if (cols == 2304 && sk == 2) return run(std::integral_constant<int, 2304>{}, std::integral_constant<int, 128>{}, std::integral_constant<int, 2>{});
  else if (cols == 2304 && sk == 4) return run(std::integral_constant<int, 2304>{}, std::integral_constant<int, BT_SK4>{}, std::integral_constant<int, 4>{});
  else if (cols == 1152 && sk == 1) return run(std::integral_constant<int, 1152>{}, std::integral_constant<int, 128>{}, std::integral_constant<int, 1>{});
  else if (cols == 1152 && sk == 2) return run(std::integral_constant<int, 1152>{}, std::integral_constant<int, 128>{}, std::integral_constant<int, 2>{});
  else if (cols == 1152 && sk == 4) return run(std::integral_constant<int, 1152>{}, std::integral_constant<int, BT_SK4>{}, std::integral_constant<int, 4>{});
  return -1;
}

static int box12_trellis_moe_dedup_full_impl(
    const TrellisExpertMeta *gu_metas, const TrellisExpertMeta *dn_metas,
    const int32_t *expert_ids, const float *route_w, const uint16_t *x_bf16,
    const __half *tbl2, const __half *tbl3, const __half *tbl4, const __half *tbl5,
    TrellisDedupPlan *plan_buf, float *part_gu, uint16_t *act_bf16, float *part_dn,
    uint16_t *out_bf16, int B, int sk_gu_b1, int sk_dn_b1, void *stream_ptr,
    bool skip_down_combine, float **out_dn_scratch, int *out_sk_dn)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  const int M = B * 8;
  constexpr int H = 2304;
  constexpr int INTER = 1152;
  const int bx = H / 128; // 18

  if (B == 1) {
    // Keep the transcendental work out of the VGPR-heavy Trellis loop, even at SK=1.
    int rc = box12_trellis_moe_part_launch(
        gu_metas, expert_ids, x_bf16, tbl2, tbl3, tbl4, tbl5,
        part_gu, nullptr, M, H, H, sk_gu_b1, 8, stream_ptr);
    if (rc != 0) return rc;
    int tot_act = M * INTER;
    if (sk_gu_b1 == 1)      GPU_LAUNCH((reduce_trellis_swiglu_kernel<1>), dim3((tot_act + 255) / 256), dim3(256), 0, stream, part_gu, act_bf16, M, INTER);
    else if (sk_gu_b1 == 2) GPU_LAUNCH((reduce_trellis_swiglu_kernel<2>), dim3((tot_act + 255) / 256), dim3(256), 0, stream, part_gu, act_bf16, M, INTER);
    else if (sk_gu_b1 == 4) GPU_LAUNCH((reduce_trellis_swiglu_kernel<4>), dim3((tot_act + 255) / 256), dim3(256), 0, stream, part_gu, act_bf16, M, INTER);
    else return -2;

    // part_gu is dead after SwiGLU and holds 4*M*H floats, allowing SK=4 for DN with zero extra VRAM.
    float *dn_scratch = (sk_dn_b1 > 2) ? part_gu : part_dn;
    rc = box12_trellis_moe_part_launch(
        dn_metas, expert_ids, act_bf16, tbl2, tbl3, tbl4, tbl5,
        dn_scratch, nullptr, M, H, INTER, sk_dn_b1, 1, stream_ptr);
    if (rc != 0) return rc;
    if (out_dn_scratch) *out_dn_scratch = dn_scratch;
    if (out_sk_dn) *out_sk_dn = sk_dn_b1;
    if (!skip_down_combine) {
      int tot_out = B * H;
      if (sk_dn_b1 == 1)      GPU_LAUNCH((reduce_trellis_down_combine_kernel<1>), dim3((tot_out + 255) / 256), dim3(256), 0, stream, dn_scratch, route_w, out_bf16, B, H);
      else if (sk_dn_b1 == 2) GPU_LAUNCH((reduce_trellis_down_combine_kernel<2>), dim3((tot_out + 255) / 256), dim3(256), 0, stream, dn_scratch, route_w, out_bf16, B, H);
      else if (sk_dn_b1 == 4) GPU_LAUNCH((reduce_trellis_down_combine_kernel<4>), dim3((tot_out + 255) / 256), dim3(256), 0, stream, dn_scratch, route_w, out_bf16, B, H);
      else return -3;
    }
    return 0;
  }

  // Batched B >= 2 (up to 128): GPU dedup planner + Split-K vectorized Trellis MoE!
  if (B > 128) return -4;
  GPU_LAUNCH(trellis_plan_dedup_kernel, dim3(1), dim3(128), 0, stream, expert_ids, M, plan_buf);
  const int max_u = (M < 128) ? M : 128;

  // Keep Split-K identical across B=1..8 (full DSpark verify range) for bit-exact B=1 vs B>1 parity!
  const int sk_gu = (B <= 8) ? sk_gu_b1 : 1;
  const int sk_dn = (B <= 8) ? sk_dn_b1 : 1;

  const size_t smem_tbl = 16384; // ONLY s_tbl in LDS (<= 16 KB -> 3-4 WGs/CU)!
  int tot_act = M * INTER;
  if (sk_gu == 4) {
    GPU_LAUNCH((trellis_moe_dedup_batch_kernel<H, false, 4>), dim3(bx, max_u, 4), dim3(128), smem_tbl, stream,
               gu_metas, plan_buf, x_bf16, tbl2, tbl3, tbl4, tbl5, part_gu, M, H);
    GPU_LAUNCH((reduce_trellis_swiglu_kernel<4>), dim3((tot_act + 255) / 256), dim3(256), 0, stream, part_gu, act_bf16, M, INTER);
  } else if (sk_gu == 2) {
    GPU_LAUNCH((trellis_moe_dedup_batch_kernel<H, false, 2>), dim3(bx, max_u, 2), dim3(128), smem_tbl, stream,
               gu_metas, plan_buf, x_bf16, tbl2, tbl3, tbl4, tbl5, part_gu, M, H);
    GPU_LAUNCH((reduce_trellis_swiglu_kernel<2>), dim3((tot_act + 255) / 256), dim3(256), 0, stream, part_gu, act_bf16, M, INTER);
  } else {
    GPU_LAUNCH((trellis_moe_dedup_batch_kernel<H, false, 1>), dim3(bx, max_u, 1), dim3(128), smem_tbl, stream,
               gu_metas, plan_buf, x_bf16, tbl2, tbl3, tbl4, tbl5, part_gu, M, H);
    GPU_LAUNCH((reduce_trellis_swiglu_kernel<1>), dim3((tot_act + 255) / 256), dim3(256), 0, stream, part_gu, act_bf16, M, INTER);
  }

  float *dn_scratch = (sk_dn > 2) ? part_gu : part_dn;
  if (sk_dn == 4) {
    GPU_LAUNCH((trellis_moe_dedup_batch_kernel<INTER, true, 4>), dim3(bx, max_u, 4), dim3(128), smem_tbl, stream,
               dn_metas, plan_buf, act_bf16, tbl2, tbl3, tbl4, tbl5, dn_scratch, M, H);
  } else if (sk_dn == 2) {
    GPU_LAUNCH((trellis_moe_dedup_batch_kernel<INTER, true, 2>), dim3(bx, max_u, 2), dim3(128), smem_tbl, stream,
               dn_metas, plan_buf, act_bf16, tbl2, tbl3, tbl4, tbl5, dn_scratch, M, H);
  } else {
    GPU_LAUNCH((trellis_moe_dedup_batch_kernel<INTER, true, 1>), dim3(bx, max_u, 1), dim3(128), smem_tbl, stream,
               dn_metas, plan_buf, act_bf16, tbl2, tbl3, tbl4, tbl5, dn_scratch, M, H);
  }
  if (out_dn_scratch) *out_dn_scratch = dn_scratch;
  if (out_sk_dn) *out_sk_dn = sk_dn;
  if (!skip_down_combine) {
    int tot_out = B * H;
    if (sk_dn == 4)      GPU_LAUNCH((reduce_trellis_down_combine_kernel<4>), dim3((tot_out + 255) / 256), dim3(256), 0, stream, dn_scratch, route_w, out_bf16, B, H);
    else if (sk_dn == 2) GPU_LAUNCH((reduce_trellis_down_combine_kernel<2>), dim3((tot_out + 255) / 256), dim3(256), 0, stream, dn_scratch, route_w, out_bf16, B, H);
    else                 GPU_LAUNCH((reduce_trellis_down_combine_kernel<1>), dim3((tot_out + 255) / 256), dim3(256), 0, stream, dn_scratch, route_w, out_bf16, B, H);
  }
  return 0;
}

int box12_trellis_moe_dedup_full_launch(
    const TrellisExpertMeta *gu_metas, const TrellisExpertMeta *dn_metas,
    const int32_t *expert_ids, const float *route_w, const uint16_t *x_bf16,
    const __half *tbl2, const __half *tbl3, const __half *tbl4, const __half *tbl5,
    TrellisDedupPlan *plan_buf, float *part_gu, uint16_t *act_bf16, float *part_dn,
    uint16_t *out_bf16, int B, int sk_gu_b1, int sk_dn_b1, void *stream_ptr)
{
  return box12_trellis_moe_dedup_full_impl(
      gu_metas, dn_metas, expert_ids, route_w, x_bf16, tbl2, tbl3, tbl4, tbl5,
      plan_buf, part_gu, act_bf16, part_dn, out_bf16, B, sk_gu_b1, sk_dn_b1, stream_ptr,
      false, nullptr, nullptr);
}

int box12_trellis_moe_mma_launch(
    const TrellisExpertMeta *gu_metas, const TrellisExpertMeta *dn_metas,
    const int32_t *expert_ids, const float *route_w, const uint16_t *x_bf16,
    const __half *tbl2, const __half *tbl3, const __half *tbl4, const __half *tbl5,
    TrellisDedupPlan *plan_buf, uint16_t *act_bf16, float *part_dn,
    uint16_t *out_bf16, int B, int stage, void *stream_ptr)
{
  return box12_trellis_moe_mma_launch_impl(
      gu_metas, dn_metas, expert_ids, route_w, x_bf16,
      tbl2, tbl3, tbl4, tbl5, plan_buf, act_bf16, part_dn, out_bf16,
      B, stage, reinterpret_cast<gpuStream_t>(stream_ptr));
}

int box12_trellis_moe_mma_variant_launch(
    const TrellisExpertMeta *gu_metas, const TrellisExpertMeta *dn_metas,
    const int32_t *expert_ids, const float *route_w, const uint16_t *x_bf16,
    const __half *tbl2, const __half *tbl3, const __half *tbl4, const __half *tbl5,
    TrellisDedupPlan *plan_buf, uint16_t *act_bf16, float *part_dn,
    uint16_t *out_bf16, int B, int stage, int variant, void *stream_ptr)
{
  return box12_trellis_moe_mma_launch_impl(
      gu_metas, dn_metas, expert_ids, route_w, x_bf16,
      tbl2, tbl3, tbl4, tbl5, plan_buf, act_bf16, part_dn, out_bf16,
      B, stage, reinterpret_cast<gpuStream_t>(stream_ptr), false, variant);
}

int box12_trellis_swiglu_reduce_launch(
    const float *part_gu, uint16_t *act_bf16, int M, int inter, int sk, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  int tot = M * inter;
  if (sk == 1)      GPU_LAUNCH((reduce_trellis_swiglu_kernel<1>), dim3((tot + 255) / 256), dim3(256), 0, stream, part_gu, act_bf16, M, inter);
  else if (sk == 2) GPU_LAUNCH((reduce_trellis_swiglu_kernel<2>), dim3((tot + 255) / 256), dim3(256), 0, stream, part_gu, act_bf16, M, inter);
  else if (sk == 4) GPU_LAUNCH((reduce_trellis_swiglu_kernel<4>), dim3((tot + 255) / 256), dim3(256), 0, stream, part_gu, act_bf16, M, inter);
  else return -1;
  return 0;
}

int box12_trellis_down_combine_launch(
    const float *part_dn, const float *rw, uint16_t *out_bf16, int B, int H, int sk, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  int tot = B * H;
  if (sk == 1)      GPU_LAUNCH((reduce_trellis_down_combine_kernel<1>), dim3((tot + 255) / 256), dim3(256), 0, stream, part_dn, rw, out_bf16, B, H);
  else if (sk == 2) GPU_LAUNCH((reduce_trellis_down_combine_kernel<2>), dim3((tot + 255) / 256), dim3(256), 0, stream, part_dn, rw, out_bf16, B, H);
  else if (sk == 4) GPU_LAUNCH((reduce_trellis_down_combine_kernel<4>), dim3((tot + 255) / 256), dim3(256), 0, stream, part_dn, rw, out_bf16, B, H);
  else return -1;
  return 0;
}

// ---- 4. Fused Glue Launchers ----
int box12_rmsnorm_launch(
    const void *x_ptr, int in_f32, const uint16_t *w_bf16, uint16_t *out_bf16,
    int B, int H, float eps, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  if (in_f32) GPU_LAUNCH((rmsnorm_kernel<true>),  dim3(B), dim3(256), 0, stream, x_ptr, w_bf16, out_bf16, H, eps);
  else        GPU_LAUNCH((rmsnorm_kernel<false>), dim3(B), dim3(256), 0, stream, x_ptr, w_bf16, out_bf16, H, eps);
  return 0;
}

int box12_depth_mix_launch(
    const uint16_t *p0, const uint16_t *p1, const uint16_t *p2, const uint16_t *p3,
    const uint16_t *p4, const uint16_t *p5, const uint16_t *p6, const uint16_t *p7,
    int num_bf16_srcs, const float *last_f32,
    const float *queries, int Q,
    const uint16_t *norm_w0, const uint16_t *norm_w1, const uint16_t *norm_w2,
    float *out_f32, uint16_t *out_bf16,
    int B, int H, float eps, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  PtrList8 lst;
  lst.p[0] = p0; lst.p[1] = p1; lst.p[2] = p2; lst.p[3] = p3;
  lst.p[4] = p4; lst.p[5] = p5; lst.p[6] = p6; lst.p[7] = p7;
  lst.count = num_bf16_srcs;
  if (Q == 1)      GPU_LAUNCH((depth_mix_kernel<1>), dim3(B), dim3(288), 0, stream, lst, last_f32, queries, norm_w0, norm_w1, norm_w2, out_f32, out_bf16, B, H, eps);
  else if (Q == 3) GPU_LAUNCH((depth_mix_kernel<3>), dim3(B), dim3(288), 0, stream, lst, last_f32, queries, norm_w0, norm_w1, norm_w2, out_f32, out_bf16, B, H, eps);
  else if (Q == 4) GPU_LAUNCH((depth_mix_kernel<4>), dim3(B), dim3(288), 0, stream, lst, last_f32, queries, norm_w0, norm_w1, norm_w2, out_f32, out_bf16, B, H, eps);
  else return -1;
  return 0;
}

int box12_message_gate_launch(
    const float *x_f32, const float *msg_f32,
    const uint16_t *w_dn, const uint16_t *w_fg, const uint16_t *w_gg,
    uint16_t *cat_scratch, uint16_t *lr_scratch,
    float *out_f32, const uint16_t *out_norm_w, uint16_t *out_bf16,
    int B, int H, float eps, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(mg_norm_cat_kernel, dim3(B), dim3(288), 0, stream, x_f32, msg_f32, cat_scratch, H, eps);
  if (B >= 16) {
    GPU_LAUNCH((mg_down_kernel<16>), dim3(64, (B + 15) / 16), dim3(128), 0, stream, cat_scratch, w_dn, lr_scratch, B, 2 * H);
  } else if (B >= 4) {
    GPU_LAUNCH((mg_down_kernel<4>), dim3(64, (B + 3) / 4), dim3(128), 0, stream, cat_scratch, w_dn, lr_scratch, B, 2 * H);
  } else {
    GPU_LAUNCH((mg_down_kernel<1>), dim3(64, B), dim3(128), 0, stream, cat_scratch, w_dn, lr_scratch, B, 2 * H);
  }
  if (B >= 8) {
    GPU_LAUNCH((mg_apply_kernel<8>), dim3((H + 31) / 32, (B + 7) / 8), dim3(128), 0, stream, lr_scratch, w_fg, w_gg, x_f32, msg_f32, out_f32, B, H);
  } else {
    GPU_LAUNCH((mg_apply_kernel<1>), dim3((H + 31) / 32, B), dim3(128), 0, stream, lr_scratch, w_fg, w_gg, x_f32, msg_f32, out_f32, B, H);
  }
  if (out_norm_w != nullptr && out_bf16 != nullptr) {
    GPU_LAUNCH((rmsnorm_kernel<true>), dim3(B), dim3(256), 0, stream, out_f32, out_norm_w, out_bf16, H, eps);
  }
  return 0;
}

int box12_mg_norm_cat_launch(
    const float *x_f32, const float *msg_f32, uint16_t *cat_scratch,
    int B, int H, float eps, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(mg_norm_cat_kernel, dim3(B), dim3(288), 0, stream, x_f32, msg_f32, cat_scratch, H, eps);
  return 0;
}

int box12_mg_apply_norm_launch(
    const uint16_t *lr_scratch, const uint16_t *w_fg, const uint16_t *w_gg,
    const float *x_f32, const float *msg_f32, float *out_f32,
    const uint16_t *out_norm_w, uint16_t *out_bf16,
    int B, int H, float eps, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  if (B >= 8) {
    GPU_LAUNCH((mg_apply_kernel<8>), dim3((H + 31) / 32, (B + 7) / 8), dim3(128), 0, stream,
               lr_scratch, w_fg, w_gg, x_f32, msg_f32, out_f32, B, H);
  } else {
    GPU_LAUNCH((mg_apply_kernel<1>), dim3((H + 31) / 32, B), dim3(128), 0, stream,
               lr_scratch, w_fg, w_gg, x_f32, msg_f32, out_f32, B, H);
  }
  if (out_norm_w != nullptr && out_bf16 != nullptr) {
    GPU_LAUNCH((rmsnorm_kernel<true>), dim3(B), dim3(256), 0, stream, out_f32, out_norm_w, out_bf16, H, eps);
  }
  return 0;
}

static int launch_short_conv4_fused_res(
    const uint16_t *x_bf16, const float *weight_f32, float *hist_f32,
    uint16_t *hidden_bf16, float *res_f32, uint16_t *block_save_bf16,
    float *capture_ctx, int B, int H, int res_mode, int num_streams, const int32_t *slot_ids, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  if (res_mode == 1)      GPU_LAUNCH((short_conv4_fused_res_kernel<1>), dim3((H + 255) / 256, num_streams), dim3(256), 0, stream, x_bf16, weight_f32, hist_f32, hidden_bf16, res_f32, block_save_bf16, capture_ctx, B, H, slot_ids);
  else if (res_mode == 2) GPU_LAUNCH((short_conv4_fused_res_kernel<2>), dim3((H + 255) / 256, num_streams), dim3(256), 0, stream, x_bf16, weight_f32, hist_f32, hidden_bf16, res_f32, block_save_bf16, capture_ctx, B, H, slot_ids);
  else if (res_mode == 3) GPU_LAUNCH((short_conv4_fused_res_kernel<3>), dim3((H + 255) / 256, num_streams), dim3(256), 0, stream, x_bf16, weight_f32, hist_f32, hidden_bf16, res_f32, block_save_bf16, capture_ctx, B, H, slot_ids);
  else return -1;
  return 0;
}

int box12_short_conv4_fused_res_launch(
    const uint16_t *x_bf16, const float *weight_f32, float *hist_f32,
    uint16_t *hidden_bf16, float *res_f32, uint16_t *block_save_bf16,
    float *capture_ctx, int B, int H, int res_mode, void *stream_ptr)
{
  return launch_short_conv4_fused_res(x_bf16, weight_f32, hist_f32, hidden_bf16, res_f32, block_save_bf16,
      capture_ctx, B, H, res_mode, 1, nullptr, stream_ptr);
}

int box12_short_conv4_fused_res_ms_launch(
    const uint16_t *x_bf16, const float *weight_f32, float *hist_f32,
    uint16_t *hidden_bf16, float *res_f32, uint16_t *block_save_bf16,
    float *capture_ctx, int B, int H, int res_mode, int num_streams, const int32_t *slot_ids, void *stream_ptr)
{
  return launch_short_conv4_fused_res(x_bf16, weight_f32, hist_f32, hidden_bf16, res_f32, block_save_bf16,
      capture_ctx, B, H, res_mode, num_streams, slot_ids, stream_ptr);
}

int box12_small_linear_bf16_launch(
    const uint16_t *x_bf16, const uint16_t *w_bf16, uint16_t *out_bf16,
    int B, int R, int K, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  if (B >= 16) {
    GPU_LAUNCH((small_linear_bf16_kernel<16>), dim3(R, (B + 15) / 16), dim3(128), 0, stream, x_bf16, w_bf16, out_bf16, B, R, K);
  } else if (B >= 4) {
    GPU_LAUNCH((small_linear_bf16_kernel<4>), dim3(R, (B + 3) / 4), dim3(128), 0, stream, x_bf16, w_bf16, out_bf16, B, R, K);
  } else {
    GPU_LAUNCH((small_linear_bf16_kernel<1>), dim3(R, B), dim3(128), 0, stream, x_bf16, w_bf16, out_bf16, B, R, K);
  }
  return 0;
}

int box12_rel_bias_proj_launch(
    const uint16_t *rel_bf16, const uint16_t *proj_bf16, uint16_t *out_bf16,
    int B, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  const int total_rows = B * 24;
  if (B >= 8) {
    GPU_LAUNCH((rel_bias_proj_kernel<4>), dim3((total_rows + 3) / 4), dim3(128), 0, stream, rel_bf16, proj_bf16, out_bf16, total_rows);
  } else {
    GPU_LAUNCH((rel_bias_proj_kernel<1>), dim3(total_rows), dim3(128), 0, stream, rel_bf16, proj_bf16, out_bf16, total_rows);
  }
  return 0;
}

int box12_q_rel_prep_launch(
    uint16_t *q_bf16, const uint16_t *q_scale,
    uint16_t *rel_bf16, const uint16_t *rel_scale,
    const int32_t *positions, int B,
    float q_clip, float rel_clip, int is_global, float log_floor, float log_alpha, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(q_rel_prep_kernel, dim3(B, 24), dim3(128), 0, stream,
             q_bf16, q_scale, rel_bf16, rel_scale, positions, q_clip, rel_clip, is_global, log_floor, log_alpha);
  return 0;
}

static int launch_sliding_kv_conv_prep_write(
    const uint16_t *k_in, const uint16_t *v_in,
    const float *k_w, const float *v_w,
    float *k_hist, float *v_hist,
    uint16_t *k_ring, uint16_t *v_ring,
    const int32_t *positions, float *cap_k, float *cap_v,
    int B, int ring_cap, float k_clip, float rms_eps, int num_streams, const int32_t *slot_ids, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(sliding_kv_conv_prep_write_kernel, dim3(8, num_streams), dim3(128), 0, stream,
             k_in, v_in, k_w, v_w, k_hist, v_hist, k_ring, v_ring, positions, cap_k, cap_v, B, ring_cap, k_clip, rms_eps, slot_ids);
  return 0;
}

int box12_sliding_kv_conv_prep_write_launch(
    const uint16_t *k_in, const uint16_t *v_in,
    const float *k_w, const float *v_w,
    float *k_hist, float *v_hist,
    uint16_t *k_ring, uint16_t *v_ring,
    const int32_t *positions, float *cap_k, float *cap_v,
    int B, int ring_cap, float k_clip, float rms_eps, void *stream_ptr)
{
  return launch_sliding_kv_conv_prep_write(k_in, v_in, k_w, v_w, k_hist, v_hist, k_ring, v_ring, positions,
      cap_k, cap_v, B, ring_cap, k_clip, rms_eps, 1, nullptr, stream_ptr);
}

int box12_sliding_kv_conv_prep_write_ms_launch(
    const uint16_t *k_in, const uint16_t *v_in,
    const float *k_w, const float *v_w,
    float *k_hist, float *v_hist,
    uint16_t *k_ring, uint16_t *v_ring,
    const int32_t *positions, float *cap_k, float *cap_v,
    int B, int ring_cap, float k_clip, float rms_eps, int num_streams, const int32_t *slot_ids, void *stream_ptr)
{
  return launch_sliding_kv_conv_prep_write(k_in, v_in, k_w, v_w, k_hist, v_hist, k_ring, v_ring, positions,
      cap_k, cap_v, B, ring_cap, k_clip, rms_eps, num_streams, slot_ids, stream_ptr);
}

static int launch_sliding_kv_conv_prep_write_int8(
    const uint16_t *k_in, const uint16_t *v_in,
    const float *k_w, const float *v_w,
    float *k_hist, float *v_hist,
    int8_t *k_ring_i8, int8_t *v_ring_i8, uint32_t *kv_scales,
    const int32_t *positions, float *cap_k, float *cap_v,
    int B, int ring_cap, float k_clip, float rms_eps, int num_streams, const int32_t *slot_ids, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(sliding_kv_conv_prep_write_int8_kernel, dim3(8, num_streams), dim3(128), 0, stream,
             k_in, v_in, k_w, v_w, k_hist, v_hist, k_ring_i8, v_ring_i8, kv_scales,
             positions, cap_k, cap_v, B, ring_cap, k_clip, rms_eps, slot_ids);
  return 0;
}

int box12_sliding_kv_conv_prep_write_int8_ms_launch(
    const uint16_t *k_in, const uint16_t *v_in,
    const float *k_w, const float *v_w,
    float *k_hist, float *v_hist,
    int8_t *k_ring_i8, int8_t *v_ring_i8, uint32_t *kv_scales,
    const int32_t *positions, float *cap_k, float *cap_v,
    int B, int ring_cap, float k_clip, float rms_eps, int num_streams, const int32_t *slot_ids, void *stream_ptr)
{
  return launch_sliding_kv_conv_prep_write_int8(k_in, v_in, k_w, v_w, k_hist, v_hist, k_ring_i8, v_ring_i8, kv_scales,
      positions, cap_k, cap_v, B, ring_cap, k_clip, rms_eps, num_streams, slot_ids, stream_ptr);
}

int box12_short_conv4_launch(
    const uint16_t *x_bf16, const float *weight_f32, float *hist_f32,
    uint16_t *out_bf16, float *capture_ctx, int B, int C, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(short_conv4_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
             x_bf16, weight_f32, hist_f32, out_bf16, capture_ctx, B, C);
  return 0;
}

static int launch_dynamic_conv4(
    const uint16_t *x_bf16, const uint16_t *dyn_bf16, const uint16_t *static_w,
    float *hist_f32, uint16_t *out_bf16, float *capture_ctx, int B, int C, int num_streams, const int32_t *slot_ids, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(dynamic_conv4_kernel, dim3((C + 255) / 256, num_streams), dim3(256), 0, stream,
             x_bf16, dyn_bf16, static_w, hist_f32, out_bf16, capture_ctx, B, C, slot_ids);
  return 0;
}

int box12_dynamic_conv4_launch(
    const uint16_t *x_bf16, const uint16_t *dyn_bf16, const uint16_t *static_w,
    float *hist_f32, uint16_t *out_bf16, float *capture_ctx, int B, int C, void *stream_ptr)
{
  return launch_dynamic_conv4(x_bf16, dyn_bf16, static_w, hist_f32, out_bf16, capture_ctx, B, C, 1,
      nullptr, stream_ptr);
}

int box12_dynamic_conv4_ms_launch(
    const uint16_t *x_bf16, const uint16_t *dyn_bf16, const uint16_t *static_w,
    float *hist_f32, uint16_t *out_bf16, float *capture_ctx, int B, int C, int num_streams, const int32_t *slot_ids, void *stream_ptr)
{
  return launch_dynamic_conv4(x_bf16, dyn_bf16, static_w, hist_f32, out_bf16, capture_ctx, B, C, num_streams,
      slot_ids, stream_ptr);
}

int box12_q_prep_launch(
    uint16_t *q_bf16, const uint16_t *q_scale, const int32_t *positions,
    int B, float clip_thresh, int is_global, float log_floor, float log_alpha, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(q_l2clip_scale_kernel, dim3(B, 24), dim3(128), 0, stream,
             q_bf16, q_scale, positions, clip_thresh, is_global, log_floor, log_alpha);
  return 0;
}

int box12_rel_prep_launch(
    uint16_t *rel_bf16, const uint16_t *rel_scale, const int32_t *positions,
    int B, float clip_thresh, int is_global, float log_floor, float log_alpha, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(rel_l2clip_scale_kernel, dim3(B, 24), dim3(32), 0, stream,
             rel_bf16, rel_scale, positions, clip_thresh, is_global, log_floor, log_alpha);
  return 0;
}

static int launch_kv_prep_write(
    uint16_t *k_bf16, uint16_t *v_bf16, uint16_t *k_ring, uint16_t *v_ring,
    const int32_t *positions, int B, int ring_cap, float k_clip, float rms_eps, size_t kv_stream_stride, const int32_t *slot_ids, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(kv_prep_write_kernel, dim3(B, 8), dim3(128), 0, stream,
             k_bf16, v_bf16, k_ring, v_ring, positions, ring_cap, k_clip, rms_eps, kv_stream_stride, slot_ids);
  return 0;
}

int box12_kv_prep_write_launch(
    uint16_t *k_bf16, uint16_t *v_bf16, uint16_t *k_ring, uint16_t *v_ring,
    const int32_t *positions, int B, int ring_cap, float k_clip, float rms_eps, void *stream_ptr)
{
  return launch_kv_prep_write(k_bf16, v_bf16, k_ring, v_ring, positions, B, ring_cap, k_clip, rms_eps, 0,
      nullptr, stream_ptr);
}

int box12_kv_prep_write_ms_launch(
    uint16_t *k_bf16, uint16_t *v_bf16, uint16_t *k_ring, uint16_t *v_ring,
    const int32_t *positions, int B, int ring_cap, float k_clip, float rms_eps,
    size_t kv_stream_stride, const int32_t *slot_ids, void *stream_ptr)
{
  return launch_kv_prep_write(k_bf16, v_bf16, k_ring, v_ring, positions, B, ring_cap, k_clip, rms_eps,
      kv_stream_stride, slot_ids, stream_ptr);
}

// ---- 5. Direct Sliding-Ring & Native Wave32 TQ Global Attention Launchers ----
static int launch_sliding_attn(
    const uint16_t *q_bf16, const uint16_t *k_ring, const uint16_t *v_ring,
    const uint16_t *rel_bias, const uint16_t *sinks, const uint16_t *gate,
    const int32_t *positions,
    float *part_m, float *part_l, float *part_o, uint16_t *out_bf16,
    int B, int ring_cap, int window_size, int num_splits, size_t kv_stream_stride, const int32_t *slot_ids, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  if (num_splits <= 1) {
    GPU_LAUNCH((sliding_attn_split_gqa3_kernel<true>), dim3(B, 8, 1), dim3(128), 0, stream,
               q_bf16, k_ring, v_ring, rel_bias, sinks, gate, positions,
               part_m, part_l, part_o, out_bf16, ring_cap, window_size, 1, kv_stream_stride, slot_ids);
    return 0;
  }
  GPU_LAUNCH((sliding_attn_split_gqa3_kernel<false>), dim3(B, 8, num_splits), dim3(128), 0, stream,
             q_bf16, k_ring, v_ring, rel_bias, sinks, gate, positions,
             part_m, part_l, part_o, out_bf16, ring_cap, window_size, num_splits, kv_stream_stride, slot_ids);
  GPU_LAUNCH((attn_combine_sink_gate_kernel<>), dim3(B, 24), dim3(128), 0, stream,
             part_m, part_l, part_o, sinks, gate, nullptr, out_bf16, num_splits);
  return 0;
}

int box12_sliding_attn_launch(
    const uint16_t *q_bf16, const uint16_t *k_ring, const uint16_t *v_ring,
    const uint16_t *rel_bias, const uint16_t *sinks, const uint16_t *gate,
    const int32_t *positions,
    float *part_m, float *part_l, float *part_o, uint16_t *out_bf16,
    int B, int ring_cap, int window_size, int num_splits, void *stream_ptr)
{
  return launch_sliding_attn(q_bf16, k_ring, v_ring, rel_bias, sinks, gate, positions, part_m, part_l, part_o,
      out_bf16, B, ring_cap, window_size, num_splits, 0, nullptr, stream_ptr);
}

int box12_sliding_attn_ms_launch(
    const uint16_t *q_bf16, const uint16_t *k_ring, const uint16_t *v_ring,
    const uint16_t *rel_bias, const uint16_t *sinks, const uint16_t *gate,
    const int32_t *positions,
    float *part_m, float *part_l, float *part_o, uint16_t *out_bf16,
    int B, int ring_cap, int window_size, int num_splits, size_t kv_stream_stride, const int32_t *slot_ids, void *stream_ptr)
{
  return launch_sliding_attn(q_bf16, k_ring, v_ring, rel_bias, sinks, gate, positions, part_m, part_l, part_o,
      out_bf16, B, ring_cap, window_size, num_splits, kv_stream_stride, slot_ids, stream_ptr);
}

static int launch_sliding_attn_int8(
    const uint16_t *q_bf16, const int8_t *k_ring_i8, const int8_t *v_ring_i8, const uint32_t *kv_scales,
    const uint16_t *rel_bias, const uint16_t *sinks, const uint16_t *gate,
    const int32_t *positions,
    float *part_m, float *part_l, float *part_o, uint16_t *out_bf16,
    int B, int ring_cap, int window_size, int num_splits, size_t kv_stream_stride, const int32_t *slot_ids, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  if (num_splits <= 1) {
    GPU_LAUNCH((sliding_attn_split_gqa3_int8_kernel<true>), dim3(B, 8, 1), dim3(128), 0, stream,
               q_bf16, k_ring_i8, v_ring_i8, kv_scales, rel_bias, sinks, gate, positions,
               part_m, part_l, part_o, out_bf16, ring_cap, window_size, 1, kv_stream_stride, slot_ids);
    return 0;
  }
  GPU_LAUNCH((sliding_attn_split_gqa3_int8_kernel<false>), dim3(B, 8, num_splits), dim3(128), 0, stream,
             q_bf16, k_ring_i8, v_ring_i8, kv_scales, rel_bias, sinks, gate, positions,
             part_m, part_l, part_o, out_bf16, ring_cap, window_size, num_splits, kv_stream_stride, slot_ids);
  GPU_LAUNCH((attn_combine_sink_gate_kernel<>), dim3(B, 24), dim3(128), 0, stream,
             part_m, part_l, part_o, sinks, gate, nullptr, out_bf16, num_splits);
  return 0;
}

int box12_sliding_attn_int8_ms_launch(
    const uint16_t *q_bf16, const int8_t *k_ring_i8, const int8_t *v_ring_i8, const uint32_t *kv_scales,
    const uint16_t *rel_bias, const uint16_t *sinks, const uint16_t *gate,
    const int32_t *positions,
    float *part_m, float *part_l, float *part_o, uint16_t *out_bf16,
    int B, int ring_cap, int window_size, int num_splits, size_t kv_stream_stride, const int32_t *slot_ids, void *stream_ptr)
{
  return launch_sliding_attn_int8(q_bf16, k_ring_i8, v_ring_i8, kv_scales, rel_bias, sinks, gate, positions,
      part_m, part_l, part_o, out_bf16, B, ring_cap, window_size, num_splits, kv_stream_stride, slot_ids, stream_ptr);
}

static int launch_tq_store_paged(
    const uint16_t *k_bf16, const uint16_t *v_bf16, const int32_t *positions,
    const int32_t *page_table, const float *signs,
    uint32_t *k_pages, uint32_t *v_pages, uint16_t *pk_k_rot, uint16_t *pk_v_rot,
    int B, int page_size, int page_table_stride, size_t pk_stride, const int32_t *slot_ids, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(tq_store_kv_paged_wave32_kernel, dim3(B, 8), dim3(32), 0, stream,
             k_bf16, v_bf16, positions, page_table, signs, k_pages, v_pages, pk_k_rot, pk_v_rot, page_size, page_table_stride, pk_stride, slot_ids);
  return 0;
}

int box12_tq_store_paged_launch(
    const uint16_t *k_bf16, const uint16_t *v_bf16, const int32_t *positions,
    const int32_t *page_table, const float *signs,
    uint32_t *k_pages, uint32_t *v_pages, uint16_t *pk_k_rot, uint16_t *pk_v_rot,
    int B, int page_size, void *stream_ptr)
{
  return launch_tq_store_paged(k_bf16, v_bf16, positions, page_table, signs, k_pages, v_pages, pk_k_rot,
      pk_v_rot, B, page_size, 0, 0, nullptr, stream_ptr);
}

int box12_tq_store_paged_ms_launch(
    const uint16_t *k_bf16, const uint16_t *v_bf16, const int32_t *positions,
    const int32_t *page_table, const float *signs,
    uint32_t *k_pages, uint32_t *v_pages, uint16_t *pk_k_rot, uint16_t *pk_v_rot,
    int B, int page_size, int page_table_stride, size_t pk_stride, const int32_t *slot_ids, void *stream_ptr)
{
  return launch_tq_store_paged(k_bf16, v_bf16, positions, page_table, signs, k_pages, v_pages, pk_k_rot,
      pk_v_rot, B, page_size, page_table_stride, pk_stride, slot_ids, stream_ptr);
}

static int launch_tq_paged_decode(
    const uint16_t *q_bf16, const uint32_t *k_pages, const uint32_t *v_pages,
    const int32_t *page_table, const float *signs,
    const uint16_t *pk_k_rot, const uint16_t *pk_v_rot,
    const uint16_t *rel_bias, const uint16_t *sinks, const uint16_t *gate,
    const int32_t *positions, const int32_t *seq_lens,
    float *part_m, float *part_l, float *part_o, uint16_t *out_bf16,
    int B, int page_size, int num_splits, int page_table_stride, size_t pk_stride, const int32_t *slot_ids, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  constexpr int SINGLE_HEAD_GRID_LIMIT = 4;
  if (num_splits <= 1 && B > 8) {
    // High-batch (B > 8) single-split fast path: fuse inverse-RHT + sink + gate directly and skip part_o HBM!
    // Keep B <= 8 on attn_combine_sink_gate_kernel so 5+3 == 8 remains bit-exact across 1-page prompts.
    GPU_LAUNCH((tq_paged_decode_split_gqa3_kernel<3, true>), dim3(B, 8, 1), dim3(128), 0, stream,
               q_bf16, k_pages, v_pages, page_table, signs, pk_k_rot, pk_v_rot,
               rel_bias, sinks, gate, positions, seq_lens, part_m, part_l, part_o, out_bf16,
               page_size, 1, page_table_stride, pk_stride, slot_ids);
    return 0;
  }
  auto run = [&](auto group_tag) {
    constexpr int GROUP = decltype(group_tag)::value;
    GPU_LAUNCH((tq_paged_decode_split_gqa3_kernel<GROUP, false>), dim3(B, 24 / GROUP, num_splits), dim3(128), 0, stream,
               q_bf16, k_pages, v_pages, page_table, signs, pk_k_rot, pk_v_rot,
               rel_bias, nullptr, nullptr, positions, seq_lens, part_m, part_l, part_o, nullptr,
               page_size, num_splits, page_table_stride, pk_stride, slot_ids);
  };
  if (B * num_splits <= SINGLE_HEAD_GRID_LIMIT) run(std::integral_constant<int, 1>{});
  else run(std::integral_constant<int, 3>{});
  auto combine = [&](auto split_tag) {
    constexpr int SPLITS = decltype(split_tag)::value;
    GPU_LAUNCH((attn_combine_sink_gate_kernel<SPLITS>), dim3(B, 24), dim3(128), 0, stream,
               part_m, part_l, part_o, sinks, gate, signs, out_bf16, num_splits);
  };
  if (num_splits == 32) combine(std::integral_constant<int, 32>{});
  else if (num_splits == 4) combine(std::integral_constant<int, 4>{});
  else combine(std::integral_constant<int, 0>{});
  return 0;
}

int box12_tq_paged_decode_launch(
    const uint16_t *q_bf16, const uint32_t *k_pages, const uint32_t *v_pages,
    const int32_t *page_table, const float *signs,
    const uint16_t *pk_k_rot, const uint16_t *pk_v_rot,
    const uint16_t *rel_bias, const uint16_t *sinks, const uint16_t *gate,
    const int32_t *positions, const int32_t *seq_lens,
    float *part_m, float *part_l, float *part_o, uint16_t *out_bf16,
    int B, int page_size, int num_splits, void *stream_ptr)
{
  return launch_tq_paged_decode(q_bf16, k_pages, v_pages, page_table, signs, pk_k_rot, pk_v_rot, rel_bias,
      sinks, gate, positions, seq_lens, part_m, part_l, part_o, out_bf16, B, page_size, num_splits, 0, 0,
      nullptr, stream_ptr);
}

int box12_tq_paged_decode_ms_launch(
    const uint16_t *q_bf16, const uint32_t *k_pages, const uint32_t *v_pages,
    const int32_t *page_table, const float *signs,
    const uint16_t *pk_k_rot, const uint16_t *pk_v_rot,
    const uint16_t *rel_bias, const uint16_t *sinks, const uint16_t *gate,
    const int32_t *positions, const int32_t *seq_lens,
    float *part_m, float *part_l, float *part_o, uint16_t *out_bf16,
    int B, int page_size, int num_splits, int page_table_stride, size_t pk_stride, const int32_t *slot_ids, void *stream_ptr)
{
  return launch_tq_paged_decode(q_bf16, k_pages, v_pages, page_table, signs, pk_k_rot, pk_v_rot, rel_bias,
      sinks, gate, positions, seq_lens, part_m, part_l, part_o, out_bf16, B, page_size, num_splits,
      page_table_stride, pk_stride, slot_ids, stream_ptr);
}

// ---- 5b. Tensor-Core Unpack Launchers (Trellis active BF16/FP8 + b5c BF16) ----
int box12_trellis_unpack_active_launch(
    const TrellisExpertMeta *metas, const int32_t *active_expert_ids,
    const __half *tbl2, const __half *tbl3, const __half *tbl4, const __half *tbl5,
    void *out_ptr, float *out_scales,
    int n_active, int rows, int cols, int out_fp8, void *stream_ptr)
{
  if (n_active <= 0) return 0;
  if (!metas || !active_expert_ids || !out_ptr || rows <= 0 || cols <= 0 || (cols & 31) != 0) return -1;
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  const int bx = (rows + 127) / 128;
  const size_t smem = 16384;
  if (out_fp8) {
    GPU_LAUNCH((trellis_unpack_active_kernel<true>), dim3(bx, n_active), dim3(128), smem, stream,
               metas, active_expert_ids, tbl2, tbl3, tbl4, tbl5, out_ptr, out_scales, n_active, rows, cols);
  } else {
    GPU_LAUNCH((trellis_unpack_active_kernel<false>), dim3(bx, n_active), dim3(128), smem, stream,
               metas, active_expert_ids, tbl2, tbl3, tbl4, tbl5, out_ptr, out_scales, n_active, rows, cols);
  }
  return int(gpuGetLastError());
}

int box12_b5c_unpack_bf16_launch(
    const uint32_t *words, const __half *scales, uint16_t *out_bf16,
    int row_start, int row_count, int cols, void *stream_ptr)
{
  if (row_count <= 0) return 0;
  if (!words || !scales || !out_bf16 || row_start < 0 || (row_start & 31) != 0 || cols <= 0 || (cols & 31) != 0) {
    return -1;
  }
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  const int bx = (row_count + 127) / 128;
  // One CTA per 128 rows *and* per K tile; keep even small projections parallel.
  GPU_LAUNCH(b5c_unpack_bf16_kernel, dim3(bx, cols / 32), dim3(128), 0, stream,
             words, scales, out_bf16, row_start, row_count, cols);
  return int(gpuGetLastError());
}

// ---- 6. Dual-Target Native DSpark 3-Layer MTP Launchers ----
int box12_dspark_mix_rmsnorm_launch(
    const float *taps, float a0, float a1, float a2, float a3,
    const uint16_t *w_bf16, float *out, int P, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(dspark_mix_rmsnorm_kernel, dim3(P), dim3(256), 0, stream, taps, a0, a1, a2, a3, w_bf16, out);
  return 0;
}

int box12_dspark_build_embeds_launch(
    const uint16_t *anchor_emb, const uint16_t *embed_norm_w, const uint16_t *mask_embed,
    float *out_x, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(dspark_build_block_embeds_kernel, dim3(DSPARK_BLOCK), dim3(256), 0, stream,
             anchor_emb, embed_norm_w, mask_embed, out_x);
  return 0;
}

int box12_dspark_add_rmsnorm_launch(
    const float *x, float *res, const uint16_t *w_bf16, float *h_out, int add_res, int M, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  if (add_res) GPU_LAUNCH((dspark_add_rmsnorm_kernel<true>),  dim3(M), dim3(256), 0, stream, x, res, w_bf16, h_out);
  else         GPU_LAUNCH((dspark_add_rmsnorm_kernel<false>), dim3(M), dim3(256), 0, stream, x, res, w_bf16, h_out);
  return 0;
}

int box12_dspark_bf16_gemm_launch(
    const uint16_t *w, const float *x, float *y, int M, int N, int K, void *stream_ptr)
{
  // Each lane reads one uint4 of BF16 and two float4s. There is no scalar tail.
  if (!w || !x || !y || N <= 0 || K <= 0 || K % 8 != 0 ||
      reinterpret_cast<uintptr_t>(w) % alignof(uint4) ||
      reinterpret_cast<uintptr_t>(x) % alignof(float4)) return -2;
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  switch (M) {
    case 1: GPU_LAUNCH((dspark_bf16_gemm_m_kernel<1>), dim3(N), dim3(128), 0, stream, w, x, y, N, K); break;
    case 2: GPU_LAUNCH((dspark_bf16_gemm_m_kernel<2>), dim3(N), dim3(128), 0, stream, w, x, y, N, K); break;
    case 3: GPU_LAUNCH((dspark_bf16_gemm_m_kernel<3>), dim3(N), dim3(128), 0, stream, w, x, y, N, K); break;
    case 4: GPU_LAUNCH((dspark_bf16_gemm_m_kernel<4>), dim3(N), dim3(128), 0, stream, w, x, y, N, K); break;
    case 5: GPU_LAUNCH((dspark_bf16_gemm_m_kernel<5>), dim3(N), dim3(128), 0, stream, w, x, y, N, K); break;
    case 6: GPU_LAUNCH((dspark_bf16_gemm_m_kernel<6>), dim3(N), dim3(128), 0, stream, w, x, y, N, K); break;
    case 7: GPU_LAUNCH((dspark_bf16_gemm_m_kernel<7>), dim3(N), dim3(128), 0, stream, w, x, y, N, K); break;
    case 8: GPU_LAUNCH((dspark_bf16_gemm_m_kernel<8>), dim3(N), dim3(128), 0, stream, w, x, y, N, K); break;
    default: return -1;
  }
  return 0;
}

int box12_dspark_silu_mul_launch(const float *gu, float *act, int M, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(dspark_silu_mul_kernel, dim3((DSPARK_INTER + 255) / 256, M), dim3(256), 0, stream, gu, act);
  return 0;
}

int box12_dspark_ctx_kv_write_launch(
    const float *kv_in, const uint16_t *k_norm_w, const int32_t *start_pos_ptr,
    uint16_t *k_data, uint16_t *v_data, int P, int cap, int is_local, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  if (is_local) GPU_LAUNCH((dspark_ctx_kv_write_kernel<true>),  dim3(2 * DSPARK_KV_HEADS, P), dim3(DSPARK_HEAD_DIM), 0, stream, kv_in, k_norm_w, start_pos_ptr, k_data, v_data, cap);
  else          GPU_LAUNCH((dspark_ctx_kv_write_kernel<false>), dim3(2 * DSPARK_KV_HEADS, P), dim3(DSPARK_HEAD_DIM), 0, stream, kv_in, k_norm_w, start_pos_ptr, k_data, v_data, cap);
  return 0;
}

int box12_dspark_block_qk_norm_rope_launch(
    float *qkv, const uint16_t *q_norm_w, const uint16_t *k_norm_w, const int32_t *anchor_pos_ptr, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(dspark_block_qk_norm_rope_kernel, dim3(DSPARK_Q_HEADS + DSPARK_KV_HEADS, DSPARK_BLOCK), dim3(DSPARK_HEAD_DIM), 0, stream,
             qkv, q_norm_w, k_norm_w, anchor_pos_ptr);
  return 0;
}

int box12_dspark_attn_launch(
    const float *qkv, const uint16_t *kc, const uint16_t *vc, const int32_t *anchor_pos_ptr,
    float *attn_out, int cap, int is_local, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  if (is_local) GPU_LAUNCH((dspark_dflare_attn_gqa3_kernel<true>),  dim3(DSPARK_KV_HEADS, DSPARK_BLOCK), dim3(128), 0, stream, qkv, kc, vc, anchor_pos_ptr, attn_out, cap);
  else          GPU_LAUNCH((dspark_dflare_attn_gqa3_kernel<false>), dim3(DSPARK_KV_HEADS, DSPARK_BLOCK), dim3(128), 0, stream, qkv, kc, vc, anchor_pos_ptr, attn_out, cap);
  return 0;
}

int box12_dspark_conv_rollback_launch(
    const uint64_t *dst_ptrs, const uint64_t *src_ptrs, const int32_t *widths,
    int n_hists, int committed, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(dspark_conv_rollback_kernel, dim3(n_hists, 3), dim3(256), 0, stream,
             dst_ptrs, src_ptrs, widths, committed);
  return 0;
}

int box12_dspark_markov_ctx_proj_launch(
    const uint16_t *w_hf, const uint16_t *bias, const float *draft_h, const float *f_rnn,
    int K, float *ctx_proj, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(dspark_markov_ctx_proj_kernel, dim3(3 * DSPARK_RANK), dim3(128), 0, stream,
             w_hf, bias, draft_h, f_rnn, K, ctx_proj);
  return 0;
}

int box12_dspark_add_hidden_bias_bf16_launch(
    const float *draft_h, const uint16_t *hidden_out_b, uint16_t *h_base_bf16, int K, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(dspark_add_hidden_bias_bf16_kernel, dim3(K), dim3(256), 0, stream, draft_h, hidden_out_b, h_base_bf16);
  return 0;
}

int box12_dspark_markov_step_argmax_launch(
    const uint16_t *w_sp, const uint16_t *markov_w1, const float *ctx_s,
    int32_t *prev_tok_dev, float *rnn_state, float *rnn_latent,
    const uint32_t *fold_words, const __half *fold_scales, const float *base_logits_s,
    float *block_vals, int32_t *block_ids, int32_t *draft_out_slot,
    int vocab, void *stream_ptr)
{
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  GPU_LAUNCH(dspark_markov_rnn_step_kernel, dim3(1), dim3(DSPARK_RANK), 0, stream,
             w_sp, markov_w1, ctx_s, prev_tok_dev, rnn_state, rnn_latent);
  const int n_blocks = (vocab + 127) / 128;
  GPU_LAUNCH(dspark_folded_markov_argmax_kernel, dim3(n_blocks), dim3(128), 0, stream,
             fold_words, fold_scales, base_logits_s, rnn_latent, block_vals, block_ids, vocab);
  GPU_LAUNCH(dspark_reduce_argmax_kernel, dim3(1), dim3(256), 0, stream,
             block_vals, block_ids, n_blocks, prev_tok_dev, draft_out_slot);
  return 0;
}

} // extern "C"

// ---- 7. Single-call eager execution. All launches and copies use the caller's stream. ----
__global__ void bf16_to_f32_copy_kernel(const uint16_t *src, float *dst, int H, int stride) {
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h < H) dst[blockIdx.y * stride + h] = bf16_to_f32_u16(src[blockIdx.y * H + h]);
}

__global__ void box12_positions_kernel(int32_t *pos, int32_t *len, int start, int B) {
  const int i = threadIdx.x;
  if (i < B) {
    pos[i] = start + i;
    len[i] = start + i + 1;
  }
}

extern "C" int box12_positions_launch(const Box12WorkspacePlan *w, int start, int B, uint64_t stream_u64) {
  if (!w || B < 1 || B > 128 || B > w->max_batch) return -1;
  GPU_LAUNCH(box12_positions_kernel, dim3(1), dim3(128), 0, reinterpret_cast<gpuStream_t>(stream_u64),
             w->pos_i32, w->seq_len_i32, start, B);
  return int(gpuGetLastError());
}

extern "C" int box12_bf16_to_f32_tap_launch(
    const uint16_t *src, float *dst, int B, int H, int stride_elems, void *stream_ptr) {
  if (B < 1 || H < 1) return -1;
  GPU_LAUNCH(bf16_to_f32_copy_kernel, dim3((H + 255) / 256, B), dim3(256), 0,
             reinterpret_cast<gpuStream_t>(stream_ptr), src, dst, H, stride_elems);
  return int(gpuGetLastError());
}

// Positive codes are runtime errors, negative codes are invalid launch parameters.
#define BOX12_TRY(call) do { const int status = int(call); if (status) return status; } while (0)

static int box12_forward_48_visits_impl(
    const Box12ModelPlan *m, const Box12CachePlan *c, const Box12WorkspacePlan *w,
    int B, int passes, int return_all_logits, int tq_n_splits,
    uint64_t dspark_taps_ptr, int dspark_taps_stride_elems,
    uint64_t probe_hidden_ptr, uint64_t probe_att_ptr,
    uint64_t probe_router_ptr, uint64_t probe_exp_ids_ptr, uint64_t probe_route_w_ptr,
    int use_mma, uint64_t stream_u64) {
  if (!m || !c || !w || B < 1 || B > 128 || B > w->max_batch || passes < 0 || passes > m->loop_passes ||
      tq_n_splits < 1 || tq_n_splits > w->part_bs_cap / B) return -1;
#if defined(__HIP_PLATFORM_AMD__)
  if (use_mma) return -10;
#endif
  const auto stream = reinterpret_cast<gpuStream_t>(stream_u64);
  const int H = m->hidden_size, stride = B * H;
  const float eps = m->rms_norm_epsilon;
  const auto pos = w->pos_i32;
  const bool multi_stream = c->num_streams > 1;
  if (multi_stream) {
    if (B != c->num_streams || c->max_pages_per_stream < 1) return -2;
    for (const auto &v : c->visits)
      if (v.cap_keys || v.cap_values || v.cap_attn_out || v.cap_exp_out) return -3;
  }
#if !defined(__HIP_PLATFORM_AMD__)
  if (!multi_stream && B <= 8 && !probe_hidden_ptr && !probe_att_ptr &&
      !probe_router_ptr && !probe_exp_ids_ptr && !probe_route_w_ptr) {
    const int mega_rc = box12_mega::try_launch_s1_megakernel(
        m, c, w, B, passes, return_all_logits, tq_n_splits,
        dspark_taps_ptr, dspark_taps_stride_elems, stream);
    if (mega_rc <= 0) return mega_rc;
  }
#endif
  const int page_table_stride = multi_stream ? c->max_pages_per_stream : 0;
  const size_t pk_stride = multi_stream ? 8 * 1024 : 0;
  // Sub-allocate 3-controller MessageGate scratch out of w->part_gu (strictly dead before MoE).
  // All 4 regions + wo_part_sk8 (at +16*B*H floats) are 100% disjoint inside w->part_gu (32*B*H floats).
  const size_t mg3_cat_bytes = (size_t(3) * B * 2 * H * sizeof(uint16_t) + 255u) & ~size_t(255u);
#if !defined(__HIP_PLATFORM_AMD__)
  constexpr int kMgDownSk = box12_b5c_mma::MG_DOWN_SK;
#else
  constexpr int kMgDownSk = 1;
#endif
  const size_t mg3_part_lr_bytes = (size_t(3) * kMgDownSk * B * 64 * sizeof(float) + 255u) & ~size_t(255u);
  const size_t mg3_lr_bf16_bytes = (size_t(3) * B * 64 * sizeof(uint16_t) + 255u) & ~size_t(255u);
  uint8_t *const mg3_raw = reinterpret_cast<uint8_t *>(w->part_gu);
  uint16_t *const mg3_cat = reinterpret_cast<uint16_t *>(mg3_raw);
  float *const mg3_part_lr = reinterpret_cast<float *>(mg3_raw + mg3_cat_bytes);
  uint16_t *const mg3_lr  = reinterpret_cast<uint16_t *>(mg3_raw + mg3_cat_bytes + mg3_part_lr_bytes);
  float *const mg3_out    = reinterpret_cast<float *>(mg3_raw + mg3_cat_bytes + mg3_part_lr_bytes + mg3_lr_bf16_bytes);
  float *const wo_part_sk8 = w->part_gu + size_t(B) * 16 * H;
  auto copy = [&](uint16_t *dst, const uint16_t *src) {
    return gpuMemcpyAsync(dst, src, stride * sizeof(uint16_t), gpuMemcpyDeviceToDevice, stream);
  };
  auto tap = [&](int slot, const uint16_t *src) {
    if (!dspark_taps_ptr) return;
    auto dst = reinterpret_cast<float *>(dspark_taps_ptr) + slot * H;
    GPU_LAUNCH(bf16_to_f32_copy_kernel, dim3((H + 255) / 256, B), dim3(256), 0, stream,
               src, dst, H, dspark_taps_stride_elems);
  };
  // Block buffers are filled in order. Only the prefix length changes across passes.
  auto make_list = [](uint16_t *const *blocks, int count, const uint16_t *hidden) {
    PtrList8 lst{};
    for (int i = 0; i < count; ++i) lst.p[i] = blocks[i];
    if (hidden) lst.p[count++] = hidden;
    lst.count = count;
    return lst;
  };
  auto mix = [&](uint16_t *const *blocks, int count, const uint16_t *hidden, const float *res,
                 const float *queries, int Q, float *out, uint16_t *normed,
                 const uint16_t *nw0 = nullptr, const uint16_t *nw1 = nullptr, const uint16_t *nw2 = nullptr) {
    const uint16_t *p[8] = {};
    if (count + int(hidden != nullptr) > 8) return -5;
    for (int i = 0; i < count; ++i) p[i] = blocks[i];
    if (hidden) p[count++] = hidden;
    return box12_depth_mix_launch(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], count,
        res, queries, Q, nw0, nw1, nw2, out, normed, B, H, eps, stream);
  };

  int nblocks = 0;
  int prev = 0;
  auto visit = [&](int layer, int index, bool messages, const float *cross_q4) -> int {
    const auto &l = m->layers[layer];
    const auto &v = c->visits[index];
    const bool sl = l.is_sliding;
    const bool tq = !sl && v.is_tq;
    auto norm = w->normed_bf16;
    auto gate_batch = [&](const MG3Ptrs &mg, bool skip_norm_cat = false) -> int {
      if (!skip_norm_cat) {
        GPU_LAUNCH(mg_norm_cat_batched3_kernel, dim3(B, mg.count), dim3(288), 0, stream, mg, mg3_cat, B, H, eps);
      }
#if !defined(__HIP_PLATFORM_AMD__)
      if (use_mma && B > 8) {
        box12_b5c_mma::MGBatch3Desc d{};
        d.count = mg.count;
        for (int ci = 0; ci < mg.count; ++ci) {
          d.w_dn[ci] = mg.w_dn[ci]; d.w_fg[ci] = mg.w_fg[ci]; d.w_gg[ci] = mg.w_gg[ci];
          d.x_f32[ci] = mg.x_f32[ci]; d.msg_f32[ci] = mg.msg_f32[ci];
          d.norm_w[ci] = mg.norm_w[ci]; d.out_bf16[ci] = mg.out_bf16[ci];
        }
        constexpr int SK_MG = box12_b5c_mma::MG_DOWN_SK;
        const int dn_m_tiles = (B + box12_b5c_mma::GLUE_TILE_M - 1) / box12_b5c_mma::GLUE_TILE_M;
        const int ap_m_tiles = (B + box12_b5c_mma::APPLY_TILE_M - 1) / box12_b5c_mma::APPLY_TILE_M;
        const int ap_n_tiles = (H + box12_b5c_mma::APPLY_TILE_N - 1) / box12_b5c_mma::APPLY_TILE_N;
        GPU_LAUNCH((box12_b5c_mma::bf16_mg_down_mma_sk_kernel<SK_MG>),
                   dim3(dn_m_tiles, SK_MG, mg.count), dim3(box12_b5c_mma::GLUE_THREADS), 0, stream,
                   d, mg3_cat, mg3_part_lr, B, 2 * H);
        GPU_LAUNCH((box12_b5c_mma::bf16_mg_reduce_lr_kernel<SK_MG>),
                   dim3(B, mg.count), dim3(64), 0, stream,
                   mg3_part_lr, mg3_lr, B, mg.count);
        GPU_LAUNCH(box12_b5c_mma::bf16_mg_apply_mma_kernel,
                   dim3(ap_m_tiles, ap_n_tiles, mg.count), dim3(box12_b5c_mma::GLUE_THREADS), 0, stream,
                   d, mg3_lr, mg3_out, B, H);
      } else
#endif
      {
        if (B >= 16) {
          GPU_LAUNCH((mg_down_batched3_kernel<16>), dim3(64, (B + 15) / 16, mg.count), dim3(128), 0, stream, mg, mg3_cat, mg3_lr, B, 2 * H);
        } else if (B >= 4) {
          GPU_LAUNCH((mg_down_batched3_kernel<4>), dim3(64, (B + 3) / 4, mg.count), dim3(128), 0, stream, mg, mg3_cat, mg3_lr, B, 2 * H);
        } else {
          GPU_LAUNCH((mg_down_batched3_kernel<1>), dim3(64, B, mg.count), dim3(128), 0, stream, mg, mg3_cat, mg3_lr, B, 2 * H);
        }
        if (B >= 8) {
          GPU_LAUNCH((mg_apply_batched3_kernel<8>), dim3((H + 31) / 32, (B + 7) / 8, mg.count), dim3(128), 0, stream, mg, mg3_lr, mg3_out, B, H);
        } else {
          GPU_LAUNCH((mg_apply_batched3_kernel<1>), dim3((H + 31) / 32, B, mg.count), dim3(128), 0, stream, mg, mg3_lr, mg3_out, B, H);
        }
      }
      GPU_LAUNCH(rmsnorm_batched3_kernel, dim3(B, mg.count), dim3(288), 0, stream, mg, mg3_out, B, H, eps);
      return 0;
    };
    if (layer == 0) {
      BOX12_TRY(box12_rmsnorm_launch(w->hidden, 0, l.attn_norm, norm, B, H, eps, stream));
    } else {
      const uint16_t *nw[] = {sl ? l.attn_norm : l.q_input_norm, l.k_input_norm, l.v_input_norm};
      const auto query = m->attn_queries[layer - 1];
      if (messages) {
        // Fused 3->1 launch: cross-pass depth_mix<4> + curr depth_mix<1|3> + mg_norm_cat_batched3!
        PtrList8 prev_lst = make_list(w->prev_blocks, prev, w->prev_hidden);
        PtrList8 curr_lst = make_list(w->blocks, nblocks, w->hidden);
        if (sl) {
          GPU_LAUNCH((depth_mix_cross4_curr_mg_norm_cat_kernel<1>), dim3(B), dim3(288), 0, stream,
                     prev_lst, cross_q4, curr_lst, query, w->msgs_f32, w->dm_f32, mg3_cat, B, H, eps);
        } else {
          GPU_LAUNCH((depth_mix_cross4_curr_mg_norm_cat_kernel<3>), dim3(B), dim3(288), 0, stream,
                     prev_lst, cross_q4, curr_lst, query, w->msgs_f32, w->dm_f32, mg3_cat, B, H, eps);
        }
        MG3Ptrs mg{};
        mg.count = 3;
        for (int i = 0; i < 3; ++i) {
          const int src = sl ? 0 : i;
          mg.x_f32[i] = w->dm_f32 + src * stride;
          mg.msg_f32[i] = w->msgs_f32 + i * stride;
          mg.w_dn[i] = l.controllers[i][0];
          mg.w_fg[i] = l.controllers[i][1];
          mg.w_gg[i] = l.controllers[i][2];
          mg.norm_w[i] = nw[src];
          mg.out_bf16[i] = norm + i * stride;
        }
        BOX12_TRY(gate_batch(mg, /*skip_norm_cat=*/true));
      } else {
        BOX12_TRY(mix(w->blocks, nblocks, w->hidden, nullptr, query, sl ? 1 : 3, nullptr, norm,
                      nw[0], nw[1], nw[2]));
      }
    }
    const bool separate = messages || (!sl && layer != 0);
    const auto ki = separate ? norm + stride : norm;
    const auto vi = separate ? norm + 2 * stride : norm;
    {
      B5CMulti5Desc desc{};
      desc.count = 5;
      desc.cols = H;
      int cur = 0;
      auto add = [&](int i, const uint32_t *words, const __half *scales, const uint16_t *x, uint16_t *o, int r) {
        int rgs = (r + 31) / 32;
        desc.items[i] = {words, scales, x, o, r, cur, cur + rgs};
        cur += rgs;
      };
      add(0, l.wq_du.words, l.wq_du.scales, norm, w->q_buf, l.wq_du.rows);
      add(1, l.wk_dv.words, l.wk_dv.scales, ki,   w->k_buf, l.wk_dv.rows);
      add(2, l.wv_dv.words, l.wv_dv.scales, vi,   w->v_buf, l.wv_dv.rows);
      add(3, l.wr_du.words, l.wr_du.scales, norm, w->rel_buf, l.wr_du.rows);
      add(4, l.gate_attn.words, l.gate_attn.scales, norm, w->gate_buf, l.gate_attn.rows);
      desc.total_rgs = cur;
#if !defined(__HIP_PLATFORM_AMD__)
      if (use_mma && B > 8) {
        const int m_tiles = (B + box12_b5c_mma::B5C_TILE_M - 1) / box12_b5c_mma::B5C_TILE_M;
        GPU_LAUNCH(box12_b5c_mma::b5c_mma_multi5_kernel, dim3(m_tiles, cur),
                   dim3(box12_b5c_mma::B5C_THREADS), 0, stream, desc, B);
      } else if (B <= 8) {
        // 1-warp Split-K=8 (268*8 = 2,144 CTAs at B=1 = 11.4 warps/SM on 188 SMs;
        // fits in w->part_gu: 8*8576*4*B = 274,432*B <= 294,912*B; fixed across B=1..8!).
        const int bz = (B + 3) / 4;
        const size_t tot = size_t(B) * size_t(cur) * 32;
        if (size_t(cur) * 32 * 8 <= size_t(8) * 4 * H) {
          if (B == 1)      GPU_LAUNCH((b5c_multi5_sk_warp_kernel<1, 8>), dim3(cur, 8, 1),  dim3(32), 0, stream, desc, w->part_gu, B);
          else if (B == 2) GPU_LAUNCH((b5c_multi5_sk_warp_kernel<2, 8>), dim3(cur, 8, 1),  dim3(32), 0, stream, desc, w->part_gu, B);
          else if (B == 3) GPU_LAUNCH((b5c_multi5_sk_warp_kernel<3, 8>), dim3(cur, 8, 1),  dim3(32), 0, stream, desc, w->part_gu, B);
          else             GPU_LAUNCH((b5c_multi5_sk_warp_kernel<4, 8>), dim3(cur, 8, bz), dim3(32), 0, stream, desc, w->part_gu, B);
          GPU_LAUNCH((reduce_b5c_multi5_sk_kernel<8>), dim3((tot + 255) / 256), dim3(256), 0, stream, desc, w->part_gu, B);
        } else {
          if (B == 1)      GPU_LAUNCH((b5c_multi5_sk_warp_kernel<1, 4>), dim3(cur, 4, 1),  dim3(32), 0, stream, desc, w->part_gu, B);
          else if (B == 2) GPU_LAUNCH((b5c_multi5_sk_warp_kernel<2, 4>), dim3(cur, 4, 1),  dim3(32), 0, stream, desc, w->part_gu, B);
          else if (B == 3) GPU_LAUNCH((b5c_multi5_sk_warp_kernel<3, 4>), dim3(cur, 4, 1),  dim3(32), 0, stream, desc, w->part_gu, B);
          else             GPU_LAUNCH((b5c_multi5_sk_warp_kernel<4, 4>), dim3(cur, 4, bz), dim3(32), 0, stream, desc, w->part_gu, B);
          GPU_LAUNCH((reduce_b5c_multi5_sk_kernel<4>), dim3((tot + 255) / 256), dim3(256), 0, stream, desc, w->part_gu, B);
        }
      } else
#endif
      {
        BOX12_TRY(box12_b5c_multi5_launch(
            l.wq_du.words, l.wq_du.scales, norm, w->q_buf, l.wq_du.rows,
            l.wk_dv.words, l.wk_dv.scales, ki, w->k_buf, l.wk_dv.rows,
            l.wv_dv.words, l.wv_dv.scales, vi, w->v_buf, l.wv_dv.rows,
            l.wr_du.words, l.wr_du.scales, norm, w->rel_buf, l.wr_du.rows,
            l.gate_attn.words, l.gate_attn.scales, norm, w->gate_buf, l.gate_attn.rows, B, H, stream));
      }
    }
    if (sl) {
      // Single fused launch for q_rel_prep + rel_bias_proj + sliding_kv_conv_prep_write + attn_sink_proj!
      const int kv_streams = (c->num_streams > 1) ? c->num_streams : 1;
      auto launch_post = [&](auto int8_tag, auto tr_tag, auto tb_tag) {
        constexpr bool I8 = decltype(int8_tag)::value;
        constexpr int TR = decltype(tr_tag)::value;
        constexpr int TB = decltype(tb_tag)::value;
        const int n_qr = (B * 24 + TR - 1) / TR;
        const int n_kv = 8 * kv_streams;
        const int n_sk = 24 * ((B + TB - 1) / TB);
        void *k_dst = I8 ? static_cast<void *>(v.k_i8) : static_cast<void *>(v.k_bf16);
        void *v_dst = I8 ? static_cast<void *>(v.v_i8) : static_cast<void *>(v.v_bf16);
        GPU_LAUNCH((post_qkv_sliding_prep_kernel<I8, TR, TB>), dim3(n_qr + n_kv + n_sk), dim3(128), 0, stream,
                   w->q_buf, l.q_l2_clip_scale, w->rel_buf, l.rel_l2_clip_scale, l.rel_logits_proj, w->bias_tbl,
                   norm, l.attn_sink_proj, w->sinks, w->k_buf, w->v_buf, l.k_sconv_weight, l.v_sconv_weight,
                   v.conv_keys, v.conv_values, k_dst, v_dst, v.kv_scales, pos, v.cap_keys, v.cap_values,
                   B, H, c->ring_cap, c->num_streams, m->query_key_clip, m->relative_clip, eps, c->slot_indices);
      };
      if (v.is_int8_sliding) {
        if (B > 8) launch_post(std::true_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{});
        else       launch_post(std::true_type{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
      } else {
        if (B > 8) launch_post(std::false_type{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 16>{});
        else       launch_post(std::false_type{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
      }
    } else {
      BOX12_TRY(box12_q_rel_prep_launch(w->q_buf, l.q_l2_clip_scale, w->rel_buf, l.rel_l2_clip_scale,
          pos, B, m->query_key_clip, m->relative_clip, 1, m->log_scaling_floor, m->log_scaling_alpha, stream));
      BOX12_TRY(box12_small_linear_bf16_launch(ki, l.k_sconv_weight_proj, w->k_dyn, B, 32, H, stream));
      BOX12_TRY(box12_small_linear_bf16_launch(vi, l.v_sconv_weight_proj, w->v_dyn, B, 32, H, stream));
      BOX12_TRY(launch_dynamic_conv4(w->k_buf, w->k_dyn, l.k_sconv_static_w, v.conv_keys,
          w->k_conv, v.cap_keys, B, 1024, c->num_streams, c->slot_indices, stream));
      BOX12_TRY(launch_dynamic_conv4(w->v_buf, w->v_dyn, l.v_sconv_static_w, v.conv_values,
          w->v_conv, v.cap_values, B, 1024, c->num_streams, c->slot_indices, stream));
      BOX12_TRY(launch_kv_prep_write(w->k_conv, w->v_conv, v.k_bf16, v.v_bf16, pos, B,
          tq ? 1 : c->max_seq_len, m->query_key_clip, eps, multi_stream && !tq ? size_t(c->max_seq_len) * 1024 : 0, c->slot_indices, stream));
      if (tq) {
        BOX12_TRY(launch_tq_store_paged(w->k_conv, w->v_conv, pos, c->page_table, l.tq_signs,
            v.k_pages, v.v_pages, v.pk_k_rot, v.pk_v_rot, B, c->page_size, page_table_stride, pk_stride, c->slot_indices, stream));
      }
      BOX12_TRY(box12_rel_bias_proj_launch(w->rel_buf, l.rel_logits_proj, w->bias_tbl, B, stream));
      BOX12_TRY(box12_small_linear_bf16_launch(norm, l.attn_sink_proj, w->sinks, B, m->query_heads, H, stream));
    }
    if (tq) {
      BOX12_TRY(launch_tq_paged_decode(w->q_buf, v.k_pages, v.v_pages, c->page_table, l.tq_signs,
          v.pk_k_rot, v.pk_v_rot, w->bias_tbl, w->sinks, w->gate_buf, pos, w->seq_len_i32,
          w->part_m, w->part_l, w->part_o, w->gated_buf, B, c->page_size, tq_n_splits, page_table_stride, pk_stride, c->slot_indices, stream));
    } else {
      const int cap = sl ? c->ring_cap : c->max_seq_len;
      const int max_sp = w->part_bs_cap / B;
      int sl_sp;
      if (!sl) {
        sl_sp = (16 <= max_sp) ? 16 : (max_sp > 1 ? max_sp : 1);
      } else {
#ifdef __HIP_PLATFORM_AMD__
        sl_sp = (4 <= max_sp) ? 4 : (max_sp > 1 ? max_sp : 1);
#else
        // Keep B <= 8 in one constant arithmetic class across eager (W=128) & captured (W=1..8)
        // workspaces (preserving 5+3==8 and direct-vs-batch bit-exactness): 24 splits (192 CTAs =
        // 1 full wave on 188-SM) whenever per-row capacity allows. Using min(max_batch, 8) yields
        // 64/row on all default workspaces (W=1..128) and stays constant across B=1..W on smaller ones.
        // For B > 8: SM120 Stage 5c micro proved INT8 sliding wins at splits=1 fused at B>=128
        // (8.67 ms fused vs 9.16+0.22 ms at splits=4) and splits=4 for B=16..64 (1.38/1.79/4.08 ms),
        // whereas BF16 sliding wins at splits=1 fused for B >= 64.
        if (B <= 8) {
          const int b8_denom = (w->max_batch > 0 && w->max_batch < 8) ? w->max_batch : 8;
          const int cap_b8 = w->part_bs_cap / b8_denom;
          const int safe_cap = (cap_b8 < max_sp) ? cap_b8 : max_sp;
          sl_sp = (24 <= safe_cap) ? 24 : (safe_cap > 1 ? safe_cap : 1);
        } else {
          const int want = v.is_int8_sliding ? (B >= 128 ? 1 : 4) : (B >= 64 ? 1 : (B >= 32 ? 2 : 4));
          sl_sp = (want <= max_sp) ? want : (max_sp > 1 ? max_sp : 1);
        }
#endif
      }
      if (sl && v.is_int8_sliding) {
        BOX12_TRY(launch_sliding_attn_int8(w->q_buf, v.k_i8, v.v_i8, v.kv_scales, w->bias_tbl, w->sinks, w->gate_buf,
            pos, w->part_m, w->part_l, w->part_o, w->gated_buf, B, cap,
            m->sliding_window, sl_sp, multi_stream ? size_t(cap) * 1024 : 0, c->slot_indices, stream));
      } else {
        BOX12_TRY(launch_sliding_attn(w->q_buf, v.k_bf16, v.v_bf16, w->bias_tbl, w->sinks, w->gate_buf,
            pos, w->part_m, w->part_l, w->part_o, w->gated_buf, B, cap,
            sl ? m->sliding_window : c->max_seq_len, sl_sp, multi_stream ? size_t(cap) * 1024 : 0, c->slot_indices, stream));
      }
    }
    const auto &wo = l.wo_ud;
    const bool can_fuse_attn_conv = (B == 1 || multi_stream) && (v.cap_attn_out == nullptr);
    int fused_wo_sk = 1;
    const float *fused_wo_part = w->part_b5c;
#if !defined(__HIP_PLATFORM_AMD__)
    if (use_mma && B > 8) {
      if (can_fuse_attn_conv && wo.rows <= 4096 && (wo.cols % (32 * box12_b5c_mma::WO_SK)) == 0) {
        constexpr int SK = box12_b5c_mma::WO_SK;
        const int m_tiles = (B + box12_b5c_mma::B5C_TILE_M - 1) / box12_b5c_mma::B5C_TILE_M;
        const int n_rgs = (wo.rows + 31) / 32;
        GPU_LAUNCH((box12_b5c_mma::b5c_mma_linear_kernel<SK>), dim3(m_tiles, n_rgs, SK),
                   dim3(box12_b5c_mma::B5C_THREADS), 0, stream,
                   wo.words, wo.scales, w->gated_buf, w->part_b5c, nullptr, nullptr,
                   B, wo.rows, wo.cols, 0.f);
        fused_wo_sk = SK;
        fused_wo_part = w->part_b5c;
      } else {
        BOX12_TRY(box12_b5c_mma_linear_launch(wo.words, wo.scales, w->gated_buf, w->att_out,
            nullptr, B, wo.rows, wo.cols, 0.f, stream));
      }
    } else
#endif
    {
      const int sk = wo.rows > 4096 ? 1 : ((multi_stream || B <= 8) ? m->sk_b5c_b1 : 2);
      if (can_fuse_attn_conv && (sk == 4 || sk == 8) && wo.rows <= 4096) {
        // Skip reduce_splitk_b5c_kernel: fuse 4- or 8-way reduce straight into post_attn_to_mlp_prep!
        // SK=8 uses wo_part_sk8 (second half of w->part_gu, 100% disjoint from mg3_* scratch).
        const int rgs = (wo.rows + 31) / 32;
        const int bz = (B + 3) / 4;
        float *dst_part = (sk == 8) ? wo_part_sk8 : w->part_b5c;
        if (sk == 8) {
          if (B == 1)      GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<8, 1>), dim3(rgs, 8, 1),  dim3(128), 0, stream, wo.words, wo.scales, w->gated_buf, dst_part, w->att_out, nullptr, B, wo.rows, wo.cols, 0.f);
          else if (B == 2) GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<8, 2>), dim3(rgs, 8, 1),  dim3(128), 0, stream, wo.words, wo.scales, w->gated_buf, dst_part, w->att_out, nullptr, B, wo.rows, wo.cols, 0.f);
          else if (B == 3) GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<8, 3>), dim3(rgs, 8, 1),  dim3(128), 0, stream, wo.words, wo.scales, w->gated_buf, dst_part, w->att_out, nullptr, B, wo.rows, wo.cols, 0.f);
          else             GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<8, 4>), dim3(rgs, 8, bz), dim3(128), 0, stream, wo.words, wo.scales, w->gated_buf, dst_part, w->att_out, nullptr, B, wo.rows, wo.cols, 0.f);
        } else {
          if (B == 1)      GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<4, 1>), dim3(rgs, 4, 1),  dim3(128), 0, stream, wo.words, wo.scales, w->gated_buf, dst_part, w->att_out, nullptr, B, wo.rows, wo.cols, 0.f);
          else if (B == 2) GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<4, 2>), dim3(rgs, 4, 1),  dim3(128), 0, stream, wo.words, wo.scales, w->gated_buf, dst_part, w->att_out, nullptr, B, wo.rows, wo.cols, 0.f);
          else if (B == 3) GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<4, 3>), dim3(rgs, 4, 1),  dim3(128), 0, stream, wo.words, wo.scales, w->gated_buf, dst_part, w->att_out, nullptr, B, wo.rows, wo.cols, 0.f);
          else             GPU_LAUNCH((b5c_gemm_coop4_splitk_kernel<4, 4>), dim3(rgs, 4, bz), dim3(128), 0, stream, wo.words, wo.scales, w->gated_buf, dst_part, w->att_out, nullptr, B, wo.rows, wo.cols, 0.f);
        }
        fused_wo_sk = sk;
        fused_wo_part = dst_part;
      } else {
        float *wo_part = (sk > 4) ? wo_part_sk8 : w->part_b5c;
        BOX12_TRY(box12_b5c_linear_launch(wo.words, wo.scales, w->gated_buf, wo_part, w->att_out,
            nullptr, B, wo.rows, wo.cols, sk, 0.f, stream));
      }
    }

    auto save = l.is_block_boundary ? w->blocks[nblocks++] : nullptr;
    if (can_fuse_attn_conv) {
      // Single fused launch: (optional SK-reduce wo) + short_conv4_fused_res + depth_mix<1> + (rmsnorm | mg_norm_cat)!
      PtrList8 blk_lst = make_list(w->blocks, nblocks, nullptr);
      uint16_t *probe_dst = probe_att_ptr ? w->att_out : nullptr;
      auto launch_pa = [&](auto mode_tag, auto msg_tag, auto sk_tag) {
        constexpr int RM = decltype(mode_tag)::value;
        constexpr bool MG = decltype(msg_tag)::value;
        constexpr int SKW = decltype(sk_tag)::value;
        GPU_LAUNCH((post_attn_to_mlp_prep_kernel<RM, MG, SKW>), dim3(B), dim3(288), 0, stream,
                   fused_wo_part, w->att_out, probe_dst, l.attn_sconv, v.conv_attn_out,
                   w->hidden, w->res_f32, save, blk_lst, m->mlp_queries[layer], l.mlp_norm,
                   w->msgs_f32 + 3 * stride, w->dm_f32, norm, mg3_cat,
                   B, H, eps, c->slot_indices);
      };
      auto dispatch_sk = [&](auto mode_tag, auto msg_tag) {
        if (fused_wo_sk == 8)      launch_pa(mode_tag, msg_tag, std::integral_constant<int, 8>{});
        else if (fused_wo_sk == 4) launch_pa(mode_tag, msg_tag, std::integral_constant<int, 4>{});
        else                       launch_pa(mode_tag, msg_tag, std::integral_constant<int, 1>{});
      };
      if (save) {
        if (messages) dispatch_sk(std::integral_constant<int, 2>{}, std::true_type{});
        else          dispatch_sk(std::integral_constant<int, 2>{}, std::false_type{});
      } else {
        if (messages) dispatch_sk(std::integral_constant<int, 1>{}, std::true_type{});
        else          dispatch_sk(std::integral_constant<int, 1>{}, std::false_type{});
      }
      if (probe_att_ptr) {
        BOX12_TRY(int(gpuMemcpyAsync(
            reinterpret_cast<uint16_t *>(probe_att_ptr) + size_t(index) * stride,
            w->att_out, stride * sizeof(uint16_t), gpuMemcpyDeviceToDevice, stream)));
      }
      if (messages) {
        MG3Ptrs mg{};
        mg.count = 1;
        mg.x_f32[0] = w->dm_f32;
        mg.msg_f32[0] = w->msgs_f32 + 3 * stride;
        mg.w_dn[0] = l.controllers[3][0];
        mg.w_fg[0] = l.controllers[3][1];
        mg.w_gg[0] = l.controllers[3][2];
        mg.norm_w[0] = l.mlp_norm;
        mg.out_bf16[0] = norm;
        BOX12_TRY(gate_batch(mg, /*skip_norm_cat=*/true));
      }
    } else {
      if (probe_att_ptr) {
        BOX12_TRY(int(gpuMemcpyAsync(
            reinterpret_cast<uint16_t *>(probe_att_ptr) + size_t(index) * stride,
            w->att_out, stride * sizeof(uint16_t), gpuMemcpyDeviceToDevice, stream)));
      }
      BOX12_TRY(launch_short_conv4_fused_res(w->att_out, l.attn_sconv, v.conv_attn_out,
          w->hidden, w->res_f32, save, v.cap_attn_out, B, H, save ? 2 : 1, c->num_streams, c->slot_indices, stream));
      BOX12_TRY(mix(w->blocks, nblocks, nullptr, w->res_f32, m->mlp_queries[layer], 1,
                    messages ? w->dm_f32 : nullptr, messages ? nullptr : norm, messages ? nullptr : l.mlp_norm));
      if (messages) {
        MG3Ptrs mg{};
        mg.count = 1;
        mg.x_f32[0] = w->dm_f32;
        mg.msg_f32[0] = w->msgs_f32 + 3 * stride;
        mg.w_dn[0] = l.controllers[3][0];
        mg.w_fg[0] = l.controllers[3][1];
        mg.w_gg[0] = l.controllers[3][2];
        mg.norm_w[0] = l.mlp_norm;
        mg.out_bf16[0] = norm;
        BOX12_TRY(gate_batch(mg, /*skip_norm_cat=*/false));
      }
    }
#if !defined(__HIP_PLATFORM_AMD__)
    if (use_mma && B > 8) {
      constexpr int SK_RT = box12_b5c_mma::ROUTER_SK;
      const int m_tiles = (B + box12_b5c_mma::GLUE_TILE_M - 1) / box12_b5c_mma::GLUE_TILE_M;
      GPU_LAUNCH((box12_b5c_mma::bf16_router_scores_mma_sk_kernel<SK_RT>),
                 dim3(m_tiles, 2, SK_RT), dim3(box12_b5c_mma::GLUE_THREADS), 0, stream,
                 norm, l.router_weight, w->part_gu, B, H);
      GPU_LAUNCH((router_pick8_reduce_kernel<SK_RT>), dim3(B), dim3(32), 0, stream,
                 w->part_gu, l.router_bias, probe_router_ptr ? w->router_scores : nullptr,
                 w->exp_ids, w->route_w, B, m->route_scale);
    } else
#endif
    {
      BOX12_TRY(box12_router_topk8_launch(norm, l.router_weight, l.router_bias, w->router_scores,
          w->router_keys, w->exp_ids, w->route_w, B, H, m->route_scale, stream));
    }
    if (probe_router_ptr) {
      BOX12_TRY(int(gpuMemcpyAsync(
          reinterpret_cast<float *>(probe_router_ptr) + size_t(index) * B * 128,
          w->router_scores, size_t(B) * 128 * sizeof(float), gpuMemcpyDeviceToDevice, stream)));
    }
    if (probe_exp_ids_ptr) {
      BOX12_TRY(int(gpuMemcpyAsync(
          reinterpret_cast<int32_t *>(probe_exp_ids_ptr) + size_t(index) * B * 8,
          w->exp_ids, size_t(B) * 8 * sizeof(int32_t), gpuMemcpyDeviceToDevice, stream)));
    }
    if (probe_route_w_ptr) {
      BOX12_TRY(int(gpuMemcpyAsync(
          reinterpret_cast<float *>(probe_route_w_ptr) + size_t(index) * B * 8,
          w->route_w, size_t(B) * 8 * sizeof(float), gpuMemcpyDeviceToDevice, stream)));
    }
    const bool can_fuse_mlp_conv = (B == 1 || multi_stream) && (v.cap_exp_out == nullptr);
#if !defined(__HIP_PLATFORM_AMD__)
    if (use_mma && B > 8) {
      BOX12_TRY(box12_trellis_moe_mma_launch_impl(l.gu_metas, l.dn_metas, w->exp_ids, w->route_w, norm,
          m->tbl_ptrs[0], m->tbl_ptrs[1], m->tbl_ptrs[2], m->tbl_ptrs[3], w->dedup_plan,
          w->act_bf16, w->part_dn, w->exp_out, B, 0, stream, /*skip_down_combine=*/can_fuse_mlp_conv));
      if (can_fuse_mlp_conv) {
        GPU_LAUNCH((reduce_dn_short_conv4_kernel<1>), dim3((H + 255) / 256, B), dim3(256), 0, stream,
                   w->part_dn, w->route_w, l.mlp_sconv, v.conv_exp_out, w->res_f32, w->hidden,
                   B, H, c->slot_indices);
      } else {
        BOX12_TRY(launch_short_conv4_fused_res(w->exp_out, l.mlp_sconv, v.conv_exp_out,
            w->hidden, w->res_f32, nullptr, v.cap_exp_out, B, H, 3, c->num_streams, c->slot_indices, stream));
      }
    } else
#endif
    {
      float *dn_scratch = nullptr;
      int sk_dn = 1;
      BOX12_TRY(box12_trellis_moe_dedup_full_impl(l.gu_metas, l.dn_metas, w->exp_ids, w->route_w, norm,
          m->tbl_ptrs[0], m->tbl_ptrs[1], m->tbl_ptrs[2], m->tbl_ptrs[3], w->dedup_plan, w->part_gu,
          w->act_bf16, w->part_dn, w->exp_out, B, m->sk_gu_b1, m->sk_dn_b1, stream,
          /*skip_down_combine=*/can_fuse_mlp_conv, &dn_scratch, &sk_dn));
      if (can_fuse_mlp_conv) {
        if (sk_dn == 4) {
          GPU_LAUNCH((reduce_dn_short_conv4_kernel<4>), dim3((H + 255) / 256, B), dim3(256), 0, stream,
                     dn_scratch, w->route_w, l.mlp_sconv, v.conv_exp_out, w->res_f32, w->hidden,
                     B, H, c->slot_indices);
        } else if (sk_dn == 2) {
          GPU_LAUNCH((reduce_dn_short_conv4_kernel<2>), dim3((H + 255) / 256, B), dim3(256), 0, stream,
                     dn_scratch, w->route_w, l.mlp_sconv, v.conv_exp_out, w->res_f32, w->hidden,
                     B, H, c->slot_indices);
        } else {
          GPU_LAUNCH((reduce_dn_short_conv4_kernel<1>), dim3((H + 255) / 256, B), dim3(256), 0, stream,
                     dn_scratch, w->route_w, l.mlp_sconv, v.conv_exp_out, w->res_f32, w->hidden,
                     B, H, c->slot_indices);
        }
      } else {
        BOX12_TRY(launch_short_conv4_fused_res(w->exp_out, l.mlp_sconv, v.conv_exp_out,
            w->hidden, w->res_f32, nullptr, v.cap_exp_out, B, H, 3, c->num_streams, c->slot_indices, stream));
      }
    }
    if (probe_hidden_ptr) {
      BOX12_TRY(int(gpuMemcpyAsync(
          reinterpret_cast<uint16_t *>(probe_hidden_ptr) + size_t(index) * stride,
          w->hidden, stride * sizeof(uint16_t), gpuMemcpyDeviceToDevice, stream)));
    }
    return 0;
  };

  BOX12_TRY(box12_rmsnorm_launch(w->embed_in, 0, m->embed_norm, w->hidden, B, H, eps, stream));
  for (int i = 0; i < m->loop_start; ++i) {
    if (i == 5) tap(0, w->hidden);
    BOX12_TRY(visit(i, i, false, nullptr));
  }
  BOX12_TRY(copy(w->pre_hidden, w->hidden));
  const int pre = nblocks, width = m->loop_end - m->loop_start;
  prev = 0;
  for (int p = 0; p < passes; ++p) {
    BOX12_TRY(copy(w->hidden, w->pre_hidden));
    nblocks = pre;
    for (int i = m->loop_start; i < m->loop_end; ++i) {
      const int index = i + p * width;
      if (index == 23) tap(1, w->hidden);
      if (index == 41) tap(2, w->hidden);
      BOX12_TRY(visit(i, index, p != 0, p ? m->cross_pass_queries_4[i - m->loop_start] : nullptr));
    }
    // Skip the first loop boundary: it belongs to the shared prefix.
    prev = 0;
    for (int i = pre + 1; i < nblocks; ++i) {
      BOX12_TRY(copy(w->prev_blocks[prev], w->blocks[i]));
      ++prev;
    }
    BOX12_TRY(copy(w->prev_hidden, w->hidden));
  }
  for (int i = m->loop_end; i < m->num_layers; ++i)
    BOX12_TRY(visit(i, i + (m->loop_passes - 1) * width, false, nullptr));
  BOX12_TRY(mix(w->blocks, nblocks, w->hidden, nullptr, m->output_query, 1, nullptr, w->final_normed, m->final_norm));
  tap(3, w->final_normed);
  // A negative logits mode requests KV/taps only for intermediate prefill chunks.
  if (return_all_logits < 0) return int(gpuGetLastError());
  const auto &u = m->unembed;
  const int rows = return_all_logits ? B : 1;
#if !defined(__HIP_PLATFORM_AMD__)
  if (use_mma && rows > 8) {
    BOX12_TRY(box12_b5c_mma_linear_launch(u.words, u.scales, w->final_normed + (B - rows) * H,
        nullptr, w->logits, rows, u.rows, u.cols, m->final_logit_cap, stream));
  } else
#endif
  {
    BOX12_TRY(box12_b5c_linear_launch(u.words, u.scales, w->final_normed + (B - rows) * H, w->part_b5c,
        nullptr, w->logits, rows, u.rows, u.cols, 1, m->final_logit_cap, stream));
  }
  return int(gpuGetLastError());
}

extern "C" int box12_forward_48_visits_launch(
    const Box12ModelPlan *m, const Box12CachePlan *c, const Box12WorkspacePlan *w,
    int B, int passes, int return_all_logits, int tq_n_splits,
    uint64_t dspark_taps_ptr, int dspark_taps_stride_elems, uint64_t stream_u64) {
  return box12_forward_48_visits_impl(
      m, c, w, B, passes, return_all_logits, tq_n_splits,
      dspark_taps_ptr, dspark_taps_stride_elems, 0, 0, 0, 0, 0, 0, stream_u64);
}

extern "C" int box12_forward_48_visits_mma_launch(
    const Box12ModelPlan *m, const Box12CachePlan *c, const Box12WorkspacePlan *w,
    int B, int passes, int return_all_logits, int tq_n_splits,
    uint64_t dspark_taps_ptr, int dspark_taps_stride_elems, uint64_t stream_u64) {
  return box12_forward_48_visits_impl(
      m, c, w, B, passes, return_all_logits, tq_n_splits,
      dspark_taps_ptr, dspark_taps_stride_elems, 0, 0, 0, 0, 0, 1, stream_u64);
}

extern "C" int box12_forward_48_visits_probe_launch(
    const Box12ModelPlan *m, const Box12CachePlan *c, const Box12WorkspacePlan *w,
    int B, int passes, int return_all_logits, int tq_n_splits,
    uint64_t probe_hidden_ptr, uint64_t probe_att_ptr,
    uint64_t probe_router_ptr, uint64_t probe_exp_ids_ptr, uint64_t probe_route_w_ptr,
    uint64_t stream_u64) {
  return box12_forward_48_visits_impl(
      m, c, w, B, passes, return_all_logits, tq_n_splits,
      0, 0, probe_hidden_ptr, probe_att_ptr, probe_router_ptr, probe_exp_ids_ptr, probe_route_w_ptr,
      0, stream_u64);
}

extern "C" int box12_dspark_draft_prep_launch(const Box12DraftPlan *d, int K, uint64_t stream_u64) {
  if (!d || K < 1 || K > DSPARK_K_MAX) return -1;
  const auto stream = reinterpret_cast<gpuStream_t>(stream_u64);
#if !defined(__HIP_PLATFORM_AMD__)
  {
    int rc_mega = box12_dspark_mega::try_launch_dspark_megakernel(d, K, /*do_greedy=*/0, stream);
    if (rc_mega <= 0) return rc_mega;
  }
#endif
  constexpr int M = DSPARK_BLOCK, D = DSPARK_D;
  auto norm = [&](const uint16_t *weight, bool add) {
    return box12_dspark_add_rmsnorm_launch(d->x_buf, d->res_buf, weight, d->h_buf, add, M, stream);
  };
  BOX12_TRY(box12_dspark_build_embeds_launch(d->anchor_emb, d->embed_norm, d->mask_embed, d->x_buf, stream));
  for (int i = 0; i < 3; ++i) {
    const auto &l = d->layers[i];
    BOX12_TRY(norm(l.input_norm, i != 0));
    BOX12_TRY(box12_dspark_bf16_gemm_launch(l.qkv_proj, d->h_buf, d->qkv_buf, M,
        DSPARK_Q_DIM + 2 * DSPARK_K_DIM, D, stream));
    BOX12_TRY(box12_dspark_block_qk_norm_rope_launch(d->qkv_buf, l.q_norm, l.k_norm, d->pos_dev, stream));
    BOX12_TRY(box12_dspark_attn_launch(d->qkv_buf, l.kv_k, l.kv_v, d->pos_dev, d->attn_buf,
        l.kv_cap, l.is_local, stream));
    BOX12_TRY(box12_dspark_bf16_gemm_launch(l.o_proj, d->attn_buf, d->x_buf, M, D, DSPARK_Q_DIM, stream));
    BOX12_TRY(norm(l.post_attn_norm, true));
    BOX12_TRY(box12_dspark_bf16_gemm_launch(l.gu_proj, d->h_buf, d->gu_buf, M, 2 * DSPARK_INTER, D, stream));
    BOX12_TRY(box12_dspark_silu_mul_launch(d->gu_buf, d->act_buf, M, stream));
    BOX12_TRY(box12_dspark_bf16_gemm_launch(l.down_proj, d->act_buf, d->x_buf, M, D, DSPARK_INTER, stream));
  }
  BOX12_TRY(norm(d->final_norm, true));
  const auto a = d->alpha;
  BOX12_TRY(box12_dspark_mix_rmsnorm_launch(d->last_taps_dev, a[0], a[1], a[2], a[3],
      d->markov_dflare_norm, d->f_rnn_buf, 1, stream));
  // Slot zero is the anchor. Unembed all K proposal slots together into base_logits [K, vocab].
  const auto proposals = d->h_buf + D;
  BOX12_TRY(box12_dspark_markov_ctx_proj_launch(d->markov_w_hf, d->markov_rnn_bias, proposals,
      d->f_rnn_buf, K, d->ctx_proj_buf, stream));
  BOX12_TRY(gpuMemsetAsync(d->rnn_state, 0, DSPARK_RANK * sizeof(float), stream));
  BOX12_TRY(box12_dspark_add_hidden_bias_bf16_launch(proposals, d->markov_hidden_out_b, d->h_base_bf16, K, stream));
  const auto &u = d->unembed;
  BOX12_TRY(box12_b5c_linear_launch(u.words, u.scales, d->h_base_bf16, d->part_b5c, nullptr,
      d->base_logits, K, u.rows, D, 1, 0.f, stream));
  return int(gpuGetLastError());
}

extern "C" int box12_dspark_markov_step_logits_launch(
    const Box12DraftPlan *d, int step, float logit_cap, uint64_t stream_u64) {
  if (!d || step < 0 || step >= DSPARK_K_MAX) return -1;
  const auto stream = reinterpret_cast<gpuStream_t>(stream_u64);
  const int vocab = d->unembed.rows;
  if (vocab <= 0) return -2;
  GPU_LAUNCH(dspark_markov_rnn_step_kernel, dim3(1), dim3(DSPARK_RANK), 0, stream,
             d->markov_w_sp, d->markov_w1, d->ctx_proj_buf + size_t(step) * (3 * DSPARK_RANK),
             d->prev_tok_dev, d->rnn_state, d->rnn_latent);
  const int n_blocks = (vocab + 127) / 128;
  float *logits_s = d->base_logits + size_t(step) * vocab;
  GPU_LAUNCH(dspark_folded_markov_logits_kernel, dim3(n_blocks), dim3(128), 0, stream,
             d->fold_words, d->fold_scales, d->rnn_latent, logits_s, logit_cap, vocab);
  return int(gpuGetLastError());
}

extern "C" int box12_dspark_draft_k_launch(const Box12DraftPlan *d, int K, uint64_t stream_u64) {
  if (!d || K < 1 || K > DSPARK_K_MAX) return -1;
  const auto stream = reinterpret_cast<gpuStream_t>(stream_u64);
#if !defined(__HIP_PLATFORM_AMD__)
  {
    int rc_mega = box12_dspark_mega::try_launch_dspark_megakernel(d, K, /*do_greedy=*/1, stream);
    if (rc_mega <= 0) return rc_mega;
  }
#endif
  BOX12_TRY(box12_dspark_draft_prep_launch(d, K, stream_u64));
  const auto &u = d->unembed;
  for (int s = 0; s < K; ++s) {
    BOX12_TRY(box12_dspark_markov_step_argmax_launch(d->markov_w_sp, d->markov_w1,
        d->ctx_proj_buf + s * 3 * DSPARK_RANK, d->prev_tok_dev, d->rnn_state, d->rnn_latent,
        d->fold_words, d->fold_scales, d->base_logits + s * u.rows, d->arg_vals, d->arg_ids,
        d->draft_out_dev + s, u.rows, stream));
  }
  return int(gpuGetLastError());
}
#undef BOX12_TRY

extern "C" int box12_init_mma_attrs() {
#if defined(__HIP_PLATFORM_AMD__)
  return 0;
#else
  return box12_mma::ensure_mma_smem_attr(nullptr);
#endif
}

extern "C" int box12_query_mma_occupancy(
    int *out_b5c_lin1, int *out_b5c_lin4, int *out_b5c_m5,
    int *out_moe_v0, int *out_moe_v1, int *out_moe_v2) {
#if defined(__HIP_PLATFORM_AMD__)
  return -10;
#else
  int b0 = 0, b1 = 0, b2 = 0, m0 = 0, m1 = 0, m2 = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, box12_b5c_mma::b5c_mma_linear_kernel<1>, box12_b5c_mma::B5C_THREADS, 0) != cudaSuccess) return -1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, box12_b5c_mma::b5c_mma_linear_kernel<box12_b5c_mma::WO_SK>, box12_b5c_mma::B5C_THREADS, 0) != cudaSuccess) return -1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, box12_b5c_mma::b5c_mma_multi5_kernel, box12_b5c_mma::B5C_THREADS, 0) != cudaSuccess) return -1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&m0, box12_mma::trellis_moe_mma_half_kernel<6, 4, false>, 6 * 32, 0) != cudaSuccess) return -1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&m1, box12_mma::trellis_moe_mma_half_kernel<8, 3, false>, 8 * 32, 0) != cudaSuccess) return -1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&m2, box12_mma::trellis_moe_mma_v0_kernel<false>, 6 * 32, 0) != cudaSuccess) return -1;
  if (out_b5c_lin1) *out_b5c_lin1 = b0;
  if (out_b5c_lin4) *out_b5c_lin4 = b1;
  if (out_b5c_m5)   *out_b5c_m5   = b2;
  if (out_moe_v0)   *out_moe_v0   = m0;
  if (out_moe_v1)   *out_moe_v1   = m1;
  if (out_moe_v2)   *out_moe_v2   = m2;
  return 0;
#endif
}

extern "C" void box12_mega_launch_counts(uint64_t *s1_out, uint64_t *dspark_out) {
#if defined(__HIP_PLATFORM_AMD__)
  if (s1_out) *s1_out = 0;
  if (dspark_out) *dspark_out = 0;
#else
  if (s1_out) *s1_out = box12_mega::g_s1_mega_launches.load(std::memory_order_relaxed);
  if (dspark_out) *dspark_out = box12_dspark_mega::g_dspark_mega_launches.load(std::memory_order_relaxed);
#endif
}

extern "C" int box12_message_gate_mma_batch_launch(
    const float *x_f32_base, const float *msg_f32_base,
    const uint16_t *w_dn_base, const uint16_t *w_fg_base, const uint16_t *w_gg_base,
    const uint16_t *norm_w_base,
    uint16_t *cat_bf16_base, float *part_lr_base, uint16_t *lr_bf16_base,
    float *out_f32_base, uint16_t *out_bf16_base,
    int count, int B, int H, float eps, void *stream_ptr) {
#if defined(__HIP_PLATFORM_AMD__)
  return -10;
#else
  if (count < 1 || count > 3 || B < 1 || B > 128 || H != 2304 ||
      !x_f32_base || !msg_f32_base || !w_dn_base || !w_fg_base || !w_gg_base ||
      !cat_bf16_base || !part_lr_base || !lr_bf16_base || !out_f32_base || !out_bf16_base)
    return -2;
  gpuStream_t stream = reinterpret_cast<gpuStream_t>(stream_ptr);
  const size_t bh = size_t(B) * H;
  MG3Ptrs mg{};
  mg.count = count;
  box12_b5c_mma::MGBatch3Desc d{};
  d.count = count;
  for (int ci = 0; ci < count; ++ci) {
    mg.x_f32[ci] = d.x_f32[ci] = x_f32_base + size_t(ci) * bh;
    mg.msg_f32[ci] = d.msg_f32[ci] = msg_f32_base + size_t(ci) * bh;
    mg.w_dn[ci] = d.w_dn[ci] = w_dn_base + size_t(ci) * 64 * (2 * H);
    mg.w_fg[ci] = d.w_fg[ci] = w_fg_base + size_t(ci) * H * 64;
    mg.w_gg[ci] = d.w_gg[ci] = w_gg_base + size_t(ci) * H * 64;
    mg.norm_w[ci] = d.norm_w[ci] = norm_w_base ? (norm_w_base + size_t(ci) * H) : nullptr;
    mg.out_bf16[ci] = d.out_bf16[ci] = out_bf16_base + size_t(ci) * bh;
  }
  constexpr int SK_MG = box12_b5c_mma::MG_DOWN_SK;
  const int dn_m_tiles = (B + box12_b5c_mma::GLUE_TILE_M - 1) / box12_b5c_mma::GLUE_TILE_M;
  const int ap_m_tiles = (B + box12_b5c_mma::APPLY_TILE_M - 1) / box12_b5c_mma::APPLY_TILE_M;
  const int ap_n_tiles = (H + box12_b5c_mma::APPLY_TILE_N - 1) / box12_b5c_mma::APPLY_TILE_N;
  GPU_LAUNCH(mg_norm_cat_batched3_kernel, dim3(B, count), dim3(288), 0, stream, mg, cat_bf16_base, B, H, eps);
  GPU_LAUNCH((box12_b5c_mma::bf16_mg_down_mma_sk_kernel<SK_MG>),
             dim3(dn_m_tiles, SK_MG, count), dim3(box12_b5c_mma::GLUE_THREADS), 0, stream,
             d, cat_bf16_base, part_lr_base, B, 2 * H);
  GPU_LAUNCH((box12_b5c_mma::bf16_mg_reduce_lr_kernel<SK_MG>),
             dim3(B, count), dim3(64), 0, stream,
             part_lr_base, lr_bf16_base, B, count);
  GPU_LAUNCH(box12_b5c_mma::bf16_mg_apply_mma_kernel,
             dim3(ap_m_tiles, ap_n_tiles, count), dim3(box12_b5c_mma::GLUE_THREADS), 0, stream,
             d, lr_bf16_base, out_f32_base, B, H);
  GPU_LAUNCH(rmsnorm_batched3_kernel, dim3(B, count), dim3(288), 0, stream, mg, out_f32_base, B, H, eps);
  return int(gpuGetLastError());
#endif
}

extern "C" int box12_check_plan_sizes(int model, int cache, int workspace, int draft) {
  return model == sizeof(Box12ModelPlan) && cache == sizeof(Box12CachePlan) &&
         workspace == sizeof(Box12WorkspacePlan) && draft == sizeof(Box12DraftPlan);
}

// Allocate / free page-locked host memory mapped into the GPU's UVA address space so
// cold Trellis experts can stream directly over PCIe with zero kernel changes and full
// CUDA Graph support.
extern "C" int box12_host_mapped_alloc(size_t nbytes, void **out_host_ptr, uint64_t *out_dev_ptr) {
  if (!out_host_ptr || !out_dev_ptr) return -1;
  *out_host_ptr = nullptr;
  *out_dev_ptr = 0;
  if (nbytes == 0) return 0;
  void *hptr = nullptr;
  void *dptr = nullptr;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  gpuError_t err = hipHostMalloc(&hptr, nbytes, hipHostMallocMapped);
  if (err != GPU_SUCCESS) return int(err);
  err = hipHostGetDevicePointer(&dptr, hptr, 0);
  if (err != GPU_SUCCESS) {
    (void)hipHostFree(hptr);
    return int(err);
  }
#else
  gpuError_t err = cudaHostAlloc(&hptr, nbytes, cudaHostAllocMapped);
  if (err != GPU_SUCCESS) return int(err);
  err = cudaHostGetDevicePointer(&dptr, hptr, 0);
  if (err != GPU_SUCCESS) {
    (void)cudaFreeHost(hptr);
    return int(err);
  }
#endif
  *out_host_ptr = hptr;
  *out_dev_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dptr));
  return 0;
}

extern "C" int box12_host_mapped_free(void *host_ptr) {
  if (!host_ptr) return 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return int(hipHostFree(host_ptr));
#else
  return int(cudaFreeHost(host_ptr));
#endif
}

// SPDX-License-Identifier: Apache-2.0
// SM80+ Native Packed 5-bit b5c -> BF16 Tensor Core MMA & Split-K Fused BF16 Glue MMA kernels.
// Stage 5d: Zero weight expansion; unscaled exact bf16(u - 16) magic-bit unpack (1 HADD2.BF16
// per 2 weights on SM90+/SM120, bit-identical FP32 FADD+PRMT on SM80/SM89, zero I2FP/F2FP) +
// full-FP32 per-chunk scaling; XOR-swizzled 24.5 KB SharedB5C (4 CTAs/SM = 16 warps/SM on SM120)
// with 4-warp M-only 4x16 M64 tiling (zero epilogue SMEM reduction); plus dedicated
// bf16_mg_reduce_lr_kernel eliminating 36x redundant SK reductions in bf16_mg_apply_mma_kernel.
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
namespace box12_b5c_mma {

constexpr int B5C_WARPS = 4;
constexpr int B5C_THREADS = B5C_WARPS * 32; // 128 threads
constexpr int B5C_TILE_M = 64;              // M64 fills 188-SM waves (528/576 CTAs at S=128 vs 264/288)
constexpr int B5C_TILE_N = 32;

constexpr int GLUE_WARPS = 2;
constexpr int GLUE_THREADS = GLUE_WARPS * 32; // 64 threads
constexpr int GLUE_TILE_M = 16;               // 1 MMA M-tile -> 2x CTAs at S=16..128!
constexpr int GLUE_TILE_N = 64;
constexpr int APPLY_TILE_M = 32;
constexpr int APPLY_TILE_N = 64;

constexpr int MG_DOWN_SK = 24;   // 4608/32 = 144 chunks -> 6 chunks/CTA -> 192..576 CTAs at S=128
constexpr int ROUTER_SK  = 18;   // 2304/32 = 72 chunks  -> 4 chunks/CTA -> 288 CTAs at S=128
constexpr int WO_SK      = 4;    // 3072/32 = 96 chunks  -> 24 chunks/CTA -> 288..576 CTAs!

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

// XOR-swizzled BF16 tiles: chunk seg in [0..3] (8 BF16 = 16 B) of row r lives at
// swz_seg = seg ^ ((r >> 1) & 3). Proven 0-bank-conflict across STS.128, cp.async.16,
// and ldmatrix.sync.aligned.m8n8.x4.shared.b16 while shrinking SMEM by 20%.
struct alignas(16) Tile32Swz {
  uint4 row[32][4]; // 2,048 B
};
struct alignas(16) Tile16Swz {
  uint4 row[16][4]; // 1,024 B
};

// 24 KiB SMEM (24,576 B): with 1 KiB/CTA driver reserved SMEM, 4 * (24,576 + 1,024) = 102,400 B
// fits 100 KiB SMEM on SM120 with zero headroom overflow -> guaranteed 4 CTAs/SM = 16 warps/SM!
union SharedB5C {
  struct {
    Tile32Swz w[4];         //  8,192 B: unscaled exact bf16(u - 16) for chunks cc+0..cc+3
    Tile32Swz x32[2][4];    // 16,384 B: M<=32 double-buffered 4 chunks (sc broadcast via __shfl_sync)
  } m32;                    // 24,576 B total
  struct {
    Tile32Swz w[4];         //  8,192 B: unscaled exact bf16(u - 16) for chunks cc+0..cc+3
    float sc[4][32];        //    512 B: per-chunk FP32 row scales shared across 4 M-warps
    Tile16Swz x64[3][4];    // 12,288 B: 3-stage single-chunk ring buffer (100% cp.async overlap)
  } m64;                    // 20,992 B total
  float red[4][32][32];     // 16,384 B: M<=32 epilogue K-warp reduction scratch
};
static_assert(sizeof(SharedB5C) == 24 * 1024);

// 15 KB SMEM -> 6 CTAs/SM = 12 warps/SM on SM120 (3-stage ring for 100% race-free
// cp.async overlap with only 1 barrier per chunk!).
struct SharedGlue16 {
  Tile32Swz w[3][2]; // 12 KB: 3-stage [stage][warp]
  Tile16Swz x[3];    //  3 KB: 3-stage 16x32 X
};
static_assert(sizeof(SharedGlue16) == 15 * 1024);

// 12 KB SMEM for fused mg_apply (K=64, 2 chunks).
struct SharedMGApply {
  Tile32Swz w_fg[2]; // 4 KB
  Tile32Swz w_gg[2]; // 4 KB
  Tile32Swz x[2];    // 4 KB
};
static_assert(sizeof(SharedMGApply) == 12 * 1024);

__device__ __forceinline__ uint4 load4_u4(const uint4 *p) {
  uint4 v;
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}

__device__ __forceinline__ void madd(float4 &f, uint4 a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(f.x), "+f"(f.y), "+f"(f.z), "+f"(f.w)
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// Convert a pair of 5-bit unsigned codes (u0, u1 in [0..31]) to exact bf16x2(u0 - 16, u1 - 16).
// Every integer in [-16, +15] is exact in BF16 (<=4 mantissa bits <= 7 BF16 mantissa bits).
__device__ __forceinline__ uint32_t u5_pair_to_bf16x2(uint32_t u0, uint32_t u1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  // 0x4300 = bf16(128.0) -> ULP=1.0, so 0x4300|u == bf16(128+u); minus bf16(144.0)=0x4310.
  const uint32_t raw = 0x43004300u | u0 | (u1 << 16);
  uint32_t pair;
  asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(pair) : "r"(raw), "r"(0x43104310u));
  return pair;
#else
  // Bit-identical SM80/SM89 fallback: 0x4B400000 = 12582912.0f -> ULP=1.0, low 16 bits are 0.
  const uint32_t f0 = __float_as_uint(__uint_as_float(0x4B400000u | u0) + (-12582928.0f));
  const uint32_t f1 = __float_as_uint(__uint_as_float(0x4B400000u | u1) + (-12582928.0f));
  return __byte_perm(f0, f1, 0x7632u);
#endif
}

// 64 threads copy a 32x32 BF16 tile into XOR-swizzled Tile32Swz (2 cp.async/thread).
__device__ __forceinline__ void copy_tile32_64_swz(
    Tile32Swz &dst, const uint16_t *base, int row_stride, int row_start, int max_rows, int col_off)
{
  const int tid = threadIdx.x;
  const int seg = tid & 3;
  const int col8 = seg * 8;
  #pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int r = (tid >> 2) + rep * 16;
    const int gr = row_start + r;
    const int bytes = (gr < max_rows) ? 16 : 0;
    const uint16_t *src = base + size_t(gr < max_rows ? gr : 0) * row_stride + col_off + col8;
    const int swz_seg = seg ^ ((r >> 1) & 3);
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst.row[r][swz_seg]));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(addr), "l"(src), "r"(bytes) : "memory");
  }
}

// 64 threads copy a 16x32 BF16 tile into XOR-swizzled Tile16Swz (1 cp.async/thread).
__device__ __forceinline__ void copy_tile16_64_swz(
    Tile16Swz &dst, const uint16_t *base, int row_stride, int row_start, int max_rows, int col_off)
{
  const int tid = threadIdx.x;
  const int seg = tid & 3;
  const int r = tid >> 2; // 0..15
  const int gr = row_start + r;
  const int bytes = (gr < max_rows) ? 16 : 0;
  const uint16_t *src = base + size_t(gr < max_rows ? gr : 0) * row_stride + col_off + seg * 8;
  const int swz_seg = seg ^ ((r >> 1) & 3);
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst.row[r][swz_seg]));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
      :: "r"(addr), "l"(src), "r"(bytes) : "memory");
}

// 128 threads copy ONE 32x32 BF16 tile into XOR-swizzled Tile32Swz (1 cp.async/thread).
__device__ __forceinline__ void copy_tile32_128_swz(
    Tile32Swz &dst, const uint16_t *base, int row_stride, int row_start, int max_rows, int col_off)
{
  const int tid = threadIdx.x;
  const int r = tid >> 2;  // 0..31
  const int seg = tid & 3;
  const int gr = row_start + r;
  const int bytes = (gr < max_rows) ? 16 : 0;
  const uint16_t *src = base + size_t(gr < max_rows ? gr : 0) * row_stride + col_off + seg * 8;
  const int swz_seg = seg ^ ((r >> 1) & 3);
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst.row[r][swz_seg]));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
      :: "r"(addr), "l"(src), "r"(bytes) : "memory");
}

// 128 threads copy a 64x32 BF16 tile into 4 warp-owned XOR-swizzled Tile16Swz (2 cp.async/thread).
__device__ __forceinline__ void copy_x64_128_swz(
    Tile16Swz dst[4], const uint16_t *base, int row_stride, int row_start, int max_rows, int col_off)
{
  const int tid = threadIdx.x;
  const int seg = tid & 3;
  const int col8 = seg * 8;
  #pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int r64 = (tid >> 2) + rep * 32; // 0..63
    const int mw = r64 >> 4;               // 0..3
    const int r16 = r64 & 15;              // 0..15
    const int gr = row_start + r64;
    const int bytes = (gr < max_rows) ? 16 : 0;
    const uint16_t *src = base + size_t(gr < max_rows ? gr : 0) * row_stride + col_off + col8;
    const int swz_seg = seg ^ ((r16 >> 1) & 3);
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst[mw].row[r16][swz_seg]));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(addr), "l"(src), "r"(bytes) : "memory");
  }
}

// Unpack 32 Wave32 5-bit signed integer weights (u - 16) into XOR-swizzled Tile32Swz row (4 STS.128).
// Zero I2FP, zero FFMA, zero F2FP; scale sc is applied in full FP32 after each 32-col chunk MMA!
__device__ __forceinline__ void unpack_b5c_row_swz(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    int lane, uint4 *__restrict__ dst_row)
{
  const int row_swz = (lane >> 1) & 3;
  auto store_seg8 = [&](int seg, uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                        uint32_t u4, uint32_t u5, uint32_t u6, uint32_t u7) {
    dst_row[seg ^ row_swz] = make_uint4(
        u5_pair_to_bf16x2(u0, u1), u5_pair_to_bf16x2(u2, u3),
        u5_pair_to_bf16x2(u4, u5), u5_pair_to_bf16x2(u6, u7));
  };

  const uint32_t u6  = (w0 >> 30) | ((w1 & 7u) << 2);
  const uint32_t u12 = (w1 >> 28) | ((w2 & 1u) << 4);
  const uint32_t u19 = (w2 >> 31) | ((w3 & 15u) << 1);
  const uint32_t u25 = (w3 >> 29) | ((w4 & 3u) << 3);

  store_seg8(0, (w0 >> 0) & 31u, (w0 >> 5) & 31u, (w0 >> 10) & 31u, (w0 >> 15) & 31u,
                (w0 >> 20) & 31u, (w0 >> 25) & 31u, u6, (w1 >> 3) & 31u);
  store_seg8(1, (w1 >> 8) & 31u, (w1 >> 13) & 31u, (w1 >> 18) & 31u, (w1 >> 23) & 31u,
                u12, (w2 >> 1) & 31u, (w2 >> 6) & 31u, (w2 >> 11) & 31u);
  store_seg8(2, (w2 >> 16) & 31u, (w2 >> 21) & 31u, (w2 >> 26) & 31u, u19,
                (w3 >> 4) & 31u, (w3 >> 9) & 31u, (w3 >> 14) & 31u, (w3 >> 19) & 31u);
  store_seg8(3, (w3 >> 24) & 31u, u25, (w4 >> 2) & 31u, (w4 >> 7) & 31u,
                (w4 >> 12) & 31u, (w4 >> 17) & 31u, (w4 >> 22) & 31u, (w4 >> 27) & 31u);
}

// Accumulate 16x32 x 32x32 unscaled MMA chunk and apply per-row FP32 chunk scale sc_row[32].
__device__ __forceinline__ void accumulate16_scaled_swz(
    float4 (&acc)[4], const Tile16Swz &x, const Tile32Swz &w, const float *__restrict__ sc_row)
{
  const int lane = threadIdx.x & 31;
  const int xm = lane & 15;
  const int xm_swz = (xm >> 1) & 3;
  const int wn0 = 8 * (lane >> 4) + (lane & 7);
  const int wn0_swz = (wn0 >> 1) & 3;
  const int wn1 = 16 + wn0;
  const int wn1_swz = (wn1 >> 1) & 3;
  const int x_sub = lane >> 4;
  const int w_sub = (lane >> 3) & 1;

  float4 tmp[4] = {};
  #pragma unroll
  for (int kseg = 0; kseg < 4; kseg += 2) {
    const uint4 a0 = load4_u4(&x.row[xm][(kseg + x_sub) ^ xm_swz]);
    const uint4 b0 = load4_u4(&w.row[wn0][(kseg + w_sub) ^ wn0_swz]);
    madd(tmp[0], a0, b0.x, b0.y);
    madd(tmp[1], a0, b0.z, b0.w);
    const uint4 b1 = load4_u4(&w.row[wn1][(kseg + w_sub) ^ wn1_swz]);
    madd(tmp[2], a0, b1.x, b1.y);
    madd(tmp[3], a0, b1.z, b1.w);
  }
  const int n_lane = (lane & 3) * 2;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 s = *reinterpret_cast<const float2 *>(sc_row + j * 8 + n_lane);
    acc[j].x = fmaf(tmp[j].x, s.x, acc[j].x);
    acc[j].y = fmaf(tmp[j].y, s.y, acc[j].y);
    acc[j].z = fmaf(tmp[j].z, s.x, acc[j].z);
    acc[j].w = fmaf(tmp[j].w, s.y, acc[j].w);
  }
}

// Accumulate 32x32 x 32x32 unscaled MMA chunk with register-broadcast FP32 chunk scale `my_sc`
// (lane l holds row l's scale; eliminates sm.sc SMEM & LDS completely in M<=32 mode!).
__device__ __forceinline__ void accumulate32_scaled_reg_swz(
    float4 (&acc)[2][4], const Tile32Swz &x, const Tile32Swz &w,
    float my_sc, bool second)
{
  const int lane = threadIdx.x & 31;
  const int xm0 = lane & 15;
  const int xm0_swz = (xm0 >> 1) & 3;
  const int xm1 = 16 + xm0;
  const int xm1_swz = (xm1 >> 1) & 3;
  const int x_sub = lane >> 4;
  const int w_sub = (lane >> 3) & 1;
  const int n_lane = (lane & 3) * 2;

  const uint4 a0_k0 = load4_u4(&x.row[xm0][(0 + x_sub) ^ xm0_swz]);
  const uint4 a0_k1 = load4_u4(&x.row[xm0][(2 + x_sub) ^ xm0_swz]);
  uint4 a1_k0{}, a1_k1{};
  if (second) {
    a1_k0 = load4_u4(&x.row[xm1][(0 + x_sub) ^ xm1_swz]);
    a1_k1 = load4_u4(&x.row[xm1][(2 + x_sub) ^ xm1_swz]);
  }

  #pragma unroll
  for (int nh = 0; nh < 2; ++nh) {
    const int wn = nh * 16 + 8 * (lane >> 4) + (lane & 7);
    const int wn_swz = (wn >> 1) & 3;
    float4 t00 = {}, t01 = {}, t10 = {}, t11 = {};
    const uint4 bk0 = load4_u4(&w.row[wn][(0 + w_sub) ^ wn_swz]);
    madd(t00, a0_k0, bk0.x, bk0.y);
    madd(t01, a0_k0, bk0.z, bk0.w);
    if (second) {
      madd(t10, a1_k0, bk0.x, bk0.y);
      madd(t11, a1_k0, bk0.z, bk0.w);
    }
    const uint4 bk1 = load4_u4(&w.row[wn][(2 + w_sub) ^ wn_swz]);
    madd(t00, a0_k1, bk1.x, bk1.y);
    madd(t01, a0_k1, bk1.z, bk1.w);
    if (second) {
      madd(t10, a1_k1, bk1.x, bk1.y);
      madd(t11, a1_k1, bk1.z, bk1.w);
    }
    const int r0 = nh * 16 + n_lane;
    const float s0x = __shfl_sync(0xFFFFFFFFu, my_sc, r0);
    const float s0y = __shfl_sync(0xFFFFFFFFu, my_sc, r0 + 1);
    const float s1x = __shfl_sync(0xFFFFFFFFu, my_sc, r0 + 8);
    const float s1y = __shfl_sync(0xFFFFFFFFu, my_sc, r0 + 9);
    acc[0][nh * 2 + 0].x = fmaf(t00.x, s0x, acc[0][nh * 2 + 0].x);
    acc[0][nh * 2 + 0].y = fmaf(t00.y, s0y, acc[0][nh * 2 + 0].y);
    acc[0][nh * 2 + 0].z = fmaf(t00.z, s0x, acc[0][nh * 2 + 0].z);
    acc[0][nh * 2 + 0].w = fmaf(t00.w, s0y, acc[0][nh * 2 + 0].w);
    acc[0][nh * 2 + 1].x = fmaf(t01.x, s1x, acc[0][nh * 2 + 1].x);
    acc[0][nh * 2 + 1].y = fmaf(t01.y, s1y, acc[0][nh * 2 + 1].y);
    acc[0][nh * 2 + 1].z = fmaf(t01.z, s1x, acc[0][nh * 2 + 1].z);
    acc[0][nh * 2 + 1].w = fmaf(t01.w, s1y, acc[0][nh * 2 + 1].w);
    if (second) {
      acc[1][nh * 2 + 0].x = fmaf(t10.x, s0x, acc[1][nh * 2 + 0].x);
      acc[1][nh * 2 + 0].y = fmaf(t10.y, s0y, acc[1][nh * 2 + 0].y);
      acc[1][nh * 2 + 0].z = fmaf(t10.z, s0x, acc[1][nh * 2 + 0].z);
      acc[1][nh * 2 + 0].w = fmaf(t10.w, s0y, acc[1][nh * 2 + 0].w);
      acc[1][nh * 2 + 1].x = fmaf(t11.x, s1x, acc[1][nh * 2 + 1].x);
      acc[1][nh * 2 + 1].y = fmaf(t11.y, s1y, acc[1][nh * 2 + 1].y);
      acc[1][nh * 2 + 1].z = fmaf(t11.z, s1x, acc[1][nh * 2 + 1].z);
      acc[1][nh * 2 + 1].w = fmaf(t11.w, s1y, acc[1][nh * 2 + 1].w);
    }
  }
}

// Plain BF16 MMA helpers for glue kernels (router / mg_down / mg_apply).
__device__ __forceinline__ void accumulate16_swz(
    float4 (&acc)[4], const Tile16Swz &x, const Tile32Swz &w)
{
  const int lane = threadIdx.x & 31;
  const int xm = lane & 15;
  const int xm_swz = (xm >> 1) & 3;
  const int wn0 = 8 * (lane >> 4) + (lane & 7);
  const int wn0_swz = (wn0 >> 1) & 3;
  const int wn1 = 16 + wn0;
  const int wn1_swz = (wn1 >> 1) & 3;
  const int x_sub = lane >> 4;
  const int w_sub = (lane >> 3) & 1;

  #pragma unroll
  for (int kseg = 0; kseg < 4; kseg += 2) {
    const uint4 a0 = load4_u4(&x.row[xm][(kseg + x_sub) ^ xm_swz]);
    const uint4 b0 = load4_u4(&w.row[wn0][(kseg + w_sub) ^ wn0_swz]);
    madd(acc[0], a0, b0.x, b0.y);
    madd(acc[1], a0, b0.z, b0.w);
    const uint4 b1 = load4_u4(&w.row[wn1][(kseg + w_sub) ^ wn1_swz]);
    madd(acc[2], a0, b1.x, b1.y);
    madd(acc[3], a0, b1.z, b1.w);
  }
}

__device__ __forceinline__ void accumulate32_swz(
    float4 (&acc)[2][4], const Tile32Swz &x, const Tile32Swz &w, bool second)
{
  const int lane = threadIdx.x & 31;
  const int xm0 = lane & 15;
  const int xm0_swz = (xm0 >> 1) & 3;
  const int xm1 = 16 + xm0;
  const int xm1_swz = (xm1 >> 1) & 3;
  const int wn0 = 8 * (lane >> 4) + (lane & 7);
  const int wn0_swz = (wn0 >> 1) & 3;
  const int wn1 = 16 + wn0;
  const int wn1_swz = (wn1 >> 1) & 3;
  const int x_sub = lane >> 4;
  const int w_sub = (lane >> 3) & 1;

  #pragma unroll
  for (int kseg = 0; kseg < 4; kseg += 2) {
    const uint4 a0 = load4_u4(&x.row[xm0][(kseg + x_sub) ^ xm0_swz]);
    uint4 a1{};
    if (second) a1 = load4_u4(&x.row[xm1][(kseg + x_sub) ^ xm1_swz]);
    const uint4 b0 = load4_u4(&w.row[wn0][(kseg + w_sub) ^ wn0_swz]);
    madd(acc[0][0], a0, b0.x, b0.y);
    madd(acc[0][1], a0, b0.z, b0.w);
    if (second) {
      madd(acc[1][0], a1, b0.x, b0.y);
      madd(acc[1][1], a1, b0.z, b0.w);
    }
    const uint4 b1 = load4_u4(&w.row[wn1][(kseg + w_sub) ^ wn1_swz]);
    madd(acc[0][2], a0, b1.x, b1.y);
    madd(acc[0][3], a0, b1.z, b1.w);
    if (second) {
      madd(acc[1][2], a1, b1.x, b1.y);
      madd(acc[1][3], a1, b1.z, b1.w);
    }
  }
}

// Core 4-warp TILE_M=64, TILE_N=32, K_STEP=128 b5c MMA body shared by linear & multi5.
// - left <= 32 (S=16, S=32): 4-way in-CTA K-split over m0..m0+left-1 (1 barrier/128 cols!).
// - left > 32  (S=64, S=128): 4-warp M-only (4 warps x 16 M-rows = 64 rows; 16-reg acc[4],
//   zero epilogue SMEM reduction, all 4 warps share unpacked weights cc+0..3!).
template <int SK>
__device__ __forceinline__ void run_b5c_mma_rg(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    float *__restrict__ part_y,      // [B, SK, rows] if SK > 1
    uint16_t *__restrict__ out_bf16, // [B, rows] if SK == 1 && !out_f32
    float *__restrict__ out_f32,     // [B, rows] if SK == 1 && out_f32
    int B, int rows, int cols, int m0, int rg, int sp, float softcap_val)
{
  const int rem = B - m0;
  if (rem <= 0) return;
  const int left = (rem < B5C_TILE_M) ? rem : B5C_TILE_M;
  const int row_lim = m0 + left;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int chunks = cols / 32;
  const int c_per_sp = (chunks + SK - 1) / SK;
  const int cc_start = sp * c_per_sp;
  const int cc_end = (cc_start + c_per_sp < chunks) ? (cc_start + c_per_sp) : chunks;
  if (cc_start >= cc_end) {
    if constexpr (SK > 1) {
      // Zero-write empty splits so downstream reductions never read uninitialized partials.
      const int total_out = left * 32;
      for (int idx = tid; idx < total_out; idx += B5C_THREADS) {
        const int row_m = idx >> 5;
        const int n = rg * 32 + (idx & 31);
        if (n < rows) part_y[(size_t(m0 + row_m) * SK + sp) * rows + n] = 0.0f;
      }
    }
    return;
  }

  const uint32_t *wbase = words + size_t(rg) * chunks * 5 * 32 + lane;
  const __half *sbase = scales + size_t(rg) * chunks * 32 + lane;

  __shared__ SharedB5C sm;

  // Preload initial chunk bitplanes + scale for this warp (cc_start + warp).
  uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0, w4 = 0;
  float sc = 0.0f;
  if (cc_start + warp < cc_end) {
    const uint32_t *wp = wbase + size_t(cc_start + warp) * (5 * 32);
    w0 = __ldg(&wp[0]); w1 = __ldg(&wp[32]); w2 = __ldg(&wp[64]); w3 = __ldg(&wp[96]); w4 = __ldg(&wp[128]);
    sc = __half2float(__ldg(&sbase[size_t(cc_start + warp) * 32]));
  }

  const bool m64 = (left > 32);
  if (!m64) {
    float4 acc[2][4] = {};
    const bool second = (left > 16);
    int buf = 0;

    #pragma unroll 1
    for (int cc = cc_start; cc < cc_end; cc += 4) {
      const int next_cc = cc + 4;
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (cc + k < cc_end)
          copy_tile32_128_swz(sm.m32.x32[buf][k], x_bf16, cols, m0, row_lim, (cc + k) * 32);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");

      uint32_t nw0 = 0, nw1 = 0, nw2 = 0, nw3 = 0, nw4 = 0;
      float nsc = 0.0f;
      if (next_cc + warp < cc_end) {
        const uint32_t *nwp = wbase + size_t(next_cc + warp) * (5 * 32);
        nw0 = __ldg(&nwp[0]); nw1 = __ldg(&nwp[32]); nw2 = __ldg(&nwp[64]); nw3 = __ldg(&nwp[96]); nw4 = __ldg(&nwp[128]);
        nsc = __half2float(__ldg(&sbase[size_t(next_cc + warp) * 32]));
      }

      if (cc + warp < cc_end)
        unpack_b5c_row_swz(w0, w1, w2, w3, w4, lane, sm.m32.w[warp].row[lane]);

      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
      if (cc + warp < cc_end) {
        accumulate32_scaled_reg_swz(acc, sm.m32.x32[buf][warp], sm.m32.w[warp], sc, second);
        __syncwarp();
      }

      w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
      buf ^= 1;
    }

    // Merge 4 K-warps via sm.red (barrier ensures all warps finished reading sm.m32).
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row_m = (lane >> 2) + 8 * r;
      if (row_m < left) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float4 f = acc[r >> 1][j];
          const int col_n = j * 8 + (lane & 3) * 2;
          sm.red[warp][row_m][col_n]     = (r & 1) ? f.z : f.x;
          sm.red[warp][row_m][col_n + 1] = (r & 1) ? f.w : f.y;
        }
      }
    }
    __syncthreads();

    const int total_out = left * 32;
    for (int idx = tid; idx < total_out; idx += B5C_THREADS) {
      const int row_m = idx >> 5;
      const int col_n = idx & 31;
      const int n = rg * 32 + col_n;
      if (n < rows) {
        float v = (sm.red[0][row_m][col_n] + sm.red[1][row_m][col_n])
                + (sm.red[2][row_m][col_n] + sm.red[3][row_m][col_n]);
        const int gm = m0 + row_m;
        if constexpr (SK > 1) {
          part_y[(size_t(gm) * SK + sp) * rows + n] = v;
        } else {
          if (softcap_val > 0.0f) v = tanhf(v / softcap_val) * softcap_val;
          if (out_f32) out_f32[size_t(gm) * rows + n] = v;
          else         out_bf16[size_t(gm) * rows + n] = f32_to_bf16_u16(v);
        }
      }
    }
  } else {
    // M64 mode (left in 33..64): 4 warps each own 16 M-rows -> acc[4] (16 regs), zero K-reduce!
    // 3-stage single-chunk x64[3][4] ring buffer (12 KB) keeps total SharedB5C <= 24 KiB (4 CTAs/SM).
    float4 acc[4] = {};
    const int my_m0 = m0 + warp * 16;
    const int my_left = (row_lim > my_m0) ? ((row_lim - my_m0 < 16) ? (row_lim - my_m0) : 16) : 0;

    // Pre-issue X for cc_start into sm.m64.x64[0].
    copy_x64_128_swz(sm.m64.x64[0], x_bf16, cols, m0, row_lim, cc_start * 32);
    asm volatile("cp.async.commit_group;" ::: "memory");
    int xbuf = 0;

    #pragma unroll 1
    for (int cc = cc_start; cc < cc_end; cc += 4) {
      const int next_cc = cc + 4;
      if (cc + warp < cc_end) {
        unpack_b5c_row_swz(w0, w1, w2, w3, w4, lane, sm.m64.w[warp].row[lane]);
        sm.m64.sc[warp][lane] = sc;
      }

      uint32_t nw0 = 0, nw1 = 0, nw2 = 0, nw3 = 0, nw4 = 0;
      float nsc = 0.0f;
      if (next_cc + warp < cc_end) {
        const uint32_t *nwp = wbase + size_t(next_cc + warp) * (5 * 32);
        nw0 = __ldg(&nwp[0]); nw1 = __ldg(&nwp[32]); nw2 = __ldg(&nwp[64]); nw3 = __ldg(&nwp[96]); nw4 = __ldg(&nwp[128]);
        nsc = __half2float(__ldg(&sbase[size_t(next_cc + warp) * 32]));
      }

      #pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int nxt = (xbuf == 2) ? 0 : (xbuf + 1);
        const int nc = cc + sub + 1;
        if (nc < cc_end)
          copy_x64_128_swz(sm.m64.x64[nxt], x_bf16, cols, m0, row_lim, nc * 32);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (my_left > 0 && (cc + sub) < cc_end)
          accumulate16_scaled_swz(acc, sm.m64.x64[xbuf][warp], sm.m64.w[sub], sm.m64.sc[sub]);
        xbuf = nxt;
      }

      if (next_cc < cc_end) __syncthreads();
      w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3; w4 = nw4; sc = nsc;
    }

    asm volatile("cp.async.wait_group 0;" ::: "memory");

    // Direct register-to-global epilogue (explicit inline loop avoids array-ref stack lowering!).
    const bool even_rows = ((rows & 1) == 0);
    if (my_left > 0) {
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row_m = (lane >> 2) + 8 * r;
        if (row_m >= my_left) continue;
        const int gm = my_m0 + row_m;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float4 f = acc[j];
          const int n = rg * 32 + j * 8 + (lane & 3) * 2;
          float v0 = r ? f.z : f.x;
          float v1 = r ? f.w : f.y;
          if constexpr (SK > 1) {
            float *dst = part_y + (size_t(gm) * SK + sp) * rows + n;
            if (even_rows && n + 1 < rows) {
              *reinterpret_cast<float2 *>(dst) = make_float2(v0, v1);
            } else {
              if (n < rows) dst[0] = v0;
              if (n + 1 < rows) dst[1] = v1;
            }
          } else {
            if (softcap_val > 0.0f) {
              v0 = tanhf(v0 / softcap_val) * softcap_val;
              v1 = tanhf(v1 / softcap_val) * softcap_val;
            }
            if (out_f32) {
              float *dst = out_f32 + size_t(gm) * rows + n;
              if (even_rows && n + 1 < rows) {
                *reinterpret_cast<float2 *>(dst) = make_float2(v0, v1);
              } else {
                if (n < rows) dst[0] = v0;
                if (n + 1 < rows) dst[1] = v1;
              }
            } else {
              uint16_t *dst = out_bf16 + size_t(gm) * rows + n;
              if (even_rows && n + 1 < rows) {
                uint32_t p = uint32_t(f32_to_bf16_u16(v0)) | (uint32_t(f32_to_bf16_u16(v1)) << 16);
                *reinterpret_cast<uint32_t *>(dst) = p;
              } else {
                if (n < rows) dst[0] = f32_to_bf16_u16(v0);
                if (n + 1 < rows) dst[1] = f32_to_bf16_u16(v1);
              }
            }
          }
        }
      }
    }
  }
}

#endif // __CUDA_ARCH__ >= 800

// 1. Single-matrix packed 5-bit b5c -> BF16 MMA (wo with SK=4, unembed with SK=1).
template <int SK = 1>
__global__ __launch_bounds__(B5C_THREADS, 4) void b5c_mma_linear_kernel(
    const uint32_t *__restrict__ words,
    const __half *__restrict__ scales,
    const uint16_t *__restrict__ x_bf16,
    float *__restrict__ part_y,
    uint16_t *__restrict__ out_bf16,
    float *__restrict__ out_f32,
    int B, int rows, int cols, float softcap_val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int m0 = blockIdx.x * B5C_TILE_M;
  const int rg = blockIdx.y;
  const int sp = (SK > 1) ? blockIdx.z : 0;
  const int rgs_total = (rows + 31) / 32;
  if (rg >= rgs_total || m0 >= B) return;
  run_b5c_mma_rg<SK>(words, scales, x_bf16, part_y, out_bf16, out_f32,
                     B, rows, cols, m0, rg, sp, softcap_val);
#endif
}

// 2. Fused Multi-5 packed 5-bit b5c -> BF16 MMA (wq/wk/wv/wr/gate in ONE launch, ZERO reduce!).
__global__ __launch_bounds__(B5C_THREADS, 4) void b5c_mma_multi5_kernel(
    B5CMulti5Desc desc, int B)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int m0 = blockIdx.x * B5C_TILE_M;
  const int g_rg = blockIdx.y;
  if (g_rg >= desc.total_rgs || m0 >= B) return;

  int idx = 0;
  #pragma unroll
  for (int i = 0; i < 5; ++i) {
    if (i < desc.count && g_rg >= desc.items[i].rg_start && g_rg < desc.items[i].rg_end)
      idx = i;
  }
  const B5CProjItem it = desc.items[idx];
  const int rg = g_rg - it.rg_start;
  run_b5c_mma_rg<1>(it.words, it.scales, it.x_bf16, nullptr, it.out_bf16, nullptr,
                    B, it.rows, desc.cols, m0, rg, 0, 0.0f);
#endif
}

// 3. Split-K BF16 Tensor Core MMA for Router Scores [B, H] @ [128, H]^T -> part_scores [SK, B, 128].
template <int SK = ROUTER_SK>
__global__ __launch_bounds__(GLUE_THREADS, 6) void bf16_router_scores_mma_sk_kernel(
    const uint16_t *__restrict__ x_bf16,   // [B, H]
    const uint16_t *__restrict__ w_bf16,   // [128, H]
    float *__restrict__ part_scores,       // [SK, B, 128]
    int B, int H)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int m0 = blockIdx.x * GLUE_TILE_M;
  const int rem = B - m0;
  if (rem <= 0) return;
  const int left = (rem < GLUE_TILE_M) ? rem : GLUE_TILE_M;
  const int n0 = blockIdx.y * GLUE_TILE_N; // 0 or 64
  const int sp = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int chunks = H / 32;
  const int c_per_sp = (chunks + SK - 1) / SK;
  const int cc_start = sp * c_per_sp;
  const int cc_end = (cc_start + c_per_sp < chunks) ? (cc_start + c_per_sp) : chunks;
  if (cc_start >= cc_end) return;

  __shared__ SharedGlue16 sm;
  float4 acc[4] = {};

  copy_tile16_64_swz(sm.x[0], x_bf16, H, m0, B, cc_start * 32);
  copy_tile32_64_swz(sm.w[0][0], w_bf16, H, n0,      128, cc_start * 32);
  copy_tile32_64_swz(sm.w[0][1], w_bf16, H, n0 + 32, 128, cc_start * 32);
  asm volatile("cp.async.commit_group;" ::: "memory");

  int buf = 0;
  #pragma unroll 1
  for (int cc = cc_start; cc < cc_end; ++cc) {
    const int nbuf = (buf == 2) ? 0 : (buf + 1);
    if (cc + 1 < cc_end) {
      copy_tile16_64_swz(sm.x[nbuf], x_bf16, H, m0, B, (cc + 1) * 32);
      copy_tile32_64_swz(sm.w[nbuf][0], w_bf16, H, n0,      128, (cc + 1) * 32);
      copy_tile32_64_swz(sm.w[nbuf][1], w_bf16, H, n0 + 32, 128, (cc + 1) * 32);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    accumulate16_swz(acc, sm.x[buf], sm.w[buf][warp]);
    buf = nbuf;
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");

  float *dst = part_scores + size_t(sp) * B * 128;
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row_m = (lane >> 2) + 8 * r;
    if (row_m >= left) continue;
    const int gm = m0 + row_m;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 f = acc[j];
      const int n = n0 + warp * 32 + j * 8 + (lane & 3) * 2;
      float v0 = r ? f.z : f.x;
      float v1 = r ? f.w : f.y;
      *reinterpret_cast<float2 *>(dst + size_t(gm) * 128 + n) = make_float2(v0, v1);
    }
  }
#endif
}

struct MGBatch3Desc {
  const uint16_t *w_dn[3];
  const uint16_t *w_fg[3];
  const uint16_t *w_gg[3];
  const float *x_f32[3];
  const float *msg_f32[3];
  const uint16_t *norm_w[3];
  uint16_t *out_bf16[3];
  int count;
};

// 4. Split-K BF16 Tensor Core MMA for MessageGate Down: [B, 2H] @ [64, 2H]^T -> part_lr [count, SK, B, 64].
template <int SK = MG_DOWN_SK>
__global__ __launch_bounds__(GLUE_THREADS, 6) void bf16_mg_down_mma_sk_kernel(
    MGBatch3Desc desc,
    const uint16_t *__restrict__ cat_bf16_base, // [count, B, 2H]
    float *__restrict__ part_lr_base,           // [count, SK, B, 64]
    int B, int K)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int ci = blockIdx.z;
  if (ci >= desc.count) return;
  const int m0 = blockIdx.x * GLUE_TILE_M;
  const int rem = B - m0;
  if (rem <= 0) return;
  const int left = (rem < GLUE_TILE_M) ? rem : GLUE_TILE_M;
  const int sp = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int chunks = K / 32;
  const int c_per_sp = (chunks + SK - 1) / SK;
  const int cc_start = sp * c_per_sp;
  const int cc_end = (cc_start + c_per_sp < chunks) ? (cc_start + c_per_sp) : chunks;
  if (cc_start >= cc_end) return;

  const uint16_t *x_bf16 = cat_bf16_base + size_t(ci) * B * K;
  const uint16_t *w_bf16 = desc.w_dn[ci];

  __shared__ SharedGlue16 sm;
  float4 acc[4] = {};

  copy_tile16_64_swz(sm.x[0], x_bf16, K, m0, B, cc_start * 32);
  copy_tile32_64_swz(sm.w[0][0], w_bf16, K, 0,  64, cc_start * 32);
  copy_tile32_64_swz(sm.w[0][1], w_bf16, K, 32, 64, cc_start * 32);
  asm volatile("cp.async.commit_group;" ::: "memory");

  int buf = 0;
  #pragma unroll 1
  for (int cc = cc_start; cc < cc_end; ++cc) {
    const int nbuf = (buf == 2) ? 0 : (buf + 1);
    if (cc + 1 < cc_end) {
      copy_tile16_64_swz(sm.x[nbuf], x_bf16, K, m0, B, (cc + 1) * 32);
      copy_tile32_64_swz(sm.w[nbuf][0], w_bf16, K, 0,  64, (cc + 1) * 32);
      copy_tile32_64_swz(sm.w[nbuf][1], w_bf16, K, 32, 64, (cc + 1) * 32);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    accumulate16_swz(acc, sm.x[buf], sm.w[buf][warp]);
    buf = nbuf;
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");

  float *dst = part_lr_base + (size_t(ci) * SK + sp) * B * 64;
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row_m = (lane >> 2) + 8 * r;
    if (row_m >= left) continue;
    const int gm = m0 + row_m;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 f = acc[j];
      const int n = warp * 32 + j * 8 + (lane & 3) * 2;
      float v0 = r ? f.z : f.x;
      float v1 = r ? f.w : f.y;
      *reinterpret_cast<float2 *>(dst + size_t(gm) * 64 + n) = make_float2(v0, v1);
    }
  }
#endif
}

// 4b. Dedicated Split-K reduction of part_lr [count, SK, B, 64] -> lr_bf16 [count, B, 64].
// Eliminates 36x redundant SK reductions across all N-tiles of bf16_mg_apply_mma_kernel!
template <int SK = MG_DOWN_SK>
__global__ __launch_bounds__(64) void bf16_mg_reduce_lr_kernel(
    const float *__restrict__ part_lr_base, // [count, SK, B, 64]
    uint16_t *__restrict__ lr_bf16_base,    // [count, B, 64]
    int B, int count)
{
  const int b = blockIdx.x;
  const int ci = blockIdx.y;
  const int k = threadIdx.x; // 0..63
  if (b >= B || ci >= count) return;
  const size_t sp_stride = size_t(B) * 64;
  const float *p = part_lr_base + size_t(ci) * SK * sp_stride + size_t(b) * 64 + k;
  float s = p[0];
  #pragma unroll
  for (int sp = 1; sp < SK; ++sp) s += p[size_t(sp) * sp_stride];
  lr_bf16_base[(size_t(ci) * B + b) * 64 + k] = f32_to_bf16_u16(s);
}

// 5. BF16 Tensor Core MMA for MessageGate Apply:
//    Reads pre-reduced lr_bf16 [count, B, 64] via cp.async, computes fg/gg, and mixes x + msg.
__global__ __launch_bounds__(GLUE_THREADS, 6) void bf16_mg_apply_mma_kernel(
    MGBatch3Desc desc,
    const uint16_t *__restrict__ lr_bf16_base, // [count, B, 64]
    float *__restrict__ out_f32_base,          // [count, B, H]
    int B, int H)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int ci = blockIdx.z;
  if (ci >= desc.count) return;
  const int m0 = blockIdx.x * APPLY_TILE_M;
  const int rem = B - m0;
  if (rem <= 0) return;
  const int left = (rem < APPLY_TILE_M) ? rem : APPLY_TILE_M;
  const int n0 = blockIdx.y * APPLY_TILE_N;
  if (n0 >= H) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool second = (left > 16);

  const uint16_t *lr_ci = lr_bf16_base + size_t(ci) * B * 64;
  const uint16_t *w_fg = desc.w_fg[ci];
  const uint16_t *w_gg = desc.w_gg[ci];
  const float *x_f32 = desc.x_f32[ci];
  const float *msg_f32 = desc.msg_f32[ci];
  float *out_f32 = out_f32_base + size_t(ci) * B * H;

  __shared__ SharedMGApply sm;
  float4 acc_fg[2][4] = {};
  float4 acc_gg[2][4] = {};

  // Load both K=0..31 and K=32..63 chunks of lr_ci upfront via cp.async (2 KB each!).
  copy_tile32_64_swz(sm.x[0], lr_ci, 64, m0, B, 0);
  copy_tile32_64_swz(sm.x[1], lr_ci, 64, m0, B, 32);

  #pragma unroll
  for (int cc = 0; cc < 2; ++cc) {
    copy_tile32_64_swz(sm.w_fg[0], w_fg, 64, n0,      H, cc * 32);
    copy_tile32_64_swz(sm.w_fg[1], w_fg, 64, n0 + 32, H, cc * 32);
    copy_tile32_64_swz(sm.w_gg[0], w_gg, 64, n0,      H, cc * 32);
    copy_tile32_64_swz(sm.w_gg[1], w_gg, 64, n0 + 32, H, cc * 32);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    accumulate32_swz(acc_fg, sm.x[cc], sm.w_fg[warp], second);
    accumulate32_swz(acc_gg, sm.x[cc], sm.w_gg[warp], second);
    if (cc == 0) __syncthreads();
  }

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row_m = (lane >> 2) + 8 * r;
    if (row_m >= left) continue;
    const int gm = m0 + row_m;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 ff = acc_fg[r >> 1][j];
      const float4 gg = acc_gg[r >> 1][j];
      const int n = n0 + warp * 32 + j * 8 + (lane & 3) * 2;
      if (n + 1 < H) {
        size_t off = size_t(gm) * H + n;
        float2 xv = *reinterpret_cast<const float2 *>(x_f32 + off);
        float2 mv = *reinterpret_cast<const float2 *>(msg_f32 + off);
        float fg0 = tanhf((r & 1) ? ff.z : ff.x);
        float fg1 = tanhf((r & 1) ? ff.w : ff.y);
        float gg0 = tanhf((r & 1) ? gg.z : gg.x);
        float gg1 = tanhf((r & 1) ? gg.w : gg.y);
        *reinterpret_cast<float2 *>(out_f32 + off) = make_float2(
            (1.0f - fg0) * xv.x + gg0 * mv.x,
            (1.0f - fg1) * xv.y + gg1 * mv.y);
      }
    }
  }
#endif
}

} // namespace box12_b5c_mma
#endif // !__HIP_PLATFORM_AMD__

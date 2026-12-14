// SPDX-License-Identifier: Apache-2.0
// Grouped Box-12 MoE on SM80+. Keeps 100% packed 2.75-bit Trellis weights in HBM.
// Stage 5e: Register-direct cooperative __shfl_sync MMA-B unpack eliminates the sm.w[WARPS]
// SMEM round-trip (zero STS.128, zero LDSM for W, zero __syncwarp), shrinking static SMEM to
// 18-20 KB (4-5 CTAs/SM = 24-30 warps/SM on SM120) while upgrading b3 (50.9% experts) and
// b4 (24.0% experts) LUTs to 4B-aligned uint32_t (zero 2:1 halfword SMEM bank aliasing) and
// adding a BM=32 busy-expert tile schedule so skewed experts (>16 tokens) unpack weights once.
// Stage 5d's v0 (w6_30k_b2pair) is retained as variant 2 for exact silicon A/B screening.
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#include <atomic>
#include <cstdlib>
namespace box12_mma {
constexpr int H = 2304, INTER = H / 2, TOP_K = 8, EXPERTS = 128;
constexpr int MAX_BM16_TILES = 184; // max sum_u ceil(cnt_u/16) over M<=1024, U<=128
constexpr int MAX_BM32_TILES = 156; // max sum_u ceil(cnt_u/32) over M<=1024, U<=128

// XOR-swizzled BF16 tiles: chunk seg in [0..3] (8 BF16 = 16 B) of row r lives at
// swz_seg = seg ^ ((r >> 1) & 3). Proven 0-bank-conflict across STS.128, cp.async.16,
// and ldmatrix.sync.aligned.m8n8.x4.shared.b16.
struct alignas(16) Tile32Swz {
  uint4 row[32][4]; // 2,048 B
};
struct alignas(16) Tile16Swz {
  uint4 row[16][4]; // 1,024 B
};

// Stage 5e zero-sm.w shared layout: only double-buffered X + 16 KB LUT slab.
//   b2 (24.7%): 4096 x bf16x2 pair LUT in lut32 (16 KB, 16 LDS.U32/warp-chunk, 0 PRMT)
//   b3 (50.9%): 2048 x uint32_t in lut32 (8 KB, 1 entry per 4B bank -> zero halfword aliasing)
//   b4 (24.0%): 4096 x uint32_t in lut32 (16 KB, 1 entry per 4B bank -> zero halfword aliasing)
//   b5 ( 0.5%): 8192 x uint16_t in lut16 (16 KB, stays resident in SMEM)
template <bool BM_32>
struct SharedMmaReg {
  struct alignas(16) XTile {
    uint4 row[BM_32 ? 32 : 16][4];
  } x[2];
  union {
    alignas(16) uint32_t lut32[4096];
    alignas(16) uint16_t lut16[8192];
  } u;
};

static_assert(sizeof(SharedMmaReg<false>) == 18 * 1024); // up to 5 CTAs/SM (18+1 KB = 19 KB)
static_assert(sizeof(SharedMmaReg<true>)  == 20 * 1024); // up to 4 CTAs/SM (20+1 KB = 21 KB)

// 32 rows x 16 BF16 cols = 1,024 B (2 uint4 segments/row).
// Swizzle: swz_s = seg ^ ((r >> 2) & 1) -> proven 0-bank-conflict on STS.128 & ldmatrix.x4.
struct alignas(16) Tile32x16Swz {
  uint4 row[32][2]; // 1,024 B
};

// Stage 7 half-chunk SMEM layout: cuts sm.w in half so 6w fits 24 KB (4 CTAs/SM = 24 warps/SM)
// and 8w fits 26 KB (3 CTAs/SM = 24 warps/SM with 25% fewer CTAs / LUT builds / X reads).
template <int WARPS_T>
struct SharedMmaHalf {
  Tile32x16Swz w[WARPS_T];
  Tile16Swz x[2];
  union {
    alignas(16) uint32_t lut32[4096];
    alignas(16) uint16_t lut16[8192];
  } u;
};
static_assert(sizeof(SharedMmaHalf<6>) == 24 * 1024); // 4 * (24 + 1) = 100 KB -> 4 CTAs/SM
static_assert(sizeof(SharedMmaHalf<8>) == 26 * 1024); // 3 * (26 + 1) =  81 KB -> 3 CTAs/SM

// Stage 5d v0 baseline layout kept as variant 2 for exact silicon A/B comparison.
struct SharedMmaV0 {
  Tile32Swz w[6];
  Tile16Swz x[2];
  union {
    alignas(16) uint32_t lut32[4096];
    alignas(16) uint16_t lut16[8192];
  } u;
};
static_assert(sizeof(SharedMmaV0) == 30 * 1024);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

__device__ __forceinline__ uint32_t pack_bf16x2(float f0, float f1) {
  uint32_t pair;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(f0), "f"(f1));
  return pair;
}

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

template <bool BM_32>
__device__ __forceinline__ void copy_x_swz(
    typename SharedMmaReg<BM_32>::XTile &dst, const uint16_t *src, int size) {
  constexpr int COPY_THREADS = BM_32 ? 128 : 64;
  const int t = threadIdx.x;
  if (t < COPY_THREADS) {
    const int r = t >> 2;
    const int seg = t & 3;
    const int swz_seg = seg ^ ((r >> 1) & 3);
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst.row[r][swz_seg]));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(addr), "l"(src), "r"(size) : "memory");
  }
}

__device__ __forceinline__ void copy_x16_swz(Tile16Swz &dst, const uint16_t *src, int size) {
  const int t = threadIdx.x;
  if (t < 64) {
    const int r = t >> 2;
    const int seg = t & 3;
    const int swz_seg = seg ^ ((r >> 1) & 3);
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&dst.row[r][swz_seg]));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(addr), "l"(src), "r"(size) : "memory");
  }
}

template <bool DOWN>
__device__ __forceinline__ void store_pair(uint16_t *act, float *part_dn,
    int slot, int n, float x, float y, float scale) {
  const float g = x * scale, u = y * scale;
  if constexpr (DOWN) {
    *reinterpret_cast<float2 *>(part_dn + size_t(slot) * H + n) = make_float2(g, u);
  } else {
    const float gate = (4.0f * tanhf(g * 0.25f)) / (1.0f + expf(-g));
    const float up = 25.0f * tanhf(u * 0.04f);
    act[size_t(slot) * INTER + (n >> 1)] = f32_to_bf16_u16(gate * up);
  }
}

// ============================================================================
// Stage 5e Register-Direct MMA-B Helpers
// ============================================================================

template <int THREADS_T>
__device__ __forceinline__ void init_smem_lut_reg(
    int bits, int tid,
    const __half *__restrict__ tbl2, const __half *__restrict__ tbl3,
    const __half *__restrict__ tbl4, const __half *__restrict__ tbl5,
    uint32_t *__restrict__ lut32, uint16_t *__restrict__ lut16) {
  if (bits == 2) {
    const __half2 *g2 = reinterpret_cast<const __half2 *>(tbl2);
    uint4 *dst4 = reinterpret_cast<uint4 *>(lut32);
    for (int s10 = tid; s10 < 1024; s10 += THREADS_T) {
      const float2 a = __half22float2(__ldg(&g2[s10 >> 1]));
      const float2 b = __half22float2(__ldg(&g2[s10 & 511]));
      dst4[s10] = make_uint4(
          pack_bf16x2(a.x, b.x), pack_bf16x2(a.x, b.y),
          pack_bf16x2(a.y, b.x), pack_bf16x2(a.y, b.y));
    }
    return;
  }
  if (bits <= 4) {
    // Store each BF16 entry in its own 4-byte bank (uint32_t) to eliminate 2:1 halfword
    // SMEM bank aliasing across 74.9% of visit-weighted experts (b3=50.9%, b4=24.0%).
    const __half2 *g2 = reinterpret_cast<const __half2 *>(bits == 3 ? tbl3 : tbl4);
    uint2 *dst2 = reinterpret_cast<uint2 *>(lut32);
    const int n_pairs = 256 << (bits - 1);
    for (int i = tid; i < n_pairs; i += THREADS_T) {
      const float2 f = __half22float2(__ldg(&g2[i]));
      const uint32_t packed = pack_bf16x2(f.x, f.y);
      dst2[i] = make_uint2(packed & 0xFFFFu, packed >> 16);
    }
    return;
  }
  // b5 (0.47% experts): 8192 x uint16_t = 16 KB resident in SMEM.
  const __half2 *g2 = reinterpret_cast<const __half2 *>(tbl5);
  uint32_t *dst2 = reinterpret_cast<uint32_t *>(lut16);
  for (int i = tid; i < 4096; i += THREADS_T) {
    const float2 f = __half22float2(__ldg(&g2[i]));
    dst2[i] = pack_bf16x2(f.x, f.y);
  }
}

// Decode adjacent weight pair (grp*8 + 2*t, grp*8 + 2*t + 1) directly into an m16n8k16
// B-operand register (uint32_t bf16x2) for thread `t = lane & 3`, zero SMEM staging.
template <int BITS, int GRP>
__device__ __forceinline__ uint32_t unpack_pair_reg(
    uint32_t rprev, uint32_t rp, uint32_t ra, uint32_t rb, uint32_t rc, uint32_t rd,
    int t, int sh7, int sh6,
    const uint32_t *__restrict__ lut32, const uint16_t *__restrict__ lut16) {
  if constexpr (BITS == 2) {
    uint32_t s10;
    if constexpr (GRP == 0)      s10 = (rprev >> sh6) & 1023u;
    else if constexpr (GRP == 1) s10 = (rp >> (16 + sh6)) & 1023u;
    else if constexpr (GRP == 2) s10 = (rp >> (8 + sh6)) & 1023u;
    else                         s10 = (rp >> sh6) & 1023u;
    const uint32_t lo01 = (ra >> ((3 - GRP) * 8 + sh6)) & 3u;
    return lut32[(s10 << 2) | lo01];
  } else {
    uint32_t hi0, hi1;
    if constexpr (GRP == 0) {
      hi0 = (rprev >> sh7) & 511u;
      hi1 = (rprev >> sh6) & 511u;
    } else if constexpr (GRP == 1) {
      hi0 = (rp >> (16 + sh7)) & 511u;
      hi1 = (rp >> (16 + sh6)) & 511u;
    } else if constexpr (GRP == 2) {
      hi0 = (rp >> (8 + sh7)) & 511u;
      hi1 = (rp >> (8 + sh6)) & 511u;
    } else {
      hi0 = (rp >> sh7) & 511u;
      hi1 = (rp >> sh6) & 511u;
    }

    uint32_t idx0, idx1;
    if constexpr (BITS == 3) {
      const uint32_t w = (GRP < 2) ? ra : rb;
      const uint32_t lo01 = (w >> (((GRP & 1) << 4) + (t << 2))) & 15u;
      idx0 = (hi0 << 2) | (lo01 & 3u);
      idx1 = (hi1 << 2) | (lo01 >> 2);
      return __byte_perm(lut32[idx0], lut32[idx1], 0x5410u);
    } else if constexpr (BITS == 4) {
      uint32_t lo0, lo1;
      if constexpr (GRP == 0) {
        const uint32_t lo01 = (ra >> (6 * t)) & 63u;
        lo0 = lo01 & 7u; lo1 = lo01 >> 3;
      } else if constexpr (GRP == 1) {
        const uint32_t lo01 = (t == 0) ? ((ra >> 24) & 63u) : ((rb >> (6 * (t - 1))) & 63u);
        lo0 = lo01 & 7u; lo1 = lo01 >> 3;
      } else if constexpr (GRP == 2) {
        const uint32_t lo01 = (t < 2) ? ((rb >> (18 + 6 * t)) & 63u) : ((rc >> (6 * (t - 2))) & 63u);
        lo0 = lo01 & 7u; lo1 = lo01 >> 3;
      } else {
        if (t < 3) {
          const uint32_t lo01 = (rc >> (12 + 6 * t)) & 63u;
          lo0 = lo01 & 7u; lo1 = lo01 >> 3;
        } else {
          lo0 = (ra >> 30) | (((rb >> 30) & 1u) << 2);
          lo1 = (rb >> 31) | ((rc >> 30) << 1);
        }
      }
      idx0 = (hi0 << 3) | lo0;
      idx1 = (hi1 << 3) | lo1;
      return __byte_perm(lut32[idx0], lut32[idx1], 0x5410u);
    } else {
      const uint32_t w = (GRP == 0) ? ra : (GRP == 1) ? rb : (GRP == 2) ? rc : rd;
      const uint32_t lo01 = (w >> (t << 3)) & 255u;
      idx0 = (hi0 << 4) | (lo01 & 15u);
      idx1 = (hi1 << 4) | (lo01 >> 4);
      return __byte_perm(uint32_t(lut16[idx0]), uint32_t(lut16[idx1]), 0x5410u);
    }
  }
}

template <int BITS, bool BM_32, bool DOWN>
__device__ __forceinline__ void run_k_loop_reg(
    const TrellisExpertMeta &meta, int rg,
    const uint16_t *__restrict__ x_src, int x_bytes,
    SharedMmaReg<BM_32> &sm, bool has_second,
    float4 (&acc0)[4], float4 (&acc1)[4]) {
  constexpr int K = DOWN ? INTER : H, CHUNKS = K / 32;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int sh7 = 7 - (t << 1);
  const int sh6 = 6 - (t << 1);
  const int xm0 = lane & 15;
  const int xm0_swz = (xm0 >> 1) & 3;
  const int xm1 = 16 + xm0;
  const int xm1_swz = (xm1 >> 1) & 3;
  const int x_sub = lane >> 4;

  const uint32_t *words = meta.words + size_t(rg) * CHUNKS * BITS * 32 + lane;
  uint32_t state = meta.starts[32 * rg + lane];

  // Chunk 0 bitplanes; sm.x[0] was already prefetched during init_smem_lut_reg!
  uint32_t p = __ldg(&words[0]);
  uint32_t a = __ldg(&words[32]);
  uint32_t b = (BITS >= 3) ? __ldg(&words[64]) : 0u;
  uint32_t c = (BITS >= 4) ? __ldg(&words[96]) : 0u;
  uint32_t d = (BITS == 5) ? __ldg(&words[128]) : 0u;

  #pragma unroll 1
  for (int cc = 0; cc < CHUNKS; ++cc) {
    // Overlap next chunk's X cp.async and bitplane LDG with current chunk's unpack + HMMA.
    uint32_t np = 0u, na = 0u, nb = 0u, nc = 0u, nd = 0u;
    if (cc + 1 < CHUNKS) {
      copy_x_swz<BM_32>(sm.x[(cc + 1) & 1], x_src + 32 * (cc + 1), x_bytes);
      asm volatile("cp.async.commit_group;" ::: "memory");
      const uint32_t *nwp = words + size_t(cc + 1) * (BITS * 32);
      np = __ldg(&nwp[0]);
      na = __ldg(&nwp[32]);
      if constexpr (BITS >= 3) nb = __ldg(&nwp[64]);
      if constexpr (BITS >= 4) nc = __ldg(&nwp[96]);
      if constexpr (BITS == 5) nd = __ldg(&nwp[128]);
    }

    const auto &xb = sm.x[cc & 1];
    const uint4 a0_k0 = load4_u4(&xb.row[xm0][(0 + x_sub) ^ xm0_swz]);
    const uint4 a0_k1 = load4_u4(&xb.row[xm0][(2 + x_sub) ^ xm0_swz]);
    uint4 a1_k0{}, a1_k1{};
    if constexpr (BM_32) {
      if (has_second) {
        a1_k0 = load4_u4(&xb.row[xm1][(0 + x_sub) ^ xm1_swz]);
        a1_k1 = load4_u4(&xb.row[xm1][(2 + x_sub) ^ xm1_swz]);
      }
    }

    const uint32_t prev_p = (state << 8) | (p >> 24);
    state = p;

    #pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
      const int src_lane = (ns << 3) | g;
      const uint32_t rprev = __shfl_sync(0xFFFFFFFFu, prev_p, src_lane);
      const uint32_t rp    = __shfl_sync(0xFFFFFFFFu, p, src_lane);
      const uint32_t ra    = __shfl_sync(0xFFFFFFFFu, a, src_lane);
      const uint32_t rb    = (BITS >= 3) ? __shfl_sync(0xFFFFFFFFu, b, src_lane) : 0u;
      const uint32_t rc    = (BITS >= 4) ? __shfl_sync(0xFFFFFFFFu, c, src_lane) : 0u;
      const uint32_t rd    = (BITS == 5) ? __shfl_sync(0xFFFFFFFFu, d, src_lane) : 0u;

      const uint32_t b00 = unpack_pair_reg<BITS, 0>(rprev, rp, ra, rb, rc, rd, t, sh7, sh6, sm.u.lut32, sm.u.lut16);
      const uint32_t b01 = unpack_pair_reg<BITS, 1>(rprev, rp, ra, rb, rc, rd, t, sh7, sh6, sm.u.lut32, sm.u.lut16);
      madd(acc0[ns], a0_k0, b00, b01);
      if constexpr (BM_32) {
        if (has_second) madd(acc1[ns], a1_k0, b00, b01);
      }

      const uint32_t b10 = unpack_pair_reg<BITS, 2>(rprev, rp, ra, rb, rc, rd, t, sh7, sh6, sm.u.lut32, sm.u.lut16);
      const uint32_t b11 = unpack_pair_reg<BITS, 3>(rprev, rp, ra, rb, rc, rd, t, sh7, sh6, sm.u.lut32, sm.u.lut16);
      madd(acc0[ns], a0_k1, b10, b11);
      if constexpr (BM_32) {
        if (has_second) madd(acc1[ns], a1_k1, b10, b11);
      }
    }

    if (cc + 1 < CHUNKS) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }
    p = np; a = na; b = nb; c = nc; d = nd;
  }
}

// ============================================================================
// Stage 5d v0 Reference Helpers (kept as variant 2 for exact silicon A/B)
// ============================================================================

template <int BITS>
__device__ __forceinline__ uint32_t index_single_v0(uint32_t prev_p, uint32_t p,
    uint32_t a, uint32_t b, uint32_t c, uint32_t d, int j) {
  const uint32_t hi = (j < 8 ? (prev_p >> (7 - j)) : (p >> (31 - j))) & 511u;
  uint32_t lo;
  if constexpr (BITS == 2) {
    lo = (a >> (31 - j)) & 1u;
  } else if constexpr (BITS == 3) {
    lo = ((j < 16 ? a : b) >> (2 * (j & 15))) & 3u;
  } else if constexpr (BITS == 4) {
    if (j == 30) lo = (a >> 30) | (((b >> 30) & 1u) << 2);
    else if (j == 31) lo = (b >> 31) | ((c >> 30) << 1);
    else lo = ((j < 10 ? a : j < 20 ? b : c) >> (3 * (j % 10))) & 7u;
  } else {
    lo = ((j < 8 ? a : j < 16 ? b : j < 24 ? c : d) >> (4 * (j & 7))) & 15u;
  }
  return (hi << (BITS - 1)) | lo;
}

// Stage 5d fast LUT init: 16 KB bf16x2 pair-LUT for b2, compact uint16_t lut16 for b3 (4 KB),
// b4 (8 KB), and b5 (16 KB) — halves SMEM init writes across 75% of experts vs uint32_t lut32.
template <int THREADS_T>
__device__ __forceinline__ void init_smem_lut_fast(
    int bits, int tid,
    const __half *__restrict__ tbl2, const __half *__restrict__ tbl3,
    const __half *__restrict__ tbl4, const __half *__restrict__ tbl5,
    uint32_t *__restrict__ lut32, uint16_t *__restrict__ lut16) {
  if (bits == 2) {
    const __half2 *g2 = reinterpret_cast<const __half2 *>(tbl2);
    uint4 *dst4 = reinterpret_cast<uint4 *>(lut32);
    for (int s10 = tid; s10 < 1024; s10 += THREADS_T) {
      const float2 a = __half22float2(__ldg(&g2[s10 >> 1]));
      const float2 b = __half22float2(__ldg(&g2[s10 & 511]));
      dst4[s10] = make_uint4(
          pack_bf16x2(a.x, b.x), pack_bf16x2(a.x, b.y),
          pack_bf16x2(a.y, b.x), pack_bf16x2(a.y, b.y));
    }
    return;
  }
  const __half2 *g2 = reinterpret_cast<const __half2 *>(
      bits == 3 ? tbl3 : (bits == 4 ? tbl4 : tbl5));
  uint32_t *dst2 = reinterpret_cast<uint32_t *>(lut16);
  const int n_pairs = 256 << (bits - 1);
  for (int i = tid; i < n_pairs; i += THREADS_T) {
    const float2 f = __half22float2(__ldg(&g2[i]));
    dst2[i] = pack_bf16x2(f.x, f.y);
  }
}

// Half-chunk unpack (HALF=0 -> cols 0..15, HALF=1 -> cols 16..31) into 1 KB Tile32x16Swz.
template <int BITS, int HALF>
__device__ __forceinline__ void unpack_half_swz(
    uint32_t prev_p, uint32_t p, uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    int lane,
    const uint32_t *__restrict__ lut32, const uint16_t *__restrict__ lut16,
    uint4 *__restrict__ dst_row) {
  const int row_swz = (lane >> 2) & 1;
  #pragma unroll
  for (int seg = 0; seg < 2; ++seg) {
    uint32_t pairs[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = HALF * 16 + seg * 8 + i * 2;
      if constexpr (BITS == 2) {
        const uint32_t s10 = (j < 8 ? (prev_p >> (6 - j)) : (p >> (30 - j))) & 1023u;
        const uint32_t lo01 = (a >> (30 - j)) & 3u;
        pairs[i] = lut32[(s10 << 2) | lo01];
      } else {
        const uint32_t idx0 = index_single_v0<BITS>(prev_p, p, a, b, c, d, j);
        const uint32_t idx1 = index_single_v0<BITS>(prev_p, p, a, b, c, d, j + 1);
        pairs[i] = __byte_perm(uint32_t(lut16[idx0]), uint32_t(lut16[idx1]), 0x5410u);
      }
    }
    dst_row[seg ^ row_swz] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
  }
}

template <int HALF>
__device__ __forceinline__ void accumulate16_half_swz(
    float4 (&acc)[4], const Tile16Swz &x, const Tile32x16Swz &w) {
  const int lane = threadIdx.x & 31;
  const int xm = lane & 15;
  const int xm_swz = (xm >> 1) & 3;
  const int wn0 = 8 * (lane >> 4) + (lane & 7);
  const int wn0_swz = (wn0 >> 2) & 1;
  const int wn1 = 16 + wn0;
  const int wn1_swz = (wn1 >> 2) & 1;
  const int x_sub = lane >> 4;
  const int w_sub = (lane >> 3) & 1;

  const uint4 a0 = load4_u4(&x.row[xm][((HALF * 2) + x_sub) ^ xm_swz]);
  const uint4 b0 = load4_u4(&w.row[wn0][w_sub ^ wn0_swz]);
  madd(acc[0], a0, b0.x, b0.y);
  madd(acc[1], a0, b0.z, b0.w);
  const uint4 b1 = load4_u4(&w.row[wn1][w_sub ^ wn1_swz]);
  madd(acc[2], a0, b1.x, b1.y);
  madd(acc[3], a0, b1.z, b1.w);
}

template <int BITS, int WARPS_T, bool DOWN>
__device__ __forceinline__ void run_k_loop_half(
    const TrellisExpertMeta &meta, int rg,
    const uint16_t *__restrict__ x_src, int x_bytes,
    SharedMmaHalf<WARPS_T> &sm, float4 (&acc)[4]) {
  constexpr int K = DOWN ? INTER : H, CHUNKS = K / 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t *words = meta.words + size_t(rg) * CHUNKS * BITS * 32 + lane;
  uint32_t state = meta.starts[32 * rg + lane];

  // sm.x[0] was already prefetched during init_smem_lut_fast!
  uint32_t p = __ldg(&words[0]);
  uint32_t a = __ldg(&words[32]);
  uint32_t b = (BITS >= 3) ? __ldg(&words[64]) : 0u;
  uint32_t c = (BITS >= 4) ? __ldg(&words[96]) : 0u;
  uint32_t d = (BITS == 5) ? __ldg(&words[128]) : 0u;

  #pragma unroll 1
  for (int cc = 0; cc < CHUNKS; ++cc) {
    uint32_t np = 0u, na = 0u, nb = 0u, nc = 0u, nd = 0u;
    if (cc + 1 < CHUNKS) {
      copy_x16_swz(sm.x[(cc + 1) & 1], x_src + 32 * (cc + 1), x_bytes);
      asm volatile("cp.async.commit_group;" ::: "memory");
      const uint32_t *nwp = words + size_t(cc + 1) * (BITS * 32);
      np = __ldg(&nwp[0]);
      na = __ldg(&nwp[32]);
      if constexpr (BITS >= 3) nb = __ldg(&nwp[64]);
      if constexpr (BITS >= 4) nc = __ldg(&nwp[96]);
      if constexpr (BITS == 5) nd = __ldg(&nwp[128]);
    }

    const uint32_t prev_p = (state << 8) | (p >> 24);
    state = p;

    unpack_half_swz<BITS, 0>(prev_p, p, a, b, c, d, lane, sm.u.lut32, sm.u.lut16, sm.w[warp].row[lane]);
    __syncwarp();
    accumulate16_half_swz<0>(acc, sm.x[cc & 1], sm.w[warp]);
    __syncwarp();

    unpack_half_swz<BITS, 1>(prev_p, p, a, b, c, d, lane, sm.u.lut32, sm.u.lut16, sm.w[warp].row[lane]);
    __syncwarp();
    accumulate16_half_swz<1>(acc, sm.x[cc & 1], sm.w[warp]);

    if (cc + 1 < CHUNKS) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }
    p = np; a = na; b = nb; c = nc; d = nd;
  }
}

template <int BITS>
__device__ __forceinline__ void unpack_regs_swz_v0(
    uint32_t p, uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    uint32_t &state, int lane,
    const uint32_t *__restrict__ lut32, const uint16_t *__restrict__ lut16,
    uint4 *__restrict__ dst_row) {
  const uint32_t prev_p = (state << 8) | (p >> 24);
  const int row_swz = (lane >> 1) & 3;
  #pragma unroll
  for (int seg = 0; seg < 4; ++seg) {
    uint32_t pairs[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = seg * 8 + i * 2;
      if constexpr (BITS == 2) {
        const uint32_t s10 = (j < 8 ? (prev_p >> (6 - j)) : (p >> (30 - j))) & 1023u;
        const uint32_t lo01 = (a >> (30 - j)) & 3u;
        pairs[i] = lut32[(s10 << 2) | lo01];
      } else {
        const uint32_t idx0 = index_single_v0<BITS>(prev_p, p, a, b, c, d, j);
        const uint32_t idx1 = index_single_v0<BITS>(prev_p, p, a, b, c, d, j + 1);
        pairs[i] = __byte_perm(uint32_t(lut16[idx0]), uint32_t(lut16[idx1]), 0x5410u);
      }
    }
    dst_row[seg ^ row_swz] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
  }
  state = p;
}

__device__ __forceinline__ void accumulate16_swz_v0(
    float4 (&acc)[4], const Tile16Swz &x, const Tile32Swz &w) {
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

template <int BITS, bool DOWN>
__device__ __forceinline__ void run_k_loop_v0(
    const TrellisExpertMeta &meta, int rg,
    const uint16_t *__restrict__ x_src, int x_bytes,
    SharedMmaV0 &sm, float4 (&acc)[4]) {
  constexpr int K = DOWN ? INTER : H, CHUNKS = K / 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t *words = meta.words + size_t(rg) * CHUNKS * BITS * 32 + lane;
  uint32_t state = meta.starts[32 * rg + lane];

  uint32_t p = __ldg(&words[0]);
  uint32_t a = __ldg(&words[32]);
  uint32_t b = (BITS >= 3) ? __ldg(&words[64]) : 0u;
  uint32_t c = (BITS >= 4) ? __ldg(&words[96]) : 0u;
  uint32_t d = (BITS == 5) ? __ldg(&words[128]) : 0u;

  #pragma unroll 1
  for (int cc = 0; cc < CHUNKS; ++cc) {
    copy_x16_swz(sm.x[cc & 1], x_src + 32 * cc, x_bytes);
    asm volatile("cp.async.commit_group;" ::: "memory");

    uint32_t np = 0u, na = 0u, nb = 0u, nc = 0u, nd = 0u;
    if (cc + 1 < CHUNKS) {
      const uint32_t *nwp = words + size_t(cc + 1) * (BITS * 32);
      np = __ldg(&nwp[0]);
      na = __ldg(&nwp[32]);
      if constexpr (BITS >= 3) nb = __ldg(&nwp[64]);
      if constexpr (BITS >= 4) nc = __ldg(&nwp[96]);
      if constexpr (BITS == 5) nd = __ldg(&nwp[128]);
    }

    unpack_regs_swz_v0<BITS>(p, a, b, c, d, state, lane, sm.u.lut32, sm.u.lut16, sm.w[warp].row[lane]);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    accumulate16_swz_v0(acc, sm.x[cc & 1], sm.w[warp]);
    __syncwarp();

    p = np; a = na; b = nb; c = nc; d = nd;
  }
}

#endif // __CUDA_ARCH__ >= 800

// Stage 6 Bit-Grouped Persistent Register-Direct Kernel (BM=32 or BM=16, zero sm.w SMEM!).
// Buckets all active tiles by bit-width (b2..b5) in SMEM in one parallel step (<=184 <= 192 threads),
// loads each present bit-width LUT ONCE per CTA per layer (eliminating per-tile LUT rebuilds and
// empty-tile CTA launches), and streams tiles with L2-friendly rg-major locality across 3*SM CTAs.
template <int WARPS_T, bool BM_32, int MIN_BLOCKS, bool DOWN>
__global__ __launch_bounds__(WARPS_T * 32, MIN_BLOCKS) void trellis_moe_mma_persist_kernel(
    const TrellisExpertMeta *__restrict__ metas, const TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x, const __half *tbl2, const __half *tbl3,
    const __half *tbl4, const __half *tbl5, uint16_t *__restrict__ act,
    float *__restrict__ part_dn) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int n_tiles = BM_32 ? plan->tile32_count : plan->tile16_count;
  if (n_tiles <= 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int K = DOWN ? INTER : H;
  constexpr int MAX_ROWS = BM_32 ? 32 : 16;
  constexpr int COPY_THREADS = BM_32 ? 128 : 64;
  constexpr int N_BX = 72 / WARPS_T;

  __shared__ SharedMmaReg<BM_32> sm;
  __shared__ uint16_t s_bit_tiles[MAX_BM16_TILES];
  __shared__ uint8_t s_tile_bits[MAX_BM16_TILES];
  __shared__ int32_t s_bit_cur[4];
  __shared__ int32_t s_bit_off[5];
  // Keep CTA-uniform persistent loop state in SMEM across run_k_loop_reg so BM=32 hits 0 spills/0 stk!
  __shared__ int32_t s_cur_bi;
  __shared__ int32_t s_cur_w;
  __shared__ int32_t s_cur_n_t;
  __shared__ int32_t s_cur_start_t;

  if (tid < 4) s_bit_cur[tid] = 0;
  for (int t = tid; t < n_tiles; t += WARPS_T * 32) {
    const int u = BM_32 ? plan->tile32_u[t] : plan->tile16_u[t];
    s_tile_bits[t] = uint8_t(int(metas[plan->unique_expert[u]].bits) - 2);
  }
  __syncthreads();
  // Deterministic ascending-tile bucketing across all CTAs (no CTA-local atomicAdd permutation!).
  if (tid == 0) {
    for (int t = 0; t < n_tiles; ++t) {
      s_bit_cur[s_tile_bits[t]] += 1;
    }
    s_bit_off[0] = 0;
    s_bit_off[1] = s_bit_cur[0];
    s_bit_off[2] = s_bit_off[1] + s_bit_cur[1];
    s_bit_off[3] = s_bit_off[2] + s_bit_cur[2];
    s_bit_off[4] = s_bit_off[3] + s_bit_cur[3];
    s_bit_cur[0] = s_bit_off[0];
    s_bit_cur[1] = s_bit_off[1];
    s_bit_cur[2] = s_bit_off[2];
    s_bit_cur[3] = s_bit_off[3];
    for (int t = 0; t < n_tiles; ++t) {
      const int bi = int(s_tile_bits[t]);
      const int pos = s_bit_cur[bi];
      s_bit_cur[bi] = pos + 1;
      s_bit_tiles[pos] = uint16_t(t);
    }
    s_cur_bi = 0;
  }
  __syncthreads();

  auto ld_s32 = [](const int32_t *p) -> int32_t {
    int32_t v;
    asm volatile("ld.shared.s32 %0, [%1];" : "=r"(v) : "l"(__cvta_generic_to_shared(p)));
    return v;
  };

  // Single loop over bit-width buckets with SMEM-anchored loop state -> 0 stack frame, 0 LDL/STL!
  #pragma unroll 1
  for (;;) {
    const int bi = ld_s32(&s_cur_bi);
    if (bi >= 4) break;
    const int start_t = s_bit_off[bi];
    const int n_t = s_bit_off[bi + 1] - start_t;
    if (n_t > 0) {
      if (tid == 0) {
        s_cur_start_t = start_t;
        s_cur_n_t = n_t;
        s_cur_w = int(blockIdx.x);
      }
      // Load this bit-width's LUT ONCE for all tiles in this bucket across the entire layer!
      init_smem_lut_reg<WARPS_T * 32>(bi + 2, tid, tbl2, tbl3, tbl4, tbl5, sm.u.lut32, sm.u.lut16);
      __syncthreads();

      #pragma unroll 1
      for (;;) {
        const int w = ld_s32(&s_cur_w);
        const int total_work = ld_s32(&s_cur_n_t) * N_BX;
        if (w >= total_work) break;
        const int t_local = w / N_BX;
        const int bx = w - t_local * N_BX;
        const int tile_id = int(s_bit_tiles[ld_s32(&s_cur_start_t) + t_local]);
        const int u = BM_32 ? plan->tile32_u[tile_id] : plan->tile16_u[tile_id];
        const int base = BM_32 ? plan->tile32_base[tile_id] : plan->tile16_base[tile_id];
        const TrellisExpertMeta meta = metas[plan->unique_expert[u]];
        const int rg = bx * WARPS_T + warp;

        const int count = plan->count[u];
        const int left = (count - base < MAX_ROWS) ? (count - base) : MAX_ROWS;
        const int32_t *slots = plan->slot_idx + plan->offset[u] + base;

        const int m = tid >> 2;
        const bool valid_x = (tid < COPY_THREADS) && (m < left);
        const int slot_x = valid_x ? slots[m] : 0;
        const uint16_t *x_src = x + size_t(DOWN ? slot_x : slot_x / TOP_K) * K + 8 * (tid & 3);
        const int x_bytes = valid_x ? 16 : 0;

        copy_x_swz<BM_32>(sm.x[0], x_src, x_bytes);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const bool has_second = BM_32 && (left > 16);
        float4 acc0[4] = {};
        float4 acc1[4] = {};
        const int bits_now = ld_s32(&s_cur_bi) + 2;
        if (bits_now == 2)      run_k_loop_reg<2, BM_32, DOWN>(meta, rg, x_src, x_bytes, sm, has_second, acc0, acc1);
        else if (bits_now == 3) run_k_loop_reg<3, BM_32, DOWN>(meta, rg, x_src, x_bytes, sm, has_second, acc0, acc1);
        else if (bits_now == 4) run_k_loop_reg<4, BM_32, DOWN>(meta, rg, x_src, x_bytes, sm, has_second, acc0, acc1);
        else                    run_k_loop_reg<5, BM_32, DOWN>(meta, rg, x_src, x_bytes, sm, has_second, acc0, acc1);

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int row = (lane >> 2) + 8 * r;
          if (row >= left) continue;
          const int dst = slots[row];
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float4 f = acc0[j];
            const int n = rg * 32 + j * 8 + (lane & 3) * 2;
            store_pair<DOWN>(act, part_dn, dst, n, r ? f.z : f.x, r ? f.w : f.y, meta.scale);
          }
        }
        if constexpr (BM_32) {
          if (has_second) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
              const int row = 16 + (lane >> 2) + 8 * r;
              if (row >= left) continue;
              const int dst = slots[row];
              #pragma unroll
              for (int j = 0; j < 4; ++j) {
                const float4 f = acc1[j];
                const int n = rg * 32 + j * 8 + (lane & 3) * 2;
                store_pair<DOWN>(act, part_dn, dst, n, r ? f.z : f.x, r ? f.w : f.y, meta.scale);
              }
            }
          }
        }
        __syncthreads();
        if (tid == 0) s_cur_w = w + int(gridDim.x);
        __syncthreads();
      }
    }
    __syncthreads();
    if (tid == 0) s_cur_bi = bi + 1;
    __syncthreads();
  }
#else
  return;
#endif
}

// Stage 5e Register-Direct Kernel (BM=32 or BM=16, zero sm.w SMEM!).
template <int WARPS_T, bool BM_32, int MIN_BLOCKS, bool DOWN>
__global__ __launch_bounds__(WARPS_T * 32, MIN_BLOCKS) void trellis_moe_mma_reg_kernel(
    const TrellisExpertMeta *__restrict__ metas, const TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x, const __half *tbl2, const __half *tbl3,
    const __half *tbl4, const __half *tbl5, uint16_t *__restrict__ act,
    float *__restrict__ part_dn) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tile_id = blockIdx.y;
  const int n_tiles = BM_32 ? plan->tile32_count : plan->tile16_count;
  if (tile_id >= n_tiles) return;
  const int u = BM_32 ? plan->tile32_u[tile_id] : plan->tile16_u[tile_id];
  const int base = BM_32 ? plan->tile32_base[tile_id] : plan->tile16_base[tile_id];
  const TrellisExpertMeta meta = metas[plan->unique_expert[u]];
  const int bits = meta.bits, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg = blockIdx.x * WARPS_T + warp;

  constexpr int K = DOWN ? INTER : H;
  constexpr int MAX_ROWS = BM_32 ? 32 : 16;
  constexpr int COPY_THREADS = BM_32 ? 128 : 64;
  const int count = plan->count[u];
  const int left = (count - base < MAX_ROWS) ? (count - base) : MAX_ROWS;
  const int32_t *slots = plan->slot_idx + plan->offset[u] + base;

  const int m = tid >> 2;
  const bool valid_x = (tid < COPY_THREADS) && (m < left);
  const int slot_x = valid_x ? slots[m] : 0;
  const uint16_t *x_src = x + size_t(DOWN ? slot_x : slot_x / TOP_K) * K + 8 * (tid & 3);
  const int x_bytes = valid_x ? 16 : 0;

  __shared__ SharedMmaReg<BM_32> sm;
  // Overlap chunk-0 X load with LUT prologue before a single barrier.
  copy_x_swz<BM_32>(sm.x[0], x_src, x_bytes);
  asm volatile("cp.async.commit_group;" ::: "memory");
  init_smem_lut_reg<WARPS_T * 32>(bits, tid, tbl2, tbl3, tbl4, tbl5, sm.u.lut32, sm.u.lut16);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();

  const bool has_second = BM_32 && (left > 16);
  float4 acc0[4] = {};
  float4 acc1[4] = {};
  if (bits == 2)      run_k_loop_reg<2, BM_32, DOWN>(meta, rg, x_src, x_bytes, sm, has_second, acc0, acc1);
  else if (bits == 3) run_k_loop_reg<3, BM_32, DOWN>(meta, rg, x_src, x_bytes, sm, has_second, acc0, acc1);
  else if (bits == 4) run_k_loop_reg<4, BM_32, DOWN>(meta, rg, x_src, x_bytes, sm, has_second, acc0, acc1);
  else                run_k_loop_reg<5, BM_32, DOWN>(meta, rg, x_src, x_bytes, sm, has_second, acc0, acc1);

  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = (lane >> 2) + 8 * r;
    if (row >= left) continue;
    const int dst = slots[row];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 f = acc0[j];
      const int n = rg * 32 + j * 8 + (lane & 3) * 2;
      store_pair<DOWN>(act, part_dn, dst, n, r ? f.z : f.x, r ? f.w : f.y, meta.scale);
    }
  }
  if constexpr (BM_32) {
    if (has_second) {
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row = 16 + (lane >> 2) + 8 * r;
        if (row >= left) continue;
        const int dst = slots[row];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float4 f = acc1[j];
          const int n = rg * 32 + j * 8 + (lane & 3) * 2;
          store_pair<DOWN>(act, part_dn, dst, n, r ? f.z : f.x, r ? f.w : f.y, meta.scale);
        }
      }
    }
  }
#else
  return;
#endif
}

// Stage 7 High-Occupancy Half-Chunk Kernel (6w 24 KB = 4 CTAs/SM or 8w 26 KB = 3 CTAs/SM).
template <int WARPS_T, int MIN_BLOCKS, bool DOWN>
__global__ __launch_bounds__(WARPS_T * 32, MIN_BLOCKS) void trellis_moe_mma_half_kernel(
    const TrellisExpertMeta *__restrict__ metas, const TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x, const __half *tbl2, const __half *tbl3,
    const __half *tbl4, const __half *tbl5, uint16_t *__restrict__ act,
    float *__restrict__ part_dn) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tile_id = blockIdx.y;
  if (tile_id >= plan->tile16_count) return;
  const int u = plan->tile16_u[tile_id];
  const int base = plan->tile16_base[tile_id];
  const TrellisExpertMeta meta = metas[plan->unique_expert[u]];
  const int bits = meta.bits, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg = blockIdx.x * WARPS_T + warp;

  constexpr int K = DOWN ? INTER : H;
  const int count = plan->count[u];
  const int left = (count - base < 16) ? (count - base) : 16;
  const int32_t *slots = plan->slot_idx + plan->offset[u] + base;

  const int m = tid >> 2;
  const bool valid_x = (tid < 64) && (m < left);
  const int slot_x = valid_x ? slots[m] : 0;
  const uint16_t *x_src = x + size_t(DOWN ? slot_x : slot_x / TOP_K) * K + 8 * (tid & 3);
  const int x_bytes = valid_x ? 16 : 0;

  __shared__ SharedMmaHalf<WARPS_T> sm;
  // Overlap chunk-0 X cp.async with compact SMEM LUT initialization before a single barrier.
  copy_x16_swz(sm.x[0], x_src, x_bytes);
  asm volatile("cp.async.commit_group;" ::: "memory");
  init_smem_lut_fast<WARPS_T * 32>(bits, tid, tbl2, tbl3, tbl4, tbl5, sm.u.lut32, sm.u.lut16);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();

  float4 acc[4] = {};
  if (bits == 2)      run_k_loop_half<2, WARPS_T, DOWN>(meta, rg, x_src, x_bytes, sm, acc);
  else if (bits == 3) run_k_loop_half<3, WARPS_T, DOWN>(meta, rg, x_src, x_bytes, sm, acc);
  else if (bits == 4) run_k_loop_half<4, WARPS_T, DOWN>(meta, rg, x_src, x_bytes, sm, acc);
  else                run_k_loop_half<5, WARPS_T, DOWN>(meta, rg, x_src, x_bytes, sm, acc);

  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = (lane >> 2) + 8 * r;
    if (row >= left) continue;
    const int dst = slots[row];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 f = acc[j];
      const int n = rg * 32 + j * 8 + (lane & 3) * 2;
      store_pair<DOWN>(act, part_dn, dst, n, r ? f.z : f.x, r ? f.w : f.y, meta.scale);
    }
  }
#else
  return;
#endif
}

// Stage 5d v0 baseline kernel (6 warps, 30 KB SMEM, 3 CTAs/SM, fast lut16) retained as variant 2.
template <bool DOWN>
__global__ __launch_bounds__(192, 3) void trellis_moe_mma_v0_kernel(
    const TrellisExpertMeta *__restrict__ metas, const TrellisDedupPlan *__restrict__ plan,
    const uint16_t *__restrict__ x, const __half *tbl2, const __half *tbl3,
    const __half *tbl4, const __half *tbl5, uint16_t *__restrict__ act,
    float *__restrict__ part_dn) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const int tile_id = blockIdx.y;
  if (tile_id >= plan->tile16_count) return;
  const int u = plan->tile16_u[tile_id];
  const int base = plan->tile16_base[tile_id];
  const TrellisExpertMeta meta = metas[plan->unique_expert[u]];
  const int bits = meta.bits, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rg = blockIdx.x * 6 + warp;

  __shared__ SharedMmaV0 sm;
  init_smem_lut_fast<192>(bits, tid, tbl2, tbl3, tbl4, tbl5, sm.u.lut32, sm.u.lut16);
  __syncthreads();

  constexpr int K = DOWN ? INTER : H;
  const int count = plan->count[u];
  const int left = (count - base < 16) ? (count - base) : 16;
  const int32_t *slots = plan->slot_idx + plan->offset[u] + base;

  const int m = tid >> 2;
  const bool valid_x = (tid < 64) && (m < left);
  const int slot_x = valid_x ? slots[m] : 0;
  const uint16_t *x_src = x + size_t(DOWN ? slot_x : slot_x / TOP_K) * K + 8 * (tid & 3);
  const int x_bytes = valid_x ? 16 : 0;

  float4 acc[4] = {};
  if (bits == 2)      run_k_loop_v0<2, DOWN>(meta, rg, x_src, x_bytes, sm, acc);
  else if (bits == 3) run_k_loop_v0<3, DOWN>(meta, rg, x_src, x_bytes, sm, acc);
  else if (bits == 4) run_k_loop_v0<4, DOWN>(meta, rg, x_src, x_bytes, sm, acc);
  else                run_k_loop_v0<5, DOWN>(meta, rg, x_src, x_bytes, sm, acc);

  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = (lane >> 2) + 8 * r;
    if (row >= left) continue;
    const int dst = slots[row];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 f = acc[j];
      const int n = rg * 32 + j * 8 + (lane & 3) * 2;
      store_pair<DOWN>(act, part_dn, dst, n, r ? f.z : f.x, r ? f.w : f.y, meta.scale);
    }
  }
#else
  return;
#endif
}

// Static SMEM <= 30 KB needs no runtime dynamic SMEM attribute configuration.
static inline int ensure_mma_smem_attr(gpuStream_t /*stream*/) {
  return 0;
}

static inline int resolve_default_mma_variant() {
  const char *env = std::getenv("SGLANG_TRELLIS_MOE_MMA_VARIANT");
  if (!env || !env[0]) return 0;
  const int v = std::atoi(env);
  return (v >= 0 && v <= 3) ? v : 0;
}

static inline int query_cached_sm_count() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
  static std::atomic<int> cached[16]{};
  int sms = cached[dev].load(std::memory_order_relaxed);
  if (sms > 0) return sms;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
    cached[dev].store(sms, std::memory_order_relaxed);
    return sms;
  }
  return 128;
}

}  // namespace box12_mma
#endif

// variant: -1 = env SGLANG_TRELLIS_MOE_MMA_VARIANT (default 0)
//           0 = v0_w6_24k_4cta  (Stage 7 default: 24 KB SMEM half-chunk sm.w -> 4 CTAs/SM = 24w, BM=16)
//           1 = v1_w8_26k_3cta  (Stage 7: 26 KB SMEM 8-warp half-chunk -> 3 CTAs/SM = 24w, grid.x=9)
//           2 = v0_w6_30k       (Stage 5d baseline: 30 KB SMEM, 3 CTAs/SM = 18w, fast lut16, BM=16)
//           3 = persist_bm32_w6 (Stage 6 opt-in: 21 KB SMEM persistent bit-grouped, BM=32)
static inline int box12_trellis_moe_mma_launch_impl(
    const TrellisExpertMeta *gu_metas, const TrellisExpertMeta *dn_metas,
    const int32_t *expert_ids, const float *route_w, const uint16_t *x_bf16,
    const __half *tbl2, const __half *tbl3, const __half *tbl4, const __half *tbl5,
    TrellisDedupPlan *plan_buf, uint16_t *act_bf16, float *part_dn, uint16_t *out_bf16,
    int B, int stage, gpuStream_t stream, bool skip_down_combine = false, int variant = -1) {
#if defined(__HIP_PLATFORM_AMD__)
  return -10;
#else
  using namespace box12_mma;
  if (B < 1 || B > EXPERTS) return -4;
  if (stage < 0 || stage > 2) return -2;
  if (variant < 0) variant = resolve_default_mma_variant();
  if (variant < 0 || variant > 3) return -3;
  const int M = B * TOP_K;
  if (stage != 2) {
    GPU_LAUNCH(trellis_plan_dedup_kernel, dim3(1), dim3(128), 0, stream, expert_ids, M, plan_buf);
  }
  const int max_tiles16 = (M < MAX_BM16_TILES) ? M : MAX_BM16_TILES;
  const int max_tiles32 = (M < MAX_BM32_TILES) ? M : MAX_BM32_TILES;
  const int sms = query_cached_sm_count();
  const int persist_grid32 = (12 * max_tiles32 < sms * 3) ? (12 * max_tiles32) : (sms * 3);

  auto launch_proj = [&](bool down) {
    const auto *metas = down ? dn_metas : gu_metas;
    const uint16_t *inp = down ? act_bf16 : x_bf16;
    if (variant == 0) {
      dim3 grid(72 / 6, max_tiles16);
      if (down) GPU_LAUNCH((trellis_moe_mma_half_kernel<6, 4, true>), grid, dim3(192), 0, stream,
                           metas, plan_buf, inp, tbl2, tbl3, tbl4, tbl5, act_bf16, part_dn);
      else      GPU_LAUNCH((trellis_moe_mma_half_kernel<6, 4, false>), grid, dim3(192), 0, stream,
                           metas, plan_buf, inp, tbl2, tbl3, tbl4, tbl5, act_bf16, part_dn);
    } else if (variant == 1) {
      dim3 grid(72 / 8, max_tiles16);
      if (down) GPU_LAUNCH((trellis_moe_mma_half_kernel<8, 3, true>), grid, dim3(256), 0, stream,
                           metas, plan_buf, inp, tbl2, tbl3, tbl4, tbl5, act_bf16, part_dn);
      else      GPU_LAUNCH((trellis_moe_mma_half_kernel<8, 3, false>), grid, dim3(256), 0, stream,
                           metas, plan_buf, inp, tbl2, tbl3, tbl4, tbl5, act_bf16, part_dn);
    } else if (variant == 2) {
      dim3 grid(72 / 6, max_tiles16);
      if (down) GPU_LAUNCH((trellis_moe_mma_v0_kernel<true>), grid, dim3(192), 0, stream,
                           metas, plan_buf, inp, tbl2, tbl3, tbl4, tbl5, act_bf16, part_dn);
      else      GPU_LAUNCH((trellis_moe_mma_v0_kernel<false>), grid, dim3(192), 0, stream,
                           metas, plan_buf, inp, tbl2, tbl3, tbl4, tbl5, act_bf16, part_dn);
    } else {
      dim3 grid(persist_grid32);
      if (down) GPU_LAUNCH((trellis_moe_mma_persist_kernel<6, true, 3, true>), grid, dim3(192), 0, stream,
                           metas, plan_buf, inp, tbl2, tbl3, tbl4, tbl5, act_bf16, part_dn);
      else      GPU_LAUNCH((trellis_moe_mma_persist_kernel<6, true, 3, false>), grid, dim3(192), 0, stream,
                           metas, plan_buf, inp, tbl2, tbl3, tbl4, tbl5, act_bf16, part_dn);
    }
  };

  if (stage != 2) launch_proj(false);
  if (stage != 1) {
    launch_proj(true);
    if (!skip_down_combine) {
      int total = B * H;
      GPU_LAUNCH((reduce_trellis_down_combine_kernel<1>), dim3((total + 255) / 256), dim3(256), 0, stream,
                 part_dn, route_w, out_bf16, B, H);
    }
  }
  return int(gpuGetLastError());
#endif
}

// SPDX-License-Identifier: FSL-1.1-ALv2
// Native ROCm HIP (gfx1200 / RDNA4 Wave32) Fused Trellis GEMV/GEMM kernels (2/3/4/5-bit).
//
// Exact bit-for-bit match to `cut/trellis.py:decode_layer()` and `heal/trellis.py`:
//   - STATE_BITS = 8 (512 windows, 2^(B-1) choices per window)
//   - Zero extra VRAM overhead vs raw safetensors: load-time swizzle packs each 32-row x 32-col
//     plane tile as `[row_group][col_chunk][plane][lane]` (32 x uint32_t = 128-byte coalesced
//     cacheline read across every Wave32!), with each uint32_t bit-ordered MSB=col0..LSB=col31
//     (just `bswap32` of `plane.p`'s 4 bytes).
//   - 4 Wave32s per block (128 rows/block) share ONE copy of `x` (4.5-9.2 KB) and ONE copy of
//     the expert's `table[B]` (4-32 KB) in RDNA4 LDS (64 KB), saturating all 32 CUs at 100%
//     coalesced GDDR6 bandwidth with ZERO cross-lane reductions and ZERO warp divergence!
#pragma once

#include <cstdint>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <type_traits>
#include <vector>

struct TrellisExpertMeta {
  const uint32_t *words;   // [rows/32, cols/32, bits, 32] coalesced Wave32 words (packed choices!)
  const uint8_t *starts;   // [rows] initial 8-bit state per row
  float scale;             // per-expert scalar scale
  uint8_t bits;            // 2, 3, 4, or 5
  uint8_t pad[3];
};

// Host-side load-time swizzle (legacy bitplane layout for reference kernel):
inline void swizzle_trellis_expert_host(
    const uint8_t *const *planes_src,
    int rows,
    int cols,
    int bits,
    uint32_t *dst) {
  const int row_bytes = cols / 8;
  const int col_chunks = cols / 32;
  const int row_groups = rows / 32;
  for (int rg = 0; rg < row_groups; ++rg) {
    for (int cc = 0; cc < col_chunks; ++cc) {
      for (int p = 0; p < bits; ++p) {
        uint32_t *out = dst + (((size_t(rg) * col_chunks + cc) * bits + p) * 32);
        const uint8_t *src_p = planes_src[p];
        for (int lane = 0; lane < 32; ++lane) {
          const uint8_t *b = src_p + size_t(rg * 32 + lane) * row_bytes + cc * 4;
          out[lane] = (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) |
                      (uint32_t(b[2]) << 8) | uint32_t(b[3]);
        }
      }
    }
  }
}

// Fast packed-choice swizzle (EXACT same byte count as bitplane layout!):
//   word 0 = p0 (32 path bits, MSB = col 0 .. LSB = col 31)
//   bits==2: word 1 = p1 (32 x 1-bit choices, MSB = col 0 .. LSB = col 31)
//   bits==3: word 1 = ch[0..15] (16 x 2-bit), word 2 = ch[16..31] (16 x 2-bit)
//   bits==4: word 1 = ch[0..9] (bits 0..29) | ch30[1:0]<<30
//            word 2 = ch[10..19] (bits 0..29) | ch30[2]<<30 | ch31[0]<<31
//            word 3 = ch[20..29] (bits 0..29) | ch31[2:1]<<30
//   bits==5: word 1..4 = ch[0..7], ch[8..15], ch[16..23], ch[24..31] (8 x 4-bit each)
inline void swizzle_trellis_expert_packed_host(
    const uint8_t *const *planes_src,
    int rows,
    int cols,
    int bits,
    uint32_t *dst) {
  const int row_bytes = cols / 8;
  const int col_chunks = cols / 32;
  const int row_groups = rows / 32;
  for (int rg = 0; rg < row_groups; ++rg) {
    for (int cc = 0; cc < col_chunks; ++cc) {
      uint32_t *chunk_out = dst + ((size_t(rg) * col_chunks + cc) * bits * 32);
      for (int lane = 0; lane < 32; ++lane) {
        int r = rg * 32 + lane;
        uint32_t pl[5] = {};
        for (int p = 0; p < bits; ++p) {
          const uint8_t *b = planes_src[p] + size_t(r) * row_bytes + cc * 4;
          pl[p] = (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) |
                  (uint32_t(b[2]) << 8) | uint32_t(b[3]);
        }
        chunk_out[lane] = pl[0]; // p0 unchanged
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
          // bits == 5
          for (int g = 0; g < 4; ++g) {
            uint32_t cg = 0;
            for (int k = 0; k < 8; ++k) {
              int s = 31 - (g * 8 + k);
              uint32_t ch = ((pl[1] >> s) & 1u) | (((pl[2] >> s) & 1u) << 1) |
                            (((pl[3] >> s) & 1u) << 2) | (((pl[4] >> s) & 1u) << 3);
              cg |= (ch << (4 * k));
            }
            chunk_out[(1 + g) * 32 + lane] = cg;
          }
        }
      }
    }
  }
}

__device__ __forceinline__ uint32_t ubfe_u32(uint32_t src, uint32_t offset, uint32_t width) {
  return (src >> offset) & ((1u << width) - 1u);
}

// How many of the 32 table lookups a chunk of a 4-bit or 5-bit expert makes read the table where it
// lies in global memory, instead of its copy in the block's local memory.
// The trellis kernels wait on local memory: a gather of 32 lanes at unrelated addresses costs it
// about eight cycles, and nothing else in the loop is short of time. Global memory is a second,
// slower path to the same table, and a table of 16 KB stays in the card's cache, so handing it part
// of the lookups takes load off the path the kernel waits on. Both read the same table entries, so
// the weights, and every sum, are the same bits.
// Measured on the RX 9060 XT, 2026-11-29, 4-bit experts only, eight experts a launch, cold words
// (scratch probe, numbers in the ledger): gate-up 116.0 us with all 32 local, 105.9 with 4 global,
// 98.1 with 6, 98.7 with 8, 88.4 with 10, 92.4 with 12, 102.0 with 16; down 60.8, 55.9, 52.1, 52.7,
// 47.4, 49.6, 53.8. The pair tables of 2 and 3 bits do not gain: the 3-bit one is 64 KB and falls
// out of cache (70.1 us all local, 72.8 with 1 of 16 global, 112.4 with 4), the 2-bit one makes half
// as many lookups a chunk and is not short of local memory (66.9, 70.1 with 2, 69.3 with 4).
#ifndef TRELLIS_GLOBAL_LOOKUPS_PER_CHUNK_B4
#define TRELLIS_GLOBAL_LOOKUPS_PER_CHUNK_B4 10
#endif
#ifndef TRELLIS_GLOBAL_LOOKUPS_PER_CHUNK_B5
#define TRELLIS_GLOBAL_LOOKUPS_PER_CHUNK_B5 0
#endif

// Whether lookup `number` of a chunk's 32 is one of the `global_count` that read global memory.
// They are spread evenly through the chunk, which also spreads them over the four running sums.
__device__ __forceinline__ constexpr bool trellis_lookup_is_global(int number, int global_count) {
  return (number * global_count) / 32 != ((number + 1) * global_count) / 32;
}

// One 4-bit or 5-bit table lookup, from local or global memory by its place in the chunk.
template <int GLOBAL_COUNT>
__device__ __forceinline__ float trellis_weight_at(
    int number, uint32_t index, const float *__restrict__ local_table, const float *__restrict__ global_table) {
  return trellis_lookup_is_global(number, GLOBAL_COUNT) ? global_table[index] : local_table[index];
}

// The expert MLP's activation: a clipped SwiGLU of the gate and the up half of the gate-up output,
// times the expert's routing weight. One definition, so the kernel that only applies it and the
// trellis kernels that apply it to their own output compute the same bits.
__device__ __forceinline__ float clipped_swiglu(float gate, float up, float route_weight) {
  float g_act = (4.0f * tanhf(gate * 0.25f)) / (1.0f + expf(-gate));
  float u_act = 25.0f * tanhf(up * 0.04f);
  return g_act * u_act * route_weight;
}

// Fast RDNA4 Trellis MoE GEMV with:
//   1. ZERO serial state dependency (9-bit sliding window over (state<<8)|(p0>>24) and p0)
//   2. Packed multi-bit choices (1 ubfe per weight for b=2,3,4,5)
//   3. FP16 LUT in LDS (2/4/8/16 KB -> 2x-4x higher wave occupancy + 32-bank LDS vs L0 gather!)
//   4. Optional Split-K (SK=1 or SK=2) for exact 32-CU saturation (288 blocks = 9*32 CUs!)
template <int COLS, bool DOWN, int BLOCK_THREADS, int SK>
__global__ __launch_bounds__(BLOCK_THREADS) void trellis_moe_gemv_fast_f16lds(
    const TrellisExpertMeta *__restrict__ metas,
    const int *__restrict__ routed_ids,
    const float *__restrict__ x_in,
    const __half *__restrict__ tbl2,
    const __half *__restrict__ tbl3,
    const __half *__restrict__ tbl4,
    const __half *__restrict__ tbl5,
    float *__restrict__ y_out) // [SK, TOP, 2304]
{
  constexpr int ROWS = 2304;
  constexpr int COL_CHUNKS = COLS / 32;
  constexpr int CHUNKS_PER_SP = COL_CHUNKS / SK;
  constexpr int X_PER_SP = CHUNKS_PER_SP * 32;
  constexpr int WAVES = BLOCK_THREADS / 32;

  const int slot = blockIdx.y;
  const int sp = blockIdx.z;
  const int e = routed_ids[slot];
  const TrellisExpertMeta meta = metas[e];
  const int bits = meta.bits;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * WAVES + wave;
  const int row = rg * 32 + lane;
  const int cc_start = sp * CHUNKS_PER_SP;
  const int cc_end = cc_start + CHUNKS_PER_SP;

  extern __shared__ uint8_t smem_raw[];
  float *s_x = reinterpret_cast<float *>(smem_raw);
  __half *s_tbl = reinterpret_cast<__half *>(s_x + X_PER_SP);

  // Cooperative load of x slice into LDS
  const float *x_src = (DOWN ? (x_in + slot * COLS) : x_in) + cc_start * 32;
  for (int i = tid; i < X_PER_SP; i += BLOCK_THREADS)
    s_x[i] = x_src[i];

  // Vectorized cooperative load of this expert's FP16 LUT (2/4/8/16 KB) into LDS!
  const __half *g_tbl = (bits == 2) ? tbl2 : (bits == 3) ? tbl3 : (bits == 4) ? tbl4 : tbl5;
  const int tbl_u4 = (512 << (bits - 1)) >> 3; // 8 halfs per uint4
  const uint4 *g_tbl4 = reinterpret_cast<const uint4 *>(g_tbl);
  uint4 *s_tbl4 = reinterpret_cast<uint4 *>(s_tbl);
  for (int i = tid; i < tbl_u4; i += BLOCK_THREADS)
    s_tbl4[i] = g_tbl4[i];
  __syncthreads();

  if (row >= ROWS)
    return;

  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * bits * 32 + lane;
  // Exact Split-K initial state: chunk 0 uses meta.starts[row], chunk >0 uses previous chunk's p0[7:0]!
  uint32_t state = (sp == 0)
      ? uint32_t(meta.starts[row])
      : wbase[size_t(cc_start - 1) * (bits * 32)];

  float acc0 = 0.0f, acc1 = 0.0f;

  if (bits == 2) {
    for (int cc = cc_start; cc < cc_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (2 * 32);
      uint32_t p0 = wp[0], p1 = wp[32];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float *xp = s_x + (cc - cc_start) * 32;
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (ubfe_u32(hi, 7 - j, 9) << 1) | ubfe_u32(p1, 31 - j, 1);
        uint32_t i1 = (ubfe_u32(hi, 6 - j, 9) << 1) | ubfe_u32(p1, 30 - j, 1);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
#pragma unroll
      for (int j = 8; j < 32; j += 2) {
        uint32_t i0 = (ubfe_u32(p0, 31 - j, 9) << 1) | ubfe_u32(p1, 31 - j, 1);
        uint32_t i1 = (ubfe_u32(p0, 30 - j, 9) << 1) | ubfe_u32(p1, 30 - j, 1);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
    }
  } else if (bits == 3) {
    for (int cc = cc_start; cc < cc_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float *xp = s_x + (cc - cc_start) * 32;
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (ubfe_u32(hi, 7 - j, 9) << 2) | ubfe_u32(c0, 2 * j, 2);
        uint32_t i1 = (ubfe_u32(hi, 6 - j, 9) << 2) | ubfe_u32(c0, 2 * j + 2, 2);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
#pragma unroll
      for (int j = 8; j < 16; j += 2) {
        uint32_t i0 = (ubfe_u32(p0, 31 - j, 9) << 2) | ubfe_u32(c0, 2 * j, 2);
        uint32_t i1 = (ubfe_u32(p0, 30 - j, 9) << 2) | ubfe_u32(c0, 2 * j + 2, 2);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
#pragma unroll
      for (int j = 16; j < 32; j += 2) {
        uint32_t i0 = (ubfe_u32(p0, 31 - j, 9) << 2) | ubfe_u32(c1, 2 * (j - 16), 2);
        uint32_t i1 = (ubfe_u32(p0, 30 - j, 9) << 2) | ubfe_u32(c1, 2 * (j - 16) + 2, 2);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
    }
  } else if (bits == 4) {
    for (int cc = cc_start; cc < cc_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (4 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float *xp = s_x + (cc - cc_start) * 32;
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (ubfe_u32(hi, 7 - j, 9) << 3) | ubfe_u32(c0, 3 * j, 3);
        uint32_t i1 = (ubfe_u32(hi, 6 - j, 9) << 3) | ubfe_u32(c0, 3 * j + 3, 3);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
      {
        uint32_t i8 = (ubfe_u32(p0, 23, 9) << 3) | ubfe_u32(c0, 24, 3);
        uint32_t i9 = (ubfe_u32(p0, 22, 9) << 3) | ubfe_u32(c0, 27, 3);
        acc0 = fmaf(__half2float(s_tbl[i8]), xp[8], acc0);
        acc1 = fmaf(__half2float(s_tbl[i9]), xp[9], acc1);
      }
#pragma unroll
      for (int k = 0; k < 10; k += 2) {
        int j = 10 + k;
        uint32_t i0 = (ubfe_u32(p0, 31 - j, 9) << 3) | ubfe_u32(c1, 3 * k, 3);
        uint32_t i1 = (ubfe_u32(p0, 30 - j, 9) << 3) | ubfe_u32(c1, 3 * k + 3, 3);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
#pragma unroll
      for (int k = 0; k < 10; k += 2) {
        int j = 20 + k;
        uint32_t i0 = (ubfe_u32(p0, 31 - j, 9) << 3) | ubfe_u32(c2, 3 * k, 3);
        uint32_t i1 = (ubfe_u32(p0, 30 - j, 9) << 3) | ubfe_u32(c2, 3 * k + 3, 3);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
      {
        uint32_t ch30 = (c0 >> 30) | (((c1 >> 30) & 1u) << 2);
        uint32_t ch31 = (c1 >> 31) | ((c2 >> 30) << 1);
        uint32_t i30 = (ubfe_u32(p0, 1, 9) << 3) | ch30;
        uint32_t i31 = (ubfe_u32(p0, 0, 9) << 3) | ch31;
        acc0 = fmaf(__half2float(s_tbl[i30]), xp[30], acc0);
        acc1 = fmaf(__half2float(s_tbl[i31]), xp[31], acc1);
      }
    }
  } else {
    // bits == 5
    for (int cc = cc_start; cc < cc_end; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96], c3 = wp[128];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float *xp = s_x + (cc - cc_start) * 32;
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t i0 = (ubfe_u32(hi, 7 - j, 9) << 4) | ubfe_u32(c0, 4 * j, 4);
        uint32_t i1 = (ubfe_u32(hi, 6 - j, 9) << 4) | ubfe_u32(c0, 4 * j + 4, 4);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
#pragma unroll
      for (int k = 0; k < 8; k += 2) {
        int j = 8 + k;
        uint32_t i0 = (ubfe_u32(p0, 31 - j, 9) << 4) | ubfe_u32(c1, 4 * k, 4);
        uint32_t i1 = (ubfe_u32(p0, 30 - j, 9) << 4) | ubfe_u32(c1, 4 * k + 4, 4);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
#pragma unroll
      for (int k = 0; k < 8; k += 2) {
        int j = 16 + k;
        uint32_t i0 = (ubfe_u32(p0, 31 - j, 9) << 4) | ubfe_u32(c2, 4 * k, 4);
        uint32_t i1 = (ubfe_u32(p0, 30 - j, 9) << 4) | ubfe_u32(c2, 4 * k + 4, 4);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
#pragma unroll
      for (int k = 0; k < 8; k += 2) {
        int j = 24 + k;
        uint32_t i0 = (ubfe_u32(p0, 31 - j, 9) << 4) | ubfe_u32(c3, 4 * k, 4);
        uint32_t i1 = (ubfe_u32(p0, 30 - j, 9) << 4) | ubfe_u32(c3, 4 * k + 4, 4);
        acc0 = fmaf(__half2float(s_tbl[i0]), xp[j], acc0);
        acc1 = fmaf(__half2float(s_tbl[i1]), xp[j + 1], acc1);
      }
    }
  }

  y_out[(size_t(sp) * 8 + slot) * ROWS + row] = (acc0 + acc1) * meta.scale;
}

// Host builders for 2-column pair LUTs for bits == 2:
//   index = (w10 << 2) | c2   (12 bits -> 4096 entries)
//   w10 = [state[7:0], p0_j, p0_{j+1}] -> win0 = (w10 >> 1) & 511, win1 = w10 & 511
//   c2  = [p1_j, p1_{j+1}]             -> ch0  = (c2 >> 1) & 1,    ch1  = c2 & 1
inline void build_trellis_b2_pair_f32_host(const float *tbl2, std::vector<float2> &out) {
  out.resize(4096);
  for (uint32_t w10 = 0; w10 < 1024; ++w10) {
    uint32_t win0 = (w10 >> 1) & 511u;
    uint32_t win1 = w10 & 511u;
    for (uint32_t c2 = 0; c2 < 4; ++c2) {
      uint32_t ch0 = (c2 >> 1) & 1u;
      uint32_t ch1 = c2 & 1u;
      out[(w10 << 2) | c2] = make_float2(tbl2[(win0 << 1) | ch0], tbl2[(win1 << 1) | ch1]);
    }
  }
}

inline void build_trellis_b2_pair_f16_host(const float *tbl2, std::vector<__half2> &out) {
  out.resize(4096);
  for (uint32_t w10 = 0; w10 < 1024; ++w10) {
    uint32_t win0 = (w10 >> 1) & 511u;
    uint32_t win1 = w10 & 511u;
    for (uint32_t c2 = 0; c2 < 4; ++c2) {
      uint32_t ch0 = (c2 >> 1) & 1u;
      uint32_t ch1 = c2 & 1u;
      out[(w10 << 2) | c2] = __halves2half2(
          __float2half_rn(tbl2[(win0 << 1) | ch0]),
          __float2half_rn(tbl2[(win1 << 1) | ch1]));
    }
  }
}

// 2-column pair LUT for bits == 3:
//   index = (w10 << 4) | c4   (14 bits -> 16,384 entries x 4B = 64 KB __half2!)
//   Note: in our packed b=3 layout, c0 has ch[j] in bits [2j+1:2j], ch[j+1] in bits [2j+3:2j+2],
//   so a SINGLE 4-bit extract `ubfe_u32(c0, 2*j, 4)` gives `ch0 | (ch1 << 2)` directly!
inline void build_trellis_b3_pair_f16_host(const float *tbl3, std::vector<__half2> &out) {
  out.resize(16384);
  for (uint32_t w10 = 0; w10 < 1024; ++w10) {
    uint32_t win0 = (w10 >> 1) & 511u;
    uint32_t win1 = w10 & 511u;
    for (uint32_t c4 = 0; c4 < 16; ++c4) {
      uint32_t ch0 = c4 & 3u;
      uint32_t ch1 = (c4 >> 2) & 3u;
      out[(w10 << 4) | c4] = __halves2half2(
          __float2half_rn(tbl3[(win0 << 2) | ch0]),
          __float2half_rn(tbl3[(win1 << 2) | ch1]));
    }
  }
}

typedef _Float16 fp16x2_t __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float fdot2_h2_f2(const __half2 w, float x0, float x1, float acc) {
  fp16x2_t wv = *reinterpret_cast<const fp16x2_t *>(&w);
  __half2 xh = __halves2half2(__float2half_rn(x0), __float2half_rn(x1));
  fp16x2_t xv = *reinterpret_cast<const fp16x2_t *>(&xh);
  return __builtin_amdgcn_fdot2(wv, xv, acc, false);
}

// Benchmark kernel for bits==3 64KB pair LUT (either in 64KB LDS or L1/L2 cache with 0 LDS!)
template <int COLS, bool DOWN, int BLOCK_THREADS, bool USE_LDS>
__global__ __launch_bounds__(BLOCK_THREADS) void trellis_moe_gemv_b3pair_kcache(
    const TrellisExpertMeta *__restrict__ metas,
    const int *__restrict__ routed_ids,
    const float *__restrict__ x_in,
    const __half2 *__restrict__ pair_tbl3, // [16384] = 64 KB
    float *__restrict__ y_out)
{
  constexpr int ROWS = 2304;
  constexpr int COL_CHUNKS = COLS / 32;
  constexpr int WAVES = BLOCK_THREADS / 32;
  const int slot = blockIdx.y;
  const int e = routed_ids[slot];
  const TrellisExpertMeta meta = metas[e];
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * WAVES + wave;
  const int row = rg * 32 + lane;

  const __half2 *pt = pair_tbl3;
  if constexpr (USE_LDS) {
    extern __shared__ uint4 s_u4[];
    const uint4 *g4 = reinterpret_cast<const uint4 *>(pair_tbl3);
    for (int i = tid; i < (16384 * 4 / 16); i += BLOCK_THREADS)
      s_u4[i] = g4[i];
    __syncthreads();
    pt = reinterpret_cast<const __half2 *>(s_u4);
  }
  if (row >= ROWS) return;

  const float *x_src = DOWN ? (x_in + slot * COLS) : x_in;
  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * (3 * 32) + lane;
  uint32_t state = uint32_t(meta.starts[row]);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  auto mac4 = [&](uint32_t w10_a, uint32_t c4_a, uint32_t w10_b, uint32_t c4_b, float4 xv) {
    float2 wa = __half22float2(pt[(w10_a << 4) | c4_a]);
    float2 wb = __half22float2(pt[(w10_b << 4) | c4_b]);
    acc0 = fmaf(wa.x, xv.x, acc0);
    acc1 = fmaf(wa.y, xv.y, acc1);
    acc2 = fmaf(wb.x, xv.z, acc2);
    acc3 = fmaf(wb.y, xv.w, acc3);
  };

  for (int cc = 0; cc < COL_CHUNKS; ++cc) {
    const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
    uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64];
    uint32_t hi = (state << 8) | (p0 >> 24);
    state = p0;
    const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
    mac4(ubfe_u32(hi, 6, 10), ubfe_u32(c0,  0, 4), ubfe_u32(hi, 4, 10), ubfe_u32(c0,  4, 4), xp4[0]);
    mac4(ubfe_u32(hi, 2, 10), ubfe_u32(c0,  8, 4), ubfe_u32(hi, 0, 10), ubfe_u32(c0, 12, 4), xp4[1]);
    mac4(ubfe_u32(p0, 22, 10), ubfe_u32(c0, 16, 4), ubfe_u32(p0, 20, 10), ubfe_u32(c0, 20, 4), xp4[2]);
    mac4(ubfe_u32(p0, 18, 10), ubfe_u32(c0, 24, 4), ubfe_u32(p0, 16, 10), ubfe_u32(c0, 28, 4), xp4[3]);
    mac4(ubfe_u32(p0, 14, 10), ubfe_u32(c1,  0, 4), ubfe_u32(p0, 12, 10), ubfe_u32(c1,  4, 4), xp4[4]);
    mac4(ubfe_u32(p0, 10, 10), ubfe_u32(c1,  8, 4), ubfe_u32(p0,  8, 10), ubfe_u32(c1, 12, 4), xp4[5]);
    mac4(ubfe_u32(p0,  6, 10), ubfe_u32(c1, 16, 4), ubfe_u32(p0,  4, 10), ubfe_u32(c1, 20, 4), xp4[6]);
    mac4(ubfe_u32(p0,  2, 10), ubfe_u32(c1, 24, 4), ubfe_u32(p0,  0, 10), ubfe_u32(c1, 28, 4), xp4[7]);
  }
  y_out[size_t(slot) * ROWS + row] = ((acc0 + acc1) + (acc2 + acc3)) * meta.scale;
}

// Ultra-fast RDNA4 Trellis MoE GEMV with 2-weight __half2 pair LUTs for BOTH bits==2 (16 KB) AND bits==3 (64 KB)!
// Uses BLOCK_THREADS=288 (9 Wave32s/block -> grid = dim3(8, 8) = 64 blocks = EXACT 2.000 x 32 CUs, ZERO tail wave!)
//
// SWIGLU, for gate-up only: the kernel applies the activation to its own output and writes
// act[slot][unit], 1152 units, where it would have written the 2304 gate-up rows. Rows 2i and 2i+1
// are the gate and the up of unit i and sit in neighbouring lanes of one wave, so the even lane
// gets its partner by one shuffle. It saves the launch of clipped_swiglu_kernel; route_weights is
// that kernel's rw, [8].
template <int COLS, bool DOWN, bool SWIGLU>
__global__ __launch_bounds__(288) void trellis_moe_gemv_pair23_kcache(
    const TrellisExpertMeta *__restrict__ metas,
    const int *__restrict__ routed_ids,
    const float *__restrict__ x_in,
    const __half2 *__restrict__ pair_tbl2, // [4096]  = 16 KB
    const __half2 *__restrict__ pair_tbl3, // [16384] = 64 KB
    const float *__restrict__ tbl4,        // [4096]  = 16 KB
    const float *__restrict__ tbl5,        // [8192]  = 32 KB
    float *__restrict__ y_out,
    const float *__restrict__ route_weights)
{
  static_assert(!(SWIGLU && DOWN), "only the gate-up output has an activation to apply");
  constexpr int ROWS = 2304;
  constexpr int COL_CHUNKS = COLS / 32;
  constexpr int WAVES = 9;

  const int slot = blockIdx.y;
  const int e = routed_ids[slot];
  const TrellisExpertMeta meta = metas[e];
  const int bits = meta.bits;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * WAVES + wave;
  const int row = rg * 32 + lane;

  extern __shared__ uint4 s_u4[];
  const uint4 *g4 = nullptr;
  int n_u4 = 0;
  if (bits == 2) {
    g4 = reinterpret_cast<const uint4 *>(pair_tbl2);
    n_u4 = 4096 * 4 / 16; // 1024 uint4s = 16 KB
  } else if (bits == 3) {
    g4 = reinterpret_cast<const uint4 *>(pair_tbl3);
    n_u4 = 16384 * 4 / 16; // 4096 uint4s = 64 KB
  } else if (bits == 4) {
    g4 = reinterpret_cast<const uint4 *>(tbl4);
    n_u4 = 4096 * 4 / 16; // 1024 uint4s = 16 KB
  } else {
    g4 = reinterpret_cast<const uint4 *>(tbl5);
    n_u4 = 8192 * 4 / 16; // 2048 uint4s = 32 KB
  }
  for (int i = tid; i < n_u4; i += 288)
    s_u4[i] = g4[i];
  __syncthreads();

  if (row >= ROWS)
    return;

  const float *x_src = DOWN ? (x_in + slot * COLS) : x_in;
  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * bits * 32 + lane;
  uint32_t state = uint32_t(meta.starts[row]);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  if (bits == 2) {
    const __half2 *pt = reinterpret_cast<const __half2 *>(s_u4);
    auto mac4 = [&](uint32_t w10_a, uint32_t c2_a, uint32_t w10_b, uint32_t c2_b, float4 xv) {
      float2 wa = __half22float2(pt[(w10_a << 2) | c2_a]);
      float2 wb = __half22float2(pt[(w10_b << 2) | c2_b]);
      acc0 = fmaf(wa.x, xv.x, acc0);
      acc1 = fmaf(wa.y, xv.y, acc1);
      acc2 = fmaf(wb.x, xv.z, acc2);
      acc3 = fmaf(wb.y, xv.w, acc3);
    };
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (2 * 32);
      uint32_t p0 = wp[0], p1 = wp[32];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
      mac4(ubfe_u32(hi, 6, 10), ubfe_u32(p1, 30, 2), ubfe_u32(hi, 4, 10), ubfe_u32(p1, 28, 2), xp4[0]);
      mac4(ubfe_u32(hi, 2, 10), ubfe_u32(p1, 26, 2), ubfe_u32(hi, 0, 10), ubfe_u32(p1, 24, 2), xp4[1]);
#pragma unroll
      for (int q = 2; q < 8; ++q) {
        int j = q * 4;
        mac4(ubfe_u32(p0, 30 - j, 10), ubfe_u32(p1, 30 - j, 2),
             ubfe_u32(p0, 28 - j, 10), ubfe_u32(p1, 28 - j, 2), xp4[q]);
      }
    }
  } else if (bits == 3) {
    const __half2 *pt = reinterpret_cast<const __half2 *>(s_u4);
    auto mac4 = [&](uint32_t w10_a, uint32_t c4_a, uint32_t w10_b, uint32_t c4_b, float4 xv) {
      float2 wa = __half22float2(pt[(w10_a << 4) | c4_a]);
      float2 wb = __half22float2(pt[(w10_b << 4) | c4_b]);
      acc0 = fmaf(wa.x, xv.x, acc0);
      acc1 = fmaf(wa.y, xv.y, acc1);
      acc2 = fmaf(wb.x, xv.z, acc2);
      acc3 = fmaf(wb.y, xv.w, acc3);
    };
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
      mac4(ubfe_u32(hi, 6, 10), ubfe_u32(c0,  0, 4), ubfe_u32(hi, 4, 10), ubfe_u32(c0,  4, 4), xp4[0]);
      mac4(ubfe_u32(hi, 2, 10), ubfe_u32(c0,  8, 4), ubfe_u32(hi, 0, 10), ubfe_u32(c0, 12, 4), xp4[1]);
      mac4(ubfe_u32(p0, 22, 10), ubfe_u32(c0, 16, 4), ubfe_u32(p0, 20, 10), ubfe_u32(c0, 20, 4), xp4[2]);
      mac4(ubfe_u32(p0, 18, 10), ubfe_u32(c0, 24, 4), ubfe_u32(p0, 16, 10), ubfe_u32(c0, 28, 4), xp4[3]);
      mac4(ubfe_u32(p0, 14, 10), ubfe_u32(c1,  0, 4), ubfe_u32(p0, 12, 10), ubfe_u32(c1,  4, 4), xp4[4]);
      mac4(ubfe_u32(p0, 10, 10), ubfe_u32(c1,  8, 4), ubfe_u32(p0,  8, 10), ubfe_u32(c1, 12, 4), xp4[5]);
      mac4(ubfe_u32(p0,  6, 10), ubfe_u32(c1, 16, 4), ubfe_u32(p0,  4, 10), ubfe_u32(c1, 20, 4), xp4[6]);
      mac4(ubfe_u32(p0,  2, 10), ubfe_u32(c1, 24, 4), ubfe_u32(p0,  0, 10), ubfe_u32(c1, 28, 4), xp4[7]);
    }
  } else if (bits == 4) {
    const float *tbl = reinterpret_cast<const float *>(s_u4);
    const float *global_tbl = reinterpret_cast<const float *>(g4);
#define TRELLIS_W4(NUMBER, INDEX) trellis_weight_at<TRELLIS_GLOBAL_LOOKUPS_PER_CHUNK_B4>(NUMBER, INDEX, tbl, global_tbl)
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (4 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
      { float4 xv = xp4[0];
        acc0 = fmaf(TRELLIS_W4((0) * 4 + 0, (ubfe_u32(hi, 7, 9) << 3) | ubfe_u32(c0, 0, 3)), xv.x, acc0);
        acc1 = fmaf(TRELLIS_W4((0) * 4 + 1, (ubfe_u32(hi, 6, 9) << 3) | ubfe_u32(c0, 3, 3)), xv.y, acc1);
        acc2 = fmaf(TRELLIS_W4((0) * 4 + 2, (ubfe_u32(hi, 5, 9) << 3) | ubfe_u32(c0, 6, 3)), xv.z, acc2);
        acc3 = fmaf(TRELLIS_W4((0) * 4 + 3, (ubfe_u32(hi, 4, 9) << 3) | ubfe_u32(c0, 9, 3)), xv.w, acc3); }
      { float4 xv = xp4[1];
        acc0 = fmaf(TRELLIS_W4((1) * 4 + 0, (ubfe_u32(hi, 3, 9) << 3) | ubfe_u32(c0, 12, 3)), xv.x, acc0);
        acc1 = fmaf(TRELLIS_W4((1) * 4 + 1, (ubfe_u32(hi, 2, 9) << 3) | ubfe_u32(c0, 15, 3)), xv.y, acc1);
        acc2 = fmaf(TRELLIS_W4((1) * 4 + 2, (ubfe_u32(hi, 1, 9) << 3) | ubfe_u32(c0, 18, 3)), xv.z, acc2);
        acc3 = fmaf(TRELLIS_W4((1) * 4 + 3, (ubfe_u32(hi, 0, 9) << 3) | ubfe_u32(c0, 21, 3)), xv.w, acc3); }
      { float4 xv = xp4[2];
        acc0 = fmaf(TRELLIS_W4((2) * 4 + 0, (ubfe_u32(p0, 23, 9) << 3) | ubfe_u32(c0, 24, 3)), xv.x, acc0);
        acc1 = fmaf(TRELLIS_W4((2) * 4 + 1, (ubfe_u32(p0, 22, 9) << 3) | ubfe_u32(c0, 27, 3)), xv.y, acc1);
        acc2 = fmaf(TRELLIS_W4((2) * 4 + 2, (ubfe_u32(p0, 21, 9) << 3) | ubfe_u32(c1, 0, 3)), xv.z, acc2);
        acc3 = fmaf(TRELLIS_W4((2) * 4 + 3, (ubfe_u32(p0, 20, 9) << 3) | ubfe_u32(c1, 3, 3)), xv.w, acc3); }
      { float4 xv = xp4[3];
        acc0 = fmaf(TRELLIS_W4((3) * 4 + 0, (ubfe_u32(p0, 19, 9) << 3) | ubfe_u32(c1, 6, 3)), xv.x, acc0);
        acc1 = fmaf(TRELLIS_W4((3) * 4 + 1, (ubfe_u32(p0, 18, 9) << 3) | ubfe_u32(c1, 9, 3)), xv.y, acc1);
        acc2 = fmaf(TRELLIS_W4((3) * 4 + 2, (ubfe_u32(p0, 17, 9) << 3) | ubfe_u32(c1, 12, 3)), xv.z, acc2);
        acc3 = fmaf(TRELLIS_W4((3) * 4 + 3, (ubfe_u32(p0, 16, 9) << 3) | ubfe_u32(c1, 15, 3)), xv.w, acc3); }
      { float4 xv = xp4[4];
        acc0 = fmaf(TRELLIS_W4((4) * 4 + 0, (ubfe_u32(p0, 15, 9) << 3) | ubfe_u32(c1, 18, 3)), xv.x, acc0);
        acc1 = fmaf(TRELLIS_W4((4) * 4 + 1, (ubfe_u32(p0, 14, 9) << 3) | ubfe_u32(c1, 21, 3)), xv.y, acc1);
        acc2 = fmaf(TRELLIS_W4((4) * 4 + 2, (ubfe_u32(p0, 13, 9) << 3) | ubfe_u32(c1, 24, 3)), xv.z, acc2);
        acc3 = fmaf(TRELLIS_W4((4) * 4 + 3, (ubfe_u32(p0, 12, 9) << 3) | ubfe_u32(c1, 27, 3)), xv.w, acc3); }
      { float4 xv = xp4[5];
        acc0 = fmaf(TRELLIS_W4((5) * 4 + 0, (ubfe_u32(p0, 11, 9) << 3) | ubfe_u32(c2, 0, 3)), xv.x, acc0);
        acc1 = fmaf(TRELLIS_W4((5) * 4 + 1, (ubfe_u32(p0, 10, 9) << 3) | ubfe_u32(c2, 3, 3)), xv.y, acc1);
        acc2 = fmaf(TRELLIS_W4((5) * 4 + 2, (ubfe_u32(p0, 9, 9) << 3) | ubfe_u32(c2, 6, 3)), xv.z, acc2);
        acc3 = fmaf(TRELLIS_W4((5) * 4 + 3, (ubfe_u32(p0, 8, 9) << 3) | ubfe_u32(c2, 9, 3)), xv.w, acc3); }
      { float4 xv = xp4[6];
        acc0 = fmaf(TRELLIS_W4((6) * 4 + 0, (ubfe_u32(p0, 7, 9) << 3) | ubfe_u32(c2, 12, 3)), xv.x, acc0);
        acc1 = fmaf(TRELLIS_W4((6) * 4 + 1, (ubfe_u32(p0, 6, 9) << 3) | ubfe_u32(c2, 15, 3)), xv.y, acc1);
        acc2 = fmaf(TRELLIS_W4((6) * 4 + 2, (ubfe_u32(p0, 5, 9) << 3) | ubfe_u32(c2, 18, 3)), xv.z, acc2);
        acc3 = fmaf(TRELLIS_W4((6) * 4 + 3, (ubfe_u32(p0, 4, 9) << 3) | ubfe_u32(c2, 21, 3)), xv.w, acc3); }
      { float4 xv = xp4[7];
        uint32_t ch30 = (c0 >> 30) | (((c1 >> 30) & 1u) << 2);
        uint32_t ch31 = (c1 >> 31) | ((c2 >> 30) << 1);
        acc0 = fmaf(TRELLIS_W4((7) * 4 + 0, (ubfe_u32(p0, 3, 9) << 3) | ubfe_u32(c2, 24, 3)), xv.x, acc0);
        acc1 = fmaf(TRELLIS_W4((7) * 4 + 1, (ubfe_u32(p0, 2, 9) << 3) | ubfe_u32(c2, 27, 3)), xv.y, acc1);
        acc2 = fmaf(TRELLIS_W4((7) * 4 + 2, (ubfe_u32(p0, 1, 9) << 3) | ch30), xv.z, acc2);
        acc3 = fmaf(TRELLIS_W4((7) * 4 + 3, (ubfe_u32(p0, 0, 9) << 3) | ch31), xv.w, acc3); }
    }
  } else {
    const float *tbl = reinterpret_cast<const float *>(s_u4);
    const float *global_tbl = reinterpret_cast<const float *>(g4);
#define TRELLIS_W5(NUMBER, INDEX) trellis_weight_at<TRELLIS_GLOBAL_LOOKUPS_PER_CHUNK_B5>(NUMBER, INDEX, tbl, global_tbl)
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96], c3 = wp[128];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
      { float4 xv = xp4[0];
        acc0 = fmaf(TRELLIS_W5((0) * 4 + 0, (ubfe_u32(hi, 7, 9) << 4) | ubfe_u32(c0, 0, 4)), xv.x, acc0);
        acc1 = fmaf(TRELLIS_W5((0) * 4 + 1, (ubfe_u32(hi, 6, 9) << 4) | ubfe_u32(c0, 4, 4)), xv.y, acc1);
        acc2 = fmaf(TRELLIS_W5((0) * 4 + 2, (ubfe_u32(hi, 5, 9) << 4) | ubfe_u32(c0, 8, 4)), xv.z, acc2);
        acc3 = fmaf(TRELLIS_W5((0) * 4 + 3, (ubfe_u32(hi, 4, 9) << 4) | ubfe_u32(c0, 12, 4)), xv.w, acc3); }
      { float4 xv = xp4[1];
        acc0 = fmaf(TRELLIS_W5((1) * 4 + 0, (ubfe_u32(hi, 3, 9) << 4) | ubfe_u32(c0, 16, 4)), xv.x, acc0);
        acc1 = fmaf(TRELLIS_W5((1) * 4 + 1, (ubfe_u32(hi, 2, 9) << 4) | ubfe_u32(c0, 20, 4)), xv.y, acc1);
        acc2 = fmaf(TRELLIS_W5((1) * 4 + 2, (ubfe_u32(hi, 1, 9) << 4) | ubfe_u32(c0, 24, 4)), xv.z, acc2);
        acc3 = fmaf(TRELLIS_W5((1) * 4 + 3, (ubfe_u32(hi, 0, 9) << 4) | ubfe_u32(c0, 28, 4)), xv.w, acc3); }
      uint32_t cs[3] = {c1, c2, c3};
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        int jb = 8 + g * 8;
        uint32_t cg = cs[g];
        { float4 xv = xp4[2 + g * 2];
          acc0 = fmaf(TRELLIS_W5((2 + g * 2) * 4 + 0, (ubfe_u32(p0, 31 - jb, 9) << 4) | ubfe_u32(cg, 0, 4)), xv.x, acc0);
          acc1 = fmaf(TRELLIS_W5((2 + g * 2) * 4 + 1, (ubfe_u32(p0, 30 - jb, 9) << 4) | ubfe_u32(cg, 4, 4)), xv.y, acc1);
          acc2 = fmaf(TRELLIS_W5((2 + g * 2) * 4 + 2, (ubfe_u32(p0, 29 - jb, 9) << 4) | ubfe_u32(cg, 8, 4)), xv.z, acc2);
          acc3 = fmaf(TRELLIS_W5((2 + g * 2) * 4 + 3, (ubfe_u32(p0, 28 - jb, 9) << 4) | ubfe_u32(cg, 12, 4)), xv.w, acc3); }
        { float4 xv = xp4[3 + g * 2];
          acc0 = fmaf(TRELLIS_W5((3 + g * 2) * 4 + 0, (ubfe_u32(p0, 27 - jb, 9) << 4) | ubfe_u32(cg, 16, 4)), xv.x, acc0);
          acc1 = fmaf(TRELLIS_W5((3 + g * 2) * 4 + 1, (ubfe_u32(p0, 26 - jb, 9) << 4) | ubfe_u32(cg, 20, 4)), xv.y, acc1);
          acc2 = fmaf(TRELLIS_W5((3 + g * 2) * 4 + 2, (ubfe_u32(p0, 25 - jb, 9) << 4) | ubfe_u32(cg, 24, 4)), xv.z, acc2);
          acc3 = fmaf(TRELLIS_W5((3 + g * 2) * 4 + 3, (ubfe_u32(p0, 24 - jb, 9) << 4) | ubfe_u32(cg, 28, 4)), xv.w, acc3); }
      }
    }
  }
#undef TRELLIS_W4
#undef TRELLIS_W5
  const float y = ((acc0 + acc1) + (acc2 + acc3)) * meta.scale;
  if constexpr (SWIGLU) {
    const float neighbour = __shfl_xor(y, 1);
    if ((lane & 1) == 0)
      y_out[size_t(slot) * (ROWS / 2) + (row >> 1)] = clipped_swiglu(y, neighbour, route_weights[slot]);
  } else {
    y_out[size_t(slot) * ROWS + row] = y;
  }
}

// Ultra-fast RDNA4 Trellis MoE GEMV with 2-weight pair LUT for bits==2 + K$-direct x:
//   - `BLOCK_THREADS = 96` (3 waves/block) -> grid = dim3(24, 8) = 192 blocks = EXACT 6x32 CUs (ZERO tail!)
//   - `PAIR2_F16 = true`: bits==2 uses 16 KB `__half2` pair LUT (1 ds_read_b32 per 2 weights -> 2x fewer LDS ops & bank conflicts!)
//   - `PAIR2_F16 = false`: bits==2 uses 32 KB `float2` pair LUT (bit-exact FP32, 1 ds_read_b64 per 2 weights!)
template <int COLS, bool DOWN, int BLOCK_THREADS, bool PAIR2_F16>
__global__ __launch_bounds__(BLOCK_THREADS) void trellis_moe_gemv_pair2_kcache(
    const TrellisExpertMeta *__restrict__ metas,
    const int *__restrict__ routed_ids,
    const float *__restrict__ x_in,
    const void *__restrict__ pair_tbl2, // __half2[4096] (16KB) if PAIR2_F16 else float2[4096] (32KB)
    const float *__restrict__ tbl3,
    const float *__restrict__ tbl4,
    const float *__restrict__ tbl5,
    float *__restrict__ y_out)
{
  constexpr int ROWS = 2304;
  constexpr int COL_CHUNKS = COLS / 32;
  constexpr int WAVES = BLOCK_THREADS / 32;

  const int slot = blockIdx.y;
  const int e = routed_ids[slot];
  const TrellisExpertMeta meta = metas[e];
  const int bits = meta.bits;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * WAVES + wave;
  const int row = rg * 32 + lane;

  extern __shared__ uint4 s_u4[];
  const uint4 *g4 = nullptr;
  int n_u4 = 0;
  if (bits == 2) {
    g4 = reinterpret_cast<const uint4 *>(pair_tbl2);
    n_u4 = PAIR2_F16 ? (4096 * 4 / 16) : (4096 * 8 / 16); // 1024 or 2048 uint4s
  } else {
    const float *gt = (bits == 3) ? tbl3 : (bits == 4) ? tbl4 : tbl5;
    g4 = reinterpret_cast<const uint4 *>(gt);
    n_u4 = (512 << (bits - 1)) >> 2;
  }
  for (int i = tid; i < n_u4; i += BLOCK_THREADS)
    s_u4[i] = g4[i];
  __syncthreads();

  if (row >= ROWS)
    return;

  const float *x_src = DOWN ? (x_in + slot * COLS) : x_in;
  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * bits * 32 + lane;
  uint32_t state = uint32_t(meta.starts[row]);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  if (bits == 2) {
    const __half2 *pt16 = reinterpret_cast<const __half2 *>(s_u4);
    const float2 *pt32 = reinterpret_cast<const float2 *>(s_u4);
    auto mac4 = [&](uint32_t w10_a, uint32_t c2_a, uint32_t w10_b, uint32_t c2_b, float4 xv) {
      float2 wa, wb;
      if constexpr (PAIR2_F16) {
        wa = __half22float2(pt16[(w10_a << 2) | c2_a]);
        wb = __half22float2(pt16[(w10_b << 2) | c2_b]);
      } else {
        wa = pt32[(w10_a << 2) | c2_a];
        wb = pt32[(w10_b << 2) | c2_b];
      }
      acc0 = fmaf(wa.x, xv.x, acc0);
      acc1 = fmaf(wa.y, xv.y, acc1);
      acc2 = fmaf(wb.x, xv.z, acc2);
      acc3 = fmaf(wb.y, xv.w, acc3);
    };
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (2 * 32);
      uint32_t p0 = wp[0], p1 = wp[32];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
      mac4(ubfe_u32(hi, 6, 10), ubfe_u32(p1, 30, 2), ubfe_u32(hi, 4, 10), ubfe_u32(p1, 28, 2), xp4[0]);
      mac4(ubfe_u32(hi, 2, 10), ubfe_u32(p1, 26, 2), ubfe_u32(hi, 0, 10), ubfe_u32(p1, 24, 2), xp4[1]);
#pragma unroll
      for (int q = 2; q < 8; ++q) {
        int j = q * 4;
        mac4(ubfe_u32(p0, 30 - j, 10), ubfe_u32(p1, 30 - j, 2),
             ubfe_u32(p0, 28 - j, 10), ubfe_u32(p1, 28 - j, 2), xp4[q]);
      }
    }
  } else {
    const float *tbl = reinterpret_cast<const float *>(s_u4);
    if (bits == 3) {
      for (int cc = 0; cc < COL_CHUNKS; ++cc) {
        const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
        uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64];
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
        {
          float4 xv = xp4[0];
          acc0 = fmaf(tbl[(ubfe_u32(hi, 7, 9) << 2) | ubfe_u32(c0, 0, 2)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(hi, 6, 9) << 2) | ubfe_u32(c0, 2, 2)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(hi, 5, 9) << 2) | ubfe_u32(c0, 4, 2)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(hi, 4, 9) << 2) | ubfe_u32(c0, 6, 2)], xv.w, acc3);
        }
        {
          float4 xv = xp4[1];
          acc0 = fmaf(tbl[(ubfe_u32(hi, 3, 9) << 2) | ubfe_u32(c0, 8, 2)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(hi, 2, 9) << 2) | ubfe_u32(c0, 10, 2)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(hi, 1, 9) << 2) | ubfe_u32(c0, 12, 2)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(hi, 0, 9) << 2) | ubfe_u32(c0, 14, 2)], xv.w, acc3);
        }
#pragma unroll
        for (int q = 2; q < 4; ++q) {
          int j = q * 4;
          float4 xv = xp4[q];
          acc0 = fmaf(tbl[(ubfe_u32(p0, 31 - j, 9) << 2) | ubfe_u32(c0, 2 * j, 2)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(p0, 30 - j, 9) << 2) | ubfe_u32(c0, 2 * j + 2, 2)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(p0, 29 - j, 9) << 2) | ubfe_u32(c0, 2 * j + 4, 2)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(p0, 28 - j, 9) << 2) | ubfe_u32(c0, 2 * j + 6, 2)], xv.w, acc3);
        }
#pragma unroll
        for (int q = 4; q < 8; ++q) {
          int j = q * 4;
          int k = j - 16;
          float4 xv = xp4[q];
          acc0 = fmaf(tbl[(ubfe_u32(p0, 31 - j, 9) << 2) | ubfe_u32(c1, 2 * k, 2)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(p0, 30 - j, 9) << 2) | ubfe_u32(c1, 2 * k + 2, 2)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(p0, 29 - j, 9) << 2) | ubfe_u32(c1, 2 * k + 4, 2)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(p0, 28 - j, 9) << 2) | ubfe_u32(c1, 2 * k + 6, 2)], xv.w, acc3);
        }
      }
    } else if (bits == 4) {
      for (int cc = 0; cc < COL_CHUNKS; ++cc) {
        const uint32_t *wp = wbase + size_t(cc) * (4 * 32);
        uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96];
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
        {
          float4 xv = xp4[0];
          acc0 = fmaf(tbl[(ubfe_u32(hi, 7, 9) << 3) | ubfe_u32(c0, 0, 3)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(hi, 6, 9) << 3) | ubfe_u32(c0, 3, 3)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(hi, 5, 9) << 3) | ubfe_u32(c0, 6, 3)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(hi, 4, 9) << 3) | ubfe_u32(c0, 9, 3)], xv.w, acc3);
        }
        {
          float4 xv = xp4[1];
          acc0 = fmaf(tbl[(ubfe_u32(hi, 3, 9) << 3) | ubfe_u32(c0, 12, 3)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(hi, 2, 9) << 3) | ubfe_u32(c0, 15, 3)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(hi, 1, 9) << 3) | ubfe_u32(c0, 18, 3)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(hi, 0, 9) << 3) | ubfe_u32(c0, 21, 3)], xv.w, acc3);
        }
        {
          float4 xv = xp4[2];
          acc0 = fmaf(tbl[(ubfe_u32(p0, 23, 9) << 3) | ubfe_u32(c0, 24, 3)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(p0, 22, 9) << 3) | ubfe_u32(c0, 27, 3)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(p0, 21, 9) << 3) | ubfe_u32(c1, 0, 3)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(p0, 20, 9) << 3) | ubfe_u32(c1, 3, 3)], xv.w, acc3);
        }
        {
          float4 xv = xp4[3];
          acc0 = fmaf(tbl[(ubfe_u32(p0, 19, 9) << 3) | ubfe_u32(c1, 6, 3)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(p0, 18, 9) << 3) | ubfe_u32(c1, 9, 3)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(p0, 17, 9) << 3) | ubfe_u32(c1, 12, 3)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(p0, 16, 9) << 3) | ubfe_u32(c1, 15, 3)], xv.w, acc3);
        }
        {
          float4 xv = xp4[4];
          acc0 = fmaf(tbl[(ubfe_u32(p0, 15, 9) << 3) | ubfe_u32(c1, 18, 3)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(p0, 14, 9) << 3) | ubfe_u32(c1, 21, 3)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(p0, 13, 9) << 3) | ubfe_u32(c1, 24, 3)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(p0, 12, 9) << 3) | ubfe_u32(c1, 27, 3)], xv.w, acc3);
        }
        {
          float4 xv = xp4[5];
          acc0 = fmaf(tbl[(ubfe_u32(p0, 11, 9) << 3) | ubfe_u32(c2, 0, 3)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(p0, 10, 9) << 3) | ubfe_u32(c2, 3, 3)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(p0, 9, 9) << 3) | ubfe_u32(c2, 6, 3)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(p0, 8, 9) << 3) | ubfe_u32(c2, 9, 3)], xv.w, acc3);
        }
        {
          float4 xv = xp4[6];
          acc0 = fmaf(tbl[(ubfe_u32(p0, 7, 9) << 3) | ubfe_u32(c2, 12, 3)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(p0, 6, 9) << 3) | ubfe_u32(c2, 15, 3)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(p0, 5, 9) << 3) | ubfe_u32(c2, 18, 3)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(p0, 4, 9) << 3) | ubfe_u32(c2, 21, 3)], xv.w, acc3);
        }
        {
          float4 xv = xp4[7];
          uint32_t ch30 = (c0 >> 30) | (((c1 >> 30) & 1u) << 2);
          uint32_t ch31 = (c1 >> 31) | ((c2 >> 30) << 1);
          acc0 = fmaf(tbl[(ubfe_u32(p0, 3, 9) << 3) | ubfe_u32(c2, 24, 3)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(p0, 2, 9) << 3) | ubfe_u32(c2, 27, 3)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(p0, 1, 9) << 3) | ch30], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(p0, 0, 9) << 3) | ch31], xv.w, acc3);
        }
      }
    } else {
      for (int cc = 0; cc < COL_CHUNKS; ++cc) {
        const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
        uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96], c3 = wp[128];
        uint32_t hi = (state << 8) | (p0 >> 24);
        state = p0;
        const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
        {
          float4 xv = xp4[0];
          acc0 = fmaf(tbl[(ubfe_u32(hi, 7, 9) << 4) | ubfe_u32(c0, 0, 4)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(hi, 6, 9) << 4) | ubfe_u32(c0, 4, 4)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(hi, 5, 9) << 4) | ubfe_u32(c0, 8, 4)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(hi, 4, 9) << 4) | ubfe_u32(c0, 12, 4)], xv.w, acc3);
        }
        {
          float4 xv = xp4[1];
          acc0 = fmaf(tbl[(ubfe_u32(hi, 3, 9) << 4) | ubfe_u32(c0, 16, 4)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(hi, 2, 9) << 4) | ubfe_u32(c0, 20, 4)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(hi, 1, 9) << 4) | ubfe_u32(c0, 24, 4)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(hi, 0, 9) << 4) | ubfe_u32(c0, 28, 4)], xv.w, acc3);
        }
        uint32_t cs[3] = {c1, c2, c3};
#pragma unroll
        for (int g = 0; g < 3; ++g) {
          int jb = 8 + g * 8;
          uint32_t cg = cs[g];
          {
            float4 xv = xp4[2 + g * 2];
            acc0 = fmaf(tbl[(ubfe_u32(p0, 31 - jb, 9) << 4) | ubfe_u32(cg, 0, 4)], xv.x, acc0);
            acc1 = fmaf(tbl[(ubfe_u32(p0, 30 - jb, 9) << 4) | ubfe_u32(cg, 4, 4)], xv.y, acc1);
            acc2 = fmaf(tbl[(ubfe_u32(p0, 29 - jb, 9) << 4) | ubfe_u32(cg, 8, 4)], xv.z, acc2);
            acc3 = fmaf(tbl[(ubfe_u32(p0, 28 - jb, 9) << 4) | ubfe_u32(cg, 12, 4)], xv.w, acc3);
          }
          {
            float4 xv = xp4[3 + g * 2];
            acc0 = fmaf(tbl[(ubfe_u32(p0, 27 - jb, 9) << 4) | ubfe_u32(cg, 16, 4)], xv.x, acc0);
            acc1 = fmaf(tbl[(ubfe_u32(p0, 26 - jb, 9) << 4) | ubfe_u32(cg, 20, 4)], xv.y, acc1);
            acc2 = fmaf(tbl[(ubfe_u32(p0, 25 - jb, 9) << 4) | ubfe_u32(cg, 24, 4)], xv.z, acc2);
            acc3 = fmaf(tbl[(ubfe_u32(p0, 24 - jb, 9) << 4) | ubfe_u32(cg, 28, 4)], xv.w, acc3);
          }
        }
      }
    }
  }
  y_out[size_t(slot) * ROWS + row] = ((acc0 + acc1) + (acc2 + acc3)) * meta.scale;
}

// Ultra-fast RDNA4 Trellis MoE GEMV:
//   - `x` is UNIFORM across all 32 Wave32 lanes -> read directly from RDNA4's 16 KB Scalar K$ cache
//     (`s_load_b128` via `const float4*`)! ZERO `s_x` in LDS, ZERO LDS bandwidth contention!
//   - `USE_LDS_TBL=true`: ONLY `float s_tbl[512<<(bits-1)]` lives in LDS (4/8/16/32 KB -> 100% exact FP32,
//     ZERO v_cvt_f32_f16, 2x-8x occupancy!).
//   - `USE_LDS_TBL=false`: ZERO LDS at all (max occupancy 16+ waves/CU, `tbl` in 32 KB L0 cache!).
template <int COLS, bool DOWN, int BLOCK_THREADS, bool USE_LDS_TBL>
__global__ __launch_bounds__(BLOCK_THREADS) void trellis_moe_gemv_kcache(
    const TrellisExpertMeta *__restrict__ metas,
    const int *__restrict__ routed_ids,
    const float *__restrict__ x_in,
    const float *__restrict__ tbl2,
    const float *__restrict__ tbl3,
    const float *__restrict__ tbl4,
    const float *__restrict__ tbl5,
    float *__restrict__ y_out)
{
  constexpr int ROWS = 2304;
  constexpr int COL_CHUNKS = COLS / 32;
  constexpr int WAVES = BLOCK_THREADS / 32;

  const int slot = blockIdx.y;
  const int e = routed_ids[slot];
  const TrellisExpertMeta meta = metas[e];
  const int bits = meta.bits;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * WAVES + wave;
  const int row = rg * 32 + lane;

  const float *g_tbl = (bits == 2) ? tbl2 : (bits == 3) ? tbl3 : (bits == 4) ? tbl4 : tbl5;
  const float *tbl = g_tbl;

  if constexpr (USE_LDS_TBL) {
    extern __shared__ float s_tbl[];
    const int tbl_u4 = (512 << (bits - 1)) >> 2; // 4 floats per uint4
    const uint4 *g4 = reinterpret_cast<const uint4 *>(g_tbl);
    uint4 *s4 = reinterpret_cast<uint4 *>(s_tbl);
    for (int i = tid; i < tbl_u4; i += BLOCK_THREADS)
      s4[i] = g4[i];
    __syncthreads();
    tbl = s_tbl;
  }

  if (row >= ROWS)
    return;

  const float *x_src = DOWN ? (x_in + slot * COLS) : x_in;
  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * bits * 32 + lane;
  uint32_t state = uint32_t(meta.starts[row]);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  if (bits == 2) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (2 * 32);
      uint32_t p0 = wp[0], p1 = wp[32];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
      {
        float4 xv = xp4[0];
        acc0 = fmaf(tbl[(ubfe_u32(hi, 7, 9) << 1) | ubfe_u32(p1, 31, 1)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(hi, 6, 9) << 1) | ubfe_u32(p1, 30, 1)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(hi, 5, 9) << 1) | ubfe_u32(p1, 29, 1)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(hi, 4, 9) << 1) | ubfe_u32(p1, 28, 1)], xv.w, acc3);
      }
      {
        float4 xv = xp4[1];
        acc0 = fmaf(tbl[(ubfe_u32(hi, 3, 9) << 1) | ubfe_u32(p1, 27, 1)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(hi, 2, 9) << 1) | ubfe_u32(p1, 26, 1)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(hi, 1, 9) << 1) | ubfe_u32(p1, 25, 1)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(hi, 0, 9) << 1) | ubfe_u32(p1, 24, 1)], xv.w, acc3);
      }
#pragma unroll
      for (int q = 2; q < 8; ++q) {
        int j = q * 4;
        float4 xv = xp4[q];
        acc0 = fmaf(tbl[(ubfe_u32(p0, 31 - j, 9) << 1) | ubfe_u32(p1, 31 - j, 1)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(p0, 30 - j, 9) << 1) | ubfe_u32(p1, 30 - j, 1)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(p0, 29 - j, 9) << 1) | ubfe_u32(p1, 29 - j, 1)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(p0, 28 - j, 9) << 1) | ubfe_u32(p1, 28 - j, 1)], xv.w, acc3);
      }
    }
  } else if (bits == 3) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
      {
        float4 xv = xp4[0];
        acc0 = fmaf(tbl[(ubfe_u32(hi, 7, 9) << 2) | ubfe_u32(c0, 0, 2)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(hi, 6, 9) << 2) | ubfe_u32(c0, 2, 2)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(hi, 5, 9) << 2) | ubfe_u32(c0, 4, 2)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(hi, 4, 9) << 2) | ubfe_u32(c0, 6, 2)], xv.w, acc3);
      }
      {
        float4 xv = xp4[1];
        acc0 = fmaf(tbl[(ubfe_u32(hi, 3, 9) << 2) | ubfe_u32(c0, 8, 2)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(hi, 2, 9) << 2) | ubfe_u32(c0, 10, 2)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(hi, 1, 9) << 2) | ubfe_u32(c0, 12, 2)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(hi, 0, 9) << 2) | ubfe_u32(c0, 14, 2)], xv.w, acc3);
      }
#pragma unroll
      for (int q = 2; q < 4; ++q) {
        int j = q * 4;
        float4 xv = xp4[q];
        acc0 = fmaf(tbl[(ubfe_u32(p0, 31 - j, 9) << 2) | ubfe_u32(c0, 2 * j, 2)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(p0, 30 - j, 9) << 2) | ubfe_u32(c0, 2 * j + 2, 2)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(p0, 29 - j, 9) << 2) | ubfe_u32(c0, 2 * j + 4, 2)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(p0, 28 - j, 9) << 2) | ubfe_u32(c0, 2 * j + 6, 2)], xv.w, acc3);
      }
#pragma unroll
      for (int q = 4; q < 8; ++q) {
        int j = q * 4;
        int k = j - 16;
        float4 xv = xp4[q];
        acc0 = fmaf(tbl[(ubfe_u32(p0, 31 - j, 9) << 2) | ubfe_u32(c1, 2 * k, 2)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(p0, 30 - j, 9) << 2) | ubfe_u32(c1, 2 * k + 2, 2)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(p0, 29 - j, 9) << 2) | ubfe_u32(c1, 2 * k + 4, 2)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(p0, 28 - j, 9) << 2) | ubfe_u32(c1, 2 * k + 6, 2)], xv.w, acc3);
      }
    }
  } else if (bits == 4) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (4 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
      {
        float4 xv = xp4[0];
        acc0 = fmaf(tbl[(ubfe_u32(hi, 7, 9) << 3) | ubfe_u32(c0, 0, 3)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(hi, 6, 9) << 3) | ubfe_u32(c0, 3, 3)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(hi, 5, 9) << 3) | ubfe_u32(c0, 6, 3)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(hi, 4, 9) << 3) | ubfe_u32(c0, 9, 3)], xv.w, acc3);
      }
      {
        float4 xv = xp4[1];
        acc0 = fmaf(tbl[(ubfe_u32(hi, 3, 9) << 3) | ubfe_u32(c0, 12, 3)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(hi, 2, 9) << 3) | ubfe_u32(c0, 15, 3)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(hi, 1, 9) << 3) | ubfe_u32(c0, 18, 3)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(hi, 0, 9) << 3) | ubfe_u32(c0, 21, 3)], xv.w, acc3);
      }
      {
        float4 xv = xp4[2];
        acc0 = fmaf(tbl[(ubfe_u32(p0, 23, 9) << 3) | ubfe_u32(c0, 24, 3)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(p0, 22, 9) << 3) | ubfe_u32(c0, 27, 3)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(p0, 21, 9) << 3) | ubfe_u32(c1, 0, 3)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(p0, 20, 9) << 3) | ubfe_u32(c1, 3, 3)], xv.w, acc3);
      }
      {
        float4 xv = xp4[3];
        acc0 = fmaf(tbl[(ubfe_u32(p0, 19, 9) << 3) | ubfe_u32(c1, 6, 3)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(p0, 18, 9) << 3) | ubfe_u32(c1, 9, 3)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(p0, 17, 9) << 3) | ubfe_u32(c1, 12, 3)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(p0, 16, 9) << 3) | ubfe_u32(c1, 15, 3)], xv.w, acc3);
      }
      {
        float4 xv = xp4[4];
        acc0 = fmaf(tbl[(ubfe_u32(p0, 15, 9) << 3) | ubfe_u32(c1, 18, 3)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(p0, 14, 9) << 3) | ubfe_u32(c1, 21, 3)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(p0, 13, 9) << 3) | ubfe_u32(c1, 24, 3)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(p0, 12, 9) << 3) | ubfe_u32(c1, 27, 3)], xv.w, acc3);
      }
      {
        float4 xv = xp4[5];
        acc0 = fmaf(tbl[(ubfe_u32(p0, 11, 9) << 3) | ubfe_u32(c2, 0, 3)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(p0, 10, 9) << 3) | ubfe_u32(c2, 3, 3)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(p0, 9, 9) << 3) | ubfe_u32(c2, 6, 3)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(p0, 8, 9) << 3) | ubfe_u32(c2, 9, 3)], xv.w, acc3);
      }
      {
        float4 xv = xp4[6];
        acc0 = fmaf(tbl[(ubfe_u32(p0, 7, 9) << 3) | ubfe_u32(c2, 12, 3)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(p0, 6, 9) << 3) | ubfe_u32(c2, 15, 3)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(p0, 5, 9) << 3) | ubfe_u32(c2, 18, 3)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(p0, 4, 9) << 3) | ubfe_u32(c2, 21, 3)], xv.w, acc3);
      }
      {
        float4 xv = xp4[7];
        uint32_t ch30 = (c0 >> 30) | (((c1 >> 30) & 1u) << 2);
        uint32_t ch31 = (c1 >> 31) | ((c2 >> 30) << 1);
        acc0 = fmaf(tbl[(ubfe_u32(p0, 3, 9) << 3) | ubfe_u32(c2, 24, 3)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(p0, 2, 9) << 3) | ubfe_u32(c2, 27, 3)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(p0, 1, 9) << 3) | ch30], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(p0, 0, 9) << 3) | ch31], xv.w, acc3);
      }
    }
  } else {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96], c3 = wp[128];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      const float4 *xp4 = reinterpret_cast<const float4 *>(x_src + cc * 32);
      {
        float4 xv = xp4[0];
        acc0 = fmaf(tbl[(ubfe_u32(hi, 7, 9) << 4) | ubfe_u32(c0, 0, 4)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(hi, 6, 9) << 4) | ubfe_u32(c0, 4, 4)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(hi, 5, 9) << 4) | ubfe_u32(c0, 8, 4)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(hi, 4, 9) << 4) | ubfe_u32(c0, 12, 4)], xv.w, acc3);
      }
      {
        float4 xv = xp4[1];
        acc0 = fmaf(tbl[(ubfe_u32(hi, 3, 9) << 4) | ubfe_u32(c0, 16, 4)], xv.x, acc0);
        acc1 = fmaf(tbl[(ubfe_u32(hi, 2, 9) << 4) | ubfe_u32(c0, 20, 4)], xv.y, acc1);
        acc2 = fmaf(tbl[(ubfe_u32(hi, 1, 9) << 4) | ubfe_u32(c0, 24, 4)], xv.z, acc2);
        acc3 = fmaf(tbl[(ubfe_u32(hi, 0, 9) << 4) | ubfe_u32(c0, 28, 4)], xv.w, acc3);
      }
      uint32_t cs[3] = {c1, c2, c3};
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        int jb = 8 + g * 8;
        uint32_t cg = cs[g];
        {
          float4 xv = xp4[2 + g * 2];
          acc0 = fmaf(tbl[(ubfe_u32(p0, 31 - jb, 9) << 4) | ubfe_u32(cg, 0, 4)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(p0, 30 - jb, 9) << 4) | ubfe_u32(cg, 4, 4)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(p0, 29 - jb, 9) << 4) | ubfe_u32(cg, 8, 4)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(p0, 28 - jb, 9) << 4) | ubfe_u32(cg, 12, 4)], xv.w, acc3);
        }
        {
          float4 xv = xp4[3 + g * 2];
          acc0 = fmaf(tbl[(ubfe_u32(p0, 27 - jb, 9) << 4) | ubfe_u32(cg, 16, 4)], xv.x, acc0);
          acc1 = fmaf(tbl[(ubfe_u32(p0, 26 - jb, 9) << 4) | ubfe_u32(cg, 20, 4)], xv.y, acc1);
          acc2 = fmaf(tbl[(ubfe_u32(p0, 25 - jb, 9) << 4) | ubfe_u32(cg, 24, 4)], xv.z, acc2);
          acc3 = fmaf(tbl[(ubfe_u32(p0, 24 - jb, 9) << 4) | ubfe_u32(cg, 28, 4)], xv.w, acc3);
        }
      }
    }
  }
  y_out[size_t(slot) * ROWS + row] = ((acc0 + acc1) + (acc2 + acc3)) * meta.scale;
}

// Single-stream (P=1) fused multi-expert Trellis GEMV for ALL 8 active experts in one launch!
// Grid: dim3(ROWS / 128, TOP) = dim3(18, 8) = 144 blocks (576 Wave32s across 32 CUs).
// Block: 128 threads (4 Wave32s, each lane owns 1 row).
// Template: COLS = 2304 (gate-up) or 1152 (down), DOWN = false (shared x) or true (per-slot x).
template <int COLS, bool DOWN>
__global__ __launch_bounds__(128) void trellis_moe_gemv_p1(
    const TrellisExpertMeta *__restrict__ metas, // [128]
    const int *__restrict__ routed_ids,          // [TOP]
    const float *__restrict__ x_in,              // DOWN ? [TOP, COLS] : [COLS]
    const float *__restrict__ tbl2,              // [512 * 2]
    const float *__restrict__ tbl3,              // [512 * 4]
    const float *__restrict__ tbl4,              // [512 * 8]
    const float *__restrict__ tbl5,              // [512 * 16]
    float *__restrict__ y_out)                   // [TOP, 2304]
{
  constexpr int ROWS = 2304;
  constexpr int COL_CHUNKS = COLS / 32;

  const int slot = blockIdx.y;
  const int e = routed_ids[slot];
  const TrellisExpertMeta meta = metas[e];
  const int bits = meta.bits;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * 4 + wave;
  const int row = rg * 32 + lane;

  // Dynamic/static LDS: s_x[COLS] (4.5-9.2 KB) + s_tbl[<=8192] (4-32 KB). Total <= 41.2 KB < 64 KB!
  extern __shared__ float smem[];
  float *s_x = smem;
  float *s_tbl = smem + COLS;

  // Cooperative load of x into LDS (broadcast reads across all 32 lanes!).
  const float *x_src = DOWN ? (x_in + slot * COLS) : x_in;
  for (int i = tid; i < COLS; i += 128)
    s_x[i] = x_src[i];

  // Cooperative load of ONLY this expert's table (4, 8, 16, or 32 KB) into LDS!
  const float *g_tbl = (bits == 2) ? tbl2 : (bits == 3) ? tbl3 : (bits == 4) ? tbl4 : tbl5;
  const int tbl_elems = 512 << (bits - 1);
  for (int i = tid; i < tbl_elems; i += 128)
    s_tbl[i] = g_tbl[i];
  __syncthreads();

  if (row >= ROWS)
    return;

  uint32_t state = meta.starts[row];
  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * bits * 32 + lane;
  float acc = 0.0f;

  if (bits == 2) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (2 * 32);
      uint32_t p0 = wp[0];
      uint32_t p1 = wp[32];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        uint32_t pb = p0 >> 31; p0 <<= 1;
        uint32_t c0 = p1 >> 31; p1 <<= 1;
        uint32_t win = ((state << 1) | pb) & 0x1FFu;
        state = win;
        acc = fmaf(s_tbl[(win << 1) | c0], xp[j], acc);
      }
    }
  } else if (bits == 3) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
      uint32_t p0 = wp[0];
      uint32_t p1 = wp[32];
      uint32_t p2 = wp[64];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        uint32_t pb = p0 >> 31; p0 <<= 1;
        uint32_t ch = (p1 >> 31) | ((p2 >> 31) << 1);
        p1 <<= 1; p2 <<= 1;
        uint32_t win = ((state << 1) | pb) & 0x1FFu;
        state = win;
        acc = fmaf(s_tbl[(win << 2) | ch], xp[j], acc);
      }
    }
  } else if (bits == 4) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (4 * 32);
      uint32_t p0 = wp[0];
      uint32_t p1 = wp[32];
      uint32_t p2 = wp[64];
      uint32_t p3 = wp[96];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        uint32_t pb = p0 >> 31; p0 <<= 1;
        uint32_t ch = (p1 >> 31) | ((p2 >> 31) << 1) | ((p3 >> 31) << 2);
        p1 <<= 1; p2 <<= 1; p3 <<= 1;
        uint32_t win = ((state << 1) | pb) & 0x1FFu;
        state = win;
        acc = fmaf(s_tbl[(win << 3) | ch], xp[j], acc);
      }
    }
  } else {
    // bits == 5
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      uint32_t p0 = wp[0];
      uint32_t p1 = wp[32];
      uint32_t p2 = wp[64];
      uint32_t p3 = wp[96];
      uint32_t p4 = wp[128];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        uint32_t pb = p0 >> 31; p0 <<= 1;
        uint32_t ch = (p1 >> 31) | ((p2 >> 31) << 1) | ((p3 >> 31) << 2) | ((p4 >> 31) << 3);
        p1 <<= 1; p2 <<= 1; p3 <<= 1; p4 <<= 1;
        uint32_t win = ((state << 1) | pb) & 0x1FFu;
        state = win;
        acc = fmaf(s_tbl[(win << 4) | ch], xp[j], acc);
      }
    }
  }

  y_out[size_t(slot) * ROWS + row] = acc * meta.scale;
}

// High-occupancy RDNA4 variant: ONLY `s_x` (4.5-9.2 KB) in LDS; all 4 Trellis tables (60 KB total)
// stream through RDNA4's 32KB L0 / 256KB L1 / 4MB L2 cache! Allows up to 6 blocks (24 Wave32s)
// resident per CU instead of 1 block (4 Wave32s) when LDS was 42 KB!
template <int COLS, bool DOWN>
__global__ __launch_bounds__(128) void trellis_moe_gemv_p1_l1tbl(
    const TrellisExpertMeta *__restrict__ metas,
    const int *__restrict__ routed_ids,
    const float *__restrict__ x_in,
    const float *__restrict__ tbl2,
    const float *__restrict__ tbl3,
    const float *__restrict__ tbl4,
    const float *__restrict__ tbl5,
    float *__restrict__ y_out)
{
  constexpr int ROWS = 2304;
  constexpr int COL_CHUNKS = COLS / 32;

  const int slot = blockIdx.y;
  const int e = routed_ids[slot];
  const TrellisExpertMeta meta = metas[e];
  const int bits = meta.bits;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * 4 + wave;
  const int row = rg * 32 + lane;

  __shared__ float s_x[COLS];
  const float *x_src = DOWN ? (x_in + slot * COLS) : x_in;
  for (int i = tid; i < COLS; i += 128)
    s_x[i] = x_src[i];
  __syncthreads();

  if (row >= ROWS)
    return;

  uint32_t state = meta.starts[row];
  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * bits * 32 + lane;
  float acc = 0.0f;

  if (bits == 2) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (2 * 32);
      uint32_t p0 = wp[0], p1 = wp[32];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        state = (state << 1) | (p0 >> 31); p0 <<= 1;
        uint32_t c0 = p1 >> 31; p1 <<= 1;
        acc = fmaf(tbl2[((state & 0x1FFu) << 1) | c0], xp[j], acc);
      }
    }
  } else if (bits == 3) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
      uint32_t p0 = wp[0], p1 = wp[32], p2 = wp[64];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        state = (state << 1) | (p0 >> 31); p0 <<= 1;
        uint32_t ch = (p1 >> 31) | ((p2 >> 31) << 1);
        p1 <<= 1; p2 <<= 1;
        acc = fmaf(tbl3[((state & 0x1FFu) << 2) | ch], xp[j], acc);
      }
    }
  } else if (bits == 4) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (4 * 32);
      uint32_t p0 = wp[0], p1 = wp[32], p2 = wp[64], p3 = wp[96];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        state = (state << 1) | (p0 >> 31); p0 <<= 1;
        uint32_t ch = (p1 >> 31) | ((p2 >> 31) << 1) | ((p3 >> 31) << 2);
        p1 <<= 1; p2 <<= 1; p3 <<= 1;
        acc = fmaf(tbl4[((state & 0x1FFu) << 3) | ch], xp[j], acc);
      }
    }
  } else {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      uint32_t p0 = wp[0], p1 = wp[32], p2 = wp[64], p3 = wp[96], p4 = wp[128];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        state = (state << 1) | (p0 >> 31); p0 <<= 1;
        uint32_t ch = (p1 >> 31) | ((p2 >> 31) << 1) | ((p3 >> 31) << 2) | ((p4 >> 31) << 3);
        p1 <<= 1; p2 <<= 1; p3 <<= 1; p4 <<= 1;
        acc = fmaf(tbl5[((state & 0x1FFu) << 4) | ch], xp[j], acc);
      }
    }
  }
  y_out[size_t(slot) * ROWS + row] = acc * meta.scale;
}

// Reference single-expert Trellis GEMV for unit testing / arbitrary row count.
template <int COLS>
__global__ __launch_bounds__(128) void trellis_single_gemv(
    TrellisExpertMeta meta,
    int rows,
    const float *__restrict__ x_in,
    const float *__restrict__ g_tbl,
    float *__restrict__ y_out)
{
  constexpr int COL_CHUNKS = COLS / 32;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * 4 + wave;
  const int row = rg * 32 + lane;
  const int bits = meta.bits;

  extern __shared__ float smem[];
  float *s_x = smem;
  float *s_tbl = smem + COLS;
  for (int i = tid; i < COLS; i += 128)
    s_x[i] = x_in[i];
  const int tbl_elems = 512 << (bits - 1);
  for (int i = tid; i < tbl_elems; i += 128)
    s_tbl[i] = g_tbl[i];
  __syncthreads();

  if (row >= rows)
    return;

  uint32_t state = meta.starts[row];
  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * bits * 32 + lane;
  float acc = 0.0f;

  if (bits == 2) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (2 * 32);
      uint32_t p0 = wp[0], p1 = wp[32];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        uint32_t pb = p0 >> 31; p0 <<= 1;
        uint32_t c0 = p1 >> 31; p1 <<= 1;
        uint32_t win = ((state << 1) | pb) & 0x1FFu;
        state = win;
        acc = fmaf(s_tbl[(win << 1) | c0], xp[j], acc);
      }
    }
  } else if (bits == 3) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
      uint32_t p0 = wp[0], p1 = wp[32], p2 = wp[64];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        uint32_t pb = p0 >> 31; p0 <<= 1;
        uint32_t ch = (p1 >> 31) | ((p2 >> 31) << 1);
        p1 <<= 1; p2 <<= 1;
        uint32_t win = ((state << 1) | pb) & 0x1FFu;
        state = win;
        acc = fmaf(s_tbl[(win << 2) | ch], xp[j], acc);
      }
    }
  } else if (bits == 4) {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (4 * 32);
      uint32_t p0 = wp[0], p1 = wp[32], p2 = wp[64], p3 = wp[96];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        uint32_t pb = p0 >> 31; p0 <<= 1;
        uint32_t ch = (p1 >> 31) | ((p2 >> 31) << 1) | ((p3 >> 31) << 2);
        p1 <<= 1; p2 <<= 1; p3 <<= 1;
        uint32_t win = ((state << 1) | pb) & 0x1FFu;
        state = win;
        acc = fmaf(s_tbl[(win << 3) | ch], xp[j], acc);
      }
    }
  } else {
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      uint32_t p0 = wp[0], p1 = wp[32], p2 = wp[64], p3 = wp[96], p4 = wp[128];
      const float *xp = s_x + cc * 32;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        uint32_t pb = p0 >> 31; p0 <<= 1;
        uint32_t ch = (p1 >> 31) | ((p2 >> 31) << 1) | ((p3 >> 31) << 2) | ((p4 >> 31) << 3);
        p1 <<= 1; p2 <<= 1; p3 <<= 1; p4 <<= 1;
        uint32_t win = ((state << 1) | pb) & 0x1FFu;
        state = win;
        acc = fmaf(s_tbl[(win << 4) | ch], xp[j], acc);
      }
    }
  }
  y_out[row] = acc * meta.scale;
}

// ======================================================================================
// Batched P-token (P = 1..8) Deduplicated Trellis MoE GEMM (ZERO CPU sync, 100% bit-exact!)
// routed_ids[P, 8] are grouped on the GPU into one tile per distinct expert (the plan below, built
// by route_and_group_batch_kernel in engine_hip.hip); a tile reads its expert's Trellis words and
// loads its LDS LUT ONCE for all the tokens that routed to that expert.
// ======================================================================================

struct TrellisBatchPlan {
  int unique_count;
  int unique_expert[64];
  int count_per_unique[64];
  int tok_list[64][8];
  int slot_list[64][8];
};

// Compile-time M-token (M = 1..8) Trellis MoE register-only accumulator (ZERO dynamic indexing, ZERO spills, 100% BIT-EXACT!)
// A weight is decoded once and applied to each of the tile's M tokens; the decode's table lookups
// are what the kernel's time follows, so a tile costs about the same whatever M is (measured with
// one expert width per launch: 3 tokens 1.01x to 1.17x the time of 1, 4 tokens 1.04x to 1.34x).
template <int COLS, int M>
__device__ __forceinline__ void trellis_pair23_run_m(
    const uint32_t *__restrict__ wbase,
    uint32_t init_state,
    int bits,
    float scale,
    const uint4 *__restrict__ s_u4,
    const uint4 *__restrict__ g_u4, // the same table where it lies in global memory
    const float *const (&x_ptrs)[M],
    const int (&out_slots)[M],
    int row,
    float *__restrict__ y_out)
{
  constexpr int ROWS = 2304;
  constexpr int COL_CHUNKS = COLS / 32;
  uint32_t state = init_state;
  float a0[M], a1[M], a2[M], a3[M];
#pragma unroll
  for (int k = 0; k < M; ++k) { a0[k] = 0.0f; a1[k] = 0.0f; a2[k] = 0.0f; a3[k] = 0.0f; }

  auto mac4 = [&](float w0, float w1, float w2, float w3, int cc, int q) {
#pragma unroll
    for (int k = 0; k < M; ++k) {
      float4 xv = reinterpret_cast<const float4 *>(x_ptrs[k] + cc * 32)[q];
      a0[k] = fmaf(w0, xv.x, a0[k]);
      a1[k] = fmaf(w1, xv.y, a1[k]);
      a2[k] = fmaf(w2, xv.z, a2[k]);
      a3[k] = fmaf(w3, xv.w, a3[k]);
    }
  };

  if (bits == 2) {
    const __half2 *pt = reinterpret_cast<const __half2 *>(s_u4);
    auto m2 = [&](uint32_t w10_a, uint32_t c2_a, uint32_t w10_b, uint32_t c2_b, int cc, int q) {
      float2 wa = __half22float2(pt[(w10_a << 2) | c2_a]);
      float2 wb = __half22float2(pt[(w10_b << 2) | c2_b]);
      mac4(wa.x, wa.y, wb.x, wb.y, cc, q);
    };
#pragma unroll 1
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (2 * 32);
      uint32_t p0 = wp[0], p1 = wp[32];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      m2(ubfe_u32(hi, 6, 10), ubfe_u32(p1, 30, 2), ubfe_u32(hi, 4, 10), ubfe_u32(p1, 28, 2), cc, 0);
      m2(ubfe_u32(hi, 2, 10), ubfe_u32(p1, 26, 2), ubfe_u32(hi, 0, 10), ubfe_u32(p1, 24, 2), cc, 1);
#pragma unroll
      for (int q = 2; q < 8; ++q) {
        int j = q * 4;
        m2(ubfe_u32(p0, 30 - j, 10), ubfe_u32(p1, 30 - j, 2),
           ubfe_u32(p0, 28 - j, 10), ubfe_u32(p1, 28 - j, 2), cc, q);
      }
    }
  } else if (bits == 3) {
    const __half2 *pt = reinterpret_cast<const __half2 *>(s_u4);
    auto m3 = [&](uint32_t w10_a, uint32_t c4_a, uint32_t w10_b, uint32_t c4_b, int cc, int q) {
      float2 wa = __half22float2(pt[(w10_a << 4) | c4_a]);
      float2 wb = __half22float2(pt[(w10_b << 4) | c4_b]);
      mac4(wa.x, wa.y, wb.x, wb.y, cc, q);
    };
#pragma unroll 1
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (3 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      m3(ubfe_u32(hi, 6, 10), ubfe_u32(c0,  0, 4), ubfe_u32(hi, 4, 10), ubfe_u32(c0,  4, 4), cc, 0);
      m3(ubfe_u32(hi, 2, 10), ubfe_u32(c0,  8, 4), ubfe_u32(hi, 0, 10), ubfe_u32(c0, 12, 4), cc, 1);
      m3(ubfe_u32(p0, 22, 10), ubfe_u32(c0, 16, 4), ubfe_u32(p0, 20, 10), ubfe_u32(c0, 20, 4), cc, 2);
      m3(ubfe_u32(p0, 18, 10), ubfe_u32(c0, 24, 4), ubfe_u32(p0, 16, 10), ubfe_u32(c0, 28, 4), cc, 3);
      m3(ubfe_u32(p0, 14, 10), ubfe_u32(c1,  0, 4), ubfe_u32(p0, 12, 10), ubfe_u32(c1,  4, 4), cc, 4);
      m3(ubfe_u32(p0, 10, 10), ubfe_u32(c1,  8, 4), ubfe_u32(p0,  8, 10), ubfe_u32(c1, 12, 4), cc, 5);
      m3(ubfe_u32(p0,  6, 10), ubfe_u32(c1, 16, 4), ubfe_u32(p0,  4, 10), ubfe_u32(c1, 20, 4), cc, 6);
      m3(ubfe_u32(p0,  2, 10), ubfe_u32(c1, 24, 4), ubfe_u32(p0,  0, 10), ubfe_u32(c1, 28, 4), cc, 7);
    }
  } else if (bits == 4) {
    const float *tbl = reinterpret_cast<const float *>(s_u4);
    const float *global_tbl = reinterpret_cast<const float *>(g_u4);
#define TRELLIS_W4(NUMBER, INDEX) trellis_weight_at<TRELLIS_GLOBAL_LOOKUPS_PER_CHUNK_B4>(NUMBER, INDEX, tbl, global_tbl)
#pragma unroll 1
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (4 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      mac4(TRELLIS_W4((0) * 4 + 0, (ubfe_u32(hi, 7, 9) << 3) | ubfe_u32(c0, 0, 3)), TRELLIS_W4((0) * 4 + 1, (ubfe_u32(hi, 6, 9) << 3) | ubfe_u32(c0, 3, 3)),
           TRELLIS_W4((0) * 4 + 2, (ubfe_u32(hi, 5, 9) << 3) | ubfe_u32(c0, 6, 3)), TRELLIS_W4((0) * 4 + 3, (ubfe_u32(hi, 4, 9) << 3) | ubfe_u32(c0, 9, 3)), cc, 0);
      mac4(TRELLIS_W4((1) * 4 + 0, (ubfe_u32(hi, 3, 9) << 3) | ubfe_u32(c0, 12, 3)), TRELLIS_W4((1) * 4 + 1, (ubfe_u32(hi, 2, 9) << 3) | ubfe_u32(c0, 15, 3)),
           TRELLIS_W4((1) * 4 + 2, (ubfe_u32(hi, 1, 9) << 3) | ubfe_u32(c0, 18, 3)), TRELLIS_W4((1) * 4 + 3, (ubfe_u32(hi, 0, 9) << 3) | ubfe_u32(c0, 21, 3)), cc, 1);
      mac4(TRELLIS_W4((2) * 4 + 0, (ubfe_u32(p0, 23, 9) << 3) | ubfe_u32(c0, 24, 3)), TRELLIS_W4((2) * 4 + 1, (ubfe_u32(p0, 22, 9) << 3) | ubfe_u32(c0, 27, 3)),
           TRELLIS_W4((2) * 4 + 2, (ubfe_u32(p0, 21, 9) << 3) | ubfe_u32(c1, 0, 3)), TRELLIS_W4((2) * 4 + 3, (ubfe_u32(p0, 20, 9) << 3) | ubfe_u32(c1, 3, 3)), cc, 2);
      mac4(TRELLIS_W4((3) * 4 + 0, (ubfe_u32(p0, 19, 9) << 3) | ubfe_u32(c1, 6, 3)), TRELLIS_W4((3) * 4 + 1, (ubfe_u32(p0, 18, 9) << 3) | ubfe_u32(c1, 9, 3)),
           TRELLIS_W4((3) * 4 + 2, (ubfe_u32(p0, 17, 9) << 3) | ubfe_u32(c1, 12, 3)), TRELLIS_W4((3) * 4 + 3, (ubfe_u32(p0, 16, 9) << 3) | ubfe_u32(c1, 15, 3)), cc, 3);
      mac4(TRELLIS_W4((4) * 4 + 0, (ubfe_u32(p0, 15, 9) << 3) | ubfe_u32(c1, 18, 3)), TRELLIS_W4((4) * 4 + 1, (ubfe_u32(p0, 14, 9) << 3) | ubfe_u32(c1, 21, 3)),
           TRELLIS_W4((4) * 4 + 2, (ubfe_u32(p0, 13, 9) << 3) | ubfe_u32(c1, 24, 3)), TRELLIS_W4((4) * 4 + 3, (ubfe_u32(p0, 12, 9) << 3) | ubfe_u32(c1, 27, 3)), cc, 4);
      mac4(TRELLIS_W4((5) * 4 + 0, (ubfe_u32(p0, 11, 9) << 3) | ubfe_u32(c2, 0, 3)), TRELLIS_W4((5) * 4 + 1, (ubfe_u32(p0, 10, 9) << 3) | ubfe_u32(c2, 3, 3)),
           TRELLIS_W4((5) * 4 + 2, (ubfe_u32(p0, 9, 9) << 3) | ubfe_u32(c2, 6, 3)), TRELLIS_W4((5) * 4 + 3, (ubfe_u32(p0, 8, 9) << 3) | ubfe_u32(c2, 9, 3)), cc, 5);
      mac4(TRELLIS_W4((6) * 4 + 0, (ubfe_u32(p0, 7, 9) << 3) | ubfe_u32(c2, 12, 3)), TRELLIS_W4((6) * 4 + 1, (ubfe_u32(p0, 6, 9) << 3) | ubfe_u32(c2, 15, 3)),
           TRELLIS_W4((6) * 4 + 2, (ubfe_u32(p0, 5, 9) << 3) | ubfe_u32(c2, 18, 3)), TRELLIS_W4((6) * 4 + 3, (ubfe_u32(p0, 4, 9) << 3) | ubfe_u32(c2, 21, 3)), cc, 6);
      uint32_t ch30 = (c0 >> 30) | (((c1 >> 30) & 1u) << 2);
      uint32_t ch31 = (c1 >> 31) | ((c2 >> 30) << 1);
      mac4(TRELLIS_W4((7) * 4 + 0, (ubfe_u32(p0, 3, 9) << 3) | ubfe_u32(c2, 24, 3)), TRELLIS_W4((7) * 4 + 1, (ubfe_u32(p0, 2, 9) << 3) | ubfe_u32(c2, 27, 3)),
           TRELLIS_W4((7) * 4 + 2, (ubfe_u32(p0, 1, 9) << 3) | ch30), TRELLIS_W4((7) * 4 + 3, (ubfe_u32(p0, 0, 9) << 3) | ch31), cc, 7);
    }
  } else {
    const float *tbl = reinterpret_cast<const float *>(s_u4);
    const float *global_tbl = reinterpret_cast<const float *>(g_u4);
#define TRELLIS_W5(NUMBER, INDEX) trellis_weight_at<TRELLIS_GLOBAL_LOOKUPS_PER_CHUNK_B5>(NUMBER, INDEX, tbl, global_tbl)
#pragma unroll 1
    for (int cc = 0; cc < COL_CHUNKS; ++cc) {
      const uint32_t *wp = wbase + size_t(cc) * (5 * 32);
      uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96], c3 = wp[128];
      uint32_t hi = (state << 8) | (p0 >> 24);
      state = p0;
      mac4(TRELLIS_W5((0) * 4 + 0, (ubfe_u32(hi, 7, 9) << 4) | ubfe_u32(c0, 0, 4)), TRELLIS_W5((0) * 4 + 1, (ubfe_u32(hi, 6, 9) << 4) | ubfe_u32(c0, 4, 4)),
           TRELLIS_W5((0) * 4 + 2, (ubfe_u32(hi, 5, 9) << 4) | ubfe_u32(c0, 8, 4)), TRELLIS_W5((0) * 4 + 3, (ubfe_u32(hi, 4, 9) << 4) | ubfe_u32(c0, 12, 4)), cc, 0);
      mac4(TRELLIS_W5((1) * 4 + 0, (ubfe_u32(hi, 3, 9) << 4) | ubfe_u32(c0, 16, 4)), TRELLIS_W5((1) * 4 + 1, (ubfe_u32(hi, 2, 9) << 4) | ubfe_u32(c0, 20, 4)),
           TRELLIS_W5((1) * 4 + 2, (ubfe_u32(hi, 1, 9) << 4) | ubfe_u32(c0, 24, 4)), TRELLIS_W5((1) * 4 + 3, (ubfe_u32(hi, 0, 9) << 4) | ubfe_u32(c0, 28, 4)), cc, 1);
      uint32_t cs[3] = {c1, c2, c3};
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        int jb = 8 + g * 8;
        uint32_t cg = cs[g];
        mac4(TRELLIS_W5((2 + g * 2) * 4 + 0, (ubfe_u32(p0, 31 - jb, 9) << 4) | ubfe_u32(cg, 0, 4)), TRELLIS_W5((2 + g * 2) * 4 + 1, (ubfe_u32(p0, 30 - jb, 9) << 4) | ubfe_u32(cg, 4, 4)),
             TRELLIS_W5((2 + g * 2) * 4 + 2, (ubfe_u32(p0, 29 - jb, 9) << 4) | ubfe_u32(cg, 8, 4)), TRELLIS_W5((2 + g * 2) * 4 + 3, (ubfe_u32(p0, 28 - jb, 9) << 4) | ubfe_u32(cg, 12, 4)), cc, 2 + g * 2);
        mac4(TRELLIS_W5((3 + g * 2) * 4 + 0, (ubfe_u32(p0, 27 - jb, 9) << 4) | ubfe_u32(cg, 16, 4)), TRELLIS_W5((3 + g * 2) * 4 + 1, (ubfe_u32(p0, 26 - jb, 9) << 4) | ubfe_u32(cg, 20, 4)),
             TRELLIS_W5((3 + g * 2) * 4 + 2, (ubfe_u32(p0, 25 - jb, 9) << 4) | ubfe_u32(cg, 24, 4)), TRELLIS_W5((3 + g * 2) * 4 + 3, (ubfe_u32(p0, 24 - jb, 9) << 4) | ubfe_u32(cg, 28, 4)), cc, 3 + g * 2);
      }
    }
  }

#undef TRELLIS_W4
#undef TRELLIS_W5

#pragma unroll
  for (int k = 0; k < M; ++k)
    y_out[size_t(out_slots[k]) * ROWS + row] = ((a0[k] + a1[k]) + (a2[k] + a3[k])) * scale;
}

template <int COLS, bool DOWN>
__global__ __launch_bounds__(288) void trellis_moe_gemm_pair23_batch(
    const TrellisExpertMeta *__restrict__ metas,
    const TrellisBatchPlan *__restrict__ plan,
    const float *__restrict__ x_in,          // DOWN ? [P*8, COLS] : [P, COLS]
    const __half2 *__restrict__ pair_tbl2,   // [4096]  = 16 KB
    const __half2 *__restrict__ pair_tbl3,   // [16384] = 64 KB
    const float *__restrict__ tbl4,          // [4096]  = 16 KB
    const float *__restrict__ tbl5,          // [8192]  = 32 KB
    float *__restrict__ y_out)               // [P*8, 2304]
{
  const int u = blockIdx.y;
  if (u >= plan->unique_count)
    return;

  constexpr int ROWS = 2304;
  constexpr int COL_CHUNKS = COLS / 32;
  constexpr int WAVES = 9;

  const int e = plan->unique_expert[u];
  const int m_u = plan->count_per_unique[u];
  const TrellisExpertMeta meta = metas[e];
  const int bits = meta.bits;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int rg = blockIdx.x * WAVES + wave;
  const int row = rg * 32 + lane;

  extern __shared__ uint4 s_u4[];
  const uint4 *g4 = nullptr;
  int n_u4 = 0;
  if (bits == 2) {
    g4 = reinterpret_cast<const uint4 *>(pair_tbl2);
    n_u4 = 4096 * 4 / 16;
  } else if (bits == 3) {
    g4 = reinterpret_cast<const uint4 *>(pair_tbl3);
    n_u4 = 16384 * 4 / 16;
  } else if (bits == 4) {
    g4 = reinterpret_cast<const uint4 *>(tbl4);
    n_u4 = 4096 * 4 / 16;
  } else {
    g4 = reinterpret_cast<const uint4 *>(tbl5);
    n_u4 = 8192 * 4 / 16;
  }
  for (int i = tid; i < n_u4; i += 288)
    s_u4[i] = g4[i];
  __syncthreads();

  if (row >= ROWS)
    return;

  const uint32_t *wbase = meta.words + size_t(rg) * COL_CHUNKS * bits * 32 + lane;
  const uint32_t init_state = uint32_t(meta.starts[row]);

  // One compiled body per token count of a tile, so the accumulators stay in registers. Every
  // token's sum is the same chain of multiply-adds whatever the tile's size, so the bits out do
  // not depend on how the tokens were grouped.
  auto run_tile = [&](auto token_count_tag) {
    constexpr int M = decltype(token_count_tag)::value;
    int os[M]; const float *xp[M];
#pragma unroll
    for (int k = 0; k < M; ++k) {
      int tok = plan->tok_list[u][k], sl = plan->slot_list[u][k];
      os[k] = tok * 8 + sl;
      xp[k] = DOWN ? (x_in + size_t(os[k]) * COLS) : (x_in + size_t(tok) * COLS);
    }
    trellis_pair23_run_m<COLS, M>(wbase, init_state, bits, meta.scale, s_u4, g4, xp, os, row, y_out);
  };
  switch (m_u) {
    case 1: run_tile(std::integral_constant<int, 1>{}); break;
    case 2: run_tile(std::integral_constant<int, 2>{}); break;
    case 3: run_tile(std::integral_constant<int, 3>{}); break;
    case 4: run_tile(std::integral_constant<int, 4>{}); break;
    case 5: run_tile(std::integral_constant<int, 5>{}); break;
    case 6: run_tile(std::integral_constant<int, 6>{}); break;
    case 7: run_tile(std::integral_constant<int, 7>{}); break;
    default: run_tile(std::integral_constant<int, 8>{}); break;
  }
}

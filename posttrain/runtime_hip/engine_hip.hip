// SPDX-License-Identifier: FSL-1.1-ALv2
// Standalone native ROCm HIP (gfx1200 / RX 9060 XT) single-stream inference engine for
// Inkling-2-Mini Box 12 Trellis + block5/block6 cuts & 8xGB300 healed exports.
//
// Features:
//   - Loads Box 12 / healed safetensors directly (zero offline repack step)
//   - Host-mapped `embed.weight` (0 MB VRAM!)
//   - Coalesced Wave32 Fused Trellis GEMV (2/3/4/5-bit) + tightly bit-packed block5/block6 GEMV
//   - Auto-sized Q8 (16.64 KB/tok) or BF16 (32 KB/tok) KV cache claiming max safe VRAM above
//     Hyprland (`--vram-reserve-mb`, default 1536 MB)
//   - Zero-scratch Online-Softmax Split-K Flash-Decoding attention
//   - Full HIP Graph capture (`hipGraphExec_t`) -> 1 launch per decode token!
#include "dense_hip.cuh"
#include "kv_cache_hip.cuh"
#include "mtp_hip.cuh"
#include "safetensors.hpp"
#include "trellis_hip.cuh"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cxxabi.h>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <hip/hip_runtime.h>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

constexpr int D = 2304;
constexpr int I_DIM = 1152;
constexpr int TOP = 8;
constexpr int NUM_EXPERTS = 128;
constexpr int NUM_LAYERS = 24;
constexpr int NUM_VISITS = 48;
constexpr int VOCAB = 200058;

// The node profile replays each graph node this many times per measurement: 32 copies chained in
// one graph, launched 8 times. 256 repeats of the slowest node (about 100 microseconds) is 26 ms,
// long enough to average out scheduling noise and short enough that 850 nodes finish in seconds.
constexpr int NODE_PROFILE_COPIES_PER_GRAPH = 32;
constexpr int NODE_PROFILE_TIMED_LAUNCHES = 8;
// Tokens the drafter decodes before its step is profiled, enough to leave every buffer of the step live.
constexpr int NODE_PROFILE_MTP_WARM_TOKENS = 16;

// Threads of a trellis block: 9 waves of 32, the shape trellis_moe_gemv_pair23_kcache and its
// batched form are compiled for.
constexpr int TRELLIS_BLOCK_THREADS = 288;

// Local memory a trellis block asks for: the largest table it may copy in, the 3-bit pair table
// of 16384 entries of two half floats, which is also the most one block can have on this card.
constexpr size_t TRELLIS_TABLE_LDS_BYTES = 65536;

#define HIP_CK(x)                                                              \
  do {                                                                         \
    hipError_t e_ = (x);                                                       \
    if (e_ != hipSuccess) {                                                    \
      fprintf(stderr, "HIP error %s:%d: %s: %s\n", __FILE__, __LINE__, #x,     \
              hipGetErrorString(e_));                                          \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

template <class T>
T *dev_alloc(size_t n, hipStream_t stream = nullptr, bool zero = true) {
  T *p = nullptr;
  HIP_CK(hipMalloc(&p, n * sizeof(T)));
  if (zero)
    HIP_CK(hipMemsetAsync(p, 0, n * sizeof(T), stream));
  return p;
}

template <class T>
T *upload_vec(const std::vector<T> &v) {
  T *p = nullptr;
  HIP_CK(hipMalloc(&p, v.size() * sizeof(T)));
  HIP_CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}

static void *upload_raw(const void *src, size_t nbytes) {
  void *p = nullptr;
  HIP_CK(hipMalloc(&p, nbytes));
  HIP_CK(hipMemcpy(p, src, nbytes, hipMemcpyHostToDevice));
  return p;
}

// ======================================================================================
// Core Elementwise / Norm / Conv / Router / Mix / BF16-GEMV Kernels (Wave32 gfx1200)
// ======================================================================================

struct SeqState {
  int pos;
  int n_prompt;
  int next_token;
  int pad;
  int ids[1]; // dynamically sized in allocation
};

__global__ void embedding_host_lookup(
    const uint16_t *__restrict__ host_embed_mapped,
    const SeqState *__restrict__ seq,
    float *__restrict__ out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < D) {
    int tok = seq->ids[seq->pos];
    out[i] = bf16_to_f32(host_embed_mapped[size_t(tok) * D + i]);
  }
}

__global__ __launch_bounds__(256) void rms_norm_kernel(
    const float *__restrict__ x,
    const uint16_t *__restrict__ w_bf16,
    float *__restrict__ y)
{
  // A thread owns elements threadIdx.x + k * 256 of the D = 2304; it reads its nine once, all in
  // one go, and keeps them for the scaling.
  float vals[9];
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = x[threadIdx.x + k * 256];
    vals[k] = v;
    s = fmaf(v, v, s);
  }
  __shared__ float sm[8];
  int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  s = warp32_sum(s);
  if (lane == 0) sm[wave] = s;
  __syncthreads();
  float tot = (threadIdx.x < 8) ? sm[lane] : 0.0f;
  if (wave == 0) {
    tot += __shfl_down(tot, 4);
    tot += __shfl_down(tot, 2);
    tot += __shfl_down(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(D) + 1e-6f);
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = threadIdx.x + k * 256;
    y[i] = vals[k] * inv * (w_bf16 ? bf16_to_f32(w_bf16[i]) : 1.0f);
  }
}

struct Ptr3 {
  const void *p[3];
};

__global__ __launch_bounds__(256) void rms_norm_batched3_kernel(
    const float *__restrict__ x_base, // [3, D]
    Ptr3 w_bf16,
    float *__restrict__ y_base)       // [3, D]
{
  int a = blockIdx.x;
  const float *x = x_base + a * D;
  const uint16_t *w = static_cast<const uint16_t *>(w_bf16.p[a]);
  float *y = y_base + a * D;
  float s = 0.0f;
  for (int i = threadIdx.x; i < D; i += 256)
    s = fmaf(x[i], x[i], s);
  __shared__ float sm[8];
  int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  s = warp32_sum(s);
  if (lane == 0) sm[wave] = s;
  __syncthreads();
  float tot = (threadIdx.x < 8) ? sm[lane] : 0.0f;
  if (wave == 0) {
    tot += __shfl_down(tot, 4);
    tot += __shfl_down(tot, 2);
    tot += __shfl_down(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(D) + 1e-6f);
  for (int i = threadIdx.x; i < D; i += 256)
    y[i] = x[i] * inv * bf16_to_f32(w[i]);
}

struct DepthSources {
  const float *v[6];
  int count;
};

struct DepthQueries4 {
  const float *q[4];
};

// One block's share of a depth mix: the weighted mix of up to six source vectors, the weights a
// softmax over each source's normalised dot product with a query, and the RMS scale of the mix.
// Input: the sources, an element offset into each (a token's row in the batched buffers, 0 for a
// single token), and the query. Output: this thread's nine elements of the mix (element
// threadIdx.x + k * 256) and the scale that normalises the whole mix; the caller writes what it
// needs of them. It assumes a block of 256 threads.
// Every sum is added in the order the eight depth kernels added it before they shared this:
// a multiply-add chain over the thread's nine elements, a shuffle tree across the wave, then a
// shuffle tree across the eight wave totals. What changed is how often the block stops. The sums
// for all sources are taken in one pass and reduced behind one pair of barriers, where each source
// had its own pair, and a total is handed to the block once per lane, so no thread reads an address
// a whole wave is reading.
__device__ __forceinline__ void depth_mix_block(
    const DepthSources &src, size_t element_offset, const float *__restrict__ query,
    float (&mixed)[9], float &norm_scale)
{
  constexpr int MAX_SOURCES = 6; // DepthSources::v
  constexpr int WAVES = 8;
  __shared__ float s_square_by_wave[MAX_SOURCES * WAVES], s_dot_by_wave[MAX_SOURCES * WAVES];
  __shared__ float s_square_by_lane[MAX_SOURCES * 32], s_dot_by_lane[MAX_SOURCES * 32];
  __shared__ float s_mixed_square_by_wave[WAVES], s_mixed_square_by_lane[32];
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;

  float value[MAX_SOURCES][9];
#pragma unroll
  for (int j = 0; j < MAX_SOURCES; ++j) {
    if (j < src.count) {
      const float *v = src.v[j] + element_offset;
      float a = 0.0f, b = 0.0f;
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        int i = tid + k * 256;
        float vi = v[i];
        value[j][k] = vi;
        a = fmaf(vi, vi, a);
        b = fmaf(vi, query[i], b);
      }
      a = warp32_sum(a);
      b = warp32_sum(b);
      if (lane == 0) {
        s_square_by_wave[j * WAVES + wave] = a;
        s_dot_by_wave[j * WAVES + wave] = b;
      }
    }
  }
  __syncthreads();
  if (wave == 0) {
#pragma unroll
    for (int j = 0; j < MAX_SOURCES; ++j) {
      if (j < src.count) {
        float ta = (lane < 8) ? s_square_by_wave[j * WAVES + lane] : 0.0f;
        float tb = (lane < 8) ? s_dot_by_wave[j * WAVES + lane] : 0.0f;
        ta += __shfl_down(ta, 4); ta += __shfl_down(ta, 2); ta += __shfl_down(ta, 1);
        tb += __shfl_down(tb, 4); tb += __shfl_down(tb, 2); tb += __shfl_down(tb, 1);
        s_square_by_lane[j * 32 + lane] = __shfl(ta, 0);
        s_dot_by_lane[j * 32 + lane] = __shfl(tb, 0);
      }
    }
  }
  __syncthreads();

  float scores[MAX_SOURCES], gain[MAX_SOURCES], mx = -FLT_MAX;
#pragma unroll
  for (int j = 0; j < MAX_SOURCES; ++j) {
    if (j < src.count) {
      gain[j] = rsqrtf(s_square_by_lane[j * 32 + lane] / float(D) + 1e-6f);
      scores[j] = s_dot_by_lane[j * 32 + lane] * gain[j] * (1.0f / 48.0f);
      mx = fmaxf(mx, scores[j]);
    }
  }
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < MAX_SOURCES; ++j) {
    if (j < src.count) {
      scores[j] = expf(scores[j] - mx);
      sum += scores[j];
    }
  }
  float inv_sum = 1.0f / sum;

  float sq = 0.0f;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    float v = 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_SOURCES; ++j)
      if (j < src.count)
        v = fmaf(scores[j] * inv_sum * gain[j], value[j][k], v);
    mixed[k] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp32_sum(sq);
  if (lane == 0) s_mixed_square_by_wave[wave] = sq;
  __syncthreads();
  if (wave == 0) {
    float ts = (lane < 8) ? s_mixed_square_by_wave[lane] : 0.0f;
    ts += __shfl_down(ts, 4); ts += __shfl_down(ts, 2); ts += __shfl_down(ts, 1);
    s_mixed_square_by_lane[lane] = __shfl(ts, 0);
  }
  __syncthreads();
  norm_scale = rsqrtf(s_mixed_square_by_lane[lane] / float(D) + 1e-6f);
}

__global__ __launch_bounds__(256) void depth_mix_4_with_norm_kernel(
    DepthSources src,
    DepthQueries4 qs,
    float *__restrict__ y,
    float *__restrict__ y_norm)
{
  const int qid = blockIdx.x;
  float mixed[9], norm_scale;
  depth_mix_block(src, 0, qs.q[qid], mixed, norm_scale);
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = qid * D + threadIdx.x + k * 256;
    y[i] = mixed[k];
    y_norm[i] = mixed[k] * norm_scale;
  }
}

__global__ __launch_bounds__(256) void depth_mix_with_norm_kernel(
    DepthSources src,
    const float *__restrict__ query,
    float *__restrict__ y,
    float *__restrict__ y_norm)
{
  const int q = blockIdx.x;
  float mixed[9], norm_scale;
  depth_mix_block(src, 0, query + q * D, mixed, norm_scale);
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = q * D + threadIdx.x + k * 256;
    y[i] = mixed[k];
    y_norm[i] = mixed[k] * norm_scale;
  }
}

__global__ __launch_bounds__(256) void depth_mix_rms_kernel(
    DepthSources src,
    const float *__restrict__ query,
    Ptr3 w_bf16,
    float *__restrict__ y)
{
  const int q = blockIdx.x;
  const uint16_t *w = static_cast<const uint16_t *>(w_bf16.p[q]);
  float mixed[9], norm_scale;
  depth_mix_block(src, 0, query + q * D, mixed, norm_scale);
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = threadIdx.x + k * 256;
    y[q * D + i] = mixed[k] * norm_scale * bf16_to_f32(w[i]);
  }
}

__device__ __forceinline__ float dot_bf16_u4_f4x2(uint4 w8, float4 x0, float4 x1) {
  float a = 0.0f;
  a = fmaf(__uint_as_float(w8.x << 16),          x0.x, a);
  a = fmaf(__uint_as_float(w8.x & 0xFFFF0000u),  x0.y, a);
  a = fmaf(__uint_as_float(w8.y << 16),          x0.z, a);
  a = fmaf(__uint_as_float(w8.y & 0xFFFF0000u),  x0.w, a);
  a = fmaf(__uint_as_float(w8.z << 16),          x1.x, a);
  a = fmaf(__uint_as_float(w8.z & 0xFFFF0000u),  x1.y, a);
  a = fmaf(__uint_as_float(w8.w << 16),          x1.z, a);
  a = fmaf(__uint_as_float(w8.w & 0xFFFF0000u),  x1.w, a);
  return a;
}

// Vectorized 128-bit (8x BF16) 4-Wave (128-thread) GEMV for router, attn_sink_proj, sconv weight_proj!
__global__ __launch_bounds__(128) void bf16_gemv_w32_kernel(
    const uint16_t *__restrict__ w,
    const float *__restrict__ x,
    float *__restrict__ y,
    int rows,
    int width)
{
  int r = blockIdx.x;
  int tid = threadIdx.x;
  int lane = tid & 31, wave = tid >> 5;
  if (r >= rows)
    return;
  float acc = 0.0f;
  const uint16_t *row = w + size_t(r) * width;
  if ((width & 7) == 0) {
    for (int i = tid * 8; i < width; i += 1024) {
      uint4 w8 = *reinterpret_cast<const uint4 *>(row + i);
      float4 x0 = *reinterpret_cast<const float4 *>(x + i);
      float4 x1 = *reinterpret_cast<const float4 *>(x + i + 4);
      acc += dot_bf16_u4_f4x2(w8, x0, x1);
    }
  } else {
    for (int i = tid; i < width; i += 128)
      acc = fmaf(bf16_to_f32(row[i]), x[i], acc);
  }
  acc = warp32_sum(acc);
  __shared__ float sm[4];
  if (lane == 0) sm[wave] = acc;
  __syncthreads();
  if (tid == 0)
    y[r] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
}

// Batched controller pipeline (handles n_ctrl=3 for attn+k+v OR n_ctrl=1 for mlp):
//   1. rms_pair_batched_kernel  (2*n_ctrl blocks x 256t): unweighted RMSNorm of x & m -> pair[a, 2*D]
//   2. ctrl_down_batched_kernel (dim3(64, n_ctrl) x 32t): 128-bit vectorized GEMV [64, 2*D] -> rank[a, 64]
//   3. ctrl_fg_blend_batched_kernel (dim3(18, n_ctrl) x 128t): fused forget+gain GEMV + tanh blend -> ctrl[a, D]
struct CtrlBatchArgs {
  const float *x[3];
  const float *m[3];
  const float *xn[3];
  const float *mn[3];
  const void *down_w[3];
  const void *fg_w[3];
  const void *gg_w[3];
  bool down_f32[3];
  bool fg_f32[3];
  bool gg_f32[3];
};

__global__ __launch_bounds__(256) void rms_pair_batched_kernel(
    CtrlBatchArgs args,
    float *__restrict__ pair_out) // [n_ctrl, 2*D]
{
  int a = blockIdx.x >> 1;
  int half = blockIdx.x & 1;
  const float *src = half ? args.m[a] : args.x[a];
  float *dst = pair_out + (a * 2 + half) * D;
  float s = 0.0f;
  for (int i = threadIdx.x; i < D; i += 256)
    s = fmaf(src[i], src[i], s);
  __shared__ float sm[8];
  int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  s = warp32_sum(s);
  if (lane == 0) sm[wave] = s;
  __syncthreads();
  float tot = (threadIdx.x < 8) ? sm[lane] : 0.0f;
  if (wave == 0) {
    tot += __shfl_down(tot, 4);
    tot += __shfl_down(tot, 2);
    tot += __shfl_down(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(D) + 1e-6f);
  for (int i = threadIdx.x; i < D; i += 256)
    dst[i] = src[i] * inv;
}

__global__ __launch_bounds__(128) void ctrl_down_batched_kernel(
    CtrlBatchArgs args,
    float *__restrict__ rank_out)      // [n_ctrl, 64]
{
  int r = blockIdx.x;
  int a = blockIdx.y;
  int tid = threadIdx.x;
  int lane = tid & 31, wave = tid >> 5;
  const float *xn = args.xn[a];
  const float *mn = args.mn[a];
  float acc = 0.0f;
  if (args.down_f32[a]) {
    const float *row0 = static_cast<const float *>(args.down_w[a]) + size_t(r) * (2 * D);
    const float *row1 = row0 + D;
    for (int i = tid * 4; i < D; i += 512) {
      float4 w0 = *reinterpret_cast<const float4 *>(row0 + i);
      float4 x0 = *reinterpret_cast<const float4 *>(xn + i);
      float4 w1 = *reinterpret_cast<const float4 *>(row1 + i);
      float4 m0 = *reinterpret_cast<const float4 *>(mn + i);
      acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, fmaf(w0.w, x0.w, acc))));
      acc = fmaf(w1.x, m0.x, fmaf(w1.y, m0.y, fmaf(w1.z, m0.z, fmaf(w1.w, m0.w, acc))));
    }
  } else {
    const uint16_t *row0 = static_cast<const uint16_t *>(args.down_w[a]) + size_t(r) * (2 * D);
    const uint16_t *row1 = row0 + D;
    for (int i = tid * 8; i < D; i += 1024) {
      uint4 w0 = *reinterpret_cast<const uint4 *>(row0 + i);
      uint4 w1 = *reinterpret_cast<const uint4 *>(row1 + i);
      acc += dot_bf16_u4_f4x2(w0, *reinterpret_cast<const float4 *>(xn + i), *reinterpret_cast<const float4 *>(xn + i + 4));
      acc += dot_bf16_u4_f4x2(w1, *reinterpret_cast<const float4 *>(mn + i), *reinterpret_cast<const float4 *>(mn + i + 4));
    }
  }
  acc = warp32_sum(acc);
  __shared__ float sm[4];
  if (lane == 0) sm[wave] = acc;
  __syncthreads();
  if (tid == 0)
    rank_out[a * 64 + r] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
}

// 100% COALESCED Wave32 controller forget/gain GEMV + tanh blend:
// `fg_w` and `gg_w` are transposed to [64, D] at load time so `w[k * D + r]` is a single coalesced
// 64/128-byte cacheline read per Wave32 (8x less DRAM traffic vs row-major [D, 64]!).
__global__ __launch_bounds__(64) void ctrl_fg_blend_batched_kernel(
    CtrlBatchArgs args,
    const float *__restrict__ rank_in, // [n_ctrl, 64]
    float *__restrict__ out_base)      // [n_ctrl, D]
{
  int a = blockIdx.y;
  // The 64 rank values are the same for every thread of the block, so they are read where they
  // are used and come in through scalar registers. Copying them to local memory first made every
  // multiply-add below a read of one local address by a whole wave, the slowest read there is.
  const float *sr = rank_in + a * 64;
  int r = blockIdx.x * 64 + threadIdx.x;
  if (r >= D)
    return;

  float fg0 = 0.0f, fg1 = 0.0f;
  if (args.fg_f32[a]) {
    const float *col = static_cast<const float *>(args.fg_w[a]) + r;
#pragma unroll
    for (int k = 0; k < 64; k += 2) {
      fg0 = fmaf(col[size_t(k) * D], sr[k], fg0);
      fg1 = fmaf(col[size_t(k + 1) * D], sr[k + 1], fg1);
    }
  } else {
    const uint16_t *col = static_cast<const uint16_t *>(args.fg_w[a]) + r;
#pragma unroll
    for (int k = 0; k < 64; k += 2) {
      fg0 = fmaf(bf16_to_f32(col[size_t(k) * D]), sr[k], fg0);
      fg1 = fmaf(bf16_to_f32(col[size_t(k + 1) * D]), sr[k + 1], fg1);
    }
  }
  float fg = fg0 + fg1;

  float gg0 = 0.0f, gg1 = 0.0f;
  if (args.gg_f32[a]) {
    const float *col = static_cast<const float *>(args.gg_w[a]) + r;
#pragma unroll
    for (int k = 0; k < 64; k += 2) {
      gg0 = fmaf(col[size_t(k) * D], sr[k], gg0);
      gg1 = fmaf(col[size_t(k + 1) * D], sr[k + 1], gg1);
    }
  } else {
    const uint16_t *col = static_cast<const uint16_t *>(args.gg_w[a]) + r;
#pragma unroll
    for (int k = 0; k < 64; k += 2) {
      gg0 = fmaf(bf16_to_f32(col[size_t(k) * D]), sr[k], gg0);
      gg1 = fmaf(bf16_to_f32(col[size_t(k + 1) * D]), sr[k + 1], gg1);
    }
  }
  float gg = gg0 + gg1;

  out_base[a * D + r] = (1.0f - tanhf(fg)) * args.x[a][r] + tanhf(gg) * args.m[a][r];
}

// Fast 1-thread-per-row GEMV for narrow-K controller projections (`[2304, 64]`, x cached in LDS!).
__global__ __launch_bounds__(128) void bf16_gemv_k64_kernel(
    const uint16_t *__restrict__ w,
    const float *__restrict__ x,
    float *__restrict__ y,
    int rows)
{
  __shared__ float sx[64];
  if (threadIdx.x < 64)
    sx[threadIdx.x] = x[threadIdx.x];
  __syncthreads();
  int r = blockIdx.x * 128 + threadIdx.x;
  if (r >= rows)
    return;
  const uint16_t *row = w + size_t(r) * 64;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 64; k += 4) {
    acc = fmaf(bf16_to_f32(row[k + 0]), sx[k + 0], acc);
    acc = fmaf(bf16_to_f32(row[k + 1]), sx[k + 1], acc);
    acc = fmaf(bf16_to_f32(row[k + 2]), sx[k + 2], acc);
    acc = fmaf(bf16_to_f32(row[k + 3]), sx[k + 3], acc);
  }
  y[r] = acc;
}

__global__ __launch_bounds__(128) void f32_gemv_k64_kernel(
    const float *__restrict__ w,
    const float *__restrict__ x,
    float *__restrict__ y,
    int rows)
{
  __shared__ float sx[64];
  if (threadIdx.x < 64)
    sx[threadIdx.x] = x[threadIdx.x];
  __syncthreads();
  int r = blockIdx.x * 128 + threadIdx.x;
  if (r >= rows)
    return;
  const float *row = w + size_t(r) * 64;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 64; k += 4) {
    float4 wv = *reinterpret_cast<const float4 *>(row + k);
    acc = fmaf(wv.x, sx[k + 0], acc);
    acc = fmaf(wv.y, sx[k + 1], acc);
    acc = fmaf(wv.z, sx[k + 2], acc);
    acc = fmaf(wv.w, sx[k + 3], acc);
  }
  y[r] = acc;
}

// Same for FP32 weights (4-Wave 128-thread GEMV for router & healed F32 overrides!).
__global__ __launch_bounds__(128) void f32_gemv_w32_kernel(
    const float *__restrict__ w,
    const float *__restrict__ x,
    float *__restrict__ y,
    int rows,
    int width)
{
  int r = blockIdx.x;
  int tid = threadIdx.x;
  int lane = tid & 31, wave = tid >> 5;
  if (r >= rows)
    return;
  float acc = 0.0f;
  const float *row = w + size_t(r) * width;
  for (int i = tid * 4; i < width; i += 512) {
    if (i + 3 < width) {
      float4 wv = *reinterpret_cast<const float4 *>(row + i);
      float4 xv = *reinterpret_cast<const float4 *>(x + i);
      acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    } else {
      for (int k = i; k < width; ++k)
        acc = fmaf(row[k], x[k], acc);
    }
  }
  acc = warp32_sum(acc);
  __shared__ float sm[4];
  if (lane == 0) sm[wave] = acc;
  __syncthreads();
  if (tid == 0)
    y[r] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
}

__global__ void blend_kernel(
    const float *__restrict__ x,
    const float *__restrict__ msg,
    const float *__restrict__ fg,
    const float *__restrict__ gg,
    float *__restrict__ out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < D)
    out[i] = (1.0f - tanhf(fg[i])) * x[i] + tanhf(gg[i]) * msg[i];
}

__global__ void conv4_kernel(
    float *__restrict__ x,
    const uint16_t *__restrict__ w_bf16,
    const float *__restrict__ w_f32, // non-null if healed F32 override
    const float *__restrict__ tap,
    float *__restrict__ history,
    int n,
    const int *__restrict__ pos_ptr,
    const float *__restrict__ residual)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int p = *pos_ptr;
  float now = x[i];
  float sum = 0.0f;
#pragma unroll
  for (int lag = 0; lag < 4; ++lag) {
    float v = (lag == 0) ? now : (lag > p ? 0.0f : history[((p - lag) & 3) * n + i]);
    float base_w;
    if (tap) {
      int idx = lag * n + i;
      base_w = w_f32 ? w_f32[idx] : bf16_to_f32(w_bf16[idx]);
      base_w += tap[(i / HEAD_DIM) * 4 + lag];
    } else {
      int idx = i * 4 + (3 - lag);
      base_w = w_f32 ? w_f32[idx] : bf16_to_f32(w_bf16[idx]);
    }
    sum = fmaf(base_w, v, sum);
  }
  history[(p & 3) * n + i] = now;
  float scale = tap ? (1.0f / 3.0f) : 0.44721359549995793f;
  float z = (now + sum) * scale + (residual ? residual[i] : 0.0f);
  x[i] = z;
}

__global__ void clipped_swiglu_kernel(
    const float *__restrict__ gu,     // [TOP, D] interleaved gate/up
    const float *__restrict__ rw,     // [TOP]
    float *__restrict__ act)          // [TOP, I_DIM]
{
  int slot = blockIdx.y;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < I_DIM)
    act[slot * I_DIM + i] = clipped_swiglu(gu[slot * D + 2 * i], gu[slot * D + 2 * i + 1], rw[slot]);
}

// Fused Split-K=4 reduce + 4-tap attn_sconv + optional residual in 1 launch!
__global__ void reduce_sk4_conv4_kernel(
    const float *__restrict__ part_y, // [4, D]
    const uint16_t *__restrict__ w_bf16,
    const float *__restrict__ w_f32,
    float *__restrict__ history,
    const int *__restrict__ pos_ptr,
    const float *__restrict__ residual,
    float *__restrict__ out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D)
    return;
  int p = *pos_ptr;
  float now = part_y[i] + part_y[D + i] + part_y[2 * D + i] + part_y[3 * D + i];
  float sum = 0.0f;
#pragma unroll
  for (int lag = 0; lag < 4; ++lag) {
    float v = (lag == 0) ? now : (lag > p ? 0.0f : history[((p - lag) & 3) * D + i]);
    int idx = i * 4 + (3 - lag);
    float base_w = w_f32 ? w_f32[idx] : bf16_to_f32(w_bf16[idx]);
    sum = fmaf(base_w, v, sum);
  }
  history[(p & 3) * D + i] = now;
  out[i] = (now + sum) * 0.44721359549995793f + (residual ? residual[i] : 0.0f);
}

template <int SK>
__global__ void reduce_sk_conv4_kernel(
    const float *__restrict__ part,
    const uint16_t *__restrict__ w_bf16,
    const float *__restrict__ w_f32,
    float *__restrict__ history,
    const int *__restrict__ pos_ptr,
    const float *__restrict__ residual,
    float *__restrict__ out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D)
    return;
  int p = *pos_ptr;
  float now = 0.0f;
#pragma unroll
  for (int s = 0; s < SK; ++s)
    now += part[size_t(s) * D + i];
  float sum = 0.0f;
#pragma unroll
  for (int lag = 0; lag < 4; ++lag) {
    float v = (lag == 0) ? now : (lag > p ? 0.0f : history[((p - lag) & 3) * D + i]);
    int idx = i * 4 + (3 - lag);
    float base_w = w_f32 ? w_f32[idx] : bf16_to_f32(w_bf16[idx]);
    sum = fmaf(base_w, v, sum);
  }
  history[(p & 3) * D + i] = now;
  out[i] = (now + sum) * 0.44721359549995793f + (residual ? residual[i] : 0.0f);
}

__global__ void combine_experts_kernel(
    const float *__restrict__ down,   // [TOP, D]
    float *__restrict__ y)            // [D]
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < D) {
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < TOP; ++j)
      s += down[j * D + i];
    y[i] = s;
  }
}

__global__ __launch_bounds__(256) void final_argmax_advance(
    const float *__restrict__ block_vals,
    const int *__restrict__ block_ids,
    int n_blocks,
    SeqState *__restrict__ seq)
{
  int tid = threadIdx.x;
  float bv = -FLT_MAX;
  int bi = VOCAB;
  for (int i = tid; i < n_blocks; i += 256) {
    float v = block_vals[i];
    int id = block_ids[i];
    if (v > bv || (v == bv && id < bi)) {
      bv = v;
      bi = id;
    }
  }
  __shared__ float sv[256];
  __shared__ int si[256];
  sv[tid] = bv;
  si[tid] = bi;
  __syncthreads();
  for (int k = 128; k > 0; k >>= 1) {
    if (tid < k) {
      if (sv[tid + k] > sv[tid] || (sv[tid + k] == sv[tid] && si[tid + k] < si[tid])) {
        sv[tid] = sv[tid + k];
        si[tid] = si[tid + k];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    int next = ++seq->pos;
    seq->next_token = si[0];
    if (next >= seq->n_prompt)
      seq->ids[next] = si[0];
  }
}

__global__ void softcap_logits_kernel(float *__restrict__ logits, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    logits[i] = 30.0f * tanhf(logits[i] * (1.0f / 30.0f));
}

// ======================================================================================
// Batched P-Token (P = 1..8) Target Verify & Chunked Prefill Kernels (100% Bit-Exact!)
// ======================================================================================

__global__ __launch_bounds__(256) void embedding_norm_batch_kernel(
    const uint16_t *__restrict__ host_embed_mapped,
    const int *__restrict__ tok_ids,
    const uint16_t *__restrict__ embed_norm_w,
    float *__restrict__ out) // [P, D]
{
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int id = tok_ids[tok];
  const uint16_t *erow = host_embed_mapped + size_t(id) * D;
  float vals[9];
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    float v = bf16_to_f32(erow[i]);
    vals[k] = v;
    s = fmaf(v, v, s);
  }
  __shared__ float sm[8];
  int lane = tid & 31, wave = tid >> 5;
  s = warp32_sum(s);
  if (lane == 0) sm[wave] = s;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot += __shfl_down(tot, 4); tot += __shfl_down(tot, 2); tot += __shfl_down(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(D) + 1e-6f);
  float *dst = out + size_t(tok) * D;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    dst[i] = vals[k] * inv * bf16_to_f32(embed_norm_w[i]);
  }
}

__global__ __launch_bounds__(256) void rms_norm_batch_kernel(
    const float *__restrict__ x_base, // [n_planes, MAX_BATCH_P, D]
    Ptr3 w_bf16,
    float *__restrict__ y_base)       // [n_planes, MAX_BATCH_P, D]
{
  const int a = blockIdx.x;
  const int tok = blockIdx.y;
  const int tid = threadIdx.x;
  const float *x = x_base + size_t(a * MAX_BATCH_P + tok) * D;
  const uint16_t *w = static_cast<const uint16_t *>(w_bf16.p[a]);
  float *y = y_base + size_t(a * MAX_BATCH_P + tok) * D;
  float vals[9];
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    float v = x[i];
    vals[k] = v;
    s = fmaf(v, v, s);
  }
  __shared__ float sm[8];
  int lane = tid & 31, wave = tid >> 5;
  s = warp32_sum(s);
  if (lane == 0) sm[wave] = s;
  __syncthreads();
  if (wave == 0) {
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot += __shfl_down(tot, 4); tot += __shfl_down(tot, 2); tot += __shfl_down(tot, 1);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(sm[0] / float(D) + 1e-6f);
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = tid + k * 256;
    y[i] = vals[k] * inv * (w ? bf16_to_f32(w[i]) : 1.0f);
  }
}

__global__ __launch_bounds__(256) void depth_mix_4_with_norm_batch_kernel(
    DepthSources src,
    DepthQueries4 qs,
    float *__restrict__ y,       // [4, MAX_BATCH_P, D]
    float *__restrict__ y_norm)  // [4, MAX_BATCH_P, D]
{
  const int qid = blockIdx.x;
  const int tok = blockIdx.y;
  float mixed[9], norm_scale;
  depth_mix_block(src, size_t(tok) * D, qs.q[qid], mixed, norm_scale);
  const size_t row = size_t(qid * MAX_BATCH_P + tok) * D;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = threadIdx.x + k * 256;
    y[row + i] = mixed[k];
    y_norm[row + i] = mixed[k] * norm_scale;
  }
}

__global__ __launch_bounds__(256) void depth_mix_with_norm_batch_kernel(
    DepthSources src,
    const float *__restrict__ query,
    float *__restrict__ y,       // [nq, MAX_BATCH_P, D]
    float *__restrict__ y_norm)  // [nq, MAX_BATCH_P, D]
{
  const int q = blockIdx.x;
  const int tok = blockIdx.y;
  float mixed[9], norm_scale;
  depth_mix_block(src, size_t(tok) * D, query + q * D, mixed, norm_scale);
  const size_t row = size_t(q * MAX_BATCH_P + tok) * D;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = threadIdx.x + k * 256;
    y[row + i] = mixed[k];
    y_norm[row + i] = mixed[k] * norm_scale;
  }
}

__global__ __launch_bounds__(256) void depth_mix_rms_batch_kernel(
    DepthSources src,
    const float *__restrict__ query,
    Ptr3 w_bf16,
    float *__restrict__ y) // [nq, MAX_BATCH_P, D]
{
  const int q = blockIdx.x;
  const int tok = blockIdx.y;
  const uint16_t *w = static_cast<const uint16_t *>(w_bf16.p[q]);
  float mixed[9], norm_scale;
  depth_mix_block(src, size_t(tok) * D, query + q * D, mixed, norm_scale);
  const size_t row = size_t(q * MAX_BATCH_P + tok) * D;
#pragma unroll
  for (int k = 0; k < 9; ++k) {
    int i = threadIdx.x + k * 256;
    y[row + i] = mixed[k] * norm_scale * bf16_to_f32(w[i]);
  }
}

template <int P>
__global__ __launch_bounds__(128) void ctrl_down_batch_kernel(
    CtrlBatchArgs args,
    float *__restrict__ rank_out) // [n_ctrl, MAX_BATCH_P, 64]
{
  const int r = blockIdx.x;
  const int a = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  const float *xn = args.xn[a];
  const float *mn = args.mn[a];
  float acc[P];
#pragma unroll
  for (int t = 0; t < P; ++t) acc[t] = 0.0f;

  if (args.down_f32[a]) {
    const float *row0 = static_cast<const float *>(args.down_w[a]) + size_t(r) * (2 * D);
    const float *row1 = row0 + D;
    for (int i = tid * 4; i < D; i += 512) {
      float4 w0 = *reinterpret_cast<const float4 *>(row0 + i);
      float4 w1 = *reinterpret_cast<const float4 *>(row1 + i);
#pragma unroll
      for (int t = 0; t < P; ++t) {
        float4 x0 = *reinterpret_cast<const float4 *>(xn + size_t(t) * D + i);
        float4 m0 = *reinterpret_cast<const float4 *>(mn + size_t(t) * D + i);
        float s = acc[t];
        s = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, fmaf(w0.w, x0.w, s))));
        s = fmaf(w1.x, m0.x, fmaf(w1.y, m0.y, fmaf(w1.z, m0.z, fmaf(w1.w, m0.w, s))));
        acc[t] = s;
      }
    }
  } else {
    const uint16_t *row0 = static_cast<const uint16_t *>(args.down_w[a]) + size_t(r) * (2 * D);
    const uint16_t *row1 = row0 + D;
    for (int i = tid * 8; i < D; i += 1024) {
      uint4 w0 = *reinterpret_cast<const uint4 *>(row0 + i);
      uint4 w1 = *reinterpret_cast<const uint4 *>(row1 + i);
#pragma unroll
      for (int t = 0; t < P; ++t) {
        const float *xt = xn + size_t(t) * D + i;
        const float *mt = mn + size_t(t) * D + i;
        acc[t] += dot_bf16_u4_f4x2(w0, *reinterpret_cast<const float4 *>(xt), *reinterpret_cast<const float4 *>(xt + 4));
        acc[t] += dot_bf16_u4_f4x2(w1, *reinterpret_cast<const float4 *>(mt), *reinterpret_cast<const float4 *>(mt + 4));
      }
    }
  }
  __shared__ float sm[4][P];
#pragma unroll
  for (int t = 0; t < P; ++t) {
    float v = warp32_sum(acc[t]);
    if (lane == 0) sm[wave][t] = v;
  }
  __syncthreads();
  if (tid < P)
    rank_out[(a * MAX_BATCH_P + tid) * 64 + r] = (sm[0][tid] + sm[1][tid]) + (sm[2][tid] + sm[3][tid]);
}

template <int P>
__global__ __launch_bounds__(64) void ctrl_fg_blend_batch_kernel(
    CtrlBatchArgs args,
    const float *__restrict__ rank_in, // [n_ctrl, MAX_BATCH_P, 64]
    float *__restrict__ out_base)      // [n_ctrl, MAX_BATCH_P, D]
{
  const int a = blockIdx.y;
  // As in ctrl_fg_blend_batched_kernel: the rank values come in through scalar registers.
  const float *sr[P];
#pragma unroll
  for (int t = 0; t < P; ++t)
    sr[t] = rank_in + (a * MAX_BATCH_P + t) * 64;
  int r = blockIdx.x * 64 + threadIdx.x;
  if (r >= D) return;

  float fg0[P], fg1[P], gg0[P], gg1[P];
#pragma unroll
  for (int t = 0; t < P; ++t) { fg0[t] = 0.0f; fg1[t] = 0.0f; gg0[t] = 0.0f; gg1[t] = 0.0f; }

  if (args.fg_f32[a]) {
    const float *col = static_cast<const float *>(args.fg_w[a]) + r;
#pragma unroll
    for (int k = 0; k < 64; k += 2) {
      float w0 = col[size_t(k) * D], w1 = col[size_t(k + 1) * D];
#pragma unroll
      for (int t = 0; t < P; ++t) {
        fg0[t] = fmaf(w0, sr[t][k], fg0[t]);
        fg1[t] = fmaf(w1, sr[t][k + 1], fg1[t]);
      }
    }
  } else {
    const uint16_t *col = static_cast<const uint16_t *>(args.fg_w[a]) + r;
#pragma unroll
    for (int k = 0; k < 64; k += 2) {
      float w0 = bf16_to_f32(col[size_t(k) * D]), w1 = bf16_to_f32(col[size_t(k + 1) * D]);
#pragma unroll
      for (int t = 0; t < P; ++t) {
        fg0[t] = fmaf(w0, sr[t][k], fg0[t]);
        fg1[t] = fmaf(w1, sr[t][k + 1], fg1[t]);
      }
    }
  }

  if (args.gg_f32[a]) {
    const float *col = static_cast<const float *>(args.gg_w[a]) + r;
#pragma unroll
    for (int k = 0; k < 64; k += 2) {
      float w0 = col[size_t(k) * D], w1 = col[size_t(k + 1) * D];
#pragma unroll
      for (int t = 0; t < P; ++t) {
        gg0[t] = fmaf(w0, sr[t][k], gg0[t]);
        gg1[t] = fmaf(w1, sr[t][k + 1], gg1[t]);
      }
    }
  } else {
    const uint16_t *col = static_cast<const uint16_t *>(args.gg_w[a]) + r;
#pragma unroll
    for (int k = 0; k < 64; k += 2) {
      float w0 = bf16_to_f32(col[size_t(k) * D]), w1 = bf16_to_f32(col[size_t(k + 1) * D]);
#pragma unroll
      for (int t = 0; t < P; ++t) {
        gg0[t] = fmaf(w0, sr[t][k], gg0[t]);
        gg1[t] = fmaf(w1, sr[t][k + 1], gg1[t]);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < P; ++t)
    out_base[size_t(a * MAX_BATCH_P + t) * D + r] =
        (1.0f - tanhf(fg0[t] + fg1[t])) * args.x[a][size_t(t) * D + r] + tanhf(gg0[t] + gg1[t]) * args.m[a][size_t(t) * D + r];
}

template <int P>
__global__ __launch_bounds__(128) void bf16_gemm_batch_kernel(
    const uint16_t *__restrict__ w,
    const float *__restrict__ x, // [P, width]
    float *__restrict__ y,       // [P, rows]
    int rows,
    int width)
{
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  if (r >= rows) return;
  float acc[P];
#pragma unroll
  for (int t = 0; t < P; ++t) acc[t] = 0.0f;
  const uint16_t *row = w + size_t(r) * width;
  if ((width & 7) == 0) {
    for (int i = tid * 8; i < width; i += 1024) {
      uint4 w8 = *reinterpret_cast<const uint4 *>(row + i);
#pragma unroll
      for (int t = 0; t < P; ++t) {
        const float *xt = x + size_t(t) * width + i;
        acc[t] += dot_bf16_u4_f4x2(w8, *reinterpret_cast<const float4 *>(xt), *reinterpret_cast<const float4 *>(xt + 4));
      }
    }
  } else {
    for (int i = tid; i < width; i += 128) {
      float wf = bf16_to_f32(row[i]);
#pragma unroll
      for (int t = 0; t < P; ++t) acc[t] = fmaf(wf, x[size_t(t) * width + i], acc[t]);
    }
  }
  __shared__ float sm[4][P];
#pragma unroll
  for (int t = 0; t < P; ++t) {
    float v = warp32_sum(acc[t]);
    if (lane == 0) sm[wave][t] = v;
  }
  __syncthreads();
  if (tid < P)
    y[size_t(tid) * rows + r] = (sm[0][tid] + sm[1][tid]) + (sm[2][tid] + sm[3][tid]);
}

template <int P>
__global__ __launch_bounds__(128) void f32_gemm_batch_kernel(
    const float *__restrict__ w,
    const float *__restrict__ x, // [P, width]
    float *__restrict__ y,       // [P, rows]
    int rows,
    int width)
{
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  if (r >= rows) return;
  float acc[P];
#pragma unroll
  for (int t = 0; t < P; ++t) acc[t] = 0.0f;
  const float *row = w + size_t(r) * width;
  for (int i = tid * 4; i < width; i += 512) {
    if (i + 3 < width) {
      float4 wv = *reinterpret_cast<const float4 *>(row + i);
#pragma unroll
      for (int t = 0; t < P; ++t) {
        float4 xv = *reinterpret_cast<const float4 *>(x + size_t(t) * width + i);
        acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
      }
    } else {
      for (int k = i; k < width; ++k) {
        float wf = row[k];
#pragma unroll
        for (int t = 0; t < P; ++t) acc[t] = fmaf(wf, x[size_t(t) * width + k], acc[t]);
      }
    }
  }
  __shared__ float sm[4][P];
#pragma unroll
  for (int t = 0; t < P; ++t) {
    float v = warp32_sum(acc[t]);
    if (lane == 0) sm[wave][t] = v;
  }
  __syncthreads();
  if (tid < P)
    y[size_t(tid) * rows + r] = (sm[0][tid] + sm[1][tid]) + (sm[2][tid] + sm[3][tid]);
}

__global__ __launch_bounds__(128) void conv4_batch_kernel(
    const float *__restrict__ x_in,         // [P, D]
    const uint16_t *__restrict__ w_bf16,
    const float *__restrict__ w_f32,
    const float *__restrict__ hist_commit,  // [4, D] read-only!
    float *__restrict__ hist_step,          // [P, D] staging
    const int *__restrict__ start_pos_ptr,
    const float *__restrict__ residual,     // optional [P, D]
    float *__restrict__ out)                // [P, D]
{
  const int i = blockIdx.x * 128 + threadIdx.x;
  const int tok = blockIdx.y;
  if (i >= D) return;
  const int p = (*start_pos_ptr) + tok;
  const float now = x_in[size_t(tok) * D + i];
  float sum = 0.0f;
#pragma unroll
  for (int lag = 0; lag < 4; ++lag) {
    float v;
    if (lag == 0) v = now;
    else if (lag <= tok) v = x_in[size_t(tok - lag) * D + i];
    else v = (lag > p) ? 0.0f : hist_commit[((p - lag) & 3) * D + i];
    int idx = i * 4 + (3 - lag);
    float bw = w_f32 ? w_f32[idx] : bf16_to_f32(w_bf16[idx]);
    sum = fmaf(bw, v, sum);
  }
  hist_step[size_t(tok) * D + i] = now;
  out[size_t(tok) * D + i] = (now + sum) * 0.44721359549995793f + (residual ? residual[size_t(tok) * D + i] : 0.0f);
}

// The eight picks of one token's router, shared by the fused routing kernels below.
// Input: the wave's four rank values per lane (expert g * 32 + lane), and where that token's
// sigmoid scores sit in local memory. Output, the same on every lane: the picked expert ids in the
// order the router picks them (highest rank first, lowest id on a tie), and on lane 0 the score of
// each pick and their sum in that order.
__device__ __forceinline__ void router_pick_top8(
    float (&rank)[4], const float *__restrict__ token_scores, int lane,
    int (&picked)[TOP], float (&picked_score)[TOP], float &score_sum)
{
  score_sum = 0.0f;
#pragma unroll
  for (int j = 0; j < TOP; ++j) {
    float val = rank[0];
    int best = lane;
#pragma unroll
    for (int g = 1; g < 4; ++g) {
      if (rank[g] > val) { val = rank[g]; best = g * 32 + lane; }
    }
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) {
      float ov = __shfl_xor(val, k);
      int oi = __shfl_xor(best, k);
      if (ov > val || (ov == val && oi < best)) { val = ov; best = oi; }
    }
    picked[j] = best;
    // Only lane 0 reads the score: 32 lanes on one address is the slow case of local memory.
    float pick_score = 0.0f;
    if (lane == 0) pick_score = token_scores[best];
    picked_score[j] = pick_score;
    score_sum += pick_score;
#pragma unroll
    for (int g = 0; g < 4; ++g)
      if (best == g * 32 + lane) rank[g] = -FLT_MAX;
  }
}

// Where pick j goes when the eight picks are put in rising id order: the number of picks below it.
// The ids are distinct, so this is a permutation, and nothing has to be sorted through memory.
__device__ __forceinline__ int router_place_of_pick(const int (&picked)[TOP], int j) {
  int place = 0;
#pragma unroll
  for (int k = 0; k < TOP; ++k)
    place += (picked[k] < picked[j]) ? 1 : 0;
  return place;
}

// Single-wave top-8 sigmoid+bias router for one token.
// Input: the 128 router logits and the router bias. Output: the eight picked expert ids in rising
// order, and for each its sigmoid score times 8 over the sum of the eight scores.
__global__ __launch_bounds__(32) void route_top8_kernel(
    const float *__restrict__ logits,
    const float *__restrict__ bias,
    int *__restrict__ ids,
    float *__restrict__ weights)
{
  int lane = threadIdx.x;
  __shared__ float score[NUM_EXPERTS];
  float rank[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    int id = g * 32 + lane;
    float s = 1.0f / (1.0f + expf(-logits[id]));
    score[id] = s;
    rank[g] = s + bias[id];
  }
  __syncthreads();
  int picked[TOP];
  float picked_score[TOP], score_sum;
  router_pick_top8(rank, score, lane, picked, picked_score, score_sum);
  if (lane == 0) {
    float inv = 8.0f / (score_sum + 1e-20f);
#pragma unroll
    for (int j = 0; j < TOP; ++j) {
      int place = router_place_of_pick(picked, j);
      ids[place] = picked[j];
      weights[place] = picked_score[j] * inv;
    }
  }
}

// Inclusive prefix sum of a small count across the 32 lanes of a wave, by shuffles.
__device__ __forceinline__ int wave_inclusive_scan(int value, int lane) {
#pragma unroll
  for (int distance = 1; distance < 32; distance <<= 1) {
    int from_below = __shfl_up(value, distance);
    if (lane >= distance) value += from_below;
  }
  return value;
}

// The router's top eight experts for each of the P tokens of a batch, and the grouping of those
// routed experts into trellis tiles, in one launch of one block.
// Input: router logits [P, 128] and the router bias [128]. Output: per token its eight expert ids
// in rising order and their weights, as route_top8_kernel gives them; and the tile plan, one tile
// per distinct expert, tiles in rising expert id, each listing every (token, slot) that routed to
// it. A trellis decode costs the same lookups however many tokens share it, so an expert that
// several of the P tokens routed to is decoded once.
// Wave w picks for token w. After the picking nothing goes through global memory or through one
// local address read by a whole wave: each wave leaves its token's ids in local memory once per
// lane, so every thread reads them from its own bank, and an expert's place in the plan is a prefix
// sum by shuffles.
template <int P>
__global__ __launch_bounds__(256) void route_and_group_batch_kernel(
    const float *__restrict__ logits_all, // [P, NUM_EXPERTS]
    const float *__restrict__ bias,       // [NUM_EXPERTS]
    int *__restrict__ ids_all,            // [P, TOP]
    float *__restrict__ weights_all,      // [P, TOP]
    TrellisBatchPlan *__restrict__ plan)
{
  constexpr int GROUP_WAVES = NUM_EXPERTS / 32; // waves 0..3 hold one expert id per thread
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_score[MAX_BATCH_P * NUM_EXPERTS];
  __shared__ int s_ids_by_lane[MAX_BATCH_P * TOP * 32]; // [token][slot][lane]
  __shared__ int s_tiles_by_lane[GROUP_WAVES * 32];     // [wave][lane]: tiles of that wave's experts

  float rank[4];
  if (wave < P) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      int id = g * 32 + lane;
      float s = 1.0f / (1.0f + expf(-logits_all[wave * NUM_EXPERTS + id]));
      s_score[wave * NUM_EXPERTS + id] = s;
      rank[g] = s + bias[id];
    }
  }
  __syncthreads();
  if (wave < P) {
    int picked[TOP];
    float picked_score[TOP], score_sum;
    router_pick_top8(rank, s_score + wave * NUM_EXPERTS, lane, picked, picked_score, score_sum);
    float inv = 8.0f / (score_sum + 1e-20f);
#pragma unroll
    for (int j = 0; j < TOP; ++j) {
      int place = router_place_of_pick(picked, j);
      s_ids_by_lane[(wave * TOP + place) * 32 + lane] = picked[j];
      if (lane == 0) {
        ids_all[wave * TOP + place] = picked[j];
        weights_all[wave * TOP + place] = picked_score[j] * inv;
      }
    }
  }
  __syncthreads();

  // Grouping. Thread e of the first four waves is expert e; it counts the tokens that routed to it,
  // and an expert that was hit at all gets one tile.
  const bool is_expert = (wave < GROUP_WAVES);
  const int e = tid;
  int hits = 0;
  if (is_expert) {
#pragma unroll
    for (int i = 0; i < P * TOP; ++i)
      hits += (s_ids_by_lane[i * 32 + lane] == e) ? 1 : 0;
  }
  const int has_tile = (hits > 0) ? 1 : 0;
  int tiles_through = 0;
  if (is_expert) {
    tiles_through = wave_inclusive_scan(has_tile, lane);
    s_tiles_by_lane[wave * 32 + lane] = __shfl(tiles_through, 31);
  }
  __syncthreads();
  if (!is_expert)
    return;
  int tile = tiles_through - has_tile, tiles_total = 0;
#pragma unroll
  for (int w = 0; w < GROUP_WAVES; ++w) {
    int wave_tiles = s_tiles_by_lane[w * 32 + lane];
    if (w < wave) tile += wave_tiles;
    tiles_total += wave_tiles;
  }

  // Each hit, in token order, goes into the tile's list.
  int hit_number = 0;
#pragma unroll
  for (int i = 0; i < P * TOP; ++i) {
    if (s_ids_by_lane[i * 32 + lane] == e) {
      plan->tok_list[tile][hit_number] = i >> 3;
      plan->slot_list[tile][hit_number] = i & 7;
      ++hit_number;
    }
  }
  if (hits > 0) {
    plan->unique_expert[tile] = e;
    plan->count_per_unique[tile] = hits;
  }
  if (tid == 0)
    plan->unique_count = tiles_total;
}

// The sum of SOURCES partial vectors per token (the split-K parts of wo_ud, or the eight expert
// outputs), then the 4-tap causal convolution over the batch and the committed history, plus the
// residual, in one launch.
// Input: parts [P, SOURCES, D], the conv weights, the committed history and this step's staging
// history, the position of the batch's first token, an optional residual [P, D]. Output: out [P, D]
// and hist_step [P, D]. A thread owns one element across all P tokens, because the convolution of
// token t reads the sums of tokens t-1..t-3 at the same element.
template <int SOURCES, int P>
__global__ __launch_bounds__(128) void sum_conv4_batch_kernel(
    const float *__restrict__ parts,        // [P, SOURCES, D]
    const uint16_t *__restrict__ w_bf16,
    const float *__restrict__ w_f32,
    const float *__restrict__ hist_commit,  // [4, D] read-only
    float *__restrict__ hist_step,          // [P, D] staging
    const int *__restrict__ start_pos_ptr,
    const float *__restrict__ residual,     // optional [P, D]
    float *__restrict__ out)                // [P, D]
{
  const int i = blockIdx.x * 128 + threadIdx.x;
  if (i >= D) return;
  const int start_pos = *start_pos_ptr;
  float now[P];
#pragma unroll
  for (int tok = 0; tok < P; ++tok) {
    const float *token_parts = parts + size_t(tok) * SOURCES * D;
    float sum = 0.0f;
#pragma unroll
    for (int source = 0; source < SOURCES; ++source)
      sum += token_parts[size_t(source) * D + i];
    now[tok] = sum;
  }
  float tap_weight[4];
#pragma unroll
  for (int lag = 0; lag < 4; ++lag) {
    int idx = i * 4 + (3 - lag);
    tap_weight[lag] = w_f32 ? w_f32[idx] : bf16_to_f32(w_bf16[idx]);
  }
#pragma unroll
  for (int tok = 0; tok < P; ++tok) {
    const int p = start_pos + tok;
    float sum = 0.0f;
#pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
      float v;
      if (lag == 0) v = now[tok];
      else if (lag <= tok) v = now[lag <= tok ? tok - lag : 0];
      else v = (lag > p) ? 0.0f : hist_commit[((p - lag) & 3) * D + i];
      sum = fmaf(tap_weight[lag], v, sum);
    }
    hist_step[size_t(tok) * D + i] = now[tok];
    out[size_t(tok) * D + i] = (now[tok] + sum) * 0.44721359549995793f + (residual ? residual[size_t(tok) * D + i] : 0.0f);
  }
}

__global__ __launch_bounds__(256) void pack_taps_kernel(
    const float *__restrict__ t0,
    const float *__restrict__ t1,
    const float *__restrict__ t2,
    const float *__restrict__ t3,
    float *__restrict__ out_taps) // [P, 4, D]
{
  const int tap = blockIdx.x;
  const int tok = blockIdx.y;
  const float *src = (tap == 0) ? t0 : (tap == 1) ? t1 : (tap == 2) ? t2 : t3;
  const float *s = src + size_t(tok) * D;
  float *dst = out_taps + size_t(tok * 4 + tap) * D;
  for (int i = threadIdx.x; i < D; i += 256)
    dst[i] = s[i];
}

struct ConvCommitDesc {
  float *kh, *kh_step;
  float *vh, *vh_step;
  float *ah, *ah_step;
  float *mh, *mh_step;
};

__global__ __launch_bounds__(256) void commit_conv_histories_kernel(
    const ConvCommitDesc *__restrict__ descs,
    const int *__restrict__ start_pos_ptr,
    int n_commit)
{
  const int j = blockIdx.x;
  const int i = blockIdx.y * 256 + threadIdx.x;
  if (i >= D) return;
  const int start_pos = *start_pos_ptr;
  const ConvCommitDesc d = descs[j];
  const int s0 = max(0, n_commit - 4);
  for (int s = s0; s < n_commit; ++s) {
    int ring = (start_pos + s) & 3;
    d.ah[ring * D + i] = d.ah_step[s * D + i];
    d.mh[ring * D + i] = d.mh_step[s * D + i];
    if (i < K_DIM) {
      d.kh[ring * K_DIM + i] = d.kh_step[s * K_DIM + i];
      d.vh[ring * K_DIM + i] = d.vh_step[s * K_DIM + i];
    }
  }
}

__global__ __launch_bounds__(256) void final_argmax_batch_kernel(
    const float *__restrict__ block_vals, // [P, n_blocks]
    const int *__restrict__ block_ids,    // [P, n_blocks]
    int n_blocks,
    int *__restrict__ out_ids)            // [P]
{
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const float *bv_src = block_vals + size_t(tok) * n_blocks;
  const int *bi_src = block_ids + size_t(tok) * n_blocks;
  float bv = -FLT_MAX;
  int bi = VOCAB;
  for (int i = tid; i < n_blocks; i += 256) {
    float v = bv_src[i];
    int id = bi_src[i];
    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
  }
  __shared__ float sv[256];
  __shared__ int si[256];
  sv[tid] = bv; si[tid] = bi;
  __syncthreads();
  for (int k = 128; k > 0; k >>= 1) {
    if (tid < k) {
      if (sv[tid + k] > sv[tid] || (sv[tid + k] == sv[tid] && si[tid + k] < si[tid])) {
        sv[tid] = sv[tid + k]; si[tid] = si[tid + k];
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_ids[tok] = si[0];
}

__global__ __launch_bounds__(256) void final_argmax_to_draft_kernel(
    const float *__restrict__ block_vals,
    const int *__restrict__ block_ids,
    int n_blocks,
    int *__restrict__ prev_tok_dev,
    int *__restrict__ dst_tok_slot)
{
  const int tid = threadIdx.x;
  float bv = -FLT_MAX;
  int bi = VOCAB;
  for (int i = tid; i < n_blocks; i += 256) {
    float v = block_vals[i];
    int id = block_ids[i];
    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
  }
  __shared__ float sv[256];
  __shared__ int si[256];
  sv[tid] = bv; si[tid] = bi;
  __syncthreads();
  for (int k = 128; k > 0; k >>= 1) {
    if (tid < k) {
      if (sv[tid + k] > sv[tid] || (sv[tid + k] == sv[tid] && si[tid + k] < si[tid])) {
        sv[tid] = sv[tid + k]; si[tid] = si[tid + k];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    *prev_tok_dev = si[0];
    *dst_tok_slot = si[0];
  }
}

// ======================================================================================
// Model Loader & Engine
// ======================================================================================

// Runs LAUNCH(P) for the batch size at hand, where LAUNCH is a macro that needs P as a constant
// because the batched kernels are compiled once per batch size.
#define INKLING_FOR_BATCH_SIZE(BATCH_SIZE, LAUNCH)                                                             \
  switch (BATCH_SIZE) {                                                                                        \
    case 1: LAUNCH(1); break;                                                                                  \
    case 2: LAUNCH(2); break;                                                                                  \
    case 3: LAUNCH(3); break;                                                                                  \
    case 4: LAUNCH(4); break;                                                                                  \
    case 5: LAUNCH(5); break;                                                                                  \
    case 6: LAUNCH(6); break;                                                                                  \
    case 7: LAUNCH(7); break;                                                                                  \
    case 8: LAUNCH(8); break;                                                                                  \
    default: throw std::runtime_error("batch size outside 1..MAX_BATCH_P");                                   \
  }

struct SmallWeight {
  void *ptr = nullptr;
  bool is_f32 = false;
  size_t bytes = 0;
};

struct InklingHipEngine {
  // Host-mapped embedding table (0 VRAM!)
  uint16_t *embed_host = nullptr;
  uint16_t *embed_dev_mapped = nullptr;
  size_t embed_bytes = 0;

  // Small unquantized tensors (~76 MB VRAM)
  std::unordered_map<std::string, SmallWeight> small;

  // Packed dense matrices (144 attention + unembed.weight) + fused stacked projections!
  std::unordered_map<std::string, PackedDenseMatrix> dense;
  PackedDenseMatrix fused_qgr[NUM_LAYERS]{};        // [wq_du(3072), gate_attn(3072), wr_du(384)] = 6528 rows (ALL layers!)
  PackedDenseMatrix fused_qkvgr_local[NUM_LAYERS]{};// [wq_du(3072), gate_attn(3072), wr_du(384), wk_dv(1024), wv_dv(1024)] = 8576 rows (local w/o msg)
  bool has_fused_qgr[NUM_LAYERS]{};
  bool has_fused_qkvgr[NUM_LAYERS]{};

  // Trellis tables [2,3,4,5], b=2 & b=3 2-column pair tables (16KB/64KB half2 & 32KB float2), and per-layer metadata
  float *tables_dev[6] = {};
  void *pair_tbl2_f16_dev = nullptr;
  void *pair_tbl2_f32_dev = nullptr;
  __half2 *pair_tbl3_f16_dev = nullptr;
  TrellisExpertMeta *gu_meta_dev[NUM_LAYERS] = {};
  TrellisExpertMeta *dn_meta_dev[NUM_LAYERS] = {};
  int gu_max_bits[NUM_LAYERS] = {};
  int dn_max_bits[NUM_LAYERS] = {};
  // Host copy of every expert's bit width, [layer][expert], for --route-stats.
  uint8_t gu_bits_host[NUM_LAYERS][NUM_EXPERTS] = {};
  uint8_t dn_bits_host[NUM_LAYERS][NUM_EXPERTS] = {};
  // When set, issue_step copies each visit's eight routed expert ids here, [visit][slot].
  int *routed_ids_by_visit = nullptr;
  // When set, issue_step_batch_dev copies each visit's routed ids for its P tokens here,
  // [visit][token][slot] with MAX_BATCH_P tokens of room, and the drafter's decode loop calls
  // on_verify_step(P) after every verify so a measurement can read them.
  int *batch_routed_ids_by_visit = nullptr;
  std::function<void(int)> on_verify_step;
  bool exact_f32_lut = false;
  std::vector<void *> owned_allocs;

  // KV caches & scratch
  VisitKV visits[NUM_VISITS];
  KvDtype kv_dtype = KvDtype::Q8;
  bool use_l1_lut = false;
  int full_kv_cap = 0;
  int max_seq = 0;

  // Runtime stats
  size_t vram_weights_bytes = 0;
  size_t vram_kv_bytes = 0;
  size_t vram_free_after_bytes = 0;
  size_t vram_total_bytes = 0;

  // Scratch buffers (all tiny, fixed size — ZERO O(seq_len) score scratch!)
  SeqState *seq = nullptr;
  float *hidden0, *raw, *mixed, *mixed_norm, *msgs, *msgs_norm, *ctrl, *pair, *rank, *fg, *gg, *normed;
  float *dense_part; // Split-K scratch [4 * 8576] floats = 137 KB
  float *qkvgr_buf; // contiguous [Q_DIM + Q_DIM + Q_HEADS*REL_DIM + K_DIM + K_DIM] = 8576 floats!
  float *q, *k, *v, *rel, *sinks, *gate, *kt, *vt, *av, *ao, *mlpin, *mlpin_norm;
  float *router, *rw, *gu, *act, *down, *logits;
  float *part_o, *part_m, *part_l;
  float *argmax_vals;
  int *argmax_ids;
  int *routed_ids;

  // Batched P-token (P = 1..8) verify / chunked-prefill scratch + optional DSpark 3L MTP drafter!
  bool has_mtp = false;
  DSparkMtpEngine mtp;
  ConvCommitDesc *conv_descs_dev = nullptr;
  TrellisBatchPlan *batch_plan_dev = nullptr;
  int *b_tok_ids = nullptr;           // [MAX_BATCH_P]
  int *b_pred_ids = nullptr;          // [MAX_BATCH_P]
  int *b_start_pos = nullptr;         // [1] device scalar for HIP-graphed batched verify & prefill!
  float *b_hidden0 = nullptr;         // [MAX_BATCH_P, D]
  float *b_mixed = nullptr;           // [3, MAX_BATCH_P, D]
  float *b_mixed_norm = nullptr;      // [3, MAX_BATCH_P, D]
  float *b_msgs = nullptr;            // [4, MAX_BATCH_P, D]
  float *b_msgs_norm = nullptr;       // [4, MAX_BATCH_P, D]
  float *b_ctrl = nullptr;            // [3, MAX_BATCH_P, D]
  float *b_rank = nullptr;            // [3, MAX_BATCH_P, 64]
  float *b_normed = nullptr;          // [3, MAX_BATCH_P, D]
  float *b_qkvgr = nullptr;           // [MAX_BATCH_P, QKVGR_STRIDE]
  float *b_sinks = nullptr;           // [MAX_BATCH_P, Q_HEADS]
  float *b_kt = nullptr;              // [MAX_BATCH_P, 32]
  float *b_vt = nullptr;              // [MAX_BATCH_P, 32]
  float *b_av = nullptr;              // [MAX_BATCH_P, Q_DIM]
  float *b_wo_part = nullptr;         // [MAX_BATCH_P, 8, D] Split-K wo_ud scratch!
  float *b_ao_raw = nullptr;          // [MAX_BATCH_P, D]
  float *b_ao = nullptr;              // [MAX_BATCH_P, D]
  float *b_mlpin = nullptr;           // [MAX_BATCH_P, D]
  float *b_mlpin_norm = nullptr;      // [MAX_BATCH_P, D]
  float *b_router = nullptr;          // [MAX_BATCH_P, NUM_EXPERTS]
  float *b_rw = nullptr;              // [MAX_BATCH_P * TOP]
  int *b_routed_ids = nullptr;        // [MAX_BATCH_P * TOP]
  float *b_gu = nullptr;              // [MAX_BATCH_P * TOP, D]
  float *b_act = nullptr;             // [MAX_BATCH_P * TOP, I_DIM]
  float *b_down = nullptr;            // [MAX_BATCH_P * TOP, D]
  float *b_part_o = nullptr;          // [MAX_BATCH_P, Q_HEADS, MAX_ATTN_SPLITS, HEAD_DIM]
  float *b_part_m = nullptr;          // [MAX_BATCH_P, Q_HEADS, MAX_ATTN_SPLITS]
  float *b_part_l = nullptr;          // [MAX_BATCH_P, Q_HEADS, MAX_ATTN_SPLITS]
  float *b_argmax_vals = nullptr;     // [MAX_BATCH_P, unembed_blocks]
  int *b_argmax_ids = nullptr;        // [MAX_BATCH_P, unembed_blocks]
  float *b_taps = nullptr;            // [MAX_BATCH_P, 4, D]
  float *last_committed_taps = nullptr; // [4, D]

  hipStream_t stream = nullptr;
  hipGraphExec_t decode_graph = nullptr;
  hipGraphExec_t prefill_graph_p8[2] = {}; // [0]=no MTP ingest, [1]=with MTP ingest
  hipGraphExec_t spec_graphs[8] = {};      // [K] = full draft(K) + verify(K+1) graph!
  int spec_graph_splits[8] = {};

  const uint16_t *bf(const std::string &name) const {
    auto it = small.find(name);
    if (it == small.end()) throw std::runtime_error("missing bf16 tensor: " + name);
    if (it->second.is_f32) throw std::runtime_error("expected BF16 but got F32 tensor: " + name);
    return static_cast<const uint16_t *>(it->second.ptr);
  }
  const float *fp(const std::string &name) const {
    auto it = small.find(name);
    if (it == small.end()) throw std::runtime_error("missing f32 tensor: " + name);
    if (!it->second.is_f32) throw std::runtime_error("expected F32 but got BF16 tensor: " + name);
    return static_cast<const float *>(it->second.ptr);
  }

  void load_small_tensor(const st::SafeTensorsFile &base, const st::SafeTensorsFile *dense_st, const std::string &name) {
    // Check if healed dense file has a `.raw` override (e.g., healed controllers/sconv/queries!).
    const uint8_t *src = nullptr;
    size_t nbytes = 0;
    bool is_f32 = false;
    if (dense_st && dense_st->has(name + ".raw")) {
      const auto &ti = dense_st->info(name + ".raw");
      src = dense_st->bytes(name + ".raw");
      nbytes = ti.nbytes;
      if (ti.dtype == "F32") is_f32 = true;
      else if (ti.dtype == "BF16") is_f32 = false;
      else throw std::runtime_error("unexpected raw dtype " + ti.dtype + " for " + name);
    } else {
      std::string full = "model.llm." + name;
      const auto &ti = base.info(full);
      src = base.bytes(full);
      nbytes = ti.nbytes;
      if (ti.dtype == "F32") is_f32 = true;
      else if (ti.dtype == "BF16") is_f32 = false;
      else throw std::runtime_error("unexpected dtype " + ti.dtype + " for " + full);
    }
    // Load-time transpose [D, 64] -> [64, D] for controller forget/gain weights for 100% coalesced Wave32 reads!
    auto ends_with = [](const std::string &s, const char *suf) {
      size_t n = std::strlen(suf);
      return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
    };
    if (ends_with(name, ".rel_logits_proj.proj") && !is_f32) {
      // Load-time transpose [16, 1024] -> [1024, 16] for 100% coalesced relative bias reads!
      const uint16_t *in = reinterpret_cast<const uint16_t *>(src);
      std::vector<uint16_t> tr(size_t(LOCAL_EXTENT) * REL_DIM);
      for (int r = 0; r < REL_DIM; ++r)
        for (int d = 0; d < LOCAL_EXTENT; ++d)
          tr[size_t(d) * REL_DIM + r] = in[size_t(r) * LOCAL_EXTENT + d];
      void *p = upload_raw(tr.data(), nbytes);
      small[name] = {p, false, nbytes};
      vram_weights_bytes += nbytes;
      return;
    }
    if (ends_with(name, ".forget_weight") || ends_with(name, ".gain_weight")) {
      if (is_f32) {
        const float *in = reinterpret_cast<const float *>(src);
        std::vector<float> tr(size_t(64) * D);
        for (int r = 0; r < D; ++r)
          for (int k = 0; k < 64; ++k)
            tr[size_t(k) * D + r] = in[size_t(r) * 64 + k];
        void *p = upload_raw(tr.data(), nbytes);
        small[name] = {p, true, nbytes};
        vram_weights_bytes += nbytes;
        return;
      } else {
        const uint16_t *in = reinterpret_cast<const uint16_t *>(src);
        std::vector<uint16_t> tr(size_t(64) * D);
        for (int r = 0; r < D; ++r)
          for (int k = 0; k < 64; ++k)
            tr[size_t(k) * D + r] = in[size_t(r) * 64 + k];
        void *p = upload_raw(tr.data(), nbytes);
        small[name] = {p, false, nbytes};
        vram_weights_bytes += nbytes;
        return;
      }
    }
    void *p = upload_raw(src, nbytes);
    small[name] = {p, is_f32, nbytes};
    vram_weights_bytes += nbytes;
  }

  void load_dense_matrix(const st::SafeTensorsFile &dense_st, const st::SafeTensorsFile &base, const std::string &name) {
    if (dense_st.has(name + ".numbers") && dense_st.has(name + ".scales")) {
      const auto &ni = dense_st.info(name + ".numbers");
      const auto &si = dense_st.info(name + ".scales");
      int rows = static_cast<int>(ni.shape[0]);
      int cols = static_cast<int>(ni.shape[1]);
      int n_groups = static_cast<int>(si.shape[1]);
      int group = cols / n_groups;
      // Infer bit width (5 vs 6) from metadata or max abs value in numbers
      int bits = 6;
      auto mit = dense_st.metadata.find(name + ".grid");
      if (mit != dense_st.metadata.end() && mit->second.find("5") != std::string::npos) {
        bits = 5;
      } else {
        const int8_t *np = reinterpret_cast<const int8_t *>(dense_st.bytes(name + ".numbers"));
        int maxv = 0;
        size_t n = ni.numel();
        size_t step = std::max<size_t>(1, n / 65536);
        for (size_t i = 0; i < n; i += step)
          maxv = std::max(maxv, std::abs(int(np[i])));
        bits = (maxv <= 15) ? 5 : 6;
      }
      // Convert scales to F16 if stored as F32
      std::vector<uint16_t> scales_f16;
      const uint16_t *sp16 = nullptr;
      if (si.dtype == "F16") {
        sp16 = reinterpret_cast<const uint16_t *>(dense_st.bytes(name + ".scales"));
      } else if (si.dtype == "F32") {
        const float *sf = reinterpret_cast<const float *>(dense_st.bytes(name + ".scales"));
        scales_f16.resize(si.numel());
        for (size_t i = 0; i < si.numel(); ++i) {
          __half h = __float2half_rn(sf[i]);
          std::memcpy(&scales_f16[i], &h, 2);
        }
        sp16 = scales_f16.data();
      } else {
        throw std::runtime_error("unsupported dense scale dtype: " + si.dtype);
      }

      std::vector<uint32_t> p_words;
      std::vector<uint16_t> p_scales;
      pack_dense_block_host(
          reinterpret_cast<const int8_t *>(dense_st.bytes(name + ".numbers")),
          sp16, rows, cols, bits, group, p_words, p_scales);

      PackedDenseMatrix pm;
      pm.rows = rows;
      pm.rows_pad = (rows + 31) & ~31;
      pm.cols = cols;
      pm.bits = bits;
      pm.group = group;
      pm.words = upload_vec(p_words);
      pm.scales = reinterpret_cast<__half *>(upload_vec(p_scales));
      pm.vram_bytes = p_words.size() * sizeof(uint32_t) + p_scales.size() * sizeof(uint16_t);
      owned_allocs.push_back(pm.words);
      owned_allocs.push_back(pm.scales);
      vram_weights_bytes += pm.vram_bytes;
      dense[name] = pm;
      return;
    }
    // Fallback: unquantized BF16 in base checkpoint
    load_small_tensor(base, &dense_st, name);
  }

  void load_trellis_part(const fs::path &fit_dir, int layer, const std::string &part, const std::string &fit_tag, int cols) {
    TrellisExpertMeta metas[NUM_EXPERTS]{};
    bool seen[NUM_EXPERTS]{};
    int seen_cnt = 0;

    int max_b = 2;
    for (int bits = 2; bits <= 5; ++bits) {
      fs::path p = fit_dir / ("layer" + std::to_string(layer) + "." + part + ".fit-" + fit_tag + ".b" + std::to_string(bits) + ".safetensors");
      if (!fs::exists(p))
        continue;
      max_b = std::max(max_b, bits);
      st::SafeTensorsFile sf(p.string());
      const auto &si = sf.info("scale");
      int n_exp = static_cast<int>(si.shape[0]);
      const float *scales = reinterpret_cast<const float *>(sf.bytes("scale"));
      const int32_t *eids = sf.has("experts") ? reinterpret_cast<const int32_t *>(sf.bytes("experts")) : nullptr;
      const uint8_t *starts_all = sf.bytes("start_state");
      const uint8_t *plane_ptrs[5]{};
      for (int pl = 0; pl < bits; ++pl)
        plane_ptrs[pl] = sf.bytes("plane." + std::to_string(pl));

      const size_t words_per_exp = size_t(D / 32) * (cols / 32) * bits * 32;
      const size_t plane_stride = size_t(D) * (cols / 8);

      // Swizzle + pack multi-bit choices across CPU threads (exact same byte count!)
      std::vector<uint32_t> packed_all(size_t(n_exp) * words_per_exp);
      int n_threads = std::min<int>(n_exp, std::max<int>(1, std::thread::hardware_concurrency()));
      std::vector<std::thread> pool;
      for (int t = 0; t < n_threads; ++t) {
        pool.emplace_back([&, t]() {
          for (int i = t; i < n_exp; i += n_threads) {
            const uint8_t *ep[5]{};
            for (int pl = 0; pl < bits; ++pl)
              ep[pl] = plane_ptrs[pl] + size_t(i) * plane_stride;
            swizzle_trellis_expert_packed_host(ep, D, cols, bits, packed_all.data() + size_t(i) * words_per_exp);
          }
        });
      }
      for (auto &th : pool) th.join();

      uint32_t *dev_words = upload_vec(packed_all);
      uint8_t *dev_starts = static_cast<uint8_t *>(upload_raw(starts_all, size_t(n_exp) * D));
      owned_allocs.push_back(dev_words);
      owned_allocs.push_back(dev_starts);
      vram_weights_bytes += packed_all.size() * sizeof(uint32_t) + size_t(n_exp) * D;

      for (int i = 0; i < n_exp; ++i) {
        int e = eids ? eids[i] : i;
        metas[e].words = dev_words + size_t(i) * words_per_exp;
        metas[e].starts = dev_starts + size_t(i) * D;
        metas[e].scale = scales[i];
        metas[e].bits = static_cast<uint8_t>(bits);
        if (!seen[e]) { seen[e] = true; ++seen_cnt; }
      }
    }
    if (seen_cnt != NUM_EXPERTS)
      throw std::runtime_error("layer " + std::to_string(layer) + " " + part + ": only found " + std::to_string(seen_cnt) + "/128 experts");

    TrellisExpertMeta *dev_meta = static_cast<TrellisExpertMeta *>(upload_raw(metas, sizeof(metas)));
    owned_allocs.push_back(dev_meta);
    vram_weights_bytes += sizeof(metas);
    if (part == "gate-up") { gu_meta_dev[layer] = dev_meta; gu_max_bits[layer] = max_b; }
    else { dn_meta_dev[layer] = dev_meta; dn_max_bits[layer] = max_b; }
    for (int e = 0; e < NUM_EXPERTS; ++e)
      (part == "gate-up" ? gu_bits_host : dn_bits_host)[layer][e] = metas[e].bits;
  }

  void load(
      const fs::path &base_path,
      const fs::path &fit_dir,
      const fs::path &table_dir,
      const fs::path &dense_path,
      const std::string &fit_tag,
      KvDtype kv_dt,
      int vram_reserve_mb,
      int forced_max_ctx,
      const std::string &mtp_path = "",
      bool use_folded_mtp = true)
  {
    kv_dtype = kv_dt;
    HIP_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    auto t0 = std::chrono::steady_clock::now();

    st::SafeTensorsFile base(base_path.string());
    st::SafeTensorsFile dense_st(dense_path.string());

    // 1. Keep embed.weight strictly on HOST RAM (0 MB VRAM!) via pinned zero-copy mapped memory.
    {
      const auto &ei = base.info("model.llm.embed.weight");
      embed_bytes = ei.nbytes;
      HIP_CK(hipHostMalloc(&embed_host, embed_bytes, hipHostMallocMapped));
      std::memcpy(embed_host, base.bytes("model.llm.embed.weight"), embed_bytes);
      HIP_CK(hipHostGetDevicePointer(reinterpret_cast<void **>(&embed_dev_mapped), embed_host, 0));
    }

    // 2. Load Trellis LUTs (2/3/4/5-bit) + build b=2 & b=3 2-column pair tables
    for (int bits = 2; bits <= 5; ++bits) {
      fs::path tp = table_dir / ("trellis-table-" + std::to_string(bits) + "bit.safetensors");
      st::SafeTensorsFile tf(tp.string());
      const auto &ti = tf.info("table");
      tables_dev[bits] = static_cast<float *>(upload_raw(tf.bytes("table"), ti.nbytes));
      owned_allocs.push_back(tables_dev[bits]);
      vram_weights_bytes += ti.nbytes;
      if (bits == 2) {
        const float *ht2 = reinterpret_cast<const float *>(tf.bytes("table"));
        std::vector<__half2> p16; build_trellis_b2_pair_f16_host(ht2, p16);
        std::vector<float2> p32; build_trellis_b2_pair_f32_host(ht2, p32);
        pair_tbl2_f16_dev = upload_raw(p16.data(), p16.size() * sizeof(__half2));
        pair_tbl2_f32_dev = upload_raw(p32.data(), p32.size() * sizeof(float2));
        owned_allocs.push_back(pair_tbl2_f16_dev);
        owned_allocs.push_back(pair_tbl2_f32_dev);
        vram_weights_bytes += p16.size() * sizeof(__half2) + p32.size() * sizeof(float2);
      } else if (bits == 3) {
        const float *ht3 = reinterpret_cast<const float *>(tf.bytes("table"));
        std::vector<__half2> p3; build_trellis_b3_pair_f16_host(ht3, p3);
        pair_tbl3_f16_dev = static_cast<__half2 *>(upload_raw(p3.data(), p3.size() * sizeof(__half2)));
        owned_allocs.push_back(pair_tbl3_f16_dev);
        vram_weights_bytes += p3.size() * sizeof(__half2);
      }
    }

    // 3. Load unquantized globals & norms
    load_small_tensor(base, &dense_st, "embed_norm.weight");
    load_small_tensor(base, &dense_st, "norm.weight");
    load_small_tensor(base, &dense_st, "attn_res.output_query");
    load_small_tensor(base, &dense_st, "middle_cycle_cross_pass_queries");
    load_small_tensor(base, &dense_st, "middle_cycle_cross_pass_kv_queries");

    // 4. Load per-layer unquantized tensors + packed dense attention + Trellis experts
    const char *attn_q_names[] = {"wq_du.weight", "wk_dv.weight", "wv_dv.weight", "wr_du.weight", "gate_attn.weight", "wo_ud.weight"};
    const char *ctrl_names[] = {"attn", "k", "v", "mlp"};
    const char *ctrl_parts[] = {"down_weight", "forget_weight", "gain_weight"};

    for (int l = 0; l < NUM_LAYERS; ++l) {
      std::string p = "layers." + std::to_string(l) + ".";
      std::string ap = p + "attn.";
      bool local = (l + 1) % 6 != 0;

      if (l > 0) load_small_tensor(base, &dense_st, "attn_res.attn_queries." + std::to_string(l - 1));
      load_small_tensor(base, &dense_st, "attn_res.mlp_queries." + std::to_string(l));

      if (local) {
        load_small_tensor(base, &dense_st, p + "attn_norm.weight");
        load_small_tensor(base, &dense_st, ap + "k_sconv.weight");
        load_small_tensor(base, &dense_st, ap + "v_sconv.weight");
      } else {
        load_small_tensor(base, &dense_st, p + "q_input_norm.weight");
        load_small_tensor(base, &dense_st, p + "k_input_norm.weight");
        load_small_tensor(base, &dense_st, p + "v_input_norm.weight");
        load_small_tensor(base, &dense_st, ap + "k_sconv.static_w");
        load_small_tensor(base, &dense_st, ap + "v_sconv.static_w");
        load_small_tensor(base, &dense_st, ap + "k_sconv.weight_proj");
        load_small_tensor(base, &dense_st, ap + "v_sconv.weight_proj");
      }
      load_small_tensor(base, &dense_st, p + "mlp_norm.weight");
      load_small_tensor(base, &dense_st, p + "attn_sconv.weight");
      load_small_tensor(base, &dense_st, p + "mlp_sconv.weight");
      load_small_tensor(base, &dense_st, ap + "attn_sink_proj.weight");
      load_small_tensor(base, &dense_st, ap + "q_l2_clip.scale");
      load_small_tensor(base, &dense_st, ap + "rel_l2_clip.scale");
      load_small_tensor(base, &dense_st, ap + "rel_logits_proj.proj");
      load_small_tensor(base, &dense_st, p + "mlp.gate.weight");
      load_small_tensor(base, &dense_st, p + "mlp.gate.bias");

      if (l >= 6 && l <= 17) {
        for (const char *cn : ctrl_names)
          for (const char *cp : ctrl_parts)
            load_small_tensor(base, &dense_st, p + "controllers." + cn + "." + cp);
      }

      for (const char *an : attn_q_names)
        load_dense_matrix(dense_st, base, ap + an);

      // Build zero-waste fused stacked dense projections (frees the unstacked individual copies!)
      auto has_all = [&](std::initializer_list<const char *> ns) {
        for (const char *nm : ns)
          if (dense.find(ap + nm) == dense.end()) return false;
        return true;
      };
      if (has_all({"wq_du.weight", "gate_attn.weight", "wr_du.weight", "wk_dv.weight", "wv_dv.weight"})) {
        auto &mwq = dense.at(ap + "wq_du.weight");
        auto &mga = dense.at(ap + "gate_attn.weight");
        auto &mwr = dense.at(ap + "wr_du.weight");
        auto &mwk = dense.at(ap + "wk_dv.weight");
        auto &mwv = dense.at(ap + "wv_dv.weight");
        if (mwq.bits == mga.bits && mwq.bits == mwr.bits && mwq.group == mga.group && mwq.group == mwr.group) {
          // Fuse ALL 5 attention projections [wq_du, gate_attn, wr_du, wk_dv, wv_dv] = 8576 rows
          // into ONE single launch on ALL 24 layers (handles distinct qi/ki/vi per Wave32 cleanly!).
          if (mwq.bits == mwk.bits && mwq.bits == mwv.bits && mwq.group == mwk.group && mwq.group == mwv.group) {
            fused_qkvgr_local[l] = stack_packed_dense_dev({mwq, mga, mwr, mwk, mwv}, owned_allocs);
            has_fused_qkvgr[l] = true;
            for (const char *nm : {"wq_du.weight", "gate_attn.weight", "wr_du.weight", "wk_dv.weight", "wv_dv.weight"}) {
              auto &pm = dense.at(ap + nm);
              HIP_CK(hipFree(pm.words)); pm.words = nullptr;
              HIP_CK(hipFree(pm.scales)); pm.scales = nullptr;
              dense.erase(ap + nm);
            }
          } else {
            fused_qgr[l] = stack_packed_dense_dev({mwq, mga, mwr}, owned_allocs);
            has_fused_qgr[l] = true;
            for (const char *nm : {"wq_du.weight", "gate_attn.weight", "wr_du.weight"}) {
              auto &pm = dense.at(ap + nm);
              HIP_CK(hipFree(pm.words)); pm.words = nullptr;
              HIP_CK(hipFree(pm.scales)); pm.scales = nullptr;
              dense.erase(ap + nm);
            }
          }
        }
      }

      load_trellis_part(fit_dir, l, "gate-up", fit_tag, D);
      load_trellis_part(fit_dir, l, "down", fit_tag, I_DIM);
    }

    // 5. Load packed unembed.weight
    load_dense_matrix(dense_st, base, "unembed.weight");

    // 6. Allocate fixed-size scratch (ZERO O(seq_len) buffers!)
    hidden0 = dev_alloc<float>(D, stream);
    raw = dev_alloc<float>(D, stream);
    mixed = dev_alloc<float>(3 * D, stream);
    mixed_norm = dev_alloc<float>(3 * D, stream);
    msgs = dev_alloc<float>(4 * D, stream);
    msgs_norm = dev_alloc<float>(4 * D, stream);
    ctrl = dev_alloc<float>(3 * D, stream); // batched 3-way controllers!
    pair = dev_alloc<float>(6 * D, stream);
    rank = dev_alloc<float>(3 * 64, stream);
    fg = dev_alloc<float>(D, stream);
    gg = dev_alloc<float>(D, stream);
    normed = dev_alloc<float>(3 * D, stream);
    dense_part = dev_alloc<float>(8 * (Q_DIM + Q_DIM + Q_HEADS * REL_DIM + K_DIM + K_DIM), stream);
    // Contiguous layout: [q (3072) | gate (3072) | rel (384) | k (1024) | v (1024)] = 8576 floats!
    qkvgr_buf = dev_alloc<float>(Q_DIM + Q_DIM + Q_HEADS * REL_DIM + K_DIM + K_DIM, stream);
    q = qkvgr_buf;
    gate = q + Q_DIM;
    rel = gate + Q_DIM;
    k = rel + Q_HEADS * REL_DIM;
    v = k + K_DIM;
    sinks = dev_alloc<float>(Q_HEADS, stream);
    kt = dev_alloc<float>(32, stream);
    vt = dev_alloc<float>(32, stream);
    av = dev_alloc<float>(Q_DIM, stream);
    ao = dev_alloc<float>(D, stream);
    mlpin = dev_alloc<float>(D, stream);
    mlpin_norm = dev_alloc<float>(D, stream);
    router = dev_alloc<float>(NUM_EXPERTS, stream);
    rw = dev_alloc<float>(TOP, stream);
    routed_ids = dev_alloc<int>(TOP, stream);
    gu = dev_alloc<float>(TOP * D, stream);
    act = dev_alloc<float>(TOP * I_DIM, stream);
    down = dev_alloc<float>(TOP * D, stream);
    logits = dev_alloc<float>(VOCAB, stream);
    part_o = dev_alloc<float>(size_t(Q_HEADS) * MAX_ATTN_SPLITS * HEAD_DIM, stream);
    part_m = dev_alloc<float>(size_t(Q_HEADS) * MAX_ATTN_SPLITS, stream);
    part_l = dev_alloc<float>(size_t(Q_HEADS) * MAX_ATTN_SPLITS, stream);
    int unembed_blocks = (VOCAB + 127) / 128;
    argmax_vals = dev_alloc<float>(unembed_blocks, stream);
    argmax_ids = dev_alloc<int>(unembed_blocks, stream);

    // 6b. Optional 3-layer DSpark MTP drafter weights (loaded BEFORE KV auto-sizing!)
    if (!mtp_path.empty()) {
      mtp.load(mtp_path, stream);
      if (use_folded_mtp && dense.find("unembed.weight") != dense.end()) {
        mtp.init_folded_lm_head(dense.at("unembed.weight"), stream);
      }
      has_mtp = true;
      vram_weights_bytes += mtp.vram_weights_bytes;
    }

    // 6c. Batched P-token (MAX_BATCH_P = 8) verify / chunked-prefill scratch (~25 MB total)
    batch_plan_dev = dev_alloc<TrellisBatchPlan>(1, stream);
    b_tok_ids = dev_alloc<int>(MAX_BATCH_P, stream);
    b_pred_ids = dev_alloc<int>(MAX_BATCH_P, stream);
    b_start_pos = dev_alloc<int>(1, stream);
    b_hidden0 = dev_alloc<float>(size_t(MAX_BATCH_P) * D, stream);
    b_mixed = dev_alloc<float>(size_t(3) * MAX_BATCH_P * D, stream);
    b_mixed_norm = dev_alloc<float>(size_t(3) * MAX_BATCH_P * D, stream);
    b_msgs = dev_alloc<float>(size_t(4) * MAX_BATCH_P * D, stream);
    b_msgs_norm = dev_alloc<float>(size_t(4) * MAX_BATCH_P * D, stream);
    b_ctrl = dev_alloc<float>(size_t(3) * MAX_BATCH_P * D, stream);
    b_rank = dev_alloc<float>(size_t(3) * MAX_BATCH_P * 64, stream);
    b_normed = dev_alloc<float>(size_t(3) * MAX_BATCH_P * D, stream);
    b_qkvgr = dev_alloc<float>(size_t(MAX_BATCH_P) * QKVGR_STRIDE, stream);
    b_sinks = dev_alloc<float>(size_t(MAX_BATCH_P) * Q_HEADS, stream);
    b_kt = dev_alloc<float>(size_t(MAX_BATCH_P) * 32, stream);
    b_vt = dev_alloc<float>(size_t(MAX_BATCH_P) * 32, stream);
    b_av = dev_alloc<float>(size_t(MAX_BATCH_P) * Q_DIM, stream);
    b_wo_part = dev_alloc<float>(size_t(MAX_BATCH_P) * 8 * D, stream);
    b_ao_raw = dev_alloc<float>(size_t(MAX_BATCH_P) * D, stream);
    b_ao = dev_alloc<float>(size_t(MAX_BATCH_P) * D, stream);
    b_mlpin = dev_alloc<float>(size_t(MAX_BATCH_P) * D, stream);
    b_mlpin_norm = dev_alloc<float>(size_t(MAX_BATCH_P) * D, stream);
    b_router = dev_alloc<float>(size_t(MAX_BATCH_P) * NUM_EXPERTS, stream);
    b_rw = dev_alloc<float>(size_t(MAX_BATCH_P) * TOP, stream);
    b_routed_ids = dev_alloc<int>(size_t(MAX_BATCH_P) * TOP, stream);
    b_gu = dev_alloc<float>(size_t(MAX_BATCH_P) * TOP * D, stream);
    b_act = dev_alloc<float>(size_t(MAX_BATCH_P) * TOP * I_DIM, stream);
    b_down = dev_alloc<float>(size_t(MAX_BATCH_P) * TOP * D, stream);
    b_part_o = dev_alloc<float>(size_t(MAX_BATCH_P) * Q_HEADS * MAX_ATTN_SPLITS * HEAD_DIM, stream);
    b_part_m = dev_alloc<float>(size_t(MAX_BATCH_P) * Q_HEADS * MAX_ATTN_SPLITS, stream);
    b_part_l = dev_alloc<float>(size_t(MAX_BATCH_P) * Q_HEADS * MAX_ATTN_SPLITS, stream);
    b_argmax_vals = dev_alloc<float>(size_t(MAX_BATCH_P) * unembed_blocks, stream);
    b_argmax_ids = dev_alloc<int>(size_t(MAX_BATCH_P) * unembed_blocks, stream);
    b_taps = dev_alloc<float>(size_t(MAX_BATCH_P) * 4 * D, stream);
    last_committed_taps = dev_alloc<float>(size_t(4) * D, stream);

    // 7. Auto-size KV cache from LIVE free VRAM minus Hyprland safety reserve!
    // Hybrid precision: ALL 40 local sliding-window rings (cap=LOCAL_RING_CAP=2048 -> 1016-tok
    // speculative rollback safety!) ALWAYS use BF16. The 8 global visits (+1 global MTP layer)
    // use Q8-g32 or BF16!
    const size_t bytes_per_kv_tok_per_global = (kv_dtype == KvDtype::Q8)
        ? (2 * (K_DIM * sizeof(int8_t) + KV_SCALES_PER_TOK * sizeof(__half)))
        : (2 * (K_DIM * sizeof(uint16_t)));

    std::vector<ConvCommitDesc> h_conv_descs(NUM_VISITS);
    for (int j = 0; j < NUM_VISITS; ++j) {
      visits[j].kh = dev_alloc<float>(4 * K_DIM, stream);
      visits[j].vh = dev_alloc<float>(4 * K_DIM, stream);
      visits[j].ah = dev_alloc<float>(4 * D, stream);
      visits[j].mh = dev_alloc<float>(4 * D, stream);
      visits[j].kh_step = dev_alloc<float>(size_t(MAX_BATCH_P) * K_DIM, stream);
      visits[j].vh_step = dev_alloc<float>(size_t(MAX_BATCH_P) * K_DIM, stream);
      visits[j].ah_step = dev_alloc<float>(size_t(MAX_BATCH_P) * D, stream);
      visits[j].mh_step = dev_alloc<float>(size_t(MAX_BATCH_P) * D, stream);
      visits[j].end = dev_alloc<float>(size_t(MAX_BATCH_P) * D, stream);
      h_conv_descs[j] = {
          visits[j].kh, visits[j].kh_step,
          visits[j].vh, visits[j].vh_step,
          visits[j].ah, visits[j].ah_step,
          visits[j].mh, visits[j].mh_step};
      if ((j + 1) % 6 != 0) {
        visits[j].cap = LOCAL_RING_CAP;
        size_t db = size_t(LOCAL_RING_CAP) * K_DIM * sizeof(uint16_t);
        visits[j].k_data = dev_alloc<uint8_t>(db, stream);
        visits[j].v_data = dev_alloc<uint8_t>(db, stream);
        vram_kv_bytes += 2 * db;
      }
    }
    conv_descs_dev = upload_vec(h_conv_descs);
    HIP_CK(hipStreamSynchronize(stream));

    size_t free_b = 0, total_b = 0;
    HIP_CK(hipMemGetInfo(&free_b, &total_b));
    vram_total_bytes = total_b;
    size_t reserve_b = size_t(std::max(256, vram_reserve_mb)) * 1024ULL * 1024ULL;
    size_t mtp_local_kv_b = has_mtp ? (2ULL * 2ULL * size_t(LOCAL_EXTENT) * K_DIM * sizeof(uint16_t)) : 0ULL;
    size_t avail_for_full_kv = (free_b > reserve_b + mtp_local_kv_b) ? (free_b - reserve_b - mtp_local_kv_b) : (64ULL << 20);
    // 8 target global visits (+ 1 MTP global layer when enabled) + 16 bytes/tok overhead
    size_t bytes_per_global_tok = (has_mtp ? 9ULL : 8ULL) * bytes_per_kv_tok_per_global + 16ULL;
    int auto_cap = static_cast<int>(avail_for_full_kv / bytes_per_global_tok);
    auto_cap = (auto_cap / 256) * 256;
    if (auto_cap < 256) auto_cap = 256;
    full_kv_cap = (forced_max_ctx > 0) ? std::min(forced_max_ctx, auto_cap) : auto_cap;
    max_seq = full_kv_cap;

    for (int j = 0; j < NUM_VISITS; ++j) {
      if ((j + 1) % 6 == 0) {
        visits[j].cap = full_kv_cap;
        size_t db = size_t(full_kv_cap) * K_DIM * (kv_dtype == KvDtype::Q8 ? 1 : 2);
        visits[j].k_data = dev_alloc<uint8_t>(db, stream);
        visits[j].v_data = dev_alloc<uint8_t>(db, stream);
        vram_kv_bytes += 2 * db;
        if (kv_dtype == KvDtype::Q8) {
          visits[j].k_scale = dev_alloc<__half>(size_t(full_kv_cap) * KV_SCALES_PER_TOK, stream);
          visits[j].v_scale = dev_alloc<__half>(size_t(full_kv_cap) * KV_SCALES_PER_TOK, stream);
          vram_kv_bytes += 2 * size_t(full_kv_cap) * KV_SCALES_PER_TOK * sizeof(__half);
        }
      }
    }
    if (has_mtp) {
      mtp.alloc_kv(full_kv_cap, kv_dtype, stream);
      vram_kv_bytes += mtp.vram_kv_bytes;
    }
    HIP_CK(hipMalloc(&seq, sizeof(SeqState) + size_t(max_seq + 16) * sizeof(int)));
    HIP_CK(hipMemsetAsync(seq, 0, sizeof(SeqState) + size_t(max_seq + 16) * sizeof(int), stream));
    HIP_CK(hipStreamSynchronize(stream));
    HIP_CK(hipMemGetInfo(&vram_free_after_bytes, &vram_total_bytes));

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[inkling_hip] Loaded in %.2fs | weights=%.3f GB (embed %.0f MB host-only%s) | KV=%s %.3f GB (%d max_ctx) | VRAM free=%.3f/%.3f GB (Hyprland safe)\n",
           load_s,
           vram_weights_bytes / 1e9,
           embed_bytes / 1e6,
           has_mtp ? (mtp.has_folded_head ? ", +MTP 3L+fold 593 MB" : ", +MTP 3L 533 MB") : "",
           kv_dtype == KvDtype::Q8 ? "BF16-loc+Q8g32-glob" : "BF16",
           vram_kv_bytes / 1e9,
           full_kv_cap,
           vram_free_after_bytes / 1e9,
           vram_total_bytes / 1e9);
    fflush(stdout);
  }

  void reset_state(const std::vector<int> &prompt_ids) {
    if (int(prompt_ids.size()) + 1 >= max_seq)
      throw std::runtime_error("prompt exceeds allocated KV capacity");
    for (int j = 0; j < NUM_VISITS; ++j) {
      HIP_CK(hipMemsetAsync(visits[j].kh, 0, 4 * K_DIM * sizeof(float), stream));
      HIP_CK(hipMemsetAsync(visits[j].vh, 0, 4 * K_DIM * sizeof(float), stream));
      HIP_CK(hipMemsetAsync(visits[j].ah, 0, 4 * D * sizeof(float), stream));
      HIP_CK(hipMemsetAsync(visits[j].mh, 0, 4 * D * sizeof(float), stream));
    }
    std::vector<int> buf(4 + prompt_ids.size(), 0);
    buf[0] = 0; // pos
    buf[1] = static_cast<int>(prompt_ids.size()); // n_prompt
    buf[2] = 0;
    buf[3] = 0;
    std::copy(prompt_ids.begin(), prompt_ids.end(), buf.begin() + 4);
    HIP_CK(hipMemcpyAsync(seq, buf.data(), buf.size() * sizeof(int), hipMemcpyHostToDevice, stream));
  }

  void run_gemv(const std::string &name, const float *x, float *y, int rows, int cols, int splitk = 1) {
    auto dit = dense.find(name);
    if (dit != dense.end()) {
      if (splitk > 1)
        launch_dense_packed_splitk(dit->second, x, dense_part, y, splitk, stream);
      else
        launch_dense_packed(dit->second, x, y, stream);
      return;
    }
    const auto &sw = small.at(name);
    if (cols == 64) {
      int blocks = (rows + 127) / 128;
      if (sw.is_f32)
        f32_gemv_k64_kernel<<<blocks, 128, 0, stream>>>(static_cast<const float *>(sw.ptr), x, y, rows);
      else
        bf16_gemv_k64_kernel<<<blocks, 128, 0, stream>>>(static_cast<const uint16_t *>(sw.ptr), x, y, rows);
      return;
    }
    if (sw.is_f32)
      f32_gemv_w32_kernel<<<rows, 128, 0, stream>>>(static_cast<const float *>(sw.ptr), x, y, rows, cols);
    else
      bf16_gemv_w32_kernel<<<rows, 128, 0, stream>>>(static_cast<const uint16_t *>(sw.ptr), x, y, rows, cols);
  }

  void run_rms(const float *x, const uint16_t *w_bf16, float *y) {
    rms_norm_kernel<<<1, 256, 0, stream>>>(x, w_bf16, y);
  }

  void run_depth_rms(const std::vector<const float *> &blocks, const float *hidden, const float *query, Ptr3 nw, float *y, int nq) {
    DepthSources s{};
    for (auto ptr : blocks) s.v[s.count++] = ptr;
    s.v[s.count++] = hidden;
    depth_mix_rms_kernel<<<nq, 256, 0, stream>>>(s, query, nw, y);
  }

  void run_depth_with_norm(const std::vector<const float *> &blocks, const float *hidden, const float *query,
                           float *y, float *y_norm, int nq) {
    DepthSources s{};
    for (auto ptr : blocks) s.v[s.count++] = ptr;
    s.v[s.count++] = hidden;
    depth_mix_with_norm_kernel<<<nq, 256, 0, stream>>>(s, query, y, y_norm);
  }

  void run_depth_4_with_norm(const std::vector<const float *> &blocks, const float *hidden,
                             const float *q0, const float *q1, const float *q2, const float *q3,
                             float *y, float *y_norm) {
    DepthSources s{};
    for (auto ptr : blocks) s.v[s.count++] = ptr;
    s.v[s.count++] = hidden;
    DepthQueries4 qs{{q0, q1, q2, q3}};
    depth_mix_4_with_norm_kernel<<<4, 256, 0, stream>>>(s, qs, y, y_norm);
  }

  void run_control_batched(const std::string &p, const char *const *which, int n_ctrl,
                           const float *const *xs, const float *const *ms,
                           const float *const *xns, const float *const *mns, float *out_base) {
    CtrlBatchArgs args{};
    for (int a = 0; a < n_ctrl; ++a) {
      std::string pref = p + "controllers." + which[a] + ".";
      const auto &dw = small.at(pref + "down_weight");
      const auto &fw = small.at(pref + "forget_weight");
      const auto &gw = small.at(pref + "gain_weight");
      args.x[a] = xs[a];
      args.m[a] = ms[a];
      args.xn[a] = xns[a];
      args.mn[a] = mns[a];
      args.down_w[a] = dw.ptr; args.down_f32[a] = dw.is_f32;
      args.fg_w[a] = fw.ptr;   args.fg_f32[a] = fw.is_f32;
      args.gg_w[a] = gw.ptr;   args.gg_f32[a] = gw.is_f32;
    }
    ctrl_down_batched_kernel<<<dim3(64, n_ctrl), 128, 0, stream>>>(args, rank);
    ctrl_fg_blend_batched_kernel<<<dim3((D + 63) / 64, n_ctrl), 64, 0, stream>>>(args, rank, out_base);
  }

  void launch_wo_and_sconv(const std::string &ap, const std::string &p, VisitKV &tv,
                           const int *pos_ptr, const float *residual) {
    const auto &sw = small.at(p + "attn_sconv.weight");
    auto dit = dense.find(ap + "wo_ud.weight");
    if (dit != dense.end() && ((dit->second.cols / dit->second.group) % 8 == 0)) {
      const auto &m = dit->second;
      int rgs = (m.rows + 31) / 32;
      dim3 g(rgs, 8); // 72 x 8 = 576 waves = 18.000 x 32 CUs EXACT!
      if (m.bits == 5 && m.group == 64) dense_packed_gemv_splitk<5, 64, 8><<<g, 32, 0, stream>>>(m.words, m.scales, av, dense_part, m.rows, m.cols);
      else if (m.bits == 5 && m.group == 32) dense_packed_gemv_splitk<5, 32, 8><<<g, 32, 0, stream>>>(m.words, m.scales, av, dense_part, m.rows, m.cols);
      else if (m.bits == 6 && m.group == 32) dense_packed_gemv_splitk<6, 32, 8><<<g, 32, 0, stream>>>(m.words, m.scales, av, dense_part, m.rows, m.cols);
      else dense_packed_gemv_splitk<6, 64, 8><<<g, 32, 0, stream>>>(m.words, m.scales, av, dense_part, m.rows, m.cols);
      reduce_sk_conv4_kernel<8><<<(D + 127) / 128, 128, 0, stream>>>(
          dense_part,
          sw.is_f32 ? nullptr : static_cast<const uint16_t *>(sw.ptr),
          sw.is_f32 ? static_cast<const float *>(sw.ptr) : nullptr,
          tv.ah, pos_ptr, residual, ao);
    } else if (dit != dense.end() && ((dit->second.cols / dit->second.group) % 4 == 0)) {
      const auto &m = dit->second;
      int rgs = (m.rows + 31) / 32;
      dim3 g(rgs, 4);
      if (m.bits == 5 && m.group == 64) dense_packed_gemv_splitk<5, 64, 4><<<g, 32, 0, stream>>>(m.words, m.scales, av, dense_part, m.rows, m.cols);
      else if (m.bits == 5 && m.group == 32) dense_packed_gemv_splitk<5, 32, 4><<<g, 32, 0, stream>>>(m.words, m.scales, av, dense_part, m.rows, m.cols);
      else if (m.bits == 6 && m.group == 32) dense_packed_gemv_splitk<6, 32, 4><<<g, 32, 0, stream>>>(m.words, m.scales, av, dense_part, m.rows, m.cols);
      else dense_packed_gemv_splitk<6, 64, 4><<<g, 32, 0, stream>>>(m.words, m.scales, av, dense_part, m.rows, m.cols);
      reduce_sk_conv4_kernel<4><<<(D + 127) / 128, 128, 0, stream>>>(
          dense_part,
          sw.is_f32 ? nullptr : static_cast<const uint16_t *>(sw.ptr),
          sw.is_f32 ? static_cast<const float *>(sw.ptr) : nullptr,
          tv.ah, pos_ptr, residual, ao);
    } else {
      run_gemv(ap + "wo_ud.weight", av, ao, D, Q_DIM, 1);
      conv4_kernel<<<(D + 127) / 128, 128, 0, stream>>>(
          ao,
          sw.is_f32 ? nullptr : static_cast<const uint16_t *>(sw.ptr),
          sw.is_f32 ? static_cast<const float *>(sw.ptr) : nullptr,
          nullptr, tv.ah, D, pos_ptr, residual);
    }
  }

  void launch_visit_kv_attn(const std::string &ap, bool local, VisitKV &tv, const int *pos_ptr, int global_splits) {
    const auto &ksw = small.at(ap + "k_sconv." + (local ? "weight" : "static_w"));
    const auto &vsw = small.at(ap + "v_sconv." + (local ? "weight" : "static_w"));
    bool use_q8 = (!local) && (kv_dtype == KvDtype::Q8);
    // GQA 3:1 fused Flash-Decoding: 8 KV-head blocks x splits (reads K/V ONCE for all 3 Q heads!)
    // Local: 4 splits -> 8 x 4 = 32 blocks (exact 32 CUs!), Global: global_splits (default 16 -> 128 blocks!)
    const int local_splits = 4;
    if (use_q8) {
      qkv_prep_write_fused<true><<<Q_HEADS + 2 * KV_HEADS, HEAD_DIM, 0, stream>>>(
          q, bf(ap + "q_l2_clip.scale"), rel, bf(ap + "rel_l2_clip.scale"), !local,
          k, v,
          ksw.is_f32 ? nullptr : static_cast<const uint16_t *>(ksw.ptr),
          ksw.is_f32 ? static_cast<const float *>(ksw.ptr) : nullptr,
          vsw.is_f32 ? nullptr : static_cast<const uint16_t *>(vsw.ptr),
          vsw.is_f32 ? static_cast<const float *>(vsw.ptr) : nullptr,
          kt, vt, tv.kh, tv.vh, pos_ptr, tv.k_data, tv.k_scale, tv.v_data, tv.v_scale, tv.cap);
      flash_decode_gqa3_stage1<true, false><<<dim3(KV_HEADS, global_splits), 128, 0, stream>>>(
          q, rel, bf(ap + "rel_logits_proj.proj"), sinks, gate,
          tv.k_data, tv.k_scale, tv.v_data, tv.v_scale, tv.cap, pos_ptr, global_splits,
          part_o, part_m, part_l, av);
      if (global_splits > 1)
        flash_decode_stage2<<<Q_HEADS, HEAD_DIM, 0, stream>>>(part_o, part_m, part_l, sinks, gate, global_splits, av);
    } else {
      qkv_prep_write_fused<false><<<Q_HEADS + 2 * KV_HEADS, HEAD_DIM, 0, stream>>>(
          q, bf(ap + "q_l2_clip.scale"), rel, bf(ap + "rel_l2_clip.scale"), !local,
          k, v,
          ksw.is_f32 ? nullptr : static_cast<const uint16_t *>(ksw.ptr),
          ksw.is_f32 ? static_cast<const float *>(ksw.ptr) : nullptr,
          vsw.is_f32 ? nullptr : static_cast<const uint16_t *>(vsw.ptr),
          vsw.is_f32 ? static_cast<const float *>(vsw.ptr) : nullptr,
          local ? nullptr : kt, local ? nullptr : vt, tv.kh, tv.vh, pos_ptr,
          tv.k_data, nullptr, tv.v_data, nullptr, tv.cap);
      if (local) {
        flash_decode_gqa3_stage1<false, true><<<dim3(KV_HEADS, local_splits), 128, 0, stream>>>(
            q, rel, bf(ap + "rel_logits_proj.proj"), sinks, gate,
            tv.k_data, nullptr, tv.v_data, nullptr, tv.cap, pos_ptr, local_splits,
            part_o, part_m, part_l, av);
        flash_decode_stage2<<<Q_HEADS, HEAD_DIM, 0, stream>>>(part_o, part_m, part_l, sinks, gate, local_splits, av);
      } else {
        flash_decode_gqa3_stage1<false, false><<<dim3(KV_HEADS, global_splits), 128, 0, stream>>>(
            q, rel, bf(ap + "rel_logits_proj.proj"), sinks, gate,
            tv.k_data, nullptr, tv.v_data, nullptr, tv.cap, pos_ptr, global_splits,
            part_o, part_m, part_l, av);
        if (global_splits > 1)
          flash_decode_stage2<<<Q_HEADS, HEAD_DIM, 0, stream>>>(part_o, part_m, part_l, sinks, gate, global_splits, av);
      }
    }
  }

  void launch_trellis_gu(int layer) {
    if (use_l1_lut) {
      trellis_moe_gemv_kcache<D, false, 128, false><<<dim3(D / 128, TOP), 128, 0, stream>>>(
          gu_meta_dev[layer], routed_ids, normed,
          tables_dev[2], tables_dev[3], tables_dev[4], tables_dev[5], gu);
    } else if (exact_f32_lut) {
      size_t sm = std::max<size_t>(4096 * sizeof(float2), (512u << (gu_max_bits[layer] - 1)) * sizeof(float));
      trellis_moe_gemv_pair2_kcache<D, false, 128, false><<<dim3(D / 128, TOP), 128, sm, stream>>>(
          gu_meta_dev[layer], routed_ids, normed,
          pair_tbl2_f32_dev, tables_dev[3], tables_dev[4], tables_dev[5], gu);
    } else {
      // This kernel applies the activation itself and writes act; the two above leave it to a launch of its own.
      launch_trellis_pair23<D, false, true>(gu_meta_dev[layer], normed, act);
      return;
    }
    clipped_swiglu_kernel<<<dim3((I_DIM + 127) / 128, TOP), 128, 0, stream>>>(gu, rw, act);
  }

  // One launch of the pair-table trellis kernel for the eight routed experts of a layer.
  // Input: the layer's expert metadata, x and where y goes. With SWIGLU (gate-up only) y is act and
  // the kernel applies the activation itself. A block is 9 waves, so 8 blocks cover an expert's
  // 2304 rows and the grid of 8 x 8 blocks is two rounds of the card's 32 compute units.
  template <int COLS, bool DOWN, bool SWIGLU>
  void launch_trellis_pair23(const TrellisExpertMeta *metas, const float *x, float *y) {
    trellis_moe_gemv_pair23_kcache<COLS, DOWN, SWIGLU><<<dim3(D / TRELLIS_BLOCK_THREADS, TOP), TRELLIS_BLOCK_THREADS, TRELLIS_TABLE_LDS_BYTES, stream>>>(
        metas, routed_ids, x, static_cast<const __half2 *>(pair_tbl2_f16_dev), pair_tbl3_f16_dev,
        tables_dev[4], tables_dev[5], y, rw);
  }

  void launch_trellis_dn(int layer) {
    if (use_l1_lut) {
      trellis_moe_gemv_kcache<I_DIM, true, 128, false><<<dim3(D / 128, TOP), 128, 0, stream>>>(
          dn_meta_dev[layer], routed_ids, act,
          tables_dev[2], tables_dev[3], tables_dev[4], tables_dev[5], down);
    } else if (exact_f32_lut) {
      size_t sm = std::max<size_t>(4096 * sizeof(float2), (512u << (dn_max_bits[layer] - 1)) * sizeof(float));
      trellis_moe_gemv_pair2_kcache<I_DIM, true, 128, false><<<dim3(D / 128, TOP), 128, sm, stream>>>(
          dn_meta_dev[layer], routed_ids, act,
          pair_tbl2_f32_dev, tables_dev[3], tables_dev[4], tables_dev[5], down);
    } else {
      launch_trellis_pair23<I_DIM, true, false>(dn_meta_dev[layer], act, down);
    }
  }

  void issue_step(bool full_logits_only, int global_splits = 8) {
    const int *pos_ptr = &seq->pos;
    embedding_host_lookup<<<(D + 127) / 128, 128, 0, stream>>>(embed_dev_mapped, seq, raw);
    run_rms(raw, bf("embed_norm.weight"), hidden0);
    const float *hidden = hidden0;
    std::vector<const float *> blocks, before_blocks, prev_blocks;
    const float *before = nullptr, *prev = nullptr;

    for (int j = 0; j < NUM_VISITS; ++j) {
      int layer = j < 6 ? j : j < 42 ? 6 + (j - 6) % 12 : j - 24;
      bool local = (layer + 1) % 6 != 0;
      bool msg = (j >= 18 && j < 42);
      VisitKV &tv = visits[j];

      if (j == 6) {
        before_blocks = blocks;
        before = hidden;
      }
      if (j == 18 || j == 30) {
        prev_blocks.assign(blocks.begin() + before_blocks.size() + 1, blocks.end());
        prev = hidden;
        blocks = before_blocks;
        hidden = before;
      }

      std::string p = "layers." + std::to_string(layer) + ".";
      std::string ap = p + "attn.";

      if (msg) {
        int offset = 2 * (layer - 6) * D;
        const float *qm = fp("middle_cycle_cross_pass_queries") + offset;
        const float *kvq = fp("middle_cycle_cross_pass_kv_queries") + offset;
        run_depth_4_with_norm(prev_blocks, prev, qm, kvq, kvq + D, qm + D, msgs, msgs_norm);
        run_depth_with_norm(blocks, hidden, fp("attn_res.attn_queries." + std::to_string(layer - 1)), mixed, mixed_norm, local ? 1 : 3);
        const char *which[] = {"attn", "k", "v"};
        const float *xs[3] = {mixed, local ? mixed : mixed + D, local ? mixed : mixed + 2 * D};
        const float *xns[3] = {mixed_norm, local ? mixed_norm : mixed_norm + D, local ? mixed_norm : mixed_norm + 2 * D};
        const float *ms[3] = {msgs, msgs + D, msgs + 2 * D};
        const float *mns[3] = {msgs_norm, msgs_norm + D, msgs_norm + 2 * D};
        run_control_batched(p, which, 3, xs, ms, xns, mns, ctrl);
        Ptr3 nw = local
            ? Ptr3{{bf(p + "attn_norm.weight"), bf(p + "attn_norm.weight"), bf(p + "attn_norm.weight")}}
            : Ptr3{{bf(p + "q_input_norm.weight"), bf(p + "k_input_norm.weight"), bf(p + "v_input_norm.weight")}};
        rms_norm_batched3_kernel<<<3, 256, 0, stream>>>(ctrl, nw, normed);
      } else if (local) {
        if (!layer) {
          run_rms(hidden, bf(p + "attn_norm.weight"), normed);
        } else {
          Ptr3 nw{{bf(p + "attn_norm.weight"), nullptr, nullptr}};
          run_depth_rms(blocks, hidden, fp("attn_res.attn_queries." + std::to_string(layer - 1)), nw, normed, 1);
        }
      } else {
        Ptr3 nw{{bf(p + "q_input_norm.weight"), bf(p + "k_input_norm.weight"), bf(p + "v_input_norm.weight")}};
        run_depth_rms(blocks, hidden, fp("attn_res.attn_queries." + std::to_string(layer - 1)), nw, normed, 3);
      }
      float *qi = normed;
      float *ki = normed + ((local && !msg) ? 0 : D);
      float *vi = normed + ((local && !msg) ? 0 : 2 * D);

      if (has_fused_qkvgr[layer]) {
        const auto &sw_sink = small.at(ap + "attn_sink_proj.weight");
        if (!sw_sink.is_f32) {
          launch_dense_packed_qkvgr(fused_qkvgr_local[layer], qi, ki, vi, qkvgr_buf, stream,
                                    static_cast<const uint16_t *>(sw_sink.ptr), sinks);
        } else {
          launch_dense_packed_qkvgr(fused_qkvgr_local[layer], qi, ki, vi, qkvgr_buf, stream);
          run_gemv(ap + "attn_sink_proj.weight", qi, sinks, Q_HEADS, D);
        }
      } else if (has_fused_qgr[layer]) {
        launch_dense_packed(fused_qgr[layer], qi, qkvgr_buf, stream);
        run_gemv(ap + "wk_dv.weight", ki, k, K_DIM, D, 4);
        run_gemv(ap + "wv_dv.weight", vi, v, K_DIM, D, 4);
        run_gemv(ap + "attn_sink_proj.weight", qi, sinks, Q_HEADS, D);
      } else {
        run_gemv(ap + "wq_du.weight", qi, q, Q_DIM, D, 2);
        run_gemv(ap + "wk_dv.weight", ki, k, K_DIM, D, 4);
        run_gemv(ap + "wv_dv.weight", vi, v, K_DIM, D, 4);
        run_gemv(ap + "gate_attn.weight", qi, gate, Q_DIM, D, 2);
        run_gemv(ap + "wr_du.weight", qi, rel, Q_HEADS * REL_DIM, D, 4);
        run_gemv(ap + "attn_sink_proj.weight", qi, sinks, Q_HEADS, D);
      }

      if (!local) {
        run_gemv(ap + "k_sconv.weight_proj", ki, kt, 32, D);
        run_gemv(ap + "v_sconv.weight_proj", vi, vt, 32, D);
      }

      launch_visit_kv_attn(ap, local, tv, pos_ptr, global_splits);

      bool boundary_layer = (layer % 6 == 0);
      launch_wo_and_sconv(ap, p, tv, pos_ptr, boundary_layer ? nullptr : hidden);
      if (boundary_layer)
        blocks.push_back(hidden);

      if (msg) {
        run_depth_with_norm(blocks, ao, fp("attn_res.mlp_queries." + std::to_string(layer)), mlpin, mlpin_norm, 1);
        const char *mw[1] = {"mlp"};
        const float *mxs[1] = {mlpin};
        const float *mxns[1] = {mlpin_norm};
        const float *mms[1] = {msgs + 3 * D};
        const float *mmns[1] = {msgs_norm + 3 * D};
        run_control_batched(p, mw, 1, mxs, mms, mxns, mmns, ctrl);
        run_rms(ctrl, bf(p + "mlp_norm.weight"), normed);
      } else {
        Ptr3 nw{{bf(p + "mlp_norm.weight"), nullptr, nullptr}};
        run_depth_rms(blocks, ao, fp("attn_res.mlp_queries." + std::to_string(layer)), nw, normed, 1);
      }

      run_gemv(p + "mlp.gate.weight", normed, router, NUM_EXPERTS, D);
      route_top8_kernel<<<1, 32, 0, stream>>>(router, fp(p + "mlp.gate.bias"), routed_ids, rw);
      if (routed_ids_by_visit)
        HIP_CK(hipMemcpyAsync(routed_ids_by_visit + j * TOP, routed_ids, TOP * sizeof(int), hipMemcpyDeviceToDevice, stream));

      launch_trellis_gu(layer);
      launch_trellis_dn(layer);

      {
        const auto &sw = small.at(p + "mlp_sconv.weight");
        reduce_sk_conv4_kernel<TOP><<<(D + 127) / 128, 128, 0, stream>>>(
            down,
            sw.is_f32 ? nullptr : static_cast<const uint16_t *>(sw.ptr),
            sw.is_f32 ? static_cast<const float *>(sw.ptr) : nullptr,
            tv.mh, pos_ptr, ao, tv.end);
      }
      hidden = tv.end;
    }

    {
      Ptr3 nw{{bf("norm.weight"), nullptr, nullptr}};
      run_depth_rms(blocks, hidden, fp("attn_res.output_query"), nw, normed, 1);
    }

    if (full_logits_only) {
      run_gemv("unembed.weight", normed, logits, VOCAB, D);
      softcap_logits_kernel<<<(VOCAB + 255) / 256, 256, 0, stream>>>(logits, VOCAB);
    } else {
      const auto &um = dense.at("unembed.weight");
      int n_blocks = (VOCAB + 127) / 128;
      if (um.bits == 5 && um.group == 64)
        dense_unembed_argmax<5, 64><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, normed, argmax_vals, argmax_ids, VOCAB, D);
      else if (um.bits == 5 && um.group == 32)
        dense_unembed_argmax<5, 32><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, normed, argmax_vals, argmax_ids, VOCAB, D);
      else if (um.bits == 6 && um.group == 32)
        dense_unembed_argmax<6, 32><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, normed, argmax_vals, argmax_ids, VOCAB, D);
      else
        dense_unembed_argmax<6, 64><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, normed, argmax_vals, argmax_ids, VOCAB, D);
      final_argmax_advance<<<1, 256, 0, stream>>>(argmax_vals, argmax_ids, n_blocks, seq);
    }
  }

  void build_decode_graph(int global_splits = 8) {
    if (decode_graph) {
      HIP_CK(hipGraphExecDestroy(decode_graph));
      decode_graph = nullptr;
    }
    HIP_CK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    issue_step(false, global_splits);
    hipGraph_t g = nullptr;
    HIP_CK(hipStreamEndCapture(stream, &g));
    HIP_CK(hipGraphInstantiate(&decode_graph, g, nullptr, nullptr, 0));
    HIP_CK(hipGraphDestroy(g));
    HIP_CK(hipStreamSynchronize(stream));
  }

  void run_profile(int global_splits = 8, int n_iters = 20) {
    // Detailed per-stage GPU timing across all 48 visits + unembed (averages over n_iters tokens)
    const char *names[] = {
      "embed+norm", "depth+ctrl+norm", "attn_qkv_proj", "kv_conv+headnorm+flash",
      "wo_ud+attn_sconv", "mlp_depth+ctrl+norm", "router", "trellis_gate_up+swiglu",
      nullptr, "trellis_down", "combine+mlp_sconv", "unembed_argmax"
    };
    double acc_ms[12] = {};
    hipEvent_t ev0, ev1;
    HIP_CK(hipEventCreate(&ev0));
    HIP_CK(hipEventCreate(&ev1));
    auto rec = [&](int idx, auto &&fn) {
      HIP_CK(hipEventRecord(ev0, stream));
      fn();
      HIP_CK(hipEventRecord(ev1, stream));
      HIP_CK(hipEventSynchronize(ev1));
      float ms = 0.0f;
      HIP_CK(hipEventElapsedTime(&ms, ev0, ev1));
      acc_ms[idx] += ms;
    };

    for (int it = 0; it < n_iters; ++it) {
      const int *pos_ptr = &seq->pos;
      const float *hidden = hidden0;
      std::vector<const float *> blocks, before_blocks, prev_blocks;
      const float *before = nullptr, *prev = nullptr;
      rec(0, [&]() {
        embedding_host_lookup<<<(D + 127) / 128, 128, 0, stream>>>(embed_dev_mapped, seq, raw);
        run_rms(raw, bf("embed_norm.weight"), hidden0);
      });
      for (int j = 0; j < NUM_VISITS; ++j) {
        int layer = j < 6 ? j : j < 42 ? 6 + (j - 6) % 12 : j - 24;
        bool local = (layer + 1) % 6 != 0;
        bool msg = (j >= 18 && j < 42);
        VisitKV &tv = visits[j];
        if (j == 6) { before_blocks = blocks; before = hidden; }
        if (j == 18 || j == 30) {
          prev_blocks.assign(blocks.begin() + before_blocks.size() + 1, blocks.end());
          prev = hidden; blocks = before_blocks; hidden = before;
        }
        std::string p = "layers." + std::to_string(layer) + ".";
        std::string ap = p + "attn.";
        rec(1, [&]() {
          if (msg) {
            int offset = 2 * (layer - 6) * D;
            const float *qm = fp("middle_cycle_cross_pass_queries") + offset;
            const float *kvq = fp("middle_cycle_cross_pass_kv_queries") + offset;
            run_depth_4_with_norm(prev_blocks, prev, qm, kvq, kvq + D, qm + D, msgs, msgs_norm);
            run_depth_with_norm(blocks, hidden, fp("attn_res.attn_queries." + std::to_string(layer - 1)), mixed, mixed_norm, local ? 1 : 3);
            const char *which[] = {"attn", "k", "v"};
            const float *xs[3] = {mixed, local ? mixed : mixed + D, local ? mixed : mixed + 2 * D};
            const float *xns[3] = {mixed_norm, local ? mixed_norm : mixed_norm + D, local ? mixed_norm : mixed_norm + 2 * D};
            const float *ms[3] = {msgs, msgs + D, msgs + 2 * D};
            const float *mns[3] = {msgs_norm, msgs_norm + D, msgs_norm + 2 * D};
            run_control_batched(p, which, 3, xs, ms, xns, mns, ctrl);
            Ptr3 nw = local
                ? Ptr3{{bf(p + "attn_norm.weight"), bf(p + "attn_norm.weight"), bf(p + "attn_norm.weight")}}
                : Ptr3{{bf(p + "q_input_norm.weight"), bf(p + "k_input_norm.weight"), bf(p + "v_input_norm.weight")}};
            rms_norm_batched3_kernel<<<3, 256, 0, stream>>>(ctrl, nw, normed);
          } else if (local) {
            if (!layer) {
              run_rms(hidden, bf(p + "attn_norm.weight"), normed);
            } else {
              Ptr3 nw{{bf(p + "attn_norm.weight"), nullptr, nullptr}};
              run_depth_rms(blocks, hidden, fp("attn_res.attn_queries." + std::to_string(layer - 1)), nw, normed, 1);
            }
          } else {
            Ptr3 nw{{bf(p + "q_input_norm.weight"), bf(p + "k_input_norm.weight"), bf(p + "v_input_norm.weight")}};
            run_depth_rms(blocks, hidden, fp("attn_res.attn_queries." + std::to_string(layer - 1)), nw, normed, 3);
          }
        });
        float *qi = normed, *ki = normed + ((local && !msg) ? 0 : D), *vi = normed + ((local && !msg) ? 0 : 2 * D);
        rec(2, [&]() {
          if (has_fused_qkvgr[layer]) {
            const auto &sw_sink = small.at(ap + "attn_sink_proj.weight");
            if (!sw_sink.is_f32) {
              launch_dense_packed_qkvgr(fused_qkvgr_local[layer], qi, ki, vi, qkvgr_buf, stream,
                                        static_cast<const uint16_t *>(sw_sink.ptr), sinks);
            } else {
              launch_dense_packed_qkvgr(fused_qkvgr_local[layer], qi, ki, vi, qkvgr_buf, stream);
              run_gemv(ap + "attn_sink_proj.weight", qi, sinks, Q_HEADS, D);
            }
          } else if (has_fused_qgr[layer]) {
            launch_dense_packed(fused_qgr[layer], qi, qkvgr_buf, stream);
            run_gemv(ap + "wk_dv.weight", ki, k, K_DIM, D, 4);
            run_gemv(ap + "wv_dv.weight", vi, v, K_DIM, D, 4);
            run_gemv(ap + "attn_sink_proj.weight", qi, sinks, Q_HEADS, D);
          } else {
            run_gemv(ap + "wq_du.weight", qi, q, Q_DIM, D, 2);
            run_gemv(ap + "wk_dv.weight", ki, k, K_DIM, D, 4);
            run_gemv(ap + "wv_dv.weight", vi, v, K_DIM, D, 4);
            run_gemv(ap + "gate_attn.weight", qi, gate, Q_DIM, D, 2);
            run_gemv(ap + "wr_du.weight", qi, rel, Q_HEADS * REL_DIM, D, 4);
            run_gemv(ap + "attn_sink_proj.weight", qi, sinks, Q_HEADS, D);
          }
          if (!local) {
            run_gemv(ap + "k_sconv.weight_proj", ki, kt, 32, D);
            run_gemv(ap + "v_sconv.weight_proj", vi, vt, 32, D);
          }
        });
        rec(3, [&]() {
          launch_visit_kv_attn(ap, local, tv, pos_ptr, global_splits);
        });
        bool boundary_layer = (layer % 6 == 0);
        rec(4, [&]() {
          launch_wo_and_sconv(ap, p, tv, pos_ptr, boundary_layer ? nullptr : hidden);
        });
        if (boundary_layer) blocks.push_back(hidden);
        rec(5, [&]() {
          if (msg) {
            run_depth_with_norm(blocks, ao, fp("attn_res.mlp_queries." + std::to_string(layer)), mlpin, mlpin_norm, 1);
            const char *mw[1] = {"mlp"};
            const float *mxs[1] = {mlpin};
            const float *mxns[1] = {mlpin_norm};
            const float *mms[1] = {msgs + 3 * D};
            const float *mmns[1] = {msgs_norm + 3 * D};
            run_control_batched(p, mw, 1, mxs, mms, mxns, mmns, ctrl);
            run_rms(ctrl, bf(p + "mlp_norm.weight"), normed);
          } else {
            Ptr3 nw{{bf(p + "mlp_norm.weight"), nullptr, nullptr}};
            run_depth_rms(blocks, ao, fp("attn_res.mlp_queries." + std::to_string(layer)), nw, normed, 1);
          }
        });
        rec(6, [&]() {
          run_gemv(p + "mlp.gate.weight", normed, router, NUM_EXPERTS, D);
          route_top8_kernel<<<1, 32, 0, stream>>>(router, fp(p + "mlp.gate.bias"), routed_ids, rw);
        });
        rec(7, [&]() { launch_trellis_gu(layer); });
        rec(9, [&]() { launch_trellis_dn(layer); });
        rec(10, [&]() {
          const auto &sw = small.at(p + "mlp_sconv.weight");
          reduce_sk_conv4_kernel<TOP><<<(D + 127) / 128, 128, 0, stream>>>(
              down,
              sw.is_f32 ? nullptr : static_cast<const uint16_t *>(sw.ptr),
              sw.is_f32 ? static_cast<const float *>(sw.ptr) : nullptr,
              tv.mh, pos_ptr, ao, tv.end);
        });
        hidden = tv.end;
      }
      rec(11, [&]() {
        Ptr3 nw{{bf("norm.weight"), nullptr, nullptr}};
        run_depth_rms(blocks, hidden, fp("attn_res.output_query"), nw, normed, 1);
        const auto &um = dense.at("unembed.weight");
        int n_blocks = (VOCAB + 127) / 128;
        if (um.bits == 5 && um.group == 64) dense_unembed_argmax<5, 64><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, normed, argmax_vals, argmax_ids, VOCAB, D);
        else if (um.bits == 5 && um.group == 32) dense_unembed_argmax<5, 32><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, normed, argmax_vals, argmax_ids, VOCAB, D);
        else dense_unembed_argmax<6, 32><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, normed, argmax_vals, argmax_ids, VOCAB, D);
        final_argmax_advance<<<1, 256, 0, stream>>>(argmax_vals, argmax_ids, n_blocks, seq);
      });
    }
    HIP_CK(hipEventDestroy(ev0));
    HIP_CK(hipEventDestroy(ev1));
    double tot = 0.0;
    for (int i = 0; i < 12; ++i) tot += acc_ms[i] / n_iters;
    printf("\n=== PER-STAGE GPU PROFILE (avg over %d tokens, sum=%.2f ms) ===\n", n_iters, tot);
    for (int i = 0; i < 12; ++i)
      if (names[i])
        printf("  %-24s : %6.3f ms (%5.1f%%)\n", names[i], acc_ms[i] / n_iters, 100.0 * (acc_ms[i] / n_iters) / tot);
    fflush(stdout);
  }

  void run_steps_graphed(int n_steps) {
    for (int s = 0; s < n_steps; ++s)
      HIP_CK(hipGraphLaunch(decode_graph, stream));
    HIP_CK(hipStreamSynchronize(stream));
  }

  // Which bit widths the router actually sends tokens to while decoding.
  // Input: the prompt, how many tokens to generate after it, the split count of a decode step.
  // Output: a table on stdout of routed expert slots by bit width, for gate-up and down, with the
  // megabytes of trellis words a token reads on average. It steps one token at a time outside the
  // graph so each visit's routed ids can be copied aside; it is a measurement, not a fast path.
  void run_route_stats(const std::vector<int> &prompt, int gen_tokens, int global_splits) {
    routed_ids_by_visit = dev_alloc<int>(size_t(NUM_VISITS) * TOP, stream);
    reset_state(prompt);
    long slots_by_bits[2][6] = {};
    double megabytes = 0.0;
    std::vector<int> host_ids(size_t(NUM_VISITS) * TOP);
    const int total_steps = int(prompt.size()) + gen_tokens;
    for (int step = 0; step < total_steps; ++step) {
      issue_step(false, global_splits);
      HIP_CK(hipMemcpyAsync(host_ids.data(), routed_ids_by_visit, host_ids.size() * sizeof(int), hipMemcpyDeviceToHost, stream));
      HIP_CK(hipStreamSynchronize(stream));
      if (step < int(prompt.size()))
        continue;
      for (int j = 0; j < NUM_VISITS; ++j) {
        int layer = j < 6 ? j : j < 42 ? 6 + (j - 6) % 12 : j - 24;
        for (int s = 0; s < TOP; ++s) {
          int e = host_ids[size_t(j) * TOP + s];
          int gu_bits = gu_bits_host[layer][e], dn_bits = dn_bits_host[layer][e];
          slots_by_bits[0][gu_bits] += 1;
          slots_by_bits[1][dn_bits] += 1;
          megabytes += (double(D) * D * gu_bits + double(D) * I_DIM * dn_bits) / 8e6;
        }
      }
    }
    HIP_CK(hipFree(routed_ids_by_visit));
    routed_ids_by_visit = nullptr;
    const char *part_names[2] = {"gate-up", "down"};
    printf("\n=== ROUTED EXPERTS BY BIT WIDTH (%d decoded tokens, %d visits x %d experts each) ===\n", gen_tokens, NUM_VISITS, TOP);
    for (int part = 0; part < 2; ++part) {
      long total = 0;
      double weighted = 0.0;
      for (int b = 2; b <= 5; ++b) { total += slots_by_bits[part][b]; weighted += double(b) * slots_by_bits[part][b]; }
      printf("  %-8s", part_names[part]);
      for (int b = 2; b <= 5; ++b)
        printf("  %d-bit %5.1f%%", b, 100.0 * slots_by_bits[part][b] / total);
      printf("  | mean %.2f bits\n", weighted / total);
    }
    printf("  trellis words read per token: %.1f MB\n", megabytes / gen_tokens);
    fflush(stdout);
  }

  // How much the P tokens of a drafter verify step share experts, which is what decides how many
  // trellis decodes a step needs.
  // Input: the prompt, how many tokens to decode, the draft length K (so P = K + 1 tokens verified
  // together). Output: a table on stdout. For every visit of every verify step it counts, per
  // expert, how many of the P tokens routed to it, then reports the mean number of decode tiles per
  // visit under three rules: one tile per token and expert (no sharing), tiles of at most two tokens
  // (how the batched kernel grouped them before 2026-11-29), and one tile per distinct expert (what
  // it does). Tiles are also weighted by
  // lookups per weight (one per pair for 2 and 3 bits, one per weight for 4 and 5), since the
  // lookups are what the kernel's time follows.
  void run_batch_route_stats(const std::vector<int> &prompt, int gen_tokens, int mtp_k, int global_splits) {
    batch_routed_ids_by_visit = dev_alloc<int>(size_t(NUM_VISITS) * MAX_BATCH_P * TOP, stream);
    std::vector<int> host_ids(size_t(NUM_VISITS) * MAX_BATCH_P * TOP);
    // [part][rule]: rule 0 no sharing, 1 at most two tokens a tile, 2 one tile per distinct expert.
    double tiles[2][3] = {}, lookup_units[2][3] = {};
    long hits_by_count[MAX_BATCH_P + 1] = {};
    long visits_seen = 0;
    on_verify_step = [&](int P) {
      HIP_CK(hipMemcpy(host_ids.data(), batch_routed_ids_by_visit, host_ids.size() * sizeof(int), hipMemcpyDeviceToHost));
      for (int j = 0; j < NUM_VISITS; ++j) {
        int layer = j < 6 ? j : j < 42 ? 6 + (j - 6) % 12 : j - 24;
        int count[NUM_EXPERTS] = {};
        for (int t = 0; t < P; ++t)
          for (int s = 0; s < TOP; ++s)
            count[host_ids[(size_t(j) * MAX_BATCH_P + t) * TOP + s]] += 1;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
          if (!count[e]) continue;
          hits_by_count[count[e]] += 1;
          const int tiles_by_rule[3] = {count[e], (count[e] + 1) / 2, 1};
          const uint8_t bits_by_part[2] = {gu_bits_host[layer][e], dn_bits_host[layer][e]};
          for (int part = 0; part < 2; ++part)
            for (int rule = 0; rule < 3; ++rule) {
              tiles[part][rule] += tiles_by_rule[rule];
              lookup_units[part][rule] += tiles_by_rule[rule] * (bits_by_part[part] >= 4 ? 2.0 : 1.0);
            }
        }
        visits_seen += 1;
      }
    };
    std::vector<int> ignored_ids;
    // profile_phases makes the loop issue the step outside its graph, where the id copies are issued too.
    MtpStats stats = run_mtp_decode(prompt, gen_tokens, mtp_k, global_splits, ignored_ids, /*profile_phases=*/true);
    on_verify_step = nullptr;
    HIP_CK(hipFree(batch_routed_ids_by_visit));
    batch_routed_ids_by_visit = nullptr;

    printf("\n=== EXPERT SHARING IN THE VERIFY STEP (K=%d, P=%d tokens, %d steps, %.2f tokens accepted per step) ===\n",
           mtp_k, mtp_k + 1, stats.steps, stats.steps ? double(stats.total_emitted) / stats.steps : 0.0);
    long distinct = 0;
    for (int c = 1; c <= MAX_BATCH_P; ++c) distinct += hits_by_count[c];
    printf("  distinct experts per visit by how many of the P tokens routed to them:");
    for (int c = 1; c <= mtp_k + 1; ++c)
      printf("  %d: %.1f%%", c, 100.0 * hits_by_count[c] / distinct);
    printf("\n");
    const char *part_names[2] = {"gate-up", "down"};
    const char *rule_names[3] = {"no sharing", "at most 2 tokens a tile", "one tile per expert"};
    for (int part = 0; part < 2; ++part)
      for (int rule = 0; rule < 3; ++rule)
        printf("  %-8s %-24s %6.2f tiles per visit, %6.2f lookup units (%.2fx the single-token step)\n",
               part_names[part], rule_names[rule], tiles[part][rule] / visits_seen,
               lookup_units[part][rule] / visits_seen,
               (lookup_units[part][rule] / visits_seen) / (lookup_units[part][0] / visits_seen / (mtp_k + 1)));
    fflush(stdout);
  }

  // Steady-state cost of every kernel in a real captured graph, one node at a time.
  // Input: a name for the table, a function that issues the launches to capture (the plain decode
  // step, or the drafter's draft-and-verify step), how many copies of a node are chained into its
  // private graph, and how many times that graph is launched while the clock runs.
  // Output: a table on stdout, one line per kernel name, summed over the nodes that run it.
  // The per-stage profile above synchronises after every stage, which adds a wait of its own to
  // every small kernel; here a node is replayed back to back and synchronised once, so what is
  // timed is what the node costs inside the graph. It assumes replaying a node on its own inputs
  // is harmless, which holds for timing: the values may drift, the work per launch does not.
  void run_node_profile(const char *graph_name, const std::function<void()> &issue_launches,
                        int copies_per_graph, int timed_launches) {
    HIP_CK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    issue_launches();
    hipGraph_t captured = nullptr;
    HIP_CK(hipStreamEndCapture(stream, &captured));
    size_t node_count = 0;
    HIP_CK(hipGraphGetNodes(captured, nullptr, &node_count));
    std::vector<hipGraphNode_t> nodes(node_count);
    HIP_CK(hipGraphGetNodes(captured, nodes.data(), &node_count));

    struct KernelCost {
      double microseconds = 0.0;
      int nodes = 0;
      size_t waves = 0;
    };
    std::map<std::string, KernelCost> cost_by_kernel;
    double graph_microseconds = 0.0;

    for (size_t i = 0; i < node_count; ++i) {
      hipGraphNodeType type;
      HIP_CK(hipGraphNodeGetType(nodes[i], &type));
      if (type != hipGraphNodeTypeKernel)
        continue;
      hipKernelNodeParams params{};
      HIP_CK(hipGraphKernelNodeGetParams(nodes[i], &params));

      // A private graph holding this one node chained after itself.
      hipGraph_t repeated = nullptr;
      HIP_CK(hipGraphCreate(&repeated, 0));
      hipGraphNode_t previous = nullptr;
      for (int c = 0; c < copies_per_graph; ++c) {
        hipGraphNode_t added = nullptr;
        HIP_CK(hipGraphAddKernelNode(&added, repeated, previous ? &previous : nullptr, previous ? 1 : 0, &params));
        previous = added;
      }
      hipGraphExec_t exec = nullptr;
      HIP_CK(hipGraphInstantiate(&exec, repeated, nullptr, nullptr, 0));
      HIP_CK(hipGraphLaunch(exec, stream));
      HIP_CK(hipStreamSynchronize(stream));

      auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < timed_launches; ++r)
        HIP_CK(hipGraphLaunch(exec, stream));
      HIP_CK(hipStreamSynchronize(stream));
      double microseconds = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() /
                            (double(copies_per_graph) * timed_launches);
      HIP_CK(hipGraphExecDestroy(exec));
      HIP_CK(hipGraphDestroy(repeated));

      // The node's function is the host-side stub of the kernel, so the dynamic symbol table names it.
      std::string name = "?";
      Dl_info info{};
      if (dladdr(params.func, &info) && info.dli_sname) {
        int status = 0;
        char *demangled = abi::__cxa_demangle(info.dli_sname, nullptr, nullptr, &status);
        name = (status == 0 && demangled) ? demangled : info.dli_sname;
        std::free(demangled);
        // Keep the kernel's name and template arguments, drop its parameter list.
        size_t paren = name.find('(');
        if (paren != std::string::npos) name.resize(paren);
        if (name.rfind("void ", 0) == 0) name.erase(0, 5);
      }
      KernelCost &cost = cost_by_kernel[name];
      cost.microseconds += microseconds;
      cost.nodes += 1;
      cost.waves += size_t(params.gridDim.x) * params.gridDim.y * params.gridDim.z *
                    ((size_t(params.blockDim.x) * params.blockDim.y * params.blockDim.z + 31) / 32);
      graph_microseconds += microseconds;
    }
    HIP_CK(hipGraphDestroy(captured));

    std::vector<std::pair<std::string, KernelCost>> sorted(cost_by_kernel.begin(), cost_by_kernel.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const auto &a, const auto &b) { return a.second.microseconds > b.second.microseconds; });
    printf("\n=== PER-NODE STEADY-STATE PROFILE of %s (%zu nodes, sum=%.3f ms per launch of the graph) ===\n",
           graph_name, node_count, graph_microseconds / 1e3);
    printf("  %9s %6s %5s %9s %9s  %s\n", "ms/graph", "share", "nodes", "us/node", "waves", "kernel");
    for (const auto &entry : sorted)
      printf("  %9.3f %5.1f%% %5d %9.2f %9zu  %s\n",
             entry.second.microseconds / 1e3, 100.0 * entry.second.microseconds / graph_microseconds,
             entry.second.nodes, entry.second.microseconds / entry.second.nodes,
             entry.second.waves / entry.second.nodes, entry.first.c_str());
    fflush(stdout);
  }

  // ======================================================================================
  // Batched P-Token (P = 1..8) Forward + Exact Rollback Commit + 3L DSpark MTP Speculative Decode
  // ======================================================================================

  void run_small_gemm_batch(const std::string &name, const float *x, float *y, int P, int rows, int cols) {
    const auto &sw = small.at(name);
    if (sw.is_f32) {
      const float *w = static_cast<const float *>(sw.ptr);
      switch (P) {
        case 1: f32_gemm_batch_kernel<1><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 2: f32_gemm_batch_kernel<2><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 3: f32_gemm_batch_kernel<3><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 4: f32_gemm_batch_kernel<4><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 5: f32_gemm_batch_kernel<5><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 6: f32_gemm_batch_kernel<6><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 7: f32_gemm_batch_kernel<7><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 8: f32_gemm_batch_kernel<8><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
      }
    } else {
      const uint16_t *w = static_cast<const uint16_t *>(sw.ptr);
      switch (P) {
        case 1: bf16_gemm_batch_kernel<1><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 2: bf16_gemm_batch_kernel<2><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 3: bf16_gemm_batch_kernel<3><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 4: bf16_gemm_batch_kernel<4><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 5: bf16_gemm_batch_kernel<5><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 6: bf16_gemm_batch_kernel<6><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 7: bf16_gemm_batch_kernel<7><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
        case 8: bf16_gemm_batch_kernel<8><<<rows, 128, 0, stream>>>(w, x, y, rows, cols); break;
      }
    }
  }

  void run_control_batch(const std::string &p, const char *const *which, int n_ctrl,
                         const float *const *xs, const float *const *ms,
                         const float *const *xns, const float *const *mns,
                         float *out_base, int P) {
    CtrlBatchArgs args{};
    for (int a = 0; a < n_ctrl; ++a) {
      std::string pref = p + "controllers." + which[a] + ".";
      const auto &dw = small.at(pref + "down_weight");
      const auto &fw = small.at(pref + "forget_weight");
      const auto &gw = small.at(pref + "gain_weight");
      args.x[a] = xs[a]; args.m[a] = ms[a];
      args.xn[a] = xns[a]; args.mn[a] = mns[a];
      args.down_w[a] = dw.ptr; args.down_f32[a] = dw.is_f32;
      args.fg_w[a] = fw.ptr;   args.fg_f32[a] = fw.is_f32;
      args.gg_w[a] = gw.ptr;   args.gg_f32[a] = gw.is_f32;
    }
    dim3 g_dn(64, n_ctrl);
    dim3 g_fg((D + 63) / 64, n_ctrl);
    switch (P) {
      case 1: ctrl_down_batch_kernel<1><<<g_dn, 128, 0, stream>>>(args, b_rank); ctrl_fg_blend_batch_kernel<1><<<g_fg, 64, 0, stream>>>(args, b_rank, out_base); break;
      case 2: ctrl_down_batch_kernel<2><<<g_dn, 128, 0, stream>>>(args, b_rank); ctrl_fg_blend_batch_kernel<2><<<g_fg, 64, 0, stream>>>(args, b_rank, out_base); break;
      case 3: ctrl_down_batch_kernel<3><<<g_dn, 128, 0, stream>>>(args, b_rank); ctrl_fg_blend_batch_kernel<3><<<g_fg, 64, 0, stream>>>(args, b_rank, out_base); break;
      case 4: ctrl_down_batch_kernel<4><<<g_dn, 128, 0, stream>>>(args, b_rank); ctrl_fg_blend_batch_kernel<4><<<g_fg, 64, 0, stream>>>(args, b_rank, out_base); break;
      case 5: ctrl_down_batch_kernel<5><<<g_dn, 128, 0, stream>>>(args, b_rank); ctrl_fg_blend_batch_kernel<5><<<g_fg, 64, 0, stream>>>(args, b_rank, out_base); break;
      case 6: ctrl_down_batch_kernel<6><<<g_dn, 128, 0, stream>>>(args, b_rank); ctrl_fg_blend_batch_kernel<6><<<g_fg, 64, 0, stream>>>(args, b_rank, out_base); break;
      case 7: ctrl_down_batch_kernel<7><<<g_dn, 128, 0, stream>>>(args, b_rank); ctrl_fg_blend_batch_kernel<7><<<g_fg, 64, 0, stream>>>(args, b_rank, out_base); break;
      case 8: ctrl_down_batch_kernel<8><<<g_dn, 128, 0, stream>>>(args, b_rank); ctrl_fg_blend_batch_kernel<8><<<g_fg, 64, 0, stream>>>(args, b_rank, out_base); break;
    }
  }

  // The batched form of launch_trellis_pair23: one launch for the P tokens' routed experts, grouped
  // into tiles by route_and_group_batch_kernel. The grid has room for the most tiles there can be,
  // P * 8; a block past the plan's tile count returns at once.
  template <int COLS, bool DOWN>
  void launch_trellis_pair23_batch(const TrellisExpertMeta *metas, const float *x, float *y, int P) {
    trellis_moe_gemm_pair23_batch<COLS, DOWN><<<dim3(D / TRELLIS_BLOCK_THREADS, P * TOP), TRELLIS_BLOCK_THREADS, TRELLIS_TABLE_LDS_BYTES, stream>>>(
        metas, batch_plan_dev, x, static_cast<const __half2 *>(pair_tbl2_f16_dev), pair_tbl3_f16_dev,
        tables_dev[4], tables_dev[5], y);
  }

  // wo_ud for the P tokens, then the attention sconv with its residual into b_ao.
  void launch_wo_and_sconv_batch(const std::string &ap, const std::string &p, VisitKV &tv, int P,
                                 const int *start_pos_ptr, const float *residual) {
    auto dit = dense.find(ap + "wo_ud.weight");
    const auto &sw = small.at(p + "attn_sconv.weight");
    const uint16_t *sconv_bf16 = sw.is_f32 ? nullptr : static_cast<const uint16_t *>(sw.ptr);
    const float *sconv_f32 = sw.is_f32 ? static_cast<const float *>(sw.ptr) : nullptr;
    // How many split-K parts wo_ud is computed in (as issue_step does); 0 when it is computed whole.
    const int wo_parts = (dit == dense.end()) ? 0
        : ((dit->second.cols / dit->second.group) % 8 == 0) ? 8
        : ((dit->second.cols / dit->second.group) % 4 == 0) ? 4 : 0;
    if (wo_parts == 8) {
      launch_dense_packed_splitk_batch<8>(dit->second, b_av, b_wo_part, P, stream);
#define INKLING_LAUNCH_SUM_CONV(BATCH) sum_conv4_batch_kernel<8, BATCH><<<(D + 127) / 128, 128, 0, stream>>>( \
      b_wo_part, sconv_bf16, sconv_f32, tv.ah, tv.ah_step, start_pos_ptr, residual, b_ao)
      INKLING_FOR_BATCH_SIZE(P, INKLING_LAUNCH_SUM_CONV)
#undef INKLING_LAUNCH_SUM_CONV
    } else if (wo_parts == 4) {
      launch_dense_packed_splitk_batch<4>(dit->second, b_av, b_wo_part, P, stream);
#define INKLING_LAUNCH_SUM_CONV(BATCH) sum_conv4_batch_kernel<4, BATCH><<<(D + 127) / 128, 128, 0, stream>>>( \
      b_wo_part, sconv_bf16, sconv_f32, tv.ah, tv.ah_step, start_pos_ptr, residual, b_ao)
      INKLING_FOR_BATCH_SIZE(P, INKLING_LAUNCH_SUM_CONV)
#undef INKLING_LAUNCH_SUM_CONV
    } else {
      if (dit != dense.end()) launch_dense_packed_batch(dit->second, b_av, b_ao_raw, P, stream);
      else run_small_gemm_batch(ap + "wo_ud.weight", b_av, b_ao_raw, P, D, Q_DIM);
      conv4_batch_kernel<<<dim3((D + 127) / 128, P), 128, 0, stream>>>(
          b_ao_raw, sconv_bf16, sconv_f32, tv.ah, tv.ah_step, start_pos_ptr, residual, b_ao);
    }
  }

  // The router's logits for the P tokens, their top eight experts each, and the tile plan.
  void launch_route_and_group_batch(const std::string &p, int P) {
    run_small_gemm_batch(p + "mlp.gate.weight", b_normed, b_router, P, NUM_EXPERTS, D);
    const float *gate_bias = fp(p + "mlp.gate.bias");
#define INKLING_LAUNCH_ROUTE_AND_GROUP(BATCH) \
  route_and_group_batch_kernel<BATCH><<<1, 256, 0, stream>>>(b_router, gate_bias, b_routed_ids, b_rw, batch_plan_dev)
    INKLING_FOR_BATCH_SIZE(P, INKLING_LAUNCH_ROUTE_AND_GROUP)
#undef INKLING_LAUNCH_ROUTE_AND_GROUP
  }

  // The eight expert outputs of each token summed, the MLP sconv, and b_ao as residual: the visit's end.
  void launch_expert_sum_and_sconv_batch(const std::string &p, VisitKV &tv, int P, const int *start_pos_ptr) {
    const auto &sw = small.at(p + "mlp_sconv.weight");
    const uint16_t *sconv_bf16 = sw.is_f32 ? nullptr : static_cast<const uint16_t *>(sw.ptr);
    const float *sconv_f32 = sw.is_f32 ? static_cast<const float *>(sw.ptr) : nullptr;
#define INKLING_LAUNCH_SUM_CONV(BATCH) sum_conv4_batch_kernel<TOP, BATCH><<<(D + 127) / 128, 128, 0, stream>>>( \
    b_down, sconv_bf16, sconv_f32, tv.mh, tv.mh_step, start_pos_ptr, b_ao, tv.end)
    INKLING_FOR_BATCH_SIZE(P, INKLING_LAUNCH_SUM_CONV)
#undef INKLING_LAUNCH_SUM_CONV
  }

  void launch_trellis_gu_batch(int layer, int P) {
    if (!exact_f32_lut && !use_l1_lut) {
      // The batched kernel leaves the activation to clipped_swiglu_kernel: applying it inside, as the
      // single-token kernel does, measured no faster (drafter K=2: 85.9 tok/s inside, 86.8 and 87.8 outside).
      launch_trellis_pair23_batch<D, false>(gu_meta_dev[layer], b_normed, b_gu, P);
    } else {
      for (int t = 0; t < P; ++t) {
        if (use_l1_lut) {
          trellis_moe_gemv_kcache<D, false, 128, false><<<dim3(D / 128, TOP), 128, 0, stream>>>(
              gu_meta_dev[layer], b_routed_ids + t * TOP, b_normed + size_t(t) * D,
              tables_dev[2], tables_dev[3], tables_dev[4], tables_dev[5], b_gu + size_t(t * TOP) * D);
        } else {
          size_t sm = std::max<size_t>(4096 * sizeof(float2), (512u << (gu_max_bits[layer] - 1)) * sizeof(float));
          trellis_moe_gemv_pair2_kcache<D, false, 128, false><<<dim3(D / 128, TOP), 128, sm, stream>>>(
              gu_meta_dev[layer], b_routed_ids + t * TOP, b_normed + size_t(t) * D,
              pair_tbl2_f32_dev, tables_dev[3], tables_dev[4], tables_dev[5], b_gu + size_t(t * TOP) * D);
        }
      }
    }
    clipped_swiglu_kernel<<<dim3((I_DIM + 127) / 128, P * TOP), 128, 0, stream>>>(b_gu, b_rw, b_act);
  }

  void launch_trellis_dn_batch(int layer, int P) {
    if (!exact_f32_lut && !use_l1_lut) {
      launch_trellis_pair23_batch<I_DIM, true>(dn_meta_dev[layer], b_act, b_down, P);
    } else {
      for (int t = 0; t < P; ++t) {
        if (use_l1_lut) {
          trellis_moe_gemv_kcache<I_DIM, true, 128, false><<<dim3(D / 128, TOP), 128, 0, stream>>>(
              dn_meta_dev[layer], b_routed_ids + t * TOP, b_act + size_t(t * TOP) * I_DIM,
              tables_dev[2], tables_dev[3], tables_dev[4], tables_dev[5], b_down + size_t(t * TOP) * D);
        } else {
          size_t sm = std::max<size_t>(4096 * sizeof(float2), (512u << (dn_max_bits[layer] - 1)) * sizeof(float));
          trellis_moe_gemv_pair2_kcache<I_DIM, true, 128, false><<<dim3(D / 128, TOP), 128, sm, stream>>>(
              dn_meta_dev[layer], b_routed_ids + t * TOP, b_act + size_t(t * TOP) * I_DIM,
              pair_tbl2_f32_dev, tables_dev[3], tables_dev[4], tables_dev[5], b_down + size_t(t * TOP) * D);
        }
      }
    }
  }

  void commit_conv_histories_dev(int n_commit, const int *start_pos_ptr) {
    commit_conv_histories_kernel<<<dim3(NUM_VISITS, (D + 255) / 256), 256, 0, stream>>>(
        conv_descs_dev, start_pos_ptr, n_commit);
  }

  void commit_conv_histories(int n_commit, int start_pos) {
    HIP_CK(hipMemcpyAsync(b_start_pos, &start_pos, sizeof(int), hipMemcpyHostToDevice, stream));
    commit_conv_histories_dev(n_commit, b_start_pos);
  }

  // Graph-capturable batched P-token (1 <= P <= 8) forward over `b_tok_ids[0..P-1]` at `[*start_pos_ptr .. +P-1]`.
  // Leaves committed conv histories UNTOUCHED (call `commit_conv_histories_dev(n_commit, start_pos_ptr)` after verify!).
  void issue_step_batch_dev(int P, const int *start_pos_ptr, bool capture_taps, bool compute_logits, int global_splits = 16) {
    embedding_norm_batch_kernel<<<P, 256, 0, stream>>>(embed_dev_mapped, b_tok_ids, bf("embed_norm.weight"), b_hidden0);
    const float *hidden = b_hidden0;
    std::vector<const float *> blocks, before_blocks, prev_blocks;
    const float *before = nullptr, *prev = nullptr;
    constexpr size_t PLANE_D = size_t(MAX_BATCH_P) * D;

    for (int j = 0; j < NUM_VISITS; ++j) {
      int layer = j < 6 ? j : j < 42 ? 6 + (j - 6) % 12 : j - 24;
      bool local = (layer + 1) % 6 != 0;
      bool msg = (j >= 18 && j < 42);
      VisitKV &tv = visits[j];

      if (j == 6) { before_blocks = blocks; before = hidden; }
      if (j == 18 || j == 30) {
        prev_blocks.assign(blocks.begin() + before_blocks.size() + 1, blocks.end());
        prev = hidden; blocks = before_blocks; hidden = before;
      }

      std::string p = "layers." + std::to_string(layer) + ".";
      std::string ap = p + "attn.";

      DepthSources ds_cur{};
      for (auto ptr : blocks) ds_cur.v[ds_cur.count++] = ptr;
      ds_cur.v[ds_cur.count++] = hidden;

      if (msg) {
        DepthSources ds_prev{};
        for (auto ptr : prev_blocks) ds_prev.v[ds_prev.count++] = ptr;
        ds_prev.v[ds_prev.count++] = prev;
        int offset = 2 * (layer - 6) * D;
        const float *qm = fp("middle_cycle_cross_pass_queries") + offset;
        const float *kvq = fp("middle_cycle_cross_pass_kv_queries") + offset;
        DepthQueries4 qs{{qm, kvq, kvq + D, qm + D}};
        depth_mix_4_with_norm_batch_kernel<<<dim3(4, P), 256, 0, stream>>>(ds_prev, qs, b_msgs, b_msgs_norm);
        depth_mix_with_norm_batch_kernel<<<dim3(local ? 1 : 3, P), 256, 0, stream>>>(
            ds_cur, fp("attn_res.attn_queries." + std::to_string(layer - 1)), b_mixed, b_mixed_norm);
        const char *which[] = {"attn", "k", "v"};
        const float *xs[3] = {b_mixed, local ? b_mixed : b_mixed + PLANE_D, local ? b_mixed : b_mixed + 2 * PLANE_D};
        const float *xns[3] = {b_mixed_norm, local ? b_mixed_norm : b_mixed_norm + PLANE_D, local ? b_mixed_norm : b_mixed_norm + 2 * PLANE_D};
        const float *ms[3] = {b_msgs, b_msgs + PLANE_D, b_msgs + 2 * PLANE_D};
        const float *mns[3] = {b_msgs_norm, b_msgs_norm + PLANE_D, b_msgs_norm + 2 * PLANE_D};
        run_control_batch(p, which, 3, xs, ms, xns, mns, b_ctrl, P);
        Ptr3 nw = local
            ? Ptr3{{bf(p + "attn_norm.weight"), bf(p + "attn_norm.weight"), bf(p + "attn_norm.weight")}}
            : Ptr3{{bf(p + "q_input_norm.weight"), bf(p + "k_input_norm.weight"), bf(p + "v_input_norm.weight")}};
        rms_norm_batch_kernel<<<dim3(3, P), 256, 0, stream>>>(b_ctrl, nw, b_normed);
      } else if (local) {
        if (!layer) {
          Ptr3 nw{{bf(p + "attn_norm.weight"), nullptr, nullptr}};
          rms_norm_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(hidden, nw, b_normed);
        } else {
          Ptr3 nw{{bf(p + "attn_norm.weight"), nullptr, nullptr}};
          depth_mix_rms_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(
              ds_cur, fp("attn_res.attn_queries." + std::to_string(layer - 1)), nw, b_normed);
        }
      } else {
        Ptr3 nw{{bf(p + "q_input_norm.weight"), bf(p + "k_input_norm.weight"), bf(p + "v_input_norm.weight")}};
        depth_mix_rms_batch_kernel<<<dim3(3, P), 256, 0, stream>>>(
            ds_cur, fp("attn_res.attn_queries." + std::to_string(layer - 1)), nw, b_normed);
      }

      const float *qi = b_normed;
      const float *ki = b_normed + ((local && !msg) ? 0 : PLANE_D);
      const float *vi = b_normed + ((local && !msg) ? 0 : 2 * PLANE_D);

      if (has_fused_qkvgr[layer]) {
        const auto &sw_sink = small.at(ap + "attn_sink_proj.weight");
        if (!sw_sink.is_f32) {
          launch_dense_packed_qkvgr_batch(fused_qkvgr_local[layer], qi, ki, vi, b_qkvgr, P, stream,
                                          static_cast<const uint16_t *>(sw_sink.ptr), b_sinks);
        } else {
          launch_dense_packed_qkvgr_batch(fused_qkvgr_local[layer], qi, ki, vi, b_qkvgr, P, stream);
          run_small_gemm_batch(ap + "attn_sink_proj.weight", qi, b_sinks, P, Q_HEADS, D);
        }
      } else {
        for (int t = 0; t < P; ++t) {
          float *dst = b_qkvgr + size_t(t) * QKVGR_STRIDE;
          if (has_fused_qgr[layer]) {
            launch_dense_packed(fused_qgr[layer], qi + size_t(t) * D, dst, stream);
            run_gemv(ap + "wk_dv.weight", ki + size_t(t) * D, dst + 2 * Q_DIM + Q_HEADS * REL_DIM, K_DIM, D, 4);
            run_gemv(ap + "wv_dv.weight", vi + size_t(t) * D, dst + 2 * Q_DIM + Q_HEADS * REL_DIM + K_DIM, K_DIM, D, 4);
          } else {
            run_gemv(ap + "wq_du.weight", qi + size_t(t) * D, dst, Q_DIM, D, 2);
            run_gemv(ap + "gate_attn.weight", qi + size_t(t) * D, dst + Q_DIM, Q_DIM, D, 2);
            run_gemv(ap + "wr_du.weight", qi + size_t(t) * D, dst + 2 * Q_DIM, Q_HEADS * REL_DIM, D, 4);
            run_gemv(ap + "wk_dv.weight", ki + size_t(t) * D, dst + 2 * Q_DIM + Q_HEADS * REL_DIM, K_DIM, D, 4);
            run_gemv(ap + "wv_dv.weight", vi + size_t(t) * D, dst + 2 * Q_DIM + Q_HEADS * REL_DIM + K_DIM, K_DIM, D, 4);
          }
        }
        run_small_gemm_batch(ap + "attn_sink_proj.weight", qi, b_sinks, P, Q_HEADS, D);
      }

      if (!local) {
        run_small_gemm_batch(ap + "k_sconv.weight_proj", ki, b_kt, P, 32, D);
        run_small_gemm_batch(ap + "v_sconv.weight_proj", vi, b_vt, P, 32, D);
      }

      // Causal K/V conv + headnorm + KV cache write + GQA3 Flash-Decoding across P tokens
      {
        const auto &ksw = small.at(ap + "k_sconv." + (local ? "weight" : "static_w"));
        const auto &vsw = small.at(ap + "v_sconv." + (local ? "weight" : "static_w"));
        bool use_q8 = (!local) && (kv_dtype == KvDtype::Q8);
        const int loc_sp = 4;
        const int glb_sp = global_splits;
        if (local) {
          qkv_prep_write_batch<false, true><<<dim3(Q_HEADS + 2 * KV_HEADS, P), HEAD_DIM, 0, stream>>>(
              b_qkvgr, bf(ap + "q_l2_clip.scale"), bf(ap + "rel_l2_clip.scale"),
              ksw.is_f32 ? nullptr : static_cast<const uint16_t *>(ksw.ptr),
              ksw.is_f32 ? static_cast<const float *>(ksw.ptr) : nullptr,
              vsw.is_f32 ? nullptr : static_cast<const uint16_t *>(vsw.ptr),
              vsw.is_f32 ? static_cast<const float *>(vsw.ptr) : nullptr,
              nullptr, nullptr, tv.kh, tv.vh, tv.kh_step, tv.vh_step, start_pos_ptr,
              tv.k_data, nullptr, tv.v_data, nullptr, tv.cap);
          flash_decode_gqa3_batch_stage1<false, true><<<dim3(KV_HEADS, loc_sp, P), 128, 0, stream>>>(
              b_qkvgr, bf(ap + "rel_logits_proj.proj"), b_sinks,
              tv.k_data, nullptr, tv.v_data, nullptr, start_pos_ptr, loc_sp,
              b_part_o, b_part_m, b_part_l, b_av);
          if (loc_sp > 1)
            flash_decode_batch_stage2<<<dim3(Q_HEADS, P), HEAD_DIM, 0, stream>>>(
                b_part_o, b_part_m, b_part_l, b_sinks, b_qkvgr, loc_sp, b_av);
        } else if (use_q8) {
          qkv_prep_write_batch<true, false><<<dim3(Q_HEADS + 2 * KV_HEADS, P), HEAD_DIM, 0, stream>>>(
              b_qkvgr, bf(ap + "q_l2_clip.scale"), bf(ap + "rel_l2_clip.scale"),
              ksw.is_f32 ? nullptr : static_cast<const uint16_t *>(ksw.ptr),
              ksw.is_f32 ? static_cast<const float *>(ksw.ptr) : nullptr,
              vsw.is_f32 ? nullptr : static_cast<const uint16_t *>(vsw.ptr),
              vsw.is_f32 ? static_cast<const float *>(vsw.ptr) : nullptr,
              b_kt, b_vt, tv.kh, tv.vh, tv.kh_step, tv.vh_step, start_pos_ptr,
              tv.k_data, tv.k_scale, tv.v_data, tv.v_scale, tv.cap);
          flash_decode_gqa3_batch_stage1<true, false><<<dim3(KV_HEADS, glb_sp, P), 128, 0, stream>>>(
              b_qkvgr, bf(ap + "rel_logits_proj.proj"), b_sinks,
              tv.k_data, tv.k_scale, tv.v_data, tv.v_scale, start_pos_ptr, glb_sp,
              b_part_o, b_part_m, b_part_l, b_av);
          if (glb_sp > 1)
            flash_decode_batch_stage2<<<dim3(Q_HEADS, P), HEAD_DIM, 0, stream>>>(
                b_part_o, b_part_m, b_part_l, b_sinks, b_qkvgr, glb_sp, b_av);
        } else {
          qkv_prep_write_batch<false, false><<<dim3(Q_HEADS + 2 * KV_HEADS, P), HEAD_DIM, 0, stream>>>(
              b_qkvgr, bf(ap + "q_l2_clip.scale"), bf(ap + "rel_l2_clip.scale"),
              ksw.is_f32 ? nullptr : static_cast<const uint16_t *>(ksw.ptr),
              ksw.is_f32 ? static_cast<const float *>(ksw.ptr) : nullptr,
              vsw.is_f32 ? nullptr : static_cast<const uint16_t *>(vsw.ptr),
              vsw.is_f32 ? static_cast<const float *>(vsw.ptr) : nullptr,
              b_kt, b_vt, tv.kh, tv.vh, tv.kh_step, tv.vh_step, start_pos_ptr,
              tv.k_data, nullptr, tv.v_data, nullptr, tv.cap);
          flash_decode_gqa3_batch_stage1<false, false><<<dim3(KV_HEADS, glb_sp, P), 128, 0, stream>>>(
              b_qkvgr, bf(ap + "rel_logits_proj.proj"), b_sinks,
              tv.k_data, nullptr, tv.v_data, nullptr, start_pos_ptr, glb_sp,
              b_part_o, b_part_m, b_part_l, b_av);
          if (glb_sp > 1)
            flash_decode_batch_stage2<<<dim3(Q_HEADS, P), HEAD_DIM, 0, stream>>>(
                b_part_o, b_part_m, b_part_l, b_sinks, b_qkvgr, glb_sp, b_av);
        }
      }

      // Batched wo_ud (Split-K=8 exact match to issue_step!) + attn_sconv
      bool boundary_layer = (layer % 6 == 0);
      launch_wo_and_sconv_batch(ap, p, tv, P, start_pos_ptr, boundary_layer ? nullptr : hidden);
      if (boundary_layer) blocks.push_back(hidden);

      DepthSources ds_mlp{};
      for (auto ptr : blocks) ds_mlp.v[ds_mlp.count++] = ptr;
      ds_mlp.v[ds_mlp.count++] = b_ao;

      if (msg) {
        depth_mix_with_norm_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(
            ds_mlp, fp("attn_res.mlp_queries." + std::to_string(layer)), b_mlpin, b_mlpin_norm);
        const char *mw[1] = {"mlp"};
        const float *mxs[1] = {b_mlpin};
        const float *mxns[1] = {b_mlpin_norm};
        const float *mms[1] = {b_msgs + 3 * PLANE_D};
        const float *mmns[1] = {b_msgs_norm + 3 * PLANE_D};
        run_control_batch(p, mw, 1, mxs, mms, mxns, mmns, b_ctrl, P);
        Ptr3 nw{{bf(p + "mlp_norm.weight"), nullptr, nullptr}};
        rms_norm_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(b_ctrl, nw, b_normed);
      } else {
        Ptr3 nw{{bf(p + "mlp_norm.weight"), nullptr, nullptr}};
        depth_mix_rms_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(
            ds_mlp, fp("attn_res.mlp_queries." + std::to_string(layer)), nw, b_normed);
      }

      launch_route_and_group_batch(p, P);
      if (batch_routed_ids_by_visit)
        HIP_CK(hipMemcpyAsync(batch_routed_ids_by_visit + size_t(j) * MAX_BATCH_P * TOP, b_routed_ids,
                              size_t(P) * TOP * sizeof(int), hipMemcpyDeviceToDevice, stream));

      launch_trellis_gu_batch(layer, P);
      launch_trellis_dn_batch(layer, P);

      launch_expert_sum_and_sconv_batch(p, tv, P, start_pos_ptr);
      hidden = tv.end;
    }

    // Final output depth mix + norm.weight -> b_normed [P, D]
    {
      DepthSources ds_out{};
      for (auto ptr : blocks) ds_out.v[ds_out.count++] = ptr;
      ds_out.v[ds_out.count++] = hidden;
      Ptr3 nw{{bf("norm.weight"), nullptr, nullptr}};
      depth_mix_rms_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(
          ds_out, fp("attn_res.output_query"), nw, b_normed);
    }

    if (capture_taps) {
      pack_taps_kernel<<<dim3(4, P), 256, 0, stream>>>(
          visits[4].end, visits[22].end, visits[40].end, b_normed, b_taps);
    }

    if (compute_logits) {
      const auto &um = dense.at("unembed.weight");
      const int n_blocks = (VOCAB + 127) / 128;
      launch_dense_unembed_argmax_batch(um, b_normed, b_argmax_vals, b_argmax_ids, P, VOCAB, stream);
      final_argmax_batch_kernel<<<P, 256, 0, stream>>>(b_argmax_vals, b_argmax_ids, n_blocks, b_pred_ids);
    }
  }

  void issue_step_batch(int P, int start_pos, bool capture_taps, bool compute_logits, int global_splits = 16) {
    HIP_CK(hipMemcpyAsync(b_start_pos, &start_pos, sizeof(int), hipMemcpyHostToDevice, stream));
    issue_step_batch_dev(P, b_start_pos, capture_taps, compute_logits, global_splits);
  }

  void ensure_prefill_graph_p8(bool ingest_mtp, int global_splits) {
    int idx = ingest_mtp ? 1 : 0;
    if (prefill_graph_p8[idx]) return;
    HIP_CK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    issue_step_batch_dev(MAX_BATCH_P, b_start_pos, /*capture_taps=*/ingest_mtp, /*compute_logits=*/false, global_splits);
    commit_conv_histories_dev(MAX_BATCH_P, b_start_pos);
    if (ingest_mtp)
      mtp.ingest_target_taps_dev(b_taps, MAX_BATCH_P, b_start_pos, kv_dtype, stream);
    hipGraph_t g = nullptr;
    HIP_CK(hipStreamEndCapture(stream, &g));
    HIP_CK(hipGraphInstantiate(&prefill_graph_p8[idx], g, nullptr, nullptr, 0));
    HIP_CK(hipGraphDestroy(g));
    HIP_CK(hipStreamSynchronize(stream));
  }

  void issue_markov_draft_loop(int K) {
    mtp.prepare_markov(last_committed_taps, K, stream);
    if (K >= 2 && mtp.has_folded_head) {
      const int n_blocks = (VOCAB + 127) / 128;
      mtp.add_hidden_bias_batch(K, stream);
      launch_dense_unembed_f32_batch(dense.at("unembed.weight"), mtp.h_base_buf, mtp.base_logits_buf, K, VOCAB, stream);
      for (int s = 0; s < K; ++s) {
        mtp.markov_step_rnn_only(s, stream);
        mtp.launch_folded_argmax(s, argmax_vals, argmax_ids, VOCAB, stream);
        final_argmax_to_draft_kernel<<<1, 256, 0, stream>>>(argmax_vals, argmax_ids, n_blocks, mtp.prev_tok_dev, b_tok_ids + (s + 1));
      }
    } else {
      for (int s = 0; s < K; ++s) {
        mtp.markov_step(s, stream);
        launch_draft_unembed_argmax(mtp.h_corr, mtp.prev_tok_dev, b_tok_ids + (s + 1));
      }
    }
  }

  void ensure_spec_graph(int K, int global_splits) {
    if (spec_graphs[K] && spec_graph_splits[K] == global_splits) return;
    if (spec_graphs[K]) { HIP_CK(hipGraphExecDestroy(spec_graphs[K])); spec_graphs[K] = nullptr; }
    HIP_CK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    // 1. Draft K tokens 100% inside the captured graph (anchor_token = b_tok_ids[0], anchor_pos = *b_start_pos!)
    mtp.forward_backbone_dev(embed_dev_mapped, bf("embed_norm.weight"), b_tok_ids, b_start_pos, kv_dtype, stream);
    issue_markov_draft_loop(K);
    // 2. Parallel batched target verify for P = K + 1 tokens `[anchor, d_0, ..., d_{K-1}]`
    issue_step_batch_dev(K + 1, b_start_pos, /*capture_taps=*/true, /*compute_logits=*/true, global_splits);
    hipGraph_t g = nullptr;
    HIP_CK(hipStreamEndCapture(stream, &g));
    HIP_CK(hipGraphInstantiate(&spec_graphs[K], g, nullptr, nullptr, 0));
    HIP_CK(hipGraphDestroy(g));
    spec_graph_splits[K] = global_splits;
    HIP_CK(hipStreamSynchronize(stream));
  }

  // Launch single-token unembed argmax directly from MTP draft hidden `h_corr` -> writes prev_tok & b_tok_ids[slot]!
  void launch_draft_unembed_argmax(const float *h_vec, int *prev_tok_dev, int *dst_tok_slot) {
    const auto &um = dense.at("unembed.weight");
    const int n_blocks = (VOCAB + 127) / 128;
    if (um.bits == 5 && um.group == 64)
      dense_unembed_argmax<5, 64><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, h_vec, argmax_vals, argmax_ids, VOCAB, D);
    else if (um.bits == 5 && um.group == 32)
      dense_unembed_argmax<5, 32><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, h_vec, argmax_vals, argmax_ids, VOCAB, D);
    else if (um.bits == 6 && um.group == 32)
      dense_unembed_argmax<6, 32><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, h_vec, argmax_vals, argmax_ids, VOCAB, D);
    else
      dense_unembed_argmax<6, 64><<<n_blocks, 128, 0, stream>>>(um.words, um.scales, h_vec, argmax_vals, argmax_ids, VOCAB, D);
    final_argmax_to_draft_kernel<<<1, 256, 0, stream>>>(argmax_vals, argmax_ids, n_blocks, prev_tok_dev, dst_tok_slot);
  }

  // Chunked P=8 prefill (HIP-graphed for full 8-token chunks!): returns predicted next token `t_N`.
  // Also synchronizes `seq->pos = N` and `seq->ids[N] = t_N` so graphed MTP=0 decode can continue seamlessly!
  int run_prefill_chunked(const std::vector<int> &prompt, bool ingest_mtp, int global_splits) {
    ensure_prefill_graph_p8(ingest_mtp, global_splits);
    reset_state(prompt);
    const int N = static_cast<int>(prompt.size());
    int pos = 0;
    int first_pred = 0;
    hipGraphExec_t pg = prefill_graph_p8[ingest_mtp ? 1 : 0];
    while (pos < N) {
      int chunk = std::min(MAX_BATCH_P, N - pos);
      bool is_last = (pos + chunk == N);
      HIP_CK(hipMemcpyAsync(b_tok_ids, prompt.data() + pos, chunk * sizeof(int), hipMemcpyHostToDevice, stream));
      HIP_CK(hipMemcpyAsync(b_start_pos, &pos, sizeof(int), hipMemcpyHostToDevice, stream));
      if (chunk == MAX_BATCH_P && !is_last) {
        HIP_CK(hipGraphLaunch(pg, stream));
      } else {
        issue_step_batch_dev(chunk, b_start_pos, /*capture_taps=*/ingest_mtp, /*compute_logits=*/is_last, global_splits);
        commit_conv_histories_dev(chunk, b_start_pos);
        if (ingest_mtp) {
          mtp.ingest_target_taps_dev(b_taps, chunk, b_start_pos, kv_dtype, stream);
          if (is_last) {
            HIP_CK(hipMemcpyAsync(last_committed_taps, b_taps + size_t(chunk - 1) * 4 * D,
                                  size_t(4) * D * sizeof(float), hipMemcpyDeviceToDevice, stream));
          }
        }
        if (is_last) {
          int h_preds[MAX_BATCH_P]{};
          HIP_CK(hipMemcpyAsync(h_preds, b_pred_ids, chunk * sizeof(int), hipMemcpyDeviceToHost, stream));
          HIP_CK(hipStreamSynchronize(stream));
          first_pred = h_preds[chunk - 1];
        }
      }
      pos += chunk;
    }
    // Sync SeqState so MTP=0 graphed decode can immediately resume at pos = N with ids[N] = first_pred!
    int hdr[4] = {N, N, first_pred, 0};
    HIP_CK(hipMemcpyAsync(seq, hdr, sizeof(hdr), hipMemcpyHostToDevice, stream));
    HIP_CK(hipMemcpyAsync(&seq->ids[N], &first_pred, sizeof(int), hipMemcpyHostToDevice, stream));
    HIP_CK(hipStreamSynchronize(stream));
    return first_pred;
  }

  struct MtpStats {
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double ms_draft_bb = 0.0;
    double ms_draft_mk = 0.0;
    double ms_verify = 0.0;
    double ms_commit = 0.0;
    int steps = 0;
    int total_drafted = 0;
    int total_accepted = 0;
    int total_emitted = 0;
  };

  // Lossless 3-layer DSpark MTP Speculative Decoding: 100% bit-identical to MTP=0 greedy output!
  // Generates `gen_tokens` decode steps starting at pos = N (matching `MTP=0`'s `run_steps_graphed(gen_tokens)`).
  MtpStats run_mtp_decode(
      const std::vector<int> &prompt,
      int gen_tokens,
      int mtp_k,
      int global_splits,
      std::vector<int> &out_ids,
      bool profile_phases = false,
      int stop_token = -1)
  {
    if (!has_mtp) throw std::runtime_error("run_mtp_decode called without --mtp weights loaded");
    mtp_k = std::max(1, std::min(MTP_K_MAX, mtp_k));
    const int N = static_cast<int>(prompt.size());
    if (N + gen_tokens + mtp_k + 4 >= max_seq)
      throw std::runtime_error("prompt + gen_tokens exceeds allocated KV capacity");

    MtpStats st{};
    ensure_prefill_graph_p8(/*ingest_mtp=*/true, global_splits);
    ensure_spec_graph(mtp_k, global_splits);
    hipEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr, e3 = nullptr, e4 = nullptr;
    if (profile_phases) {
      HIP_CK(hipEventCreate(&e0)); HIP_CK(hipEventCreate(&e1)); HIP_CK(hipEventCreate(&e2));
      HIP_CK(hipEventCreate(&e3)); HIP_CK(hipEventCreate(&e4));
    }
    auto t0 = std::chrono::steady_clock::now();
    int anchor_token = run_prefill_chunked(prompt, /*ingest_mtp=*/true, global_splits);
    auto t1 = std::chrono::steady_clock::now();
    st.prefill_s = std::chrono::duration<double>(t1 - t0).count();

    out_ids = prompt;
    out_ids.push_back(anchor_token); // out_ids[N] = first generated token t_N!
    int anchor_pos = N;
    int stepped = 0; // target positions advanced during decode (matches run_steps_graphed(gen_tokens))
    bool hit_stop = (stop_token >= 0 && anchor_token == stop_token);

    while (stepped < gen_tokens && !hit_stop) {
      int rem = gen_tokens - stepped;
      int K = std::min(mtp_k, rem - 1); // if rem == 1, K = 0 -> single exact P=1 step!
      if (K > 0) {
        const int P = K + 1;
        HIP_CK(hipMemcpyAsync(b_tok_ids, &anchor_token, sizeof(int), hipMemcpyHostToDevice, stream));
        HIP_CK(hipMemcpyAsync(mtp.prev_tok_dev, &anchor_token, sizeof(int), hipMemcpyHostToDevice, stream));
        HIP_CK(hipMemcpyAsync(b_start_pos, &anchor_pos, sizeof(int), hipMemcpyHostToDevice, stream));
        if (!profile_phases && K == mtp_k) {
          // ONE SINGLE HIP GRAPH LAUNCH for entire 3L DSpark Draft + Markov + K Unembeds + 48-Visit Target Verify!
          HIP_CK(hipGraphLaunch(spec_graphs[K], stream));
        } else {
          if (profile_phases) HIP_CK(hipEventRecord(e0, stream));
          mtp.forward_backbone_dev(embed_dev_mapped, bf("embed_norm.weight"), b_tok_ids, b_start_pos, kv_dtype, stream);
          if (profile_phases) HIP_CK(hipEventRecord(e1, stream));
          issue_markov_draft_loop(K);
          if (profile_phases) HIP_CK(hipEventRecord(e2, stream));
          issue_step_batch_dev(P, b_start_pos, /*capture_taps=*/true, /*compute_logits=*/true, global_splits);
          if (profile_phases) HIP_CK(hipEventRecord(e3, stream));
        }
        int h_in[MAX_BATCH_P]{}, h_pred[MAX_BATCH_P]{};
        HIP_CK(hipMemcpyAsync(h_in, b_tok_ids, P * sizeof(int), hipMemcpyDeviceToHost, stream));
        HIP_CK(hipMemcpyAsync(h_pred, b_pred_ids, P * sizeof(int), hipMemcpyDeviceToHost, stream));
        HIP_CK(hipStreamSynchronize(stream));
        if (on_verify_step)
          on_verify_step(P);

        // Exact lossless greedy acceptance check
        int acc = 0;
        while (acc < K && h_in[acc + 1] == h_pred[acc]) {
          out_ids.push_back(h_pred[acc]);
          if (stop_token >= 0 && h_pred[acc] == stop_token) {
            hit_stop = true;
            ++acc;
            break;
          }
          ++acc;
        }
        int new_anchor = h_pred[acc];
        if (!hit_stop) {
          out_ids.push_back(new_anchor);
          if (stop_token >= 0 && new_anchor == stop_token) hit_stop = true;
        }

        const int n_commit = hit_stop ? acc : (acc + 1);
        if (!hit_stop) {
          commit_conv_histories_dev(n_commit, b_start_pos);
          mtp.ingest_target_taps_dev(b_taps, n_commit, b_start_pos, kv_dtype, stream);
          HIP_CK(hipMemcpyAsync(last_committed_taps, b_taps + size_t(acc) * 4 * D,
                                size_t(4) * D * sizeof(float), hipMemcpyDeviceToDevice, stream));
        }
        if (profile_phases) {
          HIP_CK(hipEventRecord(e4, stream));
          HIP_CK(hipEventSynchronize(e4));
          float a = 0, b = 0, c = 0, d = 0;
          HIP_CK(hipEventElapsedTime(&a, e0, e1));
          HIP_CK(hipEventElapsedTime(&b, e1, e2));
          HIP_CK(hipEventElapsedTime(&c, e2, e3));
          HIP_CK(hipEventElapsedTime(&d, e3, e4));
          st.ms_draft_bb += a; st.ms_draft_mk += b; st.ms_verify += c; st.ms_commit += d;
        }

        anchor_pos += n_commit;
        anchor_token = new_anchor;
        stepped += n_commit;
        st.steps += 1;
        st.total_drafted += K;
        st.total_accepted += acc;
        st.total_emitted += n_commit;
      } else {
        // Final single step (rem == 1)
        HIP_CK(hipMemcpyAsync(b_tok_ids, &anchor_token, sizeof(int), hipMemcpyHostToDevice, stream));
        HIP_CK(hipMemcpyAsync(b_start_pos, &anchor_pos, sizeof(int), hipMemcpyHostToDevice, stream));
        issue_step_batch_dev(1, b_start_pos, /*capture_taps=*/false, /*compute_logits=*/true, global_splits);
        int next_tok = 0;
        HIP_CK(hipMemcpyAsync(&next_tok, b_pred_ids, sizeof(int), hipMemcpyDeviceToHost, stream));
        HIP_CK(hipStreamSynchronize(stream));
        commit_conv_histories_dev(1, b_start_pos);
        out_ids.push_back(next_tok);
        if (stop_token >= 0 && next_tok == stop_token) hit_stop = true;
        anchor_pos += 1;
        anchor_token = next_tok;
        stepped += 1;
        st.steps += 1;
        st.total_emitted += 1;
      }
    }
    HIP_CK(hipStreamSynchronize(stream));
    auto t2 = std::chrono::steady_clock::now();
    st.decode_s = std::chrono::duration<double>(t2 - t1).count();
    if (profile_phases) {
      HIP_CK(hipEventDestroy(e0)); HIP_CK(hipEventDestroy(e1)); HIP_CK(hipEventDestroy(e2));
      HIP_CK(hipEventDestroy(e3)); HIP_CK(hipEventDestroy(e4));
    }
    return st;
  }

  void debug_batch_vs_single(const std::vector<int> &prompt, int global_splits) {
    // Compare P=1 issue_step_batch vs issue_step at EVERY position pos=0..31!
    const int N = std::min<int>(32, static_cast<int>(prompt.size()));
    std::vector<int> sub(prompt.begin(), prompt.begin() + N);

    // Save ref visits[0,1,2,3,4,5,17].end and normed at EVERY pos=0..N-1!
    std::vector<std::vector<float>> r0(N, std::vector<float>(D)), r3(N, std::vector<float>(D)), r5(N, std::vector<float>(D)), r17(N, std::vector<float>(D)), rn(N, std::vector<float>(D));
    reset_state(sub);
    for (int p = 0; p < N; ++p) {
      HIP_CK(hipGraphLaunch(decode_graph, stream));
      HIP_CK(hipStreamSynchronize(stream));
      HIP_CK(hipMemcpy(r0[p].data(), visits[0].end, D * 4, hipMemcpyDeviceToHost));
      HIP_CK(hipMemcpy(r3[p].data(), visits[3].end, D * 4, hipMemcpyDeviceToHost));
      HIP_CK(hipMemcpy(r5[p].data(), visits[5].end, D * 4, hipMemcpyDeviceToHost));
      HIP_CK(hipMemcpy(r17[p].data(), visits[17].end, D * 4, hipMemcpyDeviceToHost));
      HIP_CK(hipMemcpy(rn[p].data(), normed, D * 4, hipMemcpyDeviceToHost));
    }

    // Now run chunk_sz=1 issue_step_batch + commit_conv_histories at pos=0..4, then dump EVERY tensor in visit 0..5 at pos=4!
    // First re-run ref up to pos=3, then step visit-by-visit at pos=4? Even simpler:
    // Check if changing loc_sp=4, glb_sp=global_splits + SK=8 wo_ud eliminates error, OR check every sub-tensor at pos=4!
    reset_state(sub);
    run_steps_graphed(4); // ref now at pos=4
    // Save ref KV caches & conv histories at pos=4 BEFORE running pos=4!
    std::vector<std::vector<float>> ref_kh(6, std::vector<float>(4 * K_DIM)), ref_ah(6, std::vector<float>(4 * D)), ref_mh(6, std::vector<float>(4 * D));
    std::vector<std::vector<uint16_t>> ref_k0(6, std::vector<uint16_t>(4 * K_DIM));
    for (int j = 0; j < 6; ++j) {
      HIP_CK(hipMemcpy(ref_kh[j].data(), visits[j].kh, 4 * K_DIM * 4, hipMemcpyDeviceToHost));
      HIP_CK(hipMemcpy(ref_ah[j].data(), visits[j].ah, 4 * D * 4, hipMemcpyDeviceToHost));
      HIP_CK(hipMemcpy(ref_mh[j].data(), visits[j].mh, 4 * D * 4, hipMemcpyDeviceToHost));
      if (j < 5) HIP_CK(hipMemcpy(ref_k0[j].data(), visits[j].k_data, 4 * K_DIM * 2, hipMemcpyDeviceToHost));
    }

    reset_state(sub);
    for (int p = 0; p < 4; ++p) {
      HIP_CK(hipMemcpyAsync(b_tok_ids, &sub[p], sizeof(int), hipMemcpyHostToDevice, stream));
      issue_step_batch(1, p, false, false, global_splits);
      commit_conv_histories(1, p);
    }
    HIP_CK(hipStreamSynchronize(stream));
    printf("=== STATE DIFF AFTER pos=0..3 (BEFORE pos=4) ===\n");
    for (int j = 0; j < 6; ++j) {
      std::vector<float> gk(4 * K_DIM), ga(4 * D), gm(4 * D);
      HIP_CK(hipMemcpy(gk.data(), visits[j].kh, 4 * K_DIM * 4, hipMemcpyDeviceToHost));
      HIP_CK(hipMemcpy(ga.data(), visits[j].ah, 4 * D * 4, hipMemcpyDeviceToHost));
      HIP_CK(hipMemcpy(gm.data(), visits[j].mh, 4 * D * 4, hipMemcpyDeviceToHost));
      float ek = 0, ea = 0, em = 0;
      for (int i = 0; i < 4 * K_DIM; ++i) ek = std::max(ek, std::fabs(gk[i] - ref_kh[j][i]));
      for (int i = 0; i < 4 * D; ++i) { ea = std::max(ea, std::fabs(ga[i] - ref_ah[j][i])); em = std::max(em, std::fabs(gm[i] - ref_mh[j][i])); }
      int kb_diff = 0;
      if (j < 5) {
        std::vector<uint16_t> gkd(4 * K_DIM);
        HIP_CK(hipMemcpy(gkd.data(), visits[j].k_data, 4 * K_DIM * 2, hipMemcpyDeviceToHost));
        for (int i = 0; i < 4 * K_DIM; ++i) if (gkd[i] != ref_k0[j][i]) ++kb_diff;
      }
      printf("  visit %d: kh=%.3e ah=%.3e mh=%.3e k_bf16_diffs=%d\n", j, ek, ea, em, kb_diff);
    }

    // 3. Per-stage GPU timing of issue_step_batch(P=6) at start_pos=64!
    const int P = 6;
    const int start_pos = 64;
    const int *start_pos_ptr = b_start_pos;
    std::vector<int> p6(prompt.begin(), prompt.begin() + std::min<int>(prompt.size(), start_pos + P));
    while (int(p6.size()) < start_pos + P) p6.push_back(100);
    run_prefill_chunked(std::vector<int>(p6.begin(), p6.begin() + start_pos), false, global_splits);
    HIP_CK(hipMemcpyAsync(b_tok_ids, p6.data() + start_pos, P * sizeof(int), hipMemcpyHostToDevice, stream));
    HIP_CK(hipMemcpyAsync(b_start_pos, &start_pos, sizeof(int), hipMemcpyHostToDevice, stream));
    HIP_CK(hipStreamSynchronize(stream));

    const char *snames[] = {
      "embed+norm", "depth+ctrl+norm", "attn_qkvgr", "kv_prep+flash",
      "wo_ud+sconv", "mlp_depth+ctrl", "router+group", "trellis_gu+swiglu",
      nullptr, "trellis_dn", "combine+sconv", "final+unembed"
    };
    double acc_ms[12] = {};
    int sum_u = 0;
    hipEvent_t ev0, ev1;
    HIP_CK(hipEventCreate(&ev0)); HIP_CK(hipEventCreate(&ev1));
    auto rec = [&](int idx, auto &&fn) {
      HIP_CK(hipEventRecord(ev0, stream));
      fn();
      HIP_CK(hipEventRecord(ev1, stream));
      HIP_CK(hipEventSynchronize(ev1));
      float ms = 0.0f; HIP_CK(hipEventElapsedTime(&ms, ev0, ev1));
      acc_ms[idx] += ms;
    };
    const float *hidden = b_hidden0;
    std::vector<const float *> blocks, before_blocks, prev_blocks;
    const float *before = nullptr, *prev = nullptr;
    constexpr size_t PLANE_D = size_t(MAX_BATCH_P) * D;
    rec(0, [&]() { embedding_norm_batch_kernel<<<P, 256, 0, stream>>>(embed_dev_mapped, b_tok_ids, bf("embed_norm.weight"), b_hidden0); });
    for (int j = 0; j < NUM_VISITS; ++j) {
      int layer = j < 6 ? j : j < 42 ? 6 + (j - 6) % 12 : j - 24;
      bool local = (layer + 1) % 6 != 0;
      bool msg = (j >= 18 && j < 42);
      VisitKV &tv = visits[j];
      if (j == 6) { before_blocks = blocks; before = hidden; }
      if (j == 18 || j == 30) { prev_blocks.assign(blocks.begin() + before_blocks.size() + 1, blocks.end()); prev = hidden; blocks = before_blocks; hidden = before; }
      std::string p = "layers." + std::to_string(layer) + ".";
      std::string ap = p + "attn.";
      DepthSources ds_cur{}; for (auto ptr : blocks) ds_cur.v[ds_cur.count++] = ptr; ds_cur.v[ds_cur.count++] = hidden;
      rec(1, [&]() {
        if (msg) {
          DepthSources ds_prev{}; for (auto ptr : prev_blocks) ds_prev.v[ds_prev.count++] = ptr; ds_prev.v[ds_prev.count++] = prev;
          int offset = 2 * (layer - 6) * D;
          const float *qm = fp("middle_cycle_cross_pass_queries") + offset;
          const float *kvq = fp("middle_cycle_cross_pass_kv_queries") + offset;
          DepthQueries4 qs{{qm, kvq, kvq + D, qm + D}};
          depth_mix_4_with_norm_batch_kernel<<<dim3(4, P), 256, 0, stream>>>(ds_prev, qs, b_msgs, b_msgs_norm);
          depth_mix_with_norm_batch_kernel<<<dim3(local ? 1 : 3, P), 256, 0, stream>>>(ds_cur, fp("attn_res.attn_queries." + std::to_string(layer - 1)), b_mixed, b_mixed_norm);
          const char *which[] = {"attn", "k", "v"};
          const float *xs[3] = {b_mixed, local ? b_mixed : b_mixed + PLANE_D, local ? b_mixed : b_mixed + 2 * PLANE_D};
          const float *xns[3] = {b_mixed_norm, local ? b_mixed_norm : b_mixed_norm + PLANE_D, local ? b_mixed_norm : b_mixed_norm + 2 * PLANE_D};
          const float *ms[3] = {b_msgs, b_msgs + PLANE_D, b_msgs + 2 * PLANE_D};
          const float *mns[3] = {b_msgs_norm, b_msgs_norm + PLANE_D, b_msgs_norm + 2 * PLANE_D};
          run_control_batch(p, which, 3, xs, ms, xns, mns, b_ctrl, P);
          Ptr3 nw = local ? Ptr3{{bf(p + "attn_norm.weight"), bf(p + "attn_norm.weight"), bf(p + "attn_norm.weight")}}
                          : Ptr3{{bf(p + "q_input_norm.weight"), bf(p + "k_input_norm.weight"), bf(p + "v_input_norm.weight")}};
          rms_norm_batch_kernel<<<dim3(3, P), 256, 0, stream>>>(b_ctrl, nw, b_normed);
        } else if (local) {
          if (!layer) { Ptr3 nw{{bf(p + "attn_norm.weight"), nullptr, nullptr}}; rms_norm_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(hidden, nw, b_normed); }
          else { Ptr3 nw{{bf(p + "attn_norm.weight"), nullptr, nullptr}}; depth_mix_rms_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(ds_cur, fp("attn_res.attn_queries." + std::to_string(layer - 1)), nw, b_normed); }
        } else {
          Ptr3 nw{{bf(p + "q_input_norm.weight"), bf(p + "k_input_norm.weight"), bf(p + "v_input_norm.weight")}};
          depth_mix_rms_batch_kernel<<<dim3(3, P), 256, 0, stream>>>(ds_cur, fp("attn_res.attn_queries." + std::to_string(layer - 1)), nw, b_normed);
        }
      });
      const float *qi = b_normed, *ki = b_normed + ((local && !msg) ? 0 : PLANE_D), *vi = b_normed + ((local && !msg) ? 0 : 2 * PLANE_D);
      rec(2, [&]() {
        const auto &sw_sink = small.at(ap + "attn_sink_proj.weight");
        launch_dense_packed_qkvgr_batch(fused_qkvgr_local[layer], qi, ki, vi, b_qkvgr, P, stream,
                                        sw_sink.is_f32 ? nullptr : static_cast<const uint16_t *>(sw_sink.ptr), b_sinks);
        if (sw_sink.is_f32) run_small_gemm_batch(ap + "attn_sink_proj.weight", qi, b_sinks, P, Q_HEADS, D);
        if (!local) { run_small_gemm_batch(ap + "k_sconv.weight_proj", ki, b_kt, P, 32, D); run_small_gemm_batch(ap + "v_sconv.weight_proj", vi, b_vt, P, 32, D); }
      });
      rec(3, [&]() {
        const auto &ksw = small.at(ap + "k_sconv." + (local ? "weight" : "static_w"));
        const auto &vsw = small.at(ap + "v_sconv." + (local ? "weight" : "static_w"));
        if (local) {
          qkv_prep_write_batch<false, true><<<dim3(Q_HEADS + 2 * KV_HEADS, P), HEAD_DIM, 0, stream>>>(
              b_qkvgr, bf(ap + "q_l2_clip.scale"), bf(ap + "rel_l2_clip.scale"),
              ksw.is_f32 ? nullptr : static_cast<const uint16_t *>(ksw.ptr), ksw.is_f32 ? static_cast<const float *>(ksw.ptr) : nullptr,
              vsw.is_f32 ? nullptr : static_cast<const uint16_t *>(vsw.ptr), vsw.is_f32 ? static_cast<const float *>(vsw.ptr) : nullptr,
              nullptr, nullptr, tv.kh, tv.vh, tv.kh_step, tv.vh_step, start_pos_ptr, tv.k_data, nullptr, tv.v_data, nullptr, tv.cap);
          flash_decode_gqa3_batch_stage1<false, true><<<dim3(KV_HEADS, 1, P), 128, 0, stream>>>(
              b_qkvgr, bf(ap + "rel_logits_proj.proj"), b_sinks, tv.k_data, nullptr, tv.v_data, nullptr, start_pos_ptr, 1, b_part_o, b_part_m, b_part_l, b_av);
        } else {
          qkv_prep_write_batch<true, false><<<dim3(Q_HEADS + 2 * KV_HEADS, P), HEAD_DIM, 0, stream>>>(
              b_qkvgr, bf(ap + "q_l2_clip.scale"), bf(ap + "rel_l2_clip.scale"),
              ksw.is_f32 ? nullptr : static_cast<const uint16_t *>(ksw.ptr), ksw.is_f32 ? static_cast<const float *>(ksw.ptr) : nullptr,
              vsw.is_f32 ? nullptr : static_cast<const uint16_t *>(vsw.ptr), vsw.is_f32 ? static_cast<const float *>(vsw.ptr) : nullptr,
              b_kt, b_vt, tv.kh, tv.vh, tv.kh_step, tv.vh_step, start_pos_ptr, tv.k_data, tv.k_scale, tv.v_data, tv.v_scale, tv.cap);
          flash_decode_gqa3_batch_stage1<true, false><<<dim3(KV_HEADS, 1, P), 128, 0, stream>>>(
              b_qkvgr, bf(ap + "rel_logits_proj.proj"), b_sinks, tv.k_data, tv.k_scale, tv.v_data, tv.v_scale, start_pos_ptr, 1, b_part_o, b_part_m, b_part_l, b_av);
        }
      });
      bool boundary_layer = (layer % 6 == 0);
      rec(4, [&]() { launch_wo_and_sconv_batch(ap, p, tv, P, start_pos_ptr, boundary_layer ? nullptr : hidden); });
      if (boundary_layer) blocks.push_back(hidden);
      DepthSources ds_mlp{}; for (auto ptr : blocks) ds_mlp.v[ds_mlp.count++] = ptr; ds_mlp.v[ds_mlp.count++] = b_ao;
      rec(5, [&]() {
        if (msg) {
          depth_mix_with_norm_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(ds_mlp, fp("attn_res.mlp_queries." + std::to_string(layer)), b_mlpin, b_mlpin_norm);
          const char *mw[1] = {"mlp"}; const float *mxs[1] = {b_mlpin}, *mxns[1] = {b_mlpin_norm}, *mms[1] = {b_msgs + 3 * PLANE_D}, *mmns[1] = {b_msgs_norm + 3 * PLANE_D};
          run_control_batch(p, mw, 1, mxs, mms, mxns, mmns, b_ctrl, P);
          Ptr3 nw{{bf(p + "mlp_norm.weight"), nullptr, nullptr}}; rms_norm_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(b_ctrl, nw, b_normed);
        } else {
          Ptr3 nw{{bf(p + "mlp_norm.weight"), nullptr, nullptr}}; depth_mix_rms_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(ds_mlp, fp("attn_res.mlp_queries." + std::to_string(layer)), nw, b_normed);
        }
      });
      rec(6, [&]() { launch_route_and_group_batch(p, P); });
      int u_cnt = 0; HIP_CK(hipMemcpy(&u_cnt, &batch_plan_dev->unique_count, sizeof(int), hipMemcpyDeviceToHost)); sum_u += u_cnt;
      rec(7, [&]() { launch_trellis_gu_batch(layer, P); });
      rec(9, [&]() { launch_trellis_dn_batch(layer, P); });
      rec(10, [&]() { launch_expert_sum_and_sconv_batch(p, tv, P, start_pos_ptr); });
      hidden = tv.end;
    }
    rec(11, [&]() {
      DepthSources ds_out{}; for (auto ptr : blocks) ds_out.v[ds_out.count++] = ptr; ds_out.v[ds_out.count++] = hidden;
      Ptr3 nw{{bf("norm.weight"), nullptr, nullptr}};
      depth_mix_rms_batch_kernel<<<dim3(1, P), 256, 0, stream>>>(ds_out, fp("attn_res.output_query"), nw, b_normed);
      const auto &um = dense.at("unembed.weight");
      int n_blocks = (VOCAB + 127) / 128;
      launch_dense_unembed_argmax_batch(um, b_normed, b_argmax_vals, b_argmax_ids, P, VOCAB, stream);
      final_argmax_batch_kernel<<<P, 256, 0, stream>>>(b_argmax_vals, b_argmax_ids, n_blocks, b_pred_ids);
    });
    HIP_CK(hipEventDestroy(ev0)); HIP_CK(hipEventDestroy(ev1));
    double tot = 0.0; for (int i = 0; i < 12; ++i) tot += acc_ms[i];
    printf("\n=== BATCH P=%d PER-STAGE PROFILE (avg unique experts=%.1f/%d, sum=%.2f ms) ===\n", P, double(sum_u) / NUM_VISITS, P * TOP, tot);
    for (int i = 0; i < 12; ++i)
      if (snames[i]) printf("  %-20s : %6.3f ms (%5.1f%%)\n", snames[i], acc_ms[i], 100.0 * acc_ms[i] / tot);
  }
};

static std::vector<int> parse_csv_ints(const std::string &s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty())
      out.push_back(std::stoi(item));
  }
  return out;
}

int main(int argc, char **argv) {
  auto env_or = [](const char *key, const char *fallback) -> std::string {
    const char *v = std::getenv(key);
    return (v && v[0] != '\0') ? std::string(v) : std::string(fallback);
  };
  const fs::path cut_cache_dir = env_or("INKLING_CUT_CACHE_DIR", "./cut-cache");
  fs::path base_path = env_or("INKLING_BASE_SAFETENSORS", "./Inkling-2-Mini/model-00001-of-00001.safetensors");
  fs::path fit_dir = env_or("INKLING_FIT_DIR", (cut_cache_dir / "bw-fits").c_str());
  fs::path table_dir = env_or("INKLING_TABLE_DIR", cut_cache_dir.c_str());
  fs::path dense_path = env_or("INKLING_DENSE_SAFETENSORS", (cut_cache_dir / "dense.fit-attn-b6-out-b6.safetensors").c_str());
  std::string fit_tag = "v945-bw-kkt";
  KvDtype kv_dt = KvDtype::Q8;
  int vram_reserve_mb = 1536;
  int forced_max_ctx = 0;
  int global_splits = 16;
  bool eng_use_l1_lut = false;
  bool eng_exact_f32_lut = false;
  bool do_bench = false;
  bool do_profile = false;
  bool do_node_profile = false;
  bool do_route_stats = false;
  bool chunk_prefill = false;
  bool verify_mtp = false;
  bool debug_batch = false;
  bool use_folded_mtp = true;
  bool serve_stdin = false;
  int stop_token = -1;
  int prompt_len = 64;
  int prompt_offset = 0;
  int gen_tokens = 128;
  int mtp_k = 2;
  int bench_repeats = 1;
  std::string mtp_path;
  std::string prompt_file;
  std::string prompt_ids_str;
  std::string dump_logits_path;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--base" && i + 1 < argc) base_path = argv[++i];
    else if (a == "--fit-dir" && i + 1 < argc) fit_dir = argv[++i];
    else if (a == "--table-dir" && i + 1 < argc) table_dir = argv[++i];
    else if (a == "--dense-file" && i + 1 < argc) dense_path = argv[++i];
    else if (a == "--fit-tag" && i + 1 < argc) fit_tag = argv[++i];
    else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
    else if (a == "--mtp-k" && i + 1 < argc) mtp_k = std::stoi(argv[++i]);
    else if (a == "--no-folded-mtp") use_folded_mtp = false;
    else if (a == "--serve-stdin") serve_stdin = true;
    else if (a == "--stop-token" && i + 1 < argc) stop_token = std::stoi(argv[++i]);
    else if (a == "--chunk-prefill") chunk_prefill = true;
    else if (a == "--verify-mtp") verify_mtp = true;
    else if (a == "--debug-batch") debug_batch = true;
    else if (a == "--prompt-file" && i + 1 < argc) prompt_file = argv[++i];
    else if (a == "--prompt-offset" && i + 1 < argc) prompt_offset = std::stoi(argv[++i]);
    else if (a == "--kv-dtype" && i + 1 < argc) {
      std::string v = argv[++i];
      kv_dt = (v == "bf16") ? KvDtype::BF16 : KvDtype::Q8;
    } else if (a == "--vram-reserve-mb" && i + 1 < argc) vram_reserve_mb = std::stoi(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) forced_max_ctx = std::stoi(argv[++i]);
    else if (a == "--splits" && i + 1 < argc) global_splits = std::stoi(argv[++i]);
    else if (a == "--l1-lut") eng_use_l1_lut = true;
    else if (a == "--lds-lut") eng_use_l1_lut = false;
    else if (a == "--exact-f32-lut") eng_exact_f32_lut = true;
    else if (a == "--bench-repeats" && i + 1 < argc) bench_repeats = std::max(1, std::stoi(argv[++i]));
    else if (a == "--bench") do_bench = true;
    else if (a == "--profile") do_profile = true;
    else if (a == "--node-profile") do_node_profile = true;
    else if (a == "--route-stats") do_route_stats = true;
    else if (a == "--prompt-len" && i + 1 < argc) prompt_len = std::stoi(argv[++i]);
    else if (a == "--gen" && i + 1 < argc) gen_tokens = std::stoi(argv[++i]);
    else if (a == "--prompt-ids" && i + 1 < argc) prompt_ids_str = argv[++i];
    else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
    else {
      fprintf(stderr, "Unknown arg: %s\n", a.c_str());
      return 2;
    }
  }

  InklingHipEngine eng;
  eng.use_l1_lut = eng_use_l1_lut;
  eng.exact_f32_lut = eng_exact_f32_lut;
  eng.load(base_path, fit_dir, table_dir, dense_path, fit_tag, kv_dt, vram_reserve_mb, forced_max_ctx, mtp_path, use_folded_mtp);
  eng.build_decode_graph(global_splits);

  std::vector<int> prompt;
  if (!prompt_ids_str.empty()) {
    prompt = parse_csv_ints(prompt_ids_str);
  } else if (!prompt_file.empty()) {
    std::ifstream pf(prompt_file, std::ios::binary);
    if (!pf) throw std::runtime_error("cannot open prompt file: " + prompt_file);
    char head[64];
    pf.read(head, sizeof(head));
    std::streamsize nhead = pf.gcount();
    bool is_ascii = (nhead > 0);
    for (std::streamsize hi = 0; hi < nhead; ++hi) {
      unsigned char c = static_cast<unsigned char>(head[hi]);
      if (!(std::isdigit(c) || std::isspace(c) || c == ',')) { is_ascii = false; break; }
    }
    pf.clear();
    pf.seekg(0, std::ios::beg);
    if (is_ascii) {
      int skipped = 0, tok = 0;
      while (static_cast<int>(prompt.size()) < prompt_len && (pf >> tok)) {
        if (skipped < prompt_offset) { ++skipped; continue; }
        prompt.push_back(tok);
        if (pf.peek() == ',') pf.get();
      }
      printf("[prompt_file] loaded %zu ASCII tokens from %s (offset=%d)\n", prompt.size(), prompt_file.c_str(), prompt_offset);
    } else {
      pf.seekg(size_t(prompt_offset) * sizeof(uint32_t), std::ios::beg);
      std::vector<uint32_t> raw_ids(prompt_len);
      pf.read(reinterpret_cast<char *>(raw_ids.data()), size_t(prompt_len) * sizeof(uint32_t));
      size_t got = size_t(pf.gcount()) / sizeof(uint32_t);
      prompt.resize(got);
      for (size_t i = 0; i < got; ++i) prompt[i] = static_cast<int>(raw_ids[i]);
      printf("[prompt_file] loaded %zu binary tokens from %s (offset=%d)\n", got, prompt_file.c_str(), prompt_offset);
    }
  } else {
    prompt.assign(prompt_len, 100);
    if (!prompt.empty()) prompt[0] = 200000;
  }

  if (debug_batch) {
    eng.debug_batch_vs_single(prompt, global_splits);
    return 0;
  }

  if (verify_mtp) {
    // End-to-end bit-exact parity tracer: pure MTP=0 graphed vs Chunked Prefill + DSpark MTP=K!
    eng.reset_state(prompt);
    eng.run_steps_graphed(static_cast<int>(prompt.size()) + gen_tokens);
    std::vector<int> ref_ids(prompt.size() + gen_tokens + 1);
    HIP_CK(hipMemcpy(ref_ids.data(), eng.seq->ids, ref_ids.size() * sizeof(int), hipMemcpyDeviceToHost));
    // Also capture exact logits at end of prompt for ref vs chunk comparison!
    eng.reset_state(prompt);
    if (prompt.size() > 1) eng.run_steps_graphed(static_cast<int>(prompt.size()) - 1);
    eng.issue_step(true, global_splits);
    HIP_CK(hipStreamSynchronize(eng.stream));
    std::vector<float> ref_logits(VOCAB);
    HIP_CK(hipMemcpy(ref_logits.data(), eng.logits, VOCAB * sizeof(float), hipMemcpyDeviceToHost));

    // Also test chunked prefill + MTP=0 decode (and check exact logit max_abs_err at prompt end!)
    int p0 = eng.run_prefill_chunked(prompt, /*ingest_mtp=*/false, global_splits);
    // Compute logits from b_normed[(last_chunk-1)*D] vs ref_logits!
    int last_chunk = int(prompt.size()) % MAX_BATCH_P;
    if (last_chunk == 0) last_chunk = MAX_BATCH_P;
    eng.run_gemv("unembed.weight", eng.b_normed + size_t(last_chunk - 1) * D, eng.logits, VOCAB, D);
    softcap_logits_kernel<<<(VOCAB + 255) / 256, 256, 0, eng.stream>>>(eng.logits, VOCAB);
    HIP_CK(hipStreamSynchronize(eng.stream));
    std::vector<float> chk_logits(VOCAB);
    HIP_CK(hipMemcpy(chk_logits.data(), eng.logits, VOCAB * sizeof(float), hipMemcpyDeviceToHost));
    float max_ldiff = 0.0f;
    for (int i = 0; i < VOCAB; ++i) max_ldiff = std::max(max_ldiff, std::fabs(ref_logits[i] - chk_logits[i]));
    printf("[VERIFY_LOGIT_DIFF prompt=%zu] max_abs_logit_err = %.6e\n", prompt.size(), max_ldiff);

    eng.run_steps_graphed(gen_tokens);
    std::vector<int> chk_ids(prompt.size() + gen_tokens + 1);
    HIP_CK(hipMemcpy(chk_ids.data(), eng.seq->ids, chk_ids.size() * sizeof(int), hipMemcpyDeviceToHost));
    int chk_diff = 0;
    for (int i = 0; i < gen_tokens; ++i) {
      if (ref_ids[prompt.size() + i] != chk_ids[prompt.size() + i]) {
        if (chk_diff < 5)
          printf("[CHUNK_DIFF] tok %d: ref=%d vs chunk=%d\n", i, ref_ids[prompt.size() + i], chk_ids[prompt.size() + i]);
        ++chk_diff;
      }
    }
    printf("[VERIFY_CHUNK_PREFILL] first_pred=%d (ref=%d) | matched %d/%d tokens\n",
           p0, ref_ids[prompt.size()], gen_tokens - chk_diff, gen_tokens);

    int mtp_diff = 0;
    if (eng.has_mtp) {
      std::vector<int> mtp_ids;
      auto st = eng.run_mtp_decode(prompt, gen_tokens, mtp_k, global_splits, mtp_ids, /*profile_phases=*/false);
      for (int i = 0; i < gen_tokens; ++i) {
        if (ref_ids[prompt.size() + i] != mtp_ids[prompt.size() + i]) {
          if (mtp_diff < 8)
            printf("[MTP_DIFF] tok %d: ref=%d vs mtp=%d\n", i, ref_ids[prompt.size() + i], mtp_ids[prompt.size() + i]);
          ++mtp_diff;
        }
      }
      double avg_emitted = st.steps ? double(st.total_emitted) / st.steps : 0.0;
      double acc_rate = st.total_drafted ? 100.0 * double(st.total_accepted) / st.total_drafted : 0.0;
      printf("[VERIFY_MTP_GRAPHED K=%d] matched %d/%d tokens (100%% lossless=%s) | prefill=%.1f tok/s | decode=%.2f tok/s | avg_tok/step=%.2f (acc=%.1f%%, %d/%d)\n",
             mtp_k, gen_tokens - mtp_diff, gen_tokens, mtp_diff == 0 ? "PASS" : "FAIL",
             prompt.size() / st.prefill_s, gen_tokens / st.decode_s,
             avg_emitted, acc_rate, st.total_accepted, st.total_drafted);
    }
    return (chk_diff == 0 && mtp_diff == 0) ? 0 : 1;
  }

  if (!dump_logits_path.empty()) {
    eng.reset_state(prompt);
    if (prompt.size() > 1)
      eng.run_steps_graphed(static_cast<int>(prompt.size()) - 1);
    eng.issue_step(true, global_splits);
    HIP_CK(hipStreamSynchronize(eng.stream));
    std::vector<float> h_logits(VOCAB);
    HIP_CK(hipMemcpy(h_logits.data(), eng.logits, VOCAB * sizeof(float), hipMemcpyDeviceToHost));
    std::ofstream out(dump_logits_path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(h_logits.data()), VOCAB * sizeof(float));
    int best_id = int(std::max_element(h_logits.begin(), h_logits.end()) - h_logits.begin());
    printf("[dump_logits] wrote %d floats -> %s (top1=%d val=%.4f)\n", VOCAB, dump_logits_path.c_str(), best_id, h_logits[best_id]);
    return 0;
  }

  if (do_profile) {
    eng.reset_state(prompt);
    eng.run_steps_graphed(static_cast<int>(prompt.size()));
    eng.run_profile(global_splits, 16);
    return 0;
  }

  if (do_route_stats) {
    if (eng.has_mtp)
      eng.run_batch_route_stats(prompt, gen_tokens, mtp_k, global_splits);
    else
      eng.run_route_stats(prompt, gen_tokens, global_splits);
    return 0;
  }

  if (do_node_profile) {
    if (eng.has_mtp) {
      // Run the drafter for real first, so the buffers the captured step reads hold a live state.
      std::vector<int> ignored_ids;
      eng.run_mtp_decode(prompt, NODE_PROFILE_MTP_WARM_TOKENS, mtp_k, global_splits, ignored_ids);
      eng.run_node_profile("drafter step (draft K, verify K+1)", [&]() {
        eng.mtp.forward_backbone_dev(eng.embed_dev_mapped, eng.bf("embed_norm.weight"), eng.b_tok_ids,
                                     eng.b_start_pos, eng.kv_dtype, eng.stream);
        eng.issue_markov_draft_loop(mtp_k);
        eng.issue_step_batch_dev(mtp_k + 1, eng.b_start_pos, /*capture_taps=*/true, /*compute_logits=*/true, global_splits);
      }, NODE_PROFILE_COPIES_PER_GRAPH, NODE_PROFILE_TIMED_LAUNCHES);
    } else {
      eng.reset_state(prompt);
      eng.run_steps_graphed(static_cast<int>(prompt.size()));
      eng.run_node_profile("plain decode step", [&]() { eng.issue_step(false, global_splits); },
                           NODE_PROFILE_COPIES_PER_GRAPH, NODE_PROFILE_TIMED_LAUNCHES);
    }
    return 0;
  }

  if (do_bench) {
    // The timed decode is run bench_repeats times in this one process, each from a fresh state,
    // and every run is printed along with the median. A run is three or four seconds on a card the
    // desktop also draws on, and runs differ by a percent or two; one run cannot carry a claim
    // about a change that size. The lines of the last run keep the format they always had.
    std::vector<double> decode_tokens_per_second;
    std::vector<int> first_run_ids;
    for (int run = 0; run < bench_repeats; ++run) {
      std::vector<int> out_ids;
      if (eng.has_mtp) {
        if (run == 0) {
          std::vector<int> warm(prompt.begin(), prompt.begin() + std::min<size_t>(prompt.size(), 64));
          std::vector<int> dummy_out;
          eng.run_mtp_decode(warm, 16, mtp_k, global_splits, dummy_out);
        }
        auto st = eng.run_mtp_decode(prompt, gen_tokens, mtp_k, global_splits, out_ids);
        double avg_tok_step = st.steps ? double(st.total_emitted) / st.steps : 0.0;
        double acc_rate = st.total_drafted ? 100.0 * double(st.total_accepted) / st.total_drafted : 0.0;
        printf("[BENCH_MTP K=%d] prompt=%zu tok in %.3fs (%.1f tok/s) | decode=%d tok in %.3fs -> %.2f tok/s (%.2f ms/tok) | %.2f tok/step (acc=%.1f%%, %d/%d)\n",
               mtp_k, prompt.size(), st.prefill_s, prompt.size() / st.prefill_s,
               gen_tokens, st.decode_s, gen_tokens / st.decode_s, 1000.0 * st.decode_s / gen_tokens,
               avg_tok_step, acc_rate, st.total_accepted, st.total_drafted);
        decode_tokens_per_second.push_back(gen_tokens / st.decode_s);
      } else {
        if (run == 0) {
          // Short warmup (64 + 16 tokens) so long-context benchmarks don't double-prefill!
          std::vector<int> warm(prompt.begin(), prompt.begin() + std::min<size_t>(prompt.size(), 64));
          eng.reset_state(warm);
          eng.run_steps_graphed(static_cast<int>(warm.size()) + 16);
        }
        // Timed prompt + decode
        auto t0 = std::chrono::steady_clock::now();
        if (chunk_prefill) {
          eng.run_prefill_chunked(prompt, /*ingest_mtp=*/false, global_splits);
        } else {
          eng.reset_state(prompt);
          eng.run_steps_graphed(static_cast<int>(prompt.size()));
        }
        auto t1 = std::chrono::steady_clock::now();
        eng.run_steps_graphed(gen_tokens);
        auto t2 = std::chrono::steady_clock::now();

        double pre_s = std::chrono::duration<double>(t1 - t0).count();
        double gen_s = std::chrono::duration<double>(t2 - t1).count();
        printf("[BENCH] prompt=%zu tok in %.3fs (%.1f tok/s) | decode=%d tok in %.3fs -> %.2f tok/s (%.2f ms/tok)\n",
               prompt.size(), pre_s, prompt.size() / pre_s,
               gen_tokens, gen_s, gen_tokens / gen_s, 1000.0 * gen_s / gen_tokens);
        decode_tokens_per_second.push_back(gen_tokens / gen_s);
        out_ids.resize(prompt.size() + gen_tokens + 1);
        HIP_CK(hipMemcpy(out_ids.data(), eng.seq->ids, out_ids.size() * sizeof(int), hipMemcpyDeviceToHost));
      }
      // Every run must produce the same tokens; a difference means state leaked from one run to the next.
      out_ids.resize(prompt.size() + gen_tokens);
      if (run == 0) first_run_ids = out_ids;
      else if (out_ids != first_run_ids) {
        fprintf(stderr, "run %d generated different tokens from run 0\n", run);
        return 1;
      }
    }
    printf("[GEN_IDS] ");
    for (int i = 0; i < std::min(gen_tokens, 32); ++i)
      printf("%d%s", first_run_ids[prompt.size() + i], (i + 1 < std::min(gen_tokens, 32)) ? "," : "\n");
    // A hash of every generated token, so two builds can be compared on all of them, not the first 32.
    uint64_t ids_hash = 1469598103934665603ULL; // FNV-1a, 64-bit offset basis
    for (int i = 0; i < gen_tokens; ++i) {
      ids_hash ^= uint64_t(uint32_t(first_run_ids[prompt.size() + i]));
      ids_hash *= 1099511628211ULL; // FNV-1a, 64-bit prime
    }
    std::vector<double> sorted_rates = decode_tokens_per_second;
    std::sort(sorted_rates.begin(), sorted_rates.end());
    printf("[BENCH_SUMMARY] runs=%d | decode median %.2f tok/s (min %.2f, max %.2f) | generated-token hash %016llx over %d tokens\n",
           bench_repeats, sorted_rates[sorted_rates.size() / 2], sorted_rates.front(), sorted_rates.back(),
           static_cast<unsigned long long>(ids_hash), gen_tokens);
    return 0;
  }

  if (serve_stdin) {
    // Persistent line-oriented batch server: reads CSV prompt_ids per line -> writes CSV generated_ids per line!
    printf("READY\n");
    fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      if (line == "QUIT" || line == "EXIT") break;
      auto p_ids = parse_csv_ints(line);
      if (p_ids.empty()) {
        printf("\n");
        fflush(stdout);
        continue;
      }
      std::vector<int> out_ids;
      if (eng.has_mtp) {
        eng.run_mtp_decode(p_ids, gen_tokens, mtp_k, global_splits, out_ids, false, stop_token);
      } else {
        int first = eng.run_prefill_chunked(p_ids, /*ingest_mtp=*/false, global_splits);
        out_ids = p_ids;
        out_ids.push_back(first);
        if (!(stop_token >= 0 && first == stop_token)) {
          for (int s = 0; s < gen_tokens - 1; ++s) {
            HIP_CK(hipGraphLaunch(eng.decode_graph, eng.stream));
            int tok = 0;
            HIP_CK(hipMemcpyAsync(&tok, &eng.seq->ids[p_ids.size() + 1 + s], sizeof(int), hipMemcpyDeviceToHost, eng.stream));
            HIP_CK(hipStreamSynchronize(eng.stream));
            out_ids.push_back(tok);
            if (stop_token >= 0 && tok == stop_token) break;
          }
        }
      }
      size_t n_gen = out_ids.size() - p_ids.size();
      for (size_t gi = 0; gi < n_gen; ++gi)
        printf("%d%s", out_ids[p_ids.size() + gi], (gi + 1 < n_gen) ? "," : "");
      printf("\n");
      fflush(stdout);
    }
    return 0;
  }

  // Default: generate from prompt_ids
  if (eng.has_mtp) {
    std::vector<int> out_ids;
    eng.run_mtp_decode(prompt, gen_tokens, mtp_k, global_splits, out_ids, false, stop_token);
    size_t n_gen = out_ids.size() - prompt.size();
    for (size_t i = 0; i < n_gen; ++i)
      printf("%d%s", out_ids[prompt.size() + i], (i + 1 < n_gen) ? "," : "\n");
    return 0;
  }
  eng.reset_state(prompt);
  eng.run_steps_graphed(static_cast<int>(prompt.size()) + gen_tokens - 1);
  std::vector<int> out_ids(prompt.size() + gen_tokens);
  HIP_CK(hipMemcpy(out_ids.data(), eng.seq->ids, out_ids.size() * sizeof(int), hipMemcpyDeviceToHost));
  for (int i = 0; i < gen_tokens; ++i)
    printf("%d%s", out_ids[prompt.size() + i], (i + 1 < gen_tokens) ? "," : "\n");
  return 0;
}

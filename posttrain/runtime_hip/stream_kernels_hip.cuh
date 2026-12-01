// SPDX-License-Identifier: FSL-1.1-ALv2
// The seven batched kernels that read or write by position, told the position, the conversation
// and the cache rows token by token. Built only into inkling_serve (serve_hip.hip, serve.mk).
//
// The engine's batched step takes one start position, so the P tokens of a pass have to be P
// consecutive tokens of one conversation, whose cache rows sit at their positions. With these
// kernels a pass carries tokens of several conversations ("streams") at once, and conversations
// keep their rows wherever there is room, so the ones that begin alike share rows.
//
// The engine launches them itself, from its own step, graphs and drafter code: the kernels keep
// the engine's names and parameter lists (see stream_seam_hip.cuh for how), and where the engine
// passes the address of its start position it passes the address of a StreamBatch instead. Each
// body below is the engine's, copied on 2026-12-01 from kv_cache_hip.cuh (qkv_prep_write_batch,
// flash_decode_gqa3_batch_stage1), engine_hip.hip (conv4_batch_kernel, sum_conv4_batch_kernel,
// commit_conv_histories_kernel) and mtp_hip.cuh (mtp_ctx_kv_write_kernel,
// mtp_dflare_attn_gqa3_kernel). Only where a position, a history or a cache row is looked up do
// they differ, so a token computes exactly what it would in a pass of its own. When the project
// changes one of those seven, the copy here has to follow.
#pragma once

#undef qkv_prep_write_batch
#undef flash_decode_gqa3_batch_stage1
#undef conv4_batch_kernel
#undef sum_conv4_batch_kernel
#undef commit_conv_histories_kernel
#undef mtp_ctx_kv_write_kernel
#undef mtp_dflare_attn_gqa3_kernel

// Rows of the global caches are handed out in pages of this many positions. A page is the unit
// two conversations share and the unit copied when one of them goes its own way inside it; 256
// is also what the engine rounds its context to, so the cache is a whole number of pages.
constexpr int STREAM_PAGE_SHIFT = 8;
constexpr int STREAM_PAGE_ROWS = 1 << STREAM_PAGE_SHIFT;
// Rows of a stream's ring in each local cache. A local visit at position p reads the positions
// [p + 1 - LOCAL_EXTENT, p], and a pass writes up to MAX_BATCH_P positions of one stream before
// any of them is read, so the newest write must not land on the oldest row still needed. (The
// engine's own rings are twice the window so that the slot is a bit mask; a stream here costs
// half the memory and a remainder instead.)
constexpr int STREAM_LOCAL_ROWS = LOCAL_EXTENT + MAX_BATCH_P;
// A stream's state that is neither cache rows nor a ring: the four-position conv histories of
// every visit (kh and vh of K_DIM floats, ah and mh of D), then the taps of its last committed
// token, which the drafter starts from. One block per stream, so the history of stream s is the
// history of stream 0 this many floats further on.
constexpr size_t STREAM_HISTORY_FLOATS = size_t(NUM_VISITS) * 4 * (2 * K_DIM + 2 * D);
constexpr size_t STREAM_STATE_FLOATS = STREAM_HISTORY_FLOATS + 4 * D;

// One token of a pass: where it is in its own conversation, which stream's rings, histories and
// page table are its own, and how many tokens of the same stream sit directly before it in the
// batch (their values are read from the batch, not from the committed history).
struct StreamToken {
  int position;
  int stream;
  int run;
};

// What a pass is told, on the card. token[0].position comes first because two of the drafter's
// kernels are not replaced and still read a start position there. Behind this struct follow the
// page tables, pages_per_stream ints for each stream: the first cache row of the page holding
// positions [i * STREAM_PAGE_ROWS, (i + 1) * STREAM_PAGE_ROWS) of that stream.
struct StreamBatch {
  StreamToken token[MAX_BATCH_P];
  int pages_per_stream;
};

__device__ __forceinline__ const StreamBatch *stream_batch(const int *batch_ptr) {
  return reinterpret_cast<const StreamBatch *>(batch_ptr);
}

__device__ __forceinline__ const int *stream_page_table(const StreamBatch *batch, int stream) {
  return reinterpret_cast<const int *>(batch + 1) + stream * batch->pages_per_stream;
}

// The row of a global cache that holds `position`, given its stream's page table.
__device__ __forceinline__ int stream_global_row(const int *page_table, int position) {
  return page_table[position >> STREAM_PAGE_SHIFT] + (position & (STREAM_PAGE_ROWS - 1));
}

// The row of a local cache that holds `position` of `stream`: the streams' rings lie one after
// another in each local array.
__device__ __forceinline__ int stream_local_row(int stream, int position) {
  return stream * STREAM_LOCAL_ROWS + int(unsigned(position) % unsigned(STREAM_LOCAL_ROWS));
}

// Query and relative-position head norms, then the causal K and V conv, their head norms and the
// write of each token's K and V rows into the visit's cache.
// Input: the P tokens' projections, the conv weights, every stream's committed K and V conv
// history (the pointers are stream 0's), this pass's staging history, the batch. Output: q and rel
// normed in place, the staging history, and one cache row per token: in its stream's ring for a
// local visit, in the page its stream's table names for a global one.
template <bool USE_Q8, bool LOCAL>
__global__ __launch_bounds__(128) void qkv_prep_write_batch(
    float *__restrict__ qkvgr_base,       // [P, QKVGR_STRIDE] = [q(3072), gate(3072), rel(384), k(1024), v(1024)]
    const uint16_t *__restrict__ q_scale_bf16,
    const uint16_t *__restrict__ rel_scale_bf16,
    const uint16_t *__restrict__ kw_bf16,
    const float *__restrict__ kw_f32,
    const uint16_t *__restrict__ vw_bf16,
    const float *__restrict__ vw_f32,
    const float *__restrict__ k_tap_all,  // nullptr on local, else [P, 32]
    const float *__restrict__ v_tap_all,  // nullptr on local, else [P, 32]
    const float *__restrict__ kh_hist,    // [4 * K_DIM] committed (read-only!)
    const float *__restrict__ vh_hist,    // [4 * K_DIM] committed (read-only!)
    float *__restrict__ kh_step,          // [P * K_DIM] staging for commit
    float *__restrict__ vh_step,          // [P * K_DIM] staging for commit
    const int *__restrict__ batch_ptr,
    void *__restrict__ k_cache_data,
    __half *__restrict__ k_cache_scale,
    void *__restrict__ v_cache_data,
    __half *__restrict__ v_cache_scale,
    int capacity)
{
  const int tok = blockIdx.y;
  const StreamBatch *batch = stream_batch(batch_ptr);
  const StreamToken token = batch->token[tok];
  const int p = token.position;
  const int tid = threadIdx.x;
  float *qkv_tok = qkvgr_base + size_t(tok) * QKVGR_STRIDE;

  if (blockIdx.x < Q_HEADS) {
    const int h = blockIdx.x;
    const float tau_mult = (!LOCAL)
        ? (1.0f + 0.1f * logf(fmaxf(1.0f, float(p + 1) * (1.0f / 8192.0f))))
        : 1.0f;
    float *q = qkv_tok;
    float *rel = qkv_tok + 2 * Q_DIM;
    int qi = h * HEAD_DIM + tid;
    float qv = q[qi] * bf16_to_f32(q_scale_bf16[qi]);
    float qss = block128_sum(qv * qv);
    float qgain = fminf(1.0f, 22.627416998f / (sqrtf(qss) + 1e-6f));
    q[qi] = qv * qgain * tau_mult;
    if (tid < 32) {
      int ri = h * REL_DIM + tid;
      float rv = (tid < REL_DIM) ? (rel[ri] * bf16_to_f32(rel_scale_bf16[ri])) : 0.0f;
      float rss = __shfl(warp32_sum(rv * rv), 0);
      float rgain = fminf(1.0f, 8.0f / (sqrtf(rss) + 1e-6f));
      if (tid < REL_DIM)
        rel[ri] = rv * rgain * tau_mult;
    }
    return;
  }

  const int kv_blk = blockIdx.x - Q_HEADS;
  const bool is_v = (kv_blk >= KV_HEADS);
  const int h = is_v ? (kv_blk - KV_HEADS) : kv_blk;
  const int i = h * HEAD_DIM + tid;
  const int kv_offset = 2 * Q_DIM + Q_HEADS * REL_DIM + (is_v ? K_DIM : 0);

  const uint16_t *w_bf16 = is_v ? vw_bf16 : kw_bf16;
  const float *w_f32 = is_v ? vw_f32 : kw_f32;
  const float *tap = (is_v ? v_tap_all : k_tap_all) ? ((is_v ? v_tap_all : k_tap_all) + tok * 32) : nullptr;
  const float *hist = is_v ? vh_hist : kh_hist;
  float *step_hist = is_v ? vh_step : kh_step;

  float now = qkv_tok[kv_offset + i];
  float sum = 0.0f;
#pragma unroll
  for (int lag = 0; lag < 4; ++lag) {
    float v;
    if (lag == 0) {
      v = now;
    } else if (lag <= token.run) {
      v = qkvgr_base[size_t(tok - lag) * QKVGR_STRIDE + kv_offset + i];
    } else {
      v = (lag > p) ? 0.0f : hist[size_t(token.stream) * STREAM_STATE_FLOATS + ((p - lag) & 3) * K_DIM + i];
    }
    float bw;
    if (tap) {
      int idx = lag * K_DIM + i;
      bw = (w_f32 ? w_f32[idx] : bf16_to_f32(w_bf16[idx])) + tap[h * 4 + lag];
    } else {
      int idx = i * 4 + (3 - lag);
      bw = w_f32 ? w_f32[idx] : bf16_to_f32(w_bf16[idx]);
    }
    sum = fmaf(bw, v, sum);
  }
  step_hist[size_t(tok) * K_DIM + i] = now;
  float conv_scale = tap ? (1.0f / 3.0f) : 0.44721359549995793f;
  float cv = (now + sum) * conv_scale;

  float ss = block128_sum(cv * cv);
  float gain = is_v
      ? rsqrtf(ss / float(HEAD_DIM) + 1e-6f)
      : fminf(1.0f, 22.627416998f / (sqrtf(ss) + 1e-6f));
  float z = cv * gain;

  int slot = LOCAL ? stream_local_row(token.stream, p) : stream_global_row(stream_page_table(batch, token.stream), p);
  void *cdata = is_v ? v_cache_data : k_cache_data;
  __half *cscale = is_v ? v_cache_scale : k_cache_scale;
  if constexpr (USE_Q8) {
    int wave = tid >> 5;
    int lane = tid & 31;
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

// Attention of each token over the cached positions of its own conversation: [p + 1 - LOCAL_EXTENT,
// p] of its stream's ring for a local visit, [0, p] through its stream's page table for a global
// one. The positions are walked in the engine's order and split the engine's way, so the sums
// are the engine's.
// Input: the P tokens' q, gate and rel, the cache arrays, the batch. Output: the partial sums of
// each split, or the attention output itself when there is one split.
template <bool USE_Q8, bool LOCAL>
__global__ __launch_bounds__(128) void flash_decode_gqa3_batch_stage1(
    const float *__restrict__ qkvgr_base,    // [P, QKVGR_STRIDE]
    const uint16_t *__restrict__ bank_bf16,  // [LOCAL_EXTENT, REL_DIM]
    const float *__restrict__ sink_all,      // [P, Q_HEADS]
    const void *__restrict__ kc_data,
    const __half *__restrict__ kc_scale,
    const void *__restrict__ vc_data,
    const __half *__restrict__ vc_scale,
    const int *__restrict__ batch_ptr,
    int num_splits,
    float *__restrict__ part_o,              // [P, Q_HEADS, num_splits, HEAD_DIM]
    float *__restrict__ part_m,              // [P, Q_HEADS, num_splits]
    float *__restrict__ part_l,              // [P, Q_HEADS, num_splits]
    float *__restrict__ av_out)              // [P, Q_DIM]
{
  const int kvh = blockIdx.x;
  const int split = blockIdx.y;
  const int tok = blockIdx.z;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int q8_grp = lane >> 3;
  const StreamBatch *batch = stream_batch(batch_ptr);
  const StreamToken token = batch->token[tok];
  const int *page_table = stream_page_table(batch, token.stream);
  const int p = token.position;
  const int first = LOCAL ? max(0, p + 1 - LOCAL_EXTENT) : 0;
  const int count = p - first + 1;

  const int chunk = (count + num_splits - 1) / num_splits;
  const int j_start = split * chunk;
  const int j_end = min(count, j_start + chunk);

  const float *qkv_tok = qkvgr_base + size_t(tok) * QKVGR_STRIDE;
  const float *q_tok = qkv_tok;
  const float *gate_tok = qkv_tok + Q_DIM;
  const float *rel_tok = qkv_tok + 2 * Q_DIM;
  const float *sink_tok = sink_all + size_t(tok) * Q_HEADS;

  const float scale_q = 0.08838834764831844f;
  float4 qv[3];
  float rel_v[3];
  float m_w[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
  float l_w[3] = {0.0f, 0.0f, 0.0f};
  float4 ov[3] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};

#pragma unroll
  for (int r = 0; r < 3; ++r) {
    int h = kvh * 3 + r;
    float4 qraw = *reinterpret_cast<const float4 *>(q_tok + h * HEAD_DIM + lane * 4);
    qv[r] = make_float4(qraw.x * scale_q, qraw.y * scale_q, qraw.z * scale_q, qraw.w * scale_q);
    rel_v[r] = (lane < REL_DIM) ? rel_tok[h * REL_DIM + lane] : 0.0f;
  }

  for (int j = j_start + wave; j < j_end; j += 4) {
    int pos = first + j;
    int d = p - pos;
    int slot = LOCAL ? stream_local_row(token.stream, pos) : stream_global_row(page_table, pos);
    size_t kv_off = size_t(slot) * K_DIM + kvh * HEAD_DIM;

    float k0, k1, k2, k3;
    if constexpr (USE_Q8) {
      uint32_t kw = *reinterpret_cast<const uint32_t *>(static_cast<const int8_t *>(kc_data) + kv_off + lane * 4);
      float ksc = __half2float(kc_scale[size_t(slot) * KV_SCALES_PER_TOK + kvh * KV_Q8_GROUPS + q8_grp]);
      k0 = float(int8_t(kw & 0xFFu)) * ksc;
      k1 = float(int8_t((kw >> 8) & 0xFFu)) * ksc;
      k2 = float(int8_t((kw >> 16) & 0xFFu)) * ksc;
      k3 = float(int8_t(kw >> 24)) * ksc;
    } else {
      uint2 kw = *reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(kc_data) + kv_off + lane * 4);
      k0 = __uint_as_float(kw.x << 16);
      k1 = __uint_as_float(kw.x & 0xFFFF0000u);
      k2 = __uint_as_float(kw.y << 16);
      k3 = __uint_as_float(kw.y & 0xFFFF0000u);
    }

    float bk = (lane < REL_DIM && d < LOCAL_EXTENT) ? bf16_to_f32(bank_bf16[d * REL_DIM + lane]) : 0.0f;

    float v0, v1, v2, v3;
    if constexpr (USE_Q8) {
      uint32_t vw = *reinterpret_cast<const uint32_t *>(static_cast<const int8_t *>(vc_data) + kv_off + lane * 4);
      float vsc = __half2float(vc_scale[size_t(slot) * KV_SCALES_PER_TOK + kvh * KV_Q8_GROUPS + q8_grp]);
      v0 = float(int8_t(vw & 0xFFu)) * vsc;
      v1 = float(int8_t((vw >> 8) & 0xFFu)) * vsc;
      v2 = float(int8_t((vw >> 16) & 0xFFu)) * vsc;
      v3 = float(int8_t(vw >> 24)) * vsc;
    } else {
      uint2 vw = *reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(vc_data) + kv_off + lane * 4);
      v0 = __uint_as_float(vw.x << 16);
      v1 = __uint_as_float(vw.x & 0xFFFF0000u);
      v2 = __uint_as_float(vw.y << 16);
      v3 = __uint_as_float(vw.y & 0xFFFF0000u);
    }

#pragma unroll
    for (int r = 0; r < 3; ++r) {
      float dot = fmaf(qv[r].x, k0, fmaf(qv[r].y, k1, fmaf(qv[r].z, k2, qv[r].w * k3)));
      float rb = rel_v[r] * bk;
      float score = __shfl(warp32_sum(dot + rb), 0);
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

  __shared__ float sm_m[4];
  __shared__ float sm_l[4];
  __shared__ float sm_o[4][HEAD_DIM];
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
    if (num_splits == 1) {
      float sink = sink_tok[h];
      gm = fmaxf(gm, sink);
      float w0 = (sm_m[0] == -FLT_MAX) ? 0.0f : expf(sm_m[0] - gm);
      float w1 = (sm_m[1] == -FLT_MAX) ? 0.0f : expf(sm_m[1] - gm);
      float w2 = (sm_m[2] == -FLT_MAX) ? 0.0f : expf(sm_m[2] - gm);
      float w3 = (sm_m[3] == -FLT_MAX) ? 0.0f : expf(sm_m[3] - gm);
      float den = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3 + expf(sink - gm);
      float acc = sm_o[0][tid] * w0 + sm_o[1][tid] * w1 + sm_o[2][tid] * w2 + sm_o[3][tid] * w3;
      float val = acc / den;
      float g = gate_tok[h * HEAD_DIM + tid];
      av_out[size_t(tok) * Q_DIM + h * HEAD_DIM + tid] = val / (1.0f + expf(-g));
    } else {
      float w0 = (sm_m[0] == -FLT_MAX) ? 0.0f : expf(sm_m[0] - gm);
      float w1 = (sm_m[1] == -FLT_MAX) ? 0.0f : expf(sm_m[1] - gm);
      float w2 = (sm_m[2] == -FLT_MAX) ? 0.0f : expf(sm_m[2] - gm);
      float w3 = (sm_m[3] == -FLT_MAX) ? 0.0f : expf(sm_m[3] - gm);
      float gl = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
      float acc = sm_o[0][tid] * w0 + sm_o[1][tid] * w1 + sm_o[2][tid] * w2 + sm_o[3][tid] * w3;
      size_t idx = (size_t(tok) * Q_HEADS + h) * num_splits + split;
      part_o[idx * HEAD_DIM + tid] = acc;
      if (tid == 0) {
        part_m[idx] = gm;
        part_l[idx] = gl;
      }
    }
    if (r < 2) __syncthreads();
  }
}

// The four-tap causal conv of each token over the tokens of its own stream before it: those in
// the batch (its run), then its stream's committed history.
// Input: x [P, D], the conv weights, every stream's committed history (stream 0's pointer), the
// batch, an optional residual. Output: out [P, D] and the staging history.
__global__ __launch_bounds__(128) void conv4_batch_kernel(
    const float *__restrict__ x_in,         // [P, D]
    const uint16_t *__restrict__ w_bf16,
    const float *__restrict__ w_f32,
    const float *__restrict__ hist_commit,  // [4, D] read-only!
    float *__restrict__ hist_step,          // [P, D] staging
    const int *__restrict__ batch_ptr,
    const float *__restrict__ residual,     // optional [P, D]
    float *__restrict__ out)                // [P, D]
{
  const int i = blockIdx.x * 128 + threadIdx.x;
  const int tok = blockIdx.y;
  if (i >= D) return;
  const StreamBatch *batch = stream_batch(batch_ptr);
  const StreamToken token = batch->token[tok];
  const int p = token.position;
  const float now = x_in[size_t(tok) * D + i];
  float sum = 0.0f;
#pragma unroll
  for (int lag = 0; lag < 4; ++lag) {
    float v;
    if (lag == 0) v = now;
    else if (lag <= token.run) v = x_in[size_t(tok - lag) * D + i];
    else v = (lag > p) ? 0.0f : hist_commit[size_t(token.stream) * STREAM_STATE_FLOATS + ((p - lag) & 3) * D + i];
    int idx = i * 4 + (3 - lag);
    float bw = w_f32 ? w_f32[idx] : bf16_to_f32(w_bf16[idx]);
    sum = fmaf(bw, v, sum);
  }
  hist_step[size_t(tok) * D + i] = now;
  out[size_t(tok) * D + i] = (now + sum) * 0.44721359549995793f + (residual ? residual[size_t(tok) * D + i] : 0.0f);
}

// The sum of SOURCES partial vectors per token, then the same conv as conv4_batch_kernel and the
// residual, in one launch. A thread owns one element across all P tokens, because the conv of a
// token reads the sums of the tokens of its run before it.
// Input: parts [P, SOURCES, D], the conv weights, every stream's committed history (stream 0's
// pointer), the batch, an optional residual. Output: out [P, D] and the staging history.
template <int SOURCES, int P>
__global__ __launch_bounds__(128) void sum_conv4_batch_kernel(
    const float *__restrict__ parts,        // [P, SOURCES, D]
    const uint16_t *__restrict__ w_bf16,
    const float *__restrict__ w_f32,
    const float *__restrict__ hist_commit,  // [4, D] read-only
    float *__restrict__ hist_step,          // [P, D] staging
    const int *__restrict__ batch_ptr,
    const float *__restrict__ residual,     // optional [P, D]
    float *__restrict__ out)                // [P, D]
{
  const int i = blockIdx.x * 128 + threadIdx.x;
  if (i >= D) return;
  const StreamBatch *batch = stream_batch(batch_ptr);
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
    const StreamToken token = batch->token[tok];
    const int p = token.position;
    float sum = 0.0f;
#pragma unroll
    for (int lag = 0; lag < 4; ++lag) {
      float v;
      if (lag == 0) v = now[tok];
      else if (lag <= token.run) v = now[lag <= tok ? tok - lag : 0];
      else v = (lag > p) ? 0.0f : hist_commit[size_t(token.stream) * STREAM_STATE_FLOATS + ((p - lag) & 3) * D + i];
      sum = fmaf(tap_weight[lag], v, sum);
    }
    hist_step[size_t(tok) * D + i] = now[tok];
    out[size_t(tok) * D + i] = (now[tok] + sum) * 0.44721359549995793f + (residual ? residual[size_t(tok) * D + i] : 0.0f);
  }
}

// Make the first n_commit tokens of the pass part of their streams' conv histories: each one's
// staged values go into its own stream's ring entry for its position.
// Input: the visits' history and staging pointers (stream 0's), the batch, how many tokens of
// the batch, counted from its first, are committed.
__global__ __launch_bounds__(256) void commit_conv_histories_kernel(
    const ConvCommitDesc *__restrict__ descs,
    const int *__restrict__ batch_ptr,
    int n_commit)
{
  const int j = blockIdx.x;
  const int i = blockIdx.y * 256 + threadIdx.x;
  if (i >= D) return;
  const StreamBatch *batch = stream_batch(batch_ptr);
  const ConvCommitDesc d = descs[j];
  // Every committed token in batch order, each into its own stream's ring. (The engine starts at
  // the last four, which is the same thing only while a batch is one run of one conversation.)
  for (int s = 0; s < n_commit; ++s) {
    const StreamToken token = batch->token[s];
    const size_t at = size_t(token.stream) * STREAM_STATE_FLOATS;
    int ring = token.position & 3;
    d.ah[at + ring * D + i] = d.ah_step[s * D + i];
    d.mh[at + ring * D + i] = d.mh_step[s * D + i];
    if (i < K_DIM) {
      d.kh[at + ring * K_DIM + i] = d.kh_step[s * K_DIM + i];
      d.vh[at + ring * K_DIM + i] = d.vh_step[s * K_DIM + i];
    }
  }
}

// The drafter's context rows for committed tokens: K head norm and RoPE at each token's own
// position, V as it is, written to its stream's ring (the drafter's local layers) or to the page
// its stream's table names (its global layer, which shares the pages of the model's caches).
// Input: kv_in [P, 2 * K_DIM], the K norm weight, the batch, the layer's cache arrays.
template <bool USE_Q8, bool LOCAL>
__global__ __launch_bounds__(128) void mtp_ctx_kv_write_kernel(
    const float *__restrict__ kv_in,
    const uint16_t *__restrict__ k_norm_w, // [HEAD_DIM]
    const int *__restrict__ batch_ptr,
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
  const StreamBatch *batch = stream_batch(batch_ptr);
  const StreamToken token = batch->token[tok];
  const int pos = token.position;
  const int slot = LOCAL ? stream_local_row(token.stream, pos) : stream_global_row(stream_page_table(batch, token.stream), pos);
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

// The drafter's attention for its block of eight draft slots: over the context rows before the
// anchor, which is the batch's first token, in the anchor's stream ([anchor - LOCAL_EXTENT,
// anchor) of its ring for a local layer, [0, anchor) through its page table for the global one),
// then over the eight slots themselves.
// Input: qkv [8, Q_DIM + 2 * K_DIM], the layer's cache arrays, the batch. Output: attn_out [8, Q_DIM].
template <bool USE_Q8, bool LOCAL>
__global__ __launch_bounds__(128) void mtp_dflare_attn_gqa3_kernel(
    const float *__restrict__ qkv,       // [8, Q_DIM + 2*K_DIM]
    const void *__restrict__ kc_data,
    const __half *__restrict__ kc_scale,
    const void *__restrict__ vc_data,
    const __half *__restrict__ vc_scale,
    const int *__restrict__ batch_ptr,
    float *__restrict__ attn_out)        // [8, Q_DIM]
{
  constexpr int STRIDE = Q_DIM + 2 * K_DIM;
  const StreamBatch *batch = stream_batch(batch_ptr);
  const StreamToken anchor = batch->token[0];
  const int *page_table = stream_page_table(batch, anchor.stream);
  const int anchor_pos = anchor.position;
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
    int slot = LOCAL ? stream_local_row(anchor.stream, pos) : stream_global_row(page_table, pos);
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


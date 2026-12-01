// SPDX-License-Identifier: FSL-1.1-ALv2
// How inkling_serve gets the engine to launch its own versions of seven kernels without a line
// of the engine changing. Include it before engine_hip.hip; stream_kernels_hip.cuh, included
// after, ends what this begins.
//
// The engine launches a kernel by name: `qkv_prep_write_batch<false, true><<<grid, block>>>(...)`.
// First the seven names are declared here, with the engine's own parameter lists. Then each name
// becomes a macro that takes arguments. Such a macro is only expanded where the name is followed
// by a parenthesis, which in the engine's source is true of a kernel's definition and never of a
// launch (a launch goes on with `<`). So the engine's definitions are read under another name,
// engine_<name>, and stay unused, while its launches still say <name> and so reach the kernels
// declared here and defined in stream_kernels_hip.cuh. A declaration that did not match the
// engine's call would not compile, and one that did not match its definition would not link.
#pragma once

#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

struct ConvCommitDesc;

template <bool USE_Q8, bool LOCAL>
__global__ __launch_bounds__(128) void qkv_prep_write_batch(
    float *qkvgr_base, const uint16_t *q_scale_bf16, const uint16_t *rel_scale_bf16, const uint16_t *kw_bf16, const float *kw_f32,
    const uint16_t *vw_bf16, const float *vw_f32, const float *k_tap_all, const float *v_tap_all, const float *kh_hist,
    const float *vh_hist, float *kh_step, float *vh_step, const int *batch_ptr, void *k_cache_data, __half *k_cache_scale,
    void *v_cache_data, __half *v_cache_scale, int capacity);

template <bool USE_Q8, bool LOCAL>
__global__ __launch_bounds__(128) void flash_decode_gqa3_batch_stage1(
    const float *qkvgr_base, const uint16_t *bank_bf16, const float *sink_all, const void *kc_data, const __half *kc_scale,
    const void *vc_data, const __half *vc_scale, const int *batch_ptr, int num_splits, float *part_o, float *part_m,
    float *part_l, float *av_out);

__global__ __launch_bounds__(128) void conv4_batch_kernel(
    const float *x_in, const uint16_t *w_bf16, const float *w_f32, const float *hist_commit, float *hist_step,
    const int *batch_ptr, const float *residual, float *out);

template <int SOURCES, int P>
__global__ __launch_bounds__(128) void sum_conv4_batch_kernel(
    const float *parts, const uint16_t *w_bf16, const float *w_f32, const float *hist_commit, float *hist_step,
    const int *batch_ptr, const float *residual, float *out);

__global__ __launch_bounds__(256) void commit_conv_histories_kernel(const ConvCommitDesc *descs, const int *batch_ptr, int n_commit);

template <bool USE_Q8, bool LOCAL>
__global__ __launch_bounds__(128) void mtp_ctx_kv_write_kernel(
    const float *kv_in, const uint16_t *k_norm_w, const int *batch_ptr, void *k_data, __half *k_scale, void *v_data,
    __half *v_scale, int capacity);

template <bool USE_Q8, bool LOCAL>
__global__ __launch_bounds__(128) void mtp_dflare_attn_gqa3_kernel(
    const float *qkv, const void *kc_data, const __half *kc_scale, const void *vc_data, const __half *vc_scale,
    const int *batch_ptr, float *attn_out);

#define qkv_prep_write_batch(...) engine_qkv_prep_write_batch(__VA_ARGS__)
#define flash_decode_gqa3_batch_stage1(...) engine_flash_decode_gqa3_batch_stage1(__VA_ARGS__)
#define conv4_batch_kernel(...) engine_conv4_batch_kernel(__VA_ARGS__)
#define sum_conv4_batch_kernel(...) engine_sum_conv4_batch_kernel(__VA_ARGS__)
#define commit_conv_histories_kernel(...) engine_commit_conv_histories_kernel(__VA_ARGS__)
#define mtp_ctx_kv_write_kernel(...) engine_mtp_ctx_kv_write_kernel(__VA_ARGS__)
#define mtp_dflare_attn_gqa3_kernel(...) engine_mtp_dflare_attn_gqa3_kernel(__VA_ARGS__)

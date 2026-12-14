// SPDX-License-Identifier: Apache-2.0
// Dual-target CUDA (NVIDIA SM80/90/100/120) + ROCm HIP (AMD gfx1200/942/950) helpers.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  #include <hip/hip_fp16.h>
  #include <hip/hip_runtime.h>
  using gpuStream_t = hipStream_t;
  using gpuError_t  = hipError_t;
  #define GPU_SUCCESS hipSuccess
  #define gpuMemcpyAsync hipMemcpyAsync
  #define gpuMemcpyDeviceToDevice hipMemcpyDeviceToDevice
  #define gpuMemsetAsync hipMemsetAsync
  #define gpuGetLastError hipGetLastError
  #define GPU_LAUNCH(k, grid, block, smem, stream, ...) \
      hipLaunchKernelGGL(k, grid, block, smem, stream, __VA_ARGS__)
  __device__ __forceinline__ float gpu_shfl_down32(float v, int off) {
    return __shfl_down(v, off, 32);
  }
  __device__ __forceinline__ float gpu_shfl_xor32(float v, int mask) {
    return __shfl_xor(v, mask, 32);
  }
  __device__ __forceinline__ float gpu_shfl_idx32(float v, int srcLane) {
    return __shfl(v, srcLane, 32);
  }
  __device__ __forceinline__ uint32_t gpu_shfl_idx32_u32(uint32_t v, int srcLane) {
    return __shfl(v, srcLane, 32);
  }
  __device__ __forceinline__ uint32_t gpu_shfl_up32_u32(uint32_t v, int delta) {
    return __shfl_up(v, delta, 32);
  }
  __device__ __forceinline__ uint32_t gpu_ubfe_u32(uint32_t src, uint32_t offset, uint32_t width) {
    if (offset >= 32u || width == 0u) return 0u;
    const uint32_t shifted = src >> offset;
    return (width >= 32u) ? shifted : (shifted & ((1u << width) - 1u));
  }
#else
  #include <cuda_fp16.h>
  #include <cuda_runtime.h>
  using gpuStream_t = cudaStream_t;
  using gpuError_t  = cudaError_t;
  #define GPU_SUCCESS cudaSuccess
  #define gpuMemcpyAsync cudaMemcpyAsync
  #define gpuMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
  #define gpuMemsetAsync cudaMemsetAsync
  #define gpuGetLastError cudaGetLastError
  #define GPU_LAUNCH(k, grid, block, smem, stream, ...) \
      k<<<grid, block, smem, stream>>>(__VA_ARGS__)
  __device__ __forceinline__ float gpu_shfl_down32(float v, int off) {
    return __shfl_down_sync(0xFFFFFFFFu, v, off, 32);
  }
  __device__ __forceinline__ float gpu_shfl_xor32(float v, int mask) {
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask, 32);
  }
  __device__ __forceinline__ float gpu_shfl_idx32(float v, int srcLane) {
    return __shfl_sync(0xFFFFFFFFu, v, srcLane, 32);
  }
  __device__ __forceinline__ uint32_t gpu_shfl_idx32_u32(uint32_t v, int srcLane) {
    return __shfl_sync(0xFFFFFFFFu, v, srcLane, 32);
  }
  __device__ __forceinline__ uint32_t gpu_shfl_up32_u32(uint32_t v, int delta) {
    return __shfl_up_sync(0xFFFFFFFFu, v, delta, 32);
  }
  __device__ __forceinline__ uint32_t gpu_ubfe_u32(uint32_t src, uint32_t offset, uint32_t width) {
    // Plain shift+mask lets ptxas fuse into SHF+LOP3 (or single LOP3/SHF) on SM120
    // instead of emitting slow SGXT instructions for inline PTX bfe.u32.
    if (offset >= 32u || width == 0u) return 0u;
    const uint32_t shifted = src >> offset;
    return (width >= 32u) ? shifted : (shifted & ((1u << width) - 1u));
  }
#endif

__device__ __forceinline__ float bf16_to_f32_u16(uint16_t b) {
  return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float f) {
  uint32_t u = __float_as_uint(f);
  // Preserve NaN quiet bit; round-to-nearest-even for normal/subnormal values.
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return uint16_t(u >> 16);
}

__device__ __forceinline__ float warp_sum32(float v) {
  v += gpu_shfl_xor32(v, 16);
  v += gpu_shfl_xor32(v, 8);
  v += gpu_shfl_xor32(v, 4);
  v += gpu_shfl_xor32(v, 2);
  v += gpu_shfl_xor32(v, 1);
  return v;
}

// Inline pointer list passed by value to DepthMix kernels (zero H2D memcpy, Graph-capturable).
struct PtrList8 {
  const uint16_t *p[8];
  int count;
};

struct TrellisExpertMeta {
  const uint32_t *words;   // [rows/32, cols/32, bits, 32] Wave32 coalesced packed choices
  const uint8_t *starts;   // [rows] initial 8-bit state per row
  float scale;
  uint8_t bits;            // 2, 3, 4, or 5
  uint8_t pad[3];
};

// Fixed-size GPU-side deduplication schedule for batched MoE (B up to 128 -> M <= 1024 slots).
// Appended tile16_* and tile32_* fields stay well inside NativeWorkspace.dedup_plan
// (8192 int32s = 32 KB) while keeping all original field offsets byte-identical.
struct TrellisDedupPlan {
  int32_t unique_count;
  int32_t unique_expert[128];
  int32_t count[128];
  int32_t offset[128];
  int32_t tok_idx[1024];
  int32_t slot_idx[1024];
  int32_t tile16_count;
  int32_t tile16_u[192];
  int32_t tile16_base[192];
  int32_t tile32_count;
  int32_t tile32_u[160];
  int32_t tile32_base[160];
};

// Pass-by-value descriptor for fused multi-output 5-bit b5c launch (Q/K/V/Rel/Gate in 1 launch!).
struct B5CProjItem {
  const uint32_t *words;
  const __half *scales;
  const uint16_t *x_bf16;
  uint16_t *out_bf16;
  int rows;
  int rg_start;
  int rg_end;
};

struct B5CMulti5Desc {
  B5CProjItem items[5];
  int count;
  int total_rgs;
  int cols;
};

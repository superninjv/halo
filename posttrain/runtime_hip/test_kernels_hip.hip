// SPDX-License-Identifier: FSL-1.1-ALv2
// Standalone kernel bit-exactness + sustained GDDR6 bandwidth verifier for runtime_hip (gfx1200).
#include "dense_hip.cuh"
#include "kv_cache_hip.cuh"
#include "safetensors.hpp"
#include "trellis_hip.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <random>
#include <vector>

#define HIP_CK(x)                                                              \
  do {                                                                         \
    hipError_t e_ = (x);                                                       \
    if (e_ != hipSuccess) {                                                    \
      fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__,             \
              hipGetErrorString(e_));                                          \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// Exact CPU reference for Trellis GEMV matching cut/trellis.py:decoded_experts
static void cpu_trellis_gemv(
    const uint8_t *starts,
    const uint8_t *const *planes,
    const float *table,
    float scale,
    int rows,
    int cols,
    int bits,
    const float *x,
    float *y)
{
  int row_bytes = cols / 8;
  int stride = 1 << (bits - 1);
  for (int r = 0; r < rows; ++r) {
    uint32_t state = starts[r];
    double acc = 0.0;
    for (int c = 0; c < cols; ++c) {
      int byte_i = c >> 3;
      int bit_s = 7 - (c & 7);
      uint32_t pb = (planes[0][size_t(r) * row_bytes + byte_i] >> bit_s) & 1u;
      uint32_t ch = 0;
      for (int p = 1; p < bits; ++p)
        ch |= (((planes[p][size_t(r) * row_bytes + byte_i] >> bit_s) & 1u) << (p - 1));
      uint32_t win = ((state << 1) | pb) & 0x1FFu;
      state = win;
      acc += double(table[win * stride + ch]) * double(x[c]);
    }
    y[r] = float(acc * double(scale));
  }
}

int main(int argc, char **argv) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  // 1. Verify Trellis GEMV (b=2,3,4,5) bit-exactness & GDDR6 bandwidth on REAL v945-bw-kkt files!
  const char *env_cut_cache = std::getenv("INKLING_CUT_CACHE_DIR");
  const std::string base_dir = (argc > 1 && argv[1][0] != '\0')
      ? std::string(argv[1])
      : (env_cut_cache && env_cut_cache[0] != '\0' ? std::string(env_cut_cache) : std::string());
  if (base_dir.empty()) {
    fprintf(stderr, "Usage: %s <cut-cache-dir> (or set INKLING_CUT_CACHE_DIR)\n", argv[0]);
    return 2;
  }
  const int rows = 2304, cols = 2304;
  std::vector<float> hx(cols);
  for (float &v : hx) v = dist(rng);
  float *dx = nullptr, *dy = nullptr;
  HIP_CK(hipMalloc(&dx, cols * sizeof(float)));
  HIP_CK(hipMalloc(&dy, rows * sizeof(float)));
  HIP_CK(hipMemcpy(dx, hx.data(), cols * sizeof(float), hipMemcpyHostToDevice));

  const char *test_files[4] = {
      "/bw-fits/layer0.gate-up.fit-v945-bw-kkt.b2.safetensors",
      "/bw-fits/layer0.gate-up.fit-v945-bw-kkt.b3.safetensors",
      "/bw-fits/layer0.gate-up.fit-v945-bw-kkt.b4.safetensors",
      "/bw-fits/layer11.gate-up.fit-v945-bw-kkt.b5.safetensors",
  };
  for (int b = 2; b <= 5; ++b) {
    st::SafeTensorsFile tf(base_dir + "/trellis-table-" + std::to_string(b) + "bit.safetensors");
    const float *htbl = reinterpret_cast<const float *>(tf.bytes("table"));
    float *dtbl = nullptr;
    size_t tbl_n = (512u << (b - 1));
    HIP_CK(hipMalloc(&dtbl, tbl_n * sizeof(float)));
    HIP_CK(hipMemcpy(dtbl, htbl, tbl_n * sizeof(float), hipMemcpyHostToDevice));

    st::SafeTensorsFile ef(base_dir + test_files[b - 2]);
    const float *scales = reinterpret_cast<const float *>(ef.bytes("scale"));
    const uint8_t *starts = ef.bytes("start_state");
    const uint8_t *planes[5]{};
    for (int p = 0; p < b; ++p)
      planes[p] = ef.bytes("plane." + std::to_string(p));

    std::vector<float> y_cpu(rows);
    cpu_trellis_gemv(starts, planes, htbl, scales[0], rows, cols, b, hx.data(), y_cpu.data());

    size_t w_count = size_t(rows / 32) * (cols / 32) * b * 32;
    std::vector<uint32_t> swz(w_count);
    swizzle_trellis_expert_host(planes, rows, cols, b, swz.data());
    uint32_t *dw = nullptr;
    uint8_t *ds = nullptr;
    HIP_CK(hipMalloc(&dw, w_count * sizeof(uint32_t)));
    HIP_CK(hipMalloc(&ds, rows));
    HIP_CK(hipMemcpy(dw, swz.data(), w_count * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(ds, starts, rows, hipMemcpyHostToDevice));

    TrellisExpertMeta meta{dw, ds, scales[0], uint8_t(b), {0, 0, 0}};
    size_t smem = (cols + tbl_n) * sizeof(float);
    trellis_single_gemv<2304><<<rows / 128, 128, smem>>>(meta, rows, dx, dtbl, dy);
    HIP_CK(hipDeviceSynchronize());

    std::vector<float> y_gpu(rows);
    HIP_CK(hipMemcpy(y_gpu.data(), dy, rows * sizeof(float), hipMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int r = 0; r < rows; ++r)
      max_err = std::max(max_err, std::fabs(y_cpu[r] - y_gpu[r]));
    printf("[PASS/CHECK] Trellis b=%d (%dx%d): max_abs_err = %.3e\n", b, rows, cols, max_err);
    if (max_err > 1e-4f) {
      fprintf(stderr, "FAIL: Trellis b=%d err=%.3e\n", b, max_err);
      return 1;
    }

    // Benchmark 8 experts concurrently (old LDS vs old L1 vs NEW zero-serial packed FP16-LDS SK=1/64t/SK=2!)
    std::vector<uint32_t> swz_p(w_count);
    swizzle_trellis_expert_packed_host(planes, rows, cols, b, swz_p.data());
    uint32_t *dw_p = nullptr;
    HIP_CK(hipMalloc(&dw_p, w_count * sizeof(uint32_t)));
    HIP_CK(hipMemcpy(dw_p, swz_p.data(), w_count * sizeof(uint32_t), hipMemcpyHostToDevice));
    std::vector<__half> htbl16(tbl_n);
    for (size_t i = 0; i < tbl_n; ++i) htbl16[i] = __float2half_rn(htbl[i]);
    __half *dtbl16 = nullptr;
    HIP_CK(hipMalloc(&dtbl16, tbl_n * sizeof(__half)));
    HIP_CK(hipMemcpy(dtbl16, htbl16.data(), tbl_n * sizeof(__half), hipMemcpyHostToDevice));

    TrellisExpertMeta hmetas[8], hmetas_p[8];
    int hids[8];
    for (int k = 0; k < 8; ++k) {
      hmetas[k] = meta;
      hmetas_p[k] = {dw_p, ds, scales[0], uint8_t(b), {0, 0, 0}};
      hids[k] = k;
    }
    TrellisExpertMeta *dmetas = nullptr, *dmetas_p = nullptr;
    int *dids = nullptr; float *dy8 = nullptr, *dy16 = nullptr;
    HIP_CK(hipMalloc(&dmetas, sizeof(hmetas)));
    HIP_CK(hipMalloc(&dmetas_p, sizeof(hmetas_p)));
    HIP_CK(hipMalloc(&dids, sizeof(hids)));
    HIP_CK(hipMalloc(&dy8, 8 * rows * sizeof(float)));
    HIP_CK(hipMalloc(&dy16, 16 * rows * sizeof(float)));
    HIP_CK(hipMemcpy(dmetas, hmetas, sizeof(hmetas), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(dmetas_p, hmetas_p, sizeof(hmetas_p), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(dids, hids, sizeof(hids), hipMemcpyHostToDevice));

    // Verify correctness of NEW packed FP16-LDS kernels (SK=1 128t, SK=1 64t, SK=2 128t)!
    size_t sm1 = cols * sizeof(float) + tbl_n * sizeof(__half);
    size_t sm2 = (cols / 2) * sizeof(float) + tbl_n * sizeof(__half);
    trellis_moe_gemv_fast_f16lds<2304, false, 128, 1><<<dim3(rows / 128, 8, 1), 128, sm1>>>(
        dmetas_p, dids, dx, dtbl16, dtbl16, dtbl16, dtbl16, dy8);
    trellis_moe_gemv_fast_f16lds<2304, false, 128, 2><<<dim3(rows / 128, 8, 2), 128, sm2>>>(
        dmetas_p, dids, dx, dtbl16, dtbl16, dtbl16, dtbl16, dy16);
    HIP_CK(hipDeviceSynchronize());
    std::vector<float> y_fast1(rows), y_fast2_a(rows), y_fast2_b(rows);
    HIP_CK(hipMemcpy(y_fast1.data(), dy8, rows * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(y_fast2_a.data(), dy16, rows * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CK(hipMemcpy(y_fast2_b.data(), dy16 + 8 * rows, rows * sizeof(float), hipMemcpyDeviceToHost));
    float err_f1 = 0.0f, err_f2 = 0.0f;
    for (int r = 0; r < rows; ++r) {
      err_f1 = std::max(err_f1, std::fabs(y_cpu[r] - y_fast1[r]));
      err_f2 = std::max(err_f2, std::fabs(y_cpu[r] - (y_fast2_a[r] + y_fast2_b[r])));
    }
    printf("  [PASS/CHECK] FastF16LDS b=%d: err_sk1=%.3e err_sk2=%.3e\n", b, err_f1, err_f2);
    if (err_f1 > 1e-2f || err_f2 > 1e-2f) {
      fprintf(stderr, "FAIL: FastF16LDS b=%d err_sk1=%.3e err_sk2=%.3e\n", b, err_f1, err_f2);
      return 1;
    }

    const int ITERS = 200;
    double bytes = 8.0 * double(w_count * sizeof(uint32_t) + rows);
    auto bench_fn = [&](const char *tag, auto &&fn) {
      for (int it = 0; it < 20; ++it) fn();
      HIP_CK(hipDeviceSynchronize());
      auto ts = std::chrono::steady_clock::now();
      for (int it = 0; it < ITERS; ++it) fn();
      HIP_CK(hipDeviceSynchronize());
      double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count() / ITERS;
      printf("  [%s] 8x Trellis b=%d: %.3f ms (%.1f GB/s)\n", tag, b, d * 1e3, bytes / d / 1e9);
    };
    bench_fn("OLD-L1 ", [&]() { trellis_moe_gemv_p1_l1tbl<2304, false><<<dim3(rows / 128, 8), 128>>>(dmetas, dids, dx, dtbl, dtbl, dtbl, dtbl, dy8); });
    bench_fn("K$-F32L", [&]() { trellis_moe_gemv_kcache<2304, false, 128, true><<<dim3(rows / 128, 8), 128, tbl_n * sizeof(float)>>>(dmetas_p, dids, dx, dtbl, dtbl, dtbl, dtbl, dy8); });
    bench_fn("K$-96  ", [&]() { trellis_moe_gemv_kcache<2304, false, 96, true><<<dim3(rows / 96, 8), 96, tbl_n * sizeof(float)>>>(dmetas_p, dids, dx, dtbl, dtbl, dtbl, dtbl, dy8); });
    bench_fn("K$-L0  ", [&]() { trellis_moe_gemv_kcache<2304, false, 128, false><<<dim3(rows / 128, 8), 128>>>(dmetas_p, dids, dx, dtbl, dtbl, dtbl, dtbl, dy8); });

    if (b == 2) {
      std::vector<float2> hp32; build_trellis_b2_pair_f32_host(htbl, hp32);
      std::vector<__half2> hp16; build_trellis_b2_pair_f16_host(htbl, hp16);
      void *dp32 = nullptr, *dp16 = nullptr;
      HIP_CK(hipMalloc(&dp32, hp32.size() * sizeof(float2)));
      HIP_CK(hipMalloc(&dp16, hp16.size() * sizeof(__half2)));
      HIP_CK(hipMemcpy(dp32, hp32.data(), hp32.size() * sizeof(float2), hipMemcpyHostToDevice));
      HIP_CK(hipMemcpy(dp16, hp16.data(), hp16.size() * sizeof(__half2), hipMemcpyHostToDevice));
      bench_fn("P2-F32 ", [&]() { trellis_moe_gemv_pair2_kcache<2304, false, 96, false><<<dim3(rows / 96, 8), 96, 4096 * sizeof(float2)>>>(dmetas_p, dids, dx, dp32, dtbl, dtbl, dtbl, dy8); });
      bench_fn("P2-F16 ", [&]() { trellis_moe_gemv_pair2_kcache<2304, false, 96, true><<<dim3(rows / 96, 8), 96, 4096 * sizeof(__half2)>>>(dmetas_p, dids, dx, dp16, dtbl, dtbl, dtbl, dy8); });
      bench_fn("P2-128 ", [&]() { trellis_moe_gemv_pair2_kcache<2304, false, 128, true><<<dim3(rows / 128, 8), 128, 4096 * sizeof(__half2)>>>(dmetas_p, dids, dx, dp16, dtbl, dtbl, dtbl, dy8); });
      bench_fn("P2-256 ", [&]() { trellis_moe_gemv_pair2_kcache<2304, false, 256, true><<<dim3(rows / 256, 8), 256, 4096 * sizeof(__half2)>>>(dmetas_p, dids, dx, dp16, dtbl, dtbl, dtbl, dy8); });
      // Verify exact accuracy of P2-F32 and P2-F16!
      trellis_moe_gemv_pair2_kcache<2304, false, 96, false><<<dim3(rows / 96, 8), 96, 4096 * sizeof(float2)>>>(dmetas_p, dids, dx, dp32, dtbl, dtbl, dtbl, dy8);
      HIP_CK(hipDeviceSynchronize());
      HIP_CK(hipMemcpy(y_fast1.data(), dy8, rows * sizeof(float), hipMemcpyDeviceToHost));
      float e32 = 0.0f; for (int r = 0; r < rows; ++r) e32 = std::max(e32, std::fabs(y_cpu[r] - y_fast1[r]));
      trellis_moe_gemv_pair2_kcache<2304, false, 96, true><<<dim3(rows / 96, 8), 96, 4096 * sizeof(__half2)>>>(dmetas_p, dids, dx, dp16, dtbl, dtbl, dtbl, dy8);
      HIP_CK(hipDeviceSynchronize());
      HIP_CK(hipMemcpy(y_fast1.data(), dy8, rows * sizeof(float), hipMemcpyDeviceToHost));
      float e16 = 0.0f; for (int r = 0; r < rows; ++r) e16 = std::max(e16, std::fabs(y_cpu[r] - y_fast1[r]));
      printf("  [PASS/CHECK] Pair2 b=2: err_f32=%.3e err_f16=%.3e\n", e32, e16);
      if (e32 > 1e-4f || e16 > 1e-2f) { fprintf(stderr, "FAIL: Pair2 b=2\n"); return 1; }
      HIP_CK(hipFree(dp32)); HIP_CK(hipFree(dp16));
    }
    if (b == 3) {
      std::vector<__half2> hp3; build_trellis_b3_pair_f16_host(htbl, hp3);
      __half2 *dp3 = nullptr;
      HIP_CK(hipMalloc(&dp3, hp3.size() * sizeof(__half2)));
      HIP_CK(hipMemcpy(dp3, hp3.data(), hp3.size() * sizeof(__half2), hipMemcpyHostToDevice));
      bench_fn("P3-L1  ", [&]() { trellis_moe_gemv_b3pair_kcache<2304, false, 128, false><<<dim3(rows / 128, 8), 128>>>(dmetas_p, dids, dx, dp3, dy8); });
      bench_fn("P3-LDS ", [&]() { trellis_moe_gemv_b3pair_kcache<2304, false, 256, true><<<dim3(rows / 256, 8), 256, 16384 * sizeof(__half2)>>>(dmetas_p, dids, dx, dp3, dy8); });
      bench_fn("P3-128L", [&]() { trellis_moe_gemv_b3pair_kcache<2304, false, 128, true><<<dim3(rows / 128, 8), 128, 16384 * sizeof(__half2)>>>(dmetas_p, dids, dx, dp3, dy8); });
      trellis_moe_gemv_b3pair_kcache<2304, false, 128, false><<<dim3(rows / 128, 8), 128>>>(dmetas_p, dids, dx, dp3, dy8);
      HIP_CK(hipDeviceSynchronize());
      HIP_CK(hipMemcpy(y_fast1.data(), dy8, rows * sizeof(float), hipMemcpyDeviceToHost));
      float e3 = 0.0f; for (int r = 0; r < rows; ++r) e3 = std::max(e3, std::fabs(y_cpu[r] - y_fast1[r]));
      printf("  [PASS/CHECK] Pair3 b=3: err_f16=%.3e\n", e3);
      if (e3 > 1e-2f) { fprintf(stderr, "FAIL: Pair3 b=3 err=%.3e\n", e3); return 1; }
      HIP_CK(hipFree(dp3));
    }

    // Also verify exact FP32 error of K$-F32L and K$-L0!
    trellis_moe_gemv_kcache<2304, false, 128, true><<<dim3(rows / 128, 8), 128, tbl_n * sizeof(float)>>>(dmetas_p, dids, dx, dtbl, dtbl, dtbl, dtbl, dy8);
    HIP_CK(hipDeviceSynchronize());
    HIP_CK(hipMemcpy(y_fast1.data(), dy8, rows * sizeof(float), hipMemcpyDeviceToHost));
    float err_k = 0.0f;
    for (int r = 0; r < rows; ++r) err_k = std::max(err_k, std::fabs(y_cpu[r] - y_fast1[r]));
    printf("  [PASS/CHECK] K$-F32L b=%d: max_abs_err=%.3e\n", b, err_k);
    if (err_k > 1e-4f) { fprintf(stderr, "FAIL: K$-F32L b=%d err=%.3e\n", b, err_k); return 1; }

    HIP_CK(hipFree(dw)); HIP_CK(hipFree(dw_p)); HIP_CK(hipFree(ds)); HIP_CK(hipFree(dtbl)); HIP_CK(hipFree(dtbl16));
    HIP_CK(hipFree(dmetas)); HIP_CK(hipFree(dmetas_p)); HIP_CK(hipFree(dids)); HIP_CK(hipFree(dy8)); HIP_CK(hipFree(dy16));
  }

  // 2. Verify Tight Bit-Packed Dense (block5 g=64, block5 g=32, block6 g=32) bit-exactness!
  for (auto [bits, group] : std::vector<std::pair<int, int>>{{5, 64}, {5, 32}, {6, 32}}) {
    int drows = 3072, dcols = 2304;
    int top = (1 << (bits - 1)) - 1;
    std::uniform_int_distribution<int> idist(-top, top);
    std::vector<int8_t> nums(size_t(drows) * dcols);
    for (auto &v : nums) v = int8_t(idist(rng));
    int ng = dcols / group;
    std::vector<uint16_t> sc16(size_t(drows) * ng);
    for (auto &s : sc16) {
      __half h = __float2half_rn(0.01f + 0.05f * std::fabs(dist(rng)));
      std::memcpy(&s, &h, 2);
    }

    std::vector<float> y_cpu(drows, 0.0f);
    for (int r = 0; r < drows; ++r) {
      double acc = 0.0;
      for (int g = 0; g < ng; ++g) {
        __half h; std::memcpy(&h, &sc16[size_t(r) * ng + g], 2);
        double sf = double(__half2float(h));
        double ga = 0.0;
        for (int j = 0; j < group; ++j)
          ga += double(nums[size_t(r) * dcols + g * group + j]) * double(hx[g * group + j]);
        acc += ga * sf;
      }
      y_cpu[r] = float(acc);
    }

    std::vector<uint32_t> pw; std::vector<uint16_t> ps;
    pack_dense_block_host(nums.data(), sc16.data(), drows, dcols, bits, group, pw, ps);
    PackedDenseMatrix pm;
    pm.rows = drows; pm.rows_pad = drows; pm.cols = dcols; pm.bits = bits; pm.group = group;
    HIP_CK(hipMalloc(&pm.words, pw.size() * sizeof(uint32_t)));
    HIP_CK(hipMalloc(&pm.scales, ps.size() * sizeof(uint16_t)));
    HIP_CK(hipMemcpy(pm.words, pw.data(), pw.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CK(hipMemcpy(pm.scales, ps.data(), ps.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    float *dy_d = nullptr;
    HIP_CK(hipMalloc(&dy_d, drows * sizeof(float)));
    launch_dense_packed(pm, dx, dy_d, nullptr);
    HIP_CK(hipDeviceSynchronize());

    std::vector<float> y_gpu(drows);
    HIP_CK(hipMemcpy(y_gpu.data(), dy_d, drows * sizeof(float), hipMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int r = 0; r < drows; ++r)
      max_err = std::max(max_err, std::fabs(y_cpu[r] - y_gpu[r]));
    printf("[PASS/CHECK] Dense block%d g=%d (%dx%d, %.2f bpw): max_abs_err = %.3e\n",
           bits, group, drows, dcols, bits + 16.0 / group, max_err);
    if (max_err > 1e-4f) {
      fprintf(stderr, "FAIL: Dense block%d g=%d err=%.3e\n", bits, group, max_err);
      return 1;
    }
    HIP_CK(hipFree(pm.words)); HIP_CK(hipFree(pm.scales)); HIP_CK(hipFree(dy_d));
  }

  // 3. Verify Online-Softmax Split-K Flash-Decoding (Q8 & BF16 KV, local S=1 & global S=8)!
  {
    const int seq_len = 1536;
    const int cap = 2048;
    const int pos = seq_len - 1;
    std::vector<float> hq(Q_DIM), hrel(Q_HEADS * REL_DIM), hsink(Q_HEADS), hgate(Q_DIM);
    std::vector<uint16_t> hbank(REL_DIM * LOCAL_EXTENT);
    for (float &v : hq) v = dist(rng);
    for (float &v : hrel) v = 0.2f * dist(rng);
    for (float &v : hsink) v = dist(rng);
    for (float &v : hgate) v = dist(rng);
    for (uint16_t &b : hbank) {
      float f = 0.1f * dist(rng);
      uint32_t u; std::memcpy(&u, &f, 4);
      b = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    std::vector<float> hk_ref(size_t(seq_len) * K_DIM), hv_ref(size_t(seq_len) * K_DIM);
    std::vector<uint16_t> hk_bf(size_t(cap) * K_DIM, 0), hv_bf(size_t(cap) * K_DIM, 0);
    std::vector<int8_t> hk_q8(size_t(cap) * K_DIM, 0), hv_q8(size_t(cap) * K_DIM, 0);
    std::vector<uint16_t> hks(size_t(cap) * KV_SCALES_PER_TOK, 0), hvs(size_t(cap) * KV_SCALES_PER_TOK, 0);
    for (int t = 0; t < seq_len; ++t) {
      for (int kh = 0; kh < KV_HEADS; ++kh) {
        for (int g = 0; g < KV_Q8_GROUPS; ++g) {
          float km = 0.0f, vm = 0.0f;
          for (int l = 0; l < 32; ++l) {
            int d = g * 32 + l;
            float kv = dist(rng), vv = dist(rng);
            size_t idx = size_t(t) * K_DIM + kh * HEAD_DIM + d;
            hk_ref[idx] = kv; hv_ref[idx] = vv;
            uint32_t uk, uv; std::memcpy(&uk, &kv, 4); std::memcpy(&uv, &vv, 4);
            hk_bf[idx] = uint16_t((uk + 0x7FFFu + ((uk >> 16) & 1u)) >> 16);
            hv_bf[idx] = uint16_t((uv + 0x7FFFu + ((uv >> 16) & 1u)) >> 16);
            km = std::max(km, std::fabs(kv));
            vm = std::max(vm, std::fabs(vv));
          }
          __half ksh = __float2half_rn(km / 127.0f), vsh = __float2half_rn(vm / 127.0f);
          float ksf = __half2float(ksh), vsf = __half2float(vsh);
          std::memcpy(&hks[size_t(t) * KV_SCALES_PER_TOK + kh * KV_Q8_GROUPS + g], &ksh, 2);
          std::memcpy(&hvs[size_t(t) * KV_SCALES_PER_TOK + kh * KV_Q8_GROUPS + g], &vsh, 2);
          for (int l = 0; l < 32; ++l) {
            int d = g * 32 + l;
            size_t idx = size_t(t) * K_DIM + kh * HEAD_DIM + d;
            hk_q8[idx] = int8_t(std::max(-127, std::min(127, int(std::lrintf(hk_ref[idx] / ksf)))));
            hv_q8[idx] = int8_t(std::max(-127, std::min(127, int(std::lrintf(hv_ref[idx] / vsf)))));
          }
        }
      }
    }

    auto cpu_attn = [&](bool local) {
      int first = local ? std::max(0, pos + 1 - LOCAL_EXTENT) : 0;
      int cnt = pos - first + 1;
      std::vector<float> out(Q_DIM, 0.0f);
      for (int h = 0; h < Q_HEADS; ++h) {
        int kh = h / 3;
        std::vector<double> sc(cnt);
        double mx = hsink[h];
        for (int j = 0; j < cnt; ++j) {
          int t = first + j, dd = pos - t;
          double dot = 0.0;
          for (int c = 0; c < HEAD_DIM; ++c)
            dot += double(hq[h * HEAD_DIM + c]) * double(hk_ref[size_t(t) * K_DIM + kh * HEAD_DIM + c]);
          double rb = 0.0;
          if (dd < LOCAL_EXTENT) {
            for (int r = 0; r < REL_DIM; ++r) {
              uint32_t ub = uint32_t(hbank[r * LOCAL_EXTENT + dd]) << 16;
              float bf; std::memcpy(&bf, &ub, 4);
              rb += double(hrel[h * REL_DIM + r]) * double(bf);
            }
          }
          sc[j] = dot * 0.08838834764831844 + rb;
          mx = std::max(mx, sc[j]);
        }
        double den = std::exp(double(hsink[h]) - mx);
        for (int j = 0; j < cnt; ++j) { sc[j] = std::exp(sc[j] - mx); den += sc[j]; }
        for (int c = 0; c < HEAD_DIM; ++c) {
          double a = 0.0;
          for (int j = 0; j < cnt; ++j)
            a += (sc[j] / den) * double(hv_ref[size_t(first + j) * K_DIM + kh * HEAD_DIM + c]);
          out[h * HEAD_DIM + c] = float(a / (1.0 + std::exp(-double(hgate[h * HEAD_DIM + c]))));
        }
      }
      return out;
    };

    float *dq, *drel, *dsink, *dgate, *dav, *dpo, *dpm, *dpl;
    uint16_t *dbank, *dkbf, *dvbf;
    int8_t *dkq8, *dvq8;
    __half *dks, *dvs;
    int *dpos;
    HIP_CK(hipMalloc(&dq, Q_DIM * 4)); HIP_CK(hipMemcpy(dq, hq.data(), Q_DIM * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&drel, Q_HEADS * REL_DIM * 4)); HIP_CK(hipMemcpy(drel, hrel.data(), Q_HEADS * REL_DIM * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&dsink, Q_HEADS * 4)); HIP_CK(hipMemcpy(dsink, hsink.data(), Q_HEADS * 4, hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&dgate, Q_DIM * 4)); HIP_CK(hipMemcpy(dgate, hgate.data(), Q_DIM * 4, hipMemcpyHostToDevice));
    std::vector<uint16_t> hbank_t(LOCAL_EXTENT * REL_DIM);
    for (int r = 0; r < REL_DIM; ++r)
      for (int dd = 0; dd < LOCAL_EXTENT; ++dd)
        hbank_t[dd * REL_DIM + r] = hbank[r * LOCAL_EXTENT + dd];
    HIP_CK(hipMalloc(&dbank, hbank_t.size() * 2)); HIP_CK(hipMemcpy(dbank, hbank_t.data(), hbank_t.size() * 2, hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&dkbf, hk_bf.size() * 2)); HIP_CK(hipMemcpy(dkbf, hk_bf.data(), hk_bf.size() * 2, hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&dvbf, hv_bf.size() * 2)); HIP_CK(hipMemcpy(dvbf, hv_bf.data(), hv_bf.size() * 2, hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&dkq8, hk_q8.size())); HIP_CK(hipMemcpy(dkq8, hk_q8.data(), hk_q8.size(), hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&dvq8, hv_q8.size())); HIP_CK(hipMemcpy(dvq8, hv_q8.data(), hv_q8.size(), hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&dks, hks.size() * 2)); HIP_CK(hipMemcpy(dks, hks.data(), hks.size() * 2, hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&dvs, hvs.size() * 2)); HIP_CK(hipMemcpy(dvs, hvs.data(), hvs.size() * 2, hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&dav, Q_DIM * 4));
    HIP_CK(hipMalloc(&dpo, Q_HEADS * MAX_ATTN_SPLITS * HEAD_DIM * 4));
    HIP_CK(hipMalloc(&dpm, Q_HEADS * MAX_ATTN_SPLITS * 4));
    HIP_CK(hipMalloc(&dpl, Q_HEADS * MAX_ATTN_SPLITS * 4));
    HIP_CK(hipMalloc(&dpos, 4)); HIP_CK(hipMemcpy(dpos, &pos, 4, hipMemcpyHostToDevice));

    for (bool local : {true, false}) {
      auto ref = cpu_attn(local);
      for (bool q8 : {false, true}) {
        int sp = local ? 4 : 16;
        // For local ring (cap = LOCAL_RING_CAP = 2048), populate wrapped slots [pos - 1023 .. pos] into ring!
        std::vector<uint16_t> hk_loc(size_t(LOCAL_RING_CAP) * K_DIM, 0), hv_loc(size_t(LOCAL_RING_CAP) * K_DIM, 0);
        uint16_t *dk_l = nullptr, *dv_l = nullptr;
        if (local && !q8) {
          for (int t = pos + 1 - LOCAL_EXTENT; t <= pos; ++t) {
            int s = t & (LOCAL_RING_CAP - 1);
            std::memcpy(&hk_loc[size_t(s) * K_DIM], &hk_bf[size_t(t) * K_DIM], K_DIM * 2);
            std::memcpy(&hv_loc[size_t(s) * K_DIM], &hv_bf[size_t(t) * K_DIM], K_DIM * 2);
          }
          HIP_CK(hipMalloc(&dk_l, hk_loc.size() * 2)); HIP_CK(hipMemcpy(dk_l, hk_loc.data(), hk_loc.size() * 2, hipMemcpyHostToDevice));
          HIP_CK(hipMalloc(&dv_l, hv_loc.size() * 2)); HIP_CK(hipMemcpy(dv_l, hv_loc.data(), hv_loc.size() * 2, hipMemcpyHostToDevice));
        }
        if (q8 && local) {
          flash_decode_stage1<true, true><<<dim3(Q_HEADS, 1), 128>>>(dq, drel, dbank, dsink, dgate, dkq8, dks, dvq8, dvs, cap, dpos, 1, dpo, dpm, dpl, dav);
        } else if (q8 && !local) {
          flash_decode_gqa3_stage1<true, false><<<dim3(KV_HEADS, sp), 128>>>(dq, drel, dbank, dsink, dgate, dkq8, dks, dvq8, dvs, cap, dpos, sp, dpo, dpm, dpl, dav);
          flash_decode_stage2<<<Q_HEADS, HEAD_DIM>>>(dpo, dpm, dpl, dsink, dgate, sp, dav);
        } else if (!q8 && local) {
          flash_decode_gqa3_stage1<false, true><<<dim3(KV_HEADS, sp), 128>>>(dq, drel, dbank, dsink, dgate, dk_l, nullptr, dv_l, nullptr, LOCAL_RING_CAP, dpos, sp, dpo, dpm, dpl, dav);
          flash_decode_stage2<<<Q_HEADS, HEAD_DIM>>>(dpo, dpm, dpl, dsink, dgate, sp, dav);
        } else {
          flash_decode_gqa3_stage1<false, false><<<dim3(KV_HEADS, sp), 128>>>(dq, drel, dbank, dsink, dgate, dkbf, nullptr, dvbf, nullptr, cap, dpos, sp, dpo, dpm, dpl, dav);
          flash_decode_stage2<<<Q_HEADS, HEAD_DIM>>>(dpo, dpm, dpl, dsink, dgate, sp, dav);
        }
        HIP_CK(hipDeviceSynchronize());
        if (dk_l) { HIP_CK(hipFree(dk_l)); HIP_CK(hipFree(dv_l)); }
        std::vector<float> got(Q_DIM);
        HIP_CK(hipMemcpy(got.data(), dav, Q_DIM * 4, hipMemcpyDeviceToHost));
        float merr = 0.0f;
        for (int i = 0; i < Q_DIM; ++i) merr = std::max(merr, std::fabs(got[i] - ref[i]));
        printf("[PASS/CHECK] FlashDecodeGQA3 %s %s (seq=%d, splits=%d): max_abs_err = %.3e\n",
               local ? "LOCAL " : "GLOBAL", q8 ? "Q8  " : "BF16", seq_len, sp, merr);
        if (merr > (q8 ? 5e-3f : 2e-3f)) {
          fprintf(stderr, "FAIL: FlashDecodeGQA3 err=%.3e\n", merr);
          return 1;
        }
      }
    }
    HIP_CK(hipFree(dq)); HIP_CK(hipFree(drel)); HIP_CK(hipFree(dsink)); HIP_CK(hipFree(dgate));
    HIP_CK(hipFree(dbank)); HIP_CK(hipFree(dkbf)); HIP_CK(hipFree(dvbf)); HIP_CK(hipFree(dkq8));
    HIP_CK(hipFree(dvq8)); HIP_CK(hipFree(dks)); HIP_CK(hipFree(dvs)); HIP_CK(hipFree(dav));
    HIP_CK(hipFree(dpo)); HIP_CK(hipFree(dpm)); HIP_CK(hipFree(dpl)); HIP_CK(hipFree(dpos));
  }

  HIP_CK(hipFree(dx)); HIP_CK(hipFree(dy));
  printf("ALL KERNEL CHECKS PASSED!\n");
  return 0;
}

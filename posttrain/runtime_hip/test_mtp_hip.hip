// SPDX-License-Identifier: FSL-1.1-ALv2
// Standalone bit-exact parity & latency verifier for `runtime_hip/mtp_hip.cuh` against
// `heal/train_mtp.py:Inkling2DSparkDraftModel` on REAL `mtp.safetensors`!
#include "mtp_hip.cuh"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <hip/hip_runtime.h>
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

static std::vector<float> read_f32(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  size_t nb = size_t(f.tellg());
  f.seekg(0);
  std::vector<float> v(nb / 4);
  f.read(reinterpret_cast<char *>(v.data()), nb);
  return v;
}

static void write_f32(const std::string &path, const std::vector<float> &v) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char *>(v.data()), v.size() * 4);
}

int main(int argc, char **argv) {
  if (argc < 5) {
    fprintf(stderr, "Usage: test_mtp_hip <base.safetensors> <mtp.safetensors> <in_dir> <out_dir>\n");
    return 2;
  }
  std::string base_path = argv[1];
  std::string mtp_path = argv[2];
  std::string in_dir = argv[3];
  std::string out_dir = argv[4];

  hipStream_t stream = nullptr;
  HIP_CK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

  // Load host-mapped embed.weight + embed_norm.weight from base checkpoint
  st::SafeTensorsFile base(base_path);
  uint16_t *embed_host = nullptr, *embed_dev = nullptr;
  const auto &ei = base.info("model.llm.embed.weight");
  HIP_CK(hipHostMalloc(&embed_host, ei.nbytes, hipHostMallocMapped));
  std::memcpy(embed_host, base.bytes("model.llm.embed.weight"), ei.nbytes);
  HIP_CK(hipHostGetDevicePointer(reinterpret_cast<void **>(&embed_dev), embed_host, 0));

  uint16_t *embed_norm_dev = nullptr;
  const auto &eni = base.info("model.llm.embed_norm.weight");
  HIP_CK(hipMalloc(&embed_norm_dev, eni.nbytes));
  HIP_CK(hipMemcpy(embed_norm_dev, base.bytes("model.llm.embed_norm.weight"), eni.nbytes, hipMemcpyHostToDevice));

  DSparkMtpEngine mtp;
  auto t0 = std::chrono::steady_clock::now();
  mtp.load(mtp_path, stream);
  mtp.alloc_kv(2048, KvDtype::BF16, stream);
  HIP_CK(hipStreamSynchronize(stream));
  double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("[test_mtp_hip] Loaded MTP in %.2fs | weights=%.1f MB VRAM (markov_w1 host-only) | KV=%.1f MB\n",
         load_s, mtp.vram_weights_bytes / 1e6, mtp.vram_kv_bytes / 1e6);

  // Read context target taps [ctx_len, 4, 2304] and meta (ctx_len, anchor_tok, prev_toks[7])
  auto taps_h = read_f32(in_dir + "/taps.f32");
  int ctx_len = int(taps_h.size() / (MTP_TAPS * MTP_D));
  std::ifstream mf(in_dir + "/meta.txt");
  int anchor_tok = 0;
  int prev_toks[MTP_K_MAX]{};
  mf >> anchor_tok;
  for (int s = 0; s < MTP_K_MAX; ++s) mf >> prev_toks[s];

  float *taps_dev = nullptr;
  HIP_CK(hipMalloc(&taps_dev, taps_h.size() * 4));
  HIP_CK(hipMemcpy(taps_dev, taps_h.data(), taps_h.size() * 4, hipMemcpyHostToDevice));

  // Ingest all ctx_len positions in chunks of 8
  for (int p0 = 0; p0 < ctx_len; p0 += 8) {
    int P = std::min(8, ctx_len - p0);
    mtp.ingest_target_taps(taps_dev + size_t(p0) * MTP_TAPS * MTP_D, P, p0, KvDtype::BF16, stream);
  }
  HIP_CK(hipStreamSynchronize(stream));

  // Run forward_backbone + 7 teacher-forced Markov steps
  mtp.forward_backbone(embed_dev, embed_norm_dev, anchor_tok, ctx_len, KvDtype::BF16, stream);
  HIP_CK(hipStreamSynchronize(stream));

  std::vector<float> h_bb(MTP_BLOCK * MTP_D);
  HIP_CK(hipMemcpy(h_bb.data(), mtp.h_buf, h_bb.size() * 4, hipMemcpyDeviceToHost));
  write_f32(out_dir + "/backbone.f32", h_bb);

  const float *last_taps = taps_dev + size_t(ctx_len - 1) * MTP_TAPS * MTP_D;
  mtp.prepare_markov(last_taps, MTP_K_MAX, stream);
  std::vector<float> h_corr_all(MTP_K_MAX * MTP_D);
  for (int s = 0; s < MTP_K_MAX; ++s) {
    HIP_CK(hipMemcpyAsync(mtp.prev_tok_dev, &prev_toks[s], sizeof(int), hipMemcpyHostToDevice, stream));
    mtp.markov_step(s, stream);
    HIP_CK(hipMemcpyAsync(h_corr_all.data() + size_t(s) * MTP_D, mtp.h_corr, MTP_D * 4, hipMemcpyDeviceToHost, stream));
  }
  HIP_CK(hipStreamSynchronize(stream));
  write_f32(out_dir + "/corrected.f32", h_corr_all);

  // Latency benchmark: ingest(P=4) + forward_backbone(block=8) + prepare_markov + 7x markov_step!
  for (int it = 0; it < 10; ++it) {
    mtp.forward_backbone(embed_dev, embed_norm_dev, anchor_tok, ctx_len, KvDtype::BF16, stream);
    mtp.prepare_markov(last_taps, MTP_K_MAX, stream);
    for (int s = 0; s < MTP_K_MAX; ++s) mtp.markov_step(s, stream);
  }
  HIP_CK(hipStreamSynchronize(stream));

  const int ITERS = 100;
  auto b0 = std::chrono::steady_clock::now();
  for (int it = 0; it < ITERS; ++it)
    mtp.forward_backbone(embed_dev, embed_norm_dev, anchor_tok, ctx_len, KvDtype::BF16, stream);
  HIP_CK(hipStreamSynchronize(stream));
  double bb_ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count() / ITERS;

  auto b1 = std::chrono::steady_clock::now();
  for (int it = 0; it < ITERS; ++it) {
    mtp.prepare_markov(last_taps, MTP_K_MAX, stream);
    for (int s = 0; s < MTP_K_MAX; ++s) mtp.markov_step(s, stream);
  }
  HIP_CK(hipStreamSynchronize(stream));
  double mk_ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - b1).count() / ITERS;

  auto b2 = std::chrono::steady_clock::now();
  for (int it = 0; it < ITERS; ++it)
    mtp.ingest_target_taps(taps_dev, 4, 0, KvDtype::BF16, stream);
  HIP_CK(hipStreamSynchronize(stream));
  double ig_ms = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - b2).count() / ITERS;

  printf("[BENCH MTP] ingest(P=4)=%.3f ms | 3L backbone(block=8)=%.3f ms | markov_rnn(K=7)=%.3f ms | TOTAL=%.3f ms\n",
         ig_ms, bb_ms, mk_ms, ig_ms + bb_ms + mk_ms);
  return 0;
}

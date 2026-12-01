// SPDX-License-Identifier: FSL-1.1-ALv2
// inkling_serve: Jack's serving binary. The project's engine with his session layer
// (session_hip.cuh) on top, built apart from inkling_hip (make -C runtime_hip -f serve.mk), so
// that the project's engine source, Makefile and binary carry nothing of the serving layer.
// runtime_hip/serve_chat.py starts it and speaks to it over stdin and stdout.
//
// The engine is one source file with its own main. It is included whole and unedited, with that
// main given another name: the only way to build on it without touching it. Its main is then an
// ordinary function nobody calls.
//
// Seven of its kernels are replaced the same way, by name and without an edit: stream_seam_hip.cuh
// before it and stream_kernels_hip.cuh after it (the first says how).
#include "stream_seam_hip.cuh"
#define main inkling_engine_main
#include "engine_hip.hip"
#undef main
#include "stream_kernels_hip.cuh"

#include "session_hip.cuh"

// The engine's own defaults for the same flags (its main): the desktop keeps 1.5 GB of the card
// (inkling-runtime AGENTS.md), global attention is split 16 ways, and the drafter proposes two
// tokens a step (measured 2026-11-29: 91.63 tok/s at K=2 against 90.83 at K=3).
constexpr int SERVE_DEFAULT_VRAM_RESERVE_MB = 1536;
constexpr int SERVE_DEFAULT_GLOBAL_SPLITS = 16;
constexpr int SERVE_DEFAULT_MTP_K = 2;
// How many conversations are served at once when --streams does not say. Each is a slot that
// takes 174 MiB of the card for its own rings; the first two fit in what the engine's rings gave
// back, and each one more costs the context about 9300 tokens.
constexpr int SERVE_DEFAULT_STREAMS = 4;
// The smallest context worth serving with when the desktop leaves little room: below a few
// thousand tokens a piccosta prompt does not fit at all.
constexpr int SERVE_MIN_CONTEXT_TOKENS = 4096;
// Room aimed for past the reserve when a smaller context is asked for. What the desktop holds
// moves by tens of megabytes from one moment to the next, and the engine's own bookkeeping takes
// a little more than the rows: on 2026-11-30 a second start aimed at the reserve exactly came up
// 24 MB short of it.
constexpr int SERVE_RETRY_MARGIN_MB = 128;

// Load the model and serve one session server on stdin and stdout until stdin ends.
// Flags: --base, --fit-dir, --table-dir, --dense-file and --fit-tag say which weights (all
// required: no path is built in); --mtp and --mtp-k the drafter; --kv-dtype q8|bf16, --max-ctx,
// --vram-reserve-mb and --splits as in inkling_hip; --streams how many conversations are served
// at once (1 to MAX_BATCH_P); --stop-token the end-of-turn token; --session-store,
// --session-store-ram-mb and --session-store-disk-mb where and how much the session layer keeps.
// Exit status 0 when stdin ends; 1 with a reason on stderr when it cannot start; 2 after printing
// "RETRY max_ctx=N" when the model is in but the desktop would be left less than its reserve,
// N being the context that fits: the engine sizes its cache without seeing what the desktop holds,
// and a fresh process is the clean way to give the memory back.
int main(int argc, char **argv) try {
  fs::path base_path, fit_dir, table_dir, dense_path, session_store_directory;
  std::string fit_tag, mtp_path;
  KvDtype kv_dt = KvDtype::Q8;
  int vram_reserve_mb = SERVE_DEFAULT_VRAM_RESERVE_MB;
  int forced_max_ctx = 0;
  int global_splits = SERVE_DEFAULT_GLOBAL_SPLITS;
  int mtp_k = SERVE_DEFAULT_MTP_K;
  int streams = SERVE_DEFAULT_STREAMS;
  int stop_token = -1;
  bool use_folded_mtp = true;
  int session_store_ram_mb = SESSION_STORE_DEFAULT_RAM_MB;
  int session_store_disk_mb = SESSION_STORE_DEFAULT_DISK_MB;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const bool has_value = i + 1 < argc;
    if (a == "--base" && has_value) base_path = argv[++i];
    else if (a == "--fit-dir" && has_value) fit_dir = argv[++i];
    else if (a == "--table-dir" && has_value) table_dir = argv[++i];
    else if (a == "--dense-file" && has_value) dense_path = argv[++i];
    else if (a == "--fit-tag" && has_value) fit_tag = argv[++i];
    else if (a == "--mtp" && has_value) mtp_path = argv[++i];
    else if (a == "--mtp-k" && has_value) mtp_k = std::stoi(argv[++i]);
    else if (a == "--no-folded-mtp") use_folded_mtp = false;
    else if (a == "--kv-dtype" && has_value) kv_dt = (std::string(argv[++i]) == "bf16") ? KvDtype::BF16 : KvDtype::Q8;
    else if (a == "--vram-reserve-mb" && has_value) vram_reserve_mb = std::stoi(argv[++i]);
    else if (a == "--max-ctx" && has_value) forced_max_ctx = std::stoi(argv[++i]);
    else if (a == "--splits" && has_value) global_splits = std::stoi(argv[++i]);
    else if (a == "--streams" && has_value) streams = std::max(1, std::min(MAX_BATCH_P, std::stoi(argv[++i])));
    else if (a == "--stop-token" && has_value) stop_token = std::stoi(argv[++i]);
    else if (a == "--session-store" && has_value) session_store_directory = argv[++i];
    else if (a == "--session-store-ram-mb" && has_value) session_store_ram_mb = std::stoi(argv[++i]);
    else if (a == "--session-store-disk-mb" && has_value) session_store_disk_mb = std::stoi(argv[++i]);
    else {
      fprintf(stderr, "inkling_serve: unknown argument %s\n", a.c_str());
      return 1;
    }
  }
  if (base_path.empty() || fit_dir.empty() || table_dir.empty() || dense_path.empty() || fit_tag.empty()) {
    fprintf(stderr, "inkling_serve: --base, --fit-dir, --table-dir, --dense-file and --fit-tag are all required\n");
    return 1;
  }

  // The engine sizes its context to what is free less the reserve. The streams' slots are
  // allocated after it has loaded, so it is told to leave their bytes free as well.
  const size_t slots_bytes = SessionServer::card_bytes_beyond_engine(streams, !mtp_path.empty());
  InklingHipEngine eng;
  eng.load(base_path, fit_dir, table_dir, dense_path, fit_tag, kv_dt, vram_reserve_mb + static_cast<int>(slots_bytes >> 20) + 1, forced_max_ctx,
           mtp_path, use_folded_mtp);

  std::vector<fs::path> weight_files = {base_path, dense_path};
  if (!mtp_path.empty()) weight_files.push_back(mtp_path);
  for (int bits = 2; bits <= 5; ++bits)
    weight_files.push_back(table_dir / ("trellis-table-" + std::to_string(bits) + "bit.safetensors"));
  SessionServer server{eng, mtp_k, stop_token, global_splits, streams, session_store_directory,
                       size_t(session_store_ram_mb) << 20, size_t(session_store_disk_mb) << 20,
                       session_weights_fingerprint(weight_files, fit_dir, fit_tag, kv_dt == KvDtype::Q8)};
  const bool attached = server.attach();

  // The desktop's share, by the kernel's count. Each token of context given back frees one row
  // of every global cache, and the engine rounds its context to 256 tokens. A card that could
  // not even take the slots is taken to be short by all of them.
  const size_t reserve_bytes = size_t(std::max(256, vram_reserve_mb)) << 20;
  const size_t free_bytes = attached ? session_card_free_bytes() : 0;
  if (free_bytes < reserve_bytes) {
    const size_t bytes_per_token = server.row_bytes() + 16;
    const size_t bytes_too_many = (attached ? reserve_bytes - free_bytes : slots_bytes) + (size_t(SERVE_RETRY_MARGIN_MB) << 20);
    const int tokens_too_many = static_cast<int>((bytes_too_many + bytes_per_token - 1) / bytes_per_token);
    const int fits = ((eng.max_seq - tokens_too_many) / 256) * 256;
    fprintf(stderr, "inkling_serve: %zu MB of the card is free with the model and %d streams loaded and %zu MB is the desktop's; a context of %d tokens is too much\n",
            free_bytes >> 20, streams, reserve_bytes >> 20, eng.max_seq);
    if (fits < SERVE_MIN_CONTEXT_TOKENS) return 1;
    printf("RETRY max_ctx=%d\n", fits);
    fflush(stdout);
    return 2;
  }
  // The engine's own "VRAM free" line above is hipMemGetInfo's count; this is the card's.
  fprintf(stderr, "[session] %zu MB of the card is free with the model and %d streams loaded, by the kernel's count; %zu MB is the desktop's\n",
          free_bytes >> 20, streams, reserve_bytes >> 20);
  return server.run();
} catch (const std::exception &error) {
  fprintf(stderr, "inkling_serve: %s\n", error.what());
  return 1;
}

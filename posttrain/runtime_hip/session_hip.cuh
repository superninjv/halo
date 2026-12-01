// SPDX-License-Identifier: FSL-1.1-ALv2
// Jack's serving layer over InklingHipEngine, built only into inkling_serve (serve_hip.hip,
// serve.mk) and driven a pass at a time by runtime_hip/serve_chat.py. Nothing of it is in the
// project's engine source or in inkling_hip.
//
// It serves several conversations at once and prefills no text twice.
//
// Several at once: a pass of the engine's batched step carries up to MAX_BATCH_P tokens, and
// with the kernels of stream_kernels_hip.cuh each token names its own conversation. So a pass is
// one token of every conversation that is being answered, and what room is left goes to the
// prompts that are still going in. A conversation being served is a "stream" and sits in one of
// a fixed number of slots, each with its own rings in the local caches and its own conv
// histories. While a single stream decodes and nothing else needs the card, its passes are the
// engine's drafter steps.
//
// No text twice: the rows of the global caches are handed out in pages, and a conversation is a
// list of pages. Conversations that begin alike hold the same pages, so the card keeps a system
// prompt once however many conversations stand on it. A "stop" is a point a conversation can be
// picked up from: its tokens, its pages, and the rings and histories as they were there. Stops
// are taken a little before a system prompt ends and where a prompt parts from text seen before
// (those serve every conversation and are also written to disk, so neither a new session nor a
// restart starts cold), where the newest message begins and where a prompt ends, and when a
// conversation has to give its slot to another. A stop's pages stay on the card while there is room and move
// to host memory when there is not.
//
// It launches the engine's own batched step, graphs and drafter code, and copies buffers on and
// off the card. Include it after engine_hip.hip and stream_kernels_hip.cuh.
#pragma once

#include <memory>
#include <unordered_set>

// Stops kept for a conversation in a slot besides the system prompt's: its newest rewind points
// (where the last prompts' newest messages began, where the prompts ended), for a reply that
// comes back worded differently, is asked for again, or follows an edited message.
constexpr int SESSION_CHECKPOINTS_KEPT = 3;
// The fewest tokens of prefill a stop has to save to be worth keeping or waiting for: 1024
// tokens are about five seconds at the ~200 tok/s prefill measured on 2026-11-30.
constexpr int SESSION_STOP_MIN_TOKENS = 1024;
// The fewest tokens a conversation must hold past the longest stop it begins with to be kept
// when it loses its slot: prefilling fewer again takes no longer than picking a stop up.
constexpr int SESSION_STOP_MIN_NEW_TOKENS = 64;
// A mark this early in a prompt gets no stop: prefilling 256 tokens is about a second.
constexpr int SESSION_MARK_MIN_TOKENS = 256;
// How far before a mark the stop that serves other conversations is taken, at the least. The
// text just before a mark is where prompts that are otherwise the same differ: piccosta ends
// every system prompt with a sentence that carries a token of the session, 57 tokens before its
// end (seen 2026-12-01), and a stop taken after it serves no other session and no subagent, each
// of which then prefilled 12k tokens again. The stop is taken at the last page boundary this far
// before the mark, so at most 383 tokens before it.
constexpr int SESSION_MARK_LEAD_TOKENS = 128;
// Positions a stream needs free past its committed tokens to take a step: a drafter step writes
// the anchor and up to MTP_K_MAX drafts before it knows how many it keeps.
constexpr int SESSION_STEP_ROOM_TOKENS = MTP_K_MAX + 1;
// Defaults of --session-store-ram-mb and --session-store-disk-mb. In memory a stop is 5 MB,
// 172 KB for each of its last 1024 positions that no other stop of its conversation holds, and
// 19.6 KB a token for pages that had to leave the card; on disk a system prompt is 181 MB plus
// 19.6 KB a token (442 MB for piccosta's 13.3k). 6 GB of memory is dozens of conversations on a
// 31 GB workstation, 8 GB of disk about eighteen system prompts.
constexpr int SESSION_STORE_DEFAULT_RAM_MB = 6144;
constexpr int SESSION_STORE_DEFAULT_DISK_MB = 8192;
// What a stop file starts with, and the layout it promises. Change the number with the layout.
constexpr char SESSION_STOP_MAGIC[8] = {'I', 'N', 'K', 'S', 'T', 'O', 'P', '\0'};
constexpr uint64_t SESSION_STOP_FORMAT = 3;
// FNV-1a, 64 bits: the published offset basis and prime.
constexpr uint64_t SESSION_FNV_BASIS = 1469598103934665603ULL;
constexpr uint64_t SESSION_FNV_PRIME = 1099511628211ULL;

static inline void session_fold(uint64_t &hash, const void *bytes, size_t count) {
  const unsigned char *at = static_cast<const unsigned char *>(bytes);
  for (size_t i = 0; i < count; ++i) {
    hash ^= at[i];
    hash *= SESSION_FNV_PRIME;
  }
}

// A number that changes whenever the weights could have. A stop holds values computed with one
// set of weights and is wrong under any other, so every stop carries this and one that differs is
// never loaded. Input: the single weight files (base, dense, drafter, tables), the directory and
// tag of the expert fits, and whether the global cache is int8. Output: a hash over each file's
// name, size and time of last write, the expert files being those of the directory with the tag
// in their name. It assumes a file rewritten in place gets a new time.
static uint64_t session_weights_fingerprint(std::vector<fs::path> files, const fs::path &fit_directory,
                                            const std::string &fit_tag, bool int8_cache) {
  for (const auto &entry : fs::directory_iterator(fit_directory))
    if (entry.path().filename().string().find(".fit-" + fit_tag + ".") != std::string::npos) files.push_back(entry.path());
  std::sort(files.begin(), files.end());
  uint64_t hash = SESSION_FNV_BASIS;
  session_fold(hash, &SESSION_STOP_FORMAT, sizeof(SESSION_STOP_FORMAT));
  session_fold(hash, &int8_cache, sizeof(int8_cache));
  for (const fs::path &file : files) {
    if (!fs::exists(file)) continue;
    const std::string name = file.filename().string();
    const uint64_t bytes = fs::file_size(file);
    const int64_t written = fs::last_write_time(file).time_since_epoch().count();
    session_fold(hash, name.data(), name.size());
    session_fold(hash, &bytes, sizeof(bytes));
    session_fold(hash, &written, sizeof(written));
  }
  return hash;
}

// Bytes of the card's memory nobody holds, by the kernel's count: amdgpu's mem_info_vram_total
// and mem_info_vram_used under the card's PCI address. hipMemGetInfo counts only what compute
// processes hold, so it calls free what the desktop's windows and frame buffers sit in (measured
// 2026-11-30 with three monitors on: 1.58 GB free by its count, 164 MiB left on the card).
// Output: the smaller of hipMemGetInfo's free bytes and the kernel's, or the former alone when
// the kernel's files cannot be read (another driver).
static size_t session_card_free_bytes() {
  size_t free_by_hip = 0, total_by_hip = 0;
  HIP_CK(hipMemGetInfo(&free_by_hip, &total_by_hip));
  int device = 0;
  char pci_address[32] = {};
  if (hipGetDevice(&device) != hipSuccess || hipDeviceGetPCIBusId(pci_address, sizeof(pci_address), device) != hipSuccess)
    return free_by_hip;
  const std::string card = std::string("/sys/bus/pci/devices/") + pci_address + "/";
  std::ifstream total_file(card + "mem_info_vram_total"), used_file(card + "mem_info_vram_used");
  size_t total = 0, used = 0;
  if (!(total_file >> total) || !(used_file >> used) || used > total) return free_by_hip;
  return std::min(free_by_hip, total - used);
}

struct SessionServer {
  InklingHipEngine &eng;
  int mtp_k;
  int stop_token;
  int global_splits;
  // How many conversations can be served at once: the slots. At most MAX_BATCH_P.
  int stream_count;
  // Where system-prompt stops are written; empty keeps every stop in memory only.
  fs::path store_directory;
  size_t ram_limit_bytes;
  size_t disk_limit_bytes;
  uint64_t fingerprint;

  static constexpr size_t LOCAL_ROW_BYTES = K_DIM * sizeof(uint16_t);
  static constexpr size_t STATE_BYTES = STREAM_STATE_FLOATS * sizeof(float);
  static constexpr size_t TAPS_BYTES = size_t(4) * D * sizeof(float);
  // The local arrays the engine allocates and attach() replaces: a key and a value ring for each
  // of the 40 local visits, and for the drafter's two local layers.
  static constexpr size_t MODEL_LOCAL_ARRAYS = 2 * (NUM_VISITS - NUM_VISITS / 6);
  static constexpr size_t DRAFTER_LOCAL_ARRAYS = 2 * 2;

  // What is on the card besides the engine's own: the batch every pass is described in, with the
  // streams' page tables behind it; the streams' state blocks (conv histories and taps); their
  // rings in every local array, which replace the engine's. batch_host and pass_tokens are what
  // a pass uploads, kept here because an upload may be read after the call that queued it.
  StreamBatch *batch_dev = nullptr;
  StreamBatch batch_host{};
  int pass_tokens[MAX_BATCH_P]{};
  float *state_dev = nullptr;
  std::vector<void *> local_arrays;
  // The global caches' arrays (the eight full-attention visits and the drafter's global layer),
  // as (device pointer, bytes per row). They are the pool the pages are cut from.
  std::vector<std::pair<void *, size_t>> global_arrays;
  int pages_per_stream = 0;
  std::vector<int> free_pages;
  // The pass of P tokens as a captured graph, [P][with the model's picks]: the engine's batched
  // step, the commit of all P tokens and the drafter's ingest of them. The picks are worked out
  // for all P or for none: doing it for the decoding tokens alone measured no faster (2026-12-01,
  // one decoding stream beside a prefilling one: 43.0 ms a pass either way).
  hipGraphExec_t pass_graphs[MAX_BATCH_P + 1][2] = {};

  // The local rows (every local array's) of some positions of one page, in host memory: what a
  // stop keeps of the rings. A row depends only on the tokens before it, so the rows are kept by
  // position and shared by every stop whose window reaches them.
  struct LocalRows {
    size_t first = 0, end = 0;       // the positions held
    std::unique_ptr<uint8_t[]> rows; // [array][position in the page][LOCAL_ROW_BYTES]
  };

  // STREAM_PAGE_ROWS positions' rows of every global cache. `card` is which page of the card's
  // arrays holds them, -1 while only `host` does. A page is held by every conversation and stop
  // whose text runs through it, and returns to the pool when the last lets go.
  struct Page {
    int card = -1;
    std::vector<uint8_t> host;
    // The host copy of this page's local rows, while some stop still holds it.
    std::weak_ptr<LocalRows> local;
    // How many slots have it in their page table. Such a page cannot leave the card.
    int seated = 0;
  };
  using PagePtr = std::shared_ptr<Page>;

  // A point a conversation can be picked up from: its tokens, the model's pick for the next one
  // when that is known (-1 otherwise), the state block and the last LOCAL_EXTENT positions' local
  // rows as they were there, and the pages of its global rows. A system-prompt stop may be on
  // disk only, the rest read when it is first used. "System prompt" is what such a stop is in
  // practice; the rule is any marked point reached after a long stretch of fresh prefill.
  struct Stop {
    std::vector<int> ids;
    int anchor_token = -1;
    bool system_prompt = false;
    // The conversation it is a rewind point of, 0 for one that belongs to none.
    uint64_t conversation = 0;
    std::vector<uint8_t> state;
    std::vector<std::shared_ptr<LocalRows>> window;
    std::vector<PagePtr> pages;
    fs::path file;
    uint64_t last_used = 0;
    bool in_memory() const { return !state.empty(); }
  };
  std::vector<std::shared_ptr<Stop>> stops;
  // The stop being put into a slot: it must not be let go of to make room for itself.
  const Stop *stop_in_use = nullptr;
  uint64_t use_clock = 0;
  uint64_t conversation_clock = 0;

  // A place on the card for one conversation: stream `index` of the rings, the state blocks and
  // the page tables. `ids` are the tokens whose keys, values and conv histories are committed
  // and `anchor_token` the model's pick for the position after them, which has not been run (-1
  // when there is none: a prefill that has not reached its prompt's end). A slot keeps its
  // conversation after the request ends, until another conversation needs the slot.
  struct Slot {
    int index = 0;
    uint64_t conversation = 0; // 0 while the slot is empty
    std::vector<int> ids;
    int anchor_token = -1;
    std::vector<PagePtr> pages;
    // How long the prompt was that it was last asked with. A later prompt that parts from it
    // before this many tokens belongs to another conversation.
    int prompt_tokens = 0;
    uint64_t last_used = 0;
    // The request it is serving, while `open`.
    bool open = false;
    int stream_id = 0;
    std::vector<int> prompt, marks;
    int remaining = 0;        // tokens the reply may still carry
    bool anchor_sent = false; // whether the reply's first token, the anchor, has been given out
    int fresh_from = 0;       // where this request's prefill began, or the last system-prompt stop it left
  };
  std::vector<Slot> slots;
  size_t prefill_turn = 0;

  struct StopFileHeader {
    char magic[8];
    uint64_t format;
    uint64_t fingerprint;
    uint64_t tokens;
    int64_t anchor_token;
    uint64_t state_bytes;
    uint64_t local_bytes;
    uint64_t pages_bytes;
  };

  static size_t shared_prefix(const std::vector<int> &a, const std::vector<int> &b) {
    size_t count = 0;
    while (count < a.size() && count < b.size() && a[count] == b[count]) ++count;
    return count;
  }

  static double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  // The first position whose local rows a conversation of `position` tokens can still read. A
  // local visit at position p reads the positions [p + 1 - LOCAL_EXTENT, p] (kv_cache_hip.cuh),
  // so the next token needs the LOCAL_EXTENT - 1 before it; this keeps one more.
  static size_t window_first(size_t position) { return position > size_t(LOCAL_EXTENT) ? position - LOCAL_EXTENT : 0; }
  static size_t pages_for(size_t positions) { return (positions + STREAM_PAGE_ROWS - 1) / STREAM_PAGE_ROWS; }

  size_t local_position_bytes() const { return local_arrays.size() * LOCAL_ROW_BYTES; }
  size_t row_bytes() const {
    size_t total = 0;
    for (const auto &array : global_arrays) total += array.second;
    return total;
  }
  size_t page_bytes() const { return row_bytes() * STREAM_PAGE_ROWS; }
  float *state_of(int stream) const { return state_dev + size_t(stream) * STREAM_STATE_FLOATS; }
  int *page_table_of(int stream) const { return reinterpret_cast<int *>(batch_dev + 1) + size_t(stream) * pages_per_stream; }

  // Bytes of the card `streams` slots take beyond what the engine's own rings, which attach()
  // gives back, took: what the engine has to leave free when it sizes its context.
  static size_t card_bytes_beyond_engine(int streams, bool drafter) {
    const size_t arrays = MODEL_LOCAL_ARRAYS + (drafter ? DRAFTER_LOCAL_ARRAYS : 0);
    const size_t ours = size_t(streams) * (arrays * STREAM_LOCAL_ROWS * LOCAL_ROW_BYTES + STATE_BYTES);
    const size_t engines = MODEL_LOCAL_ARRAYS * LOCAL_RING_CAP * LOCAL_ROW_BYTES + (drafter ? DRAFTER_LOCAL_ARRAYS * LOCAL_EXTENT * LOCAL_ROW_BYTES : 0);
    return ours > engines ? ours - engines : 0;
  }

  // Make the loaded engine serve streams. Its local rings (one conversation's, twice the window)
  // and its conv histories are freed and their pointers set to arrays that hold every slot's;
  // its start position becomes the batch block; its global arrays become the page pool. From
  // here on the engine's batched step, graphs and drafter must only be launched with a batch in
  // that block, and its single-token paths not at all. Output: false when the card has no room
  // for the slots (the caller starts over with a smaller context).
  bool attach() {
    HIP_CK(hipStreamSynchronize(eng.stream));
    // The pool first: the caller reads a row's size from it even when what follows finds no room.
    const bool int8_cache = eng.kv_dtype == KvDtype::Q8;
    const size_t data_bytes = K_DIM * (int8_cache ? sizeof(int8_t) : sizeof(uint16_t));
    const size_t scale_bytes = KV_SCALES_PER_TOK * sizeof(__half);
    auto add = [&](void *k_data, void *v_data, void *k_scale, void *v_scale) {
      global_arrays.push_back({k_data, data_bytes});
      global_arrays.push_back({v_data, data_bytes});
      if (!int8_cache) return;
      global_arrays.push_back({k_scale, scale_bytes});
      global_arrays.push_back({v_scale, scale_bytes});
    };
    for (int j = 0; j < NUM_VISITS; ++j)
      if ((j + 1) % 6 == 0) add(eng.visits[j].k_data, eng.visits[j].v_data, eng.visits[j].k_scale, eng.visits[j].v_scale);
    for (int l = 0; eng.has_mtp && l < MTP_LAYERS; ++l)
      if (!eng.mtp.kv[l].local) add(eng.mtp.kv[l].k_data, eng.mtp.kv[l].v_data, eng.mtp.kv[l].k_scale, eng.mtp.kv[l].v_scale);

    std::vector<void **> rings;
    for (int j = 0; j < NUM_VISITS; ++j) {
      if ((j + 1) % 6 == 0) continue;
      rings.push_back(&eng.visits[j].k_data);
      rings.push_back(&eng.visits[j].v_data);
    }
    for (int l = 0; eng.has_mtp && l < MTP_LAYERS; ++l) {
      if (!eng.mtp.kv[l].local) continue;
      rings.push_back(&eng.mtp.kv[l].k_data);
      rings.push_back(&eng.mtp.kv[l].v_data);
    }
    // One allocation for every ring. The card hands memory out in pieces of 2 MiB, and the 84
    // arrays allocated one by one were each rounded up to the next: 160 MiB lost with four
    // streams (measured 2026-12-01).
    for (void **ring : rings) HIP_CK(hipFree(*ring));
    const size_t ring_bytes = size_t(stream_count) * STREAM_LOCAL_ROWS * LOCAL_ROW_BYTES;
    void *block = nullptr;
    if (hipMalloc(&block, rings.size() * ring_bytes) != hipSuccess) return false;
    for (size_t index = 0; index < rings.size(); ++index) {
      *rings[index] = static_cast<uint8_t *>(block) + index * ring_bytes;
      local_arrays.push_back(*rings[index]);
    }

    // One state block per stream; the engine's history pointers become stream 0's, and the
    // table its commit kernel reads them from is written again.
    if (hipMalloc(&block, size_t(stream_count) * STATE_BYTES) != hipSuccess) return false;
    state_dev = static_cast<float *>(block);
    float *at = state_dev;
    std::vector<ConvCommitDesc> descs(NUM_VISITS);
    for (int j = 0; j < NUM_VISITS; ++j) {
      VisitKV &visit = eng.visits[j];
      for (float **history : {&visit.kh, &visit.vh, &visit.ah, &visit.mh}) {
        HIP_CK(hipFree(*history));
        *history = at;
        at += 4 * ((history == &visit.kh || history == &visit.vh) ? K_DIM : D);
      }
      descs[j] = {visit.kh, visit.kh_step, visit.vh, visit.vh_step, visit.ah, visit.ah_step, visit.mh, visit.mh_step};
    }
    HIP_CK(hipMemcpy(eng.conv_descs_dev, descs.data(), descs.size() * sizeof(ConvCommitDesc), hipMemcpyHostToDevice));

    pages_per_stream = eng.max_seq / STREAM_PAGE_ROWS;
    const size_t batch_bytes = sizeof(StreamBatch) + size_t(stream_count) * pages_per_stream * sizeof(int);
    if (hipMalloc(&block, batch_bytes) != hipSuccess) return false;
    HIP_CK(hipMemset(block, 0, batch_bytes));
    batch_dev = static_cast<StreamBatch *>(block);
    batch_host.pages_per_stream = pages_per_stream;
    HIP_CK(hipFree(eng.b_start_pos));
    eng.b_start_pos = reinterpret_cast<int *>(batch_dev);

    for (int page = pages_per_stream - 1; page >= 0; --page) free_pages.push_back(page);
    slots.resize(stream_count);
    for (int index = 0; index < stream_count; ++index) slots[index].index = index;
    return true;
  }

  // ------------------------------------------------------------------ pages and the pool ----

  PagePtr new_page() {
    return PagePtr(new Page, [this](Page *page) {
      if (page->card >= 0) free_pages.push_back(page->card);
      delete page;
    });
  }

  int take_free_page() {
    const int page = free_pages.back();
    free_pages.pop_back();
    return page;
  }

  // Copy the first `rows` rows of card page `card` to or from `host`, which is laid out as a
  // page: array after array, STREAM_PAGE_ROWS rows each.
  void copy_page(int card, uint8_t *host, size_t rows, bool to_card) {
    size_t array_offset = 0;
    for (const auto &array : global_arrays) {
      uint8_t *on_card = static_cast<uint8_t *>(array.first) + size_t(card) * STREAM_PAGE_ROWS * array.second;
      if (to_card) HIP_CK(hipMemcpy(on_card, host + array_offset, rows * array.second, hipMemcpyHostToDevice));
      else HIP_CK(hipMemcpy(host + array_offset, on_card, rows * array.second, hipMemcpyDeviceToHost));
      array_offset += STREAM_PAGE_ROWS * array.second;
    }
  }

  void move_off_card(Page &page) {
    page.host.resize(page_bytes());
    copy_page(page.card, page.host.data(), STREAM_PAGE_ROWS, /*to_card=*/false);
    free_pages.push_back(page.card);
    page.card = -1;
  }

  // Bring a page that is only in host memory onto a free page of the card.
  void move_onto_card(Page &page) {
    page.card = take_free_page();
    copy_page(page.card, page.host.data(), STREAM_PAGE_ROWS, /*to_card=*/true);
    std::vector<uint8_t>().swap(page.host);
  }

  static void release(Stop &stop) {
    std::vector<uint8_t>().swap(stop.state);
    stop.window.clear();
    stop.pages.clear();
  }

  // Host memory the stops hold: their state blocks, the local rows and the pages off the card,
  // each counted once however many stops share it.
  size_t held_bytes() const {
    std::unordered_set<const void *> counted;
    size_t held = 0;
    for (const auto &stop : stops) {
      held += stop->state.size();
      for (const auto &rows : stop->window)
        if (counted.insert(rows.get()).second) held += (rows->end - rows->first) * local_position_bytes();
      for (const auto &page : stop->pages)
        if (counted.insert(page.get()).second) held += page->host.size();
    }
    return held;
  }

  // Let go of the least recently used stops until what is held fits --session-store-ram-mb. One
  // that is also on disk only gives up its memory.
  void trim_memory() {
    while (held_bytes() > ram_limit_bytes) {
      std::shared_ptr<Stop> oldest;
      for (const auto &stop : stops)
        if (stop->in_memory() && stop.get() != stop_in_use && (!oldest || stop->last_used < oldest->last_used)) oldest = stop;
      if (!oldest) return;
      fprintf(stderr, "[session] memory limit: let go of a stop of %zu tokens\n", oldest->ids.size());
      release(*oldest);
      if (oldest->file.empty()) stops.erase(std::remove(stops.begin(), stops.end(), oldest), stops.end());
    }
  }

  // Have `count` pages of the card free. Pages no slot is seated on leave first, the least
  // recently used stop's before others: to host memory, or nowhere when the stop is on disk
  // anyway. Then the slots whose conversations nobody is asking about give theirs up, the one
  // idle longest first. Output: false when every page left is under a conversation being served.
  bool make_room(size_t count) {
    while (free_pages.size() < count) {
      std::shared_ptr<Stop> oldest;
      for (const auto &stop : stops) {
        if (stop.get() == stop_in_use || (oldest && stop->last_used >= oldest->last_used)) continue;
        if (std::any_of(stop->pages.begin(), stop->pages.end(), [](const PagePtr &page) { return page->card >= 0 && page->seated == 0; })) oldest = stop;
      }
      if (oldest) {
        if (!oldest->file.empty()) {
          release(*oldest);
        } else {
          for (const auto &page : oldest->pages)
            if (page->card >= 0 && page->seated == 0) move_off_card(*page);
          trim_memory();
        }
        continue;
      }
      Slot *idle = nullptr;
      for (Slot &slot : slots)
        if (slot.conversation && !slot.open && (!idle || slot.last_used < idle->last_used)) idle = &slot;
      if (!idle) return false;
      park(*idle);
    }
    return true;
  }

  // ------------------------------------------------------------------ the store on disk -----

  // Delete the oldest stop files, any weights', until the store fits --session-store-disk-mb.
  // `keep` is the file just written. A stop that was only on disk goes with its file.
  void trim_disk(const fs::path &keep) {
    struct StoredFile {
      fs::file_time_type written;
      uintmax_t bytes;
      fs::path file;
    };
    std::vector<StoredFile> files;
    uintmax_t total = 0;
    for (const auto &entry : fs::directory_iterator(store_directory)) {
      if (entry.path().extension() != ".stop") continue;
      files.push_back({entry.last_write_time(), entry.file_size(), entry.path()});
      total += files.back().bytes;
    }
    std::sort(files.begin(), files.end(), [](const StoredFile &a, const StoredFile &b) { return a.written < b.written; });
    for (const StoredFile &oldest : files) {
      if (total <= disk_limit_bytes) break;
      if (oldest.file == keep) continue;
      fs::remove(oldest.file);
      total -= oldest.bytes;
      fprintf(stderr, "[session] disk limit: deleted %s\n", oldest.file.filename().c_str());
      for (const auto &stop : stops)
        if (stop->file == oldest.file) stop->file.clear();
    }
    stops.erase(std::remove_if(stops.begin(), stops.end(), [](const std::shared_ptr<Stop> &stop) { return stop->file.empty() && !stop->in_memory(); }),
                stops.end());
  }

  // Write a system-prompt stop to the store: the header, its tokens, its state block, the local
  // rows of its window (page by page, array after array), its pages whole. The name carries the
  // weights' fingerprint, a hash of the tokens and their count. It is written under another name
  // and renamed, so a reader never sees half a file.
  void write_stop(Stop &stop) {
    fs::create_directories(store_directory);
    const size_t tokens = stop.ids.size();
    uint64_t ids_hash = SESSION_FNV_BASIS;
    session_fold(ids_hash, stop.ids.data(), tokens * sizeof(int));
    char name[96];
    snprintf(name, sizeof(name), "%016llx-%016llx-%zu.stop", static_cast<unsigned long long>(fingerprint),
             static_cast<unsigned long long>(ids_hash), tokens);
    const fs::path file = store_directory / name;
    const fs::path partial = file.string() + ".partial";
    StopFileHeader header{};
    std::memcpy(header.magic, SESSION_STOP_MAGIC, sizeof(header.magic));
    header.format = SESSION_STOP_FORMAT;
    header.fingerprint = fingerprint;
    header.tokens = tokens;
    header.anchor_token = stop.anchor_token;
    header.state_bytes = stop.state.size();
    header.local_bytes = (tokens - window_first(tokens)) * local_position_bytes();
    header.pages_bytes = stop.pages.size() * page_bytes();
    {
      std::ofstream out(partial, std::ios::binary);
      out.write(reinterpret_cast<const char *>(&header), sizeof(header));
      out.write(reinterpret_cast<const char *>(stop.ids.data()), tokens * sizeof(int));
      out.write(reinterpret_cast<const char *>(stop.state.data()), stop.state.size());
      for (const auto &rows : stop.window) {
        const size_t first = std::max(rows->first, window_first(tokens)), end = std::min(rows->end, tokens);
        for (size_t array = 0; array < local_arrays.size(); ++array)
          out.write(reinterpret_cast<const char *>(rows->rows.get()) + (array * STREAM_PAGE_ROWS + first % STREAM_PAGE_ROWS) * LOCAL_ROW_BYTES,
                    (end - first) * LOCAL_ROW_BYTES);
      }
      std::vector<uint8_t> from_card(page_bytes());
      for (const auto &page : stop.pages) {
        if (page->card >= 0) copy_page(page->card, from_card.data(), STREAM_PAGE_ROWS, /*to_card=*/false);
        out.write(reinterpret_cast<const char *>(page->card >= 0 ? from_card.data() : page->host.data()), page_bytes());
      }
      if (!out) {
        std::error_code ignored;
        fs::remove(partial, ignored);
        throw std::runtime_error("cannot write " + partial.string());
      }
    }
    fs::rename(partial, file);
    stop.file = file;
    trim_disk(file);
  }

  // Learn which system prompts the store holds for these weights: their tokens only. A file made
  // with other weights or another cache type is passed over; one of an older layout, which
  // nothing can read any more, is deleted.
  void load_index() {
    if (store_directory.empty() || !fs::is_directory(store_directory)) return;
    uintmax_t bytes = 0;
    std::vector<fs::path> unreadable;
    for (const auto &entry : fs::directory_iterator(store_directory)) {
      if (entry.path().extension() != ".stop") continue;
      std::ifstream in(entry.path(), std::ios::binary);
      StopFileHeader header{};
      if (!in.read(reinterpret_cast<char *>(&header), sizeof(header)) || std::memcmp(header.magic, SESSION_STOP_MAGIC, sizeof(header.magic)) != 0) continue;
      if (header.format < SESSION_STOP_FORMAT) {
        unreadable.push_back(entry.path());
        continue;
      }
      if (header.format != SESSION_STOP_FORMAT || header.fingerprint != fingerprint || header.tokens >= size_t(eng.max_seq) ||
          header.state_bytes != STATE_BYTES || header.local_bytes != (header.tokens - window_first(header.tokens)) * local_position_bytes() ||
          header.pages_bytes != pages_for(header.tokens) * page_bytes())
        continue;
      auto stop = std::make_shared<Stop>();
      stop->ids.resize(header.tokens);
      if (!in.read(reinterpret_cast<char *>(stop->ids.data()), header.tokens * sizeof(int))) continue;
      stop->anchor_token = static_cast<int>(header.anchor_token);
      stop->system_prompt = true;
      stop->file = entry.path();
      stops.push_back(stop);
      bytes += entry.file_size();
    }
    for (const fs::path &file : unreadable) fs::remove(file);
    fprintf(stderr, "[session] %zu system prompts on disk for these weights (%.2f GB) in %s%s\n", stops.size(), bytes / 1e9, store_directory.c_str(),
            unreadable.empty() ? "" : "; files of an older layout deleted");
  }

  // Bring a stop's state, window and pages into host memory from its file, and make the file the
  // store's newest. Output: false when there is nothing to read them from.
  bool load_body(Stop &stop) {
    if (stop.in_memory()) return true;
    if (stop.file.empty()) return false;
    const size_t tokens = stop.ids.size();
    std::ifstream in(stop.file, std::ios::binary);
    in.seekg(sizeof(StopFileHeader) + tokens * sizeof(int));
    stop.state.resize(STATE_BYTES);
    bool whole = bool(in.read(reinterpret_cast<char *>(stop.state.data()), STATE_BYTES));
    for (size_t first = window_first(tokens); whole && first < tokens;) {
      const size_t end = std::min(tokens, (first / STREAM_PAGE_ROWS + 1) * STREAM_PAGE_ROWS);
      auto rows = std::make_shared<LocalRows>();
      rows->rows.reset(new uint8_t[local_position_bytes() * STREAM_PAGE_ROWS]);
      rows->first = first;
      rows->end = end;
      for (size_t array = 0; whole && array < local_arrays.size(); ++array)
        whole = bool(in.read(reinterpret_cast<char *>(rows->rows.get()) + (array * STREAM_PAGE_ROWS + first % STREAM_PAGE_ROWS) * LOCAL_ROW_BYTES,
                             (end - first) * LOCAL_ROW_BYTES));
      stop.window.push_back(rows);
      first = end;
    }
    for (size_t index = 0; whole && index < pages_for(tokens); ++index) {
      stop.pages.push_back(new_page());
      stop.pages.back()->host.resize(page_bytes());
      whole = bool(in.read(reinterpret_cast<char *>(stop.pages.back()->host.data()), page_bytes()));
    }
    if (!whole) {
      release(stop);
      return false;
    }
    for (const auto &rows : stop.window) stop.pages[rows->first / STREAM_PAGE_ROWS]->local = rows;
    std::error_code ignored;
    fs::last_write_time(stop.file, fs::file_time_type::clock::now(), ignored);
    return true;
  }

  // ------------------------------------------------------------------ slots and stops -------

  // Copy the local rows of positions [from, to), all within one page, between stream `stream`'s
  // rings and `rows`. A run of positions that passes the end of a ring is copied in two pieces.
  void copy_local(int stream, LocalRows &rows, size_t from, size_t to, bool to_card) {
    const size_t page_first = from / STREAM_PAGE_ROWS * STREAM_PAGE_ROWS;
    size_t array_offset = 0;
    for (void *array : local_arrays) {
      for (size_t at = from; at < to;) {
        const size_t ring_row = at % STREAM_LOCAL_ROWS;
        const size_t count = std::min(to - at, size_t(STREAM_LOCAL_ROWS) - ring_row);
        uint8_t *on_card = static_cast<uint8_t *>(array) + (size_t(stream) * STREAM_LOCAL_ROWS + ring_row) * LOCAL_ROW_BYTES;
        uint8_t *in_host = rows.rows.get() + array_offset + (at - page_first) * LOCAL_ROW_BYTES;
        if (to_card) HIP_CK(hipMemcpy(on_card, in_host, count * LOCAL_ROW_BYTES, hipMemcpyHostToDevice));
        else HIP_CK(hipMemcpy(in_host, on_card, count * LOCAL_ROW_BYTES, hipMemcpyDeviceToHost));
        at += count;
      }
      array_offset += STREAM_PAGE_ROWS * LOCAL_ROW_BYTES;
    }
  }

  // Tell the card where the slot's pages from number `from` on are.
  void write_page_table(const Slot &slot, size_t from) {
    std::vector<int> first_rows;
    for (size_t index = from; index < slot.pages.size(); ++index) first_rows.push_back(slot.pages[index]->card * STREAM_PAGE_ROWS);
    if (!first_rows.empty())
      HIP_CK(hipMemcpy(page_table_of(slot.index) + from, first_rows.data(), first_rows.size() * sizeof(int), hipMemcpyHostToDevice));
  }

  // Give the slot pages for its first `positions` positions. Output: false when the card has
  // none left that could be taken.
  bool grow(Slot &slot, size_t positions) {
    const size_t wanted = pages_for(positions), had = slot.pages.size();
    if (wanted <= had) return true;
    if (!make_room(wanted - had)) return false;
    while (slot.pages.size() < wanted) {
      slot.pages.push_back(new_page());
      slot.pages.back()->card = take_free_page();
      slot.pages.back()->seated = 1;
    }
    HIP_CK(hipStreamSynchronize(eng.stream));
    write_page_table(slot, had);
    return true;
  }

  // Empty the slot. Its pages stay wherever a stop still holds them.
  void unseat(Slot &slot) {
    for (const auto &page : slot.pages) --page->seated;
    const int index = slot.index;
    slot = Slot{};
    slot.index = index;
  }

  // A stop of the slot's conversation as it is now. The state block is copied whole. Of the
  // local rows, those of the last LOCAL_EXTENT positions are wanted, and only the ones no earlier
  // stop of this conversation took are copied: a page's rows are kept once and added to.
  std::shared_ptr<Stop> snapshot(Slot &slot) {
    HIP_CK(hipStreamSynchronize(eng.stream));
    auto stop = std::make_shared<Stop>();
    const size_t tokens = slot.ids.size();
    stop->ids = slot.ids;
    stop->anchor_token = slot.anchor_token;
    stop->state.resize(STATE_BYTES);
    HIP_CK(hipMemcpy(stop->state.data(), state_of(slot.index), STATE_BYTES, hipMemcpyDeviceToHost));
    for (size_t first = window_first(tokens); first < tokens;) {
      const size_t end = std::min(tokens, (first / STREAM_PAGE_ROWS + 1) * STREAM_PAGE_ROWS);
      Page &page = *slot.pages[first / STREAM_PAGE_ROWS];
      auto rows = page.local.lock();
      // Rows that begin too late, or end before this window begins, cannot be added to: the
      // positions between are no longer in the ring.
      if (!rows || rows->first > first || rows->end < first) {
        rows = std::make_shared<LocalRows>();
        rows->rows.reset(new uint8_t[local_position_bytes() * STREAM_PAGE_ROWS]);
        rows->first = rows->end = first;
        page.local = rows;
      }
      if (rows->end < end) {
        copy_local(slot.index, *rows, rows->end, end, /*to_card=*/false);
        rows->end = end;
      }
      stop->window.push_back(rows);
      first = end;
    }
    stop->pages.assign(slot.pages.begin(), slot.pages.begin() + pages_for(tokens));
    stop->last_used = ++use_clock;
    return stop;
  }

  // Put a stop's conversation into an empty slot. The pages below the stop's last whole page
  // boundary are shared with it. The page the stop ends in is copied: the conversation writes
  // on from there, and so may whoever else holds that page. Output: 1 done; 0 the stop could not
  // be read (nothing changed); -1 the card has no room now (nothing changed).
  int seat(Slot &slot, const std::shared_ptr<Stop> &stop) {
    const auto started = std::chrono::steady_clock::now();
    const bool from_disk = !stop->in_memory();
    if (!load_body(*stop)) return 0;
    HIP_CK(hipStreamSynchronize(eng.stream));
    const size_t tokens = stop->ids.size(), whole = tokens / STREAM_PAGE_ROWS, partial = tokens % STREAM_PAGE_ROWS;
    // What the card already holds is pinned first, so that making room cannot take it away.
    size_t missing = partial ? 1 : 0;
    for (size_t index = 0; index < whole; ++index) {
      ++stop->pages[index]->seated;
      if (stop->pages[index]->card < 0) ++missing;
    }
    stop_in_use = stop.get();
    const bool room = make_room(missing);
    stop_in_use = nullptr;
    if (!room) {
      for (size_t index = 0; index < whole; ++index) --stop->pages[index]->seated;
      return -1;
    }
    for (size_t index = 0; index < whole; ++index) {
      if (stop->pages[index]->card < 0) move_onto_card(*stop->pages[index]);
      slot.pages.push_back(stop->pages[index]);
    }
    if (partial) {
      const Page &from = *stop->pages[whole];
      PagePtr page = new_page();
      page->card = take_free_page();
      page->seated = 1;
      if (from.card < 0) {
        copy_page(page->card, const_cast<uint8_t *>(from.host.data()), partial, /*to_card=*/true);
      } else {
        for (const auto &array : global_arrays)
          HIP_CK(hipMemcpy(static_cast<uint8_t *>(array.first) + size_t(page->card) * STREAM_PAGE_ROWS * array.second,
                           static_cast<uint8_t *>(array.first) + size_t(from.card) * STREAM_PAGE_ROWS * array.second,
                           partial * array.second, hipMemcpyDeviceToDevice));
      }
      slot.pages.push_back(page);
    }
    write_page_table(slot, 0);
    HIP_CK(hipMemcpy(state_of(slot.index), stop->state.data(), STATE_BYTES, hipMemcpyHostToDevice));
    for (const auto &rows : stop->window) {
      const size_t first = std::max(rows->first, window_first(tokens)), end = std::min(rows->end, tokens);
      if (first < end) copy_local(slot.index, *rows, first, end, /*to_card=*/true);
    }
    slot.ids = stop->ids;
    slot.anchor_token = stop->anchor_token;
    stop->last_used = ++use_clock;
    fprintf(stderr, "[session] slot %d picked up a %s of %zu tokens%s in %.2f s\n", slot.index, stop->system_prompt ? "system prompt" : "conversation",
            tokens, from_disk ? " from disk" : "", seconds_since(started));
    return 1;
  }

  // Take the slot from a conversation nobody is asking about. Its end is kept as a stop unless
  // it is short or has barely left a stop it began with (prefilling that again is as quick); its
  // rewind points, and earlier ends of the same conversation, are let go of.
  void park(Slot &slot) {
    const auto started = std::chrono::steady_clock::now();
    const size_t tokens = slot.ids.size();
    auto begins_it = [&](const std::shared_ptr<Stop> &stop) {
      return stop->ids.size() <= tokens && std::equal(stop->ids.begin(), stop->ids.end(), slot.ids.begin());
    };
    size_t covered = 0;
    for (const auto &stop : stops)
      if (stop->conversation != slot.conversation && begins_it(stop)) covered = std::max(covered, stop->ids.size());
    std::shared_ptr<Stop> end;
    if (tokens >= size_t(SESSION_STOP_MIN_TOKENS) && tokens - covered >= size_t(SESSION_STOP_MIN_NEW_TOKENS)) end = snapshot(slot);
    stops.erase(std::remove_if(stops.begin(), stops.end(),
                               [&](const std::shared_ptr<Stop> &stop) {
                                 const bool earlier_end = end && !stop->system_prompt && !stop->conversation && begins_it(stop);
                                 return stop->conversation == slot.conversation || earlier_end;
                               }),
                stops.end());
    if (end) stops.push_back(end);
    const int index = slot.index;
    unseat(slot);
    if (end) {
      // What it holds that no other stop does: its state block, and the local rows past the
      // pages it shares with the stop it began from.
      size_t own_bytes = end->state.size();
      for (const auto &rows : end->window)
        if (rows.use_count() == 1) own_bytes += (rows->end - rows->first) * local_position_bytes();
      fprintf(stderr, "[session] slot %d gave way: its conversation of %zu tokens is kept (%zu MB of its own in memory, its pages still on the card) in %.2f s\n",
              index, tokens, own_bytes >> 20, seconds_since(started));
    } else {
      fprintf(stderr, "[session] slot %d gave way: its conversation of %zu tokens is not worth keeping\n", index, tokens);
    }
    trim_memory();
  }

  // The longest stop whose tokens are the first tokens of `ids`, except one without an anchor
  // that covers them all: the last token has to be run to get a pick. nullptr when none fits.
  std::shared_ptr<Stop> longest_stop(const std::vector<int> &ids) const {
    std::shared_ptr<Stop> best;
    for (const auto &stop : stops) {
      const size_t tokens = stop->ids.size();
      if (tokens > ids.size() || (stop->anchor_token < 0 && tokens == ids.size())) continue;
      if ((!best || tokens > best->ids.size()) && std::equal(stop->ids.begin(), stop->ids.end(), ids.begin())) best = stop;
    }
    return best;
  }

  // A prefill has reached a mark or its prompt's end: take a stop there, unless there is one. A
  // mark reached after a long stretch of fresh prefill is the stretch not to pay for twice, so
  // that stop serves every conversation and goes to disk; any other is a rewind point of this
  // conversation, of which the newest few are kept.
  void reached(Slot &slot, bool at_mark) {
    for (const auto &stop : stops)
      if (stop->ids == slot.ids && (stop->anchor_token >= 0 || slot.anchor_token < 0)) return;
    const auto started = std::chrono::steady_clock::now();
    const int tokens = static_cast<int>(slot.ids.size());
    auto stop = snapshot(slot);
    if (at_mark && tokens - slot.fresh_from >= SESSION_STOP_MIN_TOKENS) {
      stop->system_prompt = true;
      slot.fresh_from = tokens;
      stops.push_back(stop);
      if (!store_directory.empty()) {
        // A full disk is no reason to lose the conversation: the stop stays in memory.
        try {
          write_stop(*stop);
        } catch (const std::exception &error) {
          fprintf(stderr, "[session] system prompt kept in memory only: %s\n", error.what());
        }
      }
      std::error_code ignored;
      fprintf(stderr, "[session] kept a system prompt of %d tokens%s in %.2f s\n", tokens,
              stop->file.empty() ? "" : (" (" + std::to_string(fs::file_size(stop->file, ignored) >> 20) + " MB on disk)").c_str(), seconds_since(started));
    } else {
      stop->conversation = slot.conversation;
      const auto is_ours = [&](const std::shared_ptr<Stop> &other) { return other->conversation == slot.conversation; };
      if (std::count_if(stops.begin(), stops.end(), is_ours) >= SESSION_CHECKPOINTS_KEPT) stops.erase(std::find_if(stops.begin(), stops.end(), is_ours));
      stops.push_back(stop);
    }
    trim_memory();
  }

  // ------------------------------------------------------------------ streams ---------------

  // Start serving a prompt, from as much as is still right. Input: the caller's number for the
  // stream, the most tokens its reply may carry, the whole prompt (which the caller has checked
  // fits), and the positions it wants stops at. Output: how many of the prompt's leading tokens
  // are committed already, or -1 when it cannot be served now and the caller should ask again.
  // A slot whose conversation this prompt carries on (it holds all of it, or parts from it only
  // after the prompt it was last asked with) is this conversation's slot: it goes on as it is
  // when that covers the most, and is otherwise filled again from the longest stop the prompt
  // begins with. Any other prompt is another conversation and gets an empty slot, or the slot of
  // the conversation idle longest, which is kept as a stop first.
  int open(int stream_id, int max_new_tokens, std::vector<int> prompt, std::vector<int> marks) {
    Slot *own = nullptr;
    size_t own_shared = 0;
    for (Slot &slot : slots) {
      if (!slot.conversation || slot.open) continue;
      const size_t shared = shared_prefix(prompt, slot.ids);
      if ((shared == slot.ids.size() || shared >= size_t(slot.prompt_tokens)) && (!own || shared > own_shared)) {
        own = &slot;
        own_shared = shared;
      }
    }
    // With no anchor the prompt's last token has to be run to get one, even when the caches hold it.
    const bool carries_on = own && own_shared == own->ids.size() && (own->anchor_token >= 0 || own_shared < prompt.size());
    std::shared_ptr<Stop> stop = longest_stop(prompt);
    const size_t offered = std::max(carries_on ? own_shared : 0, stop ? stop->ids.size() : 0);

    // Where this prompt parts from text the engine holds (a stop, or a conversation in a slot)
    // without that text serving it: prompts that begin alike up to there are likely to come
    // again (the same instructions with another ledger extract, another project, another tool
    // list), so this prefill leaves a stop at the page boundary before that point when it is far
    // past what the prompt starts from. The next such prompt starts there.
    size_t parts_at = 0;
    for (const auto &other : stops) {
      const size_t shared = shared_prefix(prompt, other->ids);
      if (shared < other->ids.size()) parts_at = std::max(parts_at, shared);
    }
    for (const Slot &other : slots) {
      const size_t shared = shared_prefix(prompt, other.ids);
      if (shared < other.ids.size()) parts_at = std::max(parts_at, shared);
    }
    const size_t learned = parts_at / STREAM_PAGE_ROWS * STREAM_PAGE_ROWS;
    if (learned >= offered + SESSION_STOP_MIN_TOKENS && learned < prompt.size() &&
        std::find(marks.begin(), marks.end(), static_cast<int>(learned)) == marks.end())
      marks.insert(std::upper_bound(marks.begin(), marks.end(), static_cast<int>(learned)), static_cast<int>(learned));

    // Another stream is still prefilling text this prompt begins with, and will leave a stop at
    // a mark this prompt reaches too: better to wait for that stop than to prefill the same text
    // beside it.
    for (const Slot &other : slots) {
      if (!other.open || other.ids.size() >= other.prompt.size()) continue;
      const size_t shared = shared_prefix(prompt, other.prompt);
      for (int mark : other.marks)
        if (other.ids.size() < size_t(mark) && size_t(mark) <= shared && size_t(mark) < prompt.size() && size_t(mark) >= offered + SESSION_STOP_MIN_TOKENS)
          return -1;
    }

    Slot *slot = own;
    for (Slot &candidate : slots)
      if (!slot && !candidate.conversation) slot = &candidate;
    if (!slot) {
      for (Slot &candidate : slots)
        if (!candidate.open && (!slot || candidate.last_used < slot->last_used)) slot = &candidate;
      if (!slot) return -1;
      park(*slot);
      stop = longest_stop(prompt);
    }
    const uint64_t conversation = own ? own->conversation : ++conversation_clock;
    if (!(carries_on && own_shared == offered)) {
      unseat(*slot);
      while (stop) {
        const int seated = seat(*slot, stop);
        if (seated < 0) return -1;
        if (seated > 0) break;
        stops.erase(std::remove(stops.begin(), stops.end(), stop), stops.end());
        stop = longest_stop(prompt);
      }
      // The end of a conversation that had lost its slot is from now on a rewind point of it.
      if (stop && !stop->system_prompt && !stop->conversation) stop->conversation = conversation;
    }
    slot->conversation = conversation;
    slot->open = true;
    if (!grow(*slot, prompt.size() + SESSION_STEP_ROOM_TOKENS)) {
      unseat(*slot);
      return -1;
    }
    slot->stream_id = stream_id;
    slot->remaining = std::max(1, max_new_tokens);
    slot->anchor_sent = false;
    slot->fresh_from = static_cast<int>(slot->ids.size());
    slot->prompt_tokens = static_cast<int>(prompt.size());
    slot->last_used = ++use_clock;
    slot->prompt = std::move(prompt);
    slot->marks = std::move(marks);
    return static_cast<int>(slot->ids.size());
  }

  // The request is over, by its own end or the caller's word. The conversation stays in its slot.
  void close(Slot &slot) {
    slot.open = false;
    slot.last_used = ++use_clock;
    std::vector<int>().swap(slot.prompt);
  }

  // Add what a stream emitted to a pass's reply, and end the stream when that was the end of its
  // reply or all the caller asked for.
  void emit(std::string &events, Slot &slot, const std::vector<int> &tokens) {
    events += " T:" + std::to_string(slot.stream_id) + ":";
    for (size_t i = 0; i < tokens.size(); ++i) events += (i ? "," : "") + std::to_string(tokens[i]);
    slot.remaining -= static_cast<int>(tokens.size());
    if (tokens.back() == stop_token) end(events, slot, "stop");
    else if (slot.remaining <= 0) end(events, slot, "length");
  }

  void end(std::string &events, Slot &slot, const char *why) {
    events += " E:" + std::to_string(slot.stream_id) + ":" + why;
    close(slot);
  }

  hipGraphExec_t pass_graph(int P, bool with_picks) {
    hipGraphExec_t &graph = pass_graphs[P][with_picks ? 1 : 0];
    if (graph) return graph;
    HIP_CK(hipStreamBeginCapture(eng.stream, hipStreamCaptureModeGlobal));
    eng.issue_step_batch_dev(P, eng.b_start_pos, /*capture_taps=*/eng.has_mtp, /*compute_logits=*/with_picks, global_splits);
    eng.commit_conv_histories_dev(P, eng.b_start_pos);
    if (eng.has_mtp) eng.mtp.ingest_target_taps_dev(eng.b_taps, P, eng.b_start_pos, eng.kv_dtype, eng.stream);
    hipGraph_t captured = nullptr;
    HIP_CK(hipStreamEndCapture(eng.stream, &captured));
    HIP_CK(hipGraphInstantiate(&graph, captured, nullptr, nullptr, 0));
    HIP_CK(hipGraphDestroy(captured));
    return graph;
  }

  // The taps of batch token `token` become the stream's: where its drafter starts from next.
  void keep_taps(const Slot &slot, int token) {
    if (!eng.has_mtp) return;
    HIP_CK(hipMemcpyAsync(state_of(slot.index) + STREAM_HISTORY_FLOATS, eng.b_taps + size_t(token) * 4 * D, TAPS_BYTES, hipMemcpyDeviceToDevice, eng.stream));
  }

  // One decode step of a stream that has the card to itself, with the drafter: its anchor and K
  // draft tokens behind it go through the model. The step emits up to K + 1 tokens, never more
  // than the reply may still carry, and nothing after the stop token. The anchor and every
  // emitted token but the last are committed; the last is the new anchor. So the card never
  // holds a token the caller was not given. Same acceptance rule as the engine's run_mtp_decode,
  // so the tokens are the plain greedy ones.
  void draft_step(Slot &slot, std::string &events) {
    const int K = std::max(1, std::min(MTP_K_MAX, mtp_k));
    const int P = K + 1;
    const int anchor_position = static_cast<int>(slot.ids.size());
    if (!grow(slot, anchor_position + P)) return end(events, slot, "length");
    for (int token = 0; token < P; ++token) batch_host.token[token] = {anchor_position + token, slot.index, token};
    pass_tokens[0] = slot.anchor_token;
    HIP_CK(hipMemcpyAsync(batch_dev, &batch_host, sizeof(StreamBatch), hipMemcpyHostToDevice, eng.stream));
    HIP_CK(hipMemcpyAsync(eng.b_tok_ids, pass_tokens, sizeof(int), hipMemcpyHostToDevice, eng.stream));
    HIP_CK(hipMemcpyAsync(eng.mtp.prev_tok_dev, pass_tokens, sizeof(int), hipMemcpyHostToDevice, eng.stream));
    HIP_CK(hipMemcpyAsync(eng.last_committed_taps, state_of(slot.index) + STREAM_HISTORY_FLOATS, TAPS_BYTES, hipMemcpyDeviceToDevice, eng.stream));
    eng.ensure_spec_graph(K, global_splits);
    HIP_CK(hipGraphLaunch(eng.spec_graphs[K], eng.stream));
    int batch_tokens[MAX_BATCH_P]{}, predictions[MAX_BATCH_P]{};
    HIP_CK(hipMemcpyAsync(batch_tokens, eng.b_tok_ids, P * sizeof(int), hipMemcpyDeviceToHost, eng.stream));
    HIP_CK(hipMemcpyAsync(predictions, eng.b_pred_ids, P * sizeof(int), hipMemcpyDeviceToHost, eng.stream));
    HIP_CK(hipStreamSynchronize(eng.stream));

    // predictions[token] is the model's pick after the batch's first token + 1 tokens. It is
    // emitted, and the draft behind it stays in play only while it is that same token.
    std::vector<int> emitted;
    for (int token = 0; token < P; ++token) {
      emitted.push_back(predictions[token]);
      if (predictions[token] == stop_token || token == K || static_cast<int>(emitted.size()) == slot.remaining || batch_tokens[token + 1] != predictions[token]) break;
    }
    const int committed_now = static_cast<int>(emitted.size());
    eng.commit_conv_histories_dev(committed_now, eng.b_start_pos);
    eng.mtp.ingest_target_taps_dev(eng.b_taps, committed_now, eng.b_start_pos, eng.kv_dtype, eng.stream);
    keep_taps(slot, committed_now - 1);
    slot.ids.push_back(slot.anchor_token);
    slot.ids.insert(slot.ids.end(), emitted.begin(), emitted.end() - 1);
    slot.anchor_token = emitted.back();
    emit(events, slot, emitted);
  }

  // One pass of the card over every open stream. A stream whose prompt is in and whose first
  // token has not been given out gives it out (it is the anchor a prefill or a stop left, and
  // costs nothing). A single stream that decodes while none prefills takes a drafter step. Else
  // the pass carries one token of every decoding stream, and the room left is shared by the
  // prefilling ones, each a run of its prompt's next tokens that ends at its next mark.
  // Output: what happened, one item per stream that did something: " P:<stream>:<tokens in>:
  // <tokens>" for a prompt going in, " T:<stream>:<ids>" for tokens of a reply, and after it
  // " E:<stream>:<stop|length>" when that ended the stream.
  // Every pass is waited for before the next is queued. The runtime's launch queue is a ring of
  // 16384 packets and a pass is about 850 of them; long bursts queued without a wait stopped
  // being served on 2026-11-30 (384 passes queued at once stalled 10 times of 12, a wait every
  // 16 or fewer never), the card idle and the host waiting for room forever.
  std::string pass() {
    std::string events;
    std::vector<Slot *> decoding, prefilling;
    for (Slot &slot : slots) {
      if (!slot.open) continue;
      if (slot.ids.size() < slot.prompt.size()) {
        prefilling.push_back(&slot);
      } else if (!slot.anchor_sent) {
        slot.anchor_sent = true;
        emit(events, slot, {slot.anchor_token});
      } else {
        decoding.push_back(&slot);
      }
    }
    if (decoding.size() == 1 && prefilling.empty() && eng.has_mtp) {
      draft_step(*decoding[0], events);
      return events;
    }

    struct Run {
      Slot *slot;
      int first_token, count;
    };
    std::vector<Run> runs;
    int P = 0;
    // The model's picks are needed after a decoding stream's token and after a prompt's last.
    bool with_picks = false;
    for (Slot *slot : decoding) {
      const int position = static_cast<int>(slot->ids.size());
      if (!grow(*slot, position + 1)) {
        end(events, *slot, "length");
        continue;
      }
      batch_host.token[P] = {position, slot->index, 0};
      pass_tokens[P] = slot->anchor_token;
      runs.push_back({slot, P++, 1});
      with_picks = true;
    }
    // The prefilling streams share what is left, in turns, so that none waits behind another
    // when there is not room for all.
    for (size_t turn = 0; turn < prefilling.size() && P < MAX_BATCH_P; ++turn) {
      Slot *slot = prefilling[(prefill_turn + turn) % prefilling.size()];
      const int start = static_cast<int>(slot->ids.size());
      const int share = std::max(1, (MAX_BATCH_P - P) / static_cast<int>(prefilling.size() - turn));
      int stop_at = std::min(static_cast<int>(slot->prompt.size()), start + share);
      for (int mark : slot->marks) {
        if (start < mark && mark < stop_at) {
          stop_at = mark;
          break;
        }
      }
      for (int position = start; position < stop_at; ++position) {
        batch_host.token[P + position - start] = {position, slot->index, position - start};
        pass_tokens[P + position - start] = slot->prompt[position];
      }
      runs.push_back({slot, P, stop_at - start});
      P += stop_at - start;
      with_picks = with_picks || stop_at == static_cast<int>(slot->prompt.size());
    }
    ++prefill_turn;
    if (runs.empty()) return events;

    HIP_CK(hipMemcpyAsync(batch_dev, &batch_host, sizeof(StreamBatch), hipMemcpyHostToDevice, eng.stream));
    HIP_CK(hipMemcpyAsync(eng.b_tok_ids, pass_tokens, P * sizeof(int), hipMemcpyHostToDevice, eng.stream));
    HIP_CK(hipGraphLaunch(pass_graph(P, with_picks), eng.stream));
    for (const Run &run : runs) keep_taps(*run.slot, run.first_token + run.count - 1);
    int predictions[MAX_BATCH_P]{};
    if (with_picks) HIP_CK(hipMemcpyAsync(predictions, eng.b_pred_ids, P * sizeof(int), hipMemcpyDeviceToHost, eng.stream));
    HIP_CK(hipStreamSynchronize(eng.stream));

    for (const Run &run : runs) {
      Slot &slot = *run.slot;
      const int pick = predictions[run.first_token + run.count - 1];
      if (slot.anchor_sent) {
        // A decoding stream: its anchor is committed and the model's pick is the new one.
        slot.ids.push_back(slot.anchor_token);
        slot.anchor_token = pick;
        emit(events, slot, {pick});
        continue;
      }
      const int tokens = static_cast<int>(slot.prompt.size());
      const int now_in = static_cast<int>(slot.ids.size()) + run.count;
      slot.ids.insert(slot.ids.end(), slot.prompt.begin() + slot.ids.size(), slot.prompt.begin() + now_in);
      slot.anchor_token = (now_in == tokens) ? pick : -1;
      const bool at_mark = std::find(slot.marks.begin(), slot.marks.end(), now_in) != slot.marks.end();
      if (at_mark || now_in == tokens) reached(slot, at_mark);
      events += " P:" + std::to_string(slot.stream_id) + ":" + std::to_string(now_in) + ":" + std::to_string(tokens);
    }
    return events;
  }

  // Serve until stdin ends. Every request is one line and gets one line back:
  //   OPEN <stream> <most new tokens> <marks> <ids>  ->  OPENED <stream> <tokens kept> <tokens>
  //                                                      BUSY <stream>   no slot or page is free
  //                                                      now, or another stream is prefilling the
  //                                                      same text: ask again after some STEPs
  //                                                      REFUSED <stream> <why>   it never fits
  //   STEP                                           ->  STEP<what happened>   one pass, see pass()
  //   CLOSE <stream>                                 ->  CLOSED <stream>
  //   a line that is none of these, or a failure     ->  ERROR <why>   every stream is over: what
  //                                                      the card holds is no longer known, and
  //                                                      every slot starts from nothing
  // <stream> is any number the caller picks. <marks> and <ids> are comma separated. <marks> are
  // token counts the caller wants a stop at on the way, 0 for none: where the system prompt ends
  // and where the newest message begins, so a prompt that differs only from there on starts
  // there. <tokens kept> is what needs no prefill.
  // A stream ends itself at the stop token or when its reply has all the tokens asked for; CLOSE
  // is for a caller that leaves earlier. Either way the conversation stays where it is.
  int run() {
    load_index();
    printf("READY max_ctx=%d streams=%d\n", eng.max_seq, stream_count);
    fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line == "QUIT") break;
      try {
        if (line == "STEP") {
          printf("STEP%s\n", pass().c_str());
        } else if (line.rfind("CLOSE ", 0) == 0) {
          const int stream_id = std::atoi(line.c_str() + 6);
          for (Slot &slot : slots)
            if (slot.open && slot.stream_id == stream_id) close(slot);
          printf("CLOSED %d\n", stream_id);
        } else if (line.rfind("OPEN ", 0) == 0) {
          std::istringstream words(line.substr(5));
          int stream_id = 0, max_new_tokens = 0;
          std::string marks_text, ids_text;
          words >> stream_id >> max_new_tokens >> marks_text >> ids_text;
          std::vector<int> prompt = parse_csv_ints(ids_text);
          const size_t tokens = prompt.size();
          if (prompt.empty() || tokens + SESSION_STEP_ROOM_TOKENS >= size_t(eng.max_seq)) {
            printf("REFUSED %d a prompt of %zu tokens does not fit the %d this engine holds\n", stream_id, tokens, eng.max_seq);
          } else {
            // A mark early in the prompt is not worth a stop, and one at its end is the end.
            std::vector<int> marks = parse_csv_ints(marks_text);
            marks.erase(std::remove_if(marks.begin(), marks.end(), [&](int mark) { return mark < SESSION_MARK_MIN_TOKENS || mark >= static_cast<int>(tokens); }),
                        marks.end());
            // Before each mark that is left, one more on the page boundary a little ahead of it
            // (see SESSION_MARK_LEAD_TOKENS). It is reached first, so after a long stretch of
            // fresh prefill it is the one that becomes the stop for every conversation.
            for (size_t given = marks.size(), index = 0; index < given; ++index) {
              const int ahead = (marks[index] - SESSION_MARK_LEAD_TOKENS) / STREAM_PAGE_ROWS * STREAM_PAGE_ROWS;
              if (ahead >= SESSION_MARK_MIN_TOKENS) marks.push_back(ahead);
            }
            std::sort(marks.begin(), marks.end());
            marks.erase(std::unique(marks.begin(), marks.end()), marks.end());
            const int kept = open(stream_id, max_new_tokens, std::move(prompt), std::move(marks));
            if (kept < 0) printf("BUSY %d\n", stream_id);
            else printf("OPENED %d %d %zu\n", stream_id, kept, tokens);
          }
        } else {
          throw std::runtime_error("expected OPEN <stream> <most new tokens> <marks> <ids>, STEP or CLOSE <stream>");
        }
      } catch (const std::exception &error) {
        // The stops are host memory and stay.
        for (Slot &slot : slots) unseat(slot);
        printf("ERROR %s\n", error.what());
      }
      fflush(stdout);
    }
    return 0;
  }
};

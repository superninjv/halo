# SPDX-License-Identifier: Apache-2.0
"""Hybrid Sliding-Ring + Paged Head-Major TurboQuant (`glob8_k4_v3_pk8`) KV Cache.

Exact memory profile per stream for Inkling-2-Mini (48 visits = 40 sliding + 8 global):
  - 40 sliding visits (`W=1024`): up to 64 rollback slots (`1088` tokens, BF16) = 178.3 MB maximum.
    Short caches allocate only the slots they can use.
  - 8 global visits (`kv_mode="tq"`): 32 packed K4/V3 words and one RMS pair per head,
    `PAGE_SIZE=32`, plus a fixed rotated BF16 prefix. 8,448 B/tok + 256 KiB.
  - `kv_mode="bf16"`: exact BF16 global KV pool for A/B quality parity verification.
  - 48 visit 3-tap conv histories (`keys`, `values`, `attention_output`, `expert_output`) with
    fast `snapshot_conv()` / `restore_conv()` and `truncate(new_len)` for Loop Drafting rollback.
  - `SharedTQPagePool`: global refcounted page pool across concurrent streams with CoW and
    RadixPrefixCache eviction hook for 256K multi-stream serving.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
import weakref

import torch

from .config import Inkling2Config
from .kernels.turboquant_kv import (
    K4V3_WORDS,
    PREFIX_KEEP,
    TQ_DEFAULT_PAGE_SIZE,
    rht_forward_ref,
    tq_store_kv_paged,
)

# Each chunk writes all its keys before running attention. Leave room for
# the preceding window and all but the first key of the largest chunk.
ROLLBACK_SLOTS = 64

# Default context-length tiers keyed by total GPU VRAM bytes (always overridable).
VRAM_TIER_256K_BYTES = 40_000_000_000
VRAM_TIER_128K_BYTES = 16_000_000_000
VRAM_TIER_64K_BYTES = 12_000_000_000
# Threshold above which unpooled TQ caches auto-switch to a lazy growable SharedTQPagePool
# so uncapped 1M-context calls never eagerly allocate multi-GB KV slabs upfront.
LAZY_TQ_EAGER_BYTES = 256 * 1024 * 1024


def default_max_context(total_vram_bytes: int) -> int:
    """Select first-class default context length for a GPU's VRAM capacity.

    - >= 40 GB (RTX PRO 6000 96 GB, A100/H100/H200): 262,144 (256K)
    - 16–39 GB (RX 9060 XT 16 GB, L4 24 GB, 4090/5090): 131,072 (128K)
    - 12–15 GB: 65,536 (64K)
    - < 12 GB (e.g. 6–8 GB offloaded laptops/cards): 16,384 (16K)
    """
    vram = int(total_vram_bytes)
    if vram >= VRAM_TIER_256K_BYTES:
        return 262144
    if vram >= VRAM_TIER_128K_BYTES:
        return 131072
    if vram >= VRAM_TIER_64K_BYTES:
        return 65536
    return 16384


def tq_global_bytes_per_token(config: Inkling2Config, kv_mode: str = "tq") -> int:
    """Global-visit KV bytes per token across all global visits (8,448 B/tok for Inkling-2 TQ)."""
    n_global = len(config.global_visit_indices())
    hkv = config.key_value_heads
    if kv_mode == "tq":
        return n_global * hkv * (K4V3_WORDS + 1) * 4
    return n_global * hkv * config.head_size * 2 * 2


def _lazy_tq_peak_pages(
    *,
    num_streams: int,
    prompt_len: int,
    max_seq_len: int,
    page_size: int = TQ_DEFAULT_PAGE_SIZE,
    shared_src_pool: bool = True,
) -> int:
    """Peak physical global pages needed for prefill-fork plus decode up to `max_seq_len`."""
    full = prompt_len // page_size
    has_tail = 1 if (prompt_len % page_size) else 0
    max_pages = max(1, (max_seq_len + page_size - 1) // page_size)
    shared = full if num_streams > 1 else 0
    decode_peak = shared + num_streams * max(1, max_pages - shared)
    # During fork_from_prefill on a shared pool, a partial prompt tail page stays pinned
    # on the source cache until all `num_streams` destination tail pages are copied.
    fork_peak = full + (num_streams + (1 if shared_src_pool else 0) if has_tail else 0)
    return max(decode_peak, fork_peak)


def make_lazy_tq_pool(
    config: Inkling2Config,
    *,
    num_streams: int,
    prompt_len: int,
    max_seq_len: int,
    sliding_kv_mode: str = "bf16",
    page_size: int = TQ_DEFAULT_PAGE_SIZE,
    device: str | torch.device = "cuda",
) -> SharedTQPagePool:
    """Create a compact demand-paged growable TQ pool sized for prompt + initial runway."""
    prompt_pages = max(1, (prompt_len + page_size - 1) // page_size)
    max_needed = _lazy_tq_peak_pages(
        num_streams=num_streams,
        prompt_len=prompt_len,
        max_seq_len=max_seq_len,
        page_size=page_size,
        shared_src_pool=True,
    )
    # Initial runway: prompt + 64 pages (~2K tokens) per stream, growing by 2x on demand up to max_needed.
    initial_pages = min(max_needed, max(256, prompt_pages + num_streams * 64))
    return SharedTQPagePool(
        config,
        total_pages=initial_pages,
        kv_mode="tq",
        sliding_kv_mode=sliding_kv_mode,
        page_size=page_size,
        device=device,
        allow_grow=(initial_pages < max_needed),
        max_pages_cap=max_needed,
    )


@dataclass
class ConvHistorySnapshot:
    length: int
    # Per-visit snapshot of the 4 small 3-tap conv buffers (tiny: ~1.9 MB total across 48 visits!)
    conv: list[dict[str, torch.Tensor]]


@dataclass
class VisitKVState:
    visit_idx: int
    layer_idx: int
    is_sliding: bool
    kv_mode: str
    sliding_kv_mode: str = "bf16"
    # For S > 1 the sliding/global buffers and conv histories have a leading S dimension.
    # Sliding ring buffer (or BF16 global buffer): [cap, Hkv, 128] bf16
    k_bf16: torch.Tensor | None = None
    v_bf16: torch.Tensor | None = None
    # Quantized INT8 sliding ring buffer + packed FP16 (k_scale, v_scale) in int32:
    k_i8: torch.Tensor | None = None         # [cap, Hkv, 128] int8
    v_i8: torch.Tensor | None = None         # [cap, Hkv, 128] int8
    kv_scales: torch.Tensor | None = None    # [cap, Hkv] int32 (packed fp16 k_scale | v_scale<<16)
    # Global TQ: k_pages contains both sets of codes; v_pages holds both scales.
    k_pages: torch.Tensor | None = None      # [max_pages, Hkv, PAGE_SIZE, 32] int32
    v_pages: torch.Tensor | None = None      # [max_pages, Hkv, PAGE_SIZE] int32
    pk_k_rot: torch.Tensor | None = None     # [S, 8, Hkv, 128] bf16
    pk_v_rot: torch.Tensor | None = None     # [S, 8, Hkv, 128] bf16
    # 3-tap causal conv histories: {"keys": [3, 1024], "values": [3, 1024], "attention_output": [3, 2304], "expert_output": [3, 2304]}
    conv: dict[str, torch.Tensor] = field(default_factory=dict)


class SharedTQPagePool:
    """Single shared global KV page pool with integer refcounts, free-list, CoW, and eviction hook.

    Allocates one global tensor pair per global visit across all concurrent streams so prompt
    prefix blocks can be shared zero-copy via `Box12CachePlan.page_table[S, max_pages_per_stream]`.
    """

    def __init__(
        self,
        config: Inkling2Config,
        *,
        total_pages: int,
        kv_mode: str = "tq",
        sliding_kv_mode: str = "bf16",
        page_size: int = TQ_DEFAULT_PAGE_SIZE,
        device: str | torch.device = "cuda",
        allow_grow: bool = False,
        max_pages_cap: int | None = None,
    ) -> None:
        if kv_mode not in ("tq", "bf16"):
            raise ValueError(f"Unsupported kv_mode={kv_mode}")
        if sliding_kv_mode not in ("bf16", "int8"):
            raise ValueError(f"Unsupported sliding_kv_mode={sliding_kv_mode}")
        if total_pages < 1:
            raise ValueError(f"total_pages must be positive, got {total_pages}")
        if page_size < PREFIX_KEEP or (page_size & (page_size - 1)) != 0:
            raise ValueError(f"page_size must be a power of 2 >= {PREFIX_KEEP}, got {page_size}")

        self.config = config
        self.total_pages = int(total_pages)
        self.kv_mode = kv_mode
        self.sliding_kv_mode = sliding_kv_mode
        self.page_size = int(page_size)
        self.device = torch.device(device)
        self._allow_grow = bool(allow_grow)
        self._max_pages_cap = int(max_pages_cap) if max_pages_cap is not None else None
        self.pool_generation: int = 0
        self._attached_caches: weakref.WeakSet[object] = weakref.WeakSet()
        self.global_visits = list(config.global_visit_indices())
        hkv, hd = config.key_value_heads, config.head_size

        if self.device.type == "cuda":
            from .native_backend import enforce_vram_budget

            if kv_mode == "tq":
                per_visit = self.total_pages * hkv * self.page_size * (K4V3_WORDS + 1) * 4
            else:
                per_visit = self.total_pages * hkv * self.page_size * hd * 2 * 2
            projected = len(self.global_visits) * per_visit
            label = f"SharedTQPagePool({kv_mode}, pages={self.total_pages})"
            try:
                enforce_vram_budget(self.device, projected, label)
            except RuntimeError:
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
                enforce_vram_budget(self.device, projected, label)

        self.k_pages: dict[int, torch.Tensor] = {}
        self.v_pages: dict[int, torch.Tensor] = {}
        pool_bytes = 0
        for v_idx in self.global_visits:
            if kv_mode == "tq":
                kp = torch.zeros((self.total_pages, hkv, self.page_size, K4V3_WORDS), dtype=torch.int32, device=self.device)
                vp = torch.zeros((self.total_pages, hkv, self.page_size), dtype=torch.int32, device=self.device)
            else:
                kp = torch.zeros((self.total_pages, hkv, self.page_size, hd), dtype=torch.bfloat16, device=self.device)
                vp = torch.zeros((self.total_pages, hkv, self.page_size, hd), dtype=torch.bfloat16, device=self.device)
            self.k_pages[v_idx] = kp
            self.v_pages[v_idx] = vp
            pool_bytes += kp.nbytes + vp.nbytes

        self.pool_vram_bytes: int = pool_bytes
        # LIFO free list keeps recently touched physical pages hot in L2.
        self._free_pages: list[int] = list(range(self.total_pages - 1, -1, -1))
        self.refcounts: list[int] = [0] * self.total_pages
        # A recycled page ID must never validate an old boundary snapshot.
        self._generations = [0] * self.total_pages
        # Match handles pin pages but are not stream mappings. In particular,
        # merely copying a match's IDs into a table cannot transfer ownership.
        self._match_refs = [0] * self.total_pages
        self._radix_owned: set[int] = set()
        self._evictor: Callable[[int], int] | None = None
        self._pin_change: Callable[[int, bool], None] | None = None
        self._evictable_count: Callable[[], int] | None = None

    def set_evictor(
        self, evictor: Callable[[int], int] | None, *,
        pin_change: Callable[[int, bool], None] | None = None,
        evictable_count: Callable[[], int] | None = None,
    ) -> None:
        """One scheduler owns the pool, tree, and pin transitions together."""
        if self._radix_owned and self._evictor != evictor:
            raise RuntimeError("Cannot replace the evictor of a populated page pool")
        self._evictor = evictor
        self._pin_change = pin_change
        self._evictable_count = evictable_count

    @property
    def num_free_pages(self) -> int:
        return len(self._free_pages)

    @property
    def num_reclaimable_pages(self) -> int:
        """Free now, plus idle subtrees that leaf eviction can actually free."""
        return self.num_free_pages + (self._evictable_count() if self._evictable_count else 0)

    @property
    def num_radix_pages(self) -> int:
        return len(self._radix_owned)

    @property
    def num_active_pages(self) -> int:
        return sum(1 for rc in self.refcounts if rc > 0)

    @property
    def allow_grow(self) -> bool:
        return self._allow_grow

    @property
    def max_pages_cap(self) -> int | None:
        return self._max_pages_cap

    @property
    def expandable_pages(self) -> int:
        if not self._allow_grow:
            return 0
        if self._max_pages_cap is None:
            return 1 << 30
        return max(0, self._max_pages_cap - self.total_pages)

    @property
    def effective_total_pages(self) -> int:
        return self.total_pages + self.expandable_pages

    def grow(self, min_additional: int) -> None:
        """Grow pool capacity on demand (only when `allow_grow=True`) visit-by-visit and refresh attached caches."""
        if not self._allow_grow:
            raise RuntimeError("SharedTQPagePool growth is disabled (allow_grow=False)")
        if min_additional <= 0:
            return
        old_total = self.total_pages
        min_target = old_total + min_additional
        if self._max_pages_cap is not None and min_target > self._max_pages_cap:
            raise RuntimeError(
                f"SharedTQPagePool growth ({min_target}) exceeds cap {self._max_pages_cap}"
            )
        target = max(min_target, old_total * 2)
        if self._max_pages_cap is not None:
            target = min(target, self._max_pages_cap)
        hkv, hd = self.config.key_value_heads, self.config.head_size

        if self.device.type == "cuda":
            from .native_backend import enforce_vram_budget

            if self.kv_mode == "tq":
                per_visit_per_page = hkv * self.page_size * (K4V3_WORDS + 1) * 4
            else:
                per_visit_per_page = hkv * self.page_size * hd * 2 * 2

            # Visit-by-visit replacement holds at most one old visit alongside all new visits
            # (~1.125x peak vs 2.0x all-at-once). Account for each visit's actual current capacity
            # so retries after a partial mid-loop OOM measure exact remaining incremental VRAM.
            candidates: list[int] = [target]
            if target > min_target:
                half_step = max(min_target, old_total + max(min_additional, (target - old_total) // 2))
                for cand in (half_step, min(target, min_target + 64), min_target):
                    if cand < candidates[-1] and cand >= min_target:
                        candidates.append(cand)
            chosen: int | None = None
            last_err: RuntimeError | None = None
            emptied = False
            for cand in candidates:
                running_delta = 0
                peak_add = 0
                for v_idx in self.global_visits:
                    cur_cap = min(int(self.k_pages[v_idx].shape[0]), int(self.v_pages[v_idx].shape[0]))
                    if cur_cap >= cand:
                        continue
                    peak_add = max(peak_add, running_delta + cand * per_visit_per_page)
                    running_delta += (cand - cur_cap) * per_visit_per_page
                peak_add = max(peak_add, running_delta)
                label = f"SharedTQPagePool.grow({self.kv_mode}, {old_total}->{cand})"
                try:
                    enforce_vram_budget(self.device, peak_add, label)
                    chosen = cand
                    break
                except RuntimeError as exc:
                    last_err = exc
                    if not emptied:
                        with torch.cuda.device(self.device):
                            torch.cuda.empty_cache()
                        emptied = True
                        try:
                            enforce_vram_budget(self.device, peak_add, label)
                            chosen = cand
                            break
                        except RuntimeError as exc2:
                            last_err = exc2
            if chosen is None:
                assert last_err is not None
                raise last_err
            target = chosen

        attached = []
        for obj in list(self._attached_caches):
            visits = getattr(obj, "visits", None)
            if visits is None:
                visits = getattr(obj, "_visits", None)
            if visits is not None:
                attached.append(visits)

        replaced_any = False
        try:
            for v_idx in self.global_visits:
                old_k = self.k_pages[v_idx]
                old_v = self.v_pages[v_idx]
                if int(old_k.shape[0]) >= target and int(old_v.shape[0]) >= target:
                    # Visit was already expanded during a previously interrupted grow(): reuse and zero tail.
                    old_k[old_total:target].zero_()
                    old_v[old_total:target].zero_()
                    continue
                if self.kv_mode == "tq":
                    kp = torch.zeros((target, hkv, self.page_size, K4V3_WORDS), dtype=torch.int32, device=self.device)
                    vp = torch.zeros((target, hkv, self.page_size), dtype=torch.int32, device=self.device)
                else:
                    kp = torch.zeros((target, hkv, self.page_size, hd), dtype=torch.bfloat16, device=self.device)
                    vp = torch.zeros((target, hkv, self.page_size, hd), dtype=torch.bfloat16, device=self.device)
                kp[:old_total].copy_(old_k[:old_total])
                vp[:old_total].copy_(old_v[:old_total])
                self.k_pages[v_idx] = kp
                self.v_pages[v_idx] = vp
                for visits in attached:
                    visits[v_idx].k_pages = kp
                    visits[v_idx].v_pages = vp
                replaced_any = True
                # Drop references to old slabs immediately so the allocator can reuse VRAM on the next visit.
                del old_k, old_v
        finally:
            if replaced_any:
                self.pool_generation += 1
                self.pool_vram_bytes = sum(
                    self.k_pages[v].nbytes + self.v_pages[v].nbytes for v in self.global_visits
                )

        self.total_pages = target
        self.pool_vram_bytes = sum(
            self.k_pages[v].nbytes + self.v_pages[v].nbytes for v in self.global_visits
        )
        added = target - old_total
        self.refcounts.extend([0] * added)
        self._generations.extend([0] * added)
        self._match_refs.extend([0] * added)
        # Put newly added pages at the bottom of LIFO so hot recycled pages stay preferred.
        self._free_pages = list(range(target - 1, old_total - 1, -1)) + self._free_pages

    def _ensure_free(self, needed: int) -> None:
        shortfall = needed - len(self._free_pages)
        if shortfall > 0 and self._evictor is not None:
            self._evictor(shortfall)
            shortfall = needed - len(self._free_pages)
        if shortfall > 0 and self._allow_grow:
            self.grow(shortfall)
        if len(self._free_pages) < needed:
            raise RuntimeError(
                f"SharedTQPagePool exhausted: need {needed} pages, only {len(self._free_pages)} free "
                f"(total={self.total_pages}, active={self.num_active_pages}, radix={len(self._radix_owned)})"
            )

    def alloc_page(self) -> int:
        """Allocate one physical page with refcount=1."""
        self._ensure_free(1)
        pid = self._free_pages.pop()
        self.refcounts[pid] = 1
        self._generations[pid] += 1
        return pid

    def alloc_pages(self, count: int) -> list[int]:
        """Atomically allocate `count` physical pages (all or none)."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if count == 0:
            return []
        self._ensure_free(count)
        out = [self._free_pages.pop() for _ in range(count)]
        for pid in out:
            self.refcounts[pid] = 1
            self._generations[pid] += 1
        return out

    def _check_page_id(self, page_id: int) -> None:
        if type(page_id) is not int or not 0 <= page_id < self.total_pages:
            raise IndexError(f"Invalid page_id={page_id}")

    def _check_retain(self, page_id: int) -> None:
        self._check_page_id(page_id)
        if self.refcounts[page_id] == 0 and page_id not in self._radix_owned:
            raise RuntimeError(f"Cannot retain unowned free page {page_id}")

    def _retain(self, page_id: int) -> None:
        self.refcounts[page_id] += 1
        if self.refcounts[page_id] == 1 and self._pin_change is not None:
            self._pin_change(page_id, True)

    def retain(self, page_id: int) -> None:
        self._check_retain(page_id)
        self._retain(page_id)

    def retain_many(self, page_ids: list[int]) -> None:
        # Validate the entire row before changing any references or eviction state.
        for pid in page_ids:
            self._check_retain(pid)
        for pid in page_ids:
            self._retain(pid)

    def _retain_match(self, page_ids: list[int]) -> None:
        self.retain_many(page_ids)
        for pid in page_ids:
            self._match_refs[pid] += 1

    def _transfer_match(self, page_ids: list[int]) -> None:
        for pid in page_ids:
            self._match_refs[pid] -= 1

    def _stream_refs(self, page_id: int) -> int:
        return self.refcounts[page_id] - self._match_refs[page_id]

    def release(self, page_id: int) -> None:
        self._check_page_id(page_id)
        if self._stream_refs(page_id) <= 0:
            raise RuntimeError(f"Double-release of page {page_id}")
        self.refcounts[page_id] -= 1
        if self.refcounts[page_id] == 0:
            if page_id not in self._radix_owned:
                self._free_pages.append(page_id)
            elif self._pin_change is not None:
                self._pin_change(page_id, False)

    def release_many(self, page_ids: list[int]) -> None:
        for pid, count in Counter(page_ids).items():
            self._check_page_id(pid)
            if self._stream_refs(pid) < count:
                raise RuntimeError(f"Double-release of page {pid}")
        for pid in page_ids:
            self.release(pid)

    def mark_radix_owned(self, page_id: int) -> None:
        """Adopt an active page into exactly one radix node."""
        self._check_page_id(page_id)
        if not self.refcounts[page_id] or page_id in self._radix_owned:
            raise RuntimeError(f"Cannot adopt free or already radix-owned page {page_id}")
        self._radix_owned.add(page_id)

    def release_radix_page(self, page_id: int) -> None:
        """Detach a page from the radix tree; free it only if no stream holds it."""
        self._check_page_id(page_id)
        if page_id not in self._radix_owned:
            raise RuntimeError(f"Page {page_id} is not radix-owned")
        self._radix_owned.remove(page_id)
        if self.refcounts[page_id] == 0:
            self._free_pages.append(page_id)

    def is_shared(self, page_id: int) -> bool:
        """True if mutating `page_id` would affect another stream or a published radix block."""
        return self.refcounts[page_id] > 1 or page_id in self._radix_owned

    def copy_page_contents(self, src_pid: int, dst_pid: int) -> None:
        """Copy all global visits' KV data from `src_pid` to `dst_pid`."""
        if src_pid == dst_pid:
            return
        for v_idx in self.global_visits:
            self.k_pages[v_idx][dst_pid].copy_(self.k_pages[v_idx][src_pid])
            self.v_pages[v_idx][dst_pid].copy_(self.v_pages[v_idx][src_pid])

    def copy_on_write(self, page_id: int) -> int:
        """Return an exclusively writable physical page with identical contents (zero-copy if already unique)."""
        self._check_page_id(page_id)
        if not self._stream_refs(page_id):
            raise RuntimeError(f"No active reference to page {page_id}")
        if not self.is_shared(page_id):
            return page_id
        new_pid = self.alloc_page()
        try:
            self.copy_page_contents(page_id, new_pid)
        except BaseException:
            self.release(new_pid)
            raise
        self.release(page_id)
        return new_pid

    def allocate_stream_view(
        self,
        *,
        max_seq_len: int,
        num_streams: int = 1,
        initial_pages: list[list[int]] | None = None,
        reserve_tokens: int = 0,
        sliding_kv_mode: str | None = None,
    ) -> Box12KVCache:
        """Create a `Box12KVCache` whose global visits point directly at this pool's page tensors.

        Pages in `initial_pages[s]` are retained (refcount incremented) and mapped into
        `cache.page_table[s]`. Additional private pages are allocated up to `reserve_tokens`
        so callers never waste global pool capacity on unused max_seq_len tail pages.
        """
        if self.kv_mode != "tq":
            raise ValueError("SharedTQPagePool.allocate_stream_view native zero-copy requires kv_mode='tq'")
        cache = Box12KVCache(
            self.config,
            max_seq_len=max_seq_len,
            kv_mode=self.kv_mode,
            sliding_kv_mode=self.sliding_kv_mode if sliding_kv_mode is None else sliding_kv_mode,
            page_size=self.page_size,
            device=self.device,
            num_streams=num_streams,
            _page_pool=self,
        )
        try:
            for s in range(num_streams):
                init = list(initial_pages[s]) if initial_pages is not None and s < len(initial_pages) else []
                if len(init) > cache.max_pages:
                    raise ValueError(f"Stream {s} initial_pages ({len(init)}) > max_pages ({cache.max_pages})")
                if init:
                    self.retain_many(init)
                    cache._pool_pages[s].extend(init)
                    cache.page_table[s, : len(init)].copy_(
                        torch.tensor(init, dtype=torch.int32, device=self.device)
                    )
                if reserve_tokens > 0:
                    cache.ensure_stream_pages(s, reserve_tokens)
        except Exception:
            self.release_stream(cache)
            raise
        return cache

    def release_stream(self, cache: Box12KVCache, stream_idx: int | None = None) -> None:
        """Release all physical pages held by `cache` (or one stream index) back to the pool."""
        if cache._page_pool is not self:
            raise ValueError("Cache is not backed by this SharedTQPagePool")
        indices = range(cache.num_streams) if stream_idx is None else (stream_idx,)
        for s in indices:
            held = cache._pool_pages[s]
            if held:
                self.release_many(held)
                held.clear()
            cache.page_table[s].fill_(-1)
            cache.lengths[s] = 0

    def stats(self) -> dict[str, int]:
        return {
            "total_pages": self.total_pages,
            "free_pages": self.num_free_pages,
            "reclaimable_pages": self.num_reclaimable_pages,
            "active_pages": self.num_active_pages,
            "radix_pages": self.num_radix_pages,
            "page_size": self.page_size,
            "pool_vram_bytes": self.pool_vram_bytes,
        }


class Box12KVCache:
    """Hybrid KV + conv cache. S=1 retains the original prefill and rollback layout."""

    def __init__(
        self,
        config: Inkling2Config,
        *,
        max_seq_len: int = 8192,
        kv_mode: str = "tq",
        sliding_kv_mode: str | None = None,
        page_size: int = TQ_DEFAULT_PAGE_SIZE,
        device: str | torch.device = "cuda",
        num_streams: int = 1,
        _shared_pages: int = 0,
        _page_pool: SharedTQPagePool | None = None,
    ) -> None:
        if kv_mode not in ("tq", "bf16"):
            raise ValueError(f"Unsupported kv_mode={kv_mode}")
        if sliding_kv_mode is None:
            sliding_kv_mode = _page_pool.sliding_kv_mode if _page_pool is not None else "bf16"
        if sliding_kv_mode not in ("bf16", "int8"):
            raise ValueError(f"Unsupported sliding_kv_mode={sliding_kv_mode}")
        if page_size < PREFIX_KEEP or (page_size & (page_size - 1)) != 0:
            raise ValueError(f"page_size must be a power of 2 >= {PREFIX_KEEP}, got {page_size}")
        self.config = config
        self.max_seq_len = int(max_seq_len)
        self.kv_mode = kv_mode
        self.sliding_kv_mode = sliding_kv_mode
        self.page_size = int(page_size)
        self.active_passes: int | None = None
        self.device = torch.device(device)
        if num_streams < 1 or self.max_seq_len < 1:
            raise ValueError("num_streams and max_seq_len must be positive")
        self.num_streams = num_streams
        self.lengths: list[int] = [0] * num_streams
        self.max_pages = (self.max_seq_len + self.page_size - 1) // self.page_size
        self.shared_pages = _shared_pages
        self._page_pool: SharedTQPagePool | None = _page_pool
        self._pool_pages: list[list[int]] = [[] for _ in range(num_streams)]
        private = self.max_pages - _shared_pages
        pool_pages = _shared_pages + num_streams * private
        # No wrap is possible if the cache ends before the window fills.
        self.ring_cap = ring_cap = min(self.max_seq_len, config.sliding_window + ROLLBACK_SLOTS)
        hkv, hd = config.key_value_heads, config.head_size
        taps_m1 = config.key_value_convolution_taps - 1
        order = config.visit_order()
        if self.device.type == "cuda":
            # Check while the prefill cache is still live. Count packed codes AND scales.
            from .native_backend import enforce_vram_budget

            global_count = len(config.global_visit_indices())
            sliding_count = len(order) - global_count
            conv = len(order) * num_streams * taps_m1 * 2 * (hkv * hd + config.hidden_size) * 4
            ring_elem_bytes = (hd * 2 + 4) if self.sliding_kv_mode == "int8" else (hd * 4)
            rings = sliding_count * num_streams * ring_cap * hkv * ring_elem_bytes
            if _page_pool is not None:
                # Pool owns k_pages/v_pages; this cache only adds pk_rot + sliding + conv + page_table.
                per_global = num_streams * PREFIX_KEEP * hkv * hd * 4
            elif kv_mode == "tq":
                per_global = (pool_pages * self.page_size * hkv * (K4V3_WORDS + 1) * 4
                              + num_streams * PREFIX_KEEP * hkv * hd * 4)
            else:
                per_global = num_streams * self.max_seq_len * hkv * hd * 4
            projected = conv + rings + global_count * per_global + num_streams * self.max_pages * 4
            # A previous fork may be free but still reserved by PyTorch. Only
            # release idle segments on pressure, not on every rollout.
            label = f"Box12KVCache({kv_mode}, S={num_streams})"
            try:
                enforce_vram_budget(self.device, projected, label)
            except RuntimeError:
                with torch.cuda.device(self.device):
                    torch.cuda.empty_cache()
                enforce_vram_budget(self.device, projected, label)

        # Complete prompt pages have one physical id. The rest of each row is
        # a disjoint contiguous interval, including any partially filled tail.
        self.page_table = torch.empty((num_streams, self.max_pages), dtype=torch.int32, device=self.device)
        if _page_pool is not None:
            self.page_table.fill_(-1)
        else:
            if _shared_pages:
                self.page_table[:, :_shared_pages].copy_(
                    torch.arange(_shared_pages, device=self.device, dtype=torch.int32)
                )
            if private:
                ids = torch.arange(_shared_pages, pool_pages, device=self.device, dtype=torch.int32)
                self.page_table[:, _shared_pages:].copy_(ids.view(num_streams, private))
        leading = (num_streams,) if num_streams > 1 else ()
        self.visits: list[VisitKVState] = []
        v_bytes = self.page_table.nbytes

        for v_idx, (layer_idx, _pass_idx) in enumerate(order):
            is_sl = config.is_sliding(layer_idx)
            vs = VisitKVState(
                visit_idx=v_idx,
                layer_idx=layer_idx,
                is_sliding=is_sl,
                kv_mode=kv_mode,
                sliding_kv_mode=self.sliding_kv_mode,
            )
            if is_sl:
                if self.sliding_kv_mode == "int8":
                    vs.k_i8 = torch.empty((*leading, ring_cap, hkv, hd), dtype=torch.int8, device=self.device)
                    vs.v_i8 = torch.empty((*leading, ring_cap, hkv, hd), dtype=torch.int8, device=self.device)
                    vs.kv_scales = torch.zeros((*leading, ring_cap, hkv), dtype=torch.int32, device=self.device)
                    v_bytes += vs.k_i8.nbytes + vs.v_i8.nbytes + vs.kv_scales.nbytes
                else:
                    vs.k_bf16 = torch.empty((*leading, ring_cap, hkv, hd), dtype=torch.bfloat16, device=self.device)
                    vs.v_bf16 = torch.empty((*leading, ring_cap, hkv, hd), dtype=torch.bfloat16, device=self.device)
                    v_bytes += vs.k_bf16.nbytes + vs.v_bf16.nbytes
            elif kv_mode == "tq":
                if _page_pool is not None:
                    vs.k_pages = _page_pool.k_pages[v_idx]
                    vs.v_pages = _page_pool.v_pages[v_idx]
                else:
                    vs.k_pages = torch.zeros((pool_pages, hkv, self.page_size, K4V3_WORDS), dtype=torch.int32, device=self.device)
                    vs.v_pages = torch.zeros((pool_pages, hkv, self.page_size), dtype=torch.int32, device=self.device)
                    v_bytes += vs.k_pages.nbytes + vs.v_pages.nbytes
                vs.pk_k_rot = torch.zeros((num_streams, PREFIX_KEEP, hkv, hd), dtype=torch.bfloat16, device=self.device)
                vs.pk_v_rot = torch.zeros((num_streams, PREFIX_KEEP, hkv, hd), dtype=torch.bfloat16, device=self.device)
                v_bytes += vs.pk_k_rot.nbytes + vs.pk_v_rot.nbytes
            else:
                vs.k_bf16 = torch.empty((*leading, self.max_seq_len, hkv, hd), dtype=torch.bfloat16, device=self.device)
                vs.v_bf16 = torch.empty((*leading, self.max_seq_len, hkv, hd), dtype=torch.bfloat16, device=self.device)
                v_bytes += vs.k_bf16.nbytes + vs.v_bf16.nbytes
            # Preallocate fixed-address 3-tap conv histories for NVIDIA CUDA Graph capture.
            vs.conv = {
                "keys": torch.zeros((*leading, taps_m1, hkv * hd), dtype=torch.float32, device=self.device),
                "values": torch.zeros((*leading, taps_m1, hkv * hd), dtype=torch.float32, device=self.device),
                "attention_output": torch.zeros((*leading, taps_m1, config.hidden_size), dtype=torch.float32, device=self.device),
                "expert_output": torch.zeros((*leading, taps_m1, config.hidden_size), dtype=torch.float32, device=self.device),
            }
            v_bytes += sum(t.nbytes for t in vs.conv.values())
            self.visits.append(vs)

        self.kv_vram_bytes: int = v_bytes
        if _page_pool is not None:
            _page_pool._attached_caches.add(self)

    @property
    def is_pooled(self) -> bool:
        return self._page_pool is not None

    def stream_page_ids(self, stream_idx: int = 0) -> list[int]:
        """Return physical page IDs currently mapped for `stream_idx`."""
        if self._page_pool is not None:
            return list(self._pool_pages[stream_idx])
        n_pages = (self.lengths[stream_idx] + self.page_size - 1) // self.page_size
        return self.page_table[stream_idx, :n_pages].tolist()

    def ensure_stream_pages(self, stream_idx: int, target_tokens: int, *, write_start: int | None = None) -> None:
        """Ensure logical pages covering `target_tokens` are allocated and writable (CoW on shared tail)."""
        if self._page_pool is None:
            return
        if not 0 <= stream_idx < self.num_streams:
            raise IndexError(f"Invalid stream_idx={stream_idx}")
        if write_start is not None and write_start < 0:
            raise ValueError(f"Invalid write_start={write_start}")
        if target_tokens < 0 or target_tokens > self.max_seq_len:
            raise ValueError(f"target_tokens={target_tokens} outside [0, {self.max_seq_len}]")
        needed_pages = (target_tokens + self.page_size - 1) // self.page_size
        held = self._pool_pages[stream_idx]
        # Perform CoW on any existing page that will be written to if it is shared/radix-owned.
        if write_start is not None and write_start < target_tokens:
            first_write_page = write_start // self.page_size
            for lp in range(first_write_page, min(len(held), needed_pages)):
                old_pid = held[lp]
                if self._page_pool.is_shared(old_pid):
                    new_pid = self._page_pool.copy_on_write(old_pid)
                    held[lp] = new_pid
                    self.page_table[stream_idx, lp] = new_pid
        if needed_pages > len(held):
            extra = self._page_pool.alloc_pages(needed_pages - len(held))
            start_lp = len(held)
            held.extend(extra)
            self.page_table[stream_idx, start_lp:needed_pages].copy_(
                torch.tensor(extra, dtype=torch.int32, device=self.device)
            )

    @property
    def length(self) -> int:
        if self.num_streams != 1:
            raise ValueError("Use lengths for multi-stream caches")
        return self.lengths[0]

    @length.setter
    def length(self, value: int) -> None:
        if self.num_streams != 1:
            raise ValueError("Use lengths for multi-stream caches")
        self.lengths[0] = value

    @classmethod
    def fork_from_prefill(
        cls,
        prefill_cache: Box12KVCache,
        num_streams: int,
        *,
        max_seq_len: int | None = None,
        page_pool: SharedTQPagePool | None = None,
    ) -> Box12KVCache:
        """Broadcast one prefill across `num_streams`.

        Uses lazy demand-paged `SharedTQPagePool` storage when `page_pool` is supplied or when an
        eager unpooled TQ allocation would exceed `LAZY_TQ_EAGER_BYTES` (e.g. uncapped 1M context).
        """
        src = prefill_cache
        length = src.length
        capacity = src.max_seq_len if max_seq_len is None else max_seq_len
        if capacity < length:
            raise ValueError("Fork capacity is shorter than the prefill")
        full, tail = divmod(length, src.page_size)
        shared = full if src.kv_mode == "tq" and num_streams > 1 else 0
        if src.kv_mode == "tq" and page_pool is None:
            max_pages = (capacity + src.page_size - 1) // src.page_size
            eager_pages = shared + num_streams * (max_pages - shared)
            eager_bytes = eager_pages * src.page_size * tq_global_bytes_per_token(src.config, "tq")
            if eager_bytes > LAZY_TQ_EAGER_BYTES:
                src_pool = src._page_pool
                can_reuse = False
                if src_pool is not None and src_pool._allow_grow:
                    if src_pool._max_pages_cap is None:
                        can_reuse = True
                    else:
                        # Account separately for actual fork-time occupancy (including any pre-reserved
                        # surplus pages on `src` and all other pinned pages) and decode-time peak after
                        # `src.reset()` (counting only non-shared pages exclusively held by `src`).
                        pinned_now = src_pool.total_pages - src_pool.num_reclaimable_pages
                        fork_peak_occupied = pinned_now + (num_streams if tail else 0)
                        future_decode_allocs = num_streams * max(0, max_pages - (full + (1 if tail else 0)))
                        src_pages = src._pool_pages[0]
                        shared_set = set(src_pages[:full])
                        src_non_shared = Counter(pid for pid in src_pages[full:] if pid not in shared_set)
                        reclaimable_on_src_reset = sum(
                            1
                            for pid, cnt in src_non_shared.items()
                            if src_pool.refcounts[pid] == cnt
                            and src_pool._match_refs[pid] == 0
                            and pid not in src_pool._radix_owned
                        )
                        decode_peak_after_src_reset = (
                            fork_peak_occupied - reclaimable_on_src_reset + future_decode_allocs
                        )
                        required_cap = max(fork_peak_occupied, decode_peak_after_src_reset)
                        can_reuse = src_pool._max_pages_cap >= required_cap
                if can_reuse:
                    page_pool = src_pool
                else:
                    page_pool = make_lazy_tq_pool(
                        src.config,
                        num_streams=num_streams,
                        prompt_len=length,
                        max_seq_len=capacity,
                        sliding_kv_mode=src.sliding_kv_mode,
                        page_size=src.page_size,
                        device=src.device,
                    )

        if page_pool is not None:
            if src.kv_mode != "tq" or page_pool.kv_mode != "tq":
                raise ValueError(
                    f"fork_from_prefill with page_pool requires kv_mode='tq', got src={src.kv_mode!r}, pool={page_pool.kv_mode!r}"
                )
            if page_pool.page_size != src.page_size:
                raise ValueError(f"page_pool.page_size ({page_pool.page_size}) != prefill page_size ({src.page_size})")
            if page_pool.device != src.device:
                raise ValueError(f"page_pool.device ({page_pool.device}) != prefill device ({src.device})")
            if page_pool.sliding_kv_mode != src.sliding_kv_mode:
                raise ValueError(
                    f"page_pool.sliding_kv_mode ({page_pool.sliding_kv_mode!r}) != prefill sliding_kv_mode ({src.sliding_kv_mode!r})"
                )
            if (
                page_pool.global_visits != list(src.config.global_visit_indices())
                or page_pool.config.key_value_heads != src.config.key_value_heads
                or page_pool.config.head_size != src.config.head_size
            ):
                raise ValueError("page_pool config (global visits / KV heads / head size) does not match prefill cache")

        if page_pool is not None and src.kv_mode == "tq":
            dst = cls(
                src.config,
                max_seq_len=capacity,
                kv_mode="tq",
                sliding_kv_mode=src.sliding_kv_mode,
                device=src.device,
                page_size=src.page_size,
                num_streams=num_streams,
                _page_pool=page_pool,
            )
            try:
                dst.lengths[:] = [length] * num_streams
                dst.active_passes = src.active_passes
                src_pids = src.page_table[0, : full + (1 if tail else 0)].tolist()
                shared_pids: list[int] = []
                if full:
                    if src._page_pool is page_pool:
                        shared_pids = list(src_pids[:full])
                        for s in range(num_streams):
                            page_pool.retain_many(shared_pids)
                            dst._pool_pages[s].extend(shared_pids)
                    else:
                        shared_pids = page_pool.alloc_pages(full)
                        for s in range(num_streams):
                            if s > 0:
                                page_pool.retain_many(shared_pids)
                            dst._pool_pages[s].extend(shared_pids)
                    shared_t = torch.tensor(shared_pids, dtype=torch.int32, device=src.device)
                    dst.page_table[:, :full].copy_(shared_t.unsqueeze(0).expand(num_streams, full))
                tail_pids: list[int] = []
                if tail:
                    tail_pids = page_pool.alloc_pages(num_streams)
                    for s, tpid in enumerate(tail_pids):
                        dst._pool_pages[s].append(tpid)
                        dst.page_table[s, full] = tpid
                for old, new in zip(src.visits, dst.visits):
                    for name, hist in old.conv.items():
                        new.conv[name].copy_(hist)
                    if old.k_i8 is not None:
                        n = min(length, src.ring_cap)
                        new.k_i8[..., :n, :, :].copy_(old.k_i8[:n])
                        new.v_i8[..., :n, :, :].copy_(old.v_i8[:n])
                        new.kv_scales[..., :n, :].copy_(old.kv_scales[:n])
                    elif old.k_bf16 is not None:
                        n = min(length, src.ring_cap) if old.is_sliding else length
                        new.k_bf16[..., :n, :, :].copy_(old.k_bf16[:n])
                        new.v_bf16[..., :n, :, :].copy_(old.v_bf16[:n])
                    else:
                        new.pk_k_rot.copy_(old.pk_k_rot)
                        new.pk_v_rot.copy_(old.pk_v_rot)
                        if full and src._page_pool is not page_pool:
                            for before, after in ((old.k_pages, new.k_pages), (old.v_pages, new.v_pages)):
                                for lp in range(full):
                                    after[shared_pids[lp]].copy_(before[src_pids[lp]])
                        if tail:
                            for before, after in ((old.k_pages, new.k_pages), (old.v_pages, new.v_pages)):
                                for tpid in tail_pids:
                                    after[tpid].copy_(before[src_pids[full]])
            except Exception:
                page_pool.release_stream(dst)
                raise
            return dst

        dst = cls(src.config, max_seq_len=capacity, kv_mode=src.kv_mode, sliding_kv_mode=src.sliding_kv_mode,
                  device=src.device, page_size=src.page_size, num_streams=num_streams, _shared_pages=shared)
        dst.lengths[:] = [length] * num_streams
        dst.active_passes = src.active_passes
        for old, new in zip(src.visits, dst.visits):
            for name, hist in old.conv.items():
                new.conv[name].copy_(hist)
            if old.k_i8 is not None:
                n = min(length, src.ring_cap)
                new.k_i8[..., :n, :, :].copy_(old.k_i8[:n])
                new.v_i8[..., :n, :, :].copy_(old.v_i8[:n])
                new.kv_scales[..., :n, :].copy_(old.kv_scales[:n])
            elif old.k_bf16 is not None:
                # Copy the valid ring slots in physical order, including after wrap.
                n = min(length, src.ring_cap) if old.is_sliding else length
                new.k_bf16[..., :n, :, :].copy_(old.k_bf16[:n])
                new.v_bf16[..., :n, :, :].copy_(old.v_bf16[:n])
            else:
                new.pk_k_rot.copy_(old.pk_k_rot)
                new.pk_v_rot.copy_(old.pk_v_rot)
                src_pids = src.page_table[0, : full + (1 if tail else 0)].tolist()
                for before, after in ((old.k_pages, new.k_pages), (old.v_pages, new.v_pages)):
                    for lp in range(full):
                        after[lp].copy_(before[src_pids[lp]])
                    if tail:
                        # The first private page in each row gets its own copy.
                        stride = dst.max_pages - full
                        after[full::stride].copy_(before[src_pids[full]])
        return dst

    def append_kv(
        self,
        visit_idx: int,
        k: torch.Tensor,          # [N, Hkv, 128] bf16
        v: torch.Tensor,          # [N, Hkv, 128] bf16
        start_pos: int,
        layer_signs: torch.Tensor | None = None,
    ) -> None:
        """Write `[N, Hkv, 128]` K/V into sliding ring or paged global KV at `[start_pos, start_pos+N)`."""
        if self.num_streams != 1:
            raise ValueError("Use native batch decode with multi-stream caches")
        vs = self.visits[visit_idx]
        n = int(k.shape[0])
        if n == 0:
            return
        if self._page_pool is not None and not vs.is_sliding and vs.kv_mode == "tq":
            self.ensure_stream_pages(0, start_pos + n, write_start=start_pos)
        if vs.is_sliding:
            pos = (torch.arange(start_pos, start_pos + n, device=self.device) % self.ring_cap)
            if vs.sliding_kv_mode == "int8":
                kf = k.to(torch.float32)
                vf = v.to(torch.float32)
                k_sc_h = (kf.abs().amax(dim=-1) / 127.0).to(torch.float16)
                v_sc_h = (vf.abs().amax(dim=-1) / 127.0).to(torch.float16)
                k_sc = k_sc_h.to(torch.float32).unsqueeze(-1)
                v_sc = v_sc_h.to(torch.float32).unsqueeze(-1)
                k_inv = torch.where(k_sc > 0, 1.0 / k_sc, torch.zeros_like(k_sc))
                v_inv = torch.where(v_sc > 0, 1.0 / v_sc, torch.zeros_like(v_sc))
                k_q = torch.round((kf * k_inv).clamp(-127.0, 127.0)).to(torch.int8)
                v_q = torch.round((vf * v_inv).clamp(-127.0, 127.0)).to(torch.int8)
                packed = torch.stack((k_sc_h, v_sc_h), dim=-1).contiguous().view(torch.int32).squeeze(-1)
                vs.k_i8.index_copy_(0, pos, k_q)
                vs.v_i8.index_copy_(0, pos, v_q)
                vs.kv_scales.index_copy_(0, pos, packed)
            else:
                vs.k_bf16.index_copy_(0, pos, k.to(torch.bfloat16))
                vs.v_bf16.index_copy_(0, pos, v.to(torch.bfloat16))
        elif vs.kv_mode == "tq":
            assert layer_signs is not None
            pos = torch.arange(start_pos, start_pos + n, dtype=torch.int32, device=self.device)
            page_ids = self.page_table[0].index_select(0, pos // self.page_size)
            page_offs = pos % self.page_size
            tq_store_kv_paged(k, v, page_ids, page_offs, layer_signs, vs.k_pages, vs.v_pages)
            # Save exact rotated BF16 prefix for positions < PREFIX_KEEP (8)
            if start_pos < PREFIX_KEEP:
                end_pk = min(start_pos + n, PREFIX_KEEP)
                cnt = end_pk - start_pos
                vs.pk_k_rot[0, start_pos:end_pk].copy_(rht_forward_ref(k[:cnt], layer_signs).to(torch.bfloat16))
                vs.pk_v_rot[0, start_pos:end_pk].copy_(rht_forward_ref(v[:cnt], layer_signs).to(torch.bfloat16))
        else:
            vs.k_bf16[start_pos : start_pos + n].copy_(k.to(torch.bfloat16))
            vs.v_bf16[start_pos : start_pos + n].copy_(v.to(torch.bfloat16))

    def check_capacity(self, start_pos: int, n_tokens: int) -> None:
        if start_pos < 0 or n_tokens < 0:
            raise ValueError(f"Negative start_pos={start_pos} or n_tokens={n_tokens}")
        if start_pos + n_tokens > self.max_seq_len:
            raise ValueError(f"KV capacity exceeded: {start_pos} + {n_tokens} > max_seq_len={self.max_seq_len}")
        if n_tokens > (ROLLBACK_SLOTS + 1):
            raise ValueError(f"Batch width {n_tokens} exceeds safe sliding chunk {ROLLBACK_SLOTS + 1}")

    def get_sliding_kv(self, visit_idx: int, start_pos: int, end_pos: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        if self.num_streams != 1:
            raise ValueError("Use native batch decode with multi-stream caches")
        vs = self.visits[visit_idx]
        w = self.config.sliding_window
        first_pos = max(0, start_pos - w + 1)
        if end_pos <= first_pos:
            if vs.sliding_kv_mode == "int8":
                empty = torch.empty((0, vs.k_i8.shape[1], vs.k_i8.shape[2]), dtype=torch.bfloat16, device=self.device)
                return empty, empty, first_pos
            return vs.k_bf16[:0], vs.v_bf16[:0], first_pos
        if (end_pos - first_pos) > self.ring_cap:
            raise RuntimeError(f"Sliding union {end_pos - first_pos} exceeds ring_cap={self.ring_cap}")
        idx = torch.arange(first_pos, end_pos, device=self.device) % self.ring_cap
        if vs.sliding_kv_mode == "int8":
            sc = vs.kv_scales.index_select(0, idx).unsqueeze(-1).view(torch.float16).to(torch.float32)
            k_out = (vs.k_i8.index_select(0, idx).to(torch.float32) * sc[..., 0:1]).to(torch.bfloat16)
            v_out = (vs.v_i8.index_select(0, idx).to(torch.float32) * sc[..., 1:2]).to(torch.bfloat16)
            return k_out, v_out, first_pos
        return vs.k_bf16.index_select(0, idx), vs.v_bf16.index_select(0, idx), first_pos

    def snapshot_visits(self, visit_indices: range | list[int]) -> ConvHistorySnapshot:
        snap = [{k: t.clone() for k, t in self.visits[v].conv.items()} for v in visit_indices]
        return ConvHistorySnapshot(length=self.length, conv=snap)

    def restore_visits(self, visit_indices: range | list[int], snap: ConvHistorySnapshot) -> None:
        for v, saved in zip(visit_indices, snap.conv):
            for k, t in saved.items():
                self.visits[v].conv[k].copy_(t)
        self.length = snap.length

    def reset(self) -> None:
        """Reset sequence position and zero conv/prefix states in place without reallocating VRAM."""
        if self.shared_pages:
            raise ValueError("Cannot reset into shared prompt pages; fork a new cache")
        if self._page_pool is not None:
            self._page_pool.release_stream(self)
        self.lengths[:] = [0] * self.num_streams
        self.active_passes = None
        for vs in self.visits:
            for t in vs.conv.values():
                t.zero_()
            if vs.pk_k_rot is not None:
                vs.pk_k_rot.zero_()
            if vs.pk_v_rot is not None:
                vs.pk_v_rot.zero_()

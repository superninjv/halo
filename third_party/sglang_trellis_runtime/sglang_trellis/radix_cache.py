# SPDX-License-Identifier: Apache-2.0
"""Block radix cache for pooled TQ pages and hybrid sliding/conv checkpoints.

The scheduler serializes pool/tree operations. Full pages are immutable once
published. A checkpoint owns the live window, convolution histories, rotated
prefix and any partial page, not references to the source stream's storage.
Callers must use the same numerical policy (namespace) for insertion and lookup.
"""

from __future__ import annotations

import heapq
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass, field, replace
from weakref import ref

import torch

from .kv_cache import Box12KVCache, SharedTQPagePool


@dataclass
class PrefixBoundarySnapshot:
    """Typed views into one packed slab. Sliding slots are in logical order."""

    length: int
    ring_cap: int
    sliding_k: dict[int, torch.Tensor]
    sliding_v: dict[int, torch.Tensor]
    pk_k_rot: dict[int, torch.Tensor]
    pk_v_rot: dict[int, torch.Tensor]
    conv: list[dict[str, torch.Tensor]]
    tail_k_page: dict[int, torch.Tensor] | None = None
    tail_v_page: dict[int, torch.Tensor] | None = None
    sliding_kv_scales: dict[int, torch.Tensor] | None = None
    dspark_kv_k: dict[int, torch.Tensor] | None = None
    dspark_kv_v: dict[int, torch.Tensor] | None = None
    dspark_last_taps: dict[int, torch.Tensor] | None = None
    dspark_kv_caps: tuple[int, ...] | None = None
    sliding_kv_mode: str = "bf16"
    last_used: int = 0
    page_ids: tuple[int, ...] = ()
    generations: tuple[int, ...] = ()
    active_passes: int | None = None
    slab: torch.Tensor | None = field(default=None, repr=False)
    _owner: ref | None = field(default=None, repr=False)
    _ready: torch.cuda.Event | None = field(default=None, repr=False)

    def _target_groups(self):
        yield from self.conv
        if self.tail_k_page is not None:
            yield self.tail_k_page
            yield self.tail_v_page
        if self.sliding_kv_scales is not None:
            yield self.sliding_kv_scales
        yield self.pk_k_rot
        yield self.pk_v_rot
        yield self.sliding_k
        yield self.sliding_v

    def _groups(self):
        # Strictly non-increasing element alignment (4B -> 2B -> 2B/1B) so
        # reinterpreting byte offsets inside the flat uint8 slab needs no padding.
        yield from self.conv
        if self.dspark_last_taps is not None:
            yield self.dspark_last_taps
        if self.tail_k_page is not None:
            yield self.tail_k_page
            yield self.tail_v_page
        if self.sliding_kv_scales is not None:
            yield self.sliding_kv_scales
        yield self.pk_k_rot
        yield self.pk_v_rot
        if self.dspark_kv_k is not None:
            yield self.dspark_kv_k
            yield self.dspark_kv_v
        yield self.sliding_k
        yield self.sliding_v

    def _packed(self, slab: torch.Tensor) -> PrefixBoundarySnapshot:
        # Only the dictionaries are copied. _bind replaces all tensor views.
        snap = replace(self, conv=[group.copy() for group in self.conv],
                       sliding_k=self.sliding_k.copy(), sliding_v=self.sliding_v.copy(),
                       pk_k_rot=self.pk_k_rot.copy(), pk_v_rot=self.pk_v_rot.copy(),
                       tail_k_page=self.tail_k_page and self.tail_k_page.copy(),
                       tail_v_page=self.tail_v_page and self.tail_v_page.copy(),
                       sliding_kv_scales=self.sliding_kv_scales and self.sliding_kv_scales.copy(),
                       dspark_kv_k=self.dspark_kv_k and self.dspark_kv_k.copy(),
                       dspark_kv_v=self.dspark_kv_v and self.dspark_kv_v.copy(),
                       dspark_last_taps=self.dspark_last_taps and self.dspark_last_taps.copy())
        snap._bind(slab)
        return snap

    def _bind(self, slab: torch.Tensor) -> None:
        # Every pair of BF16 groups has equal size. Put FP32 first, so
        # reinterpreting byte offsets needs no padding or alignment copies.
        offset = 0
        for group in self._groups():
            for key, t in group.items():
                group[key] = slab[offset:offset + t.nbytes].view(t.dtype).view(t.shape)
                offset += t.nbytes
        self.slab = slab

    def _wait(self, device: torch.device) -> None:
        if self._ready is not None:
            if device.type == "cuda":
                stream = torch.cuda.current_stream(device)
                stream.wait_event(self._ready)
                if self.slab.is_cuda:
                    self.slab.record_stream(stream)
            else:
                self._ready.synchronize()

    def _record(self, device: torch.device) -> None:
        if device.type == "cuda":
            self._ready = torch.cuda.current_stream(device).record_event()

    def _move(self, dst: torch.device, device: torch.device) -> None:
        self._wait(device)
        slab = _allocate_slab(self.slab.nbytes, dst, device)
        slab.copy_(self.slab, non_blocking=True)
        self._bind(slab)
        self._record(device)


def _allocate_slab(size: int, dst: torch.device, device: torch.device) -> torch.Tensor:
    if dst.type == "cuda":
        from .native_backend import enforce_vram_budget

        enforce_vram_budget(dst, size, "radix snapshot")
    # Pinned CPU slabs on ROCm register unswappable amdkfd userptr mappings that
    # PyTorch's CachingHostAllocator keeps pinned across distinct tail sizes,
    # exhausting 32 GB workstation host RAM during long multi-turn sessions.
    # Keep CPU slabs pageable on HIP while retaining pinned transfers on NVIDIA CUDA.
    is_hip = getattr(torch.version, "hip", None) is not None
    pin = dst.type == "cpu" and device.type == "cuda" and not is_hip
    return torch.empty(size, device=dst, dtype=torch.uint8, pin_memory=pin)


def _mapping(cache: Box12KVCache, stream: int, count: int) -> tuple[int, ...]:
    """Check both the scheduler's ownership list and the native page table."""
    if not 0 <= stream < cache.num_streams:
        raise IndexError(f"Invalid stream_idx={stream}")
    if cache.kv_mode != "tq" or count > cache.max_pages:
        raise ValueError("Expected a compatible TQ page mapping")
    pool = cache._page_pool
    row = cache.page_table[stream, :count]
    if pool is None:
        return tuple(row.tolist())
    if pool.page_size != cache.page_size or cache.config != pool.config:
        raise ValueError("Incompatible pool layout")
    pages = tuple(cache._pool_pages[stream][:count])
    if (len(pages) != count or len(set(pages)) != count
            or any(not 0 <= p < pool.total_pages or pool._stream_refs(p) <= 0 for p in pages)
            or pages != tuple(row.tolist())):
        raise ValueError("Missing, unowned or incompatible page mapping")
    return pages


def _state_views(cache: Box12KVCache, stream: int, length: int, tail_pid: int | None, *, dspark=None):
    """Borrow stream views. Ring entries here describe the shape, not the wrap point."""
    live = min(length, cache.config.sliding_window)
    tail = length % cache.page_size
    sl_mode = getattr(cache, "sliding_kv_mode", "bf16")
    state = PrefixBoundarySnapshot(
        length,
        cache.ring_cap,
        {},
        {},
        {},
        {},
        [],
        {} if tail else None,
        {} if tail else None,
        {} if sl_mode == "int8" else None,
        {} if dspark is not None else None,
        {} if dspark is not None else None,
        {} if dspark is not None else None,
        tuple(int(c) for c in dspark.kv_cap) if dspark is not None else None,
        sliding_kv_mode=sl_mode,
    )

    def local(t):
        return t[stream] if cache.num_streams > 1 else t

    for vs in cache.visits:
        idx = vs.visit_idx
        state.conv.append({name: local(t) for name, t in vs.conv.items()})
        if vs.is_sliding:
            if sl_mode == "int8":
                state.sliding_k[idx] = local(vs.k_i8)[:live]
                state.sliding_v[idx] = local(vs.v_i8)[:live]
                state.sliding_kv_scales[idx] = local(vs.kv_scales)[:live]
            else:
                state.sliding_k[idx] = local(vs.k_bf16)[:live]
                state.sliding_v[idx] = local(vs.v_bf16)[:live]
        else:
            state.pk_k_rot[idx] = vs.pk_k_rot[stream]
            state.pk_v_rot[idx] = vs.pk_v_rot[stream]
            if tail:
                state.tail_k_page[idx] = vs.k_pages[tail_pid, :, :tail]
                state.tail_v_page[idx] = vs.v_pages[tail_pid, :, :tail]
    if dspark is not None:
        for l in range(len(dspark.kv_cap)):
            live_l = min(length, int(dspark.kv_cap[l]))
            state.dspark_kv_k[l] = dspark.kv_k[l][:live_l]
            state.dspark_kv_v[l] = dspark.kv_v[l][:live_l]
        state.dspark_last_taps[0] = dspark.last_taps_dev
    return state


def _copy_state(cache: Box12KVCache, stream: int, state: PrefixBoundarySnapshot,
                snap: PrefixBoundarySnapshot, *, restore: bool, dspark=None) -> bool:
    # Each ring intersects the logical window in at most two contiguous runs.
    # Neither packing nor restoring needs a gather or a second window-sized slab.
    if getattr(cache, "sliding_kv_mode", "bf16") != getattr(snap, "sliding_kv_mode", "bf16"):
        raise ValueError("Incompatible sliding_kv_mode between cache and snapshot")
    live = min(snap.length, cache.config.sliding_window)
    start = (snap.length - live) % cache.ring_cap
    first = min(live, cache.ring_cap - start)
    local, packed = [], []
    for group, saved in zip(state._target_groups(), snap._target_groups(), strict=True):
        for key, tensor in group.items():
            view = saved[key]
            if tensor.shape != view.shape or tensor.dtype != view.dtype:
                raise ValueError("Incompatible snapshot layout")
            if group is state.sliding_k or group is state.sliding_v or group is state.sliding_kv_scales:
                vs = cache.visits[key]
                if group is state.sliding_kv_scales:
                    ring = vs.kv_scales
                elif group is state.sliding_k:
                    ring = vs.k_i8 if vs.sliding_kv_mode == "int8" else vs.k_bf16
                else:
                    ring = vs.v_i8 if vs.sliding_kv_mode == "int8" else vs.v_bf16
                if cache.num_streams > 1:
                    ring = ring[stream]
                local.append(ring[start:start + first])
                packed.append(view[:first])
                if first < live:
                    local.append(ring[:live - first])
                    packed.append(view[first:])
            else:
                local.append(tensor)
                packed.append(view)

    dspark_restored = False
    if dspark is not None and snap.dspark_kv_k is not None and snap.dspark_kv_v is not None:
        can_copy_ds = True
        ds_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for l in range(len(dspark.kv_cap)):
            cap_l = int(dspark.kv_cap[l])
            need_l = min(snap.length, cap_l)
            sk = snap.dspark_kv_k.get(l)
            sv = snap.dspark_kv_v.get(l)
            if sk is None or sv is None or sk.shape[0] < need_l or sv.shape[0] < need_l:
                can_copy_ds = False
                break
            if sk.dtype != dspark.kv_k[l].dtype or sk.shape[1:] != dspark.kv_k[l].shape[1:]:
                can_copy_ds = False
                break
            d_start = (snap.length - need_l) % cap_l
            d_first = min(need_l, cap_l - d_start)
            for ring, view in ((dspark.kv_k[l], sk), (dspark.kv_v[l], sv)):
                tail_view = view[view.shape[0] - need_l :]
                ds_pairs.append((ring[d_start : d_start + d_first], tail_view[:d_first]))
                if d_first < need_l:
                    ds_pairs.append((ring[: need_l - d_first], tail_view[d_first:]))
        if can_copy_ds and snap.dspark_last_taps is not None and 0 in snap.dspark_last_taps:
            lt = snap.dspark_last_taps[0]
            if lt.shape == dspark.last_taps_dev.shape and lt.dtype == dspark.last_taps_dev.dtype:
                ds_pairs.append((dspark.last_taps_dev, lt))
            else:
                can_copy_ds = False
        if can_copy_ds:
            for tensor, view in ds_pairs:
                local.append(tensor)
                packed.append(view)
            dspark_restored = True

    # Mixed dtypes and strided partial pages would force the large, dense
    # ring/history batches off the foreach CUDA fast path. Cold transfers
    # use pinned views; hot-to-cold demotion copies the whole slab at once.
    batches = {}
    for tensor, view in zip(local, packed):
        key = (tensor.dtype, tensor.is_contiguous())
        dst, src = batches.setdefault(key, ([], []))
        dst.append(tensor if restore else view)
        src.append(view if restore else tensor)
    for dst, src in batches.values():
        torch._foreach_copy_(dst, src, non_blocking=True)
    return dspark_restored


@torch.no_grad()
def capture_boundary_snapshot(
    cache: Box12KVCache,
    *,
    stream_idx: int = 0,
    snapshot_device: str | torch.device = "cpu",
    dspark=None,
) -> PrefixBoundarySnapshot:
    """Capture live state only. Full pages stay in the original pool."""
    length = cache.lengths[stream_idx]
    if not 0 <= length <= cache.max_seq_len:
        raise ValueError("Invalid snapshot length")
    full, tail = divmod(length, cache.page_size)
    pages = _mapping(cache, stream_idx, full + bool(tail))
    snap = _capture(cache, stream_idx, pages, torch.device(snapshot_device), dspark=dspark)
    # The standalone API exposes CPU views directly to the caller. The tree
    # can defer this dependency until a hit instead of blocking on every save.
    if snap.slab.device.type == "cpu":
        snap._wait(snap.slab.device)
    return snap


def _prepare_capture(cache: Box12KVCache, stream_idx: int, pages: tuple[int, ...],
                     *, dspark=None) -> tuple[PrefixBoundarySnapshot, int]:
    length = cache.lengths[stream_idx]
    full, tail = divmod(length, cache.page_size)
    state = _state_views(cache, stream_idx, length, pages[full] if tail else None, dspark=dspark)
    size = sum(t.nbytes for group in state._groups() for t in group.values())
    return state, size


@torch.no_grad()
def _capture(cache: Box12KVCache, stream_idx: int, pages: tuple[int, ...],
             dst: torch.device, *, dspark=None,
             state: PrefixBoundarySnapshot | None = None,
             size: int | None = None) -> PrefixBoundarySnapshot:
    length = cache.lengths[stream_idx]
    full, _tail = divmod(length, cache.page_size)
    if state is None or size is None:
        state, size = _prepare_capture(cache, stream_idx, pages, dspark=dspark)
    snap = state._packed(_allocate_slab(size, dst, cache.device))
    _copy_state(cache, stream_idx, state, snap, restore=False, dspark=dspark)
    snap._record(cache.device)
    pool = cache._page_pool
    snap._owner = ref(pool or cache)
    snap.page_ids = pages[:full]
    if pool is not None:
        snap.generations = tuple(pool._generations[p] for p in snap.page_ids)
    snap.active_passes = cache.active_passes
    return snap


@torch.no_grad()
def restore_boundary_snapshot(
    cache: Box12KVCache,
    snap: PrefixBoundarySnapshot,
    *,
    stream_idx: int = 0,
    dspark=None,
) -> bool:
    """Legacy API: the caller must already own and map the exact full pages."""
    pool = cache._page_pool
    if (snap._owner is None or snap._owner() is not (pool or cache)
            or not 0 <= snap.length <= cache.max_seq_len):
        raise ValueError("Incompatible snapshot owner or length")
    full, tail = divmod(snap.length, cache.page_size)
    pages = _mapping(cache, stream_idx, full)
    if (pages != snap.page_ids or (pool is not None and
            tuple(pool._generations[p] for p in pages) != snap.generations)):
        raise ValueError("Snapshot requires the original retained full-page mapping")
    tail_pid = None
    if tail:
        if pool is not None and len(cache._pool_pages[stream_idx]) > full:
            _mapping(cache, stream_idx, full + 1)
        cache.ensure_stream_pages(stream_idx, snap.length, write_start=full * cache.page_size)
        tail_pid = (cache._pool_pages[stream_idx][full] if pool is not None
                    else int(cache.page_table[stream_idx, full]))
    state = _state_views(cache, stream_idx, snap.length, tail_pid, dspark=dspark)
    snap._wait(cache.device)
    dspark_restored = _copy_state(cache, stream_idx, state, snap, restore=True, dspark=dspark)
    cache.active_passes = snap.active_passes
    cache.lengths[stream_idx] = snap.length
    if dspark is not None:
        if dspark_restored and hasattr(dspark, "mark_restored_prefix"):
            dspark.mark_restored_prefix(cache, snap.length)
        elif hasattr(dspark, "clear_restored_prefix"):
            dspark.clear_restored_prefix()
    return dspark_restored


@dataclass(eq=False)
class _RadixNode:
    block_tokens: tuple[int, ...]
    page_id: int
    parent: _RadixNode | None = None
    children: dict[tuple[int, ...], _RadixNode] = field(default_factory=dict)
    boundary_snapshot: PrefixBoundarySnapshot | None = None
    tail_snapshots: dict[tuple[int, ...], PrefixBoundarySnapshot] = field(default_factory=dict)
    last_used: int = 0
    blockers: int = 0  # nonzero refcount here + number of blocked children
    queued: bool = False
    namespace: Hashable | None = None  # roots only


@dataclass
class PrefixMatch:
    """Result of `RadixPrefixCache.match_prefix(token_ids)`.

    `page_ids` are retained in `pool` (refcount incremented) until `cache.release(match)` is called!
    `usable_prefix_len` is the exact token length that can be restored bit-for-bit using `snapshot`
    and `page_ids[:usable_full_blocks]`.
    """

    page_ids: list[int]
    matched_block_tokens: int
    usable_prefix_len: int
    snapshot: PrefixBoundarySnapshot | None
    _released: bool = False
    _owner: ref | None = field(default=None, repr=False)

    @property
    def usable_page_ids(self) -> list[int]:
        if self.snapshot is None or self.usable_prefix_len == 0:
            return []
        return list(self.page_ids)


class RadixPrefixCache:
    """One tree per numerical policy; shared leaf and checkpoint LRU budgets.

    ``max_snapshots`` caps both tiers together. ``max_hot_snapshots`` reserves
    at most this many recent slabs on the pool GPU; the remainder use pinned
    host memory. The default is host only, unless snapshot_device is CUDA.
    """

    def __init__(
        self,
        pool: SharedTQPagePool,
        *,
        snapshot_device: str | torch.device = "cpu",
        max_snapshots: int = 64,
        max_hot_snapshots: int | None = None,
        max_snapshot_bytes: int | None = None,
    ) -> None:
        self.pool = pool
        self.page_size = pool.page_size
        self.snapshot_device = torch.device(snapshot_device)
        self.max_snapshots = max(0, int(max_snapshots))
        self.max_snapshot_bytes = None if max_snapshot_bytes is None else max(0, int(max_snapshot_bytes))
        if max_hot_snapshots is None:
            max_hot_snapshots = self.max_snapshots if self.snapshot_device.type == "cuda" else 0
        self.max_hot_snapshots = min(self.max_snapshots, max(0, int(max_hot_snapshots)))
        if pool.device.type != "cuda":
            self.max_hot_snapshots = 0
        self._roots: dict[Hashable | None, _RadixNode] = {}
        self._nodes: dict[int, _RadixNode] = {}
        self._leaf_heap: list[tuple[int, int]] = []
        self._blocked_nodes = 0
        self._snapshots = OrderedDict()
        self._snapshot_bytes = 0
        self._hot = OrderedDict()
        self._tick = self._hits = self._misses = 0
        self._total_matched_tokens = self._total_evicted_pages = 0
        pool.set_evictor(self.evict_pages, pin_change=self._pin_change,
                         evictable_count=self._evictable_count)

    def _evictable_count(self) -> int:
        return len(self._nodes) - self._blocked_nodes

    def _queue_leaf(self, node: _RadixNode) -> None:
        if node.parent and not node.children and not node.blockers and not node.queued:
            heapq.heappush(self._leaf_heap, (node.last_used, node.page_id))
            node.queued = True

    def _pin_change(self, pid: int, pinned: bool) -> None:
        # Only propagate a transition across zero. A retained child can
        # prevent reclaiming a zero-ref parent, even if retained alone.
        node = self._nodes.get(pid)
        delta = 1 if pinned else -1
        while node is not None and node.parent is not None:
            before = bool(node.blockers)
            node.blockers += delta
            if before == bool(node.blockers):
                break
            self._blocked_nodes += delta
            if not pinned:
                self._queue_leaf(node)
            node = node.parent

    def _drop_empty_root(self, node: _RadixNode) -> None:
        if node.parent is None and not node.children and not node.tail_snapshots:
            self._roots.pop(node.namespace, None)

    def _drop_snapshot(self, key) -> None:
        node, tail = key
        self._hot.pop(key, None)
        snap = self._snapshots.pop(key)
        self._snapshot_bytes -= snap.slab.nbytes
        if tail:
            del node.tail_snapshots[tail]
        else:
            node.boundary_snapshot = None
        self._drop_empty_root(node)

    def _make_hot_slot(self) -> None:
        if len(self._hot) >= self.max_hot_snapshots:
            key = next(iter(self._hot))
            self._snapshots[key]._move(torch.device("cpu"), self.pool.device)
            del self._hot[key]

    def _touch(self, key) -> PrefixBoundarySnapshot:
        snap = self._snapshots[key]
        if self.max_hot_snapshots:
            if key not in self._hot:
                self._make_hot_slot()
                snap._move(self.pool.device, self.pool.device)
                self._hot[key] = None
            self._hot.move_to_end(key)
        self._snapshots.move_to_end(key)
        snap.last_used = self._tick
        return snap

    def _save(self, node: _RadixNode, tail: tuple[int, ...], cache: Box12KVCache,
              stream_idx: int, pages: tuple[int, ...], *, dspark=None) -> None:
        key = (node, tail)
        upgrade_existing = False
        if key in self._snapshots:
            # Do not bind a local ref to the existing snapshot across _drop_snapshot /
            # _capture, or the old slab stays live in memory during replacement allocation.
            if dspark is not None and self._snapshots[key].dspark_kv_k is None:
                # Upgrade an existing target-only checkpoint only if the upgraded slab fits budget.
                upgrade_existing = True
            else:
                self._touch(key)
                return  # preserve the original canonical checkpoint
        if self.max_snapshots == 0 or (self.max_snapshot_bytes is not None and self.max_snapshot_bytes == 0):
            return
        # Compute required slab size BEFORE any eviction or allocation so oversized candidates
        # never allocate host slabs and never evict existing checkpoints (including upgrades).
        state, snap_bytes = _prepare_capture(cache, stream_idx, pages, dspark=dspark)
        if self.max_snapshot_bytes is not None and snap_bytes > self.max_snapshot_bytes:
            if upgrade_existing:
                # Update LRU recency without calling _touch() on a cold snapshot, which would
                # allocate promotion/demotion slabs exceeding max_snapshot_bytes.
                self._snapshots.move_to_end(key)
                self._snapshots[key].last_used = self._tick
                if key in self._hot:
                    self._hot.move_to_end(key)
            return
        if upgrade_existing:
            self._drop_snapshot(key)
        while len(self._snapshots) >= self.max_snapshots:
            self._drop_snapshot(next(iter(self._snapshots)))
        if self.max_snapshot_bytes is not None:
            while self._snapshots and self._snapshot_bytes + snap_bytes > self.max_snapshot_bytes:
                self._drop_snapshot(next(iter(self._snapshots)))
        dst = torch.device("cpu")
        if self.max_hot_snapshots:
            self._make_hot_slot()
            dst = self.pool.device
        snap = _capture(cache, stream_idx, pages, dst, dspark=dspark, state=state, size=snap_bytes)
        snap.last_used = self._tick
        if tail:
            node.tail_snapshots[tail] = snap
        else:
            node.boundary_snapshot = snap
        self._snapshots[key] = snap
        self._snapshot_bytes += snap.slab.nbytes
        if self.max_hot_snapshots:
            self._hot[key] = None

    def match_prefix(
        self,
        token_ids: list[int] | tuple[int, ...],
        *,
        max_match_len: int | None = None,
        namespace: Hashable | None = None,
    ) -> PrefixMatch:
        """Retain only full pages up to the deepest usable checkpoint."""
        n = len(token_ids) if max_match_len is None else min(len(token_ids), max(0, int(max_match_len)))
        ps = self.page_size
        self._tick += 1
        node = self._roots.get(namespace)
        pos = 0
        best = None
        pages = []
        while node is not None:
            node.last_used = self._tick
            if node.boundary_snapshot is not None:
                best = (node, ())
            if node.tail_snapshots:
                for size in range(min(n - pos, ps - 1), 0, -1):
                    tail = tuple(token_ids[pos:pos + size])
                    if tail in node.tail_snapshots:
                        best = (node, tail)
                        break
            if pos + ps > n:
                break
            node = node.children.get(tuple(token_ids[pos:pos + ps]))
            if node is not None:
                pages.append(node.page_id)
                pos += ps
        if best is None:
            self._misses += 1
            return PrefixMatch([], pos, 0, None)
        snap = self._touch(best)
        del pages[snap.length // ps:]
        if tuple(pages) != snap.page_ids:
            raise RuntimeError("Radix path does not match the snapshot mapping")
        self.pool._retain_match(pages)
        self._hits += 1
        self._total_matched_tokens += snap.length
        return PrefixMatch(pages, pos, snap.length, snap, _owner=ref(self))

    def release(self, match: PrefixMatch) -> None:
        """Release pages retained by `match` (idempotent)."""
        if match._released or match.snapshot is None:
            return
        if match._owner is None or match._owner() is not self:
            raise ValueError("Match belongs to another radix cache")
        if tuple(match.page_ids) != match.snapshot.page_ids:
            raise ValueError("Match page IDs were modified")
        self.pool._transfer_match(match.page_ids)
        self.pool.release_many(match.page_ids)
        match._released = True

    def match_and_restore(
        self,
        token_ids: list[int] | tuple[int, ...],
        cache: Box12KVCache,
        *,
        max_match_len: int | None = None,
        stream_idx: int = 0,
        namespace: Hashable | None = None,
        dspark=None,
    ) -> int:
        """Transfer a retained match into an empty stream, or leave it empty."""
        if cache._page_pool is not self.pool or not 0 <= stream_idx < cache.num_streams:
            raise ValueError("Expected a stream backed by this pool")
        held = cache._pool_pages[stream_idx]
        row = cache.page_table[stream_idx]
        if cache.lengths[stream_idx] or held or bool((row != -1).any()):
            raise ValueError("match_and_restore requires an empty destination")
        if dspark is not None and hasattr(dspark, "clear_restored_prefix"):
            dspark.clear_restored_prefix()
        match = self.match_prefix(token_ids, max_match_len=max_match_len, namespace=namespace)
        if match.snapshot is None:
            return 0
        passes = cache.active_passes
        try:
            if match.usable_prefix_len > cache.max_seq_len:
                raise ValueError("Matched prefix exceeds destination capacity")
            held.extend(match.page_ids)
            self.pool._transfer_match(match.page_ids)
            match._released = True  # ownership transferred; do not retain twice
            if held:
                row[:len(held)].copy_(torch.tensor(held, dtype=row.dtype), non_blocking=True)
            restore_boundary_snapshot(cache, match.snapshot, stream_idx=stream_idx, dspark=dspark)
            return match.usable_prefix_len
        except BaseException:
            if dspark is not None and hasattr(dspark, "clear_restored_prefix"):
                dspark.clear_restored_prefix()
            self.release(match)
            self.pool.release_stream(cache, stream_idx)
            cache.active_passes = passes
            # Ring slots are invisible at length zero. Conv and pk8 are not.
            for vs in cache.visits:
                for t in vs.conv.values():
                    (t[stream_idx] if cache.num_streams > 1 else t).zero_()
                if vs.pk_k_rot is not None:
                    vs.pk_k_rot[stream_idx].zero_()
                    vs.pk_v_rot[stream_idx].zero_()
            raise

    def insert_prefix(
        self,
        token_ids: list[int] | tuple[int, ...],
        cache: Box12KVCache,
        *,
        stream_idx: int = 0,
        save_snapshot: bool = True,
        namespace: Hashable | None = None,
        dspark=None,
    ) -> int:
        """Publish full pages and optionally a checkpoint. Return newly adopted blocks."""
        if cache._page_pool is not self.pool or not 0 <= stream_idx < cache.num_streams:
            raise ValueError("Expected a stream backed by this pool")
        length = min(len(token_ids), cache.lengths[stream_idx])
        full, rem = divmod(length, self.page_size)
        save = (
            save_snapshot
            and length == cache.lengths[stream_idx]
            and self.max_snapshots > 0
            and (self.max_snapshot_bytes is None or self.max_snapshot_bytes > 0)
        )
        if length > cache.max_seq_len:
            raise ValueError("Prefix exceeds cache capacity")
        if length <= 0 or not (full or save):
            return 0
        held = cache._pool_pages[stream_idx]
        mapped = _mapping(cache, stream_idx, full + bool(save and rem))
        root = self._roots.get(namespace)
        if root is None:
            root = _RadixNode((), -1, namespace=namespace)
        node = root
        self._tick += 1
        # Validate the whole path before remapping anything. A physical page
        # already published under a different key cannot back a second node.
        blocks = []
        canonical = []
        duplicates = []
        for i in range(full):
            block = tuple(token_ids[i * self.page_size:(i + 1) * self.page_size])
            blocks.append(block)
            child = node.children.get(block) if node else None
            pid = held[i]
            if pid in self.pool._radix_owned and (child is None or child.page_id != pid):
                raise ValueError("Page already published under a different radix key or namespace")
            if child and child.page_id != pid:
                canonical.append(child.page_id)
                duplicates.append(pid)
            node = child

        if canonical:
            replacements = dict(zip(duplicates, canonical))
            new_row = [replacements.get(p, p) for p in held[:full]]
            self.pool.retain_many(canonical)
            try:
                cache.page_table[stream_idx, :full].copy_(torch.tensor(new_row, dtype=torch.int32), non_blocking=True)
            except BaseException:
                self.pool.release_many(canonical)
                raise
            held[:full] = new_row
            mapped = tuple(new_row) + mapped[full:]
            self.pool.release_many(duplicates)

        node = root
        inserted = 0
        for i, block in enumerate(blocks):
            child = node.children.get(block)
            if child is None:
                pid = held[i]
                self.pool.mark_radix_owned(pid)
                child = _RadixNode(block, pid, node)
                self._nodes[pid] = node.children[block] = child
                self._pin_change(pid, True)
                inserted += 1
            node = child
            node.last_used = self._tick
        if full:
            self._roots[namespace] = root
        if save:
            self._save(node, tuple(token_ids[length - rem:length]), cache, stream_idx, mapped, dspark=dspark)
            # A short prompt may have displaced this root's last old tail.
            if not full:
                self._roots[namespace] = root
        return inserted

    def evict_pages(self, needed: int) -> int:
        """Lazy LRU: heap timestamps are lower bounds. Refresh on pop only."""
        evicted = 0
        while self._leaf_heap and evicted < needed:
            tick, pid = heapq.heappop(self._leaf_heap)
            node = self._nodes[pid]
            node.queued = False
            if node.children or node.blockers:
                continue
            if tick != node.last_used:
                self._queue_leaf(node)
                continue
            parent = node.parent
            del parent.children[node.block_tokens]
            if node.boundary_snapshot is not None:
                self._drop_snapshot((node, ()))
            for tail in list(node.tail_snapshots):
                self._drop_snapshot((node, tail))
            del self._nodes[pid]
            self.pool.release_radix_page(pid)
            self._queue_leaf(parent)
            self._drop_empty_root(parent)
            evicted += 1
        self._total_evicted_pages += evicted
        return evicted

    def clear(self) -> int:
        """Drop every checkpoint, including roots, and reclaim all unpinned pages."""
        for key in list(self._snapshots):
            self._drop_snapshot(key)
        return self.evict_pages(len(self._nodes))

    def stats(self) -> dict[str, int]:
        return {
            "cached_blocks": len(self._nodes),
            "cached_tokens": len(self._nodes) * self.page_size,
            "snapshots": len(self._snapshots),
            "hot_snapshots": len(self._hot),
            "snapshot_bytes": sum(s.slab.nbytes for s in self._snapshots.values()),
            "gpu_snapshot_bytes": sum(self._snapshots[k].slab.nbytes for k in self._hot),
            "hits": self._hits,
            "misses": self._misses,
            "total_matched_tokens": self._total_matched_tokens,
            "total_evicted_pages": self._total_evicted_pages,
            **self.pool.stats(),
        }

# SPDX-License-Identifier: Apache-2.0
"""Continuous Multi-Prompt Batching over `SharedTQPagePool` + `RadixPrefixCache`.

Supports heterogeneous prompt lengths, per-request `max_new_tokens` / `temperature` / `top_p` /
`seed` / `eos_token_id`, zero-copy prefix reuse via `RadixPrefixCache`, immediate retirement of
finished requests, and dynamic slot refilling across `S = 1..max_batch`.
"""

from __future__ import annotations

import contextlib
import math
import random
import struct
import threading
import time
import zlib
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, wait
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import torch
import torch.nn.functional as F

from .kernels.turboquant_kv import PREFIX_KEEP, TQ_DEFAULT_PAGE_SIZE
from .kv_cache import (
    LAZY_TQ_EAGER_BYTES,
    ROLLBACK_SLOTS,
    Box12KVCache,
    SharedTQPagePool,
    VisitKVState,
    tq_global_bytes_per_token,
)
from .native_backend import _has_exact_repetition_loop
from .radix_cache import RadixPrefixCache

# box12_native.cu fixes launch descriptors at 128 rows. The exact Loop
# policy keeps the anchor and draft in the same B <= 8 reduction class.
_NATIVE_MAX_ROWS = 128
_EXACT_DRAFT_TOKENS = 8 - 1
# Limit a sorted logits slab to 32 MiB of FP32 values. Its int64 permutation
# alone takes twice that, before the backend's sort workspace and softmax.
_SORT_ELEMENTS = (32 << 20) // 4

# Calibrated drifting-loop detector constants (verified 0 false positives across
# all intermediate prefixes of 56 genuine 16K-81K EOS reasoning traces).
_DRIFT_SHORT_MIN_TOKENS = 12288
_DRIFT_LONG_MIN_TOKENS = 16384
_DRIFT_U12_4K_MAX = 0.30
_DRIFT_U12_8K_MAX = 0.42
_DRIFT_U8_8K_MAX = 0.28
_DRIFT_U8_16K_MAX = 0.30
_DRIFT_ZRATIO_16K_MAX = 0.105
_DRIFT_ZRATIO_EXTREME_MAX = 0.085
_DRIFT_OV8_4X4K_MIN = 0.62
_DRIFT_OV8_ADJ_MIN = 0.58
_DRIFT_OV8_U8_16K_MAX = 0.55
_DRIFT_BLOCK_PERIOD_MIN = 513
_DRIFT_BLOCK_PERIOD_MAX = 4096
_DRIFT_BLOCK_JITTER = 24
_DRIFT_BLOCK_MATCH_FRAC = 0.65
_DRIFT_BLOCK_U8_16K_MAX = 0.50


def _tail_ngram_uniqueness(ids: list[int], window: int, k: int) -> float:
    if len(ids) < window or window < k:
        return 1.0
    tail = ids[-window:]
    m = len(tail) - k + 1
    return len({tuple(tail[i : i + k]) for i in range(m)}) / float(m)


def _tail_zlib_ratio(ids: list[int], window: int) -> float:
    if len(ids) < window or window <= 0:
        return 1.0
    tail = ids[-window:]
    raw = struct.pack(f"<{len(tail)}I", *[x & 0xFFFFFFFF for x in tail])
    return len(zlib.compress(raw, 1)) / float(len(raw))


def _four_window_8gram_recurrence(ids: list[int], block_len: int = 4096) -> tuple[float, float]:
    if len(ids) < 4 * block_len:
        return 0.0, 0.0
    n = len(ids)
    segs = [ids[n - (4 - j) * block_len : n - (3 - j) * block_len] for j in range(4)]
    lists = [[tuple(seg[i : i + 8]) for i in range(len(seg) - 7)] for seg in segs]
    if any(not lst for lst in lists):
        return 0.0, 0.0
    sets = [set(lst) for lst in lists]
    b0, b1, b2, _b3 = sets
    hits = sum(1 for g in lists[3] if ((g in b0) + (g in b1) + (g in b2)) >= 2)
    persistent = hits / float(len(lists[3]))
    adj = min(
        sum(1 for g in lists[3] if g in b2) / float(len(lists[3])),
        sum(1 for g in lists[2] if g in b1) / float(len(lists[2])),
        sum(1 for g in lists[1] if g in b0) / float(len(lists[1])),
    )
    return persistent, adj


def _detect_long_period_block_cycle(ids: list[int]) -> tuple[int, float]:
    if len(ids) < _DRIFT_LONG_MIN_TOKENS:
        return 0, 0.0
    tail = ids[-_DRIFT_LONG_MIN_TOKENS:]
    m = len(tail)
    probe_span = 2048
    n_probes = 32
    stride = max(1, (probe_span - 8) // n_probes)
    probe_positions = [m - probe_span + i * stride for i in range(n_probes)]
    probe_grams = {tuple(tail[pos : pos + 8]): pos for pos in probe_positions}
    occ: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for idx in range(0, m - 7):
        g = tuple(tail[idx : idx + 8])
        if g in probe_grams:
            occ[g].append(idx)
    bin_w = _DRIFT_BLOCK_JITTER
    votes: dict[int, int] = defaultdict(int)
    for g, p_end in probe_grams.items():
        positions = occ.get(g)
        if not positions or len(positions) < 3:
            continue
        seen_bins: set[int] = set()
        for prev_pos in positions:
            d = p_end - prev_pos
            if _DRIFT_BLOCK_PERIOD_MIN <= d <= _DRIFT_BLOCK_PERIOD_MAX:
                b = d // bin_w
                if b not in seen_bins:
                    seen_bins.add(b)
                    votes[b] += 1
                    votes[b - 1] += 1
                    votes[b + 1] += 1
    if not votes:
        return 0, 0.0
    best_bin, best_cnt = max(votes.items(), key=lambda kv: kv[1])
    if best_cnt < int(n_probes * _DRIFT_BLOCK_MATCH_FRAC):
        return 0, 0.0
    cand_p = max(_DRIFT_BLOCK_PERIOD_MIN, best_bin * bin_w + bin_w // 2)
    confirmed = 0
    periods: list[int] = []
    tol = _DRIFT_BLOCK_JITTER * 2
    for g, p_end in probe_grams.items():
        positions = occ.get(g) or []
        d1 = [p_end - pos for pos in positions if abs((p_end - pos) - cand_p) <= tol]
        d2 = [p_end - pos for pos in positions if abs((p_end - pos) - 2 * cand_p) <= tol * 2]
        if d1 and d2:
            confirmed += 1
            periods.append(min(d1, key=lambda x: abs(x - cand_p)))
    frac = confirmed / float(n_probes)
    if frac >= _DRIFT_BLOCK_MATCH_FRAC and periods:
        periods.sort()
        return periods[len(periods) // 2], round(frac, 4)
    return 0, round(frac, 4)


def _detect_drifting_loop(ids: list[int]) -> dict[str, Any] | None:
    """Catch non-exact/counter/long-period drifting loops without capping genuine reasoning."""
    n = len(ids)
    if n < _DRIFT_SHORT_MIN_TOKENS:
        return None
    u12_4k = _tail_ngram_uniqueness(ids, 4096, 12)
    if u12_4k < _DRIFT_U12_4K_MAX:
        u12_8k = _tail_ngram_uniqueness(ids, 8192, 12)
        if u12_8k < _DRIFT_U12_8K_MAX:
            return {"reason": "u12_collapse", "u12_4k": round(u12_4k, 4), "u12_8k": round(u12_8k, 4)}
    if n < _DRIFT_LONG_MIN_TOKENS:
        return None
    u8_8k = _tail_ngram_uniqueness(ids, 8192, 8)
    u8_16k = _tail_ngram_uniqueness(ids, 16384, 8)
    zr_16k = _tail_zlib_ratio(ids, 16384)
    if u8_8k < _DRIFT_U8_8K_MAX and u8_16k < _DRIFT_U8_16K_MAX and zr_16k < _DRIFT_ZRATIO_16K_MAX:
        return {"reason": "u8_zlib_collapse", "u8_8k": round(u8_8k, 4), "u8_16k": round(u8_16k, 4), "zr_16k": round(zr_16k, 4)}
    ov_persist, ov_adj = _four_window_8gram_recurrence(ids, block_len=4096)
    if (
        (ov_persist >= _DRIFT_OV8_4X4K_MIN and ov_adj >= _DRIFT_OV8_ADJ_MIN and u8_16k < _DRIFT_OV8_U8_16K_MAX)
        or (zr_16k < _DRIFT_ZRATIO_EXTREME_MAX and ov_persist >= 0.40 and ov_adj >= 0.40)
    ):
        return {"reason": "block_4x4k_recurrence", "ov8_4x4k": round(ov_persist, 4), "ov8_adj": round(ov_adj, 4), "u8_16k": round(u8_16k, 4), "zr_16k": round(zr_16k, 4)}
    if u8_16k < _DRIFT_BLOCK_U8_16K_MAX or zr_16k < 0.12:
        b_period, b_frac = _detect_long_period_block_cycle(ids)
        if b_period > 0:
            return {"reason": "long_period_block_cycle", "block_period": b_period, "block_match_frac": b_frac, "u8_16k": round(u8_16k, 4), "zr_16k": round(zr_16k, 4)}
    return None


@dataclass
class BatchRequest:
    prompt_ids: list[int]
    max_new_tokens: int = 128
    temperature: float | None = None
    top_p: float | None = None
    seed: int = 0
    eos_token_id: int | None = None
    request_id: str | None = None


@dataclass
class BatchResult:
    request_id: str | None
    token_ids: list[int]
    finish_reason: Literal["eos", "length", "exact_loop", "drift_loop"]
    prefix_hit_tokens: int
    gen_tokens: int
    wall_s: float
    decode_tok_per_s: float
    logprobs: list[float] = field(default_factory=list)


class _SlotViewCache(Box12KVCache):
    """Logical lengths and page lists, physical addresses for native execution.

    A single stream (including prefill) uses already-offset pointers. Batch
    graphs instead keep the arena base pointers and a stable device row map.
    """

    def __init__(self, arena: BatchSlotArena, slots: tuple[int, ...]) -> None:
        self.config = arena.config
        self.max_seq_len = arena.max_seq_len
        self.kv_mode = arena.kv_mode
        self.sliding_kv_mode = arena.sliding_kv_mode
        self.page_size = arena.page_size
        self.active_passes = None
        self.device = arena.device
        self.num_streams = len(slots)
        self.max_pages = arena.max_pages
        self.shared_pages = 0
        self._page_pool = arena.pool
        self.ring_cap = arena.ring_cap
        self._arena = arena
        self.kv_vram_bytes = 0
        self._slots: tuple[int, ...] = ()
        self.slot_indices = None
        if self.num_streams == 1:
            s = slots[0]
            self.page_table = arena.page_table[s:s + 1]
            self.visits = []
            for av in arena._visits:
                vs = replace(av, conv={name: t[s] for name, t in av.conv.items()})
                if av.is_sliding:
                    if av.k_i8 is not None:
                        vs.k_i8 = av.k_i8[s]
                        vs.v_i8 = av.v_i8[s]
                        vs.kv_scales = av.kv_scales[s]
                    else:
                        vs.k_bf16 = av.k_bf16[s]
                        vs.v_bf16 = av.v_bf16[s]
                else:
                    vs.pk_k_rot = av.pk_k_rot[s:s + 1]
                    vs.pk_v_rot = av.pk_v_rot[s:s + 1]
                self.visits.append(vs)
        else:
            self.page_table = arena.page_table
            self.visits = arena._visits
            self.slot_indices = torch.empty(self.num_streams, dtype=torch.int32, device=self.device)
        self.sync_from_arena(slots)
        arena.pool._attached_caches.add(self)

    def sync_from_arena(self, slots: tuple[int, ...] | None = None) -> None:
        if slots is not None and slots != self._slots:
            if self.slot_indices is not None:
                self.slot_indices.copy_(torch.tensor(slots, dtype=torch.int32), non_blocking=True)
            self._slots = slots
            self._pool_pages = [self._arena._pool_pages[s] for s in slots]
        self.lengths = [self._arena.lengths[s] for s in self._slots]

    def sync_to_arena(self) -> None:
        for s, length in zip(self._slots, self.lengths):
            self._arena.lengths[s] = length

    def ensure_stream_pages(self, stream_idx: int, target_tokens: int, *, write_start: int | None = None) -> None:
        if not 0 <= stream_idx < self.num_streams:
            raise IndexError(f"Invalid stream_idx={stream_idx}")
        if self.slot_indices is None:
            super().ensure_stream_pages(stream_idx, target_tokens, write_start=write_start)
        else:
            # Python page-table writes must use exactly the same row map as native KV writes.
            view = self._arena.single_slot_view(self._slots[stream_idx])
            view.ensure_stream_pages(0, target_tokens, write_start=write_start)


class BatchSlotArena:
    """Preallocated slot-indexed sliding/conv/pk/page_table buffers backed by ONE `SharedTQPagePool`."""

    def __init__(
        self,
        pool: SharedTQPagePool,
        *,
        max_slots: int,
        max_seq_len: int,
        sliding_kv_mode: str | None = None,
    ) -> None:
        if pool.kv_mode != "tq":
            raise ValueError("BatchSlotArena requires SharedTQPagePool with kv_mode='tq'")
        if max_slots < 1 or max_seq_len < 1:
            raise ValueError("max_slots and max_seq_len must be positive")
        self.pool = pool
        self.config = pool.config
        self.kv_mode = pool.kv_mode
        self.sliding_kv_mode = pool.sliding_kv_mode if sliding_kv_mode is None else sliding_kv_mode
        if self.sliding_kv_mode not in ("bf16", "int8"):
            raise ValueError(f"Unsupported sliding_kv_mode={self.sliding_kv_mode}")
        self.page_size = pool.page_size
        self.device = pool.device
        self.max_slots = int(max_slots)
        self.max_seq_len = int(max_seq_len)
        self.max_pages = (self.max_seq_len + self.page_size - 1) // self.page_size
        self.ring_cap = min(self.max_seq_len, self.config.sliding_window + ROLLBACK_SLOTS)

        hkv, hd = self.config.key_value_heads, self.config.head_size
        taps_m1 = self.config.key_value_convolution_taps - 1
        order = self.config.visit_order()

        if self.device.type == "cuda":
            from .native_backend import enforce_vram_budget

            global_count = len(self.config.global_visit_indices())
            sliding_count = len(order) - global_count
            conv_b = len(order) * self.max_slots * taps_m1 * 2 * (hkv * hd + self.config.hidden_size) * 4
            ring_elem_bytes = (hd * 2 + 4) if self.sliding_kv_mode == "int8" else (hd * 4)
            rings_b = sliding_count * self.max_slots * self.ring_cap * hkv * ring_elem_bytes
            pk_b = global_count * self.max_slots * PREFIX_KEEP * hkv * hd * 4
            pt_b = self.max_slots * self.max_pages * 4
            enforce_vram_budget(self.device, conv_b + rings_b + pk_b + pt_b, f"BatchSlotArena(S={self.max_slots})")

        self.page_table = torch.full((self.max_slots, self.max_pages), -1, dtype=torch.int32, device=self.device)
        self._pool_pages: list[list[int]] = [[] for _ in range(self.max_slots)]
        self.lengths: list[int] = [0] * self.max_slots

        self._visits: list[VisitKVState] = []
        for v_idx, (layer_idx, _pass_idx) in enumerate(order):
            is_sl = self.config.is_sliding(layer_idx)
            vs = VisitKVState(
                visit_idx=v_idx,
                layer_idx=layer_idx,
                is_sliding=is_sl,
                kv_mode=self.kv_mode,
                sliding_kv_mode=self.sliding_kv_mode,
            )
            if is_sl:
                if self.sliding_kv_mode == "int8":
                    vs.k_i8 = torch.empty((self.max_slots, self.ring_cap, hkv, hd), dtype=torch.int8, device=self.device)
                    vs.v_i8 = torch.empty((self.max_slots, self.ring_cap, hkv, hd), dtype=torch.int8, device=self.device)
                    vs.kv_scales = torch.zeros((self.max_slots, self.ring_cap, hkv), dtype=torch.int32, device=self.device)
                else:
                    vs.k_bf16 = torch.empty((self.max_slots, self.ring_cap, hkv, hd), dtype=torch.bfloat16, device=self.device)
                    vs.v_bf16 = torch.empty((self.max_slots, self.ring_cap, hkv, hd), dtype=torch.bfloat16, device=self.device)
            else:
                vs.k_pages = pool.k_pages[v_idx]
                vs.v_pages = pool.v_pages[v_idx]
                vs.pk_k_rot = torch.zeros((self.max_slots, PREFIX_KEEP, hkv, hd), dtype=torch.bfloat16, device=self.device)
                vs.pk_v_rot = torch.zeros((self.max_slots, PREFIX_KEEP, hkv, hd), dtype=torch.bfloat16, device=self.device)
            vs.conv = {
                "keys": torch.zeros((self.max_slots, taps_m1, hkv * hd), dtype=torch.float32, device=self.device),
                "values": torch.zeros((self.max_slots, taps_m1, hkv * hd), dtype=torch.float32, device=self.device),
                "attention_output": torch.zeros((self.max_slots, taps_m1, self.config.hidden_size), dtype=torch.float32, device=self.device),
                "expert_output": torch.zeros((self.max_slots, taps_m1, self.config.hidden_size), dtype=torch.float32, device=self.device),
            }
            self._visits.append(vs)

        self._single_views: dict[int, _SlotViewCache] = {}
        self._batch_views: dict[int, _SlotViewCache] = {}
        pool._attached_caches.add(self)

    def single_slot_view(self, slot_idx: int) -> _SlotViewCache:
        if not 0 <= slot_idx < self.max_slots:
            raise IndexError(f"Invalid slot {slot_idx}")
        view = self._single_views.get(slot_idx)
        if view is None:
            view = self._single_views[slot_idx] = _SlotViewCache(self, (slot_idx,))
        else:
            view.sync_from_arena()
        return view

    def active_batch_view(self, num_active: int | Sequence[int]) -> _SlotViewCache:
        """Accept a contiguous active count or a dense list of live physical slot IDs."""
        slots = tuple(range(num_active)) if isinstance(num_active, int) else tuple(num_active)
        if not slots or len(set(slots)) != len(slots) or min(slots) < 0 or max(slots) >= self.max_slots:
            raise ValueError("Expected distinct live slots inside the arena")
        if len(slots) == 1:
            return self.single_slot_view(slots[0])
        view = self._batch_views.get(len(slots))
        if view is None:
            view = self._batch_views[len(slots)] = _SlotViewCache(self, slots)
        else:
            view.sync_from_arena(slots)
        return view

    def reset_slot(self, slot_idx: int) -> None:
        # Release pooled pages and reset Python metadata first so a tensor failure can never leak refcounts.
        held = self._pool_pages[slot_idx]
        if held:
            self.pool.release_many(held)
            held.clear()
        self.lengths[slot_idx] = 0
        view = self._single_views.get(slot_idx)
        if view is not None:
            view.length = 0
            view.active_passes = None
        self.page_table[slot_idx].fill_(-1)
        # Position zero hides the entire old sliding ring, but not the conv taps.
        torch._foreach_zero_([t[slot_idx] for vs in self._visits for t in vs.conv.values()])
        pk = [t[slot_idx] for vs in self._visits if not vs.is_sliding for t in (vs.pk_k_rot, vs.pk_v_rot)]
        if pk:
            torch._foreach_zero_(pk)

    def move_slot(self, src: int, dst: int) -> None:
        """Migrate all live state from `src` to empty `dst` atomically without touching pool refcounts."""
        if src == dst:
            return
        if not (0 <= src < self.max_slots and 0 <= dst < self.max_slots):
            raise IndexError(f"Invalid slot migration {src} -> {dst}")
        if self._pool_pages[dst] or self.lengths[dst] != 0:
            raise RuntimeError(f"Destination slot {dst} is not empty")

        pages = list(self._pool_pages[src])
        n_pages = len(pages)
        length = self.lengths[src]
        n_ring = min(length, self.ring_cap)

        src_cleanup_started = False
        try:
            # Phase 1: copy all device/host tensor state into `dst` without modifying `src` or Python metadata.
            self.page_table[dst].fill_(-1)
            if n_pages:
                self.page_table[dst, :n_pages].copy_(self.page_table[src, :n_pages])
            for vs in self._visits:
                for t in vs.conv.values():
                    t[dst].copy_(t[src])
                if vs.is_sliding:
                    if n_ring:
                        if vs.k_i8 is not None:
                            vs.k_i8[dst, :n_ring].copy_(vs.k_i8[src, :n_ring])
                            vs.v_i8[dst, :n_ring].copy_(vs.v_i8[src, :n_ring])
                            vs.kv_scales[dst, :n_ring].copy_(vs.kv_scales[src, :n_ring])
                        else:
                            vs.k_bf16[dst, :n_ring].copy_(vs.k_bf16[src, :n_ring])
                            vs.v_bf16[dst, :n_ring].copy_(vs.v_bf16[src, :n_ring])
                else:
                    vs.pk_k_rot[dst].copy_(vs.pk_k_rot[src])
                    vs.pk_v_rot[dst].copy_(vs.pk_v_rot[src])

            # Phase 2: execute potentially-throwing source tensor cleanup BEFORE committing Python ownership
            # so a cleanup failure never flips `_pool_pages`/`lengths` out of sync with `_schedule.active`.
            src_cleanup_started = True
            self.page_table[src].fill_(-1)
            torch._foreach_zero_([t[src] for vs in self._visits for t in vs.conv.values()])
            pk_src = [t[src] for vs in self._visits if not vs.is_sliding for t in (vs.pk_k_rot, vs.pk_v_rot)]
            if pk_src:
                torch._foreach_zero_(pk_src)
        except BaseException:
            # Best-effort rollback: if Phase 2 partially cleared `src`, restore it from the intact `dst`
            # backup first, then scrub `dst` so an unoccupied slot never retains stale page IDs or conv state.
            if src_cleanup_started:
                try:
                    if n_pages:
                        self.page_table[src, :n_pages].copy_(self.page_table[dst, :n_pages])
                    for vs in self._visits:
                        for t in vs.conv.values():
                            t[src].copy_(t[dst])
                        if not vs.is_sliding:
                            vs.pk_k_rot[src].copy_(vs.pk_k_rot[dst])
                            vs.pk_v_rot[src].copy_(vs.pk_v_rot[dst])
                except Exception:  # noqa: BLE001 - preserve the original migration error
                    pass
            try:
                self.page_table[dst].fill_(-1)
                torch._foreach_zero_([t[dst] for vs in self._visits for t in vs.conv.values()])
                pk_dst = [t[dst] for vs in self._visits if not vs.is_sliding for t in (vs.pk_k_rot, vs.pk_v_rot)]
                if pk_dst:
                    torch._foreach_zero_(pk_dst)
            except Exception:  # noqa: BLE001 - preserve the original migration error
                pass
            raise

        # Phase 3 (pure Python, infallible): commit ownership transfer in place so cached views stay valid.
        self._pool_pages[dst][:] = pages
        self._pool_pages[src].clear()
        self.lengths[dst] = length
        self.lengths[src] = 0
        src_view = self._single_views.get(src)
        dst_view = self._single_views.get(dst)
        if dst_view is not None:
            dst_view.active_passes = src_view.active_passes if src_view is not None else None
            dst_view.sync_from_arena()
        if src_view is not None:
            src_view.active_passes = None
            src_view.sync_from_arena()

    def release_all(self) -> None:
        # Release every slot's pooled pages and Python state first so a tensor error cannot leak refcounts.
        for s in range(self.max_slots):
            held = self._pool_pages[s]
            if held:
                self.pool.release_many(held)
                held.clear()
            self.lengths[s] = 0
            view = self._single_views.get(s)
            if view is not None:
                view.length = 0
                view.active_passes = None
        first_err: Exception | None = None
        for s in range(self.max_slots):
            try:
                self.page_table[s].fill_(-1)
                torch._foreach_zero_([t[s] for vs in self._visits for t in vs.conv.values()])
                pk = [t[s] for vs in self._visits if not vs.is_sliding for t in (vs.pk_k_rot, vs.pk_v_rot)]
                if pk:
                    torch._foreach_zero_(pk)
            except Exception as exc:  # noqa: BLE001 - continue zeroing remaining slots
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err


@dataclass
class _Job:
    req: BatchRequest
    page_budget: int
    namespace: tuple
    on_token: Callable[[int], None] | None
    cache_generated_prefix: bool
    use_graph: bool | None
    return_logprobs: bool = False
    detect_exact_loop: bool = False
    future: Future[BatchResult] = field(default_factory=Future)
    started: bool = False
    saved_output_ids: list[int] = field(default_factory=list)
    saved_logprobs: list[float] = field(default_factory=list)
    saved_rng: random.Random | None = None
    saved_start_time: float | None = None
    saved_decode_start_time: float = 0.0
    saved_prefix_hit_tokens: int = 0


@dataclass
class _ActiveSlot:
    index: int
    job: _Job
    start_time: float
    rng: random.Random | None
    output_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    prefix_hit_tokens: int = 0
    decode_start_time: float = 0.0


def _sample_batch(
    logits: torch.Tensor,
    slots: Sequence[_ActiveSlot],
    *,
    return_logprobs: bool = False,
) -> list[int] | tuple[list[int], list[float]]:
    """Sample all rows with one compact host read, including mixed greedy/nucleus rows.

    Each request draws its own quantile. Changing batch neighbors must not
    advance its RNG or change the CDF order (vocabulary vs. descending mass).
    When `return_logprobs=True`, returns `(tokens, raw_logprobs)` where `raw_logprobs`
    are exact pre-temperature `F.log_softmax(logits.float(), dim=-1)` log-probabilities.
    """
    if logits.ndim != 2 or logits.size(0) != len(slots):
        raise ValueError("Expected one logits row per live request")
    want_lp = return_logprobs or any(slot.job.return_logprobs for slot in slots)
    # Fast RL path: all slots sample at temperature==1.0, top_p==1.0 with raw logprobs.
    if want_lp and all(
        slot.rng is not None and slot.job.req.temperature == 1.0 and slot.job.req.top_p >= 1.0
        for slot in slots
    ):
        log_probs = F.log_softmax(logits.float(), dim=-1)
        draws = torch.tensor([[slot.rng.random()] for slot in slots], dtype=torch.float32).to(
            logits.device, non_blocking=True
        )
        cdf = log_probs.exp().cumsum_(-1)
        mass = cdf[:, -1:]
        threshold = (draws * mass).clamp_min_(torch.finfo(cdf.dtype).tiny)
        choice = torch.searchsorted(cdf, threshold).clamp_max_(cdf.size(1) - 1)
        raw_lp = log_probs.gather(1, choice).squeeze(1)
        tok_out = choice.squeeze(1)
        del cdf, log_probs, mass, threshold
        return tok_out.int().cpu().tolist(), raw_lp.float().cpu().tolist()

    if any(slot.rng is None for slot in slots):
        tokens = logits.argmax(dim=-1)
    else:
        tokens = logits.new_empty(len(slots), dtype=torch.long)
    for nucleus in (False, True):
        rows = [i for i, slot in enumerate(slots)
                if slot.rng is not None and (slot.job.req.top_p < 1.0) == nucleus]
        if not rows:
            continue
        limit = max(1, _SORT_ELEMENTS // logits.size(1)) if nucleus else len(rows)
        for offset in range(0, len(rows), limit):
            group = rows[offset:offset + limit]
            idx = torch.tensor(group, dtype=torch.long).to(logits.device, non_blocking=True)
            params = [(slots[i].job.req.temperature, slots[i].job.req.top_p, slots[i].rng.random())
                      for i in group]
            temp, top_p, draw = torch.tensor(params, dtype=torch.float32).to(
                logits.device, non_blocking=True
            ).split(1, dim=1)
            scores = logits.index_select(0, idx).float()
            order = None
            if nucleus:
                scores, order = scores.sort(descending=True, stable=True)
            # Shift before scaling to keep even very low temperatures finite at the maximum.
            scores.sub_(scores.amax(-1, keepdim=True))
            cdf = scores.div_(temp.clamp_min(torch.finfo(scores.dtype).tiny)).softmax(-1).cumsum_(-1)
            del scores
            if nucleus:
                # Keep the first token crossing p, then sample on that truncated interval.
                cutoff = torch.searchsorted(cdf, top_p.contiguous()).clamp_max_(cdf.size(1) - 1)
                mass = cdf.gather(1, cutoff)
            else:
                mass = cdf[:, -1:]
            threshold = (draw * mass).clamp_min_(torch.finfo(cdf.dtype).tiny)
            choice = torch.searchsorted(cdf, threshold).clamp_max_(cdf.size(1) - 1)
            if order is not None:
                choice = order.gather(1, choice)
            tokens.index_copy_(0, idx, choice.flatten())
            del cdf, order, mass
    if want_lp:
        raw_lp = F.log_softmax(logits.float(), dim=-1).gather(1, tokens[:, None]).squeeze(1)
        return tokens.int().cpu().tolist(), raw_lp.float().cpu().tolist()
    return tokens.int().cpu().tolist()


class ContinuousBatchEngine:
    """One owner for model execution, radix pins and slot lifetime.

    Callbacks run on the worker and should only enqueue the token, not wait
    for another request. Shutdown drains accepted work. Cancellation before
    admission is free; a running Future owns its slot until retirement.
    """

    def __init__(
        self,
        engine: Any,
        *,
        max_batch: int | None = None,
        max_seq_len: int | None = None,
        pool: SharedTQPagePool | None = None,
        radix_cache: RadixPrefixCache | None = None,
        kv_mode: str = "tq",
        snapshot_device: str | torch.device = "cpu",
        speculative_tail_tokens: int = _EXACT_DRAFT_TOKENS,
        demand_paged: bool | None = None,
        admission_headroom_pages: int = 4,
    ) -> None:
        self.engine = engine
        self.cfg = engine.cfg
        self.device = torch.device(getattr(engine, "device", "cpu"))
        plan = getattr(engine, "tier_plan", None)
        if max_batch is None:
            max_batch = plan.max_batch if plan else 64
        if max_seq_len is None:
            max_seq_len = plan.max_seq_len if plan else 16384
        ws_max = getattr(getattr(engine, "ws", None), "max_batch", max_batch)
        self.max_batch = min(int(max_batch), int(ws_max), _NATIVE_MAX_ROWS)
        self.max_seq_len = int(max_seq_len)
        self.speculative_tail_tokens = int(speculative_tail_tokens)
        self.demand_paged = demand_paged
        self.admission_headroom_pages = max(1, int(admission_headroom_pages))
        if plan:
            self.max_batch = min(self.max_batch, plan.max_batch)
            self.max_seq_len = min(self.max_seq_len, plan.max_seq_len)
        if self.max_batch < 1 or self.max_seq_len < 1 or self.speculative_tail_tokens < 0:
            raise ValueError("Invalid slot, sequence or speculative tail capacity")
        if kv_mode != "tq":
            raise ValueError("Continuous batching requires kv_mode='tq'")
        self.kv_mode = kv_mode
        if radix_cache is not None:
            if pool is not None and radix_cache.pool is not pool:
                raise ValueError("Radix cache and slot arena must own the same pool")
            pool = radix_cache.pool
        if pool is None:
            pages = (self.max_seq_len + TQ_DEFAULT_PAGE_SIZE - 1) // TQ_DEFAULT_PAGE_SIZE
            if plan is not None:
                pool = SharedTQPagePool(self.cfg, total_pages=plan.pool_pages, kv_mode=kv_mode, device=self.device)
            else:
                desired_pages = max(64, pages * min(self.max_batch, 4))
                bytes_per_page = TQ_DEFAULT_PAGE_SIZE * tq_global_bytes_per_token(self.cfg, kv_mode)
                if desired_pages * bytes_per_page > LAZY_TQ_EAGER_BYTES:
                    max_cap = max(64, pages * self.max_batch)
                    if self.device.type == "cuda":
                        free_b, _ = torch.cuda.mem_get_info(self.device)
                        vram_cap = max(64, int(free_b * 0.75) // max(1, bytes_per_page))
                        max_cap = min(max_cap, vram_cap)
                    initial_pages = min(max_cap, max(256, self.max_batch * 8))
                    pool = SharedTQPagePool(
                        self.cfg,
                        total_pages=initial_pages,
                        kv_mode=kv_mode,
                        device=self.device,
                        allow_grow=(initial_pages < max_cap),
                        max_pages_cap=max_cap,
                    )
                else:
                    pool = SharedTQPagePool(self.cfg, total_pages=desired_pages, kv_mode=kv_mode, device=self.device)
        self.pool = pool
        if radix_cache is None:
            radix_cache = RadixPrefixCache(pool, snapshot_device=snapshot_device)
        self.radix_cache = radix_cache
        self.arena = BatchSlotArena(pool, max_slots=self.max_batch, max_seq_len=self.max_seq_len)
        self._lock = threading.Lock()
        self._incoming: deque[_Job] = deque()
        self._worker: threading.Thread | None = None
        self._closed = False
        self._weight_epoch: int = 0
        self._sync_lock = threading.Lock()
        self._sync_want = threading.Event()
        self._sync_paused = threading.Event()
        self._sync_resume = threading.Event()
        self.preemption_count: int = 0
        self.slot0_migrations: int = 0

    def _is_demand_paged(self, page_budget: int) -> bool:
        """Use demand-paged admission when explicitly enabled or when full-batch upfront reservation exceeds pool."""
        if self.demand_paged is not None:
            return bool(self.demand_paged)
        # Preserve strict upfront reservation on small pools/short requests; auto-enable whenever
        # reserving `page_budget` per slot for `max_batch` would exceed pool capacity (e.g. 1M budgets).
        eff_total = self.pool.effective_total_pages
        return (
            eff_total >= 64
            and page_budget > 64
            and (
                page_budget * self.max_batch > eff_total
                or (self.pool.allow_grow and page_budget * self.max_batch > self.pool.total_pages)
            )
        )

    def _job_prefix_tokens(self, job: _Job) -> list[int]:
        if job.saved_output_ids:
            return job.req.prompt_ids + job.saved_output_ids[:-1]
        return job.req.prompt_ids

    def _effective_budget(self, job: _Job, held_pages: int = 0) -> int:
        if not self._is_demand_paged(job.page_budget):
            return job.page_budget
        cur_tokens = len(job.req.prompt_ids) + len(job.saved_output_ids)
        cur_pages = (cur_tokens + self.pool.page_size - 1) // self.pool.page_size
        return min(job.page_budget, max(cur_pages, held_pages) + self.admission_headroom_pages)

    def _namespace(self) -> tuple:
        make_namespace = getattr(self.engine, "radix_namespace", None)
        sl_mode = getattr(self.pool, "sliding_kv_mode", "bf16")
        if make_namespace is not None:
            if sl_mode != "bf16":
                base_ns = make_namespace(passes=self.cfg.loop_passes, kv_mode=self.kv_mode, sliding_kv_mode=sl_mode)
            else:
                base_ns = make_namespace(passes=self.cfg.loop_passes, kv_mode=self.kv_mode)
        else:
            # Isolate standalone engines without a content-addressed model identity.
            base_ns = (getattr(self.engine, "model_sha", str(id(self.engine))),
                       getattr(self.engine, "weight_mode", "packed"), self.kv_mode, self.cfg.loop_passes,
                       getattr(self.engine, "tc_batch_threshold", 0), sl_mode)
        return (*base_ns, self._weight_epoch)

    def _job(self, request: BatchRequest, *, on_token=None, temperature=0.0, top_p=1.0,
             eos_token_id=None, cache_generated_prefix=True, use_graph=None,
             return_logprobs=False, detect_exact_loop=False) -> _Job:
        # Freeze the prompt before queuing: the caller no longer owns the reservation size.
        req = replace(request, prompt_ids=list(request.prompt_ids))
        if not req.prompt_ids:
            raise ValueError("Empty prompt_ids")
        if min(req.prompt_ids) < 0 or max(req.prompt_ids) >= self.cfg.vocabulary_size:
            raise ValueError("Prompt contains a token outside the vocabulary")
        if not isinstance(req.max_new_tokens, int) or req.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        required = len(req.prompt_ids) + req.max_new_tokens
        if required > self.max_seq_len:
            raise ValueError(f"Request length {required} > max_seq_len={self.max_seq_len}")
        req.temperature = float(temperature if req.temperature is None else req.temperature)
        req.top_p = float(top_p if req.top_p is None else req.top_p)
        if not math.isfinite(req.temperature) or req.temperature < 0 or not 0 < req.top_p <= 1:
            raise ValueError(f"Invalid sampling params: temperature={req.temperature}, top_p={req.top_p}")
        if req.eos_token_id is None:
            req.eos_token_id = self.cfg.end_of_sequence_token if eos_token_id is None else eos_token_id
        # At the logical limit a speculative verifier must shorten its draft.
        peak = min(self.max_seq_len, required + self.speculative_tail_tokens)
        budget = (peak + self.pool.page_size - 1) // self.pool.page_size
        if self._is_demand_paged(budget):
            prompt_pages = (len(req.prompt_ids) + self.pool.page_size - 1) // self.pool.page_size
            if prompt_pages > self.pool.effective_total_pages:
                raise ValueError(f"Prompt needs {prompt_pages} KV pages, pool has {self.pool.effective_total_pages}")
        elif budget > self.pool.effective_total_pages:
            raise ValueError(f"Request needs {budget} KV pages, pool has {self.pool.effective_total_pages}")
        return _Job(req, budget, self._namespace(), on_token, cache_generated_prefix, use_graph, return_logprobs=bool(return_logprobs), detect_exact_loop=bool(detect_exact_loop))

    def _enqueue(self, jobs: Sequence[_Job]) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("ContinuousBatchEngine is shut down")
            self._incoming.extend(jobs)
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="trellis-batch", daemon=True)
                self._worker.start()

    def submit(
        self,
        request: BatchRequest,
        *,
        on_token: Callable[[int], None] | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        cache_generated_prefix: bool = True,
        use_graph: bool | None = None,
        return_logprobs: bool = False,
        detect_exact_loop: bool = False,
    ) -> Future[BatchResult]:
        """Queue one request. The callback sees every sampled token, including EOS."""
        if self._closed:
            raise RuntimeError("ContinuousBatchEngine is shut down")
        try:
            job = self._job(
                request,
                on_token=on_token,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=eos_token_id,
                cache_generated_prefix=cache_generated_prefix,
                use_graph=use_graph,
                return_logprobs=return_logprobs,
                detect_exact_loop=detect_exact_loop,
            )
        except (TypeError, ValueError) as exc:
            future: Future[BatchResult] = Future()
            future.set_exception(exc)
            return future
        self._enqueue([job])
        return job.future

    @contextlib.contextmanager
    def pause_for_weight_sync(self, *, bump_epoch: bool = True):
        """Pause the GPU worker cleanly between decode steps for in-place weight sync (zero slot drain)."""
        if threading.current_thread() is self._worker:
            raise RuntimeError("Cannot call pause_for_weight_sync from the batch worker thread")
        with self._sync_lock:
            self._sync_paused.clear()
            self._sync_resume.clear()
            self._sync_want.set()
            try:
                while True:
                    with self._lock:
                        worker = self._worker
                    if worker is None or not worker.is_alive():
                        if self.device.type == "cuda":
                            torch.cuda.synchronize(self.device)
                        break
                    if self._sync_paused.wait(timeout=0.05):
                        break
                yield
                if bump_epoch:
                    self._weight_epoch += 1
            finally:
                self._sync_want.clear()
                self._sync_resume.set()

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._closed = True
            worker = self._worker
        self._sync_want.clear()
        self._sync_resume.set()
        if wait and worker is not None and worker is not threading.current_thread():
            worker.join()

    def generate_many(
        self,
        requests: Sequence[BatchRequest | list[int]],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        cache_generated_prefix: bool = True,
        use_graph: bool | None = None,
        return_logprobs: bool = False,
        detect_exact_loop: bool = False,
    ) -> list[BatchResult]:
        """Enqueue the whole batch atomically; return results in caller order."""
        if not requests:
            return []
        if threading.current_thread() is self._worker:
            raise RuntimeError("A scheduler callback cannot block on generate_many")
        jobs = [self._job(
            r if isinstance(r, BatchRequest) else BatchRequest(list(r), request_id=f"req-{i}"),
            temperature=temperature, top_p=top_p, eos_token_id=eos_token_id,
            cache_generated_prefix=cache_generated_prefix, use_graph=use_graph,
            return_logprobs=return_logprobs, detect_exact_loop=detect_exact_loop,
        ) for i, r in enumerate(requests)]
        self._enqueue(jobs)
        wait([job.future for job in jobs])
        return [job.future.result() for job in jobs]

    def _fits(self, job: _Job, active: dict[int, _ActiveSlot]) -> bool:
        # Held pages already reduce reclaimable capacity. Only reserve the not-yet-mapped
        # portion (or rolling headroom in demand-paged mode for uncapped 1M requests).
        outstanding = sum(
            max(0, self._effective_budget(slot.job, len(self.arena._pool_pages[s])) - len(self.arena._pool_pages[s]))
            for s, slot in active.items()
        )
        avail = self.pool.num_reclaimable_pages + self.pool.expandable_pages
        spare = avail - outstanding
        job_need = self._effective_budget(job)
        if not active and self._is_demand_paged(job.page_budget):
            prefix_len = len(self._job_prefix_tokens(job))
            cur_pages = (prefix_len + self.pool.page_size - 1) // self.pool.page_size
            job_need = min(job.page_budget, cur_pages)
        if job_need <= spare:
            return True
        prefix = self._job_prefix_tokens(job)
        # Leave one input token for first-token logits. Neither that page nor
        # a restored partial tail can be assumed to share writable storage.
        if job_need - (len(prefix) - 1) // self.pool.page_size > spare:
            return False
        match = self.radix_cache.match_prefix(prefix, max_match_len=len(prefix) - 1, namespace=job.namespace)
        try:
            # Probe retains the hit. Previously idle radix pages now cost a
            # page each; already-live shared pages cost nothing a second time.
            private = max(0, job_need - len(match.usable_page_ids))
            return private + outstanding <= self.pool.num_reclaimable_pages + self.pool.expandable_pages
        finally:
            self.radix_cache.release(match)

    def _prefill(self, slot: _ActiveSlot) -> int:
        job = slot.job
        prompt = job.req.prompt_ids
        view = self.arena.single_slot_view(slot.index)
        kept = self.radix_cache.match_and_restore(
            prompt, view, max_match_len=len(prompt) - 1, namespace=job.namespace,
        )
        slot.prefix_hit_tokens = kept
        logits = self.engine.forward_tokens(torch.tensor(prompt[kept:], dtype=torch.long), view,
                                            return_all_logits=False)
        view.sync_to_arena()
        self.radix_cache.insert_prefix(prompt, view, save_snapshot=True, namespace=job.namespace)
        sampled = _sample_batch(logits, [slot], return_logprobs=slot.job.return_logprobs)
        if slot.job.return_logprobs:
            toks, lps = sampled
            return toks[0], lps[0]
        return sampled[0], None

    def _resume_prefill(self, slot: _ActiveSlot) -> None:
        """Rebuild KV/conv state for a preempted slot without re-sampling or re-emitting tokens.

        Preserves exact per-request RNG state and never duplicates streamed tokens; numerical
        logits after resume may differ slightly from uninterrupted decode if prefill chunking
        takes a different reduction path than B=1..8 decode.
        """
        job = slot.job
        prefix = job.req.prompt_ids + slot.output_ids[:-1]
        view = self.arena.single_slot_view(slot.index)
        kept = self.radix_cache.match_and_restore(
            prefix, view, max_match_len=len(prefix) - 1, namespace=job.namespace,
        )
        self.engine.forward_tokens(
            torch.tensor(prefix[kept:], dtype=torch.long), view, return_all_logits=False,
        )
        view.sync_to_arena()

    def _step_pages_needed(self, rows: list[_ActiveSlot]) -> int:
        need = 0
        ps = self.pool.page_size
        for slot in rows:
            cur_len = self.arena.lengths[slot.index]
            held = self.arena._pool_pages[slot.index]
            target_pages = (cur_len + 1 + ps - 1) // ps
            if target_pages > len(held):
                need += target_pages - len(held)
            elif held:
                lp = cur_len // ps
                if lp < len(held) and self.pool.is_shared(held[lp]):
                    need += 1
        return need

    def _decode(self, rows: list[_ActiveSlot]) -> list[int]:
        view = self.arena.active_batch_view([slot.index for slot in rows])
        use_graph = rows[0].job.use_graph
        # A sliced single-slot view has its own cache key. Only capture the
        # slot-zero singleton; otherwise the tail can accumulate S workspaces.
        if (len(rows) == 1 and rows[0].index != 0) or any(slot.job.use_graph is False for slot in rows):
            use_graph = False
        # Host embeddings take CPU indices directly. Avoid a redundant round-trip
        # through the device when the sampled IDs are already on the host.
        ids = torch.tensor([slot.output_ids[-1] for slot in rows], dtype=torch.long)
        if getattr(getattr(self.engine, "w", None), "embed_on_gpu", True):
            ids = ids.to(self.device, non_blocking=True)
        logits = self.engine.decode_batch_step(ids, view, use_graph=use_graph)
        view.sync_to_arena()
        want_lp = any(s.job.return_logprobs for s in rows)
        sampled = _sample_batch(logits, rows, return_logprobs=want_lp)
        if want_lp:
            return sampled
        return sampled, [None] * len(rows)

    def _consume(self, slot: _ActiveSlot, token: int, logprob: float | None = None) -> BatchResult | None:
        job = slot.job
        req = job.req
        now = time.perf_counter()
        if not slot.output_ids:
            slot.decode_start_time = now
        slot.output_ids.append(token)
        if job.return_logprobs and logprob is not None:
            slot.logprobs.append(float(logprob))
        if job.on_token is not None:
            job.on_token(token)
        n = len(slot.output_ids)
        finish: Literal["eos", "length", "exact_loop", "drift_loop"] | None = None
        if token == req.eos_token_id:
            finish = "eos"
        elif n >= req.max_new_tokens:
            finish = "length"
        elif job.detect_exact_loop and n >= 4096 and (n & 255) == 0:
            per = _has_exact_repetition_loop(slot.output_ids)
            if per > 0:
                finish = "exact_loop"
                print(
                    f"[actor-cb-loop-abort] req={req.request_id} step={n} exact_period={per} wall={now - slot.start_time:.1f}s",
                    flush=True,
                )
            elif n >= _DRIFT_SHORT_MIN_TOKENS and (n & 1023) == 0:
                drift = _detect_drifting_loop(slot.output_ids)
                if drift is not None:
                    finish = "drift_loop"
                    print(
                        f"[actor-cb-drift-loop-abort] req={req.request_id} step={n} reason={drift['reason']} diag={drift} wall={now - slot.start_time:.1f}s",
                        flush=True,
                    )
        if finish is None:
            return None
        if job.cache_generated_prefix and n > 1:
            # The last output was sampled but has never been fed through the model.
            view = self.arena.single_slot_view(slot.index)
            self.radix_cache.insert_prefix(req.prompt_ids + slot.output_ids[:-1], view,
                                           save_snapshot=True, namespace=job.namespace)
        wall = max(now - slot.start_time, 1e-9)
        rate = (n - 1) / max(now - slot.decode_start_time, 1e-9) if n > 1 else n / wall
        return BatchResult(
            req.request_id,
            slot.output_ids,
            finish,
            slot.prefix_hit_tokens,
            n,
            wall,
            rate,
            logprobs=list(slot.logprobs) if job.return_logprobs else [],
        )

    def _run(self) -> None:
        # Inference mode and active CUDA device are thread-local. Pin both to match the arena.
        dev_ctx = torch.cuda.device(self.device) if self.device.type == "cuda" else contextlib.nullcontext()
        with dev_ctx, torch.inference_mode(self.arena.page_table.is_inference()), torch.no_grad():
            self._schedule()

    def _schedule(self) -> None:
        waiting: deque[_Job] = deque()
        active: dict[int, _ActiveSlot] = {}
        admitting: _Job | None = None
        scan = False
        refill = True

        def retire(slot: _ActiveSlot, result: BatchResult | Exception) -> None:
            nonlocal scan
            self.arena.reset_slot(slot.index)
            scan = True
            try:
                if isinstance(result, Exception):
                    slot.job.future.set_exception(result)
                else:
                    slot.job.future.set_result(result)
            finally:
                active.pop(slot.index, None)

        last_hb = time.perf_counter()
        cb_steps = 0

        def emit(slot: _ActiveSlot, token: int, logprob: float | None = None) -> None:
            try:
                result = self._consume(slot, token, logprob)
            except Exception as exc:  # noqa: BLE001 - send the original error to the affected Future(s)
                # A disconnected client must not discard the other rows.
                retire(slot, exc)
            else:
                if result is not None:
                    retire(slot, result)

        def maybe_pause_for_sync() -> None:
            if not self._sync_want.is_set():
                return
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self._sync_paused.set()
            self._sync_resume.wait()
            self._sync_paused.clear()

        try:
            while True:
                maybe_pause_for_sync()
                with self._lock:
                    if self._incoming:
                        waiting.extend(self._incoming)
                        self._incoming.clear()
                        scan = True
                    if not active and not waiting:
                        # Detach under the enqueue lock. There is no idle owner
                        # retaining a one-shot runner, its model and its pool.
                        self._worker = None
                        return
                if scan:
                    scan = False
                    # Skip a blocked head, but do not rescan long prefixes every
                    # decode step: reserved capacity changes on retirement.
                    for _ in range(len(waiting)):
                        maybe_pause_for_sync()
                        if len(active) == self.max_batch:
                            break
                        job = waiting.popleft()
                        admitting = job
                        if not job.started and job.future.cancelled():
                            job.future.set_running_or_notify_cancel()
                            admitting = None
                            continue
                        try:
                            fits = self._fits(job, active)
                        except Exception as exc:  # noqa: BLE001 - send the original error to the affected Future(s)
                            if job.started or job.future.set_running_or_notify_cancel():
                                job.future.set_exception(exc)
                            admitting = None
                            continue
                        if not fits and active:
                            if job.started:
                                # Keep resumed work ahead of fresh arrivals until active slots retire.
                                waiting.appendleft(job)
                                admitting = None
                                break
                            waiting.append(job)
                            admitting = None
                            continue
                        if not job.started:
                            if not job.future.set_running_or_notify_cancel():
                                admitting = None
                                continue
                            job.started = True
                        if not fits:
                            job.future.set_exception(RuntimeError("Insufficient reclaimable KV pages"))
                            admitting = None
                            continue
                        index = next(i for i in range(self.max_batch) if i not in active)
                        if job.saved_output_ids:
                            slot = _ActiveSlot(
                                index,
                                job,
                                job.saved_start_time if job.saved_start_time is not None else time.perf_counter(),
                                job.saved_rng,
                                output_ids=list(job.saved_output_ids),
                                logprobs=list(job.saved_logprobs),
                                prefix_hit_tokens=job.saved_prefix_hit_tokens,
                                decode_start_time=job.saved_decode_start_time,
                            )
                            job.saved_output_ids.clear()
                            job.saved_logprobs.clear()
                            job.saved_rng = None
                            active[index] = slot
                            admitting = None
                            try:
                                self._resume_prefill(slot)
                            except Exception as exc:  # noqa: BLE001
                                retire(slot, exc)
                        else:
                            slot = _ActiveSlot(index, job, time.perf_counter(), None)
                            active[index] = slot
                            admitting = None
                            try:
                                if job.req.temperature > 0:
                                    slot.rng = random.Random(int(job.req.seed) % (1 << 64))
                                token, lp = self._prefill(slot)
                            except Exception as exc:  # noqa: BLE001 - send the original error to the affected Future(s)
                                retire(slot, exc)
                            else:
                                emit(slot, token, lp)
                    # A second short request may have arrived during the first
                    # prefill. Coalesce once, never starve an active decode.
                    if active and refill and len(active) < self.max_batch:
                        with self._lock:
                            if self._incoming:
                                refill = False
                                continue
                refill = True
                if active:
                    rows = [active[i] for i in sorted(active)]
                    # Safe preemption on live page pressure (demand-paged uncapped-1M batches):
                    # grow an opt-in growable pool first if headroom remains; otherwise evict the
                    # youngest/shortest survivor back to front of waiting (preserves exact RNG state
                    # and emits no duplicate streamed tokens; post-resume logits may differ slightly
                    # if prefill chunking uses a different reduction order than B=1..8 decode).
                    step_need = self._step_pages_needed(rows)
                    if step_need > self.pool.num_reclaimable_pages and self.pool.expandable_pages > 0:
                        shortfall = min(step_need - self.pool.num_reclaimable_pages, self.pool.expandable_pages)
                        try:
                            self.pool.grow(shortfall)
                        except RuntimeError:
                            # VRAM guard refused growth: fall back cleanly to preemption below.
                            pass
                    while len(active) > 1 and self._step_pages_needed(rows) > self.pool.num_reclaimable_pages:
                        victim = min(rows, key=lambda s: (len(s.output_ids), -s.start_time))
                        vjob = victim.job
                        vjob.saved_output_ids = list(victim.output_ids)
                        vjob.saved_logprobs = list(victim.logprobs)
                        vjob.saved_rng = victim.rng
                        vjob.saved_start_time = victim.start_time
                        vjob.saved_decode_start_time = victim.decode_start_time
                        vjob.saved_prefix_hit_tokens = victim.prefix_hit_tokens
                        self.arena.reset_slot(victim.index)
                        waiting.appendleft(vjob)
                        del active[victim.index]
                        self.preemption_count += 1
                        rows = [active[i] for i in sorted(active)]
                    # Migrate a lone non-zero tail survivor into slot 0 once so B=1 keeps full-speed
                    # captured CUDA Graph execution instead of falling back to eager (~50 vs ~187 tok/s).
                    if len(active) == 1:
                        only_idx = next(iter(active))
                        if only_idx != 0:
                            survivor = active[only_idx]
                            self.arena.move_slot(only_idx, 0)
                            del active[only_idx]
                            survivor.index = 0
                            active[0] = survivor
                            self.slot0_migrations += 1
                            rows = [survivor]
                    try:
                        tokens, lps = self._decode(rows)
                    except Exception as exc:  # noqa: BLE001 - send the original error to the affected Future(s)
                        # A failed launch invalidates this batch, not pending work.
                        for slot in rows:
                            retire(slot, exc)
                    else:
                        for slot, token, lp in zip(rows, tokens, lps):
                            emit(slot, token, lp)
                        cb_steps += 1
                        if (cb_steps & 255) == 0:
                            now_hb = time.perf_counter()
                            if now_hb - last_hb >= 60.0:
                                last_hb = now_hb
                                max_l = max((len(s.output_ids) for s in active.values()), default=0)
                                print(
                                    f"[actor-cb-hb] step={cb_steps} active={len(active)}/{self.max_batch} "
                                    f"waiting={len(waiting)} max_len={max_l}",
                                    flush=True,
                                )
        except BaseException as exc:  # noqa: BLE001 - resolve every Future if the owner dies
            # If the owner itself fails (e.g. arena cleanup or cancellation), fail closed,
            # release all pooled pages, and guarantee every active/admitting/waiting Future resolves.
            if admitting is not None:
                waiting.appendleft(admitting)
                admitting = None
            with self._lock:
                self._closed = True
                waiting.extend(self._incoming)
                self._incoming.clear()
            try:
                self.arena.release_all()
            except BaseException:  # noqa: BLE001 - pooled pages are freed before tensor cleanup; never strand Futures
                pass
            finally:
                for slot in list(active.values()):
                    if not slot.job.future.done():
                        slot.job.future.set_exception(exc)
                for job in waiting:
                    if not job.future.done() and (job.started or job.future.set_running_or_notify_cancel()):
                        job.future.set_exception(exc)
        finally:
            self._sync_paused.set()


def generate_many_continuous(
    engine: Any,
    requests: Sequence[BatchRequest | list[int]],
    *,
    max_batch: int = 64,
    max_seq_len: int | None = None,
    pool: SharedTQPagePool | None = None,
    radix_cache: RadixPrefixCache | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    kv_mode: str = "tq",
    cache_generated_prefix: bool = True,
    use_graph: bool | None = None,
    return_logprobs: bool = False,
    detect_exact_loop: bool = False,
) -> list[BatchResult]:
    """Convenience entrypoint for continuous multi-prompt batching."""
    if max_seq_len is None:
        max_needed = 0
        for r in requests:
            if isinstance(r, BatchRequest):
                max_needed = max(max_needed, len(r.prompt_ids) + r.max_new_tokens)
            else:
                max_needed = max(max_needed, len(r) + 128)
        max_seq_len = max(256, max_needed + TQ_DEFAULT_PAGE_SIZE)
    runner = ContinuousBatchEngine(
        engine,
        max_batch=max_batch,
        max_seq_len=max_seq_len,
        pool=pool,
        radix_cache=radix_cache,
        kv_mode=kv_mode,
    )
    try:
        return runner.generate_many(
            requests,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_token_id,
            cache_generated_prefix=cache_generated_prefix,
            use_graph=use_graph,
            return_logprobs=return_logprobs,
            detect_exact_loop=detect_exact_loop,
        )
    finally:
        runner.shutdown()

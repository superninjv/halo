# SPDX-License-Identifier: Apache-2.0
"""Plan persistent Box-12 caches and a physical TQ pool on dedicated NVIDIA GPUs.

Plan just before TC initialization. Pass loaded weights (before NativeWorkspace),
or the engine (after NativeWorkspace). cudaMemGetInfo already includes every live
allocation, even the embedding outside the packed arena. Never add them twice.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace
from typing import Any, Literal

import torch

from .config import Inkling2Config
from .device import DeviceInfo, detect_device
from .kv_cache import (
    K4V3_WORDS,
    PREFIX_KEEP,
    ROLLBACK_SLOTS,
    TQ_DEFAULT_PAGE_SIZE,
    default_max_context,
)

# Native fixed-size batch ABI, batch graph buckets and the dedicated-device
# occupancy / allocator headroom policy. Keep these independent of GPU names.
_MAX_BATCH = 128
_TC_BUCKETS = (16, 32, 64, 128)
_GRAPH_BUCKETS = (*range(1, 9), *_TC_BUCKETS)  # NativeBox12Engine._batch_graph_allowed
_TARGET = 0.92
_GB = 10**9


# Native ABI: 24 layers, 128 top-8 experts each. Values for device-only
# estimates come from the aligned arena and actual tensor headers, not disk size.
PACKED_BYTES = 9_449_446_400
EMBED_BYTES = 926_318_592
HEAD_ROWS = 200_058
HIDDEN, INTER, EXPERTS = 2304, 1152, 128
LAYERS, LOOP = 24, tuple(range(6, 18))
QUERY, KV, REL = 3072, 1024, 384
QRG_ROWS = 2 * QUERY + REL
DENSE_BYTES = LAYERS * (QRG_ROWS + 2 * KV + QUERY) * HIDDEN * 2
UNEMBED_ROW_CHUNK = 4096  # ~19 MB maximum standalone head unpack scratch
GLOBAL_VISITS, SLIDING_VISITS, WINDOW = 8, 40, 1024
PAGE_BYTES = TQ_DEFAULT_PAGE_SIZE * GLOBAL_VISITS * 8 * (K4V3_WORDS + 1) * 4
# 48 visits, four conv histories with three taps, eight rotated global visits.
HISTORY_BYTES = 48 * 3 * 2 * (HIDDEN + KV) * 4
PK_BYTES = GLOBAL_VISITS * PREFIX_KEEP * KV * 4
FP8_ARCHES = ("sm_89", "sm_120")
CacheDtype = Literal["fp8", "bf16"]


# Only needed for a cold estimate without loaded config. Ask the real native
# layout for its payload rather than maintaining a second workspace formula.
_ABI = SimpleNamespace(
    hidden_size=HIDDEN, expert_intermediate_size=INTER, loop_gate_rank=64,
    query_heads=24, key_value_heads=8, head_size=128, relative_state_size=16,
    relative_extent=1024, key_value_convolution_taps=4, experts=EXPERTS,
    unpadded_vocabulary_size=HEAD_ROWS,
)


def workspace_bytes(batch: int, vocab: int = HEAD_ROWS, cfg=None) -> int:
    from .native_backend import native_workspace_bytes
    return native_workspace_bytes(cfg or _ABI, batch, max_splits=64, vocab_size=vocab)


def slot_bytes(max_seq_len: int, sliding_kv_mode: str = "bf16") -> int:
    ring = min(max_seq_len, WINDOW + ROLLBACK_SLOTS)
    table = math.ceil(max_seq_len / TQ_DEFAULT_PAGE_SIZE) * 4
    per_ring_tok = (KV * 2 + 8 * 4) if sliding_kv_mode == "int8" else (KV * 4)
    return SLIDING_VISITS * ring * per_ring_tok + HISTORY_BYTES + PK_BYTES + table


def _slot_view_bytes(slots: int) -> int:
    # BatchSlotArena retains a logical -> physical int32 vector for each
    # encountered width >= 2. Width 1 is a slice into the physical slot.
    return (slots * (slots + 1) // 2 - 1) * 4


def expert_layer_bytes(dtype: CacheDtype) -> int:
    weights = EXPERTS * 3 * INTER * HIDDEN
    return weights + 2 * EXPERTS * 4 if dtype == "fp8" else weights * 2


def scratch_bytes(dense: bool, unembed: bool) -> int:
    # The dedup plan, row scales, quantized X, activation and FP32 down
    # output alias otherwise idle native MoE workspace, never extra tensors.
    return max(0 if dense else QRG_ROWS, 0 if unembed else UNEMBED_ROW_CHUNK) * HIDDEN * 2


def cache_bytes(dtype: CacheDtype, layers: int, dense: bool, unembed: bool, vocab: int) -> int:
    return (layers * expert_layer_bytes(dtype) + (DENSE_BYTES if dense else 0)
            + (vocab * HIDDEN * 2 if unembed else 0) + scratch_bytes(dense, unembed))


@dataclass(frozen=True)
class AutoTierPlan:
    cache_dtype: CacheDtype
    cached_layers: tuple[int, ...]
    cache_dense: bool
    cache_unembed: bool
    max_batch: int
    max_seq_len: int
    pool_pages: int
    min_pool_pages: int
    page_bytes: int
    total_bytes: int
    target_bytes: int
    used_bytes: int
    # Tensor payloads (not allocator segment sizes). Only pending_engine_bytes
    # is charged on top of used_bytes, not the sum of resident and new tensors.
    packed_bytes: int
    embed_bytes: int
    workspace_bytes: int
    tc_scratch_bytes: int
    expert_weight_bytes: int
    expert_scale_bytes: int
    dense_bytes: int
    unembed_bytes: int
    pending_engine_bytes: int
    slot_bytes: int
    slot_view_bytes: int
    graph_bytes: int
    snapshot_bytes: int
    drafter_bytes: int
    margin_bytes: int
    reserve_bytes: int
    fp8_validated: bool
    arch: str

    @property
    def fingerprint(self) -> str:
        return self.cache_fingerprint

    @property
    def tc_bytes(self) -> int:
        return (self.expert_weight_bytes + self.expert_scale_bytes + self.dense_bytes
                + self.unembed_bytes + self.tc_scratch_bytes)

    @property
    def tc_peak_bytes(self) -> int:
        # The int32 unpack IDs are dead before the (much larger) pool and
        # slots are allocated. Their peak does not reduce serving capacity.
        return self.tc_bytes + (EXPERTS * 4 if self.cached_layers else 0)

    @property
    def measured_bytes(self) -> int:
        return self.used_bytes

    @property
    def slot_arena_bytes(self) -> int:
        return self.slot_bytes + self.slot_view_bytes

    @property
    def cache_fingerprint(self) -> str:
        """Only the numerical policy belongs in the radix key, not page counts."""
        mask = sum(1 << layer for layer in self.cached_layers)
        return f"{self.cache_dtype}:{mask:x}:d{int(self.cache_dense)}:u{int(self.cache_unembed)}"

    @property
    def nonpool_bytes(self) -> int:
        return (self.used_bytes + self.pending_engine_bytes + self.slot_arena_bytes + self.graph_bytes
                + self.snapshot_bytes + self.drafter_bytes + self.margin_bytes + self.reserve_bytes)

    @property
    def projected_bytes(self) -> int:
        """Device-wide upper budget including reservations, not observed utilization."""
        return self.nonpool_bytes + self.pool_pages * self.page_bytes

    def as_dict(self) -> dict[str, Any]:
        return dict(asdict(self), cache_fingerprint=self.cache_fingerprint,
                    projected_bytes=self.projected_bytes, nonpool_bytes=self.nonpool_bytes,
                    tc_bytes=self.tc_bytes, tc_peak_bytes=self.tc_peak_bytes,
                    projected_utilization_pct=100 * self.projected_bytes / self.total_bytes)

    def refit_pool(self, engine: Any, *, used_bytes: int | None = None,
                   free_bytes: int | None = None) -> AutoTierPlan:
        """Re-measure after TC allocation, *before* slots, graphs and pool.

        Replace the estimated engine delta with actual device usage. Never
        silently change layers or precision after the cache has been built.
        """
        if engine.tier_plan != self:
            raise ValueError("refit_pool requires the engine initialized with this plan")
        _, total, used = _memory(engine, used_bytes, free_bytes)
        if total != self.total_bytes:
            raise ValueError("device capacity changed since planning")
        plan = replace(self, used_bytes=used, pending_engine_bytes=0)
        pages = (plan.target_bytes - plan.nonpool_bytes) // plan.page_bytes
        if pages < plan.min_pool_pages:
            raise MemoryError(f"measured allocation leaves {pages} pages; need {plan.min_pool_pages}")
        return replace(plan, pool_pages=pages)


def _memory(source, used, free, total=None) -> tuple[DeviceInfo, int, int]:
    # DeviceInfo carries no ordinal. Use it for explicit offline snapshots only;
    # never accidentally measure the default device of a multi-GPU host.
    if isinstance(source, DeviceInfo):
        info, device = source, None
    else:
        device = source.arena.device if hasattr(source, "arena") else getattr(source, "device", source)
        info = getattr(source, "dev_info", None) or detect_device(device)
    if torch.version.hip is not None or not info.is_nvidia or not info.supports_bf16:
        raise ValueError("automatic VRAM filling requires a dedicated BF16-capable NVIDIA GPU")
    if used is None and free is None:
        if device is None:
            raise ValueError("DeviceInfo requires an explicit used_bytes or free_bytes snapshot")
        free, total = torch.cuda.mem_get_info(device)
    elif used is not None and free is not None:
        raise ValueError("specify used_bytes or free_bytes, not both")
    if total is None:
        total = info.total_vram_bytes
    if used is None:
        used = total - free
    if not isinstance(total, int) or total <= 0 or not isinstance(used, int) or not 0 <= used <= total:
        raise ValueError("invalid device memory snapshot")
    return info, total, used


def _target_bytes(total: int, fraction: float, cap: int | None) -> int:
    from .native_backend import DEFAULT_WORKSTATION_VRAM_CAP_GB

    if not 0 < fraction <= 1 or (cap is not None and (not isinstance(cap, int) or cap <= 0)):
        raise ValueError("target_fraction must be in (0, 1] and cap_bytes must be positive")
    # Match the CUDA branch of enforce_vram_budget; that guard still runs at
    # allocation time, including if another process started after our snapshot.
    env = os.environ.get("SGLANG_TRELLIS_MAX_VRAM_GB")
    if env is not None:
        guard = int(float(env) * _GB)
    elif total < 20 * _GB:
        guard = min(int(DEFAULT_WORKSTATION_VRAM_CAP_GB * _GB), total - 350_000_000)
    else:
        guard = total - _GB
    return min(int(total * fraction), guard, cap if cap is not None else total)


def _layer_order(scores: Mapping[int, float]) -> tuple[int, ...]:
    # All layers cost the same bytes. Physical Loop layers get three visits;
    # measured per-visit saved traffic breaks ties within each tier.
    if any(i not in range(LAYERS) or not math.isfinite(s) or s < 0 for i, s in scores.items()):
        raise ValueError("invalid per-layer saved traffic estimate")
    return tuple(sorted(range(LAYERS), key=lambda i: (i not in LOOP, -scores.get(i, 0.0), i)))


def build_auto_tier_plan(
    engine_or_device: Any, *, cfg: Inkling2Config | None = None,
    max_batch: int | None = None, max_seq_len: int | None = None,
    lossless: bool = False, fp8_validated: bool = False,
    target_fraction: float = _TARGET, cap_bytes: int | None = None,
    used_bytes: int | None = None, free_bytes: int | None = None,
    model_bytes: int = PACKED_BYTES, embed_bytes: int = EMBED_BYTES, total_bytes: int | None = None,
    vocab_size: int | None = None,
    graph_bytes: int | None = None, drafter_bytes: int = 0,
    margin_bytes: int = _GB, gpu_snapshots: int = 0,
    private_pages_per_slot: int = 1 + math.ceil(ROLLBACK_SLOTS / TQ_DEFAULT_PAGE_SIZE),
    reserve_bytes: int = 0,
    layer_scores: Mapping[int, float] | None = None,
    sliding_kv_mode: str = "bf16",
) -> AutoTierPlan:
    """Return a plan without allocating CUDA tensors or changing device guards.

    A bare device means *before* model load: model_bytes and embed_bytes default
    to the audited Box-12 tensors; set embed_bytes=0 for host embeddings. A
    DeviceInfo needs a free_bytes or used_bytes snapshot. Only reserve
    future allocations (drafter_bytes, GPU snapshots and other reserve_bytes).
    graph_bytes overrides the entire future graph workspace and capture-peak reservation.

    max_batch is a slot upper bound. One complete context plus private decode
    and speculative headroom per slot must fit. FP8 requires affirmative parity
    validation; lossless selects BF16 storage, not a claim of Wave32 parity.
    """
    source = engine_or_device
    info, total, used = _memory(source, used_bytes, free_bytes, total_bytes)
    target = _target_bytes(total, target_fraction, cap_bytes)
    weights = getattr(source, "w", source if hasattr(source, "arena") else None)
    ws = getattr(source, "ws", None)
    if getattr(source, "_tc_fastpath", None) is not None:
        raise ValueError("plan before TC initialization or use tier_plan.refit_pool")
    if weights is not None:
        cfg = weights.config
        model_bytes = weights.vram_weight_bytes
        embed_bytes = weights.embed_weight.nbytes if weights.embed_on_gpu else 0
        vocab_size = weights.unembed.rows
    if max_seq_len is None:
        max_seq_len = default_max_context(total)
    if not isinstance(max_seq_len, int) or max_seq_len <= 0:
        raise ValueError("expected positive max_seq_len")
    if ws is not None:
        if max_batch is not None and max_batch != ws.max_batch:
            raise ValueError("max_batch must match the live workspace")
        max_batch = ws.max_batch
    if type(lossless) is not bool or type(fp8_validated) is not bool:
        raise TypeError("lossless and fp8_validated must be explicit booleans")
    dtype: CacheDtype = "fp8" if fp8_validated and not lossless and info.arch_tag in FP8_ARCHES else "bf16"
    if vocab_size is None:
        vocab_size = cfg.unpadded_vocabulary_size if cfg is not None else HEAD_ROWS
    if not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError("vocab_size must be positive")
    for value in (model_bytes, embed_bytes, graph_bytes or 0, margin_bytes,
                  gpu_snapshots, private_pages_per_slot, drafter_bytes, reserve_bytes):
        if not isinstance(value, int) or value < 0:
            raise ValueError("memory reservations and counts must be nonnegative integers")

    context_pages = math.ceil(max_seq_len / TQ_DEFAULT_PAGE_SIZE)
    slot = slot_bytes(max_seq_len, sliding_kv_mode=sliding_kv_mode)
    live_ring = SLIDING_VISITS * min(max_seq_len, WINDOW) * KV * 4
    snapshots = gpu_snapshots * (live_ring + HISTORY_BYTES + PK_BYTES + PAGE_BYTES)
    order = _layer_order(layer_scores or {})
    pending_weights = model_bytes + embed_bytes if weights is None else 0
    layer_cost = expert_layer_bytes(dtype)
    layer_scale = 2 * EXPERTS * 4 if dtype == "fp8" else 0

    baseline = used + pending_weights + snapshots + drafter_bytes + reserve_bytes + margin_bytes
    if max_batch is None:
        # No requested concurrency: leave at least half of the discretionary
        # budget for experts. Round down to a graph bucket, not a GPU name.
        room = target - baseline - context_pages * PAGE_BYTES - DENSE_BYTES - vocab_size * HIDDEN * 2
        max_batch = max((b for b in _TC_BUCKETS if 2 * b * slot <= room), default=_TC_BUCKETS[0])
    if not isinstance(max_batch, int) or not 1 <= max_batch <= _MAX_BATCH:
        raise ValueError("expected 1 <= max_batch <= 128")

    # One workspace per captured shape plus one greedy graph. Batch views
    # reference the whole arena, so even a small capture backs up every slot.
    graphs = {} if graph_bytes is not None else {
        b: workspace_bytes(b, vocab_size, cfg) for b in _GRAPH_BUCKETS if b <= max_batch
    }
    # After workspace creation TC requires the same batch dimension. Never
    # return a smaller (and unusable) plan for a live engine.
    candidates = (max_batch,) if ws is not None else range(max_batch, 0, -1)
    for slots in candidates:
        native = graphs.get(slots) or workspace_bytes(slots, vocab_size, cfg)
        graph = graph_bytes
        if graph is None:
            graph = graphs[1] + sum(n for size, n in graphs.items() if size <= slots)
            graph += slots * HISTORY_BYTES
        min_pages = context_pages + slots * private_pages_per_slot
        pending_ws = native if ws is None else 0
        fixed = baseline + pending_ws + graph + slots * slot + _slot_view_bytes(slots)
        available = target - fixed - min_pages * PAGE_BYTES
        # Caching the last projection also removes the associated unpack scratch.
        for dense, head in ((True, True), (True, False), (False, True), (False, False)):
            base = cache_bytes(dtype, 0, dense, head, vocab_size)
            if base <= available:
                break
        else:
            continue
        count = min(LAYERS, (available - base) // layer_cost)
        cache = base + count * layer_cost
        pages = (target - fixed - cache) // PAGE_BYTES
        return AutoTierPlan(
            cache_dtype=dtype, cached_layers=order[:count], cache_dense=dense, cache_unembed=head,
            max_batch=slots, max_seq_len=max_seq_len, pool_pages=pages,
            min_pool_pages=min_pages, page_bytes=PAGE_BYTES, total_bytes=total,
            target_bytes=target, used_bytes=used, packed_bytes=model_bytes,
            embed_bytes=embed_bytes, workspace_bytes=native, tc_scratch_bytes=scratch_bytes(dense, head),
            expert_weight_bytes=count * (layer_cost - layer_scale), expert_scale_bytes=count * layer_scale,
            dense_bytes=DENSE_BYTES if dense else 0, unembed_bytes=vocab_size * HIDDEN * 2 if head else 0,
            pending_engine_bytes=pending_weights + pending_ws + cache,
            slot_bytes=slots * slot, slot_view_bytes=_slot_view_bytes(slots),
            graph_bytes=graph, snapshot_bytes=snapshots,
            drafter_bytes=drafter_bytes, margin_bytes=margin_bytes, reserve_bytes=reserve_bytes,
            fp8_validated=fp8_validated, arch=info.arch_tag,
        )
    required = fixed + min_pages * PAGE_BYTES + base
    raise MemoryError(f"{slots} slot(s) and {min_pages} TQ pages require {required} bytes "
                      f"including current usage; device target is {target}")

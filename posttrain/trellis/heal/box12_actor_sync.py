"""In-place StandaloneInklingStage updates for the native Wave32 Box-12 actor."""

import itertools
import time

import torch

# _TrellisExpertMeta: two pointers, one float scale, a bit width and three padding bytes.
_META_BYTES = 24
_SCALE_OFFSET = 16
_BITS_OFFSET = 20
_WAVE = 32
_BUCKET_UID_SEQ = itertools.count(1)
_UNSYNCED = object()


def bump_bucket_code_version(bucket) -> int:
    ver = int(getattr(bucket, "_code_version", 0)) + 1
    bucket._code_version = ver
    return ver


def invalidate_actor_code_cache(w) -> None:
    cache = getattr(w, "_synced_code_versions", None)
    if isinstance(cache, dict):
        cache.clear()


def _bucket_uid(bucket) -> int:
    uid = getattr(bucket, "_sync_bucket_uid", None)
    if uid is None:
        uid = next(_BUCKET_UID_SEQ)
        bucket._sync_bucket_uid = uid
    return int(uid)


def _sync_codes(w, prefix, bucket, metas, experts):
    """Copy the exported discrete codes, never the optimizer's continuous STE shadow."""
    swizzle = getattr(w.lib, "box12_swizzle_trellis_packed_cpu", None)
    if swizzle is None:
        raise RuntimeError("Code sync requires the Wave32 box12_swizzle_trellis_packed_cpu entry point")
    bits = bucket.bits
    name = f"{prefix}.b{bits}"
    starts = w.arena.view(f"{name}.start_state")
    words = w.arena.view(f"{name}.words")
    planes = bucket.planes_list()
    count, rows = bucket.start_state.shape
    cols = bucket.columns
    if (
        bits not in (2, 3, 4, 5)
        or rows <= 0
        or cols <= 0
        or rows % _WAVE
        or cols % _WAVE
        or bucket.start_state.dtype != torch.uint8
        or starts.dtype != torch.uint8
        or starts.shape != (len(words), rows)
        or words.dtype != torch.int32
        or words.shape != (len(words), rows // _WAVE, cols // _WAVE, bits, _WAVE)
        or count != len(experts)
        or len(planes) != bits
        or any(p.shape != (count, rows, cols // 8) or p.dtype != torch.uint8 for p in planes)
    ):
        raise ValueError(f"Incompatible Wave32 code layout for {name}")

    # Export sorts global IDs, but the live arena retains the original file's order.
    # Resolve slots from both native pointers without changing any captured address.
    meta = metas.index_select(0, experts).cpu()
    pointers = meta[:, :_SCALE_OFFSET].view(torch.int64)
    slots = (pointers[:, 1] - starts.data_ptr()) // rows
    if (
        not (meta[:, _BITS_OFFSET] == bits).all()
        or not ((slots >= 0) & (slots < len(words))).all()
        or len(slots.unique()) != count
        or not torch.equal(pointers[:, 1], starts.data_ptr() + slots * rows)
        or not torch.equal(pointers[:, 0], words.data_ptr() + slots * words.stride(0) * words.element_size())
    ):
        raise ValueError(f"Actor expert allocation differs for {name}; reload the exported Box-12 checkpoint")

    # The native host swizzler handles big-endian plane words and the distinct
    # b3/b4/b5 choice interleaves. Keep host scratch bounded to one bucket.
    packed = torch.empty((bits, count, rows, cols // 8), dtype=torch.uint8, device="cpu")
    for dst, plane in zip(packed, planes, strict=True):
        dst.copy_(plane)
    swizzled = torch.empty((count, *words.shape[1:]), dtype=torch.int32, device="cpu")
    swizzle(packed.data_ptr(), count, rows, cols, bits, swizzled.data_ptr())
    if count == len(words) and torch.equal(slots, torch.arange(count, device="cpu")):
        words.copy_(swizzled, non_blocking=True)
        starts.copy_(bucket.start_state, non_blocking=True)
    else:
        slots = slots.to(words.device)
        words.index_copy_(0, slots, swizzled.to(words.device))
        starts.index_copy_(0, slots, bucket.start_state.to(starts.device))


def _sync_experts(stage, w, synced, *, dirty_only: bool = False):
    synced_ver = getattr(w, "_synced_code_versions", None)
    if synced_ver is None:
        synced_ver = {}
        try:
            setattr(w, "_synced_code_versions", synced_ver)
        except Exception:
            synced_ver = None
    for part in stage.iter_trellis_parts():
        prefix = f"exp.L{part.layer}.{part.part}"
        metas = w.arena.view(f"{prefix}.metas").view(stage.config.experts, _META_BYTES)
        scales = metas[:, _SCALE_OFFSET:_BITS_OFFSET].view(torch.float32).squeeze(1)
        for bucket in part.buckets.values():
            if bucket.local_table is not None:
                raise ValueError(f"{prefix}: Wave32 requires a shared table per bit width, not per-part tables")
            experts = bucket.global_experts.to(device=metas.device, dtype=torch.long)
            shadows = (bucket.u_lat, bucket._offload_grad_anchor)
            active = [p for p in shadows if p is not None and p.requires_grad]
            if active:
                key = (prefix, int(bucket.bits))
                cur_state = (_bucket_uid(bucket), int(getattr(bucket, "_code_version", 0)))
                prev_state = synced_ver.get(key, _UNSYNCED) if synced_ver is not None else _UNSYNCED
                if (not dirty_only) or (cur_state != prev_state):
                    _sync_codes(w, prefix, bucket, metas, experts)
                    if synced_ver is not None:
                        synced_ver[key] = cur_state
                synced.update(id(p) for p in active)
            scales.index_copy_(0, experts, bucket.scale.to(scales))
            synced.add(id(bucket.scale))


def _sync_queries(stage, w, synced):
    n_loop = stage.config.loop_end - stage.config.loop_start
    lo, hi = stage.loop_slice
    if not 0 <= lo <= hi <= n_loop:
        raise ValueError(f"Invalid loop slice {(lo, hi)} for {n_loop} actor layers")
    if lo == hi:
        return
    raw = []
    for name in ("cross_pass_queries", "cross_pass_kv_queries"):
        dst = w.arena.view(f"raw.middle_cycle_{name}").view(n_loop, 2, stage.config.hidden_size)
        p = getattr(stage, name)
        if p is not None and p.requires_grad:
            dst[lo:hi].copy_(p.reshape_as(dst[lo:hi]), non_blocking=True)
            synced.add(id(p))
        raw.append(dst)
    # The native plan reads the four-row cache, not the two raw checkpoint tensors.
    q, kv = raw
    for i in range(lo, hi):
        torch.stack((q[i, 0], kv[i, 0], kv[i, 1], q[i, 1]), out=w.arena.view(f"cross_pass_4.{i}"))


@torch.inference_mode()
def sync_stage_to_sglang_trellis(stage, w, *, verify_complete: bool = False, dirty_only: bool = False) -> float:
    """Update idle Wave32LoadedModel weights in place and return elapsed milliseconds.

    Call after any code resnap, between rollouts with fresh KV state. With
    verify_complete, raise if a trainable stage parameter has no actor update.
    With dirty_only, skip swizzling/copying buckets whose `_code_version` has not changed.
    """
    device = w.arena.device
    stage_dev = getattr(stage, "device", device)
    if stage_dev.type != "cpu" and stage_dev != device:
        torch.accelerator.synchronize(stage_dev)
    if device.type != "cpu":
        torch.accelerator.synchronize(device)
    start = time.perf_counter()
    synced = set()
    if stage.table_bank is not None:
        for bits in stage.table_bank.bits_tuple:
            table = stage.table_bank.get(bits)
            w.tables_f16[bits].copy_(table.reshape(-1), non_blocking=True)
            synced.add(id(table))
    _sync_experts(stage, w, synced, dirty_only=dirty_only)
    params = dict(stage.named_parameters())
    bufs = dict(stage.named_buffers())
    for local_name, hf_name in stage._hf_param_map().items():
        p = params.get(local_name)
        if p is not None and p.requires_grad:
            # Match the loader's destination dtype directly (BF16 gate, FP32 bias).
            dst = w.arena.view(f"raw.{hf_name}")
            dst.copy_(p.reshape_as(dst), non_blocking=True)
            synced.add(id(p))
    # Sync any grafted frozen buffer routers so actor and learner never diverge on `--no-train-router` grafts.
    for lidx in sorted(getattr(stage, "_grafted_router_layers", ())):
        local_name = f"layers.{int(lidx)}.gate_weight"
        p = params.get(local_name)
        if p is not None and p.requires_grad:
            continue
        b = bufs.get(local_name)
        if b is not None:
            dst = w.arena.view(f"raw.layers.{int(lidx)}.mlp.gate.weight")
            dst.copy_(b.reshape_as(dst), non_blocking=True)
    _sync_queries(stage, w, synced)
    if device.type != "cpu":
        torch.accelerator.synchronize(device)
    if verify_complete:
        missed = [name for name, p in params.items() if p.requires_grad and id(p) not in synced]
        if missed:
            raise RuntimeError(f"Incomplete weight sync: missed={missed}")
    return (time.perf_counter() - start) * 1000.0

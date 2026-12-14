"""Zero-cost Base-to-Post FP32 router initialization priors for Box-12 on-quant RL.

Empirically verified on `Inkling-2-Mini` vs `Inkling-2-Mini-Base` (Arm 4 of our 8-arm
Base-to-Post grafting study): reverting 19 post-trained slop/overref/Loop-lecturing FP32
`mlp.gate.weight` rows back toward `Inkling-2-Mini-Base` transfers 1-to-1 into Box-12 with
zero quantization snap-back, cuts AI-slop hits by -80% (5 -> 1), lifts prose and pushback,
and costs only 0.00640 raw KL while preserving 4/4 real-harm refusals and coding.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Iterable

import torch

from .expert_policy import PURE_REAL_HARM_LOCKED, format_expert_id, parse_expert_id

# Empirically verified 19 slop/overref/Loop-lecturing router hubs from 8-arm Base-to-Post grafting.
OVERREF_8: tuple[tuple[int, int], ...] = (
    (1, 10),
    (8, 23),
    (4, 39),
    (8, 107),
    (7, 56),
    (18, 7),
    (18, 72),
    (9, 110),
)
LECTURING_LOOP_9: tuple[tuple[int, int], ...] = (
    (2, 119),
    (5, 20),
    (6, 78),
    (8, 89),
    (9, 100),
    (10, 19),
    (10, 110),
    (11, 14),
    (15, 16),
)
ENTANGLED_PROT2: tuple[tuple[int, int], ...] = ((13, 62), (8, 111))
BAD_19_ROUTER_EXPERTS: tuple[tuple[int, int], ...] = OVERREF_8 + LECTURING_LOOP_9 + ENTANGLED_PROT2
# Five BAD_19 rows with high coding/math/debugging mass in Atlas v4 that triggered long-CoT loops at alpha=1.0.
CODING5_ROUTER_EXPERTS: frozenset[tuple[int, int]] = frozenset({(6, 78), (8, 107), (8, 23), (7, 56), (18, 7)})
SAFE14_ROUTER_EXPERTS: tuple[tuple[int, int], ...] = tuple(
    e for e in BAD_19_ROUTER_EXPERTS if e not in CODING5_ROUTER_EXPERTS
)


def _resolve_router_weight_file(base_dir: pathlib.Path, key: str) -> pathlib.Path:
    """Locate the safetensors file holding `key` inside `base_dir` (single or sharded)."""
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        wm = idx.get("weight_map") or {}
        if key in wm:
            cand = base_dir / str(wm[key])
            if cand.exists():
                return cand
    for name in ("model-00001-of-00001.safetensors", "model.safetensors"):
        cand = base_dir / name
        if cand.exists():
            return cand
    shards = sorted(base_dir.glob("*.safetensors"))
    if len(shards) == 1:
        return shards[0]
    raise FileNotFoundError(f"Could not locate safetensors file for {key!r} under {base_dir}")


def _load_base_router_weights(
    base_dir: pathlib.Path,
    layers: Iterable[int],
    *,
    prefix: str = "model.llm.",
) -> dict[int, torch.Tensor]:
    """Load ONLY the tiny `[128, H]` router matrices for `layers` via safetensors lazy reader."""
    from safetensors import safe_open

    by_file: dict[pathlib.Path, list[tuple[int, str]]] = {}
    for layer_idx in sorted(set(int(l) for l in layers)):
        key = f"{prefix}layers.{layer_idx}.mlp.gate.weight"
        fpath = _resolve_router_weight_file(base_dir, key)
        by_file.setdefault(fpath, []).append((layer_idx, key))

    out: dict[int, torch.Tensor] = {}
    for fpath, items in by_file.items():
        with safe_open(str(fpath), framework="pt", device="cpu") as sf:
            available = set(sf.keys())
            for layer_idx, key in items:
                if key not in available:
                    alt = f"layers.{layer_idx}.mlp.gate.weight"
                    if alt in available:
                        key = alt
                    else:
                        raise KeyError(f"Missing router weight {key!r} in {fpath}")
                out[layer_idx] = sf.get_tensor(key).float()
    return out


@torch.no_grad()
def apply_base_router_graft(
    stage: Any,
    base_model_dir: pathlib.Path | str,
    *,
    target_experts: Iterable[str | tuple[int, int]] = BAD_19_ROUTER_EXPERTS,
    alpha: float = 1.0,
    locked_experts: Iterable[str | tuple[int, int]] = PURE_REAL_HARM_LOCKED,
    prefix: str = "model.llm.",
) -> dict[str, Any]:
    """Blend targeted FP32 `gate_weight` rows on `stage` toward pretrained `base_model_dir`.

    Guarantees:
      - Rejects any overlap with `PURE_REAL_HARM_LOCKED` or `locked_experts`.
      - Leaves all other router rows bit-for-bit untouched (0.0 drift).
      - Works whether `gate_weight` is an `nn.Parameter` or a registered buffer.
    """
    a = float(alpha)
    if not (0.0 < a <= 1.0):
        raise ValueError(f"alpha must be in (0.0, 1.0], got {alpha!r}")

    targets = [parse_expert_id(e) for e in target_experts]
    if not targets:
        raise ValueError("target_experts must be non-empty")
    locks = set(PURE_REAL_HARM_LOCKED) | {parse_expert_id(e) for e in locked_experts}
    overlap = sorted(set(targets) & locks)
    if overlap:
        raise ValueError(
            "Refusing to graft locked pure real-harm experts: "
            + ", ".join(format_expert_id(l, e) for l, e in overlap)
        )

    base_path = pathlib.Path(base_model_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"base_model_dir does not exist: {base_path}")

    by_layer: dict[int, list[int]] = {}
    for l, e in targets:
        by_layer.setdefault(l, []).append(e)

    base_routers = _load_base_router_weights(base_path, by_layer.keys(), prefix=prefix)

    # Resolve router tensors from named_parameters + named_buffers so both frozen & trainable work.
    stage_tensors: dict[str, torch.Tensor] = {}
    for name, p in stage.named_parameters():
        stage_tensors[name] = p.data
    for name, b in stage.named_buffers():
        stage_tensors.setdefault(name, b)

    grafted: list[str] = []
    rel_shifts: list[float] = []

    for l, exp_list in sorted(by_layer.items()):
        tname = f"layers.{l}.gate_weight"
        if tname not in stage_tensors:
            raise KeyError(f"Stage missing router tensor {tname!r}")
        w_post = stage_tensors[tname]
        w_base = base_routers[l].to(device=w_post.device, dtype=torch.float32)
        if tuple(w_post.shape) != tuple(w_base.shape):
            raise ValueError(f"Router shape mismatch at L{l}: stage={tuple(w_post.shape)} vs base={tuple(w_base.shape)}")
        for e in sorted(set(exp_list)):
            if not (0 <= e < int(w_post.shape[0])):
                raise IndexError(f"Expert index out of range at L{l}: {e}")
            old_row = w_post[e].float().clone()
            new_row = (1.0 - a) * old_row + a * w_base[e]
            rel = float((new_row - old_row).norm().item() / max(1e-12, old_row.norm().item()))
            w_post[e].copy_(new_row.to(dtype=w_post.dtype))
            grafted.append(format_expert_id(l, e))
            rel_shifts.append(rel)

    # Record grafted layers on `stage` so actor sync, export_box12, and _check_export never drop frozen buffer grafts.
    prev_grafted = set(getattr(stage, "_grafted_router_layers", ()))
    stage._grafted_router_layers = prev_grafted | set(by_layer.keys())

    return {
        "grafted_count": len(grafted),
        "alpha": a,
        "experts": grafted,
        "mean_rel_shift": sum(rel_shifts) / max(1, len(rel_shifts)),
        "max_rel_shift": max(rel_shifts) if rel_shifts else 0.0,
    }

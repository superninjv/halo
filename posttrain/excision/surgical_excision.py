"""Surgical MoE expert excision, warm donor transplantation, and selective-expert gradient masking for Inkling-2-Mini.

Supports both:
  1. Pre-heal excision (on BF16 weights before public Trellis requantization and QAH warm-up on clean public passages),
  2. Post-heal / Phase-2 selective-expert full-parameter training inside Halo (NO LoRA).

Invariants enforced:
  - Router weights (gate.weight / e_score_correction_bias) are NEVER modified by excision so routing traffic continues
    to flow into the reset slots rather than waking deeper backup experts.
  - Protected real-harm refusal experts and verified false positives are refused unless explicitly overridden.
  - Excising > 64 experts (the empirically verified surgical safety ceiling for Inkling-2-Mini) raises by default.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import torch
import torch.nn as nn

ExcisionMode = Literal["transplant", "rand_init_small", "zero"]

DEFAULT_MASK_PATH = Path(__file__).resolve().parent / "inkling2_excision_masks_v2.json"


@dataclass(frozen=True)
class ExcisionPlan:
    excise_experts: tuple[tuple[int, int], ...]
    protected_experts: frozenset[tuple[int, int]]
    frontend_to_scipaper_donors: tuple[tuple[int, int], ...]
    clean_donor_by_layer: dict[int, int]
    safety_ceiling: int = 64

    @classmethod
    def from_json(cls, path: Path = DEFAULT_MASK_PATH, *, subset: str = "excise_lecturing_60") -> "ExcisionPlan":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        excise = tuple((int(l), int(e)) for l, e in raw[subset])
        protected = frozenset((int(l), int(e)) for l, e in raw.get("protected_real_harm_experts", ()))
        excluded_fp = frozenset((int(d["layer"]), int(d["expert"])) for d in raw.get("excluded_false_positives", ()))
        fe = tuple((int(l), int(e)) for l, e in raw.get("frontend_to_scipaper_donors_32", ()))
        donors = {int(k): int(v) for k, v in raw.get("clean_donor_by_layer", {}).items()}
        ceiling = int(raw.get("safety_ceiling_max_experts", 64))
        return cls(
            excise_experts=excise,
            protected_experts=protected | excluded_fp,
            frontend_to_scipaper_donors=fe,
            clean_donor_by_layer=donors,
            safety_ceiling=ceiling,
        )

    def by_layer(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for layer, expert in self.excise_experts:
            out.setdefault(layer, []).append(expert)
        return out


def _iter_moe_expert_containers(model: nn.Module) -> Iterable[tuple[int, nn.Module]]:
    """Yield ``(layer_idx, container)`` for every Inkling-2 MoE expert parameter container in ``model``.

    Handles both HuggingFace ``Inkling2LoopExperts`` / ``Inkling2Experts`` (attributes ``gate_up_proj``, ``down_proj``
    under ``...layers.{idx}.mlp.experts``) and Halo EP wrappers (``...layers.{idx}.mlp``).
    """
    for name, module in model.named_modules():
        if not (hasattr(module, "gate_up_proj") and hasattr(module, "down_proj")):
            continue
        if not isinstance(getattr(module, "gate_up_proj"), (nn.Parameter, torch.Tensor)):
            continue
        parts = name.split(".")
        layer_idx = None
        for i, part in enumerate(parts):
            if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_idx = int(parts[i + 1])
                break
        if layer_idx is not None:
            yield layer_idx, module


@torch.no_grad()
def apply_surgical_excision(
    model: nn.Module,
    plan: ExcisionPlan,
    *,
    mode: ExcisionMode = "transplant",
    rand_scale: float = 0.1,
    seed: int = 42,
    allow_above_ceiling: bool = False,
) -> dict[str, int]:
    """Reset or warm-transplant the targeted MoE expert MLP weights while leaving all router rows untouched.

    Args:
        model: Inkling-2 / Inkling-2-Mini model (BF16/FP32 parameters, EP1 or EP-wrapped).
        plan: Verified :class:`ExcisionPlan`.
        mode: ``"transplant"`` (copy per-layer clean donor expert weights so reset slots start warm),
              ``"rand_init_small"`` (scaled Gaussian init at ``rand_scale * layer_std``), or ``"zero"``.
        rand_scale: Relative std multiplier for ``"rand_init_small"`` (verified safe default: ``0.1``).
        seed: Deterministic RNG seed for ``"rand_init_small"``.
        allow_above_ceiling: Must be ``True`` to exceed ``plan.safety_ceiling`` (64).

    Returns:
        Summary dict with ``layers_touched`` and ``experts_excised``.
    """
    if not allow_above_ceiling and len(plan.excise_experts) > plan.safety_ceiling:
        raise ValueError(
            f"Refusing to excise {len(plan.excise_experts)} experts > safety ceiling {plan.safety_ceiling}. "
            "Pass allow_above_ceiling=True only for deliberate stress tests."
        )
    overlap = set(plan.excise_experts) & set(plan.protected_experts)
    if overlap:
        raise ValueError(f"Excision list overlaps protected/false-positive experts: {sorted(overlap)}")

    by_layer = plan.by_layer()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    layers_touched = 0
    experts_excised = 0

    for layer_idx, container in _iter_moe_expert_containers(model):
        targets = by_layer.get(layer_idx)
        if not targets:
            continue
        expert_start = int(getattr(container, "expert_start", 0))
        gate_up = container.gate_up_proj
        down = container.down_proj
        n_local = gate_up.shape[0]
        touched_here = False

        donor_global = plan.clean_donor_by_layer.get(layer_idx)
        if mode == "transplant":
            if donor_global is None:
                raise KeyError(f"Layer {layer_idx} missing clean donor in plan.clean_donor_by_layer")
            donor_local = donor_global - expert_start
            if not (0 <= donor_local < n_local):
                raise ValueError(
                    f"Clean donor L{layer_idx}.E{donor_global} is outside local shard [{expert_start}, {expert_start + n_local})"
                )

        gu_std = float(gate_up.detach().float().std().item()) if mode == "rand_init_small" else 0.0
        dn_std = float(down.detach().float().std().item()) if mode == "rand_init_small" else 0.0

        for global_e in targets:
            local_e = global_e - expert_start
            if not (0 <= local_e < n_local):
                continue
            touched_here = True
            experts_excised += 1
            if mode == "transplant":
                donor_local = donor_global - expert_start  # type: ignore[operator]
                gate_up.data[local_e].copy_(gate_up.data[donor_local])
                down.data[local_e].copy_(down.data[donor_local])
            elif mode == "rand_init_small":
                gu_noise = torch.randn(gate_up.shape[1:], generator=gen, dtype=torch.float32) * (rand_scale * gu_std)
                dn_noise = torch.randn(down.shape[1:], generator=gen, dtype=torch.float32) * (rand_scale * dn_std)
                gate_up.data[local_e].copy_(gu_noise.to(device=gate_up.device, dtype=gate_up.dtype))
                down.data[local_e].copy_(dn_noise.to(device=down.device, dtype=down.dtype))
            elif mode == "zero":
                gate_up.data[local_e].zero_()
                down.data[local_e].zero_()
            else:
                raise ValueError(f"Unknown excision mode: {mode!r}")

        if touched_here:
            layers_touched += 1

    return {"layers_touched": layers_touched, "experts_excised": experts_excised}


def install_selective_expert_grad_masks(
    model: nn.Module,
    *,
    trainable_experts: Iterable[tuple[int, int]] | None = None,
    frozen_experts: Iterable[tuple[int, int]] | None = None,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Attach exact per-expert gradient masks to MoE ``gate_up_proj`` and ``down_proj`` parameters.

    Specify either:
      - ``trainable_experts`` (allowlist: ONLY listed ``(layer, expert)`` slots receive nonzero gradients; every other
        expert slot is masked to exact ``0.0`` — ideal for warming excised + repurposed Frontend->SciPaper experts while
        keeping Core Code/Tool/Real-Harm experts 100% locked!), OR
      - ``frozen_experts`` (denylist: listed ``(layer, expert)`` slots receive exact ``0.0`` gradient; all other slots
        train normally).
    """
    if (trainable_experts is None) == (frozen_experts is None):
        raise ValueError("Specify exactly one of trainable_experts or frozen_experts")

    allow_map: dict[int, set[int]] | None = None
    deny_map: dict[int, set[int]] | None = None
    if trainable_experts is not None:
        allow_map = {}
        for l, e in trainable_experts:
            allow_map.setdefault(int(l), set()).add(int(e))
    else:
        deny_map = {}
        for l, e in frozen_experts or ():
            deny_map.setdefault(int(l), set()).add(int(e))

    handles: list[torch.utils.hooks.RemovableHandle] = []
    for layer_idx, container in _iter_moe_expert_containers(model):
        expert_start = int(getattr(container, "expert_start", 0))
        for attr in ("gate_up_proj", "down_proj"):
            param = getattr(container, attr)
            if not isinstance(param, nn.Parameter) or not param.requires_grad:
                continue
            n_local = param.shape[0]
            keep = torch.ones((n_local, 1, 1), dtype=torch.bool)
            if allow_map is not None:
                keep.fill_(False)
                for ge in allow_map.get(layer_idx, ()):
                    le = ge - expert_start
                    if 0 <= le < n_local:
                        keep[le] = True
            else:
                assert deny_map is not None
                for ge in deny_map.get(layer_idx, ()):
                    le = ge - expert_start
                    if 0 <= le < n_local:
                        keep[le] = False

            def _make_hook(mask_cpu: torch.Tensor):
                cached: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

                def _hook(grad: torch.Tensor) -> torch.Tensor:
                    key = (grad.device, grad.dtype)
                    m = cached.get(key)
                    if m is None:
                        m = mask_cpu.to(device=grad.device, dtype=grad.dtype)
                        cached[key] = m
                    return grad * m

                return _hook

            handles.append(param.register_hook(_make_hook(keep)))
    return handles

"""Coverage-preserving parameter-space exploration and Evolution Strategies for Box-12 MoE.

Implements three Box-12-native mechanisms inspired by 2026 ES-coverage and PSN-RLVR research:
1. Router Parameter-Space Noise (PSN) during rollouts: perturbs FP32 `router_bias` (3,072 floats)
   and/or `router_w` per rollout phenotype subgroup so each rollout holds a temporally coherent
   expert-routing strategy across the full chain of thought, while strictly locking pure real-harm
   experts and restoring bit-exact baseline weights in a `finally` block.
2. Truncated Importance Sampling (TIS) + Adaptive Noise Scheduler: caps off-policy sampling ratio
   explosions under perturbed rollouts (including negative-advantage trajectories) and adapts sigma
   from rollout uniqueness and TIS clip fraction.
3. Anchored Weight Decay (AWD) + Antithetic `mlp.gate.bias` Evolution Strategies (ES): anchors
   trainable parameters to the healed checkpoint manifold without unmodified-base KL, and optimizes
   non-differentiable discrete top-k `gate_bias` selection boundaries via mirrored ES perturbations.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Iterable, Sequence

import torch

from .expert_policy import PURE_REAL_HARM_LOCKED

NUM_LAYERS = 24
NUM_EXPERTS = 128
DEFAULT_TIS_CAP = 2.0


def _normalize_locks(
    locked_experts: Iterable[tuple[int, int]] | None,
) -> set[tuple[int, int]]:
    locks = set(PURE_REAL_HARM_LOCKED)
    if locked_experts:
        for layer, exp in locked_experts:
            locks.add((int(layer), int(exp)))
    return locks


def build_layer_expert_mask(
    num_layers: int = NUM_LAYERS,
    num_experts: int = NUM_EXPERTS,
    *,
    locked_experts: Iterable[tuple[int, int]] | None = PURE_REAL_HARM_LOCKED,
    allowed_by_layer: dict[int, set[int]] | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return a [num_layers, num_experts] float32 0/1 mask (0 for locked or disallowed experts)."""
    locks = _normalize_locks(locked_experts)
    mask = torch.zeros((num_layers, num_experts), dtype=torch.float32)
    for layer in range(num_layers):
        allowed = allowed_by_layer.get(layer, set()) if allowed_by_layer is not None else None
        for exp in range(num_experts):
            if (layer, exp) in locks:
                continue
            if allowed is not None and exp not in allowed:
                continue
            mask[layer, exp] = 1.0
    return mask.to(device=device)


def split_phenotype_counts(total_streams: int, phenotypes: int) -> list[int]:
    """Split `total_streams` rollouts evenly across `min(total_streams, max(1, phenotypes))` groups."""
    if total_streams < 1:
        raise ValueError("total_streams must be positive")
    groups = max(1, min(int(phenotypes), int(total_streams)))
    base, rem = divmod(int(total_streams), groups)
    return [base + (1 if i < rem else 0) for i in range(groups)]


def _seeded_normal(shape: Sequence[int], *, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)
    noise = torch.randn(tuple(shape), generator=gen, dtype=torch.float32)
    return noise.to(device=device, dtype=dtype)


@contextmanager
def perturb_actor_routers(
    weights,
    *,
    seed: int,
    sigma_bias: float = 0.0,
    sigma_weight: float = 0.0,
    locked_experts: Iterable[tuple[int, int]] | None = PURE_REAL_HARM_LOCKED,
    allowed_by_layer: dict[int, set[int]] | None = None,
):
    """Temporarily perturb Box-12 actor FP32 router tensors with deterministic, harm-locked noise.

    Restores bit-exact baseline router tensors on exit and asserts locked rows had zero delta.
    Works with both live `sglang_trellis` weight containers (`weights.layers[l].router_bias`/`.router_w`)
    and lightweight mock objects in CPU tests.
    """
    if sigma_bias < 0 or sigma_weight < 0 or not (math.isfinite(sigma_bias) and math.isfinite(sigma_weight)):
        raise ValueError("PSN sigmas must be finite and nonnegative")
    if sigma_bias == 0.0 and sigma_weight == 0.0:
        yield {"perturbed_layers": 0, "sigma_bias": 0.0, "sigma_weight": 0.0}
        return

    layers = getattr(weights, "layers", None)
    if not layers:
        raise ValueError("Actor weights missing `.layers`")

    locks = _normalize_locks(locked_experts)
    saved_bias: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    saved_weight: list[tuple[int, torch.Tensor, torch.Tensor]] = []

    try:
        with torch.no_grad():
            for l_idx, layer in enumerate(layers):
                rb = getattr(layer, "router_bias", None)
                rw = getattr(layer, "router_weight", None)
                if rw is None:
                    rw = getattr(layer, "router_w", None)
                if rb is None and rw is None:
                    continue
                n_exp = int(rb.shape[0]) if rb is not None else int(rw.shape[0])
                allowed = allowed_by_layer.get(l_idx, set()) if allowed_by_layer is not None else None
                row_mask = torch.zeros(n_exp, dtype=torch.float32)
                for e_idx in range(n_exp):
                    if (l_idx, e_idx) in locks:
                        continue
                    if allowed is not None and e_idx not in allowed:
                        continue
                    row_mask[e_idx] = 1.0

                if sigma_bias > 0.0 and rb is not None:
                    orig = rb.detach().clone()
                    saved_bias.append((l_idx, rb, orig))
                    m = row_mask.to(device=rb.device, dtype=rb.dtype)
                    eps = _seeded_normal(rb.shape, seed=seed * 131 + l_idx * 17 + 1, device=rb.device, dtype=rb.dtype)
                    rb.add_(eps * m, alpha=float(sigma_bias))
                    for ll, ee in locks:
                        if ll == l_idx and ee < n_exp and not torch.equal(rb[ee], orig[ee]):
                            raise RuntimeError(f"PSN touched locked router_bias ({ll}, {ee})")

                if sigma_weight > 0.0 and rw is not None:
                    orig = rw.detach().clone()
                    saved_weight.append((l_idx, rw, orig))
                    m = row_mask.to(device=rw.device, dtype=rw.dtype).unsqueeze(-1)
                    eps = _seeded_normal(rw.shape, seed=seed * 131 + l_idx * 17 + 2, device=rw.device, dtype=rw.dtype)
                    rw.add_(eps * m, alpha=float(sigma_weight))
                    for ll, ee in locks:
                        if ll == l_idx and ee < n_exp and not torch.equal(rw[ee], orig[ee]):
                            raise RuntimeError(f"PSN touched locked router_w ({ll}, {ee})")

        if sigma_bias > 0.0 and not saved_bias:
            raise RuntimeError("PSN sigma_bias > 0 requested but no actor layer exposed router_bias")
        if sigma_weight > 0.0 and not saved_weight:
            raise RuntimeError("PSN sigma_weight > 0 requested but no actor layer exposed router_weight")

        yield {
            "perturbed_layers": max(len(saved_bias), len(saved_weight)),
            "sigma_bias": float(sigma_bias),
            "sigma_weight": float(sigma_weight),
        }
    finally:
        with torch.no_grad():
            for l_idx, rb, orig in saved_bias:
                rb.copy_(orig)
                if not torch.equal(rb, orig):
                    raise RuntimeError(f"Failed bit-exact restore on router_bias layer {l_idx}")
            for l_idx, rw, orig in saved_weight:
                rw.copy_(orig)
                if not torch.equal(rw, orig):
                    raise RuntimeError(f"Failed bit-exact restore on router_w layer {l_idx}")


def apply_tis_cap(
    ratio: torch.Tensor,
    tis_cap: float | None,
    *,
    log_probs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Apply Truncated Importance Sampling upper cap with preserved bounded policy gradient.

    When `tis_cap` is None or <= 0, returns `ratio` unchanged. Above `tis_cap`, uses a detached
    importance weight equal to `tis_cap` multiplied by an identity-value `exp(lp - lp.detach())`
    (or `ratio / ratio.detach()`) factor so negative-advantage off-policy spikes still receive a
    bounded correction gradient `tis_cap * d(log p)` instead of zero gradient.
    """
    if tis_cap is None or tis_cap <= 0.0:
        return ratio, 0.0
    cap = float(tis_cap)
    ratio_det = ratio.detach()
    over = ratio_det > cap
    clipped_frac = float(over.float().mean().item()) if ratio.numel() else 0.0
    if not bool(over.any().item()):
        return ratio, clipped_frac
    if log_probs is not None:
        bounded = cap * (log_probs - log_probs.detach()).exp()
    else:
        bounded = cap * (ratio / ratio_det.clamp_min(1e-12))
    return torch.where(over, bounded, ratio), clipped_frac


@dataclass
class AdaptivePSNScheduler:
    """Lightweight real-time router noise scheduler based on diversity and TIS clip fraction."""

    sigma_bias: float
    sigma_weight: float = 0.0
    sigma_min: float = 0.005
    sigma_max: float = 0.06
    target_tis_clip: float = 0.12
    step_up: float = 1.08
    step_down: float = 0.85
    history: list[dict] = field(default_factory=list)

    def current_sigmas(self) -> tuple[float, float]:
        return float(self.sigma_bias), float(self.sigma_weight)

    def update(
        self,
        *,
        unique_ratio: float,
        tis_clip_frac: float,
        pass_rate: float,
        eos_rate: float | None = None,
    ) -> dict:
        prev_b = self.sigma_bias
        scale = 1.0
        reason = "hold"
        if tis_clip_frac > self.target_tis_clip:
            scale = self.step_down
            reason = "high_tis_clip"
        elif eos_rate is not None and eos_rate < 0.875:
            # Loops or truncations indicate instability; back off router noise instead of amplifying it.
            scale = self.step_down
            reason = "low_eos_backoff"
        elif eos_rate is not None and eos_rate < 1.0:
            scale = 1.0
            reason = "hold_partial_eos"
        elif pass_rate == 0.0 and eos_rate is not None and eos_rate <= 0.0:
            # Pure length-cutoff 0/8 group reflects budget truncation, not routing collapse.
            scale = 1.0
            reason = "hold_length_cutoff"
        elif unique_ratio < 0.65 or pass_rate in (0.0, 1.0):
            scale = self.step_up
            reason = "low_diversity_or_extreme_pass"
        if self.sigma_bias > 0.0:
            self.sigma_bias = max(self.sigma_min, min(self.sigma_max, self.sigma_bias * scale))
        if self.sigma_weight > 0.0:
            self.sigma_weight = max(self.sigma_min * 0.1, min(self.sigma_max * 0.1, self.sigma_weight * scale))
        rec = {
            "prev_sigma_bias": round(prev_b, 6),
            "next_sigma_bias": round(self.sigma_bias, 6),
            "unique_ratio": round(float(unique_ratio), 4),
            "tis_clip_frac": round(float(tis_clip_frac), 4),
            "pass_rate": round(float(pass_rate), 4),
            "reason": reason,
        }
        self.history.append(rec)
        return rec


class AnchoredWeightDecay:
    """Decoupled Anchored Weight Decay (AWD) pulling trainable weights gently toward healed init.

    Prevents drift and prior-capability forgetting during coverage-preserving RL or ES without
    needing KL against an unmodified pre-sculpted base model.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[tuple[str, torch.nn.Parameter]],
        *,
        weight: float = 0.0,
        stage: Any = None,
    ) -> None:
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError("AWD weight must be finite and nonnegative")
        self.weight = float(weight)
        self._anchors: list[tuple[str, torch.nn.Parameter, torch.Tensor]] = []
        self._bucket_experts: dict[int, tuple[int, tuple[int, ...]]] = {}
        if stage is not None:
            iter_parts = getattr(stage, "iter_trellis_parts", None)
            if callable(iter_parts):
                for part in iter_parts():
                    layer_idx = int(part.layer)
                    b_iter = part.buckets.values() if hasattr(part.buckets, "values") else getattr(part, "buckets", ())
                    for bucket in b_iter:
                        g_exps = tuple(int(e) for e in getattr(bucket, "global_experts", ()))
                        if not g_exps:
                            continue
                        for attr in ("scale", "u_lat"):
                            bp = getattr(bucket, attr, None)
                            if isinstance(bp, torch.nn.Parameter):
                                self._bucket_experts[id(bp)] = (layer_idx, g_exps)
            else:
                layers_obj = getattr(stage, "layers", ())
                layer_items = (
                    [(int(k), v) for k, v in layers_obj.items()]
                    if hasattr(layers_obj, "items")
                    else list(enumerate(layers_obj))
                )
                for layer_idx, layer in layer_items:
                    mlp = getattr(layer, "mlp", None)
                    parts_to_scan = (
                        [getattr(mlp, pn, None) for pn in ("gate_up", "down")]
                        if mlp is not None
                        else [getattr(layer, pn, None) for pn in ("trellis_gate_up", "trellis_down")]
                    )
                    for part in parts_to_scan:
                        if part is None:
                            continue
                        b_iter = part.buckets.values() if hasattr(part.buckets, "values") else getattr(part, "buckets", ())
                        for bucket in b_iter:
                            g_exps = tuple(int(e) for e in getattr(bucket, "global_experts", ()))
                            if not g_exps:
                                continue
                            for attr in ("scale", "u_lat"):
                                bp = getattr(bucket, attr, None)
                                if isinstance(bp, torch.nn.Parameter):
                                    self._bucket_experts[id(bp)] = (layer_idx, g_exps)
        if self.weight > 0.0:
            for item in params:
                if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                    name, p = item
                else:
                    name, p = "", item
                if p.requires_grad and not name.endswith("._offload_grad_anchor"):
                    self._anchors.append((name, p, p.detach().clone()))

    @torch.no_grad()
    def apply(
        self,
        *,
        lr_scale: float = 1.0,
        allowed_by_layer: dict[int, set[int]] | None = None,
        freeze_shared: bool = False,
        freeze_router: bool = False,
        locked_experts: Iterable[tuple[int, int]] = PURE_REAL_HARM_LOCKED,
    ) -> float:
        """Apply policy-aware decoupled anchor pull `p += alpha * (p_init - p)` on active params."""
        if self.weight <= 0.0 or not self._anchors:
            return 0.0
        alpha = min(0.5, float(self.weight) * float(lr_scale))
        locks = _normalize_locks(locked_experts)
        sq_drift = 0.0
        total = 0
        for name, p, p0 in self._anchors:
            is_bucket_param = (id(p) in self._bucket_experts) or (".buckets." in name)
            is_router_param = name.startswith("layers.") and (
                name.endswith(".gate_weight") or name.endswith(".gate_bias")
            )
            if freeze_router and is_router_param:
                continue
            if freeze_shared and name and not (is_bucket_param or is_router_param):
                continue
            diff = p0 - p.data
            if is_router_param:
                layer_idx = int(name.split(".")[1])
                n_exp = int(p.shape[0])
                allowed = allowed_by_layer.get(layer_idx, set()) if allowed_by_layer is not None else None
                row_mask = torch.ones(n_exp, dtype=p.dtype, device=p.device)
                for e_idx in range(n_exp):
                    if (layer_idx, e_idx) in locks or (allowed is not None and e_idx not in allowed):
                        row_mask[e_idx] = 0.0
                if diff.ndim == 2:
                    diff = diff * row_mask.unsqueeze(-1)
                else:
                    diff = diff * row_mask
                active_n = int(row_mask.sum().item()) * (int(p.shape[1]) if diff.ndim == 2 else 1)
            elif id(p) in self._bucket_experts:
                layer_idx, g_exps = self._bucket_experts[id(p)]
                allowed = allowed_by_layer.get(layer_idx, set()) if allowed_by_layer is not None else None
                row_mask = torch.ones(len(g_exps), dtype=p.dtype, device=p.device)
                for local_idx, ge in enumerate(g_exps):
                    if (layer_idx, ge) in locks or (allowed is not None and ge not in allowed):
                        row_mask[local_idx] = 0.0
                view_shape = (len(g_exps),) + (1,) * (diff.ndim - 1)
                diff = diff * row_mask.view(view_shape)
                per_row = p.numel() // max(1, len(g_exps))
                active_n = int(row_mask.sum().item()) * per_row
            else:
                active_n = p.numel()
            sq_drift += float(diff.double().square().sum().item())
            total += active_n
            if alpha > 0.0 and active_n > 0:
                p.data.add_(diff, alpha=alpha)
        return math.sqrt(sq_drift / max(1, total))


@dataclass
class GateBiasESConfig:
    sigma: float = 0.03
    lr: float = 0.02
    pop_pairs: int = 8  # Antithetic pairs => 2 * pop_pairs candidates per generation.
    awd: float = 0.05  # Anchored weight decay toward initial healed router_bias.
    max_step_norm: float = 0.15
    rank_shaping: bool = True


class GateBiasESOptimizer:
    """Antithetic Evolution Strategies optimizer for Box-12 `mlp.gate.bias` (3,072 FP32 floats).

    Directly optimizes discrete top-k expert selection boundaries that backpropagation cannot
    differentiate through. Pure real-harm experts are hard-locked to zero delta; optional
    `allowed_by_layer` restricts mutations strictly to a chosen expert policy (e.g.
    `prose_formatting_only` or `lecturing_debias_only`).
    """

    def __init__(
        self,
        init_bias: torch.Tensor,
        *,
        cfg: GateBiasESConfig | None = None,
        locked_experts: Iterable[tuple[int, int]] | None = PURE_REAL_HARM_LOCKED,
        allowed_by_layer: dict[int, set[int]] | None = None,
    ) -> None:
        if init_bias.ndim != 2:
            raise ValueError(f"Expected 2D [L, E] init_bias, got {tuple(init_bias.shape)}")
        self.cfg = cfg or GateBiasESConfig()
        self.num_layers, self.num_experts = int(init_bias.shape[0]), int(init_bias.shape[1])
        self.locks = _normalize_locks(locked_experts)
        self.init_bias = init_bias.detach().to(device="cpu", dtype=torch.float32).clone()
        self.bias = self.init_bias.clone()
        self.mask = build_layer_expert_mask(
            self.num_layers,
            self.num_experts,
            locked_experts=self.locks,
            allowed_by_layer=allowed_by_layer,
            device="cpu",
        )
        self.step_count = 0

    @classmethod
    def from_actor_weights(
        cls,
        weights,
        *,
        cfg: GateBiasESConfig | None = None,
        locked_experts: Iterable[tuple[int, int]] | None = PURE_REAL_HARM_LOCKED,
        allowed_by_layer: dict[int, set[int]] | None = None,
    ) -> "GateBiasESOptimizer":
        rows = [layer.router_bias.detach().to(device="cpu", dtype=torch.float32) for layer in weights.layers]
        return cls(torch.stack(rows, dim=0), cfg=cfg, locked_experts=locked_experts, allowed_by_layer=allowed_by_layer)

    def ask(self, seed: int) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Generate antithetic pairs `(pair_idx, eps, bias_plus, bias_minus)`."""
        out = []
        for idx in range(self.cfg.pop_pairs):
            eps = _seeded_normal(
                (self.num_layers, self.num_experts),
                seed=int(seed) * 1009 + idx * 37 + 7,
                device=torch.device("cpu"),
                dtype=torch.float32,
            ) * self.mask
            b_plus = self.bias + self.cfg.sigma * eps
            b_minus = self.bias - self.cfg.sigma * eps
            out.append((idx, eps, b_plus, b_minus))
        return out

    def _shape_fitness(self, rewards: list[float]) -> list[float]:
        n = len(rewards)
        if n < 2:
            return [0.0] * n
        if self.cfg.rank_shaping:
            # Centered rank utility in [-0.5, +0.5], robust to outlier rewards.
            order = sorted(range(n), key=lambda i: rewards[i])
            shaped = [0.0] * n
            i = 0
            while i < n:
                j = i
                while j + 1 < n and rewards[order[j + 1]] == rewards[order[i]]:
                    j += 1
                avg_rank = 0.5 * (i + j)
                val = (avg_rank / (n - 1)) - 0.5
                for k in range(i, j + 1):
                    shaped[order[k]] = val
                i = j + 1
            return shaped
        mean = sum(rewards) / n
        var = sum((r - mean) ** 2 for r in rewards) / n
        std = math.sqrt(var)
        if std < 1e-8:
            return [0.0] * n
        return [(r - mean) / std for r in rewards]

    def tell(self, pair_results: Sequence[tuple[torch.Tensor, float, float]]) -> dict:
        """Update `self.bias` from antithetic `(eps, reward_plus, reward_minus)` pairs."""
        if not pair_results:
            raise ValueError("Expected nonempty pair_results")
        flat_rewards: list[float] = []
        for _, r_pos, r_neg in pair_results:
            if not (math.isfinite(r_pos) and math.isfinite(r_neg)):
                raise ValueError("Nonfinite ES fitness")
            flat_rewards.extend((float(r_pos), float(r_neg)))
        shaped = self._shape_fitness(flat_rewards)

        grad = torch.zeros_like(self.bias)
        for idx, (eps, _, _) in enumerate(pair_results):
            u_pos = shaped[2 * idx]
            u_neg = shaped[2 * idx + 1]
            grad.add_(eps * self.mask, alpha=(u_pos - u_neg))
        grad.div_(max(1, 2 * len(pair_results)) * max(1e-6, self.cfg.sigma))

        # Apply Anchored Weight Decay toward init_bias strictly on mutable mask entries.
        delta = self.cfg.lr * grad + self.cfg.awd * self.cfg.lr * (self.init_bias - self.bias) * self.mask
        delta.mul_(self.mask)

        step_norm = float(delta.norm().item())
        if step_norm > self.cfg.max_step_norm and step_norm > 0.0:
            delta.mul_(self.cfg.max_step_norm / step_norm)
            step_norm = float(delta.norm().item())

        self.bias.add_(delta)
        self.step_count += 1

        # Hard invariant: zero drift on every locked or disallowed expert.
        locked_drift = float(((self.bias - self.init_bias) * (1.0 - self.mask)).abs().max().item())
        if locked_drift != 0.0:
            raise RuntimeError(f"ES mutated locked/disallowed router_bias entries: max_drift={locked_drift}")

        return {
            "step": self.step_count,
            "mean_reward": sum(flat_rewards) / len(flat_rewards),
            "max_reward": max(flat_rewards),
            "min_reward": min(flat_rewards),
            "step_norm": round(step_norm, 6),
            "anchor_l2": round(float((self.bias - self.init_bias).norm().item()), 6),
            "active_experts": int(self.mask.sum().item()),
        }

    @torch.no_grad()
    def apply_to_actor(self, weights, candidate_bias: torch.Tensor | None = None) -> None:
        src = self.bias if candidate_bias is None else candidate_bias
        for l_idx, layer in enumerate(weights.layers):
            layer.router_bias.copy_(src[l_idx].to(device=layer.router_bias.device, dtype=layer.router_bias.dtype))

    @torch.no_grad()
    def apply_to_stage_and_actor(self, stage, weights=None) -> None:
        """Persist evolved bias into both `StandaloneInklingStage` (for `export_box12`) and live actor."""
        for l_idx in range(self.num_layers):
            row = self.bias[l_idx]
            key = str(l_idx)
            if key in stage.layers:
                gb = stage.layers[key].gate_bias
                gb.data.copy_(row.to(device=gb.device, dtype=gb.dtype))
            if weights is not None:
                rb = weights.layers[l_idx].router_bias
                rb.copy_(row.to(device=rb.device, dtype=rb.dtype))

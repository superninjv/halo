"""MoE Expert Interpretability, Causal Ablation, Selective Expert Freezing, and Router Anchor.

Designed for sparse MoE architectures with zero or non-zero shared experts, including
looped-core architectures like ``Inkling-2-Mini`` (24 layers x 128 routed experts, top-8,
``n_shared_experts=0``, core layers 6..17 looped across 3 recurrent passes per token),
``Inkling-2-Small``, standard HuggingFace MoE models (Mixtral / QwenMoE / DeepSeek-MoE),
and Trellis-quantized MoE checkpoints (``posttrain/trellis_runtime.py``).

Capabilities:
1. **Pass-Aware Expert Attribution (``MoEExpertAtlas``):** Hooks MoE routers without patching
   model source code, tracking ``(domain, layer_idx, pass_idx, expert_id)`` hard selection counts,
   normalized routing mass, mean logits, mutual information ``I(Domain; Expert)``, domain lift,
   code-vs-prose log-ratio specificity, cross-domain overlap matrices, and recurrent pass-0/1/2 shifts.
2. **Causal Expert Intervention (``causal_expert_intervention``):** Temporarily ablates
   (``scale=0.0``), dampens, or boosts any target set of ``(layer, expert)`` or
   ``(layer, pass_idx, expert)`` tuples to verify causal double-dissociation (e.g., ablating
   prose-dominant experts degrades prose while leaving code intact, and vice versa).
3. **Selective Expert Freezing (``ExpertFreezeController``):** Freezes protected (e.g. prose)
   experts via zero-overhead gradient masks across 3D expert banks (``Inkling2Experts``),
   ``nn.ModuleList`` experts, router gate rows, and Trellis STE latent buckets (``TrellisMoEPart``),
   preventing catastrophic prose degradation during code RLVR.
4. **Router-Distribution Anchor & Drift Tracking (``capture_router_probs``, ``router_forward_kl``,
   ``compare_before_after_routing``):** Anchors router probability distributions on reference
   prose passages (mass-covering forward-KL) and logs BEFORE-vs-AFTER router Jensen-Shannon drift.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.")


@dataclasses.dataclass(frozen=True)
class DiscoveredRouter:
    """Metadata describing one MoE router module discovered in a PyTorch model."""

    layer_idx: int
    name: str
    module: nn.Module
    num_experts: int
    top_k: int


def _infer_layer_idx(name: str, fallback: int) -> int:
    m = _LAYER_INDEX_RE.search(name)
    return int(m.group(1)) if m is not None else fallback


def _infer_router_meta(module: nn.Module, name: str = "") -> tuple[int, int] | None:
    """Return ``(num_experts, top_k)`` if ``module`` looks like an MoE router (NOT an expert bank), else ``None``."""
    cls_name = module.__class__.__name__.lower()
    if "experts" in cls_name or name.endswith(".experts") or hasattr(module, "gate_up_proj") or hasattr(module, "down_proj"):
        return None
    is_router_cls = any(tok in cls_name for tok in ("router", "moegate", "topkgate"))
    num_experts = (
        getattr(module, "num_experts", None)
        or getattr(module, "n_routed_experts", None)
        or getattr(module, "num_local_experts", None)
    )
    top_k = (
        getattr(module, "top_k", None)
        or getattr(module, "num_experts_per_tok", None)
        or getattr(module, "k", None)
    )
    if num_experts is None and is_router_cls:
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.ndim == 2:
            num_experts = int(weight.shape[0])
    if num_experts is None:
        return None
    # Non-router-named modules must explicitly carry top_k (avoids matching generic MoE container blocks).
    if not is_router_cls and top_k is None:
        return None
    if top_k is None:
        top_k = min(2, int(num_experts))
    return int(num_experts), int(top_k)


def discover_moe_routers(
    model: nn.Module,
    *,
    router_name_suffixes: tuple[str, ...] = (".mlp.gate", ".block_sparse_moe.gate", ".moe.gate", ".mlp.router", ".router", ".gate"),
) -> list[DiscoveredRouter]:
    """Discover all MoE router modules in ``model`` in stable layer order.

    Supports ``Inkling2TopKRouter``, ``Inkling2Loop`` routers, HF Mixtral/QwenMoE/DeepSeek
    routers, and custom ``nn.Linear`` gates ending in ``mlp.gate`` / ``moe.gate``.
    """
    found: list[DiscoveredRouter] = []
    seen_ids: set[int] = set()
    for name, mod in model.named_modules():
        if not name or id(mod) in seen_ids:
            continue
        meta = _infer_router_meta(mod, name=name)
        if meta is None:
            # Fallback: nn.Linear gate directly under an MoE / MLP block (e.g., Mixtral/Qwen2Moe).
            if isinstance(mod, nn.Linear) and any(name.endswith(sfx) for sfx in router_name_suffixes):
                parent_name = name.rsplit(".", 1)[0]
                parent = model.get_submodule(parent_name) if parent_name else model
                if hasattr(parent, "experts") or "moe" in parent.__class__.__name__.lower():
                    top_k = int(
                        getattr(parent, "top_k", None)
                        or getattr(parent, "num_experts_per_tok", None)
                        or getattr(getattr(model, "config", None), "num_experts_per_tok", 2)
                    )
                    meta = (int(mod.out_features), top_k)
        if meta is None:
            continue
        # Skip parent wrapper modules that themselves contain a child router.
        if any(
            child is not mod and _infer_router_meta(child) is not None
            for child in mod.modules()
        ):
            continue
        seen_ids.add(id(mod))
        layer_idx = _infer_layer_idx(name, len(found))
        found.append(
            DiscoveredRouter(
                layer_idx=layer_idx,
                name=name,
                module=mod,
                num_experts=meta[0],
                top_k=meta[1],
            )
        )
    found.sort(key=lambda r: (r.layer_idx, r.name))
    return found


def parse_router_output(
    output: Any,
    *,
    num_experts: int,
    top_k: int,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Normalize any MoE router output into ``(logits | None, weights [T, K], indices [T, K])``.

    Handles:
    - ``Inkling2TopKRouter``: ``(logits [T, E], weights [T, K], indices [T, K])``
    - ``(weights [T, K], indices [T, K])`` or ``(indices [T, K], weights [T, K])``
    - Raw ``logits [T, E]`` (applies softmax + top-k).
    """
    if isinstance(output, torch.Tensor):
        logits = output.reshape(-1, output.shape[-1])
        probs = F.softmax(logits.float(), dim=-1)
        weights, indices = torch.topk(probs, k=min(top_k, logits.shape[-1]), dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        return logits, weights, indices

    if not isinstance(output, (tuple, list)):
        raise TypeError(f"Unsupported router output type: {type(output).__name__}")

    tensors = [t for t in output if isinstance(t, torch.Tensor)]
    logits: torch.Tensor | None = None
    indices: torch.Tensor | None = None
    weights: torch.Tensor | None = None

    for t in tensors:
        if t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            indices = t.reshape(-1, t.shape[-1])
        elif t.ndim >= 2 and t.shape[-1] == num_experts and logits is None:
            logits = t.reshape(-1, num_experts)
        elif t.is_floating_point() and weights is None:
            weights = t.reshape(-1, t.shape[-1])

    if indices is None or weights is None:
        if logits is not None:
            probs = F.softmax(logits.float(), dim=-1)
            w_tk, idx_tk = torch.topk(probs, k=min(top_k, logits.shape[-1]), dim=-1)
            w_tk = w_tk / w_tk.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            return logits, w_tk, idx_tk
        raise ValueError(f"Could not parse router output shapes {[tuple(t.shape) for t in tensors]}")

    return logits, weights, indices


@dataclasses.dataclass
class _LayerPassStats:
    """Running CPU fp64 accumulators for one ``(domain, layer_idx, pass_idx)`` cell."""

    num_experts: int
    tokens: int = 0
    hits: torch.Tensor = dataclasses.field(init=False)
    mass: torch.Tensor = dataclasses.field(init=False)
    prob_sum: torch.Tensor = dataclasses.field(init=False)
    has_probs: bool = False

    def __post_init__(self) -> None:
        self.hits = torch.zeros(self.num_experts, dtype=torch.float64)
        self.mass = torch.zeros(self.num_experts, dtype=torch.float64)
        self.prob_sum = torch.zeros(self.num_experts, dtype=torch.float64)

    def update(
        self,
        indices: torch.Tensor,
        weights: torch.Tensor,
        logits: torch.Tensor | None,
        token_mask: torch.Tensor | None = None,
    ) -> None:
        idx = indices.detach().to(torch.long)
        w = weights.detach().float()
        t_count = idx.shape[0]
        if token_mask is not None:
            flat_mask = token_mask.detach().reshape(-1).bool().to(idx.device)
            if flat_mask.shape[0] == t_count:
                idx = idx[flat_mask]
                w = w[flat_mask]
                if logits is not None:
                    logits = logits.detach()[flat_mask]
        if idx.shape[0] == 0:
            return
        self.tokens += int(idx.shape[0])
        flat_idx = idx.reshape(-1).cpu()
        flat_w = w.reshape(-1).double().cpu()
        valid = (flat_idx >= 0) & (flat_idx < self.num_experts)
        flat_idx = flat_idx[valid]
        flat_w = flat_w[valid]
        ones = torch.ones_like(flat_w)
        self.hits.scatter_add_(0, flat_idx, ones)
        self.mass.scatter_add_(0, flat_idx, flat_w)
        if logits is not None:
            probs = F.softmax(logits.detach().float(), dim=-1).sum(dim=0).double().cpu()
            if probs.shape[0] == self.num_experts:
                self.prob_sum.add_(probs)
                self.has_probs = True

    def mass_distribution(self) -> torch.Tensor:
        total = float(self.mass.sum().item())
        if total > 0.0:
            return self.mass / total
        h_total = float(self.hits.sum().item())
        if h_total > 0.0:
            return self.hits / h_total
        return torch.full((self.num_experts,), 1.0 / max(1, self.num_experts), dtype=torch.float64)

    def hit_rate(self) -> torch.Tensor:
        return self.hits / max(1, self.tokens)

    def mean_probs(self) -> torch.Tensor:
        if self.has_probs and self.tokens > 0:
            return self.prob_sum / float(self.tokens)
        return self.mass_distribution()


class MoEExpertAtlas:
    """Pass-aware MoE router attribution recorder and interpretability analyzer.

    Usage::

        atlas = MoEExpertAtlas(model)
        with atlas.record("prose", token_mask=mask):
            model(input_ids=ids, attention_mask=attn)
        with atlas.record("code_rust", token_mask=mask):
            model(input_ids=ids2, attention_mask=attn2)
        summary = atlas.summarize(code_domains=("code_rust",), prose_domains=("prose",))
    """

    def __init__(self, model: nn.Module, *, routers: Sequence[DiscoveredRouter] | None = None) -> None:
        self.model = model
        self.routers: list[DiscoveredRouter] = list(routers) if routers is not None else discover_moe_routers(model)
        if not self.routers:
            raise ValueError("No MoE routers discovered in model; pass explicit `routers=` if using custom modules.")
        self._num_experts_by_layer: dict[int, int] = {r.layer_idx: r.num_experts for r in self.routers}
        # stats[domain][(layer_idx, pass_idx)] -> _LayerPassStats
        self._stats: dict[str, dict[tuple[int, int], _LayerPassStats]] = {}

    @property
    def domains(self) -> list[str]:
        return sorted(self._stats.keys())

    @property
    def layer_indices(self) -> list[int]:
        return sorted({r.layer_idx for r in self.routers})

    @contextlib.contextmanager
    def record(
        self,
        domain: str,
        *,
        token_mask: torch.Tensor | None = None,
    ) -> Iterator[None]:
        """Record all router selections during one forward pass (or sequence of identical-pass forwards).

        Automatically tracks ``pass_idx`` per layer within a single forward call (so Inkling-2-Mini's
        3-pass recurrent core layers 6..17 record ``pass_idx = 0, 1, 2`` cleanly). Call ``with atlas.record(...)``
        once per forward call so ``pass_idx`` resets between examples.
        """
        domain_bucket = self._stats.setdefault(domain, {})
        pass_counters: dict[int, int] = {}
        handles: list[Any] = []

        def _reset_passes(_mod: nn.Module, _inputs: Any) -> None:
            pass_counters.clear()

        handles.append(self.model.register_forward_pre_hook(_reset_passes))

        def _make_hook(router: DiscoveredRouter):
            def _hook(_mod: nn.Module, _inputs: Any, output: Any) -> None:
                p_idx = pass_counters.get(router.layer_idx, 0)
                pass_counters[router.layer_idx] = p_idx + 1
                logits, weights, indices = parse_router_output(
                    output, num_experts=router.num_experts, top_k=router.top_k
                )
                key = (router.layer_idx, p_idx)
                cell = domain_bucket.get(key)
                if cell is None:
                    cell = _LayerPassStats(router.num_experts)
                    domain_bucket[key] = cell
                cell.update(indices, weights, logits, token_mask=token_mask)

            return _hook

        for r in self.routers:
            handles.append(r.module.register_forward_hook(_make_hook(r)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    def layer_pass_keys(self, domains: Sequence[str] | None = None) -> list[tuple[int, int]]:
        doms = list(domains) if domains is not None else self.domains
        keys: set[tuple[int, int]] = set()
        for d in doms:
            keys.update(self._stats.get(d, {}).keys())
        return sorted(keys)

    def pooled_layer_distribution(self, domains: Sequence[str], layer_idx: int, *, pass_idx: int | None = None) -> torch.Tensor:
        """Aggregate normalized routing mass ``[E]`` over ``domains`` at ``layer_idx`` (all passes or one pass)."""
        n_exp = self._num_experts_by_layer[layer_idx]
        total_mass = torch.zeros(n_exp, dtype=torch.float64)
        for d in domains:
            for (l_i, p_i), cell in self._stats.get(d, {}).items():
                if l_i != layer_idx:
                    continue
                if pass_idx is not None and p_i != pass_idx:
                    continue
                total_mass.add_(cell.mass)
        s = float(total_mass.sum().item())
        if s <= 0.0:
            return torch.full((n_exp,), 1.0 / max(1, n_exp), dtype=torch.float64)
        return total_mass / s

    def mutual_information(self, layer_idx: int, pass_idx: int, domains: Sequence[str] | None = None) -> float:
        """Compute specialization mutual information ``I(Domain; Expert)`` in bits at ``(layer_idx, pass_idx)``."""
        doms = [d for d in (domains if domains is not None else self.domains) if (layer_idx, pass_idx) in self._stats.get(d, {})]
        if len(doms) < 2:
            return 0.0
        dists = torch.stack([self._stats[d][(layer_idx, pass_idx)].mass_distribution() for d in doms], dim=0)
        p_d = 1.0 / len(doms)
        p_e = dists.mean(dim=0).clamp_min(1e-12)
        mi = 0.0
        for row in dists:
            nz = row > 1e-12
            if bool(nz.any()):
                mi += float((p_d * row[nz] * torch.log2(row[nz] / p_e[nz])).sum().item())
        return max(0.0, mi)

    def domain_overlap_matrix(self, domains: Sequence[str] | None = None) -> dict[str, dict[str, float]]:
        """Mean across ``(layer, pass)`` cosine similarity of expert routing distributions between every domain pair."""
        doms = list(domains) if domains is not None else self.domains
        keys = self.layer_pass_keys(doms)
        out: dict[str, dict[str, float]] = {d: {} for d in doms}
        for d1 in doms:
            for d2 in doms:
                sims: list[float] = []
                for k in keys:
                    c1 = self._stats.get(d1, {}).get(k)
                    c2 = self._stats.get(d2, {}).get(k)
                    if c1 is None or c2 is None:
                        continue
                    v1 = c1.mass_distribution()
                    v2 = c2.mass_distribution()
                    denom = float(v1.norm().item() * v2.norm().item())
                    sims.append(float((v1 * v2).sum().item() / denom) if denom > 0.0 else 0.0)
                out[d1][d2] = round(sum(sims) / max(1, len(sims)), 4)
        return out

    def pass_shift_report(self, domains: Sequence[str] | None = None) -> dict[str, dict[int, list[float]]]:
        """For looped layers (multiple ``pass_idx``), compute JS divergence from Pass 0 to Pass ``p``."""
        doms = list(domains) if domains is not None else self.domains
        report: dict[str, dict[int, list[float]]] = {}
        for d in doms:
            by_layer: dict[int, list[int]] = {}
            for l_i, p_i in self._stats.get(d, {}):
                by_layer.setdefault(l_i, []).append(p_i)
            d_rep: dict[int, list[float]] = {}
            for l_i, passes in sorted(by_layer.items()):
                passes = sorted(passes)
                if len(passes) < 2:
                    continue
                p0 = self._stats[d][(l_i, passes[0])].mass_distribution()
                shifts = []
                for p_i in passes[1:]:
                    pk = self._stats[d][(l_i, p_i)].mass_distribution()
                    shifts.append(round(jensen_shannon_bits(p0, pk), 4))
                d_rep[l_i] = shifts
            if d_rep:
                report[d] = d_rep
        return report

    def contrast_experts(
        self,
        *,
        positive_domains: Sequence[str],
        negative_domains: Sequence[str],
        top_k: int = 16,
        eps: float = 1e-4,
    ) -> list[dict[str, Any]]:
        """Rank ``(layer, expert)`` pairs by ``log((p_pos + eps) / (p_neg + eps))`` and excess routing mass."""
        rows: list[dict[str, Any]] = []
        for l_i in self.layer_indices:
            p_pos = self.pooled_layer_distribution(positive_domains, l_i)
            p_neg = self.pooled_layer_distribution(negative_domains, l_i)
            log_ratio = torch.log((p_pos + eps) / (p_neg + eps))
            excess = p_pos - p_neg
            for e_i in range(p_pos.shape[0]):
                pos_v = float(p_pos[e_i].item())
                neg_v = float(p_neg[e_i].item())
                rows.append(
                    {
                        "layer": l_i,
                        "expert": e_i,
                        "pos_mass": round(pos_v, 6),
                        "neg_mass": round(neg_v, 6),
                        "lift": round((pos_v + eps) / (neg_v + eps), 3),
                        "log_ratio": round(float(log_ratio[e_i].item()), 4),
                        "excess_mass": round(float(excess[e_i].item()), 6),
                    }
                )
        rows.sort(key=lambda r: (r["excess_mass"], r["log_ratio"]), reverse=True)
        return rows[:top_k]

    def select_protected_experts(
        self,
        *,
        protect_domains: Sequence[str],
        train_domains: Sequence[str],
        max_fraction_per_layer: float = 0.15,
        min_protect_lift: float = 1.5,
        min_protect_mass_ratio: float = 0.5,
        eps: float = 1e-5,
    ) -> dict[int, list[int]]:
        """Select per-layer experts strongly specialized for ``protect_domains`` over ``train_domains``.

        An expert ``e`` in layer ``L`` is protected if:
        - ``(p_protect(e) + eps) / (p_train(e) + eps) >= min_protect_lift``, AND
        - ``p_protect(e) >= min_protect_mass_ratio / num_experts`` (not a dead/rare noise expert),
        capped at ``max(1, floor(max_fraction_per_layer * num_experts))`` highest-excess experts per layer.
        """
        protected: dict[int, list[int]] = {}
        for l_i in self.layer_indices:
            p_prot = self.pooled_layer_distribution(protect_domains, l_i)
            p_train = self.pooled_layer_distribution(train_domains, l_i)
            n_exp = int(p_prot.shape[0])
            mass_floor = min_protect_mass_ratio / max(1, n_exp)
            cap = max(1, int(math.floor(max_fraction_per_layer * n_exp)))
            cands: list[tuple[float, int]] = []
            for e_i in range(n_exp):
                pv = float(p_prot[e_i].item())
                tv = float(p_train[e_i].item())
                lift = (pv + eps) / (tv + eps)
                if pv >= mass_floor and lift >= min_protect_lift:
                    cands.append((pv - tv, e_i))
            cands.sort(key=lambda x: x[0], reverse=True)
            chosen = sorted(e_i for _, e_i in cands[:cap])
            if chosen:
                protected[l_i] = chosen
        return protected

    def summarize(
        self,
        *,
        code_domains: Sequence[str] = (),
        prose_domains: Sequence[str] = (),
        top_k: int = 12,
    ) -> dict[str, Any]:
        """Build a compact JSON-serializable interpretability report."""
        keys = self.layer_pass_keys()
        mi_by_lp = {f"L{l_i}.P{p_i}": round(self.mutual_information(l_i, p_i), 4) for l_i, p_i in keys}
        summary: dict[str, Any] = {
            "num_routers": len(self.routers),
            "domains": self.domains,
            "layer_pass_mi_bits": mi_by_lp,
            "mean_mi_bits": round(sum(mi_by_lp.values()) / max(1, len(mi_by_lp)), 4),
            "domain_cosine_overlap": self.domain_overlap_matrix(),
            "loop_pass_js_shift_bits": self.pass_shift_report(),
        }
        if prose_domains and code_domains:
            summary["top_prose_experts"] = self.contrast_experts(
                positive_domains=prose_domains, negative_domains=code_domains, top_k=top_k
            )
            summary["top_code_experts"] = self.contrast_experts(
                positive_domains=code_domains, negative_domains=prose_domains, top_k=top_k
            )
            summary["recommended_prose_freeze_mask"] = self.select_protected_experts(
                protect_domains=prose_domains, train_domains=code_domains
            )
        return summary

    def snapshot_distributions(self) -> dict[str, dict[str, list[float]]]:
        """Export exact per-domain, per-(layer, pass) routing distributions for BEFORE-vs-AFTER comparison."""
        snap: dict[str, dict[str, list[float]]] = {}
        for d, cells in sorted(self._stats.items()):
            snap[d] = {f"L{l_i}.P{p_i}": cell.mass_distribution().tolist() for (l_i, p_i), cell in sorted(cells.items())}
        return snap


def jensen_shannon_bits(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> float:
    """Symmetric Jensen-Shannon divergence in bits in ``[0, 1]``."""
    p_c = p.double().clamp_min(0.0)
    q_c = q.double().clamp_min(0.0)
    p_c = p_c / p_c.sum().clamp_min(eps)
    q_c = q_c / q_c.sum().clamp_min(eps)
    m = 0.5 * (p_c + q_c)
    kl_pm = (p_c * torch.log2((p_c + eps) / (m + eps))).sum()
    kl_qm = (q_c * torch.log2((q_c + eps) / (m + eps))).sum()
    return max(0.0, float((0.5 * (kl_pm + kl_qm)).item()))


def compare_before_after_routing(
    before_atlas: MoEExpertAtlas,
    after_atlas: MoEExpertAtlas,
    *,
    domains: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Measure BEFORE-vs-AFTER router Jensen-Shannon drift per domain and per ``(layer, pass)``."""
    shared_domains = sorted(
        set(domains) if domains is not None else (set(before_atlas.domains) & set(after_atlas.domains))
    )
    per_domain: dict[str, dict[str, float]] = {}
    mean_by_domain: dict[str, float] = {}
    for d in shared_domains:
        b_cells = before_atlas._stats.get(d, {})
        a_cells = after_atlas._stats.get(d, {})
        common_keys = sorted(set(b_cells.keys()) & set(a_cells.keys()))
        lp_js: dict[str, float] = {}
        for k in common_keys:
            js = jensen_shannon_bits(b_cells[k].mass_distribution(), a_cells[k].mass_distribution())
            lp_js[f"L{k[0]}.P{k[1]}"] = round(js, 6)
        per_domain[d] = lp_js
        mean_by_domain[d] = round(sum(lp_js.values()) / max(1, len(lp_js)), 6)
    return {
        "mean_js_bits_by_domain": mean_by_domain,
        "per_layer_pass_js_bits": per_domain,
    }


@contextlib.contextmanager
def causal_expert_intervention(
    model: nn.Module,
    target_experts: Mapping[int, Sequence[int]],
    *,
    scale: float = 0.0,
    mode: str = "zero_weight",
    target_passes: Sequence[int] | None = None,
    routers: Sequence[DiscoveredRouter] | None = None,
) -> Iterator[None]:
    """Causally ablate (``scale=0.0``), dampen (``0 < scale < 1``), or boost target ``{layer: [experts]}``.

    Modes:
    - ``"zero_weight"``: multiplies routing weight of targeted experts by ``scale`` without renormalizing
      (cleanly removes/scales their residual contribution).
    - ``"renorm_drop"``: multiplies routing weight by ``scale`` and renormalizes remaining non-zero
      routing weights (or masks router logits to ``-1e9`` when routers return raw logits).
    """
    if mode not in ("zero_weight", "renorm_drop"):
        raise ValueError(f"Unsupported intervention mode {mode!r}; use 'zero_weight' or 'renorm_drop'.")
    router_list = list(routers) if routers is not None else discover_moe_routers(model)
    allowed_passes = set(target_passes) if target_passes is not None else None
    target_sets = {int(layer): set(int(e) for e in exps) for layer, exps in target_experts.items() if exps}
    if not target_sets:
        yield
        return

    pass_counters: dict[int, int] = {}
    handles: list[Any] = []

    def _reset_passes(_mod: nn.Module, _inputs: Any) -> None:
        pass_counters.clear()

    handles.append(model.register_forward_pre_hook(_reset_passes))

    def _make_hook(router: DiscoveredRouter):
        layer_targets = target_sets[router.layer_idx]
        target_tensor_cpu = torch.tensor(sorted(layer_targets), dtype=torch.long)

        def _hook(_mod: nn.Module, _inputs: Any, output: Any) -> Any:
            p_idx = pass_counters.get(router.layer_idx, 0)
            pass_counters[router.layer_idx] = p_idx + 1
            if allowed_passes is not None and p_idx not in allowed_passes:
                return output

            if isinstance(output, torch.Tensor):
                # Raw logits [..., E]: suppress target logits directly.
                out = output.clone()
                t_idx = target_tensor_cpu.to(out.device)
                if scale == 0.0:
                    out[..., t_idx] = -1e9
                else:
                    out[..., t_idx] = out[..., t_idx] + math.log(max(scale, 1e-12))
                return out

            if isinstance(output, (tuple, list)):
                items = list(output)
                idx_pos = -1
                w_pos = -1
                for pos, item in enumerate(items):
                    if not isinstance(item, torch.Tensor):
                        continue
                    if item.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                        idx_pos = pos
                    elif item.is_floating_point() and item.ndim >= 2 and item.shape[-1] != router.num_experts and w_pos == -1:
                        w_pos = pos
                if idx_pos != -1 and w_pos != -1:
                    indices = items[idx_pos]
                    weights = items[w_pos].clone()
                    hit = torch.isin(indices, target_tensor_cpu.to(indices.device))
                    if bool(hit.any()):
                        orig_sum = weights.sum(dim=-1, keepdim=True)
                        weights = torch.where(hit, weights * float(scale), weights)
                        if mode == "renorm_drop":
                            new_sum = weights.sum(dim=-1, keepdim=True)
                            weights = torch.where(new_sum > 1e-12, weights * (orig_sum / new_sum.clamp_min(1e-12)), weights)
                        items[w_pos] = weights
                    return tuple(items) if isinstance(output, tuple) else items
            return output

        return _hook

    for r in router_list:
        if r.layer_idx in target_sets:
            handles.append(r.module.register_forward_hook(_make_hook(r)))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


class ExpertFreezeController:
    """Selectively freezes protected ``{layer_idx: [expert_ids]}`` parameters during RLVR.

    Works seamlessly across:
    1. **3D expert parameter banks** (e.g., ``Inkling2Experts.gate_up_proj [E, 2*I, H]`` & ``down_proj [E, H, I]``),
    2. **Per-expert ``nn.ModuleList``** (e.g., Mixtral / QwenMoE ``experts.<e>.*``),
    3. **Router gate rows** (``weight[e]`` when ``freeze_router_rows=True``),
    4. **Trellis-quantized ``TrellisMoEPart`` / ``TrellisBucket``** (masks ``u_lat`` & ``scale`` gradients
       by ``bucket.global_experts``, and exposes ``frozen_set_for_layer(layer)`` for ``viterbi_resnap``).
    """

    def __init__(
        self,
        model: nn.Module,
        frozen_experts: Mapping[int, Sequence[int]],
        *,
        freeze_router_rows: bool = True,
        trellis_parts: Sequence[Any] = (),
        routers: Sequence[DiscoveredRouter] | None = None,
    ) -> None:
        self.frozen_experts: dict[int, tuple[int, ...]] = {
            int(layer): tuple(sorted(set(int(e) for e in exps)))
            for layer, exps in frozen_experts.items()
            if exps
        }
        self._handles: list[Any] = []
        self._disabled_params: list[nn.Parameter] = []
        self.hooked_tensors: list[str] = []

        router_list = list(routers) if routers is not None else discover_moe_routers(model)
        router_num_experts = {r.layer_idx: r.num_experts for r in router_list}
        router_by_layer = {r.layer_idx: r for r in router_list}

        # 1. Freeze router rows for protected experts so code updates cannot overwrite their gating directions.
        if freeze_router_rows:
            for layer_idx, exp_ids in self.frozen_experts.items():
                r = router_by_layer.get(layer_idx)
                if r is None:
                    continue
                w = getattr(r.module, "weight", None)
                if isinstance(w, nn.Parameter) and w.requires_grad and w.ndim == 2 and w.shape[0] == r.num_experts:
                    self._register_dim0_mask(w, exp_ids, f"{r.name}.weight")

        # 2. Freeze 3D expert banks (Inkling2Experts) or ModuleList per-expert modules.
        exp_item_re = re.compile(r"\.experts\.(\d+)(?:\.|$)")
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            m_layer = _LAYER_INDEX_RE.search(name)
            if m_layer is None:
                continue
            layer_idx = int(m_layer.group(1))
            exp_ids = self.frozen_experts.get(layer_idx)
            if not exp_ids:
                continue
            m_exp = exp_item_re.search(name)
            if m_exp is not None:
                e_id = int(m_exp.group(1))
                if e_id in exp_ids:
                    param.requires_grad_(False)
                    self._disabled_params.append(param)
                    self.hooked_tensors.append(name)
                continue
            n_exp = router_num_experts.get(layer_idx)
            if n_exp is not None and ".experts." in name and param.ndim >= 2 and param.shape[0] == n_exp:
                self._register_dim0_mask(param, exp_ids, name)

        # 3. Freeze Trellis STE buckets (`u_lat` and `scale`) indexed by `bucket.global_experts`.
        for part in trellis_parts:
            layer_idx = int(getattr(part, "layer", -1))
            exp_ids = self.frozen_experts.get(layer_idx)
            if not exp_ids:
                continue
            exp_set = set(exp_ids)
            for b_key, bucket in getattr(part, "buckets", {}).items():
                g_exp = bucket.global_experts.detach().cpu().tolist()
                local_frozen = [i for i, ge in enumerate(g_exp) if int(ge) in exp_set]
                if not local_frozen:
                    continue
                if bucket.u_lat is not None and bucket.u_lat.requires_grad:
                    self._register_dim0_mask(bucket.u_lat, local_frozen, f"trellis.L{layer_idx}.{part.part}.b{b_key}.u_lat")
                if bucket.scale.requires_grad:
                    self._register_dim0_mask(bucket.scale, local_frozen, f"trellis.L{layer_idx}.{part.part}.b{b_key}.scale")

    def _register_dim0_mask(self, param: nn.Parameter, frozen_indices: Sequence[int], label: str) -> None:
        mask = torch.ones(param.shape[0], dtype=torch.float32)
        for i in frozen_indices:
            if 0 <= i < param.shape[0]:
                mask[i] = 0.0
        view_shape = (param.shape[0],) + (1,) * (param.ndim - 1)
        mask_shaped = mask.view(view_shape)

        def _grad_hook(grad: torch.Tensor) -> torch.Tensor:
            return grad * mask_shaped.to(device=grad.device, dtype=grad.dtype)

        self._handles.append(param.register_hook(_grad_hook))
        self.hooked_tensors.append(label)

    def frozen_set_for_layer(self, layer_idx: int) -> set[int]:
        return set(self.frozen_experts.get(int(layer_idx), ()))

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for p in self._disabled_params:
            p.requires_grad_(True)
        self._disabled_params.clear()

    def __enter__(self) -> ExpertFreezeController:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


@contextlib.contextmanager
def capture_router_logits(
    model: nn.Module,
    *,
    routers: Sequence[DiscoveredRouter] | None = None,
) -> Iterator[dict[tuple[int, int], torch.Tensor]]:
    """Capture differentiable router logits ``{(layer_idx, pass_idx): logits [T, E]}`` during one forward pass."""
    router_list = list(routers) if routers is not None else discover_moe_routers(model)
    captured: dict[tuple[int, int], torch.Tensor] = {}
    pass_counters: dict[int, int] = {}
    handles: list[Any] = []

    def _reset_passes(_mod: nn.Module, _inputs: Any) -> None:
        pass_counters.clear()

    handles.append(model.register_forward_pre_hook(_reset_passes))

    def _make_hook(router: DiscoveredRouter):
        def _hook(_mod: nn.Module, _inputs: Any, output: Any) -> None:
            p_idx = pass_counters.get(router.layer_idx, 0)
            pass_counters[router.layer_idx] = p_idx + 1
            logits, _, _ = parse_router_output(output, num_experts=router.num_experts, top_k=router.top_k)
            if logits is not None:
                captured[(router.layer_idx, p_idx)] = logits

        return _hook

    for r in router_list:
        handles.append(r.module.register_forward_hook(_make_hook(r)))
    try:
        yield captured
    finally:
        for h in handles:
            h.remove()


def router_forward_kl_loss(
    ref_logits: Mapping[tuple[int, int], torch.Tensor],
    cur_logits: Mapping[tuple[int, int], torch.Tensor],
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Mass-covering Forward-KL ``KL(P_ref || P_cur)`` averaged across all ``(layer, pass)`` router distributions."""
    terms: list[torch.Tensor] = []
    inv_t = 1.0 / max(temperature, 1e-6)
    for key, r_log in ref_logits.items():
        c_log = cur_logits.get(key)
        if c_log is None or c_log.shape != r_log.shape:
            continue
        ref_lp = F.log_softmax(r_log.detach().float() * inv_t, dim=-1)
        cur_lp = F.log_softmax(c_log.float() * inv_t, dim=-1)
        ref_p = ref_lp.exp()
        kl = (ref_p * (ref_lp - cur_lp)).sum(dim=-1).mean() * (temperature * temperature)
        terms.append(kl)
    if not terms:
        device = next(iter(cur_logits.values())).device if cur_logits else torch.device("cpu")
        return torch.zeros((), device=device)
    return torch.stack(terms).mean()


__all__ = [
    "DiscoveredRouter",
    "ExpertFreezeController",
    "MoEExpertAtlas",
    "capture_router_logits",
    "causal_expert_intervention",
    "compare_before_after_routing",
    "discover_moe_routers",
    "jensen_shannon_bits",
    "parse_router_output",
    "router_forward_kl_loss",
]

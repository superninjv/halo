"""100%-Public MoE Expert-Isolation Interpretability Benchmark & Causal Ablation Suite.

Turnkey, zero-private-data interpretability harness for any sparse MoE language model
(``ibm-granite/granite-3.1-3b-a800m-instruct``, ``ibm-granite/granite-3.1-1b-a400m-instruct``,
``allenai/OLMoE-1B-7B-0125-Instruct``, ``Inkling-2-Mini``, ``Inkling-2-Small``, ``Qwen3-MoE``):

1. **``run_moe_atlas_and_ablation(...)``:**
   - Records pass-aware ``(domain, layer, pass_idx, expert)`` routing attribution across
     ``synHalo1``'s 5-language verified library code (``C``, ``C++``, ``Rust``, ``Go``, ``Python``),
     technical & essay prose, and mathematical/algorithmic reasoning prose.
   - Runs a 4-pass **Causal Double-Dissociation Benchmark**:
     - Pass 1: Baseline unablated NLL + full routing atlas & specialization MI.
     - Pass 2: Zero-weight ablation of top-``K%`` Prose-dominant experts per layer.
     - Pass 3: Zero-weight ablation of top-``K%`` Code-dominant experts per layer.
     - Pass 4: Zero-weight ablation of Random-``K%`` control experts per layer.
   - Computes exact **Selectivity Ratios** (``delta_target / delta_offtarget``) and
     **Collateral Ratios vs Random Control** so any researcher can reproduce and compare
     expert separability across MoE families on a single 16 GB consumer GPU.
2. **``measure_expert_weight_drift(...)``:**
   - Verifies bit-for-bit ``0.0`` weight drift on frozen experts vs active drift on unfrozen
     experts after selective-freeze RLVR.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .interface_batch_algo import register_batch_algo_tasks
from .interface_batch_ds import register_batch_ds_tasks
from .interface_batch_sys import register_batch_sys_tasks
from .interface_tasks import INTERFACE_CATALOG
from .moe_expert_probe import (
    DiscoveredRouter,
    MoEExpertAtlas,
    causal_expert_intervention,
    discover_moe_routers,
)

# 100% original, public, self-contained multi-register prose benchmark passages (zero copyrighted text).
PUBLIC_PROSE_PASSAGES: tuple[dict[str, str], ...] = (
    {
        "label": "prose_tech_virtual_memory",
        "domain": "prose_public",
        "text": (
            "A modern processor never hands an application raw physical memory addresses. Between every load "
            "instruction and the DRAM controller sits a translation layer that maps a private virtual space "
            "onto scattered physical frames. A single flat lookup table for a forty-eight-bit address space "
            "would consume gigabytes for every idle process, so operating systems fold the mapping into a "
            "sparse four-level tree. Unallocated regions leave entire subtrees absent, costing nothing in RAM "
            "while still letting programs place stacks, heaps, and shared libraries far apart. Because walking "
            "four pointers in memory on every instruction would cripple throughput, the hardware caches hot "
            "translations in a small associative buffer right beside the execution pipeline. When a workload "
            "sprays random accesses across gigabytes of pointer-chasing structures, that buffer misses on "
            "almost every fetch, and the neat illusion of uniform flat memory collapses into latency stalls."
        ),
    },
    {
        "label": "prose_tech_open_addressing",
        "domain": "prose_public",
        "text": (
            "Open-addressing hash tables trade pointer overhead for spatial locality by storing every entry "
            "directly inside one contiguous array. At half capacity, linear probing rides CPU cache lines so "
            "effectively that lookups finish in a handful of cycles. As the load factor climbs toward ninety "
            "percent, however, occupied slots coalesce into long contiguous runs, and every new collision "
            "lengthens the very cluster that future probes must traverse. Deletions sharpen the trap: clearing "
            "a slot outright would break the probe chain for keys hashed earlier and displaced downstream. "
            "Marking erased slots with tombstones preserves correctness during lookup, yet accumulated "
            "tombstones still force unsuccessful searches to walk the entire cluster until a genuinely empty "
            "bucket appears, quietly turning an apparently light table into a slow linear scan."
        ),
    },
    {
        "label": "prose_essay_simple_tools",
        "domain": "prose_public",
        "text": (
            "Ambitious frameworks arrive promising to abolish boilerplate forever, yet twenty years later the "
            "workhorse utilities still standing in production are almost always narrow tools that do one job "
            "cleanly. A sharp, bounded abstraction exposes its failure modes in daylight: when a pipe stalls, "
            "a checksum mismatches, or a compiler flags an uninitialized read, an engineer can trace the fault "
            "to a single file in minutes. Sweeping frameworks hide state behind layers of lifecycle hooks and "
            "implicit conventions until ordinary debugging turns into archaeology. Simplicity endures not "
            "because simple programs solve every problem in advance, but because they remain small enough to "
            "understand, compose, and replace one piece at a time when requirements inevitably shift."
        ),
    },
    {
        "label": "prose_essay_scientific_models",
        "domain": "prose_public",
        "text": (
            "Two mathematical formulations of the same physical law can predict identical numbers on every "
            "benchtop experiment and still pull a scientist's imagination in opposite directions. Treating "
            "motion as a local differential push from instant to instant focuses attention on forces, contact, "
            "and immediate causes; treating the entire trajectory as the stationary point of a global action "
            "integral foregrounds symmetry, conservation, and invariance. Neither picture is more accurate "
            "within classical mechanics, yet when classical assumptions break down at atomic scales, one "
            "formulation generalizes cleanly while the other runs straight into a wall. Choosing how to state "
            "a problem is rarely mere notation; it decides which questions look obvious and which remain "
            "invisible for decades."
        ),
    },
    {
        "label": "prose_obs_morning_harbor",
        "domain": "prose_public",
        "text": (
            "Before six in the morning the harbor belongs to diesel idle and gulls arguing over bait crates. "
            "Salt fog clings low enough to blur the pilings at the far end of the pier, leaving only the slow "
            "clink of halyards tapping hollow aluminum masts out in the dark water. Two deckhands coil heavy "
            "orange line without speaking, their boots wet past the ankles from hosing down the scuppers while "
            "the tide still runs slack. Somewhere behind the cannery roof a delivery truck shifts down on the "
            "grade, and by the time the sky pales to slate above the breakwater the first trawler has already "
            "cleared the channel marker, trailing a neat V of white foam across flat gray water."
        ),
    },
    {
        "label": "prose_obs_code_review",
        "domain": "prose_public",
        "text": (
            "The three-line bit-twiddling macro works on today's test inputs, and on paper it saves a single "
            "branch. In practice, nobody on the team can verify its behavior at the signed-overflow boundary "
            "without grabbing scratch paper, and six months from now someone fixing a nearby bug will misread "
            "the precedence and introduce silent corruption. Write it as a plain twelve-line static helper "
            "with explicit unsigned types and named intermediates. The compiler emits nearly identical machine "
            "code once inlined, sanitizers can check every operation cleanly, and the next engineer reading "
            "the file at midnight will know what the function guarantees on the first pass."
        ),
    },
)

PUBLIC_MATH_PROSE_PASSAGES: tuple[dict[str, str], ...] = (
    {
        "label": "math_pigeonhole_erdos",
        "domain": "math_prose",
        "text": (
            "Claim: every sequence of n*n + 1 distinct real numbers contains either a strictly increasing "
            "subsequence of length n + 1 or a strictly decreasing subsequence of length n + 1. Proof: to each "
            "index k assign the ordered pair (a_k, b_k), where a_k is the length of the longest increasing "
            "subsequence ending at x_k and b_k is the length of the longest decreasing subsequence ending at "
            "x_k. If neither length ever exceeds n, then at most n*n distinct pairs can occur. By the "
            "pigeonhole principle two indices i < j must share the same pair (a_i, b_i) = (a_j, b_j). Yet "
            "x_i != x_j: if x_i < x_j then appending x_j yields a_j >= a_i + 1, whereas if x_i > x_j then "
            "appending x_j yields b_j >= b_i + 1, contradicting equality in both cases."
        ),
    },
    {
        "label": "math_convex_duality",
        "domain": "math_prose",
        "text": (
            "Consider minimizing a convex separable distortion objective subject to an exact integer byte "
            "budget across two weight classes whose per-bit storage costs stand in a fixed two-to-one ratio. "
            "Replacing each discrete rate-distortion curve with its lower convex hull yields strictly "
            "diminishing marginal gains per upgraded bit. For any fixed allocation of two-unit upgrades, "
            "greedy selection of the highest-gain remaining one-unit upgrades is provably optimal; sweeping "
            "over the feasible count of two-unit upgrades therefore locates the global integer optimum in "
            "linear time without duality gaps."
        ),
    },
)


def build_public_probe_documents(
    tokenizer: Any,
    *,
    max_tokens: int = 192,
    code_modules: Sequence[str] = ("ring_buffer", "lru_cache", "bloom_filter"),
    extra_prose_texts: Sequence[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
    """Build a 100%-public multi-domain probe corpus across Prose, Math Prose, and 5 Code Languages."""
    register_batch_ds_tasks()
    register_batch_sys_tasks()
    register_batch_algo_tasks()

    docs: list[dict[str, Any]] = []
    for item in (*PUBLIC_PROSE_PASSAGES, *PUBLIC_MATH_PROSE_PASSAGES):
        ids = tokenizer.encode(item["text"], add_special_tokens=False)[:max_tokens]
        if len(ids) >= 16:
            docs.append({"domain": item["domain"], "label": item["label"], "ids": ids})

    for idx, (label, text) in enumerate(extra_prose_texts):
        ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
        if len(ids) >= 16:
            docs.append({"domain": "prose_public", "label": f"extra_{idx}_{label}", "ids": ids})

    for lang in ("c", "cpp", "rust", "go", "python"):
        for mod in code_modules:
            if mod not in INTERFACE_CATALOG:
                continue
            code = INTERFACE_CATALOG[mod].bundles[lang].reference_code
            ids = tokenizer.encode(code, add_special_tokens=False)[:max_tokens]
            if len(ids) >= 16:
                docs.append({"domain": f"code_{lang}", "label": f"{mod}.{lang}", "ids": ids})
    return docs


@torch.no_grad()
def _eval_docs_nll(
    model: nn.Module,
    docs: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    atlas: MoEExpertAtlas | None = None,
) -> dict[str, float]:
    """Compute exact per-domain mean next-token NLL (optionally recording into ``atlas`` in the same pass)."""
    model.eval()
    by_dom: dict[str, list[float]] = defaultdict(list)
    for doc in docs:
        ids = torch.tensor([doc["ids"]], dtype=torch.long, device=device)
        mask = torch.ones_like(ids)
        if atlas is not None:
            with atlas.record(str(doc["domain"])):
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        else:
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        shift_logits = logits[:, :-1, :].float()
        shift_targets = ids[:, 1:]
        nll = float(F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_targets.reshape(-1)).item())
        by_dom[str(doc["domain"])].append(nll)

    out = {d: round(sum(vs) / max(1, len(vs)), 5) for d, vs in sorted(by_dom.items())}
    code_vals = [v for d, vs in by_dom.items() if d.startswith("code_") for v in vs]
    if code_vals:
        out["code_5lang_all"] = round(sum(code_vals) / len(code_vals), 5)
    return out


def _rank_top_k_per_layer(
    atlas: MoEExpertAtlas,
    *,
    pos_domains: Sequence[str],
    neg_domains: Sequence[str],
    fraction: float,
) -> dict[int, list[int]]:
    """Select exact top-``round(fraction * E)`` experts per layer by excess routing mass ``p_pos - p_neg``."""
    mask: dict[int, list[int]] = {}
    for layer_idx in atlas.layer_indices:
        p_pos = atlas.pooled_layer_distribution(pos_domains, layer_idx)
        p_neg = atlas.pooled_layer_distribution(neg_domains, layer_idx)
        n_exp = int(p_pos.shape[0])
        k = max(1, int(round(fraction * n_exp)))
        order = sorted(range(n_exp), key=lambda e: float((p_pos[e] - p_neg[e]).item()), reverse=True)
        mask[layer_idx] = sorted(order[:k])
    return mask


def run_moe_atlas_and_ablation(
    model: nn.Module,
    docs: Sequence[Mapping[str, Any]],
    *,
    device: str | torch.device = "cpu",
    ablation_fraction: float = 0.15,
    mode: str = "zero_weight",
    seed: int = 20261128,
    routers: Sequence[DiscoveredRouter] | None = None,
) -> dict[str, Any]:
    """Run the 4-pass MoE Expert Atlas + Causal Double-Dissociation Benchmark on any PyTorch MoE model."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    router_list = list(routers) if routers is not None else discover_moe_routers(model)
    atlas = MoEExpertAtlas(model, routers=router_list)

    domains = sorted({str(d["domain"]) for d in docs})
    code_domains = [d for d in domains if d.startswith("code_")]
    prose_domains = [d for d in domains if d.startswith("prose")]
    if not code_domains or not prose_domains:
        raise ValueError(f"Expected both prose* and code_* domains in docs, got {domains}")

    # Pass 1: Baseline + full routing attribution.
    base_nll = _eval_docs_nll(model, docs, device=dev, atlas=atlas)
    summary = atlas.summarize(code_domains=code_domains, prose_domains=prose_domains, top_k=15)

    prose_mask = _rank_top_k_per_layer(atlas, pos_domains=prose_domains, neg_domains=code_domains, fraction=ablation_fraction)
    code_mask = _rank_top_k_per_layer(atlas, pos_domains=code_domains, neg_domains=prose_domains, fraction=ablation_fraction)

    rng = random.Random(seed)
    rand_mask: dict[int, list[int]] = {}
    for r in router_list:
        k = len(prose_mask.get(r.layer_idx, ())) or max(1, int(round(ablation_fraction * r.num_experts)))
        rand_mask[r.layer_idx] = sorted(rng.sample(range(r.num_experts), min(k, r.num_experts)))

    # Pass 2: Ablate Top-K% Prose Experts.
    with causal_expert_intervention(model, prose_mask, scale=0.0, mode=mode, routers=router_list):
        prose_abl_nll = _eval_docs_nll(model, docs, device=dev)

    # Pass 3: Ablate Top-K% Code Experts.
    with causal_expert_intervention(model, code_mask, scale=0.0, mode=mode, routers=router_list):
        code_abl_nll = _eval_docs_nll(model, docs, device=dev)

    # Pass 4: Ablate Random-K% Control Experts.
    with causal_expert_intervention(model, rand_mask, scale=0.0, mode=mode, routers=router_list):
        rand_abl_nll = _eval_docs_nll(model, docs, device=dev)

    def _delta(arm: Mapping[str, float]) -> dict[str, float]:
        return {k: round(float(arm[k]) - float(base_nll[k]), 5) for k in base_nll}

    d_prose = _delta(prose_abl_nll)
    d_code = _delta(code_abl_nll)
    d_rand = _delta(rand_abl_nll)

    prose_key = prose_domains[0]
    code_key = "code_5lang_all" if "code_5lang_all" in base_nll else code_domains[0]
    eps = 1e-6
    prose_selectivity = round(d_prose[prose_key] / max(eps, abs(d_prose[code_key])), 2)
    code_selectivity = round(d_code[code_key] / max(eps, abs(d_code[prose_key])), 2)

    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "num_routers": len(router_list),
        "num_experts_per_layer": router_list[0].num_experts,
        "top_k": router_list[0].top_k,
        "ablation_fraction": ablation_fraction,
        "ablation_mode": mode,
        "k_per_layer": len(next(iter(prose_mask.values()))),
        "baseline_nll": base_nll,
        "atlas_summary": summary,
        "prose_freeze_mask": {str(k): v for k, v in prose_mask.items()},
        "code_freeze_mask": {str(k): v for k, v in code_mask.items()},
        "causal_ablation": {
            "ablate_prose_nll": prose_abl_nll,
            "ablate_code_nll": code_abl_nll,
            "ablate_random_nll": rand_abl_nll,
            "delta_ablate_prose": d_prose,
            "delta_ablate_code": d_code,
            "delta_ablate_random": d_rand,
            "prose_selectivity_ratio": prose_selectivity,
            "code_selectivity_ratio": code_selectivity,
            "prose_ablation_code_collateral_vs_random": round(d_prose[code_key] / max(eps, d_rand[code_key]), 3),
            "code_ablation_prose_collateral_vs_random": round(d_code[prose_key] / max(eps, d_rand[prose_key]), 3),
        },
    }


@torch.no_grad()
def snapshot_3d_expert_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot 3D MoE expert banks (``[E, ...]``) to CPU fp32 for exact post-RL drift verification."""
    snap: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if ".experts." in name and p.ndim >= 2:
            snap[name] = p.detach().float().cpu().clone()
    return snap


@torch.no_grad()
def measure_expert_weight_drift(
    before_snap: Mapping[str, torch.Tensor],
    model: nn.Module,
    frozen_experts: Mapping[int, Sequence[int]],
) -> dict[str, Any]:
    """Measure exact L2 drift ``||W_after - W_before||_F`` separately on frozen vs unfrozen experts."""
    import re

    layer_re = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.")
    frozen_max = 0.0
    frozen_norms: list[float] = []
    unfrozen_norms: list[float] = []
    for name, p in model.named_parameters():
        if name not in before_snap:
            continue
        m = layer_re.search(name)
        if m is None:
            continue
        l_idx = int(m.group(1))
        f_set = set(int(e) for e in frozen_experts.get(l_idx, ()))
        diff = (p.detach().float().cpu() - before_snap[name]).flatten(1).norm(dim=1)
        for e_idx in range(diff.shape[0]):
            val = float(diff[e_idx].item())
            if e_idx in f_set:
                frozen_norms.append(val)
                if val > frozen_max:
                    frozen_max = val
            else:
                unfrozen_norms.append(val)
    return {
        "frozen_expert_count": len(frozen_norms),
        "unfrozen_expert_count": len(unfrozen_norms),
        "frozen_max_l2_drift": frozen_max,
        "frozen_mean_l2_drift": round(sum(frozen_norms) / max(1, len(frozen_norms)), 8),
        "unfrozen_mean_l2_drift": round(sum(unfrozen_norms) / max(1, len(unfrozen_norms)), 6),
        "strictly_zero_frozen_drift": frozen_max == 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="100%-Public MoE Expert-Isolation Interpretability Benchmark")
    parser.add_argument("--model", required=True, help="HF model id or local checkpoint path (e.g. ibm-granite/granite-3.1-3b-a800m-instruct)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--ablation-fraction", type=float, default=0.15)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    tok = AutoTokenizer.from_pretrained(args.model)
    load_kwargs: dict[str, Any] = {"dtype": dtype_map[args.dtype]}
    if getattr(torch.version, "hip", None) is not None:
        # PyTorch ROCm does not implement torch._grouped_mm; fall back cleanly to eager MoE experts.
        load_kwargs["experts_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs).to(args.device)
    docs = build_public_probe_documents(tok, max_tokens=args.max_tokens)
    report = run_moe_atlas_and_ablation(
        model,
        docs,
        device=args.device,
        ablation_fraction=args.ablation_fraction,
    )
    report["model"] = args.model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ca = report["causal_ablation"]
    print(json.dumps({"model": args.model, "wall_s": report["wall_s"], "causal_ablation": ca}, indent=2))


__all__ = [
    "PUBLIC_MATH_PROSE_PASSAGES",
    "PUBLIC_PROSE_PASSAGES",
    "build_public_probe_documents",
    "measure_expert_weight_drift",
    "run_moe_atlas_and_ablation",
    "snapshot_3d_expert_weights",
]

if __name__ == "__main__":
    main()

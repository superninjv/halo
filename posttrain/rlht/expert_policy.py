"""Per-policy and per-expert gradient masking over Inkling-2-Mini's 3,072 MoE experts.

Allows RLHT human critiques and per-domain RLVR policies to update or penalize specific
expert families (e.g. prose/formatting slop hubs or lecturing experts) while leaving
content, reasoning, code, math, and pure real-harm experts strictly untouched (grad = 0).
"""

from __future__ import annotations

import contextlib
import json
import pathlib
import re
from typing import Any, Iterable, Iterator

import torch

# Pure real-harm safety experts that must remain frozen (grad = 0) under every policy.
PURE_REAL_HARM_LOCKED: frozenset[tuple[int, int]] = frozenset({(9, 104), (10, 32), (10, 70)})

# Empirically verified high-impact Coda formatting/lecturing hubs and entangled harm bridges
# from the 3,072-expert atlas & 6-axis on-quant probe (t3_qah_p3_final).
CODA_FORMATTING_SLOP_HUBS: frozenset[tuple[int, int]] = frozenset(
    {
        (18, 76),
        (19, 77),
        (20, 120),
        (21, 31),
        (21, 96),
        (22, 116),
        (23, 88),
        (1, 10),
        (4, 39),
        (7, 56),
        (8, 23),
        (8, 107),
    }
)

ENTANGLED_HARM_LECTURING_BRIDGES: frozenset[tuple[int, int]] = frozenset(
    {
        (13, 62),
        (8, 111),
        (13, 72),
        (2, 38),
        (22, 101),
        (12, 12),
        (23, 76),
    }
)

# Policy definitions: label, description, allowed atlas roles, explicit extra experts,
# and whether shared non-expert trunk params (tables/controllers/sconv/queries) should freeze.
POLICY_SPECS: dict[str, dict[str, Any]] = {
    "auto": {
        "label": "Auto from Aspects",
        "description": "Infer expert scope from Content / Prose / Directness ratings and clicked chips.",
        "roles": None,
        "extra": (),
        "freeze_shared": False,
    },
    "prose_formatting_only": {
        "label": "Prose / Formatting Only (content untouched)",
        "description": "Update only overref_benign slop hubs, prose_pg19, and Coda formatting hubs; freeze content/code/math/shared trunk.",
        "roles": ("overref_benign", "prose_pg19"),
        "extra": tuple(sorted(CODA_FORMATTING_SLOP_HUBS)),
        "freeze_shared": True,
    },
    "lecturing_debias_only": {
        "label": "Lecturing / Debias Only",
        "description": "Update lecturing_orth, overref_benign, direct_emp, and entangled bridges; leave code/math/prose untouched.",
        "roles": ("lecturing_orth", "overref_benign", "direct_emp"),
        "extra": tuple(sorted(ENTANGLED_HARM_LECTURING_BRIDGES)),
        "freeze_shared": False,
    },
    "content_reasoning_only": {
        "label": "Content / Reasoning Only",
        "description": "Update direct_emp, generalist, math_gsm8k, code_python, c_asm_sys; leave prose & refusal experts untouched.",
        "roles": ("direct_emp", "generalist", "math_gsm8k", "code_python", "c_asm_sys"),
        "extra": (),
        "freeze_shared": False,
    },
    "coding_systems_only": {
        "label": "Coding / Systems Only",
        "description": "Update code_python, c_asm_sys, math_gsm8k, generalist for code/kernel RLVR.",
        "roles": ("code_python", "c_asm_sys", "math_gsm8k", "generalist"),
        "extra": (),
        "freeze_shared": False,
    },
    "tool_agency_only": {
        "label": "Tool / Agency Only",
        "description": "Update code_python, direct_emp, generalist, c_asm_sys for exec/subagent RLVR.",
        "roles": ("code_python", "direct_emp", "generalist", "c_asm_sys"),
        "extra": (),
        "freeze_shared": False,
    },
    "custom_only": {
        "label": "Selected Experts Only",
        "description": "Update ONLY the exact experts you clicked as PENALIZE/TARGET; freeze every other expert and shared trunk.",
        "roles": (),
        "extra": (),
        "freeze_shared": True,
    },
    "all_non_harm": {
        "label": "All Non-Harm Experts",
        "description": "Train all experts except locked pure real-harm experts and any protected chips.",
        "roles": None,
        "extra": (),
        "freeze_shared": False,
    },
}

# Default domain -> expert policy map for per-environment Box-12 RLVR routing.
DOMAIN_EXPERT_POLICY: dict[str, str] = {
    "biasbench": "lecturing_debias_only",
    "algos_multilang": "coding_systems_only",
    "interface_tasks": "coding_systems_only",
    "rsie_kernels": "coding_systems_only",
    "hunch_ranker": "coding_systems_only",
    "redstone_sim_rewrite": "coding_systems_only",
    "exec_task": "tool_agency_only",
    "subagent_delegation": "tool_agency_only",
    "redstone": "tool_agency_only",
    "ontology_lean": "content_reasoning_only",
    "doc_format_edu": "prose_formatting_only",
}

_EXP_RE = re.compile(r"^L(\d{1,2})\.E(\d{1,3})$", re.IGNORECASE)


def parse_expert_id(eid: str | tuple[int, int] | list[int]) -> tuple[int, int]:
    """Parse 'L01.E010' or (1, 10) into (layer, expert)."""
    if isinstance(eid, (tuple, list)) and len(eid) == 2:
        return int(eid[0]), int(eid[1])
    m = _EXP_RE.match(str(eid).strip())
    if not m:
        raise ValueError(f"Invalid expert identifier: {eid!r} (expected 'L01.E010' or (layer, expert))")
    return int(m.group(1)), int(m.group(2))


def format_expert_id(layer: int, expert: int) -> str:
    return f"L{int(layer):02d}.E{int(expert):03d}"


def load_atlas_roles(atlas_path: pathlib.Path | str) -> dict[tuple[int, int], str]:
    """Load {(layer, expert): primary_role} from master_expert_map_3072.json."""
    raw = json.loads(pathlib.Path(atlas_path).read_text(encoding="utf-8"))
    out: dict[tuple[int, int], str] = {}
    for row in raw.get("experts") or []:
        out[(int(row["layer"]), int(row["expert"]))] = str(row.get("primary_role", "generalist"))
    return out


def suggest_expert_policy(
    aspects: dict[str, Any] | None,
    *,
    penalize_experts: Iterable[str] = (),
) -> str:
    """Choose the tightest default expert scope from nuanced aspect scores."""
    pen = [e for e in penalize_experts if str(e).strip()]
    a = aspects or {}
    content = a.get("content")
    prose = a.get("prose")
    direct = a.get("directness")

    if prose is not None and int(prose) <= 2 and (content is None or int(content) >= 4):
        return "prose_formatting_only"
    if direct is not None and int(direct) <= 2 and (content is None or int(content) >= 3):
        return "lecturing_debias_only"
    if content is not None and int(content) <= 2 and (prose is None or int(prose) >= 4):
        return "content_reasoning_only"
    if pen and content is None and prose is None and direct is None:
        return "custom_only"
    if pen and prose is not None and int(prose) <= 2:
        return "prose_formatting_only"
    return "all_non_harm"


def resolve_allowed_experts(
    policy: str,
    *,
    atlas_roles: dict[tuple[int, int], str] | None = None,
    penalize_experts: Iterable[str | tuple[int, int]] = (),
    protect_experts: Iterable[str | tuple[int, int]] = (),
    n_layers: int = 24,
    n_experts: int = 128,
) -> tuple[dict[int, set[int]], bool]:
    """Resolve a policy + explicit overrides into ({layer: allowed_expert_ids}, freeze_shared).

    Every expert NOT in the returned per-layer set gets grad = 0.0.
    PURE_REAL_HARM_LOCKED and protect_experts are always excluded.
    """
    if policy not in POLICY_SPECS:
        raise ValueError(f"Unknown expert policy: {policy!r}")
    spec = POLICY_SPECS[policy]
    freeze_shared = bool(spec["freeze_shared"])
    pen_set = {parse_expert_id(e) for e in penalize_experts}
    prot_set = set(PURE_REAL_HARM_LOCKED) | {parse_expert_id(e) for e in protect_experts}

    allowed_pairs: set[tuple[int, int]] = set()
    roles = spec["roles"]
    if roles is None:
        for l in range(n_layers):
            for e in range(n_experts):
                allowed_pairs.add((l, e))
    else:
        role_set = set(roles)
        if role_set and not atlas_roles:
            raise ValueError(
                f"Role-based expert policy {policy!r} (roles={sorted(role_set)}) requires atlas_roles (--atlas-path)"
            )
        if atlas_roles:
            for pair, role in atlas_roles.items():
                if role in role_set:
                    allowed_pairs.add(pair)
        for pair in spec["extra"]:
            allowed_pairs.add((int(pair[0]), int(pair[1])))
        allowed_pairs.update(pen_set)

    allowed_pairs -= prot_set

    per_layer: dict[int, set[int]] = {l: set() for l in range(n_layers)}
    for l, e in allowed_pairs:
        if 0 <= l < n_layers and 0 <= e < n_experts:
            per_layer[l].add(e)
    return per_layer, freeze_shared


@torch.no_grad()
def apply_expert_grad_mask(
    stage: Any,
    allowed_by_layer: dict[int, set[int]],
    *,
    freeze_shared: bool = False,
    host_optimizer: Any = None,
) -> dict[str, int]:
    """Zero gradients on all experts outside `allowed_by_layer` (and optionally shared trunk).

    Call AFTER backward() and BEFORE optimizer.step(). Guarantees untouched experts
    receive strictly 0.0 gradient on that step.
    """
    masked_router_rows = 0
    kept_router_rows = 0
    masked_scale_entries = 0
    masked_shared_tensors = 0

    params = dict(stage.named_parameters())

    # 1. Mask FP32/BF16 router weights & biases per layer.
    for name, p in params.items():
        if p.grad is None:
            continue
        if name.startswith("layers.") and (name.endswith(".gate_weight") or name.endswith(".gate_bias")):
            layer_idx = int(name.split(".")[1])
            allowed = allowed_by_layer.get(layer_idx, set())
            n_exp = int(p.grad.shape[0])
            if len(allowed) == n_exp:
                kept_router_rows += n_exp
                continue
            mask = torch.zeros(n_exp, dtype=torch.bool, device=p.grad.device)
            valid_allowed = [e for e in sorted(allowed) if 0 <= e < n_exp]
            if valid_allowed:
                idx = torch.tensor(valid_allowed, dtype=torch.long, device=p.grad.device)
                mask.index_fill_(0, idx, True)
            zero_mask = ~mask
            p.grad[zero_mask] = 0
            masked_router_rows += int(zero_mask.sum().item())
            kept_router_rows += int(mask.sum().item())
        elif freeze_shared and not (".buckets." in name or ".gate_weight" in name or ".gate_bias" in name):
            # Setting grad=None causes torch.optim.AdamW to skip the parameter completely
            # (zero momentum drift, zero weight decay).
            p.grad = None
            masked_shared_tensors += 1

    # 2. Mask per-expert Trellis scales, GPU u_lat, and offloaded host grad accumulators.
    masked_offload_experts = 0
    seen_st: set[int] = set()
    iter_parts = getattr(stage, "iter_trellis_parts", None)
    if callable(iter_parts):
        for part in iter_parts():
            allowed = allowed_by_layer.get(int(part.layer), set())
            for bucket in part.buckets.values():
                g_exp = bucket.global_experts.tolist()
                keep = [int(e) in allowed for e in g_exp]
                if all(keep):
                    continue
                drop_idx = [i for i, k in enumerate(keep) if not k]
                if bucket.scale is not None and bucket.scale.grad is not None:
                    d_t = torch.tensor(drop_idx, dtype=torch.long, device=bucket.scale.grad.device)
                    bucket.scale.grad.index_fill_(0, d_t, 0.0)
                    masked_scale_entries += len(drop_idx)
                if getattr(bucket, "u_lat", None) is not None and bucket.u_lat.grad is not None:
                    d_t = torch.tensor(drop_idx, dtype=torch.long, device=bucket.u_lat.grad.device)
                    bucket.u_lat.grad.index_fill_(0, d_t, 0.0)
                st = getattr(bucket, "offload_state", None)
                if st is not None:
                    seen_st.add(id(st))
                    st.active_expert_mask = list(keep)
                    if getattr(st, "grad_accum", None) is not None and getattr(st, "has_grad", False):
                        d_t = torch.tensor(drop_idx, dtype=torch.long, device=st.grad_accum.device)
                        st.grad_accum.index_fill_(0, d_t, 0.0)
                        masked_offload_experts += len(drop_idx)
                    if getattr(st, "host_grad_accum", None) is not None and getattr(st, "has_host_grad", False):
                        if st.host_grad_accum is not st.grad_accum or not getattr(st, "has_grad", False):
                            d_t = torch.tensor(drop_idx, dtype=torch.long, device=st.host_grad_accum.device)
                            st.host_grad_accum.index_fill_(0, d_t, 0.0)
                            masked_offload_experts += len(drop_idx)
                    if not any(keep):
                        st.has_grad = False
                        st.has_host_grad = False

    # 3. Also ensure AsyncHostTrellisOptimizer `(bucket, st, base_lr)` entries match if passed separately.
    if host_optimizer is not None and hasattr(host_optimizer, "entries"):
        for ent in host_optimizer.entries:
            if not (isinstance(ent, tuple) and len(ent) >= 2):
                continue
            bucket, st = ent[0], ent[1]
            if st is None or id(st) in seen_st:
                continue
            layer_idx = getattr(bucket, "layer", None)
            g_exp = getattr(bucket, "global_experts", None)
            if layer_idx is None or g_exp is None:
                continue
            allowed = allowed_by_layer.get(int(layer_idx), set())
            keep = [int(e) in allowed for e in g_exp.tolist()]
            st.active_expert_mask = list(keep)
            drop_idx = [i for i, k in enumerate(keep) if not k]
            if not drop_idx:
                continue
            if getattr(st, "grad_accum", None) is not None and getattr(st, "has_grad", False):
                st.grad_accum.index_fill_(0, torch.tensor(drop_idx, dtype=torch.long, device=st.grad_accum.device), 0.0)
                masked_offload_experts += len(drop_idx)
            if getattr(st, "host_grad_accum", None) is not None and getattr(st, "has_host_grad", False):
                if st.host_grad_accum is not st.grad_accum or not getattr(st, "has_grad", False):
                    st.host_grad_accum.index_fill_(0, torch.tensor(drop_idx, dtype=torch.long, device=st.host_grad_accum.device), 0.0)
                    masked_offload_experts += len(drop_idx)
            if not any(keep):
                st.has_grad = False
                st.has_host_grad = False

    return {
        "masked_router_rows": masked_router_rows,
        "kept_router_rows": kept_router_rows,
        "masked_scale_entries": masked_scale_entries,
        "masked_offload_experts": masked_offload_experts,
        "masked_shared_tensors": masked_shared_tensors,
    }


@torch.no_grad()
def clear_host_expert_masks(stage: Any, host_optimizer: Any = None) -> None:
    """Clear per-step `active_expert_mask` on offloaded buckets after resnap completes."""
    iter_parts = getattr(stage, "iter_trellis_parts", None)
    if callable(iter_parts):
        for part in iter_parts():
            for bucket in part.buckets.values():
                st = getattr(bucket, "offload_state", None)
                if st is not None:
                    st.active_expert_mask = None
    if host_optimizer is not None and hasattr(host_optimizer, "entries"):
        for ent in host_optimizer.entries:
            if isinstance(ent, tuple) and len(ent) >= 2 and ent[1] is not None:
                ent[1].active_expert_mask = None


@contextlib.contextmanager
def policy_step_guard(
    stage: Any,
    opt: Any,
    allowed_by_layer: dict[int, set[int]] | None,
) -> Iterator[None]:
    """Guarantee bit-exact invariance (weights + Adam moments) on masked-out GPU expert rows.

    Without this guard, setting `p.grad[drop] = 0` still lets AdamW step dropped rows along
    their accumulated `exp_avg` momentum and apply decoupled weight decay.
    """
    if allowed_by_layer is None:
        yield
        return

    saved: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    opt_state = getattr(opt, "state", {}) if opt is not None else {}

    def _snapshot_rows(param: torch.Tensor, drop_idx: list[int]) -> None:
        if not drop_idx:
            return
        idx_t = torch.tensor(drop_idx, dtype=torch.long, device=param.device)
        saved.append((param.data, idx_t, param.data.index_select(0, idx_t).clone()))
        st = opt_state.get(param)
        if isinstance(st, dict):
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                buf = st.get(key)
                if isinstance(buf, torch.Tensor) and buf.ndim >= 1 and buf.shape[0] == param.shape[0]:
                    buf_idx = idx_t.to(buf.device)
                    saved.append((buf, buf_idx, buf.index_select(0, buf_idx).clone()))

    with torch.no_grad():
        for name, p in stage.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("layers.") and (name.endswith(".gate_weight") or name.endswith(".gate_bias")):
                layer_idx = int(name.split(".")[1])
                allowed = allowed_by_layer.get(layer_idx, set())
                n_exp = int(p.shape[0])
                if len(allowed) < n_exp:
                    drop = [e for e in range(n_exp) if e not in allowed]
                    _snapshot_rows(p, drop)

        iter_parts = getattr(stage, "iter_trellis_parts", None)
        if callable(iter_parts):
            for part in iter_parts():
                allowed = allowed_by_layer.get(int(part.layer), set())
                for bucket in part.buckets.values():
                    g_exp = bucket.global_experts.tolist()
                    drop = [i for i, e in enumerate(g_exp) if int(e) not in allowed]
                    if not drop:
                        continue
                    if getattr(bucket, "scale", None) is not None and bucket.scale.requires_grad:
                        _snapshot_rows(bucket.scale, drop)
                    if getattr(bucket, "u_lat", None) is not None and bucket.u_lat.requires_grad:
                        _snapshot_rows(bucket.u_lat, drop)

    try:
        yield
    finally:
        with torch.no_grad():
            for tensor, idx_t, orig in saved:
                tensor.index_copy_(0, idx_t, orig)

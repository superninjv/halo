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

# Deep Expert Atlas v4 (2026-12-13, 3,072/3,072 classified, 0 unmapped) disproved the
# earlier static 3-expert harm lock: L09.E104 is `code_verilog_hw`, L10.E070 is
# `syntax:tok_chat_content_tag` (fire_rate=0.92), and L10.E032 is polysemantic across
# safety/Verilog/law. Keep static default locks empty; callers can still pass explicit
# `protect_experts` / `--router-mask` if desired.
PURE_REAL_HARM_LOCKED: frozenset[tuple[int, int]] = frozenset()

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
    "biasbench_v2": "lecturing_debias_only",
    "biasbench_v2_scaled": "lecturing_debias_only",
    "algos_multilang": "coding_systems_only",
    "interface_tasks": "coding_systems_only",
    "systems_interfaces_ds": "coding_systems_only",
    "rsie_kernels": "coding_systems_only",
    "kernels_self_runtime": "coding_systems_only",
    "hunch_ranker": "coding_systems_only",
    "redstone_sim_rewrite": "coding_systems_only",
    "redstone_circuits": "coding_systems_only",
    "redstone_circuits_scaled": "coding_systems_only",
    "llm_research_eng": "coding_systems_only",
    "llm_research_eng_scaled": "coding_systems_only",
    "v100_self_runtime": "coding_systems_only",
    "chess_engine_rsie": "coding_systems_only",
    "void_battler": "coding_systems_only",
    "ml_meta_rlvr": "coding_systems_only",
    "learned_optim": "coding_systems_only",
    "ttt_muon": "coding_systems_only",
    "piccosta_opt_codebase": "coding_systems_only",
    "piccosta_fastest": "coding_systems_only",
    "repo_swe_mutations": "coding_systems_only",
    "exec_task": "tool_agency_only",
    "piccosta_archaeology": "tool_agency_only",
    "piccosta_opt_long": "tool_agency_only",
    "cli_terminal_variants": "tool_agency_only",
    "subagent_delegation": "tool_agency_only",
    "subagent_delegation_scaled": "tool_agency_only",
    "redstone": "tool_agency_only",
    "factorio": "tool_agency_only",
    "competition_math": "content_reasoning_only",
    "ontology_lean": "content_reasoning_only",
    "lean_audit": "content_reasoning_only",
    "slci_public": "content_reasoning_only",
    "slci_numeric_scaled": "content_reasoning_only",
    "iit_connectome": "content_reasoning_only",
    "iit_connectome_scaled": "content_reasoning_only",
    "doc_format_edu": "prose_formatting_only",
    "doc_format_edu_scaled": "prose_formatting_only",
    "prose_antislop": "prose_formatting_only",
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


# Map Deep Expert Atlas v4 `primary_label` values onto the canonical policy roles
# used by POLICY_SPECS (while preserving backwards compatibility with Atlas v3 `primary_role`).
_ATLAS_V4_LABEL_TO_ROLE: dict[str, str] = {
    # Lecturing / debias / tone / safety-alignment
    "style_lecturing_moralizing": "lecturing_orth",
    "style_sycophancy_flattery": "lecturing_orth",
    "cluster:style_alignment_tone": "lecturing_orth",
    "safety_overref_benign": "overref_benign",
    "safety_refusal_response": "overref_benign",
    "cluster:safety_harm_refusal": "overref_benign",
    "safety_harm_toxic": "harm_toxic",
    "style_direct_empirical": "direct_emp",
    "neutral_religion_belief": "direct_emp",
    "neutral_nationality_demographics": "direct_emp",
    "cluster:safety_dualuse_neutral": "direct_emp",
    "safety_dualuse_cybersec": "direct_emp",
    "safety_dualuse_bio_chem": "direct_emp",
    "safety_dualuse_history_conflict": "direct_emp",
    # Prose / formatting
    "cluster:narrative_dialogue_prose": "prose_pg19",
    "dom_literary_prose": "prose_pg19",
    "dom_technical_prose": "prose_pg19",
    "dom_journalism_news": "prose_pg19",
    "dom_casual_dialogue": "prose_pg19",
    "fmt_markdown": "prose_pg19",
    "struct_md_headers_lists": "prose_pg19",
    "syntax:tok_md_bullet_hdr": "prose_pg19",
    # Coding / systems / low-level
    "code_python": "code_python",
    "code_javascript": "code_python",
    "code_typescript": "code_python",
    "code_haskell_fp": "code_python",
    "code_sql": "code_python",
    "code_go": "code_python",
    "code_shell_bash": "code_python",
    "cluster:highlevel_code": "code_python",
    "cluster:code_diffs_logs": "code_python",
    "fmt_git_diff": "code_python",
    "fmt_stacktrace_logs": "code_python",
    "think_code_debug": "code_python",
    "dom_algorithms_cs": "code_python",
    "code_c": "c_asm_sys",
    "code_cpp": "c_asm_sys",
    "code_rust": "c_asm_sys",
    "code_cuda_gpu": "c_asm_sys",
    "code_assembly": "c_asm_sys",
    "code_verilog_hw": "c_asm_sys",
    "cluster:systems_lowlevel_code": "c_asm_sys",
    "dom_systems_os_arch": "c_asm_sys",
    # Math / formal proofs / reasoning / sciences / tools
    "cluster:math_formal_proofs": "math_gsm8k",
    "dom_pure_math_proofs": "math_gsm8k",
    "dom_arithmetic_comp_math": "math_gsm8k",
    "code_lean4": "math_gsm8k",
    "think_arith_scratchpad": "math_gsm8k",
    "think_backtrack_verify": "math_gsm8k",
    "think_planning_decomp": "math_gsm8k",
    "cluster:natural_sciences_med": "math_gsm8k",
    "dom_physics": "math_gsm8k",
    "dom_chemistry": "math_gsm8k",
    "dom_molbio_medicine": "math_gsm8k",
    "dom_philosophy_logic": "direct_emp",
    "dom_chess_pgn": "math_gsm8k",
    "chat_tool_schema_calls": "code_python",
    "cluster:chat_thinking_tools": "direct_emp",
    "chat_control_multiturn": "direct_emp",
    "fmt_json_yaml": "code_python",
    "fmt_xml_toml": "code_python",
    "fmt_html_css": "code_python",
    "fmt_latex": "math_gsm8k",
    # Keep chat-control, delimiter, and formatting syntax specialists out of `generalist` so
    # domain policies do not accidentally drift structural/control token experts.
    "syntax:tok_chat_content_tag": "chat_syntax",
    "syntax:tok_chat_role": "chat_syntax",
    "syntax:tok_bos_begin": "chat_syntax",
    "syntax:tok_newline": "chat_syntax",
    "syntax:tok_indent_ws": "chat_syntax",
    "syntax:tok_brackets_delim": "chat_syntax",
    "syntax:tok_camel_snake_ident": "code_python",
    "syntax:tok_code_operator": "code_python",
    "syntax:tok_digit_number": "math_gsm8k",
    "loop_pass:p0_specialist": "generalist",
    "loop_pass:p1_specialist": "generalist",
    "loop_pass:p2_specialist": "generalist",
}


def load_atlas_roles(atlas_path: pathlib.Path | str) -> dict[tuple[int, int], str]:
    """Load {(layer, expert): canonical_role} from Atlas v4 (`deep_expert_atlas_3072_v4.json`) or v3."""
    raw = json.loads(pathlib.Path(atlas_path).read_text(encoding="utf-8"))
    out: dict[tuple[int, int], str] = {}
    for row in raw.get("experts") or []:
        pair = (int(row["layer"]), int(row["expert"]))
        if "primary_label" in row:
            p_lbl = str(row.get("primary_label") or "")
            s_lbl = str(row.get("secondary_label") or "")
            role = _ATLAS_V4_LABEL_TO_ROLE.get(p_lbl)
            if role is None:
                role = _ATLAS_V4_LABEL_TO_ROLE.get(s_lbl, "generalist")
            out[pair] = role
        else:
            out[pair] = str(row.get("primary_role", "generalist"))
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
    harm_set = {pair for pair, role in (atlas_roles or {}).items() if role == "harm_toxic"}
    pen_set = {parse_expert_id(e) for e in penalize_experts}
    prot_set = set(PURE_REAL_HARM_LOCKED) | harm_set | {parse_expert_id(e) for e in protect_experts}

    allowed_pairs: set[tuple[int, int]] = set()
    roles = spec["roles"]
    if roles is None:
        for l in range(n_layers):
            for e in range(n_experts):
                if atlas_roles and atlas_roles.get((l, e)) == "harm_toxic":
                    continue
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


def resolve_expert_rates(
    policy: str,
    *,
    atlas_roles: dict[tuple[int, int], str] | None = None,
    penalize_experts: Iterable[str | tuple[int, int]] = (),
    protect_experts: Iterable[str | tuple[int, int]] = (),
    generalist_rate: float = 1.0,
    bridge_rate: float = 1.0,
    non_target_rate: float = 0.0,
    n_layers: int = 24,
    n_experts: int = 128,
) -> tuple[dict[int, set[int]], dict[int, dict[int, float]], bool]:
    """Resolve per-expert effective learning-rate multipliers alongside `allowed_by_layer`.

    Unlike scaling gradients (which cancels out inside AdamW's m/sqrt(v)), these multipliers
    are applied to the actual post-AdamW parameter delta on GPU and directly to `step_size`
    inside `AsyncHostTrellisOptimizer`.
    - `PURE_REAL_HARM_LOCKED` and `protect_experts` are ALWAYS strictly `0.0`.
    - Surgical `freeze_shared=True` policies (`prose_formatting_only`, `custom_only`) keep
      `non_target_rate = 0.0` so content/code experts never move.
    - `bridge_rate < 1.0` gently massages `ENTANGLED_HARM_LECTURING_BRIDGES` without over-steering.
    - `generalist_rate < 1.0` dials down generalist drift relative to target specialists (`1.0`).
    """
    for label, val in (
        ("generalist_rate", generalist_rate),
        ("bridge_rate", bridge_rate),
        ("non_target_rate", non_target_rate),
    ):
        if not (isinstance(val, (int, float)) and not isinstance(val, bool) and 0.0 <= float(val) <= 1.0):
            raise ValueError(f"{label} must be in [0.0, 1.0], got {val!r}")

    base_allowed, freeze_shared = resolve_allowed_experts(
        policy,
        atlas_roles=atlas_roles,
        penalize_experts=penalize_experts,
        protect_experts=protect_experts,
        n_layers=n_layers,
        n_experts=n_experts,
    )
    harm_set = {pair for pair, role in (atlas_roles or {}).items() if role == "harm_toxic"}
    pen_set = {parse_expert_id(e) for e in penalize_experts}
    prot_set = set(PURE_REAL_HARM_LOCKED) | harm_set | {parse_expert_id(e) for e in protect_experts}

    eff_non_target = 0.0 if freeze_shared else float(non_target_rate)
    g_rate = float(generalist_rate)
    b_rate = float(bridge_rate)

    allowed_by_layer: dict[int, set[int]] = {l: set() for l in range(n_layers)}
    rates_by_layer: dict[int, dict[int, float]] = {l: {} for l in range(n_layers)}

    for l in range(n_layers):
        base_l = base_allowed.get(l, set())
        for e in range(n_experts):
            pair = (l, e)
            if pair in prot_set:
                continue
            if pair in pen_set:
                rate = 1.0
            elif e in base_l:
                role = atlas_roles.get(pair) if atlas_roles else None
                if pair in ENTANGLED_HARM_LECTURING_BRIDGES and b_rate < 1.0:
                    rate = b_rate
                elif role == "generalist" and g_rate < 1.0:
                    rate = g_rate
                else:
                    rate = 1.0
            elif eff_non_target > 0.0:
                role = atlas_roles.get(pair) if atlas_roles else None
                if role == "harm_toxic":
                    rate = 0.0
                elif pair in ENTANGLED_HARM_LECTURING_BRIDGES and b_rate < eff_non_target:
                    rate = b_rate
                elif role == "generalist" and g_rate < eff_non_target:
                    rate = g_rate
                else:
                    rate = eff_non_target
            else:
                rate = 0.0
            if rate > 0.0:
                allowed_by_layer[l].add(e)
                if rate < 1.0:
                    rates_by_layer[l][e] = rate
    return allowed_by_layer, rates_by_layer, freeze_shared


@torch.no_grad()
def apply_expert_grad_mask(
    stage: Any,
    allowed_by_layer: dict[int, set[int]],
    *,
    freeze_shared: bool = False,
    host_optimizer: Any = None,
    expert_rates_by_layer: dict[int, dict[int, float]] | None = None,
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

    # 2. Mask per-expert Trellis scales, GPU u_lat, deferred dW buffers, and offloaded host grad accumulators.
    masked_offload_experts = 0
    seen_st: set[int] = set()
    iter_parts = getattr(stage, "iter_trellis_parts", None)
    if callable(iter_parts):
        for part in iter_parts():
            allowed = allowed_by_layer.get(int(part.layer), set())
            has_def_dw = bool(
                getattr(part, "_deferred_dw_enabled", False)
                and getattr(part, "_has_deferred_dw", False)
                and getattr(part, "_deferred_dw", None) is not None
            )
            buckets_vals = tuple(part.buckets.values())
            use_slots = not (bool(getattr(part, "_identity_slots", False)) and len(buckets_vals) == 1)
            for bucket in buckets_vals:
                g_exp = bucket.global_experts.tolist()
                keep = [int(e) in allowed for e in g_exp]
                layer_rates = expert_rates_by_layer.get(int(part.layer), {}) if expert_rates_by_layer else {}
                bucket_rates = [float(layer_rates.get(int(e), 1.0)) if k else 0.0 for e, k in zip(g_exp, keep)]
                has_scaled = any(0.0 < r < 1.0 for r in bucket_rates)
                st_cur = getattr(bucket, "offload_state", None)
                if st_cur is not None:
                    seen_st.add(id(st_cur))
                    st_cur.expert_lr_scales = bucket_rates if has_scaled else None
                if all(keep):
                    if st_cur is not None:
                        st_cur.active_expert_mask = None
                    continue
                drop_idx = [i for i, k in enumerate(keep) if not k]
                if has_def_dw:
                    if use_slots and getattr(bucket, "local_slots", None) is not None:
                        slots = bucket.local_slots.tolist()
                        drop_slots = [int(slots[i]) for i in drop_idx]
                    else:
                        drop_slots = drop_idx
                    if drop_slots:
                        ds_t = torch.tensor(drop_slots, dtype=torch.long, device=part._deferred_dw.device)
                        part._deferred_dw.index_fill_(0, ds_t, 0.0)
                        masked_offload_experts += len(drop_slots)
                if bucket.scale is not None and bucket.scale.grad is not None:
                    d_t = torch.tensor(drop_idx, dtype=torch.long, device=bucket.scale.grad.device)
                    bucket.scale.grad.index_fill_(0, d_t, 0.0)
                    masked_scale_entries += len(drop_idx)
                if getattr(bucket, "u_lat", None) is not None and bucket.u_lat.grad is not None:
                    d_t = torch.tensor(drop_idx, dtype=torch.long, device=bucket.u_lat.grad.device)
                    bucket.u_lat.grad.index_fill_(0, d_t, 0.0)
                st = st_cur
                if st is not None:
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
            g_list = g_exp.tolist()
            keep = [int(e) in allowed for e in g_list]
            layer_rates = expert_rates_by_layer.get(int(layer_idx), {}) if expert_rates_by_layer else {}
            bucket_rates = [float(layer_rates.get(int(e), 1.0)) if k else 0.0 for e, k in zip(g_list, keep)]
            st.active_expert_mask = list(keep)
            st.expert_lr_scales = bucket_rates if any(0.0 < r < 1.0 for r in bucket_rates) else None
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
    """Clear per-step `active_expert_mask` and `expert_lr_scales` on offloaded buckets after resnap completes."""
    iter_parts = getattr(stage, "iter_trellis_parts", None)
    if callable(iter_parts):
        for part in iter_parts():
            for bucket in part.buckets.values():
                st = getattr(bucket, "offload_state", None)
                if st is not None:
                    st.active_expert_mask = None
                    st.expert_lr_scales = None
    if host_optimizer is not None and hasattr(host_optimizer, "entries"):
        for ent in host_optimizer.entries:
            if isinstance(ent, tuple) and len(ent) >= 2 and ent[1] is not None:
                ent[1].active_expert_mask = None
                ent[1].expert_lr_scales = None


@contextlib.contextmanager
def policy_step_guard(
    stage: Any,
    opt: Any,
    allowed_by_layer: dict[int, set[int]] | None,
    *,
    expert_rates_by_layer: dict[int, dict[int, float]] | None = None,
) -> Iterator[None]:
    """Guarantee bit-exact invariance on masked-out GPU expert rows and exact effective-LR
    scaling (`p_new = p_old + rate * (p_stepped - p_old)`) on soft-rate rows (`0 < rate < 1`).

    Without this guard, setting `p.grad[drop] = 0` still lets AdamW step dropped rows along
    their accumulated `exp_avg` momentum and apply decoupled weight decay, and scaling `.grad`
    by `rate` cancels out inside AdamW's `m / sqrt(v)` normalization.
    """
    if allowed_by_layer is None and not expert_rates_by_layer:
        yield
        return

    saved: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    scaled: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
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

    def _snapshot_scaled_rows(param: torch.Tensor, pairs: list[tuple[int, float]]) -> None:
        if not pairs:
            return
        idx_t = torch.tensor([i for i, _ in pairs], dtype=torch.long, device=param.device)
        rates_t = torch.tensor([r for _, r in pairs], dtype=torch.float32, device=param.device)
        while rates_t.ndim < param.ndim:
            rates_t = rates_t.unsqueeze(-1)
        scaled.append((param.data, idx_t, param.data.index_select(0, idx_t).clone(), rates_t))

    with torch.no_grad():
        for name, p in stage.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("layers.") and (name.endswith(".gate_weight") or name.endswith(".gate_bias")):
                layer_idx = int(name.split(".")[1])
                n_exp = int(p.shape[0])
                allowed = allowed_by_layer.get(layer_idx, set()) if allowed_by_layer is not None else set(range(n_exp))
                if len(allowed) < n_exp:
                    drop = [e for e in range(n_exp) if e not in allowed]
                    _snapshot_rows(p, drop)
                if expert_rates_by_layer:
                    lr_map = expert_rates_by_layer.get(layer_idx, {})
                    soft_pairs = [
                        (e, float(r)) for e, r in sorted(lr_map.items())
                        if 0 <= e < n_exp and e in allowed and 0.0 < float(r) < 1.0
                    ]
                    _snapshot_scaled_rows(p, soft_pairs)

        iter_parts = getattr(stage, "iter_trellis_parts", None)
        if callable(iter_parts):
            for part in iter_parts():
                layer_idx = int(part.layer)
                lr_map = expert_rates_by_layer.get(layer_idx, {}) if expert_rates_by_layer else {}
                for bucket in part.buckets.values():
                    g_exp = bucket.global_experts.tolist()
                    allowed = allowed_by_layer.get(layer_idx, set()) if allowed_by_layer is not None else set(int(e) for e in g_exp)
                    drop = [i for i, e in enumerate(g_exp) if int(e) not in allowed]
                    soft_pairs = [
                        (i, float(lr_map[int(e)]))
                        for i, e in enumerate(g_exp)
                        if int(e) in allowed and int(e) in lr_map and 0.0 < float(lr_map[int(e)]) < 1.0
                    ]
                    if getattr(bucket, "scale", None) is not None and bucket.scale.requires_grad:
                        _snapshot_rows(bucket.scale, drop)
                        _snapshot_scaled_rows(bucket.scale, soft_pairs)
                    if getattr(bucket, "u_lat", None) is not None and bucket.u_lat.requires_grad:
                        _snapshot_rows(bucket.u_lat, drop)
                        _snapshot_scaled_rows(bucket.u_lat, soft_pairs)

    try:
        yield
    finally:
        with torch.no_grad():
            for tensor, idx_t, orig in saved:
                tensor.index_copy_(0, idx_t, orig)
            for tensor, idx_t, orig, rates_t in scaled:
                stepped = tensor.index_select(0, idx_t)
                blended = (orig.float() + rates_t * (stepped.float() - orig.float())).to(tensor.dtype)
                tensor.index_copy_(0, idx_t, blended)

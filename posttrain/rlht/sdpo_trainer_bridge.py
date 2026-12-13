"""Hindsight-SDPO + Pure-CE + Reference-Free Margin training bridge for RLHT targets.

Consumes `rlht_sdpo_targets.jsonl` exported by `RLHTStore.export_training_pack()` and computes
exact chunked gradients on `StandaloneInklingStage` (Box-12 Trellis quant, zero unmodified-base KL):
  - `self_correction_sdpo`: Hindsight-SDPO reverse-KL from privileged teacher_prompt -> clean
    student_prompt on `y_fixed`, plus per-reply CE and optional reference-free SimPO margin vs `y_bad`.
  - `human_gold_edit`: Per-reply pure CE on human gold `y_fixed` + reference-free margin vs `y_bad`.
  - `hold_firm_pushback` / `good_exemplar`: Per-reply pure CE preserving honest pushback & voice.

Every loss term is normalized per-reply (never raw token sum) so long responses never hijack
step gradients.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .expert_policy import apply_expert_grad_mask, resolve_allowed_experts


@dataclass(frozen=True)
class TokenizedRLHTExample:
    target_id: str
    target_kind: str
    effort: float
    student_prefix: list[int]
    teacher_prefix: list[int]
    y_fixed_ids: list[int]
    y_bad_ids: list[int]
    has_hindsight: bool
    expert_policy: str = "all_non_harm"
    penalize_experts: tuple[str, ...] = ()
    protect_experts: tuple[str, ...] = ()
    aspect_scores: tuple[tuple[str, int], ...] = ()
    human_comment: str = ""


def encode_assistant_target(tok: Any, answer_text: str, thinking_text: str = "") -> list[int]:
    """Encode a target assistant completion using Inkling's native role/content markers."""
    parts: list[str] = []
    if thinking_text.strip():
        parts.append(f"<|message_model|><|content_thinking|>{thinking_text.strip()}<|end_message|>")
    parts.append(f"<|message_model|><|content_text|>{answer_text.strip()}<|end_message|><|content_model_end_sampling|>")
    return tok.encode("".join(parts), add_special_tokens=False)


def tokenize_rlht_target(
    tok: Any,
    row: dict[str, Any],
    *,
    max_seq_len: int = 4096,
    include_thinking_in_target: bool = False,
) -> TokenizedRLHTExample | None:
    """Convert one exported `rlht_sdpo_targets.jsonl` record into exact token spans."""
    s_msgs = row.get("student_prompt_messages") or []
    t_msgs = row.get("teacher_prompt_messages") or s_msgs
    y_fixed_text = (row.get("y_fixed_text") or "").strip()
    y_bad_text = (row.get("y_bad_text") or "").strip()
    target_kind = str(row.get("target_kind", "human_gold_edit"))
    if not s_msgs or (not y_fixed_text and not (target_kind == "aspect_critique" and y_bad_text)):
        return None

    effort = float(row.get("effort", 0.6))
    s_str = tok.apply_chat_template(s_msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=effort)
    t_str = tok.apply_chat_template(t_msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=effort)
    s_ids = tok.encode(s_str, add_special_tokens=False)
    t_ids = tok.encode(t_str, add_special_tokens=False)

    y_fixed_think = (row.get("y_fixed_think") or "") if include_thinking_in_target else ""
    y_fixed_ids = encode_assistant_target(tok, y_fixed_text, y_fixed_think) if y_fixed_text else []
    y_bad_ids = encode_assistant_target(tok, y_bad_text, "") if y_bad_text else []

    if y_fixed_ids and len(s_ids) + len(y_fixed_ids) > max_seq_len:
        return None
    if not y_fixed_ids and (not y_bad_ids or len(s_ids) + len(y_bad_ids) > max_seq_len):
        return None
    has_hindsight = bool(y_fixed_ids) and (t_ids != s_ids) and (len(t_ids) + len(y_fixed_ids) <= max_seq_len)
    if y_fixed_ids and y_bad_ids and len(s_ids) + len(y_bad_ids) > max_seq_len:
        y_bad_ids = []

    raw_aspects = row.get("aspect_scores") or {}
    aspects_tuple = tuple(sorted((str(k), int(v)) for k, v in raw_aspects.items() if v is not None))

    return TokenizedRLHTExample(
        target_id=str(row.get("target_id", "")),
        target_kind=target_kind,
        effort=effort,
        student_prefix=s_ids,
        teacher_prefix=t_ids if has_hindsight else s_ids,
        y_fixed_ids=y_fixed_ids,
        y_bad_ids=y_bad_ids,
        has_hindsight=has_hindsight,
        expert_policy=str(row.get("expert_policy") or "all_non_harm"),
        penalize_experts=tuple(str(x) for x in (row.get("penalize_experts") or ())),
        protect_experts=tuple(str(x) for x in (row.get("protect_experts") or ())),
        aspect_scores=aspects_tuple,
        human_comment=str(row.get("human_comment") or row.get("teacher_note") or ""),
    )


def load_rlht_dataset(
    jsonl_path: pathlib.Path | str,
    tok: Any,
    *,
    max_seq_len: int = 4096,
    include_thinking_in_target: bool = False,
) -> list[TokenizedRLHTExample]:
    items: list[TokenizedRLHTExample] = []
    p = pathlib.Path(jsonl_path)
    if not p.exists():
        return items
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ex = tokenize_rlht_target(
            tok,
            json.loads(line),
            max_seq_len=max_seq_len,
            include_thinking_in_target=include_thinking_in_target,
        )
        if ex is not None:
            items.append(ex)
    return items


def backward_rlht_example(
    stage: Any,
    ex: TokenizedRLHTExample,
    *,
    forward_fn: Callable[[Any, list[int], list[list[int]]], torch.Tensor],
    capped_log_probs_fn: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
    distillation_loss_fn: Callable[..., torch.Tensor],
    beta_sdpo: float = 0.5,
    w_ce: float = 1.0,
    w_margin: float = 0.25,
    w_neg_only: float = 0.15,
    simpo_gamma: float = 0.5,
    simpo_beta: float = 2.0,
    chunk: int = 512,
    loss_scale: float = 1.0,
    atlas_roles: dict[tuple[int, int], str] | None = None,
    host_optimizer: Any = None,
    protect_experts: Iterable[str | tuple[int, int]] = (),
    allowed_by_layer: dict[int, set[int]] | None = None,
    expert_rates_by_layer: dict[int, dict[int, float]] | None = None,
    freeze_shared: bool | None = None,
) -> dict[str, float]:
    """Accumulate chunked gradients for one RLHT example into `stage` parameters.

    Uses zero unmodified-base KL:
      - `y_fixed`: Hindsight-SDPO reverse KL (when `ex.has_hindsight` and `beta_sdpo > 0`)
        + per-reply mean CE (`w_ce`).
      - `(y_fixed, y_bad)`: reference-free SimPO margin loss (`w_margin`) pushing down
        length-normalized logprob of `y_bad` relative to `y_fixed`.
      - `aspect_critique` (negative-only without a full rewrite): bounded unlikelihood
        penalty (`w_neg_only`) masked strictly to `ex.expert_policy` / `ex.penalize_experts`
        so untouched content/reasoning experts receive strictly 0.0 gradient.
    """
    head = stage.unembed_weight
    cap = float(stage.config.final_logit_cap)
    device = head.device

    # Negative-only aspect critique (e.g. penalize formatting/prose experts without touching content).
    if not ex.y_fixed_ids:
        if not ex.y_bad_ids or w_neg_only <= 0.0:
            return {"ce_loss": 0.0, "sdpo_kl": 0.0, "margin_loss": 0.0, "mean_lp_pos": 0.0, "pos_tokens": 0.0, "neg_tokens": 0.0}
        student_neg = forward_fn(stage, ex.student_prefix, [ex.y_bad_ids])
        leaf_neg = student_neg.detach().requires_grad_(True)
        y_neg = torch.tensor(ex.y_bad_ids, dtype=torch.long, device=device)
        n_neg = len(ex.y_bad_ids)
        # Bounded sigmoid unlikelihood: push down high-prob slop tokens smoothly without gradient blowup.
        neg_loss_val = 0.0
        lp_sum = 0.0
        for o0 in range(0, n_neg, chunk):
            o1 = min(o0 + chunk, n_neg)
            lp = capped_log_probs_fn(leaf_neg[o0:o1], head, cap).gather(1, y_neg[o0:o1, None]).squeeze(1)
            lp_sum += float(lp.detach().sum().item())
            # -log(1 - p) clamped softly: softplus(lp + 2.0) decays cleanly once token prob drops.
            pen = F.softplus(lp + 2.0).sum() * (w_neg_only * loss_scale / max(1, n_neg))
            neg_loss_val += float(pen.item())
            pen.backward()
        student_neg.backward(leaf_neg.grad)
        if allowed_by_layer is not None:
            allowed = allowed_by_layer
            fs = bool(freeze_shared) if freeze_shared is not None else False
        else:
            allowed, fs = resolve_allowed_experts(
                ex.expert_policy,
                atlas_roles=atlas_roles,
                penalize_experts=ex.penalize_experts,
                protect_experts=tuple(ex.protect_experts) + tuple(protect_experts),
            )
        mask_stats = apply_expert_grad_mask(
            stage,
            allowed,
            freeze_shared=fs,
            host_optimizer=host_optimizer,
            expert_rates_by_layer=expert_rates_by_layer,
        )
        return {
            "ce_loss": 0.0,
            "sdpo_kl": 0.0,
            "margin_loss": neg_loss_val,
            "mean_lp_pos": 0.0,
            "mean_lp_neg": lp_sum / max(1, n_neg),
            "pos_tokens": 0.0,
            "neg_tokens": float(n_neg),
            **{k: float(v) for k, v in mask_stats.items()},
        }

    # 1. Optional privileged hindsight teacher forward (no grad).
    teacher_h: torch.Tensor | None = None
    if ex.has_hindsight and beta_sdpo > 0.0:
        with torch.no_grad():
            teacher_h = forward_fn(stage, ex.teacher_prefix, [ex.y_fixed_ids])

    # 2. Student forward on y_fixed (under clean un-hinted student_prefix).
    student_pos = forward_fn(stage, ex.student_prefix, [ex.y_fixed_ids])
    leaf_pos = student_pos.detach().requires_grad_(True)
    y_pos = torch.tensor(ex.y_fixed_ids, dtype=torch.long, device=device)
    n_pos = len(ex.y_fixed_ids)

    ce_val = 0.0
    pos_lp_sum = 0.0
    # First pass over chunks: compute CE gradient + exact mean log-prob for margin.
    with torch.no_grad():
        for o0 in range(0, n_pos, chunk):
            o1 = min(o0 + chunk, n_pos)
            lp = capped_log_probs_fn(leaf_pos[o0:o1], head, cap).gather(1, y_pos[o0:o1, None]).squeeze(1)
            pos_lp_sum += float(lp.sum().item())
    mean_lp_pos = pos_lp_sum / max(1, n_pos)

    # Compute optional reference-free SimPO margin coefficient dL_margin / d(mean_lp_pos).
    margin_loss_val = 0.0
    d_margin_d_pos = 0.0
    d_margin_d_neg = 0.0
    student_neg: torch.Tensor | None = None
    leaf_neg: torch.Tensor | None = None
    y_neg: torch.Tensor | None = None
    n_neg = len(ex.y_bad_ids)

    if ex.y_bad_ids and w_margin > 0.0:
        student_neg = forward_fn(stage, ex.student_prefix, [ex.y_bad_ids])
        leaf_neg = student_neg.detach().requires_grad_(True)
        y_neg = torch.tensor(ex.y_bad_ids, dtype=torch.long, device=device)
        neg_lp_sum = 0.0
        with torch.no_grad():
            for o0 in range(0, n_neg, chunk):
                o1 = min(o0 + chunk, n_neg)
                lp = capped_log_probs_fn(leaf_neg[o0:o1], head, cap).gather(1, y_neg[o0:o1, None]).squeeze(1)
                neg_lp_sum += float(lp.sum().item())
        mean_lp_neg = neg_lp_sum / max(1, n_neg)
        z = simpo_beta * (mean_lp_pos - mean_lp_neg) - simpo_gamma
        # L_margin = softplus(-z) = log(1 + exp(-z)); dL/dz = -sigmoid(-z)
        z_t = torch.tensor(z, dtype=torch.float32)
        margin_loss_val = float(F.softplus(-z_t).item())
        sig = float(torch.sigmoid(-z_t).item())
        d_margin_d_pos = -w_margin * simpo_beta * sig * loss_scale
        d_margin_d_neg = +w_margin * simpo_beta * sig * loss_scale

    # Accumulate CE + margin gradient on leaf_pos in chunks.
    pos_coeff = (-w_ce * loss_scale + d_margin_d_pos) / max(1, n_pos)
    for o0 in range(0, n_pos, chunk):
        o1 = min(o0 + chunk, n_pos)
        lp = capped_log_probs_fn(leaf_pos[o0:o1], head, cap).gather(1, y_pos[o0:o1, None]).squeeze(1)
        ce_val += float((-lp.sum() / max(1, n_pos)).item())
        (pos_coeff * lp.sum()).backward()

    # Accumulate Hindsight-SDPO reverse KL gradient on leaf_pos.
    sdpo_kl_val = 0.0
    if teacher_h is not None:
        target = {"kind": "live", "hidden": teacher_h, "head": head}
        kl = distillation_loss_fn(
            leaf_pos,
            head,
            torch.ones(n_pos, device=device),
            target,
            cap,
            n_pos,
            chunk=chunk,
            reverse_kl_weight=1.0,
        )
        (beta_sdpo * loss_scale * kl).backward()
        sdpo_kl_val = float(kl.item())
        del teacher_h, target, kl

    student_pos.backward(leaf_pos.grad)

    # Accumulate margin push-down gradient on leaf_neg in chunks.
    if student_neg is not None and leaf_neg is not None and y_neg is not None and abs(d_margin_d_neg) > 0.0:
        neg_coeff = d_margin_d_neg / max(1, n_neg)
        for o0 in range(0, n_neg, chunk):
            o1 = min(o0 + chunk, n_neg)
            lp = capped_log_probs_fn(leaf_neg[o0:o1], head, cap).gather(1, y_neg[o0:o1, None]).squeeze(1)
            (neg_coeff * lp.sum()).backward()
        student_neg.backward(leaf_neg.grad)

    if allowed_by_layer is not None:
        allowed = allowed_by_layer
        fs = bool(freeze_shared) if freeze_shared is not None else False
    else:
        allowed, fs = resolve_allowed_experts(
            ex.expert_policy,
            atlas_roles=atlas_roles,
            penalize_experts=ex.penalize_experts,
            protect_experts=tuple(ex.protect_experts) + tuple(protect_experts),
        )
    mask_stats = apply_expert_grad_mask(
        stage,
        allowed,
        freeze_shared=fs,
        host_optimizer=host_optimizer,
        expert_rates_by_layer=expert_rates_by_layer,
    )

    return {
        "ce_loss": ce_val,
        "sdpo_kl": sdpo_kl_val,
        "margin_loss": margin_loss_val,
        "mean_lp_pos": mean_lp_pos,
        "pos_tokens": float(n_pos),
        "neg_tokens": float(n_neg),
        **{k: float(v) for k, v in mask_stats.items()},
    }

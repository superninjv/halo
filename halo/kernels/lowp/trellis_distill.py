"""Chunked exact Forward + Reverse KL distillation loss from final hidden states.

Processes ``chunk`` token positions at a time (default ``2048`` -> ~1.64 GiB peak FP32 logits at
200K vocab), never materializing a full ``[tokens, vocab]`` logit tensor while keeping exact
FP32 gradients with respect to student final hidden states.

Supports:
- Live teacher (``kind="live"``): exact full-vocab Forward KL ``KL(p_T || p_S)`` and optional
  Reverse KL ``KL(p_S || p_T)`` blend ``(1 - beta) * FKL + beta * RKL`` with zero extra matmuls.
- Disk top-k teacher (``kind="top_k"``): exact coarsened ``(k + 1)``-bucket Forward + Reverse KL.
- Optional logit softcapping (``softcap > 0.0``, e.g. ``30.0`` for Inkling 2 / Gemma 4; ``0.0`` for
  uncapped heads).
- Per-token float32 ``token_weights`` (e.g. prompt=0.03, reply=1.0, highctx=1.5, ultra_1m=2.5,
  pad/ignored=0.0) and optional per-token hard-CE mixing (``text_weight``).
- Native DP/CP global normalization via caller-supplied ``normalizer``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

DEFAULT_CHUNK: int = 2048
DEFAULT_REVERSE_KL_WEIGHT: float = 0.08
SMALLEST_MASS: float = 1e-12


def capped_log_probs(hidden: torch.Tensor, head: torch.Tensor, softcap: float = 0.0) -> torch.Tensor:
    """Compute FP32 log-probabilities ``[n, vocab]`` with optional ``softcap * tanh(logits / softcap)``."""
    logits = hidden.float() @ head.float().T
    if softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    return torch.log_softmax(logits, dim=-1)


@torch.no_grad()
def teacher_top_k(
    hidden: torch.Tensor,
    head: torch.Tensor,
    k: int,
    *,
    softcap: float = 0.0,
    chunk: int = DEFAULT_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract teacher's top-``k`` token ids ``int32 [n, k]`` and log-probs ``fp32 [n, k]`` in chunks."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    ids: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    for first in range(0, hidden.shape[0], chunk):
        top = capped_log_probs(hidden[first : first + chunk], head, softcap).topk(k, dim=-1)
        ids.append(top.indices.int())
        values.append(top.values)
    if not ids:
        return (
            torch.empty((0, k), dtype=torch.int32, device=hidden.device),
            torch.empty((0, k), dtype=torch.float32, device=hidden.device),
        )
    return torch.cat(ids, dim=0), torch.cat(values, dim=0)


def _kl_full(
    student_log_p: torch.Tensor,
    teacher_log_p: torch.Tensor,
    reverse_kl_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position ``(mixed_kl, forward_kl)`` from two ``[c, V]`` log-probability tensors."""
    pt = teacher_log_p.exp()
    fkl = (pt * (teacher_log_p - student_log_p)).sum(dim=-1)
    if reverse_kl_weight > 0.0:
        ps = student_log_p.exp()
        rkl = (ps * (student_log_p - teacher_log_p)).sum(dim=-1)
        mixed = (1.0 - reverse_kl_weight) * fkl + reverse_kl_weight * rkl
        return mixed, fkl
    return fkl, fkl


def _kl_top_k(
    student_log_p: torch.Tensor,
    ids: torch.Tensor,
    teacher_log_p: torch.Tensor,
    reverse_kl_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position ``(mixed_kl, forward_kl)`` on the ``(k + 1)``-bucket coarsening."""
    picked = student_log_p.gather(-1, ids.long())
    pt_head = teacher_log_p.exp()
    ps_head = picked.exp()
    pt_tail = (1.0 - pt_head.sum(dim=-1)).clamp_min(SMALLEST_MASS)
    ps_tail = (1.0 - ps_head.sum(dim=-1)).clamp_min(SMALLEST_MASS)
    log_pt_tail = pt_tail.log()
    log_ps_tail = ps_tail.log()

    fkl = (pt_head * (teacher_log_p - picked)).sum(dim=-1) + pt_tail * (log_pt_tail - log_ps_tail)
    if reverse_kl_weight > 0.0:
        rkl = (ps_head * (picked - teacher_log_p)).sum(dim=-1) + ps_tail * (log_ps_tail - log_pt_tail)
        mixed = (1.0 - reverse_kl_weight) * fkl + reverse_kl_weight * rkl
        return mixed, fkl
    return fkl, fkl


def position_losses(
    student_log_p: torch.Tensor,
    target: Mapping[str, Any],
    part: slice,
    softcap: float,
    reverse_kl_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-position ``(kl, cross_entropy)`` for one chunk slice."""
    kind = target["kind"]
    if kind == "live":
        with torch.no_grad():
            teacher = capped_log_probs(target["hidden"][part], target["head"], softcap)
        kl, _ = _kl_full(student_log_p, teacher, reverse_kl_weight=reverse_kl_weight)
    elif kind == "top_k":
        kl, _ = _kl_top_k(
            student_log_p,
            target["ids"][part],
            target["log_probs"][part].float(),
            reverse_kl_weight=reverse_kl_weight,
        )
    else:
        raise ValueError(f"unsupported distillation target kind {kind!r}; expected 'live' or 'top_k'")

    labels = target.get("labels")
    if labels is None:
        return kl, torch.zeros_like(kl)
    cross_entropy = -student_log_p.gather(-1, labels[part].clamp_min(0).long()[:, None])[:, 0]
    return kl, cross_entropy


class _ChunkedMixedKL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        head: torch.Tensor,
        token_weights: torch.Tensor,
        target: Mapping[str, Any],
        softcap: float,
        reverse_kl_weight: float,
        chunk: int,
        global_weight_sum: float,
    ) -> torch.Tensor:
        if chunk <= 0:
            raise ValueError(f"chunk must be positive, got {chunk}")
        if not (0.0 <= reverse_kl_weight <= 1.0):
            raise ValueError(f"reverse_kl_weight must be in [0, 1], got {reverse_kl_weight}")
        if bool((token_weights < 0).any().item()):
            raise ValueError("token_weights must be non-negative for chunk-skip invariance")
        grad = torch.zeros_like(hidden, dtype=torch.float32)
        total = torch.zeros((), dtype=torch.float32, device=hidden.device)
        beta = float(reverse_kl_weight)
        text_w = target.get("text_weight")
        for first in range(0, hidden.shape[0], chunk):
            part = slice(first, first + chunk)
            w = token_weights[part]
            if not bool((w > 0).any().item()):
                continue
            with torch.enable_grad():
                piece = hidden[part].detach().float().requires_grad_(True)
                student = capped_log_probs(piece, head, softcap)
                kl, cross_entropy = position_losses(student, target, part, softcap, reverse_kl_weight=beta)
                if text_w is None:
                    pos_loss = kl
                else:
                    tw = text_w[part]
                    pos_loss = (1.0 - tw) * kl + tw * cross_entropy
                chunk_sum = (pos_loss * w).sum()
                (piece_grad,) = torch.autograd.grad(chunk_sum, piece)
            grad[part] = piece_grad
            total += chunk_sum.detach()
        denom = max(float(global_weight_sum), 1e-12)
        ctx.save_for_backward(grad)
        ctx.denom = denom
        ctx.input_dtype = hidden.dtype
        return total / denom

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (grad,) = ctx.saved_tensors
        grad_in = (grad * (grad_output.float() / ctx.denom)).to(ctx.input_dtype)
        return grad_in, None, None, None, None, None, None, None


def distillation_loss(
    hidden: torch.Tensor,
    head: torch.Tensor,
    keep_or_weights: torch.Tensor,
    target: Mapping[str, Any],
    *,
    softcap: float = 0.0,
    normalizer: float | None = None,
    chunk: int = DEFAULT_CHUNK,
    reverse_kl_weight: float = DEFAULT_REVERSE_KL_WEIGHT,
) -> torch.Tensor:
    """Weighted chunked exact Forward/Reverse KL distillation loss, differentiable in ``hidden``.

    When ``normalizer`` is omitted, divides by ``keep_or_weights.float().sum()`` (clamped to ``1e-12``).
    """
    weights = keep_or_weights.float() if keep_or_weights.dtype != torch.float32 else keep_or_weights
    if normalizer is None:
        normalizer = float(weights.sum().item())
    return _ChunkedMixedKL.apply(
        hidden,
        head,
        weights,
        target,
        float(softcap),
        float(reverse_kl_weight),
        int(chunk),
        float(normalizer),
    )

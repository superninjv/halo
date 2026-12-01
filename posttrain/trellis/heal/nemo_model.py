# SPDX-License-Identifier: FSL-1.1-ALv2
"""NeMo AutoModel Inkling-2-Mini helpers: unpadded head cache, softcap, and final hidden states."""

from __future__ import annotations

import torch
from torch.distributed.tensor import DTensor


def text_config(model: torch.nn.Module):
    return getattr(model, "text_config", None) or model.config


def softcap(model: torch.nn.Module) -> float:
    return float(text_config(model).final_logit_softcapping)


def usable_head(model: torch.nn.Module, *, refresh: bool = False, fp32: bool = False) -> torch.Tensor:
    attr = "heal_usable_head_fp32" if fp32 else "heal_usable_head"
    if not refresh:
        cached = getattr(model, attr, None)
        if cached is not None:
            return cached
    if fp32:
        base = usable_head(model, refresh=refresh, fp32=False)
        out = base.float().contiguous()
        setattr(model, attr, out)
        return out
    w = model.lm_head.weight
    full = w.full_tensor() if isinstance(w, DTensor) else w
    unpadded = full[: int(text_config(model).unpadded_vocab_size)].detach()
    model.heal_usable_head = unpadded
    return unpadded


def final_hidden(
    model: torch.nn.Module,
    *,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    padding_mask: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    seq_lens_padded: torch.Tensor | None = None,
) -> torch.Tensor:
    kw: dict = {"input_ids": input_ids, "output_hidden_states": True, "logits_to_keep": 1}
    for name, val in (
        ("position_ids", position_ids),
        ("padding_mask", padding_mask),
        ("attention_mask", attention_mask),
        ("seq_lens", seq_lens),
        ("seq_lens_padded", seq_lens_padded),
    ):
        if val is not None:
            kw[name] = val
    return model(**kw).hidden_states

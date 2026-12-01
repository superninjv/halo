# SPDX-License-Identifier: FSL-1.1-ALv2
"""Standalone PyTorch / FSDP2 / DDP distillation trainer for Inkling-2-Mini's DSpark MTP drafter.

Architecture parity matches Thinking Machines' shipped `mtp.safetensors` (635.80 MB, 54 BF16
tensors, 317,897,872 parameters) and vLLM's `Inkling2DSparkModel` bit-for-bit:
- 3 dense transformer layers (`hidden_size=2304`, `num_attention_heads=24`,
  `num_key_value_heads=8`, `head_dim=128`, `intermediate_size=9216`), layers `[0, 2]` local
  sliding window (`1024` context tokens before block start + 8-token block = 1032), layer `1`
  full causal prefix + 8-token block.
- DFlare context feature mixing: `fuse_weight [4, 4]` (`softmax(dim=-1)` over target visits
  `[5, 23, 41, 48]`, where `5/23/41` are `state.partial` entering visits `5/23/41` of the
  48-visit looped Inkling2 model and `48` is the post-final-norm state) -> per-layer
  `dflare_norm` -> dedicated context projections (`k_proj_ctx`, `v_proj_ctx`, `k_norm_ctx`)
  + NeoX FP32 RoPE (`rope_theta=1e6`).
- Block input (`block_size=8`): slot `0` gets `embed_norm(embed_tokens(anchor_token))`, slots
  `1..7` get learned `mask_embed [2304]`. Slots `1..7` (`K = block_size - 1 = 7`) predict the
  7 speculative tokens `t_{a+1} .. t_{a+7}` from context strictly before anchor `a` (`< a`).
- Recurrent hidden-space Markov head (`markov_head_type="rnn_hidden"`, `markov_rank=256`):
  `f_rnn` from `taps[a - 1]` via `fuse_weight[3]` + `markov_head.dflare_norm`; recurrent gate
  over `[state (256), markov_w1[prev_tok] (256), h_s (2304), f_rnn (2304)] -> 3 * 256`;
  residual hidden correction `delta_h = hidden_out(tanh(out_raw))` added directly in hidden
  space before the shared frozen `lm_head` (`unpadded_vocab_size=200058`) and `softcap=30.0`.
  By linearity of `lm_head`, `lm_head(h_s + delta_h) == lm_head(h_s) + (lm_head @ W_out) @ z + lm_head @ b_out`,
  matching vLLM's folded Markov head without ever materializing `[M, 200058]` logits!

Chunked FP32 distillation (`_ChunkedMTPDistillLoss`) supports exact Forward KL, optional
Reverse KL mix, optional Total-Variation (L1) acceptance proxy, and optional hard CE, while
computing exact per-slot speculative acceptance rates (`accept@0..6`, `tau_prob`, `tau_greedy`)
in the same pass with zero extra matmuls.

Drop-in export writes `mtp.safetensors` with the exact 54 BF16 keys (`metadata={"format": "pt"}`)
and `SHA256SUMS` (`sha256sum -c` verifiable), directly loadable by vLLM and our RX 9060 XT runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.distributed.tensor import DTensor

from heal.pack_shards import IGNORED_LABEL, PAD_SENTINEL

logger = logging.getLogger(__name__)

# Canonical Inkling-2-Mini defaults from config.json.
DEFAULT_CHUNK_TOKENS = 1024
DEFAULT_SOFTCAP = 30.0
DEFAULT_UNPADDED_VOCAB = 200058
DEFAULT_PADDED_VOCAB = 201024


# ========================================================================================
# 1. Configuration & Checkpoint Schema
# ========================================================================================


@dataclass
class DSparkMTPConfig:
    """Exact configuration of Inkling-2-Mini's 3-layer DSpark/DFlare MTP drafter."""

    hidden_size: int = 2304
    num_hidden_layers: int = 3
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9216
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    local_layer_ids: tuple[int, ...] = (0, 2)
    sliding_window_size: int = 1024
    block_size: int = 8
    markov_rank: int = 256
    markov_head_type: str = "rnn_hidden"
    target_layer_ids: tuple[int, ...] = (5, 23, 41, 48)
    vocab_size: int = DEFAULT_PADDED_VOCAB
    unpadded_vocab_size: int = DEFAULT_UNPADDED_VOCAB
    final_logit_softcapping: float = DEFAULT_SOFTCAP
    q_bias: bool = False
    o_bias: bool = False
    torch_dtype: str = "bfloat16"

    @property
    def num_speculative_tokens(self) -> int:
        return self.block_size - 1

    @property
    def num_target_taps(self) -> int:
        return len(self.target_layer_ids)

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    def validate(self) -> None:
        if self.block_size < 2:
            raise ValueError(f"block_size must be >= 2, got {self.block_size}")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for NeoX RoPE, got {self.head_dim}")
        if self.markov_head_type != "rnn_hidden":
            raise ValueError(f"expected markov_head_type='rnn_hidden', got {self.markov_head_type!r}")
        if self.markov_rank <= 0:
            raise ValueError(f"markov_rank must be positive, got {self.markov_rank}")
        if self.q_bias or self.o_bias:
            raise ValueError("Inkling2 DSpark draft attention projections have no biases")
        if not self.target_layer_ids:
            raise ValueError("target_layer_ids must be non-empty")
        if self.unpadded_vocab_size > self.vocab_size:
            raise ValueError(
                f"unpadded_vocab_size ({self.unpadded_vocab_size}) > vocab_size ({self.vocab_size})"
            )

    @classmethod
    def from_model_config_json(cls, path: Path | str) -> "DSparkMTPConfig":
        """Load directly from Inkling-2-Mini's `config.json` (or model directory)."""
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        raw = json.loads(p.read_text(encoding="utf-8"))
        mtp = raw.get("mtp_config")
        if not isinstance(mtp, dict):
            raise ValueError(f"{p} does not contain an 'mtp_config' section")
        text = raw.get("text_config") or raw
        cfg = cls(
            hidden_size=int(mtp["hidden_size"]),
            num_hidden_layers=int(mtp["num_hidden_layers"]),
            num_attention_heads=int(mtp["num_attention_heads"]),
            num_key_value_heads=int(mtp["num_key_value_heads"]),
            head_dim=int(mtp["head_dim"]),
            intermediate_size=int(mtp["intermediate_size"]),
            max_position_embeddings=int(mtp["max_position_embeddings"]),
            rms_norm_eps=float(mtp.get("rms_norm_eps", 1e-6)),
            rope_theta=float(mtp.get("rope_theta", 1000000.0)),
            local_layer_ids=tuple(int(i) for i in mtp.get("local_layer_ids", ())),
            sliding_window_size=int(mtp.get("sliding_window_size", 1024)),
            block_size=int(mtp["block_size"]),
            markov_rank=int(mtp["markov_rank"]),
            markov_head_type=str(mtp["markov_head_type"]),
            target_layer_ids=tuple(int(i) for i in mtp["target_layer_ids"]),
            vocab_size=int(text["vocab_size"]),
            unpadded_vocab_size=int(text.get("unpadded_vocab_size", text["vocab_size"])),
            final_logit_softcapping=float(text.get("final_logit_softcapping", DEFAULT_SOFTCAP)),
            q_bias=bool(mtp.get("q_bias", False)),
            o_bias=bool(mtp.get("o_bias", False)),
            torch_dtype=str(mtp.get("torch_dtype", "bfloat16")),
        )
        cfg.validate()
        return cfg

    def expected_tensor_shapes(self) -> dict[str, tuple[int, ...]]:
        """Exact mapping of all expected `mtp.safetensors` keys -> shapes."""
        h = self.hidden_size
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        d = self.head_dim
        inter = self.intermediate_size
        r = self.markov_rank
        shapes: dict[str, tuple[int, ...]] = {
            "fuse_weight": (self.num_hidden_layers + 1, self.num_target_taps),
            "mask_embed": (h,),
            "norm.weight": (h,),
            "markov_head.dflare_norm.weight": (h,),
            "markov_head.markov_w1.weight": (self.vocab_size, r),
            "markov_head.rnn_proj.weight": (3 * r, 2 * r + 2 * h),
            "markov_head.rnn_proj.bias": (3 * r,),
            "markov_head.hidden_out.weight": (h, r),
            "markov_head.hidden_out.bias": (h,),
        }
        for i in range(self.num_hidden_layers):
            p = f"layers.{i}."
            shapes[p + "dflare_norm.weight"] = (h,)
            shapes[p + "input_layernorm.weight"] = (h,)
            shapes[p + "post_attention_layernorm.weight"] = (h,)
            shapes[p + "self_attn.q_proj.weight"] = (q_dim, h)
            shapes[p + "self_attn.k_proj.weight"] = (kv_dim, h)
            shapes[p + "self_attn.v_proj.weight"] = (kv_dim, h)
            shapes[p + "self_attn.o_proj.weight"] = (h, q_dim)
            shapes[p + "self_attn.q_norm.weight"] = (d,)
            shapes[p + "self_attn.k_norm.weight"] = (d,)
            shapes[p + "self_attn.k_proj_ctx.weight"] = (kv_dim, h)
            shapes[p + "self_attn.v_proj_ctx.weight"] = (kv_dim, h)
            shapes[p + "self_attn.k_norm_ctx.weight"] = (d,)
            shapes[p + "mlp.gate_proj.weight"] = (inter, h)
            shapes[p + "mlp.up_proj.weight"] = (inter, h)
            shapes[p + "mlp.down_proj.weight"] = (h, inter)
        return shapes


# ========================================================================================
# 2. Exact DSpark / DFlare Primitives (FP32 Math, Exact BF16 Rounding Boundaries)
# ========================================================================================


def _rms_norm_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Weighted RMSNorm computed in FP32 and cast once to `out_dtype` (matches FlashInfer/Triton)."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = xf * inv_rms * weight.float()
    return y.to(x.dtype if out_dtype is None else out_dtype)


def _mix_rmsnorm(
    taps: torch.Tensor,
    alpha: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """DFlare tap mix + RMSNorm in FP32 (`taps: [..., T, H]`, `alpha: [T]`, `weight: [H]`)."""
    taps_f = taps.float()
    alpha_f = alpha.float().view(*([1] * (taps_f.ndim - 2)), -1, 1)
    mixed = (taps_f * alpha_f).sum(dim=-2)
    inv_rms = torch.rsqrt(mixed.square().mean(dim=-1, keepdim=True) + eps)
    y = mixed * inv_rms * weight.float()
    return y.to(taps.dtype if out_dtype is None else out_dtype)


def _compute_rope_cos_sin(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 NeoX RoPE `(cos, sin)` of shape `[*positions.shape, head_dim // 2]`."""
    freqs = positions.to(dtype=torch.float32).unsqueeze(-1) * inv_freq.to(
        device=positions.device, dtype=torch.float32
    )
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope_neox(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply NeoX RoPE in FP32 on `x: [B, H, L, D]` with `cos/sin: [B, L, D//2]`, cast back."""
    cos_b = cos.unsqueeze(1)
    sin_b = sin.unsqueeze(1)
    xf = x.float()
    x1, x2 = xf.chunk(2, dim=-1)
    o1 = x1 * cos_b - x2 * sin_b
    o2 = x2 * cos_b + x1 * sin_b
    return torch.cat((o1, o2), dim=-1).to(x.dtype)


class DraftRMSNorm(nn.Module):
    """Exact RMSNorm matching `mtp.safetensors` (`weight` only, FP32 reduction)."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return _rms_norm_fp32(x, self.weight, self.eps, out_dtype=out_dtype)

    def add_norm(
        self,
        delta: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact `fused_add_rmsnorm` semantics: `res_fp32 = residual + delta; out = norm(res_fp32)`."""
        res_fp32 = residual.float() + delta.float()
        normed = _rms_norm_fp32(res_fp32, self.weight, self.eps, out_dtype=delta.dtype)
        return normed, res_fp32.to(residual.dtype)


# ========================================================================================
# 3. Packed-Document Layout, Anchor Sampling & Exact DSpark Attention Masks
# ========================================================================================


def derive_document_layout(
    position_ids: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive `(doc_id [B, S], doc_remaining [B, S])` from packed `position_ids` & `valid_mask`.

    Matches NeMo Inkling2's packed-document invariant: a new document begins at any valid
    column where `col == 0`, `position_ids == 0`, or the immediately preceding column was
    padding. Padding columns get `doc_id = -1` and `doc_remaining = 0`.
    """
    if position_ids.ndim != 2 or valid_mask.shape != position_ids.shape:
        raise ValueError(
            f"position_ids {tuple(position_ids.shape)} and valid_mask {tuple(valid_mask.shape)} must be 2D and match"
        )
    bsz, seq_len = position_ids.shape
    device = position_ids.device
    valid = valid_mask.bool()
    if seq_len == 0:
        empty = torch.empty((bsz, 0), dtype=torch.long, device=device)
        return empty, empty

    prev_valid = torch.cat(
        [torch.zeros((bsz, 1), dtype=torch.bool, device=device), valid[:, :-1]],
        dim=1,
    )
    doc_starts = valid & ((position_ids == 0) | (~prev_valid))
    doc_id = doc_starts.long().cumsum(dim=1) - 1
    doc_id = torch.where(valid, doc_id, torch.full_like(doc_id, -1))

    # Compute exact remaining in-document tokens strictly after each column:
    # A document ends at `col` iff `valid[col]` and (`col == S - 1` or `~valid[col+1]` or `position_ids[col+1] == 0`).
    next_valid = torch.cat(
        [valid[:, 1:], torch.zeros((bsz, 1), dtype=torch.bool, device=device)],
        dim=1,
    )
    next_is_start = torch.cat(
        [doc_starts[:, 1:], torch.ones((bsz, 1), dtype=torch.bool, device=device)],
        dim=1,
    )
    doc_ends = valid & ((~next_valid) | next_is_start)

    # Reverse-scan distance to next doc_end using segment end indices (vectorized, O(S)).
    cols = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    # Mark end positions with their column index, others with seq_len, then reverse cummin.
    end_marker = torch.where(doc_ends, cols, torch.full_like(cols, seq_len))
    next_end_col = torch.cummin(end_marker.flip(1), dim=1).values.flip(1)
    doc_remaining = torch.where(valid, (next_end_col - cols).clamp_min(0), torch.zeros_like(cols))
    return doc_id, doc_remaining


def sample_mtp_anchors(
    *,
    valid_mask: torch.Tensor,
    position_ids: torch.Tensor,
    doc_remaining: torch.Tensor,
    loss_mask: torch.Tensor,
    num_anchors: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample sorted in-document anchor positions `[B, N]` and `block_keep_mask [B, N]`.

    An anchor `a` is eligible iff:
    1. `valid_mask[b, a]` is True and `position_ids[b, a] >= 1` (so `a - 1` exists in the
       same document for context K/V and `f_rnn = mix(taps[a - 1])`!),
    2. `doc_remaining[b, a] >= 1` (so at least draft slot 1 predicting `t_{a+1}` is in-doc),
    3. `loss_mask[b, a + 1] > 0.5` (so the first draft target is supervised).
    """
    bsz, seq_len = valid_mask.shape
    device = valid_mask.device
    max_n = int(num_anchors)
    if max_n <= 0:
        raise ValueError(f"num_anchors must be positive, got {num_anchors}")
    if seq_len < 2:
        return (
            torch.zeros((bsz, max_n), dtype=torch.long, device=device),
            torch.zeros((bsz, max_n), dtype=torch.bool, device=device),
        )

    num_cand = seq_len - 1
    valid_a = valid_mask[:, :num_cand].bool()
    has_prev = position_ids[:, :num_cand] >= 1
    has_next_in_doc = doc_remaining[:, :num_cand] >= 1
    first_target_sup = loss_mask[:, 1 : num_cand + 1] > 0.5
    eligible = valid_a & has_prev & has_next_in_doc & first_target_sup

    # Guarantee anchor_pos >= 1 whenever eligible (defensive even if position_ids were custom).
    eligible[:, 0] = False

    valid_counts = eligible.sum(dim=1)
    cand_indices = torch.arange(num_cand, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    masked_indices = torch.where(eligible, cand_indices, torch.full_like(cand_indices, seq_len + 1))

    rand = torch.rand((bsz, num_cand), device=device, generator=generator)
    rand = torch.where(eligible, rand, torch.full_like(rand, 2.0))
    _, sorted_idx = rand.sort(dim=1)
    gathered = torch.gather(masked_indices, 1, sorted_idx)

    if num_cand < max_n:
        pad = torch.full((bsz, max_n - num_cand), seq_len + 1, dtype=torch.long, device=device)
        gathered = torch.cat([gathered, pad], dim=1)

    anchors = gathered[:, :max_n].sort(dim=1).values
    keep_mask = torch.arange(max_n, device=device).unsqueeze(0) < valid_counts.unsqueeze(1).clamp(max=max_n)
    # Dummy padding blocks use safe anchor index 1 (clamped to seq_len - 1) so `a - 1 == 0` stays in bounds;
    # their context attention and loss are completely masked out by `block_keep_mask` and `eval_mask`.
    safe_dummy = torch.full_like(anchors, min(1, seq_len - 1))
    anchors = torch.where(keep_mask, anchors, safe_dummy)
    return anchors, keep_mask


def build_mtp_eval_mask(
    *,
    seq_len: int,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    doc_remaining: torch.Tensor,
    loss_mask: torch.Tensor,
    num_draft: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(eval_mask [B, N, K], safe_target_indices [B, N, K], safe_pred_indices [B, N, K])`.

    For anchor `a` and draft slot `s in 0..K-1` (corresponding to block slot `s + 1`):
    - target token index is `a + 1 + s` (predicting `t_{a+1+s}`)
    - aligned teacher hidden-state index is `a + s` (whose logits predict `t_{a+1+s}`)
    - prev token index for the Markov RNN head is `a + s` (`t_a, t_{a+1}, ..., t_{a+K-1}`)
    Supervision stays contiguous inside the anchor's document (truncated via `cumprod`).
    """
    device = anchor_positions.device
    steps = torch.arange(1, num_draft + 1, device=device, dtype=torch.long).view(1, 1, num_draft)
    target_indices = anchor_positions.unsqueeze(-1) + steps  # [B, N, K]
    in_bounds = target_indices < seq_len
    safe_target_indices = target_indices.clamp(max=seq_len - 1)
    safe_target_indices = torch.where(
        block_keep_mask.unsqueeze(-1),
        safe_target_indices,
        torch.zeros_like(safe_target_indices),
    )

    anchor_rem = torch.gather(doc_remaining, 1, anchor_positions).unsqueeze(-1)
    in_doc = steps <= anchor_rem

    target_loss_mask = torch.gather(
        loss_mask.unsqueeze(1).expand(-1, anchor_positions.size(1), -1),
        2,
        safe_target_indices,
    )
    eval_mask = block_keep_mask.unsqueeze(-1) & in_bounds & in_doc & (target_loss_mask > 0.5)
    eval_mask = eval_mask.to(torch.int32).cumprod(dim=-1).bool()

    safe_pred_indices = (safe_target_indices - 1).clamp(min=0)
    return eval_mask, safe_target_indices, safe_pred_indices


def create_dspark_sdpa_mask(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    ctx_valid: torch.Tensor,
    ctx_doc_id: torch.Tensor,
    anchor_doc_id: torch.Tensor,
    sliding_window: int | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Exact dense additive attention mask `[B, 1, N*block_size, S + N*block_size]` for SDPA.

    Exact Inkling2 DSpark visibility (matching `dspark_ref.py:120-121, 172-173`):
    - Context key `kv_idx < S`: visible iff `keep`, `ctx_valid[b, kv_idx]`, same document,
      `kv_idx < anchor`, and (when `sliding_window` is set) `anchor - kv_idx <= sliding_window`.
    - Block key `kv_idx >= S`: bidirectional within the same block (`q_block == kv_block`).
      Padding blocks still see themselves so softmax never encounters an all-`-inf` row.
    """
    bsz, num_blocks = anchor_positions.shape
    device = anchor_positions.device
    q_len = num_blocks * block_size
    kv_len = ctx_len + q_len

    q_idx = torch.arange(q_len, device=device).view(1, 1, q_len, 1)
    kv_idx = torch.arange(kv_len, device=device).view(1, 1, 1, kv_len)

    q_block = q_idx // block_size
    anchor_exp = anchor_positions.view(bsz, 1, num_blocks, 1).repeat_interleave(block_size, dim=2)
    keep_exp = block_keep_mask.view(bsz, 1, num_blocks, 1).repeat_interleave(block_size, dim=2)
    anchor_doc_exp = anchor_doc_id.view(bsz, 1, num_blocks, 1).repeat_interleave(block_size, dim=2)

    is_ctx = kv_idx < ctx_len
    safe_ctx_idx = kv_idx.clamp(max=max(ctx_len - 1, 0))
    ctx_valid_exp = ctx_valid[:, safe_ctx_idx.squeeze(0).squeeze(0).squeeze(0)].view(bsz, 1, 1, kv_len)
    ctx_doc_exp = ctx_doc_id[:, safe_ctx_idx.squeeze(0).squeeze(0).squeeze(0)].view(bsz, 1, 1, kv_len)

    ctx_visible = is_ctx & ctx_valid_exp & (kv_idx < anchor_exp) & (ctx_doc_exp == anchor_doc_exp)
    if sliding_window is not None:
        ctx_visible = ctx_visible & ((anchor_exp - kv_idx) <= int(sliding_window))

    is_block = kv_idx >= ctx_len
    kv_block = (kv_idx - ctx_len) // block_size
    block_visible = is_block & (q_block == kv_block)

    allowed = (ctx_visible & keep_exp) | block_visible
    zero = torch.zeros((), device=device, dtype=dtype)
    neg_inf = torch.tensor(float("-inf"), device=device, dtype=dtype)
    return torch.where(allowed, zero, neg_inf)


def build_dspark_mask_mod(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    ctx_valid: torch.Tensor,
    ctx_doc_id: torch.Tensor,
    anchor_doc_id: torch.Tensor,
    sliding_window: int | None,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """FlexAttention `mask_mod` closure bit-identical to `create_dspark_sdpa_mask`."""
    num_blocks = int(anchor_positions.shape[1])
    window = None if sliding_window is None else int(sliding_window)

    def mask_mod(b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor) -> torch.Tensor:
        del h
        q_block = q_idx // block_size
        safe_q_block = q_block.clamp(max=num_blocks - 1)
        anchor = anchor_positions[b, safe_q_block]

        is_ctx = kv_idx < ctx_len
        safe_kv = kv_idx.clamp(max=max(ctx_len - 1, 0))
        ctx_ok = is_ctx & ctx_valid[b, safe_kv] & (kv_idx < anchor) & (ctx_doc_id[b, safe_kv] == anchor_doc_id[b, safe_q_block])
        if window is not None:
            ctx_ok = ctx_ok & ((anchor - kv_idx) <= window)

        is_block = kv_idx >= ctx_len
        kv_block = (kv_idx - ctx_len) // block_size
        block_ok = is_block & (q_block == kv_block)

        keep = block_keep_mask[b, safe_q_block]
        in_bounds = q_block < num_blocks
        return ((ctx_ok & keep) | block_ok) & in_bounds

    return mask_mod


_COMPILED_FLEX_MASK_FN = None
_COMPILED_FLEX_ATTN_FN = None


def _get_flex_attention_fns():
    global _COMPILED_FLEX_MASK_FN, _COMPILED_FLEX_ATTN_FN
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    if _COMPILED_FLEX_MASK_FN is None:
        _COMPILED_FLEX_MASK_FN = torch.compile(create_block_mask, dynamic=True)
    if _COMPILED_FLEX_ATTN_FN is None:
        _COMPILED_FLEX_ATTN_FN = torch.compile(flex_attention, dynamic=True)
    return _COMPILED_FLEX_MASK_FN, _COMPILED_FLEX_ATTN_FN


def create_dspark_block_mask(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    ctx_valid: torch.Tensor,
    ctx_doc_id: torch.Tensor,
    anchor_doc_id: torch.Tensor,
    sliding_window: int | None,
    use_compile: bool = True,
):
    """Build sparse FlexAttention `BlockMask` for CUDA long-context MTP training."""
    from torch.nn.attention.flex_attention import create_block_mask

    bsz, num_blocks = anchor_positions.shape
    q_len = num_blocks * block_size
    kv_len = ctx_len + q_len
    mod = build_dspark_mask_mod(
        anchor_positions=anchor_positions,
        block_keep_mask=block_keep_mask,
        ctx_len=ctx_len,
        block_size=block_size,
        ctx_valid=ctx_valid,
        ctx_doc_id=ctx_doc_id,
        anchor_doc_id=anchor_doc_id,
        sliding_window=sliding_window,
    )
    builder = _get_flex_attention_fns()[0] if use_compile else create_block_mask
    return builder(mod, B=bsz, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=anchor_positions.device)


# ========================================================================================
# 4. Exact 54-Tensor Inkling2 DSpark / DFlare Draft Model
# ========================================================================================


class Inkling2DraftSelfAttention(nn.Module):
    """DFlare context-conditioned bidirectional block attention (exact unfused checkpoint keys)."""

    def __init__(self, config: DSparkMTPConfig, layer_idx: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_local = self.layer_idx in config.local_layer_ids
        self.sliding_window = config.sliding_window_size if self.is_local else None
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5

        h = config.hidden_size
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(h, q_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(h, kv_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(h, kv_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(q_dim, h, bias=False, dtype=dtype)
        self.q_norm = DraftRMSNorm(self.head_dim, config.rms_norm_eps, dtype=dtype)
        self.k_norm = DraftRMSNorm(self.head_dim, config.rms_norm_eps, dtype=dtype)

        self.k_proj_ctx = nn.Linear(h, kv_dim, bias=False, dtype=dtype)
        self.v_proj_ctx = nn.Linear(h, kv_dim, bias=False, dtype=dtype)
        self.k_norm_ctx = DraftRMSNorm(self.head_dim, config.rms_norm_eps, dtype=dtype)

    def project_context_kv(
        self,
        context_hidden: torch.Tensor,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project DFlare-mixed context states `[B, S, H]` -> `(k_ctx, v_ctx)` `[B, H_kv, S, D]`."""
        bsz, ctx_len, _ = context_hidden.shape
        k_ctx = self.k_proj_ctx(context_hidden).view(bsz, ctx_len, self.num_kv_heads, self.head_dim)
        k_ctx = self.k_norm_ctx(k_ctx).transpose(1, 2)  # [B, H_kv, S, D]
        k_ctx = _apply_rope_neox(k_ctx, ctx_cos, ctx_sin)
        v_ctx = self.v_proj_ctx(context_hidden).view(bsz, ctx_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return k_ctx, v_ctx

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_hidden: torch.Tensor,
        *,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
        draft_cos: torch.Tensor,
        draft_sin: torch.Tensor,
        attention_mask: Any,
        attn_backend: str = "sdpa",
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)

        q = _apply_rope_neox(self.q_norm(q).transpose(1, 2), draft_cos, draft_sin)
        k_block = _apply_rope_neox(self.k_norm(k).transpose(1, 2), draft_cos, draft_sin)
        v_block = v.transpose(1, 2)

        k_ctx, v_ctx = self.project_context_kv(context_hidden, ctx_cos, ctx_sin)
        k_all = torch.cat((k_ctx, k_block), dim=2)  # [B, H_kv, S + Q, D]
        v_all = torch.cat((v_ctx, v_block), dim=2)
        if k_all.dtype != q.dtype:
            k_all = k_all.to(q.dtype)
        if v_all.dtype != q.dtype:
            v_all = v_all.to(q.dtype)

        if attn_backend == "flex":
            _, flex_attn_fn = _get_flex_attention_fns()
            attn_out = flex_attn_fn(
                q,
                k_all,
                v_all,
                block_mask=attention_mask,
                scale=self.scaling,
                enable_gqa=(self.num_kv_groups > 1),
            )
        else:
            if self.num_kv_groups > 1:
                k_exp = k_all.repeat_interleave(self.num_kv_groups, dim=1)
                v_exp = v_all.repeat_interleave(self.num_kv_groups, dim=1)
            else:
                k_exp, v_exp = k_all, v_all
            # SDPA in native dtype on CUDA, or FP32 on CPU for exact numerical reference.
            if q.device.type == "cpu" and q.dtype == torch.bfloat16:
                mask_f = attention_mask.float() if torch.is_tensor(attention_mask) else attention_mask
                attn_out = F.scaled_dot_product_attention(
                    q.float(), k_exp.float(), v_exp.float(), attn_mask=mask_f, scale=self.scaling, is_causal=False
                ).to(q.dtype)
            else:
                mask_arg = (
                    attention_mask.to(q.dtype)
                    if (torch.is_tensor(attention_mask) and attention_mask.is_floating_point() and attention_mask.dtype != q.dtype)
                    else attention_mask
                )
                attn_out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, attn_mask=mask_arg, scale=self.scaling, is_causal=False
                )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class Inkling2DraftMLP(nn.Module):
    """Dense SwiGLU MLP (no softcap, FP32 SiLU*up matching `dspark_ops_ref.py:silu_and_mul`)."""

    def __init__(self, config: DSparkMTPConfig, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x).float()
        up = self.up_proj(x).float()
        act = (F.silu(gate) * up).to(x.dtype)
        return self.down_proj(act)


class Inkling2DraftLayer(nn.Module):
    """One DSpark/DFlare draft transformer layer with fused-add RMSNorm semantics."""

    def __init__(self, config: DSparkMTPConfig, layer_idx: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_local = self.layer_idx in config.local_layer_ids
        self.dflare_norm = DraftRMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype)
        self.input_layernorm = DraftRMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype)
        self.post_attention_layernorm = DraftRMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype)
        self.self_attn = Inkling2DraftSelfAttention(config, layer_idx, dtype=dtype)
        self.mlp = Inkling2DraftMLP(config, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        target_features: torch.Tensor,
        fuse_alpha_row: torch.Tensor,
        *,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
        draft_cos: torch.Tensor,
        draft_sin: torch.Tensor,
        attention_mask: Any,
        attn_backend: str = "sdpa",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact `Inkling2DraftLayer` residual flow (`dspark_ref.py:303-318`).

        Computes DFlare `mix_rmsnorm` inside `forward()` so `dflare_norm.weight` is
        automatically unsharded by FSDP2's per-layer `fully_shard` forward pre-hook.
        """
        context_hidden = _mix_rmsnorm(
            target_features,
            fuse_alpha_row,
            self.dflare_norm.weight,
            self.dflare_norm.eps,
            out_dtype=target_features.dtype,
        )
        if residual is None:
            residual = x
            h = self.input_layernorm(x)
        else:
            h, residual = self.input_layernorm.add_norm(x, residual)

        attn_out = self.self_attn(
            h,
            context_hidden,
            ctx_cos=ctx_cos,
            ctx_sin=ctx_sin,
            draft_cos=draft_cos,
            draft_sin=draft_sin,
            attention_mask=attention_mask,
            attn_backend=attn_backend,
        )
        h, residual = self.post_attention_layernorm.add_norm(attn_out, residual)
        mlp_out = self.mlp(h)
        return mlp_out, residual


class Inkling2MarkovHead(nn.Module):
    """Exact recurrent hidden-space (`rnn_hidden`) Markov head (`dspark_ref.py:321-386`).

    Parameters (6 tensors, exact `mtp.safetensors` names):
    - `dflare_norm.weight` `[2304]`
    - `markov_w1.weight` `[201024, 256]`
    - `rnn_proj.weight` `[768, 5120]`, `rnn_proj.bias` `[768]`
    - `hidden_out.weight` `[2304, 256]`, `hidden_out.bias` `[2304]`

    Input order to `rnn_proj`: `[state (256), markov_w1(prev_token) (256), h_s (2304), f_rnn (2304)]`.
    """

    def __init__(self, config: DSparkMTPConfig, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        h = config.hidden_size
        r = config.markov_rank
        self.hidden_size = h
        self.markov_rank = r
        self.dflare_norm = DraftRMSNorm(h, config.rms_norm_eps, dtype=dtype)
        self.markov_w1 = nn.Embedding(config.vocab_size, r, dtype=dtype)
        self.rnn_proj = nn.Linear(2 * r + 2 * h, 3 * r, bias=True, dtype=dtype)
        self.hidden_out = nn.Linear(r, h, bias=True, dtype=dtype)

    def _rnn_step_fp32(
        self,
        state: torch.Tensor,
        prev_emb: torch.Tensor,
        ctx_proj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One recurrent step given pre-projected `[h_s, f_rnn] + bias` (`ctx_proj [..., 3r]` FP32)."""
        r = self.markov_rank
        sp = torch.cat((state, prev_emb), dim=-1)  # [..., 2r]
        w_sp = self.rnn_proj.weight[:, : 2 * r]
        # Exact match to dspark_ref.py:383: fp32 accumulation of [state, prev_emb] + ctx_proj.
        raw = ctx_proj + F.linear(sp.float(), w_sp.float())
        gate_raw, cand_raw, out_raw = raw.chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        cand = torch.tanh(cand_raw)
        new_state = (gate * state.float() + (1.0 - gate) * cand).to(prev_emb.dtype)
        latent = torch.tanh(out_raw).to(prev_emb.dtype)
        return new_state, latent

    def forward(
        self,
        draft_hidden: torch.Tensor,
        last_committed_taps: torch.Tensor,
        fuse_alpha_row: torch.Tensor,
        prev_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """FSDP2-safe `forward()` computing DFlare `f_rnn` + teacher-forced Markov correction."""
        f_rnn = _mix_rmsnorm(
            last_committed_taps,
            fuse_alpha_row,
            self.dflare_norm.weight,
            self.dflare_norm.eps,
            out_dtype=draft_hidden.dtype,
        )
        return self.forward_block_hidden(draft_hidden, f_rnn, prev_token_ids)

    def forward_block_hidden(
        self,
        draft_hidden: torch.Tensor,
        f_rnn: torch.Tensor,
        prev_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced block unroll returning hidden-space corrected states `[B, N, K, H]`.

        Args:
            draft_hidden: `[B, N, K, H]` backbone outputs for draft slots `1..block_size-1` (`K=7`).
            f_rnn:        `[B, N, H]` DFlare-mixed target feature at `anchor - 1`.
            prev_token_ids: `[B, N, K]` int64 teacher-forced previous tokens `[t_a, t_{a+1}, ..., t_{a+K-1}]`.

        Returns:
            `corrected_hidden` `[B, N, K, H]` (`draft_hidden + hidden_out(latent)`).
        """
        bsz, num_blocks, num_steps, hidden = draft_hidden.shape
        r = self.markov_rank
        # Pre-apply [h_s, f_rnn] columns + bias once across all K steps in FP32 (matching dspark_ref.py:363-374).
        f_rnn_exp = f_rnn.unsqueeze(2).expand(bsz, num_blocks, num_steps, hidden)
        hf_in = torch.cat((draft_hidden, f_rnn_exp), dim=-1)  # [B, N, K, 2H]
        w_hf = self.rnn_proj.weight[:, 2 * r :]
        ctx_all = F.linear(hf_in.float(), w_hf.float(), self.rnn_proj.bias.float())  # [B, N, K, 3r]

        prev_embs = self.markov_w1(prev_token_ids.long())  # [B, N, K, r]
        state = torch.zeros(
            (bsz, num_blocks, r),
            device=draft_hidden.device,
            dtype=draft_hidden.dtype,
        )
        latents = []
        for s in range(num_steps):
            state, latent = self._rnn_step_fp32(state, prev_embs[:, :, s, :], ctx_all[:, :, s, :])
            latents.append(latent)
        latent_stack = torch.stack(latents, dim=2)  # [B, N, K, r]
        # Compute hidden_out and residual sum in FP32 so `lm_head @ (h + hidden_out(latent))`
        # matches vLLM's FP64-folded Markov head without pre-projection BF16 quantization loss.
        delta_h = F.linear(
            latent_stack.float(),
            self.hidden_out.weight.float(),
            self.hidden_out.bias.float(),
        )
        return draft_hidden.float() + delta_h

    @torch.no_grad()
    def fold_into_lm_head(self, lm_head_weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact FP64 fold matching `dspark_ref.py:348-361` for inference / parity verification."""
        proj = self.hidden_out.weight.double()
        bias = self.hidden_out.bias.double()
        n_rows = lm_head_weight.shape[0]
        fold_w = lm_head_weight.new_empty((n_rows, self.markov_rank))
        fold_b = lm_head_weight.new_empty((n_rows,))
        for start in range(0, n_rows, 4096):
            rows = slice(start, start + 4096)
            hw = lm_head_weight[rows].double()
            fold_w[rows].copy_(hw @ proj)
            fold_b[rows].copy_(hw @ bias)
        return fold_w, fold_b

    @torch.no_grad()
    def sample_block_greedy(
        self,
        draft_hidden: torch.Tensor,
        f_rnn: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        softcap: float = DEFAULT_SOFTCAP,
        use_folded: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive greedy drafting for `[B, K, H]` returning `(tokens [B, K], logits [B, K, V])`."""
        bsz, num_steps, hidden = draft_hidden.shape
        r = self.markov_rank
        f_rnn_exp = f_rnn.unsqueeze(1).expand(bsz, num_steps, hidden)
        hf_in = torch.cat((draft_hidden, f_rnn_exp), dim=-1)
        w_hf = self.rnn_proj.weight[:, 2 * r :]
        ctx_all = F.linear(hf_in.float(), w_hf.float(), self.rnn_proj.bias.float())

        fold_w, fold_b = self.fold_into_lm_head(lm_head_weight) if use_folded else (None, None)
        state = torch.zeros((bsz, r), device=draft_hidden.device, dtype=draft_hidden.dtype)
        prev_tok = anchor_token_ids.long()
        tokens = []
        logits_list = []
        for s in range(num_steps):
            prev_emb = self.markov_w1(prev_tok)
            state, latent = self._rnn_step_fp32(state, prev_emb, ctx_all[:, s, :])
            if use_folded:
                assert fold_w is not None and fold_b is not None
                base_l = F.linear(draft_hidden[:, s, :], lm_head_weight).float()
                bias_l = F.linear(latent, fold_w, fold_b).float()
                raw_l = (base_l + bias_l).to(torch.bfloat16).float()
            else:
                dh = F.linear(
                    latent.float(),
                    self.hidden_out.weight.float(),
                    self.hidden_out.bias.float(),
                )
                raw_l = F.linear(draft_hidden[:, s, :].float() + dh, lm_head_weight.float())
            capped = softcap * torch.tanh(raw_l / softcap)
            nxt = capped.argmax(dim=-1)
            tokens.append(nxt)
            logits_list.append(capped)
            prev_tok = nxt
        return torch.stack(tokens, dim=1), torch.stack(logits_list, dim=1)


@dataclass
class MTPForwardOutput:
    """Outputs from one `Inkling2DSparkDraftModel.forward_training` pass."""

    # [B, N, K, H] (K = block_size - 1 = 7) final hidden states after Markov RNN correction.
    corrected_hidden: torch.Tensor
    # [B, N, K, H] backbone hidden states before Markov correction (for diagnostics).
    base_hidden: torch.Tensor
    # [B, N, K] int64 ground-truth target token IDs (t_{a+1} .. t_{a+K}).
    target_ids: torch.Tensor
    # [B, N, K] int64 aligned teacher hidden indices (a .. a+K-1).
    aligned_pred_indices: torch.Tensor
    # [B, N, K] bool valid supervised draft slots.
    eval_mask: torch.Tensor
    # [B, N] bool valid anchor blocks.
    block_keep_mask: torch.Tensor
    # [B, N] int64 sampled anchor positions.
    anchor_positions: torch.Tensor


class Inkling2DSparkDraftModel(nn.Module):
    """Exact 54-tensor Inkling-2-Mini DSpark/DFlare MTP drafter (`mtp.safetensors`).

    Every persistent entry in `state_dict()` matches `/mnt/nvme-corpus/models/Inkling-2-Mini/mtp.safetensors`
    1-to-1 with zero missing or unexpected keys. RoPE `inv_freq` is registered with `persistent=False`
    and pinned in FP32 across dtype casts.
    """

    def __init__(self, config: DSparkMTPConfig, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.fuse_weight = nn.Parameter(
            torch.zeros(config.num_hidden_layers + 1, config.num_target_taps, dtype=dtype)
        )
        self.mask_embed = nn.Parameter(torch.zeros(config.hidden_size, dtype=dtype))
        self.layers = nn.ModuleList(
            [Inkling2DraftLayer(config, i, dtype=dtype) for i in range(config.num_hidden_layers)]
        )
        self.norm = DraftRMSNorm(config.hidden_size, config.rms_norm_eps, dtype=dtype)
        self.markov_head = Inkling2MarkovHead(config, dtype=dtype)

        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / float(config.head_dim))
        )
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        """Pin `rope_inv_freq` in FP32 across `.to(bfloat16)` casts (prevents long-ctx RoPE dephasing)."""
        res = super()._apply(fn, recurse=recurse)
        if hasattr(self, "rope_inv_freq") and self.rope_inv_freq is not None and not self.rope_inv_freq.is_meta:
            if self.rope_inv_freq.dtype != torch.float32:
                fresh = 1.0 / (
                    self.config.rope_theta
                    ** (
                        torch.arange(
                            0,
                            self.config.head_dim,
                            2,
                            device=self.rope_inv_freq.device,
                            dtype=torch.float32,
                        )
                        / float(self.config.head_dim)
                    )
                )
                self.rope_inv_freq = fresh
        return res

    def _fuse_alpha(self) -> torch.Tensor:
        return torch.softmax(self.fuse_weight.float(), dim=-1)

    def mix_features(self, target_features: torch.Tensor, row_idx: int, norm: DraftRMSNorm) -> torch.Tensor:
        """Apply DFlare `fuse_weight[row_idx]` softmax mix + `norm` on `[..., T, H]`."""
        alpha = self._fuse_alpha()[row_idx]
        return _mix_rmsnorm(target_features, alpha, norm.weight, norm.eps, out_dtype=target_features.dtype)

    def embed_blocks(
        self,
        anchor_token_ids: torch.Tensor,
        block_keep_mask: torch.Tensor,
        embed_tokens: nn.Embedding | torch.Tensor,
        embed_norm_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Build `[B, N * block_size, H]` block inputs: `embed_norm(embed_tokens(anchor))` at slot 0, `mask_embed` at `1..B-1`."""
        bsz, num_blocks = anchor_token_ids.shape
        block_size = self.config.block_size
        h = self.config.hidden_size

        with torch.no_grad():
            if isinstance(embed_tokens, nn.Embedding):
                raw_emb = embed_tokens(anchor_token_ids.long())
            else:
                raw_emb = F.embedding(anchor_token_ids.long(), embed_tokens)
            anchor_emb = _rms_norm_fp32(
                raw_emb, embed_norm_weight, self.config.rms_norm_eps, out_dtype=self.mask_embed.dtype
            )

        # Keep clean gradient flow into `mask_embed` on all slots 1..block_size-1 (and padding slot 0).
        mask_row = self.mask_embed.view(1, 1, 1, h)
        anchor_slot = torch.where(
            block_keep_mask.view(bsz, num_blocks, 1, 1),
            anchor_emb.unsqueeze(2),
            mask_row.expand(bsz, num_blocks, 1, h),
        )
        mask_slots = mask_row.expand(bsz, num_blocks, block_size - 1, h)
        blocks = torch.cat((anchor_slot, mask_slots), dim=2)
        return blocks.reshape(bsz, num_blocks * block_size, h)

    def forward_backbone(
        self,
        *,
        block_embeds: torch.Tensor,
        target_features: torch.Tensor,
        ctx_position_ids: torch.Tensor,
        draft_position_ids: torch.Tensor,
        local_attn_mask: Any,
        full_attn_mask: Any,
        attn_backend: str = "sdpa",
        activation_checkpointing: bool = False,
    ) -> torch.Tensor:
        """Run the 3-layer DFlare draft transformer returning `[B, N * block_size, H]`."""
        ctx_cos, ctx_sin = _compute_rope_cos_sin(ctx_position_ids, self.rope_inv_freq)
        draft_cos, draft_sin = _compute_rope_cos_sin(draft_position_ids, self.rope_inv_freq)
        fuse_alpha = self._fuse_alpha()

        x = block_embeds
        residual: torch.Tensor | None = None
        for idx, layer in enumerate(self.layers):
            alpha_row = fuse_alpha[idx]
            mask = local_attn_mask if layer.is_local else full_attn_mask
            if activation_checkpointing and self.training:
                from torch.utils.checkpoint import checkpoint

                x, residual = checkpoint(
                    lambda _x, _r, _tf, _a, _l=layer, _m=mask: _l(
                        _x,
                        _r,
                        _tf,
                        _a,
                        ctx_cos=ctx_cos,
                        ctx_sin=ctx_sin,
                        draft_cos=draft_cos,
                        draft_sin=draft_sin,
                        attention_mask=_m,
                        attn_backend=attn_backend,
                    ),
                    x,
                    residual,
                    target_features,
                    alpha_row,
                    use_reentrant=False,
                )
            else:
                x, residual = layer(
                    x,
                    residual,
                    target_features,
                    alpha_row,
                    ctx_cos=ctx_cos,
                    ctx_sin=ctx_sin,
                    draft_cos=draft_cos,
                    draft_sin=draft_sin,
                    attention_mask=mask,
                    attn_backend=attn_backend,
                )
        assert residual is not None
        out, _ = self.norm.add_norm(x, residual)
        return out

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        target_features: torch.Tensor,
        embed_tokens: nn.Embedding | torch.Tensor,
        embed_norm_weight: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        num_anchors: int = 512,
        anchor_positions: torch.Tensor | None = None,
        block_keep_mask: torch.Tensor | None = None,
        attn_backend: str = "auto",
        activation_checkpointing: bool = False,
        generator: torch.Generator | None = None,
    ) -> MTPForwardOutput:
        """DDP / FSDP2 entrypoint invoking `forward_training` through `nn.Module.__call__`."""
        return self.forward_training(
            input_ids=input_ids,
            target_features=target_features,
            embed_tokens=embed_tokens,
            embed_norm_weight=embed_norm_weight,
            loss_mask=loss_mask,
            position_ids=position_ids,
            padding_mask=padding_mask,
            num_anchors=num_anchors,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            attn_backend=attn_backend,
            activation_checkpointing=activation_checkpointing,
            generator=generator,
        )

    def forward_training(
        self,
        *,
        input_ids: torch.Tensor,
        target_features: torch.Tensor,
        embed_tokens: nn.Embedding | torch.Tensor,
        embed_norm_weight: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        num_anchors: int = 512,
        anchor_positions: torch.Tensor | None = None,
        block_keep_mask: torch.Tensor | None = None,
        attn_backend: str = "auto",
        activation_checkpointing: bool = False,
        generator: torch.Generator | None = None,
    ) -> MTPForwardOutput:
        """Full block-8 DSpark training forward returning hidden states ready for chunked KL.

        Args:
            input_ids:         `[B, S]` int64 token IDs.
            target_features:   `[B, S, 4, H]` target hidden states at `target_layer_ids=[5, 23, 41, 48]`.
            embed_tokens:      Frozen target `embed_tokens` module or weight tensor `[V, H]`.
            embed_norm_weight: Frozen target `embed_norm.weight` `[H]`.
            loss_mask:         Optional `[B, S]` bool/float supervised target mask (default: all valid).
            position_ids:      Optional `[B, S]` int64 per-document positions (resets at 0 per packed doc).
            padding_mask:      Optional `[B, S]` bool padding mask (`True` on pad).
            num_anchors:       Number of anchor blocks per row (ignored if `anchor_positions` is supplied).
            anchor_positions:  Optional explicit `[B, N]` anchor positions (deterministic testing).
            block_keep_mask:   Optional explicit `[B, N]` valid-block mask.
            attn_backend:      `"auto"` (`"flex"` on CUDA when `S > 4096`, else `"sdpa"`), `"sdpa"`, or `"flex"`.
            activation_checkpointing: Recompute draft layers during backward if True.
        """
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        block_size = self.config.block_size
        num_draft = self.config.num_speculative_tokens

        if target_features.shape != (bsz, seq_len, self.config.num_target_taps, self.config.hidden_size):
            raise ValueError(
                f"target_features shape {tuple(target_features.shape)} != "
                f"{(bsz, seq_len, self.config.num_target_taps, self.config.hidden_size)}"
            )

        valid_mask = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
            if padding_mask is None
            else ~padding_mask.bool()
        )
        if position_ids is None:
            position_ids = (valid_mask.long().cumsum(dim=1) - 1).clamp_min(0)
        if loss_mask is None:
            loss_mask = valid_mask.float()
        else:
            loss_mask = loss_mask.float() * valid_mask.float()

        ctx_doc_id, doc_remaining = derive_document_layout(position_ids, valid_mask)

        if anchor_positions is None or block_keep_mask is None:
            anchor_positions, block_keep_mask = sample_mtp_anchors(
                valid_mask=valid_mask,
                position_ids=position_ids,
                doc_remaining=doc_remaining,
                loss_mask=loss_mask,
                num_anchors=num_anchors,
                generator=generator,
            )

        num_blocks = anchor_positions.shape[1]
        anchor_doc_id = torch.gather(ctx_doc_id, 1, anchor_positions)
        anchor_token_ids = torch.gather(input_ids, 1, anchor_positions)

        block_embeds = self.embed_blocks(anchor_token_ids, block_keep_mask, embed_tokens, embed_norm_weight)

        # Document-local draft RoPE positions: anchor's document position + [0, 1, ..., block_size-1].
        anchor_doc_pos = torch.gather(position_ids, 1, anchor_positions)  # [B, N]
        offsets = torch.arange(block_size, device=device, dtype=torch.long).view(1, 1, block_size)
        draft_position_ids = (anchor_doc_pos.unsqueeze(-1) + offsets).reshape(bsz, num_blocks * block_size)

        if attn_backend == "auto":
            # SM80 (A100/CMP) flex_attention_backward rejects GQA=3 with head_dim=128 in PyTorch 2.6; use SDPA on SM<90.
            can_flex = (
                device.type == "cuda"
                and seq_len > 4096
                and torch.cuda.get_device_capability(device)[0] >= 9
            )
            resolved_backend = "flex" if can_flex else "sdpa"
        else:
            resolved_backend = attn_backend

        has_local = bool(self.config.local_layer_ids)
        has_full = len(self.config.local_layer_ids) < self.config.num_hidden_layers
        local_mask = None
        full_mask = None
        if resolved_backend == "flex":
            if has_local:
                local_mask = create_dspark_block_mask(
                    anchor_positions=anchor_positions,
                    block_keep_mask=block_keep_mask,
                    ctx_len=seq_len,
                    block_size=block_size,
                    ctx_valid=valid_mask,
                    ctx_doc_id=ctx_doc_id,
                    anchor_doc_id=anchor_doc_id,
                    sliding_window=self.config.sliding_window_size,
                )
            if has_full:
                full_mask = create_dspark_block_mask(
                    anchor_positions=anchor_positions,
                    block_keep_mask=block_keep_mask,
                    ctx_len=seq_len,
                    block_size=block_size,
                    ctx_valid=valid_mask,
                    ctx_doc_id=ctx_doc_id,
                    anchor_doc_id=anchor_doc_id,
                    sliding_window=None,
                )
        else:
            # Match autocast dtype (BF16 on CUDA) so mem-efficient SDPA runs instead of falling back to MATH SDPA!
            mask_dtype = (
                torch.get_autocast_dtype(device.type)
                if (device.type == "cuda" and torch.is_autocast_enabled(device.type))
                else block_embeds.dtype
            )
            if has_local:
                local_mask = create_dspark_sdpa_mask(
                    anchor_positions=anchor_positions,
                    block_keep_mask=block_keep_mask,
                    ctx_len=seq_len,
                    block_size=block_size,
                    ctx_valid=valid_mask,
                    ctx_doc_id=ctx_doc_id,
                    anchor_doc_id=anchor_doc_id,
                    sliding_window=self.config.sliding_window_size,
                    dtype=mask_dtype,
                )
            if has_full:
                full_mask = create_dspark_sdpa_mask(
                    anchor_positions=anchor_positions,
                    block_keep_mask=block_keep_mask,
                    ctx_len=seq_len,
                    block_size=block_size,
                    ctx_valid=valid_mask,
                    ctx_doc_id=ctx_doc_id,
                    anchor_doc_id=anchor_doc_id,
                    sliding_window=None,
                    dtype=mask_dtype,
                )

        backbone_out = self.forward_backbone(
            block_embeds=block_embeds,
            target_features=target_features,
            ctx_position_ids=position_ids,
            draft_position_ids=draft_position_ids,
            local_attn_mask=local_mask,
            full_attn_mask=full_mask,
            attn_backend=resolved_backend,
            activation_checkpointing=activation_checkpointing,
        )
        backbone_4d = backbone_out.reshape(bsz, num_blocks, block_size, self.config.hidden_size)
        # Slot 0 is the anchor input; slots 1..block_size-1 (K=7) predict t_{a+1}..t_{a+7}.
        base_hidden = backbone_4d[:, :, 1:, :]  # [B, N, K, H]

        eval_mask, safe_target_indices, safe_pred_indices = build_mtp_eval_mask(
            seq_len=seq_len,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            doc_remaining=doc_remaining,
            loss_mask=loss_mask,
            num_draft=num_draft,
        )
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, num_blocks, -1),
            2,
            safe_target_indices,
        )
        # Teacher-forced previous token IDs for slots 1..K: [t_a, t_{a+1}, ..., t_{a+K-1}].
        prev_token_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, num_blocks, -1),
            2,
            safe_pred_indices,
        )

        # f_rnn comes from the last committed token BEFORE anchor `a` (`a - 1`).
        # Call `self.markov_head(...)` via `__call__` so FSDP2's forward pre-hook unshards it cleanly.
        last_committed_idx = (anchor_positions - 1).clamp(min=0)
        batch_ar = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, num_blocks)
        last_committed_taps = target_features[batch_ar, last_committed_idx]  # [B, N, 4, H]
        corrected_hidden = self.markov_head(
            base_hidden,
            last_committed_taps,
            self._fuse_alpha()[-1],
            prev_token_ids,
        )
        return MTPForwardOutput(
            corrected_hidden=corrected_hidden,
            base_hidden=base_hidden,
            target_ids=target_ids,
            aligned_pred_indices=safe_pred_indices,
            eval_mask=eval_mask,
            block_keep_mask=block_keep_mask,
            anchor_positions=anchor_positions,
        )

    @torch.no_grad()
    def draft_greedy_from_context(
        self,
        *,
        context_features: torch.Tensor,
        anchor_token_id: torch.Tensor,
        embed_tokens: nn.Embedding | torch.Tensor,
        embed_norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        context_positions: torch.Tensor | None = None,
        use_folded: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-block greedy inference parity helper (`context_features: [B, C, 4, H]`, `anchor_token_id: [B]`)."""
        bsz, ctx_len, _, h = context_features.shape
        device = context_features.device
        block_size = self.config.block_size
        if context_positions is None:
            context_positions = torch.arange(ctx_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        anchor_pos_val = context_positions[:, -1:] + 1  # [B, 1]
        draft_positions = anchor_pos_val + torch.arange(block_size, device=device, dtype=torch.long).unsqueeze(0)

        keep = torch.ones((bsz, 1), dtype=torch.bool, device=device)
        block_embeds = self.embed_blocks(anchor_token_id.view(bsz, 1), keep, embed_tokens, embed_norm_weight)

        valid = torch.ones((bsz, ctx_len), dtype=torch.bool, device=device)
        doc_id = torch.zeros((bsz, ctx_len), dtype=torch.long, device=device)
        anchor_idx = torch.full((bsz, 1), ctx_len, dtype=torch.long, device=device)
        anchor_doc = torch.zeros((bsz, 1), dtype=torch.long, device=device)

        local_mask = create_dspark_sdpa_mask(
            anchor_positions=anchor_idx,
            block_keep_mask=keep,
            ctx_len=ctx_len,
            block_size=block_size,
            ctx_valid=valid,
            ctx_doc_id=doc_id,
            anchor_doc_id=anchor_doc,
            sliding_window=self.config.sliding_window_size,
            dtype=block_embeds.dtype,
        )
        full_mask = create_dspark_sdpa_mask(
            anchor_positions=anchor_idx,
            block_keep_mask=keep,
            ctx_len=ctx_len,
            block_size=block_size,
            ctx_valid=valid,
            ctx_doc_id=doc_id,
            anchor_doc_id=anchor_doc,
            sliding_window=None,
            dtype=block_embeds.dtype,
        )
        backbone_out = self.forward_backbone(
            block_embeds=block_embeds,
            target_features=context_features,
            ctx_position_ids=context_positions,
            draft_position_ids=draft_positions,
            local_attn_mask=local_mask,
            full_attn_mask=full_mask,
            attn_backend="sdpa",
        )
        draft_h = backbone_out[:, 1:, :]  # [B, K, H]
        f_rnn = self.mix_features(context_features[:, -1, :, :], -1, self.markov_head.dflare_norm)
        return self.markov_head.sample_block_greedy(
            draft_h,
            f_rnn,
            anchor_token_id.view(bsz),
            lm_head_weight,
            softcap=self.config.final_logit_softcapping,
            use_folded=use_folded,
        )


# ========================================================================================
# 5. Checkpoint Loading & Drop-In Bit-Exact Export (`mtp.safetensors` + `SHA256SUMS`)
# ========================================================================================


def _unwrap_state_tensor(t: torch.Tensor) -> torch.Tensor:
    if isinstance(t, DTensor):
        t = t.full_tensor()
    return t.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()


def load_mtp_safetensors(
    model: Inkling2DSparkDraftModel,
    safetensors_path: Path | str,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Load `mtp.safetensors` into `Inkling2DSparkDraftModel` with exact key/shape/dtype verification."""
    path = Path(safetensors_path)
    if path.is_dir():
        path = path / "mtp.safetensors"
    if not path.exists():
        raise FileNotFoundError(f"MTP checkpoint not found: {path}")

    raw_sd = load_file(str(path), device="cpu")
    expected = model.config.expected_tensor_shapes()
    missing_schema = sorted(set(expected.keys()) - set(raw_sd.keys()))
    extra_schema = sorted(set(raw_sd.keys()) - set(expected.keys()))
    if strict and (missing_schema or extra_schema):
        raise ValueError(
            f"mtp.safetensors schema mismatch: missing={missing_schema}, unexpected={extra_schema}"
        )
    for k, exp_shape in expected.items():
        if k in raw_sd and tuple(raw_sd[k].shape) != exp_shape:
            raise ValueError(f"{k}: checkpoint shape {tuple(raw_sd[k].shape)} != expected {exp_shape}")

    # Cast loaded tensors to each parameter's current dtype (supports both BF16 and FP32 master models).
    param_map = dict(model.named_parameters())
    converted = {
        k: v.to(dtype=param_map[k].dtype) if k in param_map else v
        for k, v in raw_sd.items()
    }
    incompat = model.load_state_dict(converted, strict=strict)
    if strict and (incompat.missing_keys or incompat.unexpected_keys):
        raise RuntimeError(
            f"strict load_state_dict mismatch: missing={incompat.missing_keys}, unexpected={incompat.unexpected_keys}"
        )
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "path": str(path),
        "num_tensors": len(raw_sd),
        "total_params": total_params,
        "missing_keys": list(incompat.missing_keys),
        "unexpected_keys": list(incompat.unexpected_keys),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def export_mtp_safetensors(
    model: nn.Module,
    output_directory: Path | str,
    *,
    filename: str = "mtp.safetensors",
    write: bool = True,
    write_sha256: bool = True,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export trained draft back to a drop-in BF16 `mtp.safetensors` + `SHA256SUMS`.

    Safe under plain single-GPU, DDP (`model.module`), and FSDP2 (`DTensor.full_tensor()`):
    every rank MUST call this function (FSDP gather is a collective); only `write=True`
    (rank 0) writes files atomically to disk.
    """
    unwrapped: Any = model.module if hasattr(model, "module") else model
    cfg: DSparkMTPConfig = unwrapped.config
    expected = cfg.expected_tensor_shapes()

    # Collect state dict cleanly (stripping any FSDP/compile wrapper prefixes).
    raw_state = unwrapped.state_dict()
    cleaned: dict[str, torch.Tensor] = {}
    for raw_k, val in raw_state.items():
        k = raw_k.replace("_orig_mod.", "").replace("_checkpoint_wrapped_module.", "")
        cleaned[k] = _unwrap_state_tensor(val)

    missing = sorted(set(expected.keys()) - set(cleaned.keys()))
    extra = sorted(set(cleaned.keys()) - set(expected.keys()))
    if missing or extra:
        raise RuntimeError(f"export key mismatch: missing={missing}, unexpected={extra}")
    for k, exp_shape in expected.items():
        if tuple(cleaned[k].shape) != exp_shape:
            raise RuntimeError(f"export shape mismatch for {k}: {tuple(cleaned[k].shape)} != {exp_shape}")
        if cleaned[k].dtype != torch.bfloat16:
            raise RuntimeError(f"export dtype mismatch for {k}: {cleaned[k].dtype} != bfloat16")

    out_dir = Path(output_directory)
    out_file = out_dir / filename
    sha_hex = ""
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        partial = out_file.with_suffix(".safetensors.partial")
        save_file(cleaned, str(partial), metadata={"format": "pt"})
        partial.rename(out_file)
        sha_hex = _sha256_file(out_file)
        if write_sha256:
            sums = out_dir / "SHA256SUMS"
            sums_partial = sums.with_name("SHA256SUMS.partial")
            sums_partial.write_text(f"{sha_hex}  {filename}\n", encoding="utf-8")
            sums_partial.rename(sums)
        if extra_meta is not None:
            meta_payload = {
                "filename": filename,
                "sha256": sha_hex,
                "num_tensors": len(cleaned),
                "total_params": sum(t.numel() for t in cleaned.values()),
                "dtype": "bfloat16",
                **extra_meta,
            }
            meta_path = out_dir / "mtp_export_meta.json"
            meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "path": str(out_file),
        "sha256": sha_hex,
        "num_tensors": len(cleaned),
        "total_params": sum(t.numel() for t in cleaned.values()),
    }


# ========================================================================================
# 6. Chunked FP32 Softcapped Block-8 Distillation Loss (Zero OOM at 200K Vocab!)
# ========================================================================================


_MTP_COMPILED_SOFTCAP_LSM = None
_MTP_COMPILE_SOFTCAP_DISABLED = False


def _mtp_softcap_log_softmax_fp32(logits: torch.Tensor, softcap: float) -> torch.Tensor:
    logits = softcap * torch.tanh(logits / softcap)
    return torch.log_softmax(logits, dim=-1)


def _capped_log_probs_fp32(hidden: torch.Tensor, head: torch.Tensor, softcap: float) -> torch.Tensor:
    """Compute FP32 softcapped log-probs using BF16 Tensor-Core GEMM on CUDA when `head` is BF16."""
    global _MTP_COMPILED_SOFTCAP_LSM, _MTP_COMPILE_SOFTCAP_DISABLED
    if hidden.is_cuda and head.dtype == torch.bfloat16:
        h_bf = hidden if hidden.dtype == torch.bfloat16 else hidden.to(torch.bfloat16)
        logits = F.linear(h_bf, head).float()
    else:
        h_f = hidden if hidden.dtype == torch.float32 else hidden.float()
        w_f = head if head.dtype == torch.float32 else head.float()
        logits = h_f @ w_f.T
    if not logits.is_cuda or _MTP_COMPILE_SOFTCAP_DISABLED:
        return _mtp_softcap_log_softmax_fp32(logits, softcap)
    try:
        if _MTP_COMPILED_SOFTCAP_LSM is None:
            _MTP_COMPILED_SOFTCAP_LSM = torch.compile(_mtp_softcap_log_softmax_fp32, dynamic=True)
        return _MTP_COMPILED_SOFTCAP_LSM(logits, softcap)
    except Exception:
        _MTP_COMPILE_SOFTCAP_DISABLED = True
        return _mtp_softcap_log_softmax_fp32(logits, softcap)


class _ChunkedMTPDistillLoss(torch.autograd.Function):
    """Exact chunked FP32 Forward/Reverse KL + optional TV(L1) + optional hard CE.

    Never materializes `[M, 200058]` logits at once: processes `chunk` rows at a time
    (`chunk=1024 -> 819 MB` per side), accumulating `grad_draft_hidden [M, 2304]` and
    exact per-position speculative acceptance diagnostics (`accept_prob`, `top1_agree`).
    """

    @staticmethod
    def forward(
        ctx,
        draft_hidden: torch.Tensor,
        target_hidden: torch.Tensor,
        lm_head: torch.Tensor,
        weights: torch.Tensor,
        target_ids: torch.Tensor | None,
        softcap: float,
        kl_alpha: float,
        reverse_kl_weight: float,
        tv_alpha: float,
        ce_alpha: float,
        chunk_size: int,
        global_weight_sum: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if not (0.0 <= reverse_kl_weight <= 1.0):
            raise ValueError(f"reverse_kl_weight must be in [0, 1], got {reverse_kl_weight}")
        if bool((weights < 0).any().item()):
            raise ValueError("weights must be non-negative")

        n_pos = draft_hidden.shape[0]
        device = draft_hidden.device
        grad_draft = torch.zeros_like(draft_hidden)
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        total_fkl = torch.zeros((), dtype=torch.float32, device=device)
        total_tv = torch.zeros((), dtype=torch.float32, device=device)
        total_ce = torch.zeros((), dtype=torch.float32, device=device)
        accept_prob_vec = torch.zeros((n_pos,), dtype=torch.float32, device=device)
        top1_agree_vec = torch.zeros((n_pos,), dtype=torch.float32, device=device)

        beta = float(reverse_kl_weight)
        k_a = float(kl_alpha)
        t_a = float(tv_alpha)
        c_a = float(ce_alpha)
        cap = float(softcap)

        for start in range(0, n_pos, chunk_size):
            end = min(start + chunk_size, n_pos)
            part = slice(start, end)
            w = weights[part]
            if not bool((w > 0).any().item()):
                continue

            with torch.no_grad():
                t_log_p = _capped_log_probs_fp32(target_hidden[part], lm_head, cap)
                pt = t_log_p.exp()
                t_top1 = t_log_p.argmax(dim=-1)

            need_grad = draft_hidden.requires_grad and (k_a > 0.0 or t_a > 0.0 or c_a > 0.0)
            grad_ctx = torch.enable_grad() if need_grad else torch.no_grad()
            with grad_ctx:
                piece = draft_hidden[part].detach().requires_grad_(True) if need_grad else draft_hidden[part]
                s_log_p = _capped_log_probs_fp32(piece, lm_head, cap)
                ps = s_log_p.exp()

                fkl = (pt * (t_log_p - s_log_p)).sum(dim=-1)
                if beta > 0.0:
                    rkl = (ps * (s_log_p - t_log_p)).sum(dim=-1)
                    kl_term = (1.0 - beta) * fkl + beta * rkl
                else:
                    kl_term = fkl

                tv_dist = (ps - pt).abs().sum(dim=-1)  # in [0, 2]; exact accept prob = 1 - 0.5 * tv_dist

                pos_loss = torch.zeros_like(fkl)
                if k_a > 0.0:
                    pos_loss = pos_loss + k_a * kl_term
                if t_a > 0.0:
                    pos_loss = pos_loss + t_a * tv_dist
                if c_a > 0.0 and target_ids is not None:
                    ce = -s_log_p.gather(-1, target_ids[part].clamp_min(0).long().unsqueeze(-1)).squeeze(-1)
                    pos_loss = pos_loss + c_a * ce
                else:
                    ce = torch.zeros_like(fkl)

                chunk_sum = (pos_loss * w).sum()
                if need_grad:
                    (piece_grad,) = torch.autograd.grad(chunk_sum, piece)
                    grad_draft[part] = piece_grad

            with torch.no_grad():
                total_loss += chunk_sum.detach()
                total_fkl += (fkl.detach() * w).sum()
                total_tv += (tv_dist.detach() * w).sum()
                total_ce += (ce.detach() * w).sum()
                accept_prob_vec[part] = (1.0 - 0.5 * tv_dist.detach()).clamp(0.0, 1.0)
                top1_agree_vec[part] = (s_log_p.detach().argmax(dim=-1) == t_top1).float()

        if not bool(torch.isfinite(total_loss).item()):
            raise FloatingPointError(f"non-finite MTP distillation loss: {total_loss.item()}")
        denom = max(float(global_weight_sum), 1e-12)
        ctx.save_for_backward(grad_draft)
        ctx.denom = denom
        return (
            total_loss / denom,
            total_fkl / denom,
            total_tv / denom,
            total_ce / denom,
            accept_prob_vec,
            top1_agree_vec,
        )

    @staticmethod
    def backward(ctx, grad_loss, grad_fkl, grad_tv, grad_ce, grad_acc, grad_top1):
        del grad_fkl, grad_tv, grad_ce, grad_acc, grad_top1
        (grad_draft,) = ctx.saved_tensors
        return (
            grad_draft * (grad_loss / ctx.denom),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@dataclass
class MTPDistillResult:
    """Differentiable loss plus exact speculative-decoding diagnostics for one step."""

    loss: torch.Tensor
    fkl: torch.Tensor
    tv_loss: torch.Tensor
    ce_loss: torch.Tensor
    tau_prob: torch.Tensor
    tau_greedy: torch.Tensor
    accept_prob_per_pos: torch.Tensor  # [K]
    top1_agree_per_pos: torch.Tensor  # [K]
    num_valid_positions: int
    weight_sum: float


def compute_mtp_distillation_loss(
    *,
    outputs: MTPForwardOutput,
    target_last_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    softcap: float = DEFAULT_SOFTCAP,
    loss_decay_gamma: float | None = 7.0,
    kl_alpha: float = 1.0,
    reverse_kl_weight: float = 0.0,
    tv_alpha: float = 0.0,
    ce_alpha: float = 0.0,
    token_weights: torch.Tensor | None = None,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    global_weight_sum: float | None = None,
    sync_distributed: bool = False,
) -> MTPDistillResult:
    """Compute chunked FP32 block-8 distillation loss & exact speculative acceptance metrics.

    Args:
        outputs:            Output of `Inkling2DSparkDraftModel.forward_training`.
        target_last_hidden: `[B, S, H]` target post-final-norm hidden states (detached).
        lm_head_weight:     `[V_usable, H]` frozen target usable LM head (`unpadded_vocab_size=200058`).
        loss_decay_gamma:   Optional exponential slot decay `exp(-s / gamma)` for `s = 0..K-1`.
        kl_alpha:           Weight on Forward/Mixed KL (default `1.0`).
        reverse_kl_weight:  `beta in [0, 1]` for `(1-beta)*FKL + beta*RKL` (default `0.0`).
        tv_alpha:           Optional weight on Total-Variation distance `||p_S - p_T||_1` (default `0.0`).
        ce_alpha:           Optional weight on hard cross-entropy to ground-truth `target_ids` (default `0.0`).
        token_weights:      Optional `[B, S]` per-token role/kind weights (gathered at target positions).
        chunk_size:         Chunk size along flattened positions (default `1024`).
        global_weight_sum:  Optional globally-reduced weight denominator for multi-GPU sync.
    """
    bsz, num_blocks, num_draft, hidden = outputs.corrected_hidden.shape
    device = outputs.corrected_hidden.device

    # Gather aligned target final hidden states: slot s predicts t_{a+1+s} from target_last_hidden[a + s].
    aligned_target_hidden = torch.gather(
        target_last_hidden.detach().unsqueeze(1).expand(-1, num_blocks, -1, -1),
        2,
        outputs.aligned_pred_indices.unsqueeze(-1).expand(-1, -1, -1, hidden),
    )

    eval_f = outputs.eval_mask.float()
    pos_weights = eval_f
    if token_weights is not None:
        # Target token at slot s is at index `aligned_pred_indices + 1` (clamped).
        t_idx = (outputs.aligned_pred_indices + 1).clamp(max=token_weights.shape[1] - 1)
        gathered_tw = torch.gather(
            token_weights.float().unsqueeze(1).expand(-1, num_blocks, -1),
            2,
            t_idx,
        )
        pos_weights = pos_weights * gathered_tw

    if loss_decay_gamma is not None and loss_decay_gamma > 0.0:
        slot_pos = torch.arange(num_draft, device=device, dtype=torch.float32).view(1, 1, num_draft)
        decay = torch.exp(-slot_pos / float(loss_decay_gamma))
        pos_weights = pos_weights * decay

    local_wsum = float(pos_weights.double().sum().item())
    world_size = dist.get_world_size() if (sync_distributed and dist.is_initialized()) else 1
    if global_weight_sum is not None:
        denom = float(global_weight_sum)
    elif sync_distributed and world_size > 1:
        denom = _reduce_scalar(local_wsum, device)
    else:
        denom = local_wsum

    flat_draft = outputs.corrected_hidden.reshape(-1, hidden)
    flat_target = aligned_target_hidden.reshape(-1, hidden)
    flat_w = pos_weights.reshape(-1)
    flat_ids = outputs.target_ids.reshape(-1) if ce_alpha > 0.0 else None

    loss, fkl, tv_loss, ce_loss, accept_vec, top1_vec = _ChunkedMTPDistillLoss.apply(
        flat_draft,
        flat_target,
        lm_head_weight.detach(),
        flat_w,
        flat_ids,
        float(softcap),
        float(kl_alpha),
        float(reverse_kl_weight),
        float(tv_alpha),
        float(ce_alpha),
        int(chunk_size),
        float(denom),
    )
    # Under DDP/FSDP2, grads are averaged by 1/world_size across ranks, so scaling by world_size
    # makes the reduced gradient equal to exact global sum / global_weight_sum!
    if sync_distributed and world_size > 1:
        loss = loss * float(world_size)

    with torch.no_grad():
        accept_3d = accept_vec.reshape(bsz, num_blocks, num_draft) * eval_f
        top1_3d = top1_vec.reshape(bsz, num_blocks, num_draft) * eval_f
        pos_den = eval_f.sum(dim=(0, 1)).clamp_min(1e-12)
        accept_per_pos = accept_3d.sum(dim=(0, 1)) / pos_den
        top1_per_pos = top1_3d.sum(dim=(0, 1)) / pos_den

        valid_blocks = (outputs.block_keep_mask & outputs.eval_mask.any(dim=-1)).float()
        vb_den = valid_blocks.sum().clamp_min(1e-12)
        # Expected tokens accepted per target step = 1 (bonus token) + sum_{s=0..K-1} prod_{j<=s} p_accept(j).
        tau_prob_block = accept_3d.cumprod(dim=-1).sum(dim=-1) + 1.0
        tau_greedy_block = top1_3d.cumprod(dim=-1).sum(dim=-1) + 1.0
        tau_prob = (tau_prob_block * valid_blocks).sum() / vb_den
        tau_greedy = (tau_greedy_block * valid_blocks).sum() / vb_den

    return MTPDistillResult(
        loss=loss,
        fkl=fkl.detach(),
        tv_loss=tv_loss.detach(),
        ce_loss=ce_loss.detach(),
        tau_prob=tau_prob,
        tau_greedy=tau_greedy,
        accept_prob_per_pos=accept_per_pos,
        top1_agree_per_pos=top1_per_pos,
        num_valid_positions=int(outputs.eval_mask.sum().item()),
        weight_sum=local_wsum,
    )


# ========================================================================================
# 7. Target Model Visit-Hook Feature Extractor (NeMo Inkling2ForCausalLM + Healed Trellis)
# ========================================================================================


class Inkling2TargetFeatureExtractor:
    """Non-invasively captures `target_layer_ids = [5, 23, 41, 48]` from NeMo `Inkling2ForCausalLM`.

    Verified against vLLM's `Inkling2Model` / `eagle3_utils.py` and real `mtp.safetensors`:
    - Visit `i` (`0 <= i < 48`) captures `state.partial` ENTERING visit `i` (pre-hook on
      `layers[str(layer_idx)]`), where Inkling2-Loop executes 48 visits:
      `0..5` (prelude) -> `6..17` (pass 0) -> `18..29` (pass 1) -> `30..41` (pass 2) -> `42..47` (coda).
    - Visit `48` (`== expected_total_visits`) is the post-final-norm hidden state returned by
      `target_model(..., output_hidden_states=True, logits_to_keep=1).hidden_states`.

    Works identically on both uncut BF16 `Inkling2ForCausalLM` and healed Box 12 `fit-v996-kkt`
    attached via `heal.student.attach_trellis_cut`.
    """

    def __init__(
        self,
        target_model: nn.Module,
        target_layer_ids: Iterable[int] = (5, 23, 41, 48),
        expected_total_visits: int = 48,
    ) -> None:
        self.target_model = target_model
        self.target_layer_ids = tuple(int(x) for x in target_layer_ids)
        self.expected_total_visits = int(expected_total_visits)
        self._pre_visit_targets = {vid for vid in self.target_layer_ids if vid < self.expected_total_visits}
        for vid in self.target_layer_ids:
            if vid < 0 or vid > self.expected_total_visits:
                raise ValueError(
                    f"target_layer_id {vid} out of range [0, {self.expected_total_visits}]"
                )

    def _decoder_layers(self) -> list[nn.Module]:
        layers = getattr(self.target_model, "layers", None)
        if layers is None and hasattr(self.target_model, "model"):
            layers = getattr(self.target_model.model, "layers", None)
        if layers is None:
            raise AttributeError("target_model has no `.layers` attribute")
        if isinstance(layers, nn.ModuleDict):
            return [layers[k] for k in sorted(layers.keys(), key=int)]
        return list(layers)

    @torch.no_grad()
    def extract(
        self,
        *,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run frozen target forward once; return `(target_features [B, S, 4, H], final_hidden [B, S, H])`."""
        captured: dict[int, torch.Tensor] = {}
        visit_counter = [0]

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            v = visit_counter[0]
            visit_counter[0] = v + 1
            if v in self._pre_visit_targets:
                state = args[0]
                partial = state.partial if hasattr(state, "partial") else state
                captured[v] = partial.detach()

        handles = [layer.register_forward_pre_hook(_pre_hook) for layer in self._decoder_layers()]
        try:
            kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "output_hidden_states": True,
                "logits_to_keep": 1,
            }
            if position_ids is not None:
                kwargs["position_ids"] = position_ids
            if padding_mask is not None:
                kwargs["padding_mask"] = padding_mask
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            out = self.target_model(**kwargs)
        finally:
            for h in handles:
                h.remove()

        if visit_counter[0] != self.expected_total_visits:
            raise RuntimeError(
                f"expected {self.expected_total_visits} target layer visits, observed {visit_counter[0]}"
            )

        final_h = out.hidden_states.detach() if hasattr(out, "hidden_states") else out.detach()
        if self.expected_total_visits in self.target_layer_ids:
            captured[self.expected_total_visits] = final_h

        taps = []
        for vid in self.target_layer_ids:
            if vid not in captured:
                raise RuntimeError(f"failed to capture target visit {vid}")
            taps.append(captured[vid])
        target_features = torch.stack(taps, dim=2)  # [B, S, num_taps, H]
        return target_features, final_h


# ========================================================================================
# 8. Optional L2 Anchor & Continuous EMA Over Trainable Draft Parameters
# ========================================================================================


class DraftL2Anchor:
    """Gradient-level L2 anchor `lambda * (p - p_0)` keeping aligned MTP close to shipped init."""

    def __init__(self, model: nn.Module, strength: float) -> None:
        self.strength = float(strength)
        self.snapshots: list[tuple[nn.Parameter, torch.Tensor]] = []
        if self.strength > 0.0:
            for p in model.parameters():
                if p.requires_grad:
                    self.snapshots.append((p, p.detach().clone()))

    @torch.no_grad()
    def apply_to_grads(self) -> None:
        if self.strength <= 0.0:
            return
        for p, p0 in self.snapshots:
            if p.grad is not None:
                p.grad.add_(p.detach() - p0, alpha=self.strength)


class DraftEMA:
    """Exponential moving average of trainable MTP parameters with context-managed eval swap."""

    def __init__(self, model: nn.Module, decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.steps = 0
        self.shadow: list[tuple[nn.Parameter, torch.Tensor]] = [
            (p, p.detach().clone()) for p in model.parameters() if p.requires_grad
        ]

    @torch.no_grad()
    def update(self) -> None:
        self.steps += 1
        d = min(self.decay, 1.0 - 1.0 / (self.steps + 1.0))
        for p, s in self.shadow:
            s.mul_(d).add_(p.detach(), alpha=1.0 - d)

    @contextmanager
    def apply_shadow(self):
        backups = [p.detach().clone() for p, _ in self.shadow]
        with torch.no_grad():
            for p, s in self.shadow:
                p.copy_(s)
        try:
            yield
        finally:
            with torch.no_grad():
                for (p, _), b in zip(self.shadow, backups):
                    p.copy_(b)


# ========================================================================================
# 9. Analytical FLOPs & Memory Budget Estimator (8xGB300 vs 1xColab Blackwell G4 96GB)
# ========================================================================================


def estimate_mtp_training_budget(
    config: DSparkMTPConfig,
    *,
    seq_len: int = 65536,
    num_anchors: int = 2048,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    total_context_tokens: int = 100_000_000,
    avg_doc_len: int = 16384,
) -> dict[str, Any]:
    """Closed-form FLOPs, VRAM, and wall-clock comparison for 8xGB300 vs 1xColab G4 96GB."""
    shapes = config.expected_tensor_shapes()
    total_params = sum(math.prod(s) for s in shapes.values())
    bf16_bytes = total_params * 2

    h = config.hidden_size
    q_dim = config.num_attention_heads * config.head_dim
    kv_dim = config.num_key_value_heads * config.head_dim
    inter = config.intermediate_size
    r = config.markov_rank
    v_use = config.unpadded_vocab_size
    b_sz = config.block_size
    k_draft = config.num_speculative_tokens
    n_layers = config.num_hidden_layers
    n_local = len(config.local_layer_ids)
    n_full = n_layers - n_local

    q_tok = num_anchors * b_sz
    m_sup = num_anchors * k_draft
    c_full_avg = min(seq_len, avg_doc_len) / 2.0

    # --- Forward + Backward FLOPs for ONE packed row of length `seq_len` ---
    # 1. Frozen Inkling-2-Mini target forward (~5.0B active params across 48 visits).
    target_linear_flops = 2.0 * 5.0e9 * seq_len
    # 4 full-attn visits (L5, L11x3, L17x3, L23 -> actually 8 full-attn visits in 48-visit loop!) + 40 sliding-1024 visits.
    target_attn_flops = (
        8 * 4.0 * 24 * 128 * seq_len * c_full_avg
        + 40 * 4.0 * 24 * 128 * seq_len * 1024.0
    )
    target_fwd_flops = target_linear_flops + target_attn_flops

    # 2. Draft context K/V projections (3 layers, S tokens, fwd + bwd = 3x fwd).
    draft_ctx_kv_fwd = n_layers * 2.0 * seq_len * (2 * kv_dim * h)
    draft_ctx_kv_fb = 3.0 * draft_ctx_kv_fwd

    # 3. Draft block linears (3 layers, Q = 8*N tokens, fwd + bwd = 3x fwd).
    per_layer_block_params = q_dim * h + 2 * kv_dim * h + h * q_dim + 3 * inter * h
    draft_block_lin_fwd = n_layers * 2.0 * q_tok * per_layer_block_params
    draft_block_lin_fb = 3.0 * draft_block_lin_fwd

    # 4. Draft attention (2 local layers W=1032, 1 full layer avg ctx C_full_avg, fwd + bwd = 3x fwd).
    draft_attn_fwd = (
        n_local * 4.0 * q_tok * q_dim * (config.sliding_window_size + b_sz)
        + n_full * 4.0 * q_tok * q_dim * (c_full_avg + b_sz)
    )
    draft_attn_fb = 3.0 * draft_attn_fwd

    # 5. Markov RNN head (M = 7*N positions, fwd + bwd = 3x fwd).
    markov_fwd = 2.0 * m_sup * ((3 * r) * (2 * r + 2 * h) + h * r)
    markov_fb = 3.0 * markov_fwd

    # 6. Chunked FP32 LM-head KL (teacher 1x fwd + student fwd + bwd w.r.t. hidden = 3x matmul total).
    lm_head_kl_flops = 3.0 * (2.0 * m_sup * v_use * h)

    draft_total_fb = draft_ctx_kv_fb + draft_block_lin_fb + draft_attn_fb + markov_fb + lm_head_kl_flops
    total_row_flops = target_fwd_flops + draft_total_fb

    # --- Memory breakdown (GiB) ---
    gib = float(1024**3)
    draft_static_ddp_gib = (
        total_params * (2 + 4 + 4 + 8 + 2)  # BF16 w + FP32 master + FP32 grad + FP32 Adam m,v + BF16 EMA
    ) / gib
    draft_static_fsdp8_gib = draft_static_ddp_gib / 8.0 + (bf16_bytes / gib)  # ~1 all-gather buffer
    draft_act_gib = (
        seq_len * config.num_target_taps * h * 2  # target features [1, S, 4, H] BF16
        + n_layers * 2 * seq_len * kv_dim * 2  # ctx K/V
        + n_layers * q_tok * (4 * h + 2 * inter + q_dim) * 2  # block activations
        + chunk_size * v_use * 4 * 2  # FP32 chunked teacher+draft logits
    ) / gib

    # Target HBM footprints:
    # - 8xGB300 (EP=8): 24.46B/8 * 2B (6.12 GB) + 1.95B * 2B (3.90 GB) = ~10.0 GB/GPU (or ~3.1 GB packed trellis)
    # - 1xColab G4 96GB: full unpacked BF16 resident = 52.8 GB, OR packed Box 12 fit-v996-kkt = 9.97 GB + ~3 GB decode buf
    gb300_hbm_per_gpu_gib = 10.0 + 3.5 + draft_static_ddp_gib + draft_act_gib
    colab_g4_resident_bf16_gib = 52.8 + 2.5 + draft_static_ddp_gib + draft_act_gib * (16384.0 / seq_len)
    colab_g4_packed_trellis_gib = 13.0 + 2.5 + draft_static_ddp_gib + draft_act_gib * (16384.0 / seq_len)

    # --- Wall-clock estimates for `total_context_tokens` (e.g. 100M ctx tok -> ~21.9M supervised draft tok at N=2048/64K) ---
    total_rows = total_context_tokens / float(seq_len)
    total_supervised_draft_tokens = total_rows * m_sup
    total_pflops_needed = (total_rows * total_row_flops) / 1e15

    # Conservative sustained BF16 compute anchored to DESIGN.md & CMP 170HX benchmarks:
    # - 8xGB300 (20 PFLOPS peak BF16): conservative 15% MFU = 3.0 PFLOPS sustained (~240K ctx tok/s;
    #   note full base-model heal with student F+B is ~4x more FLOPs/tok and targets 75-100K tok/s).
    # - 1xColab Blackwell G4 96GB (RTX PRO 6000 Blackwell): conservative 0.16 PFLOPS sustained
    #   (~12.8K ctx tok/s, ~2.3x our measured SM80 CMP 170HX 5.6K tok/s).
    gb300_sustained_pflops = 3.0
    colab_g4_sustained_pflops = 0.16

    gb300_minutes = (total_pflops_needed / gb300_sustained_pflops) / 60.0
    colab_g4_minutes = (total_pflops_needed / colab_g4_sustained_pflops) / 60.0

    return {
        "params": {
            "num_tensors": len(shapes),
            "total_params": total_params,
            "bf16_mb": round(bf16_bytes / 1e6, 2),
        },
        "step_config": {
            "seq_len": seq_len,
            "num_anchors": num_anchors,
            "draft_block_tokens_Q": q_tok,
            "supervised_draft_tokens_M": m_sup,
            "chunk_size": chunk_size,
            "total_context_tokens": total_context_tokens,
            "total_supervised_draft_tokens": int(total_supervised_draft_tokens),
        },
        "flops_per_row_tflops": {
            "target_forward": round(target_fwd_flops / 1e12, 2),
            "draft_ctx_kv_fb": round(draft_ctx_kv_fb / 1e12, 2),
            "draft_block_linear_fb": round(draft_block_lin_fb / 1e12, 2),
            "draft_attention_fb": round(draft_attn_fb / 1e12, 2),
            "draft_markov_rnn_fb": round(markov_fb / 1e12, 2),
            "chunked_lm_head_kl": round(lm_head_kl_flops / 1e12, 2),
            "draft_total_fb": round(draft_total_fb / 1e12, 2),
            "grand_total": round(total_row_flops / 1e12, 2),
            "draft_share_pct": round(100.0 * draft_total_fb / total_row_flops, 2),
        },
        "memory_gib": {
            "draft_static_ddp": round(draft_static_ddp_gib, 2),
            "draft_static_fsdp8": round(draft_static_fsdp8_gib, 2),
            "draft_activations_and_kl_chunk": round(draft_act_gib, 2),
            "gb300x8_per_gpu_total_of_288": round(gb300_hbm_per_gpu_gib, 2),
            "colab_g4_96gb_resident_bf16_s16k": round(colab_g4_resident_bf16_gib, 2),
            "colab_g4_96gb_packed_trellis_s16k": round(colab_g4_packed_trellis_gib, 2),
        },
        "wall_clock_for_budget": {
            "total_pflops_sec": round(total_pflops_needed, 1),
            "gb300x8_minutes_est": round(gb300_minutes, 1),
            "gb300x8_ctx_tok_per_sec_est": int(total_context_tokens / max(gb300_minutes * 60.0, 1.0)),
            "colab_g4_96gb_minutes_est": round(colab_g4_minutes, 1),
            "colab_g4_96gb_ctx_tok_per_sec_est": int(total_context_tokens / max(colab_g4_minutes * 60.0, 1.0)),
        },
    }


# ========================================================================================
# 10. Distributed Wrapping (DDP / FSDP2) & Production Training Loop
# ========================================================================================


def wrap_draft_distributed(
    draft: Inkling2DSparkDraftModel,
    strategy: str,
    *,
    device: torch.device,
) -> nn.Module:
    """Wrap `Inkling2DSparkDraftModel` for DDP or FSDP2 (`none` returns unwrapped)."""
    strategy = str(strategy).strip().lower()
    if strategy in ("none", "single", "") or not dist.is_initialized() or dist.get_world_size() <= 1:
        return draft
    if strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel

        device_ids = [device.index] if device.type == "cuda" else None
        return DistributedDataParallel(draft, device_ids=device_ids, find_unused_parameters=False)
    if strategy == "fsdp2":
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )
        for layer in draft.layers:
            fully_shard(layer, mp_policy=mp_policy)
        fully_shard(draft.markov_head, mp_policy=mp_policy)
        fully_shard(draft, mp_policy=mp_policy)
        return draft
    raise ValueError(f"unsupported draft_dist strategy: {strategy!r}; expected 'none', 'ddp', or 'fsdp2'")


def _cosine_lr(step: int, max_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if max_steps <= warmup_steps:
        return min_lr
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _reduce_scalar(val: float, device: torch.device, op=None) -> float:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return val
    t = torch.tensor(val, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM if op is None else op)
    return float(t.item())


@dataclass
class MTPTrainConfig:
    """Training hyperparameters for aligning `mtp.safetensors` to a frozen target model."""

    max_steps: int = 200
    grad_accum_steps: int = 1
    num_anchors: int = 2048
    chunk_size: int = DEFAULT_CHUNK_TOKENS
    optimizer: str = "adamw"  # "adamw" (FP32 master AdamW) or "muon_hybrid" (Muon on 2D dense layers + AdamW rest)
    lr: float = 1.0e-4
    min_lr: float = 1.0e-5
    muon_lr: float = 1.5e-3
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    warmup_steps: int = 20
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    kl_alpha: float = 1.0
    reverse_kl_weight: float = 0.0
    tv_alpha: float = 0.0
    ce_alpha: float = 0.0
    loss_decay_gamma: float | None = 7.0
    l2_anchor: float = 1.0e-4
    ema_decay: float = 0.99
    attn_backend: str = "auto"
    activation_checkpointing: bool = False
    log_every: int = 10
    eval_every: int = 50
    save_every: int = 100
    prompt_loss_weight: float = 0.05
    reply_loss_weight: float = 1.0
    seed: int = 1234


@torch.no_grad()
def _newton_schulz_polar(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization for 2D dense transformer matrices (Muon)."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    transposed = g.shape[0] > g.shape[1]
    x = g.float().T if transposed else g.float()
    x = x / (x.norm() + eps)
    for _ in range(int(steps)):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    return x.T if transposed else x


class _DenseMuon(torch.optim.Optimizer):
    """Muon optimizer for 2D dense transformer projections (attention + MLP) with RMS aspect scaling."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        *,
        lr: float = 1.5e-3,
        momentum: float = 0.95,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        nesterov: bool = True,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            ns_steps=int(ns_steps),
            weight_decay=float(weight_decay),
            nesterov=bool(nesterov),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            nesterov = group["nesterov"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(g)
                buf = st["momentum_buffer"]
                buf.mul_(beta).add_(g)
                upd = g.add(buf, alpha=beta) if nesterov else buf
                orth = _newton_schulz_polar(upd, steps=ns_steps)
                # Match RMS update norm across rectangular projections (Moonlight / Keller Jordan convention).
                rms_scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth.to(p.dtype), alpha=-lr * rms_scale)
        return loss


class _HybridDraftOptimizer:
    """Wrapper driving Muon on 2D dense transformer layers + FP32 AdamW on norms/biases/Markov head."""

    def __init__(self, optimizers: list[tuple[torch.optim.Optimizer, float]]) -> None:
        self._opts = optimizers

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt, _ in self._opts:
            opt.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float) -> None:
        for opt, base_lr in self._opts:
            for pg in opt.param_groups:
                pg["lr"] = base_lr * float(scale)

    def step(self) -> None:
        for opt, _ in self._opts:
            opt.step()


def _build_draft_optimizer(draft_model: nn.Module, train_cfg: MTPTrainConfig) -> _HybridDraftOptimizer:
    """Build FP32-master AdamW or hybrid Muon (2D dense attention/MLP) + AdamW (norms/biases/Markov)."""
    opt_kind = str(train_cfg.optimizer).strip().lower()
    if opt_kind == "adamw":
        params = [p for p in draft_model.parameters() if p.requires_grad]
        use_fused = bool(params) and all(p.is_cuda for p in params)
        adamw = torch.optim.AdamW(
            params,
            lr=train_cfg.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=train_cfg.weight_decay,
            fused=use_fused,
        )
        return _HybridDraftOptimizer([(adamw, float(train_cfg.lr))])

    if opt_kind == "muon_hybrid":
        muon_params: list[nn.Parameter] = []
        adam_params: list[nn.Parameter] = []
        for raw_name, p in draft_model.named_parameters():
            if not p.requires_grad:
                continue
            name = raw_name.replace("module.", "").replace("_orig_mod.", "")
            is_dense_2d = (
                p.ndim == 2
                and name.startswith("layers.")
                and (".self_attn." in name or ".mlp." in name)
                and name.endswith(".weight")
            )
            if is_dense_2d:
                muon_params.append(p)
            else:
                adam_params.append(p)
        subs: list[tuple[torch.optim.Optimizer, float]] = []
        if muon_params:
            subs.append(
                (
                    _DenseMuon(
                        muon_params,
                        lr=train_cfg.muon_lr,
                        momentum=train_cfg.muon_momentum,
                        ns_steps=train_cfg.muon_ns_steps,
                        weight_decay=train_cfg.weight_decay,
                    ),
                    float(train_cfg.muon_lr),
                )
            )
        if adam_params:
            use_fused = all(p.is_cuda for p in adam_params)
            subs.append(
                (
                    torch.optim.AdamW(
                        adam_params,
                        lr=train_cfg.lr,
                        betas=(0.9, 0.95),
                        eps=1e-8,
                        weight_decay=train_cfg.weight_decay,
                        fused=use_fused,
                    ),
                    float(train_cfg.lr),
                )
            )
        return _HybridDraftOptimizer(subs)

    raise ValueError(f"unsupported MTP optimizer {train_cfg.optimizer!r}; expected 'adamw' or 'muon_hybrid'")


def build_mtp_role_weights(
    kind_role: torch.Tensor | None,
    labels: torch.Tensor | None,
    *,
    prompt_weight: float = 0.05,
    reply_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive token-indexed `(loss_mask [B, S], token_weights [B, S])` from `PackedWindows` tensors.

    `heal/pack_shards.py` stores next-token target roles shifted left by 1: `kind_role[b, t]` is
    the role of token `t + 1` (with `DOC_END_SENTINEL=255` on each document's final token and
    `PAD_SENTINEL=254` on padding). Converting to token coordinates once aligns `loss_mask[a+1+s]`
    and `token_weights[a+1+s]` to the exact target token `t_{a+1+s}`, including each document's
    final reply token.
    """
    from heal.pack_shards import DOC_END_SENTINEL

    if kind_role is not None:
        dev = kind_role.device
        bsz, seqlen = kind_role.shape
        is_pad = kind_role == PAD_SENTINEL
        prev_kr = torch.full((bsz, seqlen), DOC_END_SENTINEL, dtype=kind_role.dtype, device=dev)
        if seqlen > 1:
            prev_kr[:, 1:] = kind_role[:, :-1]
        valid_target_tok = (~is_pad) & (prev_kr != PAD_SENTINEL) & (prev_kr != DOC_END_SENTINEL)
        is_prompt = (prev_kr & 1) == 1
        tw = torch.where(
            ~valid_target_tok,
            torch.zeros((), dtype=torch.float32, device=dev),
            torch.where(
                is_prompt,
                torch.full((), float(prompt_weight), dtype=torch.float32, device=dev),
                torch.full((), float(reply_weight), dtype=torch.float32, device=dev),
            ),
        )
        loss_mask = valid_target_tok & (tw > 0.0)
        return loss_mask.float(), tw
    assert labels is not None
    valid = labels != IGNORED_LABEL
    return valid.float(), valid.float()


def train_mtp_loop(
    *,
    draft_model: nn.Module,
    feature_extractor: Callable[[dict[str, torch.Tensor]], tuple[torch.Tensor, torch.Tensor]],
    embed_tokens: nn.Embedding | torch.Tensor,
    embed_norm_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    train_loader: Iterable[dict[str, torch.Tensor]],
    eval_loader: Iterable[dict[str, torch.Tensor]] | None,
    train_cfg: MTPTrainConfig,
    output_dir: Path | str | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Core standalone training & evaluation loop (works on CPU, 1x GPU, DDP, and FSDP2)."""
    dev = torch.device(device)
    is_main = not dist.is_initialized() or dist.get_rank() == 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    unwrapped: Inkling2DSparkDraftModel = (
        draft_model.module if hasattr(draft_model, "module") else draft_model  # type: ignore[assignment]
    )
    softcap = unwrapped.config.final_logit_softcapping

    optimizer = _build_draft_optimizer(draft_model, train_cfg)
    l2_anchor = DraftL2Anchor(draft_model, train_cfg.l2_anchor) if train_cfg.l2_anchor > 0 else None
    ema = DraftEMA(draft_model, train_cfg.ema_decay) if train_cfg.ema_decay > 0 else None
    # Keep frozen LM head in BF16 on CUDA for Tensor-Core GEMMs (~20x faster than IEEE FP32;
    # softcap & log_softmax remain in compiled FP32), and in FP32 on CPU.
    use_cuda_bf16_amp = dev.type == "cuda"
    lm_head_active = (
        lm_head_weight.detach().to(torch.bfloat16).contiguous()
        if use_cuda_bf16_amp
        else lm_head_weight.detach().float().contiguous()
    )

    @torch.no_grad()
    def run_eval(tag: str) -> dict[str, float]:
        if eval_loader is None:
            return {}
        was_training = draft_model.training
        draft_model.eval()
        ctx_ema = ema.apply_shadow() if (ema is not None and ema.steps > 0) else nullcontext()
        sum_fkl = 0.0
        sum_tau_p = 0.0
        sum_tau_g = 0.0
        sum_w = 0.0
        n_batches = 0
        acc_pos = torch.zeros(unwrapped.config.num_speculative_tokens, dtype=torch.float64, device=dev)
        top1_pos = torch.zeros(unwrapped.config.num_speculative_tokens, dtype=torch.float64, device=dev)
        eval_gen = torch.Generator(device=dev)
        eval_gen.manual_seed(train_cfg.seed + 777)
        with ctx_ema:
            for batch in eval_loader:
                batch = {k: v.to(dev, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
                target_feats, target_final = feature_extractor(batch)
                lmask, tweights = build_mtp_role_weights(
                    batch.get("kind_role"),
                    batch.get("labels"),
                    prompt_weight=train_cfg.prompt_loss_weight,
                    reply_weight=train_cfg.reply_loss_weight,
                )
                amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_cuda_bf16_amp else nullcontext()
                with amp_ctx:
                    fwd_out = draft_model(
                        input_ids=batch["input_ids"],
                        target_features=target_feats,
                        embed_tokens=embed_tokens,
                        embed_norm_weight=embed_norm_weight,
                        loss_mask=lmask,
                        position_ids=batch.get("position_ids"),
                        padding_mask=batch.get("padding_mask"),
                        num_anchors=train_cfg.num_anchors,
                        attn_backend=train_cfg.attn_backend,
                        generator=eval_gen,
                    )
                res = compute_mtp_distillation_loss(
                    outputs=fwd_out,
                    target_last_hidden=target_final,
                    lm_head_weight=lm_head_active,
                    softcap=softcap,
                    loss_decay_gamma=train_cfg.loss_decay_gamma,
                    kl_alpha=train_cfg.kl_alpha,
                    reverse_kl_weight=train_cfg.reverse_kl_weight,
                    tv_alpha=train_cfg.tv_alpha,
                    ce_alpha=train_cfg.ce_alpha,
                    token_weights=tweights,
                    chunk_size=train_cfg.chunk_size,
                )
                sum_fkl += float(res.fkl.item()) * res.weight_sum
                sum_tau_p += float(res.tau_prob.item())
                sum_tau_g += float(res.tau_greedy.item())
                sum_w += res.weight_sum
                acc_pos += res.accept_prob_per_pos.double()
                top1_pos += res.top1_agree_per_pos.double()
                n_batches += 1

        draft_model.train(was_training)
        g_fkl = _reduce_scalar(sum_fkl, dev)
        g_w = _reduce_scalar(sum_w, dev)
        g_tau_p = _reduce_scalar(sum_tau_p, dev)
        g_tau_g = _reduce_scalar(sum_tau_g, dev)
        g_nb = _reduce_scalar(float(n_batches), dev)
        if dist.is_initialized() and world_size > 1:
            dist.all_reduce(acc_pos, op=dist.ReduceOp.SUM)
            dist.all_reduce(top1_pos, op=dist.ReduceOp.SUM)
        metrics: dict[str, float] = {
            "fkl": g_fkl / max(g_w, 1e-12),
            "tau_prob": g_tau_p / max(g_nb, 1.0),
            "tau_greedy": g_tau_g / max(g_nb, 1.0),
        }
        for s in range(unwrapped.config.num_speculative_tokens):
            metrics[f"accept@{s}"] = float((acc_pos[s] / max(g_nb, 1.0)).item())
            metrics[f"top1@{s}"] = float((top1_pos[s] / max(g_nb, 1.0)).item())
        if is_main:
            logger.info(
                "mtp eval [%s]: fkl=%.6f tau_prob=%.3f tau_greedy=%.3f accept@0..6=%s",
                tag,
                metrics["fkl"],
                metrics["tau_prob"],
                metrics["tau_greedy"],
                [round(metrics[f"accept@{s}"], 3) for s in range(unwrapped.config.num_speculative_tokens)],
            )
        return metrics

    history: list[dict[str, Any]] = []
    step0_eval = run_eval("step-0")
    data_iter = iter(train_loader)
    train_gen = torch.Generator(device=dev)
    train_gen.manual_seed(train_cfg.seed + (dist.get_rank() if dist.is_initialized() else 0))

    draft_model.train()
    t_start = time.perf_counter()
    for step in range(train_cfg.max_steps):
        lr_now = _cosine_lr(step, train_cfg.max_steps, train_cfg.lr, train_cfg.min_lr, train_cfg.warmup_steps)
        lr_scale = lr_now / max(train_cfg.lr, 1e-12)
        optimizer.set_lr_scale(lr_scale)

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_fkl = 0.0
        step_tau_p = 0.0
        step_tau_g = 0.0

        for micro in range(train_cfg.grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            batch = {k: v.to(dev, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            target_feats, target_final = feature_extractor(batch)
            lmask, tweights = build_mtp_role_weights(
                batch.get("kind_role"),
                batch.get("labels"),
                prompt_weight=train_cfg.prompt_loss_weight,
                reply_weight=train_cfg.reply_loss_weight,
            )

            no_sync_ctx = (
                draft_model.no_sync()
                if (hasattr(draft_model, "no_sync") and micro < train_cfg.grad_accum_steps - 1)
                else nullcontext()
            )
            with no_sync_ctx:
                amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_cuda_bf16_amp else nullcontext()
                with amp_ctx:
                    fwd_out = draft_model(
                        input_ids=batch["input_ids"],
                        target_features=target_feats,
                        embed_tokens=embed_tokens,
                        embed_norm_weight=embed_norm_weight,
                        loss_mask=lmask,
                        position_ids=batch.get("position_ids"),
                        padding_mask=batch.get("padding_mask"),
                        num_anchors=train_cfg.num_anchors,
                        attn_backend=train_cfg.attn_backend,
                        activation_checkpointing=train_cfg.activation_checkpointing,
                        generator=train_gen,
                    )
                res = compute_mtp_distillation_loss(
                    outputs=fwd_out,
                    target_last_hidden=target_final,
                    lm_head_weight=lm_head_active,
                    softcap=softcap,
                    loss_decay_gamma=train_cfg.loss_decay_gamma,
                    kl_alpha=train_cfg.kl_alpha,
                    reverse_kl_weight=train_cfg.reverse_kl_weight,
                    tv_alpha=train_cfg.tv_alpha,
                    ce_alpha=train_cfg.ce_alpha,
                    token_weights=tweights,
                    chunk_size=train_cfg.chunk_size,
                    sync_distributed=(world_size > 1),
                )
                (res.loss / float(train_cfg.grad_accum_steps)).backward()

            # When sync_distributed=True, res.loss was scaled by world_size for DDP/FSDP grad parity;
            # log the unscaled global-denominator contribution cleanly.
            report_loss = float(res.loss.detach().item()) / float(world_size if world_size > 1 else 1)
            step_loss += report_loss / float(train_cfg.grad_accum_steps)
            step_fkl += float(res.fkl.item()) / float(train_cfg.grad_accum_steps)
            step_tau_p += float(res.tau_prob.item()) / float(train_cfg.grad_accum_steps)
            step_tau_g += float(res.tau_greedy.item()) / float(train_cfg.grad_accum_steps)

        if l2_anchor is not None:
            l2_anchor.apply_to_grads()

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in draft_model.parameters() if p.requires_grad],
                train_cfg.grad_clip,
            ).item()
            if train_cfg.grad_clip > 0.0
            else 0.0
        )
        optimizer.step()
        if ema is not None:
            ema.update()

        rec = {
            "step": step + 1,
            "loss": _reduce_scalar(step_loss, dev) if world_size > 1 else step_loss,
            "fkl": _reduce_scalar(step_fkl, dev) if world_size > 1 else step_fkl,
            "tau_prob": _reduce_scalar(step_tau_p, dev) / world_size,
            "tau_greedy": _reduce_scalar(step_tau_g, dev) / world_size,
            "grad_norm": grad_norm,
            "lr": lr_now,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        history.append(rec)

        if is_main and ((step + 1) % max(train_cfg.log_every, 1) == 0 or step == 0 or step + 1 == train_cfg.max_steps):
            logger.info(
                "mtp step %d/%d | loss=%.5f fkl=%.5f tau_p=%.3f tau_g=%.3f gnorm=%.3f lr=%.2e",
                step + 1,
                train_cfg.max_steps,
                rec["loss"],
                rec["fkl"],
                rec["tau_prob"],
                rec["tau_greedy"],
                rec["grad_norm"],
                rec["lr"],
            )

        if train_cfg.eval_every > 0 and (step + 1) % train_cfg.eval_every == 0:
            run_eval(f"step-{step + 1}")

        if output_dir is not None and train_cfg.save_every > 0 and (step + 1) % train_cfg.save_every == 0:
            ctx_ema = ema.apply_shadow() if (ema is not None and ema.steps > 0) else nullcontext()
            with ctx_ema:
                export_mtp_safetensors(
                    draft_model,
                    Path(output_dir) / f"step-{step + 1}",
                    write=is_main,
                    extra_meta={"step": step + 1, "last_metrics": rec},
                )

    final_eval = run_eval("final")
    export_info = None
    if output_dir is not None:
        ctx_ema = ema.apply_shadow() if (ema is not None and ema.steps > 0) else nullcontext()
        with ctx_ema:
            export_info = export_mtp_safetensors(
                draft_model,
                Path(output_dir) / "final",
                write=is_main,
                extra_meta={
                    "step": train_cfg.max_steps,
                    "step0_eval": step0_eval,
                    "final_eval": final_eval,
                    "train_cfg": asdict(train_cfg),
                },
            )
    return {
        "step0_eval": step0_eval,
        "final_eval": final_eval,
        "history": history,
        "export": export_info,
    }


# ========================================================================================
# 11. CLI Entrypoint (1xColab Blackwell G4 96GB & 8xGB300 torchrun)
# ========================================================================================


def _load_frozen_nemo_target(args: argparse.Namespace, device: torch.device) -> tuple[nn.Module, torch.Tensor, nn.Embedding, torch.Tensor]:
    """Load frozen text-only Inkling-2-Mini target via NeMo AutoModel (replicated per rank, zero EP comms)
    and optionally attach + genuinely bake a healed Box 12 / bw-quant Trellis cut into BF16."""
    from nemo_automodel import NeMoAutoModelForCausalLM
    from nemo_automodel.components.models.common import BackendConfig
    from transformers import AutoConfig

    from heal.nemo_model import usable_head
    from heal.student import (
        apply_bf16_flex_attention_patch,
        attach_trellis_cut,
        bake_trellis_experts_to_bf16,
        share_flex_attention_compiles,
    )

    # Pin text-only architecture explicitly so multimodal vision weights are never loaded,
    # and use dispatcher="torch" because the frozen target is replicated per GPU (not EP-sharded:
    # 52.8 GB baked BF16 fits easily on 288 GB GB300 with zero cross-GPU EP all-to-all overhead!).
    hf_cfg = AutoConfig.from_pretrained(str(args.shipped_directory), trust_remote_code=True)
    hf_cfg.architectures = ["Inkling2ForCausalLM"]

    is_rocm = getattr(torch.version, "hip", None) is not None
    backend = BackendConfig(
        attn="flex" if device.type == "cuda" else "eager",
        linear="torch",
        rms_norm="torch",
        experts="torch_mm" if (device.type == "cuda" and not is_rocm) else "torch",
        dispatcher="torch",
        gate_precision=torch.float32,
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=True,
        enable_fsdp_optimizations=False,
    )
    target = NeMoAutoModelForCausalLM.from_pretrained(
        str(args.shipped_directory),
        config=hf_cfg,
        dtype=torch.bfloat16,
        use_liger_kernel=False,
        use_sdpa_patching=False,
        backend=backend,
    ).to(device)

    if args.fit_directory:
        fit_dir = Path(args.fit_directory)
        table_dir = Path(args.table_directory or args.fit_directory)
        if args.dense_file:
            dense_file = Path(args.dense_file)
            if not dense_file.exists():
                raise FileNotFoundError(f"--dense-file does not exist: {dense_file}")
        else:
            dense_file = None
            for cand in (
                "dense.fit-attn-b5c-out-b5c-healed.safetensors",
                "dense.fit-attn-b5c-out-b5c.safetensors",
                "dense.fit-attn-b6-out-b6-healed.safetensors",
                "dense.fit-attn-b6-out-b6.safetensors",
            ):
                if (fit_dir / cand).exists():
                    dense_file = fit_dir / cand
                    break
            if dense_file is None:
                raise FileNotFoundError(f"no dense safetensors found in {fit_dir}; pass --dense-file explicitly")
        attach_trellis_cut(
            target,
            fit_directory=fit_dir,
            table_directory=table_dir,
            dense_file=dense_file,
            fit_tag=args.fit_tag,
            train_codes=False,
            train_scales=False,
            train_tables=False,
            train_controllers=False,
            train_sconv=False,
            train_queries=False,
            train_block6_attn_scales=False,
            train_norms=False,
            cache_indices=bool(args.cache_target_indices),
            release_base_expert_weights=bool(args.release_base_expert_weights),
            round_inputs=False,
        )
        if args.bake_trellis_target:
            # Genuinely decode all 48 frozen Trellis expert parts into native BF16 params, restore
            # native forward, and free packed buffers + table bank (asserts 48/48 baked!).
            baked = bake_trellis_experts_to_bf16(target)
            if not dist.is_initialized() or dist.get_rank() == 0:
                logger.info("MTP target: genuinely baked %d Trellis expert parts into replicated BF16", baked)

    if device.type == "cuda" and args.flex_attn_bf16_qkv:
        apply_bf16_flex_attention_patch(target)
        share_flex_attention_compiles(target)

    target.eval()
    for name, p in target.named_parameters():
        p.requires_grad_(False)
        if p.is_meta or p.dtype not in (torch.bfloat16, torch.float32, torch.float16):
            raise RuntimeError(f"MTP target parameter {name} has unexpected state/dtype: is_meta={p.is_meta}, dtype={p.dtype}")

    head = usable_head(target, fp32=(device.type != "cuda"))
    embed_tokens = target.embed_tokens
    embed_norm_w = target.embed_norm.weight.detach()
    if isinstance(embed_norm_w, DTensor):
        embed_norm_w = embed_norm_w.full_tensor()
    return target, head, embed_tokens, embed_norm_w


def _load_frozen_standalone_target(
    args: argparse.Namespace, device: torch.device, target_layer_ids: Iterable[int]
) -> tuple[Callable[[dict[str, torch.Tensor]], tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load frozen Inkling-2-Mini target via zero-NeMo `StandaloneInklingStage` (~12.8 GB VRAM!)."""
    from heal.standalone_model import PackedBatchMeta, StandaloneInklingStage

    fit_dir = Path(args.fit_directory) if args.fit_directory else None
    if fit_dir is None and (args.dense_file is not None or args.table_directory is not None):
        raise ValueError("--dense-file and --table-directory require --fit-directory when using --target-engine standalone")
    table_dir = Path(args.table_directory or args.fit_directory) if args.fit_directory else None
    dense_file = None
    if fit_dir is not None:
        if args.dense_file:
            dense_file = Path(args.dense_file)
            if not dense_file.exists():
                raise FileNotFoundError(f"--dense-file does not exist: {dense_file}")
        else:
            for cand in (
                "dense.fit-attn-b5c-out-b5c-healed.safetensors",
                "dense.fit-attn-b5c-out-b5c.safetensors",
                "dense.fit-attn-b6-out-b6-healed.safetensors",
                "dense.fit-attn-b6-out-b6.safetensors",
            ):
                if (fit_dir / cand).exists():
                    dense_file = fit_dir / cand
                    break
            if dense_file is None:
                raise FileNotFoundError(f"no dense safetensors found in {fit_dir}; pass --dense-file explicitly")

    stage = StandaloneInklingStage(
        args.shipped_directory,
        stage_id=0,
        num_stages=1,
        is_teacher=(fit_dir is None),
        device=device,
        fit_dir=fit_dir,
        table_dir=table_dir,
        dense_file=dense_file,
        fit_tag=args.fit_tag,
        train_codes=False,
        train_scales=False,
        train_tables=False,
        train_controllers=False,
        train_sconv=False,
        train_queries=False,
        offload_u_lat=False,
        cache_indices=bool(args.cache_target_indices),
        activation_checkpointing=False,
    )
    stage.eval()
    tids = tuple(int(x) for x in target_layer_ids)

    @torch.no_grad()
    def _extract_fn(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        ids = batch["input_ids"]
        bsz, seqlen = ids.shape
        if bsz != 1:
            raise ValueError(f"standalone MTP target expects batch_size=1 packed rows, got {bsz}")
        pos = batch.get("position_ids")
        if pos is None:
            pos = torch.arange(seqlen, dtype=torch.int64, device=ids.device).unsqueeze(0)
        meta = PackedBatchMeta.from_batch(pos, batch.get("padding_mask"), stage.config, device)
        final_h, taps = stage.forward_full_pp1(ids, meta, tap_ids=tids, q_chunk=4096)
        feats = torch.stack([taps[v] for v in tids], dim=1).unsqueeze(0)  # [1, S, num_taps, H]
        if device.type != "cuda":
            return feats.float(), final_h.unsqueeze(0).float()
        return feats, final_h.unsqueeze(0)

    head = stage.unembed_weight.detach()
    if device.type != "cuda":
        head = head.float()
    return _extract_fn, head, stage.embed_weight.detach(), stage.embed_norm.detach()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shipped-directory", type=Path, required=True, help="Inkling-2-Mini directory (config.json + mtp.safetensors)")
    ap.add_argument("--mtp-init", type=Path, default=None, help="Initial mtp.safetensors (defaults to shipped-directory/mtp.safetensors)")
    ap.add_argument("--fit-directory", type=Path, default=None, help="Optional healed Box 12 fit dir (fit-v945-bw-kkt) to align MTP against")
    ap.add_argument("--table-directory", type=Path, default=None, help="Optional trellis table dir (defaults to fit-directory)")
    ap.add_argument("--dense-file", type=Path, default=None, help="Optional healed dense block5/6 safetensors")
    ap.add_argument("--fit-tag", type=str, default="v945-bw-kkt")
    ap.add_argument("--pack-dir", type=str, default="", help="PackedWindows training source (comma-separated dirs[:repeats])")
    ap.add_argument("--eval-pack-dir", type=str, default="", help="Optional PackedWindows eval source (e.g. held-v1)")
    ap.add_argument("--seq-len", type=int, default=65536)
    ap.add_argument("--output-dir", type=Path, default=Path("mtp_out"))
    ap.add_argument("--draft-dist", choices=("none", "ddp", "fsdp2"), default="ddp")
    ap.add_argument("--optimizer", choices=("adamw", "muon_hybrid"), default="adamw", help="FP32-master AdamW (default) or hybrid Muon (2D dense attn/MLP) + AdamW")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--grad-accum-steps", type=int, default=1)
    ap.add_argument("--num-anchors", type=int, default=2048)
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_TOKENS)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--min-lr", type=float, default=1.0e-5)
    ap.add_argument("--muon-lr", type=float, default=1.5e-3)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--muon-ns-steps", type=int, default=5)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--kl-alpha", type=float, default=1.0)
    ap.add_argument("--reverse-kl-weight", type=float, default=0.0)
    ap.add_argument("--tv-alpha", type=float, default=0.0)
    ap.add_argument("--ce-alpha", type=float, default=0.0)
    ap.add_argument("--loss-decay-gamma", type=float, default=7.0)
    ap.add_argument("--l2-anchor", type=float, default=1.0e-4)
    ap.add_argument("--ema-decay", type=float, default=0.99)
    ap.add_argument("--attn-backend", choices=("auto", "sdpa", "flex"), default="auto")
    ap.add_argument("--activation-checkpointing", action="store_true")
    ap.add_argument("--cache-target-indices", action="store_true")
    ap.add_argument("--release-base-expert-weights", action="store_true")
    ap.add_argument("--bake-trellis-target", action="store_true", help="Decode frozen Box 12 trellis experts to BF16 once at startup (~53 GB VRAM, zero per-step unpack)")
    ap.add_argument("--flex-attn-bf16-qkv", action="store_true", default=True)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument(
        "--target-engine",
        choices=("standalone", "nemo"),
        default="standalone",
        help="Target model engine: zero-NeMo 'standalone' (~12.8 GB VRAM, default) or legacy 'nemo'",
    )
    ap.add_argument("--print-budget", action="store_true", help="Print exact FLOPs & memory budget JSON and exit")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    mtp_cfg = DSparkMTPConfig.from_model_config_json(args.shipped_directory / "config.json")

    if args.print_budget:
        budget = estimate_mtp_training_budget(
            mtp_cfg,
            seq_len=args.seq_len,
            num_anchors=args.num_anchors,
            chunk_size=args.chunk_size,
        )
        print(json.dumps(budget, indent=2))
        return 0

    if not args.pack_dir:
        raise ValueError("--pack-dir is required unless --print-budget is passed")

    # Initialize distributed if launched under torchrun.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        from datetime import timedelta

        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=60))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    torch.manual_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))

    from torch.utils.data import DataLoader, DistributedSampler

    from heal.windows import PackedWindows

    train_ds = PackedWindows(args.pack_dir, args.seq_len)
    train_sampler = DistributedSampler(train_ds, shuffle=True, seed=args.seed) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=lambda items: items[0],
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    eval_loader = None
    if args.eval_pack_dir:
        eval_ds = PackedWindows(args.eval_pack_dir, args.seq_len)
        eval_sampler = DistributedSampler(eval_ds, shuffle=False) if world_size > 1 else None
        eval_loader = DataLoader(
            eval_ds,
            batch_size=1,
            shuffle=False,
            sampler=eval_sampler,
            collate_fn=lambda items: items[0],
            num_workers=1,
        )

    if args.target_engine == "standalone":
        _extract_fn, usable_lm_head, embed_tokens, embed_norm_w = _load_frozen_standalone_target(
            args, device, mtp_cfg.target_layer_ids
        )
    else:
        target_model, usable_lm_head, embed_tokens, embed_norm_w = _load_frozen_nemo_target(args, device)
        extractor = Inkling2TargetFeatureExtractor(target_model, target_layer_ids=mtp_cfg.target_layer_ids)

        def _extract_fn(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            return extractor.extract(
                input_ids=batch["input_ids"],
                position_ids=batch.get("position_ids"),
                padding_mask=batch.get("padding_mask"),
            )

    # Keep FP32 master parameters (1.27 GB) so small LR updates (8e-5..8e-6) never round to zero in BF16!
    # Forward/backward uses CUDA BF16 autocast for tensor-core GEMMs/FlexAttn; export writes exact BF16.
    draft = Inkling2DSparkDraftModel(mtp_cfg, dtype=torch.float32)
    init_path = args.mtp_init or (args.shipped_directory / "mtp.safetensors")
    info = load_mtp_safetensors(draft, init_path, strict=True)
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info("Loaded MTP init (FP32 masters, optimizer=%s): %s", args.optimizer, info)
    draft = draft.to(device)
    wrapped_draft = wrap_draft_distributed(draft, args.draft_dist, device=device)

    train_cfg = MTPTrainConfig(
        max_steps=args.max_steps,
        grad_accum_steps=args.grad_accum_steps,
        num_anchors=args.num_anchors,
        chunk_size=args.chunk_size,
        optimizer=args.optimizer,
        lr=args.lr,
        min_lr=args.min_lr,
        muon_lr=args.muon_lr,
        muon_momentum=args.muon_momentum,
        muon_ns_steps=args.muon_ns_steps,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        kl_alpha=args.kl_alpha,
        reverse_kl_weight=args.reverse_kl_weight,
        tv_alpha=args.tv_alpha,
        ce_alpha=args.ce_alpha,
        loss_decay_gamma=args.loss_decay_gamma if args.loss_decay_gamma > 0 else None,
        l2_anchor=args.l2_anchor,
        ema_decay=args.ema_decay,
        attn_backend=args.attn_backend,
        activation_checkpointing=args.activation_checkpointing,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        seed=args.seed,
    )
    train_mtp_loop(
        draft_model=wrapped_draft,
        feature_extractor=_extract_fn,
        embed_tokens=embed_tokens,
        embed_norm_weight=embed_norm_w,
        lm_head_weight=usable_lm_head,
        train_loader=train_loader,
        eval_loader=eval_loader,
        train_cfg=train_cfg,
        output_dir=args.output_dir,
        device=device,
    )
    if dist.is_initialized():
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

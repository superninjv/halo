# SPDX-License-Identifier: FSL-1.1-ALv2
"""YAQA logit-KL curvature gathering and 32-row-split fractional bit allocation.

Implements exact unbiased Fisher / KL-Hessian sketching through Inkling 2 Mini's 48 visits
(prelude 0..5, 3x looped core 6..17, coda 18..23) using visit-level gradient checkpointing:

1. At each position t with uncut softcapped logits z_t and softmax probabilities p_t, draw
   u_t ~ N(0, I_V) inside a 2,048-token chunked head projection and form
       v_t = sqrt(p_t) * u_t - p_t * <sqrt(p_t), u_t>.
   Because E[v_t v_t^T] = diag(p_t) - p_t p_t^T = H_KL(z_t) exactly, backpropagating
   sum_t <v_t, z_cap(t)> through the 48 visits yields exact unbiased KL-Hessian sketches
   g_{t,v} at every layer visit — automatically capturing depth-mix, cross-pass message
   controllers, and 3x loop amplification without 1-hot rare-token variance spikes.

2. Saves compact per-visit scalar weights (`yaqa_tok_weights.safetensors`) for streaming
   YAQA input-Hessian accumulation H_I^(YAQA) = sum alpha_t x_t x_t^T, plus per-row Fisher
   curvature (`yaqa_row_fisher.safetensors`, 56 MB) for 32-row-aligned fractional bit splits
   (`allocate-tiles`) matching our locked gfx1200 wave32 / WMMA kernel tile size.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from cut import fast_bf16
from cut.score import read_documents
from cut.sensitivity import DISTORTION_FACTOR_PER_BIT
from cut.streamed import checkpoint_directory, load_model
from reference.config import L2_CLIP_NORM_EPSILON, ROUTER_WEIGHT_SUM_EPSILON, TextConfig
from reference.model import Model

# Chunk size for exact Fisher logit projection (256 x 200,058 x 4 B = 205 MB/tensor -> ~1.0 GB peak).
FISHER_LOGIT_CHUNK = 256
# Aligned row tile size matching our verified gfx1200 wave32 / WMMA kernel.
DEFAULT_TILE_ROWS = 32
# Floor on per-tile Fisher share to keep unseen/cold rows from collapsing to zero weight.
ROW_FISHER_FLOOR_FRAC = 0.05


@torch.no_grad()
def fisher_hidden_gradient(
    final_hidden: torch.Tensor,
    unembed_weight: torch.Tensor,
    softcap_value: float,
    generator: torch.Generator | None = None,
    probes: int = 1,
    chunk: int = FISHER_LOGIT_CHUNK,
) -> torch.Tensor:
    """Compute exact unbiased Gaussian-projected Fisher gradient g_h [T, D] fp32 w.r.t. final_hidden.

    For each probe k = 1..probes, draws u ~ N(0, I_V) and forms
        v = sqrt(p) * u - p * <sqrt(p), u>,
    whose covariance E[v v^T] = diag(p) - p p^T is the exact KL Hessian w.r.t. capped logits.
    Multiplies by sech^2(z / cap) and projects back through unembed_weight.
    Returns [probes, T, D] fp32 (scaled by 1/sqrt(probes) so sum_k g_k g_k^T is unbiased).
    """
    t, hidden = final_hidden.shape
    vocab = unembed_weight.shape[0]
    device = final_hidden.device
    head_f = unembed_weight.float()
    out = torch.empty((probes, t, hidden), dtype=torch.float32, device=device)
    inv_sqrt_k = 1.0 / math.sqrt(probes)

    for first in range(0, t, chunk):
        last = min(t, first + chunk)
        h_chunk = final_hidden[first:last].float()
        raw_logits = h_chunk @ head_f.T  # [c, V] fp32
        scaled = raw_logits / softcap_value
        th = torch.tanh(scaled)
        capped = softcap_value * th
        # Softmax probabilities p and softcap derivative d(capped)/d(raw) = 1 - tanh^2(raw/cap).
        probs = torch.softmax(capped, dim=-1)
        sqrt_p = torch.sqrt(probs)
        sech2 = 1.0 - th.square()

        for k in range(probes):
            u = torch.randn((last - first, vocab), device=device, dtype=torch.float32, generator=generator)
            su = sqrt_p * u
            v = su - probs * su.sum(dim=-1, keepdim=True)
            v.mul_(sech2).mul_(inv_sqrt_k)
            out[k, first:last] = v @ head_f
    return out


def situ_activation_and_grad(
    gate_up: torch.Tensor,
    grad_act: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    split_layout: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute softcapped SwiGLU activation a [..., I] and exact chain-rule gradient dL/d(gate_up) [..., 2I].

    When `split_layout=True` (UnpackedLayer / ResidentExperts forward order), `gate_up` has gate
    in `[..., :I]` and up in `[..., I:]`. When `False` (stored checkpoint order), gate/up alternate
    at even/odd indices. The returned `grad_gu` ALWAYS matches the input `gate_up` layout.
    """
    if split_layout:
        inter = gate_up.shape[-1] // 2
        g = gate_up[..., :inter].float()
        u = gate_up[..., inter:].float()
    else:
        g = gate_up[..., 0::2].float()
        u = gate_up[..., 1::2].float()
    sg = torch.sigmoid(g)
    tg = torch.tanh(g / gate_cap)
    tu = torch.tanh(u / up_cap)
    gate_term = gate_cap * tg * sg
    up_term = up_cap * tu
    act = gate_term * up_term

    ga = grad_act.float()
    # d(gate_cap * tanh(g/gate_cap) * sigmoid(g)) / dg = sech^2(g/gate_cap)*sg + gate_cap*tg*sg*(1-sg)
    d_gate = (1.0 - tg.square()) * sg + gate_term * (1.0 - sg)
    d_up = 1.0 - tu.square()

    grad_g = ga * up_term * d_gate
    grad_u = ga * gate_term * d_up
    if split_layout:
        grad_gu = torch.cat([grad_g, grad_u], dim=-1)
    else:
        grad_gu = torch.empty_like(gate_up, dtype=torch.float32)
        grad_gu[..., 0::2] = grad_g
        grad_gu[..., 1::2] = grad_u
    return act, grad_gu


def split_to_interleaved_rows(x: torch.Tensor) -> torch.Tensor:
    """Convert split `[..., 2I]` ([g0..g_{I-1}, u0..u_{I-1}]) to checkpoint interleaved `[g0, u0, ...]`."""
    inter = x.shape[-1] // 2
    return torch.stack([x[..., :inter], x[..., inter:]], dim=-1).reshape(*x.shape[:-1], 2 * inter)


# ----------------------------------------------------------------------------------------
# Pure-PyTorch differentiable visit forward (matches reference/model.py & fast_bf16.py)
# ----------------------------------------------------------------------------------------


def _rms_norm_diff(values: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    v = values.float()
    return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * weight.float()).to(torch.bfloat16)


def _depth_mix_diff(query: torch.Tensor, sources: list[torch.Tensor], hidden: int, eps: float) -> torch.Tensor:
    queries = query.view(-1, hidden).float()
    scale = hidden**-0.5
    normed_list = []
    score_list = []
    for src in sources:
        sf = src.float()
        n = sf * torch.rsqrt(sf.square().mean(-1, keepdim=True) + eps)
        normed_list.append(n)
        score_list.append((n @ queries.T) * scale)  # [T, Q]
    scores = torch.stack(score_list, dim=-1)  # [T, Q, S]
    weights = torch.softmax(scores, dim=-1)  # [T, Q, S]
    stacked = torch.stack(normed_list, dim=-2)  # [T, S, H]
    # Output: [Q, T, H]
    return torch.einsum("tqs,tsh->qth", weights, stacked)


def _short_conv_diff(inputs_bf16: torch.Tensor, w_2d: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Differentiable varlen causal short convolution matching short_conv_varlen."""
    x = inputs_bf16.float()
    taps = w_2d.shape[1]
    # tap (taps-1) is current position; lag k uses tap (taps - 1 - k).
    out = x * w_2d[:, taps - 1]
    for lag in range(1, taps):
        valid = (positions >= lag)[:, None]
        shifted = F.pad(x[:-lag], (0, 0, lag, 0)) if lag < x.shape[0] else torch.zeros_like(x)
        out = out + torch.where(valid, shifted, torch.zeros_like(shifted)) * w_2d[:, taps - 1 - lag]
    return ((out + x) * (1.0 / math.sqrt(taps + 1))).to(torch.bfloat16)


def _dynamic_conv_diff(
    inputs_bf16: torch.Tensor,
    tap_input_bf16: torch.Tensor,
    weight_proj_bf16: torch.Tensor,
    static_w: torch.Tensor,
    positions: torch.Tensor,
    heads: int,
) -> torch.Tensor:
    """Differentiable varlen causal dynamic convolution matching dynamic_conv_varlen."""
    t, channels = inputs_bf16.shape
    taps = static_w.shape[2]
    head_dim = channels // heads
    per_token = F.linear(tap_input_bf16, weight_proj_bf16).float().view(t, heads, taps)
    tap_w = static_w.unsqueeze(0) + per_token.unsqueeze(2)  # [T, H, D, taps]
    x = inputs_bf16.float().view(t, heads, head_dim)
    out = x * tap_w[:, :, :, 0]
    for lag in range(1, taps):
        valid = (positions >= lag)[:, None, None]
        shifted = F.pad(x[:-lag], (0, 0, 0, 0, lag, 0)) if lag < t else torch.zeros_like(x)
        out = out + torch.where(valid, shifted, torch.zeros_like(shifted)) * tap_w[:, :, :, lag]
    return (((out + x) * (1.0 / math.sqrt(2 * taps + 1))).reshape(t, channels)).to(torch.bfloat16)


def _rel_attention_diff(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_table: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    doc_lengths: list[int],
    window: int,
) -> torch.Tensor:
    """Exact differentiable relative-bias GQA with learned sink and sigmoid gate.

    Runs per document (short micro-batches T <= 2048 so [24, L, L] scores fit in <400 MB).
    """
    q_heads, kv_heads, head_dim = q.shape[1], k.shape[1], q.shape[2]
    group = q_heads // kv_heads
    inv_sqrt_d = head_dim**-0.5
    max_dist = bias_table.shape[2]
    out_parts = []
    offset = 0
    for length in doc_lengths:
        sl = slice(offset, offset + length)
        offset += length
        qd = q[sl].float().transpose(0, 1)  # [Hq, L, D]
        kd = k[sl].float().transpose(0, 1).repeat_interleave(group, dim=0)  # [Hq, L, D]
        vd = v[sl].float().transpose(0, 1).repeat_interleave(group, dim=0)  # [Hq, L, D]
        scores = torch.matmul(qd, kd.transpose(-1, -2)) * inv_sqrt_d  # [Hq, L, L]

        pos = torch.arange(length, device=q.device)
        dist = pos[:, None] - pos[None, :]  # [L, L]
        causal_ok = dist >= 0
        if window > 0:
            causal_ok = causal_ok & (dist < window)
        in_bias = causal_ok & (dist < max_dist)
        safe_dist = dist.clamp(0, max_dist - 1)
        # bias_table[sl]: [L, Hq, max_dist] -> [Hq, L, max_dist], gather along last dim.
        bt = bias_table[sl].float().transpose(0, 1)
        rel_b = bt.gather(2, safe_dist.unsqueeze(0).expand(q_heads, length, length))
        scores = scores + rel_b * in_bias.unsqueeze(0)
        scores = scores.masked_fill(~causal_ok.unsqueeze(0), float("-inf"))

        # Append learned attention sink logit (value = 0) before softmax.
        sink_col = sinks[sl].float().transpose(0, 1).unsqueeze(-1)  # [Hq, L, 1]
        full_scores = torch.cat([scores, sink_col], dim=-1)
        probs = torch.softmax(full_scores, dim=-1)[..., :-1].to(torch.bfloat16).float()
        attended = torch.matmul(probs, vd).transpose(0, 1).reshape(length, q_heads * head_dim)
        gated = (attended * torch.sigmoid(gate[sl].float())).to(torch.bfloat16)
        out_parts.append(gated)
    return torch.cat(out_parts, dim=0)


class _YaqaBackwardCapture(torch.autograd.Function):
    """Identity in forward; invokes `callback(grad_out)` during backward recomputation."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, callback):
        ctx.callback = callback
        return tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.callback is not None:
            ctx.callback(grad_output.detach())
        return grad_output, None


def run_visit_diff(
    model: Model,
    fast_w: fast_bf16.FastWeights,
    layer: int,
    hidden: torch.Tensor,
    blocks: list[torch.Tensor],
    messages: torch.Tensor | None,
    positions: torch.Tensor,
    tau: torch.Tensor,
    doc_lengths: list[int],
    on_expert_grad=None,
    on_attn_grad=None,
) -> tuple[torch.Tensor, bool]:
    """Differentiable version of fast_bf16.run_visit for exact visit-checkpointed YAQA backward.

    If `on_expert_grad` is provided, called during backward with
    `(grad_expert_out [T, H], mlp_normed [T, H], chosen [T, topk], routing_weights [T, topk])`.
    If `on_attn_grad` is provided, called during backward with `(grad_attn_out [T, H],)`.
    """
    config = model.config
    weights = model.weights
    prefix = f"layers.{layer}."
    sliding = config.is_sliding(layer)
    eps = config.rms_norm_epsilon

    if layer == 0:
        mixed = [hidden.float()] * 3
    else:
        dm = _depth_mix_diff(weights[f"attn_res.attn_queries.{layer - 1}"], blocks + [hidden], config.hidden_size, eps)
        mixed = [dm[0], dm[0], dm[0]] if sliding else [dm[0], dm[1], dm[2]]

    if messages is not None:
        new_mixed = []
        for which, m_in, msg in zip(("attn", "k", "v"), mixed, messages[:3]):
            ctrl = f"{prefix}controllers.{which}."
            m_n = m_in * torch.rsqrt(m_in.square().mean(-1, keepdim=True) + eps)
            g_n = msg.float() * torch.rsqrt(msg.float().square().mean(-1, keepdim=True) + eps)
            both = torch.cat([m_n, g_n], dim=-1).to(torch.bfloat16)
            low_rank = F.linear(both, fast_w.bf16[ctrl + "down_weight"]).float()
            forget = torch.tanh(F.linear(low_rank, weights[ctrl + "forget_weight"]))
            gain = torch.tanh(F.linear(low_rank, weights[ctrl + "gain_weight"]))
            new_mixed.append((1.0 - forget) * m_in + gain * msg.float())
        mixed = new_mixed

    if not sliding:
        normed = [_rms_norm_diff(m_in, weights[prefix + f"{w}_input_norm.weight"], eps) for w, m_in in zip("qkv", mixed)]
    elif messages is None:
        n0 = _rms_norm_diff(mixed[0], weights[prefix + "attn_norm.weight"], eps)
        normed = [n0, n0, n0]
    else:
        normed = [_rms_norm_diff(m_in, weights[prefix + "attn_norm.weight"], eps) for m_in in mixed]

    ap = f"{prefix}attn."
    t = hidden.shape[0]
    q_heads, kv_heads, head_dim = config.query_heads, config.key_value_heads, config.head_size

    q = F.linear(normed[0], fast_w.bf16[ap + "wq_du.weight"]).float().view(t, q_heads, head_dim)
    q = fast_bf16.l2_clip_fp32(q * weights[ap + "q_l2_clip.scale"], config.query_key_clip)
    if not sliding:
        q = q * tau[:, None, None]
    q = q.to(torch.bfloat16)

    k_raw = F.linear(normed[1], fast_w.bf16[ap + "wk_dv.weight"])
    v_raw = F.linear(normed[2], fast_w.bf16[ap + "wv_dv.weight"])
    if sliding:
        k_conv = _short_conv_diff(k_raw, fast_w.sconv_2d[ap + "k_sconv.weight"], positions)
        v_conv = _short_conv_diff(v_raw, fast_w.sconv_2d[ap + "v_sconv.weight"], positions)
    else:
        k_conv = _dynamic_conv_diff(k_raw, normed[1], fast_w.bf16[ap + "k_sconv.weight_proj"], fast_w.dconv_static[ap + "k_sconv.static_w"], positions, kv_heads)
        v_conv = _dynamic_conv_diff(v_raw, normed[2], fast_w.bf16[ap + "v_sconv.weight_proj"], fast_w.dconv_static[ap + "v_sconv.static_w"], positions, kv_heads)
    k = fast_bf16.l2_clip_fp32(k_conv.float().view(t, kv_heads, head_dim), config.query_key_clip).to(torch.bfloat16)
    v_f = v_conv.float().view(t, kv_heads, head_dim)
    v = (v_f * torch.rsqrt(v_f.square().mean(-1, keepdim=True) + eps)).to(torch.bfloat16)

    rel_states = F.linear(normed[0], fast_w.bf16[ap + "wr_du.weight"]).float().view(t, q_heads, -1)
    rel_states = fast_bf16.l2_clip_fp32(rel_states * weights[ap + "rel_l2_clip.scale"], config.relative_clip)
    if not sliding:
        rel_states = rel_states * tau[:, None, None]
    bias_table = rel_states.to(torch.bfloat16) @ fast_w.bf16[ap + "rel_logits_proj.proj"]
    sinks = F.linear(normed[0], fast_w.bf16[ap + "attn_sink_proj.weight"])
    gate = F.linear(normed[0], fast_w.bf16[ap + "gate_attn.weight"])

    window = config.sliding_window if sliding else 0
    gated = _rel_attention_diff(q, k, v, bias_table, gate, sinks, doc_lengths, window)
    attended = F.linear(gated, fast_w.bf16[ap + "wo_ud.weight"])
    if on_attn_grad is not None:
        attended = _YaqaBackwardCapture.apply(attended, on_attn_grad)
    attended = _short_conv_diff(attended, fast_w.sconv_2d[prefix + "attn_sconv.weight"], positions)

    is_boundary = config.is_block_boundary(layer)
    next_blocks = blocks + [hidden] if is_boundary else blocks
    residual = attended.float() if is_boundary else hidden.float() + attended.float()

    mlp_input = _depth_mix_diff(weights[f"attn_res.mlp_queries.{layer}"], next_blocks + [residual], config.hidden_size, eps)[0]
    if messages is not None:
        ctrl = f"{prefix}controllers.mlp."
        m_n = mlp_input * torch.rsqrt(mlp_input.square().mean(-1, keepdim=True) + eps)
        g_n = messages[3].float() * torch.rsqrt(messages[3].float().square().mean(-1, keepdim=True) + eps)
        both = torch.cat([m_n, g_n], dim=-1).to(torch.bfloat16)
        low_rank = F.linear(both, fast_w.bf16[ctrl + "down_weight"]).float()
        forget = torch.tanh(F.linear(low_rank, weights[ctrl + "forget_weight"]))
        gain = torch.tanh(F.linear(low_rank, weights[ctrl + "gain_weight"]))
        mlp_input = (1.0 - forget) * mlp_input + gain * messages[3].float()
    mlp_normed = _rms_norm_diff(mlp_input, weights[prefix + "mlp_norm.weight"], eps)

    # Differentiable MoE routing & active experts (exact fp32 router, bf16 expert GEMMs).
    gp = f"{prefix}mlp.gate."
    scores = torch.sigmoid(F.linear(mlp_normed.float(), weights[gp + "weight"]))
    chosen = torch.topk(scores + weights[gp + "bias"], config.experts_per_token, dim=-1).indices
    rw = scores.gather(1, chosen)
    rw = (rw / (rw.sum(-1, keepdim=True) + ROUTER_WEIGHT_SUM_EPSILON)) * config.route_scale

    expert_layer = model.expert_layers[layer]
    w_gu = expert_layer.gate_up  # [E, 2I, D] bf16/fp32
    w_dn = expert_layer.down     # [E, D, I] bf16/fp32
    expert_out = torch.zeros((t, config.hidden_size), dtype=torch.float32, device=hidden.device)
    flat_chosen = chosen.reshape(-1)
    flat_tok = torch.arange(t, device=hidden.device).repeat_interleave(config.experts_per_token)
    flat_rw = rw.reshape(-1)
    perm = torch.argsort(flat_chosen, stable=True)
    counts = torch.bincount(flat_chosen, minlength=config.experts).tolist()
    sorted_tok = flat_tok[perm]
    sorted_rw = flat_rw[perm]

    inter = config.expert_intermediate_size
    cur = 0
    for e_idx, cnt in enumerate(counts):
        if cnt == 0:
            continue
        tok_e = sorted_tok[cur : cur + cnt]
        rw_e = sorted_rw[cur : cur + cnt]
        cur += cnt
        x_e = mlp_normed[tok_e]
        gu_e = F.linear(x_e, w_gu[e_idx])
        # ResidentExperts / UnpackedLayer store gate_up in split layout: [:I] gate, [I:] up.
        g_e = gu_e[:, :inter].float()
        u_e = gu_e[:, inter:].float()
        act_e = (config.gate_cap * torch.tanh(g_e / config.gate_cap) * torch.sigmoid(g_e) * (config.up_cap * torch.tanh(u_e / config.up_cap))).to(torch.bfloat16)
        dn_e = F.linear(act_e, w_dn[e_idx]).float() * rw_e[:, None]
        expert_out.index_add_(0, tok_e, dn_e)

    expert_out_bf16 = expert_out.to(torch.bfloat16)
    if on_expert_grad is not None:
        mlp_det = mlp_normed.detach()
        ch_det = chosen.detach()
        rw_det = rw.detach()
        expert_out_bf16 = _YaqaBackwardCapture.apply(
            expert_out_bf16,
            lambda grad_out, m=mlp_det, c=ch_det, r=rw_det: on_expert_grad(grad_out, m, c, r),
        )
    expert_out_bf16 = _short_conv_diff(expert_out_bf16, fast_w.sconv_2d[prefix + "mlp_sconv.weight"], positions)
    return (residual + expert_out_bf16.float()).to(torch.bfloat16), is_boundary


# ----------------------------------------------------------------------------------------
# Full YAQA curvature gatherer (resident BF16 + visit checkpointing)
# ----------------------------------------------------------------------------------------


def gather_yaqa_curvature(
    directory: Path,
    documents: list[list[int]],
    out_directory: Path,
    micro_batch_tokens: int = 2048,
    probes: int = 1,
    seed: int = 20261124,
) -> dict:
    """Gather exact YAQA Fisher curvature across all 48 visits of the uncut resident BF16 model.

    Outputs inside `out_directory`:
      - `yaqa_row_fisher.safetensors`:
          `gate_up_row_fisher` [L, E, 2I] fp64, `down_row_fisher` [L, E, D] fp64,
          `visit_mlp_fisher` [48] fp64, `visit_attn_fisher` [48] fp64,
          `expert_tokens` [L, E] fp64
      - `yaqa_tok_weights.safetensors`:
          `down_sqrt_alpha` [48, N_tok] fp16, `gate_up_sqrt_alpha` [48, N_tok, topk] fp16,
          `attn_sqrt_alpha` [48, N_tok] fp16, `final_sqrt_alpha` [N_tok] fp16
    """
    out_directory.mkdir(parents=True, exist_ok=True)
    model = load_model(directory, resident=True)
    fast_w = fast_bf16.FastWeights(model)
    config = model.config
    device = model.device
    num_layers = config.num_layers
    num_experts = config.experts
    hidden = config.hidden_size
    inter = config.expert_intermediate_size
    topk = config.experts_per_token
    num_visits = len(model.visits)

    # Keep unembed weight on card; resident BF16 (~50.4 GB) + unembed (0.92 GB) leaves ~12 GB on CMP 170HX.
    unembed_bf16 = model.host_unembedding.to(device=device, dtype=torch.bfloat16).contiguous()

    # Slice long documents into micro-batches of <= micro_batch_tokens (preserving whole chunks <= micro_batch_tokens).
    chunks: list[list[int]] = []
    for doc in documents:
        for start in range(0, len(doc), micro_batch_tokens):
            piece = doc[start : start + micro_batch_tokens]
            if len(piece) >= 32:
                chunks.append(piece)

    micro_batches: list[list[list[int]]] = [[]]
    mb_tok = 0
    for ch in chunks:
        if micro_batches[-1] and mb_tok + len(ch) > micro_batch_tokens:
            micro_batches.append([])
            mb_tok = 0
        micro_batches[-1].append(ch)
        mb_tok += len(ch)

    total_tokens = sum(len(ch) for ch in chunks)
    row_fisher_gu = torch.zeros((num_layers, num_experts, 2 * inter), dtype=torch.float64, device="cpu")
    row_fisher_dn = torch.zeros((num_layers, num_experts, hidden), dtype=torch.float64, device="cpu")
    visit_mlp_fisher = torch.zeros(num_visits, dtype=torch.float64, device="cpu")
    visit_attn_fisher = torch.zeros(num_visits, dtype=torch.float64, device="cpu")
    expert_tokens = torch.zeros((num_layers, num_experts), dtype=torch.float64, device="cpu")

    # Use bfloat16 (same 2 B/elem as fp16, full fp32 exponent range -> zero underflow on low-entropy tokens).
    down_sqrt_alpha = torch.zeros((num_visits, total_tokens), dtype=torch.bfloat16, device="cpu")
    gu_sqrt_alpha = torch.zeros((num_visits, total_tokens, topk), dtype=torch.bfloat16, device="cpu")
    chosen_experts = torch.zeros((num_visits, total_tokens, topk), dtype=torch.int16, device="cpu")
    attn_sqrt_alpha = torch.zeros((num_visits, total_tokens), dtype=torch.bfloat16, device="cpu")
    final_sqrt_alpha = torch.zeros(total_tokens, dtype=torch.bfloat16, device="cpu")

    gen = torch.Generator(device=device).manual_seed(seed)
    started = time.time()
    tok_cursor = 0

    for mb_idx, mb_docs in enumerate(micro_batches):
        lengths = [len(d) for d in mb_docs]
        t = sum(lengths)
        pos = torch.cat([torch.arange(L, dtype=torch.int32) for L in lengths]).to(device)
        ratio = ((pos + 1).float() / config.log_scaling_floor).clamp(min=1.0)
        tau = (1.0 + config.log_scaling_alpha * torch.log(ratio)).to(torch.float32)
        flat_ids = torch.tensor([tok for d in mb_docs for tok in d], dtype=torch.long)

        table = model.weights["embed.weight"]
        rows = table[flat_ids.to(table.device)].to(device)
        # Detach embedding output with requires_grad=True so autograd builds the visit graph cleanly.
        h0 = _rms_norm_diff(rows, model.weights["embed_norm.weight"], config.rms_norm_epsilon).detach().requires_grad_(True)

        # Accumulators for this micro-batch across probes (summed over probes).
        mb_dn_alpha = torch.zeros((num_visits, t), dtype=torch.float32, device=device)
        mb_gu_alpha = torch.zeros((num_visits, t, topk), dtype=torch.float32, device=device)
        mb_chosen = torch.zeros((num_visits, t, topk), dtype=torch.int16, device="cpu")
        mb_attn_alpha = torch.zeros((num_visits, t), dtype=torch.float32, device=device)

        def make_visit_fn(visit_idx: int, layer_idx: int, has_msg: bool, is_capture_active: list[bool]):
            def _fn(h_in, *args):
                n_blk = len(args) - (1 if has_msg else 0)
                blk_list = list(args[:n_blk])
                msg = args[n_blk] if has_msg else None

                def on_attn_grad(grad_attn: torch.Tensor):
                    if not is_capture_active[0]:
                        return
                    with torch.no_grad():
                        g2 = grad_attn.float().square().mean(-1)  # [T]
                        mb_attn_alpha[visit_idx].add_(g2)
                        visit_attn_fisher[visit_idx] += g2.double().sum().cpu()

                def on_expert_grad(grad_out: torch.Tensor, mlp_normed: torch.Tensor, chosen: torch.Tensor, rw: torch.Tensor):
                    if not is_capture_active[0]:
                        return
                    with torch.no_grad():
                        g_out = grad_out.float()  # [T, D]
                        g_out_sq_mean = g_out.square().mean(-1)  # [T]
                        mb_dn_alpha[visit_idx].add_(g_out_sq_mean)
                        visit_mlp_fisher[visit_idx] += g_out_sq_mean.double().sum().cpu()

                        el = model.expert_layers[layer_idx]
                        w_gu = el.gate_up
                        w_dn = el.down
                        flat_ch = chosen.reshape(-1)
                        flat_tok = torch.arange(t, device=device).repeat_interleave(topk)
                        flat_slot = torch.arange(topk, device=device).repeat(t)
                        flat_rw = rw.reshape(-1)
                        perm = torch.argsort(flat_ch, stable=True)
                        counts = torch.bincount(flat_ch, minlength=num_experts).tolist()
                        s_tok = flat_tok[perm]
                        s_slot = flat_slot[perm]
                        s_rw = flat_rw[perm]

                        cur = 0
                        gu_rf_layer = torch.zeros((num_experts, 2 * inter), dtype=torch.float64, device=device)
                        dn_rf_layer = torch.zeros((num_experts, hidden), dtype=torch.float64, device=device)
                        tok_cnt_layer = torch.zeros(num_experts, dtype=torch.float64, device=device)
                        for e_idx, cnt in enumerate(counts):
                            if cnt == 0:
                                continue
                            tok_e = s_tok[cur : cur + cnt]
                            slot_e = s_slot[cur : cur + cnt]
                            rw_e = s_rw[cur : cur + cnt]
                            cur += cnt
                            x_e = mlp_normed[tok_e]  # [cnt, D] bf16
                            gu_e = F.linear(x_e, w_gu[e_idx])
                            g_scaled = g_out[tok_e] * rw_e[:, None]  # [cnt, D]
                            # Chain rule back into activated hidden a_e and pre-activation gate-up u_e (split layout).
                            g_a = F.linear(g_scaled.to(w_dn.dtype), w_dn[e_idx].T).float()  # [cnt, I]
                            act_e, g_gu_split = situ_activation_and_grad(
                                gu_e, g_a, config.gate_cap, config.up_cap, split_layout=True
                            )
                            # Interleave gate-up row Fisher into checkpoint stored order [g0, u0, ...] so
                            # 32-row tiles in allocate_row_split match cut/fit.py's packed row order 1-to-1!
                            g_gu_inter = split_to_interleaved_rows(g_gu_split)

                            a_norm2 = act_e.square().sum(-1, keepdim=True)  # [cnt, 1]
                            x_norm2 = x_e.float().square().sum(-1, keepdim=True)  # [cnt, 1]
                            dn_rf_layer[e_idx] = (g_scaled.square() * a_norm2).double().sum(0)
                            gu_rf_layer[e_idx] = (g_gu_inter.square() * x_norm2).double().sum(0)
                            tok_cnt_layer[e_idx] = cnt

                            # Per-token gate-up scalar Fisher weight ||g_gu||^2 / (2I) (already includes w_e^2!)
                            gu_alpha_e = g_gu_split.square().mean(-1)
                            mb_gu_alpha[visit_idx, tok_e, slot_e] += gu_alpha_e

                        row_fisher_dn[layer_idx].add_(dn_rf_layer.cpu())
                        row_fisher_gu[layer_idx].add_(gu_rf_layer.cpu())
                        if active_probe_idx[0] == 0:
                            expert_tokens[layer_idx].add_(tok_cnt_layer.cpu())
                            mb_chosen[visit_idx].copy_(chosen.to(torch.int16).cpu())

                new_h, _ = run_visit_diff(
                    model,
                    fast_w,
                    layer_idx,
                    h_in,
                    blk_list,
                    msg,
                    pos,
                    tau,
                    lengths,
                    on_expert_grad=on_expert_grad,
                    on_attn_grad=on_attn_grad,
                )
                return new_h

            return _fn

        # Run checkpointed forward across all 48 visits.
        capture_active = [False]
        active_probe_idx = [0]
        hidden_cur = h0
        blocks: list[torch.Tensor] = []
        before_loop = None
        previous_pass = None

        for v_idx, (layer_idx, loop_pass) in enumerate(model.visits):
            if layer_idx == config.loop_start:
                if loop_pass == 0:
                    before_loop = (hidden_cur, list(blocks))
                else:
                    prev_b = blocks[len(before_loop[1]) + 1 :]
                    previous_pass = (prev_b, hidden_cur)
                hidden_cur = before_loop[0]
                blocks = list(before_loop[1])
            if layer_idx == config.loop_end:
                previous_pass = None

            msg = None
            if config.is_loop_layer(layer_idx) and loop_pass > 0:
                q_and_m = model.weights["middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))[layer_idx - config.loop_start]
                k_and_v = model.weights["middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))[layer_idx - config.loop_start]
                queries = torch.stack([q_and_m[0], k_and_v[0], k_and_v[1], q_and_m[1]])
                msg = _depth_mix_diff(queries, previous_pass[0] + [previous_pass[1]], hidden, config.rms_norm_epsilon)

            fn = make_visit_fn(v_idx, layer_idx, msg is not None, capture_active)
            in_hidden = hidden_cur
            cp_args = (in_hidden, *blocks, msg) if msg is not None else (in_hidden, *blocks)
            hidden_cur = grad_checkpoint(fn, *cp_args, use_reentrant=False)
            if config.is_block_boundary(layer_idx):
                blocks = blocks + [in_hidden]

        final_mixed = _depth_mix_diff(
            model.weights["attn_res.output_query"], blocks + [hidden_cur], hidden, config.rms_norm_epsilon
        )[0]
        final_out = _rms_norm_diff(final_mixed, model.weights["norm.weight"], config.rms_norm_epsilon)

        # Exact Gaussian-projected Fisher gradient at final_out.
        g_finals = fisher_hidden_gradient(final_out.detach(), unembed_bf16, config.final_logit_cap, generator=gen, probes=probes)
        final_sqrt_alpha[tok_cursor : tok_cursor + t] = g_finals.square().mean(-1).sum(0).sqrt().to(torch.bfloat16).cpu()

        capture_active[0] = True
        for p_idx in range(probes):
            active_probe_idx[0] = p_idx
            retain = p_idx + 1 < probes
            torch.autograd.backward(final_out, g_finals[p_idx].to(final_out.dtype), retain_graph=retain)
        capture_active[0] = False

        down_sqrt_alpha[:, tok_cursor : tok_cursor + t] = mb_dn_alpha.sqrt().to(torch.bfloat16).cpu()
        gu_sqrt_alpha[:, tok_cursor : tok_cursor + t] = mb_gu_alpha.sqrt().to(torch.bfloat16).cpu()
        chosen_experts[:, tok_cursor : tok_cursor + t] = mb_chosen
        attn_sqrt_alpha[:, tok_cursor : tok_cursor + t] = mb_attn_alpha.sqrt().to(torch.bfloat16).cpu()
        tok_cursor += t

        del h0, hidden_cur, blocks, before_loop, previous_pass, final_mixed, final_out, g_finals
        del mb_dn_alpha, mb_gu_alpha, mb_chosen, mb_attn_alpha
        if (mb_idx + 1) % 8 == 0 or mb_idx + 1 == len(micro_batches):
            elapsed = time.time() - started
            print(
                f"YAQA mb {mb_idx + 1}/{len(micro_batches)} ({tok_cursor}/{total_tokens} tok), "
                f"{elapsed:.0f} s ({tok_cursor / max(elapsed, 1e-6):.0f} tok/s), "
                f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )

    save_file(
        {
            "gate_up_row_fisher": row_fisher_gu,
            "down_row_fisher": row_fisher_dn,
            "visit_mlp_fisher": visit_mlp_fisher,
            "visit_attn_fisher": visit_attn_fisher,
            "expert_tokens": expert_tokens,
        },
        out_directory / "yaqa_row_fisher.safetensors",
    )
    save_file(
        {
            "down_sqrt_alpha": down_sqrt_alpha,
            "gate_up_sqrt_alpha": gu_sqrt_alpha,
            "chosen_experts": chosen_experts,
            "attn_sqrt_alpha": attn_sqrt_alpha,
            "final_sqrt_alpha": final_sqrt_alpha,
        },
        out_directory / "yaqa_tok_weights.safetensors",
    )
    # Also save exact chunked ids so streaming YAQA moment gathering replays identical token positions.
    (out_directory / "yaqa_chunks.ids").write_text("\n".join(" ".join(map(str, ch)) for ch in chunks) + "\n")
    summary = {
        "tokens": total_tokens,
        "micro_batches": len(micro_batches),
        "probes": probes,
        "seconds": round(time.time() - started, 1),
        "visit_mlp_fisher": [round(x, 4) for x in visit_mlp_fisher.tolist()],
        "visit_attn_fisher": [round(x, 4) for x in visit_attn_fisher.tolist()],
    }
    (out_directory / "yaqa_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ----------------------------------------------------------------------------------------
# 32-row-split fractional bit allocator driven by YAQA row Fisher + real-stack sensitivity
# ----------------------------------------------------------------------------------------


def allocate_row_split(
    sens_path: Path,
    yaqa_fisher_path: Path,
    target_expert_gb: float,
    out_path: Path,
    tile_rows: int = DEFAULT_TILE_ROWS,
    least: int = 2,
    most: int = 5,
    min_dkl: float = 1e-4,
    use_raw_only: bool = True,
    row_power: float = 1.0,
    expert_source: str = "hybrid",
) -> dict:
    """Greedy convex water-filling over ALL 32-row tiles (6,144 experts x 72 tiles = 442,368 tiles).

    Combines macro layer-part real-stack sensitivity (`delta_kl_raw` / `delta_kl_3_to_2`) with
    YAQA per-row Fisher curvature (`gate_up_row_fisher`, `down_row_fisher`) summed per 32-row tile.
    Setting `row_power < 1.0` (e.g. 0.7) shrinks noisy per-row Fisher variation toward expert mean.
    """
    sens_data = json.loads(sens_path.read_text())
    fisher = load_file(yaqa_fisher_path)
    rf_gu = fisher["gate_up_row_fisher"].double()  # [L, E, 2I]
    rf_dn = fisher["down_row_fisher"].double()     # [L, E, D]
    num_layers, num_experts, rows_gu = rf_gu.shape
    rows_dn = rf_dn.shape[2]
    cols_gu = rows_dn  # hidden_size = 2304
    cols_dn = rows_gu // 2  # inter_size = 1152
    assert rows_gu % tile_rows == 0 and rows_dn % tile_rows == 0
    tiles_gu = rows_gu // tile_rows
    tiles_dn = rows_dn // tile_rows

    # Build flat arrays of tile scores, step byte costs, and gammas for fast heap water-filling.
    tile_scores = []
    tile_step_bytes = []
    tile_gammas = []
    tile_meta = []  # (layer, part, expert, tile_idx)

    for layer in range(num_layers):
        for part, rf_tensor, n_tiles, cols in (
            ("gate-up", rf_gu[layer], tiles_gu, cols_gu),
            ("down", rf_dn[layer], tiles_dn, cols_dn),
        ):
            key = f"layer{layer}.{part}"
            entry = sens_data["parts"][key]
            dkl = float(entry["delta_kl_raw"] if use_raw_only and "delta_kl_raw" in entry else entry["delta_kl_3_to_2"])
            dkl = max(min_dkl, dkl)
            gamma = DISTORTION_FACTOR_PER_BIT
            if "db_3b" in entry and "db_2b" in entry:
                gamma = max(3.5, min(4.5, 10.0 ** ((entry["db_3b"] - entry["db_2b"]) / 10.0)))
            layer_score = dkl / (gamma**-2 - gamma**-3)

            # Sum Fisher curvature over each 32-row tile: [E, n_tiles].
            t_curv = rf_tensor.view(num_experts, n_tiles, tile_rows).sum(-1)
            # Shrinkage + floor so rare tiles never get starved below ROW_FISHER_FLOOR_FRAC of expert mean.
            exp_mean = t_curv.mean(-1, keepdim=True)
            global_floor = t_curv[t_curv > 0].min().item() if (t_curv > 0).any() else 1.0
            exp_mean = torch.where(exp_mean > 0, exp_mean, torch.full_like(exp_mean, global_floor))
            t_curv = torch.maximum(t_curv, exp_mean * ROW_FISHER_FLOOR_FRAC)
            if row_power != 1.0:
                t_curv = t_curv.pow(row_power)

            # In "hybrid" mode, match expert totals to 1.43M eval-v1 expert_delta_cost while letting
            # YAQA row Fisher split within each expert. In "yaqa" mode, use pure YAQA Fisher across
            # BOTH experts and tiles within each layer-part.
            if expert_source == "hybrid" and "expert_delta_cost" in entry:
                e_cost = torch.tensor(entry["expert_delta_cost"], dtype=torch.float64)
                e_floor = e_cost[e_cost > 0].min().item() if (e_cost > 0).any() else 1.0
                e_cost = torch.where(e_cost > 0, e_cost, torch.full_like(e_cost, e_floor))
                within = t_curv / t_curv.sum(-1, keepdim=True)
                t_curv = within * e_cost[:, None]

            shares = t_curv / t_curv.sum()
            step_bytes = (tile_rows * cols) / 8.0
            for e in range(num_experts):
                for ti in range(n_tiles):
                    tile_scores.append(layer_score * float(shares[e, ti]))
                    tile_step_bytes.append(step_bytes)
                    tile_gammas.append(gamma)
                    tile_meta.append((layer, part, e, ti))

    n_all = len(tile_scores)
    bits = [least] * n_all
    # Overhead: 1 byte/row start_state + 1 byte/tile metadata.
    overhead_bytes = num_layers * num_experts * (rows_gu + rows_dn + tiles_gu + tiles_dn)
    used_bytes = overhead_bytes + sum(sb * least for sb in tile_step_bytes)
    budget_bytes = target_expert_gb * 1e9
    if used_bytes > budget_bytes:
        raise SystemExit(f"minimum {least}-bit size ({used_bytes / 1e9:.3f} GB) exceeds target {target_expert_gb} GB")

    # Exact 2-class integer knapsack: gate-up upgrades cost 2*unit (9216 B), down upgrades cost 1*unit (4608 B).
    # Because marginal gains within each tile are strictly diminishing (gamma > 1), sorting each cost class
    # by descending marginal gain and maximizing prefix_gu[k] + prefix_dn[rem - 2*k] is globally exact!
    gu_step_bytes = (tile_rows * cols_gu) / 8.0
    dn_step_bytes = (tile_rows * cols_dn) / 8.0
    assert abs(gu_step_bytes - 2.0 * dn_step_bytes) < 1e-6, "expected 2:1 gate-up:down tile byte ratio"
    rem_units = int((budget_bytes - used_bytes) // dn_step_bytes)

    gu_upgrades: list[tuple[float, int]] = []
    dn_upgrades: list[tuple[float, int]] = []
    for idx in range(n_all):
        g = tile_gammas[idx]
        s = tile_scores[idx]
        is_gu = tile_meta[idx][1] == "gate-up"
        target_list = gu_upgrades if is_gu else dn_upgrades
        for b in range(least, most):
            gain = s * (g ** -b) * (1.0 - 1.0 / g)
            target_list.append((gain, idx))
    gu_upgrades.sort(key=lambda x: x[0], reverse=True)
    dn_upgrades.sort(key=lambda x: x[0], reverse=True)

    # Prefix sums of gains for each class.
    pref_gu = [0.0] * (len(gu_upgrades) + 1)
    for i, (g_val, _) in enumerate(gu_upgrades):
        pref_gu[i + 1] = pref_gu[i] + g_val
    pref_dn = [0.0] * (len(dn_upgrades) + 1)
    for i, (g_val, _) in enumerate(dn_upgrades):
        pref_dn[i + 1] = pref_dn[i] + g_val

    max_k_gu = min(len(gu_upgrades), rem_units // 2)
    best_gain = -1.0
    best_k_gu = 0
    best_k_dn = 0
    for k_gu in range(max_k_gu + 1):
        k_dn = min(len(dn_upgrades), rem_units - 2 * k_gu)
        tot_g = pref_gu[k_gu] + pref_dn[k_dn]
        if tot_g > best_gain:
            best_gain = tot_g
            best_k_gu = k_gu
            best_k_dn = k_dn

    for _, idx in gu_upgrades[:best_k_gu]:
        bits[idx] += 1
    for _, idx in dn_upgrades[:best_k_dn]:
        bits[idx] += 1
    used_bytes += best_k_gu * gu_step_bytes + best_k_dn * dn_step_bytes

    tiles_dict: dict[str, list[list[int]]] = {}
    experts_mean: dict[str, list[float]] = {}
    for layer in range(num_layers):
        tiles_dict[f"layer{layer}.gate-up"] = [[0] * tiles_gu for _ in range(num_experts)]
        tiles_dict[f"layer{layer}.down"] = [[0] * tiles_dn for _ in range(num_experts)]
    for (layer, part, e, ti), b in zip(tile_meta, bits):
        tiles_dict[f"layer{layer}.{part}"][e][ti] = b
    for k, mat in tiles_dict.items():
        experts_mean[k] = [round(sum(row) / len(row), 4) for row in mat]

    total_params = sum(sb * 8.0 for sb in tile_step_bytes)
    mean_bpw = sum(sb * 8.0 * b for sb, b in zip(tile_step_bytes, bits)) / total_params
    pred_kl = sum(s * (g ** -b) for s, g, b in zip(tile_scores, tile_gammas, bits))
    out_obj = {
        "target_expert_gb": target_expert_gb,
        "allocated_expert_gb": round(used_bytes / 1e9, 4),
        "mean_expert_bpw": round(mean_bpw, 4),
        "predicted_kl_sum": round(pred_kl, 6),
        "tile_rows": tile_rows,
        "least": least,
        "most": most,
        "experts": experts_mean,
        "tiles": tiles_dict,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj) + "\n")
    print(
        f"Row-split allocated {used_bytes / 1e9:.4f} GB experts (mean {mean_bpw:.3f} bpw, "
        f"tile_rows={tile_rows}, pred_kl={pred_kl:.5f}) -> {out_path}"
    )
    return out_obj


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gather", help="gather YAQA Fisher logit-KL curvature over calibration ids")
    g.add_argument("--ids", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--max-tokens", type=int, default=262_144)
    g.add_argument("--micro-batch", type=int, default=2048)
    g.add_argument("--probes", type=int, default=1)
    g.add_argument("--seed", type=int, default=20261124)

    a = sub.add_parser("allocate-tiles", help="solve 32-row-split fractional bit allocation from YAQA + sensitivity")
    a.add_argument("--sensitivity", type=Path, required=True)
    a.add_argument("--yaqa-fisher", type=Path, required=True)
    a.add_argument("--target-expert-gb", type=float, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--tile-rows", type=int, default=DEFAULT_TILE_ROWS)
    a.add_argument("--least", type=int, default=2)
    a.add_argument("--most", type=int, default=5)
    a.add_argument("--min-dkl", type=float, default=1e-4)
    a.add_argument("--row-power", type=float, default=1.0)
    a.add_argument("--expert-source", choices=("hybrid", "yaqa"), default="hybrid")

    args = parser.parse_args()
    if args.cmd == "gather":
        docs = read_documents(args.ids)
        # Take balanced prefix/documents up to max_tokens.
        picked, total = [], 0
        for d in docs:
            if total >= args.max_tokens:
                break
            take = d[: max(32, min(len(d) - 1, args.max_tokens - total))]
            picked.append(take)
            total += len(take)
        gather_yaqa_curvature(
            checkpoint_directory(),
            picked,
            args.out,
            micro_batch_tokens=args.micro_batch,
            probes=args.probes,
            seed=args.seed,
        )
    elif args.cmd == "allocate-tiles":
        allocate_row_split(
            args.sensitivity,
            args.yaqa_fisher,
            args.target_expert_gb,
            args.out,
            tile_rows=args.tile_rows,
            least=args.least,
            most=args.most,
            min_dkl=args.min_dkl,
            row_power=args.row_power,
            expert_source=args.expert_source,
        )


if __name__ == "__main__":
    main()

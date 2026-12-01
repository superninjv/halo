# SPDX-License-Identifier: FSL-1.1-ALv2
"""Fast resident-BF16 varlen forward pass and streaming Hessian gatherer for Inkling 2 Mini.

Designed for 64 GB+ SM80+ cards (CMP 170HX, A100, etc.) where all 24 layers of BF16 experts
(48.9 GB) plus dense weights (~1.4 GB) stay resident on the card at once. Both the uncut
model and any quantized model (trellis fit, EXL3 pack, dense cuts) unpack once at load time
into the exact same resident BF16 layout and run through the exact same kernels:
- Attention projections: single packed cuBLAS BF16 GEMMs over `[T, hidden]`.
- Attention core: `vllm_kernels.rel_attention_varlen` (fused relative bias, sink, gate,
  GQA 3:1 in-kernel, zero O(T^2) score or bias materialization).
- MoE: exact FP32 routing + pure-GPU sort + `vllm_kernels.grouped_gemm` (w13 and w2) +
  fused softcapped SwiGLU + deterministic zero-atomic FP32 combine.
- Short and dynamic convolutions: vectorized over packed documents with `positions >= lag`
  boundary masking so documents never bleed into one another.

Documents longer than `MAX_BIAS_TOKENS` chunk their attention queries automatically so the
`[Tq, 24, 1024]` relative-bias table never exceeds ~805 MB regardless of context length.
"""

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from cut.streamed import Cut, StreamedExperts, load_model
from cut.vllm_kernels import (
    build_attention_tiles,
    combine_experts,
    depth_mix_fused,
    dynamic_conv_varlen_fused,
    grouped_gemm,
    rel_attention_varlen,
    rms_norm_bf16_fused,
    short_conv_varlen,
    softcapped_swiglu,
)
from reference.config import L2_CLIP_NORM_EPSILON, ROUTER_WEIGHT_SUM_EPSILON, TextConfig
from reference.model import Model

# Maximum query rows materialized at once in the [Tq, 24, 1024] BF16 relative-bias table
# (~805 MB at 16,384). Documents longer than this chunk attention queries against full K, V.
MAX_BIAS_TOKENS = 16_384

# Default packed batch token limit for resident 64 GB cards (~50.4 GB weights + ~4 GB acts).
DEFAULT_BATCH_TOKENS = 16_384

# Attention and MoE Triton tile configurations (tunable via KernelConfig in bench_runtime.py).
# Default tuned on CMP 170HX (SM80) at 16K: attn 64x64 + moe 128x128x32 (warps=8, stages=3).
@dataclass
class KernelConfig:
    attn_block_m: int = 64
    attn_block_n: int = 64
    attn_warps: int = 4
    attn_stages: int = 2
    moe_block_m: int = 128
    moe_block_n: int = 128
    moe_block_k: int = 32
    moe_warps: int = 8
    moe_stages: int = 3


@dataclass
class StageTimings:
    """Optional wall-clock breakdown (seconds) across kernel families; populated only when requested."""

    dense_proj: float = 0.0
    attention: float = 0.0
    conv: float = 0.0
    depth_and_loop: float = 0.0
    moe_route_sort: float = 0.0
    moe_gemm: float = 0.0
    moe_act_combine: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in self.__dict__.items()}


def _timed(timings: StageTimings | None, field_name: str):
    """Lightweight context manager that synchronizes only when StageTimings is active."""
    if timings is None:
        return _NullContext()
    return _CudaTimer(timings, field_name)


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


class _CudaTimer:
    def __init__(self, timings: StageTimings, field_name: str):
        self.timings = timings
        self.field_name = field_name

    def __enter__(self):
        torch.cuda.synchronize()
        self.start = time.perf_counter()

    def __exit__(self, *args):
        torch.cuda.synchronize()
        setattr(self.timings, self.field_name, getattr(self.timings, self.field_name) + (time.perf_counter() - self.start))
        return False


class PackedBatch:
    """Precomputed packed-document indices and attention tile tables for one batch of documents."""

    def __init__(self, documents: list[list[int]], config: TextConfig, device: torch.device, kcfg: KernelConfig):
        self.lengths = [len(doc) for doc in documents]
        self.total_tokens = sum(self.lengths)
        self.doc_starts = []
        offset = 0
        pos_parts = []
        for length in self.lengths:
            self.doc_starts.append(offset)
            pos_parts.append(torch.arange(length, dtype=torch.int32))
            offset += length
        flat_ids = [tok for doc in documents for tok in doc]
        self.token_ids = torch.tensor(flat_ids, dtype=torch.long)
        self.positions = torch.cat(pos_parts).to(device)
        # Log scaling factor tau for full-attention layers (1.0 below position 8,191).
        ratio = ((self.positions + 1).float() / config.log_scaling_floor).clamp(min=1.0)
        self.tau = (1.0 + config.log_scaling_alpha * torch.log(ratio)).to(torch.float32)

        group = config.query_heads // config.key_value_heads
        # If a single document exceeds MAX_BIAS_TOKENS, build per-chunk query tile descriptors
        # so the [Tq, 24, 1024] relative-bias table stays bounded at ~805 MB.
        self.chunked = self.total_tokens > MAX_BIAS_TOKENS and len(documents) == 1
        if self.chunked:
            self.chunk_tiles = []
            for start in range(0, self.total_tokens, MAX_BIAS_TOKENS):
                end = min(start + MAX_BIAS_TOKENS, self.total_tokens)
                self.chunk_tiles.append(
                    (
                        start,
                        end,
                        build_attention_tiles(
                            self.doc_starts, self.lengths, group, kcfg.attn_block_m, device, start, end
                        ),
                    )
                )
            self.tiles = None
        else:
            self.chunk_tiles = None
            self.tiles = build_attention_tiles(self.doc_starts, self.lengths, group, kcfg.attn_block_m, device)


class FastWeights:
    """Prepared BF16/FP32 weight views for zero-overhead forward calls (built once per loaded model)."""

    def __init__(self, model: Model):
        self.bf16: dict[str, torch.Tensor] = {}
        self.sconv_2d: dict[str, torch.Tensor] = {}
        self.dconv_static: dict[str, torch.Tensor] = {}
        config = model.config
        for name, tensor in model.weights.items():
            if name == "embed.weight":
                continue
            if name.endswith(
                (
                    "wq_du.weight",
                    "wk_dv.weight",
                    "wv_dv.weight",
                    "wr_du.weight",
                    "rel_logits_proj.proj",
                    "attn_sink_proj.weight",
                    "gate_attn.weight",
                    "wo_ud.weight",
                    "down_weight",
                    "weight_proj",
                )
            ):
                self.bf16[name] = tensor.to(torch.bfloat16).contiguous()
            if name.endswith((".k_sconv.weight", ".v_sconv.weight", ".attn_sconv.weight", ".mlp_sconv.weight")):
                # [channels, 1, taps] -> [channels, taps] contiguous fp32 for short_conv_varlen.
                self.sconv_2d[name] = tensor.squeeze(1).float().contiguous()
            if name.endswith(".static_w"):
                # [taps, channels] -> [heads, head_dim, taps] contiguous fp32.
                taps, channels = tensor.shape
                heads = config.key_value_heads
                self.dconv_static[name] = tensor.T.reshape(heads, channels // heads, taps).float().contiguous()


# ----------------------------------------------------------------------------------------
# Pure vectorized helpers (identical math to reference/model.py, zero per-doc loops)
# ----------------------------------------------------------------------------------------


def unweighted_rms_norm_fp32(values: torch.Tensor, eps: float) -> torch.Tensor:
    v = values.float()
    return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)


def rms_norm_bf16(values: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if values.is_cuda:
        return rms_norm_bf16_fused(values.contiguous(), weight, eps)
    v = values.float()
    normed = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)
    return (normed * weight).to(torch.bfloat16)


def l2_clip_fp32(heads: torch.Tensor, threshold: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(heads, dim=-1, keepdim=True)
    return heads * (threshold / (norm + L2_CLIP_NORM_EPSILON)).clamp(max=1.0)


class BlockBuffer:
    """Contiguous [cap, T, H] BF16 storage for closed depth_mix blocks with zero per-call copies."""

    def __init__(self, cap: int, t: int, hidden: int, device: torch.device):
        self.buf = torch.empty((max(1, cap), t, hidden), dtype=torch.bfloat16, device=device)
        self.count = 0

    def append(self, tensor: torch.Tensor) -> None:
        self.buf[self.count].copy_(tensor)
        self.count += 1

    def slice_clone(self, start: int, end: int) -> "BlockBuffer":
        n = end - start
        other = BlockBuffer(n, self.buf.shape[1], self.buf.shape[2], self.buf.device)
        if n > 0:
            other.buf[:n].copy_(self.buf[start:end])
            other.count = n
        return other


def depth_mix_fp32(query: torch.Tensor, sources, hidden: int, eps: float, cur: torch.Tensor | None = None) -> torch.Tensor:
    """Exact FP32 depth_mix. Accepts either (BlockBuffer, cur) for fused Triton or a list of tensors."""
    queries = query.view(-1, hidden)
    if isinstance(sources, BlockBuffer):
        assert cur is not None
        if cur.is_cuda:
            return depth_mix_fused(queries, sources.buf, sources.count, cur.contiguous(), eps)
        src_list = [sources.buf[i] for i in range(sources.count)] + [cur]
    else:
        src_list = sources
    scale = hidden**-0.5
    num_sources = len(src_list)
    t = src_list[0].shape[0]
    scores = torch.empty((queries.shape[0], t, num_sources), dtype=torch.float32, device=queries.device)
    inv_rms_list = []
    for idx, src in enumerate(src_list):
        src_f = src.float()
        inv_rms = torch.rsqrt(src_f.square().mean(-1, keepdim=True) + eps)
        inv_rms_list.append(inv_rms)
        scores[:, :, idx] = ((src_f @ queries.T) * inv_rms * scale).T
    weights = torch.softmax(scores, dim=-1)
    out = torch.zeros((queries.shape[0], t, hidden), dtype=torch.float32, device=queries.device)
    for idx, (src, inv_rms) in enumerate(zip(src_list, inv_rms_list)):
        normed = src.float() * inv_rms
        out.add_(weights[:, :, idx : idx + 1] * normed.unsqueeze(0))
    return out


def message_gate_fp32(
    model: Model, fast_w: FastWeights, prefix: str, which: str, hidden_state: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """Mix one message from the previous loop pass into hidden_state, exact match to Model.message_gate."""
    controller = f"{prefix}controllers.{which}."
    eps = model.config.rms_norm_epsilon
    both = torch.cat([unweighted_rms_norm_fp32(hidden_state, eps), unweighted_rms_norm_fp32(message, eps)], dim=-1)
    low_rank = F.linear(both.to(torch.bfloat16), fast_w.bf16[controller + "down_weight"]).float()
    forget = torch.tanh(F.linear(low_rank, model.weights[controller + "forget_weight"]))
    gain = torch.tanh(F.linear(low_rank, model.weights[controller + "gain_weight"]))
    return (1.0 - forget) * hidden_state + gain * message


def dynamic_conv_varlen(
    inputs_bf16: torch.Tensor,
    tap_input_bf16: torch.Tensor,
    fast_w: FastWeights,
    prefix: str,
    positions: torch.Tensor,
    heads: int,
) -> torch.Tensor:
    """Varlen causal dynamic convolution for full-attention layers (layers 5, 11, 17, 23).

    Uses exact `positions >= lag` boundary masking so packed documents never bleed across boundaries.
    """
    t, channels = inputs_bf16.shape
    static = fast_w.dconv_static[prefix + "static_w"]  # [heads, head_dim, taps]
    taps = static.shape[2]
    per_token = F.linear(tap_input_bf16, fast_w.bf16[prefix + "weight_proj"]).float().view(t, heads, taps).contiguous()
    if inputs_bf16.is_cuda:
        return dynamic_conv_varlen_fused(inputs_bf16.contiguous(), per_token, static, positions)
    head_dim = channels // heads
    tap_weights = static.unsqueeze(0) + per_token.unsqueeze(2)
    x_fp32 = inputs_bf16.float().view(t, heads, head_dim)
    convolved = x_fp32 * tap_weights[:, :, :, 0]
    for lag in range(1, taps):
        valid = (positions >= lag)[:, None, None]
        shifted = torch.empty_like(x_fp32)
        shifted[:lag].zero_()
        shifted[lag:] = x_fp32[:-lag]
        convolved.add_(torch.where(valid, shifted, 0.0) * tap_weights[:, :, :, lag])
    out = (convolved + x_fp32) * (1.0 / math.sqrt(2 * taps + 1))
    return out.reshape(t, channels).to(torch.bfloat16)


# ----------------------------------------------------------------------------------------
# Fast BF16 Attention & MoE visit steps
# ----------------------------------------------------------------------------------------


def attention_fast_bf16(
    model: Model,
    fast_w: FastWeights,
    layer: int,
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    batch: PackedBatch,
    kcfg: KernelConfig,
    timings: StageTimings | None = None,
    attention_observer=None,
) -> torch.Tensor:
    """One layer's packed varlen attention in BF16. Inputs and output [T, hidden] BF16."""
    config = model.config
    weights = model.weights
    prefix = f"layers.{layer}.attn."
    sliding = config.is_sliding(layer)
    t = q_in.shape[0]
    q_heads, kv_heads, head_dim = config.query_heads, config.key_value_heads, config.head_size

    if attention_observer is not None:
        attention_observer("query", q_in)
        attention_observer("key", k_in)
        attention_observer("value", v_in)

    with _timed(timings, "dense_proj"):
        q = F.linear(q_in, fast_w.bf16[prefix + "wq_du.weight"]).float().view(t, q_heads, head_dim)
        q = l2_clip_fp32(q * weights[prefix + "q_l2_clip.scale"], config.query_key_clip)
        if not sliding:
            q = q * batch.tau[:, None, None]
        q = q.to(torch.bfloat16).contiguous()

        k_raw = F.linear(k_in, fast_w.bf16[prefix + "wk_dv.weight"])
        v_raw = F.linear(v_in, fast_w.bf16[prefix + "wv_dv.weight"])

    with _timed(timings, "conv"):
        if sliding:
            k_conv = short_conv_varlen(k_raw, fast_w.sconv_2d[prefix + "k_sconv.weight"], batch.positions)
            v_conv = short_conv_varlen(v_raw, fast_w.sconv_2d[prefix + "v_sconv.weight"], batch.positions)
        else:
            k_conv = dynamic_conv_varlen(k_raw, k_in, fast_w, prefix + "k_sconv.", batch.positions, kv_heads)
            v_conv = dynamic_conv_varlen(v_raw, v_in, fast_w, prefix + "v_sconv.", batch.positions, kv_heads)
        k = l2_clip_fp32(k_conv.float().view(t, kv_heads, head_dim), config.query_key_clip).to(torch.bfloat16).contiguous()
        v = (
            unweighted_rms_norm_fp32(v_conv.view(t, kv_heads, head_dim), config.rms_norm_epsilon)
            .to(torch.bfloat16)
            .contiguous()
        )

    with _timed(timings, "dense_proj"):
        rel_states = F.linear(q_in, fast_w.bf16[prefix + "wr_du.weight"]).float().view(t, q_heads, -1)
        rel_states = l2_clip_fp32(rel_states * weights[prefix + "rel_l2_clip.scale"], config.relative_clip)
        if not sliding:
            rel_states = rel_states * batch.tau[:, None, None]
        rel_states_bf16 = rel_states.to(torch.bfloat16)
        sinks = F.linear(q_in, fast_w.bf16[prefix + "attn_sink_proj.weight"]).contiguous()
        gate = F.linear(q_in, fast_w.bf16[prefix + "gate_attn.weight"]).contiguous()

    window = config.sliding_window if sliding else 0
    rel_proj = fast_w.bf16[prefix + "rel_logits_proj.proj"]

    with _timed(timings, "attention"):
        if batch.chunked:
            gated_parts = []
            for start, end, tiles in batch.chunk_tiles:
                bias_chunk = (rel_states_bf16[start:end] @ rel_proj).contiguous()
                gated_parts.append(
                    rel_attention_varlen(
                        q[start:end],
                        k,
                        v,
                        bias_chunk,
                        gate[start:end],
                        sinks[start:end],
                        tiles,
                        window=window,
                        q_base=start,
                        block_m=kcfg.attn_block_m,
                        block_n=kcfg.attn_block_n,
                        num_warps=kcfg.attn_warps,
                        num_stages=kcfg.attn_stages,
                    )
                )
            gated = torch.cat(gated_parts, dim=0)
        else:
            bias_table = (rel_states_bf16 @ rel_proj).contiguous()
            gated = rel_attention_varlen(
                q,
                k,
                v,
                bias_table,
                gate,
                sinks,
                batch.tiles,
                window=window,
                q_base=0,
                block_m=kcfg.attn_block_m,
                block_n=kcfg.attn_block_n,
                num_warps=kcfg.attn_warps,
                num_stages=kcfg.attn_stages,
            )

    if attention_observer is not None:
        attention_observer("output", gated)

    with _timed(timings, "dense_proj"):
        return F.linear(gated, fast_w.bf16[prefix + "wo_ud.weight"])


def experts_fast_bf16(
    model: Model,
    layer: int,
    inputs_bf16: torch.Tensor,
    kcfg: KernelConfig,
    timings: StageTimings | None = None,
    moment_observer=None,
) -> torch.Tensor:
    """One layer's packed MoE step using Triton grouped_gemm, fused SwiGLU, and deterministic combine.

    Input and output: [T, hidden] BF16.
    moment_observer, if given, is called with (inputs_bf16, activated_bf16, perm, offsets, routing_weights)
    so streaming Hessian accumulation reuses the already-computed expert grouping and activations.
    """
    config = model.config
    prefix = f"layers.{layer}.mlp.gate."
    expert_layer = model.expert_layers[layer]
    t = inputs_bf16.shape[0]
    topk = config.experts_per_token
    num_experts = config.experts

    with _timed(timings, "moe_route_sort"):
        # Routing stays in exact fp32 (matches reference/model.py).
        scores = torch.sigmoid(F.linear(inputs_bf16.float(), model.weights[prefix + "weight"]))
        chosen = torch.topk(scores + model.weights[prefix + "bias"], topk, dim=-1).indices
        routing_weights = scores.gather(1, chosen)
        routing_weights = (
            routing_weights / (routing_weights.sum(-1, keepdim=True) + ROUTER_WEIGHT_SUM_EPSILON)
        ) * config.route_scale

        flat_chosen = chosen.reshape(-1)
        perm = torch.argsort(flat_chosen, stable=True).to(torch.int32)
        counts = torch.bincount(flat_chosen, minlength=num_experts)
        offsets = torch.empty(num_experts + 1, dtype=torch.int32, device=inputs_bf16.device)
        offsets[0] = 0
        torch.cumsum(counts, 0, out=offsets[1:])
        inv_perm = torch.empty_like(perm)
        inv_perm.scatter_(0, perm.long(), torch.arange(t * topk, dtype=torch.int32, device=inputs_bf16.device))

    with _timed(timings, "moe_gemm"):
        gate_up = grouped_gemm(
            inputs_bf16,
            expert_layer.gate_up,
            perm,
            offsets,
            t * topk,
            topk=topk,
            gather=True,
            block_m=kcfg.moe_block_m,
            block_n=kcfg.moe_block_n,
            block_k=kcfg.moe_block_k,
            num_warps=kcfg.moe_warps,
            num_stages=kcfg.moe_stages,
        )

    with _timed(timings, "moe_act_combine"):
        activated = softcapped_swiglu(gate_up, config.gate_cap, config.up_cap)
        del gate_up

    if moment_observer is not None:
        moment_observer(inputs_bf16, activated, perm, offsets, routing_weights)

    with _timed(timings, "moe_gemm"):
        down = grouped_gemm(
            activated,
            expert_layer.down,
            perm,
            offsets,
            t * topk,
            topk=topk,
            gather=False,
            block_m=kcfg.moe_block_m,
            block_n=kcfg.moe_block_n,
            block_k=kcfg.moe_block_k,
            num_warps=kcfg.moe_warps,
            num_stages=kcfg.moe_stages,
        )
        del activated

    with _timed(timings, "moe_act_combine"):
        return combine_experts(down, inv_perm.view(t, topk), routing_weights)


def loop_messages_fp32(
    model: Model, previous_blocks, previous_hidden: torch.Tensor, loop_layer: int
) -> torch.Tensor:
    """The four messages (query, key, value, mlp) read by a loop layer from the prior pass."""
    query_and_mlp = model.weights["middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))[loop_layer]
    key_and_value = model.weights["middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))[loop_layer]
    queries = torch.stack([query_and_mlp[0], key_and_value[0], key_and_value[1], query_and_mlp[1]])
    if isinstance(previous_blocks, BlockBuffer):
        return depth_mix_fp32(
            queries, previous_blocks, model.config.hidden_size, model.config.rms_norm_epsilon, cur=previous_hidden
        )
    return depth_mix_fp32(
        queries, previous_blocks + [previous_hidden], model.config.hidden_size, model.config.rms_norm_epsilon
    )


def run_visit(
    model: Model,
    fast_w: FastWeights,
    layer: int,
    hidden: torch.Tensor,
    blocks,
    messages: torch.Tensor | None,
    batch: PackedBatch,
    kcfg: KernelConfig,
    timings: StageTimings | None = None,
    attention_observer=None,
    moment_observer=None,
) -> torch.Tensor:
    """Run one layer visit across the whole packed batch. Appends to `blocks` at boundaries."""
    config = model.config
    weights = model.weights
    prefix = f"layers.{layer}."
    sliding = config.is_sliding(layer)
    eps = config.rms_norm_epsilon

    with _timed(timings, "depth_and_loop"):
        if layer == 0:
            mixed = [hidden.float()] * 3
        else:
            if isinstance(blocks, BlockBuffer):
                dm = depth_mix_fp32(weights[f"attn_res.attn_queries.{layer - 1}"], blocks, config.hidden_size, eps, cur=hidden)
            else:
                dm = depth_mix_fp32(weights[f"attn_res.attn_queries.{layer - 1}"], blocks + [hidden], config.hidden_size, eps)
            mixed = [dm[0], dm[0], dm[0]] if sliding else [dm[0], dm[1], dm[2]]
        if messages is not None:
            mixed = [
                message_gate_fp32(model, fast_w, prefix, which, m_in, msg)
                for which, m_in, msg in zip(("attn", "k", "v"), mixed, messages[:3])
            ]
        if not sliding:
            normed = [rms_norm_bf16(m_in, weights[prefix + f"{w}_input_norm.weight"], eps) for w, m_in in zip("qkv", mixed)]
        elif messages is None:
            n0 = rms_norm_bf16(mixed[0], weights[prefix + "attn_norm.weight"], eps)
            normed = [n0, n0, n0]
        else:
            normed = [rms_norm_bf16(m_in, weights[prefix + "attn_norm.weight"], eps) for m_in in mixed]

    attended = attention_fast_bf16(
        model, fast_w, layer, normed[0], normed[1], normed[2], batch, kcfg, timings, attention_observer
    )
    with _timed(timings, "conv"):
        attended = short_conv_varlen(attended, fast_w.sconv_2d[prefix + "attn_sconv.weight"], batch.positions)

    with _timed(timings, "depth_and_loop"):
        if config.is_block_boundary(layer):
            blocks.append(hidden)
            residual = attended.float()
        else:
            residual = hidden.float() + attended.float()
        if isinstance(blocks, BlockBuffer):
            mlp_input = depth_mix_fp32(
                weights[f"attn_res.mlp_queries.{layer}"], blocks, config.hidden_size, eps, cur=residual
            )[0]
        else:
            mlp_input = depth_mix_fp32(
                weights[f"attn_res.mlp_queries.{layer}"], blocks + [residual], config.hidden_size, eps
            )[0]
        if messages is not None:
            mlp_input = message_gate_fp32(model, fast_w, prefix, "mlp", mlp_input, messages[3])
        mlp_normed = rms_norm_bf16(mlp_input, weights[prefix + "mlp_norm.weight"], eps)

    expert_out = experts_fast_bf16(model, layer, mlp_normed, kcfg, timings, moment_observer)

    with _timed(timings, "conv"):
        expert_out = short_conv_varlen(expert_out, fast_w.sconv_2d[prefix + "mlp_sconv.weight"], batch.positions)
    return (residual + expert_out.float()).to(torch.bfloat16)


@torch.no_grad()
def final_states(
    model: Model,
    documents: list[list[int]],
    kcfg: KernelConfig | None = None,
    timings: StageTimings | None = None,
    return_bf16: bool = True,
) -> list[torch.Tensor]:
    """Run a batch of documents through the resident BF16 model and return normed final states.

    Input: resident BF16 model from `cut.streamed.load_model(..., resident=True)`, list of
    token-id lists. Output: list of `[len(doc), hidden]` tensors (bf16 by default, fp32 if
    `return_bf16=False`) on the model's device.
    """
    kcfg = kcfg or KernelConfig()
    fast_w = getattr(model, "_fast_weights", None)
    if fast_w is None:
        fast_w = FastWeights(model)
        model._fast_weights = fast_w

    config = model.config
    weights = model.weights
    batch = PackedBatch(documents, config, model.device, kcfg)

    table = weights["embed.weight"]
    rows = table[batch.token_ids.to(table.device)].to(model.device)
    hidden = rms_norm_bf16(rows, weights["embed_norm.weight"], config.rms_norm_epsilon)
    max_blocks = sum(1 for layer in range(config.num_layers) if config.is_block_boundary(layer))
    blocks = BlockBuffer(max_blocks, batch.total_tokens, config.hidden_size, model.device)
    before_loop_hidden: torch.Tensor | None = None
    before_loop_count = 0
    previous_pass: tuple[BlockBuffer, torch.Tensor] | None = None

    for layer, loop_pass in model.visits:
        model.expert_layers.load(layer)
        if layer == config.loop_start:
            if loop_pass == 0:
                before_loop_hidden = hidden
                before_loop_count = blocks.count
            else:
                previous_pass = (blocks.slice_clone(before_loop_count + 1, blocks.count), hidden)
            hidden = before_loop_hidden
            blocks.count = before_loop_count
        if layer == config.loop_end:
            previous_pass = None
        messages = None
        if config.is_loop_layer(layer) and loop_pass > 0:
            with _timed(timings, "depth_and_loop"):
                messages = loop_messages_fp32(model, previous_pass[0], previous_pass[1], layer - config.loop_start)
        hidden = run_visit(model, fast_w, layer, hidden, blocks, messages, batch, kcfg, timings)

    with _timed(timings, "depth_and_loop"):
        final = depth_mix_fp32(
            weights["attn_res.output_query"], blocks, config.hidden_size, config.rms_norm_epsilon, cur=hidden
        )[0]
        final = rms_norm_bf16(final, weights["norm.weight"], config.rms_norm_epsilon)
        if not return_bf16:
            final = final.float()
    return list(final.split(batch.lengths, dim=0))


# ----------------------------------------------------------------------------------------
# Streaming upper-triangular Hessian gatherer (40.8 GB total, zero 321 GB raw inputs)
# ----------------------------------------------------------------------------------------


def pack_upper_triangle(matrices: torch.Tensor) -> torch.Tensor:
    """Pack symmetric [..., n, n] fp32 matrices into [..., n*(n+1)//2] fp32 upper triangles."""
    n = matrices.shape[-1]
    row, col = torch.triu_indices(n, n, device=matrices.device)
    return matrices[..., row, col].contiguous()


def unpack_upper_triangle(packed: torch.Tensor, n: int) -> torch.Tensor:
    """Unpack [..., n*(n+1)//2] fp32 upper triangles back into symmetric [..., n, n] fp32."""
    out = packed.new_empty((*packed.shape[:-1], n, n))
    row, col = torch.triu_indices(n, n, device=packed.device)
    out[..., row, col] = packed
    out[..., col, row] = packed
    return out


def _add_packed_moments_file(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Add new fp32/fp64 moment tensors into an existing safetensors file atomically."""
    if path.exists():
        existing = load_file(path)
        for key, value in existing.items():
            tensors[key] = tensors[key] + value
    partial = path.with_suffix(".partial")
    save_file(tensors, partial)
    partial.rename(path)


@torch.no_grad()
def gather_moments_streaming(
    directory: Path,
    documents: list[list[int]],
    out_directory: Path,
    cut: Cut | None = None,
    super_batch_tokens: int = 500_000,
    micro_batch_tokens: int = DEFAULT_BATCH_TOKENS,
    kcfg: KernelConfig | None = None,
    yaqa_weights_path: Path | None = None,
    dense_only: bool = False,
    resident: bool = False,
) -> dict:
    """Gather exact per-expert gate-up & down Hessians (w^2 x x^T, w^2 a a^T), attention
    moments, final-state moments, and expert usage counts without writing raw activations.

    If `dense_only=True`, skips per-expert Hessian accumulation and writes ONLY
    `layerNN.attention.safetensors` (~2.6 GB total) + `final.safetensors` (42 MB) for fast
    `cut.fit_dense` fitting. Combine with `resident=True` on >=64 GB GPUs to hold all 24
    BF16 expert layers resident on the card (zero layer streaming reloads; ~5 min on CMP 170HX
    or ~2 min on A100-80G/H100 for all 1.43M tokens of eval1).

    If `yaqa_weights_path` (`yaqa_tok_weights.safetensors` from `cut.yaqa gather`) is provided,
    every token at every visit is weighted by its YAQA logit-KL Fisher factor:
      - gate-up: sqrt(alpha_gu[visit, t, slot]) (which already includes routing weight w_e)
      - down:    w_e * sqrt(alpha_dn[visit, t])
      - attn:    sqrt(alpha_attn[visit, t])
      - final:   sqrt(alpha_final[t])

    Runs layer-by-layer over super-batches (holding hidden + block states in host RAM, ~20 GB
    at 500K tokens) and only one expert layer + its GPU Hessian accumulators (~5.5 GB VRAM)
    at a time. Total disk written is 40.8 GB regardless of calibration token count (or ~2.6 GB
    with `dense_only=True`).
    """
    kcfg = kcfg or KernelConfig()
    out_directory.mkdir(parents=True, exist_ok=True)
    if resident and not dense_only:
        raise ValueError("resident=True is supported with dense_only=True (full expert Hessian mode streams layer-by-layer)")
    yaqa_w = load_file(yaqa_weights_path) if yaqa_weights_path is not None else None
    if yaqa_w is not None:
        expected_tok = int(yaqa_w["final_sqrt_alpha"].shape[0])
        actual_tok = sum(map(len, documents))
        if actual_tok != expected_tok:
            raise ValueError(
                f"YAQA token count mismatch: documents have {actual_tok} tokens vs yaqa_weights {expected_tok} "
                f"(pass yaqa_chunks.ids in identical order)"
            )
    if dense_only and resident:
        return _gather_dense_moments_resident(
            directory,
            documents,
            out_directory,
            cut=cut,
            micro_batch_tokens=micro_batch_tokens,
            kcfg=kcfg,
        )
    model = load_model(directory, cut=cut, resident=False)
    fast_w = FastWeights(model)
    config = model.config
    weights = model.weights
    device = model.device
    hidden_size = config.hidden_size
    inter_size = config.expert_intermediate_size
    num_experts = config.experts

    # Partition documents into super-batches bounded by super_batch_tokens so host RAM stays <25 GB.
    super_batches: list[list[list[int]]] = [[]]
    sb_tokens = 0
    for doc in documents:
        if super_batches[-1] and sb_tokens + len(doc) > super_batch_tokens:
            super_batches.append([])
            sb_tokens = 0
        super_batches[-1].append(doc)
        sb_tokens += len(doc)

    final_moments = torch.zeros((hidden_size, hidden_size), dtype=torch.float64)
    started = time.time()
    sb_tok_offset = 0

    for sb_idx, sb_docs in enumerate(super_batches):
        # Pack super-batch into micro-batches of <= micro_batch_tokens for GPU execution.
        micro_batches: list[list[list[int]]] = [[]]
        mb_tokens = 0
        for doc in sb_docs:
            if micro_batches[-1] and mb_tokens + len(doc) > micro_batch_tokens:
                micro_batches.append([])
                mb_tokens = 0
            micro_batches[-1].append(doc)
            mb_tokens += len(doc)

        # Build host-side state per micro-batch: hidden [T, H] bf16 and blocks list of [T, H] bf16.
        table = weights["embed.weight"]
        mb_states = []
        mb_tok_cursor = sb_tok_offset
        for mb_docs in micro_batches:
            batch = PackedBatch(mb_docs, config, device, kcfg)
            rows = table[batch.token_ids.to(table.device)].to(device)
            h0 = rms_norm_bf16(rows, weights["embed_norm.weight"], config.rms_norm_epsilon).cpu()
            mb_states.append(
                {
                    "batch": batch,
                    "hidden": h0,
                    "blocks": [],
                    "before_loop": None,
                    "previous_pass": None,
                    "tok_start": mb_tok_cursor,
                    "tok_end": mb_tok_cursor + batch.total_tokens,
                }
            )
            mb_tok_cursor += batch.total_tokens
        sb_tok_offset = mb_tok_cursor

        for visit_idx, (layer, loop_pass) in enumerate(model.visits):
            model.expert_layers.load(layer)
            # Replace the loaded fp32 layer with bf16 views for fast grouped_gemm.
            loaded = model.expert_layers[layer]
            loaded.gate_up = loaded.gate_up.to(torch.bfloat16)
            loaded.down = loaded.down.to(torch.bfloat16)

            if not dense_only:
                h_gu = torch.zeros((num_experts, hidden_size, hidden_size), dtype=torch.float32, device=device)
                h_dn = torch.zeros((num_experts, inter_size, inter_size), dtype=torch.float32, device=device)
                tok_counts = torch.zeros(num_experts, dtype=torch.float64, device=device)
                w_sum = torch.zeros(num_experts, dtype=torch.float64, device=device)
                w2_sum = torch.zeros(num_experts, dtype=torch.float64, device=device)
            attn_sums: dict[str, torch.Tensor] = {}
            active_tok_slice = [0, 0]

            yaqa_match_total = [0, 0]

            def observe_attn(which: str, inp: torch.Tensor):
                # Keep attention Grams unweighted (attn_sqrt_alpha is W_o's hidden adjoint,
                # not projection-specific for Q/K/V/rel).
                inp_f = inp.float()
                if which not in attn_sums:
                    attn_sums[which] = torch.zeros((inp.shape[1], inp.shape[1]), dtype=torch.float32, device=device)
                attn_sums[which].addmm_(inp_f.T, inp_f)

            def observe_moments(
                inputs_bf16: torch.Tensor,
                activated_bf16: torch.Tensor,
                perm: torch.Tensor,
                offsets: torch.Tensor,
                routing_weights: torch.Tensor,
            ):
                topk = routing_weights.shape[1]
                flat_w = routing_weights.reshape(-1)[perm]  # [T*topk] fp32, sorted by expert
                off_cpu = offsets.tolist()
                tok_idx = perm.long() // topk
                if yaqa_w is not None:
                    s0, s1 = active_tok_slice
                    t_mb = s1 - s0
                    # Join gate_up_sqrt_alpha by exact (visit, token, expert_id) — never blindly by slot!
                    gu_raw = yaqa_w["gate_up_sqrt_alpha"][visit_idx, s0:s1].float()  # [t_mb, topk]
                    if "chosen_experts" in yaqa_w:
                        y_ch = yaqa_w["chosen_experts"][visit_idx, s0:s1]  # [t_mb, topk] int16
                        # Reconstruct current chosen expert per sorted row from offsets.
                        cur_exp = torch.repeat_interleave(
                            torch.arange(num_experts, dtype=torch.int16),
                            torch.tensor([off_cpu[e + 1] - off_cpu[e] for e in range(num_experts)], dtype=torch.long),
                        )
                        tok_cpu = tok_idx.cpu()
                        # Match each (tok, cur_exp) against y_ch[tok, 0..topk-1].
                        matches = y_ch[tok_cpu] == cur_exp[:, None]  # [t_mb*topk, topk]
                        hit = matches.any(dim=-1)
                        slot_match = matches.float().argmax(dim=-1)
                        matched_val = gu_raw[tok_cpu, slot_match]
                        # Fallback for rare BF16 tie swaps: token's mean sqrt_alpha across its topk slots.
                        fallback_val = gu_raw.mean(dim=-1)[tok_cpu]
                        gu_scale = torch.where(hit, matched_val, fallback_val).to(device)
                        yaqa_match_total[0] += int(hit.sum().item())
                        yaqa_match_total[1] += int(hit.numel())
                    else:
                        gu_scale = gu_raw.reshape(-1)[perm.cpu()].to(device)
                    dn_scale = yaqa_w["down_sqrt_alpha"][visit_idx, s0:s1].float().to(device)[tok_idx] * flat_w
                    x_sorted = inputs_bf16[tok_idx].float() * gu_scale[:, None]
                    a_sorted = activated_bf16.float() * dn_scale[:, None]
                else:
                    # Gather weighted inputs once for the whole micro-batch.
                    x_sorted = inputs_bf16[tok_idx].float() * flat_w[:, None]
                    a_sorted = activated_bf16.float() * flat_w[:, None]
                # TF32 for the 7.3 PFLOP Hessian outer products (46.8 vs 6.5 TFLOP/s on CMP 170HX,
                # 10-bit mantissa > BF16 inputs, fp32 accumulate). Routing & attention stay exact.
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = True
                try:
                    for e in range(num_experts):
                        s, end = off_cpu[e], off_cpu[e + 1]
                        if s == end:
                            continue
                        xs = x_sorted[s:end]
                        as_ = a_sorted[s:end]
                        h_gu[e].addmm_(xs.T, xs)
                        h_dn[e].addmm_(as_.T, as_)
                        we = flat_w[s:end].double()
                        tok_counts[e] += end - s
                        w_sum[e] += we.sum()
                        w2_sum[e] += we.square().sum()
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            for st in mb_states:
                active_tok_slice[0], active_tok_slice[1] = st["tok_start"], st["tok_end"]
                batch = st["batch"]
                if layer == config.loop_start:
                    if loop_pass == 0:
                        st["before_loop"] = (st["hidden"], list(st["blocks"]))
                    else:
                        prev_b = st["blocks"][len(st["before_loop"][1]) + 1 :]
                        st["previous_pass"] = (prev_b, st["hidden"])
                    st["hidden"] = st["before_loop"][0]
                    st["blocks"] = list(st["before_loop"][1])
                if layer == config.loop_end:
                    st["previous_pass"] = None

                hidden_cpu = st["hidden"]
                hidden = hidden_cpu.to(device)
                blocks = [b.to(device) for b in st["blocks"]]
                messages = None
                if config.is_loop_layer(layer) and loop_pass > 0:
                    prev_b = [b.to(device) for b in st["previous_pass"][0]]
                    prev_h = st["previous_pass"][1].to(device)
                    messages = loop_messages_fp32(model, prev_b, prev_h, layer - config.loop_start)
                    del prev_b, prev_h

                new_hidden = run_visit(
                    model,
                    fast_w,
                    layer,
                    hidden,
                    blocks,
                    messages,
                    batch,
                    kcfg,
                    attention_observer=observe_attn,
                    moment_observer=None if dense_only else observe_moments,
                )
                st["hidden"] = new_hidden.cpu()
                # Only block-boundary layers append the visit's input hidden state to blocks.
                if config.is_block_boundary(layer):
                    st["blocks"].append(hidden_cpu)
                del hidden, blocks, new_hidden, messages

            if not dense_only:
                # Symmetrize before packing upper triangles (cuBLAS tiles can differ by 1 ULP across transpose).
                h_gu = 0.5 * (h_gu + h_gu.transpose(-1, -2))
                h_dn = 0.5 * (h_dn + h_dn.transpose(-1, -2))
                _add_packed_moments_file(
                    out_directory / f"layer{layer:02d}.moments.safetensors",
                    {
                        "gate_up_triu": pack_upper_triangle(h_gu).cpu(),
                        "down_triu": pack_upper_triangle(h_dn).cpu(),
                        "tokens": tok_counts.cpu(),
                        "weight": w_sum.cpu(),
                        "weight_squared": w2_sum.cpu(),
                    },
                )
                del h_gu, h_dn
            _add_packed_moments_file(
                out_directory / f"layer{layer:02d}.attention.safetensors",
                {k: v.double().cpu() for k, v in attn_sums.items()},
            )
            del attn_sums
            model.expert_layers.drop()
            if (visit_idx + 1) % 6 == 0 or visit_idx == len(model.visits) - 1:
                m_str = (
                    f", yaqa_expert_match={100.0 * yaqa_match_total[0] / max(yaqa_match_total[1], 1):.2f}%"
                    if yaqa_w is not None and yaqa_match_total[1] > 0
                    else ""
                )
                print(
                    f"super-batch {sb_idx + 1}/{len(super_batches)} visit {visit_idx + 1}/{len(model.visits)} "
                    f"(layer {layer}), {time.time() - started:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB{m_str}",
                    flush=True,
                )

        # Accumulate final-state moments after visit 47 (kept unweighted: final_sqrt_alpha is a hidden trace, not unembed-weight Hessian).
        for st in mb_states:
            hidden = st["hidden"].to(device)
            blocks = [b.to(device) for b in st["blocks"]]
            final = depth_mix_fp32(
                weights["attn_res.output_query"], blocks + [hidden], config.hidden_size, config.rms_norm_epsilon
            )[0]
            final = rms_norm_bf16(final, weights["norm.weight"], config.rms_norm_epsilon).double()
            final_moments += (final.T @ final).cpu()
            del hidden, blocks, final

    save_file({"final": final_moments}, out_directory / "final.safetensors")
    manifest = {
        "format": "packed_moments_v1",
        "dense_only": dense_only,
        "resident": False,
        "yaqa_weighted": yaqa_weights_path is not None,
        "tokens": sum(map(len, documents)),
        "documents": len(documents),
        "seconds": round(time.time() - started, 1),
    }
    (out_directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


@torch.no_grad()
def _gather_dense_moments_resident(
    directory: Path,
    documents: list[list[int]],
    out_directory: Path,
    *,
    cut: Cut | None = None,
    micro_batch_tokens: int = DEFAULT_BATCH_TOKENS,
    kcfg: KernelConfig | None = None,
) -> dict:
    """Fast resident BF16 pass gathering ONLY attention & final-state Gram matrices (~2.6 GB disk).
    Requires >=64 GB GPU VRAM (holds all 24 BF16 expert layers resident once — zero streaming reloads).
    """
    kcfg = kcfg or KernelConfig()
    started = time.time()
    model = load_model(directory, cut=cut, resident=True)
    fast_w = FastWeights(model)
    config = model.config
    weights = model.weights
    device = model.device
    hidden_size = config.hidden_size
    max_blocks = sum(1 for layer in range(config.num_layers) if config.is_block_boundary(layer))

    # Pack documents into micro-batches of <= micro_batch_tokens.
    micro_batches: list[list[list[int]]] = [[]]
    mb_tokens = 0
    for doc in documents:
        if micro_batches[-1] and mb_tokens + len(doc) > micro_batch_tokens:
            micro_batches.append([])
            mb_tokens = 0
        micro_batches[-1].append(doc)
        mb_tokens += len(doc)

    attn_sums_all: list[dict[str, torch.Tensor]] = [{} for _ in range(config.num_layers)]
    final_moments = torch.zeros((hidden_size, hidden_size), dtype=torch.float64)
    table = weights["embed.weight"]
    done_tokens = 0
    total_tokens = sum(map(len, documents))

    for mb_idx, mb_docs in enumerate(micro_batches):
        batch = PackedBatch(mb_docs, config, device, kcfg)
        rows = table[batch.token_ids.to(table.device)].to(device)
        hidden = rms_norm_bf16(rows, weights["embed_norm.weight"], config.rms_norm_epsilon)
        blocks = BlockBuffer(max_blocks, batch.total_tokens, hidden_size, device)
        before_loop_hidden: torch.Tensor | None = None
        before_loop_count = 0
        previous_pass: tuple[BlockBuffer, torch.Tensor] | None = None

        for layer, loop_pass in model.visits:
            model.expert_layers.load(layer)
            if layer == config.loop_start:
                if loop_pass == 0:
                    before_loop_hidden = hidden
                    before_loop_count = blocks.count
                else:
                    previous_pass = (blocks.slice_clone(before_loop_count + 1, blocks.count), hidden)
                hidden = before_loop_hidden
                blocks.count = before_loop_count
            if layer == config.loop_end:
                previous_pass = None
            messages = None
            if config.is_loop_layer(layer) and loop_pass > 0:
                messages = loop_messages_fp32(model, previous_pass[0], previous_pass[1], layer - config.loop_start)

            layer_sums = attn_sums_all[layer]

            def observe_attn(which: str, inp: torch.Tensor):
                inp_f = inp.float()
                if which not in layer_sums:
                    layer_sums[which] = torch.zeros((inp.shape[1], inp.shape[1]), dtype=torch.float32, device=device)
                layer_sums[which].addmm_(inp_f.T, inp_f)

            hidden = run_visit(
                model,
                fast_w,
                layer,
                hidden,
                blocks,
                messages,
                batch,
                kcfg,
                attention_observer=observe_attn,
                moment_observer=None,
            )

        final = depth_mix_fp32(
            weights["attn_res.output_query"], blocks, hidden_size, config.rms_norm_epsilon, cur=hidden
        )[0]
        final = rms_norm_bf16(final, weights["norm.weight"], config.rms_norm_epsilon).double()
        final_moments += (final.T @ final).cpu()
        done_tokens += batch.total_tokens
        if (mb_idx + 1) % 10 == 0 or mb_idx == len(micro_batches) - 1:
            elapsed = time.time() - started
            print(
                f"dense-resident batch {mb_idx + 1}/{len(micro_batches)} "
                f"({done_tokens:,}/{total_tokens:,} tok, {done_tokens / max(elapsed, 1e-6):.0f} tok/s), "
                f"{elapsed:.1f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )

    for layer in range(config.num_layers):
        _add_packed_moments_file(
            out_directory / f"layer{layer:02d}.attention.safetensors",
            {k: v.double().cpu() for k, v in attn_sums_all[layer].items()},
        )
    save_file({"final": final_moments}, out_directory / "final.safetensors")
    manifest = {
        "format": "packed_moments_v1",
        "dense_only": True,
        "resident": True,
        "yaqa_weighted": False,
        "tokens": total_tokens,
        "documents": len(documents),
        "seconds": round(time.time() - started, 1),
    }
    (out_directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest

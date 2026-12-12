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

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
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
    grouped_syrk_triu,
    rel_attention_varlen,
    rms_norm_bf16_fused,
    short_conv_varlen,
    softcapped_swiglu,
)
from reference.config import L2_CLIP_NORM_EPSILON, ROUTER_WEIGHT_SUM_EPSILON, TextConfig
from reference.model import CHECKPOINT_FILE, Model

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
        counts = torch.zeros(num_experts, dtype=torch.int64, device=inputs_bf16.device)
        if flat_chosen.numel() > 0:
            counts.scatter_add_(0, flat_chosen.long(), torch.ones_like(flat_chosen, dtype=torch.int64))
        offsets = torch.zeros(num_experts + 1, dtype=torch.int32, device=inputs_bf16.device)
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


def _cgroup_avail_bytes() -> int | None:
    """Return minimum available bytes across the process's actual cgroup hierarchy (v2 or v1).

    Returns None if no finite cgroup limit applies; returns 0 (fail-closed) if a cgroup limit
    file is present for this process's cgroup but cannot be read/parsed cleanly.
    """
    proc_cg = Path("/proc/self/cgroup")
    if not proc_cg.is_file():
        return None
    try:
        lines = proc_cg.read_text(encoding="utf-8").splitlines()
    except Exception:
        return 0

    v2_rel: str | None = None
    v1_mem_rel: str | None = None
    if not lines:
        return 0
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3 or not parts[0].isdigit() or not parts[2].startswith("/"):
            return 0
        hid, controllers, path = parts
        if hid == "0" and controllers == "":
            v2_rel = path.lstrip("/")
        elif "memory" in controllers.split(","):
            v1_mem_rel = path.lstrip("/")
    if v2_rel is None and v1_mem_rel is None:
        return 0

    def _walk_ancestors(root: Path, rel: str) -> list[Path]:
        dirs = [root]
        cur = root
        for part in Path(rel).parts:
            if part in ("", ".", ".."):
                continue
            cur = cur / part
            dirs.append(cur)
        return dirs

    min_avail: int | None = None
    cg_root = Path("/sys/fs/cgroup")
    if v2_rel is not None and (cg_root / "cgroup.controllers").is_file():
        for d in _walk_ancestors(cg_root, v2_rel):
            max_p = d / "memory.max"
            cur_p = d / "memory.current"
            if not max_p.is_file():
                continue
            try:
                raw_max = max_p.read_text(encoding="utf-8").strip()
                if raw_max == "max":
                    continue
                lim = int(raw_max)
                used = int(cur_p.read_text(encoding="utf-8").strip())
            except Exception:
                return 0
            avail = max(0, lim - used)
            min_avail = avail if min_avail is None else min(min_avail, avail)

    v1_root = Path("/sys/fs/cgroup/memory")
    if v1_mem_rel is not None and v1_root.is_dir():
        for d in _walk_ancestors(v1_root, v1_mem_rel):
            max_p = d / "memory.limit_in_bytes"
            cur_p = d / "memory.usage_in_bytes"
            if not max_p.is_file():
                continue
            try:
                lim = int(max_p.read_text(encoding="utf-8").strip())
                if lim >= (1 << 60):
                    continue
                used = int(cur_p.read_text(encoding="utf-8").strip())
            except Exception:
                return 0
            avail = max(0, lim - used)
            min_avail = avail if min_avail is None else min(min_avail, avail)
    return min_avail


def _available_host_ram_gb() -> float:
    """Return available host RAM in GB, respecting the process's nested cgroup v2/v1 limits."""
    avail_bytes: int | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    avail_bytes = int(line.split()[1]) * 1024
                    break
        except Exception:
            return 0.0
    cg_avail = _cgroup_avail_bytes()
    if cg_avail is not None:
        avail_bytes = cg_avail if avail_bytes is None else min(avail_bytes, cg_avail)
    return 0.0 if avail_bytes is None else avail_bytes / 1e9


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else (1 << (n - 1).bit_length())


def _estimate_arena_pinned_bytes(
    mb_token_counts: list[int],
    hidden: int,
    slots: int,
    chunk_bytes: int = 512 * 1024 * 1024,
) -> int:
    """Exact power-of-2 slab byte count for `_PinnedBf16Arena` over one super-batch's micro-batches."""
    total = 0
    cur_rem = 0
    for _ in range(slots):
        for t_mb in mb_token_counts:
            need = t_mb * hidden * 2
            if need == 0:
                continue
            if need > cur_rem:
                slab = max(chunk_bytes, _next_pow2(need))
                total += slab
                cur_rem = slab - need
            else:
                cur_rem -= need
    return total


class _PinnedBf16Arena:
    """Slice [T, H] bf16 pinned buffers out of exact power-of-2 pinned slabs.

    Eliminates PyTorch CachingHostAllocator's up-to-2x power-of-2 rounding inflation per
    micro-batch tensor (e.g. 72 MiB [16384, 2304] -> 128 MiB) and reuses slabs across super-batches.
    """

    def __init__(self, chunk_bytes: int = 512 * 1024 * 1024):
        self.chunk_bytes = _next_pow2(max(chunk_bytes, 2))
        self._slabs: list[torch.Tensor] = []
        self._cur: torch.Tensor | None = None
        self._offset = 0

    def alloc(self, rows: int, cols: int) -> torch.Tensor:
        need = rows * cols
        if need == 0:
            return torch.empty((rows, cols), dtype=torch.bfloat16)
        if self._cur is None or self._offset + need > self._cur.numel():
            slab_bytes = max(self.chunk_bytes, _next_pow2(need * 2))
            self._cur = torch.empty(slab_bytes // 2, dtype=torch.bfloat16, pin_memory=True)
            self._slabs.append(self._cur)
            self._offset = 0
        view = self._cur[self._offset : self._offset + need].view(rows, cols)
        self._offset += need
        return view

    def clear(self) -> None:
        self._slabs.clear()
        self._cur = None
        self._offset = 0


MTP_UNION_BATCH_SIZES: tuple[int, ...] = (2, 3, 4)


@torch.no_grad()
def accumulate_mtp_union_counts(
    perm: torch.Tensor,
    exp_ids: torch.Tensor,
    topk: int,
    num_experts: int,
    doc_starts: list[int],
    doc_lengths: list[int],
    union_acc: dict[int, torch.Tensor],
) -> None:
    """Accumulate document-aligned K-token verify-batch expert union counts with zero GPU sync.

    For each verify batch size K in ``union_acc``, counts how many non-overlapping K-token windows
    within each document contain expert ``e`` at least once. Summed across all visits of a physical
    layer; dividing by ``sum_doc (len(doc) // K)`` yields the exact expected number of reads of
    expert ``e`` per K-token verify pass across all visits of that layer.
    """
    total_slots = int(perm.numel())
    if total_slots == 0 or not union_acc:
        return
    t_mb = total_slots // topk
    chosen_flat = torch.empty(total_slots, dtype=torch.int64, device=perm.device)
    chosen_flat.scatter_(0, perm.long(), exp_ids)
    chosen_dense = chosen_flat.view(t_mb, topk)

    for k_sz, acc in union_acc.items():
        win_slices = []
        for ds, dl in zip(doc_starts, doc_lengths, strict=True):
            n_win = dl // k_sz
            if n_win > 0:
                win_slices.append(chosen_dense[ds : ds + n_win * k_sz].reshape(n_win, k_sz * topk))
        if not win_slices:
            continue
        all_wins = torch.cat(win_slices, dim=0)
        present = torch.zeros((all_wins.shape[0], num_experts), dtype=torch.bool, device=perm.device)
        present.scatter_(1, all_wins, True)
        acc.add_(present.sum(dim=0, dtype=torch.float64))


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
    cut_specs: list[str] | None = None,
) -> dict:
    """Gather exact per-expert gate-up & down Hessians (w^2 x x^T, w^2 a a^T), attention
    moments, final-state moments, and expert usage counts without writing raw activations.

    If `dense_only=True`, skips per-expert Hessian accumulation and writes ONLY
    `layerNN.attention.safetensors` (~2.6 GB total) + `final.safetensors` (42 MB) for fast
    `cut.fit_dense` fitting.

    Combine with `resident=True` on >=68 GB GPUs (e.g., H100/A100-80GB/RTX PRO 6000) to hold
    all 24 BF16 expert layers resident in GPU HBM (~50.4 GB) while accumulating one layer's
    exact FP32 Hessians (~3.5 GB) at a time (~64 GB peak VRAM), eliminating all NVFP4 layer
    streaming reloads across visits and super-batches. When host RAM has >=20 GB headroom above
    super-batch states + packed moments (40.8 GB), packed moments accumulate in host RAM and are
    written once atomically at completion instead of read-modify-writing disk on every visit.

    If `yaqa_weights_path` (`yaqa_tok_weights.safetensors` from `cut.yaqa gather`) is provided,
    every token at every visit is weighted by its YAQA logit-KL Fisher factor:
      - gate-up: sqrt(alpha_gu[visit, t, slot]) (which already includes routing weight w_e)
      - down:    w_e * sqrt(alpha_dn[visit, t])
      - attn:    sqrt(alpha_attn[visit, t])
      - final:   sqrt(alpha_final[t])
    """
    kcfg = kcfg or KernelConfig()
    out_directory.mkdir(parents=True, exist_ok=True)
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
            cut_specs=cut_specs,
        )
    model = load_model(directory, cut=cut, resident=resident)
    try:
        return _gather_moments_loop(
            model=model,
            documents=documents,
            out_directory=out_directory,
            super_batch_tokens=super_batch_tokens,
            micro_batch_tokens=micro_batch_tokens,
            kcfg=kcfg,
            yaqa_w=yaqa_w,
            yaqa_weighted=yaqa_weights_path is not None,
            dense_only=dense_only,
            resident=resident,
            cut_specs=cut_specs,
            checkpoint_dir=directory,
        )
    finally:
        model.expert_layers.drop()


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _gather_moments_loop(
    *,
    model: Model,
    documents: list[list[int]],
    out_directory: Path,
    super_batch_tokens: int,
    micro_batch_tokens: int,
    kcfg: KernelConfig,
    yaqa_w: dict[str, torch.Tensor] | None,
    yaqa_weighted: bool,
    dense_only: bool,
    resident: bool,
    cut_specs: list[str] | None = None,
    checkpoint_dir: Path | None = None,
) -> dict:
    fast_w = FastWeights(model)
    config = model.config
    weights = model.weights
    device = torch.device(model.device)
    hidden_size = config.hidden_size
    inter_size = config.expert_intermediate_size
    num_experts = config.experts

    # Partition documents into super-batches bounded by super_batch_tokens.
    super_batches: list[list[list[int]]] = [[]]
    sb_tokens = 0
    for doc in documents:
        if super_batches[-1] and sb_tokens + len(doc) > super_batch_tokens:
            super_batches.append([])
            sb_tokens = 0
        super_batches[-1].append(doc)
        sb_tokens += len(doc)

    max_blocks = sum(1 for l in range(config.num_layers) if config.is_block_boundary(l))
    blocks_before_loop = sum(1 for l in range(config.loop_start) if config.is_block_boundary(l))
    loop_blocks = (
        sum(1 for l in range(config.loop_start, config.loop_end) if config.is_block_boundary(l))
        if config.loop_passes > 1
        else 0
    )
    peak_host_slots = (
        max(max_blocks + 2, blocks_before_loop + 2 * loop_blocks + 4)
        if config.loop_passes > 1
        else (max_blocks + 2)
    )
    max_sb_tok = max((sum(len(d) for d in sb) for sb in super_batches), default=0)
    est_mb_gb = (max_sb_tok * hidden_size * 2 * peak_host_slots) / 1e9
    q_dim = config.query_heads * config.head_size
    est_attn_gb = (config.num_layers * (3 * hidden_size * hidden_size + q_dim * q_dim) * 8) / 1e9
    triu_gu = hidden_size * (hidden_size + 1) // 2
    triu_dn = inter_size * (inter_size + 1) // 2
    est_stage_gb = 0.0 if dense_only else (num_experts * (triu_gu + triu_dn) * 4) / 1e9
    est_moments_gb = (
        0.0
        if dense_only
        else (config.num_layers * num_experts * (triu_gu + triu_dn) * 4) / 1e9
    )
    # Precompute exact micro-batch token partitions per super-batch so host pinned arena
    # budgeting matches CachingHostAllocator's exact power-of-2 slab sizes.
    sb_mb_token_counts: list[list[int]] = []
    for sb_docs in super_batches:
        mbs_tok: list[int] = [0]
        for doc in sb_docs:
            if mbs_tok[-1] > 0 and mbs_tok[-1] + len(doc) > micro_batch_tokens:
                mbs_tok.append(0)
            mbs_tok[-1] += len(doc)
        sb_mb_token_counts.append([t for t in mbs_tok if t > 0])

    # Disk read-add-write fallback briefly holds existing file + summed copy (~2 * est_stage_gb).
    est_disk_tmp_gb = 2.0 * est_stage_gb
    # Exact power-of-2 slab bytes for `_PinnedBf16Arena` (512 MiB slabs) + power-of-2 moment stages.
    est_pinned_mb_gb = (
        max(
            (_estimate_arena_pinned_bytes(mbs_t, hidden_size, peak_host_slots) for mbs_t in sb_mb_token_counts),
            default=0,
        )
        / 1e9
    )
    est_pinned_stage_gb = (
        0.0
        if dense_only
        else (
            _next_pow2(max(1, num_experts * triu_gu * 4))
            + _next_pow2(max(1, num_experts * triu_dn * 4))
            + 3 * _next_pow2(max(1, num_experts * 8))
        )
        / 1e9
    )
    avail_ram_gb = _available_host_ram_gb()
    min_pageable_gb = est_mb_gb + est_stage_gb + est_disk_tmp_gb
    if avail_ram_gb <= 0.0 or avail_ram_gb < min_pageable_gb:
        raise RuntimeError(
            f"Insufficient or unreadable host RAM for gather_moments_streaming: available {avail_ram_gb:.1f} GB < "
            f"minimum required {min_pageable_gb:.1f} GB (est_mb={est_mb_gb:.1f} GB, stage+tmp={est_stage_gb + est_disk_tmp_gb:.1f} GB); "
            "lower --super-batch-tokens or use a higher-RAM host"
        )
    in_ram_moments = (len(super_batches) > 1 or len(model.visits) > config.num_layers) and (
        avail_ram_gb >= est_mb_gb + est_moments_gb + est_attn_gb + est_stage_gb + 20.0
    )
    use_prefetch = device.type == "cuda"
    retained_gb = (est_moments_gb + est_attn_gb) if in_ram_moments else est_disk_tmp_gb
    pinned_states_enabled = [
        use_prefetch and (avail_ram_gb >= est_pinned_mb_gb + retained_gb + est_pinned_stage_gb + 10.0)
    ]
    use_pinned_stage = (
        use_prefetch
        and (not dense_only)
        and (avail_ram_gb >= est_mb_gb + retained_gb + est_pinned_stage_gb + 6.0)
    )
    print(
        f"gather_moments_streaming: resident={resident}, in_ram_moments={in_ram_moments}, "
        f"pinned_states={pinned_states_enabled[0]}, pinned_stage={use_pinned_stage} "
        f"(avail_ram={avail_ram_gb:.1f} GB, est_mb={est_mb_gb:.1f} GB, est_pinned_mb={est_pinned_mb_gb:.1f} GB, "
        f"est_moments={est_moments_gb:.1f} GB, est_attn={est_attn_gb:.1f} GB, "
        f"super_batches={len(super_batches)}, tokens={sum(map(len, documents)):,})",
        flush=True,
    )

    host_moments: dict[int, dict[str, torch.Tensor]] = {}
    host_attn: dict[int, dict[str, torch.Tensor]] = {}
    final_moments = torch.zeros((hidden_size, hidden_size), dtype=torch.float64)
    started = time.time()
    sb_tok_offset = 0
    exp_arange = torch.arange(num_experts, device=device, dtype=torch.int64)
    copy_stream = torch.cuda.Stream(device=device) if use_prefetch else None
    d2h_stream = torch.cuda.Stream(device=device) if use_prefetch else None
    pinned_arena = _PinnedBf16Arena()

    def _alloc_host_buf(t_tokens: int) -> torch.Tensor:
        if pinned_states_enabled[0]:
            try:
                return pinned_arena.alloc(t_tokens, hidden_size)
            except RuntimeError as exc:
                pinned_states_enabled[0] = False
                print(
                    f"gather_moments_streaming: pin_memory allocation failed ({exc}); "
                    "latching pinned_states=False and using pageable host buffers for remaining slots",
                    flush=True,
                )
        return torch.empty((t_tokens, hidden_size), dtype=torch.bfloat16)

    def _pop_or_alloc_host_buf(st: dict) -> torch.Tensor:
        free_list = st["free_host"]
        if free_list:
            return free_list.pop()
        buf = _alloc_host_buf(st["batch"].total_tokens)
        st["all_host"].append(buf)
        return buf

    def _refresh_free_host(st: dict) -> None:
        live_ids = {id(st["hidden"])}
        live_ids.update(id(b) for b in st["blocks"])
        if st["before_loop"] is not None:
            live_ids.add(id(st["before_loop"][0]))
            live_ids.update(id(b) for b in st["before_loop"][1])
        if st["previous_pass"] is not None:
            live_ids.update(id(b) for b in st["previous_pass"][0])
            live_ids.add(id(st["previous_pass"][1]))
        st["free_host"] = [buf for buf in st["all_host"] if id(buf) not in live_ids]

    def _stage_to_device(st: dict, need_loop_msg: bool, non_blocking: bool):
        # Stage blocks into one contiguous GPU allocation per list for low-overhead DMA,
        # while passing plain list[Tensor] views so depth_mix_fp32 keeps exact original dispatch.
        t_mb = st["batch"].total_tokens
        hidden_g = st["hidden"].to(device, non_blocking=non_blocking)
        blocks_list = st["blocks"]
        n_blocks = len(blocks_list)
        if n_blocks > 0:
            blocks_buf = torch.empty((n_blocks, t_mb, hidden_size), dtype=torch.bfloat16, device=device)
            for idx, b in enumerate(blocks_list):
                blocks_buf[idx].copy_(b, non_blocking=non_blocking)
            blocks_g = [blocks_buf[idx] for idx in range(n_blocks)]
        else:
            blocks_buf = None
            blocks_g = []
        prev_b_buf = None
        prev_b_g = None
        prev_h_g = None
        if need_loop_msg:
            prev_list, prev_h_cpu = st["previous_pass"]
            n_prev = len(prev_list)
            if n_prev > 0:
                prev_b_buf = torch.empty((n_prev, t_mb, hidden_size), dtype=torch.bfloat16, device=device)
                for idx, b in enumerate(prev_list):
                    prev_b_buf[idx].copy_(b, non_blocking=non_blocking)
                prev_b_g = [prev_b_buf[idx] for idx in range(n_prev)]
            else:
                prev_b_g = []
            prev_h_g = prev_h_cpu.to(device, non_blocking=non_blocking)
        return hidden_g, blocks_g, blocks_buf, prev_b_g, prev_b_buf, prev_h_g

    h_gu_triu: torch.Tensor | None = None
    h_dn_triu: torch.Tensor | None = None
    tok_counts: torch.Tensor | None = None
    w_sum: torch.Tensor | None = None
    w2_sum: torch.Tensor | None = None
    union_counts: dict[int, torch.Tensor] | None = None
    gu_stage: torch.Tensor | None = None
    dn_stage: torch.Tensor | None = None
    tok_stage: torch.Tensor | None = None
    w_stage: torch.Tensor | None = None
    w2_stage: torch.Tensor | None = None
    union_stage: dict[int, torch.Tensor] | None = None
    if not dense_only:
        h_gu_triu = torch.zeros((num_experts, triu_gu), dtype=torch.float32, device=device)
        h_dn_triu = torch.zeros((num_experts, triu_dn), dtype=torch.float32, device=device)
        tok_counts = torch.zeros(num_experts, dtype=torch.float64, device=device)
        w_sum = torch.zeros(num_experts, dtype=torch.float64, device=device)
        w2_sum = torch.zeros(num_experts, dtype=torch.float64, device=device)
        union_counts = {k: torch.zeros(num_experts, dtype=torch.float64, device=device) for k in MTP_UNION_BATCH_SIZES}
        if use_pinned_stage:
            try:
                gu_stage = torch.empty((num_experts, triu_gu), dtype=torch.float32, pin_memory=True)
                dn_stage = torch.empty((num_experts, triu_dn), dtype=torch.float32, pin_memory=True)
                tok_stage = torch.empty(num_experts, dtype=torch.float64, pin_memory=True)
                w_stage = torch.empty(num_experts, dtype=torch.float64, pin_memory=True)
                w2_stage = torch.empty(num_experts, dtype=torch.float64, pin_memory=True)
                union_stage = {k: torch.empty(num_experts, dtype=torch.float64, pin_memory=True) for k in MTP_UNION_BATCH_SIZES}
            except RuntimeError as exc:
                print(
                    f"gather_moments_streaming: pinned moment stage allocation failed ({exc}); using pageable stage",
                    flush=True,
                )
                gu_stage = dn_stage = tok_stage = w_stage = w2_stage = None
                union_stage = None
        if gu_stage is None:
            gu_stage = torch.empty((num_experts, triu_gu), dtype=torch.float32)
            dn_stage = torch.empty((num_experts, triu_dn), dtype=torch.float32)
            tok_stage = torch.empty(num_experts, dtype=torch.float64)
            w_stage = torch.empty(num_experts, dtype=torch.float64)
            w2_stage = torch.empty(num_experts, dtype=torch.float64)
            union_stage = {k: torch.empty(num_experts, dtype=torch.float64) for k in MTP_UNION_BATCH_SIZES}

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

        # Build pinned host-side state pool per micro-batch: hidden [T, H] bf16 and blocks list.
        table = weights["embed.weight"]
        mb_states = []
        mb_tok_cursor = sb_tok_offset
        for mb_docs in micro_batches:
            batch = PackedBatch(mb_docs, config, device, kcfg)
            rows = table[batch.token_ids.to(table.device)].to(device)
            h0_gpu = rms_norm_bf16(rows, weights["embed_norm.weight"], config.rms_norm_epsilon)
            h0_cpu = _alloc_host_buf(batch.total_tokens)
            h0_cpu.copy_(h0_gpu, non_blocking=False)
            del rows, h0_gpu
            mb_states.append(
                {
                    "batch": batch,
                    "hidden": h0_cpu,
                    "blocks": [],
                    "before_loop": None,
                    "previous_pass": None,
                    "all_host": [h0_cpu],
                    "free_host": [],
                    "tok_start": mb_tok_cursor,
                    "tok_end": mb_tok_cursor + batch.total_tokens,
                }
            )
            mb_tok_cursor += batch.total_tokens
        sb_tok_offset = mb_tok_cursor

        # Budget 2-slot H2D/D2H prefetch ring against ACTUAL longest micro-batch (incl. long single docs)
        # and both recurrent block sets so prefetch never causes an OOM spike on 40/80/96 GB cards.
        sb_prefetch = use_prefetch
        if sb_prefetch and mb_states:
            max_mb_tok = max(st["batch"].total_tokens for st in mb_states)
            max_staged_tensors = max_blocks + (loop_blocks + 1 if config.loop_passes > 1 else 0) + 2
            ring_vram_bytes = 2 * max_mb_tok * hidden_size * 2 * max_staged_tensors
            free_vram_bytes, _ = torch.cuda.mem_get_info(device)
            if free_vram_bytes < ring_vram_bytes + 4_000_000_000:
                sb_prefetch = False
                print(
                    f"gather_moments_streaming: super-batch {sb_idx + 1} disabling 2-slot prefetch "
                    f"(free VRAM {free_vram_bytes / 1e9:.1f} GB < ring {ring_vram_bytes / 1e9:.1f} GB + 4.0 GB headroom)",
                    flush=True,
                )

        for visit_idx, (layer, loop_pass) in enumerate(model.visits):
            model.expert_layers.load(layer)
            loaded = model.expert_layers[layer]
            if loaded.gate_up.dtype != torch.bfloat16:
                loaded.gate_up = loaded.gate_up.to(torch.bfloat16)
            if loaded.down.dtype != torch.bfloat16:
                loaded.down = loaded.down.to(torch.bfloat16)
            del loaded

            # Update loop-boundary host metadata before staging/prefetching this visit's micro-batches.
            if layer == config.loop_start:
                for st in mb_states:
                    if loop_pass == 0:
                        st["before_loop"] = (st["hidden"], list(st["blocks"]))
                    else:
                        prev_b = st["blocks"][len(st["before_loop"][1]) + 1 :]
                        st["previous_pass"] = (prev_b, st["hidden"])
                    st["hidden"] = st["before_loop"][0]
                    st["blocks"] = list(st["before_loop"][1])
            if layer == config.loop_end:
                for st in mb_states:
                    st["previous_pass"] = None
                    st["before_loop"] = None
            for st in mb_states:
                _refresh_free_host(st)
            need_loop_msg = config.is_loop_layer(layer) and loop_pass > 0
            is_boundary = config.is_block_boundary(layer)

            if not dense_only:
                assert h_gu_triu is not None and h_dn_triu is not None
                assert tok_counts is not None and w_sum is not None and w2_sum is not None
                assert union_counts is not None
                h_gu_triu.zero_()
                h_dn_triu.zero_()
                tok_counts.zero_()
                w_sum.zero_()
                w2_sum.zero_()
                for uc in union_counts.values():
                    uc.zero_()
            attn_sums: dict[str, torch.Tensor] = {}
            active_tok_slice = [0, 0]
            active_batch_ref: list[PackedBatch | None] = [None]

            yaqa_hit_gpu = torch.zeros((), dtype=torch.int64, device=device) if yaqa_w is not None else None
            yaqa_total_rows = [0]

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

                # Vectorized expert usage/weight moments with explicit output_size (zero GPU sync).
                counts_e = (offsets[1:] - offsets[:-1]).to(torch.int64)
                tok_counts.add_(counts_e.to(torch.float64))
                exp_ids = torch.repeat_interleave(exp_arange, counts_e, output_size=flat_w.numel())
                flat_w_d = flat_w.double()
                w_sum.index_add_(0, exp_ids, flat_w_d)
                w2_sum.index_add_(0, exp_ids, flat_w_d.square())
                cur_batch = active_batch_ref[0]
                if cur_batch is not None and union_counts is not None:
                    accumulate_mtp_union_counts(
                        perm,
                        exp_ids,
                        topk,
                        num_experts,
                        cur_batch.doc_starts,
                        cur_batch.lengths,
                        union_counts,
                    )

                if yaqa_w is not None:
                    s0, s1 = active_tok_slice
                    tok_idx = perm.long() // topk
                    # On-device join by exact (visit, token, expert_id) — zero offsets.tolist() or .cpu() fence!
                    gu_raw_g = yaqa_w["gate_up_sqrt_alpha"][visit_idx, s0:s1].to(device=device, dtype=torch.float32)
                    if "chosen_experts" in yaqa_w:
                        y_ch_g = yaqa_w["chosen_experts"][visit_idx, s0:s1].to(device=device, dtype=torch.int64)
                        matches = y_ch_g[tok_idx] == exp_ids[:, None]  # [t_mb*topk, topk]
                        hit = matches.any(dim=-1)
                        slot_match = matches.to(torch.int64).argmax(dim=-1)
                        matched_val = gu_raw_g[tok_idx, slot_match]
                        fallback_val = gu_raw_g.mean(dim=-1)[tok_idx]
                        gu_scale = torch.where(hit, matched_val, fallback_val)
                        assert yaqa_hit_gpu is not None
                        yaqa_hit_gpu.add_(hit.sum())
                        yaqa_total_rows[0] += hit.numel()
                    else:
                        gu_scale = gu_raw_g.reshape(-1)[perm.long()]
                    dn_scale = (
                        yaqa_w["down_sqrt_alpha"][visit_idx, s0:s1].to(device=device, dtype=torch.float32)[tok_idx]
                        * flat_w
                    )
                else:
                    gu_scale = flat_w
                    dn_scale = flat_w

                # Fused upper-triangular grouped SYRK: TF32 tensor-core dot with FP32 accumulate,
                # 2x fewer FLOPs, zero offsets.tolist() sync, zero intermediate [M, D] gather buffer.
                grouped_syrk_triu(
                    inputs_bf16,
                    gu_scale,
                    perm,
                    offsets,
                    topk=topk,
                    gather=True,
                    out=h_gu_triu,
                    accumulate=True,
                    allow_tf32=True,
                )
                grouped_syrk_triu(
                    activated_bf16,
                    dn_scale,
                    perm,
                    offsets,
                    topk=topk,
                    gather=False,
                    out=h_dn_triu,
                    accumulate=True,
                    allow_tf32=True,
                )

            # Bounded 2-slot CUDA-event staging ring prevents unbounded in-flight GPU buffers
            # if Python submission runs ahead of GPU compute or D2H copies.
            h2d_slot_events = [torch.cuda.Event(), torch.cuda.Event()] if sb_prefetch else None
            h2d_slot_used = [False, False]
            d2h_slot_events = [torch.cuda.Event(), torch.cuda.Event()] if sb_prefetch else None
            d2h_slot_used = [False, False]

            prefetched = None
            if sb_prefetch and mb_states:
                with torch.cuda.stream(copy_stream):
                    prefetched = _stage_to_device(mb_states[0], need_loop_msg, non_blocking=True)

            for st_idx, st in enumerate(mb_states):
                active_tok_slice[0], active_tok_slice[1] = st["tok_start"], st["tok_end"]
                batch = st["batch"]
                active_batch_ref[0] = batch
                hidden_cpu = st["hidden"]
                cur_slot = st_idx & 1

                if sb_prefetch:
                    compute_stream = torch.cuda.current_stream(device)
                    compute_stream.wait_stream(copy_stream)
                    hidden, blocks, blocks_buf, prev_b, prev_b_buf, prev_h = prefetched
                    prefetched = None
                    hidden.record_stream(compute_stream)
                    if blocks_buf is not None:
                        blocks_buf.record_stream(compute_stream)
                    if prev_b_buf is not None:
                        prev_b_buf.record_stream(compute_stream)
                    if prev_h is not None:
                        prev_h.record_stream(compute_stream)
                    if st_idx + 1 < len(mb_states):
                        next_slot = (st_idx + 1) & 1
                        if h2d_slot_used[next_slot]:
                            h2d_slot_events[next_slot].synchronize()
                        with torch.cuda.stream(copy_stream):
                            prefetched = _stage_to_device(mb_states[st_idx + 1], need_loop_msg, non_blocking=True)
                else:
                    hidden, blocks, blocks_buf, prev_b, prev_b_buf, prev_h = _stage_to_device(
                        st, need_loop_msg, non_blocking=False
                    )

                messages = None
                if need_loop_msg:
                    messages = loop_messages_fp32(model, prev_b, prev_h, layer - config.loop_start)
                    del prev_b, prev_b_buf, prev_h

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
                del hidden, blocks, blocks_buf, messages
                if sb_prefetch:
                    h2d_slot_events[cur_slot].record(compute_stream)
                    h2d_slot_used[cur_slot] = True

                dst_hidden = _pop_or_alloc_host_buf(st)
                if sb_prefetch and dst_hidden.is_pinned():
                    if d2h_slot_used[cur_slot]:
                        d2h_slot_events[cur_slot].synchronize()
                    d2h_stream.wait_stream(compute_stream)
                    with torch.cuda.stream(d2h_stream):
                        dst_hidden.copy_(new_hidden, non_blocking=True)
                    new_hidden.record_stream(d2h_stream)
                    d2h_slot_events[cur_slot].record(d2h_stream)
                    d2h_slot_used[cur_slot] = True
                else:
                    dst_hidden.copy_(new_hidden, non_blocking=False)
                del new_hidden
                st["hidden"] = dst_hidden
                # Only block-boundary layers append the visit's input hidden state to blocks.
                if is_boundary:
                    st["blocks"].append(hidden_cpu)

            if sb_prefetch:
                copy_stream.synchronize()
                d2h_stream.synchronize()

            if not dense_only:
                assert gu_stage is not None and dn_stage is not None
                assert tok_stage is not None and w_stage is not None and w2_stage is not None
                assert union_counts is not None and union_stage is not None
                # Enqueue all visit-export D2H copies into reusable pinned buffers and wait ONCE.
                non_blk = use_prefetch and gu_stage.is_pinned()
                gu_stage.copy_(h_gu_triu, non_blocking=non_blk)
                dn_stage.copy_(h_dn_triu, non_blocking=non_blk)
                tok_stage.copy_(tok_counts, non_blocking=non_blk)
                w_stage.copy_(w_sum, non_blocking=non_blk)
                w2_stage.copy_(w2_sum, non_blocking=non_blk)
                for k_sz in MTP_UNION_BATCH_SIZES:
                    union_stage[k_sz].copy_(union_counts[k_sz], non_blocking=non_blk)
                if non_blk:
                    torch.cuda.current_stream(device).synchronize()
                if in_ram_moments:
                    if layer not in host_moments:
                        hm_entry = {
                            "gate_up_triu": torch.empty(gu_stage.shape, dtype=gu_stage.dtype).copy_(gu_stage),
                            "down_triu": torch.empty(dn_stage.shape, dtype=dn_stage.dtype).copy_(dn_stage),
                            "tokens": torch.empty(tok_stage.shape, dtype=tok_stage.dtype).copy_(tok_stage),
                            "weight": torch.empty(w_stage.shape, dtype=w_stage.dtype).copy_(w_stage),
                            "weight_squared": torch.empty(w2_stage.shape, dtype=w2_stage.dtype).copy_(w2_stage),
                        }
                        for k_sz in MTP_UNION_BATCH_SIZES:
                            hm_entry[f"union_k{k_sz}"] = torch.empty(
                                union_stage[k_sz].shape, dtype=union_stage[k_sz].dtype
                            ).copy_(union_stage[k_sz])
                        host_moments[layer] = hm_entry
                    else:
                        acc = host_moments[layer]
                        acc["gate_up_triu"].add_(gu_stage)
                        acc["down_triu"].add_(dn_stage)
                        acc["tokens"].add_(tok_stage)
                        acc["weight"].add_(w_stage)
                        acc["weight_squared"].add_(w2_stage)
                        for k_sz in MTP_UNION_BATCH_SIZES:
                            acc[f"union_k{k_sz}"].add_(union_stage[k_sz])
                else:
                    payload = {
                        "gate_up_triu": gu_stage,
                        "down_triu": dn_stage,
                        "tokens": tok_stage,
                        "weight": w_stage,
                        "weight_squared": w2_stage,
                    }
                    for k_sz in MTP_UNION_BATCH_SIZES:
                        payload[f"union_k{k_sz}"] = union_stage[k_sz]
                    _add_packed_moments_file(out_directory / f"layer{layer:02d}.moments.safetensors", payload)
            attn_cpu = {k: v.double().cpu() for k, v in attn_sums.items()}
            del attn_sums
            if in_ram_moments:
                if layer not in host_attn:
                    host_attn[layer] = attn_cpu
                else:
                    acc_a = host_attn[layer]
                    for k, v in attn_cpu.items():
                        if k in acc_a:
                            acc_a[k].add_(v)
                        else:
                            acc_a[k] = v
                    del attn_cpu
            else:
                _add_packed_moments_file(out_directory / f"layer{layer:02d}.attention.safetensors", attn_cpu)
                del attn_cpu
            if not resident:
                model.expert_layers.drop()
            if (visit_idx + 1) % 6 == 0 or visit_idx == len(model.visits) - 1:
                m_str = (
                    f", yaqa_expert_match={100.0 * int(yaqa_hit_gpu.item()) / max(yaqa_total_rows[0], 1):.2f}%"
                    if yaqa_w is not None and yaqa_hit_gpu is not None and yaqa_total_rows[0] > 0
                    else ""
                )
                peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                print(
                    f"super-batch {sb_idx + 1}/{len(super_batches)} visit {visit_idx + 1}/{len(model.visits)} "
                    f"(layer {layer}), {time.time() - started:.0f} s, peak {peak_gb:.2f} GB{m_str}",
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
        del mb_states
        pinned_arena.clear()

    del h_gu_triu, h_dn_triu, tok_counts, w_sum, w2_sum, union_counts
    del gu_stage, dn_stage, tok_stage, w_stage, w2_stage, union_stage

    if in_ram_moments:
        t_flush = time.time()
        for layer in sorted(host_moments):
            _add_packed_moments_file(
                out_directory / f"layer{layer:02d}.moments.safetensors",
                host_moments.pop(layer),
            )
        for layer in sorted(host_attn):
            _add_packed_moments_file(
                out_directory / f"layer{layer:02d}.attention.safetensors",
                host_attn.pop(layer),
            )
        print(f"Flushed in-RAM moments to {out_directory} in {time.time() - t_flush:.1f}s", flush=True)

    save_file({"final": final_moments}, out_directory / "final.safetensors")
    union_batches = {str(k): int(sum(len(d) // k for d in documents)) for k in MTP_UNION_BATCH_SIZES}
    joined = "\n".join(" ".join(map(str, d)) for d in documents)
    cfg_p = (checkpoint_dir / "config.json") if checkpoint_dir is not None else None
    ckpt_p = (checkpoint_dir / CHECKPOINT_FILE) if checkpoint_dir is not None else None
    manifest = {
        "format": "packed_moments_v2",
        "dense_only": dense_only,
        "resident": resident,
        "in_ram_moments": in_ram_moments,
        "yaqa_weighted": yaqa_weighted,
        "num_layers": int(config.num_layers),
        "num_experts": int(config.experts),
        "intermediate_size": int(config.expert_intermediate_size),
        "tokens": sum(map(len, documents)),
        "documents": len(documents),
        "text_sha256": hashlib.sha256(joined.encode()).hexdigest(),
        "checkpoint_sha256": _sha256_file_stream(ckpt_p) if (ckpt_p is not None and ckpt_p.is_file()) else None,
        "config_sha256": _sha256_file_stream(cfg_p) if (cfg_p is not None and cfg_p.is_file()) else None,
        "checkpoint_size": int(ckpt_p.stat().st_size) if (ckpt_p is not None and ckpt_p.is_file()) else None,
        "settings": asdict(model.settings),
        "cut": list(cut_specs or []),
        "union_batches": union_batches,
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
    cut_specs: list[str] | None = None,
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
    joined = "\n".join(" ".join(map(str, d)) for d in documents)
    cfg_p_d = directory / "config.json"
    ckpt_p_d = directory / CHECKPOINT_FILE
    manifest = {
        "format": "packed_moments_v1",
        "dense_only": True,
        "resident": True,
        "yaqa_weighted": False,
        "num_layers": int(config.num_layers),
        "num_experts": int(config.experts),
        "intermediate_size": int(config.expert_intermediate_size),
        "tokens": total_tokens,
        "documents": len(documents),
        "text_sha256": hashlib.sha256(joined.encode()).hexdigest(),
        "checkpoint_sha256": _sha256_file_stream(ckpt_p_d) if ckpt_p_d.is_file() else None,
        "config_sha256": _sha256_file_stream(cfg_p_d) if cfg_p_d.is_file() else None,
        "checkpoint_size": int(ckpt_p_d.stat().st_size) if ckpt_p_d.is_file() else None,
        "settings": asdict(model.settings),
        "cut": list(cut_specs or []),
        "seconds": round(time.time() - started, 1),
    }
    (out_directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest

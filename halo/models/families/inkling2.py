"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.hardware import current_device
from halo.kernels.block_residual import (
    block_attention_residual_eager,
    fused_block_attention_residual,
    fused_block_residual_enabled,
)
from halo.kernels.fused_glu import GluCombine
from halo.kernels.short_conv import (
    fused_dynamic_short_conv,
    fused_short_conv_enabled,
    fused_static_short_conv,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states in fp32. On CUDA (when enabled), streams native block
    states through the fused Triton kernel without materializing fp32 stacked or normalized planes; otherwise falls
    back to two plain fp32 matmuls."""
    if partial_block_states.is_cuda and fused_block_residual_enabled():
        return fused_block_attention_residual(block_states, partial_block_states, self.query, eps=self.norm.eps)
    return block_attention_residual_eager(
        block_states, partial_block_states, self.query, eps=self.norm.eps, compute_dtype=torch.float32
    )


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, streaming through the fused Triton block-residual kernel on CUDA without materializing the
    fp32 stacked/normalized planes."""
    queries = self.query[loop_layer_idx]
    if partial_block_states.is_cuda and fused_block_residual_enabled():
        return torch.stack(
            fused_block_attention_residual(block_states, partial_block_states, queries, eps=self.norm.eps), dim=-2
        )
    return torch.stack(
        block_attention_residual_eager(
            block_states, partial_block_states, queries, eps=self.norm.eps, compute_dtype=torch.float32
        ),
        dim=-2,
    )


def _softcapped_swiglu_forward(upstream):
    """Route Inkling-2 / Inkling-2-Mini's ``SoftcappedSwiGLU(gate, up)`` through Halo's fused Triton softcapped
    SwiGLU kernel on CUDA (avoiding fp32 intermediate OOMs on both EP1 single-GPU and EP paths)."""

    @functools.wraps(upstream)
    def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and up.is_cuda:
            combine = getattr(self, "_halo_softcapped_combine", None)
            if combine is None:
                gate_cap = getattr(getattr(self, "gate_softcap", None), "softcap", None)
                up_cap = getattr(getattr(self, "up_softcap", None), "softcap", None)
                try:
                    combine = GluCombine.softcapped_silu(gate_cap, up_cap)
                except ValueError:
                    return upstream(self, gate, up)
                self._halo_softcapped_combine = combine
            return combine(gate, up)
        return upstream(self, gate, up)

    return forward


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _positions_from_seq_idx(seq_idx: torch.Tensor) -> torch.Tensor:
    """Per-document local token positions ``[B, T]`` derived from document-ID tensor ``seq_idx`` with zero host sync."""
    seq_2d = seq_idx.unsqueeze(0) if seq_idx.dim() == 1 else seq_idx
    starts = F.pad(seq_2d[:, 1:] != seq_2d[:, :-1], (1, 0), value=True)
    idx = torch.arange(seq_2d.shape[-1], device=seq_2d.device, dtype=torch.int64)
    doc_start = torch.where(starts, idx, 0).cummax(dim=-1).values
    return (idx - doc_start).to(torch.int32)


class _ZeroSafeWeightedSum(torch.autograd.Function):
    """Computes ``(windows * weights).sum(-1)`` while zeroing backward products on inactive (``grad_out == 0``)
    tokens so a NaN in another packed document cannot poison shared weight gradients via ``0 * NaN``."""

    @staticmethod
    def forward(ctx, windows: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(windows, weights)
        return (windows * weights).sum(-1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        windows, weights = ctx.saved_tensors
        g = grad_out.unsqueeze(-1)
        active = g != 0
        grad_windows = torch.where(active, g * weights, 0.0) if ctx.needs_input_grad[0] else None
        grad_weights = torch.where(active, g * windows, 0.0) if ctx.needs_input_grad[1] else None
        return grad_windows, grad_weights


def _short_convolution_forward(upstream):
    """On CUDA without a KV cache, ``seq_idx``, or an Accelerate hook on ``conv1d``, run the fused document-isolated
    Triton short conv directly (avoiding host-syncing ``crossing_taps``); otherwise keep the eager/upstream path (and
    packed leak subtraction on CPU)."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        conv_hook = getattr(self.conv1d, "_hf_hook", None)
        has_seq_idx = kwargs.get("seq_idx") is not None
        if (
            cache is None
            and cache_offset == 0
            and conv_hook is None
            and not has_seq_idx
            and hidden_states.is_cuda
            and fused_short_conv_enabled()
        ):
            positions = getattr(self, "document_positions", None)
            return fused_static_short_conv(
                hidden_states, self.conv1d.weight.squeeze(1), self.conv1d.bias, positions, conv_mask
            )
        if cache is not None or has_seq_idx:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        taps = _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        if conv_hook is not None:
            conv_hook.pre_forward(self.conv1d)
        try:
            input_dtype = hidden_states.dtype
            residual = hidden_states.float()
            context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
            weight = self.conv1d.weight.squeeze(1)
            out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
            # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
            for lag, tokens in taps:
                leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
                out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
            out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
            return out.to(input_dtype)
        finally:
            if conv_hook is not None:
                conv_hook.post_forward(self.conv1d, ())

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On CUDA without a KV cache, run the fused document-isolated Triton dynamic short conv (keeping ``weight_proj``
    in native autograd/PEFT and honoring both ``document_positions`` and ``seq_idx`` without host-syncing
    ``crossing_taps``); otherwise isolate document boundaries eagerly (since upstream ignores ``seq_idx``)."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        seq_idx = kwargs.get("seq_idx")
        doc_positions = getattr(self, "document_positions", None)
        seq_positions = None if seq_idx is None else _positions_from_seq_idx(seq_idx)
        if doc_positions is not None and seq_positions is not None:
            combined_positions = torch.minimum(
                doc_positions.to(dtype=torch.int32, device=seq_positions.device).expand_as(seq_positions),
                seq_positions,
            )
        else:
            combined_positions = seq_positions if seq_positions is not None else doc_positions

        if cache is None and cache_offset == 0 and hidden_states.is_cuda and fused_short_conv_enabled():
            batch_size, seq_len, _ = hidden_states.shape
            dynamic_weights = self.weight_proj(dynamic_input).view(
                batch_size, seq_len, self.num_heads, self.conv_kernel_size
            )
            return fused_dynamic_short_conv(
                hidden_states, dynamic_weights, self.static_weight, combined_positions, conv_mask
            )

        need_isolation = (
            False
            if cache is not None
            else (True if seq_positions is not None else bool(_layer_crossing_taps(self, hidden_states)))
        )
        if not need_isolation:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        assert combined_positions is not None
        positions = combined_positions.to(device=hidden_states.device)
        if positions.dim() == 1:
            positions = positions.unsqueeze(0)
        reach = positions[:, :, None] >= torch.arange(kernel_size, device=positions.device)
        reach_5d = reach[:, :, None, None, :]
        weights = torch.where(reach_5d, weights, 0.0)

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        windows = torch.where(reach_5d, windows, 0.0)
        out = _ZeroSafeWeightedSum.apply(windows, weights).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    if hasattr(modeling, f"{prefix}SoftcappedSwiGLU"):
        glu_cls = cls("SoftcappedSwiGLU")
        patch_layer_forward(glu_cls, _softcapped_swiglu_forward(glu_cls.forward))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)


def warm_inkling2_kernels(model: torch.nn.Module, *, dtype: torch.dtype | None = None) -> None:
    """Warm Inkling 2 and Inkling-2-Mini's fused short-convolution and block/message-attention-residual Triton kernels
    (fwd + bwd) for each unique resident CUDA layout (plus CPU-loaded modules onto the local CUDA device when ``dtype``
    is provided). Rank-local; fenced by the caller."""
    warm_sc = fused_short_conv_enabled()
    warm_br = fused_block_residual_enabled()
    if not (warm_sc or warm_br):
        return
    static_layouts: set[tuple] = set()
    dynamic_layouts: set[tuple] = set()
    residual_layouts: set[tuple] = set()
    block_res_count = 0

    static_classes = (
        inkling2_modeling.Inkling2ShortConvolution,
        inkling2_loop_modeling.Inkling2LoopShortConvolution,
    )
    dynamic_classes = (
        inkling2_modeling.Inkling2DynamicShortConvolution,
        inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
    )
    block_res_classes = (
        inkling2_modeling.Inkling2BlockAttentionResidual,
        inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    )
    msg_res_class = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual

    def _target_device(tensor: torch.Tensor) -> torch.device | None:
        if tensor.device.type == "cuda":
            return tensor.device
        if tensor.device.type == "cpu" and dtype is not None:
            dev = current_device()
            return dev if dev.type == "cuda" else None
        return None

    for module in model.modules():
        if warm_sc and isinstance(module, static_classes):
            dev = _target_device(module.conv1d.weight)
            if dev is not None:
                channels, _, kernel_size = module.conv1d.weight.shape
                has_bias = module.conv1d.bias is not None
                for act_dtype in {module.conv1d.weight.dtype, dtype} - {None}:
                    for conv_dtype in {module.conv1d.weight.dtype, act_dtype}:
                        static_layouts.add((dev, act_dtype, conv_dtype, has_bias, channels, kernel_size))
        elif warm_sc and isinstance(module, dynamic_classes):
            dev = _target_device(module.static_weight)
            if dev is not None:
                kernel_size, channels = module.static_weight.shape
                proj_dtype = getattr(getattr(module, "weight_proj", None), "weight", None)
                proj_dtype = None if proj_dtype is None else proj_dtype.dtype
                for act_dtype in {proj_dtype, module.static_weight.dtype, dtype} - {None}:
                    for static_dtype in {module.static_weight.dtype, act_dtype}:
                        dynamic_layouts.add((dev, act_dtype, static_dtype, module.num_heads, channels, kernel_size))
        elif warm_br and isinstance(module, block_res_classes):
            block_res_count += 1
            dev = _target_device(module.query)
            if dev is not None:
                q_shape = tuple(module.query.shape)
                for act_dtype in {module.query.dtype, dtype} - {None}:
                    for q_dtype in {module.query.dtype, act_dtype}:
                        residual_layouts.add((dev, act_dtype, q_dtype, q_shape))
        elif warm_br and isinstance(module, msg_res_class):
            block_res_count += 1
            dev = _target_device(module.query)
            if dev is not None:
                q_shape = tuple(module.query.shape[1:])
                for act_dtype in {module.query.dtype, dtype} - {None}:
                    for q_dtype in {module.query.dtype, act_dtype}:
                        residual_layouts.add((dev, act_dtype, q_dtype, q_shape))

    if not (static_layouts or dynamic_layouts or residual_layouts):
        return

    with torch.inference_mode(False), torch.enable_grad():
        for dev, act_dtype, conv_dtype, has_bias, channels, kernel_size in sorted(static_layouts, key=str):
            pos = torch.arange(4, device=dev, dtype=torch.int32).unsqueeze(0)
            mask = torch.ones((1, 4), device=dev, dtype=torch.bool)
            for weight_trains in (True, False):
                x = torch.zeros((1, 4, channels), device=dev, dtype=act_dtype, requires_grad=True)
                w = torch.zeros((channels, kernel_size), device=dev, dtype=conv_dtype, requires_grad=weight_trains)
                b = (
                    torch.zeros((channels,), device=dev, dtype=conv_dtype, requires_grad=weight_trains)
                    if has_bias
                    else None
                )
                for cm in (None, mask):
                    out = fused_static_short_conv(x, w, b, pos, cm)
                    out.sum().backward()
                    x.grad = w.grad = None
                    if b is not None:
                        b.grad = None

        for dev, act_dtype, static_dtype, num_heads, channels, kernel_size in sorted(dynamic_layouts, key=str):
            pos = torch.arange(4, device=dev, dtype=torch.int32).unsqueeze(0)
            mask = torch.ones((1, 4), device=dev, dtype=torch.bool)
            for static_trains in (True, False):
                x = torch.zeros((1, 4, channels), device=dev, dtype=act_dtype, requires_grad=True)
                dyn = torch.zeros((1, 4, num_heads, kernel_size), device=dev, dtype=act_dtype, requires_grad=True)
                sw = torch.zeros((kernel_size, channels), device=dev, dtype=static_dtype, requires_grad=static_trains)
                for cm in (None, mask):
                    out = fused_dynamic_short_conv(x, dyn, sw, pos, cm)
                    out.sum().backward()
                    x.grad = dyn.grad = sw.grad = None

        s_fin_modes = (0, 2, 9) if block_res_count > 8 else (0, 2)
        for dev, act_dtype, q_dtype, q_shape in sorted(residual_layouts, key=str):
            hidden_size = q_shape[-1]
            for query_trains in (True, False):
                q = torch.zeros(q_shape, device=dev, dtype=q_dtype, requires_grad=query_trains)
                p = torch.zeros((1, 4, hidden_size), device=dev, dtype=act_dtype, requires_grad=True)
                for s_fin in s_fin_modes:
                    b = torch.zeros((1, 4, s_fin, hidden_size), device=dev, dtype=act_dtype, requires_grad=True)
                    outs = fused_block_attention_residual(b, p, q)
                    sum(o.sum() for o in outs).backward()
                    b.grad = p.grad = q.grad = None

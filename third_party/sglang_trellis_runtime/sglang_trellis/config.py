# SPDX-License-Identifier: Apache-2.0
"""Inkling-2-Mini text architecture config parsed from HuggingFace config.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

L2_CLIP_NORM_EPSILON: float = 1e-6
ROUTER_WEIGHT_SUM_EPSILON: float = 1e-20


@dataclass(frozen=True)
class Inkling2Config:
    hidden_size: int
    num_layers: int
    vocabulary_size: int
    unpadded_vocabulary_size: int
    query_heads: int
    key_value_heads: int
    head_size: int
    relative_state_size: int
    relative_extent: int
    sliding_window: int
    log_scaling_floor: int
    log_scaling_alpha: float
    rms_norm_epsilon: float
    query_key_clip: float
    relative_clip: float
    key_value_convolution_taps: int
    final_logit_cap: float
    layers_per_block: int
    experts: int
    experts_per_token: int
    expert_intermediate_size: int
    gate_cap: float
    up_cap: float
    route_scale: float
    loop_start: int
    loop_end: int
    loop_passes: int
    loop_gate_rank: int
    sliding_layers: frozenset[int]
    end_of_sequence_token: int

    @property
    def gqa_group(self) -> int:
        return self.query_heads // self.key_value_heads

    def is_sliding(self, layer_index: int) -> bool:
        return layer_index in self.sliding_layers

    def is_block_boundary(self, layer_index: int) -> bool:
        return (layer_index % self.layers_per_block) == 0

    def is_loop_layer(self, layer_index: int) -> bool:
        return self.loop_start <= layer_index < self.loop_end

    def visit_order(self, num_passes: int | None = None) -> list[tuple[int, int]]:
        """Return (physical_layer, pass_idx) order; num_passes<3 enables Loop Drafting."""
        passes = self.loop_passes if num_passes is None else num_passes
        order: list[tuple[int, int]] = [(i, 0) for i in range(self.loop_start)]
        for p in range(passes):
            order.extend((i, p) for i in range(self.loop_start, self.loop_end))
        order.extend((i, 0) for i in range(self.loop_end, self.num_layers))
        return order

    def global_visit_indices(self) -> list[int]:
        """Visit indices (out of 48) that use global attention (8 visits in Inkling-2-Mini)."""
        return [v for v, (layer, _) in enumerate(self.visit_order()) if not self.is_sliding(layer)]

    @classmethod
    def from_json_file(cls, path: Path | str) -> "Inkling2Config":
        raw = json.loads(Path(path).read_bytes().decode("utf-8"))
        t = raw["text_config"]
        lp = t["loop_config"]
        return cls(
            hidden_size=int(t["hidden_size"]),
            num_layers=int(t["num_hidden_layers"]),
            vocabulary_size=int(t["vocab_size"]),
            unpadded_vocabulary_size=int(t["unpadded_vocab_size"]),
            query_heads=int(t["num_attention_heads"]),
            key_value_heads=int(t["num_key_value_heads"]),
            head_size=int(t["head_dim"]),
            relative_state_size=int(t["d_rel"]),
            relative_extent=int(t["rel_extent"]),
            sliding_window=int(t["sliding_window_size"]),
            log_scaling_floor=int(t["log_scaling_n_floor"]),
            log_scaling_alpha=float(t["log_scaling_alpha"]),
            rms_norm_epsilon=float(t["rms_norm_eps"]),
            query_key_clip=float(t["qk_l2_clip_threshold"]),
            relative_clip=float(t["rel_l2_clip_threshold"]),
            key_value_convolution_taps=int(t["sconv_kernel_size"]),
            final_logit_cap=float(t["final_logit_softcapping"]),
            layers_per_block=int(t["n_layers_per_attn_res_block"]),
            experts=int(t["n_routed_experts"]),
            experts_per_token=int(t["num_experts_per_tok"]),
            expert_intermediate_size=int(t["intermediate_size"]),
            gate_cap=float(t["mlp_gate_softcap"]),
            up_cap=float(t["mlp_up_softcap"]),
            route_scale=float(t["route_scale"]),
            loop_start=int(lp["core_start"]),
            loop_end=int(lp["core_end"]),
            loop_passes=int(lp["num_passes"]),
            loop_gate_rank=int(lp["gate_rank"]),
            sliding_layers=frozenset(int(x) for x in t["local_layer_ids"]),
            end_of_sequence_token=int(raw["eos_token_id"]),
        )

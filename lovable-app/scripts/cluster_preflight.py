#!/usr/bin/env python3
"""Halo Cluster, Parallelism & VRAM Preflight Planner.

Mirrors Halo's exact config-time refusal rules from:
- ``halo/distributed/parallelism_rules.py`` (``SUPPORTED_AXIS_SETS``, ``AXIS_SET_MECHANISMS``,
  single-domain multi-group EP refusal, PP/TP/ETP/CP/HSDP/FSDP composition gates,
  cross-domain ``full_determinism`` refusal)
- ``halo/distributed/parallelism_config.py`` (NVLink domain resolution, topology math,
  ``frozen_quantized_experts`` requirements)
- ``halo/distributed/group_layout.py`` (``NodeLocalLayout``, ``CrossNodeLayout``)
- ``halo/distributed/expert_parallel/deepep/capacity.py`` (DeepEP V1 ``legacy`` backend
  limits, cross-node GIN token ceiling)
- ``halo/kernels/lowp/spec.py`` (``lowp_precision`` validation)
- ``halo/models/attention/sdpa_flex_sliding.py`` & ``agent-docs/models/`` (family compatibility,
  ``sdpa_flex_sliding``, ``inkling2_relative_flex``, and ``synHalo1`` kernel toggles)

Also exports ``lovable-app/src/halo_rules.json`` so the HaloLens Lovable frontend enforces
the identical ruleset in-browser.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

PPSchedule = Literal["1f1b", "gpipe"]
EPScope = Literal["auto", "node", "global"]
EPBufferBackend = Literal["auto", "elastic", "legacy"]
LowpPrecision = Literal["bf16", "fp8", "fp4", "mxfp4"]
LauncherType = Literal["halo_launch", "torchrun", "accelerate"]
RolloutBackend = Literal["none", "modal", "baseten"]

PP_DEFAULT_SCHEDULE: PPSchedule = "1f1b"
VALID_PP_SCHEDULES = ("1f1b", "gpipe")
VALID_EP_SCOPES = ("auto", "node", "global")
VALID_EP_BUFFER_BACKENDS = ("auto", "elastic", "legacy")
VALID_LOWP_PRECISIONS = ("bf16", "fp8", "fp4", "mxfp4")

# Exact constants from halo/distributed/expert_parallel/deepep/capacity.py
DEEPEP_V1_MAX_NVL_PEERS = 8
DEEPEP_V1_CONFIG_RANKS: frozenset[int] = frozenset({2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 144, 160})
GIN_MAX_TOKENS_PER_RANK = 8192


@dataclass(frozen=True)
class Axis:
    """A Halo model-sharding axis."""

    name: str
    flag: str
    size_field: str


AXES: tuple[Axis, ...] = (
    Axis("pp", "pipeline_parallel_size", "pp_size"),
    Axis("ep", "expert_parallel_size", "ep_size"),
    Axis("etp", "expert_tensor_parallel_size", "expert_tp_size"),
    Axis("tp", "tensor_parallel_size", "tp_size"),
    Axis("cp", "context_parallel_size", "cp_size"),
)

# Exact ALLOWLIST from halo/distributed/parallelism_rules.py
SUPPORTED_AXIS_SETS: frozenset[frozenset[str]] = frozenset(
    map(
        frozenset,
        (
            (),  # plain data parallelism (FSDP2 / DDP)
            ("ep",),
            ("etp",),  # pure ETP (ep_size == 1): expert FFN sharded, experts replicated
            ("tp",),
            ("cp",),
            ("pp",),
            ("ep", "tp"),
            ("ep", "cp"),
            ("ep", "etp"),
            ("pp", "ep"),
            ("pp", "etp"),
        ),
    )
)

# Exact refusal explanations from halo/distributed/parallelism_rules.py
AXIS_SET_MECHANISMS: dict[frozenset[str], str] = {
    frozenset({"tp", "cp"}): (
        "TP and CP would partition the same ranks twice: both groups are contiguous rank blocks, so "
        "at tensor_parallel_size == context_parallel_size a rank's TP partners ARE its CP partners, "
        "required to hold the same tokens (TP) and different sequence chunks (CP) at once. Ulysses "
        "also redistributes attention over HEADS, of which TP has already left this rank only "
        "num_attention_heads / tensor_parallel_size. Use EP+TP or EP+CP."
    ),
    frozenset({"etp", "cp"}): (
        "expert-TP partners hold shards of one expert and must see the SAME tokens — the expert-TP all-reduce "
        "sums their outputs element-wise in token space — but CP hands each rank a different sequence "
        "chunk, so that sum would add unrelated tokens. Drop one of the two."
    ),
    frozenset({"tp", "etp"}): (
        "attention TP and expert TP would shard the same ranks along two different axes. Use EP+TP "
        "(attention sharded, experts distributed) or pure ETP (expert FFN sharded)."
    ),
    frozenset({"pp", "tp"}): (
        "PP+TP needs at least 2 nodes to launch at all (a stage must be whole NVLink domains), and it "
        "excludes dense families with replicated_with_grad_allreduce hooks (e.g., Qwen3 q_norm/k_norm). "
        "Use PP+EP, or TP inside a single stage-less job."
    ),
    frozenset({"pp", "cp"}): (
        "the pipeline loss normalizer is already stage-wide and carries no cancelling x "
        "context_parallel_size factor, so every gradient would come out context_parallel_size x too "
        "small with no error raised. Use PP without CP, or CP without PP."
    ),
    frozenset({"pp", "ep", "etp"}): (
        "the expert-TP all-reduce of the MoE input and routing-weight gradients runs inside every "
        "microbatch backward and interleaves with DeepEP combine at expert_parallel_size > 1, where "
        "orderings are not guaranteed to agree across ranks. Use PP+EP or PP+ETP, not all three."
    ),
    frozenset({"pp", "ep", "tp"}): (
        "the deferred cross-replica expert sweep needs FSDP to shard non-expert params over the EP "
        "group (1-D mesh), while EP+TP shards them over the 2-D (dp, tp) mesh — the two contracts "
        "cannot both hold. Use PP+EP."
    ),
    frozenset({"pp", "ep", "cp"}): (
        "under PP the expert gradients are synced by the deferred post-backward sweep whose divisor "
        "counts every rank of the stage as a distinct DP replica, not CP sequence shards, making "
        "expert gradients context_parallel_size x too small. Use PP+EP without CP."
    ),
    frozenset({"ep", "tp", "etp"}): (
        "attention TP and expert TP cannot both shard the EP group. Use EP+TP or EP+ETP."
    ),
}


@dataclass(frozen=True)
class GPUSpec:
    """GPU hardware preset for VRAM and kernel preflight estimation."""

    id: str
    display_name: str
    architecture: str
    compute_capability: str
    vram_gb: float
    usable_vram_gib: float
    nvlink_bw_gbps: int
    supports_fp4_mma: bool
    supports_fa4: bool
    supports_synhalo1: bool


GPU_SPECS: dict[str, GPUSpec] = {
    "B300": GPUSpec(
        id="B300",
        display_name="NVIDIA B300 SXM (288 GB)",
        architecture="Blackwell Ultra",
        compute_capability="SM100",
        vram_gb=288.0,
        usable_vram_gib=267.7,
        nvlink_bw_gbps=1800,
        supports_fp4_mma=True,
        supports_fa4=True,
        supports_synhalo1=True,
    ),
    "B200": GPUSpec(
        id="B200",
        display_name="NVIDIA B200 SXM (192 GB)",
        architecture="Blackwell",
        compute_capability="SM100",
        vram_gb=192.0,
        usable_vram_gib=178.5,
        nvlink_bw_gbps=1800,
        supports_fp4_mma=True,
        supports_fa4=True,
        supports_synhalo1=True,
    ),
    "H200": GPUSpec(
        id="H200",
        display_name="NVIDIA H200 SXM (141 GB)",
        architecture="Hopper",
        compute_capability="SM90",
        vram_gb=141.0,
        usable_vram_gib=131.3,
        nvlink_bw_gbps=900,
        supports_fp4_mma=False,
        supports_fa4=False,
        supports_synhalo1=False,
    ),
    "H100": GPUSpec(
        id="H100",
        display_name="NVIDIA H100 SXM (80 GB)",
        architecture="Hopper",
        compute_capability="SM90",
        vram_gb=80.0,
        usable_vram_gib=74.5,
        nvlink_bw_gbps=900,
        supports_fp4_mma=False,
        supports_fa4=False,
        supports_synhalo1=False,
    ),
}


@dataclass(frozen=True)
class ModelProfile:
    """Halo model family capability matrix and VRAM geometry."""

    id: str
    display_name: str
    model_name_or_path: str
    model_type: str
    is_moe: bool
    total_params_b: float
    active_params_b: float
    non_expert_params_b: float
    expert_params_b: float
    num_layers: int
    hidden_size: int
    num_experts: int
    top_k: int
    vocab_size: int
    supports_ep: bool
    supports_etp: bool
    supports_cp: bool
    supports_tp: bool
    supports_pp: bool
    max_tp_size: int | None
    supports_frozen_quantized_experts: bool
    requires_frozen_quantized_experts: bool
    default_attn_kernel: str
    uses_sdpa_flex_sliding: bool
    supports_online_grpo_weight_sync: bool
    notes: str
    # Optional measured base VRAM calibration (from agent-docs/models/inkling2.md)
    measured_ep2_frozen_base_gib: float | None = None
    measured_bank_dequant_gib: float | None = None


MODEL_PROFILES: dict[str, ModelProfile] = {
    "inkling2_small": ModelProfile(
        id="inkling2_small",
        display_name="Inkling-2-Small (NVFP4/MXFP8 Frozen Experts)",
        model_name_or_path="thinkingmachines/Inkling-2-Small",
        model_type="inkling2_text",
        is_moe=True,
        total_params_b=460.0,
        active_params_b=14.0,
        non_expert_params_b=18.5,
        expert_params_b=441.5,
        num_layers=48,
        hidden_size=4608,
        num_experts=384,
        top_k=8,
        vocab_size=200058,
        supports_ep=True,
        supports_etp=True,
        supports_cp=False,
        supports_tp=False,
        supports_pp=False,
        max_tp_size=None,
        supports_frozen_quantized_experts=True,
        requires_frozen_quantized_experts=True,
        default_attn_kernel="inkling2_relative_flex",
        uses_sdpa_flex_sliding=False,
        supports_online_grpo_weight_sync=False,
        notes=(
            "Ships NVFP4 (layers 0-39) and MXFP8 (layers 40-47) experts only. Requires "
            "frozen_quantized_experts: true, use_peft: true with a non-expert target (e.g. o_proj), "
            "EP >= 2, and adapter sync on vLLM (no full-weight push)."
        ),
        measured_ep2_frozen_base_gib=181.8,
        measured_bank_dequant_gib=7.6,
    ),
    "inkling2_mini": ModelProfile(
        id="inkling2_mini",
        display_name="Inkling-2-Mini (Trellis / Frozen-Quantized Target)",
        model_name_or_path="thinkingmachines/Inkling-2-Mini",
        model_type="inkling2_text",
        is_moe=True,
        total_params_b=64.0,
        active_params_b=6.0,
        non_expert_params_b=5.5,
        expert_params_b=58.5,
        num_layers=32,
        hidden_size=3072,
        num_experts=128,
        top_k=8,
        vocab_size=200058,
        supports_ep=True,
        supports_etp=True,
        supports_cp=False,
        supports_tp=False,
        supports_pp=False,
        max_tp_size=None,
        supports_frozen_quantized_experts=True,
        requires_frozen_quantized_experts=False,
        default_attn_kernel="inkling2_relative_flex",
        uses_sdpa_flex_sliding=False,
        supports_online_grpo_weight_sync=False,
        notes=(
            "Compact Inkling-2 architecture variant for public Trellis quant re-fit (v996-kkt / v915-kkt) "
            "and frozen-quantized LoRA GRPO via adapter sync."
        ),
    ),
    "gemma4_26b_a4b": ModelProfile(
        id="gemma4_26b_a4b",
        display_name="Gemma 4 26B-A4B (MoE + sdpa_flex_sliding)",
        model_name_or_path="google/gemma-4-26B-A4B-it",
        model_type="gemma4",
        is_moe=True,
        total_params_b=26.0,
        active_params_b=4.0,
        non_expert_params_b=4.2,
        expert_params_b=21.8,
        num_layers=30,
        hidden_size=2816,
        num_experts=128,
        top_k=8,
        vocab_size=262144,
        supports_ep=True,
        supports_etp=True,
        supports_cp=False,
        supports_tp=False,
        supports_pp=False,
        max_tp_size=None,
        supports_frozen_quantized_experts=False,
        requires_frozen_quantized_experts=False,
        default_attn_kernel="sdpa_flex_sliding",
        uses_sdpa_flex_sliding=True,
        supports_online_grpo_weight_sync=True,
        notes=(
            "Global layers use head_dim=512 (beyond FA2/FA4). Halo automatically builds sdpa_flex_sliding; "
            "full_determinism: true is refused on world_size > 1 unless HALO_FLEX_SLIDING=0."
        ),
    ),
    "qwen3_6_35b_a3b": ModelProfile(
        id="qwen3_6_35b_a3b",
        display_name="Qwen 3.6 35B-A3B (Hybrid MoE)",
        model_name_or_path="Qwen/Qwen3.6-35B-A3B",
        model_type="qwen3_5_moe",
        is_moe=True,
        total_params_b=35.0,
        active_params_b=3.0,
        non_expert_params_b=3.4,
        expert_params_b=31.6,
        num_layers=40,
        hidden_size=2048,
        num_experts=256,
        top_k=8,
        vocab_size=151936,
        supports_ep=True,
        supports_etp=True,
        supports_cp=False,
        supports_tp=True,
        supports_pp=True,
        max_tp_size=2,
        supports_frozen_quantized_experts=False,
        requires_frozen_quantized_experts=False,
        default_attn_kernel="flash_attention_2",
        uses_sdpa_flex_sliding=False,
        supports_online_grpo_weight_sync=True,
        notes="Hybrid GatedDeltaNet + MoE. tensor_parallel_size must divide KV heads (max TP=2 on 35B-A3B).",
    ),
    "qwen3_30b_a3b": ModelProfile(
        id="qwen3_30b_a3b",
        display_name="Qwen 3 30B-A3B (Reference MoE)",
        model_name_or_path="Qwen/Qwen3-30B-A3B",
        model_type="qwen3_moe",
        is_moe=True,
        total_params_b=30.5,
        active_params_b=3.3,
        non_expert_params_b=2.8,
        expert_params_b=27.7,
        num_layers=48,
        hidden_size=2048,
        num_experts=128,
        top_k=8,
        vocab_size=151936,
        supports_ep=True,
        supports_etp=True,
        supports_cp=True,
        supports_tp=True,
        supports_pp=True,
        max_tp_size=4,
        supports_frozen_quantized_experts=False,
        requires_frozen_quantized_experts=False,
        default_attn_kernel="flash_attention_2",
        uses_sdpa_flex_sliding=False,
        supports_online_grpo_weight_sync=True,
        notes="Reference Halo MoE platform supporting all 5 axes (EP, ETP, CP, TP, PP) in allowed sets.",
    ),
    "qwen3_4b": ModelProfile(
        id="qwen3_4b",
        display_name="Qwen 3 4B Instruct (Dense)",
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        model_type="qwen3",
        is_moe=False,
        total_params_b=4.0,
        active_params_b=4.0,
        non_expert_params_b=4.0,
        expert_params_b=0.0,
        num_layers=36,
        hidden_size=2560,
        num_experts=0,
        top_k=0,
        vocab_size=151936,
        supports_ep=False,
        supports_etp=False,
        supports_cp=True,
        supports_tp=True,
        supports_pp=False,
        max_tp_size=8,
        supports_frozen_quantized_experts=False,
        requires_frozen_quantized_experts=False,
        default_attn_kernel="sdpa",
        uses_sdpa_flex_sliding=False,
        supports_online_grpo_weight_sync=True,
        notes="Dense Qwen3 4B; PP is refused by the tied-embedding gate (8B+ supports PP).",
    ),
    "gpt_oss_20b": ModelProfile(
        id="gpt_oss_20b",
        display_name="GPT-OSS 20B (MoE + Sinks)",
        model_name_or_path="openai/gpt-oss-20b",
        model_type="gpt_oss",
        is_moe=True,
        total_params_b=21.0,
        active_params_b=3.6,
        non_expert_params_b=2.4,
        expert_params_b=18.6,
        num_layers=24,
        hidden_size=2880,
        num_experts=32,
        top_k=4,
        vocab_size=201088,
        supports_ep=True,
        supports_etp=True,
        supports_cp=True,
        supports_tp=True,
        supports_pp=True,
        max_tp_size=8,
        supports_frozen_quantized_experts=False,
        requires_frozen_quantized_experts=False,
        default_attn_kernel="sdpa",
        uses_sdpa_flex_sliding=False,
        supports_online_grpo_weight_sync=True,
        notes="Attention sinks stay on plain SDPA (sdpa_flex_sliding does not override sinks models).",
    ),
    "step3p7_flash": ModelProfile(
        id="step3p7_flash",
        display_name="Step-3.7 Flash (MoE + sdpa_flex_sliding)",
        model_name_or_path="stepfun-ai/Step-3.7-Flash",
        model_type="step3p7",
        is_moe=True,
        total_params_b=196.0,
        active_params_b=11.0,
        non_expert_params_b=8.0,
        expert_params_b=188.0,
        num_layers=45,
        hidden_size=4096,
        num_experts=288,
        top_k=8,
        vocab_size=128000,
        supports_ep=True,
        supports_etp=True,
        supports_cp=False,
        supports_tp=False,
        supports_pp=True,
        max_tp_size=None,
        supports_frozen_quantized_experts=False,
        requires_frozen_quantized_experts=False,
        default_attn_kernel="sdpa_flex_sliding",
        uses_sdpa_flex_sliding=True,
        supports_online_grpo_weight_sync=True,
        notes="Interleaved full/sliding attention on sdpa_flex_sliding; refuses full_determinism with world_size > 1.",
    ),
}


@dataclass
class PreflightIssue:
    """Single validation error or warning with exact Halo provenance."""

    code: str
    severity: Literal["error", "warning"]
    rule_source: str
    message: str
    remediation: str


@dataclass
class ClusterPreflightRequest:
    """Full cluster, parallelism, kernel, and workload specification for preflight validation."""

    world_size: int = 8
    gpus_per_node: int = 8
    nvlink_domain_size: int = 0  # 0 = defaults to gpus_per_node
    gpu_type: str = "B300"

    # Parallelism axes
    ep_size: int = 1
    cp_size: int = 1
    tp_size: int = 1
    expert_tp_size: int = 1
    pp_size: int = 1
    pp_schedule: PPSchedule = PP_DEFAULT_SCHEDULE
    pp_microbatches: int = 0
    pp_split: list[int] | None = None
    ep_scope: EPScope = "auto"

    # MoE / FSDP / Low-precision / Quantized Expert knobs
    use_grouped_gemm: bool = True
    ep_lazy_loading: bool = True
    frozen_quantized_experts: bool = False
    ep_buffer_backend: EPBufferBackend = "auto"
    lowp_precision: LowpPrecision = "bf16"
    lowp_apply_dense_mlp: bool = True
    lowp_apply_moe_experts: bool = True
    lowp_keep_first_blocks: int = 0
    lowp_keep_last_blocks: int = 0
    fsdp_reshard_after_forward: bool = False
    fsdp_reshard_after_backward: bool = True
    fsdp_defer_grad_sync: bool = False
    fsdp_shard_ep1_experts: bool = True
    use_hsdp: bool = False
    fp32_grad_reduce: bool = False
    fp32_non_ep_params: bool = False
    full_determinism: bool = False
    max_concurrent_loading: int | None = None

    # Model & PEFT / LoRA
    model_profile: str = "gemma4_26b_a4b"
    use_peft: bool = False
    lora_rank: int = 16
    lora_targets: list[str] = field(default_factory=lambda: ["o_proj", "gate_up_proj", "down_proj"])
    expert_lora: bool = False
    merge_expert_lora_on_save: bool = False

    # Kernels & attention
    attn_implementation: str = "auto"  # auto | sdpa | sdpa_flex_sliding | flash_attention_2 | fa4 | inkling2_relative_flex
    enable_sdpa_flex_sliding: bool = True  # False emits HALO_FLEX_SLIDING=0
    enable_synhalo1_kernel: bool = False  # Experimental Blackwell fused kernel toggle

    # Workload / Training method / Launcher
    method: str = "grpo/environmental"  # sft | grpo/online | grpo/environmental | grpo/offline
    launcher: LauncherType = "halo_launch"
    rollout_backend: RolloutBackend = "modal"
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    packed_microbatch_tokens: int = 8192
    max_seq_len: int = 4096
    gradient_checkpointing: bool = True
    use_chunked_grpo_logprobs: bool = True
    num_generations: int = 8
    config_path: str = "posttrain/configs/halo_run.yaml"


@dataclass
class ResolvedTopology:
    """Computed Halo process-group topology matching ParallelismConfig._resolve_topology."""

    world_size: int
    gpus_per_node: int
    num_nodes: int
    nvlink_domain_size: int
    num_nvlink_domains: int
    stage_world_size: int
    ep_group_size: int
    ep_scope: str
    data_parallel_size: int
    num_ep_groups: int
    requires_rdma: bool
    is_hsdp: bool
    dp_shard_size: int
    dp_replicate_size: int
    active_axes: list[str]
    mode_label: str


@dataclass
class VRAMEstimate:
    """Per-rank VRAM breakdown in GiB."""

    gpu_type: str
    gpu_capacity_gib: float
    weights_gib: float
    frozen_expert_banks_gib: float
    lora_and_optimizer_gib: float
    grads_gib: float
    fsdp_allgather_gib: float
    activations_and_deepep_cache_gib: float
    logits_head_gib: float
    total_estimated_gib: float
    headroom_gib: float
    utilization_pct: float
    fits_in_vram: bool
    calibration_basis: str


@dataclass
class PreflightReport:
    """Full output of Halo cluster preflight validation."""

    valid: bool
    errors: list[PreflightIssue]
    warnings: list[PreflightIssue]
    topology: ResolvedTopology | None
    vram_estimate: VRAMEstimate | None
    resolved_attn_kernel: str
    yaml_config: str
    launch_command: str
    env_vars: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": [asdict(e) for e in self.errors],
            "warnings": [asdict(w) for w in self.warnings],
            "topology": asdict(self.topology) if self.topology else None,
            "vram_estimate": asdict(self.vram_estimate) if self.vram_estimate else None,
            "resolved_attn_kernel": self.resolved_attn_kernel,
            "yaml_config": self.yaml_config,
            "launch_command": self.launch_command,
            "env_vars": self.env_vars,
        }


def render_axis_set(axes: frozenset[str]) -> str:
    ordered = [a.name for a in AXES if a.name in axes]
    return " + ".join(a.upper() for a in ordered) if ordered else "plain data parallelism"


def _active_axes(req: ClusterPreflightRequest) -> frozenset[str]:
    return frozenset(a.name for a in AXES if getattr(req, a.size_field) > 1)


def _is_multi_domain_multi_group_ep(
    ep_size: int, num_nvlink_domains: int, stage_world_size: int, ep_group_size: int
) -> bool:
    return ep_size > 1 and num_nvlink_domains > 1 and stage_world_size // ep_group_size > 1


def _estimate_vram(
    req: ClusterPreflightRequest,
    profile: ModelProfile,
    gpu: GPUSpec,
    topo: ResolvedTopology,
) -> VRAMEstimate:
    """Estimate per-rank peak VRAM using Halo's measured B300 Inkling-2 & general MoE formulas."""
    bytes_per_gib = 1024**3
    tokens = max(req.packed_microbatch_tokens, req.per_device_train_batch_size * req.max_seq_len)
    if req.packed_microbatch_tokens > 0:
        tokens = req.packed_microbatch_tokens

    # Non-expert weights sharded by FSDP over dp_shard_size (or TP)
    non_expert_params = profile.non_expert_params_b * 1e9
    expert_params = profile.expert_params_b * 1e9
    stage_frac = 1.0 / max(1, req.pp_size)

    if req.frozen_quantized_experts and profile.measured_ep2_frozen_base_gib is not None:
        # Calibrated directly against agent-docs/models/inkling2.md:
        # At EP2: 181.8 GiB allocated before first step (192 experts in NVFP4/MXFP8 + non-expert weights).
        # Non-expert weights ~37 GiB in bf16; frozen banks ~144.8 GiB at EP2 -> scales as 2 / ep_size.
        non_expert_bf16 = 37.0 * stage_frac
        frozen_banks = 144.8 * (2.0 / max(1, req.ep_size)) * stage_frac
        weights_gib = non_expert_bf16 / max(1, min(topo.dp_shard_size, 2))
        frozen_expert_banks_gib = frozen_banks
        lora_trainable_params = 0.25e9 if req.expert_lora else 0.08e9
        lora_and_optimizer_gib = (lora_trainable_params * 12.0) / bytes_per_gib  # fp32 master + Adam states
        grads_gib = (lora_trainable_params * (4.0 if req.fp32_grad_reduce else 2.0)) / bytes_per_gib
        fsdp_allgather_gib = 8.9 if not req.fsdp_reshard_after_forward else 2.2
        bank_dequant = profile.measured_bank_dequant_gib or 7.6
        # Measured: 1.8 GiB / 1k tokens (layer input 0.41 + block res 0.31 + DeepEP cache 1.06) + 2x0.9 GiB block res bwd
        act_per_1k = 2.7 if req.gradient_checkpointing else 6.8
        activations_gib = bank_dequant + (tokens / 1000.0) * act_per_1k
        basis = "Halo measured Inkling-2-Small B300 benchmark (agent-docs/models/inkling2.md)"
    else:
        # General analytical Halo FSDP2 + EP/ETP/TP/PP formula
        non_expert_shard_div = max(1, topo.dp_shard_size) if not req.use_peft else max(1, req.tp_size)
        if req.tp_size > 1:
            non_expert_shard_div = max(1, topo.dp_shard_size)
        weights_gib = (non_expert_params * stage_frac * 2.0) / non_expert_shard_div / bytes_per_gib

        if profile.is_moe:
            if req.frozen_quantized_experts:
                # Packed NVFP4 (~0.56 B/param avg with block scales) / MXFP8 (~1.03 B/param)
                avg_packed_bytes = 0.65
                frozen_expert_banks_gib = (
                    (expert_params * stage_frac * avg_packed_bytes) / max(1, req.ep_size) / bytes_per_gib
                )
            else:
                expert_div = max(1, req.ep_size * req.expert_tp_size)
                if req.ep_size == 1 and req.expert_tp_size == 1 and req.fsdp_shard_ep1_experts:
                    expert_div = max(1, topo.dp_shard_size)
                weights_gib += (expert_params * stage_frac * 2.0) / expert_div / bytes_per_gib
                frozen_expert_banks_gib = 0.0
        else:
            frozen_expert_banks_gib = 0.0

        if req.use_peft:
            # LoRA trainable params (~0.5% to 2% of active params)
            trainable_frac = 0.025 if req.expert_lora else 0.008
            trainable_params = (profile.active_params_b * 1e9) * trainable_frac * (req.lora_rank / 16.0) * stage_frac
            lora_and_optimizer_gib = (trainable_params * 12.0) / bytes_per_gib
            grads_gib = (trainable_params * (4.0 if req.fp32_grad_reduce else 2.0)) / bytes_per_gib
        else:
            # Full fine-tuning: BF16 AdamW (~4 B/param) or FP32 AdamW (~12 B/param) sharded across FSDP/EP
            total_rank_params = (weights_gib * bytes_per_gib) / 2.0
            opt_bytes = 12.0 if (req.fp32_non_ep_params or req.fp32_grad_reduce) else 6.0
            lora_and_optimizer_gib = (total_rank_params * opt_bytes) / bytes_per_gib
            grad_bytes = 4.0 if (req.fp32_grad_reduce or req.fp32_non_ep_params) else 2.0
            if req.pp_size > 1 or req.fsdp_defer_grad_sync:
                # Persistent unsharded grad buffer across microbatches
                grads_gib = (total_rank_params * grad_bytes * 1.5) / bytes_per_gib
            else:
                grads_gib = (total_rank_params * grad_bytes) / bytes_per_gib

        fsdp_allgather_gib = (
            min(12.0, (non_expert_params * stage_frac * 2.0) / bytes_per_gib * 0.25)
            if not req.fsdp_reshard_after_forward
            else min(3.0, (non_expert_params * stage_frac * 2.0) / bytes_per_gib * 0.06)
        )
        # Activation + DeepEP recompute cache
        layers_on_rank = profile.num_layers * stage_frac
        per_token_act_bytes = (
            layers_on_rank * profile.hidden_size * (2.0 if req.gradient_checkpointing else 14.0) * 2.0
        )
        if profile.is_moe and req.ep_size > 1:
            # DeepEP recompute cache scales with active hidden state & top_k
            per_token_act_bytes += layers_on_rank * profile.hidden_size * 4.0
        if profile.uses_sdpa_flex_sliding and not req.enable_sdpa_flex_sliding and not req.gradient_checkpointing:
            # Plain SDPA matmul on wide-head global layers adds ~7 GiB at 4096 tokens
            per_token_act_bytes += (7.0 * bytes_per_gib) / 4096.0
        activations_gib = (tokens * per_token_act_bytes) / max(1, req.cp_size * req.tp_size) / bytes_per_gib
        if req.frozen_quantized_experts:
            # Single-layer bank dequant buffer
            activations_gib += 3.2
        basis = f"Analytical Halo FSDP2/{topo.mode_label} model ({profile.model_type}, {gpu.id})"

    # Logits head memory (chunked GRPO logprobs dramatically cuts peak logits VRAM)
    logits_head_gib = 1.6 if req.use_chunked_grpo_logprobs else (tokens * profile.vocab_size * 8.0) / bytes_per_gib

    total_gib = (
        weights_gib
        + frozen_expert_banks_gib
        + lora_and_optimizer_gib
        + grads_gib
        + fsdp_allgather_gib
        + activations_gib
        + logits_head_gib
    )
    headroom = gpu.usable_vram_gib - total_gib
    util_pct = (total_gib / gpu.usable_vram_gib) * 100.0

    return VRAMEstimate(
        gpu_type=gpu.id,
        gpu_capacity_gib=round(gpu.usable_vram_gib, 1),
        weights_gib=round(weights_gib, 2),
        frozen_expert_banks_gib=round(frozen_expert_banks_gib, 2),
        lora_and_optimizer_gib=round(lora_and_optimizer_gib, 2),
        grads_gib=round(grads_gib, 2),
        fsdp_allgather_gib=round(fsdp_allgather_gib, 2),
        activations_and_deepep_cache_gib=round(activations_gib, 2),
        logits_head_gib=round(logits_head_gib, 2),
        total_estimated_gib=round(total_gib, 2),
        headroom_gib=round(headroom, 2),
        utilization_pct=round(util_pct, 1),
        fits_in_vram=headroom >= 0.0,
        calibration_basis=basis,
    )


def _resolve_attn_kernel(req: ClusterPreflightRequest, profile: ModelProfile, gpu: GPUSpec) -> str:
    if req.enable_synhalo1_kernel:
        return "synHalo1"
    if req.attn_implementation != "auto":
        if profile.uses_sdpa_flex_sliding and req.attn_implementation == "sdpa" and req.enable_sdpa_flex_sliding:
            return "sdpa_flex_sliding"
        return req.attn_implementation
    if profile.uses_sdpa_flex_sliding:
        return "sdpa_flex_sliding" if req.enable_sdpa_flex_sliding else "sdpa"
    if profile.default_attn_kernel == "flash_attention_2" and gpu.supports_fa4:
        return "fa4"
    return profile.default_attn_kernel


def _render_yaml_and_command(
    req: ClusterPreflightRequest,
    profile: ModelProfile,
    topo: ResolvedTopology | None,
    resolved_attn: str,
) -> tuple[str, str, dict[str, str]]:
    """Build a Halo-compatible YAML config snippet and exact launch command."""
    env_vars: dict[str, str] = {}
    if profile.uses_sdpa_flex_sliding and not req.enable_sdpa_flex_sliding:
        env_vars["HALO_FLEX_SLIDING"] = "0"
    if req.enable_synhalo1_kernel:
        env_vars["HALO_SYN_KERNEL"] = "synHalo1"
    if topo is not None and topo.nvlink_domain_size != req.gpus_per_node:
        env_vars["NVLINK_DOMAIN_SIZE"] = str(topo.nvlink_domain_size)
    if req.method.startswith("grpo/"):
        env_vars["WHITECIRCLE_API_KEY"] = "wc-..."

    yaml_lines: list[str] = [
        f"# Generated by HaloLens Preflight Planner ({profile.display_name})",
        f"model_name_or_path: {profile.model_name_or_path}",
    ]
    if resolved_attn == "sdpa_flex_sliding":
        yaml_lines.append("attn_implementation: sdpa  # auto-built as sdpa_flex_sliding on CUDA")
    elif resolved_attn == "synHalo1":
        yaml_lines.append("attn_implementation: fa4  # paired with HALO_SYN_KERNEL=synHalo1")
    elif resolved_attn == "inkling2_relative_flex":
        yaml_lines.append("attn_implementation: sdpa  # Inkling 2 builds inkling2_relative_flex automatically")
    else:
        yaml_lines.append(f"attn_implementation: {resolved_attn}")

    yaml_lines.append("")
    yaml_lines.append("# --- Parallelism ---")
    if req.ep_size > 1:
        yaml_lines.append(f"expert_parallel_size: {req.ep_size}")
    if req.expert_tp_size > 1:
        yaml_lines.append(f"expert_tensor_parallel_size: {req.expert_tp_size}")
    if req.tp_size > 1:
        yaml_lines.append(f"tensor_parallel_size: {req.tp_size}")
    if req.cp_size > 1:
        yaml_lines.append(f"context_parallel_size: {req.cp_size}")
    if req.pp_size > 1:
        yaml_lines.append(f"pipeline_parallel_size: {req.pp_size}")
        yaml_lines.append(f"pipeline_schedule: {req.pp_schedule}")
        if req.pp_microbatches > 0:
            yaml_lines.append(f"pipeline_microbatches: {req.pp_microbatches}")
        if req.pp_split is not None:
            yaml_lines.append(f"pipeline_split: {req.pp_split}")
    if req.ep_scope != "auto":
        yaml_lines.append(f"ep_scope: {req.ep_scope}")
    if req.ep_buffer_backend != "auto":
        yaml_lines.append(f"ep_buffer_backend: {req.ep_buffer_backend}")
    if req.use_hsdp:
        yaml_lines.append("use_hsdp: true")
    if req.fsdp_reshard_after_forward:
        yaml_lines.append("fsdp_reshard_after_forward: true")
    if not req.fsdp_reshard_after_backward:
        yaml_lines.append("fsdp_reshard_after_backward: false")
    if req.fsdp_defer_grad_sync:
        yaml_lines.append("fsdp_defer_grad_sync: true")
    if not req.fsdp_shard_ep1_experts:
        yaml_lines.append("fsdp_shard_ep1_experts: false")

    if req.frozen_quantized_experts or req.lowp_precision != "bf16" or req.use_peft:
        yaml_lines.append("")
        yaml_lines.append("# --- Quantization / PEFT ---")
    if req.frozen_quantized_experts:
        yaml_lines.append("frozen_quantized_experts: true")
        yaml_lines.append(f"ep_lazy_loading: {str(req.ep_lazy_loading).lower()}")
        yaml_lines.append("merge_expert_lora_on_save: false")
    if req.lowp_precision != "bf16":
        yaml_lines.append(f"lowp_precision: {req.lowp_precision}")
        yaml_lines.append(f"lowp_apply_dense_mlp: {str(req.lowp_apply_dense_mlp).lower()}")
        yaml_lines.append(f"lowp_apply_moe_experts: {str(req.lowp_apply_moe_experts).lower()}")
    if req.use_peft:
        yaml_lines.append("use_peft: true")
        yaml_lines.append(f"lora_r: {req.lora_rank}")
        yaml_lines.append(f"lora_alpha: {req.lora_rank * 2}")
        targets = ", ".join(req.lora_targets)
        yaml_lines.append(f"lora_target_modules: [{targets}]")

    yaml_lines.extend(
        [
            "",
            "# --- Training / Rollout Budget ---",
            f"per_device_train_batch_size: {req.per_device_train_batch_size}",
            f"gradient_accumulation_steps: {req.gradient_accumulation_steps}",
            f"gradient_checkpointing: {str(req.gradient_checkpointing).lower()}",
        ]
    )
    if req.method.startswith("grpo/"):
        yaml_lines.append(f"num_generations: {req.num_generations}")
        yaml_lines.append(f"packed_microbatch_tokens: {req.packed_microbatch_tokens}")
        yaml_lines.append(f"use_chunked_grpo_logprobs: {str(req.use_chunked_grpo_logprobs).lower()}")
    if req.full_determinism:
        yaml_lines.append("full_determinism: true")

    env_prefix = " ".join(f"{k}={v}" for k, v in env_vars.items())
    prefix = f"{env_prefix} " if env_prefix else ""
    num_nodes = topo.num_nodes if topo is not None else max(1, req.world_size // max(1, req.gpus_per_node))

    if num_nodes > 1:
        # halo launch is single-node only (halo/cli.py rejects --nnodes)
        script_map = {
            "sft": "scripts/training/sft.py",
            "grpo/environmental": "scripts/training/grpo/environmental.py",
            "grpo/online": "scripts/training/grpo/online.py",
            "grpo/offline": "scripts/training/grpo/offline.py",
        }
        script_path = script_map.get(req.method, f"scripts/training/{req.method}.py")
        launch_cmd = (
            f"{prefix}torchrun --nnodes={num_nodes} --node_rank=$NODE_RANK "
            f"--nproc_per_node={req.gpus_per_node} --master_addr=$MASTER_ADDR --master_port=29500 "
            f"{script_path} {req.config_path}"
        )
    else:
        backend_flag = (
            f" --halo-rollout-backend {req.rollout_backend}"
            if req.rollout_backend != "none" and req.method.startswith("grpo/")
            else ""
        )
        nproc_flag = f" -n {req.world_size}" if req.world_size > 1 else ""
        launch_cmd = f"{prefix}halo launch {req.method} {req.config_path}{nproc_flag}{backend_flag}"

    return "\n".join(yaml_lines) + "\n", launch_cmd, env_vars


def validate_cluster_config(req: ClusterPreflightRequest) -> PreflightReport:
    """Run all Halo config-time parallelism, kernel, model, and VRAM preflight checks."""
    errors: list[PreflightIssue] = []
    warnings: list[PreflightIssue] = []

    def add_error(code: str, source: str, msg: str, remediation: str) -> None:
        errors.append(PreflightIssue(code=code, severity="error", rule_source=source, message=msg, remediation=remediation))

    def add_warning(code: str, source: str, msg: str, remediation: str) -> None:
        warnings.append(
            PreflightIssue(code=code, severity="warning", rule_source=source, message=msg, remediation=remediation)
        )

    gpu = GPU_SPECS.get(req.gpu_type, GPU_SPECS["B300"])
    if req.gpu_type not in GPU_SPECS:
        add_warning(
            "UNKNOWN_GPU_TYPE",
            "cluster_preflight.py",
            f"Unknown gpu_type={req.gpu_type!r}; falling back to B300 VRAM profile.",
            f"Choose one of: {', '.join(sorted(GPU_SPECS))}.",
        )

    profile = MODEL_PROFILES.get(req.model_profile, MODEL_PROFILES["gemma4_26b_a4b"])
    if req.model_profile not in MODEL_PROFILES:
        add_warning(
            "UNKNOWN_MODEL_PROFILE",
            "cluster_preflight.py",
            f"Unknown model_profile={req.model_profile!r}; falling back to gemma4_26b_a4b.",
            f"Choose one of: {', '.join(sorted(MODEL_PROFILES))}.",
        )

    # 1. Basic field bounds (ParallelismConfig._validate_field_values)
    for axis in AXES:
        size = getattr(req, axis.size_field)
        if size < 1:
            add_error(
                "AXIS_SIZE_INVALID",
                "halo/distributed/parallelism_config.py:_validate_field_values",
                f"{axis.flag} must be >= 1 (1 = disabled), got {size}.",
                f"Set {axis.flag} >= 1.",
            )
    if req.pp_schedule not in VALID_PP_SCHEDULES:
        add_error(
            "INVALID_PP_SCHEDULE",
            "halo/distributed/parallelism_config.py:_validate_field_values",
            f"pipeline_schedule must be one of {VALID_PP_SCHEDULES}, got {req.pp_schedule!r}.",
            "Use '1f1b' or 'gpipe'.",
        )
    if req.pp_microbatches < 0:
        add_error(
            "INVALID_PP_MICROBATCHES",
            "halo/distributed/parallelism_config.py:_validate_field_values",
            f"pipeline_microbatches must be >= 0 (0 = auto), got {req.pp_microbatches}.",
            "Set pipeline_microbatches to 0 or a positive integer.",
        )
    if req.ep_scope not in VALID_EP_SCOPES:
        add_error(
            "INVALID_EP_SCOPE",
            "halo/distributed/parallelism_config.py:_validate_field_values",
            f"ep_scope must be one of {VALID_EP_SCOPES}, got {req.ep_scope!r}.",
            "Use 'auto', 'node', or 'global'.",
        )
    if req.ep_buffer_backend not in VALID_EP_BUFFER_BACKENDS:
        add_error(
            "INVALID_EP_BUFFER_BACKEND",
            "halo/distributed/parallelism_config.py:_validate_field_values",
            f"ep_buffer_backend must be one of {VALID_EP_BUFFER_BACKENDS}, got {req.ep_buffer_backend!r}.",
            "Use 'auto', 'elastic', or 'legacy'.",
        )
    if req.lowp_precision not in VALID_LOWP_PRECISIONS:
        add_error(
            "INVALID_LOWP_PRECISION",
            "halo/kernels/lowp/spec.py:validate",
            f"lowp_precision must be one of {VALID_LOWP_PRECISIONS}, got {req.lowp_precision!r}.",
            "Set lowp_precision to 'bf16', 'fp8', 'fp4', or 'mxfp4'.",
        )
    if req.lowp_keep_first_blocks < 0 or req.lowp_keep_last_blocks < 0:
        add_error(
            "INVALID_LOWP_KEEP_BLOCKS",
            "halo/kernels/lowp/spec.py:validate",
            f"lowp_keep_first_blocks/lowp_keep_last_blocks must be >= 0, got "
            f"{req.lowp_keep_first_blocks}/{req.lowp_keep_last_blocks}.",
            "Set both block-keep counts to >= 0.",
        )
    lowp_enabled = req.lowp_precision != "bf16"
    if lowp_enabled and not (req.lowp_apply_dense_mlp or req.lowp_apply_moe_experts):
        add_error(
            "LOWP_NO_TARGET",
            "halo/kernels/lowp/spec.py:validate",
            f"lowp_precision={req.lowp_precision!r} is set but both lowp_apply_dense_mlp and "
            f"lowp_apply_moe_experts are False.",
            "Enable at least one target or set lowp_precision='bf16'.",
        )
    if req.max_concurrent_loading is not None and req.max_concurrent_loading < 0:
        add_error(
            "INVALID_MAX_CONCURRENT_LOADING",
            "halo/distributed/parallelism_config.py:_validate_field_values",
            f"max_concurrent_loading must be >= 0, got {req.max_concurrent_loading}.",
            "Set max_concurrent_loading to null, 0, or a positive integer.",
        )

    # 2. frozen_quantized_experts gates (ParallelismConfig._validate_field_values + inkling2.md)
    if req.frozen_quantized_experts:
        needs = {
            "expert_parallel_size >= 2": req.ep_size >= 2,
            "expert_tensor_parallel_size: 1": req.expert_tp_size == 1,
            "ep_lazy_loading: true": req.ep_lazy_loading,
            "merge_expert_lora_on_save: false": not req.merge_expert_lora_on_save,
            "lowp_precision: bf16 or lowp_apply_moe_experts: false": not (lowp_enabled and req.lowp_apply_moe_experts),
        }
        missing = [need for need, met in needs.items() if not met]
        if missing:
            add_error(
                "FROZEN_QUANTIZED_EXPERTS_REQUIREMENTS",
                "halo/distributed/parallelism_config.py:_validate_field_values",
                "frozen_quantized_experts keeps the release's packed experts as a frozen base that the lazy EP "
                f"loader installs and no gradient reaches; it needs {', '.join(missing)}.",
                f"Satisfy all required flags: {', '.join(missing)}.",
            )
        if not profile.supports_frozen_quantized_experts:
            add_error(
                "FROZEN_QUANTIZED_EXPERTS_MODEL_UNSUPPORTED",
                "halo/model_loading/parallel/frozen_experts.py",
                f"frozen_quantized_experts is only supported for Inkling 2 (NVFP4/MXFP8 packed banks), not "
                f"{profile.display_name} (model_type={profile.model_type}).",
                "Disable frozen_quantized_experts or switch to an Inkling 2 model profile.",
            )
        if not req.use_peft:
            add_error(
                "FROZEN_QUANTIZED_EXPERTS_REQUIRES_PEFT",
                "agent-docs/models/inkling2.md#frozen-quantized-experts",
                "frozen_quantized_experts requires use_peft: true because frozen expert banks take no gradient "
                "and checkpoints save adapters only.",
                "Enable use_peft: true with at least one non-expert LoRA target such as o_proj.",
            )
        else:
            expert_only_names = {"gate_up_proj", "down_proj", "w13_weight", "w2_weight"}
            non_expert_targets = [t for t in req.lora_targets if t not in expert_only_names]
            if not non_expert_targets:
                add_error(
                    "FROZEN_QUANTIZED_EXPERTS_EXPERT_ONLY_LORA",
                    "agent-docs/models/inkling2.md#what-is-refused",
                    "frozen_quantized_experts refuses lora_target_modules naming only routed expert projections "
                    "(no engine serves expert-only adapters without an attention adapter).",
                    "Add at least one attention target such as 'o_proj' beside the expert targets.",
                )
    elif profile.requires_frozen_quantized_experts:
        add_error(
            "INKLING2_RELEASE_REQUIRES_FROZEN_EXPERTS",
            "agent-docs/models/inkling2.md",
            f"{profile.display_name} ships packed NVFP4/MXFP8 experts with no bf16 release and trains only "
            "with frozen_quantized_experts: true.",
            "Enable frozen_quantized_experts: true with use_peft: true and expert_parallel_size >= 2.",
        )

    # 3. ALLOWLIST check (reject_unsupported_axes) — BEFORE topology math
    active = _active_axes(req)
    if active not in SUPPORTED_AXIS_SETS:
        mechanism = AXIS_SET_MECHANISMS.get(active) or (
            "this combination has no validated composition — no equivalence gate has ever compared "
            "its gradients against an unsplit reference."
        )
        typed = ", ".join(f"{a.flag}={getattr(req, a.size_field)}" for a in AXES if a.name in active)
        supported = ", ".join(sorted(render_axis_set(s) for s in SUPPORTED_AXIS_SETS))
        add_error(
            "UNSUPPORTED_AXIS_COMBINATION",
            "halo/distributed/parallelism_rules.py:reject_unsupported_axes",
            f"{render_axis_set(active)} is not a supported parallelism combination ({typed}): "
            f"{mechanism} Supported combinations: {supported}.",
            "Select one of Halo's 11 validated axis sets (each composes with FSDP over leftover DP width).",
        )

    # 4. NVLink domain resolution (_resolve_nvlink_domain)
    topology: ResolvedTopology | None = None
    domain_ok = True
    if req.world_size < 1:
        add_error(
            "INVALID_WORLD_SIZE",
            "halo/distributed/parallelism_config.py:_resolve_nvlink_domain",
            f"world_size must be >= 1, got {req.world_size}.",
            "Set world_size >= 1.",
        )
        domain_ok = False
    if req.gpus_per_node <= 0:
        add_error(
            "INVALID_GPUS_PER_NODE",
            "halo/distributed/parallelism_config.py:_resolve_nvlink_domain",
            f"gpus_per_node must be > 0, got {req.gpus_per_node}.",
            "Set gpus_per_node (e.g. 8 for an 8xB300 node).",
        )
        domain_ok = False
    if domain_ok and req.world_size % req.gpus_per_node != 0:
        add_error(
            "WORLD_NOT_DIVISIBLE_BY_NODE",
            "halo/distributed/parallelism_config.py:_resolve_nvlink_domain",
            f"world_size ({req.world_size}) must be divisible by gpus_per_node ({req.gpus_per_node}). "
            "Heterogeneous / under-provisioned node sizes are not supported.",
            "Use uniform node sizes or adjust world_size / gpus_per_node.",
        )
        domain_ok = False

    nvlink_domain = req.nvlink_domain_size
    if nvlink_domain < 0:
        add_error(
            "NEGATIVE_NVLINK_DOMAIN",
            "halo/distributed/parallelism_config.py:_resolve_nvlink_domain",
            f"nvlink_domain_size must be >= 0 (0 = gpus_per_node), got {nvlink_domain}.",
            "Set nvlink_domain_size to 0 or a positive multiple of gpus_per_node.",
        )
        domain_ok = False
    elif domain_ok:
        if nvlink_domain == 0:
            nvlink_domain = req.gpus_per_node
        if nvlink_domain > req.world_size and req.world_size > req.gpus_per_node:
            add_error(
                "NVLINK_DOMAIN_EXCEEDS_MULTINODE_WORLD",
                "halo/distributed/parallelism_config.py:_resolve_nvlink_domain",
                f"NVLINK_DOMAIN_SIZE ({nvlink_domain}) exceeds world_size ({req.world_size}) on a multi-node job.",
                f"Set NVLINK_DOMAIN_SIZE={req.world_size} if all GPUs share one rack domain, or unset it.",
            )
            domain_ok = False
        elif nvlink_domain > req.world_size:
            nvlink_domain = req.world_size
        if domain_ok and nvlink_domain % req.gpus_per_node != 0:
            add_error(
                "NVLINK_DOMAIN_NOT_MULTIPLE_OF_NODE",
                "halo/distributed/parallelism_config.py:_resolve_nvlink_domain",
                f"nvlink_domain_size ({nvlink_domain}) must be a multiple of gpus_per_node ({req.gpus_per_node}).",
                "Use whole-node NVLink domains or run one process group per island.",
            )
            domain_ok = False
        if domain_ok and req.world_size % nvlink_domain != 0:
            add_error(
                "WORLD_NOT_DIVISIBLE_BY_NVLINK_DOMAIN",
                "halo/distributed/parallelism_config.py:_resolve_nvlink_domain",
                f"world_size ({req.world_size}) must be divisible by nvlink_domain_size ({nvlink_domain}).",
                "Size the job in whole NVLink domains.",
            )
            domain_ok = False

    # 5. Topology resolution & composition rules (reject_invalid_composition)
    if domain_ok and req.pp_size >= 1:
        if req.world_size % req.pp_size != 0:
            add_error(
                "WORLD_NOT_DIVISIBLE_BY_PP",
                "halo/distributed/parallelism_config.py:_resolve_topology",
                f"world_size ({req.world_size}) must be divisible by pipeline_parallel_size ({req.pp_size}).",
                "Choose a pipeline_parallel_size that divides world_size.",
            )
        else:
            stage_world_size = req.world_size // req.pp_size
            ep_group_size = req.ep_size * req.expert_tp_size
            if req.ep_scope == "auto":
                resolved_ep_scope = "node" if ep_group_size <= nvlink_domain else "global"
            elif ep_group_size == 1:
                resolved_ep_scope = "node"
            else:
                resolved_ep_scope = req.ep_scope

            num_nodes = req.world_size // req.gpus_per_node
            num_nvlink_domains = stage_world_size // nvlink_domain if stage_world_size >= nvlink_domain else 0
            data_parallel_size = max(1, stage_world_size // max(req.tp_size, req.cp_size, req.expert_tp_size))
            has_ep_group = ep_group_size > 1
            needs_ep_layers = has_ep_group or req.use_grouped_gemm
            experts_fsdp_managed = req.fsdp_shard_ep1_experts and ep_group_size == 1
            requires_rdma = has_ep_group and resolved_ep_scope == "global" and num_nvlink_domains > 1
            is_hsdp = req.use_hsdp and num_nvlink_domains > 1
            dp_shard_size = nvlink_domain if is_hsdp else stage_world_size
            dp_replicate_size = num_nvlink_domains if is_hsdp else 1

            # Compute num_ep_groups safely (only valid when divisibility passes)
            num_ep_groups = 1
            if has_ep_group and resolved_ep_scope == "node" and nvlink_domain % ep_group_size == 0 and num_nvlink_domains > 0:
                num_ep_groups = num_nvlink_domains * (nvlink_domain // ep_group_size)
            elif has_ep_group and resolved_ep_scope == "global" and stage_world_size % ep_group_size == 0:
                num_ep_groups = stage_world_size // ep_group_size

            topology = ResolvedTopology(
                world_size=req.world_size,
                gpus_per_node=req.gpus_per_node,
                num_nodes=num_nodes,
                nvlink_domain_size=nvlink_domain,
                num_nvlink_domains=num_nvlink_domains,
                stage_world_size=stage_world_size,
                ep_group_size=ep_group_size,
                ep_scope=resolved_ep_scope,
                data_parallel_size=data_parallel_size,
                num_ep_groups=num_ep_groups,
                requires_rdma=requires_rdma,
                is_hsdp=is_hsdp,
                dp_shard_size=dp_shard_size,
                dp_replicate_size=dp_replicate_size,
                active_axes=sorted(active),
                mode_label=render_axis_set(active),
            )

            # --- _reject_pipeline_parallel ---
            if req.pp_size == 1:
                for flag_name, value, default in (
                    ("pipeline_split", req.pp_split, None),
                    ("pipeline_microbatches", req.pp_microbatches, 0),
                    ("pipeline_schedule", req.pp_schedule, PP_DEFAULT_SCHEDULE),
                ):
                    if value != default:
                        add_error(
                            "UNUSED_PP_SETTING",
                            "halo/distributed/parallelism_rules.py:_reject_pipeline_parallel",
                            f"{flag_name}={value!r} is only meaningful with pipeline_parallel_size > 1.",
                            f"Remove {flag_name} or set pipeline_parallel_size > 1.",
                        )
            else:
                if req.expert_lora or req.use_peft:
                    add_error(
                        "PP_PEFT_UNSUPPORTED",
                        "halo/distributed/parallelism_rules.py:_reject_pipeline_parallel",
                        "Expert LoRA / adapters are not supported under pipeline parallelism (stage-local layer "
                        "indices cannot remap on flat global save).",
                        "Train LoRA without PP, or run full fine-tuning under PP.",
                    )
                if req.pp_split is not None:
                    if len(req.pp_split) != req.pp_size:
                        add_error(
                            "PP_SPLIT_LEN_MISMATCH",
                            "halo/distributed/parallelism_rules.py:_reject_pp_stage_shape",
                            f"pipeline_split has {len(req.pp_split)} entries but pipeline_parallel_size={req.pp_size}.",
                            "Provide exactly one layer count per pipeline stage.",
                        )
                    elif min(req.pp_split) < 1:
                        add_error(
                            "PP_SPLIT_NON_POSITIVE",
                            "halo/distributed/parallelism_rules.py:_reject_pp_stage_shape",
                            f"pipeline_split entries must be >= 1 decoder layer, got {req.pp_split}.",
                            "Assign at least 1 decoder layer to every stage.",
                        )
                if stage_world_size % nvlink_domain != 0:
                    add_error(
                        "PP_STAGE_NOT_WHOLE_NVLINK_DOMAINS",
                        "halo/distributed/parallelism_rules.py:_reject_pp_stage_shape",
                        f"Each pipeline stage owns {stage_world_size} ranks (world_size {req.world_size} / "
                        f"pp_size {req.pp_size}), which is not a multiple of the NVLink domain ({nvlink_domain}).",
                        f"Choose pipeline_parallel_size dividing {req.world_size // nvlink_domain} (domain count).",
                    )
                if stage_world_size == 1:
                    add_error(
                        "PP_SINGLE_RANK_STAGE",
                        "halo/distributed/parallelism_rules.py:_reject_pp_stage_shape",
                        f"pipeline_parallel_size={req.pp_size} leaves each stage with a single rank (dp >= 2 required).",
                        "Lower pipeline_parallel_size or add GPUs per stage.",
                    )
                if needs_ep_layers and ep_group_size == 1 and not experts_fsdp_managed:
                    add_error(
                        "PP_EP1_UNSHARDED_EXPERTS",
                        "halo/distributed/parallelism_rules.py:_reject_pp_stage_sharding",
                        "PP with fsdp_shard_ep1_experts=False and expert_parallel_size=1 deadlocks gradient-norm clipping.",
                        "Keep fsdp_shard_ep1_experts=True under PP.",
                    )
                if req.use_hsdp:
                    add_error(
                        "PP_HSDP_UNSUPPORTED",
                        "halo/distributed/parallelism_rules.py:_reject_pp_stage_sharding",
                        "PP + HSDP is not supported (HSDP builds a world-wide 2-D mesh, not stage-scoped).",
                        "Set use_hsdp=False under PP.",
                    )
                if req.fp32_grad_reduce or req.fp32_non_ep_params:
                    add_warning(
                        "PP_FP32_PERSISTENT_GRAD_MEMORY",
                        "halo/distributed/parallelism_rules.py:_reject_pp_stage_sharding",
                        "fp32 gradient reduction under PP doubles the persistent gradient buffer (~4 B/param per stage).",
                        "Disable fp32_grad_reduce / fp32_non_ep_params under PP unless strictly needed.",
                    )
                if req.fsdp_reshard_after_forward:
                    add_error(
                        "PP_ZERO3_UNSUPPORTED",
                        "halo/distributed/parallelism_rules.py:_reject_pp_stage_sharding",
                        "PP + fsdp_reshard_after_forward=True (FULL_SHARD / ZeRO-3) is not enabled.",
                        "Set fsdp_reshard_after_forward=False (SHARD_GRAD_OP / ZeRO-2) and use gradient checkpointing.",
                    )
                if lowp_enabled:
                    add_error(
                        "PP_LOWP_UNSUPPORTED",
                        "halo/distributed/parallelism_rules.py:_reject_pp_stage_sharding",
                        f"PP + lowp_precision={req.lowp_precision!r} is not supported (stage-local block numbering breaks keep_first/last_blocks).",
                        "Use lowp_precision='bf16' under PP.",
                    )

            # --- _reject_ep_group ---
            if ep_group_size > 1:
                shape = f"ep_group_size = ep_size({req.ep_size}) * expert_tp_size({req.expert_tp_size})."
                if resolved_ep_scope == "node":
                    if ep_group_size > nvlink_domain:
                        add_error(
                            "EP_GROUP_EXCEEDS_NVLINK_DOMAIN",
                            "halo/distributed/group_layout.py:reject_node_local_ep_group",
                            f"Node-local EP group size ({ep_group_size}) cannot exceed the NVLink domain ({nvlink_domain}). {shape}",
                            "Set ep_scope='global' for cross-domain RDMA EP, or shrink ep_group_size.",
                        )
                    elif nvlink_domain % ep_group_size != 0:
                        add_error(
                            "EP_GROUP_NOT_DIVIDING_NVLINK_DOMAIN",
                            "halo/distributed/group_layout.py:reject_node_local_ep_group",
                            f"EP group size ({ep_group_size}) must divide the NVLink domain ({nvlink_domain}). {shape}",
                            f"Pick ep_size * expert_tp_size dividing {nvlink_domain}.",
                        )
                else:
                    if ep_group_size > stage_world_size:
                        add_error(
                            "EP_GROUP_EXCEEDS_STAGE",
                            "halo/distributed/group_layout.py:reject_cross_node_ep_group",
                            f"EP group size ({ep_group_size}) cannot exceed stage world size ({stage_world_size}). {shape}",
                            f"Keep ep_group_size <= {stage_world_size}.",
                        )
                    elif stage_world_size % ep_group_size != 0:
                        add_error(
                            "EP_GROUP_NOT_DIVIDING_STAGE",
                            "halo/distributed/group_layout.py:reject_cross_node_ep_group",
                            f"EP group size ({ep_group_size}) must divide stage world size ({stage_world_size}). {shape}",
                            f"Pick ep_group_size dividing {stage_world_size}.",
                        )
                    elif num_nvlink_domains > 0:
                        if ep_group_size % num_nvlink_domains != 0:
                            add_error(
                                "CROSS_NODE_EP_UNEVEN_DOMAINS",
                                "halo/distributed/group_layout.py:CrossNodeLayout",
                                f"Cross-node EP group size ({ep_group_size}) must be a multiple of NVLink domain count ({num_nvlink_domains}).",
                                f"Use ep_group_size == {stage_world_size} or ep_scope='node'.",
                            )
                        else:
                            members_per_domain = ep_group_size // num_nvlink_domains
                            if members_per_domain == 0 or nvlink_domain % members_per_domain != 0:
                                add_error(
                                    "CROSS_NODE_EP_NON_CONTIGUOUS_DOMAIN_BLOCK",
                                    "halo/distributed/group_layout.py:CrossNodeLayout",
                                    f"Cross-node EP members-per-domain ({members_per_domain}) must divide NVLink domain ({nvlink_domain}).",
                                    f"Use ep_group_size == {stage_world_size} or ep_scope='node'.",
                                )

            # --- _reject_cp_locality ---
            if req.cp_size > 1:
                if req.cp_size > nvlink_domain:
                    add_error(
                        "CP_EXCEEDS_NVLINK_DOMAIN",
                        "halo/distributed/parallelism_rules.py:_reject_cp_locality",
                        f"context_parallel_size ({req.cp_size}) cannot exceed the NVLink domain ({nvlink_domain}).",
                        f"Keep context_parallel_size <= {nvlink_domain} so Ulysses all-to-all stays on NVLink.",
                    )
                elif nvlink_domain % req.cp_size != 0:
                    add_error(
                        "CP_NOT_DIVIDING_NVLINK_DOMAIN",
                        "halo/distributed/parallelism_rules.py:_reject_cp_locality",
                        f"context_parallel_size ({req.cp_size}) must divide the NVLink domain ({nvlink_domain}).",
                        f"Choose context_parallel_size dividing {nvlink_domain}.",
                    )

            # --- _reject_tp ---
            if req.tp_size > 1:
                if req.tp_size > stage_world_size:
                    add_error(
                        "TP_EXCEEDS_STAGE",
                        "halo/distributed/parallelism_rules.py:_reject_tp",
                        f"tensor_parallel_size ({req.tp_size}) cannot exceed stage world size ({stage_world_size}).",
                        f"Lower tensor_parallel_size to <= {stage_world_size}.",
                    )
                elif stage_world_size % req.tp_size != 0:
                    add_error(
                        "TP_NOT_DIVIDING_STAGE",
                        "halo/distributed/parallelism_rules.py:_reject_tp",
                        f"tensor_parallel_size ({req.tp_size}) must divide stage world size ({stage_world_size}).",
                        f"Choose tensor_parallel_size dividing {stage_world_size}.",
                    )
                if req.ep_size > 1 and req.ep_size % req.tp_size != 0:
                    add_error(
                        "EP_TP_NOT_MULTIPLE",
                        "halo/distributed/parallelism_rules.py:_reject_tp",
                        f"EP+TP requires expert_parallel_size ({req.ep_size}) to be a multiple of tensor_parallel_size ({req.tp_size}).",
                        "Set expert_parallel_size to a multiple of tensor_parallel_size.",
                    )
                if nvlink_domain % req.tp_size != 0:
                    add_error(
                        "TP_NOT_DIVIDING_NVLINK_DOMAIN",
                        "halo/distributed/parallelism_rules.py:_reject_tp",
                        f"tensor_parallel_size ({req.tp_size}) must divide the NVLink domain ({nvlink_domain}).",
                        f"Choose tensor_parallel_size dividing {nvlink_domain} so attention all-reduces stay on NVLink.",
                    )
                if _is_multi_domain_multi_group_ep(req.ep_size, num_nvlink_domains, stage_world_size, ep_group_size):
                    add_error(
                        "MULTIDOMAIN_MULTIGROUP_EP_TP",
                        "halo/distributed/parallelism_rules.py:_reject_tp",
                        f"Multi-domain multi-group EP+TP is not supported (ep={req.ep_size}, tp={req.tp_size}, "
                        f"stage_world={stage_world_size}, domains={num_nvlink_domains}).",
                        f"Use a single EP group (ep={stage_world_size}, ep_scope='global'), drop TP, or use EP+ETP.",
                    )

            # --- _reject_expert_tp ---
            if req.expert_tp_size > 1:
                if req.expert_lora:
                    add_error(
                        "EXPERT_LORA_WITH_EXPERT_TP",
                        "halo/models/moe/expert_lora_spec.py:reject_expert_lora_with_expert_tp",
                        "Expert LoRA (native grouped adapters) is not supported with expert_tensor_parallel_size > 1.",
                        "Set expert_tensor_parallel_size=1 or disable expert LoRA.",
                    )
                if nvlink_domain % req.expert_tp_size != 0:
                    add_error(
                        "ETP_NOT_DIVIDING_NVLINK_DOMAIN",
                        "halo/distributed/parallelism_rules.py:_reject_expert_tp",
                        f"expert_tensor_parallel_size ({req.expert_tp_size}) must divide the NVLink domain ({nvlink_domain}).",
                        f"Choose expert_tensor_parallel_size dividing {nvlink_domain}.",
                    )
                if _is_multi_domain_multi_group_ep(req.ep_size, num_nvlink_domains, stage_world_size, ep_group_size):
                    add_error(
                        "MULTIDOMAIN_MULTIGROUP_EP_ETP",
                        "halo/distributed/parallelism_rules.py:_reject_expert_tp",
                        f"EP+Expert-TP with multiple dispatch groups across NVLink domains is not supported "
                        f"(ep_group_size={ep_group_size}, world={stage_world_size}).",
                        "Use a single EP group (ep_size * expert_tp_size == stage_world_size) or set expert_tp_size=1.",
                    )
                if resolved_ep_scope == "global" and num_nvlink_domains > 0 and ep_group_size % num_nvlink_domains == 0:
                    members_per_domain = ep_group_size // num_nvlink_domains
                    if req.expert_tp_size != members_per_domain or req.ep_size != num_nvlink_domains:
                        add_error(
                            "CROSS_NODE_ETP_SHAPE_INVALID",
                            "halo/distributed/group_layout.py:reject_cross_node_etp_shape",
                            f"Cross-node EP+ETP supports one ETP group per NVLink domain only: requires "
                            f"expert_tensor_parallel_size ({req.expert_tp_size}) == members per domain "
                            f"({members_per_domain}) and expert_parallel_size ({req.ep_size}) == domains ({num_nvlink_domains}).",
                            f"Set expert_tensor_parallel_size={members_per_domain} and expert_parallel_size={num_nvlink_domains}, or use ep_scope='node'.",
                        )

            # --- _reject_ep_cp ---
            if ep_group_size > 1 and req.cp_size > 1:
                if resolved_ep_scope == "global":
                    add_error(
                        "EP_CP_REQUIRES_NODE_LOCAL",
                        "halo/distributed/parallelism_rules.py:_reject_ep_cp",
                        "EP+CP requires node-local EP (ep_scope='node' with ep_group_size == nvlink_domain_size); "
                        "cross-domain EP is incompatible with CP.",
                        f"Set ep_scope='node' and ep_group_size={nvlink_domain}.",
                    )
                elif ep_group_size != nvlink_domain:
                    add_error(
                        "EP_CP_GROUP_MUST_FILL_DOMAIN",
                        "halo/distributed/parallelism_rules.py:_reject_ep_cp",
                        f"Node-local EP+CP requires ep_group_size ({ep_group_size}) == nvlink_domain_size ({nvlink_domain}).",
                        f"Set expert_parallel_size={nvlink_domain} (with expert_tp_size=1).",
                    )

            # --- _reject_single_domain_multigroup_ep (CRITICAL 8xB300 rule!) ---
            is_racy_single_domain_ep = num_nvlink_domains == 1 and req.ep_size > 2 and nvlink_domain > ep_group_size
            if is_racy_single_domain_ep:
                add_error(
                    "SINGLE_DOMAIN_MULTIGROUP_EP_RACE",
                    "halo/distributed/parallelism_rules.py:_reject_single_domain_multigroup_ep",
                    f"expert_parallel_size={req.ep_size} on a single {nvlink_domain}-GPU NVLink domain forms "
                    f"{nvlink_domain // req.ep_size} concurrent >2-rank DeepEP dispatch groups "
                    f"(ep_group_size={ep_group_size}), whose combine barriers race FSDP2's DP-wide collectives "
                    f"(measured on 8xB300: legacy buffer deadlocks; elastic faults with 'Invalid access of peer "
                    f"GPU memory over nvlink').",
                    f"Use expert_parallel_size=2, OR raise expert_parallel_size * expert_tensor_parallel_size to "
                    f"{nvlink_domain} (e.g. ep={nvlink_domain} or ep={req.ep_size}+etp={nvlink_domain // req.ep_size}), "
                    f"OR shrink the job to {ep_group_size} GPUs.",
                )

            # --- _reject_ep_buffer_backend ---
            if req.ep_buffer_backend == "legacy" and req.ep_size > 1:
                is_cross_node = num_nodes > 1 and resolved_ep_scope != "node"
                if is_cross_node:
                    add_error(
                        "DEEPEP_LEGACY_CROSS_NODE",
                        "halo/distributed/expert_parallel/deepep/capacity.py:reject_legacy_backend_topology",
                        "ep_buffer_backend='legacy' cannot drive a cross-node EP group (V1 has num_rdma_bytes=0).",
                        "Use ep_buffer_backend='auto'/'elastic' or keep EP node-local.",
                    )
                elif req.ep_size > DEEPEP_V1_MAX_NVL_PEERS or req.ep_size > req.gpus_per_node:
                    add_error(
                        "DEEPEP_LEGACY_EXCEEDS_NVL_PEERS",
                        "halo/distributed/expert_parallel/deepep/capacity.py:reject_legacy_backend_topology",
                        f"ep_buffer_backend='legacy' cannot drive a {req.ep_size}-rank dispatch group "
                        f"(max {min(DEEPEP_V1_MAX_NVL_PEERS, req.gpus_per_node)} NVLink peers).",
                        "Switch to ep_buffer_backend='elastic'.",
                    )
                elif req.ep_size not in DEEPEP_V1_CONFIG_RANKS:
                    usable = sorted(w for w in DEEPEP_V1_CONFIG_RANKS if w <= min(DEEPEP_V1_MAX_NVL_PEERS, req.gpus_per_node))
                    add_error(
                        "DEEPEP_LEGACY_UNSUPPORTED_WIDTH",
                        "halo/distributed/expert_parallel/deepep/capacity.py:reject_legacy_backend_topology",
                        f"ep_buffer_backend='legacy' has no tuned Config for dispatch width {req.ep_size}. Usable: {usable}.",
                        "Use a supported width or switch to ep_buffer_backend='elastic'.",
                    )

            # --- _reject_hsdp ---
            if req.use_hsdp:
                if req.tp_size > 1 or req.expert_tp_size > 1:
                    add_error(
                        "HSDP_WITH_TP_OR_ETP",
                        "halo/distributed/parallelism_rules.py:_reject_hsdp",
                        f"use_hsdp=True is not supported with TP (tp={req.tp_size}) or Expert-TP (etp={req.expert_tp_size}).",
                        "Disable use_hsdp or use pure DP / CP.",
                    )
                if req.ep_size > 1:
                    add_error(
                        "HSDP_WITH_EP",
                        "halo/distributed/parallelism_rules.py:_reject_hsdp",
                        f"use_hsdp=True is not supported with EP (ep={req.ep_size}).",
                        "Set use_hsdp=False with EP (1-D FSDP required).",
                    )
                if num_nvlink_domains <= 1:
                    add_warning(
                        "HSDP_SINGLE_DOMAIN_NOOP",
                        "halo/distributed/parallelism_rules.py:_reject_hsdp",
                        "use_hsdp=True on a single NVLink domain has nothing to replicate across (acts as 1-D FSDP).",
                        "Leave use_hsdp=False on single-node jobs.",
                    )

            # --- _reject_fsdp_settings ---
            if not req.fsdp_reshard_after_backward and req.fsdp_reshard_after_forward:
                add_error(
                    "FSDP_CONTRADICTORY_RESHARD",
                    "halo/distributed/parallelism_rules.py:_reject_fsdp_settings",
                    "fsdp_reshard_after_backward=False contradicts fsdp_reshard_after_forward=True (FULL_SHARD).",
                    "Use SHARD_GRAD_OP (fsdp_reshard_after_forward=False) with backward reshard off.",
                )
            if req.fsdp_defer_grad_sync and req.fsdp_reshard_after_forward:
                add_error(
                    "FSDP_DEFER_CONTRADICTS_ZERO3",
                    "halo/distributed/parallelism_rules.py:_reject_fsdp_settings",
                    "fsdp_defer_grad_sync=True contradicts fsdp_reshard_after_forward=True (FULL_SHARD).",
                    "Use fsdp_reshard_after_forward=False or disable fsdp_defer_grad_sync.",
                )
            if not req.fsdp_reshard_after_backward and (req.tp_size > 1 or req.pp_size > 1):
                add_error(
                    "FSDP_NO_BACKWARD_RESHARD_WITH_TP_PP",
                    "halo/distributed/parallelism_rules.py:_reject_fsdp_settings",
                    "fsdp_reshard_after_backward=False is only wired for plain-DP/CP/EP (not TP or PP).",
                    "Keep fsdp_reshard_after_backward=True under TP or PP.",
                )
            if req.fsdp_defer_grad_sync and (req.pp_size > 1 or (req.tp_size > 1 and data_parallel_size == 1)):
                add_error(
                    "FSDP_DEFER_UNUSED_UNDER_PP_OR_TP1",
                    "halo/distributed/parallelism_rules.py:_reject_fsdp_settings",
                    "fsdp_defer_grad_sync=True has no per-microstep FSDP2 reduce to defer under PP or TP with dp=1.",
                    "Remove fsdp_defer_grad_sync.",
                )
            if not req.fsdp_shard_ep1_experts and (req.tp_size > 1 or req.cp_size > 1):
                add_error(
                    "FSDP_SHARD_EP1_IGNORED_UNDER_TP_CP",
                    "halo/distributed/parallelism_rules.py:_reject_fsdp_settings",
                    "fsdp_shard_ep1_experts=False is not honored under TP or CP.",
                    "Keep fsdp_shard_ep1_experts=True under TP or CP.",
                )
            if req.fsdp_reshard_after_forward:
                if has_ep_group:
                    add_error(
                        "ZERO3_WITH_EP_GROUP",
                        "halo/distributed/parallelism_rules.py:_reject_fsdp_settings",
                        f"fsdp_reshard_after_forward=True (ZeRO-3) is not supported with an EP/ETP group "
                        f"(ep_group_size={ep_group_size}): backward all-gather can race DeepEP combine.",
                        "Set fsdp_reshard_after_forward=False (ZeRO-2) and enable gradient_checkpointing.",
                    )
                if req.tp_size > 1 and data_parallel_size > 1:
                    add_error(
                        "ZERO3_WITH_TP_DP",
                        "halo/distributed/parallelism_rules.py:_reject_fsdp_settings",
                        f"fsdp_reshard_after_forward=True (ZeRO-3) is not supported with TP+DP "
                        f"(tp={req.tp_size}, dp={data_parallel_size}).",
                        "Set fsdp_reshard_after_forward=False (ZeRO-2) with gradient_checkpointing.",
                    )

            # --- reject_cross_domain_determinism ---
            if req.full_determinism and requires_rdma:
                add_error(
                    "FULL_DETERMINISM_CROSS_DOMAIN_EP",
                    "halo/distributed/parallelism_rules.py:reject_cross_domain_determinism",
                    f"full_determinism cannot run over an EP group spanning NVLink domains (ep_scope=global over "
                    f"{num_nvlink_domains} domains): DeepEP RDMA dispatch uses atomic claim order.",
                    "Keep EP node-local (ep_scope='node') or disable full_determinism.",
                )

            # --- Cross-node DeepEP GIN ceiling ---
            if requires_rdma and req.packed_microbatch_tokens > GIN_MAX_TOKENS_PER_RANK:
                add_error(
                    "DEEPEP_GIN_TOKEN_CEILING",
                    "halo/distributed/expert_parallel/deepep/capacity.py:reject_oversized_dispatch",
                    f"Cross-node DeepEP GIN dispatch tokens/rank ({req.packed_microbatch_tokens}) exceeds the "
                    f"validated EFA proxy-GIN ceiling ({GIN_MAX_TOKENS_PER_RANK}) and can wedge with Xid 109.",
                    f"Lower packed_microbatch_tokens <= {GIN_MAX_TOKENS_PER_RANK} or use node-local EP.",
                )

    # 6. Launcher rules (reject_custom_parallelism_under_accelerate & halo launch single-node check)
    if req.launcher == "accelerate" and active:
        add_error(
            "ACCELERATE_WITH_CUSTOM_PARALLELISM",
            "halo/distributed/parallelism_rules.py:reject_custom_parallelism_under_accelerate",
            f"EP/CP/TP/PP modes ({render_axis_set(active)}) are not compatible with 'accelerate launch'.",
            "Use 'halo launch <method> <config> -n <world_size>' (single-node) or 'torchrun' (multi-node).",
        )
    if req.launcher == "halo_launch" and topology is not None and topology.num_nodes > 1:
        add_warning(
            "HALO_LAUNCH_SINGLE_NODE_ONLY",
            "halo/cli.py:launch",
            f"halo launch is single-node only; your {topology.num_nodes}-node job emits a direct torchrun command instead.",
            "Launch one torchrun process per node with --nnodes and --master_addr.",
        )

    # 7. Model-family compatibility matrix checks (agent-docs/models/README.md)
    if req.ep_size > 1 and not profile.supports_ep:
        add_error(
            "MODEL_UNSUPPORTED_EP",
            "agent-docs/models/README.md",
            f"{profile.display_name} ({profile.model_type}) does not support Expert Parallelism (dense model).",
            "Set expert_parallel_size=1.",
        )
    if req.expert_tp_size > 1 and not profile.supports_etp:
        add_error(
            "MODEL_UNSUPPORTED_ETP",
            "agent-docs/models/README.md",
            f"{profile.display_name} ({profile.model_type}) does not support Expert Tensor Parallelism.",
            "Set expert_tensor_parallel_size=1.",
        )
    if req.cp_size > 1 and not profile.supports_cp:
        add_error(
            "MODEL_UNSUPPORTED_CP",
            "agent-docs/models/README.md",
            f"{profile.display_name} ({profile.model_type}) refuses Context Parallelism.",
            "Set context_parallel_size=1.",
        )
    if req.tp_size > 1:
        if not profile.supports_tp:
            add_error(
                "MODEL_UNSUPPORTED_TP",
                "agent-docs/models/README.md",
                f"{profile.display_name} ({profile.model_type}) does not support Tensor Parallelism.",
                "Set tensor_parallel_size=1.",
            )
        elif profile.max_tp_size is not None and req.tp_size > profile.max_tp_size:
            add_error(
                "MODEL_TP_EXCEEDS_KV_HEADS",
                "agent-docs/models/README.md",
                f"{profile.display_name} supports tensor_parallel_size <= {profile.max_tp_size} (KV head divisibility).",
                f"Lower tensor_parallel_size to <= {profile.max_tp_size}.",
            )
    if req.pp_size > 1 and not profile.supports_pp:
        add_error(
            "MODEL_UNSUPPORTED_PP",
            "agent-docs/models/README.md",
            f"{profile.display_name} ({profile.model_type}) refuses Pipeline Parallelism.",
            "Set pipeline_parallel_size=1.",
        )
    if req.method == "grpo/online" and not profile.supports_online_grpo_weight_sync:
        add_error(
            "MODEL_ONLINE_GRPO_WEIGHT_SYNC_REFUSED",
            "agent-docs/models/inkling2.md#what-is-refused",
            f"{profile.display_name} refuses online GRPO full-weight sync.",
            "Use grpo/environmental with vLLM adapter sync (rollout_adapter_sync) or grpo/offline.",
        )

    # 8. Attention & kernel toggles (sdpa_flex_sliding + synHalo1 + lowp hardware gates)
    resolved_attn = _resolve_attn_kernel(req, profile, gpu)
    if resolved_attn == "sdpa_flex_sliding" and req.full_determinism and req.world_size > 1:
        add_error(
            "SDPA_FLEX_SLIDING_FULL_DETERMINISM",
            "halo/models/attention/sdpa_flex_sliding.py:reject_full_determinism_after_warmup",
            f"full_determinism: true cannot run with sdpa_flex_sliding on world_size={req.world_size} > 1 "
            f"({profile.display_name}): Dynamo recompiles FlexAttention graphs asynchronously across ranks "
            "and deadlocks DeepEP dispatch.",
            "Disable sdpa_flex_sliding (sets HALO_FLEX_SLIDING=0 for plain SDPA) or turn off full_determinism.",
        )
    if req.enable_synhalo1_kernel:
        if not gpu.supports_synhalo1:
            add_error(
                "SYNHALO1_REQUIRES_BLACKWELL",
                "cluster_preflight.py:synHalo1",
                f"synHalo1 fused Blackwell kernel toggle requires SM100 (B200/B300), got {gpu.id} ({gpu.compute_capability}).",
                "Switch GPU target to B200/B300 or disable the synHalo1 kernel toggle.",
            )
        if req.full_determinism:
            add_warning(
                "SYNHALO1_DETERMINISM_WARNING",
                "cluster_preflight.py:synHalo1",
                "synHalo1 experimental fused kernel is non-deterministic under atomic reduction schedules.",
                "Disable full_determinism or fall back to standard FA4/sdpa_flex_sliding for bitwise repeatability.",
            )
    if req.lowp_precision in ("fp4", "mxfp4") and not gpu.supports_fp4_mma:
        add_warning(
            "FP4_REQUIRES_BLACKWELL_MMA",
            "halo/kernels/lowp/spec.py",
            f"lowp_precision={req.lowp_precision!r} targets Blackwell FP4 MMA, which {gpu.id} ({gpu.compute_capability}) lacks.",
            "Use lowp_precision='fp8' or 'bf16' on Hopper, or move to B200/B300.",
        )

    # 9. VRAM estimation
    vram_est: VRAMEstimate | None = None
    if topology is not None:
        vram_est = _estimate_vram(req, profile, gpu, topology)
        if not vram_est.fits_in_vram:
            add_warning(
                "VRAM_EXCEEDS_GPU_CAPACITY",
                "cluster_preflight.py:_estimate_vram",
                f"Estimated peak VRAM ({vram_est.total_estimated_gib:.1f} GiB) exceeds {gpu.id} usable "
                f"capacity ({gpu.usable_vram_gib:.1f} GiB) by {abs(vram_est.headroom_gib):.1f} GiB.",
                "Increase EP/TP/PP sharding, enable use_chunked_grpo_logprobs & gradient_checkpointing, "
                "or lower packed_microbatch_tokens.",
            )
        elif vram_est.utilization_pct > 90.0:
            add_warning(
                "VRAM_HEADROOM_TIGHT",
                "cluster_preflight.py:_estimate_vram",
                f"Estimated peak VRAM ({vram_est.total_estimated_gib:.1f} GiB / {gpu.usable_vram_gib:.1f} GiB, "
                f"{vram_est.utilization_pct:.1f}%) leaves tight allocator headroom ({vram_est.headroom_gib:.1f} GiB).",
                "Keep packed_microbatch_tokens capped via max_train_row_tokens to avoid fragmentation OOMs.",
            )

    yaml_text, launch_cmd, env_vars = _render_yaml_and_command(req, profile, topology, resolved_attn)
    return PreflightReport(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        topology=topology,
        vram_estimate=vram_est,
        resolved_attn_kernel=resolved_attn,
        yaml_config=yaml_text,
        launch_command=launch_cmd,
        env_vars=env_vars,
    )


def assert_valid_parallelism(req: ClusterPreflightRequest) -> ResolvedTopology:
    """Validate and raise ValueError on any refusal (mirrors Halo's ParallelismConfig)."""
    report = validate_cluster_config(req)
    if not report.valid:
        joined = "; ".join(f"[{err.code}] {err.message}" for err in report.errors)
        raise ValueError(joined)
    assert report.topology is not None
    return report.topology


def export_rules_json() -> dict[str, Any]:
    """Serialize Halo's complete preflight ruleset for the Lovable frontend (halo_rules.json)."""
    supported_sorted = sorted(sorted(s) for s in SUPPORTED_AXIS_SETS)
    mechanisms = {
        "+".join(a.name for a in AXES if a.name in axis_set): reason
        for axis_set, reason in sorted(
            AXIS_SET_MECHANISMS.items(),
            key=lambda kv: [a.name for a in AXES if a.name in kv[0]],
        )
    }
    return {
        "schema_version": "halolens.rules.v1",
        "source_files": [
            "halo/distributed/parallelism_rules.py",
            "halo/distributed/parallelism_config.py",
            "halo/distributed/group_layout.py",
            "halo/distributed/expert_parallel/deepep/capacity.py",
            "halo/kernels/lowp/spec.py",
            "halo/models/attention/sdpa_flex_sliding.py",
            "agent-docs/models/README.md",
            "agent-docs/models/inkling2.md",
        ],
        "axes": [asdict(a) for a in AXES],
        "supported_axis_sets": supported_sorted,
        "supported_axis_labels": [render_axis_set(frozenset(s)) for s in supported_sorted],
        "axis_set_mechanisms": mechanisms,
        "single_domain_ep_rule": {
            "code": "SINGLE_DOMAIN_MULTIGROUP_EP_RACE",
            "predicate": "num_nvlink_domains == 1 and ep_size > 2 and nvlink_domain_size > (ep_size * expert_tp_size)",
            "explanation": (
                "Multiple >2-rank DeepEP dispatch groups inside a single NVLink domain race FSDP2's DP-wide "
                "collectives. Measured on 8xB300: legacy buffer deadlocks; elastic faults with invalid peer "
                "GPU memory access over NVLink."
            ),
            "safe_alternatives": [
                "expert_parallel_size = 2",
                "expert_parallel_size * expert_tensor_parallel_size == nvlink_domain_size (e.g., ep8 or ep4+etp2 on 8 GPUs)",
                "Shrink job world_size to ep_group_size",
            ],
        },
        "frozen_quantized_experts_rules": {
            "supported_model_types": ["inkling2", "inkling2_text"],
            "requirements": {
                "expert_parallel_size_min": 2,
                "expert_tensor_parallel_size": 1,
                "ep_lazy_loading": True,
                "merge_expert_lora_on_save": False,
                "use_peft": True,
                "require_non_expert_lora_target": True,
                "disallow_lowp_moe_experts": True,
            },
        },
        "kernel_toggles": {
            "sdpa_flex_sliding": {
                "env_opt_out": "HALO_FLEX_SLIDING=0",
                "applies_to_model_types": ["gemma4", "step3p7"],
                "refuses_full_determinism_when_world_gt_1": True,
            },
            "synHalo1": {
                "env_opt_in": "HALO_SYN_KERNEL=synHalo1",
                "required_compute_capability": "SM100",
                "supported_gpus": ["B200", "B300"],
                "warns_with_full_determinism": True,
            },
            "inkling2_relative_flex": {
                "applies_to_model_types": ["inkling2", "inkling2_text"],
                "auto_selected_on_cuda": True,
            },
        },
        "deepep_limits": {
            "v1_legacy_max_nvl_peers": DEEPEP_V1_MAX_NVL_PEERS,
            "v1_legacy_config_ranks": sorted(DEEPEP_V1_CONFIG_RANKS),
            "cross_node_gin_max_tokens_per_rank": GIN_MAX_TOKENS_PER_RANK,
        },
        "lowp_precisions": list(VALID_LOWP_PRECISIONS),
        "gpu_specs": {k: asdict(v) for k, v in GPU_SPECS.items()},
        "model_profiles": {k: asdict(v) for k, v in MODEL_PROFILES.items()},
        "launcher_rules": {
            "accelerate_refuses_custom_axes": True,
            "halo_launch_single_node_only": True,
            "rollout_backends": ["none", "modal", "baseten"],
        },
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Halo Cluster, Parallelism & VRAM Preflight Planner")
    p.add_argument("--export-rules-json", type=Path, default=None, help="Write canonical halo_rules.json and exit.")
    p.add_argument("--world-size", type=int, default=8)
    p.add_argument("--gpus-per-node", type=int, default=8)
    p.add_argument("--nvlink-domain-size", type=int, default=0)
    p.add_argument("--gpu-type", default="B300", choices=sorted(GPU_SPECS))
    p.add_argument("--model-profile", default="gemma4_26b_a4b", choices=sorted(MODEL_PROFILES))
    p.add_argument("--ep", type=int, default=1, dest="ep_size")
    p.add_argument("--etp", type=int, default=1, dest="expert_tp_size")
    p.add_argument("--tp", type=int, default=1, dest="tp_size")
    p.add_argument("--cp", type=int, default=1, dest="cp_size")
    p.add_argument("--pp", type=int, default=1, dest="pp_size")
    p.add_argument("--ep-scope", default="auto", choices=VALID_EP_SCOPES)
    p.add_argument("--ep-buffer-backend", default="auto", choices=VALID_EP_BUFFER_BACKENDS)
    p.add_argument("--lowp-precision", default="bf16", choices=VALID_LOWP_PRECISIONS)
    p.add_argument("--frozen-quantized-experts", action="store_true")
    p.add_argument("--use-peft", action="store_true")
    p.add_argument("--expert-lora", action="store_true")
    p.add_argument("--full-determinism", action="store_true")
    p.add_argument("--disable-flex-sliding", action="store_true")
    p.add_argument("--synhalo1", action="store_true")
    p.add_argument("--use-hsdp", action="store_true")
    p.add_argument("--zero3", action="store_true", dest="fsdp_reshard_after_forward")
    p.add_argument("--method", default="grpo/environmental")
    p.add_argument("--rollout-backend", default="modal", choices=["none", "modal", "baseten"])
    p.add_argument("--packed-microbatch-tokens", type=int, default=8192)
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.export_rules_json is not None:
        args.export_rules_json.parent.mkdir(parents=True, exist_ok=True)
        payload = export_rules_json()
        args.export_rules_json.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        print(f"Wrote Halo preflight ruleset to {args.export_rules_json}")
        return 0

    req = ClusterPreflightRequest(
        world_size=args.world_size,
        gpus_per_node=args.gpus_per_node,
        nvlink_domain_size=args.nvlink_domain_size,
        gpu_type=args.gpu_type,
        model_profile=args.model_profile,
        ep_size=args.ep_size,
        expert_tp_size=args.expert_tp_size,
        tp_size=args.tp_size,
        cp_size=args.cp_size,
        pp_size=args.pp_size,
        ep_scope=args.ep_scope,
        ep_buffer_backend=args.ep_buffer_backend,
        lowp_precision=args.lowp_precision,
        frozen_quantized_experts=args.frozen_quantized_experts,
        use_peft=args.use_peft,
        expert_lora=args.expert_lora,
        full_determinism=args.full_determinism,
        enable_sdpa_flex_sliding=not args.disable_flex_sliding,
        enable_synhalo1_kernel=args.synhalo1,
        use_hsdp=args.use_hsdp,
        fsdp_reshard_after_forward=args.fsdp_reshard_after_forward,
        method=args.method,
        rollout_backend=args.rollout_backend,
        packed_microbatch_tokens=args.packed_microbatch_tokens,
    )
    report = validate_cluster_config(req)
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.valid else "REFUSED"
        print(f"Halo Preflight: {status} ({len(report.errors)} errors, {len(report.warnings)} warnings)")
        for issue in [*report.errors, *report.warnings]:
            print(f"  [{issue.severity.upper()}] {issue.code}: {issue.message}")
            print(f"    -> Fix: {issue.remediation}")
        if report.vram_estimate is not None:
            v = report.vram_estimate
            print(
                f"  VRAM ({v.gpu_type}): {v.total_estimated_gib:.1f} / {v.gpu_capacity_gib:.1f} GiB "
                f"({v.utilization_pct:.1f}%, headroom {v.headroom_gib:+.1f} GiB)"
            )
        print(f"  Launch: {report.launch_command}")
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())

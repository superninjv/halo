# SPDX-License-Identifier: FSL-1.1-ALv2
"""Trellis-aware NeMo AutoModel distillation recipe for Inkling 2 Mini.

Subclasses NVIDIA NeMo AutoModel's `KnowledgeDistillationRecipeForNextTokenPrediction`
(`nemo_automodel/recipes/llm/kd.py`) to heal Box 12 Trellis cuts (`fit-v996-kkt` /
`fit-v915-kkt` + `dense.fit-attn-b6-out-b6.safetensors`) with zero format mismatch:

- Attaches `TrellisTableBank`, `TrellisMoEPart` (step-cached across 3x loop visits),
  Block-6 dense attention/unembed weights, and tiered unquantized continuous params
  (`controllers`, `sconv`, `queries`, optional `norms` & Block-6 scales).
- Builds exact bit-calibrated optimizer parameter groups (`BIT_LR_MULTIPLIERS`) via
  `OptimizerConfig.build_from_param_groups` so NeMo's LR scheduler drives every group.
- Supports `cp_size >= 1` via Inkling2's native `ContextParallelSharder` (`invoke_pre_embed=True`),
  forwarding `position_ids` & `padding_mask` to both teacher and student for zero-bleed
  packed attention and 4-tap convolutions.
- Uses `_ChunkedMixedKL` (`heal/distill.py`) for exact Forward + optional Reverse KL with
  hot-tunable GPU per-kind x per-role loss weights (`prompt=0.25`, `reply=1.0`,
  `highctx=1.5/0.35`, `ultra_1m=2.5/0.50`) and exact DP+CP normalization.
- Runs explicit `sync_replicated_trellis_grads`, gradient-level `L2AnchorRegularizer`,
  sharding-aware global grad clipping, periodic Fisher-weighted Viterbi re-snap,
  Phase 3 code freeze + `ContinuousEMA`, Step-0 parity abort gate, fast in-loop
  `held-v1` + `highctx-eval`, and bit-identical Box 12 export (`export_healed_cut`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

try:
    from nemo_automodel.components.distributed.context_parallel import ContextParallelSharder
    from nemo_automodel.components.distributed.tp_replicas import synchronize_tp_replica_gradients
    from nemo_automodel.components.loggers.metric_logger import MetricsSample
    from nemo_automodel.components.training.utils import clip_grad_norm, count_tail_padding
    from nemo_automodel.recipes.llm import kd, train_ft
    from nemo_automodel.recipes.llm.kd import KnowledgeDistillationRecipeForNextTokenPrediction
    from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction

    _HAS_NEMO = True
except ImportError:  # pragma: no cover - CPU unit-test environment without NeMo installed
    ContextParallelSharder = None  # type: ignore[assignment]
    synchronize_tp_replica_gradients = None  # type: ignore[assignment]
    MetricsSample = None  # type: ignore[assignment]
    clip_grad_norm = None  # type: ignore[assignment]
    count_tail_padding = None  # type: ignore[assignment]
    kd = None  # type: ignore[assignment]
    train_ft = None  # type: ignore[assignment]
    KnowledgeDistillationRecipeForNextTokenPrediction = object  # type: ignore[assignment,misc]
    TrainFinetuneRecipeForNextTokenPrediction = object  # type: ignore[assignment,misc]
    _HAS_NEMO = False

from heal.distill import DEFAULT_CHUNK, capped_log_probs, distillation_loss, position_losses, teacher_top_k
from heal.nemo_model import final_hidden, softcap, usable_head
from heal.offload import OffloadedTrellisOptimizer
from heal.pack_shards import DEFAULT_KINDS, DOC_END_SENTINEL, IGNORED_LABEL, PAD_SENTINEL
from heal.student import (
    ContinuousEMA,
    L2AnchorRegularizer,
    apply_bf16_flex_attention_patch,
    attach_trellis_cut,
    begin_step_cache,
    build_trellis_param_groups,
    clear_step_cache,
    export_healed_cut,
    freeze_all_trellis_codes,
    resnap_all_trellis_experts,
    share_flex_attention_compiles,
    sync_replicated_trellis_grads,
)
from heal.trellis import iter_trellis_parts
from heal.windows import PACK_MANIFEST, TEACHER_META, PackedWindows

logger = logging.getLogger(__name__)


# ========================================================================================
# Config Parsing & Per-Kind x Per-Role Weight Table Helpers (CPU-Testable Without NeMo)
# ========================================================================================


def _as_bool(value: Any, default: bool) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"cannot parse boolean value {value!r}")


def _as_int(value: Any, default: int) -> int:
    if value is None or value == "":
        return default
    return int(value)


def _as_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    return float(value)


def _as_opt_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("", "none", "null"):
        return None
    return float(value)


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if hasattr(obj, "to_dict"):
        return dict(obj.to_dict())
    return dict(obj)


def _resolve_dense_file(settings: dict[str, Any], fit_dir: Path | None) -> Path | None:
    explicit = settings.get("dense_file")
    if explicit not in (None, ""):
        path = Path(str(explicit))
        if not path.exists():
            raise FileNotFoundError(f"configured heal.dense_file does not exist: {path}")
        return path
    if fit_dir is None:
        return None
    out_name = str(settings.get("dense_output_name") or "")
    fit_tag = str(settings.get("fit_tag") or "")
    if "b5c64" in out_name:
        candidates = (
            "dense.fit-attn-b5c64-out-b5c64-healed.safetensors",
            "dense.fit-attn-b5c64-out-b5c64.safetensors",
        )
    elif "b5c" in out_name or "bw-kkt" in fit_tag:
        candidates = (
            "dense.fit-attn-b5c-out-b5c-healed.safetensors",
            "dense.fit-attn-b5c-out-b5c.safetensors",
        )
    elif "b6" in out_name:
        candidates = (
            "dense.fit-attn-b6-out-b6-healed.safetensors",
            "dense.fit-attn-b6-out-b6.safetensors",
        )
    else:
        candidates = (
            "dense.fit-attn-b5c-out-b5c-healed.safetensors",
            "dense.fit-attn-b5c-out-b5c.safetensors",
            "dense.fit-attn-b6-out-b6-healed.safetensors",
            "dense.fit-attn-b6-out-b6.safetensors",
        )
    for candidate in candidates:
        path = fit_dir / candidate
        if path.exists():
            return path
    raise FileNotFoundError(
        f"no matching dense file found in {fit_dir} (checked {candidates}); set heal.dense_file explicitly"
    )


def validate_heal_settings(raw_settings: Any) -> dict[str, Any]:
    """Normalize and validate the YAML `heal:` section (handling `${ENV,default}` strings)."""
    if raw_settings is None:
        raise ValueError("the YAML needs a heal: section")
    s = _to_plain_dict(raw_settings)

    for key in ("shipped_directory", "first_mxfp8_layer"):
        if s.get(key) in (None, ""):
            raise ValueError(f"heal.{key} is not set")

    s["first_mxfp8_layer"] = _as_int(s["first_mxfp8_layer"], 20)
    s["mode"] = str(s.get("mode") or "train").strip()
    s["teacher"] = str(s.get("teacher") or "live").strip()
    s["distillation"] = str(s.get("distillation") or "chunked").strip()
    s["format"] = str(s.get("format") or "trellis").strip()

    if s["mode"] not in ("train", "score", "teacher_topk", "evaluate"):
        raise ValueError("heal.mode must be train, score, teacher_topk, or evaluate")
    if s["teacher"] not in ("live", "disk") or s["distillation"] not in ("chunked", "nvidia"):
        raise ValueError("heal.teacher must be live or disk; heal.distillation must be chunked or nvidia")
    if s["teacher"] == "disk" and s["distillation"] != "chunked":
        raise ValueError("a teacher read from disk needs heal.distillation: chunked")
    if s["format"] != "trellis":
        raise ValueError("heal.format must be trellis")

    fit_dir = s.get("fit_directory") or s.get("cut_directory") or ""
    s["fit_directory"] = str(fit_dir)
    s["table_directory"] = str(s.get("table_directory") or fit_dir)
    s["fit_tag"] = str(s.get("fit_tag") or "v996-kkt")
    s["table_scope"] = str(s.get("table_scope") or "global")
    if s["table_scope"] not in ("global", "per_part"):
        raise ValueError("heal.table_scope must be global or per_part")
    if s["mode"] == "train" and not (s["fit_directory"] and s.get("export_directory")):
        raise ValueError("trellis training needs heal.fit_directory (or cut_directory) and heal.export_directory")
    s["dense_output_name"] = str(s.get("dense_output_name") or "dense.fit-attn-b6-out-b6-healed.safetensors")

    s["round_expert_inputs"] = False
    s["flex_attn_bf16_qkv"] = _as_bool(s.get("flex_attn_bf16_qkv"), True)
    s["fp32_lm_head"] = _as_bool(s.get("fp32_lm_head"), False)
    s["train_codes"] = _as_bool(s.get("train_codes"), True)
    s["train_scales"] = _as_bool(s.get("train_scales"), True)
    s["train_tables"] = _as_bool(s.get("train_tables"), True)
    s["train_controllers"] = _as_bool(s.get("train_controllers"), True)
    s["train_sconv"] = _as_bool(s.get("train_sconv"), True)
    s["train_queries"] = _as_bool(s.get("train_queries"), True)
    s["train_block6_attn_scales"] = _as_bool(s.get("train_block6_attn_scales"), False)
    s["train_norms"] = _as_bool(s.get("train_norms"), False)
    s["cache_indices"] = _as_bool(s.get("cache_indices"), True)
    s["step_cache_weights"] = _as_bool(s.get("step_cache_weights"), bool(s["cache_indices"]))
    s["offload_u_lat"] = _as_bool(s.get("offload_u_lat"), False)
    s["offload_chunk_e"] = _as_int(s.get("offload_chunk_e"), 16)
    s["release_base_expert_weights"] = _as_bool(s.get("release_base_expert_weights"), False)
    s["resnap_use_fisher"] = _as_bool(s.get("resnap_use_fisher"), True)
    s["export_at_start"] = _as_bool(s.get("export_at_start"), False)
    s["verify_step0_export"] = _as_bool(s.get("verify_step0_export"), False)
    s["skip_step0_eval"] = _as_bool(s.get("skip_step0_eval"), False)
    s["skip_final_export"] = _as_bool(s.get("skip_final_export"), False)
    s["eval_on_checkpoint"] = _as_bool(s.get("eval_on_checkpoint"), True)

    latent_dtype_str = str(s.get("latent_dtype") or "float32").strip().lower()
    if latent_dtype_str not in ("float32", "fp32", "bfloat16", "bf16"):
        raise ValueError(f"unsupported heal.latent_dtype: {latent_dtype_str!r}")
    s["latent_dtype"] = "bfloat16" if latent_dtype_str in ("bfloat16", "bf16") else "float32"

    # Numerics.
    s["seq_len"] = _as_int(s.get("seq_len"), 65536)
    s["chunk"] = _as_int(s.get("chunk"), DEFAULT_CHUNK)
    s["k"] = _as_int(s.get("k"), 64)
    s["reverse_kl_weight"] = _as_float(s.get("reverse_kl_weight"), 0.0)
    if not 0.0 <= s["reverse_kl_weight"] <= 1.0:
        raise ValueError("heal.reverse_kl_weight must be in [0.0, 1.0]")
    s["hidden_align_weight"] = _as_float(s.get("hidden_align_weight"), 0.0)
    if s["hidden_align_weight"] < 0.0:
        raise ValueError("heal.hidden_align_weight must be non-negative")
    raw_taps = s.get("hidden_align_taps", "5,23,41,48")
    if isinstance(raw_taps, (list, tuple)):
        taps = tuple(int(x) for x in raw_taps)
    else:
        taps = tuple(int(x.strip()) for x in str(raw_taps).split(",") if x.strip())
    if any(v < 0 or v > 48 for v in taps):
        raise ValueError(f"heal.hidden_align_taps must be in [0, 48], got {taps}")
    s["hidden_align_taps"] = taps
    s["resnap_every_steps"] = _as_int(s.get("resnap_every_steps"), 8)
    s["proximal_pull"] = _as_float(s.get("proximal_pull"), 0.15)
    if not 0.0 <= s["proximal_pull"] <= 1.0:
        raise ValueError("heal.proximal_pull must be in [0.0, 1.0]")
    s["phase3_freeze_codes_step"] = _as_int(s.get("phase3_freeze_codes_step"), -1)
    s["ema_decay"] = _as_float(s.get("ema_decay"), 0.99)
    s["eval_window_count"] = _as_int(s.get("eval_window_count"), 0)
    s["eval_every_steps"] = _as_int(s.get("eval_every_steps"), 0)
    s["step0_expected_kl"] = _as_opt_float(s.get("step0_expected_kl"))
    s["step0_max_kl_delta"] = _as_float(s.get("step0_max_kl_delta"), 0.0015)

    # Bit-calibrated learning rates.
    s["lr_2b"] = _as_float(s.get("lr_2b"), 2.5e-3)
    s["lr_scale"] = _as_float(s.get("lr_scale"), 1.0e-5)
    s["lr_table"] = _as_float(s.get("lr_table"), 1.0e-4)
    s["lr_controllers"] = _as_float(s.get("lr_controllers"), 2.0e-5)
    s["lr_sconv"] = _as_float(s.get("lr_sconv"), 2.0e-5)
    s["lr_queries"] = _as_float(s.get("lr_queries"), 3.0e-5)
    s["lr_block6_scales"] = _as_float(s.get("lr_block6_scales"), 1.0e-6)
    s["lr_norms"] = _as_float(s.get("lr_norms"), 1.0e-5)

    # L2 anchors (calibrated to raw-grad magnitude before AdamW normalization, matching heal_gb300x8.yaml).
    l2_raw = _to_plain_dict(s.get("l2_anchor"))
    s["l2_anchor"] = {
        "controllers": _as_float(l2_raw.get("controllers"), 1.0e-4),
        "sconv": _as_float(l2_raw.get("sconv"), 1.0e-4),
        "queries": _as_float(l2_raw.get("queries"), 1.0e-4),
        "block6_scales": _as_float(l2_raw.get("block6_scales"), 5.0e-5),
        "norms": _as_float(l2_raw.get("norms"), 5.0e-4),
    }

    # Kind names & per-kind x per-role loss weights.
    if s.get("kinds") in (None, ""):
        s["kinds"] = ",".join(DEFAULT_KINDS)
    rw_raw = _to_plain_dict(s.get("role_weights"))
    rw_defaults = {
        "default_reply": 1.0,
        "default_prompt": 0.03,
        "highctx_reply": 1.5,
        "highctx_prompt": 0.03,
        "ultra_1m_reply": 2.5,
        "ultra_1m_prompt": 0.05,
    }
    rw: dict[str, float] = {}
    for k, default_v in rw_defaults.items():
        rw[k] = _as_float(rw_raw.get(k), default_v)
    for k, v in rw_raw.items():
        if k not in rw:
            rw[k] = _as_float(v, 1.0)
    for k, v in rw.items():
        if v < 0.0:
            raise ValueError(f"heal.role_weights.{k} must be non-negative, got {v}")
    s["role_weights"] = rw

    tw_raw = _to_plain_dict(s.get("text_weight"))
    s["text_weight"] = {k: _as_float(v, 0.0) for k, v in tw_raw.items()}
    s["defensive_sec_prefix_tokens"] = _as_int(s.get("defensive_sec_prefix_tokens"), 0)
    if s["defensive_sec_prefix_tokens"] < 0:
        raise ValueError("heal.defensive_sec_prefix_tokens must be non-negative")
    s["defensive_sec_prefix_text_weight"] = _as_float(s.get("defensive_sec_prefix_text_weight"), 1.0)
    if not 0.0 <= s["defensive_sec_prefix_text_weight"] <= 1.0:
        raise ValueError("heal.defensive_sec_prefix_text_weight must be in [0.0, 1.0]")
    return s


def build_role_weight_table(settings: dict[str, Any], device: torch.device | str = "cpu") -> torch.Tensor:
    """Build 256-entry float32 lookup table mapping `kind_role.u8` -> per-token loss weight."""
    names = [n.strip() for n in str(settings.get("kinds", ",".join(DEFAULT_KINDS))).split(",") if n.strip()]
    rw = settings.get("role_weights") or {}
    default_reply = float(rw.get("default_reply", 1.0))
    default_prompt = float(rw.get("default_prompt", 0.03))

    table = torch.zeros(256, dtype=torch.float32, device=device)
    for code, name in enumerate(names):
        if code >= 127:
            break
        reply_w = float(rw.get(f"{name}_reply", default_reply))
        prompt_w = float(rw.get(f"{name}_prompt", default_prompt))
        if reply_w < 0.0 or prompt_w < 0.0:
            raise ValueError(f"role weights for {name} must be non-negative")
        table[(code << 1) | 0] = reply_w
        table[(code << 1) | 1] = prompt_w
    table[PAD_SENTINEL] = 0.0
    table[DOC_END_SENTINEL] = 0.0
    return table


def build_text_weight_table(settings: dict[str, Any], device: torch.device | str = "cpu") -> torch.Tensor:
    """Build 256-entry float32 lookup table mapping `kind_role.u8` -> hard-CE text share in [0, 1]."""
    names = [n.strip() for n in str(settings.get("kinds", ",".join(DEFAULT_KINDS))).split(",") if n.strip()]
    tw = settings.get("text_weight") or {}
    unknown = set(tw) - set(names)
    if unknown:
        raise ValueError(f"heal.text_weight names unknown kinds: {sorted(unknown)}")
    table = torch.zeros(256, dtype=torch.float32, device=device)
    for name, weight in tw.items():
        w = float(weight)
        if not 0.0 <= w <= 1.0:
            raise ValueError(f"heal.text_weight.{name} must be in [0, 1]")
        code = names.index(name)
        # Apply text CE weight to reply tokens of this kind (prompts stay teacher-only).
        table[(code << 1) | 0] = w
    table[PAD_SENTINEL] = 0.0
    table[DOC_END_SENTINEL] = 0.0
    return table


def compute_packed_text_weights(
    kind_role: torch.Tensor,
    position_ids: torch.Tensor | None,
    base_table: torch.Tensor,
    *,
    prefix_role_code: int | None = None,
    prefix_tokens: int = 0,
    prefix_weight: float = 1.0,
) -> torch.Tensor:
    """Compute per-token hard-CE text_weight [B, S] for packed documents.

    When `prefix_role_code` is set and `prefix_tokens > 0` (e.g. `defensive_sec` reply code),
    overrides the first `prefix_tokens` tokens of EVERY reply segment of that kind to
    `prefix_weight` (default 1.0 = pure Monte Carlo Context Distillation, zero refusal pull
    from the bare live teacher at the compliance decision boundary!), while keeping
    `base_table` (e.g. 0.15 CE + 0.85 live teacher KL) on the technical continuation.
    """
    tw = base_table[kind_role.long()]
    if prefix_role_code is None or prefix_tokens <= 0:
        return tw
    is_target = kind_role == int(prefix_role_code)
    if not bool(is_target.any().item()):
        return tw
    # Detect segment starts: first token, transition from non-target, or new packed doc (pos == 0).
    bsz, seqlen = is_target.shape
    prev_target = torch.zeros_like(is_target)
    if seqlen > 1:
        prev_target[:, 1:] = is_target[:, :-1]
    starts = is_target & (~prev_target)
    if position_ids is not None:
        starts = starts | (is_target & (position_ids == 0))
    idx = torch.arange(seqlen, device=kind_role.device, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
    seg_start = torch.where(starts, idx, torch.zeros_like(idx)).cummax(dim=1).values
    in_prefix = is_target & ((idx - seg_start) < int(prefix_tokens))
    return torch.where(in_prefix, torch.full_like(tw, float(prefix_weight)), tw)


def _decoder_layers_list(model: torch.nn.Module) -> list[torch.nn.Module]:
    layers = getattr(model, "layers", None)
    if layers is None and hasattr(model, "model"):
        layers = getattr(model.model, "layers", None)
    if layers is None:
        return []
    if isinstance(layers, torch.nn.ModuleDict):
        return [layers[k] for k in sorted(layers.keys(), key=int)]
    return list(layers)


@contextmanager
def capture_visit_taps(
    model: torch.nn.Module,
    tap_ids: tuple[int, ...],
    *,
    detach: bool,
    final_visit_id: int = 48,
):
    """Capture `state.partial` entering specified loop visits (`< final_visit_id`), removing hooks
    immediately in `finally` BEFORE `.backward()` so AC recompute never fires or breaks saved tensors."""
    pre_targets = {int(v) for v in tap_ids if int(v) < int(final_visit_id)}
    captured: dict[int, torch.Tensor] = {}
    if not pre_targets:
        yield captured
        return
    layers = _decoder_layers_list(model)
    if not layers:
        yield captured
        return
    visit_counter = [0]

    def _pre_hook(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
        v = visit_counter[0]
        visit_counter[0] = v + 1
        if v in pre_targets and args:
            state = args[0]
            partial = state.partial if hasattr(state, "partial") else state
            if torch.is_tensor(partial):
                captured[v] = partial.detach() if detach else partial

    handles = [layer.register_forward_pre_hook(_pre_hook) for layer in layers]
    try:
        yield captured
    finally:
        for h in handles:
            h.remove()


def compute_hidden_align_loss(
    student_taps: dict[int, torch.Tensor],
    teacher_taps: dict[int, torch.Tensor],
    token_weights: torch.Tensor,
    global_weight_sum: float,
) -> torch.Tensor:
    """Scale-invariant per-token relative MSE across matched loop taps (exact under DP + CP=8).

    Normalizes each token's squared hidden error by the teacher's per-token RMS² (`>= 1e-4`),
    making visits 5, 23, 41, and 48 naturally O(1)-balanced regardless of residual norm growth.
    """
    common = sorted(set(student_taps.keys()) & set(teacher_taps.keys()))
    w = token_weights.float().reshape(-1)
    if not common:
        return torch.zeros((), dtype=torch.float32, device=w.device)
    denom = max(float(global_weight_sum), 1e-12)
    total = torch.zeros((), dtype=torch.float32, device=w.device)
    for vid in common:
        s_h = student_taps[vid].reshape(-1, student_taps[vid].shape[-1]).float()
        t_h = teacher_taps[vid].detach().reshape(-1, teacher_taps[vid].shape[-1]).float()
        t_rms2 = t_h.square().mean(dim=-1).clamp_min(1e-4)
        rel_mse = (s_h - t_h).square().mean(dim=-1) / t_rms2
        total = total + (rel_mse * w).sum() / denom
    return total / float(len(common))


# ========================================================================================
# HealRecipe
# ========================================================================================


class HealRecipe(KnowledgeDistillationRecipeForNextTokenPrediction):
    """Distill the uncut Inkling 2 Mini into our Box 12 Trellis (or legacy grid) student."""

    def _heal_settings(self) -> dict[str, Any]:
        return validate_heal_settings(self.cfg.get("heal", None))

    def _ep_groups(self) -> tuple[Any, Any]:
        ep_group = None
        ep_rep_group = None
        moe_mesh = getattr(self, "moe_mesh", None)
        if moe_mesh is not None:
            names = getattr(moe_mesh, "mesh_dim_names", None) or ()
            if "ep" in names and moe_mesh["ep"].size() > 1:
                ep_group = moe_mesh["ep"].get_group()
            if "ep_replicate" in names and moe_mesh["ep_replicate"].size() > 1:
                ep_rep_group = moe_mesh["ep_replicate"].get_group()
        return ep_group, ep_rep_group

    def _trellis_ep_param_ids(self) -> set[int]:
        """Parameter IDs of EP-sharded local trellis tensors (`u_lat`, `scale`; excludes replicated tables)."""
        ids: set[int] = set()
        for mp in self.model_parts:
            for part in iter_trellis_parts(mp):
                for bucket in part.buckets.values():
                    if bucket.u_lat is not None and bucket.u_lat.requires_grad:
                        ids.add(id(bucket.u_lat))
                    if bucket.scale.requires_grad:
                        ids.add(id(bucket.scale))
        return ids

    def setup(self):
        if not _HAS_NEMO:
            raise RuntimeError("HealRecipe.setup() requires nemo_automodel to be installed")
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        settings = self._heal_settings()
        is_trellis = settings["format"] == "trellis"
        shipped = Path(settings["shipped_directory"])
        first_mxfp8 = int(settings["first_mxfp8_layer"])
        round_inputs = bool(settings["round_expert_inputs"])
        bf16_flex = bool(settings["flex_attn_bf16_qkv"])
        original_build = train_ft.build_model

        def _skip_base_expert_ctx(enable: bool):
            if not enable:
                return nullcontext()
            from contextlib import contextmanager
            from nemo_automodel.components.checkpoint import checkpointing as _ckpt_mod
            from nemo_automodel.components.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter

            @contextmanager
            def _ctx():
                orig_to_empty = _ckpt_mod.to_empty_parameters_only
                orig_to_hf = Inkling2StateDictAdapter.to_hf
                orig_from_hf = Inkling2StateDictAdapter.from_hf

                def _patched_to_empty(model_obj, *, device, recurse=True, dtype=None):
                    skipped = 0
                    for mod in model_obj.modules():
                        for attr in ("gate_and_up_projs", "down_projs"):
                            p = mod._parameters.get(attr)
                            if p is not None and p.numel() > 0 and not hasattr(p, "device_mesh"):
                                setattr(mod, f"_orig_{attr}_shape", tuple(p.shape))
                                mod._parameters[attr] = torch.nn.Parameter(
                                    torch.empty((0,), dtype=dtype or p.dtype, device=device),
                                    requires_grad=False,
                                )
                                skipped += 1
                    if skipped:
                        logger.info(
                            "heal: pre-skipped GPU materialization of %d unused BF16 base expert tensors (~48.9 GB saved)",
                            skipped,
                        )
                    return orig_to_empty(model_obj, device=device, recurse=recurse, dtype=dtype)

                def _patched_to_hf(self_adapter, state_dict, *a, **kw):
                    filtered = {
                        k: v
                        for k, v in state_dict.items()
                        if not (k.endswith((".gate_and_up_projs", ".down_projs")) and v.numel() == 0)
                    }
                    return orig_to_hf(self_adapter, filtered, *a, **kw)

                def _patched_from_hf(self_adapter, hf_state_dict, *a, **kw):
                    filtered = {
                        k: v
                        for k, v in hf_state_dict.items()
                        if ".mlp.experts.w13_weight" not in k and ".mlp.experts.w2_weight" not in k
                    }
                    return orig_from_hf(self_adapter, filtered, *a, **kw)

                _ckpt_mod.to_empty_parameters_only = _patched_to_empty
                Inkling2StateDictAdapter.to_hf = _patched_to_hf
                Inkling2StateDictAdapter.from_hf = _patched_from_hf
                try:
                    yield
                finally:
                    _ckpt_mod.to_empty_parameters_only = orig_to_empty
                    Inkling2StateDictAdapter.to_hf = orig_to_hf
                    Inkling2StateDictAdapter.from_hf = orig_from_hf

            return _ctx()

        def build_student(*args, **kwargs):
            fit_str = settings.get("fit_directory") or ""
            skip_base = bool(settings["release_base_expert_weights"] and fit_str)
            with _skip_base_expert_ctx(skip_base):
                model = original_build(*args, **kwargs)
            if not fit_str:
                logger.info("heal: no fit_directory (uncut model)")
            else:
                fit_dir = Path(fit_str)
                table_dir = Path(settings["table_directory"])
                dense_path = _resolve_dense_file(settings, fit_dir)
                latent_dtype = torch.bfloat16 if settings["latent_dtype"] == "bfloat16" else torch.float32
                attach_trellis_cut(
                    model,
                    fit_dir,
                    table_dir,
                    dense_path,
                    settings["fit_tag"],
                    table_scope=settings["table_scope"],
                    trainable_expert_layers=settings.get("trainable_expert_layers"),
                    trainable_code_parts=settings.get("trainable_code_parts"),
                    train_codes=(settings["train_codes"] and settings["mode"] == "train"),
                    train_scales=(settings["train_scales"] and settings["mode"] == "train"),
                    train_tables=(settings["train_tables"] and settings["mode"] == "train"),
                    train_controllers=(settings["train_controllers"] and settings["mode"] == "train"),
                    train_sconv=(settings["train_sconv"] and settings["mode"] == "train"),
                    train_queries=(settings["train_queries"] and settings["mode"] == "train"),
                    train_block6_attn_scales=(settings["train_block6_attn_scales"] and settings["mode"] == "train"),
                    block6_trainable_layers=settings.get("block6_trainable_layers"),
                    train_norms=(settings["train_norms"] and settings["mode"] == "train"),
                    cache_indices=settings["cache_indices"],
                    latent_dtype=latent_dtype,
                    offload_u_lat=settings["offload_u_lat"],
                    release_base_expert_weights=settings["release_base_expert_weights"],
                    round_inputs=False,
                    first_mxfp8_layer=first_mxfp8,
                )
            if bf16_flex:
                apply_bf16_flex_attention_patch(model)
            share_flex_attention_compiles(model)
            return model

        # Wrap optimizer.build so NeMo's lr_scheduler drives our exact bit-calibrated param groups.
        opt_cfg = getattr(self.cfg, "optimizer", None)
        orig_opt_build = opt_cfg.build if (is_trellis and opt_cfg is not None and hasattr(opt_cfg, "build")) else None

        def build_trellis_optimizer(model, *, device_mesh=None, is_peft=False):
            if settings["mode"] != "train":
                # Evaluate / score / teacher_topk freeze all parameters; return a no-op optimizer
                # so NeMo's shared setup does not fail on empty trainable parameter lists.
                return [torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)]
            optimizers = []
            for part in getattr(model, "parts", [model]):
                groups = build_trellis_param_groups(
                    part,
                    lr_2b=settings["lr_2b"],
                    lr_scale=settings["lr_scale"],
                    lr_table=settings["lr_table"],
                    lr_controllers=settings["lr_controllers"],
                    lr_sconv=settings["lr_sconv"],
                    lr_queries=settings["lr_queries"],
                    lr_block6_scales=settings["lr_block6_scales"],
                    lr_norms=settings["lr_norms"],
                )
                if not groups:
                    optimizers.extend(orig_opt_build(part, device_mesh=device_mesh, is_peft=is_peft))
                elif hasattr(opt_cfg, "build_from_param_groups"):
                    optimizers.append(opt_cfg.build_from_param_groups(groups, device_mesh=device_mesh))
                else:
                    optimizers.append(
                        torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available())
                    )
                if self._is_writer():
                    summary = [(g.get("name", "?"), len(g["params"]), g["lr"]) for g in groups]
                    logger.info("heal: built %d bit-calibrated param groups: %s", len(groups), summary)
            return optimizers

        self._heal_zero_steps = False
        ss_cfg = getattr(self.cfg, "step_scheduler", None)
        lrs_cfg = getattr(self.cfg, "lr_scheduler", None)
        if ss_cfg is not None:
            raw_ms = ss_cfg.get("max_steps", None) if hasattr(ss_cfg, "get") else getattr(ss_cfg, "max_steps", None)
            if raw_ms is not None and int(raw_ms) <= 0:
                self._heal_zero_steps = True
                cur_epochs = ss_cfg.get("num_epochs", None) if hasattr(ss_cfg, "get") else getattr(ss_cfg, "num_epochs", None)
                if not cur_epochs:
                    ss_cfg.num_epochs = 1
                warmup = 0
                if lrs_cfg is not None:
                    w = lrs_cfg.get("lr_warmup_steps", 0) if hasattr(lrs_cfg, "get") else getattr(lrs_cfg, "lr_warmup_steps", 0)
                    warmup = int(w or 0)
                ss_cfg.max_steps = max(2, warmup + 2)

        train_ft.build_model = build_student
        if orig_opt_build is not None:
            opt_cfg.build = build_trellis_optimizer
        try:
            if settings["teacher"] == "disk" or settings["mode"] in ("score", "teacher_topk"):
                TrainFinetuneRecipeForNextTokenPrediction.setup(self)
                self.teacher_model, self.teacher_pp = None, None
                self._offload_teacher_model = False
                self._setup_kd_state()
            else:
                super().setup()
        finally:
            train_ft.build_model = original_build
            if orig_opt_build is not None:
                opt_cfg.build = orig_opt_build

        self.heal_settings = settings
        self.heal_role_weights = build_role_weight_table(settings, self.dist_env.device)
        self.heal_text_weights_packed = build_text_weight_table(settings, self.dist_env.device)
        self.heal_has_text_weight = bool(self.heal_text_weights_packed.any().item())
        self.heal_codes_frozen = not bool(settings["train_codes"])
        self._last_resnap_step = 0
        self._completed_train_steps = 0

        # Validate packed dataset manifest kind_codes against configured heal.kinds so IDs never drift.
        dl = getattr(self, "train_dataloader", None)
        ds = getattr(dl, "dataset", None) if dl is not None else None
        if ds is not None and hasattr(ds, "sources"):
            cfg_names = self._kind_names()
            for src in ds.sources:
                m_codes = src.manifest.get("kind_codes")
                if isinstance(m_codes, dict):
                    for kname, kcode in m_codes.items():
                        if kname in cfg_names and cfg_names.index(kname) != int(kcode):
                            raise ValueError(
                                f"pack {src.directory} kind_codes[{kname!r}]={kcode} != heal.kinds index {cfg_names.index(kname)}"
                            )

        if is_trellis and settings["mode"] == "train":
            self.heal_l2_anchor: L2AnchorRegularizer | None = L2AnchorRegularizer(
                self.model_parts[0], settings["l2_anchor"]
            )
            ema_decay = float(settings["ema_decay"])
            self.heal_ema: ContinuousEMA | None = (
                ContinuousEMA(self.model_parts[0], decay=ema_decay)
                if (ema_decay > 0.0 and self.heal_codes_frozen)
                else None
            )
            self.heal_offload_opt: OffloadedTrellisOptimizer | None = (
                OffloadedTrellisOptimizer(
                    self.model_parts[0],
                    base_lr_2b=settings["lr_2b"],
                    chunk_e=settings["offload_chunk_e"],
                )
                if settings["offload_u_lat"]
                else None
            )
            if self.heal_offload_opt is not None and self._is_writer():
                n_gpu_grad = sum(1 for _, st, _ in self.heal_offload_opt.entries if st.grad_accum_is_cuda)
                logger.info(
                    "heal: enabled CPU-offloaded u_lat (INT16 delta_u + block-128 8-bit AdamW) across %d buckets "
                    "(grad_accum on GPU for %d/%d buckets)",
                    len(self.heal_offload_opt.entries),
                    n_gpu_grad,
                    len(self.heal_offload_opt.entries),
                )
        else:
            self.heal_l2_anchor = None
            self.heal_ema = None
            self.heal_offload_opt = None

        self._setup_profiling()

        teacher = getattr(self, "teacher_model", None)
        if teacher is not None:
            if bf16_flex:
                apply_bf16_flex_attention_patch(teacher)
            share_flex_attention_compiles(teacher)

    def _batch_token_weights(
        self,
        labels: torch.Tensor,
        *,
        kind_role: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid_target = (labels != IGNORED_LABEL).float()
        if kind_role is not None:
            return self.heal_role_weights[kind_role.long()] * valid_target
        return valid_target

    def save_checkpoint(self, epoch, step, *args, **kwargs):
        super().save_checkpoint(epoch, step, *args, **kwargs)
        if self.heal_settings.get("skip_final_export"):
            return
        exported = self._export(f"step-{step}")
        if self.heal_settings.get("eval_on_checkpoint"):
            self._evaluate(f"step-{step}")
        upload_cmd = os.environ.get("HEAL_CHECKPOINT_UPLOAD_CMD", "").strip()
        if upload_cmd and self._is_writer():
            env = {**os.environ, "HEAL_STEP_EXPORT_DIR": str(exported), "HEAL_STEP": str(step)}
            res = subprocess.run(["bash", "-c", upload_cmd], env=env, check=False)
            if res.returncode != 0:
                logger.warning("heal: checkpoint upload hook exited with code %d for step %d", res.returncode, step)

    def _export(self, name: str, *, use_ema_override: bool | None = None) -> Path:
        """Write the student in Box 12 Trellis (or legacy grid) format under export_directory/name."""
        settings = self.heal_settings
        output = Path(settings["export_directory"]) / name
        use_ema = (
            bool(use_ema_override)
            if use_ema_override is not None
            else (self.heal_ema is not None and self.heal_ema.steps > 0)
        )
        ctx = self.heal_ema.apply_shadow() if (use_ema and self.heal_ema is not None) else nullcontext()

        with ctx:
            ep_group, _ = self._ep_groups()
            fit_dir = Path(settings["fit_directory"]) if settings.get("fit_directory") else None
            dense_src = _resolve_dense_file(settings, fit_dir)
            written: list[Path] = []
            for part in self.model_parts:
                written += export_healed_cut(
                    part,
                    output,
                    source_dense_file=dense_src,
                    dense_output_name=settings["dense_output_name"],
                    ep_group=ep_group,
                    write=self._is_writer(),
                    write_sha256=True,
                )
            if self._is_writer():
                logger.info(
                    "heal: exported %d Box 12 files%s into %s",
                    len(written),
                    " (EMA)" if use_ema else "",
                    output,
                )
            return output

    def _verify_step0_export(self, export_dir: Path) -> None:
        """Abort immediately if Step-0 exported expert/table/dense tensors differ from input fit_directory."""
        if not self._is_writer() or self.heal_settings["format"] != "trellis":
            return
        from safetensors.torch import load_file

        src_dir = Path(self.heal_settings["fit_directory"])
        table_dir = Path(self.heal_settings["table_directory"])
        fit_tag = self.heal_settings["fit_tag"]

        # Verify trellis tables match byte-exact tensor equality.
        for b in (2, 3, 4, 5):
            src_t = load_file(table_dir / f"trellis-table-{b}bit.safetensors")["table"]
            exp_t = load_file(export_dir / f"trellis-table-{b}bit.safetensors")["table"]
            if not torch.equal(src_t, exp_t):
                raise RuntimeError(f"step-0 verify failed: trellis-table-{b}bit differs")

        # Verify exact 1-to-1 file set AND byte-identical tensors for ALL expert bucket files.
        src_files = sorted(p.name for p in src_dir.glob(f"layer*.fit-{fit_tag}.b*.safetensors"))
        exp_files = sorted(p.name for p in export_dir.glob(f"layer*.fit-{fit_tag}.b*.safetensors"))
        if not src_files:
            raise RuntimeError(f"step-0 verify failed: no source expert files matching fit-{fit_tag} in {src_dir}")
        if src_files != exp_files:
            missing = sorted(set(src_files) - set(exp_files))
            extra = sorted(set(exp_files) - set(src_files))
            raise RuntimeError(
                f"step-0 verify failed: expert file set mismatch (missing={missing[:5]}, extra={extra[:5]})"
            )
        checked = 0
        for fname in src_files:
            src_d = load_file(src_dir / fname)
            exp_d = load_file(export_dir / fname)
            if set(src_d.keys()) != set(exp_d.keys()):
                raise RuntimeError(f"step-0 verify failed: key mismatch in {fname}")
            for k in src_d:
                if not torch.equal(src_d[k], exp_d[k]):
                    raise RuntimeError(f"step-0 verify failed: tensor {k} in {fname} differs at step 0")
            checked += 1

        # Verify dense file exists and preserves every source dense quantized tensor identically.
        dense_src = _resolve_dense_file(self.heal_settings, src_dir)
        if dense_src is not None:
            exp_dense = export_dir / self.heal_settings["dense_output_name"]
            if not exp_dense.exists():
                raise RuntimeError(f"step-0 verify failed: missing exported dense file {exp_dense}")
            src_dense_d = load_file(dense_src)
            exp_dense_d = load_file(exp_dense)
            for k, v in src_dense_d.items():
                if k not in exp_dense_d:
                    raise RuntimeError(f"step-0 verify failed: missing dense key {k} in {exp_dense.name}")
                if not torch.equal(v, exp_dense_d[k]):
                    raise RuntimeError(f"step-0 verify failed: dense tensor {k} differs at step 0")

        logger.info(
            "heal: step-0 export verification PASSED (%d/%d expert files + 4 tables + dense bit-identical)",
            checked,
            len(src_files),
        )

    def _run_train_optim_step(self, batches, max_grad_norm: float | None = None):
        """Trellis-aware training step: step-cached 3x loop decode, exact CP+DP normalization,
        EP grad sync, L2 anchoring, global sharding-aware grad clip, Viterbi re-snap, Phase 3 EMA."""
        settings = self.heal_settings
        if settings["format"] != "trellis" or settings["distillation"] != "chunked":
            return super()._run_train_optim_step(batches, max_grad_norm)
        if self.pp_enabled:
            raise ValueError("trellis chunked healing does not support pipeline parallelism")

        model = self.model_parts[0]
        dp_cp_size = self._get_dp_group_size(include_cp=True)
        ep_group, ep_rep_group = self._ep_groups()

        # Compute exact global token-weight sum across all microbatches and DP groups.
        # Note: include_cp=False because every CP rank holds the identical pre-sharded batch!
        local_weight_sum = 0.0
        local_label_tokens = 0
        local_tokens_in_batch = 0
        for b in batches:
            lbl = b["labels"].to(self.dist_env.device, non_blocking=True)
            kr = b["kind_role"].to(self.dist_env.device, non_blocking=True) if "kind_role" in b else None
            tw = self._batch_token_weights(lbl, kind_role=kr)
            local_weight_sum += float(tw.double().sum().item())
            local_label_tokens += int((lbl != IGNORED_LABEL).sum().item())
            local_tokens_in_batch += int(lbl.numel() - count_tail_padding(lbl, IGNORED_LABEL))

        global_weight_sum = float(
            self._dp_allreduce(torch.tensor(local_weight_sum, dtype=torch.float64), include_cp=False).item()
        )
        num_label_tokens = int(
            self._dp_allreduce(torch.tensor(local_label_tokens, dtype=torch.long), include_cp=False).item()
        )
        num_tokens_in_batch = int(
            self._dp_allreduce(torch.tensor(local_tokens_in_batch, dtype=torch.long), include_cp=False).item()
        )

        loss_buffer = []
        num_batches = len(batches)
        self._set_moe_aux_loss_backward_scale(num_batches=num_batches, num_label_tokens=max(num_label_tokens, 1))

        # Step-level cache: decode looped trellis weights ONCE per microbatch on EP>1 (disabled when
        # cache_indices=False on 1xA100-40GB so 24 layers don't hold 48.9 GB of BF16 weights at once).
        use_step_cache = bool(settings.get("step_cache_weights", False))
        for i, batch in enumerate(batches):
            if use_step_cache:
                begin_step_cache(model, looped_only=True)
            try:
                local_loss, kd_loss, ce_loss = self._forward_backward_step(
                    i,
                    batch,
                    num_label_tokens=global_weight_sum,
                    num_batches=num_batches,
                )
            finally:
                if use_step_cache:
                    clear_step_cache(model)
            loss_buffer.append(local_loss)
            self._ce_loss_buffer.append(ce_loss)
            self._kd_loss_buffer.append(kd_loss)

        # Synchronize replicated TrellisTableBank grads across EP and undo `* dp_cp_size` on non-FSDP params.
        sync_replicated_trellis_grads(
            model,
            ep_group=ep_group,
            dp_cp_size=dp_cp_size,
            ep_replicate_group=ep_rep_group,
        )

        # Gradient-level L2 anchor on continuous Tier-1/Tier-2 parameters.
        if self.heal_l2_anchor is not None:
            self.heal_l2_anchor.apply_to_grads()

        synchronize_tp_replica_gradients(self.model_parts, self.device_mesh)

        # Sharding-aware global L2 clip: passes ONLY EP-sharded trellis IDs (u_lat, scale),
        # never replicated TrellisTableBank, and does NOT double-divide already-scaled grads!
        ep_axis_name = (
            "ep" if self.moe_mesh is not None and "ep" in (getattr(self.moe_mesh, "mesh_dim_names", None) or ()) else None
        )
        offload_opt = getattr(self, "heal_offload_opt", None)
        if offload_opt is not None and offload_opt.active:
            # Compute exact combined L2 norm across GPU continuous params + all CPU-offloaded u_lat buckets.
            inv_dp = 1.0 / float(dp_cp_size) if dp_cp_size > 1 else 1.0
            offload_sq = offload_opt.compute_grad_sq_norm(inv_scale=inv_dp)
            gpu_params = [p for mp in self.model_parts for p in mp.parameters() if p.grad is not None]
            gpu_sq = sum(float(p.grad.detach().double().square().sum().item()) for p in gpu_params)
            total_norm = math.sqrt(gpu_sq + offload_sq)
            clip_coef = (
                min(1.0, float(max_grad_norm) / (total_norm + 1e-6))
                if (max_grad_norm is not None and float(max_grad_norm) > 0.0)
                else 1.0
            )
            if clip_coef < 1.0:
                for p in gpu_params:
                    p.grad.mul_(clip_coef)
            grad_norm = total_norm
            ref_pg = max(
                self.optimizer[0].param_groups,
                key=lambda g: float(g.get("initial_lr") or g["lr"] or 0.0),
            )
            ref_init_lr = float(ref_pg.get("initial_lr") or ref_pg["lr"] or 1.0)
            offload_lr_scale = float(ref_pg["lr"]) / max(ref_init_lr, 1e-12)
        else:
            clip_coef = 1.0
            offload_lr_scale = 1.0
            grad_norm = clip_grad_norm(
                max_grad_norm,
                self.model_parts,
                norm_type=2.0,
                pp_enabled=False,
                device_mesh=self.device_mesh,
                moe_mesh=self.moe_mesh,
                ep_axis_name=ep_axis_name,
                ep_param_ids=self._trellis_ep_param_ids() if ep_axis_name else None,
                foreach=True,
            )

        self.checkpointer.maybe_wait_for_staging()
        for opt in self.optimizer:
            opt.step()
            opt.zero_grad()
        if offload_opt is not None and offload_opt.active:
            offload_opt.step(lr_scale=offload_lr_scale, grad_scale=clip_coef / float(max(dp_cp_size, 1)))

        if self.lr_scheduler is not None:
            for scheduler in self.lr_scheduler:
                scheduler.step(1)

        # Phase 3 code freeze + EMA, OR periodic Fisher-weighted Viterbi re-snap.
        completed_steps = int(self.step_scheduler.step) + 1
        self._completed_train_steps = completed_steps
        freeze_step = int(settings.get("phase3_freeze_codes_step", -1))
        if freeze_step >= 0 and not self.heal_codes_frozen and completed_steps >= freeze_step:
            rep = resnap_all_trellis_experts(
                model,
                self.optimizer,
                proximal_pull=settings["proximal_pull"],
                use_fisher=settings["resnap_use_fisher"],
            )
            self._last_resnap_step = completed_steps
            n_frozen = freeze_all_trellis_codes(model, drop_u_lat=False)
            self.heal_codes_frozen = True
            if float(settings["ema_decay"]) > 0.0:
                self.heal_ema = ContinuousEMA(model, decay=float(settings["ema_decay"]))
            if self._is_writer():
                logger.info(
                    "heal phase3: froze codes on %d expert parts at step %d (final resnap %.4f%% flips %s); EMA=%.4f",
                    n_frozen,
                    completed_steps,
                    rep["flip_pct"],
                    rep["by_bits"],
                    float(settings["ema_decay"]),
                )
        elif self.heal_codes_frozen:
            if self.heal_ema is not None:
                self.heal_ema.update()
        else:
            resnap_every = int(settings.get("resnap_every_steps", 0))
            if resnap_every > 0 and completed_steps % resnap_every == 0:
                rep = resnap_all_trellis_experts(
                    model,
                    self.optimizer,
                    proximal_pull=settings["proximal_pull"],
                    use_fisher=settings["resnap_use_fisher"],
                )
                self._last_resnap_step = completed_steps
                if self._is_writer():
                    logger.info(
                        "heal resnap step %d: changed=%d/%d (%.4f%%) %s",
                        completed_steps,
                        rep["changed_codes"],
                        rep["checked_codes"],
                        rep["flip_pct"],
                        rep["by_bits"],
                    )

        # Optional periodic fast eval between checkpoints.
        eval_every = int(settings.get("eval_every_steps", 0))
        if eval_every > 0 and completed_steps % eval_every == 0:
            self._evaluate(f"step-{completed_steps}")

        t = time.perf_counter()
        time_delta = max(t - self.timestamp, 1e-9)
        self.timestamp = t
        tps = num_tokens_in_batch / time_delta

        reporting_loss = self._dp_allreduce(torch.sum(torch.stack(loss_buffer)), include_cp=True).cpu().item()
        ce_loss_val = self._dp_allreduce(torch.stack(self._ce_loss_buffer).sum(), include_cp=True).item()
        kd_loss_val = self._dp_allreduce(torch.stack(self._kd_loss_buffer).sum(), include_cp=True).item()
        self._ce_loss_buffer.clear()
        self._kd_loss_buffer.clear()
        if not math.isfinite(reporting_loss):
            raise FloatingPointError(f"non-finite training loss at step {completed_steps}: {reporting_loss}")

        # Report worst-rank peak allocated HBM across all ranks so AC=OFF probes see true worst-case memory.
        local_mem_gib = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
        if dist.is_initialized() and torch.cuda.is_available():
            mem_t = torch.tensor(local_mem_gib, dtype=torch.float64, device=self.dist_env.device)
            dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
            peak_mem_gib = float(mem_t.item())
        else:
            peak_mem_gib = local_mem_gib

        return MetricsSample(
            step=self.step_scheduler.step,
            epoch=self.step_scheduler.epoch,
            metrics={
                "loss": reporting_loss,
                "ce_loss": ce_loss_val,
                "kd_loss": kd_loss_val,
                "grad_norm": grad_norm,
                "lr": self.optimizer[0].param_groups[0]["lr"],
                "mem": peak_mem_gib,
                "tps": tps,
                "tps_per_gpu": tps / max(self._get_dp_group_size(include_cp=True), 1),
                "num_tokens_per_step": num_tokens_in_batch,
                "num_label_tokens": num_label_tokens,
                "kd_ratio": self.kd_ratio,
                "temperature": getattr(self.kd_loss_fn, "temperature", 1.0),
            },
        )

    def _forward_backward_step(self, idx, batch, *, num_label_tokens, num_batches, is_train: bool = True):
        """One microbatch with optional CP sharding, zero-bleed packed metadata, and chunked mixed KL."""
        settings = self.heal_settings
        if settings["distillation"] == "nvidia":
            return super()._forward_backward_step(
                idx, batch, num_label_tokens=num_label_tokens, num_batches=num_batches, is_train=is_train
            )
        if self.pp_enabled:
            raise ValueError("the chunked step runs without pipeline parallelism")

        batch = {k: v.to(self.dist_env.device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
        teacher_ids = batch.pop("teacher_ids", None)
        teacher_log_probs = batch.pop("teacher_log_probs", None)
        kind_role = batch.pop("kind_role", None)
        token_kinds = batch.pop("token_kinds", None)
        if kind_role is not None:
            # Always derive padding_mask strictly from PAD_SENTINEL (immune to default_collater
            # overwriting padding_mask with input_ids == 0) and drop redundant attention_mask.
            batch["padding_mask"] = kind_role == PAD_SENTINEL
            batch.pop("attention_mask", None)
        if (teacher_ids is None) != (settings["teacher"] == "live"):
            raise ValueError("heal.teacher does not match the dataset (teacher predictions present or missing)")

        # Precompute per-token text_weight BEFORE CP sharding so prefix-aware context distillation
        # (`defensive_sec_prefix_tokens`) computes exact document-local reply offsets across CP boundaries.
        packed_text_weight: torch.Tensor | None = None
        if kind_role is not None:
            def_prefix_toks = int(settings.get("defensive_sec_prefix_tokens", 0))
            def_prefix_w = float(settings.get("defensive_sec_prefix_text_weight", 1.0))
            if self.heal_has_text_weight or def_prefix_toks > 0:
                names = self._kind_names()
                def_reply_code = ((names.index("defensive_sec") << 1) | 0) if ("defensive_sec" in names and def_prefix_toks > 0) else None
                packed_text_weight = compute_packed_text_weights(
                    kind_role,
                    batch.get("position_ids"),
                    self.heal_text_weights_packed,
                    prefix_role_code=def_reply_code,
                    prefix_tokens=def_prefix_toks,
                    prefix_weight=def_prefix_w,
                )

        model = self.model_parts[0]
        cp_size = getattr(self.mesh_context, "cp_size", 1)
        teacher_train_ctx = nullcontext
        teacher_fwd_kwargs: dict[str, Any]
        if cp_size > 1:
            cp_batch = {
                k: batch[k]
                for k in ("input_ids", "labels", "position_ids", "padding_mask", "attention_mask", "seq_lens", "seq_lens_padded")
                if k in batch and batch[k] is not None
            }
            cp_sharder = ContextParallelSharder(model, self.device_mesh, cp_batch, invoke_pre_embed=True)
            train_ctx, sharded = cp_sharder.shard(cp_batch)
            labels = sharded.pop("labels")
            if kind_role is not None:
                kind_role = cp_sharder.shard_token_tensor(kind_role, seq_dim=1, fill=PAD_SENTINEL)
            if packed_text_weight is not None:
                packed_text_weight = cp_sharder.shard_token_tensor(packed_text_weight, seq_dim=1, fill=0.0)
            if token_kinds is not None:
                token_kinds = cp_sharder.shard_token_tensor(token_kinds, seq_dim=1, fill=DOC_END_SENTINEL)
            if teacher_ids is not None:
                teacher_ids = cp_sharder.shard_token_tensor(teacher_ids, seq_dim=1, fill=0)
            if teacher_log_probs is not None:
                teacher_log_probs = cp_sharder.shard_token_tensor(teacher_log_probs, seq_dim=1, fill=0.0)
            fwd_kwargs = {
                k: sharded[k]
                for k in ("input_ids", "position_ids", "padding_mask", "attention_mask", "seq_lens", "seq_lens_padded")
                if k in sharded and sharded[k] is not None
            }
            if teacher_ids is None and getattr(self, "teacher_model", None) is not None:
                # Shard the live teacher through its own ContextParallelSharder so teacher pre-embed
                # CP hooks/layout match the student strictly (not running unsharded local attention!).
                teacher_cp_batch = {
                    k: batch[k]
                    for k in ("input_ids", "labels", "position_ids", "padding_mask", "attention_mask", "seq_lens", "seq_lens_padded")
                    if k in batch and batch[k] is not None
                }
                teacher_cp_sharder = ContextParallelSharder(
                    self.teacher_model, self.device_mesh, teacher_cp_batch, invoke_pre_embed=True
                )
                teacher_train_ctx, t_sharded = teacher_cp_sharder.shard(teacher_cp_batch)
                if not torch.equal(t_sharded["input_ids"], fwd_kwargs["input_ids"]):
                    raise RuntimeError("CP=8 teacher/student input_ids shard order mismatch")
                teacher_fwd_kwargs = {
                    k: t_sharded[k]
                    for k in ("input_ids", "position_ids", "padding_mask", "attention_mask", "seq_lens", "seq_lens_padded")
                    if k in t_sharded and t_sharded[k] is not None
                }
            else:
                teacher_fwd_kwargs = fwd_kwargs
        else:
            train_ctx = nullcontext
            labels = batch.pop("labels")
            fwd_kwargs = {
                k: batch[k]
                for k in ("input_ids", "position_ids", "padding_mask", "attention_mask", "seq_lens", "seq_lens_padded")
                if k in batch and batch[k] is not None
            }
            teacher_fwd_kwargs = fwd_kwargs

        timing = bool(self.heal_profile_steps)
        if timing:
            self._profile_boundary()
            torch.cuda.synchronize()
            begin = time.perf_counter()
            data_seconds = begin - self.heal_last_step_end if self.heal_last_step_end else float("nan")

        sync = (
            kd.get_sync_ctx(
                model,
                idx == num_batches - 1,
                defer_fsdp_grad_sync=getattr(self.distributed_config, "defer_fsdp_grad_sync", True),
            )
            if is_train
            else nullcontext()
        )
        fp32_head = bool(settings.get("fp32_lm_head", False))
        hid_w = float(settings.get("hidden_align_weight", 0.0)) if (is_train and teacher_ids is None) else 0.0
        hid_taps: tuple[int, ...] = tuple(settings.get("hidden_align_taps", (5, 23, 41, 48))) if hid_w > 0.0 else ()
        teacher_taps: dict[int, torch.Tensor] = {}
        student_taps: dict[int, torch.Tensor] = {}

        if teacher_ids is None:
            with torch.no_grad(), teacher_train_ctx(), capture_visit_taps(
                self.teacher_model, hid_taps, detach=True
            ) as t_cap:
                teacher_hidden = final_hidden(self.teacher_model, **teacher_fwd_kwargs)
            if hid_w > 0.0:
                teacher_taps.update(t_cap)
                if 48 in hid_taps:
                    teacher_taps[48] = teacher_hidden.detach()
            target: dict[str, Any] = {
                "kind": "live",
                "hidden": teacher_hidden.flatten(0, 1),
                "head": usable_head(self.teacher_model, fp32=fp32_head),
            }
        else:
            target = {
                "kind": "top_k",
                "ids": teacher_ids.flatten(0, 1),
                "log_probs": teacher_log_probs.flatten(0, 1),
            }

        with train_ctx(), sync:
            if kind_role is not None:
                token_weights = self._batch_token_weights(labels, kind_role=kind_role)
                if packed_text_weight is not None:
                    target["labels"] = labels.flatten()
                    target["text_weight"] = packed_text_weight.flatten()
            else:
                token_weights = (labels != IGNORED_LABEL).float()

            with capture_visit_taps(model, hid_taps, detach=False) as s_cap:
                hidden = final_hidden(model, **fwd_kwargs)
            if hid_w > 0.0:
                student_taps.update(s_cap)
                if 48 in hid_taps:
                    student_taps[48] = hidden
            if timing:
                torch.cuda.synchronize()
                forward_end = time.perf_counter()
            loss = distillation_loss(
                hidden.flatten(0, 1),
                usable_head(model, fp32=fp32_head),
                token_weights.flatten(),
                target,
                softcap(model),
                normalizer=float(num_label_tokens),
                chunk=int(settings.get("chunk", DEFAULT_CHUNK)),
                reverse_kl_weight=float(settings.get("reverse_kl_weight", 0.0)),
            )
            if hid_w > 0.0 and student_taps and teacher_taps:
                hid_loss = compute_hidden_align_loss(student_taps, teacher_taps, token_weights, float(num_label_tokens))
                if not bool(torch.isfinite(hid_loss).item()):
                    raise FloatingPointError(f"non-finite hidden_align_loss: {hid_loss.item()}")
                loss = loss + hid_w * hid_loss
                target["_last_hid_loss"] = hid_loss.detach()
            if timing:
                torch.cuda.synchronize()
                loss_end = time.perf_counter()
            if is_train:
                (loss * self._get_dp_group_size(include_cp=True)).backward()

        if timing:
            torch.cuda.synchronize()
            end = time.perf_counter()
            logger.info(
                "heal timing step %d: data %.3f s, forward %.3f s, loss %.3f s, backward %.3f s",
                self.heal_step_index,
                data_seconds,
                forward_end - begin,
                loss_end - forward_end,
                end - loss_end,
            )
            self.heal_step_index += 1
        detached = loss.detach()
        kl_part = target.get("_last_kl_loss")
        ce_part = target.get("_last_ce_loss")
        kd_out = kl_part.to(detached.dtype) if torch.is_tensor(kl_part) else detached.clone()
        ce_out = ce_part.to(detached.dtype) if torch.is_tensor(ce_part) else torch.zeros_like(detached)
        return detached.clone(), kd_out, ce_out

    def _setup_profiling(self) -> None:
        self.heal_profile_steps = int(self.heal_settings.get("profile_steps") or 0)
        self.heal_step_index = 0
        self.heal_profiler = None
        self.heal_last_step_end = None
        if not self.heal_profile_steps:
            return
        optimizers = self.optimizer if isinstance(self.optimizer, (list, tuple)) else [self.optimizer]
        for optimizer in optimizers:
            original = optimizer.step

            def timed_step(*args, _original=original, **kwargs):
                torch.cuda.synchronize()
                start = time.perf_counter()
                result = _original(*args, **kwargs)
                torch.cuda.synchronize()
                self.heal_last_step_end = time.perf_counter()
                logger.info(
                    "heal timing step %d: optimizer %.3f s",
                    self.heal_step_index - 1,
                    self.heal_last_step_end - start,
                )
                return result

            optimizer.step = timed_step

    def _profile_boundary(self) -> None:
        if not self.heal_profile_steps or not self._is_writer():
            return
        from torch.profiler import ProfilerActivity, profile

        if self.heal_step_index == 1 and self.heal_profiler is None:
            self.heal_profiler = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False)
            self.heal_profiler.__enter__()
        elif self.heal_step_index == 1 + self.heal_profile_steps and self.heal_profiler is not None:
            torch.cuda.synchronize()
            self.heal_profiler.__exit__(None, None, None)
            output = Path(self.heal_settings.get("profile_output") or ".")
            output.mkdir(parents=True, exist_ok=True)
            averages = self.heal_profiler.key_averages()
            (output / "by_cuda_time.txt").write_text(averages.table(sort_by="cuda_time_total", row_limit=40))
            (output / "by_self_cpu_time.txt").write_text(averages.table(sort_by="self_cpu_time_total", row_limit=40))
            logger.info("heal profile: steps 1-%d written to %s", self.heal_profile_steps, output)
            self.heal_profiler = None

    def _kind_names(self) -> list[str]:
        return [n.strip() for n in str(self.heal_settings.get("kinds", ",".join(DEFAULT_KINDS))).split(",") if n.strip()]

    def _evaluate_one_source(self, source: str, label: str, tag: str) -> float | None:
        """Evaluate KL, CE, and top-1 agreement per kind & role over a packed eval directory."""
        model = self.model_parts[0]
        teacher = getattr(self, "teacher_model", None)
        first_entry = str(source).split(",")[0].strip().rsplit(":", 1)[0]
        manifest = json.loads((Path(first_entry) / PACK_MANIFEST).read_text())
        eval_seq_len = int(manifest["seq_len"])
        windows = PackedWindows(str(source), eval_seq_len)
        has_disk_teacher = windows.has_teacher
        is_packed = True

        if not has_disk_teacher and teacher is None:
            logger.warning("heal eval %s (%s): skipping — no disk teacher in %s and no live teacher", label, tag, source)
            return None

        fp32_head = bool(self.heal_settings.get("fp32_lm_head", False))
        head, cap = usable_head(model, fp32=fp32_head), softcap(model)
        teacher_head = usable_head(teacher, fp32=fp32_head) if (not has_disk_teacher and teacher is not None) else None
        sums = torch.zeros(256, 4, dtype=torch.float64, device=self.dist_env.device)

        # In CP > 1 mode all CP ranks must run the identical window together; split across DP only.
        cp_size = getattr(self.mesh_context, "cp_size", 1)
        rank = self._get_dp_rank(include_cp=False)
        ranks = max(self._get_dp_group_size(include_cp=False), 1)
        count = min(int(self.heal_settings.get("eval_window_count") or len(windows)), len(windows))
        steps = -(-count // ranks)
        chunk_sz = int(self.heal_settings.get("chunk", DEFAULT_CHUNK))
        use_eval_cache = bool(self.heal_settings.get("step_cache_weights", False))

        with torch.no_grad():
            eval_t0 = time.perf_counter()
            for step in range(steps):
                step_t0 = time.perf_counter()
                logical = step * ranks + rank
                index = min(logical, count - 1) * len(windows) // count
                item = windows[index]
                batch = {k: v.to(self.dist_env.device) for k, v in item.items() if torch.is_tensor(v)}
                labels = batch.pop("labels")
                kind_role = batch.pop("kind_role", None)
                token_kinds = batch.pop("token_kinds", None)
                t_ids = batch.pop("teacher_ids", None)
                t_lp = batch.pop("teacher_log_probs", None)
                if kind_role is not None:
                    batch["padding_mask"] = kind_role == PAD_SENTINEL
                    batch.pop("attention_mask", None)

                teacher_train_ctx = nullcontext
                if cp_size > 1:
                    cp_batch = {
                        k: batch[k]
                        for k in ("input_ids", "position_ids", "padding_mask", "attention_mask")
                        if k in batch and batch[k] is not None
                    }
                    cp_batch["labels"] = labels
                    cp_sharder = ContextParallelSharder(model, self.device_mesh, cp_batch, invoke_pre_embed=True)
                    train_ctx, sharded = cp_sharder.shard(cp_batch)
                    labels = sharded.pop("labels")
                    if kind_role is not None:
                        kind_role = cp_sharder.shard_token_tensor(kind_role, seq_dim=1, fill=PAD_SENTINEL)
                    if token_kinds is not None:
                        token_kinds = cp_sharder.shard_token_tensor(token_kinds, seq_dim=1, fill=DOC_END_SENTINEL)
                    if t_ids is not None:
                        t_ids = cp_sharder.shard_token_tensor(t_ids, seq_dim=1, fill=0)
                    if t_lp is not None:
                        t_lp = cp_sharder.shard_token_tensor(t_lp, seq_dim=1, fill=0.0)
                    fwd_kwargs = {
                        k: sharded[k]
                        for k in ("input_ids", "position_ids", "padding_mask", "attention_mask")
                        if k in sharded and sharded[k] is not None
                    }
                    if not has_disk_teacher and teacher is not None:
                        t_cp_batch = {
                            k: batch[k]
                            for k in ("input_ids", "position_ids", "padding_mask", "attention_mask")
                            if k in batch and batch[k] is not None
                        }
                        t_cp_batch["labels"] = item["labels"].to(self.dist_env.device)
                        t_cp_sharder = ContextParallelSharder(teacher, self.device_mesh, t_cp_batch, invoke_pre_embed=True)
                        teacher_train_ctx, t_sharded = t_cp_sharder.shard(t_cp_batch)
                        if not torch.equal(t_sharded["input_ids"], fwd_kwargs["input_ids"]):
                            raise RuntimeError("CP=8 eval teacher/student input_ids shard order mismatch")
                        teacher_fwd_kwargs = {
                            k: t_sharded[k]
                            for k in ("input_ids", "position_ids", "padding_mask", "attention_mask")
                            if k in t_sharded and t_sharded[k] is not None
                        }
                    else:
                        teacher_fwd_kwargs = fwd_kwargs
                else:
                    train_ctx = nullcontext
                    fwd_kwargs = {
                        k: batch[k]
                        for k in ("input_ids", "position_ids", "padding_mask", "attention_mask")
                        if k in batch and batch[k] is not None
                    }
                    teacher_fwd_kwargs = fwd_kwargs

                if use_eval_cache:
                    begin_step_cache(model, looped_only=True, pre_materialize=False)
                try:
                    with train_ctx():
                        hidden = final_hidden(model, **fwd_kwargs)[0]
                finally:
                    if use_eval_cache:
                        clear_step_cache(model)

                if has_disk_teacher:
                    target: dict[str, Any] = {
                        "kind": "top_k",
                        "ids": t_ids[0],
                        "log_probs": t_lp[0],
                        "labels": labels[0],
                    }
                else:
                    with teacher_train_ctx():
                        t_hidden = final_hidden(teacher, **teacher_fwd_kwargs)[0]
                    target = {
                        "kind": "live",
                        "hidden": t_hidden,
                        "head": teacher_head,
                        "labels": labels[0],
                    }

                if logical >= count:
                    continue

                codes = kind_role[0].long() if kind_role is not None else (
                    token_kinds[0].long() if token_kinds is not None else torch.zeros_like(labels[0])
                )
                valid_lbl = labels[0] != IGNORED_LABEL

                for first in range(0, hidden.shape[0], chunk_sz):
                    part = slice(first, first + chunk_sz)
                    student_lp = capped_log_probs(hidden[part], head, cap)
                    # Always report exact Forward KL (beta=0) on eval, computing live teacher logits ONCE!
                    kl, cross_entropy, teacher_top1 = position_losses(
                        student_lp,
                        target,
                        part,
                        cap,
                        reverse_kl_weight=0.0,
                        return_teacher_top1=True,
                    )
                    agree = (student_lp.argmax(dim=-1) == teacher_top1).float()
                    part_codes = codes[part]
                    keep = valid_lbl[part] & (part_codes != PAD_SENTINEL) & (part_codes != DOC_END_SENTINEL)
                    if keep.any():
                        values = torch.stack((torch.ones_like(kl), kl, cross_entropy, agree), dim=-1)[keep].double()
                        sums.index_add_(0, part_codes[keep], values)

                if self._is_writer() and (step == 0 or step == 1 or (step + 1) % 8 == 0 or step + 1 == steps):
                    dt = time.perf_counter() - step_t0
                    tot_dt = time.perf_counter() - eval_t0
                    logger.info(
                        "heal eval %s [%s]: window %d/%d (%.2fs last, %.1fs total, peak=%.2fGB)",
                        label,
                        tag,
                        step + 1,
                        steps,
                        dt,
                        tot_dt,
                        torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0,
                    )

        if dist.is_initialized():
            dist.all_reduce(sums)

        names = self._kind_names()
        total_pos = 0.0
        total_kl = 0.0
        total_ce = 0.0
        total_agree = 0.0
        if is_packed:
            for code, name in enumerate(names):
                for is_prompt, role in ((0, "reply"), (1, "prompt")):
                    bucket = (code << 1) | is_prompt
                    cnt = float(sums[bucket, 0].item())
                    if cnt > 0:
                        kl_m = float(sums[bucket, 1].item()) / cnt
                        ce_m = float(sums[bucket, 2].item()) / cnt
                        ag_m = float(sums[bucket, 3].item()) / cnt
                        total_pos += cnt
                        total_kl += float(sums[bucket, 1].item())
                        total_ce += float(sums[bucket, 2].item())
                        total_agree += float(sums[bucket, 3].item())
                        if self._is_writer():
                            logger.info(
                                "heal eval %s [%s]: %s/%s (%d tok) KL=%.6f CE=%.6f top1=%.4f",
                                label, tag, name, role, int(cnt), kl_m, ce_m, ag_m,
                            )
        else:
            for code, name in enumerate(names):
                cnt = float(sums[code, 0].item())
                if cnt > 0:
                    total_pos += cnt
                    total_kl += float(sums[code, 1].item())
                    total_ce += float(sums[code, 2].item())
                    total_agree += float(sums[code, 3].item())
                    if self._is_writer():
                        logger.info(
                            "heal eval %s [%s]: kind %s, %d positions, KL to teacher %.6f, "
                            "cross-entropy on text %.6f, top-1 agreement %.4f",
                            label,
                            tag,
                            name,
                            int(cnt),
                            float(sums[code, 1].item()) / cnt,
                            float(sums[code, 2].item()) / cnt,
                            float(sums[code, 3].item()) / cnt,
                        )

        if total_pos > 0:
            mean_kl = total_kl / total_pos
            if self._is_writer():
                logger.info(
                    "heal eval %s [%s]: ALL (%d tok) KL=%.6f CE=%.6f top1=%.4f",
                    label,
                    tag,
                    int(total_pos),
                    mean_kl,
                    total_ce / total_pos,
                    total_agree / total_pos,
                )
            return mean_kl
        return None

    def _evaluate(self, label: str, *, use_ema_override: bool | None = None) -> dict[str, float]:
        """Score `eval_windows` (`held-v1`) and optional `highctx_eval_windows`, with EMA if active."""
        results: dict[str, float] = {}
        primary = self.heal_settings.get("eval_windows")
        highctx = self.heal_settings.get("highctx_eval_windows")
        if not primary and not highctx:
            return results

        model = self.model_parts[0]
        was_training = model.training
        model.eval()
        use_ema = (
            bool(use_ema_override)
            if use_ema_override is not None
            else (self.heal_ema is not None and self.heal_ema.steps > 0)
        )
        eval_label = f"{label} (EMA)" if use_ema else label
        ctx = self.heal_ema.apply_shadow() if (use_ema and self.heal_ema is not None) else nullcontext()
        try:
            with ctx:
                if primary:
                    kl = self._evaluate_one_source(str(primary), eval_label, "held-v1")
                    if kl is not None:
                        results["held-v1"] = kl
                if highctx:
                    kl_hc = self._evaluate_one_source(str(highctx), eval_label, "highctx")
                    if kl_hc is not None:
                        results["highctx"] = kl_hc
        finally:
            model.train(was_training)
        return results

    def _enforce_kl_parity_gate(self, metrics: dict[str, float], context_label: str) -> None:
        expected_kl = self.heal_settings.get("step0_expected_kl")
        if expected_kl is None:
            return
        if "held-v1" not in metrics:
            raise RuntimeError(
                f"STEP-0 PARITY GATE FAILED ({context_label}): held-v1 eval produced no metric "
                f"(expected={float(expected_kl):.6f}). Aborting."
            )
        measured_kl = float(metrics["held-v1"])
        exp_f = float(expected_kl)
        max_delta = float(self.heal_settings["step0_max_kl_delta"])
        if not (math.isfinite(measured_kl) and math.isfinite(exp_f)):
            raise RuntimeError(
                f"STEP-0 PARITY GATE FAILED ({context_label}): non-finite KL "
                f"(measured={measured_kl}, expected={exp_f}). Aborting."
            )
        delta = abs(measured_kl - exp_f)
        if not (delta <= max_delta):
            raise RuntimeError(
                f"STEP-0 PARITY GATE FAILED ({context_label}): measured held-v1 KL={measured_kl:.6f} vs "
                f"expected={exp_f:.6f} (|delta|={delta:.6f} > {max_delta:.6f}). Aborting."
            )
        if self._is_writer():
            logger.info(
                "heal: parity gate PASSED [%s] (KL=%.6f vs %.6f, |delta|=%.6f <= %.6f)",
                context_label,
                measured_kl,
                exp_f,
                delta,
                max_delta,
            )

    def run_train_validation_loop(self):
        mode = self.heal_settings["mode"]
        if mode == "train":
            if self.heal_settings.get("export_at_start"):
                step0_dir = self._export("step-0")
                if self.heal_settings.get("verify_step0_export"):
                    self._verify_step0_export(step0_dir)
                if dist.is_initialized():
                    dist.barrier()

            step0_metrics = (
                {}
                if (self.heal_settings.get("skip_step0_eval") and self.heal_settings.get("step0_expected_kl") is None)
                else self._evaluate("step-0")
            )
            self._enforce_kl_parity_gate(step0_metrics, "step-0")

            max_steps = 0 if getattr(self, "_heal_zero_steps", False) else int(getattr(self.step_scheduler, "max_steps", 0) or 0)
            if max_steps > 0:
                result = super().run_train_validation_loop()
                # If discrete codes were still training and final step fell off the resnap cadence,
                # perform one intentional final Fisher-Viterbi re-snap so no latent progress is lost!
                resnap_every = int(self.heal_settings.get("resnap_every_steps", 0))
                if (
                    not self.heal_codes_frozen
                    and resnap_every > 0
                    and getattr(self, "_completed_train_steps", 0) > getattr(self, "_last_resnap_step", 0)
                ):
                    rep = resnap_all_trellis_experts(
                        self.model_parts[0],
                        self.optimizer,
                        proximal_pull=self.heal_settings["proximal_pull"],
                        use_fisher=self.heal_settings["resnap_use_fisher"],
                    )
                    self._last_resnap_step = self._completed_train_steps
                    if self._is_writer():
                        logger.info(
                            "heal final resnap step %d: changed=%d/%d (%.4f%%) %s",
                            self._completed_train_steps,
                            rep["changed_codes"],
                            rep["checked_codes"],
                            rep["flip_pct"],
                            rep["by_bits"],
                        )
                use_ema_final: bool | None = None
                if self.heal_ema is not None and self.heal_ema.steps > 0:
                    raw_m = self._evaluate("final (RAW)", use_ema_override=False)
                    ema_m = self._evaluate("final (EMA)", use_ema_override=True)
                    if "held-v1" in raw_m and "held-v1" in ema_m:
                        use_ema_final = ema_m["held-v1"] <= raw_m["held-v1"]
                        if self._is_writer():
                            logger.info(
                                "heal phase3 raw-vs-ema: RAW=%.6f vs EMA=%.6f -> exporting %s",
                                raw_m["held-v1"],
                                ema_m["held-v1"],
                                "EMA" if use_ema_final else "RAW",
                            )
                    if not self.heal_settings.get("skip_final_export"):
                        self._export("final", use_ema_override=use_ema_final)
                else:
                    if not self.heal_settings.get("skip_final_export"):
                        self._export("final")
                    self._evaluate("final")
                return result
            return None

        if mode == "evaluate":
            eval_metrics = self._evaluate("loaded cut")
            self._enforce_kl_parity_gate(eval_metrics, "evaluate")
            return None

        for part in self.model_parts:
            part.eval()
        with torch.no_grad():
            return self._score() if mode == "score" else self._teacher_topk()

    def _is_writer(self) -> bool:
        return not dist.is_initialized() or dist.get_rank() == 0

    def _score(self) -> None:
        settings = self.heal_settings
        model = self.model_parts[0]
        head, cap = usable_head(model), softcap(model)
        lines = Path(settings["score_ids"]).read_text().splitlines()
        total, count, rows = 0.0, 0, []
        chunk_sz = int(settings.get("chunk", DEFAULT_CHUNK))
        for document, line in enumerate(lines):
            ids = torch.tensor([int(t) for t in line.split()], device=self.dist_env.device)
            hidden = final_hidden(model, input_ids=ids[None, :-1])[0]
            nll = torch.cat(
                [
                    -capped_log_probs(hidden[first : first + chunk_sz], head, cap)
                    .gather(-1, ids[1:][first : first + chunk_sz, None])[:, 0]
                    for first in range(0, hidden.shape[0], chunk_sz)
                ]
            )
            rows += [
                (document, position, int(target), float(v))
                for position, (target, v) in enumerate(zip(ids[1:].tolist(), nll.tolist()))
            ]
            total += float(nll.double().sum())
            count += nll.numel()
            logger.info("heal score: document %d mean %.6f over %d", document, float(nll.mean()), nll.numel())
        if self._is_writer():
            with open(settings["score_output"], "w", newline="") as out:
                writer = csv.writer(out, delimiter="\t", lineterminator="\n")
                writer.writerow(("document", "position", "target", "nll"))
                writer.writerows((d, p, t, f"{v:.9g}") for d, p, t, v in rows)
            logger.info("heal score: mean nll %.9f over %d targets -> %s", total / count, count, settings["score_output"])

    def _teacher_topk(self) -> None:
        """Write teacher top-k predictions for either a `.pack/` dir or legacy token shards."""
        settings = self.heal_settings
        model = self.model_parts[0]
        head, cap = usable_head(model), softcap(model)
        seq_len, k = int(settings["seq_len"]), int(settings.get("k", 64))
        src_path = Path(str(settings["teacher_source"]))
        output = Path(settings["teacher_output"])
        if not (src_path / PACK_MANIFEST).exists():
            raise ValueError(f"teacher_topk requires a packed .pack/ directory with {PACK_MANIFEST}: {src_path}")
        packed = PackedWindows(str(src_path), seq_len)
        count = min(int(settings.get("teacher_windows") or len(packed)), len(packed))
        if self._is_writer():
            output.mkdir(parents=True, exist_ok=True)
            if output.resolve() != src_path.resolve():
                for fname in ("input_ids.u32", "labels.i32", "position_ids.i32", "kind_role.u8", PACK_MANIFEST):
                    dst_f = output / fname
                    if not dst_f.exists():
                        try:
                            os.link(src_path / fname, dst_f)
                        except OSError:
                            shutil.copy2(src_path / fname, dst_f)
            np.memmap(output / "ids.i32", dtype=np.int32, mode="w+", shape=(count, seq_len, k)).flush()
            np.memmap(output / "log_probs.f16", dtype=np.float16, mode="w+", shape=(count, seq_len, k)).flush()
        if dist.is_initialized():
            dist.barrier()
        ids_mm = np.memmap(output / "ids.i32", dtype=np.int32, mode="r+", shape=(count, seq_len, k))
        lp_mm = np.memmap(output / "log_probs.f16", dtype=np.float16, mode="r+", shape=(count, seq_len, k))
        rank, ranks = self._get_dp_rank(include_cp=True), self._get_dp_group_size(include_cp=True)
        steps = -(-count // ranks)
        for step in range(steps):
            index = min(step * ranks + rank, count - 1)
            item = packed[index]
            hidden = final_hidden(
                model,
                input_ids=item["input_ids"].to(self.dist_env.device),
                position_ids=item["position_ids"].to(self.dist_env.device),
                padding_mask=item["padding_mask"].to(self.dist_env.device),
            )[0]
            top_ids, top_lp = teacher_top_k(hidden, head, cap, k, chunk=int(settings.get("chunk", DEFAULT_CHUNK)))
            if step * ranks + rank < count:
                ids_mm[index] = top_ids.cpu().numpy()
                lp_mm[index] = top_lp.half().cpu().numpy()
            logger.info("heal teacher_topk (packed): step %d/%d", step + 1, steps)
        ids_mm.flush()
        lp_mm.flush()
        if dist.is_initialized():
            dist.barrier()
        if self._is_writer():
            meta = {
                "packs": count,
                "windows": count,
                "seq_len": seq_len,
                "k": k,
                "source": str(src_path),
                "teacher": settings["shipped_directory"],
                "input_rounding": False,
                "flex_attn_bf16_qkv": bool(settings["flex_attn_bf16_qkv"]),
            }
            (output / TEACHER_META).write_text(json.dumps(meta, indent=2) + "\n")


def main():
    """Run the heal: NeMo's launcher starts this file under torchrun with --config."""
    from nemo_automodel.components.config._arg_parser import parse_args_and_load_config

    recipe = HealRecipe(parse_args_and_load_config(None))
    recipe.setup()
    recipe.run_train_validation_loop()


if __name__ == "__main__":
    main()

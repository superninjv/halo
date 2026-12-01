# SPDX-License-Identifier: FSL-1.1-ALv2
"""Wire Box 12 Trellis experts + Block-6 dense weights into NeMo AutoModel's Inkling 2 Mini.

Primary path (Box 12 Trellis format: `fit-v996-kkt` / `fit-v915-kkt` + `dense.fit-attn-b6-out-b6`):
- Replaces each layer's MoE expert weights (`gate_and_up_projs`, `down_projs`) during forward
  with `TrellisMoEPart.effective_weight(..., nemo_layout=True, use_step_cache=True)` so:
  - Forward matches `cut/trellis.py:decode_layer()` bit-for-bit (`max_abs_err == 0.0`).
  - Inkling2's 3x-looped layers (L6..17) decode ONCE per microbatch instead of 6x (3 forward +
    3 activation-checkpoint recompute).
  - Gradients flow cleanly into `u_lat` (STE), per-expert `scale`, and `TrellisTableBank`
    (replicated 61.4 KB tables with explicit EP all-reduce).
- Loads `dense.fit-attn-b6-out-b6.safetensors` (`144` attention matrices + `unembed.weight`
  `[200058, 2304]`) with optional FP16-STE trainable attention scales.
- Supports tiered trainability, L2 anchoring on unquantized continuous params (loop controllers,
  sconv, depth/cross-pass queries), Phase 3 frozen-code continuous EMA, opt-in BF16 FlexAttention
  Q/K/V patch, and zero-mismatch export back into exact Box 12 safetensors + `*.raw` overrides.
- Defaults `round_expert_inputs=False` (matching RX 9060 XT BF16 activations and `held-v1`,
  reclaiming 62% CPU overhead).
"""

from __future__ import annotations

import hashlib
import logging
import re
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.distributed.tensor import DTensor, distribute_tensor

from cut import trellis as cut_trellis
from heal.trellis import (
    BIT_LR_MULTIPLIERS,
    BIT_WIDTHS,
    Block6DenseLinear,
    TrellisMoEPart,
    TrellisTableBank,
    iter_trellis_parts,
    sha256_table,
)

logger = logging.getLogger(__name__)

# NeMo expert attribute -> Box 12 trellis part name / shipped matrix name.
KERNEL_MATRIX = {"gate_and_up_projs": "w13_weight", "down_projs": "w2_weight"}
TRELLIS_PART = {"gate_and_up_projs": "gate-up", "down_projs": "down"}
WRAPPER_NAMES = re.compile(r"\._checkpoint_wrapped_module|\._orig_mod")
EXPERTS_PATH = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$")
ATTN_PATH = re.compile(r"(?:^|\.)layers\.(\d+)\.attn$")
SHIPPED_PREFIX = "model.llm."
EXPORT_EXPERTS_AT_ONCE = 8

# Six attention projections NeMo fuses into `layers.{L}.attn.qkvr.weight` in exact row order.
FUSED_ATTENTION = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj")
BLOCK6_ATTENTION = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud")
TOKEN_TABLES = {"embed.weight": "embed_tokens.weight", "unembed.weight": "lm_head.weight"}

# Unquantized Tier-1 / Tier-2 continuous module patterns (clean NeMo parameter names).
CONTROLLER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.controllers\.(attn|k|v|mlp)\.(down|gain|forget)_weight$")
POST_SCONV_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(attn|mlp)_sconv\.weight$")
QUERY_RE = re.compile(
    r"(?:^|\.)(?:layers\.(\d+)\.(attn|mlp)_query\.weight|output_query\.weight|message_queries\.weight|message_kv_queries\.weight)$"
)
NORM_RE = re.compile(r"(?:^|\.)(?:layers\.(\d+)\.(?:attn_norms\.\d+|mlp_norm)\.weight|norm\.weight)$")


def clean_name(name: str) -> str:
    return WRAPPER_NAMES.sub("", name)


def expert_modules(model: nn.Module):
    """Yield (layer index, expert module) for every Inkling 2 MoE expert module."""
    parts = getattr(model, "parts", None) or [model]
    for part in parts:
        for name, module in part.named_modules():
            match = EXPERTS_PATH.search(clean_name(name))
            if match and all(hasattr(module, attr) for attr in KERNEL_MATRIX):
                yield int(match[1]), module


def attention_modules(model: nn.Module):
    """Yield (layer index, attention module) for every Inkling 2 attention module."""
    parts = getattr(model, "parts", None) or [model]
    for part in parts:
        for name, module in part.named_modules():
            match = ATTN_PATH.search(clean_name(name))
            if match and hasattr(module, "qkvr") and hasattr(module, "wo_ud"):
                yield int(match[1]), module


def _local_experts(parameter: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Local expert slice [E_local, ...] and first global expert index.

    Explicitly validates contiguous Shard(0) placement on EP DTensors so any unexpected mesh
    or placement layout fails loudly instead of silently loading the wrong expert range.
    """
    if not isinstance(parameter, DTensor):
        return parameter, 0
    local = parameter.to_local()
    placements = getattr(parameter, "placements", ())
    mesh = parameter.device_mesh
    shard0_dims = [dim for dim, p in enumerate(placements) if getattr(p, "dim", None) == 0]
    if not shard0_dims:
        if local.shape[0] == parameter.shape[0]:
            return local, 0
        raise RuntimeError(
            f"unsupported DTensor expert placement {placements!r} for shape {tuple(parameter.shape)} "
            f"(local {tuple(local.shape)})"
        )
    if len(shard0_dims) != 1:
        raise RuntimeError(f"expected single Shard(0) axis on expert DTensor, got placements={placements!r}")
    ep_dim = shard0_dims[0]
    ep_rank = mesh.get_local_rank(ep_dim)
    ep_size = mesh.size(ep_dim)
    if parameter.shape[0] % ep_size != 0:
        raise RuntimeError(
            f"global expert count {parameter.shape[0]} not divisible by ep_size {ep_size}"
        )
    expected_local = parameter.shape[0] // ep_size
    if local.numel() > 0 and local.shape[0] != expected_local:
        raise RuntimeError(
            f"local expert count {local.shape[0]} != expected {expected_local} (global={parameter.shape[0]}, ep={ep_size})"
        )
    ep_start = ep_rank * expected_local
    if ep_start + local.shape[0] > parameter.shape[0]:
        raise RuntimeError(f"expert slice [{ep_start}:{ep_start + local.shape[0]}] exceeds {parameter.shape[0]}")
    return local, ep_start


def _copy_global(parameter: torch.Tensor, value: torch.Tensor) -> None:
    """Overwrite a parameter with a full-size value, preserving DTensor sharding."""
    with torch.no_grad():
        if isinstance(parameter, DTensor):
            parameter.copy_(distribute_tensor(value.to(parameter.dtype), parameter.device_mesh, parameter.placements))
        else:
            parameter.copy_(value.to(parameter.dtype))


def _full(parameter: torch.Tensor) -> torch.Tensor:
    return parameter.full_tensor() if isinstance(parameter, DTensor) else parameter.detach()


def _parse_layer_set(spec: str | list[int] | set[int] | None, num_layers: int = 24) -> set[int] | None:
    """Parse layer selection ('*', 'all', '0-23', '6,17', '6-17', or list/set) -> set[int] or None (all)."""
    if spec is None or str(spec).strip().lower() in ("", "*", "all"):
        return None
    if isinstance(spec, (set, list, tuple)):
        return {int(x) for x in spec}
    out: set[int] = set()
    for token in str(spec).split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            lo, hi = token.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(token))
    return out


# ========================================================================================
# 1. Native Box 12 Trellis + Block-6 Attachment
# ========================================================================================


def attach_trellis_cut(
    model: nn.Module,
    fit_directory: Path,
    table_directory: Path,
    dense_file: Path | None,
    fit_tag: str,
    *,
    table_scope: str = "global",
    trainable_expert_layers: str | list[int] | set[int] | None = None,
    trainable_code_parts: str | list[str] | set[str] | None = None,
    train_codes: bool = True,
    train_scales: bool = True,
    train_tables: bool = True,
    train_controllers: bool = True,
    train_sconv: bool = True,
    train_queries: bool = True,
    train_block6_attn_scales: bool = False,
    block6_trainable_layers: str | list[int] | set[int] | None = None,
    train_norms: bool = False,
    cache_indices: bool = True,
    latent_dtype: torch.dtype = torch.float32,
    offload_u_lat: bool = False,
    release_base_expert_weights: bool = False,
    round_inputs: bool = False,
    first_mxfp8_layer: int = 20,
) -> dict[str, Any]:
    """Attach Box 12 trellis experts + block6 dense weights to Inkling2ForCausalLM.

    - Freezes all parameters first, then enables exact tiered trainability.
    - Leaves routers (`mlp.gate`), `embed_tokens`, `lm_head`, `k/v_sconv`, `l2_clip`,
      `relative_table`, and `attn_sink_proj` strictly frozen.
    - Wraps each expert module's forward to supply step-cached `TrellisMoEPart.effective_weight`
      in NeMo's `[E_local, C, R]` layout (matching interleaved gate/up directly via `.mT`).
    """
    if table_scope not in ("global", "per_part"):
        raise ValueError(f"table_scope must be 'global' or 'per_part', got {table_scope!r}")

    fit_directory = Path(fit_directory)
    table_directory = Path(table_directory)

    # Freeze entire model first so only explicitly enabled groups train.
    for param in model.parameters():
        param.requires_grad_(False)

    exp_layer_set = _parse_layer_set(trainable_expert_layers)
    b6_layer_set = _parse_layer_set(block6_trainable_layers)
    if trainable_code_parts is None or str(trainable_code_parts).strip().lower() in ("", "*", "all"):
        code_part_set: set[str] | None = None
    elif isinstance(trainable_code_parts, (set, list, tuple)):
        code_part_set = {str(x).strip() for x in trainable_code_parts}
    else:
        code_part_set = {tok.strip() for tok in str(trainable_code_parts).split(",") if tok.strip()}

    # Infer device from first expert parameter.
    first_device = next(model.parameters()).device
    for _, mod in expert_modules(model):
        first_device = _local_experts(mod._parameters["gate_and_up_projs"])[0].device
        break

    per_part_table = table_scope == "per_part"
    table_bank = TrellisTableBank(
        table_directory,
        bits=BIT_WIDTHS,
        trainable=(train_tables and not per_part_table),
    ).to(first_device)
    model.trellis_table_bank = table_bank
    model.heal_trellis_meta = {
        "fit_directory": str(fit_directory),
        "table_directory": str(table_directory),
        "dense_file": str(dense_file) if dense_file is not None else "",
        "fit_tag": fit_tag,
        "table_scope": table_scope,
    }

    # 1. Attach TrellisMoEPart to every expert module (both gate-up and down).
    exp_mods = list(expert_modules(model))
    if not exp_mods:
        raise RuntimeError("attach_trellis_cut found zero MoE expert modules in model")
    attached_experts = 0
    trainable_layers_count = 0
    for layer, module in exp_mods:
        layer_trainable = exp_layer_set is None or layer in exp_layer_set
        if layer_trainable:
            trainable_layers_count += 1
        meta_specs: dict[str, dict[str, Any]] = {}
        for attr, part_name in TRELLIS_PART.items():
            param = module._parameters[attr]
            local, ep_start = _local_experts(param)
            orig_shape = getattr(module, f"_orig_{attr}_shape", None)
            if local.numel() == 0 and orig_shape is not None:
                ep_start = 0
                ep_end = int(orig_shape[0])
                eff_shape = torch.Size(orig_shape)
                eff_stride = (int(orig_shape[1]) * int(orig_shape[2]), int(orig_shape[2]), 1)
            else:
                ep_end = ep_start + local.shape[0]
                eff_shape = param.shape
                eff_stride = param.stride()
            dev = local.device
            t_part = TrellisMoEPart(
                fit_directory,
                layer=layer,
                part=part_name,
                fit_tag=fit_tag,
                table_bank=table_bank,
                ep_start=ep_start,
                ep_end=ep_end,
                train_codes=(train_codes and layer_trainable and (code_part_set is None or part_name in code_part_set)),
                train_scales=train_scales,
                cache_indices=cache_indices,
                latent_dtype=latent_dtype,
                offload_u_lat=offload_u_lat,
                per_part_table=per_part_table,
                train_table=(train_tables and per_part_table),
                device=dev,
            )
            setattr(module, f"trellis_{attr}", t_part)
            is_dt = isinstance(param, DTensor)
            meta_specs[attr] = {
                "is_dtensor": is_dt,
                "device_mesh": param.device_mesh if is_dt else None,
                "placements": param.placements if is_dt else None,
                "shape": eff_shape,
                "stride": eff_stride,
                "dtype": param.dtype,
            }
            # Optionally release unused BF16 base expert weights on 1-GPU Colab A100 (~48.9 GB saved!).
            if release_base_expert_weights:
                if not is_dt:
                    with torch.no_grad():
                        param.data = torch.empty((0,), dtype=param.dtype, device=dev)
                elif getattr(param, "device_mesh", None) is not None and param.device_mesh.size() == 1:
                    with torch.no_grad():
                        param._local_tensor.data = torch.empty((0,), dtype=param.dtype, device=dev)
            attached_experts += 1

        _wrap_trellis_experts(
            module,
            table_bank=table_bank,
            meta_specs=meta_specs,
        )

    expected_parts = 2 * len(exp_mods)
    if attached_experts != expected_parts:
        raise RuntimeError(f"expected {expected_parts} trellis expert parts, attached {attached_experts}")

    # 2. Load dense weights (block6/block5/block4/rows/trellis attention + unembed/lm_head) from dense.fit-*.safetensors.
    loaded_dense = 0
    trainable_b6_modules = 0
    if dense_file is not None:
        dense_path = Path(dense_file)
        if not dense_path.exists():
            raise FileNotFoundError(f"configured dense_file does not exist: {dense_path}")
        loaded_dense, trainable_b6_modules = _attach_block6_dense(
            model,
            dense_path,
            train_attn_scales=train_block6_attn_scales,
            trainable_layers=b6_layer_set,
            table_bank=table_bank,
        )

    # 3. Selectively unfreeze Tier-1 / Tier-2 unquantized continuous parameters.
    unfrozen_counts = {"controllers": 0, "sconv": 0, "queries": 0, "norms": 0}
    for raw_name, param in model.named_parameters():
        name = clean_name(raw_name)
        if train_controllers and CONTROLLER_RE.search(name):
            param.requires_grad_(True)
            unfrozen_counts["controllers"] += 1
        elif train_sconv and POST_SCONV_RE.search(name):
            param.requires_grad_(True)
            unfrozen_counts["sconv"] += 1
        elif train_queries and QUERY_RE.search(name):
            param.requires_grad_(True)
            unfrozen_counts["queries"] += 1
        elif train_norms and NORM_RE.search(name):
            param.requires_grad_(True)
            unfrozen_counts["norms"] += 1

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    summary = {
        "attached_expert_parts": attached_experts,
        "trainable_expert_layers": trainable_layers_count,
        "loaded_dense_matrices": loaded_dense,
        "trainable_block6_modules": trainable_b6_modules,
        "unfrozen_unquant": unfrozen_counts,
        "trainable_local_params": trainable_params,
        "table_scope": table_scope,
        "cache_indices": cache_indices,
        "round_inputs": round_inputs,
    }
    logger.info("heal: attached Box 12 trellis cut (%s): %s", fit_tag, summary)
    return summary


def _wrap_trellis_experts(
    module: nn.Module,
    *,
    table_bank: TrellisTableBank,
    meta_specs: dict[str, dict[str, Any]],
) -> None:
    """Wrap GroupedExperts / GroupedExpertsDeepEP forward to swap in step-cached trellis weights."""
    if getattr(module, "heal_wrapped", False):
        raise RuntimeError("expert module wrapped twice")
    module.heal_wrapped = True
    module._heal_use_step_cache = False
    module._heal_meta_specs = meta_specs
    original_forward = module.forward
    module._heal_orig_forward = original_forward

    def materialize(attr: str) -> torch.Tensor:
        spec = meta_specs[attr]
        t_part: TrellisMoEPart = getattr(module, f"trellis_{attr}")
        w_local = t_part.effective_weight(
            table_bank,
            out_dtype=spec["dtype"],
            nemo_layout=True,
            use_step_cache=bool(module._heal_use_step_cache),
        )
        if spec["is_dtensor"]:
            return DTensor.from_local(
                w_local,
                spec["device_mesh"],
                spec["placements"],
                shape=spec["shape"],
                stride=spec["stride"],
            )
        return w_local

    def forward(self, x, *args, **kwargs):
        saved = {attr: self._parameters[attr] for attr in meta_specs}
        try:
            for attr in meta_specs:
                self._parameters[attr] = materialize(attr)
            return original_forward(x, *args, **kwargs)
        finally:
            for attr, orig in saved.items():
                self._parameters[attr] = orig

    module.forward = types.MethodType(forward, module)


@torch.no_grad()
def bake_trellis_experts_to_bf16(model: nn.Module) -> int:
    """One-shot decode all frozen Box 12 Trellis experts into native BF16 parameters, restoring
    each expert module's original forward and freeing packed Trellis buffers + table bank.

    Returns the exact number of baked expert parts (48 on full 24-layer Inkling-2-Mini).
    """
    table_bank: TrellisTableBank | None = getattr(model, "trellis_table_bank", None)
    if table_bank is None:
        raise RuntimeError("bake_trellis_experts_to_bf16: model has no trellis_table_bank attached")
    exp_mods = list(expert_modules(model))
    if not exp_mods:
        raise RuntimeError("bake_trellis_experts_to_bf16: found zero MoE expert modules")

    baked = 0
    for layer, mod in exp_mods:
        specs: dict[str, dict[str, Any]] = getattr(mod, "_heal_meta_specs", {})
        for attr in TRELLIS_PART:
            part: TrellisMoEPart | None = getattr(mod, f"trellis_{attr}", None)
            if part is None:
                raise RuntimeError(f"bake_trellis_experts_to_bf16: layer {layer} missing trellis_{attr}")
            spec = specs.get(attr, {})
            out_dtype = spec.get("dtype", torch.bfloat16)
            w_eff = part.effective_weight(
                table_bank,
                out_dtype=out_dtype,
                nemo_layout=True,
                use_step_cache=False,
            ).detach().contiguous()
            if spec.get("is_dtensor"):
                w_dt = DTensor.from_local(
                    w_eff,
                    spec["device_mesh"],
                    spec["placements"],
                    shape=spec["shape"],
                    stride=spec["stride"],
                )
                mod._parameters[attr] = nn.Parameter(w_dt, requires_grad=False)
            else:
                mod._parameters[attr] = nn.Parameter(w_eff, requires_grad=False)
            delattr(mod, f"trellis_{attr}")
            baked += 1
        orig_fwd = getattr(mod, "_heal_orig_forward", None)
        if orig_fwd is None:
            raise RuntimeError(f"bake_trellis_experts_to_bf16: layer {layer} missing _heal_orig_forward")
        mod.forward = orig_fwd
        delattr(mod, "_heal_orig_forward")
        if hasattr(mod, "_heal_meta_specs"):
            delattr(mod, "_heal_meta_specs")
        mod.heal_wrapped = False
        mod._heal_use_step_cache = False

    delattr(model, "trellis_table_bank")
    expected = 2 * len(exp_mods)
    if baked != expected:
        raise RuntimeError(f"bake_trellis_experts_to_bf16: baked {baked} parts, expected {expected}")
    logger.info("heal: baked %d/%d Trellis expert parts into native BF16 params", baked, expected)
    return baked


DENSE_TRELLIS_ROWS_AT_A_TIME = 16_384


def _decode_trellis_dense_tensor(
    sf,
    tensor_name: str,
    device: torch.device,
    table_bank: TrellisTableBank | None = None,
) -> torch.Tensor:
    """Decode a trellis-coded dense tensor (e.g. trellis5 `unembed.weight`) in bounded row chunks,
    matching `cut/fit_dense.py:load_fitted` bit-for-bit."""
    keys = set(sf.keys())
    meta = sf.metadata() or {}
    bits = sum(k.startswith(f"{tensor_name}.plane.") for k in keys)
    if bits <= 0:
        raise ValueError(f"{tensor_name}.start_state present without plane.* tensors")
    if f"{tensor_name}.table" in keys:
        table = sf.get_tensor(f"{tensor_name}.table").to(device).float()
    elif table_bank is not None:
        table = table_bank.get(bits).detach().to(device).float()
    else:
        table = cut_trellis.load_trellis(bits, device).table
    expected_hash = meta.get(f"{tensor_name}.table_sha256")
    actual_hash = sha256_table(table)
    if expected_hash and expected_hash != actual_hash:
        raise ValueError(
            f"{tensor_name} trellis{bits} table_sha256 mismatch: dense file expects {expected_hash[:16]}, "
            f"table_bank has {actual_hash[:16]}"
        )
    scale = sf.get_tensor(f"{tensor_name}.scale").to(device).float()
    starts_all = sf.get_tensor(f"{tensor_name}.start_state")
    p0_shape = sf.get_slice(f"{tensor_name}.plane.0").get_shape()
    rows, columns = int(starts_all.shape[0]), int(p0_shape[-1]) * 8
    shifts = torch.tensor(cut_trellis._UNPACK_SHIFTS, dtype=torch.uint8, device=device)
    out = torch.empty((rows, columns), dtype=torch.float32, device=device)
    for r0 in range(0, rows, DENSE_TRELLIS_ROWS_AT_A_TIME):
        sl = slice(r0, min(r0 + DENSE_TRELLIS_ROWS_AT_A_TIME, rows))
        p0 = sf.get_slice(f"{tensor_name}.plane.0")[sl].to(device)
        path_bits = cut_trellis.unpack_bits_device(p0, columns, shifts)
        starts = starts_all[sl].to(device)
        windows = cut_trellis.windows_from_path(starts, path_bits, cut_trellis.STATE_BITS)
        choice = torch.zeros_like(windows)
        for p_idx in range(1, bits):
            pp = sf.get_slice(f"{tensor_name}.plane.{p_idx}")[sl].to(device)
            choice |= cut_trellis.unpack_bits_device(pp, columns, shifts).long() << (p_idx - 1)
        out[sl] = table[windows, choice] * scale
    return out


def _decode_block6_tensor(
    sf,
    tensor_name: str,
    device: torch.device,
    *,
    table_bank: TrellisTableBank | None = None,
) -> torch.Tensor:
    keys = set(sf.keys())
    if f"{tensor_name}.raw" in keys:
        return sf.get_tensor(f"{tensor_name}.raw").to(device).float()
    if f"{tensor_name}.start_state" in keys:
        return _decode_trellis_dense_tensor(sf, tensor_name, device, table_bank=table_bank)
    numbers = sf.get_tensor(f"{tensor_name}.numbers").to(device)
    scales = sf.get_tensor(f"{tensor_name}.scales").to(device).float()
    return (numbers.float().unflatten(-1, (scales.shape[-1], -1)) * scales[..., None]).reshape(numbers.shape)


def _attach_block6_dense(
    model: nn.Module,
    dense_file: Path,
    *,
    train_attn_scales: bool = False,
    trainable_layers: set[int] | None = None,
    table_bank: TrellisTableBank | None = None,
) -> tuple[int, int]:
    """Load quantized dense attention + unembed matrices (`block6`/`block5`/`block4`/`rows`/`trellis`, plus `*.raw`)."""
    loaded = 0
    loaded_quant_dense = 0
    trainable_b6 = 0
    attn_mods = list(attention_modules(model))
    lm_head_mod = getattr(model, "lm_head", None)
    with safe_open(dense_file, framework="pt", device="cpu") as sf:
        keys = set(sf.keys())

        # 1. Output head (`unembed.weight` -> `lm_head.weight[:200058]`, frozen).
        if (
            "unembed.weight.numbers" in keys
            or "unembed.weight.raw" in keys
            or "unembed.weight.start_state" in keys
        ):
            lm_head = lm_head_mod
            if lm_head is not None:
                param = lm_head.weight
                dev = _local_experts(param)[0].device
                val = _decode_block6_tensor(sf, "unembed.weight", dev, table_bank=table_bank)
                full = _full(param).clone()
                full[: val.shape[0]] = val.to(full.device, full.dtype)
                if full.shape[0] > val.shape[0]:
                    full[val.shape[0] :].zero_()
                _copy_global(param, full)
                param.requires_grad_(False)
                loaded += 1
                loaded_quant_dense += 1

        # 2. Attention matrices (6 per layer: 5 fused in `attn.qkvr`, 1 in `attn.wo_ud`).
        for layer, attn_mod in attn_mods:
            layer_train_b6 = train_attn_scales and (trainable_layers is None or layer in trainable_layers)
            split_sizes = attn_mod.split_sizes  # (q, k, v, r, gate, sink)
            offsets = []
            pos = 0
            for sz in split_sizes:
                offsets.append((pos, pos + sz))
                pos += sz

            # Always initialize the full dense weights to exact fitted values first (even when
            # trainable, so any fallback or initial inspection sees exact fitted values).
            qkvr_param = attn_mod.qkvr.weight
            qkvr_dev = _local_experts(qkvr_param)[0].device
            qkvr_full = _full(qkvr_param).clone()
            qkvr_b6_parts: dict[int, Block6DenseLinear] = {}

            for idx, proj_name in enumerate(FUSED_ATTENTION):
                if proj_name == "attn_sink_proj":
                    continue  # unquantized in Box 12!
                tname = f"layers.{layer}.attn.{proj_name}.weight"
                if (
                    f"{tname}.numbers" not in keys
                    and f"{tname}.raw" not in keys
                    and f"{tname}.start_state" not in keys
                ):
                    continue
                r0, r1 = offsets[idx]
                if layer_train_b6 and f"{tname}.numbers" in keys and not isinstance(qkvr_param, DTensor):
                    b6 = Block6DenseLinear(dense_file, tname, train_scales=True, device=qkvr_dev)
                    qkvr_b6_parts[idx] = b6
                    val = b6.effective_weight(qkvr_full.dtype).detach()
                    trainable_b6 += 1
                else:
                    val = _decode_block6_tensor(sf, tname, qkvr_dev, table_bank=table_bank).to(qkvr_full.dtype)
                qkvr_full[r0:r1] = val.to(qkvr_full.device, qkvr_full.dtype)
                loaded += 1
                loaded_quant_dense += 1
            _copy_global(qkvr_param, qkvr_full)
            qkvr_param.requires_grad_(False)

            if qkvr_b6_parts:
                attn_mod.heal_qkvr_b6 = nn.ModuleDict({str(k): v for k, v in qkvr_b6_parts.items()})
                _wrap_block6_qkvr(attn_mod, offsets)

            wo_name = f"layers.{layer}.attn.wo_ud.weight"
            if (
                f"{wo_name}.numbers" in keys
                or f"{wo_name}.raw" in keys
                or f"{wo_name}.start_state" in keys
            ):
                wo_param = attn_mod.wo_ud.weight
                wo_dev = _local_experts(wo_param)[0].device
                if layer_train_b6 and f"{wo_name}.numbers" in keys and not isinstance(wo_param, DTensor):
                    b6_wo = Block6DenseLinear(dense_file, wo_name, train_scales=True, device=wo_dev)
                    attn_mod.heal_wo_b6 = b6_wo
                    _copy_global(wo_param, b6_wo.effective_weight(wo_param.dtype).detach())
                    _wrap_block6_linear(attn_mod.wo_ud, b6_wo)
                    trainable_b6 += 1
                else:
                    val_wo = _decode_block6_tensor(sf, wo_name, wo_dev, table_bank=table_bank)
                    _copy_global(wo_param, val_wo)
                wo_param.requires_grad_(False)
                loaded += 1
                loaded_quant_dense += 1

        expected_quant_dense = 6 * len(attn_mods) + (1 if lm_head_mod is not None else 0)
        if loaded_quant_dense != expected_quant_dense:
            raise ValueError(
                f"{dense_file}: loaded {loaded_quant_dense}/{expected_quant_dense} expected dense "
                f"attention+unembed matrices (refusing silent fallback to shipped BF16 weights)"
            )

        # 3. Apply any `*.raw` unquantized tensor overrides (for resuming from a healed dense file).
        # Snapshot the untouched shipped weights FIRST so L2AnchorRegularizer always anchors to
        # shipped Inkling-2-Mini across Phase 1 -> Phase 2 -> Phase 3 restarts, not drifted weights.
        raw_names = [k[:-4] for k in keys if k.endswith(".raw") and not k.startswith("unembed.")]
        if raw_names:
            native_map = _native_to_hf_param_map(model)
            shipped_anchors: dict[str, torch.Tensor] = getattr(model, "_heal_shipped_anchors", {})
            hf_to_entry = {hf: (nat, p) for nat, (hf, p) in native_map.items()}
            unmatched_raw = [r for r in raw_names if r not in hf_to_entry]
            if unmatched_raw:
                raise KeyError(
                    f"{dense_file}: {len(unmatched_raw)} .raw override(s) did not match any model parameter: "
                    f"{unmatched_raw[:8]}"
                )
            for rname in raw_names:
                nat, p = hf_to_entry[rname]
                if nat not in shipped_anchors:
                    shipped_anchors[nat] = (p.to_local() if isinstance(p, DTensor) else p).detach().clone()
                dev = _local_experts(p)[0].device
                val = sf.get_tensor(f"{rname}.raw").to(dev)
                if p.ndim == val.ndim + 1 and p.shape[0] == 1:
                    val = val.unsqueeze(0)
                _copy_global(p, val)
                loaded += 1
            model._heal_shipped_anchors = shipped_anchors

    return loaded, trainable_b6


def _wrap_block6_linear(linear_mod: nn.Linear, b6: Block6DenseLinear) -> None:
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, b6.effective_weight(x.dtype), self.bias)

    linear_mod.forward = types.MethodType(forward, linear_mod)


def _wrap_block6_qkvr(attn_mod: nn.Module, offsets: list[tuple[int, int]]) -> None:
    """Wrap fused `attn.qkvr` so trained Block-6 slices substitute differentiably into F.linear."""
    qkvr = attn_mod.qkvr
    b6_dict: nn.ModuleDict = attn_mod.heal_qkvr_b6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_w = self.weight.detach()
        chunks = []
        cursor = 0
        for idx, (r0, r1) in enumerate(offsets):
            if r0 > cursor:
                chunks.append(base_w[cursor:r0])
            if str(idx) in b6_dict:
                chunks.append(b6_dict[str(idx)].effective_weight(base_w.dtype))
            else:
                chunks.append(base_w[r0:r1])
            cursor = r1
        if cursor < base_w.shape[0]:
            chunks.append(base_w[cursor:])
        w_eff = torch.cat(chunks, dim=0)
        return F.linear(x, w_eff, self.bias)

    qkvr.forward = types.MethodType(forward, qkvr)


# ========================================================================================
# 2. Step-Level Caching, Distributed Grad Sync, Viterbi Re-Snap, L2 Anchor & EMA
# ========================================================================================


def begin_step_cache(model: nn.Module, *, looped_only: bool = True, pre_materialize: bool = True) -> None:
    """Enable step-level trellis weight caching (1 decode per layer across 3x loop visits).

    When `looped_only=True` (default), caches only the 3x-looped middle layers (`6 <= layer <= 17`),
    cutting cache VRAM in half while still eliminating 5 of 6 decodes on every looped layer.
    Pre-materializing cached weights (`pre_materialize=True`, default) OUTSIDE activation-checkpointed
    frames is MANDATORY for PyTorch non-reentrant AC (`use_reentrant=False`, used by NeMo FSDP2):
    without it, visit 0 saves STE tensors during forward and skips them on recompute, raising
    `CheckpointError`! With `pre_materialize=True`, all 3 visits see the exact same pre-built
    weight node (1 forward + 1 STE backward, 0.0 gradient error). Pass `pre_materialize=False`
    only for `torch.no_grad()` eval or legacy `use_reentrant=True` checkpointing.
    """
    table_bank: TrellisTableBank | None = getattr(model, "trellis_table_bank", None)
    for part in iter_trellis_parts(model):
        part.clear_step_cache()
    for layer, module in expert_modules(model):
        use_cache = (not looped_only) or (6 <= layer <= 17)
        module._heal_use_step_cache = use_cache
        if use_cache and pre_materialize and table_bank is not None:
            specs: dict[str, dict[str, Any]] = getattr(module, "_heal_meta_specs", {})
            for attr in TRELLIS_PART:
                t_part: TrellisMoEPart | None = getattr(module, f"trellis_{attr}", None)
                if t_part is not None:
                    out_dtype = specs.get(attr, {}).get("dtype", torch.bfloat16)
                    t_part.effective_weight(
                        table_bank,
                        out_dtype=out_dtype,
                        nemo_layout=False,
                        use_step_cache=True,
                    )


def clear_step_cache(model: nn.Module) -> None:
    """Release cached step weights immediately after backward so no stale autograd graph lingers."""
    for _, module in expert_modules(model):
        module._heal_use_step_cache = False
    for part in iter_trellis_parts(model):
        part.clear_step_cache()


@torch.no_grad()
def sync_replicated_trellis_grads(
    model: nn.Module,
    *,
    ep_group=None,
    dp_cp_size: int = 1,
    ep_replicate_group=None,
) -> None:
    """Synchronize and correctly scale gradients for all custom Trellis parameters.

    Why `1 / dp_cp_size` is mandatory (matching NeMo `kd.py:741`):
    - `_forward_backward_step` calls `(local_loss * dp_cp_size).backward()` so FSDP2's
      reduce-scatter AVG (`/ dp_cp_size`) yields the exact global gradient on FSDP params.
    - Non-FSDP trellis params (`u_lat`, `scale`, `TrellisTableBank`) are NOT divided by FSDP2!
      - Local EP-sharded `u_lat` & `scale` already received summed gradients from all tokens via
        HybridEP backward -> divide by `dp_cp_size` (and all-reduce across `ep_replicate_group`
        if `dp_size > ep_size`).
      - Replicated `TrellisTableBank` (`T_2..T_5`, 61.4 KB) & any `per_part` `local_table`
        accumulated over local experts only -> `all_reduce(SUM, ep_group)` then `/ dp_cp_size`!
    """
    inv_scale = 1.0 / max(int(dp_cp_size), 1)
    table_bank: TrellisTableBank | None = getattr(model, "trellis_table_bank", None)
    if table_bank is not None:
        table_bank.all_reduce_grads(group=ep_group, scale=inv_scale)
        if (
            ep_replicate_group is not None
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(ep_replicate_group) > 1
        ):
            for p in table_bank.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=ep_replicate_group)

    for part in iter_trellis_parts(model):
        for bucket in part.buckets.values():
            for p in (bucket.u_lat, bucket.scale):
                if p is None or p.grad is None:
                    continue
                if (
                    ep_replicate_group is not None
                    and dist.is_available()
                    and dist.is_initialized()
                    and dist.get_world_size(ep_replicate_group) > 1
                ):
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=ep_replicate_group)
                if inv_scale != 1.0:
                    p.grad.mul_(inv_scale)
            if bucket.local_table is not None and bucket.local_table.grad is not None:
                if dist.is_available() and dist.is_initialized() and ep_group is not None:
                    dist.all_reduce(bucket.local_table.grad, op=dist.ReduceOp.SUM, group=ep_group)
                if inv_scale != 1.0:
                    bucket.local_table.grad.mul_(inv_scale)


@torch.no_grad()
def resnap_all_trellis_experts(
    model: nn.Module,
    optimizer: Any = None,
    *,
    proximal_pull: float = 0.15,
    use_fisher: bool = True,
) -> dict[str, Any]:
    """Run Fisher-weighted Viterbi re-snap across every trainable TrellisMoEPart.

    Pre-builds the 4 global `cut_trellis.Trellis` error tables ONCE per resnap instead of 163x!
    """
    table_bank: TrellisTableBank = getattr(model, "trellis_table_bank")
    opt_state: dict = {}
    if optimizer is not None:
        opts = optimizer if isinstance(optimizer, (list, tuple)) else [optimizer]
        for o in opts:
            if hasattr(o, "state"):
                opt_state.update(o.state)

    trellis_cache = {
        b: cut_trellis.Trellis(table_bank.get(b).detach().float())
        for b in table_bank.bits_tuple
    }

    tot_changed = 0
    tot_checked = 0
    by_bits: dict[int, list[int]] = {b: [0, 0] for b in BIT_WIDTHS}
    for part in iter_trellis_parts(model):
        for rep in part.resnap(
            table_bank,
            opt_state,
            proximal_pull=proximal_pull,
            use_fisher=use_fisher,
            trellis_cache=trellis_cache,
        ):
            b = rep["bits"]
            tot_changed += rep["changed_codes"]
            tot_checked += rep["checked_codes"]
            by_bits[b][0] += rep["changed_codes"]
            by_bits[b][1] += rep["checked_codes"]

    return {
        "changed_codes": tot_changed,
        "checked_codes": tot_checked,
        "flip_pct": 100.0 * tot_changed / max(1, tot_checked),
        "by_bits": {
            f"b{b}": round(100.0 * ch / max(1, tot), 4) for b, (ch, tot) in by_bits.items() if tot > 0
        },
    }


@torch.no_grad()
def freeze_all_trellis_codes(model: nn.Module, *, drop_u_lat: bool = False) -> int:
    """Freeze discrete codes across all TrellisMoEParts for Phase 3 continuous polish + EMA."""
    count = 0
    for part in iter_trellis_parts(model):
        part.freeze_codes(drop_u_lat=drop_u_lat)
        count += 1
    return count


class L2AnchorRegularizer:
    """Lightweight gradient-level L2 anchor `lambda * (p - p_0)` on continuous Tier-1/Tier-2 params.

    Prevents drift in loop controllers, sconv, residual queries, block6 scales, and norms
    without extra autograd graph memory.
    """

    def __init__(self, model: nn.Module, weights_by_group: dict[str, float]):
        self.anchors: list[tuple[nn.Parameter, torch.Tensor, float]] = []
        shipped_anchors: dict[str, torch.Tensor] = getattr(model, "_heal_shipped_anchors", {})
        for raw_name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            name = clean_name(raw_name)
            lam = 0.0
            if CONTROLLER_RE.search(name):
                lam = float(weights_by_group.get("controllers", 0.0))
            elif POST_SCONV_RE.search(name):
                lam = float(weights_by_group.get("sconv", 0.0))
            elif QUERY_RE.search(name):
                lam = float(weights_by_group.get("queries", 0.0))
            elif NORM_RE.search(name):
                lam = float(weights_by_group.get("norms", 0.0))
            elif "heal_qkvr_b6" in name or "heal_wo_b6" in name:
                lam = float(weights_by_group.get("block6_scales", 0.0))
            if lam > 0.0:
                if name in shipped_anchors:
                    ref = shipped_anchors[name].to(
                        device=(param.to_local() if isinstance(param, DTensor) else param).device,
                        dtype=param.dtype,
                    )
                else:
                    ref = (param.to_local() if isinstance(param, DTensor) else param).detach().clone()
                self.anchors.append((param, ref, lam))

    @torch.no_grad()
    def apply_to_grads(self) -> None:
        for param, ref, lam in self.anchors:
            if param.grad is None:
                continue
            p_loc = param.to_local() if isinstance(param, DTensor) else param
            g_loc = param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
            g_loc.add_(p_loc - ref, alpha=lam)


class ContinuousEMA:
    """Exponential moving average over all continuous trainable parameters (Phase 3 polish).

    Excludes discrete shadow latents `u_lat` (linear averaging of shadow weights is meaningless
    once codes are frozen). Uses local shard storage so DTensor/FSDP2 works cleanly.
    """

    def __init__(self, model: nn.Module, decay: float = 0.99):
        self.decay = float(decay)
        self.steps = 0
        self.params: list[nn.Parameter] = []
        self.shadows: list[torch.Tensor] = []
        for raw_name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if raw_name.endswith(".u_lat") or raw_name.endswith("._offload_grad_anchor"):
                continue
            self.params.append(param)
            loc = param.to_local() if isinstance(param, DTensor) else param
            self.shadows.append(loc.detach().float().clone())

    @torch.no_grad()
    def update(self) -> None:
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        for param, shadow in zip(self.params, self.shadows):
            loc = param.to_local() if isinstance(param, DTensor) else param
            shadow.mul_(d).add_(loc.detach().float(), alpha=1.0 - d)

    @contextmanager
    def apply_shadow(self):
        """Temporarily swap EMA weights into the model for evaluation or final export."""
        backups = []
        with torch.no_grad():
            for param, shadow in zip(self.params, self.shadows):
                loc = param.to_local() if isinstance(param, DTensor) else param
                backups.append(loc.detach().clone())
                loc.copy_(shadow.to(loc.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for param, backup in zip(self.params, backups):
                    loc = param.to_local() if isinstance(param, DTensor) else param
                    loc.copy_(backup)


def build_trellis_param_groups(
    model: nn.Module,
    *,
    lr_2b: float = 2.5e-3,
    lr_scale: float = 1.0e-5,
    lr_table: float = 1.0e-4,
    lr_controllers: float = 2.0e-5,
    lr_sconv: float = 2.0e-5,
    lr_queries: float = 3.0e-5,
    lr_block6_scales: float = 1.0e-6,
    lr_norms: float = 1.0e-5,
    default_lr: float = 2.0e-5,
) -> list[dict[str, Any]]:
    """Construct exact bit-calibrated optimizer parameter groups for the entire student."""
    seen: set[int] = set()
    groups: list[dict[str, Any]] = []

    # 1. Trellis expert buckets (bit-width calibrated u_lat + per-expert scale + optional per-part table).
    u_lat_by_b: dict[int, list[nn.Parameter]] = {b: [] for b in BIT_WIDTHS}
    scales_all: list[nn.Parameter] = []
    local_tables: list[nn.Parameter] = []
    for part in iter_trellis_parts(model):
        for key, bucket in part.buckets.items():
            b = int(key)
            if bucket.u_lat is not None and bucket.u_lat.requires_grad:
                u_lat_by_b[b].append(bucket.u_lat)
                seen.add(id(bucket.u_lat))
            if bucket.scale.requires_grad:
                scales_all.append(bucket.scale)
                seen.add(id(bucket.scale))
            if bucket.local_table is not None and bucket.local_table.requires_grad:
                local_tables.append(bucket.local_table)
                seen.add(id(bucket.local_table))

    for b in BIT_WIDTHS:
        if u_lat_by_b[b]:
            groups.append(
                {
                    "params": u_lat_by_b[b],
                    "lr": float(lr_2b) * BIT_LR_MULTIPLIERS[b],
                    "weight_decay": 0.0,
                    "name": f"trellis_u_lat_b{b}",
                }
            )
    if scales_all:
        groups.append({"params": scales_all, "lr": float(lr_scale), "weight_decay": 0.0, "name": "trellis_scales"})

    table_bank: TrellisTableBank | None = getattr(model, "trellis_table_bank", None)
    global_tables = (
        [p for p in table_bank.parameters() if p.requires_grad and id(p) not in seen] if table_bank is not None else []
    )
    for p in global_tables:
        seen.add(id(p))
    all_tables = global_tables + local_tables
    if all_tables:
        groups.append({"params": all_tables, "lr": float(lr_table), "weight_decay": 0.0, "name": "trellis_tables"})

    # 2. Tier-1 & Tier-2 continuous unquantized + Block6 scales.
    buckets_cont: dict[str, tuple[float, list[nn.Parameter]]] = {
        "controllers": (float(lr_controllers), []),
        "sconv": (float(lr_sconv), []),
        "queries": (float(lr_queries), []),
        "block6_scales": (float(lr_block6_scales), []),
        "norms": (float(lr_norms), []),
        "other": (float(default_lr), []),
    }
    for raw_name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen or raw_name.endswith("._offload_grad_anchor"):
            continue
        seen.add(id(param))
        name = clean_name(raw_name)
        if CONTROLLER_RE.search(name):
            buckets_cont["controllers"][1].append(param)
        elif POST_SCONV_RE.search(name):
            buckets_cont["sconv"][1].append(param)
        elif QUERY_RE.search(name):
            buckets_cont["queries"][1].append(param)
        elif "heal_qkvr_b6" in name or "heal_wo_b6" in name:
            buckets_cont["block6_scales"][1].append(param)
        elif NORM_RE.search(name):
            buckets_cont["norms"][1].append(param)
        else:
            buckets_cont["other"][1].append(param)

    for gname, (glr, plist) in buckets_cont.items():
        if plist:
            groups.append({"params": plist, "lr": glr, "weight_decay": 0.0, "name": gname})
    return groups


# ========================================================================================
# 3. BF16 FlexAttention Q/K/V Optimization Patch (Opt-In, Gated by Minute-0 Parity Probe)
# ========================================================================================


_SHARED_FLEX_ATTENTION = None
_SHARED_CREATE_BLOCK_MASK = None


def share_flex_attention_compiles(model: nn.Module) -> int:
    """Share one pair of `torch.compile(flex_attention)` / `torch.compile(create_block_mask)`
    callables across all 24 Inkling2FlexAttention layers instead of 24 redundant per-layer
    compiles (~10+ min cold start -> ~15s, bit-identical math)."""
    global _SHARED_FLEX_ATTENTION, _SHARED_CREATE_BLOCK_MASK
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    # Sharing one compiled callable across local/global windows, train/eval seq_lens, and
    # no_grad teacher vs grad student easily exceeds Dynamo's default recompile_limit=8.
    try:
        import torch._dynamo as _dynamo

        _dynamo.config.recompile_limit = max(int(getattr(_dynamo.config, "recompile_limit", 8)), 64)
        _dynamo.config.cache_size_limit = max(int(getattr(_dynamo.config, "cache_size_limit", 8)), 64)
    except Exception:
        pass

    if _SHARED_FLEX_ATTENTION is None:
        _SHARED_FLEX_ATTENTION = torch.compile(flex_attention, fullgraph=True, dynamic=False)
    if _SHARED_CREATE_BLOCK_MASK is None:
        _SHARED_CREATE_BLOCK_MASK = torch.compile(create_block_mask, fullgraph=True, dynamic=False)

    shared = 0
    for _, attn_mod in attention_modules(model):
        flex = getattr(attn_mod, "flex", None)
        if flex is None:
            continue
        flex._attention = _SHARED_FLEX_ATTENTION
        flex._make_mask = _SHARED_CREATE_BLOCK_MASK
        shared += 1
    if shared:
        logger.info("heal: shared compiled FlexAttention/BlockMask across %d layers", shared)
    return shared


def apply_bf16_flex_attention_patch(model: nn.Module) -> int:
    """Patch Inkling2FlexAttention modules to pass BF16 Q/K/V into Triton flex_attention
    (keeping `score_mod`, `profiles`, `sink`, and `lse` in FP32).

    Maryland profiling showed FP32 FlexAttention Q/K/V accounted for 51.4-60% of CUDA time
    on Blackwell; Inkling 2 Mini's native attention matmuls are BF16 Q/K/V with FP32 score
    accumulation. Always gate with the Minute-0 KL parity probe (<0.0015 KL vs FP32).
    """
    patched = 0
    for _, attn_mod in attention_modules(model):
        flex = getattr(attn_mod, "flex", None)
        if flex is None or getattr(flex, "_heal_bf16_patched", False):
            continue
        _patch_one_flex_module(flex)
        patched += 1
    if patched:
        logger.info("heal: enabled BF16 Q/K/V FlexAttention patch on %d layers", patched)
    return patched


def _patch_one_flex_module(flex: nn.Module) -> None:
    import os
    from torch.nn.attention.flex_attention import AuxRequest

    flex._heal_bf16_patched = True

    def forward_bf16(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        profiles: torch.Tensor,
        sink: torch.Tensor,
        valid: torch.Tensor,
        key_valid: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        key_positions: torch.Tensor | None = None,
        query_offset: int = 0,
    ) -> torch.Tensor:
        if q.device.type != "cuda":
            raise ValueError("Inkling2 flex attention requires CUDA; use attn='eager' on CPU")
        batch, sequence = valid.shape
        key_valid = valid if key_valid is None else key_valid
        key_sequence = key_valid.shape[1]
        if (positions is None) != (key_positions is None):
            raise ValueError("Packed attention requires both query and key positions")
        window, extent, scale = self.window, profiles.shape[-1], self.scale

        # Cache BlockMask per forward on `valid` so 24 layers x 2 (or 48 visits) build only 2 masks
        # (local W=1024 + full W=None) instead of 48+ redundant `create_block_mask` kernel launches!
        mask_cache = getattr(valid, "_heal_flex_mask_cache", None)
        if mask_cache is None:
            mask_cache = {}
            setattr(valid, "_heal_flex_mask_cache", mask_cache)
        mask_key = (
            window,
            batch,
            sequence,
            key_sequence,
            int(query_offset),
            id(key_valid),
            id(positions),
            id(key_positions),
        )
        cached_entry = mask_cache.get(mask_key)
        if (
            cached_entry is not None
            and cached_entry[0] is key_valid
            and cached_entry[1] is positions
            and cached_entry[2] is key_positions
        ):
            block_mask = cached_entry[3]
        else:
            def mask(b: torch.Tensor, h: torch.Tensor, qi: torch.Tensor, ki: torch.Tensor) -> torch.Tensor:
                allowed = (qi < sequence) & (ki < key_sequence) & (ki <= qi + query_offset)
                allowed = allowed & valid[b, qi.clamp(max=sequence - 1)] & key_valid[b, ki.clamp(max=key_sequence - 1)]
                if positions is not None and key_positions is not None:
                    query_origin = qi + query_offset - positions[b, qi.clamp(max=sequence - 1)]
                    key_origin = ki - key_positions[b, ki.clamp(max=key_sequence - 1)]
                    allowed = allowed & (query_origin == key_origin)
                return allowed if window is None else allowed & (qi + query_offset - ki < window)

            with torch.no_grad():
                block_mask = self._make_mask(mask, batch, None, sequence, key_sequence, device=q.device)
            mask_cache[mask_key] = (key_valid, positions, key_positions, block_mask)

        def score_mod(
            score: torch.Tensor, b: torch.Tensor, h: torch.Tensor, qi: torch.Tensor, ki: torch.Tensor
        ) -> torch.Tensor:
            distance = qi + query_offset - ki
            relative = profiles[b, h, qi.clamp(max=sequence - 1), distance.clamp(0, extent - 1)].float()
            relative = torch.where((distance >= 0) & (distance < extent), relative, 0.0)
            return score.float() * scale + relative

        pad = max(16, 1 << (q.shape[-1] - 1).bit_length()) - q.shape[-1]
        q_in = F.pad(q.transpose(1, 2).to(torch.bfloat16), (0, pad))
        k_in = F.pad(k.transpose(1, 2).to(torch.bfloat16), (0, pad))
        v_in = F.pad(v.transpose(1, 2).to(torch.bfloat16), (0, pad))
        kernel_opts: dict[str, Any] = {"BACKEND": "TRITON"}
        # On SM100/SM103 (Blackwell/GB300), default BF16 head_dim=128 backward tiles with a captured
        # relative-profile tensor can exceed the 227 KiB shared-memory limit per CTA.
        if (
            os.environ.get("HEAL_FLEX_DEFAULT_TILES", "0") != "1"
            and torch.cuda.get_device_capability(q.device)[0] >= 10
        ):
            kernel_opts.update({"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32})
        attended, auxiliary = self._attention(
            q_in,
            k_in,
            v_in,
            score_mod=score_mod,
            block_mask=block_mask,
            scale=1.0,
            enable_gqa=True,
            return_aux=AuxRequest(lse=True),
            kernel_options=kernel_opts,
        )
        factor = torch.sigmoid(auxiliary.lse.float() - sink.float().transpose(1, 2))
        return (attended[..., : q.shape[-1]].float() * factor.unsqueeze(-1)).transpose(1, 2)

    flex.forward = types.MethodType(forward_bf16, flex)


# ========================================================================================
# 4. Zero-Mismatch Export (Trellis Experts + Tables + Dense Block-6 + Healed `*.raw`)
# ========================================================================================


def _native_to_hf_param_map(model: nn.Module) -> dict[str, tuple[str, nn.Parameter]]:
    """Map clean native parameter name -> (checkpoint tensor name without model.llm., param)."""
    mapping: dict[str, tuple[str, nn.Parameter]] = {}
    for raw_name, param in model.named_parameters():
        name = clean_name(raw_name)
        bare = name[6:] if name.startswith("model.") else name
        if bare == "norm.weight":
            mapping[name] = ("norm.weight", param)
        elif bare == "embed_norm.weight":
            mapping[name] = ("embed_norm.weight", param)
        elif bare == "output_query.weight":
            mapping[name] = ("attn_res.output_query", param)
        elif bare == "message_queries.weight":
            mapping[name] = ("middle_cycle_cross_pass_queries", param)
        elif bare == "message_kv_queries.weight":
            mapping[name] = ("middle_cycle_cross_pass_kv_queries", param)
        elif m := re.fullmatch(r"layers\.(\d+)\.(attn|mlp)_query\.weight", bare):
            layer, kind = int(m[1]), m[2]
            idx = layer - 1 if kind == "attn" else layer
            mapping[name] = (f"attn_res.{kind}_queries.{idx}", param)
        elif m := re.fullmatch(r"layers\.(\d+)\.attn_norms\.(\d+)\.weight", bare):
            layer, idx = int(m[1]), int(m[2])
            is_local = layer in getattr(model, "text_config", model.config).local_layer_ids
            hf_leaf = "attn_norm.weight" if is_local else ("q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight")[idx]
            mapping[name] = (f"layers.{layer}.{hf_leaf}", param)
        elif m := re.fullmatch(r"layers\.(\d+)\.(mlp_norm\.weight|(?:attn|mlp)_sconv\.weight|controllers\.(?:attn|k|v|mlp)\.(?:down|gain|forget)_weight)", bare):
            mapping[name] = (f"layers.{m[1]}.{m[2]}", param)
    return mapping


@torch.no_grad()
def export_healed_cut(
    model: nn.Module,
    output_directory: Path,
    *,
    source_dense_file: Path | None = None,
    dense_output_name: str = "dense.fit-attn-b6-out-b6-healed.safetensors",
    ep_group=None,
    write: bool = True,
    write_sha256: bool = True,
) -> list[Path]:
    """Export the complete healed Box 12 Trellis + Block-6 + unquantized cut cleanly.

    Every rank MUST call this (EP gather and FSDP full_tensor are collectives); only the
    rank with `write=True` touches disk. Written files decode bit-identically (`max_abs_err == 0.0`)
    through unmodified `cut/trellis.py:decode_layer()`, `cut/fit_dense.py:load_fitted()`, and
    `cut/grids.py:MemberCut` (with `*:unquant:fit=attn-b6-out-b6-healed`).
    """
    output_directory = Path(output_directory)
    table_bank: TrellisTableBank = getattr(model, "trellis_table_bank")
    written: list[Path] = []

    # 1. Save trellis-table-{2..5}bit.safetensors (rank 0).
    if write:
        output_directory.mkdir(parents=True, exist_ok=True)
        table_bank.save_tables(output_directory)
        for b in table_bank.bits_tuple:
            written.append(output_directory / f"trellis-table-{b}bit.safetensors")

    # 2. Gather and save all TrellisMoEParts across EP ranks.
    for part in iter_trellis_parts(model):
        written.extend(part.export_to_dir(output_directory, table_bank, ep_group=ep_group, write=write))

    # 3. Export dense.fit-*-healed.safetensors (preserving original block6 + updated scales + `*.raw`).
    dense_src = source_dense_file
    if dense_src is None:
        meta_df = getattr(model, "heal_trellis_meta", {}).get("dense_file", "")
        dense_src = Path(meta_df) if meta_df else None

    # Gather all trainable unquantized params (collective for FSDP DTensors!).
    raw_overrides: dict[str, torch.Tensor] = {}
    native_map = _native_to_hf_param_map(model)
    for _, (hf_name, param) in sorted(native_map.items()):
        if param.requires_grad:
            full_t = _full(param).detach().cpu()
            # Squeeze singleton query axis back to checkpoint shape [hidden] when appropriate.
            if hf_name.startswith("attn_res.") and full_t.ndim == 2 and full_t.shape[0] == 1:
                full_t = full_t.squeeze(0)
            raw_overrides[hf_name] = full_t.contiguous()

    # Collect any trainable Block6DenseLinear modules (attention FP16 scales).
    b6_updates: dict[str, torch.Tensor] = {}
    b6_meta: dict[str, str] = {}
    for _, attn_mod in attention_modules(model):
        if hasattr(attn_mod, "heal_qkvr_b6"):
            for b6 in attn_mod.heal_qkvr_b6.values():
                t_d, m_d = b6.export_tensors()
                b6_updates.update(t_d)
                b6_meta.update(m_d)
        if hasattr(attn_mod, "heal_wo_b6"):
            t_d, m_d = attn_mod.heal_wo_b6.export_tensors()
            b6_updates.update(t_d)
            b6_meta.update(m_d)

    if write and (dense_src is not None or raw_overrides or b6_updates):
        packed: dict[str, torch.Tensor] = {}
        meta: dict[str, str] = {}
        if dense_src is not None and Path(dense_src).exists():
            with safe_open(dense_src, framework="pt", device="cpu") as sf:
                meta = dict(sf.metadata() or {})
            packed = load_file(dense_src)
        packed.update(b6_updates)
        meta.update(b6_meta)
        # If any frozen trellis-coded dense tensor (e.g. trellis5 `unembed.weight`) was coded with
        # the pre-heal LUT and `train_tables=True` mutated `table_bank`, embed its original frozen
        # LUT as `{tname}.table` so `cut/fit_dense.py:load_fitted` and `heal/student.py` still
        # decode bit-identically against the exported directory.
        orig_table_dir_s = getattr(model, "heal_trellis_meta", {}).get("table_directory", "")
        for k in list(packed.keys()):
            if not k.endswith(".start_state"):
                continue
            tname = k[: -len(".start_state")]
            if f"{tname}.table" in packed:
                continue
            expected_hash = meta.get(f"{tname}.table_sha256", "")
            bits = sum(pk.startswith(f"{tname}.plane.") for pk in packed)
            if expected_hash and bits in table_bank.bits_tuple:
                cur_hash = table_bank.table_hash(bits)
                if cur_hash != expected_hash:
                    if not orig_table_dir_s:
                        raise RuntimeError(
                            f"Frozen trellis{bits} dense tensor {tname} expects table_sha256={expected_hash[:16]}, "
                            f"but trained table_bank has {cur_hash[:16]} and original table_directory is unknown"
                        )
                    orig_tbl_path = Path(orig_table_dir_s) / f"trellis-table-{bits}bit.safetensors"
                    orig_tbl = load_file(orig_tbl_path)["table"].contiguous()
                    orig_hash = sha256_table(orig_tbl)
                    if orig_hash != expected_hash:
                        raise RuntimeError(
                            f"Cannot preserve frozen trellis{bits} dense tensor {tname}: {orig_tbl_path} hash "
                            f"{orig_hash[:16]} != expected {expected_hash[:16]}"
                        )
                    packed[f"{tname}.table"] = orig_tbl
        for hf_name, tensor in raw_overrides.items():
            packed[f"{hf_name}.raw"] = tensor
            meta[f"{hf_name}.grid"] = "healed_raw"
        dst = output_directory / dense_output_name
        partial = dst.with_suffix(".partial")
        save_file(packed, partial, metadata=meta)
        partial.rename(dst)
        written.append(dst)

    if write and write_sha256 and written:
        _write_sha256sums(output_directory, written)

    return written


def _write_sha256sums(directory: Path, files: list[Path]) -> None:
    lines = []
    for path in sorted(set(files), key=lambda p: p.name):
        sha = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 24), b""):
                sha.update(block)
        lines.append(f"{sha.hexdigest()}  {path.name}")
    sums = directory / "SHA256SUMS"
    partial = sums.with_name("SHA256SUMS.partial")
    partial.write_text("\n".join(lines) + "\n")
    partial.rename(sums)

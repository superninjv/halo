#!/usr/bin/env python3
"""synHalo1 Full Trellis Runtime: Exact-RD Quantizer, PV-Trellis STE Healer, & Serving Loader.

Provides the complete end-to-end mixed-bit Trellis (``STATE_BITS=8``, ``b in {2, 3, 4, 5}``)
and Block-6 dense runtime inside ``synHalo1``:

1. **Exact-RD Quantizer & 2-Class Integer Knapsack:**
   - Lower-convex-hull marginal distortion step extraction (``convex_hull_steps``).
   - Globally optimal 2-class integer knapsack (``gate-up`` 2:1 byte ratio vs ``down``) with
     exact overhead accounting and optional KKT sensitivity shrinkage & per-part boosts.
   - Atomic ``.safetensors`` pack export with ``table_sha256`` verification and Block-6 dense quant.
2. **PV-Trellis STE Healer (Locked Nov 25 Ablation 1/4/5 Defaults):**
   - ``table_scope="global"``, Block-6 attention scales & RMSNorms frozen by default.
   - Scale-normalized latent weights ``u_lat = W_lat / scale`` with bit-calibrated AdamW groups
     (``BIT_LR_MULTIPLIERS = {2: 1.0, 3: 0.54, 4: 0.20, 5: 0.09}``).
   - Monotonic Fisher-weighted Viterbi re-snap (``row_err_new < row_err_old``, guaranteed 0 flips
     at step 0), gradient-level L2 anchors, Phase 3 frozen-code EMA (``decay=0.99``), and Step-0
     byte-identity export gate.
3. **Serving & vLLM Adapter:**
   - ``TrellisServingMoEPart`` / ``TrellisServingMoELayer`` serve directly from packed bitplanes
     through ``trellis_mixed_grouped_gemm_forward`` (zero unpacked BF16 expert banks).
   - ``SynHaloTrellisVLLMConfig`` / ``SynHaloTrellisMoEMethod`` provide a drop-in vLLM
     quantization config hook when ``vllm`` is installed on the cluster (and work standalone on CPU).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from halo.kernels.lowp.trellis_codebook import (
    BIT_LR_MULTIPLIERS,
    BIT_WIDTHS,
    STATE_BITS,
    TrellisCodebook,
    gaussian_lloyd_levels,
    pack_code,
    sha256_table,
    starting_table,
    unpack_planes_to_flat_index,
)
from halo.kernels.lowp.trellis_distill import DEFAULT_REVERSE_KL_WEIGHT, distillation_loss
from halo.kernels.lowp.trellis_gemm import (
    ScatterAssembleBuckets,
    TrellisDequantSTE,
    decode_from_planes,
    decode_from_z,
    trellis_mixed_grouped_gemm_forward,
)

# Default Box 12 scale policy: unclipped 1.00 on 2b/3b and expanded 1.04 on 4b/5b.
DEFAULT_SCALE_MULTIPLIERS: dict[int, float] = {2: 1.00, 3: 1.00, 4: 1.04, 5: 1.04}


# ========================================================================================
# 1. Exact-RD Lower Convex Hull & Globally Optimal 2-Class Integer Knapsack
# ========================================================================================


def convex_hull_steps(
    d_vals: Sequence[float],
    least: int = 2,
    most: int = 5,
) -> list[tuple[int, int, float]]:
    """Return strictly diminishing marginal distortion gain steps ``(from_b, to_b, gain)`` on the
    lower convex hull of distortion values ``d_vals`` indexed at bits ``[2, 3, 4, 5]``."""
    if least < 2 or most > 5 or least > most:
        raise ValueError(f"invalid bit bounds least={least}, most={most}")
    pts = [(b, float(d_vals[b - 2])) for b in range(least, most + 1)]
    hull = [pts[0]]
    for pt in pts[1:]:
        if pt[1] >= hull[-1][1]:
            continue
        while len(hull) >= 2:
            b0, d0 = hull[-2]
            b1, d1 = hull[-1]
            b2, d2 = pt
            if (d1 - d0) * (b2 - b1) >= (d2 - d1) * (b1 - b0):
                hull.pop()
            else:
                break
        hull.append(pt)

    steps: list[tuple[int, int, float]] = []
    for (b0, d0), (b1, d1) in zip(hull, hull[1:], strict=False):
        span = b1 - b0
        per_bit = (d0 - d1) / span
        for k in range(span):
            steps.append((b0 + k, b0 + k + 1, per_bit))
    return steps


def solve_two_class_knapsack(
    gu_gains: Sequence[float],
    dn_gains: Sequence[float],
    budget_units: int,
) -> tuple[float, int, int]:
    """Globally optimal 2-class integer knapsack for sorted non-increasing gain sequences.

    Each ``gu`` step consumes ``2`` budget units and each ``dn`` step consumes ``1`` unit.
    Returns ``(best_gain, k_gu, k_dn)`` satisfying ``2 * k_gu + k_dn <= budget_units``.
    """
    if budget_units < 0:
        raise ValueError(f"budget_units must be non-negative, got {budget_units}")
    n_gu = len(gu_gains)
    n_dn = len(dn_gains)

    pref_gu = [0.0] * (n_gu + 1)
    for i, g in enumerate(gu_gains):
        pref_gu[i + 1] = pref_gu[i] + float(g)

    pref_dn = [0.0] * (n_dn + 1)
    for i, g in enumerate(dn_gains):
        pref_dn[i + 1] = pref_dn[i] + float(g)

    best_gain = -1.0
    best_k_gu = 0
    best_k_dn = 0
    max_k_gu = min(n_gu, budget_units // 2)
    for k_gu in range(max_k_gu + 1):
        k_dn = min(n_dn, budget_units - 2 * k_gu)
        total = pref_gu[k_gu] + pref_dn[k_dn]
        if total > best_gain:
            best_gain = total
            best_k_gu = k_gu
            best_k_dn = k_dn
    return best_gain, best_k_gu, best_k_dn


def allocate_exact_rd_bits(
    costs: torch.Tensor,
    part_delta_kl: Mapping[str, float],
    *,
    rows_gu: int,
    cols_gu: int,
    rows_dn: int,
    cols_dn: int,
    target_expert_gb: float,
    least: int = 2,
    most: int = 5,
    min_dkl: float = 1e-4,
    shrink_negative: bool = True,
    shrink_weight: float = 0.5,
    boosts: Mapping[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Allocate per-expert bit widths ``[L, 2, E]`` under an exact packed payload byte budget.

    Optimizes the lower-convex-hull interpolated distortion objective via the globally optimal 2-class
    integer knapsack (exact for raw distortion whenever per-expert curves are convex). Accounts for
    actual per-row packed bytes ``rows * ceil(cols / 8)`` plus 1-byte ``start_state`` per row
    (excluding per-expert 4-byte FP32 scales and safetensors header metadata).

    ``costs`` has shape ``[num_layers, 2, num_experts, 4]`` (part 0 = ``gate-up``, part 1 = ``down``;
    last dim corresponds to bits ``2, 3, 4, 5``).
    """
    if costs.ndim != 4 or costs.shape[1] != 2 or costs.shape[3] != 4:
        raise ValueError(f"costs must have shape [L, 2, E, 4], got {tuple(costs.shape)}")
    if rows_gu <= 0 or cols_gu <= 0 or rows_dn <= 0 or cols_dn <= 0:
        raise ValueError("expert matrix dimensions must all be positive")
    costs_f64 = costs.double()
    num_layers, _, num_experts, _ = costs_f64.shape
    gu_step_bytes = rows_gu * ((cols_gu + 7) // 8)
    dn_step_bytes = rows_dn * ((cols_dn + 7) // 8)
    if gu_step_bytes != 2 * dn_step_bytes:
        raise ValueError(
            f"exact 2-class knapsack requires packed gate-up plane bytes ({gu_step_bytes}) "
            f"== 2 * packed down plane bytes ({dn_step_bytes})"
        )

    raw_dkl: dict[str, float] = {}
    tot_drop_map: dict[str, float] = {}
    pos_slopes: list[float] = []
    for layer in range(num_layers):
        for p_idx, part in enumerate(("gate-up", "down")):
            key = f"layer{layer}.{part}"
            dkl_val = float(part_delta_kl.get(key, min_dkl))
            tot_drop = float((costs_f64[layer, p_idx, :, 0] - costs_f64[layer, p_idx, :, 1]).clamp(min=0.0).sum().item())
            raw_dkl[key] = dkl_val
            tot_drop_map[key] = tot_drop
            if dkl_val > min_dkl and tot_drop > 0.0:
                pos_slopes.append(dkl_val / tot_drop)
    pos_slopes.sort()
    median_slope = pos_slopes[len(pos_slopes) // 2] if pos_slopes else 1e-12

    mse_to_kl_map: dict[str, float] = {}
    boosts = boosts or {}
    for k_b, v_b in boosts.items():
        vf = float(v_b)
        if not math.isfinite(vf) or vf <= 0.0:
            raise ValueError(f"boost for {k_b!r} must be finite and positive, got {v_b!r}")
    for layer in range(num_layers):
        for part in ("gate-up", "down"):
            key = f"layer{layer}.{part}"
            tot_drop = max(tot_drop_map[key], 1e-30)
            dkl_val = raw_dkl[key]
            if shrink_negative and dkl_val <= min_dkl:
                slope = shrink_weight * median_slope + (1.0 - shrink_weight) * (min_dkl / tot_drop)
            else:
                slope = max(min_dkl, dkl_val) / tot_drop
            if key in boosts:
                slope *= float(boosts[key])
            mse_to_kl_map[key] = slope

    overhead_bytes = num_layers * num_experts * (rows_gu + rows_dn)
    base_bytes = overhead_bytes + num_layers * num_experts * (gu_step_bytes + dn_step_bytes) * least
    budget_bytes = math.floor(target_expert_gb * 1e9)
    if base_bytes > budget_bytes:
        raise ValueError(
            f"minimum {least}-bit packed payload ({base_bytes} B / {base_bytes / 1e9:.6f} GB) "
            f"exceeds budget ({budget_bytes} B / {target_expert_gb:.6f} GB)"
        )
    rem_units = (budget_bytes - base_bytes) // dn_step_bytes

    gu_steps: list[tuple[float, int, int]] = []
    dn_steps: list[tuple[float, int, int]] = []
    for layer in range(num_layers):
        for p_idx, part in enumerate(("gate-up", "down")):
            m2k = mse_to_kl_map[f"layer{layer}.{part}"]
            target_list = gu_steps if p_idx == 0 else dn_steps
            for e in range(num_experts):
                steps = convex_hull_steps(costs_f64[layer, p_idx, e].tolist(), least=least, most=most)
                for _, _, gain_mse in steps:
                    target_list.append((gain_mse * m2k, layer, e))

    gu_steps.sort(key=lambda item: item[0], reverse=True)
    dn_steps.sort(key=lambda item: item[0], reverse=True)

    _, best_k_gu, best_k_dn = solve_two_class_knapsack(
        [g for g, _, _ in gu_steps],
        [g for g, _, _ in dn_steps],
        rem_units,
    )

    bits = torch.full((num_layers, 2, num_experts), least, dtype=torch.int64)
    for _, layer, e in gu_steps[:best_k_gu]:
        bits[layer, 0, e] += 1
    for _, layer, e in dn_steps[:best_k_dn]:
        bits[layer, 1, e] += 1

    used_bytes = base_bytes + best_k_gu * gu_step_bytes + best_k_dn * dn_step_bytes
    pred_kl = 0.0
    experts_table: dict[str, list[int]] = {}
    for layer in range(num_layers):
        for p_idx, part in enumerate(("gate-up", "down")):
            key = f"layer{layer}.{part}"
            experts_table[key] = bits[layer, p_idx].tolist()
            m2k = mse_to_kl_map[key]
            for e in range(num_experts):
                pred_kl += float(costs_f64[layer, p_idx, e, int(bits[layer, p_idx, e].item()) - 2].item()) * m2k

    summary = {
        "target_expert_gb": target_expert_gb,
        "allocated_expert_bytes": int(round(used_bytes)),
        "allocated_expert_gb": round(used_bytes / 1e9, 6),
        "overhead_bytes": int(overhead_bytes),
        "predicted_kl_sum": round(pred_kl, 8),
        "k_gu_upgrades": best_k_gu,
        "k_dn_upgrades": best_k_dn,
        "least": least,
        "most": most,
        "experts": experts_table,
    }
    return bits, summary


# ========================================================================================
# 2. Quantization, Block-6 Dense, & Atomic Safetensors Checkpoint I/O
# ========================================================================================


@torch.no_grad()
def quantize_experts_trellis(
    weights: torch.Tensor,
    table: torch.Tensor,
    bits: int,
    *,
    scale_multiplier: float | None = None,
    use_triton: bool | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Quantize expert tensor ``weights [E, R, C]`` into ``(start_state [E, R], planes, scale [E])``."""
    if weights.ndim != 3:
        raise ValueError(f"weights must be 3-D [E, R, C], got {tuple(weights.shape)}")
    if bits not in BIT_WIDTHS:
        raise ValueError(f"bits must be in {BIT_WIDTHS}, got {bits}")
    mult = DEFAULT_SCALE_MULTIPLIERS[bits] if scale_multiplier is None else float(scale_multiplier)
    w_f = weights.float()
    e_cnt, rows, cols = w_f.shape
    scale = (w_f.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-8) * mult).contiguous()
    normed = (w_f / scale[:, None, None]).reshape(e_cnt * rows, cols)

    codebook = TrellisCodebook(table.to(device=w_f.device, dtype=torch.float32))
    windows, choice = codebook.search_weighted(normed, None, use_triton=use_triton)
    windows = windows.reshape(e_cnt, rows, cols)
    choice = choice.reshape(e_cnt, rows, cols)
    start_state, planes = pack_code(windows, choice, bits)
    return start_state.to(w_f.device), [p.to(w_f.device) for p in planes], scale


@torch.no_grad()
def quantize_block6_dense(weight: torch.Tensor, block_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 6-bit block quantization: ``int8`` codes in ``[-31, 31]`` + FP16 per-``block_size`` scales."""
    if weight.ndim != 2 or weight.shape[-1] % block_size != 0:
        raise ValueError(f"weight must be 2-D with last dim divisible by {block_size}, got {tuple(weight.shape)}")
    blocks = weight.float().unflatten(-1, (weight.shape[-1] // block_size, block_size))
    scales = (blocks.abs().amax(dim=-1) / 31.0).clamp_min(1e-8).half()
    scales_f = scales.float()
    codes = (blocks / scales_f[..., None]).round().clamp(-31, 31).to(torch.int8).reshape(weight.shape)
    return codes.contiguous(), scales.contiguous()


def dequantize_block6_dense(numbers: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Reconstruct dense weight from Block-6 ``int8`` codes and FP16 per-block scales."""
    scales_f = scales.half().float()
    w = (numbers.float().unflatten(-1, (scales_f.shape[-1], -1)) * scales_f[..., None]).reshape(numbers.shape)
    return w.to(out_dtype)


class Block6DenseLinear(nn.Module):
    """Block-6 quantized dense linear layer (``int8`` codes in ``[-31, 31]`` + FP16-STE scales).

    Per Nov 25 Colab Ablation 5, ``train_scales`` defaults to ``False`` (freezing Block-6 attention
    scales prevents +9.1% reply KL / +11.6% prompt KL regression).
    """

    def __init__(self, numbers: torch.Tensor, scales: torch.Tensor, tensor_name: str, *, train_scales: bool = False):
        super().__init__()
        self.tensor_name = tensor_name
        self.register_buffer("numbers", numbers.to(torch.int8).contiguous(), persistent=False)
        self.scales = nn.Parameter(scales.float().clone().contiguous(), requires_grad=train_scales)

    @classmethod
    def from_weight(cls, weight: torch.Tensor, tensor_name: str, *, block_size: int = 32, train_scales: bool = False) -> Block6DenseLinear:
        numbers, scales = quantize_block6_dense(weight, block_size=block_size)
        return cls(numbers, scales, tensor_name, train_scales=train_scales)

    @classmethod
    def from_safetensors(cls, dense_path: Path, tensor_name: str, *, train_scales: bool = False, device: str | torch.device = "cpu") -> Block6DenseLinear:
        with safe_open(dense_path, framework="pt", device="cpu") as sf:
            numbers = sf.get_tensor(f"{tensor_name}.numbers").to(device)
            scales = sf.get_tensor(f"{tensor_name}.scales").to(device)
        return cls(numbers, scales, tensor_name, train_scales=train_scales)

    def effective_weight(self, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if self.scales.requires_grad:
            scales_fp16 = self.scales + (self.scales.half().float() - self.scales).detach()
        else:
            scales_fp16 = self.scales.half().float()
        w = (self.numbers.float().unflatten(-1, (scales_fp16.shape[-1], -1)) * scales_fp16[..., None]).reshape(
            self.numbers.shape
        )
        return w.to(out_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(x.dtype))

    @torch.no_grad()
    def export_tensors(self) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        return (
            {
                f"{self.tensor_name}.numbers": self.numbers.detach().cpu().to(torch.int8).contiguous(),
                f"{self.tensor_name}.scales": self.scales.detach().cpu().half().contiguous(),
            },
            {f"{self.tensor_name}.grid": "block6"},
        )


def save_trellis_tables(tables: Mapping[int, torch.Tensor], output_dir: Path) -> dict[int, str]:
    """Atomically save ``trellis-table-{b}bit.safetensors`` and return ``{b: table_sha256}``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[int, str] = {}
    for b, table in sorted(tables.items()):
        t_cpu = table.detach().cpu().float().contiguous()
        h = sha256_table(t_cpu)
        hashes[int(b)] = h
        dst = output_dir / f"trellis-table-{int(b)}bit.safetensors"
        partial = dst.with_suffix(".partial")
        save_file({"table": t_cpu}, partial, metadata={"table_sha256": h})
        partial.rename(dst)
    return hashes


def init_default_tables(output_dir: Path | None = None, device: str | torch.device = "cpu") -> dict[int, torch.Tensor]:
    """Build Ungerboeck 8-state starting tables for ``b in {2, 3, 4, 5}`` (optionally writing them)."""
    tables = {b: starting_table(gaussian_lloyd_levels(b, device=device), state_bits=STATE_BITS) for b in BIT_WIDTHS}
    if output_dir is not None:
        save_trellis_tables(tables, output_dir)
    return tables


def save_trellis_part_buckets(
    output_dir: Path,
    layer: int,
    part: str,
    fit_tag: str,
    buckets_by_bits: Mapping[int, dict[str, Any]],
    table_hashes: Mapping[int, str],
) -> list[Path]:
    """Atomically write ``layerL.PART.fit-TAG.bB.safetensors`` for each bit width in ``buckets_by_bits``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for b, entry in sorted(buckets_by_bits.items()):
        tensors: dict[str, torch.Tensor] = {
            "experts": entry["experts"].detach().cpu().to(torch.int32).contiguous(),
            "start_state": entry["start_state"].detach().cpu().to(torch.uint8).contiguous(),
            "scale": entry["scale"].detach().cpu().float().contiguous(),
        }
        for p_idx, pl in enumerate(entry["planes"]):
            tensors[f"plane.{p_idx}"] = pl.detach().cpu().to(torch.uint8).contiguous()
        if "table" in entry and entry["table"] is not None:
            tbl = entry["table"].detach().cpu().float().contiguous()
            tensors["table"] = tbl
            thash = sha256_table(tbl)
        else:
            thash = table_hashes[int(b)]
        dst = output_dir / f"layer{layer}.{part}.fit-{fit_tag}.b{int(b)}.safetensors"
        partial = dst.with_suffix(".partial")
        save_file(tensors, partial, metadata={"table_sha256": thash})
        partial.rename(dst)
        written.append(dst)
    return written


def checkpoint_footprint_report(checkpoint_dir: Path, *, bf16_baseline_bytes: int | None = None) -> dict[str, Any]:
    """Inspect all Trellis + Block-6 safetensors in ``checkpoint_dir`` and report exact resident bytes."""
    checkpoint_dir = Path(checkpoint_dir)
    expert_bytes = 0
    table_bytes = 0
    dense_bytes = 0
    expert_count_by_bits: dict[int, int] = dict.fromkeys(BIT_WIDTHS, 0)
    verified_hashes = 0

    tables_on_disk: dict[int, str] = {}
    for b in BIT_WIDTHS:
        tp = checkpoint_dir / f"trellis-table-{b}bit.safetensors"
        if tp.exists():
            table_bytes += tp.stat().st_size
            t = load_file(tp)["table"]
            tables_on_disk[b] = sha256_table(t)

    for path in sorted(checkpoint_dir.glob("*.safetensors")):
        name = path.name
        if name.startswith("trellis-table-"):
            continue
        if name.startswith("dense."):
            dense_bytes += path.stat().st_size
            continue
        if ".b" in name:
            b = int(name.split(".")[-2][1:])
            with safe_open(path, framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
                exp_hash = meta.get("table_sha256")
                sf_keys = set(sf.keys())
                actual = sha256_table(sf.get_tensor("table")) if "table" in sf_keys else tables_on_disk.get(b)
                if exp_hash and actual and exp_hash != actual:
                    raise ValueError(f"{name}: table_sha256 mismatch ({exp_hash} != {actual})")
                if exp_hash and actual:
                    verified_hashes += 1
                n_exp = int(sf.get_tensor("experts").numel())
                expert_count_by_bits[b] = expert_count_by_bits.get(b, 0) + n_exp
            expert_bytes += path.stat().st_size

    total_bytes = expert_bytes + table_bytes + dense_bytes
    report: dict[str, Any] = {
        "checkpoint_dir": str(checkpoint_dir),
        "expert_bytes": expert_bytes,
        "dense_bytes": dense_bytes,
        "table_bytes": table_bytes,
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 6),
        "expert_count_by_bits": expert_count_by_bits,
        "verified_table_hashes": verified_hashes,
    }
    if bf16_baseline_bytes and bf16_baseline_bytes > 0:
        report["compression_ratio"] = round(total_bytes / bf16_baseline_bytes, 4)
    return report


# ========================================================================================
# 3. PV-Trellis STE Healer (Locked Nov 25 Ablation 1/4/5 Defaults)
# ========================================================================================


@dataclass
class TrellisHealConfig:
    """Locked PV-Trellis STE healing defaults validated on the Nov 25 24-layer Colab ablation matrix."""

    table_scope: str = "global"
    train_codes: bool = True
    train_scales: bool = True
    train_tables: bool = True
    train_block6_attn_scales: bool = False  # Ablation 5: MUST stay False (+9.1% reply KL regression if True)
    train_norms: bool = False  # Ablation 5: MUST stay False
    reverse_kl_weight: float = DEFAULT_REVERSE_KL_WEIGHT  # 0.08 blend between Abl 1 (0.0) and Abl 4 (0.15)
    prompt_weight: float = 0.03
    reply_weight: float = 1.0
    highctx_reply_weight: float = 1.5
    ultra_1m_reply_weight: float = 2.5
    lr_2b: float = 2.5e-3
    lr_scale: float = 1.0e-5
    lr_table: float = 1.0e-4
    lr_controllers: float = 2.0e-5
    lr_sconv: float = 2.0e-5
    lr_queries: float = 3.0e-5
    resnap_every_steps: int = 8
    proximal_pull: float = 0.15
    resnap_use_fisher: bool = True
    ema_decay: float = 0.99
    l2_anchor_weights: dict[str, float] = field(
        default_factory=lambda: {"controllers": 1.0e-2, "sconv": 1.0e-2, "queries": 1.0e-2}
    )


class TrellisTableBank(nn.Module):
    """Shared FP32 Trellis codebook bank for ``b in {2, 3, 4, 5}`` (61.4 KB total)."""

    def __init__(self, tables: Mapping[int, torch.Tensor], *, trainable: bool = True):
        super().__init__()
        self.bits_tuple = tuple(sorted(int(b) for b in tables))
        self.tables = nn.ParameterDict()
        for b in self.bits_tuple:
            t = tables[b].detach().float().contiguous()
            expected = (1 << (STATE_BITS + 1), 1 << (b - 1))
            if tuple(t.shape) != expected:
                raise ValueError(f"table for {b}b expected shape {expected}, got {tuple(t.shape)}")
            self.tables[str(b)] = nn.Parameter(t.clone(), requires_grad=trainable)

    @classmethod
    def from_dir(cls, table_dir: Path, bits: Sequence[int] = BIT_WIDTHS, *, trainable: bool = True, device: str | torch.device = "cpu") -> TrellisTableBank:
        table_dir = Path(table_dir)
        loaded: dict[int, torch.Tensor] = {}
        for b in bits:
            path = table_dir / f"trellis-table-{int(b)}bit.safetensors"
            if not path.exists():
                raise FileNotFoundError(f"missing trellis table: {path}")
            loaded[int(b)] = load_file(path, device=str(device))["table"].float().contiguous()
        return cls(loaded, trainable=trainable)

    def get(self, bits: int) -> nn.Parameter:
        return self.tables[str(int(bits))]

    def table_hash(self, bits: int) -> str:
        return sha256_table(self.tables[str(int(bits))])

    @torch.no_grad()
    def all_reduce_grads(self, group=None, scale: float = 1.0) -> None:
        for param in self.tables.values():
            if param.grad is None:
                continue
            if dist.is_available() and dist.is_initialized() and group is not None:
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=group)
            if scale != 1.0:
                param.grad.mul_(scale)

    @torch.no_grad()
    def save_tables(self, output_dir: Path) -> dict[int, str]:
        return save_trellis_tables({int(k): v for k, v in self.tables.items()}, output_dir)


class TrellisBucket(nn.Module):
    """One bit-width bucket ``b`` inside a layer's ``gate-up`` or ``down`` expert bank."""

    def __init__(
        self,
        bits: int,
        global_experts: torch.Tensor,
        local_slots: torch.Tensor,
        start_state: torch.Tensor,
        planes: list[torch.Tensor],
        scale: torch.Tensor,
        columns: int,
        table: torch.Tensor,
        *,
        train_codes: bool = True,
        train_scales: bool = True,
        cache_indices: bool = True,
        latent_dtype: torch.dtype = torch.float32,
        per_part_table: bool = False,
        train_table: bool = True,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        self.bits = int(bits)
        self.columns = int(columns)
        self.rows = int(start_state.shape[1])
        self.cache_indices = bool(cache_indices)
        self.per_part_table = bool(per_part_table)
        dev = torch.device(device)

        self.register_buffer("global_experts", global_experts.to(device=dev, dtype=torch.int32).contiguous(), persistent=False)
        self.register_buffer("local_slots", local_slots.to(device=dev, dtype=torch.int64).contiguous(), persistent=False)
        self.register_buffer("start_state", start_state.to(device=dev, dtype=torch.uint8).contiguous(), persistent=False)
        planes_dev: list[torch.Tensor] = []
        for p_idx, pl in enumerate(planes):
            pl_d = pl.to(device=dev, dtype=torch.uint8).contiguous()
            self.register_buffer(f"plane_{p_idx}", pl_d, persistent=False)
            planes_dev.append(pl_d)

        self.scale = nn.Parameter(scale.to(device=dev, dtype=torch.float32).clone().contiguous(), requires_grad=train_scales)

        table_dev = table.detach().to(device=dev, dtype=torch.float32).contiguous()
        if per_part_table:
            self.local_table = nn.Parameter(table_dev.clone(), requires_grad=train_table)
        else:
            self.register_parameter("local_table", None)

        z = unpack_planes_to_flat_index(self.start_state, planes_dev, self.columns) if (self.cache_indices or train_codes) else None
        if self.cache_indices and z is not None:
            self.register_buffer("flat_z", z.contiguous(), persistent=False)
        else:
            self.flat_z = None

        if train_codes and z is not None:
            flat_tbl = table_dev.reshape(-1)
            u_init = flat_tbl[z.to(torch.int32)].to(latent_dtype).contiguous()
            self.u_lat = nn.Parameter(u_init, requires_grad=True)
        else:
            self.register_parameter("u_lat", None)

    def planes_list(self) -> list[torch.Tensor]:
        return [getattr(self, f"plane_{p}") for p in range(self.bits)]

    def get_flat_z(self) -> torch.Tensor:
        if self.flat_z is not None:
            return self.flat_z
        return unpack_planes_to_flat_index(self.start_state, self.planes_list(), self.columns)

    def active_table(self, table_bank: TrellisTableBank) -> torch.Tensor:
        return self.local_table if self.local_table is not None else table_bank.get(self.bits)

    def needs_grad(self, table_bank: TrellisTableBank) -> bool:
        if not torch.is_grad_enabled():
            return False
        tbl = self.active_table(table_bank)
        return bool(tbl.requires_grad or self.scale.requires_grad or (self.u_lat is not None and self.u_lat.requires_grad))

    def decode(self, table_bank: TrellisTableBank, out_dtype: torch.dtype) -> torch.Tensor:
        tbl = self.active_table(table_bank)
        flat_tbl = tbl.reshape(-1)
        if not self.needs_grad(table_bank):
            if self.flat_z is not None:
                return decode_from_z(self.flat_z, flat_tbl, self.scale, out_dtype)
            return decode_from_planes(self.start_state, self.planes_list(), flat_tbl, self.scale, self.columns, out_dtype)
        clip_max = float(tbl.detach().abs().max().item()) + 0.5
        return TrellisDequantSTE.apply(
            flat_tbl,
            self.scale,
            self.u_lat,
            self.flat_z,
            self.start_state,
            clip_max,
            out_dtype,
            self.columns,
            *self.planes_list(),
        )

    @torch.no_grad()
    def decode_into(self, table_bank: TrellisTableBank, w_out: torch.Tensor) -> None:
        flat_tbl = self.active_table(table_bank).reshape(-1)
        if self.flat_z is not None:
            decode_from_z(self.flat_z, flat_tbl, self.scale, w_out.dtype, w_out=w_out, local_slots=self.local_slots)
        else:
            decode_from_planes(
                self.start_state,
                self.planes_list(),
                flat_tbl,
                self.scale,
                self.columns,
                w_out.dtype,
                w_out=w_out,
                local_slots=self.local_slots,
            )

    @torch.no_grad()
    def freeze_codes(self, drop_u_lat: bool = False) -> None:
        if self.u_lat is not None:
            self.u_lat.requires_grad_(False)
            self.u_lat.grad = None
            if drop_u_lat:
                self.register_parameter("u_lat", None)

    @torch.no_grad()
    def viterbi_resnap(
        self,
        table: torch.Tensor,
        *,
        fisher_weights: torch.Tensor | None = None,
        proximal_pull: float = 0.15,
        rows_chunk: int = 8192,
        use_triton: bool | None = None,
        frozen_experts: Sequence[int] | set[int] | None = None,
    ) -> dict[str, Any]:
        """Monotonic Fisher-weighted Viterbi re-snap: accepts a row ONLY when ``row_err_new < row_err_old``.

        Experts listed in ``frozen_experts`` (global expert ids) are skipped completely so selective
        expert freezing (e.g., protecting prose experts during code RLVR) guarantees 0 bit flips.
        """
        if not (0.0 <= proximal_pull <= 1.0):
            raise ValueError(f"proximal_pull must be in [0.0, 1.0], got {proximal_pull}")
        if self.u_lat is None or not self.u_lat.requires_grad:
            return {"bits": self.bits, "changed_codes": 0, "checked_codes": 0, "flip_pct": 0.0, "accepted_rows": 0}
        if not bool(torch.isfinite(self.u_lat).all().item()):
            raise ValueError("viterbi_resnap requires finite latent weights u_lat")

        frozen_set = set(int(e) for e in frozen_experts) if frozen_experts else set()
        global_exp_list = self.global_experts.detach().cpu().tolist()

        tbl_f = table.detach().float()
        codebook = TrellisCodebook(tbl_f)
        flat_tbl = tbl_f.reshape(-1)
        z_old_all = self.get_flat_z()

        changed_total = 0
        checked_total = 0
        accepted_rows = 0
        total_rows = 0
        rms_before_sq = 0.0
        rms_after_sq = 0.0

        for e_i in range(self.u_lat.shape[0]):
            if frozen_set and int(global_exp_list[e_i]) in frozen_set:
                continue
            u_target = self.u_lat[e_i].detach().float()
            old_z_e = z_old_all[e_i]
            old_u_q = flat_tbl[old_z_e.to(torch.int32)]
            n_rows = u_target.shape[0]
            rms_before_sq += float((u_target - old_u_q).square().sum().item())

            if fisher_weights is not None:
                fw_full = fisher_weights[e_i].detach().float()
                fw_full = (fw_full / fw_full.mean(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(0.1, 10.0)
            else:
                fw_full = None

            win_parts: list[torch.Tensor] = []
            ch_parts: list[torch.Tensor] = []
            for r0 in range(0, n_rows, rows_chunk):
                r1 = min(n_rows, r0 + rows_chunk)
                fw_c = None if fw_full is None else fw_full[r0:r1]
                w_c, c_c = codebook.search_weighted(u_target[r0:r1], fw_c, use_triton=use_triton)
                win_parts.append(w_c)
                ch_parts.append(c_c)
            windows = torch.cat(win_parts, dim=0)
            choice = torch.cat(ch_parts, dim=0)

            new_z_e = ((windows << (self.bits - 1)) | choice).to(torch.int16)
            new_u_q = flat_tbl[new_z_e.to(torch.int32)]

            if fw_full is not None:
                row_err_old = (fw_full * (u_target - old_u_q).square()).sum(dim=-1)
                row_err_new = (fw_full * (u_target - new_u_q).square()).sum(dim=-1)
            else:
                row_err_old = (u_target - old_u_q).square().sum(dim=-1)
                row_err_new = (u_target - new_u_q).square().sum(dim=-1)

            accept = row_err_new < row_err_old
            accepted_u_q = torch.where(accept[:, None], new_u_q, old_u_q)
            accepted_z = torch.where(accept[:, None], new_z_e, old_z_e)

            rms_after_sq += float((u_target - accepted_u_q).square().sum().item())
            changed_total += int((accepted_z != old_z_e).sum().item())
            checked_total += int(accepted_z.numel())
            accepted_rows += int(accept.sum().item())
            total_rows += n_rows

            if bool(accept.any().item()):
                st, pls = pack_code(windows, choice, self.bits)
                st_cur = self.start_state[e_i]
                accept_dev = accept.to(st_cur.device)
                self.start_state[e_i] = torch.where(accept_dev, st.to(st_cur.device), st_cur)
                for p_idx, pl in enumerate(pls):
                    pl_buf = getattr(self, f"plane_{p_idx}")
                    pl_cur = pl_buf[e_i]
                    pl_buf[e_i] = torch.where(accept_dev[:, None], pl.to(pl_cur.device), pl_cur)
                if self.flat_z is not None:
                    self.flat_z[e_i] = accepted_z

            if proximal_pull > 0.0 and bool(accept.any().item()):
                u_cur = self.u_lat[e_i]
                pulled = u_cur * (1.0 - proximal_pull) + accepted_u_q.to(u_cur.dtype) * proximal_pull
                self.u_lat[e_i] = torch.where(accept[:, None], pulled, u_cur)

        return {
            "bits": self.bits,
            "changed_codes": changed_total,
            "checked_codes": checked_total,
            "flip_pct": 100.0 * changed_total / max(1, checked_total),
            "accepted_rows": accepted_rows,
            "total_rows": total_rows,
            "rms_err_before": math.sqrt(rms_before_sq / max(1, checked_total)),
            "rms_err_after": math.sqrt(rms_after_sq / max(1, checked_total)),
        }


class TrellisMoEPart(nn.Module):
    """One layer's ``gate-up`` or ``down`` expert bank backed by mixed-bit Trellis buckets."""

    def __init__(
        self,
        fit_dir: Path,
        layer: int,
        part: str,
        fit_tag: str,
        table_bank: TrellisTableBank,
        *,
        rows: int,
        columns: int,
        ep_start: int = 0,
        ep_end: int = 128,
        train_codes: bool = True,
        train_scales: bool = True,
        cache_indices: bool = True,
        latent_dtype: torch.dtype = torch.float32,
        per_part_table: bool = False,
        train_table: bool = True,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        if part not in ("gate-up", "down"):
            raise ValueError(f"part must be 'gate-up' or 'down', got {part!r}")
        self.layer = int(layer)
        self.part = part
        self.fit_tag = fit_tag
        self.rows = int(rows)
        self.columns = int(columns)
        self.ep_start = int(ep_start)
        self.ep_end = int(ep_end)
        self.num_local_experts = self.ep_end - self.ep_start
        self.buckets = nn.ModuleDict()

        stem = f"layer{self.layer}.{self.part}.fit-{self.fit_tag}"
        files = sorted(Path(fit_dir).glob(f"{stem}.b*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no packed files matching {stem}.b*.safetensors in {fit_dir}")

        seen_local: set[int] = set()
        for path in files:
            b = int(path.name.split(".")[-2][1:])
            with safe_open(path, framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
                expected_hash = meta.get("table_sha256")
                keys = set(sf.keys())
                if "table" in keys:
                    init_table = sf.get_tensor("table").float()
                    if expected_hash and expected_hash != sha256_table(init_table):
                        raise ValueError(f"{path.name}: embedded table_sha256 mismatch")
                else:
                    init_table = table_bank.get(b)
                    actual_hash = table_bank.table_hash(b)
                    if expected_hash and expected_hash != actual_hash:
                        raise ValueError(f"{path.name}: table_sha256 mismatch ({expected_hash} != {actual_hash})")
                experts = sf.get_tensor("experts").to(torch.int32)
                mask = (experts >= self.ep_start) & (experts < self.ep_end)
                if not bool(mask.any().item()):
                    continue
                idx = torch.where(mask)[0]
                local_exp = experts[idx]
                local_slots = (local_exp - self.ep_start).to(torch.int64)
                seen_local.update(local_slots.tolist())
                start_state = sf.get_tensor("start_state")[idx]
                planes = [sf.get_tensor(f"plane.{p}")[idx] for p in range(b)]
                scale = sf.get_tensor("scale")[idx]

            self.buckets[str(b)] = TrellisBucket(
                bits=b,
                global_experts=local_exp,
                local_slots=local_slots,
                start_state=start_state,
                planes=planes,
                scale=scale,
                columns=self.columns,
                table=init_table,
                train_codes=train_codes,
                train_scales=train_scales,
                cache_indices=cache_indices,
                latent_dtype=latent_dtype,
                per_part_table=per_part_table,
                train_table=train_table,
                device=device,
            )

        if len(seen_local) != self.num_local_experts:
            raise ValueError(
                f"{stem}: loaded {len(seen_local)} of {self.num_local_experts} local experts "
                f"for [{self.ep_start}, {self.ep_end})"
            )

        all_slots = torch.cat([b.local_slots for b in self.buckets.values()], dim=0)
        self._identity_slots = bool(
            len(self.buckets) == 1
            and torch.equal(all_slots, torch.arange(self.num_local_experts, device=all_slots.device, dtype=all_slots.dtype))
        )
        self._step_cached_w: torch.Tensor | None = None

    def clear_step_cache(self) -> None:
        self._step_cached_w = None

    def effective_weight(
        self,
        table_bank: TrellisTableBank,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        transposed: bool = False,
        use_step_cache: bool = False,
    ) -> torch.Tensor:
        if use_step_cache and self._step_cached_w is not None:
            w = self._step_cached_w if self._step_cached_w.dtype == out_dtype else self._step_cached_w.to(out_dtype)
            return w.mT if transposed else w

        first_bucket = next(iter(self.buckets.values()))
        device = first_bucket.scale.device
        any_grad = any(b.needs_grad(table_bank) for b in self.buckets.values())
        if not any_grad:
            w = torch.empty((self.num_local_experts, self.rows, self.columns), dtype=out_dtype, device=device)
            for bucket in self.buckets.values():
                bucket.decode_into(table_bank, w)
        else:
            buckets = list(self.buckets.values())
            parts = [bucket.decode(table_bank, out_dtype) for bucket in buckets]
            if len(parts) == 1 and self._identity_slots:
                w = parts[0]
            else:
                slots_tuple = tuple(bucket.local_slots for bucket in buckets)
                w = ScatterAssembleBuckets.apply(self.num_local_experts, slots_tuple, *parts)

        if use_step_cache:
            self._step_cached_w = w
        return w.mT if transposed else w

    def parameter_groups(self, config: TrellisHealConfig) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for key, bucket in self.buckets.items():
            b = int(key)
            if bucket.u_lat is not None and bucket.u_lat.requires_grad:
                groups.append(
                    {
                        "params": [bucket.u_lat],
                        "lr": float(config.lr_2b) * BIT_LR_MULTIPLIERS[b],
                        "weight_decay": 0.0,
                        "name": f"L{self.layer}.{self.part}.b{b}.u_lat",
                        "trellis_kind": "u_lat",
                    }
                )
            if bucket.scale.requires_grad:
                groups.append(
                    {
                        "params": [bucket.scale],
                        "lr": float(config.lr_scale),
                        "weight_decay": 0.0,
                        "name": f"L{self.layer}.{self.part}.b{b}.scale",
                        "trellis_kind": "scale",
                    }
                )
            if bucket.local_table is not None and bucket.local_table.requires_grad:
                groups.append(
                    {
                        "params": [bucket.local_table],
                        "lr": float(config.lr_table),
                        "weight_decay": 0.0,
                        "name": f"L{self.layer}.{self.part}.b{b}.table",
                        "trellis_kind": "table",
                    }
                )
        return groups

    @torch.no_grad()
    def freeze_codes(self, drop_u_lat: bool = False) -> None:
        for bucket in self.buckets.values():
            bucket.freeze_codes(drop_u_lat=drop_u_lat)

    @torch.no_grad()
    def resnap(
        self,
        table_bank: TrellisTableBank,
        optimizer_state: Mapping[Any, Any] | None = None,
        *,
        proximal_pull: float = 0.15,
        use_fisher: bool = True,
        frozen_experts: Sequence[int] | set[int] | None = None,
    ) -> list[dict[str, Any]]:
        reports: list[dict[str, Any]] = []
        for bucket in self.buckets.values():
            if bucket.u_lat is None or not bucket.u_lat.requires_grad:
                continue
            fw = None
            if use_fisher and optimizer_state is not None and bucket.u_lat in optimizer_state:
                st = optimizer_state[bucket.u_lat]
                if "exp_avg_sq" in st:
                    fw = st["exp_avg_sq"].float().sqrt()
            reports.append(
                bucket.viterbi_resnap(
                    bucket.active_table(table_bank),
                    fisher_weights=fw,
                    proximal_pull=proximal_pull,
                    frozen_experts=frozen_experts,
                )
            )
        return reports

    @torch.no_grad()
    def export_to_dir(
        self,
        output_dir: Path,
        table_bank: TrellisTableBank,
        *,
        ep_group=None,
        write: bool = True,
    ) -> list[Path]:
        local_payload: dict[int, dict[str, Any]] = {}
        for key, bucket in self.buckets.items():
            b = int(key)
            local_payload[b] = {
                "experts": bucket.global_experts.detach().cpu().to(torch.int32).contiguous(),
                "start_state": bucket.start_state.detach().cpu().to(torch.uint8).contiguous(),
                "scale": bucket.scale.detach().cpu().float().contiguous(),
                "planes": [pl.detach().cpu().to(torch.uint8).contiguous() for pl in bucket.planes_list()],
                "table": None if bucket.local_table is None else bucket.local_table.detach().cpu().float().contiguous(),
            }

        if dist.is_available() and dist.is_initialized() and ep_group is not None and dist.get_world_size(ep_group) > 1:
            gathered: list[dict[int, dict[str, Any]]] = [{} for _ in range(dist.get_world_size(ep_group))]
            dist.all_gather_object(gathered, local_payload, group=ep_group)
        else:
            gathered = [local_payload]

        if not write:
            return []

        merged_by_b: dict[int, dict[str, Any]] = {}
        table_hashes = {b: table_bank.table_hash(b) for b in table_bank.bits_tuple}
        all_bits = sorted({b for rank_dict in gathered for b in rank_dict})
        for b in all_bits:
            parts = [rank_dict[b] for rank_dict in gathered if b in rank_dict]
            experts = torch.cat([p["experts"] for p in parts], dim=0)
            order = torch.argsort(experts)
            merged_by_b[b] = {
                "experts": experts[order].contiguous(),
                "start_state": torch.cat([p["start_state"] for p in parts], dim=0)[order].contiguous(),
                "scale": torch.cat([p["scale"] for p in parts], dim=0)[order].contiguous(),
                "planes": [torch.cat([p["planes"][pi] for p in parts], dim=0)[order].contiguous() for pi in range(b)],
                "table": parts[0]["table"],
            }
        return save_trellis_part_buckets(output_dir, self.layer, self.part, self.fit_tag, merged_by_b, table_hashes)


class L2AnchorBank:
    """Gradient-level L2 anchor ``p.grad += lambda * (p - p_0)`` preventing drift on unquantized layers."""

    def __init__(self, anchors: Iterable[tuple[nn.Parameter, float]]):
        self._items: list[tuple[nn.Parameter, torch.Tensor, float]] = [
            (p, p.detach().float().clone(), float(lam)) for p, lam in anchors if p.requires_grad and lam > 0.0
        ]

    @torch.no_grad()
    def apply_grad_anchors(self) -> None:
        for param, p0, lam in self._items:
            if param.grad is None:
                continue
            param.grad.add_((param.detach().float() - p0.to(param.device)) * lam)


class ContinuousParamEMA:
    """Phase 3 frozen-code exponential moving average (``decay = 0.99``) for continuous parameters."""

    def __init__(self, params: Iterable[nn.Parameter], decay: float = 0.99):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"ema decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self._params = [p for p in params if p.requires_grad]
        self._shadow = [p.detach().float().clone() for p in self._params]
        self._backup: list[torch.Tensor] | None = None

    @torch.no_grad()
    def update(self) -> None:
        one_minus = 1.0 - self.decay
        for param, shadow in zip(self._params, self._shadow, strict=True):
            shadow.mul_(self.decay).add_(param.detach().float(), alpha=one_minus)

    @torch.no_grad()
    def apply_to_model(self) -> None:
        self._backup = [p.detach().clone() for p in self._params]
        for param, shadow in zip(self._params, self._shadow, strict=True):
            param.copy_(shadow.to(dtype=param.dtype, device=param.device))

    @torch.no_grad()
    def restore(self) -> None:
        if self._backup is None:
            return
        for param, saved in zip(self._params, self._backup, strict=True):
            param.copy_(saved)
        self._backup = None


@torch.no_grad()
def verify_step0_export_parity(
    part: TrellisMoEPart,
    table_bank: TrellisTableBank,
    export_dir: Path,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> float:
    """Step-0 byte-identity export gate: exports, reloads, and returns max abs diff (must be ``0.0``)."""
    table_bank.save_tables(export_dir)
    part.export_to_dir(export_dir, table_bank)
    reloaded_bank = TrellisTableBank.from_dir(export_dir, bits=table_bank.bits_tuple, trainable=False)
    reloaded_part = TrellisMoEPart(
        export_dir,
        layer=part.layer,
        part=part.part,
        fit_tag=part.fit_tag,
        table_bank=reloaded_bank,
        rows=part.rows,
        columns=part.columns,
        ep_start=part.ep_start,
        ep_end=part.ep_end,
        train_codes=False,
        train_scales=False,
        cache_indices=False,
    )
    w_before = part.effective_weight(table_bank, out_dtype=out_dtype).cpu()
    w_after = reloaded_part.effective_weight(reloaded_bank, out_dtype=out_dtype).cpu()
    return float((w_before - w_after).abs().max().item())


# ========================================================================================
# 4. Serving Runtime (Zero-Unpack Grouped GEMM) & vLLM Adapter Hook
# ========================================================================================


class TrellisServingMoEPart(nn.Module):
    """Inference-only mixed-bit Trellis MoE projection holding ONLY packed bitplanes + scales + 61 KB tables."""

    def __init__(
        self,
        fit_dir: Path,
        layer: int,
        part: str,
        fit_tag: str,
        table_bank: TrellisTableBank,
        *,
        rows: int,
        columns: int,
        num_experts: int,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.part = TrellisMoEPart(
            fit_dir,
            layer=layer,
            part=part,
            fit_tag=fit_tag,
            table_bank=table_bank,
            rows=rows,
            columns=columns,
            ep_start=0,
            ep_end=num_experts,
            train_codes=False,
            train_scales=False,
            cache_indices=False,
            train_table=False,
            device=device,
        )
        self.table_bank = table_bank

    def forward(self, x: torch.Tensor, offs: torch.Tensor, *, use_triton: bool | None = None) -> torch.Tensor:
        bucket_args = [
            (
                bucket.local_slots,
                bucket.start_state,
                bucket.planes_list(),
                bucket.active_table(self.table_bank).reshape(-1),
                bucket.scale,
            )
            for bucket in self.part.buckets.values()
        ]
        return trellis_mixed_grouped_gemm_forward(x, bucket_args, offs, use_triton=use_triton)


class TrellisServingMoELayer(nn.Module):
    """Complete packed mixed-bit Trellis SwiGLU MoE layer for zero-unpack Halo / vLLM serving."""

    def __init__(
        self,
        gate_up: TrellisServingMoEPart,
        down: TrellisServingMoEPart,
        *,
        softcap: float | None = None,
    ):
        super().__init__()
        self.gate_up = gate_up
        self.down = down
        self.softcap = softcap

    def forward(self, x: torch.Tensor, offs: torch.Tensor, *, use_triton: bool | None = None) -> torch.Tensor:
        gu = self.gate_up(x, offs, use_triton=use_triton)
        gate, up = gu.chunk(2, dim=-1)
        if self.softcap is not None and self.softcap > 0.0:
            up = self.softcap * torch.tanh(up / self.softcap)
        hidden = F.silu(gate) * up
        return self.down(hidden, offs, use_triton=use_triton)


class SynHaloTrellisMoEMethod:
    """vLLM-compatible ``FusedMoEMethodBase`` adapter routing experts through packed Trellis grouped GEMM."""

    def __init__(self, checkpoint_dir: Path, fit_tag: str = "v996-kkt", *, softcap: float | None = None):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.fit_tag = fit_tag
        self.softcap = softcap
        self.table_bank = TrellisTableBank.from_dir(self.checkpoint_dir, trainable=False)

    def load_layer(
        self,
        layer: int,
        *,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        device: str | torch.device = "cpu",
    ) -> TrellisServingMoELayer:
        gu = TrellisServingMoEPart(
            self.checkpoint_dir,
            layer=layer,
            part="gate-up",
            fit_tag=self.fit_tag,
            table_bank=self.table_bank,
            rows=2 * intermediate_size,
            columns=hidden_size,
            num_experts=num_experts,
            device=device,
        )
        dn = TrellisServingMoEPart(
            self.checkpoint_dir,
            layer=layer,
            part="down",
            fit_tag=self.fit_tag,
            table_bank=self.table_bank,
            rows=hidden_size,
            columns=intermediate_size,
            num_experts=num_experts,
            device=device,
        )
        return TrellisServingMoELayer(gu, dn, softcap=self.softcap)


class SynHaloTrellisVLLMConfig:
    """Drop-in vLLM ``QuantizationConfig`` descriptor for ``synhalo_trellis`` mixed-bit checkpoints."""

    def __init__(self, checkpoint_dir: Path, fit_tag: str = "v996-kkt", *, softcap: float | None = None):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.fit_tag = fit_tag
        self.softcap = softcap

    @classmethod
    def get_name(cls) -> str:
        return "synhalo_trellis"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80  # SM80+ (Ampere / Hopper / Blackwell)

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["trellis_quant_config.json"]

    def get_quant_method(self, layer: nn.Module | None = None, prefix: str = "") -> SynHaloTrellisMoEMethod:
        del layer, prefix
        return SynHaloTrellisMoEMethod(self.checkpoint_dir, fit_tag=self.fit_tag, softcap=self.softcap)


# ========================================================================================
# 5. CLI: Checkpoint Inspection & End-to-End Smoke Verification
# ========================================================================================


def _run_demo_e2e(work_dir: Path) -> dict[str, Any]:
    torch.manual_seed(20261125)
    num_experts, hidden, inter = 4, 64, 32
    work_dir.mkdir(parents=True, exist_ok=True)
    tables = init_default_tables(work_dir)
    hashes = {b: sha256_table(t) for b, t in tables.items()}

    w_gu = torch.randn(num_experts, 2 * inter, hidden) * 0.02
    w_dn = torch.randn(num_experts, hidden, inter) * 0.03
    # Mixed-bit allocation: 2 experts at 2b, 2 experts at 4b for gate-up; 2 at 3b, 2 at 5b for down.
    gu_buckets = {}
    for b, idx in ((2, [0, 1]), (4, [2, 3])):
        st, pls, sc = quantize_experts_trellis(w_gu[idx], tables[b], b)
        gu_buckets[b] = {"experts": torch.tensor(idx, dtype=torch.int32), "start_state": st, "planes": pls, "scale": sc}
    dn_buckets = {}
    for b, idx in ((3, [0, 2]), (5, [1, 3])):
        st, pls, sc = quantize_experts_trellis(w_dn[idx], tables[b], b)
        dn_buckets[b] = {"experts": torch.tensor(idx, dtype=torch.int32), "start_state": st, "planes": pls, "scale": sc}

    save_trellis_part_buckets(work_dir, 0, "gate-up", "demo", gu_buckets, hashes)
    save_trellis_part_buckets(work_dir, 0, "down", "demo", dn_buckets, hashes)

    bank = TrellisTableBank.from_dir(work_dir, trainable=True)
    gu_part = TrellisMoEPart(work_dir, 0, "gate-up", "demo", bank, rows=2 * inter, columns=hidden, ep_end=num_experts)
    dn_part = TrellisMoEPart(work_dir, 0, "down", "demo", bank, rows=hidden, columns=inter, ep_end=num_experts)

    step0_err = verify_step0_export_parity(gu_part, bank, work_dir / "step0_check")
    cfg = TrellisHealConfig()
    opt = torch.optim.AdamW(
        [{"params": list(bank.parameters()), "lr": cfg.lr_table}]
        + gu_part.parameter_groups(cfg)
        + dn_part.parameter_groups(cfg)
    )
    head = torch.randn(128, hidden) * 0.05
    x = torch.randn(8, hidden)
    offs = torch.tensor([2, 4, 6, 8], dtype=torch.int64)
    with torch.no_grad():
        teacher_h = x @ (w_gu[0, :inter].T @ w_dn[0].T)

    losses: list[float] = []
    for _ in range(3):
        opt.zero_grad()
        w_gu_eff = gu_part.effective_weight(bank, out_dtype=torch.float32)
        w_dn_eff = dn_part.effective_weight(bank, out_dtype=torch.float32)
        # Differentiable per-expert SwiGLU pass
        outs = []
        prev = 0
        for e in range(num_experts):
            end = int(offs[e].item())
            g, u = (x[prev:end] @ w_gu_eff[e].T).chunk(2, dim=-1)
            outs.append((F.silu(g) * u) @ w_dn_eff[e].T)
            prev = end
        student_h = torch.cat(outs, dim=0)
        loss = distillation_loss(
            student_h,
            head,
            torch.ones(x.shape[0]),
            {"kind": "live", "hidden": teacher_h, "head": head},
            softcap=30.0,
            chunk=4,
            reverse_kl_weight=cfg.reverse_kl_weight,
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    resnap_reports = gu_part.resnap(bank, opt.state, proximal_pull=cfg.proximal_pull, use_fisher=cfg.resnap_use_fisher)
    healed_dir = work_dir / "healed"
    bank.save_tables(healed_dir)
    gu_part.export_to_dir(healed_dir, bank)
    dn_part.export_to_dir(healed_dir, bank)

    vllm_cfg = SynHaloTrellisVLLMConfig(healed_dir, fit_tag="demo")
    serving_layer = vllm_cfg.get_quant_method().load_layer(
        0, hidden_size=hidden, intermediate_size=inter, num_experts=num_experts
    )
    served_y = serving_layer(x, offs, use_triton=False)
    footprint = checkpoint_footprint_report(
        healed_dir, bf16_baseline_bytes=(w_gu.numel() + w_dn.numel()) * 2
    )
    return {
        "step0_max_abs_err": step0_err,
        "heal_losses": losses,
        "resnap_reports": resnap_reports,
        "served_output_shape": list(served_y.shape),
        "served_finite": bool(torch.isfinite(served_y).all().item()),
        "footprint": footprint,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="synHalo1 Trellis runtime CLI")
    parser.add_argument("--mode", choices=("inspect", "demo-e2e"), required=True)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--bf16-bytes", type=int, default=None)
    args = parser.parse_args()
    if args.mode == "inspect":
        report = checkpoint_footprint_report(args.dir, bf16_baseline_bytes=args.bf16_bytes)
    else:
        report = _run_demo_e2e(args.dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

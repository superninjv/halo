"""Frozen expert weights kept in a release's block-scaled format (NVFP4 or MXFP8) and dequantized to bf16 per GEMM.

A bank holds one projection for this rank's experts in ``F.linear`` convention (``[E, N, K]``, blocks along ``K``).
The grouped GEMM dequantizes it for the call and again in backward instead of saving the bf16 weight, and gives the
weight no gradient: a bank is the frozen base under LoRA."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK, dequantize_bank_triton, supports_fused_dequant
from halo.kernels.lowp.frozen_grouped_gemm import (
    frozen_bank_chunk_experts,
    frozen_bank_fused_gemm_enabled,
    frozen_grouped_gemm_bwd_dx,
    frozen_grouped_gemm_fwd,
    supports_fused_frozen_gemm,
)
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from halo.kernels.lowp.spec import QuantFormat
from halo.log import warn_once

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from halo.models.moe.family_specs import FrozenExpertSlot

# ``dequantize`` holds int64 nibble indices and fp32 elements, ~15x its bf16 output, so it runs a few experts at a time.
_DEQUANT_EXPERT_CHUNK = 4
_SUPPORTED_ACTIVATION_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_OFFS_DTYPES = (torch.int32, torch.int64)

# (format, K) of the CUDA banks already reported on the eager path.
_eager_cuda_banks_warned: set[tuple[QuantFormat, int]] = set()


@dataclass(frozen=True)
class FrozenExpertBank:
    """``data``: ``[E, N, K/2]`` uint8 nibbles (NVFP4) or ``[E, N, K]`` e4m3 (MXFP8); ``scales``: one per block along
    ``K``; ``global_scale``: NVFP4's fp32 per-expert scale ``[E]``."""

    quant_format: QuantFormat
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"frozen expert banks hold nvfp4 or mxfp8, got {self.quant_format!r}")
        if self.data.ndim != 3:
            raise ValueError(f"frozen expert bank data must be 3-D [E, N, packed_K], got shape {tuple(self.data.shape)}")
        block_size = FORMAT_BLOCK_SIZE[self.quant_format]
        if self.in_features % block_size != 0:
            raise ValueError(
                f"{self.quant_format} bank in_features ({self.in_features}) must be a multiple of {block_size}"
            )
        if self.scales.device != self.data.device:
            raise ValueError(f"bank scales device {self.scales.device} does not match data device {self.data.device}")
        if self.global_scale is not None and self.global_scale.device != self.data.device:
            raise ValueError(
                f"bank global_scale device {self.global_scale.device} does not match data device {self.data.device}"
            )
        expected_scales = (*self.data.shape[:-1], self.in_features // block_size)
        expected_global = (self.num_experts,) if self.quant_format == "nvfp4" else None
        actual_global = None if self.global_scale is None else tuple(self.global_scale.shape)
        if tuple(self.scales.shape) != expected_scales or actual_global != expected_global:
            raise ValueError(
                f"{self.quant_format} bank of data {list(self.data.shape)} needs scales {list(expected_scales)} and "
                f"global scale {expected_global}, got {list(self.scales.shape)} and {actual_global}"
            )
        if self.quant_format == "nvfp4":
            if self.data.dtype != torch.uint8 or self.scales.dtype != torch.float8_e4m3fn:
                raise ValueError(
                    f"nvfp4 bank expects uint8 data and float8_e4m3fn scales, got {self.data.dtype} and "
                    f"{self.scales.dtype}"
                )
        elif self.data.dtype != torch.float8_e4m3fn or self.scales.dtype != torch.uint8:
            raise ValueError(
                f"mxfp8 bank expects float8_e4m3fn data and uint8 scales, got {self.data.dtype} and {self.scales.dtype}"
            )

    @property
    def num_experts(self) -> int:
        return self.data.shape[0]

    @property
    def out_features(self) -> int:
        return self.data.shape[1]

    @property
    def in_features(self) -> int:
        return self.data.shape[2] * (2 if self.quant_format == "nvfp4" else 1)

    def dequantize_linear(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        """Experts ``[start, end)`` as bf16 ``[E, N, K]``."""
        end = self.num_experts if end is None else end
        # One fused kernel on CUDA, bit-identical to the eager path below.
        if supports_fused_dequant(self.data, self.in_features):
            with torch.profiler.record_function(f"frozen_bank.dequantize_fused[{self.quant_format}]"):
                global_scale = None if self.global_scale is None else self.global_scale[start:end]
                return dequantize_bank_triton(
                    self.data[start:end], self.scales[start:end], global_scale, self.quant_format
                )
        if self.data.is_cuda:
            warn_once(
                logger,
                _eager_cuda_banks_warned,
                (self.quant_format, self.in_features),
                "A CUDA %s frozen expert bank of K=%d dequantizes on the eager path: the fused kernel takes K a "
                "multiple of %d.",
                self.quant_format,
                self.in_features,
                FUSED_DEQUANT_BLOCK,
            )
        packed = self.quant_format == "nvfp4"
        out = torch.empty(
            (end - start, self.out_features, self.in_features), dtype=torch.bfloat16, device=self.data.device
        )
        with torch.profiler.record_function(f"frozen_bank.dequantize[{self.quant_format}]"):
            for lo in range(start, end, _DEQUANT_EXPERT_CHUNK):
                hi = min(lo + _DEQUANT_EXPERT_CHUNK, end)
                chunk = BlockScaledTensor(
                    data=self.data[lo:hi],
                    scales=self.scales[lo:hi],
                    block_size=FORMAT_BLOCK_SIZE[self.quant_format],
                    axis=-1,
                    packed=packed,
                    pow2_scale=not packed,
                    global_scale=None if self.global_scale is None else self.global_scale[lo:hi].view(-1, 1, 1),
                )
                out[lo - start : hi - start] = dequantize(chunk)
        return out


def warm_fused_dequant_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Launch the fused dequant on one expert of each format and ``K`` among ``banks``, as a kernel's first launch
    compiles it. A bank on the eager path launches nothing."""
    warmed = set()
    for bank in banks:
        variant = (bank.quant_format, bank.in_features)
        if variant not in warmed and supports_fused_dequant(bank.data, bank.in_features):
            warmed.add(variant)
            bank.dequantize_linear(0, 1)


def build_frozen_banks(
    experts: nn.Module, slots: Sequence[FrozenExpertSlot], start: int, end: int, *, already_sharded: bool
) -> dict[str, FrozenExpertBank]:
    """Experts ``[start, end)`` of the container the load filled per ``slots``, one bank per projection keyed by its
    weight name; ``already_sharded`` when the container holds only this rank's experts."""
    rows = slice(None) if already_sharded else slice(start, end)
    banks = {}
    for slot in slots:
        data, scales = experts._buffers[slot.weight], experts._buffers[slot.scale]
        global_scale = None
        if data.dtype == torch.uint8:
            amax = experts._buffers[slot.amax][rows]
            global_scale = (amax.float() / experts._buffers[slot.denominator].float()).contiguous()
        quant_format = "nvfp4" if data.dtype == torch.uint8 else "mxfp8"
        banks[slot.weight] = FrozenExpertBank(
            quant_format, data[rows].contiguous(), scales[rows].contiguous(), global_scale
        )
    return banks


def _validate_grouped_mm_inputs(mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank) -> None:
    """Validate shapes, devices, and dtypes before narrowing offsets or dispatching to any kernel."""
    if mat_a.ndim not in (2, 3):
        raise ValueError(f"mat_a must be 2-D or 3-D, got shape {tuple(mat_a.shape)}")
    if mat_a.device != bank.data.device:
        raise ValueError(f"mat_a device {mat_a.device} does not match bank device {bank.data.device}")
    if mat_a.dtype not in _SUPPORTED_ACTIVATION_DTYPES:
        raise ValueError(f"unsupported activation dtype {mat_a.dtype} for frozen bank grouped GEMM")
    if mat_a.shape[-1] != bank.in_features:
        raise ValueError(f"mat_a last dim ({mat_a.shape[-1]}) does not match bank in_features ({bank.in_features})")
    if mat_a.ndim == 3:
        if mat_a.shape[0] != bank.num_experts:
            raise ValueError(
                f"3-D mat_a dim 0 ({mat_a.shape[0]}) does not match bank num_experts ({bank.num_experts})"
            )
        if offs is not None:
            raise ValueError("offs must be None for 3-D mat_a")
        return
    if offs is None:
        raise ValueError("2-D mat_a requires 1-D offs of length bank.num_experts")
    if offs.ndim != 1:
        raise ValueError(f"offs must be 1-D, got shape {tuple(offs.shape)}")
    if offs.numel() != bank.num_experts:
        raise ValueError(f"offs length ({offs.numel()}) does not match bank num_experts ({bank.num_experts})")
    if offs.device != mat_a.device:
        raise ValueError(f"offs device {offs.device} does not match mat_a device {mat_a.device}")
    if offs.dtype not in _SUPPORTED_OFFS_DTYPES:
        raise ValueError(f"offs must be int32 or int64, got {offs.dtype}")


def _validate_host_ends(ends: Sequence[int], total_rows: int, num_experts: int) -> None:
    if len(ends) != num_experts:
        raise ValueError(f"offs length ({len(ends)}) does not match bank num_experts ({num_experts})")
    prev = 0
    for expert, end in enumerate(ends):
        if end < prev or end > total_rows:
            raise ValueError(
                f"offs must be nondecreasing within [0, {total_rows}], got offs[{expert}]={end} after {prev}"
            )
        prev = end


def _narrow_offs_int32(offs: torch.Tensor, total_rows: int) -> torch.Tensor:
    if total_rows > torch.iinfo(torch.int32).max:
        raise ValueError(f"total_rows ({total_rows}) exceeds int32 range required by F.grouped_mm")
    if offs.device.type == "cpu" or offs.dtype != torch.int32:
        _validate_host_ends(offs.tolist(), total_rows, offs.numel())
    return offs.to(torch.int32)


def _chunked_bank_fwd(
    mat_a: torch.Tensor,
    offs: torch.Tensor,
    bank: FrozenExpertBank,
    chunk_size: int,
    *,
    ends: Sequence[int] | None = None,
) -> torch.Tensor:
    """Bounded-workspace grouped forward: dequantize at most ``chunk_size`` experts at a time, skipping empty chunks."""
    _validate_grouped_mm_inputs(mat_a, offs, bank)
    total_rows = mat_a.shape[0]
    if total_rows == 0 or bank.out_features == 0 or bank.in_features == 0:
        return torch.zeros((total_rows, bank.out_features), device=mat_a.device, dtype=mat_a.dtype)
    num_experts = bank.num_experts
    host_ends = tuple(ends) if ends is not None else tuple(offs.tolist())
    _validate_host_ends(host_ends, total_rows, num_experts)
    out = torch.zeros((total_rows, bank.out_features), device=mat_a.device, dtype=mat_a.dtype)
    for lo in range(0, num_experts, chunk_size):
        hi = min(lo + chunk_size, num_experts)
        row_start = 0 if lo == 0 else host_ends[lo - 1]
        row_end = host_ends[hi - 1]
        if row_end <= row_start:
            continue
        local_offs = (offs[lo:hi] - row_start).to(torch.int32)
        weight = bank.dequantize_linear(lo, hi).to(mat_a.dtype).transpose(1, 2)
        chunk_out = F.grouped_mm(mat_a[row_start:row_end], weight, offs=local_offs)
        del weight
        out[row_start:row_end] = chunk_out
        del chunk_out, local_offs
    return out


def _chunked_bank_bwd_dx(
    grad_output: torch.Tensor,
    offs: torch.Tensor,
    bank: FrozenExpertBank,
    chunk_size: int,
    *,
    ends: Sequence[int] | None = None,
) -> torch.Tensor:
    """Bounded-workspace grouped input backward: dequantize at most ``chunk_size`` experts at a time."""
    if grad_output.ndim != 2 or grad_output.shape[1] != bank.out_features:
        raise ValueError(
            f"grad_output must be 2-D [total_rows, {bank.out_features}], got shape {tuple(grad_output.shape)}"
        )
    if offs.ndim != 1 or offs.numel() != bank.num_experts:
        raise ValueError(f"offs must be 1-D of length {bank.num_experts}, got shape {tuple(offs.shape)}")
    total_rows = grad_output.shape[0]
    if total_rows == 0 or bank.in_features == 0 or bank.out_features == 0:
        return torch.zeros((total_rows, bank.in_features), device=grad_output.device, dtype=grad_output.dtype)
    num_experts = bank.num_experts
    host_ends = tuple(ends) if ends is not None else tuple(offs.tolist())
    _validate_host_ends(host_ends, total_rows, num_experts)
    grad_a = torch.zeros((total_rows, bank.in_features), device=grad_output.device, dtype=grad_output.dtype)
    for lo in range(0, num_experts, chunk_size):
        hi = min(lo + chunk_size, num_experts)
        row_start = 0 if lo == 0 else host_ends[lo - 1]
        row_end = host_ends[hi - 1]
        if row_end <= row_start:
            continue
        local_offs = (offs[lo:hi] - row_start).to(torch.int32)
        weight = bank.dequantize_linear(lo, hi).to(grad_output.dtype).transpose(1, 2)
        chunk_dx, _ = grouped_mm_grads(
            None, weight, grad_output[row_start:row_end], local_offs, needs_a=True, needs_b=False
        )
        del weight
        grad_a[row_start:row_end] = chunk_dx
        del chunk_dx, local_offs
    return grad_a


class _FrozenBankGroupedMM(Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank) -> torch.Tensor:
        _validate_grouped_mm_inputs(mat_a, offs, bank)
        ctx.bank = bank
        ctx.use_fused = False
        ctx.is_empty = False
        ctx.chunk_ends = None
        ctx.chunk_size = 0

        if mat_a.ndim == 2:
            total_rows = mat_a.shape[0]
            if total_rows == 0 or bank.out_features == 0 or bank.in_features == 0:
                ctx.is_empty = True
                ctx.in_shape = tuple(mat_a.shape)
                ctx.in_dtype = mat_a.dtype
                ctx.in_device = mat_a.device
                return torch.zeros((total_rows, bank.out_features), device=mat_a.device, dtype=mat_a.dtype)
        elif mat_a.numel() == 0 or bank.out_features == 0:
            ctx.is_empty = True
            ctx.in_shape = tuple(mat_a.shape)
            ctx.in_dtype = mat_a.dtype
            ctx.in_device = mat_a.device
            return torch.zeros(
                (mat_a.shape[0], mat_a.shape[1], bank.out_features), device=mat_a.device, dtype=mat_a.dtype
            )

        use_fused = (
            offs is not None
            and mat_a.dim() == 2
            and frozen_bank_fused_gemm_enabled()
            and supports_fused_frozen_gemm(bank.data, bank.in_features)
        )
        ctx.use_fused = use_fused
        if use_fused:
            out, tiles = frozen_grouped_gemm_fwd(
                mat_a, bank.data, bank.scales, bank.global_scale, bank.quant_format, offs
            )
            ctx.save_for_backward(offs, *tiles)
            return out

        chunk_size = frozen_bank_chunk_experts()
        if offs is not None and mat_a.dim() == 2 and 0 < chunk_size < bank.num_experts:
            host_ends = tuple(offs.tolist())
            _validate_host_ends(host_ends, mat_a.shape[0], bank.num_experts)
            if mat_a.shape[0] > torch.iinfo(torch.int32).max:
                raise ValueError(f"total_rows ({mat_a.shape[0]}) exceeds int32 range required by F.grouped_mm")
            offs_i32 = offs.to(torch.int32)
            ctx.chunk_ends = host_ends
            ctx.chunk_size = chunk_size
            ctx.save_for_backward(offs_i32)
            return _chunked_bank_fwd(mat_a, offs_i32, bank, chunk_size, ends=host_ends)

        offs_i32 = None if offs is None else _narrow_offs_int32(offs, mat_a.shape[0])
        ctx.save_for_backward(offs_i32)
        weight = bank.dequantize_linear().to(mat_a.dtype).transpose(1, 2)
        return F.grouped_mm(mat_a, weight, offs=offs_i32)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        if ctx.is_empty:
            return torch.zeros(ctx.in_shape, device=ctx.in_device, dtype=ctx.in_dtype), None, None
        if ctx.use_fused:
            _offs, tile_expert, tile_start, tile_end = ctx.saved_tensors
            grad_a = frozen_grouped_gemm_bwd_dx(
                grad_output,
                ctx.bank.data,
                ctx.bank.scales,
                ctx.bank.global_scale,
                ctx.bank.quant_format,
                ctx.bank.in_features,
                (tile_expert, tile_start, tile_end),
            )
            return grad_a, None, None
        (offs,) = ctx.saved_tensors
        if ctx.chunk_ends is not None and offs is not None and grad_output.dim() == 2:
            return (
                _chunked_bank_bwd_dx(grad_output, offs, ctx.bank, ctx.chunk_size, ends=ctx.chunk_ends),
                None,
                None,
            )
        weight = ctx.bank.dequantize_linear().to(grad_output.dtype).transpose(1, 2)
        grad_a, _ = grouped_mm_grads(None, weight, grad_output, offs, needs_a=True, needs_b=False)
        del weight
        return grad_a, None, None


def frozen_bank_grouped_mm(mat_a: torch.Tensor, bank: FrozenExpertBank, *, offs: torch.Tensor | None) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times the bank's ``[E, K, N]`` weights."""
    return _FrozenBankGroupedMM.apply(mat_a, offs, bank)

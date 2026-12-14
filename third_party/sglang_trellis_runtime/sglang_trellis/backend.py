# SPDX-License-Identifier: Apache-2.0
"""Pluggable execution backends for Box-12 Trellis inference.

Separates SGLang integration (scheduler, RadixCache, hybrid KV/conv pool, OpenAI server)
from the compute kernel implementation:
  - `TritonPortableBackend`: portable pure-Triton Box-12 Trellis + b5c + glob8_k4_v3_pk8
    kernels running on NVIDIA (SM80/90/100/120) and AMD ROCm (gfx1200/gfx942/gfx950).
  - `MegakernelBackend`: clean single-op persistent forward interface for custom SM120
    (RTX PRO 6000) and gfx1200 (RX 9060 XT) megakernels operating directly on `Box12ModelArena`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import torch

from .arena import Box12BucketView, Box12ModelArena, DenseB5CView
from .device import DeviceInfo, detect_device
from .kernels.dense_b5c import b5c_linear
from .kernels.trellis_moe import trellis_moe_part_forward


class DecodeStepBackend(ABC):
    """Abstract kernel contract shared by portable Triton and future single-op megakernels."""

    def __init__(self, arena: Box12ModelArena, device_info: DeviceInfo | None = None) -> None:
        self.arena = arena
        self.device_info = device_info or detect_device(arena.arena.device)

    @abstractmethod
    def dense_linear(
        self,
        x: torch.Tensor,
        weight: DenseB5CView,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        ...

    @abstractmethod
    def moe_part(
        self,
        x_routed: torch.Tensor,       # [total_rows, K] bf16 sorted or source-ordered
        expert_ids: torch.Tensor,     # [total_rows] int32 global expert id per row
        buckets: list[Box12BucketView],
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        ...

    def supports_single_op_forward(self) -> bool:
        return False

    def forward_decode_megakernel(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_pool_ptrs: dict[str, int],
        conv_state_ptr: int,
        *,
        num_loop_passes: int = 3,
    ) -> torch.Tensor:
        raise NotImplementedError("Single-op forward megakernel not implemented on this backend")


class TritonPortableBackend(DecodeStepBackend):
    """Portable zero-PTX Triton backend for Box-12 Trellis + 5-bit b5c + glob8_k4_v3_pk8."""

    def dense_linear(
        self,
        x: torch.Tensor,
        weight: DenseB5CView,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return b5c_linear(x, weight.packed, weight.scales, out_dtype=out_dtype)

    def moe_part(
        self,
        x_routed: torch.Tensor,
        expert_ids: torch.Tensor,
        buckets: list[Box12BucketView],
        *,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        return trellis_moe_part_forward(
            x_routed,
            expert_ids,
            buckets,
            self.arena.tables,
            out_dtype=out_dtype,
        )


class MegakernelBackend(TritonPortableBackend):
    """Drop-in target for single-fused-op persistent decode on RTX PRO 6000 (sm_120) & RX 9060 XT (gfx1200).

    Holds a pre-built flat descriptor table over `Box12ModelArena` so native CUDA/HIP persistent
    decode kernels can replace the per-layer Python loop with zero SGLang changes.
    """

    def __init__(self, arena: Box12ModelArena, device_info: DeviceInfo | None = None) -> None:
        super().__init__(arena, device_info=device_info)
        self.descriptor_table = arena.arena.export_offset_table()
        self._native_ext = None  # Populated once sm_120 / gfx1200 compiled extension is loaded

    def supports_single_op_forward(self) -> bool:
        return self._native_ext is not None

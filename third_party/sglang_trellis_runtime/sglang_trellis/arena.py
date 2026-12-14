# SPDX-License-Identifier: Apache-2.0
"""Flat contiguous device arenas for Box-12 Trellis weights, KV caches, and conv states.

Why one flat arena instead of hundreds of scattered PyTorch allocations:
1. Zero fragmentation: `t3_qah_p3_final` packs cleanly inside 9.45 GB VRAM with exact accounting.
2. Megakernel-ready ABI: every weight tensor, codebook, scale vector, and controller sits at a
   fixed 256-byte-aligned offset inside one base `uint8` buffer, so a single-fused-op persistent
   megakernel (SM120 RTX PRO 6000 or gfx1200 RX 9060 XT) can receive a single flat descriptor table
   without changing SGLang's loader, scheduler, or RadixCache integration.
"""

from __future__ import annotations

import ctypes
import weakref
from dataclasses import dataclass, field
from typing import Any
import torch

ARENA_ALIGN_BYTES: int = 256


def align_up(n: int, align: int = ARENA_ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


@dataclass(frozen=True)
class ArenaSlice:
    """Descriptor for one aligned tensor living inside a `ByteArena`."""
    name: str
    byte_offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype


class ByteArena:
    """Two-pass (plan -> commit) static flat uint8 arena on GPU or CPU."""

    def __init__(self, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self._planned: list[ArenaSlice] = []
        self._cursor: int = 0
        self._buf: torch.Tensor | None = None
        self._views: dict[str, torch.Tensor] = {}

    def reserve(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> ArenaSlice:
        if self._buf is not None:
            raise RuntimeError("Cannot reserve into a committed ByteArena")
        numel = 1
        for d in shape:
            numel *= int(d)
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        nbytes = numel * elem_bytes
        off = align_up(self._cursor, ARENA_ALIGN_BYTES)
        sl = ArenaSlice(name=name, byte_offset=off, nbytes=nbytes, shape=tuple(int(d) for d in shape), dtype=dtype)
        self._planned.append(sl)
        self._cursor = off + nbytes
        return sl

    @property
    def total_bytes(self) -> int:
        return align_up(self._cursor, ARENA_ALIGN_BYTES)

    def commit(self, *, zero: bool = False) -> torch.Tensor:
        if self._buf is not None:
            return self._buf
        alloc = torch.zeros if zero else torch.empty
        self._buf = alloc((self.total_bytes,), dtype=torch.uint8, device=self.device)
        for sl in self._planned:
            raw = self._buf[sl.byte_offset : sl.byte_offset + sl.nbytes]
            self._views[sl.name] = raw.view(sl.dtype).view(sl.shape)
        return self._buf

    def view(self, name: str) -> torch.Tensor:
        if self._buf is None:
            raise RuntimeError("ByteArena not committed yet")
        return self._views[name]

    def slice_info(self, name: str) -> ArenaSlice:
        for sl in self._planned:
            if sl.name == name:
                return sl
        raise KeyError(name)

    @property
    def base_data_ptr(self) -> int:
        if self._buf is None:
            raise RuntimeError("ByteArena not committed yet")
        return int(self._buf.data_ptr())

    def export_offset_table(self) -> dict[str, dict[str, Any]]:
        """Return a megakernel-ready descriptor map (byte offsets + shapes + dtypes)."""
        return {
            sl.name: {
                "offset": sl.byte_offset,
                "nbytes": sl.nbytes,
                "shape": list(sl.shape),
                "dtype": str(sl.dtype).replace("torch.", ""),
            }
            for sl in self._planned
        }


def _release_mapped_host(lib: ctypes.CDLL, device: torch.device, host_ptr: int) -> None:
    # These pointers are embedded in native plans, not recorded by PyTorch's
    # stream allocator. Drain queued reads once, at teardown, never per token.
    with torch.cuda.device(device):
        torch.cuda.synchronize(device)
        lib.box12_host_mapped_free(ctypes.c_void_p(host_ptr))


class MappedHostArena:
    """Two-pass static flat uint8 arena in page-locked UVA host memory (zero-copy GPU PCIe access)."""

    def __init__(self, lib: ctypes.CDLL, device: torch.device | str) -> None:
        self._lib = lib
        self.device = torch.device(device)
        self._planned: list[ArenaSlice] = []
        self._cursor: int = 0
        self._host_ptr: int = 0
        self._dev_ptr: int = 0
        self._buf: torch.Tensor | None = None
        self._views: dict[str, torch.Tensor] = {}
        self._dev_ptrs: dict[str, int] = {}

    def reserve(self, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> ArenaSlice:
        if self._buf is not None:
            raise RuntimeError("Cannot reserve into a committed MappedHostArena")
        numel = 1
        for d in shape:
            numel *= int(d)
        elem_bytes = torch.empty((), dtype=dtype).element_size()
        nbytes = numel * elem_bytes
        off = align_up(self._cursor, ARENA_ALIGN_BYTES)
        sl = ArenaSlice(name=name, byte_offset=off, nbytes=nbytes, shape=tuple(int(d) for d in shape), dtype=dtype)
        self._planned.append(sl)
        self._cursor = off + nbytes
        return sl

    @property
    def total_bytes(self) -> int:
        return align_up(self._cursor, ARENA_ALIGN_BYTES)

    def commit(self, *, zero: bool = False) -> torch.Tensor | None:
        if self._buf is not None or self.total_bytes == 0:
            return self._buf
        hptr = ctypes.c_void_p(0)
        dptr = ctypes.c_uint64(0)
        with torch.cuda.device(self.device):
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            rc = int(self._lib.box12_host_mapped_alloc(ctypes.c_size_t(self.total_bytes), ctypes.byref(hptr), ctypes.byref(dptr)))
        if rc != 0 or not hptr.value or not dptr.value:
            raise RuntimeError(f"box12_host_mapped_alloc({self.total_bytes} B) failed rc={rc}")
        self._host_ptr = int(hptr.value)
        self._dev_ptr = int(dptr.value)
        raw_arr = (ctypes.c_uint8 * self.total_bytes).from_address(self._host_ptr)
        # frombuffer keeps raw_arr alive for every alias, even across close().
        # Arm cleanup before constructing views so exceptions cannot leak the pin.
        release = weakref.finalize(raw_arr, _release_mapped_host, self._lib, self.device, self._host_ptr)
        release.atexit = False  # The CUDA context may already be gone at interpreter shutdown.
        if self._host_ptr % ARENA_ALIGN_BYTES or self._dev_ptr % ARENA_ALIGN_BYTES:
            raise RuntimeError("Mapped allocation does not satisfy arena alignment")
        self._buf = torch.frombuffer(raw_arr, dtype=torch.uint8)
        if zero:
            self._buf.zero_()
        for sl in self._planned:
            raw = self._buf[sl.byte_offset : sl.byte_offset + sl.nbytes]
            self._views[sl.name] = raw.view(sl.dtype).view(sl.shape)
            self._dev_ptrs[sl.name] = self._dev_ptr + sl.byte_offset
        return self._buf

    def view(self, name: str) -> torch.Tensor:
        if self._buf is None:
            raise RuntimeError("MappedHostArena not committed yet")
        return self._views[name]

    def dev_ptr(self, name: str) -> int:
        if self._buf is None:
            raise RuntimeError("MappedHostArena not committed yet")
        return self._dev_ptrs[name]

    def close(self) -> None:
        self._views.clear()
        self._dev_ptrs.clear()
        self._buf = None
        self._host_ptr = 0
        self._dev_ptr = 0


@dataclass
class Box12BucketView:
    """One mixed-bit bucket (b in {2,3,4,5}) for a layer's gate-up or down experts."""
    bits: int
    experts: torch.Tensor       # [E_b] int32 global expert indices
    start_state: torch.Tensor   # [E_b, N] uint8
    planes: torch.Tensor        # [b, E_b, N, K // 8] uint8 contiguous plane-major
    scale: torch.Tensor         # [E_b] float32


@dataclass
class DenseB5CView:
    """Bit-packed 5-bit group-32 linear matrix (8 values -> 5 bytes = 5.0 bits/weight)."""
    packed: torch.Tensor        # [R, (C // 8) * 5] uint8
    scales: torch.Tensor        # [R, C // 32] float16
    rows: int
    cols: int
    group_size: int = 32


@dataclass
class Box12ModelArena:
    """Complete flat-arena representation of a Box-12 Trellis Inkling-2-Mini checkpoint."""
    arena: ByteArena
    tables: dict[int, torch.Tensor]                      # bits -> [512 * 2^(b-1)] float32 flat LUT
    expert_buckets: dict[tuple[int, str], list[Box12BucketView]]  # (layer, "gate-up"|"down") -> buckets
    dense_b5c: dict[str, DenseB5CView]                   # e.g. "layers.0.attn.wq_du.weight"
    raw_tensors: dict[str, torch.Tensor]                 # healed .raw overrides + small params
    host_embed: torch.Tensor | None = None               # optional host-pinned embed.weight [V, H] bf16
    tq_signs: torch.Tensor | None = None                 # [24, 128] float32 RHT signs for glob8_k4_v3_pk8
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def vram_weight_bytes(self) -> int:
        return self.arena.total_bytes

# SPDX-License-Identifier: FSL-1.1-ALv2
"""Async 1-way PCIe D2H + Multi-Threaded C++/OpenMP Host-RAM AdamW for Trellis QAH.

Designed for guerilla training on slow-PCIe (6.3 GB/s CMP 170HX) AND fast-PCIe (25-54 GB/s
A100/6000Ada/PRO6000) cards alike:
  - Eliminates GPU<->CPU round-trips during AdamW (`cpu_adamw.cpp` compiled `-O3 -march=native -fopenmp`).
  - Supports BOTH:
      * `precision="int16"` (~91 GiB full-model host RAM, 45.5 GiB per PP=2 stage -> fits 144 GB CMP 170HX!)
      * `precision="fp32"`  (~273 GiB full-model host RAM, 136.5 GiB per PP=2 stage -> 100% lossless!)
  - Supports TWO GPU gradient accumulation modes:
      * `gpu_grad_accum=True`  (64/80/96 GB cards: keeps 22 GiB per PP=2 stage on GPU across all
        microbatches, then fires ONE 1-way async D2H at the end of the optimizer step -> <3% PCIe!)
      * `gpu_grad_accum=False` (40/48 GB cards: streams each layer's BF16 grad 1-way D2H into host RAM
        as backward finishes that layer -> only ~1.8 GiB GPU scratch!)
  - Runs the entire CPU AdamW step on a background worker thread WHILE the GPUs immediately launch
    step `t+1` forward (exact because between Viterbi re-snaps, forward/backward never read `delta_u`!).
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from cut import trellis as cut_trellis
from heal.offload import DELTA_U_MAX, INT16_SCALE, QUANT_BLOCK_SIZE, _pick_block_size

if TYPE_CHECKING:
    from heal.trellis import TrellisBucket, TrellisTableBank

_CPU_LIB_LOCK = threading.Lock()
_CPU_LIB: ctypes.CDLL | None = None
_CPU_COMPILE_FLAGS = (
    "-O3",
    "-march=native",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-fopenmp",
    "-shared",
    "-fPIC",
    "-std=c++17",
)


def _parse_cpu_list(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.update(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _detect_numa_node_count() -> int:
    try:
        spec = Path("/sys/devices/system/node/online").read_text(encoding="utf-8")
        return max(1, len(_parse_cpu_list(spec)))
    except OSError:
        return 1


def _effective_cgroup_cpus() -> set[int]:
    for p in (
        Path("/sys/fs/cgroup/cpuset.cpus.effective"),
        Path("/sys/fs/cgroup/cpuset/cpuset.cpus"),
        Path("/sys/devices/system/cpu/online"),
    ):
        try:
            text = p.read_text(encoding="utf-8").strip()
            if text:
                parsed = _parse_cpu_list(text)
                if parsed:
                    return parsed
        except OSError:
            continue
    return set(range(os.cpu_count() or 1))


try:
    _INITIAL_AFFINITY: set[int] | None = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
except OSError:
    _INITIAL_AFFINITY = None


def _ensure_thread_affinity(n_omp: int) -> None:
    """Restore broad CPU affinity if an OpenMP/transformers import pinned this thread to 1 core."""
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity") or n_omp <= 2:
        return
    try:
        cur = os.sched_getaffinity(0)
    except OSError:
        return
    # Single physical core with 2 SMT siblings shows up as len(cur) <= 2; restore full allowed set
    # so OpenMP threads don't pile onto core 0 (20x-80x slowdown!).
    if len(cur) >= min(n_omp, os.cpu_count() or n_omp):
        return
    target = _INITIAL_AFFINITY if (_INITIAL_AFFINITY and len(_INITIAL_AFFINITY) >= min(n_omp, os.cpu_count() or n_omp)) else _effective_cgroup_cpus()
    if len(target) > len(cur):
        try:
            os.sched_setaffinity(0, target)
        except OSError:
            pass


def _load_cpu_adamw_lib() -> ctypes.CDLL:
    """JIT-compile `heal/cpu_adamw.cpp` once with `-O3 -march=native -fopenmp` and load via ctypes."""
    global _CPU_LIB
    if _CPU_LIB is not None:
        return _CPU_LIB
    with _CPU_LIB_LOCK:
        if _CPU_LIB is not None:
            return _CPU_LIB
        src = Path(__file__).with_name("cpu_adamw.cpp")
        flags_tag = (" ".join(_CPU_COMPILE_FLAGS)).encode("utf-8")
        h = hashlib.sha256(src.read_bytes() + b"\n" + flags_tag).hexdigest()[:12]
        cache_dir = Path(os.environ.get("INKLING_CPU_CACHE_DIR", Path.home() / ".cache" / "inkling_heal"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libcpu_adamw_{h}.so"
        if not so_path.exists():
            tmp_so = cache_dir / f".libcpu_adamw_{h}_{os.getpid()}.so"
            cmd = [
                os.environ.get("CXX", "g++"),
                *_CPU_COMPILE_FLAGS,
                str(src),
                "-o",
                str(tmp_so),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"Failed to compile {src}: {res.stderr}")
            os.replace(tmp_so, so_path)
        # Only set OMP_PROC_BIND on multi-NUMA high-core hosts (>=2 NUMA nodes & >=96 vCPUs):
        # on single-socket machines it gives zero benefit and causes later `import transformers`
        # or OpenMP init to pin the main thread to core 0, trapping async worker threads on 1 core!
        ncpu = os.cpu_count() or 8
        if _detect_numa_node_count() >= 2 and ncpu >= 96:
            os.environ.setdefault("OMP_PROC_BIND", "close")
            os.environ.setdefault("OMP_PLACES", "cores")
        lib = ctypes.CDLL(str(so_path))

        lib.cpu_bf16_accum_and_sq_norm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
        lib.cpu_bf16_accum_and_sq_norm.restype = ctypes.c_double

        lib.cpu_bf16_sq_norm.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.cpu_bf16_sq_norm.restype = ctypes.c_double

        lib.cpu_masked_sq_norm_int16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.cpu_masked_sq_norm_int16.restype = ctypes.c_double

        lib.cpu_masked_sq_norm_fp32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_float,
        ]
        lib.cpu_masked_sq_norm_fp32.restype = ctypes.c_double

        lib.cpu_adamw_step_int16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
        ]
        lib.cpu_adamw_step_int16.restype = ctypes.c_float

        lib.cpu_adamw_step_fp32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
        ]
        lib.cpu_adamw_step_fp32.restype = ctypes.c_float

        lib.cpu_adamw_step_int16_per_expert.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
        ]
        lib.cpu_adamw_step_int16_per_expert.restype = ctypes.c_float

        lib.cpu_adamw_step_fp32_per_expert.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
        ]
        lib.cpu_adamw_step_fp32_per_expert.restype = ctypes.c_float

        lib.cpu_set_num_threads.argtypes = [ctypes.c_int]
        lib.cpu_set_num_threads.restype = None
        lib.cpu_get_num_threads.argtypes = []
        lib.cpu_get_num_threads.restype = ctypes.c_int
        # `torchrun` / `halo/__init__.py` sets `torch.set_num_threads(1)`, which stalls 48-core OpenMP
        # AdamW for >100s/step if OpenMP falls back to PyTorch's thread count! Store our own thread
        # budget inside `libcpu_adamw` (`num_threads(...)` on every pragma) and guard CPU affinity.
        env_thr = os.environ.get("HEAL_CPU_ADAMW_THREADS", "").strip()
        if env_thr.isdigit() and int(env_thr) > 0:
            n_omp = int(env_thr)
        else:
            # Cap at 32 physical-core threads on high-core dual-socket hosts (>=96 vCPUs) to stay
            # inside one NUMA socket per DP0 stage rank.
            n_omp = min(32, max(4, ncpu // 4)) if ncpu >= 96 else min(32, max(4, ncpu // 2))
        _ensure_thread_affinity(n_omp)
        lib.cpu_set_num_threads(n_omp)
        lib._configured_omp_threads = n_omp  # type: ignore[attr-defined]

        _CPU_LIB = lib
        return lib


class _PinnedRing:
    """Bounded reusable pinned-CPU staging slots for 1-way async GPU -> CPU DMA."""

    def __init__(self, max_slots: int = 2) -> None:
        self._max_slots = max(1, int(max_slots))
        self._bufs: list[torch.Tensor] = []
        self._cursor = 0

    def get(self, numel: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        cap = ((numel + 4_194_303) // 4_194_304) * 4_194_304
        idx = self._cursor % self._max_slots
        self._cursor += 1
        while len(self._bufs) <= idx:
            self._bufs.append(torch.empty((cap,), dtype=dtype, device="cpu", pin_memory=True))
        if self._bufs[idx].numel() < cap or self._bufs[idx].dtype != dtype:
            self._bufs[idx] = torch.empty((cap,), dtype=dtype, device="cpu", pin_memory=True)
        return self._bufs[idx][:numel]


class _ResnapH2DPrefetcher:
    """Event-synchronized 2-slot typed pinned H2D prefetcher for streaming Viterbi re-snap.

    Each slot holds dedicated typed pinned buffers `(du, svq, svs)` plus the CUDA event
    marking when the previous async H2D copy reading that slot completed. Synchronizing
    that event before CPU overwrites the slot eliminates all CPU-write / GPU-DMA races
    both within a bucket and across buckets while avoiding dtype reallocation churn.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device)
        self._slots: list[dict[str, Any]] = [
            {"du": None, "svq": None, "svs": None, "ev": None},
            {"du": None, "svq": None, "svs": None, "ev": None},
        ]
        self._cursor = 0

    @staticmethod
    def _ensure_pinned(
        slot: dict[str, Any], key: str, numel: int, dtype: torch.dtype, align: int
    ) -> torch.Tensor:
        buf = slot[key]
        cap = ((numel + align - 1) // align) * align
        if buf is None or buf.numel() < cap or buf.dtype != dtype:
            buf = torch.empty((cap,), dtype=dtype, device="cpu", pin_memory=True)
            slot[key] = buf
        return buf[:numel]

    def enqueue(
        self,
        du_src: torch.Tensor,
        svq_src: torch.Tensor | None = None,
        svs_src: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.cuda.Event]:
        slot = self._slots[self._cursor & 1]
        self._cursor += 1
        prev_ev = slot["ev"]
        if prev_ev is not None:
            prev_ev.synchronize()
            slot["ev"] = None

        du_pin = self._ensure_pinned(slot, "du", du_src.numel(), du_src.dtype, 1_048_576).view_as(du_src)
        du_pin.copy_(du_src)
        svq_pin = svs_pin = None
        if svq_src is not None and svs_src is not None:
            svq_pin = self._ensure_pinned(slot, "svq", svq_src.numel(), svq_src.dtype, 1_048_576).view_as(svq_src)
            svq_pin.copy_(svq_src)
            svs_pin = self._ensure_pinned(slot, "svs", svs_src.numel(), svs_src.dtype, 65_536).view_as(svs_src)
            svs_pin.copy_(svs_src)

        ev: torch.cuda.Event | None = None
        try:
            with torch.cuda.stream(self.stream):
                du_gpu = du_pin.to(device=self.device, non_blocking=True)
                svq_gpu = svq_pin.to(device=self.device, non_blocking=True) if svq_pin is not None else None
                svs_gpu = svs_pin.to(device=self.device, non_blocking=True) if svs_pin is not None else None
                ev = torch.cuda.Event()
                ev.record(self.stream)
        finally:
            if ev is None:
                # Fence any partial H2D copy submitted before an exception so `drain()` or retry never races!
                ev = torch.cuda.Event()
                ev.record(self.stream)
            slot["ev"] = ev
        return du_gpu, svq_gpu, svs_gpu, ev

    def drain(self) -> None:
        """Wait for all in-flight H2D DMAs reading pinned slots to complete."""
        for slot in self._slots:
            ev = slot["ev"]
            if ev is not None:
                ev.synchronize()
                slot["ev"] = None


class HostBucketState:
    """Host-RAM shadow state + optional GPU BF16 `grad_accum` for one `TrellisBucket`.

    Exposes the exact interface expected by `_TrellisDequantSTEBackward` (`grad_accum`,
    `grad_accum_is_cuda`, `has_grad`, `enabled`, `accumulate_grad_chunk`, `viterbi_resnap_streaming`).
    """

    def __init__(
        self,
        e_b: int,
        rows: int,
        columns: int,
        bits: int,
        *,
        precision: str = "int16",
        gpu_grad_accum: bool = True,
        gpu_device: torch.device | str = "cuda",
        host_optimizer_owner: bool = True,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
    ) -> None:
        if precision not in ("int16", "fp32"):
            raise ValueError(f"precision must be 'int16' or 'fp32', got {precision!r}")
        self.e_b = int(e_b)
        self.rows = int(rows)
        self.columns = int(columns)
        self.bits = int(bits)
        self.precision = precision
        self.host_optimizer_owner = bool(host_optimizer_owner)
        self.block_size = _pick_block_size(self.columns)
        self.n_blocks = self.e_b * self.rows * (self.columns // self.block_size)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.enabled: bool = True
        self.step_count: int = 0
        self.expert_step_counts: list[int] = [0] * self.e_b
        self.dirty_experts: list[bool] = [False] * self.e_b
        self.nonzero_residual_experts: list[bool] = [False] * self.e_b
        self.expert_table_hashes: list[bytes | None] = [None] * self.e_b
        self.has_grad: bool = False
        self.has_host_grad: bool = False
        self.deferred_part_mode: bool = False
        self.active_expert_mask: list[bool] | None = None
        self.expert_lr_scales: list[float] | None = None
        self.max_abs_delta_u: float = 0.0

        dev = torch.device(gpu_device)
        self.grad_accum_is_cuda: bool = bool(gpu_grad_accum and dev.type == "cuda")
        self.grad_accum_device: torch.device = dev if self.grad_accum_is_cuda else torch.device("cpu")

        shape = (self.e_b, self.rows, self.columns)
        scale_shape = (self.e_b, self.rows, self.columns // self.block_size)

        # Only `dp_rank == 0` (`host_optimizer_owner=True`) holds host AdamW moments & `delta_u`!
        # Non-owner DP replicas reduce `grad_accum` into `dp_rank == 0` over GPU NCCL and receive
        # updated discrete codes via GPU NCCL `sync_dp_codes` (saves 75% host RAM & 100% Gloo!).
        if self.grad_accum_is_cuda:
            self.grad_accum = torch.zeros(shape, dtype=torch.bfloat16, device=dev)
            self.host_grad_accum = (
                torch.zeros(shape, dtype=torch.bfloat16, device="cpu") if self.host_optimizer_owner else None
            )
        else:
            self.host_grad_accum = torch.zeros(shape, dtype=torch.bfloat16, device="cpu")
            self.grad_accum = self.host_grad_accum

        if self.host_optimizer_owner and precision == "int16":
            self.delta_u_i16 = torch.zeros(shape, dtype=torch.int16, device="cpu")
            self.m_q = torch.zeros(shape, dtype=torch.int8, device="cpu")
            self.m_s = torch.zeros(scale_shape, dtype=torch.float16, device="cpu")
            self.sv_q = torch.zeros(shape, dtype=torch.uint8, device="cpu")
            self.sv_s = torch.zeros(scale_shape, dtype=torch.float16, device="cpu")
            self.delta_u_f32 = None
            self.m_f32 = None
            self.v_f32 = None
        elif self.host_optimizer_owner:
            self.delta_u_f32 = torch.zeros(shape, dtype=torch.float32, device="cpu")
            self.m_f32 = torch.zeros(shape, dtype=torch.float32, device="cpu")
            self.v_f32 = torch.zeros(shape, dtype=torch.float32, device="cpu")
            self.delta_u_i16 = None
            self.m_q = None
            self.m_s = None
            self.sv_q = None
            self.sv_s = None
        else:
            self.delta_u_i16 = None
            self.m_q = None
            self.m_s = None
            self.sv_q = None
            self.sv_s = None
            self.delta_u_f32 = None
            self.m_f32 = None
            self.v_f32 = None

    @torch.no_grad()
    def accumulate_grad_chunk(self, e0: int, e1: int, g_scaled_gpu: torch.Tensor) -> None:
        """Fallback path when not using fused CUDA planes kernel."""
        if not self.enabled:
            return
        if self.grad_accum_is_cuda:
            g_bf = g_scaled_gpu.detach().to(dtype=torch.bfloat16)
            if not self.has_grad and e0 == 0 and e1 == self.e_b:
                self.grad_accum.copy_(g_bf)
            else:
                self.grad_accum[e0:e1].add_(g_bf)
            self.has_grad = True
        else:
            lib = _load_cpu_adamw_lib()
            g_cpu = g_scaled_gpu.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            dst_slice = self.host_grad_accum[e0:e1]
            if not dst_slice.is_contiguous():
                raise RuntimeError("HostBucketState.host_grad_accum must stay contiguous")
            # `host_grad_accum` is guaranteed zeroed on init, `zero_grad()`, and in-place by
            # `cpu_adamw_step_*`, so always accumulate (`overwrite=0`) across partial expert chunks.
            lib.cpu_bf16_accum_and_sq_norm(dst_slice.data_ptr(), g_cpu.data_ptr(), g_cpu.numel(), 0)
            self.has_grad = True
            self.has_host_grad = True

    @torch.no_grad()
    def release_gpu_grad_accum(self) -> None:
        """Release per-bucket GPU `grad_accum` when parent `TrellisMoEPart._deferred_dw` owns accumulation."""
        if self.grad_accum_is_cuda:
            self.grad_accum = None
        self.has_grad = False
        self.deferred_part_mode = True

    @torch.no_grad()
    def ensure_gpu_grad_accum(self) -> None:
        """Re-allocate per-bucket GPU `grad_accum` if leaving deferred-part mode while still enabled."""
        if self.grad_accum_is_cuda and self.enabled and self.grad_accum is None:
            self.grad_accum = torch.zeros(
                (self.e_b, self.rows, self.columns), dtype=torch.bfloat16, device=self.grad_accum_device
            )
            self.has_grad = False
        self.deferred_part_mode = False

    @torch.no_grad()
    def zero_grad(self) -> None:
        if self.has_grad and self.grad_accum_is_cuda and self.grad_accum is not None:
            self.grad_accum.zero_()
        if self.has_host_grad and self.host_grad_accum is not None:
            self.host_grad_accum.zero_()
        self.has_grad = False
        self.has_host_grad = False
        self.active_expert_mask = None
        self.expert_lr_scales = None

    def _dequant_delta_u_gpu(self, e0: int, e1: int, device: torch.device) -> torch.Tensor:
        if self.precision == "fp32":
            assert self.delta_u_f32 is not None
            return self.delta_u_f32[e0:e1].to(device=device, dtype=torch.float32, non_blocking=True)
        assert self.delta_u_i16 is not None
        return self.delta_u_i16[e0:e1].to(device=device, dtype=torch.float32, non_blocking=True) * (
            DELTA_U_MAX / INT16_SCALE
        )

    def _write_delta_u_host(self, e0: int, e1: int, du_fp32_gpu: torch.Tensor) -> None:
        du_c = du_fp32_gpu.clamp(-DELTA_U_MAX, DELTA_U_MAX)
        if self.precision == "fp32":
            assert self.delta_u_f32 is not None
            self.delta_u_f32[e0:e1].copy_(du_c.to("cpu"))
        else:
            assert self.delta_u_i16 is not None
            q = (du_c * (INT16_SCALE / DELTA_U_MAX)).round().clamp(-32767.0, 32767.0).to(torch.int16)
            self.delta_u_i16[e0:e1].copy_(q.to("cpu"))

    def _write_delta_u_host_rows(
        self, e0: int, e1: int, acc_idx_gpu: torch.Tensor, du_acc_fp32_gpu: torch.Tensor
    ) -> None:
        """Write back ONLY accepted rows `acc_idx` (`[K, C]`) over PCIe (20x-100x less D2H!)."""
        sub_rows = (e1 - e0) * self.rows
        acc_idx_cpu = acc_idx_gpu.to("cpu", dtype=torch.int64)
        du_c = du_acc_fp32_gpu.clamp(-DELTA_U_MAX, DELTA_U_MAX)
        if self.precision == "fp32":
            assert self.delta_u_f32 is not None
            dst = self.delta_u_f32[e0:e1].view(sub_rows, self.columns)
            dst.index_copy_(0, acc_idx_cpu, du_c.to("cpu"))
        else:
            assert self.delta_u_i16 is not None
            q_cpu = (du_c * (INT16_SCALE / DELTA_U_MAX)).round().clamp(-32767.0, 32767.0).to(torch.int16).to("cpu")
            dst = self.delta_u_i16[e0:e1].view(sub_rows, self.columns)
            dst.index_copy_(0, acc_idx_cpu, q_cpu)

    def _dequant_sv_gpu(self, e0: int, e1: int, device: torch.device) -> torch.Tensor:
        if self.precision == "fp32":
            assert self.v_f32 is not None
            return self.v_f32[e0:e1].to(device=device, dtype=torch.float32).clamp_min(0.0).sqrt()
        assert self.sv_q is not None and self.sv_s is not None
        bs = self.block_size
        n_b = self.columns // bs
        svq = self.sv_q[e0:e1].to(device=device, dtype=torch.float32).unflatten(-1, (n_b, bs))
        svs = self.sv_s[e0:e1].to(device=device, dtype=torch.float32).unsqueeze(-1)
        return (svq * (svs / 255.0)).flatten(-2)

    @staticmethod
    def _table_digest(tbl_f: torch.Tensor) -> bytes:
        return hashlib.blake2b(
            tbl_f.detach().float().contiguous().cpu().view(torch.uint8).numpy().tobytes(),
            digest_size=16,
        ).digest()

    @torch.no_grad()
    def viterbi_resnap_streaming(
        self,
        bucket: TrellisBucket,
        table: torch.Tensor,
        *,
        proximal_pull: float = 0.15,
        use_fisher: bool = True,
        precomputed_trellis: cut_trellis.Trellis | None = None,
        chunk_e: int = 16,
        prefetcher: _ResnapH2DPrefetcher | None = None,
        only_dirty: bool = False,
        table_digest: bytes | None = None,
    ) -> dict[str, Any]:
        """Exact GPU Fisher-weighted Viterbi re-snap with pinned async H2D prefetch & accepted-row writeback."""
        from heal.trellis import viterbi_search_weighted

        if not self.enabled:
            return {"bits": self.bits, "changed_codes": 0, "checked_codes": 0, "flip_pct": 0.0}
        if len(self.dirty_experts) != self.e_b:
            self.dirty_experts = [False] * self.e_b
        if len(self.nonzero_residual_experts) != self.e_b:
            self.nonzero_residual_experts = [self.max_abs_delta_u > 0.0] * self.e_b
        if len(self.expert_table_hashes) != self.e_b:
            self.expert_table_hashes = [None] * self.e_b

        tbl_f = table.detach().float()
        cur_digest = table_digest if table_digest is not None else self._table_digest(tbl_f)

        # Shared table updates can make a better code exist for clean experts that already hold
        # a nonzero residual (du == 0 experts have row_err_old == 0 and can never flip, so
        # permanently protected/unmodified experts remain strictly untouched).
        if only_dirty and self.max_abs_delta_u > 0.0:
            for ei in range(self.e_b):
                if (
                    not self.dirty_experts[ei]
                    and self.nonzero_residual_experts[ei]
                    and self.expert_table_hashes[ei] != cur_digest
                ):
                    self.dirty_experts[ei] = True

        allow = list(self.dirty_experts) if only_dirty else [True] * self.e_b
        if self.active_expert_mask is not None:
            allow = [a and bool(m) for a, m in zip(allow, self.active_expert_mask)]
        if not any(allow) or self.max_abs_delta_u == 0.0:
            if self.max_abs_delta_u == 0.0:
                for ei, a in enumerate(allow):
                    if a:
                        self.dirty_experts[ei] = False
                        self.nonzero_residual_experts[ei] = False
                        self.expert_table_hashes[ei] = cur_digest
            return {
                "bits": self.bits,
                "changed_codes": 0,
                "checked_codes": 0,
                "flip_pct": 0.0,
                "accepted_rows": 0,
                "total_rows": 0,
            }
        dev = bucket.scale.device
        trellis = precomputed_trellis if precomputed_trellis is not None else cut_trellis.Trellis(tbl_f)
        flat_tbl = tbl_f.reshape(-1)
        need_fisher = bool(use_fisher and self.step_count > 0)

        all_chunks = [(e0, min(self.e_b, e0 + chunk_e)) for e0 in range(0, self.e_b, chunk_e)]
        chunks = [(e0, e1) for (e0, e1) in all_chunks if any(allow[e0:e1])]
        partial_scan = (len(chunks) < len(all_chunks)) or (not all(allow))
        use_async_h2d = bool(dev.type == "cuda" and self.precision == "int16" and len(chunks) > 0)
        owns_prefetcher = bool(use_async_h2d and prefetcher is None)
        local_prefetcher = (
            prefetcher
            if (use_async_h2d and prefetcher is not None)
            else (_ResnapH2DPrefetcher(dev) if use_async_h2d else None)
        )

        # Double-buffered event-synchronized pinned async H2D prefetch:
        # overlaps chunk c+1 host->GPU DMA with chunk c Viterbi!
        def _enqueue_h2d(c_idx: int) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.cuda.Event]:
            assert local_prefetcher is not None and self.delta_u_i16 is not None
            ce0, ce1 = chunks[c_idx]
            du_src = self.delta_u_i16[ce0:ce1]
            if need_fisher:
                assert self.sv_q is not None and self.sv_s is not None
                return local_prefetcher.enqueue(du_src, self.sv_q[ce0:ce1], self.sv_s[ce0:ce1])
            return local_prefetcher.enqueue(du_src)

        changed_total = 0
        checked_total = 0
        accepted_rows = 0
        total_rows = 0
        any_chunk_mutated = False
        max_du_gpu = torch.zeros((), dtype=torch.float32, device=dev)

        try:
            prefetched = _enqueue_h2d(0) if use_async_h2d else None
            for ci, (e0, e1) in enumerate(chunks):
                ec = e1 - e0
                sub_rows = ec * self.rows

                if use_async_h2d:
                    assert prefetched is not None
                    du_i16_g, svq_g, svs_g, h2d_ev = prefetched
                    prefetched = _enqueue_h2d(ci + 1) if (ci + 1) < len(chunks) else None
                    cur_stream = torch.cuda.current_stream(dev)
                    cur_stream.wait_event(h2d_ev)
                    # Inform PyTorch's caching allocator that `cur_stream` reads tensors allocated on `prefetcher.stream`!
                    du_i16_g.record_stream(cur_stream)
                    if svq_g is not None:
                        svq_g.record_stream(cur_stream)
                    if svs_g is not None:
                        svs_g.record_stream(cur_stream)
                    du = (du_i16_g.float() * (DELTA_U_MAX / INT16_SCALE)).reshape(sub_rows, self.columns)
                    if need_fisher:
                        assert svq_g is not None and svs_g is not None
                        bs = self.block_size
                        n_b = self.columns // bs
                        fw_full = (
                            svq_g.float().unflatten(-1, (n_b, bs)) * (svs_g.float().unsqueeze(-1) / 255.0)
                        ).flatten(-2)
                        fw_full = fw_full.reshape(sub_rows, self.columns)
                        fw_full = (fw_full / fw_full.mean(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(0.1, 10.0)
                    else:
                        fw_full = None
                    del du_i16_g, svq_g, svs_g
                else:
                    du = self._dequant_delta_u_gpu(e0, e1, dev).reshape(sub_rows, self.columns)
                    if need_fisher:
                        fw_full = self._dequant_sv_gpu(e0, e1, dev).reshape(sub_rows, self.columns)
                        fw_full = (fw_full / fw_full.mean(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(0.1, 10.0)
                    else:
                        fw_full = None

                old_z = bucket.get_flat_z_slice(e0, e1).reshape(sub_rows, self.columns)
                old_u_q = flat_tbl[old_z.to(torch.int32)]
                u_target = old_u_q + du

                windows, choice = viterbi_search_weighted(trellis, u_target, fw_full)
                new_z = ((windows << (self.bits - 1)) | choice).to(torch.int16)
                new_u_q = flat_tbl[new_z.to(torch.int32)]

                if fw_full is not None:
                    row_err_old = (fw_full * (u_target - old_u_q).square()).sum(dim=-1)
                    row_err_new = (fw_full * (u_target - new_u_q).square()).sum(dim=-1)
                else:
                    row_err_old = (u_target - old_u_q).square().sum(dim=-1)
                    row_err_new = (u_target - new_u_q).square().sum(dim=-1)

                accept = row_err_new < row_err_old
                chunk_allow = allow[e0:e1]
                eligible_rows = sum(1 for a in chunk_allow if a) * self.rows
                if not all(chunk_allow):
                    ex_allow = torch.tensor(chunk_allow, dtype=torch.bool, device=dev)
                    row_allow = ex_allow.repeat_interleave(self.rows)
                    accept = accept & row_allow
                # Single 2-int64 sync per chunk (replaces 4 separate `.item()` / `.any()` syncs!).
                changed_chunk_t = ((new_z != old_z) & accept[:, None]).sum(dtype=torch.int64)
                acc_count_t = accept.sum(dtype=torch.int64)
                chunk_changed, chunk_acc = torch.stack((changed_chunk_t, acc_count_t)).cpu().tolist()

                if chunk_acc == 0:
                    post_du = du.view(ec, self.rows, self.columns)
                    max_du_gpu = torch.maximum(max_du_gpu, du.abs().amax())
                elif chunk_acc < sub_rows:
                    # Compact accepted-row path: pack_code + bitplane scatter + host D2H ONLY on accepted rows!
                    acc_idx = torch.nonzero(accept, as_tuple=False).reshape(-1)
                    st_acc, pls_acc = cut_trellis.pack_code(
                        windows.index_select(0, acc_idx), choice.index_select(0, acc_idx), self.bits
                    )
                    acc_idx_st = acc_idx.to(bucket.start_state.device)
                    any_chunk_mutated = True
                    bucket.start_state[e0:e1].view(sub_rows).index_copy_(
                        0, acc_idx_st, st_acc.to(bucket.start_state.device)
                    )
                    for p_idx, pl_acc in enumerate(pls_acc):
                        pl_buf = getattr(bucket, f"plane_{p_idx}")
                        pl_buf[e0:e1].view(sub_rows, -1).index_copy_(
                            0, acc_idx.to(pl_buf.device), pl_acc.to(pl_buf.device)
                        )
                    if bucket.flat_z is not None:
                        z_dev = bucket.flat_z.device
                        bucket.flat_z[e0:e1].view(sub_rows, self.columns).index_copy_(
                            0, acc_idx.to(z_dev), new_z.index_select(0, acc_idx).to(z_dev)
                        )

                    ut_acc = u_target.index_select(0, acc_idx)
                    uq_acc = new_u_q.index_select(0, acc_idx)
                    u_new_acc = (ut_acc * (1.0 - proximal_pull) + uq_acc * proximal_pull) if proximal_pull > 0.0 else ut_acc
                    new_du_acc = u_new_acc - uq_acc
                    self._write_delta_u_host_rows(e0, e1, acc_idx, new_du_acc)
                    du.index_copy_(0, acc_idx, new_du_acc)
                    post_du = du.view(ec, self.rows, self.columns)
                    max_du_gpu = torch.maximum(max_du_gpu, du.abs().amax())
                else:
                    st, pls = cut_trellis.pack_code(windows, choice, self.bits)
                    any_chunk_mutated = True
                    bucket.start_state[e0:e1].copy_(st.view(ec, self.rows).to(bucket.start_state.device))
                    for p_idx, pl in enumerate(pls):
                        pl_buf = getattr(bucket, f"plane_{p_idx}")
                        pl_buf[e0:e1].copy_(pl.view(ec, self.rows, -1).to(pl_buf.device))
                    if bucket.flat_z is not None:
                        bucket.flat_z[e0:e1].copy_(new_z.view(ec, self.rows, self.columns).to(bucket.flat_z.device))

                    u_new_target = (u_target * (1.0 - proximal_pull) + new_u_q * proximal_pull) if proximal_pull > 0.0 else u_target
                    new_du = (u_new_target - new_u_q).view(ec, self.rows, self.columns)
                    self._write_delta_u_host(e0, e1, new_du)
                    post_du = new_du
                    max_du_gpu = torch.maximum(max_du_gpu, new_du.abs().amax())

                # Commit stats, clean flags, table digests, and nonzero-residual flags ONLY after writeback succeeds.
                changed_total += int(chunk_changed)
                checked_total += int(eligible_rows * self.columns)
                accepted_rows += int(chunk_acc)
                total_rows += eligible_rows
                nz_flags = (post_du.abs().amax(dim=(1, 2)) > 0.0).cpu().tolist()
                for local_i, a in enumerate(chunk_allow):
                    if a:
                        self.dirty_experts[e0 + local_i] = False
                        self.nonzero_residual_experts[e0 + local_i] = bool(nz_flags[local_i])
                        self.expert_table_hashes[e0 + local_i] = cur_digest
        finally:
            if any_chunk_mutated:
                bucket._code_version = int(getattr(bucket, "_code_version", 0)) + 1
            if owns_prefetcher and local_prefetcher is not None:
                local_prefetcher.drain()

        max_du_val = float(max_du_gpu.item())
        self.max_abs_delta_u = max(self.max_abs_delta_u, max_du_val) if partial_scan else max_du_val
        return {
            "bits": self.bits,
            "changed_codes": changed_total,
            "checked_codes": checked_total,
            "flip_pct": 100.0 * changed_total / max(1, checked_total),
            "accepted_rows": accepted_rows,
            "total_rows": total_rows,
        }


class AsyncHostTrellisOptimizer:
    """Drives 1-way async D2H + background C++/OpenMP CPU AdamW across all local TrellisBuckets."""

    def __init__(
        self,
        entries: list[tuple[TrellisBucket, HostBucketState, float]],
        table_bank: TrellisTableBank,
        *,
        dp_gpu_group: Any = None,
        dp_cpu_group: Any = None,
        is_dp_rank0: bool = True,
        async_cpu_step: bool = True,
    ) -> None:
        self.lib = _load_cpu_adamw_lib()
        self.entries = entries
        self.table_bank = table_bank
        self.dp_gpu_group = dp_gpu_group
        self.dp_cpu_group = dp_cpu_group
        self.is_dp_rank0 = bool(is_dp_rank0)
        self.async_cpu_step = bool(async_cpu_step)
        self._pinned = _PinnedRing(max_slots=2)
        self._worker: threading.Thread | None = None
        self._worker_exc: BaseException | None = None
        self._pending_flat_tables_cpu: dict[int, torch.Tensor] | None = None
        self._deferred_flush_ctx: dict[str, Any] | None = None
        self._flushed_step_sq: float | None = None
        self.last_d2h_seconds: float = 0.0
        self.last_cpu_step_seconds: float = 0.0

    @property
    def active(self) -> bool:
        return any(st.enabled for _, st, _ in self.entries)

    @property
    def needs_pre_backward_wait(self) -> bool:
        """True when any enabled bucket streams grads directly into `host_grad_accum` during backward."""
        return any(st.enabled and not st.grad_accum_is_cuda for _, st, _ in self.entries)

    def state_dict(self) -> dict[str, Any]:
        """Serialize complete host optimizer state for exact interrupt/resume."""
        self.wait_step()
        buckets_sd: list[dict[str, Any]] = []
        for _, st, _ in self.entries:
            d: dict[str, Any] = {
                "precision": st.precision,
                "step_count": int(st.step_count),
                "expert_step_counts": [int(x) for x in st.expert_step_counts],
                "dirty_experts": [bool(x) for x in st.dirty_experts],
                "nonzero_residual_experts": [bool(x) for x in st.nonzero_residual_experts],
                "expert_table_hashes": [h.hex() if h is not None else None for h in st.expert_table_hashes],
                "max_abs_delta_u": float(st.max_abs_delta_u),
                "enabled": bool(st.enabled),
            }
            if st.precision == "int16":
                d["delta_u_i16"] = st.delta_u_i16
                d["m_q"] = st.m_q
                d["m_s"] = st.m_s
                d["sv_q"] = st.sv_q
                d["sv_s"] = st.sv_s
            else:
                d["delta_u_f32"] = st.delta_u_f32
                d["m_f32"] = st.m_f32
                d["v_f32"] = st.v_f32
            buckets_sd.append(d)
        return {"buckets": buckets_sd}

    @torch.no_grad()
    def load_state_dict(self, sd: dict[str, Any]) -> None:
        """Restore complete host optimizer state for exact interrupt/resume."""
        self.wait_step()
        saved = sd["buckets"]
        if len(saved) != len(self.entries):
            raise RuntimeError(f"Offload state mismatch: saved {len(saved)} buckets vs {len(self.entries)}")
        for (_, st, _), d in zip(self.entries, saved):
            if d["precision"] != st.precision:
                raise RuntimeError(f"Offload precision mismatch: saved {d['precision']} vs {st.precision}")
            st.step_count = int(d["step_count"])
            st.max_abs_delta_u = float(d["max_abs_delta_u"])
            st.enabled = bool(d["enabled"])
            st.zero_grad()
            if st.precision == "int16":
                assert st.delta_u_i16 is not None and st.m_q is not None and st.m_s is not None
                assert st.sv_q is not None and st.sv_s is not None
                st.delta_u_i16.copy_(d["delta_u_i16"])
                st.m_q.copy_(d["m_q"])
                st.m_s.copy_(d["m_s"])
                st.sv_q.copy_(d["sv_q"])
                st.sv_s.copy_(d["sv_s"])
                du_ref = st.delta_u_i16
            else:
                assert st.delta_u_f32 is not None and st.m_f32 is not None and st.v_f32 is not None
                st.delta_u_f32.copy_(d["delta_u_f32"])
                st.m_f32.copy_(d["m_f32"])
                st.v_f32.copy_(d["v_f32"])
                du_ref = st.delta_u_f32
            saved_steps = d.get("expert_step_counts")
            if isinstance(saved_steps, list) and len(saved_steps) == st.e_b:
                st.expert_step_counts = [int(x) for x in saved_steps]
            else:
                st.expert_step_counts = [st.step_count] * st.e_b
            saved_nz = d.get("nonzero_residual_experts")
            if isinstance(saved_nz, list) and len(saved_nz) == st.e_b:
                st.nonzero_residual_experts = [bool(x) for x in saved_nz]
            elif st.max_abs_delta_u > 0.0:
                st.nonzero_residual_experts = [bool((du_ref[ei] != 0).any().item()) for ei in range(st.e_b)]
            else:
                st.nonzero_residual_experts = [False] * st.e_b
            saved_dirty = d.get("dirty_experts")
            if isinstance(saved_dirty, list) and len(saved_dirty) == st.e_b:
                st.dirty_experts = [bool(x) for x in saved_dirty]
            else:
                # Legacy checkpoint: conservatively mark every nonzero-residual expert dirty.
                st.dirty_experts = list(st.nonzero_residual_experts)
            saved_hashes = d.get("expert_table_hashes")
            if isinstance(saved_hashes, list) and len(saved_hashes) == st.e_b:
                st.expert_table_hashes = [bytes.fromhex(h) if isinstance(h, str) else None for h in saved_hashes]
            else:
                st.expert_table_hashes = [None] * st.e_b

    def wait_step(self) -> None:
        """Ensure any background CPU AdamW step has finished (must run before next D2H or Viterbi!)."""
        if self._worker is not None:
            self._worker.join()
            self._worker = None
            if self._worker_exc is not None:
                exc = self._worker_exc
                self._worker_exc = None
                raise exc

    @torch.no_grad()
    def begin_deferred_flush(self, inv_scale: float = 1.0) -> None:
        """Open a 3-way pipelined NCCL+D2H+OpenMP flush session fed directly by `TrellisMoEPart.flush_deferred_dw`."""
        import time

        self.wait_step()
        n_omp = int(getattr(self.lib, "_configured_omp_threads", 0) or 0)
        if n_omp > 0:
            _ensure_thread_affinity(n_omp)
            self.lib.cpu_set_num_threads(n_omp)
        dist_on = dist.is_available() and dist.is_initialized()
        dp_gpu_ws = dist.get_world_size(self.dp_gpu_group) if (dist_on and self.dp_gpu_group is not None) else 1
        dp_cpu_ws = dist.get_world_size(self.dp_cpu_group) if (dist_on and self.dp_cpu_group is not None) else 1
        dp_gpu_root = dist.get_global_rank(self.dp_gpu_group, 0) if dp_gpu_ws > 1 else 0
        dp_cpu_root = dist.get_global_rank(self.dp_cpu_group, 0) if dp_cpu_ws > 1 else 0
        gpu_dev: torch.device | None = None
        for bucket, st, _ in self.entries:
            if st.enabled and bucket.scale.device.type == "cuda":
                gpu_dev = bucket.scale.device
                break
        flat_tables_cpu: dict[int, torch.Tensor] = {}
        if self.is_dp_rank0:
            for bucket, st, _ in self.entries:
                if st.enabled and bucket.bits not in flat_tables_cpu:
                    flat_tables_cpu[bucket.bits] = (
                        bucket.active_table(self.table_bank).detach().cpu().float().reshape(-1).contiguous()
                    )
        self._pending_flat_tables_cpu = flat_tables_cpu
        self._flushed_step_sq = None
        self._deferred_flush_ctx = {
            "t0": time.perf_counter(),
            "inv_scale": float(inv_scale),
            "total_sq": 0.0,
            "dp_gpu_ws": dp_gpu_ws,
            "dp_cpu_ws": dp_cpu_ws,
            "dp_gpu_root": dp_gpu_root,
            "dp_cpu_root": dp_cpu_root,
            "gpu_dev": gpu_dev,
            "use_gpu_reduce": dp_gpu_ws > 1 and gpu_dev is not None,
            "flat_tables_cpu": flat_tables_cpu,
            "copy_stream": torch.cuda.Stream(device=gpu_dev) if (gpu_dev is not None and self.is_dp_rank0) else None,
            "pending_d2h": None,
            "slot_bufs": [None, None],
            "slot_evs": [None, None],
            "slot_idx": 0,
            "flushed_ids": set(),
        }

    def _drain_deferred_pending(self, ctx: dict[str, Any]) -> None:
        pend = ctx["pending_d2h"]
        if pend is None:
            return
        ctx["pending_d2h"] = None
        p_bkt, p_st, p_stage, p_ev = pend
        p_ev.synchronize()
        assert p_st.host_grad_accum is not None
        sq_p = self.lib.cpu_bf16_accum_and_sq_norm(
            p_st.host_grad_accum.data_ptr(), p_stage.data_ptr(), p_stage.numel(), 1
        )
        p_st.has_host_grad = True
        inv_scale = ctx["inv_scale"]
        if p_st.max_abs_delta_u <= 0.5:
            ctx["total_sq"] += float(sq_p) * (inv_scale ** 2)
        else:
            ft_map = ctx["flat_tables_cpu"]
            if p_bkt.bits not in ft_map:
                ft_map[p_bkt.bits] = (
                    p_bkt.active_table(self.table_bank).detach().cpu().float().reshape(-1).contiguous()
                )
            ft = ft_map[p_bkt.bits]
            clip_max = float(ft.abs().max().item()) + 0.5
            z_cpu = p_bkt.get_flat_z_slice(0, p_st.e_b).cpu().contiguous()
            if p_st.precision == "fp32":
                assert p_st.delta_u_f32 is not None
                msq = self.lib.cpu_masked_sq_norm_fp32(
                    p_st.host_grad_accum.data_ptr(),
                    p_st.delta_u_f32.data_ptr(),
                    z_cpu.data_ptr(),
                    ft.data_ptr(),
                    p_st.host_grad_accum.numel(),
                    float(inv_scale),
                    float(clip_max),
                )
            else:
                assert p_st.delta_u_i16 is not None
                msq = self.lib.cpu_masked_sq_norm_int16(
                    p_st.host_grad_accum.data_ptr(),
                    p_st.delta_u_i16.data_ptr(),
                    z_cpu.data_ptr(),
                    ft.data_ptr(),
                    p_st.host_grad_accum.numel(),
                    float(inv_scale),
                    float(clip_max),
                    float(DELTA_U_MAX),
                )
            ctx["total_sq"] += float(msq)

    @torch.no_grad()
    def alloc_deferred_stage_buf(self, shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
        """Return ping-pong GPU staging buffer for one bucket's `g_u_lat` (synchronized before reuse!)."""
        ctx = self._deferred_flush_ctx
        assert ctx is not None
        slot = ctx["slot_idx"]
        ctx["slot_idx"] = 1 - slot
        prev_ev = ctx["slot_evs"][slot]
        if prev_ev is not None and device.type == "cuda":
            torch.cuda.current_stream(device).wait_event(prev_ev)
            ctx["slot_evs"][slot] = None
        numel = int(shape[0]) * int(shape[1]) * int(shape[2])
        buf = ctx["slot_bufs"][slot]
        if buf is None or buf.numel() < numel or buf.device != device:
            buf = torch.empty((numel,), dtype=torch.bfloat16, device=device)
            ctx["slot_bufs"][slot] = buf
        ctx["_last_slot"] = slot
        return buf[:numel].view(shape)

    @torch.no_grad()
    def submit_deferred_bucket(self, bucket: TrellisBucket, st: HostBucketState, g_gpu: torch.Tensor) -> None:
        """Reduce one deferred bucket's GPU `g_u_lat` over NCCL and enqueue async pinned D2H."""
        ctx = self._deferred_flush_ctx
        assert ctx is not None
        ctx["flushed_ids"].add(id(st))
        dp_gpu_ws = ctx["dp_gpu_ws"]
        dp_gpu_root = ctx["dp_gpu_root"]
        gpu_dev = ctx["gpu_dev"]
        if g_gpu.is_cuda:
            if dp_gpu_ws > 1:
                dist.reduce(g_gpu, dst=dp_gpu_root, op=dist.ReduceOp.SUM, group=self.dp_gpu_group)
            if not self.is_dp_rank0:
                st.has_grad = False
                return
            assert st.host_grad_accum is not None
            self._drain_deferred_pending(ctx)
            n = g_gpu.numel()
            copy_stream = ctx["copy_stream"]
            if copy_stream is not None:
                stage = self._pinned.get(n, torch.bfloat16)
                ready_ev = torch.cuda.Event()
                ready_ev.record(torch.cuda.current_stream(gpu_dev))
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(ready_ev)
                    stage.copy_(g_gpu.reshape(-1), non_blocking=True)
                    done_ev = torch.cuda.Event()
                    done_ev.record(copy_stream)
                slot = ctx.get("_last_slot", 0)
                ctx["slot_evs"][slot] = done_ev
                st.has_grad = False
                ctx["pending_d2h"] = (bucket, st, stage, done_ev)
                return
            stage = self._pinned.get(n, torch.bfloat16)
            stage.copy_(g_gpu.reshape(-1), non_blocking=False)
            g_cpu = stage
        else:
            # CPU path: participate in CPU DP reduce on ALL ranks before non-owner early return!
            g_cpu = g_gpu.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            dp_cpu_ws = ctx["dp_cpu_ws"]
            if dp_cpu_ws > 1:
                g_f = g_cpu.float()
                dist.reduce(g_f, dst=ctx["dp_cpu_root"], op=dist.ReduceOp.SUM, group=self.dp_cpu_group)
                if not self.is_dp_rank0:
                    st.has_grad = False
                    return
                g_cpu = g_f.to(torch.bfloat16).contiguous()
            elif not self.is_dp_rank0:
                st.has_grad = False
                return
            assert st.host_grad_accum is not None
            n = g_cpu.numel()
        sq = self.lib.cpu_bf16_accum_and_sq_norm(st.host_grad_accum.data_ptr(), g_cpu.data_ptr(), n, 1)
        st.has_grad = False
        st.has_host_grad = True
        inv_scale = ctx["inv_scale"]
        if st.max_abs_delta_u <= 0.5:
            ctx["total_sq"] += float(sq) * (inv_scale ** 2)
        else:
            ft_map = ctx["flat_tables_cpu"]
            if bucket.bits not in ft_map:
                ft_map[bucket.bits] = (
                    bucket.active_table(self.table_bank).detach().cpu().float().reshape(-1).contiguous()
                )
            ft = ft_map[bucket.bits]
            clip_max = float(ft.abs().max().item()) + 0.5
            z_cpu = bucket.get_flat_z_slice(0, st.e_b).cpu().contiguous()
            if st.precision == "fp32":
                assert st.delta_u_f32 is not None
                msq = self.lib.cpu_masked_sq_norm_fp32(
                    st.host_grad_accum.data_ptr(),
                    st.delta_u_f32.data_ptr(),
                    z_cpu.data_ptr(),
                    ft.data_ptr(),
                    n,
                    float(inv_scale),
                    float(clip_max),
                )
            else:
                assert st.delta_u_i16 is not None
                msq = self.lib.cpu_masked_sq_norm_int16(
                    st.host_grad_accum.data_ptr(),
                    st.delta_u_i16.data_ptr(),
                    z_cpu.data_ptr(),
                    ft.data_ptr(),
                    n,
                    float(inv_scale),
                    float(clip_max),
                    float(DELTA_U_MAX),
                )
            ctx["total_sq"] += float(msq)

    @torch.no_grad()
    def finish_deferred_flush(self) -> float:
        """Drain pending D2H, free ping-pong staging buffers, broadcast exact sq norm, and cache result."""
        import time

        ctx = self._deferred_flush_ctx
        assert ctx is not None
        self._deferred_flush_ctx = None
        self._drain_deferred_pending(ctx)
        gpu_dev = ctx["gpu_dev"]
        if gpu_dev is not None:
            cur_s = torch.cuda.current_stream(gpu_dev)
            for ev in ctx["slot_evs"]:
                if ev is not None:
                    cur_s.wait_event(ev)
        ctx["slot_bufs"].clear()
        total_sq = float(ctx["total_sq"])
        if ctx["use_gpu_reduce"] and gpu_dev is not None:
            sq_t = torch.tensor(total_sq, dtype=torch.float64, device=gpu_dev)
            dist.broadcast(sq_t, src=ctx["dp_gpu_root"], group=self.dp_gpu_group)
            total_sq = float(sq_t.item())
        elif ctx["dp_cpu_ws"] > 1:
            sq_t = torch.tensor(total_sq, dtype=torch.float64, device="cpu")
            dist.broadcast(sq_t, src=ctx["dp_cpu_root"], group=self.dp_cpu_group)
            total_sq = float(sq_t.item())
        self.last_d2h_seconds = time.perf_counter() - ctx["t0"]
        self._flushed_step_sq = total_sq
        return total_sq

    @torch.no_grad()
    def flush_gpu_grads_and_compute_sq_norm(self, inv_scale: float = 1.0) -> float:
        """GPU-NCCL DP reduce -> dp_rank==0 1-way D2H into host RAM + exact sq norm broadcast."""
        import time

        if self._flushed_step_sq is not None:
            sq_cached = self._flushed_step_sq
            self._flushed_step_sq = None
            return sq_cached
        self.wait_step()
        n_omp = int(getattr(self.lib, "_configured_omp_threads", 0) or 0)
        if n_omp > 0:
            _ensure_thread_affinity(n_omp)
            self.lib.cpu_set_num_threads(n_omp)
        t0 = time.perf_counter()
        total_sq = 0.0
        dist_on = dist.is_available() and dist.is_initialized()
        dp_gpu_ws = dist.get_world_size(self.dp_gpu_group) if (dist_on and self.dp_gpu_group is not None) else 1
        dp_cpu_ws = dist.get_world_size(self.dp_cpu_group) if (dist_on and self.dp_cpu_group is not None) else 1
        dp_gpu_root = dist.get_global_rank(self.dp_gpu_group, 0) if dp_gpu_ws > 1 else 0
        dp_cpu_root = dist.get_global_rank(self.dp_cpu_group, 0) if dp_cpu_ws > 1 else 0
        gpu_dev: torch.device | None = None
        for bucket, st, _ in self.entries:
            if st.enabled and bucket.scale.device.type == "cuda":
                gpu_dev = bucket.scale.device
                break
        use_gpu_reduce = dp_gpu_ws > 1 and gpu_dev is not None

        flat_tables_cpu: dict[int, torch.Tensor] = {}
        if self.is_dp_rank0:
            # Snapshot ALL active bit tables BEFORE GPU optimizer.step() mutates `table_bank`, so the
            # deferred STE clip mask used for norm calculation and for CPU AdamW update is 100% identical!
            for bucket, st, _ in self.entries:
                if st.enabled and bucket.bits not in flat_tables_cpu:
                    flat_tables_cpu[bucket.bits] = (
                        bucket.active_table(self.table_bank).detach().cpu().float().reshape(-1).contiguous()
                    )
        self._pending_flat_tables_cpu = flat_tables_cpu
        gpu_chunk_buf: torch.Tensor | None = None
        chunk_elems = 64 * 1024 * 1024  # 128 MB BF16 staging chunk when grad_accum_is_cuda=False on CUDA
        copy_stream = torch.cuda.Stream(device=gpu_dev) if (gpu_dev is not None and self.is_dp_rank0) else None
        pending_d2h: tuple[Any, Any, torch.Tensor, torch.cuda.Event] | None = None
        zero_done_evs: list[torch.cuda.Event] = []

        def _drain_pending() -> None:
            nonlocal pending_d2h, total_sq
            if pending_d2h is None:
                return
            p_bkt, p_st, p_stage, p_ev = pending_d2h
            pending_d2h = None
            p_ev.synchronize()
            assert p_st.host_grad_accum is not None
            sq_p = self.lib.cpu_bf16_accum_and_sq_norm(
                p_st.host_grad_accum.data_ptr(), p_stage.data_ptr(), p_stage.numel(), 1
            )
            p_st.has_host_grad = True
            if p_st.max_abs_delta_u <= 0.5:
                total_sq += float(sq_p) * (float(inv_scale) ** 2)
            else:
                b_bits = p_bkt.bits
                if b_bits not in flat_tables_cpu:
                    flat_tables_cpu[b_bits] = (
                        p_bkt.active_table(self.table_bank).detach().cpu().float().reshape(-1).contiguous()
                    )
                ft = flat_tables_cpu[b_bits]
                clip_max = float(ft.abs().max().item()) + 0.5
                z_cpu = p_bkt.get_flat_z_slice(0, p_st.e_b).cpu().contiguous()
                if p_st.precision == "fp32":
                    assert p_st.delta_u_f32 is not None
                    msq = self.lib.cpu_masked_sq_norm_fp32(
                        p_st.host_grad_accum.data_ptr(),
                        p_st.delta_u_f32.data_ptr(),
                        z_cpu.data_ptr(),
                        ft.data_ptr(),
                        p_st.host_grad_accum.numel(),
                        float(inv_scale),
                        float(clip_max),
                    )
                else:
                    assert p_st.delta_u_i16 is not None
                    msq = self.lib.cpu_masked_sq_norm_int16(
                        p_st.host_grad_accum.data_ptr(),
                        p_st.delta_u_i16.data_ptr(),
                        z_cpu.data_ptr(),
                        ft.data_ptr(),
                        p_st.host_grad_accum.numel(),
                        float(inv_scale),
                        float(clip_max),
                        float(DELTA_U_MAX),
                    )
                total_sq += float(msq)

        for bucket, st, _ in self.entries:
            if not st.enabled:
                continue
            if st.grad_accum_is_cuda:
                if dp_gpu_ws > 1:
                    # Fast GPU NCCL reduce directly to `dp_rank == 0` (~1.0s for 22 GB vs 85s over CPU Gloo!).
                    # Overlaps bucket `i`'s NCCL reduce on default stream with bucket `i-1`'s D2H on `copy_stream`!
                    dist.reduce(st.grad_accum, dst=dp_gpu_root, op=dist.ReduceOp.SUM, group=self.dp_gpu_group)
                if not self.is_dp_rank0:
                    st.grad_accum.zero_()
                    st.has_grad = False
                    continue
                if not st.has_grad and dp_gpu_ws <= 1:
                    continue
                assert st.host_grad_accum is not None
                # Wait for previous bucket's pinned D2H slot before reusing the 2-slot pinned ring!
                _drain_pending()
                n = st.grad_accum.numel()
                stage = self._pinned.get(n, torch.bfloat16)
                if copy_stream is not None:
                    ready_ev = torch.cuda.Event()
                    ready_ev.record(torch.cuda.current_stream(gpu_dev))
                    with torch.cuda.stream(copy_stream):
                        copy_stream.wait_event(ready_ev)
                        stage.copy_(st.grad_accum.reshape(-1), non_blocking=True)
                        st.grad_accum.zero_()
                        done_ev = torch.cuda.Event()
                        done_ev.record(copy_stream)
                    # Defer compute-stream wait until after loop so bucket i+1's NCCL reduce overlaps bucket i's D2H!
                    zero_done_evs.append(done_ev)
                    st.has_grad = False
                    pending_d2h = (bucket, st, stage, done_ev)
                    continue
                stage.copy_(st.grad_accum.reshape(-1), non_blocking=False)
                st.grad_accum.zero_()
                st.has_grad = False
                sq = self.lib.cpu_bf16_accum_and_sq_norm(
                    st.host_grad_accum.data_ptr(), stage.data_ptr(), n, 1
                )
                st.has_host_grad = True
            else:
                if st.host_grad_accum is None:
                    continue
                n = st.host_grad_accum.numel()
                if use_gpu_reduce:
                    assert gpu_dev is not None
                    if gpu_chunk_buf is None:
                        gpu_chunk_buf = torch.empty((min(n, chunk_elems),), dtype=torch.bfloat16, device=gpu_dev)
                    flat_h = st.host_grad_accum.reshape(-1)
                    for off in range(0, n, chunk_elems):
                        end = min(n, off + chunk_elems)
                        clen = end - off
                        if gpu_chunk_buf.numel() < clen:
                            gpu_chunk_buf = torch.empty((clen,), dtype=torch.bfloat16, device=gpu_dev)
                        sub_g = gpu_chunk_buf[:clen]
                        sub_g.copy_(flat_h[off:end], non_blocking=False)
                        dist.reduce(sub_g, dst=dp_gpu_root, op=dist.ReduceOp.SUM, group=self.dp_gpu_group)
                        if self.is_dp_rank0:
                            flat_h[off:end].copy_(sub_g, non_blocking=False)
                    if not self.is_dp_rank0:
                        st.host_grad_accum.zero_()
                        st.has_host_grad = False
                        continue
                    sq = self.lib.cpu_bf16_sq_norm(st.host_grad_accum.data_ptr(), n)
                    st.has_host_grad = True
                elif dp_cpu_ws > 1:
                    g_f = st.host_grad_accum.float()
                    dist.reduce(g_f, dst=dp_cpu_root, op=dist.ReduceOp.SUM, group=self.dp_cpu_group)
                    if not self.is_dp_rank0:
                        st.host_grad_accum.zero_()
                        st.has_host_grad = False
                        continue
                    st.host_grad_accum.copy_(g_f.to(torch.bfloat16))
                    sq = self.lib.cpu_bf16_sq_norm(st.host_grad_accum.data_ptr(), n)
                    st.has_host_grad = True
                else:
                    if not st.has_host_grad:
                        continue
                    sq = self.lib.cpu_bf16_sq_norm(st.host_grad_accum.data_ptr(), n)

            if st.max_abs_delta_u <= 0.5:
                total_sq += float(sq) * (float(inv_scale) ** 2)
            else:
                # Exact deferred STE clip mask when any element drifted past 0.5.
                b_bits = bucket.bits
                if b_bits not in flat_tables_cpu:
                    flat_tables_cpu[b_bits] = (
                        bucket.active_table(self.table_bank).detach().cpu().float().reshape(-1).contiguous()
                    )
                ft = flat_tables_cpu[b_bits]
                clip_max = float(ft.abs().max().item()) + 0.5
                z_cpu = bucket.get_flat_z_slice(0, st.e_b).cpu().contiguous()
                if st.precision == "fp32":
                    assert st.delta_u_f32 is not None
                    msq = self.lib.cpu_masked_sq_norm_fp32(
                        st.host_grad_accum.data_ptr(),
                        st.delta_u_f32.data_ptr(),
                        z_cpu.data_ptr(),
                        ft.data_ptr(),
                        st.host_grad_accum.numel(),
                        float(inv_scale),
                        float(clip_max),
                    )
                else:
                    assert st.delta_u_i16 is not None
                    msq = self.lib.cpu_masked_sq_norm_int16(
                        st.host_grad_accum.data_ptr(),
                        st.delta_u_i16.data_ptr(),
                        z_cpu.data_ptr(),
                        ft.data_ptr(),
                        st.host_grad_accum.numel(),
                        float(inv_scale),
                        float(clip_max),
                        float(DELTA_U_MAX),
                    )
                total_sq += float(msq)

        _drain_pending()
        if gpu_dev is not None and zero_done_evs:
            cur_s = torch.cuda.current_stream(gpu_dev)
            for ev in zero_done_evs:
                cur_s.wait_event(ev)
        del gpu_chunk_buf
        # Broadcast exact stage offload squared norm from dp_rank == 0 so all DP replicas share identical clip_coef!
        if use_gpu_reduce and gpu_dev is not None:
            sq_t = torch.tensor(float(total_sq), dtype=torch.float64, device=gpu_dev)
            dist.broadcast(sq_t, src=dp_gpu_root, group=self.dp_gpu_group)
            total_sq = float(sq_t.item())
        elif dp_cpu_ws > 1:
            sq_t = torch.tensor(float(total_sq), dtype=torch.float64, device="cpu")
            dist.broadcast(sq_t, src=dp_cpu_root, group=self.dp_cpu_group)
            total_sq = float(sq_t.item())

        self.last_d2h_seconds = time.perf_counter() - t0
        return total_sq

    def _run_cpu_step_sync(
        self,
        lr_scale: float,
        grad_scale: float,
        flat_tables_cpu: dict[int, torch.Tensor],
        z_slices_cpu: dict[int, torch.Tensor],
        mask_snapshots: dict[int, tuple[list[bool] | None, list[float] | None]] | None = None,
    ) -> None:
        import time

        t0 = time.perf_counter()
        try:
            n_omp = int(getattr(self.lib, "_configured_omp_threads", 0) or 0)
            if n_omp > 0:
                _ensure_thread_affinity(n_omp)
                self.lib.cpu_set_num_threads(n_omp)
            for idx, (bucket, st, base_lr) in enumerate(self.entries):
                if not st.enabled or not st.has_host_grad:
                    continue
                if mask_snapshots is not None and idx in mask_snapshots:
                    mask, lr_scales = mask_snapshots[idx]
                else:
                    mask = st.active_expert_mask
                    lr_scales = st.expert_lr_scales
                if mask is not None and not any(mask):
                    st.has_host_grad = False
                    continue
                # Track per-expert Adam step counts so masked-out experts whose moments remain
                # frozen receive accurate bias correction when reactivated on later steps.
                if len(st.expert_step_counts) != st.e_b:
                    st.expert_step_counts = [st.step_count] * st.e_b
                if mask is None:
                    active_flags = [True] * st.e_b
                else:
                    active_flags = [bool(x) for x in mask]
                eff_rates = [
                    float(lr_scales[ei]) if (lr_scales is not None and ei < len(lr_scales)) else 1.0
                    for ei in range(st.e_b)
                ]
                active_flags = [bool(keep and eff_rates[ei] > 0.0) for ei, keep in enumerate(active_flags)]
                if not any(active_flags):
                    st.has_host_grad = False
                    continue
                if len(st.dirty_experts) != st.e_b:
                    st.dirty_experts = [False] * st.e_b
                if len(st.nonzero_residual_experts) != st.e_b:
                    st.nonzero_residual_experts = [st.max_abs_delta_u > 0.0] * st.e_b
                active_ids: list[int] = []
                active_steps: list[float] = []
                active_inv_bc2: list[float] = []
                for ei, keep in enumerate(active_flags):
                    if keep:
                        st.expert_step_counts[ei] += 1
                        st.dirty_experts[ei] = True
                        sc = st.expert_step_counts[ei]
                        bc1 = 1.0 - (st.beta1 ** sc)
                        bc2 = 1.0 - (st.beta2 ** sc)
                        active_ids.append(ei)
                        active_steps.append(float(base_lr) * float(lr_scale) * float(eff_rates[ei]) / bc1)
                        active_inv_bc2.append(1.0 / math.sqrt(bc2))
                st.step_count = max(st.expert_step_counts) if st.expert_step_counts else st.step_count

                need_mask = 1 if st.max_abs_delta_u > 0.5 else 0
                ft = flat_tables_cpu[bucket.bits]
                clip_max = float(ft.abs().max().item()) + 0.5
                blocks_per_expert = st.rows * (st.columns // st.block_size)
                elems_per_expert = st.rows * st.columns
                z_full = z_slices_cpu[idx] if need_mask else None
                z_ptr = z_full.data_ptr() if z_full is not None else 0

                act_e_t = torch.tensor(active_ids, dtype=torch.int32)
                act_ss_t = torch.tensor(active_steps, dtype=torch.float32)
                act_bc2_t = torch.tensor(active_inv_bc2, dtype=torch.float32)
                nz_t = torch.tensor(
                    [1 if f else 0 for f in st.nonzero_residual_experts], dtype=torch.uint8
                )
                if st.precision == "fp32":
                    assert st.delta_u_f32 is not None and st.m_f32 is not None and st.v_f32 is not None
                    run_max = self.lib.cpu_adamw_step_fp32_per_expert(
                        st.delta_u_f32.data_ptr(),
                        st.m_f32.data_ptr(),
                        st.v_f32.data_ptr(),
                        st.host_grad_accum.data_ptr(),
                        z_ptr,
                        ft.data_ptr(),
                        act_e_t.data_ptr(),
                        act_ss_t.data_ptr(),
                        act_bc2_t.data_ptr(),
                        nz_t.data_ptr(),
                        len(active_ids),
                        int(elems_per_expert),
                        float(st.beta1),
                        float(st.beta2),
                        float(st.eps),
                        float(grad_scale),
                        float(clip_max),
                        float(DELTA_U_MAX),
                        need_mask,
                    )
                else:
                    assert (
                        st.delta_u_i16 is not None
                        and st.m_q is not None
                        and st.m_s is not None
                        and st.sv_q is not None
                        and st.sv_s is not None
                    )
                    run_max = self.lib.cpu_adamw_step_int16_per_expert(
                        st.delta_u_i16.data_ptr(),
                        st.m_q.data_ptr(),
                        st.m_s.data_ptr(),
                        st.sv_q.data_ptr(),
                        st.sv_s.data_ptr(),
                        st.host_grad_accum.data_ptr(),
                        z_ptr,
                        ft.data_ptr(),
                        act_e_t.data_ptr(),
                        act_ss_t.data_ptr(),
                        act_bc2_t.data_ptr(),
                        nz_t.data_ptr(),
                        len(active_ids),
                        int(blocks_per_expert),
                        int(st.block_size),
                        float(st.beta1),
                        float(st.beta2),
                        float(st.eps),
                        float(grad_scale),
                        float(clip_max),
                        float(DELTA_U_MAX),
                        need_mask,
                    )
                st.nonzero_residual_experts = [bool(v) for v in nz_t.tolist()]
                new_max = max(float(run_max), st.max_abs_delta_u if (not all(active_flags)) else 0.0)
                st.max_abs_delta_u = float(new_max)
                st.has_host_grad = False
        except BaseException as exc:
            self._worker_exc = exc
        finally:
            self.last_cpu_step_seconds = time.perf_counter() - t0

    @torch.no_grad()
    def launch_step_async(self, *, lr_scale: float, grad_scale: float) -> None:
        """Launch OpenMP CPU AdamW asynchronously on dp_rank == 0 so GPUs start step t+1 immediately!"""
        self.wait_step()
        if not self.is_dp_rank0:
            self._pending_flat_tables_cpu = None
            return
        # Reuse the exact pre-step LUT snapshot captured in `flush_gpu_grads_and_compute_sq_norm`
        # so the deferred STE clip mask matches the norm computation 100% identically!
        flat_tables_cpu: dict[int, torch.Tensor] = (
            self._pending_flat_tables_cpu if self._pending_flat_tables_cpu is not None else {}
        )
        self._pending_flat_tables_cpu = None
        z_slices_cpu: dict[int, torch.Tensor] = {}
        # Snapshot per-bucket expert masks & LR scales before returning so callers can safely
        # clear masks on the main thread while the async CPU AdamW worker runs in parallel.
        mask_snapshots: dict[int, tuple[list[bool] | None, list[float] | None]] = {}
        for idx, (bucket, st, _) in enumerate(self.entries):
            if not st.enabled or not st.has_host_grad:
                continue
            mask_snapshots[idx] = (
                list(st.active_expert_mask) if st.active_expert_mask is not None else None,
                list(st.expert_lr_scales) if st.expert_lr_scales is not None else None,
            )
            if bucket.bits not in flat_tables_cpu:
                flat_tables_cpu[bucket.bits] = (
                    bucket.active_table(self.table_bank).detach().cpu().float().reshape(-1).contiguous()
                )
            if st.max_abs_delta_u > 0.5:
                z_slices_cpu[idx] = bucket.get_flat_z_slice(0, st.e_b).cpu().contiguous()

        if self.async_cpu_step:
            self._worker = threading.Thread(
                target=self._run_cpu_step_sync,
                args=(lr_scale, grad_scale, flat_tables_cpu, z_slices_cpu, mask_snapshots),
                daemon=True,
            )
            self._worker.start()
        else:
            self._run_cpu_step_sync(lr_scale, grad_scale, flat_tables_cpu, z_slices_cpu, mask_snapshots)
            if self._worker_exc is not None:
                exc = self._worker_exc
                self._worker_exc = None
                raise exc

    def step_counts(self) -> list[int]:
        self.wait_step()
        return [st.step_count for _, st, _ in self.entries]

    def set_step_counts(self, counts: list[int]) -> None:
        self.wait_step()
        for (_, st, _), c in zip(self.entries, counts):
            st.step_count = int(c)

    @torch.no_grad()
    def zero_grad(self) -> None:
        self.wait_step()
        for _, st, _ in self.entries:
            st.zero_grad()

    @torch.no_grad()
    def freeze_all(self, *, drop_state: bool = False) -> int:
        self.wait_step()
        cnt = 0
        for bucket, st, _ in self.entries:
            st.enabled = False
            st.zero_grad()
            if drop_state:
                bucket.offload_state = None
            cnt += 1
        if drop_state:
            self.entries.clear()
            self._pinned._bufs.clear()
            self._pending_flat_tables_cpu = None
        return cnt

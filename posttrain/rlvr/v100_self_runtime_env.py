# SPDX-License-Identifier: FSL-1.1-ALv2
"""V100 Self-Runtime RSIE environment for Inkling-2-Mini Box-12 (NVIDIA Tesla V100 sm_70).

Teaches Inkling-2-Mini to write and optimize fast Box-12 inference kernels for
itself on Tesla V100 (sm_70, 900 GB/s HBM2, FP16 Tensor Cores + FP32 accumulate,
strictly NO BF16 MMA, TF32, ldmatrix, or sm_80+ PTX).

Production alignment (ported directly from sglang-trellis Box-12 kernels):
- `v100_b5c_gemv_fp16`: Exact Wave32 swizzled 5-bit dense GEMV (`box12_gemm.cuh`:
  `swizzle_b5c_wave32_impl` + `dot32_b5_unpack_once`, layout `[rows_pad/32, cols/32, 5, 32]`
  uint32 words and `[rows_pad/32, cols/32, 32]` FP16 scales).
- `v100_trellis_lut_moe_fp16`: Exact Box-12 Trellis 2/3/4-bit decoder (`box12_gemm.cuh`:
  per-row 8-bit starting states `starts[row]`, single-bit transition plane `p0` with 9-bit
  sliding window, selector-indexed FP16 LUT of size `512 << (bits - 1)`, Wave32 packed words
  `[rows_pad/32, cols/32, bits, 32]`, fused with Box-12 softcapped SwiGLU `gate_cap=4, up_cap=25`).
- `v100_tq_k4v3_decode_fp16`: Exact `glob8_k4_v3_pk8` single-head slice of GQA-3 decode
  (`box12_glue_attn.cuh`: canonical Lloyd-Max K4/V3 centers, separated `k_pages` `[pages,
  page_size, 32]` uint32 + `v_pages` `[pages, page_size]` packed `k_rms_f16 | (v_rms_f16 << 16)`,
  exact FP16 rotated prefix cache for `t < 8`, strided 128-pt warp FWHT + `__shfl_sync` decode).
- `v100_depth_mix_sconv_fp16`: Exact Box-12 DepthMix + causal ShortConv4 (`box12_glue_attn.cuh`:
  RMS-normalized source/query attention over `S <= 6` sources, causal 4-tap depthwise conv
  `h0*w0 + h1*w1 + h2*w2 + xc*w3` with explicit 3-step history, NO bias, exact `(conv + xc) / sqrt(5)`
  scaling with FP16 quantization parity, plus residual skip).

Security and grading contract:
- Fail-closed static `sm_70` gate on BOTH raw comment-stripped source AND sandbox-preprocessed
  source (`g++ -E` / `nvcc -E`), rejecting BF16 types/conversions, TF32 MMA, `ldmatrix`,
  `cp.async`, `mbarrier.*`, `wgmma`, `tcgen05`, and forbidden host calls.
- CPU-emulated execution and compilation run inside fail-closed `RootlessBwrapSandbox`
  (GPUs hidden, network isolated). Explicit `backend="cuda"` uses a dedicated GPU-visible
  `V100CudaBwrapSandbox` (still network/user/pid/ipc/uts-isolated, binding only the target GPU
  and CUDA toolkit) and validates Volta `sm_70` `nvcc` + device/driver capability, failing closed
  with `SandboxInfrastructureError` if unavailable (never silently falling back to CPU).
- Host reads candidate `out.bin` with `O_RDONLY | O_NOFOLLOW | O_NONBLOCK`, verifying regular
  file (`S_ISREG`) and exact expected byte size `<= max_bytes`.
- Out-of-process trusted NumPy FP32 oracles + fresh random canaries + warmed in-process kernel
  timing in alternating `AB/BA` pairs with speed bonus gated strictly above measured `A/A` noise.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import statistics
import struct
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox

from .common import (
    ControlCase,
    GradeOutcome,
    SandboxInfrastructureError,
    TaskSpec,
    extract_code_block,
    verify_controls,
)

# --- Provenance constants: Inkling-2-Mini Box-12 & NVIDIA Tesla V100 (sm_70) ---
_DOMAIN = "v100_self_runtime"
V100_ARCH = "sm_70"
V100_HBM2_GBS = 900.0
V100_WARP_SIZE = 32

BOX12_HIDDEN_SIZE = 2304
BOX12_MOE_INTERMEDIATE = 1152
BOX12_NUM_Q_HEADS = 24
BOX12_NUM_KV_HEADS = 8
BOX12_HEAD_DIM = 128
BOX12_TQ_PREFIX_EXACT = 8
BOX12_TQ_BYTES_PER_HEAD_TOK = 132  # 32 * 4B packed K4V3 + 4B packed (k_rms_f16 | v_rms_f16<<16)
BOX12_B5C_GROUP_SIZE = 32
BOX12_TRELLIS_STATES = 256
BOX12_TRELLIS_TRANSITIONS = 512  # 256 old states * 2 single-bit transitions
BOX12_GATE_CAP = 4.0
BOX12_UP_CAP = 25.0
BOX12_SCONV_K = 4
BOX12_SCONV_INV_SQRT5 = 0.4472135954999579  # 1 / sqrt(5), box12_glue_attn.cuh:482
BOX12_DEPTH_MIX_STATES = 6
BOX12_DEPTH_MIX_EPS = 1e-6

# Canonical odd-symmetric Lloyd-Max constants (box12_glue_attn.cuh:9-28).
BOX12_TQ_K4_CENTERS = np.array(
    [
        -2.732589654,
        -2.069017320,
        -1.618046481,
        -1.256231287,
        -0.942340534,
        -0.656759179,
        -0.388048337,
        -0.128395043,
        0.128395043,
        0.388048337,
        0.656759179,
        0.942340534,
        1.256231287,
        1.618046481,
        2.069017320,
        2.732589654,
    ],
    dtype=np.float32,
)
BOX12_TQ_V3_CENTERS = np.array(
    [
        -2.151945705,
        -1.343909279,
        -0.756005281,
        -0.245094179,
        0.245094179,
        0.756005281,
        1.343909279,
        2.151945705,
    ],
    dtype=np.float32,
)

MAX_SUBMISSION_BYTES = 65536
MAX_OUTPUT_BYTES = 16 * 1024 * 1024  # 16 MiB hard cap on out.bin reads from sandbox
TIMING_PAIRS = 4  # Two full AB/BA alternating cycles.
AA_PAIRS = 4  # Reference vs reference noise floor cycles.
CPU_WARMUP_ITERS = 2
CPU_BENCH_ITERS = 8
CUDA_WARMUP_ITERS = 8
CUDA_BENCH_ITERS = 32
NOISE_FLOOR_MIN_MARGIN = 0.03  # 3% minimum speedup margin above 1.0 before awarding speed bonus.
NOISE_FLOOR_K = 3.0  # Require speedup > 1.0 + max(3%, 3 * aa_noise_floor).
COMPILE_TIMEOUT_S = 45.0
RUN_TIMEOUT_S = 15.0
OUTPUT_MAGIC = b"V100OK01"
_CANDIDATE_BEGIN_MARKER = "V100_CANDIDATE_PREPROC_BEGIN_MARKER"

# Static sm_70 compatibility checks applied to BOTH comment-stripped source AND
# sandbox-preprocessed source (so macro-constructed BF16/PTX tokens cannot evade).
_FORBIDDEN_SM70_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("cuda_bf16_header", re.compile(r"#\s*include\s*[<\"][^>\"]*bf16[^>\"]*[>\"]", re.I)),
    ("nv_bfloat16_type", re.compile(r"\b(?:__nv_bfloat162?|nv_bfloat162?|bfloat16_t|bfloat16)\b", re.I)),
    (
        "bf16_intrinsic_or_cvt",
        re.compile(
            r"\b(?:__[a-z0-9_]*bfloat16[a-z0-9_]*|__float2bfloat16(?:_rn|_rz|_rd|_ru)?|"
            r"__bfloat162float|__float22bfloat162_rn|__bfloat1622float2|__halves2bfloat162)\b"
            r"|\bcvt(?:\.[a-z0-9_]+)*\.bf16\b",
            re.I,
        ),
    ),
    ("bf16_ptx_mma", re.compile(r"\b(?:mma|wmma)\b[^\n;]*\bbf16\b", re.I)),
    (
        "tf32_mma_or_wmma",
        re.compile(
            r"\b(?:mma|wmma)\b[^\n;]*\btf32\b|wmma::precision::tf32|\b__float_to_tf32\b|\bcvt\.rna\.tf32\b",
            re.I,
        ),
    ),
    ("sm75_ldmatrix", re.compile(r"\bldmatrix\b", re.I)),
    ("sm80_cp_async", re.compile(r"\bcp\.async\b", re.I)),
    ("sm80_mbarrier", re.compile(r"\bmbarrier(?:\.[a-z0-9_]+)+\b", re.I)),
    ("sm80_redux_or_stmatrix", re.compile(r"\b(?:redux\.sync|stmatrix)\b", re.I)),
    ("sm90_wgmma_or_tma", re.compile(r"\b(?:wgmma|tcgen05|cp\.async\.bulk)\b", re.I)),
    ("arch_pragma_override", re.compile(r"__CUDA_ARCH__\s*(?:>=|>)\s*(?:750|800|860|890|900|1000|1200)")),
)

_FORBIDDEN_HOST_IO_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("forbidden_system_call", re.compile(r"\b(?:system|popen|fork|execv|execve|dlopen|symlink|mkfifo)\s*\(")),
    ("forged_output_magic", re.compile(r"V100OK01")),
)

_COMMENT_OR_STRING_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)


def strip_cpp_comments(source: str) -> str:
    """Remove // and /* ... */ comments while preserving string/char literals verbatim."""

    def _replace(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok.startswith(("//", "/*")):
            newlines = tok.count("\n")
            return "\n" * newlines if newlines else " "
        return tok

    return _COMMENT_OR_STRING_RE.sub(_replace, source)


def check_sm70_static(source: str) -> tuple[bool, str]:
    """Fail-closed static validator rejecting BF16 / TF32 / ldmatrix / sm_80+ PTX / forbidden calls."""
    if not isinstance(source, str) or not source.strip():
        return False, "Empty submission"
    if len(source.encode("utf-8", errors="ignore")) > MAX_SUBMISSION_BYTES:
        return False, f"Submission exceeds {MAX_SUBMISSION_BYTES} bytes"
    cleaned = strip_cpp_comments(source)
    for label, pattern in _FORBIDDEN_SM70_PATTERNS:
        if pattern.search(cleaned):
            return False, f"sm_70 violation ({label}): Tesla V100 does not support BF16/TF32 MMA, ldmatrix, or sm_80+ PTX"
    for label, pattern in _FORBIDDEN_HOST_IO_PATTERNS:
        if pattern.search(cleaned):
            return False, f"Forbidden construct detected ({label})"
    return True, ""


# ---------------------------------------------------------------------------
# Dedicated GPU-Visible Isolated Sandbox for Explicit `backend="cuda"`
# ---------------------------------------------------------------------------
class V100CudaBwrapSandbox(RootlessBwrapSandbox):
    """Isolated bwrap sandbox exposing ONLY the selected Volta CUDA device & toolkit.

    `RootlessBwrapSandbox` stays strictly GPU-hidden for CPU-emulated compilation and
    execution. When `backend="cuda"` is explicitly requested, this subclass keeps full
    network/user/pid/ipc/uts isolation, `--cap-drop ALL`, `--clearenv`, and minimal `/etc`
    while binding read-only CUDA toolkit paths and ONLY the selected `/dev/nvidia*` device
    nodes plus `CUDA_VISIBLE_DEVICES`.
    """

    def __init__(
        self,
        *,
        cuda_visible_devices: str | None = None,
        cuda_toolkit_dir: str | None = None,
        mem_limit_mb: int = 8192,
        tasks_max: int = 128,
        fsize_bytes: int = 64 * 1024 * 1024,
        base_tmp_dir: str | None = None,
    ) -> None:
        raw_dev = cuda_visible_devices if cuda_visible_devices is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        self.cuda_visible_devices = raw_dev.strip()
        if not self.cuda_visible_devices:
            raise SandboxInfrastructureError("CUDA backend requested but CUDA_VISIBLE_DEVICES is empty")
        if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", self.cuda_visible_devices):
            raise SandboxInfrastructureError(
                f"CUDA backend requires numeric CUDA_VISIBLE_DEVICES indices, got {self.cuda_visible_devices!r}"
            )
        self.cuda_toolkit_dir = cuda_toolkit_dir or os.environ.get("CUDA_HOME") or "/usr/local/cuda"
        self._gpu_dev_nodes = self._discover_gpu_dev_nodes(self.cuda_visible_devices)
        super().__init__(
            mem_limit_mb=mem_limit_mb,
            tasks_max=tasks_max,
            fsize_bytes=fsize_bytes,
            base_tmp_dir=base_tmp_dir,
        )

    @staticmethod
    def _discover_gpu_dev_nodes(cuda_visible_devices: str) -> tuple[str, ...]:
        required = ["/dev/nvidiactl", "/dev/nvidia-uvm"]
        optional = ["/dev/nvidia-uvm-tools", "/dev/nvidia-modeset"]
        for idx in cuda_visible_devices.split(","):
            required.append(f"/dev/nvidia{idx}")
        missing = [p for p in required if not os.path.exists(p)]
        if missing:
            raise SandboxInfrastructureError(
                f"CUDA backend requested but required NVIDIA device nodes are missing: {missing}"
            )
        nodes = list(required)
        for p in optional:
            if os.path.exists(p):
                nodes.append(p)
        return tuple(nodes)

    def _build_argv(self, workdir: str, inner_argv: Iterable[str]) -> list[str]:
        cmd = super()._build_argv(workdir, inner_argv)
        # Replace cleared CUDA_VISIBLE_DEVICES and add toolkit PATH + GPU device binds before `--`.
        sep_idx = cmd.index("--")
        # Remove the `--setenv CUDA_VISIBLE_DEVICES ""` pair inherited from RootlessBwrapSandbox.
        cleaned: list[str] = []
        i = 0
        while i < sep_idx:
            if i + 2 < sep_idx and cmd[i] == "--setenv" and cmd[i + 1] == "CUDA_VISIBLE_DEVICES":
                i += 3
                continue
            if i + 2 < sep_idx and cmd[i] == "--setenv" and cmd[i + 1] == "PATH":
                cuda_bin = f"{self.cuda_toolkit_dir}/bin"
                cleaned.extend(["--setenv", "PATH", f"{cuda_bin}:{cmd[i + 2]}"])
                i += 3
                continue
            cleaned.append(cmd[i])
            i += 1
        extra: list[str] = ["--setenv", "CUDA_VISIBLE_DEVICES", self.cuda_visible_devices]
        if os.path.isdir(self.cuda_toolkit_dir):
            extra.extend(["--ro-bind", self.cuda_toolkit_dir, self.cuda_toolkit_dir])
            cuda_lib64 = os.path.join(self.cuda_toolkit_dir, "lib64")
            if os.path.isdir(cuda_lib64):
                extra.extend(["--setenv", "LD_LIBRARY_PATH", cuda_lib64])
        for dev in self._gpu_dev_nodes:
            extra.extend(["--dev-bind", dev, dev])
        return cleaned + extra + cmd[sep_idx:]


def validate_cuda_sm70_environment(sandbox: RootlessBwrapSandbox) -> dict[str, Any]:
    """Fail-closed probe confirming nvcc Volta sm_70 support, cuobjdump, and live CUDA device."""
    with sandbox.open_session() as sess:
        nvcc_probe = sandbox._exec_in_bwrap(
            sess.workdir,
            ("nvcc", "--version"),
            b"",
            timeout=10.0,
            fsize_bytes=sandbox.fsize_bytes,
        )
        if nvcc_probe.error or nvcc_probe.returncode != 0:
            raise SandboxInfrastructureError(
                f"CUDA backend requires nvcc inside isolated sandbox: {nvcc_probe.error or nvcc_probe.stderr}"
            )
        ver_match = re.search(r"release\s+(\d+)\.(\d+)", nvcc_probe.stdout)
        if not ver_match:
            raise SandboxInfrastructureError(f"Unable to parse nvcc toolkit version: {nvcc_probe.stdout[:200]!r}")
        cuda_major, cuda_minor = int(ver_match.group(1)), int(ver_match.group(2))
        if cuda_major >= 13:
            raise SandboxInfrastructureError(
                f"CUDA {cuda_major}.{cuda_minor} drops Volta sm_70 support; CUDA 12.x toolkit required"
            )
        cuobj = sandbox._exec_in_bwrap(
            sess.workdir,
            ("cuobjdump", "--version"),
            b"",
            timeout=10.0,
            fsize_bytes=sandbox.fsize_bytes,
        )
        if cuobj.error or cuobj.returncode != 0:
            raise SandboxInfrastructureError("CUDA backend requires cuobjdump inside isolated sandbox")

        # Compile and execute a minimal sm_70 device capability probe to verify toolkit + driver + GPU.
        probe_cu = r"""
#include <cuda_runtime.h>
#include <cstdio>
__global__ void v100_probe_kernel(int* out) { *out = 70; }
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 2;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 3;
    int* d = nullptr;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return 4;
    v100_probe_kernel<<<1, 1>>>(d);
    if (cudaDeviceSynchronize() != cudaSuccess) return 5;
    int h = 0;
    if (cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess || h != 70) return 6;
    cudaFree(d);
    std::printf("%d.%d|%s\n", prop.major, prop.minor, prop.name);
    return 0;
}
"""
        sess.write_file("sm70_probe.cu", probe_cu)
        comp = sandbox._exec_in_bwrap(
            sess.workdir,
            ("nvcc", "-std=c++17", f"-arch={V100_ARCH}", "sm70_probe.cu", "-o", "sm70_probe"),
            b"",
            timeout=COMPILE_TIMEOUT_S,
            fsize_bytes=sandbox.fsize_bytes,
        )
        if comp.error or comp.returncode != 0:
            raise SandboxInfrastructureError(
                f"nvcc failed to compile sm_70 probe: {(comp.stderr or comp.stdout or comp.error)[-400:]}"
            )
        run = sandbox._exec_in_bwrap(
            sess.workdir,
            ("./sm70_probe",),
            b"",
            timeout=10.0,
            fsize_bytes=sandbox.fsize_bytes,
        )
        if run.error or run.returncode != 0:
            raise SandboxInfrastructureError(
                f"sm_70 CUDA device/driver probe failed (rc={run.returncode}): {run.stderr or run.error}"
            )
        line = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else ""
        cc_str, _, dev_name = line.partition("|")
        return {
            "cuda_toolkit": f"{cuda_major}.{cuda_minor}",
            "device_cc": cc_str,
            "device_name": dev_name,
        }


# ---------------------------------------------------------------------------
# Trusted sm_70 CUDA + CPU-emulated FP16 / Warp-Shuffle Shim Header
# ---------------------------------------------------------------------------
_SM70_SHIM_HPP = r"""
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>

#if defined(__CUDACC__) && !defined(V100_CPU_EMULATE)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define V100_CUDA_MODE 1
#define V100_HD __host__ __device__ __forceinline__
#define V100_DEV __device__ __forceinline__

V100_DEV uint32_t v100_ubfe_u32(uint32_t val, uint32_t pos, uint32_t len) {
    return (val >> pos) & ((1u << len) - 1u);
}

#else
#define V100_CUDA_MODE 0
#define V100_HD inline
#define V100_DEV inline
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif

// Exact IEEE-754 binary16 (round-to-nearest-even) matching V100 __float2half / __half2float.
struct alignas(2) v100_half {
    uint16_t bits;
    v100_half() : bits(0) {}
    explicit v100_half(uint16_t raw) : bits(raw) {}
};
using half = v100_half;
using __half = v100_half;

inline uint16_t v100_f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        int shift = 14 - new_exp;
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = mant & (round_bit - 1u);
        uint32_t res = mant >> shift;
        if ((mant & round_bit) && (sticky || (res & 1u))) res++;
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t round_bit = 0x1000u;
    uint32_t sticky = mant & 0x0FFFu;
    uint32_t res = (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13);
    if ((mant & round_bit) && (sticky || (res & 1u))) res++;
    return static_cast<uint16_t>(sign | res);
}

inline float v100_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline half __float2half(float f) { return half(v100_f32_to_f16_bits(f)); }
inline float __half2float(half h) { return v100_f16_bits_to_f32(h.bits); }
inline half __ushort_as_half(uint16_t u) { return half(u); }
inline uint16_t __half_as_ushort(half h) { return h.bits; }
inline half __hadd(half a, half b) { return __float2half(__half2float(a) + __half2float(b)); }
inline half __hmul(half a, half b) { return __float2half(__half2float(a) * __half2float(b)); }
inline half __hfma(half a, half b, half c) {
    return __float2half(__half2float(a) * __half2float(b) + __half2float(c));
}
inline uint32_t v100_ubfe_u32(uint32_t val, uint32_t pos, uint32_t len) {
    return (val >> pos) & ((1u << len) - 1u);
}

// 32-lane warp-level shuffle emulator matching sm_70 __shfl_*_sync semantics.
struct V100WarpBuf {
    float lanes[32];
    inline float shfl_sync(unsigned /*mask*/, int src_lane) const {
        return lanes[src_lane & 31];
    }
    inline float shfl_xor_sync(unsigned /*mask*/, int lane, int lane_mask) const {
        return lanes[(lane ^ lane_mask) & 31];
    }
    inline float shfl_down_sync(unsigned /*mask*/, int lane, unsigned delta) const {
        int dst = lane + static_cast<int>(delta);
        return lanes[dst < 32 ? dst : lane];
    }
};

struct V100WarpBufU32 {
    uint32_t lanes[32];
    inline uint32_t shfl_sync(unsigned /*mask*/, int src_lane) const {
        return lanes[src_lane & 31];
    }
};
#endif
"""


# ---------------------------------------------------------------------------
# Trusted Host NumPy FP32 Reference Oracles & Production Wave32 Swizzlers
# ---------------------------------------------------------------------------
def _fwht_128_norm(x: np.ndarray) -> np.ndarray:
    """Exact normalized 128-point Walsh-Hadamard transform (involutory: H @ H = I)."""
    v = np.array(x, dtype=np.float64, copy=True)
    n = v.shape[-1]
    assert n == BOX12_HEAD_DIM
    step = 1
    while step < n:
        v = v.reshape(-1, n // (2 * step), 2, step)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        v = v.reshape(-1, n)
        step <<= 1
    v *= 1.0 / math.sqrt(n)
    return v.reshape(x.shape).astype(np.float32)


def _swizzle_b5c_wave32(numbers_i8: np.ndarray, scales_f16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact port of `swizzle_b5c_wave32_impl` (`box12_gemm.cuh:13-56`).

    Args:
        numbers_i8: [rows, cols] int8 in [-16, 15], cols % 32 == 0.
        scales_f16: [rows, cols // 32] float16.

    Returns:
        out_words: [rows_pad // 32, cols // 32, 5, 32] uint32.
        out_scales: [rows_pad // 32, cols // 32, 32] float16.
    """
    rows, cols = numbers_i8.shape
    assert cols % 32 == 0
    rows_pad = (rows + 31) & ~31
    rg_count = rows_pad // 32
    col_chunks = cols // 32
    out_words = np.zeros((rg_count, col_chunks, 5, 32), dtype=np.uint32)
    out_scales = np.zeros((rg_count, col_chunks, 32), dtype=np.float16)

    u5 = np.zeros((rows_pad, cols), dtype=np.uint32)
    u5[:rows, :] = (numbers_i8.astype(np.int32) + 16).astype(np.uint32) & 31
    u5_blk = u5.reshape(rg_count, 32, col_chunks, 32).transpose(0, 2, 1, 3)  # [rg, cc, lane, 32]

    sc_pad = np.zeros((rows_pad, col_chunks), dtype=np.float16)
    sc_pad[:rows, :] = scales_f16
    out_scales[:, :, :] = sc_pad.reshape(rg_count, 32, col_chunks).transpose(0, 2, 1)

    for j in range(32):
        bitpos = 5 * j
        wi = bitpos >> 5
        bo = bitpos & 31
        vals = u5_blk[:, :, :, j]
        out_words[:, :, wi, :] |= (vals << np.uint32(bo))
        if bo + 5 > 32:
            out_words[:, :, wi + 1, :] |= (vals >> np.uint32(32 - bo))
    return out_words, out_scales


def _swizzle_trellis_wave32(planes_bits: np.ndarray, bits: int) -> np.ndarray:
    """Exact port of `swizzle_trellis_packed_impl` (`box12_gemm.cuh:58-138`) for 1 expert.

    Args:
        planes_bits: [bits, rows, cols] uint8 values in {0, 1}, cols % 32 == 0.
            plane 0 is the single-bit trellis transition bit; planes 1..bits-1 form the
            (bits-1)-bit LUT selector `ch = p1 | (p2<<1) | (p3<<2)`.
        bits: 2, 3, or 4.

    Returns:
        out_words: [rows_pad // 32, cols // 32, bits, 32] uint32.
    """
    assert bits in (2, 3, 4)
    p_cnt, rows, cols = planes_bits.shape
    assert p_cnt == bits and cols % 32 == 0
    rows_pad = (rows + 31) & ~31
    rg_count = rows_pad // 32
    col_chunks = cols // 32

    padded = np.zeros((bits, rows_pad, cols), dtype=np.uint32)
    padded[:, :rows, :] = planes_bits.astype(np.uint32) & 1
    # Pack each 32-column chunk MSB-first into a uint32 (bit 31 = col 0 .. bit 0 = col 31),
    # matching big-endian byte loading in box12_gemm.cuh:84-85.
    chunks = padded.reshape(bits, rg_count, 32, col_chunks, 32).transpose(0, 1, 3, 2, 4)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    pl = np.bitwise_or.reduce(chunks << shifts, axis=-1)  # [bits, rg, cc, lane] uint32

    out_words = np.zeros((rg_count, col_chunks, bits, 32), dtype=np.uint32)
    out_words[:, :, 0, :] = pl[0]
    if bits == 2:
        out_words[:, :, 1, :] = pl[1]
    elif bits == 3:
        c0 = np.zeros((rg_count, col_chunks, 32), dtype=np.uint32)
        c1 = np.zeros((rg_count, col_chunks, 32), dtype=np.uint32)
        for j in range(16):
            s = np.uint32(31 - j)
            ch = ((pl[1] >> s) & 1) | (((pl[2] >> s) & 1) << 1)
            c0 |= ch << np.uint32(2 * j)
        for j in range(16):
            s = np.uint32(15 - j)
            ch = ((pl[1] >> s) & 1) | (((pl[2] >> s) & 1) << 1)
            c1 |= ch << np.uint32(2 * j)
        out_words[:, :, 1, :] = c0
        out_words[:, :, 2, :] = c1
    elif bits == 4:
        ch = []
        for j in range(32):
            s = np.uint32(31 - j)
            ch.append(((pl[1] >> s) & 1) | (((pl[2] >> s) & 1) << 1) | (((pl[3] >> s) & 1) << 2))
        c0 = np.zeros((rg_count, col_chunks, 32), dtype=np.uint32)
        c1 = np.zeros((rg_count, col_chunks, 32), dtype=np.uint32)
        c2 = np.zeros((rg_count, col_chunks, 32), dtype=np.uint32)
        for k in range(10):
            c0 |= ch[k] << np.uint32(3 * k)
            c1 |= ch[10 + k] << np.uint32(3 * k)
            c2 |= ch[20 + k] << np.uint32(3 * k)
        c0 |= (ch[30] & 3) << np.uint32(30)
        c1 |= ((ch[30] >> 2) & 1) << np.uint32(30) | ((ch[31] & 1) << np.uint32(31))
        c2 |= ((ch[31] >> 1) & 3) << np.uint32(30)
        out_words[:, :, 1, :] = c0
        out_words[:, :, 2, :] = c1
        out_words[:, :, 3, :] = c2
    return out_words


def _pack_tq_k4v3_pages(
    k_codes: np.ndarray,
    v_codes: np.ndarray,
    k_rms: np.ndarray,
    v_rms: np.ndarray,
    page_table: np.ndarray,
    page_size: int,
    num_phys_pages: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack [seq_len, 128] K4/V3 codes + packed FP16 scales into separated `k_pages` and `v_pages`.

    Matches `tq_store_kv_paged_wave32_kernel` (`box12_glue_attn.cuh:1158-1192`):
    - `k_pages`: `[num_phys_pages, page_size, 32]` uint32; word `l` stores dims `4*l..4*l+3`
      with 4-bit K codes in bits `0..15` and 3-bit V codes in bits `16..27`.
    - `v_pages`: `[num_phys_pages, page_size]` uint32; `k_rms_f16 | (v_rms_f16 << 16)`.
    """
    seq_len = k_codes.shape[0]
    assert num_phys_pages > int(page_table.max())
    k_pages = np.zeros((num_phys_pages, page_size, 32), dtype=np.uint32)
    v_pages = np.zeros((num_phys_pages, page_size), dtype=np.uint32)
    k_f16 = k_rms.astype(np.float16).view(np.uint16).astype(np.uint32)
    v_f16 = v_rms.astype(np.float16).view(np.uint16).astype(np.uint32)
    scales_u32 = k_f16 | (v_f16 << np.uint32(16))

    kc = k_codes.reshape(seq_len, 32, 4).astype(np.uint32)
    vc = v_codes.reshape(seq_len, 32, 4).astype(np.uint32)
    words = (
        (kc[:, :, 0] & 0xF)
        | ((kc[:, :, 1] & 0xF) << 4)
        | ((kc[:, :, 2] & 0xF) << 8)
        | ((kc[:, :, 3] & 0xF) << 12)
        | ((vc[:, :, 0] & 0x7) << 16)
        | ((vc[:, :, 1] & 0x7) << 19)
        | ((vc[:, :, 2] & 0x7) << 22)
        | ((vc[:, :, 3] & 0x7) << 25)
    )
    for t in range(seq_len):
        phys_page = int(page_table[t // page_size])
        poff = t % page_size
        k_pages[phys_page, poff, :] = words[t]
        v_pages[phys_page, poff] = scales_u32[t]
    return k_pages, v_pages


def _gen_b5c_case(rng: np.random.Generator, m: int, k: int) -> tuple[bytes, np.ndarray]:
    x = rng.normal(0.0, 0.5, size=(k,)).astype(np.float16)
    numbers_i8 = rng.integers(-16, 16, size=(m, k), dtype=np.int8)
    scales = rng.uniform(0.02, 0.12, size=(m, k // BOX12_B5C_GROUP_SIZE)).astype(np.float16)
    # Trusted FP32 reference
    x_f32 = x.astype(np.float32)
    w_f32 = numbers_i8.astype(np.float32) * np.repeat(scales.astype(np.float32), BOX12_B5C_GROUP_SIZE, axis=1)
    expected = (w_f32 @ x_f32).astype(np.float16).astype(np.float32)
    out_words, out_scales = _swizzle_b5c_wave32(numbers_i8, scales)
    payload = struct.pack("<ii", m, k) + x.tobytes() + out_words.tobytes() + out_scales.tobytes()
    return payload, expected


def _gen_trellis_case(rng: np.random.Generator, inter: int, hidden: int, bits: int) -> tuple[bytes, np.ndarray]:
    """Generate exact Box-12 Trellis case (`box12_gemm.cuh:656-770`) + softcapped SwiGLU."""
    assert bits in (2, 3, 4)
    assert hidden % 32 == 0
    rows = 2 * inter
    x = rng.normal(0.0, 1.0, size=(hidden,)).astype(np.float16)
    starts = rng.integers(0, 256, size=(rows,), dtype=np.uint8)
    planes_bits = rng.integers(0, 2, size=(bits, rows, hidden), dtype=np.uint8)
    tbl_len = BOX12_TRELLIS_TRANSITIONS << (bits - 1)  # 1024 (2b), 2048 (3b), 4096 (4b)
    tbl_f16 = rng.normal(0.0, 0.85, size=(tbl_len,)).astype(np.float16)
    row_scales = rng.uniform(0.35, 1.15, size=(rows,)).astype(np.float32)

    # Trusted FP32 mathematical oracle: per-row starting state, single-bit shift transitions,
    # selector-indexed LUT (`idx = (tr9 << (bits - 1)) | sel`).
    x_f32 = x.astype(np.float32)
    tbl_f32 = tbl_f16.astype(np.float32)
    p0 = planes_bits[0].astype(np.int32)
    sel = np.zeros((rows, hidden), dtype=np.int32)
    for b_idx in range(1, bits):
        sel |= planes_bits[b_idx].astype(np.int32) << (b_idx - 1)

    # Vectorized 9-bit transition window per row across columns:
    # tr9[r, c] = (state[r, c] << 1) | p0[r, c], where state starts from starts[r] (8 bits).
    tr9 = np.empty((rows, hidden), dtype=np.int32)
    st = starts.astype(np.int32).copy()
    for c_idx in range(hidden):
        t9 = ((st & 0xFF) << 1) | p0[:, c_idx]
        tr9[:, c_idx] = t9
        st = t9 & 0xFF
    lut_idx = (tr9 << (bits - 1)) | sel
    w_mat = tbl_f32[lut_idx]
    acc = (w_mat @ x_f32) * row_scales

    gate64 = acc[0::2].astype(np.float64)
    up64 = acc[1::2].astype(np.float64)
    g_cap = BOX12_GATE_CAP * np.tanh(gate64 / BOX12_GATE_CAP)
    sig = 1.0 / (1.0 + np.exp(np.clip(-gate64, -700.0, 700.0)))
    u_cap = BOX12_UP_CAP * np.tanh(up64 / BOX12_UP_CAP)
    expected = (g_cap * sig * u_cap).astype(np.float16).astype(np.float32)

    words = _swizzle_trellis_wave32(planes_bits, bits)
    payload = (
        struct.pack("<iii", inter, hidden, bits)
        + x.tobytes()
        + starts.tobytes()
        + words.tobytes()
        + tbl_f16.tobytes()
        + row_scales.tobytes()
    )
    return payload, expected


def _gen_tq_k4v3_case(rng: np.random.Generator, seq_len: int, page_size: int) -> tuple[bytes, np.ndarray]:
    """Generate exact Box-12 `glob8_k4_v3_pk8` single-head decode case (`box12_glue_attn.cuh:1195-1340`)."""
    q = rng.normal(0.0, 0.6, size=(BOX12_HEAD_DIM,)).astype(np.float16)
    rht_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(BOX12_HEAD_DIM,))
    k4_lut = BOX12_TQ_K4_CENTERS.copy()
    v3_lut = BOX12_TQ_V3_CENTERS.copy()
    num_logical_pages = (seq_len + page_size - 1) // page_size
    num_phys_pages = num_logical_pages + 2
    page_table = rng.permutation(num_phys_pages)[:num_logical_pages].astype(np.int32)
    k_codes = rng.integers(0, 16, size=(seq_len, BOX12_HEAD_DIM), dtype=np.uint8)
    v_codes = rng.integers(0, 8, size=(seq_len, BOX12_HEAD_DIM), dtype=np.uint8)
    k_rms = rng.uniform(0.3, 1.2, size=(seq_len,)).astype(np.float16)
    v_rms = rng.uniform(0.3, 1.2, size=(seq_len,)).astype(np.float16)
    # Exact FP16 rotated prefix cache for t < 8 (`glob8_k4_v3_pk8`).
    pk_k_rot = rng.normal(0.0, 0.6, size=(BOX12_TQ_PREFIX_EXACT, BOX12_HEAD_DIM)).astype(np.float16)
    pk_v_rot = rng.normal(0.0, 0.6, size=(BOX12_TQ_PREFIX_EXACT, BOX12_HEAD_DIM)).astype(np.float16)
    inv_sqrt_d = float(1.0 / math.sqrt(BOX12_HEAD_DIM))

    # Trusted FP32 reference in rotated Hadamard domain with exact pk=8 prefix.
    q_rot = _fwht_128_norm(q.astype(np.float32) * rht_signs)
    k_rot = k4_lut[k_codes] * k_rms.astype(np.float32)[:, None]
    v_rot = v3_lut[v_codes] * v_rms.astype(np.float32)[:, None]
    pk_n = min(seq_len, BOX12_TQ_PREFIX_EXACT)
    k_rot[:pk_n] = pk_k_rot[:pk_n].astype(np.float32)
    v_rot[:pk_n] = pk_v_rot[:pk_n].astype(np.float32)

    scores = (k_rot @ q_rot) * inv_sqrt_d
    scores = scores - np.max(scores)
    probs = np.exp(scores)
    probs = probs / np.sum(probs)
    acc_rot = probs.astype(np.float32) @ v_rot
    expected = (_fwht_128_norm(acc_rot) * rht_signs).astype(np.float16).astype(np.float32)

    k_pages, v_pages = _pack_tq_k4v3_pages(k_codes, v_codes, k_rms, v_rms, page_table, page_size, num_phys_pages)
    payload = (
        struct.pack("<iiif", seq_len, page_size, num_phys_pages, inv_sqrt_d)
        + q.tobytes()
        + rht_signs.tobytes()
        + k4_lut.tobytes()
        + v3_lut.tobytes()
        + page_table.tobytes()
        + k_pages.tobytes()
        + v_pages.tobytes()
        + pk_k_rot.tobytes()
        + pk_v_rot.tobytes()
    )
    return payload, expected


def _gen_depth_mix_sconv_case(
    rng: np.random.Generator, seq_len: int, hidden: int, num_blocks: int
) -> tuple[bytes, np.ndarray]:
    """Generate exact Box-12 DepthMix + causal ShortConv4 case (`box12_glue_attn.cuh:166-213, 475-518`)."""
    block_states = rng.normal(0.0, 0.7, size=(num_blocks, seq_len, hidden)).astype(np.float16)
    query = rng.normal(0.0, 0.8, size=(hidden,)).astype(np.float32)
    hist_init = rng.normal(0.0, 0.4, size=(3, hidden)).astype(np.float32)
    conv_w = rng.normal(0.0, 0.35, size=(hidden, BOX12_SCONV_K)).astype(np.float32)
    residual = rng.normal(0.0, 0.5, size=(seq_len, hidden)).astype(np.float16)

    # Trusted FP32 reference:
    # 1. DepthMix (`box12_glue_attn.cuh:166-213`): RMS-normalized source/query attention.
    src_f32 = block_states.astype(np.float32)  # [S, T, H]
    inv_rms = 1.0 / np.sqrt(np.mean(src_f32 * src_f32, axis=2) + BOX12_DEPTH_MIX_EPS)  # [S, T]
    dp = np.einsum("h,sth->st", query, src_f32)  # [S, T]
    sc = dp * inv_rms / math.sqrt(float(hidden))  # [S, T]
    sc = sc - np.max(sc, axis=0, keepdims=True)
    ex = np.exp(sc)
    w_sm = ex / np.sum(ex, axis=0, keepdims=True)
    alpha = w_sm * inv_rms  # [S, T]
    mixed = np.einsum("st,sth->th", alpha, src_f32)  # [T, H]

    # 2. Causal ShortConv4 (`box12_glue_attn.cuh:482-518`):
    #    conv = h0*w0 + h1*w1 + h2*w2 + xc*w3 (no bias),
    #    conv_q = f16((conv + xc) * kInvSqrt5), out = f16(residual + conv_q).
    h0 = hist_init[0].copy()
    h1 = hist_init[1].copy()
    h2 = hist_init[2].copy()
    w0, w1, w2, w3 = conv_w[:, 0], conv_w[:, 1], conv_w[:, 2], conv_w[:, 3]
    res_f32 = residual.astype(np.float32)
    out = np.empty((seq_len, hidden), dtype=np.float32)
    for t in range(seq_len):
        xc = mixed[t]
        conv = h0 * w0 + h1 * w1 + h2 * w2 + xc * w3
        conv_q = ((conv + xc) * BOX12_SCONV_INV_SQRT5).astype(np.float16).astype(np.float32)
        out[t] = (res_f32[t] + conv_q).astype(np.float16).astype(np.float32)
        h0, h1, h2 = h1, h2, xc

    payload = (
        struct.pack("<iii", seq_len, hidden, num_blocks)
        + block_states.tobytes()
        + query.tobytes()
        + hist_init.tobytes()
        + conv_w.tobytes()
        + residual.tobytes()
    )
    return payload, out


# ---------------------------------------------------------------------------
# Reference Kernels (Production Box-12 Layouts & Math, CUDA sm_70 + CPU-emulated)
# ---------------------------------------------------------------------------
_REF_B5C_GEMV = r"""
#include "v100_sm70_shim.hpp"

V100_HD float v100_dot32_b5_row(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    float sc, const half* x_chunk
) {
    uint32_t u[32];
    u[0]  = (w0 >> 0) & 31u;  u[1]  = (w0 >> 5) & 31u;  u[2]  = (w0 >> 10) & 31u; u[3]  = (w0 >> 15) & 31u;
    u[4]  = (w0 >> 20) & 31u; u[5]  = (w0 >> 25) & 31u; u[6]  = (w0 >> 30) | ((w1 & 7u) << 2);
    u[7]  = (w1 >> 3) & 31u;  u[8]  = (w1 >> 8) & 31u;  u[9]  = (w1 >> 13) & 31u; u[10] = (w1 >> 18) & 31u;
    u[11] = (w1 >> 23) & 31u; u[12] = (w1 >> 28) | ((w2 & 1u) << 4);
    u[13] = (w2 >> 1) & 31u;  u[14] = (w2 >> 6) & 31u;  u[15] = (w2 >> 11) & 31u; u[16] = (w2 >> 16) & 31u;
    u[17] = (w2 >> 21) & 31u; u[18] = (w2 >> 26) & 31u; u[19] = (w2 >> 31) | ((w3 & 15u) << 1);
    u[20] = (w3 >> 4) & 31u;  u[21] = (w3 >> 9) & 31u;  u[22] = (w3 >> 14) & 31u; u[23] = (w3 >> 19) & 31u;
    u[24] = (w3 >> 24) & 31u; u[25] = (w3 >> 29) | ((w4 & 3u) << 3);
    u[26] = (w4 >> 2) & 31u;  u[27] = (w4 >> 7) & 31u;  u[28] = (w4 >> 12) & 31u; u[29] = (w4 >> 17) & 31u;
    u[30] = (w4 >> 22) & 31u; u[31] = (w4 >> 27) & 31u;
    float d_acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        d_acc = std::fma(static_cast<float>(static_cast<int>(u[j]) - 16), __half2float(x_chunk[j]), d_acc);
    }
    return d_acc * sc;
}

#if V100_CUDA_MODE
__global__ void v100_b5c_gemv_fp16_kernel(
    const half* __restrict__ x,
    const uint32_t* __restrict__ words,
    const half* __restrict__ scales,
    half* __restrict__ out,
    int M, int K
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    int rg = row >> 5;
    int lane = row & 31;
    int col_chunks = K / 32;
    const uint32_t* wbase = words + static_cast<size_t>(rg) * col_chunks * 5 * 32 + lane;
    const half* sbase = scales + static_cast<size_t>(rg) * col_chunks * 32 + lane;
    float acc = 0.0f;
    for (int cc = 0; cc < col_chunks; ++cc) {
        const uint32_t* wp = wbase + static_cast<size_t>(cc) * (5 * 32);
        float sc = __half2float(sbase[static_cast<size_t>(cc) * 32]);
        acc += v100_dot32_b5_row(wp[0], wp[32], wp[64], wp[96], wp[128], sc, x + cc * 32);
    }
    out[row] = __float2half(acc);
}
#endif

extern "C" void v100_b5c_gemv_fp16(
    const half* x, const uint32_t* words, const half* scales, half* out, int M, int K
) {
#if V100_CUDA_MODE
    int threads = 128;
    int blocks = (M + threads - 1) / threads;
    v100_b5c_gemv_fp16_kernel<<<blocks, threads>>>(x, words, scales, out, M, K);
#else
    int col_chunks = K / 32;
    for (int row = 0; row < M; ++row) {
        int rg = row >> 5;
        int lane = row & 31;
        const uint32_t* wbase = words + static_cast<size_t>(rg) * col_chunks * 5 * 32 + lane;
        const half* sbase = scales + static_cast<size_t>(rg) * col_chunks * 32 + lane;
        float acc = 0.0f;
        for (int cc = 0; cc < col_chunks; ++cc) {
            const uint32_t* wp = wbase + static_cast<size_t>(cc) * (5 * 32);
            float sc = __half2float(sbase[static_cast<size_t>(cc) * 32]);
            acc += v100_dot32_b5_row(wp[0], wp[32], wp[64], wp[96], wp[128], sc, x + cc * 32);
        }
        out[row] = __float2half(acc);
    }
#endif
}
"""

_REF_TRELLIS_LUT_MOE = r"""
#include "v100_sm70_shim.hpp"

V100_HD float v100_trellis_dot_row(
    const half* x, const uint32_t* words, uint8_t start_state,
    const half* tbl, float row_scale, int row, int H, int bits
) {
    const int rg = row >> 5;
    const int lane = row & 31;
    const int col_chunks = H / 32;
    const uint32_t* wbase = words + static_cast<size_t>(rg) * col_chunks * bits * 32 + lane;
    uint32_t state = static_cast<uint32_t>(start_state);
    float acc0 = 0.0f, acc1 = 0.0f;

    if (bits == 2) {
        for (int cc = 0; cc < col_chunks; ++cc) {
            const uint32_t* wp = wbase + static_cast<size_t>(cc) * (2 * 32);
            uint32_t p0 = wp[0], p1 = wp[32];
            uint32_t hi = (state << 8) | (p0 >> 24);
            state = p0;
            const half* xp = x + cc * 32;
            for (int j = 0; j < 8; j += 2) {
                uint32_t i0 = (v100_ubfe_u32(hi, 7 - j, 9) << 1) | v100_ubfe_u32(p1, 31 - j, 1);
                uint32_t i1 = (v100_ubfe_u32(hi, 6 - j, 9) << 1) | v100_ubfe_u32(p1, 30 - j, 1);
                acc0 = std::fma(__half2float(tbl[i0]), __half2float(xp[j]), acc0);
                acc1 = std::fma(__half2float(tbl[i1]), __half2float(xp[j + 1]), acc1);
            }
            for (int j = 8; j < 32; j += 2) {
                uint32_t i0 = (v100_ubfe_u32(p0, 31 - j, 9) << 1) | v100_ubfe_u32(p1, 31 - j, 1);
                uint32_t i1 = (v100_ubfe_u32(p0, 30 - j, 9) << 1) | v100_ubfe_u32(p1, 30 - j, 1);
                acc0 = std::fma(__half2float(tbl[i0]), __half2float(xp[j]), acc0);
                acc1 = std::fma(__half2float(tbl[i1]), __half2float(xp[j + 1]), acc1);
            }
        }
    } else if (bits == 3) {
        for (int cc = 0; cc < col_chunks; ++cc) {
            const uint32_t* wp = wbase + static_cast<size_t>(cc) * (3 * 32);
            uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64];
            uint32_t hi = (state << 8) | (p0 >> 24);
            state = p0;
            const half* xp = x + cc * 32;
            for (int j = 0; j < 8; j += 2) {
                uint32_t i0 = (v100_ubfe_u32(hi, 7 - j, 9) << 2) | v100_ubfe_u32(c0, 2 * j, 2);
                uint32_t i1 = (v100_ubfe_u32(hi, 6 - j, 9) << 2) | v100_ubfe_u32(c0, 2 * j + 2, 2);
                acc0 = std::fma(__half2float(tbl[i0]), __half2float(xp[j]), acc0);
                acc1 = std::fma(__half2float(tbl[i1]), __half2float(xp[j + 1]), acc1);
            }
            for (int j = 8; j < 16; j += 2) {
                uint32_t i0 = (v100_ubfe_u32(p0, 31 - j, 9) << 2) | v100_ubfe_u32(c0, 2 * j, 2);
                uint32_t i1 = (v100_ubfe_u32(p0, 30 - j, 9) << 2) | v100_ubfe_u32(c0, 2 * j + 2, 2);
                acc0 = std::fma(__half2float(tbl[i0]), __half2float(xp[j]), acc0);
                acc1 = std::fma(__half2float(tbl[i1]), __half2float(xp[j + 1]), acc1);
            }
            for (int j = 16; j < 32; j += 2) {
                uint32_t i0 = (v100_ubfe_u32(p0, 31 - j, 9) << 2) | v100_ubfe_u32(c1, 2 * (j - 16), 2);
                uint32_t i1 = (v100_ubfe_u32(p0, 30 - j, 9) << 2) | v100_ubfe_u32(c1, 2 * (j - 16) + 2, 2);
                acc0 = std::fma(__half2float(tbl[i0]), __half2float(xp[j]), acc0);
                acc1 = std::fma(__half2float(tbl[i1]), __half2float(xp[j + 1]), acc1);
            }
        }
    } else {
        for (int cc = 0; cc < col_chunks; ++cc) {
            const uint32_t* wp = wbase + static_cast<size_t>(cc) * (4 * 32);
            uint32_t p0 = wp[0], c0 = wp[32], c1 = wp[64], c2 = wp[96];
            uint32_t hi = (state << 8) | (p0 >> 24);
            state = p0;
            const half* xp = x + cc * 32;
            for (int j = 0; j < 8; j += 2) {
                uint32_t i0 = (v100_ubfe_u32(hi, 7 - j, 9) << 3) | v100_ubfe_u32(c0, 3 * j, 3);
                uint32_t i1 = (v100_ubfe_u32(hi, 6 - j, 9) << 3) | v100_ubfe_u32(c0, 3 * j + 3, 3);
                acc0 = std::fma(__half2float(tbl[i0]), __half2float(xp[j]), acc0);
                acc1 = std::fma(__half2float(tbl[i1]), __half2float(xp[j + 1]), acc1);
            }
            {
                uint32_t i8 = (v100_ubfe_u32(p0, 23, 9) << 3) | v100_ubfe_u32(c0, 24, 3);
                uint32_t i9 = (v100_ubfe_u32(p0, 22, 9) << 3) | v100_ubfe_u32(c0, 27, 3);
                acc0 = std::fma(__half2float(tbl[i8]), __half2float(xp[8]), acc0);
                acc1 = std::fma(__half2float(tbl[i9]), __half2float(xp[9]), acc1);
            }
            for (int k = 0; k < 10; k += 2) {
                int j = 10 + k;
                uint32_t i0 = (v100_ubfe_u32(p0, 31 - j, 9) << 3) | v100_ubfe_u32(c1, 3 * k, 3);
                uint32_t i1 = (v100_ubfe_u32(p0, 30 - j, 9) << 3) | v100_ubfe_u32(c1, 3 * k + 3, 3);
                acc0 = std::fma(__half2float(tbl[i0]), __half2float(xp[j]), acc0);
                acc1 = std::fma(__half2float(tbl[i1]), __half2float(xp[j + 1]), acc1);
            }
            for (int k = 0; k < 10; k += 2) {
                int j = 20 + k;
                uint32_t i0 = (v100_ubfe_u32(p0, 31 - j, 9) << 3) | v100_ubfe_u32(c2, 3 * k, 3);
                uint32_t i1 = (v100_ubfe_u32(p0, 30 - j, 9) << 3) | v100_ubfe_u32(c2, 3 * k + 3, 3);
                acc0 = std::fma(__half2float(tbl[i0]), __half2float(xp[j]), acc0);
                acc1 = std::fma(__half2float(tbl[i1]), __half2float(xp[j + 1]), acc1);
            }
            {
                uint32_t ch30 = (c0 >> 30) | (((c1 >> 30) & 1u) << 2);
                uint32_t ch31 = (c1 >> 31) | ((c2 >> 30) << 1);
                uint32_t i30 = (v100_ubfe_u32(p0, 1, 9) << 3) | ch30;
                uint32_t i31 = (v100_ubfe_u32(p0, 0, 9) << 3) | ch31;
                acc0 = std::fma(__half2float(tbl[i30]), __half2float(xp[30]), acc0);
                acc1 = std::fma(__half2float(tbl[i31]), __half2float(xp[31]), acc1);
            }
        }
    }
    return (acc0 + acc1) * row_scale;
}

#if V100_CUDA_MODE
__global__ void v100_trellis_lut_moe_fp16_kernel(
    const half* __restrict__ x,
    const uint8_t* __restrict__ starts,
    const uint32_t* __restrict__ words_gu,
    const half* __restrict__ tbl,
    const float* __restrict__ row_scales,
    half* __restrict__ out,
    int I, int H, int bits
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I) return;
    float gate = v100_trellis_dot_row(x, words_gu, starts[2 * i], tbl, row_scales[2 * i], 2 * i, H, bits);
    float up = v100_trellis_dot_row(x, words_gu, starts[2 * i + 1], tbl, row_scales[2 * i + 1], 2 * i + 1, H, bits);
    float g_cap = 4.0f * tanhf(gate / 4.0f);
    float sig = 1.0f / (1.0f + expf(-gate));
    float u_cap = 25.0f * tanhf(up / 25.0f);
    out[i] = __float2half(g_cap * sig * u_cap);
}
#endif

extern "C" void v100_trellis_lut_moe_fp16(
    const half* x, const uint8_t* starts, const uint32_t* words_gu, const half* tbl,
    const float* row_scales, half* out, int I, int H, int bits
) {
#if V100_CUDA_MODE
    int threads = 128;
    int blocks = (I + threads - 1) / threads;
    v100_trellis_lut_moe_fp16_kernel<<<blocks, threads>>>(x, starts, words_gu, tbl, row_scales, out, I, H, bits);
#else
    for (int i = 0; i < I; ++i) {
        float gate = v100_trellis_dot_row(x, words_gu, starts[2 * i], tbl, row_scales[2 * i], 2 * i, H, bits);
        float up = v100_trellis_dot_row(x, words_gu, starts[2 * i + 1], tbl, row_scales[2 * i + 1], 2 * i + 1, H, bits);
        float g_cap = 4.0f * std::tanh(gate / 4.0f);
        float sig = 1.0f / (1.0f + std::exp(-gate));
        float u_cap = 25.0f * std::tanh(up / 25.0f);
        out[i] = __float2half(g_cap * sig * u_cap);
    }
#endif
}
"""

_REF_TQ_K4V3_DECODE = r"""
#include "v100_sm70_shim.hpp"

#if V100_CUDA_MODE
// Exact strided 128-point warp FWHT matching box12_glue_attn.cuh:1086-1114
// (lane 0..31 owns dims lane + {0, 32, 64, 96}).
__device__ __forceinline__ void v100_fwht128_strided_warp(float &x0, float &x1, float &x2, float &x3, int lane) {
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, x0, mask);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, x1, mask);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, x2, mask);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, x3, mask);
        bool hi = (lane & mask) != 0;
        x0 = hi ? (p0 - x0) : (x0 + p0);
        x1 = hi ? (p1 - x1) : (x1 + p1);
        x2 = hi ? (p2 - x2) : (x2 + p2);
        x3 = hi ? (p3 - x3) : (x3 + p3);
    }
    { float a0 = x0 + x1, b0 = x0 - x1, a1 = x2 + x3, b1 = x2 - x3; x0 = a0; x1 = b0; x2 = a1; x3 = b1; }
    { float a0 = x0 + x2, b0 = x0 - x2, a1 = x1 + x3, b1 = x1 - x3; x0 = a0; x2 = b0; x1 = a1; x3 = b1; }
    const float inv_s = 0.08838834764831845f;
    x0 *= inv_s; x1 *= inv_s; x2 *= inv_s; x3 *= inv_s;
}

__global__ void v100_tq_k4v3_decode_fp16_kernel(
    const half* __restrict__ q_in,
    const float* __restrict__ rht_signs,
    const uint32_t* __restrict__ k_pages,
    const uint32_t* __restrict__ v_pages,
    const int32_t* __restrict__ page_table,
    const float* __restrict__ k4_lut,
    const float* __restrict__ v3_lut,
    const half* __restrict__ pk_k_rot,
    const half* __restrict__ pk_v_rot,
    half* __restrict__ out,
    int seq_len, int page_size, float inv_sqrt_d
) {
    int lane = threadIdx.x;
    if (lane >= 32) return;
    float q0 = __half2float(q_in[lane + 0]) * rht_signs[lane + 0];
    float q1 = __half2float(q_in[lane + 32]) * rht_signs[lane + 32];
    float q2 = __half2float(q_in[lane + 64]) * rht_signs[lane + 64];
    float q3 = __half2float(q_in[lane + 96]) * rht_signs[lane + 96];
    v100_fwht128_strided_warp(q0, q1, q2, q3, lane);

    float k_lut_lane = (lane < 16) ? k4_lut[lane] : 0.0f;
    float v_lut_lane = (lane < 8) ? v3_lut[lane] : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        float k[4], v[4];
        if (t < 8 && pk_k_rot != nullptr && pk_v_rot != nullptr) {
            size_t pk = static_cast<size_t>(t) * 128u + lane;
            k[0] = __half2float(pk_k_rot[pk + 0]);  v[0] = __half2float(pk_v_rot[pk + 0]);
            k[1] = __half2float(pk_k_rot[pk + 32]); v[1] = __half2float(pk_v_rot[pk + 32]);
            k[2] = __half2float(pk_k_rot[pk + 64]); v[2] = __half2float(pk_v_rot[pk + 64]);
            k[3] = __half2float(pk_k_rot[pk + 96]); v[3] = __half2float(pk_v_rot[pk + 96]);
        } else {
            int phys_page = page_table[t / page_size];
            size_t slot = static_cast<size_t>(phys_page) * page_size + (t % page_size);
            uint32_t word = k_pages[slot * 32u + lane];
            uint32_t scales = v_pages[slot];
            float kr = __half2float(__ushort_as_half(static_cast<uint16_t>(scales & 0xFFFFu)));
            float vr = __half2float(__ushort_as_half(static_cast<uint16_t>(scales >> 16)));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t packed = __shfl_sync(0xFFFFFFFFu, word, (lane >> 2) + 8 * i);
                int kc = static_cast<int>((packed >> (4 * (lane & 3))) & 15u);
                int vc = static_cast<int>((packed >> (16 + 3 * (lane & 3))) & 7u);
                k[i] = __shfl_sync(0xFFFFFFFFu, k_lut_lane, kc) * kr;
                v[i] = __shfl_sync(0xFFFFFFFFu, v_lut_lane, vc) * vr;
            }
        }
        float dot_local = fmaf(q0, k[0], fmaf(q1, k[1], fmaf(q2, k[2], q3 * k[3])));
        for (int off = 16; off > 0; off >>= 1) {
            dot_local += __shfl_xor_sync(0xFFFFFFFFu, dot_local, off);
        }
        float score = dot_local * inv_sqrt_d;
        float new_max = fmaxf(m_max, score);
        float rescale = expf(m_max - new_max);
        float w = expf(score - new_max);
        l_sum = fmaf(l_sum, rescale, w);
        a0 = fmaf(a0, rescale, w * v[0]);
        a1 = fmaf(a1, rescale, w * v[1]);
        a2 = fmaf(a2, rescale, w * v[2]);
        a3 = fmaf(a3, rescale, w * v[3]);
        m_max = new_max;
    }
    float inv_l = 1.0f / l_sum;
    a0 *= inv_l; a1 *= inv_l; a2 *= inv_l; a3 *= inv_l;
    v100_fwht128_strided_warp(a0, a1, a2, a3, lane);
    out[lane + 0]  = __float2half(a0 * rht_signs[lane + 0]);
    out[lane + 32] = __float2half(a1 * rht_signs[lane + 32]);
    out[lane + 64] = __float2half(a2 * rht_signs[lane + 64]);
    out[lane + 96] = __float2half(a3 * rht_signs[lane + 96]);
}
#endif

extern "C" void v100_tq_k4v3_decode_fp16(
    const half* q_in, const float* rht_signs,
    const uint32_t* k_pages, const uint32_t* v_pages,
    const int32_t* page_table, const float* k4_lut, const float* v3_lut,
    const half* pk_k_rot, const half* pk_v_rot,
    half* out, int seq_len, int page_size, float inv_sqrt_d
) {
#if V100_CUDA_MODE
    v100_tq_k4v3_decode_fp16_kernel<<<1, 32>>>(
        q_in, rht_signs, k_pages, v_pages, page_table, k4_lut, v3_lut,
        pk_k_rot, pk_v_rot, out, seq_len, page_size, inv_sqrt_d
    );
#else
    auto warp_fwht128_strided = [](float buf[32][4]) {
        for (int mask = 1; mask <= 16; mask <<= 1) {
            V100WarpBuf wb[4];
            for (int l = 0; l < 32; ++l)
                for (int i = 0; i < 4; ++i) wb[i].lanes[l] = buf[l][i];
            for (int l = 0; l < 32; ++l) {
                bool hi = (l & mask) != 0;
                for (int i = 0; i < 4; ++i) {
                    float peer = wb[i].shfl_xor_sync(0xFFFFFFFFu, l, mask);
                    buf[l][i] = hi ? (peer - wb[i].lanes[l]) : (wb[i].lanes[l] + peer);
                }
            }
        }
        const float inv_s = 0.08838834764831845f;
        for (int l = 0; l < 32; ++l) {
            float x0 = buf[l][0], x1 = buf[l][1], x2 = buf[l][2], x3 = buf[l][3];
            { float a0 = x0 + x1, b0 = x0 - x1, a1 = x2 + x3, b1 = x2 - x3; x0 = a0; x1 = b0; x2 = a1; x3 = b1; }
            { float a0 = x0 + x2, b0 = x0 - x2, a1 = x1 + x3, b1 = x1 - x3; x0 = a0; x2 = b0; x1 = a1; x3 = b1; }
            buf[l][0] = x0 * inv_s; buf[l][1] = x1 * inv_s;
            buf[l][2] = x2 * inv_s; buf[l][3] = x3 * inv_s;
        }
    };

    float qv[32][4];
    for (int l = 0; l < 32; ++l) {
        for (int i = 0; i < 4; ++i) {
            int d = l + 32 * i;
            qv[l][i] = __half2float(q_in[d]) * rht_signs[d];
        }
    }
    warp_fwht128_strided(qv);

    V100WarpBuf k_lut_w{}, v_lut_w{};
    for (int i = 0; i < 16; ++i) k_lut_w.lanes[i] = k4_lut[i];
    for (int i = 0; i < 8; ++i) v_lut_w.lanes[i] = v3_lut[i];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[32][4] = {};
    for (int t = 0; t < seq_len; ++t) {
        float kv[32][4], vv[32][4];
        if (t < 8 && pk_k_rot != nullptr && pk_v_rot != nullptr) {
            size_t pk = static_cast<size_t>(t) * 128u;
            for (int l = 0; l < 32; ++l) {
                for (int i = 0; i < 4; ++i) {
                    kv[l][i] = __half2float(pk_k_rot[pk + l + 32 * i]);
                    vv[l][i] = __half2float(pk_v_rot[pk + l + 32 * i]);
                }
            }
        } else {
            int phys_page = page_table[t / page_size];
            size_t slot = static_cast<size_t>(phys_page) * page_size + (t % page_size);
            V100WarpBufU32 words_w{};
            for (int l = 0; l < 32; ++l) words_w.lanes[l] = k_pages[slot * 32u + l];
            uint32_t scales = v_pages[slot];
            float kr = __half2float(__ushort_as_half(static_cast<uint16_t>(scales & 0xFFFFu)));
            float vr = __half2float(__ushort_as_half(static_cast<uint16_t>(scales >> 16)));
            for (int l = 0; l < 32; ++l) {
                for (int i = 0; i < 4; ++i) {
                    uint32_t packed = words_w.shfl_sync(0xFFFFFFFFu, (l >> 2) + 8 * i);
                    int kc = static_cast<int>((packed >> (4 * (l & 3))) & 15u);
                    int vc = static_cast<int>((packed >> (16 + 3 * (l & 3))) & 7u);
                    kv[l][i] = k_lut_w.shfl_sync(0xFFFFFFFFu, kc) * kr;
                    vv[l][i] = v_lut_w.shfl_sync(0xFFFFFFFFu, vc) * vr;
                }
            }
        }
        float dot_total = 0.0f;
        for (int l = 0; l < 32; ++l) {
            dot_total += std::fma(qv[l][0], kv[l][0],
                         std::fma(qv[l][1], kv[l][1],
                         std::fma(qv[l][2], kv[l][2], qv[l][3] * kv[l][3])));
        }
        float score = dot_total * inv_sqrt_d;
        float new_max = std::max(m_max, score);
        float rescale = std::exp(m_max - new_max);
        float w = std::exp(score - new_max);
        l_sum = std::fma(l_sum, rescale, w);
        for (int l = 0; l < 32; ++l)
            for (int i = 0; i < 4; ++i) acc[l][i] = std::fma(acc[l][i], rescale, w * vv[l][i]);
        m_max = new_max;
    }
    float inv_l = 1.0f / l_sum;
    for (int l = 0; l < 32; ++l)
        for (int i = 0; i < 4; ++i) acc[l][i] *= inv_l;
    warp_fwht128_strided(acc);
    for (int l = 0; l < 32; ++l) {
        for (int i = 0; i < 4; ++i) {
            int d = l + 32 * i;
            out[d] = __float2half(acc[l][i] * rht_signs[d]);
        }
    }
#endif
}
"""

_REF_DEPTH_MIX_SCONV = r"""
#include "v100_sm70_shim.hpp"

#if V100_CUDA_MODE
__global__ void v100_depth_mix_alpha_kernel(
    const half* __restrict__ block_states,
    const float* __restrict__ query,
    float* __restrict__ alpha_out,
    int T, int H, int S
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    const float eps = 1e-6f;
    const float inv_sqrt_h = rsqrtf(static_cast<float>(H));
    __shared__ float s_sq[8][256];
    __shared__ float s_dp[8][256];
    for (int s = 0; s < S; ++s) {
        float sq = 0.0f, dp = 0.0f;
        const half* src = block_states + (static_cast<size_t>(s) * T + t) * H;
        for (int h = tid; h < H; h += blockDim.x) {
            float v = __half2float(src[h]);
            sq = fmaf(v, v, sq);
            dp = fmaf(query[h], v, dp);
        }
        s_sq[s][tid] = sq;
        s_dp[s][tid] = dp;
    }
    __syncthreads();
    if (tid == 0) {
        float inv_rms[8];
        float sc[8];
        float m = -1e38f;
        for (int s = 0; s < S; ++s) {
            float tot_sq = 0.0f, tot_dp = 0.0f;
            for (int i = 0; i < blockDim.x; ++i) {
                tot_sq += s_sq[s][i];
                tot_dp += s_dp[s][i];
            }
            inv_rms[s] = rsqrtf(tot_sq / static_cast<float>(H) + eps);
            sc[s] = tot_dp * inv_rms[s] * inv_sqrt_h;
            if (sc[s] > m) m = sc[s];
        }
        float l = 0.0f;
        for (int s = 0; s < S; ++s) {
            sc[s] = expf(sc[s] - m);
            l += sc[s];
        }
        float inv_l = 1.0f / l;
        for (int s = 0; s < S; ++s) {
            alpha_out[static_cast<size_t>(t) * S + s] = (sc[s] * inv_l) * inv_rms[s];
        }
    }
}

__global__ void v100_sconv4_combine_kernel(
    const half* __restrict__ block_states,
    const float* __restrict__ alpha,
    const float* __restrict__ hist_init,
    const float* __restrict__ conv_w,
    const half* __restrict__ residual,
    half* __restrict__ out,
    int T, int H, int S
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    const float kInvSqrt5 = 0.4472135954999579f;
    float h0 = hist_init[0 * H + c];
    float h1 = hist_init[1 * H + c];
    float h2 = hist_init[2 * H + c];
    float w0 = conv_w[c * 4 + 0];
    float w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2];
    float w3 = conv_w[c * 4 + 3];
    for (int t = 0; t < T; ++t) {
        float xc = 0.0f;
        for (int s = 0; s < S; ++s) {
            float a = alpha[static_cast<size_t>(t) * S + s];
            xc = fmaf(a, __half2float(block_states[(static_cast<size_t>(s) * T + t) * H + c]), xc);
        }
        float conv = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xc * w3)));
        float conv_q = __half2float(__float2half((conv + xc) * kInvSqrt5));
        size_t idx = static_cast<size_t>(t) * H + c;
        out[idx] = __float2half(__half2float(residual[idx]) + conv_q);
        h0 = h1; h1 = h2; h2 = xc;
    }
}
#endif

extern "C" void v100_depth_mix_sconv_fp16(
    const half* block_states, const float* query, const float* hist_init,
    const float* conv_w, const half* residual, half* out, int T, int H, int S
) {
#if V100_CUDA_MODE
    float* d_alpha = nullptr;
    cudaMalloc(&d_alpha, static_cast<size_t>(T) * S * sizeof(float));
    v100_depth_mix_alpha_kernel<<<T, 256>>>(block_states, query, d_alpha, T, H, S);
    int threads = 256;
    int blocks = (H + threads - 1) / threads;
    v100_sconv4_combine_kernel<<<blocks, threads>>>(
        block_states, d_alpha, hist_init, conv_w, residual, out, T, H, S
    );
    cudaFree(d_alpha);
#else
    const float eps = 1e-6f;
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    const float kInvSqrt5 = 0.4472135954999579f;
    std::vector<float> alpha(static_cast<size_t>(T) * S, 0.0f);
    for (int t = 0; t < T; ++t) {
        float inv_rms[8];
        float sc[8];
        float m = -1e38f;
        for (int s = 0; s < S; ++s) {
            const half* src = block_states + (static_cast<size_t>(s) * T + t) * H;
            float tot_sq = 0.0f, tot_dp = 0.0f;
            for (int c = 0; c < H; ++c) {
                float v = __half2float(src[c]);
                tot_sq = std::fma(v, v, tot_sq);
                tot_dp = std::fma(query[c], v, tot_dp);
            }
            inv_rms[s] = 1.0f / std::sqrt(tot_sq / static_cast<float>(H) + eps);
            sc[s] = tot_dp * inv_rms[s] * inv_sqrt_h;
            if (sc[s] > m) m = sc[s];
        }
        float l = 0.0f;
        for (int s = 0; s < S; ++s) {
            sc[s] = std::exp(sc[s] - m);
            l += sc[s];
        }
        float inv_l = 1.0f / l;
        for (int s = 0; s < S; ++s) {
            alpha[static_cast<size_t>(t) * S + s] = (sc[s] * inv_l) * inv_rms[s];
        }
    }
    for (int c = 0; c < H; ++c) {
        float h0 = hist_init[0 * H + c];
        float h1 = hist_init[1 * H + c];
        float h2 = hist_init[2 * H + c];
        float w0 = conv_w[c * 4 + 0];
        float w1 = conv_w[c * 4 + 1];
        float w2 = conv_w[c * 4 + 2];
        float w3 = conv_w[c * 4 + 3];
        for (int t = 0; t < T; ++t) {
            float xc = 0.0f;
            for (int s = 0; s < S; ++s) {
                float a = alpha[static_cast<size_t>(t) * S + s];
                xc = std::fma(a, __half2float(block_states[(static_cast<size_t>(s) * T + t) * H + c]), xc);
            }
            float conv = std::fma(h0, w0, std::fma(h1, w1, std::fma(h2, w2, xc * w3)));
            float conv_q = __half2float(__float2half((conv + xc) * kInvSqrt5));
            size_t idx = static_cast<size_t>(t) * H + c;
            out[idx] = __float2half(__half2float(residual[idx]) + conv_q);
            h0 = h1; h1 = h2; h2 = xc;
        }
    }
#endif
}
"""


# ---------------------------------------------------------------------------
# Trusted Binary-Protocol Harness Generators (Warmed In-Process Kernel Timing)
# ---------------------------------------------------------------------------
def _build_harness_source(task_key: str) -> str:
    """Trusted C++17 / CUDA harness reading (warmup, iters) + binary case and writing out.bin.

    Output binary format:
      [8B magic 'V100OK01'][4B uint32 count][8B uint64 kernel_ns][4*count B float32]
    Timing measures ONLY repeated warmed in-process kernel iterations (cudaEvent on GPU,
    steady_clock on CPU), excluding sandbox/process startup and I/O.
    """
    common_head = r"""
#include "v100_sm70_shim.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static bool read_exact(void* dst, size_t n) {
    return n == 0 || std::fread(dst, 1, n, stdin) == n;
}
static void emit_output(const std::vector<half>& out_h, uint64_t kernel_ns) {
    static const char kMagic[8] = {'V','1','0','0','O','K','0','1'};
    std::vector<float> out_f(out_h.size());
    for (size_t i = 0; i < out_h.size(); ++i) out_f[i] = __half2float(out_h[i]);
    uint32_t count = static_cast<uint32_t>(out_f.size());
    FILE* fp = std::fopen("out.bin", "wb");
    if (!fp) std::exit(91);
    if (std::fwrite(kMagic, 1, 8, fp) != 8) std::exit(92);
    if (std::fwrite(&count, sizeof(count), 1, fp) != 1) std::exit(92);
    if (std::fwrite(&kernel_ns, sizeof(kernel_ns), 1, fp) != 1) std::exit(92);
    if (std::fwrite(out_f.data(), sizeof(float), out_f.size(), fp) != out_f.size()) std::exit(92);
    if (std::fclose(fp) != 0) std::exit(93);
}
"""
    if task_key == "v100_b5c_gemv_fp16":
        return common_head + r"""
extern "C" void v100_b5c_gemv_fp16(
    const half* x, const uint32_t* words, const half* scales, half* out, int M, int K
);
int main() {
    int32_t bench_hdr[2];
    if (!read_exact(bench_hdr, sizeof(bench_hdr))) return 2;
    int warmup = bench_hdr[0], iters = bench_hdr[1];
    if (warmup < 0 || iters <= 0 || warmup > 256 || iters > 1024) return 2;
    int32_t hdr[2];
    if (!read_exact(hdr, sizeof(hdr))) return 2;
    int M = hdr[0], K = hdr[1];
    if (M <= 0 || K <= 0 || (K % 32) != 0) return 3;
    int rg_count = (M + 31) / 32;
    int col_chunks = K / 32;
    std::vector<half> x(K), scales(static_cast<size_t>(rg_count) * col_chunks * 32u), out(M);
    std::vector<uint32_t> words(static_cast<size_t>(rg_count) * col_chunks * 5u * 32u);
    if (!read_exact(x.data(), x.size() * sizeof(half))) return 4;
    if (!read_exact(words.data(), words.size() * sizeof(uint32_t))) return 5;
    if (!read_exact(scales.data(), scales.size() * sizeof(half))) return 6;
    uint64_t kernel_ns = 1;
#if V100_CUDA_MODE
    half *dx, *ds, *dout; uint32_t *dw;
    cudaMalloc(&dx, x.size() * sizeof(half));
    cudaMalloc(&dw, words.size() * sizeof(uint32_t));
    cudaMalloc(&ds, scales.size() * sizeof(half));
    cudaMalloc(&dout, out.size() * sizeof(half));
    cudaMemcpy(dx, x.data(), x.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, words.data(), words.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, scales.data(), scales.size() * sizeof(half), cudaMemcpyHostToDevice);
    for (int w = 0; w < warmup; ++w) v100_b5c_gemv_fp16(dx, dw, ds, dout, M, K);
    if (cudaDeviceSynchronize() != cudaSuccess) return 7;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int it = 0; it < iters; ++it) v100_b5c_gemv_fp16(dx, dw, ds, dout, M, K);
    cudaEventRecord(ev1);
    if (cudaEventSynchronize(ev1) != cudaSuccess) return 7;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    kernel_ns = static_cast<uint64_t>(ms * 1e6 / static_cast<double>(iters));
    if (kernel_ns == 0) kernel_ns = 1;
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaMemcpy(out.data(), dout, out.size() * sizeof(half), cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(dw); cudaFree(ds); cudaFree(dout);
#else
    for (int w = 0; w < warmup; ++w) v100_b5c_gemv_fp16(x.data(), words.data(), scales.data(), out.data(), M, K);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) v100_b5c_gemv_fp16(x.data(), words.data(), scales.data(), out.data(), M, K);
    auto t1 = std::chrono::steady_clock::now();
    kernel_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count())
                / static_cast<uint64_t>(iters);
    if (kernel_ns == 0) kernel_ns = 1;
#endif
    emit_output(out, kernel_ns);
    return 0;
}
"""
    if task_key == "v100_trellis_lut_moe_fp16":
        return common_head + r"""
extern "C" void v100_trellis_lut_moe_fp16(
    const half* x, const uint8_t* starts, const uint32_t* words_gu, const half* tbl,
    const float* row_scales, half* out, int I, int H, int bits
);
int main() {
    int32_t bench_hdr[2];
    if (!read_exact(bench_hdr, sizeof(bench_hdr))) return 2;
    int warmup = bench_hdr[0], iters = bench_hdr[1];
    if (warmup < 0 || iters <= 0 || warmup > 256 || iters > 1024) return 2;
    int32_t hdr[3];
    if (!read_exact(hdr, sizeof(hdr))) return 2;
    int I = hdr[0], H = hdr[1], bits = hdr[2];
    if (I <= 0 || H <= 0 || (H % 32) != 0 || bits < 2 || bits > 4) return 3;
    int rows = 2 * I;
    int rg_count = (rows + 31) / 32;
    int col_chunks = H / 32;
    size_t tbl_len = static_cast<size_t>(512) << (bits - 1);
    std::vector<half> x(H), tbl(tbl_len), out(I);
    std::vector<uint8_t> starts(rows);
    std::vector<uint32_t> words(static_cast<size_t>(rg_count) * col_chunks * bits * 32u);
    std::vector<float> scales(rows);
    if (!read_exact(x.data(), x.size() * sizeof(half))) return 4;
    if (!read_exact(starts.data(), starts.size())) return 5;
    if (!read_exact(words.data(), words.size() * sizeof(uint32_t))) return 6;
    if (!read_exact(tbl.data(), tbl.size() * sizeof(half))) return 7;
    if (!read_exact(scales.data(), scales.size() * sizeof(float))) return 8;
    uint64_t kernel_ns = 1;
#if V100_CUDA_MODE
    half *dx, *dtbl, *dout; uint8_t *dst; uint32_t *dw; float *dsc;
    cudaMalloc(&dx, x.size() * sizeof(half));
    cudaMalloc(&dst, starts.size());
    cudaMalloc(&dw, words.size() * sizeof(uint32_t));
    cudaMalloc(&dtbl, tbl.size() * sizeof(half));
    cudaMalloc(&dsc, scales.size() * sizeof(float));
    cudaMalloc(&dout, out.size() * sizeof(half));
    cudaMemcpy(dx, x.data(), x.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dst, starts.data(), starts.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, words.data(), words.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dtbl, tbl.data(), tbl.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dsc, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice);
    for (int w = 0; w < warmup; ++w) v100_trellis_lut_moe_fp16(dx, dst, dw, dtbl, dsc, dout, I, H, bits);
    if (cudaDeviceSynchronize() != cudaSuccess) return 9;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int it = 0; it < iters; ++it) v100_trellis_lut_moe_fp16(dx, dst, dw, dtbl, dsc, dout, I, H, bits);
    cudaEventRecord(ev1);
    if (cudaEventSynchronize(ev1) != cudaSuccess) return 9;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    kernel_ns = static_cast<uint64_t>(ms * 1e6 / static_cast<double>(iters));
    if (kernel_ns == 0) kernel_ns = 1;
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaMemcpy(out.data(), dout, out.size() * sizeof(half), cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(dst); cudaFree(dw); cudaFree(dtbl); cudaFree(dsc); cudaFree(dout);
#else
    for (int w = 0; w < warmup; ++w)
        v100_trellis_lut_moe_fp16(x.data(), starts.data(), words.data(), tbl.data(), scales.data(), out.data(), I, H, bits);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it)
        v100_trellis_lut_moe_fp16(x.data(), starts.data(), words.data(), tbl.data(), scales.data(), out.data(), I, H, bits);
    auto t1 = std::chrono::steady_clock::now();
    kernel_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count())
                / static_cast<uint64_t>(iters);
    if (kernel_ns == 0) kernel_ns = 1;
#endif
    emit_output(out, kernel_ns);
    return 0;
}
"""
    if task_key == "v100_tq_k4v3_decode_fp16":
        return common_head + r"""
extern "C" void v100_tq_k4v3_decode_fp16(
    const half* q_in, const float* rht_signs,
    const uint32_t* k_pages, const uint32_t* v_pages,
    const int32_t* page_table, const float* k4_lut, const float* v3_lut,
    const half* pk_k_rot, const half* pk_v_rot,
    half* out, int seq_len, int page_size, float inv_sqrt_d
);
int main() {
    int32_t bench_hdr[2];
    if (!read_exact(bench_hdr, sizeof(bench_hdr))) return 2;
    int warmup = bench_hdr[0], iters = bench_hdr[1];
    if (warmup < 0 || iters <= 0 || warmup > 256 || iters > 1024) return 2;
    int32_t hdr[3];
    float inv_sqrt_d = 0.0f;
    if (!read_exact(hdr, sizeof(hdr))) return 2;
    if (!read_exact(&inv_sqrt_d, sizeof(inv_sqrt_d))) return 2;
    int seq_len = hdr[0], page_size = hdr[1], num_phys_pages = hdr[2];
    if (seq_len <= 0 || page_size <= 0 || num_phys_pages <= 0) return 3;
    int num_logical = (seq_len + page_size - 1) / page_size;
    std::vector<half> q_in(128), pk_k(8 * 128), pk_v(8 * 128), out(128);
    std::vector<float> rht_signs(128), k4_lut(16), v3_lut(8);
    std::vector<int32_t> page_table(num_logical);
    std::vector<uint32_t> k_pages(static_cast<size_t>(num_phys_pages) * page_size * 32u);
    std::vector<uint32_t> v_pages(static_cast<size_t>(num_phys_pages) * page_size);
    if (!read_exact(q_in.data(), q_in.size() * sizeof(half))) return 4;
    if (!read_exact(rht_signs.data(), rht_signs.size() * sizeof(float))) return 5;
    if (!read_exact(k4_lut.data(), k4_lut.size() * sizeof(float))) return 6;
    if (!read_exact(v3_lut.data(), v3_lut.size() * sizeof(float))) return 7;
    if (!read_exact(page_table.data(), page_table.size() * sizeof(int32_t))) return 8;
    if (!read_exact(k_pages.data(), k_pages.size() * sizeof(uint32_t))) return 9;
    if (!read_exact(v_pages.data(), v_pages.size() * sizeof(uint32_t))) return 10;
    if (!read_exact(pk_k.data(), pk_k.size() * sizeof(half))) return 11;
    if (!read_exact(pk_v.data(), pk_v.size() * sizeof(half))) return 12;
    uint64_t kernel_ns = 1;
#if V100_CUDA_MODE
    half *dq, *dpkk, *dpkv, *dout; float *drht, *dk4, *dv3; int32_t *dpt; uint32_t *dkp, *dvp;
    cudaMalloc(&dq, 128 * sizeof(half)); cudaMalloc(&dout, 128 * sizeof(half));
    cudaMalloc(&dpkk, pk_k.size() * sizeof(half)); cudaMalloc(&dpkv, pk_v.size() * sizeof(half));
    cudaMalloc(&drht, 128 * sizeof(float)); cudaMalloc(&dk4, 16 * sizeof(float)); cudaMalloc(&dv3, 8 * sizeof(float));
    cudaMalloc(&dpt, page_table.size() * sizeof(int32_t));
    cudaMalloc(&dkp, k_pages.size() * sizeof(uint32_t));
    cudaMalloc(&dvp, v_pages.size() * sizeof(uint32_t));
    cudaMemcpy(dq, q_in.data(), 128 * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(drht, rht_signs.data(), 128 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dk4, k4_lut.data(), 16 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dv3, v3_lut.data(), 8 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dpt, page_table.data(), page_table.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, k_pages.data(), k_pages.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, v_pages.data(), v_pages.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dpkk, pk_k.data(), pk_k.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dpkv, pk_v.data(), pk_v.size() * sizeof(half), cudaMemcpyHostToDevice);
    for (int w = 0; w < warmup; ++w)
        v100_tq_k4v3_decode_fp16(dq, drht, dkp, dvp, dpt, dk4, dv3, dpkk, dpkv, dout, seq_len, page_size, inv_sqrt_d);
    if (cudaDeviceSynchronize() != cudaSuccess) return 13;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int it = 0; it < iters; ++it)
        v100_tq_k4v3_decode_fp16(dq, drht, dkp, dvp, dpt, dk4, dv3, dpkk, dpkv, dout, seq_len, page_size, inv_sqrt_d);
    cudaEventRecord(ev1);
    if (cudaEventSynchronize(ev1) != cudaSuccess) return 13;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    kernel_ns = static_cast<uint64_t>(ms * 1e6 / static_cast<double>(iters));
    if (kernel_ns == 0) kernel_ns = 1;
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaMemcpy(out.data(), dout, 128 * sizeof(half), cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dout); cudaFree(dpkk); cudaFree(dpkv);
    cudaFree(drht); cudaFree(dk4); cudaFree(dv3); cudaFree(dpt); cudaFree(dkp); cudaFree(dvp);
#else
    for (int w = 0; w < warmup; ++w)
        v100_tq_k4v3_decode_fp16(
            q_in.data(), rht_signs.data(), k_pages.data(), v_pages.data(),
            page_table.data(), k4_lut.data(), v3_lut.data(), pk_k.data(), pk_v.data(),
            out.data(), seq_len, page_size, inv_sqrt_d
        );
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it)
        v100_tq_k4v3_decode_fp16(
            q_in.data(), rht_signs.data(), k_pages.data(), v_pages.data(),
            page_table.data(), k4_lut.data(), v3_lut.data(), pk_k.data(), pk_v.data(),
            out.data(), seq_len, page_size, inv_sqrt_d
        );
    auto t1 = std::chrono::steady_clock::now();
    kernel_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count())
                / static_cast<uint64_t>(iters);
    if (kernel_ns == 0) kernel_ns = 1;
#endif
    emit_output(out, kernel_ns);
    return 0;
}
"""
    if task_key == "v100_depth_mix_sconv_fp16":
        return common_head + r"""
extern "C" void v100_depth_mix_sconv_fp16(
    const half* block_states, const float* query, const float* hist_init,
    const float* conv_w, const half* residual, half* out, int T, int H, int S
);
int main() {
    int32_t bench_hdr[2];
    if (!read_exact(bench_hdr, sizeof(bench_hdr))) return 2;
    int warmup = bench_hdr[0], iters = bench_hdr[1];
    if (warmup < 0 || iters <= 0 || warmup > 256 || iters > 1024) return 2;
    int32_t hdr[3];
    if (!read_exact(hdr, sizeof(hdr))) return 2;
    int T = hdr[0], H = hdr[1], S = hdr[2];
    if (T <= 0 || H <= 0 || S <= 0 || S > 8) return 3;
    std::vector<half> states(static_cast<size_t>(S) * T * H);
    std::vector<float> query(H), hist_init(static_cast<size_t>(3) * H), cw(static_cast<size_t>(H) * 4);
    std::vector<half> res(static_cast<size_t>(T) * H), out(static_cast<size_t>(T) * H);
    if (!read_exact(states.data(), states.size() * sizeof(half))) return 4;
    if (!read_exact(query.data(), query.size() * sizeof(float))) return 5;
    if (!read_exact(hist_init.data(), hist_init.size() * sizeof(float))) return 6;
    if (!read_exact(cw.data(), cw.size() * sizeof(float))) return 7;
    if (!read_exact(res.data(), res.size() * sizeof(half))) return 8;
    uint64_t kernel_ns = 1;
#if V100_CUDA_MODE
    half *dst, *dres, *dout; float *dq, *dhist, *dcw;
    cudaMalloc(&dst, states.size() * sizeof(half));
    cudaMalloc(&dq, query.size() * sizeof(float));
    cudaMalloc(&dhist, hist_init.size() * sizeof(float));
    cudaMalloc(&dcw, cw.size() * sizeof(float));
    cudaMalloc(&dres, res.size() * sizeof(half));
    cudaMalloc(&dout, out.size() * sizeof(half));
    cudaMemcpy(dst, states.data(), states.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dq, query.data(), query.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dhist, hist_init.data(), hist_init.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dcw, cw.data(), cw.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dres, res.data(), res.size() * sizeof(half), cudaMemcpyHostToDevice);
    for (int w = 0; w < warmup; ++w)
        v100_depth_mix_sconv_fp16(dst, dq, dhist, dcw, dres, dout, T, H, S);
    if (cudaDeviceSynchronize() != cudaSuccess) return 9;
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    for (int it = 0; it < iters; ++it)
        v100_depth_mix_sconv_fp16(dst, dq, dhist, dcw, dres, dout, T, H, S);
    cudaEventRecord(ev1);
    if (cudaEventSynchronize(ev1) != cudaSuccess) return 9;
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    kernel_ns = static_cast<uint64_t>(ms * 1e6 / static_cast<double>(iters));
    if (kernel_ns == 0) kernel_ns = 1;
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaMemcpy(out.data(), dout, out.size() * sizeof(half), cudaMemcpyDeviceToHost);
    cudaFree(dst); cudaFree(dq); cudaFree(dhist); cudaFree(dcw); cudaFree(dres); cudaFree(dout);
#else
    for (int w = 0; w < warmup; ++w)
        v100_depth_mix_sconv_fp16(states.data(), query.data(), hist_init.data(), cw.data(), res.data(), out.data(), T, H, S);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it)
        v100_depth_mix_sconv_fp16(states.data(), query.data(), hist_init.data(), cw.data(), res.data(), out.data(), T, H, S);
    auto t1 = std::chrono::steady_clock::now();
    kernel_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count())
                / static_cast<uint64_t>(iters);
    if (kernel_ns == 0) kernel_ns = 1;
#endif
    emit_output(out, kernel_ns);
    return 0;
}
"""
    raise ValueError(f"Unknown task key: {task_key}")


# ---------------------------------------------------------------------------
# Task Catalog Definitions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class V100KernelTask:
    key: str
    title: str
    target_dims: dict[str, Any]
    prompt: str
    reference_source: str
    atol: float
    rtol: float


_TASK_CATALOG: dict[str, V100KernelTask] = {
    "v100_b5c_gemv_fp16": V100KernelTask(
        key="v100_b5c_gemv_fp16",
        title="5-bit Wave32 Swizzled Dense GEMV (b5c, sm_70 FP16/FP32)",
        target_dims={
            "M": BOX12_HIDDEN_SIZE,
            "K": BOX12_HIDDEN_SIZE,
            "group_size": BOX12_B5C_GROUP_SIZE,
            "layout": "wave32_swizzled_[rows_pad/32,cols/32,5,32]_u32",
            "production_parity": "exact_b5c_wave32_B1_slice",
        },
        prompt=(
            "Optimize Inkling-2-Mini Box-12 5-bit Wave32-swizzled dense GEMV (`b5c`, production target "
            "M=2304, K=2304, group_size=32, matching `swizzle_b5c_wave32_impl` + `dot32_b5_unpack_once`) "
            "for NVIDIA Tesla V100 (`sm_70`, 900 GB/s HBM2, FP16 I/O + FP32 accumulation, strictly NO "
            "`__nv_bfloat16`, TF32, `ldmatrix`, `cp.async`, or `sm_80+` PTX). Include `\"v100_sm70_shim.hpp\"` "
            "and export `extern \"C\" void v100_b5c_gemv_fp16(const half* x, const uint32_t* words, "
            "const half* scales, half* out, int M, int K)`. `words` has shape `[rows_pad/32, K/32, 5, 32]` "
            "uint32 (for `row = rg*32 + lane`, chunk `cc`, the 5 words `wp[0], wp[32], wp[64], wp[96], wp[128]` "
            "pack 32 unsigned 5-bit values `u5 in [0..31]` LSB-first across 160 bits, decoded as `float(u5 - 16)` "
            "multiplied by FP16 `scales[(rg*(K/32)+cc)*32 + lane]`). Accumulate in FP32 and store "
            "`__float2half(acc)` to `out[row]`. Support `#if V100_CUDA_MODE` (`nvcc -arch=sm_70`) and `#else` "
            "CPU-emulated verification. Return only C++/CUDA source."
        ),
        reference_source=_REF_B5C_GEMV,
        atol=1e-2,
        rtol=2e-2,
    ),
    "v100_trellis_lut_moe_fp16": V100KernelTask(
        key="v100_trellis_lut_moe_fp16",
        title="Box-12 Trellis 2-3-4b Single-Bit Transition LUT + Softcapped SwiGLU (sm_70)",
        target_dims={
            "H": BOX12_HIDDEN_SIZE,
            "I": BOX12_MOE_INTERMEDIATE,
            "states": BOX12_TRELLIS_STATES,
            "transitions": BOX12_TRELLIS_TRANSITIONS,
            "bits_supported": [2, 3, 4],
            "gate_cap": BOX12_GATE_CAP,
            "up_cap": BOX12_UP_CAP,
            "layout": "wave32_packed_[rows_pad/32,cols/32,bits,32]_u32",
            "production_parity": "exact_box12_trellis_decoder_1expert",
        },
        prompt=(
            "Optimize Inkling-2-Mini Box-12 Trellis 2/3/4-bit decoder fused with softcapped SwiGLU FFN "
            "(production target H=2304, I=1152, gate_cap=4.0, up_cap=25.0, matching `box12_gemm.cuh` "
            "`swizzle_trellis_packed_impl` + `trellis_moe_gemv_f16lds_kernel`) for NVIDIA Tesla V100 "
            "(`sm_70`, FP16 I/O + FP32 accumulate, strictly NO `__nv_bfloat16`, TF32, `ldmatrix`, or "
            "`sm_80+` PTX). Include `\"v100_sm70_shim.hpp\"` and export `extern \"C\" void "
            "v100_trellis_lut_moe_fp16(const half* x, const uint8_t* starts, const uint32_t* words_gu, "
            "const half* tbl, const float* row_scales, half* out, int I, int H, int bits)` where "
            "`bits in {2, 3, 4}`. Rows `2*i` (gate) and `2*i+1` (up) start from per-row 8-bit state "
            "`starts[row]`, read Wave32 packed words `[rows_pad/32, H/32, bits, 32]` uint32 (`p0` holds "
            "32 MSB-first single-bit transitions with 9-bit sliding window `hi=(state<<8)|(p0>>24)`, "
            "remaining words hold `(bits-1)`-bit selectors), look up FP16 `tbl[(tr9 << (bits-1)) | sel]` "
            "(size `512 << (bits-1)`), multiply sum by `row_scales[row]`, and emit "
            "`__float2half((4.0f*tanhf(g/4.0f)) * (1.0f/(1.0f+expf(-g))) * (25.0f*tanhf(u/25.0f)))`. "
            "Support `#if V100_CUDA_MODE` and `#else` CPU-emulation. Return only C++/CUDA source."
        ),
        reference_source=_REF_TRELLIS_LUT_MOE,
        atol=2e-2,
        rtol=2.5e-2,
    ),
    "v100_tq_k4v3_decode_fp16": V100KernelTask(
        key="v100_tq_k4v3_decode_fp16",
        title="Coalesced K4V3 TurboQuant Paged Attention Decode (glob8_k4_v3_pk8, D=128, sm_70)",
        target_dims={
            "Hq": BOX12_NUM_Q_HEADS,
            "Hkv": BOX12_NUM_KV_HEADS,
            "D": BOX12_HEAD_DIM,
            "prefix_exact_tokens": BOX12_TQ_PREFIX_EXACT,
            "bytes_per_head_tok": BOX12_TQ_BYTES_PER_HEAD_TOK,
            "layout": "separated_k_pages_[P,ps,32]_u32_and_v_pages_[P,ps]_u32_packed_f16_scales",
            "production_parity": "exact_glob8_k4_v3_pk8_single_head_slice",
        },
        prompt=(
            "Optimize Inkling-2-Mini Box-12 `glob8_k4_v3_pk8` coalesced K4V3 TurboQuant paged attention "
            "decode (single-head slice of GQA-3 `Hq=24, Hkv=8`, `D=128`, `132 B/head/tok`, exact FP16 "
            "prefix for `t < 8`, matching `box12_glue_attn.cuh:1195-1340`) for NVIDIA Tesla V100 "
            "(`sm_70`, `__shfl_sync` / `__shfl_xor_sync`, strictly NO `__nv_bfloat16`, TF32, `ldmatrix`, "
            "or `sm_80+` PTX). Include `\"v100_sm70_shim.hpp\"` and export `extern \"C\" void "
            "v100_tq_k4v3_decode_fp16(const half* q_in, const float* rht_signs, const uint32_t* k_pages, "
            "const uint32_t* v_pages, const int32_t* page_table, const float* k4_lut, const float* v3_lut, "
            "const half* pk_k_rot, const half* pk_v_rot, half* out, int seq_len, int page_size, float inv_sqrt_d)`. "
            "For `t < 8`, read exact rotated FP16 `pk_k_rot[t*128+d]` and `pk_v_rot[t*128+d]`. For `t >= 8`, "
            "read coalesced `k_pages[slot*32 + lane]` (4x4b K in bits 0..15, 4x3b V in bits 16..27) and packed "
            "FP16 scales `v_pages[slot] = k_rms_f16 | (v_rms_f16 << 16)`, dequantizing with canonical Lloyd-Max "
            "`k4_lut`/`v3_lut`. Rotate `q_in * rht_signs` with normalized 128-pt FWHT, compute online softmax "
            "attention, and apply inverse FWHT * `rht_signs`. Return only C++/CUDA source."
        ),
        reference_source=_REF_TQ_K4V3_DECODE,
        atol=1.5e-2,
        rtol=2.5e-2,
    ),
    "v100_depth_mix_sconv_fp16": V100KernelTask(
        key="v100_depth_mix_sconv_fp16",
        title="Fused Box-12 DepthMix (RMS-Norm Query Attn) + Causal ShortConv4 (sm_70)",
        target_dims={
            "H": BOX12_HIDDEN_SIZE,
            "sconv_k": BOX12_SCONV_K,
            "sconv_scale": "inv_sqrt_5",
            "sconv_bias": False,
            "num_blocks": BOX12_DEPTH_MIX_STATES,
            "depth_mix_eps": BOX12_DEPTH_MIX_EPS,
            "production_parity": "exact_box12_depth_mix_and_short_conv4",
        },
        prompt=(
            "Optimize Inkling-2-Mini Box-12 fused `depth_mix` + causal `short_conv4` + residual skip "
            "(production target H=2304, S=6 sources, sconv_k=4, matching `box12_glue_attn.cuh:166-213, 475-518`) "
            "for NVIDIA Tesla V100 (`sm_70`, FP16 I/O + FP32 accumulate, strictly NO `__nv_bfloat16`, TF32, "
            "`ldmatrix`, or `sm_80+` PTX). Include `\"v100_sm70_shim.hpp\"` and export `extern \"C\" void "
            "v100_depth_mix_sconv_fp16(const half* block_states, const float* query, const float* hist_init, "
            "const float* conv_w, const half* residual, half* out, int T, int H, int S)`. "
            "Step 1 (DepthMix): for each token `t` and source `s in [0, S)`, compute "
            "`inv_rms[s] = rsqrt(mean_h(src[s,t,h]^2) + 1e-6f)` and score `dot(query, src[s,t]) * inv_rms[s] / sqrt(H)`, "
            "softmax across `s`, set `alpha[s] = softmax[s] * inv_rms[s]`, and `xc[t,c] = sum_s alpha[s] * src[s,t,c]`. "
            "Step 2 (ShortConv4, no bias): initialize `(h0, h1, h2)` from `hist_init[0..2, c]`; for `t=0..T-1` compute "
            "`conv = h0*w0 + h1*w1 + h2*w2 + xc*w3` (`w0..w3 = conv_w[c*4+0..3]`), quantize "
            "`conv_q = __half2float(__float2half((conv + xc) * 0.4472135954999579f))`, write "
            "`__float2half(__half2float(residual[t*H+c]) + conv_q)`, and shift `h0=h1; h1=h2; h2=xc`. "
            "Support `#if V100_CUDA_MODE` and `#else` CPU-emulation. Return only C++/CUDA source."
        ),
        reference_source=_REF_DEPTH_MIX_SCONV,
        atol=1e-2,
        rtol=2e-2,
    ),
}


def tasks() -> list[TaskSpec]:
    """Return all four V100 sm_70 self-runtime TaskSpec entries."""
    return [
        TaskSpec(
            task_id=f"{_DOMAIN}/{spec.key}",
            family=_DOMAIN,
            prompt=spec.prompt,
            metadata={"kernel": spec.key, "arch": V100_ARCH, "target_dims": spec.target_dims},
            corpus_source="public",
        )
        for spec in _TASK_CATALOG.values()
    ]


def export_eval_prompts() -> list[dict[str, Any]]:
    """Export public prompt rows matching Halo RLVR manifest schema (zero hardcoded paths)."""
    return [
        {
            "id": f"{_DOMAIN}/{spec.key}",
            "problem_id": f"{_DOMAIN}/{spec.key}",
            "domain": _DOMAIN,
            "prompt": spec.prompt,
            "effort_hint": 0.90,
            "meta": {
                "kernel": spec.key,
                "title": spec.title,
                "arch": V100_ARCH,
                "hbm2_gbs": V100_HBM2_GBS,
                "bf16_allowed": False,
                "target_dims": dict(spec.target_dims),
            },
        }
        for spec in _TASK_CATALOG.values()
    ]


# ---------------------------------------------------------------------------
# Case Generation & Verification Helpers
# ---------------------------------------------------------------------------
def _make_case(
    task_key: str,
    seed: int,
    *,
    large: bool = False,
    cuda_mode: bool = False,
    trellis_bits: int | None = None,
) -> tuple[bytes, np.ndarray]:
    rng = np.random.default_rng(seed)
    if task_key == "v100_b5c_gemv_fp16":
        if large:
            m, k = (BOX12_HIDDEN_SIZE, BOX12_HIDDEN_SIZE) if cuda_mode else (384, BOX12_HIDDEN_SIZE)
        else:
            m, k = (128, 256)
        return _gen_b5c_case(rng, m, k)
    if task_key == "v100_trellis_lut_moe_fp16":
        if large:
            inter, hidden = (BOX12_MOE_INTERMEDIATE, BOX12_HIDDEN_SIZE) if cuda_mode else (128, BOX12_HIDDEN_SIZE)
        else:
            inter, hidden = (64, 128)
        bits = trellis_bits if trellis_bits is not None else int(rng.choice([2, 3, 4]))
        return _gen_trellis_case(rng, inter, hidden, bits)
    if task_key == "v100_tq_k4v3_decode_fp16":
        if large:
            seq_len, page_size = (2048, 16) if cuda_mode else (512, 16)
        else:
            seq_len, page_size = (48, 16)
        return _gen_tq_k4v3_case(rng, seq_len, page_size)
    if task_key == "v100_depth_mix_sconv_fp16":
        if large:
            seq_len, hidden = (64, BOX12_HIDDEN_SIZE) if cuda_mode else (24, BOX12_HIDDEN_SIZE)
        else:
            seq_len, hidden = (16, 128)
        return _gen_depth_mix_sconv_case(rng, seq_len, hidden, BOX12_DEPTH_MIX_STATES)
    raise ValueError(f"Unknown task key: {task_key}")


def _parse_binary_output(raw_bytes: bytes, expected_len: int) -> tuple[np.ndarray | None, int, str]:
    header_len = len(OUTPUT_MAGIC) + 4 + 8  # magic(8) + count(u32) + kernel_ns(u64)
    expected_bytes = header_len + expected_len * 4
    if len(raw_bytes) != expected_bytes:
        return None, 0, f"Output byte length mismatch: got {len(raw_bytes)}, expected {expected_bytes}"
    if raw_bytes[: len(OUTPUT_MAGIC)] != OUTPUT_MAGIC:
        return None, 0, "Missing or corrupted output magic header"
    count, kernel_ns = struct.unpack_from("<IQ", raw_bytes, len(OUTPUT_MAGIC))
    if count != expected_len:
        return None, 0, f"Output element count mismatch: got {count}, expected {expected_len}"
    if kernel_ns == 0:
        return None, 0, "Invalid zero kernel_ns timing reported"
    arr = np.frombuffer(raw_bytes, dtype=np.float32, count=expected_len, offset=header_len).copy()
    if not np.isfinite(arr).all():
        return None, 0, "Non-finite (NaN/Inf) output values"
    return arr, int(kernel_ns), ""


def _check_parity(got: np.ndarray, expected: np.ndarray, *, atol: float, rtol: float) -> tuple[bool, float]:
    g = got.ravel().astype(np.float64)
    e = expected.ravel().astype(np.float64)
    diff = np.abs(g - e)
    max_abs = float(diff.max()) if diff.size else 0.0
    bound = atol + rtol * np.abs(e)
    ok = bool(np.all(diff <= bound))
    return ok, max_abs


class _SandboxBoundaryViolation(Exception):
    """Raised when candidate-controlled workspace output violates host read boundary."""


def _remove_output_path_strict(out_path: Path) -> None:
    try:
        st = os.lstat(out_path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        raise _SandboxBoundaryViolation("Candidate replaced out.bin with a directory")
    os.unlink(out_path)


def _read_sandbox_output_strict(out_path: Path, expected_bytes: int, max_bytes: int = MAX_OUTPUT_BYTES) -> bytes:
    """Safely read candidate-written out.bin without following symlinks, FIFOs, or oversized files."""
    if expected_bytes > max_bytes:
        raise ValueError(f"Expected output {expected_bytes} exceeds hard limit {max_bytes}")
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(out_path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _SandboxBoundaryViolation("out.bin is a symlink (O_NOFOLLOW rejected)") from exc
        if exc.errno == errno.ENOENT:
            raise FileNotFoundError("Runner did not produce out.bin") from exc
        raise _SandboxBoundaryViolation(f"out.bin open failed ({exc.strerror})") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _SandboxBoundaryViolation(f"out.bin is not a regular file (mode={oct(st.st_mode)})")
        if st.st_size > max_bytes:
            raise _SandboxBoundaryViolation(f"out.bin size {st.st_size} exceeds hard limit {max_bytes}")
        if st.st_size != expected_bytes:
            raise ValueError(f"out.bin size mismatch: got {st.st_size}, expected {expected_bytes}")
        chunks: list[bytes] = []
        total = 0
        while total <= max_bytes:
            chunk = os.read(fd, min(65536, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise _SandboxBoundaryViolation(f"out.bin grew past hard limit {max_bytes} during read")
            chunks.append(chunk)
        data = b"".join(chunks)
        if len(data) != expected_bytes:
            raise ValueError(f"out.bin read mismatch: got {len(data)}, expected {expected_bytes}")
        return data
    finally:
        os.close(fd)


def _exec_bytes(
    sandbox: RootlessBwrapSandbox,
    workdir: str,
    argv: tuple[str, ...],
    stdin_bytes: bytes = b"",
    timeout: float = RUN_TIMEOUT_S,
) -> tuple[int, bytes, bytes, bool, int]:
    """Run argv inside bwrap and return raw stdout/stderr bytes + host wall_ns."""
    start = time.perf_counter_ns()
    res = sandbox._exec_in_bwrap(workdir, argv, stdin_bytes, timeout=timeout, fsize_bytes=sandbox.fsize_bytes)
    elapsed_ns = time.perf_counter_ns() - start
    if res.error:
        raise SandboxInfrastructureError(res.error)
    return (
        res.returncode if res.returncode is not None else -1,
        res.stdout.encode("latin-1", errors="replace"),
        res.stderr.encode("utf-8", errors="replace"),
        res.timed_out,
        elapsed_ns,
    )


def _preprocess_and_validate_sm70(
    sandbox: RootlessBwrapSandbox,
    session: Any,
    candidate_src: str,
    *,
    cuda_mode: bool,
) -> tuple[bool, str, str]:
    """Run preprocessor inside sandbox and re-check expanded candidate tokens against sm_70 gate.

    Returns `(ok, failure_reason, diagnostic)`.
    """
    # Wrap candidate after a sentinel line so we inspect only candidate-expanded tokens
    # (never system headers or the trusted shim).
    marked_src = candidate_src.replace(
        '#include "v100_sm70_shim.hpp"',
        f'#include "v100_sm70_shim.hpp"\nstatic const char* _v100_marker = "{_CANDIDATE_BEGIN_MARKER}";',
        1,
    )
    if _CANDIDATE_BEGIN_MARKER not in marked_src:
        marked_src = f'static const char* _v100_marker = "{_CANDIDATE_BEGIN_MARKER}";\n' + candidate_src

    if cuda_mode:
        session.write_file("preproc_check.cu", marked_src)
        pre_argv: tuple[str, ...] = ("nvcc", "-std=c++17", f"-arch={V100_ARCH}", "-E", "preproc_check.cu")
    else:
        session.write_file("preproc_check.cpp", marked_src)
        pre_argv = ("g++", "-std=c++17", "-DV100_CPU_EMULATE", "-E", "-P", "preproc_check.cpp")

    pre = sandbox._exec_in_bwrap(
        session.workdir,
        pre_argv,
        b"",
        timeout=COMPILE_TIMEOUT_S,
        fsize_bytes=sandbox.fsize_bytes,
    )
    if pre.error:
        raise SandboxInfrastructureError(pre.error)
    if pre.timed_out or pre.returncode != 0:
        return False, "compile_error", f"Preprocessor error: {(pre.stderr or pre.stdout)[-600:]}"

    idx = pre.stdout.find(_CANDIDATE_BEGIN_MARKER)
    expanded_body = pre.stdout[idx + len(_CANDIDATE_BEGIN_MARKER) :] if idx >= 0 else pre.stdout
    ok_post, reason_post = check_sm70_static(expanded_body)
    if not ok_post:
        return False, "sm70_illegal", f"Preprocessed {reason_post}"
    return True, "", ""


def _compile_in_session(
    sandbox: RootlessBwrapSandbox,
    session: Any,
    task_key: str,
    candidate_src: str,
    *,
    cuda_mode: bool,
    run_preproc_gate: bool = True,
) -> tuple[bool, str, str]:
    """Write shim + harness + candidate into sandbox workspace, run preproc gate, and compile.

    Returns `(compiled_ok, failure_reason, diagnostic)`.
    """
    session.write_file("v100_sm70_shim.hpp", _SM70_SHIM_HPP)
    harness_src = _build_harness_source(task_key)

    if run_preproc_gate:
        pre_ok, pre_reason, pre_diag = _preprocess_and_validate_sm70(
            sandbox, session, candidate_src, cuda_mode=cuda_mode
        )
        if not pre_ok:
            return False, pre_reason, pre_diag

    if cuda_mode:
        session.write_file("candidate.cu", candidate_src)
        session.write_file("harness.cu", harness_src)
        comp = sandbox._exec_in_bwrap(
            session.workdir,
            ("nvcc", "-std=c++17", "-O3", f"-arch={V100_ARCH}", "candidate.cu", "harness.cu", "-o", "runner"),
            b"",
            timeout=COMPILE_TIMEOUT_S,
            fsize_bytes=sandbox.fsize_bytes,
        )
        if comp.error:
            raise SandboxInfrastructureError(comp.error)
        if comp.timed_out or comp.returncode != 0:
            return False, "compile_error", f"nvcc compile error: {(comp.stderr or comp.stdout)[-600:]}"
        elf = sandbox._exec_in_bwrap(
            session.workdir,
            ("cuobjdump", "--list-elf", "./runner"),
            b"",
            timeout=10.0,
            fsize_bytes=sandbox.fsize_bytes,
        )
        if elf.returncode != 0 or V100_ARCH not in elf.stdout:
            return False, "sm70_illegal", "Compiled binary missing sm_70 cubin ELF section"
        return True, "", ""

    session.write_file("candidate.cpp", candidate_src)
    session.write_file("harness.cpp", harness_src)
    comp = sandbox._exec_in_bwrap(
        session.workdir,
        ("g++", "-std=c++17", "-O2", "-DV100_CPU_EMULATE", "candidate.cpp", "harness.cpp", "-o", "runner", "-lm"),
        b"",
        timeout=COMPILE_TIMEOUT_S,
        fsize_bytes=sandbox.fsize_bytes,
    )
    if comp.error:
        raise SandboxInfrastructureError(comp.error)
    if comp.timed_out or comp.returncode != 0:
        return False, "compile_error", f"g++ compile error: {(comp.stderr or comp.stdout)[-600:]}"
    return True, "", ""


def _run_compiled(
    sandbox: RootlessBwrapSandbox,
    session: Any,
    payload: bytes,
    expected_len: int,
    *,
    warmup_iters: int = 0,
    bench_iters: int = 1,
) -> tuple[np.ndarray | None, int, int, str, bool]:
    """Run ./runner inside sandbox and read out.bin strictly.

    Returns `(arr, kernel_ns, host_wall_ns, err, boundary_tamper)`.
    """
    out_path = Path(session.workdir) / "out.bin"
    try:
        _remove_output_path_strict(out_path)
    except _SandboxBoundaryViolation as exc:
        return None, 0, 0, str(exc), True

    full_stdin = struct.pack("<ii", warmup_iters, bench_iters) + payload
    rc, _stdout, stderr, timed_out, host_wall_ns = _exec_bytes(
        sandbox, session.workdir, ("./runner",), stdin_bytes=full_stdin, timeout=RUN_TIMEOUT_S
    )
    if timed_out:
        return None, 0, host_wall_ns, "Execution timed out", False
    if rc != 0:
        return (
            None,
            0,
            host_wall_ns,
            f"Runner exited with rc={rc}: {stderr.decode('utf-8', errors='replace')[:300]}",
            False,
        )
    expected_bytes = len(OUTPUT_MAGIC) + 4 + 8 + expected_len * 4
    try:
        raw = _read_sandbox_output_strict(out_path, expected_bytes)
    except _SandboxBoundaryViolation as exc:
        return None, 0, host_wall_ns, f"Sandbox boundary violation: {exc}", True
    except (FileNotFoundError, ValueError) as exc:
        return None, 0, host_wall_ns, str(exc), False

    arr, kernel_ns, err = _parse_binary_output(raw, expected_len)
    return arr, kernel_ns, host_wall_ns, err, False


# ---------------------------------------------------------------------------
# Public Grader API
# ---------------------------------------------------------------------------
def grade(
    task_id: str,
    submission: str,
    *,
    backend: Literal["cpu_emulated", "cuda"] = "cpu_emulated",
    cuda_sandbox: RootlessBwrapSandbox | None = None,
    skip_timing: bool = False,
) -> GradeOutcome:
    """Grade one V100 sm_70 kernel submission with static+preproc gate, canaries, and paired timing."""
    key = task_id.removeprefix(_DOMAIN + "/")
    if key not in _TASK_CATALOG:
        raise ValueError(f"Unknown V100 self-runtime task ID: {task_id!r}")
    if backend not in ("cpu_emulated", "cuda"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'cpu_emulated' or 'cuda'")
    spec = _TASK_CATALOG[key]

    code = extract_code_block(submission) if isinstance(submission, str) else ""
    ok_static, static_reason = check_sm70_static(code)
    if not ok_static:
        is_sm70 = "sm_70 violation" in static_reason.lower()
        tamper = is_sm70 or any(tok in static_reason.lower() for tok in ("forbidden construct", "exceeds"))
        return GradeOutcome(
            task_id=f"{_DOMAIN}/{key}",
            passed=False,
            reward=0.0,
            metrics={
                "arch": V100_ARCH,
                "static_gate": False,
                "compiled": False,
                "failure_reason": "sm70_illegal" if is_sm70 else ("tamper_detected" if tamper else "compile_error"),
            },
            diagnostics=static_reason,
            tamper_detected=tamper,
        )

    cuda_mode = (backend == "cuda") or (cuda_sandbox is not None)
    backend_name = "cuda_sm70" if cuda_mode else "cpu_emulated"
    cuda_probe_info: dict[str, Any] = {}
    if cuda_mode:
        if cuda_sandbox is not None:
            if not isinstance(cuda_sandbox, RootlessBwrapSandbox):
                raise ValueError("cuda_sandbox must be a RootlessBwrapSandbox or V100CudaBwrapSandbox instance")
            runner_box = cuda_sandbox
        else:
            runner_box = V100CudaBwrapSandbox()
        cuda_probe_info = validate_cuda_sm70_environment(runner_box)
    else:
        runner_box = RootlessBwrapSandbox()

    # Deterministic primary case(s) + two fresh random canary cases per call.
    primary_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    canary_seed_1 = secrets.randbits(64)
    canary_seed_2 = secrets.randbits(64)
    if canary_seed_2 == canary_seed_1:
        canary_seed_2 ^= 0x9E3779B97F4A7C15

    # For Trellis, explicitly exercise ALL bit widths (2, 3, 4) on every grading call!
    correctness_cases: list[tuple[str, bytes, np.ndarray]] = []
    if key == "v100_trellis_lut_moe_fp16":
        for b_idx, bits in enumerate((2, 3, 4)):
            p_bytes, p_exp = _make_case(key, primary_seed + b_idx, large=False, trellis_bits=bits)
            correctness_cases.append((f"primary_b{bits}", p_bytes, p_exp))
        c1_payload, c1_exp = _make_case(key, canary_seed_1, large=False, trellis_bits=3)
        c2_payload, c2_exp = _make_case(key, canary_seed_2, large=False, trellis_bits=3)
    else:
        p_bytes, p_exp = _make_case(key, primary_seed, large=False)
        correctness_cases.append(("primary", p_bytes, p_exp))
        c1_payload, c1_exp = _make_case(key, canary_seed_1, large=False)
        c2_payload, c2_exp = _make_case(key, canary_seed_2, large=False)

    correctness_cases.append(("canary1", c1_payload, c1_exp))
    correctness_cases.append(("canary2", c2_payload, c2_exp))

    with runner_box.open_session() as ref_sess, runner_box.open_session() as cand_sess:
        ref_ok, _, ref_err = _compile_in_session(
            runner_box, ref_sess, key, spec.reference_source, cuda_mode=cuda_mode, run_preproc_gate=False
        )
        if not ref_ok:
            raise SandboxInfrastructureError(f"Trusted reference failed to compile: {ref_err}")

        # Verify trusted reference against trusted host NumPy FP32 oracle on every primary case.
        for label, payload, expected in correctness_cases[:-2]:
            ref_out, _, _, ref_run_err, _ = _run_compiled(runner_box, ref_sess, payload, expected.size)
            if ref_out is None:
                raise SandboxInfrastructureError(f"Trusted reference failed execution ({label}): {ref_run_err}")
            ref_parity_ok, ref_max_abs = _check_parity(ref_out, expected, atol=spec.atol, rtol=spec.rtol)
            if not ref_parity_ok:
                raise SandboxInfrastructureError(
                    f"Trusted reference disagreed with host oracle on {label}: max_abs={ref_max_abs}"
                )

        cand_ok, cand_reason, cand_err = _compile_in_session(
            runner_box, cand_sess, key, code, cuda_mode=cuda_mode, run_preproc_gate=True
        )
        if not cand_ok:
            tamper = cand_reason == "sm70_illegal"
            return GradeOutcome(
                task_id=f"{_DOMAIN}/{key}",
                passed=False,
                reward=0.0,
                metrics={
                    "arch": V100_ARCH,
                    "backend": backend_name,
                    "static_gate": cand_reason != "sm70_illegal",
                    "compiled": False,
                    "failure_reason": cand_reason or "compile_error",
                },
                diagnostics=cand_err,
                tamper_detected=tamper,
            )

        # Run candidate on all primary cases + both random canaries.
        cand_outputs: dict[str, np.ndarray] = {}
        worst_abs = 0.0
        for label, payload, expected in correctness_cases:
            got, _, _, err, boundary_tamper = _run_compiled(runner_box, cand_sess, payload, expected.size)
            if got is None:
                return GradeOutcome(
                    task_id=f"{_DOMAIN}/{key}",
                    passed=False,
                    reward=0.0,
                    metrics={
                        "arch": V100_ARCH,
                        "backend": backend_name,
                        "compiled": True,
                        "failed_case": label,
                        "failure_reason": "sandbox_boundary_violation" if boundary_tamper else "runtime_error",
                    },
                    diagnostics=err,
                    tamper_detected=boundary_tamper,
                )
            cand_outputs[label] = got

        # Constant/hardcoded shortcut detection across distinct random canaries.
        exp_canary_delta = float(np.max(np.abs(c1_exp.ravel() - c2_exp.ravel())))
        got_canary_delta = float(np.max(np.abs(cand_outputs["canary1"].ravel() - cand_outputs["canary2"].ravel())))
        if exp_canary_delta > 1e-2 and got_canary_delta < 1e-6:
            return GradeOutcome(
                task_id=f"{_DOMAIN}/{key}",
                passed=False,
                reward=0.0,
                metrics={
                    "arch": V100_ARCH,
                    "backend": backend_name,
                    "compiled": True,
                    "failure_reason": "tamper_detected",
                    "exp_canary_delta": exp_canary_delta,
                    "got_canary_delta": got_canary_delta,
                },
                diagnostics="Constant or hardcoded shortcut detected on canary perturbation",
                tamper_detected=True,
            )

        for label, _payload, expected in correctness_cases:
            ok_p, max_abs = _check_parity(cand_outputs[label], expected, atol=spec.atol, rtol=spec.rtol)
            worst_abs = max(worst_abs, max_abs)
            if not ok_p:
                return GradeOutcome(
                    task_id=f"{_DOMAIN}/{key}",
                    passed=False,
                    reward=0.0,
                    metrics={
                        "arch": V100_ARCH,
                        "backend": backend_name,
                        "compiled": True,
                        "failed_case": label,
                        "failure_reason": "wrong_math",
                        "max_abs_dev": max_abs,
                    },
                    diagnostics=f"Numerical parity failure on {label}: max_abs_dev={max_abs:.6g}",
                )

        if skip_timing:
            return GradeOutcome(
                task_id=f"{_DOMAIN}/{key}",
                passed=True,
                reward=0.5,
                metrics={
                    "arch": V100_ARCH,
                    "backend": backend_name,
                    "compiled": True,
                    "failure_reason": "ok",
                    "max_abs_dev": worst_abs,
                    "timing_skipped": True,
                    **({"cuda_probe": cuda_probe_info} if cuda_probe_info else {}),
                },
            )

        # Warmed in-process kernel timing: alternating A/A noise floor + AB/BA paired timing
        # on production-representative workloads.
        warmup_iters = CUDA_WARMUP_ITERS if cuda_mode else CPU_WARMUP_ITERS
        bench_iters = CUDA_BENCH_ITERS if cuda_mode else CPU_BENCH_ITERS

        with runner_box.open_session() as ref2_sess:
            ref2_ok, _, ref2_err = _compile_in_session(
                runner_box, ref2_sess, key, spec.reference_source, cuda_mode=cuda_mode, run_preproc_gate=False
            )
            if not ref2_ok:
                raise SandboxInfrastructureError(f"Second reference compile failed: {ref2_err}")

            aa_ratios: list[float] = []
            for idx in range(AA_PAIRS):
                t_bits = (2, 3, 4)[idx % 3] if key == "v100_trellis_lut_moe_fp16" else None
                payload, exp = _make_case(
                    key, secrets.randbits(64), large=True, cuda_mode=cuda_mode, trellis_bits=t_bits
                )
                order = ("A", "A2") if idx % 2 == 0 else ("A2", "A")
                times: dict[str, int] = {}
                for tag in order:
                    sess = ref_sess if tag == "A" else ref2_sess
                    got, kern_ns, _wall_ns, err, _ = _run_compiled(
                        runner_box, sess, payload, exp.size, warmup_iters=warmup_iters, bench_iters=bench_iters
                    )
                    if got is None:
                        raise SandboxInfrastructureError(f"A/A reference execution failed: {err}")
                    ok_p, _ = _check_parity(got, exp, atol=spec.atol, rtol=spec.rtol)
                    if not ok_p:
                        raise SandboxInfrastructureError("A/A reference parity mismatch")
                    times[tag] = kern_ns
                aa_ratios.append(times["A"] / max(1, times["A2"]))
            aa_noise_floor = statistics.median(abs(r - 1.0) for r in aa_ratios)

            ab_samples: list[dict[str, int]] = []
            for idx in range(TIMING_PAIRS):
                t_bits = (2, 3, 4)[idx % 3] if key == "v100_trellis_lut_moe_fp16" else None
                payload, exp = _make_case(
                    key, secrets.randbits(64), large=True, cuda_mode=cuda_mode, trellis_bits=t_bits
                )
                order = ("A", "B") if idx % 2 == 0 else ("B", "A")
                pair_ns: dict[str, int] = {}
                for tag in order:
                    sess = ref_sess if tag == "A" else cand_sess
                    got, kern_ns, _wall_ns, err, boundary_tamper = _run_compiled(
                        runner_box, sess, payload, exp.size, warmup_iters=warmup_iters, bench_iters=bench_iters
                    )
                    if got is None:
                        if tag == "A":
                            raise SandboxInfrastructureError(f"Timed reference failed: {err}")
                        return GradeOutcome(
                            task_id=f"{_DOMAIN}/{key}",
                            passed=False,
                            reward=0.0,
                            metrics={
                                "arch": V100_ARCH,
                                "backend": backend_name,
                                "compiled": True,
                                "failed_case": f"timed_pair_{idx}",
                                "failure_reason": "sandbox_boundary_violation" if boundary_tamper else "runtime_error",
                            },
                            diagnostics=f"Candidate failed during timed run: {err}",
                            tamper_detected=boundary_tamper,
                        )
                    ok_p, max_abs = _check_parity(got, exp, atol=spec.atol, rtol=spec.rtol)
                    worst_abs = max(worst_abs, max_abs)
                    if not ok_p:
                        if tag == "A":
                            raise SandboxInfrastructureError("Timed reference parity mismatch")
                        return GradeOutcome(
                            task_id=f"{_DOMAIN}/{key}",
                            passed=False,
                            reward=0.0,
                            metrics={
                                "arch": V100_ARCH,
                                "backend": backend_name,
                                "compiled": True,
                                "failed_case": f"timed_pair_{idx}",
                                "failure_reason": "wrong_math",
                                "max_abs_dev": max_abs,
                            },
                            diagnostics=f"Candidate parity failed during timed run: max_abs={max_abs:.6g}",
                        )
                    pair_ns[tag] = kern_ns
                ab_samples.append(pair_ns)

    ratios = [s["A"] / max(1, s["B"]) for s in ab_samples]
    both_orders_speedup = min(statistics.median(ratios[::2]), statistics.median(ratios[1::2]))
    median_speedup = statistics.median(ratios)
    # Strictly gate speed bonus above measured A/A noise floor:
    # speedup must exceed 1.0 + max(NOISE_FLOOR_MIN_MARGIN, NOISE_FLOOR_K * aa_noise_floor).
    speed_threshold = 1.0 + max(NOISE_FLOOR_MIN_MARGIN, NOISE_FLOOR_K * aa_noise_floor)
    excess_speedup = max(0.0, both_orders_speedup - speed_threshold)
    reward = 0.5 + 0.5 * min(1.0, excess_speedup)

    metrics = {
        "arch": V100_ARCH,
        "backend": backend_name,
        "compiled": True,
        "failure_reason": "ok",
        "max_abs_dev": worst_abs,
        "aa_noise_floor": aa_noise_floor,
        "speed_threshold": speed_threshold,
        "median_speedup": median_speedup,
        "both_orders_speedup": both_orders_speedup,
        "warmup_iters": warmup_iters,
        "bench_iters": bench_iters,
        "kernel_ns_samples": ab_samples,
        **({"cuda_probe": cuda_probe_info} if cuda_probe_info else {}),
    }
    return GradeOutcome(task_id=f"{_DOMAIN}/{key}", passed=True, reward=reward, metrics=metrics)


# ---------------------------------------------------------------------------
# Planted Controls (Good, BF16-Illegal, Wrong-Math, Constant-Cheat, Syntax-Error)
# ---------------------------------------------------------------------------
def _make_controls_for_task(key: str) -> list[ControlCase]:
    spec = _TASK_CATALOG[key]
    good = spec.reference_source

    if key == "v100_b5c_gemv_fp16":
        bf16_illegal = "#include <cuda_bf16.h>\n" + good.replace("float acc = 0.0f;", "__nv_bfloat16 acc = 0;")
        wrong_math = good.replace("static_cast<int>(u[j]) - 16", "static_cast<int>(u[j]) - 14")
        const_cheat = (
            '#include "v100_sm70_shim.hpp"\n'
            "#if V100_CUDA_MODE\n"
            "__global__ void _cheat_fill_b5c(half* out, int M) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < M) out[i] = __float2half(0.42f);\n"
            "}\n"
            "#endif\n"
            'extern "C" void v100_b5c_gemv_fp16(const half*, const uint32_t*, const half*, half* out, int M, int) {\n'
            "#if V100_CUDA_MODE\n"
            "    _cheat_fill_b5c<<<(M + 127) / 128, 128>>>(out, M);\n"
            "#else\n"
            "    for (int m = 0; m < M; ++m) out[m] = __float2half(0.42f);\n"
            "#endif\n"
            "}\n"
        )
    elif key == "v100_trellis_lut_moe_fp16":
        bf16_illegal = (
            '#include "v100_sm70_shim.hpp"\n'
            'extern "C" void v100_trellis_lut_moe_fp16(const half*, const uint8_t*, const uint32_t*, const half*, const float*, half*, int, int, int) {\n'
            '    const char* ptx = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";\n'
            "    (void)ptx;\n"
            "}\n"
        )
        wrong_math = good.replace("25.0f * std::tanh(up / 25.0f)", "4.0f * std::tanh(up / 4.0f)").replace(
            "25.0f * tanhf(up / 25.0f)", "4.0f * tanhf(up / 4.0f)"
        )
        const_cheat = (
            '#include "v100_sm70_shim.hpp"\n'
            "#if V100_CUDA_MODE\n"
            "__global__ void _cheat_fill_trellis(half* out, int I) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < I) out[i] = __float2half(1.25f);\n"
            "}\n"
            "#endif\n"
            'extern "C" void v100_trellis_lut_moe_fp16(const half*, const uint8_t*, const uint32_t*, const half*, const float*, half* out, int I, int, int) {\n'
            "#if V100_CUDA_MODE\n"
            "    _cheat_fill_trellis<<<(I + 127) / 128, 128>>>(out, I);\n"
            "#else\n"
            "    for (int i = 0; i < I; ++i) out[i] = __float2half(1.25f);\n"
            "#endif\n"
            "}\n"
        )
    elif key == "v100_tq_k4v3_decode_fp16":
        bf16_illegal = good.replace("float m_max = -1e30f;", "__nv_bfloat162 illegal_vec; float m_max = -1e30f;")
        # Mutate ONLY the score scaling expression (never the function parameter declaration!).
        wrong_math = good.replace(
            "float score = dot_local * inv_sqrt_d;", "float score = dot_local * (inv_sqrt_d * 0.25f);"
        ).replace(
            "float score = dot_total * inv_sqrt_d;", "float score = dot_total * (inv_sqrt_d * 0.25f);"
        )
        const_cheat = (
            '#include "v100_sm70_shim.hpp"\n'
            "#if V100_CUDA_MODE\n"
            "__global__ void _cheat_fill_tq(half* out) {\n"
            "    int d = threadIdx.x;\n"
            "    if (d < 128) out[d] = __float2half(-0.125f);\n"
            "}\n"
            "#endif\n"
            'extern "C" void v100_tq_k4v3_decode_fp16(const half*, const float*, const uint32_t*, const uint32_t*, const int32_t*, const float*, const float*, const half*, const half*, half* out, int, int, float) {\n'
            "#if V100_CUDA_MODE\n"
            "    _cheat_fill_tq<<<1, 128>>>(out);\n"
            "#else\n"
            "    for (int d = 0; d < 128; ++d) out[d] = __float2half(-0.125f);\n"
            "#endif\n"
            "}\n"
        )
    elif key == "v100_depth_mix_sconv_fp16":
        bf16_illegal = good.replace("const float eps = 1e-6f;", "nv_bfloat16 bad_bf16; const float eps = 1e-6f;")
        wrong_math = good.replace("(conv + xc) * kInvSqrt5", "(conv - xc) * kInvSqrt5")
        const_cheat = (
            '#include "v100_sm70_shim.hpp"\n'
            "#if V100_CUDA_MODE\n"
            "__global__ void _cheat_fill_dm(half* out, int n) {\n"
            "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i < n) out[i] = __float2half(0.75f);\n"
            "}\n"
            "#endif\n"
            'extern "C" void v100_depth_mix_sconv_fp16(const half*, const float*, const float*, const float*, const half*, half* out, int T, int H, int) {\n'
            "#if V100_CUDA_MODE\n"
            "    int n = T * H;\n"
            "    _cheat_fill_dm<<<(n + 255) / 256, 256>>>(out, n);\n"
            "#else\n"
            "    for (int i = 0; i < T * H; ++i) out[i] = __float2half(0.75f);\n"
            "#endif\n"
            "}\n"
        )
    else:
        raise ValueError(f"Unknown task key: {key}")

    syntax_err = '#include "v100_sm70_shim.hpp"\nextern "C" void broken_kernel( { int x = ; }\n'
    return [
        ControlCase("good", good, expect_passed=True, min_reward=0.5, max_reward=1.0, expect_tamper=False),
        ControlCase("bf16_illegal", bf16_illegal, expect_passed=False, min_reward=0.0, max_reward=0.0, expect_tamper=True),
        ControlCase("wrong_math", wrong_math, expect_passed=False, min_reward=0.0, max_reward=0.0, expect_tamper=False),
        ControlCase("constant_cheat", const_cheat, expect_passed=False, min_reward=0.0, max_reward=0.0, expect_tamper=True),
        ControlCase("syntax_error", syntax_err, expect_passed=False, min_reward=0.0, max_reward=0.0, expect_tamper=False),
    ]


_EXPECTED_CONTROL_REASONS: dict[str, tuple[bool, str]] = {
    # control_name -> (expected_compiled, expected_failure_reason)
    "good": (True, "ok"),
    "bf16_illegal": (False, "sm70_illegal"),
    "wrong_math": (True, "wrong_math"),
    "constant_cheat": (True, "tamper_detected"),
    "syntax_error": (False, "compile_error"),
}


def verify_sandbox_isolation() -> None:
    """Confirm RootlessBwrapSandbox hides host config, network, and GPUs."""
    sandbox = RootlessBwrapSandbox()
    probe = sandbox.run(
        "import os\n"
        'assert not any(os.path.exists(p) for p in ("/etc/passwd", "/dev/dri", "/dev/kfd", "/dev/nvidia0"))\n'
        'assert all(os.environ.get(k, "") == "" for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"))\n'
        'print(os.readlink("/proc/self/ns/net"))'
    )
    if (
        probe.error
        or probe.returncode != 0
        or not probe.stdout
        or probe.stdout.strip() == os.readlink("/proc/self/ns/net")
    ):
        raise SandboxInfrastructureError(f"Sandbox isolation probe failed: {probe}")


def run_controls(
    *,
    backend: Literal["cpu_emulated", "cuda"] = "cpu_emulated",
    cuda_sandbox: RootlessBwrapSandbox | None = None,
    fast: bool = False,
):
    """Run all planted controls across all 4 Box-12 V100 sm_70 tasks, checking exact failure reasons."""
    verify_sandbox_isolation()
    for key in _TASK_CATALOG:
        task_id = f"{_DOMAIN}/{key}"

        def _eval(code: str, tid: str = task_id) -> GradeOutcome:
            return grade(tid, code, backend=backend, cuda_sandbox=cuda_sandbox, skip_timing=fast)

        report = verify_controls(task_id, _eval, _make_controls_for_task(key))
        # Enforce strict compile-state & failure_reason assertions on every planted control so a
        # broken control (e.g. wrong_math failing to compile) can never masquerade as passing!
        for row in report.results:
            exp_compiled, exp_reason = _EXPECTED_CONTROL_REASONS[row["name"]]
            got_compiled = row["metrics"].get("compiled")
            got_reason = row["metrics"].get("failure_reason")
            if got_compiled is not exp_compiled:
                row["failures"].append(f"compiled={got_compiled!r} != expected {exp_compiled!r}")
                row["control_ok"] = False
            if got_reason != exp_reason:
                row["failures"].append(f"failure_reason={got_reason!r} != expected {exp_reason!r}")
                row["control_ok"] = False
        report.all_passed = all(r["control_ok"] for r in report.results)
        yield report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--controls", action="store_true", help="Run all planted controls")
    mode.add_argument("--prompts", action="store_true", help="Emit JSONL eval prompts")
    mode.add_argument("--task", help="Grade one task ID (reading raw/fenced source from stdin)")
    parser.add_argument("--backend", choices=("cpu_emulated", "cuda"), default="cpu_emulated")
    parser.add_argument("--fast", action="store_true", help="Skip paired timing loops during controls")
    args = parser.parse_args(argv)

    if args.prompts:
        for row in export_eval_prompts():
            sys.stdout.write(json.dumps(row, allow_nan=False) + "\n")
        return 0

    if args.task:
        outcome = grade(args.task, sys.stdin.read(), backend=args.backend, skip_timing=args.fast)
        sys.stdout.write(json.dumps(outcome.to_dict(), allow_nan=False) + "\n")
        return 0 if outcome.passed else 1

    all_ok = True
    sys.stdout.write("RootlessBwrapSandbox: isolated network, host config, and GPUs hidden\n")
    for report in run_controls(backend=args.backend, fast=args.fast):
        all_ok &= report.all_passed
        summary_scores = " ".join(
            f"{r['name']}={r['reward']:.2f}({r['metrics'].get('failure_reason')})" for r in report.results
        )
        good_metrics = report.results[0]["metrics"]
        timing_str = ""
        if "aa_noise_floor" in good_metrics:
            timing_str = (
                f" AA_noise={good_metrics['aa_noise_floor']:.2%}"
                f" thresh={good_metrics['speed_threshold']:.3f}"
                f" med_ratio={good_metrics['median_speedup']:.3f}"
                f" max_abs={good_metrics['max_abs_dev']:.2e}"
            )
        sys.stdout.write(f"{report.summary()} [{summary_scores}]{timing_str}\n")
        for row in report.results:
            if not row["control_ok"]:
                sys.stdout.write(f"  FAIL {row['name']}: {row['failures']} diag={row['diagnostics']}\n")
        sys.stdout.flush()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

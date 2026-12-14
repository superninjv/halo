# SPDX-License-Identifier: Apache-2.0
"""Dual-target CUDA + ROCm HIP Native Wave32 Backend & Graph-Captured Runner.

Uses `csrc/box12_native.cu` via a zero-ABI-mismatch `extern "C"` shared library (`libbox12_native_<arch>_<hash>.so`):
  - Auto-builds for `gfx1200` (`hipcc`) or `sm_120` / host SM (`nvcc`) with zero hardcoded paths.
  - Packs all 24 layers + unembed + FP16 Trellis LUTs + `[128]` expert metadata structs into ONE
    256B-aligned `ByteArena` (`<= 9.45 GB` VRAM, zero extra bytes vs raw safetensors!).
  - Runs the full 48-visit Inkling-2-Mini forward pass with ZERO host syncs, direct sliding-ring
    GQA-3 attention, native Wave32 `glob8_k4_v3_pk8` paged global attention, deduplicated batched
    Trellis MoE, and NVIDIA CUDA Graph capture for single-stream and multi-stream decode.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import native_plan
from .arena import ByteArena, MappedHostArena
from .config import Inkling2Config
from .device import detect_device
from .kv_cache import (
    LAZY_TQ_EAGER_BYTES,
    Box12KVCache,
    SharedTQPagePool,
    make_lazy_tq_pool,
    tq_global_bytes_per_token,
)
from .loader import _detect_fit_tag_and_dense, _read_st_header, _sha256_table_bytes
from .model import (
    PREFILL_CHUNK_TOKENS,
    LoopDraftStats,  # noqa: F401 - retained for callers importing the old native API
)



def _has_exact_repetition_loop(
    seq: list[int],
    *,
    min_tokens: int = 4096,
    max_period: int = 512,
    min_span: int = 2048,
    min_repeats: int = 8,
) -> int:
    """Return repeating period p in [1..max_period] iff the trailing >= max(min_span, min_repeats*p)
    tokens are a 100% byte-identical periodic cycle; otherwise return 0."""
    n = len(seq)
    if n < min_tokens:
        return 0
    window = min(n, max(min_span, min_repeats * max_period))
    tail = seq[n - window :]
    m = len(tail)
    last = tail[-1]
    for p in range(1, max_period + 1):
        if tail[m - 1 - p] != last:
            continue
        if tail[m - 1 - 2 * p] != last or tail[m - 1 - 3 * p] != last:
            continue
        span = max(min_span, min_repeats * p)
        if span > m:
            continue
        if tail[m - span : m - p] == tail[m - span + p : m]:
            return p
    return 0

class _TrellisExpertMeta(ctypes.Structure):
    _fields_ = [
        ("words", ctypes.c_uint64),
        ("starts", ctypes.c_uint64),
        ("scale", ctypes.c_float),
        ("bits", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 3),
    ]


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def _build_or_load_native_lib(device: torch.device) -> ctypes.CDLL:
    pkg_root = Path(__file__).resolve().parent.parent
    csrc_dir = pkg_root / "csrc"
    build_dir = pkg_root / ".build"
    build_dir.mkdir(parents=True, exist_ok=True)
    src_files = [
        csrc_dir / "compat.cuh",
        csrc_dir / "box12_plan.cuh",
        csrc_dir / "box12_gemm.cuh",
        csrc_dir / "box12_trellis_mma.cuh",
        csrc_dir / "box12_b5c_mma.cuh",
        csrc_dir / "box12_glue_attn.cuh",
        csrc_dir / "box12_dspark.cuh",
        csrc_dir / "box12_unpack_tc.cuh",
        csrc_dir / "box12_megakernel.cuh",
        csrc_dir / "box12_dspark_mega.cuh",
        csrc_dir / "box12_native.cu",
    ]
    is_hip = getattr(torch.version, "hip", None) is not None
    if is_hip:
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    else:
        major, minor = torch.cuda.get_device_capability(device)
        arch = f"sm_{major}{minor}"
    # Shared build directories can move between GPUs. Timestamps can't identify
    # either the target ISA or a copied, older source with a different plan ABI.
    digest = hashlib.sha256()
    for src in src_files:
        digest.update(src.read_bytes())
    so_path = build_dir / f"libbox12_native_{arch}_{digest.hexdigest()[:16]}.so"
    if so_path in _LIB_CACHE:
        return _LIB_CACHE[so_path]
    if not so_path.exists():
        # Publish only a complete link, even when two workers build on startup.
        with tempfile.TemporaryDirectory(dir=build_dir) as work:
            output = Path(work) / so_path.name
            if is_hip:
                rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
                hipcc = shutil.which("hipcc") or f"{rocm_path}/bin/hipcc"
                clangxx = f"{rocm_path}/lib/llvm/bin/clang++"
                obj_path = Path(work) / "box12_native.o"
                subprocess.run(
                    [
                        hipcc, "-Werror", "-O3", "-std=c++17", f"--offload-arch={arch}",
                        f"-I{rocm_path}/include", "-fno-math-errno", "-fopenmp",
                        "-mllvm", "-amdgpu-sched-strategy=max-memory-clause",
                        "-c", "-fPIC", "-x", "hip", "-o", str(obj_path),
                        str(csrc_dir / "box12_native.cu"),
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        clangxx, "-shared", "-fPIC", "-fopenmp",
                        f"-Wl,-rpath,{rocm_path}/lib/llvm/lib",
                        "-Wl,--allow-shlib-undefined",
                        "-o", str(output), str(obj_path),
                    ],
                    check=True,
                )
            else:
                nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
                subprocess.run(
                    [
                        nvcc, "-O3", "-std=c++17", f"-arch={arch}",
                        *(["-DBOX12_TURING_BATCH"] if arch == "sm_75" else []),
                        "--use_fast_math", "-Xcompiler", "-fPIC,-fopenmp", "-shared",
                        "-o", str(output), str(csrc_dir / "box12_native.cu"), "-lgomp",
                    ],
                    check=True,
                )
            output.replace(so_path)

    if is_hip:
        hip_so = Path(torch.__file__).parent / "lib" / "libamdhip64.so"
        if hip_so.exists():
            ctypes.CDLL(str(hip_so), mode=ctypes.RTLD_GLOBAL)

    lib = ctypes.CDLL(str(so_path))
    vp, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.box12_swizzle_b5c_wave32_cpu.argtypes = [vp, vp, ci, ci, vp, vp]
    lib.box12_swizzle_trellis_packed_cpu.argtypes = [vp, ci, ci, ci, ci, vp]
    lib.box12_b5c_linear_launch.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cf, vp]
    lib.box12_b5c_linear_launch.restype = ci
    lib.box12_b5c_mma_linear_launch.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, cf, vp]
    lib.box12_b5c_mma_linear_launch.restype = ci
    lib.box12_b5c_mma_linear_sk4_launch.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, cf, vp]
    lib.box12_b5c_mma_linear_sk4_launch.restype = ci
    lib.box12_b5c_multi5_launch.argtypes = [vp, vp, vp, vp, ci] * 5 + [ci, ci, vp]
    lib.box12_b5c_multi5_launch.restype = ci
    lib.box12_router_topk8_launch.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, cf, vp]
    lib.box12_router_topk8_launch.restype = ci
    lib.box12_trellis_moe_part_launch.argtypes = [vp] * 9 + [ci] * 5 + [vp]
    lib.box12_trellis_moe_part_launch.restype = ci
    lib.box12_trellis_moe_dedup_full_launch.argtypes = [vp] * 14 + [ci, ci, ci, vp]
    lib.box12_trellis_moe_dedup_full_launch.restype = ci
    lib.box12_trellis_moe_mma_launch.argtypes = [vp] * 13 + [ci, ci, vp]
    lib.box12_trellis_moe_mma_launch.restype = ci
    lib.box12_trellis_moe_mma_variant_launch.argtypes = [vp] * 13 + [ci, ci, ci, vp]
    lib.box12_trellis_moe_mma_variant_launch.restype = ci
    lib.box12_init_mma_attrs.argtypes = []
    lib.box12_init_mma_attrs.restype = ci
    lib.box12_query_mma_occupancy.argtypes = [ctypes.POINTER(ci)] * 6
    lib.box12_query_mma_occupancy.restype = ci
    lib.box12_mega_launch_counts.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    lib.box12_mega_launch_counts.restype = None
    lib.box12_message_gate_mma_batch_launch.argtypes = [vp] * 11 + [ci, ci, ci, cf, vp]
    lib.box12_message_gate_mma_batch_launch.restype = ci
    lib.box12_rmsnorm_launch.argtypes = [vp, ci, vp, vp, ci, ci, cf, vp]
    lib.box12_rmsnorm_launch.restype = ci
    lib.box12_depth_mix_launch.argtypes = [vp] * 8 + [ci, vp, vp, ci, vp, vp, vp, vp, vp, ci, ci, cf, vp]
    lib.box12_depth_mix_launch.restype = ci
    lib.box12_message_gate_launch.argtypes = [vp] * 10 + [ci, ci, cf, vp]
    lib.box12_message_gate_launch.restype = ci
    lib.box12_mg_norm_cat_launch.argtypes = [vp, vp, vp, ci, ci, cf, vp]
    lib.box12_mg_norm_cat_launch.restype = ci
    lib.box12_mg_apply_norm_launch.argtypes = [vp] * 8 + [ci, ci, cf, vp]
    lib.box12_mg_apply_norm_launch.restype = ci
    lib.box12_short_conv4_launch.argtypes = [vp] * 5 + [ci, ci, vp]
    lib.box12_short_conv4_launch.restype = ci
    lib.box12_short_conv4_fused_res_launch.argtypes = [vp] * 7 + [ci, ci, ci, vp]
    lib.box12_short_conv4_fused_res_launch.restype = ci
    lib.box12_short_conv4_fused_res_ms_launch.argtypes = [vp] * 7 + [ci, ci, ci, ci, vp, vp]
    lib.box12_short_conv4_fused_res_ms_launch.restype = ci
    lib.box12_small_linear_bf16_launch.argtypes = [vp, vp, vp, ci, ci, ci, vp]
    lib.box12_small_linear_bf16_launch.restype = ci
    lib.box12_rel_bias_proj_launch.argtypes = [vp, vp, vp, ci, vp]
    lib.box12_rel_bias_proj_launch.restype = ci
    lib.box12_dynamic_conv4_launch.argtypes = [vp] * 6 + [ci, ci, vp]
    lib.box12_dynamic_conv4_launch.restype = ci
    lib.box12_dynamic_conv4_ms_launch.argtypes = [vp] * 6 + [ci, ci, ci, vp, vp]
    lib.box12_dynamic_conv4_ms_launch.restype = ci
    lib.box12_q_prep_launch.argtypes = [vp, vp, vp, ci, cf, ci, cf, cf, vp]
    lib.box12_q_prep_launch.restype = ci
    lib.box12_rel_prep_launch.argtypes = [vp, vp, vp, ci, cf, ci, cf, cf, vp]
    lib.box12_rel_prep_launch.restype = ci
    lib.box12_q_rel_prep_launch.argtypes = [vp, vp, vp, vp, vp, ci, cf, cf, ci, cf, cf, vp]
    lib.box12_q_rel_prep_launch.restype = ci
    lib.box12_kv_prep_write_launch.argtypes = [vp, vp, vp, vp, vp, ci, ci, cf, cf, vp]
    lib.box12_kv_prep_write_launch.restype = ci
    lib.box12_kv_prep_write_ms_launch.argtypes = [vp, vp, vp, vp, vp, ci, ci, cf, cf, ctypes.c_size_t, vp, vp]
    lib.box12_kv_prep_write_ms_launch.restype = ci
    lib.box12_sliding_kv_conv_prep_write_launch.argtypes = [vp] * 11 + [ci, ci, cf, cf, vp]
    lib.box12_sliding_kv_conv_prep_write_launch.restype = ci
    lib.box12_sliding_kv_conv_prep_write_ms_launch.argtypes = [vp] * 11 + [ci, ci, cf, cf, ci, vp, vp]
    lib.box12_sliding_kv_conv_prep_write_ms_launch.restype = ci
    lib.box12_sliding_kv_conv_prep_write_int8_ms_launch.argtypes = [vp] * 12 + [ci, ci, cf, cf, ci, vp, vp]
    lib.box12_sliding_kv_conv_prep_write_int8_ms_launch.restype = ci
    lib.box12_sliding_attn_launch.argtypes = [vp] * 11 + [ci, ci, ci, ci, vp]
    lib.box12_sliding_attn_launch.restype = ci
    lib.box12_sliding_attn_ms_launch.argtypes = [vp] * 11 + [ci, ci, ci, ci, ctypes.c_size_t, vp, vp]
    lib.box12_sliding_attn_ms_launch.restype = ci
    lib.box12_sliding_attn_int8_ms_launch.argtypes = [vp] * 12 + [ci, ci, ci, ci, ctypes.c_size_t, vp, vp]
    lib.box12_sliding_attn_int8_ms_launch.restype = ci
    lib.box12_tq_store_paged_launch.argtypes = [vp] * 9 + [ci, ci, vp]
    lib.box12_tq_store_paged_launch.restype = ci
    lib.box12_tq_store_paged_ms_launch.argtypes = [vp] * 9 + [ci, ci, ci, ctypes.c_size_t, vp, vp]
    lib.box12_tq_store_paged_ms_launch.restype = ci
    lib.box12_tq_paged_decode_launch.argtypes = [vp] * 16 + [ci, ci, ci, vp]
    lib.box12_tq_paged_decode_launch.restype = ci
    lib.box12_tq_paged_decode_ms_launch.argtypes = [vp] * 16 + [ci, ci, ci, ci, ctypes.c_size_t, vp, vp]
    lib.box12_tq_paged_decode_ms_launch.restype = ci
    lib.box12_trellis_unpack_active_launch.argtypes = [vp] * 8 + [ci, ci, ci, ci, vp]
    lib.box12_trellis_unpack_active_launch.restype = ci
    lib.box12_b5c_unpack_bf16_launch.argtypes = [vp, vp, vp, ci, ci, ci, vp]
    lib.box12_b5c_unpack_bf16_launch.restype = ci
    lib.box12_bf16_to_f32_tap_launch.argtypes = [vp, vp, ci, ci, ci, vp]
    lib.box12_bf16_to_f32_tap_launch.restype = ci
    # DSpark 3-layer MTP launchers
    lib.box12_dspark_mix_rmsnorm_launch.argtypes = [vp, cf, cf, cf, cf, vp, vp, ci, vp]
    lib.box12_dspark_mix_rmsnorm_launch.restype = ci
    lib.box12_dspark_build_embeds_launch.argtypes = [vp, vp, vp, vp, vp]
    lib.box12_dspark_build_embeds_launch.restype = ci
    lib.box12_dspark_add_rmsnorm_launch.argtypes = [vp, vp, vp, vp, ci, ci, vp]
    lib.box12_dspark_add_rmsnorm_launch.restype = ci
    lib.box12_dspark_bf16_gemm_launch.argtypes = [vp, vp, vp, ci, ci, ci, vp]
    lib.box12_dspark_bf16_gemm_launch.restype = ci
    lib.box12_dspark_silu_mul_launch.argtypes = [vp, vp, ci, vp]
    lib.box12_dspark_silu_mul_launch.restype = ci
    lib.box12_dspark_ctx_kv_write_launch.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.box12_dspark_ctx_kv_write_launch.restype = ci
    lib.box12_dspark_block_qk_norm_rope_launch.argtypes = [vp, vp, vp, vp, vp]
    lib.box12_dspark_block_qk_norm_rope_launch.restype = ci
    lib.box12_dspark_attn_launch.argtypes = [vp, vp, vp, vp, vp, ci, ci, vp]
    lib.box12_dspark_attn_launch.restype = ci
    lib.box12_dspark_conv_copy_launch.argtypes = [vp, vp, vp, ci, vp]
    lib.box12_dspark_conv_copy_launch.restype = ci
    lib.box12_dspark_conv_rollback_launch.argtypes = [vp, vp, vp, ci, ci, vp]
    lib.box12_dspark_conv_rollback_launch.restype = ci
    lib.box12_dspark_markov_ctx_proj_launch.argtypes = [vp, vp, vp, vp, ci, vp, vp]
    lib.box12_dspark_markov_ctx_proj_launch.restype = ci
    lib.box12_dspark_add_hidden_bias_bf16_launch.argtypes = [vp, vp, vp, ci, vp]
    lib.box12_dspark_add_hidden_bias_bf16_launch.restype = ci
    lib.box12_dspark_markov_step_argmax_launch.argtypes = [vp] * 12 + [ci, vp]
    lib.box12_dspark_markov_step_argmax_launch.restype = ci
    lib.box12_host_mapped_alloc.argtypes = [ctypes.c_size_t, ctypes.POINTER(vp), ctypes.POINTER(ctypes.c_uint64)]
    lib.box12_host_mapped_alloc.restype = ci
    lib.box12_host_mapped_free.argtypes = [vp]
    lib.box12_host_mapped_free.restype = ci
    native_plan.bind(lib)
    _LIB_CACHE[so_path] = lib
    return lib


@dataclass
class Wave32B5CView:
    words: torch.Tensor   # [rows_pad//32, cols//32, 5, 32] int32
    scales: torch.Tensor  # [rows_pad//32, cols//32, 32] float16
    rows: int
    cols: int
    words_ptr: int = 0
    scales_ptr: int = 0

    def __post_init__(self) -> None:
        self.words_ptr = int(self.words.data_ptr())
        self.scales_ptr = int(self.scales.data_ptr())


@dataclass
class Wave32LayerWeights:
    layer_idx: int
    is_sliding: bool
    is_loop: bool
    wq_du: Wave32B5CView
    wk_dv: Wave32B5CView
    wv_dv: Wave32B5CView
    wr_du: Wave32B5CView
    gate_attn: Wave32B5CView
    wo_ud: Wave32B5CView
    attn_sink_proj: torch.Tensor
    q_l2_clip_scale: torch.Tensor
    rel_l2_clip_scale: torch.Tensor
    rel_logits_proj: torch.Tensor
    attn_sconv: torch.Tensor
    mlp_sconv: torch.Tensor
    mlp_norm: torch.Tensor
    router_weight: torch.Tensor
    router_bias: torch.Tensor
    gu_metas: torch.Tensor  # [128 * sizeof(TrellisExpertMeta)] uint8 inside ByteArena
    dn_metas: torch.Tensor
    attn_norm: torch.Tensor | None = None
    q_input_norm: torch.Tensor | None = None
    k_input_norm: torch.Tensor | None = None
    v_input_norm: torch.Tensor | None = None
    k_sconv_weight: torch.Tensor | None = None
    v_sconv_weight: torch.Tensor | None = None
    k_sconv_static_w: torch.Tensor | None = None
    k_sconv_weight_proj: torch.Tensor | None = None
    v_sconv_static_w: torch.Tensor | None = None
    v_sconv_weight_proj: torch.Tensor | None = None
    controllers: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = field(default_factory=dict)


@dataclass
class Wave32LoadedModel:
    config: Inkling2Config
    arena: ByteArena
    lib: ctypes.CDLL
    layers: list[Wave32LayerWeights]
    unembed: Wave32B5CView
    embed_weight: torch.Tensor       # host pinned (16GB cards) or GPU (96GB cards)
    embed_on_gpu: bool
    embed_norm: torch.Tensor
    final_norm: torch.Tensor
    attn_queries: list[torch.Tensor]
    mlp_queries: list[torch.Tensor]
    output_query: torch.Tensor
    cross_pass_queries_4: list[torch.Tensor]  # 12 pre-stacked [4, H] f32 loop-message queries inside arena!
    tq_signs: torch.Tensor
    tables_f16: dict[int, torch.Tensor]
    model_sha: str = ""
    host_arena: MappedHostArena | None = None
    hot_expert_count: int = 3072
    cold_expert_count: int = 0
    hot_expert_bytes: int = 0
    cold_expert_bytes: int = 0
    # Metas and captured kernels hold bare UVA addresses, not tensor references.
    # Keep their original allocation alive even if the arena is explicitly closed.
    _mapped_storage: torch.Tensor | None = field(default=None, repr=False)

    @property
    def vram_weight_bytes(self) -> int:
        return self.arena.total_bytes

    @property
    def host_weight_bytes(self) -> int:
        return 0 if self.host_arena is None else self.host_arena.total_bytes


DEFAULT_WORKSTATION_VRAM_CAP_GB: float = 13.8  # Keep >= 3 GB headroom for desktop compositor on 16 GiB GPUs.


def enforce_vram_budget(device: torch.device, projected_bytes: int = 0, label: str = "alloc") -> tuple[float, float]:
    """Fail closed before exceeding the VRAM cap on <= 18 GB desktop GPUs (configurable via SGLANG_TRELLIS_MAX_VRAM_GB)."""
    free_b, tot_b = torch.cuda.mem_get_info(device)
    used_b = tot_b - free_b
    if torch.version.hip is not None:
        # hipMemGetInfo can omit desktop/other-process VRAM. Use the driver's
        # device-wide counter too, keyed by PCI address rather than GPU ordinal.
        props = torch.cuda.get_device_properties(device)
        counters = list(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"))
        if len(counters) > 1 and hasattr(props, "pci_bus_id"):
            pci = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
            counters = [p for p in counters if p.resolve().parent.name == pci]
        for counter in counters:
            used_b = max(used_b, int(counter.read_text()))
    used_gb = used_b / 1e9
    proj_gb = (used_b + projected_bytes) / 1e9
    env_cap = os.environ.get("SGLANG_TRELLIS_MAX_VRAM_GB")
    if env_cap is not None:
        cap_gb = float(env_cap)
    elif tot_b < 20_000_000_000:
        cap_gb = min(DEFAULT_WORKSTATION_VRAM_CAP_GB, (tot_b / 1e9) - 0.35)
    else:
        cap_gb = (tot_b / 1e9) - 1.0
    if torch.version.hip is not None and tot_b < 20_000_000_000:
        cap_gb = min(cap_gb, DEFAULT_WORKSTATION_VRAM_CAP_GB)
    if proj_gb > cap_gb:
        raise RuntimeError(
            f"VRAM budget exceeded before {label}: current={used_gb:.3f} GB, "
            f"projected={proj_gb:.3f} GB > cap={cap_gb:.3f} GB (total={tot_b / 1e9:.3f} GB)"
        )
    return used_gb, tot_b / 1e9


def compute_expert_vram_budget_gb(
    device: str | torch.device = "cuda",
    *,
    max_seq_len: int = 262144,
    kv_mode: str = "tq",
    dspark: bool = False,
    draft_global_cap: int | None = None,
    headroom_gb: float = 0.50,
) -> float:
    """Compute how many GB of VRAM remain for hot Trellis experts after dense weights, KV cache, and headroom."""
    dev = torch.device(device)
    free_b, _ = torch.cuda.mem_get_info(dev)
    dense_gb = 0.85  # Packed 5-bit b5c unembed + dense attn + raw norms/routers + LUTs
    slide_gb = 0.1783  # 40 sliding visits * 1088 ring slots * 8 heads * 128 * 4 B (constant vs seq_len)
    glob_b_per_tok = 8 * 8 * 132 if kv_mode == "tq" else 8 * 8 * 512
    glob_gb = (max_seq_len * glob_b_per_tok) / 1e9
    dspark_gb = 0.0
    if dspark:
        from .dspark import _draft_capacity, _draft_resident_bytes
        dspark_gb = _draft_resident_bytes(_draft_capacity(max_seq_len, draft_global_cap)) / 1e9
    rem = (free_b / 1e9) - dense_gb - slide_gb - glob_gb - dspark_gb - headroom_gb
    return max(0.0, rem)


def load_hot_expert_weights_from_atlas(atlas_path: Path | str) -> dict[tuple[int, int], float]:
    """Read empirical per-(layer, expert) routing mass from a 3,072-expert atlas JSON for hot-cache ranking."""
    data = json.loads(Path(atlas_path).read_text())
    entries = data.get("experts", data) if isinstance(data, dict) else data
    if isinstance(entries, dict):
        entries = list(entries.values())
    out: dict[tuple[int, int], float] = {}
    for row in entries:
        l, e = int(row["layer"]), int(row["expert"])
        dm = row.get("domain_mass")
        if isinstance(dm, dict) and dm:
            w = float(sum(float(v) for v in dm.values()))
        else:
            w = float(row.get("mean_mass", row.get("total_mass", 1.0)))
        out[(l, e)] = max(w, 1e-6)
    return out


def load_box12_wave32_checkpoint(
    base_dir: Path | str,
    fit_dir: Path | str,
    *,
    device: str | torch.device = "cuda",
    fit_tag: str | None = None,
    dense_file: str | None = None,
    tq_signs_path: Path | str | None = None,
    verify_table_sha: bool = True,
    embed_on_gpu: bool = False,
    expert_vram_budget_gb: float | None = None,
    hot_expert_weights: dict[tuple[int, int], float] | None = None,
) -> Wave32LoadedModel:
    """Fast OpenMP load of Box-12 Trellis + b5c directly into Wave32 coalesced layout inside ONE ByteArena.

    When `expert_vram_budget_gb` is set (e.g. for 6-8 GB GPUs at 256K TQ KV), hot experts stay in GPU
    VRAM (prioritizing 3x-visited Loop L6-L17 experts and optional `hot_expert_weights`) while cold
    experts live in a page-locked UVA `MappedHostArena` streamed directly over PCIe with zero kernel changes.
    """
    base_dir = Path(base_dir)
    fit_dir = Path(fit_dir)
    dev = torch.device(device)
    torch.cuda.init()
    if dev.index is None and dev.type == "cuda":
        dev = torch.device("cuda", torch.cuda.current_device())
    lib = _build_or_load_native_lib(dev)

    cfg = Inkling2Config.from_json_file(base_dir / "config.json")
    fit_tag, dense_path = _detect_fit_tag_and_dense(fit_dir, dense_file, fit_tag)
    base_st_path = base_dir / "model-00001-of-00001.safetensors"
    base_hdr = _read_st_header(base_st_path)
    dense_hdr = _read_st_header(dense_path)

    arena = ByteArena(device=dev)
    meta_struct_bytes = ctypes.sizeof(_TrellisExpertMeta)

    # Pass 1: reserve exact 256B-aligned slices (including FP16 tables & 128-expert meta tables!)
    table_shas: dict[int, str] = {}
    for b in (2, 3, 4, 5):
        tp = fit_dir / f"trellis-table-{b}bit.safetensors"
        if verify_table_sha:
            table_shas[b] = _sha256_table_bytes(tp)
        thdr = _read_st_header(tp)
        tshape = thdr["table"]["shape"]
        expected_shape = [512, 1 << (b - 1)]
        if list(tshape) != expected_shape:
            raise ValueError(
                f"Invalid Trellis {b}-bit LUT shape in {tp.name}: {tshape} != {expected_shape} "
                f"(expected {expected_shape[0] * expected_shape[1]} entries)"
            )
        arena.reserve(f"table_f16.b{b}", (tshape[0] * tshape[1],), torch.float16)

    expert_plan: dict[tuple[int, str], list[tuple[int, Path, int, int, int, list[int] | None]]] = {}
    exp_bytes_by_le: dict[tuple[int, int], int] = {}
    for layer_idx in range(cfg.num_layers):
        for proj in ("gate-up", "down"):
            plist = []
            for b in (2, 3, 4, 5):
                ep = fit_dir / f"layer{layer_idx}.{proj}.fit-{fit_tag}.b{b}.safetensors"
                if not ep.exists():
                    continue
                ehdr = _read_st_header(ep)
                if verify_table_sha:
                    tsha = ehdr.get("__metadata__", {}).get("table_sha256", "")
                    if not tsha or tsha != table_shas[b]:
                        raise ValueError(f"table_sha256 mismatch in {ep.name}: {tsha!r} != {table_shas[b]!r}")
                eb, n_out = ehdr["start_state"]["shape"]
                c_bytes = ehdr["plane.0"]["shape"][2]
                cols = c_bytes * 8
                exps_list: list[int] | None = None
                if expert_vram_budget_gb is not None:
                    with safe_open(ep, framework="pt", device="cpu") as ef:
                        exps_list = ef.get_tensor("experts").to(torch.int32).tolist()
                    per_e_bytes = (n_out // 32) * (cols // 32) * b * 32 * 4 + n_out
                    for ge in exps_list:
                        exp_bytes_by_le[(layer_idx, ge)] = exp_bytes_by_le.get((layer_idx, ge), 0) + per_e_bytes
                plist.append((b, ep, eb, n_out, cols, exps_list))
            expert_plan[(layer_idx, proj)] = plist

    hot_set: set[tuple[int, int]] | None = None
    host_arena: MappedHostArena | None = None
    hot_expert_count = cfg.num_layers * cfg.experts
    cold_expert_count = 0
    hot_expert_bytes = 0
    cold_expert_bytes = 0

    if expert_vram_budget_gb is not None:
        budget_bytes = int(max(0.0, float(expert_vram_budget_gb)) * 1e9)
        ranked = []
        for (l, e), sz in exp_bytes_by_le.items():
            loop_mult = 3.0 if cfg.is_loop_layer(l) else 1.0
            w = float(hot_expert_weights.get((l, e), 1.0)) if hot_expert_weights is not None else 1.0
            ranked.append(((loop_mult * w) / max(1, sz), l, e, sz))
        ranked.sort(key=lambda t: t[0], reverse=True)
        hot_set = set()
        used_exp_bytes = 0
        for _, l, e, sz in ranked:
            if used_exp_bytes + sz <= budget_bytes:
                hot_set.add((l, e))
                used_exp_bytes += sz
        hot_expert_count = len(hot_set)
        cold_expert_count = len(exp_bytes_by_le) - hot_expert_count
        hot_expert_bytes = used_exp_bytes
        cold_expert_bytes = sum(exp_bytes_by_le.values()) - used_exp_bytes
        if cold_expert_count > 0:
            host_arena = MappedHostArena(lib, dev)

    bucket_split: dict[tuple[int, str, int], tuple[list[int], list[int]]] = {}
    for (layer_idx, proj), plist in expert_plan.items():
        for b, ep, eb, n_out, cols, exps_list in plist:
            prefix = f"exp.L{layer_idx}.{proj}.b{b}"
            if hot_set is None:
                arena.reserve(f"{prefix}.words", (eb, n_out // 32, cols // 32, b, 32), torch.int32)
                arena.reserve(f"{prefix}.start_state", (eb, n_out), torch.uint8)
                hot_expert_bytes += eb * ((n_out // 32) * (cols // 32) * b * 32 * 4 + n_out)
            else:
                assert exps_list is not None
                hot_pos = [i for i, ge in enumerate(exps_list) if (layer_idx, ge) in hot_set]
                cold_pos = [i for i, ge in enumerate(exps_list) if (layer_idx, ge) not in hot_set]
                bucket_split[(layer_idx, proj, b)] = (hot_pos, cold_pos)
                if hot_pos:
                    arena.reserve(f"{prefix}.words", (len(hot_pos), n_out // 32, cols // 32, b, 32), torch.int32)
                    arena.reserve(f"{prefix}.start_state", (len(hot_pos), n_out), torch.uint8)
                if cold_pos:
                    assert host_arena is not None
                    host_arena.reserve(f"{prefix}.cold.words", (len(cold_pos), n_out // 32, cols // 32, b, 32), torch.int32)
                    host_arena.reserve(f"{prefix}.cold.start_state", (len(cold_pos), n_out), torch.uint8)
        arena.reserve(f"exp.L{layer_idx}.{proj}.metas", (cfg.experts * meta_struct_bytes,), torch.uint8)

    b5c_names: list[str] = ["unembed.weight"]
    for layer_idx in range(cfg.num_layers):
        for sub in ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"):
            b5c_names.append(f"layers.{layer_idx}.attn.{sub}.weight")
    b5c_shapes: dict[str, tuple[int, int]] = {}
    for name in b5c_names:
        r, c = dense_hdr[f"{name}.numbers"]["shape"]
        rpad = (r + 31) & ~31
        b5c_shapes[name] = (r, c)
        arena.reserve(f"b5c.{name}.words", (rpad // 32, c // 32, 5, 32), torch.int32)
        arena.reserve(f"b5c.{name}.scales", (rpad // 32, c // 32, 32), torch.float16)

    raw_specs: list[tuple[str, torch.dtype]] = [
        ("embed_norm.weight", torch.bfloat16),
        ("norm.weight", torch.bfloat16),
        ("attn_res.output_query", torch.float32),
        ("middle_cycle_cross_pass_queries", torch.float32),
        ("middle_cycle_cross_pass_kv_queries", torch.float32),
    ]
    for i in range(cfg.num_layers - 1):
        raw_specs.append((f"attn_res.attn_queries.{i}", torch.float32))
    for i in range(cfg.num_layers):
        raw_specs.append((f"attn_res.mlp_queries.{i}", torch.float32))
    for layer_idx in range(cfg.num_layers):
        p = f"layers.{layer_idx}."
        raw_specs.extend([
            (f"{p}attn.attn_sink_proj.weight", torch.bfloat16),
            (f"{p}attn.q_l2_clip.scale", torch.bfloat16),
            (f"{p}attn.rel_l2_clip.scale", torch.bfloat16),
            (f"{p}attn.rel_logits_proj.proj", torch.bfloat16),
            (f"{p}attn_sconv.weight", torch.float32),
            (f"{p}mlp_sconv.weight", torch.float32),
            (f"{p}mlp_norm.weight", torch.bfloat16),
            (f"{p}mlp.gate.weight", torch.bfloat16),
            (f"{p}mlp.gate.bias", torch.float32),
        ])
        if cfg.is_sliding(layer_idx):
            raw_specs.extend([
                (f"{p}attn_norm.weight", torch.bfloat16),
                (f"{p}attn.k_sconv.weight", torch.float32),
                (f"{p}attn.v_sconv.weight", torch.float32),
            ])
        else:
            raw_specs.extend([
                (f"{p}q_input_norm.weight", torch.bfloat16),
                (f"{p}k_input_norm.weight", torch.bfloat16),
                (f"{p}v_input_norm.weight", torch.bfloat16),
                (f"{p}attn.k_sconv.static_w", torch.bfloat16),
                (f"{p}attn.k_sconv.weight_proj", torch.bfloat16),
                (f"{p}attn.v_sconv.static_w", torch.bfloat16),
                (f"{p}attn.v_sconv.weight_proj", torch.bfloat16),
            ])
        if cfg.is_loop_layer(layer_idx):
            for tag in ("attn", "k", "v", "mlp"):
                for part in ("down_weight", "forget_weight", "gain_weight"):
                    raw_specs.append((f"{p}controllers.{tag}.{part}", torch.bfloat16))

    for llm_key, forced_dt in raw_specs:
        raw_k = llm_key + ".raw"
        meta = dense_hdr[raw_k] if raw_k in dense_hdr else base_hdr["model.llm." + llm_key]
        arena.reserve(f"raw.{llm_key}", tuple(meta["shape"]), forced_dt)

    n_loop = cfg.loop_end - cfg.loop_start
    for ri in range(n_loop):
        arena.reserve(f"cross_pass_4.{ri}", (4, cfg.hidden_size), torch.float32)
    arena.reserve("tq_signs", (cfg.num_layers, cfg.head_size), torch.float32)

    # Pass 2: verify VRAM budget before committing flat slab, then swizzle directly in parallel C++ OpenMP!
    embed_bytes = math.prod(base_hdr["model.llm.embed.weight"]["shape"]) * 2 if embed_on_gpu else 0
    enforce_vram_budget(dev, projected_bytes=arena.total_bytes + embed_bytes, label="ByteArena + input embedding")
    arena.commit(zero=False)
    mapped_storage = host_arena.commit(zero=False) if host_arena is not None else None

    tables_f16: dict[int, torch.Tensor] = {}
    for b in (2, 3, 4, 5):
        with safe_open(fit_dir / f"trellis-table-{b}bit.safetensors", framework="pt", device="cpu") as tf:
            dst = arena.view(f"table_f16.b{b}")
            dst.copy_(tf.get_tensor("table").to(torch.float16).reshape(-1), non_blocking=True)
            tables_f16[b] = dst

    for (layer_idx, proj), plist in expert_plan.items():
        metas_host = (_TrellisExpertMeta * cfg.experts)()
        seen_e: set[int] = set()
        for b, ep, eb, n_out, cols, _ in plist:
            prefix = f"exp.L{layer_idx}.{proj}.b{b}"
            with safe_open(ep, framework="pt", device="cpu") as ef:
                exps = ef.get_tensor("experts").to(torch.int32).tolist()
                starts_cpu = ef.get_tensor("start_state").contiguous()
                scales_cpu = ef.get_tensor("scale").to(torch.float32).tolist()
                planes_cpu = torch.stack([ef.get_tensor(f"plane.{pi}") for pi in range(b)], dim=0).contiguous()
            words_cpu = torch.empty((eb, n_out // 32, cols // 32, b, 32), dtype=torch.int32)
            lib.box12_swizzle_trellis_packed_cpu(planes_cpu.data_ptr(), eb, n_out, cols, b, words_cpu.data_ptr())
            exp_w_stride_bytes = (n_out // 32) * (cols // 32) * b * 32 * 4
            if hot_set is None:
                v_words = arena.view(f"{prefix}.words")
                v_starts = arena.view(f"{prefix}.start_state")
                v_words.copy_(words_cpu)
                v_starts.copy_(starts_cpu)
                base_w_ptr = int(v_words.data_ptr())
                base_s_ptr = int(v_starts.data_ptr())
                for li, ge in enumerate(exps):
                    if ge < 0 or ge >= cfg.experts or ge in seen_e:
                        raise ValueError(f"Invalid/duplicate expert id {ge} in L{layer_idx}.{proj}")
                    seen_e.add(ge)
                    metas_host[ge].words = base_w_ptr + li * exp_w_stride_bytes
                    metas_host[ge].starts = base_s_ptr + li * n_out
                    metas_host[ge].scale = float(scales_cpu[li])
                    metas_host[ge].bits = b
            else:
                hot_pos, cold_pos = bucket_split[(layer_idx, proj, b)]
                if hot_pos:
                    idx_t = torch.tensor(hot_pos, dtype=torch.long)
                    v_words = arena.view(f"{prefix}.words")
                    v_starts = arena.view(f"{prefix}.start_state")
                    v_words.copy_(words_cpu.index_select(0, idx_t))
                    v_starts.copy_(starts_cpu.index_select(0, idx_t))
                    base_w_ptr = int(v_words.data_ptr())
                    base_s_ptr = int(v_starts.data_ptr())
                    for out_i, li in enumerate(hot_pos):
                        ge = exps[li]
                        if ge < 0 or ge >= cfg.experts or ge in seen_e:
                            raise ValueError(f"Invalid/duplicate expert id {ge} in L{layer_idx}.{proj}")
                        seen_e.add(ge)
                        metas_host[ge].words = base_w_ptr + out_i * exp_w_stride_bytes
                        metas_host[ge].starts = base_s_ptr + out_i * n_out
                        metas_host[ge].scale = float(scales_cpu[li])
                        metas_host[ge].bits = b
                if cold_pos:
                    assert host_arena is not None
                    idx_t = torch.tensor(cold_pos, dtype=torch.long)
                    h_words = host_arena.view(f"{prefix}.cold.words")
                    h_starts = host_arena.view(f"{prefix}.cold.start_state")
                    h_words.copy_(words_cpu.index_select(0, idx_t))
                    h_starts.copy_(starts_cpu.index_select(0, idx_t))
                    base_w_ptr = host_arena.dev_ptr(f"{prefix}.cold.words")
                    base_s_ptr = host_arena.dev_ptr(f"{prefix}.cold.start_state")
                    for out_i, li in enumerate(cold_pos):
                        ge = exps[li]
                        if ge < 0 or ge >= cfg.experts or ge in seen_e:
                            raise ValueError(f"Invalid/duplicate expert id {ge} in L{layer_idx}.{proj}")
                        seen_e.add(ge)
                        metas_host[ge].words = base_w_ptr + out_i * exp_w_stride_bytes
                        metas_host[ge].starts = base_s_ptr + out_i * n_out
                        metas_host[ge].scale = float(scales_cpu[li])
                        metas_host[ge].bits = b
        if len(seen_e) != cfg.experts:
            raise ValueError(f"Incomplete expert coverage in L{layer_idx}.{proj}: {len(seen_e)}/{cfg.experts}")
        metas_bytes = torch.frombuffer(memoryview(metas_host).cast("B"), dtype=torch.uint8).clone()
        arena.view(f"exp.L{layer_idx}.{proj}.metas").copy_(metas_bytes)

    dense_b5c: dict[str, Wave32B5CView] = {}
    raw_tensors: dict[str, torch.Tensor] = {}
    with safe_open(base_st_path, framework="pt", device="cpu") as bf, safe_open(dense_path, framework="pt", device="cpu") as df:
        df_keys = set(df.keys())
        embed_cpu = bf.get_tensor("model.llm.embed.weight").to(torch.bfloat16).contiguous()
        if embed_on_gpu:
            embed_weight = embed_cpu.to(dev)
        else:
            embed_weight = embed_cpu
            try:
                embed_weight = embed_weight.pin_memory()
            except RuntimeError:
                pass

        for name in b5c_names:
            r, c = b5c_shapes[name]
            nums_cpu = df.get_tensor(f"{name}.numbers").contiguous()
            sc_cpu = df.get_tensor(f"{name}.scales").to(torch.float16).contiguous()
            vw = arena.view(f"b5c.{name}.words")
            vs = arena.view(f"b5c.{name}.scales")
            w_cpu = torch.empty(vw.shape, dtype=torch.int32)
            s_cpu = torch.empty(vs.shape, dtype=torch.float16)
            lib.box12_swizzle_b5c_wave32_cpu(nums_cpu.data_ptr(), sc_cpu.data_ptr(), r, c, w_cpu.data_ptr(), s_cpu.data_ptr())
            vw.copy_(w_cpu, non_blocking=True)
            vs.copy_(s_cpu, non_blocking=True)
            dense_b5c[name] = Wave32B5CView(words=vw, scales=vs, rows=r, cols=c)

        for llm_key, forced_dt in raw_specs:
            raw_k = llm_key + ".raw"
            t = df.get_tensor(raw_k) if raw_k in df_keys else bf.get_tensor("model.llm." + llm_key)
            if t.dtype != forced_dt:
                t = t.to(forced_dt)
            dst = arena.view(f"raw.{llm_key}")
            dst.copy_(t.contiguous(), non_blocking=True)
            raw_tensors[llm_key] = dst

        if "turboquant_kv.signs" in df_keys:
            signs_cpu = df.get_tensor("turboquant_kv.signs").float()
        elif tq_signs_path is not None:
            with safe_open(Path(tq_signs_path), framework="pt", device="cpu") as sf:
                signs_cpu = sf.get_tensor("turboquant_kv.signs").float()
        else:
            raise FileNotFoundError("turboquant_kv.signs missing from dense file and no tq_signs_path given")
        tq_signs = arena.view("tq_signs")
        tq_signs.copy_(signs_cpu.contiguous(), non_blocking=True)

    # Pre-stack the 12 loop-message [4, H] query matrices inside the arena (zero per-step torch.stack!)
    cpq = raw_tensors["middle_cycle_cross_pass_queries"].view(n_loop, 2, cfg.hidden_size)
    cpkv = raw_tensors["middle_cycle_cross_pass_kv_queries"].view(n_loop, 2, cfg.hidden_size)
    cross_pass_queries_4: list[torch.Tensor] = []
    for ri in range(n_loop):
        q4 = arena.view(f"cross_pass_4.{ri}")
        q4[0].copy_(cpq[ri, 0])
        q4[1].copy_(cpkv[ri, 0])
        q4[2].copy_(cpkv[ri, 1])
        q4[3].copy_(cpq[ri, 1])
        cross_pass_queries_4.append(q4)

    torch.cuda.synchronize(dev)

    layers: list[Wave32LayerWeights] = []
    for layer_idx in range(cfg.num_layers):
        p = f"layers.{layer_idx}."
        is_sl = cfg.is_sliding(layer_idx)
        is_lp = cfg.is_loop_layer(layer_idx)
        lw = Wave32LayerWeights(
            layer_idx=layer_idx,
            is_sliding=is_sl,
            is_loop=is_lp,
            wq_du=dense_b5c[f"{p}attn.wq_du.weight"],
            wk_dv=dense_b5c[f"{p}attn.wk_dv.weight"],
            wv_dv=dense_b5c[f"{p}attn.wv_dv.weight"],
            wr_du=dense_b5c[f"{p}attn.wr_du.weight"],
            gate_attn=dense_b5c[f"{p}attn.gate_attn.weight"],
            wo_ud=dense_b5c[f"{p}attn.wo_ud.weight"],
            attn_sink_proj=raw_tensors[f"{p}attn.attn_sink_proj.weight"],
            q_l2_clip_scale=raw_tensors[f"{p}attn.q_l2_clip.scale"],
            rel_l2_clip_scale=raw_tensors[f"{p}attn.rel_l2_clip.scale"],
            rel_logits_proj=raw_tensors[f"{p}attn.rel_logits_proj.proj"],
            attn_sconv=raw_tensors[f"{p}attn_sconv.weight"],
            mlp_sconv=raw_tensors[f"{p}mlp_sconv.weight"],
            mlp_norm=raw_tensors[f"{p}mlp_norm.weight"],
            router_weight=raw_tensors[f"{p}mlp.gate.weight"],
            router_bias=raw_tensors[f"{p}mlp.gate.bias"],
            gu_metas=arena.view(f"exp.L{layer_idx}.gate-up.metas"),
            dn_metas=arena.view(f"exp.L{layer_idx}.down.metas"),
        )
        if is_sl:
            lw.attn_norm = raw_tensors[f"{p}attn_norm.weight"]
            lw.k_sconv_weight = raw_tensors[f"{p}attn.k_sconv.weight"]
            lw.v_sconv_weight = raw_tensors[f"{p}attn.v_sconv.weight"]
        else:
            lw.q_input_norm = raw_tensors[f"{p}q_input_norm.weight"]
            lw.k_input_norm = raw_tensors[f"{p}k_input_norm.weight"]
            lw.v_input_norm = raw_tensors[f"{p}v_input_norm.weight"]
            lw.k_sconv_static_w = raw_tensors[f"{p}attn.k_sconv.static_w"]
            lw.k_sconv_weight_proj = raw_tensors[f"{p}attn.k_sconv.weight_proj"]
            lw.v_sconv_static_w = raw_tensors[f"{p}attn.v_sconv.static_w"]
            lw.v_sconv_weight_proj = raw_tensors[f"{p}attn.v_sconv.weight_proj"]
        if is_lp:
            for tag in ("attn", "k", "v", "mlp"):
                lw.controllers[tag] = (
                    raw_tensors[f"{p}controllers.{tag}.down_weight"],
                    raw_tensors[f"{p}controllers.{tag}.forget_weight"],
                    raw_tensors[f"{p}controllers.{tag}.gain_weight"],
                )
        layers.append(lw)

    # Scope snapshots to this load even if a local checkpoint has no manifest,
    # or an adapter supplies a different dense file under the same fit tag.
    manifest = fit_dir / "SHA256SUMS"
    identity = hashlib.sha256(manifest.read_bytes() if manifest.is_file() else os.urandom(32))
    identity.update((base_dir / "config.json").read_bytes())
    identity.update(signs_cpu.contiguous().numpy().tobytes())
    for source in (base_st_path, dense_path):
        stat = source.stat()
        identity.update(str((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)).encode())
    return Wave32LoadedModel(
        model_sha=identity.hexdigest(),
        config=cfg,
        arena=arena,
        lib=lib,
        layers=layers,
        unembed=dense_b5c["unembed.weight"],
        embed_weight=embed_weight,
        embed_on_gpu=embed_on_gpu,
        embed_norm=raw_tensors["embed_norm.weight"],
        final_norm=raw_tensors["norm.weight"],
        attn_queries=[raw_tensors[f"attn_res.attn_queries.{i}"] for i in range(cfg.num_layers - 1)],
        mlp_queries=[raw_tensors[f"attn_res.mlp_queries.{i}"] for i in range(cfg.num_layers)],
        output_query=raw_tensors["attn_res.output_query"],
        cross_pass_queries_4=cross_pass_queries_4,
        tq_signs=tq_signs,
        tables_f16=tables_f16,
        host_arena=host_arena,
        _mapped_storage=mapped_storage,
        hot_expert_count=hot_expert_count,
        cold_expert_count=cold_expert_count,
        hot_expert_bytes=hot_expert_bytes,
        cold_expert_bytes=cold_expert_bytes,
    )


def _check_batch(batch: int, capacity: int = 128) -> None:
    if type(batch) is not int or not 1 <= batch <= min(128, capacity):
        raise ValueError(f"batch {batch!r} outside native max_batch=1..{min(128, capacity)}")


def prefill_chunk_size(engine) -> int:
    """Use one target schedule, including when the caller also collects draft taps."""
    return min(PREFILL_CHUNK_TOKENS, engine.ws.max_batch)


def native_workspace_bytes(cfg, max_batch, max_splits=64, vocab_size=None) -> int:
    """Run the *actual* allocation layout on meta, without committing any storage."""
    layout = NativeWorkspace(cfg, max_batch, torch.device('meta'), max_splits, vocab_size)
    return sum(t.nbytes for item in vars(layout).values()
               for t in (item if isinstance(item, list) else (item,)) if isinstance(t, torch.Tensor))


def _launch_splits(engine, cache, ws, batch: int, *, capturing: bool = False) -> int:
    _check_batch(batch, ws.max_batch)
    end = max(cache.lengths) + 1 if cache.num_streams > 1 else cache.length + batch
    splits = compute_adaptive_tq_splits(
        batch, end, cache.page_size, base_splits=min(engine.tq_splits, ws.max_splits),
        part_bs_cap=ws.part_bs_cap, sm_count=engine.sm_count, is_capturing=capturing,
    )
    if cache.kv_mode == 'tq' and cache.num_streams > 1 and engine.dev_info.arch_tag == 'sm_75':
        splits = min(splits, cache.max_pages)
    if not 1 <= splits <= ws.max_splits or batch * splits > ws.part_bs_cap:
        raise ValueError(f"unsafe attention splits={splits}, batch={batch}, capacity={ws.part_bs_cap}")
    return splits


class NativeWorkspace:
    """Fixed-address preallocated scratch workspace for B=1..max_batch (100% Graph-capturable)."""

    def __init__(self, cfg: Inkling2Config, max_batch: int, device: torch.device, max_splits: int = 64, vocab_size: int | None = None) -> None:
        _check_batch(max_batch)
        H, INTER = cfg.hidden_size, cfg.expert_intermediate_size
        B = max_batch
        self.max_batch = B
        self.max_splits = max_splits
        self.vocab_size = int(cfg.unpadded_vocabulary_size if vocab_size is None else vocab_size)
        self.device = device

        # Core activations & block/pass buffers (fixed addresses across all 48 visits!)
        self.embed_in = torch.empty((B, H), dtype=torch.bfloat16, device=device)
        self.hidden = torch.empty((B, H), dtype=torch.bfloat16, device=device)
        self.pre_hidden = torch.empty((B, H), dtype=torch.bfloat16, device=device)
        self.blocks = [torch.empty((B, H), dtype=torch.bfloat16, device=device) for _ in range(5)]
        self.prev_blocks = [torch.empty((B, H), dtype=torch.bfloat16, device=device) for _ in range(3)]
        self.prev_hidden = torch.empty((B, H), dtype=torch.bfloat16, device=device)
        self.res_f32 = torch.empty((B, H), dtype=torch.float32, device=device)

        # DepthMix & MessageGate buffers
        self.dm_f32 = torch.empty((4, B, H), dtype=torch.float32, device=device)
        self.msgs_f32 = torch.empty((4, B, H), dtype=torch.float32, device=device)
        self.normed_bf16 = torch.empty((3, B, H), dtype=torch.bfloat16, device=device)
        self.mg_cat = torch.empty((B, 2 * H), dtype=torch.bfloat16, device=device)
        self.mg_lr = torch.empty((B, cfg.loop_gate_rank), dtype=torch.bfloat16, device=device)
        self.mg_out = torch.empty((B, H), dtype=torch.float32, device=device)

        # Attention buffers
        self.q_buf = torch.empty((B, cfg.query_heads * cfg.head_size), dtype=torch.bfloat16, device=device)
        self.k_buf = torch.empty((B, cfg.key_value_heads * cfg.head_size), dtype=torch.bfloat16, device=device)
        self.v_buf = torch.empty((B, cfg.key_value_heads * cfg.head_size), dtype=torch.bfloat16, device=device)
        self.k_conv = torch.empty((B, cfg.key_value_heads * cfg.head_size), dtype=torch.bfloat16, device=device)
        self.v_conv = torch.empty((B, cfg.key_value_heads * cfg.head_size), dtype=torch.bfloat16, device=device)
        self.rel_buf = torch.empty((B, cfg.query_heads * cfg.relative_state_size), dtype=torch.bfloat16, device=device)
        self.gate_buf = torch.empty((B, cfg.query_heads * cfg.head_size), dtype=torch.bfloat16, device=device)
        self.gated_buf = torch.empty((B, cfg.query_heads * cfg.head_size), dtype=torch.bfloat16, device=device)
        self.att_out = torch.empty((B, H), dtype=torch.bfloat16, device=device)
        self.att_conv = torch.empty((B, H), dtype=torch.bfloat16, device=device)
        self.part_b5c = torch.empty((B, 4, max(3072, H)), dtype=torch.float32, device=device)
        # Flat `(B * splits)` budget guarantees `B * 24 * splits` never overflows part_m/part_l/part_o
        # across B=1..128 (up to 64 splits at B<=8 and up to 16 splits at B=128) without 100 MB waste.
        self.part_bs_cap = max(max_splits * min(B, 8), B * 16)
        self.part_m = torch.empty((self.part_bs_cap, cfg.query_heads), dtype=torch.float32, device=device)
        self.part_l = torch.empty((self.part_bs_cap, cfg.query_heads), dtype=torch.float32, device=device)
        self.part_o = torch.empty((self.part_bs_cap, cfg.query_heads, cfg.head_size), dtype=torch.float32, device=device)
        self.bias_tbl = torch.empty((B, cfg.query_heads, cfg.relative_extent), dtype=torch.bfloat16, device=device)
        self.sinks = torch.empty((B, cfg.query_heads), dtype=torch.bfloat16, device=device)
        self.k_dyn = torch.empty((B, cfg.key_value_heads * cfg.key_value_convolution_taps), dtype=torch.bfloat16, device=device)
        self.v_dyn = torch.empty((B, cfg.key_value_heads * cfg.key_value_convolution_taps), dtype=torch.bfloat16, device=device)

        # MoE buffers
        self.router_scores = torch.empty((B, cfg.experts), dtype=torch.float32, device=device)
        self.router_keys = torch.empty((B, cfg.experts), dtype=torch.float32, device=device)
        self.exp_ids = torch.empty((B, 8), dtype=torch.int32, device=device)
        self.route_w = torch.empty((B, 8), dtype=torch.float32, device=device)
        self.dedup_plan = torch.zeros((8192,), dtype=torch.int32, device=device)
        self.part_gu = torch.empty((4, B * 8, H), dtype=torch.float32, device=device)
        self.act_bf16 = torch.empty((B * 8, INTER), dtype=torch.bfloat16, device=device)
        self.part_dn = torch.empty((2, B * 8, H), dtype=torch.float32, device=device)
        self.exp_out = torch.empty((B, H), dtype=torch.bfloat16, device=device)
        self.exp_conv = torch.empty((B, H), dtype=torch.bfloat16, device=device)

        # Unembed & device-resident positions/seq_lens
        self.final_normed = torch.empty((B, H), dtype=torch.bfloat16, device=device)
        self.logits = torch.empty((B, self.vocab_size), dtype=torch.float32, device=device)
        self.pos_i32 = torch.zeros((B,), dtype=torch.int32, device=device)
        self.seq_len_i32 = torch.zeros((B,), dtype=torch.int32, device=device)
        self.next_tok_i64 = torch.zeros((B,), dtype=torch.int64, device=device)
        self.plan = None if torch.device(device).type == "meta" else native_plan.workspace_plan(self)


# B=1 has 8 * (2304 / 128) Trellis blocks and 2304 / 32 wo blocks
# before splitting. Scale those grids per SM from the original RTX PRO 6000
# configuration. This is a sweep starting point, not a latency measurement.
_REFERENCE_SMS = 188
_NVIDIA_SPLIT_K = (4, 4, 8)


def _select_split_k(is_nvidia: bool, sms: int, requested) -> tuple[int, int, int]:
    defaults = _NVIDIA_SPLIT_K if is_nvidia else (1, 1, 1)
    if requested is None:
        return defaults
    choices = ((1, 2, 4), (1, 2, 4), (1, 2, 4, 8))  # box12_native.cu specializations
    if requested == "auto":
        if not is_nvidia or sms <= 0:
            return defaults
        return tuple(
            min(options, key=lambda k: abs(k * _REFERENCE_SMS - n * sms))
            for options, n in zip(choices, defaults)
        )
    if (not isinstance(requested, tuple) or len(requested) != 3
            or any(type(k) is not int or k not in opts for k, opts in zip(requested, choices))):
        raise ValueError("split_k must be None, 'auto', or (gu=1/2/4, down=1/2/4, wo=1/2/4/8)")
    return requested


def compute_adaptive_tq_splits(
    batch_size: int,
    max_visible_tokens: int,
    page_size: int,
    *,
    base_splits: int,
    part_bs_cap: int,
    sm_count: int = _REFERENCE_SMS,
    is_capturing: bool = False,
) -> int:
    """Choose TQ split-KV count that saturates SMs at 128K-256K while never overflowing workspace `part_o`."""
    B = max(1, int(batch_size))
    cap_for_b = max(1, int(part_bs_cap) // B)
    if B <= 8:
        splits = min(int(base_splits), cap_for_b)
    else:
        # Each GQA-3 CTA handles 3 query heads (8 KV heads * B base CTAs).
        # Keep B=16/32 at ~1 full wave (sm_count * 4 -> 768 CTAs on 188 SMs), and clamp
        # B>=64 to >=8 splits (measured -0.54 ms @ S=64 and -0.46 ms @ S=128 vs 4 splits on SM120).
        target_ctas = max(int(sm_count) * 4, 512)
        base_ctas = B * 8
        needed = (target_ctas + base_ctas - 1) // base_ctas
        if B >= 64:
            needed = max(needed, 8)
        elif max_visible_tokens >= 65536:
            needed = max(needed, 8)
        splits = min(int(base_splits), cap_for_b, max(1, needed))
    if not is_capturing and max_visible_tokens > 0:
        max_pages = max(1, (int(max_visible_tokens) + int(page_size) - 1) // int(page_size))
        splits = min(splits, max_pages)
    return max(1, splits)


class NativeBox12Engine:
    """Native Wave32 engine with opt-in `S >= 16` Tensor-Core fast-path on NVIDIA CUDA.

    Keep the original rounding order by default (`weight_mode="packed"`, `S <= 8` strictly on
    zero-scratch Wave32 register-fused kernels). ``split_k="auto"`` scales decode grids by SM count.
    """

    def __init__(
        self,
        weights: Wave32LoadedModel,
        *,
        max_batch: int | None = None,
        split_k: Literal["auto"] | tuple[int, int, int] | None = None,
        weight_mode: Literal["packed", "packed_mma", "fp8_cache", "bf16_loop", "auto_tier"] = "packed",
        tier_plan=None,
        tc_batch_threshold: int = 16,
    ) -> None:
        if weight_mode not in ("packed", "packed_mma", "fp8_cache", "bf16_loop", "auto_tier"):
            raise ValueError(f"Unsupported weight_mode={weight_mode!r}")
        if max_batch is not None:
            _check_batch(max_batch)
        if tier_plan is not None:
            if weight_mode != "auto_tier" or max_batch not in (None, tier_plan.max_batch):
                raise ValueError("tier_plan requires auto_tier and a matching max_batch")
            max_batch = tier_plan.max_batch
        self.tier_plan = tier_plan
        self.w = weights
        self.cfg = weights.config
        self.lib = weights.lib
        self.device = weights.arena.device
        self.dev_info = detect_device(self.device)
        self.model_sha = weights.model_sha or hashlib.sha256(os.urandom(32)).hexdigest()
        self.weight_mode = weight_mode
        self.dispatch_counts = dict.fromkeys(("wave32", "tc", "graph_replay", "tc_graph_replay"), 0)
        if weight_mode != "packed" and (torch.version.hip is not None or not self.dev_info.is_nvidia
                                         or not self.dev_info.supports_bf16):
            raise ValueError("Persistent TC tiers require dedicated NVIDIA SM80+")
        self.tc_batch_threshold = max(9, int(tc_batch_threshold))
        if max_batch is None:
            if self.dev_info.total_vram_bytes >= 40_000_000_000:
                max_batch = 128
            elif self.dev_info.total_vram_bytes >= 20_000_000_000:
                max_batch = 64
            elif self.dev_info.total_vram_bytes >= 10_000_000_000:
                max_batch = 16
            else:
                max_batch = 8
        if weight_mode == "auto_tier" and tier_plan is None:
            from .auto_tier import build_auto_tier_plan

            self.tier_plan = build_auto_tier_plan(weights, max_batch=max_batch)
            max_batch = self.tier_plan.max_batch
        _check_batch(max_batch)
        sms = 0
        if self.device.type == "cuda":
            sms = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
        self.sm_count = sms or _REFERENCE_SMS
        self.sk_gu_b1, self.sk_dn_b1, self.sk_b5c_b1 = _select_split_k(self.dev_info.is_nvidia, sms, split_k)
        self.tq_splits = 64 if self.dev_info.is_nvidia else 32
        ws_proj = native_workspace_bytes(self.cfg, max_batch, max(64, self.tq_splits), weights.unembed.rows)
        enforce_vram_budget(self.device, projected_bytes=ws_proj, label=f"NativeWorkspace(B={max_batch})")
        self.ws = NativeWorkspace(self.cfg, max_batch=max_batch, device=self.device, max_splits=max(64, self.tq_splits), vocab_size=weights.unembed.rows)
        self._tbl_ptrs = [
            int(weights.tables_f16[2].data_ptr()),
            int(weights.tables_f16[3].data_ptr()),
            int(weights.tables_f16[4].data_ptr()),
            int(weights.tables_f16[5].data_ptr()),
        ]
        self.plan = native_plan.model_plan(self)
        self.can_graph = torch.version.hip is None and self.dev_info.is_nvidia
        # Tensor-Core fast-path strictly CUDA-only (`torch.version.hip is None`), never ROCm.
        self._tc_fastpath = None
        if self.can_graph and self.weight_mode != "packed":
            if self.device.type == "cuda" and getattr(self.lib, "box12_init_mma_attrs", None) is not None:
                with torch.cuda.device(self.device):
                    rc = self.lib.box12_init_mma_attrs()
                    if rc != 0:
                        raise RuntimeError(f"box12_init_mma_attrs failed with CUDA error {rc}")
            from .tc_fastpath import TCFastPath

            self._tc_fastpath = TCFastPath(self, weight_mode=self.weight_mode)
        # Greedy graphs include argmax. Batch graphs also key on S and return all logits.
        self._graphs: dict[tuple, tuple[torch.cuda.CUDAGraph, NativeWorkspace]] = {}
        self._graph_finalizers: dict[int, weakref.finalize] = {}

    def radix_namespace(self, passes: int = 3, kv_mode: str = "tq", sliding_kv_mode: str = "bf16") -> tuple:
        """A page computed with a different dispatch or reduction policy isn't interchangeable."""
        mode = self.weight_mode
        if self.tier_plan is not None:
            mode += ":" + self.tier_plan.cache_fingerprint
        policy = (
            self.sk_gu_b1, self.sk_dn_b1, self.sk_b5c_b1, self.tq_splits,
            prefill_chunk_size(self), self.dev_info.arch_tag,
            os.environ.get("SGLANG_TRELLIS_SLIDING_SPLITS", ""),
            os.environ.get("SGLANG_TRELLIS_FP8_GU_CFG", ""),
            os.environ.get("SGLANG_TRELLIS_FP8_DN_CFG", ""),
            os.environ.get("SGLANG_TRELLIS_MOE_MMA_VARIANT", ""),
            sliding_kv_mode,
        )
        return self.model_sha, (mode, policy), kv_mode, passes, self.tc_batch_threshold

    def _uses_tc(self, batch: int) -> bool:
        # Turing has no BF16 MMA. Keep its original Wave32 path, including S >= 16.
        return self.can_graph and self.dev_info.supports_bf16 and batch >= self.tc_batch_threshold

    def _batch_graph_allowed(self, batch: int) -> bool:
        # Do not accumulate one graph workspace per arbitrary scheduler tail width.
        return self.can_graph and (batch <= 8 or batch in (16, 32, 64, 128))

    def _guard_graph(self, cache: Box12KVCache, batch: int) -> None:
        if self.device.type != "cuda":
            return
        histories = sum(t.nbytes for visit in cache.visits for t in visit.conv.values())
        projected = native_workspace_bytes(self.cfg, batch, self.ws.max_splits, self.ws.vocab_size)
        enforce_vram_budget(self.device, projected + histories, f"capture workspace + histories (B={batch})")

    def _graph_key(self, cache: Box12KVCache, *shape: int) -> tuple:
        # Captures bake in the launch grid and tile/split policy, even if a later sweep changes env or sk_*.
        pool = getattr(cache, "_page_pool", None)
        pool_gen = getattr(pool, "pool_generation", 0) if pool is not None else 0
        eff_b = cache.num_streams if cache.num_streams > 1 else 1
        end = (max(cache.lengths) + 1) if cache.num_streams > 1 else (cache.length + 1)
        part_bs_cap = max(self.ws.max_splits * min(eff_b, 8), eff_b * 16)
        eff_tq_splits = compute_adaptive_tq_splits(
            eff_b, end, getattr(cache, "page_size", 32),
            base_splits=min(self.tq_splits, self.ws.max_splits),
            part_bs_cap=part_bs_cap,
            sm_count=self.sm_count,
            is_capturing=True,
        )
        if cache.kv_mode == "tq" and cache.num_streams > 1 and self.dev_info.arch_tag == "sm_75":
            eff_tq_splits = min(eff_tq_splits, getattr(cache, "max_pages", 1))
        return (
            id(cache), *shape, cache.kv_mode, self.sk_gu_b1, self.sk_dn_b1, self.sk_b5c_b1,
            self.tq_splits, eff_tq_splits,
            self.weight_mode, self.tc_batch_threshold,
            os.environ.get("SGLANG_TRELLIS_SLIDING_SPLITS", ""),
            os.environ.get("SGLANG_TRELLIS_FP8_GU_CFG", ""),
            os.environ.get("SGLANG_TRELLIS_FP8_DN_CFG", ""),
            os.environ.get("SGLANG_TRELLIS_MOE_MMA_VARIANT", ""),
            os.environ.get("SGLANG_TRELLIS_ENABLE_MEGAKERNEL", ""),
            os.environ.get("SGLANG_TRELLIS_DISABLE_MEGAKERNEL", ""),
            getattr(cache, "sliding_kv_mode", "bf16"),
            pool_gen,
        )

    def _stream(self) -> int:
        return int(torch.cuda.current_stream(self.device).cuda_stream)

    def _b5c(self, x_ptr: int, w: Wave32B5CView, out_bf16_ptr: int, out_f32_ptr: int, B: int, ws: NativeWorkspace, *, sk: int | None = None, softcap: float = 0.0) -> None:
        if sk is None:
            # Keep Split-K identical across B=1..8 (full DSpark verify range) for bit-exact parity!
            sk = self.sk_b5c_b1 if (w.rows <= 4096 and B <= 8) else (2 if w.rows <= 4096 else 1)
        part_ptr = int(ws.part_gu.data_ptr()) if sk > 4 else int(ws.part_b5c.data_ptr())
        rc = self.lib.box12_b5c_linear_launch(
            w.words_ptr, w.scales_ptr, x_ptr, part_ptr,
            out_bf16_ptr, out_f32_ptr, B, w.rows, w.cols, sk, float(softcap), self._stream(),
        )
        assert rc == 0, f"b5c launch failed rc={rc}"

    def _depth_mix(
        self,
        bf16_ptrs: list[int],
        last_f32_ptr: int,
        query_ptr: int,
        Q: int,
        B: int,
        ws: NativeWorkspace,
        *,
        norm_w_ptrs: tuple[int, int, int] = (0, 0, 0),
        out_f32_ptr: int = 0,
        out_bf16_ptr: int = 0,
    ) -> None:
        n = len(bf16_ptrs)
        p = bf16_ptrs + [0] * (8 - n)
        rc = self.lib.box12_depth_mix_launch(
            p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7],
            n, last_f32_ptr, query_ptr, Q,
            norm_w_ptrs[0], norm_w_ptrs[1], norm_w_ptrs[2],
            out_f32_ptr, out_bf16_ptr, B, self.cfg.hidden_size, float(self.cfg.rms_norm_epsilon), self._stream(),
        )
        assert rc == 0, f"depth_mix failed rc={rc}"

    def _run_48_visits_core(
        self,
        B: int,
        cache: Box12KVCache,
        ws: NativeWorkspace,
        *,
        passes: int = 3,
        return_all_logits: bool = False,
        skip_logits: bool = False,
        dspark_taps: torch.Tensor | None = None,
        capture_dict: dict[tuple[int, str], torch.Tensor] | None = None,
        prepared_plan: native_plan.Box12CachePlan | None = None,
    ) -> None:
        """Enqueue the target as a single C call, with no device readback."""
        _check_batch(B, ws.max_batch)
        if cache.num_streams > 1 and (B != cache.num_streams or capture_dict is not None):
            raise ValueError("Multi-stream decode needs one token per stream and no conv capture")
        taps_ptr = stride = 0
        if dspark_taps is not None:
            H = self.cfg.hidden_size
            if (dspark_taps.ndim != 3 or dspark_taps.size(0) < B or dspark_taps.shape[1:] != (4, H)
                    or dspark_taps.stride()[1:] != (H, 1) or dspark_taps.stride(0) < 4 * H
                    or dspark_taps.dtype != torch.float32 or dspark_taps.device != ws.hidden.device):
                raise ValueError("Expected FP32 [B, 4, hidden_size] device taps with packed slots")
            taps_ptr, stride = dspark_taps.data_ptr(), dspark_taps.stride(0)
        is_capturing = bool(self.can_graph and torch.cuda.is_current_stream_capturing())
        splits = _launch_splits(self, cache, ws, B, capturing=is_capturing)

        if not 0 <= passes <= self.cfg.loop_passes:
            raise ValueError("Invalid number of target passes")
        if self._uses_tc(B):
            if self._tc_fastpath is None:
                if is_capturing:
                    raise RuntimeError("Warm TC weights before capture")
                from .tc_fastpath import TCFastPath

                self._tc_fastpath = TCFastPath(self, weight_mode=self.weight_mode)
            self._tc_fastpath.run_48_visits(
                B,
                cache,
                ws,
                passes=passes,
                return_all_logits=return_all_logits,
                tq_n_splits=splits,
                skip_logits=skip_logits,
                dspark_taps=dspark_taps,
                capture_dict=capture_dict,
                prepared_plan=prepared_plan,
            )
            self.dispatch_counts["tc"] += 1
            return

        plan = native_plan.resolve_cache_plan(cache, prepared_plan, capture_dict, B)
        self.plan.sk_gu_b1, self.plan.sk_dn_b1, self.plan.sk_b5c_b1 = self.sk_gu_b1, self.sk_dn_b1, self.sk_b5c_b1
        rc = self.lib.box12_forward_48_visits_launch(
            self.plan, plan, ws.plan, B, passes, -1 if skip_logits else int(return_all_logits),
            splits, taps_ptr, stride, self._stream(),
        )
        if rc:
            raise RuntimeError(f"48-visit launch failed rc={rc}")
        self.dispatch_counts["wave32"] += 1

    @torch.no_grad()
    def forward_tokens(
        self,
        token_ids: torch.Tensor,
        cache: Box12KVCache,
        *,
        num_passes: int | None = None,
        return_all_logits: bool = False,
        dspark_taps_out: list[torch.Tensor] | None = None,
        capture_dict: dict[tuple[int, str], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        passes = cfg.loop_passes if num_passes is None else int(num_passes)
        if cache.num_streams != 1:
            raise ValueError("Use decode_batch_step for a multi-stream cache")
        n = int(token_ids.shape[0])
        if n == 0:
            raise ValueError("token_ids must be non-empty")
        if cache.length + n > cache.max_seq_len:
            raise ValueError(f"KV capacity exceeded: {cache.length} + {n} > {cache.max_seq_len}")
        cache.active_passes = passes

        chunks_out = []
        chunk_sz = prefill_chunk_size(self)
        taps_scratch = (
            torch.empty((chunk_sz, 4, cfg.hidden_size), dtype=torch.float32, device=self.device)
            if dspark_taps_out is not None
            else None
        )
        for s0 in range(0, n, chunk_sz):
            s1 = min(s0 + chunk_sz, n)
            B = s1 - s0
            start_pos = cache.length
            cache.check_capacity(start_pos, B)
            cache.ensure_stream_pages(0, start_pos + B, write_start=start_pos)
            sub_ids = token_ids[s0:s1]
            if B == 1 and not sub_ids.is_cuda:
                self.ws.embed_in[0].copy_(self.w.embed_weight[int(sub_ids[0])], non_blocking=True)
            elif self.w.embed_on_gpu:
                self.ws.embed_in[:B].copy_(self.w.embed_weight[sub_ids.to(self.device)])
            else:
                self.ws.embed_in[:B].copy_(self.w.embed_weight[sub_ids.to("cpu")], non_blocking=True)
            self._positions(self.ws, start_pos, B)
            is_last = (s1 == n)
            self._run_48_visits_core(
                B, cache, self.ws, passes=passes, return_all_logits=return_all_logits,
                skip_logits=not (is_last or return_all_logits),
                dspark_taps=taps_scratch, capture_dict=capture_dict,
            )
            cache.length = start_pos + B
            if dspark_taps_out is not None and taps_scratch is not None:
                dspark_taps_out.append(taps_scratch[:B].clone())
            if return_all_logits:
                chunks_out.append(self.ws.logits[:B].clone())
            elif is_last:
                chunks_out.append(self.ws.logits[:1].clone())
        return torch.cat(chunks_out, dim=0) if return_all_logits else chunks_out[-1]

    @torch.no_grad()
    def forward_chunk_probe(
        self,
        token_ids: torch.Tensor,
        cache: Box12KVCache,
        *,
        passes: int | None = None,
        return_all_logits: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run one chunk (<= ws.max_batch) and capture all 48 visits' residuals, attention outputs, and routing."""
        cfg = self.cfg
        n_passes = cfg.loop_passes if passes is None else int(passes)
        B = int(token_ids.shape[0])
        _check_batch(B, self.ws.max_batch)
        if cache.num_streams != 1:
            raise ValueError("forward_chunk_probe requires single-stream cache")
        start_pos = cache.length
        cache.check_capacity(start_pos, B)
        splits = _launch_splits(self, cache, self.ws, B)
        cache.ensure_stream_pages(0, start_pos + B, write_start=start_pos)
        cache.active_passes = n_passes

        if B == 1 and not token_ids.is_cuda:
            self.ws.embed_in[0].copy_(self.w.embed_weight[int(token_ids[0])], non_blocking=True)
        elif self.w.embed_on_gpu:
            self.ws.embed_in[:B].copy_(self.w.embed_weight[token_ids.to(self.device)])
        else:
            self.ws.embed_in[:B].copy_(self.w.embed_weight[token_ids.to("cpu")], non_blocking=True)
        self._positions(self.ws, start_pos, B)

        H, E = cfg.hidden_size, cfg.experts
        p_hidden = torch.empty((48, B, H), dtype=torch.bfloat16, device=self.device)
        p_att = torch.empty((48, B, H), dtype=torch.bfloat16, device=self.device)
        p_router = torch.empty((48, B, E), dtype=torch.float32, device=self.device)
        p_exp_ids = torch.empty((48, B, cfg.experts_per_token), dtype=torch.int32, device=self.device)
        p_route_w = torch.empty((48, B, cfg.experts_per_token), dtype=torch.float32, device=self.device)

        plan = native_plan.cache_plan(cache, None, B)
        self.plan.sk_gu_b1, self.plan.sk_dn_b1, self.plan.sk_b5c_b1 = self.sk_gu_b1, self.sk_dn_b1, self.sk_b5c_b1
        rc = self.lib.box12_forward_48_visits_probe_launch(
            self.plan, plan, self.ws.plan, B, n_passes, int(return_all_logits), splits,
            p_hidden.data_ptr(), p_att.data_ptr(), p_router.data_ptr(), p_exp_ids.data_ptr(), p_route_w.data_ptr(),
            self._stream(),
        )
        if rc:
            raise RuntimeError(f"48-visit probe launch failed rc={rc}")
        cache.length = start_pos + B
        out: dict[str, torch.Tensor] = {
            "hidden": p_hidden,
            "att_out": p_att,
            "router_scores": p_router,
            "exp_ids": p_exp_ids,
            "route_w": p_route_w,
        }
        if return_all_logits:
            out["logits"] = self.ws.logits[:B].clone()
        else:
            out["logits"] = self.ws.logits[:1].clone()
        return out

    def _positions(self, ws: NativeWorkspace, start: int, B: int) -> None:
        _check_batch(B, ws.max_batch)
        rc = self.lib.box12_positions_launch(ws.plan, start, B, self._stream())
        if rc:
            raise RuntimeError(f"Position launch failed rc={rc}")

    def _decode_step_eager(self, tok_id: int, cache: Box12KVCache, passes: int) -> int:
        # The embedding may be pinned host memory. Index one row directly, never
        # construct an index tensor, copy logits, or allocate an argmax result.
        ws = self.ws
        pos = cache.length
        cache.check_capacity(pos, 1)
        cache.ensure_stream_pages(0, pos + 1, write_start=pos)
        cache.active_passes = passes
        ws.embed_in[0].copy_(self.w.embed_weight[tok_id], non_blocking=True)
        self._positions(ws, pos, 1)
        self._run_48_visits_core(1, cache, ws, passes=passes)
        cache.length = pos + 1
        torch.argmax(ws.logits[0], out=ws.next_tok_i64[0])
        return int(ws.next_tok_i64[0].item())

    @torch.no_grad()
    def decode_step_captured(self, tok_id: int, cache: Box12KVCache, *, passes: int = 3) -> int:
        """CUDA Graph-captured B=1 decode step (NVIDIA CUDA only; ROCm gfx1200 falls back to eager)."""
        if not self.can_graph:
            return self._decode_step_eager(tok_id, cache, passes)

        pos = cache.length
        cache.check_capacity(pos, 1)
        # Allocate/CoW/grow pages BEFORE looking up _graph_key so a pool growth refreshes the key.
        cache.ensure_stream_pages(0, pos + 1, write_start=pos)
        key = self._graph_key(cache, passes)
        if key not in self._graphs:
            saved_len = pos
            self._guard_graph(cache, 1)
            ws_g = NativeWorkspace(self.cfg, max_batch=1, device=self.device, max_splits=max(64, self.tq_splits), vocab_size=self.w.unembed.rows)
            ws_g.embed_in.zero_()
            # Save cache state on current stream BEFORE capture stream waits on it (prevents warmup/snapshot race!)
            saved_conv = cache.snapshot_visits(range(48))
            s = torch.cuda.Stream(self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            try:
                with torch.cuda.stream(s):
                    # Warmup 2 runs before capture (populates stream state)
                    for _ in range(2):
                        ws_g.pos_i32.fill_(saved_len)
                        ws_g.seq_len_i32.fill_(saved_len + 1)
                        self._run_48_visits_core(1, cache, ws_g, passes=passes, return_all_logits=False)
                        torch.argmax(ws_g.logits[0], out=ws_g.next_tok_i64[0])
                    cache.restore_visits(range(48), saved_conv)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
                        self._run_48_visits_core(1, cache, ws_g, passes=passes, return_all_logits=False)
                        torch.argmax(ws_g.logits[0], out=ws_g.next_tok_i64[0])
            finally:
                torch.cuda.current_stream(self.device).wait_stream(s)
                cache.restore_visits(range(48), saved_conv)
                cache.length = saved_len
            self._remember_graph(cache, key, g, ws_g)

        g, ws_g = self._graphs[key]
        if self.w.embed_on_gpu:
            ws_g.embed_in[0].copy_(self.w.embed_weight[tok_id])
        else:
            ws_g.embed_in[0].copy_(self.w.embed_weight[tok_id], non_blocking=True)
        ws_g.pos_i32.fill_(pos)
        ws_g.seq_len_i32.fill_(pos + 1)
        g.replay()
        self.dispatch_counts["graph_replay"] += 1
        cache.active_passes = passes
        cache.length = pos + 1
        return int(ws_g.next_tok_i64[0].item())

    def _remember_graph(self, cache, key, g, ws_g) -> None:
        cid = id(cache)
        pool_gen = key[-1]
        for old_k in [k for k in self._graphs if k[0] == cid and k[-1] != pool_gen]:
            self._graphs.pop(old_k, None)
        self._graphs[key] = (g, ws_g)
        if cid not in self._graph_finalizers:
            def _evict_cache_graphs(graphs_dict=self._graphs, fins=self._graph_finalizers, target_cid=cid) -> None:
                for k in [k for k in graphs_dict if k[0] == target_cid]:
                    graphs_dict.pop(k, None)
                fins.pop(target_cid, None)
            self._graph_finalizers[cid] = weakref.finalize(cache, _evict_cache_graphs)

    def _capture_batch(self, cache: Box12KVCache, passes: int, key: tuple) -> None:
        # Only the conv histories advance destructively. Warmups write the same
        # private KV slot that the first replay overwrites before reading it.
        S = cache.num_streams
        self._guard_graph(cache, S)
        ws = NativeWorkspace(self.cfg, S, self.device, self.ws.max_splits, self.ws.vocab_size)
        ws.embed_in.zero_()
        self._batch_positions(ws, cache.lengths)
        histories = [(t, t.clone()) for visit in cache.visits for t in visit.conv.values()]
        side = torch.cuda.Stream(self.device)
        current = torch.cuda.current_stream(self.device)
        side.wait_stream(current)
        try:
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._run_48_visits_core(S, cache, ws, passes=passes, return_all_logits=True)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=side, capture_error_mode="thread_local"):
                    self._run_48_visits_core(S, cache, ws, passes=passes, return_all_logits=True)
        finally:
            current.wait_stream(side)
            for hist, saved in histories:
                hist.copy_(saved)
        self._remember_graph(cache, key, g, ws)

    @staticmethod
    def _batch_positions(ws: NativeWorkspace, lengths: list[int]) -> None:
        pos = ws.pos_i32[:len(lengths)]
        if min(lengths) == max(lengths):
            pos.fill_(lengths[0])
        else:
            pos.copy_(torch.tensor(lengths, dtype=torch.int32, device="cpu"), non_blocking=True)
        torch.add(pos, 1, out=ws.seq_len_i32[:len(lengths)])

    @torch.no_grad()
    def decode_batch_step(
        self, token_ids: torch.Tensor, cache: Box12KVCache, *, passes: int = 3, use_graph: bool | None = None,
    ) -> torch.Tensor:
        """Consume one token per sequence. The [S,V] view lasts until the next workspace use."""
        S = cache.num_streams
        _check_batch(S, self.ws.max_batch)
        if token_ids.shape != (S,) or len(cache.lengths) != S:
            raise ValueError(f"Expected [{S}] token IDs and lengths within workspace capacity {self.ws.max_batch}")
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer token IDs")
        if min(cache.lengths) < cache.shared_pages * cache.page_size:
            raise ValueError("Cannot write to shared prompt pages")
        cache.check_capacity(max(cache.lengths), 1)
        if cache.is_pooled:
            for s in range(S):
                cache.ensure_stream_pages(s, cache.lengths[s] + 1, write_start=cache.lengths[s])
        g, ws = None, self.ws
        if use_graph is not False and self._batch_graph_allowed(S):
            key = self._graph_key(cache, S, passes)
            if key not in self._graphs:
                self._capture_batch(cache, passes, key)
            g, ws = self._graphs[key]

        weight = self.w.embed_weight
        if self.w.embed_on_gpu:
            ws.next_tok_i64[:S].copy_(token_ids, non_blocking=True)
            torch.index_select(weight, 0, ws.next_tok_i64[:S], out=ws.embed_in[:S])
        else:
            ws.embed_in[:S].copy_(weight.index_select(0, token_ids.cpu()), non_blocking=True)
        self._batch_positions(ws, cache.lengths)
        if g is None:
            self._run_48_visits_core(S, cache, ws, passes=passes, return_all_logits=True)
        else:
            g.replay()
            self.dispatch_counts["graph_replay"] += 1
            if self._uses_tc(S):
                self.dispatch_counts["tc_graph_replay"] += 1
        cache.active_passes = passes
        cache.lengths[:] = [p + 1 for p in cache.lengths]
        return ws.logits[:S]

    @torch.no_grad()
    def generate_batch_sampled(
        self, prompt_ids: list[int], *, num_streams: int = 8, max_new_tokens: int = 128,
        temperature: float = 0.8, top_p: float = 0.95, seed: int = 0,
        eos_token_id: int | None = None, kv_mode: str = "tq",
        sliding_kv_mode: str | None = None,
        page_pool: SharedTQPagePool | None = None,
        use_graph: bool | None = None,
        detect_exact_loop: bool = True,
        heartbeat_s: float = 60.0,
    ) -> tuple[list[list[int]], list[list[float]], dict]:
        """Sample independent completions and return raw (pre-temperature, pre-top-p) logprobs."""
        S = num_streams
        if not prompt_ids or max_new_tokens < 1 or not 1 <= S <= self.ws.max_batch:
            raise ValueError("Expected a prompt, positive token count and stream count within workspace capacity")
        if not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1:
            raise ValueError("Expected positive finite temperature and 0 < top_p <= 1")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        rng = torch.Generator(device=self.device).manual_seed(seed)
        capacity = len(prompt_ids) + max_new_tokens
        sl_mode = sliding_kv_mode if sliding_kv_mode is not None else (
            page_pool.sliding_kv_mode if page_pool is not None else "bf16"
        )
        active_pool = page_pool
        if kv_mode == "tq" and active_pool is None:
            page_sz = 32
            full = len(prompt_ids) // page_sz
            shared = full if S > 1 else 0
            max_pages = (capacity + page_sz - 1) // page_sz
            eager_bytes = (shared + S * (max_pages - shared)) * page_sz * tq_global_bytes_per_token(self.cfg, "tq")
            if eager_bytes > LAZY_TQ_EAGER_BYTES:
                active_pool = make_lazy_tq_pool(
                    self.cfg,
                    num_streams=S,
                    prompt_len=len(prompt_ids),
                    max_seq_len=capacity,
                    sliding_kv_mode=sl_mode,
                    device=self.device,
                )

        if active_pool is not None and kv_mode == "tq":
            prefill = active_pool.allocate_stream_view(
                max_seq_len=len(prompt_ids), num_streams=1, sliding_kv_mode=sl_mode,
            )
        else:
            prefill = Box12KVCache(
                self.cfg, max_seq_len=len(prompt_ids), kv_mode=kv_mode,
                sliding_kv_mode=sl_mode, device=self.device,
            )
        cache: Box12KVCache | None = None
        try:
            try:
                logits = self.forward_tokens(torch.tensor(prompt_ids, dtype=torch.long), prefill).expand(S, -1)
                cache = Box12KVCache.fork_from_prefill(
                    prefill, S, max_seq_len=capacity, page_pool=active_pool,
                )
            finally:
                if prefill.is_pooled:
                    prefill.reset()
                del prefill
            # Allow for sampling scores, sort indices and temporary sort/scan storage.
            sampler_bytes = S * self.ws.vocab_size * 8 * torch.float32.itemsize
            if self.device.type == "cuda":
                enforce_vram_budget(self.device, sampler_bytes, "top-p sampling")
            # Without early termination, a host read per token only serializes sampling.
            defer_reads = self.dev_info.arch_tag == "sm_75" and self.w.embed_on_gpu and eos_token_id is None
            if defer_reads:
                sampled_ids = torch.empty((max_new_tokens, S), dtype=torch.long, device=self.device)
                sampled_lp = torch.empty((max_new_tokens, S), dtype=torch.float32, device=self.device)
            sequences = [[] for _ in range(S)]
            logprobs = [[] for _ in range(S)]
            done = [False] * S
            stop_reasons = ["length"] * S
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            decode_start = prefilled = last_hb = time.perf_counter()
            for step in range(max_new_tokens):
                logits_f = logits.float()
                raw_lp_all = F.log_softmax(logits_f, dim=-1)
                if temperature == 1.0:
                    probs = raw_lp_all.exp()
                else:
                    probs = F.softmax(logits_f / temperature, dim=-1)
                if top_p < 1:
                    probs, order = probs.sort(dim=-1, descending=True)
                    # Keep the token that crosses the threshold. multinomial accepts unnormalized weights.
                    probs.masked_fill_(probs.cumsum(-1) - probs >= top_p, 0)
                    choice = torch.multinomial(probs, 1, generator=rng)
                    choice = order.gather(1, choice)
                else:
                    choice = torch.multinomial(probs, 1, generator=rng)
                raw = raw_lp_all.gather(1, choice).squeeze(1)
                del raw_lp_all, probs
                ids = choice.squeeze(1)
                if defer_reads:
                    sampled_ids[step].copy_(ids)
                    sampled_lp[step].copy_(raw)
                else:
                    if not self.w.embed_on_gpu:
                        ids = ids.cpu()
                    check_loop = detect_exact_loop and step >= 4095 and ((step + 1) & 255) == 0
                    for i, (tok, lp) in enumerate(zip(ids.tolist(), raw.tolist())):
                        if not done[i]:
                            sequences[i].append(tok)
                            logprobs[i].append(lp)
                            if tok == eos_token_id:
                                done[i] = True
                                stop_reasons[i] = "eos"
                            elif check_loop:
                                per = _has_exact_repetition_loop(sequences[i])
                                if per > 0:
                                    done[i] = True
                                    stop_reasons[i] = "exact_loop"
                                    print(
                                        f"[actor-loop-abort] stream={i}/{S} step={step+1} exact_period={per} wall={time.perf_counter()-start:.1f}s",
                                        flush=True,
                                    )
                    if heartbeat_s > 0 and ((step + 1) & 255) == 0:
                        now_hb = time.perf_counter()
                        if now_hb - last_hb >= heartbeat_s:
                            last_hb = now_hb
                            act_n = sum(not d for d in done)
                            max_l = max((len(s) for s in sequences), default=0)
                            print(
                                f"[actor-hb] step={step+1} active={act_n}/{S} max_len={max_l} wall={now_hb-start:.1f}s",
                                flush=True,
                            )
                    if all(done):
                        break
                if step == 0:
                    # Decode throughput excludes first tokens drawn from prefill logits.
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    decode_start = time.perf_counter()
                if step + 1 < max_new_tokens:
                    logits = self.decode_batch_step(ids, cache, use_graph=use_graph)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            if defer_reads:
                sequences = sampled_ids.T.tolist()
                logprobs = sampled_lp.T.tolist()
        finally:
            if cache is not None and cache.is_pooled:
                cache.reset()
        end = time.perf_counter()
        total = sum(map(len, sequences))
        decode_s = end - decode_start if total > S else 0.0
        stats = {"total_gen_tokens": total, "wall_s": end - start, "prefill_s": prefilled - start,
                     "decode_s": decode_s, "end_to_end_tok_per_s": total / (end - start),
                     "decode_tok_per_s": (total - S) / decode_s if decode_s else 0.0,
                     "stop_reasons": stop_reasons}
        return sequences, logprobs, stats

    @torch.no_grad()
    def generate_greedy_fast(
        self,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 64,
        kv_mode: str = "tq",
        sliding_kv_mode: str | None = None,
        page_pool: SharedTQPagePool | None = None,
        use_graph: bool | None = None,
        cache: Box12KVCache | None = None,
    ) -> tuple[list[int], Box12KVCache, float]:
        if not prompt_ids or max_new_tokens < 1:
            raise ValueError("Expected a nonempty prompt and a positive token budget")
        use_graph = self.can_graph and use_graph is not False
        owns_cache = cache is None
        if owns_cache:
            capacity = len(prompt_ids) + max_new_tokens + 16
            sl_mode = sliding_kv_mode if sliding_kv_mode is not None else (
                page_pool.sliding_kv_mode if page_pool is not None else "bf16"
            )
            use_pool = page_pool
            if kv_mode == "tq" and use_pool is None:
                max_pages = (capacity + 31) // 32
                eager_bytes = max_pages * 32 * tq_global_bytes_per_token(self.cfg, "tq")
                if eager_bytes > LAZY_TQ_EAGER_BYTES:
                    use_pool = make_lazy_tq_pool(
                        self.cfg,
                        num_streams=1,
                        prompt_len=len(prompt_ids),
                        max_seq_len=capacity,
                        sliding_kv_mode=sl_mode,
                        device=self.device,
                    )
            if use_pool is not None and kv_mode == "tq":
                cache = use_pool.allocate_stream_view(
                    max_seq_len=capacity, num_streams=1, sliding_kv_mode=sl_mode,
                )
            else:
                if self.device.type == "cuda":
                    enforce_vram_budget(self.device, projected_bytes=250_000_000, label=f"Box12KVCache({kv_mode})")
                cache = Box12KVCache(
                    self.cfg, max_seq_len=capacity, kv_mode=kv_mode,
                    sliding_kv_mode=sl_mode, device=self.device,
                )
        try:
            lg = self.forward_tokens(torch.tensor(prompt_ids, dtype=torch.long), cache, return_all_logits=False)
            cur = int(torch.argmax(lg[0]).item())
            out = [cur]
            if max_new_tokens <= 1 or cur == self.cfg.end_of_sequence_token:
                return out, cache, 0.0

            # Warm capture outside decode timer if requested
            if use_graph and self._graph_key(cache, 3) not in self._graphs:
                # First token triggers capture once
                nxt = self.decode_step_captured(cur, cache, passes=3)
                out.append(nxt)
                cur = nxt

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            n_timed = 0
            while len(out) < max_new_tokens and cur != self.cfg.end_of_sequence_token:
                if use_graph:
                    cur = self.decode_step_captured(cur, cache, passes=3)
                else:
                    cur = self._decode_step_eager(cur, cache, passes=3)
                out.append(cur)
                n_timed += 1
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dt = time.perf_counter() - t0
            return out, cache, (n_timed / dt if dt > 0 else 0.0)
        except BaseException:
            if owns_cache and cache is not None and cache.is_pooled:
                cache.reset()
            raise

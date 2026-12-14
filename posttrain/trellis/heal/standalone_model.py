# SPDX-License-Identifier: FSL-1.1-ALv2
"""Zero-NeMo standalone Inkling-2-Mini QAH & RL model (`PP=1`, `PP=2`, `DP x PP=2`).

Loads directly from Thinking Machines' compact 19 GB NVFP4/MXFP8 `model-00001-of-00001.safetensors`
and our Box 12 `v945-bw-kkt` + `dense.fit-attn-b5c-out-b5c.safetensors` cuts:
  - Frozen teacher keeps experts packed in NVFP4 (L0-19) / MXFP8 (L20-23) (~9.5 GB per PP=2 stage)
    and unpacks 1 layer at a time into a shared 2.0 GB BF16 scratch buffer (~1.4 ms/layer).
  - Student attaches `TrellisTableBank` + `TrellisMoEPart` (`4.5 GB` packed per PP=2 stage) with
    optional `HostBucketState` (1-way async D2H + multi-threaded C++/OpenMP CPU AdamW).
  - Eliminates ALL NeMo AutoModel bottlenecks: zero 3x redundant `qkvr`, zero 24 GiB `profiles`,
    zero 9 GiB 4D `ShortConvolution` unfold, zero `[S, T, H]` `residual_mix` stack, zero 53 GB
    BF16 base-weight bloat, zero DTensor/FSDP2/HybridEP overhead.
  - Supports exact 50/50 `PP=2` (`L0..11` = 24 visits on stage 0, `L12..23` = 24 visits on stage 1)
    with only 7 boundary tensors (504 MB @ 16K) across the entire 48-visit forward pass!
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import shutil
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from cut import trellis as cut_trellis
from heal.fast_kernels import (
    FP8LinearPack,
    _active_kv_tile_range,
    _fa2_eff_q_chunk,
    _fa2_rel_attn_configs,
    _fa2_rel_bwd_dkv_gloop_kernel,
    _fa2_rel_bwd_dq_kernel,
    _fa2_rel_fwd_lse_kernel,
    _is_rocm,
    _rel_attn_bwd_delta_sink_kernel,
    _rel_attn_bwd_dkv_kernel,
    _rel_attn_bwd_dq_kernel,
    _rel_attn_fwd_lse_kernel,
    _slice_q_tiles_1h,
    _use_fa2_rel_attn,
    add_to_bf16_autograd,
    add_to_fp32_autograd,
    build_kv_tiles,
    build_rel_attn_tiles_cache,
    combine_experts_autograd,
    depth_mix_autograd,
    dynamic_conv_autograd,
    fp8_hardware_supported,
    grouped_gemm_autograd,
    grouped_gemm_bf16_trellis_autograd,
    grouped_gemm_fp8_fwd,
    grouped_gemm_fp8_trellis_autograd,
    l2_clip_autograd,
    message_gate_autograd,
    rel_attention_autograd,
    rms_norm_autograd,
    short_conv_autograd,
    sigmoid_gate_mul_autograd,
    softcapped_swiglu_interleaved_autograd,
    unpack_mxfp8_tensor_bf16,
    unpack_nvfp4_tensor_bf16,
)
from heal.student import _decode_block6_tensor
from heal.trellis import BIT_LR_MULTIPLIERS, BIT_WIDTHS, TrellisMoEPart, TrellisTableBank, sha256_table
from heal.turboquant_kv import (
    TurboQuantKVConfig,
    make_qjl_matrix,
    make_rht_signs,
    turboquant_kv_ste,
)
from reference.config import ROUTER_WEIGHT_SUM_EPSILON, TextConfig, read_text_config
from reference.model import CHECKPOINT_FILE, TEXT_PREFIX

logger = logging.getLogger(__name__)

# Exact 6 quantized attention matrices in `dense.fit-attn-b5c-out-b5c.safetensors`.
QUANT_ATTN_PROJS = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud")


@dataclass
class PackedBatchMeta:
    """Zero-bleed packed document metadata derived from `PackedWindows` batch tensors."""

    positions_i32: torch.Tensor  # [T] int32 (absolute positions for log_scaling tau)
    conv_positions_i32: torch.Tensor  # [T] int32 (0-based slice-local doc positions; row 0 is ALWAYS 0!)
    valid_mask: torch.Tensor  # [T] bool
    tau: torch.Tensor  # [T] fp32 log_scaling factor
    doc_starts: list[int]
    doc_lens: list[int]
    seq_len: int
    all_valid: bool = True
    rel_attn_tiles: dict[tuple[int, int, int, int], Any] = None  # type: ignore[assignment]
    use_kv_quant: bool = True

    @classmethod
    def from_batch(
        cls,
        position_ids: torch.Tensor,
        padding_mask: torch.Tensor | None,
        config: TextConfig,
        device: torch.device,
        *,
        use_kv_quant: bool = True,
    ) -> "PackedBatchMeta":
        pos_1d = position_ids.reshape(-1)
        t = int(pos_1d.shape[0])
        if padding_mask is not None:
            valid_1d = (~padding_mask.reshape(-1).bool())
        else:
            valid_1d = torch.ones((t,), dtype=torch.bool, device=pos_1d.device)

        # Derive contiguous document spans on CPU in O(num_docs) using nonzero.
        pos_cpu = pos_1d.detach().to("cpu", dtype=torch.int32)
        val_cpu = valid_1d.detach().to("cpu", dtype=torch.bool)
        conv_pos_cpu = torch.zeros((t,), dtype=torch.int32)
        if t == 0:
            doc_starts, doc_lens = [], []
        else:
            prev_val = torch.cat([torch.zeros(1, dtype=torch.bool), val_cpu[:-1]])
            starts_mask = val_cpu & ((pos_cpu == 0) | (~prev_val))
            starts_idx = torch.nonzero(starts_mask, as_tuple=False).reshape(-1).tolist()
            # Find where each document ends (next doc start, next pad, or end of sequence).
            next_val = torch.cat([val_cpu[1:], torch.zeros(1, dtype=torch.bool)])
            next_start = torch.cat([starts_mask[1:], torch.ones(1, dtype=torch.bool)])
            ends_mask = val_cpu & ((~next_val) | next_start)
            ends_idx = torch.nonzero(ends_mask, as_tuple=False).reshape(-1).tolist()
            if len(starts_idx) != len(ends_idx):
                raise RuntimeError(f"Malformed packed document layout: {len(starts_idx)} starts vs {len(ends_idx)} ends")
            doc_starts = [int(s) for s in starts_idx]
            doc_lens = [int(e - s + 1) for s, e in zip(starts_idx, ends_idx)]
            for ds, dl in zip(doc_starts, doc_lens):
                conv_pos_cpu[ds : ds + dl] = torch.arange(dl, dtype=torch.int32)

        pos_dev = pos_1d.to(device=device, dtype=torch.int32).contiguous()
        conv_pos_dev = conv_pos_cpu.to(device=device, dtype=torch.int32).contiguous()
        val_dev = valid_1d.to(device=device, dtype=torch.bool).contiguous()
        ratio = ((pos_dev.float() + 1.0) / float(config.log_scaling_floor)).clamp(min=1.0)
        tau = (1.0 + float(config.log_scaling_alpha) * torch.log(ratio)).contiguous()
        all_valid = bool(val_cpu.all().item())
        return cls(
            positions_i32=pos_dev,
            conv_positions_i32=conv_pos_dev,
            valid_mask=val_dev,
            tau=tau,
            doc_starts=doc_starts,
            doc_lens=doc_lens,
            seq_len=t,
            all_valid=all_valid,
            rel_attn_tiles={},
            use_kv_quant=bool(use_kv_quant),
        )


class PackedTeacherExperts(nn.Module):
    """Compact NVFP4 / MXFP8 teacher experts (BF16 on-demand unpack OR zero-unpack pre-converted FP8!)."""

    def __init__(
        self,
        packed: dict[str, torch.Tensor],
        device: torch.device,
        *,
        use_fp8: bool = False,
        unpack_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.weight_format = "nvfp4" if "w13_weight_amax" in packed else "mxfp8"
        self.is_fp8 = bool(use_fp8)

        if self.is_fp8:
            # Unpack ONCE at load time using transient 1-layer scratch -> store compact per-row FP8
            # (~906 MB/layer = 10.9 GB/stage vs 11.5 GB packed+scratch, ZERO runtime unpack cost!).
            with torch.no_grad():
                if self.weight_format == "nvfp4":
                    for name, s_idx in (("w13", 0), ("w2", 1)):
                        fac = (
                            packed[f"{name}_weight_amax"].float()
                            / packed[f"{name}_weight_outer_scale_denominator"].float()
                        ).reshape(-1).to(device=device).contiguous()
                        buf = unpack_scratch[s_idx] if unpack_scratch is not None else None
                        w_bf = unpack_nvfp4_tensor_bf16(
                            packed[f"{name}_weight"].to(device=device).contiguous(),
                            packed[f"{name}_weight_scale"].to(device=device).contiguous(),
                            fac,
                            out=buf,
                        )
                        w_f8, w_sc = quantize_3d_per_row_fp8(w_bf)
                        self.register_buffer(f"{name}_f8", w_f8, persistent=False)
                        self.register_buffer(f"{name}_scale", w_sc, persistent=False)
                        del fac
                else:
                    for name, s_idx in (("w13", 0), ("w2", 1)):
                        buf = unpack_scratch[s_idx] if unpack_scratch is not None else None
                        w_bf = unpack_mxfp8_tensor_bf16(
                            packed[f"{name}_weight"].to(device=device).contiguous(),
                            packed[f"{name}_weight_scale"].to(device=device).contiguous(),
                            out=buf,
                        )
                        w_f8, w_sc = quantize_3d_per_row_fp8(w_bf)
                        self.register_buffer(f"{name}_f8", w_f8, persistent=False)
                        self.register_buffer(f"{name}_scale", w_sc, persistent=False)
            return

        for k, v in packed.items():
            self.register_buffer(k, v.to(device=device).contiguous(), persistent=False)
        if self.weight_format == "nvfp4":
            for name in ("w13", "w2"):
                fac = (
                    packed[f"{name}_weight_amax"].float() / packed[f"{name}_weight_outer_scale_denominator"].float()
                ).reshape(-1).to(device=device).contiguous()
                self.register_buffer(f"{name}_factor", fac, persistent=False)

    @torch.no_grad()
    def unpack_into(self, w13_out: torch.Tensor, w2_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.weight_format == "nvfp4":
            unpack_nvfp4_tensor_bf16(
                getattr(self, "w13_weight"),
                getattr(self, "w13_weight_scale"),
                getattr(self, "w13_factor"),
                out=w13_out,
            )
            unpack_nvfp4_tensor_bf16(
                getattr(self, "w2_weight"),
                getattr(self, "w2_weight_scale"),
                getattr(self, "w2_factor"),
                out=w2_out,
            )
        else:
            unpack_mxfp8_tensor_bf16(
                getattr(self, "w13_weight"),
                getattr(self, "w13_weight_scale"),
                out=w13_out,
            )
            unpack_mxfp8_tensor_bf16(
                getattr(self, "w2_weight"),
                getattr(self, "w2_weight_scale"),
                out=w2_out,
            )
        return w13_out, w2_out


MOE_TOKEN_CHUNK = 16384  # Caps routed rows <= 131,072 (grid-Y <= 2048 << 65,535; <= 1.4 GiB peak even at 1M!).
LONG_SEQ_THRESHOLD = 65536  # Above 64K (e.g. 1M Phase 2), stream token-local ops & Q/O attn in bounded chunks!
LONG_SEQ_CHUNK = 32768


class _AddToFP32Fn(torch.autograd.Function):
    """Chunked exact `a.float() + b.float()` using 1x FP32 output (9 GiB at 1M instead of 27 GiB)."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
        t = a.shape[0]
        out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
        with torch.no_grad():
            for t0 in range(0, t, chunk):
                t1 = min(t, t0 + chunk)
                out[t0:t1] = a[t0:t1].float() + b[t0:t1].float()
        ctx.dtypes = (a.dtype, b.dtype)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        da_dt, db_dt = ctx.dtypes
        return (
            dout.to(da_dt) if ctx.needs_input_grad[0] else None,
            dout.to(db_dt) if ctx.needs_input_grad[1] else None,
            None,
        )


class _AddFP32ToBF16Fn(torch.autograd.Function):
    """Chunked exact `(a_fp32 + b.float()).to(bf16)` using 1x BF16 output (4.5 GiB at 1M instead of 22.5 GiB)."""

    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
        t = a.shape[0]
        out = torch.empty(a.shape, dtype=torch.bfloat16, device=a.device)
        with torch.no_grad():
            for t0 in range(0, t, chunk):
                t1 = min(t, t0 + chunk)
                out[t0:t1] = (a[t0:t1].float() + b[t0:t1].float()).to(torch.bfloat16)
        ctx.dtypes = (a.dtype, b.dtype)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        da_dt, db_dt = ctx.dtypes
        return (
            dout.to(da_dt) if ctx.needs_input_grad[0] else None,
            dout.to(db_dt) if ctx.needs_input_grad[1] else None,
            None,
        )


def _eval_pre_attn_slice(
    is_sliding: bool,
    eps: float,
    attn_query: torch.Tensor,
    loop_qs: torch.Tensor | None,
    n0_w: torch.Tensor,
    n1_w: torch.Tensor | None,
    n2_w: torch.Tensor | None,
    ctrls: tuple[torch.Tensor | None, ...],
    cur_s: list[torch.Tensor],
    prev_s: list[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    dm = depth_mix_autograd(attn_query, cur_s, eps)
    mixed = [dm[0], dm[0], dm[0]] if is_sliding else [dm[0], dm[1], dm[2]]
    if loop_qs is not None:
        msgs3 = depth_mix_autograd(loop_qs[:3], prev_s, eps)
        mixed = [
            message_gate_autograd(mixed[i], msgs3[i], ctrls[3 * i], ctrls[3 * i + 1], ctrls[3 * i + 2], eps)  # type: ignore[arg-type]
            for i in range(3)
        ]
    if not is_sliding:
        assert n1_w is not None and n2_w is not None
        return (
            rms_norm_autograd(mixed[0], n0_w, eps),
            rms_norm_autograd(mixed[1], n1_w, eps),
            rms_norm_autograd(mixed[2], n2_w, eps),
        )
    if loop_qs is None:
        return (rms_norm_autograd(mixed[0], n0_w, eps),)
    return (
        rms_norm_autograd(mixed[0], n0_w, eps),
        rms_norm_autograd(mixed[1], n0_w, eps),
        rms_norm_autograd(mixed[2], n0_w, eps),
    )


_ACTIVE_CPU_GRAD_SINK: ContextVar[dict[int, torch.Tensor | None] | None] = ContextVar(
    "_ACTIVE_CPU_GRAD_SINK", default=None
)


@contextmanager
def _use_cpu_grad_sink(sink: dict[int, torch.Tensor | None] | None):
    """Route `_ChunkedPreAttnFn`/`_ChunkedPreMlpFn` CPU source grads into one shared buffer (no 2x host peak)."""
    tok = _ACTIVE_CPU_GRAD_SINK.set(sink)
    try:
        yield sink
    finally:
        _ACTIVE_CPU_GRAD_SINK.reset(tok)


class _ChunkedPreAttnFn(torch.autograd.Function):
    """Exact 1M-bounded `depth_mix + loop_messages + message_gate + rms_norm` (0.6 GiB vs 63 GiB!)."""

    @staticmethod
    def forward(
        ctx,
        is_sliding: bool,
        eps: float,
        chunk: int,
        n_cur: int,
        n_prev: int,
        attn_query: torch.Tensor,
        loop_qs: torch.Tensor | None,
        n0_w: torch.Tensor,
        n1_w: torch.Tensor | None,
        n2_w: torch.Tensor | None,
        a_dw: torch.Tensor | None,
        a_fw: torch.Tensor | None,
        a_gw: torch.Tensor | None,
        k_dw: torch.Tensor | None,
        k_fw: torch.Tensor | None,
        k_gw: torch.Tensor | None,
        v_dw: torch.Tensor | None,
        v_fw: torch.Tensor | None,
        v_gw: torch.Tensor | None,
        *sources: torch.Tensor,
    ):
        cur_sources = sources[:n_cur]
        prev_sources = sources[n_cur : n_cur + n_prev]
        t, h = cur_sources[0].shape
        dev = attn_query.device
        single = bool(is_sliding and loop_qs is None)
        n_out = 1 if single else 3
        outs = tuple(torch.empty((t, h), dtype=torch.bfloat16, device=dev) for _ in range(n_out))
        ctrls = (a_dw, a_fw, a_gw, k_dw, k_fw, k_gw, v_dw, v_fw, v_gw)
        with torch.no_grad():
            for t0 in range(0, t, chunk):
                t1 = min(t, t0 + chunk)
                cs = [s[t0:t1].to(dev, non_blocking=True) if s.device != dev else s[t0:t1] for s in cur_sources]
                ps = [s[t0:t1].to(dev, non_blocking=True) if s.device != dev else s[t0:t1] for s in prev_sources]
                ys = _eval_pre_attn_slice(is_sliding, eps, attn_query, loop_qs, n0_w, n1_w, n2_w, ctrls, cs, ps)
                for i in range(n_out):
                    outs[i][t0:t1] = ys[i]

        empty_t = torch.empty(0)
        opt_tensors = [
            attn_query,
            loop_qs if loop_qs is not None else empty_t,
            n0_w,
            n1_w if n1_w is not None else empty_t,
            n2_w if n2_w is not None else empty_t,
            *(c if c is not None else empty_t for c in ctrls),
        ]
        ctx.save_for_backward(*opt_tensors, *sources)
        ctx.src_ids = tuple(id(s) for s in sources)
        ctx.meta = (
            bool(is_sliding),
            float(eps),
            int(chunk),
            int(n_cur),
            int(n_prev),
            loop_qs is not None,
            n1_w is not None,
            n2_w is not None,
            tuple(c is not None for c in ctrls),
            n_out,
        )
        return outs

    @staticmethod
    def backward(ctx, *douts: torch.Tensor):
        is_sliding, eps, chunk, n_cur, n_prev, has_loop, has_n1, has_n2, has_ctrls, n_out = ctx.meta
        saved = ctx.saved_tensors
        attn_query = saved[0]
        loop_qs = saved[1] if has_loop else None
        n0_w = saved[2]
        n1_w = saved[3] if has_n1 else None
        n2_w = saved[4] if has_n2 else None
        ctrls = tuple(saved[5 + i] if has_ctrls[i] else None for i in range(9))
        sources = saved[14:]
        t = sources[0].shape[0]

        # Input indices in forward signature: 5=attn_query, 6=loop_qs, 7..9=norms, 10..18=ctrls, 19..=sources.
        param_list: list[tuple[int, torch.Tensor | None]] = [
            (5, attn_query),
            (6, loop_qs),
            (7, n0_w),
            (8, n1_w),
            (9, n2_w),
            *((10 + i, ctrls[i]) for i in range(9)),
        ]
        need_p = [(idx, p) for idx, p in param_list if p is not None and ctx.needs_input_grad[idx]]
        acc_p = {idx: torch.zeros_like(p, dtype=torch.float32) for idx, p in need_p}
        need_s = [i for i in range(len(sources)) if ctx.needs_input_grad[19 + i]]
        sink = _ACTIVE_CPU_GRAD_SINK.get()
        src_ids: tuple[int, ...] = getattr(ctx, "src_ids", ())
        acc_s: dict[int, torch.Tensor] = {}
        sink_s: dict[int, tuple[torch.Tensor, bool]] = {}
        for i in need_s:
            sid = src_ids[i] if i < len(src_ids) else -1
            if sink is not None and sid in sink:
                existing = sink[sid]
                if existing is None:
                    buf = torch.empty_like(sources[i])
                    sink[sid] = buf
                    sink_s[i] = (buf, True)
                else:
                    sink_s[i] = (existing, False)
            else:
                acc_s[i] = torch.empty_like(sources[i])

        dev = attn_query.device
        for t0 in range(0, t, chunk):
            t1 = min(t, t0 + chunk)
            with torch.enable_grad():
                p_map: dict[int, torch.Tensor | None] = {}
                targets: list[torch.Tensor] = []
                t_tags: list[tuple[str, int]] = []
                for idx, p in param_list:
                    if p is None:
                        p_map[idx] = None
                    elif idx in acc_p:
                        pc = p.detach().requires_grad_(True)
                        p_map[idx] = pc
                        targets.append(pc)
                        t_tags.append(("p", idx))
                    else:
                        p_map[idx] = p.detach()
                s_chunks: list[torch.Tensor] = []
                for i, s in enumerate(sources):
                    sc_raw = s[t0:t1].detach().to(dev, non_blocking=True) if s.device != dev else s[t0:t1].detach()
                    if i in acc_s or i in sink_s:
                        sc = sc_raw.requires_grad_(True)
                        targets.append(sc)
                        t_tags.append(("s", i))
                    else:
                        sc = sc_raw
                    s_chunks.append(sc)
                ys = _eval_pre_attn_slice(
                    is_sliding,
                    eps,
                    p_map[5],  # type: ignore[arg-type]
                    p_map[6],
                    p_map[7],  # type: ignore[arg-type]
                    p_map[8],
                    p_map[9],
                    tuple(p_map[10 + i] for i in range(9)),
                    s_chunks[:n_cur],
                    s_chunks[n_cur : n_cur + n_prev],
                )
                go = tuple(
                    (douts[i][t0:t1].to(dev, non_blocking=True) if douts[i].device != dev else douts[i][t0:t1]).contiguous()
                    for i in range(n_out)
                )
                grads = torch.autograd.grad(ys, targets, go, allow_unused=True) if targets else ()
            for (kind, key), g in zip(t_tags, grads):
                if g is None:
                    if kind == "s":
                        if key in acc_s:
                            acc_s[key][t0:t1].zero_()
                        else:
                            buf, first_w = sink_s[key]
                            if first_w:
                                buf[t0:t1].zero_()
                    continue
                if kind == "p":
                    acc_p[key].add_(g.float())
                elif key in acc_s:
                    acc_s[key][t0:t1] = g.to(device=acc_s[key].device, dtype=acc_s[key].dtype, non_blocking=False)
                else:
                    buf, first_w = sink_s[key]
                    g_dst = g.to(device=buf.device, dtype=buf.dtype, non_blocking=False)
                    if first_w:
                        buf[t0:t1] = g_dst
                    else:
                        buf[t0:t1].add_(g_dst)

        res: list[torch.Tensor | None] = [None] * (19 + len(sources))
        for idx, p in need_p:
            res[idx] = acc_p[idx].to(p.dtype)  # type: ignore[union-attr]
        for i in need_s:
            if i in acc_s:
                res[19 + i] = acc_s[i]
        return tuple(res)


def _eval_pre_mlp_slice(
    eps: float,
    mlp_query: torch.Tensor,
    loop_q3: torch.Tensor | None,
    norm_w: torch.Tensor,
    m_dw: torch.Tensor | None,
    m_fw: torch.Tensor | None,
    m_gw: torch.Tensor | None,
    cur_s: list[torch.Tensor],
    prev_s: list[torch.Tensor],
) -> torch.Tensor:
    y = depth_mix_autograd(mlp_query, cur_s, eps)[0]
    if loop_q3 is not None:
        msg = depth_mix_autograd(loop_q3, prev_s, eps)[0]
        assert m_dw is not None and m_fw is not None and m_gw is not None
        y = message_gate_autograd(y, msg, m_dw, m_fw, m_gw, eps)
    return rms_norm_autograd(y, norm_w, eps)


class _ChunkedPreMlpFn(torch.autograd.Function):
    """Exact 1M-bounded `depth_mix + optional(loop_msg3 + message_gate) + rms_norm` (0.4 GiB vs 36 GiB!)."""

    @staticmethod
    def forward(
        ctx,
        eps: float,
        chunk: int,
        n_cur: int,
        n_prev: int,
        mlp_query: torch.Tensor,
        loop_q3: torch.Tensor | None,
        norm_w: torch.Tensor,
        m_dw: torch.Tensor | None,
        m_fw: torch.Tensor | None,
        m_gw: torch.Tensor | None,
        *sources: torch.Tensor,
    ) -> torch.Tensor:
        cur_sources = sources[:n_cur]
        prev_sources = sources[n_cur : n_cur + n_prev]
        t, h = cur_sources[0].shape
        dev = mlp_query.device
        out = torch.empty((t, h), dtype=torch.bfloat16, device=dev)
        with torch.no_grad():
            for t0 in range(0, t, chunk):
                t1 = min(t, t0 + chunk)
                cs = [s[t0:t1].to(dev, non_blocking=True) if s.device != dev else s[t0:t1] for s in cur_sources]
                ps = [s[t0:t1].to(dev, non_blocking=True) if s.device != dev else s[t0:t1] for s in prev_sources]
                out[t0:t1] = _eval_pre_mlp_slice(eps, mlp_query, loop_q3, norm_w, m_dw, m_fw, m_gw, cs, ps)
        empty_t = torch.empty(0)
        ctx.save_for_backward(
            mlp_query,
            loop_q3 if loop_q3 is not None else empty_t,
            norm_w,
            m_dw if m_dw is not None else empty_t,
            m_fw if m_fw is not None else empty_t,
            m_gw if m_gw is not None else empty_t,
            *sources,
        )
        ctx.src_ids = tuple(id(s) for s in sources)
        ctx.meta = (float(eps), int(chunk), int(n_cur), int(n_prev), loop_q3 is not None)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        eps, chunk, n_cur, n_prev, has_loop = ctx.meta
        saved = ctx.saved_tensors
        mlp_query = saved[0]
        loop_q3 = saved[1] if has_loop else None
        norm_w = saved[2]
        m_dw = saved[3] if has_loop else None
        m_fw = saved[4] if has_loop else None
        m_gw = saved[5] if has_loop else None
        sources = saved[6:]
        t = sources[0].shape[0]

        param_list: list[tuple[int, torch.Tensor | None]] = [
            (4, mlp_query),
            (5, loop_q3),
            (6, norm_w),
            (7, m_dw),
            (8, m_fw),
            (9, m_gw),
        ]
        need_p = [(idx, p) for idx, p in param_list if p is not None and ctx.needs_input_grad[idx]]
        acc_p = {idx: torch.zeros_like(p, dtype=torch.float32) for idx, p in need_p}
        need_s = [i for i in range(len(sources)) if ctx.needs_input_grad[10 + i]]
        sink = _ACTIVE_CPU_GRAD_SINK.get()
        src_ids: tuple[int, ...] = getattr(ctx, "src_ids", ())
        acc_s: dict[int, torch.Tensor] = {}
        sink_s: dict[int, tuple[torch.Tensor, bool]] = {}
        for i in need_s:
            sid = src_ids[i] if i < len(src_ids) else -1
            if sink is not None and sid in sink:
                existing = sink[sid]
                if existing is None:
                    buf = torch.empty_like(sources[i])
                    sink[sid] = buf
                    sink_s[i] = (buf, True)
                else:
                    sink_s[i] = (existing, False)
            else:
                acc_s[i] = torch.empty_like(sources[i])

        dev = mlp_query.device
        for t0 in range(0, t, chunk):
            t1 = min(t, t0 + chunk)
            with torch.enable_grad():
                p_map: dict[int, torch.Tensor | None] = {}
                targets: list[torch.Tensor] = []
                t_tags: list[tuple[str, int]] = []
                for idx, p in param_list:
                    if p is None:
                        p_map[idx] = None
                    elif idx in acc_p:
                        pc = p.detach().requires_grad_(True)
                        p_map[idx] = pc
                        targets.append(pc)
                        t_tags.append(("p", idx))
                    else:
                        p_map[idx] = p.detach()
                s_chunks: list[torch.Tensor] = []
                for i, s in enumerate(sources):
                    sc_raw = s[t0:t1].detach().to(dev, non_blocking=True) if s.device != dev else s[t0:t1].detach()
                    if i in acc_s or i in sink_s:
                        sc = sc_raw.requires_grad_(True)
                        targets.append(sc)
                        t_tags.append(("s", i))
                    else:
                        sc = sc_raw
                    s_chunks.append(sc)
                yc = _eval_pre_mlp_slice(
                    eps,
                    p_map[4],  # type: ignore[arg-type]
                    p_map[5],
                    p_map[6],  # type: ignore[arg-type]
                    p_map[7],
                    p_map[8],
                    p_map[9],
                    s_chunks[:n_cur],
                    s_chunks[n_cur : n_cur + n_prev],
                )
                go = dout[t0:t1].to(dev, non_blocking=True) if dout.device != dev else dout[t0:t1]
                grads = torch.autograd.grad(yc, targets, go.contiguous(), allow_unused=True) if targets else ()
            for (kind, key), g in zip(t_tags, grads):
                if g is None:
                    if kind == "s":
                        if key in acc_s:
                            acc_s[key][t0:t1].zero_()
                        else:
                            buf, first_w = sink_s[key]
                            if first_w:
                                buf[t0:t1].zero_()
                    continue
                if kind == "p":
                    acc_p[key].add_(g.float())
                elif key in acc_s:
                    acc_s[key][t0:t1] = g.to(device=acc_s[key].device, dtype=acc_s[key].dtype, non_blocking=False)
                else:
                    buf, first_w = sink_s[key]
                    g_dst = g.to(device=buf.device, dtype=buf.dtype, non_blocking=False)
                    if first_w:
                        buf[t0:t1] = g_dst
                    else:
                        buf[t0:t1].add_(g_dst)

        res: list[torch.Tensor | None] = [None] * (10 + len(sources))
        for idx, p in need_p:
            res[idx] = acc_p[idx].to(p.dtype)  # type: ignore[union-attr]
        for i in need_s:
            if i in acc_s:
                res[10 + i] = acc_s[i]
        return tuple(res)


class _ChunkedLongSeqQAttnOutFn(torch.autograd.Function):
    """Exact 1M-bounded Q/Rel/Sink/Gate + RelFlashAttn + OutputProj (streams Q in `q_chunk` -> saves 30+ GiB!)."""

    @staticmethod
    def forward(
        ctx,
        qi: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        wq_du: torch.Tensor,
        wr_du: torch.Tensor,
        rel_proj: torch.Tensor,
        attn_sink_proj: torch.Tensor,
        gate_attn: torch.Tensor,
        wo_ud: torch.Tensor,
        q_l2_scale: torch.Tensor,
        rel_l2_scale: torch.Tensor,
        tau: torch.Tensor | None,
        doc_starts: list[int],
        doc_lens: list[int],
        window: int,
        q_chunk: int,
        nq: int,
        hd: int,
        r_dim: int,
        q_clip: float,
        r_clip: float,
        tiles_cache: dict[str, Any] | None,
    ) -> torch.Tensor:
        t, h_dim = qi.shape
        kc = k.contiguous()
        vc = v.contiguous()
        rp = rel_proj.contiguous()
        nkv = kc.shape[1]
        group = nq // nkv
        extent = rp.shape[1]
        dev = qi.device

        if tiles_cache is None:
            tiles_cache = build_rel_attn_tiles_cache(doc_starts, doc_lens, group, 64, 64, int(q_chunk), t, dev)
        use_fa2 = _use_fa2_rel_attn(dev, hd, extent)
        fwd_cfg, dq_cfg, dkv_cfg = _fa2_rel_attn_configs(dev, int(window), hd) if use_fa2 else ((64, 64, 4, 1), (64, 64, 4, 1), (64, 64, 4, 1))
        bm_f, bn_f, nw_f, ns_f = fwd_cfg
        if use_fa2 and bm_f in tiles_cache.get("q_chunks_1h", {}):
            q_chunks = tiles_cache["q_chunks_1h"][bm_f]
        elif use_fa2:
            q_chunks = [
                (q0, min(t, q0 + int(q_chunk)), _slice_q_tiles_1h(doc_starts, doc_lens, bm_f, q0, min(t, q0 + int(q_chunk)), dev))
                for q0 in range(0, t, int(q_chunk))
            ]
        else:
            q_chunks = tiles_cache["q_chunks"]

        out = torch.zeros((t, h_dim), dtype=torch.bfloat16, device=dev)
        lse_tot = torch.zeros((t, nq), dtype=torch.float32, device=dev)
        softmax_scale = hd**-0.5
        num_stages = 1 if _is_rocm() else 2
        rp_eff = rp.flip(1).contiguous() if use_fa2 else rp

        with torch.no_grad():
            for q0, q1, q_tiles in q_chunks:
                tq = q1 - q0
                num_tiles = q_tiles[0].shape[0]
                if num_tiles == 0:
                    continue
                qi_c = qi[q0:q1]
                tau_c = tau[q0:q1] if tau is not None else None
                q_c = l2_clip_autograd(F.linear(qi_c, wq_du).view(tq, nq, hd), q_clip, scale=q_l2_scale, tau=tau_c).contiguous()
                rel_c = l2_clip_autograd(F.linear(qi_c, wr_du).view(tq, nq, r_dim), r_clip, scale=rel_l2_scale, tau=tau_c).contiguous()
                sink_c = F.linear(qi_c, attn_sink_proj).contiguous()
                gate_c = F.linear(qi_c, gate_attn).contiguous()
                bias_c = (rel_c @ rp_eff).to(torch.bfloat16).contiguous()
                attn_out_c = torch.zeros((tq, nq * hd), dtype=torch.bfloat16, device=dev)
                if use_fa2:
                    _fa2_rel_fwd_lse_kernel[(num_tiles, nq)](
                        q_c,
                        kc,
                        vc,
                        bias_c,
                        sink_c,
                        attn_out_c,
                        lse_tot[q0:q1],
                        q_tiles[0],
                        q_tiles[1],
                        q_tiles[2],
                        q0,
                        tq,
                        softmax_scale,
                        q_c.stride(0),
                        q_c.stride(1),
                        kc.stride(0),
                        kc.stride(1),
                        vc.stride(0),
                        vc.stride(1),
                        bias_c.stride(0),
                        bias_c.stride(1),
                        sink_c.stride(0),
                        attn_out_c.stride(0),
                        lse_tot.stride(0),
                        G=group,
                        D=hd,
                        E=extent,
                        WINDOW=window,
                        BLOCK_M=bm_f,
                        BLOCK_N=bn_f,
                        REV_BIAS=True,
                        num_warps=nw_f,
                        num_stages=ns_f,
                    )
                else:
                    _rel_attn_fwd_lse_kernel[(num_tiles, nkv)](
                        q_c,
                        kc,
                        vc,
                        bias_c,
                        sink_c,
                        attn_out_c,
                        lse_tot[q0:q1],
                        q_tiles[0],
                        q_tiles[1],
                        q_tiles[2],
                        q0,
                        tq,
                        softmax_scale,
                        q_c.stride(0),
                        q_c.stride(1),
                        kc.stride(0),
                        kc.stride(1),
                        vc.stride(0),
                        vc.stride(1),
                        bias_c.stride(0),
                        bias_c.stride(1),
                        sink_c.stride(0),
                        attn_out_c.stride(0),
                        lse_tot.stride(0),
                        G=group,
                        D=hd,
                        E=extent,
                        WINDOW=window,
                        BLOCK_M=64,
                        BLOCK_N=64,
                        num_warps=4,
                        num_stages=num_stages,
                    )
                gated_c = sigmoid_gate_mul_autograd(attn_out_c, gate_c)
                out[q0:q1] = F.linear(gated_c, wo_ud)
                del q_c, rel_c, sink_c, gate_c, bias_c, attn_out_c, gated_c

        empty_t = torch.empty(0)
        ctx.save_for_backward(
            qi,
            kc,
            vc,
            wq_du,
            wr_du,
            rp,
            attn_sink_proj,
            gate_attn,
            wo_ud,
            q_l2_scale,
            rel_l2_scale,
            tau if tau is not None else empty_t,
            lse_tot,
        )
        ctx.has_tau = tau is not None
        ctx.tiles_cache = tiles_cache
        ctx.use_fa2 = use_fa2
        ctx.fa2_cfgs = (fwd_cfg, dq_cfg, dkv_cfg)
        ctx.doc_starts = doc_starts
        ctx.doc_lens = doc_lens
        ctx.meta = (int(window), int(nq), int(hd), int(r_dim), float(q_clip), float(r_clip))
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        qi, kc, vc, wq_du, wr_du, rp, attn_sink_proj, gate_attn, wo_ud, q_l2_scale, rel_l2_scale, tau_s, lse_tot = ctx.saved_tensors
        tau = tau_s if ctx.has_tau else None
        window, nq, hd, r_dim, q_clip, r_clip = ctx.meta
        t = qi.shape[0]
        nkv = kc.shape[1]
        group = nq // nkv
        extent = rp.shape[1]
        dev = qi.device
        softmax_scale = hd**-0.5

        need_qi = bool(ctx.needs_input_grad[0])
        need_k = bool(ctx.needs_input_grad[1])
        need_v = bool(ctx.needs_input_grad[2])
        d_qi = torch.zeros_like(qi) if need_qi else None
        dk = torch.zeros_like(kc, dtype=torch.float32) if (need_k or need_v) else None
        dv = torch.zeros_like(vc, dtype=torch.float32) if (need_k or need_v) else None

        use_fa2 = bool(ctx.use_fa2)
        fwd_cfg, dq_cfg, dkv_cfg = ctx.fa2_cfgs
        bm_f, bn_f, nw_f, ns_f = fwd_cfg
        bm_dq, bn_dq, nw_dq, ns_dq = dq_cfg
        bm_dkv, bn_dkv, nw_dkv, ns_dkv = dkv_cfg
        q_chunks_dq = (
            ctx.tiles_cache["q_chunks_1h"][bm_dq]
            if (use_fa2 and bm_dq in ctx.tiles_cache.get("q_chunks_1h", {}))
            else ctx.tiles_cache["q_chunks"]
        )
        q_chunks_fwd = (
            ctx.tiles_cache["q_chunks_1h"][bm_f]
            if (use_fa2 and bm_f in ctx.tiles_cache.get("q_chunks_1h", {}))
            else q_chunks_dq
        )
        kv_tiles = ctx.tiles_cache["kv_tiles"]
        num_kv_tiles = kv_tiles[0].shape[0]
        block_d = max(16, 1 << (hd - 1).bit_length())
        num_stages = 1 if _is_rocm() else 2
        dq_block_n = 32 if (hd >= 128 and num_stages >= 2) else 64
        dkv_block_m = 32 if (hd >= 128 and group <= 16 and num_stages >= 2) else 64
        rp_eff = rp.flip(1).contiguous() if use_fa2 else rp
        first_chunk = True

        for (q0, q1, q_tiles), (_, _, q_tiles_fwd) in zip(q_chunks_dq, q_chunks_fwd):
            tq = q1 - q0
            num_tiles = q_tiles[0].shape[0]
            if num_tiles == 0:
                continue
            tau_c = tau[q0:q1] if tau is not None else None
            with torch.enable_grad():
                qi_c = qi[q0:q1].detach().requires_grad_(need_qi)
                q_c = l2_clip_autograd(F.linear(qi_c, wq_du).view(tq, nq, hd), q_clip, scale=q_l2_scale, tau=tau_c)
                rel_c = l2_clip_autograd(F.linear(qi_c, wr_du).view(tq, nq, r_dim), r_clip, scale=rel_l2_scale, tau=tau_c)
                sink_c = F.linear(qi_c, attn_sink_proj)
                gate_c = F.linear(qi_c, gate_attn)

            with torch.no_grad():
                q_cd = q_c.detach().contiguous()
                rel_cd = rel_c.detach().contiguous()
                sink_cd = sink_c.detach().contiguous()
                gate_cd = gate_c.detach().contiguous()
                bias_c = (rel_cd @ rp_eff).to(torch.bfloat16).contiguous()
                attn_out_c = torch.zeros((tq, nq * hd), dtype=torch.bfloat16, device=dev)
                lse_tmp = torch.empty((tq, nq), dtype=torch.float32, device=dev)
                if use_fa2:
                    _fa2_rel_fwd_lse_kernel[(q_tiles_fwd[0].shape[0], nq)](
                        q_cd,
                        kc,
                        vc,
                        bias_c,
                        sink_cd,
                        attn_out_c,
                        lse_tmp,
                        q_tiles_fwd[0],
                        q_tiles_fwd[1],
                        q_tiles_fwd[2],
                        q0,
                        tq,
                        softmax_scale,
                        q_cd.stride(0),
                        q_cd.stride(1),
                        kc.stride(0),
                        kc.stride(1),
                        vc.stride(0),
                        vc.stride(1),
                        bias_c.stride(0),
                        bias_c.stride(1),
                        sink_cd.stride(0),
                        attn_out_c.stride(0),
                        lse_tmp.stride(0),
                        G=group,
                        D=hd,
                        E=extent,
                        WINDOW=window,
                        BLOCK_M=bm_f,
                        BLOCK_N=bn_f,
                        REV_BIAS=True,
                        num_warps=nw_f,
                        num_stages=ns_f,
                    )
                else:
                    _rel_attn_fwd_lse_kernel[(num_tiles, nkv)](
                        q_cd,
                        kc,
                        vc,
                        bias_c,
                        sink_cd,
                        attn_out_c,
                        lse_tmp,
                        q_tiles[0],
                        q_tiles[1],
                        q_tiles[2],
                        q0,
                        tq,
                        softmax_scale,
                        q_cd.stride(0),
                        q_cd.stride(1),
                        kc.stride(0),
                        kc.stride(1),
                        vc.stride(0),
                        vc.stride(1),
                        bias_c.stride(0),
                        bias_c.stride(1),
                        sink_cd.stride(0),
                        attn_out_c.stride(0),
                        lse_tmp.stride(0),
                        G=group,
                        D=hd,
                        E=extent,
                        WINDOW=window,
                        BLOCK_M=64,
                        BLOCK_N=64,
                        num_warps=4,
                        num_stages=num_stages,
                    )
                del lse_tmp

                dgated_c = (dout[q0:q1].to(wo_ud.dtype) @ wo_ud).float()
                sig_c = torch.sigmoid(gate_cd.float())
                do_c = (dgated_c * sig_c).to(torch.bfloat16).contiguous()
                dgate_c = (dgated_c * attn_out_c.float() * sig_c * (1.0 - sig_c)).to(gate_cd.dtype)

                delta_c = torch.empty((tq, nq), dtype=torch.float32, device=dev)
                dsink_c = torch.empty_like(sink_cd)
                _rel_attn_bwd_delta_sink_kernel[(tq * nq,)](
                    do_c,
                    attn_out_c,
                    sink_cd,
                    lse_tot[q0:q1],
                    delta_c,
                    dsink_c,
                    D=hd,
                    BLOCK_D=block_d,
                    NEED_DSINK=True,
                    num_warps=4 if block_d >= 128 else 2,
                )
                dq_c = torch.zeros_like(q_cd)
                dbias_c = torch.zeros_like(bias_c, dtype=torch.bfloat16)
                if use_fa2:
                    _fa2_rel_bwd_dq_kernel[(num_tiles, nq)](
                        q_cd,
                        kc,
                        vc,
                        bias_c,
                        do_c,
                        lse_tot[q0:q1],
                        delta_c,
                        dq_c,
                        dbias_c,
                        q_tiles[0],
                        q_tiles[1],
                        q_tiles[2],
                        q0,
                        tq,
                        softmax_scale,
                        q_cd.stride(0),
                        q_cd.stride(1),
                        kc.stride(0),
                        kc.stride(1),
                        vc.stride(0),
                        vc.stride(1),
                        bias_c.stride(0),
                        bias_c.stride(1),
                        do_c.stride(0),
                        lse_tot.stride(0),
                        G=group,
                        D=hd,
                        E=extent,
                        WINDOW=window,
                        BLOCK_M=bm_dq,
                        BLOCK_N=bn_dq,
                        REV_BIAS=True,
                        num_warps=nw_dq,
                        num_stages=ns_dq,
                    )
                    if (dk is not None) and (dv is not None) and num_kv_tiles > 0:
                        if window > 0:
                            k_lo, k_hi = _active_kv_tile_range(ctx.doc_starts, ctx.doc_lens, bn_dkv, q0, q1, window)
                        else:
                            k_lo, k_hi = 0, num_kv_tiles
                        n_act = k_hi - k_lo
                        if n_act > 0:
                            _fa2_rel_bwd_dkv_gloop_kernel[(n_act, nkv)](
                                q_cd,
                                kc,
                                vc,
                                bias_c,
                                do_c,
                                lse_tot[q0:q1],
                                delta_c,
                                dk,
                                dv,
                                kv_tiles[0][k_lo:k_hi],
                                kv_tiles[1][k_lo:k_hi],
                                kv_tiles[2][k_lo:k_hi],
                                q0,
                                tq,
                                softmax_scale,
                                q_cd.stride(0),
                                q_cd.stride(1),
                                kc.stride(0),
                                kc.stride(1),
                                vc.stride(0),
                                vc.stride(1),
                                bias_c.stride(0),
                                bias_c.stride(1),
                                do_c.stride(0),
                                lse_tot.stride(0),
                                ACCUM_DKV=True,
                                G=group,
                                D=hd,
                                E=extent,
                                WINDOW=window,
                                BLOCK_M=bm_dkv,
                                BLOCK_N=bn_dkv,
                                REV_BIAS=True,
                                num_warps=nw_dkv,
                                num_stages=ns_dkv,
                            )
                else:
                    _rel_attn_bwd_dq_kernel[(num_tiles, nkv)](
                        q_cd,
                        kc,
                        vc,
                        bias_c,
                        do_c,
                        lse_tot[q0:q1],
                        delta_c,
                        dq_c,
                        dbias_c,
                        q_tiles[0],
                        q_tiles[1],
                        q_tiles[2],
                        q0,
                        tq,
                        softmax_scale,
                        q_cd.stride(0),
                        q_cd.stride(1),
                        kc.stride(0),
                        kc.stride(1),
                        vc.stride(0),
                        vc.stride(1),
                        bias_c.stride(0),
                        bias_c.stride(1),
                        do_c.stride(0),
                        lse_tot.stride(0),
                        G=group,
                        D=hd,
                        E=extent,
                        WINDOW=window,
                        BLOCK_M=64,
                        BLOCK_N=dq_block_n,
                        num_warps=4,
                        num_stages=num_stages,
                    )
                    if (dk is not None) and (dv is not None) and num_kv_tiles > 0:
                        _rel_attn_bwd_dkv_kernel[(num_kv_tiles, nkv)](
                            q_cd,
                            kc,
                            vc,
                            bias_c,
                            do_c,
                            lse_tot[q0:q1],
                            delta_c,
                            dk,
                            dv,
                            kv_tiles[0],
                            kv_tiles[1],
                            kv_tiles[2],
                            q0,
                            tq,
                            softmax_scale,
                            q_cd.stride(0),
                            q_cd.stride(1),
                            kc.stride(0),
                            kc.stride(1),
                            vc.stride(0),
                            vc.stride(1),
                            bias_c.stride(0),
                            bias_c.stride(1),
                            do_c.stride(0),
                            lse_tot.stride(0),
                            ACCUM_DKV=(not first_chunk),
                            G=group,
                            D=hd,
                            E=extent,
                            WINDOW=window,
                            BLOCK_M=dkv_block_m,
                            BLOCK_N=64,
                            num_warps=4,
                            num_stages=num_stages,
                        )
                first_chunk = False
                drel_c = (dbias_c @ rp_eff.T).to(rel_cd.dtype)
                del bias_c, dbias_c, attn_out_c, dgated_c, sig_c, do_c, delta_c

            if need_qi:
                assert d_qi is not None
                with torch.enable_grad():
                    (dqi_c,) = torch.autograd.grad((q_c, rel_c, sink_c, gate_c), (qi_c,), (dq_c, drel_c, dsink_c, dgate_c))
                d_qi[q0:q1] = dqi_c.to(d_qi.dtype)
            del q_c, rel_c, sink_c, gate_c, dq_c, drel_c, dsink_c, dgate_c

        return (
            d_qi,
            dk.to(kc.dtype) if (need_k and dk is not None) else None,
            dv.to(vc.dtype) if (need_v and dv is not None) else None,
            *([None] * 19),
        )


def apply_router_mask(
    parameter: nn.Parameter, layer: int, router_mask: tuple[tuple[int, int], ...]
) -> None:
    """Zero selected expert rows on each backward. Use zero decay and fresh optimizer state for locked rows."""
    rows = sorted({expert for lidx, expert in router_mask if lidx == layer})
    if not rows:
        return
    if rows[0] < 0 or rows[-1] >= parameter.shape[0]:
        raise ValueError(f"Router mask for layer {layer} exceeds {parameter.shape[0]} experts: {rows}")
    index = torch.tensor(rows, device=parameter.device, dtype=torch.long)
    parameter.register_hook(lambda grad: grad.index_fill(0, index.to(grad.device), 0.0))


def _route_moe_chunk(
    x_c: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    topk: int,
    num_exp: int,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tc = x_c.shape[0]
    # Keep the differentiable routing-weight path through x_c even when gate_weight is frozen
    # so upstream layers and MoE experts receive exact routing activation gradients during rescue/RL.
    router_input = x_c
    scores = torch.sigmoid(F.linear(router_input.float(), gate_weight))
    with torch.no_grad():
        chosen = torch.topk(scores + gate_bias, topk, dim=-1).indices
        flat_chosen = chosen.reshape(-1)
        # Narrow sort key (`uint8` for E<=255, `int16` for E<=32767) cuts CUB radix passes 4-8x vs int64!
        sort_key = (
            flat_chosen.to(torch.uint8)
            if num_exp <= 255
            else (flat_chosen.to(torch.int16) if num_exp <= 32767 else flat_chosen.to(torch.int32))
        )
        perm = torch.argsort(sort_key, stable=True).to(torch.int32)
        counts = torch.bincount(flat_chosen, minlength=num_exp)
        offsets = torch.empty(num_exp + 1, dtype=torch.int32, device=x_c.device)
        offsets[0] = 0
        torch.cumsum(counts, 0, out=offsets[1:])
        inv_perm = torch.empty_like(perm)
        inv_perm.scatter_(0, perm.long(), torch.arange(tc * topk, dtype=torch.int32, device=x_c.device))
        inv_2d = inv_perm.view(tc, topk)
    rw = scores.gather(1, chosen)
    rw = (rw / (rw.sum(dim=-1, keepdim=True) + ROUTER_WEIGHT_SUM_EPSILON)) * route_scale
    return perm, offsets, inv_perm, inv_2d, rw


def _run_moe_chunk(
    x_c: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    topk: int,
    num_exp: int,
    route_scale: float,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    tc = x_c.shape[0]
    perm, offsets, inv_perm, inv_2d, rw = _route_moe_chunk(x_c, gate_weight, gate_bias, topk, num_exp, route_scale)
    gu = grouped_gemm_autograd(x_c, w_gu, perm, offsets, tc * topk, topk=topk, gather=True, inv_perm=inv_perm)
    act = softcapped_swiglu_interleaved_autograd(gu, gate_cap, up_cap)
    dn = grouped_gemm_autograd(act, w_dn, perm, offsets, tc * topk, topk=topk, gather=False)
    return combine_experts_autograd(dn, inv_2d, rw)


def _run_moe_post_route_bf16_trellis(
    x_c: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    inv_perm: torch.Tensor,
    inv_2d: torch.Tensor,
    rw: torch.Tensor,
    trellis_gu: TrellisMoEPart,
    trellis_dn: TrellisMoEPart,
    table_bank: TrellisTableBank,
    topk: int,
    gate_cap: float,
    up_cap: float,
    use_step_cache: bool,
) -> torch.Tensor:
    num_rows = int(x_c.shape[0]) * int(topk)
    gu = grouped_gemm_bf16_trellis_autograd(
        x_c,
        trellis_gu,
        table_bank,
        perm,
        offsets,
        num_rows,
        topk=topk,
        gather=True,
        inv_perm=inv_perm,
        use_step_cache=use_step_cache,
    )
    act = softcapped_swiglu_interleaved_autograd(gu, gate_cap, up_cap)
    dn = grouped_gemm_bf16_trellis_autograd(
        act,
        trellis_dn,
        table_bank,
        perm,
        offsets,
        num_rows,
        topk=topk,
        gather=False,
        use_step_cache=use_step_cache,
    )
    return combine_experts_autograd(dn, inv_2d, rw)


def _run_moe_post_route_fp8_trellis(
    x_c: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    inv_perm: torch.Tensor,
    inv_2d: torch.Tensor,
    rw: torch.Tensor,
    trellis_gu: TrellisMoEPart,
    trellis_dn: TrellisMoEPart,
    table_bank: TrellisTableBank,
    topk: int,
    gate_cap: float,
    up_cap: float,
    use_step_cache: bool,
) -> torch.Tensor:
    num_rows = int(x_c.shape[0]) * int(topk)
    gu = grouped_gemm_fp8_trellis_autograd(
        x_c,
        trellis_gu,
        table_bank,
        perm,
        offsets,
        num_rows,
        topk=topk,
        gather=True,
        inv_perm=inv_perm,
        use_step_cache=use_step_cache,
    )
    act = softcapped_swiglu_interleaved_autograd(gu, gate_cap, up_cap)
    dn = grouped_gemm_fp8_trellis_autograd(
        act,
        trellis_dn,
        table_bank,
        perm,
        offsets,
        num_rows,
        topk=topk,
        gather=False,
        use_step_cache=use_step_cache,
    )
    return combine_experts_autograd(dn, inv_2d, rw)


def _run_moe_chunk_bf16_student(
    x_c: torch.Tensor,
    trellis_gu: TrellisMoEPart,
    trellis_dn: TrellisMoEPart,
    table_bank: TrellisTableBank,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    topk: int,
    num_exp: int,
    route_scale: float,
    gate_cap: float,
    up_cap: float,
    *,
    use_step_cache: bool = False,
    checkpoint_moe: bool = False,
) -> torch.Tensor:
    perm, offsets, inv_perm, inv_2d, rw = _route_moe_chunk(x_c, gate_weight, gate_bias, topk, num_exp, route_scale)
    if checkpoint_moe and torch.is_grad_enabled():
        def _moe_fn(x_in: torch.Tensor) -> torch.Tensor:
            return _run_moe_post_route_bf16_trellis(
                x_in, perm, offsets, inv_perm, inv_2d, rw,
                trellis_gu, trellis_dn, table_bank, topk, gate_cap, up_cap, use_step_cache,
            )
        return grad_checkpoint(_moe_fn, x_c, use_reentrant=False)
    return _run_moe_post_route_bf16_trellis(
        x_c, perm, offsets, inv_perm, inv_2d, rw,
        trellis_gu, trellis_dn, table_bank, topk, gate_cap, up_cap, use_step_cache,
    )


def _run_moe_chunk_fp8_student(
    x_c: torch.Tensor,
    trellis_gu: TrellisMoEPart,
    trellis_dn: TrellisMoEPart,
    table_bank: TrellisTableBank,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    topk: int,
    num_exp: int,
    route_scale: float,
    gate_cap: float,
    up_cap: float,
    *,
    use_step_cache: bool = False,
    checkpoint_moe: bool = False,
) -> torch.Tensor:
    perm, offsets, inv_perm, inv_2d, rw = _route_moe_chunk(x_c, gate_weight, gate_bias, topk, num_exp, route_scale)
    if checkpoint_moe and torch.is_grad_enabled():
        def _moe_fn(x_in: torch.Tensor) -> torch.Tensor:
            return _run_moe_post_route_fp8_trellis(
                x_in, perm, offsets, inv_perm, inv_2d, rw,
                trellis_gu, trellis_dn, table_bank, topk, gate_cap, up_cap, use_step_cache,
            )
        return grad_checkpoint(_moe_fn, x_c, use_reentrant=False)
    return _run_moe_post_route_fp8_trellis(
        x_c, perm, offsets, inv_perm, inv_2d, rw,
        trellis_gu, trellis_dn, table_bank, topk, gate_cap, up_cap, use_step_cache,
    )


class _ChunkedMoEFn(torch.autograd.Function):
    """Memory-bounded chunked MoE autograd for long sequences (S > 32K -> 1M fits in ~2.9 GB scratch!)."""

    @staticmethod
    def forward(
        ctx,
        mlp_normed: torch.Tensor,
        w_gu: torch.Tensor,
        w_dn: torch.Tensor,
        gate_weight: torch.Tensor,
        gate_bias: torch.Tensor,
        topk: int,
        num_exp: int,
        route_scale: float,
        gate_cap: float,
        up_cap: float,
        chunk_tokens: int,
    ) -> torch.Tensor:
        t = mlp_normed.shape[0]
        out = torch.empty_like(mlp_normed)
        with torch.no_grad():
            for t0 in range(0, t, chunk_tokens):
                t1 = min(t, t0 + chunk_tokens)
                out[t0:t1] = _run_moe_chunk(
                    mlp_normed[t0:t1], w_gu, w_dn, gate_weight, gate_bias, topk, num_exp, route_scale, gate_cap, up_cap
                )
        ctx.save_for_backward(mlp_normed, w_gu, w_dn, gate_weight, gate_bias)
        ctx.meta = (int(topk), int(num_exp), float(route_scale), float(gate_cap), float(up_cap), int(chunk_tokens))
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        mlp_normed, w_gu, w_dn, gate_weight, gate_bias = ctx.saved_tensors
        topk, num_exp, route_scale, gate_cap, up_cap, chunk_tokens = ctx.meta
        t = mlp_normed.shape[0]
        need_x, need_wgu, need_wdn, need_gate = ctx.needs_input_grad[:4]
        gate = gate_weight.detach().requires_grad_(need_gate)
        dgate = torch.zeros_like(gate) if need_gate else None
        dx = torch.empty_like(mlp_normed) if need_x else None
        dw_gu = torch.zeros_like(w_gu, dtype=torch.float32) if need_wgu else None
        dw_dn = torch.zeros_like(w_dn, dtype=torch.float32) if need_wdn else None

        for t0 in range(0, t, chunk_tokens):
            t1 = min(t, t0 + chunk_tokens)
            with torch.enable_grad():
                xc = mlp_normed[t0:t1].detach().requires_grad_(need_x)
                wgu_c = w_gu.detach().requires_grad_(need_wgu)
                wdn_c = w_dn.detach().requires_grad_(need_wdn)
                yc = _run_moe_chunk(xc, wgu_c, wdn_c, gate, gate_bias, topk, num_exp, route_scale, gate_cap, up_cap)
                targets: list[torch.Tensor] = []
                if need_x:
                    targets.append(xc)
                if need_wgu:
                    targets.append(wgu_c)
                if need_wdn:
                    targets.append(wdn_c)
                if need_gate:
                    targets.append(gate)
                grads = torch.autograd.grad(yc, targets, dout[t0:t1].contiguous()) if targets else ()
            gi = 0
            if need_x:
                assert dx is not None
                dx[t0:t1] = grads[gi]
                gi += 1
            if need_wgu:
                assert dw_gu is not None
                dw_gu.add_(grads[gi].float())
                gi += 1
            if need_wdn:
                assert dw_dn is not None
                dw_dn.add_(grads[gi].float())
                gi += 1
            if dgate is not None:
                dgate.add_(grads[gi])

        return (
            dx,
            dw_gu.to(w_gu.dtype) if dw_gu is not None else None,
            dw_dn.to(w_dn.dtype) if dw_dn is not None else None,
            dgate,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class StandaloneInklingLayer(nn.Module):
    """Single Inkling-2-Mini decoder layer (supports both compact NVFP4/MXFP8 teacher & Trellis student)."""

    def __init__(
        self,
        layer_idx: int,
        config: TextConfig,
        raw_weights: dict[str, torch.Tensor],
        *,
        is_teacher: bool,
        device: torch.device,
        fit_dir: Path | None = None,
        fit_tag: str = "v945-bw-kkt",
        table_bank: TrellisTableBank | None = None,
        train_codes: bool = False,
        train_scales: bool = False,
        train_controllers: bool = False,
        train_sconv: bool = False,
        train_queries: bool = False,
        train_router: bool = False,
        train_router_bias: bool = False,
        router_mask: tuple[tuple[int, int], ...] = (),
        offload_u_lat: bool = False,
        offload_precision: str = "int16",
        offload_gpu_grad_accum: bool = True,
        offload_host_owner: bool = True,
        cache_indices: bool = False,
        packed_teacher_experts: dict[str, torch.Tensor] | None = None,
        use_fp8: bool = False,
        fp8_step_cache: bool = False,
        bf16_step_cache: bool = False,
        checkpoint_moe_only: bool = False,
        selective_ac_mode: str = "none",
        teacher_unpack_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.config = config
        self.is_teacher = bool(is_teacher)
        # Teacher, Dense Attention, Router, and 200K Distill are ALWAYS 100% exact BF16
        # (no teacher drift, no attention/router flips!). `use_fp8` applies ONLY to opt-in Student MoE.
        self.use_fp8 = bool(use_fp8 and not is_teacher)
        self.fp8_step_cache = bool(fp8_step_cache and self.use_fp8)
        self.bf16_step_cache = bool(bf16_step_cache and not is_teacher and not self.use_fp8)
        self.checkpoint_moe_only = bool(checkpoint_moe_only and not is_teacher)
        self.selective_ac_mode = str(selective_ac_mode) if not is_teacher else "none"
        self.is_sliding = config.is_sliding(self.layer_idx)
        self.is_block_boundary = config.is_block_boundary(self.layer_idx)
        self.is_loop_layer = config.is_loop_layer(self.layer_idx)
        # Opt-in student-only TurboQuant KV fake-quantization (configured via stage.set_kv_quant).
        self.kv_quant_cfg: TurboQuantKVConfig | None = None
        self.kv_quant_signs: torch.Tensor | None = None
        self.kv_quant_qjl_s: torch.Tensor | None = None
        self.kv_quant_trace: dict[str, Any] | None = None

        p = f"layers.{self.layer_idx}."
        ap = p + "attn."
        gp = p + "mlp.gate."

        def _buf(name: str, dtype: torch.dtype) -> torch.Tensor:
            return raw_weights[name].to(device=device, dtype=dtype).contiguous()

        # Attention projections (frozen BF16; pre-packed into contiguous fused matrices with zero-copy views
        # so 6-8 skinny per-visit cuBLAS GEMMs collapse into 1-3 fat GEMMs at ZERO extra VRAM!).
        wq_t = _buf(ap + "wq_du.weight", torch.bfloat16)
        wr_t = _buf(ap + "wr_du.weight", torch.bfloat16)
        sink_t = _buf(ap + "attn_sink_proj.weight", torch.bfloat16)
        gate_t = _buf(ap + "gate_attn.weight", torch.bfloat16)
        wk_t = _buf(ap + "wk_dv.weight", torch.bfloat16)
        wv_t = _buf(ap + "wv_dv.weight", torch.bfloat16)
        nq_dim, nr_dim, ns_dim, ng_dim = wq_t.shape[0], wr_t.shape[0], sink_t.shape[0], gate_t.shape[0]
        nk_dim, nv_dim = wk_t.shape[0], wv_t.shape[0]
        self._qrsg_splits = (nq_dim, nr_dim, ns_dim, ng_dim)
        self._qkvrsg_splits = (nq_dim, nr_dim, ns_dim, ng_dim, nk_dim, nv_dim)
        if self.is_sliding:
            w_all = torch.cat((wq_t, wr_t, sink_t, gate_t, wk_t, wv_t), dim=0).contiguous()
            self.register_buffer("_w_qkvrsg", w_all, persistent=False)
            n_qrsg = nq_dim + nr_dim + ns_dim + ng_dim
            self.register_buffer("_w_qrsg", w_all[:n_qrsg], persistent=False)
            self.register_buffer("wq_du", w_all[:nq_dim], persistent=False)
            self.register_buffer("wr_du", w_all[nq_dim : nq_dim + nr_dim], persistent=False)
            self.register_buffer("attn_sink_proj", w_all[nq_dim + nr_dim : nq_dim + nr_dim + ns_dim], persistent=False)
            self.register_buffer("gate_attn", w_all[nq_dim + nr_dim + ns_dim : n_qrsg], persistent=False)
            self.register_buffer("wk_dv", w_all[n_qrsg : n_qrsg + nk_dim], persistent=False)
            self.register_buffer("wv_dv", w_all[n_qrsg + nk_dim :], persistent=False)
        else:
            w_qrsg = torch.cat((wq_t, wr_t, sink_t, gate_t), dim=0).contiguous()
            self.register_buffer("_w_qkvrsg", None, persistent=False)
            self.register_buffer("_w_qrsg", w_qrsg, persistent=False)
            self.register_buffer("wq_du", w_qrsg[:nq_dim], persistent=False)
            self.register_buffer("wr_du", w_qrsg[nq_dim : nq_dim + nr_dim], persistent=False)
            self.register_buffer("attn_sink_proj", w_qrsg[nq_dim + nr_dim : nq_dim + nr_dim + ns_dim], persistent=False)
            self.register_buffer("gate_attn", w_qrsg[nq_dim + nr_dim + ns_dim :], persistent=False)
            # Full-attention K/V projections fuse with dynamic-conv weight projections (`_w_k_all`, `_w_v_all`) below.
            self.register_buffer("wk_dv", wk_t, persistent=False)
            self.register_buffer("wv_dv", wv_t, persistent=False)
        self.register_buffer("wo_ud", _buf(ap + "wo_ud.weight", torch.bfloat16), persistent=False)
        rel_proj_buf = _buf(ap + "rel_logits_proj.proj", torch.bfloat16)
        self.register_buffer("rel_proj", rel_proj_buf, persistent=False)
        self.register_buffer("rel_proj_rev", rel_proj_buf.flip(1).contiguous(), persistent=False)
        self.register_buffer("q_l2_scale", _buf(ap + "q_l2_clip.scale", torch.float32), persistent=False)
        self.register_buffer("rel_l2_scale", _buf(ap + "rel_l2_clip.scale", torch.float32), persistent=False)
        self.register_buffer("_v_norm_ones", torch.ones((config.head_size,), dtype=torch.float32, device=device), persistent=False)

        # K/V short/dynamic convolutions (frozen).
        if self.is_sliding:
            self.register_buffer("k_sconv_w", _buf(ap + "k_sconv.weight", torch.float32).squeeze(1).contiguous(), persistent=False)
            self.register_buffer("v_sconv_w", _buf(ap + "v_sconv.weight", torch.float32).squeeze(1).contiguous(), persistent=False)
            self.register_buffer("_w_k_all", None, persistent=False)
            self.register_buffer("_w_v_all", None, persistent=False)
        else:
            heads = config.key_value_heads
            for kv in ("k", "v"):
                sw = _buf(ap + f"{kv}_sconv.static_w", torch.float32)  # [taps, C]
                taps, ch = sw.shape
                self.register_buffer(
                    f"{kv}_sconv_static",
                    sw.T.reshape(heads, ch // heads, taps).contiguous(),
                    persistent=False,
                )
                proj_t = _buf(ap + f"{kv}_sconv.weight_proj", torch.bfloat16)
                w_base = wk_t if kv == "k" else wv_t
                w_fused = torch.cat((w_base, proj_t), dim=0).contiguous()
                self.register_buffer(f"_w_{kv}_all", w_fused, persistent=False)
                self.register_buffer(f"w{kv}_dv", w_fused[: w_base.shape[0]], persistent=False)
                self.register_buffer(f"{kv}_sconv_proj", w_fused[w_base.shape[0] :], persistent=False)
                setattr(self, f"_{kv}_all_splits", (w_base.shape[0], proj_t.shape[0]))

        # Dense attention projections stay 100% exact BF16 (ablation proved FP8 attn flips 1.6-3.9% of MoE router picks!).
        self._fp8_qkvrsg: FP8LinearPack | None = None
        self._fp8_qrsg: FP8LinearPack | None = None
        self._fp8_k_all: FP8LinearPack | None = None
        self._fp8_v_all: FP8LinearPack | None = None
        self._fp8_wo: FP8LinearPack | None = None

        # Norms (frozen FP32).
        if self.is_sliding:
            self.register_buffer("attn_norm", _buf(p + "attn_norm.weight", torch.float32), persistent=False)
        else:
            for c in ("q", "k", "v"):
                self.register_buffer(f"{c}_input_norm", _buf(p + f"{c}_input_norm.weight", torch.float32), persistent=False)
        self.register_buffer("mlp_norm", _buf(p + "mlp_norm.weight", torch.float32), persistent=False)

        # Bias affects discrete selection only; exposing it requires a separate loss to get a gradient.
        for name, train in (("weight", train_router), ("bias", train_router_bias)):
            value = _buf(gp + name, torch.float32)
            if train and not is_teacher:
                parameter = nn.Parameter(value.clone())
                apply_router_mask(parameter, self.layer_idx, router_mask)
                self.register_parameter(f"gate_{name}", parameter)
            else:
                self.register_buffer(f"gate_{name}", value, persistent=False)

        # Tier-1 trainable continuous params: post-attn/mlp sconv, AttnRes queries, loop controllers!
        self.attn_sconv = nn.Parameter(
            _buf(p + "attn_sconv.weight", torch.float32).squeeze(1).contiguous(),
            requires_grad=(not is_teacher and train_sconv),
        )
        self.mlp_sconv = nn.Parameter(
            _buf(p + "mlp_sconv.weight", torch.float32).squeeze(1).contiguous(),
            requires_grad=(not is_teacher and train_sconv),
        )

        if self.layer_idx > 0:
            self.attn_query = nn.Parameter(
                _buf(f"attn_res.attn_queries.{self.layer_idx - 1}", torch.float32),
                requires_grad=(not is_teacher and train_queries),
            )
        else:
            self.register_parameter("attn_query", None)
        self.mlp_query = nn.Parameter(
            _buf(f"attn_res.mlp_queries.{self.layer_idx}", torch.float32),
            requires_grad=(not is_teacher and train_queries),
        )

        self.controllers = nn.ModuleDict()
        if self.is_loop_layer:
            for which in ("attn", "k", "v", "mlp"):
                ctrl_mod = nn.Module()
                cp = f"{p}controllers.{which}."
                # Keep FP32 masters (~56.6 MB/stage) when trainable OR when loaded from healed FP32 `.raw`,
                # ensuring lr=2e-5 updates never underflow in BF16 and fresh `--mode evaluate` is bit-exact!
                is_fp32_src = raw_weights[cp + "forget_weight"].dtype == torch.float32
                ctrl_dtype = torch.float32 if ((not is_teacher and train_controllers) or is_fp32_src) else torch.bfloat16
                ctrl_mod.down_weight = nn.Parameter(
                    _buf(cp + "down_weight", ctrl_dtype),
                    requires_grad=(not is_teacher and train_controllers),
                )
                ctrl_mod.forget_weight = nn.Parameter(
                    _buf(cp + "forget_weight", ctrl_dtype),
                    requires_grad=(not is_teacher and train_controllers),
                )
                ctrl_mod.gain_weight = nn.Parameter(
                    _buf(cp + "gain_weight", ctrl_dtype),
                    requires_grad=(not is_teacher and train_controllers),
                )
                self.controllers[which] = ctrl_mod

        # MoE experts: compact packed NVFP4/MXFP8 -> exact BF16 (teacher) OR Box 12 TrellisMoEPart (student).
        if is_teacher:
            assert packed_teacher_experts is not None
            self.teacher_experts = PackedTeacherExperts(
                packed_teacher_experts,
                device,
                use_fp8=False,
                unpack_scratch=None,
            )
            self.trellis_gate_up = None
            self.trellis_down = None
        else:
            assert fit_dir is not None and table_bank is not None
            self.teacher_experts = None
            self.trellis_gate_up = TrellisMoEPart(
                fit_dir,
                layer=self.layer_idx,
                part="gate-up",
                fit_tag=fit_tag,
                table_bank=table_bank,
                ep_start=0,
                ep_end=config.experts,
                train_codes=train_codes,
                train_scales=train_scales,
                cache_indices=cache_indices,
                offload_u_lat=offload_u_lat,
                offload_precision=offload_precision,
                offload_gpu_grad_accum=offload_gpu_grad_accum,
                offload_use_cpp=True,
                offload_host_owner=offload_host_owner,
                device=device,
            )
            self.trellis_down = TrellisMoEPart(
                fit_dir,
                layer=self.layer_idx,
                part="down",
                fit_tag=fit_tag,
                table_bank=table_bank,
                ep_start=0,
                ep_end=config.experts,
                train_codes=train_codes,
                train_scales=train_scales,
                cache_indices=cache_indices,
                offload_u_lat=offload_u_lat,
                offload_precision=offload_precision,
                offload_gpu_grad_accum=offload_gpu_grad_accum,
                offload_use_cpp=True,
                offload_host_owner=offload_host_owner,
                device=device,
            )

    def _message_gate(self, which: str, x: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        ctrl = self.controllers[which]
        return message_gate_autograd(
            x, msg, ctrl.down_weight, ctrl.forget_weight, ctrl.gain_weight, self.config.rms_norm_epsilon
        )

    def _forward_attention(
        self,
        normed: list[torch.Tensor | None],
        batch: PackedBatchMeta,
        q_chunk: int = 4096,
    ) -> torch.Tensor:
        cfg = self.config
        qi = normed[0]
        ki = normed[1]
        vi = normed[2]
        assert qi is not None and ki is not None and vi is not None
        t = qi.shape[0]
        nq, nkv, hd = cfg.query_heads, cfg.key_value_heads, cfg.head_size
        tau = None if self.is_sliding else batch.tau

        use_fused_qkvrsg = bool(
            self.is_sliding
            and (t <= LONG_SEQ_THRESHOLD or not qi.is_cuda)
            and ki is qi
            and vi is qi
            and self._w_qkvrsg is not None
        )
        q_raw_pre: torch.Tensor | None = None
        rel_raw_pre: torch.Tensor | None = None
        sink_pre: torch.Tensor | None = None
        gate_pre: torch.Tensor | None = None

        if use_fused_qkvrsg:
            # Collapse all 6 sliding attention input projections (Q, R, S, G, K, V) into ONE fat BF16 GEMM!
            # Strided zero-copy views feed directly into short_conv / l2_clip / sigmoid_gate (saves 1.42 GB/visit!).
            assert self._w_qkvrsg is not None
            all6 = F.linear(qi, self._w_qkvrsg)
            q_raw_pre, rel_raw_pre, sink_pre, gate_pre, k_raw, v_raw = all6.split(self._qkvrsg_splits, dim=-1)
            del all6
            k_conv = short_conv_autograd(k_raw, self.k_sconv_w, batch.conv_positions_i32)
            del k_raw
            k = l2_clip_autograd(k_conv.view(t, nkv, hd), cfg.query_key_clip)
            del k_conv
            v_conv = short_conv_autograd(v_raw, self.v_sconv_w, batch.conv_positions_i32)
            del v_raw
            v = rms_norm_autograd(v_conv.view(t * nkv, hd), self._v_norm_ones, cfg.rms_norm_epsilon).view(t, nkv, hd)
            del v_conv
        else:
            if self.is_sliding:
                k_raw = F.linear(ki, self.wk_dv)
                if not torch.is_grad_enabled() and ki is not qi:
                    normed[1] = None
                del ki
                k_conv = short_conv_autograd(k_raw, self.k_sconv_w, batch.conv_positions_i32)
            else:
                assert self._w_k_all is not None
                k_both = F.linear(ki, self._w_k_all)
                if not torch.is_grad_enabled() and ki is not qi:
                    normed[1] = None
                del ki
                k_raw_s, k_pt_s = k_both.split(self._k_all_splits, dim=-1)
                del k_both
                k_raw = k_raw_s.contiguous()
                k_pt = k_pt_s.float().view(t, nkv, -1).contiguous()
                k_conv = dynamic_conv_autograd(k_raw, k_pt, self.k_sconv_static, batch.conv_positions_i32)
                del k_pt
            del k_raw
            k = l2_clip_autograd(k_conv.view(t, nkv, hd), cfg.query_key_clip)
            del k_conv

            if self.is_sliding:
                v_raw = F.linear(vi, self.wv_dv)
                if not torch.is_grad_enabled() and vi is not qi:
                    normed[2] = None
                del vi
                v_conv = short_conv_autograd(v_raw, self.v_sconv_w, batch.conv_positions_i32)
            else:
                assert self._w_v_all is not None
                v_both = F.linear(vi, self._w_v_all)
                if not torch.is_grad_enabled() and vi is not qi:
                    normed[2] = None
                del vi
                v_raw_s, v_pt_s = v_both.split(self._v_all_splits, dim=-1)
                del v_both
                v_raw = v_raw_s.contiguous()
                v_pt = v_pt_s.float().view(t, nkv, -1).contiguous()
                v_conv = dynamic_conv_autograd(v_raw, v_pt, self.v_sconv_static, batch.conv_positions_i32)
                del v_pt
            del v_raw
            v = rms_norm_autograd(v_conv.view(t * nkv, hd), self._v_norm_ones, cfg.rms_norm_epsilon).view(t, nkv, hd)
            del v_conv

        # Single student-only TurboQuant KV STE insertion point (covers both <=64K and >64K long paths,
        # after conv + K L2-clip + V RMS-norm, leaving teacher and conv history 100% untouched).
        tq_cfg = self.kv_quant_cfg
        if (
            tq_cfg is not None
            and tq_cfg.enabled
            and batch.use_kv_quant
            and not self.is_teacher
            and (tq_cfg.all_visits or not self.is_sliding)
        ):
            assert self.kv_quant_signs is not None
            if tq_cfg.k_bits > 0.0:
                k = turboquant_kv_ste(
                    k,
                    self.kv_quant_signs,
                    tq_cfg.k_bits,
                    conv_positions_i32=batch.conv_positions_i32,
                    prefix_keep=tq_cfg.prefix_keep,
                    qjl_s=self.kv_quant_qjl_s,
                )
            if tq_cfg.v_bits > 0.0:
                v = turboquant_kv_ste(
                    v,
                    self.kv_quant_signs,
                    tq_cfg.v_bits,
                    conv_positions_i32=batch.conv_positions_i32,
                    prefix_keep=tq_cfg.prefix_keep,
                    qjl_s=None,
                )
            if self.kv_quant_trace is not None:
                self.kv_quant_trace["student_visits"] += 1
                self.kv_quant_trace["layers"].append(self.layer_idx)

        window = cfg.sliding_window if self.is_sliding else 0
        group = nq // nkv
        use_fa2_here = _use_fa2_rel_attn(qi.device, hd, cfg.relative_extent)
        eff_q_chunk = _fa2_eff_q_chunk(t, nq, cfg.relative_extent, window, int(q_chunk), use_fa2_here)
        t_key = (group, 64, 64, eff_q_chunk)
        tiles_cache = batch.rel_attn_tiles.get(t_key) if batch.rel_attn_tiles is not None else None
        if tiles_cache is None and qi.is_cuda:
            tiles_cache = build_rel_attn_tiles_cache(
                batch.doc_starts, batch.doc_lens, group, 64, 64, eff_q_chunk, t, qi.device
            )
            if batch.rel_attn_tiles is not None:
                batch.rel_attn_tiles[t_key] = tiles_cache

        if t > LONG_SEQ_THRESHOLD and qi.is_cuda:
            out = _ChunkedLongSeqQAttnOutFn.apply(
                qi,
                k,
                v,
                self.wq_du,
                self.wr_du,
                self.rel_proj,
                self.attn_sink_proj,
                self.gate_attn,
                self.wo_ud,
                self.q_l2_scale,
                self.rel_l2_scale,
                tau,
                batch.doc_starts,
                batch.doc_lens,
                window,
                eff_q_chunk,
                nq,
                hd,
                cfg.relative_state_size,
                cfg.query_key_clip,
                cfg.relative_clip,
                tiles_cache,
            )
        else:
            if q_raw_pre is None:
                # Collapse Q, R, S, G into ONE fat BF16 GEMM!
                qrsg = F.linear(qi, self._w_qrsg)
                q_raw_pre, rel_raw_pre, sink_pre, gate_pre = qrsg.split(self._qrsg_splits, dim=-1)
                del qrsg
            assert rel_raw_pre is not None and sink_pre is not None and gate_pre is not None
            # Zero-copy unflatten on strided views from fused QKVRSG/QRSG!
            q = l2_clip_autograd(
                q_raw_pre.unflatten(-1, (nq, hd)), cfg.query_key_clip, scale=self.q_l2_scale, tau=tau
            )
            rel = l2_clip_autograd(
                rel_raw_pre.unflatten(-1, (nq, cfg.relative_state_size)),
                cfg.relative_clip,
                scale=self.rel_l2_scale,
                tau=tau,
            )
            sink = sink_pre.contiguous()
            gate = gate_pre
            del q_raw_pre, rel_raw_pre, sink_pre, gate_pre
            attn_out = rel_attention_autograd(
                q,
                k,
                v,
                rel,
                self.rel_proj,
                sink,
                batch.doc_starts,
                batch.doc_lens,
                window=window,
                q_chunk=q_chunk,
                precomputed_tiles=tiles_cache,
                rel_proj_rev=self.rel_proj_rev,
            )
            gated = sigmoid_gate_mul_autograd(attn_out, gate)
            out = F.linear(gated, self.wo_ud)
        if not batch.all_valid:
            if not torch.is_grad_enabled():
                out.mul_(batch.valid_mask[:, None])
            else:
                out = out * batch.valid_mask[:, None].to(out.dtype)
        return out

    def _forward_experts(
        self,
        mlp_normed: torch.Tensor,
        *,
        table_bank: TrellisTableBank | None,
        teacher_scratch: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        cfg = self.config
        t = mlp_normed.shape[0]
        topk = cfg.experts_per_token
        num_exp = cfg.experts

        if self.is_teacher:
            assert self.teacher_experts is not None and teacher_scratch is not None
            w_gu, w_dn = self.teacher_experts.unpack_into(teacher_scratch[0], teacher_scratch[1])
        else:
            assert self.trellis_gate_up is not None and self.trellis_down is not None and table_bank is not None
            if t <= LONG_SEQ_THRESHOLD or not torch.is_grad_enabled():
                run_fn = _run_moe_chunk_fp8_student if self.use_fp8 else _run_moe_chunk_bf16_student
                step_cache = self.fp8_step_cache if self.use_fp8 else self.bf16_step_cache
                ckpt_moe = bool(self.checkpoint_moe_only and torch.is_grad_enabled())
                if t <= MOE_TOKEN_CHUNK:
                    return run_fn(
                        mlp_normed,
                        self.trellis_gate_up,
                        self.trellis_down,
                        table_bank,
                        self.gate_weight,
                        self.gate_bias,
                        topk,
                        num_exp,
                        cfg.route_scale,
                        cfg.gate_cap,
                        cfg.up_cap,
                        use_step_cache=step_cache,
                        checkpoint_moe=ckpt_moe,
                    )
                if not torch.is_grad_enabled():
                    if not self.use_fp8 and not step_cache:
                        # Decode once per 64K eval visit instead of 4x across 16K chunks!
                        w_gu_e = self.trellis_gate_up.decode_bf16(table_bank, use_step_cache=False)
                        w_dn_e = self.trellis_down.decode_bf16(table_bank, use_step_cache=False)
                        for t0 in range(0, t, MOE_TOKEN_CHUNK):
                            t1 = min(t, t0 + MOE_TOKEN_CHUNK)
                            mlp_normed[t0:t1] = _run_moe_chunk(
                                mlp_normed[t0:t1],
                                w_gu_e,
                                w_dn_e,
                                self.gate_weight,
                                self.gate_bias,
                                topk,
                                num_exp,
                                cfg.route_scale,
                                cfg.gate_cap,
                                cfg.up_cap,
                            )
                        del w_gu_e, w_dn_e
                        return mlp_normed
                    for t0 in range(0, t, MOE_TOKEN_CHUNK):
                        t1 = min(t, t0 + MOE_TOKEN_CHUNK)
                        mlp_normed[t0:t1] = run_fn(
                            mlp_normed[t0:t1],
                            self.trellis_gate_up,
                            self.trellis_down,
                            table_bank,
                            self.gate_weight,
                            self.gate_bias,
                            topk,
                            num_exp,
                            cfg.route_scale,
                            cfg.gate_cap,
                            cfg.up_cap,
                            use_step_cache=step_cache,
                            checkpoint_moe=False,
                        )
                    return mlp_normed
                parts = [
                    run_fn(
                        mlp_normed[t0 : min(t, t0 + MOE_TOKEN_CHUNK)],
                        self.trellis_gate_up,
                        self.trellis_down,
                        table_bank,
                        self.gate_weight,
                        self.gate_bias,
                        topk,
                        num_exp,
                        cfg.route_scale,
                        cfg.gate_cap,
                        cfg.up_cap,
                        use_step_cache=step_cache,
                        checkpoint_moe=ckpt_moe,
                    )
                    for t0 in range(0, t, MOE_TOKEN_CHUNK)
                ]
                return torch.cat(parts, dim=0)
            w_gu = self.trellis_gate_up.effective_weight(table_bank, out_dtype=torch.bfloat16, nemo_layout=False)
            w_dn = self.trellis_down.effective_weight(table_bank, out_dtype=torch.bfloat16, nemo_layout=False)

        if t <= MOE_TOKEN_CHUNK:
            return _run_moe_chunk(
                mlp_normed, w_gu, w_dn, self.gate_weight, self.gate_bias, topk, num_exp, cfg.route_scale, cfg.gate_cap, cfg.up_cap
            )
        if not torch.is_grad_enabled():
            # Safe in-place overwrite per chunk in no_grad (saves 4.5 GiB at 1M!).
            for t0 in range(0, t, MOE_TOKEN_CHUNK):
                t1 = min(t, t0 + MOE_TOKEN_CHUNK)
                mlp_normed[t0:t1] = _run_moe_chunk(
                    mlp_normed[t0:t1], w_gu, w_dn, self.gate_weight, self.gate_bias, topk, num_exp, cfg.route_scale, cfg.gate_cap, cfg.up_cap
                )
            return mlp_normed
        return _ChunkedMoEFn.apply(
            mlp_normed,
            w_gu,
            w_dn,
            self.gate_weight,
            self.gate_bias.detach(),
            topk,
            num_exp,
            cfg.route_scale,
            cfg.gate_cap,
            cfg.up_cap,
            MOE_TOKEN_CHUNK,
        )

    def forward_visit(
        self,
        hidden: torch.Tensor,
        blocks: list[torch.Tensor],
        messages: torch.Tensor | None,
        batch: PackedBatchMeta,
        *,
        table_bank: TrellisTableBank | None = None,
        teacher_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
        q_chunk: int = 4096,
        loop_qs: torch.Tensor | None = None,
        prev_sources: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        cfg = self.config
        eps = cfg.rms_norm_epsilon
        block_in = hidden
        t = hidden.shape[0]
        use_long_chunk = t > LONG_SEQ_THRESHOLD

        use_sel_ac = bool(
            not use_long_chunk
            and torch.is_grad_enabled()
            and self.selective_ac_mode in ("cheap", "keep_moe")
        )
        has_prev_src = bool(loop_qs is not None and prev_sources is not None)

        if use_sel_ac:
            n_blk = len(blocks)
            n_prev = len(prev_sources) if has_prev_src else 0
            attn_in: list[torch.Tensor] = [hidden, *blocks]
            if has_prev_src:
                assert loop_qs is not None and prev_sources is not None
                attn_in.append(loop_qs)
                attn_in.extend(prev_sources)

            def _pre_attn_core(*ts: torch.Tensor) -> tuple[torch.Tensor, ...]:
                h_i = ts[0]
                blks_i = list(ts[1 : 1 + n_blk])
                if self.layer_idx == 0:
                    return (rms_norm_autograd(h_i, self.attn_norm, eps),)
                assert self.attn_query is not None
                dm = depth_mix_autograd(self.attn_query, blks_i + [h_i], eps)
                mixed = [dm[0], dm[0], dm[0]] if self.is_sliding else [dm[0], dm[1], dm[2]]
                del dm
                if has_prev_src:
                    lqs_i = ts[1 + n_blk]
                    ps_i = list(ts[2 + n_blk : 2 + n_blk + n_prev])
                    msgs_a = depth_mix_autograd(lqs_i[:3], ps_i, eps)
                    mixed = [
                        self._message_gate(which, m_in, msg)
                        for which, m_in, msg in zip(("attn", "k", "v"), mixed, msgs_a)
                    ]
                    del msgs_a
                if not self.is_sliding:
                    return (
                        rms_norm_autograd(mixed[0], self.q_input_norm, eps),
                        rms_norm_autograd(mixed[1], self.k_input_norm, eps),
                        rms_norm_autograd(mixed[2], self.v_input_norm, eps),
                    )
                if not has_prev_src:
                    return (rms_norm_autograd(mixed[0], self.attn_norm, eps),)
                return (
                    rms_norm_autograd(mixed[0], self.attn_norm, eps),
                    rms_norm_autograd(mixed[1], self.attn_norm, eps),
                    rms_norm_autograd(mixed[2], self.attn_norm, eps),
                )

            if self.selective_ac_mode == "keep_moe" and self.is_sliding:
                def _sliding_attn_block(*ts: torch.Tensor) -> torch.Tensor:
                    ys = _pre_attn_core(*ts)
                    nrm = [ys[0], ys[0], ys[0]] if len(ys) == 1 else [ys[0], ys[1], ys[2]]
                    a_out = self._forward_attention(nrm, batch, q_chunk=q_chunk)
                    return short_conv_autograd(a_out, self.attn_sconv, batch.conv_positions_i32)

                att = grad_checkpoint(_sliding_attn_block, *attn_in, use_reentrant=False)
            else:
                ys = grad_checkpoint(_pre_attn_core, *attn_in, use_reentrant=False)
                normed = [ys[0], ys[0], ys[0]] if len(ys) == 1 else [ys[0], ys[1], ys[2]]
                del ys
                att = self._forward_attention(normed, batch, q_chunk=q_chunk)
                del normed
                att = short_conv_autograd(att, self.attn_sconv, batch.conv_positions_i32)
        else:
            if self.layer_idx == 0:
                # L0 is sliding with no loop messages; rms_norm_autograd casts internally (saves 27 GiB at 1M!).
                n0 = rms_norm_autograd(hidden, self.attn_norm, eps)
                normed = [n0, n0, n0]
            elif use_long_chunk and messages is None:
                assert self.attn_query is not None
                cur_s = blocks + [hidden]
                prev_s = prev_sources if (loop_qs is not None and prev_sources is not None) else []
                if self.is_sliding:
                    n0_w, n1_w, n2_w = self.attn_norm, None, None
                else:
                    n0_w, n1_w, n2_w = self.q_input_norm, self.k_input_norm, self.v_input_norm
                if loop_qs is not None:
                    ca, ck, cv = self.controllers["attn"], self.controllers["k"], self.controllers["v"]
                    c_args = (
                        ca.down_weight, ca.forget_weight, ca.gain_weight,
                        ck.down_weight, ck.forget_weight, ck.gain_weight,
                        cv.down_weight, cv.forget_weight, cv.gain_weight,
                    )
                else:
                    c_args = (None,) * 9
                ys = _ChunkedPreAttnFn.apply(
                    self.is_sliding,
                    eps,
                    LONG_SEQ_CHUNK,
                    len(cur_s),
                    len(prev_s),
                    self.attn_query,
                    loop_qs,
                    n0_w,
                    n1_w,
                    n2_w,
                    *c_args,
                    *cur_s,
                    *prev_s,
                )
                normed = [ys[0], ys[0], ys[0]] if len(ys) == 1 else [ys[0], ys[1], ys[2]]
                del ys
            else:
                assert self.attn_query is not None
                dm = depth_mix_autograd(self.attn_query, blocks + [hidden], eps)
                mixed = [dm[0], dm[0], dm[0]] if self.is_sliding else [dm[0], dm[1], dm[2]]
                del dm

                if messages is not None:
                    mixed = [
                        self._message_gate(which, m_in, msg)
                        for which, m_in, msg in zip(("attn", "k", "v"), mixed, messages[:3])
                    ]

                if not self.is_sliding:
                    normed = [
                        rms_norm_autograd(mixed[0], self.q_input_norm, eps),
                        rms_norm_autograd(mixed[1], self.k_input_norm, eps),
                        rms_norm_autograd(mixed[2], self.v_input_norm, eps),
                    ]
                elif messages is None:
                    n0 = rms_norm_autograd(mixed[0], self.attn_norm, eps)
                    normed = [n0, n0, n0]
                else:
                    normed = [rms_norm_autograd(m_in, self.attn_norm, eps) for m_in in mixed]
                del mixed

            att = self._forward_attention(normed, batch, q_chunk=q_chunk)
            del normed
            att = short_conv_autograd(att, self.attn_sconv, batch.conv_positions_i32)

        if self.is_block_boundary:
            new_blocks = blocks + [block_in]
            res = att if use_long_chunk else att.float()
        else:
            new_blocks = blocks
            res = _AddToFP32Fn.apply(block_in, att, 65536) if use_long_chunk else add_to_fp32_autograd(block_in, att)
        del att

        if use_sel_ac:
            n_nb = len(new_blocks)
            n_prev = len(prev_sources) if has_prev_src else 0
            mlp_in_args: list[torch.Tensor] = [res, *new_blocks]
            if has_prev_src:
                assert loop_qs is not None and prev_sources is not None
                mlp_in_args.append(loop_qs)
                mlp_in_args.extend(prev_sources)

            def _pre_mlp_core(*ts: torch.Tensor) -> torch.Tensor:
                r_i = ts[0]
                nb_i = list(ts[1 : 1 + n_nb])
                mi = depth_mix_autograd(self.mlp_query, nb_i + [r_i], eps)[0]
                if has_prev_src:
                    lqs_i = ts[1 + n_nb]
                    ps_i = list(ts[2 + n_nb : 2 + n_nb + n_prev])
                    msg_m = depth_mix_autograd(lqs_i[3:4], ps_i, eps)[0]
                    mi = self._message_gate("mlp", mi, msg_m)
                    del msg_m
                return rms_norm_autograd(mi, self.mlp_norm, eps)

            mlp_normed = grad_checkpoint(_pre_mlp_core, *mlp_in_args, use_reentrant=False)
        elif use_long_chunk and messages is None:
            cur_m = new_blocks + [res]
            prev_m = prev_sources if (loop_qs is not None and prev_sources is not None) else []
            if loop_qs is not None:
                cm = self.controllers["mlp"]
                m_args = (loop_qs[3:4], self.mlp_norm, cm.down_weight, cm.forget_weight, cm.gain_weight)
            else:
                m_args = (None, self.mlp_norm, None, None, None)
            mlp_normed = _ChunkedPreMlpFn.apply(
                eps,
                LONG_SEQ_CHUNK,
                len(cur_m),
                len(prev_m),
                self.mlp_query,
                *m_args,
                *cur_m,
                *prev_m,
            )
        else:
            mlp_in = depth_mix_autograd(self.mlp_query, new_blocks + [res], eps)[0]
            if messages is not None:
                mlp_in = self._message_gate("mlp", mlp_in, messages[3])
            mlp_normed = rms_norm_autograd(mlp_in, self.mlp_norm, eps)
            del mlp_in

        exp_out = self._forward_experts(mlp_normed, table_bank=table_bank, teacher_scratch=teacher_scratch)
        del mlp_normed
        exp_out = short_conv_autograd(exp_out, self.mlp_sconv, batch.conv_positions_i32)
        out = _AddFP32ToBF16Fn.apply(res, exp_out, 65536) if use_long_chunk else add_to_bf16_autograd(res, exp_out)
        del res, exp_out
        if not batch.all_valid:
            if not torch.is_grad_enabled():
                out.mul_(batch.valid_mask[:, None])
            else:
                out = out * batch.valid_mask[:, None].to(out.dtype)
        return out, new_blocks


class _OffloadGradCheckpointFn(torch.autograd.Function):
    """True CPU-offloaded activation checkpointing (fixes PyTorch `use_reentrant=False` retaining `*args` on GPU!).

    Deduplicates `flat_args` by `(data_ptr, storage_offset, shape, stride, dtype, _version)` inside
    `stage._ac_cpu_cache` and holds ZERO GPU tensor references between forward and backward (~100 GiB
    VRAM saved at 1M tokens!).
    """

    @staticmethod
    def forward(
        ctx,
        stage: Any,
        lidx: int,
        n_blk: int,
        has_prev: bool,
        n_pb: int,
        batch: PackedBatchMeta,
        q_chunk: int,
        n_flat: int,
        *all_tensors: torch.Tensor,
    ) -> torch.Tensor:
        flat_args = all_tensors[:n_flat]
        active_params = all_tensors[n_flat:]
        layer: StandaloneInklingLayer = stage.layers[str(lidx)]
        dev = stage.device

        # Run forward with no_grad so intermediate activations are immediately freed.
        # For long sequences (> 64K), `blocks` and `prev_pass` stay on CPU and stream 32K rows at a time!
        is_long = int(flat_args[0].shape[0]) > LONG_SEQ_THRESHOLD and dev.type == "cuda"
        with torch.no_grad():
            gpu_flat = [
                (t.to(device=dev, non_blocking=False) if (t.device != dev and (i == 0 or not is_long)) else t)
                for i, t in enumerate(flat_args)
            ]
            h_in = gpu_flat[0]
            blks_in = list(gpu_flat[1 : 1 + n_blk])
            if has_prev:
                pb_in = list(gpu_flat[1 + n_blk : 1 + n_blk + n_pb])
                ph_in = gpu_flat[1 + n_blk + n_pb]
                if h_in.shape[0] > LONG_SEQ_THRESHOLD:
                    h_out, _ = layer.forward_visit(
                        h_in,
                        blks_in,
                        None,
                        batch,
                        table_bank=stage.table_bank,
                        teacher_scratch=stage.teacher_scratch,
                        q_chunk=q_chunk,
                        loop_qs=stage._loop_query_matrix(lidx),
                        prev_sources=pb_in + [ph_in],
                    )
                else:
                    msgs_in = stage._loop_messages(pb_in, ph_in, lidx)
                    h_out, _ = layer.forward_visit(
                        h_in,
                        blks_in,
                        msgs_in,
                        batch,
                        table_bank=stage.table_bank,
                        teacher_scratch=stage.teacher_scratch,
                        q_chunk=q_chunk,
                    )
            else:
                h_out, _ = layer.forward_visit(
                    h_in,
                    blks_in,
                    None,
                    batch,
                    table_bank=stage.table_bank,
                    teacher_scratch=stage.teacher_scratch,
                    q_chunk=q_chunk,
                )
            del gpu_flat

        # Copy CUDA `flat_args` to fresh CPU buffers (never key by `data_ptr`, which PyTorch's caching
        # allocator can recycle for a different tensor after release!). CPU inputs are kept by reference.
        cpu_packed: list[tuple[torch.device | None, torch.Tensor]] = []
        for t in flat_args:
            if not t.is_cuda:
                cpu_packed.append((None, t.detach()))
                continue
            cpu_t = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=False)
            cpu_t.copy_(t.detach(), non_blocking=False)
            cpu_packed.append((t.device, cpu_t))

        ctx.stage = stage
        ctx.lidx = int(lidx)
        ctx.n_blk = int(n_blk)
        ctx.has_prev = bool(has_prev)
        ctx.n_pb = int(n_pb)
        ctx.batch = batch
        ctx.q_chunk = int(q_chunk)
        ctx.n_flat = int(n_flat)
        ctx.cpu_packed = cpu_packed
        ctx.active_params = active_params
        return h_out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        stage = ctx.stage
        lidx = ctx.lidx
        n_blk = ctx.n_blk
        has_prev = ctx.has_prev
        n_pb = ctx.n_pb
        n_flat = ctx.n_flat
        active_params = ctx.active_params
        layer: StandaloneInklingLayer = stage.layers[str(lidx)]
        dev = stage.device

        # Unpack ONLY `h_in` onto GPU for long sequences (> 64K); keep `blocks`/`prev_pass` on CPU so
        # `_ChunkedPreAttnFn` & `_ChunkedPreMlpFn` stream them 32K rows at a time (`-36 GiB` at 512K, `-72 GiB` at 1M!).
        seq_len = int(ctx.cpu_packed[0][1].shape[0])
        is_long = seq_len > LONG_SEQ_THRESHOLD and dev.type == "cuda"
        gpu_args: list[torch.Tensor] = []
        orig_devs: list[torch.device | None] = []
        need_flat_flags: list[bool] = []
        for i, (orig_dev, cpu_t) in enumerate(ctx.cpu_packed):
            req = bool(ctx.needs_input_grad[8 + i])
            need_flat_flags.append(req)
            orig_devs.append(orig_dev)
            if i == 0 or not is_long:
                t = cpu_t.to(device=dev, non_blocking=False) if cpu_t.device != dev else cpu_t
            else:
                t = cpu_t
            gpu_args.append(t.detach().requires_grad_(req))

        need_param_indices = [j for j in range(len(active_params)) if ctx.needs_input_grad[8 + n_flat + j]]
        targets: list[torch.Tensor] = [gpu_args[i] for i, req in enumerate(need_flat_flags) if req]
        targets.extend(active_params[j] for j in need_param_indices)

        # Only spill single-layer inner activations to host RAM if total GPU VRAM is too small to hold
        # one recomputed layer's inner activations (~95 GiB at 1M, ~47.5 GiB at 512K) alongside weights (~18 GiB).
        # Spills only large >= 2 GiB `[seq_len, ...]` tensors (`res`, `qi/ki/vi`, `att`, `mlp_normed`).
        total_vram_gb = (
            torch.cuda.get_device_properties(dev).total_memory / float(1024**3) if dev.type == "cuda" else 999.0
        )
        need_inner_gb = (float(seq_len) / 1048576.0) * 95.0
        offload_inner = is_long and (total_vram_gb - 18.0) < need_inner_gb

        def _pack_inner(t: torch.Tensor):
            if t.is_cuda and t.ndim >= 2 and t.shape[0] == seq_len and (t.numel() * t.element_size()) >= (2 << 30):
                cpu_t = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=False)
                cpu_t.copy_(t.detach(), non_blocking=False)
                return (t.device, cpu_t)
            return (None, t)

        def _unpack_inner(packed):
            d, t = packed
            return t if d is None else t.to(device=d, non_blocking=False)

        inner_ctx = (
            torch.autograd.graph.saved_tensors_hooks(_pack_inner, _unpack_inner)
            if offload_inner
            else nullcontext()
        )

        dout_dev = dout.to(device=dev, non_blocking=False) if dout.device != dev else dout
        with torch.enable_grad(), inner_ctx:
            h_in = gpu_args[0]
            blks_in = list(gpu_args[1 : 1 + n_blk])
            if has_prev:
                pb_in = list(gpu_args[1 + n_blk : 1 + n_blk + n_pb])
                ph_in = gpu_args[1 + n_blk + n_pb]
                if h_in.shape[0] > LONG_SEQ_THRESHOLD:
                    h_re, _ = layer.forward_visit(
                        h_in,
                        blks_in,
                        None,
                        ctx.batch,
                        table_bank=stage.table_bank,
                        teacher_scratch=stage.teacher_scratch,
                        q_chunk=ctx.q_chunk,
                        loop_qs=stage._loop_query_matrix(lidx),
                        prev_sources=pb_in + [ph_in],
                    )
                else:
                    msgs_in = stage._loop_messages(pb_in, ph_in, lidx)
                    h_re, _ = layer.forward_visit(
                        h_in,
                        blks_in,
                        msgs_in,
                        ctx.batch,
                        table_bank=stage.table_bank,
                        teacher_scratch=stage.teacher_scratch,
                        q_chunk=ctx.q_chunk,
                    )
            else:
                h_re, _ = layer.forward_visit(
                    h_in,
                    blks_in,
                    None,
                    ctx.batch,
                    table_bank=stage.table_bank,
                    teacher_scratch=stage.teacher_scratch,
                    q_chunk=ctx.q_chunk,
                )
            grads = torch.autograd.grad(h_re, targets, dout_dev, allow_unused=True) if targets else ()

        del gpu_args, targets, h_re, dout_dev
        d_flat: list[torch.Tensor | None] = [None] * n_flat
        gi = 0
        for i, req in enumerate(need_flat_flags):
            if req:
                g = grads[gi]
                if g is not None:
                    want_dev = torch.device("cpu") if orig_devs[i] is None else orig_devs[i]
                    if want_dev is not None and g.device != want_dev:
                        g = g.to(want_dev, non_blocking=False)
                d_flat[i] = g
                gi += 1
        d_params: list[torch.Tensor | None] = [None] * len(active_params)
        for j in need_param_indices:
            d_params[j] = grads[gi]
            gi += 1
        return (*([None] * 8), *d_flat, *d_params)


class StandaloneInklingStage(nn.Module):
    """One pipeline stage (`PP=1`: layers 0..23; `PP=2`: stage 0 = 0..11, stage 1 = 12..23)."""

    def __init__(
        self,
        shipped_dir: Path,
        *,
        stage_id: int = 0,
        num_stages: int = 1,
        is_teacher: bool = False,
        device: torch.device | str = "cuda",
        fit_dir: Path | None = None,
        table_dir: Path | None = None,
        dense_file: Path | None = None,
        fit_tag: str = "v945-bw-kkt",
        train_codes: bool = True,
        train_scales: bool = True,
        train_tables: bool = True,
        train_controllers: bool = True,
        train_sconv: bool = True,
        train_queries: bool = True,
        train_router: bool = False,
        train_router_bias: bool = False,
        router_mask: tuple[tuple[int, int], ...] = (),
        offload_u_lat: bool = True,
        offload_precision: str = "int16",
        offload_gpu_grad_accum: bool = True,
        offload_host_owner: bool = True,
        cache_indices: bool = False,
        activation_checkpointing: bool = True,
        ac_mode: str = "auto",
        save_ac_on_cpu: bool = False,
        use_fp8: bool | None = None,
        fp8_weight_cache: str = "auto",
        bf16_weight_cache: str = "auto",
        kv_quant_cfg: TurboQuantKVConfig | None = None,
        verified_config: TextConfig | None = None,
        verified_ckpt_path: Path | None = None,
    ) -> None:
        super().__init__()
        if num_stages not in (1, 2):
            raise ValueError(f"num_stages must be 1 or 2, got {num_stages}")
        if not (0 <= stage_id < num_stages):
            raise ValueError(f"invalid stage_id={stage_id} for num_stages={num_stages}")

        self.shipped_dir = Path(shipped_dir)
        self.config = verified_config if verified_config is not None else read_text_config(self.shipped_dir)
        for layer, expert in router_mask:
            if not (0 <= layer < self.config.num_layers and 0 <= expert < self.config.experts):
                raise ValueError(f"Router mask entry {(layer, expert)} is outside the configured layers and experts")
        self.stage_id = int(stage_id)
        self.num_stages = int(num_stages)
        self.is_first = self.stage_id == 0
        self.is_last = self.stage_id == self.num_stages - 1
        self.is_teacher = bool(is_teacher)
        self.device = torch.device(device)
        # Teacher, Dense Attention, Router, and 200K Distill are ALWAYS 100% exact BF16.
        # Opt-in FP8 applies strictly to Student MoE GEMMs (`use_fp8=True` or `INKLING_FP8_STUDENT_MOE=1`).
        if self.is_teacher:
            self.use_fp8 = False
        elif use_fp8 is None:
            env_flag = os.environ.get("INKLING_FP8_STUDENT_MOE", "0").strip().lower() in ("1", "true", "yes", "on")
            cpu_emu = self.device.type == "cpu" and os.environ.get("INKLING_FP8_CPU_EMU", "0").strip().lower() in ("1", "true", "yes")
            self.use_fp8 = bool(env_flag and (fp8_hardware_supported(self.device) or cpu_emu))
        else:
            cpu_emu = self.device.type == "cpu" and os.environ.get("INKLING_FP8_CPU_EMU", "0").strip().lower() in ("1", "true", "yes")
            self.use_fp8 = bool(use_fp8 and (fp8_hardware_supported(self.device) or cpu_emu))

        vram_gb = (
            torch.cuda.get_device_properties(self.device).total_memory / float(1024**3)
            if self.device.type == "cuda"
            else 0.0
        )
        # Resolve exact AC mode:
        #   - `full`     : checkpoint entire visit
        #   - `moe`      : checkpoint MoE post-route only
        #   - `keep_moe` : checkpoint cheap controllers + sliding attn; KEEP 100% of MoE & Full-Attn saved!
        #   - `cheap`    : checkpoint ONLY pre-attn & pre-mlp controllers (~6% FLOPs); KEEP 100% of MoE & ALL Attn saved!
        #   - `none`     : zero checkpointing
        if self.is_teacher or not activation_checkpointing:
            resolved_ac = "none"
        elif save_ac_on_cpu:
            resolved_ac = "full"
        elif ac_mode == "auto":
            if self.device.type != "cuda":
                resolved_ac = "full"
            elif vram_gb >= 120.0:
                resolved_ac = "cheap"
            elif vram_gb >= 88.0:
                # Measured on 95 GiB RTX PRO 6000 S:
                #   Phase 1 (`train_codes=True`): static = 37.7 GiB; S0 keep_moe (1.5x mb) = 88.1 GiB;
                #     S1 keep_moe (1.0x mb) + bf16 loop cache (12.2 GiB) + distill = ~83 GiB (vs cheap OOM at 91.1 GiB!).
                #   Phase 3 (`train_codes=False`): static = 14.5 GiB + cache=all (24.5 GiB);
                #     S0 keep_moe / S1 cheap = 88.05 GiB (confirmed zero-OOM!).
                if num_stages == 2 and self.is_last and not train_codes:
                    resolved_ac = "cheap"
                else:
                    resolved_ac = "keep_moe"
            elif vram_gb >= 72.0:
                if not train_codes:
                    resolved_ac = "cheap" if (num_stages == 2 and self.is_last) else "keep_moe"
                else:
                    resolved_ac = "keep_moe" if (num_stages == 2 and self.is_last) else "full"
            else:
                resolved_ac = "full"
        else:
            resolved_ac = str(ac_mode)
        if resolved_ac not in ("full", "moe", "keep_moe", "cheap", "none"):
            raise ValueError(f"ac_mode must be 'auto', 'full', 'moe', 'keep_moe', 'cheap', or 'none', got {resolved_ac!r}")
        self.ac_mode = resolved_ac
        self.activation_checkpointing = bool(resolved_ac == "full" and not is_teacher)
        self.save_ac_on_cpu = bool(save_ac_on_cpu)

        if fp8_weight_cache == "auto":
            if not self.use_fp8 or self.is_teacher or save_ac_on_cpu:
                resolved_fp8_cache = "none"
            else:
                resolved_fp8_cache = "all" if (vram_gb >= 78.0 or self.device.type != "cuda") else "loop"
        else:
            resolved_fp8_cache = str(fp8_weight_cache)
        self.fp8_weight_cache = resolved_fp8_cache

        if bf16_weight_cache == "auto":
            if self.use_fp8 or self.is_teacher or save_ac_on_cpu or self.device.type != "cuda":
                resolved_bf16_cache = "none"
            elif vram_gb >= 120.0:
                resolved_bf16_cache = "all" if (not train_codes or vram_gb >= 150.0) else "loop"
            elif vram_gb >= 88.0:
                if not train_codes:
                    resolved_bf16_cache = "all"
                elif num_stages == 2 and self.is_last and resolved_ac == "keep_moe":
                    # Stage 1 holds 1.0x mb (~67 GiB w/ keep_moe) + 12.2 GiB loop cache = ~83 GiB -> kills 75% of S1 decodes!
                    resolved_bf16_cache = "loop"
                else:
                    resolved_bf16_cache = "none"
            else:
                resolved_bf16_cache = "none"
        else:
            resolved_bf16_cache = str(bf16_weight_cache)
        self.bf16_weight_cache = resolved_bf16_cache
        # Storage-deduplicated CPU cache for `save_ac_on_cpu=True` (cuts 1M host RAM from 936 GiB -> ~108 GiB/stage!).
        self._ac_cpu_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self.fit_dir = Path(fit_dir) if fit_dir is not None else None
        self.table_dir = Path(table_dir) if table_dir is not None else self.fit_dir
        self.dense_file = Path(dense_file) if dense_file is not None else None
        self.fit_tag = str(fit_tag)

        if num_stages == 1:
            self.layer_ids = list(range(self.config.num_layers))
        elif stage_id == 0:
            self.layer_ids = list(range(0, 12))  # 6 pre-loop + 6*3 loop = 24 visits
        else:
            self.layer_ids = list(range(12, self.config.num_layers))  # 6*3 loop + 6 post-loop = 24 visits
        layer_set = set(self.layer_ids)

        # Load only needed dense weights + (if teacher) packed NVFP4/MXFP8 expert tensors from shipped ckpt.
        raw_weights: dict[str, torch.Tensor] = {}
        packed_experts: dict[int, dict[str, torch.Tensor]] = {l: {} for l in self.layer_ids}
        ckpt_open_path = Path(verified_ckpt_path) if verified_ckpt_path is not None else (self.shipped_dir / CHECKPOINT_FILE)
        with safe_open(ckpt_open_path, framework="pt", device="cpu") as sf:
            for key in sf.keys():
                if not key.startswith(TEXT_PREFIX):
                    continue
                short = key[len(TEXT_PREFIX) :]
                if short.startswith("layers."):
                    lidx = int(short.split(".")[1])
                    if lidx not in layer_set:
                        continue
                    if ".mlp.experts." in short:
                        if is_teacher:
                            packed_experts[lidx][short.split(".mlp.experts.")[1]] = sf.get_tensor(key)
                    else:
                        raw_weights[short] = sf.get_tensor(key)
                elif short.startswith("attn_res.attn_queries."):
                    lidx = int(short.split(".")[-1]) + 1
                    if lidx in layer_set:
                        raw_weights[short] = sf.get_tensor(key)
                elif short.startswith("attn_res.mlp_queries."):
                    lidx = int(short.split(".")[-1])
                    if lidx in layer_set:
                        raw_weights[short] = sf.get_tensor(key)
                elif short in ("embed.weight", "embed_norm.weight"):
                    if self.is_first:
                        raw_weights[short] = sf.get_tensor(key)
                elif short in ("unembed.weight", "norm.weight", "attn_res.output_query"):
                    if self.is_last:
                        raw_weights[short] = sf.get_tensor(key)
                elif short in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
                    raw_weights[short] = sf.get_tensor(key)

        # Attach TrellisTableBank (student only).
        if not is_teacher:
            assert self.table_dir is not None
            self.table_bank: TrellisTableBank | None = TrellisTableBank(
                self.table_dir, bits=BIT_WIDTHS, trainable=train_tables
            ).to(self.device)
        else:
            self.table_bank = None

        # Snapshot untouched shipped continuous weights BEFORE applying any `.raw` overrides from healed dense_file!
        self._shipped_anchors: dict[str, torch.Tensor] = {}
        if not is_teacher and self.dense_file is not None:
            if not self.dense_file.exists():
                raise FileNotFoundError(f"dense_file not found: {self.dense_file}")
            with safe_open(self.dense_file, framework="pt", device="cpu") as dsf:
                dkeys = set(dsf.keys())
                # 1. Quantized attention + unembed matrices (strictly assert 100% loaded; never silently fall back!).
                loaded_quant = 0
                expected_quant = len(self.layer_ids) * len(QUANT_ATTN_PROJS) + (1 if self.is_last else 0)
                if self.is_last and any(f"unembed.weight.{s}" in dkeys for s in ("numbers", "raw", "start_state")):
                    val = _decode_block6_tensor(dsf, "unembed.weight", self.device, table_bank=self.table_bank)
                    raw_weights["unembed.weight"] = val.to(device="cpu", dtype=torch.bfloat16)
                    loaded_quant += 1
                for lidx in self.layer_ids:
                    for proj in QUANT_ATTN_PROJS:
                        tname = f"layers.{lidx}.attn.{proj}.weight"
                        if any(f"{tname}.{s}" in dkeys for s in ("numbers", "raw", "start_state")):
                            val = _decode_block6_tensor(dsf, tname, self.device, table_bank=self.table_bank)
                            raw_weights[tname] = val.to(device="cpu", dtype=torch.bfloat16)
                            loaded_quant += 1
                if loaded_quant != expected_quant:
                    raise RuntimeError(
                        f"dense_file {self.dense_file} missing quantized dense matrices on stage {self.stage_id}: "
                        f"loaded {loaded_quant}/{expected_quant}"
                    )
                # 2. Healed `.raw` continuous overrides (saving shipped copies for L2 anchor first!).
                for dk in dkeys:
                    if not dk.endswith(".raw") or dk.startswith("unembed."):
                        continue
                    rname = dk[:-4]
                    if rname in raw_weights:
                        self._shipped_anchors[rname] = raw_weights[rname].detach().clone()
                        raw_weights[rname] = dsf.get_tensor(dk)

        # Stage-level global tensors.
        if self.is_first:
            self.register_buffer(
                "embed_weight", raw_weights["embed.weight"].to(device=self.device, dtype=torch.bfloat16).contiguous(), persistent=False
            )
            self.register_buffer(
                "embed_norm", raw_weights["embed_norm.weight"].to(device=self.device, dtype=torch.float32).contiguous(), persistent=False
            )
        if self.is_last:
            unemb = raw_weights["unembed.weight"][: self.config.unpadded_vocabulary_size]
            self.register_buffer(
                "unembed_weight", unemb.to(device=self.device, dtype=torch.bfloat16).contiguous(), persistent=False
            )
            # 200K vocab projection stays 100% exact BF16 (zero Step-0 KL drift!).
            self.unembed_fp8: FP8LinearPack | None = None
            self.register_buffer(
                "final_norm", raw_weights["norm.weight"].to(device=self.device, dtype=torch.float32).contiguous(), persistent=False
            )
            self.output_query = nn.Parameter(
                raw_weights["attn_res.output_query"].to(device=self.device, dtype=torch.float32).contiguous(),
                requires_grad=(not is_teacher and train_queries),
            )
        else:
            self.unembed_fp8 = None
            self.register_parameter("output_query", None)

        # Slice cross-pass loop queries for ONLY the loop layers owned by this stage!
        owned_loop = [l - self.config.loop_start for l in self.layer_ids if self.config.is_loop_layer(l)]
        self.owned_loop_offsets = {l: idx for idx, l in enumerate(l for l in self.layer_ids if self.config.is_loop_layer(l))}
        if owned_loop:
            qm_full = raw_weights["middle_cycle_cross_pass_queries"].unflatten(0, (-1, 2))  # [12, 2, H]
            kv_full = raw_weights["middle_cycle_cross_pass_kv_queries"].unflatten(0, (-1, 2))
            lo, hi = min(owned_loop), max(owned_loop) + 1
            self.loop_slice = (lo, hi)
            self.cross_pass_queries = nn.Parameter(
                qm_full[lo:hi].reshape(-1, self.config.hidden_size).to(device=self.device, dtype=torch.float32).contiguous(),
                requires_grad=(not is_teacher and train_queries),
            )
            self.cross_pass_kv_queries = nn.Parameter(
                kv_full[lo:hi].reshape(-1, self.config.hidden_size).to(device=self.device, dtype=torch.float32).contiguous(),
                requires_grad=(not is_teacher and train_queries),
            )
            # Save shipped slices for L2 anchor if raw override existed on full cross_pass tensors.
            for full_k, attr_k in (
                ("middle_cycle_cross_pass_queries", "cross_pass_queries"),
                ("middle_cycle_cross_pass_kv_queries", "cross_pass_kv_queries"),
            ):
                if full_k in self._shipped_anchors:
                    sl = self._shipped_anchors[full_k].unflatten(0, (-1, 2))[lo:hi].reshape(-1, self.config.hidden_size)
                    self._shipped_anchors[attr_k] = sl.clone()
        else:
            self.loop_slice = (0, 0)
            self.register_parameter("cross_pass_queries", None)
            self.register_parameter("cross_pass_kv_queries", None)

        # Shared 1-layer BF16 scratch for teacher unpack (freed immediately when pre-converting to FP8!).
        teacher_init_scratch: tuple[torch.Tensor, torch.Tensor] | None = None
        if is_teacher:
            teacher_init_scratch = (
                torch.empty(
                    (self.config.experts, 2 * self.config.expert_intermediate_size, self.config.hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                ),
                torch.empty(
                    (self.config.experts, self.config.hidden_size, self.config.expert_intermediate_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                ),
            )

        # Build owned decoder layers.
        self.layers = nn.ModuleDict()
        for lidx in self.layer_ids:
            layer_fp8_cache = self.fp8_weight_cache == "all" or (
                self.fp8_weight_cache == "loop" and self.config.is_loop_layer(lidx)
            )
            layer_bf16_cache = self.bf16_weight_cache == "all" or (
                self.bf16_weight_cache == "loop" and self.config.is_loop_layer(lidx)
            )
            self.layers[str(lidx)] = StandaloneInklingLayer(
                lidx,
                self.config,
                raw_weights,
                is_teacher=is_teacher,
                device=self.device,
                fit_dir=self.fit_dir,
                fit_tag=self.fit_tag,
                table_bank=self.table_bank,
                train_codes=train_codes,
                train_scales=train_scales,
                train_controllers=train_controllers,
                train_sconv=train_sconv,
                train_queries=train_queries,
                train_router=train_router,
                train_router_bias=train_router_bias,
                router_mask=router_mask,
                offload_u_lat=offload_u_lat,
                offload_precision=offload_precision,
                offload_gpu_grad_accum=offload_gpu_grad_accum,
                offload_host_owner=offload_host_owner,
                cache_indices=cache_indices,
                packed_teacher_experts=packed_experts[lidx] if is_teacher else None,
                use_fp8=self.use_fp8,
                fp8_step_cache=layer_fp8_cache,
                bf16_step_cache=layer_bf16_cache,
                checkpoint_moe_only=(self.ac_mode == "moe"),
                selective_ac_mode=(self.ac_mode if self.ac_mode in ("keep_moe", "cheap") else "none"),
                teacher_unpack_scratch=None,
            )

        if is_teacher:
            self.teacher_scratch: tuple[torch.Tensor, torch.Tensor] | None = teacher_init_scratch
        else:
            del teacher_init_scratch
            self.teacher_scratch = None

        del raw_weights, packed_experts
        self.kv_quant_cfg: TurboQuantKVConfig | None = None
        self.kv_quant_signs_all: torch.Tensor | None = None
        self.kv_quant_qjl_s: torch.Tensor | None = None
        self.kv_quant_trace: dict[str, Any] | None = None
        if kv_quant_cfg is not None:
            saved_signs = None
            saved_qjl = None
            if self.dense_file is not None and self.dense_file.exists():
                with safe_open(self.dense_file, framework="pt", device="cpu") as sf:
                    keys = set(sf.keys())
                    meta_sf = dict(sf.metadata() or {})
                    if "turboquant_kv.signs" in keys:
                        saved_signs = sf.get_tensor("turboquant_kv.signs")
                        exp_shape = (int(self.config.num_layers), int(self.config.head_size))
                        if tuple(saved_signs.shape) != exp_shape:
                            raise ValueError(
                                f"Saved turboquant_kv.signs shape {tuple(saved_signs.shape)} != expected {exp_shape}"
                            )
                        for mkey, cur_val in (
                            ("turboquant_kv.k_bits", str(kv_quant_cfg.k_bits)),
                            ("turboquant_kv.v_bits", str(kv_quant_cfg.v_bits)),
                            ("turboquant_kv.prefix_keep", str(kv_quant_cfg.prefix_keep)),
                            ("turboquant_kv.all_visits", "1" if kv_quant_cfg.all_visits else "0"),
                        ):
                            if mkey in meta_sf and str(meta_sf[mkey]) != cur_val:
                                raise ValueError(
                                    f"Loaded checkpoint {self.dense_file.name} has {mkey}={meta_sf[mkey]!r}, "
                                    f"which conflicts with requested {cur_val!r}"
                                )
                    elif "turboquant_kv.k_bits" in meta_sf:
                        raise ValueError(
                            f"{self.dense_file.name} has turboquant_kv metadata but is missing turboquant_kv.signs!"
                        )
                    if "turboquant_kv.qjl_s" in keys:
                        saved_qjl = sf.get_tensor("turboquant_kv.qjl_s")
            self.set_kv_quant(kv_quant_cfg, signs=saved_signs, qjl_s=saved_qjl)

    def set_kv_quant(
        self,
        cfg: TurboQuantKVConfig | None,
        *,
        enable_trace: bool = False,
        signs: torch.Tensor | None = None,
        qjl_s: torch.Tensor | None = None,
    ) -> None:
        """Configure student-only TurboQuant KV fake-quantization (no-op on teacher stages)."""
        if self.is_teacher:
            self.kv_quant_cfg = None
            self.kv_quant_signs_all = None
            self.kv_quant_qjl_s = None
            self.kv_quant_trace = {"student_visits": 0, "teacher_visits": 0, "layers": []} if enable_trace else None
            for layer in self.layers.values():
                layer.kv_quant_cfg = None
                layer.kv_quant_signs = None
                layer.kv_quant_qjl_s = None
                layer.kv_quant_trace = self.kv_quant_trace
            return

        if cfg is None or not cfg.enabled:
            self.kv_quant_cfg = None
            self.kv_quant_signs_all = None
            self.kv_quant_qjl_s = None
            self.kv_quant_trace = {"student_visits": 0, "teacher_visits": 0, "layers": []} if enable_trace else None
            for layer in self.layers.values():
                layer.kv_quant_cfg = None
                layer.kv_quant_signs = None
                layer.kv_quant_qjl_s = None
                layer.kv_quant_trace = self.kv_quant_trace
            return

        self.kv_quant_cfg = cfg
        num_layers = int(self.config.num_layers)
        hd = int(self.config.head_size)
        if signs is not None:
            all_signs = signs.to(device=self.device, dtype=torch.float32).contiguous()
        else:
            all_signs = make_rht_signs(num_layers, hd, seed=cfg.sign_seed, device=self.device)
        self.kv_quant_signs_all = all_signs
        if cfg.k_qjl_m > 0:
            self.kv_quant_qjl_s = (
                qjl_s.to(device=self.device, dtype=torch.float32).contiguous()
                if qjl_s is not None
                else make_qjl_matrix(cfg.k_qjl_m, hd, seed=cfg.qjl_seed, device=self.device)
            )
        else:
            self.kv_quant_qjl_s = None
        self.kv_quant_trace = {"student_visits": 0, "teacher_visits": 0, "layers": []} if enable_trace else None
        for lidx_s, layer in self.layers.items():
            lidx = int(lidx_s)
            layer.kv_quant_cfg = cfg
            layer.kv_quant_signs = all_signs[lidx].contiguous()
            layer.kv_quant_qjl_s = self.kv_quant_qjl_s
            layer.kv_quant_trace = self.kv_quant_trace

    def reset_kv_quant_trace(self) -> None:
        if self.kv_quant_trace is not None:
            self.kv_quant_trace["student_visits"] = 0
            self.kv_quant_trace["teacher_visits"] = 0
            self.kv_quant_trace["layers"].clear()

    def _loop_query_matrix(self, layer_idx: int) -> torch.Tensor:
        assert self.cross_pass_queries is not None and self.cross_pass_kv_queries is not None
        local_i = self.owned_loop_offsets[layer_idx]
        qm = self.cross_pass_queries.unflatten(0, (-1, 2))[local_i]
        kv = self.cross_pass_kv_queries.unflatten(0, (-1, 2))[local_i]
        return torch.stack((qm[0], kv[0], kv[1], qm[1]), dim=0)

    def _loop_messages(self, prev_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, layer_idx: int) -> torch.Tensor:
        qs = self._loop_query_matrix(layer_idx)
        return depth_mix_autograd(qs, prev_blocks + [prev_hidden], self.config.rms_norm_epsilon)

    def reset_ac_cpu_cache(self) -> None:
        """No-op hook kept for API compatibility (CPU AC buffers are owned per-layer without data_ptr aliasing)."""
        self._ac_cpu_cache.clear()

    def clear_step_weight_cache(self) -> None:
        """Invalidate per-step cached FP8/BF16 decoded Trellis weights after any param/code mutation."""
        for part in self.iter_trellis_parts():
            part.clear_step_cache()

    @torch.no_grad()
    def sync_dp_codes(self, dp_gpu_group: Any, dp_cpu_group: Any = None, *, sync_offload_delta_u: bool = False) -> None:
        """Broadcast discrete Viterbi codes from dp_rank==0 over GPU NCCL so DP replicas never diverge on ties."""
        if dp_gpu_group is None or not dist.is_initialized() or dist.get_world_size(dp_gpu_group) <= 1:
            return
        src_rank = dist.get_global_rank(dp_gpu_group, 0)
        for part in self.iter_trellis_parts():
            for bucket in part.buckets.values():
                dist.broadcast(bucket.start_state, src=src_rank, group=dp_gpu_group)
                for p_idx in range(bucket.bits):
                    dist.broadcast(getattr(bucket, f"plane_{p_idx}"), src=src_rank, group=dp_gpu_group)
                if bucket.flat_z is not None:
                    dist.broadcast(bucket.flat_z.view(torch.uint8), src=src_rank, group=dp_gpu_group)
                bucket._code_version = int(getattr(bucket, "_code_version", 0)) + 1
                if bucket.u_lat is not None:
                    dist.broadcast(bucket.u_lat.data, src=src_rank, group=dp_gpu_group)
                if sync_offload_delta_u:
                    st = getattr(bucket, "offload_state", None)
                    if st is not None and st.enabled and dp_cpu_group is not None and dist.get_world_size(dp_cpu_group) > 1:
                        cpu_src = dist.get_global_rank(dp_cpu_group, 0)
                        if st.precision == "int16" and st.delta_u_i16 is not None:
                            dist.broadcast(st.delta_u_i16.view(torch.uint8), src=cpu_src, group=dp_cpu_group)
                        elif st.delta_u_f32 is not None:
                            dist.broadcast(st.delta_u_f32, src=cpu_src, group=dp_cpu_group)
                        mx = torch.tensor(float(st.max_abs_delta_u), dtype=torch.float64)
                        dist.broadcast(mx, src=cpu_src, group=dp_cpu_group)
                        st.max_abs_delta_u = float(mx.item())

    def _run_layer(
        self,
        lidx: int,
        hidden: torch.Tensor,
        blocks: list[torch.Tensor],
        prev_pass: tuple[list[torch.Tensor], torch.Tensor] | None,
        batch: PackedBatchMeta,
        q_chunk: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        layer: StandaloneInklingLayer = self.layers[str(lidx)]  # type: ignore[assignment]
        use_ac = self.activation_checkpointing and torch.is_grad_enabled()

        if not use_ac:
            if prev_pass is not None and (
                hidden.shape[0] > LONG_SEQ_THRESHOLD
                or (torch.is_grad_enabled() and layer.selective_ac_mode in ("cheap", "keep_moe"))
            ):
                return layer.forward_visit(
                    hidden,
                    blocks,
                    None,
                    batch,
                    table_bank=self.table_bank,
                    teacher_scratch=self.teacher_scratch,
                    q_chunk=q_chunk,
                    loop_qs=self._loop_query_matrix(lidx),
                    prev_sources=prev_pass[0] + [prev_pass[1]],
                )
            msgs = self._loop_messages(prev_pass[0], prev_pass[1], lidx) if prev_pass is not None else None
            return layer.forward_visit(
                hidden,
                blocks,
                msgs,
                batch,
                table_bank=self.table_bank,
                teacher_scratch=self.teacher_scratch,
                q_chunk=q_chunk,
            )

        # Non-reentrant AC wrapping the whole visit (including loop_messages!), with optional CPU save for 1M!
        n_blk = len(blocks)
        has_prev = prev_pass is not None
        n_pb = len(prev_pass[0]) if prev_pass is not None else 0
        flat_args: list[torch.Tensor] = [hidden, *blocks]
        if prev_pass is not None:
            flat_args.extend(prev_pass[0])
            flat_args.append(prev_pass[1])

        def _visit_fn(*tensors: torch.Tensor) -> torch.Tensor:
            h_in = tensors[0]
            blks_in = list(tensors[1 : 1 + n_blk])
            if has_prev:
                pb_in = list(tensors[1 + n_blk : 1 + n_blk + n_pb])
                ph_in = tensors[1 + n_blk + n_pb]
                if h_in.shape[0] > LONG_SEQ_THRESHOLD:
                    h_out, _ = layer.forward_visit(
                        h_in,
                        blks_in,
                        None,
                        batch,
                        table_bank=self.table_bank,
                        teacher_scratch=self.teacher_scratch,
                        q_chunk=q_chunk,
                        loop_qs=self._loop_query_matrix(lidx),
                        prev_sources=pb_in + [ph_in],
                    )
                    return h_out
                msgs_in = self._loop_messages(pb_in, ph_in, lidx)
            else:
                msgs_in = None
            h_out, _ = layer.forward_visit(
                h_in,
                blks_in,
                msgs_in,
                batch,
                table_bank=self.table_bank,
                teacher_scratch=self.teacher_scratch,
                q_chunk=q_chunk,
            )
            return h_out

        if self.save_ac_on_cpu:
            extra_p: list[torch.Tensor] = [p for p in layer.parameters() if p.requires_grad and p is not layer.gate_bias]
            if self.table_bank is not None:
                extra_p.extend(p for p in self.table_bank.parameters() if p.requires_grad)
            if has_prev:
                if self.cross_pass_queries is not None and self.cross_pass_queries.requires_grad:
                    extra_p.append(self.cross_pass_queries)
                if self.cross_pass_kv_queries is not None and self.cross_pass_kv_queries.requires_grad:
                    extra_p.append(self.cross_pass_kv_queries)
            h_out = _OffloadGradCheckpointFn.apply(
                self, lidx, n_blk, has_prev, n_pb, batch, q_chunk, len(flat_args), *flat_args, *extra_p
            )
            new_blocks = blocks + [hidden] if layer.is_block_boundary else blocks
            return h_out, new_blocks

        h_out = grad_checkpoint(_visit_fn, *flat_args, use_reentrant=False)
        new_blocks = blocks + [hidden] if layer.is_block_boundary else blocks
        return h_out, new_blocks

    # ---- Segment Runners (Exact for Both PP=1 and 6-Segment PP=2!) ---------------------

    def embed_tokens(self, input_ids: torch.Tensor, batch: PackedBatchMeta) -> torch.Tensor:
        ids_1d = input_ids.reshape(-1).to(self.device)
        rows = self.embed_weight[ids_1d]
        out = rms_norm_autograd(rows, self.embed_norm, self.config.rms_norm_epsilon)
        if not batch.all_valid:
            if not torch.is_grad_enabled():
                out.mul_(batch.valid_mask[:, None])
            else:
                out = out * batch.valid_mask[:, None].to(out.dtype)
        return out

    def run_layers_range(
        self,
        start_layer: int,
        end_layer: int,
        hidden: torch.Tensor,
        blocks: list[torch.Tensor],
        prev_pass: tuple[list[torch.Tensor], torch.Tensor] | None,
        batch: PackedBatchMeta,
        *,
        visit_offset: int = 0,
        tap_ids: set[int] | None = None,
        taps_out: dict[int, torch.Tensor] | None = None,
        q_chunk: int = 4096,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        v = visit_offset
        for lidx in range(start_layer, end_layer):
            if tap_ids and taps_out is not None and v in tap_ids:
                taps_out[v] = (
                    hidden.detach().to("cpu", non_blocking=False)
                    if (self.is_teacher and hidden.shape[0] > LONG_SEQ_THRESHOLD)
                    else hidden
                )
            hidden, blocks = self._run_layer(lidx, hidden, blocks, prev_pass, batch, q_chunk=q_chunk)
            v += 1
        return hidden, blocks

    def finalize_hidden(self, hidden: torch.Tensor, blocks: list[torch.Tensor]) -> torch.Tensor:
        assert self.is_last and self.output_query is not None
        cur_s = blocks + [hidden]
        if hidden.shape[0] > LONG_SEQ_THRESHOLD or any(t.device != self.device for t in cur_s):
            return _ChunkedPreMlpFn.apply(
                self.config.rms_norm_epsilon,
                LONG_SEQ_CHUNK,
                len(cur_s),
                0,
                self.output_query,
                None,
                self.final_norm,
                None,
                None,
                None,
                *cur_s,
            )
        final = depth_mix_autograd(self.output_query, cur_s, self.config.rms_norm_epsilon)[0]
        return rms_norm_autograd(final, self.final_norm, self.config.rms_norm_epsilon)

    def forward_full_pp1(
        self,
        input_ids: torch.Tensor,
        batch: PackedBatchMeta,
        *,
        tap_ids: tuple[int, ...] = (),
        q_chunk: int = 4096,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Full 48-visit forward pass when `num_stages == 1` (matches `reference/model.py` bit-for-bit!)."""
        assert self.num_stages == 1
        cfg = self.config
        tap_set = set(int(x) for x in tap_ids)
        taps: dict[int, torch.Tensor] = {}

        hidden = self.embed_tokens(input_ids, batch)
        blocks: list[torch.Tensor] = []

        # Prelude L0..L5 (visits 0..5)
        hidden, blocks = self.run_layers_range(
            0, cfg.loop_start, hidden, blocks, None, batch, visit_offset=0, tap_ids=tap_set, taps_out=taps, q_chunk=q_chunk
        )

        pre_hidden, pre_blocks = hidden, list(blocks)
        pre_nblk = len(pre_blocks)
        prev_pass: tuple[list[torch.Tensor], torch.Tensor] | None = None
        v_cursor = cfg.loop_start

        for _ in range(cfg.loop_passes):
            hidden, blocks = pre_hidden, list(pre_blocks)
            hidden, blocks = self.run_layers_range(
                cfg.loop_start,
                cfg.loop_end,
                hidden,
                blocks,
                prev_pass,
                batch,
                visit_offset=v_cursor,
                tap_ids=tap_set,
                taps_out=taps,
                q_chunk=q_chunk,
            )
            v_cursor += cfg.loop_end - cfg.loop_start
            prev_pass = (blocks[pre_nblk + 1 :], hidden)

        # Coda L18..L23 (visits 42..47)
        hidden, blocks = self.run_layers_range(
            cfg.loop_end,
            cfg.num_layers,
            hidden,
            blocks,
            None,
            batch,
            visit_offset=v_cursor,
            tap_ids=tap_set,
            taps_out=taps,
            q_chunk=q_chunk,
        )
        final_h = self.finalize_hidden(hidden, blocks)
        if 48 in tap_set:
            taps[48] = final_h
        return final_h, taps

    # ---- Optimizer Groups, L2 Anchors, Resnap, Freeze, EMA & Box 12 Export -------------

    def iter_trellis_parts(self) -> list[TrellisMoEPart]:
        parts: list[TrellisMoEPart] = []
        for lidx in self.layer_ids:
            layer: StandaloneInklingLayer = self.layers[str(lidx)]  # type: ignore[assignment]
            if layer.trellis_gate_up is not None:
                parts.append(layer.trellis_gate_up)
            if layer.trellis_down is not None:
                parts.append(layer.trellis_down)
        return parts

    def offload_entries(self, base_lr_2b: float) -> list[tuple[Any, Any, float]]:
        entries = []
        for part in self.iter_trellis_parts():
            for key, bucket in part.buckets.items():
                st = getattr(bucket, "offload_state", None)
                if st is not None and st.enabled:
                    entries.append((bucket, st, float(base_lr_2b) * BIT_LR_MULTIPLIERS[int(key)]))
        return entries

    def enable_deferred_trellis_bwd(self, enabled: bool = True) -> None:
        """Enable once-per-step Trellis STE backward (0 GB extra VRAM in Phase 1, 16x fewer STE passes!)."""
        parts = list(self.iter_trellis_parts())
        if enabled:
            # Release all per-bucket GPU `grad_accum` buffers before allocating contiguous
            # `_deferred_dw` buffers so PyTorch's caching allocator doesn't fragment near 96 GB.
            released = False
            for part in parts:
                for bucket in part.buckets.values():
                    st = getattr(bucket, "offload_state", None)
                    if st is not None and hasattr(st, "release_gpu_grad_accum") and getattr(st, "grad_accum", None) is not None:
                        st.release_gpu_grad_accum()
                        released = True
            if released and torch.cuda.is_available():
                torch.cuda.empty_cache()
        for part in parts:
            part.enable_deferred_dw(bool(enabled))

    @torch.no_grad()
    def flush_deferred_trellis_grads(self, *, offload_opt: Any = None, inv_scale: float = 1.0) -> None:
        """Flush once-per-step deferred `dW` into `grad_table`, `grad_scale`, `grad_u_lat`, and pipelined D2H."""
        if self.table_bank is None:
            return
        parts = [p for p in self.iter_trellis_parts() if getattr(p, "_deferred_dw_enabled", False)]
        if not parts:
            return
        use_off_pipe = (
            offload_opt is not None
            and offload_opt.active
            and any(getattr(st, "deferred_part_mode", False) for _, st, _ in offload_opt.entries)
        )
        if use_off_pipe:
            offload_opt.begin_deferred_flush(inv_scale=inv_scale)
        for part in parts:
            part.flush_deferred_dw(self.table_bank, offload_opt=offload_opt if use_off_pipe else None)
        if use_off_pipe:
            offload_opt.finish_deferred_flush()

    def enable_deferred_table_grads(self, enabled: bool = True) -> None:
        """Enable once-per-step `grad_table` flush from GPU `grad_accum` (saves ~9s/step on SM80!)."""
        for part in self.iter_trellis_parts():
            for bucket in part.buckets.values():
                st = getattr(bucket, "offload_state", None)
                if st is not None and getattr(st, "enabled", False) and getattr(st, "grad_accum_is_cuda", False):
                    st.defer_table_grad = bool(enabled)

    @torch.no_grad()
    def flush_deferred_table_grads(self) -> None:
        """Compute deferred `grad_table` once from accumulated GPU `grad_accum` before norm/all-reduce."""
        if self.table_bank is None:
            return
        for part in self.iter_trellis_parts():
            for bucket in part.buckets.values():
                bucket.flush_deferred_table_grad(self.table_bank)

    def build_param_groups(
        self,
        *,
        lr_2b: float = 2.5e-3,
        lr_scale: float = 1.0e-5,
        lr_table: float = 1.0e-4,
        lr_controllers: float = 2.0e-5,
        lr_sconv: float = 2.0e-5,
        lr_queries: float = 3.0e-5,
        lr_router: float = 2.0e-5,
    ) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        seen: set[int] = set()

        u_by_b: dict[int, list[nn.Parameter]] = {b: [] for b in BIT_WIDTHS}
        scales: list[nn.Parameter] = []
        for part in self.iter_trellis_parts():
            for key, bkt in part.buckets.items():
                b = int(key)
                if bkt.u_lat is not None and bkt.u_lat.requires_grad:
                    u_by_b[b].append(bkt.u_lat)
                    seen.add(id(bkt.u_lat))
                if bkt.scale.requires_grad:
                    scales.append(bkt.scale)
                    seen.add(id(bkt.scale))
        for b in BIT_WIDTHS:
            if u_by_b[b]:
                groups.append({"params": u_by_b[b], "lr": float(lr_2b) * BIT_LR_MULTIPLIERS[b], "weight_decay": 0.0, "name": f"trellis_u_lat_b{b}"})
        if scales:
            groups.append({"params": scales, "lr": float(lr_scale), "weight_decay": 0.0, "name": "trellis_scales"})

        if self.table_bank is not None:
            tbl_p = [p for p in self.table_bank.parameters() if p.requires_grad]
            for p in tbl_p:
                seen.add(id(p))
            if tbl_p:
                groups.append({"params": tbl_p, "lr": float(lr_table), "weight_decay": 0.0, "name": "trellis_tables"})

        ctrls, sconvs, queries, routers = [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen or name.endswith("._offload_grad_anchor"):
                continue
            seen.add(id(p))
            if ".controllers." in name:
                ctrls.append(p)
            elif name.endswith((".attn_sconv", ".mlp_sconv")):
                sconvs.append(p)
            elif "query" in name or "queries" in name:
                queries.append(p)
            elif name.endswith((".gate_weight", ".gate_bias")):
                routers.append(p)
        if ctrls:
            groups.append({"params": ctrls, "lr": float(lr_controllers), "weight_decay": 0.0, "name": "controllers"})
        if sconvs:
            groups.append({"params": sconvs, "lr": float(lr_sconv), "weight_decay": 0.0, "name": "sconv"})
        if queries:
            groups.append({"params": queries, "lr": float(lr_queries), "weight_decay": 0.0, "name": "queries"})
        if routers:
            groups.append({"params": routers, "lr": float(lr_router), "weight_decay": 0.0, "name": "router"})
        return groups

    def build_l2_anchors(self, weights: dict[str, float]) -> list[tuple[nn.Parameter, torch.Tensor, float]]:
        anchors: list[tuple[nn.Parameter, torch.Tensor, float]] = []
        hf_map = self._hf_param_map()
        for name, p in self.named_parameters():
            if not p.requires_grad or name.endswith("._offload_grad_anchor"):
                continue
            lam = 0.0
            if ".controllers." in name:
                lam = float(weights.get("controllers", 0.0))
            elif name.endswith((".attn_sconv", ".mlp_sconv")):
                lam = float(weights.get("sconv", 0.0))
            elif "query" in name or "queries" in name:
                lam = float(weights.get("queries", 0.0))
            if lam <= 0.0:
                continue
            hf_name = hf_map.get(name, "")
            if name in self._shipped_anchors:
                ref = self._shipped_anchors[name].to(device=p.device, dtype=p.dtype)
            elif hf_name in self._shipped_anchors:
                ref = self._shipped_anchors[hf_name].to(device=p.device, dtype=p.dtype)
                if ref.ndim == p.ndim + 1 and ref.shape[1] == 1:
                    ref = ref.squeeze(1)
            else:
                ref = p.detach().clone()
            anchors.append((p, ref.contiguous(), lam))
        return anchors

    def _hf_param_map(self) -> dict[str, str]:
        """Map local parameter names -> checkpoint tensor names (without `model.llm.`)."""
        m: dict[str, str] = {}
        for lidx in self.layer_ids:
            p = f"layers.{lidx}."
            layer = self.layers[str(lidx)]
            if isinstance(layer.gate_weight, nn.Parameter):
                m[f"{p}gate_weight"] = f"{p}mlp.gate.weight"
            if isinstance(layer.gate_bias, nn.Parameter):
                m[f"{p}gate_bias"] = f"{p}mlp.gate.bias"
            m[f"layers.{lidx}.attn_sconv"] = f"{p}attn_sconv.weight"
            m[f"layers.{lidx}.mlp_sconv"] = f"{p}mlp_sconv.weight"
            if lidx > 0:
                m[f"layers.{lidx}.attn_query"] = f"attn_res.attn_queries.{lidx - 1}"
            m[f"layers.{lidx}.mlp_query"] = f"attn_res.mlp_queries.{lidx}"
            if self.config.is_loop_layer(lidx):
                for which in ("attn", "k", "v", "mlp"):
                    for w in ("down_weight", "forget_weight", "gain_weight"):
                        m[f"layers.{lidx}.controllers.{which}.{w}"] = f"{p}controllers.{which}.{w}"
        if self.is_last:
            m["output_query"] = "attn_res.output_query"
        return m

    @torch.no_grad()
    def resnap_trellis(
        self,
        optimizer: Any = None,
        *,
        proximal_pull: float = 0.15,
        use_fisher: bool = True,
        chunk_e: int = 16,
        only_dirty: bool = False,
    ) -> dict[str, Any]:
        assert self.table_bank is not None
        opt_state = optimizer.state if (optimizer is not None and hasattr(optimizer, "state")) else {}
        trellis_cache = {
            b: cut_trellis.Trellis(self.table_bank.get(b).detach().float()) for b in self.table_bank.bits_tuple
        }
        tot_changed = 0
        tot_checked = 0
        dirty_buckets = 0
        changed_buckets = 0
        by_bits: dict[int, list[int]] = {b: [0, 0] for b in BIT_WIDTHS}
        shared_prefetcher = None
        table_digests: dict[int, bytes] = {}
        if self.table_bank is not None:
            from heal.cpu_offload import HostBucketState

            for bits in self.table_bank.bits_tuple:
                table_digests[bits] = HostBucketState._table_digest(self.table_bank.get(bits))
        if self.device.type == "cuda":
            from heal.cpu_offload import _ResnapH2DPrefetcher

            shared_prefetcher = _ResnapH2DPrefetcher(self.device)
        try:
            for part in self.iter_trellis_parts():
                for key, bucket in part.buckets.items():
                    tbl = bucket.active_table(self.table_bank)
                    cached_t = trellis_cache.get(bucket.bits) if bucket.local_table is None else None
                    tbl_dig = table_digests.get(bucket.bits) if bucket.local_table is None else None
                    if bucket.offload_state is not None and bucket.offload_state.enabled:
                        rep = bucket.offload_state.viterbi_resnap_streaming(
                            bucket,
                            tbl,
                            proximal_pull=proximal_pull,
                            use_fisher=use_fisher,
                            precomputed_trellis=cached_t,
                            chunk_e=chunk_e,
                            prefetcher=shared_prefetcher,
                            only_dirty=only_dirty,
                            table_digest=tbl_dig,
                        )
                    elif bucket.u_lat is not None and bucket.u_lat.requires_grad:
                        fw = None
                        if use_fisher and bucket.u_lat in opt_state and "exp_avg_sq" in opt_state[bucket.u_lat]:
                            fw = opt_state[bucket.u_lat]["exp_avg_sq"].float().sqrt()
                        rep = bucket.viterbi_resnap(tbl, fisher_weights=fw, proximal_pull=proximal_pull, precomputed_trellis=cached_t)
                    else:
                        continue
                    b = rep["bits"]
                    if rep["checked_codes"] > 0:
                        dirty_buckets += 1
                    if rep["changed_codes"] > 0:
                        changed_buckets += 1
                    tot_changed += rep["changed_codes"]
                    tot_checked += rep["checked_codes"]
                    by_bits[b][0] += rep["changed_codes"]
                    by_bits[b][1] += rep["checked_codes"]
        finally:
            if shared_prefetcher is not None:
                shared_prefetcher.drain()
        return {
            "changed_codes": tot_changed,
            "checked_codes": tot_checked,
            "dirty_buckets": dirty_buckets,
            "changed_buckets": changed_buckets,
            "flip_pct": 100.0 * tot_changed / max(1, tot_checked),
            "by_bits": {f"b{b}": round(100.0 * ch / max(1, tot), 4) for b, (ch, tot) in by_bits.items() if tot > 0},
        }

    @torch.no_grad()
    def freeze_codes(self, *, drop_state: bool = False) -> int:
        cnt = 0
        for part in self.iter_trellis_parts():
            part.enable_deferred_dw(False)
            part.freeze_codes(drop_u_lat=drop_state)
            for bkt in part.buckets.values():
                if bkt.offload_state is not None:
                    bkt.offload_state.enabled = False
                    bkt.offload_state.zero_grad()
                    if drop_state:
                        bkt.offload_state = None
            cnt += 1
        return cnt

    @torch.no_grad()
    def collect_raw_overrides(self) -> dict[str, torch.Tensor]:
        """Collect all trainable continuous overrides (plus any grafted buffer routers) in exact HF shapes."""
        overrides: dict[str, torch.Tensor] = {}
        hf_map = self._hf_param_map()
        param_dict = dict(self.named_parameters())
        buf_dict = dict(self.named_buffers())
        for local_name, hf_name in hf_map.items():
            p = param_dict.get(local_name)
            if p is None or not p.requires_grad:
                continue
            t = p.detach().cpu().contiguous()
            if hf_name.endswith((".attn_sconv.weight", ".mlp_sconv.weight")) and t.ndim == 2:
                t = t.unsqueeze(1).contiguous()
            overrides[hf_name] = t
        for lidx in sorted(getattr(self, "_grafted_router_layers", ())):
            local_k = f"layers.{int(lidx)}.gate_weight"
            hf_k = f"layers.{int(lidx)}.mlp.gate.weight"
            if hf_k not in overrides:
                b = buf_dict.get(local_k)
                if b is not None:
                    overrides[hf_k] = b.detach().cpu().contiguous()
        if self.cross_pass_queries is not None and self.cross_pass_queries.requires_grad:
            overrides[f"__loop_slice__:middle_cycle_cross_pass_queries:{self.loop_slice[0]}:{self.loop_slice[1]}"] = (
                self.cross_pass_queries.detach().cpu().contiguous()
            )
        if self.cross_pass_kv_queries is not None and self.cross_pass_kv_queries.requires_grad:
            overrides[f"__loop_slice__:middle_cycle_cross_pass_kv_queries:{self.loop_slice[0]}:{self.loop_slice[1]}"] = (
                self.cross_pass_kv_queries.detach().cpu().contiguous()
            )
        return overrides

    @torch.no_grad()
    def export_box12(
        self,
        output_dir: Path,
        *,
        dense_output_name: str = "dense.fit-attn-b5c-out-b5c-healed.safetensors",
        pp_group: Any = None,
        is_dp_rank0: bool = True,
    ) -> list[Path]:
        """Export exact 168-file Box 12 cut + SHA256SUMS cleanly across PP=1 or PP=2 (zero HBM bloat!)."""
        assert self.table_bank is not None
        out_dir = Path(output_dir)
        stage_dir = out_dir.parent / f".staging-{out_dir.name}"
        written: list[Path] = []

        if is_dp_rank0 and self.is_first:
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)
        if pp_group is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size(pp_group) > 1:
            dist.barrier(group=pp_group)

        if is_dp_rank0:
            # Each PP stage writes its own owned 12 layers' Box 12 expert files directly into `stage_dir`.
            for part in self.iter_trellis_parts():
                written.extend(part.export_to_dir(stage_dir, self.table_bank, ep_group=None, write=True))

        local_ov = self.collect_raw_overrides() if is_dp_rank0 else {}
        if pp_group is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size(pp_group) > 1:
            gathered_ov: list[dict[str, torch.Tensor]] = [None] * dist.get_world_size(pp_group)  # type: ignore[list-item]
            dist.all_gather_object(gathered_ov, local_ov, group=pp_group)
            gathered_paths: list[list[Path]] = [None] * dist.get_world_size(pp_group)  # type: ignore[list-item]
            dist.all_gather_object(gathered_paths, written, group=pp_group)
        else:
            gathered_ov = [local_ov]
            gathered_paths = [written]

        if not (is_dp_rank0 and self.is_first):
            if pp_group is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size(pp_group) > 1:
                dist.barrier(group=pp_group)
            return []

        all_written: list[Path] = [p for lst in gathered_paths for p in lst]
        # 1. Tables (stage 0 writes 4 global tables).
        self.table_bank.save_tables(stage_dir)
        for b in self.table_bank.bits_tuple:
            all_written.append(stage_dir / f"trellis-table-{b}bit.safetensors")

        # 2. Merge continuous `.raw` overrides + stitch `middle_cycle_cross_pass_*` slices across PP stages.
        merged_raw: dict[str, torch.Tensor] = {}
        loop_pieces: dict[str, list[tuple[int, int, torch.Tensor]]] = {}
        for ov in gathered_ov:
            for k, v in ov.items():
                if k.startswith("__loop_slice__:"):
                    _, base_k, lo_s, hi_s = k.split(":")
                    loop_pieces.setdefault(base_k, []).append((int(lo_s), int(hi_s), v))
                else:
                    merged_raw[k] = v
        for base_k, pieces in loop_pieces.items():
            pieces.sort(key=lambda x: x[0])
            merged_raw[base_k] = torch.cat([p[2] for p in pieces], dim=0).contiguous()

        # 3. Write dense safetensors preserving all quantized dense weights + updated `.raw`.
        packed: dict[str, torch.Tensor] = {}
        meta: dict[str, str] = {}
        if self.dense_file is not None:
            if not self.dense_file.exists():
                raise FileNotFoundError(
                    f"Cannot export Box 12 dense weights: source dense_file vanished ({self.dense_file})"
                )
            with safe_open(self.dense_file, framework="pt", device="cpu") as sf:
                meta = dict(sf.metadata() or {})
            packed = load_file(self.dense_file)
        # Preserve frozen trellis-coded dense tensors (e.g. trellis5 unembed) if tables moved.
        for k in list(packed.keys()):
            if not k.endswith(".start_state"):
                continue
            tname = k[: -len(".start_state")]
            if f"{tname}.table" in packed:
                continue
            exp_h = meta.get(f"{tname}.table_sha256", "")
            bits = sum(pk.startswith(f"{tname}.plane.") for pk in packed)
            if exp_h and bits in self.table_bank.bits_tuple and self.table_bank.table_hash(bits) != exp_h:
                assert self.table_dir is not None
                orig_tbl = load_file(self.table_dir / f"trellis-table-{bits}bit.safetensors")["table"].contiguous()
                assert sha256_table(orig_tbl) == exp_h
                packed[f"{tname}.table"] = orig_tbl
        for hf_name, tensor in merged_raw.items():
            packed[f"{hf_name}.raw"] = tensor
            meta[f"{hf_name}.grid"] = "healed_raw"
        if self.kv_quant_cfg is not None and self.kv_quant_cfg.enabled and self.kv_quant_signs_all is not None:
            packed["turboquant_kv.signs"] = self.kv_quant_signs_all.detach().cpu().contiguous()
            if self.kv_quant_qjl_s is not None:
                packed["turboquant_kv.qjl_s"] = self.kv_quant_qjl_s.detach().cpu().contiguous()
            meta["turboquant_kv.k_bits"] = str(self.kv_quant_cfg.k_bits)
            meta["turboquant_kv.v_bits"] = str(self.kv_quant_cfg.v_bits)
            meta["turboquant_kv.all_visits"] = "1" if self.kv_quant_cfg.all_visits else "0"
            meta["turboquant_kv.prefix_keep"] = str(self.kv_quant_cfg.prefix_keep)
            meta["turboquant_kv.k_qjl_m"] = str(self.kv_quant_cfg.k_qjl_m)
        dst = stage_dir / dense_output_name
        partial = dst.with_suffix(".partial")
        save_file(packed, partial, metadata=meta)
        partial.rename(dst)
        all_written.append(dst)

        # 4. Write atomic SHA256SUMS inside `stage_dir`, then transactionally publish `stage_dir -> out_dir`!
        lines = []
        for path in sorted(set(all_written), key=lambda x: x.name):
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for blk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(blk)
            lines.append(f"{h.hexdigest()}  {path.name}")
        sums = stage_dir / "SHA256SUMS"
        sums_p = sums.with_name("SHA256SUMS.partial")
        sums_p.write_text("\n".join(lines) + "\n")
        sums_p.rename(sums)

        if out_dir.exists():
            old_tmp = out_dir.parent / f".old-{out_dir.name}"
            if old_tmp.exists():
                shutil.rmtree(old_tmp)
            out_dir.rename(old_tmp)
            stage_dir.rename(out_dir)
            shutil.rmtree(old_tmp, ignore_errors=True)
        else:
            stage_dir.rename(out_dir)

        if pp_group is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size(pp_group) > 1:
            dist.barrier(group=pp_group)
        return [out_dir / p.name for p in sorted(set(all_written), key=lambda x: x.name)]


class StageEMA:
    """Continuous-parameter EMA for Phase 3 (excludes discrete `u_lat` / offload anchors)."""

    def __init__(self, stage: StandaloneInklingStage, decay: float = 0.99) -> None:
        self._stage = stage
        self.decay = float(decay)
        self.steps = 0
        self.params: list[nn.Parameter] = []
        self.shadows: list[torch.Tensor] = []
        for name, p in stage.named_parameters():
            if not p.requires_grad or name.endswith((".u_lat", "._offload_grad_anchor")):
                continue
            self.params.append(p)
            self.shadows.append(p.detach().float().clone())

    @torch.no_grad()
    def update(self) -> None:
        self.steps += 1
        d = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        for p, s in zip(self.params, self.shadows):
            s.mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @contextmanager
    def apply_shadow(self):
        backups = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for p, s in zip(self.params, self.shadows):
                p.copy_(s.to(p.dtype))
            self._stage.clear_step_weight_cache()
        try:
            yield
        finally:
            with torch.no_grad():
                for p, b in zip(self.params, backups):
                    p.copy_(b)
                self._stage.clear_step_weight_cache()

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "steps": self.steps, "shadows": [s.cpu() for s in self.shadows]}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.decay = float(sd["decay"])
        self.steps = int(sd["steps"])
        for s, saved in zip(self.shadows, sd["shadows"]):
            s.copy_(saved.to(s.device, s.dtype))

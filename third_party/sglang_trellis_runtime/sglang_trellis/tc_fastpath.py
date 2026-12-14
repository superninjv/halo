# SPDX-License-Identifier: Apache-2.0
"""Graph-resident Box-12 batched CUDA path; the engine owns small-B dispatch.

Packed experts run the native fused Wave32 path, never an expanded bank.
BF16 caches are lossless relative to BF16 unpack, *not* bit-identical to
Wave32 FP32 subtotal arithmetic. FP8 E4M3FN weights use exact power-of-two
**gain**, not exact representation (~2.86% codebook relative L2). Explicit
fp8_cache is for validation; auto_tier requires opt-in quality acceptance.
"""

from __future__ import annotations

import os
from typing import Any, Literal

import torch

from . import native_plan
from ._tc_kernels import BM, combine_experts, grouped, plan_routes, project
from .auto_tier import (
    EXPERTS,
    FP8_ARCHES,
    HIDDEN,
    INTER,
    LAYERS,
    LOOP,
    QRG_ROWS,
    UNEMBED_ROW_CHUNK,
    cache_bytes,
    scratch_bytes,
)
from .kv_cache import Box12KVCache

TRELLIS_FP8_GAIN = 64.0
TRELLIS_FP8_INV_GAIN = 1.0 / TRELLIS_FP8_GAIN
WeightMode = Literal["packed", "packed_mma", "fp8_cache", "bf16_loop", "auto_tier"]


def _sliding_splits(B: int, sm_count: int, part_bs_cap: int, *, is_int8: bool = False) -> int:
    """Choose sliding-window split count for TC batches (B >= 16).

    SM120 microbenchmarks showed INT8 sliding wins at splits=4 across S=16..128
    (8.91 ms @ S128, 4.57 ms @ S64), whereas BF16 sliding wins at splits=1 fused
    once B * 8 >= 2 * sm_count.
    """
    cap = max(1, int(part_bs_cap) // max(1, B))
    override = os.environ.get("SGLANG_TRELLIS_SLIDING_SPLITS")
    if override:
        val = int(override)
        if val < 1:
            raise ValueError(f"SGLANG_TRELLIS_SLIDING_SPLITS must be >= 1, got {val}")
        return min(val, cap)
    if is_int8:
        return 1 if B >= 128 else min(4, cap)
    base_ctas = max(1, B) * 8
    sms = max(1, int(sm_count))
    if base_ctas >= 2 * sms:
        return 1
    if base_ctas >= sms:
        return min(2, cap)
    return min(4, cap)


class TCFastPath:
    """Persistent weights by physical layer; all mutable scratch is stream-ordered."""

    def __init__(self, engine: Any, *, weight_mode: WeightMode = "packed") -> None:
        from .native_backend import enforce_vram_budget

        self.eng = engine
        self.cfg = cfg = engine.cfg
        self.w = engine.w
        self.lib = engine.lib
        self.device = engine.device
        self.arch = engine.dev_info.arch_tag
        if torch.version.hip is not None or not engine.dev_info.is_nvidia or not engine.dev_info.supports_bf16:
            raise ValueError("TCFastPath requires NVIDIA SM80+")
        if (cfg.hidden_size, cfg.expert_intermediate_size, cfg.experts, cfg.experts_per_token,
                cfg.num_layers) != (HIDDEN, INTER, EXPERTS, 8, LAYERS):
            raise ValueError("Unexpected Box-12 TC dimensions")
        self.weight_mode = weight_mode
        plan = getattr(engine, "tier_plan", None)
        if weight_mode == "auto_tier":
            if plan is None or plan.max_batch != engine.ws.max_batch:
                raise ValueError("auto_tier requires a matching tier_plan")
            if plan.cache_dtype == "fp8" and getattr(plan, "fp8_validated", False) is not True:
                raise ValueError("Automatic FP8 requires explicit 64K parity validation")
            if getattr(plan, "arch", "") not in ("", self.arch):
                raise ValueError("tier_plan device mismatch")
            dtype, layers = plan.cache_dtype, tuple(plan.cached_layers)
            dense, head = plan.cache_dense, plan.cache_unembed
        elif weight_mode == "fp8_cache":
            dtype, layers, dense, head = "fp8", tuple(range(LAYERS)), True, True
        elif weight_mode == "bf16_loop":
            dtype, layers, dense, head = "bf16", LOOP, True, True
        elif weight_mode == "packed_mma":
            # ONE fused native-quant C++ pass: 0 GB expert expansion, 0 GB dense/unembed expansion.
            dtype, layers, dense, head = "bf16", (), False, False
        elif weight_mode == "packed":
            dtype, layers, dense, head = "bf16", (), False, False
        else:
            raise ValueError(f"Unsupported weight_mode={weight_mode!r}")
        if dtype not in ("fp8", "bf16") or len(set(layers)) != len(layers) or not set(layers) <= set(range(LAYERS)):
            raise ValueError("Invalid cache dtype or physical layers")
        if dtype == "fp8" and self.arch not in FP8_ARCHES:
            raise ValueError(f"Native FP8 MMA unsupported on {self.arch}; use bf16_loop or auto_tier")
        self.cache_dtype, self.cached_layers = dtype, layers
        self.cache_dense, self.cache_unembed = dense, head
        self.cache_vram_bytes = cache_bytes(dtype, len(layers), dense, head, self.w.unembed.rows)
        self.scratch_bytes = 0 if weight_mode == "packed_mma" else scratch_bytes(dense, head)
        self.peak_vram_bytes = self.cache_vram_bytes + (EXPERTS * 4 if layers else 0)
        if weight_mode == "auto_tier" and getattr(plan, "tc_peak_bytes", self.peak_vram_bytes) != self.peak_vram_bytes:
            raise ValueError("tier_plan TC allocation does not match checkpoint dimensions")
        # Include all persistent scales, scratch and transient unpack IDs before
        # the first allocation. The stream owns the ID table until unpack ends.
        enforce_vram_budget(self.device, projected_bytes=self.peak_vram_bytes, label=f"TCFastPath({weight_mode})")
        self._b5c_scratch = torch.empty(self.scratch_bytes // 2, device=self.device, dtype=torch.bfloat16) if self.scratch_bytes else None
        self._experts = {}
        self.dense_bf16 = {}
        self.unembed_bf16 = None
        if dense:
            for i, lw in enumerate(self.w.layers):
                self.dense_bf16[i] = {
                    "qrg": self._qrg_weight(lw, persistent=True),
                    "wk_dv": self._unpack_dense(lw.wk_dv),
                    "wv_dv": self._unpack_dense(lw.wv_dv),
                    "wo_ud": self._unpack_dense(lw.wo_ud),
                }
        if head:
            self.unembed_bf16 = self._unpack_dense(self.w.unembed)
        if layers:
            ids = torch.arange(EXPERTS, dtype=torch.int32, device=self.device)
            for layer in layers:
                lw = self.w.layers[layer]
                self._experts[layer] = (
                    self._unpack_experts(lw.gu_metas, ids, 2 * INTER, HIDDEN),
                    self._unpack_experts(lw.dn_metas, ids, HIDDEN, INTER),
                )

    def dispatch_info(self) -> dict[str, Any]:
        """Static dispatch, including partial-cache coverage (not a replay counter)."""
        mma_tag = "packed_bf16" if self.weight_mode == "packed_mma" else (self.cache_dtype if self.cached_layers else None)
        return {"arch": self.arch, "weight_mode": self.weight_mode, "cached_layers": self.cached_layers,
                    "mma": mma_tag, "bm": BM,
                    "packed_mma": self.weight_mode == "packed_mma",
                    "fused_native_pass": self.weight_mode == "packed_mma",
                    "fp8_mma": self.cache_dtype == "fp8" and bool(self.cached_layers),
                    "packed_layers": LAYERS - len(self.cached_layers), "cache_dense": self.cache_dense,
                    "cache_unembed": self.cache_unembed, "cache_vram_bytes": self.cache_vram_bytes,
                    "scratch_bytes": self.scratch_bytes, "peak_vram_bytes": self.peak_vram_bytes}

    def _unpack_experts(self, metas, ids, rows, cols):
        fp8 = self.cache_dtype == "fp8"
        dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
        weight = torch.empty((EXPERTS, rows, cols), dtype=dtype, device=self.device)
        scales = torch.empty(EXPERTS, dtype=torch.float32, device=self.device) if fp8 else None
        rc = self.lib.box12_trellis_unpack_active_launch(
            metas.data_ptr(), ids.data_ptr(), *self.eng._tbl_ptrs, weight.data_ptr(),
            scales.data_ptr() if fp8 else 0, EXPERTS, rows, cols, int(fp8), self.eng._stream(),
        )
        if rc:
            raise RuntimeError(f"Trellis expert cache unpack failed rc={rc}")
        return weight, scales

    def _unpack_dense(self, proj, out=None, start=0):
        if out is None:
            out = torch.empty((proj.rows, proj.cols), dtype=torch.bfloat16, device=self.device)
        rc = self.lib.box12_b5c_unpack_bf16_launch(
            proj.words_ptr, proj.scales_ptr, out.data_ptr(), start, out.shape[0], proj.cols, self.eng._stream(),
        )
        if rc:
            raise RuntimeError(f"b5c unpack failed rc={rc}")
        return out

    def _qrg_weight(self, lw, *, persistent=False):
        # Concatenate into the final allocation, not a temporary duplicate.
        rows = (lw.wq_du.rows, lw.wr_du.rows, lw.gate_attn.rows)
        w = (torch.empty((QRG_ROWS, HIDDEN), dtype=torch.bfloat16, device=self.device)
             if persistent else self._b5c_scratch.view(QRG_ROWS, HIDDEN))
        for proj, out in zip((lw.wq_du, lw.wr_du, lw.gate_attn), w.split(rows)):
            self._unpack_dense(proj, out)
        return w

    def _b5c_mm(self, x_bf16, proj, out_bf16, *, cached_w=None):
        if cached_w is None:
            view = self._b5c_scratch[:proj.rows * proj.cols].view(proj.rows, proj.cols)
            cached_w = self._unpack_dense(proj, view)
        torch.mm(x_bf16, cached_w.T, out=out_bf16)

    def _b5c_unembed(self, x_bf16, out_logits_f32, softcap):
        if self.unembed_bf16 is not None:
            project(x_bf16, self.unembed_bf16, out_logits_f32, cap=softcap)
            return
        proj = self.w.unembed
        for start in range(0, proj.rows, UNEMBED_ROW_CHUNK):
            rows = min(UNEMBED_ROW_CHUNK, proj.rows - start)
            view = self._b5c_scratch[:rows * proj.cols].view(rows, proj.cols)
            self._unpack_dense(proj, view, start)
            project(x_bf16, view, out_logits_f32[:, start:start + rows], cap=softcap)

    def _run_moe_tc(self, layer_idx: int, lw: Any, x_bf16: torch.Tensor, B: int, ws: Any) -> None:
        cached = self._experts.get(layer_idx)
        if cached is None:
            if self.weight_mode == "packed_mma":
                rc = self.lib.box12_trellis_moe_mma_launch(
                    lw.gu_metas.data_ptr(), lw.dn_metas.data_ptr(), ws.exp_ids.data_ptr(),
                    ws.route_w.data_ptr(), x_bf16.data_ptr(), *self.eng._tbl_ptrs,
                    ws.dedup_plan.data_ptr(), ws.act_bf16.data_ptr(),
                    ws.part_dn.data_ptr(), ws.exp_out.data_ptr(), B, 0, self.eng._stream(),
                )
                if rc:
                    raise RuntimeError(f"Native packed MMA MoE L{layer_idx} failed rc={rc}")
                return
            # Keep the C ABI and Split-K policy identical to the native visit.
            rc = self.lib.box12_trellis_moe_dedup_full_launch(
                lw.gu_metas.data_ptr(), lw.dn_metas.data_ptr(), ws.exp_ids.data_ptr(),
                ws.route_w.data_ptr(), x_bf16.data_ptr(), *self.eng._tbl_ptrs,
                ws.dedup_plan.data_ptr(), ws.part_gu.data_ptr(), ws.act_bf16.data_ptr(),
                ws.part_dn.data_ptr(), ws.exp_out.data_ptr(), B, self.eng.sk_gu_b1,
                self.eng.sk_dn_b1, self.eng._stream(),
            )
            if rc:
                raise RuntimeError(f"Native packed MoE L{layer_idx} failed rc={rc}")
            return
        gu, dn = cached
        cfg = self.cfg
        topk = cfg.experts_per_token
        m = B * topk
        plan = plan_routes(ws.exp_ids[:B], ws.dedup_plan, cfg.experts)
        act, down = ws.act_bf16[:m], ws.part_dn[0, :m]
        grouped(x_bf16, *gu, plan, act, ws.part_gu, gate_up=True, topk=topk,
                gate_cap=cfg.gate_cap, up_cap=cfg.up_cap)
        grouped(act, *dn, plan, down, ws.part_gu, gate_up=False, topk=topk,
                gate_cap=cfg.gate_cap, up_cap=cfg.up_cap)
        combine_experts(down, plan.inv_perm, ws.route_w[:B], out=ws.exp_out[:B])

    @torch.no_grad()
    def run_48_visits(
        self,
        B: int,
        cache: Box12KVCache,
        ws: Any,
        *,
        passes: int = 3,
        return_all_logits: bool = False,
        tq_n_splits: int = 8,
        skip_logits: bool = False,
        dspark_taps: torch.Tensor | None = None,
        capture_dict: dict[tuple[int, str], torch.Tensor] | None = None,
        prepared_plan: native_plan.Box12CachePlan | None = None,
    ) -> None:
        """Execute full 48-visit Inkling-2-Mini forward using Tensor-Core GEMMs + native glue/attention."""
        if not 1 <= B <= min(ws.max_batch, 128) or not 1 <= tq_n_splits <= ws.max_splits or B * tq_n_splits > ws.part_bs_cap:
            raise ValueError("Invalid TC batch or attention split capacity")
        if self.weight_mode == "packed_mma":
            cplan = native_plan.resolve_cache_plan(cache, prepared_plan, capture_dict, B)
            taps_ptr = int(dspark_taps.data_ptr()) if dspark_taps is not None else 0
            taps_stride = int(dspark_taps.stride(0)) if dspark_taps is not None else 0
            self.eng.plan.sk_gu_b1 = self.eng.sk_gu_b1
            self.eng.plan.sk_dn_b1 = self.eng.sk_dn_b1
            self.eng.plan.sk_b5c_b1 = self.eng.sk_b5c_b1
            rc = self.lib.box12_forward_48_visits_mma_launch(
                self.eng.plan, cplan, ws.plan, B, passes,
                -1 if skip_logits else int(return_all_logits),
                tq_n_splits, taps_ptr, taps_stride, self.eng._stream(),
            )
            if rc != 0:
                raise RuntimeError(f"48-visit packed_mma launch failed rc={rc}")
            return
        cfg = self.cfg
        lib = self.lib
        sp = self.eng._stream()
        H = cfg.hidden_size
        eps = float(cfg.rms_norm_epsilon)
        stride_elems = B * H
        multi_stream = cache.num_streams > 1
        page_table_stride = cache.max_pages if multi_stream else 0
        pk_stride = 8 * 1024 if multi_stream else 0

        cplan = native_plan.resolve_cache_plan(cache, prepared_plan, capture_dict, B)
        slots = cplan.slot_indices or 0
        pos_ptr = int(ws.pos_i32.data_ptr())
        seq_len_ptr = int(ws.seq_len_i32.data_ptr())

        norm_flat = ws.normed_bf16.view(-1)
        norm_ptr = int(ws.normed_bf16.data_ptr())
        dm_ptr = int(ws.dm_f32.data_ptr())
        msgs_ptr = int(ws.msgs_f32.data_ptr())
        hidden_ptr = int(ws.hidden.data_ptr())
        res_ptr = int(ws.res_f32.data_ptr())
        b_bytes = stride_elems * 2

        def _tap(slot: int, src_ptr: int) -> None:
            if dspark_taps is None:
                return
            dst_ptr = int(dspark_taps.data_ptr()) + slot * H * 4
            rc = lib.box12_bf16_to_f32_tap_launch(src_ptr, dst_ptr, B, H, dspark_taps.stride(0), sp)
            if rc != 0:
                raise RuntimeError(f"bf16_to_f32_tap failed rc={rc}")

        def _mix(
            blk_list: list[torch.Tensor],
            count: int,
            extra_hidden_ptr: int,
            last_res_ptr: int,
            query_ptr: int,
            Q: int,
            out_f32_ptr: int,
            out_bf16_ptr: int,
            nw0: int = 0,
            nw1: int = 0,
            nw2: int = 0,
        ) -> None:
            ptrs = [int(blk_list[i].data_ptr()) for i in range(count)]
            if extra_hidden_ptr:
                ptrs.append(extra_hidden_ptr)
            n_src = len(ptrs)
            ptrs.extend([0] * (8 - n_src))
            rc = lib.box12_depth_mix_launch(
                ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5], ptrs[6], ptrs[7],
                n_src, last_res_ptr, query_ptr, Q, nw0, nw1, nw2,
                out_f32_ptr, out_bf16_ptr, B, H, eps, sp,
            )
            if rc != 0:
                raise RuntimeError(f"depth_mix failed rc={rc}")

        nblocks = 0

        def _visit(layer_idx: int, visit_idx: int, messages: bool) -> None:
            nonlocal nblocks
            lw = self.w.layers[layer_idx]
            vc = cplan.visits[visit_idx]
            sl = lw.is_sliding
            tq = (not sl) and bool(vc.is_tq)
            cached_d = self.dense_bf16.get(layer_idx)

            def _gate(ctrl_idx: int, src_slot: int, norm_w_ptr: int, dst_ptr: int) -> None:
                tag = ("attn", "k", "v", "mlp")[ctrl_idx]
                c_dn, c_fg, c_gg = lw.controllers[tag]
                x_ptr = dm_ptr + src_slot * stride_elems * 4
                m_ptr = msgs_ptr + ctrl_idx * stride_elems * 4
                # Lift the [B, 4608] @ [4608, 64] controller down-projection onto cuBLAS BF16 Tensor Cores.
                if c_dn.ndim == 2 and c_dn.shape == (ws.mg_lr.shape[1], 2 * H) and c_dn.dtype == ws.mg_cat.dtype:
                    rc = lib.box12_mg_norm_cat_launch(x_ptr, m_ptr, int(ws.mg_cat.data_ptr()), B, H, eps, sp)
                    if rc != 0:
                        raise RuntimeError(f"mg_norm_cat failed rc={rc}")
                    torch.mm(ws.mg_cat[:B], c_dn.T, out=ws.mg_lr[:B])
                    rc = lib.box12_mg_apply_norm_launch(
                        int(ws.mg_lr.data_ptr()), int(c_fg.data_ptr()), int(c_gg.data_ptr()),
                        x_ptr, m_ptr, int(ws.mg_out.data_ptr()), norm_w_ptr, dst_ptr, B, H, eps, sp,
                    )
                    if rc != 0:
                        raise RuntimeError(f"mg_apply_norm failed rc={rc}")
                else:
                    rc = lib.box12_message_gate_launch(
                        x_ptr, m_ptr, int(c_dn.data_ptr()), int(c_fg.data_ptr()), int(c_gg.data_ptr()),
                        int(ws.mg_cat.data_ptr()), int(ws.mg_lr.data_ptr()), int(ws.mg_out.data_ptr()),
                        norm_w_ptr, dst_ptr, B, H, eps, sp,
                    )
                    if rc != 0:
                        raise RuntimeError(f"message_gate failed rc={rc}")

            if layer_idx == 0:
                rc = lib.box12_rmsnorm_launch(hidden_ptr, 0, int(lw.attn_norm.data_ptr()), norm_ptr, B, H, eps, sp)
                if rc != 0:
                    raise RuntimeError(f"rmsnorm L0 failed rc={rc}")
            else:
                nw0 = int(lw.attn_norm.data_ptr()) if sl else int(lw.q_input_norm.data_ptr())
                nw1 = 0 if sl else int(lw.k_input_norm.data_ptr())
                nw2 = 0 if sl else int(lw.v_input_norm.data_ptr())
                q_ptr = int(self.w.attn_queries[layer_idx - 1].data_ptr())
                if messages:
                    _mix(ws.blocks, nblocks, hidden_ptr, 0, q_ptr, 1 if sl else 3, dm_ptr, 0)
                    nw_arr = (nw0, nw1, nw2)
                    for gi in range(3):
                        _gate(gi, 0 if sl else gi, nw_arr[0 if sl else gi], norm_ptr + gi * b_bytes)
                else:
                    _mix(ws.blocks, nblocks, hidden_ptr, 0, q_ptr, 1 if sl else 3, 0, norm_ptr, nw0, nw1, nw2)

            separate = messages or ((not sl) and layer_idx != 0)
            x_q = norm_flat[:stride_elems].view(B, H)
            x_k = norm_flat[stride_elems : 2 * stride_elems].view(B, H) if separate else x_q
            x_v = norm_flat[2 * stride_elems : 3 * stride_elems].view(B, H) if separate else x_q
            ki_ptr = norm_ptr + b_bytes if separate else norm_ptr
            vi_ptr = norm_ptr + 2 * b_bytes if separate else norm_ptr

            qrg = cached_d["qrg"] if cached_d is not None else self._qrg_weight(lw)
            project(x_q, qrg, ws.q_buf[:B], rel=ws.rel_buf[:B], gate=ws.gate_buf[:B])
            self._b5c_mm(x_k, lw.wk_dv, ws.k_buf[:B], cached_w=None if cached_d is None else cached_d["wk_dv"])
            self._b5c_mm(x_v, lw.wv_dv, ws.v_buf[:B], cached_w=None if cached_d is None else cached_d["wv_dv"])

            rc = lib.box12_q_rel_prep_launch(
                int(ws.q_buf.data_ptr()), int(lw.q_l2_clip_scale.data_ptr()),
                int(ws.rel_buf.data_ptr()), int(lw.rel_l2_clip_scale.data_ptr()),
                pos_ptr, B, float(cfg.query_key_clip), float(cfg.relative_clip),
                0 if sl else 1, float(cfg.log_scaling_floor), float(cfg.log_scaling_alpha), sp,
            )
            if rc != 0:
                raise RuntimeError(f"q_rel_prep failed rc={rc}")

            if sl:
                if vc.is_int8_sliding:
                    rc = lib.box12_sliding_kv_conv_prep_write_int8_ms_launch(
                        int(ws.k_buf.data_ptr()), int(ws.v_buf.data_ptr()),
                        int(lw.k_sconv_weight.data_ptr()), int(lw.v_sconv_weight.data_ptr()),
                        vc.conv_keys, vc.conv_values, vc.k_i8, vc.v_i8, vc.kv_scales,
                        pos_ptr, vc.cap_keys or 0, vc.cap_values or 0,
                        B, cache.ring_cap, float(cfg.query_key_clip), eps, cache.num_streams, slots, sp,
                    )
                else:
                    rc = lib.box12_sliding_kv_conv_prep_write_ms_launch(
                        int(ws.k_buf.data_ptr()), int(ws.v_buf.data_ptr()),
                        int(lw.k_sconv_weight.data_ptr()), int(lw.v_sconv_weight.data_ptr()),
                        vc.conv_keys, vc.conv_values, vc.k_bf16, vc.v_bf16,
                        pos_ptr, vc.cap_keys or 0, vc.cap_values or 0,
                        B, cache.ring_cap, float(cfg.query_key_clip), eps, cache.num_streams, slots, sp,
                    )
                if rc != 0:
                    raise RuntimeError(f"sliding_kv_conv_prep_write failed rc={rc}")
            else:
                rc = lib.box12_small_linear_bf16_launch(ki_ptr, int(lw.k_sconv_weight_proj.data_ptr()), int(ws.k_dyn.data_ptr()), B, 32, H, sp)
                if rc:
                    raise RuntimeError(f"box12_small_linear_bf16_launch failed rc={rc}")
                rc = lib.box12_small_linear_bf16_launch(vi_ptr, int(lw.v_sconv_weight_proj.data_ptr()), int(ws.v_dyn.data_ptr()), B, 32, H, sp)
                if rc:
                    raise RuntimeError(f"box12_small_linear_bf16_launch failed rc={rc}")
                rc = lib.box12_dynamic_conv4_ms_launch(
                    int(ws.k_buf.data_ptr()), int(ws.k_dyn.data_ptr()), int(lw.k_sconv_static_w.data_ptr()),
                    vc.conv_keys, int(ws.k_conv.data_ptr()), vc.cap_keys or 0, B, 1024, cache.num_streams, slots, sp,
                )
                if rc:
                    raise RuntimeError(f"box12_dynamic_conv4_ms_launch failed rc={rc}")
                rc = lib.box12_dynamic_conv4_ms_launch(
                    int(ws.v_buf.data_ptr()), int(ws.v_dyn.data_ptr()), int(lw.v_sconv_static_w.data_ptr()),
                    vc.conv_values, int(ws.v_conv.data_ptr()), vc.cap_values or 0, B, 1024, cache.num_streams, slots, sp,
                )
                if rc:
                    raise RuntimeError(f"box12_dynamic_conv4_ms_launch failed rc={rc}")
                kv_stride = (cache.max_seq_len * 1024) if (multi_stream and not tq) else 0
                rc = lib.box12_kv_prep_write_ms_launch(
                    int(ws.k_conv.data_ptr()), int(ws.v_conv.data_ptr()), vc.k_bf16 or 0, vc.v_bf16 or 0,
                    pos_ptr, B, 1 if tq else cache.max_seq_len, float(cfg.query_key_clip), eps, kv_stride, slots, sp,
                )
                if rc:
                    raise RuntimeError(f"box12_kv_prep_write_ms_launch failed rc={rc}")
                if tq:
                    rc = lib.box12_tq_store_paged_ms_launch(
                        int(ws.k_conv.data_ptr()), int(ws.v_conv.data_ptr()), pos_ptr,
                        cplan.page_table, int(self.w.tq_signs[layer_idx].data_ptr()),
                        vc.k_pages, vc.v_pages, vc.pk_k_rot, vc.pk_v_rot,
                        B, cache.page_size, page_table_stride, pk_stride, slots, sp,
                    )
                    if rc:
                        raise RuntimeError(f"box12_tq_store_paged_ms_launch failed rc={rc}")

            rc = lib.box12_rel_bias_proj_launch(int(ws.rel_buf.data_ptr()), int(lw.rel_logits_proj.data_ptr()), int(ws.bias_tbl.data_ptr()), B, sp)
            if rc:
                raise RuntimeError(f"box12_rel_bias_proj_launch failed rc={rc}")
            rc = lib.box12_small_linear_bf16_launch(norm_ptr, int(lw.attn_sink_proj.data_ptr()), int(ws.sinks.data_ptr()), B, cfg.query_heads, H, sp)
            if rc:
                raise RuntimeError(f"box12_small_linear_bf16_launch failed rc={rc}")

            if tq:
                rc = lib.box12_tq_paged_decode_ms_launch(
                    int(ws.q_buf.data_ptr()), vc.k_pages, vc.v_pages, cplan.page_table,
                    int(self.w.tq_signs[layer_idx].data_ptr()), vc.pk_k_rot, vc.pk_v_rot,
                    int(ws.bias_tbl.data_ptr()), int(ws.sinks.data_ptr()), int(ws.gate_buf.data_ptr()),
                    pos_ptr, seq_len_ptr,
                    int(ws.part_m.data_ptr()), int(ws.part_l.data_ptr()), int(ws.part_o.data_ptr()),
                    int(ws.gated_buf.data_ptr()), B, cache.page_size, tq_n_splits, page_table_stride, pk_stride, slots, sp,
                )
                if rc:
                    raise RuntimeError(f"box12_tq_paged_decode_ms_launch failed rc={rc}")
            else:
                cap = cache.ring_cap if sl else cache.max_seq_len
                if sl:
                    sl_splits = _sliding_splits(
                        B, getattr(self.eng, "sm_count", 0) or 188, ws.part_bs_cap,
                        is_int8=bool(vc.is_int8_sliding),
                    )
                else:
                    sl_splits = min(16, ws.part_bs_cap // max(1, B))
                if sl and vc.is_int8_sliding:
                    rc = lib.box12_sliding_attn_int8_ms_launch(
                        int(ws.q_buf.data_ptr()), vc.k_i8, vc.v_i8, vc.kv_scales,
                        int(ws.bias_tbl.data_ptr()), int(ws.sinks.data_ptr()), int(ws.gate_buf.data_ptr()),
                        pos_ptr, int(ws.part_m.data_ptr()), int(ws.part_l.data_ptr()), int(ws.part_o.data_ptr()),
                        int(ws.gated_buf.data_ptr()), B, cap,
                        cfg.sliding_window, max(1, sl_splits),
                        (cap * 1024) if multi_stream else 0, slots, sp,
                    )
                else:
                    rc = lib.box12_sliding_attn_ms_launch(
                        int(ws.q_buf.data_ptr()), vc.k_bf16, vc.v_bf16,
                        int(ws.bias_tbl.data_ptr()), int(ws.sinks.data_ptr()), int(ws.gate_buf.data_ptr()),
                        pos_ptr, int(ws.part_m.data_ptr()), int(ws.part_l.data_ptr()), int(ws.part_o.data_ptr()),
                        int(ws.gated_buf.data_ptr()), B, cap,
                        cfg.sliding_window if sl else cache.max_seq_len, max(1, sl_splits),
                        (cap * 1024) if multi_stream else 0, slots, sp,
                    )
                if rc:
                    raise RuntimeError(f"box12_sliding_attn_ms_launch failed rc={rc}")

            # Tensor-Core cuBLASLt Wo projection
            self._b5c_mm(ws.gated_buf[:B], lw.wo_ud, ws.att_out[:B], cached_w=None if cached_d is None else cached_d["wo_ud"])

            save_ptr = 0
            if cfg.is_block_boundary(layer_idx):
                save_ptr = int(ws.blocks[nblocks].data_ptr())
                nblocks += 1
            rc = lib.box12_short_conv4_fused_res_ms_launch(
                int(ws.att_out.data_ptr()), int(lw.attn_sconv.data_ptr()), vc.conv_attn_out,
                hidden_ptr, res_ptr, save_ptr, vc.cap_attn_out or 0,
                B, H, 2 if save_ptr else 1, cache.num_streams, slots, sp,
            )
            if rc:
                raise RuntimeError(f"box12_short_conv4_fused_res_ms_launch failed rc={rc}")

            mlp_q_ptr = int(self.w.mlp_queries[layer_idx].data_ptr())
            if messages:
                _mix(ws.blocks, nblocks, 0, res_ptr, mlp_q_ptr, 1, dm_ptr, 0)
                _gate(3, 0, int(lw.mlp_norm.data_ptr()), norm_ptr)
            else:
                _mix(ws.blocks, nblocks, 0, res_ptr, mlp_q_ptr, 1, 0, norm_ptr, int(lw.mlp_norm.data_ptr()))

            rc = lib.box12_router_topk8_launch(
                norm_ptr, int(lw.router_weight.data_ptr()), int(lw.router_bias.data_ptr()),
                int(ws.router_scores.data_ptr()), int(ws.router_keys.data_ptr()),
                int(ws.exp_ids.data_ptr()), int(ws.route_w.data_ptr()), B, H, float(cfg.route_scale), sp,
            )
            if rc:
                raise RuntimeError(f"box12_router_topk8_launch failed rc={rc}")

            # Tensor-Core MoE (Triton grouped_gemm + interleaved SwiGLU + combine)
            self._run_moe_tc(layer_idx, lw, norm_flat[:stride_elems].view(B, H), B, ws)

            rc = lib.box12_short_conv4_fused_res_ms_launch(
                int(ws.exp_out.data_ptr()), int(lw.mlp_sconv.data_ptr()), vc.conv_exp_out,
                hidden_ptr, res_ptr, 0, vc.cap_exp_out or 0, B, H, 3, cache.num_streams, slots, sp,
            )
            if rc:
                raise RuntimeError(f"box12_short_conv4_fused_res_ms_launch failed rc={rc}")

        # ---- 48-visit stem -> loop core -> coda -> unembed ----
        rc = lib.box12_rmsnorm_launch(int(ws.embed_in.data_ptr()), 0, int(self.w.embed_norm.data_ptr()), hidden_ptr, B, H, eps, sp)
        if rc:
            raise RuntimeError(f"box12_rmsnorm_launch failed rc={rc}")
        for i in range(cfg.loop_start):
            if i == 5:
                _tap(0, hidden_ptr)
            _visit(i, i, False)
        ws.pre_hidden[:B].copy_(ws.hidden[:B])
        pre = nblocks
        width = cfg.loop_end - cfg.loop_start
        prev = 0
        for p in range(passes):
            ws.hidden[:B].copy_(ws.pre_hidden[:B])
            nblocks = pre
            for i in range(cfg.loop_start, cfg.loop_end):
                v_idx = i + p * width
                if v_idx == 23:
                    _tap(1, hidden_ptr)
                if v_idx == 41:
                    _tap(2, hidden_ptr)
                if p:
                    _mix(ws.prev_blocks, prev, int(ws.prev_hidden.data_ptr()), 0,
                         int(self.w.cross_pass_queries_4[i - cfg.loop_start].data_ptr()), 4, msgs_ptr, 0)
                _visit(i, v_idx, p != 0)
            prev = nblocks - pre - 1
            for j in range(prev):
                ws.prev_blocks[j][:B].copy_(ws.blocks[pre + 1 + j][:B])
            ws.prev_hidden[:B].copy_(ws.hidden[:B])

        for i in range(cfg.loop_end, cfg.num_layers):
            _visit(i, i + (cfg.loop_passes - 1) * width, False)

        _mix(
            ws.blocks, nblocks, hidden_ptr, 0, int(self.w.output_query.data_ptr()), 1,
            0, int(ws.final_normed.data_ptr()), int(self.w.final_norm.data_ptr()),
        )
        _tap(3, int(ws.final_normed.data_ptr()))

        if skip_logits:
            return
        rows_out = B if return_all_logits else 1
        x_unembed = ws.final_normed[B - rows_out : B]
        self._b5c_unembed(x_unembed, ws.logits[:rows_out], float(cfg.final_logit_cap))

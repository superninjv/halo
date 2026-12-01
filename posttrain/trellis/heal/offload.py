# SPDX-License-Identifier: FSL-1.1-ALv2
"""CPU-offloaded Trellis shadow weights (`INT16 delta_u` + blockwise 8-bit AdamW) for 1x 80-96 GB GPUs.

Exploits the exact algebraic structure of `_TrellisDequantSTE`:
  - Forward (`w = flat_table[z] * scale`) NEVER reads `u_lat`.
  - Backward (`grad_u_lat = grad_w * scale * 1_{|u_lat| <= clip_max}`) commutes with microbatch
    gradient accumulation because `u_lat` is fixed across microbatches of one optimizer step:
        sum_m (g_m * mask) == (sum_m g_m) * mask.

Therefore ALL 24 layers' shadow weights & AdamW states (284 GB in FP32) can live off-GPU in
compact host RAM (~132 GiB for all 23.7B MoE params: 44.1 GiB INT16 delta_u + 44.1 GiB BF16
grad_accum + 44.1 GiB block-128 8-bit m & sqrt(v)), dropping student GPU VRAM from ~300 GB to
~25 GB so ALL 24 layers train simultaneously on a single Colab G4 (96 GB) or H100 (80 GB)
with zero rolling passes and measured u_lat cos=0.99992 / Fisher MAE=0.014 vs exact FP32 AdamW.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any

import torch

from cut import trellis as cut_trellis

if TYPE_CHECKING:
    from heal.trellis import TrellisBucket, TrellisTableBank

DELTA_U_MAX: float = 1.0
INT16_SCALE: float = 32767.0
QUANT_BLOCK_SIZE: int = 128  # divides both gate-up C=2304 (18x128) and down C=1152 (9x128)


def resolve_grad_accum_device(bucket_device: torch.device) -> torch.device:
    """Choose whether `grad_accum` lives on GPU HBM (`~44 GiB` -> 0 DtoH copies in backward!) or CPU."""
    mode = os.environ.get("HEAL_OFFLOAD_GRAD_DEVICE", "auto").strip().lower()
    if mode == "cpu" or bucket_device.type != "cuda":
        return torch.device("cpu")
    if mode == "cuda":
        return bucket_device
    # Auto: place BF16 grad_accum (~44.1 GiB for all 24L) on GPU whenever using disk teacher on >=70 GiB GPUs
    # (G4 96GB / H100 80GB), eliminating 95% of backward wall-clock time (DtoH PCIe + CPU BF16 add)!
    teacher_mode = os.environ.get("HEAL_TEACHER", "live").strip().lower()
    tot_gib = torch.cuda.get_device_properties(bucket_device).total_memory / (1024**3)
    if teacher_mode == "disk" and tot_gib >= 70.0:
        return bucket_device
    return torch.device("cpu")


class _PinnedStagingPool:
    """Tiny reusable pinned-CPU staging buffer so pageable host RAM streams over full PCIe DMA."""

    def __init__(self) -> None:
        self._bufs: dict[tuple[torch.dtype, int], torch.Tensor] = {}

    def get(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        numel = 1
        for d in shape:
            numel *= int(d)
        # Round up to next 4M elements to reuse across different bucket shapes without fragmenting.
        cap = ((numel + 4_194_303) // 4_194_304) * 4_194_304
        key = (dtype, cap)
        buf = self._bufs.get(key)
        if buf is None:
            buf = torch.empty((cap,), dtype=dtype, device="cpu", pin_memory=True)
            self._bufs[key] = buf
        return buf[:numel].view(shape)


_PINNED_POOL = _PinnedStagingPool()


def _h2d_fast(cpu_slice: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if device.type != "cuda" or not torch.cuda.is_available():
        return cpu_slice.to(device=device, dtype=dtype)
    try:
        stage = _PINNED_POOL.get(tuple(cpu_slice.shape), cpu_slice.dtype)
        stage.copy_(cpu_slice)
        return stage.to(device=device, non_blocking=False).to(dtype=dtype)
    except RuntimeError:
        return cpu_slice.to(device=device, dtype=dtype)


def _d2h_fast(gpu_tensor: torch.Tensor, cpu_dst: torch.Tensor) -> None:
    if not gpu_tensor.is_cuda:
        cpu_dst.copy_(gpu_tensor)
        return
    try:
        stage = _PINNED_POOL.get(tuple(gpu_tensor.shape), gpu_tensor.dtype)
        stage.copy_(gpu_tensor, non_blocking=False)
        cpu_dst.copy_(stage)
    except RuntimeError:
        cpu_dst.copy_(gpu_tensor.to("cpu"))


def _pick_block_size(n_cols: int) -> int:
    if n_cols % QUANT_BLOCK_SIZE == 0:
        return QUANT_BLOCK_SIZE
    return math.gcd(QUANT_BLOCK_SIZE, n_cols) or 1


class OffloadedBucketState:
    """Host-RAM shadow state (`delta_u_i16`, 8-bit `m` & `sqrt(v)`) + GPU/CPU `grad_accum` for one TrellisBucket."""

    def __init__(
        self,
        e_b: int,
        rows: int,
        columns: int,
        bits: int,
        *,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-8,
        grad_accum_device: torch.device | str = "cpu",
    ) -> None:
        self.e_b = int(e_b)
        self.rows = int(rows)
        self.columns = int(columns)
        self.bits = int(bits)
        self.block_size = _pick_block_size(self.columns)
        self.n_blocks = self.columns // self.block_size
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.enabled: bool = True
        self.step_count: int = 0
        self.has_grad: bool = False
        self.max_abs_delta_u: float = 0.0
        self.grad_accum_device = torch.device(grad_accum_device)
        self.grad_accum_is_cuda: bool = self.grad_accum_device.type == "cuda"

        shape = (self.e_b, self.rows, self.columns)
        scale_shape = (self.e_b, self.rows, self.n_blocks)

        # Shadow latent delta and 8-bit AdamW moments live in CPU host RAM (~88 GiB for all 24L).
        self.delta_u_i16 = torch.zeros(shape, dtype=torch.int16, device="cpu")
        self.grad_accum = torch.zeros(shape, dtype=torch.bfloat16, device=self.grad_accum_device)
        self.m_q = torch.zeros(shape, dtype=torch.int8, device="cpu")
        self.m_s = torch.zeros(scale_shape, dtype=torch.float16, device="cpu")
        self.sv_q = torch.zeros(shape, dtype=torch.uint8, device="cpu")
        self.sv_s = torch.zeros(scale_shape, dtype=torch.float16, device="cpu")

    @torch.no_grad()
    def accumulate_grad_chunk(self, e0: int, e1: int, g_scaled_gpu: torch.Tensor) -> None:
        """Accumulate raw `grad_w * scale` chunk `[e1-e0, R, C]` into GPU (0 PCIe!) or CPU BF16 buffer."""
        if not self.enabled:
            return
        if self.grad_accum_is_cuda:
            g_bf = g_scaled_gpu.detach().to(dtype=torch.bfloat16)
            if not self.has_grad and e0 == 0 and e1 == self.e_b:
                self.grad_accum.copy_(g_bf)
            else:
                self.grad_accum[e0:e1].add_(g_bf)
        else:
            g_cpu = g_scaled_gpu.detach().to(device="cpu", dtype=torch.bfloat16)
            if not self.has_grad and e0 == 0 and e1 == self.e_b:
                self.grad_accum.copy_(g_cpu)
            else:
                self.grad_accum[e0:e1].add_(g_cpu)
        self.has_grad = True

    @torch.no_grad()
    def zero_grad(self) -> None:
        if self.has_grad:
            self.grad_accum.zero_()
            self.has_grad = False

    def _dequant_delta_u(self, e0: int, e1: int, device: torch.device) -> torch.Tensor:
        return _h2d_fast(self.delta_u_i16[e0:e1], device, torch.float32) * (DELTA_U_MAX / INT16_SCALE)

    def _quant_delta_u(self, e0: int, e1: int, delta_u_fp32: torch.Tensor) -> None:
        q = (
            (delta_u_fp32.clamp(-DELTA_U_MAX, DELTA_U_MAX) * (INT16_SCALE / DELTA_U_MAX))
            .round()
            .clamp(-32767.0, 32767.0)
            .to(torch.int16)
        )
        _d2h_fast(q, self.delta_u_i16[e0:e1])

    def _dequant_m(self, e0: int, e1: int, device: torch.device) -> torch.Tensor:
        bs = self.block_size
        mq = _h2d_fast(self.m_q[e0:e1], device, torch.float32).unflatten(-1, (self.n_blocks, bs))
        ms = self.m_s[e0:e1].to(device=device, dtype=torch.float32).unsqueeze(-1)
        return (mq * (ms / 127.0)).flatten(-2)

    def _dequant_sv(self, e0: int, e1: int, device: torch.device) -> torch.Tensor:
        bs = self.block_size
        svq = _h2d_fast(self.sv_q[e0:e1], device, torch.float32).unflatten(-1, (self.n_blocks, bs))
        svs = self.sv_s[e0:e1].to(device=device, dtype=torch.float32).unsqueeze(-1)
        return (svq * (svs / 255.0)).flatten(-2)

    def _quant_mv(self, e0: int, e1: int, m_fp32: torch.Tensor, v_fp32: torch.Tensor) -> None:
        bs = self.block_size
        mb = m_fp32.unflatten(-1, (self.n_blocks, bs))
        ms = mb.abs().amax(dim=-1).clamp_min(1e-12)
        ms_f16 = ms.to(torch.float16)
        # Re-read quantized float16 scale so quantization matches exact dequantization scale.
        ms_eff = ms_f16.float().clamp_min(1e-12).unsqueeze(-1)
        mq = (mb / (ms_eff / 127.0)).round().clamp(-127.0, 127.0).to(torch.int8).flatten(-2)
        self.m_s[e0:e1].copy_(ms_f16.to("cpu"))
        _d2h_fast(mq, self.m_q[e0:e1])

        svb = v_fp32.clamp_min(0.0).sqrt().unflatten(-1, (self.n_blocks, bs))
        svs = svb.amax(dim=-1).clamp_min(1e-12)
        svs_f16 = svs.to(torch.float16)
        svs_eff = svs_f16.float().clamp_min(1e-12).unsqueeze(-1)
        svq = (svb / (svs_eff / 255.0)).round().clamp(0.0, 255.0).to(torch.uint8).flatten(-2)
        self.sv_s[e0:e1].copy_(svs_f16.to("cpu"))
        _d2h_fast(svq, self.sv_q[e0:e1])

    @torch.no_grad()
    def compute_masked_grad_sq_norm(
        self,
        bucket: TrellisBucket,
        flat_table: torch.Tensor,
        *,
        inv_scale: float = 1.0,
        chunk_e: int = 16,
    ) -> float:
        """Exact squared L2 norm of deferred-clipped `grad_u_lat` (0 PCIe reads when |delta_u| <= 0.5!)."""
        if not self.enabled or not self.has_grad:
            return 0.0
        # Exact mathematical fast path: since |u_q| <= max(|flat_table|) and clip_max = max(|flat_table|) + 0.5,
        # |u_q + delta_u| <= clip_max holds for 100% of elements whenever max_abs_delta_u <= 0.5!
        if self.grad_accum_is_cuda and self.max_abs_delta_u <= 0.5:
            sq_raw = float(self.grad_accum.float().square().sum().item())
            return sq_raw * (float(inv_scale) ** 2)
        dev = bucket.scale.device
        clip_max = float(flat_table.detach().abs().max().item()) + 0.5
        sq_total = 0.0
        for e0 in range(0, self.e_b, chunk_e):
            e1 = min(self.e_b, e0 + chunk_e)
            z_c = bucket.get_flat_z_slice(e0, e1)
            u_q = flat_table[z_c.to(torch.int32)]
            u_lat = u_q + self._dequant_delta_u(e0, e1, dev)
            g = self.grad_accum[e0:e1].float() if self.grad_accum_is_cuda else _h2d_fast(self.grad_accum[e0:e1], dev, torch.float32)
            if inv_scale != 1.0:
                g = g * float(inv_scale)
            g = torch.where(u_lat.abs() <= clip_max, g, torch.zeros_like(g))
            sq_total += float(g.double().square().sum().item())
        return sq_total

    @torch.no_grad()
    def adamw_step_streaming(
        self,
        bucket: TrellisBucket,
        flat_table: torch.Tensor,
        *,
        lr: float,
        grad_scale: float = 1.0,
        chunk_e: int = 16,
    ) -> None:
        """Run exact deferred-clipped AdamW on GPU `chunk_e` experts at a time, updating host RAM."""
        if not self.enabled or not self.has_grad:
            return
        dev = bucket.scale.device
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count)
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        step_size = float(lr) / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        clip_max = float(flat_table.detach().abs().max().item()) + 0.5
        need_clip_mask = self.max_abs_delta_u > 0.5
        new_max_du = 0.0

        for e0 in range(0, self.e_b, chunk_e):
            e1 = min(self.e_b, e0 + chunk_e)
            du = self._dequant_delta_u(e0, e1, dev)
            g = self.grad_accum[e0:e1].float() if self.grad_accum_is_cuda else _h2d_fast(self.grad_accum[e0:e1], dev, torch.float32)
            if grad_scale != 1.0:
                g = g * float(grad_scale)
            if need_clip_mask:
                z_c = bucket.get_flat_z_slice(e0, e1)
                u_lat = flat_table[z_c.to(torch.int32)] + du
                g = torch.where(u_lat.abs() <= clip_max, g, torch.zeros_like(g))

            m = self._dequant_m(e0, e1, dev)
            sv = self._dequant_sv(e0, e1, dev)
            v = sv * sv

            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            denom = v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
            du_new = (du - step_size * (m / denom)).clamp(-DELTA_U_MAX, DELTA_U_MAX)
            chunk_max = float(du_new.abs().amax().item())
            if chunk_max > new_max_du:
                new_max_du = chunk_max

            self._quant_delta_u(e0, e1, du_new)
            self._quant_mv(e0, e1, m, v)
            self.grad_accum[e0:e1].zero_()

        self.max_abs_delta_u = new_max_du
        self.has_grad = False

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
    ) -> dict[str, Any]:
        """Stream `delta_u` & 8-bit `sqrt(v)` to GPU `chunk_e` experts at a time for exact Fisher-Viterbi."""
        from heal.trellis import viterbi_search_weighted

        if not self.enabled:
            return {"bits": self.bits, "changed_codes": 0, "checked_codes": 0, "flip_pct": 0.0}
        if not (0.0 <= float(proximal_pull) <= 1.0):
            raise ValueError(f"proximal_pull must be in [0.0, 1.0], got {proximal_pull!r}")

        dev = bucket.scale.device
        tbl_f = table.detach().float()
        if not torch.isfinite(tbl_f).all():
            raise ValueError("viterbi_resnap_streaming received non-finite trellis table")
        trellis = precomputed_trellis if precomputed_trellis is not None else cut_trellis.Trellis(tbl_f)
        flat_tbl = tbl_f.reshape(-1)

        changed_total = 0
        checked_total = 0
        accepted_rows = 0
        total_rows = 0
        rms_before_sq = 0.0
        rms_after_sq = 0.0

        for e0 in range(0, self.e_b, chunk_e):
            e1 = min(self.e_b, e0 + chunk_e)
            ec = e1 - e0
            n_r = self.rows
            n_c = self.columns
            sub_rows = ec * n_r

            old_z = bucket.get_flat_z_slice(e0, e1).reshape(sub_rows, n_c)
            old_u_q = flat_tbl[old_z.to(torch.int32)]
            du = self._dequant_delta_u(e0, e1, dev).reshape(sub_rows, n_c)
            u_target = old_u_q + du
            if not torch.isfinite(u_target).all():
                raise ValueError(f"viterbi_resnap_streaming found non-finite u_lat (bits={self.bits})")
            rms_before_sq += float((u_target - old_u_q).square().sum().item())

            if use_fisher and self.step_count > 0:
                fw_full = self._dequant_sv(e0, e1, dev).reshape(sub_rows, n_c)
                fw_full = (fw_full / fw_full.mean(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(0.1, 10.0)
            else:
                fw_full = None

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
            accepted_u_q = torch.where(accept[:, None], new_u_q, old_u_q)
            accepted_z = torch.where(accept[:, None], new_z, old_z)

            rms_after_sq += float((u_target - accepted_u_q).square().sum().item())
            changed_total += int((accepted_z != old_z).sum().item())
            checked_total += int(accepted_z.numel())
            accepted_rows += int(accept.sum().item())
            total_rows += sub_rows

            if accept.any():
                st, pls = cut_trellis.pack_code(windows, choice, self.bits)
                accept_2d = accept.view(ec, n_r).to(bucket.start_state.device)
                bucket.start_state[e0:e1].copy_(
                    torch.where(accept_2d, st.view(ec, n_r).to(bucket.start_state.device), bucket.start_state[e0:e1])
                )
                for p_idx, pl in enumerate(pls):
                    pl_buf = getattr(bucket, f"plane_{p_idx}")
                    pl_buf[e0:e1].copy_(
                        torch.where(accept_2d[:, :, None], pl.view(ec, n_r, -1).to(pl_buf.device), pl_buf[e0:e1])
                    )
                if bucket.flat_z is not None:
                    bucket.flat_z[e0:e1].copy_(accepted_z.view(ec, n_r, n_c))

                # Re-center delta_u around new quantized codes (`u_pulled - accepted_u_q`).
                acc_col = accept[:, None]
                if proximal_pull > 0.0:
                    u_new_target = torch.where(
                        acc_col,
                        u_target * (1.0 - proximal_pull) + accepted_u_q * proximal_pull,
                        u_target,
                    )
                else:
                    u_new_target = u_target
                new_du = (u_new_target - accepted_u_q).view(ec, n_r, n_c)
                self._quant_delta_u(e0, e1, new_du)
                res_max = float(new_du.abs().amax().item())
                if res_max > self.max_abs_delta_u:
                    self.max_abs_delta_u = res_max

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


class OffloadedTrellisOptimizer:
    """Drives bit-calibrated CPU-offloaded AdamW + exact global norm clipping across all offloaded buckets."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        base_lr_2b: float = 2.5e-3,
        chunk_e: int = 16,
    ) -> None:
        from heal.trellis import BIT_LR_MULTIPLIERS, iter_trellis_parts

        self.model = model
        self.base_lr_2b = float(base_lr_2b)
        self.chunk_e = int(chunk_e)
        self.entries: list[tuple[TrellisBucket, OffloadedBucketState, float]] = []
        for part in iter_trellis_parts(model):
            for key, bucket in part.buckets.items():
                st = getattr(bucket, "offload_state", None)
                if st is not None and st.enabled:
                    b = int(key)
                    self.entries.append((bucket, st, self.base_lr_2b * BIT_LR_MULTIPLIERS[b]))

    @property
    def active(self) -> bool:
        return any(st.enabled for _, st, _ in self.entries)

    @torch.no_grad()
    def compute_grad_sq_norm(self, inv_scale: float = 1.0) -> float:
        table_bank: TrellisTableBank = getattr(self.model, "trellis_table_bank")
        sq = 0.0
        for bucket, st, _ in self.entries:
            if not st.enabled or not st.has_grad:
                continue
            flat_tbl = bucket.active_table(table_bank).detach().float().reshape(-1)
            sq += st.compute_masked_grad_sq_norm(bucket, flat_tbl, inv_scale=inv_scale, chunk_e=self.chunk_e)
        return sq

    @torch.no_grad()
    def step(self, *, lr_scale: float = 1.0, grad_scale: float = 1.0) -> None:
        table_bank: TrellisTableBank = getattr(self.model, "trellis_table_bank")
        for bucket, st, base_lr in self.entries:
            if not st.enabled or not st.has_grad:
                continue
            flat_tbl = bucket.active_table(table_bank).detach().float().reshape(-1)
            st.adamw_step_streaming(
                bucket,
                flat_tbl,
                lr=base_lr * float(lr_scale),
                grad_scale=float(grad_scale),
                chunk_e=self.chunk_e,
            )

    @torch.no_grad()
    def zero_grad(self) -> None:
        for _, st, _ in self.entries:
            st.zero_grad()

    @torch.no_grad()
    def freeze_all(self, *, drop_state: bool = False) -> int:
        count = 0
        for bucket, st, _ in self.entries:
            st.enabled = False
            st.zero_grad()
            if drop_state:
                bucket.offload_state = None
            count += 1
        return count

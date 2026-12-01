#!/usr/bin/env python
"""Fused document-isolated static and dynamic short convolutions: exact fp64 reference + gradcheck, Triton interpreter
parity against upstream/packed Inkling 2 modules, broadcast ``[1, T]`` masks, cross-document forward and backward NaN
isolation, exact BF16/FP32 static conv cast boundaries, ``C=0``/``T=0`` empty handling, input validation, family patch
wiring (no host sync on CUDA, ``seq_idx`` and Accelerate hook fallback), and offline Hopper/Blackwell compilation."""

import math
from contextlib import contextmanager

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from transformers.models.inkling2.modeling_inkling2 import (
    Inkling2DynamicShortConvolution,
    Inkling2ShortConvolution,
)
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

from halo.kernels import short_conv
from halo.kernels.short_conv import (
    _effective_static_conv_dtype,
    fused_dynamic_short_conv,
    fused_static_short_conv,
)
from halo.model_loading.parallel import whole_model
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import _dynamic_short_convolution_forward, _short_convolution_forward
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_INTERPRET = bool(triton.knobs.runtime.interpret)
_MARKER = "SHORT_CONV_INTERP_FAILURES:"
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


@contextmanager
def _interp_bf16_rtne_shim():
    """Triton 3.9's CPU interpreter truncates fp32->bf16 (RTZ) in ``cast_impl`` whereas PTX lowers ``val.to(tl.bfloat16)``
    to ``cvt.rn.bf16.f32`` (RTNE); bind exact IEEE RTNE for fp32<->bf16 in the CPU interpreter."""
    orig_cast = InterpreterBuilder.cast_impl

    def _rtne_cast(self, src, dst_type):
        src_el = src.dtype.scalar
        dst_el = dst_type.scalar
        if src_el == tl.float32 and dst_el == tl.bfloat16:
            t = torch.from_numpy(np.array(src.data, dtype=np.float32, copy=True)).to(torch.bfloat16)
            return TensorHandle(t.view(torch.uint16).numpy().copy(), dst_el)
        if src_el == tl.bfloat16 and dst_el == tl.float32:
            t = torch.from_numpy(np.array(src.data, dtype=np.uint16, copy=True)).view(torch.bfloat16).float()
            return TensorHandle(t.numpy().copy(), dst_el)
        return orig_cast(self, src, dst_type)

    InterpreterBuilder.cast_impl = _rtne_cast
    try:
        yield
    finally:
        InterpreterBuilder.cast_impl = orig_cast


@pytest.fixture(autouse=True)
def _shim_bf16_rtne_for_triton_interpreter():
    if not _INTERPRET:
        yield
        return
    with _interp_bf16_rtne_shim():
        yield


def _static_ref_fp64(x, weight, bias, position_ids, conv_mask):
    batch, seq_len, channels = x.shape
    k = weight.shape[1]
    xd, wd = x.double(), weight.double()
    pos = (
        torch.arange(seq_len, dtype=torch.int64).unsqueeze(0).expand(batch, -1)
        if position_ids is None
        else position_ids.to(torch.int64).expand(batch, -1)
    )
    if conv_mask is None:
        mask = torch.ones(batch, seq_len, dtype=torch.float64)
    else:
        m = conv_mask.squeeze(-1) if conv_mask.dim() == 3 and conv_mask.shape[-1] == 1 else conv_mask
        mask = (m != 0).double().expand(batch, -1)
    out = xd.clone()
    if bias is not None:
        out = out + bias.double()[None, None, :]
    for b in range(batch):
        for t in range(seq_len):
            for lag in range(k):
                src = t - lag
                if src >= 0 and pos[b, t].item() >= lag and mask[b, src].item() != 0.0:
                    out[b, t] = out[b, t] + xd[b, src] * wd[:, k - 1 - lag]
    return out / math.sqrt(k + 1)


def _dynamic_ref_fp64(x, dyn, static_w, position_ids, conv_mask):
    batch, seq_len, channels = x.shape
    num_heads, k = dyn.shape[2], dyn.shape[3]
    head_dim = channels // num_heads
    xd, dd, sd = x.double(), dyn.double(), static_w.double()
    pos = (
        torch.arange(seq_len, dtype=torch.int64).unsqueeze(0).expand(batch, -1)
        if position_ids is None
        else position_ids.to(torch.int64).expand(batch, -1)
    )
    if conv_mask is None:
        mask = torch.ones(batch, seq_len, dtype=torch.float64)
    else:
        m = conv_mask.squeeze(-1) if conv_mask.dim() == 3 and conv_mask.shape[-1] == 1 else conv_mask
        mask = (m != 0).double().expand(batch, -1)
    out = xd.clone()
    for b in range(batch):
        for t in range(seq_len):
            for lag in range(k):
                src = t - lag
                if src >= 0 and pos[b, t].item() >= lag and mask[b, src].item() != 0.0:
                    w = sd[lag].view(num_heads, head_dim) + dd[b, t, :, lag].unsqueeze(-1)
                    out[b, t] = out[b, t] + xd[b, src] * w.reshape(channels)
    return out / math.sqrt(2 * k + 1)


def _packed_positions(lengths: tuple[int, ...]) -> torch.Tensor:
    return torch.cat([torch.arange(n, dtype=torch.int32) for n in lengths]).unsqueeze(0)


def _check_static_oracle(with_mask: bool, with_bias: bool, dtype: torch.dtype, tol: float) -> None:
    torch.manual_seed(11)
    lengths = (1, 3, 7, 2, 11)
    seq_len = sum(lengths)
    channels, k = 70, 4  # non-power-of-two channels
    pos = _packed_positions(lengths)
    mask = torch.randint(0, 2, (2, seq_len), dtype=torch.bool) if with_mask else None

    x0 = torch.randn(2, seq_len, channels, dtype=dtype)
    w0 = torch.randn(channels, k, dtype=torch.float32) * 0.5
    b0 = (torch.randn(channels, dtype=torch.float32) * 0.2) if with_bias else None
    dout = torch.randn(2, seq_len, channels, dtype=dtype)

    x = x0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    b = None if b0 is None else b0.clone().requires_grad_(True)
    got = fused_static_short_conv(x, w, b, pos, mask)
    got.backward(dout)

    xr = x0.double().requires_grad_(True)
    wr = w0.double().requires_grad_(True)
    br = None if b0 is None else b0.double().requires_grad_(True)
    ref = _static_ref_fp64(xr, wr, br, pos, mask)
    ref.backward(dout.double())

    assert got.dtype == dtype
    torch.testing.assert_close(got.float(), ref.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(x.grad.float(), xr.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(w.grad.float(), wr.grad.float(), rtol=tol, atol=tol)
    if with_bias:
        torch.testing.assert_close(b.grad.float(), br.grad.float(), rtol=tol, atol=tol)


def _check_dynamic_oracle(with_mask: bool, dtype: torch.dtype, tol: float) -> None:
    torch.manual_seed(23)
    lengths = (2, 1, 8, 5, 19)
    seq_len = sum(lengths)
    heads, head_dim, k = 3, 20, 4  # non-power-of-two head_dim
    channels = heads * head_dim
    pos = _packed_positions(lengths)
    mask = torch.randint(0, 2, (2, seq_len), dtype=torch.bool) if with_mask else None

    x0 = torch.randn(2, seq_len, channels, dtype=dtype)
    dyn0 = torch.randn(2, seq_len, heads, k, dtype=torch.float32) * 0.4
    sw0 = torch.randn(k, channels, dtype=torch.float32) * 0.4
    dout = torch.randn(2, seq_len, channels, dtype=dtype)

    x = x0.clone().requires_grad_(True)
    dyn = dyn0.clone().requires_grad_(True)
    sw = sw0.clone().requires_grad_(True)
    got = fused_dynamic_short_conv(x, dyn, sw, pos, mask)
    got.backward(dout)

    xr = x0.double().requires_grad_(True)
    dynr = dyn0.double().requires_grad_(True)
    swr = sw0.double().requires_grad_(True)
    ref = _dynamic_ref_fp64(xr, dynr, swr, pos, mask)
    ref.backward(dout.double())

    assert got.dtype == dtype
    torch.testing.assert_close(got.float(), ref.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(x.grad.float(), xr.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(dyn.grad.float(), dynr.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(sw.grad.float(), swr.grad.float(), rtol=tol, atol=tol)


def _check_broadcast_mask_batch2() -> None:
    """A ``[1, T]`` (and ``[1, T, 1]``) conv_mask with ``B=2`` must broadcast row 0 across both batches cleanly."""
    torch.manual_seed(31)
    lengths = (4, 6)
    seq_len = sum(lengths)
    heads, head_dim, k = 2, 16, 4
    channels = heads * head_dim
    pos = _packed_positions(lengths)
    mask_1t = torch.tensor([[1, 0, 1, 1, 0, 1, 1, 0, 1, 1]], dtype=torch.bool)
    mask_bt = mask_1t.expand(2, -1).contiguous()

    x0 = torch.randn(2, seq_len, channels, dtype=torch.float32)
    w0 = torch.randn(channels, k, dtype=torch.float32) * 0.5
    b0 = torch.randn(channels, dtype=torch.float32) * 0.2
    dyn0 = torch.randn(2, seq_len, heads, k, dtype=torch.float32) * 0.4
    sw0 = torch.randn(k, channels, dtype=torch.float32) * 0.4
    dout = torch.randn(2, seq_len, channels, dtype=torch.float32)

    for bcast_mask in (mask_1t, mask_1t.unsqueeze(-1)):
        # Static
        xs, ws, bs = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        out_bcast = fused_static_short_conv(xs, ws, bs, pos, bcast_mask)
        out_bcast.backward(dout)

        xr, wr, br = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        out_full = fused_static_short_conv(xr, wr, br, pos, mask_bt)
        out_full.backward(dout)

        assert torch.equal(out_bcast, out_full)
        assert torch.equal(xs.grad, xr.grad)
        assert torch.equal(ws.grad, wr.grad)
        assert torch.equal(bs.grad, br.grad)

        # Dynamic
        xd = x0.clone().requires_grad_(True)
        dd = dyn0.clone().requires_grad_(True)
        sd = sw0.clone().requires_grad_(True)
        dout_bcast = fused_dynamic_short_conv(xd, dd, sd, pos, bcast_mask)
        dout_bcast.backward(dout)

        xdr = x0.clone().requires_grad_(True)
        ddr = dyn0.clone().requires_grad_(True)
        sdr = sw0.clone().requires_grad_(True)
        dout_full = fused_dynamic_short_conv(xdr, ddr, sdr, pos, mask_bt)
        dout_full.backward(dout)

        assert torch.equal(dout_bcast, dout_full)
        assert torch.equal(xd.grad, xdr.grad)
        assert torch.equal(dd.grad, ddr.grad)
        assert torch.equal(sd.grad, sdr.grad)


def _check_nan_isolation_fwd_and_bwd() -> None:
    """Zero cross-document leakage and zero ``0 * NaN`` pollution across forward, ``dX``, ``dDyn``, and shared
    weight reductions for NaN in ``X``, NaN in ``dY``, and NaN in masked/invalid weights."""
    torch.manual_seed(7)
    lengths = (6, 8)
    seq_len = sum(lengths)
    pos = _packed_positions(lengths)
    heads, head_dim, k = 2, 16, 4
    channels = heads * head_dim

    x_base = torch.randn(1, seq_len, channels, dtype=torch.float32)
    w_base = torch.randn(channels, k, dtype=torch.float32) * 0.5
    b_base = torch.randn(channels, dtype=torch.float32) * 0.2
    dyn_base = torch.randn(1, seq_len, heads, k, dtype=torch.float32) * 0.4
    sw_base = torch.randn(k, channels, dtype=torch.float32) * 0.4
    dout_doc1 = torch.zeros(1, seq_len, channels, dtype=torch.float32)
    dout_doc1[:, 6:] = torch.randn(1, 8, channels, dtype=torch.float32)

    # 1. NaN in doc 0 X + loss ONLY on doc 1: doc 1 outputs, doc 1 dX, AND shared weight gradients must be bit-exact
    #    with clean X (zero-cotangent suppression prevents 0 * NaN into shared dw/dstatic), and doc 0 grads must be 0.
    x_nan = x_base.clone()
    x_nan[:, :6] = float("nan")

    xs_c, ws_c, bs_c = (
        x_base.clone().requires_grad_(True),
        w_base.clone().requires_grad_(True),
        b_base.clone().requires_grad_(True),
    )
    out_sc = fused_static_short_conv(xs_c, ws_c, bs_c, pos, None)
    out_sc.backward(dout_doc1)

    xs_n, ws_n, bs_n = (
        x_nan.clone().requires_grad_(True),
        w_base.clone().requires_grad_(True),
        b_base.clone().requires_grad_(True),
    )
    out_sn = fused_static_short_conv(xs_n, ws_n, bs_n, pos, None)
    out_sn.backward(dout_doc1)

    assert out_sn[:, 6:].isfinite().all() and torch.equal(out_sn[:, 6:], out_sc[:, 6:])
    assert xs_n.grad[:, 6:].isfinite().all() and torch.equal(xs_n.grad[:, 6:], xs_c.grad[:, 6:])
    assert (xs_n.grad[:, :6] == 0).all()
    assert ws_n.grad.isfinite().all() and torch.equal(ws_n.grad, ws_c.grad)
    assert bs_n.grad.isfinite().all() and torch.equal(bs_n.grad, bs_c.grad)

    xd_c, dd_c, sw_c = (
        x_base.clone().requires_grad_(True),
        dyn_base.clone().requires_grad_(True),
        sw_base.clone().requires_grad_(True),
    )
    out_dc = fused_dynamic_short_conv(xd_c, dd_c, sw_c, pos, None)
    out_dc.backward(dout_doc1)

    xd_n, dd_n, sw_n = (
        x_nan.clone().requires_grad_(True),
        dyn_base.clone().requires_grad_(True),
        sw_base.clone().requires_grad_(True),
    )
    out_dn = fused_dynamic_short_conv(xd_n, dd_n, sw_n, pos, None)
    out_dn.backward(dout_doc1)

    assert out_dn[:, 6:].isfinite().all() and torch.equal(out_dn[:, 6:], out_dc[:, 6:])
    assert xd_n.grad[:, 6:].isfinite().all() and torch.equal(xd_n.grad[:, 6:], xd_c.grad[:, 6:])
    assert (xd_n.grad[:, :6] == 0).all()
    assert dd_n.grad[:, 6:].isfinite().all() and torch.equal(dd_n.grad[:, 6:], dd_c.grad[:, 6:])
    assert (dd_n.grad[:, :6] == 0).all()
    assert sw_n.grad.isfinite().all() and torch.equal(sw_n.grad, sw_c.grad)

    # 2. NaN in doc 1 dY must NOT leak backward into doc 0 dX (or doc 0 dDyn).
    dout_doc0_clean = torch.zeros(1, seq_len, channels, dtype=torch.float32)
    dout_doc0_clean[:, :6] = torch.randn(1, 6, channels, dtype=torch.float32)
    dout_doc1_nan = dout_doc0_clean.clone()
    dout_doc1_nan[:, 6:] = float("nan")

    xs_ref = x_base.clone().requires_grad_(True)
    fused_static_short_conv(xs_ref, w_base, None, pos, None).backward(dout_doc0_clean)
    xs_got = x_base.clone().requires_grad_(True)
    fused_static_short_conv(xs_got, w_base, None, pos, None).backward(dout_doc1_nan)
    assert xs_got.grad[:, :6].isfinite().all() and torch.equal(xs_got.grad[:, :6], xs_ref.grad[:, :6])

    xd_ref, dd_ref = x_base.clone().requires_grad_(True), dyn_base.clone().requires_grad_(True)
    fused_dynamic_short_conv(xd_ref, dd_ref, sw_base, pos, None).backward(dout_doc0_clean)
    xd_got, dd_got = x_base.clone().requires_grad_(True), dyn_base.clone().requires_grad_(True)
    fused_dynamic_short_conv(xd_got, dd_got, sw_base, pos, None).backward(dout_doc1_nan)
    assert xd_got.grad[:, :6].isfinite().all() and torch.equal(xd_got.grad[:, :6], xd_ref.grad[:, :6])
    assert dd_got.grad[:, :6].isfinite().all() and torch.equal(dd_got.grad[:, :6], dd_ref.grad[:, :6])

    # 3. NaN in invalid-tap weights/dyn_weights (at t=0 lag>0 or masked-out token) must not produce 0 * NaN.
    mask_zero = torch.zeros(1, seq_len, dtype=torch.bool)
    w_nan = torch.full_like(w_base, float("nan"))
    x_s = x_base.clone().requires_grad_(True)
    out_s0 = fused_static_short_conv(x_s, w_nan, None, pos, mask_zero)
    out_s0.backward(dout_doc0_clean)
    assert out_s0.isfinite().all() and x_s.grad.isfinite().all()

    dyn_nan = torch.full_like(dyn_base, float("nan"))
    sw_nan = torch.full_like(sw_base, float("nan"))
    x_d = x_base.clone().requires_grad_(True)
    out_d0 = fused_dynamic_short_conv(x_d, dyn_nan, sw_nan, pos, mask_zero)
    out_d0.backward(dout_doc0_clean)
    assert out_d0.isfinite().all() and x_d.grad.isfinite().all()


def _check_static_bf16_weight_fp32_activation_boundary() -> None:
    """FP32 activation ``1.007`` with BF16 static conv weights must match upstream ``Inkling2ShortConvolution``
    cast boundaries in both forward and backward (and differ from a naive full-FP32 conv)."""
    channels, k = 16, 4
    s_mod = Inkling2ShortConvolution(channels, k, layer_idx=0, conv_idx=0).to(torch.bfloat16)
    with torch.no_grad():
        s_mod.conv1d.weight.fill_(1.0)
        s_mod.conv1d.weight[:, 0, 0] = 0.5
        s_mod.conv1d.weight[:, 0, 1] = -0.25

    x0 = torch.full((1, 2, channels), 1.007, dtype=torch.float32)
    dout = torch.tensor([[[0.75], [1.25]]], dtype=torch.float32).expand(1, 2, channels).contiguous()

    # Upstream reference
    x_ref = x0.clone().requires_grad_(True)
    s_mod.zero_grad(set_to_none=True)
    y_ref = s_mod(x_ref)
    y_ref.backward(dout)
    w_ref_grad = s_mod.conv1d.weight.grad.squeeze(1).clone()

    # Fused static short conv
    x_got = x0.clone().requires_grad_(True)
    w_got = s_mod.conv1d.weight.detach().squeeze(1).clone().requires_grad_(True)
    y_got = fused_static_short_conv(x_got, w_got, None, None, None)
    y_got.backward(dout)

    # Confirm 1.007 actually distinguishes BF16-cast conv from full-FP32 conv.
    naive_fp32 = _static_ref_fp64(x0, w_got.detach().float(), None, None, None).float()
    assert (y_ref.detach() - naive_fp32).abs().max().item() > 3e-4, "premise: bf16 conv must differ from fp32 conv"

    assert y_got.dtype == torch.float32
    assert torch.equal(y_got.detach(), y_ref.detach())
    torch.testing.assert_close(x_got.grad, x_ref.grad, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(w_got.grad.float(), w_ref_grad.float(), rtol=1e-2, atol=1e-2)


def _check_empty_channels_and_empty_seq_and_once_differentiable() -> None:
    # C == 0 with T > 0: dynamic backward MUST return exact zero ddyn (never uninitialized memory).
    x_c0 = torch.empty(2, 5, 0, dtype=torch.float32, requires_grad=True)
    w_c0 = torch.empty(0, 4, dtype=torch.float32, requires_grad=True)
    b_c0 = torch.empty(0, dtype=torch.float32, requires_grad=True)
    out_sc0 = fused_static_short_conv(x_c0, w_c0, b_c0)
    assert out_sc0.shape == (2, 5, 0)
    out_sc0.backward(torch.empty_like(out_sc0))
    assert x_c0.grad.shape == (2, 5, 0) and w_c0.grad.shape == (0, 4) and b_c0.grad.shape == (0,)

    xd_c0 = torch.empty(2, 5, 0, dtype=torch.float32, requires_grad=True)
    dyn_c0 = torch.randn(2, 5, 3, 4, dtype=torch.float32, requires_grad=True)
    sw_c0 = torch.empty(4, 0, dtype=torch.float32, requires_grad=True)
    out_dc0 = fused_dynamic_short_conv(xd_c0, dyn_c0, sw_c0)
    assert out_dc0.shape == (2, 5, 0)
    out_dc0.backward(torch.empty_like(out_dc0))
    assert xd_c0.grad.shape == (2, 5, 0) and sw_c0.grad.shape == (4, 0)
    assert dyn_c0.grad is not None and torch.equal(dyn_c0.grad, torch.zeros_like(dyn_c0))

    # T == 0 with valid C > 0
    x_t0 = torch.empty(2, 0, 16, dtype=torch.float32, requires_grad=True)
    w_t0 = torch.randn(16, 4, dtype=torch.float32, requires_grad=True)
    b_t0 = torch.randn(16, dtype=torch.float32, requires_grad=True)
    out_st0 = fused_static_short_conv(x_t0, w_t0, b_t0)
    assert out_st0.shape == (2, 0, 16)
    out_st0.backward(torch.empty_like(out_st0))
    assert x_t0.grad.shape == (2, 0, 16)
    assert torch.equal(w_t0.grad, torch.zeros_like(w_t0)) and torch.equal(b_t0.grad, torch.zeros_like(b_t0))

    xd_t0 = torch.empty(2, 0, 16, dtype=torch.float32, requires_grad=True)
    dyn_t0 = torch.empty(2, 0, 2, 4, dtype=torch.float32, requires_grad=True)
    sw_t0 = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    out_dt0 = fused_dynamic_short_conv(xd_t0, dyn_t0, sw_t0)
    assert out_dt0.shape == (2, 0, 16)
    out_dt0.backward(torch.empty_like(out_dt0))
    assert xd_t0.grad.shape == (2, 0, 16) and dyn_t0.grad.shape == (2, 0, 2, 4)
    assert torch.equal(sw_t0.grad, torch.zeros_like(sw_t0))

    # @once_differentiable contract on raw Triton backwards
    x = torch.randn(1, 6, 16, dtype=torch.float32, requires_grad=True)
    w = torch.randn(16, 4, dtype=torch.float32, requires_grad=True)
    ys = fused_static_short_conv(x, w)
    (gx,) = torch.autograd.grad(ys.sum(), x, create_graph=True)
    assert not gx.requires_grad

    dyn = torch.randn(1, 6, 2, 4, dtype=torch.float32, requires_grad=True)
    sw = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    yd = fused_dynamic_short_conv(x, dyn, sw)
    (gxd,) = torch.autograd.grad(yd.sum(), x, create_graph=True)
    assert not gxd.requires_grad


def _check_matches_upstream_modules() -> None:
    torch.manual_seed(42)
    lengths = (5, 9, 4)
    heads, head_dim, k, hidden_in = 2, 16, 4, 32
    channels = heads * head_dim

    s_mod = Inkling2ShortConvolution(channels, k, layer_idx=0, conv_idx=0)
    d_mod = Inkling2DynamicShortConvolution(channels, hidden_in, heads, k, layer_idx=0, conv_idx=1)
    torch.nn.init.normal_(s_mod.conv1d.weight, std=0.4)
    torch.nn.init.normal_(d_mod.static_weight, std=0.4)
    torch.nn.init.normal_(d_mod.weight_proj.weight, std=0.4)

    x_docs = [torch.randn(1, n, channels) for n in lengths]
    u_docs = [torch.randn(1, n, hidden_in) for n in lengths]

    s_ref = torch.cat([s_mod(xd) for xd in x_docs], dim=1)
    d_ref = torch.cat([d_mod(xd, ud) for xd, ud in zip(x_docs, u_docs, strict=True)], dim=1)

    x_pack = torch.cat(x_docs, dim=1)
    u_pack = torch.cat(u_docs, dim=1)
    pos = _packed_positions(lengths)

    s_got = fused_static_short_conv(x_pack, s_mod.conv1d.weight.squeeze(1), s_mod.conv1d.bias, pos)
    dyn_w = d_mod.weight_proj(u_pack).view(1, sum(lengths), heads, k)
    d_got = fused_dynamic_short_conv(x_pack, dyn_w, d_mod.static_weight, pos)

    torch.testing.assert_close(s_got, s_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(d_got, d_ref, rtol=1e-5, atol=1e-5)


def _run_all_triton_checks() -> list[str]:
    failures: list[str] = []

    def check(label: str, fn):
        try:
            fn()
        except Exception as exc:
            failures.append(f"{label}: {type(exc).__name__}: {exc}")

    with _interp_bf16_rtne_shim():
        for with_mask in (False, True):
            for with_bias in (False, True):
                for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
                    check(
                        f"static_m{int(with_mask)}_b{int(with_bias)}_{dtype}",
                        lambda m=with_mask, b=with_bias, d=dtype, t=tol: _check_static_oracle(m, b, d, t),
                    )
            for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
                check(
                    f"dynamic_m{int(with_mask)}_{dtype}",
                    lambda m=with_mask, d=dtype, t=tol: _check_dynamic_oracle(m, d, t),
                )
        check("broadcast_mask_batch2", _check_broadcast_mask_batch2)
        check("nan_isolation_fwd_and_bwd", _check_nan_isolation_fwd_and_bwd)
        check("static_bf16_weight_fp32_1007_boundary", _check_static_bf16_weight_fp32_activation_boundary)
        check("empty_c0_t0_and_once_differentiable", _check_empty_channels_and_empty_seq_and_once_differentiable)
        check("matches_upstream_modules", _check_matches_upstream_modules)

    return failures


def _compile_kernels_for_target(arch: int) -> list[str]:
    target = GPUTarget("cuda", arch, 32)
    findings: list[str] = []

    static_fwd_sig = {
        "x_ptr": "*fp32",
        "w_ptr": "*bf16",
        "b_ptr": "*bf16",
        "pos_ptr": "*i32",
        "mask_ptr": "*u8",
        "out_ptr": "*fp32",
        "T": "i32",
        "C": "i32",
        "stride_x_b": "i32",
        "stride_x_t": "i32",
        "stride_o_b": "i32",
        "stride_o_t": "i32",
        "stride_pos_b": "i32",
        "stride_mask_b": "i32",
        "inv_scale": "fp32",
        "HAS_BIAS": "constexpr",
        "HAS_MASK": "constexpr",
        "K": "constexpr",
        "BLOCK_T": "constexpr",
        "BLOCK_C": "constexpr",
    }
    asm_sf = triton.compile(
        ASTSource(
            fn=short_conv._static_short_conv_fwd_kernel,
            signature=static_fwd_sig,
            constexprs={"HAS_BIAS": False, "HAS_MASK": True, "K": 4, "BLOCK_T": 32, "BLOCK_C": 64},
        ),
        target=target,
    ).asm
    if f'ttg.target = "cuda:{arch}"' not in asm_sf["ttgir"]:
        findings.append(f"static fwd did not compile for sm_{arch}")
    if "cvt.rn.bf16" not in asm_sf["ptx"]:
        findings.append(f"static fwd PTX missing cvt.rn.bf16 on sm_{arch}")

    static_bwd_sig = {
        "x_ptr": "*fp32",
        "w_ptr": "*bf16",
        "pos_ptr": "*i32",
        "mask_ptr": "*u8",
        "dout_ptr": "*fp32",
        "dx_ptr": "*fp32",
        "dw_partial_ptr": "*fp32",
        "db_partial_ptr": "*fp32",
        "T": "i32",
        "C": "i32",
        "n_t_blocks": "i32",
        "stride_x_b": "i32",
        "stride_x_t": "i32",
        "stride_g_b": "i32",
        "stride_g_t": "i32",
        "stride_dx_b": "i32",
        "stride_dx_t": "i32",
        "stride_pos_b": "i32",
        "stride_mask_b": "i32",
        "inv_scale": "fp32",
        "HAS_MASK": "constexpr",
        "NEEDS_DX": "constexpr",
        "NEEDS_DW": "constexpr",
        "NEEDS_DB": "constexpr",
        "K": "constexpr",
        "BLOCK_T": "constexpr",
        "BLOCK_C": "constexpr",
    }
    asm_sb = triton.compile(
        ASTSource(
            fn=short_conv._static_short_conv_bwd_kernel,
            signature=static_bwd_sig,
            constexprs={
                "HAS_MASK": True,
                "NEEDS_DX": True,
                "NEEDS_DW": True,
                "NEEDS_DB": False,
                "K": 4,
                "BLOCK_T": 32,
                "BLOCK_C": 64,
            },
        ),
        target=target,
    ).asm
    if f'ttg.target = "cuda:{arch}"' not in asm_sb["ttgir"]:
        findings.append(f"static bwd did not compile for sm_{arch}")
    if "cvt.rn.bf16" not in asm_sb["ptx"]:
        findings.append(f"static bwd PTX missing cvt.rn.bf16 on sm_{arch}")

    dyn_fwd_sig = {
        "x_ptr": "*bf16",
        "dyn_ptr": "*fp32",
        "static_ptr": "*fp32",
        "pos_ptr": "*i32",
        "mask_ptr": "*u8",
        "out_ptr": "*bf16",
        "T": "i32",
        "stride_x_b": "i32",
        "stride_x_t": "i32",
        "stride_p_b": "i32",
        "stride_p_t": "i32",
        "stride_o_b": "i32",
        "stride_o_t": "i32",
        "stride_pos_b": "i32",
        "stride_mask_b": "i32",
        "inv_scale": "fp32",
        "HAS_MASK": "constexpr",
        "HEADS": "constexpr",
        "HEAD_DIM": "constexpr",
        "K": "constexpr",
        "BLOCK_T": "constexpr",
        "BLOCK_D": "constexpr",
    }
    asm_df = triton.compile(
        ASTSource(
            fn=short_conv._dynamic_short_conv_fwd_kernel,
            signature=dyn_fwd_sig,
            constexprs={"HAS_MASK": True, "HEADS": 2, "HEAD_DIM": 64, "K": 4, "BLOCK_T": 32, "BLOCK_D": 64},
        ),
        target=target,
    ).asm
    if f'ttg.target = "cuda:{arch}"' not in asm_df["ttgir"]:
        findings.append(f"dynamic fwd did not compile for sm_{arch}")

    dyn_bwd_sig = {
        "x_ptr": "*bf16",
        "dyn_ptr": "*fp32",
        "static_ptr": "*fp32",
        "pos_ptr": "*i32",
        "mask_ptr": "*u8",
        "dout_ptr": "*bf16",
        "dx_ptr": "*bf16",
        "ddyn_ptr": "*fp32",
        "dstatic_partial_ptr": "*fp32",
        "T": "i32",
        "n_t_blocks": "i32",
        "stride_x_b": "i32",
        "stride_x_t": "i32",
        "stride_p_b": "i32",
        "stride_p_t": "i32",
        "stride_g_b": "i32",
        "stride_g_t": "i32",
        "stride_dx_b": "i32",
        "stride_dx_t": "i32",
        "stride_dp_b": "i32",
        "stride_dp_t": "i32",
        "stride_pos_b": "i32",
        "stride_mask_b": "i32",
        "inv_scale": "fp32",
        "HAS_MASK": "constexpr",
        "NEEDS_DX": "constexpr",
        "NEEDS_DDYN": "constexpr",
        "NEEDS_DSTATIC": "constexpr",
        "HEADS": "constexpr",
        "HEAD_DIM": "constexpr",
        "K": "constexpr",
        "BLOCK_T": "constexpr",
        "BLOCK_D": "constexpr",
    }
    asm_db = triton.compile(
        ASTSource(
            fn=short_conv._dynamic_short_conv_bwd_kernel,
            signature=dyn_bwd_sig,
            constexprs={
                "HAS_MASK": True,
                "NEEDS_DX": True,
                "NEEDS_DDYN": True,
                "NEEDS_DSTATIC": True,
                "HEADS": 2,
                "HEAD_DIM": 64,
                "K": 4,
                "BLOCK_T": 32,
                "BLOCK_D": 64,
            },
        ),
        target=target,
    ).asm
    if f'ttg.target = "cuda:{arch}"' not in asm_db["ttgir"]:
        findings.append(f"dynamic bwd did not compile for sm_{arch}")
    return findings


def test_fp64_reference_gradcheck_static_and_dynamic():
    torch.manual_seed(0)
    pos = _packed_positions((3, 2, 4))
    mask = torch.tensor([[1, 0, 1, 1, 1, 0, 1, 1, 1]], dtype=torch.int64)

    x = torch.randn(1, 9, 8, dtype=torch.float64, requires_grad=True)
    w = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, c, d: _static_ref_fp64(a, c, d, pos, mask), (x, w, b))

    dyn = torch.randn(1, 9, 2, 4, dtype=torch.float64, requires_grad=True)
    sw = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, c, d: _dynamic_ref_fp64(a, c, d, pos, mask), (x, dyn, sw))


def test_input_validation_rejects_bad_masks_positions_shapes_and_devices():
    x = torch.randn(2, 6, 16)
    w = torch.randn(16, 4)
    dyn = torch.randn(2, 6, 2, 4)
    sw = torch.randn(4, 16)

    # Non-binary masks rejected (floating-point and non-0/1 integers).
    with pytest.raises(ValueError, match="boolean or binary integer"):
        fused_static_short_conv(x, w, conv_mask=torch.full((2, 6), 0.5))
    with pytest.raises(ValueError, match="binary values"):
        fused_static_short_conv(x, w, conv_mask=torch.full((2, 6), 2, dtype=torch.int64))
    with pytest.raises(ValueError, match="binary values"):
        fused_dynamic_short_conv(x, dyn, sw, conv_mask=torch.tensor([[1, -1, 0, 1, 0, 1]]))

    # Bad mask shapes.
    with pytest.raises(ValueError, match="conv_mask must have shape"):
        fused_static_short_conv(x, w, conv_mask=torch.ones(3, 6, dtype=torch.bool))
    with pytest.raises(ValueError, match="conv_mask must have shape"):
        fused_static_short_conv(x, w, conv_mask=torch.ones(2, 5, dtype=torch.bool))

    # Bad positions.
    with pytest.raises(ValueError, match="integer dtype"):
        fused_static_short_conv(x, w, position_ids=torch.arange(6, dtype=torch.float32))
    with pytest.raises(ValueError, match="position_ids must have shape"):
        fused_static_short_conv(x, w, position_ids=torch.zeros(3, 6, dtype=torch.int32))

    # Bad parameter shapes / head divisibility / devices.
    with pytest.raises(ValueError, match="weight must have shape"):
        fused_static_short_conv(x, torch.randn(16, 0))
    with pytest.raises(ValueError, match="divisible by num_heads"):
        fused_dynamic_short_conv(x, torch.randn(2, 6, 3, 4), torch.randn(4, 16))
    with pytest.raises(ValueError, match="positive num_heads"):
        fused_dynamic_short_conv(x, torch.randn(2, 6, 0, 4), torch.randn(4, 16))
    with pytest.raises(ValueError, match="must be on"):
        fused_static_short_conv(x, torch.empty(16, 4, device="meta"))
    with pytest.raises(ValueError, match="share one device"):
        fused_dynamic_short_conv(x, dyn, torch.empty(4, 16, device="meta"))


def test_inkling2_family_dispatch_skips_crossing_taps_on_cuda_and_honors_seq_idx_and_hf_hook(monkeypatch):
    """CUDA fused dispatch must not invoke host-syncing ``crossing_taps``; ``seq_idx`` and Accelerate ``_hf_hook``
    on ``conv1d`` must route back to the upstream/eager path."""
    s_mod = Inkling2ShortConvolution(16, 4, layer_idx=0, conv_idx=0)
    d_mod = Inkling2DynamicShortConvolution(16, 32, 2, 4, layer_idx=0, conv_idx=1)
    s_mod.document_positions = _packed_positions((4, 4))
    d_mod.document_positions = _packed_positions((4, 4))

    def _forbid_crossing_taps(*args, **kwargs):
        raise AssertionError("CUDA fused path invoked host-syncing crossing_taps")

    fused_calls: list[str] = []
    monkeypatch.setattr(inkling2_family, "crossing_taps", _forbid_crossing_taps)
    monkeypatch.setattr(
        inkling2_family,
        "fused_static_short_conv",
        lambda x, *a: fused_calls.append("static") or x,
    )
    monkeypatch.setattr(
        inkling2_family,
        "fused_dynamic_short_conv",
        lambda x, *a: fused_calls.append("dynamic") or x,
    )

    x_cuda = torch.randn(1, 8, 16).as_subclass(CudaLike)
    u_cuda = torch.randn(1, 8, 32).as_subclass(CudaLike)
    upstream_calls: list[dict] = []
    short_fwd = _short_convolution_forward(lambda mod, h, *a, **kw: upstream_calls.append(kw) or h)
    dyn_fwd = _dynamic_short_convolution_forward(Inkling2DynamicShortConvolution.forward)
    short_fwd(s_mod, x_cuda)
    dyn_fwd(d_mod, x_cuda, u_cuda)
    assert fused_calls == ["static", "dynamic"]

    # seq_idx routes upstream instead of fused.
    fused_calls.clear()
    short_fwd(s_mod, x_cuda, seq_idx=torch.zeros(1, 8, dtype=torch.int32))
    assert fused_calls == [] and len(upstream_calls) == 1 and upstream_calls[0]["seq_idx"] is not None

    # Accelerate _hf_hook on self.conv1d bypasses fused path and invokes hook pre/post forward.
    hook_events: list[str] = []

    class _FakeHook:
        def pre_forward(self, module):
            hook_events.append(f"pre:{module is s_mod.conv1d}")

        def post_forward(self, module, output):
            hook_events.append(f"post:{module is s_mod.conv1d}")
            return output

    s_mod.conv1d._hf_hook = _FakeHook()
    monkeypatch.undo()
    # Re-spy fused_static_short_conv to prove it is NOT called when _hf_hook is installed.
    monkeypatch.setattr(
        inkling2_family,
        "fused_static_short_conv",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fused path bypassed _hf_hook")),
    )
    x_cpu_packed = torch.randn(1, 8, 16)
    real_short_fwd = _short_convolution_forward(Inkling2ShortConvolution.forward)
    real_short_fwd(s_mod, x_cpu_packed)
    assert hook_events == ["pre:True", "post:True"]

    hook_events.clear()
    s_mod.document_positions = None
    real_short_fwd(s_mod, x_cpu_packed)
    assert hook_events == ["pre:True", "post:True"] or hook_events == []


def test_dynamic_short_conv_with_packed_positions_and_seq_idx_does_not_leak():
    """Passing seq_idx alongside packed positions must isolate across document boundaries in eager fallback."""
    torch.manual_seed(11)
    d_mod = Inkling2DynamicShortConvolution(16, 32, 2, 4, layer_idx=0, conv_idx=1)
    d_mod.document_positions = _packed_positions((4, 4))
    seq_idx = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.int32)
    x = torch.randn(1, 8, 16)
    u = torch.randn(1, 8, 32)
    dyn_fwd = _dynamic_short_convolution_forward(Inkling2DynamicShortConvolution.forward)
    out_with_seq = dyn_fwd(d_mod, x, u, seq_idx=seq_idx)
    out_without_seq = dyn_fwd(d_mod, x, u)
    torch.testing.assert_close(out_with_seq, out_without_seq, atol=0, rtol=0)

    # Perturbing document 0 (including NaN) must not alter document 1's output or any shared/token gradients.
    d_mod.zero_grad(set_to_none=True)
    x_clean = x.clone().detach().requires_grad_(True)
    u_clean = u.clone().detach().requires_grad_(True)
    out_clean = dyn_fwd(d_mod, x_clean, u_clean, seq_idx=seq_idx)
    clean_grads = torch.autograd.grad(
        out_clean[:, 4:].sum(), (x_clean, u_clean, d_mod.static_weight, d_mod.weight_proj.weight)
    )

    x_pert = x.clone().detach().requires_grad_(True)
    u_pert = u.clone().detach().requires_grad_(True)
    with torch.no_grad():
        x_pert[:, :4] = float("nan")
    out_pert = dyn_fwd(d_mod, x_pert, u_pert, seq_idx=seq_idx)
    torch.testing.assert_close(out_pert[:, 4:], out_clean[:, 4:], atol=0, rtol=0)
    pert_grads = torch.autograd.grad(
        out_pert[:, 4:].sum(), (x_pert, u_pert, d_mod.static_weight, d_mod.weight_proj.weight)
    )
    assert torch.isfinite(pert_grads[0][:, 4:]).all() and torch.count_nonzero(pert_grads[0][:, :4]) == 0
    torch.testing.assert_close(pert_grads[0][:, 4:], clean_grads[0][:, 4:], atol=0, rtol=0)
    for got_g, want_g in zip(pert_grads[1:], clean_grads[1:], strict=True):
        assert torch.isfinite(got_g).all()
        torch.testing.assert_close(got_g, want_g, atol=0, rtol=0)


def test_static_short_conv_matches_upstream_under_bf16_autocast_with_fp32_weights():
    """With FP32 weights under BF16 autocast, effective conv dtype must follow autocast (bf16), matching F.conv1d."""
    x = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    w_fp32 = torch.randn(16, 4, dtype=torch.float32)
    w_fp64 = w_fp32.double()
    assert _effective_static_conv_dtype(x, w_fp32) == torch.float32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert _effective_static_conv_dtype(x, w_fp32) == torch.bfloat16
        assert _effective_static_conv_dtype(x, w_fp64) == torch.float64


def test_inkling2_kernel_warmup_covers_frozen_and_trainable_specializations(monkeypatch):
    s_mod = Inkling2ShortConvolution(16, 4, layer_idx=0, conv_idx=0)
    d_mod = Inkling2DynamicShortConvolution(16, 32, 2, 4, layer_idx=0, conv_idx=1)
    d_mod.weight_proj.to(torch.bfloat16)  # BF16 activations/proj with FP32 static_weight
    model = torch.nn.Sequential(s_mod, d_mod)

    seen_static_dw: list[bool] = []
    seen_dynamic_specs: set[tuple[torch.dtype, torch.dtype, torch.dtype, bool]] = set()
    monkeypatch.setattr(inkling2_family, "current_device", lambda: torch.device("cuda", 0))
    monkeypatch.setattr(
        torch,
        "zeros",
        lambda shape, *, device=None, dtype=None, requires_grad=False: torch.zeros_like(
            torch.empty(shape, dtype=dtype or torch.float32)
        ).requires_grad_(requires_grad),
    )
    monkeypatch.setattr(torch, "ones", lambda shape, *, device=None, dtype=None: torch.ones_like(torch.empty(shape, dtype=dtype or torch.float32)))
    monkeypatch.setattr(torch, "arange", lambda n, *, device=None, dtype=None: torch.tensor(list(range(n)), dtype=dtype or torch.int32))
    monkeypatch.setattr(
        inkling2_family,
        "fused_static_short_conv",
        lambda x, w, b, pos, cm: (seen_static_dw.append(w.requires_grad) or (x.sum() + (w.sum() if w.requires_grad else 0.0))),
    )
    monkeypatch.setattr(
        inkling2_family,
        "fused_dynamic_short_conv",
        lambda x, dyn, sw, pos, cm: (
            seen_dynamic_specs.add((x.dtype, dyn.dtype, sw.dtype, sw.requires_grad))
            or (x.sum() + dyn.sum() + (sw.sum() if sw.requires_grad else 0.0))
        ),
    )
    inkling2_family.warm_inkling2_kernels(model, dtype=torch.bfloat16)
    assert True in seen_static_dw and False in seen_static_dw
    assert (torch.bfloat16, torch.bfloat16, torch.float32, False) in seen_dynamic_specs
    assert (torch.bfloat16, torch.bfloat16, torch.float32, True) in seen_dynamic_specs


def test_inkling2_kernel_warmup_wired_into_fenced_warm_attention_kernels(monkeypatch):
    events: list[tuple[str, str]] = []

    class _Fence:
        def __init__(self, what):
            self._what = what

        def __enter__(self):
            events.append(("enter", self._what))

        def __exit__(self, exc_type, exc, _tb):
            if exc is not None:
                events.append(("caught", str(exc)))
            return False

    monkeypatch.setattr(whole_model, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(whole_model, "barrier_on_exit", _Fence)
    monkeypatch.setattr(whole_model, "warm_fa4_kernels", lambda *a, **kw: None)
    monkeypatch.setattr(whole_model, "warm_flex_sliding_kernels", lambda *a, **kw: None)
    monkeypatch.setattr(whole_model, "warm_inkling2_relative_flex_kernels", lambda *a, **kw: None)
    monkeypatch.setattr(whole_model, "warm_masked_matmul_kernels", lambda *a, **kw: None)
    monkeypatch.setattr(whole_model, "_warm_frozen_bank_kernels", lambda *a, **kw: None)
    monkeypatch.setattr(
        whole_model,
        "warm_inkling2_kernels",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected inkling2 compile error")),
    )
    with pytest.raises(RuntimeError, match="injected inkling2 compile error"):
        whole_model.warm_attention_kernels(object(), dtype=torch.bfloat16)
    assert events == [("enter", "Attention kernel warm-up"), ("caught", "injected inkling2 compile error")]


if not _INTERPRET:

    @pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm_{t.arch}")
    def test_triton_kernels_compile_for_hopper_and_blackwell(target):
        assert _compile_kernels_for_target(target.arch) == []

else:

    def test_triton_kernels_compile_for_hopper_and_blackwell():
        compile_marker = "SHORT_CONV_COMPILE_FAILURES:"
        probe = (
            "import os\n"
            'os.environ["TRITON_INTERPRET"] = "0"\n'
            "from tests.cpu.kernels.test_short_conv import _compile_kernels_for_target\n"
            "findings = [msg for arch in (90, 100, 103) for msg in _compile_kernels_for_target(arch)]\n"
            f"print({compile_marker!r} + '|'.join(findings))\n"
        )
        assert probe_findings(probe, compile_marker) == []


if _INTERPRET:

    @pytest.mark.parametrize("with_mask", [False, True])
    @pytest.mark.parametrize("with_bias", [False, True])
    @pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
    def test_triton_static_short_conv_fwd_bwd_matches_fp64_oracle(with_mask, with_bias, dtype, tol):
        _check_static_oracle(with_mask, with_bias, dtype, tol)

    @pytest.mark.parametrize("with_mask", [False, True])
    @pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
    def test_triton_dynamic_short_conv_fwd_bwd_matches_fp64_oracle(with_mask, dtype, tol):
        _check_dynamic_oracle(with_mask, dtype, tol)

    def test_triton_broadcast_mask_batch2():
        _check_broadcast_mask_batch2()

    def test_packed_documents_have_strictly_zero_cross_document_leakage_and_nan_safety():
        _check_nan_isolation_fwd_and_bwd()

    def test_static_bf16_weight_fp32_1007_dtype_boundary():
        _check_static_bf16_weight_fp32_activation_boundary()

    def test_empty_channels_and_empty_seq_and_once_differentiable():
        _check_empty_channels_and_empty_seq_and_once_differentiable()

    def test_matches_upstream_inkling2_modules_on_separate_documents():
        _check_matches_upstream_modules()

else:

    def test_triton_interpreter_full_matrix_in_subprocess():
        probe = (
            "import os\n"
            'os.environ["TRITON_INTERPRET"] = "1"\n'
            "from tests.cpu.kernels.test_short_conv import _run_all_triton_checks\n"
            f"print({_MARKER!r} + '|'.join(_run_all_triton_checks()))\n"
        )
        findings = probe_findings(probe, _MARKER)
        assert findings == [], "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

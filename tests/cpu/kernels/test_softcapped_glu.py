#!/usr/bin/env python
"""Inkling 2 softcapped SwiGLU: analytical double-precision gradcheck, Triton interpreter parity for separate and
packed ``[gate | up]`` layouts against upstream ``Inkling2SoftcappedSwiGLU`` (including real non-contiguous cropped
strides, zero-row and zero-width backward, input/cap validation, ``@once_differentiable``, and strict EP latching)."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import triton
import triton.language as tl
from transformers.models.inkling2.modeling_inkling2 import Inkling2Softcap, Inkling2SoftcappedSwiGLU
from triton.runtime.interpreter import TensorHandle

from halo.kernels import fused_glu
from halo.kernels.fused_glu import (
    GluCombine,
    _as_rows,
    _FusedGLU,
    _FusedPackedGLU,
    resolve_softcapped_glu_mul,
    softcapped_silu_mul_eager,
)
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

GATE_CAP = 4.0
UP_CAP = 25.0
_INTERPRET = bool(triton.knobs.runtime.interpret)
_MARKER = "SOFTCAPPED_GLU_INTERP_FAILURES:"


@contextmanager
def _interp_tanh_shim():
    """Triton's CPU interpreter leaves ``libdevice.tanh`` unimplemented (returns None); bind exact fp32 tanh."""
    orig = fused_glu.tanh

    def _interp_tanh(x, _semantic=None):
        data = np.tanh(x.handle.data.astype(np.float32)).astype(np.float32)
        return tl.tensor(TensorHandle(data, x.dtype), x.type)

    fused_glu.tanh = _interp_tanh
    try:
        yield
    finally:
        fused_glu.tanh = orig


@pytest.fixture(autouse=True)
def _shim_libdevice_tanh_for_triton_interpreter():
    if not _INTERPRET:
        yield
        return
    with _interp_tanh_shim():
        yield


class _AnalyticalSoftcappedSwiGLU(torch.autograd.Function):
    """Exact fp64 implementation of the closed-form forward and backward equations in ``_glu_bwd_kernel``."""

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        t_gate = torch.tanh(gate / gate_cap)
        t_up = torch.tanh(up / up_cap)
        s = torch.sigmoid(gate)
        g_cap = t_gate * gate_cap
        u_cap = t_up * up_cap
        ctx.save_for_backward(t_gate, t_up, s, g_cap, u_cap)
        return (g_cap * s) * u_cap

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        t_gate, t_up, s, g_cap, u_cap = ctx.saved_tensors
        dgate = dout * u_cap * ((1.0 - t_gate * t_gate) * s + g_cap * s * (1.0 - s))
        dup = dout * (g_cap * s) * (1.0 - t_up * t_up)
        return dgate, dup, None, None


def _probe_grid() -> tuple[torch.Tensor, torch.Tensor]:
    vals = torch.tensor(
        [-64.0, -25.0, -4.0, -1.0, -1e-4, 0.0, 1e-4, 1.0, 4.0, 25.0, 64.0],
        dtype=torch.float64,
    )
    return vals.repeat_interleave(vals.numel()), vals.repeat(vals.numel())


def _upstream_module(gate_cap: float = GATE_CAP, up_cap: float = UP_CAP) -> Inkling2SoftcappedSwiGLU:
    return Inkling2SoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=gate_cap, mlp_up_softcap=up_cap))


def _check_separate_and_packed(dtype: torch.dtype, tol: float, width: int, n_rows: int) -> None:
    assert triton.knobs.runtime.interpret, "Triton interpreter must be active"
    upstream = _upstream_module()
    combine = GluCombine.softcapped_silu(GATE_CAP, UP_CAP)
    gen = torch.Generator().manual_seed(1000 + width * 17 + n_rows)
    base_gu = torch.randn(n_rows, 2 * width, generator=gen, dtype=dtype) * 8.0
    grad_out = torch.randn(n_rows, width, generator=gen, dtype=dtype)

    ref_gu = base_gu.clone().requires_grad_(True)
    ref_g, ref_u = ref_gu[..., :width], ref_gu[..., width:]
    ref_out = upstream(ref_g, ref_u)
    ref_out.backward(grad_out)

    # Packed Triton path (including n_rows == 0 and width == 0 backward)
    packed_gu = base_gu.clone().requires_grad_(True)
    packed_out = _FusedPackedGLU.apply(packed_gu, combine)
    packed_out.backward(grad_out)

    # Separate Triton path on strided (non-contiguous) views
    sep_gu = base_gu.clone().requires_grad_(True)
    sep_g, sep_u = sep_gu[..., :width], sep_gu[..., width:]
    sep_out = _FusedGLU.apply(sep_g, sep_u, combine)
    sep_out.backward(grad_out)

    assert packed_out.shape == (n_rows, width) and packed_out.dtype == dtype
    assert sep_out.shape == (n_rows, width) and sep_out.dtype == dtype
    assert packed_gu.grad is not None and packed_gu.grad.shape == (n_rows, 2 * width) and packed_gu.grad.dtype == dtype
    assert sep_gu.grad is not None and sep_gu.grad.shape == (n_rows, 2 * width) and sep_gu.grad.dtype == dtype
    if n_rows == 0 or width == 0:
        return

    assert torch.equal(packed_out, sep_out)
    assert torch.equal(packed_gu.grad, sep_gu.grad)
    torch.testing.assert_close(packed_out, ref_out.detach(), rtol=tol, atol=tol)
    torch.testing.assert_close(packed_gu.grad, ref_gu.grad, rtol=tol, atol=tol)


def _check_extreme_tails_and_near_zero() -> None:
    upstream = _upstream_module()
    combine = GluCombine.softcapped_silu(GATE_CAP, UP_CAP)
    g, u = _probe_grid()
    base_gu = torch.cat([g.float().reshape(11, 11), u.float().reshape(11, 11)], dim=-1)
    dout = torch.linspace(-1.0, 1.0, 121, dtype=torch.float32).reshape(11, 11)

    ref_gu = base_gu.clone().requires_grad_(True)
    ref_out = upstream(*ref_gu.chunk(2, dim=-1))
    ref_out.backward(dout)

    got_gu = base_gu.clone().requires_grad_(True)
    got_out = _FusedPackedGLU.apply(got_gu, combine)
    got_out.backward(dout)

    assert got_out.isfinite().all() and got_gu.grad.isfinite().all()
    torch.testing.assert_close(got_out, ref_out.detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got_gu.grad, ref_gu.grad, rtol=1e-5, atol=1e-6)


def _check_leading_dims_and_cropped_row_strides() -> None:
    combine = GluCombine.softcapped_silu(GATE_CAP, UP_CAP)
    upstream = _upstream_module()
    # Keep a REAL non-contiguous cropped view (row pitch = 40, active width = 24) without cloning away strides.
    backing = (torch.randn(3, 5, 40, dtype=torch.float32) * 5.0).requires_grad_(True)
    gu = backing[..., :24]
    assert gu.stride() == (200, 40, 1) and not gu.is_contiguous()
    rows2d = _as_rows(gu)
    assert rows2d.stride() == (40, 1) and rows2d.data_ptr() == gu.data_ptr()
    gu.retain_grad()
    dout = torch.randn(3, 5, 12, dtype=torch.float32)

    out = _FusedPackedGLU.apply(gu, combine)
    out.backward(dout)

    ref_gu = backing.detach()[..., :24].clone().requires_grad_(True)
    ref_out = upstream(*ref_gu.chunk(2, dim=-1))
    ref_out.backward(dout)

    assert out.shape == (3, 5, 12)
    torch.testing.assert_close(out, ref_out.detach(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gu.grad, ref_gu.grad, rtol=1e-5, atol=1e-6)
    assert torch.equal(backing.grad[..., 24:], torch.zeros(3, 5, 16, dtype=torch.float32))


def _check_zero_width_and_once_differentiable() -> None:
    combine = GluCombine.softcapped_silu(GATE_CAP, UP_CAP)
    # Zero width with non-zero leading dims must reshape via explicit product without failing on reshape(-1, 0).
    gu0 = torch.empty(3, 5, 0, dtype=torch.float32, requires_grad=True)
    out0 = _FusedPackedGLU.apply(gu0, combine)
    assert out0.shape == (3, 5, 0)
    out0.backward(torch.empty_like(out0))
    assert gu0.grad is not None and gu0.grad.shape == (3, 5, 0)

    g0 = torch.empty(3, 5, 0, dtype=torch.float32, requires_grad=True)
    u0 = torch.empty(3, 5, 0, dtype=torch.float32, requires_grad=True)
    sep0 = _FusedGLU.apply(g0, u0, combine)
    assert sep0.shape == (3, 5, 0)
    sep0.backward(torch.empty_like(sep0))
    assert g0.grad.shape == (3, 5, 0) and u0.grad.shape == (3, 5, 0)

    # Raw Triton backwards are first-order only (@once_differentiable): create_graph=True yields non-differentiable grad.
    gu = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    out = _FusedPackedGLU.apply(gu, combine)
    (grad_gu,) = torch.autograd.grad(out.sum(), gu, create_graph=True)
    assert not grad_gu.requires_grad

    g = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    u = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    sep = _FusedGLU.apply(g, u, combine)
    grad_g, grad_u = torch.autograd.grad(sep.sum(), (g, u), create_graph=True)
    assert not grad_g.requires_grad and not grad_u.requires_grad


def _run_all_triton_checks() -> list[str]:
    failures: list[str] = []

    def check(label: str, fn):
        try:
            fn()
        except Exception as exc:
            failures.append(f"{label}: {type(exc).__name__}: {exc}")

    with _interp_tanh_shim():
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
            for width in (0, 5, 64, 517):
                for n_rows in (0, 1, 13):
                    check(
                        f"sep_packed_{dtype}_w{width}_r{n_rows}",
                        lambda d=dtype, t=tol, w=width, r=n_rows: _check_separate_and_packed(d, t, w, r),
                    )
        check("extreme_tails_and_near_zero", _check_extreme_tails_and_near_zero)
        check("leading_dims_and_cropped_strides", _check_leading_dims_and_cropped_row_strides)
        check("zero_width_and_once_differentiable", _check_zero_width_and_once_differentiable)

    return failures


def test_softcapped_silu_double_gradcheck():
    gate, up = _probe_grid()
    gate = gate[:16].clone().requires_grad_(True)
    up = up[:16].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda g, u: _AnalyticalSoftcappedSwiGLU.apply(g, u, GATE_CAP, UP_CAP),
        (gate, up),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )


def test_eager_matches_upstream_bit_for_bit_across_dtypes():
    upstream = _upstream_module()
    gate64, up64 = _probe_grid()
    for dtype in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
        g = gate64.to(dtype)
        u = up64.to(dtype)
        got = softcapped_silu_mul_eager(g, u, GATE_CAP, UP_CAP)
        want = upstream(g, u)
        assert torch.equal(got, want), f"mismatch on {dtype}"


def test_input_validation_odd_width_rank_broadcast_and_caps(monkeypatch):
    combine = GluCombine.softcapped_silu(GATE_CAP, UP_CAP)

    # Odd width rejected on both eager and fused packed entry points (and directly on _FusedPackedGLU).
    for shape in ((4, 1), (2, 3, 7), (1,)):
        odd = torch.randn(*shape)
        with pytest.raises(ValueError, match="even last dimension"):
            combine.packed(odd)
        with pytest.raises(ValueError, match="even last dimension"):
            combine.packed(odd.as_subclass(CudaLike))
        with pytest.raises(ValueError, match="even last dimension"):
            _FusedPackedGLU.apply(odd, combine)

    # Zero-rank scalar rejected.
    scalar = torch.tensor(1.0)
    with pytest.raises(ValueError, match="at least 1 dimension"):
        combine.packed(scalar)
    with pytest.raises(ValueError, match="at least 1 dimension"):
        _FusedGLU.apply(scalar, scalar, combine)

    # Zero width works cleanly on eager packed path too.
    z = torch.empty(3, 5, 0, dtype=torch.float32, requires_grad=True)
    z_out = combine.packed(z)
    assert z_out.shape == (3, 5, 0)
    z_out.backward(torch.empty_like(z_out))
    assert z.grad is not None and z.grad.shape == (3, 5, 0)

    # Separate fused entry rejects mismatched shapes directly, while GluCombine.__call__ falls back to eager for broadcast.
    g_bcast = torch.randn(4, 1)
    u_bcast = torch.randn(4, 8)
    with pytest.raises(ValueError, match="equal shapes"):
        _FusedGLU.apply(g_bcast, u_bcast, combine)

    calls = []

    class _Spy:
        @staticmethod
        def apply(*args):
            calls.append(args)
            raise AssertionError("fused kernel should not run on broadcast or fp64 softcapped inputs")

    monkeypatch.setattr(fused_glu, "_FusedGLU", _Spy)
    out_bcast = combine(g_bcast.as_subclass(CudaLike), u_bcast.as_subclass(CudaLike))
    assert calls == []
    torch.testing.assert_close(
        out_bcast.as_subclass(torch.Tensor), softcapped_silu_mul_eager(g_bcast, u_bcast, GATE_CAP, UP_CAP)
    )

    # Device mismatch rejected.
    with pytest.raises(ValueError, match="share one device"):
        combine(torch.randn(4, 8), torch.empty(4, 8, device="meta"))
    with pytest.raises(ValueError, match="share one device"):
        _FusedGLU.apply(torch.randn(4, 8), torch.empty(4, 8, device="meta"), combine)

    # Non-positive, non-finite, out-of-fp32-range, and bool caps rejected.
    for bad in (0.0, -1.0, float("nan"), float("inf"), float("-inf"), 1e300, 1e-50, True, False):
        with pytest.raises(ValueError, match="positive softcaps"):
            GluCombine.softcapped_silu(bad, UP_CAP)
        with pytest.raises(ValueError, match="positive softcaps"):
            GluCombine.softcapped_silu(GATE_CAP, bad)


def test_dispatch_uses_fused_path_on_cuda_and_eager_when_disabled(monkeypatch):
    combine = GluCombine.softcapped_silu(GATE_CAP, UP_CAP)
    assert combine.name == "softcapped_silu"
    calls = []

    class _Spy:
        @staticmethod
        def apply(gate_up, c):
            calls.append(c)
            w = gate_up.shape[-1] // 2
            raw = gate_up.as_subclass(torch.Tensor)
            return softcapped_silu_mul_eager(raw[..., :w], raw[..., w:], c.gate_softcap, c.up_softcap)

    monkeypatch.setattr(fused_glu, "_FusedPackedGLU", _Spy)
    x = torch.randn(4, 16)
    combine.packed(x.as_subclass(CudaLike))
    assert calls == [combine]

    # Unsupported fp64 on softcapped falls back to eager (matching upstream fp32 compute).
    calls.clear()
    x64 = x.double()
    out64 = combine.packed(x64.as_subclass(CudaLike))
    assert calls == []
    assert torch.equal(out64.as_subclass(torch.Tensor), _upstream_module()(*x64.chunk(2, dim=-1)))

    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    calls.clear()
    out = combine.packed(x.as_subclass(CudaLike))
    assert calls == []
    torch.testing.assert_close(out, softcapped_silu_mul_eager(*x.chunk(2, dim=-1), GATE_CAP, UP_CAP))


def test_resolver_accepts_genuine_inkling2_activation_and_rejects_modified():
    genuine = _upstream_module(GATE_CAP, UP_CAP)
    resolved = resolve_softcapped_glu_mul(genuine)
    assert resolved == GluCombine.softcapped_silu(GATE_CAP, UP_CAP)

    # Even a custom module whose FP32 behavior matches the probe bit-for-bit (but differs on bf16) MUST be rejected.
    class _DtypeDependentMimic(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_softcap = SimpleNamespace(softcap=GATE_CAP)
            self.up_softcap = SimpleNamespace(softcap=UP_CAP)

        def forward(self, gate, up):
            if gate.dtype == torch.float32:
                return softcapped_silu_mul_eager(gate, up, GATE_CAP, UP_CAP)
            return gate * up

    mimic = _DtypeDependentMimic()
    fallback_mimic = resolve_softcapped_glu_mul(mimic)
    assert not isinstance(fallback_mimic, GluCombine)
    assert fallback_mimic == mimic.forward

    # Subclass of Inkling2SoftcappedSwiGLU is rejected.
    class _Subclass(Inkling2SoftcappedSwiGLU):
        pass

    sub = _Subclass(SimpleNamespace(mlp_gate_softcap=GATE_CAP, mlp_up_softcap=UP_CAP))
    assert resolve_softcapped_glu_mul(sub) == sub.forward

    # Genuine instance with non-finite cap, attached hook, or instance-patched forward is rejected.
    nan_mod = _upstream_module(float("nan"), UP_CAP)
    assert resolve_softcapped_glu_mul(nan_mod) == nan_mod.forward

    inf_mod = _upstream_module(GATE_CAP, float("inf"))
    assert resolve_softcapped_glu_mul(inf_mod) == inf_mod.forward

    hooked = _upstream_module(GATE_CAP, UP_CAP)
    hooked.register_forward_hook(lambda m, inp, out: out)
    assert resolve_softcapped_glu_mul(hooked) == hooked.forward

    child_hooked = _upstream_module(GATE_CAP, UP_CAP)
    child_hooked.gate_softcap.register_forward_hook(lambda m, inp, out: out)
    assert resolve_softcapped_glu_mul(child_hooked) == child_hooked.forward

    patched = _upstream_module(GATE_CAP, UP_CAP)
    patched.forward = lambda g, u: g * u
    assert resolve_softcapped_glu_mul(patched) is patched.forward

    # Class-patched forward (including one diverging only in bf16) must also be rejected.
    orig_cls_forward = Inkling2SoftcappedSwiGLU.forward
    try:

        def bf16_only_patch(self, gate, up):
            if gate.dtype == torch.bfloat16:
                return gate * up * 2.0
            return orig_cls_forward(self, gate, up)

        Inkling2SoftcappedSwiGLU.forward = bf16_only_patch
        cls_patched = _upstream_module(GATE_CAP, UP_CAP)
        assert resolve_softcapped_glu_mul(cls_patched) == cls_patched.forward
    finally:
        Inkling2SoftcappedSwiGLU.forward = orig_cls_forward

    orig_cap_forward = Inkling2Softcap.forward
    try:

        def cap_patch(self, x):
            return orig_cap_forward(self, x) if x.dtype == torch.float32 else x

        Inkling2Softcap.forward = cap_patch
        cap_patched = _upstream_module(GATE_CAP, UP_CAP)
        assert resolve_softcapped_glu_mul(cap_patched) == cap_patched.forward
    finally:
        Inkling2Softcap.forward = orig_cap_forward


if _INTERPRET:

    @pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
    @pytest.mark.parametrize("width", [0, 5, 64, 517])
    @pytest.mark.parametrize("n_rows", [0, 1, 13])
    def test_triton_separate_and_packed_match_upstream_fwd_and_bwd(dtype, tol, width, n_rows):
        _check_separate_and_packed(dtype, tol, width, n_rows)

    def test_triton_handles_extreme_tails_and_near_zero_without_nan():
        _check_extreme_tails_and_near_zero()

    def test_triton_preserves_leading_dims_and_cropped_row_strides():
        _check_leading_dims_and_cropped_row_strides()

    def test_triton_zero_width_and_once_differentiable():
        _check_zero_width_and_once_differentiable()

else:

    def test_triton_interpreter_full_matrix_in_subprocess():
        probe = (
            "import os\n"
            'os.environ["TRITON_INTERPRET"] = "1"\n'
            "from tests.cpu.kernels.test_softcapped_glu import _run_all_triton_checks\n"
            f"print({_MARKER!r} + '|'.join(_run_all_triton_checks()))\n"
        )
        findings = probe_findings(probe, _MARKER)
        assert findings == [], "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

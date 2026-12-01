#!/usr/bin/env python
"""Tests for ``halo/kernels/block_residual.py``: double-precision gradcheck of the analytical backward, Triton
forward/backward parity under ``TRITON_INTERPRET=1`` against upstream SDPA and Halo's matmul patch across query
counts, finished-block counts, mixed dtypes, non-power-of-two widths, non-contiguous layouts, frozen vs trainable
queries, zero-token inputs, inactive-slot NaN isolation, ``S_fin=0`` query-NaN isolation, large finite-input
stability (``x=1e18, q=1e21``), AMP autocast parity, saved-tensor memory invariants, and offline Hopper/Blackwell
Triton compilation."""

from types import SimpleNamespace

import pytest
import torch
import triton
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import block_residual
from halo.kernels.block_residual import (
    _FusedBlockAttentionResidual,
    block_attention_residual_eager,
    fused_block_attention_residual,
)
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
)
from tests.common.repo import probe_findings

_INTERPRET = bool(triton.knobs.runtime.interpret)
_MARKER = "BLOCK_RESIDUAL_INTERP_FAILURES:"
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


class _AnalyticalBlockResidual(torch.autograd.Function):
    """Exact double-precision reference implementing the closed-form backward equations."""

    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float):
        hidden = partial.shape[-1]
        scale = hidden**-0.5
        stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2)
        inv_rms = torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + eps)
        normed = stacked * inv_rms
        q2d = query.reshape(-1, hidden)
        logits = (normed @ q2d.T) * scale
        probs = logits.softmax(dim=-2)  # [..., S, A]
        out = probs.transpose(-1, -2) @ normed  # [..., A, D]
        ctx.save_for_backward(stacked, normed, inv_rms, probs, out, q2d)
        ctx.s_fin = block_states.shape[-2]
        ctx.query_shape = tuple(query.shape)
        ctx.scale = scale
        return out.unbind(-2)

    @staticmethod
    def backward(ctx, *grad_outputs):
        stacked, normed, inv_rms, probs, out, q2d = ctx.saved_tensors
        scale = ctx.scale
        grad_out = torch.stack(grad_outputs, dim=-2)  # [..., A, D]

        # dot[..., s, a] = g_a . (n_s - y_a)
        diff = normed.unsqueeze(-2) - out.unsqueeze(-3)  # [..., S, A, D]
        dot = (grad_out.unsqueeze(-3) * diff).sum(dim=-1)  # [..., S, A]
        dl = probs * dot  # [..., S, A]

        # dn[..., s, d] = sum_a (p_{s,a} g_a + scale * dl_{s,a} q_a)
        dn = (probs @ grad_out) + (scale * dl) @ q2d  # [..., S, D]

        # Unweighted RMSNorm backward in normalized coordinates: dx = r * (dn - n * mean(n * dn))
        mean_n_dn = (normed * dn).mean(dim=-1, keepdim=True)
        dx = inv_rms * (dn - normed * mean_n_dn)

        # dq_a = scale * sum_{..., s} dl_{..., s, a} * n_{..., s}
        reduce_dims = tuple(range(dl.ndim - 1))
        dq = scale * (dl.unsqueeze(-1) * normed.unsqueeze(-2)).sum(dim=reduce_dims)
        dq = dq.reshape(ctx.query_shape)

        s_fin = ctx.s_fin
        dblock = dx[..., :s_fin, :]
        dpartial = dx[..., s_fin, :]
        return dblock, dpartial, dq, None


def _run_forward_backward(
    fn,
    block_states: torch.Tensor,
    partial: torch.Tensor,
    query: torch.Tensor,
    probes: tuple[torch.Tensor | None, ...],
    *,
    query_requires_grad: bool = True,
    block_requires_grad: bool = True,
    partial_requires_grad: bool = True,
):
    b = block_states.detach().clone().requires_grad_(block_requires_grad)
    p = partial.detach().clone().requires_grad_(partial_requires_grad)
    q = query.detach().clone().requires_grad_(query_requires_grad)
    outputs = fn(b, p, q)
    loss = sum((o * w).sum() for o, w in zip(outputs, probes, strict=True) if w is not None)
    loss.backward()
    return (
        tuple(o.detach() for o in outputs),
        None if b.grad is None else b.grad.detach().clone(),
        None if p.grad is None else p.grad.detach().clone(),
        None if q.grad is None else q.grad.detach().clone(),
    )


def _reference_call(reference_forward, block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor):
    num_queries = 1 if query.ndim == 1 else query.shape[0]
    module = Inkling2BlockAttentionResidual(
        SimpleNamespace(hidden_size=partial.shape[-1], _attn_implementation="eager"),
        num_queries=num_queries,
    )
    module._parameters["query"] = query
    return reference_forward(module, block_states, partial)


def _tolerances(block_dtype: torch.dtype, partial_dtype: torch.dtype, query_dtype: torch.dtype):
    all_fp32 = block_dtype == partial_dtype == query_dtype == torch.float32
    out_tol = (1e-5, 1e-5) if all_fp32 else (1e-4, 1e-4)
    b_tol = (1e-5, 1e-5) if block_dtype == torch.float32 else (2e-2, 2e-2)
    p_tol = (1e-5, 1e-5) if partial_dtype == torch.float32 else (2e-2, 2e-2)
    q_tol = (1e-5, 1e-5) if query_dtype == torch.float32 else (2e-2, 2e-2)
    return out_tol, b_tol, p_tol, q_tol


def _make_query(num_queries: int, hidden: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    shape = (hidden,) if num_queries == 1 else (num_queries, hidden)
    return torch.randn(shape, dtype=dtype, generator=gen)


def _assert_triton_matches_references(
    *,
    batch: int,
    seq: int,
    s_fin: int,
    hidden: int,
    num_queries: int,
    block_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    query_dtype: torch.dtype,
    query_requires_grad: bool = True,
    non_contiguous: bool = False,
    drop_query_grad_idx: int | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Runs the actual Triton kernels (under ``TRITON_INTERPRET=1``) and compares against both upstream SDPA and
    Halo's matmul patch, returning exact max absolute errors."""
    assert triton.knobs.runtime.interpret, "Triton interpreter must be active"
    gen = torch.Generator().manual_seed(seed)

    if non_contiguous:
        raw_b = torch.randn(batch, s_fin, seq * 2, hidden + 16, dtype=block_dtype, generator=gen)
        block_states = raw_b.transpose(1, 2)[:, ::2, :, :hidden]
        raw_p = torch.randn(batch, seq * 2, hidden + 16, dtype=partial_dtype, generator=gen)
        partial = raw_p[:, ::2, :hidden]
        if num_queries == 1:
            query = torch.randn(hidden * 2, dtype=query_dtype, generator=gen)[::2]
        else:
            query = torch.randn(num_queries, hidden * 2, dtype=query_dtype, generator=gen)[:, ::2]
        probes = tuple(
            None
            if i == drop_query_grad_idx
            else torch.randn(batch, seq * 2, hidden + 8, dtype=torch.float32, generator=gen)[:, ::2, :hidden]
            for i in range(num_queries)
        )
    else:
        block_states = torch.randn(batch, seq, s_fin, hidden, dtype=block_dtype, generator=gen)
        partial = torch.randn(batch, seq, hidden, dtype=partial_dtype, generator=gen)
        query = _make_query(num_queries, hidden, query_dtype, seed + 17)
        probes = tuple(
            None if i == drop_query_grad_idx else torch.randn(batch, seq, hidden, dtype=torch.float32, generator=gen)
            for i in range(num_queries)
        )

    triton_res = _run_forward_backward(
        lambda b, p, q: fused_block_attention_residual(b, p, q),
        block_states,
        partial,
        query,
        probes,
        query_requires_grad=query_requires_grad,
    )
    patch_res = _run_forward_backward(
        lambda b, p, q: _reference_call(_block_attention_residual_forward, b, p, q),
        block_states,
        partial,
        query,
        probes,
        query_requires_grad=query_requires_grad,
    )
    upstream_res = _run_forward_backward(
        lambda b, p, q: _reference_call(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, b, p, q),
        block_states,
        partial,
        query,
        probes,
        query_requires_grad=query_requires_grad,
    )

    out_tol, b_tol, p_tol, q_tol = _tolerances(block_dtype, partial_dtype, query_dtype)
    errors = {"out": 0.0, "dblock": 0.0, "dpartial": 0.0, "dquery": 0.0}

    got_outs, got_db, got_dp, got_dq = triton_res
    assert len(got_outs) == num_queries
    for o in got_outs:
        assert o.dtype == torch.float32
        assert o.shape == (batch, seq, hidden)
    assert got_db.dtype == block_dtype and got_db.shape == (batch, seq, s_fin, hidden)
    assert got_dp.dtype == partial_dtype and got_dp.shape == (batch, seq, hidden)
    if query_requires_grad:
        assert got_dq is not None and got_dq.dtype == query_dtype and got_dq.shape == query.shape
        if s_fin == 0:
            assert torch.equal(got_dq, torch.zeros_like(got_dq))
    else:
        assert got_dq is None

    for ref_name, (ref_outs, ref_db, ref_dp, ref_dq) in (("patch", patch_res), ("upstream", upstream_res)):
        for idx, (got_o, ref_o) in enumerate(zip(got_outs, ref_outs, strict=True)):
            errors["out"] = max(errors["out"], (got_o - ref_o).abs().max().item())
            torch.testing.assert_close(got_o, ref_o, rtol=out_tol[0], atol=out_tol[1], msg=f"{ref_name} out[{idx}]")
        if s_fin > 0:
            errors["dblock"] = max(errors["dblock"], (got_db.float() - ref_db.float()).abs().max().item())
            torch.testing.assert_close(
                got_db.float(), ref_db.float(), rtol=b_tol[0], atol=b_tol[1], msg=f"{ref_name} dblock"
            )
        errors["dpartial"] = max(errors["dpartial"], (got_dp.float() - ref_dp.float()).abs().max().item())
        torch.testing.assert_close(
            got_dp.float(), ref_dp.float(), rtol=p_tol[0], atol=p_tol[1], msg=f"{ref_name} dpartial"
        )
        if query_requires_grad:
            assert ref_dq is not None
            errors["dquery"] = max(errors["dquery"], (got_dq.float() - ref_dq.float()).abs().max().item())
            torch.testing.assert_close(
                got_dq.float(), ref_dq.float(), rtol=q_tol[0], atol=q_tol[1], msg=f"{ref_name} dquery"
            )

    return errors


def _check_inactive_none_grad_outputs_with_nan_query() -> None:
    """With ``set_materialize_grads(False)``, unused outputs pass ``None`` into backward; NaNs in those inactive query
    slots must never contaminate ``dblock``, ``dpartial``, or active ``dquery`` rows."""
    assert triton.knobs.runtime.interpret
    for s_fin in (4, 10):
        gen = torch.Generator().manual_seed(300 + s_fin)
        block_states = torch.randn(2, 5, s_fin, 96, dtype=torch.float32, generator=gen)
        partial = torch.randn(2, 5, 96, dtype=torch.float32, generator=gen)
        q_clean = torch.randn(3, 96, dtype=torch.float32, generator=gen)
        q_nan = q_clean.clone()
        q_nan[1] = float("nan")
        probes = (
            torch.randn(2, 5, 96, dtype=torch.float32, generator=gen),
            None,
            torch.randn(2, 5, 96, dtype=torch.float32, generator=gen),
        )

        # Verify grad_outputs[1] actually arrives as None (not materialized zeros) and produces bit-exact grads.
        seen_none: list[bool] = []
        orig_bwd = _FusedBlockAttentionResidual.backward

        def _spy_bwd(ctx, *grad_outputs):
            seen_none.append(grad_outputs[1] is None)
            return orig_bwd(ctx, *grad_outputs)

        _FusedBlockAttentionResidual.backward = staticmethod(_spy_bwd)
        try:
            got = _run_forward_backward(fused_block_attention_residual, block_states, partial, q_nan, probes)
            ref = _run_forward_backward(fused_block_attention_residual, block_states, partial, q_clean, probes)
            # Also check frozen inputs (only query requires grad).
            got_q_only = _run_forward_backward(
                fused_block_attention_residual,
                block_states,
                partial,
                q_nan,
                probes,
                block_requires_grad=False,
                partial_requires_grad=False,
                query_requires_grad=True,
            )
        finally:
            _FusedBlockAttentionResidual.backward = staticmethod(orig_bwd)

        assert seen_none == [True, True, True], f"expected None grad_output[1], got {seen_none}"
        assert got[0][0].isfinite().all() and got[0][2].isfinite().all()
        assert got[1].isfinite().all() and got[2].isfinite().all() and got[3].isfinite().all()
        assert torch.equal(got[1], ref[1])
        assert torch.equal(got[2], ref[2])
        assert torch.equal(got[3], ref[3])
        assert torch.equal(got[3][1], torch.zeros(96, dtype=torch.float32))
        assert got_q_only[1] is None and got_q_only[2] is None
        assert torch.equal(got_q_only[3], ref[3])


def _check_single_source_nan_query_isolation(use_fused: bool) -> None:
    """When ``S_fin == 0``, forward and backward must never read ``query``: a NaN query still gives finite outputs,
    finite ``dpartial``, and exact zero ``dquery``."""
    fn = fused_block_attention_residual if use_fused else block_attention_residual_eager
    for num_queries, drop_idx in ((1, None), (3, None), (3, 1)):
        gen = torch.Generator().manual_seed(400 + num_queries)
        block_states = torch.empty(2, 5, 0, 96, dtype=torch.float32)
        partial = torch.randn(2, 5, 96, dtype=torch.float32, generator=gen)
        q_shape = (96,) if num_queries == 1 else (num_queries, 96)
        q_nan = torch.full(q_shape, float("nan"), dtype=torch.float32)
        q_clean = torch.randn(q_shape, dtype=torch.float32, generator=gen)
        probes = tuple(
            None if i == drop_idx else torch.randn(2, 5, 96, dtype=torch.float32, generator=gen)
            for i in range(num_queries)
        )

        got = _run_forward_backward(fn, block_states, partial, q_nan, probes)
        ref = _run_forward_backward(
            block_attention_residual_eager,
            block_states.double(),
            partial.double(),
            q_clean.double(),
            tuple(None if w is None else w.double() for w in probes),
        )
        for go, ro in zip(got[0], ref[0], strict=True):
            assert go.isfinite().all()
            torch.testing.assert_close(go, ro.float(), rtol=1e-5, atol=1e-5)
        assert got[2].isfinite().all()
        torch.testing.assert_close(got[2], ref[2].float(), rtol=1e-5, atol=1e-5)
        assert torch.equal(got[3], torch.zeros_like(q_nan))


def _check_large_finite_inputs_no_overflow() -> None:
    """Large finite inputs (``x ~ 1e18``, ``q ~ 1e21``) must stay finite and match fp64 normalize-first oracle in
    forward and backward across inline, tiled, and single-source paths."""
    assert triton.knobs.runtime.interpret
    for s_fin in (0, 3, 10):
        # Constant x=1e18, q=1e21 (exact case from audit) + varied signs/magnitudes around 1e18/1e21.
        b_const = torch.full((1, 4, s_fin, 96), 1e18, dtype=torch.float32)
        p_const = torch.full((1, 4, 96), 1e18, dtype=torch.float32)
        q_const = torch.full((3, 96), 1e21, dtype=torch.float32)
        probes_c = tuple(torch.ones(1, 4, 96, dtype=torch.float32) for _ in range(3))

        got_c = _run_forward_backward(fused_block_attention_residual, b_const, p_const, q_const, probes_c)
        for o in got_c[0]:
            assert o.isfinite().all()
            torch.testing.assert_close(o, torch.ones_like(o), rtol=1e-5, atol=1e-5)
        assert got_c[1].isfinite().all() and got_c[2].isfinite().all() and got_c[3].isfinite().all()

        # Non-constant ~1e18 inputs with moderate queries (~1.0) so softmax Jacobian and RMSNorm projection are both live,
        # plus ~1e21 queries verifying no pre-normalization x*q overflow.
        gen = torch.Generator().manual_seed(500 + s_fin)
        b_var = (torch.randn(2, 4, s_fin, 96, dtype=torch.float32, generator=gen) + 2.0) * 1e18
        p_var = (torch.randn(2, 4, 96, dtype=torch.float32, generator=gen) + 2.0) * 1e18
        probes = tuple(torch.randn(2, 4, 96, dtype=torch.float32, generator=gen) for _ in range(3))

        for q_scale in (1.0, 1e21):
            q_var = torch.randn(3, 96, dtype=torch.float32, generator=gen) * q_scale
            got = _run_forward_backward(fused_block_attention_residual, b_var, p_var, q_var, probes)
            ref = _run_forward_backward(
                block_attention_residual_eager,
                b_var.double(),
                p_var.double(),
                q_var.double(),
                tuple(w.double() for w in probes),
            )
            for go, ro in zip(got[0], ref[0], strict=True):
                assert go.isfinite().all()
                torch.testing.assert_close(go, ro.float(), rtol=1e-4, atol=1e-4)
            assert got[1].isfinite().all() and got[2].isfinite().all() and got[3].isfinite().all()
            if s_fin > 0:
                torch.testing.assert_close(got[1], ref[1].float(), rtol=1e-4, atol=1e-22)
            torch.testing.assert_close(got[2], ref[2].float(), rtol=1e-4, atol=1e-22)
            torch.testing.assert_close(got[3], ref[3].float(), rtol=1e-4, atol=1e-4)


def _check_autocast_parity() -> None:
    """Under BF16 autocast during forward, toggling ``HALO_FUSED_BLOCK_RESIDUAL`` must keep FP32 outputs and gradients
    identical (backward runs outside autocast per PyTorch AMP contract)."""
    gen = torch.Generator().manual_seed(600)
    b = torch.randn(2, 5, 3, 96, dtype=torch.bfloat16, generator=gen)
    p = torch.randn(2, 5, 96, dtype=torch.float32, generator=gen)
    q = torch.randn(3, 96, dtype=torch.float32, generator=gen)
    probes = tuple(torch.randn(2, 5, 96, dtype=torch.float32, generator=gen) for _ in range(3))

    def _amp_fwd_then_bwd(fn):
        bk = b.detach().clone().requires_grad_(True)
        pt = p.detach().clone().requires_grad_(True)
        qr = q.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            outs = fn(bk, pt, qr)
            loss = sum((o * w).sum() for o, w in zip(outs, probes, strict=True))
        loss.backward()
        return tuple(o.detach() for o in outs), bk.grad.clone(), pt.grad.clone(), qr.grad.clone()

    fused_res = _amp_fwd_then_bwd(fused_block_attention_residual)
    patch_res = _amp_fwd_then_bwd(lambda bk, pt, qr: _reference_call(_block_attention_residual_forward, bk, pt, qr))
    no_amp_res = _run_forward_backward(
        lambda bk, pt, qr: _reference_call(_block_attention_residual_forward, bk, pt, qr), b, p, q, probes
    )

    for res in (fused_res, patch_res):
        for o in res[0]:
            assert o.dtype == torch.float32
        for go, ro in zip(res[0], no_amp_res[0], strict=True):
            torch.testing.assert_close(go, ro, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(res[1].float(), no_amp_res[1].float(), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(res[2], no_amp_res[2], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(res[3], no_amp_res[3], rtol=1e-4, atol=1e-4)


def _run_all_triton_checks() -> list[str]:
    """Runs the full Triton-interpreter parity suite and returns a list of failure descriptions."""
    failures: list[str] = []

    def check(label: str, fn):
        try:
            fn()
        except Exception as exc:
            failures.append(f"{label}: {type(exc).__name__}: {exc}")

    # Core matrix: num_queries in (1, 3, 4), S_fin in (0, 1, 2, 8), mixed & uniform dtypes.
    for num_queries in (1, 3, 4):
        for s_fin in (0, 1, 2, 8):
            for dtype_tag, (bd, pd, qd) in (
                ("fp32", (torch.float32, torch.float32, torch.float32)),
                ("bf16_fp32", (torch.bfloat16, torch.float32, torch.float32)),
                ("bf16", (torch.bfloat16, torch.bfloat16, torch.bfloat16)),
            ):
                check(
                    f"q={num_queries}_s={s_fin}_{dtype_tag}",
                    lambda nq=num_queries, sf=s_fin, b=bd, p=pd, q=qd: _assert_triton_matches_references(
                        batch=2,
                        seq=7,
                        s_fin=sf,
                        hidden=96,
                        num_queries=nq,
                        block_dtype=b,
                        partial_dtype=p,
                        query_dtype=q,
                        seed=nq * 100 + sf,
                    ),
                )

    # Query count 2, non-power-of-two widths (96, 128, 192), T=1, tiled S_fin > _INLINE_MAX_S_FIN.
    for hidden in (96, 128, 192):
        check(
            f"width_{hidden}",
            lambda h=hidden: _assert_triton_matches_references(
                batch=2,
                seq=7,
                s_fin=3,
                hidden=h,
                num_queries=2,
                block_dtype=torch.bfloat16,
                partial_dtype=torch.float32,
                query_dtype=torch.float32,
                seed=h,
            ),
        )
    check(
        "seq_len_1",
        lambda: _assert_triton_matches_references(
            batch=1,
            seq=1,
            s_fin=4,
            hidden=96,
            num_queries=3,
            block_dtype=torch.float32,
            partial_dtype=torch.float32,
            query_dtype=torch.float32,
            seed=41,
        ),
    )
    check(
        "tiled_s_fin_10",
        lambda: _assert_triton_matches_references(
            batch=2,
            seq=5,
            s_fin=10,
            hidden=96,
            num_queries=3,
            block_dtype=torch.float32,
            partial_dtype=torch.float32,
            query_dtype=torch.float32,
            seed=42,
        ),
    )

    # Non-contiguous inputs and frozen query.
    for q_grad in (False, True):
        check(
            f"noncontig_qgrad={q_grad}",
            lambda qg=q_grad: _assert_triton_matches_references(
                batch=2,
                seq=7,
                s_fin=3,
                hidden=96,
                num_queries=3,
                block_dtype=torch.bfloat16,
                partial_dtype=torch.float32,
                query_dtype=torch.float32,
                query_requires_grad=qg,
                non_contiguous=True,
                seed=77 + int(qg),
            ),
        )

    # Partial grad_outputs (one query unused in loss).
    check(
        "partial_grad_outputs",
        lambda: _assert_triton_matches_references(
            batch=2,
            seq=5,
            s_fin=4,
            hidden=96,
            num_queries=3,
            block_dtype=torch.float32,
            partial_dtype=torch.float32,
            query_dtype=torch.float32,
            drop_query_grad_idx=1,
            seed=88,
        ),
    )

    # Hardening regressions: inactive None grads with NaN, S_fin=0 with NaN query, x=1e18/q=1e21, autocast parity.
    check("inactive_none_grad_outputs_nan", _check_inactive_none_grad_outputs_with_nan_query)
    check("single_source_nan_query_fused", lambda: _check_single_source_nan_query_isolation(use_fused=True))
    check("large_finite_inputs_no_overflow", _check_large_finite_inputs_no_overflow)
    check("autocast_parity", _check_autocast_parity)

    # Multi-chunk dquery reduction (uneven chunks: 14 tokens over 3 target chunks -> 5 + 5 + 4).
    def _multi_chunk_dquery():
        orig = block_residual._DQUERY_TARGET_CHUNKS
        block_residual._DQUERY_TARGET_CHUNKS = 3
        try:
            _assert_triton_matches_references(
                batch=2,
                seq=7,
                s_fin=4,
                hidden=96,
                num_queries=4,
                block_dtype=torch.float32,
                partial_dtype=torch.float32,
                query_dtype=torch.float32,
                seed=99,
            )
        finally:
            block_residual._DQUERY_TARGET_CHUNKS = orig

    check("multi_chunk_dquery", _multi_chunk_dquery)

    # Zero-token edge case.
    def _zero_tokens():
        b = torch.randn(2, 0, 3, 96, dtype=torch.bfloat16, requires_grad=True)
        p = torch.randn(2, 0, 96, dtype=torch.float32, requires_grad=True)
        q = torch.randn(3, 96, dtype=torch.float32, requires_grad=True)
        outs = fused_block_attention_residual(b, p, q)
        assert len(outs) == 3 and all(o.shape == (2, 0, 96) and o.dtype == torch.float32 for o in outs)
        sum(o.sum() for o in outs).backward()
        assert b.grad.shape == b.shape and b.grad.dtype == b.dtype
        assert p.grad.shape == p.shape and p.grad.dtype == p.dtype
        assert torch.equal(q.grad, torch.zeros_like(q))

    check("zero_tokens", _zero_tokens)

    # Saved-tensors memory invariant: no fp32 [..., S, D] plane held for backward.
    def _saved_tensors():
        b = torch.randn(2, 7, 8, 96, dtype=torch.bfloat16, requires_grad=True)
        p = torch.randn(2, 7, 96, dtype=torch.float32, requires_grad=True)
        q = torch.randn(3, 96, dtype=torch.float32, requires_grad=True)
        saved: list[torch.Tensor] = []

        def pack(t):
            saved.append(t)
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            outs = fused_block_attention_residual(b, p, q)
        fp32_stacked = [
            tuple(t.shape)
            for t in saved
            if t.dtype == torch.float32 and t.ndim >= 3 and t.shape[-2] == 9 and t.shape[-1] == 96
        ]
        assert not fp32_stacked, f"fp32 stacked source plane saved for backward: {fp32_stacked}"
        sum(o.sum() for o in outs).backward()

    check("saved_tensors_no_fp32_stack", _saved_tensors)

    return failures


@pytest.mark.parametrize("num_queries", [1, 3, 4])
@pytest.mark.parametrize("s_fin", [0, 1, 2, 4])
def test_gradcheck_analytical_reference(num_queries, s_fin):
    """Double-precision finite-difference gradcheck on the exact analytical forward/backward equations."""
    torch.manual_seed(num_queries * 10 + s_fin)
    hidden = 12
    block_states = torch.randn(2, 3, s_fin, hidden, dtype=torch.float64, requires_grad=True)
    partial = torch.randn(2, 3, hidden, dtype=torch.float64, requires_grad=True)
    q_shape = (hidden,) if num_queries == 1 else (num_queries, hidden)
    query = torch.randn(q_shape, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda b, p, q: _AnalyticalBlockResidual.apply(b, p, q, 1e-6),
        (block_states, partial, query),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # Also verify exact agreement between analytical backward and PyTorch autograd in fp64.
    probes = tuple(torch.randn(2, 3, hidden, dtype=torch.float64) for _ in range(num_queries))
    ana = _run_forward_backward(
        lambda b, p, q: _AnalyticalBlockResidual.apply(b, p, q, 1e-6), block_states, partial, query, probes
    )
    ref = _run_forward_backward(
        lambda b, p, q: block_attention_residual_eager(b, p, q, eps=1e-6), block_states, partial, query, probes
    )
    for got_o, want_o in zip(ana[0], ref[0], strict=True):
        torch.testing.assert_close(got_o, want_o, rtol=1e-12, atol=1e-12)
    for got_g, want_g in zip(ana[1:], ref[1:], strict=True):
        torch.testing.assert_close(got_g, want_g, rtol=1e-12, atol=1e-12)
    if s_fin == 0:
        assert torch.equal(ana[3], torch.zeros_like(query))
        assert ana[2].abs().max().item() > 0.0


@pytest.mark.parametrize("num_queries", [1, 3, 4])
@pytest.mark.parametrize("s_fin", [0, 1, 2, 8])
def test_eager_reference_matches_upstream_and_patch(num_queries, s_fin):
    torch.manual_seed(num_queries * 100 + s_fin)
    hidden = 96
    block_states = torch.randn(2, 7, s_fin, hidden, dtype=torch.bfloat16)
    partial = torch.randn(2, 7, hidden, dtype=torch.float32)
    query = _make_query(num_queries, hidden, torch.float32, num_queries * 10 + s_fin)
    probes = tuple(torch.randn(2, 7, hidden) for _ in range(num_queries))

    eager = _run_forward_backward(
        lambda b, p, q: block_attention_residual_eager(b, p, q), block_states, partial, query, probes
    )
    patch = _run_forward_backward(
        lambda b, p, q: _reference_call(_block_attention_residual_forward, b, p, q),
        block_states,
        partial,
        query,
        probes,
    )
    upstream = _run_forward_backward(
        lambda b, p, q: _reference_call(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, b, p, q),
        block_states,
        partial,
        query,
        probes,
    )
    for ref in (patch, upstream):
        for got_o, want_o in zip(eager[0], ref[0], strict=True):
            torch.testing.assert_close(got_o, want_o, rtol=1e-5, atol=1e-5)
        if s_fin > 0:
            torch.testing.assert_close(eager[1].float(), ref[1].float(), rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(eager[2], ref[2], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(eager[3], ref[3], rtol=1e-5, atol=1e-5)


def test_eager_single_source_nan_query_and_autocast_contract():
    """Both eager and family patch isolate ``S_fin == 0`` from ``NaN`` in ``query`` and keep FP32 under autocast."""
    _check_single_source_nan_query_isolation(use_fused=False)

    # Family patch also matches the same S_fin=0 policy and FP32 autocast contract.
    gen = torch.Generator().manual_seed(610)
    b0 = torch.empty(2, 4, 0, 96, dtype=torch.float32)
    p0 = torch.randn(2, 4, 96, dtype=torch.float32, generator=gen)
    q_nan = torch.full((3, 96), float("nan"), dtype=torch.float32)
    probes = tuple(torch.randn(2, 4, 96, dtype=torch.float32, generator=gen) for _ in range(3))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        res = _run_forward_backward(
            lambda bk, pt, qr: _reference_call(_block_attention_residual_forward, bk, pt, qr), b0, p0, q_nan, probes
        )
    assert all(o.dtype == torch.float32 and o.isfinite().all() for o in res[0])
    assert res[2].isfinite().all()
    assert torch.equal(res[3], torch.zeros_like(q_nan))

    # Multi-source under BF16 CPU autocast during forward stays bit-identical FP32 on the family fallback too.
    b3 = torch.randn(2, 4, 3, 96, dtype=torch.bfloat16, generator=gen)
    q_fin = torch.randn(3, 96, dtype=torch.float32, generator=gen)
    b3_amp, p0_amp, q_amp = (
        b3.clone().requires_grad_(True),
        p0.clone().requires_grad_(True),
        q_fin.clone().requires_grad_(True),
    )
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        amp_outs = _reference_call(_block_attention_residual_forward, b3_amp, p0_amp, q_amp)
        amp_loss = sum((o * w).sum() for o, w in zip(amp_outs, probes, strict=True))
    amp_loss.backward()
    amp_res = (tuple(o.detach() for o in amp_outs), b3_amp.grad.clone(), p0_amp.grad.clone(), q_amp.grad.clone())
    plain_res = _run_forward_backward(
        lambda bk, pt, qr: _reference_call(_block_attention_residual_forward, bk, pt, qr), b3, p0, q_fin, probes
    )
    for go, ro in zip(amp_res[0], plain_res[0], strict=True):
        assert go.dtype == torch.float32
        assert torch.equal(go, ro)
    assert torch.equal(amp_res[1], plain_res[1])
    assert torch.equal(amp_res[2], plain_res[2])
    assert torch.equal(amp_res[3], plain_res[3])


def test_env_flag_disables_fused_dispatch(monkeypatch):
    calls: list[int] = []
    orig_apply = _FusedBlockAttentionResidual.apply

    def spy_apply(*args):
        calls.append(1)
        return orig_apply(*args)

    monkeypatch.setattr(_FusedBlockAttentionResidual, "apply", staticmethod(spy_apply))
    monkeypatch.setattr(block_residual, "_FUSED_BLOCK_RESIDUAL_ENABLED", False)
    b = torch.randn(1, 3, 2, 64)
    p = torch.randn(1, 3, 64)
    q = torch.randn(64)
    outs = fused_block_attention_residual(b, p, q)
    assert not calls, "HALO_FUSED_BLOCK_RESIDUAL=0 still invoked the Triton autograd function"
    assert len(outs) == 1 and outs[0].shape == (1, 3, 64)


def test_invalid_inputs_raise():
    b = torch.randn(2, 4, 3, 64)
    p = torch.randn(2, 4, 64)
    q = torch.randn(3, 64)
    with pytest.raises(ValueError, match="one more dimension"):
        fused_block_attention_residual(p, p, q)
    with pytest.raises(ValueError, match="does not match"):
        fused_block_attention_residual(torch.randn(2, 5, 3, 64), p, q)
    with pytest.raises(ValueError, match="query must have shape"):
        fused_block_attention_residual(b, p, torch.randn(3, 32))
    with pytest.raises(ValueError, match="at least one query"):
        fused_block_attention_residual(b, p, torch.randn(0, 64))


def _compile_kernels_for_target(arch: int, num_queries: int) -> list[str]:
    """Offline compilation check for ``sm_<arch>`` without touching a GPU."""
    target = GPUTarget("cuda", arch, 32)
    ptr_types = {
        "block_ptr": "*bf16",
        "dblock_ptr": "*bf16",
        "partial_ptr": "*fp32",
        "dpartial_ptr": "*fp32",
        "query_ptr": "*fp32",
        "inv_rms_ptr": "*fp32",
        "probs_ptr": "*fp32",
        "logits_ptr": "*fp32",
        "out_ptr": "*fp32",
        "beta_dl_ptr": "*fp32",
        "coeff_ptr": "*fp32",
        "dq_partials_ptr": "*fp32",
        "g0_ptr": "*fp32",
        "g1_ptr": "*fp32",
        "g2_ptr": "*fp32",
        "g3_ptr": "*fp32",
    }
    float_args = {"eps", "scale"}
    specs = (
        (
            block_residual._block_res_scores_inline_kernel,
            {"A": num_queries, "BLOCK_S": block_residual._INLINE_MAX_S_FIN, "BLOCK_D": 128},
        ),
        (
            block_residual._block_res_scores_tiled_kernel,
            {"A": num_queries, "BLOCK_D": 128},
        ),
        (
            block_residual._block_res_accum_kernel,
            {"A": num_queries, "BLOCK_D": 512},
        ),
        (
            block_residual._block_res_bwd_reduce_kernel,
            {"A": num_queries, "BLOCK_S": block_residual._INLINE_MAX_S_FIN, "BLOCK_D": 128},
        ),
        (
            block_residual._block_res_bwd_dx_dq_kernel,
            {"A": num_queries, "BLOCK_D": 512, "WRITE_DQUERY": True},
        ),
        (
            block_residual._block_res_bwd_dx_dq_kernel,
            {"A": num_queries, "BLOCK_D": 512, "WRITE_DQUERY": False},
        ),
    )
    findings: list[str] = []
    for kernel, constexprs in specs:
        signature = {
            name: "constexpr" if name in constexprs else ptr_types.get(name, "fp32" if name in float_args else "i32")
            for name in kernel.arg_names
        }
        asm = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target).asm
        if f'ttg.target = "cuda:{arch}"' not in asm["ttgir"]:
            findings.append(f"{kernel.__name__} did not compile for sm_{arch} (A={num_queries})")
    return findings


if not _INTERPRET:

    @pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm_{t.arch}")
    @pytest.mark.parametrize("num_queries", [1, 3, 4])
    def test_triton_kernels_compile_for_hopper_and_blackwell(target, num_queries):
        """Offline compilation check for H200 (sm_90), B200 (sm_100), and B300 (sm_103) without touching a GPU."""
        assert _compile_kernels_for_target(target.arch, num_queries) == []

else:

    def test_triton_kernels_compile_for_hopper_and_blackwell():
        """Runs offline GPU compilation in a fresh process so Triton's interpreter patches stay isolated."""
        compile_marker = "BLOCK_RESIDUAL_COMPILE_FAILURES:"
        probe = (
            "import os\n"
            'os.environ["TRITON_INTERPRET"] = "0"\n'
            "from tests.cpu.kernels.test_block_residual import _compile_kernels_for_target\n"
            "findings = [\n"
            "    msg\n"
            "    for arch in (90, 100, 103)\n"
            "    for nq in (1, 3, 4)\n"
            "    for msg in _compile_kernels_for_target(arch, nq)\n"
            "]\n"
            f"print({compile_marker!r} + '|'.join(findings))\n"
        )
        assert probe_findings(probe, compile_marker) == []


if _INTERPRET:

    @pytest.mark.parametrize("num_queries", [1, 3, 4])
    @pytest.mark.parametrize("s_fin", [0, 1, 2, 8])
    @pytest.mark.parametrize(
        ("block_dtype", "partial_dtype", "query_dtype"),
        [
            pytest.param(torch.float32, torch.float32, torch.float32, id="all-fp32"),
            pytest.param(torch.bfloat16, torch.float32, torch.float32, id="bf16-fin-fp32-part"),
            pytest.param(torch.bfloat16, torch.bfloat16, torch.bfloat16, id="all-bf16"),
            pytest.param(torch.float16, torch.float32, torch.float32, id="fp16-fin-fp32-part"),
        ],
    )
    def test_triton_fwd_bwd_matches_references(num_queries, s_fin, block_dtype, partial_dtype, query_dtype):
        _assert_triton_matches_references(
            batch=2,
            seq=7,
            s_fin=s_fin,
            hidden=96,
            num_queries=num_queries,
            block_dtype=block_dtype,
            partial_dtype=partial_dtype,
            query_dtype=query_dtype,
            seed=num_queries * 100 + s_fin,
        )

    @pytest.mark.parametrize("hidden", [96, 128, 192])
    def test_triton_non_power_of_two_widths(hidden):
        _assert_triton_matches_references(
            batch=2,
            seq=7,
            s_fin=3,
            hidden=hidden,
            num_queries=2,
            block_dtype=torch.bfloat16,
            partial_dtype=torch.float32,
            query_dtype=torch.float32,
            seed=hidden,
        )

    @pytest.mark.parametrize("query_requires_grad", [False, True], ids=["frozen-query", "trainable-query"])
    @pytest.mark.parametrize("non_contiguous", [False, True], ids=["contiguous", "non-contiguous"])
    def test_triton_query_grad_and_non_contiguous(query_requires_grad, non_contiguous):
        _assert_triton_matches_references(
            batch=2,
            seq=7,
            s_fin=3,
            hidden=96,
            num_queries=3,
            block_dtype=torch.bfloat16,
            partial_dtype=torch.float32,
            query_dtype=torch.float32,
            query_requires_grad=query_requires_grad,
            non_contiguous=non_contiguous,
            seed=50 + int(query_requires_grad) * 2 + int(non_contiguous),
        )

    def test_triton_single_token_and_tiled_sources_and_partial_grads():
        _assert_triton_matches_references(
            batch=1,
            seq=1,
            s_fin=4,
            hidden=96,
            num_queries=3,
            block_dtype=torch.float32,
            partial_dtype=torch.float32,
            query_dtype=torch.float32,
            seed=41,
        )
        _assert_triton_matches_references(
            batch=2,
            seq=5,
            s_fin=10,
            hidden=96,
            num_queries=3,
            block_dtype=torch.float32,
            partial_dtype=torch.float32,
            query_dtype=torch.float32,
            seed=42,
        )
        _assert_triton_matches_references(
            batch=2,
            seq=5,
            s_fin=4,
            hidden=96,
            num_queries=3,
            block_dtype=torch.float32,
            partial_dtype=torch.float32,
            query_dtype=torch.float32,
            drop_query_grad_idx=1,
            seed=88,
        )

    def test_triton_inactive_none_grad_outputs_with_nan_query():
        _check_inactive_none_grad_outputs_with_nan_query()

    def test_triton_single_source_nan_query_isolation():
        _check_single_source_nan_query_isolation(use_fused=True)

    def test_triton_large_finite_inputs_no_overflow():
        _check_large_finite_inputs_no_overflow()

    def test_triton_autocast_parity():
        _check_autocast_parity()

    def test_triton_multi_chunk_dquery_reduction(monkeypatch):
        monkeypatch.setattr(block_residual, "_DQUERY_TARGET_CHUNKS", 3)
        _assert_triton_matches_references(
            batch=2,
            seq=7,
            s_fin=4,
            hidden=96,
            num_queries=4,
            block_dtype=torch.float32,
            partial_dtype=torch.float32,
            query_dtype=torch.float32,
            seed=99,
        )

    def test_triton_zero_tokens_and_saved_tensors_and_only_query_grad():
        # Zero-token batch produces empty outputs and zero query gradients.
        b0 = torch.randn(2, 0, 3, 96, dtype=torch.bfloat16, requires_grad=True)
        p0 = torch.randn(2, 0, 96, dtype=torch.float32, requires_grad=True)
        q0 = torch.randn(3, 96, dtype=torch.float32, requires_grad=True)
        outs0 = fused_block_attention_residual(b0, p0, q0)
        assert len(outs0) == 3 and all(o.shape == (2, 0, 96) and o.dtype == torch.float32 for o in outs0)
        sum(o.sum() for o in outs0).backward()
        assert b0.grad.shape == b0.shape and b0.grad.dtype == b0.dtype
        assert p0.grad.shape == p0.shape and p0.grad.dtype == p0.dtype
        assert torch.equal(q0.grad, torch.zeros_like(q0))

        # Saved tensors must not include an fp32 [..., S, D] stacked/normalized source plane.
        b = torch.randn(2, 7, 8, 96, dtype=torch.bfloat16, requires_grad=True)
        p = torch.randn(2, 7, 96, dtype=torch.float32, requires_grad=True)
        q = torch.randn(3, 96, dtype=torch.float32, requires_grad=True)
        saved: list[torch.Tensor] = []
        with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t), t)[1], lambda t: t):
            outs = fused_block_attention_residual(b, p, q)
        fp32_stacked = [
            tuple(t.shape)
            for t in saved
            if t.dtype == torch.float32 and t.ndim >= 3 and t.shape[-2] == 9 and t.shape[-1] == 96
        ]
        assert not fp32_stacked, f"fp32 stacked plane saved for backward: {fp32_stacked}"
        sum(o.sum() for o in outs).backward()

        # Only query requires_grad (block_states and partial frozen).
        probes = tuple(torch.randn(2, 7, 96) for _ in range(3))
        got = _run_forward_backward(
            lambda bk, pt, qr: fused_block_attention_residual(bk, pt, qr),
            b.detach(),
            p.detach(),
            q.detach(),
            probes,
            block_requires_grad=False,
            partial_requires_grad=False,
            query_requires_grad=True,
        )
        ref = _run_forward_backward(
            lambda bk, pt, qr: _reference_call(_block_attention_residual_forward, bk, pt, qr),
            b.detach(),
            p.detach(),
            q.detach(),
            probes,
            block_requires_grad=False,
            partial_requires_grad=False,
            query_requires_grad=True,
        )
        assert got[1] is None and got[2] is None
        torch.testing.assert_close(got[3], ref[3], rtol=1e-4, atol=1e-4)

    def test_triton_dispatch_actually_runs_kernels(monkeypatch):
        """Guard against silently falling back to eager when TRITON_INTERPRET=1."""
        called = 0
        orig = _FusedBlockAttentionResidual.apply

        def spy(*args):
            nonlocal called
            called += 1
            return orig(*args)

        monkeypatch.setattr(_FusedBlockAttentionResidual, "apply", staticmethod(spy))
        b = torch.randn(1, 4, 2, 64, requires_grad=True)
        p = torch.randn(1, 4, 64, requires_grad=True)
        q = torch.randn(64, requires_grad=True)
        outs = fused_block_attention_residual(b, p, q)
        assert called == 1
        outs[0].sum().backward()

else:

    def test_triton_interpreter_full_matrix_in_subprocess():
        probe = (
            "import os\n"
            'os.environ["TRITON_INTERPRET"] = "1"\n'
            "from tests.cpu.kernels.test_block_residual import _run_all_triton_checks\n"
            f"print({_MARKER!r} + '|'.join(_run_all_triton_checks()))\n"
        )
        findings = probe_findings(probe, _MARKER)
        assert findings == [], "\n".join(findings)


def test_eager_fallback_matches_fused_on_unused_nan_query_and_extreme_scale():
    """Eager fallback must match fused on unused NaN queries and width-2304 x=1e18, q=1e21 pre-scaled RMSNorm."""
    # Unused NaN query must not poison dblock/dpartial when only the finite query output is differentiated.
    rng = torch.Generator().manual_seed(77)
    b = torch.randn(1, 3, 2, 32, generator=rng, requires_grad=True)
    p = torch.randn(1, 3, 32, generator=rng, requires_grad=True)
    q = torch.randn(2, 32, generator=rng)
    q[1] = float("nan")
    q = q.requires_grad_()
    out0, _out1 = block_attention_residual_eager(b, p, q)
    db, dp, dq = torch.autograd.grad(out0.sum(), (b, p, q))
    assert torch.isfinite(out0).all()
    assert torch.isfinite(db).all() and torch.isfinite(dp).all()
    assert torch.isfinite(dq[0]).all() and torch.count_nonzero(dq[1]) == 0

    # Extreme large finite inputs at Inkling-2-Small width 2304: pre-scaled RMSNorm stays ~1 instead of overflowing to 0.
    b_hi = torch.full((1, 2, 2, 2304), 1e18, dtype=torch.float32)
    p_hi = torch.full((1, 2, 2304), 1e18, dtype=torch.float32)
    q_hi = torch.full((2304,), 1e21, dtype=torch.float32)
    (out_hi,) = block_attention_residual_eager(b_hi, p_hi, q_hi)
    torch.testing.assert_close(out_hi, torch.ones_like(out_hi), rtol=1e-4, atol=1e-4)


def test_fused_wrapper_skips_noncontiguous_query_copy_at_single_source(monkeypatch):
    """At s_fin == 0 the wrapper must not copy a noncontiguous query tensor."""
    copied_queries: list[tuple[int, ...]] = []
    orig_flatten = block_residual._flatten_last_contiguous

    def spy_flatten(tensor, target_shape):
        if tensor is q_noncontig:
            copied_queries.append(target_shape)
        return orig_flatten(tensor, target_shape)

    monkeypatch.setattr(block_residual, "_flatten_last_contiguous", spy_flatten)
    b = torch.empty(1, 2, 0, 64)
    p = torch.randn(1, 2, 64)
    q_noncontig = torch.randn(64, 2).T[0]  # stride != 1
    assert q_noncontig.stride(-1) != 1

    # Exercise _FusedBlockAttentionResidual.forward directly with mocked Triton kernel launches.
    monkeypatch.setattr(block_residual, "_block_res_scores_inline_kernel", _NoOpGrid())
    monkeypatch.setattr(block_residual, "_block_res_accum_kernel", _NoOpGrid())
    block_residual._FusedBlockAttentionResidual.apply(b, p, q_noncontig, 1e-6)
    assert copied_queries == []


class _NoOpGrid:
    def __getitem__(self, _grid):
        return lambda *args, **kwargs: None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

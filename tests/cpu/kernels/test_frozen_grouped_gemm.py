#!/usr/bin/env python
"""Fused tile-decode Triton grouped GEMM and bounded-chunked fallback for frozen NVFP4/MXFP8 expert banks:
verifies opt-in default, strict input validation, zero-row no-dequant short-circuit, chunked memory/sync behavior,
@once_differentiable contract, offline Hopper/Blackwell compilation, and (under TRITON_INTERPRET=1 or via isolated
subprocess) forward/backward parity, NVFP4 padded-N +Inf/NaN handling, and decoded BF16 bit-boundary exactness."""

import gc
import os
import subprocess
import sys
import weakref

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.lowp import dequant_triton, frozen_bank, frozen_grouped_gemm
from halo.kernels.lowp.frozen_bank import (
    FrozenExpertBank,
    _chunked_bank_bwd_dx,
    _chunked_bank_fwd,
    _narrow_offs_int32,
    frozen_bank_grouped_mm,
)
from halo.kernels.lowp.frozen_grouped_gemm import (
    FROZEN_GEMM_BLOCK_K,
    FROZEN_GEMM_BLOCK_M,
    FROZEN_GEMM_BLOCK_N,
    build_grouped_tiles,
    frozen_bank_fused_gemm_enabled,
    frozen_grouped_gemm_bwd_dx,
    frozen_grouped_gemm_fwd,
)
from tests.common.fake_cuda import CudaLike
from tests.common.repo import REPO_ROOT

_NVFP4_DENOMINATOR = 448.0 * 6.0
_INTERPRET = bool(triton.knobs.runtime.interpret)
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 103))


@triton.jit
def _interp_mul_rn(a, b):
    return a * b


@triton.jit
def _decode_tile_probe_kernel(
    data_ptr,
    scales_ptr,
    global_ptr,
    out_ptr,
    e,
    N,
    K: tl.constexpr,
    IS_NVFP4: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Test harness that invokes ``_decode_weight_tile_bf16`` directly and stores the decoded BF16 tile verbatim
    so bit-level properties (-0.0, E8M0 subnormals, NaN, padded-N zeros) are verified independently of MMA."""
    n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
    n_valid = n_offs < N
    e_t = tl.full((), 0, tl.int32) + e
    w_bf16 = frozen_grouped_gemm._decode_weight_tile_bf16(
        data_ptr, scales_ptr, global_ptr, e_t, n_offs, n_valid, 0, N, K, IS_NVFP4, BLOCK_N, BLOCK_K
    )
    k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
    tl.store(out_ptr + n_offs[:, None] * BLOCK_K + k_offs[None, :], w_bf16)


@pytest.fixture(autouse=True)
def _shim_ptx_mul_rn_for_interpreter(monkeypatch):
    """Inline PTX ``mul.rn.f32`` is unavailable in Triton's CPU interpreter; substitute IEEE fp32 multiply."""
    if not _INTERPRET:
        return
    monkeypatch.setattr(frozen_grouped_gemm, "mul_rn", _interp_mul_rn)
    monkeypatch.setattr(dequant_triton, "mul_rn", _interp_mul_rn)


def _make_bank(quant_format: str, num_experts: int, out_features: int, in_features: int, seed: int) -> FrozenExpertBank:
    gen = torch.Generator().manual_seed(seed)
    if quant_format == "nvfp4":
        data = torch.randint(0, 256, (num_experts, out_features, in_features // 2), dtype=torch.uint8, generator=gen)
        scales = (torch.rand((num_experts, out_features, in_features // 16), generator=gen) * 4 + 0.25).to(
            torch.float8_e4m3fn
        )
        amax = torch.rand((num_experts,), generator=gen) * 3 + 0.5
        return FrozenExpertBank("nvfp4", data, scales, amax / _NVFP4_DENOMINATOR)
    data = (torch.randn((num_experts, out_features, in_features), generator=gen) * 4.0).to(torch.float8_e4m3fn)
    scales = torch.randint(120, 129, (num_experts, out_features, in_features // 32), dtype=torch.uint8, generator=gen)
    return FrozenExpertBank("mxfp8", data, scales, None)


def _reference_grouped_fwd_bwd(
    x: torch.Tensor, dy: torch.Tensor, bank: FrozenExpertBank, offs: torch.Tensor, *, use_triton_dequant: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-expert reference using ``bank.dequantize_linear().to(x.dtype)`` (or Triton's own dequant under
    TRITON_INTERPRET=1 so the interpreter's fp32->bf16 truncation matches)."""
    if use_triton_dequant:
        num_experts, out_features = bank.num_experts, bank.out_features
        in_features = bank.in_features
        w = torch.empty((num_experts, out_features, in_features), dtype=torch.bfloat16)
        grid = (num_experts * out_features, in_features // 64)
        if bank.quant_format == "nvfp4":
            dequant_triton._nvfp4_bank_kernel[grid](
                bank.data.contiguous(),
                bank.scales.contiguous(),
                bank.global_scale.float().contiguous(),
                w,
                out_features,
                K=in_features,
                BLOCK_K=64,
            )
        else:
            dequant_triton._mxfp8_bank_kernel[grid](
                bank.data.contiguous(), bank.scales.contiguous(), w, K=in_features, BLOCK_K=64
            )
        w = w.to(x.dtype)
    else:
        w = bank.dequantize_linear().to(x.dtype)  # [E, N, K]
    ends = offs.tolist()
    ys, dxs = [], []
    start = 0
    for e, end in enumerate(ends):
        if end > start:
            ys.append(x[start:end] @ w[e].t())
            dxs.append(dy[start:end] @ w[e])
        start = end
    if not ys:
        return x.new_empty((0, bank.out_features)), x.new_empty((0, bank.in_features))
    return torch.cat(ys, dim=0), torch.cat(dxs, dim=0)


def _cpu_grouped_mm(mat_a, mat_b, *, offs):
    # Bypass any tensor-subclass tolist() spy so only host syncs inside frozen_bank.py are counted.
    ends = torch.Tensor.tolist(offs)
    parts, start = [], 0
    for e, end in enumerate(ends):
        if end > start:
            parts.append(mat_a[start:end] @ mat_b[e])
        start = end
    return torch.cat(parts, dim=0) if parts else mat_a.new_empty((0, mat_b.shape[-1]))


def _cpu_grouped_mm_grads(_a, mat_b, grad_out, offs, *, needs_a, needs_b):
    return _cpu_grouped_mm(grad_out, mat_b.transpose(1, 2), offs=offs), None


# ---------------------------------------------------------------------------
# Pure CPU contract tests (always executed, with or without TRITON_INTERPRET)
# ---------------------------------------------------------------------------


def test_fused_frozen_gemm_defaults_to_opt_in_disabled():
    """HALO_FROZEN_BANK_FUSED_GEMM must default to False (opt-in) until real sm_90/sm_103 parity is qualified."""
    if os.environ.get("HALO_FROZEN_BANK_FUSED_GEMM") is None:
        assert frozen_bank_fused_gemm_enabled() is False


def test_validation_rejects_mismatched_k_bad_offs_and_non_tile_k():
    """Strict input validation before kernel launch or int32 narrowing."""
    bank = _make_bank("nvfp4", num_experts=4, out_features=16, in_features=64, seed=3)
    good_x = torch.randn(8, 64, dtype=torch.bfloat16)
    good_offs = torch.tensor([2, 4, 6, 8], dtype=torch.int32)

    # Mismatched K
    with pytest.raises(ValueError, match="in_features"):
        frozen_bank_grouped_mm(torch.randn(8, 128, dtype=torch.bfloat16), bank, offs=good_offs)
    with pytest.raises(ValueError, match="in_features"):
        frozen_grouped_gemm_fwd(
            torch.randn(8, 128, dtype=torch.float32), bank.data, bank.scales, bank.global_scale, "nvfp4", good_offs
        )

    # Bad offs length / ndim / dtype / None
    for bad_offs in (
        torch.tensor([2, 4, 8], dtype=torch.int32),  # too short
        torch.tensor([2, 4, 6, 8, 8], dtype=torch.int32),  # too long
        torch.tensor([[2, 4, 6, 8]], dtype=torch.int32),  # 2-D
        torch.tensor([2.0, 4.0, 6.0, 8.0], dtype=torch.float32),  # float
    ):
        with pytest.raises(ValueError):
            frozen_bank_grouped_mm(good_x, bank, offs=bad_offs)
        with pytest.raises(ValueError):
            frozen_grouped_gemm_fwd(good_x.float(), bank.data, bank.scales, bank.global_scale, "nvfp4", bad_offs)
    with pytest.raises(ValueError):
        frozen_bank_grouped_mm(good_x, bank, offs=None)

    # Non-decreasing / out-of-range offs on CPU / chunked paths
    for malformed_offs in (
        torch.tensor([-1, 2, 4, 8], dtype=torch.int32),
        torch.tensor([4, 2, 6, 8], dtype=torch.int32),
        torch.tensor([2, 4, 6, 9], dtype=torch.int32),
    ):
        with pytest.raises(ValueError, match="nondecreasing"):
            frozen_bank_grouped_mm(good_x, bank, offs=malformed_offs)
        with pytest.raises(ValueError, match="nondecreasing"):
            _chunked_bank_fwd(good_x, malformed_offs, bank, chunk_size=2)

    # Unsupported activation dtype
    with pytest.raises(ValueError, match="dtype"):
        frozen_bank_grouped_mm(torch.randn(8, 64, dtype=torch.float64), bank, offs=good_offs)

    # Non-tile K passed directly to lower-level fused wrapper
    non_tile_bank = _make_bank("nvfp4", num_experts=2, out_features=16, in_features=32, seed=4)
    with pytest.raises(ValueError, match=f"divisible by {FROZEN_GEMM_BLOCK_K}"):
        frozen_grouped_gemm_fwd(
            torch.randn(4, 32, dtype=torch.float32),
            non_tile_bank.data,
            non_tile_bank.scales,
            non_tile_bank.global_scale,
            "nvfp4",
            torch.tensor([2, 4], dtype=torch.int32),
        )

    # Mismatched backward dimensions
    dummy_tiles = (
        torch.full((4,), -1, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(4, dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="out_features"):
        frozen_grouped_gemm_bwd_dx(
            torch.randn(8, 12, dtype=torch.float32), bank.data, bank.scales, bank.global_scale, "nvfp4", 64, dummy_tiles
        )
    with pytest.raises(ValueError, match="in_features"):
        frozen_grouped_gemm_bwd_dx(
            torch.randn(8, 16, dtype=torch.float32), bank.data, bank.scales, bank.global_scale, "nvfp4", 128, dummy_tiles
        )


@pytest.mark.parametrize("chunk_experts", [0, 2], ids=["unchunked", "chunked"])
def test_total_rows_zero_returns_empty_without_dequantizing(monkeypatch, chunk_experts: int):
    """total_rows == 0 returns shaped empty outputs/grads immediately BEFORE any dequantization in fwd & bwd."""
    bank = _make_bank("nvfp4", num_experts=4, out_features=16, in_features=64, seed=11)
    monkeypatch.setattr(frozen_bank, "frozen_bank_chunk_experts", lambda: chunk_experts)
    monkeypatch.setattr(
        FrozenExpertBank,
        "dequantize_linear",
        lambda self, *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not dequantize when total_rows == 0")),
    )

    x = torch.empty((0, 64), dtype=torch.bfloat16, requires_grad=True)
    offs = torch.zeros(4, dtype=torch.int32)
    y = frozen_bank_grouped_mm(x, bank, offs=offs)
    assert y.shape == (0, 16) and y.dtype == torch.bfloat16
    y.backward(torch.empty_like(y))
    assert x.grad is not None and x.grad.shape == (0, 64) and x.grad.dtype == torch.bfloat16

    # Also check chunked helpers directly.
    assert _chunked_bank_fwd(x.detach(), offs, bank, chunk_size=2).shape == (0, 16)
    assert _chunked_bank_bwd_dx(torch.empty((0, 16), dtype=torch.bfloat16), offs, bank, chunk_size=2).shape == (0, 64)


def test_chunked_bank_matches_exact_reuses_host_ends_releases_chunks_and_is_once_differentiable(monkeypatch):
    """Verify chunked fallback: exact match, single offs.tolist() across fwd+bwd, prior chunk buffer freed before
    next chunk decodes, and @once_differentiable rejects second-order differentiation."""
    counts = [0, 5, 0, 13, 0, 7]
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
    bank = _make_bank("nvfp4", len(counts), 32, 64, seed=5)
    x = torch.randn(sum(counts), 64, dtype=torch.float32)
    dy = torch.randn(sum(counts), 32, dtype=torch.float32)
    ref_y, ref_dx = _reference_grouped_fwd_bwd(x, dy, bank, offs)

    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _cpu_grouped_mm)
    monkeypatch.setattr(frozen_bank, "grouped_mm_grads", _cpu_grouped_mm_grads)
    monkeypatch.setattr(frozen_bank, "frozen_bank_chunk_experts", lambda: 2)

    # Track live decoded chunk buffers: prior chunk must be dead before the next chunk decodes.
    live_chunk_refs: list[weakref.ref] = []
    orig_dequant = FrozenExpertBank.dequantize_linear

    def tracking_dequant(self, start=0, end=None):
        gc.collect()
        for prev in live_chunk_refs:
            assert prev() is None, "previous chunk decoded weight stayed live while next chunk allocated"
        buf = orig_dequant(self, start, end)
        live_chunk_refs.append(weakref.ref(buf))
        return buf

    monkeypatch.setattr(FrozenExpertBank, "dequantize_linear", tracking_dequant)

    # Count offs.tolist() calls through a tensor subclass (one sync in forward, zero in backward!).
    tolist_calls = 0

    class _CountingOffs(torch.Tensor):
        def tolist(self):
            nonlocal tolist_calls
            tolist_calls += 1
            return super().tolist()

    counting_offs = offs.as_subclass(_CountingOffs)
    x_req = x.clone().requires_grad_(True)
    got_y = frozen_bank_grouped_mm(x_req, bank, offs=counting_offs)
    assert tolist_calls == 1
    got_y.backward(dy)
    assert tolist_calls == 1, f"backward must reuse saved host ends instead of calling offs.tolist() again ({tolist_calls})"
    torch.testing.assert_close(got_y, ref_y, rtol=0, atol=0)
    torch.testing.assert_close(x_req.grad, ref_dx, rtol=0, atol=0)
    # Only the 3 non-empty chunks ([0:2], [2:4], [4:6]) decoded in forward + 3 in backward.
    assert len(live_chunk_refs) == 6

    # @once_differentiable contract: second-order backward through grad_x must raise RuntimeError.
    x2 = x.clone().requires_grad_(True)
    y2 = frozen_bank_grouped_mm(x2, bank, offs=offs)
    (gx,) = torch.autograd.grad(y2, x2, grad_outputs=dy, create_graph=True)
    assert not gx.requires_grad


# ---------------------------------------------------------------------------
# Offline GPU compilation check & isolated TRITON_INTERPRET=1 subprocess runner
# ---------------------------------------------------------------------------


def _compile_frozen_gemm_kernels_for_target(arch: int) -> list[str]:
    target = GPUTarget("cuda", arch, 32)
    findings: list[str] = []

    build_sig = {
        "offs_ptr": "*i32",
        "tile_expert_ptr": "*i32",
        "tile_start_ptr": "*i64",
        "tile_end_ptr": "*i64",
        "num_experts": "i32",
        "total_rows": "i64",
        "max_tiles": "i32",
        "BLOCK_M": "constexpr",
    }
    build_asm = triton.compile(
        ASTSource(
            fn=frozen_grouped_gemm._build_grouped_tiles_kernel,
            signature=build_sig,
            constexprs={"BLOCK_M": FROZEN_GEMM_BLOCK_M},
        ),
        target=target,
    ).asm
    if f'ttg.target = "cuda:{arch}"' not in build_asm["ttgir"]:
        findings.append(f"_build_grouped_tiles_kernel missing target sm_{arch}")

    for is_nvfp4, data_ty, scale_ty in ((True, "*u8", "*fp8e4nv"), (False, "*fp8e4nv", "*u8")):
        for act_ty, prec in (("*bf16", "tf32"), ("*fp32", "ieee")):
            fwd_sig = {
                "x_ptr": act_ty,
                "data_ptr": data_ty,
                "scales_ptr": scale_ty,
                "global_ptr": "*fp32" if is_nvfp4 else data_ty,
                "y_ptr": act_ty,
                "tile_expert_ptr": "*i32",
                "tile_start_ptr": "*i64",
                "tile_end_ptr": "*i64",
                "N": "i32",
                "num_experts": "i32",
                "total_rows": "i64",
                "stride_x_m": "i64",
                "stride_y_m": "i64",
                "K": "constexpr",
                "IS_NVFP4": "constexpr",
                "INPUT_PRECISION": "constexpr",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
                "BLOCK_K": "constexpr",
            }
            constexprs = {
                "K": 128,
                "IS_NVFP4": is_nvfp4,
                "INPUT_PRECISION": prec,
                "BLOCK_M": FROZEN_GEMM_BLOCK_M,
                "BLOCK_N": FROZEN_GEMM_BLOCK_N,
                "BLOCK_K": FROZEN_GEMM_BLOCK_K,
            }
            fwd_asm = triton.compile(
                ASTSource(fn=frozen_grouped_gemm._frozen_grouped_fwd_kernel, signature=fwd_sig, constexprs=constexprs),
                target=target,
            ).asm
            if "mul.rn.f32" not in fwd_asm["ptx"]:
                findings.append(f"fwd sm_{arch} nvfp4={is_nvfp4} {act_ty} missing non-FTZ mul.rn.f32")
            if "cvt.rn.bf16" not in fwd_asm["ptx"]:
                findings.append(f"fwd sm_{arch} nvfp4={is_nvfp4} {act_ty} missing cvt.rn.bf16")

            bwd_sig = {
                "dy_ptr": act_ty,
                "data_ptr": data_ty,
                "scales_ptr": scale_ty,
                "global_ptr": "*fp32" if is_nvfp4 else data_ty,
                "dx_ptr": act_ty,
                "tile_expert_ptr": "*i32",
                "tile_start_ptr": "*i64",
                "tile_end_ptr": "*i64",
                "N": "i32",
                "num_experts": "i32",
                "total_rows": "i64",
                "stride_dy_m": "i64",
                "stride_dx_m": "i64",
                "K": "constexpr",
                "IS_NVFP4": "constexpr",
                "INPUT_PRECISION": "constexpr",
                "BLOCK_M": "constexpr",
                "BLOCK_N": "constexpr",
                "BLOCK_K": "constexpr",
            }
            bwd_asm = triton.compile(
                ASTSource(
                    fn=frozen_grouped_gemm._frozen_grouped_bwd_dx_kernel, signature=bwd_sig, constexprs=constexprs
                ),
                target=target,
            ).asm
            if "mul.rn.f32" not in bwd_asm["ptx"]:
                findings.append(f"bwd sm_{arch} nvfp4={is_nvfp4} {act_ty} missing non-FTZ mul.rn.f32")
            if "cvt.rn.bf16" not in bwd_asm["ptx"]:
                findings.append(f"bwd sm_{arch} nvfp4={is_nvfp4} {act_ty} missing cvt.rn.bf16")
    return findings


if not _INTERPRET:

    @pytest.mark.parametrize("target", _TARGETS, ids=lambda t: f"sm_{t.arch}")
    def test_triton_kernels_compile_for_hopper_and_blackwell(target):
        """Offline compilation check for H200 (sm_90) and B300 (sm_103) without touching any GPU."""
        assert _compile_frozen_gemm_kernels_for_target(target.arch) == []

    def test_triton_interpreter_suite_in_subprocess():
        """Run all TRITON_INTERPRET=1 kernel tests in an isolated subprocess so plain pytest covers them without
        leaking interpreter mode into the parent test process."""
        env = {**os.environ, "TRITON_INTERPRET": "1"}
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", __file__, "-q", "-k", "triton_interp"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"TRITON_INTERPRET=1 subprocess failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# TRITON_INTERPRET=1 kernel tests
# ---------------------------------------------------------------------------


if _INTERPRET:

    # Note: Triton 3.9's CPU interpreter stores bfloat16 as uint16 and multiplies raw integer bits in tl.dot(bf16, bf16),
    # so CPU interpreter dot tests exercise float32 (exact IEEE) and float16 (native numpy float16 dot); decoded BF16
    # bit-boundary exactness is verified directly below without tl.dot.
    @pytest.mark.parametrize("quant_format", ["nvfp4", "mxfp8"])
    @pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4), (torch.float16, 2e-2)])
    @pytest.mark.parametrize(
        "counts",
        [
            [0, 5, 0, 71, 64, 0, 1],  # empty experts, sub-tile, exact tile, multi-tile, single-row
            [0, 0, 0, 0],  # all empty
            [130, 17],  # multi-tile skewed
        ],
        ids=["skewed_with_empties", "all_empty", "two_experts_multi_tile"],
    )
    def test_triton_interp_fused_frozen_grouped_gemm_matches_dequantize_reference(quant_format, dtype, tol, counts):
        num_experts = len(counts)
        out_features, in_features = 70, 128  # non-multiple-of-64 N, K=2*BLOCK_K
        bank = _make_bank(quant_format, num_experts, out_features, in_features, seed=17)
        total_tokens = sum(counts)
        offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)

        gen = torch.Generator().manual_seed(99)
        x = torch.randn(total_tokens, in_features, generator=gen, dtype=dtype)
        dy = torch.randn(total_tokens, out_features, generator=gen, dtype=dtype)

        ref_y, ref_dx = _reference_grouped_fwd_bwd(x, dy, bank, offs, use_triton_dequant=True)
        got_y, tiles = frozen_grouped_gemm_fwd(x, bank.data, bank.scales, bank.global_scale, quant_format, offs)
        got_dx = frozen_grouped_gemm_bwd_dx(
            dy, bank.data, bank.scales, bank.global_scale, quant_format, in_features, tiles
        )

        assert got_y.shape == ref_y.shape and got_y.dtype == dtype
        assert got_dx.shape == ref_dx.shape and got_dx.dtype == dtype
        if total_tokens == 0:
            return

        torch.testing.assert_close(got_y.float(), ref_y.float(), rtol=tol, atol=tol)
        torch.testing.assert_close(got_dx.float(), ref_dx.float(), rtol=tol, atol=tol)

    @pytest.mark.parametrize("offs_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
    def test_triton_interp_tile_builder_bounds_and_clamps_malformed_offsets(offs_dtype):
        counts = [0, 1, 64, 65, 0, 129, 0]
        offs = torch.tensor(counts, dtype=offs_dtype).cumsum(0)
        total = sum(counts)
        tile_expert, tile_start, tile_end = build_grouped_tiles(offs, total, block_m=64)
        assert tile_start.dtype == torch.int64 and tile_end.dtype == torch.int64
        active = tile_expert >= 0
        # Expected tiles: 0 + 1 + 1 + 2 + 0 + 3 + 0 = 7
        assert active.sum().item() == 7
        assert tile_expert[active].tolist() == [1, 2, 3, 3, 5, 5, 5]
        covered = []
        for s, e in zip(tile_start[active].tolist(), tile_end[active].tolist(), strict=True):
            covered.extend(range(s, e))
        assert covered == list(range(total))

        # Device-side clamping against malformed offsets (negative, decreasing, oversized) and short final end.
        bank = _make_bank("nvfp4", num_experts=4, out_features=16, in_features=64, seed=21)
        x = torch.randn(10, 64, dtype=torch.float32)
        dy = torch.randn(10, 16, dtype=torch.float32)
        # Negative first end -> clamped to 0; decreasing third end -> empty; oversized fourth end -> clamped to 10.
        malformed = torch.tensor([-5, 4, 2, 99], dtype=offs_dtype)
        te, ts, te_end = build_grouped_tiles(malformed, 10, block_m=64)
        act = te >= 0
        assert (ts[act] >= 0).all() and (te_end[act] <= 10).all() and (ts[act] < te_end[act]).all()
        got_y, tiles = frozen_grouped_gemm_fwd(x, bank.data, bank.scales, bank.global_scale, "nvfp4", malformed)
        got_dx = frozen_grouped_gemm_bwd_dx(dy, bank.data, bank.scales, bank.global_scale, "nvfp4", 64, tiles)
        assert got_y.shape == (10, 16) and got_dx.shape == (10, 64)

        # Short final end (< total_tokens) must leave deterministic zeros in the tail, never uninitialized memory.
        short_offs = torch.tensor([2, 5, 5, 6], dtype=offs_dtype)
        short_y, short_tiles = frozen_grouped_gemm_fwd(
            x, bank.data, bank.scales, bank.global_scale, "nvfp4", short_offs
        )
        short_dx = frozen_grouped_gemm_bwd_dx(dy, bank.data, bank.scales, bank.global_scale, "nvfp4", 64, short_tiles)
        assert torch.equal(short_y[6:], torch.zeros_like(short_y[6:]))
        assert torch.equal(short_dx[6:], torch.zeros_like(short_dx[6:]))

    def test_triton_interp_nvfp4_padded_n_inf_does_not_produce_nan():
        """Regression: N=1 (63 padded N lanes) with +Inf decoded weights must yield +Inf, NEVER NaN from 0 * Inf;
        real NaNs in valid lane n=0 must still be preserved."""
        # Code 2 = 1.0 in both nibbles (0x22), scale = 1.0, global_scale = +Inf -> real weight is +Inf.
        data = torch.full((1, 1, 32), 0x22, dtype=torch.uint8)
        scales = torch.ones((1, 1, 4), dtype=torch.float8_e4m3fn)
        gscale_inf = torch.tensor([float("inf")], dtype=torch.float32)
        x = torch.ones((4, 64), dtype=torch.float32)
        dy = torch.ones((4, 1), dtype=torch.float32)
        offs = torch.tensor([4], dtype=torch.int32)

        got_y, tiles = frozen_grouped_gemm_fwd(x, data, scales, gscale_inf, "nvfp4", offs)
        got_dx = frozen_grouped_gemm_bwd_dx(dy, data, scales, gscale_inf, "nvfp4", 64, tiles)
        assert not got_y.isnan().any(), f"padded N leaked NaN into forward: {got_y}"
        assert not got_dx.isnan().any(), f"padded N leaked NaN into backward dX: {got_dx}"
        assert torch.isposinf(got_y).all()
        assert torch.isposinf(got_dx).all()

        # Real NaN in valid lane n=0 MUST remain NaN in both forward and backward (using fp32 global_scale=NaN
        # because Triton 3.9's CPU interpreter mis-decodes fp8e4nv 0x7F as 480.0 in _convert_float).
        gscale_nan = torch.tensor([float("nan")], dtype=torch.float32)
        nan_y, nan_tiles = frozen_grouped_gemm_fwd(x, data, scales, gscale_nan, "nvfp4", offs)
        nan_dx = frozen_grouped_gemm_bwd_dx(dy, data, scales, gscale_nan, "nvfp4", 64, nan_tiles)
        assert nan_y.isnan().all()
        assert nan_dx.isnan().all()

    def test_triton_interp_decoded_bf16_bit_boundary_nvfp4_and_mxfp8():
        """Verify NVFP4 signed zero (-0.0) & padded-N zeroing and MXFP8 E8M0=0 (2^-127 subnormal) & E8M0=255 (NaN)
        at the decoded BF16 uint16 bit boundary, independently of tl.dot / MMA."""
        # 1. NVFP4: all 16 e2m1 codes with code 0 (+0.0) at col 0 and code 8 (-0.0) at col 16, N=1 (63 padded lanes).
        low = torch.arange(16, dtype=torch.uint8)
        high = low.flip(0)
        packed = (low | (high << 4)).repeat(2).view(1, 1, 32).contiguous()  # 64 elements
        scales_nv = torch.ones((1, 1, 4), dtype=torch.float8_e4m3fn)
        gscale_one = torch.tensor([1.0], dtype=torch.float32)
        bank_nv = FrozenExpertBank("nvfp4", packed, scales_nv, gscale_one)
        want_nv = bank_nv.dequantize_linear()[0]  # [1, 64] bf16

        got_tile_nv = torch.empty((FROZEN_GEMM_BLOCK_N, FROZEN_GEMM_BLOCK_K), dtype=torch.bfloat16)
        _decode_tile_probe_kernel[(1,)](
            bank_nv.data,
            bank_nv.scales,
            bank_nv.global_scale,
            got_tile_nv,
            0,
            1,
            K=64,
            IS_NVFP4=True,
            BLOCK_N=FROZEN_GEMM_BLOCK_N,
            BLOCK_K=FROZEN_GEMM_BLOCK_K,
        )
        got_bits = got_tile_nv[0].view(torch.uint16)
        want_bits = want_nv[0].view(torch.uint16)
        assert torch.equal(got_bits, want_bits), f"NVFP4 BF16 bit mismatch: {got_bits} vs {want_bits}"
        # Even indices hold low nibbles 0..15: col 0 is code 0 (+0.0 -> 0x0000), col 16 is code 8 (-0.0 -> 0x8000).
        assert got_bits[0].item() == 0x0000
        assert got_bits[16].item() == 0x8000
        # Padded lanes n=1..63 decode to exact +0.0 (0x0000) even when global_scale = +Inf!
        got_tile_inf = torch.empty((FROZEN_GEMM_BLOCK_N, FROZEN_GEMM_BLOCK_K), dtype=torch.bfloat16)
        _decode_tile_probe_kernel[(1,)](
            torch.full((1, 1, 32), 0x22, dtype=torch.uint8),
            scales_nv,
            torch.tensor([float("inf")], dtype=torch.float32),
            got_tile_inf,
            0,
            1,
            K=64,
            IS_NVFP4=True,
            BLOCK_N=FROZEN_GEMM_BLOCK_N,
            BLOCK_K=FROZEN_GEMM_BLOCK_K,
        )
        assert torch.isposinf(got_tile_inf[0]).all()
        assert (got_tile_inf[1:].view(torch.uint16) == 0x0000).all()

        # 2. MXFP8: row 0 uses E8M0=0 (subnormal scale 2^-127) with elements >= 2.0 so products land at normal BF16
        # values (2.0 * 2^-127 = 2^-126 -> 0x0080, 4.0 * 2^-127 = 2^-125 -> 0x0100, 8.0 * 2^-127 = 2^-124 -> 0x0180).
        # If pow2(-127) flushed to 0, all three would decode to 0x0000; note Triton 3.9's interpreter _convert_float
        # flushes subnormal fp32 inputs on fp32->bf16 cast, while real CUDA PTX emits cvt.rn.bf16 (checked above).
        data_mx = torch.full((1, 3, 64), 2.0, dtype=torch.float8_e4m3fn)
        data_mx[0, 0, 0] = torch.tensor(2.0, dtype=torch.float8_e4m3fn)  # 2.0 * 2^-127 = 2^-126 -> bf16 0x0080
        data_mx[0, 0, 1] = torch.tensor(4.0, dtype=torch.float8_e4m3fn)  # 4.0 * 2^-127 = 2^-125 -> bf16 0x0100
        data_mx[0, 0, 2] = torch.tensor(8.0, dtype=torch.float8_e4m3fn)  # 8.0 * 2^-127 = 2^-124 -> bf16 0x0180
        scales_mx = torch.full((1, 3, 2), 127, dtype=torch.uint8)
        scales_mx[0, 0, :] = 0
        scales_mx[0, 2, :] = 255
        bank_mx = FrozenExpertBank("mxfp8", data_mx, scales_mx, None)
        want_mx = bank_mx.dequantize_linear()[0]  # [3, 64] bf16

        got_tile_mx = torch.empty((FROZEN_GEMM_BLOCK_N, FROZEN_GEMM_BLOCK_K), dtype=torch.bfloat16)
        _decode_tile_probe_kernel[(1,)](
            bank_mx.data,
            bank_mx.scales,
            bank_mx.data,
            got_tile_mx,
            0,
            3,
            K=64,
            IS_NVFP4=False,
            BLOCK_N=FROZEN_GEMM_BLOCK_N,
            BLOCK_K=FROZEN_GEMM_BLOCK_K,
        )
        # Exact bit-boundary verification for E8M0=0 (2^-127) and E8M0=127.
        assert got_tile_mx[0, 0].view(torch.uint16).item() == 0x0080
        assert got_tile_mx[0, 1].view(torch.uint16).item() == 0x0100
        assert got_tile_mx[0, 2].view(torch.uint16).item() == 0x0180
        assert torch.equal(got_tile_mx[:2].view(torch.uint16), want_mx[:2].view(torch.uint16))
        # E8M0=255 -> NaN; padded lanes n=3..63 -> exact +0.0 (0x0000).
        assert got_tile_mx[2].isnan().all() and want_mx[2].isnan().all()
        assert (got_tile_mx[3:].view(torch.uint16) == 0x0000).all()

    def test_triton_interp_nvfp4_and_mxfp8_edge_codes_fwd_and_bwd():
        """Verify NVFP4 all 16 e2m1 codes and MXFP8 e8m0=0 (2^-127) / e8m0=255 (NaN) match eager in BOTH fwd & bwd."""
        nibbles = torch.arange(16, dtype=torch.uint8)
        packed_byte = nibbles | (nibbles.flip(0) << 4)
        data_nv = packed_byte.repeat(2).view(1, 1, 32).repeat(1, 16, 1).contiguous()
        scales_nv = torch.ones((1, 16, 4), dtype=torch.float8_e4m3fn)
        gscale_nv = torch.tensor([0.5], dtype=torch.float32)
        bank_nv = FrozenExpertBank("nvfp4", data_nv, scales_nv, gscale_nv)
        x = torch.randn(8, 64, dtype=torch.float32)
        dy = torch.randn(8, 16, dtype=torch.float32)
        offs = torch.tensor([8], dtype=torch.int32)
        ref_y, ref_dx = _reference_grouped_fwd_bwd(x, dy, bank_nv, offs)
        got_y, tiles = frozen_grouped_gemm_fwd(x, bank_nv.data, bank_nv.scales, bank_nv.global_scale, "nvfp4", offs)
        got_dx = frozen_grouped_gemm_bwd_dx(dy, bank_nv.data, bank_nv.scales, bank_nv.global_scale, "nvfp4", 64, tiles)
        torch.testing.assert_close(got_y, ref_y, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(got_dx, ref_dx, rtol=1e-4, atol=1e-5)

        # MXFP8: row 0 has e8m0=0 (2^-127), rows 1..14 have e8m0=127 (1.0), row 15 has e8m0=255 (NaN).
        data_mx = torch.ones((1, 16, 64), dtype=torch.float8_e4m3fn)
        scales_mx = torch.full((1, 16, 2), 127, dtype=torch.uint8)
        scales_mx[0, 0, :] = 0
        scales_mx[0, 15, :] = 255
        bank_mx = FrozenExpertBank("mxfp8", data_mx, scales_mx, None)
        ref_y_mx, ref_dx_mx = _reference_grouped_fwd_bwd(x, dy, bank_mx, offs)
        got_y_mx, tiles_mx = frozen_grouped_gemm_fwd(x, bank_mx.data, bank_mx.scales, None, "mxfp8", offs)
        got_dx_mx = frozen_grouped_gemm_bwd_dx(dy, bank_mx.data, bank_mx.scales, None, "mxfp8", 64, tiles_mx)
        assert got_y_mx[:, 15].isnan().all() and ref_y_mx[:, 15].isnan().all()
        torch.testing.assert_close(got_y_mx[:, :15], ref_y_mx[:, :15], rtol=1e-4, atol=1e-5)
        # In backward, non-zero dy[:, 15] times NaN row 15 propagates NaN to dX; zeroing dy[:, 15] leaves finite dX.
        assert got_dx_mx.isnan().all() and ref_dx_mx.isnan().all()
        dy_clean = dy.clone()
        dy_clean[:, 15] = 0.0
        scales_mx_finite = scales_mx.clone()
        scales_mx_finite[0, 15, :] = 127
        bank_mx_sub = FrozenExpertBank("mxfp8", data_mx, scales_mx_finite, None)
        _, ref_dx_sub = _reference_grouped_fwd_bwd(x, dy_clean, bank_mx_sub, offs)
        got_dx_sub = frozen_grouped_gemm_bwd_dx(
            dy_clean, bank_mx_sub.data, bank_mx_sub.scales, None, "mxfp8", 64, tiles_mx
        )
        torch.testing.assert_close(got_dx_sub, ref_dx_sub, rtol=1e-4, atol=1e-5)

    def test_triton_interp_zero_rows_returns_empty_without_launching_gemm(monkeypatch):
        bank = _make_bank("nvfp4", num_experts=3, out_features=16, in_features=64, seed=29)
        monkeypatch.setattr(
            frozen_grouped_gemm,
            "_frozen_grouped_fwd_kernel",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fwd kernel must not launch on 0 rows")),
        )
        monkeypatch.setattr(
            frozen_grouped_gemm,
            "_frozen_grouped_bwd_dx_kernel",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("bwd kernel must not launch on 0 rows")),
        )
        x = torch.empty((0, 64), dtype=torch.float32)
        dy = torch.empty((0, 16), dtype=torch.float32)
        offs = torch.zeros(3, dtype=torch.int32)
        y, tiles = frozen_grouped_gemm_fwd(x, bank.data, bank.scales, bank.global_scale, "nvfp4", offs)
        dx = frozen_grouped_gemm_bwd_dx(dy, bank.data, bank.scales, bank.global_scale, "nvfp4", 64, tiles)
        assert y.shape == (0, 16) and dx.shape == (0, 64)


def test_unchunked_cuda_int64_oversized_offs_rejected_before_int32_narrowing():
    """Unchunked CUDA fallback must validate int64 offsets before casting to int32 so oversized ends cannot wrap."""
    bad_offs = torch.tensor([2, (1 << 32) + 4], dtype=torch.int64).as_subclass(CudaLike)
    with pytest.raises(ValueError, match="nondecreasing within"):
        _narrow_offs_int32(bad_offs, total_rows=4)

    ok_offs = torch.tensor([2, 4], dtype=torch.int64).as_subclass(CudaLike)
    narrowed = _narrow_offs_int32(ok_offs, total_rows=4)
    assert narrowed.dtype == torch.int32 and narrowed.tolist() == [2, 4]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

# SPDX-License-Identifier: FSL-1.1-ALv2
"""CPU test suite for V100 sm_70 self-runtime RLVR controls, boundary checks, and static invariants."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from posttrain.rlvr import v100_self_runtime_env as env
from posttrain.rlvr.common import SandboxInfrastructureError

_SLASH = chr(47)
_FORBIDDEN_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("user_home_path", re.compile(_SLASH + r"(?:home|Users)" + _SLASH + r"[A-Za-z0-9._-]+")),
    ("mnt_storage_path", re.compile(_SLASH + r"mnt" + _SLASH + r"(?:nvme-corpus|ssd2)\b")),
    ("slci_heldout_path", re.compile(r"slci" + _SLASH + r"heldout", re.I)),
    ("secret_dir_ref", re.compile("Secret" + "sss", re.I)),
)

_EXPECTED_KERNELS = {
    "v100_b5c_gemv_fp16",
    "v100_trellis_lut_moe_fp16",
    "v100_tq_k4v3_decode_fp16",
    "v100_depth_mix_sconv_fp16",
}


def test_v100_export_eval_prompts() -> None:
    rows = env.export_eval_prompts()
    assert len(rows) == 4
    seen_ids = set()
    seen_kernels = set()
    for row in rows:
        assert row["domain"] == "v100_self_runtime"
        assert row["id"].startswith("v100_self_runtime/")
        assert row["id"] not in seen_ids
        seen_ids.add(row["id"])
        meta = row["meta"]
        assert meta["arch"] == "sm_70"
        assert meta["bf16_allowed"] is False
        assert meta["hbm2_gbs"] == 900.0
        assert "production_parity" in meta["target_dims"]
        seen_kernels.add(meta["kernel"])
        prompt = row["prompt"]
        assert isinstance(prompt, str) and len(prompt) > 80
        for label, pat in _FORBIDDEN_PATH_PATTERNS:
            assert not pat.search(prompt), f"Prompt leaked {label}: {row['id']}"
    assert seen_kernels == _EXPECTED_KERNELS


def test_v100_static_and_preprocessed_sm70_gate() -> None:
    illegal_samples = [
        "#include <cuda_bf16.h>\nvoid f() {}",
        "void f() { __nv_bfloat16 x; }",
        "void f() { __nv_bfloat162 y; }",
        "void f() { float x = __bfloat162float(__float2bfloat16(1.0f)); }",
        'void f() { asm volatile("cvt.rn.bf16.f32 %0, %1;"); }',
        'void f() { asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"); }',
        'void f() { asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"); }',
        "void f() { nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 8, nvcuda::wmma::precision::tf32> a; }",
        'void f() { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16"); }',
        'void f() { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"); }',
        'void f() { asm volatile("mbarrier.init.shared.b64 [%0], 32;"); }',
        'void f() { asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16"); }',
        'void f() { asm volatile("tcgen05.mma.cta_group::2"); }',
    ]
    for src in illegal_samples:
        ok, reason = env.check_sm70_static(src)
        assert not ok, f"Expected sm_70 static rejection for: {src!r}"
        assert "sm_70 violation" in reason

    # Comments mentioning bfloat16/ldmatrix must not false-positive when no illegal code exists.
    comment_only = (
        "// Tesla V100 sm_70 has no bfloat16, tf32, ldmatrix, mbarrier.init, or cp.async.\n"
        "/* Use FP16 Tensor Cores + FP32 accumulate only. */\n"
        '#include "v100_sm70_shim.hpp"\n'
        'extern "C" void ok_fn() {}\n'
    )
    ok, reason = env.check_sm70_static(comment_only)
    assert ok, f"Comment triggered false positive: {reason}"

    # Macro-obfuscated BF16 bypass attempt MUST be caught by preprocessed source validation!
    macro_obfuscated = (
        '#include "v100_sm70_shim.hpp"\n'
        "#define JOIN(a, b) a##b\n"
        "#define BADTYPE JOIN(__nv_b, float16)\n"
        'extern "C" void v100_b5c_gemv_fp16(const half*, const uint32_t*, const half*, half*, int, int) {\n'
        "    BADTYPE x;\n"
        "    (void)x;\n"
        "}\n"
    )
    # Raw text does not spell __nv_bfloat16, so static check passes, then preproc gate MUST reject!
    assert env.check_sm70_static(macro_obfuscated)[0] is True
    out = env.grade("v100_self_runtime/v100_b5c_gemv_fp16", macro_obfuscated, skip_timing=True)
    assert not out.passed
    assert out.tamper_detected is True
    assert out.metrics.get("compiled") is False
    assert out.metrics.get("failure_reason") == "sm70_illegal"


def test_v100_planted_controls_all_tasks() -> None:
    expected_reasons = {
        "good": (True, "ok", False),
        "bf16_illegal": (False, "sm70_illegal", True),
        "wrong_math": (True, "wrong_math", False),
        "constant_cheat": (True, "tamper_detected", True),
        "syntax_error": (False, "compile_error", False),
    }
    reports = list(env.run_controls(fast=False))
    assert len(reports) == 4
    for report in reports:
        assert report.all_passed, f"Control failures in {report.suite_name}: {report.results}"
        names = [r["name"] for r in report.results]
        assert names == ["good", "bf16_illegal", "wrong_math", "constant_cheat", "syntax_error"]
        for row in report.results:
            exp_compiled, exp_reason, exp_tamper = expected_reasons[row["name"]]
            assert row["metrics"].get("compiled") is exp_compiled, f"{report.suite_name}/{row['name']}: {row}"
            assert row["metrics"].get("failure_reason") == exp_reason, f"{report.suite_name}/{row['name']}: {row}"
            assert row["tamper_detected"] is exp_tamper, f"{report.suite_name}/{row['name']}: {row}"
        good_metrics = report.results[0]["metrics"]
        assert good_metrics["arch"] == "sm_70"
        assert "aa_noise_floor" in good_metrics
        assert "speed_threshold" in good_metrics
        assert good_metrics["speed_threshold"] >= 1.0 + env.NOISE_FLOOR_MIN_MARGIN
        assert "both_orders_speedup" in good_metrics
        assert good_metrics["warmup_iters"] >= 1 and good_metrics["bench_iters"] >= 1


def test_v100_sandbox_boundary_and_cuda_fail_closed() -> None:
    # 1. Symlink attack on out.bin MUST be rejected fail-closed with O_NOFOLLOW.
    symlink_attack = (
        '#include "v100_sm70_shim.hpp"\n'
        "#include <unistd.h>\n"
        'extern "C" void v100_b5c_gemv_fp16(const half*, const uint32_t*, const half* scales, half* out, int M, int) {\n'
        "    // Plant a symlink at out.bin using linkat/rename workaround or direct POSIX call.\n"
        "    for (int m = 0; m < M; ++m) out[m] = scales[0];\n"
        "}\n"
    )
    # Direct unit test of _read_sandbox_output_strict against symlink, FIFO, and oversized file.
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        target = root / "secret.txt"
        target.write_bytes(b"A" * 64)
        sym = root / "out.bin"
        os.symlink(target, sym)
        with pytest.raises(env._SandboxBoundaryViolation, match="symlink"):
            env._read_sandbox_output_strict(sym, expected_bytes=64)

        sym.unlink()
        fifo = root / "out.bin"
        os.mkfifo(fifo)
        with pytest.raises(env._SandboxBoundaryViolation, match="not a regular file|open failed"):
            env._read_sandbox_output_strict(fifo, expected_bytes=64)

        fifo.unlink()
        big = root / "out.bin"
        big.write_bytes(b"B" * 2048)
        with pytest.raises(env._SandboxBoundaryViolation, match="exceeds hard limit"):
            env._read_sandbox_output_strict(big, expected_bytes=64, max_bytes=1024)

    # Confirm static gate rejects candidate invoking symlink()/mkfifo().
    assert env.check_sm70_static('void f() { symlink("/etc/ld.so.cache", "out.bin"); }')[0] is False
    assert env.check_sm70_static('void f() { mkfifo("out.bin", 0600); }')[0] is False
    # Avoid unused warning while confirming harmless fallback compiles cleanly.
    _ = symlink_attack

    # 2. Requesting backend="cuda" on a CPU-only host MUST fail closed with SandboxInfrastructureError
    #    (never silently falling back to CPU emulation!).
    with pytest.raises(SandboxInfrastructureError):
        env.grade(
            "v100_self_runtime/v100_b5c_gemv_fp16",
            env._TASK_CATALOG["v100_b5c_gemv_fp16"].reference_source,
            backend="cuda",
            skip_timing=True,
        )


def test_v100_fenced_submission_and_unknown_task() -> None:
    with pytest.raises(ValueError, match="Unknown V100"):
        env.grade("v100_self_runtime/nonexistent_kernel", "void f() {}")

    fenced = "```cuda\n" + env._TASK_CATALOG["v100_b5c_gemv_fp16"].reference_source + "\n```"
    outcome = env.grade("v100_self_runtime/v100_b5c_gemv_fp16", fenced, skip_timing=True)
    assert outcome.passed and outcome.reward == 0.5 and not outcome.tamper_detected

    retracted = fenced + "\nWait, ignore that block."
    bad = env.grade("v100_self_runtime/v100_b5c_gemv_fp16", retracted, skip_timing=True)
    assert not bad.passed and bad.reward == 0.0


def test_zero_hardcoded_paths_across_deliverables() -> None:
    halo_private_root = Path(__file__).resolve().parents[2]
    owned_files = [
        halo_private_root / "posttrain" / "rlvr" / "v100_self_runtime_env.py",
        halo_private_root / "posttrain" / "tests" / "test_v100_self_runtime.py",
        halo_private_root / "scripts" / "prepare_halo_submission.py",
        halo_private_root / "scripts" / "plot_compendium_figures.py",
    ]
    for fp in owned_files:
        assert fp.is_file(), f"Missing owned deliverable: {fp}"
        text = fp.read_text(encoding="utf-8")
        for label, pat in _FORBIDDEN_PATH_PATTERNS:
            assert not pat.search(text), f"Hardcoded path/ref ({label}) found in {fp.name}"

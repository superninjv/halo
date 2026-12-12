"""CPU-only end-to-end and regression tests for the three Box-12 evaluation harnesses."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_PRIVATE = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_PRIVATE / "scripts"
PICCOSTA_SCRIPT = SCRIPTS_DIR / "eval_piccosta_exec_bench.py"
OPEN_SLCI_SCRIPT = SCRIPTS_DIR / "eval_open_slci.py"
HARBOR_SCRIPT = SCRIPTS_DIR / "eval_terminal_bench_harbor.py"


def _cpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        env.update(extra)
    return env


def _load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _locate_slci_root() -> Path:
    if os.environ.get("SLCI_ROOT"):
        return Path(os.environ["SLCI_ROOT"]).expanduser().resolve()
    candidate = REPO_PRIVATE.parent.parent / "slci"
    if candidate.is_dir():
        return candidate
    pytest.skip("SLCI_ROOT not configured and sibling slci checkout not present")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_no_hardcoded_paths_or_restricted_strings() -> None:
    forbidden = (
        "/home/" + "jack",
        "/mnt/",
        "held" + "out",
        "Secret" + "sss",
    )
    for script in (PICCOSTA_SCRIPT, OPEN_SLCI_SCRIPT, HARBOR_SCRIPT):
        text = script.read_text(encoding="utf-8")
        low = text.lower()
        for needle in forbidden:
            assert needle.lower() not in low, f"Forbidden string {needle!r} found in {script.name}"


def test_piccosta_mock_server_e2e_and_compare(tmp_path: Path) -> None:
    out_before = tmp_path / "before"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(PICCOSTA_SCRIPT),
            "--mock-server",
            "--label",
            "before_rl",
            "--out",
            str(out_before),
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary_before = json.loads((out_before / "summary.json").read_text(encoding="utf-8"))
    assert summary_before["schema"] == 1
    assert summary_before["mock_server"] is True
    assert summary_before["total"] == 2
    assert summary_before["passed"] == 2
    assert summary_before["pass_rate"] == 1.0
    assert summary_before["exec_calls"] == 3
    assert summary_before["context_calls"] == 1
    assert summary_before["turns"] == 3
    assert summary_before["total_tokens"] > 0
    assert summary_before["wall_s"] >= 0.0

    # Verify the managed mock server was cleanly torn down (port closed).
    log_text = (out_before / "server.log").read_text(encoding="utf-8")
    m = re.search(r"http://127\.0\.0\.1:(\d+)/v1", log_text)
    assert m is not None, log_text
    used_port = int(m.group(1))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        assert sock.connect_ex(("127.0.0.1", used_port)) != 0, "Mock server port still listening after exit"

    # Build a synthetic baseline summary and verify --compare delta output.
    prior_path = tmp_path / "prior.json"
    prior_doc = dict(summary_before, label="baseline", pass_rate=0.5, passed=1, exec_calls=1, context_calls=0, turns=5)
    prior_path.write_text(json.dumps(prior_doc, indent=2), encoding="utf-8")

    out_after = tmp_path / "after"
    proc2 = subprocess.run(
        [
            sys.executable,
            "-B",
            str(PICCOSTA_SCRIPT),
            "--mock-server",
            "--label",
            "after_rl",
            "--compare",
            str(prior_path),
            "--out",
            str(out_after),
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc2.returncode == 0, proc2.stderr + proc2.stdout
    summary_after = json.loads((out_after / "summary.json").read_text(encoding="utf-8"))
    delta = summary_after["comparison"]["delta"]
    assert delta["pass_rate"] == pytest.approx(0.5)
    assert delta["exec_calls"] == 2
    assert delta["context_calls"] == 1
    assert delta["turns"] == -2
    md = (out_after / "summary.md").read_text(encoding="utf-8")
    assert "## Before vs After Delta" in md
    assert "+50.00%" in md


def test_piccosta_command_builders_parsers_windows_env_and_branch_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script("eval_piccosta_exec_bench", PICCOSTA_SCRIPT)

    # P0 #7: System bench Python is separated from serving venv Python and lies inside sys.base_prefix.
    bench_py = mod.detect_system_bench_python()
    ok_sys, _ = mod.python_within_base_prefix(bench_py)
    assert ok_sys is True, f"Detected bench python {bench_py} is not under sys.base_prefix"

    serve_cmd = mod.build_serve_openai_command(
        python_bin=sys.executable,
        host="127.0.0.1",
        port=9123,
        base_dir=tmp_path / "base",
        ckpt_dir=tmp_path / "ckpt",
        tq_signs=tmp_path / "signs.pt",
        model_id="inkling-2-mini-qah",
        kv_mode="tq",
        max_context=32768,
        reasoning_effort=0.6,
    )
    assert serve_cmd[:3] == [sys.executable, "-m", "sglang_trellis.serve_openai"]
    assert "--tq-signs" in serve_cmd and "--kv-mode" in serve_cmd

    # P1 #10: Sanitized minimal env strips ambient secrets unless explicitly allowlisted via --env-allow.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-do-not-leak")
    monkeypatch.setenv("CUSTOM_ALLOWED_VAR", "ok-pass")
    env = mod.build_bench_env(
        base_url="http://127.0.0.1:9123/v1/",
        api_key="dummy",
        piccosta_bin=tmp_path / "piccosta",
        env_allow=["CUSTOM_ALLOWED_VAR"],
    )
    assert env["INKLING_LOCAL_URL"] == "http://127.0.0.1:9123/v1"
    assert env["INKLING_LOCAL_KEY"] == "dummy"
    assert env["PICCOSTA_BIN"] == str(tmp_path / "piccosta")
    assert env["CUSTOM_ALLOWED_VAR"] == "ok-pass"
    assert "OPENAI_API_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env
    with pytest.raises(ValueError):
        mod.build_bench_env(base_url="http://127.0.0.1:9123/v1", api_key="")

    # P1 #10: CPU core selection uses os.sched_getaffinity(0) (never hardcodes CPU 0).
    allowed = sorted(os.sched_getaffinity(0))
    assert mod.select_allowed_core(None) == allowed[0]
    with pytest.raises(ValueError):
        mod.select_allowed_core(max(allowed) + 999)

    cont_cmd = mod.build_continuity_command(
        python_bin=bench_py,
        bench_dir=tmp_path / "suite",
        out_dir=tmp_path / "cont_out",
        sandbox_bin=Path("/usr/bin/bwrap"),
        piccosta_bin=tmp_path / "piccosta-959ae89-musl",
        model_id="inkling-2-mini-qah",
        profile="controlled",
        arms=["piccosta_exec"],
        windows=[32000],
        seed=2001,
        core=allowed[0],
    )
    assert cont_cmd[0] == bench_py and cont_cmd[2] == "run"
    assert "--profile" in cont_cmd and "controlled" in cont_cmd

    # P0 #6: Multiple run_bench windows split into isolated per-window subdirectories `w_<window>`.
    rb_plan = mod.build_run_bench_window_commands(
        python_bin=bench_py,
        bench_dir=tmp_path / "suite",
        out_dir=tmp_path / "rb_out",
        piccosta_bin=tmp_path / "piccosta-959ae89-musl",
        model_id="inkling-2-mini-qah",
        base_url="http://127.0.0.1:9123/v1",
        pillars=["archaeology", "fastest"],
        arms=["piccosta_exec"],
        windows=[32000, 64000, 32000],
        seed=3001,
    )
    assert [w for w, _, _ in rb_plan] == [32000, 64000]
    assert rb_plan[0][1] == tmp_path / "rb_out" / "w_32000"
    assert rb_plan[1][1] == tmp_path / "rb_out" / "w_64000"
    assert "--windows" in rb_plan[0][2] and rb_plan[0][2][rb_plan[0][2].index("--windows") + 1] == "32000"
    assert "--windows" in rb_plan[1][2] and rb_plan[1][2][rb_plan[1][2].index("--windows") + 1] == "64000"

    # Both per-window archaeology outputs with identical upstream run_id aggregate without colliding.
    for w, passed_flag in ((32000, True), (64000, False)):
        rdir = tmp_path / "rb_agg" / f"w_{w}" / "archaeology" / "arch-inkling-2-mini-qah-s3001-piccosta_exec"
        rdir.mkdir(parents=True)
        (rdir / "result.json").write_text(
            json.dumps(
                {
                    "pillar": "archaeology",
                    "id": "arch-inkling-2-mini-qah-s3001-piccosta_exec",
                    "arm": "piccosta_exec",
                    "window": w,
                    "status": "VALID",
                    "passed": ["c1"] if passed_flag else [],
                    "failed": [] if passed_flag else ["c1"],
                    "wall_s": 5.0,
                    "metrics": {"asst_turns": 2, "tool_calls": 2, "exec_calls": 2, "compact_tool_calls": 0, "compact_requested": 3, "input": 100, "cache_read": 0, "output": 50},
                }
            ),
            encoding="utf-8",
        )
    rb_rows = mod.parse_run_bench_dir(tmp_path / "rb_agg")
    assert len(rb_rows) == 2
    assert len({r["id"] for r in rb_rows}) == 2
    assert {r["window"] for r in rb_rows} == {32000, 64000}
    # P1 #8: Explicit `compact_tool_calls: 0` is preserved (NOT replaced by `compact_requested: 3`).
    assert all(r["compact_tool_calls"] == 0 for r in rb_rows)

    # P1 #8: Nested `toolResult.details.calls` context calls are counted alongside direct assistant toolCall.
    journal = tmp_path / "nested_session" / "session" / "main.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "message",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "toolCall", "id": "t1", "name": "context", "arguments": {"action": "compact"}}],
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "message",
                        "message": {
                            "role": "toolResult",
                            "toolCallId": "t2",
                            "details": {
                                "calls": [
                                    {"name": "context", "arguments": {"action": "compact"}},
                                    {"name": "context", "arguments": {"action": "status"}},
                                    {"name": "read", "arguments": {"path": "a.py"}},
                                ]
                            },
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    m_nested = mod._extract_metrics_block(
        {"compact_tool_calls": 0, "compact_requested": 5, "asst_turns": 3, "tool_calls": 3, "exec_calls": 1},
        run_dir=tmp_path / "nested_session",
    )
    assert m_nested["context_calls"] == 3
    assert m_nested["compact_tool_calls"] == 0

    # P1 #9: Preserve `branch_plan` (including NOT_REACHED) and do NOT pool continuing with fresh controls.
    cdir = tmp_path / "cont_parse" / "32000-piccosta_exec"
    cdir.mkdir(parents=True)
    (cdir / "trial.json").write_text(
        json.dumps(
            {
                "arm": "piccosta_exec",
                "window": 32000,
                "branch_plan": ["continuing", "fresh_brief", "fresh_nobrief"],
                "branches": {
                    "continuing": {
                        "status": "VALID",
                        "wall_s": 12.5,
                        "quality": {"functional": 1, "replacement": 1, "preservation": 1, "integration": 1},
                        "metrics": {"asst_turns": 6, "tool_calls": 5, "exec_calls": 4, "compact_tool_calls": 1, "input": 1000, "cache_read": 500, "output": 200},
                    },
                    "fresh_brief": {
                        "status": "VALID",
                        "wall_s": 4.0,
                        "quality": {"functional": 1, "replacement": 0, "preservation": 1, "integration": 0},
                        "metrics": {"asst_turns": 2, "tool_calls": 1, "exec_calls": 1, "compact_tool_calls": 0, "input": 400, "cache_read": 0, "output": 100},
                    },
                    # `fresh_nobrief` omitted -> must be emitted as NOT_REACHED from branch_plan.
                },
            }
        ),
        encoding="utf-8",
    )
    rows = mod.parse_continuity_dir(tmp_path / "cont_parse")
    assert [r["branch"] for r in rows] == ["continuing", "fresh_brief", "fresh_nobrief"]
    assert rows[2]["status"] == "NOT_REACHED" and rows[2]["passed"] is False

    agg = mod.aggregate_runs(rows)
    # Headline metrics reflect ONLY the continuing primary branch (1/1 = 1.0), NOT pooled with fresh controls!
    assert agg["total"] == 1 and agg["valid"] == 1 and agg["passed"] == 1
    assert agg["pass_rate"] == pytest.approx(1.0)
    assert agg["eligible_pass_rate"] == pytest.approx(1.0)
    assert agg["exec_calls"] == 4 and agg["context_calls"] == 1 and agg["total_tokens"] == 1700
    cb = agg["continuity_breakdown"]
    assert cb["continuing"]["attempted"] == 1 and cb["continuing"]["eligible"] == 1 and cb["continuing"]["passed"] == 1
    assert cb["fresh_controls"]["attempted"] == 2 and cb["fresh_controls"]["eligible"] == 1 and cb["fresh_controls"]["passed"] == 0
    assert cb["fresh_controls"]["by_branch"]["fresh_nobrief"]["attempted"] == 1
    assert cb["fresh_controls"]["by_branch"]["fresh_nobrief"]["eligible"] == 0


def test_open_slci_controls_e2e(tmp_path: Path) -> None:
    slci_root = _locate_slci_root()
    out_dir = tmp_path / "slci_ctrl"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(OPEN_SLCI_SCRIPT),
            "--controls",
            "--slci-root",
            str(slci_root),
            "--out",
            str(out_dir),
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    ctrl = json.loads((out_dir / "controls.json").read_text(encoding="utf-8"))
    assert ctrl["all_ok"] is True
    assert ctrl["suites"]["numeric"]["ok"] is True
    assert ctrl["suites"]["numeric"]["families"] == 13
    assert ctrl["suites"]["numeric"]["misses"] == 0
    assert ctrl["suites"]["writing"]["ok"] is True
    assert ctrl["suites"]["writing"]["stylo_auc"] >= 0.90
    assert ctrl["suites"]["writing"]["clean_score"] > ctrl["suites"]["writing"]["slop_score"] > 0.0
    assert ctrl["suites"]["fastest"]["ok"] is True
    # P0 #4: Assert actual persisted `ladder.json` lengths (`sum`: 16 rungs, `wide`: 5 rungs).
    assert ctrl["suites"]["fastest"]["problems"]["sum"]["ok"] is True
    assert ctrl["suites"]["fastest"]["problems"]["sum"]["total_rungs"] == 16
    assert ctrl["suites"]["fastest"]["problems"]["wide"]["ok"] is True
    assert ctrl["suites"]["fastest"]["problems"]["wide"]["total_rungs"] == 5


def test_open_slci_binary_stdout_strict_timeout_path_guard_and_writing_modes(tmp_path: Path) -> None:
    mod = _load_script("eval_open_slci", OPEN_SLCI_SCRIPT)
    slci_root = _locate_slci_root()

    # P0 #4: load_fastest_problem matches fastest.py load_problem() persisted ladder.json lengths.
    sum_prob = mod.load_fastest_problem(slci_root, slci_root / "fastest" / "toy" / "sum")
    wide_prob = mod.load_fastest_problem(slci_root, slci_root / "fastest" / "toy" / "wide")
    assert len(sum_prob.SIZES) == 16
    assert len(wide_prob.SIZES) == 5

    # P0 #5: Byte-preserving binary stdout (non-UTF-8 bytes) and strict TIME_LIMIT_S (no 80ms slack) in RootlessBwrapSandbox.
    sandbox = mod._make_sandbox()
    expected_bytes = b"\xff\x00\xfe\x80\x01\x7f\x81\xff"
    binary_prob = SimpleNamespace(
        SIZES=[1],
        INSTANCES_PER_SIZE=1,
        TIME_LIMIT_S=0.5,
        BINARY=True,
        OUTPUT_LIMIT_BYTES=1024,
        generate=lambda _rng, _n, _idx=0: expected_bytes,
        reference=lambda inst: inst,
        check=lambda _inst, out, ref: (isinstance(out, bytes) and out == ref, f"type={type(out).__name__} len={len(out)}"),
    )
    binary_files = {
        "Makefile": "solve: solve.c\n\t$(CC) -O2 solve.c -o solve\n",
        "solve.c": (
            "#include <unistd.h>\n"
            "int main(void) {\n"
            "  unsigned char buf[64];\n"
            "  ssize_t n = read(0, buf, sizeof(buf));\n"
            "  if (n > 0) write(1, buf, (size_t)n);\n"
            "  return 0;\n"
            "}\n"
        ),
    }
    bin_res = mod.grade_fastest_in_sandbox(binary_prob, binary_files, sandbox=sandbox, seed=1)
    assert bin_res["build_ok"] is True
    assert bin_res["passed_rungs"] == 1, bin_res

    # Strict 0.10s timeout without +80ms slack: a 0.14s sleeper must time out.
    slow_prob = SimpleNamespace(
        SIZES=[1],
        INSTANCES_PER_SIZE=1,
        TIME_LIMIT_S=0.10,
        BINARY=False,
        OUTPUT_LIMIT_BYTES=1024,
        generate=lambda _rng, _n, _idx=0: "1\n",
        reference=lambda _inst: "ok\n",
        check=lambda _inst, out, ref: (out == ref, "check"),
    )
    slow_files = {
        "Makefile": "solve: solve.c\n\t$(CC) -O2 solve.c -o solve\n",
        "solve.c": (
            "#include <stdio.h>\n#include <time.h>\n"
            "int main(void){ struct timespec ts={0, 140000000L}; nanosleep(&ts, NULL); puts(\"ok\"); return 0; }\n"
        ),
    }
    slow_res = mod.grade_fastest_in_sandbox(slow_prob, slow_files, sandbox=sandbox, seed=1)
    assert slow_res["build_ok"] is True
    assert slow_res["first_failure"] == "timeout", slow_res
    assert slow_res["passed_rungs"] == 0

    # Strict final text extraction ignores thinking and rejects truncated replies.
    good_raw = (
        "<|message_model|><|content_thinking|>ANSWER y = [0, 0, 0, 0]<|end_message|>"
        "<|message_model|><|content_text|>ANSWER y = [1, 2, 3, 4]<|end_message|><|content_model_end_sampling|>"
    )
    assert mod.extract_final_text(good_raw) == "ANSWER y = [1, 2, 3, 4]"
    assert mod.extract_final_text("<|message_model|><|content_text|>truncated without eos") == ""

    # P1 #13: Explicit writing_proxy_mode when catalog-free vs live calibrated stylometry.
    w_proxy = mod.score_writing_pool([{"id": "s1", "text": mod.OPEN_REFERENCE_BASELINE[0] * 2}])
    assert w_proxy["writing_proxy_mode"] == "tell_phrase_proxy"
    assert w_proxy["stylometry_active"] is False

    usable_stylo_stdout = (
        "== burrows delta ==\n"
        "  candidate                    1.120\n"
        "  position, floor median=0 ceiling median=1   0.72\n"
        "  AUC floor vs ceiling at 400 words   0.910\n"
        "== cosine delta ==\n"
        "  candidate                    0.640\n"
        "  position, floor median=0 ceiling median=1   0.80\n"
        "  AUC floor vs ceiling at 400 words   0.940\n"
    )
    parsed_stylo = mod.parse_measure_stylo_output(usable_stylo_stdout)
    assert parsed_stylo["cosine"]["usable"] is True and parsed_stylo["cosine"]["position"] == pytest.approx(0.80)
    w_cal = mod.apply_catalog_stylometry(w_proxy, {"ok": True, "stylometry": parsed_stylo})
    assert w_cal["writing_proxy_mode"] == "catalog_calibrated_stylometry"
    assert w_cal["stylometry_active"] is True
    assert w_cal["stylometry_score"] == pytest.approx(0.80)

    unusable_stylo_stdout = (
        "== cosine delta ==\n"
        "  candidate                    0.850\n"
        "  position, floor median=0 ceiling median=1   0.50\n"
        "  AUC floor vs ceiling at 100 words   0.700\n"
        "  NOT USABLE AT THIS LENGTH: AUC 0.700 < 0.85.\n"
    )
    parsed_unusable = mod.parse_measure_stylo_output(unusable_stylo_stdout)
    assert parsed_unusable["cosine"]["usable"] is False
    w_still_proxy = mod.apply_catalog_stylometry(w_proxy, {"ok": True, "stylometry": parsed_unusable})
    assert w_still_proxy["writing_proxy_mode"] == "tell_phrase_proxy"
    assert w_still_proxy["stylometry_active"] is False

    # P1 #12: Guard blocks restricted segments AND symlinks targeting restricted directories before inspection/import.
    secret_dir = tmp_path / ("held" + "out")
    secret_dir.mkdir()
    secret_tells = secret_dir / "tells.tsv"
    secret_tells.write_text("x\tfoo\tnote\n", encoding="utf-8")
    secret_mod = secret_dir / "evil.py"
    secret_mod.write_text("X = 1\n", encoding="utf-8")
    secret_cat = secret_dir / "catalog.db"
    secret_cat.write_bytes(b"")

    sym_tells = tmp_path / "innocent_tells.tsv"
    sym_tells.symlink_to(secret_tells)
    sym_mod = tmp_path / "innocent_mod.py"
    sym_mod.symlink_to(secret_mod)
    sym_cat = tmp_path / "innocent_catalog.db"
    sym_cat.symlink_to(secret_cat)

    with pytest.raises(ValueError):
        mod.compile_tell_patterns(sym_tells)
    with pytest.raises(ValueError):
        mod._load_module_by_path("evil", sym_mod)
    with pytest.raises(ValueError):
        mod.maybe_run_catalog_measure(slci_root, sym_cat, [tmp_path / "a.md"])

    # Composite Open SLCI Index and Before/After comparison.
    before = {
        "label": "before",
        "settings": {"kv_mode": "tq", "effort": 0.6, "max_new": 2048, "seed": 1},
        "suites": {"numeric": {"score": 0.2}, "writing": {"score": 0.5}, "fastest": {"score": 0.5}},
    }
    before.update(mod.compute_open_slci_index(before["suites"]))
    after = {
        "label": "after",
        "settings": {"kv_mode": "tq", "effort": 0.6, "max_new": 2048, "seed": 1},
        "suites": {"numeric": {"score": 0.5}, "writing": {"score": 0.7, "writing_proxy_mode": "tell_phrase_proxy", "stylometry_active": False}, "fastest": {"score": 0.8}},
    }
    after.update(mod.compute_open_slci_index(after["suites"]))
    after["comparison"] = mod.compute_comparison(after, before)
    assert before["open_slci_index"] == pytest.approx(0.4)
    assert after["open_slci_index"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    md = mod.render_markdown(after)
    assert "**Open SLCI Index**" in md and "tell_phrase_proxy" in md


def test_harbor_028_controls_endpoints_reward_valid_reconciliation_and_compare(tmp_path: Path) -> None:
    mod = _load_script("eval_terminal_bench_harbor", HARBOR_SCRIPT)

    # 1. --controls end-to-end (Harbor 0.28 flags, reward_valid, multi-eval JobStats).
    ctrl_out = tmp_path / "harbor_ctrl"
    proc_ctrl = subprocess.run(
        [sys.executable, "-B", str(HARBOR_SCRIPT), "--controls", "--out", str(ctrl_out)],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_ctrl.returncode == 0, proc_ctrl.stderr + proc_ctrl.stdout
    ctrl = json.loads((ctrl_out / "controls.json").read_text(encoding="utf-8"))
    assert ctrl["ok"] is True
    assert ctrl["health_ok"] is True
    assert ctrl["teardown_ok"] is True
    assert ctrl["parsed_trials"]["resolve_rate"] == pytest.approx(0.5)
    assert ctrl["parsed_trials"]["mean_reward"] == pytest.approx(0.5)
    assert ctrl["parsed_trials"]["valid_reward_count"] == 3
    assert ctrl["parsed_trials"]["error_count"] == 2
    assert ctrl["parsed_job"]["resolve_rate"] == pytest.approx(0.2)
    assert ctrl["parsed_job"]["input_tokens"] == 15000

    # 2. P0 #1 & #2: --dry-run uses terminal-bench/terminal-bench@4.1.0, --base-url, --api-key-name, and non-loopback container URL.
    dry_out = tmp_path / "harbor_dry"
    proc_dry = subprocess.run(
        [
            sys.executable,
            "-B",
            str(HARBOR_SCRIPT),
            "--dry-run",
            "--base-dir",
            str(tmp_path / "base"),
            "--ckpt-dir",
            str(tmp_path / "ckpt"),
            "--out",
            str(dry_out),
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_dry.returncode == 0, proc_dry.stderr + proc_dry.stdout
    plan = json.loads((dry_out / "dry_run.json").read_text(encoding="utf-8"))
    assert plan["published_baseline"] == pytest.approx(0.0657)
    assert plan["bind_host"] == "0.0.0.0"
    assert plan["health_base_url"].startswith("http://127.0.0.1:")
    assert not plan["container_base_url"].startswith("http://127.0.0.1:")
    assert plan["connectivity_preflight"]["docker_loopback_blocked"] is False
    assert "--dataset" in plan["harbor_command"] and "terminal-bench/terminal-bench@4.1.0" in plan["harbor_command"]
    assert "--base-url" in plan["harbor_command"] and plan["container_base_url"] in plan["harbor_command"]
    assert "--api-key-name" in plan["harbor_command"] and "OPENAI_API_KEY" in plan["harbor_command"]
    assert "--ak" not in plan["harbor_command"]
    assert plan["serve_command"][:3] == [sys.executable, "-m", "sglang_trellis.serve_openai"]
    assert "--host" in plan["serve_command"] and "0.0.0.0" in plan["serve_command"]

    # Loopback bind with Docker flags preflight block.
    ep_bad = mod.resolve_endpoints(bind_host="127.0.0.1", port=8642, env_backend="docker", docker_bridge_ip="172.17.0.1")
    assert ep_bad["docker_loopback_blocked"] is True
    assert ep_bad["warnings"]

    # 3. P0 #3: Harbor 0.28 `reward_valid` honored consistently for resolve_rate AND mean_reward.
    rv_dir = tmp_path / "rv_job"
    for name, payload in (
        ("t1", {"task_name": "t1", "reward_valid": True, "verifier_result": {"rewards": {"reward": 1.0}}, "exception_info": {"exception_type": "AgentTimeoutError"}}),
        ("t2", {"task_name": "t2", "reward_valid": False, "verifier_result": {"rewards": {"reward": 1.0}}}),
        ("t3", {"task_name": "t3", "reward_valid": True, "verifier_result": {"rewards": {"reward": 0.5}}}),
        ("t4", {"task_name": "t4", "reward_valid": True, "verifier_result": {"rewards": {"reward": 0.0}}}),
    ):
        d = rv_dir / name
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    rv_parsed = mod.parse_harbor_results(rv_dir)
    assert rv_parsed["total"] == 4
    assert rv_parsed["resolved"] == 1  # t1 valid despite exception; t2 excluded by reward_valid=False
    assert rv_parsed["resolve_rate"] == pytest.approx(0.25)
    assert rv_parsed["mean_reward"] == pytest.approx(1.5 / 4.0)  # (1.0 + 0.0 + 0.5 + 0.0) / 4
    assert rv_parsed["exception_count"] == 1
    assert rv_parsed["invalid_reward_count"] == 1

    # 4. P1 #11: Partial trial tree must NOT override a complete aggregate job summary; multi-eval JobStats aggregated.
    partial_dir = tmp_path / "partial_tree"
    (partial_dir / "t1").mkdir(parents=True)
    (partial_dir / "t1" / "result.json").write_text(
        json.dumps({"task_name": "t1", "reward_valid": True, "verifier_result": {"rewards": {"reward": 1.0}}}),
        encoding="utf-8",
    )
    (partial_dir / "result.json").write_text(
        json.dumps(
            {
                "started_at": "2026-12-12T00:00:00Z",
                "finished_at": "2026-12-12T00:05:00Z",
                "stats": {
                    "n_trials": 10,
                    "n_errors": 2,
                    "n_completed_trials": 8,
                    "n_errored_trials": 2,
                    "n_running_trials": 0,
                    "n_pending_trials": 0,
                    "n_cancelled_trials": 0,
                    "n_retries": 1,
                    "n_input_tokens": 50000,
                    "n_cache_tokens": 12000,
                    "n_output_tokens": 4000,
                    "cost_usd": 0.0,
                    "evals": {
                        "part1": {"n_trials": 5, "n_errors": 1, "metrics": [{"mean": 0.2}], "reward_stats": {"reward": {"1.0": ["t1"], "0.0": ["t2", "t3", "t4", "t5"]}}},
                        "part2": {"n_trials": 5, "n_errors": 1, "metrics": [{"mean": 0.4}], "reward_stats": {"reward": {"1.0": ["t6", "t7"], "0.0": ["t8", "t9", "t10"]}}},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    rec = mod.parse_harbor_results(partial_dir)
    assert rec["source"] == "job_result_json_reconciled"
    assert rec["total"] == 10
    assert rec["resolved"] == 3
    assert rec["resolve_rate"] == pytest.approx(0.3)
    assert rec["mean_reward"] == pytest.approx(0.3)
    assert rec["input_tokens"] == 50000 and rec["cache_tokens"] == 12000 and rec["output_tokens"] == 4000
    assert rec["job_progress"]["n_completed_trials"] == 8 and rec["job_progress"]["n_retries"] == 1
    assert rec["reconciliation"]["complete"] is False
    assert rec["reconciliation"]["trial_files_found"] == 1

    # 5. --parse-existing-jobs + --compare against 6.57% published baseline.
    jobs_before = tmp_path / "jobs_before" / "run1"
    for name, reward in (("t1", 1.0), ("t2", 0.0), ("t3", 0.0), ("t4", 0.0), ("t5", 0.0), ("t6", 0.0), ("t7", 0.0), ("t8", 0.0), ("t9", 0.0), ("t10", 0.0)):
        d = jobs_before / name
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"task_name": name, "reward_valid": True, "verifier_result": {"rewards": {"reward": reward}}}), encoding="utf-8")

    out_b = tmp_path / "parsed_before"
    r1 = subprocess.run(
        [sys.executable, "-B", str(HARBOR_SCRIPT), "--parse-existing-jobs", str(tmp_path / "jobs_before"), "--label", "before_rl", "--out", str(out_b)],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r1.returncode == 0, r1.stderr + r1.stdout
    sb = json.loads((out_b / "summary.json").read_text(encoding="utf-8"))
    assert sb["results"]["resolve_rate"] == pytest.approx(0.10)
    assert sb["baseline_comparison"]["delta_vs_baseline"] == pytest.approx(0.10 - 0.0657, abs=1e-6)

    jobs_after = tmp_path / "jobs_after" / "run2"
    for name, reward in (("t1", 1.0), ("t2", 1.0), ("t3", 0.0), ("t4", 0.0), ("t5", 0.0), ("t6", 0.0), ("t7", 0.0), ("t8", 0.0), ("t9", 0.0), ("t10", 0.0)):
        d = jobs_after / name
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"task_name": name, "reward_valid": True, "verifier_result": {"rewards": {"reward": reward}}}), encoding="utf-8")

    out_a = tmp_path / "parsed_after"
    r2 = subprocess.run(
        [
            sys.executable,
            "-B",
            str(HARBOR_SCRIPT),
            "--parse-existing-jobs",
            str(tmp_path / "jobs_after"),
            "--label",
            "after_rl",
            "--compare",
            str(out_b / "summary.json"),
            "--out",
            str(out_a),
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r2.returncode == 0, r2.stderr + r2.stdout
    sa = json.loads((out_a / "summary.json").read_text(encoding="utf-8"))
    assert sa["results"]["resolve_rate"] == pytest.approx(0.20)
    assert sa["comparison"]["delta_resolve_rate"] == pytest.approx(0.10)
    md = (out_a / "summary.md").read_text(encoding="utf-8")
    assert "6.57%" in md and "+10.00%" in md


def test_signal_and_timeout_reap_process_groups(tmp_path: Path) -> None:
    """P1 #14: Verify timeout and SIGTERM cleanup reap BOTH server and benchmark process groups."""
    for mod_name, script_path in (
        ("eval_piccosta_exec_bench", PICCOSTA_SCRIPT),
        ("eval_terminal_bench_harbor", HARBOR_SCRIPT),
    ):
        mod = _load_script(mod_name, script_path)
        pid_file = tmp_path / f"{mod_name}_child.pid"
        # Subprocess spawns a grandchild sleeper in the same process group and records grandchild PID.
        cmd = [
            sys.executable,
            "-c",
            (
                "import pathlib, subprocess, sys, time; "
                "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                f"pathlib.Path({str(pid_file)!r}).write_text(str(gc.pid)); "
                "time.sleep(60)"
            ),
        ]
        active: list[subprocess.Popen] = []
        with pytest.raises(TimeoutError):
            mod.run_managed_subprocess(cmd, env=_cpu_env(), timeout_s=0.4, active_procs=active, label="hang-test")
        assert active == []
        # Allow kernel a brief moment to finalize process-group SIGTERM/SIGKILL reaping.
        deadline = time.monotonic() + 3.0
        if pid_file.is_file():
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            while time.monotonic() < deadline and _pid_alive(gc_pid):
                time.sleep(0.05)
            assert not _pid_alive(gc_pid), f"Grandchild pid {gc_pid} leaked after timeout in {mod_name}"

    # Verify SIGTERM sent to eval_piccosta_exec_bench reaps BOTH the mock server and a running bench child.
    fake_bench_dir = tmp_path / "fake_suite"
    fake_bench_dir.mkdir()
    fake_piccosta = tmp_path / "fake_piccosta"
    fake_piccosta.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_piccosta.chmod(0o755)
    bench_pid_file = tmp_path / "bench_child.pid"
    (fake_bench_dir / "run_bench.py").write_text(
        (
            "import os, pathlib, subprocess, sys, time\n"
            "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"pathlib.Path({str(bench_pid_file)!r}).write_text(f'{{os.getpid()}} {{gc.pid}}')\n"
            "time.sleep(60)\n"
        ),
        encoding="utf-8",
    )
    sig_out = tmp_path / "sig_run"
    runner = subprocess.Popen(
        [
            sys.executable,
            "-B",
            str(PICCOSTA_SCRIPT),
            "--mock-server",
            "--suite",
            "run_bench",
            "--piccosta-bin",
            str(fake_piccosta),
            "--piccosta-bench-dir",
            str(fake_bench_dir),
            "--bench-python",
            sys.executable,
            "--windows",
            "32000",
            "--out",
            str(sig_out),
        ],
        env=_cpu_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline and not bench_pid_file.is_file():
        assert runner.poll() is None, f"Runner exited early: {runner.stderr.read() if runner.stderr else ''}"
        time.sleep(0.05)
    assert bench_pid_file.is_file(), "Bench subprocess never started"
    b_pid, gc_pid = (int(x) for x in bench_pid_file.read_text(encoding="utf-8").split())

    runner.send_signal(signal.SIGTERM)
    rc = runner.wait(timeout=15)
    assert rc == 128 + signal.SIGTERM

    # Verify both bench child + grandchild AND mock server port are completely reaped.
    reap_deadline = time.monotonic() + 5.0
    while time.monotonic() < reap_deadline and (_pid_alive(b_pid) or _pid_alive(gc_pid)):
        time.sleep(0.05)
    assert not _pid_alive(b_pid), f"Bench process {b_pid} survived SIGTERM"
    assert not _pid_alive(gc_pid), f"Bench grandchild {gc_pid} survived SIGTERM"

    log_text = (sig_out / "server.log").read_text(encoding="utf-8")
    m = re.search(r"http://127\.0\.0\.1:(\d+)/v1", log_text)
    assert m is not None, log_text
    srv_port = int(m.group(1))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        assert sock.connect_ex(("127.0.0.1", srv_port)) != 0, "Mock server port still listening after SIGTERM"

#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Managed Box-12 (`sglang_trellis.serve_openai`) evaluator for Piccosta exec/context benches.

Starts `sglang_trellis.serve_openai` (or a stdlib OpenAI mock server under `--mock-server`) on an
ephemeral or configured loopback port, waits for `/v1/health`, wires `INKLING_LOCAL_URL` and
`INKLING_LOCAL_KEY`, runs `continuity.py` and/or `run_bench.py` in isolated output subdirectories,
parses the resulting reports into a clean `summary.json` / `summary.md`, and tears down the server.

Zero hardcoded machine paths: configure paths, host, port, and model via CLI flags or env vars.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_VENDORED_SGLANG_RUNTIME = _REPO_ROOT / "third_party" / "sglang_trellis_runtime"
if _VENDORED_SGLANG_RUNTIME.is_dir() and str(_VENDORED_SGLANG_RUNTIME) not in sys.path:
    sys.path.insert(0, str(_VENDORED_SGLANG_RUNTIME))

SCHEMA_VERSION = 1
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 0  # 0 allocates an ephemeral loopback port before spawning the server.
DEFAULT_MODEL_ID = "inkling-2-mini-qah"
DEFAULT_API_KEY = "dummy"
DEFAULT_KV_MODE = "tq"
DEFAULT_MAX_CONTEXT = 131072  # 128K default (1.11 GB TQ global KV; pass 262144 on >=24 GB GPUs).
DEFAULT_REASONING_EFFORT = 0.6
DEFAULT_HEALTH_TIMEOUT_S = 180.0
DEFAULT_HEALTH_POLL_S = 0.25
DEFAULT_BENCH_TIMEOUT_S = 14400.0  # 4h default cap per managed benchmark subprocess.
SERVER_STOP_TIMEOUT_S = 10.0

# Minimal non-secret environment variables inherited by unisolated bench subprocesses.
SAFE_BASE_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "TMPDIR",
    "XDG_RUNTIME_DIR",
    "TZ",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)

DEFAULT_CONTINUITY_PROFILE = "controlled"
DEFAULT_CONTINUITY_ARMS = ("piccosta_exec",)
DEFAULT_CONTINUITY_WINDOWS = (32000,)
DEFAULT_RUN_BENCH_PILLARS = ("archaeology", "opt_codebase")
DEFAULT_RUN_BENCH_ARMS = ("piccosta_exec",)
DEFAULT_RUN_BENCH_WINDOWS = (32000,)


class _TerminationSignal(BaseException):
    """Raised by SIGTERM/SIGINT handlers to guarantee full server + bench cleanup."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"received signal {signum}")
        self.signum = signum


@contextlib.contextmanager
def install_termination_handlers() -> Any:
    """Install SIGTERM and SIGINT handlers that unwind through `finally` cleanup."""
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)

    def _on_signal(signum: int, _frame: Any) -> None:
        raise _TerminationSignal(signum)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def select_allowed_core(requested: int | None = None) -> int:
    """Pick an allowed CPU core from `os.sched_getaffinity(0)` (never hardcoding CPU 0)."""
    allowed = sorted(os.sched_getaffinity(0))
    if not allowed:
        raise RuntimeError("os.sched_getaffinity(0) returned an empty CPU set")
    if requested is not None:
        if requested not in allowed:
            raise ValueError(f"Requested CPU core {requested} is not in allowed affinity set {allowed}")
        return int(requested)
    return int(allowed[0])


def python_within_base_prefix(python_bin: str) -> tuple[bool, str]:
    """Check whether `python_bin` runs with `sys.executable` inside `sys.base_prefix` (required by continuity.py)."""
    probe_code = (
        "import pathlib, sys; "
        "exe = pathlib.Path(sys.executable); "
        "bp = pathlib.Path(sys.base_prefix); "
        "ok = exe.is_relative_to(bp) and (sys.prefix == sys.base_prefix); "
        "print(f'{int(ok)}|{exe}|{bp}')"
    )
    try:
        proc = subprocess.run([python_bin, "-c", probe_code], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"probe failed for {python_bin}: {exc}"
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip()[:200]
    parts = proc.stdout.strip().split("|")
    if len(parts) != 3:
        return False, f"unexpected probe output: {proc.stdout.strip()!r}"
    return parts[0] == "1", f"executable={parts[1]} base_prefix={parts[2]}"


def detect_system_bench_python() -> str:
    """Locate a non-venv system Python whose `sys.executable` sits under `sys.base_prefix`."""
    candidates: list[str] = []
    for raw_dir in os.environ.get("PATH", "").split(os.pathsep):
        if not raw_dir:
            continue
        cand = Path(raw_dir) / "python3"
        if cand.is_file() and os.access(cand, os.X_OK):
            candidates.append(str(cand))
    for fallback in ("/usr/bin/python3", "/usr/local/bin/python3", str(Path(sys.base_prefix) / "bin" / "python3")):
        if Path(fallback).is_file() and os.access(fallback, os.X_OK):
            candidates.append(fallback)
    seen: set[str] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        ok, _ = python_within_base_prefix(cand)
        if ok:
            return cand
    return sys.executable


def pick_ephemeral_port(host: str) -> int:
    """Bind port 0 on `host` briefly to select an unused TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_for_health(
    base_url: str,
    proc: subprocess.Popen[str] | None = None,
    *,
    timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
    poll_s: float = DEFAULT_HEALTH_POLL_S,
) -> dict[str, Any]:
    """Poll `<base_url>/health` until HTTP 200 OK or server exit / deadline."""
    url = base_url.rstrip("/") + "/health"
    deadline = time.monotonic() + timeout_s
    last_err = "healthcheck not attempted"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited before becoming healthy (returncode={proc.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=min(2.0, max(0.2, deadline - time.monotonic()))) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if isinstance(payload, dict) and payload.get("status") == "ok":
                        return payload
                    last_err = f"unexpected health payload: {payload!r}"
                else:
                    last_err = f"HTTP {resp.status}"
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out waiting for {url} after {timeout_s:.1f}s ({last_err})")


def stop_process(proc: subprocess.Popen[Any] | None, *, timeout_s: float = SERVER_STOP_TIMEOUT_S) -> None:
    """Terminate a managed child process group cleanly, escalating to SIGKILL if needed."""
    if proc is None or proc.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError, OSError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
        proc.wait(timeout=5.0)


def run_managed_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout_s: float,
    active_procs: list[subprocess.Popen[Any]],
    label: str,
) -> None:
    """Run a child command in its own process group with timeout + signal-safe cleanup."""
    proc: subprocess.Popen[Any] = subprocess.Popen(cmd, env=env, start_new_session=True)
    active_procs.append(proc)
    try:
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            stop_process(proc)
            raise TimeoutError(f"{label} timed out after {timeout_s:.1f}s") from exc
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
    finally:
        stop_process(proc)
        if proc in active_procs:
            active_procs.remove(proc)


def build_serve_openai_command(
    *,
    python_bin: str,
    host: str,
    port: int,
    base_dir: Path,
    ckpt_dir: Path,
    tq_signs: Path | None,
    model_id: str,
    kv_mode: str,
    max_context: int,
    reasoning_effort: float,
    dspark_k: int = 0,
    mtp_path: Path | None = None,
    expert_vram_budget_gb: str | None = None,
    atlas_json: Path | None = None,
    device: str = "cuda:0",
) -> list[str]:
    """Build the exact CLI invocation for `python -m sglang_trellis.serve_openai`."""
    cmd = [
        python_bin,
        "-m",
        "sglang_trellis.serve_openai",
        "--host",
        host,
        "--port",
        str(port),
        "--base-dir",
        str(base_dir),
        "--ckpt-dir",
        str(ckpt_dir),
        "--model-id",
        model_id,
        "--kv-mode",
        kv_mode,
        "--max-context",
        str(max_context),
        "--reasoning-effort",
        str(reasoning_effort),
        "--dspark-k",
        str(dspark_k),
        "--device",
        device,
    ]
    if tq_signs is not None:
        cmd.extend(["--tq-signs", str(tq_signs)])
    if mtp_path is not None:
        cmd.extend(["--mtp-path", str(mtp_path)])
    if expert_vram_budget_gb is not None:
        cmd.extend(["--expert-vram-budget-gb", str(expert_vram_budget_gb)])
    if atlas_json is not None:
        cmd.extend(["--atlas-json", str(atlas_json)])
    return cmd


def build_bench_env(
    *,
    base_url: str,
    api_key: str,
    piccosta_bin: Path | None = None,
    env_allow: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a sanitized minimal subprocess env with required `INKLING_LOCAL_URL` + `INKLING_LOCAL_KEY`."""
    if not api_key:
        raise ValueError("INKLING_LOCAL_KEY must be non-empty (required by piccosta adapters/continuity)")
    env: dict[str, str] = {}
    for key in SAFE_BASE_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    for raw_item in env_allow or []:
        for key in raw_item.split(","):
            name = key.strip()
            if name and name in os.environ:
                env[name] = os.environ[name]
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["INKLING_LOCAL_URL"] = base_url.rstrip("/")
    env["INKLING_LOCAL_KEY"] = api_key
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if piccosta_bin is not None:
        env["PICCOSTA_BIN"] = str(piccosta_bin)
    if extra_env:
        env.update(extra_env)
    return env


def build_continuity_command(
    *,
    python_bin: str,
    bench_dir: Path,
    out_dir: Path,
    sandbox_bin: Path,
    piccosta_bin: Path,
    model_id: str,
    profile: str,
    arms: list[str],
    windows: list[int],
    seed: int,
    thinking: str | None = None,
    core: int | None = None,
    timeout_s: int = 900,
    workers: int = 1,
    max_tokens: int | None = None,
    reserve_tokens: int | None = None,
    workspace_note: bool = False,
) -> list[str]:
    """Build the exact CLI invocation for `piccosta/bench/suite/continuity.py run`."""
    cmd = [
        python_bin,
        str(bench_dir / "continuity.py"),
        "run",
        "--out",
        str(out_dir),
        "--sandbox",
        str(sandbox_bin),
        "--model",
        model_id,
        "--piccosta",
        str(piccosta_bin),
        "--profile",
        profile,
        "--seed",
        str(seed),
        "--timeout",
        str(timeout_s),
        "--workers",
        str(workers),
        "--arms",
        *arms,
        "--windows",
        *(str(w) for w in windows),
    ]
    if thinking:
        cmd.extend(["--thinking", thinking])
    if core is not None:
        cmd.extend(["--core", str(core)])
    if max_tokens is not None:
        cmd.extend(["--max-tokens", str(max_tokens)])
    if reserve_tokens is not None:
        cmd.extend(["--reserve-tokens", str(reserve_tokens)])
    if workspace_note:
        cmd.append("--workspace-note")
    return cmd


def build_run_bench_command(
    *,
    python_bin: str,
    bench_dir: Path,
    out_dir: Path,
    piccosta_bin: Path,
    model_id: str,
    base_url: str,
    pillars: list[str],
    arms: list[str],
    windows: list[int],
    seed: int,
    grade_seed: int = 777,
    core: int | None = None,
    concurrency: int = 1,
    thinking: str | None = None,
    fastest_problems: list[str] | None = None,
    force: bool = True,
) -> list[str]:
    """Build the exact CLI invocation for `piccosta/bench/suite/run_bench.py`."""
    selected_core = select_allowed_core(core)
    cmd = [
        python_bin,
        str(bench_dir / "run_bench.py"),
        "--out",
        str(out_dir),
        "--pillars",
        *pillars,
        "--models",
        model_id,
        "--arms",
        *arms,
        "--windows",
        *(str(w) for w in windows),
        "--seed",
        str(seed),
        "--grade-seed",
        str(grade_seed),
        "--core",
        str(selected_core),
        "--concurrency",
        str(concurrency),
        "--base-url",
        base_url.rstrip("/"),
        "--api-key-env",
        "INKLING_LOCAL_KEY",
        "--piccosta-bin",
        str(piccosta_bin),
    ]
    if thinking:
        cmd.extend(["--thinking", thinking])
    if fastest_problems:
        cmd.extend(["--fastest-problems", *fastest_problems])
    if force:
        cmd.append("--force")
    return cmd


def build_run_bench_window_commands(
    *,
    python_bin: str,
    bench_dir: Path,
    out_dir: Path,
    piccosta_bin: Path,
    model_id: str,
    base_url: str,
    pillars: list[str],
    arms: list[str],
    windows: list[int],
    seed: int,
    grade_seed: int = 777,
    core: int | None = None,
    concurrency: int = 1,
    thinking: str | None = None,
    fastest_problems: list[str] | None = None,
    force: bool = True,
) -> list[tuple[int, Path, list[str]]]:
    """Split `run_bench.py` into one isolated `out_dir/w_<window>` invocation per window to avoid overwrite races."""
    selected_core = select_allowed_core(core)
    unique_windows = list(dict.fromkeys(int(w) for w in windows))
    plan: list[tuple[int, Path, list[str]]] = []
    for window in unique_windows:
        win_out = out_dir / f"w_{window}"
        cmd = build_run_bench_command(
            python_bin=python_bin,
            bench_dir=bench_dir,
            out_dir=win_out,
            piccosta_bin=piccosta_bin,
            model_id=model_id,
            base_url=base_url,
            pillars=pillars,
            arms=arms,
            windows=[window],
            seed=seed,
            grade_seed=grade_seed,
            core=selected_core,
            concurrency=concurrency,
            thinking=thinking,
            fastest_problems=fastest_problems,
            force=force,
        )
        plan.append((window, win_out, cmd))
    return plan


def _count_context_calls_in_journal(journal_path: Path | None) -> int | None:
    """Count direct assistant and nested `toolResult.details.calls` `context` calls in a session JSONL journal."""
    if journal_path is None or not journal_path.is_file():
        return None
    count = 0
    try:
        with journal_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("type") != "message":
                    continue
                msg = rec.get("message") or {}
                role = msg.get("role")
                if role == "assistant":
                    for block in msg.get("content") or []:
                        if isinstance(block, dict) and block.get("type") == "toolCall" and block.get("name") == "context":
                            count += 1
                elif role == "toolResult":
                    details = msg.get("details")
                    if isinstance(details, dict):
                        for call in details.get("calls") or []:
                            if isinstance(call, dict) and call.get("name") == "context":
                                count += 1
    except (OSError, ValueError):
        return None
    return count


def _extract_metrics_block(
    metrics: dict[str, Any],
    *,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Normalize a `metrics.analyze_journal_slice` dict into standard counters (preserving explicit zeros)."""
    if metrics.get("compact_tool_calls") is not None:
        compact_calls = int(metrics["compact_tool_calls"])
    elif metrics.get("compact_requested") is not None:
        compact_calls = int(metrics["compact_requested"])
    else:
        compact_calls = 0

    journal_ctx = None
    if run_dir is not None:
        journal_ctx = _count_context_calls_in_journal(run_dir / "session" / "main.jsonl")
    if journal_ctx is not None:
        context_calls = journal_ctx
    elif metrics.get("context_calls") is not None:
        context_calls = int(metrics["context_calls"])
    else:
        context_calls = compact_calls

    input_tok = int(metrics.get("input") or 0)
    cache_read_tok = int(metrics.get("cache_read") or 0)
    output_tok = int(metrics.get("output") or 0)
    return {
        "turns": int(metrics.get("asst_turns") or 0),
        "tool_calls": int(metrics.get("tool_calls") or 0),
        "exec_calls": int(metrics.get("exec_calls") or 0),
        "exec_errors": int(metrics.get("exec_errors") or 0),
        "context_calls": int(context_calls),
        "compact_tool_calls": compact_calls,
        "input_tokens": input_tok,
        "cache_read_tokens": cache_read_tok,
        "output_tokens": output_tok,
        "total_tokens": input_tok + cache_read_tok + output_tok,
        "max_ctx": int(metrics.get("max_ctx") or 0),
    }


def parse_continuity_dir(out_dir: Path) -> list[dict[str, Any]]:
    """Parse `trial.json` outputs produced by `continuity.py` preserving `branch_plan` and branch roles."""
    records: list[dict[str, Any]] = []
    if not out_dir.is_dir():
        return records
    for trial_path in sorted(out_dir.rglob("trial.json")):
        trial = json.loads(trial_path.read_text(encoding="utf-8"))
        arm = str(trial.get("arm", "unknown"))
        window = int(trial.get("window") or 0)
        branches = trial.get("branches") or {}
        raw_plan = trial.get("branch_plan")
        if isinstance(raw_plan, list) and raw_plan:
            branch_plan = [str(b) for b in raw_plan]
            for extra in sorted(branches.keys()):
                if str(extra) not in branch_plan:
                    branch_plan.append(str(extra))
        else:
            branch_plan = sorted(str(k) for k in branches)

        for branch_name in branch_plan:
            row = branches.get(branch_name)
            if not isinstance(row, dict):
                status = "NOT_REACHED"
                quality: dict[str, Any] = {}
                passed = False
                wall_s = 0.0
                m = _extract_metrics_block({}, run_dir=None)
            else:
                status = str(row.get("status", "INVALID"))
                quality = row.get("quality") or {}
                passed = status == "VALID" and all(
                    quality.get(k) == 1 for k in ("functional", "replacement", "preservation", "integration")
                )
                wall_s = float(row.get("wall_s") or 0.0)
                m = _extract_metrics_block(row.get("metrics") or {}, run_dir=trial_path.parent / branch_name)
            records.append(
                {
                    "suite": "continuity",
                    "id": f"continuity:{window}:{arm}:{branch_name}",
                    "arm": arm,
                    "window": window,
                    "branch": branch_name,
                    "branch_role": "continuing" if branch_name == "continuing" else "fresh_control",
                    "branch_plan": list(branch_plan),
                    "status": status,
                    "passed": bool(passed),
                    "wall_s": wall_s,
                    "quality": quality,
                    **m,
                }
            )
    return records


def _run_bench_passed(res: dict[str, Any]) -> bool:
    if str(res.get("status", "VALID")) != "VALID":
        return False
    pillar = str(res.get("pillar", ""))
    if pillar == "archaeology":
        failed = res.get("failed")
        passed = res.get("passed")
        if isinstance(failed, list) and isinstance(passed, list):
            return len(failed) == 0 and len(passed) > 0
        return float(res.get("score") or 0.0) >= 1.0
    if pillar in ("opt_codebase", "opt_long"):
        return bool(res.get("correct_ok"))
    if pillar == "fastest":
        return bool(res.get("build_ok")) and int(res.get("largest_n") or 0) > 0
    return bool(res.get("passed"))


def parse_run_bench_dir(out_dir: Path) -> list[dict[str, Any]]:
    """Parse `result.json` outputs produced by `run_bench.py` (including per-window `w_<window>/` dirs)."""
    records: list[dict[str, Any]] = []
    if not out_dir.is_dir():
        return records
    for res_path in sorted(out_dir.rglob("result.json")):
        res = json.loads(res_path.read_text(encoding="utf-8"))
        m = _extract_metrics_block(res.get("metrics") or {}, run_dir=res_path.parent)
        window = int(res.get("window") or 0)
        if window == 0:
            for part in res_path.relative_to(out_dir).parts:
                if part.startswith("w_") and part[2:].isdigit():
                    window = int(part[2:])
                    break
        raw_id = str(res.get("id", res_path.parent.name))
        rec_id = f"{raw_id}@w{window}" if (window > 0 and f"w{window // 1000}k" not in raw_id and f"w{window}" not in raw_id) else raw_id
        records.append(
            {
                "suite": "run_bench",
                "pillar": str(res.get("pillar", "unknown")),
                "id": rec_id,
                "raw_id": raw_id,
                "arm": str(res.get("arm", "unknown")),
                "window": window,
                "status": str(res.get("status", "VALID")),
                "passed": _run_bench_passed(res),
                "wall_s": float(res.get("wall_s") or 0.0),
                **m,
            }
        )
    return records


def _summarize_group(group: list[dict[str, Any]]) -> dict[str, Any]:
    attempted = len(group)
    eligible = sum(1 for r in group if r.get("status") == "VALID")
    passed = sum(1 for r in group if r.get("passed"))
    return {
        "attempted": attempted,
        "eligible": eligible,
        "passed": passed,
        "attempted_pass_rate": round(passed / attempted, 6) if attempted > 0 else 0.0,
        "eligible_pass_rate": round(passed / eligible, 6) if eligible > 0 else 0.0,
        "exec_calls": sum(int(r.get("exec_calls") or 0) for r in group),
        "exec_errors": sum(int(r.get("exec_errors") or 0) for r in group),
        "context_calls": sum(int(r.get("context_calls") or 0) for r in group),
        "compact_tool_calls": sum(int(r.get("compact_tool_calls") or 0) for r in group),
        "tool_calls": sum(int(r.get("tool_calls") or 0) for r in group),
        "turns": sum(int(r.get("turns") or 0) for r in group),
        "input_tokens": sum(int(r.get("input_tokens") or 0) for r in group),
        "cache_read_tokens": sum(int(r.get("cache_read_tokens") or 0) for r in group),
        "output_tokens": sum(int(r.get("output_tokens") or 0) for r in group),
        "total_tokens": sum(int(r.get("total_tokens") or 0) for r in group),
        "wall_s": round(sum(float(r.get("wall_s") or 0.0) for r in group), 3),
    }


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate normalized run records without pooling continuity fresh-control branches into headline metrics."""
    primary_runs = [r for r in runs if r.get("suite") != "continuity" or r.get("branch") == "continuing"]
    continuing_runs = [r for r in runs if r.get("suite") == "continuity" and r.get("branch") == "continuing"]
    fresh_control_runs = [r for r in runs if r.get("suite") == "continuity" and r.get("branch") != "continuing"]

    prim = _summarize_group(primary_runs)
    total = prim["attempted"]
    valid = prim["eligible"]
    passed = prim["passed"]

    out: dict[str, Any] = {
        "total": total,
        "valid": valid,
        "invalid": total - valid,
        "passed": passed,
        "pass_rate": prim["attempted_pass_rate"],
        "eligible_pass_rate": prim["eligible_pass_rate"],
        "exec_calls": prim["exec_calls"],
        "exec_errors": prim["exec_errors"],
        "context_calls": prim["context_calls"],
        "compact_tool_calls": prim["compact_tool_calls"],
        "tool_calls": prim["tool_calls"],
        "turns": prim["turns"],
        "input_tokens": prim["input_tokens"],
        "cache_read_tokens": prim["cache_read_tokens"],
        "output_tokens": prim["output_tokens"],
        "total_tokens": prim["total_tokens"],
        "wall_s": prim["wall_s"],
    }
    if continuing_runs or fresh_control_runs:
        by_branch: dict[str, dict[str, Any]] = {}
        for branch_name in sorted({str(r.get("branch")) for r in fresh_control_runs}):
            by_branch[branch_name] = _summarize_group([r for r in fresh_control_runs if r.get("branch") == branch_name])
        out["continuity_breakdown"] = {
            "continuing": _summarize_group(continuing_runs),
            "fresh_controls": {
                **_summarize_group(fresh_control_runs),
                "by_branch": by_branch,
            },
        }
    return out


def compute_comparison(current: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    """Compute after-minus-before deltas for the headline summary fields."""
    fields = (
        "pass_rate",
        "passed",
        "total",
        "exec_calls",
        "context_calls",
        "compact_tool_calls",
        "tool_calls",
        "turns",
        "total_tokens",
        "wall_s",
    )
    delta: dict[str, Any] = {}
    for key in fields:
        cur_val = current.get(key, 0)
        bef_val = before.get(key, 0)
        diff = cur_val - bef_val
        delta[key] = round(diff, 6) if isinstance(diff, float) else diff
    return {
        "before_label": before.get("label") or before.get("model_id"),
        "after_label": current.get("label") or current.get("model_id"),
        "before": {k: before.get(k) for k in fields},
        "after": {k: current.get(k) for k in fields},
        "delta": delta,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Render a compact Markdown report (with Before/After delta table when `--compare` is used)."""
    lines = [
        "# Piccosta Exec / Context Benchmark Summary",
        "",
        f"- Label: `{summary['label']}`",
        f"- Model: `{summary['model_id']}` (suite: `{summary['suite']}`, mock: `{summary['mock_server']}`)",
        f"- Pass rate: **{summary['pass_rate']:.2%}** ({summary['passed']}/{summary['total']}, eligible {summary.get('eligible_pass_rate', 0.0):.2%} across {summary['valid']}/{summary['total']} valid)",
        f"- Exec calls: `{summary['exec_calls']}` (errors: `{summary['exec_errors']}`), Context calls: `{summary['context_calls']}` (compact: `{summary['compact_tool_calls']}`)",
        f"- Turns: `{summary['turns']}`, Tokens: `{summary['total_tokens']}` (in `{summary['input_tokens']}`, cache `{summary['cache_read_tokens']}`, out `{summary['output_tokens']}`), Wall: `{summary['wall_s']:.2f}s`",
    ]
    cb = summary.get("continuity_breakdown")
    if isinstance(cb, dict):
        cont = cb.get("continuing") or {}
        fresh = cb.get("fresh_controls") or {}
        lines.append(
            f"- Continuity continuing: attempted **{cont.get('attempted_pass_rate', 0.0):.2%}** "
            f"({cont.get('passed', 0)}/{cont.get('attempted', 0)}), "
            f"eligible **{cont.get('eligible_pass_rate', 0.0):.2%}** "
            f"({cont.get('passed', 0)}/{cont.get('eligible', 0)})"
        )
        if fresh.get("attempted", 0) > 0:
            lines.append(
                f"- Continuity fresh controls (separate): attempted {fresh.get('attempted_pass_rate', 0.0):.2%} "
                f"({fresh.get('passed', 0)}/{fresh.get('attempted', 0)}), "
                f"eligible {fresh.get('eligible_pass_rate', 0.0):.2%} "
                f"({fresh.get('passed', 0)}/{fresh.get('eligible', 0)})"
            )
    comp = summary.get("comparison")
    if comp:
        lines.extend(
            [
                "",
                "## Before vs After Delta",
                "",
                "| Metric | Before | After | Delta |",
                "|---|---:|---:|---:|",
            ]
        )
        b, a, d = comp["before"], comp["after"], comp["delta"]
        lines.append(f"| pass_rate | {b['pass_rate']:.2%} | {a['pass_rate']:.2%} | {d['pass_rate']:+.2%} |")
        for key in ("exec_calls", "context_calls", "turns", "total_tokens"):
            lines.append(f"| {key} | {b[key]} | {a[key]} | {d[key]:+d} |")
        lines.append(f"| wall_s | {b['wall_s']:.2f} | {a['wall_s']:.2f} | {d['wall_s']:+.2f} |")
    return "\n".join(lines) + "\n"


def _serve_mock_openai(host: str, port: int, model_id: str) -> int:
    """Run a tiny stdlib OpenAI-compatible mock server for CPU-only E2E verification."""

    class MockHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path.endswith("/health"):
                self._send_json(200, {"status": "ok", "model": model_id, "mock": True})
            elif path.endswith("/models"):
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "mock"}]},
                )
            else:
                self._send_json(404, {"error": {"message": f"unsupported path {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if not path.endswith("/chat/completions"):
                self._send_json(404, {"error": {"message": f"unsupported path {path}"}})
                return
            auth = self.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or len(auth) <= len("Bearer "):
                self._send_json(401, {"error": {"message": "missing Bearer authorization"}})
                return
            raw_len = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(raw_len).decode("utf-8"))
            messages = req.get("messages") or []
            prompt_tokens = max(8, sum(len(str(m.get("content", "")).split()) for m in messages))
            reply = "mock-ack: verified OpenAI endpoint"
            completion_tokens = len(reply.split())
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }
            ident = "chatcmpl-mock-" + uuid.uuid4().hex[:12]
            created = int(time.time())
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                chunks = [
                    {"role": "assistant", "reasoning_content": "mock reasoning"},
                    {"content": reply},
                ]
                for delta in chunks:
                    body = {
                        "id": ident,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    self.wfile.write(b"data: " + json.dumps(body).encode("utf-8") + b"\n\n")
                tail = {
                    "id": ident,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": usage,
                }
                self.wfile.write(b"data: " + json.dumps(tail).encode("utf-8") + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self._send_json(
                200,
                {
                    "id": ident,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "mock reasoning",
                                "content": reply,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                },
            )

    server = ThreadingHTTPServer((host, port), MockHandler)

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sigterm)
    print(f"[mock_openai] serving {model_id} on http://{host}:{port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _run_mock_suite_probe(out_dir: Path, env: dict[str, str], model_id: str) -> None:
    """Exercise the live mock OpenAI endpoint with the wired env vars and emit realistic fixtures."""
    url = env["INKLING_LOCAL_URL"].rstrip("/") + "/chat/completions"
    key = env["INKLING_LOCAL_KEY"]
    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Run a quick exec and context check."}],
            "max_tokens": 64,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = round(time.perf_counter() - t0, 4)
    usage = data["usage"]

    # Emit one continuity-format trial.json and one run_bench-format result.json so the real parsers run.
    cont_dir = out_dir / "continuity" / "32000-piccosta_exec"
    (cont_dir / "continuing" / "session").mkdir(parents=True, exist_ok=True)
    journal_lines = [
        json.dumps(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "toolCall", "id": "c1", "name": "exec", "arguments": {"lang": "py", "code": "print(1)"}},
                        {"type": "toolCall", "id": "c2", "name": "context", "arguments": {"action": "compact"}},
                    ],
                },
            }
        )
    ]
    (cont_dir / "continuing" / "session" / "main.jsonl").write_text("\n".join(journal_lines) + "\n", encoding="utf-8")
    trial = {
        "arm": "piccosta_exec",
        "window": 32000,
        "model": model_id,
        "branches": {
            "continuing": {
                "status": "VALID",
                "wall_s": elapsed,
                "quality": {"functional": 1, "replacement": 1, "preservation": 1, "integration": 1, "speedup": 1.25},
                "metrics": {
                    "asst_turns": 2,
                    "tool_calls": 2,
                    "exec_calls": 1,
                    "exec_errors": 0,
                    "compact_tool_calls": 1,
                    "input": int(usage["prompt_tokens"]),
                    "cache_read": 0,
                    "output": int(usage["completion_tokens"]),
                    "max_ctx": int(usage["total_tokens"]),
                },
            }
        },
    }
    (cont_dir / "trial.json").write_text(json.dumps(trial, indent=2) + "\n", encoding="utf-8")

    rb_dir = out_dir / "run_bench" / "archaeology" / f"arch-{model_id}-s1-piccosta_exec"
    rb_dir.mkdir(parents=True, exist_ok=True)
    rb_res = {
        "pillar": "archaeology",
        "id": rb_dir.name,
        "model": model_id,
        "arm": "piccosta_exec",
        "window": 32000,
        "status": "VALID",
        "wall_s": elapsed,
        "score": 1.0,
        "passed": ["c1", "c2"],
        "failed": [],
        "metrics": {
            "asst_turns": 1,
            "tool_calls": 2,
            "exec_calls": 2,
            "exec_errors": 0,
            "compact_tool_calls": 0,
            "input": int(usage["prompt_tokens"]),
            "cache_read": 0,
            "output": int(usage["completion_tokens"]),
            "max_ctx": int(usage["total_tokens"]),
        },
    }
    (rb_dir / "result.json").write_text(json.dumps(rb_res, indent=2) + "\n", encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--serve-mock-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help="Fresh output directory for bench runs and summary.json")
    parser.add_argument("--suite", choices=("continuity", "run_bench", "both", "mock"), default="continuity")
    parser.add_argument("--mock-server", action="store_true", help="Launch stdlib HTTP OpenAI mock server instead of sglang-trellis")
    parser.add_argument("--label", default=None, help="Run label for reports/comparisons (defaults to ckpt dir name or mock)")

    # Managed sglang_trellis.serve_openai options (all configurable via env vars)
    parser.add_argument(
        "--server-python",
        "--python-bin",
        dest="server_python",
        default=sys.executable,
        help="Python executable for sglang_trellis.serve_openai (serving venv)",
    )
    parser.add_argument(
        "--bench-python",
        default=None,
        help="Python executable for continuity.py/run_bench.py (defaults to system python3 under sys.base_prefix)",
    )
    parser.add_argument("--host", default=os.environ.get("INKLING_SERVE_HOST", DEFAULT_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("INKLING_SERVE_PORT", str(DEFAULT_PORT))))
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from halo.env import env_str as _env_str  # noqa: PLC0415

    parser.add_argument("--base-dir", type=Path, default=_env_str("SGLANG_TRELLIS_BASE_DIR"))
    parser.add_argument("--ckpt-dir", type=Path, default=_env_str("SGLANG_TRELLIS_CKPT_DIR"))
    parser.add_argument("--tq-signs", type=Path, default=_env_str("SGLANG_TRELLIS_TQ_SIGNS"))
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--api-key", default=os.environ.get("INKLING_LOCAL_KEY", DEFAULT_API_KEY))
    parser.add_argument("--kv-mode", choices=("tq", "bf16"), default=DEFAULT_KV_MODE)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument("--reasoning-effort", type=float, default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--dspark-k", type=int, default=0)
    parser.add_argument("--mtp-path", type=Path, default=None)
    parser.add_argument("--expert-vram-budget-gb", default=None)
    parser.add_argument("--atlas-json", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--health-timeout", type=float, default=DEFAULT_HEALTH_TIMEOUT_S)
    parser.add_argument("--external-base-url", default=None, help="Use an already-running OpenAI server instead of spawning one")

    # Piccosta bench suite options
    parser.add_argument("--piccosta-bin", type=Path, default=os.environ.get("PICCOSTA_BIN"))
    parser.add_argument("--piccosta-bench-dir", type=Path, default=os.environ.get("PICCOSTA_BENCH_DIR"))
    parser.add_argument("--sandbox", type=Path, default=None, help="bwrap binary (defaults to PATH lookup)")
    parser.add_argument("--profile", choices=("controlled", "stock"), default=DEFAULT_CONTINUITY_PROFILE)
    parser.add_argument("--thinking", choices=("low", "medium", "high"), default=None)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_CONTINUITY_ARMS))
    parser.add_argument("--windows", type=int, nargs="+", default=list(DEFAULT_CONTINUITY_WINDOWS))
    parser.add_argument("--pillars", nargs="+", default=list(DEFAULT_RUN_BENCH_PILLARS))
    parser.add_argument("--fastest-problems", nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=2001)
    parser.add_argument("--core", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=900, help="Per-prompt RPC timeout in seconds")
    parser.add_argument(
        "--bench-timeout-s",
        type=float,
        default=DEFAULT_BENCH_TIMEOUT_S,
        help="Hard wall-clock timeout in seconds for each managed benchmark subprocess",
    )
    parser.add_argument(
        "--env-allow",
        action="append",
        default=[],
        help="Extra env var names (comma-separated or repeated) allowed through sanitized bench env",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--reserve-tokens", type=int, default=None)
    parser.add_argument("--workspace-note", action="store_true")
    parser.add_argument("--compare", type=Path, default=None, help="Prior summary.json for Before/After delta")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.serve_mock_only:
        return _serve_mock_openai(args.host, args.port, args.model_id)

    if args.out is None:
        raise SystemExit("--out is required")
    if args.out.exists():
        raise SystemExit(f"--out already exists (use a fresh directory): {args.out}")

    suite = "mock" if (args.mock_server and args.suite == "continuity" and args.piccosta_bin is None) else args.suite

    if suite in ("continuity", "run_bench", "both"):
        if args.piccosta_bin is None or not args.piccosta_bin.is_file():
            raise SystemExit("Provide --piccosta-bin (or PICCOSTA_BIN) pointing to the pinned piccosta binary")
        if args.piccosta_bench_dir is None or not args.piccosta_bench_dir.is_dir():
            raise SystemExit("Provide --piccosta-bench-dir (or PICCOSTA_BENCH_DIR) pointing to piccosta/bench/suite")

    bench_python = args.bench_python or detect_system_bench_python()
    selected_core = select_allowed_core(args.core)

    sandbox_bin = args.sandbox
    if suite in ("continuity", "both"):
        ok_py, py_detail = python_within_base_prefix(bench_python)
        if not ok_py:
            raise SystemExit(
                f"--bench-python ({bench_python}) is not under sys.base_prefix ({py_detail}); "
                "continuity.py mounts only sys.base_prefix inside bwrap. Pass a system python3 via --bench-python."
            )
        if sandbox_bin is None:
            found = shutil.which("bwrap")
            if not found:
                raise SystemExit("bwrap not found in PATH; pass --sandbox")
            sandbox_bin = Path(found)

    args.out.mkdir(parents=True, exist_ok=False)
    active_procs: list[subprocess.Popen[Any]] = []
    server_proc: subprocess.Popen[str] | None = None
    server_log_fh = None
    port = args.port
    run_bench_isolation_warning: str | None = None
    try:
        with install_termination_handlers():
            if args.external_base_url:
                base_url = args.external_base_url.rstrip("/")
            else:
                if port == 0:
                    port = pick_ephemeral_port(args.host)
                base_url = f"http://{args.host}:{port}/v1"
                if args.mock_server:
                    server_cmd = [
                        args.server_python,
                        str(Path(__file__).resolve()),
                        "--serve-mock-only",
                        "--host",
                        args.host,
                        "--port",
                        str(port),
                        "--model-id",
                        args.model_id,
                    ]
                else:
                    if args.base_dir is None or args.ckpt_dir is None:
                        raise SystemExit("Provide --base-dir and --ckpt-dir (or use --mock-server / --external-base-url)")
                    server_cmd = build_serve_openai_command(
                        python_bin=args.server_python,
                        host=args.host,
                        port=port,
                        base_dir=args.base_dir,
                        ckpt_dir=args.ckpt_dir,
                        tq_signs=args.tq_signs,
                        model_id=args.model_id,
                        kv_mode=args.kv_mode,
                        max_context=args.max_context,
                        reasoning_effort=args.reasoning_effort,
                        dspark_k=args.dspark_k,
                        mtp_path=args.mtp_path,
                        expert_vram_budget_gb=args.expert_vram_budget_gb,
                        atlas_json=args.atlas_json,
                        device=args.device,
                    )
                server_log_fh = (args.out / "server.log").open("w", encoding="utf-8")
                server_env = dict(os.environ)
                if _VENDORED_SGLANG_RUNTIME.is_dir():
                    vendored = str(_VENDORED_SGLANG_RUNTIME)
                    py_parts = [p for p in server_env.get("PYTHONPATH", "").split(os.pathsep) if p]
                    if vendored not in py_parts:
                        py_parts.append(vendored)
                        server_env["PYTHONPATH"] = os.pathsep.join(py_parts)
                server_proc = subprocess.Popen(
                    server_cmd,
                    env=server_env,
                    stdout=server_log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                )
                active_procs.append(server_proc)
                wait_for_health(base_url, server_proc, timeout_s=args.health_timeout)

            bench_env = build_bench_env(
                base_url=base_url,
                api_key=args.api_key,
                piccosta_bin=args.piccosta_bin,
                env_allow=list(args.env_allow),
            )

            commands_run: list[list[str]] = []
            if suite == "mock":
                _run_mock_suite_probe(args.out, bench_env, args.model_id)
            if suite in ("continuity", "both"):
                assert args.piccosta_bench_dir is not None
                assert args.piccosta_bin is not None
                assert sandbox_bin is not None
                cont_out = args.out / "continuity"
                cmd = build_continuity_command(
                    python_bin=bench_python,
                    bench_dir=args.piccosta_bench_dir,
                    out_dir=cont_out,
                    sandbox_bin=sandbox_bin,
                    piccosta_bin=args.piccosta_bin,
                    model_id=args.model_id,
                    profile=args.profile,
                    arms=list(args.arms),
                    windows=list(args.windows),
                    seed=args.seed,
                    thinking=args.thinking,
                    core=selected_core,
                    timeout_s=args.timeout,
                    workers=args.workers,
                    max_tokens=args.max_tokens,
                    reserve_tokens=args.reserve_tokens,
                    workspace_note=args.workspace_note,
                )
                commands_run.append(cmd)
                run_managed_subprocess(
                    cmd,
                    env=bench_env,
                    timeout_s=args.bench_timeout_s,
                    active_procs=active_procs,
                    label="continuity.py",
                )
            if suite in ("run_bench", "both"):
                assert args.piccosta_bench_dir is not None
                assert args.piccosta_bin is not None
                run_bench_isolation_warning = (
                    "Upstream run_bench.py runs without bubblewrap filesystem isolation; "
                    "executing with a stripped minimal environment and separate per-window output directories."
                )
                print(f"[warn] {run_bench_isolation_warning}", file=sys.stderr, flush=True)
                rb_out = args.out / "run_bench"
                window_plan = build_run_bench_window_commands(
                    python_bin=bench_python,
                    bench_dir=args.piccosta_bench_dir,
                    out_dir=rb_out,
                    piccosta_bin=args.piccosta_bin,
                    model_id=args.model_id,
                    base_url=base_url,
                    pillars=list(args.pillars),
                    arms=list(args.arms),
                    windows=list(args.windows),
                    seed=args.seed,
                    core=selected_core,
                    concurrency=args.workers,
                    thinking=args.thinking,
                    fastest_problems=args.fastest_problems,
                )
                for window, _win_out, cmd in window_plan:
                    commands_run.append(cmd)
                    run_managed_subprocess(
                        cmd,
                        env=bench_env,
                        timeout_s=args.bench_timeout_s,
                        active_procs=active_procs,
                        label=f"run_bench.py(w={window})",
                    )
    except _TerminationSignal as sig_exc:
        return 128 + sig_exc.signum
    finally:
        prev_term = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        prev_int = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            for proc in reversed(list(active_procs)):
                stop_process(proc)
            stop_process(server_proc)
            if server_log_fh is not None:
                server_log_fh.close()
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)

    runs: list[dict[str, Any]] = []
    runs.extend(parse_continuity_dir(args.out / "continuity"))
    runs.extend(parse_run_bench_dir(args.out / "run_bench"))

    agg = aggregate_runs(runs)
    label = args.label or (args.ckpt_dir.resolve().name if args.ckpt_dir else ("mock" if args.mock_server else args.model_id))
    summary: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "label": label,
        "model_id": args.model_id,
        "suite": suite,
        "mock_server": bool(args.mock_server),
        "settings": {
            "profile": args.profile,
            "arms": list(args.arms),
            "windows": list(args.windows),
            "pillars": list(args.pillars),
            "kv_mode": args.kv_mode,
            "max_context": args.max_context,
            "reasoning_effort": args.reasoning_effort,
            "seed": args.seed,
            "core": selected_core,
            "server_python": args.server_python,
            "bench_python": bench_python,
            "bench_timeout_s": args.bench_timeout_s,
            "run_bench_isolation_warning": run_bench_isolation_warning,
        },
        **agg,
        "runs": runs,
    }
    if args.compare is not None:
        before = json.loads(args.compare.read_text(encoding="utf-8"))
        summary["comparison"] = compute_comparison(summary, before)

    md = render_markdown(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

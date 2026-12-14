#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Strictly eval-only Harbor (`terminal-bench/terminal-bench@4.1.0`) wrapper for Box-12 (`sglang_trellis.serve_openai`).

Manages a local `sglang_trellis.serve_openai` server on a configurable bind host (`--bind-host`,
defaulting to `0.0.0.0` for Docker reachability) and ephemeral or configured port, probes host
`/v1/health`, invokes Harbor 0.28 (`harbor run --dataset terminal-bench/terminal-bench@4.1.0`
with `--base-url` and `--api-key-name`) targeting a container-reachable endpoint, parses and
reconciles Harbor's per-trial (`reward_valid`) and aggregate `JobStats` results, and compares
against both the published 6.57% Mini-SWE-agent baseline and an optional `--compare <before.json>`.

Supports `--dry-run` (command + connectivity preflight inspection without execution) and `--controls`
(100% CPU-only verification of command building, mock server lifecycle, and Harbor result parsing).
Zero hardcoded machine paths.
"""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_VENDORED_SGLANG_RUNTIME = _REPO_ROOT / "third_party" / "sglang_trellis_runtime"
if _VENDORED_SGLANG_RUNTIME.is_dir() and str(_VENDORED_SGLANG_RUNTIME) not in sys.path:
    sys.path.insert(0, str(_VENDORED_SGLANG_RUNTIME))

SCHEMA_VERSION = 1
DEFAULT_BIND_HOST = "0.0.0.0"  # Bind all interfaces by default so Docker task containers can reach the server.
DEFAULT_LOOPBACK_HOST = "127.0.0.1"
DEFAULT_PORT = 0  # 0 allocates an ephemeral port before spawning the server.
DEFAULT_DATASET = "terminal-bench/terminal-bench@4.1.0"
DEFAULT_AGENT = "mini-swe-agent"
DEFAULT_MODEL_ID = "inkling-2-mini-qah"
DEFAULT_MODEL_PREFIX = "openai"
DEFAULT_API_KEY = "dummy"
DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_ENV_BACKEND = "docker"
DEFAULT_BASE_URL_MODE = "flag"  # Harbor 0.28 uses --base-url / --api-key-name (mini-swe-agent rejects --ak api_base).
DEFAULT_N_CONCURRENT = 1
DEFAULT_KV_MODE = "tq"
DEFAULT_MAX_CONTEXT = 131072  # 128K default (1.11 GB TQ global KV; pass 262144 on >=24 GB GPUs).
DEFAULT_REASONING_EFFORT = 0.6
DEFAULT_HEALTH_TIMEOUT_S = 180.0
DEFAULT_HEALTH_POLL_S = 0.25
DEFAULT_BENCH_TIMEOUT_S = 14400.0  # 4h default cap for a managed `harbor run` invocation.
SERVER_STOP_TIMEOUT_S = 10.0

# Published Terminal-Bench Mini-SWE-agent reference resolve rate (6.57%).
PUBLISHED_MINI_SWE_AGENT_BASELINE = 0.0657


class _TerminationSignal(BaseException):
    """Raised by SIGTERM/SIGINT handlers so both Harbor and serve_openai process groups are reaped."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"received signal {signum}")
        self.signum = signum


@contextlib.contextmanager
def install_termination_handlers() -> Any:
    """Install SIGTERM and SIGINT handlers that unwind cleanly through `finally` teardown."""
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


def is_loopback_host(host: str) -> bool:
    """Return True if `host` refers to host-only loopback unreachable from inside Docker containers."""
    h = host.strip().lower().strip("[]")
    if h in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def detect_docker_bridge_ip(docker_bin: str = "docker") -> str | None:
    """Read-only probe for Docker's default bridge gateway IP (reachable from Linux containers)."""
    docker_path = shutil.which(docker_bin) or (docker_bin if Path(docker_bin).is_file() else None)
    if not docker_path:
        return None
    try:
        proc = subprocess.run(
            [docker_path, "network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}"],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    cand = proc.stdout.strip()
    try:
        addr = ipaddress.ip_address(cand)
        if not addr.is_loopback and not addr.is_unspecified:
            return str(addr)
    except ValueError:
        return None
    return None


def resolve_endpoints(
    *,
    bind_host: str,
    port: int,
    env_backend: str,
    external_base_url: str | None = None,
    container_base_url: str | None = None,
    docker_bridge_ip: str | None = None,
) -> dict[str, Any]:
    """Separate host bind/health URL from the container-reachable base URL passed to Harbor."""
    warnings: list[str] = []
    if external_base_url:
        clean_ext = external_base_url.rstrip("/")
        c_url = container_base_url.rstrip("/") if container_base_url else clean_ext
        return {
            "bind_host": None,
            "health_base_url": clean_ext,
            "container_base_url": c_url,
            "docker_loopback_blocked": False,
            "warnings": warnings,
            "preflight_note": f"Targeting external endpoint {c_url} (host health probe: {clean_ext}).",
        }

    probe_host = DEFAULT_LOOPBACK_HOST if bind_host in ("0.0.0.0", "::", "") else bind_host
    health_base_url = f"http://{probe_host}:{port}/v1"

    if container_base_url:
        c_url = container_base_url.rstrip("/")
    elif env_backend == "docker":
        if not is_loopback_host(bind_host) and bind_host not in ("0.0.0.0", "::", ""):
            c_url = f"http://{bind_host}:{port}/v1"
        elif docker_bridge_ip:
            c_url = f"http://{docker_bridge_ip}:{port}/v1"
        else:
            c_url = f"http://host.docker.internal:{port}/v1"
    else:
        c_url = health_base_url

    docker_loopback_blocked = False
    if env_backend == "docker" and is_loopback_host(bind_host):
        docker_loopback_blocked = True
        warnings.append(
            f"bind_host={bind_host!r} is loopback-only: Docker-installed {DEFAULT_AGENT} containers "
            "cannot reach host 127.0.0.1. Use --bind-host 0.0.0.0 (or Docker bridge IP) with "
            "--container-base-url http://<docker-bridge-ip-or-host.docker.internal>:<port>/v1."
        )
    if env_backend == "docker" and ("127.0.0.1" in c_url or "localhost" in c_url):
        docker_loopback_blocked = True
        warnings.append(
            f"container_base_url={c_url!r} points to loopback inside the container; "
            "pass a container-reachable URL via --container-base-url."
        )

    preflight_note = (
        f"Server binds {bind_host}:{port}; host probes {health_base_url}/health; "
        f"Harbor containers connect via {c_url}. Ensure host firewall allows container traffic to port {port}."
    )
    return {
        "bind_host": bind_host,
        "health_base_url": health_base_url,
        "container_base_url": c_url,
        "docker_loopback_blocked": docker_loopback_blocked,
        "warnings": warnings,
        "preflight_note": preflight_note,
    }


def pick_ephemeral_port(host: str) -> int:
    """Bind port 0 on `host` briefly to allocate an unused loopback port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_for_health(
    base_url: str,
    proc: subprocess.Popen[Any] | None = None,
    *,
    timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
    poll_s: float = DEFAULT_HEALTH_POLL_S,
) -> dict[str, Any]:
    """Wait until `<base_url>/health` returns HTTP 200 `{status: 'ok'}` or fail fast if proc exits."""
    url = base_url.rstrip("/") + "/health"
    deadline = time.monotonic() + timeout_s
    last_err = "not attempted"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"serve_openai exited before becoming healthy (returncode={proc.returncode})")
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
    """Terminate a managed process group cleanly with SIGTERM -> SIGKILL fallback."""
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


def inspect_environment(*, harbor_bin: str = "harbor", docker_bin: str = "docker") -> dict[str, Any]:
    """Read-only probe of Harbor CLI, Docker availability, and Docker bridge gateway (modifies nothing)."""
    harbor_path = shutil.which(harbor_bin) or (harbor_bin if Path(harbor_bin).is_file() else None)
    docker_path = shutil.which(docker_bin) or (docker_bin if Path(docker_bin).is_file() else None)
    docker_ok = False
    docker_detail = "not found"
    docker_bridge_ip = None
    if docker_path:
        try:
            proc = subprocess.run(
                [docker_path, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            docker_ok = proc.returncode == 0
            docker_detail = (proc.stdout.strip() or proc.stderr.strip())[:160]
        except (OSError, subprocess.TimeoutExpired) as exc:
            docker_detail = f"{type(exc).__name__}: {exc}"
        if docker_ok:
            docker_bridge_ip = detect_docker_bridge_ip(docker_path)
    harbor_version = None
    if harbor_path:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            ver = subprocess.run([harbor_path, "--version"], capture_output=True, text=True, timeout=5)
            if ver.returncode == 0:
                harbor_version = ver.stdout.strip() or ver.stderr.strip()
    return {
        "harbor_found": bool(harbor_path),
        "harbor_path": harbor_path,
        "harbor_version": harbor_version,
        "docker_found": bool(docker_path),
        "docker_path": docker_path,
        "docker_ok": docker_ok,
        "docker_detail": docker_detail,
        "docker_bridge_ip": docker_bridge_ip,
    }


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
    """Build the exact `sglang_trellis.serve_openai` launch argv."""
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


def format_harbor_model(model_id: str, model_prefix: str | None = DEFAULT_MODEL_PREFIX) -> str:
    """Format model identifier for Harbor/LiteLLM (e.g. `openai/inkling-2-mini-qah`)."""
    if "/" in model_id or not model_prefix:
        return model_id
    return f"{model_prefix.strip('/')}/{model_id}"


def build_harbor_command(
    *,
    harbor_bin: str,
    dataset: str,
    agent: str,
    model: str,
    jobs_dir: Path,
    base_url: str,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    env_backend: str = DEFAULT_ENV_BACKEND,
    n_concurrent: int = DEFAULT_N_CONCURRENT,
    base_url_mode: str = DEFAULT_BASE_URL_MODE,
    agent_kwargs: list[str] | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build an explicit, strictly eval-only Harbor 0.28 `harbor run` invocation targeting a custom OpenAI endpoint."""
    cmd = [
        harbor_bin,
        "run",
        "--dataset",
        dataset,
        "--agent",
        agent,
        "--model",
        model,
        "--jobs-dir",
        str(jobs_dir),
        "--n-concurrent",
        str(n_concurrent),
        "--env",
        env_backend,
    ]
    clean_url = base_url.rstrip("/")
    if base_url_mode == "flag":
        cmd.extend(["--base-url", clean_url, "--api-key-name", api_key_env])
    elif base_url_mode == "ak":
        cmd.extend(["--ak", f"api_base={clean_url}", "--ak", f"api_key_env={api_key_env}"])
    elif base_url_mode != "env-only":
        raise ValueError(f"Unsupported base_url_mode: {base_url_mode!r}")

    for kw in agent_kwargs or []:
        cmd.extend(["--ak", kw])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_harbor_env(*, base_url: str, api_key: str, api_key_env: str = DEFAULT_API_KEY_ENV) -> dict[str, str]:
    """Build subprocess environment variables routing Harbor/LiteLLM/OpenAI clients to the local server."""
    if not api_key:
        raise ValueError("API key must be non-empty for OpenAI-compatible Harbor clients")
    clean_url = base_url.rstrip("/")
    env = os.environ.copy()
    env[api_key_env] = api_key
    env["OPENAI_API_KEY"] = api_key
    env["OPENAI_API_BASE"] = clean_url
    env["OPENAI_BASE_URL"] = clean_url
    env["HOSTED_VLLM_API_BASE"] = clean_url
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _parse_iso_duration_s(started_at: Any, finished_at: Any) -> float:
    if not isinstance(started_at, str) or not isinstance(finished_at, str):
        return 0.0
    try:
        t0 = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
        return max(0.0, (t1 - t0).total_seconds())
    except ValueError:
        return 0.0


def _extract_trial_reward(data: dict[str, Any]) -> tuple[float, bool, bool]:
    """Extract `(raw_reward, raw_resolved, has_verifier_reward)` from a Harbor trial `result.json`."""
    vr = data.get("verifier_result")
    if isinstance(vr, dict):
        rewards = vr.get("rewards")
        if isinstance(rewards, dict) and rewards:
            if "reward" in rewards and isinstance(rewards["reward"], (int, float)):
                val = float(rewards["reward"])
                return val, val >= 1.0, True
            vals = [float(v) for v in rewards.values() if isinstance(v, (int, float))]
            if vals:
                mean_v = sum(vals) / len(vals)
                return mean_v, all(v >= 1.0 for v in vals), True
        if isinstance(vr.get("reward"), (int, float)):
            val = float(vr["reward"])
            return val, val >= 1.0, True
    if isinstance(data.get("reward"), (int, float)):
        val = float(data["reward"])
        return val, val >= 1.0, True
    if isinstance(data.get("is_resolved"), bool):
        return (1.0 if data["is_resolved"] else 0.0), data["is_resolved"], True
    if isinstance(data.get("passed"), bool):
        return (1.0 if data["passed"] else 0.0), data["passed"], True
    return 0.0, False, False


def _is_trial_result(data: dict[str, Any]) -> bool:
    return any(k in data for k in ("task_name", "trial_name", "verifier_result", "is_resolved", "reward_valid"))


def _parse_job_summaries(job_summaries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Aggregate Harbor 0.28 job-level `result.json` summaries across ALL `stats.evals` and `JobStats` fields."""
    if not job_summaries:
        return None
    total_trials = 0
    total_resolved = 0
    weighted_reward_sum = 0.0
    weighted_reward_denom = 0
    total_errors = 0
    input_tokens = 0
    cache_tokens = 0
    output_tokens = 0
    cost_usd = 0.0
    wall_s = 0.0
    progress: dict[str, int] = {
        "n_completed_trials": 0,
        "n_errored_trials": 0,
        "n_running_trials": 0,
        "n_pending_trials": 0,
        "n_cancelled_trials": 0,
        "n_retries": 0,
    }
    eval_breakdown: dict[str, dict[str, Any]] = {}

    for job in job_summaries:
        stats = job.get("stats") if isinstance(job.get("stats"), dict) else job
        for key in progress:
            progress[key] += int(stats.get(key) or 0)
        input_tokens += int(stats.get("n_input_tokens") or 0)
        cache_tokens += int(stats.get("n_cache_tokens") or 0)
        output_tokens += int(stats.get("n_output_tokens") or 0)
        cost_usd += float(stats.get("cost_usd") or 0.0)
        wall_s += _parse_iso_duration_s(job.get("started_at"), job.get("finished_at"))

        evals = stats.get("evals") if isinstance(stats.get("evals"), dict) else {}
        eval_trials_sum = 0
        eval_errors_sum = 0
        eval_resolved_sum = 0
        eval_reward_weighted = 0.0
        eval_reward_denom = 0

        for eval_name, ev in evals.items():
            if not isinstance(ev, dict):
                continue
            ev_trials = int(ev.get("n_trials") or 0)
            ev_errors = int(ev.get("n_errors") or 0)
            ev_mean = None
            metrics = ev.get("metrics") or []
            if isinstance(metrics, list):
                for m in metrics:
                    if isinstance(m, dict) and isinstance(m.get("mean"), (int, float)):
                        ev_mean = float(m["mean"])
                        break
            ev_resolved = 0
            has_rstats = False
            rstats = (ev.get("reward_stats") or {}).get("reward") or {}
            if isinstance(rstats, dict) and rstats:
                has_rstats = True
                for rk, items in rstats.items():
                    try:
                        if float(rk) >= 1.0 and isinstance(items, list):
                            ev_resolved += len(items)
                    except ValueError:
                        pass
            if not has_rstats and ev_mean is not None and ev_trials > 0:
                ev_resolved = round(ev_mean * ev_trials)
            if ev_mean is None and ev_trials > 0:
                ev_mean = ev_resolved / ev_trials
            eval_trials_sum += ev_trials
            eval_errors_sum += ev_errors
            eval_resolved_sum += ev_resolved
            if ev_mean is not None and ev_trials > 0:
                eval_reward_weighted += ev_mean * ev_trials
                eval_reward_denom += ev_trials
            eval_breakdown[str(eval_name)] = {
                "n_trials": ev_trials,
                "n_errors": ev_errors,
                "resolved": ev_resolved,
                "mean_reward": round(float(ev_mean or 0.0), 6),
            }

        # Harbor 0.28 increments `n_completed_trials` for every finished trial, INCLUDING errored
        # and cancelled ones, whereas `evals[*].n_trials` counts only trials with valid rewards.
        # Therefore prefer explicit `n_total_trials` -> `stats.n_trials` -> `progress_total`
        # (`completed + running + pending`) -> `eval_trials_sum` (never letting reward-only
        # `eval_trials_sum` shrink the denominator when errors occurred).
        n_completed = int(stats.get("n_completed_trials") or 0)
        n_running = int(stats.get("n_running_trials") or 0)
        n_pending = int(stats.get("n_pending_trials") or 0)
        progress_total = n_completed + n_running + n_pending
        explicit_total = int(job.get("n_total_trials") or 0)
        stats_trials = int(stats.get("n_trials") or 0)
        if explicit_total > 0:
            job_trials = explicit_total
        elif stats_trials > 0:
            job_trials = stats_trials
        elif progress_total > 0:
            job_trials = progress_total
        else:
            job_trials = eval_trials_sum
        job_errors = max(
            int(stats.get("n_errors") or 0),
            int(stats.get("n_errored_trials") or 0),
            eval_errors_sum,
        )
        total_trials += job_trials
        total_errors += job_errors
        total_resolved += eval_resolved_sum
        weighted_reward_sum += eval_reward_weighted
        weighted_reward_denom += eval_reward_denom

    if total_trials <= 0:
        return None
    resolve_rate = total_resolved / total_trials
    mean_reward = (weighted_reward_sum / weighted_reward_denom) if weighted_reward_denom > 0 else resolve_rate
    incomplete_trials = progress["n_running_trials"] + progress["n_pending_trials"]
    # Fail closed: require at least one trial, zero running/pending, and n_completed_trials >= total_trials
    # (when progress counters are present) or all eval trials accounted for when progress counters are absent.
    has_progress_fields = any(
        k in (j.get("stats") or {})
        for j in job_summaries
        for k in ("n_completed_trials", "n_running_trials", "n_pending_trials")
    )
    if has_progress_fields:
        is_complete = (
            total_trials > 0
            and incomplete_trials == 0
            and progress["n_completed_trials"] >= total_trials
        )
    else:
        is_complete = total_trials > 0 and eval_trials_sum >= total_trials
    return {
        "source": "job_result_json",
        "complete": is_complete,
        "headline_valid": is_complete,
        "total": total_trials,
        "resolved": int(total_resolved),
        "resolve_rate": round(resolve_rate, 6),
        "mean_reward": round(mean_reward, 6),
        "error_count": int(total_errors),
        "exception_count": int(total_errors),
        "input_tokens": int(input_tokens),
        "cache_tokens": int(cache_tokens),
        "output_tokens": int(output_tokens),
        "cost_usd": round(cost_usd, 6),
        "wall_s": round(wall_s, 3),
        "job_progress": progress,
        "evals": eval_breakdown,
        "tasks": [],
    }


def parse_harbor_results(jobs_dir: Path) -> dict[str, Any]:
    """Parse and reconcile Harbor 0.28 per-trial (`reward_valid`) and aggregate `JobStats` results."""
    if not jobs_dir.is_dir():
        raise FileNotFoundError(f"Harbor jobs directory not found: {jobs_dir}")

    trials: list[dict[str, Any]] = []
    job_summaries: list[dict[str, Any]] = []
    for path in sorted(jobs_dir.rglob("result.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if _is_trial_result(data):
            raw_reward, raw_resolved, has_verifier_reward = _extract_trial_reward(data)
            if isinstance(data.get("reward_valid"), bool):
                reward_valid = bool(data["reward_valid"])
            else:
                reward_valid = has_verifier_reward
            effective_reward = float(raw_reward) if reward_valid else 0.0
            effective_resolved = bool(raw_resolved and reward_valid)

            agent_res = data.get("agent_result") or {}
            exc_info = data.get("exception_info")
            has_exception = bool(exc_info)
            wall_s = float(data.get("wall_s") or 0.0) or _parse_iso_duration_s(
                data.get("started_at"), data.get("finished_at")
            )
            trials.append(
                {
                    "task": str(data.get("task_name") or data.get("trial_name") or path.parent.name),
                    "trial": str(data.get("trial_name") or path.parent.name),
                    "resolved": effective_resolved,
                    "reward": round(effective_reward, 6),
                    "raw_reward": round(float(raw_reward), 6),
                    "reward_valid": reward_valid,
                    "error": bool(has_exception),
                    "error_type": exc_info.get("exception_type") if isinstance(exc_info, dict) else (str(exc_info) if has_exception else None),
                    "input_tokens": int(agent_res.get("n_input_tokens") or agent_res.get("input_tokens") or 0),
                    "cache_tokens": int(agent_res.get("n_cache_tokens") or agent_res.get("cache_tokens") or 0),
                    "output_tokens": int(agent_res.get("n_output_tokens") or agent_res.get("output_tokens") or 0),
                    "wall_s": round(wall_s, 3),
                }
            )
        else:
            job_summaries.append(data)

    job_agg = _parse_job_summaries(job_summaries)

    if trials:
        total = len(trials)
        resolved = sum(1 for t in trials if t["resolved"])
        valid_rewards = sum(1 for t in trials if t["reward_valid"])
        exceptions = sum(1 for t in trials if t["error"])
        mean_reward = sum(t["reward"] for t in trials) / total
        input_tokens = sum(t["input_tokens"] for t in trials)
        cache_tokens = sum(t["cache_tokens"] for t in trials)
        output_tokens = sum(t["output_tokens"] for t in trials)
        wall_s = round(sum(t["wall_s"] for t in trials), 3)

        # Reconcile against aggregate job metadata whenever per-trial file count disagrees with
        # the job's authoritative total (either missing trial files OR stray extra trial files).
        if job_agg is not None and total != job_agg["total"]:
            reconciled = dict(job_agg)
            reconciled["source"] = "job_result_json_reconciled"
            reconciled["complete"] = False
            reconciled["headline_valid"] = False
            reconciled["tasks"] = trials
            reconciled["valid_reward_count"] = valid_rewards
            reconciled["invalid_reward_count"] = total - valid_rewards
            reconciled["reconciliation"] = {
                "complete": False,
                "trial_files_found": total,
                "job_total_trials": job_agg["total"],
                "warning": (
                    f"Trial file count mismatch ({total} trial result.json files != {job_agg['total']} job trials); "
                    "marked headline_valid=False."
                ),
            }
            return reconciled

        # Without aggregate job metadata we cannot prove all dataset trials ran — fail closed for headlines.
        job_complete = bool(job_agg.get("complete", False)) if job_agg is not None else False
        out: dict[str, Any] = {
            "source": "per_trial_result_json",
            "complete": job_complete,
            "headline_valid": job_complete,
            "total": total,
            "resolved": resolved,
            "resolve_rate": round(resolved / total, 6),
            "mean_reward": round(mean_reward, 6),
            "valid_reward_count": valid_rewards,
            "invalid_reward_count": total - valid_rewards,
            "error_count": exceptions,
            "exception_count": exceptions,
            "input_tokens": input_tokens or (job_agg["input_tokens"] if job_agg else 0),
            "cache_tokens": cache_tokens or (job_agg["cache_tokens"] if job_agg else 0),
            "output_tokens": output_tokens or (job_agg["output_tokens"] if job_agg else 0),
            "cost_usd": job_agg["cost_usd"] if job_agg else 0.0,
            "wall_s": wall_s,
            "tasks": trials,
        }
        if job_agg is not None:
            out["job_progress"] = job_agg["job_progress"]
            out["evals"] = job_agg["evals"]
            out["reconciliation"] = {
                "complete": True,
                "trial_files_found": total,
                "job_total_trials": job_agg["total"],
            }
        return out

    if job_agg is not None:
        return job_agg

    return {
        "source": "empty",
        "complete": False,
        "headline_valid": False,
        "total": 0,
        "resolved": 0,
        "resolve_rate": 0.0,
        "mean_reward": 0.0,
        "valid_reward_count": 0,
        "invalid_reward_count": 0,
        "error_count": 0,
        "exception_count": 0,
        "input_tokens": 0,
        "cache_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "wall_s": 0.0,
        "tasks": [],
    }


def compute_baseline_delta(resolve_rate: float, baseline: float = PUBLISHED_MINI_SWE_AGENT_BASELINE) -> dict[str, float]:
    """Compare observed resolve rate against the published 6.57% Mini-SWE-agent baseline."""
    return {
        "baseline_name": "mini-swe-agent-published",
        "baseline_resolve_rate": baseline,
        "observed_resolve_rate": round(resolve_rate, 6),
        "delta_vs_baseline": round(resolve_rate - baseline, 6),
    }


def compute_before_after(current: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    """Compute Before-vs-After RL deltas from a prior Harbor summary JSON."""
    cur_r = float(current["results"]["resolve_rate"])
    bef_r = float(before["results"]["resolve_rate"])
    return {
        "before_label": before.get("label"),
        "after_label": current.get("label"),
        "before_resolve_rate": round(bef_r, 6),
        "after_resolve_rate": round(cur_r, 6),
        "delta_resolve_rate": round(cur_r - bef_r, 6),
        "before_resolved": int(before["results"]["resolved"]),
        "after_resolved": int(current["results"]["resolved"]),
        "delta_resolved": int(current["results"]["resolved"]) - int(before["results"]["resolved"]),
        "before_errors": int(before["results"]["error_count"]),
        "after_errors": int(current["results"]["error_count"]),
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Render a compact Markdown report with published baseline and optional Before/After delta."""
    res = summary["results"]
    base = summary.get("baseline_comparison")
    headline_valid = bool(res.get("headline_valid", False))
    lines = [
        "# Terminal-Bench Harbor Evaluation Summary",
        "",
        f"- Label: `{summary['label']}`",
        f"- Dataset: `{summary['settings']['dataset']}` | Agent: `{summary['settings']['agent']}` | Model: `{summary['settings']['model']}`",
    ]
    if not headline_valid:
        lines.append(
            f"- **STATUS: INCOMPLETE / INVALID FOR HEADLINE REPORTING** "
            f"(observed {res['resolved']}/{res['total']}, errors={res['error_count']}, source=`{res.get('source')}`)"
        )
        return "\n".join(lines) + "\n"
    lines.append(f"- Resolve rate: **{res['resolve_rate']:.2%}** ({res['resolved']}/{res['total']}, errors: {res['error_count']})")
    if base:
        lines.append(
            f"- Vs published Mini-SWE-agent baseline (`{base['baseline_resolve_rate']:.2%}`): **{base['delta_vs_baseline']:+.2%}**"
        )
    comp = summary.get("comparison")
    if comp and base:
        lines.extend(
            [
                "",
                "## Before vs After RL Comparison",
                "",
                "| Run | Resolved | Resolve Rate | Delta vs Before | Delta vs 6.57% Baseline |",
                "|---|---:|---:|---:|---:|",
                f"| Before (`{comp['before_label']}`) | {comp['before_resolved']} | {comp['before_resolve_rate']:.2%} | — | {comp['before_resolve_rate'] - base['baseline_resolve_rate']:+.2%} |",
                f"| After (`{comp['after_label']}`) | {comp['after_resolved']} | **{comp['after_resolve_rate']:.2%}** | **{comp['delta_resolve_rate']:+.2%}** | **{base['delta_vs_baseline']:+.2%}** |",
            ]
        )
    return "\n".join(lines) + "\n"


def _serve_mock_openai(host: str, port: int, model_id: str) -> int:
    """Tiny stdlib health + models mock server for `--controls` lifecycle verification."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            if path.endswith("/health"):
                body = json.dumps({"status": "ok", "model": model_id, "mock": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    srv = ThreadingHTTPServer((host, port), Handler)

    def _stop(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def run_controls() -> dict[str, Any]:
    """CPU-only verification of Harbor 0.28 command builder, endpoint split, mock server lifecycle, parser, and deltas."""
    with tempfile.TemporaryDirectory(prefix="tb_harbor_ctrl_") as tmp:
        root = Path(tmp)
        # 1. Mock server startup + /v1/health + clean teardown on loopback.
        port = pick_ephemeral_port(DEFAULT_LOOPBACK_HOST)
        health_url = f"http://{DEFAULT_LOOPBACK_HOST}:{port}/v1"
        proc = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--serve-mock-only",
                "--bind-host",
                DEFAULT_LOOPBACK_HOST,
                "--port",
                str(port),
                "--model-id",
                DEFAULT_MODEL_ID,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            health = wait_for_health(health_url, proc, timeout_s=10.0)
        finally:
            stop_process(proc)
        teardown_ok = proc.poll() is not None

        # 2. Harbor 0.28 command + container-reachable endpoint resolution.
        jobs_dir = root / "jobs"
        ep = resolve_endpoints(
            bind_host=DEFAULT_BIND_HOST,
            port=port,
            env_backend=DEFAULT_ENV_BACKEND,
            docker_bridge_ip="172.17.0.1",
        )
        container_url = ep["container_base_url"]
        cmd = build_harbor_command(
            harbor_bin="harbor",
            dataset=DEFAULT_DATASET,
            agent=DEFAULT_AGENT,
            model=format_harbor_model(DEFAULT_MODEL_ID, DEFAULT_MODEL_PREFIX),
            jobs_dir=jobs_dir,
            base_url=container_url,
            api_key_env=DEFAULT_API_KEY_ENV,
            env_backend=DEFAULT_ENV_BACKEND,
            n_concurrent=1,
        )
        env = build_harbor_env(base_url=container_url, api_key=DEFAULT_API_KEY)
        cmd_ok = (
            "--dataset" in cmd
            and DEFAULT_DATASET in cmd
            and "--base-url" in cmd
            and container_url in cmd
            and "--api-key-name" in cmd
            and DEFAULT_API_KEY_ENV in cmd
            and "--ak" not in cmd
            and not ep["docker_loopback_blocked"]
            and env["OPENAI_API_BASE"] == container_url
            and env["OPENAI_API_KEY"] == DEFAULT_API_KEY
        )

        # 3. Harbor 0.28 per-trial fixture honoring `reward_valid` separately from `exception_info`:
        #    task-a: reward=1.0, reward_valid=True -> resolved (1.0)
        #    task-b: reward=1.0, reward_valid=True, exception_info=AgentTimeoutError -> STILL resolved (1.0) + 1 exception
        #    task-c: reward=0.0, reward_valid=True -> unresolved (0.0)
        #    task-d: reward=1.0, reward_valid=False, exception_info=VerifierCrash -> NOT resolved (0.0) + 1 exception
        #    Totals: 2/4 resolved (0.5), mean_reward=0.5, exception_count=2, valid_reward_count=3.
        trial_root = root / "jobs_trials" / "job_001"
        fixtures = [
            (
                "task-a",
                {
                    "task_name": "task-a",
                    "reward_valid": True,
                    "verifier_result": {"rewards": {"reward": 1.0}},
                    "agent_result": {"n_input_tokens": 1200, "n_cache_tokens": 400, "n_output_tokens": 300},
                    "started_at": "2026-12-12T00:00:00Z",
                    "finished_at": "2026-12-12T00:00:30Z",
                },
            ),
            (
                "task-b",
                {
                    "task_name": "task-b",
                    "reward_valid": True,
                    "verifier_result": {"rewards": {"reward": 1.0}},
                    "exception_info": {"exception_type": "AgentTimeoutError"},
                    "agent_result": {"n_input_tokens": 900, "n_output_tokens": 200},
                    "started_at": "2026-12-12T00:01:00Z",
                    "finished_at": "2026-12-12T00:01:20Z",
                },
            ),
            (
                "task-c",
                {
                    "task_name": "task-c",
                    "reward_valid": True,
                    "verifier_result": {"rewards": {"reward": 0.0}},
                    "agent_result": {"n_input_tokens": 800, "n_output_tokens": 150},
                },
            ),
            (
                "task-d",
                {
                    "task_name": "task-d",
                    "reward_valid": False,
                    "verifier_result": {"rewards": {"reward": 1.0}},
                    "exception_info": {"exception_type": "VerifierError"},
                },
            ),
        ]
        for tname, payload in fixtures:
            tdir = trial_root / tname
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        parsed_trials = parse_harbor_results(root / "jobs_trials")

        # 4. Job-level multi-eval JobStats fixture (two evals: 6 trials + 4 trials = 10 trials, 2 resolved -> 0.2).
        job_only = root / "jobs_agg" / "job_002"
        job_only.mkdir(parents=True, exist_ok=True)
        (job_only / "result.json").write_text(
            json.dumps(
                {
                    "started_at": "2026-12-12T00:00:00Z",
                    "finished_at": "2026-12-12T00:02:00Z",
                    "stats": {
                        "n_trials": 10,
                        "n_errors": 1,
                        "n_completed_trials": 9,
                        "n_errored_trials": 1,
                        "n_input_tokens": 15000,
                        "n_cache_tokens": 3000,
                        "n_output_tokens": 2500,
                        "cost_usd": 0.0,
                        "evals": {
                            "eval_a": {
                                "n_trials": 6,
                                "n_errors": 1,
                                "metrics": [{"mean": 1.0 / 6.0}],
                                "reward_stats": {"reward": {"1.0": ["t1"], "0.0": ["t2", "t3", "t4", "t5", "t6"]}},
                            },
                            "eval_b": {
                                "n_trials": 4,
                                "n_errors": 0,
                                "metrics": [{"mean": 0.25}],
                                "reward_stats": {"reward": {"1.0": ["t7"], "0.0": ["t8", "t9", "t10"]}},
                            },
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        parsed_job = parse_harbor_results(root / "jobs_agg")

        # 4b. Regression control: Harbor 0.28 counts errored trials inside n_completed_trials.
        # 1 solved + 1 failed + 1 errored (n_completed_trials=3, n_errored_trials=1) must yield
        # total=3 and resolve_rate=1/3, NOT 1/4=0.25.
        err_job_dir = root / "jobs_err_denom"
        (err_job_dir / "job_1").mkdir(parents=True, exist_ok=True)
        (err_job_dir / "job_1" / "result.json").write_text(
            json.dumps(
                {
                    "n_total_trials": 3,
                    "stats": {
                        "n_trials": 3,
                        "n_completed_trials": 3,
                        "n_errored_trials": 1,
                        "n_errors": 1,
                        "n_running_trials": 0,
                        "n_pending_trials": 0,
                        "evals": {
                            "tb": {
                                "n_trials": 3,
                                "n_errors": 1,
                                "metrics": [{"mean": 1.0 / 3.0}],
                                "reward_stats": {"reward": {"1.0": ["t1"], "0.0": ["t2"]}},
                            }
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        for tid, rew, exc in (("t1", 1.0, None), ("t2", 0.0, None), ("t3", None, {"exception_type": "TimeoutError"})):
            tdir = err_job_dir / "job_1" / tid
            tdir.mkdir(parents=True, exist_ok=True)
            trec: dict[str, Any] = {"task_name": tid, "trial_name": tid}
            if rew is not None:
                trec["verifier_result"] = {"rewards": {"reward": rew}}
            if exc is not None:
                trec["exception_info"] = exc
            (tdir / "result.json").write_text(json.dumps(trec), encoding="utf-8")
        parsed_err_denom = parse_harbor_results(err_job_dir)

        # 4c. Regression control: without explicit n_total_trials/stats.n_trials, evals.n_trials only
        # counts valid rewards (2), while n_completed_trials=3 (incl. 1 error) -> must yield total=3 (1/3), NOT 1/2!
        no_explicit_dir = root / "jobs_no_explicit"
        (no_explicit_dir / "job_1").mkdir(parents=True, exist_ok=True)
        (no_explicit_dir / "job_1" / "result.json").write_text(
            json.dumps(
                {
                    "stats": {
                        "n_completed_trials": 3,
                        "n_errored_trials": 1,
                        "n_errors": 1,
                        "n_running_trials": 0,
                        "n_pending_trials": 0,
                        "evals": {
                            "tb": {
                                "n_trials": 2,
                                "n_errors": 0,
                                "metrics": [{"mean": 0.5}],
                                "reward_stats": {"reward": {"1.0": ["t1"], "0.0": ["t2"]}},
                            }
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        parsed_no_explicit = parse_harbor_results(no_explicit_dir)

        # 4d. Regression control: extra stray trial file (4 files > n_total_trials=3) must fail headline_valid.
        extra_dir = root / "jobs_extra_trials"
        (extra_dir / "job_1").mkdir(parents=True, exist_ok=True)
        (extra_dir / "job_1" / "result.json").write_text(
            json.dumps({"n_total_trials": 3, "stats": {"n_trials": 3, "n_completed_trials": 3, "evals": {}}}),
            encoding="utf-8",
        )
        for tid in ("t1", "t2", "t3", "t4"):
            td = extra_dir / "job_1" / tid
            td.mkdir(parents=True, exist_ok=True)
            (td / "result.json").write_text(json.dumps({"task_name": tid, "verifier_result": {"rewards": {"reward": 1.0}}}), encoding="utf-8")
        parsed_extra = parse_harbor_results(extra_dir)

        # 4e. Regression controls: 0 completed of 3 expected trials, trial-only (no job agg), and empty dir
        # must ALL fail closed with headline_valid=False.
        zero_comp_dir = root / "jobs_zero_comp"
        (zero_comp_dir / "job_1").mkdir(parents=True, exist_ok=True)
        (zero_comp_dir / "job_1" / "result.json").write_text(
            json.dumps({"n_total_trials": 3, "stats": {"n_completed_trials": 0, "n_running_trials": 0, "n_pending_trials": 0}}),
            encoding="utf-8",
        )
        parsed_zero_comp = parse_harbor_results(zero_comp_dir)
        empty_dir = root / "jobs_empty"
        empty_dir.mkdir(parents=True, exist_ok=True)
        parsed_empty = parse_harbor_results(empty_dir)

        # 5. Baseline + Before/After delta checks.
        base_cmp = compute_baseline_delta(parsed_trials["resolve_rate"])
        before_doc = {"label": "before", "results": parsed_job}
        after_doc = {"label": "after", "results": parsed_trials}
        ba_cmp = compute_before_after(after_doc, before_doc)

        ok = (
            health.get("status") == "ok"
            and teardown_ok
            and cmd_ok
            and parsed_trials["total"] == 4
            and parsed_trials["resolved"] == 2
            and parsed_trials["mean_reward"] == 0.5
            and parsed_trials["valid_reward_count"] == 3
            and parsed_trials["exception_count"] == 2
            and parsed_trials["resolve_rate"] == 0.5
            and parsed_trials["headline_valid"] is False
            and parsed_trials["input_tokens"] == 2900
            and parsed_trials["cache_tokens"] == 400
            and parsed_trials["output_tokens"] == 650
            and parsed_job["total"] == 10
            and parsed_job["resolved"] == 2
            and parsed_job["resolve_rate"] == 0.2
            and parsed_job["input_tokens"] == 15000
            and parsed_job["cache_tokens"] == 3000
            and parsed_job["output_tokens"] == 2500
            and parsed_err_denom["total"] == 3
            and parsed_err_denom["resolved"] == 1
            and parsed_err_denom["headline_valid"] is True
            and abs(parsed_err_denom["resolve_rate"] - (1.0 / 3.0)) < 1e-5
            and parsed_err_denom["source"] == "per_trial_result_json"
            and parsed_no_explicit["total"] == 3
            and parsed_no_explicit["resolved"] == 1
            and abs(parsed_no_explicit["resolve_rate"] - (1.0 / 3.0)) < 1e-5
            and parsed_extra["headline_valid"] is False
            and parsed_zero_comp["headline_valid"] is False
            and parsed_empty["headline_valid"] is False
            and "INCOMPLETE / INVALID" in render_markdown({"label": "empty", "settings": {"dataset": "d", "agent": "a", "model": "m"}, "results": parsed_empty, "baseline_comparison": None})
            and abs(base_cmp["delta_vs_baseline"] - (0.5 - PUBLISHED_MINI_SWE_AGENT_BASELINE)) < 1e-6
            and abs(ba_cmp["delta_resolve_rate"] - 0.3) < 1e-6
        )
        return {
            "ok": ok,
            "health_ok": health.get("status") == "ok",
            "teardown_ok": teardown_ok,
            "cmd_ok": cmd_ok,
            "parsed_trials": {
                k: parsed_trials[k]
                for k in ("total", "resolved", "resolve_rate", "mean_reward", "valid_reward_count", "error_count")
            },
            "parsed_job": {
                k: parsed_job[k] for k in ("total", "resolved", "resolve_rate", "mean_reward", "error_count", "input_tokens")
            },
            "delta_vs_baseline": base_cmp["delta_vs_baseline"],
            "delta_before_after": ba_cmp["delta_resolve_rate"],
        }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--serve-mock-only", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--controls", action="store_true", help="Run CPU-only control checks and exit")
    p.add_argument("--dry-run", action="store_true", help="Validate config, probe env, print commands, do not execute")
    p.add_argument("--out", type=Path, default=None, help="Fresh output directory for Harbor jobs and summary.json")
    p.add_argument("--label", default=None)

    # Managed serve_openai options
    p.add_argument("--python-bin", default=sys.executable)
    p.add_argument(
        "--bind-host",
        "--host",
        dest="bind_host",
        default=os.environ.get("INKLING_SERVE_BIND_HOST", os.environ.get("INKLING_SERVE_HOST", DEFAULT_BIND_HOST)),
        help="Host interface for sglang_trellis.serve_openai (0.0.0.0 or bridge IP for Docker reachability)",
    )
    p.add_argument(
        "--container-base-url",
        default=os.environ.get("HARBOR_CONTAINER_BASE_URL"),
        help="Container-reachable OpenAI base URL passed to Harbor (defaults to detected Docker bridge IP or host.docker.internal)",
    )
    p.add_argument("--port", type=int, default=int(os.environ.get("INKLING_SERVE_PORT", str(DEFAULT_PORT))))
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from halo.env import env_str as _env_str  # noqa: PLC0415

    p.add_argument("--base-dir", type=Path, default=_env_str("SGLANG_TRELLIS_BASE_DIR"))
    p.add_argument("--ckpt-dir", type=Path, default=_env_str("SGLANG_TRELLIS_CKPT_DIR"))
    p.add_argument("--tq-signs", type=Path, default=_env_str("SGLANG_TRELLIS_TQ_SIGNS"))
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--model-prefix", default=DEFAULT_MODEL_PREFIX, help="LiteLLM provider prefix for Harbor --model")
    p.add_argument("--kv-mode", choices=("tq", "bf16"), default=DEFAULT_KV_MODE)
    p.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    p.add_argument("--reasoning-effort", type=float, default=DEFAULT_REASONING_EFFORT)
    p.add_argument("--dspark-k", type=int, default=0)
    p.add_argument("--mtp-path", type=Path, default=None)
    p.add_argument("--expert-vram-budget-gb", default=None)
    p.add_argument("--atlas-json", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--health-timeout", type=float, default=DEFAULT_HEALTH_TIMEOUT_S)
    p.add_argument("--bench-timeout-s", type=float, default=DEFAULT_BENCH_TIMEOUT_S, help="Hard wall-clock timeout in seconds for harbor run")
    p.add_argument("--external-base-url", default=None, help="Target an already-running OpenAI-compatible server")
    p.add_argument("--allow-loopback-docker", action="store_true", help="Allow loopback bind/URL with --env docker (e.g. host networking)")

    # Harbor options
    p.add_argument("--harbor-bin", default=os.environ.get("HARBOR_BIN", "harbor"))
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--agent", default=DEFAULT_AGENT)
    p.add_argument("--env", dest="env_backend", default=DEFAULT_ENV_BACKEND)
    p.add_argument("--n-concurrent", type=int, default=DEFAULT_N_CONCURRENT)
    p.add_argument("--api-key", default=os.environ.get(DEFAULT_API_KEY_ENV, DEFAULT_API_KEY))
    p.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    p.add_argument("--base-url-mode", choices=("flag", "ak", "env-only"), default=DEFAULT_BASE_URL_MODE)
    p.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="Per-turn generation budget forwarded to Harbor agent via `--ak max_tokens=<N>` (0 = uncapped up to --max-context)",
    )
    p.add_argument("--agent-kwarg", action="append", default=[], help="Extra `--ak key=val` passed to harbor run")
    p.add_argument("--extra-harbor-arg", action="append", default=[], help="Extra raw CLI arg passed to harbor run")
    p.add_argument("--parse-existing-jobs", type=Path, default=None, help="Parse an existing Harbor jobs dir without running Harbor")
    p.add_argument("--compare", type=Path, default=None, help="Prior summary.json for Before/After comparison")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.serve_mock_only:
        return _serve_mock_openai(args.bind_host, args.port, args.model_id)

    if args.controls:
        res = run_controls()
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "controls.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    env_probe = inspect_environment(harbor_bin=args.harbor_bin)
    harbor_model = format_harbor_model(args.model_id, args.model_prefix)
    port = args.port if args.port > 0 else (pick_ephemeral_port(args.bind_host) if not args.external_base_url else 0)
    endpoints = resolve_endpoints(
        bind_host=args.bind_host,
        port=port,
        env_backend=args.env_backend,
        external_base_url=args.external_base_url,
        container_base_url=args.container_base_url,
        docker_bridge_ip=env_probe.get("docker_bridge_ip"),
    )
    health_base_url = endpoints["health_base_url"]
    container_base_url = endpoints["container_base_url"]
    jobs_dir = args.parse_existing_jobs or ((args.out / "harbor_jobs") if args.out else Path("harbor_jobs"))

    serve_cmd: list[str] | None = None
    if not args.external_base_url and not args.parse_existing_jobs:
        if args.base_dir is not None and args.ckpt_dir is not None:
            serve_cmd = build_serve_openai_command(
                python_bin=args.python_bin,
                host=args.bind_host,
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
        elif not args.dry_run:
            raise SystemExit("Provide --base-dir and --ckpt-dir (or --external-base-url / --parse-existing-jobs)")

    effective_max_tokens = int(args.max_tokens) if int(args.max_tokens) > 0 else int(args.max_context)
    effective_agent_kwargs = list(args.agent_kwarg)
    if effective_max_tokens > 0 and not any(
        kw.startswith("max_tokens=") or kw.startswith("max_completion_tokens=") for kw in effective_agent_kwargs
    ):
        effective_agent_kwargs.append(f"max_tokens={effective_max_tokens}")

    harbor_cmd = build_harbor_command(
        harbor_bin=args.harbor_bin,
        dataset=args.dataset,
        agent=args.agent,
        model=harbor_model,
        jobs_dir=jobs_dir,
        base_url=container_base_url,
        api_key_env=args.api_key_env,
        env_backend=args.env_backend,
        n_concurrent=args.n_concurrent,
        base_url_mode=args.base_url_mode,
        agent_kwargs=effective_agent_kwargs,
        extra_args=list(args.extra_harbor_arg),
    )

    if args.dry_run:
        plan = {
            "schema": SCHEMA_VERSION,
            "mode": "dry_run",
            "environment": env_probe,
            "bind_host": endpoints["bind_host"],
            "health_base_url": health_base_url,
            "container_base_url": container_base_url,
            "base_url": container_base_url,
            "connectivity_preflight": {
                "docker_loopback_blocked": endpoints["docker_loopback_blocked"],
                "warnings": endpoints["warnings"],
                "note": endpoints["preflight_note"],
            },
            "serve_command": serve_cmd,
            "harbor_command": harbor_cmd,
            "bench_timeout_s": args.bench_timeout_s,
            "env_overrides": {
                args.api_key_env: "<redacted>",
                "OPENAI_API_BASE": container_base_url,
                "OPENAI_BASE_URL": container_base_url,
                "HOSTED_VLLM_API_BASE": container_base_url,
            },
            "published_baseline": PUBLISHED_MINI_SWE_AGENT_BASELINE,
        }
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "dry_run.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(plan, indent=2))
        return 0

    if args.out is None:
        raise SystemExit("--out is required")
    if args.out.exists():
        raise SystemExit(f"--out already exists (use a fresh directory): {args.out}")

    if not args.parse_existing_jobs:
        if not env_probe["harbor_found"]:
            raise SystemExit(
                f"Harbor CLI ({args.harbor_bin!r}) is not installed in PATH. Install Harbor (`uv tool install harbor`) "
                "or pass --harbor-bin / --parse-existing-jobs."
            )
        if endpoints["docker_loopback_blocked"] and not args.allow_loopback_docker:
            raise SystemExit("; ".join(endpoints["warnings"]))

    args.out.mkdir(parents=True, exist_ok=False)
    active_procs: list[subprocess.Popen[Any]] = []
    server_proc: subprocess.Popen[str] | None = None
    server_log_fh = None
    try:
        with install_termination_handlers():
            if not args.parse_existing_jobs:
                if serve_cmd is not None:
                    server_log_fh = (args.out / "server.log").open("w", encoding="utf-8")
                    server_env = dict(os.environ)
                    if _VENDORED_SGLANG_RUNTIME.is_dir():
                        vendored = str(_VENDORED_SGLANG_RUNTIME)
                        py_parts = [p for p in server_env.get("PYTHONPATH", "").split(os.pathsep) if p]
                        if vendored not in py_parts:
                            py_parts.append(vendored)
                            server_env["PYTHONPATH"] = os.pathsep.join(py_parts)
                    server_proc = subprocess.Popen(
                        serve_cmd,
                        env=server_env,
                        stdout=server_log_fh,
                        stderr=subprocess.STDOUT,
                        text=True,
                        start_new_session=True,
                    )
                    active_procs.append(server_proc)
                    wait_for_health(health_base_url, server_proc, timeout_s=args.health_timeout)
                jobs_dir.mkdir(parents=True, exist_ok=True)
                harbor_env = build_harbor_env(
                    base_url=container_base_url,
                    api_key=args.api_key,
                    api_key_env=args.api_key_env,
                )
                run_managed_subprocess(
                    harbor_cmd,
                    env=harbor_env,
                    timeout_s=args.bench_timeout_s,
                    active_procs=active_procs,
                    label="harbor run",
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

    parsed = parse_harbor_results(jobs_dir)
    label = args.label or (args.ckpt_dir.resolve().name if args.ckpt_dir else args.model_id)
    headline_valid = bool(parsed.get("headline_valid", False))
    summary: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "label": label,
        "settings": {
            "dataset": args.dataset,
            "agent": args.agent,
            "model": harbor_model,
            "kv_mode": args.kv_mode,
            "max_context": args.max_context,
            "max_tokens": args.max_tokens,
            "effective_agent_kwargs": effective_agent_kwargs,
            "reasoning_effort": args.reasoning_effort,
            "n_concurrent": args.n_concurrent,
            "env_backend": args.env_backend,
            "bind_host": endpoints["bind_host"],
            "container_base_url": container_base_url,
            "bench_timeout_s": args.bench_timeout_s,
        },
        "results": parsed,
        "baseline_comparison": compute_baseline_delta(parsed["resolve_rate"]) if headline_valid else None,
    }
    if args.compare is not None and headline_valid:
        before = json.loads(args.compare.read_text(encoding="utf-8"))
        if not before.get("results", {}).get("headline_valid", True):
            raise SystemExit(f"Refusing to compare against an incomplete/invalid prior summary: {args.compare}")
        summary["comparison"] = compute_before_after(summary, before)

    md = render_markdown(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

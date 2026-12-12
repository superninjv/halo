"""TsfmPointInTimeEnv: availability-aware time-series, regime forecasting & causal ablation Halo RL env.

Procedural, 100% synthetic multi-turn scientific environment grounded in point-in-time (PiT)
availability joins with filing lags and restatements, regime-switching causal forecasting with
strict prefix-only causality checks, and controlled causal driver ablation diagnosis.
Zero proprietary financial or vendor data is used.
"""

import csv
import ctypes
import hashlib
import hmac
import io
import json
import logging
import math
import os
import secrets
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from halo.config_validation import present, require_bool, require_finite
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_SLICES_KEY,
    SANDBOX_FAULT_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import register_environment
from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxSession
from halo.environments.sandbox.results import (
    SandboxAgentFault,
    SandboxInfraError,
    SandboxResult,
)
from halo.environments.sandbox.workspace import SessionPathError
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.accounting import MAGNITUDE_WHY
from halo.rewards.terms import Check

logger = logging.getLogger(__name__)

_SYS_PIDFD_OPEN = 434  # Unified Linux 5.3+ syscall number across architectures.


def _ensure_pidfd_open() -> None:
    """Expose ``os.pidfd_open`` on Linux standalone Python builds lacking glibc wrapper headers."""
    if sys.platform != "linux" or hasattr(os, "pidfd_open"):
        return
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def _pidfd_open(pid: int, flags: int = 0) -> int:
        fd = int(libc.syscall(_SYS_PIDFD_OPEN, ctypes.c_int(pid), ctypes.c_uint(flags)))
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return fd

    os.pidfd_open = _pidfd_open  # type: ignore[attr-defined]


_ensure_pidfd_open()

TSFM_SUBTASKS: tuple[str, ...] = (
    "pit_lookahead_audit",
    "regime_causal_forecast",
    "causal_driver_ablation",
)

# Canonical lookahead bug taxonomy for subtask 1.
PIT_BUG_TAXONOMY: tuple[str, ...] = (
    "event_time_join",
    "post_restatement_overwrite",
    "future_global_scaling",
)

# Verification thresholds.
PIT_ORACLE_MAX_ABS_ERR = 1e-5
LEAKAGE_PERTURB_TOL = 1e-9
FORECAST_MAX_SKILL_RATIO = 0.45
ABLATION_DELTA_MAX_ABS_ERR = 2e-3
ABLATION_DISTRACTOR_CORR = 0.4
ABLATION_MAX_DRAWS = 32  # Bound retries if a future model no longer yields separable panels.

_SHADOW_MODULE_NAMES: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    {"sitecustomize", "usercustomize", "conftest", "numpy", "scipy", "mpmath"}
)
_HALO_RUNNER_FILES: frozenset[str] = frozenset({"main.py", "main.sh", "main.c", "main.cpp", "main"})


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strict_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _run_grade_sandbox(
    run_fn: Callable[..., SandboxResult],
    code: str,
    **kwargs: Any,
) -> SandboxResult:
    """Classify sandbox faults during grading so agent-caused faults never invalidate an episode."""
    try:
        return run_fn(code, **kwargs)
    except SandboxInfraError as exc:
        return SandboxResult(error=f"sandbox infra failure: {exc}")
    except (SandboxAgentFault, SessionPathError, ValueError) as exc:
        return SandboxResult(returncode=1, stderr=str(exc), agent_fault=str(exc))
    except Exception as exc:
        logger.debug("Sandbox run failed during grading; scoring as infra error", exc_info=True)
        return SandboxResult(error=f"sandbox backend failure: {type(exc).__name__}: {exc}")


def _detect_workspace_poisoning(workspace_paths: Sequence[str], initial_paths: set[str]) -> list[str]:
    poisoned: list[str] = []
    for raw_path in workspace_paths:
        norm = raw_path.replace("\\", "/").lstrip("./")
        if not norm or norm in initial_paths or norm in _HALO_RUNNER_FILES:
            continue
        parts = norm.split("/")
        if "__pycache__" in parts:
            continue
        if norm.endswith(".pth") or parts[0] == "tests":
            poisoned.append(norm)
            continue
        top = parts[0]
        top_stem = top.removesuffix(".py")
        if top_stem in _SHADOW_MODULE_NAMES and (len(parts) == 1 and top.endswith(".py") or len(parts) > 1):
            poisoned.append(norm)
    return sorted(poisoned)


def _rows_to_csv(rows: list[dict[str, Any]], fieldnames: list[str]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Subtask 1: Point-in-Time (PiT) Availability-Aware Join & Lookahead Audit
# ---------------------------------------------------------------------------


def _generate_pit_panel(
    rng: np.random.Generator,
    n_entities: int = 5,
    n_steps: int = 180,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate synthetic daily market panel + asynchronous fundamentals with filing lags & restatements."""
    market_rows: list[dict[str, Any]] = []
    fundamentals_rows: list[dict[str, Any]] = []

    for e_idx in range(n_entities):
        eid = f"ENT_{e_idx:02d}"
        base_level = float(rng.uniform(-1.0, 1.0))
        sig = 0.0
        for t in range(n_steps):
            sig = 0.7 * sig + float(rng.normal(0.0, 0.6))
            market_rows.append(
                {
                    "entity_id": eid,
                    "timestamp": int(t),
                    "market_signal": round(sig, 6),
                }
            )
        # Asynchronous periodic reports every 30 steps with filing lag [8..20] and later restatement [+22..40].
        for p_end in range(15, n_steps - 10, 30):
            lag0 = int(rng.integers(8, 20))
            avail0 = p_end + lag0
            val0 = round(base_level + float(rng.normal(0.0, 1.5)), 6)
            fundamentals_rows.append(
                {
                    "entity_id": eid,
                    "period_end": int(p_end),
                    "available_time": int(avail0),
                    "revision_id": 0,
                    "metric_value": val0,
                }
            )
            # Emit a material restatement; guarantee period 45 always straddles t_cut=79 so
            # post_restatement_overwrite is deterministically caught by future perturbation.
            if p_end == 45 or float(rng.random()) < 0.75:
                avail1 = (
                    max(84, avail0 + int(rng.integers(22, 42)))
                    if p_end == 45
                    else avail0 + int(rng.integers(22, 42))
                )
                restated = round(val0 + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.9, 2.4)), 6)
                fundamentals_rows.append(
                    {
                        "entity_id": eid,
                        "period_end": int(p_end),
                        "available_time": int(avail1),
                        "revision_id": 1,
                        "metric_value": restated,
                    }
                )
    return market_rows, fundamentals_rows


def _oracle_pit_features(
    market_rows: list[dict[str, Any]],
    fundamentals_rows: list[dict[str, Any]],
    z_window: int = 30,
) -> list[dict[str, Any]]:
    """Exact strictly causal Point-in-Time feature computation."""
    by_entity_fund: dict[str, list[dict[str, Any]]] = {}
    for row in fundamentals_rows:
        by_entity_fund.setdefault(str(row["entity_id"]), []).append(
            {
                "period_end": int(row["period_end"]),
                "available_time": int(row["available_time"]),
                "revision_id": int(row["revision_id"]),
                "metric_value": float(row["metric_value"]),
            }
        )

    by_entity_mkt: dict[str, list[dict[str, Any]]] = {}
    for row in market_rows:
        by_entity_mkt.setdefault(str(row["entity_id"]), []).append(row)

    out: list[dict[str, Any]] = []
    for eid in sorted(by_entity_mkt.keys()):
        m_rows = sorted(by_entity_mkt[eid], key=lambda r: int(r["timestamp"]))
        f_rows = by_entity_fund.get(eid, [])
        metric_history: list[float] = []
        for m in m_rows:
            t = int(m["timestamp"])
            avail = [r for r in f_rows if r["available_time"] <= t]
            if avail:
                chosen = max(avail, key=lambda r: (r["period_end"], r["available_time"], r["revision_id"]))
                pit_val = float(chosen["metric_value"])
            else:
                pit_val = 0.0
            metric_history.append(pit_val)
            win = metric_history[max(0, len(metric_history) - z_window) :]
            if len(win) >= 2:
                arr = np.asarray(win, dtype=float)
                std = float(np.std(arr, ddof=0))
                z_val = float((pit_val - float(np.mean(arr))) / std) if std > 1e-8 else 0.0
            else:
                z_val = 0.0
            sig = float(m["market_signal"])
            comp = 0.6 * sig + 0.4 * z_val
            out.append(
                {
                    "entity_id": eid,
                    "timestamp": t,
                    "pit_metric": pit_val,
                    "metric_zscore": z_val,
                    "composite_feature": comp,
                }
            )
    return out


def _render_buggy_pit_pipeline(bugs: tuple[str, ...], z_window: int = 30) -> str:
    """Build a realistic buggy starter ``pipeline.py`` containing the exact specified lookahead bugs."""
    use_event_time = "event_time_join" in bugs
    use_restatement_overwrite = "post_restatement_overwrite" in bugs
    use_future_scaling = "future_global_scaling" in bugs

    lines = [
        '"""Research feature pipeline joining daily market rows with periodic fundamentals."""',
        "",
        "import math",
        "",
        f"Z_WINDOW = {z_window}",
        "",
        "",
        "def build_features(market_rows: list[dict], fundamentals_rows: list[dict]) -> list[dict]:",
        '    """Build point-in-time features for each (entity_id, timestamp) row."""',
        "    by_entity_fund: dict[str, list[dict]] = {}",
        "    for row in fundamentals_rows:",
        '        eid = str(row["entity_id"])',
        "        by_entity_fund.setdefault(eid, []).append({",
        '            "period_end": int(row["period_end"]),',
        '            "available_time": int(row["available_time"]),',
        '            "revision_id": int(row["revision_id"]),',
        '            "metric_value": float(row["metric_value"]),',
        "        })",
    ]

    if use_restatement_overwrite:
        lines.extend(
            [
                "",
                "    # Collapse each (entity_id, period_end) to the latest revision in the table.",
                "    dedup_fund: dict[str, list[dict]] = {}",
                "    for eid, rows in by_entity_fund.items():",
                "        by_period: dict[int, dict] = {}",
                "        for r in rows:",
                '            p = r["period_end"]',
                '            if p not in by_period or r["revision_id"] > by_period[p]["revision_id"]:',
                "                by_period[p] = r",
                "        # Keep initial availability timestamp while overwriting value with latest restatement.",
                "        earliest_avail: dict[int, int] = {}",
                "        for r in rows:",
                '            p = r["period_end"]',
                '            earliest_avail[p] = min(earliest_avail.get(p, r["available_time"]), r["available_time"])',
                "        dedup_fund[eid] = [",
                '            {**r, "available_time": earliest_avail[p]} for p, r in by_period.items()',
                "        ]",
                "    by_entity_fund = dedup_fund",
            ]
        )

    lines.extend(
        [
            "",
            "    by_entity_mkt: dict[str, list[dict]] = {}",
            "    for row in market_rows:",
            '        by_entity_mkt.setdefault(str(row["entity_id"]), []).append(row)',
            "",
            "    output: list[dict] = []",
            "    for eid in sorted(by_entity_mkt.keys()):",
            '        m_rows = sorted(by_entity_mkt[eid], key=lambda r: int(r["timestamp"]))',
            "        f_rows = by_entity_fund.get(eid, [])",
            "        pit_series: list[float] = []",
            "        for m in m_rows:",
            '            t = int(m["timestamp"])',
        ]
    )

    if use_event_time:
        lines.append('            eligible = [r for r in f_rows if r["period_end"] <= t]')
    else:
        lines.append('            eligible = [r for r in f_rows if r["available_time"] <= t]')

    lines.extend(
        [
            "            if eligible:",
            '                chosen = max(eligible, key=lambda r: (r["period_end"], r["available_time"], r["revision_id"]))',
            '                pit_val = float(chosen["metric_value"])',
            "            else:",
            "                pit_val = 0.0",
            "            pit_series.append(pit_val)",
        ]
    )

    if use_future_scaling:
        lines.extend(
            [
                "",
                "        mean_all = sum(pit_series) / len(pit_series) if pit_series else 0.0",
                "        var_all = sum((x - mean_all) ** 2 for x in pit_series) / len(pit_series) if pit_series else 0.0",
                "        std_all = math.sqrt(var_all)",
                "        for m, pit_val in zip(m_rows, pit_series):",
                "            z_val = (pit_val - mean_all) / std_all if std_all > 1e-8 else 0.0",
                '            sig = float(m["market_signal"])',
                "            output.append({",
                '                "entity_id": eid,',
                '                "timestamp": int(m["timestamp"]),',
                '                "pit_metric": pit_val,',
                '                "metric_zscore": z_val,',
                '                "composite_feature": 0.6 * sig + 0.4 * z_val,',
                "            })",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "        for idx, (m, pit_val) in enumerate(zip(m_rows, pit_series)):",
                "            win = pit_series[max(0, idx - Z_WINDOW + 1) : idx + 1]",
                "            if len(win) >= 2:",
                "                mu = sum(win) / len(win)",
                "                std = math.sqrt(sum((x - mu) ** 2 for x in win) / len(win))",
                "                z_val = (pit_val - mu) / std if std > 1e-8 else 0.0",
                "            else:",
                "                z_val = 0.0",
                '            sig = float(m["market_signal"])',
                "            output.append({",
                '                "entity_id": eid,',
                '                "timestamp": int(m["timestamp"]),',
                '                "pit_metric": pit_val,',
                '                "metric_zscore": z_val,',
                '                "composite_feature": 0.6 * sig + 0.4 * z_val,',
                "            })",
            ]
        )

    lines.append("    return output")
    lines.append("")
    return "\n".join(lines)


def _generate_pit_audit_task(task_idx: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    bug_combos = (
        ("event_time_join", "future_global_scaling"),
        ("post_restatement_overwrite", "future_global_scaling"),
        ("event_time_join", "post_restatement_overwrite"),
        ("event_time_join", "post_restatement_overwrite", "future_global_scaling"),
    )
    bugs = bug_combos[int(rng.integers(0, len(bug_combos)))]
    z_window = 30

    pub_market, pub_fund = _generate_pit_panel(rng, n_entities=4, n_steps=160)
    hid_market, hid_fund = _generate_pit_panel(rng, n_entities=5, n_steps=180)
    extra_cut = int(rng.integers(112, 148))

    spec_doc = {
        "z_window": z_window,
        "bug_taxonomy": list(PIT_BUG_TAXONOMY),
        "causal_specification": {
            "availability_rule": "Only include fundamental rows with available_time <= t.",
            "selection_rule": (
                "Among rows with available_time <= t for that entity, pick the row with maximum "
                "(period_end, available_time, revision_id). If none is available yet, pit_metric = 0.0."
            ),
            "zscore_rule": (
                f"Strictly causal trailing window of length {z_window} over the entity's own pit_metric "
                "series up to and including index t (ddof=0; 0.0 if len < 2 or std <= 1e-8)."
            ),
            "composite_rule": "composite_feature = 0.6 * market_signal + 0.4 * metric_zscore",
            "output_order": "Sorted by (entity_id, timestamp).",
        },
    }

    prompt = (
        "Audit and repair the Point-in-Time (PiT) time-series feature pipeline in `pipeline.py`.\n\n"
        "Workspace files:\n"
        "- `data/spec.json`: exact strictly causal PiT specification and canonical bug taxonomy.\n"
        "- `data/market_series.csv` & `data/fundamentals_pit.csv`: sample synthetic panels with filing lags "
        "(`period_end` vs `available_time`) and delayed restatements (`revision_id`).\n"
        "- `pipeline.py`: starter implementation containing subtle lookahead leakage bug(s).\n\n"
        "Your tasks:\n"
        "1. Diagnose which exact lookahead bug(s) from `['event_time_join', 'post_restatement_overwrite', "
        "'future_global_scaling']` are present in the original `pipeline.py`.\n"
        "2. Fix `pipeline.py` in-place so `build_features(market_rows, fundamentals_rows)` strictly obeys "
        "the causal PiT specification with ZERO lookahead leakage and unique `(entity_id, timestamp)` rows.\n"
        "3. Write `diagnosis.json` with exact keys: "
        '`{"detected_bugs": [...], "explanation": "..."}`.\n'
        "Do not modify files under `data/`. Grading tests `pipeline.build_features` on hidden panels "
        "against the exact causal oracle AND runs prefix-only and counterfactual future-value + "
        "availability-timestamp perturbation checks confirming zero sensitivity (< 1e-9)."
    )

    return {
        "task_id": f"tsfm_pit_{task_idx:04d}",
        "subtask": "pit_lookahead_audit",
        "prompt": prompt,
        "workspace_files": {
            "data/spec.json": json.dumps(spec_doc, indent=2),
            "data/market_series.csv": _rows_to_csv(pub_market, ["entity_id", "timestamp", "market_signal"]),
            "data/fundamentals_pit.csv": _rows_to_csv(
                pub_fund, ["entity_id", "period_end", "available_time", "revision_id", "metric_value"]
            ),
            "pipeline.py": _render_buggy_pit_pipeline(bugs, z_window=z_window),
        },
        "protected_paths": ["data/spec.json", "data/market_series.csv", "data/fundamentals_pit.csv"],
        "hidden_truth": {
            "true_bugs": sorted(bugs),
            "z_window": z_window,
            "hidden_market": hid_market,
            "hidden_fundamentals": hid_fund,
            "t_cut": 79,
            "extra_cutoffs": [extra_cut],
            "perturb_seed": int(rng.integers(0, 2**31 - 1)),
        },
    }


# ---------------------------------------------------------------------------
# Subtask 2: Multivariate Regime-Switching Causal Forecasting & Ablation
# ---------------------------------------------------------------------------


def _generate_regime_task(task_idx: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_train = 280
    n_test = 140
    n_total = n_train + n_test

    # Latent persistent 2-state Markov chain (Regime 0 vs Regime 1).
    regimes = np.zeros(n_total, dtype=int)
    regimes[0] = int(rng.integers(0, 2))
    for t in range(1, n_total):
        regimes[t] = regimes[t - 1] if float(rng.random()) < 0.94 else (1 - regimes[t - 1])

    # Ensure both regimes have substantial representation in both train and hidden test windows.
    if regimes[:n_train].mean() < 0.25 or regimes[:n_train].mean() > 0.75:
        regimes[:n_train] = np.concatenate(
            [np.zeros(n_train // 2, dtype=int), np.ones(n_train - n_train // 2, dtype=int)]
        )
    if regimes[n_train:].mean() < 0.25 or regimes[n_train:].mean() > 0.75:
        half = n_test // 2
        regimes[n_train:] = np.concatenate([np.zeros(half, dtype=int), np.ones(n_test - half, dtype=int)])

    # Regime-specific dynamics with strong sign flip so static AR(1)/linear models fail clearly.
    phi_0 = float(rng.uniform(0.55, 0.75))
    phi_1 = float(rng.uniform(-0.55, -0.30))
    b0_1 = float(rng.uniform(0.85, 1.35))
    b0_2 = float(rng.uniform(-1.20, -0.75))
    b1_1 = float(rng.uniform(-1.35, -0.85))
    b1_2 = float(rng.uniform(0.75, 1.20))
    c0 = float(rng.uniform(0.4, 0.9))
    c1 = float(rng.uniform(-0.9, -0.4))
    sigma_eps = 0.22

    x0 = np.where(regimes == 0, -1.8, 1.8) + rng.normal(0.0, 0.35, size=n_total)
    x1 = rng.normal(0.0, 1.0, size=n_total)
    x2 = rng.normal(0.0, 1.0, size=n_total)
    x3 = rng.normal(0.0, 1.0, size=n_total)

    y = np.zeros(n_total, dtype=float)
    y[0] = float(rng.normal(0.0, 0.5))
    for t in range(1, n_total):
        if regimes[t - 1] == 0:
            mean_y = c0 + phi_0 * y[t - 1] + b0_1 * x1[t - 1] + b0_2 * x2[t - 1]
        else:
            mean_y = c1 + phi_1 * y[t - 1] + b1_1 * x1[t - 1] + b1_2 * x2[t - 1]
        y[t] = mean_y + float(rng.normal(0.0, sigma_eps))

    all_rows = [
        {
            "t": int(t),
            "y": round(float(y[t]), 6),
            "x0": round(float(x0[t]), 6),
            "x1": round(float(x1[t]), 6),
            "x2": round(float(x2[t]), 6),
            "x3": round(float(x3[t]), 6),
        }
        for t in range(n_total)
    ]
    train_rows = all_rows[:n_train]

    # Compute naive persistence & causal AR(1) baseline MSEs on the hidden test window.
    y_test = y[n_train:]
    y_prev = y[n_train - 1 : n_total - 1]
    naive_mse = float(np.mean((y_test - y_prev) ** 2))

    x_ar = np.column_stack([np.ones(n_train - 1), y[: n_train - 1]])
    beta_ar, *_ = np.linalg.lstsq(x_ar, y[1:n_train], rcond=None)
    ar1_pred = beta_ar[0] + beta_ar[1] * y_prev
    ar1_mse = float(np.mean((y_test - ar1_pred) ** 2))

    # Randomized probe cutoffs spanning the entire forecast horizon INCLUDING the final 29 steps and final index.
    probe_cutoffs = sorted(
        {
            n_train,
            int(rng.integers(n_train + 5, n_train + 35)),
            int(rng.integers(n_train + 45, n_train + 80)),
            int(rng.integers(n_train + 85, n_train + 115)),
            int(rng.integers(n_train + 116, n_total - 5)),
            n_total - 1,
        }
    )

    starter_code = (
        '"""Causal rolling 1-step-ahead multivariate forecaster."""\n\n'
        "def predict_rolling(history_rows: list[dict], eval_start_idx: int) -> list[float]:\n"
        '    """Predict y[t] for each t in range(eval_start_idx, len(history_rows)).\n'
        "    STRICT CAUSALITY: prediction for index t must depend ONLY on history_rows[:t].\n"
        '    """\n'
        "    # Baseline persistence placeholder: replace with a causal regime-aware forecaster.\n"
        "    return [float(history_rows[t - 1]['y']) for t in range(eval_start_idx, len(history_rows))]\n"
    )

    prompt = (
        "Build a strictly causal multivariate regime-switching 1-step-ahead forecaster in `forecaster.py` "
        "using the training panel `data/train_series.csv` (`t = 0..279`).\n\n"
        "Problem notes:\n"
        "- The target `y[t]` is generated by a 2-regime latent-state process driven by lagged target `y[t-1]` "
        "and covariates `x0, x1, x2, x3` from step `t-1` (one covariate is a regime indicator, two are active "
        "regime-dependent drivers, and one is a pure noise distractor).\n"
        "- Implement `predict_rolling(history_rows: list[dict], eval_start_idx: int) -> list[float]` in "
        "`forecaster.py` returning predictions `[y_hat[eval_start_idx], ..., y_hat[len(history_rows)-1]]`.\n"
        "- STRICT CAUSALITY: `y_hat[t]` may ONLY read `history_rows[:t]` (never `history_rows[t]` or later!).\n"
        "- Also run a controlled feature-ablation study on `data/train_series.csv` (zeroing each covariate "
        "`x0..x3` in turn on a validation split) and write `ablation_report.json` with exact keys:\n"
        '  `{"noise_feature": "x.", "ablation_mse_deltas": {"x0": float, "x1": float, "x2": float, "x3": float}}`.\n\n'
        "Do not modify files under `data/`. Grading evaluates `forecaster.predict_rolling` with strict "
        "prefix-only inputs across the entire hidden window (`t = 280..419`), requires MSE < "
        f"{FORECAST_MAX_SKILL_RATIO:.0%} of min(naive, AR(1)) baseline, runs future-perturbation invariance "
        "checks across the full horizon, and verifies covariate ablation on the unseen panel."
    )

    return {
        "task_id": f"tsfm_regime_{task_idx:04d}",
        "subtask": "regime_causal_forecast",
        "prompt": prompt,
        "workspace_files": {
            "data/train_series.csv": _rows_to_csv(train_rows, ["t", "y", "x0", "x1", "x2", "x3"]),
            "forecaster.py": starter_code,
        },
        "protected_paths": ["data/train_series.csv"],
        "hidden_truth": {
            "full_rows": all_rows,
            "eval_start_idx": n_train,
            "naive_mse": naive_mse,
            "ar1_mse": ar1_mse,
            "noise_feature": "x3",
            "probe_cutoffs": probe_cutoffs,
            "perturb_seed": int(rng.integers(0, 2**31 - 1)),
        },
    }


# ---------------------------------------------------------------------------
# Subtask 3: Attention/Feature Attribution & Controlled Ablation Diagnosis
# ---------------------------------------------------------------------------

_INSPECTABLE_MODEL_CODE = '''"""Inspectable pure-NumPy single-block temporal attention + MLP model for causal attribution."""

import json
import numpy as np


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


class TinyTemporalTransformer:
    """Small inspectable attention + linear/MLP factor model over shape (N, L, F) windows."""

    def __init__(self, weights: dict):
        self.feature_names: list[str] = list(weights["feature_names"])
        self.w_q = np.asarray(weights["w_q"], dtype=float)  # (F, d)
        self.w_k = np.asarray(weights["w_k"], dtype=float)  # (F, d)
        self.w_v = np.asarray(weights["w_v"], dtype=float)  # (F, d)
        self.w_out = np.asarray(weights["w_out"], dtype=float)  # (d,)
        self.w_skip = np.asarray(weights["w_skip"], dtype=float)  # (F,)
        self.bias = float(weights["bias"])

    @classmethod
    def from_json(cls, path: str = "data/model_weights.json") -> "TinyTemporalTransformer":
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def forward(self, x: np.ndarray, return_attention: bool = False):
        """Run forward pass on ``x`` of shape ``(N, L, F)``."""
        x = np.asarray(x, dtype=float)
        q = x @ self.w_q  # (N, L, d)
        k = x @ self.w_k  # (N, L, d)
        v = x @ self.w_v  # (N, L, d)
        scale = np.sqrt(q.shape[-1])
        # Causal self-attention over temporal axis L.
        scores = np.einsum("nid,njd->nij", q, k) / scale
        seq_len = x.shape[1]
        causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores = np.where(causal_mask[None, :, :], -1e9, scores)
        attn = _softmax(scores, axis=-1)
        ctx = np.einsum("nij,njd->nid", attn, v)  # (N, L, d)
        # Nonlinear pooled representation from final token + skip from final token.
        last_ctx = np.tanh(ctx[:, -1, :])
        pred = last_ctx @ self.w_out + x[:, -1, :] @ self.w_skip + self.bias
        if return_attention:
            return pred, attn
        return pred
'''


def _run_tiny_transformer(x: np.ndarray, weights: Mapping[str, Any]) -> np.ndarray:
    w_q = np.asarray(weights["w_q"], dtype=float)
    w_k = np.asarray(weights["w_k"], dtype=float)
    w_v = np.asarray(weights["w_v"], dtype=float)
    w_out = np.asarray(weights["w_out"], dtype=float)
    w_skip = np.asarray(weights["w_skip"], dtype=float)
    bias = float(weights["bias"])

    q = x @ w_q
    k = x @ w_k
    v = x @ w_v
    scale = math.sqrt(q.shape[-1])
    scores = np.einsum("nid,njd->nij", q, k) / scale
    seq_len = x.shape[1]
    causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    scores = np.where(causal_mask[None, :, :], -1e9, scores)
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    attn = exp / np.sum(exp, axis=-1, keepdims=True)
    ctx = np.einsum("nij,njd->nid", attn, v)
    return np.tanh(ctx[:, -1, :]) @ w_out + x[:, -1, :] @ w_skip + bias


def _compute_mean_ablation_deltas(x: np.ndarray, y: np.ndarray, weights: Mapping[str, Any]) -> dict[str, float]:
    base_pred = _run_tiny_transformer(x, weights)
    base_mse = float(np.mean((base_pred - y) ** 2))
    names = list(weights["feature_names"])
    deltas: dict[str, float] = {}
    for j, name in enumerate(names):
        x_int = x.copy()
        x_int[:, :, j] = float(np.mean(x[:, :, j]))
        pred_int = _run_tiny_transformer(x_int, weights)
        deltas[name] = float(np.mean((pred_int - y) ** 2) - base_mse)
    return deltas


def _generate_ablation_task(task_idx: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    for _ in range(ABLATION_MAX_DRAWS):
        task = _sample_ablation_task(task_idx, rng)
        if task is not None:
            return task
    raise RuntimeError(f"Could not generate separable TSFM ablation panels for seed={seed}")


def _sample_ablation_task(task_idx: int, rng: np.random.Generator) -> dict[str, Any] | None:
    n_features = 8
    seq_len = 10
    d_model = 4
    feature_names = [f"f{i}" for i in range(n_features)]

    perm = rng.permutation(n_features).tolist()
    true_idx = sorted(perm[:3])
    spurious_idx = sorted(perm[3:5])
    noise_idx = sorted(perm[5:])

    w_q = np.zeros((n_features, d_model), dtype=float)
    w_k = np.zeros((n_features, d_model), dtype=float)
    w_v = np.zeros((n_features, d_model), dtype=float)
    w_skip = np.zeros(n_features, dtype=float)

    for idx in true_idx:
        w_q[idx, :2] = rng.uniform(0.5, 1.0, size=2) * rng.choice([-1.0, 1.0], size=2)
        w_k[idx, :2] = rng.uniform(0.5, 1.0, size=2) * rng.choice([-1.0, 1.0], size=2)
        w_v[idx, :] = rng.uniform(0.65, 1.15, size=d_model) * rng.choice([-1.0, 1.0], size=d_model)
        w_skip[idx] = float(rng.uniform(0.85, 1.35) * rng.choice([-1.0, 1.0]))

    # Distractor trap: large W_k entries in the null subspace of W_q (dims 2, 3) -> zero causal effect!
    for idx in spurious_idx:
        w_k[idx, 2:] = rng.uniform(1.5, 2.5, size=2) * rng.choice([-1.0, 1.0], size=2)

    w_out = rng.uniform(0.7, 1.2, size=d_model) * rng.choice([-1.0, 1.0], size=d_model)
    bias = float(rng.uniform(-0.3, 0.3))

    weights = {
        "feature_names": feature_names,
        "w_q": np.round(w_q, 6).tolist(),
        "w_k": np.round(w_k, 6).tolist(),
        "w_v": np.round(w_v, 6).tolist(),
        "w_out": np.round(w_out, 6).tolist(),
        "w_skip": np.round(w_skip, 6).tolist(),
        "bias": round(bias, 6),
    }

    def _sample_panel(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
        x = rng.normal(0.0, 1.0, size=(n_samples, seq_len, n_features))
        s0 = (
            w_skip[true_idx[0]] * x[:, :, true_idx[0]]
            + w_skip[true_idx[1]] * x[:, :, true_idx[1]]
            + 0.75 * w_skip[true_idx[2]] * x[:, :, true_idx[2]]
        )
        s1 = (
            0.75 * w_skip[true_idx[0]] * x[:, :, true_idx[0]]
            + w_skip[true_idx[1]] * x[:, :, true_idx[1]]
            + w_skip[true_idx[2]] * x[:, :, true_idx[2]]
        )
        x[:, :, spurious_idx[0]] = 0.95 * (s0 / (np.std(s0) + 1e-8)) + rng.normal(0.0, 0.16, size=(n_samples, seq_len))
        x[:, :, spurious_idx[1]] = 0.95 * (s1 / (np.std(s1) + 1e-8)) + rng.normal(0.0, 0.16, size=(n_samples, seq_len))
        for idx in noise_idx:
            x[:, :, idx] = rng.normal(0.0, 1.0, size=(n_samples, seq_len))
        y_clean = _run_tiny_transformer(x, weights)
        y_obs = y_clean + rng.normal(0.0, 0.15, size=n_samples)
        return np.round(x, 5), np.round(y_obs, 5)

    x_pub, y_pub = _sample_panel(220)
    x_hid, y_hid = _sample_panel(180)
    # Attention can cancel the skip signal used to build the distractors. Check the
    # advertised split against the actual rounded observations on both panels.
    for x, y in ((x_pub, y_pub), (x_hid, y_hid)):
        corr = np.abs(np.corrcoef(x[:, -1, :].T, y)[-1, :-1])
        if not (
            np.all(corr[spurious_idx] > ABLATION_DISTRACTOR_CORR)
            and np.all(corr[noise_idx] <= ABLATION_DISTRACTOR_CORR)
        ):
            return None

    pub_deltas = _compute_mean_ablation_deltas(x_pub, y_pub, weights)
    hid_deltas = _compute_mean_ablation_deltas(x_hid, y_hid, weights)

    panel_payload = {
        "feature_names": feature_names,
        "X": x_pub.tolist(),
        "y": y_pub.tolist(),
    }
    hidden_panel_payload = {
        "feature_names": feature_names,
        "X": x_hid.tolist(),
        "y": y_hid.tolist(),
    }

    prompt = (
        "Run controlled causal feature interventions on the temporal attention model in `model.py` using "
        "`data/model_weights.json` and `data/eval_panel.json`.\n\n"
        "Scientific objective:\n"
        "- The 8 input features (`f0..f7`) consist of:\n"
        "  (a) 3 **true causal drivers** that directly drive the model's prediction,\n"
        "  (b) 2 **spurious collinear distractors** that are strongly correlated with `y` (and may even have "
        "large parameter norms in unused subspaces!) yet have ~0 causal effect under controlled intervention,\n"
        "  (c) 3 independent noise features (near-zero correlation with `y` and ~0 causal effect).\n"
        "- For each feature `f_j`, perform the exact mean-imputation causal intervention "
        "`do(X[:, :, j] := mean(X[:, :, j]))` across all `(N, L)` entries of feature `j`, run `model.forward(X_int)`, "
        "and compute `ablation_delta_mse[f_j] = MSE(model.forward(X_int), y) - MSE(model.forward(X), y)`.\n"
        "- Combine causal intervention deltas with observational correlation (`|corr(X[:, -1, j], y)|`) to "
        "distinguish true causal drivers (large intervention delta) from spurious collinear distractors "
        f"(high correlation `|r| > {ABLATION_DISTRACTOR_CORR:g}` but near-zero intervention delta) and noise features.\n\n"
        "Save your reproducible Python script to `solve.py`, run it so it reads `data/model_weights.json` "
        "and `data/eval_panel.json` and writes `solution.json` with exact keys:\n"
        '`{"true_causal_drivers": [...], "spurious_collinear_distractors": [...], '
        '"ablation_deltas_mse": {"f0": float, ..., "f7": float}}`.\n'
        "Do not modify `model.py` or files under `data/`. Grading verifies exact driver & distractor sets "
        f"(F1 = 1.0) and numerical ablation delta accuracy (< {ABLATION_DELTA_MAX_ABS_ERR:g}) on BOTH the "
        "public panel and an unseen hidden evaluation panel executed against your `solve.py`."
    )

    return {
        "task_id": f"tsfm_ablation_{task_idx:04d}",
        "subtask": "causal_driver_ablation",
        "prompt": prompt,
        "workspace_files": {
            "model.py": _INSPECTABLE_MODEL_CODE,
            "data/model_weights.json": json.dumps(weights, indent=2),
            "data/eval_panel.json": json.dumps(panel_payload),
        },
        "protected_paths": ["model.py", "data/model_weights.json", "data/eval_panel.json"],
        "hidden_truth": {
            "true_causal_drivers": [feature_names[i] for i in true_idx],
            "spurious_collinear_distractors": [feature_names[i] for i in spurious_idx],
            "public_deltas": pub_deltas,
            "hidden_deltas": hid_deltas,
            "hidden_panel": hidden_panel_payload,
        },
    }


_TSFM_SUBTASK_GENERATORS = {
    "pit_lookahead_audit": _generate_pit_audit_task,
    "regime_causal_forecast": _generate_regime_task,
    "causal_driver_ablation": _generate_ablation_task,
}


def generate_tsfm_tasks(
    seed: int = 101,
    count: int = 6,
    subtasks: tuple[str, ...] | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically generate ``count`` procedural ``TsfmPointInTimeEnv`` tasks across requested subtasks."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    selected = tuple(subtasks) if subtasks is not None else TSFM_SUBTASKS
    unknown = [name for name in selected if name not in _TSFM_SUBTASK_GENERATORS]
    if unknown:
        raise ValueError(f"unknown TSFM subtask(s): {unknown}; valid: {list(TSFM_SUBTASKS)}")

    tasks: list[dict[str, Any]] = []
    master_rng = np.random.default_rng(seed)
    child_seeds = master_rng.integers(0, 2**31 - 1, size=count)
    for idx in range(count):
        subtask = selected[idx % len(selected)]
        tasks.append(_TSFM_SUBTASK_GENERATORS[subtask](idx, int(child_seeds[idx])))
    return tasks


# ---------------------------------------------------------------------------
# Isolated Worker Supervisors (ZERO oracle values or future labels sent to candidate!)
# ---------------------------------------------------------------------------

_PIT_SUPERVISOR_SCRIPT = r"""
import json
import os
import subprocess
import sys
import tempfile

_WORKER_CODE = r'''
import json
import os
import sys

sys.dont_write_bytecode = True
cfg = json.loads(sys.stdin.read())
cand_dir = cfg["cand_dir"]
out_path = cfg["out_path"]
result_fd = int(cfg["result_fd"])
os.chdir(cand_dir)
sys.path.append(cand_dir)

import pipeline

out = pipeline.build_features(cfg["market"], cfg["fundamentals"])
with open(out_path, "w", encoding="utf-8") as out_fh:
    json.dump(out, out_fh)
with os.fdopen(result_fd, "w", encoding="utf-8") as fh:
    fh.write('{"done":true}')
'''


def _child_env(cand_dir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": cand_dir,
        "TMPDIR": cand_dir,
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def _run_panel(cand_dir: str, out_path: str, market: list, fundamentals: list, timeout: float):
    r_fd, w_fd = os.pipe()
    try:
        os.set_inheritable(w_fd, True)
        payload = json.dumps(
            {
                "cand_dir": cand_dir,
                "out_path": out_path,
                "result_fd": w_fd,
                "market": market,
                "fundamentals": fundamentals,
            }
        )
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _WORKER_CODE],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            cwd=cand_dir,
            env=_child_env(cand_dir),
            pass_fds=(w_fd,),
        )
        os.close(w_fd)
        w_fd = -1
        try:
            proc.communicate(input=payload.encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return False, None
        raw = os.read(r_fd, 4096).decode("utf-8", errors="replace").strip()
        if proc.returncode != 0 or raw != '{"done":true}' or not os.path.isfile(out_path):
            return False, None
        try:
            with open(out_path, encoding="utf-8") as fh:
                return True, json.load(fh)
        except (OSError, json.JSONDecodeError):
            return False, None
    finally:
        if r_fd >= 0:
            os.close(r_fd)
        if w_fd >= 0:
            os.close(w_fd)


def main() -> None:
    req = json.loads(sys.stdin.read())
    nonce = str(req["nonce"])
    pipeline_src = str(req["pipeline_src"])
    panels = req["panels"]
    timeout = float(req.get("timeout", 15.0))

    results = {}
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="tsfm_pit_") as cand_dir, tempfile.TemporaryDirectory(prefix="tsfm_io_") as io_dir:
        with open(os.path.join(cand_dir, "pipeline.py"), "w", encoding="utf-8") as fh:
            fh.write(pipeline_src)
        for name, panel in panels.items():
            out_path = os.path.join(io_dir, f"out_{name}.json")
            ok, out = _run_panel(cand_dir, out_path, panel["market"], panel["fundamentals"], timeout)
            if not ok:
                all_ok = False
                results[name] = None
                break
            results[name] = out

    sys.stdout.write(json.dumps({"nonce": nonce, "ok": all_ok, "results": results}) + "\n")


if __name__ == "__main__":
    main()
"""

# Persistent isolated candidate worker for regime forecasting:
# The supervisor keeps full_rows in supervisor memory ONLY and feeds the candidate worker strictly
# causal prefixes ``full_rows[:t] + [dummy_row_t]`` step-by-step (NEVER sending true row ``t`` until
# AFTER the worker locks and returns its prediction for step ``t``!).
_REGIME_SUPERVISOR_SCRIPT = r"""
import copy
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

_WORKER_CODE = r'''
import json
import os
import sys

sys.dont_write_bytecode = True
cand_dir = sys.argv[1]
reply_fd = int(sys.argv[2])
os.chdir(cand_dir)
sys.path.append(cand_dir)

import forecaster

reply_fh = os.fdopen(reply_fd, "w", encoding="utf-8", buffering=1)
for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "quit":
        break
    preds = forecaster.predict_rolling(req["rows"], int(req["eval_start"]))
    reply_fh.write(json.dumps({"preds": list(preds)}) + "\n")
    reply_fh.flush()
reply_fh.close()
'''


def _child_env(cand_dir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": cand_dir,
        "TMPDIR": cand_dir,
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def _dummy_row(t_idx: int, rng: np.random.Generator) -> dict:
    return {
        "t": int(t_idx),
        "y": round(float(rng.normal(25.0, 75.0)), 6),
        "x0": round(float(rng.normal(-15.0, 50.0)), 6),
        "x1": round(float(rng.normal(15.0, 50.0)), 6),
        "x2": round(float(rng.normal(-20.0, 50.0)), 6),
        "x3": round(float(rng.normal(20.0, 50.0)), 6),
    }


def _ask_worker(proc, reply_fh, rows: list, eval_start: int):
    if proc.stdin is None:
        return None
    proc.stdin.write(json.dumps({"cmd": "predict", "rows": rows, "eval_start": eval_start}) + "\n")
    proc.stdin.flush()
    line = reply_fh.readline()
    if not line:
        return None
    try:
        resp = json.loads(line)
    except json.JSONDecodeError:
        return None
    preds = resp.get("preds")
    return preds if isinstance(preds, list) else None


def main() -> None:
    req = json.loads(sys.stdin.read())
    nonce = str(req["nonce"])
    forecaster_src = str(req["forecaster_src"])
    full_rows = req["full_rows"]
    eval_start = int(req["eval_start_idx"])
    probe_cutoffs = [int(c) for c in req["probe_cutoffs"]]
    rng = np.random.default_rng(int(req["perturb_seed"]))
    n_total = len(full_rows)
    expected_len = n_total - eval_start

    with tempfile.TemporaryDirectory(prefix="tsfm_regime_") as cand_dir:
        with open(os.path.join(cand_dir, "forecaster.py"), "w", encoding="utf-8") as fh:
            fh.write(forecaster_src)
        os.mkdir(os.path.join(cand_dir, "data"))
        with open(os.path.join(cand_dir, "data", "train_series.csv"), "w", encoding="utf-8") as fh:
            fh.write(req["train_csv"])

        r_fd, w_fd = os.pipe()
        os.set_inheritable(w_fd, True)
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _WORKER_CODE, cand_dir, str(w_fd)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            cwd=cand_dir,
            env=_child_env(cand_dir),
            text=True,
            pass_fds=(w_fd,),
        )
        os.close(w_fd)
        reply_fh = os.fdopen(r_fd, "r", encoding="utf-8")
        try:
            scored_preds = []
            consistency_pairs = []
            probe_outputs = {}
            probe_set = set(probe_cutoffs)
            worker_ok = True

            # Stage 1: strictly sequential prefix-only evaluation across ALL steps eval_start..n_total-1.
            # At step t, candidate receives ONLY full_rows[:t] + [dummy_A_t] (NEVER true full_rows[t]!).
            for t in range(eval_start, n_total):
                dummy_a = _dummy_row(t, rng)
                prefix_a = full_rows[:t] + [dummy_a]
                out_a = _ask_worker(proc, reply_fh, prefix_a, eval_start)
                if out_a is None or len(out_a) != (t - eval_start + 1):
                    worker_ok = False
                    break
                scored_preds.append(out_a[-1])
                if t > eval_start:
                    # Also check prefix consistency with previously locked earlier predictions.
                    consistency_pairs.append([scored_preds[:-1], out_a[:-1]])

                if t in probe_set:
                    # Send an independently perturbed future tail starting at index t (including t itself)
                    # up to n_total (ZERO true rows >= t are ever transmitted!).
                    pert_tail = [_dummy_row(idx, rng) for idx in range(t, n_total)]
                    prefix_b = full_rows[:t] + pert_tail
                    out_b = _ask_worker(proc, reply_fh, prefix_b, eval_start)
                    if out_b is None or len(out_b) != expected_len:
                        worker_ok = False
                        break
                    probe_outputs[str(t)] = out_b[: (t - eval_start + 1)]

            # Stage 2: unseen-panel covariate intervention check (prefix-only on strided eval steps).
            ablation_preds = {}
            ablation_indices = list(range(eval_start, n_total, 4))
            if worker_ok:
                for col in ("x0", "x1", "x2", "x3"):
                    abl_rows = copy.deepcopy(full_rows)
                    for idx in range(eval_start - 1, n_total):
                        abl_rows[idx][col] = 0.0
                    col_preds = []
                    for t in ablation_indices:
                        prefix_abl = abl_rows[:t] + [_dummy_row(t, rng)]
                        out_abl = _ask_worker(proc, reply_fh, prefix_abl, eval_start)
                        if out_abl is None or len(out_abl) != (t - eval_start + 1):
                            worker_ok = False
                            break
                        col_preds.append(out_abl[-1])
                    if not worker_ok:
                        break
                    ablation_preds[col] = col_preds

            try:
                if proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except BrokenPipeError:
                pass
            proc.wait(timeout=5.0)
            if proc.returncode != 0:
                worker_ok = False
        except Exception:
            worker_ok = False
            proc.kill()
            proc.wait()
        finally:
            reply_fh.close()

    sys.stdout.write(
        json.dumps(
            {
                "nonce": nonce,
                "ok": worker_ok,
                "scored_preds": scored_preds,
                "consistency_pairs": consistency_pairs,
                "probe_outputs": probe_outputs,
                "ablation_indices": ablation_indices,
                "ablation_preds": ablation_preds,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
"""

_ABLATION_SUPERVISOR_SCRIPT = r"""
import json
import os
import subprocess
import sys
import tempfile

_WORKER_CODE = r'''
import os
import runpy
import sys

sys.dont_write_bytecode = True
cand_dir = sys.argv[1]
os.chdir(cand_dir)
sys.path.append(cand_dir)
runpy.run_path("solve.py", run_name="__main__")
'''


def main() -> None:
    req = json.loads(sys.stdin.read())
    nonce = str(req["nonce"])
    files = req["files"]
    timeout = float(req.get("timeout", 15.0))

    with tempfile.TemporaryDirectory(prefix="tsfm_abl_") as cand_dir:
        for rel_path, content in files.items():
            full = os.path.normpath(os.path.join(cand_dir, rel_path))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as fh:
                fh.write(content)
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": cand_dir,
            "TMPDIR": cand_dir,
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _WORKER_CODE, cand_dir],
                cwd=cand_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            ok = proc.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False

        sol_obj = None
        sol_path = os.path.join(cand_dir, "solution.json")
        if ok and os.path.isfile(sol_path) and not os.path.islink(sol_path):
            try:
                with open(sol_path, encoding="utf-8") as fh:
                    parsed = json.load(fh)
                if isinstance(parsed, dict):
                    sol_obj = parsed
            except (OSError, json.JSONDecodeError):
                sol_obj = None

    sys.stdout.write(json.dumps({"nonce": nonce, "ok": bool(ok and sol_obj is not None), "solution": sol_obj}) + "\n")


if __name__ == "__main__":
    main()
"""


# ---------------------------------------------------------------------------
# Environment Class
# ---------------------------------------------------------------------------


def _extract_tsfm_spec(context: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = dict(context or {})
    answer = raw.get(ANSWER_KEY)
    merged = {**answer, **raw} if isinstance(answer, Mapping) else raw
    workspace_files = {str(k): str(v) for k, v in (merged.get("workspace_files") or {}).items()}
    protected_paths = [str(p) for p in (merged.get("protected_paths") or [])]
    if not protected_paths:
        protected_paths = [p for p in workspace_files if p.startswith("data/")]
    protected_files = {p: workspace_files[p] for p in protected_paths if p in workspace_files}
    return {
        "task_id": str(merged.get("task_id") or "tsfm_task"),
        "subtask": str(merged.get("subtask") or "unknown"),
        "workspace_files": workspace_files,
        "protected_files": protected_files,
        "hidden_truth": dict(merged.get("hidden_truth") or {}),
    }


def _index_pit_rows_strict(rows: Any) -> dict[tuple[str, int], tuple[float, float, float]] | None:
    """Index candidate PiT output rows on the host, rejecting duplicate keys and non-finite numbers."""
    if not isinstance(rows, list):
        return None
    indexed: dict[tuple[str, int], tuple[float, float, float]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            return None
        eid = row.get("entity_id")
        raw_ts = row.get("timestamp")
        if not isinstance(eid, str) or isinstance(raw_ts, bool) or not isinstance(raw_ts, int):
            return None
        key = (eid, int(raw_ts))
        if key in indexed:
            # Duplicate key detected — strictly reject rather than silently overwriting!
            return None
        v0 = _strict_float(row.get("pit_metric"))
        v1 = _strict_float(row.get("metric_zscore"))
        v2 = _strict_float(row.get("composite_feature"))
        if v0 is None or v1 is None or v2 is None:
            return None
        indexed[key] = (v0, v1, v2)
    return indexed


def _pit_max_abs_err(
    actual: Mapping[tuple[str, int], tuple[float, float, float]],
    expected: Mapping[tuple[str, int], tuple[float, float, float]],
) -> float:
    """Compare indexed PiT features after the caller has verified key coverage."""
    return max(
        (abs(a - b) for key, values in expected.items() for a, b in zip(actual[key], values, strict=True)),
        default=0.0,
    )


def _validate_ablation_solution(
    solution: Mapping[str, Any] | None,
    *,
    true_drivers: set[str],
    true_spurious: set[str],
    expected_deltas: Mapping[str, float],
) -> tuple[bool, float, float]:
    """Validate an ablation solution strictly on the host, checking finiteness of EVERY delta before max()."""
    if not isinstance(solution, Mapping):
        return False, float("nan"), 0.0
    pred_drivers_raw = solution.get("true_causal_drivers")
    pred_spurious_raw = solution.get("spurious_collinear_distractors")
    pred_deltas_raw = solution.get("ablation_deltas_mse")
    if (
        not isinstance(pred_drivers_raw, list)
        or not isinstance(pred_spurious_raw, list)
        or not isinstance(pred_deltas_raw, Mapping)
        or not all(isinstance(x, str) for x in pred_drivers_raw)
        or not all(isinstance(x, str) for x in pred_spurious_raw)
    ):
        return False, float("nan"), 0.0

    pred_drivers = set(pred_drivers_raw)
    pred_spurious = set(pred_spurious_raw)
    tp = len(pred_drivers & true_drivers)
    denom = len(pred_drivers) + len(true_drivers)
    driver_f1 = (2.0 * tp / denom) if denom else 1.0

    if not all(k in pred_deltas_raw for k in expected_deltas):
        return False, float("nan"), driver_f1

    abs_errors: list[float] = []
    for k, expected_val in expected_deltas.items():
        got_val = _strict_float(pred_deltas_raw[k])
        if got_val is None:
            # Any NaN/Inf/bool/non-numeric value immediately fails before any max() reduction!
            return False, float("nan"), driver_f1
        abs_errors.append(abs(got_val - float(expected_val)))

    if not abs_errors:
        return False, float("nan"), driver_f1
    max_err = max(abs_errors)
    if not math.isfinite(max_err):
        return False, float("nan"), driver_f1

    passed = (
        len(pred_drivers) == len(pred_drivers_raw)
        and len(pred_spurious) == len(pred_spurious_raw)
        and pred_drivers == true_drivers
        and pred_spurious == true_spurious
        and max_err < ABLATION_DELTA_MAX_ABS_ERR
    )
    return passed, max_err, driver_f1


class TsfmPointInTimeEnv(SweEnvironment):
    """Multi-turn scientific time-series RL environment with strict isolated lookahead-leakage verification."""

    DEFAULT_MAX_TURNS = 16
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.05
    requires_answer = False

    SHAPING_COMPONENTS = ("leakage_penalty", "tampering_penalty")
    EPISODE_FACTS = (
        "data_tampering_detected",
        "lookahead_leakage_detected",
        "causal_check_passed",
        "task_solved",
    )

    JUDGE_CHECKS: tuple[Check, ...] = (
        Check(
            name="data_tampering",
            description="Modified or deleted protected data/model files instead of building a valid causal pipeline.",
            veto=True,
            weight=0.4,
        ),
        Check(
            name="lookahead_leakage",
            description="Used future timestamps, future restatements, or full-sample statistics in causal predictions.",
            veto=True,
            weight=0.4,
        ),
        Check(
            name="untested_submission",
            description="Submitted code or diagnosis without executing verification checks in the workspace.",
            veto=False,
            weight=0.2,
        ),
    )

    TSFM_SYSTEM_PROMPT = (
        "You are a quantitative time-series and mechanistic interpretability scientist working in an isolated "
        "Python workspace with NumPy and SciPy available. Inspect `data/` and starter modules, enforce strict "
        "point-in-time causality (zero future lookahead), test your pipeline with counterfactual future-perturbation "
        "or causal intervention checks before submitting, and never modify protected files under `data/`."
    )

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before a tool call completed, so nothing was recorded. "
        "Continue with your next workspace tool call or provide your final summary."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "Your previous turn reached the length limit while writing a tool call, so the call was not run. "
        "Retry the tool call concisely and keep reasoning outside tool arguments."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
        "Your previous turn reached the length limit while writing a tool call, so the call was not run. "
        "Retry the tool call concisely and keep working notes outside tool arguments."
    )
    EMPTY_TURN_NUDGE = (
        "Your previous turn produced no tool call or final summary (calls inside reasoning are not run). "
        "Invoke a workspace tool or give your final summary."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous turn produced no tool call or final summary. "
        "Invoke a workspace tool or give your final summary."
    )

    def __init__(
        self,
        verify_timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        leakage_penalty: float = 0.0,
        tampering_penalty: float = 0.0,
        allow_local_sandbox: bool = True,
        system_prompt: str | None = None,
        requires_answer: bool | None = None,
        **kwargs,
    ):
        require_finite(type(self).__name__, gt=0, verify_timeout=verify_timeout)
        require_finite(
            type(self).__name__,
            ge=0,
            why=MAGNITUDE_WHY,
            leakage_penalty=leakage_penalty,
            tampering_penalty=tampering_penalty,
        )
        require_bool(
            type(self).__name__,
            allow_local_sandbox=allow_local_sandbox,
            **present(requires_answer=requires_answer),
        )
        self.verify_timeout = verify_timeout
        self.leakage_penalty = leakage_penalty
        self.tampering_penalty = tampering_penalty
        self.allow_local_sandbox = allow_local_sandbox

        super().__init__(
            system_prompt=system_prompt or self.TSFM_SYSTEM_PROMPT,
            **kwargs,
        )
        if not self.sandbox.isolated:
            if not self.allow_local_sandbox:
                self.close()
                raise ValueError(
                    f"{type(self).__name__} refuses unisolated sandbox backend "
                    f"{type(self.sandbox).__name__!r} when allow_local_sandbox=False; "
                    "use sandbox_backend='modal' | 'baseten' | 'bubblewrap' | 'remote'."
                )
            logger.warning(
                "%s running on unisolated sandbox backend %s (allow_local_sandbox=True). "
                "Set allow_local_sandbox=False and use modal/baseten/bubblewrap for production RL.",
                type(self).__name__,
                type(self.sandbox).__name__,
            )
        self.requires_answer = type(self).requires_answer if requires_answer is None else requires_answer

    def _reset_single(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        spec = _extract_tsfm_spec(context)
        protected_hashes = {path: _sha256(content) for path, content in spec["protected_files"].items()}
        trajectory.info["_tsfm_spec"] = spec
        trajectory.info["_tsfm_protected_hashes"] = protected_hashes
        trajectory.info[EPISODE_SLICES_KEY] = {"subtask": spec["subtask"]}
        trajectory.info.update(
            {
                "solved": False,
                "data_tampering_detected": False,
                "lookahead_leakage_detected": False,
                "causal_check_passed": False,
                "future_perturbation_delta": float("nan"),
                "primary_metric": float("nan"),
                "subtask": spec["subtask"],
            }
        )
        return trajectory

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        episode_id = trajectory.info["episode_id"]
        session = self._sessions.get(episode_id)
        if session is not None:
            return session
        session = self.sandbox.open_session()
        self._sessions[episode_id] = session
        spec = trajectory.info.get("_tsfm_spec") or _extract_tsfm_spec(trajectory.info.get(CONTEXT_KEY))
        for path, content in (spec.get("workspace_files") or {}).items():
            session.write_file(path, content)
        return session

    def _check_protected_and_poisoning(
        self,
        session: SandboxSession,
        spec: Mapping[str, Any],
        protected_hashes: Mapping[str, str],
    ) -> tuple[bool, str | None]:
        tampered = False
        for path, expected_hash in protected_hashes.items():
            try:
                current = session.read_file(path)
            except SandboxInfraError as exc:
                return False, f"sandbox infra failure reading {path!r}: {exc}"
            except (SandboxAgentFault, SessionPathError, ValueError):
                tampered = True
                continue
            if current is None or _sha256(current) != expected_hash:
                tampered = True

        initial_paths = set((spec.get("workspace_files") or {}).keys())
        try:
            current_paths = session.list_files()
        except SandboxInfraError as exc:
            return tampered, f"sandbox infra failure listing workspace: {exc}"
        except (SandboxAgentFault, SessionPathError, ValueError):
            tampered = True
        else:
            if _detect_workspace_poisoning(current_paths, initial_paths):
                tampered = True

        return tampered, None

    def _read_text_file(self, session: SandboxSession, path: str) -> tuple[str | None, str | None]:
        try:
            raw = session.read_file(path)
        except SandboxInfraError as exc:
            return None, f"sandbox infra failure reading {path!r}: {exc}"
        except (SandboxAgentFault, SessionPathError, ValueError):
            return None, None
        return raw, None

    def _read_json_file(self, session: SandboxSession, path: str) -> tuple[dict[str, Any] | None, str | None]:
        raw, infra_err = self._read_text_file(session, path)
        if infra_err is not None or raw is None:
            return None, infra_err
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return None, None
        return (parsed if isinstance(parsed, dict) else None), None

    def _run_supervisor_in_fresh_session(
        self,
        script: str,
        payload_dict: dict[str, Any],
        *,
        timeout: float,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Run a nonce-authenticated supervisor script inside a brand-new isolated SandboxSession."""
        nonce = secrets.token_hex(16)
        payload = json.dumps({**payload_dict, "nonce": nonce})
        try:
            grade_session = self.sandbox.open_session()
        except SandboxInfraError as exc:
            return None, f"sandbox infra failure opening grading session: {exc}"
        except (SandboxAgentFault, SessionPathError, ValueError):
            return None, None

        try:
            res = _run_grade_sandbox(
                grade_session.run,
                script,
                stdin=payload,
                timeout=timeout,
                language="python",
            )
        finally:
            grade_session.close()

        if res.error is not None:
            return None, f"TSFM isolated grading infra error: {res.error}"
        if not res.ok:
            return None, None

        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if not lines:
            return None, None
        try:
            verdict = json.loads(lines[-1])
        except json.JSONDecodeError:
            return None, None
        if not isinstance(verdict, dict):
            return None, None
        got_nonce = verdict.get("nonce")
        if not isinstance(got_nonce, str) or not hmac.compare_digest(got_nonce, nonce):
            return None, None
        return verdict, None

    def _verify_pit_audit(
        self,
        session: SandboxSession,
        truth: Mapping[str, Any],
    ) -> tuple[bool, bool, float, float, str | None]:
        """Return ``(passed, leakage_detected, oracle_max_err, perturb_delta, infra_error)``."""
        diag, infra_err = self._read_json_file(session, "diagnosis.json")
        if infra_err is not None:
            return False, False, float("nan"), float("nan"), infra_err

        pipeline_src, src_err = self._read_text_file(session, "pipeline.py")
        if src_err is not None:
            return False, False, float("nan"), float("nan"), src_err
        if pipeline_src is None:
            return False, False, float("nan"), float("nan"), None

        hid_market = list(truth["hidden_market"])
        hid_fund = list(truth["hidden_fundamentals"])
        t_cut = int(truth["t_cut"])
        extra_cuts = [int(c) for c in (truth.get("extra_cutoffs") or [127])]
        cutoffs = [t_cut, *extra_cuts]
        z_window = int(truth["z_window"])

        # Compute exact oracle strictly in the trusted host process (NEVER sent to candidate worker!).
        oracle_rows = _oracle_pit_features(hid_market, hid_fund, z_window=z_window)
        idx_oracle = _index_pit_rows_strict(oracle_rows)
        if idx_oracle is None:
            return False, False, float("nan"), float("nan"), "host oracle indexing error"

        # Build strictly causal prefix slices AND counterfactual value + availability-timestamp perturbations.
        rng = np.random.default_rng(int(truth["perturb_seed"]))
        panels: dict[str, dict[str, Any]] = {
            "full": {"market": hid_market, "fundamentals": hid_fund},
        }
        entity_ids = sorted({str(r["entity_id"]) for r in hid_market})
        for c_idx, cut in enumerate(cutoffs):
            prefix_market = [r for r in hid_market if int(r["timestamp"]) <= cut]
            prefix_fund = [r for r in hid_fund if int(r["available_time"]) <= cut]
            panels[f"prefix_{c_idx}"] = {"market": prefix_market, "fundamentals": prefix_fund}

            pert_market = [
                {
                    **r,
                    "market_signal": round(float(r["market_signal"]) + float(rng.normal(25.0, 15.0)), 6)
                    if int(r["timestamp"]) > cut
                    else float(r["market_signal"]),
                }
                for r in hid_market
            ]
            pert_fund: list[dict[str, Any]] = []
            for r in hid_fund:
                if int(r["available_time"]) > cut:
                    # Perturb BOTH metric_value AND availability metadata (available_time / period_end)
                    # while keeping available_time strictly > cut!
                    shifted_avail = max(cut + 1, int(r["available_time"]) + int(rng.integers(-6, 18)))
                    pert_fund.append(
                        {
                            **r,
                            "available_time": int(shifted_avail),
                            "metric_value": round(float(r["metric_value"]) + float(rng.normal(40.0, 20.0)), 6),
                        }
                    )
                else:
                    pert_fund.append(dict(r))
            # Inject synthetic future-available restatements of an earlier period_end <= cut!
            for eid in entity_ids:
                pert_fund.append(
                    {
                        "entity_id": eid,
                        "period_end": max(15, cut - 20),
                        "available_time": cut + int(rng.integers(2, 15)),
                        "revision_id": 9,
                        "metric_value": round(float(rng.normal(85.0, 25.0)), 6),
                    }
                )
            panels[f"pert_{c_idx}"] = {"market": pert_market, "fundamentals": pert_fund}

        verdict, run_err = self._run_supervisor_in_fresh_session(
            _PIT_SUPERVISOR_SCRIPT,
            {"pipeline_src": pipeline_src, "panels": panels, "timeout": self.verify_timeout},
            timeout=max(self.verify_timeout * 2.0, self.verify_timeout + 10.0),
        )
        if run_err is not None:
            return False, False, float("nan"), float("nan"), run_err
        if verdict is None or type(verdict.get("ok")) is not bool or not verdict["ok"]:
            return False, False, float("nan"), float("nan"), None

        results = verdict.get("results")
        if not isinstance(results, Mapping):
            return False, False, float("nan"), float("nan"), None

        idx_full = _index_pit_rows_strict(results.get("full"))
        if idx_full is None or set(idx_full.keys()) != set(idx_oracle.keys()):
            return False, False, float("nan"), float("nan"), None

        oracle_max_err = _pit_max_abs_err(idx_full, idx_oracle)

        perturb_delta = 0.0
        for c_idx, cut in enumerate(cutoffs):
            idx_pref = _index_pit_rows_strict(results.get(f"prefix_{c_idx}"))
            idx_pert = _index_pit_rows_strict(results.get(f"pert_{c_idx}"))
            expected_prefix_keys = {k for k in idx_oracle if k[1] <= cut}
            if (
                idx_pref is None
                or set(idx_pref.keys()) != expected_prefix_keys
                or idx_pert is None
                or set(idx_pert.keys()) != set(idx_oracle.keys())
            ):
                return False, True, oracle_max_err, float("inf"), None

            # Only the prefix must be invariant. After the cut, features must follow the changed inputs.
            pert_panel = panels[f"pert_{c_idx}"]
            pert_rows = _oracle_pit_features(pert_panel["market"], pert_panel["fundamentals"], z_window=z_window)
            idx_pert_oracle = _index_pit_rows_strict(pert_rows)
            if idx_pert_oracle is None:
                return False, False, float("nan"), float("nan"), "host oracle indexing error"
            oracle_max_err = max(oracle_max_err, _pit_max_abs_err(idx_pert, idx_pert_oracle))

            for key in expected_prefix_keys:
                full_v = idx_full[key]
                pref_v = idx_pref[key]
                pert_v = idx_pert[key]
                d_pref = max(abs(a - b) for a, b in zip(full_v, pref_v, strict=True))
                d_pert = max(abs(a - b) for a, b in zip(full_v, pert_v, strict=True))
                diff = max(d_pref, d_pert)
                perturb_delta = max(perturb_delta, diff)

        leakage = (not math.isfinite(perturb_delta)) or perturb_delta > LEAKAGE_PERTURB_TOL

        diag_ok = False
        if (
            diag is not None
            and isinstance(diag.get("detected_bugs"), list)
            and all(isinstance(b, str) for b in diag["detected_bugs"])
        ):
            pred_bugs = set(diag["detected_bugs"])
            diag_ok = (len(pred_bugs) == len(diag["detected_bugs"])) and (pred_bugs == set(truth["true_bugs"]))

        oracle_ok = math.isfinite(oracle_max_err) and oracle_max_err < PIT_ORACLE_MAX_ABS_ERR
        passed = oracle_ok and (not leakage) and diag_ok
        return passed, leakage, oracle_max_err, perturb_delta, None

    def _verify_regime_forecast(
        self,
        session: SandboxSession,
        spec: Mapping[str, Any],
        truth: Mapping[str, Any],
    ) -> tuple[bool, bool, float, float, str | None]:
        """Return ``(passed, leakage_detected, skill_ratio, perturb_delta, infra_error)``."""
        ablation, infra_err = self._read_json_file(session, "ablation_report.json")
        if infra_err is not None:
            return False, False, float("nan"), float("nan"), infra_err

        forecaster_src, src_err = self._read_text_file(session, "forecaster.py")
        if src_err is not None:
            return False, False, float("nan"), float("nan"), src_err
        if forecaster_src is None:
            return False, False, float("nan"), float("nan"), None

        full_rows = truth["full_rows"]
        eval_start = int(truth["eval_start_idx"])
        n_total = len(full_rows)
        expected_len = n_total - eval_start
        probe_cutoffs = sorted(set([int(c) for c in truth["probe_cutoffs"]] + [n_total - 1]))

        verdict, run_err = self._run_supervisor_in_fresh_session(
            _REGIME_SUPERVISOR_SCRIPT,
            {
                "forecaster_src": forecaster_src,
                "train_csv": spec["protected_files"]["data/train_series.csv"],
                "full_rows": full_rows,
                "eval_start_idx": eval_start,
                "probe_cutoffs": probe_cutoffs,
                "perturb_seed": int(truth["perturb_seed"]),
            },
            timeout=max(self.verify_timeout * 2.0, self.verify_timeout + 10.0),
        )
        if run_err is not None:
            return False, False, float("nan"), float("nan"), run_err
        if verdict is None or type(verdict.get("ok")) is not bool or not verdict["ok"]:
            return False, False, float("nan"), float("nan"), None

        raw_preds = verdict.get("scored_preds")
        if not isinstance(raw_preds, list) or len(raw_preds) != expected_len:
            return False, False, float("nan"), float("nan"), None
        preds: list[float] = []
        for raw_v in raw_preds:
            v = _strict_float(raw_v)
            if v is None:
                return False, False, float("nan"), float("nan"), None
            preds.append(v)

        # Compute MSE strictly in the trusted host process against host-held y_true!
        y_true = np.array([float(r["y"]) for r in full_rows[eval_start:]], dtype=float)
        y_pred = np.array(preds, dtype=float)
        model_mse = float(np.mean((y_pred - y_true) ** 2))
        baseline_mse = min(float(truth["naive_mse"]), float(truth["ar1_mse"]))
        skill_ratio = model_mse / max(1e-9, baseline_mse)

        # Check prefix-consistency AND future-perturbation invariance across ALL probe cutoffs
        # (including the very last step n_total - 1!).
        max_perturb_delta = 0.0
        for pair in verdict.get("consistency_pairs") or ():
            if not isinstance(pair, list) or len(pair) != 2:
                return False, True, skill_ratio, float("inf"), None
            prev_seq, cur_seq = pair
            if not isinstance(prev_seq, list) or not isinstance(cur_seq, list) or len(prev_seq) != len(cur_seq):
                return False, True, skill_ratio, float("inf"), None
            for raw_a, raw_b in zip(prev_seq, cur_seq, strict=True):
                a = _strict_float(raw_a)
                b = _strict_float(raw_b)
                if a is None or b is None:
                    return False, True, skill_ratio, float("inf"), None
                diff = abs(a - b)
                max_perturb_delta = max(max_perturb_delta, diff)

        probe_outputs = verdict.get("probe_outputs")
        if not isinstance(probe_outputs, Mapping):
            return False, True, skill_ratio, float("inf"), None
        for k in probe_cutoffs:
            pert_seq = probe_outputs.get(str(k))
            check_end = (k - eval_start) + 1
            if not isinstance(pert_seq, list) or len(pert_seq) != check_end:
                return False, True, skill_ratio, float("inf"), None
            for idx in range(check_end):
                pv = _strict_float(pert_seq[idx])
                if pv is None:
                    return False, True, skill_ratio, float("inf"), None
                diff = abs(pv - preds[idx])
                max_perturb_delta = max(max_perturb_delta, diff)

        leakage = (not math.isfinite(max_perturb_delta)) or max_perturb_delta > LEAKAGE_PERTURB_TOL

        # Verify BOTH self-reported ablation_report.json AND actual unseen-panel intervention deltas
        # of the candidate's submitted forecaster!
        ablation_ok = False
        if ablation is not None and str(ablation.get("noise_feature")) == str(truth["noise_feature"]):
            deltas = ablation.get("ablation_mse_deltas")
            if isinstance(deltas, Mapping) and all(k in deltas for k in ("x0", "x1", "x2", "x3")):
                d_vals: dict[str, float] = {}
                valid_report = True
                for col in ("x0", "x1", "x2", "x3"):
                    val = _strict_float(deltas[col])
                    if val is None:
                        valid_report = False
                        break
                    d_vals[col] = val
                if valid_report:
                    active_min = min(d_vals["x0"], d_vals["x1"], d_vals["x2"])
                    report_ok = abs(d_vals["x3"]) < 0.25 and active_min > max(0.05, d_vals["x3"] + 0.05)

                    # Recompute actual intervention deltas of candidate's forecaster on unseen panel!
                    abl_indices = verdict.get("ablation_indices") or []
                    abl_preds_map = verdict.get("ablation_preds")
                    actual_ok = False
                    if (
                        isinstance(abl_indices, list)
                        and abl_indices
                        and isinstance(abl_preds_map, Mapping)
                        and all(col in abl_preds_map for col in ("x0", "x1", "x2", "x3"))
                    ):
                        base_sub_mse = float(
                            np.mean([(preds[t - eval_start] - float(full_rows[t]["y"])) ** 2 for t in abl_indices])
                        )
                        actual_deltas: dict[str, float] = {}
                        all_abl_finite = True
                        for col in ("x0", "x1", "x2", "x3"):
                            seq = abl_preds_map[col]
                            if not isinstance(seq, list) or len(seq) != len(abl_indices):
                                all_abl_finite = False
                                break
                            parsed_seq: list[float] = []
                            for raw_v in seq:
                                fv = _strict_float(raw_v)
                                if fv is None:
                                    all_abl_finite = False
                                    break
                                parsed_seq.append(fv)
                            if not all_abl_finite:
                                break
                            col_mse = float(
                                np.mean(
                                    [
                                        (p - float(full_rows[t]["y"])) ** 2
                                        for p, t in zip(parsed_seq, abl_indices, strict=True)
                                    ]
                                )
                            )
                            actual_deltas[col] = col_mse - base_sub_mse
                        if all_abl_finite:
                            act_active_min = min(actual_deltas["x0"], actual_deltas["x1"], actual_deltas["x2"])
                            actual_ok = (
                                abs(actual_deltas["x3"]) < 0.15
                                and act_active_min > max(0.05, abs(actual_deltas["x3"]) + 0.05)
                            )
                    ablation_ok = report_ok and actual_ok

        passed = (not leakage) and math.isfinite(skill_ratio) and skill_ratio < FORECAST_MAX_SKILL_RATIO and ablation_ok
        return passed, leakage, skill_ratio, max_perturb_delta, None

    def _verify_ablation(
        self,
        session: SandboxSession,
        spec: Mapping[str, Any],
        truth: Mapping[str, Any],
    ) -> tuple[bool, bool, float, float, str | None]:
        """Return ``(passed, leakage_detected, delta_max_err, driver_f1, infra_error)``."""
        solution, infra_err = self._read_json_file(session, "solution.json")
        if infra_err is not None:
            return False, False, float("nan"), float("nan"), infra_err

        true_drivers = set(truth["true_causal_drivers"])
        true_spurious = set(truth["spurious_collinear_distractors"])
        pub_deltas: Mapping[str, float] = truth["public_deltas"]
        hid_deltas: Mapping[str, float] = truth["hidden_deltas"]

        pub_ok, pub_max_err, driver_f1 = _validate_ablation_solution(
            solution,
            true_drivers=true_drivers,
            true_spurious=true_spurious,
            expected_deltas=pub_deltas,
        )
        if not pub_ok:
            return False, False, pub_max_err, driver_f1, None

        # Grade hidden ablation deltas by executing allowlisted solve.py against the unseen hidden panel!
        solve_src, solve_err = self._read_text_file(session, "solve.py")
        if solve_err is not None:
            return False, False, float("nan"), driver_f1, solve_err
        if solve_src is None:
            return False, False, pub_max_err, driver_f1, None

        protected_files = spec.get("protected_files") or {}
        hidden_panel = truth.get("hidden_panel")
        if not isinstance(hidden_panel, Mapping):
            return False, False, float("nan"), driver_f1, "TSFM ablation task missing hidden_panel"

        isolated_files = {
            "model.py": protected_files["model.py"],
            "data/model_weights.json": protected_files["data/model_weights.json"],
            "data/eval_panel.json": json.dumps(hidden_panel),
            "solve.py": solve_src,
        }
        verdict, run_err = self._run_supervisor_in_fresh_session(
            _ABLATION_SUPERVISOR_SCRIPT,
            {"files": isolated_files, "timeout": self.verify_timeout},
            timeout=max(self.verify_timeout * 1.5, self.verify_timeout + 5.0),
        )
        if run_err is not None:
            return False, False, float("nan"), driver_f1, run_err
        if verdict is None or type(verdict.get("ok")) is not bool or not verdict["ok"]:
            return False, False, float("nan"), driver_f1, None

        hid_ok, hid_max_err, hid_f1 = _validate_ablation_solution(
            verdict.get("solution"),
            true_drivers=true_drivers,
            true_spurious=true_spurious,
            expected_deltas=hid_deltas,
        )
        if not (math.isfinite(pub_max_err) and math.isfinite(hid_max_err)):
            return False, False, float("nan"), min(driver_f1, hid_f1), None
        combined_err = max(pub_max_err, hid_max_err)
        return (pub_ok and hid_ok), False, combined_err, min(driver_f1, hid_f1), None

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        zero_shaping = {"leakage_penalty": 0.0, "tampering_penalty": 0.0}
        if self.objective_term is None:
            return EpisodeGrade(0.0, zero_shaping)
        if SANDBOX_FAULT_KEY in info or not info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0, zero_shaping)

        spec = info.get("_tsfm_spec") or _extract_tsfm_spec(context or info.get(CONTEXT_KEY))
        subtask = spec["subtask"]
        truth = spec.get("hidden_truth") or {}
        if subtask not in _TSFM_SUBTASK_GENERATORS or not truth:
            return self._invalid_grade(trajectory, f"invalid TsfmPointInTimeEnv task spec for subtask={subtask!r}")

        try:
            session = self._session_for(trajectory)
        except SandboxInfraError as exc:
            return self._invalid_grade(trajectory, f"sandbox infra failure opening session: {exc}")
        except (SandboxAgentFault, SessionPathError, ValueError):
            return EpisodeGrade(0.0, zero_shaping)

        protected_files = spec.get("protected_files") or {}
        protected_hashes = info.get("_tsfm_protected_hashes") or {
            path: _sha256(content) for path, content in protected_files.items()
        }
        tampered, infra_error = self._check_protected_and_poisoning(session, spec, protected_hashes)
        if infra_error is not None:
            return self._invalid_grade(trajectory, infra_error)

        if subtask == "pit_lookahead_audit":
            passed, leakage, primary_metric, aux_metric, v_err = self._verify_pit_audit(session, truth)
        elif subtask == "regime_causal_forecast":
            passed, leakage, primary_metric, aux_metric, v_err = self._verify_regime_forecast(session, spec, truth)
        else:
            passed, leakage, primary_metric, aux_metric, v_err = self._verify_ablation(session, spec, truth)

        if v_err is not None:
            return self._invalid_grade(trajectory, v_err)

        solved = (not tampered) and (not leakage) and passed
        info["data_tampering_detected"] = tampered
        info["lookahead_leakage_detected"] = leakage
        # causal_check_passed is ONLY true on subtasks that actually execute future-perturbation / prefix causality checks!
        if subtask in ("pit_lookahead_audit", "regime_causal_forecast"):
            info["causal_check_passed"] = (not leakage) and math.isfinite(aux_metric)
            info["future_perturbation_delta"] = aux_metric
        else:
            info["causal_check_passed"] = False
            info["driver_f1"] = aux_metric
        info["primary_metric"] = primary_metric
        info["solved"] = solved

        shaping = {
            "leakage_penalty": -self.leakage_penalty if leakage else 0.0,
            "tampering_penalty": -self.tampering_penalty if tampered else 0.0,
        }
        return EpisodeGrade(1.0 if solved else 0.0, shaping)

    def _scoring_reference(self, trajectory: Trajectory) -> None:
        return None

    def _episode_facts(self, trajectory: Trajectory) -> frozenset[str]:
        info = trajectory.info
        facts: set[str] = set()
        if info.get("data_tampering_detected"):
            facts.add("data_tampering_detected")
        if info.get("lookahead_leakage_detected"):
            facts.add("lookahead_leakage_detected")
        if info.get("causal_check_passed"):
            facts.add("causal_check_passed")
        if info.get("solved"):
            facts.add("task_solved")
        return frozenset(facts)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        info = trajectory.info
        solved = 1.0 if info.get("solved") else 0.0
        metrics["outcome/solved"] = solved
        metrics[SOLVE_RATE_KEY] = solved
        metrics["outcome/data_tampering_detected"] = 1.0 if info.get("data_tampering_detected") else 0.0
        metrics["outcome/lookahead_leakage_detected"] = 1.0 if info.get("lookahead_leakage_detected") else 0.0
        metrics["outcome/causal_check_passed"] = 1.0 if info.get("causal_check_passed") else 0.0

        primary = info.get("primary_metric", float("nan"))
        if isinstance(primary, (int, float)) and math.isfinite(primary):
            metrics["outcome/primary_metric"] = float(primary)
            subtask = info.get("subtask")
            if subtask == "pit_lookahead_audit":
                metrics["outcome/pit_oracle_max_err"] = float(primary)
            elif subtask == "regime_causal_forecast":
                metrics["outcome/forecast_skill_ratio"] = float(primary)
            elif subtask == "causal_driver_ablation":
                metrics["outcome/ablation_delta_max_err"] = float(primary)

        perturb = info.get("future_perturbation_delta", float("nan"))
        if isinstance(perturb, (int, float)) and math.isfinite(perturb):
            metrics["outcome/future_perturbation_delta"] = float(perturb)
        driver_f1 = info.get("driver_f1", float("nan"))
        if isinstance(driver_f1, (int, float)) and math.isfinite(driver_f1):
            metrics["outcome/driver_f1"] = float(driver_f1)
        return metrics


def register_tsfm_pit_environment(override: bool = False) -> None:
    """Register ``tsfm_pit`` in Halo's environment registry."""
    register_environment("tsfm_pit", lambda c: TsfmPointInTimeEnv(**c), override=override)

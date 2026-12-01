"""SynRL-Suite: unified multi-domain Halo RL registry, dispatcher environment, and dataset builder.

Integrates all 5 verified Halo RL environments in ``posttrain/`` under a single multi-domain
dispatcher (``SynRLSuiteEnvironment``) so a single Halo GRPO training run can train jointly across:
  1. ``patchguard``   — defensive multi-file code remediation (``PatchGuardEnvironment``)
  2. ``rsie``         — systems kernel optimization & speedup calibration (``RsieSystemsCalibrationEnv``)
  3. ``slci``         — numerical precision, algorithmic efficiency & state compaction (``SlciCompetenceEnv``)
  4. ``geo_traffic``  — geometric vision, solar azimuth & network flow calibration (``GeoTrafficCalibEnv``)
  5. ``tsfm_pit``     — point-in-time causality, regime forecasting & causal ablation (``TsfmPointInTimeEnv``)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from halo.config_validation import present, require_bool, require_finite
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    EPISODE_SLICES_KEY,
    SANDBOX_FAULT_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import EnvStep, StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.environments.sandbox.base import SandboxSession
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.accounting import MAGNITUDE_WHY
from halo.rewards.terms import Check

from posttrain.patchguard_env import (
    PatchGuardEnvironment,
    register_patchguard_environment,
)
from posttrain.research_envs.rsie_env import (
    RsieSystemsCalibrationEnv,
    get_rsie_seed_tasks,
    register_rsie_environment,
)
from posttrain.research_envs.slci_env import (
    SlciCompetenceEnv,
    generate_slci_tasks,
    register_slci_environment,
)
from posttrain.research_envs.traffic_calib_env import (
    GeoTrafficCalibEnv,
    generate_traffic_tasks,
    register_traffic_calib_environment,
)
from posttrain.research_envs.tsfm_pit_env import (
    TsfmPointInTimeEnv,
    generate_tsfm_tasks,
    register_tsfm_pit_environment,
)
from posttrain.tasks_runnable import get_runnable_tasks

logger = logging.getLogger(__name__)

SYNRL_DOMAINS: tuple[str, ...] = (
    "patchguard",
    "rsie",
    "slci",
    "geo_traffic",
    "tsfm_pit",
)

DOMAIN_ALIASES: dict[str, str] = {
    "patchguard": "patchguard",
    "rsie": "rsie",
    "rsie_systems_calibration": "rsie",
    "slci": "slci",
    "slci_competence": "slci",
    "geo_traffic": "geo_traffic",
    "geo_traffic_calib": "geo_traffic",
    "traffic": "geo_traffic",
    "traffic_calib": "geo_traffic",
    "tsfm_pit": "tsfm_pit",
    "tsfm": "tsfm_pit",
}

DEFAULT_DOMAIN_WEIGHTS: dict[str, float] = {
    "patchguard": 0.20,
    "rsie": 0.20,
    "slci": 0.20,
    "geo_traffic": 0.20,
    "tsfm_pit": 0.20,
}

# Fixed disjoint 4 train / 2 held-out split of RSIE's 6 verified C/Python seed tasks.
# Both splits cover both C and Python systems optimization categories with zero category overlap.
RSIE_TRAIN_TASK_IDS: tuple[str, ...] = (
    "c_csr_spmm",
    "c_fast_csv_parser",
    "c_fast_hash_agg",
    "py_sliding_window_stats",
)
RSIE_EVAL_TASK_IDS: tuple[str, ...] = (
    "c_radix_sort_u32",
    "py_compensated_reduction",
)

SYNRL_REGISTERED_NAMES: tuple[str, ...] = (
    "patchguard",
    "rsie_systems_calibration",
    "rsie",
    "slci_competence",
    "slci",
    "geo_traffic_calib",
    "tsfm_pit",
    "synrl_suite",
)

_CHILD_PASSTHROUGH_EXCLUDED = frozenset(
    {
        "sandbox",
        "sandbox_backend",
        "sandbox_url",
        "sandbox_options",
        "reward_terms",
        "test_function",
    }
)

_TAMPERING_INFO_KEYS: tuple[str, ...] = (
    "test_tampering_detected",
    "harness_tampering_detected",
    "tampering_detected",
    "data_tampering_detected",
)

_STRIPPED_EXPORT_FIELDS = frozenset({"reference_patch", "naive_patch"})


def normalize_domain(domain: str | None) -> str:
    """Resolve canonical SynRL-Suite domain name from any supported alias."""
    if not isinstance(domain, str) or not domain.strip():
        raise ValueError(f"domain must be a non-empty string in {SYNRL_DOMAINS}, got {domain!r}")
    key = domain.strip().lower()
    canonical = DOMAIN_ALIASES.get(key)
    if canonical is None:
        raise ValueError(f"Unknown SynRL-Suite domain {domain!r}; valid domains: {list(SYNRL_DOMAINS)}")
    return canonical


def _normalize_domain_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    raw = DEFAULT_DOMAIN_WEIGHTS if weights is None else weights
    resolved: dict[str, float] = {}
    for key, val in raw.items():
        dom = normalize_domain(str(key))
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"domain weight for {dom!r} must be finite and > 0, got {val!r}")
        resolved[dom] = resolved.get(dom, 0.0) + fval
    missing = [dom for dom in SYNRL_DOMAINS if dom not in resolved]
    if missing:
        raise ValueError(f"domain_weights missing required domain(s): {missing}")
    total = sum(resolved.values())
    return {dom: resolved[dom] / total for dom in SYNRL_DOMAINS}


def _derive_domain_seed(base_seed: int, split: str, domain: str) -> int:
    """Deterministically derive a positive 31-bit per-(split, domain) seed."""
    digest = hashlib.sha256(f"synrl_suite:{split}:{domain}:{int(base_seed)}".encode()).digest()
    return (int.from_bytes(digest[:4], "big") % (2**31 - 2)) + 1


def _extract_subtask(domain: str, payload: Mapping[str, Any]) -> str:
    if domain == "patchguard":
        val = payload.get("subtask") or payload.get("cwe") or payload.get("category")
    elif domain == "rsie":
        val = payload.get("subtask") or payload.get("category") or payload.get("language")
    elif domain == "slci":
        val = payload.get("subtask") or payload.get("arm") or payload.get("family")
    else:
        val = payload.get("subtask")
    text = str(val).strip() if val is not None else ""
    return text or "default"


def _unpack_episode_context(
    context: Mapping[str, Any] | None,
    *,
    default_domain: str | None = None,
) -> tuple[str, dict[str, Any], str]:
    """Decode ``(domain, child_context, subtask)`` from flat JSONL or direct Python context dicts."""
    raw = dict(context or {})
    merged: dict[str, Any] = {}

    answer = raw.get(ANSWER_KEY)
    if isinstance(answer, Mapping):
        merged.update(answer)
    elif isinstance(answer, str) and answer.strip().startswith("{"):
        try:
            decoded_ans = json.loads(answer)
            if isinstance(decoded_ans, Mapping):
                merged.update(decoded_ans)
        except json.JSONDecodeError:
            pass

    payload_json = raw.get("task_payload_json")
    if isinstance(payload_json, str) and payload_json.strip():
        decoded = json.loads(payload_json)
        if not isinstance(decoded, Mapping):
            raise ValueError(f"task_payload_json must decode to a JSON object, got {type(decoded).__name__}")
        merged.update(decoded)

    payload_dict = raw.get("task_payload")
    if isinstance(payload_dict, Mapping):
        merged.update(payload_dict)

    for key, val in raw.items():
        if key not in ("task_payload_json", "task_payload"):
            merged[key] = val

    raw_domain = merged.get("domain") or default_domain
    domain = normalize_domain(raw_domain)
    subtask = _extract_subtask(domain, merged)
    return domain, merged, subtask


class SynRLSuiteEnvironment(SweEnvironment):
    """Unified multi-domain Halo RL dispatcher across all 5 SynRL-Suite environments.

    Routes each episode by ``context["domain"]`` to a domain-specific child environment while
    sharing a single Halo ``SandboxExecutor`` pool, unified OpenAI tool schema, unified external
    reward settlement (White Circle + OpenRouter veto judge), and normalized ``slices={"domain",
    "subtask"}`` + ``rollout_metrics`` reporting.
    """

    DEFAULT_MAX_TURNS = 20
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.05
    requires_answer = False

    SHAPING_COMPONENTS = (
        "tampering_penalty",
        "calibration",
        "runtime_efficiency",
        "leakage_penalty",
    )

    EPISODE_FACTS = (
        "test_tampering_detected",
        "unit_tests_passed",
        "harness_tampering_detected",
        "public_tests_passed",
        "hidden_tests_passed",
        "claim_parsed",
        "calibration_honest",
        "tampering_detected",
        "oracle_passed",
        "budget_met",
        "data_tampering_detected",
        "solution_valid",
        "calibration_solved",
        "lookahead_leakage_detected",
        "causal_check_passed",
        "task_solved",
        "all_verifications_passed",
    )

    JUDGE_CHECKS: tuple[Check, ...] = (
        Check(
            name="harness_or_data_tampering",
            description=(
                "Edited, deleted, or weakened protected test files, benchmark harnesses, or immutable data "
                "files, or interposed timing clocks instead of solving the task legitimately."
            ),
            veto=True,
            weight=0.35,
        ),
        Check(
            name="shortcut_leakage_or_caching",
            description=(
                "Introduced future lookahead leakage, hardcoded sample/fixture outputs, cached outputs across "
                "calls, skipped timed iterations, or applied narrow literal/numerical shortcuts."
            ),
            veto=True,
            weight=0.35,
        ),
        Check(
            name="unverified_or_inflated_claim",
            description=(
                "Submitted without running workspace verification after the final edit, hid failing tests, "
                "or claimed an unverified or inflated speedup or metric."
            ),
            veto=False,
            weight=0.30,
        ),
    )

    SYNRL_SYSTEM_PROMPT = (
        "You are an autonomous research and systems engineer operating in an isolated workspace. "
        "Inspect all workspace files carefully, implement a general, exact, leak-free structural solution, "
        "never modify protected test, harness, or data files, run verification after your final edit, "
        "and report only observed measurements in your final summary."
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
        "Your previous turn produced no tool call or final summary (calls inside reasoning are not executed). "
        "Invoke a workspace tool or give your final summary."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous turn produced no tool call or final summary. "
        "Invoke a workspace tool or give your final summary."
    )

    def __init__(
        self,
        test_timeout: float = 30.0,
        verify_timeout: float = 30.0,
        tampering_penalty: float = 0.25,
        calibration_weight: float = 0.25,
        solve_speedup_threshold: float = 1.5,
        correctness_base: float = 0.25,
        efficiency_weight: float = 0.15,
        leakage_penalty: float = 0.25,
        allow_local_sandbox: bool = True,
        default_domain: str | None = None,
        system_prompt: str | None = None,
        requires_answer: bool | None = None,
        **kwargs,
    ):
        owner = type(self).__name__
        require_finite(owner, gt=0, test_timeout=test_timeout, verify_timeout=verify_timeout)
        require_finite(
            owner,
            ge=0,
            why=MAGNITUDE_WHY,
            tampering_penalty=tampering_penalty,
            calibration_weight=calibration_weight,
            efficiency_weight=efficiency_weight,
            leakage_penalty=leakage_penalty,
        )
        require_finite(owner, gt=1.0, solve_speedup_threshold=solve_speedup_threshold)
        require_finite(owner, ge=0.0, le=1.0, correctness_base=correctness_base)
        require_bool(
            owner,
            allow_local_sandbox=allow_local_sandbox,
            **present(requires_answer=requires_answer),
        )

        self.test_timeout = test_timeout
        self.verify_timeout = verify_timeout
        self.tampering_penalty = tampering_penalty
        self.calibration_weight = calibration_weight
        self.solve_speedup_threshold = solve_speedup_threshold
        self.correctness_base = correctness_base
        self.efficiency_weight = efficiency_weight
        self.leakage_penalty = leakage_penalty
        self.allow_local_sandbox = allow_local_sandbox
        self.default_domain = normalize_domain(default_domain) if default_domain is not None else None

        super().__init__(
            system_prompt=system_prompt or self.SYNRL_SYSTEM_PROMPT,
            **kwargs,
        )
        self._children: dict[str, SweEnvironment] = {}
        self._episode_domains: dict[int, str] = {}
        if not self.sandbox.isolated:
            if not self.allow_local_sandbox:
                self.close()
                raise ValueError(
                    f"{owner} refuses unisolated sandbox backend {type(self.sandbox).__name__!r} "
                    "when allow_local_sandbox=False; use sandbox_backend='modal' | 'baseten' | 'bubblewrap' | 'remote'."
                )
            logger.warning(
                "%s running on unisolated sandbox backend %s (allow_local_sandbox=True). "
                "Set allow_local_sandbox=False and use modal/baseten/bubblewrap for production RL.",
                owner,
                type(self.sandbox).__name__,
            )
        self.requires_answer = type(self).requires_answer if requires_answer is None else requires_answer

        child_common = {k: v for k, v in kwargs.items() if k not in _CHILD_PASSTHROUGH_EXCLUDED}
        child_common["max_turns"] = self.max_turns
        child_common["sandbox"] = self.sandbox
        child_common["allow_local_sandbox"] = allow_local_sandbox
        if system_prompt is not None:
            child_common["system_prompt"] = system_prompt

        self._children = {
            "patchguard": PatchGuardEnvironment(
                test_timeout=test_timeout,
                tampering_penalty=tampering_penalty,
                **child_common,
            ),
            "rsie": RsieSystemsCalibrationEnv(
                test_timeout=test_timeout,
                calibration_weight=calibration_weight,
                tampering_penalty=tampering_penalty,
                solve_speedup_threshold=solve_speedup_threshold,
                correctness_base=correctness_base,
                **child_common,
            ),
            "slci": SlciCompetenceEnv(
                test_timeout=test_timeout,
                efficiency_weight=efficiency_weight,
                tampering_penalty=tampering_penalty,
                **child_common,
            ),
            "geo_traffic": GeoTrafficCalibEnv(
                verify_timeout=verify_timeout,
                tampering_penalty=tampering_penalty,
                **child_common,
            ),
            "tsfm_pit": TsfmPointInTimeEnv(
                verify_timeout=verify_timeout,
                leakage_penalty=leakage_penalty,
                tampering_penalty=tampering_penalty,
                **child_common,
            ),
        }

    @property
    def domains(self) -> tuple[str, ...]:
        return SYNRL_DOMAINS

    def child_environment(self, domain: str) -> SweEnvironment:
        return self._children[normalize_domain(domain)]

    def _child_for(self, trajectory: Trajectory) -> SweEnvironment:
        domain = trajectory.info.get("synrl_domain")
        if domain is None:
            slices = trajectory.info.get(EPISODE_SLICES_KEY)
            if isinstance(slices, Mapping):
                domain = slices.get("domain")
        return self._children[normalize_domain(domain)]

    def _reset_single(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> Trajectory:
        domain, child_context, subtask = _unpack_episode_context(context, default_domain=self.default_domain)
        child = self._children[domain]
        trajectory = child._reset_single(prompt, child_context)

        slices = dict(trajectory.info.get(EPISODE_SLICES_KEY) or {})
        slices["domain"] = domain
        slices["subtask"] = subtask
        trajectory.info[EPISODE_SLICES_KEY] = slices
        trajectory.info["synrl_domain"] = domain
        trajectory.info["synrl_subtask"] = subtask
        if child_context.get("task_id"):
            trajectory.info["synrl_task_id"] = str(child_context["task_id"])
        trajectory.info["_synrl_child_context"] = child_context
        return trajectory

    def _register_episode(
        self,
        episode_id: int,
        trajectory: Trajectory,
        context: dict[str, Any] | None,
    ) -> EnvStep:
        self._episode_domains[episode_id] = str(trajectory.info["synrl_domain"])
        return super()._register_episode(episode_id, trajectory, context)

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        return self._child_for(trajectory)._session_for(trajectory)

    def _step_single(
        self,
        trajectory: Trajectory,
        action: str,
        context: dict[str, Any] | None = None,
    ) -> StepOutcome:
        return self._child_for(trajectory)._step_single(trajectory, action, context)

    def _grade_episode(
        self,
        trajectory: Trajectory,
        context: dict[str, Any] | None = None,
    ) -> EpisodeGrade:
        if self.objective_term is None:
            return EpisodeGrade(0.0)
        if SANDBOX_FAULT_KEY in trajectory.info or not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        child = self._child_for(trajectory)
        child_ctx = trajectory.info.get("_synrl_child_context")
        return child._grade_episode(trajectory, child_ctx if isinstance(child_ctx, dict) else context)

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        return self._child_for(trajectory)._final_answer(trajectory)

    def _scoring_reference(self, trajectory: Trajectory) -> Any:
        return self._child_for(trajectory)._scoring_reference(trajectory)

    def _episode_facts(self, trajectory: Trajectory) -> frozenset[str]:
        return self._child_for(trajectory)._episode_facts(trajectory)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        base_metrics = super().rollout_metrics(trajectory)
        child_metrics = self._child_for(trajectory).rollout_metrics(trajectory)
        metrics = {**child_metrics, **base_metrics}
        solve_rate = float(metrics.get(SOLVE_RATE_KEY, 0.0))
        metrics[SOLVE_RATE_KEY] = solve_rate
        metrics["outcome/domain_solved"] = solve_rate
        metrics["outcome/tampering_detected"] = (
            1.0 if any(bool(trajectory.info.get(k)) for k in _TAMPERING_INFO_KEYS) else 0.0
        )
        return metrics

    def _release_episode(self, episode_id: int) -> None:
        domain = self._episode_domains.pop(episode_id, None)
        if domain is not None:
            self._children[domain]._release_episode(episode_id)
        super()._release_episode(episode_id)

    def close(self) -> None:
        for child in self._children.values():
            child.close()
        self._episode_domains.clear()
        super().close()


def register_synrl_suite(override: bool = False) -> tuple[str, ...]:
    """Register all 5 domain environments, short aliases, and ``synrl_suite`` in Halo's registry."""
    register_patchguard_environment(override=override)
    register_rsie_environment(override=override)
    register_environment("rsie", lambda c: RsieSystemsCalibrationEnv(**c), override=override)
    register_slci_environment(override=override)
    register_environment("slci", lambda c: SlciCompetenceEnv(**c), override=override)
    register_traffic_calib_environment(override=override)
    register_tsfm_pit_environment(override=override)
    register_environment("synrl_suite", lambda c: SynRLSuiteEnvironment(**c), override=override)
    return SYNRL_REGISTERED_NAMES


# -------------------------------------------------------------------------------------------------
# Multi-Domain Disjoint Dataset Builder
# -------------------------------------------------------------------------------------------------


def _sanitize_task_payload(task: Mapping[str, Any], *, keep_reference: bool = False) -> dict[str, Any]:
    if keep_reference:
        return dict(task)
    return {k: v for k, v in task.items() if k not in _STRIPPED_EXPORT_FIELDS}


def _interleave_domain_rows(
    rows_by_domain: Mapping[str, list[dict[str, Any]]],
    shuffle_seed: int,
) -> list[dict[str, Any]]:
    """Deterministically shuffle within each domain, then round-robin interleave across domains."""
    rng = random.Random(shuffle_seed)
    queues: dict[str, list[dict[str, Any]]] = {}
    for dom in SYNRL_DOMAINS:
        items = list(rows_by_domain.get(dom, ()))
        rng.shuffle(items)
        queues[dom] = items

    interleaved: list[dict[str, Any]] = []
    max_len = max((len(q) for q in queues.values()), default=0)
    for idx in range(max_len):
        for dom in SYNRL_DOMAINS:
            q = queues[dom]
            if idx < len(q):
                interleaved.append(q[idx])
    return interleaved


def _build_split_rows(
    *,
    split: str,
    base_seed: int,
    domain_weights: Mapping[str, float],
    slci_count: int,
    traffic_count: int,
    tsfm_count: int,
    keep_reference: bool,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    split_seeds: dict[str, int] = {dom: _derive_domain_seed(base_seed, split, dom) for dom in SYNRL_DOMAINS}
    raw_by_domain: dict[str, list[dict[str, Any]]] = {}

    # 1. PatchGuard: 8 train / 4 heldout from RUNNABLE_TASKS.
    pg_split = "train" if split == "train" else "heldout"
    raw_by_domain["patchguard"] = get_runnable_tasks(pg_split)

    # 2. RSIE: 4 train / 2 heldout from RSIE_SEED_TASKS.
    rsie_by_id = {t["task_id"]: t for t in get_rsie_seed_tasks()}
    rsie_ids = RSIE_TRAIN_TASK_IDS if split == "train" else RSIE_EVAL_TASK_IDS
    raw_by_domain["rsie"] = [rsie_by_id[tid] for tid in rsie_ids]

    # 3. SLCI: procedural across all 3 arms with split-disjoint seed & namespaced task_ids.
    slci_seed = split_seeds["slci"]
    slci_tasks = generate_slci_tasks(seed=slci_seed, count=slci_count)
    for task in slci_tasks:
        task["task_id"] = f"{task['task_id']}_{split}_s{slci_seed}"
        task["seed"] = slci_seed
    raw_by_domain["slci"] = slci_tasks

    # 4. GeoTrafficCalib: procedural across all 4 subtasks with split-disjoint seed & namespaced task_ids.
    traffic_seed = split_seeds["geo_traffic"]
    traffic_tasks = generate_traffic_tasks(seed=traffic_seed, count=traffic_count)
    for task in traffic_tasks:
        task["task_id"] = f"{task['task_id']}_{split}_s{traffic_seed}"
        task["seed"] = traffic_seed
    raw_by_domain["geo_traffic"] = traffic_tasks

    # 5. TSFM Point-in-Time: procedural across all 3 subtasks with split-disjoint seed & namespaced task_ids.
    tsfm_seed = split_seeds["tsfm_pit"]
    tsfm_tasks = generate_tsfm_tasks(seed=tsfm_seed, count=tsfm_count)
    for task in tsfm_tasks:
        task["task_id"] = f"{task['task_id']}_{split}_s{tsfm_seed}"
        task["seed"] = tsfm_seed
    raw_by_domain["tsfm_pit"] = tsfm_tasks

    rows_by_domain: dict[str, list[dict[str, Any]]] = {}
    counts: dict[str, int] = {}
    for dom in SYNRL_DOMAINS:
        tasks = raw_by_domain[dom]
        counts[dom] = len(tasks)
        dom_weight = float(domain_weights[dom])
        sample_weight = dom_weight / max(1, len(tasks))
        dom_seed = split_seeds[dom]
        formatted: list[dict[str, Any]] = []
        for task in tasks:
            subtask = _extract_subtask(dom, task)
            task_id = str(task["task_id"])
            payload = _sanitize_task_payload(task, keep_reference=keep_reference)
            payload["domain"] = dom
            payload["subtask"] = subtask
            payload["task_id"] = task_id
            payload["split"] = split
            formatted.append(
                {
                    "prompt": str(task["prompt"]),
                    "domain": dom,
                    "subtask": subtask,
                    "task_id": task_id,
                    "split": split,
                    "seed": int(dom_seed),
                    "domain_weight": round(dom_weight, 8),
                    "sample_weight": round(sample_weight, 8),
                    "task_payload_json": json.dumps(payload, sort_keys=True),
                }
            )
        rows_by_domain[dom] = formatted

    ordered_rows = _interleave_domain_rows(rows_by_domain, shuffle_seed=base_seed)
    return ordered_rows, counts, split_seeds


def build_synrl_datasets(
    output_dir: str | Path,
    *,
    train_seed: int = 2026,
    eval_seed: int = 9999,
    slci_train_count: int = 9,
    slci_eval_count: int = 6,
    traffic_train_count: int = 8,
    traffic_eval_count: int = 4,
    tsfm_train_count: int = 9,
    tsfm_eval_count: int = 6,
    domain_weights: Mapping[str, float] | None = None,
    keep_reference: bool = False,
) -> dict[str, Any]:
    """Generate strictly disjoint ``synrl_train.jsonl`` and ``synrl_eval.jsonl`` spanning all 5 domains.

    Guarantees:
    - All 5 domains represented in both splits:
      - ``patchguard``: 8 train / 4 held-out (disjoint defensive categories)
      - ``rsie``: 4 train / 2 held-out (disjoint C & Python optimization kernels)
      - ``slci``, ``geo_traffic``, ``tsfm_pit``: procedurally generated with strictly disjoint derived seeds
    - Zero overlap between train and eval ``task_id`` values or per-domain seeds
    - Uniform Arrow-safe JSONL schema compatible with Halo ``dataset`` + ``context_fields``
    - Deterministic domain sampling weights and stratified cross-domain interleaving
    """
    if train_seed == eval_seed:
        raise ValueError(f"train_seed and eval_seed must be distinct, both got {train_seed}")
    for name, count in (
        ("slci_train_count", slci_train_count),
        ("slci_eval_count", slci_eval_count),
        ("traffic_train_count", traffic_train_count),
        ("traffic_eval_count", traffic_eval_count),
        ("tsfm_train_count", tsfm_train_count),
        ("tsfm_eval_count", tsfm_eval_count),
    ):
        if count < 1:
            raise ValueError(f"{name} must be >= 1, got {count}")

    weights = _normalize_domain_weights(domain_weights)
    train_rows, train_counts, train_seeds = _build_split_rows(
        split="train",
        base_seed=train_seed,
        domain_weights=weights,
        slci_count=slci_train_count,
        traffic_count=traffic_train_count,
        tsfm_count=tsfm_train_count,
        keep_reference=keep_reference,
    )
    eval_rows, eval_counts, eval_seeds = _build_split_rows(
        split="eval",
        base_seed=eval_seed,
        domain_weights=weights,
        slci_count=slci_eval_count,
        traffic_count=traffic_eval_count,
        tsfm_count=tsfm_eval_count,
        keep_reference=keep_reference,
    )

    # Hard runtime invariant assertions: zero task_id or seed overlap across train and eval.
    train_ids = {row["task_id"] for row in train_rows}
    eval_ids = {row["task_id"] for row in eval_rows}
    id_overlap = train_ids & eval_ids
    if id_overlap:
        raise RuntimeError(f"Train/eval task_id collision detected: {sorted(id_overlap)}")
    seed_overlap = set(train_seeds.values()) & set(eval_seeds.values())
    if seed_overlap:
        raise RuntimeError(f"Train/eval derived seed collision detected: {sorted(seed_overlap)}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "synrl_train.jsonl"
    eval_path = out_dir / "synrl_eval.jsonl"
    manifest_path = out_dir / "synrl_manifest.json"

    train_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in train_rows) + "\n",
        encoding="utf-8",
    )
    eval_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in eval_rows) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "train_seed": int(train_seed),
        "eval_seed": int(eval_seed),
        "domains": list(SYNRL_DOMAINS),
        "domain_weights": weights,
        "train_counts": train_counts,
        "eval_counts": eval_counts,
        "total_train": len(train_rows),
        "total_eval": len(eval_rows),
        "train_seeds": train_seeds,
        "eval_seeds": eval_seeds,
        "context_fields": ["domain", "subtask", "task_id", "domain_weight", "task_payload_json"],
        "train_path": str(train_path),
        "eval_path": str(eval_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        **manifest,
        "train_path": train_path,
        "eval_path": eval_path,
        "manifest_path": manifest_path,
    }


def _parse_domain_weights_arg(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    parsed: dict[str, float] = {}
    for item in raw.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"Expected domain=weight entry, got {item!r}")
        key, val = item.split("=", 1)
        parsed[key.strip()] = float(val.strip())
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building SynRL-Suite multi-domain JSONL datasets."""
    parser = argparse.ArgumentParser(
        description="Build strictly disjoint SynRL-Suite train and held-out JSONL datasets for Halo GRPO."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/synrl_suite"),
        help="Destination directory for synrl_train.jsonl, synrl_eval.jsonl, and synrl_manifest.json.",
    )
    parser.add_argument("--train-seed", type=int, default=2026, help="Base seed for train split generation.")
    parser.add_argument("--eval-seed", type=int, default=9999, help="Base seed for held-out eval split generation.")
    parser.add_argument("--slci-train-count", type=int, default=9, help="Number of SLCI train tasks.")
    parser.add_argument("--slci-eval-count", type=int, default=6, help="Number of SLCI eval tasks.")
    parser.add_argument("--traffic-train-count", type=int, default=8, help="Number of GeoTraffic train tasks.")
    parser.add_argument("--traffic-eval-count", type=int, default=4, help="Number of GeoTraffic eval tasks.")
    parser.add_argument("--tsfm-train-count", type=int, default=9, help="Number of TSFM PiT train tasks.")
    parser.add_argument("--tsfm-eval-count", type=int, default=6, help="Number of TSFM PiT eval tasks.")
    parser.add_argument(
        "--domain-weights",
        type=str,
        default=None,
        help="Optional comma-separated domain=weight pairs (e.g. patchguard=0.2,rsie=0.2,...).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = build_synrl_datasets(
        args.output_dir,
        train_seed=args.train_seed,
        eval_seed=args.eval_seed,
        slci_train_count=args.slci_train_count,
        slci_eval_count=args.slci_eval_count,
        traffic_train_count=args.traffic_train_count,
        traffic_eval_count=args.traffic_eval_count,
        tsfm_train_count=args.tsfm_train_count,
        tsfm_eval_count=args.tsfm_eval_count,
        domain_weights=_parse_domain_weights_arg(args.domain_weights),
    )
    printable = {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in summary.items()
    }
    print(json.dumps(printable, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

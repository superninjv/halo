# SPDX-License-Identifier: FSL-1.1-ALv2
"""Thin Halo GRPO EnvironmentBase adapter for external SynRL / Synoros task stores.

Keeps Halo's repo 100% task-free: tasks and graders live strictly outside the repo
under ``tasks_dir`` (or ``SYNRL_TASKS_DIR``). Calling ``register_synhalo_rlvr_environments()``
registers ``synhalo_public_rlvr`` on ``halo.environments.registry`` without touching
``halo/`` import layering.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    CONTEXT_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.registry import register_environment
from halo.environments.sandbox.results import SandboxInfraError


def _resolve_tasks_dir(tasks_dir: str | Path | None = None) -> Path:
    raw = str(tasks_dir or os.environ.get("SYNRL_TASKS_DIR") or "").strip()
    if not raw:
        raise ValueError(
            "External tasks directory is required: pass environment_kwargs.tasks_dir or set SYNRL_TASKS_DIR."
        )
    p = Path(raw).expanduser().resolve()
    if not (p / "loader.py").is_file():
        raise FileNotFoundError(f"Expected external tasks loader.py under {p}")
    return p


_LOADER_CACHE: dict[str, Any] = {}


def _load_external_loader(tasks_dir: Path) -> Any:
    key = str(tasks_dir)
    cached = _LOADER_CACHE.get(key)
    if cached is not None:
        return cached
    if key not in sys.path:
        sys.path.insert(0, key)
    spec = importlib.util.spec_from_file_location("synoros_tasks_loader", tasks_dir / "loader.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {tasks_dir / 'loader.py'}")
    ext_loader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ext_loader
    spec.loader.exec_module(ext_loader)
    _LOADER_CACHE[key] = ext_loader
    return ext_loader


def register_synhalo_rlvr_environments(*, override: bool = False) -> list[str]:
    """Register thin Halo ``EnvironmentBase`` wrappers onto ``halo.environments.registry``."""

    class _ExternalSynRLPublicEnv(EnvironmentBase):
        """Native Halo EnvironmentBase adapter backed by an external ``SYNRL_TASKS_DIR`` loader.

        Each dataset row's reset ``context`` carries the canonical manifest fields
        (``id``, ``domain``, ``split``, ``problem_id``, ``seed``, ``prompt``, ``grader``, ``meta``).
        """

        DEFAULT_MAX_TURNS = 1
        LENGTH_CUTOFF_NUDGE = "Submit the complete answer."

        def __init__(
            self,
            *,
            tasks_dir: str | None = None,
            domain_filter: str | None = None,
            **kwargs: Any,
        ) -> None:
            self.tasks_dir_arg = tasks_dir
            self.domain_filter = domain_filter
            self._resolved_tasks_dir: Path | None = None
            super().__init__(**kwargs)

        def _get_tasks_dir(self) -> Path:
            if self._resolved_tasks_dir is None:
                self._resolved_tasks_dir = _resolve_tasks_dir(self.tasks_dir_arg)
            return self._resolved_tasks_dir

        def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
            return self._init_trajectory(prompt, context=context)

        def _step_single(
            self,
            trajectory: Trajectory,
            action: str,
            context: dict[str, Any] | None = None,
        ) -> StepOutcome:
            turn = trajectory.last_assistant_message()
            if turn.truncated:
                trajectory.info[COMPLETED_KEY] = False
                if (context or {}).get("finish_reason") == "length":
                    return self._recover_length_cutoff(
                        trajectory, in_tool_call=bool(turn.cut_tool_calls), last_turn=True
                    )
                return trajectory, 0.0, True, True, {"unrecovered_turn": True}
            trajectory.info[COMPLETED_KEY] = True
            return trajectory, 0.0, True, False, {}

        def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
            ctx = (context or {}) | (trajectory.info.get(CONTEXT_KEY) or {})
            domain = str(ctx.get("domain") or self.domain_filter or "")
            if self.domain_filter and domain and domain != self.domain_filter:
                trajectory.info["rlvr_passed"] = False
                trajectory.info["rlvr_diagnostics"] = f"domain_mismatch:{domain}!={self.domain_filter}"
                return EpisodeGrade(objective=0.0)

            turn = next((m for m in reversed(trajectory.messages) if m.role == "assistant"), None)
            if trajectory.truncated:
                why = "length_cutoff" if trajectory.info.get("length_cutoff") else "engine_abort"
                trajectory.info["rlvr_passed"] = False
                trajectory.info["rlvr_diagnostics"] = why
                return EpisodeGrade(objective=0.0)

            submission = ""
            if turn is not None and not turn.untrainable and not turn.tool_calls:
                submission = str(turn.content or "")
            if not submission.strip():
                trajectory.info["rlvr_passed"] = False
                trajectory.info["rlvr_diagnostics"] = "empty_submission"
                return EpisodeGrade(objective=0.0)

            tdir = self._get_tasks_dir()
            ext_loader = _load_external_loader(tdir)
            try:
                res = ext_loader.grade_row(ctx, submission, tasks_dir=tdir)
            except SandboxInfraError as exc:
                trajectory.info[COMPLETED_KEY] = False
                trajectory.info[SANDBOX_FAULT_KEY] = SANDBOX_FAULT_INFRA
                trajectory.info["rlvr_diagnostics"] = str(exc)
                return self._invalid_grade(trajectory, str(exc))

            if res.get("infra_error"):
                why = str(res.get("diagnostics") or "sandbox_infra_error")
                trajectory.info[COMPLETED_KEY] = False
                trajectory.info[SANDBOX_FAULT_KEY] = SANDBOX_FAULT_INFRA
                trajectory.info["rlvr_diagnostics"] = why
                return self._invalid_grade(trajectory, why)

            passed = bool(res.get("passed", False))
            reward = float(res.get("reward", 1.0 if passed else 0.0))
            trajectory.info["rlvr_passed"] = passed
            trajectory.info["rlvr_diagnostics"] = str(res.get("diagnostics") or "")
            trajectory.info["rlvr_metrics"] = dict(res.get("metrics") or {})
            return EpisodeGrade(objective=reward)

    registered: list[str] = []
    register_environment("synhalo_public_rlvr", lambda c: _ExternalSynRLPublicEnv(**c), override=override)
    registered.append("synhalo_public_rlvr")
    return registered

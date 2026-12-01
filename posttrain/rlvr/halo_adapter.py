"""Thin Halo GRPO EnvironmentBase adapter & unified registry wiring for all synHalo1 RLVR environments.

Lives in ``posttrain/rlvr/`` (NOT inside ``halo/``) so ``tests/cpu/conventions/test_import_layering.py``
stays 100% untouched and ``transformerTesting`` can import every verifier standalone without Ray/vLLM.
Call ``register_synhalo_rlvr_environments()`` from any Halo GRPO training entrypoint to expose all six
public/corpus-parameterized RLVR families via ``halo.environments.registry.build_environment()``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import algos_catalog_dp_sys as _algos_dp_sys  # noqa: F401  # registers 25 DP/math/systems families
from . import algos_catalog_graphs_ds as _algos_graphs_ds  # noqa: F401  # registers 25 graph/DS/string families
from .algos_multilang import ALGO_CATALOG, MultiLangAlgoBenchEnv
from .chess_engine_rsie import ChessEngineRSIEEnv
from .common import ControlReport, GradeOutcome
from .ds_curriculum_track import BalancedBSTEnv, BalancedTreeVariantsEnv, LazyWordLadderGraphEnv
from .games_puzzles import Connect4ArenaEnv, OthelloArenaEnv
from .iit_connectome import FlyConnectomeEnv, IITPhiEnv, IITSubmission, make_canonical_iit_networks
from .lean_audit import LeanLemmaTask, LeanModeAEnv, LeanModeBAuditEnv
from .learned_optim import LearnedOptimizerEnv
from .ml_meta_rlvr import LoopCountEnv, MLGradCheckEnv, RLInsideRLEnv, TeachStudentEnv, WeightEditEnv
from .prose_writing import ProseWritingEnv
from .public_coding_bench import PublicCompetitiveCodingEnv
from .public_repo_swe import PublicRepoSWEEnv
from .rsie_self_card import run_rsie_self_planted_controls
from .slci_public import PublicNumericForwardEnv, SyntheticTrafficCalibEnv, generate_public_numeric_item, generate_synthetic_traffic_scene
from .ttt_muon_memory import TTTMuonMemoryEnv

_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_code_block(text: str) -> str:
    """Extract the last fenced code block from an assistant response (ignoring <think> scratchpads)."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    blocks = _CODE_FENCE_RE.findall(cleaned)
    return blocks[-1].strip() if blocks else cleaned


def run_all_planted_control_tracers(*, include_all_5_langs: bool = False) -> list[ControlReport]:
    """Run end-to-end planted-control tracers across every RLVR environment family."""
    reports: list[ControlReport] = []
    algo_env = MultiLangAlgoBenchEnv(bench_repeats=2, bench_scale=0.08)
    langs = ("c", "cpp", "python", "rust", "go") if include_all_5_langs else ("c", "python")
    for lang in langs:
        reports.append(algo_env.run_planted_controls(problem_id="sort_u64", language=lang))

    reports.append(run_rsie_self_planted_controls())
    reports.append(WeightEditEnv(mode="surgical_repair").run_planted_controls())
    reports.append(TeachStudentEnv(modulus=16, steps=180, seed=20261127).run_planted_controls())
    reports.append(RLInsideRLEnv(eval_seeds=(101, 202, 303), train_episodes=140).run_planted_controls())
    reports.append(LoopCountEnv(n_samples=64, n_nodes=8, seed=20261127).run_planted_controls())
    reports.append(MLGradCheckEnv().run_planted_controls())
    reports.append(LearnedOptimizerEnv().run_planted_controls())
    reports.append(TTTMuonMemoryEnv().run_planted_controls())

    nets = make_canonical_iit_networks()
    reports.append(IITPhiEnv(nets["integrated_triad"]).run_planted_controls())
    reports.append(FlyConnectomeEnv().run_planted_controls())
    reports.append(ProseWritingEnv.build_smoke_env().run_planted_controls())
    reports.append(LeanModeAEnv().run_planted_controls())
    reports.append(LeanModeBAuditEnv.build_canonical_audit_cases().run_planted_controls())
    reports.append(PublicNumericForwardEnv().run_planted_controls())
    reports.append(SyntheticTrafficCalibEnv(generate_synthetic_traffic_scene(20261127)).run_planted_controls())
    reports.append(Connect4ArenaEnv().run_planted_controls("python"))
    reports.append(OthelloArenaEnv().run_planted_controls("python"))
    reports.append(ChessEngineRSIEEnv(move_timeout_s=2.0, max_game_plies=36).run_planted_controls("python"))
    reports.append(PublicCompetitiveCodingEnv().run_planted_controls())
    reports.append(PublicRepoSWEEnv().run_planted_controls())
    reports.append(BalancedBSTEnv().run_planted_controls())
    reports.append(BalancedTreeVariantsEnv().run_planted_controls())
    reports.append(LazyWordLadderGraphEnv().run_planted_controls())
    return reports


def register_synhalo_rlvr_environments(*, override: bool = False) -> list[str]:
    """Register thin Halo ``EnvironmentBase`` wrappers onto ``halo.environments.registry``."""
    from halo.environments.environment_base import EnvironmentBase
    from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import StepOutcome, Trajectory
    from halo.environments.registry import register_environment

    class _SingleTurnRLVREnv(EnvironmentBase):
        """Generic single-turn or multi-turn wrapper bridging any synHalo1 RLVR grader into Halo GRPO."""

        DEFAULT_MAX_TURNS = 1

        def __init__(self, *, domain: str, bench_scale: float = 1.0, **kwargs: Any) -> None:
            self.domain = domain
            self.bench_scale = bench_scale
            self._algo_env = MultiLangAlgoBenchEnv(bench_scale=bench_scale) if domain == "algos_multilang" else None
            self._c4_env = Connect4ArenaEnv() if domain == "connect4_arena" else None
            self._oth_env = OthelloArenaEnv() if domain == "othello_arena" else None
            self._chess_env = ChessEngineRSIEEnv() if domain == "chess_engine_rsie" else None
            self._lean_env = LeanModeAEnv() if domain == "lean_mode_a" else None
            self._numeric_env = PublicNumericForwardEnv() if domain == "public_numeric" else None
            super().__init__(**kwargs)

        def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
            return self._init_trajectory(prompt, context=context)

        def _step_single(
            self,
            trajectory: Trajectory,
            action: str,
            context: dict[str, Any] | None = None,
        ) -> StepOutcome:
            # EnvironmentBase._begin_step already recorded the assistant message on ``trajectory``.
            trajectory.info[COMPLETED_KEY] = True
            return trajectory, 0.0, True, False, {}

        def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
            ctx = context or trajectory.info.get(CONTEXT_KEY) or {}
            reply = next((m.content for m in reversed(trajectory.messages) if m.role == "assistant"), "")
            outcome = self._dispatch_grade(reply, ctx)
            trajectory.info["rlvr_passed"] = outcome.passed
            trajectory.info["rlvr_tamper"] = outcome.tamper_detected
            trajectory.info["rlvr_diagnostics"] = outcome.diagnostics
            trajectory.info["rlvr_metrics"] = outcome.metrics
            return EpisodeGrade(objective=max(0.0, min(1.0, float(outcome.reward))))

        def _dispatch_grade(self, reply: str, ctx: dict[str, Any]) -> GradeOutcome:
            if self.domain == "algos_multilang":
                assert self._algo_env is not None
                task = self._algo_env.make_task(
                    ctx.get("problem_id", "sort_u64"),
                    ctx.get("language", "c"),
                    seed=int(ctx.get("seed", 20261127)),
                    mode=str(ctx.get("mode", "from_scratch")),
                )
                return self._algo_env.grade(task, extract_code_block(reply))
            if self.domain == "connect4_arena":
                assert self._c4_env is not None
                task = self._c4_env.make_task(ctx.get("language", "python"), seed=int(ctx.get("seed", 20261127)))
                return self._c4_env.grade(task, extract_code_block(reply))
            if self.domain == "othello_arena":
                assert self._oth_env is not None
                task = self._oth_env.make_task(ctx.get("language", "python"), seed=int(ctx.get("seed", 20261127)))
                return self._oth_env.grade(task, extract_code_block(reply))
            if self.domain == "chess_engine_rsie":
                assert self._chess_env is not None
                task = self._chess_env.make_task(ctx.get("language", "python"), seed=int(ctx.get("seed", 20261127)))
                return self._chess_env.grade(task, extract_code_block(reply))
            if self.domain == "lean_mode_a":
                assert self._lean_env is not None
                task = LeanLemmaTask(
                    task_id=str(ctx["task_id"]),
                    theorem_name=str(ctx["theorem_name"]),
                    statement_header=str(ctx.get("statement_header", "")),
                    target_signature=str(ctx["target_signature"]),
                )
                return self._lean_env.grade(task, extract_code_block(reply))
            if self.domain == "public_numeric":
                assert self._numeric_env is not None
                item = generate_public_numeric_item(str(ctx.get("family", "causal_sdpa")), seed=int(ctx.get("seed", 20261127)))
                try:
                    parsed = json.loads(extract_code_block(reply))
                    vec = [float(x) for x in parsed]
                except Exception as exc:
                    return GradeOutcome(task_id=item.item_id, passed=False, reward=0.0, diagnostics=f"json parse error: {exc}")
                return self._numeric_env.grade(item, vec, tool_calls_used=0)
            if self.domain == "iit_phi":
                nets = make_canonical_iit_networks()
                env = IITPhiEnv(nets[str(ctx.get("network", "integrated_triad"))])
                try:
                    parsed = json.loads(extract_code_block(reply))
                    sub = IITSubmission(phi=float(parsed["phi"]), mip=(tuple(parsed["mip"][0]), tuple(parsed["mip"][1])))
                except Exception as exc:
                    return GradeOutcome(task_id="iit_phi", passed=False, reward=0.0, diagnostics=f"json parse error: {exc}")
                return env.grade(sub)
            return GradeOutcome(task_id=self.domain, passed=False, reward=0.0, diagnostics=f"unsupported domain {self.domain}")

    names = [
        ("synhalo_algos", "algos_multilang"),
        ("synhalo_connect4", "connect4_arena"),
        ("synhalo_othello", "othello_arena"),
        ("synhalo_chess_rsie", "chess_engine_rsie"),
        ("synhalo_lean_mode_a", "lean_mode_a"),
        ("synhalo_public_numeric", "public_numeric"),
        ("synhalo_iit_phi", "iit_phi"),
    ]
    for env_name, dom in names:
        register_environment(env_name, lambda c, d=dom: _SingleTurnRLVREnv(domain=d, **c), override=override)
    return [n for n, _ in names]


__all__ = [
    "ALGO_CATALOG",
    "extract_code_block",
    "register_synhalo_rlvr_environments",
    "run_all_planted_control_tracers",
]

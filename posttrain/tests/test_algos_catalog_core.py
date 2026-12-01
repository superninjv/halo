"""End-to-end sandboxed verification of all 50 additional Core DS/Algorithms/Math/Geometry/Systems families."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_catalog_dp_sys import CORE_DP_SYS_CATALOG
from posttrain.rlvr.algos_catalog_graphs_ds import CORE_GRAPHS_DS_CATALOG
from posttrain.rlvr.algos_multilang import ALGO_CATALOG, MultiLangAlgoBenchEnv
from posttrain.rlvr.games_puzzles import GAME_PUZZLE_CATALOG

ALL_50_CORE = tuple(CORE_GRAPHS_DS_CATALOG.keys()) + tuple(CORE_DP_SYS_CATALOG.keys())


def test_total_catalog_exceeds_65_verified_families() -> None:
    assert len(CORE_GRAPHS_DS_CATALOG) == 25
    assert len(CORE_DP_SYS_CATALOG) == 25
    assert len(GAME_PUZZLE_CATALOG) == 8
    assert len(ALGO_CATALOG) >= 66, f"Expected >= 66 families (8 + 8 + 50 + optional curriculum), got {len(ALGO_CATALOG)}"


@pytest.mark.parametrize("problem_id", ALL_50_CORE)
def test_every_core_family_verifies_reference_and_rejects_wrong_in_bwrap(problem_id: str) -> None:
    env = MultiLangAlgoBenchEnv(bench_repeats=1, bench_scale=0.25, bench_inner_runs=1, auto_batch_min_s=0.0)
    task = env.make_task(problem_id, "python", seed=20261127)
    assert "Sample Input:" in task.prompt and "Sample Output:" in task.prompt
    assert "/home/" not in task.prompt

    ref_code = ALGO_CATALOG[problem_id].references["python"]
    good = env.grade(task, ref_code)
    assert good.passed, f"{problem_id} reference failed: {good.diagnostics} | {good.metrics}"
    assert good.reward >= 0.80, good

    bad = env.grade(task, "print('WRONG_ANSWER_999')\n")
    assert not bad.passed and bad.reward == 0.0, bad

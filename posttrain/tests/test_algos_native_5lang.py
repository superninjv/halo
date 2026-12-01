"""Verify all 6 upgraded Easy/Medium problems compile & pass across all 5 languages (C, C++, Rust, Go, Python)."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_multilang import SUPPORTED_LANGUAGES, MultiLangAlgoBenchEnv, load_full_algo_catalog
from posttrain.rlvr.algos_native_5lang import NATIVE_5LANG_UPGRADES


@pytest.mark.parametrize("problem_id", sorted(NATIVE_5LANG_UPGRADES))
@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_native_5lang_upgrade_passes_in_bwrap_all5(problem_id: str, language: str) -> None:
    cat = load_full_algo_catalog()
    prob = cat[problem_id]
    assert language in prob.references
    env = MultiLangAlgoBenchEnv(bench_repeats=1, bench_scale=0.15, bench_inner_runs=2, multi_compiler=True)
    task = env.make_task(problem_id, language, seed=20261127)
    res = env.grade(task, prob.references[language])
    assert res.passed, f"{problem_id}/{language} failed: {res.diagnostics} | {res.metrics}"
    assert res.metrics["speed_baseline_kind"] == "same_language"
    assert res.reward >= 0.85, res
    if language in ("c", "cpp"):
        assert len(res.metrics["compiler_timings"]) >= 2, res.metrics

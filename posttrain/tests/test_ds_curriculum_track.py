"""End-to-end sandboxed verification of Jack's 4-Stage Progressive Data Structures & Lazy Graph Curriculum."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_multilang import ALGO_CATALOG, MultiLangAlgoBenchEnv
from posttrain.rlvr.ds_curriculum_track import (
    BalancedBSTEnv,
    BalancedTreeVariantsEnv,
    CURRICULUM_ALGO_CATALOG,
    LazyWordLadderGraphEnv,
    REFERENCE_AVL_TREE_PY,
    REFERENCE_LAZY_LADDER_PY,
    REFERENCE_REDBLACK_TREE_PY,
    REFERENCE_TWO_THREE_TREE_PY,
    load_scowl_words,
)


def test_scowl35_dictionaries_and_copyright_present() -> None:
    assert len(load_scowl_words(3)) == 480
    assert len(load_scowl_words(4)) == 1878
    assert len(load_scowl_words(5)) == 3462
    lic = REPO_ROOT / "posttrain" / "rlvr" / "data" / "scowl35" / "SCOWL-Copyright.txt"
    assert lic.is_file() and "Kevin Atkinson" in lic.read_text(encoding="utf-8")


@pytest.mark.parametrize("problem_id", tuple(CURRICULUM_ALGO_CATALOG.keys()))
def test_stage1_and_stage4_curriculum_problems_in_bwrap(problem_id: str) -> None:
    env = MultiLangAlgoBenchEnv(bench_repeats=2, bench_scale=0.5, bench_inner_runs=1)
    task = env.make_task(problem_id, "python", seed=20261127)
    assert "Sample Input:" in task.prompt and "Sample Output:" in task.prompt
    good = env.grade(task, ALGO_CATALOG[problem_id].references["python"])
    assert good.passed, f"{problem_id} failed: {good.diagnostics} | {good.metrics}"
    assert good.reward >= 0.85, good

    bad = env.grade(task, "print('NO_PATH')\n")
    assert not bad.passed and bad.reward == 0.0, bad


def test_stage2_balanced_bst_structural_planted_controls() -> None:
    rep = BalancedBSTEnv().run_planted_controls()
    assert rep.all_passed, f"Stage 2 BST controls failed: {rep.results}"


def test_stage2b_self_balancing_tree_permutations_avl_rb_23() -> None:
    """Same grader verifies AVL, Red-Black, and 2-3 trees on sorted SCOWL-35 inserts and rejects unbalanced BST."""
    rep = BalancedTreeVariantsEnv().run_planted_controls()
    assert rep.all_passed, f"Stage 2B tree variant controls failed: {rep.results}"


def test_stage3_lazy_word_ladder_graph_all_fake_sub_controls_and_tree_swaps() -> None:
    """Verifies reference + all 6 real subtle failure modes AND proves swapping AVL/RB/2-3 directly into WordGraph works!"""
    env = LazyWordLadderGraphEnv()
    rep = env.run_planted_controls()
    assert rep.all_passed, f"Stage 3 Lazy Word Ladder controls failed: {rep.results}"

    # Composing AVL, Red-Black, and 2-3 Tree directly underneath Stage 3 Lazy WordGraph + BFS for free!
    ladder_tail = REFERENCE_LAZY_LADDER_PY.split("from collections import deque", 1)[1]
    task = env.make_task()
    for name, tree_src in (
        ("avl", REFERENCE_AVL_TREE_PY),
        ("red_black", REFERENCE_REDBLACK_TREE_PY),
        ("two_three", REFERENCE_TWO_THREE_TREE_PY),
    ):
        composed = tree_src + "\n\nfrom collections import deque" + ladder_tail
        res = env.grade(task, composed)
        assert res.passed and res.reward >= 0.95, f"Composed {name} + WordGraph failed: {res}"

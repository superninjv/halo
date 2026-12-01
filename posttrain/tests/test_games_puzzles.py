"""End-to-end sandboxed verification of all 10 Game & Puzzle Solvers + Adversarial Arenas."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_multilang import ALGO_CATALOG, MultiLangAlgoBenchEnv
from posttrain.rlvr.games_puzzles import Connect4ArenaEnv, GAME_PUZZLE_CATALOG, OthelloArenaEnv

PUZZLE_IDS = tuple(GAME_PUZZLE_CATALOG.keys())


@pytest.mark.parametrize("problem_id", PUZZLE_IDS)
def test_all_8_game_puzzle_solvers_reference_and_planted_cheats_in_bwrap(problem_id: str) -> None:
    """Every puzzle solver must pass its reference with high reward and reject wrong/corrupted outputs."""
    env = MultiLangAlgoBenchEnv(bench_repeats=2, bench_scale=0.5, bench_inner_runs=1)
    task = env.make_task(problem_id, "python", seed=20261127)
    assert "Sample Input:" in task.prompt and "Sample Output:" in task.prompt
    assert "/home/" not in task.prompt

    ref_code = ALGO_CATALOG[problem_id].references["python"]
    good = env.grade(task, ref_code)
    assert good.passed, f"{problem_id} reference failed: {good.diagnostics} | {good.metrics}"
    assert good.reward >= 0.80, good

    wrong = env.grade(task, "print('WRONG_OUTPUT_12345')\n")
    assert not wrong.passed and wrong.reward == 0.0, wrong


def test_property_verifiers_accept_alternative_valid_solutions() -> None:
    """Property verifiers must accept distinct valid solutions (e.g. mirrored N-Queens, alternate Nim moves)."""
    nq_prob = ALGO_CATALOG["n_queens_exact"]
    assert nq_prob.verify is not None
    # Two distinct valid 4-queens solutions: [1, 3, 0, 2] and mirror [2, 0, 3, 1].
    ok1, _, _ = nq_prob.verify("4\n", "1 3 0 2", "1 3 0 2")
    ok2, _, _ = nq_prob.verify("4\n", "2 0 3 1", "1 3 0 2")
    bad, _, _ = nq_prob.verify("4\n", "0 1 2 3", "1 3 0 2")
    assert ok1 and ok2 and not bad

    # Sudoku property verifier catches clue overwrite even if board is a valid Sudoku.
    sud_prob = ALGO_CATALOG["sudoku_dlx"]
    assert sud_prob.verify is not None
    sample_in = sud_prob.generate(__import__("random").Random(7), 1, "standard")
    solved = sud_prob.oracle(sample_in)
    ok_s, _, _ = sud_prob.verify(sample_in, solved, solved)
    # Swap digits 1 <-> 2 globally: still a valid Sudoku, but overwrites given clues -> MUST FAIL!
    swapped = solved.replace("1", "X").replace("2", "1").replace("X", "2")
    bad_s, _, diag = sud_prob.verify(sample_in, swapped, solved)
    assert ok_s and not bad_s and "clue" in diag


def test_connect4_and_othello_adversarial_arenas_planted_controls() -> None:
    c4_rep = Connect4ArenaEnv().run_planted_controls("python")
    assert c4_rep.all_passed, f"Connect-4 controls failed: {c4_rep.results}"

    oth_rep = OthelloArenaEnv().run_planted_controls("python")
    assert oth_rep.all_passed, f"Othello controls failed: {oth_rep.results}"


def test_c_candidate_grades_cleanly_on_python_reference_puzzle() -> None:
    """Verify compiled C solutions grade cleanly on single-oracle property-verified puzzle problems."""
    c_n_queens = r"""
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) return 1;
    int *seq = (int *)malloc((size_t)n * sizeof(int));
    int pos = 0;
    int rem = n % 6;
    if (rem == 2) {
        for (int x = 2; x <= n; x += 2) seq[pos++] = x - 1;
        seq[pos++] = 2; seq[pos++] = 0;
        for (int x = 7; x <= n; x += 2) seq[pos++] = x - 1;
        seq[pos++] = 4;
    } else if (rem == 3) {
        for (int x = 4; x <= n; x += 2) seq[pos++] = x - 1;
        seq[pos++] = 1;
        for (int x = 5; x <= n; x += 2) seq[pos++] = x - 1;
        seq[pos++] = 0; seq[pos++] = 2;
    } else {
        for (int x = 2; x <= n; x += 2) seq[pos++] = x - 1;
        for (int x = 1; x <= n; x += 2) seq[pos++] = x - 1;
    }
    for (int i = 0; i < n; i++) printf("%s%d", i ? " " : "", seq[i]);
    putchar('\n');
    free(seq);
    return 0;
}
""".strip()
    env = MultiLangAlgoBenchEnv(bench_repeats=2, bench_scale=0.5, bench_inner_runs=1)
    task = env.make_task("n_queens_exact", "c", seed=20261127)
    res = env.grade(task, c_n_queens)
    assert res.passed, res
    assert res.reward >= 0.90 and res.metrics["ref_language"] == "python", res

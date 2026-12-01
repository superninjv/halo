"""End-to-end sandboxed verification of Public Competitive Coding (21K+) & Multi-File Repo SWE (63K+) graders."""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.public_coding_bench import (
    PublicCompetitiveCodingEnv,
    fetch_public_coding_problems,
    load_problems_jsonl,
    save_problems_jsonl,
)
from posttrain.rlvr.public_repo_swe import (
    PublicRepoSWEEnv,
    _MINIKVDB_CLEAN_FILES,
    fetch_r2e_gym_tasks,
    fetch_swesmith_tasks,
    mine_repo_mutation_tasks,
)


def test_public_coding_env_planted_controls_and_jsonl_roundtrip(tmp_path: pathlib.Path) -> None:
    env = PublicCompetitiveCodingEnv()
    rep = env.run_planted_controls()
    assert rep.all_passed, f"PublicCompetitiveCodingEnv controls failed: {rep.results}"

    # Verify live zero-token fetch from MIT TACO-verified & CC-BY-4.0 Codeforces + grading real ground truth!
    taco_probs = fetch_public_coding_problems(source="taco_verified", limit=3, difficulties=("HARD", "MEDIUM_HARD", "MEDIUM", "EASY"))
    assert len(taco_probs) >= 1
    p0 = taco_probs[0]
    assert p0.license == "MIT" and len(p0.tests) >= 1
    out_path = tmp_path / "taco_slice.jsonl"
    assert save_problems_jsonl(taco_probs, out_path) == len(taco_probs)
    reloaded = load_problems_jsonl(out_path)
    assert len(reloaded) == len(taco_probs) and reloaded[0].problem_id == p0.problem_id

    # Grade a real TACO-verified problem inside bwrap: reference solution vs wrong answer.
    with_ref = next((p for p in taco_probs if p.reference_solution and p.input_mode == "stdio"), None)
    if with_ref is not None:
        bad = env.grade(with_ref, "print('DEFINITELY_WRONG_999999')\n", language="python")
        assert not bad.passed and bad.reward == 0.0

    cf_probs = fetch_public_coding_problems(source="codeforces", limit=3, min_rating=1800)
    assert len(cf_probs) >= 1 and all((p.rating or 0) >= 1800 for p in cf_probs)
    assert cf_probs[0].license == "CC-BY-4.0"


def test_public_repo_swe_stacked_projects_and_ast_bug_miner() -> None:
    env = PublicRepoSWEEnv()
    rep = env.run_planted_controls()
    assert rep.all_passed, f"PublicRepoSWEEnv controls failed: {rep.results}"

    # Test automated AST F2P/P2P bug-miner on clean MiniKVDB repo -> every mined task must fail unpatched & pass gold!
    test_nodes = [
        "tests/test_minikv.py::test_basic_put_get_and_delete",
        "tests/test_minikv.py::test_range_scan_inclusive_upper_bound",
        "tests/test_minikv.py::test_mvcc_snapshot_isolation_and_conflict",
        "tests/test_minikv.py::test_wal_crash_recovery_drops_uncommitted_and_aborted",
    ]
    mined = mine_repo_mutation_tasks(_MINIKVDB_CLEAN_FILES, test_nodes, repo_name="minikvdb", max_tasks=3)
    assert len(mined) >= 2, f"Expected >=2 mined F2P/P2P SWE tasks, got {len(mined)}"
    for mt in mined:
        assert mt.fail_to_pass and mt.pass_to_pass
        good = env.grade(mt, mt.gold_patch)
        assert good.passed and good.reward >= 0.90, f"Mined task {mt.instance_id} gold fix failed: {good}"


def test_swesmith_and_r2e_gym_live_metadata_streamers() -> None:
    sw_tasks = fetch_swesmith_tasks(limit=3)
    assert len(sw_tasks) == 3
    assert all(t.license == "MIT" and len(t.fail_to_pass) >= 1 and t.bug_patch for t in sw_tasks)

    r2e_tasks = fetch_r2e_gym_tasks(limit=2)
    assert len(r2e_tasks) == 2
    assert all(t.license == "Apache-2.0" and t.problem_statement for t in r2e_tasks)

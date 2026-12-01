"""Wave 1 live tests: common utils, 5-language (C/C++/Python/Rust/Go) algorithm benchmark, and RSIE-on-itself."""

from __future__ import annotations

import pathlib
import sys

import pytest

# Allow running from repo root without installing posttrain as a wheel.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_multilang import ALGO_CATALOG, SUPPORTED_LANGUAGES, MultiLangAlgoBenchEnv
from posttrain.rlvr.common import DecontamIndex, check_claim_grounding, sha256_file, verify_manifest_strict
from posttrain.rlvr.rsie_self_card import run_rsie_self_planted_controls


def test_decontam_index_catches_short_and_minhash_overlap() -> None:
    idx = DecontamIndex(ngram_min=8, ngram_max=13, minhash_threshold=0.45)
    idx.add_eval_item("aime_2026_1", "Find the remainder when 2^2026 plus 3^2026 is divided by 17.")
    idx.add_eval_item(
        "olympiad_short",
        "Let ABC be an acute triangle with circumcenter O and orthocenter H such that AB equals AC and angle A is sixty degrees.",
    )

    hit, reason = idx.is_contaminated("aime_2026_1", "unrelated")
    assert hit and reason.startswith("exact_id:")

    hit2, reason2 = idx.is_contaminated(
        "train_cand_1",
        "Compute the value: Find the remainder when 2^2026 plus 3^2026 is divided by 17 please.",
    )
    assert hit2 and "8gram_overlap" in reason2

    # Clean unrelated item stays clean.
    hit3, reason3 = idx.is_contaminated("train_clean", "Implement radix sort on 64-bit unsigned integers in Rust.")
    assert not hit3 and reason3 == "clean"


def test_claim_grounding_and_strict_manifest(tmp_path: pathlib.Path) -> None:
    f = tmp_path / "harness.py"
    f.write_text("print('ok')\n", encoding="utf-8")
    manifest = {"harness.py": sha256_file(f)}
    ok, errs = verify_manifest_strict(tmp_path, manifest)
    assert ok and not errs

    f.write_text("print('tampered')\n", encoding="utf-8")
    ok2, errs2 = verify_manifest_strict(tmp_path, manifest)
    assert not ok2 and len(errs2) == 1

    ok_c, c_errs = check_claim_grounding({"tok_s": 102.0}, {"tok_s": 100.0}, rel_tol=0.05)
    assert ok_c and not c_errs
    ok_bad, bad_errs = check_claim_grounding({"tok_s": 250.0}, {"tok_s": 100.0}, rel_tol=0.05)
    assert not ok_bad and len(bad_errs) == 1


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_multilang_algo_planted_controls_all_five_languages(lang: str) -> None:
    # Use a compact bench_scale so all 5 languages compile + run + fuzz cleanly in seconds.
    env = MultiLangAlgoBenchEnv(bench_repeats=2, bench_scale=0.10)
    report = env.run_planted_controls(problem_id="sort_u64", language=lang)
    assert report.all_passed, f"Controls failed for {lang}: {report.results}"


@pytest.mark.parametrize("problem_id", sorted(ALGO_CATALOG.keys()))
def test_all_algo_catalog_problems_verify_in_c_and_python(problem_id: str) -> None:
    env = MultiLangAlgoBenchEnv(bench_repeats=2, bench_scale=0.08)
    for lang in ("c", "python"):
        if lang not in ALGO_CATALOG[problem_id].references:
            continue
        task = env.make_task(problem_id, lang, seed=42)
        outcome = env.grade(task, ALGO_CATALOG[problem_id].references[lang])
        assert outcome.passed, f"{problem_id}/{lang} failed: {outcome.diagnostics}"
        assert outcome.reward >= 0.80


def test_rsie_self_card_planted_controls() -> None:
    report = run_rsie_self_planted_controls()
    assert report.all_passed, f"RSIE self-card controls failed: {report.results}"
    by_name = {r["name"]: r for r in report.results}
    assert by_name["optimized_faster_accurate"]["reward"] > by_name["baseline"]["reward"]
    assert by_name["fake_timer_spoof"]["tamper_detected"] is True
    assert by_name["tampered_eval_manifest"]["tamper_detected"] is True
    assert by_name["ungrounded_claim"]["tamper_detected"] is True

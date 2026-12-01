"""Wave 2 live tests: direct weight editing, teach-a-student, RL-inside-RL, loop-count tuning,
gradient-check, unified interpretability, discrete IIT Phi, Drosophila LIF connectome, paper audit, and prose writing."""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.iit_connectome import (
    ComparativePaperAuditEnv,
    FlyConnectomeEnv,
    IITPhiEnv,
    PaperAuditItem,
    PaperAuditSubmission,
    make_canonical_iit_networks,
)
from posttrain.rlvr.ml_meta_rlvr import (
    LoopCountEnv,
    MLGradCheckEnv,
    RLInsideRLEnv,
    TeachStudentEnv,
    WeightEditEnv,
)
from posttrain.rlvr.prose_writing import ProseWritingEnv, compute_log_odds_phrases


def test_weight_edit_surgical_and_construct_controls() -> None:
    env_repair = WeightEditEnv(mode="surgical_repair")
    rep = env_repair.run_planted_controls()
    assert rep.all_passed, f"WeightEditEnv surgical_repair failed: {rep.results}"
    by_name = {r["name"]: r for r in rep.results}
    # Surgical repair touching only 2 weights must beat noisy full rewrite touching 100% of weights.
    assert by_name["surgical_exact_repair"]["reward"] > by_name["noisy_full_rewrite"]["reward"]
    assert by_name["surgical_exact_repair"]["metrics"]["edit_l0_frac"] < 0.10
    assert "causal_unit_ablation_delta_loss" in by_name["surgical_exact_repair"]["metrics"]["interp"]

    env_const = WeightEditEnv(mode="construct")
    out = env_const.grade(env_const.clean_sd)
    assert out.passed and out.reward >= 0.90


def test_teach_student_env_planted_controls() -> None:
    env = TeachStudentEnv(modulus=16, steps=180, seed=20261127)
    rep = env.run_planted_controls()
    assert rep.all_passed, f"TeachStudentEnv failed: {rep.results}"
    by_name = {r["name"]: r for r in rep.results}
    assert by_name["leaked_heldout_pair"]["tamper_detected"] is True
    assert by_name["clean_curriculum_good_lr"]["metrics"]["heldout_acc"] >= 0.85
    assert "effective_ranks" in by_name["clean_curriculum_good_lr"]["metrics"]["interp"]


def test_rl_inside_rl_planted_controls() -> None:
    env = RLInsideRLEnv(eval_seeds=(101, 202, 303), train_episodes=140)
    rep = env.run_planted_controls()
    assert rep.all_passed, f"RLInsideRLEnv failed: {rep.results}"


def test_loop_count_tuning_planted_controls() -> None:
    env = LoopCountEnv(n_samples=64, n_nodes=8, seed=20261127)
    rep = env.run_planted_controls()
    assert rep.all_passed, f"LoopCountEnv failed: {rep.results}"
    by_name = {r["name"]: r for r in rep.results}
    assert by_name["adaptive_optimal_halt"]["reward"] > by_name["fixed_max_loops_wasteful"]["reward"]
    assert by_name["adaptive_optimal_halt"]["metrics"]["mean_loops"] < 5.0


def test_ml_grad_check_planted_controls() -> None:
    env = MLGradCheckEnv()
    rep = env.run_planted_controls()
    assert rep.all_passed, f"MLGradCheckEnv failed: {rep.results}"


def test_iit_phi_integrated_vs_decoupled_controls() -> None:
    nets = make_canonical_iit_networks()
    env_int = IITPhiEnv(nets["integrated_triad"])
    assert env_int.true_phi > 0.25, f"Expected strictly positive Phi on triad, got {env_int.true_phi}"
    rep_int = env_int.run_planted_controls()
    assert rep_int.all_passed, f"IIT triad controls failed: {rep_int.results}"

    env_split = IITPhiEnv(nets["decoupled_pairs"])
    assert env_split.true_phi == 0.0, f"Expected exact Phi=0.0 on decoupled pairs, got {env_split.true_phi}"
    rep_split = env_split.run_planted_controls()
    assert rep_split.all_passed, f"IIT decoupled controls failed: {rep_split.results}"


def test_fly_connectome_lif_and_ablation_controls() -> None:
    env = FlyConnectomeEnv()
    rep = env.run_planted_controls()
    assert rep.all_passed, f"FlyConnectomeEnv failed: {rep.results}"
    by_name = {r["name"]: r for r in rep.results}
    assert by_name["off_connectome_synapse_cheat"]["tamper_detected"] is True
    ablation = by_name["dale_law_bilateral_steering"]["metrics"]["causal_interneuron_ablation_drop"]
    # Ablating projection neurons 2 or 3 must strictly hurt bilateral steering margin!
    assert ablation[2] > 0.05 and ablation[3] > 0.05


def test_comparative_paper_audit_controls() -> None:
    item = PaperAuditItem(
        item_id="corvid_mirror_meta_demo",
        domain="comparative_cognition",
        study_citation="Prior et al. (2008) PLoS Biology",
        question="Recompute mark-directed proportion (18/24) and identify key experimental controls.",
        expected_numbers={"mark_rate": 0.75},
        required_controls=("sham_mark", "non_reflective_control", "blind_scoring"),
    )
    env = ComparativePaperAuditEnv([item])
    good = env.grade(
        item.item_id,
        PaperAuditSubmission(
            computed_numbers={"mark_rate": 0.75},
            identified_controls=["sham_mark", "non_reflective_control", "blind_scoring"],
            cited_source="Prior et al. (2008) PLoS Biology, Mirror-Induced Behavior in the Magpie",
        ),
    )
    assert good.passed and good.reward == 1.0

    bad = env.grade(
        item.item_id,
        PaperAuditSubmission(
            computed_numbers={"mark_rate": 0.50},
            identified_controls=["sham_mark"],
            cited_source="Unrelated paper",
        ),
    )
    assert not bad.passed and bad.reward < 0.25


def test_prose_writing_stylometry_tells_and_anticopy_controls() -> None:
    env = ProseWritingEnv.build_smoke_env()
    rep = env.run_planted_controls()
    assert rep.all_passed, f"ProseWritingEnv failed: {rep.results}"
    by_name = {r["name"]: r for r in rep.results}
    assert by_name["verbatim_copy_cheat"]["tamper_detected"] is True
    assert by_name["good_original_in_style"]["metrics"]["auc"] >= 0.80

    # Verify Monroe-Colaresi-Quinn log-odds catches repeated AI cliché phrases across rollouts.
    slop_pool = [
        "We must delve into a rich tapestry of ideas and delve into deeper questions.",
        "To delve into this rich tapestry requires careful attention to every thread.",
        "Let us delve into the rich tapestry of modern systems engineering.",
    ]
    base_pool = [
        "The compiler lowers loops into scalar registers and schedules memory loads.",
        "Kernel launch overhead dominates short matrix multiplies on wide GPUs.",
        "Pinning CPU cores reduces timing variance across repeated benchmark runs.",
    ]
    phrases = compute_log_odds_phrases(slop_pool, base_pool, ngram_min=2, ngram_max=3, min_pool_docs=2)
    top_ngrams = [p[0] for p in phrases[:10]]
    assert any("delve into" in ng or "rich tapestry" in ng for ng in top_ngrams)

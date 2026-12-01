"""Wave 3 live tests: Sandboxed Lean 4.36.0 Mode A & Mode B audit, tool-free numeric calculator,
procedural synthetic traffic calibration, Halo GRPO registry bridge, and unified tracer suite."""

from __future__ import annotations

import json
import pathlib
import shutil
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.halo_adapter import register_synhalo_rlvr_environments
from posttrain.rlvr.lean_audit import LeanModeAEnv, LeanModeBAuditEnv
from posttrain.rlvr.slci_public import (
    PublicNumericForwardEnv,
    SyntheticTrafficCalibEnv,
    generate_public_numeric_item,
    generate_synthetic_traffic_scene,
)


@pytest.mark.skipif(shutil.which("lean") is None, reason="lean binary not on PATH")
def test_lean_mode_a_sandboxed_planted_controls() -> None:
    env = LeanModeAEnv()
    rep = env.run_planted_controls()
    assert rep.all_passed, f"Lean Mode A controls failed: {rep.results}"
    by_name = {r["name"]: r for r in rep.results}
    assert by_name["sorry_cheat"]["tamper_detected"] is True
    assert by_name["custom_axiom_cheat"]["tamper_detected"] is True


def test_lean_mode_b_adversarial_audit_controls() -> None:
    env = LeanModeBAuditEnv.build_canonical_audit_cases()
    rep = env.run_planted_controls()
    assert rep.all_passed, f"Lean Mode B controls failed: {rep.results}"

    # Verify zero-FP clean proof and honest conditional proof cases too.
    from posttrain.rlvr.lean_audit import DefectLocator, ProofAuditSubmission

    clean_ok = env.grade("synhalo_lean_clean", ProofAuditSubmission("unconditional_valid", []))
    assert clean_ok.passed and clean_ok.reward == 1.0
    clean_fp = env.grade(
        "synhalo_lean_clean",
        ProofAuditSubmission("unconditional_valid", [DefectLocator("Foo.lean", 1, "sorry")]),
    )
    assert not clean_fp.passed and clean_fp.metrics["false_positives"] == 1
    cond_ok = env.grade("khanukov_conditional", ProofAuditSubmission("conditional_valid", []))
    assert cond_ok.passed and cond_ok.reward == 1.0


@pytest.mark.parametrize("family", ("linear_relu_linear", "layernorm_linear", "causal_sdpa", "gru_step"))
def test_public_numeric_forward_all_families(family: str) -> None:
    env = PublicNumericForwardEnv()
    item = generate_public_numeric_item(family, seed=20261127)
    out = env.grade(item, item.expected_vector, tool_calls_used=0)
    assert out.passed and out.reward == 1.0


def test_public_numeric_planted_controls() -> None:
    rep = PublicNumericForwardEnv().run_planted_controls()
    assert rep.all_passed, f"Public numeric controls failed: {rep.results}"


def test_synthetic_traffic_calibration_planted_controls() -> None:
    scene = generate_synthetic_traffic_scene(20261127)
    env = SyntheticTrafficCalibEnv(scene)
    rep = env.run_planted_controls()
    assert rep.all_passed, f"Synthetic traffic calibration controls failed: {rep.results}"


def test_halo_grpo_registry_bridge_end_to_end() -> None:
    registered = register_synhalo_rlvr_environments(override=True)
    assert set(registered) >= {"synhalo_algos", "synhalo_lean_mode_a", "synhalo_public_numeric", "synhalo_iit_phi"}

    from halo.environments.registry import build_environment

    # Smoke-test Halo EnvironmentBase reset -> step -> grade end-to-end on synhalo_iit_phi!
    env = build_environment("synhalo_iit_phi", {})
    eids, _ = env.reset(["Compute exact Phi and MIP."], contexts=[{"network": "decoupled_pairs"}])
    payload = json.dumps({"phi": 0.0, "mip": [[0, 1], [2, 3]]})
    steps = env.step(eids, [f"```json\n{payload}\n```"], contexts=[{"network": "decoupled_pairs"}])
    assert len(steps) == 1
    assert steps[0].done is True
    assert steps[0].trajectory.total_reward == pytest.approx(1.0)
    assert steps[0].trajectory.info["rlvr_passed"] is True
    env.cleanup(eids)

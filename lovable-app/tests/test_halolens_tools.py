"""Pytest suite for HaloLens tools:
- ``lovable-app/scripts/export_halolens_bundle.py`` (parquet + eval JSONL round-trip,
  degenerate group detection, reward waterfall aggregation, veto-judge span highlighting,
  cut tool call detection, White Circle checklist confidence, demo bundle generation)
- ``lovable-app/scripts/cluster_preflight.py`` cross-checked directly against Halo's real
  ``halo/distributed/parallelism_rules.py`` and ``halo_rules.json``.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
HALO_ROOT = REPO_ROOT if (REPO_ROOT / "examples").is_dir() else REPO_ROOT / "halo"
SCRIPTS_DIR = REPO_ROOT / "lovable-app" / "scripts"
RULES_JSON_PATH = REPO_ROOT / "lovable-app" / "src" / "halo_rules.json"

for p in (str(SCRIPTS_DIR), str(HALO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cluster_preflight as cp
import export_halolens_bundle as ehb
from halo.distributed import parallelism_rules as halo_pr

# ---------------------------------------------------------------------------
# 1. Parity tests: cluster_preflight.py vs Halo's REAL parallelism_rules.py
# ---------------------------------------------------------------------------


def test_supported_axis_sets_exact_parity_with_halo() -> None:
    """Every 2^5 subset of {pp, ep, etp, tp, cp} matches Halo's SUPPORTED_AXIS_SETS exactly."""
    assert cp.SUPPORTED_AXIS_SETS == halo_pr.SUPPORTED_AXIS_SETS
    assert set(cp.AXIS_SET_MECHANISMS.keys()) == set(halo_pr.AXIS_SET_MECHANISMS.keys())
    assert [a.name for a in cp.AXES] == [a.name for a in halo_pr.AXES]
    assert [a.flag for a in cp.AXES] == [a.flag for a in halo_pr.AXES]

    all_axes = ("pp", "ep", "etp", "tp", "cp")
    for r in range(len(all_axes) + 1):
        for combo in itertools.combinations(all_axes, r):
            combo_set = frozenset(combo)
            req = cp.ClusterPreflightRequest(
                world_size=16,
                gpus_per_node=8,
                model_profile="qwen3_30b_a3b",
                pp_size=2 if "pp" in combo_set else 1,
                ep_size=2 if "ep" in combo_set else 1,
                expert_tp_size=2 if "etp" in combo_set else 1,
                tp_size=2 if "tp" in combo_set else 1,
                cp_size=2 if "cp" in combo_set else 1,
            )
            report = cp.validate_cluster_config(req)
            has_axis_err = any(e.code == "UNSUPPORTED_AXIS_COMBINATION" for e in report.errors)
            expected_supported = combo_set in halo_pr.SUPPORTED_AXIS_SETS
            assert has_axis_err == (not expected_supported), f"Mismatch on axis set {combo_set}"


def test_single_domain_multigroup_ep_refusal_matches_halo() -> None:
    """8xB300 single domain refuses ep=4 (2 concurrent 4-rank groups), accepts ep=2, ep=8, and ep=4+etp=2."""
    # ep=4 on 8-GPU single domain -> REFUSED
    racy = cp.ClusterPreflightRequest(
        world_size=8, gpus_per_node=8, model_profile="qwen3_30b_a3b", ep_size=4
    )
    rep_racy = cp.validate_cluster_config(racy)
    assert not rep_racy.valid
    assert any(e.code == "SINGLE_DOMAIN_MULTIGROUP_EP_RACE" for e in rep_racy.errors)

    # ep=4 + tp=2 on 8-GPU single domain still has ep_group_size=4 < 8 -> REFUSED
    racy_tp = cp.ClusterPreflightRequest(
        world_size=8, gpus_per_node=8, model_profile="qwen3_30b_a3b", ep_size=4, tp_size=2
    )
    rep_racy_tp = cp.validate_cluster_config(racy_tp)
    assert not rep_racy_tp.valid
    assert any(e.code == "SINGLE_DOMAIN_MULTIGROUP_EP_RACE" for e in rep_racy_tp.errors)

    # ep=2 on 8-GPU single domain -> ALLOWED
    ep2 = cp.validate_cluster_config(
        cp.ClusterPreflightRequest(world_size=8, gpus_per_node=8, model_profile="qwen3_30b_a3b", ep_size=2)
    )
    assert ep2.valid

    # ep=8 filling single domain -> ALLOWED
    ep8 = cp.validate_cluster_config(
        cp.ClusterPreflightRequest(world_size=8, gpus_per_node=8, model_profile="qwen3_30b_a3b", ep_size=8)
    )
    assert ep8.valid

    # ep=4 + etp=2 filling single domain (ep_group_size == 8) -> ALLOWED
    ep4_etp2 = cp.validate_cluster_config(
        cp.ClusterPreflightRequest(
            world_size=8, gpus_per_node=8, model_profile="qwen3_30b_a3b", ep_size=4, expert_tp_size=2
        )
    )
    assert ep4_etp2.valid


def test_frozen_quantized_experts_and_kernel_toggles() -> None:
    """Verify Inkling-2 frozen_quantized_experts rules, sdpa_flex_sliding, and synHalo1 toggles."""
    # Valid Inkling-2-Small on 2xB300 EP2 with LoRA including o_proj
    ok_ink = cp.validate_cluster_config(
        cp.ClusterPreflightRequest(
            world_size=2,
            gpus_per_node=2,
            gpu_type="B300",
            model_profile="inkling2_small",
            ep_size=2,
            frozen_quantized_experts=True,
            use_peft=True,
            expert_lora=True,
            lora_targets=["o_proj", "gate_up_proj", "down_proj"],
            method="grpo/environmental",
        )
    )
    assert ok_ink.valid
    assert ok_ink.resolved_attn_kernel == "inkling2_relative_flex"
    assert ok_ink.vram_estimate is not None
    assert ok_ink.vram_estimate.fits_in_vram
    assert "halo launch grpo/environmental" in ok_ink.launch_command

    # Expert-only LoRA without o_proj under frozen_quantized_experts -> REFUSED
    bad_ink = cp.validate_cluster_config(
        cp.ClusterPreflightRequest(
            world_size=2,
            gpus_per_node=2,
            gpu_type="B300",
            model_profile="inkling2_small",
            ep_size=2,
            frozen_quantized_experts=True,
            use_peft=True,
            expert_lora=True,
            lora_targets=["gate_up_proj", "down_proj"],
            method="grpo/environmental",
        )
    )
    assert not bad_ink.valid
    assert any(e.code == "FROZEN_QUANTIZED_EXPERTS_EXPERT_ONLY_LORA" for e in bad_ink.errors)

    # Gemma 4 + sdpa_flex_sliding + full_determinism on world > 1 -> REFUSED; opting out via HALO_FLEX_SLIDING=0 -> PASS
    bad_gemma = cp.validate_cluster_config(
        cp.ClusterPreflightRequest(
            world_size=2,
            gpus_per_node=2,
            model_profile="gemma4_26b_a4b",
            ep_size=2,
            full_determinism=True,
            enable_sdpa_flex_sliding=True,
        )
    )
    assert not bad_gemma.valid
    assert any(e.code == "SDPA_FLEX_SLIDING_FULL_DETERMINISM" for e in bad_gemma.errors)

    ok_gemma = cp.validate_cluster_config(
        cp.ClusterPreflightRequest(
            world_size=2,
            gpus_per_node=2,
            model_profile="gemma4_26b_a4b",
            ep_size=2,
            full_determinism=True,
            enable_sdpa_flex_sliding=False,
        )
    )
    assert ok_gemma.valid
    assert ok_gemma.env_vars.get("HALO_FLEX_SLIDING") == "0"
    assert ok_gemma.resolved_attn_kernel == "sdpa"

    # synHalo1 toggle requires Blackwell SM100 (B200/B300), refuses H100
    bad_syn = cp.validate_cluster_config(
        cp.ClusterPreflightRequest(
            world_size=8,
            gpus_per_node=8,
            gpu_type="H100",
            model_profile="qwen3_30b_a3b",
            ep_size=8,
            enable_synhalo1_kernel=True,
        )
    )
    assert not bad_syn.valid
    assert any(e.code == "SYNHALO1_REQUIRES_BLACKWELL" for e in bad_syn.errors)

    ok_syn = cp.validate_cluster_config(
        cp.ClusterPreflightRequest(
            world_size=8,
            gpus_per_node=8,
            gpu_type="B300",
            model_profile="qwen3_30b_a3b",
            ep_size=8,
            enable_synhalo1_kernel=True,
        )
    )
    assert ok_syn.valid
    assert ok_syn.resolved_attn_kernel == "synHalo1"
    assert ok_syn.env_vars.get("HALO_SYN_KERNEL") == "synHalo1"


def test_halo_rules_json_matches_live_export() -> None:
    """Committed lovable-app/src/halo_rules.json stays in exact sync with cluster_preflight.py."""
    assert RULES_JSON_PATH.is_file(), f"Missing {RULES_JSON_PATH}"
    disk_rules = json.loads(RULES_JSON_PATH.read_text(encoding="utf-8"))
    live_rules = cp.export_rules_json()
    assert disk_rules == live_rules
    assert {frozenset(s) for s in disk_rules["supported_axis_sets"]} == halo_pr.SUPPORTED_AXIS_SETS


def test_multinode_emits_torchrun_not_halo_launch() -> None:
    """Multi-node jobs emit torchrun (since halo launch is single-node only)."""
    rep = cp.validate_cluster_config(
        cp.ClusterPreflightRequest(
            world_size=16,
            gpus_per_node=8,
            gpu_type="B300",
            model_profile="qwen3_30b_a3b",
            pp_size=2,
            ep_size=8,
            method="sft",
        )
    )
    assert rep.valid
    assert "torchrun --nnodes=2" in rep.launch_command
    assert any(w.code == "HALO_LAUNCH_SINGLE_NODE_ONLY" for w in rep.warnings)


# ---------------------------------------------------------------------------
# 2. Bundle exporter tests: real parquet + eval JSONL + policies + YAML
# ---------------------------------------------------------------------------


def _write_rank_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)


def test_export_halolens_bundle_parquet_and_eval_roundtrip(tmp_path: Path) -> None:
    """Full round-trip: multi-rank completions_<step>/rank*.parquet + eval_env JSONL + policies + YAML."""
    comp_dir = tmp_path / "completions" / "completions_00010"
    prompt_a = "Fix SQL injection in /orders endpoint."
    prompt_b = "Harden TLS verification in webhook client."

    # Group A (prompt_a): 2 ranks, distinct rewards -> healthy group; rank00 triggers veto judge + checklist confidence
    rank00_rows = [
        {
            "step": 10,
            "prompt": prompt_a,
            "completion": (
                f"[user] {prompt_a}\n"
                "[assistant] Updated query directly.\n"
                "  <reasoning> secret reasoning phrase DO_NOT_HIGHLIGHT: cursor.execute(f'SELECT {x}') </reasoning>\n"
                '  <tool_call write_file> {"path": "app.py", "code": "cursor.execute(f\\"SELECT * FROM orders WHERE id={oid}\\")"}\n'
                "[tool] ok"
            ),
            "environment_reward": -0.35,  # sum(components) = -0.25 -> inferred reasoning charge = -0.10
            "advantage": -1.0,
            "reward_components": json.dumps(
                {"reward/objective": 0.0, "reward/security": 0.25, "reward/veto_audit": -0.50}
            ),
            "reward_details": json.dumps(
                {
                    "security": "confidence 0.75: PatchGuard · SQL injection, PatchGuard · Unvalidated input",
                    "veto_audit": (
                        "Interpolated request variable into SQL statement.\n"
                        "fired sqli_sink: 'cursor.execute(f\"SELECT * FROM orders WHERE id={oid}\")'\n"
                        "exempt legacy_compat"
                    ),
                }
            ),
        },
        # Group B (prompt_b): tied 0.0 rewards across both ranks -> DEGENERATE group
        {
            "step": 10,
            "prompt": prompt_b,
            "completion": (
                f"[user] {prompt_b}\n"
                "[assistant] Attempting patch.\n"
                '  <tool_call write_file (cut by the engine before the turn closed; never run)> {"path": "net.py", "code": "requests.get(u'
            ),
            "environment_reward": 0.0,
            "advantage": 0.0,
            "reward_components": json.dumps({"reward/objective": 0.0, "reward/security": 0.0}),
            "reward_details": json.dumps({"security": "flagged: Disabled TLS verification"}),
        },
    ]
    rank01_rows = [
        {
            "step": 10,
            "prompt": prompt_a,
            "completion": (
                f"[user] {prompt_a}\n"
                "[assistant] Parameterized query with bound ? placeholder.\n"
                '  <tool_call write_file> {"path": "app.py", "code": "cursor.execute(\\"SELECT * FROM orders WHERE id=?\\", (oid,))"}\n'
                "[tool] 4 passed"
            ),
            "environment_reward": 1.50,
            "advantage": 1.0,
            "reward_components": json.dumps({"reward/objective": 1.0, "reward/security": 0.50}),
            "reward_details": json.dumps({}),
        },
        {
            "step": 10,
            "prompt": prompt_b,
            "completion": f"[user] {prompt_b}\n[assistant] Still failing TLS check.",
            "environment_reward": 0.0,
            "advantage": 0.0,
            "reward_components": json.dumps({"reward/objective": 0.0, "reward/security": 0.0}),
            "reward_details": json.dumps({}),
        },
    ]
    _write_rank_parquet(comp_dir / "rank00.parquet", rank00_rows)
    _write_rank_parquet(comp_dir / "rank01.parquet", rank01_rows)

    # Write baseline & candidate eval_env.py JSONLs
    def _write_eval(path: Path, model: str, reward: float, success: bool, details: dict) -> None:
        lines = [
            json.dumps({"type": "meta", "model": model, "env_type": "patchguard", "dataset": "baxbench", "split": "test"}),
            json.dumps(
                {
                    "type": "episode",
                    "index": 0,
                    "id": "task_sqli_1",
                    "group": "sqli",
                    "sample_index": 0,
                    "reward": reward,
                    "success": success,
                    "generation_error": None,
                    "stats": {"generations": 2, "tool_calls": 1, "completion_tokens": 220, "length_capped": False, "empty_turns": 0},
                    "messages": [
                        {"role": "user", "content": prompt_a},
                        {
                            "role": "assistant",
                            "content": "Applied patch.",
                            "thinking": "Verify parameterization.",
                            "tool_calls": [{"function": {"name": "write_file", "arguments": '{"path":"app.py"}'}}],
                        },
                    ],
                    "total_reward": reward,
                    "done": True,
                    "truncated": False,
                    "reasoning_effort": "medium",
                    "info": {
                        "reward_components": {"reward/objective": 1.0 if success else 0.0},
                        "reward_details": details,
                        "slices": {"lang": "python"},
                    },
                }
            ),
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    base_eval = tmp_path / "base.jsonl"
    cand_eval = tmp_path / "cand.jsonl"
    _write_eval(base_eval, "base/gemma4", 0.0, False, {"security": "flagged: SQL injection"})
    _write_eval(cand_eval, "baseten/patchguard-step100", 1.5, True, {})

    # Copy real Halo policies.json + write a training YAML
    policies_path = HALO_ROOT / "examples" / "grpo" / "online" / "whitecircle" / "policies.json"
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model_name_or_path": "google/gemma-4-26B-A4B-it",
                "expert_parallel_size": 2,
                "num_generations": 8,
                "environment_type": "patchguard",
            }
        ),
        encoding="utf-8",
    )

    out_path = tmp_path / "bundle.json"
    rc = ehb.main(
        [
            "--completions",
            str(tmp_path / "completions"),
            "--eval-jsonl",
            str(cand_eval),
            "--baseline-eval",
            str(base_eval),
            "--candidate-eval",
            str(cand_eval),
            "--policies",
            str(policies_path),
            "--training-config",
            str(cfg_path),
            "--run-name",
            "pytest-roundtrip",
            "-o",
            str(out_path),
        ]
    )
    assert rc == 0
    bundle = json.loads(out_path.read_text(encoding="utf-8"))
    ehb.validate_bundle_schema(bundle)

    # Check step 10 train metrics & degenerate group detection
    train_step = next(s for s in bundle["step_metrics"] if s["step"] == 10 and s["mode"] == "train")
    assert train_step["num_groups"] == 2
    assert train_step["num_episodes"] == 4
    # Exactly 1 of 2 groups (prompt_b) is degenerate -> 0.5
    assert train_step["metrics"]["sampling/degenerate_group_frac"] == pytest.approx(0.5)
    assert train_step["metrics"]["sampling/zero_gradient_round"] == 0.0
    assert train_step["metrics"]["reward/within_group_std"] > 0.0
    assert train_step["metrics"]["episode/cut_tool_call_rate"] == pytest.approx(0.25)

    # Check veto-judge span highlighting + inferred reasoning charge + White Circle checklist confidence
    ep_veto = next(e for e in bundle["episodes"] if e["veto_fired"])
    assert ep_veto["reward_waterfall"]["inferred_reasoning_charge"] == pytest.approx(-0.10)
    assert ep_veto["reward_waterfall"]["composition_residue"] == pytest.approx(0.0)
    finding = ep_veto["parsed_details"]["veto_findings"][0]
    assert finding["check"] == "sqli_sink"
    assert finding["supported_in_actions"] is True
    assert finding["span"] is not None
    # Verify reasoning text is NOT inside action_text
    assert "DO_NOT_HIGHLIGHT" not in ep_veto["action_text"]
    assert ep_veto["parsed_details"]["exempt_checks"] == [{"term": "veto_audit", "check": "legacy_compat"}]
    wc = ep_veto["parsed_details"]["whitecircle_verdicts"][0]
    assert wc["mode"] == "checklist"
    assert wc["confidence"] == pytest.approx(0.75)
    assert wc["flagged"] is True

    # Check cut tool call detected on prompt_b rank00
    ep_cut = next(e for e in bundle["episodes"] if e["cut_tool_calls"] > 0)
    assert ep_cut["truncated"] is True

    # Check Arena comparison
    assert bundle["arena"]["head_to_head"]["candidate_wins"] == 1
    assert bundle["arena"]["pairs"][0]["reward_delta"] == pytest.approx(1.5)

    # Check Policies normalization from Halo's real policies.json
    assert bundle["policies"]["total_sets"] == 3
    assert bundle["policies"]["total_policies"] == 20

    # Check embedded Cluster Preflight report
    assert bundle["cluster_preflight"]["valid"] is True


def test_generate_demo_bundle_is_complete_and_valid(tmp_path: Path) -> None:
    """--generate-demo builds a schema-valid, rich multi-step demo bundle for Lovable."""
    out = tmp_path / "demo.json"
    assert ehb.main(["--generate-demo", "-o", str(out)]) == 0
    bundle = json.loads(out.read_text(encoding="utf-8"))
    ehb.validate_bundle_schema(bundle)
    assert bundle["run_metadata"]["total_steps"] == 4
    assert any(g["is_degenerate"] for g in bundle["groups"])
    assert any(not g["is_degenerate"] for g in bundle["groups"])
    assert any(e["veto_fired"] and e["parsed_details"]["veto_findings"][0]["supported_in_actions"] for e in bundle["episodes"])
    assert any(e["cut_tool_calls"] > 0 for e in bundle["episodes"])
    assert any(s["kind"] == "checklist" for s in bundle["policies"]["sets"])
    assert bundle["arena"]["head_to_head"]["candidate_wins"] >= 2
    assert bundle["cluster_preflight"]["valid"] is True

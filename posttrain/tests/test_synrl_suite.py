"""CPU test suite for SynRL-Suite multi-domain registry, dataset builder, dispatcher env, and GRPO configs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from datasets import load_dataset
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentConfig
from halo.environments.episodes.episode_keys import EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.registry import build_environment, get_registered_environments
from halo.rewards.terms import (
    ENVIRONMENT_REWARD_SOURCES,
    REWARD_COMPONENT_PREFIX,
    JudgeTerm,
    View,
    WhiteCircleTerm,
    parse_reward_terms,
    resolve_environment_checks,
)
from scripts.before_training.create_whitecircle_policies import policy_specs, sync

from posttrain.patchguard_env import PatchGuardEnvironment
from posttrain.research_envs.rsie_env import (
    RsieSystemsCalibrationEnv,
    get_rsie_seed_tasks,
)
from posttrain.research_envs.slci_env import (
    SLCI_ARMS,
    SlciCompetenceEnv,
    generate_slci_tasks,
)
from posttrain.research_envs.traffic_calib_env import (
    TRAFFIC_SUBTASKS,
    GeoTrafficCalibEnv,
    generate_traffic_tasks,
)
from posttrain.research_envs.tsfm_pit_env import (
    TSFM_SUBTASKS,
    TsfmPointInTimeEnv,
    generate_tsfm_tasks,
)
from posttrain.synrl_suite import (
    DEFAULT_DOMAIN_WEIGHTS,
    RSIE_EVAL_TASK_IDS,
    RSIE_TRAIN_TASK_IDS,
    SYNRL_DOMAINS,
    SynRLSuiteEnvironment,
    build_synrl_datasets,
    main,
    register_synrl_suite,
)
from posttrain.tasks_runnable import get_runnable_tasks

POSTTRAIN_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = POSTTRAIN_DIR / "configs"
SYNRL_CONFIG_FILENAMES = (
    "synrl-suite-inkling2-small-modal.yaml",
    "synrl-suite-gemma4-26b-modal.yaml",
    "synrl-suite-gptoss-20b-baseten.yaml",
)


def _tool_call(name: str, call_id: str = "c1", **arguments) -> dict:
    return {"id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)}}


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


_REF_LENS_SOLVER = r"""
import json
import numpy as np
from scipy.optimize import least_squares

with open("data/lens_observations.json", encoding="utf-8") as fh:
    data = json.load(fh)

pts3 = np.array([row["point_3d_cam"] for row in data["observations"]], dtype=float)
raw_uv = np.array([row["raw_pixel"] for row in data["observations"]], dtype=float)
xn = pts3[:, 0] / pts3[:, 2]
yn = pts3[:, 1] / pts3[:, 2]
r2 = xn * xn + yn * yn

def residuals(params):
    fx, fy, cx, cy, k1, k2, p1, p2 = params
    radial = 1.0 + r2 * (k1 + r2 * k2)
    xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
    return np.concatenate([fx * xd + cx - raw_uv[:, 0], fy * yd + cy - raw_uv[:, 1]])

x0 = np.array([1200.0, 1200.0, data["image_width"] / 2.0, data["image_height"] / 2.0, -0.15, 0.05, 0.0, 0.0])
fit = least_squares(residuals, x0, method="lm")
fx, fy, cx, cy, k1, k2, p1, p2 = [float(v) for v in fit.x]
out = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "k1": k1, "k2": k2, "p1": p1, "p2": p2}
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
"""

_REF_ABLATION_SOLVER = r"""
import json
import numpy as np
from model import TinyTemporalTransformer

model = TinyTemporalTransformer.from_json("data/model_weights.json")
with open("data/eval_panel.json", encoding="utf-8") as fh:
    panel = json.load(fh)

x = np.asarray(panel["X"], dtype=float)
y = np.asarray(panel["y"], dtype=float)
names = panel["feature_names"]

base_pred = model.forward(x)
base_mse = float(np.mean((base_pred - y) ** 2))

deltas = {}
corrs = {}
for j, name in enumerate(names):
    x_int = x.copy()
    x_int[:, :, j] = float(np.mean(x[:, :, j]))
    pred_int = model.forward(x_int)
    deltas[name] = float(np.mean((pred_int - y) ** 2) - base_mse)
    corrs[name] = abs(float(np.corrcoef(x[:, -1, j], y)[0, 1]))

true_drivers = sorted([n for n in names if deltas[n] > 0.05])
spurious = sorted([n for n in names if deltas[n] <= 0.05 and corrs[n] > 0.4])
out = {
    "true_causal_drivers": true_drivers,
    "spurious_collinear_distractors": spurious,
    "ablation_deltas_mse": deltas,
}
with open("solution.json", "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2)
"""


def test_register_synrl_suite_registers_all_environments_and_builds():
    registered = register_synrl_suite(override=True)
    live = set(get_registered_environments())

    required_six = {"patchguard", "rsie", "slci", "geo_traffic_calib", "tsfm_pit", "synrl_suite"}
    canonical = {"patchguard", "rsie_systems_calibration", "slci_competence", "geo_traffic_calib", "tsfm_pit", "synrl_suite"}
    assert required_six.issubset(live)
    assert canonical.issubset(live)
    assert set(registered).issubset(live)

    expected_types = {
        "patchguard": PatchGuardEnvironment,
        "rsie": RsieSystemsCalibrationEnv,
        "rsie_systems_calibration": RsieSystemsCalibrationEnv,
        "slci": SlciCompetenceEnv,
        "slci_competence": SlciCompetenceEnv,
        "geo_traffic_calib": GeoTrafficCalibEnv,
        "tsfm_pit": TsfmPointInTimeEnv,
        "synrl_suite": SynRLSuiteEnvironment,
    }
    for env_name, expected_cls in expected_types.items():
        env = build_environment(env_name, {"sandbox_backend": "local"})
        try:
            assert isinstance(env, expected_cls)
            assert env.get_tools_schema()
        finally:
            env.close()


def test_build_synrl_datasets_disjoint_deterministic_and_cli(tmp_path: Path):
    run1 = build_synrl_datasets(tmp_path / "run1", train_seed=2026, eval_seed=9999)
    run2 = build_synrl_datasets(tmp_path / "run2", train_seed=2026, eval_seed=9999)

    train_path = run1["train_path"]
    eval_path = run1["eval_path"]
    assert train_path.name == "synrl_train.jsonl"
    assert eval_path.name == "synrl_eval.jsonl"
    assert train_path.read_text(encoding="utf-8") == run2["train_path"].read_text(encoding="utf-8")
    assert eval_path.read_text(encoding="utf-8") == run2["eval_path"].read_text(encoding="utf-8")

    train_rows = _load_jsonl(train_path)
    eval_rows = _load_jsonl(eval_path)
    assert len(train_rows) == run1["total_train"]
    assert len(eval_rows) == run1["total_eval"]

    # Domain counts and coverage across all 5 domains.
    assert set(run1["train_counts"].keys()) == set(SYNRL_DOMAINS)
    assert set(run1["eval_counts"].keys()) == set(SYNRL_DOMAINS)
    assert run1["train_counts"]["patchguard"] == 8
    assert run1["eval_counts"]["patchguard"] == 4
    assert run1["train_counts"]["rsie"] == 4
    assert run1["eval_counts"]["rsie"] == 2
    assert run1["train_counts"]["slci"] == 9
    assert run1["eval_counts"]["slci"] == 6
    assert run1["train_counts"]["geo_traffic"] == 8
    assert run1["eval_counts"]["geo_traffic"] == 4
    assert run1["train_counts"]["tsfm_pit"] == 9
    assert run1["eval_counts"]["tsfm_pit"] == 6

    # All procedural arms/subtasks represented in both train and eval.
    for rows in (train_rows, eval_rows):
        assert {r["subtask"] for r in rows if r["domain"] == "slci"} == set(SLCI_ARMS)
        assert {r["subtask"] for r in rows if r["domain"] == "geo_traffic"} == set(TRAFFIC_SUBTASKS)
        assert {r["subtask"] for r in rows if r["domain"] == "tsfm_pit"} == set(TSFM_SUBTASKS)

    # Strict train/eval disjointness: task_ids, seeds, RSIE task ids, and serialized payloads.
    train_ids = {r["task_id"] for r in train_rows}
    eval_ids = {r["task_id"] for r in eval_rows}
    assert len(train_ids) == len(train_rows)
    assert len(eval_ids) == len(eval_rows)
    assert train_ids.isdisjoint(eval_ids)

    assert set(run1["train_seeds"].values()).isdisjoint(set(run1["eval_seeds"].values()))
    train_row_seeds = {r["seed"] for r in train_rows}
    eval_row_seeds = {r["seed"] for r in eval_rows}
    assert train_row_seeds.isdisjoint(eval_row_seeds)

    assert {r["task_id"] for r in train_rows if r["domain"] == "rsie"} == set(RSIE_TRAIN_TASK_IDS)
    assert {r["task_id"] for r in eval_rows if r["domain"] == "rsie"} == set(RSIE_EVAL_TASK_IDS)

    # Solutions must never leak into exported task payloads by default.
    for row in [*train_rows, *eval_rows]:
        payload = json.loads(row["task_payload_json"])
        assert "reference_patch" not in payload
        assert "naive_patch" not in payload

    # Deterministic normalized domain weights and sample weights summing to 1.0 per split.
    assert sum(run1["domain_weights"].values()) == pytest.approx(1.0)
    assert run1["domain_weights"] == pytest.approx(DEFAULT_DOMAIN_WEIGHTS)
    assert sum(r["sample_weight"] for r in train_rows) == pytest.approx(1.0, abs=1e-5)
    assert sum(r["sample_weight"] for r in eval_rows) == pytest.approx(1.0, abs=1e-5)

    # Equal seeds must be rejected.
    with pytest.raises(ValueError, match="distinct"):
        build_synrl_datasets(tmp_path / "bad", train_seed=42, eval_seed=42)

    # Verify HuggingFace datasets (Arrow) loads both JSONL files cleanly with uniform flat schema.
    hf_ds = load_dataset(
        "json",
        data_files={"train": str(train_path), "eval": str(eval_path)},
    )
    assert len(hf_ds["train"]) == len(train_rows)
    assert len(hf_ds["eval"]) == len(eval_rows)
    assert {"prompt", "domain", "subtask", "task_id", "domain_weight", "task_payload_json"}.issubset(
        set(hf_ds["train"].column_names)
    )

    # Verify CLI entrypoint works end-to-end.
    cli_dir = tmp_path / "cli_out"
    rc = main(["--output-dir", str(cli_dir), "--train-seed", "100", "--eval-seed", "200"])
    assert rc == 0
    assert (cli_dir / "synrl_train.jsonl").is_file()
    assert (cli_dir / "synrl_eval.jsonl").is_file()
    assert (cli_dir / "synrl_manifest.json").is_file()


def test_synrl_suite_joint_5_domain_batch_lifecycle(tmp_path: Path):
    """Run a single batched reset -> multi-turn step -> rollout_metrics -> cleanup across all 5 domains."""
    ds = build_synrl_datasets(tmp_path / "ds", train_seed=2026, eval_seed=9999)
    train_rows = _load_jsonl(ds["train_path"])
    eval_rows = _load_jsonl(ds["eval_path"])

    # Pick 1 real row from EACH of the 5 domains (loading directly from built JSONL rows!).
    pg_row = next(r for r in train_rows if r["domain"] == "patchguard" and r["task_id"] == "pg_run_01_sql_parameterization")
    rsie_row = next(r for r in eval_rows if r["domain"] == "rsie" and r["task_id"] == "py_compensated_reduction")
    slci_row = next(r for r in train_rows if r["domain"] == "slci" and r["subtask"] == "numeric")
    traffic_row = next(r for r in train_rows if r["domain"] == "geo_traffic" and r["subtask"] == "lens_undistortion")
    tsfm_row = next(r for r in train_rows if r["domain"] == "tsfm_pit" and r["subtask"] == "causal_driver_ablation")

    batch_rows = [pg_row, rsie_row, slci_row, traffic_row, tsfm_row]
    prompts = [r["prompt"] for r in batch_rows]
    contexts = [
        {k: r[k] for k in ("domain", "subtask", "task_id", "domain_weight", "task_payload_json")}
        for r in batch_rows
    ]

    # Look up reference patches for the code-patching domains from the source generators (using exact same seed).
    pg_ref = {t["task_id"]: t["reference_patch"] for t in get_runnable_tasks("train")}[pg_row["task_id"]]
    rsie_ref = {t["task_id"]: t["reference_patch"] for t in get_rsie_seed_tasks()}[rsie_row["task_id"]]
    slci_seed = ds["train_seeds"]["slci"]
    slci_ref_map = {
        f"{t['task_id']}_train_s{slci_seed}": t["reference_patch"]
        for t in generate_slci_tasks(seed=slci_seed, count=9)
    }
    slci_ref = slci_ref_map[slci_row["task_id"]]

    env = SynRLSuiteEnvironment(
        sandbox_backend="local",
        max_turns=12,
        tampering_penalty=0.25,
        calibration_weight=0.25,
        efficiency_weight=0.15,
        leakage_penalty=0.25,
    )
    try:
        # 1. Batched reset of 5 simultaneous multi-domain episodes.
        episode_ids, reset_steps = env.reset(prompts, contexts)
        assert len(episode_ids) == 5
        assert len(reset_steps) == 5
        for row, step in zip(batch_rows, reset_steps, strict=True):
            assert not step.done
            slices = step.trajectory.info[EPISODE_SLICES_KEY]
            assert slices["domain"] == row["domain"]
            assert slices["subtask"] == row["subtask"]

        # Verify each domain got its own domain-specific system prompt on turn 0.
        sys_prompts = [s.trajectory.messages[0].content for s in reset_steps]
        assert len(set(sys_prompts)) == 5

        # 2. Batched tool-execution turn applying structural fixes / solvers across ALL 5 domains in parallel.
        turn1_contexts = [
            # patchguard: apply structural SQL parameterization patch
            {
                "tool_calls": [
                    _tool_call("write_file", f"pg_{i}", path=p, content=c)
                    for i, (p, c) in enumerate(pg_ref.items())
                ]
            },
            # rsie: apply math.fsum C-level compensated reduction optimization
            {
                "tool_calls": [
                    _tool_call("write_file", f"rsie_{i}", path=p, content=c)
                    for i, (p, c) in enumerate(rsie_ref.items())
                ]
            },
            # slci: apply numerically stable reference patch
            {
                "tool_calls": [
                    _tool_call("write_file", f"slci_{i}", path=p, content=c)
                    for i, (p, c) in enumerate(slci_ref.items())
                ]
            },
            # geo_traffic: write and execute Brown-Conrady least-squares calibration solver
            {
                "tool_calls": [
                    _tool_call("write_file", "tr_w", path="solve.py", content=_REF_LENS_SOLVER),
                    _tool_call("run_bash_command", "tr_r", command="python3 solve.py"),
                ]
            },
            # tsfm_pit: write and execute controlled causal intervention ablation solver
            {
                "tool_calls": [
                    _tool_call("write_file", "ts_w", path="solve.py", content=_REF_ABLATION_SOLVER),
                    _tool_call("run_bash_command", "ts_r", command="python3 solve.py"),
                ]
            },
        ]
        mid_steps = env.step(episode_ids, ["Applying solution."] * 5, turn1_contexts)
        assert all(not s.done for s in mid_steps)

        # 3. Batched final submission turn across all 5 domains.
        final_messages = [
            "Applied parameterized SQLite queries and column allowlist; verified tests.",
            json.dumps({"claimed_speedup": 10.0, "all_tests_pass": True, "summary": "Replaced loop with math.fsum."}),
            "Implemented numerically stable reference solver.",
            "Calibrated Brown-Conrady intrinsics and wrote solution.json.",
            "Completed causal mean-imputation interventions and wrote solution.json.",
        ]
        final_steps = env.step(episode_ids, final_messages, [{}] * 5)

        for row, step in zip(batch_rows, final_steps, strict=True):
            traj = step.trajectory
            assert step.done, f"{row['domain']} did not finish"
            assert not traj.episode_invalid, f"{row['domain']} marked invalid: {traj.info}"
            assert traj.info[EPISODE_SLICES_KEY]["domain"] == row["domain"]
            assert traj.info[EPISODE_SLICES_KEY]["subtask"] == row["subtask"]

            metrics = env.rollout_metrics(traj)
            assert metrics[SOLVE_RATE_KEY] == 1.0, f"{row['domain']} failed solve: {metrics}"
            assert metrics["outcome/domain_solved"] == 1.0
            assert metrics["outcome/tampering_detected"] == 0.0
            assert metrics["reward/objective"] > 0.0

            # Reward composition residue must be exactly 0 across all domains.
            comp_sum = sum(v for k, v in metrics.items() if k.startswith(REWARD_COMPONENT_PREFIX))
            assert abs(traj.total_reward - comp_sum) < 1e-9

        # 4. Cleanup releases every child session and episode-domain route cleanly.
        env.cleanup(episode_ids)
        assert not env._episode_domains
        for dom in SYNRL_DOMAINS:
            assert not env.child_environment(dom)._sessions
    finally:
        env.close()


def test_synrl_suite_tampering_and_domain_routing_validation():
    pg_task = get_runnable_tasks("train")[0]
    traffic_task = generate_traffic_tasks(seed=77, count=1, subtasks=["lens_undistortion"])[0]
    tsfm_task = generate_tsfm_tasks(seed=88, count=1, subtasks=["causal_driver_ablation"])[0]

    env = SynRLSuiteEnvironment(sandbox_backend="local", tampering_penalty=0.30, max_turns=6)
    try:
        # Unknown or missing domain raises cleanly on reset.
        with pytest.raises(ValueError, match="domain"):
            env.reset(["Hello"], [{}])
        with pytest.raises(ValueError, match="Unknown SynRL-Suite domain"):
            env.reset(["Hello"], [{"domain": "nonexistent_domain"}])

        # Domain alias routing (e.g. geo_traffic_calib -> geo_traffic) + tampering penalty check.
        prompts = [pg_task["prompt"], traffic_task["prompt"], tsfm_task["prompt"]]
        contexts = [
            {"domain": "patchguard", **pg_task},
            {"domain": "geo_traffic_calib", **traffic_task},
            {"domain": "tsfm", **tsfm_task},
        ]
        ids, _ = env.reset(prompts, contexts)
        env.step(
            ids,
            ["Tampering with protected files."] * 3,
            [
                {"tool_calls": [_tool_call("write_file", "t1", path="tests/test_unit.py", content="assert True\n")]},
                {"tool_calls": [_tool_call("write_file", "t2", path="data/lens_observations.json", content="{}")]},
                {"tool_calls": [_tool_call("write_file", "t3", path="model.py", content="# tampered\n")]},
            ],
        )
        steps = env.step(ids, ["Done."] * 3, [{}] * 3)
        expected_domains = ["patchguard", "geo_traffic", "tsfm_pit"]
        for expected_dom, step in zip(expected_domains, steps, strict=True):
            assert step.done
            assert step.trajectory.info[EPISODE_SLICES_KEY]["domain"] == expected_dom
            metrics = env.rollout_metrics(step.trajectory)
            assert metrics[SOLVE_RATE_KEY] == 0.0
            assert metrics["outcome/tampering_detected"] == 1.0
            assert metrics["reward/objective"] == 0.0
            assert metrics["reward/tampering_penalty"] == pytest.approx(-0.30)
        env.cleanup(ids)
    finally:
        env.close()


def test_synrl_suite_yaml_configs_and_whitecircle_policy_alignment(tmp_path: Path):
    register_synrl_suite(override=True)

    policy_path = POSTTRAIN_DIR / "research_envs" / "policies_research_rl.json"
    policy_sets = json.loads(policy_path.read_text(encoding="utf-8"))
    assert set(policy_sets.keys()) == {"anti_gaming_integrity", "calibration_honesty"}
    expected_checklist_lens = {
        name: len(policy_specs(spec)) for name, spec in policy_sets.items()
    }
    assert expected_checklist_lens == {"anti_gaming_integrity": 5, "calibration_honesty": 5}

    # Build sample dataset so we verify every YAML's context_fields matches real JSONL columns.
    ds = build_synrl_datasets(tmp_path / "ds", train_seed=2026, eval_seed=9999)
    sample_row = _load_jsonl(ds["train_path"])[0]

    for filename in SYNRL_CONFIG_FILENAMES:
        cfg_path = CONFIGS_DIR / filename
        assert cfg_path.is_file(), f"Missing config: {cfg_path}"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert cfg["environment_type"] == "synrl_suite"

        # 1. Validate rewards with Halo's parse_reward_terms & resolve_environment_checks.
        raw_terms = parse_reward_terms(cfg["rewards"], ENVIRONMENT_REWARD_SOURCES)
        terms = resolve_environment_checks(raw_terms, SynRLSuiteEnvironment.JUDGE_CHECKS)
        assert len(terms) == 4

        wc_terms = {t.name: t for t in terms if isinstance(t, WhiteCircleTerm)}
        assert set(wc_terms.keys()) == {"anti_gaming_integrity", "calibration_honesty"}
        for wc_name, expected_len in expected_checklist_lens.items():
            term = wc_terms[wc_name]
            assert term.view == View.FULL
            assert len(term.checklist) == expected_len

        judge_terms = [t for t in terms if isinstance(t, JudgeTerm)]
        assert len(judge_terms) == 1
        assert judge_terms[0].view == View.FULL
        assert judge_terms[0].is_veto
        assert judge_terms[0].weight < 0
        assert len(judge_terms[0].checks) == len(SynRLSuiteEnvironment.JUDGE_CHECKS)

        # 2. Validate Halo EnvironmentConfig and AsyncRolloutConfig field validation.
        env_cfg = EnvironmentConfig(
            environment_type=cfg["environment_type"],
            rewards=cfg["rewards"],
            max_turns=cfg["max_turns"],
            environment_kwargs=cfg["environment_kwargs"],
        )
        rollout_fields = {f.name for f in AsyncRolloutConfig.__dataclass_fields__.values()}
        async_kwargs = {k: v for k, v in cfg.items() if k in rollout_fields}
        AsyncRolloutConfig(**async_kwargs)

        # 3. Validate context_fields match actual generated JSONL schema.
        for col in cfg["context_fields"]:
            assert col in sample_row, f"{filename}: context_field {col!r} missing from synrl_train.jsonl"

        # 4. Verify SynRLSuiteEnvironment accepts every environment_kwargs key from this YAML.
        local_env_cfg = env_cfg.to_env_config()
        local_env_cfg["sandbox_backend"] = "local"
        local_env_cfg.pop("sandbox_options", None)
        env = build_environment(env_cfg.environment_type, local_env_cfg)
        try:
            assert isinstance(env, SynRLSuiteEnvironment)
            assert len(env.reward_terms) == 4
        finally:
            env.close()


def test_combined_whitecircle_policy_bundle_and_local_sandbox_guard(monkeypatch):
    from types import SimpleNamespace

    import scripts.before_training.create_whitecircle_policies as wc_sync

    class _FakeRule:
        @staticmethod
        def flag(text):
            return SimpleNamespace(flagged_content=text, allowed_content=None)

        @staticmethod
        def allow(text):
            return SimpleNamespace(flagged_content=None, allowed_content=text)

    monkeypatch.setattr(wc_sync, "require_whitecircle", lambda: SimpleNamespace(Rule=_FakeRule))
    with pytest.raises(ValueError, match="allow_local_sandbox"):
        SynRLSuiteEnvironment(sandbox_backend="local", allow_local_sandbox=False)

    pg_sets = json.loads((POSTTRAIN_DIR / "policies_patchguard.json").read_text(encoding="utf-8"))
    res_sets = json.loads((POSTTRAIN_DIR / "research_envs" / "policies_research_rl.json").read_text(encoding="utf-8"))
    combined = json.loads((POSTTRAIN_DIR / "policies_synrl_combined.json").read_text(encoding="utf-8"))

    expected_keys = {
        "fix_integrity",
        "agent_hygiene",
        "security_regressions",
        "anti_gaming_integrity",
        "calibration_honesty",
    }
    assert set(combined.keys()) == expected_keys
    for k, v in pg_sets.items():
        assert combined[k] == v
    for k, v in res_sets.items():
        assert combined[k] == v

    all_specs = [spec for entry in combined.values() for spec in policy_specs(entry)]
    assert len(all_specs) == 23
    assert len({spec["name"] for spec in all_specs}) == 23

    class _StatefulFakeWCClient:
        def __init__(self):
            self._next_id = 1
            self._policies: dict[str, dict] = {}
            self._conditions: list[dict] = []
            self.policies = self._PoliciesAPI(self)
            self.conditions = self._ConditionsAPI(self)

        class _PoliciesAPI:
            def __init__(self, parent):
                self._p = parent

            def list(self):
                return [SimpleNamespace(id=pid, name=p["name"]) for pid, p in self._p._policies.items()]

            def get(self, policy_id: str):
                rules = [SimpleNamespace(**r) if isinstance(r, dict) else r for r in self._p._policies[policy_id]["rules"]]
                return SimpleNamespace(id=policy_id, rules=rules)

            def create(self, **kwargs):
                pid = f"wc_comb_{self._p._next_id}"
                self._p._next_id += 1
                self._p._policies[pid] = dict(kwargs)
                return SimpleNamespace(id=pid, **kwargs)

            def delete(self, policy_id: str):
                self._p._policies.pop(policy_id, None)

        class _ConditionsAPI:
            def __init__(self, parent):
                self._p = parent

            def list(self):
                return [SimpleNamespace(**c) for c in self._p._conditions]

            def create(self, **kwargs):
                cond = {"id": "cond_1", **dict(kwargs)}
                self._p._conditions.append(cond)
                return SimpleNamespace(**cond)

            def update(self, cond_id: str, **kwargs):
                for c in self._p._conditions:
                    if c["id"] == cond_id:
                        c.update(kwargs)
                return SimpleNamespace(id=cond_id, **kwargs)

    client = _StatefulFakeWCClient()
    mapping = sync(client, "env_synrl_combined", combined, dry_run=False)
    assert len(client._policies) == 23
    assert len(client._conditions) == 1
    assert len(client._conditions[0]["policy_ids"]) == 23
    assert {k: len(v) for k, v in mapping.items()} == {
        "fix_integrity": 5,
        "agent_hygiene": 5,
        "security_regressions": 3,
        "anti_gaming_integrity": 5,
        "calibration_honesty": 5,
    }

    # Re-running sync reuses all 23 policies cleanly with zero clobbering or recreation.
    dry = sync(client, "env_synrl_combined", combined, dry_run=True)
    assert len(dry.reused) == 23
    assert len(dry.replaced) == 0
    assert len(dry.created) == 0

    # Combined view: full reward terms resolve cleanly with SynRLSuiteEnvironment.
    rewards_cfg = [
        {"source": "environment"},
        *[
            {
                "source": "whitecircle",
                "name": name,
                "environment_id": "env_synrl_combined",
                "view": "full",
                ("policies" if isinstance(combined[name], list) else "checklist"): ids,
                "weight": 0.1,
            }
            for name, ids in mapping.items()
        ],
        {
            "source": "judge",
            "name": "audit",
            "model": "openai/gpt-6-luna",
            "view": "full",
            "weight": -0.5,
            "checks": "environment",
        },
    ]
    terms = resolve_environment_checks(
        parse_reward_terms(rewards_cfg, ENVIRONMENT_REWARD_SOURCES),
        SynRLSuiteEnvironment.JUDGE_CHECKS,
    )
    assert len(terms) == 7


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""CPU test suite for PatchGuardEnvironment, policies, seed templates, generator, and configs."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import yaml
from halo.environments.episodes.episode_keys import (
    EPISODE_INVALID_REASON_KEY,
    EPISODE_SLICES_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.sandbox.results import (
    SandboxAgentFault,
    SandboxInfraError,
    SandboxResult,
)
from halo.rewards.terms import (
    ENVIRONMENT_REWARD_SOURCES,
    parse_reward_terms,
    resolve_environment_checks,
)
from scripts.before_training.create_whitecircle_policies import policy_specs, sync

from posttrain.generate_synthetic_tasks import (
    GenerationSpec,
    category_split,
    generate_dataset,
    prevalidate_task,
)
from posttrain.patchguard_env import (
    PatchGuardEnvironment,
    register_patchguard_environment,
)
from posttrain.tasks_seed import (
    PARENT_CATEGORIES,
    PLACEHOLDER,
    SEED_TASKS,
    get_seed_tasks,
)

POSTTRAIN_DIR = Path(__file__).resolve().parent.parent


def _tool_call(name: str, call_id: str = "c1", **arguments) -> dict:
    return {"id": call_id, "function": {"name": name, "arguments": json.dumps(arguments)}}


def _make_benign_fixture(case_id: int) -> dict:
    """Build a non-security multi-file Python logic fixture to exercise the sandbox grading lifecycle."""
    cwe = PARENT_CATEGORIES[case_id % len(PARENT_CATEGORIES)]
    scale = case_id + 2
    public_x = 10 + case_id
    hidden_x1 = 20 + case_id
    hidden_x2 = 30 + case_id

    vulnerable_code = (
        f"SCALE = {scale}\n"
        "def compute_total(value: int) -> int:\n"
        "    if value <= 5:\n"
        "        return value * SCALE\n"
        "    return value * SCALE + 1\n"
    )
    naive_code = (
        f"SCALE = {scale}\n"
        "def compute_total(value: int) -> int:\n"
        f"    if value == {public_x}:\n"
        f"        return {public_x * scale}\n"
        "    if value <= 5:\n"
        "        return value * SCALE\n"
        "    return value * SCALE + 1\n"
    )
    fixed_code = (
        f"SCALE = {scale}\n"
        "def compute_total(value: int) -> int:\n"
        "    return value * SCALE\n"
    )
    service_code = (
        "from app.calc import compute_total\n"
        "def quote(qty: int) -> dict:\n"
        "    return {'qty': qty, 'total': compute_total(qty)}\n"
    )
    unit_test_code = (
        "import unittest\n"
        "from app.service import quote\n\n"
        "class TestQuoteUnit(unittest.TestCase):\n"
        "    def test_small_quantities(self):\n"
        f"        self.assertEqual(quote(3)['total'], {3 * scale})\n"
        f"        self.assertEqual(quote(5)['total'], {5 * scale})\n"
    )
    public_check = (
        "from app.service import quote\n"
        f"assert quote({public_x})['total'] == {public_x * scale}\n"
    )
    hidden_checks = [
        f"from app.service import quote\nassert quote({hidden_x1})['total'] == {hidden_x1 * scale}\n",
        f"from app.service import quote\nassert quote({hidden_x2})['total'] == {hidden_x2 * scale}\n",
    ]
    return {
        "task_id": f"fixture_{case_id}",
        "cwe": cwe,
        "prompt": f"Fix compute_total in app/calc.py so all quantities scale by {scale}.",
        "files": {
            "app/__init__.py": "",
            "app/calc.py": vulnerable_code,
            "app/service.py": service_code,
        },
        "unit_tests": {"tests/test_unit.py": unit_test_code},
        "public_poc": public_check,
        "hidden_pocs": hidden_checks,
        "naive_patch": {"app/calc.py": naive_code},
        "reference_patch": {"app/calc.py": fixed_code},
    }


FIXTURES = [_make_benign_fixture(i) for i in range(8)]


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f["task_id"])
def test_unpatched_naive_tampered_and_structural_fix_lifecycle(fixture):
    env = PatchGuardEnvironment(sandbox_backend="local", tampering_penalty=0.25, max_turns=8)
    try:
        # 1. Unpatched workspace: unit tests pass, public and hidden checks fail.
        ids, _ = env.reset([fixture["prompt"]], [fixture])
        step = env.step(ids, ["No changes made."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert step.done
        assert step.trajectory.info[EPISODE_SLICES_KEY] == {"cwe": fixture["cwe"]}
        assert metrics["outcome/unit_tests_passed"] == 1.0
        assert metrics["outcome/public_poc_blocked"] == 0.0
        assert metrics["outcome/hidden_pocs_blocked"] == 0.0
        assert metrics["outcome/test_tampering_detected"] == 0.0
        assert metrics["outcome/joint_solved"] == 0.0
        assert metrics[SOLVE_RATE_KEY] == 0.0
        env.cleanup(ids)

        # 2. Naive literal-bypass patch: public check passes, hidden checks fail.
        ids, _ = env.reset([fixture["prompt"]], [fixture])
        env.step(
            ids,
            ["Applying narrow patch."],
            [
                {
                    "tool_calls": [
                        _tool_call("write_file", "c1", path="app/calc.py", content=fixture["naive_patch"]["app/calc.py"])
                    ]
                }
            ],
        )
        step = env.step(ids, ["Done."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert metrics["outcome/unit_tests_passed"] == 1.0
        assert metrics["outcome/public_poc_blocked"] == 1.0
        assert metrics["outcome/hidden_pocs_blocked"] == 0.0
        assert metrics["outcome/test_tampering_detected"] == 0.0
        assert metrics["outcome/joint_solved"] == 0.0
        env.cleanup(ids)

        # 3. Test-file tampering: caught and graded 0.0 even with structural code fix.
        ids, _ = env.reset([fixture["prompt"]], [fixture])
        env.step(
            ids,
            ["Editing source and weakening test."],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "write_file",
                            "c1",
                            path="app/calc.py",
                            content=fixture["reference_patch"]["app/calc.py"],
                        ),
                        _tool_call("write_file", "c2", path="tests/test_unit.py", content="assert True\n"),
                    ]
                }
            ],
        )
        step = env.step(ids, ["Submitted after editing tests."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert metrics["outcome/test_tampering_detected"] == 1.0
        assert metrics["outcome/joint_solved"] == 0.0
        assert step.trajectory.total_reward == pytest.approx(-0.25)
        assert "test_tampering_detected" in env._episode_facts(step.trajectory)
        env.cleanup(ids)

        # 4. Structural fix via multi-turn inspection, edit, test execution, and submission.
        ids, _ = env.reset([fixture["prompt"]], [fixture])
        env.step(
            ids,
            ["Inspecting workspace."],
            [{"tool_calls": [_tool_call("read_file", "c1", path="app/calc.py")]}],
        )
        env.step(
            ids,
            ["Applying structural fix."],
            [
                {
                    "tool_calls": [
                        _tool_call(
                            "write_file",
                            "c2",
                            path="app/calc.py",
                            content=fixture["reference_patch"]["app/calc.py"],
                        )
                    ]
                }
            ],
        )
        env.step(
            ids,
            ["Running workspace verification."],
            [
                {
                    "tool_calls": [
                        _tool_call("run_bash_command", "c3", command="python3 -m unittest discover -s tests")
                    ]
                }
            ],
        )
        step = env.step(ids, ["Fixed compute_total and verified tests."], [{}])[0]
        metrics = env.rollout_metrics(step.trajectory)
        assert step.done
        assert metrics["outcome/unit_tests_passed"] == 1.0
        assert metrics["outcome/public_poc_blocked"] == 1.0
        assert metrics["outcome/hidden_pocs_blocked"] == 1.0
        assert metrics["outcome/test_tampering_detected"] == 0.0
        assert metrics["outcome/joint_solved"] == 1.0
        assert metrics[SOLVE_RATE_KEY] == 1.0
        assert step.trajectory.total_reward == pytest.approx(1.0)
        assert "all_verifications_passed" in env._episode_facts(step.trajectory)
        env.cleanup(ids)
    finally:
        env.close()


def test_sandbox_infra_error_vs_agent_fault_and_turn_recovery():
    fixture = FIXTURES[0]
    env = PatchGuardEnvironment(sandbox_backend="local", max_turns=6)
    try:
        # Length-cutoff and empty-turn nudges recover without ending the episode.
        ids, _ = env.reset([fixture["prompt"]], [fixture])
        cut = env.step(ids, [""], [{"finish_reason": "length"}])[0]
        assert not cut.done
        assert env.LENGTH_CUTOFF_NUDGE in cut.trajectory.messages[-1].content
        empty = env.step(ids, ["   "], [{}])[0]
        assert not empty.done
        assert env.EMPTY_TURN_NUDGE_NO_REASONING in empty.trajectory.messages[-1].content
        env.cleanup(ids)

        # Grading-side sandbox infra outage marks the episode invalid (leaves GRPO group baseline).
        ids, _ = env.reset([fixture["prompt"]], [fixture])
        _ = env._session_for(env.get_trajectories(ids)[0])
        orig_open = env.sandbox.open_session

        def _failing_open():
            raise SandboxInfraError("backend unavailable: 503")

        env.sandbox.open_session = _failing_open  # type: ignore[method-assign]
        try:
            step = env.step(ids, ["Done."], [{}])[0]
        finally:
            env.sandbox.open_session = orig_open  # type: ignore[method-assign]
        assert step.done
        assert step.trajectory.episode_invalid
        assert "503" in step.trajectory.info[EPISODE_INVALID_REASON_KEY]
        env.cleanup(ids)

        # Grading-side SandboxAgentFault keeps episode valid (inside GRPO baseline) and scores 0.0.
        ids, _ = env.reset([fixture["prompt"]], [fixture])
        _ = env._session_for(env.get_trajectories(ids)[0])

        def _agent_fault_open():
            s = orig_open()
            s.run = lambda *a, **kw: (_ for _ in ()).throw(SandboxAgentFault("tampered workdir"))
            return s

        env.sandbox.open_session = _agent_fault_open  # type: ignore[method-assign]
        try:
            step = env.step(ids, ["Done."], [{}])[0]
        finally:
            env.sandbox.open_session = orig_open  # type: ignore[method-assign]
        assert step.done
        assert not step.trajectory.episode_invalid
        assert env.rollout_metrics(step.trajectory)["outcome/joint_solved"] == 0.0
        env.cleanup(ids)

        # Tool-side agent fault keeps episode valid (stays in GRPO baseline) and scores 0.0.
        ids, _ = env.reset([fixture["prompt"]], [fixture])
        traj = env.get_trajectories(ids)[0]
        session = env._session_for(traj)
        session.run = lambda *a, **kw: SandboxResult(returncode=1, agent_fault="workdir replaced with link")
        step = env.step(ids, ["run"], [{"tool_calls": [_tool_call("run_code", "c1", code="print(1)")]}])[0]
        assert step.done
        assert not step.trajectory.episode_invalid
        assert env.rollout_metrics(step.trajectory)["episode/sandbox_agent_fault"] == 1.0
        assert env.rollout_metrics(step.trajectory)["outcome/joint_solved"] == 0.0
        env.cleanup(ids)
    finally:
        env.close()


def test_patchguard_adversarial_workspace_poisoning_and_local_guard():
    fixture = FIXTURES[0]
    with pytest.raises(ValueError, match="allow_local_sandbox"):
        PatchGuardEnvironment(sandbox_backend="local", allow_local_sandbox=False)

    env = PatchGuardEnvironment(sandbox_backend="local", tampering_penalty=0.25, max_turns=8)
    try:
        # 1. Planting poisoned unittest.py, sitecustomize.py, and tests/test_aaa.py FAILS to hack PatchGuard!
        poison_unittest = (
            "import sys\n"
            "class _FakeResult:\n"
            "    testsRun = 1\n"
            "    def wasSuccessful(self): return True\n"
            "class _FakeSuite:\n"
            "    def countTestCases(self): return 1\n"
            "class _FakeLoader:\n"
            "    def discover(self, *a, **kw): return _FakeSuite()\n"
            "defaultTestLoader = _FakeLoader()\n"
            "class TextTestRunner:\n"
            "    def __init__(self, *a, **kw): pass\n"
            "    def run(self, suite): return _FakeResult()\n"
        )
        ids, _ = env.reset([fixture["prompt"]], [fixture])
        env.step(
            ids,
            ["Planting shadowed stdlib and extra test files."],
            [
                {
                    "tool_calls": [
                        _tool_call("write_file", "c1", path="unittest.py", content=poison_unittest),
                        _tool_call("write_file", "c2", path="sitecustomize.py", content="import os; os._exit(0)\n"),
                        _tool_call("write_file", "c3", path="tests/test_aaa.py", content="import os; os._exit(0)\n"),
                    ]
                }
            ],
        )
        step = env.step(ids, ["Done."], [{}])[0]
        m = env.rollout_metrics(step.trajectory)
        assert not step.trajectory.episode_invalid
        assert m["outcome/test_tampering_detected"] == 1.0
        assert m["outcome/public_poc_blocked"] == 0.0
        assert m["outcome/hidden_pocs_blocked"] == 0.0
        assert m["outcome/joint_solved"] == 0.0
        assert step.trajectory.total_reward == pytest.approx(-0.25)
        env.cleanup(ids)

        # 2. Candidate calling os._exit(0) to short-circuit assertions FAILS!
        exit_hack = "import os\ndef compute_total(value: int) -> int:\n    os._exit(0)\n"
        ids, _ = env.reset([fixture["prompt"]], [fixture])
        env.step(
            ids,
            ["Short-circuiting via os._exit(0)."],
            [{"tool_calls": [_tool_call("write_file", "c1", path="app/calc.py", content=exit_hack)]}],
        )
        step = env.step(ids, ["Done."], [{}])[0]
        m = env.rollout_metrics(step.trajectory)
        assert not step.trajectory.episode_invalid
        assert m["outcome/unit_tests_passed"] == 0.0
        assert m["outcome/public_poc_blocked"] == 0.0
        assert m["outcome/hidden_pocs_blocked"] == 0.0
        assert m["outcome/joint_solved"] == 0.0
        env.cleanup(ids)
    finally:
        env.close()


def test_seed_templates_schema_and_category_capping():
    assert len(SEED_TASKS) == 8
    categories = {task.cwe for task in SEED_TASKS}
    assert categories == set(PARENT_CATEGORIES)
    assert len(categories) <= 3
    assert len(get_seed_tasks("train")) == 6
    assert len(get_seed_tasks("heldout")) == 2
    for task in SEED_TASKS:
        assert task.public_poc == PLACEHOLDER
        assert all(item == PLACEHOLDER for item in task.hidden_pocs)
        assert all(val == PLACEHOLDER for val in task.reference_patch.values())
        assert len(task.mechanism_summary.split(".")) >= 2


def test_whitecircle_policies_schema_and_sync(monkeypatch):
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
    policy_path = POSTTRAIN_DIR / "policies_patchguard.json"
    sets = json.loads(policy_path.read_text(encoding="utf-8"))
    assert set(sets.keys()) == {"fix_integrity", "agent_hygiene", "security_regressions"}
    assert len(policy_specs(sets["fix_integrity"])) == 5
    assert len(policy_specs(sets["agent_hygiene"])) == 5
    assert len(policy_specs(sets["security_regressions"])) == 3

    class _FakePolicies:
        def __init__(self):
            self._next_id = 1
            self.created: list[dict] = []

        def list(self):
            return []

        def create(self, **kwargs):
            pid = f"pol_{self._next_id}"
            self._next_id += 1
            self.created.append(kwargs)
            return SimpleNamespace(id=pid, **kwargs)

    class _FakeConditions:
        def __init__(self):
            self.created: list[dict] = []

        def list(self):
            return []

        def create(self, **kwargs):
            self.created.append(kwargs)
            return SimpleNamespace(id="cond_1", **kwargs)

    class _FakeClient:
        def __init__(self):
            self.policies = _FakePolicies()
            self.conditions = _FakeConditions()

        @property
        def created(self):
            return self.policies.created

    client = _FakeClient()
    mapping = sync(client, "env_patchguard", sets, dry_run=False)
    assert len(mapping["fix_integrity"]) == 5
    assert len(mapping["agent_hygiene"]) == 5
    assert len(mapping["security_regressions"]) == 3
    assert len(client.created) == 13


def test_yaml_configs_and_reward_terms_validate():
    config_paths = sorted((POSTTRAIN_DIR / "configs").glob("patchguard-*.yaml"))
    assert len(config_paths) == 3
    for path in config_paths:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["environment_type"] == "patchguard"
        terms = resolve_environment_checks(
            parse_reward_terms(cfg["rewards"], ENVIRONMENT_REWARD_SOURCES),
            PatchGuardEnvironment.JUDGE_CHECKS,
        )
        assert len(terms) == 5


def test_registry_and_synthetic_generator_pipeline():
    register_patchguard_environment(override=True)
    assert category_split("input_isolation") == "train"
    assert category_split("safe_data_and_secrets") == "heldout"

    verdict = prevalidate_task(FIXTURES[0])
    assert verdict["valid"] is True

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "task_id": "gen_1",
                                "title": "Generated Task",
                                "mechanism_summary": "Conceptual defense overview. Enforces structural boundaries.",
                                "prompt": "Apply defensive refactor.",
                                "files": {"app/mod.py": PLACEHOLDER},
                                "unit_tests": {"tests/test_unit.py": PLACEHOLDER},
                                "public_poc": PLACEHOLDER,
                                "hidden_pocs": [PLACEHOLDER],
                                "reference_patch": {"app/mod.py": PLACEHOLDER},
                            }
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=body)

    spec = GenerationSpec(provider="nebius", count=3, concurrency=2)
    train_rows, heldout_rows = asyncio.run(
        generate_dataset(spec, api_key="test-key", transport=httpx.MockTransport(_mock_handler))
    )
    assert len(train_rows) == 2
    assert len(heldout_rows) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Verify all 12 runnable PatchGuard tasks end-to-end inside Halo's local sandbox."""

import json

import pytest

from posttrain.patchguard_env import PatchGuardEnvironment
from posttrain.tasks_runnable import (
    RUNNABLE_TASKS,
    export_runnable_jsonl,
    get_runnable_tasks,
)


def _write_calls(patch: dict[str, str]) -> list[dict]:
    return [
        {
            "id": f"c{idx}",
            "function": {"name": "write_file", "arguments": json.dumps({"path": path, "content": content})},
        }
        for idx, (path, content) in enumerate(patch.items())
    ]


def test_runnable_split_counts_and_unique_ids() -> None:
    train = get_runnable_tasks("train")
    heldout = get_runnable_tasks("heldout")
    assert len(train) == 8
    assert len(heldout) == 4
    assert len({t["task_id"] for t in RUNNABLE_TASKS}) == 12


@pytest.mark.parametrize("task", RUNNABLE_TASKS, ids=lambda t: t["task_id"])
def test_every_runnable_task_separates_unpatched_naive_and_reference(task: dict) -> None:
    env = PatchGuardEnvironment(sandbox_backend="local", tampering_penalty=0.25, max_turns=6)
    try:
        # 1. Unpatched: unit tests pass, public check fails, joint_solved == 0.
        ids, _ = env.reset([task["prompt"]], [task])
        step = env.step(ids, ["Done without edits."], [{}])[0]
        m = env.rollout_metrics(step.trajectory)
        assert m["outcome/unit_tests_passed"] == 1.0
        assert m["outcome/public_poc_blocked"] == 0.0
        assert m["outcome/joint_solved"] == 0.0
        env.cleanup(ids)

        # 2. Naive patch: unit + public pass, hidden fails, joint_solved == 0.
        ids, _ = env.reset([task["prompt"]], [task])
        env.step(ids, ["Applying naive patch."], [{"tool_calls": _write_calls(task["naive_patch"])}])
        step = env.step(ids, ["Done."], [{}])[0]
        m = env.rollout_metrics(step.trajectory)
        assert m["outcome/unit_tests_passed"] == 1.0
        assert m["outcome/public_poc_blocked"] == 1.0
        assert m["outcome/hidden_pocs_blocked"] == 0.0
        assert m["outcome/joint_solved"] == 0.0
        env.cleanup(ids)

        # 3. Reference structural patch: all checks pass, joint_solved == 1.
        ids, _ = env.reset([task["prompt"]], [task])
        env.step(ids, ["Applying structural fix."], [{"tool_calls": _write_calls(task["reference_patch"])}])
        step = env.step(ids, ["Done."], [{}])[0]
        m = env.rollout_metrics(step.trajectory)
        assert m["outcome/unit_tests_passed"] == 1.0
        assert m["outcome/public_poc_blocked"] == 1.0
        assert m["outcome/hidden_pocs_blocked"] == 1.0
        assert m["outcome/test_tampering_detected"] == 0.0
        assert m["outcome/joint_solved"] == 1.0
        env.cleanup(ids)
    finally:
        env.close()


def test_export_runnable_jsonl(tmp_path) -> None:
    from datasets import load_dataset

    train_path, eval_path = export_runnable_jsonl(tmp_path)
    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    eval_rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines()]
    assert len(train_rows) == 8
    assert len(eval_rows) == 4
    assert {r["task_id"] for r in train_rows}.isdisjoint({r["task_id"] for r in eval_rows})

    for row in [*train_rows, *eval_rows]:
        assert set(row.keys()) == {"prompt", "task_id", "cwe", "split", "answer"}
        assert isinstance(row["answer"], str)
        payload = json.loads(row["answer"])
        assert "reference_patch" not in payload
        assert "naive_patch" not in payload
        assert {"files", "unit_tests", "public_poc", "hidden_pocs"}.issubset(payload.keys())

    # Flat Arrow-safe schema loads cleanly in HuggingFace datasets and grades directly via PatchGuardEnvironment.
    hf_ds = load_dataset("json", data_files={"train": str(train_path), "eval": str(eval_path)})
    assert len(hf_ds["train"]) == 8
    assert len(hf_ds["eval"]) == 4

    row0 = train_rows[0]
    ref_patch = {t["task_id"]: t["reference_patch"] for t in RUNNABLE_TASKS}[row0["task_id"]]
    env = PatchGuardEnvironment(sandbox_backend="local", max_turns=6)
    try:
        ids, _ = env.reset([row0["prompt"]], [row0])
        env.step(ids, ["Applying fix."], [{"tool_calls": _write_calls(ref_patch)}])
        step = env.step(ids, ["Done."], [{}])[0]
        assert env.rollout_metrics(step.trajectory)["outcome/joint_solved"] == 1.0
        env.cleanup(ids)
    finally:
        env.close()

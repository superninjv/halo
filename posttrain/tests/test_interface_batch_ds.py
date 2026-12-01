"""End-to-end strict bwrap tests for all 15 DS Batch interface tasks (3 modules x 5 langs)."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_multilang import SUPPORTED_LANGUAGES
from posttrain.rlvr.interface_batch_ds import BATCH_DS_TASKS, register_batch_ds_tasks
from posttrain.rlvr.interface_tasks import INTERFACE_CATALOG, InterfaceBenchEnv

BATCH_DS_IDS = ("min_heap_indexed", "disjoint_set_rollback", "trie_prefix_counter")


@pytest.mark.parametrize("task_id", BATCH_DS_IDS)
@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_batch_ds_reference_passes_strict_bwrap_all5(task_id: str, language: str) -> None:
    register_batch_ds_tasks()
    assert task_id in BATCH_DS_TASKS
    assert task_id in INTERFACE_CATALOG
    spec = INTERFACE_CATALOG[task_id]
    assert spec.split == "train"
    bundle = spec.bundles[language]

    env = InterfaceBenchEnv()
    task = env.make_task(task_id, language, seed=20261128)
    assert len(spec.ticket) < 350, f"Ticket too long ({len(spec.ticket)} >= 350)"
    assert len(task.prompt) < 1600, f"Prompt too long ({len(task.prompt)} >= 1600)"

    res = env.grade(task, bundle.reference_code)
    assert res.passed, f"{task_id}/{language} failed: {res.diagnostics} | {res.metrics}"
    assert res.metrics["build_warnings"] == 0, f"Reference had build warnings: {res.metrics}"
    assert res.metrics["static_warnings"] == 0, f"Reference had static warnings: {res.metrics}"
    assert res.metrics["max_nesting_depth"] <= 4, f"Reference nesting too deep: {res.metrics}"
    assert res.reward >= 0.85, f"Reward too low ({res.reward}): {res.metrics}"

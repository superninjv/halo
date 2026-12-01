"""End-to-end strict bwrap verification for Held-Out Interface Batch 2 (3 modules x 5 langs = 15 cells)."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_multilang import SUPPORTED_LANGUAGES
from posttrain.rlvr.interface_batch_heldout2 import BATCH_HELDOUT2_TASKS, register_batch_heldout2_tasks
from posttrain.rlvr.interface_tasks import INTERFACE_CATALOG, InterfaceBenchEnv

BATCH_HELDOUT2_IDS = ("topo_dag_scheduler", "consistent_hash_ring", "rle_frame_codec")


def test_batch_heldout2_registration_and_metadata() -> None:
    register_batch_heldout2_tasks()
    assert set(BATCH_HELDOUT2_TASKS) == set(BATCH_HELDOUT2_IDS)
    for task_id in BATCH_HELDOUT2_IDS:
        assert task_id in INTERFACE_CATALOG
        spec = BATCH_HELDOUT2_TASKS[task_id]
        assert spec.split == "heldout"
        assert set(spec.bundles) == set(SUPPORTED_LANGUAGES)


@pytest.mark.parametrize("task_id", BATCH_HELDOUT2_IDS)
@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_batch_heldout2_reference_passes_strict_bwrap_all5(task_id: str, language: str) -> None:
    register_batch_heldout2_tasks()
    spec = BATCH_HELDOUT2_TASKS[task_id]
    bundle = spec.bundles[language]
    env = InterfaceBenchEnv()
    task = env.make_task(task_id, language, seed=20261128)

    assert task.metadata["split"] == "heldout"
    assert len(spec.ticket) < 350, f"{task_id} ticket too long: {len(spec.ticket)}"
    assert len(task.prompt) < 1600, f"{task_id}/{language} prompt too long: {len(task.prompt)}"

    res = env.grade(task, bundle.reference_code)
    assert res.passed, f"{task_id}/{language} failed: {res.diagnostics} | {res.metrics}"
    assert res.metrics["build_warnings"] == 0, f"Reference had build warnings: {res.metrics}"
    assert res.metrics["static_warnings"] == 0, f"Reference had static warnings: {res.metrics}"
    assert res.metrics["max_nesting_depth"] <= 4, f"Reference nesting too deep: {res.metrics}"
    assert res.reward >= 0.85, f"{task_id}/{language} low reward: {res}"


def test_batch_heldout2_harnesses_reject_subtle_bugs() -> None:
    register_batch_heldout2_tasks()
    env = InterfaceBenchEnv()

    # 1. FIFO queue instead of min-heap fails lexicographical order check
    t_topo = env.make_task("topo_dag_scheduler", "python")
    fifo_bug = (
        "from collections import deque\n"
        "def schedule(n, edges):\n"
        "    adj = [[] for _ in range(n)]\n"
        "    indeg = [0] * n\n"
        "    for u, v in edges:\n"
        "        if u < 0 or u >= n or v < 0 or v >= n: return None\n"
        "        adj[u].append(v); indeg[v] += 1\n"
        "    q = deque(u for u in range(n) if indeg[u] == 0)\n"
        "    out = []\n"
        "    while q:\n"
        "        u = q.popleft(); out.append(u)\n"
        "        for v in adj[u]:\n"
        "            indeg[v] -= 1\n"
        "            if indeg[v] == 0: q.append(v)\n"
        "    return out if len(out) == n else None\n"
    )
    r_topo = env.grade(t_topo, fifo_bug)
    assert not r_topo.passed and r_topo.reward == 0.0

    # 2. Wrong hash salt fails exact routing oracle
    t_chr = env.make_task("consistent_hash_ring", "python")
    bad_hash = BATCH_HELDOUT2_TASKS["consistent_hash_ring"].bundles["python"].reference_code.replace(
        "0x9E3779B9", "0x12345678"
    )
    r_chr = env.grade(t_chr, bad_hash)
    assert not r_chr.passed and r_chr.reward == 0.0

    # 3. Decoder ignoring unknown tags / truncation fails corruption checks
    t_rle = env.make_task("rle_frame_codec", "python")
    bad_codec = (
        "def encode(src): return bytes(src)\n"
        "def decode(src): return bytes(src)\n"
    )
    r_rle = env.grade(t_rle, bad_codec)
    assert not r_rle.passed and r_rle.reward == 0.0

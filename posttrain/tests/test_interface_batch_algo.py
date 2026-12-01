"""End-to-end bwrap tests for the 15 batch_algo interface cells (3 train tasks x 5 langs)."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_multilang import SUPPORTED_LANGUAGES
from posttrain.rlvr.interface_batch_algo import BATCH_ALGO_TASKS, register_batch_algo_tasks
from posttrain.rlvr.interface_tasks import INTERFACE_CATALOG, InterfaceBenchEnv

BATCH_ALGO_IDS = ("bit_packer", "csv_row_parser", "sliding_window_extrema")


@pytest.mark.parametrize("task_id", BATCH_ALGO_IDS)
@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_batch_algo_reference_passes_strict_bwrap_all5(task_id: str, language: str) -> None:
    register_batch_algo_tasks()
    assert task_id in BATCH_ALGO_TASKS
    assert task_id in INTERFACE_CATALOG
    spec = INTERFACE_CATALOG[task_id]
    assert spec.split == "train"
    bundle = spec.bundles[language]

    env = InterfaceBenchEnv()
    task = env.make_task(task_id, language, seed=20261128)
    assert len(spec.ticket) < 350, f"Ticket too long ({len(spec.ticket)}): {task_id}"
    assert len(task.prompt) < 1600, f"Prompt too long ({len(task.prompt)}): {task_id}/{language}"

    res = env.grade(task, bundle.reference_code)
    assert res.passed, f"{task_id}/{language} failed: {res.diagnostics} | {res.metrics}"
    assert res.metrics["build_warnings"] == 0, f"Reference had build warnings: {res.metrics}"
    assert res.metrics["static_warnings"] == 0, f"Reference had static warnings: {res.metrics}"
    assert res.metrics["max_nesting_depth"] <= 4, f"Reference nesting too deep: {res.metrics}"
    assert res.reward >= 0.85, f"Reward too low ({res.reward}): {res.metrics}"


def test_batch_algo_harnesses_reject_subtle_bugs() -> None:
    register_batch_algo_tasks()
    env = InterfaceBenchEnv()

    # Python stdlib csv.reader is permissive and fails strict RFC-4180 malformed-quote checks.
    t_csv = env.make_task("csv_row_parser", "python")
    permissive_csv = (
        "import csv\n"
        "def parse_csv_row(line: str) -> list[str]:\n"
        "    if not line:\n"
        "        return []\n"
        "    return next(csv.reader([line]))\n"
    )
    r_csv = env.grade(t_csv, permissive_csv)
    assert not r_csv.passed and r_csv.reward == 0.0

    # Wrong-endian bit_packer fails explicit byte-layout check.
    t_bp = env.make_task("bit_packer", "python")
    bad_bp = (
        "class BitWriter:\n"
        "    def __init__(self) -> None: self._b = []\n"
        "    def write(self, val: int, bits: int) -> None:\n"
        "        if bits < 1 or bits > 56: raise ValueError()\n"
        "        self._b.append(0)\n"
        "    def finish(self) -> bytes: return bytes(self._b)\n"
        "class BitReader:\n"
        "    def __init__(self, data: bytes) -> None: self._d = data\n"
        "    def read(self, bits: int) -> int: return 0\n"
        "    def remaining_bits(self) -> int: return 0\n"
    )
    r_bp = env.grade(t_bp, bad_bp)
    assert not r_bp.passed and r_bp.reward == 0.0

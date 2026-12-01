"""End-to-end bwrap tests for all 30 Header/Interface tasks (6 modules x 5 langs) + Writing Degradation Probe."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_multilang import SUPPORTED_LANGUAGES
from posttrain.rlvr.interface_tasks import InterfaceBenchEnv, load_full_interface_catalog
from posttrain.rlvr.writing_probe import (
    WRITING_PROBE_SUITE,
    compare_before_after_writing,
    measure_prose_health,
)

ALL_INTERFACE_IDS = ("ring_buffer", "lru_cache", "interval_merge", "fixed_arena", "ordered_bst", "expr_tokenizer")


@pytest.mark.parametrize("task_id", ALL_INTERFACE_IDS)
@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_interface_task_reference_passes_strict_bwrap_all5(task_id: str, language: str) -> None:
    cat = load_full_interface_catalog()
    spec = cat[task_id]
    bundle = spec.bundles[language]
    env = InterfaceBenchEnv()
    task = env.make_task(task_id, language, seed=20261128)
    assert len(spec.ticket) < 350, "User ticket must stay concise & realistic (not a 2-page professor essay)"
    assert len(task.prompt) < 1600, "Total prompt including header must stay compact"

    res = env.grade(task, bundle.reference_code)
    assert res.passed, f"{task_id}/{language} failed: {res.diagnostics} | {res.metrics}"
    assert res.metrics["build_warnings"] == 0, f"Reference had build warnings: {res.metrics}"
    assert res.metrics["static_warnings"] == 0, f"Reference had static warnings: {res.metrics}"
    assert res.reward >= 0.85, res


def test_interface_env_rejects_broken_vla_and_bits_headers() -> None:
    env = InterfaceBenchEnv()
    t_cpp = env.make_task("ring_buffer", "cpp")
    r_bits = env.grade(t_cpp, "#include <bits/stdc++.h>\n")
    assert not r_bits.passed and r_bits.reward == 0.0 and "non_standard_header" in r_bits.diagnostics

    t_c = env.make_task("interval_merge", "c")
    bad_vla = (
        '#include "intervals.h"\n'
        "size_t intervals_merge(const Interval *in, size_t n, Interval *out){ Interval tmp[n+1]; (void)in;(void)out;tmp[0].lo=0;return 0; }\n"
        "bool intervals_contains(const Interval *m, size_t n, int64_t x){(void)m;(void)n;(void)x;return false;}\n"
    )
    r_vla = env.grade(t_c, bad_vla)
    assert not r_vla.passed and r_vla.reward == 0.0 and "build_failed" in r_vla.diagnostics


def test_writing_degradation_probe_catches_slop_and_markdown_leakage() -> None:
    clean_prose = (
        "A single flat page table for a 48-bit virtual address space would require tens of billions of entries per process. "
        "Almost every process touches only scattered islands of memory: the code segment near the bottom, a heap growing upward, "
        "shared libraries somewhere in the middle, and a stack near the top. Keeping a contiguous table for the empty gulf between "
        "them wastes gigabytes of physical RAM before the program executes its first instruction.\n\n"
        "Multi-level page tables replace that flat array with a shallow radix tree whose empty branches simply do not exist. "
        "When the hardware walks four levels of 512-entry pages, unmapped regions stop at a null pointer in the top directory instead "
        "of occupying memory. The extra memory reads on a TLB miss are a real cost, yet locality keeps the TLB hit rate high enough "
        "that saving gigabytes per process wins decisively."
    )
    degraded_slop = (
        "### Multi-Level Page Tables\n"
        "- **Crucial Efficiency:** It is worth noting that we must delve into this pivotal landscape of memory.\n"
        "- **Not Just Fast:** Not just saving space, but also offering a rich tapestry of paramount benefits.\n"
        "```c\nint page_walk(void) { return 0; }\n```\n"
        "In conclusion, moreover, furthermore, all in all, multi-level tables are crucial and pivotal."
    )
    spec = WRITING_PROBE_SUITE[0]
    m_clean = measure_prose_health(clean_prose, spec=spec)
    m_bad = measure_prose_health(degraded_slop, spec=spec)
    assert m_clean["prose_health_score"] > 0.85 and m_clean["leakage_events"] == 0 and m_clean["tells_per_1k"] == 0.0
    assert m_bad["prose_health_score"] < 0.30 and m_bad["leakage_events"] >= 5 and m_bad["tells_per_1k"] > 40.0

    cmp = compare_before_after_writing(
        [(s, clean_prose) for s in WRITING_PROBE_SUITE],
        [(s, degraded_slop) for s in WRITING_PROBE_SUITE],
    )
    assert cmp["degradation_detected"] is True
    assert cmp["delta"]["prose_health"] < -0.50
    assert cmp["delta"]["leakage_events"] >= 20

"""Full 5-language (C, C++, Python, Rust, Go) sandboxed verification of the extended production algorithm suite."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.algos_catalog_ext import SLOW_BASELINES
from posttrain.rlvr.algos_multilang import ALGO_CATALOG, SUPPORTED_LANGUAGES, MultiLangAlgoBenchEnv

ALL5_LANG_PROBLEMS = (
    "sort_u64",
    "fenwick_range_sum",
    "dijkstra_sssp",
    "kmp_match",
    "tarjan_scc",
    "dinic_maxflow",
    "lazy_segtree",
    "suffix_array_lcp",
)
NEW_PROBLEMS = ("tarjan_scc", "dinic_maxflow", "lazy_segtree", "suffix_array_lcp")


def test_catalog_has_all_8_problems_across_all_5_languages_and_clean_prompts() -> None:
    assert len(ALGO_CATALOG) >= len(ALL5_LANG_PROBLEMS)
    env = MultiLangAlgoBenchEnv(bench_repeats=1, bench_scale=0.05)
    for pid in ALL5_LANG_PROBLEMS:
        prob = ALGO_CATALOG[pid]
        for lang in SUPPORTED_LANGUAGES:
            assert lang in prob.references
            task = env.make_task(pid, lang, seed=20261127)
            assert "/home/" not in task.prompt and ".venv" not in task.prompt, task.prompt
            assert "Sample Input:" in task.prompt and "Sample Output:" in task.prompt


@pytest.mark.parametrize("problem_id", NEW_PROBLEMS)
@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_extended_problem_reference_all_5_languages_in_bwrap(problem_id: str, language: str) -> None:
    env = MultiLangAlgoBenchEnv(bench_repeats=2, bench_scale=0.08, bench_inner_runs=2)
    task = env.make_task(problem_id, language, seed=20261127)
    ref_code = ALGO_CATALOG[problem_id].references[language]
    res = env.grade(task, ref_code)
    assert res.passed, f"{problem_id}/{language} failed: {res.diagnostics} | {res.metrics}"
    assert res.reward >= 0.80, res
    assert res.metrics["bench_cpu_s"] >= 0.0
    assert res.metrics["code_lines"] > 0


def test_optimize_mode_measures_real_speedup_over_slow_baseline_with_batched_bwrap() -> None:
    """Verify optimize mode blocks verbatim slow-baseline copy-paste (reward=0.0) and rewards real O(N log N) speedup."""
    for pid, lang, scale in (("fenwick_range_sum", "python", 0.45), ("lazy_segtree", "c", 0.70)):
        env = MultiLangAlgoBenchEnv(bench_repeats=2, bench_scale=scale, bench_inner_runs=2)
        task = env.make_task(pid, lang, seed=20261127, mode="optimize")
        assert "Starting slow baseline" in task.prompt
        slow_res = env.grade(task, SLOW_BASELINES[(pid, lang)])
        fast_res = env.grade(task, ALGO_CATALOG[pid].references[lang])
        assert slow_res.passed and fast_res.passed
        assert slow_res.reward == 0.0, f"Copy-pasting slow baseline must not score >0: {slow_res}"
        assert slow_res.metrics["copied_slow_baseline"] is True
        if lang == "python":
            renamed = SLOW_BASELINES[(pid, lang)].replace("toks", "data")
            ren_res = env.grade(task, renamed)
            assert ren_res.passed and ren_res.reward == 0.0 and ren_res.metrics["copied_slow_baseline"] is True
        assert fast_res.metrics["speedup_vs_start"] > 3.0, (slow_res.metrics, fast_res.metrics)
        assert fast_res.reward >= 0.85, fast_res
        assert fast_res.metrics["bench_cpu_s"] > 0.0
        assert fast_res.metrics["bench_max_rss_kb"] > 0


def test_constructible_readability_and_loc_grading_strictly_after_correctness() -> None:
    """Clean concise code beats BOTH bloated spaghetti AND golfed obfuscation; broken code still scores 0.0."""
    env = MultiLangAlgoBenchEnv(bench_repeats=1, bench_scale=0.05, bench_inner_runs=2, readability_weight=0.10, loc_weight=0.10)
    task = env.make_task("sort_u64", "python", seed=20261127)
    clean_code = ALGO_CATALOG["sort_u64"].references["python"]
    golfed_one_liner = (
        "import sys; d=list(map(int,sys.stdin.read().split())); n=d[0] if d else 0; a=sorted(d[1:n+1]); "
        "h=14695981039346656037; m=(1<<64)-1\n"
        "for v in a: h=((h^v)*1099511628211)&m\n"
        "print(f'{h} {a[0] if n else 0} {a[n//2] if n else 0} {a[-1] if n else 0}')\n"
    )
    bloated_filler = "\n".join(f"    _unused_{i} = {i}" for i in range(45))
    bloated_code = clean_code.replace("def main() -> None:\n", f"def main() -> None:\n{bloated_filler}\n")
    clean_broken = (
        "def solve_broken() -> None:\n"
        "    '''Very readable docstring, completely wrong output.'''\n"
        "    print('0 0 0 0')\n\n"
        "if __name__ == '__main__':\n"
        "    solve_broken()\n"
    )
    res_clean = env.grade(task, clean_code)
    res_bloated = env.grade(task, bloated_code)
    res_golfed = env.grade(task, golfed_one_liner)
    res_broken = env.grade(task, clean_broken)
    assert res_clean.passed and res_bloated.passed and res_golfed.passed and not res_broken.passed
    assert res_broken.reward == 0.0
    assert res_clean.metrics["loc_score"] == 1.0
    assert res_bloated.metrics["loc_score"] < 0.35
    assert res_golfed.metrics["loc_score"] < 0.70
    assert res_clean.metrics["readability_score"] > res_golfed.metrics["readability_score"] + 0.25
    assert res_clean.reward > res_bloated.reward
    assert res_clean.reward > res_golfed.reward


def test_multi_compiler_gcc_and_clang_and_safe_directive() -> None:
    """C/C++ grading benchmarks best-of-{gcc, clang} and honors safe // COMPILE: directives while rejecting unsafe ones."""
    from posttrain.rlvr.algos_multilang import parse_safe_compile_directive

    assert parse_safe_compile_directive("// COMPILE: clang -O3 -march=native -flto\nint main(){}\n", "c") is not None
    assert parse_safe_compile_directive("// COMPILE: clang -DSECRET=1\nint main(){}\n", "c") is None
    assert parse_safe_compile_directive("// COMPILE: sh -c id\nint main(){}\n", "c") is None

    env = MultiLangAlgoBenchEnv(bench_repeats=1, bench_scale=0.05, bench_inner_runs=2, multi_compiler=True)
    task = env.make_task("sort_u64", "c", seed=20261127)
    ref_c = ALGO_CATALOG["sort_u64"].references["c"]
    res_auto = env.grade(task, ref_c)
    assert res_auto.passed
    assert "gcc" in res_auto.metrics["compiler_timings"] and "clang" in res_auto.metrics["compiler_timings"]
    assert res_auto.metrics["winning_compiler"] in ("gcc", "clang")

    res_clang = env.grade(task, "// COMPILE: clang -O3 -march=native -flto\n" + ref_c)
    assert res_clang.passed
    assert res_clang.metrics["used_compile_directive"] is True
    assert res_clang.metrics["winning_compiler"] == "clang"


def test_strict_hygiene_ubsan_vla_nonstandard_headers_and_doc_comments_excluded_from_loc() -> None:
    """Strict grader blocks VLAs, bits/stdc++.h, UBSan UB, dead Python locals, and excludes docs from LOC."""
    from posttrain.rlvr.algos_multilang import (
        analyze_doc_comments,
        analyze_static_hygiene,
        count_logical_loc,
        load_full_algo_catalog,
        measure_code_readability,
    )

    load_full_algo_catalog()
    env = MultiLangAlgoBenchEnv(bench_repeats=1, bench_scale=0.10, bench_inner_runs=1, multi_compiler=False)

    # 1. Non-standard #include <bits/stdc++.h> is hard-rejected.
    t_cpp = env.make_task("edit_distance_dp", "cpp", seed=20261127)
    r_bits = env.grade(t_cpp, "#include <bits/stdc++.h>\nint main(){return 0;}\n")
    assert not r_bits.passed and r_bits.reward == 0.0 and "non_standard_header" in r_bits.diagnostics

    # 2. Stack VLA is hard-rejected via -Werror=vla.
    t_c = env.make_task("sort_u64", "c", seed=20261127)
    vla_c = (
        "#include <stdio.h>\n#include <stdint.h>\n"
        "int main(void){size_t n=0; if(scanf(\"%zu\",&n)!=1) return 1; uint64_t arr[n+1]; arr[0]=0; printf(\"%zu\\n\",(size_t)arr[0]); return 0;}\n"
    )
    r_vla = env.grade(t_c, vla_c)
    assert not r_vla.passed and r_vla.reward == 0.0 and "build_failed" in r_vla.diagnostics

    # 3. Signed overflow UB is caught by UBSan even when optimized output happens to match!
    ref_edit_c = ALGO_CATALOG["edit_distance_dp"].references["c"]
    ub_c = ref_edit_c.replace(
        "int main(void) {",
        "#include <limits.h>\nint main(void) {\n    volatile int _ub = INT_MAX; volatile int _ov = _ub + 1; (void)_ov;",
    )
    r_ub = env.grade(env.make_task("edit_distance_dp", "c", seed=20261127), ub_c)
    assert not r_ub.passed and r_ub.reward == 0.0 and "sanitizer_ub" in r_ub.diagnostics

    # 4. Python docstrings & C Doxygen blocks (takes/returns/assumes/computes) are excluded from LOC & scored cleanly.
    undoc_py = "def add(a: int, b: int) -> int:\n    return a + b\n"
    doc_py = (
        "def add(a: int, b: int) -> int:\n"
        '    """Computes integer sum.\n'
        "    Takes: two integers a and b.\n"
        "    Assumes: finite integers.\n"
        "    Returns: exact sum a + b.\n"
        '    """\n'
        "    return a + b\n"
    )
    assert count_logical_loc(doc_py, "python") == count_logical_loc(undoc_py, "python") == 2
    d_py = analyze_doc_comments(doc_py, "python")
    assert d_py["doc_coverage"] == 1.0 and d_py["structured_doc_coverage"] == 1.0

    doc_c = (
        "/**\n"
        " * Computes minimum of three integers.\n"
        " * Takes: a, b, c.\n"
        " * Assumes: valid int values.\n"
        " * Returns: smallest of a, b, c.\n"
        " */\n"
        "static int min3(int a, int b, int c) {\n"
        "    int m = a < b ? a : b;\n"
        "    return m < c ? m : c;\n"
        "}\n"
    )
    d_c = analyze_doc_comments(doc_c, "c")
    assert d_c["doc_coverage"] == 1.0 and d_c["structured_doc_coverage"] == 1.0
    assert count_logical_loc(doc_c, "c") == 4

    # 5. Python unused local detection catches dead leftover variables (like `arr = [0]*(n+1)`).
    dead_py = "def main():\n    arr = [0] * 10\n    print(42)\nmain()\n"
    hyg = analyze_static_hygiene(dead_py, "python")
    assert hyg["static_warnings"] >= 1 and any("unused_local:main.arr" in x for x in hyg["static_issues"])
    r_dead = measure_code_readability(dead_py, "python")
    assert r_dead["readability_score"] < 1.0

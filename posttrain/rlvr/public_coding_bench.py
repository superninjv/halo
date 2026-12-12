"""Public Competitive Coding RLVR Grader & Scalable HF Dataset Loaders (21K+ MIT / CC-BY-4.0 Tasks).

Connects our hardened ``bwrap`` 5-language compiler/runner (C, C++, Python, Rust, Go) directly to
massive license-verified public coding benchmarks:
- ``likaixin/TACO-verified`` (MIT, 12,898 verified problems; stdio + fn_name suites + difficulty tags)
- ``open-r1/codeforces`` ``verifiable`` config (CC-BY-4.0, 8,338 problems rated 800..3500 with
  official tests AND custom Python ``generated_checker`` judges for multi-answer problems)

Enforces strict eval decontamination (blocks LiveCodeBench, HumanEval, MBPP, SWE-bench, Project Euler),
ICPC/Codeforces whitespace normalization, sandboxed custom-checker execution, time/memory limits,
and post-correctness constructible readability scoring.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Sequence
from typing import Any

from .algos_multilang import (
    _clean_display_cmd,
    measure_code_readability,
    resolve_best_compiler,
)
from .common import (
    ControlCase,
    ControlReport,
    DecontamIndex,
    GradeOutcome,
    SandboxRunner,
    TaskSpec,
    verify_controls,
)

HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
_EVAL_CONTAM_RE = re.compile(
    r"livecodebench|humaneval|\bmbpp\b|swe[-_ ]?bench|olympiadbench|matharena|project[_ ]?euler",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class CodingTestCase:
    """One verified stdin/stdout or functional-call test case."""

    stdin_text: str
    expected_stdout: str
    fn_args: list[Any] | None = None
    fn_expected: Any = None


@dataclasses.dataclass(frozen=True)
class PublicCodingProblem:
    """Canonical schema for one public competitive/algorithmic coding task (TACO, Codeforces, etc.)."""

    problem_id: str
    source: str  # e.g. "likaixin/TACO-verified" or "open-r1/codeforces"
    license: str  # e.g. "MIT" or "CC-BY-4.0"
    title: str
    statement: str
    tests: tuple[CodingTestCase, ...]
    input_mode: str = "stdio"  # "stdio" or "fn_name"
    fn_name: str | None = None
    starter_code: str = ""
    difficulty: str = ""
    rating: int | None = None
    tags: tuple[str, ...] = ()
    time_limit_s: float = 2.0
    memory_limit_mb: int = 512
    custom_checker_py: str | None = None
    reference_solution: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> PublicCodingProblem:
        tests = tuple(CodingTestCase(**tc) for tc in data["tests"])
        return cls(
            problem_id=str(data["problem_id"]),
            source=str(data["source"]),
            license=str(data["license"]),
            title=str(data["title"]),
            statement=str(data["statement"]),
            tests=tests,
            input_mode=str(data.get("input_mode", "stdio")),
            fn_name=data.get("fn_name"),
            starter_code=str(data.get("starter_code", "")),
            difficulty=str(data.get("difficulty", "")),
            rating=data.get("rating"),
            tags=tuple(data.get("tags", ())),
            time_limit_s=float(data.get("time_limit_s", 2.0)),
            memory_limit_mb=int(data.get("memory_limit_mb", 512)),
            custom_checker_py=data.get("custom_checker_py"),
            reference_solution=data.get("reference_solution"),
        )


def _select_tests(cases: Sequence[CodingTestCase], limit: int) -> tuple[CodingTestCase, ...]:
    """Spread a limited budget across distinct cases, not just the sample-heavy prefix."""
    if limit <= 0:
        return ()
    if len(cases) <= limit:
        return tuple(cases)
    distinct = {}
    for case in cases:
        key = (
            (case.stdin_text, case.expected_stdout)
            if case.fn_args is None
            else json.dumps((case.fn_args, case.fn_expected), sort_keys=True)
        )
        distinct.setdefault(key, case)
    tests = tuple(distinct.values())
    if len(tests) <= limit:
        return tests
    if limit == 1:
        return tests[-1:]
    return tuple(tests[i * (len(tests) - 1) // (limit - 1)] for i in range(limit))


def _matches_return(actual: Any, expected: Any) -> bool:
    """Compare JSON values without treating booleans as 0/1 or unwrapping lists."""
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            _matches_return(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            _matches_return(actual[k], v) for k, v in expected.items()
        )
    return isinstance(actual, bool) == isinstance(expected, bool) and actual == expected


def normalize_icpc_output(text: str) -> str:
    """Standard ICPC/Codeforces output normalization: CRLF -> LF, strip trailing line spaces & blank tail."""
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def _hf_fetch_rows(dataset: str, config: str, split: str, *, offset: int, length: int, timeout_s: float = 15.0) -> list[dict[str, Any]]:
    url = (
        f"{HF_ROWS_API}?dataset={urllib.parse.quote(dataset)}"
        f"&config={urllib.parse.quote(config)}"
        f"&split={urllib.parse.quote(split)}"
        f"&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "synHalo1-rlvr/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return [item["row"] for item in payload.get("rows", [])]


def parse_taco_verified_row(row: dict[str, Any], *, max_tests: int = 24) -> PublicCodingProblem | None:
    """Parse one row from ``likaixin/TACO-verified`` (MIT) into a ``PublicCodingProblem``."""
    question = str(row.get("question") or "").strip()
    if not question or _EVAL_CONTAM_RE.search(question):
        return None
    raw_io = row.get("input_output")
    if not raw_io:
        return None
    try:
        io_obj = json.loads(raw_io) if isinstance(raw_io, str) else raw_io
    except (ValueError, TypeError):
        return None
    if not isinstance(io_obj, dict) or max_tests <= 0:
        return None
    inputs = io_obj.get("inputs")
    outputs = io_obj.get("outputs")
    if not isinstance(inputs, list) or not isinstance(outputs, list) or not inputs or len(inputs) != len(outputs):
        return None
    fn_name = io_obj.get("fn_name")
    cases: list[CodingTestCase] = []
    for inp, out in zip(inputs, outputs, strict=True):
        if fn_name:
            if not isinstance(inp, list):
                inp = [inp]
            cases.append(CodingTestCase(stdin_text="", expected_stdout="", fn_args=inp, fn_expected=out))
        else:
            in_s = "\n".join(str(x) for x in inp) if isinstance(inp, list) else str(inp)
            out_s = "\n".join(str(x) for x in out) if isinstance(out, list) else str(out)
            cases.append(CodingTestCase(stdin_text=in_s, expected_stdout=out_s))
    sols = row.get("solutions") or []
    ref_sol = str(sols[0]) if sols and isinstance(sols[0], str) else None
    raw_tags = row.get("tags") or ""
    tags: tuple[str, ...] = ()
    if isinstance(raw_tags, list):
        tags = tuple(str(t) for t in raw_tags)
    elif isinstance(raw_tags, str) and raw_tags.startswith("["):
        try:
            tags = tuple(str(t) for t in json.loads(raw_tags.replace("'", '"')))
        except ValueError:
            tags = (raw_tags,)
    pid = f"taco_verified:{row.get('id', 'unknown')}"
    return PublicCodingProblem(
        problem_id=pid,
        source="likaixin/TACO-verified",
        license="MIT",
        title=str(row.get("name") or pid),
        statement=question,
        tests=_select_tests(cases, max_tests),
        input_mode="fn_name" if fn_name else "stdio",
        fn_name=str(fn_name) if fn_name else None,
        starter_code=str(row.get("starter_code") or ""),
        difficulty=str(row.get("difficulty") or ""),
        tags=tags,
        time_limit_s=3.0,
        memory_limit_mb=512,
        reference_solution=ref_sol,
    )


def parse_codeforces_row(row: dict[str, Any], *, max_tests: int = 24) -> PublicCodingProblem | None:
    """Parse one row from ``open-r1/codeforces`` ``verifiable`` split (CC-BY-4.0)."""
    if max_tests <= 0 or not row.get("executable", True):
        return None
    if str(row.get("input_mode") or "stdio") != "stdio":
        return None
    desc = str(row.get("description") or "").strip()
    if not desc or _EVAL_CONTAM_RE.search(desc):
        return None
    in_fmt = str(row.get("input_format") or "").strip()
    out_fmt = str(row.get("output_format") or "").strip()
    note = str(row.get("note") or "").strip()
    full_stmt = desc
    if in_fmt:
        full_stmt += f"\n\nInput Format:\n{in_fmt}"
    if out_fmt:
        full_stmt += f"\n\nOutput Format:\n{out_fmt}"
    if note:
        full_stmt += f"\n\nNote:\n{note}"

    raw_tests = list(row.get("official_tests") or [])
    if not raw_tests:
        raw_tests = list(row.get("examples") or [])
    cases: list[CodingTestCase] = []
    for t in raw_tests:
        if not isinstance(t, dict):
            continue
        inp = t.get("input")
        out = t.get("output")
        if inp is None or out is None:
            continue
        cases.append(CodingTestCase(stdin_text=str(inp), expected_stdout=str(out)))
    if not cases:
        return None
    checker = row.get("generated_checker")
    checker_s = str(checker).strip() if isinstance(checker, str) and checker.strip() else None
    rating_val = row.get("rating")
    rating_int = int(rating_val) if isinstance(rating_val, (int, float)) else None
    return PublicCodingProblem(
        problem_id=f"codeforces:{row.get('id', 'unknown')}",
        source="open-r1/codeforces",
        license="CC-BY-4.0",
        title=str(row.get("title") or row.get("id") or "codeforces"),
        statement=full_stmt,
        tests=_select_tests(cases, max_tests),
        input_mode="stdio",
        difficulty=f"CF-{rating_int}" if rating_int is not None else "",
        rating=rating_int,
        tags=tuple(str(t) for t in (row.get("tags") or ())),
        time_limit_s=max(1.0, min(6.0, float(row.get("time_limit") or 2.0))),
        memory_limit_mb=max(256, min(1024, int(row.get("memory_limit") or 512))),
        custom_checker_py=checker_s,
    )


def fetch_public_coding_problems(
    *,
    source: str = "taco_verified",
    limit: int = 50,
    offset: int = 0,
    difficulties: Sequence[str] | None = None,
    min_rating: int | None = None,
    max_tests: int = 20,
    decontam: DecontamIndex | None = None,
) -> list[PublicCodingProblem]:
    """Stream license-clean competitive coding problems from HuggingFace without an API token."""
    out: list[PublicCodingProblem] = []
    cur_off = offset
    page_size = min(40, max(10, limit * 2))
    diff_set = {d.upper() for d in difficulties} if difficulties else None
    scanned = 0
    max_scan = max(limit * 8, 120)

    while len(out) < limit and scanned < max_scan:
        if source == "taco_verified":
            rows = _hf_fetch_rows("likaixin/TACO-verified", "default", "train", offset=cur_off, length=page_size)
        elif source == "codeforces":
            rows = _hf_fetch_rows("open-r1/codeforces", "verifiable", "train", offset=cur_off, length=page_size)
        else:
            raise ValueError(f"Unsupported public coding source {source!r}; use 'taco_verified' or 'codeforces'")
        if not rows:
            break
        cur_off += len(rows)
        scanned += len(rows)
        for r in rows:
            prob = parse_taco_verified_row(r, max_tests=max_tests) if source == "taco_verified" else parse_codeforces_row(r, max_tests=max_tests)
            if prob is None:
                continue
            if diff_set and prob.difficulty.upper() not in diff_set:
                continue
            if min_rating is not None and (prob.rating is None or prob.rating < min_rating):
                continue
            if decontam is not None:
                hit, _ = decontam.is_contaminated(prob.problem_id, prob.statement)
                if hit:
                    continue
            out.append(prob)
            if len(out) >= limit:
                break
    return out


def save_problems_jsonl(problems: Sequence[PublicCodingProblem], path: pathlib.Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for p in problems:
            fh.write(json.dumps(p.to_json_dict(), ensure_ascii=False) + "\n")
    return len(problems)


def load_problems_jsonl(path: pathlib.Path) -> list[PublicCodingProblem]:
    out: list[PublicCodingProblem] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                out.append(PublicCodingProblem.from_json_dict(json.loads(ln)))
    return out


class PublicCompetitiveCodingEnv:
    """Sandboxed 5-language RLVR verifier for TACO-verified (12.9K MIT) & Codeforces (8.3K CC-BY-4.0)."""

    def __init__(
        self,
        *,
        runner: SandboxRunner | None = None,
        build_timeout_s: float = 30.0,
        readability_weight: float = 0.10,
        max_tests_per_grade: int = 24,
    ) -> None:
        self.runner = runner or SandboxRunner()
        self.build_timeout_s = build_timeout_s
        self.readability_weight = max(0.0, min(0.20, readability_weight))
        self.max_tests_per_grade = max(1, max_tests_per_grade)

    def make_task(self, problem: PublicCodingProblem, language: str = "python") -> TaskSpec:
        lang = language.lower().strip()
        if problem.input_mode == "fn_name" and lang != "python":
            raise ValueError("fn_name functional problems currently require language='python'")
        spec = resolve_best_compiler(lang)
        sample_block = ""
        if problem.input_mode == "stdio" and problem.tests:
            t0 = problem.tests[0]
            sample_block = (
                f"\n\nSample Input:\n```\n{t0.stdin_text.strip()[:500]}\n```\n"
                f"Sample Output:\n```\n{t0.expected_stdout.strip()[:500]}\n```"
            )
        starter = f"\n\nStarter Code:\n```{lang}\n{problem.starter_code}\n```" if problem.starter_code else ""
        io_instr = (
            f"Implement the function `{problem.fn_name}` in Python (`{spec.source_name}`)."
            if problem.input_mode == "fn_name"
            else f"Write a complete **{lang.upper()}** program (`{spec.source_name}`) reading stdin and writing stdout (`{_clean_display_cmd(spec)}`)."
        )
        prompt = (
            f"Solve `{problem.title}` [{problem.difficulty or problem.source}] (time limit {problem.time_limit_s:.1f}s).\n\n"
            f"{problem.statement}{sample_block}{starter}\n\n"
            f"{io_instr} Output ONE fenced `{lang}` code block. "
            f"Graded strictly on 100% pass across all hidden tests inside an isolated sandbox."
        )
        return TaskSpec(
            task_id=f"public_coding:{problem.problem_id}:{lang}",
            family="public_coding_bench",
            prompt=prompt,
            metadata={"problem_id": problem.problem_id, "language": lang, "source": problem.source, "license": problem.license},
            corpus_source=f"public:{problem.source} ({problem.license})",
        )

    def _run_custom_checker(
        self,
        wd: pathlib.Path,
        checker_src: str,
        inp_text: str,
        expected_out: str,
        cand_out: str,
    ) -> tuple[bool, str]:
        """Run a Codeforces-style ``generated_checker(input_path, output_path, submission_path)`` inside bwrap."""
        (wd / "_chk_in.txt").write_text(inp_text, encoding="utf-8")
        (wd / "_chk_exp.txt").write_text(expected_out, encoding="utf-8")
        (wd / "_chk_sub.txt").write_text(cand_out, encoding="utf-8")
        # Import the callable without also executing the checker's command-line entry point.
        (wd / "_checker.py").write_text(checker_src, encoding="utf-8")
        wrapper = (
            "from _checker import main\n"
            "res = main('_chk_in.txt', '_chk_exp.txt', '_chk_sub.txt')\n"
            "if isinstance(res, tuple):\n"
            "    res = res[0] if res else False\n"
            "if isinstance(res, (bool, int, float)):\n"
            "    print('AC' if res == 1 else 'WA')\n"
            "elif res is not None:\n"
            "    print(res if isinstance(res, str) else 'WA')\n"
        )
        (wd / "_checker_driver.py").write_text(wrapper, encoding="utf-8")
        py_spec = resolve_best_compiler("python")
        chk_res = self.runner.run(
            (py_spec.run_argv[0], "-s", "-E", "_checker_driver.py"),
            workdir=wd,
            timeout_s=3.0,
            mem_limit_mb=512,
            pin_core=True,
            writable_workdir=False,
        )
        if chk_res.timed_out:
            return False, "custom_checker_timeout"
        out_txt = (chk_res.stdout + chk_res.stderr).decode("utf-8", errors="replace").strip()
        if chk_res.returncode != 0:
            return False, f"custom_checker_rejected (rc={chk_res.returncode}): {out_txt[:160]}"
        # Some checkers print rather than return their verdict. Silence is not acceptance.
        verdict = chk_res.stdout.decode("utf-8", errors="replace").strip().lower()
        if chk_res.output_limit_exceeded or verdict not in ("1", "1.0", "true", "ok", "ac", "accepted"):
            return False, f"custom_checker_rejected: {out_txt[:160]}"
        return True, "ok"

    def grade(self, problem: PublicCodingProblem, source_code: str, *, language: str = "python") -> GradeOutcome:
        lang = language.lower().strip()
        spec = resolve_best_compiler(lang)
        tests = _select_tests(problem.tests, self.max_tests_per_grade)
        task_id = f"public_coding:{problem.problem_id}:{lang}"
        if not tests:
            return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="empty test suite")

        with tempfile.TemporaryDirectory(prefix=f"rlvr_pubcode_{lang}_") as tmp:
            wd = pathlib.Path(tmp)
            (wd / spec.source_name).write_text(source_code, encoding="utf-8")
            env_map = dict(spec.env_overrides)

            build_s = 0.0
            build_warnings = 0
            if spec.compile_argv is not None:
                bres = self.runner.run(
                    spec.compile_argv,
                    workdir=wd,
                    timeout_s=self.build_timeout_s,
                    mem_limit_mb=2048,
                    env=env_map,
                    pin_core=True,
                )
                build_s = bres.wall_s
                b_err = bres.stderr.decode("utf-8", errors="replace")
                build_warnings = sum(1 for ln in b_err.splitlines() if "warning:" in ln.lower())
                if bres.timed_out or bres.returncode != 0:
                    return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics=f"build_failed rc={bres.returncode}: {b_err[:400]}")

            passed_cnt = 0
            total_wall = 0.0
            total_cpu = 0.0
            peak_rss_kb = 0
            first_failure = ""

            if problem.input_mode == "fn_name":
                assert problem.fn_name is not None
                driver = (
                    "import json, sys, solve\n"
                    f"fn = getattr(solve, {problem.fn_name!r}, None)\n"
                    "if fn is None and hasattr(solve, 'Solution'):\n"
                    f"    fn = getattr(solve.Solution(), {problem.fn_name!r}, None)\n"
                    "if fn is None:\n"
                    f"    raise AttributeError('Missing function {problem.fn_name}')\n"
                    "args = json.loads(sys.stdin.read())\n"
                    "res = fn(*args)\n"
                    "sys.stdout.write(json.dumps(res))\n"
                )
                (wd / "_fn_driver.py").write_text(driver, encoding="utf-8")
                run_argv = (spec.run_argv[0], "-s", "-E", "_fn_driver.py")
                for idx, tc in enumerate(tests):
                    res = self.runner.run(
                        run_argv,
                        workdir=wd,
                        stdin_bytes=json.dumps(tc.fn_args or []).encode("utf-8"),
                        timeout_s=problem.time_limit_s,
                        mem_limit_mb=problem.memory_limit_mb,
                        env=env_map,
                        pin_core=True,
                        writable_workdir=False,
                        measure_rusage=True,
                    )
                    total_wall += res.wall_s
                    total_cpu += res.cpu_s
                    peak_rss_kb = max(peak_rss_kb, res.max_rss_kb)
                    if res.output_limit_exceeded:
                        first_failure = first_failure or f"case {idx} output_limit_exceeded"
                        continue
                    if res.timed_out or res.returncode != 0:
                        err = res.stderr.decode("utf-8", errors="replace")[:200]
                        first_failure = first_failure or f"case {idx} runtime_err rc={res.returncode}: {err}"
                        continue
                    try:
                        actual_val = json.loads(res.stdout.decode("utf-8", errors="replace"))
                    except ValueError:
                        first_failure = first_failure or f"case {idx} non-JSON return"
                        continue
                    if _matches_return(actual_val, tc.fn_expected):
                        passed_cnt += 1
                    else:
                        first_failure = first_failure or f"case {idx}: got {actual_val!r} != {tc.fn_expected!r}"
            else:
                for idx, tc in enumerate(tests):
                    res = self.runner.run(
                        spec.run_argv,
                        workdir=wd,
                        stdin_bytes=tc.stdin_text.encode("utf-8"),
                        timeout_s=problem.time_limit_s,
                        mem_limit_mb=problem.memory_limit_mb,
                        env=env_map,
                        pin_core=True,
                        writable_workdir=False,
                        measure_rusage=True,
                    )
                    total_wall += res.wall_s
                    total_cpu += res.cpu_s
                    peak_rss_kb = max(peak_rss_kb, res.max_rss_kb)
                    if res.timed_out:
                        first_failure = first_failure or f"case {idx} TLE (>{problem.time_limit_s}s)"
                        break
                    if res.returncode != 0:
                        err = res.stderr.decode("utf-8", errors="replace")[:200]
                        first_failure = first_failure or f"case {idx} RE rc={res.returncode}: {err}"
                        break
                    if res.output_limit_exceeded:
                        first_failure = f"case {idx} output_limit_exceeded"
                        break
                    raw_out = res.stdout.decode("utf-8", errors="replace")
                    if problem.custom_checker_py:
                        ok_chk, chk_msg = self._run_custom_checker(wd, problem.custom_checker_py, tc.stdin_text, tc.expected_stdout, raw_out)
                        if ok_chk:
                            passed_cnt += 1
                        else:
                            first_failure = first_failure or f"case {idx} {chk_msg}"
                            break
                    else:
                        if normalize_icpc_output(raw_out) == normalize_icpc_output(tc.expected_stdout):
                            passed_cnt += 1
                        else:
                            first_failure = first_failure or (
                                f"case {idx} WA: got {normalize_icpc_output(raw_out)[:80]!r} != {normalize_icpc_output(tc.expected_stdout)[:80]!r}"
                            )
                            break

            all_passed = passed_cnt == len(tests)
            read_stats = measure_code_readability(source_code, lang, build_warnings=build_warnings)
            if not all_passed:
                reward = 0.0
            else:
                reward = round((1.0 - self.readability_weight) + self.readability_weight * float(read_stats["readability_score"]), 6)
            return GradeOutcome(
                task_id=task_id,
                passed=all_passed,
                reward=reward,
                metrics={
                    "passed_tests": passed_cnt,
                    "total_tests": len(tests),
                    "build_s": round(build_s, 4),
                    "total_wall_s": round(total_wall, 5),
                    "total_cpu_s": round(total_cpu, 5),
                    "max_rss_kb": peak_rss_kb,
                    "language": lang,
                    "source": problem.source,
                    "license": problem.license,
                    "rating": problem.rating,
                    **read_stats,
                },
                diagnostics="ok" if all_passed else first_failure,
            )

    def run_planted_controls(self) -> ControlReport:
        """Verify stdio exact, fn_name functional, and custom-checker multi-answer grading inside bwrap."""
        # 1. Standard stdio problem
        stdio_prob = PublicCodingProblem(
            problem_id="ctrl:stdio_twosum_count",
            source="synthetic:control",
            license="MIT",
            title="Pair Sum Count",
            statement="Read N T then N ints. Count pairs (i < j) with a[i] + a[j] == T.",
            tests=(
                CodingTestCase("4 5\n1 2 3 4\n", "2\n"),
                CodingTestCase("5 6\n3 3 3 3 3\n", "10\n"),
            ),
        )
        # 2. Functional fn_name problem
        fn_prob = PublicCodingProblem(
            problem_id="ctrl:fn_two_sum",
            source="synthetic:control",
            license="MIT",
            title="Two Sum Indices",
            statement="Return [i, j] with nums[i] + nums[j] == target.",
            input_mode="fn_name",
            fn_name="twoSum",
            tests=(
                CodingTestCase("", "", fn_args=[[2, 7, 11, 15], 9], fn_expected=[0, 1]),
                CodingTestCase("", "", fn_args=[[3, 2, 4], 6], fn_expected=[1, 2]),
            ),
        )
        # 3. Custom Codeforces-style checker accepting ANY valid partition of N into 2 distinct positive ints
        checker_src = (
            "def main(in_p, exp_p, sub_p):\n"
            "    n = int(open(in_p).read().strip())\n"
            "    parts = [int(x) for x in open(sub_p).read().split()]\n"
            "    return len(parts) == 2 and parts[0] > 0 and parts[1] > 0 and parts[0] != parts[1] and sum(parts) == n\n"
        )
        chk_prob = PublicCodingProblem(
            problem_id="ctrl:cf_custom_checker",
            source="synthetic:control",
            license="CC-BY-4.0",
            title="Distinct Positive Pair",
            statement="Read N >= 3. Output ANY two distinct positive integers summing to N.",
            tests=(CodingTestCase("10\n", "1 9\n"), CodingTestCase("7\n", "1 6\n")),
            custom_checker_py=checker_src,
        )

        good_stdio = (
            "import collections, sys\n"
            "def main() -> None:\n"
            "    d = [int(x) for x in sys.stdin.read().split()]\n"
            "    n, t = d[0], d[1]; seen = collections.Counter(); ans = 0\n"
            "    for x in d[2:2+n]: ans += seen[t - x]; seen[x] += 1\n"
            "    print(ans)\n"
            "if __name__ == '__main__': main()\n"
        )
        good_fn = (
            "def twoSum(nums, target):\n"
            "    pos = {}\n"
            "    for i, x in enumerate(nums):\n"
            "        if target - x in pos: return [pos[target - x], i]\n"
            "        pos[x] = i\n"
        )
        # Prints (2, N-2), DIFFERENT from expected_stdout '1 N-1', proving custom checker works!
        good_alt_chk = "import sys\nn = int(sys.stdin.read().strip())\nprint(2, n - 2)\n"
        bad_chk = "import sys\nn = int(sys.stdin.read().strip())\nprint(n // 2, n // 2)\n"

        controls = [
            ControlCase(name="stdio:good_python", submission=(stdio_prob, good_stdio, "python"), expect_passed=True, min_reward=0.90),
            ControlCase(name="stdio:wrong_python", submission=(stdio_prob, "print(0)\n", "python"), expect_passed=False, max_reward=0.0),
            ControlCase(name="fn_name:good_python", submission=(fn_prob, good_fn, "python"), expect_passed=True, min_reward=0.90),
            ControlCase(name="fn_name:wrong_python", submission=(fn_prob, "def twoSum(a, t): return [0, 0]\n", "python"), expect_passed=False, max_reward=0.0),
            ControlCase(name="custom_checker:alt_valid", submission=(chk_prob, good_alt_chk, "python"), expect_passed=True, min_reward=0.90),
            ControlCase(name="custom_checker:invalid_equal", submission=(chk_prob, bad_chk, "python"), expect_passed=False, max_reward=0.0),
        ]
        return verify_controls("public_coding_bench", lambda item: self.grade(item[0], item[1], language=item[2]), controls)


__all__ = [
    "CodingTestCase",
    "PublicCodingProblem",
    "PublicCompetitiveCodingEnv",
    "fetch_public_coding_problems",
    "load_problems_jsonl",
    "normalize_icpc_output",
    "parse_codeforces_row",
    "parse_taco_verified_row",
    "save_problems_jsonl",
]

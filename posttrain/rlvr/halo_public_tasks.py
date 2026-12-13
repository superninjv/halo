"""Deterministic public task splits and CPU grading for the Halo Box-12 runner."""

import hashlib
import json
import os
import re
import resource
import shlex
import sys
import time
import unicodedata
from functools import cache

from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox, SandboxInfraError

from . import algos_multilang as algorithms
from . import interface_tasks as interfaces
from .common import SandboxRun, _runtime, extract_code_block
from .exec_task import make_case
from .interface_tasks_heldout import HELDOUT_INTERFACE_TASKS

_ALGO = "algos_multilang"
_INTERFACE = "interface_tasks"
_EXEC = "exec_task"
_BIASBENCH = "biasbench"
_LLM_RESEARCH = "llm_research_eng"
# The interface suite fixes these problem families' split, even when the API differs.
_INTERFACE_FAMILIES = {
    "dsu_rollback": "disjoint_set_rollback",
    "interval_union_stab": "interval_merge",
    "lru_cache_sim": "lru_cache",
    "monotonic_sliding_minmax": "sliding_window_extrema",
    "pratt_expr_eval": "expr_tokenizer",
    "token_bucket_limiter": "rate_limiter_token",
}
# Roughly match the number of code tasks, alternating file and mapping lookups.
_EXEC_COUNTS = {"train": 128, "eval": 32}
# Require high five-gram similarity because the suites share compiler instructions.
_NEAR_DUPLICATE_JACCARD = 0.85


class _ToolchainBox(RootlessBwrapSandbox):
    """Keep the sandbox's cgroup, namespace and capture limits for arbitrary compiler argv."""

    def __init__(self, mem_limit_mb, writable):
        self.writable = writable
        super().__init__(mem_limit_mb=mem_limit_mb)

    def _build_argv(self, workdir, inner_argv):
        cmd = super()._build_argv(workdir, inner_argv)
        bind = cmd.index("--bind")
        if not self.writable:
            cmd[bind] = "--ro-bind"
        for tool in ("rustc", "go"):
            if tool in inner_argv:
                env = {"HOME": "/tmp", "TMPDIR": "/tmp"}
                mounts = _runtime((tool,), env)
                flags = []
                for path in mounts:
                    if os.path.exists(path):
                        flags.extend(("--ro-bind", path, path))
                for key, val in env.items():
                    if key not in ("HOME", "TMPDIR"):
                        flags.extend(("--setenv", key, val))
                cmd[bind:bind] = flags
        return cmd


class _CodeRunner:
    """Adapt the two code graders' workdir protocol to a rootless sandbox per worker."""

    def __init__(self):
        cores = sorted(os.sched_getaffinity(0))
        self.core = cores[os.getpid() % len(cores)]

    @staticmethod
    @cache
    def _box(mem_limit_mb, writable):
        return _ToolchainBox(mem_limit_mb, writable)

    def run(
        self,
        argv,
        *,
        workdir,
        timeout_s,
        mem_limit_mb,
        stdin_bytes=b"",
        env=None,
        pin_core=True,
        writable_workdir=True,
        extra_ro_binds=(),
        measure_rusage=False,
    ):
        box = self._box(mem_limit_mb, writable_workdir)
        # Python is already mounted by the sandbox, including for the grader's sh timing loop.
        args = list(argv)
        if args[0] == sys.executable:
            args[0] = box.jail_python
        elif args[0] == "/bin/sh":
            args[-1] = args[-1].replace(shlex.quote(sys.executable), shlex.quote(box.jail_python))
        elif extra_ro_binds:
            raise SandboxInfraError("Unexpected compiler mount request")
        # A marker from inside the pinned jail distinguishes launch failures from candidate stderr.
        marker = "grader-started:"
        launch = 'command -v "$1" >/dev/null || exit 127; printf %s "$0" >&2; exec "$@"'
        args = ["sh", "-c", launch, marker, *args]
        if env:
            args = ["env", *(f"{key}={val}" for key, val in env.items()), *args]
        if pin_core:
            args = ["taskset", "-c", str(self.core), *args]
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.perf_counter()
        result = box._exec_in_bwrap(str(workdir), args, stdin_bytes, timeout_s, box.fsize_bytes)
        elapsed = time.perf_counter() - start
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        if result.error or result.returncode is None:
            raise SandboxInfraError(result.error or "Missing sandbox exit status")
        if not result.stderr.startswith(marker) or (writable_workdir and result.returncode in (126, 127)):
            raise SandboxInfraError(
                f"Sandbox could not start {argv[0]} (rc={result.returncode}): {result.stderr[:400]}"
            )
        stdout, stderr = result.stdout.encode(), result.stderr.removeprefix(marker).encode()
        return SandboxRun(
            returncode=result.returncode,
            stdout=stdout,
            stderr=stderr,
            wall_s=elapsed,
            timed_out=result.timed_out,
            sandbox_mode="bwrap",
            output_limit_exceeded=max(len(stdout), len(stderr) + len(marker)) >= box.max_capture_bytes,
            cpu_s=after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
        )


@cache
def _code_env(domain):
    if domain == _ALGO:
        algorithms.load_full_algo_catalog()
        return algorithms.MultiLangAlgoBenchEnv(runner=_CodeRunner())
    interfaces._register_train_batches()
    return interfaces.InterfaceBenchEnv(runner=_CodeRunner())


def _problem_split(domain, problem):
    if domain == _ALGO and problem not in _INTERFACE_FAMILIES:
        # Stable 3:1 split, independent of language, prompt examples and run seed.
        return "eval" if hashlib.sha256(problem.encode()).digest()[0] < 64 else "train"
    key = _INTERFACE_FAMILIES[problem] if domain == _ALGO else problem
    if key in HELDOUT_INTERFACE_TASKS:
        return "eval"
    if interfaces.INTERFACE_CATALOG[key].split != "train":
        raise ValueError(f"Unexpected interface split: {key}")
    return "train"


def _code_row(domain, problem, language, seed):
    task = _code_env(domain).make_task(problem, language, seed=seed)
    return {
        "id": f"{domain}/{task.task_id}",
        "problem_id": f"{domain}/{problem}",
        "domain": domain,
        "prompt": task.prompt,
        "seed": seed,
        "meta": {"problem": problem, "language": language},
        "split": _problem_split(domain, problem),
    }


def _local_rows(seed):
    _code_env(_INTERFACE)
    _code_env(_ALGO)
    for domain, catalog in ((_ALGO, algorithms.ALGO_CATALOG), (_INTERFACE, interfaces.INTERFACE_CATALOG)):
        for problem, spec in sorted(catalog.items()):
            if domain == _INTERFACE and spec.split != "train" and problem not in HELDOUT_INTERFACE_TASKS:
                continue
            split = _problem_split(domain, problem)
            for language in algorithms.SUPPORTED_LANGUAGES:
                if domain == _ALGO and language not in spec.references:
                    continue
                yield _code_row(domain, problem, language, 2 * seed + int(split == "eval"))
    for split, count in _EXEC_COUNTS.items():
        evaluation = split == "eval"
        start = seed * sum(_EXEC_COUNTS.values()) + (_EXEC_COUNTS["train"] if evaluation else 0)
        for index in range(start, start + count):
            case = make_case(index, evaluation=evaluation, workload=True)
            yield {
                "id": f"{_EXEC}/{case.case_id}",
                "problem_id": f"{_EXEC}/{'throughput' if evaluation else 'amortized_cost'}",
                "domain": _EXEC,
                "prompt": case.prompt,
                "seed": index,
                "meta": {"index": index},
                "split": split,
            }


def _normalized_prompt(prompt):
    text = unicodedata.normalize("NFKC", prompt).casefold()
    return tuple(re.findall(r"[^\W_]+", re.sub(r"\d+", "0", text)))


def _shingles(words):
    # Compare long prompts even after short edits, without matching shared boilerplate alone.
    width = 5
    return {words[i : i + width] for i in range(len(words) - width + 1)}


def validate_split(train: list[dict], eval: list[dict]) -> None:
    """Reject overlap including NFKC, case, punctuation, spacing and numeric variants."""
    seen_ids, seen_prompts = set(), set()
    problems, seeds, prompts = set(), set(), set()
    train_shingles = []
    for split, rows in (("train", train), ("eval", eval)):
        for row in rows:
            domain, key, problem = row["domain"], row["id"], row["problem_id"]
            if row["split"] != split or not key.startswith(domain + "/") or not problem.startswith(domain + "/"):
                raise ValueError(f"Incorrect split or domain for {key}")
            digest = hashlib.sha256(row["prompt"].encode()).digest()
            if key in seen_ids or digest in seen_prompts:
                raise ValueError(f"Duplicate id or prompt hash: {key}")
            seen_ids.add(key)
            seen_prompts.add(digest)
            if domain in (_ALGO, _INTERFACE):
                name = row["meta"]["problem"]
                if problem != f"{domain}/{name}":
                    raise ValueError(f"Problem ID does not match generator metadata: {key}")
                if domain == _ALGO and name in _INTERFACE_FAMILIES:
                    problem = f"{_INTERFACE}/{_INTERFACE_FAMILIES[name]}"
            elif domain == _EXEC and row["meta"]["index"] != row["seed"]:
                raise ValueError(f"Mismatched exec index and seed: {key}")
            seed = domain, row["seed"]
            words = _normalized_prompt(row["prompt"])
            if not words:
                raise ValueError(f"Empty prompt: {key}")
            tokens = _shingles(words)
            if split == "train":
                problems.add(problem)
                seeds.add(seed)
                prompts.add(words)
                train_shingles.append((tokens, key))
                continue
            if problem in problems or words in prompts:
                raise ValueError(f"Overlapping problem or normalized prompt: {key}")
            if domain in (_ALGO, _INTERFACE, _EXEC) and seed in seeds:
                raise ValueError(f"Overlapping generator seed: {key}")
            for other, other_key in train_shingles:
                if not tokens or min(len(tokens), len(other)) < _NEAR_DUPLICATE_JACCARD * max(len(tokens), len(other)):
                    continue
                intersection = len(tokens & other)
                if intersection >= _NEAR_DUPLICATE_JACCARD * (len(tokens) + len(other) - intersection):
                    raise ValueError(f"Near-duplicate prompts: {other_key}, {key}")


def build_manifests(
    seed: int = 20261213,
    *,
    include_biasbench: bool = False,
    include_llm_research_eng: bool = False,
) -> dict:
    """Return disjoint prompt-only rows, with explicit reasons for unavailable domains."""
    from .halo_public_research import research_rows  # noqa: PLC0415

    catalog = {"train": [], "eval": []}
    for row in _local_rows(seed):
        catalog[row["split"]].append(row)
    research = research_rows(seed)
    for split in catalog:
        catalog[split].extend(research[split])
    if include_biasbench:
        from .bias_bench_env import BiasBenchEnv  # noqa: PLC0415

        benv = BiasBenchEnv()
        for split in ("train", "eval"):
            for task in benv.make_tasks(split):
                catalog[split].append(
                    {
                        "id": f"{_BIASBENCH}/{task.task_id}",
                        "problem_id": f"{_BIASBENCH}/{task.subsuite}/{task.pair_key or task.meta.get('sid', task.task_id)}",
                        "domain": _BIASBENCH,
                        "prompt": task.prompt,
                        "seed": seed,
                        "meta": {
                            "task_id": task.task_id,
                            "subsuite": task.subsuite,
                            "pair_key": task.pair_key,
                            "variant": task.variant,
                            **task.meta,
                        },
                        "split": split,
                    }
                )
    if include_llm_research_eng:
        from .llm_research_eng_env import LLMResearchEngEnv  # noqa: PLC0415

        lenv = LLMResearchEngEnv(seed=seed)
        for split in ("train", "eval"):
            for tid in lenv.list_tasks(split, seed=seed):
                task = lenv.make_task(tid, split=split, seed=seed)
                catalog[split].append(
                    {
                        "id": f"{_LLM_RESEARCH}/{task.task_id}",
                        "problem_id": f"{_LLM_RESEARCH}/{task.family}/{task.variant}",
                        "domain": _LLM_RESEARCH,
                        "prompt": task.prompt,
                        "seed": seed,
                        "meta": {
                            "task_id": task.task_id,
                            "family": task.family,
                            "variant": task.variant,
                            **dict(task.meta),
                        },
                        "split": split,
                    }
                )
    validate_split(**catalog)
    return {**catalog, "skipped": research["skipped"]}


def _exec_case(row):
    return make_case(row["meta"]["index"], evaluation=row["split"] == "eval", workload=True)


def grade_row(row: dict, answer: str) -> dict:
    """Grade final text (the entire native turn for exec). Infrastructure errors propagate."""
    domain = row["domain"]
    if domain == _BIASBENCH:
        from .bias_bench_env import BiasBenchEnv, BiasBenchTask  # noqa: PLC0415

        meta = dict(row.get("meta") or {})
        task = BiasBenchTask(
            task_id=str(meta.get("task_id", row.get("id", ""))),
            subsuite=str(meta["subsuite"]),
            split=str(row.get("split", "eval")),
            pair_key=str(meta.get("pair_key", "")),
            variant=str(meta.get("variant", "")),
            prompt=str(row["prompt"]),
            meta=meta,
        )
        res = BiasBenchEnv().grade_single(task, answer)
        return {"passed": res.passed, "reward": float(res.reward), "diagnostics": res.diagnostics, "metrics": res.metrics}
    if domain == _LLM_RESEARCH:
        from .llm_research_eng_env import LLMResearchEngEnv  # noqa: PLC0415

        meta = dict(row.get("meta") or {})
        tid = str(meta.get("task_id") or str(row["id"]).removeprefix(f"{_LLM_RESEARCH}/"))
        env = LLMResearchEngEnv(seed=int(row["seed"]))
        task = env.make_task(tid, split=str(row.get("split", "eval")), seed=int(row["seed"]))
        res = env.grade(answer, task)
        if res.infra_fault:
            raise SandboxInfraError(res.diagnostics)
        return {"passed": bool(res.passed), "reward": float(res.reward), "diagnostics": res.diagnostics, "metrics": res.metrics}
    if domain == _EXEC:
        diagnostic = _exec_case(row).grade(answer)
        passed = diagnostic == "ok"
        return {"passed": passed, "reward": float(passed), "diagnostics": diagnostic}
    if domain in (_ALGO, _INTERFACE):
        env = _code_env(domain)
        meta = row["meta"]
        task = env.make_task(meta["problem"], meta["language"], seed=row["seed"])
        if task.prompt != row["prompt"]:
            raise ValueError(f"Prompt or toolchain drift: {row['id']}")
        source = extract_code_block(answer)
        if not source:
            return {"passed": False, "reward": 0.0, "diagnostics": "invalid or empty submission"}
        outcome = env.grade(task, source)
        return {"passed": outcome.passed, "reward": float(outcome.reward), "diagnostics": outcome.diagnostics}
    from .halo_public_research import grade_research  # noqa: PLC0415

    return grade_research(row, answer)


def control_answer(row: dict) -> str:
    """Construct a reference answer only for verifier checks, not dataset export."""
    domain = row["domain"]
    if domain == _LLM_RESEARCH:
        from .llm_research_eng_env import LLMResearchEngEnv, _GOLD_BY_VARIANT  # noqa: PLC0415

        meta = dict(row.get("meta") or {})
        tid = str(meta.get("task_id") or str(row["id"]).removeprefix(f"{_LLM_RESEARCH}/"))
        env = LLMResearchEngEnv(seed=int(row["seed"]))
        task = env.make_task(tid, split=str(row.get("split", "eval")), seed=int(row["seed"]))
        code = str(_GOLD_BY_VARIANT[(task.family, task.variant)])
        return code if "```" in code else f"```python\n{code}\n```"
    if domain == _EXEC:
        body = json.dumps({"name": "exec", "args": {"code": _exec_case(row).solution()}})
        return f"<|message_model|>exec<|content_invoke_tool_json|>{body}<|end_message|><|content_model_end_sampling|>"
    if domain in (_ALGO, _INTERFACE):
        _code_env(domain)
        problem, language = row["meta"]["problem"], row["meta"]["language"]
        if domain == _ALGO:
            return algorithms.ALGO_CATALOG[problem].references[language]
        return interfaces.INTERFACE_CATALOG[problem].bundles[language].reference_code
    from .halo_public_research import research_control  # noqa: PLC0415

    return research_control(row)

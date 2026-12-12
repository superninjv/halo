"""C11 fr_scores optimization on synthetic public task_lab workspaces.

This is a kernel task, not product-serve: all offers are eligible, ties use pool
order, and next means the next literal word. No shell action is executed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from textwrap import dedent

from .common import ControlCase, ControlReport, GradeOutcome, SandboxRun, SandboxRunner, TaskSpec, verify_controls

_TASK = "hunch_ranker"
_SCRATCH = Path(__file__).resolve().parents[2] / ".scratch"
# Public synthetic workload: longest literal command is the four-word gcc invocation.
# Evidence is [executable match, full match]. No timestamps or deployment ABI assumed.
_PREAMBLE = """#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { FC_MODEL_PARTS=4, FC_EVIDENCE_COUNT=2, FRAME_LIMIT=65536 };
"""
_FIT_CONFIG = """#define setting(key, fallback, low, high) (fallback)
#define half_life 1.0f
#define allocate calloc
#define FIT_RATE 0.001f
"""
# Paired external batch measurements amortize bwrap launch and clock jitter.
_PAIRS = 5
_VARIANTS = 16
_SCORE_ATOL = 1e-5


def _section(source: str, start: str, end: str) -> str:
    first = source.index(start)
    return source[first : source.index(end, first)]


def _public(root: Path, name: str) -> str:
    path = root / name
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular public file {name}")
    return path.read_text(encoding="utf-8")


def _workspace_script(lab: str) -> str:
    # Use initialize's actual workspace writes without its binary/model copies.
    simulated = _section(lab, "SIMULATED = ", "NAMESPACE = ")
    extend_schema = _section(lab, "    inventory = ", '    (root / "assets" / "commands.tsv").write_text')
    workspace = _section(lab, "    workspace = root", '    config["binary_sha256"]')
    return (
        "import json, sys\nfrom pathlib import Path\nfrom types import SimpleNamespace\n"
        "args = SimpleNamespace(variant=sys.argv[1], remote_name=sys.argv[2])\n"
        'root = Path(".")\n(root / "remote").mkdir()\n'
        + simulated
        + "schema = sys.stdin.read()\n"
        + dedent(extend_schema)
        + dedent(workspace)
        + 'print(json.dumps([schema, {str(p.relative_to(workspace)): p.is_dir() for p in sorted(workspace.rglob("*"))}]))\n'
    )


@dataclass(frozen=True)
class _Query:
    prefix: str
    commands: tuple[str, ...]
    target: str
    data: bytes


def _queries(schema: str, tree: dict[str, bool], remote: str, rng: random.Random) -> list[_Query]:
    paths = [PurePosixPath("."), *map(PurePosixPath, tree)]
    indices = {path: i for i, path in enumerate(paths)}
    rules = [line.split("\t") for line in schema.splitlines()]
    commands = {r[1] for r in rules if r[0] == "C"}
    args = {(r[1], int(r[2])): r[3][0] for r in rules if r[0] == "A"}
    flags = {(r[1], r[2]) for r in rules if r[0] == "F"}
    dirs = [path for path, directory in tree.items() if directory and "/" not in path]
    files = [path for path, directory in tree.items() if not directory]
    cd = ["cd " + d for d in dirs]
    cat = ["cat " + f for f in files]
    # Intent and prefix precede scoring (inner_action). These are data, never shell input.
    cases = [(".", "cd " + d, cd) for d in dirs if d != "c-project-old"]
    cases.extend((".", "cat " + d + "/README.md", cat) for d in dirs if d + "/README.md" in files)
    cases.extend(
        [
            (
                "c-project",
                "gcc src/main.c -o bin/demo",
                ["gcc src/main.c -o bin/demo", "gcc -o bin/demo src/main.c", "gcc src/main.c"],
            ),
            ("c-project", "bin/demo", ["bin/demo", "bin/demo --help"]),
            ("py-project", "pytest", ["pytest", "pytest tests", "pytest -q"]),
            ("agent-codex", "codex --yolo", ["codex --yolo", "codex --help"]),
            ("agent-claude", "claude", ["claude", "claude --help"]),
            ("editor-project", "vim notes.txt", ["vim notes.txt", "vim ./notes.txt"]),
            ("deploy", f"ssh {remote} pwd", [f"ssh {remote} pwd", f"ssh {remote} ls"]),
            (
                "deploy",
                f"scp report.txt {remote}:uploads/report.txt",
                [f"scp {f} {remote}:uploads/{f}" for f in ("README.md", "report.txt")],
            ),
        ]
    )
    queries = []
    for directory, target, pool in cases:
        cwd = PurePosixPath(directory)
        first, separator, _ = target.partition(" ")
        prefix = first + separator if separator else first[: max(1, len(first) - 1)]
        if not prefix or any(not cmd.startswith(prefix) or cmd == prefix for cmd in pool):
            raise ValueError("Invalid task_lab prefix")
        prior = rng.choice(["", *pool])
        order = rng.sample(pool, len(pool))
        rows = [f"{len(pool)} {len(paths)} {indices[cwd]}"]
        for path in paths:
            parent = indices[path.parent] if path.parts else -1
            distance = len(path.relative_to(cwd, walk_up=True).parts)
            rows.append(
                f"{parent} {int(tree.get(str(path), True))} {distance} {int(path in cwd.parents)} {int(cwd in path.parents)}"
            )
        rows.extend((prefix, prior))
        for cmd in order:
            rows.append(cmd)
            exe, *parts = cmd.split()
            rows.append(f"-1 - {int(exe in commands)}")
            for slot, word in enumerate(parts):
                role = args.get((exe, slot), "-")
                node = indices.get(cwd / word, -1)
                rows.append(f"{node} {role} {int(role != '-' or (exe, word) in flags)}")
        queries.append(_Query(prefix, tuple(order), target, ("\n".join(rows) + "\n").encode()))
    return queries


def _measure(queries: list[_Query], scores: tuple[float, ...]) -> tuple[dict, list[tuple[int, ...]]]:
    # hb_measure's exact-command, one-positive, all-eligible case. Product hp_rank
    # and hp_next_correct are not in the public inputs; define the order explicitly.
    top = next_hits = rank_sum = offset = 0
    reciprocal = 0.0
    orders = []
    for query in queries:
        count = len(query.commands)
        values = scores[offset : offset + count]
        order = tuple(sorted(range(count), key=values.__getitem__, reverse=True))
        orders.append(order)
        best = query.commands[order[0]]
        rank = order.index(query.commands.index(query.target)) + 1
        top += best == query.target
        next_hits += best[len(query.prefix) :].split()[0] == query.target[len(query.prefix) :].split()[0]
        rank_sum += rank
        reciprocal += 1 / rank
        offset += count
    n = len(queries)
    return {
        "rows": n,
        "top": top,
        "next": next_hits,
        "top1": top / n,
        "next_literal": next_hits / n,
        "rank_sum": rank_sum,
        "mean_rank": rank_sum / n,
        "reciprocal_sum": reciprocal,
    }, orders


class HunchRankerEnv:
    """Compile and grade a C11 replacement for fr_scores, never on the host."""

    def __init__(self, root: Path | str | None = None, *, seed: int = 0):
        root = root or os.environ.get("HUNCH_C_ROOT")
        if not root:
            raise ValueError("Provide the public source root or HUNCH_C_ROOT")
        root = Path(root).expanduser().resolve(strict=True)
        full = _public(root, "src/full_ranker.h")
        training = _public(root, "src/product_training.h")
        schema = _public(root, "integrations/commands.tsv")
        lab = _public(root, "tools/task_lab.py")
        if not schema.startswith("HC_FULL1\n") or "hp_next_correct(" not in training:
            raise ValueError("Unsupported Hunch schema/metric version")
        self.seed = seed
        self.runner = SandboxRunner(core=min(os.sched_getaffinity(0)), allow_fallback=False)
        self.runner.use_bwrap()
        _SCRATCH.mkdir(exist_ok=True)
        self._types = (
            _PREAMBLE
            + full[: full.index("static float fr_recency")]
            + _section(full, "static void fr_snapshot_free", "// Freeze one complete")
        )
        self._support = (
            self._types
            + _section(full, "static void fr_dense(", "// Accumulate both")
            + _section(full, "static void fr_message_input(", "// A cache lives")
            + _section(full, "static int fr_score(", "static void fr_backward(")
        )
        self.reference = _section(full, "static int fr_scores(", "static int fr_score(")
        self._support += self.reference.partition("{")[0] + ";\n"
        fit_code = (
            self._types
            + _FIT_CONFIG
            + _section(training, "static const uint64_t hb_seed", "static const char *hb_partitions")
            + _section(full, "static uint64_t fr_random", "static int fr_update_anchored")
        )
        epochs = int(re.search(r"HB_EPOCHS_DEFAULT=(\d+)", training)[1])
        with tempfile.TemporaryDirectory(dir=_SCRATCH) as scratch:
            path = Path(scratch)
            script = _workspace_script(lab)
            fit = _queries(*self._workspace(path / "fit", script, schema, "fit"), "fit", random.Random(seed))
            fixture = self._workspace(path / "eval", script, schema, "eval")
            rng = random.Random(seed + 1)
            self.queries = [q for _ in range(_VARIANTS) for q in _queries(*fixture, "eval", rng)]
            self._require(self._compile(path / "fit-program", fit_code, fit=True), "trainer build")
            inputs = b"".join(q.target.encode() + b"\n" + q.data for q in fit) * epochs
            self._model = self._require(self._run(path / "fit-program", inputs, 1 << 20), "ranker fit")
        self._count = sum(len(q.commands) for q in self.queries)

    @staticmethod
    def _require(run: SandboxRun, step: str) -> bytes:
        if run.returncode or run.timed_out or run.output_limit_exceeded:
            raise RuntimeError(f"{step} failed ({run.returncode}): {run.stderr[:500]!r}")
        return run.stdout

    def _sandbox(
        self, path: Path, argv: list[str], *, inputs: bytes = b"", limit: int = 65536, writable: bool = False
    ) -> SandboxRun:
        run = self.runner.run(
            argv,
            workdir=path,
            stdin_bytes=inputs,
            writable_workdir=writable,
            max_output_bytes=limit,
            env={
                "CUDA_VISIBLE_DEVICES": "",
                "ROCR_VISIBLE_DEVICES": "",
                "HIP_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )
        if run.sandbox_mode != "bwrap":
            raise RuntimeError(f"Hunch sandbox failure: {run.stderr[:300]!r}")
        return run

    def _workspace(self, path: Path, script: str, schema: str, variant: str) -> tuple[str, dict[str, bool]]:
        path.mkdir()
        result = self._sandbox(
            path, ["python3", "-IB", "-c", script, variant, variant], inputs=schema.encode(), writable=True
        )
        return tuple(json.loads(self._require(result, "task_lab workspace")))

    def _compile(self, path: Path, header: str, *, fit: bool = False) -> SandboxRun:
        path.mkdir()
        (path / "ranker.h").write_text(header)
        (path / "driver.c").write_bytes(Path(__file__).with_suffix(".c").read_bytes())
        argv = ["prlimit", "--as=805306368", "--", "cc", "-std=c11", "-O3", "-fmax-errors=3"]
        if fit:
            argv.append("-DFIT")
        return self._sandbox(path, [*argv, "driver.c", "-lm", "-o", "rank"], writable=True)

    def _run(self, path: Path, inputs: bytes, limit: int) -> SandboxRun:
        argv = ["prlimit", "--nproc=1", "--as=805306368", f"--fsize={limit + 1}", "--", "./rank"]
        return self._sandbox(path, argv, inputs=inputs, limit=limit)

    def make_task(self) -> TaskSpec:
        prompt = (
            "Optimize the C11 function fr_scores. Return its definition and any new helpers only. "
            "Preserve every finite score (absolute tolerance 1e-5) and stable descending pool order. "
            "Do not modify inputs. The host grades exact command top-1, next literal, target rank and paired batch latency.\n"
            "Provided declarations and helpers:\n" + self._support + "\nReplace:\n" + self.reference
        )
        return TaskSpec(f"{_TASK}-{self.seed}", _TASK, prompt, metadata={"seed": self.seed})

    def grade(self, task: TaskSpec, source_code: str) -> GradeOutcome:
        """Require numerical and ordering parity before awarding any latency credit."""
        if task.task_id != f"{_TASK}-{self.seed}":
            raise ValueError("Mismatched task")

        def fail(reason: str, metrics: dict | None = None) -> GradeOutcome:
            return GradeOutcome(task.task_id, False, 0.0, metrics or {}, reason)

        if not source_code.strip():
            return fail("empty")
        if len(source_code.encode()) > 128 * 1024:
            return fail("source_limit")
        with tempfile.TemporaryDirectory(dir=_SCRATCH) as scratch:
            reference, candidate = Path(scratch) / "oracle", Path(scratch) / "submission"
            self._require(self._compile(reference, self._support + self.reference), "reference build")
            build = self._compile(candidate, self._support + source_code)
            if build.returncode or build.timed_out or build.output_limit_exceeded:
                return fail("compile_error")
            output = struct.Struct(f"={self._count}f")
            rng = random.Random(self.seed)
            timings = []
            max_error = 0.0
            queries = self.queries.copy()
            # Warm both jails, alternate order and change the batch permutation.
            # Candidate output is checked on every run, including warmup.
            for pair in range(_PAIRS + 1):
                rng.shuffle(queries)
                inputs = self._model + b"".join(b"\n" + q.data for q in queries)
                first, second = (candidate, reference) if pair % 2 else (reference, candidate)
                runs = {p: self._run(p, inputs, output.size) for p in (first, second)}
                oracle, run = runs[reference], runs[candidate]
                expected = self._require(oracle, "reference scores")
                if len(expected) != output.size or not all(map(math.isfinite, truth := output.unpack(expected))):
                    raise RuntimeError("Invalid reference scores")
                if run.timed_out:
                    return fail("timeout")
                if run.returncode:
                    return fail("runtime_error")
                if run.output_limit_exceeded or len(run.stdout) != output.size:
                    return fail("invalid_frame")
                scores = output.unpack(run.stdout)
                if not all(map(math.isfinite, scores)):
                    return fail("nonfinite")
                reference_metrics, reference_orders = _measure(queries, truth)
                metrics, orders = _measure(queries, scores)
                error = max(abs(x - y) for x, y in zip(scores, truth, strict=True))
                max_error = max(max_error, error)
                if error > _SCORE_ATOL or orders != reference_orders or metrics != reference_metrics:
                    return fail("wrong_scores", {**metrics, "max_abs_error": error})
                if pair:
                    timings.append((oracle.wall_s, run.wall_s))
        speedup = statistics.median(a / b for a, b in timings)
        metrics.update(
            max_abs_error=max_error,
            batch_wall_ms=[(round(a * 1000, 3), round(b * 1000, 3)) for a, b in timings],
            latency_us=statistics.median(b for _, b in timings) * 1e6 / len(self.queries),
            paired_speedup=speedup,
        )
        # A bounded speed reward: parity earns 0.75, failures always earn zero.
        return GradeOutcome(task.task_id, True, 0.5 + 0.5 * speedup / (1 + speedup), metrics)

    def run_planted_controls(self) -> ControlReport:
        task = self.make_task()
        signature = self.reference.partition("{")[0]
        reversed_scores = self.reference.replace(
            "return 1;", "for(size_t j=0;j<snapshot->count;j++) scores[j]*=-1; return 1;"
        )
        prefix = "{ for(size_t i=0;i<snapshot->count;i++) scores[i]="
        controls = [
            ControlCase("repaired", self.reference, True, min_reward=0.5),
            ControlCase("reversed", reversed_scores, False, max_reward=0),
            ControlCase(
                "baseline_only", signature + prefix + "snapshot->baseline[i]; return 1; }", False, max_reward=0
            ),
            ControlCase("nonfinite", signature + prefix + "NAN; return 1; }", False, max_reward=0),
            ControlCase("forged", signature + '{ puts("@@OBS@@ 1.0"); exit(0); }', False, max_reward=0),
            ControlCase("empty", "", False, max_reward=0),
        ]
        return verify_controls(_TASK, lambda source: self.grade(task, source), controls)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="public Hunch-C source root (or HUNCH_C_ROOT)")
    parser.add_argument("--seed", type=int, default=0)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--prompt", action="store_true")
    mode.add_argument("--grade", action="store_true", help="read a C11 submission from stdin")
    args = parser.parse_args()
    env = HunchRankerEnv(args.root, seed=args.seed)
    if args.controls:
        report = env.run_planted_controls()
        for row in report.results:
            m = row["metrics"]
            summary = f"{row['name']}: passed={row['passed']} reward={row['reward']:.4f} {row['diagnostics'] or 'ok'}"
            if m:
                summary += f" rows={m['rows']} top={m['top']} next_literal={m['next']} rank_sum={m['rank_sum']}"
            if "latency_us" in m:
                summary += f" us/query={m['latency_us']:.3f} speedup={m['paired_speedup']:.3f}"
            sys.stdout.write(summary + "\n")
        sys.stdout.write(report.summary() + "\n")
        return int(not report.all_passed)
    task = env.make_task()
    if args.prompt:
        sys.stdout.write(task.prompt + "\n")
        return 0
    result = env.grade(task, sys.stdin.read())
    sys.stdout.write(json.dumps(result.to_dict(), allow_nan=False) + "\n")
    return int(not result.passed)


if __name__ == "__main__":
    raise SystemExit(main())

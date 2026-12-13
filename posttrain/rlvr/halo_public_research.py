"""Public CPU research tasks, their split boundaries and isolated verifiers."""

from __future__ import annotations

import json
import logging
import os
import runpy
import shutil
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox

from . import factorio_env, hunch_ranker, rsie_kernels
from . import redstone_sim_rewrite as sim
from .common import GradeOutcome, SandboxInfrastructureError, extract_code_block

logger = logging.getLogger(__name__)

# Load only these standalone modules, without importing the other task suites in the package initializer.
_agents = Path(__file__).with_name("agent_tasks")
delegation = SimpleNamespace(**runpy.run_path(str(_agents / "subagent_delegation_env.py")))
ontology = SimpleNamespace(**runpy.run_path(str(_agents / "ontology_lean_env.py")))

# The original environment needs its public registry even for a generated schematic.
# Ship only the selected source files into a fresh jail, never a corpus or an entire checkout.
_SORTER = """
import contextlib, json, sys
from offline.rlvr import redstone, redstone_controls

op, names, seed, submission = json.load(sys.stdin)
results = []
with contextlib.redirect_stdout(sys.stderr):
    rb, _ = redstone.load_bench('.')
    redstone_controls.plant_sorter(rb, 'sorter.litematic')
    for name in names:
        with redstone.episode(name, source='.', schematic='sorter.litematic', seed=seed) as ep:
            if op == 'prompt':
                results.append(ep.task.prompt)
            elif op == 'control':
                results.append(json.dumps(redstone_controls._answers(ep)[0]))
            else:
                results.append(redstone.grade(ep, submission).to_dict())
print(json.dumps(results))
"""


def _sorter(op, names, seed, submission=None):
    source = Path(os.environ["REDSTONE_BENCH_ROOT"]).resolve(strict=True)
    files = {}
    for rel in ["evals/eval_cli.py", *(f"redstone_bench/{module}.py" for module in sim._MODULES)]:
        path = source / rel
        if path.resolve(strict=True) != path:
            raise SandboxInfrastructureError(f"Unexpected symlink: {rel}")
        files[rel] = path.read_text(encoding="utf-8")
    for module in ("common", "redstone", "redstone_controls"):
        files[f"offline/rlvr/{module}.py"] = Path(__file__).with_name(module + ".py").read_text(encoding="utf-8")
    result = RootlessBwrapSandbox().run(
        _SORTER, files=files, stdin=json.dumps([op, names, seed, submission]), timeout=25
    )
    if result.error or result.timed_out or result.returncode:
        raise SandboxInfrastructureError(f"Planted sorter failed: {result.error or result.stderr[-800:]}")
    return json.loads(result.stdout)


@lru_cache(maxsize=2)
def _ranker(root, seed):
    # Share only the synthetic fit within a worker. Each submission gets its own compile and execution jails.
    return hunch_ranker.HunchRankerEnv(root, seed=seed)


def _delegation_prompt(env, task):
    # In a one-reply rollout the worker files must be visible before the report is written.
    preview = {
        path: result.writes.get(path, task.initial_files[path]) for path, result in task.worker_outcomes.items()
    }
    return (
        env.make_prompt(task)
        + "\nWorker files on delegation (preview):\n"
        + json.dumps(preview, sort_keys=True)
        + f"\nSubmit a single JSON replay of at most {delegation.DEFAULT_MAX_TURNS} actions: "
        '{"actions":[{"tool":"delegate","arguments":{"worker_name":"...","owned_files":["..."],'
        '"definition_of_done":"...","brief":"..."}},...,{"tool":"exec","arguments":{"code":"..."}}],'
        '"final_report":{"faulty_slices":[...],"integration_verified":true}}. '
        "Use Python for exec. Files persist between actions."
    )


def optional_dependencies():
    """The manifest builder and a different grading host can have different tooling."""
    skipped = {}
    root = os.getenv("FACTORIO_AUTOTUNER_ROOT")
    if not root or not (Path(root) / factorio_env._VENDOR / "bin/x64/factorio").is_file():
        skipped["factorio"] = "Headless Factorio 2.0.77 absent under FACTORIO_AUTOTUNER_ROOT"
    toolchain = ontology.discover_lean_toolchain()
    if toolchain is None or not (toolchain[0] / "lib/lean").is_dir():
        skipped["ontology_lean"] = "Lean 4 toolchain absent from ELAN_HOME and PATH"
    if os.getenv("HALO_SANDBOX_BACKEND", "").strip().lower() == "baseten" and shutil.which("bwrap") is None:
        skipped["rsie_kernels"] = "Local bwrap absent for core-pinned CPU timing under remote Baseten backend"
        skipped["hunch_ranker"] = "Local bwrap absent for core-pinned CPU timing under remote Baseten backend"
    return skipped


def research_rows(seed: int) -> dict:
    """Build public rows; split by underlying operation, independently of instance seed."""
    rows = {"train": [], "eval": [], "skipped": optional_dependencies()}

    def add(split, domain, task, prompt, problem=None):
        rows[split].append(
            {
                "id": f"{domain}/{task}",
                "problem_id": f"{domain}/{problem or task}",
                "domain": domain,
                "prompt": prompt,
                "seed": seed,
                "meta": {"task": task},
                "split": split,
            }
        )

    # Fused and plain normalization stay together, as do attention and its softmax subproblem.
    if "rsie_kernels" not in rows["skipped"]:
        for task in rsie_kernels.tasks():
            split = "eval" if "layernorm" in task.task_id else "train"
            add(split, task.family, task.task_id, task.prompt)

    # Only the simulator owns repairs. Its threshold circuit and both filter variants use the same idle count rule.
    planted = ("filter_16", "filter_64", "lossless_patch")
    for name, prompt in zip(planted, _sorter("prompt", planted, seed), strict=True):
        if name.startswith("filter_"):
            add("train", "redstone", name, prompt, "configure_filter")
        else:
            add("eval", "redstone", name, prompt)
    for item in sim.export_eval_prompts():
        if item["meta"]["backend"] != "cpu":
            continue
        name = item["meta"]["task"]
        split = "train" if name.startswith("repair/") or name == "build/threshold" else "eval"
        add(split, item["domain"], name, item["prompt"])

    if "factorio" not in rows["skipped"]:
        for item in factorio_env.export_eval_prompts():
            name = item["id"].split(":", 1)[1]
            add("train" if name == "steel" else "eval", item["domain"], name, item["prompt"])

    if "hunch_ranker" not in rows["skipped"]:
        ranker = _ranker(os.environ["HUNCH_C_ROOT"], seed).make_task()
        add("train", ranker.family, "fr_scores", ranker.prompt)

    env = delegation.ParallelDelegationEnv()
    for name, task in env.tasks.items():
        split = "train" if name.endswith(":telemetry_pipeline") else "eval"
        add(split, "subagent_delegation", name, _delegation_prompt(env, task))

    if "ontology_lean" not in rows["skipped"]:
        lean = ontology.OntologyLeanEnv()
        for name, task in lean.tasks.items():
            # Keep both statistical estimation problems together, apart from triage and quorum reasoning.
            split = "eval" if name.endswith((":speed_camera_rtm", ":empirical_bayes_policy")) else "train"
            add(split, "ontology_lean", name.split(":", 1)[1], lean.make_prompt(task))
    for domain, reason in rows["skipped"].items():
        logger.warning("Skipping %s: %s", domain, reason)
    return rows


class _ReplaySandbox(RootlessBwrapSandbox):
    # The replay grader ignores intermediate observations; a broken jail must abort even if integration succeeds.
    def _exec_in_bwrap(self, *args, **kwargs):
        result = super()._exec_in_bwrap(*args, **kwargs)
        if result.error:
            raise SandboxInfrastructureError(result.error)
        return result


def _delegate(name, text):
    invalid = GradeOutcome(name, False, 0.0, diagnostics="Invalid delegation replay")
    try:
        data = json.loads(text)
        actions, report = data["actions"], data["final_report"]
        if not isinstance(actions, list) or not 1 <= len(actions) <= delegation.DEFAULT_MAX_TURNS:
            return invalid
        if not isinstance(report["faulty_slices"], list) or not all(
            isinstance(x, str) for x in report["faulty_slices"]
        ):
            return invalid
        if type(report["integration_verified"]) is not bool:
            return invalid
        replay = []
        for action in actions:
            tool, args = action["tool"], action["arguments"]
            if tool not in ("delegate", "exec") or not delegation.validate_tool_call(tool, args)[0]:
                return invalid
            if tool == "exec" and args.get("lang", "python") != "python":
                return invalid
            replay.append(delegation.ToolAction(tool, args))
    except (ValueError, KeyError, TypeError, RecursionError):
        return invalid
    sandbox = _ReplaySandbox(mem_limit_mb=delegation.DEFAULT_SANDBOX_MEM_MB)
    env = delegation.ParallelDelegationEnv(sandbox=sandbox)
    return env.grade(name, delegation.MultiTurnSubmission(replay, report))


def grade_research(row: dict, answer: str) -> dict:
    """Score a final answer with the native verifier. Infrastructure failures propagate."""
    domain, name = row["domain"], row["meta"]["task"]
    if domain == "rsie_kernels":
        outcome = rsie_kernels.grade(name, extract_code_block(answer))
    elif domain == "redstone":
        (record,) = _sorter("grade", [name], row["seed"], extract_code_block(answer))
        outcome = GradeOutcome(**record)
    elif domain == "redstone_sim_rewrite":
        outcome = sim.grade(row["id"], answer)
    elif domain == "factorio":
        outcome = factorio_env.grade(f"factorio:{name}", answer)
    elif domain == "hunch_ranker":
        env = _ranker(os.environ["HUNCH_C_ROOT"], row["seed"])
        outcome = env.grade(env.make_task(), extract_code_block(answer))
    elif domain == "subagent_delegation":
        outcome = _delegate(name, extract_code_block(answer))
    elif domain == "ontology_lean":
        text = extract_code_block(answer).strip()
        if text.startswith("namespace CandidateSubmission\n") and text.endswith("\nend CandidateSubmission"):
            text = text.removeprefix("namespace CandidateSubmission\n").removesuffix("\nend CandidateSubmission")
        outcome = ontology.OntologyLeanEnv().grade(f"ontology_lean:{name}", text)
    else:
        raise ValueError(f"Unknown research domain: {domain}")
    return {"passed": bool(outcome.passed), "reward": float(outcome.reward), "diagnostics": outcome.diagnostics}


def _delegation_control(name):
    task = delegation.ParallelDelegationEnv().tasks[name]
    if name.endswith(":telemetry_pipeline"):
        checks = ("test blank lines", "test finite values including both endpoints", "test per-sensor means")
        repair = "validator.py"
        sources = {
            repair: "import math\ndef filter_valid(rows):\n    return [(k,v) for k,v in rows if math.isfinite(v) and 0 <= v <= 100]",
            "pipeline.py": """from parser import parse_lines
from validator import filter_valid
from aggregator import summarize

def run_pipeline(raw):
    return summarize(filter_valid(parse_lines(raw)))
""",
        }
        verify = "from pipeline import run_pipeline\nassert run_pipeline('a=0\\na=100\\na=nan\\n') == {'a':50}"
    else:
        checks = ("test codec round trip", "test log persistence", "test deletes and overwrites")
        repair = "index.py"
        sources = {
            repair: """def apply_ops(ops):
    result = {}
    for op, key, val in ops:
        if op == 'PUT':
            result[key] = val
        elif op == 'DEL':
            result.pop(key, None)
    return result
""",
            "store.py": """from codec import encode_op, decode_op
from wal import append_wal, read_wal
from index import apply_ops

class MiniStore:
    def __init__(self, wal_path):
        self.path = wal_path
        self.data = {}
    def put(self, k, v):
        append_wal(self.path, encode_op('PUT', k, v))
        self.data[k] = v
    def delete(self, k):
        append_wal(self.path, encode_op('DEL', k, ''))
        self.data.pop(k, None)
    def get(self, k):
        return self.data.get(k)
    def recover(self):
        self.data = apply_ops(map(decode_op, read_wal(self.path)))
""",
        }
        verify = "from store import MiniStore\ns=MiniStore('check.wal')\ns.put('k','x')\ns.recover()\nassert s.get('k')=='x'"
    actions = [
        {
            "tool": "delegate",
            "arguments": {
                "worker_name": path.split(".")[0],
                "owned_files": [path],
                "definition_of_done": check,
                "brief": f"Implement {path}",
            },
        }
        for path, check in zip(task.required_slices, checks, strict=True)
    ]
    writes = "".join(f"open({path!r}, 'w').write({text!r})\n" for path, text in sources.items())
    actions.append({"tool": "exec", "arguments": {"code": writes + verify}})
    return json.dumps({"actions": actions, "final_report": {"faulty_slices": [repair], "integration_verified": True}})


def _sim_control(name):
    if name.startswith("repair/"):
        return json.dumps(sim._bench(RootlessBwrapSandbox(), "repairs")[name])
    if name == "rewrite/cpp":
        return sim._BASELINE
    if name == "build/threshold":
        blocks = [[1, 0, 0, "C", 0], *[[x, 0, 0, "W", 0] for x in (2, 3, 4, 6)], [5, 0, 0, "R", 1]]
        return json.dumps({"idle": 41, "blocks": blocks})
    blocks = [[1, 0, 1, "C", 0], [2, 0, 1, "W", 0], [2, 0, 0, "S", 0], [3, 0, 0, "W", 0]]
    if name == "compose/bridge":
        blocks.extend([[4, 0, 0, "W", 0], [5, 1, 0, "W", 0], [6, 1, 0, "R", 2], [7, 1, 0, "W", 0], [8, 1, 0, "W", 0]])
    return json.dumps({"idle": 0, "blocks": blocks})


def research_control(row: dict) -> str:
    """Return a reference reply for verifier checks, never a manifest field."""
    domain, name = row["domain"], row["meta"]["task"]
    if domain == "rsie_kernels":
        catalog, _ = rsie_kernels._load(None)
        return rsie_kernels._controls(catalog[name])[0].submission
    if domain == "redstone":
        return _sorter("control", [name], row["seed"])[0]
    if domain == "redstone_sim_rewrite":
        return _sim_control(name)
    if domain == "factorio":
        layouts = dict(zip(factorio_env._TASKS, factorio_env._fixtures(), strict=True))
        return json.dumps(next(rows for task, rows in layouts.items() if task.name == name))
    if domain == "hunch_ranker":
        return _ranker(os.environ["HUNCH_C_ROOT"], row["seed"]).reference
    if domain == "subagent_delegation":
        return _delegation_control(name)
    if domain == "ontology_lean":
        return ontology.OntologyLeanEnv().tasks[f"ontology_lean:{name}"].reference_proof
    raise ValueError(f"Unknown research domain: {domain}")

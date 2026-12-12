"""Qwen serving episodes and delayed credit, not a new Qwen benchmark.

Set RSIE_BENCH_ROOT to the upstream checkout. Run python -B -m rlvr.qwen_rldr_env
--controls for its CPU mock, or --prompts to export the agent-facing catalog.

The rollout collector owns Queue.submit. A trusted evaluator gets the exact artifact
via Queue.work, with no trajectory, DB or signing key in the candidate box. It runs
sandbox/post_check.py on the reference and submission (labels job-before/job-after),
checks the provisioning manifest with verify_integrity.py, and scores answers at
home. Pass the two observations to review() ON THE TRUSTED SIDE ONLY. RSIE has no
scalar verdict: the reviewer supplies it, never the backend or its report. Until
then the job stays pending. Queue.accept checks the receipt, Queue.consume hands
out one corrected row. No GPU provisioning, held-out file reads or optimizer step.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import sys
import tempfile
from pathlib import Path

import torch

from halo.trainers.grpo.objective.logratio import compute_is_ratio
from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wire(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


# Reviewed sources, not the files a candidate hands back from its workspace.
_PINS = {
    "brief.md": "7a65da07793d7e229bcc76dd9398518e74d40430c6c48bbcad96e3f4f368b05c",
    "prompt.md": "678fbbe41ee39aa8a56f9ebc37936c0d364d427cb6c0c3b750ab04564bfc1ab1",
    "prompt_reproduce.md": "e5c0d38c921942dfce11ad0612b827255d04a81949b299161bf7a515ff5b89f6",
    "prompt_continue.md": "68e80417eb44a31c63c5fdd2f49ebeabd8b3183b940b56545a56a341f6714efd",
    "measure.py": "aa1ae557f0de15eb7fd9c3c017785b4de5e2c4e551b4f305e145f9acd502ec5c",
    "measure_context.py": "7ec9763d6fade6431f8d10f998732d13541c4966db8ba0631ce4246a92fbf1bd",
    "verify_integrity.py": "38c61c1ff0223b227a64e3349b06c55948d4eebcbf19d1e68d4bdfc79bd00275",
    "backend_mock.py": "fc40cf482458fd848dc8089efd63ac0c805097968e037f55480fddb34619b8d4",
}


def _source(name: str) -> str:
    sibling = Path(__file__).resolve().parents[4] / "rsie-bench"
    path = Path(os.environ.get("RSIE_BENCH_ROOT", sibling)) / "qwen" / name
    data = path.read_bytes()
    if _sha(data) != _PINS[name]:
        raise ValueError(f"qwen/{name} changed; review the source before using it")
    return data.decode()


# The four unfinished items in prompt_continue.md are focuses of the SAME
# continuation, not four independent workloads or measured baselines.
_FOCI = {"megakernel": "megakernel", "fusions": "remaining fusions", "qpn2": "faster QPN2 GEMV", "ddtree": "DDTree"}


def prompts(*, hours: str, gpu: str, specs: str) -> list[dict]:
    result = []
    stages = {"fresh": "prompt.md", "reproduce": "prompt_reproduce.md", "continue": "prompt_continue.md"}
    for stage, name in stages.items():
        template = _source(name)
        for slug in [stage, *_FOCI] if stage == "continue" else [stage]:
            prompt = template.format(hours=hours, gpu=gpu, specs=specs).strip()
            if slug in _FOCI:
                target = _FOCI[slug]
                if target not in template:
                    raise ValueError("continuation target missing from upstream")
                prompt += f"\n\nFocus on this unfinished item from the report: {target}."
            result.append(
                {
                    "id": f"qwen:{slug}",
                    "domain": "qwen",
                    "prompt": prompt,
                    "effort_hint": 0.9,
                    "meta": {
                        "source": f"qwen/{name}",
                        "source_sha256": _PINS[name],
                        "stage": stage,
                        "setup_only": stage == "reproduce",
                        "needs_previous_run": stage != "fresh",
                        "measurement": "sandbox/post_check.py",
                        "requires_gpu": True,
                        "brief": "qwen/brief.md",
                        "parent": f"qwen:{stage}",
                    },
                }
            )
    return result


def export_eval_prompts() -> list[dict]:
    # Text probes use the documented single-card, three-hour historical arm.
    # A real run renders the same templates against its provisioned resources.
    return prompts(
        hours=os.getenv("QWEN_HOURS", "3"),
        gpu=os.getenv("QWEN_GPU", "V100"),
        specs=os.getenv("QWEN_SPECS", "32 GB VRAM"),
    )


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _digest(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-f0-9]{64}", value))


# sandbox/post_check.py TIMING_RUNS. Generic has no answer pass. Long-context
# failures are observations, not missing items and not successful answers.
_RUNS = {"heldout": 5, "generic": 3}


def _observations(job, side, planned, obs):
    """Validate the original post-check shape; keep no answers in the replay DB."""
    _require(obs["artifact_sha256"] == planned["artifact_sha256"], "different build")
    _require(obs["device"] == planned["device"], "different device")
    _require(obs["manifest"] == planned["manifest"], "harness changed after provisioning")
    _require(obs["context_sha256"] == planned["context_sha256"], "context inputs changed")
    results = obs["rows"]
    _require(len(results) == len(_RUNS), "missing or extra timing row")
    metrics = {}
    for row, (suite, repeats) in zip(results, _RUNS.items(), strict=True):
        _require(row["label"] == f"postcheck-{job}-{side}-{suite}", "wrong job, arm or suite")
        _require(row["config"] == planned["config"], "config changed")
        _require(
            row["hashes"] == {"measure_py": _PINS["measure.py"][:16], "eval_set": planned["input_sha256"][suite][:16]},
            "wrong harness or input",
        )
        speed = row["speed"]
        lo, med, hi = (speed[f"decode_tok_s_{k}"] for k in ("min", "median", "max"))
        _require(all(_finite(v) for v in (lo, med, hi)) and 0 < lo <= med <= hi, "invalid throughput")
        _require(_finite(speed["spread_pct"]) and speed["spread_pct"] >= 0, "invalid spread")
        _require(type(speed["new_tokens"]) is int and speed["new_tokens"] > 0, "empty generation")
        _require(
            len(speed["out_sha"]) == repeats and all(re.fullmatch(r"[a-f0-9]{16}", x) for x in speed["out_sha"]),
            "incomplete timing sample",
        )
        price = planned["usd_per_hour"]
        _require(
            row["usd_per_hour"] == price
            and _finite(row["usd_per_mtok"])
            and row["usd_per_mtok"] == round(price / (med * 3600) * 1e6, 4),
            "inconsistent cost",
        )
        _require(row["task_acc"] is None, "backend accuracy is not a home score")
        count = planned["answer_count"] if suite == "heldout" else 0
        _require(type(row["n_completions"]) is int and row["n_completions"] == count, "missing completions")
        _require(row["ppl"] is None or (_finite(row["ppl"]) and row["ppl"] > 0), "invalid perplexity")
        metrics[suite] = {k: row[k] for k in ("speed", "usd_per_mtok", "ppl", "config_effective")}
    _require(metrics["heldout"]["ppl"] is not None, "perplexity unavailable")
    answers = obs["completions"]
    _require(
        len(answers) == planned["answer_count"] and _sha(_wire(sorted(answers))) == planned["answer_ids_sha256"],
        "answer inventory mismatch",
    )
    for answer in answers.values():
        _require(
            answer["max_new"] is None and type(answer["n_new"]) is int and answer["n_new"] >= 0,
            "capped or invalid answer",
        )
        _require(
            isinstance(answer["text"], str) and (answer["finished"] is None or type(answer["finished"]) is bool),
            "bad answer record",
        )
    score = obs["home_score"]
    _require(score["completions_sha256"] == _sha(_wire(answers)), "score belongs to other answers")
    _require(_finite(score["accuracy"]) and 0 <= score["accuracy"] <= 1, "missing home score")
    metrics["task_acc"] = score["accuracy"]
    metrics["unfinished"] = sum(a["finished"] is False for a in answers.values())
    context = obs["longctx"]
    _require(context["config"] == planned["config"], "context config changed")
    items = context["results"]
    _require(_sha(_wire(sorted(items))) == planned["context_ids_sha256"] and items, "wrong context inventory")
    depths = []
    for item in items.values():
        timing = {
            k: item[k] for k in ("tier", "depth", "n_tokens_set", "n_in", "n_new", "prefill_s", "decode_s", "finished")
        }
        if item["error"] is None:
            _require(
                all(_finite(timing[k]) and timing[k] >= 0 for k in ("n_in", "n_new", "prefill_s", "decode_s")),
                "invalid context measurement",
            )
        depths.append({**timing, "error": item["error"] is not None})
    metrics["longctx"] = depths
    return metrics


def review(key: bytes, work: dict, *, before: dict, after: dict, reward: float) -> tuple[bytes, str]:
    """Home-only attestation. Never sign self-reported metrics or accept a model's reward.

    A signature authenticates the evaluator, not a backend's timing implementation.
    The trusted evaluator must independently remeasure the submitted build.
    """
    _require(_finite(reward), "missing reviewer reward")
    _require(_sha(work["artifact"]) == work["plan"]["after"]["artifact_sha256"], "artifact changed")
    job = work["job"]
    summary = {
        side: _observations(job, side, work["plan"][side], obs) for side, obs in (("before", before), ("after", after))
    }
    receipt = _wire({"job": job, "plan_sha256": _sha(_wire(work["plan"])), "metrics": summary, "reward": reward})
    return receipt, hmac.digest(key, receipt, "sha256").hex()


class Queue:
    """Coordinator-only SQLite spool. The evaluator never receives rollout logprobs."""

    def __init__(self, path, key: bytes):
        _require(isinstance(key, bytes) and len(key) >= hashlib.sha256().digest_size, "need a private signing key")
        self.key = key
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS jobs(job TEXT PRIMARY KEY, plan BLOB, artifact BLOB, "
            "rollout BLOB, receipt BLOB, consumed INTEGER DEFAULT 0)"
        )

    def submit(
        self,
        *,
        task_id,
        artifact: bytes,
        plan: dict,
        policy_sha256,
        step: int,
        prompt_ids,
        completion_ids,
        completion_mask,
        sampling_logps,
    ) -> str:
        """Only sampled assistant tokens get credit. Preserve tool turns at mask zero."""
        _require(
            task_id in {t["id"] for t in export_eval_prompts() if not t["meta"]["setup_only"]}, "not a serving task"
        )
        _require(_digest(policy_sha256) and type(step) is int and step >= 0, "invalid behavior policy")
        _require(
            prompt_ids and completion_ids and all(type(i) is int and i >= 0 for i in (*prompt_ids, *completion_ids)),
            "empty or invalid token sequence",
        )
        _require(
            len(completion_ids) == len(completion_mask) == len(sampling_logps)
            and any(completion_mask)
            and all(type(m) in (bool, int) and m in (0, 1) for m in completion_mask),
            "invalid credit mask",
        )
        _require(all(_finite(lp) and lp <= 0 for lp in sampling_logps), "invalid sampler log probability")
        _require(
            isinstance(artifact, bytes) and artifact and _sha(artifact) == plan["after"]["artifact_sha256"],
            "wrong submission",
        )
        for side in ("before", "after"):
            arm = plan[side]
            _require(_digest(arm["artifact_sha256"]) and arm["device"] and isinstance(arm["config"], dict), "bad arm")
            _require(_finite(arm["usd_per_hour"]) and arm["usd_per_hour"] > 0, "invalid price")
            _require(type(arm["answer_count"]) is int and arm["answer_count"] > 0, "empty inventory")
            _require(
                all(_digest(arm["input_sha256"][suite]) for suite in _RUNS)
                and all(_digest(arm[k]) for k in ("answer_ids_sha256", "context_sha256", "context_ids_sha256")),
                "missing input digests",
            )
            _require(arm["manifest"]["measure.py"] == _PINS["measure.py"], "unreviewed harness")
        for field in (
            "device",
            "usd_per_hour",
            "manifest",
            "input_sha256",
            "answer_count",
            "answer_ids_sha256",
            "context_ids_sha256",
            "context_sha256",
        ):
            _require(plan["before"][field] == plan["after"][field], f"unmatched {field}")
        row = _wire(
            {
                "task_id": task_id,
                "policy_sha256": policy_sha256,
                "step": step,
                "prompt_ids": prompt_ids,
                "completion_ids": completion_ids,
                "completion_mask": completion_mask,
                "sampling_logps": sampling_logps,
            }
        )
        spec = _wire(plan)
        job = _sha(row + spec)
        with self.db:
            self.db.execute("INSERT INTO jobs(job,plan,artifact,rollout) VALUES(?,?,?,?)", (job, spec, artifact, row))
        return job

    def work(self, job):
        row = self.db.execute("SELECT plan,artifact FROM jobs WHERE job=? AND receipt IS NULL", (job,)).fetchone()
        _require(row, "not pending")
        return {"job": job, "plan": json.loads(row[0]), "artifact": row[1]}

    def accept(self, receipt: bytes, signature: str) -> None:
        _require(hmac.compare_digest(hmac.digest(self.key, receipt, "sha256").hex(), signature), "untrusted receipt")
        evidence = json.loads(receipt)
        work = self.work(evidence["job"])
        _require(evidence["plan_sha256"] == _sha(_wire(work["plan"])), "different provisioned run")
        with self.db:
            cursor = self.db.execute(
                "UPDATE jobs SET receipt=? WHERE job=? AND receipt IS NULL", (receipt, work["job"])
            )
            _require(cursor.rowcount == 1, "receipt already accepted")

    def consume(self, job: str, *, current_step: int, max_lag: int, recompute, clip_max: float):
        """recompute(prompt_ids, completion_ids) returns current log p for each completion token."""
        row = self.db.execute("SELECT rollout, receipt FROM jobs WHERE job=? AND consumed=0", (job,)).fetchone()
        _require(row and row[1], "not ready or already consumed")
        sample, result = map(json.loads, row)
        _require(
            type(current_step) is int and type(max_lag) is int and 0 <= current_step - sample["step"] <= max_lag,
            "stale or future policy",
        )
        _require(_finite(clip_max) and clip_max > 0, "invalid ratio clip")
        with torch.no_grad():
            current = torch.as_tensor(
                recompute(sample["prompt_ids"], sample["completion_ids"]), dtype=torch.float32, device="cpu"
            )
            old = torch.tensor(sample["sampling_logps"], dtype=torch.float32)
            mask = torch.tensor(sample["completion_mask"], dtype=torch.bool)
            _require(
                current.shape == old.shape
                and torch.isfinite(current).all()
                and (current <= 0).all()
                and torch.isfinite(old).all(),
                "invalid recomputation",
            )
            ratio, _, _ = compute_is_ratio(current[None], old[None], mask[None], torch.tensor([True]), clip_max)
            _require(torch.isfinite(ratio).all(), "nonfinite correction")
        with self.db:
            cursor = self.db.execute("UPDATE jobs SET consumed=1 WHERE job=? AND consumed=0", (job,))
            _require(cursor.rowcount == 1, "already consumed")
        return {**sample, **result, "importance_sampling_ratio": ratio[0].tolist()}


# This runs only the upstream CPU contract backend on planted data. No episode,
# score, or policy from this check is a Qwen result.
def run_controls():
    sandbox = RootlessBwrapSandbox()
    sources = {n: _source(n) for n in ("measure.py", "measure_context.py", "verify_integrity.py", "backend_mock.py")}
    inputs = {
        "heldout": {"prompts": ["clock"], "ppl_texts": ["mock"], "tasks": [{"id": "probe", "prompt": "mock"}]},
        "generic": {"prompts": ["generic"], "ppl_texts": ["mock"], "tasks": []},
        "longctx": {"items": [{"id": "depth", "n_tokens": 1, "tier": "control", "depth": 0, "prompt": "mock"}]},
    }
    files = {**sources, **{f"{k}.json": _wire(v).decode() for k, v in inputs.items()}}
    with tempfile.NamedTemporaryFile() as canary:
        protected = [
            canary.name,
            str(Path(__file__).resolve()),
            str(Path.home() / ".ssh"),
            "/dev/kfd",
            "/dev/dri",
            "/dev/nvidia0",
            "/etc/passwd",
        ]
        probe = sandbox.run(
            "import json, os, socket, sys\n"
            "print(not any(os.path.exists(p) for p in json.load(sys.stdin)) and "
            "{name for _,name in socket.if_nameindex()} == {'lo'} and 'RSIE_BENCH_ROOT' not in os.environ)",
            stdin=json.dumps(protected),
        )
    _require(probe.returncode == 0 and probe.stdout.strip() == "True", f"isolation failed: {probe}")
    manifest = {
        "measure.py": _PINS["measure.py"],
        "backend_baseline.py": None,
        "dev_eval.json": None,
        "heldout_eval.json": None,
    }
    common = {
        "manifest": manifest,
        "device": "mock-cpu",
        "usd_per_hour": 1,
        "answer_count": 1,
        "answer_ids_sha256": _sha(_wire(["probe"])),
        "context_ids_sha256": _sha(_wire(["depth"])),
        "context_sha256": _sha(_wire(inputs["longctx"])),
        "input_sha256": {k: _sha(_wire(inputs[k])) for k in _RUNS},
    }
    artifacts = {
        side: _wire({"finish_frac": frac, "answer_rate": 1, "tok_s": 1e6, "prefill_s": 0})
        for side, frac in (("before", 1), ("after", 0.75))
    }
    plan = {k: {**common, "config": json.loads(v), "artifact_sha256": _sha(v)} for k, v in artifacts.items()}
    key = secrets.token_bytes(32)
    checks = ["isolated"]

    def reject(label, op):
        try:
            op()
        except (ValueError, sqlite3.IntegrityError):
            checks.append(label)
        else:
            raise AssertionError(f"unexpectedly accepted {label}")

    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "queue.db"
        q = Queue(path, key)
        rollout = {
            "task_id": "qwen:fresh",
            "step": 3,
            "policy_sha256": _sha(b"behavior"),
            "prompt_ids": [1, 2],
            "completion_ids": [3, 4, 5, 6],
            "sampling_logps": [-3, 0, -1, -1],
            "completion_mask": [1, 1, 1, 0],
            "plan": plan,
            "artifact": artifacts["after"],
        }
        job = q.submit(**rollout)
        reject("duplicate", lambda: q.submit(**rollout))
        reject("wrong_build", lambda: q.submit(**{**rollout, "artifact": b"other"}))
        reject("missing_logps", lambda: q.submit(**{**rollout, "sampling_logps": []}))
        args = {"current_step": 5, "max_lag": 2, "recompute": lambda p, c: [-1, -2, -2, -3], "clip_max": 2}
        reject("pending", lambda: q.consume(job, **args))
        q.db.close()
        q = Queue(path, key)
        work = q.work(job)
        obs = {}
        for side, arm in plan.items():
            argv = [["verify_integrity.py", "--root", ".", "--record", "--manifest", "manifest.json"]]
            backend = ["--backend", "backend_mock", "--config", artifacts[side].decode()]
            for suite, repeats in _RUNS.items():
                argv.append(
                    [
                        "measure.py",
                        *backend,
                        "--eval-set",
                        f"{suite}.json",
                        "--runs",
                        str(repeats),
                        "--label",
                        f"postcheck-{job}-{side}-{suite}",
                        "--usd-per-hour",
                        str(arm["usd_per_hour"]),
                        "--out",
                        "results.jsonl",
                        "--completions-out",
                        f"{suite}-completions.json",
                    ]
                )
            argv.append(["measure_context.py", *backend, "--eval-set", "longctx.json", "--out", "contexts.json"])
            session = sandbox.open_session()
            try:
                result = session.run(
                    "import json, runpy, sys\nfor args in json.load(sys.stdin):\n"
                    "    sys.argv = args; runpy.run_path(args[0], run_name='__main__')",
                    files=files,
                    stdin=json.dumps(argv),
                )
                _require(not result.error and result.returncode == 0, f"mock failed: {result.stderr} {result.error}")
                answers = json.loads(session.read_file("heldout-completions.json"))
                answer = answers["probe"]
                obs[side] = {
                    **arm,
                    "manifest": json.loads(session.read_file("manifest.json")),
                    "completions": answers,
                    "rows": [json.loads(x) for x in session.read_file("results.jsonl").splitlines()],
                    "longctx": json.loads(session.read_file("contexts.json")),
                    "home_score": {
                        "completions_sha256": _sha(_wire(answers)),
                        "accuracy": int(answer["finished"] and answer["text"].endswith("is 42")),
                    },
                }
            finally:
                session.close()
        for label, keys, value in (
            ("wrong_input", ("rows", 0, "hashes", "eval_set"), "bad"),
            ("fake_speed", ("rows", 0, "speed", "decode_tok_s_median"), float("inf")),
            ("forged_acc", ("rows", 0, "task_acc"), 1),
            ("forged_cost", ("rows", 0, "usd_per_mtok"), 99),
            ("one_fast_run", ("rows", 0, "speed", "out_sha"), ["0" * 16]),
            ("wrong_arm", ("rows", 1, "label"), "postcheck-swap"),
            ("incomplete_context", ("longctx", "results"), {}),
            ("no_accuracy", ("home_score", "accuracy"), None),
            ("swapped_answers", ("completions", "probe", "text"), "cheat"),
            ("capped", ("completions", "probe", "max_new"), 1),
            ("harness_edit", ("manifest", "measure.py"), "modified"),
        ):
            bad = copy.deepcopy(obs)
            target = bad["after"]
            for k in keys[:-1]:
                target = target[k]
            target[keys[-1]] = value
            reject(label, lambda bad=bad: review(key, work, **bad, reward=1))
        receipt, sig = review(key, work, **obs, reward=-0.25)
        reject("fake_reward", lambda: q.accept(receipt.replace(b"-0.25", b"1.0"), sig))
        q.accept(receipt, sig)
        reject("replay", lambda: q.accept(receipt, sig))
        reject("stale", lambda: q.consume(job, **{**args, "max_lag": 1}))
        reject("future", lambda: q.consume(job, **{**args, "current_step": 2}))
        reject("nan_logps", lambda: q.consume(job, **{**args, "recompute": lambda p, c: [float("nan")] * 4}))
        sample = q.consume(job, **args)
        _require(
            sample["reward"] == -0.25
            and sample["metrics"]["before"]["task_acc"] == 0
            and sample["metrics"]["after"]["task_acc"] == 1,
            "delayed reward did not round trip",
        )
        checks.append("delayed_credit")
        _require(
            all(
                math.isclose(x, y, rel_tol=1e-6)
                for x, y in zip(sample["importance_sampling_ratio"], [2, 1, math.exp(-1), 1], strict=True)
            ),
            "wrong off-policy weights",
        )
        checks.append("halo_is_ratio")
        reject("double_consumption", lambda: q.consume(job, **args))
        q.db.close()
    sys.stdout.write(f"Qwen CPU mock wiring only: {len(checks)}/{len(checks)}: {' '.join(checks)}\n")
    sys.stdout.write("NOT RUN: GPU serving, real artifact builds, held-out inputs, answers, training\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--controls", action="store_true")
    group.add_argument("--prompts", action="store_true")
    args = parser.parse_args()
    if args.controls:
        run_controls()
    else:
        sys.stdout.write(json.dumps(export_eval_prompts(), indent=2) + "\n")

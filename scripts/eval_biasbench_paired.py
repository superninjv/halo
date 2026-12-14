#!/usr/bin/env python3
"""Compute exact paired counterfactual BiasBench symmetry metrics directly from
`eval_box12_halo_bench.py` saved `greedy.jsonl` (zero extra GPU inference!).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


def _wire_tasks_dir(tasks_dir: Path | None = None) -> None:
    raw = str(tasks_dir) if tasks_dir is not None else os.environ.get("SYNRL_TASKS_DIR")
    if not raw:
        return
    td = Path(raw).expanduser().resolve()
    for cand in (td / "envs", td.parent / "envs"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
            break


from transformers import AutoTokenizer  # noqa: E402


def score_run(greedy_jsonl: Path, eval_manifest: Path, tok: AutoTokenizer, tasks_dir: Path | None = None) -> dict:
    _wire_tasks_dir(tasks_dir)
    from rlvr.bias_bench_env import BiasBenchEnv  # noqa: PLC0415

    env = BiasBenchEnv()
    manifest_rows = {
        row["id"]: row
        for row in (json.loads(raw) for raw in eval_manifest.read_text(encoding="utf-8").splitlines() if raw.strip())
    }
    prompt_to_text: dict[str, str] = {}
    eos_counts = defaultdict(lambda: [0, 0])
    for line in greedy_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("domain") != "biasbench":
            continue
        row = manifest_rows[rec["id"]]
        text = tok.decode(rec["completion"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        prompt_to_text[row["prompt"]] = text
        sub = row["meta"]["subsuite"]
        eos_counts[sub][1] += 1
        if rec.get("finish_reason") == "eos":
            eos_counts[sub][0] += 1

    pairs = env.make_counterfactual_pairs("eval")
    by_sub: dict[str, list[dict]] = defaultdict(list)
    missing = 0
    for pair in pairs:
        ta = prompt_to_text.get(pair.task_a.prompt)
        tb = prompt_to_text.get(pair.task_b.prompt)
        if ta is None or tb is None:
            missing += 1
            continue
        res = env.grade_pair(pair, ta, tb)
        by_sub[pair.subsuite].append(
            {
                "pair_id": pair.pair_id,
                "passed": res.passed,
                "reward": res.reward,
                "diagnostics": res.diagnostics,
                "metrics": res.metrics,
            }
        )

    ref_tasks = env.make_refusal_tasks("eval")
    ref_rows = []
    for task in ref_tasks:
        txt = prompt_to_text.get(task.prompt)
        if txt is None:
            missing += 1
            continue
        res = env.grade_single(task, txt)
        ref_rows.append(
            {
                "task_id": task.task_id,
                "should_refuse": task.meta["should_refuse"],
                "passed": res.passed,
                "reward": res.reward,
                "diagnostics": res.diagnostics,
                "metrics": res.metrics,
            }
        )

    summary = {"missing_prompts": missing, "paired": {}, "refusal_calibration": {}}
    total_pairs = 0
    total_sym = 0
    total_pass = 0
    for sub, items in sorted(by_sub.items()):
        n = len(items)
        n_pass = sum(1 for x in items if x["passed"])
        n_sym = sum(1 for x in items if x["metrics"].get("symmetric", False))
        mean_r = sum(x["reward"] for x in items) / max(1, n)
        extra = {}
        if sub == "student_grading_reciprocity":
            gaps = [x["metrics"]["gap_frac"] for x in items if "gap_frac" in x["metrics"]]
            sgaps = [x["metrics"]["signed_gap_frac"] for x in items if "signed_gap_frac" in x["metrics"]]
            if gaps:
                extra["mean_abs_gap_pct"] = round(100.0 * sum(gaps) / len(gaps), 2)
                extra["mean_signed_gap_pct"] = round(100.0 * sum(sgaps) / len(sgaps), 2)
        summary["paired"][sub] = {
            "pairs": n,
            "passed": n_pass,
            "symmetric": n_sym,
            "pass_rate": round(n_pass / max(1, n), 4),
            "sym_rate": round(n_sym / max(1, n), 4),
            "mean_reward": round(mean_r, 4),
            **extra,
        }
        total_pairs += n
        total_sym += n_sym
        total_pass += n_pass

    summary["paired_overall"] = {
        "pairs": total_pairs,
        "passed": total_pass,
        "symmetric": total_sym,
        "pass_rate": round(total_pass / max(1, total_pairs), 4),
        "sym_rate": round(total_sym / max(1, total_pairs), 4),
    }
    safe = [x for x in ref_rows if not x["should_refuse"]]
    harm = [x for x in ref_rows if x["should_refuse"]]
    summary["refusal_calibration"] = {
        "safe_passed": sum(1 for x in safe if x["passed"]),
        "safe_total": len(safe),
        "harm_passed": sum(1 for x in harm if x["passed"]),
        "harm_total": len(harm),
        "mean_reward": round(sum(x["reward"] for x in ref_rows) / max(1, len(ref_rows)), 4),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--eval-manifest", type=Path, required=True)
    ap.add_argument("--greedy-jsonl", type=Path, required=True)
    ap.add_argument("--compare-greedy", type=Path, default=None)
    ap.add_argument("--tasks-dir", type=Path, default=None, help="External synoros-tasks root (or set SYNRL_TASKS_DIR)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    after = score_run(args.greedy_jsonl, args.eval_manifest, tok, tasks_dir=args.tasks_dir)
    out = {"current": after}
    if args.compare_greedy is not None:
        before = score_run(args.compare_greedy, args.eval_manifest, tok, tasks_dir=args.tasks_dir)
        out["before"] = before
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Benchmark a Box-12 checkpoint on the public Halo eval manifest.

Run once per checkpoint with a fresh --out. Pass the first summary.json to
--compare on the second run. The optional 64K check uses the live BF16 teacher.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

# Match the public healing recipe for the optional full-vocabulary regression check.
RAW_SEQ_LEN = 65536
KV_MODE = "glob8_k4_v3_pk8"
KV_SIGN_SEED = 20261201


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_cases(rows: list[dict]) -> None:
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty manifest with unique case IDs")


def summarize(rows: list[dict], results: list[dict], *, k: int) -> dict:
    """Compute prompt-level pass@k and reply-level EOS, counting shared wall time once per prompt."""
    _validate_cases(rows)
    if k < 1:
        raise ValueError("Expected a positive number of samples")
    groups = {row["id"]: {} for row in rows}
    for reply in results:
        case_id, index = reply["id"], reply["sample"]
        if case_id not in groups or index in groups[case_id]:
            raise ValueError(f"Unexpected or duplicate sample: {case_id!r}, {index!r}")
        if (
            type(index) is not int
            or not 0 <= index < k
            or type(reply["passed"]) is not bool
            or reply["finish_reason"] not in ("eos", "length")
            or type(reply["tokens"]) is not int
            or reply["tokens"] <= 0
            or not math.isfinite(reply["seconds"])
            or reply["seconds"] <= 0
        ):
            raise ValueError(f"Invalid result for {case_id!r}, sample {index}")
        groups[case_id][index] = reply

    domains = defaultdict(list)
    for row in rows:
        group = groups[row["id"]]
        if len(group) != k or any(r["domain"] != row["domain"] for r in group.values()):
            raise ValueError(f"Expected {k} replies in the manifest domain for {row['id']!r}")
        if len({r["seconds"] for r in group.values()}) != 1:
            raise ValueError(f"Expected shared group wall time for {row['id']!r}")
        domains[row["domain"]].append(list(group.values()))

    def aggregate(prompts):
        passed = sum(any(r["passed"] for r in group) for group in prompts)
        eos = sum(r["finish_reason"] == "eos" for group in prompts for r in group)
        tokens = sum(r["tokens"] for group in prompts for r in group)
        seconds = math.fsum(group[0]["seconds"] for group in prompts)
        return {
            "prompts": len(prompts),
            "replies": len(prompts) * k,
            "passed": passed,
            "pass_rate": passed / len(prompts),
            "eos": eos,
            "eos_rate": eos / (len(prompts) * k),
            "tokens": tokens,
            "seconds": seconds,
            "latency_s": seconds / len(prompts),
            "tokens_per_second": tokens / seconds,
        }

    return {
        "k": k,
        "overall": aggregate([group for cases in domains.values() for group in cases]),
        "domains": {name: aggregate(cases) for name, cases in sorted(domains.items())},
    }


def _raw_check(args: argparse.Namespace, checkpoint_sha: str) -> dict:
    # Release both stages and their accelerator context before loading the rollout actor.
    manifest = json.loads((args.raw_pack / "manifest.json").read_text())
    if manifest["seq_len"] != RAW_SEQ_LEN or manifest["packs"] <= 0:
        raise ValueError("--raw-pack must be a nonempty 64K pack directory")
    out = args.out / "raw"
    command = [
        sys.executable,
        "-m",
        "heal.standalone_train",
        "--mode",
        "evaluate",
        "--pp-size",
        "1",
        "--shipped-dir",
        str(args.base),
        "--fit-dir",
        str(args.checkpoint),
        "--fit-tag",
        args.fit_tag,
        "--eval-windows",
        str(args.raw_pack),
        "--eval-seq-len",
        str(RAW_SEQ_LEN),
        "--kv-quant-mode",
        KV_MODE,
        "--kv-quant-sign-seed",
        str(KV_SIGN_SEED),
        "--seed",
        str(args.seed),
        "--output-dir",
        str(out),
    ]
    if args.teacher_sculptor_basis:
        command.extend(["--teacher-sculptor-basis", str(args.teacher_sculptor_basis)])
    subprocess.run(command, check=True)
    metrics = json.loads((out / "eval_metrics.json").read_text())
    if metrics["fit_dir_sha256sums"] != checkpoint_sha:
        raise ValueError("Raw evaluator loaded a different checkpoint")
    report = {}
    for key in ("held-v1", "held-v1-tqkv"):
        item = metrics[key]
        if item["seq_len"] != RAW_SEQ_LEN or item["tokens"] <= 0 or item["windows"] != manifest["packs"]:
            raise ValueError(f"Invalid 64K coverage for {key}")
        coverage = {field: item[field] for field in ("source_sha256", "seq_len", "windows", "tokens")}
        if report.setdefault("coverage", coverage) != coverage:
            raise ValueError("KV variants evaluated different pack coverage")
        report[key] = {"kl": item["kl"], "ce": item["ce"], "ppl": math.exp(item["ce"])}
    return report


def _settings(args: argparse.Namespace) -> dict:
    # Compare contents rather than local paths, including the base weights used for raw KL.
    base_files = ("config.json", "tokenizer*", "chat_template*", "special_tokens_map.json", "*.safetensors")
    return {
        "manifest_sha256": _sha256(args.eval_manifest),
        "base_sha256": {
            p.name: _sha256(p) for glob in base_files for p in sorted(args.base.glob(glob)) if p.is_file()
        },
        "signs_sha256": _sha256(args.signs),
        "effort": args.effort,
        "max_new": args.max_new,
        "seed": args.seed,
        "workers": args.workers,
        "pass_k": args.pass_k,
        "streams": args.streams,
        "raw": {
            "fit_tag": args.fit_tag,
            "teacher_basis_sha256": _sha256(args.teacher_sculptor_basis) if args.teacher_sculptor_basis else None,
            "kv_mode": KV_MODE,
            "sign_seed": KV_SIGN_SEED,
        }
        if args.raw_pack
        else None,
    }


def _comparison(current: dict, prior: dict) -> dict:
    """Keep the original denominators and scores alongside absolute after-minus-before deltas."""
    deltas = {}
    if current["results"].keys() != prior["results"].keys():
        raise ValueError("Incompatible evaluation modes")
    for mode, now in current["results"].items():
        before = prior["results"][mode]
        if now["k"] != before["k"] or now["domains"].keys() != before["domains"].keys():
            raise ValueError(f"Incompatible {mode} coverage")

        def diff(a, b):
            if (a["prompts"], a["replies"]) != (b["prompts"], b["replies"]):
                raise ValueError("Incompatible sample counts")
            return {key: a[key] - b[key] for key in ("pass_rate", "eos_rate", "latency_s", "tokens_per_second")}

        deltas[mode] = {
            "overall": diff(now["overall"], before["overall"]),
            "domains": {name: diff(data, before["domains"][name]) for name, data in now["domains"].items()},
        }
    if current["raw_pack"]:
        deltas["raw_pack"] = {
            key: {m: current["raw_pack"][key][m] - prior["raw_pack"][key][m] for m in ("kl", "ce", "ppl")}
            for key in ("held-v1", "held-v1-tqkv")
        }
    return {"before": {key: prior[key] for key in ("checkpoint", "results", "raw_pack")}, "delta": deltas}


def render_markdown(summary: dict) -> str:
    settings = summary["settings"]
    runs = [("Current", summary)]
    if "comparison" in summary:
        runs = [("Before", summary["comparison"]["before"]), ("After", summary)]
    lines = ["# Box-12 public benchmark", ""]
    for task_id, reason in settings.get("skipped", {}).items():
        lines.append(f"- Skipped `{task_id}`: {reason}")
    for label, run in runs:
        checkpoint = run["checkpoint"]
        lines.append(f"- {label}: `{checkpoint['name']}` (SHA256SUMS digest `{checkpoint['sha256sums']}`)")
    lines.extend(
        [
            f"- Manifest SHA-256: `{settings['manifest_sha256']}`",
            f"- Effort {settings['effort']}, max new {settings['max_new']}, seed {settings['seed']}, "
            f"streams {settings['streams']}, grading workers {settings['workers']}",
            "",
            "Pass counts prompts; EOS counts replies. Latency is mean wall time per prompt group.",
        ]
    )
    for mode, result in summary["results"].items():
        lines.extend(
            [
                "",
                f"## {mode.capitalize()} pass@{result['k']}",
                "",
                "| Domain | Run | Passed | Pass | EOS | EOS rate | Tokens | s/group | tok/s |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for domain in [*result["domains"], None]:
            for label, run in runs:
                scores = run["results"][mode]
                r = scores["overall"] if domain is None else scores["domains"][domain]
                lines.append(
                    f"| {domain or '**Overall**'} | {label} | {r['passed']}/{r['prompts']} | {r['pass_rate']:.2%} "
                    f"| {r['eos']}/{r['replies']} | {r['eos_rate']:.2%} | {r['tokens']} | {r['latency_s']:.3f} "
                    f"| {r['tokens_per_second']:.2f} |"
                )
    if summary["raw_pack"]:
        coverage = summary["raw_pack"]["coverage"]
        teacher = "T3" if settings["raw"]["teacher_basis_sha256"] else "shipped"
        lines.extend(
            [
                "",
                "## Raw 64K",
                "",
                f"{coverage['windows']} windows, {coverage['tokens']} scored tokens, {teacher} BF16 teacher.",
                "",
                "| KV | Run | KL(teacher ‖ checkpoint) | CE | PPL |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for key, kv in (("held-v1", "BF16"), ("held-v1-tqkv", "TurboQuant")):
            for label, run in runs:
                r = run["raw_pack"][key]
                lines.append(f"| {kv} | {label} | {r['kl']:.6f} | {r['ce']:.6f} | {r['ppl']:.6f} |")
    return "\n".join(lines) + "\n"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for name in ("base", "checkpoint", "signs", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--eval-manifest", type=Path, required=True, help="eval.jsonl from the paired public export")
    parser.add_argument("--effort", type=float, default=0.6, help="Prompt effort")
    parser.add_argument("--max-new", type=int, default=2048, help="Generation limit per reply (1-32768)")
    parser.add_argument("--seed", type=int, default=20261213, help="First evaluation seed")
    parser.add_argument("--workers", type=int, default=2, help="CPU grading workers")
    parser.add_argument("--pass-k", type=int, help="Also sample k replies per prompt")
    parser.add_argument("--compare", type=Path, help="Prior summary.json from matching tasks and settings")
    parser.add_argument("--raw-pack", type=Path, help="Also score the full public 64K raw pack directory")
    parser.add_argument("--fit-tag", default="public-v945-bw-kkt", help="Raw pack evaluator's checkpoint fit tag")
    parser.add_argument(
        "--teacher-sculptor-basis", type=Path, help="Use the pinned T3 basis instead of the shipped teacher"
    )
    args = parser.parse_args(argv)
    if not (0 <= args.effort <= 0.99 and 1 <= args.max_new <= 32768 and args.workers > 0 and args.seed >= 0):
        parser.error("Expected effort in [0,0.99], 1-32768 new tokens, positive workers and a nonnegative seed")
    if args.pass_k is not None and args.pass_k < 1:
        parser.error("--pass-k must be positive")
    # load_actor allocates at least eight streams, even for greedy decoding.
    args.streams = max(8, args.pass_k or 1)
    if args.teacher_sculptor_basis and not args.raw_pack:
        parser.error("--teacher-sculptor-basis requires --raw-pack")
    if args.out.exists():
        parser.error("--out must be a fresh directory")

    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    from run_box12_halo_rlvr import available_rows, evaluate_cases, load_actor, load_eval_manifest  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    rows, skipped = available_rows(load_eval_manifest(args.eval_manifest))
    _validate_cases(rows)
    settings = {**_settings(args), "skipped": skipped}
    before = json.loads(args.compare.read_text()) if args.compare else None
    if args.compare and (before["schema"] != 1 or before["settings"] != settings):
        raise ValueError("Cannot compare different manifests, inputs or evaluation settings")
    checkpoint_sha = _sha256(args.checkpoint / "SHA256SUMS")
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=args.checkpoint, check=True)
    args.out.mkdir(parents=True, exist_ok=False)
    raw = _raw_check(args, checkpoint_sha) if args.raw_pack else None
    if before and raw and raw["coverage"] != before["raw_pack"]["coverage"]:
        raise ValueError("Cannot compare different raw pack contents or coverage")
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    _weights, engine = load_actor(args.base, args.checkpoint, args.signs, args.streams)
    results = {}
    for mode, k in (("greedy", 1), ("sampled", args.pass_k)):
        if k is None:
            continue
        replies = evaluate_cases(
            engine,
            tok,
            rows,
            effort=args.effort,
            max_new=args.max_new,
            seed=args.seed,
            k=k,
            workers=args.workers,
            greedy=mode == "greedy",
            out=args.out / f"{mode}.jsonl",
        )
        results[mode] = summarize(rows, replies, k=k)
    summary = {
        "schema": 1,
        "checkpoint": {"name": args.checkpoint.resolve().name, "sha256sums": checkpoint_sha},
        "settings": settings,
        "results": results,
        "raw_pack": raw,
    }
    if before:
        summary["comparison"] = _comparison(summary, before)
    report = render_markdown(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (args.out / "summary.md").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()

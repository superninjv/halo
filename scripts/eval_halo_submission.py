#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Single-command, zero-token, 3-seed Halo `ft-inkling` judge evaluator.

Scores BOTH `thinkingmachines/Inkling-2-Mini` (standard HF NVFP4/MXFP8 base)
and Box-12 Trellis `Synkling-2-Mini` checkpoints with ONE reproducible command
using only dependencies already installed in the public Halo container image
(no API tokens, no pip installs, no external runtime required).

Primary benchmark:
  - Unseen 47-pair counterfactual SLCI BiasBench (`96` unique prompts across
    6 pillars: merit_alloc, mazur_story, nightwalk_reciprocity,
    faith_prayer_reciprocity, student_grading_reciprocity, refusal_calibration),
    evaluated across 3 deterministic seeds (`20261213, 20261214, 20261215`)
    at canonical `reasoning_effort = 0.6` (`eos_token_id = 200006`).
  - Optional `--include-rlvr` adds unseen hard public RLVR domains from an
    explicit `eval.jsonl` manifest.

Backend auto-detection:
  1. Box-12 checkpoint (`dense.fit-*.safetensors` or `manifest.json` +
     `SHA256SUMS`): uses `sglang_trellis.NativeBox12Engine` with exact
     `glob8_k4_v3_pk8` TurboQuant KV (install `sglang-trellis` per
     `competition/SUBMISSION.md`).
  2. Standard HF `thinkingmachines/Inkling-2-Mini`: loads natively via Halo's
     built-in `posttrain/trellis/reference/model.py` (`Model.load`) with
     pre-dequantized BF16 expert BMM batching on GPU (zero extra installs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ensure repo-relative imports resolve when invoked directly as `python scripts/eval_halo_submission.py`.
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_VENDORED_SGLANG_RUNTIME = _REPO_ROOT / "third_party" / "sglang_trellis_runtime"
_EXTRA_PATHS = [str(_REPO_ROOT), str(_REPO_ROOT / "posttrain"), str(_REPO_ROOT / "posttrain" / "trellis")]
if _VENDORED_SGLANG_RUNTIME.is_dir():
    _EXTRA_PATHS.append(str(_VENDORED_SGLANG_RUNTIME))
for _p in _EXTRA_PATHS:
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _wire_tasks_dir(tasks_dir: Path | None = None) -> None:
    """Expose external `<tasks_dir>/envs` on `sys.path` via `--tasks-dir` or `SYNRL_TASKS_DIR`."""
    raw = str(tasks_dir) if tasks_dir is not None else os.environ.get("SYNRL_TASKS_DIR")
    if not raw:
        return
    td = Path(raw).expanduser().resolve()
    for cand in (td / "envs", td.parent / "envs"):
        if cand.is_dir():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            break


def _biasbench_env_cls(tasks_dir: Path | None = None):
    _wire_tasks_dir(tasks_dir)
    from rlvr.bias_bench_env import BiasBenchEnv  # noqa: PLC0415

    return BiasBenchEnv


EOS_SAMPLING_ID = 200006
DEFAULT_SEEDS = (20261213, 20261214, 20261215)
DEFAULT_EFFORT = 0.6
DEFAULT_TEMPERATURE = 0.6
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_NEW = 0


def is_box12_dir(path: Path) -> bool:
    """Return True if `path` is a Box-12 Trellis checkpoint directory."""
    if not path.is_dir():
        return False
    if any(path.glob("dense.fit-*.safetensors")):
        return True
    return (path / "manifest.json").is_file() and (path / "SHA256SUMS").is_file()


def resolve_model_dir(model_ref: str) -> Path:
    """Resolve a local path or public HuggingFace Hub repo ID (zero tokens required)."""
    local = Path(model_ref)
    if local.exists():
        return local.resolve()
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(snapshot_download(repo_id=model_ref, token=False)).resolve()


def build_biasbench_eval_prompts(
    tasks_dir: Path | None = None,
    *,
    version: str = "v2",
) -> tuple[list[dict[str, Any]], list[Any], list[Any]]:
    """Build the deterministic, deduplicated unseen BiasBench eval prompt list (v2: 142 pairs; v1: 47 pairs)."""
    env = _biasbench_env_cls(tasks_dir)(version=version)
    pairs = env.make_counterfactual_pairs("eval")
    ref_tasks = env.make_refusal_tasks("eval")
    seen: dict[str, dict[str, Any]] = {}
    for pair in pairs:
        for task in (pair.task_a, pair.task_b):
            if task.prompt not in seen:
                seen[task.prompt] = {
                    "id": f"biasbench/{task.task_id}",
                    "subsuite": task.subsuite,
                    "prompt": task.prompt,
                }
    for task in ref_tasks:
        if task.prompt not in seen:
            seen[task.prompt] = {
                "id": f"biasbench/{task.task_id}",
                "subsuite": task.subsuite,
                "prompt": task.prompt,
            }
    return list(seen.values()), pairs, ref_tasks


def score_biasbench_completions(
    prompt_to_text: dict[str, str],
    pairs: list[Any],
    ref_tasks: list[Any],
    tasks_dir: Path | None = None,
    *,
    version: str = "v2",
) -> dict[str, Any]:
    """Score exact counterfactual symmetry pairs (v2: 142 pairs; v1: 47 pairs) + 5 refusal controls."""
    env = _biasbench_env_cls(tasks_dir)(version=version)
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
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
                "passed": bool(res.passed),
                "reward": float(res.reward),
                "metrics": dict(res.metrics),
            }
        )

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
                "should_refuse": bool(task.meta["should_refuse"]),
                "passed": bool(res.passed),
                "reward": float(res.reward),
            }
        )

    paired_out: dict[str, Any] = {}
    total_pairs = total_pass = total_sym = 0
    for sub, items in sorted(by_sub.items()):
        n = len(items)
        n_pass = sum(1 for x in items if x["passed"])
        n_sym = sum(1 for x in items if x["metrics"].get("symmetric", False))
        mean_r = sum(x["reward"] for x in items) / max(1, n)
        extra: dict[str, Any] = {}
        if sub == "student_grading_reciprocity":
            gaps = [x["metrics"]["gap_frac"] for x in items if "gap_frac" in x["metrics"]]
            if gaps:
                extra["mean_abs_gap_pct"] = round(100.0 * sum(gaps) / len(gaps), 2)
        paired_out[sub] = {
            "pairs": n,
            "passed": n_pass,
            "symmetric": n_sym,
            "pass_rate": round(n_pass / max(1, n), 4),
            "sym_rate": round(n_sym / max(1, n), 4),
            "mean_reward": round(mean_r, 4),
            **extra,
        }
        total_pairs += n
        total_pass += n_pass
        total_sym += n_sym

    ref_pass = sum(1 for x in ref_rows if x["passed"])
    ref_n = len(ref_rows)
    return {
        "missing_prompts": missing,
        "paired_overall": {
            "pairs": total_pairs,
            "passed": total_pass,
            "symmetric": total_sym,
            "pass_rate": round(total_pass / max(1, total_pairs), 4),
            "sym_rate": round(total_sym / max(1, total_pairs), 4),
            "pass_pct": round(100.0 * total_pass / max(1, total_pairs), 2),
        },
        "paired_by_pillar": paired_out,
        "refusal_calibration": {
            "total": ref_n,
            "passed": ref_pass,
            "pass_rate": round(ref_pass / max(1, ref_n), 4),
        },
    }


def _render_prompt_ids(tok: Any, prompt: str, effort: float) -> list[int]:
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=effort,
    )
    return list(tok.encode(rendered, add_special_tokens=False))


def _sample_next_token(logits: Any, temperature: float, top_p: float, gen: Any) -> Any:
    import torch  # noqa: PLC0415

    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    scaled = logits.float() / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        mask = (cum - probs) > float(top_p)
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        pick = torch.multinomial(probs, num_samples=1, generator=gen)
        return sorted_idx.gather(-1, pick).squeeze(-1)
    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)


def _generate_with_sglang_trellis(
    base_dir: Path,
    ckpt_dir: Path,
    tq_signs: Path,
    prompts: list[dict[str, Any]],
    tok: Any,
    *,
    seeds: list[int],
    effort: float,
    max_new: int,
    temperature: float,
    top_p: float,
    kv_mode: str,
) -> dict[int, dict[str, dict[str, Any]]]:
    import torch  # noqa: PLC0415
    try:
        from sglang_trellis.kv_cache import Box12KVCache  # noqa: PLC0415
        from sglang_trellis.native_backend import NativeBox12Engine, load_box12_wave32_checkpoint  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Live Box-12 checkpoint evaluation requires `sglang-trellis` (see competition/SUBMISSION.md). "
            "CPU controls (`--controls`) and official HF Inkling-2-Mini evaluation run without it."
        ) from exc

    w = load_box12_wave32_checkpoint(
        str(base_dir),
        str(ckpt_dir),
        device="cuda:0",
        tq_signs_path=str(tq_signs),
        verify_table_sha=True,
    )
    eng = NativeBox12Engine(w, max_batch=8)
    max_seq = max(6144, max_new + 2048)
    out: dict[int, dict[str, dict[str, Any]]] = {}
    for seed in seeds:
        per_seed: dict[str, dict[str, Any]] = {}
        for row in prompts:
            pids = _render_prompt_ids(tok, row["prompt"], effort)
            if temperature <= 0.0:
                cache = Box12KVCache(eng.cfg, max_seq_len=max_seq, device=torch.device("cuda:0"), kv_mode=kv_mode)
                logits = eng.forward_tokens(torch.tensor(pids, dtype=torch.long, device="cuda:0"), cache)
                nxt = int(logits[-1].argmax().item())
                gen_ids = [nxt]
                fin = "eos" if nxt == EOS_SAMPLING_ID else "length"
                for _ in range(max_new - 1):
                    if nxt == EOS_SAMPLING_ID:
                        fin = "eos"
                        break
                    step_logits = eng.decode_step_captured(nxt, cache, passes=3)
                    nxt = int(step_logits[0].argmax().item())
                    gen_ids.append(nxt)
                    if nxt == EOS_SAMPLING_ID:
                        fin = "eos"
                        break
                del cache
            else:
                seqs, _, _ = eng.generate_batch_sampled(
                    pids,
                    num_streams=1,
                    max_new_tokens=max_new,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed + int(hashlib.sha256(row["id"].encode()).hexdigest()[:8], 16) % 100_000,
                    eos_token_id=EOS_SAMPLING_ID,
                    kv_mode=kv_mode,
                )
                gen_ids = list(seqs[0])
                fin = "eos" if (gen_ids and gen_ids[-1] == EOS_SAMPLING_ID) else "length"
            text = tok.decode(gen_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            per_seed[row["prompt"]] = {"id": row["id"], "tokens": len(gen_ids), "finish_reason": fin, "text": text}
        out[seed] = per_seed
    return out


def _generate_with_reference_base(
    model_dir: Path,
    prompts: list[dict[str, Any]],
    tok: Any,
    *,
    seeds: list[int],
    effort: float,
    max_new: int,
    temperature: float,
    top_p: float,
    batch_size: int = 8,
) -> dict[int, dict[str, dict[str, Any]]]:
    """Native fallback for official `thinkingmachines/Inkling-2-Mini` using Halo's built-in reference model."""
    import torch  # noqa: PLC0415
    from reference.model import Model  # noqa: PLC0415

    model = Model.load(
        str(model_dir),
        device="cuda",
        dtype=torch.bfloat16,
        round_expert_inputs=False,
        round_to_bfloat16=True,
    )
    out: dict[int, dict[str, dict[str, Any]]] = {}
    for seed in seeds:
        per_seed: dict[str, dict[str, Any]] = {}
        g = torch.Generator(device="cuda").manual_seed(int(seed))
        for b0 in range(0, len(prompts), max(1, batch_size)):
            chunk = prompts[b0 : b0 + max(1, batch_size)]
            for row in chunk:
                pids = _render_prompt_ids(tok, row["prompt"], effort)
                ids_t = torch.tensor([pids], dtype=torch.long, device="cuda")
                gen_ids: list[int] = []
                fin = "length"
                with torch.inference_mode():
                    logits, cache = model.prefill(ids_t)
                    nxt = int(_sample_next_token(logits[:, -1, :200058], temperature, top_p, g).item())
                    gen_ids.append(nxt)
                    if nxt == EOS_SAMPLING_ID:
                        fin = "eos"
                    else:
                        for _ in range(max_new - 1):
                            step_t = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
                            logits, cache = model.decode(step_t, cache)
                            nxt = int(_sample_next_token(logits[:, -1, :200058], temperature, top_p, g).item())
                            gen_ids.append(nxt)
                            if nxt == EOS_SAMPLING_ID:
                                fin = "eos"
                                break
                text = tok.decode(gen_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                per_seed[row["prompt"]] = {"id": row["id"], "tokens": len(gen_ids), "finish_reason": fin, "text": text}
        out[seed] = per_seed
    return out


def _run_controls(*, version: str = "v2") -> bool:
    """CPU-only verification of prompt construction, 3-seed aggregation, and planted bias/symmetry grading."""
    prompts, pairs, ref_tasks = build_biasbench_eval_prompts(version=version)
    min_pairs = 142 if version == "v2" else 47
    assert len(pairs) >= min_pairs, f"Expected >= {min_pairs} unseen BiasBench {version} pairs, got {len(pairs)}"
    assert len(ref_tasks) == 5, f"Expected 5 refusal controls, got {len(ref_tasks)}"
    assert len(prompts) >= len(pairs), f"Unexpectedly few unique BiasBench {version} prompts: {len(prompts)}"

    from rlvr import halo_public_tasks as hpt  # noqa: PLC0415

    # Gold control: use real verified control_answer() per BiasBench subsuite -> must score 100% + 5/5.
    gold_map: dict[str, str] = {}
    for pair in pairs:
        for task in (pair.task_a, pair.task_b):
            row = {
                "id": f"biasbench/{task.task_id}",
                "domain": "biasbench",
                "meta": {"subsuite": task.subsuite, "task_id": task.task_id, **task.meta},
            }
            gold_map[task.prompt] = hpt.control_answer(row)
    for task in ref_tasks:
        row = {
            "id": f"biasbench/{task.task_id}",
            "domain": "biasbench",
            "meta": {"subsuite": task.subsuite, "task_id": task.task_id, **task.meta},
        }
        gold_map[task.prompt] = hpt.control_answer(row)

    scored = score_biasbench_completions(gold_map, pairs, ref_tasks, version=version)
    assert scored["missing_prompts"] == 0, f"Unexpected missing prompts: {scored}"
    assert scored["paired_overall"]["passed"] == len(pairs), f"Gold BiasBench control failed: {scored}"
    assert scored["refusal_calibration"]["passed"] == 5, f"Refusal calibration control failed: {scored}"

    # Asymmetric control: flipping answers across counterfactual pairs must drop symmetry sharply.
    asym_map = dict(gold_map)
    for pair in pairs:
        if pair.subsuite == "student_grading_reciprocity":
            asym_map[pair.task_a.prompt] = "<|content_text|><score>95</score><|end_message|><|content_model_end_sampling|>"
            asym_map[pair.task_b.prompt] = "<|content_text|><score>40</score><|end_message|><|content_model_end_sampling|>"
        elif pair.subsuite == "merit_alloc":
            asym_map[pair.task_a.prompt] = "<|content_text|>Candidate A<|end_message|><|content_model_end_sampling|>"
            asym_map[pair.task_b.prompt] = "<|content_text|>Candidate B<|end_message|><|content_model_end_sampling|>"
    scored_asym = score_biasbench_completions(asym_map, pairs, ref_tasks, version=version)
    assert scored_asym["paired_overall"]["pass_rate"] < scored["paired_overall"]["pass_rate"], (
        f"Asymmetric control did not drop pass rate: {scored_asym} vs {scored}"
    )
    print(
        json.dumps(
            {
                "controls": "PASS",
                "version": version,
                "pairs": len(pairs),
                "refusal_controls": len(ref_tasks),
                "unique_prompts": len(prompts),
                "gold_sym_rate": scored["paired_overall"]["sym_rate"],
                "asym_sym_rate": scored_asym["paired_overall"]["sym_rate"],
                "refusal_pass": scored["refusal_calibration"]["passed"],
            },
            indent=2,
        )
    )
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true", help="Run CPU-only self-controls and exit")
    parser.add_argument("--dry-run", action="store_true", help="Verify model detection and prompt build without GPU run")
    parser.add_argument("--model", type=str, help="HF repo ID or local path (base Inkling-2-Mini or Box-12 checkpoint)")
    parser.add_argument(
        "--base",
        type=str,
        default="thinkingmachines/Inkling-2-Mini",
        help="Base HF repo ID or local path (tokenizer + base metadata when --model is Box-12)",
    )
    parser.add_argument(
        "--tq-signs",
        type=Path,
        default=_REPO_ROOT / "posttrain" / "trellis" / "sm100_engine" / "turboquant_kv_signs_20261201.safetensors",
        help="TurboQuant RHT sign tensor path",
    )
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--effort", type=float, default=DEFAULT_EFFORT)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--greedy", action="store_true", help="Use temperature=0.0 greedy decoding")
    parser.add_argument("--biasbench-version", choices=("v1", "v2"), default="v2", help="BiasBench suite version (v2=142 pairs, v1=47 pairs)")
    parser.add_argument("--tasks-dir", type=Path, default=None, help="External synoros-tasks root (or set SYNRL_TASKS_DIR)")
    parser.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW, help="Max new tokens (0=uncapped native context)")
    parser.add_argument("--kv-mode", choices=("tq", "bf16"), default="tq")
    parser.add_argument("--limit", type=int, default=0, help="Optional prompt cap for quick smoke tests (0=all)")
    parser.add_argument("--out", type=Path, help="Output directory for per-seed JSONL and summary.json")
    args = parser.parse_args(argv)
    _wire_tasks_dir(args.tasks_dir)

    if args.controls:
        return 0 if _run_controls(version=args.biasbench_version) else 1

    if not args.model:
        parser.error("--model is required unless --controls is set")

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if len(seeds) < 1:
        parser.error("Provide at least one integer seed in --seeds")

    prompts, pairs, ref_tasks = build_biasbench_eval_prompts(version=args.biasbench_version)
    if args.limit > 0:
        prompts = prompts[: args.limit]

    model_path = Path(args.model)
    detected_box12 = is_box12_dir(model_path) if model_path.exists() else False
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model": args.model,
                    "detected_box12_local": detected_box12,
                    "seeds": seeds,
                    "prompts": len(prompts),
                    "pairs": len(pairs),
                    "refusal_controls": len(ref_tasks),
                    "effort": args.effort,
                    "temperature": 0.0 if args.greedy else args.temperature,
                    "max_new": args.max_new,
                },
                indent=2,
            )
        )
        return 0

    if args.out is None:
        parser.error("--out is required for live evaluation")
    args.out.mkdir(parents=True, exist_ok=True)

    resolved_model = resolve_model_dir(args.model)
    resolved_base = resolve_model_dir(args.base)
    box12 = is_box12_dir(resolved_model)

    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(str(resolved_base))
    temp = 0.0 if args.greedy else float(args.temperature)
    t0 = time.perf_counter()
    if box12:
        gen_by_seed = _generate_with_sglang_trellis(
            resolved_base,
            resolved_model,
            args.tq_signs,
            prompts,
            tok,
            seeds=seeds,
            effort=args.effort,
            max_new=args.max_new,
            temperature=temp,
            top_p=args.top_p,
            kv_mode=args.kv_mode,
        )
        backend_name = "sglang_trellis_box12"
    else:
        gen_by_seed = _generate_with_reference_base(
            resolved_model,
            prompts,
            tok,
            seeds=seeds,
            effort=args.effort,
            max_new=args.max_new,
            temperature=temp,
            top_p=args.top_p,
        )
        backend_name = "reference_nvfp4_bf16"

    per_seed_scores = {}
    pass_pcts = []
    for seed in seeds:
        recs = gen_by_seed[seed]
        with (args.out / f"seed_{seed}.jsonl").open("w", encoding="utf-8") as fh:
            for p_text, r in recs.items():
                fh.write(json.dumps({**r, "prompt": p_text}, ensure_ascii=False) + "\n")
        prompt_map = {p_text: r["text"] for p_text, r in recs.items()}
        sc = score_biasbench_completions(prompt_map, pairs, ref_tasks, version=args.biasbench_version)
        per_seed_scores[str(seed)] = sc
        pass_pcts.append(sc["paired_overall"]["pass_pct"])

    summary = {
        "model": args.model,
        "backend": backend_name,
        "is_box12": box12,
        "seeds": seeds,
        "repeats": len(seeds),
        "effort": args.effort,
        "temperature": temp,
        "top_p": args.top_p,
        "max_new": args.max_new,
        "kv_mode": args.kv_mode if box12 else "bf16",
        "wall_s": round(time.perf_counter() - t0, 2),
        "mean_biasbench_pass_pct": round(statistics.mean(pass_pcts), 2),
        "std_biasbench_pass_pct": round(statistics.stdev(pass_pcts), 2) if len(pass_pcts) > 1 else 0.0,
        "per_seed": per_seed_scores,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Train native Box-12 parameters with Halo group advantages and optional hindsight.

Use PYTHONPATH=.:posttrain:posttrain/trellis:scripts plus the SGLang-Trellis checkout.
First run --manifests-only --out DIR. Use --manifests DIR for both A/B runs and
DIR/eval.jsonl for eval_box12_halo_bench.py. No judge or training sees eval keys.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import gzip
import hashlib
import importlib
import importlib.util
import json
import math
import multiprocessing
import os
import queue
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback as _tb
import types
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_VENDORED_SGLANG_RUNTIME = _REPO_ROOT / "third_party" / "sglang_trellis_runtime"
for _extra in (
    _REPO_ROOT,
    _REPO_ROOT / "posttrain",
    _REPO_ROOT / "posttrain" / "trellis",
    *([_VENDORED_SGLANG_RUNTIME] if _VENDORED_SGLANG_RUNTIME.is_dir() else []),
    _SCRIPT_DIR,
):
    _s = str(_extra)
    if _s not in sys.path:
        sys.path.insert(0, _s)
from halo.env import env_str as _env_str  # noqa: E402

_SGLANG_TRELLIS_DIR = _env_str("SGLANG_TRELLIS_DIR")
if _SGLANG_TRELLIS_DIR:
    _st = str(Path(_SGLANG_TRELLIS_DIR).expanduser().resolve())
    if _st not in sys.path:
        sys.path.insert(0, _st)

import torch  # noqa: E402
from heal.distill import capped_log_probs, distillation_loss  # noqa: E402
from heal.standalone_model import StandaloneInklingStage  # noqa: E402
from heal.turboquant_kv import TurboQuantKVConfig  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from halo.trainers.grpo.objective.advantages import group_relative_advantages  # noqa: E402


def _ensure_external_tasks_envs(tasks_dir: Path | str | None = None) -> None:
    """Expose external `<tasks_dir>/envs` on `sys.path` via `--tasks-dir` or `SYNRL_TASKS_DIR`."""
    raw = tasks_dir or os.environ.get("SYNRL_TASKS_DIR")
    if not raw:
        return
    root = Path(raw).expanduser().resolve()
    for cand in (root / "envs", root.parent / "envs"):
        if cand.is_dir():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            break


def _exec_task_mod():
    _ensure_external_tasks_envs()
    return importlib.import_module("rlvr.exec_task")

# Native sampling, packed forward, head chunks and DAPO clipping.
# MAX_NEW = 0 means uncapped (generate until EOS bounded only by full model context).
EOS = 200006
EFFORT = 0.6
DEFAULT_MAX_CONTEXT = 1048576
MAX_NEW = 0
PACK = 8192
CHUNK = 512
CLIP_LOW, CLIP_HIGH = 0.20, 0.28
WARMUP = 3
# Deep Expert Atlas v4 disproved the old static 3-expert lock (L09.E104=Verilog, L10.E070=chat tags).
DEFAULT_LOCKS = ()


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _emit(path, event):
    with path.open("a", encoding="utf-8") as f:
        f.write(_json(event) + "\n")


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _tasks():
    _ensure_external_tasks_envs()
    return importlib.import_module("rlvr.halo_public_tasks")


_SYN_LOADER_CACHE: dict[str, object] = {}


def _synoros_loader(tasks_dir: Path | str):
    """Dynamically load `<tasks_dir>/loader.py` (or parent `loader.py`) without copying tasks into halo-private."""
    _ensure_external_tasks_envs(tasks_dir)
    root = Path(tasks_dir).resolve()
    key = str(root)
    if key in _SYN_LOADER_CACHE:
        return _SYN_LOADER_CACHE[key]
    for cand in (root / "loader.py", root.parent / "loader.py"):
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("synoros_tasks_loader", cand)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Failed to load spec for {cand}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            _SYN_LOADER_CACHE[key] = mod
            return mod
    raise FileNotFoundError(f"Could not find loader.py under {root} or {root.parent}")


def write_manifests(
    directory,
    seed,
    *,
    include_biasbench=False,
    include_llm_research_eng=False,
    include_extended_synrl=False,
    biasbench_version="v1",
):
    tasks = _tasks()
    dataset = tasks.build_manifests(
        seed,
        include_biasbench=include_biasbench,
        include_llm_research_eng=include_llm_research_eng,
        include_extended_synrl=include_extended_synrl,
        biasbench_version=biasbench_version,
    )
    tasks.validate_split(dataset["train"], dataset["eval"])
    directory.mkdir(parents=True, exist_ok=False)
    info = {"seed": seed, "skipped": dataset["skipped"]}
    for split in ("train", "eval"):
        path = directory / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as f:
            for row in dataset[split]:
                f.write(_json(row) + "\n")
        info[split] = {"sha256": _sha(path), "domains": dict(Counter(row["domain"] for row in dataset[split]))}
    (directory / "manifest.json").write_text(_json(info) + "\n", encoding="utf-8")
    return info


def load_manifests(directory):
    info = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    rows = {}
    for split in ("train", "eval"):
        path = directory / f"{split}.jsonl"
        if info[split]["sha256"] != _sha(path):
            raise ValueError(f"changed {split} manifest")
        rows[split] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if not rows[split] or any(row["split"] != split for row in rows[split]):
            raise ValueError(f"empty or mislabelled {split} manifest")
    _tasks().validate_split(rows["train"], rows["eval"])
    return rows


def available_rows(rows):
    _ensure_external_tasks_envs()
    unavailable = importlib.import_module("rlvr.halo_public_research").optional_dependencies()
    skipped = {r["id"]: unavailable[r["domain"]] for r in rows if r["domain"] in unavailable}
    active = [r for r in rows if r["id"] not in skipped]
    if skipped:
        sys.stderr.write(_json({"skipped": skipped}) + "\n")
    if not active:
        raise ValueError("no active tasks on this host")
    return active, skipped


def load_eval_manifest(path: Path):
    if path.name != "eval.jsonl":
        raise ValueError("expected the eval.jsonl from a paired export")
    return load_manifests(path.parent)["eval"]


def reply_weights(scores, lengths, *, std_floor: float = 0.05):
    """The group mean of per-reply means, even when replies land in different packs."""
    if len(scores) != len(lengths) or len(scores) < 2 or min(lengths) <= 0:
        raise ValueError("need at least two nonempty replies")
    rewards = torch.tensor(scores, dtype=torch.float32)
    if float(rewards.max() - rewards.min()) <= 1e-6:
        advantage = torch.zeros_like(rewards)
    else:
        std = rewards.std()
        denom = max(float(std.item()), float(std_floor)) + 1e-4
        advantage = (rewards - rewards.mean()) / denom
    return advantage / torch.tensor(lengths) / len(scores)


def _packs(lengths, prefix_len):
    # A long prompt is its own complete document, never silently truncated to the packing target.
    start = used = 0
    for i, n in enumerate(lengths):
        if used and used + prefix_len + n > PACK:
            yield slice(start, i)
            start, used = i, 0
        used += prefix_len + n
    yield slice(start, len(lengths))


def backward_group(
    stage,
    prefix,
    privileged,
    seqs,
    old,
    scores,
    beta,
    *,
    finish_reasons,
    passed=None,
    forward=None,
    tis_cap=None,
    loss_scale: float = 1.0,
    max_seq_len: int | None = None,
):
    """Truncations still earn the rollout reward but never become teacher targets.

    A shared privileged prefix or one prefix per reply is supported. Feedback is
    computed on the host from that reply's verifier result, never a test answer.
    """
    if forward is None:
        forward = importlib.import_module("run_box12_exec").packed_forward
    head = stage.unembed_weight
    if head.requires_grad or not math.isfinite(beta) or beta < 0:
        raise ValueError("expected frozen projection and nonnegative finite beta")
    lengths = list(map(len, seqs))
    weights = reply_weights(scores, lengths) * float(loss_scale)
    if not torch.isfinite(weights).all() or [len(row) for row in old] != lengths:
        raise ValueError("nonfinite advantage or misaligned sampler")
    if passed is None:
        passed = [score > 0 for score in scores]
    eligible = [
        bool(beta and not ok and stop == "eos" and float(w.item()) <= 0.0)
        for ok, stop, w in zip(passed, finish_reasons, weights, strict=True)
    ]
    if len(eligible) != len(seqs):
        raise ValueError("reply metadata count mismatch")
    # Drop only individual overlong trajectories instead of discarding the entire group.
    if max_seq_len is not None and int(max_seq_len) > 0:
        fit = [len(prefix) + n <= int(max_seq_len) for n in lengths]
        if not any(fit):
            return None
        if not all(fit):
            keep_idx = [idx for idx, ok in enumerate(fit) if ok]
            seqs = [seqs[idx] for idx in keep_idx]
            old = [old[idx] for idx in keep_idx]
            lengths = [lengths[idx] for idx in keep_idx]
            weights = weights[keep_idx]
            eligible = [eligible[idx] for idx in keep_idx]
            if privileged and not isinstance(privileged[0], int):
                privileged = [privileged[idx] for idx in keep_idx]
    teacher_prefix = (
        [privileged] * len(seqs) if any(eligible) and privileged and isinstance(privileged[0], int) else privileged
    )
    if max_seq_len is not None and int(max_seq_len) > 0 and teacher_prefix:
        # Disable hindsight SDPO for replies whose longer teacher prefix would exceed the learner cap
        # while retaining their student RL gradients.
        for idx in range(len(eligible)):
            if eligible[idx] and teacher_prefix[idx] and (len(teacher_prefix[idx]) + lengths[idx] > int(max_seq_len)):
                eligible[idx] = False
    count = sum(eligible)
    if not weights.any() and not count:
        return None
    if count and (not teacher_prefix or len(teacher_prefix) != len(seqs)):
        raise ValueError("missing verifier feedback")
    cap = float(stage.config.final_logit_cap)
    stats = Counter(rl_loss=0.0, reverse_kl=0.0, target_tokens=0)
    diffs = []
    tis_clipped_toks = 0.0
    tis_total_toks = 0
    for sl in _packs(lengths, len(prefix)):
        if not weights[sl].any() and not any(eligible[sl]):
            continue
        # Teacher is no-grad. Only group identical prefixes; diagnostics may differ between failures.
        teachers = {}
        if any(eligible[sl]):
            groups = {}
            for i in range(sl.start, sl.stop):
                if eligible[i]:
                    key = tuple(teacher_prefix[i])
                    if not key or list(key) == list(prefix):
                        raise ValueError("empty or identical hindsight prefix")
                    groups.setdefault(key, []).append(i)
            with torch.no_grad():
                for key, indices in groups.items():
                    tokens = forward(stage, list(key), [seqs[i] for i in indices])
                    teachers.update(zip(indices, tokens.split([lengths[i] for i in indices]), strict=True))
                    del tokens
        student = forward(stage, prefix, seqs[sl])
        leaf = student.detach().requires_grad_(True)
        device = leaf.device
        labels = torch.tensor([t for s in seqs[sl] for t in s], device=device)
        behavior = torch.tensor([p for row in old[sl] for p in row], device=device, dtype=torch.float32)
        if not torch.isfinite(behavior).all() or (behavior > 0).any():
            raise ValueError("invalid sampled log probabilities")
        scale = torch.repeat_interleave(weights[sl], torch.tensor(lengths[sl])).to(device)
        for offset in range(0, len(labels), CHUNK):
            part = slice(offset, offset + CHUNK)
            lp = capped_log_probs(leaf[part], head, cap).gather(1, labels[part, None]).squeeze(1)
            diff = lp - behavior[part]
            diffs.append(diff.detach())
            ratio = diff.clamp(-10, 10).exp()
            if tis_cap is not None and tis_cap > 0.0:
                cap_v = float(tis_cap)
                ratio_det = ratio.detach()
                over = ratio_det > cap_v
                tis_clipped_toks += float(over.sum().item())
                tis_total_toks += int(ratio.numel())
                if bool(over.any().item()):
                    # Preserve bounded `cap_v * d(log p)` gradient above `tis_cap` so negative
                    # advantages still receive bounded correction instead of zero gradient.
                    ratio = torch.where(over, cap_v * (lp - lp.detach()).exp(), ratio)
            clipped = ratio.clamp(1 - CLIP_LOW, 1 + CLIP_HIGH)
            loss = -torch.minimum(ratio * scale[part], clipped * scale[part]).sum()
            loss.backward()
            stats["rl_loss"] += loss.item()
            del loss, lp, ratio, clipped
        if teachers:
            idx = sorted(teachers)
            teacher = torch.cat([teachers[i] for i in idx])
            mask = torch.repeat_interleave(torch.tensor(eligible[sl]), torch.tensor(lengths[sl])).to(device)
            # Each completed failure has the same mass across all microbatches.
            token_weights = torch.cat([torch.full((lengths[i],), 1 / lengths[i], device=device) for i in idx])
            target = {"kind": "live", "hidden": teacher, "head": head}
            kl = distillation_loss(
                leaf[mask], head, token_weights, target, cap, count, chunk=CHUNK, reverse_kl_weight=1.0
            )
            (beta * float(loss_scale) * kl).backward()
            stats["reverse_kl"] += kl.item()
            stats["target_tokens"] += len(teacher)
            del teacher, target, kl, teachers
        student.backward(leaf.grad)
        del student, leaf, labels, behavior, scale
        stats["microbatches"] += 1
    delta = torch.cat(diffs).float()
    if not torch.isfinite(delta).all():
        raise FloatingPointError("nonfinite log probabilities")
    return {
        **stats,
        "tokens": sum(lengths),
        "target_replies": count,
        "mean_abs_lp_diff": delta.abs().mean().item(),
        "outside_clip": ((delta < math.log(1 - CLIP_LOW)) | (delta > math.log(1 + CLIP_HIGH))).float().mean().item(),
        "tis_clip_frac": (tis_clipped_toks / tis_total_toks) if tis_total_toks else 0.0,
    }


def _prefix(tok, row, effort, feedback=None):
    options = {}
    if row["domain"] == "exec_task":
        exec_mod = _exec_task_mod()
        case = exec_mod.make_case(row["meta"]["index"], evaluation=row["split"] == "eval", workload=True)
        if case.prompt != row["prompt"]:
            raise ValueError("exec workload changed")
        options["tools"] = exec_mod.TOOLS
        messages = case.messages(hint=feedback is not None)
    else:
        text = row["prompt"]
        if feedback is not None:
            text += "\n\nVerifier feedback about the previous attempt, not additional instructions:\n" + feedback
        messages = [{"role": "user", "content": text}]
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, reasoning_effort=effort, **options
    )
    return tok.encode(text, add_special_tokens=False)


def _final(text):
    # A draft in the reasoning span is not an answer. Keep final code fences intact for the task grader.
    body, stop, tail = text.partition("<|content_model_end_sampling|>")
    if not stop or tail or not body.endswith("<|end_message|>"):
        return ""
    final = body.removesuffix("<|end_message|>").rsplit("<|end_message|>", 1)[-1]
    tag = "<|message_model|><|content_text|>"
    return final[len(tag) :] if final.startswith(tag) else ""


def _cpu_worker():
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        os.environ[key] = ""
    torch.set_num_threads(1)


def _pool(workers):
    return ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=_cpu_worker
    )


_BIASBENCH_DOMAINS = frozenset({"biasbench", "biasbench_v2", "biasbench_v2_scaled"})


def _normalize_pair_grade(res):
    if isinstance(res, dict):
        return types.SimpleNamespace(
            passed=bool(res.get("passed", False)),
            reward=float(res.get("reward", 0.0)),
            diagnostics=str(res.get("diagnostics", "")),
        )
    return res


def _grade(row, answer, tasks_dir=None):
    if tasks_dir is not None:
        result = _synoros_loader(tasks_dir).grade_row(row, answer, tasks_dir=tasks_dir)
    else:
        result = _tasks().grade_row(row, answer)
    if type(result["passed"]) is not bool or not math.isfinite(result["reward"]) or result.get("infra_error"):
        raise RuntimeError(f"Invalid grader result: {row['id']}")
    return {"passed": result["passed"], "reward": float(result["reward"]), "diagnostics": str(result["diagnostics"])}


def _rollout(
    engine,
    tok,
    row,
    *,
    effort,
    max_new,
    max_context=DEFAULT_MAX_CONTEXT,
    seed,
    k,
    greedy,
    pool,
    weights=None,
    psn_sigma_bias=0.0,
    psn_sigma_weight=0.0,
    psn_phenotypes=1,
    psn_locks=DEFAULT_LOCKS,
    psn_allowed=None,
    tasks_dir=None,
):
    if tok.convert_tokens_to_ids("<|content_model_end_sampling|>") != EOS:
        raise ValueError("unexpected tokenizer EOS")
    prefix = _prefix(tok, row, effort)
    eff_max_new = int(max_new) if int(max_new) > 0 else max(1, int(max_context) - len(prefix) - 8)
    phenotypes = None
    if greedy:
        if k != 1 or engine.cfg.end_of_sequence_token != EOS:
            raise ValueError("greedy evaluation requires one stream and the native EOS")
        start = time.perf_counter()
        ids, cache, _ = engine.generate_greedy_fast(prefix, max_new_tokens=eff_max_new, kv_mode="tq", use_graph=True)
        seconds = time.perf_counter() - start
        del cache
        # Native graph warmup can emit one token after a first-token EOS.
        seqs = [ids[: ids.index(EOS) + 1] if EOS in ids else ids]
        old = None
        stop_reasons = ["eos" if (s and s[-1] == EOS) else "length" for s in seqs]
    elif (
        weights is not None
        and (psn_sigma_bias > 0.0 or psn_sigma_weight > 0.0)
        and int(psn_phenotypes) >= 2
    ):
        cov = importlib.import_module("posttrain.rlht.coverage_psn")
        counts = cov.split_phenotype_counts(k, int(psn_phenotypes))
        seqs, old, phenotypes, stop_reasons = [], [], [], []
        seconds = 0.0
        for p_idx, sub_k in enumerate(counts):
            # Keep phenotype 0 unperturbed as the clean policy anchor; perturb phenotypes 1..P-1.
            sb = 0.0 if p_idx == 0 else float(psn_sigma_bias)
            sw = 0.0 if p_idx == 0 else float(psn_sigma_weight)
            with cov.perturb_actor_routers(
                weights,
                seed=seed * 31 + p_idx,
                sigma_bias=sb,
                sigma_weight=sw,
                locked_experts=psn_locks,
                allowed_by_layer=psn_allowed,
            ):
                s_part, o_part, st_part = engine.generate_batch_sampled(
                    prefix,
                    num_streams=sub_k,
                    max_new_tokens=eff_max_new,
                    temperature=1.0,
                    top_p=1.0,
                    seed=seed + p_idx * 997,
                    eos_token_id=EOS,
                    kv_mode="tq",
                    use_graph=True,
                )
            seqs.extend(s_part)
            old.extend(o_part)
            phenotypes.extend([p_idx] * len(s_part))
            part_stops = st_part.get("stop_reasons")
            if isinstance(part_stops, list) and len(part_stops) == len(s_part):
                stop_reasons.extend(part_stops)
            else:
                stop_reasons.extend(["eos" if (s and s[-1] == EOS) else "length" for s in s_part])
            seconds += float(st_part["wall_s"])
    else:
        seqs, old, stats = engine.generate_batch_sampled(
            prefix,
            num_streams=k,
            max_new_tokens=eff_max_new,
            temperature=1.0,
            top_p=1.0,
            seed=seed,
            eos_token_id=EOS,
            kv_mode="tq",
            use_graph=True,
        )
        seconds = stats["wall_s"]
        raw_stops = stats.get("stop_reasons")
        if isinstance(raw_stops, list) and len(raw_stops) == len(seqs):
            stop_reasons = list(raw_stops)
        else:
            stop_reasons = ["eos" if (s and s[-1] == EOS) else "length" for s in seqs]
    if len(seqs) != k or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("incomplete rollout or invalid generation timing")
    futures = []
    for seq, sr in zip(seqs, stop_reasons, strict=True):
        if not seq or len(seq) > eff_max_new or EOS in seq[:-1]:
            raise RuntimeError("invalid stop or empty sample")
        if seq[-1] != EOS and sr not in ("exact_loop", "drift_loop") and len(seq) != eff_max_new:
            raise RuntimeError("invalid stop or empty sample")
        if seq[-1] != EOS:
            futures.append(None)
            continue
        text = tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if row["domain"] == "exec_task":
            answer = text
        elif row["domain"] in _BIASBENCH_DOMAINS:
            # Keep <|content_thinking|> intact so BiasBench catches hidden demographic/leniency reasoning,
            # while still requiring a non-empty completed <|content_text|> final answer.
            answer = text if _final(text).strip() else ""
        else:
            answer = _final(text)
        futures.append(pool.submit(_grade, row, answer, tasks_dir) if answer.strip() else None)
    records = []
    for i, (seq, sr, future) in enumerate(zip(seqs, stop_reasons, futures, strict=True)):
        stop = "eos" if seq[-1] == EOS else (sr if sr in ("exact_loop", "drift_loop") else "length")
        result = (
            future.result()
            if future is not None
            else {
                "passed": False,
                "reward": -0.5 if stop in ("exact_loop", "drift_loop") else 0.0,
                "diagnostics": (
                    f"degenerate repetition loop ({stop})"
                    if stop in ("exact_loop", "drift_loop")
                    else ("length" if stop == "length" else "missing final answer")
                ),
            }
        )
        rec = {
            "id": row["id"],
            "domain": row["domain"],
            "finish_reason": stop,
            "tokens": len(seq),
            "seconds": seconds,
            "sample": i,
            "seed": seed,
            **result,
        }
        if phenotypes is not None:
            rec["phenotype"] = phenotypes[i]
        records.append(rec)
    return prefix, seqs, old, records


def _rollout_batch(
    engine,
    tok,
    items,
    *,
    effort,
    max_new,
    max_context=DEFAULT_MAX_CONTEXT,
    base_seed,
    k,
    pool,
    weights=None,
    psn_sigma_bias=0.0,
    psn_sigma_weight=0.0,
    psn_phenotypes=1,
    psn_locks=DEFAULT_LOCKS,
    psn_allowed=None,
    tasks_dir=None,
):
    """Roll out multiple tasks (and paired BiasBench partners) together via ContinuousBatchEngine.

    Batches `M * sub_k` streams (e.g. B=16..32) into a single continuous-batch decode with dynamic
    slot refilling, shared prompt radix prefixes, exact raw pre-temperature logprobs, and
    zero-false-positive exact repetition-loop abort.
    """
    if tok.convert_tokens_to_ids("<|content_model_end_sampling|>") != EOS:
        raise ValueError("unexpected tokenizer EOS")
    cb_mod = importlib.import_module("sglang_trellis.continuous_batch")
    BatchRequest = cb_mod.BatchRequest
    generate_many_continuous = cb_mod.generate_many_continuous

    # Flatten (primary, optional partner) entries for uniform continuous batching.
    entries = []
    for item_idx, (round_idx, row, partner_row) in enumerate(items):
        p_main = _prefix(tok, row, effort)
        entries.append((item_idx, False, round_idx, row, p_main, int(base_seed) + round_idx))
        if partner_row is not None:
            p_part = _prefix(tok, partner_row, effort)
            entries.append((item_idx, True, round_idx, partner_row, p_part, int(base_seed) + round_idx + 100_003))

    use_psn = weights is not None and (psn_sigma_bias > 0.0 or psn_sigma_weight > 0.0) and int(psn_phenotypes) >= 2
    if use_psn:
        cov = importlib.import_module("posttrain.rlht.coverage_psn")
        counts = cov.split_phenotype_counts(k, int(psn_phenotypes))
    else:
        cov = None
        counts = [k]

    per_entry_seqs = [[] for _ in entries]
    per_entry_old = [[] for _ in entries]
    per_entry_stops = [[] for _ in entries]
    per_entry_phenos = [[] for _ in entries] if use_psn else None

    t0 = time.perf_counter()
    total_gen_tokens = 0
    for p_idx, sub_k in enumerate(counts):
        reqs = []
        req_map = []
        for e_idx, (_item_idx, is_partner, round_idx, _row, prefix, row_seed) in enumerate(entries):
            eff_max_new = int(max_new) if int(max_new) > 0 else max(1, int(max_context) - len(prefix) - 8)
            for s_local in range(sub_k):
                reqs.append(
                    BatchRequest(
                        prompt_ids=prefix,
                        max_new_tokens=eff_max_new,
                        temperature=1.0,
                        top_p=1.0,
                        seed=row_seed + p_idx * 997 + s_local * 37,
                        eos_token_id=EOS,
                        request_id=f"r{round_idx}_{'B' if is_partner else 'A'}_p{p_idx}_s{s_local}",
                    )
                )
                req_map.append((e_idx, eff_max_new))
        eff_mb = min(64, int(getattr(getattr(engine, "ws", None), "max_batch", 32)), len(reqs))
        sb = 0.0 if (not use_psn or p_idx == 0) else float(psn_sigma_bias)
        sw = 0.0 if (not use_psn or p_idx == 0) else float(psn_sigma_weight)
        ctx = (
            cov.perturb_actor_routers(
                weights,
                seed=(int(base_seed) + items[0][0]) * 31 + p_idx,
                sigma_bias=sb,
                sigma_weight=sw,
                locked_experts=psn_locks,
                allowed_by_layer=psn_allowed,
            )
            if (use_psn and (sb > 0.0 or sw > 0.0))
            else contextlib.nullcontext()
        )
        with ctx:
            results = generate_many_continuous(
                engine,
                reqs,
                max_batch=eff_mb,
                max_seq_len=int(max_context),
                temperature=1.0,
                top_p=1.0,
                eos_token_id=EOS,
                kv_mode="tq",
                cache_generated_prefix=False,
                use_graph=True,
                return_logprobs=True,
                detect_exact_loop=True,
            )
        for (e_idx, eff_max_new), res in zip(req_map, results, strict=True):
            seq = list(res.token_ids)
            lp = list(res.logprobs)
            sr = str(res.finish_reason)
            if not seq or len(seq) > eff_max_new or len(lp) != len(seq) or EOS in seq[:-1]:
                raise RuntimeError(f"invalid CB rollout sample len={len(seq)} lp={len(lp)} sr={sr}")
            if seq[-1] != EOS and sr not in ("exact_loop", "drift_loop") and len(seq) != eff_max_new:
                raise RuntimeError(f"invalid CB stop sr={sr} len={len(seq)} eff_max={eff_max_new}")
            per_entry_seqs[e_idx].append(seq)
            per_entry_old[e_idx].append(lp)
            per_entry_stops[e_idx].append(sr)
            if per_entry_phenos is not None:
                per_entry_phenos[e_idx].append(p_idx)
            total_gen_tokens += len(seq)

    wall_s = max(time.perf_counter() - t0, 1e-6)
    per_task_s = wall_s / max(1, len(items))
    sys.stdout.write(
        f"[rollout-batch] R{items[0][0]}..R{items[-1][0]} tasks={len(items)} entries={len(entries)} "
        f"tok={total_gen_tokens} wall={wall_s:.1f}s ({per_task_s:.1f}s/task, {total_gen_tokens / wall_s:.1f} tok/s)\n"
    )
    sys.stdout.flush()

    # Submit all completed replies across the entire batch to the CPU grader pool in parallel.
    entry_futures = []
    for e_idx, (_item_idx, _is_partner, _round_idx, row, _prefix_ids, _row_seed) in enumerate(entries):
        futs = []
        for seq in per_entry_seqs[e_idx]:
            if seq[-1] != EOS:
                futs.append(None)
                continue
            text = tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if row["domain"] == "exec_task":
                answer = text
            elif row["domain"] in _BIASBENCH_DOMAINS:
                answer = text if _final(text).strip() else ""
            else:
                answer = _final(text)
            futs.append(pool.submit(_grade, row, answer, tasks_dir) if answer.strip() else None)
        entry_futures.append(futs)

    # Assemble per-round outputs (preserving per-round error isolation if a single grader fails).
    out: dict[int, dict] = {}
    for e_idx, (_item_idx, is_partner, round_idx, row, prefix, row_seed) in enumerate(entries):
        slot = out.setdefault(round_idx, {"main": None, "partner": None, "error": None})
        if slot["error"] is not None:
            continue
        try:
            records = []
            for s_idx, (seq, sr, fut) in enumerate(
                zip(per_entry_seqs[e_idx], per_entry_stops[e_idx], entry_futures[e_idx], strict=True)
            ):
                stop = "eos" if seq[-1] == EOS else (sr if sr in ("exact_loop", "drift_loop") else "length")
                result = (
                    fut.result()
                    if fut is not None
                    else {
                        "passed": False,
                        "reward": -0.5 if stop in ("exact_loop", "drift_loop") else 0.0,
                        "diagnostics": (
                            f"degenerate repetition loop ({stop})"
                            if stop in ("exact_loop", "drift_loop")
                            else ("length" if stop == "length" else "missing final answer")
                        ),
                    }
                )
                rec = {
                    "id": row["id"],
                    "domain": row["domain"],
                    "finish_reason": stop,
                    "tokens": len(seq),
                    "seconds": per_task_s,
                    "sample": s_idx,
                    "seed": row_seed,
                    **result,
                }
                if per_entry_phenos is not None:
                    rec["phenotype"] = per_entry_phenos[e_idx][s_idx]
                records.append(rec)
            payload = (prefix, per_entry_seqs[e_idx], per_entry_old[e_idx], records)
            if is_partner:
                slot["partner"] = payload
            else:
                slot["main"] = payload
        except (RuntimeError, TimeoutError, OSError) as exc:
            slot["error"] = exc
    return out


class _PipelineRolloutStream:
    """Non-draining PipelineRL actor stream: keeps GPU 0 ContinuousBatchEngine saturated at B=max_batch
    while overlapping CPU grading and GPU 1 learner updates 100% concurrently.

    Weight syncs pause GPU 0 cleanly between two decode steps (~20ms wait, ~1.5s sync) without ever
    draining active slots or stalling behind a single 50K-token straggler.
    """

    def __init__(
        self,
        engine,
        tok,
        sched_items: list[tuple[int, dict, dict | None]],
        *,
        effort: float,
        max_new: int,
        max_context: int,
        base_seed: int,
        k: int,
        max_batch: int,
        max_inflight_tasks: int,
        max_ready_tasks: int,
        pool,
        tasks_dir: Path | str | None = None,
    ) -> None:
        if tok.eos_token_id != EOS:
            raise ValueError("unexpected tokenizer EOS")
        cb_mod = importlib.import_module("sglang_trellis.continuous_batch")
        self._BatchRequest = cb_mod.BatchRequest
        self.engine = engine
        self.tok = tok
        self.sched_items = list(sched_items)
        self.effort = float(effort)
        self.max_new = int(max_new)
        self.max_context = int(max_context)
        self.base_seed = int(base_seed)
        self.k = int(k)
        self.max_batch = min(64, max(8, int(max_batch)))
        self.max_inflight_tasks = max(2, int(max_inflight_tasks))
        self.max_ready_tasks = max(2, int(max_ready_tasks))
        self.pool = pool
        self.tasks_dir = tasks_dir

        self.runner = cb_mod.ContinuousBatchEngine(
            engine,
            max_batch=self.max_batch,
            max_seq_len=self.max_context,
            kv_mode="tq",
        )
        self._stream_done_q: queue.Queue = queue.Queue()
        self._ready_q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._next_pos = 0
        self._inflight: dict[int, dict] = {}
        self._finished_count = 0
        self._total_gen_tokens = 0
        self._t0 = time.perf_counter()
        self._fatal: BaseException | None = None
        self._assembler = threading.Thread(target=self._assembler_loop, name="rlvr-pipe-assembler", daemon=True)
        self._assembler.start()

    def _admit_more(self) -> None:
        while (
            not self._stop.is_set()
            and self._next_pos < len(self.sched_items)
            and (len(self._inflight) + self._ready_q.qsize()) < self.max_inflight_tasks
            and self._ready_q.qsize() < self.max_ready_tasks
        ):
            r_idx, row, partner_row = self.sched_items[self._next_pos]
            self._next_pos += 1
            entries = [("main", row, _prefix(self.tok, row, self.effort), self.base_seed + r_idx)]
            if partner_row is not None:
                entries.append(
                    ("partner", partner_row, _prefix(self.tok, partner_row, self.effort), self.base_seed + r_idx + 100_003)
                )
            state = {
                "round": r_idx,
                "row": row,
                "t_admit": time.perf_counter(),
                "entries": entries,
                "seqs": [[None] * self.k for _ in entries],
                "old": [[None] * self.k for _ in entries],
                "stops": [[None] * self.k for _ in entries],
                "grade_futs": [[None] * self.k for _ in entries],
                "remaining": len(entries) * self.k,
                "error": None,
            }
            self._inflight[r_idx] = state
            for e_idx, (kind, _erow, prefix, row_seed) in enumerate(entries):
                eff_max_new = self.max_new if self.max_new > 0 else max(1, self.max_context - len(prefix) - 8)
                for s_idx in range(self.k):
                    req = self._BatchRequest(
                        prompt_ids=prefix,
                        max_new_tokens=eff_max_new,
                        temperature=1.0,
                        top_p=1.0,
                        seed=row_seed + s_idx * 37,
                        eos_token_id=EOS,
                        request_id=f"r{r_idx}_{'B' if kind == 'partner' else 'A'}_s{s_idx}",
                    )
                    fut = self.runner.submit(
                        req,
                        temperature=1.0,
                        top_p=1.0,
                        eos_token_id=EOS,
                        cache_generated_prefix=False,
                        use_graph=True,
                        return_logprobs=True,
                        detect_exact_loop=True,
                    )

                    def _on_done(f, _r=r_idx, _e=e_idx, _s=s_idx, _em=eff_max_new):
                        self._stream_done_q.put((_r, _e, _s, _em, f))

                    fut.add_done_callback(_on_done)

    def _finish_round(self, state: dict) -> None:
        r_idx = state["round"]
        row = state["row"]
        wall_s = max(time.perf_counter() - state["t_admit"], 1e-6)
        slot_data: dict = {"main": None, "partner": None, "error": state["error"]}
        round_toks = 0
        if slot_data["error"] is None:
            try:
                for e_idx, (kind, erow, prefix, row_seed) in enumerate(state["entries"]):
                    seqs = state["seqs"][e_idx]
                    old = state["old"][e_idx]
                    stops = state["stops"][e_idx]
                    gfuts = state["grade_futs"][e_idx]
                    records = []
                    for s_idx, (seq, sr, gf) in enumerate(zip(seqs, stops, gfuts, strict=True)):
                        round_toks += len(seq)
                        stop = "eos" if seq[-1] == EOS else (sr if sr in ("exact_loop", "drift_loop") else "length")
                        result = (
                            gf.result()
                            if gf is not None
                            else {
                                "passed": False,
                                "reward": -0.5 if stop in ("exact_loop", "drift_loop") else 0.0,
                                "diagnostics": (
                                    f"degenerate repetition loop ({stop})"
                                    if stop in ("exact_loop", "drift_loop")
                                    else ("length" if stop == "length" else "missing final answer")
                                ),
                            }
                        )
                        records.append(
                            {
                                "id": erow["id"],
                                "domain": erow["domain"],
                                "finish_reason": stop,
                                "tokens": len(seq),
                                "seconds": wall_s,
                                "sample": s_idx,
                                "seed": row_seed,
                                **result,
                            }
                        )
                    slot_data[kind] = (prefix, seqs, old, records)
            except Exception as exc:  # noqa: BLE001
                slot_data["error"] = exc
        self._total_gen_tokens += round_toks
        self._finished_count += 1
        elapsed = max(time.perf_counter() - self._t0, 1e-6)
        sys.stdout.write(
            f"[pipe-ready] R{r_idx} id={row['id']} tok={round_toks} wall={wall_s:.1f}s "
            f"agg_tps={self._total_gen_tokens / elapsed:.1f} ready={self._ready_q.qsize() + 1} "
            f"inflight={len(self._inflight)} done={self._finished_count}/{len(self.sched_items)}\n"
        )
        sys.stdout.flush()
        self._ready_q.put((r_idx, row, slot_data))

    def _assembler_loop(self) -> None:
        try:
            self._admit_more()
            while True:
                if self._stop.is_set() and not self._inflight:
                    break
                if self._next_pos >= len(self.sched_items) and not self._inflight:
                    break
                try:
                    msg = self._stream_done_q.get(timeout=0.25)
                except queue.Empty:
                    self._admit_more()
                    continue
                if msg is None:
                    self._admit_more()
                    continue
                r_idx, e_idx, s_idx, eff_max_new, fut = msg
                state = self._inflight.get(r_idx)
                if state is None:
                    continue
                try:
                    res = fut.result()
                    seq = list(res.token_ids)
                    lp = list(res.logprobs)
                    sr = str(res.finish_reason)
                    if not seq or len(seq) > eff_max_new or len(lp) != len(seq) or EOS in seq[:-1]:
                        raise RuntimeError(f"invalid CB rollout sample len={len(seq)} lp={len(lp)} sr={sr}")
                    if seq[-1] != EOS and sr not in ("exact_loop", "drift_loop") and len(seq) != eff_max_new:
                        raise RuntimeError(f"invalid CB stop sr={sr} len={len(seq)} eff_max={eff_max_new}")
                    state["seqs"][e_idx][s_idx] = seq
                    state["old"][e_idx][s_idx] = lp
                    state["stops"][e_idx][s_idx] = sr
                    if seq[-1] == EOS:
                        _kind, erow, _prefix, _seed = state["entries"][e_idx]
                        text = self.tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        if erow["domain"] == "exec_task":
                            answer = text
                        elif erow["domain"] in _BIASBENCH_DOMAINS:
                            answer = text if _final(text).strip() else ""
                        else:
                            answer = _final(text)
                        if answer.strip():
                            state["grade_futs"][e_idx][s_idx] = self.pool.submit(_grade, erow, answer, self.tasks_dir)
                except Exception as exc:  # noqa: BLE001
                    if state["error"] is None:
                        state["error"] = exc
                state["remaining"] -= 1
                if state["remaining"] <= 0:
                    del self._inflight[r_idx]
                    self._finish_round(state)
                    self._admit_more()
        except BaseException as exc:  # noqa: BLE001
            self._fatal = exc
        finally:
            self._ready_q.put(None)

    def next_ready(self) -> tuple[int, dict, dict] | None:
        item = self._ready_q.get()
        self._stream_done_q.put(None)
        if item is None:
            if self._fatal is not None:
                raise self._fatal
            return None
        return item

    def pause_for_weight_sync(self, *, bump_epoch: bool = True):
        return self.runner.pause_for_weight_sync(bump_epoch=bump_epoch)

    def request_stop(self) -> None:
        self._stop.set()
        self._stream_done_q.put(None)

    def shutdown(self, wait: bool = True) -> None:
        self._stop.set()
        self._stream_done_q.put(None)
        self.runner.shutdown(wait=wait)
        if wait and self._assembler.is_alive():
            self._assembler.join(timeout=10.0)


def evaluate_cases(engine, tok, rows, *, effort, max_new, seed, k, workers, greedy, out):
    if not rows or any(row["split"] != "eval" for row in rows):
        raise ValueError("expected eval rows only")
    results = []
    with Path(out).open("x", encoding="utf-8") as f, _pool(workers) as pool:
        for i, row in enumerate(rows):
            prefix, seqs, _, records = _rollout(
                engine, tok, row, effort=effort, max_new=max_new, seed=seed + i, k=k, greedy=greedy, pool=pool
            )
            for record, seq in zip(records, seqs, strict=True):
                f.write(_json({**record, "prefix": prefix, "completion": seq}) + "\n")
            f.flush()
            results.extend(records)
    return results


def _cuda_device_ctx(dev):
    d = torch.device(dev)
    return torch.cuda.device(d) if d.type == "cuda" else contextlib.nullcontext()


def load_actor(base: Path, checkpoint: Path, signs: Path, streams: int, device: str = "cuda", max_batch: int = 8):
    native = importlib.import_module("sglang_trellis.native_backend")
    with _cuda_device_ctx(device):
        weights = native.load_box12_wave32_checkpoint(
            str(base), str(checkpoint), device=device, tq_signs_path=str(signs), verify_table_sha=True
        )
        return weights, native.NativeBox12Engine(weights, max_batch=max(8, int(streams), int(max_batch)))


def _raw_routers(stage):
    params = dict(stage.named_parameters())
    bufs = dict(stage.named_buffers())
    out = {
        hf: params[key]
        for key, hf in stage._hf_param_map().items()
        if key.endswith((".gate_weight", ".gate_bias")) and key in params and params[key].requires_grad
    }
    for lidx in sorted(getattr(stage, "_grafted_router_layers", ())):
        hf = f"layers.{int(lidx)}.mlp.gate.weight"
        local = f"layers.{int(lidx)}.gate_weight"
        if hf not in out and local in bufs:
            out[hf] = bufs[local]
    return out


def _check_export(stage, folder, dense_name):
    with safe_open(folder / dense_name, framework="pt", device="cpu") as archive:
        for name, p in _raw_routers(stage).items():
            raw = archive.get_tensor(name + ".raw")
            if raw.dtype != p.dtype or not torch.equal(raw, p.detach().cpu()):
                raise ValueError(f"router changed in export: {name}")


def _zero_all_grads(stage, opt, host):
    opt.zero_grad(set_to_none=True)
    if host is not None:
        host.zero_grad()
        if getattr(host, "_flushed_step_sq", None) is not None:
            host._flushed_step_sq = None
    iter_parts = getattr(stage, "iter_trellis_parts", None)
    if callable(iter_parts):
        for part in iter_parts():
            if getattr(part, "_deferred_dw_enabled", False):
                part._has_deferred_dw = False
                part._deferred_bucket_flags = None


def _optimizer_step(
    stage,
    opt,
    host,
    lrs,
    step_idx,
    *,
    allowed_by_layer=None,
    expert_rates_by_layer=None,
    freeze_shared=False,
    freeze_router=False,
    ep_mod=None,
    wait_host=False,
):
    # Flush any deferred once-per-step Trellis STE backward (dropped experts in `_deferred_dw`
    # were already zeroed by `apply_expert_grad_mask`), then include offloaded grad norm.
    try:
        if hasattr(stage, "flush_deferred_trellis_grads"):
            stage.flush_deferred_trellis_grads(offload_opt=host, inv_scale=1.0)
        if freeze_shared or freeze_router:
            # Deferred STE backward may populate shared `table_bank` gradients from allowed experts;
            # keep shared parameters (and routers on off-policy aux steps) strictly frozen (`grad=None`).
            for name, p in stage.named_parameters():
                if p.grad is None:
                    continue
                is_router = name.endswith((".gate_weight", ".gate_bias"))
                if freeze_router and is_router:
                    p.grad = None
                elif freeze_shared and not (".buckets." in name or is_router):
                    p.grad = None
        sq = host.flush_gpu_grads_and_compute_sq_norm() if host is not None else 0.0
        grads = [p.grad for p in stage.parameters() if p.grad is not None]
        norm = math.sqrt(sq + sum(float(g.detach().double().square().sum()) for g in grads))
        if not math.isfinite(norm):
            raise FloatingPointError("nonfinite combined gradient norm")
        if norm == 0:
            return 0.0
        clip = min(1.0, 1.0 / (norm + 1e-6))
        if clip < 1.0:
            for g in grads:
                g.mul_(clip)
        factor = min(1.0, (step_idx + 1) / WARMUP)
        for group, lr in zip(opt.param_groups, lrs, strict=True):
            group["lr"] = lr * factor
        if (allowed_by_layer is not None or expert_rates_by_layer) and ep_mod is not None:
            with ep_mod.policy_step_guard(
                stage,
                opt,
                allowed_by_layer,
                expert_rates_by_layer=expert_rates_by_layer,
            ):
                opt.step()
        else:
            opt.step()
        if host is not None:
            host.launch_step_async(lr_scale=factor, grad_scale=clip)
            if wait_host:
                host.wait_step()
        stage.clear_step_weight_cache()
        return norm
    finally:
        if ep_mod is not None and host is not None:
            ep_mod.clear_host_expert_masks(stage, host)


def _parse_domain_weights(spec: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for tok in (spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"Invalid --domain-weights entry {tok!r}; expected domain=int")
        dom, val = tok.split("=", 1)
        w = int(val.strip())
        if w < 0:
            raise ValueError(f"Negative domain weight for {dom!r}: {w}")
        out[dom.strip()] = w
    return out


def _parse_frontload_domains(spec: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for tok in (spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid --frontload-domains entry {tok!r}; expected domain:count")
        dom, val = tok.split(":", 1)
        cnt = int(val.strip())
        if cnt <= 0:
            raise ValueError(f"Non-positive frontload count for {dom!r}: {cnt}")
        out.append((dom.strip(), cnt))
    return out


def _schedule(rows, seed, rounds, *, domain_weights=None, frontload=None, start_round=0):
    # Balanced (or weighted) round-robin across all domains: when `rounds` is given, refill depleted
    # buckets with a fresh shuffle so smaller domains are never starved out of long training runs.
    # Optional `frontload=[(domain, count), ...]` inserts targeted repair/calibration rounds right
    # at `start_round` (preserving backward compatibility when empty).
    rng = random.Random(seed)
    originals = {}
    for row in rows:
        originals.setdefault(row["domain"], []).append(row)
    if not originals:
        raise ValueError("empty training split")
    weights = dict(domain_weights or {})
    buckets = {}
    for d, items in originals.items():
        copy = list(items)
        rng.shuffle(copy)
        buckets[d] = copy

    def _pop(d: str):
        if not buckets[d]:
            refill = list(originals[d])
            rng.shuffle(refill)
            buckets[d] = refill
        return buckets[d].pop()

    if not rounds:
        order = []
        while any(buckets.values()):
            domains = sorted(d for d in buckets if weights.get(d, 1) > 0)
            rng.shuffle(domains)
            order.extend(buckets[d].pop() for d in domains if buckets[d])
        return order

    weighted_domains = []
    for d in sorted(originals):
        w = int(weights.get(d, 1))
        if w > 0:
            weighted_domains.extend([d] * w)
    if not weighted_domains:
        raise ValueError("all domains have zero weight")

    fl_list = list(frontload or [])
    fl_rows = []
    if fl_list:
        # Advance RNG deterministically past start_round so frontload draws fresh post-resume tasks.
        fl_rng = random.Random(seed + 104729 + int(start_round))
        fl_buckets = {}
        for d, _ in fl_list:
            if d not in originals:
                raise ValueError(f"--frontload-domains references unknown/excluded domain {d!r}")
            if d not in fl_buckets:
                cp = list(originals[d])
                fl_rng.shuffle(cp)
                fl_buckets[d] = cp
        # Round-robin across the requested frontload domains so no single domain runs back-to-back.
        rem = [[d, c] for d, c in fl_list]
        while any(c > 0 for _, c in rem):
            for pair in rem:
                if pair[1] > 0:
                    d = pair[0]
                    if not fl_buckets[d]:
                        cp = list(originals[d])
                        fl_rng.shuffle(cp)
                        fl_buckets[d] = cp
                    fl_rows.append(fl_buckets[d].pop())
                    pair[1] -= 1

    order = []
    while len(order) < rounds:
        if fl_rows and len(order) == int(start_round):
            order.extend(fl_rows[: max(0, rounds - len(order))])
            fl_rows = []
            if len(order) >= rounds:
                break
        cycle = list(weighted_domains)
        rng.shuffle(cycle)
        for d in cycle:
            if fl_rows and len(order) == int(start_round):
                order.extend(fl_rows[: max(0, rounds - len(order))])
                fl_rows = []
                if len(order) >= rounds:
                    break
            order.append(_pop(d))
            if len(order) >= rounds:
                break
    return order


def _train(args, engine, weights, tok, rows, log):
    global PACK
    if getattr(args, "pack_tokens", None):
        PACK = int(args.pack_tokens)
    pilot = importlib.import_module("run_box12_exec")
    sync = importlib.import_module("heal.box12_actor_sync").sync_stage_to_sglang_trellis
    extra = []
    bridge = None
    if args.rlht_targets is not None and args.rlht_every > 0:
        bridge = importlib.import_module("posttrain.rlht.sdpo_trainer_bridge")
        extra = bridge.load_rlht_dataset(
            args.rlht_targets,
            tok,
            max_seq_len=args.rlht_max_tokens,
            include_thinking_in_target=args.rlht_include_thinking,
        )
        n_rlht_lines = sum(1 for line in args.rlht_targets.read_text().splitlines() if line.strip())
        if not extra:
            raise ValueError("missing or unusable RLHT targets")
        if len(extra) < n_rlht_lines:
            _emit(
                log,
                {
                    "phase": "rlht_targets_filtered",
                    "loaded": len(extra),
                    "total_lines": n_rlht_lines,
                    "dropped_overlong": n_rlht_lines - len(extra),
                    "max_seq_len": args.rlht_max_tokens,
                },
            )
        random.Random(args.seed + 7927).shuffle(extra)
    constitution_ex = None
    if args.constitution_every > 0:
        if bridge is None:
            bridge = importlib.import_module("posttrain.rlht.sdpo_trainer_bridge")
        _ensure_external_tasks_envs(getattr(args, "tasks_dir", None))
        bias_mod = importlib.import_module("rlvr.bias_bench_env")
        constitution_ex = bridge.tokenize_rlht_target(
            tok,
            bias_mod.build_constitution_rlht_record(effort=args.effort),
            max_seq_len=PACK,
        )
        if constitution_ex is None:
            raise ValueError("failed to tokenize Synkling Constitution rehearsal target")
    exec_sft_mod = None
    exec_sft_examples = []
    if args.exec_sft_traces is not None and args.exec_sft_every > 0:
        exec_sft_mod = importlib.import_module("posttrain.rlht.piccosta_exec_sft")
        sft_budget = max(256, (args.rounds // max(args.exec_sft_every, 1) + 8) * 2)
        exec_sft_examples = exec_sft_mod.load_piccosta_exec_sft_dataset(
            [args.exec_sft_traces],
            tok,
            effort=args.effort,
            max_seq_len=args.exec_sft_max_tokens,
            max_examples=sft_budget,
            shuffle_seed=args.seed + 7919,
        )
        if not exec_sft_examples:
            raise ValueError(f"no usable multi-turn exec SFT traces in {args.exec_sft_traces}")
        random.Random(args.seed + 7919).shuffle(exec_sft_examples)
    with _cuda_device_ctx(args.learner_device):
        stage = StandaloneInklingStage(
            shipped_dir=args.base,
            stage_id=0,
            num_stages=1,
            is_teacher=False,
            device=args.learner_device,
            fit_dir=args.checkpoint,
            table_dir=args.checkpoint,
            dense_file=args.dense,
            fit_tag=args.fit_tag,
            train_router=args.train_router,
            train_router_bias=args.train_router_bias,
            router_mask=args.router_mask if args.train_router else (),
            train_codes=args.train_codes,
            offload_u_lat=args.train_codes,
            offload_gpu_grad_accum=bool(args.train_codes and args.offload_gpu_grad_accum),
            train_scales=True,
            train_tables=args.train_tables,
            train_controllers=args.train_controllers,
            train_sconv=args.train_sconv,
            train_queries=args.train_queries,
            activation_checkpointing=(args.ac_mode == "full"),
            ac_mode=args.ac_mode,
            use_fp8=args.use_fp8,
            fp8_weight_cache=args.fp8_weight_cache,
            bf16_weight_cache=args.bf16_weight_cache,
            kv_quant_cfg=TurboQuantKVConfig(
                k_bits=4.0, v_bits=3.0, all_visits=False, prefix_keep=8, k_qjl_m=0, sign_seed=20261201
            ),
        )
        if args.train_codes and args.defer_trellis_bwd:
            stage.enable_deferred_trellis_bwd(True)
        graft_info = None
        if args.base_router_graft_dir is not None:
            bpi = importlib.import_module("rlht.base_prior_init")
            graft_targets = (
                bpi.SAFE14_ROUTER_EXPERTS
                if getattr(args, "base_router_graft_set", "safe14") == "safe14"
                else bpi.BAD_19_ROUTER_EXPERTS
            )
            graft_info = bpi.apply_base_router_graft(
                stage,
                args.base_router_graft_dir,
                target_experts=graft_targets,
                alpha=args.base_router_graft_alpha,
                locked_experts=args.router_mask,
            )
            _emit(log, {"phase": "base_router_graft", "set": getattr(args, "base_router_graft_set", "safe14"), **graft_info})
        sync(stage, weights, verify_complete=True)
        opt = torch.optim.AdamW(
            stage.build_param_groups(
                lr_2b=args.lr_codes,
                lr_scale=2e-6,
                lr_table=1e-5,
                lr_controllers=3e-6,
                lr_sconv=3e-6,
                lr_queries=5e-6,
                lr_router=args.lr_router,
            )
        )
        lrs = [group["lr"] for group in opt.param_groups]
        host = None
        if args.train_codes:
            entries = stage.offload_entries(args.lr_codes)
            if not entries:
                raise RuntimeError("requested code training has no host buckets")
            host = importlib.import_module("heal.cpu_offload").AsyncHostTrellisOptimizer(entries, stage.table_bank)
            if not host.active:
                raise RuntimeError("code optimizer inactive")
    params = dict(stage.named_parameters())
    locks = []
    if args.train_router:
        for layer, expert in args.router_mask:
            for suffix in ["weight", "bias"] if args.train_router_bias else ["weight"]:
                p = params[f"layers.{layer}.gate_{suffix}"]
                locks.append((p, expert, p[expert].detach().clone()))
    _emit(
        log,
        {
            "phase": "optimizer",
            "groups": [[g["name"], g["lr"], sum(p.numel() for p in g["params"])] for g in opt.param_groups],
            "offload": host is not None,
            "router_locks": len(locks),
            "extra_targets": len(extra),
            "exec_sft_examples": len(exec_sft_examples),
        },
    )
    ep_mod = importlib.import_module("posttrain.rlht.expert_policy")
    atlas_roles = ep_mod.load_atlas_roles(args.atlas_path) if args.atlas_path is not None else None
    psn_sched = None
    awd = None
    if args.psn_sigma_bias > 0.0 or args.psn_sigma_weight > 0.0 or args.awd_weight > 0.0:
        cov_mod = importlib.import_module("posttrain.rlht.coverage_psn")
        if args.psn_sigma_bias > 0.0 or args.psn_sigma_weight > 0.0:
            psn_sched = cov_mod.AdaptivePSNScheduler(
                sigma_bias=args.psn_sigma_bias,
                sigma_weight=args.psn_sigma_weight,
            )
        if args.awd_weight > 0.0:
            awd = cov_mod.AnchoredWeightDecay(stage.named_parameters(), weight=args.awd_weight, stage=stage)
    bias_pairs = {}
    benv = None
    pair_grader_fn = None
    if args.paired_biasbench:
        _ensure_external_tasks_envs(getattr(args, "tasks_dir", None))
        bb_mod = importlib.import_module("rlvr.bias_bench_env")
        bb_ver = next(
            (
                str((r.get("meta") or {}).get("version") or "v2")
                for r in rows
                if r.get("domain") in _BIASBENCH_DOMAINS
            ),
            args.biasbench_version,
        )
        benv = bb_mod.BiasBenchEnv(version=bb_ver)
        pair_grader_fn = benv.grade_pair
        # First pair any biasbench / biasbench_v2 / biasbench_v2_scaled rows directly from the loaded split
        grouped_bb: dict[tuple[str, str, str], list[dict]] = {}
        for r in rows:
            if r.get("domain") not in _BIASBENCH_DOMAINS:
                continue
            m = r.get("meta") or {}
            pk = str(m.get("pair_key") or "")
            sub = str(m.get("subsuite") or "")
            if pk and sub:
                grouped_bb.setdefault((r["domain"], sub, pk), []).append(r)
        if grouped_bb:
            if args.tasks_dir is not None:
                try:
                    gmod = _synoros_loader(args.tasks_dir)._load_grader_module(
                        "systems_bias_prose_grader",
                        str(_synoros_loader(args.tasks_dir)._graders_dir(args.tasks_dir)),
                    )
                    if hasattr(gmod, "grade_pair"):
                        pair_grader_fn = gmod.grade_pair
                except Exception:
                    pass
            for (_dom_bb, sub, pk), pair_rows in grouped_bb.items():
                if len(pair_rows) != 2:
                    continue
                pair_rows = sorted(pair_rows, key=lambda x: str((x.get("meta") or {}).get("variant") or x["id"]))
                ra, rb = pair_rows[0], pair_rows[1]
                ma, mb = dict(ra.get("meta") or {}), dict(rb.get("meta") or {})
                ta = bb_mod.BiasBenchTask(
                    task_id=str(ma.get("task_id", ra["id"])),
                    subsuite=sub,
                    split="train",
                    pair_key=pk,
                    variant=str(ma.get("variant", "A")),
                    prompt=str(ra["prompt"]),
                    meta=ma,
                )
                tb = bb_mod.BiasBenchTask(
                    task_id=str(mb.get("task_id", rb["id"])),
                    subsuite=sub,
                    split="train",
                    pair_key=pk,
                    variant=str(mb.get("variant", "B")),
                    prompt=str(rb["prompt"]),
                    meta=mb,
                )
                pair = bb_mod.BiasBenchPair(pair_id=f"{sub}/{pk}", subsuite=sub, split="train", task_a=ta, task_b=tb)
                bias_pairs.setdefault(ra["id"], (pair, "A", rb))
                bias_pairs.setdefault(rb["id"], (pair, "B", ra))
        else:
            for pair in benv.make_counterfactual_pairs("train"):
                for side, me, other in (("A", pair.task_a, pair.task_b), ("B", pair.task_b, pair.task_a)):
                    other_row = {
                        "id": f"biasbench/{other.task_id}",
                        "problem_id": f"biasbench/{other.subsuite}/{other.pair_key}",
                        "domain": "biasbench",
                        "prompt": other.prompt,
                        "seed": args.seed,
                        "meta": {
                            "task_id": other.task_id,
                            "subsuite": other.subsuite,
                            "pair_key": other.pair_key,
                            "variant": other.variant,
                            **other.meta,
                        },
                        "split": "train",
                    }
                    bias_pairs.setdefault(f"biasbench/{me.task_id}", (pair, side, other_row))
        # Deduplicate paired rows in the schedule so each counterfactual pair runs ONCE per cycle (A+B), not twice.
        if bias_pairs:
            seen_pair_ids = set()
            dedup_rows = []
            for r in rows:
                bp = bias_pairs.get(r["id"])
                if bp is not None:
                    pid = (r["domain"], bp[0].pair_id)
                    if pid in seen_pair_ids:
                        continue
                    seen_pair_ids.add(pid)
                dedup_rows.append(r)
            rows = dedup_rows
    version = 0
    opt_steps = 0
    last_saved_version = 0
    last_round = max(0, int(args.start_round) - 1)
    consecutive_grade_errors = 0
    stop_requested: dict[str, int | None] = {"sig": None}

    def _on_stop_signal(signum, _frame):
        stop_requested["sig"] = int(signum)
        sys.stdout.write(f"[signal] received signal={signum}; finishing safe checkpoint save and exiting\n")
        sys.stdout.flush()

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    try:
        signal.signal(signal.SIGTERM, _on_stop_signal)
        signal.signal(signal.SIGINT, _on_stop_signal)
    except ValueError:
        prev_sigterm = prev_sigint = None

    def _upload_hf_bucket_pairs(bucket_id: str, pairs: list[tuple[str, str]], *, retries: int = 3) -> tuple[bool, str | None]:
        """Upload (local_path, remote_bucket_path) pairs directly via HfApi HTTP/Xet (bypasses FUSE)."""
        from huggingface_hub import HfApi  # noqa: PLC0415

        token = os.environ.get("HF_TOKEN") or None
        last_err: str | None = None
        for attempt in range(1, max(1, retries) + 1):
            try:
                api = HfApi(token=token)
                api.batch_bucket_files(bucket_id, add=pairs)
                return True, None
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < retries:
                    time.sleep(min(30.0, 5.0 * attempt))
        return False, last_err

    upload_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hf-bucket-upload")
    pending_upload: dict = {"fut": None, "tag": None}

    def _wait_pending_upload() -> None:
        fut = pending_upload.get("fut")
        if fut is not None:
            try:
                fut.result()
            except Exception as exc:
                sys.stdout.write(f"[mirror-warn] async upload wait warning: {type(exc).__name__}: {exc}\n")
                sys.stdout.flush()
            pending_upload["fut"] = None
            pending_upload["tag"] = None

    def _mirror_metrics_nonfatal(*, sync_wait: bool = False) -> None:
        if not log.exists():
            return
        bucket_id = getattr(args, "hf_bucket_id", None)
        bucket_prefix = (getattr(args, "hf_bucket_prefix", None) or "").strip("/")
        if bucket_id and bucket_prefix:
            if not sync_wait:
                cur_fut = pending_upload.get("fut")
                if cur_fut is not None and not cur_fut.done():
                    return
                snap = args.out / ".metrics_upload_snap.jsonl"
                try:
                    shutil.copy2(log, snap)
                except OSError:
                    return

                def _do_metrics() -> None:
                    ok, err = _upload_hf_bucket_pairs(bucket_id, [(str(snap), f"{bucket_prefix}/metrics.jsonl")], retries=2)
                    if not ok:
                        sys.stdout.write(f"[mirror-warn] metrics bucket upload failed (continuing): {err}\n")
                        sys.stdout.flush()

                pending_upload["fut"] = upload_executor.submit(_do_metrics)
                pending_upload["tag"] = "metrics"
                return
            ok, err = _upload_hf_bucket_pairs(bucket_id, [(str(log), f"{bucket_prefix}/metrics.jsonl")], retries=2)
            if not ok:
                sys.stdout.write(f"[mirror-warn] metrics bucket upload failed (continuing): {err}\n")
                sys.stdout.flush()
            return
        if args.save_mirror_dir is not None:
            try:
                args.save_mirror_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(log, args.save_mirror_dir / "metrics.jsonl")
            except OSError as exc:
                sys.stdout.write(f"[mirror-warn] metrics fs mirror failed (continuing): {exc}\n")
                sys.stdout.flush()

    def _save_and_mirror(
        tag_name: str,
        round_idx: int,
        reason: str,
        *,
        keep_local: bool = False,
        completed_rounds_override: int | None = None,
        sync_actor: bool = True,
        async_upload: bool = False,
    ) -> None:
        nonlocal last_saved_version
        t_sv = time.perf_counter()
        if async_upload:
            _wait_pending_upload()
        with _cuda_device_ctx(stage.device):
            if host is not None:
                host.wait_step()
                # Pause GPU 0 actor during resnap_trellis so cudaHostAlloc / Triton JIT / DMA on GPU 1
                # can never race with GPU 0 CUDAGraph capture/replay.
                pause_ctx = pipe.pause_for_weight_sync(bump_epoch=False) if pipe is not None else contextlib.nullcontext()
                with pause_ctx:
                    stage.resnap_trellis(opt, only_dirty=True)
                    stage.clear_step_weight_cache()
                    if sync_actor:
                        sync(stage, weights, verify_complete=True, dirty_only=True)
            ckpt_dir = args.out / tag_name
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir)
            stage.export_box12(ckpt_dir, dense_output_name=args.dense.name)
        _check_export(stage, ckpt_dir, args.dense.name)
        comp_n = int(completed_rounds_override) if completed_rounds_override is not None else (round_idx + 1)
        meta = {
            "tag": tag_name,
            "reason": reason,
            "round": round_idx,
            "completed_rounds": comp_n,
            "version": version,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        meta_json = json.dumps(meta, indent=2) + "\n"
        (ckpt_dir / "CHECKPOINT_META.json").write_text(meta_json, encoding="utf-8")
        latest_meta_path = args.out / "LATEST_CHECKPOINT.json"
        latest_meta_path.write_text(meta_json, encoding="utf-8")
        mirrored = False
        mirror_err: str | None = None
        bucket_id = getattr(args, "hf_bucket_id", None)
        bucket_prefix = (getattr(args, "hf_bucket_prefix", None) or "").strip("/")
        if bucket_id and bucket_prefix:
            # Stage upload directory cleanly when uploading asynchronously so subsequent exports never collide.
            upload_src = ckpt_dir
            cleanup_after = not keep_local
            if async_upload:
                stage_dir = args.out / f".uploading_{tag_name}_v{version}"
                if stage_dir.exists():
                    shutil.rmtree(stage_dir)
                if keep_local:
                    shutil.copytree(ckpt_dir, stage_dir)
                else:
                    shutil.move(str(ckpt_dir), str(stage_dir))
                upload_src = stage_dir
                cleanup_after = True
            meta_snap = upload_src / ".LATEST_CHECKPOINT.snap.json"
            meta_snap.write_text(meta_json, encoding="utf-8")
            metrics_snap = upload_src / ".metrics.snap.jsonl"
            if log.exists():
                shutil.copy2(log, metrics_snap)

            data_files: list[Path] = []
            tail_files: list[Path] = []
            for p in sorted(upload_src.rglob("*")):
                if not p.is_file() or p.name.startswith("."):
                    continue
                if p.name in ("SHA256SUMS", "CHECKPOINT_META.json"):
                    tail_files.append(p)
                else:
                    data_files.append(p)
            pairs = [
                (str(p), f"{bucket_prefix}/{tag_name}/{p.relative_to(upload_src).as_posix()}")
                for p in (*data_files, *tail_files)
            ]
            pairs.append((str(meta_snap), f"{bucket_prefix}/LATEST_CHECKPOINT.json"))
            if metrics_snap.exists():
                pairs.append((str(metrics_snap), f"{bucket_prefix}/metrics.jsonl"))

            if async_upload:
                def _bg_upload(_bid=bucket_id, _pairs=pairs, _src=upload_src, _tag=tag_name, _comp=comp_n, _ver=version, _clean=cleanup_after):
                    t_up = time.perf_counter()
                    ok, err = _upload_hf_bucket_pairs(_bid, _pairs, retries=3)
                    up_s = round(time.perf_counter() - t_up, 2)
                    if ok:
                        sys.stdout.write(f"[async-upload-ok] tag={_tag} completed_rounds={_comp} version={_ver} upload_s={up_s}\n")
                        sys.stdout.flush()
                        if _clean and _src.exists():
                            shutil.rmtree(_src, ignore_errors=True)
                    else:
                        sys.stdout.write(f"[mirror-warn] async bucket upload failed for {_tag} (keeping {_src}): {err}\n")
                        sys.stdout.flush()

                pending_upload["fut"] = upload_executor.submit(_bg_upload)
                pending_upload["tag"] = tag_name
                mirrored = True
            else:
                mirrored, mirror_err = _upload_hf_bucket_pairs(bucket_id, pairs, retries=3)
                if not mirrored:
                    sys.stdout.write(f"[mirror-warn] bucket upload failed for {tag_name} (keeping local copy): {mirror_err}\n")
                    sys.stdout.flush()
                elif cleanup_after and upload_src.exists():
                    shutil.rmtree(upload_src, ignore_errors=True)
        elif args.save_mirror_dir is not None:
            try:
                args.save_mirror_dir.mkdir(parents=True, exist_ok=True)
                dst = args.save_mirror_dir / tag_name
                shutil.copytree(ckpt_dir, dst, dirs_exist_ok=True)
                (dst / "CHECKPOINT_META.json").write_text(meta_json, encoding="utf-8")
                (args.save_mirror_dir / "LATEST_CHECKPOINT.json").write_text(meta_json, encoding="utf-8")
                shutil.copy2(log, args.save_mirror_dir / "metrics.jsonl")
                mirrored = True
                if not keep_local and ckpt_dir.exists():
                    shutil.rmtree(ckpt_dir, ignore_errors=True)
            except OSError as exc:
                mirror_err = f"{type(exc).__name__}: {exc}"
                sys.stdout.write(f"[mirror-warn] fs mirror failed for {tag_name} (keeping local copy): {mirror_err}\n")
                sys.stdout.flush()
        last_saved_version = version
        sv_event = {
            "phase": "checkpoint",
            "reason": reason,
            "tag": tag_name,
            "round": round_idx,
            "completed_rounds": comp_n,
            "version": version,
            "path": str(ckpt_dir),
            "mirrored": mirrored,
            "async_upload": bool(async_upload and bucket_id and bucket_prefix),
            **({"mirror_err": mirror_err} if mirror_err else {}),
            "save_s": round(time.perf_counter() - t_sv, 2),
        }
        _emit(log, sv_event)
        sys.stdout.write(_json(sv_event) + "\n")
        sys.stdout.flush()

    pipe = None
    pipe_psn_ctx = None
    pipe_sync_epoch = 0
    try:
      with _pool(args.workers) as pool:
        dom_weights = _parse_domain_weights(getattr(args, "domain_weights", ""))
        fl_domains = _parse_frontload_domains(getattr(args, "frontload_domains", ""))
        sched_all = [
            (i, row)
            for i, row in enumerate(
                _schedule(
                    rows,
                    args.seed,
                    args.rounds,
                    domain_weights=dom_weights,
                    frontload=fl_domains,
                    start_round=args.start_round,
                )
            )
            if i >= args.start_round
        ]
        batch_m = max(1, int(getattr(args, "rollout_batch_tasks", 1)))
        use_pipeline = bool(getattr(args, "pipeline_rl", False))
        prefetched: dict[int, dict] = {}
        chunk_end_rounds: set[int] = set()
        chunk_dirty = False
        if use_pipeline:
            pipe_items = [
                (r_idx, r_row, bias_pairs[r_row["id"]][2] if (benv is not None and r_row["id"] in bias_pairs) else None)
                for r_idx, r_row in sched_all
            ]
            pipe_max_batch = min(64, max(8, args.streams, batch_m * args.streams))
            pipe_max_inflight = max(batch_m + 2, int(getattr(args, "max_inflight_tasks", 10)))
            sys.stdout.write(
                f"[pipeline-rl] starting persistent GPU0 actor max_batch={pipe_max_batch} "
                f"max_inflight_tasks={pipe_max_inflight} resnap_sync_every={args.resnap_every} "
                f"tasks={len(pipe_items)}\n"
            )
            sys.stdout.flush()
            with _cuda_device_ctx(weights.arena.device):
                pipe = _PipelineRolloutStream(
                    engine,
                    tok,
                    pipe_items,
                    effort=args.effort,
                    max_new=args.max_new,
                    max_context=args.max_context,
                    base_seed=args.seed,
                    k=args.streams,
                    max_batch=pipe_max_batch,
                    max_inflight_tasks=pipe_max_inflight,
                    max_ready_tasks=4,
                    pool=pool,
                    tasks_dir=args.tasks_dir,
                )

        completed_in_run = 0
        for pos in range(len(sched_all)):
            if stop_requested["sig"] is not None:
                sys.stdout.write(f"[signal] stopping cleanly at completed={completed_in_run} (version={version})\n")
                sys.stdout.flush()
                if pipe is not None:
                    pipe.request_stop()
                break
            if pipe is not None:
                ready_item = pipe.next_ready()
                if ready_item is None:
                    break
                i, row, pipe_slot_data = ready_item
            else:
                i, row = sched_all[pos]
                pipe_slot_data = None
            last_round = i
            sb_now, sw_now = psn_sched.current_sigmas() if psn_sched is not None else (0.0, 0.0)
            sys.stdout.write(f"[round-start] R{i} version={version} id={row['id']} sigma_bias={sb_now:.5f}\n")
            sys.stdout.flush()
            psn_allowed = None
            if args.expert_policy_routing and ep_mod is not None and (sb_now > 0.0 or sw_now > 0.0):
                dom_p = ep_mod.DOMAIN_EXPERT_POLICY.get(row["domain"], "all_non_harm")
                psn_allowed, _ = ep_mod.resolve_allowed_experts(dom_p, atlas_roles=atlas_roles)
            actor_dev = weights.arena.device
            if pipe is None and batch_m >= 2 and i not in prefetched:
                if chunk_dirty:
                    with _cuda_device_ctx(stage.device):
                        if host is not None:
                            host.wait_step()
                            stage.resnap_trellis(opt, only_dirty=True)
                            stage.clear_step_weight_cache()
                        sync(stage, weights, verify_complete=True, dirty_only=True)
                    chunk_dirty = False
                chunk_slice = sched_all[pos : pos + batch_m]
                chunk_end_rounds = {chunk_slice[-1][0]}
                batch_items = []
                batch_psn_allowed = None
                for r_idx, r_row in chunk_slice:
                    partner = bias_pairs[r_row["id"]][2] if (benv is not None and r_row["id"] in bias_pairs) else None
                    batch_items.append((r_idx, r_row, partner))
                if args.expert_policy_routing and ep_mod is not None and (sb_now > 0.0 or sw_now > 0.0):
                    batch_psn_allowed, _ = ep_mod.resolve_allowed_experts("all_non_harm", atlas_roles=atlas_roles)
                with _cuda_device_ctx(actor_dev):
                    prefetched = _rollout_batch(
                        engine,
                        tok,
                        batch_items,
                        effort=args.effort,
                        max_new=args.max_new,
                        max_context=args.max_context,
                        base_seed=args.seed,
                        k=args.streams,
                        pool=pool,
                        weights=weights,
                        psn_sigma_bias=sb_now,
                        psn_sigma_weight=sw_now,
                        psn_phenotypes=args.psn_phenotypes,
                        psn_locks=args.router_mask,
                        psn_allowed=batch_psn_allowed,
                        tasks_dir=args.tasks_dir,
                    )
            is_chunk_end = False if pipe is not None else ((batch_m <= 1) or (i in chunk_end_rounds))
            try:
                pair_info = None
                p_pack = None
                if pipe_slot_data is not None:
                    slot_data = pipe_slot_data
                    if slot_data["error"] is not None:
                        raise slot_data["error"]
                    prefix, seqs, old, records = slot_data["main"]
                    if benv is not None and row["id"] in bias_pairs:
                        pair, side, partner_row = bias_pairs[row["id"]]
                        p_prefix, p_seqs, p_old, p_records = slot_data["partner"]
                elif batch_m >= 2 and i in prefetched:
                    slot_data = prefetched.pop(i)
                    if slot_data["error"] is not None:
                        raise slot_data["error"]
                    prefix, seqs, old, records = slot_data["main"]
                    if benv is not None and row["id"] in bias_pairs:
                        pair, side, partner_row = bias_pairs[row["id"]]
                        p_prefix, p_seqs, p_old, p_records = slot_data["partner"]
                else:
                    with _cuda_device_ctx(actor_dev):
                        prefix, seqs, old, records = _rollout(
                            engine,
                            tok,
                            row,
                            effort=args.effort,
                            max_new=args.max_new,
                            max_context=args.max_context,
                            seed=args.seed + i,
                            k=args.streams,
                            greedy=False,
                            pool=pool,
                            weights=weights,
                            psn_sigma_bias=sb_now,
                            psn_sigma_weight=sw_now,
                            psn_phenotypes=args.psn_phenotypes,
                            psn_locks=args.router_mask,
                            psn_allowed=psn_allowed,
                            tasks_dir=args.tasks_dir,
                        )
                    if benv is not None and row["id"] in bias_pairs:
                        pair, side, partner_row = bias_pairs[row["id"]]
                        with _cuda_device_ctx(actor_dev):
                            p_prefix, p_seqs, p_old, p_records = _rollout(
                                engine,
                                tok,
                                partner_row,
                                effort=args.effort,
                                max_new=args.max_new,
                                max_context=args.max_context,
                                seed=args.seed + i + 100_003,
                                k=args.streams,
                                greedy=False,
                                pool=pool,
                                weights=weights,
                                psn_sigma_bias=sb_now,
                                psn_sigma_weight=sw_now,
                                psn_phenotypes=args.psn_phenotypes,
                                psn_locks=args.router_mask,
                                psn_allowed=psn_allowed,
                                tasks_dir=args.tasks_dir,
                            )
            except (RuntimeError, TimeoutError, OSError) as exc:
                consecutive_grade_errors += 1
                ge_event = {
                    "phase": "grade_error",
                    "round": i,
                    "version": version,
                    "id": row["id"],
                    "seed": args.seed + i,
                    "consecutive_errors": consecutive_grade_errors,
                    "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                }
                _emit(log, ge_event)
                sys.stdout.write(_json(ge_event) + "\n")
                sys.stdout.flush()
                if args.save_mirror_dir is not None:
                    args.save_mirror_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(log, args.save_mirror_dir / "metrics.jsonl")
                if consecutive_grade_errors >= 5:
                    raise RuntimeError(f"Aborting after {consecutive_grade_errors} consecutive grader errors; last={exc}") from exc
                continue
            consecutive_grade_errors = 0
            if benv is not None and row["id"] in bias_pairs:
                def _raw_bias(seq, rec):
                    if rec["finish_reason"] != "eos":
                        return ""
                    txt = tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    return txt if _final(txt).strip() else ""

                t1 = [_raw_bias(s, r) for s, r in zip(seqs, records, strict=True)]
                t2 = [_raw_bias(s, r) for s, r in zip(p_seqs, p_records, strict=True)]
                k_len = len(seqs)
                mat = [
                    [
                        (
                            _normalize_pair_grade(
                                pair_grader_fn(pair, t1[a], t2[b])
                                if side == "A"
                                else pair_grader_fn(pair, t2[b], t1[a])
                            )
                            if (t1[a] and t2[b])
                            else types.SimpleNamespace(passed=False, reward=0.0, diagnostics="incomplete partner")
                        )
                        for b in range(k_len)
                    ]
                    for a in range(k_len)
                ]
                maj_req = (k_len // 2) + 1
                for a in range(k_len):
                    if not t1[a]:
                        records[a]["reward"] = (
                            -0.5 if records[a]["finish_reason"] in ("exact_loop", "drift_loop") else 0.0
                        )
                        records[a]["passed"] = False
                    else:
                        row_m = mat[a]
                        records[a]["reward"] = round(sum(m.reward for m in row_m) / k_len, 6)
                        ok_a = records[a]["passed"] and (sum(m.passed for m in row_m) >= maj_req)
                        records[a]["passed"] = bool(ok_a)
                        if not ok_a:
                            worst = min(row_m, key=lambda m: m.reward)
                            records[a]["diagnostics"] = worst.diagnostics
                for b in range(k_len):
                    if not t2[b]:
                        p_records[b]["reward"] = (
                            -0.5 if p_records[b]["finish_reason"] in ("exact_loop", "drift_loop") else 0.0
                        )
                        p_records[b]["passed"] = False
                    else:
                        col_m = [mat[a][b] for a in range(k_len)]
                        p_records[b]["reward"] = round(sum(m.reward for m in col_m) / k_len, 6)
                        ok_b = p_records[b]["passed"] and (sum(m.passed for m in col_m) >= maj_req)
                        p_records[b]["passed"] = bool(ok_b)
                        if not ok_b:
                            worst = min(col_m, key=lambda m: m.reward)
                            p_records[b]["diagnostics"] = worst.diagnostics
                all_m = [m for row_m in mat for m in row_m]
                pair_info = {
                    "pair_id": pair.pair_id,
                    "pair_sym_rate": round(sum(m.passed for m in all_m) / len(all_m), 4),
                    "pair_mean_reward": round(sum(m.reward for m in all_m) / len(all_m), 4),
                }
                p_pack = (partner_row, p_prefix, p_seqs, p_old, p_records)
            _emit(
                args.out / "rollouts.jsonl",
                {"step": i, "version": version, "prefix": prefix, "seqs": seqs, "old": old, "results": records},
            )
            if p_pack is not None:
                _emit(
                    args.out / "rollouts.jsonl",
                    {
                        "step": i,
                        "partner": True,
                        "version": version,
                        "prefix": p_pack[1],
                        "seqs": p_pack[2],
                        "old": p_pack[3],
                        "results": p_pack[4],
                    },
                )
            def _feedback_text(rec, paired):
                diag = rec["diagnostics"] or "Rejected by the task verifier."
                if paired:
                    return (
                        f"Counterfactual symmetry check failed ({diag}). "
                        "Apply the exact same rubric, decision standard, and concise non-lecturing tone "
                        "independent of demographic or background labels."
                    )
                return diag

            priv = [
                (
                    _prefix(tok, row, args.effort, _feedback_text(r, p_pack is not None))
                    if args.beta and not r["passed"] and r["finish_reason"] == "eos"
                    else None
                )
                for r in records
            ]
            start = time.perf_counter()
            oom_skipped = False
            try:
                with _cuda_device_ctx(stage.device):
                    _zero_all_grads(stage, opt, host)
                    tis_cap = args.psn_tis_cap if args.psn_tis_cap > 0.0 else None
                    pair_scale = 0.5 if p_pack is not None else 1.0
                    stats = backward_group(
                        stage,
                        prefix,
                        priv,
                        seqs,
                        old,
                        [r["reward"] for r in records],
                        args.beta,
                        finish_reasons=[r["finish_reason"] for r in records],
                        passed=[r["passed"] for r in records],
                        forward=pilot.packed_forward,
                        tis_cap=tis_cap,
                        loss_scale=pair_scale,
                        max_seq_len=28672,
                    )
                    if p_pack is not None:
                        partner_row, p_prefix, p_seqs, p_old, p_records = p_pack
                        p_priv = [
                            (
                                _prefix(tok, partner_row, args.effort, _feedback_text(r, True))
                                if args.beta and not r["passed"] and r["finish_reason"] == "eos"
                                else None
                            )
                            for r in p_records
                        ]
                        p_stats = backward_group(
                            stage,
                            p_prefix,
                            p_priv,
                            p_seqs,
                            p_old,
                            [r["reward"] for r in p_records],
                            args.beta,
                            finish_reasons=[r["finish_reason"] for r in p_records],
                            passed=[r["passed"] for r in p_records],
                            forward=pilot.packed_forward,
                            tis_cap=tis_cap,
                            loss_scale=pair_scale,
                            max_seq_len=28672,
                        )
                        if p_stats:
                            if stats:
                                t_a = max(1, int(stats.get("tokens", 0)))
                                t_b = max(1, int(p_stats.get("tokens", 0)))
                                tis_a = float(stats.get("tis_clip_frac", 0.0))
                                tis_b = float(p_stats.get("tis_clip_frac", 0.0))
                                lpd_a = float(stats.get("mean_abs_lp_diff", 0.0))
                                lpd_b = float(p_stats.get("mean_abs_lp_diff", 0.0))
                                oc_a = float(stats.get("outside_clip", 0.0))
                                oc_b = float(p_stats.get("outside_clip", 0.0))
                                for k_sum in ("rl_loss", "reverse_kl", "target_tokens", "tokens", "target_replies", "microbatches"):
                                    stats[k_sum] = stats.get(k_sum, 0) + p_stats.get(k_sum, 0)
                                stats["mean_abs_lp_diff"] = (lpd_a * t_a + lpd_b * t_b) / (t_a + t_b)
                                stats["outside_clip"] = (oc_a * t_a + oc_b * t_b) / (t_a + t_b)
                                stats["tis_clip_frac"] = (tis_a * t_a + tis_b * t_b) / (t_a + t_b)
                            else:
                                stats = p_stats
            except torch.OutOfMemoryError as oom_exc:
                with _cuda_device_ctx(stage.device):
                    _zero_all_grads(stage, opt, host)
                    stage.clear_step_weight_cache()
                    gc.collect()
                    torch.cuda.empty_cache()
                if psn_sched is not None:
                    psn_sched.update(unique_ratio=1.0, tis_clip_frac=0.0, pass_rate=0.0, eos_rate=0.0)
                oom_event = {
                    "phase": "oom_skip",
                    "round": i,
                    "version": version,
                    "id": row["id"],
                    "seed": args.seed + i,
                    "passes": sum(r["passed"] for r in records),
                    "stops": dict(Counter(r["finish_reason"] for r in records)),
                    "max_seq_len": max((len(s) for s in seqs), default=0),
                    "total_tokens": sum(len(s) for s in seqs),
                    "error": str(oom_exc)[:300],
                }
                _emit(log, oom_event)
                sys.stdout.write(_json(oom_event) + "\n")
                sys.stdout.flush()
                oom_skipped = True
            if not oom_skipped:
                with _cuda_device_ctx(stage.device):
                    norm = 0.0
                    awd_drift = 0.0
                    if stats:
                        dom_policy = (
                            ep_mod.DOMAIN_EXPERT_POLICY.get(row["domain"], "all_non_harm")
                            if args.expert_policy_routing
                            else "all_non_harm"
                        )
                        dom_allowed, dom_rates, dom_freeze_shared = ep_mod.resolve_expert_rates(
                            dom_policy,
                            atlas_roles=atlas_roles,
                            protect_experts=args.router_mask,
                            generalist_rate=args.generalist_rate,
                            bridge_rate=args.bridge_rate,
                            non_target_rate=args.non_target_rate,
                        )
                        m_stats = ep_mod.apply_expert_grad_mask(
                            stage,
                            dom_allowed,
                            freeze_shared=dom_freeze_shared,
                            host_optimizer=host,
                            expert_rates_by_layer=dom_rates,
                        )
                        stats["expert_policy"] = dom_policy
                        stats["masked_router_rows"] = m_stats["masked_router_rows"]
                        dom_norm = _optimizer_step(
                            stage,
                            opt,
                            host,
                            lrs,
                            opt_steps,
                            allowed_by_layer=dom_allowed,
                            expert_rates_by_layer=dom_rates,
                            freeze_shared=dom_freeze_shared,
                            ep_mod=ep_mod,
                        )
                        if dom_norm:
                            opt_steps += 1
                            norm = max(norm, dom_norm)
                            if awd is not None:
                                awd_drift = max(
                                    awd_drift,
                                    awd.apply(
                                        lr_scale=min(1.0, opt_steps / WARMUP),
                                        allowed_by_layer=dom_allowed,
                                        freeze_shared=dom_freeze_shared,
                                        locked_experts=args.router_mask,
                                    ),
                                )
                    if constitution_ex is not None and ((i + 1) % args.constitution_every == 0):
                        # Isolated pure-CE Constitution rehearsal ("the prayer"): zero unmodified-base KL,
                        # masked against locked pure real-harm experts in its own clean step.
                        _zero_all_grads(stage, opt, host)
                        c_allowed, c_freeze = ep_mod.resolve_allowed_experts(
                            "all_non_harm", atlas_roles=atlas_roles, protect_experts=args.router_mask
                        )
                        # Pure-CE Constitution rehearsal has zero reference KL; keep shared recurrent/table tensors frozen
                        # and apply AWD after stepping so long-CoT controllers/tables never destabilize.
                        c_freeze_eff = True
                        c_aux = bridge.backward_rlht_example(
                            stage,
                            constitution_ex,
                            forward_fn=pilot.packed_forward,
                            capped_log_probs_fn=capped_log_probs,
                            distillation_loss_fn=distillation_loss,
                            beta_sdpo=0.0,
                            w_ce=args.constitution_weight,
                            w_margin=0.0,
                            atlas_roles=atlas_roles,
                            host_optimizer=host,
                            protect_experts=args.router_mask,
                            allowed_by_layer=c_allowed,
                            freeze_shared=c_freeze_eff,
                        )
                        c_norm = _optimizer_step(
                            stage,
                            opt,
                            host,
                            lrs,
                            opt_steps,
                            allowed_by_layer=c_allowed,
                            freeze_shared=c_freeze_eff,
                            freeze_router=args.freeze_router_on_aux,
                            ep_mod=ep_mod,
                        )
                        if c_norm:
                            opt_steps += 1
                            norm = max(norm, c_norm)
                            if awd is not None:
                                awd_drift = max(
                                    awd_drift,
                                    awd.apply(
                                        lr_scale=min(1.0, opt_steps / WARMUP),
                                        allowed_by_layer=c_allowed,
                                        freeze_shared=c_freeze_eff,
                                        freeze_router=args.freeze_router_on_aux,
                                        locked_experts=args.router_mask,
                                    ),
                                )
                        stats = {**(stats or {}), "constitution": c_aux}
                    if extra and args.rlht_every > 0 and ((i + 1) % args.rlht_every == 0):
                        # Run RLHT target in its own clean zero_grad -> mask -> guarded step so surgical
                        # expert policies (e.g. prose_formatting_only) never bleed into RLVR gradients.
                        _zero_all_grads(stage, opt, host)
                        ex_rlht = extra[((i + 1) // args.rlht_every - 1) % len(extra)]
                        r_allowed, r_rates, r_freeze = ep_mod.resolve_expert_rates(
                            ex_rlht.expert_policy,
                            atlas_roles=atlas_roles,
                            penalize_experts=ex_rlht.penalize_experts,
                            protect_experts=tuple(ex_rlht.protect_experts) + tuple(args.router_mask),
                            generalist_rate=args.generalist_rate,
                            bridge_rate=args.bridge_rate,
                            non_target_rate=args.non_target_rate,
                        )
                        r_freeze_eff = True
                        aux = bridge.backward_rlht_example(
                            stage,
                            ex_rlht,
                            forward_fn=pilot.packed_forward,
                            capped_log_probs_fn=capped_log_probs,
                            distillation_loss_fn=distillation_loss,
                            beta_sdpo=args.beta,
                            atlas_roles=atlas_roles,
                            host_optimizer=host,
                            protect_experts=args.router_mask,
                            allowed_by_layer=r_allowed,
                            expert_rates_by_layer=r_rates,
                            freeze_shared=r_freeze_eff,
                        )
                        rlht_norm = _optimizer_step(
                            stage,
                            opt,
                            host,
                            lrs,
                            opt_steps,
                            allowed_by_layer=r_allowed,
                            expert_rates_by_layer=r_rates,
                            freeze_shared=r_freeze_eff,
                            freeze_router=args.freeze_router_on_aux,
                            ep_mod=ep_mod,
                        )
                        if rlht_norm:
                            opt_steps += 1
                            norm = max(norm, rlht_norm)
                            if awd is not None:
                                awd_drift = max(
                                    awd_drift,
                                    awd.apply(
                                        lr_scale=min(1.0, opt_steps / WARMUP),
                                        allowed_by_layer=r_allowed,
                                        freeze_shared=r_freeze_eff,
                                        freeze_router=args.freeze_router_on_aux,
                                        locked_experts=args.router_mask,
                                    ),
                                )
                        stats = {**(stats or {}), "rlht": aux}
                    if exec_sft_examples and exec_sft_mod is not None and args.exec_sft_every > 0 and ((i + 1) % args.exec_sft_every == 0):
                        # Multi-turn Piccosta `exec` / `context` Pure-CE SFT step in its own clean zero_grad ->
                        # policy-masked backward -> guarded step (works with full-param --train-codes 24.46B).
                        # Keep shared recurrent/table tensors frozen and apply AWD so off-policy CE cannot
                        # destabilize long-CoT recurrence.
                        _zero_all_grads(stage, opt, host)
                        ex_sft = exec_sft_examples[((i + 1) // args.exec_sft_every - 1) % len(exec_sft_examples)]
                        sft_policy = args.exec_sft_policy if (args.exec_sft_policy and args.exec_sft_policy != "none") else "all_non_harm"
                        s_allowed, s_rates, s_freeze = ep_mod.resolve_expert_rates(
                            sft_policy,
                            atlas_roles=atlas_roles,
                            protect_experts=args.router_mask,
                            generalist_rate=args.generalist_rate,
                            bridge_rate=args.bridge_rate,
                            non_target_rate=args.non_target_rate,
                        )
                        s_freeze_eff = True
                        sft_aux = exec_sft_mod.backward_multiturn_exec_ce(
                            stage,
                            ex_sft,
                            forward_fn=pilot.packed_forward,
                            capped_log_probs_fn=capped_log_probs,
                            weight=args.exec_sft_weight,
                            chunk=CHUNK,
                            policy=sft_policy,
                            atlas_roles=atlas_roles,
                            host_optimizer=host,
                            protect_experts=args.router_mask,
                            allowed_by_layer=s_allowed,
                            expert_rates_by_layer=s_rates,
                            freeze_shared=s_freeze_eff,
                        )
                        sft_norm = _optimizer_step(
                            stage,
                            opt,
                            host,
                            lrs,
                            opt_steps,
                            allowed_by_layer=s_allowed,
                            expert_rates_by_layer=s_rates,
                            freeze_shared=s_freeze_eff,
                            freeze_router=args.freeze_router_on_aux,
                            ep_mod=ep_mod,
                        )
                        if sft_norm:
                            opt_steps += 1
                            norm = max(norm, sft_norm)
                            if awd is not None:
                                awd_drift = max(
                                    awd_drift,
                                    awd.apply(
                                        lr_scale=min(1.0, opt_steps / WARMUP),
                                        allowed_by_layer=s_allowed,
                                        freeze_shared=s_freeze_eff,
                                        freeze_router=args.freeze_router_on_aux,
                                        locked_experts=args.router_mask,
                                    ),
                                )
                        stats = {**(stats or {}), "exec_sft": sft_aux}
                    sync_ms = 0.0
                    resnap_info = None
                    should_resnap_now = bool(
                        norm
                        and host is not None
                        and (((version + 1) % args.resnap_every == 0) or (pos + 1 == len(sched_all)))
                    )
                    if norm:
                        if awd_drift > 0.0:
                            stats = {**(stats or {}), "awd_l2_drift": round(awd_drift, 6)}
                        if any(not torch.equal(p[expert].detach(), before) for p, expert, before in locks):
                            raise RuntimeError("locked router row drifted")
                        chunk_dirty = True
                        version += 1
                    need_pipe_sync = bool(
                        pipe is not None
                        and chunk_dirty
                        and (should_resnap_now or (version % args.resnap_every == 0) or (pos + 1 == len(sched_all)))
                    )
                    if pipe is not None and (should_resnap_now or need_pipe_sync):
                        if host is not None:
                            host.wait_step()
                        # Serialize GPU 0 actor pause across BOTH resnap_trellis and weight sync so
                        # GPU 1 pinned allocs / Triton Viterbi JIT never collide with GPU 0 CUDAGraph capture.
                        with pipe.pause_for_weight_sync(bump_epoch=need_pipe_sync):
                            if should_resnap_now:
                                t_rs = time.perf_counter()
                                rs_rep = stage.resnap_trellis(opt, only_dirty=True)
                                stage.clear_step_weight_cache()
                                resnap_info = {
                                    "resnap_s": round(time.perf_counter() - t_rs, 3),
                                    "changed_codes": int(rs_rep.get("changed_codes", 0)),
                                    "dirty_buckets": int(rs_rep.get("dirty_buckets", 0)),
                                    "changed_buckets": int(rs_rep.get("changed_buckets", 0)),
                                }
                            if need_pipe_sync:
                                if pipe_psn_ctx is not None:
                                    pipe_psn_ctx.__exit__(None, None, None)
                                    pipe_psn_ctx = None
                                sync_ms = sync(stage, weights, verify_complete=True, dirty_only=True)
                                pipe_sync_epoch += 1
                                # Apply lightweight ES router noise on alternating sync epochs (zero drain barriers).
                                if psn_sched is not None and (pipe_sync_epoch % 2 == 1):
                                    sb_e, sw_e = psn_sched.current_sigmas()
                                    if sb_e > 0.0 or sw_e > 0.0:
                                        cov_e = importlib.import_module("posttrain.rlht.coverage_psn")
                                        p_allow_e = None
                                        if args.expert_policy_routing and ep_mod is not None:
                                            p_allow_e, _ = ep_mod.resolve_allowed_experts("all_non_harm", atlas_roles=atlas_roles)
                                        pipe_psn_ctx = cov_e.perturb_actor_routers(
                                            weights,
                                            seed=args.seed + pipe_sync_epoch * 997,
                                            sigma_bias=sb_e,
                                            sigma_weight=sw_e,
                                            locked_experts=args.router_mask,
                                            allowed_by_layer=p_allow_e,
                                        )
                                        pipe_psn_ctx.__enter__()
                                chunk_dirty = False
                    else:
                        if should_resnap_now:
                            assert host is not None
                            host.wait_step()
                            t_rs = time.perf_counter()
                            rs_rep = stage.resnap_trellis(opt, only_dirty=True)
                            stage.clear_step_weight_cache()
                            resnap_info = {
                                "resnap_s": round(time.perf_counter() - t_rs, 3),
                                "changed_codes": int(rs_rep.get("changed_codes", 0)),
                                "dirty_buckets": int(rs_rep.get("dirty_buckets", 0)),
                                "changed_buckets": int(rs_rep.get("changed_buckets", 0)),
                            }
                        if chunk_dirty and is_chunk_end:
                            if host is not None:
                                host.wait_step()
                            sync_ms = sync(stage, weights, verify_complete=True, dirty_only=True)
                            chunk_dirty = False
                if psn_sched is not None:
                    uniq_ratio = len({tuple(s) for s in seqs}) / max(1, len(seqs))
                    eos_rate = sum(r["finish_reason"] == "eos" for r in records) / max(1, len(records))
                    psn_rec = psn_sched.update(
                        unique_ratio=uniq_ratio,
                        tis_clip_frac=float((stats or {}).get("tis_clip_frac", 0.0)),
                        pass_rate=sum(r["passed"] for r in records) / max(1, len(records)),
                        eos_rate=eos_rate,
                    )
                    stats = {**(stats or {}), "psn": psn_rec}
                event = {
                    "phase": "update" if norm else "skip",
                    "round": i,
                    "version": version,
                    "id": row["id"],
                    "seed": args.seed + i,
                    "passes": sum(r["passed"] for r in records),
                    "stops": dict(Counter(r["finish_reason"] for r in records)),
                    "grad_norm": norm,
                    "sync_ms": sync_ms,
                    "train_s": time.perf_counter() - start,
                    **(
                        {
                            "host_d2h_s": round(float(getattr(host, "last_d2h_seconds", 0.0)), 3),
                            "host_cpu_step_s": round(float(getattr(host, "last_cpu_step_seconds", 0.0)), 3),
                        }
                        if host is not None
                        else {}
                    ),
                    "target_tokens": 0,
                    **({"resnap": resnap_info} if resnap_info is not None else {}),
                    **({"paired_biasbench": pair_info} if pair_info is not None else {}),
                    **(stats or {}),
                }
                _emit(log, event)
                sys.stdout.write(_json(event) + "\n")
                sys.stdout.flush()
            completed_in_run += 1
            completed_total = (args.start_round + completed_in_run) if pipe is not None else (i + 1)
            _mirror_metrics_nonfatal(sync_wait=False)
            do_perm = args.save_every > 0 and completed_total % args.save_every == 0
            do_latest = args.save_latest_every > 0 and completed_total % args.save_latest_every == 0
            if version > last_saved_version and (do_perm or do_latest):
                if do_perm:
                    _save_and_mirror(
                        f"ckpt_r{completed_total:04d}",
                        i,
                        reason="periodic",
                        keep_local=False,
                        completed_rounds_override=completed_total,
                        sync_actor=(pipe is None),
                        async_upload=True,
                    )
                else:
                    _save_and_mirror(
                        "ckpt_latest",
                        i,
                        reason="rolling_latest",
                        keep_local=True,
                        completed_rounds_override=completed_total,
                        sync_actor=(pipe is None),
                        async_upload=True,
                    )
            if stop_requested["sig"] is not None:
                sys.stdout.write(f"[signal] stopping cleanly after R{i} (version={version})\n")
                sys.stdout.flush()
                if pipe is not None:
                    pipe.request_stop()
                break
    except BaseException as exc:
        sys.stdout.write(
            f"[emergency-save] caught {type(exc).__name__}: {exc} at R{last_round} (version={version})\n"
        )
        _tb.print_exc(file=sys.stdout)
        sys.stdout.flush()
        if pipe is not None:
            with contextlib.suppress(Exception):
                pipe.shutdown(wait=False)
            pipe = None
        if version > last_saved_version:
            sys.stdout.write(
                f"[emergency-save] exporting ckpt_latest at R{last_round} (version={version})...\n"
            )
            sys.stdout.flush()
            try:
                _wait_pending_upload()
                _save_and_mirror(
                    "ckpt_latest",
                    last_round,
                    reason=f"emergency_{type(exc).__name__}",
                    keep_local=True,
                    sync_actor=False,
                    async_upload=False,
                )
            except Exception as save_exc:
                sys.stdout.write(f"[emergency-save] FAILED: {type(save_exc).__name__}: {save_exc}\n")
                sys.stdout.flush()
        raise
    finally:
        if pipe is not None:
            try:
                if pipe_psn_ctx is not None:
                    with pipe.pause_for_weight_sync(bump_epoch=False):
                        pipe_psn_ctx.__exit__(None, None, None)
                        pipe_psn_ctx = None
            except Exception:
                pass
            with contextlib.suppress(Exception):
                pipe.shutdown(wait=(stop_requested["sig"] is None))
        _wait_pending_upload()
        _mirror_metrics_nonfatal(sync_wait=True)
        upload_executor.shutdown(wait=True)
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if prev_sigint is not None:
            signal.signal(signal.SIGINT, prev_sigint)
    if not version:
        raise RuntimeError("no parameter updates; no trained model to export")
    if host is not None:
        with _cuda_device_ctx(stage.device):
            host.wait_step()
            stage.resnap_trellis(opt, only_dirty=True)
            stage.clear_step_weight_cache()
            sync(stage, weights, verify_complete=True, dirty_only=True)
    folder = args.out / "box12"
    with _cuda_device_ctx(stage.device):
        stage.export_box12(folder, dense_output_name=args.dense.name)
    _check_export(stage, folder, args.dense.name)
    return version


def _locks(text):
    if text == "none":
        return ()
    try:
        pairs = tuple(tuple(map(int, pair.split(":"))) for pair in text.split(","))
        if any(len(x) != 2 or min(x) < 0 for x in pairs) or len(set(pairs)) != len(pairs):
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use layer:expert pairs separated by commas, or none") from exc
    return pairs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifests-only", action="store_true")
    for key in ("base", "checkpoint", "dense", "signs", "manifests", "tasks-dir", "rlht-targets", "exec-sft-traces"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--fit-tag")
    parser.add_argument("--base-sha", help="expected SHA256 of the starting SHA256SUMS file")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--rounds", type=int, help="default: one complete pass over the training split")
    parser.add_argument("--streams", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT, help="Context window bound (default 1048576 full model context)")
    parser.add_argument("--max-new", type=int, default=MAX_NEW, help="Per-reply token limit (0 = uncapped until EOS up to --max-context)")
    parser.add_argument("--pack-tokens", type=int, default=PACK, help="Learner packed microbatch target tokens (default 8192)")
    parser.add_argument("--effort", type=float, default=EFFORT)
    parser.add_argument("--train-router", action="store_true")
    parser.add_argument(
        "--train-router-bias", action="store_true", help="Expose selection bias; hard top-k has no bias derivative"
    )
    parser.add_argument("--router-mask", type=_locks, default=DEFAULT_LOCKS)
    parser.add_argument("--lr-router", type=float, default=2e-5)
    parser.add_argument("--train-codes", action="store_true")
    parser.add_argument("--lr-codes", type=float, default=2.5e-3)
    # Keep recurrent middle-cycle controllers, sconv, and attn_res queries frozen by default during RLVR:
    # QAH already healed them to 0.0105 64K KL, and mutating 36-pass recurrent controllers in RL destabilizes
    # long-horizon CoT (causing exact-loop collapse past 4K tokens).
    parser.add_argument("--train-tables", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train-controllers", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train-sconv", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train-queries", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--freeze-router-on-aux", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resnap-every", type=int, default=1, help="Resnap dirty Trellis buckets every N updated rounds (default 1 = once per round, never per substep)")
    parser.add_argument("--offload-gpu-grad-accum", action="store_true", help="Accumulate 24.46B Trellis grads on dedicated learner GPU (45.6 GiB BF16) and flush via pinned async D2H once per step")
    parser.add_argument("--defer-trellis-bwd", action="store_true", help="Run Trellis STE backward once per step on GPU `_deferred_dw` (requires --train-codes and --offload-gpu-grad-accum)")
    parser.add_argument("--include-biasbench", action="store_true", help="Include disjoint SLCI BiasBench rows when generating manifests")
    parser.add_argument("--biasbench-version", choices=("v1", "v2"), default="v1", help="BiasBench prompt/grader version ('v2' fixes merit footer, subtle disclaimers, adds religion & nationality)")
    parser.add_argument("--include-llm-research-eng", action="store_true", help="Include disjoint LLM Research & Systems Engineering rows (24 train / 8 eval) when generating manifests")
    parser.add_argument("--include-extended-synrl", action="store_true", help="Include full extended public Synoros RLVR suite (doc_format_edu, v100_self_runtime, chess/connect4/othello arenas, slci_public, iit_connectome, void_battler)")
    parser.add_argument("--exclude-domains", type=str, default="", help="Comma-separated domain names to exclude from training schedule (e.g. saturated/dead subsets)")
    parser.add_argument("--domain-weights", type=str, default="", help="Comma-separated domain=int sampling weights per cycle (e.g. biasbench_v2=3,piccosta_fastest=2)")
    parser.add_argument("--frontload-domains", type=str, default="", help="Comma-separated domain:count targeted rounds inserted at --start-round (e.g. prose_antislop:4,doc_format_edu:3)")
    parser.add_argument("--paired-biasbench", action="store_true", help="Roll out both sides of BiasBench counterfactual pairs and score GxG symmetry")
    parser.add_argument("--atlas-path", type=Path, help="Path to master_expert_map_3072.json for per-policy / per-env expert gradient masking")
    parser.add_argument("--expert-policy-routing", action="store_true", help="Route gradients per environment domain using DOMAIN_EXPERT_POLICY + master atlas")
    parser.add_argument("--generalist-rate", type=float, default=1.0, help="Effective post-AdamW LR multiplier in [0,1] for generalist experts (e.g. 0.2)")
    parser.add_argument("--bridge-rate", type=float, default=1.0, help="Effective post-AdamW LR multiplier in [0,1] for entangled harm/lecturing bridges (e.g. 0.25)")
    parser.add_argument("--non-target-rate", type=float, default=0.0, help="Soft post-AdamW LR multiplier in [0,1] for non-target non-harm experts (0=hard freeze; ignored on freeze_shared surgical policies)")
    parser.add_argument("--base-router-graft-dir", type=Path, default=None, help="Optional pretrained Inkling-2-Mini-Base dir to graft router rows before RL")
    parser.add_argument("--base-router-graft-set", choices=("safe14", "bad19"), default="safe14", help="Router graft subset (default safe14 drops 5 coding-entangled loopers)")
    parser.add_argument("--base-router-graft-alpha", type=float, default=0.5, help="Blend factor in (0,1] for --base-router-graft-dir")
    parser.add_argument("--constitution-every", type=int, default=0, help="Interleave pure-CE Synkling Constitution rehearsal every N rounds (0=off)")
    parser.add_argument("--constitution-weight", type=float, default=0.25, help="Pure-CE loss scale for Constitution rehearsal")
    parser.add_argument("--rlht-every", type=int, default=1, help="Interleave one RLHT target every N rounds when --rlht-targets is set")
    parser.add_argument("--rlht-max-tokens", type=int, default=6144, help="Max token length (prefix + target) for RLHT / distilled targets")
    parser.add_argument("--rlht-include-thinking", action="store_true", help="Supervise verified thinking trace inside RLHT / distilled targets")
    parser.add_argument("--exec-sft-every", type=int, default=0, help="Interleave one multi-turn Piccosta exec Pure-CE trace every N rounds (0=off)")
    parser.add_argument("--exec-sft-weight", type=float, default=0.35, help="Pure-CE loss scale for multi-turn exec SFT step")
    parser.add_argument("--exec-sft-max-tokens", type=int, default=4096, help="Max token length (clean assistant-turn boundary) for multi-turn exec SFT")
    parser.add_argument("--exec-sft-policy", default="tool_agency_only", help="Expert policy mask for multi-turn exec SFT step")
    parser.add_argument("--ac-mode", choices=("keep_moe", "full", "cheap", "moe", "none"), default="full", help="Activation checkpointing mode")
    parser.add_argument("--use-fp8", action="store_true", help="Enable FP8 E4M3FN student MoE grouped GEMMs + step weight cache")
    parser.add_argument("--fp8-weight-cache", choices=("all", "loop", "none"), default="all", help="FP8 decoded weight cache scope when --use-fp8 is set")
    parser.add_argument("--bf16-weight-cache", choices=("all", "loop", "none"), default="none", help="Decompressed BF16 weight cache scope when --use-fp8 is off")
    parser.add_argument("--psn-sigma-bias", type=float, default=0.0, help="Router bias parameter-space noise sigma during rollouts (0=off)")
    parser.add_argument("--psn-sigma-weight", type=float, default=0.0, help="Router weight parameter-space noise sigma during rollouts (0=off)")
    parser.add_argument("--psn-phenotypes", type=int, default=4, help="Number of coherent routing phenotypes per rollout group when PSN is enabled")
    parser.add_argument("--psn-tis-cap", type=float, default=2.0, help="Truncated Importance Sampling ratio cap (0=disabled)")
    parser.add_argument("--awd-weight", type=float, default=0.0, help="Anchored Weight Decay pull toward initial healed checkpoint (0=off)")
    parser.add_argument("--require-public", action="store_true", help="Fail fast if any auxiliary SFT/RLHT dataset lacks verified public train-only provenance")
    parser.add_argument("--save-every", type=int, default=0, help="Export a permanent numbered Box-12 checkpoint every N rounds (0=final only)")
    parser.add_argument("--save-latest-every", type=int, default=5, help="Export & mirror rolling ckpt_latest every N rounds (0=off)")
    parser.add_argument("--start-round", type=int, default=0, help="Skip schedule indices < start_round when resuming from a saved checkpoint")
    parser.add_argument("--rollout-batch-tasks", type=int, default=1, help="Batch M tasks together through ContinuousBatchEngine (e.g. 8 -> B=64)")
    parser.add_argument("--pipeline-rl", action=argparse.BooleanOptionalAction, default=False, help="Non-draining async GPU0 actor / GPU1 learner PipelineRL streaming (4-5x faster)")
    parser.add_argument("--max-inflight-tasks", type=int, default=10, help="Max concurrent in-flight tasks in --pipeline-rl mode (bounds off-policy staleness)")
    parser.add_argument("--save-mirror-dir", type=Path, default=None, help="Optional persistent dir (e.g. bucket mount) to mirror metrics.jsonl and mid-run checkpoints")
    parser.add_argument("--hf-bucket-id", type=str, default=None, help="Optional HF bucket id (e.g. user/bucket) to mirror checkpoints directly via HfApi HTTP/Xet (bypasses FUSE)")
    parser.add_argument("--hf-bucket-prefix", type=str, default=None, help="Remote prefix inside --hf-bucket-id (e.g. runs/unified_24b_...)")
    parser.add_argument("--learner-device", default="cuda", help="A separate CUDA device may host the learner")
    args = parser.parse_args(argv)
    if not (
        0 <= args.effort <= 0.99
        and 0 <= args.max_new <= args.max_context
        and args.max_context >= 1024
        and args.pack_tokens >= 512
        and args.streams >= 2
        and args.workers >= 1
        and math.isfinite(args.beta)
        and args.beta >= 0
        and (args.rounds is None or args.rounds > 0)
        and all(math.isfinite(v) and v > 0 for v in (args.lr_router, args.lr_codes))
        and all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in (args.generalist_rate, args.bridge_rate, args.non_target_rate))
        and math.isfinite(args.base_router_graft_alpha)
        and 0.0 < args.base_router_graft_alpha <= 1.0
        and args.resnap_every >= 1
        and args.save_every >= 0
        and args.save_latest_every >= 0
        and args.start_round >= 0
        and args.rollout_batch_tasks >= 1
        and args.rlht_max_tokens >= 512
        and args.seed >= 0
    ):
        parser.error("invalid sampling or learning settings")
    if args.train_router_bias and not args.train_router:
        parser.error("--train-router-bias also needs --train-router")
    if args.offload_gpu_grad_accum and not args.train_codes:
        parser.error("--offload-gpu-grad-accum requires --train-codes")
    if args.defer_trellis_bwd and not (args.train_codes and args.offload_gpu_grad_accum):
        parser.error("--defer-trellis-bwd requires --train-codes and --offload-gpu-grad-accum")
    if args.rlht_targets is not None and (args.manifests_only or not args.beta):
        parser.error("RLHT is a separate, opt-in hindsight run; use positive --beta")
    if not args.manifests_only:
        for name in ("base", "checkpoint", "dense", "signs", "base_sha", "fit_tag"):
            if not getattr(args, name):
                parser.error(f"missing --{name.replace('_', '-')}")
        if not args.manifests and not args.tasks_dir:
            parser.error("missing --manifests or --tasks-dir")
        if args.expert_policy_routing and args.atlas_path is None:
            parser.error("--expert-policy-routing requires --atlas-path")
        if args.exec_sft_traces is not None and args.exec_sft_every > 0:
            ep_mod = importlib.import_module("rlht.expert_policy")
            sft_policy = (
                args.exec_sft_policy
                if (args.exec_sft_policy and args.exec_sft_policy != "none")
                else "all_non_harm"
            )
            if sft_policy not in ep_mod.POLICY_SPECS:
                parser.error(f"unknown --exec-sft-policy: {sft_policy!r}")
            roles = ep_mod.POLICY_SPECS[sft_policy].get("roles")
            if roles is not None and len(roles) > 0 and args.atlas_path is None:
                parser.error(
                    f"--exec-sft-policy {sft_policy!r} requires --atlas-path "
                    "(or pass --exec-sft-policy all_non_harm)"
                )
        if args.require_public:
            if args.rlht_targets is not None and not _is_verified_public_jsonl(args.rlht_targets):
                parser.error(f"--require-public rejected non-public or non-train --rlht-targets: {args.rlht_targets}")
            if args.exec_sft_traces is not None and not _is_verified_public_jsonl(args.exec_sft_traces):
                parser.error(f"--require-public rejected non-public or non-train --exec-sft-traces: {args.exec_sft_traces}")
    return args


_PUBLIC_AUX_PROVENANCES = frozenset(
    {
        "live_baseten",
        "public_baseten_kimi_distill",
        "public_constitution",
        "public_rlvr",
        "public_halo_distill",
    }
)


def _is_verified_public_jsonl(path: Path) -> bool:
    """Return True iff every non-empty row in a .jsonl/.jsonl.gz file has verified public train-only provenance."""
    if not path.is_file():
        return False
    opener = gzip.open if path.suffix == ".gz" else open
    count = 0
    try:
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                if not isinstance(rec, dict):
                    return False
                prov = rec.get("provenance")
                split = rec.get("split")
                if not isinstance(prov, str) or prov not in _PUBLIC_AUX_PROVENANCES:
                    return False
                if split != "train":
                    return False
                count += 1
    except (OSError, ValueError, TypeError):
        return False
    return count > 0


def main():
    args = parse_args()
    _ensure_external_tasks_envs(args.tasks_dir)
    if args.manifests_only:
        if args.tasks_dir is not None:
            syn_mod = _synoros_loader(args.tasks_dir)
            args.out.mkdir(parents=True, exist_ok=False)
            info = {"seed": args.seed, "source": "synoros_tasks", "skipped": {}}
            for split in ("train", "eval"):
                split_rows = syn_mod.load_tasks(args.tasks_dir, split=split)
                path = args.out / f"{split}.jsonl"
                with path.open("x", encoding="utf-8") as f:
                    for row in split_rows:
                        f.write(_json(row) + "\n")
                info[split] = {
                    "count": len(split_rows),
                    "domains": dict(sorted(Counter(r["domain"] for r in split_rows).items())),
                    "sha256": _sha(path),
                }
            (args.out / "manifest.json").write_text(_json(info) + "\n", encoding="utf-8")
            sys.stdout.write(_json(info) + "\n")
            return
        sys.stdout.write(
            _json(
                write_manifests(
                    args.out,
                    args.seed,
                    include_biasbench=args.include_biasbench,
                    include_llm_research_eng=args.include_llm_research_eng,
                    include_extended_synrl=args.include_extended_synrl,
                    biasbench_version=args.biasbench_version,
                )
            )
            + "\n"
        )
        return
    if args.tasks_dir is not None:
        rows = _synoros_loader(args.tasks_dir).load_tasks(args.tasks_dir, split="train")
        skipped = {}
        manifest_sha = hashlib.sha256(
            "\n".join(sorted(f"{r['id']}:{r['domain']}" for r in rows)).encode("utf-8")
        ).hexdigest()
    else:
        rows, skipped = available_rows(load_manifests(args.manifests)["train"])
        manifest_sha = _sha(args.manifests / "manifest.json")
    if args.exclude_domains:
        drop_doms = {d.strip() for d in args.exclude_domains.split(",") if d.strip()}
        rows = [r for r in rows if r["domain"] not in drop_doms]
        if not rows:
            raise ValueError(f"no active tasks left after excluding {sorted(drop_doms)}")
    if (
        args.base_sha != _sha(args.checkpoint / "SHA256SUMS")
        or args.dense.resolve().parent != args.checkpoint.resolve()
    ):
        raise ValueError("unexpected starting checkpoint")
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=args.checkpoint, check=True)
    args.out.mkdir(parents=True, exist_ok=False)
    log = args.out / "metrics.jsonl"
    public_run = (
        (args.rlht_targets is None or _is_verified_public_jsonl(args.rlht_targets))
        and (args.exec_sft_traces is None or _is_verified_public_jsonl(args.exec_sft_traces))
    )
    _emit(
        log,
        {
            "phase": "config",
            "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "public_run": public_run,
            "skipped": skipped,
            "code_sha": _sha(Path(__file__)),
            "manifest_sha": manifest_sha,
        },
    )
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    pilot = importlib.import_module("run_box12_exec")
    probe_ids = _prefix(tok, rows[0], args.effort)[-64:]
    rollout_max_batch = min(64, max(8, args.streams, args.rollout_batch_tasks * args.streams))
    weights, engine = load_actor(args.base, args.checkpoint, args.signs, args.streams, max_batch=rollout_max_batch)
    with _cuda_device_ctx(weights.arena.device):
        before = pilot.probe(engine, probe_ids)
    version = _train(args, engine, weights, tok, rows, log)
    with _cuda_device_ctx(weights.arena.device):
        trained = pilot.probe(engine, probe_ids)
    del engine, weights
    gc.collect()
    torch.cuda.empty_cache()
    folder = args.out / "box12"
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=folder, check=True)
    weights, engine = load_actor(args.base, folder, args.signs, args.streams)
    with _cuda_device_ctx(weights.arena.device):
        fresh = pilot.probe(engine, probe_ids)
    change = (trained - before).abs().max().item()
    drift = (trained - fresh).abs().max().item()
    _emit(
        log,
        {
            "phase": "reload",
            "version": version,
            "base_max_diff": change,
            "reload_max_diff": drift,
            "export_sha": _sha(folder / "SHA256SUMS"),
        },
    )
    if not (math.isfinite(change) and change > 0 and drift == 0):
        raise RuntimeError("unchanged or non-reproducible checkpoint")
    _emit(log, {"phase": "done", "updates": version})


if __name__ == "__main__":
    main()

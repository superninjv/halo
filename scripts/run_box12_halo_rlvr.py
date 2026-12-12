"""Train native Box-12 parameters with Halo group advantages and optional hindsight.

Use PYTHONPATH=.:posttrain:posttrain/trellis:scripts plus the SGLang-Trellis checkout.
First run --manifests-only --out DIR. Use --manifests DIR for both A/B runs and
DIR/eval.jsonl for eval_box12_halo_bench.py. No judge or training sees eval keys.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import multiprocessing
import os
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from heal.distill import capped_log_probs, distillation_loss
from heal.standalone_model import StandaloneInklingStage
from heal.turboquant_kv import TurboQuantKVConfig
from rlvr.exec_task import TOOLS, make_case
from safetensors import safe_open
from transformers import AutoTokenizer

from halo.trainers.grpo.objective.advantages import group_relative_advantages

# Same native sampling distribution, packed forward, head chunks and DAPO clipping as run_box12_exec.
EOS = 200006
EFFORT = 0.6
MAX_NEW = 2048
MAX_BUDGET = 3072
PACK = 4096
CHUNK = 512
CLIP_LOW, CLIP_HIGH = 0.20, 0.28
WARMUP = 3
DEFAULT_LOCKS = ((9, 104), (10, 32), (10, 70))


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _emit(path, event):
    with path.open("a", encoding="utf-8") as f:
        f.write(_json(event) + "\n")


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _tasks():
    return importlib.import_module("rlvr.halo_public_tasks")


def write_manifests(directory, seed):
    tasks = _tasks()
    dataset = tasks.build_manifests(seed)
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


def reply_weights(scores, lengths):
    """The group mean of per-reply means, even when replies land in different packs."""
    if len(scores) != len(lengths) or len(scores) < 2 or min(lengths) <= 0:
        raise ValueError("need at least two nonempty replies")
    rewards = torch.tensor(scores, dtype=torch.float32)
    advantage = group_relative_advantages(rewards, len(scores), "group")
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


def backward_group(stage, prefix, privileged, seqs, old, scores, beta, *, finish_reasons, passed=None, forward=None):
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
    weights = reply_weights(scores, lengths)
    if not torch.isfinite(weights).all() or [len(row) for row in old] != lengths:
        raise ValueError("nonfinite advantage or misaligned sampler")
    if passed is None:
        passed = [score > 0 for score in scores]
    eligible = [bool(beta and not ok and stop == "eos") for ok, stop in zip(passed, finish_reasons, strict=True)]
    if len(eligible) != len(seqs):
        raise ValueError("reply metadata count mismatch")
    count = sum(eligible)
    if not weights.any() and not count:
        return None
    teacher_prefix = (
        [privileged] * len(seqs) if count and privileged and isinstance(privileged[0], int) else privileged
    )
    if count and (not teacher_prefix or len(teacher_prefix) != len(seqs)):
        raise ValueError("missing verifier feedback")
    cap = float(stage.config.final_logit_cap)
    stats = Counter(rl_loss=0.0, reverse_kl=0.0, target_tokens=0)
    diffs = []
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
            (beta * kl).backward()
            stats["reverse_kl"] += kl.item()
            stats["target_tokens"] += len(teacher)
            del teacher, target, kl, teachers
        student.backward(leaf.grad)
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
    }


def _prefix(tok, row, effort, feedback=None):
    options = {}
    if row["domain"] == "exec_task":
        case = make_case(row["meta"]["index"], evaluation=row["split"] == "eval", workload=True)
        if case.prompt != row["prompt"]:
            raise ValueError("exec workload changed")
        options["tools"] = TOOLS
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


def _grade(row, answer):
    result = _tasks().grade_row(row, answer)
    if type(result["passed"]) is not bool or not math.isfinite(result["reward"]) or result.get("infra_error"):
        raise RuntimeError(f"Invalid grader result: {row['id']}")
    return {"passed": result["passed"], "reward": float(result["reward"]), "diagnostics": str(result["diagnostics"])}


def _rollout(engine, tok, row, *, effort, max_new, seed, k, greedy, pool):
    if tok.convert_tokens_to_ids("<|content_model_end_sampling|>") != EOS:
        raise ValueError("unexpected tokenizer EOS")
    prefix = _prefix(tok, row, effort)
    if greedy:
        if k != 1 or engine.cfg.end_of_sequence_token != EOS:
            raise ValueError("greedy evaluation requires one stream and the native EOS")
        start = time.perf_counter()
        ids, cache, _ = engine.generate_greedy_fast(prefix, max_new_tokens=max_new, kv_mode="tq", use_graph=True)
        seconds = time.perf_counter() - start
        del cache
        # Native graph warmup can emit one token after a first-token EOS.
        seqs = [ids[: ids.index(EOS) + 1] if EOS in ids else ids]
        old = None
    else:
        seqs, old, stats = engine.generate_batch_sampled(
            prefix,
            num_streams=k,
            max_new_tokens=max_new,
            temperature=1.0,
            top_p=1.0,
            seed=seed,
            eos_token_id=EOS,
            kv_mode="tq",
            use_graph=True,
        )
        seconds = stats["wall_s"]
    if len(seqs) != k or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("incomplete rollout or invalid generation timing")
    futures = []
    for seq in seqs:
        if not seq or len(seq) > max_new or EOS in seq[:-1] or (seq[-1] != EOS and len(seq) != max_new):
            raise RuntimeError("invalid stop or empty sample")
        if seq[-1] != EOS:
            futures.append(None)
            continue
        text = tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        answer = text if row["domain"] == "exec_task" else _final(text)
        futures.append(pool.submit(_grade, row, answer) if answer.strip() else None)
    records = []
    for i, (seq, future) in enumerate(zip(seqs, futures, strict=True)):
        stop = "eos" if seq[-1] == EOS else "length"
        result = (
            future.result()
            if future is not None
            else {
                "passed": False,
                "reward": 0.0,
                "diagnostics": "length" if stop == "length" else "missing final answer",
            }
        )
        records.append(
            {
                "id": row["id"],
                "domain": row["domain"],
                "finish_reason": stop,
                "tokens": len(seq),
                "seconds": seconds,
                "sample": i,
                "seed": seed,
                **result,
            }
        )
    return prefix, seqs, old, records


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


def load_actor(base: Path, checkpoint: Path, signs: Path, streams: int):
    native = importlib.import_module("sglang_trellis.native_backend")
    weights = native.load_box12_wave32_checkpoint(
        str(base), str(checkpoint), device="cuda", tq_signs_path=str(signs), verify_table_sha=True
    )
    return weights, native.NativeBox12Engine(weights, max_batch=max(8, streams))


def _raw_routers(stage):
    params = dict(stage.named_parameters())
    return {
        hf: params[key]
        for key, hf in stage._hf_param_map().items()
        if key.endswith((".gate_weight", ".gate_bias")) and key in params and params[key].requires_grad
    }


def _check_export(stage, folder, dense_name):
    with safe_open(folder / dense_name, framework="pt", device="cpu") as archive:
        for name, p in _raw_routers(stage).items():
            raw = archive.get_tensor(name + ".raw")
            if raw.dtype != p.dtype or not torch.equal(raw, p.detach().cpu()):
                raise ValueError(f"router changed in export: {name}")


def _optimizer_step(stage, opt, host, lrs, version):
    # Snapshot LUTs and include the offloaded expert gradient in the same norm as standalone_train.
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
    factor = min(1.0, (version + 1) / WARMUP)
    for group, lr in zip(opt.param_groups, lrs, strict=True):
        group["lr"] = lr * factor
    opt.step()
    if host is not None:
        host.launch_step_async(lr_scale=factor, grad_scale=clip)
        host.wait_step()
        stage.resnap_trellis(opt)
    stage.clear_step_weight_cache()
    return norm


def _schedule(rows, seed, rounds):
    # Interleave domains so a short run doesn't just consume the first language in the catalog.
    rng = random.Random(seed)
    buckets = {}
    for row in rows:
        buckets.setdefault(row["domain"], []).append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    if not buckets:
        raise ValueError("empty training split")
    order = []
    while any(buckets.values()):
        domains = sorted(buckets)
        rng.shuffle(domains)
        order.extend(buckets[d].pop() for d in domains if buckets[d])
    return [order[i % len(order)] for i in range(rounds or len(order))]


def _train(args, engine, weights, tok, rows, log):
    pilot = importlib.import_module("run_box12_exec")
    sync = importlib.import_module("heal.box12_actor_sync").sync_stage_to_sglang_trellis
    extra = []
    if args.rlht_targets is not None:
        bridge = importlib.import_module("posttrain.rlht.sdpo_trainer_bridge")
        extra = bridge.load_rlht_dataset(args.rlht_targets, tok, max_seq_len=PACK)
        if not extra or len(extra) != sum(1 for line in args.rlht_targets.read_text().splitlines() if line.strip()):
            raise ValueError("missing or unusable RLHT targets")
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
        offload_gpu_grad_accum=False,
        train_scales=True,
        train_tables=True,
        train_controllers=True,
        train_sconv=True,
        train_queries=True,
        activation_checkpointing=True,
        ac_mode="keep_moe",
        bf16_weight_cache="loop",
        kv_quant_cfg=TurboQuantKVConfig(
            k_bits=4.0, v_bits=3.0, all_visits=False, prefix_keep=8, k_qjl_m=0, sign_seed=20261201
        ),
    )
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
        },
    )
    version = 0
    with _pool(args.workers) as pool:
        for i, row in enumerate(_schedule(rows, args.seed, args.rounds)):
            prefix, seqs, old, records = _rollout(
                engine,
                tok,
                row,
                effort=args.effort,
                max_new=args.max_new,
                seed=args.seed + i,
                k=args.streams,
                greedy=False,
                pool=pool,
            )
            _emit(
                args.out / "rollouts.jsonl",
                {"step": i, "version": version, "prefix": prefix, "seqs": seqs, "old": old, "results": records},
            )
            priv = [
                (
                    _prefix(tok, row, args.effort, r["diagnostics"] or "Rejected by the task verifier.")
                    if args.beta and not r["passed"] and r["finish_reason"] == "eos"
                    else None
                )
                for r in records
            ]
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            if host is not None:
                host.zero_grad()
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
            )
            if extra:
                aux = bridge.backward_rlht_example(
                    stage,
                    extra[i % len(extra)],
                    forward_fn=pilot.packed_forward,
                    capped_log_probs_fn=capped_log_probs,
                    distillation_loss_fn=distillation_loss,
                    beta_sdpo=args.beta,
                )
                stats = {**(stats or {}), "rlht": aux}
            norm = _optimizer_step(stage, opt, host, lrs, version) if stats else 0.0
            sync_ms = 0.0
            if norm:
                if any(not torch.equal(p[expert].detach(), before) for p, expert, before in locks):
                    raise RuntimeError("locked router row drifted")
                sync_ms = sync(stage, weights, verify_complete=True)
                version += 1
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
                "target_tokens": 0,
                **(stats or {}),
            }
            _emit(log, event)
            sys.stdout.write(_json(event) + "\n")
            sys.stdout.flush()
    if not version:
        raise RuntimeError("no parameter updates; no trained model to export")
    folder = args.out / "box12"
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
    for key in ("base", "checkpoint", "dense", "signs", "manifests", "rlht-targets"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--fit-tag")
    parser.add_argument("--base-sha", help="expected SHA256 of the starting SHA256SUMS file")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--rounds", type=int, help="default: one complete pass over the training split")
    parser.add_argument("--streams", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--max-new", type=int, default=MAX_NEW)
    parser.add_argument("--effort", type=float, default=EFFORT)
    parser.add_argument("--train-router", action="store_true")
    parser.add_argument(
        "--train-router-bias", action="store_true", help="Expose selection bias; hard top-k has no bias derivative"
    )
    parser.add_argument("--router-mask", type=_locks, default=DEFAULT_LOCKS)
    parser.add_argument("--lr-router", type=float, default=2e-5)
    parser.add_argument("--train-codes", action="store_true")
    parser.add_argument("--lr-codes", type=float, default=2.5e-3)
    parser.add_argument("--learner-device", default="cuda", help="A separate CUDA device may host the learner")
    args = parser.parse_args(argv)
    if not (
        0 <= args.effort <= 0.99
        and 1 <= args.max_new <= MAX_BUDGET
        and args.streams >= 2
        and args.workers >= 1
        and math.isfinite(args.beta)
        and args.beta >= 0
        and (args.rounds is None or args.rounds > 0)
        and all(math.isfinite(v) and v > 0 for v in (args.lr_router, args.lr_codes))
        and args.seed >= 0
    ):
        parser.error("invalid sampling or learning settings")
    if args.train_router_bias and not args.train_router:
        parser.error("--train-router-bias also needs --train-router")
    if args.rlht_targets is not None and (args.manifests_only or not args.beta):
        parser.error("RLHT is a separate, opt-in hindsight run; use positive --beta")
    if not args.manifests_only:
        for name in ("base", "checkpoint", "dense", "signs", "base_sha", "fit_tag", "manifests"):
            if not getattr(args, name):
                parser.error(f"missing --{name.replace('_', '-')}")
    return args


def main():
    args = parse_args()
    if args.manifests_only:
        sys.stdout.write(_json(write_manifests(args.out, args.seed)) + "\n")
        return
    rows, skipped = available_rows(load_manifests(args.manifests)["train"])
    if (
        args.base_sha != _sha(args.checkpoint / "SHA256SUMS")
        or args.dense.resolve().parent != args.checkpoint.resolve()
    ):
        raise ValueError("unexpected starting checkpoint")
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=args.checkpoint, check=True)
    args.out.mkdir(parents=True, exist_ok=False)
    log = args.out / "metrics.jsonl"
    _emit(
        log,
        {
            "phase": "config",
            "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "public_run": args.rlht_targets is None,
            "skipped": skipped,
            "code_sha": _sha(Path(__file__)),
            "manifest_sha": _sha(args.manifests / "manifest.json"),
        },
    )
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    pilot = importlib.import_module("run_box12_exec")
    probe_ids = _prefix(tok, rows[0], args.effort)[-64:]
    weights, engine = load_actor(args.base, args.checkpoint, args.signs, args.streams)
    before = pilot.probe(engine, probe_ids)
    version = _train(args, engine, weights, tok, rows, log)
    trained = pilot.probe(engine, probe_ids)
    del engine, weights
    gc.collect()
    torch.cuda.empty_cache()
    folder = args.out / "box12"
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=folder, check=True)
    weights, engine = load_actor(args.base, folder, args.signs, args.streams)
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

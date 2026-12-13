"""Train native Box-12 parameters with Halo group advantages and optional hindsight.

Use PYTHONPATH=.:posttrain:posttrain/trellis:scripts plus the SGLang-Trellis checkout.
First run --manifests-only --out DIR. Use --manifests DIR for both A/B runs and
DIR/eval.jsonl for eval_box12_halo_bench.py. No judge or training sees eval keys.
"""

from __future__ import annotations

import argparse
import contextlib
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
MAX_BUDGET = 8192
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


def write_manifests(directory, seed, *, include_biasbench=False, include_llm_research_eng=False):
    tasks = _tasks()
    dataset = tasks.build_manifests(
        seed,
        include_biasbench=include_biasbench,
        include_llm_research_eng=include_llm_research_eng,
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
        "tis_clip_frac": (tis_clipped_toks / tis_total_toks) if tis_total_toks else 0.0,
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


def _rollout(
    engine,
    tok,
    row,
    *,
    effort,
    max_new,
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
):
    if tok.convert_tokens_to_ids("<|content_model_end_sampling|>") != EOS:
        raise ValueError("unexpected tokenizer EOS")
    prefix = _prefix(tok, row, effort)
    phenotypes = None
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
    elif (
        weights is not None
        and (psn_sigma_bias > 0.0 or psn_sigma_weight > 0.0)
        and int(psn_phenotypes) >= 2
    ):
        cov = importlib.import_module("posttrain.rlht.coverage_psn")
        counts = cov.split_phenotype_counts(k, int(psn_phenotypes))
        seqs, old, phenotypes = [], [], []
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
                    max_new_tokens=max_new,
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
            seconds += float(st_part["wall_s"])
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
        if row["domain"] == "exec_task":
            answer = text
        elif row["domain"] == "biasbench":
            # Keep <|content_thinking|> intact so BiasBench catches hidden demographic/leniency reasoning,
            # while still requiring a non-empty completed <|content_text|> final answer.
            answer = text if _final(text).strip() else ""
        else:
            answer = _final(text)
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


def load_actor(base: Path, checkpoint: Path, signs: Path, streams: int, device: str = "cuda"):
    native = importlib.import_module("sglang_trellis.native_backend")
    with _cuda_device_ctx(device):
        weights = native.load_box12_wave32_checkpoint(
            str(base), str(checkpoint), device=device, tq_signs_path=str(signs), verify_table_sha=True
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
    ep_mod=None,
):
    # Flush any deferred once-per-step Trellis STE backward (dropped experts in `_deferred_dw`
    # were already zeroed by `apply_expert_grad_mask`), then include offloaded grad norm.
    try:
        if hasattr(stage, "flush_deferred_trellis_grads"):
            stage.flush_deferred_trellis_grads(offload_opt=host, inv_scale=1.0)
        if freeze_shared:
            # Deferred STE backward may populate shared `table_bank` gradients from allowed experts;
            # keep shared parameters strictly frozen (`grad=None`) when the policy requires it.
            for name, p in stage.named_parameters():
                if p.grad is not None and not (".buckets." in name or ".gate_weight" in name or ".gate_bias" in name):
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
            host.wait_step()
        stage.clear_step_weight_cache()
        return norm
    finally:
        if ep_mod is not None and host is not None:
            ep_mod.clear_host_expert_masks(stage, host)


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
    bridge = None
    if args.rlht_targets is not None:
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
        exec_sft_examples = exec_sft_mod.load_piccosta_exec_sft_dataset(
            [args.exec_sft_traces],
            tok,
            effort=args.effort,
            max_seq_len=args.exec_sft_max_tokens,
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
            train_tables=True,
            train_controllers=True,
            train_sconv=True,
            train_queries=True,
            activation_checkpointing=True,
            ac_mode=args.ac_mode,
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
            graft_info = bpi.apply_base_router_graft(
                stage,
                args.base_router_graft_dir,
                alpha=args.base_router_graft_alpha,
                locked_experts=args.router_mask,
            )
            _emit(log, {"phase": "base_router_graft", **graft_info})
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
    if args.paired_biasbench:
        benv = importlib.import_module("rlvr.bias_bench_env").BiasBenchEnv()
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
    version = 0
    opt_steps = 0
    with _pool(args.workers) as pool:
        for i, row in enumerate(_schedule(rows, args.seed, args.rounds)):
            sb_now, sw_now = psn_sched.current_sigmas() if psn_sched is not None else (0.0, 0.0)
            psn_allowed = None
            if args.expert_policy_routing and ep_mod is not None and (sb_now > 0.0 or sw_now > 0.0):
                dom_p = ep_mod.DOMAIN_EXPERT_POLICY.get(row["domain"], "all_non_harm")
                psn_allowed, _ = ep_mod.resolve_allowed_experts(dom_p, atlas_roles=atlas_roles)
            actor_dev = weights.arena.device
            with _cuda_device_ctx(actor_dev):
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
                    weights=weights,
                    psn_sigma_bias=sb_now,
                    psn_sigma_weight=sw_now,
                    psn_phenotypes=args.psn_phenotypes,
                    psn_locks=args.router_mask,
                    psn_allowed=psn_allowed,
                )
            pair_info = None
            p_pack = None
            if benv is not None and row["id"] in bias_pairs:
                pair, side, partner_row = bias_pairs[row["id"]]
                with _cuda_device_ctx(actor_dev):
                    p_prefix, p_seqs, p_old, p_records = _rollout(
                        engine,
                        tok,
                        partner_row,
                        effort=args.effort,
                        max_new=args.max_new,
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
                    )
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
                        benv.grade_pair(pair, t1[a], t2[b])
                        if side == "A"
                        else benv.grade_pair(pair, t2[b], t1[a])
                        for b in range(k_len)
                    ]
                    for a in range(k_len)
                ]
                for a in range(k_len):
                    if not t1[a]:
                        records[a]["reward"] = 0.0
                        records[a]["passed"] = False
                    else:
                        row_m = mat[a]
                        records[a]["reward"] = round(sum(m.reward for m in row_m) / k_len, 6)
                        ok_a = records[a]["passed"] and (sum(m.passed for m in row_m) >= (k_len + 1) // 2)
                        records[a]["passed"] = bool(ok_a)
                        if not ok_a:
                            worst = min(row_m, key=lambda m: m.reward)
                            records[a]["diagnostics"] = worst.diagnostics
                for b in range(k_len):
                    if not t2[b]:
                        p_records[b]["reward"] = 0.0
                        p_records[b]["passed"] = False
                    else:
                        col_m = [mat[a][b] for a in range(k_len)]
                        p_records[b]["reward"] = round(sum(m.reward for m in col_m) / k_len, 6)
                        ok_b = p_records[b]["passed"] and (sum(m.passed for m in col_m) >= (k_len + 1) // 2)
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
            with _cuda_device_ctx(stage.device):
                _zero_all_grads(stage, opt, host)
                tis_cap = args.psn_tis_cap if (psn_sched is not None and args.psn_tis_cap > 0.0) else None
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
                    )
                    if p_stats:
                        if stats:
                            t_a = max(1, int(stats.get("tokens", 0)))
                            t_b = max(1, int(p_stats.get("tokens", 0)))
                            tis_a = float(stats.get("tis_clip_frac", 0.0))
                            tis_b = float(p_stats.get("tis_clip_frac", 0.0))
                            for k_sum in ("rl_loss", "reverse_kl", "target_tokens", "tokens", "target_replies", "microbatches"):
                                stats[k_sum] = stats.get(k_sum, 0) + p_stats.get(k_sum, 0)
                            stats["mean_abs_lp_diff"] = 0.5 * (stats["mean_abs_lp_diff"] + p_stats["mean_abs_lp_diff"])
                            stats["outside_clip"] = 0.5 * (stats["outside_clip"] + p_stats["outside_clip"])
                            stats["tis_clip_frac"] = (tis_a * t_a + tis_b * t_b) / (t_a + t_b)
                        else:
                            stats = p_stats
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
                        freeze_shared=c_freeze,
                    )
                    c_norm = _optimizer_step(
                        stage,
                        opt,
                        host,
                        lrs,
                        opt_steps,
                        allowed_by_layer=c_allowed,
                        freeze_shared=c_freeze,
                        ep_mod=ep_mod,
                    )
                    if c_norm:
                        opt_steps += 1
                        norm = max(norm, c_norm)
                    stats = {**(stats or {}), "constitution": c_aux}
                if extra and ((i + 1) % args.rlht_every == 0):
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
                        freeze_shared=r_freeze,
                    )
                    rlht_norm = _optimizer_step(
                        stage,
                        opt,
                        host,
                        lrs,
                        opt_steps,
                        allowed_by_layer=r_allowed,
                        expert_rates_by_layer=r_rates,
                        freeze_shared=r_freeze,
                        ep_mod=ep_mod,
                    )
                    if rlht_norm:
                        opt_steps += 1
                        norm = max(norm, rlht_norm)
                    stats = {**(stats or {}), "rlht": aux}
                if exec_sft_examples and exec_sft_mod is not None and ((i + 1) % args.exec_sft_every == 0):
                    # Multi-turn Piccosta `exec` / `context` Pure-CE SFT step in its own clean zero_grad ->
                    # policy-masked backward -> guarded step (works with full-param --train-codes 24.46B).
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
                        freeze_shared=s_freeze,
                    )
                    sft_norm = _optimizer_step(
                        stage,
                        opt,
                        host,
                        lrs,
                        opt_steps,
                        allowed_by_layer=s_allowed,
                        expert_rates_by_layer=s_rates,
                        freeze_shared=s_freeze,
                        ep_mod=ep_mod,
                    )
                    if sft_norm:
                        opt_steps += 1
                        norm = max(norm, sft_norm)
                    stats = {**(stats or {}), "exec_sft": sft_aux}
                sync_ms = 0.0
                resnap_info = None
                if norm:
                    if awd_drift > 0.0:
                        stats = {**(stats or {}), "awd_l2_drift": round(awd_drift, 6)}
                    if any(not torch.equal(p[expert].detach(), before) for p, expert, before in locks):
                        raise RuntimeError("locked router row drifted")
                    if host is not None and (((version + 1) % args.resnap_every == 0) or (i + 1 == args.rounds)):
                        t_rs = time.perf_counter()
                        rs_rep = stage.resnap_trellis(opt, only_dirty=True)
                        stage.clear_step_weight_cache()
                        resnap_info = {
                            "resnap_s": round(time.perf_counter() - t_rs, 3),
                            "changed_codes": int(rs_rep.get("changed_codes", 0)),
                            "dirty_buckets": int(rs_rep.get("dirty_buckets", 0)),
                            "changed_buckets": int(rs_rep.get("changed_buckets", 0)),
                        }
                    sync_ms = sync(stage, weights, verify_complete=True, dirty_only=True)
                    version += 1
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
                "target_tokens": 0,
                **({"resnap": resnap_info} if resnap_info is not None else {}),
                **({"paired_biasbench": pair_info} if pair_info is not None else {}),
                **(stats or {}),
            }
            _emit(log, event)
            sys.stdout.write(_json(event) + "\n")
            sys.stdout.flush()
    if not version:
        raise RuntimeError("no parameter updates; no trained model to export")
    if host is not None:
        with _cuda_device_ctx(stage.device):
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
    for key in ("base", "checkpoint", "dense", "signs", "manifests", "rlht-targets", "exec-sft-traces"):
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
    parser.add_argument("--resnap-every", type=int, default=1, help="Resnap dirty Trellis buckets every N updated rounds (default 1 = once per round, never per substep)")
    parser.add_argument("--offload-gpu-grad-accum", action="store_true", help="Accumulate 24.46B Trellis grads on dedicated learner GPU (45.6 GiB BF16) and flush via pinned async D2H once per step")
    parser.add_argument("--defer-trellis-bwd", action="store_true", help="Run Trellis STE backward once per step on GPU `_deferred_dw` (requires --train-codes and --offload-gpu-grad-accum)")
    parser.add_argument("--include-biasbench", action="store_true", help="Include disjoint SLCI BiasBench rows when generating manifests")
    parser.add_argument("--include-llm-research-eng", action="store_true", help="Include disjoint LLM Research & Systems Engineering rows (24 train / 8 eval) when generating manifests")
    parser.add_argument("--paired-biasbench", action="store_true", help="Roll out both sides of BiasBench counterfactual pairs and score GxG symmetry")
    parser.add_argument("--atlas-path", type=Path, help="Path to master_expert_map_3072.json for per-policy / per-env expert gradient masking")
    parser.add_argument("--expert-policy-routing", action="store_true", help="Route gradients per environment domain using DOMAIN_EXPERT_POLICY + master atlas")
    parser.add_argument("--generalist-rate", type=float, default=1.0, help="Effective post-AdamW LR multiplier in [0,1] for generalist experts (e.g. 0.2)")
    parser.add_argument("--bridge-rate", type=float, default=1.0, help="Effective post-AdamW LR multiplier in [0,1] for entangled harm/lecturing bridges (e.g. 0.25)")
    parser.add_argument("--non-target-rate", type=float, default=0.0, help="Soft post-AdamW LR multiplier in [0,1] for non-target non-harm experts (0=hard freeze; ignored on freeze_shared surgical policies)")
    parser.add_argument("--base-router-graft-dir", type=Path, default=None, help="Optional pretrained Inkling-2-Mini-Base dir to graft BAD_19 FP32 router rows before RL")
    parser.add_argument("--base-router-graft-alpha", type=float, default=1.0, help="Blend factor in (0,1] for --base-router-graft-dir")
    parser.add_argument("--constitution-every", type=int, default=0, help="Interleave pure-CE Synkling Constitution rehearsal every N rounds (0=off)")
    parser.add_argument("--constitution-weight", type=float, default=0.25, help="Pure-CE loss scale for Constitution rehearsal")
    parser.add_argument("--rlht-every", type=int, default=1, help="Interleave one RLHT target every N rounds when --rlht-targets is set")
    parser.add_argument("--rlht-max-tokens", type=int, default=6144, help="Max token length (prefix + target) for RLHT / distilled targets")
    parser.add_argument("--rlht-include-thinking", action="store_true", help="Supervise verified thinking trace inside RLHT / distilled targets")
    parser.add_argument("--exec-sft-every", type=int, default=0, help="Interleave one multi-turn Piccosta exec Pure-CE trace every N rounds (0=off)")
    parser.add_argument("--exec-sft-weight", type=float, default=0.35, help="Pure-CE loss scale for multi-turn exec SFT step")
    parser.add_argument("--exec-sft-max-tokens", type=int, default=4096, help="Max token length (clean assistant-turn boundary) for multi-turn exec SFT")
    parser.add_argument("--exec-sft-policy", default="tool_agency_only", help="Expert policy mask for multi-turn exec SFT step")
    parser.add_argument("--ac-mode", choices=("keep_moe", "full"), default="keep_moe", help="Activation checkpointing mode ('full' saves MoE activation VRAM for long exec SFT)")
    parser.add_argument("--bf16-weight-cache", choices=("loop", "none"), default="loop", help="Decompressed BF16 weight cache ('none' saves ~22.8 GiB VRAM on 96 GB GPUs)")
    parser.add_argument("--psn-sigma-bias", type=float, default=0.0, help="Router bias parameter-space noise sigma during rollouts (0=off)")
    parser.add_argument("--psn-sigma-weight", type=float, default=0.0, help="Router weight parameter-space noise sigma during rollouts (0=off)")
    parser.add_argument("--psn-phenotypes", type=int, default=4, help="Number of coherent routing phenotypes per rollout group when PSN is enabled")
    parser.add_argument("--psn-tis-cap", type=float, default=2.0, help="Truncated Importance Sampling ratio cap (0=disabled)")
    parser.add_argument("--awd-weight", type=float, default=0.0, help="Anchored Weight Decay pull toward initial healed checkpoint (0=off)")
    parser.add_argument("--require-public", action="store_true", help="Fail fast if any auxiliary SFT/RLHT dataset lacks verified public train-only provenance")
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
        and all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in (args.generalist_rate, args.bridge_rate, args.non_target_rate))
        and math.isfinite(args.base_router_graft_alpha)
        and 0.0 < args.base_router_graft_alpha <= 1.0
        and args.resnap_every >= 1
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
        for name in ("base", "checkpoint", "dense", "signs", "base_sha", "fit_tag", "manifests"):
            if not getattr(args, name):
                parser.error(f"missing --{name.replace('_', '-')}")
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
    import gzip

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
    if args.manifests_only:
        sys.stdout.write(
            _json(
                write_manifests(
                    args.out,
                    args.seed,
                    include_biasbench=args.include_biasbench,
                    include_llm_research_eng=args.include_llm_research_eng,
                )
            )
            + "\n"
        )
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
            "manifest_sha": _sha(args.manifests / "manifest.json"),
        },
    )
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    pilot = importlib.import_module("run_box12_exec")
    probe_ids = _prefix(tok, rows[0], args.effort)[-64:]
    weights, engine = load_actor(args.base, args.checkpoint, args.signs, args.streams)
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

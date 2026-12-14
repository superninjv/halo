#!/usr/bin/env python3
"""One-GPU Box-12 SDPG. Set PYTHONPATH to Halo, posttrain, posttrain/trellis and sglang-trellis.

The actor owns packed inference weights. The learner owns the trainable native tensors.
No generated code runs. Each output directory represents one fresh run, never a resume.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _extra in (_REPO_ROOT, _REPO_ROOT / "posttrain", _REPO_ROOT / "posttrain" / "trellis", _SCRIPT_DIR):
    _s = str(_extra)
    if _s not in sys.path:
        sys.path.insert(0, _s)
from halo.env import env_str as _env_str  # noqa: E402

_SGLANG_TRELLIS_DIR = _env_str("SGLANG_TRELLIS_DIR")
if _SGLANG_TRELLIS_DIR:
    _st = str(Path(_SGLANG_TRELLIS_DIR).expanduser().resolve())
    if _st not in sys.path:
        sys.path.insert(0, _st)
if os.environ.get("SYNRL_TASKS_DIR"):
    _td = Path(os.environ["SYNRL_TASKS_DIR"]).expanduser().resolve()
    for _cand in (_td / "envs", _td.parent / "envs"):
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
            break

import torch  # noqa: E402
from heal.distill import capped_log_probs, distillation_loss  # noqa: E402
from heal.standalone_model import PackedBatchMeta, StandaloneInklingStage  # noqa: E402
from heal.turboquant_kv import TurboQuantKVConfig  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from halo.trainers.grpo.objective.advantages import group_relative_advantages  # noqa: E402

# Packed-token and optimizer settings from the 1-G4 Box-12 pilot.
PACK = 4096
CHUNK = 512
WARMUP = 3
CLIP_LOW, CLIP_HIGH = 0.20, 0.28


def packed_forward(stage, prefix, completions):
    """Return only states predicting sampled tokens; each document starts at position 0."""
    ids, positions, predictors = [], [], []
    for completion in completions:
        start = len(ids) + len(prefix) - 1
        ids.extend(prefix)
        ids.extend(completion)
        positions.extend(range(len(prefix) + len(completion)))
        predictors.extend(range(start, start + len(completion)))
    device = stage.unembed_weight.device
    tokens = torch.tensor(ids, device=device)
    pos = torch.tensor(positions, dtype=torch.int32, device=device)
    batch = PackedBatchMeta.from_batch(pos, None, stage.config, device, use_kv_quant=True)
    if list(batch.doc_lens) != [len(prefix) + len(s) for s in completions]:
        raise ValueError("packed document boundaries changed")
    hidden, _ = stage.forward_full_pp1(tokens.unsqueeze(0), batch)
    # The native stage returns [tokens, width], not the usual batched transformer output.
    if hidden.ndim == 3:
        hidden = hidden.squeeze(0)
    if hidden.shape != (len(ids), stage.unembed_weight.shape[1]):
        raise ValueError(f"unexpected packed hidden shape: {tuple(hidden.shape)}")
    return hidden.index_select(0, torch.tensor(predictors, device=device))


def chunks_for(prefix_size, completions):
    start = used = 0
    for i, seq in enumerate(completions):
        size = prefix_size + len(seq)
        if not seq or size > PACK:
            raise ValueError(f"invalid trajectory: {len(seq)} sampled, {size} total")
        if used + size > PACK:
            yield slice(start, i)
            start, used = i, 0
        used += size
    yield slice(start, len(completions))


def backward_group(stage, prefix, privileged, seqs, old, scores, beta, forward=packed_forward):
    """Compute the two gradients at the frozen head, then backprop once per packed student batch."""
    head = stage.unembed_weight
    cap = float(stage.config.final_logit_cap)
    assert not head.requires_grad and len(seqs) == len(old) == len(scores) > 1
    assert all(len(s) == len(x) for s, x in zip(seqs, old, strict=True))
    rewards = torch.tensor(scores, dtype=torch.float32)
    adv = group_relative_advantages(rewards, len(scores), "group").tolist()
    total = sum(map(len, seqs))
    failed = sum(len(s) for s, score in zip(seqs, scores, strict=True) if not score)
    if not any(adv) and not (beta and failed):
        return None
    stats = Counter()
    deviations = []
    for sl in chunks_for(max(len(prefix), len(privileged)), seqs):
        samples = seqs[sl]
        failures = [s for s, ok in zip(samples, scores[sl], strict=True) if not ok]
        if beta and failures:
            with torch.no_grad():
                teacher = forward(stage, privileged, failures)
            assert not teacher.requires_grad
        student = forward(stage, prefix, samples)
        leaf = student.detach().requires_grad_(True)
        device = leaf.device
        labels = torch.tensor([t for s in samples for t in s], device=device)
        behavior = torch.tensor([p for row in old[sl] for p in row], device=device, dtype=torch.float32)
        lens = torch.tensor(list(map(len, samples)))
        advantages = torch.repeat_interleave(torch.tensor(adv[sl]), lens).to(device)
        for offset in range(0, len(labels), CHUNK):
            part = slice(offset, offset + CHUNK)
            lp = capped_log_probs(leaf[part], head, cap).gather(1, labels[part, None]).squeeze(1)
            diff = lp - behavior[part]
            deviations.append(diff.detach())
            ratio = diff.clamp(-10, 10).exp()
            clipped = ratio.clamp(1 - CLIP_LOW, 1 + CLIP_HIGH)
            loss = -torch.minimum(ratio * advantages[part], clipped * advantages[part]).sum() / total
            loss.backward()
            stats["rl_loss"] += loss.item()
        if beta and failures:
            mask = torch.repeat_interleave(rewards[sl] == 0, lens).to(device)
            target = {"kind": "live", "hidden": teacher, "head": head}
            kl = distillation_loss(
                leaf[mask],
                head,
                torch.ones(len(teacher), device=device),
                target,
                cap,
                failed,
                chunk=CHUNK,
                reverse_kl_weight=1.0,
            )
            (beta * kl).backward()
            stats["reverse_kl"] += kl.item()
            stats["target_tokens"] += len(teacher)
            del teacher, target, kl
        student.backward(leaf.grad)
        stats["microbatches"] += 1
    diffs = torch.cat(deviations).float().cpu()
    if not torch.isfinite(diffs).all():
        raise FloatingPointError("invalid actor or learner log probabilities")
    return dict(
        stats,
        rl=any(adv),
        tokens=total,
        mean_abs_lp_diff=diffs.abs().mean().item(),
        p99_abs_lp_diff=diffs.abs().quantile(0.99).item(),
        ratio_mean=diffs.clamp(-10, 10).exp().mean().item(),
        outside_clip=((diffs < math.log(1 - CLIP_LOW)) | (diffs > math.log(1 + CLIP_HIGH))).float().mean().item(),
    )


@torch.no_grad()
def sync_stage_to_sglang_trellis(stage, w, *, verify_complete: bool = False):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    synced_ids = set()
    hf_map = stage._hf_param_map()
    param_dict = dict(stage.named_parameters())
    # 1. Trellis LUT tables
    if stage.table_bank is not None:
        for b in stage.table_bank.bits_tuple:
            p = stage.table_bank.get(int(b))
            dst = w.tables_f16[int(b)]
            dst.copy_(p.detach().to(device=dst.device, dtype=torch.float16).reshape(-1), non_blocking=True)
            if p.requires_grad:
                synced_ids.add(id(p))
    # 2. Per-expert scales (byte offset 16 = FP32 col 4 of 24B _TrellisExpertMeta)
    for part in stage.iter_trellis_parts():
        metas_u8 = w.arena.view(f"exp.L{part.layer}.{part.part}.metas")
        scales_col = metas_u8.view(torch.float32).view(stage.config.experts, 6)[:, 4]
        for bkt in part.buckets.values():
            idx = bkt.global_experts.to(device=scales_col.device, dtype=torch.long)
            scales_col.index_copy_(0, idx, bkt.scale.detach().to(device=scales_col.device, dtype=torch.float32))
            if bkt.scale.requires_grad:
                synced_ids.add(id(bkt.scale))
    # 3. Raw parameters in _hf_param_map
    for local_name, hf_name in hf_map.items():
        p = param_dict.get(local_name)
        if p is not None and p.requires_grad:
            dst = w.arena.view(f"raw.{hf_name}")
            dst.copy_(p.detach().to(device=dst.device, dtype=dst.dtype).reshape_as(dst), non_blocking=True)
            synced_ids.add(id(p))
    # 4. Cross-pass loop queries (raw + pre-stacked cross_pass_4.{0..11} used by NativeBox12Engine!)
    n_loop = stage.config.loop_end - stage.config.loop_start
    if stage.cross_pass_queries is not None and stage.cross_pass_queries.requires_grad:
        dst_cpq = w.arena.view("raw.middle_cycle_cross_pass_queries")
        dst_cpq.copy_(
            stage.cross_pass_queries.detach().to(device=dst_cpq.device, dtype=dst_cpq.dtype).reshape_as(dst_cpq),
            non_blocking=True,
        )
        synced_ids.add(id(stage.cross_pass_queries))
    if stage.cross_pass_kv_queries is not None and stage.cross_pass_kv_queries.requires_grad:
        dst_cpkv = w.arena.view("raw.middle_cycle_cross_pass_kv_queries")
        dst_cpkv.copy_(
            stage.cross_pass_kv_queries.detach().to(device=dst_cpkv.device, dtype=dst_cpkv.dtype).reshape_as(dst_cpkv),
            non_blocking=True,
        )
        synced_ids.add(id(stage.cross_pass_kv_queries))
    cpq = w.arena.view("raw.middle_cycle_cross_pass_queries").view(n_loop, 2, stage.config.hidden_size)
    cpkv = w.arena.view("raw.middle_cycle_cross_pass_kv_queries").view(n_loop, 2, stage.config.hidden_size)
    for ri in range(n_loop):
        q4 = w.arena.view(f"cross_pass_4.{ri}")
        q4[0].copy_(cpq[ri, 0], non_blocking=True)
        q4[1].copy_(cpkv[ri, 0], non_blocking=True)
        q4[2].copy_(cpkv[ri, 1], non_blocking=True)
        q4[3].copy_(cpq[ri, 1], non_blocking=True)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    if verify_complete:
        missed = [n for n, p in stage.named_parameters() if p.requires_grad and id(p) not in synced_ids]
        total_tr = sum(p.numel() for p in stage.parameters() if p.requires_grad)
        synced_tr = sum(p.numel() for p in stage.parameters() if p.requires_grad and id(p) in synced_ids)
        print(
            f"[sync audit] missed={missed} | synced={synced_tr:,}/{total_tr:,} params | sync={ms:.2f} ms", flush=True
        )
        assert not missed and synced_tr == total_tr, f"Incomplete weight sync! missed={missed}"
    return ms


def save_native(stage, path, metadata):
    # Save absolute values, not rounded weight differences. Frozen tensors come from the checksummed base.
    params = {name: p.detach().cpu().contiguous() for name, p in stage.named_parameters() if p.requires_grad}
    if not all(torch.isfinite(p).all() for p in params.values()):
        raise FloatingPointError("refusing nonfinite checkpoint")
    temp = path.with_suffix(".partial")
    save_file(params, str(temp), metadata=metadata)
    temp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(path, **event):
    line = json.dumps(event, allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    if path.name == "metrics.jsonl":
        print(line, flush=True)


def sample(engine, tok, case, seed, phase, version, args):
    from rlvr.exec_task import render  # noqa: PLC0415

    prompt = render(tok, case)
    prefix = tok.encode(prompt, add_special_tokens=False)
    eos = tok.convert_tokens_to_ids("<|content_model_end_sampling|>")
    # The native sampler records log_softmax before truncation and temperature scaling.
    seqs, old, stats = engine.generate_batch_sampled(
        prefix,
        num_streams=args.streams,
        max_new_tokens=args.max_new,
        temperature=1.0,
        top_p=1.0,
        seed=seed,
        eos_token_id=eos,
        kv_mode="tq",
        use_graph=True,
    )
    grades = [case.grade(tok.decode(s, skip_special_tokens=False)) if s[-1] == eos else "length" for s in seqs]
    scores = [int(g == "ok") for g in grades]
    receipt = {
        "phase": phase,
        "version": version,
        "case": case.case_id,
        "seed": seed,
        "passed": sum(scores),
        "grades": dict(Counter(grades)),
        "tokens": sum(map(len, seqs)),
        "seconds": stats["wall_s"],
    }
    emit(args.out / "rollouts.jsonl", **receipt, prompt=prompt, prefix=prefix, seqs=seqs, old=old, results=grades)
    emit(args.out / "metrics.jsonl", **receipt)
    return prefix, seqs, old, scores


def probe(engine, tokens):
    from sglang_trellis.kv_cache import Box12KVCache  # noqa: PLC0415

    cache = Box12KVCache(engine.cfg, max_seq_len=len(tokens) + 1, kv_mode="tq", device="cuda")
    return engine.forward_tokens(torch.tensor(tokens, dtype=torch.long), cache, return_all_logits=True).float().cpu()


def train(args, engine, weights, tok, cases, base_sha):

    kv_cfg = TurboQuantKVConfig(k_bits=4.0, v_bits=3.0, all_visits=False, prefix_keep=8, k_qjl_m=0, sign_seed=20261201)
    stage = StandaloneInklingStage(
        shipped_dir=args.base,
        stage_id=0,
        num_stages=1,
        is_teacher=False,
        device="cuda",
        fit_dir=args.checkpoint,
        table_dir=args.checkpoint,
        dense_file=args.dense,
        fit_tag=args.fit_tag,
        train_codes=False,
        train_scales=True,
        train_tables=True,
        train_controllers=True,
        train_sconv=True,
        train_queries=True,
        activation_checkpointing=True,
        ac_mode="keep_moe",
        bf16_weight_cache="loop",
        kv_quant_cfg=kv_cfg,
    )
    sync_stage_to_sglang_trellis(stage, weights, verify_complete=True)
    # Same five native parameter groups and base rates as the original Box-12 RL pilot.
    opt = torch.optim.AdamW(
        stage.build_param_groups(lr_scale=2e-6, lr_table=1e-5, lr_controllers=3e-6, lr_sconv=3e-6, lr_queries=5e-6)
    )
    base_lrs = [g["lr"] for g in opt.param_groups]
    version = 0
    from rlvr.exec_task import render  # noqa: PLC0415

    for i, case in enumerate(cases):
        prefix, seqs, old, scores = sample(engine, tok, case, args.seed + i, "train", version, args)
        privileged = tok.encode(render(tok, case, hint=True), add_special_tokens=False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        opt.zero_grad(set_to_none=True)
        stats = backward_group(stage, prefix, privileged, seqs, old, scores, args.beta)
        if stats is None:
            emit(args.out / "metrics.jsonl", phase="skip", case=case.case_id, version=version)
            continue
        norm = torch.nn.utils.clip_grad_norm_(stage.parameters(), 1.0, error_if_nonfinite=True).item()
        if not norm:
            raise ValueError("zero gradient")
        for group, lr in zip(opt.param_groups, base_lrs, strict=True):
            group["lr"] = lr * min(1.0, (version + 1) / WARMUP)
        opt.step()
        stage.clear_step_weight_cache()
        version += 1
        sync_ms = sync_stage_to_sglang_trellis(stage, weights)
        elapsed = time.monotonic() - start
        sha = save_native(
            stage, args.out / "learned.safetensors", {"base_sha256sums": base_sha, "updates": str(version)}
        )
        emit(
            args.out / "metrics.jsonl",
            phase="update",
            case=case.case_id,
            version=version,
            grad_norm=norm,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            train_s=elapsed,
            sync_ms=sync_ms,
            sha=sha,
            **stats,
        )
    if not version:
        raise RuntimeError("no updates; no learned checkpoint")
    stage.export_box12(args.out / "box12")
    return version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "checkpoint", "signs", "dense", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("fit-tag", "base-sha"):
        parser.add_argument("--" + key, required=True)
    for key in ("rounds", "eval-cases", "seed", "streams", "max-new"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument(
        "--workload", action="store_true", help="Train on setup plus repeated calls; evaluation stays fixed."
    )
    args = parser.parse_args()
    if not (
        math.isfinite(args.beta)
        and args.beta >= 0
        and args.streams > 1
        and min(args.rounds, args.eval_cases, args.max_new) > 0
    ):
        parser.error("invalid training configuration")
    base_sha = hashlib.sha256((args.checkpoint / "SHA256SUMS").read_bytes()).hexdigest()
    if base_sha != args.base_sha or args.dense.resolve().parent != args.checkpoint.resolve():
        raise ValueError("unexpected starting checkpoint")
    args.out.mkdir(parents=True, exist_ok=False)
    log = args.out / "metrics.jsonl"
    emit(
        log,
        phase="config",
        args={k: str(v) for k, v in vars(args).items()},
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    torch.manual_seed(args.seed)
    from rlvr.exec_task import make_case, render  # noqa: PLC0415
    from sglang_trellis.native_backend import NativeBox12Engine, load_box12_wave32_checkpoint  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    training = [make_case(i, evaluation=False, workload=args.workload) for i in range(args.rounds)]
    evaluation = [make_case(i, evaluation=True) for i in range(args.eval_cases)]
    for case in training + evaluation:
        prefix = render(tok, case)
        answer = render(tok, case, code=case.solution()).removeprefix(prefix)
        wrong = render(tok, case, code=case.solution((case.winner + 1) % len(case.keys))).removeprefix(prefix)
        if case.grade(answer) != "ok" or case.grade(wrong) == "ok":
            raise ValueError("template or grader incompatible")

    def load(folder):
        w = load_box12_wave32_checkpoint(
            str(args.base), str(folder), device="cuda", tq_signs_path=str(args.signs), verify_table_sha=True
        )
        return w, NativeBox12Engine(w, max_batch=max(8, args.streams))

    def evaluate(actor, phase, version):
        # Each distinct evaluation task is sampled with the same RNG seed pre/post.
        for i, case in enumerate(evaluation):
            sample(actor, tok, case, args.seed + args.rounds + i, phase, version, args)

    probe_ids = tok.encode(render(tok, training[0]), add_special_tokens=False)[-64:]
    weights, engine = load(args.checkpoint)
    before = probe(engine, probe_ids)
    evaluate(engine, "before", 0)
    version = train(args, engine, weights, tok, training, base_sha)
    trained = probe(engine, probe_ids)
    del engine, weights
    gc.collect()
    torch.cuda.empty_cache()
    folder = args.out / "box12"
    subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=folder, check=True)
    weights, engine = load(folder)
    reloaded = probe(engine, probe_ids)
    change = (before - trained).abs().max().item()
    drift = (reloaded - trained).abs().max().item()
    emit(
        log,
        phase="reload",
        version=version,
        base_max_diff=change,
        reload_max_diff=drift,
        export_sha=hashlib.sha256((folder / "SHA256SUMS").read_bytes()).hexdigest(),
    )
    if not change or drift != 0:
        raise ValueError("unchanged or non-reproducible model")
    evaluate(engine, "after", version)
    emit(log, phase="done", version=version)


if __name__ == "__main__":
    main()

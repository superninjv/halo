# SPDX-License-Identifier: FSL-1.1-ALv2
"""End-to-end per-layer-part KL sensitivity measurement and whole-bit water-filling allocator.

Run on the target card (resident BF16, ~8 minutes for all 48 expert parts over 64K tokens):
  python -m cut.sensitivity measure --ids FILE --out sensitivity.json [--tokens 65536]
      [--probe-noise 0.14]

Then solve the exact discrete bit allocation offline on CPU (0.1 s):
  python -m cut.sensitivity allocate --sensitivity sensitivity.json --statistics STATS
      --target-expert-gb 8.75 --out bits_table.json [--least 1] [--most 5]

How it works:
  1. `measure`: holds the uncut resident BF16 model in VRAM, runs the calibration slice once
     to record baseline final states, then perturbs one (layer, part) at a time with zero-mean
     Gaussian noise scaled to `probe_noise * rms(expert_matrix)` (calibrated to ~3-bit trellis
     relative error, ~-17 dB -> sigma ~ 0.14), runs the fast BF16 forward pass (~8-10 s),
     computes exact forward KL against the baseline, and restores the original BF16 tensor
     from CPU. Output: true end-to-end `kl_per_unit_rel_mse` for every (layer, gate-up/down).
  2. `allocate`: combines each layer-part's measured end-to-end sensitivity with each expert's
     own curvature weight `scale_e^2 * tr(H_e)` from `Statistics`, and greedily assigns whole
     bits in `[least, most]` (each +1 bit dividing expected distortion by 4, weighted by byte
     cost: gate-up is 2x the bytes of down) to minimize total predicted KL within
     `target_expert_gb`. Outputs the exact JSON schema `cut/fit.py --bits-table` reads.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from cut import fast_bf16
from cut.score import groups_of, read_documents
from cut.statistics import Statistics
from cut.streamed import checkpoint_directory, load_model
from reference.config import read_text_config
from reference.model import softcap

# Default relative RMS perturbation matching ~3-bit trellis quantization (~17 dB SNR -> 10^(-17/20) = 0.141).
DEFAULT_PROBE_NOISE = 0.141
# Distortion drop per added bit of trellis coding (~6 dB/bit -> 4x MSE reduction).
DISTORTION_FACTOR_PER_BIT = 4.0


@torch.no_grad()
def eval_kl_against_baseline(
    model,
    base_finals: list[torch.Tensor],
    pert_finals: list[torch.Tensor],
    unembed_bf16: torch.Tensor,
) -> tuple[float, float]:
    """Return (mean_kl, top1_agree) across all positions of base vs perturbed final states."""
    cap = model.config.final_logit_cap
    a = torch.cat(base_finals, dim=0)
    b = torch.cat(pert_finals, dim=0)
    total = a.shape[0]
    kl_sum = 0.0
    agree = 0
    chunk = 512
    for start in range(0, total, chunk):
        la = softcap((a[start : start + chunk] @ unembed_bf16.T).float(), cap).double()
        lb = softcap((b[start : start + chunk] @ unembed_bf16.T).float(), cap).double()
        pa = torch.log_softmax(la, dim=-1)
        pb = torch.log_softmax(lb, dim=-1)
        kl_sum += float((pa.exp() * (pa - pb)).sum().item())
        agree += int((pa.argmax(-1) == pb.argmax(-1)).sum().item())
    return kl_sum / total, agree / total


def select_probe_docs(ids_paths: list[Path], max_tokens: int) -> list[list[int]]:
    """Take balanced prefixes across one or more ids files up to max_tokens total."""
    docs, total = [], 0
    budget_each = max(512, max_tokens // max(1, len(ids_paths)))
    for ids_path in ids_paths:
        raw = read_documents(ids_path)
        per_doc = max(256, budget_each // max(1, len(raw)))
        file_total = 0
        for doc in raw:
            piece = doc[:-1][:per_doc]
            if (file_total + len(piece) > budget_each and file_total > 0) or (total + len(piece) > max_tokens and docs):
                break
            docs.append(piece)
            file_total += len(piece)
            total += len(piece)
    return docs


@torch.no_grad()
def cmd_measure(args) -> None:
    directory = checkpoint_directory()
    config = read_text_config(directory)
    docs = select_probe_docs(args.ids, args.tokens)
    groups = groups_of(docs, len(docs), args.positions_at_once)
    total_tokens = sum(len(d) for d in docs)
    print(f"Sensitivity probe: {len(docs)} docs from {len(args.ids)} file(s), {total_tokens} tokens in {len(groups)} groups", flush=True)

    model = load_model(directory, resident=True)
    unembed_bf16 = model.host_unembedding.to(model.device, dtype=torch.bfloat16)
    kcfg = fast_bf16.KernelConfig()

    def run_all() -> list[torch.Tensor]:
        out = []
        for group in groups:
            out.extend(fast_bf16.final_states(model, group, kcfg=kcfg, return_bf16=True))
        return out

    t0 = time.perf_counter()
    base_finals = run_all()
    torch.cuda.synchronize()
    print(f"Baseline pass: {time.perf_counter() - t0:.2f} s ({total_tokens / (time.perf_counter() - t0):.0f} tok/s)", flush=True)

    results = {
        "tokens": total_tokens,
        "docs": len(docs),
        "probe_noise": args.probe_noise,
        "seed": args.seed,
        "parts": {},
        "expert_rms_sq": {},
    }
    gen = torch.Generator(device=model.device)
    started = time.perf_counter()

    for layer in range(config.num_layers):
        expert_layer = model.expert_layers[layer]
        for part, attr in (("gate-up", "gate_up"), ("down", "down")):
            tensor = getattr(expert_layer, attr)
            backup_cpu = tensor.cpu()
            # Record per-expert weight mean-square (scale_e^2) and perturb 16 experts at a time
            # so temporary fp32 noise never exceeds ~0.35 GB on top of the 52 GB resident model.
            key = f"layer{layer}.{part}"
            gen.manual_seed(args.seed + layer * 2 + (0 if part == "gate-up" else 1))
            rms_sq_chunks = []
            for s in range(0, tensor.shape[0], 16):
                sl = slice(s, min(s + 16, tensor.shape[0]))
                chunk_f = tensor[sl].float()
                chunk_rms_sq = chunk_f.square().mean(dim=(1, 2))
                rms_sq_chunks.append(chunk_rms_sq.cpu())
                noise = torch.randn(chunk_f.shape, generator=gen, device=tensor.device, dtype=torch.float32)
                chunk_f.addcmul_(noise, chunk_rms_sq.sqrt()[:, None, None], value=args.probe_noise)
                tensor[sl].copy_(chunk_f.to(torch.bfloat16))
                del chunk_f, chunk_rms_sq, noise
            results["expert_rms_sq"][key] = [float(x) for x in torch.cat(rms_sq_chunks).tolist()]

            t_p = time.perf_counter()
            pert_finals = run_all()
            kl, agree = eval_kl_against_baseline(model, base_finals, pert_finals, unembed_bf16)
            # Restore original exact BF16 weights before moving on.
            tensor.copy_(backup_cpu.to(tensor.device))
            del backup_cpu, pert_finals

            results["parts"][key] = {
                "kl": kl,
                "agree": agree,
                "kl_per_unit_rel_mse": kl / (args.probe_noise**2),
                "seconds": round(time.perf_counter() - t_p, 2),
            }
            print(
                f"{key:18s}  KL={kl:.6f}  agree={100 * agree:6.2f}%  "
                f"sens={kl / (args.probe_noise**2):.5f}  ({time.perf_counter() - started:.0f}s elapsed)",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.out}", flush=True)


def cmd_allocate(args) -> None:
    """Solve greedy discrete water-filling over all 6,144 expert matrices in [least, most].

    Accepts either real-stack leave-one-down JSON (`delta_kl_3_to_2` + `expert_delta_cost` +
    `db_2b`/`db_3b`) or Gaussian-probe JSON (`kl_per_unit_rel_mse` + `expert_rms_sq`).
    """
    sens_data = json.loads(args.sensitivity.read_text())
    stats = Statistics(args.statistics)
    config = stats.config
    num_layers = config.num_layers
    num_experts = config.experts
    # Parameter counts per single expert matrix.
    params_gu = 2 * config.expert_intermediate_size * config.hidden_size
    params_dn = config.hidden_size * config.expert_intermediate_size

    sample_entry = next(iter(sens_data["parts"].values()))
    is_real_stack = "delta_kl_3_to_2" in sample_entry

    # For each matrix i: predicted KL contribution at b bits is `score[i] * gamma[i]^(-b)`,
    # and +1 bit costs `params[i] / 8` bytes. Greedy marginal KL-drop per byte is exact for convex gamma^(-b).
    items = []  # (layer, part, expert, params, score, gamma)
    for layer in range(num_layers):
        tr_gu = tr_dn = None
        if not is_real_stack:
            packed_path = stats.directory / f"layer{layer:02d}.moments.safetensors"
            if packed_path.exists():
                from safetensors.torch import load_file

                data = load_file(packed_path)

                def triu_trace(packed_u: torch.Tensor, n: int) -> torch.Tensor:
                    k = torch.arange(n, dtype=torch.long)
                    diag_idx = k * (2 * n - k + 1) // 2
                    return packed_u[:, diag_idx].double().sum(-1)

                tr_gu = triu_trace(data["gate_up_triu"], config.hidden_size)
                tr_dn = triu_trace(data["down_triu"], config.expert_intermediate_size)
            else:
                cnt = stats.counts(layer)["weight_squared"].double()
                tr_gu = tr_dn = cnt

        for part, params, tr in (("gate-up", params_gu, tr_gu), ("down", params_dn, tr_dn)):
            key = f"layer{layer}.{part}"
            entry = sens_data["parts"][key]
            if is_real_stack:
                dkl = max(float(args.min_dkl), float(entry["delta_kl_3_to_2"]))
                if args.use_raw_only:
                    dkl = max(float(args.min_dkl), float(entry["delta_kl_raw"]))
                elif args.use_rep_only:
                    dkl = max(float(args.min_dkl), float(entry["delta_kl_rep"]))
                gamma = DISTORTION_FACTOR_PER_BIT
                if "db_3b" in entry and "db_2b" in entry and not args.fixed_gamma:
                    gamma = max(3.5, min(4.5, 10.0 ** ((entry["db_3b"] - entry["db_2b"]) / 10.0)))
                # At b=2 vs b=3: score * (gamma^-2 - gamma^-3) = dkl => score = dkl / (gamma^-2 - gamma^-3).
                layer_score = dkl / (gamma**-2 - gamma**-3)
                curv = torch.tensor(entry["expert_delta_cost"], dtype=torch.float64)
            else:
                gamma = DISTORTION_FACTOR_PER_BIT
                layer_score = float(entry["kl_per_unit_rel_mse"])
                rms_sq_map = sens_data.get("expert_rms_sq", {})
                curv = tr * torch.tensor(rms_sq_map[key], dtype=torch.float64) if key in rms_sq_map else tr

            floor_val = curv[curv > 0].min().item() if (curv > 0).any() else 1.0
            shares = torch.where(curv > 0, curv, torch.full_like(curv, floor_val))
            shares = shares / shares.sum()
            for e in range(num_experts):
                items.append((layer, part, e, params, layer_score * float(shares[e]), gamma))

    # Start every matrix at `least` bits, then greedily add +1 bit to the highest ΔKL / Δbytes.
    bits = [args.least] * len(items)
    # Account for 1 byte start_state per row (~0.0035 bpw) + optional row_scale (0.007 bpw).
    overhead_bytes = num_layers * num_experts * (2 * config.expert_intermediate_size + config.hidden_size) * (
        1 + (2 if args.row_scale else 0)
    )
    used_bytes = overhead_bytes + sum(item[3] * args.least / 8.0 for item in items)
    budget_bytes = args.target_expert_gb * 1e9
    if used_bytes > budget_bytes:
        raise SystemExit(f"minimum {args.least}-bit size ({used_bytes / 1e9:.3f} GB) exceeds target {args.target_expert_gb} GB")

    # Priority queue (max-heap via negated gain/byte) for O(N log N) exact greedy water-filling.
    import heapq

    heap = []
    for idx, (_, _, _, params, score, gamma) in enumerate(items):
        if bits[idx] < args.most:
            gain = score * (gamma ** -bits[idx]) * (1.0 - 1.0 / gamma)
            step_bytes = params / 8.0
            heapq.heappush(heap, (-(gain / step_bytes), idx))

    while heap:
        neg_ratio, idx = heapq.heappop(heap)
        step_bytes = items[idx][3] / 8.0
        if used_bytes + step_bytes > budget_bytes:
            continue
        bits[idx] += 1
        used_bytes += step_bytes
        if bits[idx] < args.most:
            score, gamma = items[idx][4], items[idx][5]
            gain = score * (gamma ** -bits[idx]) * (1.0 - 1.0 / gamma)
            heapq.heappush(heap, (-(gain / step_bytes), idx))

    pred_kl = sum(item[4] * (item[5] ** -b) for item, b in zip(items, bits))
    experts_table: dict[str, list[float]] = {}
    for layer in range(num_layers):
        experts_table[f"layer{layer}.gate-up"] = [0.0] * num_experts
        experts_table[f"layer{layer}.down"] = [0.0] * num_experts
    for (layer, part, e, _, _, _), b in zip(items, bits):
        experts_table[f"layer{layer}.{part}"][e] = float(b)

    mean_bpw = sum(item[3] * b for item, b in zip(items, bits)) / sum(item[3] for item in items)
    out_obj = {
        "target_expert_gb": args.target_expert_gb,
        "allocated_expert_gb": round(used_bytes / 1e9, 4),
        "mean_expert_bpw": round(mean_bpw, 4),
        "predicted_kl_sum": round(pred_kl, 6),
        "least": args.least,
        "most": args.most,
        "experts": experts_table,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=1) + "\n")

    print(
        f"Allocated {used_bytes / 1e9:.4f} GB experts (mean {mean_bpw:.3f} bpw, overhead {overhead_bytes / 1e9:.4f} GB, "
        f"pred_kl_sum={pred_kl:.5f}) -> {args.out}"
    )
    for layer in range(num_layers):
        gu = experts_table[f"layer{layer}.gate-up"]
        dn = experts_table[f"layer{layer}.down"]
        print(
            f"L{layer:02d}: gu mean={sum(gu)/len(gu):.2f} [{int(min(gu))},{int(max(gu))}]  "
            f"dn mean={sum(dn)/len(dn):.2f} [{int(min(dn))},{int(max(dn))}]"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("measure", help="measure 48-part end-to-end KL sensitivity on resident BF16 card")
    m.add_argument("--ids", type=Path, action="append", required=True, help="calibration ids file(s); may be repeated")
    m.add_argument("--out", type=Path, required=True, help="output sensitivity JSON")
    m.add_argument("--tokens", type=int, default=65_536, help="total probe tokens (default 65,536)")
    m.add_argument("--positions-at-once", type=int, default=fast_bf16.DEFAULT_BATCH_TOKENS)
    m.add_argument("--probe-noise", type=float, default=DEFAULT_PROBE_NOISE)
    m.add_argument("--seed", type=int, default=20261123)

    a = sub.add_parser("allocate", help="solve offline whole-bit allocation table from sensitivity + statistics")
    a.add_argument("--sensitivity", type=Path, required=True)
    a.add_argument("--statistics", required=True)
    a.add_argument("--target-expert-gb", type=float, required=True, help="byte budget for all 24 expert layers (e.g. 8.75)")
    a.add_argument("--out", type=Path, required=True, help="output bits-table JSON for cut/fit.py")
    a.add_argument("--least", type=int, default=1)
    a.add_argument("--most", type=int, default=5)
    a.add_argument("--row-scale", action="store_true", help="include 16-bit per-row scale overhead in byte budget")
    a.add_argument("--min-dkl", type=float, default=1e-5, help="floor on measured delta_kl_3_to_2")
    a.add_argument("--fixed-gamma", action="store_true", help="use fixed 4.0 distortion drop per bit instead of measured db_3b-db_2b")
    a.add_argument("--use-raw-only", action="store_true", help="allocate using passage delta_kl_raw only")
    a.add_argument("--use-rep-only", action="store_true", help="allocate using reply delta_kl_rep only")

    args = parser.parse_args()
    if args.cmd == "measure":
        cmd_measure(args)
    else:
        cmd_allocate(args)


if __name__ == "__main__":
    main()

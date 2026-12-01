# SPDX-License-Identifier: FSL-1.1-ALv2
"""Exact measured-distortion Rate-Distortion bank & 2-class integer knapsack assembler.

1. `measure`: computes exact H-weighted MSE D_e(b) for every expert e=0..127 of layers L0..L23
   from already-fitted uniform packs `fit-u2`, `fit-u3`, `fit-u4`, `fit-u5` on `eval1` (1.43M tok),
   saving `exact_rd_costs.safetensors` (`costs [24, 2, 128, 4]` fp64, `sizes [24, 2, 128]` fp64).
2. `assemble`: computes the exact lower-convex-hull marginal distortion drops per expert scaled by
   real-stack KL sensitivity (`delta_kl_raw / sum_e (D_e(2) - D_e(3))`), solves the globally optimal
   2-class integer knapsack (`gate-up` 2:1 byte ratio vs `down`) for any target expert GB, AND
   slices the chosen experts directly out of `fit-u2..u5` into `fit-NAME` in ~10 seconds (zero refitting!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from cut import trellis as trellis_code
from cut.fit import cost_of, decibels
from cut.statistics import Statistics
from cut.streamed import CHECKPOINT_FILE, TEXT_PREFIX, checkpoint_directory, _unpack_batch
from reference import expert_formats
from reference.config import read_text_config
from reference.model import ExpertLayer


@torch.no_grad()
def cmd_measure(args):
    device = torch.device("cuda")
    stats = Statistics(args.statistics)
    config = read_text_config(checkpoint_directory())
    ckpt = checkpoint_directory() / CHECKPOINT_FILE
    byte_table = expert_formats.nvfp4_byte_table(device)
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        all_keys = [k for k in f.keys() if ".mlp.experts." in k]

    bits_list = [2, 3, 4, 5]
    costs = torch.zeros((config.num_layers, 2, config.experts, len(bits_list)), dtype=torch.float64)
    sizes = torch.zeros((config.num_layers, 2, config.experts), dtype=torch.float64)
    started = time.time()

    for layer in range(config.num_layers):
        prefix = f"{TEXT_PREFIX}layers.{layer}.mlp.experts."
        with safe_open(ckpt, framework="pt", device="cpu") as f:
            packed = {k[len(prefix) :]: f.get_tensor(k).to(device) for k in all_keys if k.startswith(prefix)}
        helper = ExpertLayer(packed, byte_table)
        orig_gu = None
        for p_idx, (part, key) in enumerate((("gate-up", "w13"), ("down", "w2"))):
            w0 = helper.unpack(key, 0)
            orig = torch.empty((config.experts, *w0.shape), dtype=torch.float32, device=device)
            for s in range(0, config.experts, 16):
                e_end = min(s + 16, config.experts)
                orig[s:e_end] = _unpack_batch(helper, key, s, e_end)
            if part == "gate-up":
                moments = stats.gate_up_moments(layer, device)
                orig_gu = orig
            else:
                moments = stats.down_moments(layer, orig_gu)
                del orig_gu
                orig_gu = None
            for e in range(config.experts):
                sizes[layer, p_idx, e] = cost_of(orig[e], torch.zeros_like(orig[e]), moments[e]).item()
            db_str = []
            for bi, b in enumerate(bits_list):
                fit_name = f"layer{layer}.{part}.fit-{args.prefix}{b}"
                dec = orig.clone()
                trellis_code.decode_layer(fit_name, dec)
                for e in range(config.experts):
                    costs[layer, p_idx, e, bi] = cost_of(orig[e], dec[e], moments[e]).item()
                db_str.append(f"{b}b:{decibels(costs[layer, p_idx, :, bi].sum().item(), sizes[layer, p_idx].sum().item()):.2f}")
            print(f"L{layer:02d}.{part:7s}: {' '.join(db_str)} ({time.time() - started:.0f}s)", flush=True)
            if part == "down":
                del orig
            del moments
        del packed, helper
        torch.cuda.empty_cache()

    save_file({"costs": costs, "sizes": sizes}, args.out)
    print(f"Saved exact per-expert RD costs -> {args.out} ({time.time() - started:.1f}s)")


def _convex_hull_steps(d_vals: list[float], least: int, most: int) -> list[tuple[int, int, float]]:
    """Return list of strictly diminishing marginal gain steps (from_b, to_b, gain) on the
    lower convex hull of distortion values d_vals indexed at bits [2, 3, 4, 5]."""
    return _convex_hull_steps_allowed(d_vals, list(range(least, most + 1)))


def _convex_hull_steps_allowed(d_vals: list[float], allowed_bits: list[int]) -> list[tuple[int, int, float]]:
    """Lower convex hull jumps restricted strictly to sorted `allowed_bits`.
    When all intermediate bits between a hull jump (b0, b1) are allowed, expands into `span`
    equal 1-bit steps (exact for 2-class knapsack); otherwise emits an atomic multi-bit jump."""
    pts = [(b, d_vals[b - 2]) for b in allowed_bits]
    hull = [pts[0]]
    for p in pts[1:]:
        if p[1] >= hull[-1][1]:
            continue
        while len(hull) >= 2:
            b0, d0 = hull[-2]
            b1, d1 = hull[-1]
            b2, d2 = p
            if (d1 - d0) * (b2 - b1) >= (d2 - d1) * (b1 - b0):
                hull.pop()
            else:
                break
        hull.append(p)
    allowed_set = set(allowed_bits)
    steps = []
    for (b0, d0), (b1, d1) in zip(hull, hull[1:]):
        span = b1 - b0
        if all(b in allowed_set for b in range(b0, b1 + 1)):
            per_bit = (d0 - d1) / span
            for k in range(span):
                steps.append((b0 + k, b0 + k + 1, per_bit))
        else:
            steps.append((b0, b1, d0 - d1))
    return steps


def _scan_reuse_fits(
    specs: list[str],
    num_layers: int,
    num_experts: int,
    *,
    allow_mixed_bank: bool = False,
) -> tuple[torch.Tensor, dict[tuple[int, int, int, int], tuple[Path, str]]]:
    """Scan reuse fit sources (`DIR:TAG` or `TAG` in cache_directory), verifying table_sha256
    and bit-exact overlap across sources unless `allow_mixed_bank=True`."""
    default_dir = trellis_code.cache_directory()
    parsed: list[tuple[Path, str]] = []
    for item in specs:
        if ":" in item:
            d_str, tag = item.rsplit(":", 1)
            parsed.append((Path(d_str), tag))
        else:
            parsed.append((default_dir, item))

    allowed = torch.zeros((num_layers, 2, num_experts, 4), dtype=torch.bool)
    src_map: dict[tuple[int, int, int, int], tuple[Path, str]] = {}
    table_hashes: dict[int, set[str]] = {2: set(), 3: set(), 4: set(), 5: set()}

    for fit_dir, tag in parsed:
        for layer in range(num_layers):
            for p_idx, part in enumerate(("gate-up", "down")):
                for b in (2, 3, 4, 5):
                    fpath = fit_dir / f"layer{layer}.{part}.fit-{tag}.b{b}.safetensors"
                    if not fpath.exists():
                        continue
                    with safe_open(fpath, framework="pt", device="cpu") as sf:
                        meta = dict(sf.metadata() or {})
                        if meta.get("table_sha256"):
                            table_hashes[b].add(meta["table_sha256"])
                        exps = sf.get_tensor("experts").tolist()
                    for e in exps:
                        key = (layer, p_idx, int(e), b)
                        if not allowed[layer, p_idx, int(e), b - 2]:
                            allowed[layer, p_idx, int(e), b - 2] = True
                            src_map[key] = (fit_dir, tag)

    for b, hs in table_hashes.items():
        if len(hs) > 1:
            raise SystemExit(f"incompatible {b}-bit table_sha256 across --reuse-fits sources: {hs}")

    if not allow_mixed_bank and len(parsed) > 1:
        base_dir, base_tag = parsed[0]
        mismatches = 0
        for other_dir, other_tag in parsed[1:]:
            for layer in range(num_layers):
                for p_idx, part in enumerate(("gate-up", "down")):
                    for b in (2, 3, 4, 5):
                        p1 = base_dir / f"layer{layer}.{part}.fit-{base_tag}.b{b}.safetensors"
                        p2 = other_dir / f"layer{layer}.{part}.fit-{other_tag}.b{b}.safetensors"
                        if not (p1.exists() and p2.exists()):
                            continue
                        d1, d2 = load_file(p1), load_file(p2)
                        e1 = {int(e): i for i, e in enumerate(d1["experts"].tolist())}
                        e2 = {int(e): i for i, e in enumerate(d2["experts"].tolist())}
                        common = sorted(set(e1) & set(e2))
                        if not common:
                            continue
                        idx1 = torch.tensor([e1[e] for e in common], dtype=torch.long)
                        idx2 = torch.tensor([e2[e] for e in common], dtype=torch.long)
                        for k in d1:
                            if k != "experts" and not torch.equal(d1[k][idx1], d2[k][idx2]):
                                mismatches += len(common)
                                break
        if mismatches > 0:
            raise SystemExit(
                f"refusing to mix non-bit-identical --reuse-fits banks ({mismatches} overlapping experts differ); "
                f"pass --allow-mixed-bank only if explicitly intended"
            )

    if int((allowed.sum(dim=-1) == 0).sum().item()) > 0:
        raise SystemExit("--reuse-fits sources do not cover all 6,144 experts")
    return allowed, src_map


def cmd_assemble(args):
    data = load_file(args.costs)
    costs = data["costs"].double()  # [24, 2, 128, 4] for bits 2,3,4,5
    sens = json.loads(args.sensitivity.read_text())
    config = read_text_config(checkpoint_directory())
    num_layers, _, num_experts, _ = costs.shape
    rows_gu, cols_gu = 2 * config.expert_intermediate_size, config.hidden_size
    rows_dn, cols_dn = config.hidden_size, config.expert_intermediate_size
    gu_step_bytes = (rows_gu * cols_gu) / 8.0
    dn_step_bytes = (rows_dn * cols_dn) / 8.0
    assert abs(gu_step_bytes - 2.0 * dn_step_bytes) < 1e-6

    # Parse optional per-part sensitivity overrides/boosts (e.g. "layer6.gate-up:2.0,layer23.down:1.5")
    boosts: dict[str, float] = {}
    if getattr(args, "boost", ""):
        for item in args.boost.split(","):
            if ":" in item:
                k_s, v_s = item.split(":", 1)
                boosts[k_s.strip()] = float(v_s.strip())

    # Precompute raw slopes (delta_kl / tot_drop_3_to_2) per part so noisy/negative parts can
    # optionally be shrunk toward the pooled positive median slope (Sol 6.2 Section 1).
    raw_dkl: dict[str, float] = {}
    tot_drop_map: dict[str, float] = {}
    pos_slopes: list[float] = []
    for layer in range(num_layers):
        for p_idx, part in enumerate(("gate-up", "down")):
            key = f"layer{layer}.{part}"
            entry = sens["parts"][key]
            dkl_val = float(entry["delta_kl_raw"] if args.use_raw_only and "delta_kl_raw" in entry else entry["delta_kl_3_to_2"])
            tot_drop = float((costs[layer, p_idx, :, 0] - costs[layer, p_idx, :, 1]).clamp(min=0.0).sum().item())
            raw_dkl[key] = dkl_val
            tot_drop_map[key] = tot_drop
            if dkl_val > args.min_dkl and tot_drop > 0:
                pos_slopes.append(dkl_val / tot_drop)
    pos_slopes.sort()
    median_slope = pos_slopes[len(pos_slopes) // 2] if pos_slopes else 1e-12

    mse_to_kl_map: dict[str, float] = {}
    for layer in range(num_layers):
        for p_idx, part in enumerate(("gate-up", "down")):
            key = f"layer{layer}.{part}"
            tot_drop = max(tot_drop_map[key], 1e-30)
            dkl_val = raw_dkl[key]
            if args.shrink_negative and dkl_val <= args.min_dkl:
                # Shrink negative/noisy part slope toward pooled positive median slope.
                slope = args.shrink_weight * median_slope + (1.0 - args.shrink_weight) * (args.min_dkl / tot_drop)
            else:
                slope = max(args.min_dkl, dkl_val) / tot_drop
            if key in boosts:
                slope *= boosts[key]
            mse_to_kl_map[key] = slope

    least, most = args.least, args.most
    bw_weight = float(getattr(args, "bw_weight", 0.0))
    reuse_specs = list(getattr(args, "reuse_fits", []) or [])
    allowed_mask = None
    reuse_src_map: dict[tuple[int, int, int, int], tuple[Path, str]] | None = None
    if reuse_specs:
        allowed_mask, reuse_src_map = _scan_reuse_fits(
            reuse_specs,
            num_layers,
            num_experts,
            allow_mixed_bank=bool(getattr(args, "allow_mixed_bank", False)),
        )

    # Exact stored overhead per expert: start_state (1 B/row), matching cut/components.py.
    overhead_bytes = num_layers * num_experts * (rows_gu + rows_dn)
    bits = torch.full((num_layers, 2, num_experts), least, dtype=torch.int64)
    used_bytes = overhead_bytes

    steps_by_unit: dict[int, list[tuple[float, int, int, int, int]]] = {}
    for layer in range(num_layers):
        visits = config.loop_passes if config.is_loop_layer(layer) else 1
        bw_divisor = 1.0 + bw_weight * (visits - 1.0)
        for p_idx, part in enumerate(("gate-up", "down")):
            key = f"layer{layer}.{part}"
            mse_to_kl = mse_to_kl_map[key]
            s_mult = 2 if p_idx == 0 else 1
            step_bytes = gu_step_bytes if p_idx == 0 else dn_step_bytes

            for e in range(num_experts):
                if allowed_mask is not None:
                    ab = [b for b in range(least, most + 1) if bool(allowed_mask[layer, p_idx, e, b - 2])]
                    if not ab:
                        ab = [b for b in range(2, 6) if bool(allowed_mask[layer, p_idx, e, b - 2])]
                else:
                    ab = list(range(least, most + 1))
                bits[layer, p_idx, e] = ab[0]
                used_bytes += step_bytes * ab[0]
                if len(ab) <= 1:
                    continue
                d_vals = costs[layer, p_idx, e].tolist()
                for b0, b1, gain_mse in _convex_hull_steps_allowed(d_vals, ab):
                    span = b1 - b0
                    u = s_mult * span
                    steps_by_unit.setdefault(u, []).append((gain_mse * mse_to_kl / bw_divisor, layer, p_idx, e, span))

    budget_bytes = args.target_expert_gb * 1e9
    rem_units = int((budget_bytes - used_bytes) // dn_step_bytes)
    assert rem_units >= 0, f"minimum size ({used_bytes/1e9:.3f} GB) exceeds budget {args.target_expert_gb} GB"

    for lst in steps_by_unit.values():
        lst.sort(key=lambda x: x[0], reverse=True)

    extra_units = [u for u in steps_by_unit if u > 2]
    u1_steps = steps_by_unit.get(1, [])
    u2_steps = steps_by_unit.get(2, [])
    if not extra_units:
        pref_u2 = [0.0] * (len(u2_steps) + 1)
        for i, item in enumerate(u2_steps):
            pref_u2[i + 1] = pref_u2[i] + item[0]
        pref_u1 = [0.0] * (len(u1_steps) + 1)
        for i, item in enumerate(u1_steps):
            pref_u1[i + 1] = pref_u1[i] + item[0]

        best_gain, best_k2, best_k1 = -1.0, 0, 0
        for k2 in range(min(len(u2_steps), rem_units // 2) + 1):
            k1 = min(len(u1_steps), rem_units - 2 * k2)
            tot = pref_u2[k2] + pref_u1[k1]
            if tot > best_gain:
                best_gain, best_k2, best_k1 = tot, k2, k1

        for _, l, pi, e, db in u2_steps[:best_k2]:
            bits[l, pi, e] += db
        for _, l, pi, e, db in u1_steps[:best_k1]:
            bits[l, pi, e] += db
        used_bytes += (2 * best_k2 + best_k1) * dn_step_bytes
    else:
        all_items = [(item[0] / u, u, item) for u, lst in steps_by_unit.items() for item in lst]
        all_items.sort(key=lambda x: x[0], reverse=True)
        left = rem_units
        for _, u, (_, l, pi, e, db) in all_items:
            if u <= left:
                bits[l, pi, e] += db
                left -= u
                used_bytes += u * dn_step_bytes

    # Save bits table JSON AND slice directly out of fit-{prefix}2..5 (or --reuse-fits) — ZERO refitting!
    experts_table = {}
    pred_kl = 0.0
    active_expert_bytes = 0.0
    for layer in range(num_layers):
        visits = config.loop_passes if config.is_loop_layer(layer) else 1
        for p_idx, part in enumerate(("gate-up", "down")):
            key = f"layer{layer}.{part}"
            experts_table[key] = bits[layer, p_idx].tolist()
            m2k = mse_to_kl_map[key]
            step_bytes = gu_step_bytes if p_idx == 0 else dn_step_bytes
            row_ovh = rows_gu if p_idx == 0 else rows_dn
            part_bytes = num_experts * row_ovh + float(bits[layer, p_idx].sum().item()) * step_bytes
            active_expert_bytes += part_bytes * visits * (config.experts_per_token / num_experts)
            for e in range(num_experts):
                pred_kl += float(costs[layer, p_idx, e, int(bits[layer, p_idx, e]) - 2].item()) * m2k

    if args.out_json:
        obj = {
            "target_expert_gb": args.target_expert_gb,
            "allocated_expert_gb": round(used_bytes / 1e9, 4),
            "active_expert_gb_tok": round(active_expert_bytes / 1e9, 4),
            "bw_weight": bw_weight,
            "predicted_kl_sum": round(pred_kl, 6),
            "least": least,
            "most": most,
            "experts": experts_table,
        }
        if reuse_specs:
            obj["reuse_fits"] = reuse_specs
        args.out_json.write_text(json.dumps(obj, indent=1) + "\n")

    # Assemble packed files by slicing fit-{prefix}{b} or --reuse-fits — ZERO refitting (~10s total)!
    if args.name:
        out_dir = getattr(args, "out_dir", None) or trellis_code.cache_directory()
        out_dir.mkdir(parents=True, exist_ok=True)
        cache = trellis_code.cache_directory()
        started = time.time()
        total_stored = 0
        for layer in range(num_layers):
            for p_idx, part in enumerate(("gate-up", "down")):
                dst_stem = f"layer{layer}.{part}.fit-{args.name}"
                for old_p in out_dir.glob(f"{dst_stem}.b*.safetensors"):
                    old_p.unlink()
                b_vec = bits[layer, p_idx]
                for b in sorted(set(b_vec.tolist())):
                    chosen = [int(e) for e in torch.where(b_vec == b)[0].tolist()]
                    if reuse_src_map is not None:
                        meta = None
                        loaded_srcs = {}
                        for e in chosen:
                            src_key = reuse_src_map[(layer, p_idx, e, b)]
                            if src_key not in loaded_srcs:
                                sdir, stag = src_key
                                spath = sdir / f"layer{layer}.{part}.fit-{stag}.b{b}.safetensors"
                                with safe_open(spath, framework="pt", device="cpu") as sf:
                                    m = dict(sf.metadata() or {})
                                if meta is None:
                                    meta = m
                                sd = load_file(spath)
                                pos_of = {int(eid): i for i, eid in enumerate(sd["experts"].tolist())}
                                loaded_srcs[src_key] = (sd, pos_of)
                        sample_sd = next(iter(loaded_srcs.values()))[0]
                        out_tensors = {}
                        for tk in sample_sd:
                            pieces = []
                            for e in chosen:
                                sd, pos_of = loaded_srcs[reuse_src_map[(layer, p_idx, e, b)]]
                                pieces.append(sd[tk][pos_of[e] : pos_of[e] + 1])
                            out_tensors[tk] = torch.cat(pieces, dim=0).contiguous()
                    else:
                        src_path = cache / f"layer{layer}.{part}.fit-{args.prefix}{b}.b{b}.safetensors"
                        with safe_open(src_path, framework="pt", device="cpu") as sf:
                            meta = dict(sf.metadata() or {})
                        src = load_file(src_path)
                        src_exp = src["experts"].tolist()
                        pos_of = {e_id: i for i, e_id in enumerate(src_exp)}
                        idx = torch.tensor([pos_of[int(e)] for e in chosen], dtype=torch.long)
                        out_tensors = {k: v[idx].contiguous() for k, v in src.items()}
                    dst_path = out_dir / f"{dst_stem}.b{b}.safetensors"
                    partial = dst_path.with_suffix(".partial")
                    save_file(out_tensors, partial, metadata=meta)
                    partial.rename(dst_path)
                    total_stored += dst_path.stat().st_size
        flat_gu = bits[:, 0].reshape(-1)
        flat_dn = bits[:, 1].reshape(-1)
        gu_hist = " ".join(f"{b}b:{int((flat_gu == b).sum())}" for b in range(least, most + 1))
        dn_hist = " ".join(f"{b}b:{int((flat_dn == b).sum())}" for b in range(least, most + 1))
        print(
            f"Assembled fit-{args.name}: {total_stored / 1e9:.4f} GB experts, "
            f"active={active_expert_bytes / 1e9:.4f} GB/tok (bw_w={bw_weight}, pred_kl={pred_kl:.5f}) in {time.time() - started:.1f}s\n"
            f"  gate-up: {gu_hist} (mean {flat_gu.float().mean():.3f})\n"
            f"  down   : {dn_hist} (mean {flat_dn.float().mean():.3f})",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--statistics", required=True)
    m.add_argument("--prefix", default="u", help="uniform fit prefix (fit-{prefix}2..5)")
    m.add_argument("--out", type=Path, required=True)

    a = sub.add_parser("assemble")
    a.add_argument("--costs", type=Path, required=True)
    a.add_argument("--sensitivity", type=Path, required=True)
    a.add_argument("--kkt", type=Path, default=None)
    a.add_argument("--prefix", default="u")
    a.add_argument("--target-expert-gb", type=float, required=True)
    a.add_argument("--least", type=int, default=2)
    a.add_argument("--most", type=int, default=5)
    a.add_argument("--min-dkl", type=float, default=1e-4)
    a.add_argument("--use-raw-only", action="store_true")
    a.add_argument("--shrink-negative", action="store_true", help="shrink negative/noisy delta_kl parts toward pooled positive median slope")
    a.add_argument("--shrink-weight", type=float, default=0.5, help="shrinkage weight toward median slope for noisy parts")
    a.add_argument("--boost", default="", help='optional per-part sensitivity multipliers, e.g. "layer6.gate-up:2.5,layer23.down:1.5"')
    a.add_argument("--bw-weight", type=float, default=0.0, help="active-bandwidth loop penalty weight (0.0=static VRAM, 1.0=exact 3x loop read weight)")
    a.add_argument("--reuse-fits", nargs="*", default=[], help="restrict experts strictly to bit-widths present in DIR:TAG (or TAG in cache) packs")
    a.add_argument("--allow-mixed-bank", action="store_true", help="with --reuse-fits: allow mixing non-bit-identical fit banks")
    a.add_argument("--out-dir", type=Path, default=None, help="output directory for assembled fit files (default: cache directory)")
    a.add_argument("--out-json", type=Path, default=None)
    a.add_argument("--name", default="", help="assemble fit-NAME directly from fit-{prefix}2..5 or --reuse-fits")

    args = parser.parse_args()
    if args.cmd == "measure":
        cmd_measure(args)
    else:
        cmd_assemble(args)


if __name__ == "__main__":
    main()

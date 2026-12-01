# SPDX-License-Identifier: FSL-1.1-ALv2
"""Zero-byte post-GPTQ optimal scale refinement for existing trellis expert fits (whole or 32-row-split).

For every quantized expert (or 32-row tile) Q stored in `layerL.PART.fit-SRC.bB.safetensors`,
computes the exact closed-form H-weighted optimal scalar multiplier:
    a* = <W, Q>_H / <Q, Q>_H
and folds `a*` directly into the EXISTING `scale` tensor — zero extra bytes, zero runtime overhead,
and zero recoding of path/choice planes. Saves the updated files under `fit-DST`.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from cut import trellis as trellis_code
from cut.fit import cost_of, decibels, optimal_h_scale_factor
from cut.statistics import Statistics
from cut.streamed import CHECKPOINT_FILE, TEXT_PREFIX, checkpoint_directory
from cut.streamed import _unpack_batch
from reference import expert_formats
from reference.config import read_text_config
from reference.model import ExpertLayer


@torch.no_grad()
def refine_fit_scales(
    src_name: str,
    dst_name: str,
    stats_name: str,
    layers: range,
    parts: tuple[str, ...] = ("gate-up", "down"),
    clamp_lo: float = 0.85,
    clamp_hi: float = 1.15,
) -> dict:
    device = torch.device("cuda")
    stats = Statistics(stats_name)
    ckpt_path = checkpoint_directory() / CHECKPOINT_FILE
    config = read_text_config(checkpoint_directory())
    byte_table = expert_formats.nvfp4_byte_table(device)
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        all_keys = [k for k in f.keys() if ".mlp.experts." in k]

    started = time.time()
    tot_before = tot_after = tot_size = 0.0
    a_vals = []

    for layer in layers:
        prefix = f"{TEXT_PREFIX}layers.{layer}.mlp.experts."
        with safe_open(ckpt_path, framework="pt", device="cpu") as f:
            packed = {k[len(prefix) :]: f.get_tensor(k).to(device) for k in all_keys if k.startswith(prefix)}
        helper = ExpertLayer(packed, byte_table)
        num_experts = config.experts

        for part in parts:
            src_stem = f"layer{layer}.{part}.fit-{src_name}"
            dst_stem = f"layer{layer}.{part}.fit-{dst_name}"
            for old_p in trellis_code.packed_files(dst_stem):
                old_p.unlink()

            key = "w13" if part == "gate-up" else "w2"
            # Unpack original weights in stored checkpoint interleaved order (matching trellis pack order!).
            w0 = helper.unpack(key, 0)
            orig = torch.empty((num_experts, *w0.shape), dtype=torch.float32, device=device)
            for s in range(0, num_experts, 16):
                e_end = min(s + 16, num_experts)
                orig[s:e_end] = _unpack_batch(helper, key, s, e_end)

            moments = stats.gate_up_moments(layer, device) if part == "gate-up" else stats.down_moments(layer, orig)
            decoded = orig.clone()
            trellis_code.decode_layer(src_stem, decoded)

            part_before = part_after = part_size = 0.0
            for e in range(num_experts):
                m_e = moments[e]
                part_size += cost_of(orig[e], torch.zeros_like(orig[e]), m_e).item()
                part_before += cost_of(orig[e], decoded[e], m_e).item()

            # Refine every packed bucket file (whole-expert OR 32-row-split!).
            for src_path in trellis_code.packed_files(src_stem):
                data = load_file(src_path)
                with safe_open(src_path, framework="pt", device="cpu") as sf:
                    meta = dict(sf.metadata() or {})
                scales = data["scale"].float().clone()
                if "tile_experts" in data:
                    t_exp = data["tile_experts"].tolist()
                    t_row = data["tile_row_starts"].tolist()
                    t_rows = data["start_state"].shape[1]
                    for idx, (e_id, r0) in enumerate(zip(t_exp, t_row)):
                        sl = slice(r0, r0 + t_rows)
                        a_opt = optimal_h_scale_factor(orig[e_id, sl], decoded[e_id, sl], moments[e_id], clamp_lo, clamp_hi)
                        scales[idx] *= a_opt
                        decoded[e_id, sl].mul_(a_opt)
                        a_vals.append(a_opt)
                else:
                    exps = data["experts"].tolist()
                    for idx, e_id in enumerate(exps):
                        a_opt = optimal_h_scale_factor(orig[e_id], decoded[e_id], moments[e_id], clamp_lo, clamp_hi)
                        scales[idx] *= a_opt
                        decoded[e_id].mul_(a_opt)
                        a_vals.append(a_opt)
                data["scale"] = scales
                suffix = src_path.name[len(src_stem) :]
                dst_path = trellis_code.cache_directory() / f"{dst_stem}{suffix}"
                partial = dst_path.with_suffix(".partial")
                save_file(data, partial, metadata=meta)
                partial.rename(dst_path)

            for e in range(num_experts):
                part_after += cost_of(orig[e], decoded[e], moments[e]).item()

            tot_before += part_before
            tot_after += part_after
            tot_size += part_size
            db0 = decibels(part_before, part_size)
            db1 = decibels(part_after, part_size)
            print(f"L{layer:02d}.{part:7s}: {db0:.3f} -> {db1:.3f} dB ({db1 - db0:+.4f} dB)", flush=True)
            del orig, moments, decoded
        del packed, helper
        torch.cuda.empty_cache()

    a_t = torch.tensor(a_vals)
    summary = {
        "src": src_name,
        "dst": dst_name,
        "before_db": round(decibels(tot_before, tot_size), 4),
        "after_db": round(decibels(tot_after, tot_size), 4),
        "gain_db": round(decibels(tot_after, tot_size) - decibels(tot_before, tot_size), 4),
        "a_mean": round(float(a_t.mean().item()), 5),
        "a_min": round(float(a_t.min().item()), 5),
        "a_max": round(float(a_t.max().item()), 5),
        "seconds": round(time.time() - started, 1),
    }
    print(summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="source fit name (fit-SRC)")
    parser.add_argument("dst", help="destination fit name (fit-DST)")
    parser.add_argument("--statistics", required=True)
    parser.add_argument("--layers", default="0-23")
    parser.add_argument("--part", choices=("both", "gate-up", "down"), default="both")
    args = parser.parse_args()
    lo, _, hi = args.layers.partition("-")
    layers = range(int(lo), int(hi or lo) + 1)
    parts = ("gate-up", "down") if args.part == "both" else (args.part,)
    refine_fit_scales(args.src, args.dst, args.statistics, layers, parts=parts)


if __name__ == "__main__":
    main()

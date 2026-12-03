#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Reversible pre-heal / Phase-1.5 Box-12 expert surgery tool for Inkling-2-Mini.

Reads an excision mask JSON (schema `inkling2_excision_masks_v2`: `tier1_top16_surgical`,
`tier1_lecturing_clean`, `excise_lecturing_60`, `clean_donor_by_layer`,
`protected_real_harm_experts`) and produces a fresh, atomically SHA256SUMS-verified
Box-12 fit directory with:
  - Router rows (`mlp.gate`) and all dense files 100% intact (no Hydra #9 spillover),
  - All non-targeted experts byte-for-byte identical,
  - Hard safety assertions rejecting any overlap with `protected_real_harm_experts` or
    exceeding `safety_ceiling_max_experts` (64),
  - Three surgical modes on targeted `(layer, expert)` slots:
      * `transplant`: copy clean layer donor (bit-exact if same bitwidth bucket; exact
        Trellis decode + Viterbi re-encode if target and donor buckets differ in bits),
      * `rand_init_small`: deterministic random Trellis bitplanes/start_state on `gate-up`
        and `down` with `down.scale *= down_scale_mult` (default `0.1`),
      * `zero_inplace`: set `down.scale = 0.0` (zero residual contribution, router intact).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cut import trellis as cut_trellis

os.umask(0o077)

MASK_ALIASES: dict[str, str] = {
    "top16": "tier1_top16_surgical",
    "tier1_28": "tier1_lecturing_clean",
    "excise_60": "excise_lecturing_60",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def _decode_expert_from_bucket(
    tensors: dict[str, torch.Tensor],
    local_idx: int,
    bits: int,
    trellis_obj: cut_trellis.Trellis,
) -> torch.Tensor:
    """Canonical Box-12 decode of one expert `[rows, cols]` float32 weight via `cut.trellis`."""
    start = tensors["start_state"][local_idx].cpu()  # [rows] uint8
    pl0 = tensors["plane.0"][local_idx].cpu()  # [rows, col_bytes] uint8
    cols = int(pl0.shape[-1]) * 8
    path = cut_trellis.unpack_bits(pl0, cols, "cpu")
    windows = cut_trellis.windows_from_path(start, path, trellis_obj.state_bits)
    choice = torch.zeros_like(path, dtype=torch.int64)
    for p in range(1, bits):
        choice |= cut_trellis.unpack_bits(tensors[f"plane.{p}"][local_idx].cpu(), cols, "cpu").to(torch.int64) << (p - 1)
    scale = float(tensors["scale"][local_idx].item())
    return (trellis_obj.values(windows, choice).float() * scale).contiguous()


def _encode_expert_to_bucket(
    weight: torch.Tensor,
    bits: int,
    trellis_obj: cut_trellis.Trellis,
) -> tuple[torch.Tensor, list[torch.Tensor], float]:
    """Canonical Box-12 Viterbi encode `[rows, cols]` float32 weight into `(start_state, planes, scale)`."""
    wf = weight.detach().cpu().float().contiguous()
    rms = float(wf.square().mean().sqrt().item())
    scale = rms if rms > 0.0 else 1.0
    normed = wf / scale
    windows, choice = trellis_obj.search(normed)
    start_state, planes = cut_trellis.pack_code(windows, choice, bits)
    return start_state.to(torch.uint8).contiguous(), [p.to(torch.uint8).contiguous() for p in planes], scale


def excise_box12_dir(
    src_fit_dir: Path,
    dst_fit_dir: Path,
    mask_json_path: Path,
    *,
    mask_key: str,
    mode: str = "transplant",
    fit_tag: str = "v945-bw-kkt",
    down_scale_mult: float = 0.1,
    seed: int = 20261201,
    table_dir: Path | None = None,
) -> dict[str, Any]:
    if mode not in ("transplant", "rand_init_small", "zero_inplace"):
        raise ValueError(f"Unsupported mode={mode!r}; expected transplant, rand_init_small, or zero_inplace")

    mask_data = json.loads(mask_json_path.read_text())
    resolved_key = MASK_ALIASES.get(mask_key, mask_key)
    if resolved_key not in mask_data:
        raise KeyError(f"Mask key {mask_key!r} (resolved={resolved_key!r}) not in {mask_json_path}")

    targets_raw = mask_data[resolved_key]
    targets: list[tuple[int, int]] = [(int(l), int(e)) for l, e in targets_raw]
    ceiling = int(mask_data.get("safety_ceiling_max_experts", 64))
    if len(targets) > ceiling:
        raise ValueError(f"Refusing to excise {len(targets)} experts > safety ceiling {ceiling}!")

    protected = {(int(l), int(e)) for l, e in mask_data.get("protected_real_harm_experts", [])}
    overlap = sorted(set(targets) & protected)
    if overlap:
        raise ValueError(f"SAFETY ABORT: target mask overlaps protected_real_harm_experts: {overlap}")

    donors_by_layer = {int(k): int(v) for k, v in (mask_data.get("clean_donor_by_layer") or {}).items()}
    targets_by_layer: dict[int, set[int]] = {}
    for lidx, eidx in targets:
        targets_by_layer.setdefault(lidx, set()).add(eidx)

    src_dir = Path(src_fit_dir)
    out_dir = Path(dst_fit_dir)
    stage_dir = out_dir.parent / f".staging-{out_dir.name}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Load global Trellis tables (for cross-bitwidth transplant if needed).
    tdir = Path(table_dir) if table_dir is not None else src_dir
    trellis_objs: dict[int, cut_trellis.Trellis] = {}
    for b in (2, 3, 4, 5):
        tp = tdir / f"trellis-table-{b}bit.safetensors"
        if tp.exists():
            trellis_objs[b] = cut_trellis.Trellis(load_file(tp)["table"].float())

    # Copy all non-expert files verbatim (dense.fit-*.safetensors, trellis-table-*bit.safetensors).
    written: list[Path] = []
    for p in sorted(src_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.startswith("SHA256SUMS") or p.name.endswith(".json"):
            continue
        if f".fit-{fit_tag}.b" in p.name and p.name.endswith(".safetensors"):
            continue
        shutil.copy2(p, stage_dir / p.name)
        written.append(stage_dir / p.name)

    # Index all expert bucket files by (layer, part).
    by_lp: dict[tuple[int, str], list[tuple[int, Path]]] = {}
    for p in sorted(src_dir.glob(f"layer*.fit-{fit_tag}.b*.safetensors")):
        stem = p.name
        head, tail = stem.split(f".fit-{fit_tag}.b")
        l_str, part = head.split(".", 1)
        lidx = int(l_str.replace("layer", ""))
        bits = int(tail.split(".")[0])
        by_lp.setdefault((lidx, part), []).append((bits, p))

    n_modified = 0
    n_cross_bit_transplants = 0
    n_unchanged_files = 0
    rng = np.random.default_rng(int(seed))

    for (lidx, part), bucket_list in sorted(by_lp.items()):
        tset = targets_by_layer.get(lidx)
        if not tset or (mode == "zero_inplace" and part != "down"):
            for _, p in bucket_list:
                shutil.copy2(p, stage_dir / p.name)
                written.append(stage_dir / p.name)
                n_unchanged_files += 1
            continue

        # Load all buckets for this (layer, part) so donor lookup works even across bitwidths.
        loaded: dict[int, tuple[Path, dict[str, torch.Tensor], dict[str, str], dict[int, int]]] = {}
        for bits, p in bucket_list:
            with safe_open(p, framework="pt", device="cpu") as sf:
                meta = dict(sf.metadata() or {})
            tensors = load_file(p)
            exp_ids = tensors["experts"].tolist()
            emap = {int(e): i for i, e in enumerate(exp_ids)}
            loaded[bits] = (p, tensors, meta, emap)

        # Locate donor for `transplant` mode.
        donor_info: tuple[int, int, dict[str, torch.Tensor]] | None = None
        if mode == "transplant":
            if lidx not in donors_by_layer:
                raise KeyError(f"Missing clean_donor_by_layer for layer {lidx}")
            d_eid = donors_by_layer[lidx]
            if d_eid in tset:
                raise ValueError(f"Layer {lidx} donor E{d_eid} is itself in target excision mask!")
            for dbits, (_, dtens, _, demap) in loaded.items():
                if d_eid in demap:
                    donor_info = (dbits, demap[d_eid], dtens)
                    break
            if donor_info is None:
                raise RuntimeError(f"Donor L{lidx}.E{d_eid} ({part}) not found in any bucket!")

        for bits, (p, tensors, meta, emap) in loaded.items():
            hit = sorted(tset & set(emap.keys()))
            if not hit:
                shutil.copy2(p, stage_dir / p.name)
                written.append(stage_dir / p.name)
                n_unchanged_files += 1
                continue

            # Mutate ONLY targeted expert slots; non-target slots stay bit-identical.
            out_t = {k: v.clone() for k, v in tensors.items()}
            for eid in hit:
                li = emap[eid]
                if mode == "zero_inplace":
                    out_t["scale"][li] = 0.0
                elif mode == "rand_init_small":
                    st_shape = tuple(out_t["start_state"][li].shape)
                    out_t["start_state"][li] = torch.from_numpy(rng.integers(0, 256, size=st_shape, dtype=np.uint8))
                    for pl in range(bits):
                        pl_shape = tuple(out_t[f"plane.{pl}"][li].shape)
                        out_t[f"plane.{pl}"][li] = torch.from_numpy(rng.integers(0, 256, size=pl_shape, dtype=np.uint8))
                    if part == "down":
                        out_t["scale"][li] = float(out_t["scale"][li].item()) * float(down_scale_mult)
                elif mode == "transplant":
                    assert donor_info is not None
                    dbits, dli, dtens = donor_info
                    if dbits == bits:
                        out_t["start_state"][li] = dtens["start_state"][dli].clone()
                        for pl in range(bits):
                            out_t[f"plane.{pl}"][li] = dtens[f"plane.{pl}"][dli].clone()
                        out_t["scale"][li] = dtens["scale"][dli].clone()
                    else:
                        if dbits not in trellis_objs or bits not in trellis_objs:
                            raise RuntimeError(f"Need trellis tables for cross-bit transplant {dbits}->{bits}")
                        w_don = _decode_expert_from_bucket(dtens, dli, dbits, trellis_objs[dbits])
                        s_new, p_new, sc_new = _encode_expert_to_bucket(w_don, bits, trellis_objs[bits])
                        out_t["start_state"][li] = s_new
                        for pl in range(bits):
                            out_t[f"plane.{pl}"][li] = p_new[pl]
                        out_t["scale"][li] = float(sc_new)
                        n_cross_bit_transplants += 1
                n_modified += 1

            dst_p = stage_dir / p.name
            save_file(out_t, dst_p, metadata=meta)
            written.append(dst_p)

    # Write atomic SHA256SUMS + provenance metadata and publish transactionally.
    exp_paths = sorted(
        [p for p in written if f".fit-{fit_tag}.b" in p.name and p.name.endswith(".safetensors")],
        key=lambda x: x.name,
    )
    all_sorted = sorted(set(written), key=lambda x: x.name)
    (stage_dir / "SHA256SUMS").write_text("\n".join(f"{_sha256_file(p)}  {p.name}" for p in all_sorted) + "\n")
    (stage_dir / f"SHA256SUMS.{fit_tag}").write_text(
        "\n".join(f"{_sha256_file(p)}  {p.name}" for p in exp_paths) + "\n"
    )
    report = {
        "schema": "excise_box12_report_v1",
        "source_fit_dir": str(src_dir),
        "mask_json": str(mask_json_path),
        "mask_key": resolved_key,
        "mode": mode,
        "down_scale_mult": float(down_scale_mult) if mode == "rand_init_small" else None,
        "num_target_experts": len(targets),
        "num_modified_slots_across_parts": n_modified,
        "num_cross_bit_transplants": n_cross_bit_transplants,
        "num_expert_files": len(exp_paths),
        "num_unchanged_expert_files": n_unchanged_files,
        "router_modified": False,
    }
    (stage_dir / "EXCISE_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")

    if out_dir.exists():
        old_tmp = out_dir.parent / f".old-{out_dir.name}"
        if old_tmp.exists():
            shutil.rmtree(old_tmp)
        out_dir.rename(old_tmp)
        stage_dir.rename(out_dir)
        shutil.rmtree(old_tmp, ignore_errors=True)
    else:
        stage_dir.rename(out_dir)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Reversible pre-heal Box-12 expert surgery (router intact).")
    ap.add_argument("--src-fit-dir", type=Path, required=True)
    ap.add_argument("--dst-fit-dir", type=Path, required=True)
    ap.add_argument("--mask-json", type=Path, required=True)
    ap.add_argument("--mask-key", type=str, required=True, help="top16 | tier1_28 | excise_60 (or exact JSON key)")
    ap.add_argument("--mode", choices=("transplant", "rand_init_small", "zero_inplace"), default="transplant")
    ap.add_argument("--fit-tag", type=str, default="v945-bw-kkt")
    ap.add_argument("--down-scale-mult", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--table-dir", type=Path, default=None)
    args = ap.parse_args()

    rep = excise_box12_dir(
        args.src_fit_dir,
        args.dst_fit_dir,
        args.mask_json,
        mask_key=args.mask_key,
        mode=args.mode,
        fit_tag=args.fit_tag,
        down_scale_mult=args.down_scale_mult,
        seed=args.seed,
        table_dir=args.table_dir,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

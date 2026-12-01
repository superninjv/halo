# SPDX-License-Identifier: FSL-1.1-ALv2
"""Hessian-weighted GPTQ quantizer for dense attention projections and unembed.weight (blockB/rowsB/trellisB)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from cut import trellis as trellis_code
from cut.fit import LEVELS_BLOCK_COLUMNS, LOOK_AHEAD_COLUMNS, cost_of, fit_group, inverse_factor
from cut.grids import ATTENTION_MATRICES, BLOCK_GROUP, OUTPUT_TABLE, parse_layers
from cut.statistics import Statistics
from cut.streamed import cap_card_memory, checkpoint_directory
from cut.trellis import cache_directory
from reference.config import read_text_config
from reference.model import CHECKPOINT_FILE, TEXT_PREFIX

INPUT_OF = {
    "wq_du": "query",
    "wr_du": "query",
    "gate_attn": "query",
    "wk_dv": "key",
    "wv_dv": "value",
    "wo_ud": "output",
}
ROWS_AT_A_TIME = 32_768
TRELLIS_ROWS_AT_A_TIME = 16_384
CLIP_RATIOS = (0.80, 0.84, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00)


def dense_path(name: str) -> Path:
    return cache_directory() / f"dense.fit-{name}.safetensors"


def grid_scales(matrix: torch.Tensor, bits: int, group: int | None, clip: bool = False) -> torch.Tensor:
    top = (1 << (bits - 1)) - 1
    if group is None:
        amax = matrix.abs().amax(dim=-1, keepdim=True)
        if clip:
            best_sc = amax / top
            best_err = torch.full((matrix.shape[0], 1), float("inf"), device=matrix.device, dtype=torch.float32)
            for alpha in CLIP_RATIOS:
                cand = (amax * alpha) / top
                safe = torch.where(cand == 0, torch.ones_like(cand), cand)
                q = torch.round(matrix / safe).clamp_(-top, top) * safe
                err = (matrix - q).square().sum(dim=-1, keepdim=True)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_sc = torch.where(better, cand, best_sc)
            sc = best_sc.expand_as(matrix)
        else:
            sc = (amax / top).expand_as(matrix)
    else:
        grps = matrix.unflatten(-1, (-1, group))
        amax = grps.abs().amax(dim=-1, keepdim=True)
        if clip:
            best_sc = torch.empty_like(amax)
            for r0 in range(0, matrix.shape[0], ROWS_AT_A_TIME):
                gc = grps[r0 : r0 + ROWS_AT_A_TIME]
                ac = amax[r0 : r0 + ROWS_AT_A_TIME]
                bsc = (ac / top).half().float()
                berr = torch.full_like(ac, float("inf"))
                for alpha in CLIP_RATIOS:
                    cand = ((ac * alpha) / top).half().float()
                    safe = torch.where(cand == 0, torch.ones_like(cand), cand)
                    q = torch.round(gc / safe).clamp_(-top, top) * safe
                    err = (gc - q).square().sum(dim=-1, keepdim=True)
                    better = err < berr
                    berr = torch.where(better, err, berr)
                    bsc = torch.where(better, cand, bsc)
                best_sc[r0 : r0 + ROWS_AT_A_TIME] = bsc
            sc = best_sc.expand_as(grps).reshape(matrix.shape)
        else:
            sc = (amax / top).half().float().expand_as(grps).reshape(matrix.shape)
    return torch.where(sc == 0, torch.ones_like(sc), sc)


@torch.no_grad()
def fit_matrix(
    matrix: torch.Tensor,
    moments: torch.Tensor,
    bits: int,
    group: int | None,
    clip: bool = False,
    damping_ratio: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    top = (1 << (bits - 1)) - 1
    scales = grid_scales(matrix, bits, group, clip=clip)
    u_fac = inverse_factor(moments.unsqueeze(0).float(), damping_ratio=damping_ratio)[0]
    ncols = matrix.shape[1]
    numbers = torch.empty(matrix.shape, dtype=torch.int8, device=matrix.device)

    for r0 in range(0, matrix.shape[0], ROWS_AT_A_TIME):
        rsl = slice(r0, r0 + ROWS_AT_A_TIME)
        tgt = matrix[rsl].clone()
        for c0 in range(0, ncols, LEVELS_BLOCK_COLUMNS):
            c1 = min(ncols, c0 + LEVELS_BLOCK_COLUMNS)
            errs = tgt.new_zeros((tgt.shape[0], c1 - c0))
            for c in range(c0, c1):
                sc = scales[rsl, c]
                q = torch.round(tgt[:, c] / sc).clamp_(-top, top)
                numbers[rsl, c] = q.to(torch.int8)
                e = (tgt[:, c] - q * sc) / u_fac[c, c]
                tgt[:, c + 1 : c1] -= e.unsqueeze(1) * u_fac[c, None, c + 1 : c1]
                errs[:, c - c0] = e
            tgt[:, c1:] -= errs @ u_fac[c0:c1, c1:]

    hm = moments.float()
    tot_size = tot_plain = tot_fit = 0.0
    for r0 in range(0, matrix.shape[0], ROWS_AT_A_TIME):
        rsl = slice(r0, r0 + ROWS_AT_A_TIME)
        mc = matrix[rsl]
        sc = scales[rsl]
        pq = torch.round(mc / sc).clamp_(-top, top) * sc
        fq = numbers[rsl].float() * sc
        tot_size += ((mc @ hm) * mc).sum().item()
        tot_plain += cost_of(mc, pq, hm).item()
        tot_fit += cost_of(mc, fq, hm).item()
    plain_db = -10.0 * math.log10(tot_plain / tot_size) if tot_plain > 0 else float("inf")
    fit_db = -10.0 * math.log10(tot_fit / tot_size) if tot_fit > 0 else float("inf")
    return numbers, scales, plain_db, fit_db


@torch.no_grad()
def fit_matrix_trellis(
    matrix: torch.Tensor,
    moments: torch.Tensor,
    bits: int,
    block_columns: int = 32,
    look_ahead: int = LOOK_AHEAD_COLUMNS,
    scale_mult: float = 1.0,
    damping_ratio: float = 0.01,
):
    trellis = trellis_code.load_trellis(bits, matrix.device)
    u_fac = inverse_factor(moments.unsqueeze(0).float(), damping_ratio=damping_ratio)
    eff_sc = matrix.square().mean().sqrt() * float(scale_mult)
    if eff_sc.item() == 0:
        eff_sc = torch.ones_like(eff_sc)

    starts_all, planes_all = [], []
    fit_cost = plain_cost = plain_size = tot_size = 0.0
    hm = moments.float()
    for r0 in range(0, matrix.shape[0], TRELLIS_ROWS_AT_A_TIME):
        mc = matrix[r0 : r0 + TRELLIS_ROWS_AT_A_TIME]
        w, ch = fit_group(trellis, (mc / eff_sc).unsqueeze(0), u_fac, block_columns, look_ahead)
        w0, c0 = w[0], ch[0]
        dec = trellis.values(w0, c0) * eff_sc
        tot_size += cost_of(mc, torch.zeros_like(mc), hm).item()
        fit_cost += cost_of(mc, dec, hm).item()
        if r0 == 0:
            pw, pc = trellis.search(mc / eff_sc)
            plain_cost = cost_of(mc, trellis.values(pw, pc) * eff_sc, hm).item()
            plain_size = cost_of(mc, torch.zeros_like(mc), hm).item()
        st, pls = trellis_code.pack_code(w0, c0, bits)
        starts_all.append(st)
        planes_all.append(pls)

    starts = torch.cat(starts_all, dim=0)
    planes = [torch.cat(parts, dim=0) for parts in zip(*planes_all)]
    plain_db = -10.0 * math.log10(plain_cost / plain_size) if plain_cost > 0 else float("inf")
    fit_db = -10.0 * math.log10(fit_cost / tot_size) if fit_cost > 0 else float("inf")
    return starts, planes, eff_sc.detach().cpu(), trellis_code.table_hash(trellis.table), plain_db, fit_db


def load_fitted(name: str, tensor_name: str, matrix: torch.Tensor) -> torch.Tensor:
    with safe_open(dense_path(name), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        meta = f.metadata() or {}
        if f"{tensor_name}.raw" in keys:
            return f.get_tensor(f"{tensor_name}.raw").to(matrix.device).float()
        if f"{tensor_name}.numbers" not in keys and f"{tensor_name}.start_state" not in keys:
            return matrix
        if f"{tensor_name}.start_state" in keys:
            bits = sum(k.startswith(f"{tensor_name}.plane.") for k in keys)
            trellis = (
                trellis_code.Trellis(f.get_tensor(f"{tensor_name}.table").to(matrix.device))
                if f"{tensor_name}.table" in keys
                else trellis_code.load_trellis(bits, matrix.device)
            )
            sha = meta.get(f"{tensor_name}.table_sha256")
            if sha and sha != trellis_code.table_hash(trellis.table):
                raise SystemExit(f"{tensor_name}: table_sha256 mismatch for {bits}-bit trellis table")
            sc = f.get_tensor(f"{tensor_name}.scale").to(matrix.device).float()
            st_all = f.get_tensor(f"{tensor_name}.start_state")
            nrows, ncols = st_all.shape[0], matrix.shape[1]
            shifts = torch.tensor(trellis_code._UNPACK_SHIFTS, dtype=torch.uint8, device=matrix.device)
            out = torch.empty((nrows, ncols), dtype=torch.float32, device=matrix.device)
            for r0 in range(0, nrows, TRELLIS_ROWS_AT_A_TIME):
                sl = slice(r0, min(r0 + TRELLIS_ROWS_AT_A_TIME, nrows))
                p0 = trellis_code.unpack_bits_device(f.get_slice(f"{tensor_name}.plane.0")[sl].to(matrix.device), ncols, shifts)
                win = trellis_code.windows_from_path(st_all[sl].to(matrix.device), p0, trellis.state_bits)
                ch = torch.zeros_like(win)
                for p_i in range(1, bits):
                    pp = f.get_slice(f"{tensor_name}.plane.{p_i}")[sl].to(matrix.device)
                    ch |= trellis_code.unpack_bits_device(pp, ncols, shifts).to(torch.int64) << (p_i - 1)
                out[sl] = trellis.values(win, ch) * sc
            return out
        nums = f.get_tensor(f"{tensor_name}.numbers").to(matrix.device)
        scs = f.get_tensor(f"{tensor_name}.scales").to(matrix.device).float()
    return (nums.float().unflatten(-1, (scs.shape[-1], -1)) * scs.unsqueeze(-1)).reshape(matrix.shape)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit quantized dense attention/output matrices using Gram moments.")
    ap.add_argument("name")
    ap.add_argument("--statistics", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--layers", default="*")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--clip", action="store_true")
    ap.add_argument("--group", type=int, default=None)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--scale-mult", type=float, default=1.0)
    args = ap.parse_args()

    cap_card_memory()
    kind, bits = args.grid[:-1], int(args.grid[-1])
    if kind not in ("rows", "block", "trellis"):
        raise SystemExit(f"unsupported grid {args.grid}")

    stats = Statistics(args.statistics)
    cfg = read_text_config(checkpoint_directory())
    part, _, only = args.part.partition(".")
    targets = []
    if part == "output":
        targets.append((OUTPUT_TABLE, None, None))
    else:
        for layer in parse_layers(args.layers, cfg.num_layers):
            for mname in (only,) if only else ATTENTION_MATRICES:
                targets.append((f"layers.{layer}.attn.{mname}.weight", layer, mname))

    out_p = dense_path(args.name)
    packed = load_file(out_p) if out_p.exists() else {}
    meta: dict[str, str] = {}
    if out_p.exists():
        with safe_open(out_p, framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})

    with safe_open(checkpoint_directory() / CHECKPOINT_FILE, framework="pt", device="cpu") as ckpt:
        for tname, layer, mname in targets:
            mat = ckpt.get_tensor(TEXT_PREFIX + tname).to("cuda").float()
            if layer is None:
                mat = mat[: cfg.unpadded_vocabulary_size]
                hm = stats.final().to("cuda")
            else:
                hm = stats.attention(layer)[INPUT_OF[mname]].to("cuda")
            for k in [k for k in list(packed.keys()) if k.startswith(f"{tname}.")]:
                del packed[k]
            if kind == "trellis":
                st, pls, esc, sha, pdb, fdb = fit_matrix_trellis(
                    mat, hm, bits, block_columns=args.block, scale_mult=args.scale_mult
                )
                packed[f"{tname}.start_state"] = st.cpu()
                packed[f"{tname}.scale"] = esc.cpu()
                for pi, pl in enumerate(pls):
                    packed[f"{tname}.plane.{pi}"] = pl.cpu()
                meta[f"{tname}.grid"] = args.grid
                meta[f"{tname}.table_sha256"] = sha
            else:
                grp = None if kind == "rows" else (args.group or BLOCK_GROUP)
                if grp is not None and mat.shape[1] % grp != 0:
                    raise SystemExit(f"--group {grp} does not divide cols {mat.shape[1]} of {tname}")
                nums, scs, pdb, fdb = fit_matrix(mat, hm, bits, grp, clip=args.clip)
                packed[f"{tname}.numbers"] = nums.cpu()
                packed[f"{tname}.scales"] = (scs[:, :1] if grp is None else scs[:, ::grp].half()).contiguous().cpu()
                meta[f"{tname}.grid"] = args.grid
                if grp is not None:
                    meta[f"{tname}.group"] = str(grp)
            print(f"{tname}: {args.grid} plain {pdb:.2f} dB -> fitted {fdb:.2f} dB", flush=True)

    tmp = out_p.with_suffix(".partial")
    save_file(packed, tmp, metadata=meta)
    tmp.rename(out_p)


if __name__ == "__main__":
    main()

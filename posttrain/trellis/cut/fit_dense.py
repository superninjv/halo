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
def refine_dense_group_scales_h(
    matrix: torch.Tensor,
    numbers: torch.Tensor,
    scales_g: torch.Tensor,
    moments: torch.Tensor,
    group: int,
    *,
    damping: float = 1e-6,
    row_chunk: int = 128,
) -> tuple[torch.Tensor, int, float, float]:
    """Zero-byte full-H optimal group-scale solve ``(A H A^T) s = A H w`` for fixed integer codes.

    For every row ``r`` with fixed quantized integers ``numbers[r]`` and group size ``group``,
    solves the ridge-stabilized normal equations shrunk toward ``scales_g[r]``, rounds the
    candidate scales to FP16, and retains the new scales on row ``r`` ONLY if the exact
    FP16-decoded H-weighted loss ``||(w_r - q_r) H^{1/2}||^2`` strictly improves.

    Returns ``(refined_scales_f16 [R, n_g], improved_rows, before_cost, after_cost)``.
    """
    nrows, ncols = matrix.shape
    if ncols % group != 0:
        raise ValueError(f"group {group} does not divide ncols {ncols}")
    n_g = ncols // group
    dev = matrix.device

    h_sym = 0.5 * (moments.float() + moments.float().T)
    h_scale = float(h_sym.diagonal().mean().item())
    out_scales = scales_g.half().clone()
    if h_scale <= 0.0 or not math.isfinite(h_scale):
        return out_scales, 0, 0.0, 0.0

    h_norm = h_sym / h_scale
    h_4d = h_norm.view(n_g, group, n_g, group)
    eye_g = torch.eye(n_g, dtype=torch.float64, device=dev)

    improved_rows = 0
    tot_before = 0.0
    tot_after = 0.0

    for r0 in range(0, nrows, row_chunk):
        r1 = min(r0 + row_chunk, nrows)
        bsz = r1 - r0
        w_c = matrix[r0:r1].float()
        n_c = numbers[r0:r1].float()
        s_old = out_scales[r0:r1].float()  # exact FP16-rounded baseline scales
        n_blk = n_c.view(bsz, n_g, group)

        # Normal equations: G[b, i, j] = sum_{p,q} N[b,i,p] H[i,p,j,q] N[b,j,q]
        nh = torch.einsum("bip,ipjq->bijq", n_blk, h_4d)
        gram = (nh * n_blk.unsqueeze(1)).sum(dim=-1).double()
        gram = 0.5 * (gram + gram.transpose(-1, -2))
        wh = (w_c @ h_norm).view(bsz, n_g, group)
        rhs = (wh * n_blk).sum(dim=-1).double()

        # Ridge centered on s_old so all-zero or ill-conditioned groups cleanly keep s_old.
        diag_mean = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-12)
        reg = (float(damping) * diag_mean).clamp(min=1e-9)
        gram_reg = gram + reg[:, None, None] * eye_g.unsqueeze(0)
        rhs_reg = rhs + reg[:, None] * s_old.double()

        try:
            s_solved = torch.linalg.solve(gram_reg, rhs_reg.unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            s_solved = s_old.double()

        # Clamp non-negative and guard against extreme outlier blowup before FP16 rounding.
        hi_cap = (s_old.double() * 2.0).clamp(min=1e-6)
        s_cand = s_solved.clamp(min=0.0).minimum(hi_cap)
        s_f16 = s_cand.half().float()

        q_old = (n_blk * s_old.unsqueeze(-1)).reshape(bsz, ncols)
        q_new = (n_blk * s_f16.unsqueeze(-1)).reshape(bsz, ncols)
        diff_old = w_c - q_old
        diff_new = w_c - q_new
        err_old = ((diff_old @ h_norm) * diff_old).sum(dim=-1)
        err_new = ((diff_new @ h_norm) * diff_new).sum(dim=-1)

        better = torch.isfinite(err_new) & (err_new < err_old)
        improved_rows += int(better.sum().item())
        out_scales[r0:r1] = torch.where(better.unsqueeze(-1), s_f16, s_old).half()
        tot_before += float(err_old.double().sum().item()) * h_scale
        tot_after += float(torch.where(better, err_new, err_old).double().sum().item()) * h_scale

    return out_scales, improved_rows, tot_before, tot_after


def pack_dense_5bit(numbers_i8: torch.Tensor) -> torch.Tensor:
    """Losslessly bit-pack signed 5-bit integers in ``[-15, 15]`` (8 values -> 5 uint8 bytes)."""
    if numbers_i8.dtype != torch.int8:
        raise ValueError(f"Expected int8 tensor, got {numbers_i8.dtype}")
    if int(numbers_i8.min().item()) < -15 or int(numbers_i8.max().item()) > 15:
        raise ValueError("Values outside signed 5-bit [-15, 15] range")
    if numbers_i8.shape[-1] % 8 != 0:
        raise ValueError(f"Last dim {numbers_i8.shape[-1]} must be divisible by 8")
    u = (numbers_i8.to(torch.int16) + 15).to(torch.uint8).reshape(*numbers_i8.shape[:-1], -1, 8)
    b0 = (u[..., 0] & 0x1F) | ((u[..., 1] & 0x07) << 5)
    b1 = ((u[..., 1] >> 3) & 0x03) | ((u[..., 2] & 0x1F) << 2) | ((u[..., 3] & 0x01) << 7)
    b2 = ((u[..., 3] >> 1) & 0x0F) | ((u[..., 4] & 0x0F) << 4)
    b3 = ((u[..., 4] >> 4) & 0x01) | ((u[..., 5] & 0x1F) << 1) | ((u[..., 6] & 0x03) << 6)
    b4 = ((u[..., 6] >> 2) & 0x07) | ((u[..., 7] & 0x1F) << 3)
    return torch.stack((b0, b1, b2, b3, b4), dim=-1).reshape(*numbers_i8.shape[:-1], -1).contiguous()


def unpack_dense_5bit(packed_u8: torch.Tensor, cols: int) -> torch.Tensor:
    """Exact inverse of :func:`pack_dense_5bit` returning int8 values in ``[-15, 15]``."""
    if cols % 8 != 0 or packed_u8.shape[-1] != (cols // 8) * 5:
        raise ValueError(f"Packed shape {tuple(packed_u8.shape)} incompatible with cols={cols}")
    b = packed_u8.reshape(*packed_u8.shape[:-1], cols // 8, 5)
    b0, b1, b2, b3, b4 = b[..., 0], b[..., 1], b[..., 2], b[..., 3], b[..., 4]
    u0 = b0 & 0x1F
    u1 = ((b0 >> 5) & 0x07) | ((b1 & 0x03) << 3)
    u2 = (b1 >> 2) & 0x1F
    u3 = ((b1 >> 7) & 0x01) | ((b2 & 0x0F) << 1)
    u4 = ((b2 >> 4) & 0x0F) | ((b3 & 0x01) << 4)
    u5 = (b3 >> 1) & 0x1F
    u6 = ((b3 >> 6) & 0x03) | ((b4 & 0x07) << 2)
    u7 = (b4 >> 3) & 0x1F
    u = torch.stack((u0, u1, u2, u3, u4, u5, u6, u7), dim=-1).reshape(*packed_u8.shape[:-1], cols)
    return (u.to(torch.int16) - 15).to(torch.int8).contiguous()


@torch.no_grad()
def fit_matrix(
    matrix: torch.Tensor,
    moments: torch.Tensor,
    bits: int,
    group: int | None,
    clip: bool = False,
    damping_ratio: float = 0.01,
    refine_scales_h: bool = False,
    refine_damping: float = 1e-6,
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

    if refine_scales_h and group is not None:
        s_compact = scales[:, ::group].half().contiguous()
        s_ref, n_imp, _cb, _ca = refine_dense_group_scales_h(
            matrix, numbers, s_compact, moments, group, damping=refine_damping
        )
        scales = s_ref.float().unsqueeze(-1).expand(-1, -1, group).reshape_as(matrix)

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
    ap.add_argument("--refine-scales-h", action="store_true", help="re-solve per-group FP16 scales under full H for fixed GPTQ codes")
    ap.add_argument("--refine-damping", type=float, default=1e-6, help="ridge damping for --refine-scales-h")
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
                nums, scs, pdb, fdb = fit_matrix(
                    mat,
                    hm,
                    bits,
                    grp,
                    clip=args.clip,
                    refine_scales_h=bool(args.refine_scales_h),
                    refine_damping=float(args.refine_damping),
                )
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

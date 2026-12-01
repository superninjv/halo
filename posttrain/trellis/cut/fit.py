# SPDX-License-Identifier: FSL-1.1-ALv2
"""Hessian-weighted Trellis/Lloyd GPTQ expert fitter (`cut.fit`) with 32-row fractional tile support."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from cut import trellis as trellis_code
from cut.grids import lloyd_levels
from cut.statistics import Statistics
from cut.streamed import Cut, StreamedExperts, checkpoint_directory
from reference.config import read_text_config

DAMPING = 0.01
BLOCK_COLUMNS = 64
LOOK_AHEAD_COLUMNS = 40
LEVELS_SAMPLE_STEP = 21
FACTORS_AT_A_TIME = 4
EXPERTS_TOGETHER = 16
LEVELS_BLOCK_COLUMNS = 128


def inverse_factor(moments: torch.Tensor, damping_ratio: float = DAMPING) -> torch.Tensor:
    dim = moments.shape[-1]
    eye = torch.eye(dim, dtype=torch.float64, device=moments.device)
    out: list[torch.Tensor] = []
    for i0 in range(0, moments.shape[0], FACTORS_AT_A_TIME):
        h = moments[i0 : i0 + FACTORS_AT_A_TIME].double()
        h = 0.5 * (h + h.transpose(-1, -2))
        dmean = h.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        if damping_ratio > 0.0:
            damp = torch.where(dmean > 0, damping_ratio * dmean, torch.ones_like(dmean))
        else:
            damp = torch.where(dmean > 0, torch.zeros_like(dmean), torch.ones_like(dmean))
        chol = torch.linalg.cholesky((h + damp[:, None, None] * eye).flip(-1, -2))
        inv = torch.linalg.solve_triangular(chol, eye.expand_as(chol), upper=False).flip(-1, -2).float()
        out.append(inv)
        del h, chol
    return torch.cat(out, dim=0)


@torch.no_grad()
def optimal_h_scale_factor(
    target: torch.Tensor,
    coded: torch.Tensor,
    metric: torch.Tensor,
    clamp_lo: float = 0.85,
    clamp_hi: float = 1.15,
) -> float:
    qm = coded.float() @ metric.float()
    denom = float((coded.float() * qm).sum().item())
    if denom <= 1e-18 or not math.isfinite(denom):
        return 1.0
    numer = float((target.float() * qm).sum().item())
    if not math.isfinite(numer) or numer <= 0.0:
        return 1.0
    return max(clamp_lo, min(clamp_hi, numer / denom))


@torch.no_grad()
def fit_group(
    trellis: trellis_code.Trellis,
    targets: torch.Tensor,
    factor: torch.Tensor,
    block_columns: int,
    look_ahead: int,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_exp, nrows, ncols = targets.shape
    table = trellis.table
    sbits = trellis.state_bits
    flat = targets.view(n_exp * nrows, ncols)
    r_idx = torch.arange(n_exp * nrows, device=targets.device)

    col_w = factor.diagonal(dim1=-2, dim2=-1).square().reciprocal()
    col_w = (col_w / col_w.mean(dim=-1, keepdim=True)).repeat_interleave(nrows, dim=0).contiguous()

    windows = torch.empty((n_exp * nrows, ncols), dtype=torch.int64, device=targets.device)
    choice = torch.empty_like(windows)

    can_triton = use_triton and targets.is_cuda and sbits == 8
    if can_triton:
        from cut.vllm_kernels import trellis_viterbi_block

        end_st_buf = torch.zeros(n_exp * nrows, dtype=torch.int32, device=targets.device)
        top_buf = torch.empty(
            (n_exp * nrows, block_columns + look_ahead, 1 << sbits),
            dtype=torch.uint8,
            device=targets.device,
        )
        err_tbl = trellis.error_of.contiguous()
        bin_scale = (trellis_code.ERROR_BINS - 1) / (2.0 * trellis_code.ERROR_RANGE)
    else:
        cost = targets.new_zeros((n_exp * nrows, 1 << sbits))

    for c0 in range(0, ncols, block_columns):
        c1 = min(ncols, c0 + block_columns)
        c_la = min(ncols, c1 + look_ahead)
        blk = slice(c0, c1)
        if can_triton:
            idx = (
                ((flat[:, c0:c_la] + trellis_code.ERROR_RANGE) * bin_scale)
                .round()
                .clamp_(0, trellis_code.ERROR_BINS - 1)
                .to(torch.int32)
                .contiguous()
            )
            trellis_viterbi_block(
                idx,
                col_w[:, c0:c_la].contiguous(),
                err_tbl,
                end_st_buf,
                top_buf,
                windows[:, blk],
                commit_len=c1 - c0,
                init_from_end=(c0 > 0),
                state_bits=sbits,
            )
        else:
            back = []
            for c in range(c0, c_la):
                cost, top = trellis.step(cost, flat[:, c], col_w[:, c])
                back.append(top)
            st = cost.argmin(dim=-1)
            end_st = st
            for c in range(c_la - 1, c0 - 1, -1):
                tbit = back[c - c0][r_idx, st].to(torch.int64)
                if c == c1 - 1:
                    end_st = st
                if c < c1:
                    windows[:, c] = st | (tbit << sbits)
                st = (st >> 1) | (tbit << (sbits - 1))
            cost.fill_(float("inf"))
            cost[r_idx, end_st] = 0.0

        choice[:, blk] = (flat[:, blk, None] - table[windows[:, blk]]).abs().argmin(dim=-1)
        if c1 < ncols:
            err = (flat[:, blk] - table[windows[:, blk], choice[:, blk]]).view(n_exp, nrows, c1 - c0)
            upd = torch.linalg.solve_triangular(factor[:, blk, blk], factor[:, blk, c1:], upper=True)
            targets[:, :, c1:] -= err @ upd

    return windows.view(n_exp, nrows, ncols), choice.view(n_exp, nrows, ncols)


@torch.no_grad()
def fit_group_levels(levels: torch.Tensor, targets: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    n_exp, nrows, ncols = targets.shape
    edges = (0.5 * (levels[:, :-1] + levels[:, 1:])).contiguous()
    codes = torch.empty((n_exp, nrows, ncols), dtype=torch.int64, device=targets.device)
    for c0 in range(0, ncols, LEVELS_BLOCK_COLUMNS):
        c1 = min(ncols, c0 + LEVELS_BLOCK_COLUMNS)
        errs = targets.new_zeros((n_exp, nrows, c1 - c0))
        for c in range(c0, c1):
            col = targets[:, :, c].contiguous()
            q = torch.searchsorted(edges, col)
            codes[:, :, c] = q
            e = (col - levels.gather(1, q)) / factor[:, c, c, None]
            targets[:, :, c + 1 : c1] -= e.unsqueeze(-1) * factor[:, c, None, c + 1 : c1]
            errs[:, :, c - c0] = e
        targets[:, :, c1:] -= errs @ factor[:, c0:c1, c1:]
    return codes


def cost_of(original: torch.Tensor, coded: torch.Tensor, moments: torch.Tensor) -> torch.Tensor:
    diff = original - coded
    return ((diff @ moments) * diff).sum(dim=(-1, -2))


def decibels(cost: float, size: float) -> float:
    return -10.0 * math.log10(cost / size)


def bits_by_weight(weight: torch.Tensor, average: float, least: int, most: int) -> torch.Tensor:
    bits = torch.full_like(weight, least, dtype=torch.int64)
    c = weight.double() * (4.0**-least)
    budget = round((average - least) * weight.numel())
    for _ in range(budget):
        gain = torch.where(bits < most, c, torch.zeros_like(c))
        best = int(gain.argmax())
        bits[best] += 1
        c[best] *= 0.25
    return bits


def whole_bits(asked: torch.Tensor, weight: torch.Tensor, least: int, most: int) -> torch.Tensor:
    bits = asked.floor().to(torch.int64)
    for lvl in asked.unique():
        if lvl != lvl.floor():
            idx = torch.where(asked == lvl)[0]
            top_half = weight[idx].argsort(descending=True)[: len(idx) // 2]
            bits[idx[top_half]] += 1
    return bits.clamp(least, most)


@torch.no_grad()
def fit_row_split_layer(
    name: str,
    matrices: torch.Tensor,
    moments: torch.Tensor,
    tile_bits: torch.Tensor,
    tile_rows: int = 32,
    block_columns: int = BLOCK_COLUMNS,
    look_ahead: int = LOOK_AHEAD_COLUMNS,
    scale_multipliers: dict[int, float] | None = None,
    orig_matrices: torch.Tensor | None = None,
    per_tile_scale: bool = True,
    refine_scale: bool = True,
    damping_ratio: float = DAMPING,
) -> tuple[float, float, int]:
    mults = scale_multipliers or {}
    n_exp, nrows, ncols = matrices.shape
    dev = matrices.device
    if nrows % tile_rows != 0:
        raise ValueError(f"rows {nrows} not divisible by tile_rows {tile_rows}")
    n_tiles = nrows // tile_rows
    if tile_bits.shape != (n_exp, n_tiles):
        raise ValueError(f"tile_bits shape {tile_bits.shape} != {(n_exp, n_tiles)}")

    for stale in trellis_code.packed_files(name):
        stale.unlink()

    ref = orig_matrices if orig_matrices is not None else matrices
    base_sc = ref.square().mean(dim=(1, 2)).sqrt()
    base_sc = torch.where(base_sc > 0, base_sc, torch.ones_like(base_sc))

    bit_set = sorted(set(tile_bits.reshape(-1).tolist()))
    trellises = {b: trellis_code.load_trellis(b, dev) for b in bit_set}
    buckets = {
        b: {"experts": [], "row_starts": [], "starts": [], "planes": [], "scales": []}
        for b in bit_set
    }

    for e0 in range(0, n_exp, EXPERTS_TOGETHER):
        e1 = min(e0 + EXPERTS_TOGETHER, n_exp)
        hm = moments[e0:e1].to(dev)
        u_fac = inverse_factor(hm, damping_ratio=damping_ratio)
        for loc_i, eid in enumerate(range(e0, e1)):
            fe = u_fac[loc_i : loc_i + 1]
            me = hm[loc_i]
            we = matrices[eid]
            re_m = ref[eid]
            tbe = tile_bits[eid]
            for b in bit_set:
                tids = torch.where(tbe == b)[0]
                if tids.numel() == 0:
                    continue
                mult = float(mults.get(b, 1.0))
                tlist = tids.tolist()
                nk = len(tlist)
                init_sc, norm_slices, raw_slices = [], [], []
                for tid in tlist:
                    sl = slice(tid * tile_rows, (tid + 1) * tile_rows)
                    rt = we[sl]
                    raw_slices.append(rt)
                    ts = float(re_m[sl].square().mean().sqrt().item()) if per_tile_scale else float(base_sc[eid].item())
                    ts = (ts if ts > 1e-12 else float(base_sc[eid].item())) * mult
                    init_sc.append(ts)
                    norm_slices.append(rt / ts)
                stk = torch.cat(norm_slices, dim=0)
                w, ch = fit_group(trellises[b], stk.unsqueeze(0), fe, block_columns, look_ahead)
                wv = w[0].view(nk, tile_rows, ncols)
                cv = ch[0].view(nk, tile_rows, ncols)
                st, pls = trellis_code.pack_code(wv, cv, b)
                if refine_scale:
                    vals = trellises[b].values(wv, cv)
                    fsc = [ts * optimal_h_scale_factor(raw_slices[k], vals[k] * ts, me) for k, ts in enumerate(init_sc)]
                    sc_t = torch.tensor(fsc, dtype=torch.float32)
                else:
                    sc_t = torch.tensor(init_sc, dtype=torch.float32)
                bk = buckets[b]
                bk["experts"].append(torch.full((nk,), eid, dtype=torch.int32))
                bk["row_starts"].append(tids.cpu().to(torch.int32) * tile_rows)
                bk["starts"].append(st)
                bk["planes"].append(pls)
                bk["scales"].append(sc_t)
        del hm, u_fac

    for b in bit_set:
        bk = buckets[b]
        if not bk["experts"]:
            continue
        extra = {
            "tile_experts": torch.cat(bk["experts"]),
            "tile_row_starts": torch.cat(bk["row_starts"]),
            "scale": torch.cat(bk["scales"]),
        }
        trellis_code.save_packed(trellis_code.cache_directory() / f"{name}.b{b}.safetensors", bk["starts"], bk["planes"], extra)

    dec = matrices.clone()
    trellis_code.decode_layer(name, dec)
    cost = size = 0.0
    for eid in range(n_exp):
        me = moments[eid].to(dev)
        size += cost_of(matrices[eid], torch.zeros_like(matrices[eid]), me).item()
        cost += cost_of(matrices[eid], dec[eid], me).item()
    nbytes = sum(p.stat().st_size for p in trellis_code.packed_files(name))
    return cost, size, nbytes


class FitCut(Cut):
    def __init__(self, arguments: argparse.Namespace, statistics: Statistics) -> None:
        self.arguments = arguments
        self.statistics = statistics
        self.scale_multipliers: dict[int, float] = {}
        if getattr(arguments, "scale_multipliers", ""):
            for tok in arguments.scale_multipliers.split(","):
                k, v = tok.split(":")
                self.scale_multipliers[int(k.strip())] = float(v.strip())

    @torch.no_grad()
    def experts(self, layer: int, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        args = self.arguments
        part = args.part
        mats = gate_up if part == "gate-up" else down
        dev = mats.device
        name = f"layer{layer}.{part}.fit-{args.name}"
        moments = (
            self.statistics.gate_up_moments(layer, dev).cpu()
            if part == "gate-up"
            else self.statistics.down_moments(layer, gate_up).cpu()
        )
        torch.cuda.empty_cache()
        n_exp, _nrows, ncols = mats.shape
        t0 = time.time()

        table_json = json.loads(args.bits_table.read_text()) if args.bits_table else None
        if table_json and "tiles" in table_json:
            t_rows = int(table_json.get("tile_rows", 32))
            t_bits = torch.tensor(table_json["tiles"][f"layer{layer}.{part}"], dtype=torch.int64)
            if not trellis_code.packed_files(name):
                cost, size, stored = fit_row_split_layer(
                    name,
                    mats,
                    moments,
                    t_bits,
                    tile_rows=t_rows,
                    block_columns=args.block,
                    look_ahead=args.look_ahead,
                    scale_multipliers=self.scale_multipliers,
                    per_tile_scale=not getattr(args, "no_per_tile_scale", False),
                    refine_scale=True,
                )
            else:
                dec = torch.empty_like(mats)
                trellis_code.decode_layer(name, dec)
                cost = size = 0.0
                for eid in range(n_exp):
                    me = moments[eid].to(dev)
                    size += cost_of(mats[eid], torch.zeros_like(mats[eid]), me).item()
                    cost += cost_of(mats[eid], dec[eid], me).item()
                stored = sum(p.stat().st_size for p in trellis_code.packed_files(name))
            fb = t_bits.reshape(-1)
            hist = " ".join(f"{b}b:{int((fb == b).sum())}" for b in sorted(set(fb.tolist())))
            print(
                f"{name}: {stored} B ({hist}, mean {fb.float().mean().item():.3f} tiles={t_rows}r), "
                f"fitted {decibels(cost, size):.2f} dB, {time.time() - t0:.0f}s",
                flush=True,
            )
            del moments
            torch.cuda.empty_cache()
            return

        sc = mats.square().mean(dim=(1, 2)).sqrt()
        if args.per_expert or table_json:
            wt = sc.square() * moments.diagonal(dim1=-2, dim2=-1).sum(dim=-1).to(dev)
            wt = torch.where(wt > 0, wt, wt[wt > 0].min())
        if table_json:
            asked = torch.tensor(table_json["experts"][f"layer{layer}.{part}"], device=dev)
            bits_of = whole_bits(asked, wt, args.least, args.most)
        elif args.per_expert:
            bits_of = bits_by_weight(wt, args.bits, args.least, args.most)
        else:
            if args.bits != int(args.bits):
                raise SystemExit("--bits must be integer unless --per-expert is set")
            bits_of = torch.full((n_exp,), int(args.bits), dtype=torch.int64, device=dev)

        if not trellis_code.packed_files(name):
            for b in sorted(set(bits_of.tolist())):
                self.fit_experts(b, torch.where(bits_of == b)[0], mats, moments, sc, name)

        size = cost = 0.0
        for eid, coded in trellis_code.decoded_layer(name, ncols, dev):
            orig = mats[eid]
            me = moments[eid].to(dev)
            size += cost_of(orig, torch.zeros_like(orig), me).item()
            cost += cost_of(orig, coded, me).item()
        hist = " ".join(f"{b}b:{int((bits_of == b).sum())}" for b in sorted(set(bits_of.tolist())))
        stored = sum(p.stat().st_size for p in trellis_code.packed_files(name))
        print(
            f"{name}: {stored} B ({hist}, mean {bits_of.float().mean().item():.3f}), "
            f"fitted {decibels(cost, size):.2f} dB, {time.time() - t0:.0f}s",
            flush=True,
        )
        del moments
        torch.cuda.empty_cache()

    def fit_experts(self, bits: int, chosen: torch.Tensor, matrices: torch.Tensor, moments: torch.Tensor, scale: torch.Tensor, name: str) -> None:
        args = self.arguments
        by_levels = args.code == "levels"
        trellis = None if by_levels else trellis_code.load_trellis(bits, matrices.device)
        eff_sc = scale * float(self.scale_multipliers.get(bits, 1.0))
        ref_sc = eff_sc.clone()
        starts, planes, rscales, orders, nums, all_lvls = [], [], [], [], [], []
        for i0 in range(0, len(chosen), EXPERTS_TOGETHER):
            grp = chosen[i0 : i0 + EXPERTS_TOGETHER]
            tgt = matrices[grp] / eff_sc[grp, None, None]
            hm = moments[grp.cpu()].to(matrices.device)
            if args.order:
                order = hm.diagonal(dim1=-2, dim2=-1).argsort(dim=-1, descending=True)
                tgt = tgt.gather(2, order[:, None, :].expand_as(tgt))
                hm = hm.gather(1, order[:, :, None].expand_as(hm)).gather(2, order[:, None, :].expand_as(hm))
                orders.append(order.to(torch.int16))
            ref_tgt = tgt.clone()
            if by_levels:
                lvls = torch.stack([lloyd_levels(x.reshape(-1)[::LEVELS_SAMPLE_STEP].contiguous(), bits) for x in tgt])
                q = fit_group_levels(lvls, tgt, inverse_factor(hm))
                nums.append(q)
                all_lvls.append(lvls * eff_sc[grp, None])
            else:
                w, ch = fit_group(trellis, tgt, inverse_factor(hm), args.block, args.look_ahead)
                if getattr(args, "refine_scale", False):
                    vals = trellis.values(w, ch)
                    for loc_i, eid in enumerate(grp.tolist()):
                        ref_sc[eid] = eff_sc[eid] * optimal_h_scale_factor(ref_tgt[loc_i], vals[loc_i], hm[loc_i])
                st, pls = trellis_code.pack_code(w, ch, bits)
                starts.append(st)
                planes.append(pls)
            if args.row_scale:
                coded = torch.stack([lvls[k][q[k]] for k in range(len(lvls))]) if by_levels else trellis.values(w, ch)
                cm = coded @ hm
                num_r = (ref_tgt * cm).sum(dim=-1)
                den_r = (coded * cm).sum(dim=-1)
                rscales.append(torch.where(den_r > 0, num_r / den_r, torch.ones_like(den_r)).half())
        extra: dict[str, torch.Tensor] = {"experts": chosen.to(torch.int32)}
        extra.update({"levels": torch.cat(all_lvls)} if by_levels else {"scale": ref_sc[chosen]})
        if args.row_scale:
            extra["row_scale"] = torch.cat(rscales)
        if args.order:
            extra["order"] = torch.cat(orders)
        out_p = trellis_code.cache_directory() / f"{name}.b{bits}.safetensors"
        if by_levels:
            trellis_code.save_levels(out_p, nums, bits, extra)
        else:
            trellis_code.save_packed(out_p, starts, planes, extra)
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description="Hessian-weighted GPTQ Trellis/Lloyd fitter for MoE experts.")
    ap.add_argument("name")
    ap.add_argument("--statistics", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--part", required=True, choices=("gate-up", "down"))
    ap.add_argument("--bits", type=float)
    ap.add_argument("--bits-table", type=Path)
    ap.add_argument("--code", default="trellis", choices=("trellis", "levels"))
    ap.add_argument("--per-expert", action="store_true")
    ap.add_argument("--least", type=int, default=2)
    ap.add_argument("--most", type=int, default=4)
    ap.add_argument("--order", action="store_true")
    ap.add_argument("--row-scale", action="store_true")
    ap.add_argument("--block", type=int, default=BLOCK_COLUMNS)
    ap.add_argument("--look-ahead", type=int, default=LOOK_AHEAD_COLUMNS)
    ap.add_argument("--scale-multipliers", default="")
    ap.add_argument("--refine-scale", action="store_true")
    ap.add_argument("--no-per-tile-scale", action="store_true")
    args = ap.parse_args()
    if (args.bits is None) == (args.bits_table is None):
        raise SystemExit("specify exactly one of --bits or --bits-table")

    ckpt_dir = checkpoint_directory()
    lo, _, hi = args.layers.partition("-")
    experts = StreamedExperts(ckpt_dir, "cuda", FitCut(args, Statistics(args.statistics)))
    for layer in range(int(lo), int(hi or lo) + 1):
        experts.load(layer)
    experts.drop()


if __name__ == "__main__":
    main()

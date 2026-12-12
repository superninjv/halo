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
def polish_trellis_choices_full_h(
    trellis: trellis_code.Trellis,
    targets: torch.Tensor,
    windows: torch.Tensor,
    choice: torch.Tensor,
    moments: torch.Tensor,
    *,
    max_passes: int = 2,
) -> tuple[torch.Tensor, int, float, float]:
    """Zero-byte full-H coordinate sweep over choice bits with Viterbi state path (`plane.0`) held fixed.

    For each expert in the batch ``[n_exp, R, C]``, keeps ``windows`` fixed (preserving exact
    8-bit shift-register path validity) and sweeps columns in descending curvature ``H_jj`` order.
    Changing entry ``(r, j)`` from ``q`` to ``q + delta`` changes the exact full-H loss by
    ``delta^2 * H_jj - 2 * delta * ((W - Q) @ H)[r, j]``. Only accepts strictly improving flips
    and reverts any expert whose total decoded H-loss did not strictly improve.

    Returns ``(polished_choice [n_exp, R, C], total_flips, before_cost, after_cost)``.
    """
    n_exp, nrows, ncols = targets.shape
    if trellis.table.shape[1] <= 1 or max_passes <= 0:
        return choice, 0, 0.0, 0.0

    dev = targets.device
    table = trellis.table.to(device=dev, dtype=torch.float32)
    w_f = targets.float()
    cur_ch = choice.clone()

    # Symmetrize and scale each expert's Hessian to O(1) diagonal for well-conditioned fp32 updates.
    h_sym = 0.5 * (moments.float() + moments.float().transpose(-1, -2))
    diag = h_sym.diagonal(dim1=-2, dim2=-1)
    h_scale = diag.mean(dim=-1, keepdim=True).clamp(min=1e-12)
    h_norm = h_sym / h_scale.unsqueeze(-1)  # [n_exp, C, C]
    diag_norm = h_norm.diagonal(dim1=-2, dim2=-1)  # [n_exp, C]

    q_orig = table[windows, choice]
    orig_costs = torch.empty(n_exp, dtype=torch.float64, device=dev)
    for e in range(n_exp):
        orig_costs[e] = cost_of(w_f[e], q_orig[e], h_sym[e]).double()

    # Sweep columns in blocks of 64 by descending mean normalized curvature across the batch.
    # Inside each block, updates stay inside a small [n_exp, R, B] slice with ZERO per-column
    # host syncs, followed by one batched GEMM updating the remaining columns of G.
    col_order_t = torch.argsort(diag_norm.mean(dim=0), descending=True)
    col_order_list = col_order_t.tolist()
    e_idx = torch.arange(n_exp, device=dev)[:, None]
    r_idx = torch.arange(nrows, device=dev)[None, :]
    total_flips = 0
    block_cols = 64

    for _ in range(max_passes):
        q = table[windows, cur_ch]
        g = torch.bmm(w_f - q, h_norm)  # [n_exp, R, C] = (W - Q) @ H_norm
        pass_flips_t = torch.zeros((), dtype=torch.int64, device=dev)

        for b0 in range(0, ncols, block_cols):
            b1 = min(b0 + block_cols, ncols)
            blk_idx = col_order_t[b0:b1]  # [B]
            blk_list = col_order_list[b0:b1]
            blk_len = len(blk_list)
            # Local [n_exp, R, B] gradient slice and [n_exp, B, B] Hessian submatrix.
            g_blk = g.index_select(2, blk_idx).clone()
            h_blk_rows = h_norm.index_select(1, blk_idx)  # [n_exp, B, C]
            h_blk_local = h_blk_rows.index_select(2, blk_idx)  # [n_exp, B, B]
            dq_blk = torch.zeros((n_exp, nrows, blk_len), dtype=torch.float32, device=dev)

            for loc_j, j in enumerate(blk_list):
                h_jj = diag_norm[:, j]  # [n_exp]
                active_e = h_jj > 1e-12
                cands = table[windows[:, :, j]]  # [n_exp, R, M]
                q_j = q[:, :, j]  # [n_exp, R]
                delta = cands - q_j.unsqueeze(-1)  # [n_exp, R, M]
                g_j = g_blk[:, :, loc_j].unsqueeze(-1)  # [n_exp, R, 1]
                lc = delta.square() * h_jj[:, None, None] - 2.0 * delta * g_j
                best_c = lc.argmin(dim=-1)  # [n_exp, R]
                best_lc = lc[e_idx, r_idx, best_c]
                improve = active_e[:, None] & (best_lc < -1e-10) & (best_c != cur_ch[:, :, j])
                best_val = cands[e_idx, r_idx, best_c]
                dq = torch.where(improve, best_val - q_j, torch.zeros_like(q_j))
                cur_ch[:, :, j] = torch.where(improve, best_c, cur_ch[:, :, j])
                q[:, :, j].add_(dq)
                dq_blk[:, :, loc_j] = dq
                g_blk.addcmul_(dq.unsqueeze(-1), h_blk_local[:, loc_j : loc_j + 1, :], value=-1.0)
                pass_flips_t.add_(improve.sum())

            # Single batched GEMM propagating all block updates to all columns of G.
            g.baddbmm_(dq_blk, h_blk_rows, beta=1.0, alpha=-1.0)

        pass_flips = int(pass_flips_t.item())
        total_flips += pass_flips
        if pass_flips == 0:
            break

    # Safety gate: keep polished choices ONLY for experts whose exact full-H loss strictly improved.
    q_new = table[windows, cur_ch]
    final_costs = orig_costs.clone()
    for e in range(n_exp):
        nc = cost_of(w_f[e], q_new[e], h_sym[e]).double()
        if bool(torch.isfinite(nc).item()) and float(nc.item()) < float(orig_costs[e].item()):
            final_costs[e] = nc
        else:
            cur_ch[e] = choice[e]

    return cur_ch, total_flips, float(orig_costs.sum().item()), float(final_costs.sum().item())


@torch.no_grad()
def refine_selected_pack(
    *,
    src_tag: str,
    dst_tag: str,
    statistics_name: str,
    polish_choices: bool = False,
    polish_passes: int = 1,
    refine_scale: bool = True,
    device: str = "cuda",
) -> dict[str, float | int | str | bool]:
    """Zero-byte post-assembly refinement operating ONLY on the 6,144 selected experts of ``fit-{src_tag}``.

    Reads packed whole-expert shards ``layer{l}.{part}.fit-{src_tag}.b{b}.safetensors``, runs
    optional fixed-path full-H choice polish (`polish_choices=True`) and/or closed-form per-expert
    H-optimal scalar refinement (`refine_scale=True`), and writes a standalone ``fit-{dst_tag}``
    pack preserving exact whole-expert schema and ``table_sha256`` metadata without mutating
    either ``src_tag`` or the canonical uniform banks ``v2..v5``.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    from cut.streamed import CHECKPOINT_FILE, TEXT_PREFIX, _unpack_batch, cap_card_memory
    from reference import expert_formats
    from reference.model import ExpertLayer

    if src_tag == dst_tag:
        raise ValueError("Refusing in-place overwrite: src_tag and dst_tag must differ")
    if not polish_choices and not refine_scale:
        raise ValueError("refine_selected_pack requires at least one of polish_choices or refine_scale")
    t0 = time.time()
    dev = torch.device(device)
    if dev.type == "cuda":
        cap_card_memory()
    ckpt_dir = checkpoint_directory()
    ckpt_path = ckpt_dir / CHECKPOINT_FILE
    cfg = read_text_config(ckpt_dir)
    stats = Statistics(statistics_name)
    cache_dir = trellis_code.cache_directory()
    byte_table = expert_formats.nvfp4_byte_table(dev)
    shifts = torch.tensor(trellis_code._UNPACK_SHIFTS, dtype=torch.uint8, device=dev)

    with safe_open(ckpt_path, framework="pt", device="cpu") as sf:
        all_keys = [k for k in sf.keys() if ".mlp.experts." in k]

    trellises = {b: trellis_code.load_trellis(b, dev) for b in (2, 3, 4, 5)}
    table_shas = {b: trellis_code.table_hash(trellises[b].table) for b in (2, 3, 4, 5)}

    total_experts = 0
    improved_experts = 0
    total_flips = 0
    total_before = 0.0
    total_after = 0.0
    files_written = 0

    for layer in range(cfg.num_layers):
        prefix = f"{TEXT_PREFIX}layers.{layer}.mlp.experts."
        with safe_open(ckpt_path, framework="pt", device="cpu") as sf:
            packed = {k[len(prefix) :]: sf.get_tensor(k).to(dev) for k in all_keys if k.startswith(prefix)}
        helper = ExpertLayer(packed, byte_table)
        orig_gu: torch.Tensor | None = None

        for part, key in (("gate-up", "w13"), ("down", "w2")):
            w0 = helper.unpack(key, 0)
            orig = torch.empty((cfg.experts, *w0.shape), dtype=torch.float32, device=dev)
            for s0 in range(0, cfg.experts, 16):
                s1 = min(s0 + 16, cfg.experts)
                orig[s0:s1] = _unpack_batch(helper, key, s0, s1)
            if part == "gate-up":
                moments_cpu = stats.gate_up_moments(layer, dev).cpu()
                orig_gu = orig
            else:
                assert orig_gu is not None
                moments_cpu = stats.down_moments(layer, orig_gu).cpu()
                del orig_gu
                orig_gu = None

            dst_stem = f"layer{layer}.{part}.fit-{dst_tag}"
            for stale in cache_dir.glob(f"{dst_stem}.b*.safetensors"):
                stale.unlink()
            shadow = cache_dir / f"layer{layer}.{part}.fit-{src_tag}.safetensors"
            if shadow.exists():
                raise RuntimeError(f"Refusing shadow single-file pack: {shadow}")

            ncols = int(orig.shape[-1])
            seen_eids: set[int] = set()
            for b in (2, 3, 4, 5):
                src_p = cache_dir / f"layer{layer}.{part}.fit-{src_tag}.b{b}.safetensors"
                if not src_p.is_file():
                    continue
                with safe_open(src_p, framework="pt", device="cpu") as sf:
                    keys = set(sf.keys())
                    meta = dict(sf.metadata() or {})
                expected_keys = {"experts", "scale", "start_state", *(f"plane.{p}" for p in range(b))}
                if keys != expected_keys:
                    raise RuntimeError(
                        f"Refusing non-production shard {src_p.name}: keys={sorted(keys)} != {sorted(expected_keys)}"
                    )
                if meta.get("table_sha256") != table_shas[b]:
                    raise RuntimeError(f"{src_p.name}: table_sha256 mismatch vs trellis-table-{b}bit")

                sd = load_file(src_p)
                eids_t = sd["experts"].to(torch.int64)
                eids = eids_t.tolist()
                for ei in eids:
                    if ei in seen_eids or not (0 <= ei < cfg.experts):
                        raise RuntimeError(f"{src_p.name}: duplicate or invalid expert id {ei}")
                    seen_eids.add(ei)
                n_e = len(eids)
                sc_orig = sd["scale"].float().clone()
                sc_out = sc_orig.clone()
                starts_out = sd["start_state"].clone()
                planes_out = [sd[f"plane.{p}"].clone() for p in range(b)]

                tr = trellises[b]
                for i0 in range(0, n_e, EXPERTS_TOGETHER):
                    i1 = min(i0 + EXPERTS_TOGETHER, n_e)
                    grp_e = eids[i0:i1]
                    grp_t = torch.tensor(grp_e, dtype=torch.int64, device=dev)
                    hm = moments_cpu[grp_e].to(dev)
                    orig_blk = orig[grp_t]  # [B, R, C]
                    sc_blk = sc_orig[i0:i1].to(dev)  # [B]

                    p0 = trellis_code.unpack_bits_device(sd["plane.0"][i0:i1].to(dev), ncols, shifts)
                    st_blk = sd["start_state"][i0:i1].to(dev)
                    win = trellis_code.windows_from_path(st_blk, p0, tr.state_bits)
                    ch = torch.zeros_like(win)
                    for p_i in range(1, b):
                        ch |= trellis_code.unpack_bits_device(sd[f"plane.{p_i}"][i0:i1].to(dev), ncols, shifts).to(torch.int64) << (p_i - 1)

                    vals_before = tr.values(win, ch)
                    cost_before = [cost_of(orig_blk[k], vals_before[k] * sc_blk[k], hm[k]).double().item() for k in range(i1 - i0)]

                    ch_cand = ch
                    if polish_choices and b > 1:
                        safe_sc = torch.where(sc_blk.abs() > 1e-12, sc_blk, torch.ones_like(sc_blk))
                        norm_tgt = orig_blk / safe_sc[:, None, None]
                        ch_cand, n_flips, _, _ = polish_trellis_choices_full_h(
                            tr, norm_tgt, win, ch, hm, max_passes=polish_passes
                        )
                        total_flips += n_flips

                    vals_cand = tr.values(win, ch_cand)
                    sc_cand = sc_blk.clone()
                    if refine_scale:
                        for k in range(i1 - i0):
                            fac = optimal_h_scale_factor(orig_blk[k], vals_cand[k] * sc_blk[k], hm[k])
                            if math.isfinite(fac) and fac > 0.0:
                                sc_cand[k] = sc_blk[k] * fac

                    keep_mask = torch.zeros(i1 - i0, dtype=torch.bool)
                    for k in range(i1 - i0):
                        c_bef = cost_before[k]
                        c_aft = cost_of(orig_blk[k], vals_cand[k] * sc_cand[k], hm[k]).double().item()
                        total_before += c_bef
                        total_experts += 1
                        if math.isfinite(c_aft) and c_aft < c_bef:
                            keep_mask[k] = True
                            sc_out[i0 + k] = sc_cand[k].cpu()
                            total_after += c_aft
                            improved_experts += 1
                        else:
                            total_after += c_bef

                    if polish_choices and bool(keep_mask.any().item()):
                        km_dev = keep_mask.to(dev)
                        final_ch = torch.where(km_dev[:, None, None], ch_cand, ch)
                        st_new, pls_new = trellis_code.pack_code(win, final_ch, b)
                        starts_out[i0:i1] = st_new.cpu()
                        for p_i in range(b):
                            planes_out[p_i][i0:i1] = pls_new[p_i].cpu()

                payload: dict[str, torch.Tensor] = {
                    "experts": sd["experts"].to(torch.int32).contiguous(),
                    "scale": sc_out.to(torch.float32).contiguous(),
                    "start_state": starts_out.to(torch.uint8).contiguous(),
                }
                for p_i in range(b):
                    payload[f"plane.{p_i}"] = planes_out[p_i].to(torch.uint8).contiguous()
                dst_p = cache_dir / f"{dst_stem}.b{b}.safetensors"
                tmp_p = dst_p.with_suffix(".partial")
                save_file(payload, tmp_p, metadata={"table_sha256": table_shas[b]})
                tmp_p.rename(dst_p)
                files_written += 1

            if len(seen_eids) != cfg.experts:
                raise RuntimeError(
                    f"layer{layer}.{part}.fit-{src_tag}: covered {len(seen_eids)} != {cfg.experts} experts"
                )
            del moments_cpu
            if part == "down":
                del orig
        del packed, helper
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    rel_drop = 100.0 * (total_before - total_after) / max(total_before, 1e-30)
    report: dict[str, float | int | str | bool] = {
        "schema": "selected_pack_refinement.v1",
        "src_tag": src_tag,
        "dst_tag": dst_tag,
        "polish_choices": bool(polish_choices),
        "polish_passes": int(polish_passes) if polish_choices else 0,
        "refine_scale": bool(refine_scale),
        "total_experts": total_experts,
        "improved_experts": improved_experts,
        "total_flips": total_flips,
        "h_loss_drop_pct": round(rel_drop, 4),
        "files_written": files_written,
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"[refine_selected_pack] {src_tag} -> {dst_tag} (polish={polish_choices}, refine_scale={refine_scale}): "
        f"{improved_experts}/{total_experts} improved, flips={total_flips:,}, H-loss {rel_drop:+.3f}% ({report['seconds']:.1f}s)",
        flush=True,
    )
    return report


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
                if getattr(args, "polish_choices", False) and bits > 1:
                    ch, _, _, _ = polish_trellis_choices_full_h(
                        trellis,
                        ref_tgt,
                        w,
                        ch,
                        hm,
                        max_passes=int(getattr(args, "polish_passes", 2)),
                    )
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
    ap.add_argument("--layers", default=None)
    ap.add_argument("--part", default=None, choices=("gate-up", "down"))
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
    ap.add_argument("--polish-choices", action="store_true", help="run zero-byte full-H fixed-path choice-bit coordinate sweep after Viterbi")
    ap.add_argument("--polish-passes", type=int, default=1, help="max full-H choice-bit sweep passes (default 1)")
    ap.add_argument("--refine-selected-from", default="", help="if set, refine ONLY selected shards of fit-SRC into fit-NAME instead of fitting from scratch")
    ap.add_argument("--out-report", type=Path, default=None, help="optional JSON report path for --refine-selected-from")
    ap.add_argument("--no-per-tile-scale", action="store_true")
    args = ap.parse_args()
    if args.refine_selected_from:
        rep = refine_selected_pack(
            src_tag=args.refine_selected_from,
            dst_tag=args.name,
            statistics_name=args.statistics,
            polish_choices=bool(args.polish_choices),
            polish_passes=int(args.polish_passes),
            refine_scale=bool(args.refine_scale),
        )
        if args.out_report is not None:
            args.out_report.parent.mkdir(parents=True, exist_ok=True)
            args.out_report.write_text(json.dumps(rep, indent=1) + "\n")
        return
    if not args.layers or not args.part:
        raise SystemExit("specify --layers and --part (or use --refine-selected-from)")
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

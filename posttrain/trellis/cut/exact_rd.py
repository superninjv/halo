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
import functools
import json
import math
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from cut import trellis as trellis_code
from cut.fit import cost_of, decibels
from cut.statistics import Statistics
from cut.streamed import CHECKPOINT_FILE, TEXT_PREFIX, _unpack_batch, checkpoint_directory
from reference import expert_formats
from reference.config import read_text_config
from reference.model import ExpertLayer
from safetensors import safe_open
from safetensors.torch import load_file, save_file


@torch.no_grad()
def cmd_measure(args):
    device = torch.device("cuda")
    stats = Statistics(args.statistics)
    config = read_text_config(checkpoint_directory())
    ckpt = checkpoint_directory() / CHECKPOINT_FILE
    byte_table = expert_formats.nvfp4_byte_table(device)
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        all_keys = [k for k in f.keys() if ".mlp.experts." in k]  # noqa: SIM118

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
    for (b0, d0), (b1, d1) in zip(hull, hull[1:], strict=False):
        span = b1 - b0
        if all(b in allowed_set for b in range(b0, b1 + 1)):
            per_bit = (d0 - d1) / span
            for k in range(span):
                steps.append((b0 + k, b0 + k + 1, per_bit))
        else:
            steps.append((b0, b1, d0 - d1))
    return steps


_INF_I64: int = 1 << 62
_MAX_I64_SUM: int = (1 << 61) - 1


def _float_to_exact_dyadic(v: float) -> tuple[int, int] | None:
    """Return exact ``(odd_mantissa, exp2)`` with ``v == odd_mantissa * 2**exp2``, or None if zero."""
    num, den = float(v).as_integer_ratio()
    if num == 0:
        return None
    q = den.bit_length() - 1
    tz = (num & -num).bit_length() - 1
    return (num >> tz), (tz - q)


def _dyadic_mul(a: tuple[int, int] | None, b: tuple[int, int] | None) -> tuple[int, int] | None:
    """Exact dyadic product of two ``(odd_mantissa, exp2)`` numbers."""
    if a is None or b is None:
        return None
    m = a[0] * b[0]
    if m == 0:
        return None
    tz = (m & -m).bit_length() - 1
    return (m >> tz), (a[1] + b[1] + tz)


def _dyadic_to_float_shifted(d: tuple[int, int] | None, exp_shift: int = 0) -> float:
    """Safely convert ``odd_m * 2**(exp2 + exp_shift)`` to float64 without OverflowError."""
    if d is None:
        return 0.0
    m, e = d
    tot_e = e + exp_shift
    bl = abs(m).bit_length()
    if bl > 54:
        shift = bl - 54
        m = m >> shift
        tot_e += shift
    if tot_e > 1024:
        return math.copysign(float("inf"), m)
    if tot_e < -1150:
        return 0.0
    return math.ldexp(float(m), tot_e)


def _exact_dyadic_rows(raw_rows: list[list[float]]) -> tuple[list[list[int]], int]:
    """Convert raw float64 values directly to exact common-exponent integers (zero float rounding)."""
    parsed: list[list[tuple[int, int] | None]] = []
    e_min: int | None = None
    for row in raw_rows:
        p_row: list[tuple[int, int] | None] = []
        for v in row:
            d = _float_to_exact_dyadic(v)
            if d is not None and (e_min is None or d[1] < e_min):
                e_min = d[1]
            p_row.append(d)
        parsed.append(p_row)
    if e_min is None:
        return [[0 for _ in row] for row in raw_rows], 0
    return [[0 if d is None else (d[0] << (d[1] - e_min)) for d in p_row] for p_row in parsed], e_min


def _exact_dyadic_lincomb_rows(
    d_rows: list[list[float]],
    r_rows: list[list[float]] | None = None,
    mu_dyadic: tuple[int, int] | None = None,
) -> tuple[list[list[int]], int]:
    """Convert raw ``D[i][j] + mu * R[i][j]`` directly into exact common-exponent integers.

    Guarantees ``D[i][j] + mu * R[i][j] == int_rows[i][j] * (2 ** e_min)`` bit-for-bit with
    ZERO intermediate float64 multiply-add, shift, or scaling rounding.
    """
    if r_rows is None or mu_dyadic is None:
        return _exact_dyadic_rows(d_rows)
    parsed_d: list[list[tuple[int, int] | None]] = []
    parsed_mr: list[list[tuple[int, int] | None]] = []
    e_min: int | None = None
    for row_d, row_r in zip(d_rows, r_rows, strict=True):
        pd_row: list[tuple[int, int] | None] = []
        pmr_row: list[tuple[int, int] | None] = []
        for vd, vr in zip(row_d, row_r, strict=True):
            dd = _float_to_exact_dyadic(vd)
            if dd is not None and (e_min is None or dd[1] < e_min):
                e_min = dd[1]
            dmr = _dyadic_mul(mu_dyadic, _float_to_exact_dyadic(vr))
            if dmr is not None and (e_min is None or dmr[1] < e_min):
                e_min = dmr[1]
            pd_row.append(dd)
            pmr_row.append(dmr)
        parsed_d.append(pd_row)
        parsed_mr.append(pmr_row)
    if e_min is None:
        return [[0 for _ in row] for row in d_rows], 0
    return [
        [
            (0 if dd is None else (dd[0] << (dd[1] - e_min)))
            + (0 if dmr is None else (dmr[0] << (dmr[1] - e_min)))
            for dd, dmr in zip(pd_row, pmr_row, strict=True)
        ]
        for pd_row, pmr_row in zip(parsed_d, parsed_mr, strict=True)
    ], e_min


def _exact_dyadic_sum_cmp(vals: list[float], limit: int | float | Fraction) -> int:
    """Exact real-number comparison of ``sum(vals)`` vs ``limit``: -1 (<), 0 (==), +1 (>)."""
    if isinstance(limit, Fraction):
        if limit.denominator == 1 and all(v.is_integer() for v in vals):
            s_i = sum(int(v) for v in vals)
            l_i = limit.numerator
            return -1 if s_i < l_i else (1 if s_i > l_i else 0)
        s_f = sum((Fraction(v) for v in vals), Fraction(0))
        return -1 if s_f < limit else (1 if s_f > limit else 0)
    if isinstance(limit, int):
        if all(v.is_integer() for v in vals):
            s_i = sum(int(v) for v in vals)
            return -1 if s_i < limit else (1 if s_i > limit else 0)
        s_f = sum((Fraction(v) for v in vals), Fraction(0))
        l_f = Fraction(limit)
        return -1 if s_f < l_f else (1 if s_f > l_f else 0)
    limit_f = float(limit)
    if limit_f.is_integer() and all(v.is_integer() for v in vals):
        s_i = sum(int(v) for v in vals)
        l_i = int(limit_f)
        return -1 if s_i < l_i else (1 if s_i > l_i else 0)
    rows, _ = _exact_dyadic_rows([vals, [limit_f]])
    s_i = sum(rows[0])
    l_i = rows[1][0]
    return -1 if s_i < l_i else (1 if s_i > l_i else 0)


def _exact_dyadic_diff_sign(
    d_a: list[float],
    d_b: list[float],
    *,
    r_a: list[float] | None = None,
    r_b: list[float] | None = None,
    mu_dyadic: tuple[int, int] | None = None,
) -> int:
    """Exact real-number sign of ``sum(d_a + mu*r_a) - sum(d_b + mu*r_b)``: -1 (<0), 0 (==0), +1 (>0)."""
    if not d_a and not d_b:
        return 0
    if r_a is not None and r_b is not None and mu_dyadic is not None:
        rows, _ = _exact_dyadic_lincomb_rows([d_a, d_b], [r_a, r_b], mu_dyadic)
    else:
        rows, _ = _exact_dyadic_rows([d_a, d_b])
    diff = sum(rows[0]) - sum(rows[1])
    return -1 if diff < 0 else (1 if diff > 0 else 0)


def _exact_int_sum(arr: np.ndarray) -> int:
    """Exact arbitrary-precision Python int sum of an integer numpy array (immune to int64 overflow)."""
    return sum(int(x) for x in arr.tolist())


def _cmp_slope_desc(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Exact integer descending comparison of positive slopes ``a[0]/a[1]`` vs ``b[0]/b[1]``."""
    lhs = a[0] * b[1]
    rhs = b[0] * a[1]
    return -1 if lhs > rhs else (1 if lhs < rhs else 0)


def _monge_min_plus_conv_i64(a: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(L log L) int64 divide-and-conquer min-plus convolution of A[0..L] with convex P[0..M].

    All reachable entries satisfy ``<= 0`` and ``sum_abs <= _MAX_I64_SUM`` so overflow is impossible;
    unreachable states are represented by ``_INF_I64``.
    """
    n_len = int(a.shape[0])
    m_max = int(p.shape[0]) - 1
    b = np.full(n_len, _INF_I64, dtype=np.int64)
    pick_m = np.zeros(n_len, dtype=np.int32)
    if n_len == 0:
        return b, pick_m
    if m_max <= 0:
        return a.copy(), pick_m
    if a[0] <= 0 and bool((a[1:] > 0).all()):
        lim = min(n_len, m_max + 1)
        b[:lim] = a[0] + p[:lim]
        pick_m[:lim] = np.arange(lim, dtype=np.int32)
        return b, pick_m

    p_rev = np.ascontiguousarray(p[::-1])
    if n_len * min(n_len, m_max + 1) <= 32_768:
        for j in range(n_len):
            lo = max(0, j - m_max)
            a_sl = a[lo : j + 1]
            valid = a_sl <= 0
            if not bool(valid.any()):
                continue
            vals = np.where(valid, a_sl + p_rev[m_max - j + lo : m_max + 1], _INF_I64)
            rel = int(np.argmin(vals))
            b[j] = vals[rel]
            pick_m[j] = j - (lo + rel)
        return b, pick_m

    stack: list[tuple[int, int, int, int]] = [(0, n_len - 1, 0, n_len - 1)]
    while stack:
        j_lo, j_hi, k_lo, k_hi = stack.pop()
        if j_lo > j_hi or k_lo > k_hi:
            continue
        mid = (j_lo + j_hi) // 2
        lo = max(k_lo, mid - m_max)
        hi = min(k_hi, mid)
        if lo > hi:
            if mid + 1 <= j_hi:
                stack.append((mid + 1, j_hi, max(k_lo, mid + 1 - m_max), k_hi))
            if j_lo <= mid - 1:
                stack.append((j_lo, mid - 1, k_lo, min(k_hi, mid - 1)))
            continue
        a_sl = a[lo : hi + 1]
        valid = a_sl <= 0
        if bool(valid.any()):
            vals = np.where(valid, a_sl + p_rev[m_max - mid + lo : m_max - mid + hi + 1], _INF_I64)
            rel = int(np.argmin(vals))
            best_k = lo + rel
            b[mid] = vals[rel]
            pick_m[mid] = mid - best_k
            if mid + 1 <= j_hi:
                stack.append((mid + 1, j_hi, best_k, k_hi))
            if j_lo <= mid - 1:
                stack.append((j_lo, mid - 1, k_lo, best_k))
        else:
            if mid + 1 <= j_hi and hi + 1 <= k_hi:
                stack.append((mid + 1, j_hi, hi + 1, k_hi))
            if j_lo <= mid - 1 and k_lo <= lo - 1:
                stack.append((j_lo, mid - 1, k_lo, lo - 1))
    return b, pick_m


def _monge_min_plus_conv_int(a: list[int | None], p: list[int]) -> tuple[list[int | None], list[int]]:
    """Bit-exact arbitrary-precision Python int O(L log L) Monge min-plus convolution."""
    n_len = len(a)
    m_max = len(p) - 1
    b: list[int | None] = [None] * n_len
    pick_m = [0] * n_len
    if n_len == 0:
        return b, pick_m
    if m_max <= 0:
        return list(a), pick_m
    if a[0] is not None and all(x is None for x in a[1:]):
        a0 = a[0]
        lim = min(n_len, m_max + 1)
        for j in range(lim):
            b[j] = a0 + p[j]
            pick_m[j] = j
        return b, pick_m

    stack: list[tuple[int, int, int, int]] = [(0, n_len - 1, 0, n_len - 1)]
    while stack:
        j_lo, j_hi, k_lo, k_hi = stack.pop()
        if j_lo > j_hi or k_lo > k_hi:
            continue
        mid = (j_lo + j_hi) // 2
        lo = max(k_lo, mid - m_max)
        hi = min(k_hi, mid)
        if lo > hi:
            if mid + 1 <= j_hi:
                stack.append((mid + 1, j_hi, max(k_lo, mid + 1 - m_max), k_hi))
            if j_lo <= mid - 1:
                stack.append((j_lo, mid - 1, k_lo, min(k_hi, mid - 1)))
            continue
        best_v: int | None = None
        best_k = -1
        for k in range(lo, hi + 1):
            ak = a[k]
            if ak is None:
                continue
            cand = ak + p[mid - k]
            if best_v is None or cand < best_v:
                best_v = cand
                best_k = k
        if best_v is not None:
            b[mid] = best_v
            pick_m[mid] = mid - best_k
            if mid + 1 <= j_hi:
                stack.append((mid + 1, j_hi, best_k, k_hi))
            if j_lo <= mid - 1:
                stack.append((j_lo, mid - 1, k_lo, best_k))
        else:
            if mid + 1 <= j_hi and hi + 1 <= k_hi:
                stack.append((mid + 1, j_hi, hi + 1, k_hi))
            if j_lo <= mid - 1 and k_lo <= lo - 1:
                stack.append((j_lo, mid - 1, k_lo, lo - 1))
    return b, pick_m


def _exact_i64_direct_dp_table(
    opt_u: list[list[int]],
    opt_dv: list[list[int]],
    cap: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Vectorized exact int64 direct DP (caller guarantees ``sum_abs <= _MAX_I64_SUM``)."""
    dp = np.full(cap + 1, _INF_I64, dtype=np.int64)
    dp[0] = 0
    back_rows: list[np.ndarray] = []
    for us, dvs in zip(opt_u, opt_dv, strict=True):
        best = np.full(cap + 1, _INF_I64, dtype=np.int64)
        n_o = len(us)
        bc = np.zeros(cap + 1, dtype=np.uint8 if n_o <= 255 else np.int32)
        for oi, (u, v_i) in enumerate(zip(us, dvs, strict=True)):
            if u > cap:
                continue
            src = dp[: cap + 1 - u]
            valid = src <= 0
            cand = np.where(valid, src + v_i, _INF_I64)
            sl = best[u:]
            better = valid & (cand < sl)
            sl[better] = cand[better]
            bc[u:][better] = oi
        dp = best
        back_rows.append(bc)
    return dp, back_rows


def _exact_int_direct_dp_table(
    opt_u: list[list[int]],
    opt_dv: list[list[int]],
    cap: int,
) -> tuple[list[int | None], list[list[int]]]:
    """Bit-exact arbitrary-precision Python int direct DP table."""
    dp: list[int | None] = [None] * (cap + 1)
    dp[0] = 0
    back_rows: list[list[int]] = []
    for us, dvs in zip(opt_u, opt_dv, strict=True):
        best: list[int | None] = [None] * (cap + 1)
        bc = [0] * (cap + 1)
        for oi, (u, v_i) in enumerate(zip(us, dvs, strict=True)):
            if u > cap:
                continue
            for prev_u in range(cap + 1 - u):
                prev_v = dp[prev_u]
                if prev_v is None:
                    continue
                cand = prev_v + v_i
                tgt = prev_u + u
                cur_b = best[tgt]
                if cur_b is None or cand < cur_b:
                    best[tgt] = cand
                    bc[tgt] = oi
        dp = best
        back_rows.append(bc)
    return dp, back_rows


def _solve_active_mckp_bnb_exact(
    opt_u: list[list[int]],
    opt_dv_int: list[list[int]],
    opt_tag: list[list[int]],
    cap: int,
    init_sol: np.ndarray,
    *,
    max_nodes: int = 250_000,
) -> tuple[np.ndarray, bool]:
    """Pure exact arbitrary-precision integer iterative Branch-and-Bound (zero floats, zero recursion).

    Every option delta, convex hull check, slope comparison, and fractional LP lower bound
    (``(dv_seg * rem) // du_seg``, exact mathematical floor for ``dv_seg < 0``) executes in exact
    Python integer arithmetic — immune to float64 rounding, ``OverflowError``, and ``RecursionError``.
    """
    n_act = len(opt_u)
    base_c = np.asarray([tags[0] for tags in opt_tag], dtype=np.int64)

    # Steepest exact positive slope (-dv / du) per item for branching order.
    item_steepest: list[tuple[int, int]] = []
    for i in range(n_act):
        best_num, best_den = 0, 1
        for u_v, dv_i in zip(opt_u[i][1:], opt_dv_int[i][1:], strict=True):
            if u_v > 0 and dv_i < 0:
                num = -dv_i
                if num * best_den > best_num * u_v:
                    best_num, best_den = num, u_v
        item_steepest.append((best_num, best_den))

    order = sorted(
        range(n_act),
        key=functools.cmp_to_key(lambda a, b: _cmp_slope_desc(item_steepest[a], item_steepest[b])),
    )

    # Branch highest-gain options first per ordered item: (du_v, dv_int, c_idx).
    ord_branches: list[list[tuple[int, int, int]]] = []
    # Exact integer lower-convex-hull segments: (neg_dv_seg, du_seg, pos, dv_seg).
    all_segs_raw: list[tuple[int, int, int, int]] = []
    for pos, orig_i in enumerate(order):
        us = opt_u[orig_i]
        dvs = opt_dv_int[orig_i]
        tags = opt_tag[orig_i]
        ord_branches.append(list(reversed(list(zip(us, dvs, tags, strict=True)))))
        hull: list[tuple[int, int]] = [(0, 0)]
        for u_v, dv_i in zip(us[1:], dvs[1:], strict=True):
            if u_v > cap:
                continue
            while len(hull) >= 2:
                u0, v0 = hull[-2]
                u1, v1 = hull[-1]
                if (v1 - v0) * (u_v - u1) >= (dv_i - v1) * (u1 - u0):
                    hull.pop()
                else:
                    break
            hull.append((u_v, dv_i))
        for (u0, v0), (u1, v1) in zip(hull, hull[1:], strict=False):
            du_seg = u1 - u0
            dv_seg = v1 - v0
            if du_seg > 0 and dv_seg < 0:
                all_segs_raw.append((-dv_seg, du_seg, pos, dv_seg))

    all_segs_raw.sort(key=functools.cmp_to_key(lambda a, b: _cmp_slope_desc((a[0], a[1]), (b[0], b[1]))))
    all_segs = [(pos, du_seg, dv_seg) for _, du_seg, pos, dv_seg in all_segs_raw]

    # Seed exact integer incumbent from init_sol.
    best_sol = init_sol.copy()
    best_rel_int = 0
    for pos, orig_i in enumerate(order):
        chosen_c = int(init_sol[orig_i])
        matched = False
        for _, dv_i, c_idx in ord_branches[pos]:
            if c_idx == chosen_c:
                best_rel_int += dv_i
                matched = True
                break
        if not matched:
            raise RuntimeError(f"Internal B&B invariant violated: init_sol[{orig_i}]={chosen_c} not in kept options")

    cur_choice = base_c.copy()

    # Explicit iterative DFS stack: [pos, rem_u, cur_rel_int, branch_cursor]
    nodes = 0
    work_ops = 0
    max_work = 15_000_000
    aborted = False
    stack: list[list[int]] = [[0, cap, 0, 0]]
    while stack:
        frame = stack[-1]
        pos, rem_u, cur_rel_int, b_idx = frame
        if b_idx == 0:
            nodes += 1
            if nodes > max_nodes or work_ops > max_work:
                aborted = True
                break
            if pos == n_act:
                if cur_rel_int < best_rel_int:
                    best_rel_int = cur_rel_int
                    best_sol = cur_choice.copy()
                stack.pop()
                continue
            rem_lb = rem_u
            acc_lb = 0
            if rem_lb > 0:
                for seg_pos, du_seg, dv_seg in all_segs:
                    work_ops += 1
                    if seg_pos < pos:
                        continue
                    if du_seg <= rem_lb:
                        acc_lb += dv_seg
                        rem_lb -= du_seg
                        if rem_lb == 0:
                            break
                    else:
                        acc_lb += (dv_seg * rem_lb) // du_seg
                        break
            if cur_rel_int + acc_lb >= best_rel_int:
                stack.pop()
                continue

        branches = ord_branches[pos]
        pushed = False
        while b_idx < len(branches):
            du_v, dv_i, c_idx = branches[b_idx]
            b_idx += 1
            if du_v <= rem_u:
                frame[3] = b_idx
                cur_choice[order[pos]] = c_idx
                stack.append([pos + 1, rem_u - du_v, cur_rel_int + dv_i, 0])
                pushed = True
                break
        if not pushed:
            stack.pop()

    return best_sol, not aborted


def _solve_active_mckp_dp_exact(
    opt_u: list[list[int]],
    opt_dv_int: list[list[int]],
    opt_tag: list[list[int]],
    cap: int,
    max_dp_states: int,
) -> tuple[np.ndarray | None, str | None]:
    """100% bit-exact integer discrete DP over active items (direct DP + convex-group Monge DP).

    Uses vectorized ``np.int64`` whenever ``sum_i |min_dv_int[i]| <= _MAX_I64_SUM`` (overflow
    mathematically impossible), and seamlessly promotes to arbitrary-precision Python ``int``
    otherwise — ZERO float64 arithmetic in any DP or Monge comparison.
    """
    n_act = len(opt_u)
    if max_dp_states <= 0:
        return None, None

    max_abs_sum = sum(abs(min(dvs)) for dvs in opt_dv_int if dvs)
    use_i64 = max_abs_sum <= _MAX_I64_SUM

    # Tier 1: Direct exact integer DP.
    t1_limit = max_dp_states if use_i64 else min(max_dp_states, 500_000)
    if n_act * (cap + 1) <= t1_limit:
        if use_i64:
            dp_i64, back_i64 = _exact_i64_direct_dp_table(opt_u, opt_dv_int, cap)
            best_u = int(np.argmin(dp_i64))
            if dp_i64[best_u] <= 0:
                cur = best_u
                sol = np.zeros(n_act, dtype=np.int64)
                for idx_i in range(n_act - 1, -1, -1):
                    oi = int(back_i64[idx_i][cur])
                    sol[idx_i] = opt_tag[idx_i][oi]
                    cur -= opt_u[idx_i][oi]
                if cur != 0:
                    raise RuntimeError(f"Internal exact int64 DP backtrack residual capacity {cur} != 0")
                return sol, "exact_i64_dp"
        else:
            dp_py, back_py = _exact_int_direct_dp_table(opt_u, opt_dv_int, cap)
            best_u = -1
            best_val: int | None = None
            for u_i, v_i in enumerate(dp_py):
                if v_i is not None and (best_val is None or v_i < best_val):
                    best_val = v_i
                    best_u = u_i
            if best_u >= 0:
                cur = best_u
                sol = np.zeros(n_act, dtype=np.int64)
                for idx_i in range(n_act - 1, -1, -1):
                    oi = back_py[idx_i][cur]
                    sol[idx_i] = opt_tag[idx_i][oi]
                    cur -= opt_u[idx_i][oi]
                if cur != 0:
                    raise RuntimeError(f"Internal exact int DP backtrack residual capacity {cur} != 0")
                return sol, "exact_int_dp"

    # Tier 2: Decompose all 2-option and exact-convex equal-step multi-option items into Monge groups.
    # Each entry: (dv_step_int, item_i, step_idx, to_c)
    step_groups: dict[int, list[tuple[int, int, int, int]]] = {}
    base_choice = np.asarray([tags[0] for tags in opt_tag], dtype=np.int64)
    multi_items: list[int] = []

    for i in range(n_act):
        us = opt_u[i]
        dvs = opt_dv_int[i]
        tags = opt_tag[i]
        if len(us) == 2:
            du_step = us[1] - us[0]
            dv_step = dvs[1] - dvs[0]
            if du_step > 0 and dv_step < 0:
                step_groups.setdefault(du_step, []).append((dv_step, i, 1, tags[1]))
        else:
            dus = [us[t] - us[t - 1] for t in range(1, len(us))]
            step_dvs = [dvs[t] - dvs[t - 1] for t in range(1, len(dvs))]
            if (
                len(set(dus)) == 1
                and dus[0] > 0
                and all(dv < 0 for dv in step_dvs)
                and all(step_dvs[t] >= step_dvs[t - 1] for t in range(1, len(step_dvs)))
            ):
                du_step = dus[0]
                grp = step_groups.setdefault(du_step, [])
                for t, dv_step in enumerate(step_dvs, start=1):
                    grp.append((dv_step, i, t, tags[t]))
            else:
                multi_items.append(i)

    multi_work = len(multi_items) * (cap + 1)
    monge_work = sum(
        max(1, int(math.ceil(math.log2(max(2, cap // du_s + 2))))) * (cap + 1) for du_s in step_groups
    )
    if use_i64:
        if multi_work + monge_work > max_dp_states:
            return None, None
    else:
        if multi_work > min(max_dp_states, 500_000) or (multi_work + monge_work) > min(max_dp_states, 2_000_000):
            return None, None

    m_opt_u = [opt_u[i] for i in multi_items]
    m_opt_dv = [opt_dv_int[i] for i in multi_items]
    m_opt_tag = [opt_tag[i] for i in multi_items]

    sorted_groups: list[tuple[int, list[tuple[int, int, int, int]]]] = []
    if use_i64:
        if multi_items:
            dp_i64, m_back_i64 = _exact_i64_direct_dp_table(m_opt_u, m_opt_dv, cap)
        else:
            dp_i64 = np.full(cap + 1, _INF_I64, dtype=np.int64)
            dp_i64[0] = 0
            m_back_i64 = []

        group_back_i64: list[np.ndarray] = []
        for du_step in sorted(step_groups):
            grp = sorted(step_groups[du_step], key=lambda x: (x[0], x[1], x[2]))
            p_arr = np.empty(len(grp) + 1, dtype=np.int64)
            p_arr[0] = 0
            if grp:
                np.cumsum(np.asarray([x[0] for x in grp], dtype=np.int64), out=p_arr[1:])
            new_dp = np.full(cap + 1, _INF_I64, dtype=np.int64)
            pick_row = np.zeros(cap + 1, dtype=np.int32)
            for rem in range(min(du_step, cap + 1)):
                idx = np.arange(rem, cap + 1, du_step, dtype=np.int64)
                b_sub, pm_sub = _monge_min_plus_conv_i64(dp_i64[idx], p_arr)
                new_dp[idx] = b_sub
                pick_row[idx] = pm_sub
            dp_i64 = new_dp
            sorted_groups.append((du_step, grp))
            group_back_i64.append(pick_row)

        best_u = int(np.argmin(dp_i64))
        if dp_i64[best_u] > 0:
            return None, None

        sol = base_choice.copy()
        cur = best_u
        for g_idx in range(len(sorted_groups) - 1, -1, -1):
            du_step, grp = sorted_groups[g_idx]
            take_m = int(group_back_i64[g_idx][cur])
            cur -= take_m * du_step
            seen_step: dict[int, int] = {}
            for _, item_i, step_idx, to_c in grp[:take_m]:
                prev_s = seen_step.get(item_i, 0)
                if step_idx != prev_s + 1:
                    raise RuntimeError(
                        f"Internal Monge DP convex-prefix invariant failed for item {item_i}: "
                        f"expected step {prev_s + 1}, got {step_idx}"
                    )
                seen_step[item_i] = step_idx
                sol[item_i] = to_c

        for m_idx in range(len(multi_items) - 1, -1, -1):
            orig_i = multi_items[m_idx]
            oi = int(m_back_i64[m_idx][cur])
            sol[orig_i] = m_opt_tag[m_idx][oi]
            cur -= m_opt_u[m_idx][oi]

        if cur != 0:
            raise RuntimeError(f"Internal Monge int64 DP backtrack residual capacity {cur} != 0")
        return sol, "exact_monge_i64_dp"

    # Arbitrary-precision Python int Monge DP (zero float64 rounding for arbitrary dynamic range!).
    if multi_items:
        dp_py, m_back_py = _exact_int_direct_dp_table(m_opt_u, m_opt_dv, cap)
    else:
        dp_py = [None] * (cap + 1)
        dp_py[0] = 0
        m_back_py = []

    group_back_py: list[list[int]] = []
    for du_step in sorted(step_groups):
        grp = sorted(step_groups[du_step], key=lambda x: (x[0], x[1], x[2]))
        p_list: list[int] = [0]
        acc_p = 0
        for dv_s, _, _, _ in grp:
            acc_p += dv_s
            p_list.append(acc_p)
        new_dp_py: list[int | None] = [None] * (cap + 1)
        pick_row_py = [0] * (cap + 1)
        for rem in range(min(du_step, cap + 1)):
            sub_a = dp_py[rem : cap + 1 : du_step]
            b_sub, pm_sub = _monge_min_plus_conv_int(sub_a, p_list)
            for k_sub, (bv, pmv) in enumerate(zip(b_sub, pm_sub, strict=True)):
                pos_u = rem + k_sub * du_step
                new_dp_py[pos_u] = bv
                pick_row_py[pos_u] = pmv
        dp_py = new_dp_py
        sorted_groups.append((du_step, grp))
        group_back_py.append(pick_row_py)

    best_u = -1
    best_val_py: int | None = None
    for u_i, v_i in enumerate(dp_py):
        if v_i is not None and (best_val_py is None or v_i < best_val_py):
            best_val_py = v_i
            best_u = u_i
    if best_u < 0:
        return None, None

    sol = base_choice.copy()
    cur = best_u
    for g_idx in range(len(sorted_groups) - 1, -1, -1):
        du_step, grp = sorted_groups[g_idx]
        take_m = group_back_py[g_idx][cur]
        cur -= take_m * du_step
        seen_step = {}
        for _, item_i, step_idx, to_c in grp[:take_m]:
            prev_s = seen_step.get(item_i, 0)
            if step_idx != prev_s + 1:
                raise RuntimeError(
                    f"Internal Monge int DP convex-prefix invariant failed for item {item_i}: "
                    f"expected step {prev_s + 1}, got {step_idx}"
                )
            seen_step[item_i] = step_idx
            sol[item_i] = to_c

    for m_idx in range(len(multi_items) - 1, -1, -1):
        orig_i = multi_items[m_idx]
        oi = m_back_py[m_idx][cur]
        sol[orig_i] = m_opt_tag[m_idx][oi]
        cur -= m_opt_u[m_idx][oi]

    if cur != 0:
        raise RuntimeError(f"Internal Monge int DP backtrack residual capacity {cur} != 0")
    return sol, "exact_monge_int_dp"


def solve_mckp_exact_reduced(
    obj: torch.Tensor,
    units: torch.Tensor,
    max_units: int,
    *,
    max_dp_states: int = 25_000_000,
    require_exact: bool = True,
    add_obj: torch.Tensor | None = None,
    add_weight_dyadic: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, int, float, dict[str, float | int | bool | str]]:
    """Exact Multiple-Choice Knapsack solver via conservative reduced-cost reduction + exact integer DP/B&B.

    Minimizes ``sum_i (obj[i, c_i] + add_weight * add_obj[i, c_i])`` subject to
    ``sum_i units[i, c_i] <= max_units``, where disallowed candidates have ``obj[i, c] = +inf``
    and ``units[i, c] >= 0`` are integers. Dominance pruning and ALL active DP / Monge /
    branch-and-bound comparisons operate directly on exact dyadic-integer representations of
    the supplied ``obj + add_weight * add_obj`` (ZERO float64 multiply-add or scaling rounding).
    When ``require_exact=True`` (default), refuses to return an uncertified incumbent.
    """
    obj_np = obj.reshape(-1, obj.shape[-1]).double().cpu().numpy()
    units_np = units.reshape(-1, units.shape[-1]).long().cpu().numpy()
    n, k = obj_np.shape
    if n == 0:
        return (
            torch.empty(obj.shape[:-1], dtype=torch.int64),
            0,
            0.0,
            {"exact_dp": True, "solver": "empty", "dual_gap": 0.0, "active_items": 0},
        )
    finite = np.isfinite(obj_np)
    if not finite.any(axis=1).all():
        raise ValueError("Every item must have at least one finite-objective candidate")
    i64_max = int(np.iinfo(np.int64).max)
    if (units_np[finite] < 0).any():
        raise ValueError("Storage units must be nonnegative for all finite candidates")
    if (units_np[finite] >= i64_max).any():
        raise ValueError(f"Storage units must be strictly less than {i64_max}")

    has_add = add_obj is not None and add_weight_dyadic is not None
    add_np: np.ndarray | None = None
    if has_add:
        assert add_obj is not None
        add_np = add_obj.reshape(-1, add_obj.shape[-1]).double().cpu().numpy()
        if add_np.shape != obj_np.shape:
            raise ValueError(f"add_obj shape {add_np.shape} != obj shape {obj_np.shape}")
        if not np.isfinite(add_np[finite]).all():
            raise ValueError("add_obj must be finite for all finite candidates")

    inf_u = i64_max
    min_u = np.where(finite, units_np, inf_u).min(axis=1)
    min_u_sum = _exact_int_sum(min_u)
    if min_u_sum > int(max_units):
        raise ValueError(f"Minimum feasible units ({min_u_sum}) exceeds max_units ({int(max_units)})")

    # Immediately discard provably unaffordable candidates so huge unaffordable items never skew scaling/duals.
    base_slack = int(max_units) - min_u_sum
    finite = finite & ((units_np - min_u[:, None]) <= base_slack)

    rows = np.arange(n)

    def _eval_report_obj(idx_arr: np.ndarray) -> float:
        d_sum = float(math.fsum(obj_np[rows, idx_arr].tolist()))
        if not has_add or add_np is None or add_weight_dyadic is None:
            return d_sum
        r_sum = float(math.fsum(add_np[rows, idx_arr].tolist()))
        return d_sum + _dyadic_to_float_shifted(add_weight_dyadic) * r_sum

    # 1. Exact lam = 0 check & 2. exact constant-objective check on raw (obj + add_weight * add_obj).
    if not has_add:
        min_d = np.where(finite, obj_np, np.inf).min(axis=1, keepdims=True)
        is_min_d = finite & (obj_np == min_d)
        zero_c = np.where(is_min_d, units_np, inf_u).argmin(axis=1)
        is_constant = bool((obj_np[finite] == np.broadcast_to(min_d, obj_np.shape)[finite]).all())
    else:
        assert add_np is not None and add_weight_dyadic is not None
        zero_c = np.zeros(n, dtype=np.int64)
        is_constant = True
        for i_r in range(n):
            cs = [c for c in range(k) if bool(finite[i_r, c])]
            if len(cs) == 1:
                zero_c[i_r] = cs[0]
                continue
            ev_rows, _ = _exact_dyadic_lincomb_rows(
                [[float(obj_np[i_r, c]) for c in cs]],
                [[float(add_np[i_r, c]) for c in cs]],
                add_weight_dyadic,
            )
            ev = ev_rows[0]
            min_ev = min(ev)
            if any(v != min_ev for v in ev):
                is_constant = False
            best_c = min((c for c, v in zip(cs, ev, strict=True) if v == min_ev), key=lambda c: (int(units_np[i_r, c]), c))
            zero_c[i_r] = best_c

    zero_u = _exact_int_sum(units_np[rows, zero_c])
    if zero_u <= int(max_units):
        return (
            torch.from_numpy(zero_c).view(obj.shape[:-1]),
            zero_u,
            _eval_report_obj(zero_c),
            {"exact_dp": True, "solver": "unconstrained", "dual_gap": 0.0, "active_items": 0},
        )

    if is_constant:
        min_u_c = np.where(finite, units_np, inf_u).argmin(axis=1)
        min_u_used = _exact_int_sum(units_np[rows, min_u_c])
        return (
            torch.from_numpy(min_u_c).view(obj.shape[:-1]),
            min_u_used,
            _eval_report_obj(min_u_c),
            {"exact_dp": True, "solver": "constant_obj", "dual_gap": 0.0, "active_items": 0},
        )

    # 3. Conservative Lagrangian dual reduced-cost reduction (float64 proxy is ONLY used with
    #    provable error slack to prune provably suboptimal candidates; NEVER for dominance or DP!).
    if not has_add:
        row_min_obj = np.where(finite, obj_np, np.inf).min(axis=1, keepdims=True)
        with np.errstate(over="ignore", invalid="ignore"):
            shifted = np.where(finite, obj_np - row_min_obj, np.inf)
        obj_scale = float(shifted[finite].max())
        raw_proxy = obj_np
        lb_base_sum = float(math.fsum(row_min_obj[:, 0].tolist()))
        lb_scale = obj_scale
    else:
        assert add_np is not None and add_weight_dyadic is not None
        # Shift D and R by per-row minima first, then scale by exact power-of-two e_ref -> overflow/underflow-free!
        d_rmin = np.where(finite, obj_np, np.inf).min(axis=1, keepdims=True)
        r_rmin = np.where(finite, add_np, np.inf).min(axis=1, keepdims=True)
        with np.errstate(over="ignore", invalid="ignore"):
            d_sh = np.where(finite, obj_np - d_rmin, 0.0)
            r_sh = np.where(finite, add_np - r_rmin, 0.0)
        d_max_sh = float(np.abs(d_sh[finite]).max())
        r_max_sh = float(np.abs(r_sh[finite]).max())
        if not math.isfinite(d_max_sh) or not math.isfinite(r_max_sh):
            shifted = np.full_like(obj_np, np.inf)
            obj_scale = float("inf")
            raw_proxy = obj_np
            lb_base_sum = -float("inf")
            lb_scale = 0.0
        else:
            mu_m, mu_e = add_weight_dyadic
            d_exp = math.frexp(d_max_sh)[1] if d_max_sh > 0.0 else -10_000
            mr_exp = (mu_e + abs(mu_m).bit_length() + math.frexp(r_max_sh)[1]) if r_max_sh > 0.0 else -10_000
            e_ref = max(d_exp, mr_exp)
            d_p2 = np.where(finite, np.ldexp(d_sh, -e_ref), np.inf)
            mu_p2 = _dyadic_to_float_shifted(add_weight_dyadic, -e_ref)
            raw_proxy = np.where(finite, d_p2 + mu_p2 * r_sh, np.inf)
            p_rmin = raw_proxy.min(axis=1, keepdims=True)
            shifted = np.where(finite, raw_proxy - p_rmin, np.inf)
            obj_scale = float(shifted[finite].max())
            d_base = float(math.fsum(d_rmin[:, 0].tolist()))
            r_base = float(math.fsum(r_rmin[:, 0].tolist()))
            p_rmin_sum = float(math.fsum(p_rmin[:, 0].tolist()))
            mu_f = _dyadic_to_float_shifted(add_weight_dyadic)
            lb_base_sum = (
                (d_base + mu_f * r_base + math.ldexp(p_rmin_sum, e_ref))
                if (math.isfinite(mu_f) and e_ref < 900)
                else -float("inf")
            )
            lb_scale = math.ldexp(obj_scale, e_ref) if (math.isfinite(obj_scale) and e_ref < 900) else 0.0

    if not math.isfinite(obj_scale) or obj_scale <= 0.0:
        c_heur = np.where(finite, units_np, inf_u).argmin(axis=1)
        keep = finite.copy()
        best_lb = -float("inf")
    else:
        norm_obj = np.where(finite, shifted / obj_scale, np.inf)

        max_slope = 0.0
        for c1 in range(k):
            for c2 in range(k):
                if c1 == c2:
                    continue
                m = finite[:, c1] & finite[:, c2] & (units_np[:, c2] > units_np[:, c1]) & (norm_obj[:, c1] > norm_obj[:, c2])
                if m.any():
                    sl = float(((norm_obj[m, c1] - norm_obj[m, c2]) / (units_np[m, c2] - units_np[m, c1])).max())
                    if sl > max_slope:
                        max_slope = sl

        def _pick_min_u(lam: float) -> tuple[np.ndarray, int]:
            val = np.where(finite, norm_obj + lam * units_np, np.inf)
            mv = val.min(axis=1, keepdims=True)
            tie = finite & (val <= mv + 1e-15 * np.abs(mv))
            c = np.where(tie, units_np, inf_u).argmin(axis=1)
            return c, _exact_int_sum(units_np[rows, c])

        lo, hi = 0.0, max(max_slope * 2.0, 1e-30)
        while _pick_min_u(hi)[1] > int(max_units):
            hi *= 4.0
            if hi > 1e60:
                break
        for _ in range(96):
            mid = 0.5 * (lo + hi)
            if _pick_min_u(mid)[1] <= int(max_units):
                hi = mid
            else:
                lo = mid

        c_heur, u_heur = _pick_min_u(hi)
        rem = int(max_units) - u_heur
        if rem > 0:
            cur_raw = raw_proxy[rows, c_heur]
            cur_u = units_np[rows, c_heur]
            upgs: list[tuple[float, int, int, int]] = []
            for c in range(k):
                du = units_np[:, c] - cur_u
                dd = cur_raw - raw_proxy[:, c]
                m = finite[:, c] & (du > 0) & (du <= rem) & (dd > 0.0)
                for i in np.where(m)[0]:
                    upgs.append((float(dd[i] / du[i]), int(i), c, int(du[i])))
            upgs.sort(reverse=True)
            used_i: set[int] = set()
            for _, i, c, du_v in upgs:
                if i not in used_i and du_v <= rem:
                    c_heur[i] = c
                    rem -= du_v
                    used_i.add(i)

        ub_norm = float(math.fsum(norm_obj[rows, c_heur].tolist()))
        best_lb_norm = -float("inf")
        best_lam = hi
        for cand_lam in (lo, 0.5 * (lo + hi), hi):
            phi_c = np.where(finite, norm_obj + cand_lam * units_np, np.inf).min(axis=1)
            lb_c = float(math.fsum(phi_c.tolist())) - cand_lam * float(max_units)
            if lb_c > best_lb_norm:
                best_lb_norm = lb_c
                best_lam = cand_lam

        val_best = np.where(finite, norm_obj + best_lam * units_np, np.inf)
        c_phi = val_best.argmin(axis=1)
        phi = val_best[rows, c_phi]
        u_phi_sum = float(_exact_int_sum(units_np[rows, c_phi]))
        rc = np.where(finite, val_best - phi[:, None], np.inf)
        gap_norm = max(ub_norm - best_lb_norm, 0.0)
        # Mathematically conservative rounding-error margin (only keeps MORE candidates, never drops optima).
        rc_scale = max(1.0, abs(ub_norm), abs(best_lb_norm), float(n), best_lam * (float(max_units) + u_phi_sum))
        rc_margin = max(1e-11, 1e-13 * float(n)) * rc_scale
        tol_mat = gap_norm + rc_margin + 1e-12 * (1.0 + best_lam * np.where(finite, units_np, 0).astype(np.float64))

        keep = finite & (rc <= tol_mat)
        keep[rows, c_heur] = True
        best_lb = (lb_base_sum + best_lb_norm * lb_scale) if math.isfinite(lb_base_sum) else -float("inf")

    # 4. Exact dominance pruning on EXACT raw (obj + add_weight * add_obj) (NEVER float64 proxy!).
    for i in range(n):
        ks = [c for c in range(k) if bool(keep[i, c])]
        if len(ks) <= 1:
            continue
        if not has_add:
            ks.sort(key=lambda c: (int(units_np[i, c]), float(obj_np[i, c]), c))
            best_v = float("inf")
            best_c = ks[0]
            for c in ks:
                v = float(obj_np[i, c])
                if v < best_v:
                    best_v = v
                    best_c = c
                else:
                    keep[i, c] = False
                    if c == int(c_heur[i]):
                        c_heur[i] = best_c
        else:
            assert add_np is not None and add_weight_dyadic is not None
            ev_rows, _ = _exact_dyadic_lincomb_rows(
                [[float(obj_np[i, c]) for c in ks]],
                [[float(add_np[i, c]) for c in ks]],
                add_weight_dyadic,
            )
            ev_map = dict(zip(ks, ev_rows[0], strict=True))
            ks.sort(key=lambda c: (int(units_np[i, c]), ev_map[c], c))
            best_ev: int | None = None
            best_c = ks[0]
            for c in ks:
                ev_c = ev_map[c]
                if best_ev is None or ev_c < best_ev:
                    best_ev = ev_c
                    best_c = c
                else:
                    keep[i, c] = False
                    if c == int(c_heur[i]):
                        c_heur[i] = best_c

    chosen = c_heur.copy()

    # 5. Iteratively prune candidates whose extra unit cost exceeds remaining active capacity.
    while True:
        n_keep = keep.sum(axis=1)
        active = np.where(n_keep > 1)[0]
        fixed = np.where(n_keep == 1)[0]
        if len(fixed):
            chosen[fixed] = keep[fixed].argmax(axis=1)
        if len(active) == 0:
            break
        fixed_u = _exact_int_sum(units_np[fixed, chosen[fixed]]) if len(fixed) else 0
        rem_cap = int(max_units) - fixed_u
        a_keep_cur = keep[active]
        a_u_cur = units_np[active]
        a_min_u_cur = np.where(a_keep_cur, a_u_cur, inf_u).min(axis=1)
        cap_cur = rem_cap - _exact_int_sum(a_min_u_cur)
        if cap_cur < 0:
            raise RuntimeError(f"Internal reduced-cost DP infeasibility: cap={cap_cur}")
        unaffordable = a_keep_cur & ((a_u_cur - a_min_u_cur[:, None]) > cap_cur)
        if not bool(unaffordable.any()):
            break
        keep[active] = a_keep_cur & ~unaffordable

    if len(active) == 0:
        final_u = _exact_int_sum(units_np[rows, chosen])
        final_d = _eval_report_obj(chosen)
        assert final_u <= int(max_units)
        gap_out = max(final_d - best_lb, 0.0) if math.isfinite(best_lb) else 0.0
        return (
            torch.from_numpy(chosen).view(obj.shape[:-1]),
            final_u,
            final_d,
            {"exact_dp": True, "solver": "dual_fixed", "dual_gap": gap_out, "active_items": 0},
        )

    fixed_u = _exact_int_sum(units_np[fixed, chosen[fixed]]) if len(fixed) else 0
    rem_cap = int(max_units) - fixed_u
    a_keep = keep[active]
    a_u = units_np[active]
    a_min_u = np.where(a_keep, a_u, inf_u).min(axis=1)
    a_base_u = _exact_int_sum(a_min_u)
    cap = rem_cap - a_base_u
    du_mat = np.maximum(a_u - a_min_u[:, None], 0)
    max_possible = _exact_int_sum(np.where(a_keep, du_mat, 0).max(axis=1))
    cap = min(cap, max_possible)

    if cap < 0:
        raise RuntimeError(f"Internal reduced-cost DP infeasibility: cap={cap}")

    # Exact integer GCD scaling on active extra units (e.g., 2_000_000 & 1_000_000 -> 2 & 1).
    pos_du = {int(v) for v in du_mat[a_keep].tolist() if int(v) > 0}
    if pos_du:
        du_gcd = math.gcd(*pos_du)
        if du_gcd > 1:
            du_mat = du_mat // du_gcd
            cap = cap // du_gcd

    # Build 100% bit-exact dyadic integer active option tables DIRECTLY from raw (obj + add_weight * add_obj)!
    n_act = len(active)
    opt_u: list[list[int]] = []
    opt_tag: list[list[int]] = []
    raw_d_active: list[list[float]] = []
    raw_r_active: list[list[float]] | None = [] if has_add else None
    for i in range(n_act):
        orig_row = int(active[i])
        opts = [c for c in range(k) if bool(a_keep[i, c])]
        opts.sort(key=lambda c: (int(du_mat[i, c]), c))
        opt_u.append([int(du_mat[i, c]) for c in opts])
        opt_tag.append(opts)
        raw_d_active.append([float(obj_np[orig_row, c]) for c in opts])
        if raw_r_active is not None and add_np is not None:
            raw_r_active.append([float(add_np[orig_row, c]) for c in opts])

    exact_v_rows, _ = _exact_dyadic_lincomb_rows(raw_d_active, raw_r_active, add_weight_dyadic if has_add else None)
    opt_dv_int = [[v_i - row_v[0] for v_i in row_v] for row_v in exact_v_rows]

    # Tier 1 & 2: Exact integer direct DP or exact integer convex-group Monge DP.
    sol_act, solver_name = _solve_active_mckp_dp_exact(opt_u, opt_dv_int, opt_tag, cap, max_dp_states)
    exact_dp = False
    heur_act = c_heur[active].copy()
    if sol_act is not None and solver_name is not None:
        chosen[active] = sol_act
        exact_dp = True
    else:
        # Tier 3: Pure exact integer iterative branch-and-bound (certifies exact ONLY when tree closes).
        sol_bnb, bnb_exact = _solve_active_mckp_bnb_exact(opt_u, opt_dv_int, opt_tag, cap, heur_act)
        chosen[active] = sol_bnb
        if bnb_exact:
            exact_dp = True
            solver_name = "exact_bnb"
        else:
            solver_name = "uncertified_incumbent"

    # Exact dyadic incumbent verification over differing indices (zero float64 cancellation!).
    heur_u = _exact_int_sum(units_np[rows, c_heur])
    final_u = _exact_int_sum(units_np[rows, chosen])
    if final_u > int(max_units):
        raise RuntimeError(f"Infeasible MCKP result: {final_u} > {max_units}")
    diff_idx = np.where(chosen != c_heur)[0]
    if len(diff_idx) > 0:
        cmp_vs_heur = _exact_dyadic_diff_sign(
            obj_np[diff_idx, chosen[diff_idx]].tolist(),
            obj_np[diff_idx, c_heur[diff_idx]].tolist(),
            r_a=add_np[diff_idx, chosen[diff_idx]].tolist() if has_add and add_np is not None else None,
            r_b=add_np[diff_idx, c_heur[diff_idx]].tolist() if has_add and add_np is not None else None,
            mu_dyadic=add_weight_dyadic if has_add else None,
        )
    else:
        cmp_vs_heur = 0
    final_d = _eval_report_obj(chosen)
    if cmp_vs_heur > 0:
        heur_d = _eval_report_obj(c_heur)
        if exact_dp:
            raise RuntimeError(
                f"Internal MCKP exactness invariant violated: {solver_name} returned strictly worse "
                f"objective {final_d:.17g} than feasible incumbent {heur_d:.17g}"
            )
        chosen = c_heur.copy()
        final_u = heur_u
        final_d = heur_d
        solver_name = "heuristic_incumbent"

    final_gap = max(final_d - best_lb, 0.0) if math.isfinite(best_lb) else float("inf")
    if require_exact and not exact_dp:
        raise RuntimeError(
            f"MCKP solver failed to certify exact global optimum (active_items={len(active)}, "
            f"cap={cap}, dual_gap={final_gap:.3e}); refusing to return uncertified incumbent"
        )
    return (
        torch.from_numpy(chosen).view(obj.shape[:-1]),
        final_u,
        final_d,
        {
            "exact_dp": exact_dp,
            "solver": solver_name,
            "dual_gap": final_gap,
            "active_items": int(len(active)),
        },
    )


def solve_discrete_lagrangian(
    distortions: torch.Tensor,
    storage_bytes: torch.Tensor,
    read_bytes: torch.Tensor,
    budget_bytes: int | float,
    bw_tradeoff_beta: float = 0.0,
    bisect_iters: int = 80,
    *,
    storage_unit_bytes: int | float | None = None,
    return_info: bool = False,
    require_exact: bool = True,
):
    """Exact discrete budgeted optimizer over arbitrary allowed candidate sets.

    First finds the Lagrangian storage-budget frontier ``lam*`` for
    ``min_c sum_i [ D[i,c] + lam * (S[i,c] + beta * R[i,c]) ]`` subject to
    ``sum_i S[i,c] <= budget_bytes`` using ONLY real discrete candidates (no fictitious
    fractional convex-hull interpolation). Then fixes the exact dyadic bandwidth shadow price
    ``mu_bw = lam* * beta`` (exact ``0`` when ``beta == 0``) and solves the exact integer-unit
    Multiple-Choice Knapsack problem ``min_c sum_i (D[i,c] + mu_bw * R[i,c])`` s.t.
    ``sum_i S[i,c] <= budget_bytes`` in 100% bit-exact dyadic integer arithmetic (ZERO float64
    rounding of ``D + mu_bw * R`` and full 63-bit integer storage preservation).

    Returns ``(chosen_idx, used_storage_bytes, used_read_bytes)`` (or appends ``info`` dict when
    ``return_info=True``).
    """
    if isinstance(bw_tradeoff_beta, bool) or not math.isfinite(float(bw_tradeoff_beta)) or float(bw_tradeoff_beta) < 0.0:
        raise ValueError(f"bw_tradeoff_beta must be finite and >= 0, got {bw_tradeoff_beta!r}")
    if isinstance(budget_bytes, bool):
        raise ValueError(f"budget_bytes must be finite and >= 0, got {budget_bytes!r}")
    if isinstance(budget_bytes, int):
        if budget_bytes < 0:
            raise ValueError(f"budget_bytes must be >= 0, got {budget_bytes!r}")
        budget_frac = Fraction(budget_bytes)
        budget_f = float(budget_bytes)
    else:
        budget_f = float(budget_bytes)
        if not math.isfinite(budget_f) or budget_f < 0.0:
            raise ValueError(f"budget_bytes must be finite and >= 0, got {budget_bytes!r}")
        budget_frac = Fraction(budget_f)

    d = distortions.reshape(-1, distortions.shape[-1]).double()
    r = read_bytes.reshape(-1, read_bytes.shape[-1]).double()
    n_items, n_cand = d.shape
    finite = torch.isfinite(d)
    if not bool(finite.any(dim=-1).all().item()):
        raise ValueError("Every item must have at least one finite-distortion candidate")

    # Preserve exact 63-bit int64 storage values whenever an integer tensor is supplied (no 2**53 float64 loss!).
    s_is_int_tensor = not storage_bytes.is_floating_point()
    i64_max = int(np.iinfo(np.int64).max)
    s_i64: torch.Tensor | None = None
    if s_is_int_tensor:
        s_i64 = storage_bytes.reshape(-1, storage_bytes.shape[-1]).to(torch.int64)
        if bool((s_i64[finite] < 0).any().item()):
            raise ValueError("storage_bytes must be nonnegative for all finite candidates")
        if bool((s_i64[finite] >= i64_max).any().item()):
            raise ValueError(f"Integer storage_bytes must be strictly less than {i64_max}")
        s = s_i64.double()
    else:
        s = storage_bytes.reshape(-1, storage_bytes.shape[-1]).double()
        if not bool(torch.isfinite(s[finite]).all().item()) or bool((s[finite] < 0.0).any().item()):
            raise ValueError("storage_bytes must be finite and nonnegative for all finite candidates")

    if not bool(torch.isfinite(r[finite]).all().item()) or bool((r[finite] < 0.0).any().item()):
        raise ValueError("read_bytes must be finite and nonnegative for all finite candidates")

    w = s + float(bw_tradeoff_beta) * r
    inf_val = float("inf")
    row_idx = torch.arange(n_items)
    if s_i64 is not None:
        s_i64_valid = torch.where(finite, s_i64, torch.full_like(s_i64, i64_max))
        min_s_i64, _ = s_i64_valid.min(dim=-1)
        min_s_vals = min_s_i64.double()
        all_s_int = True
    else:
        min_s_i64 = None
        s_valid = torch.where(finite, s, torch.full_like(s, inf_val))
        min_s_vals, _ = s_valid.min(dim=-1)
        all_s_int = bool((s[finite] == s[finite].round()).all().item())

    def _s_sum_le_budget(idx_t: torch.Tensor) -> bool:
        if s_i64 is not None:
            return Fraction(sum(int(v) for v in s_i64[row_idx, idx_t].tolist())) <= budget_frac
        return _exact_dyadic_sum_cmp(s[row_idx, idx_t].tolist(), budget_frac) <= 0

    if min_s_i64 is not None:
        min_s_int_total = sum(int(v) for v in min_s_i64.tolist())
        if Fraction(min_s_int_total) > budget_frac:
            raise ValueError(
                f"Minimum feasible storage ({min_s_int_total / 1e9:.6f} GB) exceeds budget ({budget_f / 1e9:.6f} GB)"
            )
    elif _exact_dyadic_sum_cmp(min_s_vals.tolist(), budget_frac) > 0:
        min_storage_disp = float(math.fsum(min_s_vals.tolist()))
        raise ValueError(
            f"Minimum feasible storage ({min_storage_disp / 1e9:.6f} GB) exceeds budget ({budget_f / 1e9:.6f} GB)"
        )

    # Exact lexicographic lam = 0 check (min D, tie-break on smallest W, then smallest exact S).
    d_valid = torch.where(finite, d, torch.full_like(d, inf_val))
    min_d_vals = d_valid.min(dim=-1, keepdim=True).values
    is_min_d = finite & (d == min_d_vals)
    w_tie = torch.where(is_min_d, w, torch.full_like(w, inf_val))
    min_w_vals = w_tie.min(dim=-1, keepdim=True).values
    is_min_dw = is_min_d & (w == min_w_vals)
    if s_i64 is not None:
        zero_idx = torch.where(is_min_dw, s_i64, torch.full_like(s_i64, i64_max)).argmin(dim=-1)
    else:
        zero_idx = torch.where(is_min_dw, s, torch.full_like(s, inf_val)).argmin(dim=-1)

    solver_info: dict[str, float | int | bool | str] = {
        "exact_dp": True,
        "solver": "unconstrained",
        "dual_gap": 0.0,
        "active_items": 0,
        "lam_star": 0.0,
    }
    if _s_sum_le_budget(zero_idx):
        chosen = zero_idx
    else:
        # Step 1: Scale-invariant normalization of D into [0, 1] for composite Lagrangian multiplier lam_norm*.
        d_shift = torch.where(finite, d - min_d_vals, torch.full_like(d, inf_val))
        d_scale = float(d_shift[finite].max().item())
        d_norm = (
            torch.where(finite, d_shift / d_scale, torch.full_like(d, inf_val))
            if (math.isfinite(d_scale) and d_scale > 0.0)
            else d_shift
        )

        max_slope = 0.0
        for c1 in range(n_cand):
            for c2 in range(n_cand):
                if c1 == c2:
                    continue
                valid_pair = finite[:, c1] & finite[:, c2] & (w[:, c2] > w[:, c1]) & (d_norm[:, c1] > d_norm[:, c2])
                if bool(valid_pair.any().item()):
                    sl = (
                        ((d_norm[valid_pair, c1] - d_norm[valid_pair, c2]) / (w[valid_pair, c2] - w[valid_pair, c1]))
                        .max()
                        .item()
                    )
                    if sl > max_slope:
                        max_slope = sl

        def _lagrangian_pick(lam: float) -> torch.Tensor:
            val = torch.where(finite, d_norm + lam * w, torch.full_like(d_norm, inf_val))
            mv = val.min(dim=-1, keepdim=True).values
            tie = finite & (val <= mv + 1e-15 * mv.abs())
            if s_i64 is not None:
                return torch.where(tie, s_i64, torch.full_like(s_i64, i64_max)).argmin(dim=-1)
            return torch.where(tie, s, torch.full_like(s, inf_val)).argmin(dim=-1)

        w_max = float(w[finite].max().item()) if bool(finite.any().item()) else 1.0
        lo_lam = 0.0
        hi_lam = max_slope * 2.0 if max_slope > 0.0 else (1e-12 / max(w_max, 1.0))
        while not _s_sum_le_budget(_lagrangian_pick(hi_lam)):
            hi_lam *= 4.0
            if hi_lam > 1e60:
                break
        for _ in range(max(bisect_iters, 96)):
            mid = 0.5 * (lo_lam + hi_lam)
            if _s_sum_le_budget(_lagrangian_pick(mid)):
                hi_lam = mid
            else:
                lo_lam = mid

        lam_norm_star = hi_lam
        d_scale_eff = d_scale if (math.isfinite(d_scale) and d_scale > 0.0) else 1.0
        lam_star = lam_norm_star * d_scale_eff
        mu_bw_norm = lam_norm_star * float(bw_tradeoff_beta)
        eff_obj_norm = torch.where(finite, d_norm + mu_bw_norm * r, torch.full_like(d_norm, inf_val))

        # Exact dyadic shadow price mu_bw = lam_norm_star * d_scale_eff * bw_tradeoff_beta (ZERO float64 rounding!).
        mu_dyadic: tuple[int, int] | None = None
        if float(bw_tradeoff_beta) > 0.0 and lam_norm_star > 0.0:
            mu_dyadic = _dyadic_mul(
                _dyadic_mul(_float_to_exact_dyadic(lam_norm_star), _float_to_exact_dyadic(d_scale_eff)),
                _float_to_exact_dyadic(float(bw_tradeoff_beta)),
            )

        # Step 2: Detect exact integer storage-unit grid on delta_s = s - min_s_vals[:, None] (ZERO byte rounding!).
        unit_b: int | float | None = storage_unit_bytes
        if s_i64 is not None and min_s_i64 is not None:
            ds_i64 = torch.where(finite, s_i64 - min_s_i64[:, None], torch.zeros_like(s_i64))
            if unit_b is None:
                pos_vals = {int(v) for v in ds_i64[finite & (ds_i64 > 0)].tolist() if int(v) > 0}
                if pos_vals:
                    unit_b = math.gcd(*pos_vals)
        else:
            ds_i64 = None
            ds_mat = torch.where(finite, s - min_s_vals[:, None], torch.zeros_like(s))
            if unit_b is None:
                pos_ds = ds_mat[finite & (ds_mat > 0.0)]
                if pos_ds.numel() > 0:
                    if all_s_int:
                        int_vals = {int(v) for v in pos_ds.round().to(torch.int64).tolist() if int(v) > 0}
                        if int_vals:
                            unit_b = math.gcd(*int_vals)
                    else:
                        cand_u = float(pos_ds.min().item())
                        cand_frac = Fraction(cand_u)
                        s_list = s.tolist()
                        ms_list = min_s_vals.tolist()
                        fin_list = finite.tolist()
                        exact_grid = True
                        for i_r in range(n_items):
                            ms_f = Fraction(ms_list[i_r])
                            for c_r in range(n_cand):
                                if fin_list[i_r][c_r]:
                                    q_f = (Fraction(s_list[i_r][c_r]) - ms_f) / cand_frac
                                    if q_f.denominator != 1:
                                        exact_grid = False
                                        break
                            if not exact_grid:
                                break
                        if exact_grid:
                            unit_b = cand_u

        used_exact_dp = False
        if unit_b is not None and not isinstance(unit_b, bool):
            unit_valid = (unit_b > 0) if isinstance(unit_b, int) else (math.isfinite(float(unit_b)) and float(unit_b) > 0.0)
        else:
            unit_valid = False
        if unit_valid and unit_b is not None:
            unit_frac = Fraction(unit_b) if isinstance(unit_b, int) else Fraction(float(unit_b))
            commensurate = False
            u_mat = torch.zeros((n_items, n_cand), dtype=torch.int64)
            if ds_i64 is not None and unit_frac.denominator == 1:
                u_step_i = unit_frac.numerator
                if bool(((ds_i64[finite] % u_step_i) == 0).all().item()):
                    u_mat = torch.where(finite, ds_i64 // u_step_i, torch.zeros_like(ds_i64))
                    commensurate = True
            elif ds_i64 is None and all_s_int and unit_frac.denominator == 1:
                u_step_i = unit_frac.numerator
                ds_i = torch.where(finite, s - min_s_vals[:, None], torch.zeros_like(s)).round().to(torch.int64)
                if bool(((ds_i[finite] % u_step_i) == 0).all().item()):
                    u_mat = torch.where(finite, ds_i // u_step_i, torch.zeros_like(ds_i))
                    commensurate = True
            else:
                s_src_list = s_i64.tolist() if s_i64 is not None else s.tolist()
                ms_src_list = min_s_i64.tolist() if min_s_i64 is not None else min_s_vals.tolist()
                fin_list = finite.tolist()
                u_rows: list[list[int]] = []
                commensurate = True
                for i_r in range(n_items):
                    ms_f = Fraction(ms_src_list[i_r])
                    u_r: list[int] = []
                    for c_r in range(n_cand):
                        if fin_list[i_r][c_r]:
                            q_f = (Fraction(s_src_list[i_r][c_r]) - ms_f) / unit_frac
                            if q_f.denominator != 1 or q_f.numerator < 0 or q_f.numerator >= i64_max:
                                commensurate = False
                                break
                            u_r.append(int(q_f.numerator))
                        else:
                            u_r.append(0)
                    if not commensurate:
                        break
                    u_rows.append(u_r)
                if commensurate:
                    u_mat = torch.tensor(u_rows, dtype=torch.int64)

            if commensurate:
                if min_s_i64 is not None:
                    min_s_frac = Fraction(sum(int(v) for v in min_s_i64.tolist()))
                elif all_s_int:
                    min_s_frac = Fraction(sum(int(v) for v in min_s_vals.tolist()))
                else:
                    min_s_frac = sum((Fraction(float(v)) for v in min_s_vals.tolist()), Fraction(0))
                rem_budget_frac = budget_frac - min_s_frac
                max_u = int(rem_budget_frac // unit_frac)
                if max_u >= 0:
                    chosen, _u_used, _obj_val, dp_info = solve_mckp_exact_reduced(
                        d,
                        u_mat,
                        max_u,
                        require_exact=require_exact,
                        add_obj=r if mu_dyadic is not None else None,
                        add_weight_dyadic=mu_dyadic,
                    )
                    solver_info = {**dp_info, "lam_star": lam_star}
                    used_exact_dp = True

        if not used_exact_dp:
            if require_exact:
                raise RuntimeError(
                    f"Exact discrete solve requested (storage_unit_bytes={storage_unit_bytes}), "
                    f"but storage offsets are not commensurate with a common integer unit grid"
                )
            # Non-commensurate byte steps (e.g. report-only NVFP4 +4B vs TCQ +2304B):
            # Lagrangian frontier + greedy fill + dual lower-bound gap reporting.
            chosen = _lagrangian_pick(hi_lam)
            used_s = float(math.fsum(s[row_idx, chosen].tolist()))
            rem_s = budget_f - used_s
            if rem_s > 0.0:
                upgrades: list[tuple[float, int, int, float]] = []
                cur_f = eff_obj_norm[row_idx, chosen]
                cur_s = s[row_idx, chosen]
                for c in range(n_cand):
                    ds_vec = s[:, c] - cur_s
                    df_vec = cur_f - eff_obj_norm[:, c]
                    ok = finite[:, c] & (ds_vec > 0.0) & (ds_vec <= rem_s) & (df_vec > 0.0)
                    for i in torch.where(ok)[0].tolist():
                        upgrades.append((float(df_vec[i].item() / ds_vec[i].item()), i, c, float(ds_vec[i].item())))
                upgrades.sort(key=lambda x: x[0], reverse=True)
                upgraded: set[int] = set()
                for _, i, c, ds_val in upgrades:
                    if i not in upgraded and ds_val <= rem_s:
                        cand_chosen = chosen.clone()
                        cand_chosen[i] = c
                        if _s_sum_le_budget(cand_chosen):
                            chosen = cand_chosen
                            rem_s = budget_f - float(math.fsum(s[row_idx, chosen].tolist()))
                            upgraded.add(i)
            phi_hi = torch.where(finite, eff_obj_norm + hi_lam * s, torch.full_like(eff_obj_norm, inf_val)).min(dim=-1).values
            lb = (float(math.fsum(phi_hi.tolist())) - hi_lam * budget_f) * d_scale_eff
            ub = float(math.fsum(eff_obj_norm[row_idx, chosen].tolist())) * d_scale_eff
            solver_info = {"exact_dp": False, "dual_gap": max(ub - lb, 0.0), "active_items": -1, "lam_star": lam_star}

    if s_i64 is not None:
        used_storage_i = sum(int(v) for v in s_i64[row_idx, chosen].tolist())
        if Fraction(used_storage_i) > budget_frac:
            raise RuntimeError(f"Solver exceeded storage budget: {used_storage_i} > {budget_bytes}")
        used_storage: int | float = used_storage_i if used_storage_i > (1 << 53) else float(used_storage_i)
    else:
        used_storage = float(math.fsum(s[row_idx, chosen].tolist()))
        if _exact_dyadic_sum_cmp(s[row_idx, chosen].tolist(), budget_frac) > 0:
            raise RuntimeError(f"Solver exceeded storage budget: {used_storage} > {budget_bytes}")
    used_read = float(math.fsum(r[row_idx, chosen].tolist()))
    out_chosen = chosen.view(distortions.shape[:-1])
    if return_info:
        return out_chosen, used_storage, used_read, solver_info
    return out_chosen, used_storage, used_read


def _canonical_bw_mode(bw_mode: str) -> str:
    """Normalize deprecated ``routing_mtp{2,3,4}`` aliases to explicit verify-width ``verify_p{2,3,4}``."""
    alias_map = {
        "routing_mtp2": "verify_p2",
        "routing_mtp3": "verify_p3",
        "routing_mtp4": "verify_p4",
    }
    return alias_map.get(bw_mode, bw_mode)


def _load_routing_read_rates(
    stats: Statistics,
    num_layers: int,
    num_experts: int,
    bw_mode: str,
    *,
    config=None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return ``(active_read_rate [L, E], all_read_rates_by_metric)`` from Stage 2 statistics.

    Every tensor has units of *expected reads of expert ``(l, e)`` per reference step*, ALREADY
    summed across all visits of physical layer ``l`` (never double-multiplied by ``visits``!):
      - ``mtp0``: ``counts[l]["tokens"][e] / stats.tokens`` (reads per decoded token)
      - ``verify_p{P}`` (P=2,3,4 verify width = ``K_drafts + 1``):
        ``counts[l][f"union_k{P}"][e] / stats.union_batches(P)`` (reads per P-token verify pass)
    """
    canon_mode = _canonical_bw_mode(bw_mode)
    if canon_mode != bw_mode:
        print(
            f"[exact_rd] Note: --bw-mode {bw_mode} is an alias for {canon_mode} "
            f"(verify width P={canon_mode[-1]} = K_drafts + 1; HIP --mtp 2 corresponds to verify_p3).",
            flush=True,
        )
    if stats.tokens <= 0:
        raise ValueError(f"Statistics {stats.directory} has non-positive token count: {stats.tokens}")
    mtp0 = torch.zeros((num_layers, num_experts), dtype=torch.float64)
    union_rates: dict[int, torch.Tensor] = {}
    for p_width in (2, 3, 4):
        ub = stats.union_batches(p_width)
        if ub < 0 or ub > stats.tokens // p_width:
            raise ValueError(
                f"Statistics {stats.directory} has inconsistent union_batches[{p_width}]={ub} for tokens={stats.tokens}"
            )
        if ub > 0:
            union_rates[p_width] = torch.zeros((num_layers, num_experts), dtype=torch.float64)

    for layer in range(num_layers):
        cnts = stats.counts(layer)
        tok_c = cnts["tokens"].double()
        if not bool(torch.isfinite(tok_c).all().item()) or bool((tok_c < 0.0).any().item()):
            raise ValueError(f"Statistics layer {layer} has negative or non-finite token counts")
        visits = (config.loop_passes if config.is_loop_layer(layer) else 1) if config is not None else None
        if visits is not None:
            max_tok = float(visits * stats.tokens) + 1e-6
            if float(tok_c.max().item()) > max_tok:
                raise ValueError(f"Statistics layer {layer} expert token count {tok_c.max().item()} > max {max_tok}")
        mtp0[layer] = tok_c / float(stats.tokens)
        for p_width in list(union_rates.keys()):
            uk = f"union_k{p_width}"
            if uk in cnts:
                uc = cnts[uk].double()
                if not bool(torch.isfinite(uc).all().item()) or bool((uc < 0.0).any().item()):
                    raise ValueError(f"Statistics layer {layer} has negative/non-finite {uk} counts")
                ub_p = stats.union_batches(p_width)
                if visits is not None and float(uc.max().item()) > float(visits * ub_p) + 1e-6:
                    raise ValueError(
                        f"Statistics layer {layer} {uk} count {uc.max().item()} > visits*union_batches ({visits * ub_p})"
                    )
                union_rates[p_width][layer] = uc / float(ub_p)
            else:
                del union_rates[p_width]

    if float(mtp0.sum().item()) <= 0.0:
        raise ValueError(f"Statistics {stats.directory} has zero total expert routing counts")

    all_rates: dict[str, torch.Tensor] = {"mtp0": mtp0}
    for p_width, ur in union_rates.items():
        all_rates[f"verify_p{p_width}_pass"] = ur
        all_rates[f"verify_p{p_width}_per_tok"] = ur / float(p_width)
        # Preserve legacy keys for downstream compatibility alongside canonical verify_p* keys.
        all_rates[f"mtp{p_width}_pass"] = ur
        all_rates[f"mtp{p_width}_per_tok"] = ur / float(p_width)

    if canon_mode == "routing_mtp0":
        return mtp0, all_rates
    if canon_mode in ("verify_p2", "verify_p3", "verify_p4"):
        p_width = int(canon_mode[-1])
        if p_width not in union_rates:
            raise SystemExit(
                f"--bw-mode {bw_mode} requires union_k{p_width} counts in statistics ({stats.directory}); "
                f"re-gather with packed_moments_v2 or use --bw-mode routing_mtp0"
            )
        return union_rates[p_width] / float(p_width), all_rates
    raise ValueError(f"Unsupported routing bw_mode: {bw_mode}")


def _price_native_nvfp4_candidate(
    distortions_tcq: torch.Tensor,
    storage_tcq: torch.Tensor,
    read_tcq: torch.Tensor,
    budget_bytes: float,
    bw_tradeoff_beta: float,
    num_nvfp4_layers: int,
    gu_elems: int,
    dn_elems: int,
    rows_gu: int,
    rows_dn: int,
    *,
    run_hip_lookup_weight: float = 0.0,
) -> dict[str, float | int | bool | str]:
    """Report-only hypothetical pricing of lossless native 4.5-bpw NVFP4 (L0..num_nvfp4_layers-1) alongside TCQ."""
    del rows_gu, rows_dn
    num_layers, _, num_experts, _ = distortions_tcq.shape
    d_ext = torch.full((num_layers, 2, num_experts, 5), float("inf"), dtype=torch.float64)
    s_ext = torch.zeros((num_layers, 2, num_experts, 5), dtype=torch.float64)
    r_ext = torch.zeros((num_layers, 2, num_experts, 5), dtype=torch.float64)
    d_ext[..., :4] = distortions_tcq
    s_ext[..., :4] = storage_tcq
    r_ext[..., :4] = read_tcq

    # Exact NVFP4 storage: 4 bits weight + 8 bits FP8 scale per 16 weights = 4.5 bpw + 4B amax scalar.
    nvfp4_bytes = [gu_elems * 4.5 / 8.0 + 4.0, dn_elems * 4.5 / 8.0 + 4.0]
    for layer in range(min(num_nvfp4_layers, num_layers)):
        for p_idx in range(2):
            # Infer per-expert read_rate directly from supplied storage_tcq[..., 0].
            denom = storage_tcq[layer, p_idx, :, 0].clamp(min=1.0)
            r_rate = read_tcq[layer, p_idx, :, 0] / denom
            d_ext[layer, p_idx, :, 4] = 0.0
            s_ext[layer, p_idx, :, 4] = nvfp4_bytes[p_idx]
            r_ext[layer, p_idx, :, 4] = r_rate * nvfp4_bytes[p_idx]

    base_idx, base_s, base_r, base_info = solve_discrete_lagrangian(
        distortions_tcq, storage_tcq, read_tcq, budget_bytes, bw_tradeoff_beta, return_info=True, require_exact=True
    )
    ext_idx, ext_s, ext_r, ext_info = solve_discrete_lagrangian(
        d_ext, s_ext, r_ext, budget_bytes, bw_tradeoff_beta, return_info=True, require_exact=False
    )
    base_kl = float(torch.gather(distortions_tcq, -1, base_idx.unsqueeze(-1)).sum().item())
    ext_kl = float(torch.gather(d_ext, -1, ext_idx.unsqueeze(-1)).sum().item())
    n_native = int((ext_idx == 4).sum().item())
    out: dict[str, float | int | bool | str] = {
        "report_only_hypothetical": True,
        "lookup_weight_applied": False,
        "run_hip_lookup_weight": float(run_hip_lookup_weight),
        "nvfp4_layers": min(num_nvfp4_layers, num_layers),
        "selected_native_matrices": n_native,
        "tcq_only_gb": round(base_s / 1e9, 5),
        "with_native_gb": round(ext_s / 1e9, 5),
        "tcq_only_kl_proxy": round(base_kl, 6),
        "with_native_kl_proxy": round(ext_kl, 6),
        "kl_delta_pct": round(100.0 * (ext_kl - base_kl) / max(base_kl, 1e-12), 3),
        "tcq_only_read_gb_tok": round(base_r / 1e9, 4),
        "with_native_read_gb_tok": round(ext_r / 1e9, 4),
        "tcq_dual_gap": float(base_info["dual_gap"]),
        "ext_dual_gap": float(ext_info["dual_gap"]),
    }
    if run_hip_lookup_weight > 0.0:
        out["comparison_note"] = "compares pure bandwidth r_mat without hip_lookup_weight surcharge"
    return out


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
        mismatches = 0
        for layer in range(num_layers):
            for part in ("gate-up", "down"):
                for b in (2, 3, 4, 5):
                    # Compare EVERY pairwise overlap across ALL sources (not just against parsed[0]).
                    present_sds: list[tuple[dict[str, torch.Tensor], dict[int, int]]] = []
                    for fit_dir, tag in parsed:
                        fpath = fit_dir / f"layer{layer}.{part}.fit-{tag}.b{b}.safetensors"
                        if not fpath.exists():
                            continue
                        sd = load_file(fpath)
                        emap = {int(e): i for i, e in enumerate(sd["experts"].tolist())}
                        present_sds.append((sd, emap))
                    if len(present_sds) < 2:
                        continue
                    for idx_a in range(len(present_sds)):
                        d1, e1 = present_sds[idx_a]
                        for idx_b in range(idx_a + 1, len(present_sds)):
                            d2, e2 = present_sds[idx_b]
                            common = sorted(set(e1) & set(e2))
                            if not common:
                                continue
                            if set(d1.keys()) != set(d2.keys()):
                                mismatches += len(common)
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

    # Precompute raw slopes (delta_kl / tot_drop_3_to_2) per part using exact net whole-part
    # distortion drop (falling back with a guard if net drop is non-positive or degenerate).
    raw_dkl: dict[str, float] = {}
    tot_drop_map: dict[str, float] = {}
    pos_slopes: list[float] = []
    for layer in range(num_layers):
        for p_idx, part in enumerate(("gate-up", "down")):
            key = f"layer{layer}.{part}"
            entry = sens["parts"][key]
            dkl_val = float(entry["delta_kl_raw"] if args.use_raw_only and "delta_kl_raw" in entry else entry["delta_kl_3_to_2"])
            diff_2_3 = costs[layer, p_idx, :, 0] - costs[layer, p_idx, :, 1]
            net_drop = float(diff_2_3.sum().item())
            pos_drop = float(diff_2_3.clamp(min=0.0).sum().item())
            scale_floor = max(float(costs[layer, p_idx, :, 0].sum().item()) * 1e-6, 1e-30)
            tot_drop = net_drop if net_drop > scale_floor else max(pos_drop, scale_floor)
            raw_dkl[key] = dkl_val
            tot_drop_map[key] = tot_drop
            if dkl_val > args.min_dkl and tot_drop > scale_floor:
                pos_slopes.append(dkl_val / tot_drop)
    pos_slopes.sort()
    median_slope = pos_slopes[len(pos_slopes) // 2] if pos_slopes else 1e-12

    mse_to_kl_unboosted: dict[str, float] = {}
    mse_to_kl_map: dict[str, float] = {}
    for layer in range(num_layers):
        for part in ("gate-up", "down"):
            key = f"layer{layer}.{part}"
            tot_drop = max(tot_drop_map[key], 1e-30)
            dkl_val = raw_dkl[key]
            if args.shrink_negative and dkl_val <= args.min_dkl:
                # Shrink negative/noisy part slope toward pooled positive median slope.
                slope = args.shrink_weight * median_slope + (1.0 - args.shrink_weight) * (args.min_dkl / tot_drop)
            else:
                slope = max(args.min_dkl, dkl_val) / tot_drop
            mse_to_kl_unboosted[key] = slope
            mse_to_kl_map[key] = slope * boosts[key] if key in boosts else slope

    least, most = args.least, args.most
    bw_weight = float(getattr(args, "bw_weight", 0.0))
    hip_lookup_weight = float(getattr(args, "hip_lookup_weight", 0.0))
    if hip_lookup_weight < 0.0 or not math.isfinite(hip_lookup_weight):
        raise ValueError(f"--hip-lookup-weight must be finite and >= 0, got {hip_lookup_weight!r}")
    bw_mode_raw = str(getattr(args, "bw_mode", "legacy_visits"))
    bw_mode = _canonical_bw_mode(bw_mode_raw)
    stats_name = getattr(args, "statistics", None)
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

    # Load empirical routing / verify-width union read rates whenever --statistics is provided.
    stats_obj: Statistics | None = Statistics(stats_name) if stats_name else None
    all_read_rates: dict[str, torch.Tensor] = {}
    active_read_rate: torch.Tensor | None = None
    if bw_mode != "legacy_visits":
        if stats_obj is None:
            raise SystemExit(f"--bw-mode {bw_mode_raw} requires --statistics STATS_NAME")
        active_read_rate, all_read_rates = _load_routing_read_rates(
            stats_obj, num_layers, num_experts, bw_mode_raw, config=config
        )
    elif stats_obj is not None:
        _, all_read_rates = _load_routing_read_rates(
            stats_obj, num_layers, num_experts, "routing_mtp0", config=config
        )

    # Exact stored overhead per expert: start_state (1 B/row), matching cut/components.py.
    overhead_bytes = num_layers * num_experts * (rows_gu + rows_dn)
    budget_bytes = args.target_expert_gb * 1e9
    fixed_loader_bytes = int(getattr(args, "fixed_loader_bytes", 0) or 0)
    max_loader_weight_gb = getattr(args, "max_loader_weight_gb", None)
    if max_loader_weight_gb is not None:
        if fixed_loader_bytes <= 0:
            raise ValueError("--max-loader-weight-gb requires positive --fixed-loader-bytes")
        loader_cap_expert_bytes = float(max_loader_weight_gb) * 1e9 - float(fixed_loader_bytes)
        if loader_cap_expert_bytes <= 0.0:
            raise ValueError(
                f"--max-loader-weight-gb {max_loader_weight_gb} <= fixed_loader_bytes ({fixed_loader_bytes / 1e9:.4f} GB)"
            )
        budget_bytes = min(budget_bytes, loader_cap_expert_bytes)
    native_nvfp4_report: dict[str, float | int | bool | str] | None = None
    bw_tradeoff_beta = 0.0
    solver_info: dict[str, float | int | bool | str] = {"exact_dp": False, "solver": "uninitialized", "dual_gap": 0.0, "active_items": 0}

    if bw_mode != "legacy_visits":
        assert active_read_rate is not None
        # Build exact discrete candidate tables D[L,2,E,4], S[L,2,E,4], R[L,2,E,4].
        d_mat = torch.full((num_layers, 2, num_experts, 4), float("inf"), dtype=torch.float64)
        s_mat = torch.zeros((num_layers, 2, num_experts, 4), dtype=torch.float64)
        r_mat = torch.zeros((num_layers, 2, num_experts, 4), dtype=torch.float64)
        r_eff = torch.zeros((num_layers, 2, num_experts, 4), dtype=torch.float64)
        for layer in range(num_layers):
            for p_idx, part in enumerate(("gate-up", "down")):
                key = f"layer{layer}.{part}"
                m2k = mse_to_kl_map[key]
                step_bytes = gu_step_bytes if p_idx == 0 else dn_step_bytes
                row_ovh = rows_gu if p_idx == 0 else rows_dn
                for e in range(num_experts):
                    if allowed_mask is not None:
                        ab = [b for b in range(least, most + 1) if bool(allowed_mask[layer, p_idx, e, b - 2])]
                        if not ab:
                            raise SystemExit(
                                f"--reuse-fits has no allowed bit-width within [--least={least}, --most={most}] "
                                f"for {key} expert {e}"
                            )
                    else:
                        ab = list(range(least, most + 1))
                    rate_le = float(active_read_rate[layer, e].item())
                    for b in range(2, 6):
                        bytes_b = float(row_ovh) + float(b) * step_bytes
                        # HIP engine_hip.hip:2852: 2/3-bit = 1 lookup/pair, 4/5-bit = 2 lookups/pair.
                        hip_lookup_mult = 2.0 if b >= 4 else 1.0
                        s_mat[layer, p_idx, e, b - 2] = bytes_b
                        r_mat[layer, p_idx, e, b - 2] = rate_le * bytes_b
                        r_eff[layer, p_idx, e, b - 2] = rate_le * (
                            bytes_b + hip_lookup_weight * hip_lookup_mult * step_bytes
                        )
                        if b in ab:
                            d_mat[layer, p_idx, e, b - 2] = float(costs[layer, p_idx, e, b - 2].item()) * m2k

        mean_rate = max(float(active_read_rate.mean().item()), 1e-12)
        bw_tradeoff_beta = bw_weight / mean_rate
        chosen_idx, used_bytes, _, solver_info = solve_discrete_lagrangian(
            d_mat,
            s_mat,
            r_eff,
            budget_bytes,
            bw_tradeoff_beta,
            storage_unit_bytes=dn_step_bytes,
            return_info=True,
            require_exact=True,
        )
        bits = chosen_idx.to(torch.int64) + 2

        if getattr(args, "price_native_nvfp4", False):
            nvfp4_layers = int(getattr(args, "nvfp4_layers", 20))
            native_nvfp4_report = _price_native_nvfp4_candidate(
                d_mat,
                s_mat,
                r_mat,
                budget_bytes,
                bw_tradeoff_beta,
                nvfp4_layers,
                rows_gu * cols_gu,
                rows_dn * cols_dn,
                rows_gu,
                rows_dn,
                run_hip_lookup_weight=hip_lookup_weight,
            )
    else:
        # Exact discrete MCKP solve for legacy_visits (zero non-convex hull interpolation, supports arbitrary reuse masks).
        d_leg = torch.full((num_layers, 2, num_experts, 4), float("inf"), dtype=torch.float64)
        u_leg = torch.zeros((num_layers, 2, num_experts, 4), dtype=torch.int64)
        for layer in range(num_layers):
            visits = config.loop_passes if config.is_loop_layer(layer) else 1
            bw_divisor = 1.0 + bw_weight * (visits - 1.0)
            for p_idx, part in enumerate(("gate-up", "down")):
                key = f"layer{layer}.{part}"
                m2k = mse_to_kl_map[key] / bw_divisor
                s_mult = 2 if p_idx == 0 else 1
                for e in range(num_experts):
                    if allowed_mask is not None:
                        ab = [b for b in range(least, most + 1) if bool(allowed_mask[layer, p_idx, e, b - 2])]
                        if not ab:
                            raise SystemExit(
                                f"--reuse-fits has no allowed bit-width within [--least={least}, --most={most}] "
                                f"for {key} expert {e}"
                            )
                    else:
                        ab = list(range(least, most + 1))
                    for b in range(2, 6):
                        u_leg[layer, p_idx, e, b - 2] = s_mult * b
                        if b in ab:
                            d_leg[layer, p_idx, e, b - 2] = float(costs[layer, p_idx, e, b - 2].item()) * m2k
        max_u_leg = int((Fraction(float(budget_bytes)) - Fraction(overhead_bytes)) // Fraction(dn_step_bytes))
        ch_leg, u_used_leg, _, solver_info = solve_mckp_exact_reduced(d_leg, u_leg, max_u_leg, require_exact=True)
        bits = ch_leg.to(torch.int64) + 2
        used_bytes = overhead_bytes + u_used_leg * dn_step_bytes

    if not bool(solver_info.get("exact_dp", False)):
        raise RuntimeError(f"Refusing to emit non-exact allocation: {solver_info}")
    if max_loader_weight_gb is not None and (
        Fraction(used_bytes) + Fraction(fixed_loader_bytes) > Fraction(float(max_loader_weight_gb)) * 1_000_000_000
    ):
        raise RuntimeError(
            f"Allocated weights-only footprint ({(used_bytes + fixed_loader_bytes) / 1e9:.6f} GB) exceeds "
            f"--max-loader-weight-gb={max_loader_weight_gb}"
        )

    # Save bits table JSON AND slice directly out of fit-{prefix}2..5 (or --reuse-fits) — ZERO refitting!
    experts_table = {}
    pred_kl = 0.0
    pred_kl_unboosted = 0.0
    active_expert_bytes = 0.0
    real_bw_metrics: dict[str, float] = dict.fromkeys(all_read_rates, 0.0)
    hip_lookup_metrics: dict[str, float] = dict.fromkeys(all_read_rates, 0.0)
    for layer in range(num_layers):
        visits = config.loop_passes if config.is_loop_layer(layer) else 1
        for p_idx, part in enumerate(("gate-up", "down")):
            key = f"layer{layer}.{part}"
            experts_table[key] = bits[layer, p_idx].tolist()
            m2k = mse_to_kl_map[key]
            m2k_raw = mse_to_kl_unboosted[key]
            step_bytes = gu_step_bytes if p_idx == 0 else dn_step_bytes
            row_ovh = rows_gu if p_idx == 0 else rows_dn
            part_bytes = num_experts * row_ovh + float(bits[layer, p_idx].sum().item()) * step_bytes
            active_expert_bytes += part_bytes * visits * (config.experts_per_token / num_experts)
            part_tile_mult = 2.0 if p_idx == 0 else 1.0
            for e in range(num_experts):
                b_e = int(bits[layer, p_idx, e].item())
                c_val = float(costs[layer, p_idx, e, b_e - 2].item())
                pred_kl += c_val * m2k
                pred_kl_unboosted += c_val * m2k_raw
                eb = float(row_ovh) + float(b_e) * step_bytes
                lu = part_tile_mult * (2.0 if b_e >= 4 else 1.0)
                for rname, rtensor in all_read_rates.items():
                    rv = float(rtensor[layer, e].item())
                    real_bw_metrics[rname] += rv * eb
                    hip_lookup_metrics[rname] += rv * lu

    if args.out_json:
        obj = {
            "target_expert_gb": args.target_expert_gb,
            "effective_expert_budget_bytes": int(round(budget_bytes)),
            "allocated_expert_bytes": int(round(used_bytes)),
            "allocated_expert_gb": round(used_bytes / 1e9, 6),
            "active_expert_gb_tok": round(active_expert_bytes / 1e9, 4),
            "bw_mode": bw_mode,
            "bw_weight": bw_weight,
            "hip_lookup_weight": hip_lookup_weight,
            "bw_tradeoff_beta": round(bw_tradeoff_beta, 6),
            "predicted_kl_sum": round(pred_kl, 6),
            "predicted_kl_sum_unboosted": round(pred_kl_unboosted, 6),
            "solver_exact_dp": bool(solver_info.get("exact_dp", False)),
            "solver_backend": str(solver_info.get("solver", "unknown")),
            "solver_dual_gap": float(solver_info.get("dual_gap", 0.0)),
            "solver_active_items": int(solver_info.get("active_items", 0)),
            "least": least,
            "most": most,
            "experts": experts_table,
        }
        if fixed_loader_bytes > 0:
            obj["fixed_loader_weight_bytes"] = fixed_loader_bytes
            obj["hip_loader_weight_bytes"] = int(round(used_bytes)) + fixed_loader_bytes
            obj["hip_loader_weight_gb_weights_only"] = round((used_bytes + fixed_loader_bytes) / 1e9, 6)
        if max_loader_weight_gb is not None:
            obj["max_loader_weight_gb_weights_only"] = float(max_loader_weight_gb)
        if "mtp0" in real_bw_metrics:
            obj["real_active_expert_gb_tok"] = round(real_bw_metrics["mtp0"] / 1e9, 4)
            obj["hip_lookup_units_mtp0"] = round(hip_lookup_metrics["mtp0"], 3)
        for p_width in (2, 3, 4):
            if f"verify_p{p_width}_pass" in real_bw_metrics:
                obj[f"verify_p{p_width}_expert_gb_pass"] = round(real_bw_metrics[f"verify_p{p_width}_pass"] / 1e9, 4)
                obj[f"verify_p{p_width}_expert_gb_per_tok"] = round(real_bw_metrics[f"verify_p{p_width}_per_tok"] / 1e9, 4)
                obj[f"hip_lookup_units_verify_p{p_width}_pass"] = round(hip_lookup_metrics[f"verify_p{p_width}_pass"], 3)
        if native_nvfp4_report is not None:
            obj["native_nvfp4_pricing"] = native_nvfp4_report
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
        real_str = (
            f", real_mtp0={real_bw_metrics['mtp0'] / 1e9:.4f} GB/tok" if "mtp0" in real_bw_metrics else ""
        )
        mtp_str = "".join(
            f", verify_p{k}_pass={real_bw_metrics[f'verify_p{k}_pass'] / 1e9:.4f} GB"
            for k in (2, 3, 4)
            if f"verify_p{k}_pass" in real_bw_metrics
        )
        print(
            f"Assembled fit-{args.name}: {total_stored / 1e9:.4f} GB experts, "
            f"unif_active={active_expert_bytes / 1e9:.4f} GB/tok{real_str}{mtp_str} "
            f"(mode={bw_mode}, bw_w={bw_weight}, exact_dp={solver_info.get('exact_dp')}, "
            f"pred_kl={pred_kl:.5f}, unboosted={pred_kl_unboosted:.5f}) in {time.time() - started:.1f}s\n"
            f"  gate-up: {gu_hist} (mean {flat_gu.float().mean():.3f})\n"
            f"  down   : {dn_hist} (mean {flat_dn.float().mean():.3f})",
            flush=True,
        )
        if native_nvfp4_report is not None:
            print(f"  [native NVFP4 4.5-bpw pricing]: {json.dumps(native_nvfp4_report)}", flush=True)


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
    a.add_argument("--fixed-loader-bytes", type=int, default=0, help="exact fixed non-expert loader weight bytes (dense + small + LUTs + metas)")
    a.add_argument("--max-loader-weight-gb", type=float, default=None, help="optional strict cap on total weights-only loader footprint (GB)")
    a.add_argument("--least", type=int, default=2)
    a.add_argument("--most", type=int, default=5)
    a.add_argument("--min-dkl", type=float, default=1e-4)
    a.add_argument("--use-raw-only", action="store_true")
    a.add_argument("--shrink-negative", action="store_true", help="shrink negative/noisy delta_kl parts toward pooled positive median slope")
    a.add_argument("--shrink-weight", type=float, default=0.5, help="shrinkage weight toward median slope for noisy parts")
    a.add_argument("--boost", default="", help='optional per-part sensitivity multipliers, e.g. "layer6.gate-up:2.5,layer23.down:1.5"')
    a.add_argument("--bw-weight", type=float, default=0.0, help="active-bandwidth penalty weight (0.0=static VRAM)")
    a.add_argument(
        "--hip-lookup-weight",
        type=float,
        default=0.0,
        help="optional extra penalty on HIP 4/5-bit 2x lookup cost (engine_hip.hip:2852; 0.0=off)",
    )
    a.add_argument(
        "--bw-mode",
        default="legacy_visits",
        choices=("legacy_visits", "routing_mtp0", "verify_p2", "verify_p3", "verify_p4", "routing_mtp2", "routing_mtp3", "routing_mtp4"),
        help="bandwidth pricing objective: legacy visit multiplier, real MTP=0 routing selections, or P-token verify-width union proxies (P = K_drafts + 1; routing_mtp* kept as aliases)",
    )
    a.add_argument("--statistics", default=None, help="Stage 2 statistics name (required for routing_* --bw-mode; optional for real-BW reporting in legacy mode)")
    a.add_argument("--price-native-nvfp4", action="store_true", help="log in-memory discrete Lagrangian pricing of adding lossless 4.5-bpw NVFP4 on L0..nvfp4-layers-1")
    a.add_argument("--nvfp4-layers", type=int, default=20, help="number of leading layers stored natively in NVFP4 (default 20 for Inkling-2-Mini)")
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

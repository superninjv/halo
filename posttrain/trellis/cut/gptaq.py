# SPDX-License-Identifier: FSL-1.1-ALv2
"""Regularized Asymmetric GPTQ (GPTAQ / Qronos) for Inkling 2 Mini's 3x looped MoE.

Standard GPTQ fits each matrix Q to uncut activations X_u:
    min_Q || (W - Q) X_u^T ||_F^2.
In a 48-visit looped MoE, quantization error from earlier layers and earlier loop visits
accumulates into drifted inputs X_q != X_u. Regularized asymmetric GPTQ minimizes:
    min_Q || W X_u^T - Q X_q^T ||_F^2 + lambda || Q - W ||_F^2,
whose exact closed-form continuous target is:
    W* = W + drift_alpha * W @ (H_uq - H_qq) @ (H_qq + lambda I)^{-1},
where H_qq = X_q^T X_q (symmetric PSD) and H_uq = X_u^T X_q (non-symmetric).

Crucially, writing W* in residual form ensures unseen/rank-deficient directions of H_qq
revert cleanly to W* -> W instead of shrinking W toward zero. After solving W*, we invoke
our standard trellis GPTQ solver (`fit_group` / `fit_row_split_layer`) against H_qq.

3-stage looped-MoE schedule:
  1. Prelude (L0..L5): sequential layer-by-layer GPTAQ (`gate-up`, then `down` using the
     just-quantized `Q_gu` activations so `down` also cancels `Q_gu` error).
  2. 3x Looped Core (L6..L17): initialized from a clean PTQ base (e.g. YAQA fit), runs the
     3 loop passes accumulating (H_qq, H_uq) across all 3 passes for `gate-up`, refits
     L6..L17 `gate-up`, then runs the 3 passes with the new `Q_gu` to accumulate and refit
     L6..L17 `down` (optional multiple fixed-point sweeps).
  3. Coda (L18..L23) + optional unembed: sequential layer-by-layer GPTAQ right before logits.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from cut import fast_bf16, fit_dense
from cut import trellis as trellis_code
from cut.fit import (
    BLOCK_COLUMNS,
    EXPERTS_TOGETHER,
    LOOK_AHEAD_COLUMNS,
    cost_of,
    decibels,
    fit_group,
    fit_row_split_layer,
    inverse_factor,
    optimal_h_scale_factor,
)
from cut.grids import BLOCK_GROUP, OUTPUT_TABLE, MemberCut
from cut.score import read_documents
from cut.streamed import HalfLayer, checkpoint_directory, load_model
from cut.vllm_kernels import grouped_gemm, softcapped_swiglu

# Default ridge damping on H_qq for the drift solve (higher than GPTQ's 0.01 to avoid drift overfit).
DEFAULT_DRIFT_DAMP = 0.05
# Maximum relative Frobenius shift ||W* - W||_F / ||W||_F allowed per expert before clipping.
DEFAULT_MAX_REL_SHIFT = 0.25


def _split_to_interleaved(w: torch.Tensor) -> torch.Tensor:
    """Convert UnpackedLayer split gate_up [E, 2I, D] ([gate, up]) to checkpoint interleaved [g0, u0, ...]."""
    e, two_i, d = w.shape
    return w.view(e, 2, two_i // 2, d).transpose(1, 2).reshape(e, two_i, d).contiguous()


def _interleaved_to_split(w: torch.Tensor) -> torch.Tensor:
    """Convert checkpoint interleaved gate_up [E, 2I, D] ([g0, u0, ...]) to UnpackedLayer split [gate, up]."""
    e, two_i, d = w.shape
    return w.view(e, two_i // 2, 2, d).transpose(1, 2).reshape(e, two_i, d).contiguous()


@torch.no_grad()
def solve_gptaq_target(
    weight: torch.Tensor,
    h_qq: torch.Tensor,
    h_diff: torch.Tensor,
    damp_ratio: float = DEFAULT_DRIFT_DAMP,
    drift_alpha: float = 1.0,
    max_rel_shift: float = DEFAULT_MAX_REL_SHIFT,
    is_h_uq: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compute regularized asymmetric target W* = W + drift_alpha * W @ H_diff @ (H_qq + lam I)^{-1}
    AND return the exact coherent regularized metric M = H_qq + lam I so GPTQ coding and scale
    refinement minimize the EXACT SAME ridge objective (no double-damping mismatch!).

    Inputs:
      weight: [..., rows, cols] fp32
      h_qq:   [..., cols, cols] fp32 (X_q^T S X_q)
      h_diff: [..., cols, cols] fp32 ((X_u - X_q)^T S X_q directly, or H_uq if is_h_uq=True)
    Works in fp64 in row/expert chunks to keep peak temp VRAM < 1.2 GB even for unembed [200058, 2304].
    Returns (w_star fp32, metric_m fp32, diagnostics dict).
    """
    single = weight.ndim == 2
    if single:
        weight = weight.unsqueeze(0)
        h_qq = h_qq.unsqueeze(0)
        h_diff = h_diff.unsqueeze(0)

    count, rows, cols = weight.shape
    device = weight.device
    eye = torch.eye(cols, dtype=torch.float64, device=device)
    out = torch.empty_like(weight, dtype=torch.float32)
    metric_out = torch.empty_like(h_qq, dtype=torch.float32)
    rel_shifts = []
    clipped = 0

    chunk = 4
    row_chunk = 32_768
    for first in range(0, count, chunk):
        end = min(first + chunk, count)
        qq64 = 0.5 * (h_qq[first:end].double() + h_qq[first:end].double().transpose(-1, -2))
        diff64 = (h_diff[first:end].double() - qq64) if is_h_uq else h_diff[first:end].double()

        diag_mean = qq64.diagonal(dim1=-2, dim2=-1).mean(-1)  # [G]
        lam = torch.where(diag_mean > 0, damp_ratio * diag_mean, torch.ones_like(diag_mean))
        reg = qq64 + lam[:, None, None] * eye
        metric_out[first:end] = reg.float()
        chol = torch.linalg.cholesky(reg)
        # Solve reg @ X = diff64^T  =>  K = X^T = diff64 @ reg^{-1}  ([G, cols, cols]).
        gain_k = torch.cholesky_solve(diff64.transpose(-1, -2), chol).transpose(-1, -2)
        seen = (diag_mean > 0)[:, None, None]
        gain_k = torch.where(seen, drift_alpha * gain_k, torch.zeros_like(gain_k))

        # Multiply W @ K in row chunks so huge unembed [1, 200058, 2304] stays < 0.6 GB temp fp64!
        w_norm_sq = torch.zeros(end - first, dtype=torch.float64, device=device)
        s_norm_sq = torch.zeros(end - first, dtype=torch.float64, device=device)
        for r0 in range(0, rows, row_chunk):
            r1 = min(rows, r0 + row_chunk)
            w_rc = weight[first:end, r0:r1].double()
            s_rc = torch.matmul(w_rc, gain_k)
            w_norm_sq += w_rc.square().sum(dim=(-1, -2))
            s_norm_sq += s_rc.square().sum(dim=(-1, -2))
            out[first:end, r0:r1] = s_rc.float()  # temporarily hold shift in out
            del w_rc, s_rc

        rel = (s_norm_sq.sqrt() / w_norm_sq.sqrt().clamp(min=1e-12)).tolist()
        for i, r_val in enumerate(rel):
            rel_shifts.append(r_val)
            scale_c = 1.0
            if r_val > max_rel_shift:
                scale_c = max_rel_shift / r_val
                clipped += 1
            if scale_c != 1.0:
                out[first + i].mul_(scale_c)
            out[first + i].add_(weight[first + i])
        del qq64, diff64, reg, chol, gain_k

    diag = {
        "mean_rel_shift": sum(rel_shifts) / max(len(rel_shifts), 1),
        "max_rel_shift": max(rel_shifts) if rel_shifts else 0.0,
        "clipped_experts": clipped,
    }
    return (out[0] if single else out), (metric_out[0] if single else metric_out), diag


def _fit_whole_layer_from_targets(
    name: str,
    target_w: torch.Tensor,
    orig_w: torch.Tensor,
    metric_m: torch.Tensor,
    bits_of: torch.Tensor,
    block_columns: int = 32,
    look_ahead: int = LOOK_AHEAD_COLUMNS,
    scale_multipliers: dict[int, float] | None = None,
    refine_scale: bool = True,
) -> tuple[float, float, int]:
    """Fit whole-expert trellis files using drift-adjusted `target_w` and coherent metric `M = H_qq + lam I`."""
    scale_multipliers = scale_multipliers or {}
    device = target_w.device
    for old_p in trellis_code.packed_files(name):
        old_p.unlink()
    base_scale = orig_w.square().mean((1, 2)).sqrt()
    base_scale = torch.where(base_scale > 0, base_scale, torch.ones_like(base_scale))

    for b in sorted(set(bits_of.tolist())):
        chosen = torch.where(bits_of == b)[0]
        trellis = trellis_code.load_trellis(b, device)
        eff_scale = base_scale * float(scale_multipliers.get(b, 1.0))
        refined_scale = eff_scale.clone()
        starts, planes = [], []
        for first in range(0, len(chosen), EXPERTS_TOGETHER):
            group = chosen[first : first + EXPERTS_TOGETHER]
            targets = target_w[group] / eff_scale[group, None, None]
            g_mom = metric_m[group.cpu()].to(device)
            # damping_ratio=0.0 because metric_m is ALREADY M = H_qq + lam I!
            windows, choice = fit_group(trellis, targets, inverse_factor(g_mom, damping_ratio=0.0), block_columns, look_ahead)
            if refine_scale:
                vals = trellis.values(windows, choice)
                for loc_i, g_e in enumerate(group.tolist()):
                    q_e = vals[loc_i] * eff_scale[g_e]
                    a_opt = optimal_h_scale_factor(target_w[g_e], q_e, g_mom[loc_i])
                    refined_scale[g_e] = eff_scale[g_e] * a_opt
            st, pls = trellis_code.pack_code(windows, choice, b)
            starts.append(st)
            planes.append(pls)
        extra = {"experts": chosen.to(torch.int32), "scale": refined_scale[chosen]}
        path = trellis_code.cache_directory() / f"{name}.b{b}.safetensors"
        trellis_code.save_packed(path, starts, planes, extra)

    decoded = target_w.clone()
    trellis_code.decode_layer(name, decoded)
    cost = size = 0.0
    for e_idx in range(target_w.shape[0]):
        m_e = metric_m[e_idx].to(device)
        size += cost_of(target_w[e_idx], torch.zeros_like(target_w[e_idx]), m_e).item()
        cost += cost_of(target_w[e_idx], decoded[e_idx], m_e).item()
    stored = sum(path.stat().st_size for path in trellis_code.packed_files(name))
    return cost, size, stored


def _extract_mlp_normed_and_residual(
    model: Model,
    fast_w: fast_bf16.FastWeights,
    layer: int,
    hidden: torch.Tensor,
    blocks: list[torch.Tensor],
    messages: torch.Tensor | None,
    batch: fast_bf16.PackedBatch,
    kcfg: fast_bf16.KernelConfig,
    wo_capture: list | None = None,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Run the attention + depth-mix half of a visit, returning (mlp_normed bf16, residual fp32, is_boundary)."""
    config = model.config
    weights = model.weights
    prefix = f"layers.{layer}."
    sliding = config.is_sliding(layer)
    eps = config.rms_norm_epsilon

    if layer == 0:
        mixed = [hidden.float()] * 3
    else:
        dm = fast_bf16.depth_mix_fp32(weights[f"attn_res.attn_queries.{layer - 1}"], blocks + [hidden], config.hidden_size, eps)
        mixed = [dm[0], dm[0], dm[0]] if sliding else [dm[0], dm[1], dm[2]]
    if messages is not None:
        mixed = [
            fast_bf16.message_gate_fp32(model, fast_w, prefix, which, m_in, msg)
            for which, m_in, msg in zip(("attn", "k", "v"), mixed, messages[:3])
        ]
    if not sliding:
        normed = [fast_bf16.rms_norm_bf16(m_in, weights[prefix + f"{w}_input_norm.weight"], eps) for w, m_in in zip("qkv", mixed)]
    elif messages is None:
        n0 = fast_bf16.rms_norm_bf16(mixed[0], weights[prefix + "attn_norm.weight"], eps)
        normed = [n0, n0, n0]
    else:
        normed = [fast_bf16.rms_norm_bf16(m_in, weights[prefix + "attn_norm.weight"], eps) for m_in in mixed]

    attn_obs = (lambda which, inp: wo_capture.append(inp) if which == "output" else None) if wo_capture is not None else None
    attended = fast_bf16.attention_fast_bf16(model, fast_w, layer, normed[0], normed[1], normed[2], batch, kcfg, attention_observer=attn_obs)
    attended = fast_bf16.short_conv_varlen(attended, fast_w.sconv_2d[prefix + "attn_sconv.weight"], batch.positions)

    is_boundary = config.is_block_boundary(layer)
    next_blocks = blocks + [hidden] if is_boundary else blocks
    residual = attended.float() if is_boundary else hidden.float() + attended.float()
    mlp_input = fast_bf16.depth_mix_fp32(weights[f"attn_res.mlp_queries.{layer}"], next_blocks + [residual], config.hidden_size, eps)[0]
    if messages is not None:
        mlp_input = fast_bf16.message_gate_fp32(model, fast_w, prefix, "mlp", mlp_input, messages[3])
    mlp_normed = fast_bf16.rms_norm_bf16(mlp_input, weights[prefix + "mlp_norm.weight"], eps)
    return mlp_normed, residual, is_boundary


def _route_tokens(model: Model, layer: int, mlp_normed: torch.Tensor):
    config = model.config
    gp = f"layers.{layer}.mlp.gate."
    scores = torch.sigmoid(F.linear(mlp_normed.float(), model.weights[gp + "weight"]))
    chosen = torch.topk(scores + model.weights[gp + "bias"], config.experts_per_token, dim=-1).indices
    rw = scores.gather(1, chosen)
    rw = (rw / (rw.sum(-1, keepdim=True) + 1e-20)) * config.route_scale
    flat_ch = chosen.reshape(-1)
    perm = torch.argsort(flat_ch, stable=True).to(torch.int32)
    counts = torch.bincount(flat_ch, minlength=config.experts)
    offsets = torch.empty(config.experts + 1, dtype=torch.int32, device=mlp_normed.device)
    offsets[0] = 0
    torch.cumsum(counts, 0, out=offsets[1:])
    return perm, offsets, rw


@torch.no_grad()
def _accumulate_pair_moments(
    h_qq: torch.Tensor,
    h_diff: torch.Tensor,
    x_u: torch.Tensor,
    x_q: torch.Tensor,
    perm_q: torch.Tensor,
    offsets_q: torch.Tensor,
    rw_q: torch.Tensor,
    gather_rows: bool,
    extra_tok_sqrt_w: torch.Tensor | None = None,
) -> None:
    """Accumulate H_qq += sum s_t x_q x_q^T and H_diff += sum s_t (x_u - x_q) x_q^T directly
    (avoiding cancellation error from subtracting two independently rounded TF32 Grams)."""
    num_experts = h_qq.shape[0]
    topk = rw_q.shape[1]
    flat_w = rw_q.reshape(-1)[perm_q]
    tok_idx = perm_q.long() // topk
    if extra_tok_sqrt_w is not None:
        flat_w = flat_w * extra_tok_sqrt_w[tok_idx]
    off_cpu = offsets_q.tolist()
    if gather_rows:
        xq_s = x_q[tok_idx].float() * flat_w[:, None]
        dx_s = (x_u[tok_idx].float() - x_q[tok_idx].float()) * flat_w[:, None]
    else:
        xq_s = x_q.float() * flat_w[:, None]
        dx_s = (x_u.float() - x_q.float()) * flat_w[:, None]

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        for e in range(num_experts):
            s, end = off_cpu[e], off_cpu[e + 1]
            if s == end:
                continue
            xq_e = xq_s[s:end]
            dx_e = dx_s[s:end]
            h_qq[e].addmm_(xq_e.T, xq_e)
            h_diff[e].addmm_(dx_e.T, xq_e)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def run_gptaq_fit(
    directory: Path,
    documents: list[list[int]],
    out_name: str,
    bits_table_path: Path,
    dense_cut_name: str,
    init_loop_fit_name: str,
    work_dir: Path,
    damp_ratio: float = DEFAULT_DRIFT_DAMP,
    drift_alpha: float = 1.0,
    max_rel_shift: float = DEFAULT_MAX_REL_SHIFT,
    block_columns: int = 32,
    micro_batch_tokens: int = fast_bf16.DEFAULT_BATCH_TOKENS,
    scale_multipliers: dict[int, float] | None = None,
    fit_output_grid: str = "",
    fit_output_clip: bool = False,
    fit_wo: bool = False,
) -> dict:
    """Run 3-stage looped-MoE GPTAQ fitting (Prelude L0..5 -> 3x Loop L6..17 -> Coda L18..23).

    Uses StreamedExperts (1 layer on card at a time, peak VRAM <20 GB, peak RAM <16 GB).
    Temporary loop (H_qq, H_uq) matrices live in `work_dir` and are cleaned up automatically.
    """
    kcfg = fast_bf16.KernelConfig()
    work_dir.mkdir(parents=True, exist_ok=True)
    bits_json = json.loads(bits_table_path.read_text())
    is_tiled = "tiles" in bits_json
    tile_rows = int(bits_json.get("tile_rows", 32))

    # Load uncut model (streamed) and quantized-dense model (streamed).
    uncut_model = load_model(directory, cut=None, resident=False)
    config = uncut_model.config
    dense_cut = MemberCut(
        [f"0-{config.num_layers - 1}:attention:fit={dense_cut_name}", f"0-{config.num_layers - 1}:output:fit={dense_cut_name}"],
        config.num_layers,
    )
    quant_model = load_model(directory, cut=dense_cut, resident=False)
    uncut_fw = fast_bf16.FastWeights(uncut_model)
    quant_fw = fast_bf16.FastWeights(quant_model)
    device = uncut_model.device
    num_experts = config.experts
    hidden_size = config.hidden_size
    inter_size = config.expert_intermediate_size

    # Pack documents into micro-batches.
    mbs: list[list[list[int]]] = [[]]
    cur_tok = 0
    for doc in documents:
        if mbs[-1] and cur_tok + len(doc) > micro_batch_tokens:
            mbs.append([])
            cur_tok = 0
        mbs[-1].append(doc)
        cur_tok += len(doc)

    table = uncut_model.weights["embed.weight"]
    states = []
    for mb_docs in mbs:
        batch = fast_bf16.PackedBatch(mb_docs, config, device, kcfg)
        rows = table[batch.token_ids.to(table.device)].to(device)
        h0 = fast_bf16.rms_norm_bf16(rows, uncut_model.weights["embed_norm.weight"], config.rms_norm_epsilon).cpu()
        states.append(
            {
                "batch": batch,
                "hu": h0.clone(),
                "hq": h0.clone(),
                "bu": [],
                "bq": [],
                "before_u": None,
                "before_q": None,
                "prev_u": None,
                "prev_q": None,
            }
        )

    def fit_part_from_pair(layer: int, part: str, orig_w: torch.Tensor, h_qq: torch.Tensor, h_diff: torch.Tensor) -> torch.Tensor:
        # UnpackedLayer holds gate-up in split [gate, up] order, while packed trellis files & Cut.experts
        # expect checkpoint interleaved [g0, u0, ...] order! Convert before solve/pack and convert back on decode.
        orig_pack = _split_to_interleaved(orig_w) if part == "gate-up" else orig_w
        w_star, metric_m, diag = solve_gptaq_target(
            orig_pack, h_qq, h_diff, damp_ratio=damp_ratio, drift_alpha=drift_alpha, max_rel_shift=max_rel_shift
        )
        fit_name = f"layer{layer}.{part}.fit-{out_name}"
        if is_tiled:
            t_bits = torch.tensor(bits_json["tiles"][f"layer{layer}.{part}"], dtype=torch.int64)
            cost, size, stored = fit_row_split_layer(
                fit_name,
                w_star,
                metric_m.cpu(),
                t_bits,
                tile_rows=tile_rows,
                block_columns=block_columns,
                scale_multipliers=scale_multipliers,
                orig_matrices=orig_pack,
                per_tile_scale=True,
                refine_scale=True,
                damping_ratio=0.0,
            )
        else:
            b_of = torch.tensor([int(round(x)) for x in bits_json["experts"][f"layer{layer}.{part}"]], dtype=torch.int64, device=device)
            cost, size, stored = _fit_whole_layer_from_targets(
                fit_name,
                w_star,
                orig_pack,
                metric_m.cpu(),
                b_of,
                block_columns=block_columns,
                scale_multipliers=scale_multipliers,
                refine_scale=True,
            )
        decoded = orig_pack.clone()
        trellis_code.decode_layer(fit_name, decoded)
        print(
            f"GPTAQ L{layer:02d}.{part:7s}: {stored / 1e6:.1f} MB, dB={decibels(cost, size):.2f}, "
            f"shift mean={diag['mean_rel_shift']:.4f} max={diag['max_rel_shift']:.4f} clip={diag['clipped_experts']}",
            flush=True,
        )
        del metric_m
        return _interleaved_to_split(decoded) if part == "gate-up" else decoded

    # Optional dense output dictionary when --fit-wo or --fit-output-grid is enabled.
    out_dense_packed = None
    out_dense_meta = None
    if fit_wo or fit_output_grid:
        from safetensors import safe_open
        src_dense = fit_dense.dense_path(dense_cut_name)
        with safe_open(src_dense, framework="pt", device="cpu") as sf:
            out_dense_meta = dict(sf.metadata() or {})
        out_dense_packed = load_file(src_dense)

    def fit_wo_layer(layer: int, h_qq_wo: torch.Tensor, h_diff_wo: torch.Tensor) -> None:
        tname = f"layers.{layer}.attn.wo_ud.weight"
        orig_wo = uncut_model.weights[tname].float()
        w_star_wo, m_wo, diag_wo = solve_gptaq_target(
            orig_wo, h_qq_wo.float(), h_diff_wo.float(), damp_ratio=damp_ratio, drift_alpha=drift_alpha, max_rel_shift=max_rel_shift
        )
        # Fit block6 against coherent metric m_wo!
        numbers, scales, plain_db, fitted_db = fit_dense.fit_matrix(w_star_wo, m_wo, bits=6, group=BLOCK_GROUP, clip=False, damping_ratio=0.0)
        for stale in [k for k in list(out_dense_packed.keys()) if k.startswith(f"{tname}.")]:
            del out_dense_packed[stale]
        out_dense_packed[f"{tname}.numbers"] = numbers.cpu()
        out_dense_packed[f"{tname}.scales"] = scales[:, ::BLOCK_GROUP].half().contiguous().cpu()
        out_dense_meta[f"{tname}.grid"] = "block6"
        # Plug updated Q_wo immediately into quant_model and quant_fw!
        q_wo = (numbers.float() * scales).to(device)
        quant_model.weights[tname] = q_wo
        quant_fw.bf16[tname] = q_wo.to(torch.bfloat16).contiguous()
        print(
            f"GPTAQ L{layer:02d}.wo_ud  : block6 plain={plain_db:.2f}dB fitted={fitted_db:.2f}dB, "
            f"shift={diag_wo['mean_rel_shift']:.4f}",
            flush=True,
        )
        del orig_wo, w_star_wo, m_wo, numbers, scales, q_wo

    def advance_layer_sequential(layer: int):
        """Sequential GPTAQ for a 1x layer (prelude L0..5 or coda L18..23)."""
        uncut_model.expert_layers.load(layer)
        u_gu_f32 = uncut_model.expert_layers[layer].gate_up.float().clone()
        u_dn_f32 = uncut_model.expert_layers[layer].down.float().clone()
        u_gu_bf16 = u_gu_f32.to(torch.bfloat16)
        u_dn_bf16 = u_dn_f32.to(torch.bfloat16)

        h_qq_gu = torch.zeros((num_experts, hidden_size, hidden_size), dtype=torch.float32, device=device)
        h_uq_gu = torch.zeros((num_experts, hidden_size, hidden_size), dtype=torch.float32, device=device)
        wo_dim = config.query_heads * config.head_size
        h_qq_wo = torch.zeros((wo_dim, wo_dim), dtype=torch.float64, device=device) if fit_wo else None
        h_diff_wo = torch.zeros((wo_dim, wo_dim), dtype=torch.float64, device=device) if fit_wo else None

        # Cache per-mb attention outputs & mlp_normed on CPU so we run attention once per layer!
        cached_mb = []
        for st in states:
            batch = st["batch"]
            hu = st["hu"].to(device)
            hq = st["hq"].to(device)
            bu = [b.to(device) for b in st["bu"]]
            bq = [b.to(device) for b in st["bq"]]
            wu_cap = [] if fit_wo else None
            wq_cap = [] if fit_wo else None
            mu_n, res_u, is_b = _extract_mlp_normed_and_residual(uncut_model, uncut_fw, layer, hu, bu, None, batch, kcfg, wo_capture=wu_cap)
            mq_n, res_q, _ = _extract_mlp_normed_and_residual(quant_model, quant_fw, layer, hq, bq, None, batch, kcfg, wo_capture=wq_cap)
            if fit_wo and wu_cap and wq_cap:
                gu_a = wu_cap[0].double()
                gq_a = wq_cap[0].double()
                h_qq_wo.addmm_(gq_a.T, gq_a)
                h_diff_wo.addmm_((gu_a - gq_a).T, gq_a)
                del gu_a, gq_a
            perm_q, off_q, rw_q = _route_tokens(quant_model, layer, mq_n)
            _accumulate_pair_moments(h_qq_gu, h_uq_gu, mu_n, mq_n, perm_q, off_q, rw_q, gather_rows=True)
            cached_mb.append((mu_n.cpu(), mq_n.cpu(), res_u.cpu(), res_q.cpu(), is_b))
            del hu, hq, bu, bq, mu_n, mq_n, res_u, res_q, perm_q, off_q, rw_q

        if fit_wo:
            fit_wo_layer(layer, h_qq_wo, h_diff_wo)
            del h_qq_wo, h_diff_wo

        # Fit gate-up via GPTAQ!
        q_gu_bf16 = fit_part_from_pair(layer, "gate-up", u_gu_f32, h_qq_gu, h_uq_gu).to(torch.bfloat16)
        del h_qq_gu, h_uq_gu

        # Now accumulate down moments using JUST-QUANTIZED q_gu_bf16 vs UNCUT u_gu_bf16!
        h_qq_dn = torch.zeros((num_experts, inter_size, inter_size), dtype=torch.float32, device=device)
        h_uq_dn = torch.zeros((num_experts, inter_size, inter_size), dtype=torch.float32, device=device)
        for mu_c, mq_c, _, _, _ in cached_mb:
            mu_n = mu_c.to(device)
            mq_n = mq_c.to(device)
            perm_q, off_q, rw_q = _route_tokens(quant_model, layer, mq_n)
            tot = mq_n.shape[0] * config.experts_per_token
            gu_q = grouped_gemm(mq_n, q_gu_bf16, perm_q, off_q, tot, topk=config.experts_per_token, gather=True)
            act_q = softcapped_swiglu(gu_q, config.gate_cap, config.up_cap)
            del gu_q
            gu_u = grouped_gemm(mu_n, u_gu_bf16, perm_q, off_q, tot, topk=config.experts_per_token, gather=True)
            act_u = softcapped_swiglu(gu_u, config.gate_cap, config.up_cap)
            del gu_u
            _accumulate_pair_moments(h_qq_dn, h_uq_dn, act_u, act_q, perm_q, off_q, rw_q, gather_rows=False)
            del mu_n, mq_n, perm_q, off_q, rw_q, act_q, act_u

        # Fit down via GPTAQ!
        q_dn_bf16 = fit_part_from_pair(layer, "down", u_dn_f32, h_qq_dn, h_uq_dn).to(torch.bfloat16)
        del h_qq_dn, h_uq_dn

        # Advance both uncut and quantized states through this layer's MoE + post-MLP conv.
        prefix = f"layers.{layer}."
        uncut_model.expert_layers[layer].gate_up = u_gu_bf16
        uncut_model.expert_layers[layer].down = u_dn_bf16
        for st, (mu_c, mq_c, res_u_c, res_q_c, is_b) in zip(states, cached_mb):
            batch = st["batch"]
            mu_n, mq_n = mu_c.to(device), mq_c.to(device)
            res_u, res_q = res_u_c.to(device), res_q_c.to(device)
            eu = fast_bf16.experts_fast_bf16(uncut_model, layer, mu_n, kcfg)
            eu = fast_bf16.short_conv_varlen(eu, uncut_fw.sconv_2d[prefix + "mlp_sconv.weight"], batch.positions)
            if is_b:
                st["bu"].append(st["hu"])
            st["hu"] = (res_u + eu.float()).to(torch.bfloat16).cpu()

            quant_model.expert_layers.loaded = HalfLayer(q_gu_bf16, q_dn_bf16)
            quant_model.expert_layers.loaded_index = layer
            eq = fast_bf16.experts_fast_bf16(quant_model, layer, mq_n, kcfg)
            eq = fast_bf16.short_conv_varlen(eq, quant_fw.sconv_2d[prefix + "mlp_sconv.weight"], batch.positions)
            if is_b:
                st["bq"].append(st["hq"])
            st["hq"] = (res_q + eq.float()).to(torch.bfloat16).cpu()
            del mu_n, mq_n, res_u, res_q, eu, eq

        uncut_model.expert_layers.drop()
        quant_model.expert_layers.drop()
        del u_gu_f32, u_dn_f32, u_gu_bf16, u_dn_bf16, q_gu_bf16, q_dn_bf16, cached_mb
        torch.cuda.empty_cache()

    def run_loop_stage():
        """Stage 2: 3-pass looped core L6..L17 (first gate-up across 3 passes, then down across 3 passes)."""
        # Snapshot entry states at loop_start so we can replay the 3 passes cleanly for gate-up then down.
        entry_states = [
            {"hu": st["hu"].clone(), "hq": st["hq"].clone(), "bu": list(st["bu"]), "bq": list(st["bq"])}
            for st in states
        ]

        def restore_entry():
            for st, es in zip(states, entry_states):
                st["hu"], st["hq"] = es["hu"].clone(), es["hq"].clone()
                st["bu"], st["bq"] = list(es["bu"]), list(es["bq"])
                st["before_u"] = st["before_q"] = st["prev_u"] = st["prev_q"] = None

        def run_3passes_collect(target_part: str, q_gu_source: str, q_dn_source: str, collect_wo: bool = False):
            restore_entry()
            dim = hidden_size if target_part == "gate-up" else inter_size
            wo_dim = config.query_heads * config.head_size
            wo_acc = (
                {
                    l: (
                        torch.zeros((wo_dim, wo_dim), dtype=torch.float64, device="cpu"),
                        torch.zeros((wo_dim, wo_dim), dtype=torch.float64, device="cpu"),
                    )
                    for l in range(config.loop_start, config.loop_end)
                }
                if collect_wo
                else None
            )
            # Clear temp files for L6..L17
            for l in range(config.loop_start, config.loop_end):
                p = work_dir / f"loop_L{l:02d}_{target_part}.safetensors"
                if p.exists():
                    p.unlink()

            loop_visits = [(l, lp) for (l, lp) in uncut_model.visits if config.is_loop_layer(l)]
            for layer, loop_pass in loop_visits:
                uncut_model.expert_layers.load(layer)
                u_gu_bf16 = uncut_model.expert_layers[layer].gate_up.to(torch.bfloat16)
                u_dn_bf16 = uncut_model.expert_layers[layer].down.to(torch.bfloat16)
                uncut_model.expert_layers[layer].gate_up = u_gu_bf16
                uncut_model.expert_layers[layer].down = u_dn_bf16

                q_gu_f32 = torch.zeros_like(u_gu_bf16, dtype=torch.float32)
                q_dn_f32 = torch.zeros_like(u_dn_bf16, dtype=torch.float32)
                trellis_code.decode_layer(f"layer{layer}.gate-up.fit-{q_gu_source}", q_gu_f32)
                trellis_code.decode_layer(f"layer{layer}.down.fit-{q_dn_source}", q_dn_f32)
                q_gu_bf16 = _interleaved_to_split(q_gu_f32).to(torch.bfloat16)
                q_dn_bf16 = q_dn_f32.to(torch.bfloat16)
                del q_gu_f32, q_dn_f32

                quant_model.expert_layers.loaded = HalfLayer(q_gu_bf16, q_dn_bf16)
                quant_model.expert_layers.loaded_index = layer

                h_qq = torch.zeros((num_experts, dim, dim), dtype=torch.float32, device=device)
                h_uq = torch.zeros((num_experts, dim, dim), dtype=torch.float32, device=device)
                h_qq_wo_v = torch.zeros((wo_dim, wo_dim), dtype=torch.float64, device=device) if collect_wo else None
                h_diff_wo_v = torch.zeros((wo_dim, wo_dim), dtype=torch.float64, device=device) if collect_wo else None
                prefix = f"layers.{layer}."

                for st in states:
                    batch = st["batch"]
                    if layer == config.loop_start:
                        if loop_pass == 0:
                            st["before_u"] = (st["hu"], list(st["bu"]))
                            st["before_q"] = (st["hq"], list(st["bq"]))
                        else:
                            st["prev_u"] = (st["bu"][len(st["before_u"][1]) + 1 :], st["hu"])
                            st["prev_q"] = (st["bq"][len(st["before_q"][1]) + 1 :], st["hq"])
                        st["hu"], st["bu"] = st["before_u"][0], list(st["before_u"][1])
                        st["hq"], st["bq"] = st["before_q"][0], list(st["before_q"][1])

                    hu, hq = st["hu"].to(device), st["hq"].to(device)
                    bu = [b.to(device) for b in st["bu"]]
                    bq = [b.to(device) for b in st["bq"]]
                    msg_u = msg_q = None
                    if loop_pass > 0:
                        pb_u = [b.to(device) for b in st["prev_u"][0]]
                        msg_u = fast_bf16.loop_messages_fp32(uncut_model, pb_u, st["prev_u"][1].to(device), layer - config.loop_start)
                        pb_q = [b.to(device) for b in st["prev_q"][0]]
                        msg_q = fast_bf16.loop_messages_fp32(quant_model, pb_q, st["prev_q"][1].to(device), layer - config.loop_start)
                        del pb_u, pb_q

                    wu_cap = [] if collect_wo else None
                    wq_cap = [] if collect_wo else None
                    mu_n, res_u, is_b = _extract_mlp_normed_and_residual(uncut_model, uncut_fw, layer, hu, bu, msg_u, batch, kcfg, wo_capture=wu_cap)
                    mq_n, res_q, _ = _extract_mlp_normed_and_residual(quant_model, quant_fw, layer, hq, bq, msg_q, batch, kcfg, wo_capture=wq_cap)
                    if collect_wo and wu_cap and wq_cap:
                        gu_a = wu_cap[0].double()
                        gq_a = wq_cap[0].double()
                        h_qq_wo_v.addmm_(gq_a.T, gq_a)
                        h_diff_wo_v.addmm_((gu_a - gq_a).T, gq_a)
                        del gu_a, gq_a

                    perm_q, off_q, rw_q = _route_tokens(quant_model, layer, mq_n)
                    if target_part == "gate-up":
                        _accumulate_pair_moments(h_qq, h_uq, mu_n, mq_n, perm_q, off_q, rw_q, gather_rows=True)
                    else:
                        tot = mq_n.shape[0] * config.experts_per_token
                        gu_q = grouped_gemm(mq_n, q_gu_bf16, perm_q, off_q, tot, topk=config.experts_per_token, gather=True)
                        act_q = softcapped_swiglu(gu_q, config.gate_cap, config.up_cap)
                        del gu_q
                        gu_u = grouped_gemm(mu_n, u_gu_bf16, perm_q, off_q, tot, topk=config.experts_per_token, gather=True)
                        act_u = softcapped_swiglu(gu_u, config.gate_cap, config.up_cap)
                        del gu_u
                        _accumulate_pair_moments(h_qq, h_uq, act_u, act_q, perm_q, off_q, rw_q, gather_rows=False)
                        del act_q, act_u

                    eu = fast_bf16.experts_fast_bf16(uncut_model, layer, mu_n, kcfg)
                    eu = fast_bf16.short_conv_varlen(eu, uncut_fw.sconv_2d[prefix + "mlp_sconv.weight"], batch.positions)
                    eq = fast_bf16.experts_fast_bf16(quant_model, layer, mq_n, kcfg)
                    eq = fast_bf16.short_conv_varlen(eq, quant_fw.sconv_2d[prefix + "mlp_sconv.weight"], batch.positions)
                    if is_b:
                        st["bu"].append(st["hu"])
                        st["bq"].append(st["hq"])
                    st["hu"] = (res_u + eu.float()).to(torch.bfloat16).cpu()
                    st["hq"] = (res_q + eq.float()).to(torch.bfloat16).cpu()
                    del hu, hq, bu, bq, msg_u, msg_q, mu_n, mq_n, res_u, res_q, perm_q, off_q, rw_q, eu, eq

                # Accumulate across the 3 loop passes on disk to keep host RAM <16 GB.
                if collect_wo:
                    wo_acc[layer][0].add_(h_qq_wo_v.cpu())
                    wo_acc[layer][1].add_(h_diff_wo_v.cpu())
                    del h_qq_wo_v, h_diff_wo_v
                p = work_dir / f"loop_L{layer:02d}_{target_part}.safetensors"
                if p.exists():
                    prev = load_file(p)
                    h_qq = h_qq + prev["h_qq"].to(device)
                    h_uq = h_uq + prev["h_diff"].to(device)
                save_file({"h_qq": h_qq.cpu(), "h_diff": h_uq.cpu()}, p)
                del h_qq, h_uq, q_gu_bf16, q_dn_bf16
                uncut_model.expert_layers.drop()
                quant_model.expert_layers.drop()
                torch.cuda.empty_cache()

            # Refit all 12 loop layers for `target_part` (and wo_ud if requested) and delete temporary files.
            if collect_wo:
                for layer in range(config.loop_start, config.loop_end):
                    fit_wo_layer(layer, wo_acc[layer][0].to(device), wo_acc[layer][1].to(device))
                del wo_acc
            for layer in range(config.loop_start, config.loop_end):
                p = work_dir / f"loop_L{layer:02d}_{target_part}.safetensors"
                mom = load_file(p)
                uncut_model.expert_layers.load(layer)
                orig = (uncut_model.expert_layers[layer].gate_up if target_part == "gate-up" else uncut_model.expert_layers[layer].down).float()
                fit_part_from_pair(layer, target_part, orig, mom["h_qq"].to(device), mom["h_diff"].to(device))
                uncut_model.expert_layers.drop()
                p.unlink()
                del mom, orig
                torch.cuda.empty_cache()

        # Pass A: fit L6..L17 gate-up (and optional wo_ud!) across all 3 passes (using init_loop_fit_name).
        run_3passes_collect("gate-up", q_gu_source=init_loop_fit_name, q_dn_source=init_loop_fit_name, collect_wo=fit_wo)
        # Pass B: fit L6..L17 down across all 3 passes using newly fitted `out_name` gate-up (and updated wo_ud)!
        run_3passes_collect("down", q_gu_source=out_name, q_dn_source=init_loop_fit_name, collect_wo=False)

        # Final forward through L6..L17 with newly fitted `out_name` (gate-up + down) to feed Coda L18..23!
        restore_entry()
        loop_visits = [(l, lp) for (l, lp) in uncut_model.visits if config.is_loop_layer(l)]
        for layer, loop_pass in loop_visits:
            uncut_model.expert_layers.load(layer)
            uncut_model.expert_layers[layer].gate_up = uncut_model.expert_layers[layer].gate_up.to(torch.bfloat16)
            uncut_model.expert_layers[layer].down = uncut_model.expert_layers[layer].down.to(torch.bfloat16)
            q_gu_f32 = torch.zeros_like(uncut_model.expert_layers[layer].gate_up, dtype=torch.float32)
            q_dn_f32 = torch.zeros_like(uncut_model.expert_layers[layer].down, dtype=torch.float32)
            trellis_code.decode_layer(f"layer{layer}.gate-up.fit-{out_name}", q_gu_f32)
            trellis_code.decode_layer(f"layer{layer}.down.fit-{out_name}", q_dn_f32)
            quant_model.expert_layers.loaded = HalfLayer(_interleaved_to_split(q_gu_f32).to(torch.bfloat16), q_dn_f32.to(torch.bfloat16))
            quant_model.expert_layers.loaded_index = layer
            del q_gu_f32, q_dn_f32
            for st in states:
                batch = st["batch"]
                if layer == config.loop_start:
                    if loop_pass == 0:
                        st["before_u"] = (st["hu"], list(st["bu"]))
                        st["before_q"] = (st["hq"], list(st["bq"]))
                    else:
                        st["prev_u"] = (st["bu"][len(st["before_u"][1]) + 1 :], st["hu"])
                        st["prev_q"] = (st["bq"][len(st["before_q"][1]) + 1 :], st["hq"])
                    st["hu"], st["bu"] = st["before_u"][0], list(st["before_u"][1])
                    st["hq"], st["bq"] = st["before_q"][0], list(st["before_q"][1])
                hu, hq = st["hu"].to(device), st["hq"].to(device)
                bu = [b.to(device) for b in st["bu"]]
                bq = [b.to(device) for b in st["bq"]]
                msg_u = msg_q = None
                if loop_pass > 0:
                    msg_u = fast_bf16.loop_messages_fp32(uncut_model, [b.to(device) for b in st["prev_u"][0]], st["prev_u"][1].to(device), layer - config.loop_start)
                    msg_q = fast_bf16.loop_messages_fp32(quant_model, [b.to(device) for b in st["prev_q"][0]], st["prev_q"][1].to(device), layer - config.loop_start)
                new_hu = fast_bf16.run_visit(uncut_model, uncut_fw, layer, hu, bu, msg_u, batch, kcfg)
                new_hq = fast_bf16.run_visit(quant_model, quant_fw, layer, hq, bq, msg_q, batch, kcfg)
                if config.is_block_boundary(layer):
                    st["bu"].append(st["hu"])
                    st["bq"].append(st["hq"])
                st["hu"] = new_hu.cpu()
                st["hq"] = new_hq.cpu()
                del hu, hq, bu, bq, msg_u, msg_q, new_hu, new_hq
            uncut_model.expert_layers.drop()
            quant_model.expert_layers.drop()
            torch.cuda.empty_cache()

        for st in states:
            st["prev_u"] = st["prev_q"] = None

    started = time.time()
    print(f"=== GPTAQ Stage 1: Prelude L0..L{config.loop_start - 1} ===", flush=True)
    for l in range(config.loop_start):
        advance_layer_sequential(l)

    print(f"=== GPTAQ Stage 2: 3x Looped Core L{config.loop_start}..L{config.loop_end - 1} ===", flush=True)
    run_loop_stage()

    print(f"=== GPTAQ Stage 3: Coda L{config.loop_end}..L{config.num_layers - 1} ===", flush=True)
    for l in range(config.loop_end, config.num_layers):
        advance_layer_sequential(l)

    if fit_output_grid:
        print(f"=== GPTAQ Stage 3b: Output Table ({fit_output_grid}, clip={fit_output_clip}) ===", flush=True)
        h_qq_f = torch.zeros((hidden_size, hidden_size), dtype=torch.float64, device=device)
        h_uq_f = torch.zeros((hidden_size, hidden_size), dtype=torch.float64, device=device)
        for st in states:
            hu = st["hu"].to(device)
            hq = st["hq"].to(device)
            bu = [b.to(device) for b in st["bu"]]
            bq = [b.to(device) for b in st["bq"]]
            fu = fast_bf16.depth_mix_fp32(uncut_model.weights["attn_res.output_query"], bu + [hu], hidden_size, config.rms_norm_epsilon)[0]
            fu = fast_bf16.rms_norm_bf16(fu, uncut_model.weights["norm.weight"], config.rms_norm_epsilon).double()
            fq = fast_bf16.depth_mix_fp32(quant_model.weights["attn_res.output_query"], bq + [hq], hidden_size, config.rms_norm_epsilon)[0]
            fq = fast_bf16.rms_norm_bf16(fq, quant_model.weights["norm.weight"], config.rms_norm_epsilon).double()
            h_qq_f.addmm_(fq.T, fq)
            h_uq_f.addmm_(fu.T, fq)
            del hu, hq, bu, bq, fu, fq
        w_unembed = uncut_model.host_unembedding.to(device=device, dtype=torch.float32)
        h_diff_f = (h_uq_f - h_qq_f).float()
        w_unembed_star, m_unembed, diag_u = solve_gptaq_target(
            w_unembed, h_qq_f.float(), h_diff_f, damp_ratio=damp_ratio, drift_alpha=drift_alpha, max_rel_shift=max_rel_shift
        )
        del w_unembed, h_diff_f
        for stale in [k for k in list(out_dense_packed.keys()) if k.startswith(f"{OUTPUT_TABLE}.")]:
            del out_dense_packed[stale]
        kind, bits = fit_output_grid[:-1], int(fit_output_grid[-1])
        if kind == "trellis":
            starts, planes, eff_sc, thash, plain_db, fitted_db = fit_dense.fit_matrix_trellis(
                w_unembed_star, m_unembed, bits, block_columns=block_columns, damping_ratio=0.0
            )
            out_dense_packed[f"{OUTPUT_TABLE}.start_state"] = starts.cpu()
            out_dense_packed[f"{OUTPUT_TABLE}.scale"] = eff_sc.cpu()
            for p_idx, pl in enumerate(planes):
                out_dense_packed[f"{OUTPUT_TABLE}.plane.{p_idx}"] = pl.cpu()
            out_dense_meta[f"{OUTPUT_TABLE}.grid"] = fit_output_grid
            out_dense_meta[f"{OUTPUT_TABLE}.table_sha256"] = thash
        else:
            group = {"rows": None, "block": BLOCK_GROUP}[kind]
            numbers, scales, plain_db, fitted_db = fit_dense.fit_matrix(
                w_unembed_star, m_unembed, bits, group, clip=fit_output_clip, damping_ratio=0.0
            )
            out_dense_packed[f"{OUTPUT_TABLE}.numbers"] = numbers.cpu()
            kept_scales = scales[:, :1] if group is None else scales[:, ::group].half()
            out_dense_packed[f"{OUTPUT_TABLE}.scales"] = kept_scales.contiguous().cpu()
            out_dense_meta[f"{OUTPUT_TABLE}.grid"] = fit_output_grid
        print(
            f"GPTAQ output ({fit_output_grid}): plain={plain_db:.2f}dB fitted={fitted_db:.2f}dB, "
            f"shift={diag_u['mean_rel_shift']:.4f}",
            flush=True,
        )
        del w_unembed_star, m_unembed, h_qq_f, h_uq_f

    if out_dense_packed is not None:
        out_dense_path = fit_dense.dense_path(f"{out_name}-dense")
        partial = out_dense_path.with_suffix(".partial")
        save_file(out_dense_packed, partial, metadata=out_dense_meta)
        partial.rename(out_dense_path)
        print(f"GPTAQ saved dense -> {out_dense_path}", flush=True)
        del out_dense_packed

    elapsed = time.time() - started
    print(f"GPTAQ complete ({out_name}) in {elapsed:.1f} s", flush=True)
    return {"name": out_name, "seconds": round(elapsed, 1), "damp_ratio": damp_ratio, "drift_alpha": drift_alpha}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="output fit name (layerL.PART.fit-NAME)")
    parser.add_argument("--ids", type=Path, required=True, help="calibration ids file")
    parser.add_argument("--max-tokens", type=int, default=131_072)
    parser.add_argument("--bits-table", type=Path, required=True)
    parser.add_argument("--dense", required=True, help="dense fit name (dense.fit-NAME)")
    parser.add_argument("--init-loop-fit", required=True, help="initial fit name for L6..L17 loop drift pass")
    parser.add_argument("--work-dir", type=Path, default=Path(".scratch/gptaq_tmp"))
    parser.add_argument("--damp-ratio", type=float, default=DEFAULT_DRIFT_DAMP)
    parser.add_argument("--drift-alpha", type=float, default=1.0)
    parser.add_argument("--max-rel-shift", type=float, default=DEFAULT_MAX_REL_SHIFT)
    parser.add_argument("--block", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=fast_bf16.DEFAULT_BATCH_TOKENS)
    parser.add_argument("--scale-multipliers", default="")
    parser.add_argument("--fit-output-grid", default="", help="optional GPTAQ output table grid (e.g. block6, block5, trellis5)")
    parser.add_argument("--fit-output-clip", action="store_true")
    parser.add_argument("--fit-wo", action="store_true", help="also run coherent-ridge block6 GPTAQ on attention wo_ud across all 24 layers")
    args = parser.parse_args()

    sm = {}
    if args.scale_multipliers:
        for item in args.scale_multipliers.split(","):
            b_s, m_s = item.split(":")
            sm[int(b_s.strip())] = float(m_s.strip())

    docs = read_documents(args.ids)
    picked, total = [], 0
    for d in docs:
        if total >= args.max_tokens:
            break
        take = d[: max(32, min(len(d) - 1, args.max_tokens - total))]
        picked.append(take)
        total += len(take)

    run_gptaq_fit(
        checkpoint_directory(),
        picked,
        args.name,
        args.bits_table,
        args.dense,
        args.init_loop_fit,
        args.work_dir,
        damp_ratio=args.damp_ratio,
        drift_alpha=args.drift_alpha,
        max_rel_shift=args.max_rel_shift,
        block_columns=args.block,
        micro_batch_tokens=args.micro_batch,
        scale_multipliers=sm,
        fit_output_grid=args.fit_output_grid,
        fit_output_clip=args.fit_output_clip,
        fit_wo=args.fit_wo,
    )


if __name__ == "__main__":
    main()

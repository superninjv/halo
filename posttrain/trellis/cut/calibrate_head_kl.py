# SPDX-License-Identifier: FSL-1.1-ALv2
"""Zero-byte exact softcapped forward-KL head calibration (Sol 6.2 #2 + final RMSNorm channel calibration).

Given disjoint calibration text (e.g. 32K tokens from eval-v1 — NEVER held-v1!), runs the uncut
and quantized models once to obtain their final hidden states (h_u, h_q) [T, 2304] BEFORE `norm.weight`
scaling (i.e. `h_q` already multiplied by original `norm.weight`, so optimizing `d` [2304] rescales
`h_q * d` and folds `d` directly into `norm.weight.raw` inside `dense.fit-DST.safetensors` —
literally ZERO extra bytes and ZERO runtime overhead!).

Supports two modes:
  - `--scalar-only`: 1 global multiplier `a` on `norm.weight` (Sol 6.2's exact 1-DOF KL Gauss-Newton)
  - default (`--diag-l2 1e-3`): L2-anchored diagonal channel vector `d` [2304] (`||d - 1||^2`)
    trained by Adam on exact chunked softcapped forward KL with validation split early-stopping!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from cut import fast_bf16, fit_dense
from cut.grids import MemberCut, OUTPUT_TABLE
from cut.score import read_documents
from cut.streamed import checkpoint_directory, load_model


@torch.no_grad()
def _collect_final_states(directory: Path, documents: list[list[int]], cut: MemberCut | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (final_states [T, H] bf16 on CPU, unembed_weight [V, H] bf16 on CPU, norm_weight [H] fp32 on CPU)."""
    model = load_model(directory, cut=cut, resident=True)
    # Chunk documents in groups <= 16384 tokens.
    finals = []
    group, tok = [], 0
    for d in documents:
        if group and tok + len(d) > 16384:
            finals.extend(x.cpu() for x in fast_bf16.final_states(model, group))
            group, tok = [], 0
        group.append(d)
        tok += len(d)
    if group:
        finals.extend(x.cpu() for x in fast_bf16.final_states(model, group))
    cat_f = torch.cat(finals, dim=0)
    norm_w = model.weights["norm.weight"].detach().cpu().float()
    unembed_u = model.host_unembedding.to(model.device).float()
    unembed_c = model.cut.dense(OUTPUT_TABLE, unembed_u).to(torch.bfloat16).cpu()
    del model, unembed_u
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return cat_f, unembed_c, norm_w


@torch.no_grad()
def _chunked_kl_and_grad(
    h_u: torch.Tensor,
    h_q: torch.Tensor,
    w_u: torch.Tensor,
    w_q: torch.Tensor,
    d_param: torch.Tensor,
    cap: float,
    chunk: int = 512,
    need_grad: bool = True,
) -> tuple[float, torch.Tensor | None]:
    """Compute exact mean forward KL(p_u || p_q(d * h_q)) and optional exact analytical gradient w.r.t. d_param."""
    t_tot = h_u.shape[0]
    total_kl = 0.0
    grad_acc = torch.zeros_like(d_param, dtype=torch.float32) if need_grad else None
    for s in range(0, t_tot, chunk):
        e = min(t_tot, s + chunk)
        hu_c = h_u[s:e].to(w_u.device, dtype=torch.bfloat16)
        hq_c = h_q[s:e].to(w_q.device, dtype=torch.float32)
        lu = cap * torch.tanh((hu_c @ w_u.T).float() / cap)
        log_pu = F.log_softmax(lu, dim=-1)
        pu = log_pu.exp()
        del lu
        hq_scaled = (hq_c * d_param).to(torch.bfloat16)
        raw_q = (hq_scaled @ w_q.T).float()
        th_q = torch.tanh(raw_q / cap)
        lq = cap * th_q
        log_pq = F.log_softmax(lq, dim=-1)
        total_kl += float((pu * (log_pu - log_pq)).sum().item())
        if need_grad:
            pq = log_pq.exp()
            d_lq = (pq - pu) * (1.0 - th_q.square())  # [c, V]
            d_hq = d_lq.to(torch.bfloat16) @ w_q  # [c, H]
            prod = d_hq.float() * hq_c
            if grad_acc.numel() == 1:
                grad_acc.add_(prod.sum())
            else:
                grad_acc.add_(prod.sum(0))
            del pq, d_lq, d_hq, prod
        del hu_c, hq_c, log_pu, pu, hq_scaled, raw_q, th_q, lq, log_pq
    mean_kl = total_kl / t_tot
    if need_grad:
        grad_acc.div_(t_tot)
    return mean_kl, grad_acc


def calibrate_norm_kl(
    directory: Path,
    documents: list[list[int]],
    cut_specs: list[str],
    src_dense: str,
    dst_dense: str,
    scalar_only: bool = False,
    l2_weight: float = 1e-3,
    steps: int = 35,
    lr: float = 0.015,
    val_frac: float = 0.2,
    clamp_range: tuple[float, float] = (0.85, 1.15),
) -> dict:
    started = time.time()
    from reference.config import read_text_config

    config = read_text_config(directory)
    device = torch.device("cuda")
    # Collect uncut and quantized final states on disjoint calibration docs.
    h_u, w_u_cpu, orig_norm = _collect_final_states(directory, documents, cut=None)
    cut = MemberCut(cut_specs, config.num_layers)
    h_q, w_q_cpu, _ = _collect_final_states(directory, documents, cut=cut)

    t_all = h_u.shape[0]
    n_val = max(1024, int(t_all * val_frac))
    n_trn = t_all - n_val
    hu_tr, hq_tr = h_u[:n_trn], h_q[:n_trn]
    hu_va, hq_va = h_u[n_trn:], h_q[n_trn:]

    w_u = w_u_cpu.to(device)
    w_q = w_q_cpu.to(device)
    cap = float(config.final_logit_cap)
    hidden = config.hidden_size

    d = torch.ones(1 if scalar_only else hidden, dtype=torch.float32, device=device)
    base_tr, _ = _chunked_kl_and_grad(hu_tr, hq_tr, w_u, w_q, d, cap, need_grad=False)
    base_va, _ = _chunked_kl_and_grad(hu_va, hq_va, w_u, w_q, d, cap, need_grad=False)
    print(f"Head-KL calib ({'scalar' if scalar_only else 'diag2304'}): n_tr={n_trn} n_va={n_val} | base tr_KL={base_tr:.6f} va_KL={base_va:.6f}", flush=True)

    best_va = base_va
    best_d = d.clone()
    m1 = torch.zeros_like(d)
    m2 = torch.zeros_like(d)
    b1, b2, eps = 0.9, 0.999, 1e-8

    for step in range(1, steps + 1):
        tr_kl, g = _chunked_kl_and_grad(hu_tr, hq_tr, w_u, w_q, d, cap, need_grad=True)
        if l2_weight > 0:
            g = g + 2.0 * l2_weight * (d - 1.0)
        m1 = b1 * m1 + (1.0 - b1) * g
        m2 = b2 * m2 + (1.0 - b2) * g.square()
        mh1 = m1 / (1.0 - b1**step)
        mh2 = m2 / (1.0 - b2**step)
        # Cosine LR decay
        cur_lr = lr * 0.5 * (1.0 + torch.cos(torch.tensor(3.14159265 * step / steps)).item())
        d = (d - cur_lr * mh1 / (mh2.sqrt() + eps)).clamp(clamp_range[0], clamp_range[1])

        if step % 5 == 0 or step == steps:
            va_kl, _ = _chunked_kl_and_grad(hu_va, hq_va, w_u, w_q, d, cap, need_grad=False)
            if va_kl < best_va:
                best_va = va_kl
                best_d = d.clone()
            print(
                f"  step {step:2d}/{steps}: tr_KL={tr_kl:.6f} va_KL={va_kl:.6f} "
                f"(best va={best_va:.6f}, d mean={d.mean().item():.4f} [{d.min().item():.4f},{d.max().item():.4f}])",
                flush=True,
            )

    # Fold best_d into orig_norm and write into dense.fit-DST.safetensors (copying src_dense).
    new_norm = (orig_norm.to(device) * best_d).cpu().float()
    src_path = fit_dense.dense_path(src_dense)
    dst_path = fit_dense.dense_path(dst_dense)
    with safe_open(src_path, framework="pt", device="cpu") as sf:
        meta = dict(sf.metadata() or {})
    packed = load_file(src_path)
    packed["norm.weight.raw"] = new_norm
    meta["norm.weight.grid"] = "fp32_kl_calib"
    partial = dst_path.with_suffix(".partial")
    save_file(packed, partial, metadata=meta)
    partial.rename(dst_path)

    res = {
        "dst_dense": dst_dense,
        "scalar_only": scalar_only,
        "l2_weight": l2_weight,
        "base_va_kl": round(base_va, 6),
        "best_va_kl": round(best_va, 6),
        "va_kl_delta": round(best_va - base_va, 6),
        "d_mean": round(float(best_d.mean().item()), 5),
        "d_min": round(float(best_d.min().item()), 5),
        "d_max": round(float(best_d.max().item()), 5),
        "seconds": round(time.time() - started, 1),
    }
    print(res, flush=True)
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", type=Path, required=True, help="disjoint calibration ids (e.g. eval-v1 slice)")
    parser.add_argument("--max-tokens", type=int, default=32_768)
    parser.add_argument("--cut", action="append", required=True)
    parser.add_argument("--src-dense", required=True)
    parser.add_argument("--dst-dense", required=True)
    parser.add_argument("--scalar-only", action="store_true")
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--lr", type=float, default=0.015)
    args = parser.parse_args()

    docs = read_documents(args.ids)
    picked, tot = [], 0
    for d in docs:
        if tot >= args.max_tokens:
            break
        take = d[: max(64, min(len(d) - 1, args.max_tokens - tot))]
        picked.append(take)
        tot += len(take)

    calibrate_norm_kl(
        checkpoint_directory(),
        picked,
        args.cut,
        args.src_dense,
        args.dst_dense,
        scalar_only=args.scalar_only,
        l2_weight=args.l2,
        steps=args.steps,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()

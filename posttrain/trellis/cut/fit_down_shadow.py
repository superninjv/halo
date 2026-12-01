# SPDX-License-Identifier: FSL-1.1-ALv2
"""Isolated down-only shadow-Q_gu refitter (frozen trajectory, routes, bits, and Q_gu).

Runs the UNCUT BF16 reference model over calibration text (e.g. full eval1, 1.43M tokens)
with zero drift. At each visit of layer l, runs the already-selected BF16 gate-up fit Q_gu
as a shadow on the exact same routed inputs and softcapped SwiGLU, accumulating per-expert:
  H_qq   = sum w^2 a_q a_q^T
  H_diff = sum w^2 (a_u - a_q) a_q^T
on 90% of documents (stratified) and exact held-out paired local output Grams
(H_uu_val, H_qq_val, H_uq_val) on the remaining 10% of documents.

Then fits down with frozen bit assignments using:
  1. alpha = 0.0 at --damping (default 0.01) -> fit-{out_alpha0}
  2. Optionally, matched-damping control alpha = 0.0 and drift arm alpha > 0
     at --alpha-damping (default 0.05) with coherent single ridge M = H_qq + lam I
     (W_alpha = W_d + alpha * W_d H_diff M^{-1}, coder metric M with damping_ratio=0.0)
     -> fit-{out_alpha}, reporting exact held-out paired output error ||W_d A_u^T - Q_d A_q^T||_S^2.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open

from cut import trellis as trellis_code
from cut.fast_bf16 import (
    DEFAULT_BATCH_TOKENS,
    FastWeights,
    KernelConfig,
    PackedBatch,
    loop_messages_fp32,
    rms_norm_bf16,
    run_visit,
)
from cut.fit import EXPERTS_TOGETHER, decibels, fit_group, inverse_factor
from cut.statistics import calibration_documents
from cut.streamed import CHECKPOINT_FILE, TEXT_PREFIX, _unpack_batch, checkpoint_directory, load_model
from cut.vllm_kernels import grouped_gemm, softcapped_swiglu
from reference import expert_formats
from reference.model import ExpertLayer


def _paired_val_error(
    w_d: torch.Tensor,
    q_d: torch.Tensor,
    h_uu: torch.Tensor,
    h_qq: torch.Tensor,
    h_uq: torch.Tensor,
) -> tuple[float, float]:
    """Exact paired local output error ||W_d A_u^T - Q_d A_q^T||_S^2 and uncut signal ||W_d A_u^T||_S^2."""
    # All inputs [E, 2304, 1024] or [E, 1024, 1024] on CUDA fp32.
    err = 0.0
    sig = 0.0
    for e in range(w_d.shape[0]):
        w = w_d[e]
        q = q_d[e]
        s_e = float(((w @ h_uu[e]) * w).sum().item())
        c_e = float(((w @ h_uq[e]) * q).sum().item())
        q_e = float(((q @ h_qq[e]) * q).sum().item())
        sig += s_e
        err += max(0.0, s_e - 2.0 * c_e + q_e)
    return err, sig


def _build_ridge_and_target(
    w_d: torch.Tensor,
    h_qq: torch.Tensor,
    h_diff: torch.Tensor,
    alpha: float,
    damping_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return (W_target [E, R, C], M [E, C, C], mean_rel_delta) with coherent single ridge M = H_qq + lam I."""
    e_cnt, _, c = w_d.shape
    eye = torch.eye(c, device=w_d.device, dtype=torch.float32)
    diag_mean = h_qq.diagonal(dim1=-2, dim2=-1).mean(-1).clamp(min=1e-6)
    lam = (damping_ratio * diag_mean)[:, None, None]
    m_mat = h_qq + lam * eye[None]
    m_mat = 0.5 * (m_mat + m_mat.transpose(-1, -2))
    if alpha == 0.0:
        return w_d.clone(), m_mat, 0.0

    w_target = torch.empty_like(w_d)
    rel_sum = 0.0
    for e in range(e_cnt):
        me = m_mat[e].double()
        # Ensure Cholesky succeeds even for rare experts.
        diag_e = max(float(me.diagonal().mean().item()), 1e-6)
        jitter = 0.0
        for _ in range(6):
            l_chol, info = torch.linalg.cholesky_ex(me + jitter * torch.eye(c, device=w_d.device, dtype=torch.float64))
            if int(info.item()) == 0:
                break
            jitter = max(1e-6 * diag_e, jitter * 10.0)
        # W_target = W_d + alpha * W_d @ H_diff @ M^{-1}
        # Note: (M^{-1} H_diff^T)^T = H_diff M^{-1}
        sol_t = torch.cholesky_solve(h_diff[e].double().T, l_chol)
        delta_w = (w_d[e].double() @ sol_t.T) * float(alpha)
        w_norm = max(float(w_d[e].double().norm().item()), 1e-12)
        rel_sum += float(delta_w.norm().item()) / w_norm
        w_target[e] = (w_d[e].double() + delta_w).float()
    return w_target, m_mat, rel_sum / e_cnt


@torch.no_grad()
def _fit_down_layer_to_metric(
    w_target: torch.Tensor,
    m_mat: torch.Tensor,
    bits_vec: torch.Tensor,
    scale_mults: dict[int, float],
    block_columns: int,
    look_ahead: int,
    save_name: str | None,
) -> torch.Tensor:
    """Fit down layer to (w_target, M) with damping_ratio=0.0 (M already includes ridge!).
    Returns decoded [E, R, C] fp32 on device, and optionally saves packed safetensors."""
    device = w_target.device
    scale = w_target.square().mean((1, 2)).sqrt().clamp(min=1e-12)
    decoded = torch.empty_like(w_target)

    if save_name:
        for old_p in trellis_code.packed_files(save_name):
            old_p.unlink()

    for b in sorted(set(bits_vec.tolist())):
        chosen = torch.where(bits_vec == b)[0].to(device)
        trellis = trellis_code.load_trellis(b, device)
        eff_scale = scale * float(scale_mults.get(b, 1.0))
        starts, planes = [], []
        for first in range(0, len(chosen), EXPERTS_TOGETHER):
            group = chosen[first : first + EXPERTS_TOGETHER]
            targets = w_target[group] / eff_scale[group, None, None]
            # Coherent single ridge: M already includes + lam * I -> damping_ratio=0.0!
            factor = inverse_factor(m_mat[group], damping_ratio=0.0)
            windows, choice = fit_group(trellis, targets, factor, block_columns, look_ahead)
            decoded[group] = trellis.values(windows, choice) * eff_scale[group, None, None]
            if save_name:
                st, pls = trellis_code.pack_code(windows, choice, b)
                starts.append(st)
                planes.append(pls)
        if save_name:
            path = trellis_code.cache_directory() / f"{save_name}.b{b}.safetensors"
            trellis_code.save_packed(path, starts, planes, {"experts": chosen.to(torch.int32), "scale": eff_scale[chosen]})
    return decoded


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids-directory", type=Path, required=True)
    parser.add_argument("--gu-fit", required=True, help="frozen gate-up fit name (also used as baseline down for val comparison)")
    parser.add_argument("--bits-table", type=Path, required=True, help="frozen expert bits JSON")
    parser.add_argument("--out-alpha0", required=True, help="output fit name for alpha=0.0 at --damping")
    parser.add_argument("--out-alpha", default="", help="optional output fit name for --alpha at --alpha-damping")
    parser.add_argument("--alpha", type=float, default=0.12)
    parser.add_argument("--damping", type=float, default=0.01)
    parser.add_argument("--alpha-damping", type=float, default=0.05)
    parser.add_argument("--scale-multipliers", default="2:1.00,3:1.00,4:1.04,5:1.04")
    parser.add_argument("--block", type=int, default=32)
    parser.add_argument("--look-ahead", type=int, default=64)
    parser.add_argument("--super-batch-tokens", type=int, default=500_000)
    parser.add_argument("--micro-batch-tokens", type=int, default=DEFAULT_BATCH_TOKENS)
    parser.add_argument("--val-every", type=int, default=10, help="hold out 1 in every N docs for paired local val error")
    parser.add_argument("--max-docs", type=int, default=0, help="optional cap on docs (0 = all)")
    args = parser.parse_args()

    scale_mults = {}
    for item in args.scale_multipliers.split(","):
        if ":" in item:
            bs, ms = item.split(":")
            scale_mults[int(bs.strip())] = float(ms.strip())

    # Read whole documents from directory in the exact same order as `cut.statistics --whole`.
    docs = calibration_documents(args.ids_directory, 0, None, whole=True)
    if args.max_docs > 0:
        docs = docs[: args.max_docs]
    is_val = [(i % args.val_every == args.val_every - 1) for i in range(len(docs))]
    tr_toks = sum(len(d) for d, v in zip(docs, is_val) if not v)
    va_toks = sum(len(d) for d, v in zip(docs, is_val) if v)
    print(
        f"Loaded {len(docs)} docs: train={sum(not v for v in is_val)} docs ({tr_toks:,} tok), "
        f"val={sum(is_val)} docs ({va_toks:,} tok)",
        flush=True,
    )

    directory = checkpoint_directory()
    kcfg = KernelConfig()
    model = load_model(directory, cut=None, resident=False)
    fast_w = FastWeights(model)
    config = model.config
    weights = model.weights
    device = model.device
    num_layers = config.num_layers
    num_experts = config.experts
    inter = config.expert_intermediate_size

    # Host accumulators (~64 GB total in 515 GB host RAM — zero disk I/O).
    h_qq_tr = [torch.zeros((num_experts, inter, inter), dtype=torch.float32) for _ in range(num_layers)]
    h_diff_tr = [torch.zeros((num_experts, inter, inter), dtype=torch.float32) for _ in range(num_layers)]
    h_uu_val = [torch.zeros((num_experts, inter, inter), dtype=torch.float32) for _ in range(num_layers)]
    h_qq_val = [torch.zeros((num_experts, inter, inter), dtype=torch.float32) for _ in range(num_layers)]
    h_uq_val = [torch.zeros((num_experts, inter, inter), dtype=torch.float32) for _ in range(num_layers)]

    # Partition into super-batches keeping (doc, is_val) paired; pack train and val into separate micro-batches.
    super_batches: list[list[tuple[list[int], bool]]] = [[]]
    sb_toks = 0
    for doc, v in zip(docs, is_val):
        if super_batches[-1] and sb_toks + len(doc) > args.super_batch_tokens:
            super_batches.append([])
            sb_toks = 0
        super_batches[-1].append((doc, v))
        sb_toks += len(doc)

    started = time.time()
    for sb_idx, sb_items in enumerate(super_batches):
        # Build separate train and val micro-batches so a single flag tells the observer which accumulator to update.
        micro_batches: list[tuple[list[list[int]], bool]] = []
        for split_val in (False, True):
            cur: list[list[int]] = []
            cur_t = 0
            for doc, v in sb_items:
                if v != split_val:
                    continue
                if cur and cur_t + len(doc) > args.micro_batch_tokens:
                    micro_batches.append((cur, split_val))
                    cur, cur_t = [], 0
                cur.append(doc)
                cur_t += len(doc)
            if cur:
                micro_batches.append((cur, split_val))

        table = weights["embed.weight"]
        mb_states = []
        for mb_docs, split_val in micro_batches:
            batch = PackedBatch(mb_docs, config, device, kcfg)
            rows = table[batch.token_ids.to(table.device)].to(device)
            h0 = rms_norm_bf16(rows, weights["embed_norm.weight"], config.rms_norm_epsilon).cpu()
            mb_states.append(
                {
                    "batch": batch,
                    "is_val": split_val,
                    "hidden": h0,
                    "blocks": [],
                    "before_loop": None,
                    "previous_pass": None,
                }
            )

        for visit_idx, (layer, loop_pass) in enumerate(model.visits):
            model.expert_layers.load(layer)
            loaded = model.expert_layers[layer]
            # Decode shadow Q_gu in BF16 and convert interleaved -> split [gate; up] to match
            # UnpackedLayer (cut/streamed.py:124) and grouped_gemm + softcapped_swiglu!
            q_gu_fp32 = torch.empty_like(loaded.gate_up)
            trellis_code.decode_layer(f"layer{layer}.gate-up.fit-{args.gu_fit}", q_gu_fp32)
            rows_gu, cols_gu = q_gu_fp32.shape[1], q_gu_fp32.shape[2]
            q_gu_fp32 = q_gu_fp32.view(num_experts, rows_gu // 2, 2, cols_gu).transpose(1, 2).reshape(num_experts, rows_gu, cols_gu)
            q_gu_bf16 = q_gu_fp32.to(torch.bfloat16).contiguous()
            del q_gu_fp32
            loaded.gate_up = loaded.gate_up.to(torch.bfloat16)
            loaded.down = loaded.down.to(torch.bfloat16)

            loc_qq_tr = torch.zeros((num_experts, inter, inter), dtype=torch.float32, device=device)
            loc_df_tr = torch.zeros((num_experts, inter, inter), dtype=torch.float32, device=device)
            loc_uu_va = torch.zeros((num_experts, inter, inter), dtype=torch.float32, device=device)
            loc_qq_va = torch.zeros((num_experts, inter, inter), dtype=torch.float32, device=device)
            loc_uq_va = torch.zeros((num_experts, inter, inter), dtype=torch.float32, device=device)
            active_is_val = [False]

            def observe_shadow(
                inputs_bf16: torch.Tensor,
                activated_u_bf16: torch.Tensor,
                perm: torch.Tensor,
                offsets: torch.Tensor,
                routing_weights: torch.Tensor,
            ):
                t_mb = inputs_bf16.shape[0]
                topk = routing_weights.shape[1]
                # Shadow Q_gu on the EXACT SAME inputs, routes, and softcapped SwiGLU!
                gu_q = grouped_gemm(
                    inputs_bf16,
                    q_gu_bf16,
                    perm,
                    offsets,
                    t_mb * topk,
                    topk=topk,
                    gather=True,
                    block_m=kcfg.moe_block_m,
                    block_n=kcfg.moe_block_n,
                    block_k=kcfg.moe_block_k,
                    num_warps=kcfg.moe_warps,
                    num_stages=kcfg.moe_stages,
                )
                act_q_bf16 = softcapped_swiglu(gu_q, config.gate_cap, config.up_cap)
                del gu_q

                flat_w = routing_weights.reshape(-1)[perm]
                a_q = act_q_bf16.float() * flat_w[:, None]
                a_u = activated_u_bf16.float() * flat_w[:, None]
                del act_q_bf16
                off_cpu = offsets.tolist()

                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = True
                try:
                    if active_is_val[0]:
                        for e in range(num_experts):
                            s, end = off_cpu[e], off_cpu[e + 1]
                            if s == end:
                                continue
                            au, aq = a_u[s:end], a_q[s:end]
                            loc_uu_va[e].addmm_(au.T, au)
                            loc_qq_va[e].addmm_(aq.T, aq)
                            loc_uq_va[e].addmm_(au.T, aq)
                    else:
                        a_diff = a_u - a_q
                        for e in range(num_experts):
                            s, end = off_cpu[e], off_cpu[e + 1]
                            if s == end:
                                continue
                            aq, ad = a_q[s:end], a_diff[s:end]
                            loc_qq_tr[e].addmm_(aq.T, aq)
                            loc_df_tr[e].addmm_(ad.T, aq)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            for st in mb_states:
                active_is_val[0] = st["is_val"]
                batch = st["batch"]
                if layer == config.loop_start:
                    if loop_pass == 0:
                        st["before_loop"] = (st["hidden"], list(st["blocks"]))
                    else:
                        prev_b = st["blocks"][len(st["before_loop"][1]) + 1 :]
                        st["previous_pass"] = (prev_b, st["hidden"])
                    st["hidden"] = st["before_loop"][0]
                    st["blocks"] = list(st["before_loop"][1])
                if layer == config.loop_end:
                    st["previous_pass"] = None

                hidden_cpu = st["hidden"]
                hidden = hidden_cpu.to(device)
                blocks = [b.to(device) for b in st["blocks"]]
                messages = None
                if config.is_loop_layer(layer) and loop_pass > 0:
                    prev_b = [b.to(device) for b in st["previous_pass"][0]]
                    prev_h = st["previous_pass"][1].to(device)
                    messages = loop_messages_fp32(model, prev_b, prev_h, layer - config.loop_start)
                    del prev_b, prev_h

                new_hidden = run_visit(
                    model, fast_w, layer, hidden, blocks, messages, batch, kcfg, moment_observer=observe_shadow
                )
                st["hidden"] = new_hidden.cpu()
                if config.is_block_boundary(layer):
                    st["blocks"].append(hidden_cpu)
                del hidden, blocks, new_hidden, messages

            h_qq_tr[layer] += (0.5 * (loc_qq_tr + loc_qq_tr.transpose(-1, -2))).cpu()
            h_diff_tr[layer] += loc_df_tr.cpu()
            h_uu_val[layer] += (0.5 * (loc_uu_va + loc_uu_va.transpose(-1, -2))).cpu()
            h_qq_val[layer] += (0.5 * (loc_qq_va + loc_qq_va.transpose(-1, -2))).cpu()
            h_uq_val[layer] += loc_uq_va.cpu()
            del q_gu_bf16, loc_qq_tr, loc_df_tr, loc_uu_va, loc_qq_va, loc_uq_va
            model.expert_layers.drop()

            if (visit_idx + 1) % 8 == 0 or visit_idx == len(model.visits) - 1:
                print(
                    f"gather sb {sb_idx + 1}/{len(super_batches)} visit {visit_idx + 1}/{len(model.visits)} "
                    f"(L{layer:02d}), {time.time() - started:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
                    flush=True,
                )
        del mb_states

    del model, fast_w
    torch.cuda.empty_cache()

    # Now fit down layer-by-layer and measure exact held-out paired local output error!
    bits_table = json.loads(args.bits_table.read_text())["experts"]
    ckpt = directory / CHECKPOINT_FILE
    byte_table = expert_formats.nvfp4_byte_table(device)
    with safe_open(ckpt, framework="pt", device="cpu") as f:
        all_keys = [k for k in f.keys() if ".mlp.experts." in k]

    tot_sig = tot_base = tot_a0 = tot_a0_hi = tot_al = 0.0
    fit_start = time.time()

    for layer in range(num_layers):
        prefix = f"{TEXT_PREFIX}layers.{layer}.mlp.experts."
        with safe_open(ckpt, framework="pt", device="cpu") as f:
            packed = {k[len(prefix) :]: f.get_tensor(k).to(device) for k in all_keys if k.startswith(prefix)}
        helper = ExpertLayer(packed, byte_table)
        w0 = helper.unpack("w2", 0)
        w_d = torch.empty((num_experts, *w0.shape), dtype=torch.float32, device=device)
        for s in range(0, num_experts, 16):
            w_d[s : min(s + 16, num_experts)] = _unpack_batch(helper, "w2", s, min(s + 16, num_experts))
        del packed, helper

        bits_vec = torch.tensor(bits_table[f"layer{layer}.down"], dtype=torch.int64)
        qq_tr = h_qq_tr[layer].to(device)
        df_tr = h_diff_tr[layer].to(device)
        uu_va = h_uu_val[layer].to(device)
        qq_va = h_qq_val[layer].to(device)
        uq_va = h_uq_val[layer].to(device)

        # 0. Baseline down fit (from uncut H_uu)
        q_base = torch.empty_like(w_d)
        trellis_code.decode_layer(f"layer{layer}.down.fit-{args.gu_fit}", q_base)
        e_base, sig = _paired_val_error(w_d, q_base, uu_va, qq_va, uq_va)
        del q_base

        # 1. alpha = 0.0 at --damping (default 0.01)
        w_t0, m0, _ = _build_ridge_and_target(w_d, qq_tr, df_tr, alpha=0.0, damping_ratio=args.damping)
        q_a0 = _fit_down_layer_to_metric(
            w_t0, m0, bits_vec, scale_mults, args.block, args.look_ahead, save_name=f"layer{layer}.down.fit-{args.out_alpha0}"
        )
        e_a0, _ = _paired_val_error(w_d, q_a0, uu_va, qq_va, uq_va)
        del w_t0, m0, q_a0

        # 2. Optional alpha > 0 arm AND its matched-damping alpha=0 control
        extra_str = ""
        if args.out_alpha and args.alpha > 0.0:
            w_t0h, m_hi, _ = _build_ridge_and_target(w_d, qq_tr, df_tr, alpha=0.0, damping_ratio=args.alpha_damping)
            q_a0h = _fit_down_layer_to_metric(
                w_t0h, m_hi, bits_vec, scale_mults, args.block, args.look_ahead, save_name=None
            )
            e_a0h, _ = _paired_val_error(w_d, q_a0h, uu_va, qq_va, uq_va)
            del w_t0h, q_a0h

            w_tal, m_hi2, mean_rel = _build_ridge_and_target(
                w_d, qq_tr, df_tr, alpha=args.alpha, damping_ratio=args.alpha_damping
            )
            q_al = _fit_down_layer_to_metric(
                w_tal, m_hi2, bits_vec, scale_mults, args.block, args.look_ahead, save_name=f"layer{layer}.down.fit-{args.out_alpha}"
            )
            e_al, _ = _paired_val_error(w_d, q_al, uu_va, qq_va, uq_va)
            del w_tal, m_hi, m_hi2, q_al
            tot_a0_hi += e_a0h
            tot_al += e_al
            extra_str = (
                f" | a0@{args.alpha_damping:.2f}={decibels(e_a0h, sig):.3f}dB "
                f"a{args.alpha:.2f}@{args.alpha_damping:.2f}={decibels(e_al, sig):.3f}dB (dW={100*mean_rel:.2f}%)"
            )

        tot_sig += sig
        tot_base += e_base
        tot_a0 += e_a0
        print(
            f"L{layer:02d}.down val-paired: base={decibels(e_base, sig):.3f}dB "
            f"a0@{args.damping:.2f}={decibels(e_a0, sig):.3f}dB ({decibels(e_a0, sig) - decibels(e_base, sig):+.3f}){extra_str} "
            f"({time.time() - fit_start:.0f}s)",
            flush=True,
        )
        del w_d, qq_tr, df_tr, uu_va, qq_va, uq_va
        h_qq_tr[layer] = h_diff_tr[layer] = h_uu_val[layer] = h_qq_val[layer] = h_uq_val[layer] = None
        torch.cuda.empty_cache()

    print("\n=== 24-LAYER HELD-OUT PAIRED LOCAL OUTPUT ERROR SUMMARY ===", flush=True)
    print(f"  base ({args.gu_fit})          : {decibels(tot_base, tot_sig):.4f} dB", flush=True)
    print(
        f"  alpha=0.00@{args.damping:.2f} ({args.out_alpha0}): {decibels(tot_a0, tot_sig):.4f} dB "
        f"({decibels(tot_a0, tot_sig) - decibels(tot_base, tot_sig):+.4f} dB)",
        flush=True,
    )
    if args.out_alpha and args.alpha > 0.0:
        print(
            f"  alpha=0.00@{args.alpha_damping:.2f} (ctrl)    : {decibels(tot_a0_hi, tot_sig):.4f} dB "
            f"({decibels(tot_a0_hi, tot_sig) - decibels(tot_base, tot_sig):+.4f} dB)",
            flush=True,
        )
        print(
            f"  alpha={args.alpha:.2f}@{args.alpha_damping:.2f} ({args.out_alpha}): {decibels(tot_al, tot_sig):.4f} dB "
            f"({decibels(tot_al, tot_sig) - decibels(tot_a0_hi, tot_sig):+.4f} dB vs matched ctrl)",
            flush=True,
        )


if __name__ == "__main__":
    main()

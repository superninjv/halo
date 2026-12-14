#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Read-only 90-second B200 (2x SM100) kernel & step profiler for Inkling-2-Mini QAH.

Zero writes to any Modal Volume, zero HF downloads, zero secrets: mounts `synhalo-public-v945`
and `synhalo-t3-qah` read-only and reuses the exact cached `torch==2.14.1+cu130` image.
Measures:
  1. Available Blackwell SM100 ops in `torch==2.14.1+cu130` (grouped_mm, scaled_mm, FP8, FP4).
  2. Real PP=2 TS-1F1B step (`S=16384`, `GA=4`) wall time vs CUDA active time + Top-30 CUDA kernels
     on BOTH Stage 0 and Stage 1.
  3. Isolated B200 micro-benchmarks on real Run 4 Layer 6 (`S=16384`):
     - Teacher NVFP4 unpack vs BF16 grouped_mm vs FP8 teacher
     - Student MoE BF16 (torch._grouped_mm vs Triton) vs FP8 student MoE
     - Relative attention fwd+bwd (current SM80 fallback vs SM90/SM100 tile configs)
     - 200K vocab distillation chunk (`4096` vs `8192`) & TurboQuant KV STE
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

HEAL_DIR = Path(__file__).resolve().parent
TRELLIS_DIR = HEAL_DIR.parent

app = modal.App("synhalo-b200-profile")
base_vol = modal.Volume.from_name("synhalo-public-v945", create_if_missing=False, version=2)
qah_vol = modal.Volume.from_name("synhalo-t3-qah", create_if_missing=False, version=2)

# Exact same image spec as modal_public_t3_qah.py so Modal hits 100% cache (0s build).
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "git", "zstd", "ca-certificates")
    .pip_install(
        "torch==2.14.1",
        index_url="https://download.pytorch.org/whl/cu130",
    )
    .pip_install(
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
        "huggingface_hub>=0.26.0",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONSAFEPATH": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        str(TRELLIS_DIR),
        remote_path="/workspace/trellis",
        ignore=["**/__pycache__", "**/*.pyc", "**/*.pt"],
    )
)

_WORKER_SCRIPT = r"""
import os, sys, time
from pathlib import Path
import torch
import torch.distributed as dist
import torch.profiler as tprof

sys.path.insert(0, "/workspace/trellis")
from heal import distill as hdist
from heal import fast_kernels as fk
from heal.standalone_model import PackedBatchMeta, StandaloneInklingStage, _route_moe_chunk
from heal.standalone_train import _resolve_kv_quant_cfg, init_topology, run_pp2_ts_1f1b
from heal.turboquant_kv import turboquant_kv_ste

SHIPPED = Path("/vol_base/models/Inkling-2-Mini")
FIT_DIR = Path("/vol_qah/runs/t3-qah-b200x2-smoke1/step0_verify/export")
DENSE_FILE = FIT_DIR / "dense.fit-attn-b5c-out-b5c.safetensors"


def cuda_ms(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters


def main():
    topo = init_topology(pp_size=2)
    rank = topo.rank
    device = topo.device

    if rank == 0:
        cap = torch.cuda.get_device_capability(0)
        print(f"=== [1] B200 SM{cap[0]}{cap[1]} Op Inventory ===", flush=True)
        ops_torch = [k for k in dir(torch) if any(w in k.lower() for w in ("grouped", "scaled", "fp8", "fp4", "float4", "nvfp"))]
        ops_f = [k for k in dir(torch.nn.functional) if any(w in k.lower() for w in ("grouped", "scaled", "fp8", "fp4", "flash", "sdpa"))]
        print("torch ops:", ops_torch, flush=True)
        print("F ops:", ops_f, flush=True)
        print("grouped_mm probe:", fk._probe_torch_grouped_mm(device), flush=True)
        print("can_device_access_peer(0,1):", torch.cuda.can_device_access_peer(0, 1), flush=True)

    t0 = time.perf_counter()
    kv_cfg = _resolve_kv_quant_cfg("glob8_k4_v3_pk8", 20261201)
    teacher = StandaloneInklingStage(
        SHIPPED, stage_id=topo.stage_id, num_stages=2, is_teacher=True, device=device,
        activation_checkpointing=False, ac_mode="none", use_fp8=False,
        fp8_weight_cache="none", bf16_weight_cache="none", kv_quant_cfg=None,
    )
    teacher.eval()
    student = StandaloneInklingStage(
        SHIPPED, stage_id=topo.stage_id, num_stages=2, is_teacher=False, device=device,
        fit_dir=FIT_DIR, table_dir=FIT_DIR, dense_file=DENSE_FILE,
        fit_tag="public-v945-bw-kkt",
        train_codes=True, train_scales=True, train_tables=True,
        train_controllers=True, train_sconv=True, train_queries=True,
        offload_u_lat=True, offload_precision="int16", offload_gpu_grad_accum=True,
        offload_host_owner=True, cache_indices=True,
        activation_checkpointing=True, ac_mode="cheap", save_ac_on_cpu=False,
        use_fp8=False, fp8_weight_cache="none", bf16_weight_cache="all",
        kv_quant_cfg=kv_cfg,
    )
    student.enable_deferred_trellis_bwd(True)
    student.train()
    dist.barrier()
    if rank == 0:
        print(f"Loaded Stage 0+1 in {time.perf_counter()-t0:.1f}s", flush=True)

    # Realistic S=16384 packed batch (4 docs x 4096 tokens)
    S = 16384
    GA = 4
    g = torch.Generator(device="cpu").manual_seed(1234)
    ids_list = [torch.randint(100, 190000, (S,), generator=g, dtype=torch.int64, device=device) for _ in range(GA)]
    lbl_list = [torch.roll(x, -1) for x in ids_list]
    pos_1d = torch.arange(S, dtype=torch.int64) % 4096
    pad_1d = torch.zeros(S, dtype=torch.bool)
    metas = [PackedBatchMeta.from_batch(pos_1d, pad_1d, student.config, device, use_kv_quant=True) for _ in range(GA)]
    tok_ws = [torch.ones(S, dtype=torch.float32, device=device) for _ in range(GA)]
    text_ws = [torch.zeros(S, dtype=torch.float32, device=device) for _ in range(GA)]

    # Warmup 1 full GA=4 TS-1F1B step (compiles all Triton kernels & fills BF16 weight cache)
    run_pp2_ts_1f1b(
        topo, student, teacher, metas, ids_list, lbl_list, tok_ws, text_ws,
        need_teacher_flags=[True] * GA, global_w_sum=float(S * GA),
        tap_ids=(5, 23, 41, 48), q_chunk=8192, distill_chunk=8192,
        reverse_kl_weight=0.08, hidden_align_weight=0.05,
    )
    student.zero_grad(set_to_none=True)
    for p in student.iter_trellis_parts():
        if p._deferred_dw is not None:
            p._deferred_dw.zero_()
    torch.cuda.synchronize()
    dist.barrier()

    # Profile 1 full GA=4 TS-1F1B step on BOTH ranks!
    torch.cuda.reset_peak_memory_stats(device)
    dist.barrier()
    wall0 = time.perf_counter()
    with tprof.profile(
        activities=[tprof.ProfilerActivity.CPU, tprof.ProfilerActivity.CUDA],
        record_shapes=False,
        with_stack=False,
    ) as prof:
        run_pp2_ts_1f1b(
            topo, student, teacher, metas, ids_list, lbl_list, tok_ws, text_ws,
            need_teacher_flags=[True] * GA, global_w_sum=float(S * GA),
            tap_ids=(5, 23, 41, 48), q_chunk=8192, distill_chunk=8192,
            reverse_kl_weight=0.08, hidden_align_weight=0.05,
        )
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - wall0) * 1000.0
    dist.barrier()

    for r in (0, 1):
        if rank == r:
            evts = prof.key_averages()
            tot_cuda_ms = sum(e.self_device_time_total for e in evts) / 1000.0
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
            print(
                f"\n=== [2] Stage {r} GA={GA} S={S} ({S*GA} tok): wall={wall_ms:.1f}ms "
                f"({(S*GA)/(wall_ms/1000):.0f} tok/s) | sum_cuda={tot_cuda_ms:.1f}ms "
                f"| busy={100*tot_cuda_ms/max(1e-6,wall_ms):.1f}% | peak={peak_gib:.2f}GiB ===",
                flush=True,
            )
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=28), flush=True)
        dist.barrier()

    # [3] Targeted B200 micro-benchmarks on Stage 0 (real Layer 6: NVFP4 teacher + Trellis student, S=16384)
    if rank == 0:
        print("\n=== [3] Isolated B200 Micro-Benchmarks on Real Layer 6 (S=16384) ===", flush=True)
        t_layer = teacher.layers["6"]
        x = torch.randn((S, 2304), dtype=torch.bfloat16, device=device)

        scr0, scr1 = teacher.teacher_unpack_scratch
        ms_unpack = cuda_ms(lambda: t_layer.teacher_experts.unpack_into(scr0, scr1))
        w_gu, w_dn = t_layer.teacher_experts.unpack_into(scr0, scr1)
        with torch.no_grad():
            ms_t_moe_with_unpack = cuda_ms(
                lambda: t_layer._forward_experts(x, table_bank=None, teacher_scratch=teacher.teacher_unpack_scratch)
            )
            perm, offs, inv_perm, inv_2d, rw = _route_moe_chunk(
                x, t_layer.gate_weight, t_layer.gate_bias, 8, 128, teacher.config.route_scale
            )
            num_rows = S * 8
            ms_t_gmm_gu = cuda_ms(lambda: fk._grouped_gemm_bf16_fwd_raw(x, w_gu, perm, offs, 8, True))
            h_mid = torch.randn((num_rows, 1152), dtype=torch.bfloat16, device=device)
            ms_t_gmm_dn = cuda_ms(lambda: fk._grouped_gemm_bf16_fwd_raw(h_mid, w_dn, perm, offs, 8, False))

            # Compare Triton BF16 vs torch._grouped_mm!
            os.environ["INKLING_USE_TORCH_GROUPED_MM"] = "0"
            fk._GROUPED_MM_CAP_CACHE.clear()
            ms_tri_gu = cuda_ms(lambda: fk._grouped_gemm_bf16_fwd_raw(x, w_gu, perm, offs, 8, True))
            ms_tri_dn = cuda_ms(lambda: fk._grouped_gemm_bf16_fwd_raw(h_mid, w_dn, perm, offs, 8, False))

            dy_gu = torch.randn((num_rows, 2304), dtype=torch.bfloat16, device=device)
            dw_buf = torch.zeros_like(w_gu)
            ms_tri_dw_gu = cuda_ms(
                lambda: fk._grouped_gemm_bf16_dw_raw(dy_gu, x, perm, offs, 128, 8, True, out_dw=dw_buf, accum_dw=True)
            )
            ms_tri_dx_gu = cuda_ms(
                lambda: fk._grouped_gemm_bf16_dx_raw(dy_gu, w_gu, offs, inv_perm, S, 8, True)
            )
            os.environ["INKLING_USE_TORCH_GROUPED_MM"] = "auto"
            fk._GROUPED_MM_CAP_CACHE.clear()
            ms_gmm_dw_gu = cuda_ms(
                lambda: fk._grouped_gemm_bf16_dw_raw(dy_gu, x, perm, offs, 128, 8, True, out_dw=dw_buf, accum_dw=True)
            )
            ms_gmm_dx_gu = cuda_ms(
                lambda: fk._grouped_gemm_bf16_dx_raw(dy_gu, w_gu, offs, inv_perm, S, 8, True)
            )

            # Triton FP8 grouped GEMM
            w_gu_f8, w_gu_sc = fk.quantize_3d_per_row_fp8(w_gu)
            w_dn_f8, w_dn_sc = fk.quantize_3d_per_row_fp8(w_dn)
            ms_fp8_gu = cuda_ms(lambda: fk.grouped_gemm_fp8_fwd(x, w_gu_f8, w_gu_sc, perm, offs, num_rows, topk=8, gather=True))
            ms_fp8_dn = cuda_ms(lambda: fk.grouped_gemm_fp8_fwd(h_mid, w_dn_f8, w_dn_sc, perm, offs, num_rows, topk=8, gather=False))
            del w_gu_f8, w_gu_sc, w_dn_f8, w_dn_sc, dw_buf, dy_gu, h_mid

        print(f"Teacher L6 NVFP4 unpack_into:            {ms_unpack:.3f} ms (x24x32 = {ms_unpack*24*32/1000:.2f}s/step)", flush=True)
        print(f"Teacher L6 full _forward_experts:        {ms_t_moe_with_unpack:.3f} ms (x24x32 = {ms_t_moe_with_unpack*24*32/1000:.2f}s/step)", flush=True)
        print(f"BF16 torch._grouped_mm  gu={ms_t_gmm_gu:.3f}ms dn={ms_t_gmm_dn:.3f}ms | dx_gu={ms_gmm_dx_gu:.3f}ms dw_gu={ms_gmm_dw_gu:.3f}ms", flush=True)
        print(f"BF16 Triton grouped_mm  gu={ms_tri_gu:.3f}ms dn={ms_tri_dn:.3f}ms | dx_gu={ms_tri_dx_gu:.3f}ms dw_gu={ms_tri_dw_gu:.3f}ms", flush=True)
        print(f"FP8  Triton grouped_mm  gu={ms_fp8_gu:.3f}ms dn={ms_fp8_dn:.3f}ms", flush=True)

        # 3B. Relative attention fwd + bwd at S=16384 (sliding=1024 AND global=0)
        q = torch.randn((S, 24, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
        k = torch.randn((S, 8, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
        v = torch.randn((S, 8, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
        rel = torch.randn((S, 24, 64), dtype=torch.bfloat16, device=device, requires_grad=True)
        rproj = t_layer.rel_proj.detach().clone()
        rproj_rev = t_layer.rel_proj_rev.detach().clone()
        sink = torch.randn((S, 24), dtype=torch.bfloat16, device=device, requires_grad=True)
        do = torch.randn((S, 24, 128), dtype=torch.bfloat16, device=device)
        meta0 = metas[0]

        def bench_rel(win, label):
            def _fwd():
                with torch.no_grad():
                    fk.rel_attention_autograd(q, k, v, rel, rproj, sink, meta0.doc_starts, meta0.doc_lens, window=win, q_chunk=8192, rel_proj_rev=rproj_rev)
            def _fb():
                q.grad = k.grad = v.grad = rel.grad = sink.grad = None
                o = fk.rel_attention_autograd(q, k, v, rel, rproj, sink, meta0.doc_starts, meta0.doc_lens, window=win, q_chunk=8192, rel_proj_rev=rproj_rev)
                o.backward(do)
            mf = cuda_ms(_fwd, warmup=2, iters=5)
            mfb = cuda_ms(_fb, warmup=2, iters=5)
            print(f"RelAttn {label:22s} win={win:4d}: fwd={mf:.3f}ms | fwd+bwd={mfb:.3f}ms", flush=True)

        bench_rel(1024, "CURRENT (SM80 fallbk)")
        bench_rel(0,    "CURRENT (SM80 fallbk)")

        orig_cfg_fn = fk._fa2_rel_attn_configs
        for name, cfgs in (
            ("SM90 (128x128/64x64w4)", ((128, 128, 8, 2), (64, 64, 4, 2), (64, 64, 4, 1))),
            ("SM100-A (128x64w8)",     ((128, 64, 8, 2),  (64, 64, 8, 1), (64, 64, 8, 1))),
            ("SM100-B (128x128w8)",    ((128, 128, 8, 2), (64, 64, 8, 2), (64, 64, 8, 1))),
        ):
            fk._fa2_rel_attn_configs = lambda dev, w, hd, _c=cfgs: (
                (_c[0] if w == 0 else (64, 64, _c[0][2], _c[0][3])), _c[1], _c[2]
            )
            try:
                bench_rel(1024, name)
                bench_rel(0, name)
            except Exception as exc:
                print(f"RelAttn {name} FAILED: {exc}", flush=True)
        fk._fa2_rel_attn_configs = orig_cfg_fn

        # 3C. TurboQuant KV STE at S=16384
        ms_tq_k = cuda_ms(lambda: turboquant_kv_ste(k.detach(), student.kv_quant_signs_all[0], 4.0, conv_positions_i32=meta0.conv_positions, prefix_keep=8))
        ms_tq_v = cuda_ms(lambda: turboquant_kv_ste(v.detach(), student.kv_quant_signs_all[1], 3.0, conv_positions_i32=meta0.conv_positions, prefix_keep=8))
        print(f"TurboQuant KV STE (1 visit, S=16384): k={ms_tq_k:.3f}ms v={ms_tq_v:.3f}ms (x8x32 = {(ms_tq_k+ms_tq_v)*8*32/1000:.2f}s/step)", flush=True)

    if rank == 1:
        print("\n=== [4] Stage 1 200K Vocab Distill Chunk Micro-Benchmark (S=16384) ===", flush=True)
        sh = torch.randn((S, 2304), dtype=torch.bfloat16, device=device, requires_grad=True)
        th = torch.randn((S, 2304), dtype=torch.bfloat16, device=device)
        lbl = lbl_list[0]
        tw = tok_ws[0]
        txw = text_ws[0]
        for ch in (4096, 8192):
            def _run_d(c=ch):
                sh.grad = None
                loss = hdist.distillation_loss(
                    sh, student.unembed_weight, tw,
                    {"kind": "live", "hidden": th, "head": teacher.unembed_weight, "labels": lbl, "text_weight": txw},
                    student.config.final_logit_cap, float(S), chunk=c, reverse_kl_weight=0.08,
                )
                loss.backward()
            md = cuda_ms(_run_d, warmup=2, iters=4)
            print(f"200K Distill fwd+bwd chunk={ch}: {md:.3f} ms (x32 mb = {md*32/1000:.2f}s/step)", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
"""


@app.function(
    image=image,
    gpu="B200:2",
    cpu=32.0,
    memory=327680,
    timeout=900,
    volumes={
        "/vol_base": base_vol.read_only(),
        "/vol_qah": qah_vol.read_only(),
    },
)
def run_b200_profile() -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(_WORKER_SCRIPT)
        script_path = tf.name
    try:
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "16"
        env["HEAL_CPU_ADAMW_THREADS"] = "16"
        env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
        env["PYTHONSAFEPATH"] = "1"
        env["PYTHONPATH"] = "/workspace/trellis"
        subprocess.run(
            ["torchrun", "--standalone", "--nproc-per-node", "2", script_path],
            env=env,
            check=True,
        )
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


@app.local_entrypoint()
def main() -> None:
    run_b200_profile.remote()

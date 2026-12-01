# SPDX-License-Identifier: FSL-1.1-ALv2
"""Correctness tracer and multi-size throughput benchmark for cut/fast_bf16.py.

Run on the target card (e.g. CMP 170HX 64 GB) BEFORE any full evaluation or quant run:
  python -m cut.bench_runtime [--ids FILE] [--quick] [--sweep-tiles]

Step 1 (Tracer, mandatory gate):
  - Checks packed varlen invariance: 4 documents run packed in one batch vs separately.
  - Checks `cut/fast_bf16.py` against `cut/streamed.py` (both with BF16 weights)
    on real tokens: hidden-state error, top-1 agreement, and KL. Exits nonzero if the tracer
    shows a wiring or arithmetic fault.

Step 2 (Multi-size runtime sweep):
  - Measures sustained tokens/s, peak VRAM, and per-stage breakdown (attention, MoE GEMM,
    MoE route/sort, MoE SwiGLU+combine, dense proj, conv, depth/loop) across:
      * Single-document lengths: 1,024 / 4,096 / 8,192 / 16,384 / 32,768 tokens
      * Packed multi-doc batches: 16x1,024 (16K), 8x2,048 (16K), 2x16,384 (32K if it fits)
  - Reports projected wall time for `held-v1` (979,718 tokens) at each operating point.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from cut import fast_bf16
from cut.grids import MemberCut
from cut.score import read_documents
from cut.streamed import checkpoint_directory, final_states as streamed_final_states, load_model
from reference.config import read_text_config
from reference.model import Settings, softcap

# Held-v1 token count (48 passages + 66 answers), for projected full-eval wall-time readout.
HELD_V1_TOKENS = 979_718
# Tracer thresholds between fast_bf16 and together(--sixteen-bit) on the same BF16 resident weights.
# Across 48 looped MoE visits, even a 1-ULP BF16 reduction-order change (e.g. FlashAttention fp32
# online softmax vs explicit bf16-rounded attention, or cuBLAS M=2048 vs M=512 split-K) causes
# ~0.0027 nats KL / ~97.5% top-1 agreement; cross-document isolation at equal batch size is exact 0.0.
TRACER_MIN_AGREE = 0.965
TRACER_MAX_KL = 0.005


@torch.no_grad()
def compare_states(model, a_list: list[torch.Tensor], b_list: list[torch.Tensor]) -> dict:
    """Compute hidden-state diff, top-1 agreement, and exact fp64 KL between two state lists."""
    unembed_bf16 = model.host_unembedding.to(model.device, dtype=torch.bfloat16)
    a = torch.cat([t.to(model.device) for t in a_list], dim=0)
    b = torch.cat([t.to(model.device) for t in b_list], dim=0)
    max_diff = (a.float() - b.float()).abs().max().item()
    med_diff = (a.float() - b.float()).abs().median().item()
    rel_l2 = ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12)).item()

    agree_count = 0
    kl_sum = 0.0
    total = a.shape[0]
    cap = model.config.final_logit_cap
    chunk = 256
    for start in range(0, total, chunk):
        la = softcap((a[start : start + chunk].to(torch.bfloat16) @ unembed_bf16.T).float(), cap).double()
        lb = softcap((b[start : start + chunk].to(torch.bfloat16) @ unembed_bf16.T).float(), cap).double()
        pa = torch.log_softmax(la, dim=-1)
        pb = torch.log_softmax(lb, dim=-1)
        agree_count += int((pa.argmax(-1) == pb.argmax(-1)).sum().item())
        kl_sum += float((pb.exp() * (pb - pa)).sum().item())
    del unembed_bf16
    torch.cuda.empty_cache()
    return {
        "positions": total,
        "agree": agree_count / total,
        "kl": kl_sum / total,
        "state_rel_l2": rel_l2,
        "state_med_abs": med_diff,
        "state_max_abs": max_diff,
    }


def make_synthetic_docs(lengths: list[int], vocab: int, seed: int = 20261123) -> list[list[int]]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(10, vocab - 10, (n,), generator=gen).tolist() for n in lengths]


def run_tracer(model, docs: list[list[int]], kcfg: fast_bf16.KernelConfig) -> None:
    """Verify (1) exact zero cross-doc bleed, (1b) chunked-query invariance, (2) vs together --sixteen-bit."""
    print("=== TRACER 1: exact cross-document isolation (same batch size, replaced sibling docs) ===", flush=True)
    packed_out = fast_bf16.final_states(model, docs, kcfg=kcfg, return_bf16=True)
    alt_docs = [docs[0]] + [[(100 + i * 73) % model.config.unpadded_vocabulary_size] * len(d) for i, d in enumerate(docs[1:])]
    alt_out = fast_bf16.final_states(model, alt_docs, kcfg=kcfg, return_bf16=True)
    iso = compare_states(model, [packed_out[0]], [alt_out[0]])
    print(json.dumps(iso, indent=2), flush=True)
    if iso["state_max_abs"] != 0.0 or iso["kl"] != 0.0 or iso["agree"] != 1.0:
        raise SystemExit(f"TRACER 1 FAILED (cross-document bleed detected!): {iso}")

    print("=== TRACER 1b: chunked-query vs unchunked attention invariance ===", flush=True)
    longest = [max(docs, key=len)]
    unchunked = fast_bf16.final_states(model, longest, kcfg=kcfg, return_bf16=True)
    prev_max = fast_bf16.MAX_BIAS_TOKENS
    fast_bf16.MAX_BIAS_TOKENS = max(64, len(longest[0]) // 3)
    try:
        chunked = fast_bf16.final_states(model, longest, kcfg=kcfg, return_bf16=True)
    finally:
        fast_bf16.MAX_BIAS_TOKENS = prev_max
    chk_q = compare_states(model, chunked, unchunked)
    print(json.dumps(chk_q, indent=2), flush=True)
    if chk_q["agree"] < TRACER_MIN_AGREE or chk_q["kl"] > TRACER_MAX_KL:
        raise SystemExit(f"TRACER 1b FAILED (chunked vs unchunked divergence): {chk_q}")

    print("=== TRACER 2: fast_bf16 vs cut/streamed.py (same BF16 weights) ===", flush=True)
    model.settings = Settings(round_expert_inputs=False, round_to_bfloat16=True)
    ref_out = streamed_final_states(model, docs)
    chk = compare_states(model, packed_out, ref_out)
    print(json.dumps(chk, indent=2), flush=True)
    if chk["agree"] < TRACER_MIN_AGREE or chk["kl"] > TRACER_MAX_KL:
        raise SystemExit(f"TRACER 2 FAILED (fast_bf16 vs streamed): {chk}")
    print("TRACERS PASSED.\n", flush=True)


def benchmark_shape(
    model, label: str, docs: list[list[int]], kcfg: fast_bf16.KernelConfig, measure_stages: bool = True
) -> dict:
    """Warm up once (Triton JIT + allocator), then time a clean pass and optional stage breakdown."""
    total_tokens = sum(len(d) for d in docs)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        # Warmup (compiles Triton kernels for this shape).
        _ = fast_bf16.final_states(model, docs, kcfg=kcfg, return_bf16=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # Clean un-instrumented wall-clock run (no intra-visit cuda sync overhead).
        t0 = time.perf_counter()
        _ = fast_bf16.final_states(model, docs, kcfg=kcfg, return_bf16=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9

        stages = None
        if measure_stages:
            timings = fast_bf16.StageTimings()
            _ = fast_bf16.final_states(model, docs, kcfg=kcfg, timings=timings, return_bf16=True)
            stages = timings.as_dict()

        tok_s = total_tokens / elapsed
        est_held_min = (HELD_V1_TOKENS / tok_s) / 60.0
        row = {
            "label": label,
            "docs": len(docs),
            "tokens": total_tokens,
            "seconds": round(elapsed, 3),
            "tok_per_s": round(tok_s, 1),
            "est_held_v1_min": round(est_held_min, 2),
            "peak_gb": round(peak_gb, 2),
            "stages": stages,
        }
        print(
            f"{label:22s}  T={total_tokens:6d}  {elapsed:6.2f}s  {tok_s:7.1f} tok/s  "
            f"held-v1~{est_held_min:4.2f}m  peak={peak_gb:5.2f}GB",
            flush=True,
        )
        if stages:
            print("   stages(s):", stages, flush=True)
        return row
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"{label:22s}  T={total_tokens:6d}  OOM", flush=True)
        return {"label": label, "docs": len(docs), "tokens": total_tokens, "oom": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", type=Path, help="optional real ids file for tracer docs (else synthetic)")
    parser.add_argument("--cut", action="append", default=[], help="optional MemberCut specs to test quant load+speed")
    parser.add_argument("--quick", action="store_true", help="skip 32K and tile sweeps")
    parser.add_argument("--sweep-tiles", action="store_true", help="compare Triton attention/MoE tile configs at 16K")
    parser.add_argument("--out", type=Path, help="optional JSON path to save benchmark results")
    args = parser.parse_args()

    directory = checkpoint_directory()
    config = read_text_config(directory)
    cut = MemberCut(args.cut, config.num_layers) if args.cut else None

    t_load = time.perf_counter()
    model = load_model(directory, cut=cut, resident=True)
    load_s = time.perf_counter() - t_load
    print(
        f"Loaded resident BF16 model in {load_s:.1f} s "
        f"(expert load {model.expert_layers.load_seconds:.1f} s, VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB)",
        flush=True,
    )

    # Pick 4 short/medium real docs for the tracer (mixed lengths test varlen boundaries cleanly).
    if args.ids and args.ids.exists():
        all_docs = read_documents(args.ids)
        tracer_docs = [doc[:512] for doc in all_docs[:4]]
        # Also prepare a real 16K doc if available.
        long_pool = [doc[:-1] for doc in all_docs if len(doc) >= 16_384]
    else:
        tracer_docs = make_synthetic_docs([128, 317, 512, 203], config.unpadded_vocabulary_size)
        long_pool = []

    kcfg = fast_bf16.KernelConfig()
    run_tracer(model, tracer_docs, kcfg)

    def docs_of(lengths: list[int]) -> list[list[int]]:
        if long_pool and len(lengths) == 1 and lengths[0] <= len(long_pool[0]):
            return [long_pool[0][: lengths[0]]]
        return make_synthetic_docs(lengths, config.unpadded_vocabulary_size)

    print("=== MULTI-SIZE THROUGHPUT SWEEP (resident BF16) ===", flush=True)
    shapes = [
        ("1x1024", [1024]),
        ("1x4096", [4096]),
        ("1x8192", [8192]),
        ("1x16384", [16384]),
        ("8x1024_pack8k", [1024] * 8),
        ("16x1024_pack16k", [1024] * 16),
        ("8x2048_pack16k", [2048] * 8),
    ]
    if not args.quick:
        shapes += [
            ("1x32768_chunked", [32768]),
            ("24x1024_pack24k", [1024] * 24),
            ("2x16384_pack32k", [16384, 16384]),
        ]

    rows = [benchmark_shape(model, label, docs_of(lens), kcfg, measure_stages=True) for label, lens in shapes]

    tile_rows = []
    if args.sweep_tiles:
        print("\n=== TILE CONFIG SWEEP AT 1x16384 ===", flush=True)
        test_doc = docs_of([16384])
        candidates = [
            ("a64x64_m64x128x64", fast_bf16.KernelConfig(64, 64, 4, 2, 64, 128, 64, 4, 3)),
            ("a128x64_m64x128x64", fast_bf16.KernelConfig(128, 64, 8, 2, 64, 128, 64, 4, 3)),
            ("a64x64_m128x128x32", fast_bf16.KernelConfig(64, 64, 4, 2, 128, 128, 32, 8, 3)),
            ("a128x64_m128x128x64", fast_bf16.KernelConfig(128, 64, 8, 2, 128, 128, 64, 8, 2)),
        ]
        for name, cfg in candidates:
            tile_rows.append(benchmark_shape(model, name, test_doc, cfg, measure_stages=True))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"load_seconds": round(load_s, 2), "shapes": rows, "tiles": tile_rows}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()

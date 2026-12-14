#!/usr/bin/env python3
"""High-throughput multi-GPU HF Jobs vLLM benchmark & uncapped trace generator
for `thinkingmachines/Inkling-2-Mini` (NVFP4 + FP8 KV cache).

Fixes every naive bottleneck from `hf_jobs_vllm_smoke.py`:
  1. ZERO `sock_read` timeout (`aiohttp.ClientTimeout(total=None, connect=60, sock_connect=60)`)
     and `max_tokens` strictly omitted so long `effort=high` reasoning traces NEVER abort mid-flight.
  2. Sustained high-batch concurrency (`B = 128..512`, `--max-num-seqs 512`, `--max-num-batched-tokens 16384`)
     with continuous queue replenishment instead of a decaying 32-prompt straggler tail.
  3. Complete SM120 Blackwell Triton `MAX_CTAS` patch covering ALL THREE files:
     `ops/moe_sm120.py`, `ops/moe_humming.py` (HummingNVFP4Experts `_prepare_rows`), AND `ops/moe.py`
     (validated fail-closed before writing any file; skipped cleanly on SM90 Hopper / H200).
  4. Optional SM120 DSpark MTP `_RMSNorm` Triton fallback (`--enable-mtp`) avoiding missing SM120
     FlashInfer norm cubins when benchmarking/running speculative decoding on RTX PRO 6000.
  5. Full vLLM startup diagnostics ALWAYS printed (KV capacity, max concurrency, CUDA graph capture,
     attention/MoE backends, warnings/errors) + live Prometheus `vllm:generation_tokens_total`
     steady-state telemetry and GPU util/power/VRAM monitoring.
  6. Linear multi-GPU scaling (`1/2/4/8` GPUs = `N` independent single-GPU vLLM servers on ports
     `8000..8000+N-1`), private HF Storage Bucket volume persistence (`Volume(type="bucket", ...)`),
     atomic resumable shards, exact native `(prompt_token_ids, token_ids)` verification, full
     exclusion-identity forwarding (`orig_id`, `raw_prompt_sha256`, `prompt_sha256`, `source_keys`),
     early low-throughput fail-safe watchdog, and ZERO credentials passed into remote containers.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, Volume, run_job

os.umask(0o077)

DEFAULT_SECRETS_FILE: Path | None = (
    Path(os.environ["SECRETS_FILE"]) if os.environ.get("SECRETS_FILE") else None
)
PINNED_VLLM_IMAGE = (
    "vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
)
PINNED_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
PINNED_MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
SAFE_RELPATH_RE = re.compile(r"^[A-Za-z0-9._/\-]+$")
BUCKET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]*/[A-Za-z0-9][A-Za-z0-9._\-]*$")
TIMEOUT_RE = re.compile(r"^(\d+)([smh])$")

# Verified live via `HfApi.list_jobs_hardware()` on 2026-12-02
FLAVOR_SPECS: dict[str, tuple[int, float]] = {
    "rtx-pro-6000": (1, 2.75),
    "rtx-pro-6000x2": (2, 5.50),
    "rtx-pro-6000x4": (4, 11.00),
    "rtx-pro-6000x8": (8, 22.00),
    "h200": (1, 5.00),
    "h200x2": (2, 10.00),
    "h200x4": (4, 20.00),
    "h200x8": (8, 40.00),
}

REMOTE_WORKER_SCRIPT = textwrap.dedent(r'''
import asyncio
import ctypes
import errno
import hashlib
import json
import math
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

MODEL_ID = os.environ["INKLING_MODEL_ID"]
MODEL_REV = os.environ["INKLING_MODEL_REV"]
MODE = os.environ["INKLING_MODE"]  # "bench" or "generate"
EXPECTED_GPUS = int(os.environ["INKLING_EXPECTED_GPUS"])
HOURLY_USD = float(os.environ["INKLING_HOURLY_USD"])
MAX_LEN = int(os.environ.get("INKLING_MAX_LEN", "65536"))
MAX_NUM_SEQS = int(os.environ.get("INKLING_MAX_NUM_SEQS", "512"))
MAX_BATCHED_TOKENS = int(os.environ.get("INKLING_MAX_BATCHED_TOKENS", "16384"))
GPU_UTIL = float(os.environ.get("INKLING_GPU_UTIL", "0.95"))
ENABLE_MTP = os.environ.get("INKLING_ENABLE_MTP", "0") == "1"
PATCH_DSPARK_SM120 = os.environ.get("INKLING_PATCH_DSPARK_SM120", "1") == "1"

# Bench settings
BENCH_BATCHES = [int(x) for x in os.environ.get("INKLING_BENCH_BATCHES", "128,256,384,512").split(",") if x.strip()]
BENCH_WARMUP_S = float(os.environ.get("INKLING_BENCH_WARMUP_S", "25"))
BENCH_WINDOW_S = float(os.environ.get("INKLING_BENCH_WINDOW_S", "60"))
BENCH_EFFORT = os.environ.get("INKLING_BENCH_EFFORT", "high")

# Generate settings
QUEUE_PATH = os.environ.get("INKLING_QUEUE_PATH", "")
QUEUE_SHA256 = os.environ.get("INKLING_QUEUE_SHA256", "")
OUT_DIR = os.environ.get("INKLING_OUT_DIR", "")
STREAMS_PER_GPU = int(os.environ.get("INKLING_STREAMS_PER_GPU", "384"))
SHARD_ROWS = int(os.environ.get("INKLING_SHARD_ROWS", "64"))
DEFAULT_EFFORT = os.environ.get("INKLING_DEFAULT_EFFORT", "high")
TEMPERATURE = float(os.environ.get("INKLING_TEMPERATURE", "0.7"))
TOP_P = float(os.environ.get("INKLING_TOP_P", "0.95"))
BASE_SEED = int(os.environ.get("INKLING_SEED", "20261202"))
MAX_ROWS = int(os.environ.get("INKLING_MAX_ROWS", "0"))
STOP_AFTER_S = float(os.environ.get("INKLING_STOP_AFTER_S", "0"))
MIN_STEADY_TOK_S = float(os.environ.get("INKLING_MIN_STEADY_TOK_S", "0"))
RUN_ID = os.environ.get("INKLING_RUN_ID") or f"r{int(time.time())}_{os.getpid()}_{secrets.token_hex(4)}"

BENCH_SANITY_PROMPTS = [
    "Prove that sqrt(2) is irrational in 6 clear lines.",
    "Write a Python 3 function implementing binary search returning the leftmost insertion index.",
    "State and briefly explain the CAP theorem in distributed systems.",
    "Derive the closed form for the sum of the first n squares.",
]

BENCH_DEEP_TEMPLATES = [
    "Solve with complete mathematical rigor and check every boundary case: find all functions f: Z -> Z such that f(x^2 + f(y)) = y + (f(x))^2 for parameter offset k={n}, then prove whether any non-identity solutions exist modulo prime p={p}.",
    "Design and implement in clean Python 3 a complete link-cut tree supporting path-sum queries, path reversals, link, and cut in amortized O(log n) time for up to n={n} vertices, followed by a complete potential-function proof of amortized complexity.",
    "Provide a complete, self-contained derivation of the Fokker-Planck equation from the Chapman-Kolmogorov master equation for a bistable quartic potential V(x) = a*x^4/4 - b*x^2/2 with parameters a={n}, b={p}, and compute the Kramers escape rate via steepest descent.",
    "Design a wait-free single-producer single-consumer ring buffer in C11 with acquire/release atomics of capacity 2^{m}, prove linearizability under the C11 memory model, and show how false sharing and ABA hazards are eliminated.",
    "Prove Cheeger's inequality relating edge expansion h(G) of a finite d-regular graph (d={p}) to the second smallest eigenvalue of its normalized Laplacian, and construct an explicit family of graphs where each side of the inequality is tight up to constants.",
    "Analyze TLS 1.3 key schedule derivation via HKDF-Extract/Expand-Label across early, handshake, and application secrets for cipher suite index {n}, proving how transcript hashing prevents downgrade and cross-protocol attacks.",
    "Write a complete Python 3 implementation of Suffix Automaton + Suffix Tree conversion supporting online distinct-substring queries and k-th lexicographical substring queries on alphabets of size {p}, with full invariant proofs.",
    "Derive the Euler-Lagrange and Hamilton canonical equations for a spherical double pendulum with mass ratio {n}:{p}, compute the linearized normal modes around stable equilibrium, and explain Poincare-section diagnostics for chaos.",
    "Explain Serializable Snapshot Isolation (SSI) rw-antidependency cycle detection (SIREAD locks, dangerous structures) for workload skew {n}, prove why two consecutive rw-edges suffice as a conservative cycle condition, and construct a minimal false-positive abort schedule.",
    "Prove Wedderburn's little theorem that every finite division ring is a field using cyclotomic polynomials Phi_d(q) for prime power q={p} and the class equation, verifying every divisibility step explicitly.",
    "Implement a complete Python 3 persistent segment tree with lazy propagation supporting versioned range-add and k-th order statistic queries over {n} elements, and analyze exact memory overhead per update.",
    "Compare Raft leader election, Figure-8 commitment safety, and linearizable ReadIndex reads against Multi-Paxos with epoch leases under asymmetric network partitions of {p} nodes, including exact safety invariants.",
]


def log(msg: str) -> None:
    print(f"[hf-gen {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def query_gpus() -> list[dict[str, str]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            gpus.append({"index": parts[0], "name": parts[1], "memory": parts[2], "cc": parts[3]})
    return gpus


def query_gpu_telemetry() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,power.draw,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = []
        for ln in out.splitlines():
            cols = [c.strip() for c in ln.split(",")]
            if len(cols) >= 5:
                parts.append(f"g{cols[0]}:{cols[1]}%/{cols[2]}MiB/{cols[3]}W/{cols[4]}MHz")
        return " ".join(parts)
    except Exception:
        return "n/a"


def patch_sm120_kernels(*, enable_mtp: bool, patch_dspark: bool) -> None:
    """Validate ALL SM120 Triton ops files BEFORE writing ANY; fail closed on unexpected layout."""
    ops_candidates = list(Path("/usr/local/lib").glob("python*/dist-packages/vllm/models/inkling2/nvidia/ops"))
    if not ops_candidates:
        raise RuntimeError("inkling2 nvidia/ops dir not found under /usr/local/lib")
    ops_dir = ops_candidates[0]
    nvidia_dir = ops_dir.parent

    p_sm120 = ops_dir / "moe_sm120.py"
    p_humming = ops_dir / "moe_humming.py"
    p_moe = ops_dir / "moe.py"
    p_dspark = nvidia_dir / "dspark.py"
    for p in (p_sm120, p_humming, p_moe):
        if not p.is_file():
            raise RuntimeError(f"Missing required SM120 ops file: {p}")

    # 1. ops/moe_sm120.py
    t_sm120 = p_sm120.read_text(encoding="utf-8")
    n_sm120 = t_sm120.count("MAX_CTAS: tl.constexpr,")
    if n_sm120 == 2:
        new_sm120: str | None = t_sm120.replace("MAX_CTAS: tl.constexpr,", "MAX_CTAS,")
    elif n_sm120 == 0 and t_sm120.count("    MAX_CTAS,\n    N: tl.constexpr,") == 2:
        new_sm120 = None
    else:
        raise RuntimeError(f"Unexpected MAX_CTAS layout in {p_sm120}: count={n_sm120}")

    # 2. ops/moe_humming.py (_prepare_rows MAX_CTAS: tl.constexpr -> runtime int)
    t_hum = p_humming.read_text(encoding="utf-8")
    n_hum = t_hum.count("MAX_CTAS: tl.constexpr,")
    if n_hum == 1:
        new_hum: str | None = t_hum.replace("MAX_CTAS: tl.constexpr,", "MAX_CTAS,", 1)
    elif n_hum == 0 and t_hum.count("    TILE: tl.constexpr,\n    MAX_CTAS,\n    BLOCK: tl.constexpr,") == 1:
        new_hum = None
    else:
        raise RuntimeError(f"Unexpected MAX_CTAS layout in {p_humming}: count={n_hum}")

    # 3. ops/moe.py
    t_moe = p_moe.read_text(encoding="utf-8")
    moe_repls = [
        (
            "    TILE: tl.constexpr,\n    MAX_CTAS: tl.constexpr,\n):\n    \"\"\"Lays out the experts' rows",
            "    TILE: tl.constexpr,\n    MAX_CTAS,\n    CTAS_POW2: tl.constexpr,\n):\n    \"\"\"Lays out the experts' rows",
        ),
        (
            "    ctas = tl.arange(0, triton.next_power_of_2(MAX_CTAS))",
            "    ctas = tl.arange(0, CTAS_POW2)",
        ),
        (
            "    TILE: tl.constexpr,\n    MAX_CTAS: tl.constexpr,\n):\n    \"\"\"Places the local rows",
            "    TILE: tl.constexpr,\n    MAX_CTAS,\n):\n    \"\"\"Places the local rows",
        ),
        (
            "    TILE: tl.constexpr,\n    MAX_CTAS: tl.constexpr,\n    NVFP4: tl.constexpr,",
            "    TILE: tl.constexpr,\n    MAX_CTAS,\n    NVFP4: tl.constexpr,",
        ),
        (
            "    TILE: tl.constexpr,\n    MAX_CTAS: tl.constexpr,\n):\n    # Selects a token's experts",
            "    TILE: tl.constexpr,\n    MAX_CTAS,\n    CTAS_POW2: tl.constexpr,\n):\n    # Selects a token's experts",
        ),
        (
            "        _place_experts(Counts, Starts, Tiles, NUM_LOCAL, LOCAL_POW2, TILE, MAX_CTAS)",
            "        _place_experts(Counts, Starts, Tiles, NUM_LOCAL, LOCAL_POW2, TILE, MAX_CTAS, CTAS_POW2)",
        ),
        (
            "        TILE=plan.tile,\n        MAX_CTAS=plan.max_ctas,\n        num_warps=4 if tokens <= 128 else 1,",
            "        TILE=plan.tile,\n        MAX_CTAS=plan.max_ctas,\n        CTAS_POW2=triton.next_power_of_2(plan.max_ctas),\n        num_warps=4 if tokens <= 128 else 1,",
        ),
    ]
    if "MAX_CTAS: tl.constexpr" not in t_moe and all(t_moe.count(new) == 1 and old not in t_moe for old, new in moe_repls):
        new_moe: str | None = None
    else:
        bad = [(i, t_moe.count(old)) for i, (old, _) in enumerate(moe_repls) if t_moe.count(old) != 1]
        if bad:
            raise RuntimeError(f"Unexpected layout in {p_moe}: expected count==1 for all hunks, got {bad}")
        new_moe = t_moe
        for old, new in moe_repls:
            new_moe = new_moe.replace(old, new, 1)
        if "MAX_CTAS: tl.constexpr" in new_moe or not all(new_moe.count(new) == 1 for _, new in moe_repls):
            raise RuntimeError(f"Post-patch verification failed for {p_moe}")

    # 4. Optional dspark.py SM120 RMSNorm Triton fallback when MTP is enabled
    new_dspark: str | None = None
    if enable_mtp and patch_dspark:
        if not p_dspark.is_file():
            raise RuntimeError(f"Missing dspark.py for SM120 MTP patch: {p_dspark}")
        t_ds = p_dspark.read_text(encoding="utf-8")
        old_ds = (
            "        from flashinfer.norm import fused_add_rmsnorm, rmsnorm\n\n"
            "        if residual is None:\n"
            "            return rmsnorm(x, self.weight, self.eps)\n"
            "        # In place: residual += x; x = norm(residual), from the unrounded sum.\n"
            "        fused_add_rmsnorm(x, residual, self.weight, self.eps)\n"
            "        return x"
        )
        rep_ds = (
            "        from .ops.norm import rms_norm\n\n"
            "        if residual is None:\n"
            "            return rms_norm(x, self.weight, self.eps)\n"
            "        # In place: residual += x; x = norm(residual), from the unrounded fp32 sum.\n"
            "        sum_fp32 = residual.to(torch.float32) + x.to(torch.float32)\n"
            "        residual.copy_(sum_fp32.to(residual.dtype))\n"
            "        x.copy_(rms_norm(sum_fp32, self.weight, self.eps, out_dtype=x.dtype))\n"
            "        return x"
        )
        if t_ds.count(rep_ds) == 1 and old_ds not in t_ds:
            new_dspark = None
        elif t_ds.count(old_ds) == 1 and rep_ds not in t_ds:
            new_dspark = t_ds.replace(old_ds, rep_ds, 1)
        else:
            raise RuntimeError(
                f"Unexpected _RMSNorm layout in {p_dspark}: old={t_ds.count(old_ds)}, rep={t_ds.count(rep_ds)}"
            )

    # Apply ONLY after ALL validations passed
    if new_sm120 is not None:
        p_sm120.write_text(new_sm120, encoding="utf-8")
        log(f"Patched {p_sm120}")
    if new_hum is not None:
        p_humming.write_text(new_hum, encoding="utf-8")
        log(f"Patched {p_humming}")
    if new_moe is not None:
        p_moe.write_text(new_moe, encoding="utf-8")
        log(f"Patched {p_moe}")
    if new_dspark is not None:
        p_dspark.write_text(new_dspark, encoding="utf-8")
        log(f"Patched {p_dspark} (SM120 Triton RMSNorm for DSpark MTP)")


def parse_metric(text: str, name: str) -> float:
    total = 0.0
    found = False
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith(name + "{") or line.startswith(name + " "):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    total += float(parts[1])
                    found = True
                except ValueError:
                    pass
    return total if found else float("nan")


def scrape_metrics_sync(port: int) -> dict[str, float]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
            txt = r.read().decode("utf-8", errors="ignore")
    except Exception:
        return {}
    return {
        "gen_tok": parse_metric(txt, "vllm:generation_tokens_total"),
        "prm_tok": parse_metric(txt, "vllm:prompt_tokens_total"),
        "running": parse_metric(txt, "vllm:num_requests_running"),
        "waiting": parse_metric(txt, "vllm:num_requests_waiting"),
        "kv_pct": parse_metric(txt, "vllm:kv_cache_usage_perc"),
        "preempt": parse_metric(txt, "vllm:num_preemptions_total"),
        "mtp_accept": parse_metric(txt, "vllm:spec_decode_num_accepted_tokens_total"),
        "mtp_draft": parse_metric(txt, "vllm:spec_decode_num_draft_tokens_total"),
    }


async def scrape_all_metrics(session: Any, ports: list[int]) -> dict[str, Any]:
    per_gpu: list[dict[str, float]] = []
    all_ok = True
    for port in ports:
        try:
            async with session.get(
                f"http://127.0.0.1:{port}/metrics",
                timeout=session.timeout.__class__(total=5),
            ) as r:
                if r.status != 200:
                    all_ok = False
                    txt = ""
                else:
                    txt = await r.text()
        except Exception:
            all_ok = False
            txt = ""
        row = {
            "gen_tok": parse_metric(txt, "vllm:generation_tokens_total"),
            "prm_tok": parse_metric(txt, "vllm:prompt_tokens_total"),
            "running": parse_metric(txt, "vllm:num_requests_running"),
            "waiting": parse_metric(txt, "vllm:num_requests_waiting"),
            "kv_pct": parse_metric(txt, "vllm:kv_cache_usage_perc"),
            "preempt": parse_metric(txt, "vllm:num_preemptions_total"),
            "mtp_accept": parse_metric(txt, "vllm:spec_decode_num_accepted_tokens_total"),
            "mtp_draft": parse_metric(txt, "vllm:spec_decode_num_draft_tokens_total"),
        }
        for req_k in ("gen_tok", "prm_tok", "running", "waiting", "preempt"):
            if not math.isfinite(row[req_k]):
                all_ok = False
        per_gpu.append(row)

    def _strict_sum(k: str) -> float:
        vals = [g[k] for g in per_gpu]
        if any(not math.isfinite(v) for v in vals):
            return float("nan")
        s = sum(vals)
        return s if math.isfinite(s) else float("nan")

    def _opt_sum(k: str) -> float:
        vals = [g[k] for g in per_gpu]
        if any(not math.isfinite(v) for v in vals):
            return float("nan")
        s = sum(vals)
        return s if math.isfinite(s) else float("nan")

    sums = {k: _strict_sum(k) for k in ("gen_tok", "prm_tok", "running", "waiting", "preempt")}
    if any(not math.isfinite(v) for v in sums.values()):
        all_ok = False

    kv_vals = [g["kv_pct"] for g in per_gpu if math.isfinite(g["kv_pct"])]
    return {
        "ok": all_ok,
        "gen_tok": sums["gen_tok"],
        "prm_tok": sums["prm_tok"],
        "running": sums["running"],
        "waiting": sums["waiting"],
        "kv_max_pct": (max(kv_vals) * 100.0) if len(kv_vals) == len(per_gpu) else float("nan"),
        "kv_mean_pct": (sum(kv_vals) / len(kv_vals) * 100.0) if len(kv_vals) == len(per_gpu) else float("nan"),
        "preempt": sums["preempt"],
        "mtp_accept": _opt_sum("mtp_accept"),
        "mtp_draft": _opt_sum("mtp_draft"),
        "per_gpu": per_gpu,
    }


def dump_vllm_startup_diag(log_path: Path, gpu_idx: int, *, full_tail: bool = False) -> None:
    if not log_path.is_file():
        return
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    lines = txt.splitlines()
    diag_keys = (
        "Available KV",
        "GPU KV",
        "KV cache",
        "Maximum concurrency",
        "Graph capturing",
        "Capturing CUDA",
        "Model loading",
        "Attention",
        "attention",
        "Backend",
        "backend",
        "Humming",
        "humming",
        "NVFP4",
        "nvfp4",
        "fp8",
        "FP8",
        "dspark",
        "speculative",
        "WARNING",
        "ERROR",
        "Exception",
        "Traceback",
        "EngineCore",
        "cudaError",
    )
    hits = [f"L{idx}: {ln}" for idx, ln in enumerate(lines, start=1) if any(k in ln for k in diag_keys)]
    print(f"=== VLLM GPU{gpu_idx} STARTUP DIAGNOSTICS (lines={len(lines)}, hits={len(hits)}) ===", flush=True)
    for ln in hits[-90:]:
        print(ln[:260], flush=True)
    if full_tail:
        print(f"=== VLLM GPU{gpu_idx} LOG TAIL (last 120 lines) ===", flush=True)
        for ln in lines[-120:]:
            print(ln[:260], flush=True)


def check_all_servers_alive(servers: list[tuple[int, int, subprocess.Popen, Path]]) -> tuple[int, int] | None:
    for gpu_idx, _port, proc, _lp in servers:
        rc = proc.poll()
        if rc is not None:
            return gpu_idx, rc
    return None


async def run_sanity_check(session: Any, ports: list[int]) -> dict[str, Any]:
    """Verify exact uncapped `finish_reason == stop` + exact `(prompt_token_ids, token_ids)` on every GPU."""
    results: list[dict[str, Any]] = []

    async def one(i: int, port: int, prompt: str) -> None:
        # STRICTLY UNCAPPED: `max_tokens` omitted!
        body = {
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": prompt}],
            "return_token_ids": True,
            "reasoning_effort": "medium",
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "seed": BASE_SEED + i,
        }
        t0 = time.monotonic()
        try:
            async with session.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body) as resp:
                raw = await resp.text()
                if resp.status != 200:
                    results.append({"ok": False, "port": port, "err": f"HTTP {resp.status}: {raw[:200]}"})
                    return
                data = json.loads(raw)
        except Exception as exc:
            results.append({"ok": False, "port": port, "err": repr(exc)})
            return
        choice = (data.get("choices") or [{}])[0]
        p_ids = data.get("prompt_token_ids") or []
        a_ids = choice.get("token_ids") or []
        usage = data.get("usage") or {}
        exact = (
            bool(p_ids)
            and bool(a_ids)
            and len(p_ids) == usage.get("prompt_tokens")
            and len(a_ids) == usage.get("completion_tokens")
        )
        results.append({
            "ok": True,
            "port": port,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": len(p_ids),
            "completion_tokens": len(a_ids),
            "native_ids_exact": exact,
            "elapsed_s": round(time.monotonic() - t0, 2),
        })

    tasks = []
    for idx, port in enumerate(ports):
        for j, pr in enumerate(BENCH_SANITY_PROMPTS):
            tasks.append(one(idx * 10 + j, port, pr))
    await asyncio.gather(*tasks)
    ok_rows = [r for r in results if r["ok"]]
    err_rows = [r for r in results if not r["ok"]]
    return {
        "total": len(tasks),
        "ok": len(ok_rows),
        "errors": len(err_rows),
        "sample_errors": [r["err"] for r in err_rows[:3]],
        "finish_stop": sum(1 for r in ok_rows if r["finish_reason"] == "stop"),
        "native_ids_exact": sum(1 for r in ok_rows if r["native_ids_exact"]),
        "mean_out_tokens": round(sum(r["completion_tokens"] for r in ok_rows) / max(1, len(ok_rows)), 1),
        "max_elapsed_s": round(max((r["elapsed_s"] for r in ok_rows), default=0.0), 2),
    }


async def _scrape_required_metrics(
    session: Any,
    ports: list[int],
    shutdown_event: asyncio.Event | None = None,
    retries: int = 3,
) -> dict[str, Any] | None:
    for _ in range(retries):
        if shutdown_event is not None and shutdown_event.is_set():
            return None
        scrape_t = asyncio.create_task(scrape_all_metrics(session, ports))
        if shutdown_event is None:
            m = await scrape_t
        else:
            shut_t = asyncio.create_task(shutdown_event.wait())
            done, _ = await asyncio.wait({scrape_t, shut_t}, return_when=asyncio.FIRST_COMPLETED)
            if shut_t in done:
                scrape_t.cancel()
                await asyncio.gather(scrape_t, return_exceptions=True)
                return None
            shut_t.cancel()
            await asyncio.gather(shut_t, return_exceptions=True)
            m = scrape_t.result()
        if m["ok"]:
            return m
        if shutdown_event is None:
            await asyncio.sleep(1.0)
        else:
            sleep_t = asyncio.create_task(asyncio.sleep(1.0))
            shut_t = asyncio.create_task(shutdown_event.wait())
            done_s, _ = await asyncio.wait({sleep_t, shut_t}, return_when=asyncio.FIRST_COMPLETED)
            for t in (sleep_t, shut_t):
                if t not in done_s:
                    t.cancel()
            await asyncio.gather(sleep_t, shut_t, return_exceptions=True)
            if shutdown_event.is_set():
                return None
    if shutdown_event is not None and shutdown_event.is_set():
        return None
    raise RuntimeError("Failed to scrape complete Prometheus metrics across all GPU servers")


async def run_bench_mode(
    servers: list[tuple[int, int, subprocess.Popen, Path]],
    shutdown_event: asyncio.Event,
) -> tuple[int, dict[str, Any]]:
    import aiohttp

    ports = [s[1] for s in servers]
    num_gpus = len(ports)
    max_b = max(BENCH_BATCHES) if BENCH_BATCHES else 256
    connector = aiohttp.TCPConnector(
        limit=max_b * num_gpus + 128,
        limit_per_host=max_b + 64,
        force_close=False,
        keepalive_timeout=300,
    )
    # ZERO sock_read timeout — NEVER cut off uncapped generation!
    timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_connect=60)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        if shutdown_event.is_set():
            return 143, {"interrupted": True, "sweep": []}
        log(f"Running uncapped native-ID sanity check ({len(BENCH_SANITY_PROMPTS)} prompts x {num_gpus} GPU)...")
        sanity_task = asyncio.create_task(run_sanity_check(session, ports))
        shut_task = asyncio.create_task(shutdown_event.wait())
        done, _ = await asyncio.wait({sanity_task, shut_task}, return_when=asyncio.FIRST_COMPLETED)
        if shut_task in done:
            sanity_task.cancel()
            await asyncio.gather(sanity_task, return_exceptions=True)
            return 143, {"interrupted": True, "sweep": []}
        shut_task.cancel()
        await asyncio.gather(shut_task, return_exceptions=True)
        sanity = sanity_task.result()
        log(f"SANITY: {json.dumps(sanity)}")
        if sanity["errors"] > 0 or sanity["finish_stop"] != sanity["total"] or sanity["native_ids_exact"] != sanity["total"]:
            return 2, {"sanity": sanity, "sweep": []}

        sweep_rows: list[dict[str, Any]] = []
        primes = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179]

        for b_per_gpu in BENCH_BATCHES:
            if shutdown_event.is_set():
                return 143, {"interrupted": True, "sanity": sanity, "sweep": sweep_rows}
            dead = check_all_servers_alive(servers)
            if dead is not None:
                log(f"vLLM GPU{dead[0]} died (rc={dead[1]}) before B={b_per_gpu}!")
                return 1, {"sanity": sanity, "sweep": sweep_rows}

            stop_ev = asyncio.Event()
            req_counter = [0]
            comp_stats = {"completed": 0, "comp_toks": 0, "stop": 0, "length": 0, "err": 0}

            async def bench_worker(port: int) -> None:
                while not stop_ev.is_set() and not shutdown_event.is_set():
                    idx = req_counter[0]
                    req_counter[0] += 1
                    tpl = BENCH_DEEP_TEMPLATES[idx % len(BENCH_DEEP_TEMPLATES)]
                    msg = tpl.format(n=200 + idx, p=primes[idx % len(primes)], m=10 + (idx % 6))
                    # STRICTLY UNCAPPED: `max_tokens` omitted!
                    body = {
                        "model": "inkling-2-mini",
                        "messages": [{"role": "user", "content": msg}],
                        "return_token_ids": True,
                        "reasoning_effort": BENCH_EFFORT,
                        "temperature": TEMPERATURE,
                        "top_p": TOP_P,
                        "seed": BASE_SEED + 10000 + idx,
                    }
                    try:
                        async with session.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body) as resp:
                            if resp.status != 200:
                                comp_stats["err"] += 1
                                await asyncio.sleep(0.5)
                                continue
                            data = await resp.json()
                            choice = (data.get("choices") or [{}])[0]
                            usage = data.get("usage") or {}
                            comp_stats["completed"] += 1
                            comp_stats["comp_toks"] += int(usage.get("completion_tokens") or 0)
                            if choice.get("finish_reason") == "stop":
                                comp_stats["stop"] += 1
                            else:
                                comp_stats["length"] += 1
                    except asyncio.CancelledError:
                        return
                    except Exception:
                        comp_stats["err"] += 1
                        await asyncio.sleep(0.2)

            log(f"--- Sweep B={b_per_gpu}/GPU (total={b_per_gpu * num_gpus}, effort={BENCH_EFFORT}, uncapped) ---")
            tasks = [
                asyncio.create_task(bench_worker(port))
                for port in ports
                for _ in range(b_per_gpu)
            ]
            interrupted_here = False
            try:
                t_warm = time.monotonic()
                while time.monotonic() - t_warm < BENCH_WARMUP_S:
                    if shutdown_event.is_set():
                        interrupted_here = True
                        break
                    await asyncio.sleep(1.5)
                    dead = check_all_servers_alive(servers)
                    if dead is not None:
                        raise RuntimeError(f"vLLM GPU{dead[0]} died (rc={dead[1]}) during warmup")
                if interrupted_here:
                    return 143, {"interrupted": True, "sanity": sanity, "sweep": sweep_rows}

                m0 = await _scrape_required_metrics(session, ports, shutdown_event)
                if m0 is None or shutdown_event.is_set():
                    return 143, {"interrupted": True, "sanity": sanity, "sweep": sweep_rows}
                t0 = time.monotonic()
                prev_m, prev_t = m0, t0
                run_samples: list[float] = []
                wait_samples: list[float] = []
                kv_samples: list[float] = []
                n_polls = max(1, int(round(BENCH_WINDOW_S / 15.0)))
                step_s = BENCH_WINDOW_S / n_polls
                for poll_i in range(1, n_polls + 1):
                    t_step_end = time.monotonic() + step_s
                    while time.monotonic() < t_step_end:
                        if shutdown_event.is_set():
                            interrupted_here = True
                            break
                        await asyncio.sleep(min(1.0, max(0.05, t_step_end - time.monotonic())))
                    if interrupted_here:
                        return 143, {"interrupted": True, "sanity": sanity, "sweep": sweep_rows}
                    dead = check_all_servers_alive(servers)
                    if dead is not None:
                        raise RuntimeError(f"vLLM GPU{dead[0]} died (rc={dead[1]}) during window")
                    ms_t = asyncio.create_task(scrape_all_metrics(session, ports))
                    sh_t = asyncio.create_task(shutdown_event.wait())
                    done_p, _ = await asyncio.wait({ms_t, sh_t}, return_when=asyncio.FIRST_COMPLETED)
                    if sh_t in done_p:
                        ms_t.cancel()
                        await asyncio.gather(ms_t, return_exceptions=True)
                        return 143, {"interrupted": True, "sanity": sanity, "sweep": sweep_rows}
                    sh_t.cancel()
                    await asyncio.gather(sh_t, return_exceptions=True)
                    ms = ms_t.result()
                    now_t = time.monotonic()
                    if not ms["ok"]:
                        log(f"  [B={b_per_gpu} {poll_i}/{n_polls}] metrics scrape incomplete — skipping delta sample")
                        continue
                    dt_i = max(1e-6, now_t - prev_t)
                    inst_gen = (ms["gen_tok"] - prev_m["gen_tok"]) / dt_i
                    inst_prm = (ms["prm_tok"] - prev_m["prm_tok"]) / dt_i
                    run_samples.append(ms["running"])
                    wait_samples.append(ms["waiting"])
                    if not math.isnan(ms["kv_max_pct"]):
                        kv_samples.append(ms["kv_max_pct"])
                    log(
                        f"  [B={b_per_gpu} {poll_i}/{n_polls}] GEN={inst_gen:.1f} tok/s "
                        f"({inst_gen / num_gpus:.1f}/GPU) PRM={inst_prm:.1f} "
                        f"run={ms['running']:.0f} wait={ms['waiting']:.0f} "
                        f"kv_max={ms['kv_max_pct']:.1f}% preempt={ms['preempt'] - m0['preempt']:.0f} "
                        f"done={comp_stats['completed']} err={comp_stats['err']} | {query_gpu_telemetry()}"
                    )
                    prev_m, prev_t = ms, now_t

                m1 = await _scrape_required_metrics(session, ports, shutdown_event)
                if m1 is None or shutdown_event.is_set():
                    return 143, {"interrupted": True, "sanity": sanity, "sweep": sweep_rows}
                t1 = time.monotonic()
                dt = max(1e-6, t1 - t0)
                gen_rate = (m1["gen_tok"] - m0["gen_tok"]) / dt
                prm_rate = (m1["prm_tok"] - m0["prm_tok"]) / dt
                preempts = m1["preempt"] - m0["preempt"]
                mtp_rate = None
                if (
                    math.isfinite(m0["mtp_draft"])
                    and math.isfinite(m1["mtp_draft"])
                    and math.isfinite(m0["mtp_accept"])
                    and math.isfinite(m1["mtp_accept"])
                ):
                    mtp_d = m1["mtp_draft"] - m0["mtp_draft"]
                    mtp_a = m1["mtp_accept"] - m0["mtp_accept"]
                    if mtp_d > 0:
                        mtp_rate = round(mtp_a / mtp_d, 3)
                usd_1m = (HOURLY_USD / (gen_rate * 3600.0)) * 1e6 if gen_rate > 0 else float("inf")
                row = {
                    "b_per_gpu": b_per_gpu,
                    "b_total": b_per_gpu * num_gpus,
                    "window_s": round(dt, 1),
                    "gen_tok_s": round(gen_rate, 1),
                    "gen_tok_s_per_gpu": round(gen_rate / num_gpus, 1),
                    "prm_tok_s": round(prm_rate, 1),
                    "avg_running": round(sum(run_samples) / max(1, len(run_samples)), 1),
                    "avg_waiting": round(sum(wait_samples) / max(1, len(wait_samples)), 1),
                    "kv_max_pct": round(max(kv_samples), 1) if kv_samples else None,
                    "preemptions": int(round(preempts)),
                    "completed_during_b": comp_stats["completed"],
                    "errors": comp_stats["err"],
                    "mtp_accept_rate": mtp_rate,
                    "est_usd_per_1m_out": round(usd_1m, 4) if math.isfinite(usd_1m) else None,
                    "est_100m_out_usd": round(usd_1m * 100.0, 2) if math.isfinite(usd_1m) else None,
                    "est_100m_out_hours": round(100e6 / max(gen_rate * 3600.0, 1.0), 2),
                }
                sweep_rows.append(row)
                log(f"  => RESULT B={b_per_gpu}: {json.dumps(row)}")
            finally:
                stop_ev.set()
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if not shutdown_event.is_set() and check_all_servers_alive(servers) is None:
                    drained = False
                    drain_deadline = time.monotonic() + 30.0
                    while time.monotonic() < drain_deadline and not shutdown_event.is_set():
                        rem = drain_deadline - time.monotonic()
                        if rem <= 0:
                            break
                        scrape_t = asyncio.create_task(scrape_all_metrics(session, ports))
                        shut_t = asyncio.create_task(shutdown_event.wait())
                        done_d, _ = await asyncio.wait(
                            {scrape_t, shut_t},
                            timeout=min(5.0, rem),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if shut_t in done_d or shutdown_event.is_set():
                            scrape_t.cancel()
                            await asyncio.gather(scrape_t, shut_t, return_exceptions=True)
                            break
                        shut_t.cancel()
                        await asyncio.gather(shut_t, return_exceptions=True)
                        if scrape_t not in done_d:
                            scrape_t.cancel()
                            await asyncio.gather(scrape_t, return_exceptions=True)
                            break
                        ms_drain = scrape_t.result()
                        if ms_drain["ok"] and ms_drain["running"] <= 0 and ms_drain["waiting"] <= 0:
                            drained = True
                            break
                        sleep_for = min(1.0, max(0.0, drain_deadline - time.monotonic()))
                        if sleep_for > 0:
                            sl_t = asyncio.create_task(asyncio.sleep(sleep_for))
                            sh2_t = asyncio.create_task(shutdown_event.wait())
                            done_sl, _ = await asyncio.wait({sl_t, sh2_t}, return_when=asyncio.FIRST_COMPLETED)
                            for t in (sl_t, sh2_t):
                                if t not in done_sl:
                                    t.cancel()
                            await asyncio.gather(sl_t, sh2_t, return_exceptions=True)
                    if not drained and not shutdown_event.is_set():
                        raise RuntimeError(f"vLLM failed to drain active requests within 30s after B={b_per_gpu}")

        if shutdown_event.is_set():
            return 143, {"interrupted": True, "sanity": sanity, "sweep": sweep_rows}
        return 0, {"sanity": sanity, "sweep": sweep_rows}


def _renameat2_noreplace(dir_fd: int, old_name: str, new_name: str) -> bool:
    """Issue Linux atomic non-overwriting renameat2(RENAME_NOREPLACE=1); return False only if the mount rejects it as unsupported."""
    libc = ctypes.CDLL(None, use_errno=True)
    fn = getattr(libc, "renameat2", None)
    if fn is None:
        raise RuntimeError("libc lacks renameat2; cannot verify non-overwriting rename support on mount")
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    rc = fn(dir_fd, os.fsencode(old_name), dir_fd, os.fsencode(new_name), 1)
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err == errno.EEXIST:
        raise FileExistsError(errno.EEXIST, os.strerror(err), new_name)
    if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
        return False
    raise OSError(err, os.strerror(err), new_name)


def _publish_temp_file_dirfd(dir_fd: int, tmp_name: str, fin_name: str) -> str:
    """Publish hidden temp file to final shard name: prefers os.link, then renameat2(RENAME_NOREPLACE),
    falling back to guarded os.replace ONLY when the mount reports both link and renameat2 unsupported (128-bit unique nonce)."""
    try:
        os.link(tmp_name, fin_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EXDEV):
            raise
    else:
        os.unlink(tmp_name, dir_fd=dir_fd)
        return "link"
    if _renameat2_noreplace(dir_fd, tmp_name, fin_name):
        return "renameat2_noreplace"
    try:
        os.lstat(fin_name, dir_fd=dir_fd)
    except FileNotFoundError:
        pass
    else:
        raise FileExistsError(f"Refusing to overwrite existing shard {fin_name}")
    os.replace(tmp_name, fin_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    return "replace_fuse_128bit"


def _verify_output_dir_atomic(out_dir: Path) -> None:
    """Verify writable non-symlink output dir supporting hidden-tmp -> final publication."""
    if out_dir.is_symlink():
        raise RuntimeError(f"Output dir cannot be a symlink: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    out_fd = os.open(str(out_dir), dir_flags)
    nonce = secrets.token_hex(6)
    probe_tmp = f".probe_{RUN_ID}_{nonce}.tmp"
    probe_fin = f".probe_{RUN_ID}_{nonce}.ok"
    try:
        fd = os.open(probe_tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600, dir_fd=out_fd)
        try:
            fh = os.fdopen(fd, "wb")
        except Exception:
            os.close(fd)
            raise
        with fh:
            fh.write(b"ok\n")
            fh.flush()
            os.fsync(fh.fileno())
        mode = _publish_temp_file_dirfd(out_fd, probe_tmp, probe_fin)
        rfd = os.open(probe_fin, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=out_fd)
        try:
            rfh = os.fdopen(rfd, "rb")
        except Exception:
            os.close(rfd)
            raise
        with rfh:
            if rfh.read() != b"ok\n":
                raise RuntimeError(f"Output dir round-trip mismatch under {out_dir}")
        log(f"Verified output dir {out_dir} (publish_mode={mode})")
    finally:
        for nm in (probe_tmp, probe_fin):
            try:
                os.unlink(nm, dir_fd=out_fd)
            except OSError:
                pass
        os.close(out_fd)


def _extract_validated_identity(item: dict[str, Any], rid: str) -> dict[str, Any]:
    """Fail-closed validation & extraction of durable exclusion identity fields (no whitespace padding on digests)."""
    extra: dict[str, Any] = {}
    if "orig_id" in item:
        val = item["orig_id"]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Malformed orig_id on row {rid!r}: {val!r}")
        extra["orig_id"] = val.strip()
    for sha_key in ("raw_prompt_sha256", "prompt_sha256"):
        if sha_key in item:
            val = item[sha_key]
            if not isinstance(val, str) or not HEX64_RE.fullmatch(val.lower()):
                raise ValueError(f"Malformed {sha_key} on row {rid!r}: {val!r}")
            extra[sha_key] = val.lower()
    if "source_keys" in item:
        skeys = item["source_keys"]
        if (
            not isinstance(skeys, list)
            or not skeys
            or not all(isinstance(s, str) and s.strip() for s in skeys)
        ):
            raise ValueError(f"Malformed source_keys on row {rid!r}: {skeys!r}")
        extra["source_keys"] = [s.strip() for s in skeys]
    return extra


def _paths_overlap(a: Path, b: Path) -> bool:
    ra, rb = a.resolve(strict=False), b.resolve(strict=False)
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def _load_verified_queue(queue_path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    norm_exp = expected_sha256.lower()
    if not HEX64_RE.fullmatch(norm_exp):
        raise RuntimeError(f"Missing or malformed required INKLING_QUEUE_SHA256: {expected_sha256!r}")
    raw = queue_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != norm_exp:
        raise RuntimeError(f"Queue SHA-256 mismatch for {queue_path}: expected {norm_exp}, got {actual}")
    rows: list[dict[str, Any]] = []
    for lineno, ln in enumerate(raw.decode("utf-8").splitlines(), start=1):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        if not isinstance(obj, dict) or not str(obj.get("id") or "").strip():
            raise RuntimeError(f"Invalid queue row at {queue_path}:{lineno}")
        rid = str(obj["id"]).strip()
        if not isinstance(obj.get("prompt"), str) or not obj["prompt"].strip():
            raise RuntimeError(f"Missing prompt at {queue_path}:{lineno}")
        _extract_validated_identity(obj, rid)
        rows.append(obj)
    log(f"Verified queue {queue_path} (rows={len(rows)}, sha256={actual[:16]}...)")
    return rows


def _is_valid_int_id_list(val: Any) -> bool:
    return isinstance(val, list) and len(val) > 0 and all(type(x) is int and x >= 0 for x in val)


def _scan_done_ids(out_dir: Path, *, queue_path: Path | None = None) -> set[str]:
    """Scan ONLY validated non-symlink published trace shards under `out_dir/gpu*/r*.jsonl` via dir_fd."""
    if queue_path is not None and _paths_overlap(queue_path, out_dir):
        raise RuntimeError(f"Queue path {queue_path} overlaps output directory {out_dir}")
    done: set[str] = set()
    if not out_dir.exists() and not out_dir.is_symlink():
        return done
    if out_dir.is_symlink() or not out_dir.is_dir():
        raise RuntimeError(f"Invalid output dir (symlink or non-dir): {out_dir}")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    out_fd = os.open(str(out_dir), dir_flags)
    try:
        for child_name in sorted(os.listdir(out_fd)):
            cst = os.lstat(child_name, dir_fd=out_fd)
            if stat.S_ISLNK(cst.st_mode):
                raise RuntimeError(f"Refusing symlink entry inside output dir {out_dir}: {child_name}")
            if child_name.startswith("."):
                continue
            if not stat.S_ISDIR(cst.st_mode) or not re.fullmatch(r"gpu\d+", child_name):
                raise RuntimeError(f"Unexpected entry inside output dir {out_dir}: {child_name}")
            gdir_fd = os.open(child_name, dir_flags, dir_fd=out_fd)
            try:
                for sname in sorted(os.listdir(gdir_fd)):
                    sst = os.lstat(sname, dir_fd=gdir_fd)
                    if stat.S_ISLNK(sst.st_mode):
                        raise RuntimeError(f"Refusing symlink entry inside {out_dir}/{child_name}: {sname}")
                    if sname.startswith("."):
                        continue
                    if not stat.S_ISREG(sst.st_mode) or not re.fullmatch(r"r[A-Za-z0-9_]+\.jsonl", sname):
                        raise RuntimeError(f"Unexpected non-shard entry inside {out_dir}/{child_name}: {sname}")
                    fd = os.open(sname, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=gdir_fd)
                    try:
                        fh = os.fdopen(fd, "r", encoding="utf-8")
                    except Exception:
                        os.close(fd)
                        raise
                    sp = out_dir / child_name / sname
                    with fh:
                        for lineno, ln in enumerate(fh, start=1):
                            if not ln.strip():
                                continue
                            rec = json.loads(ln)
                            if not isinstance(rec, dict):
                                raise RuntimeError(f"Non-object trace record at {sp}:{lineno}")
                            rid = str(rec.get("id") or "").strip()
                            if (
                                not rid
                                or rec.get("api_backend") != "hf_jobs_vllm_nvfp4"
                                or rec.get("finish_reason") not in ("stop", "length")
                                or not _is_valid_int_id_list(rec.get("prompt_token_ids"))
                                or not _is_valid_int_id_list(rec.get("token_ids"))
                            ):
                                raise RuntimeError(f"Invalid trace record during resume scan at {sp}:{lineno}")
                            done.add(rid)
            finally:
                os.close(gdir_fd)
    finally:
        os.close(out_fd)
    return done


def _write_shard_atomic_excl(out_dir: Path, gpu_name: str, run_id: str, sidx: int, payload: bytes) -> Path:
    """Write complete shard to hidden .tmp (O_EXCL|O_NOFOLLOW) then atomically publish to unique 128-bit-nonce .jsonl."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    out_fd = os.open(str(out_dir), dir_flags)
    try:
        try:
            os.mkdir(gpu_name, 0o700, dir_fd=out_fd)
        except FileExistsError:
            pass
        gdir_fd = os.open(gpu_name, dir_flags, dir_fd=out_fd)
    finally:
        os.close(out_fd)
    try:
        nonce = secrets.token_hex(16)  # 128-bit cryptographic nonce
        tmp_name = f".{run_id}_{sidx:06d}_{nonce}.jsonl.tmp"
        fin_name = f"{run_id}_{sidx:06d}_{nonce}.jsonl"
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=gdir_fd,
        )
        try:
            fh = os.fdopen(fd, "wb")
        except Exception:
            os.close(fd)
            raise
        try:
            with fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            _publish_temp_file_dirfd(gdir_fd, tmp_name, fin_name)
        except Exception:
            try:
                os.unlink(tmp_name, dir_fd=gdir_fd)
            except OSError:
                pass
            raise
        return out_dir / gpu_name / fin_name
    finally:
        os.close(gdir_fd)


async def run_generate_mode(
    servers: list[tuple[int, int, subprocess.Popen, Path]],
    shutdown_event: asyncio.Event,
    job_t_start: float,
) -> tuple[int, dict[str, Any]]:
    import aiohttp

    q_path = Path(QUEUE_PATH)
    out_dir = Path(OUT_DIR)
    if _paths_overlap(q_path, out_dir):
        raise RuntimeError(f"Queue path {q_path} overlaps output directory {out_dir}")
    _verify_output_dir_atomic(out_dir)
    all_rows = _load_verified_queue(q_path, QUEUE_SHA256)
    done_ids = _scan_done_ids(out_dir, queue_path=q_path)

    seen_pending: set[str] = set()
    pending: list[dict[str, Any]] = []
    for row in all_rows:
        rid = str(row["id"]).strip()
        if rid in done_ids or rid in seen_pending:
            continue
        seen_pending.add(rid)
        pending.append(row)
        if MAX_ROWS > 0 and len(pending) >= MAX_ROWS:
            break

    log(f"Generate plan: total_queue={len(all_rows)}, already_done={len(done_ids)}, pending={len(pending)}")
    if not pending:
        if check_all_servers_alive(servers) is not None:
            return 1, {"completed": 0, "already_done": len(done_ids), "pending": 0, "server_died": True}
        return 0, {"completed": 0, "already_done": len(done_ids), "pending": 0}

    ports = [s[1] for s in servers]
    num_gpus = len(ports)
    connector = aiohttp.TCPConnector(
        limit=STREAMS_PER_GPU * num_gpus + 128,
        limit_per_host=STREAMS_PER_GPU + 64,
        force_close=False,
        keepalive_timeout=300,
    )
    # ZERO sock_read timeout — uncapped reasoning runs as long as the model needs!
    timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_connect=60)

    work_q: asyncio.Queue[tuple[int, dict[str, Any]]] = asyncio.Queue()
    for idx, row in enumerate(pending):
        work_q.put_nowait((idx, row))

    state: dict[str, Any] = {
        "completed": 0,
        "finish_stop": 0,
        "finish_length": 0,
        "errors": 0,
        "in_tokens": 0,
        "out_tokens": 0,
        "shards_published": 0,
        "watchdog_aborted": False,
        "server_died": False,
        "interrupted": False,
        "time_limit_reached": False,
    }
    buf_by_gpu: dict[int, list[str]] = {g: [] for g in range(num_gpus)}
    shard_idx_by_gpu: dict[int, int] = {g: 0 for g in range(num_gpus)}
    flush_tasks: set[asyncio.Task] = set()
    flush_errors: list[BaseException] = []

    def _on_flush_done(t: asyncio.Task) -> None:
        flush_tasks.discard(t)
        if not t.cancelled():
            exc = t.exception()
            if exc is not None:
                flush_errors.append(exc)
                log(f"FATAL: async shard flush failed: {exc!r}")
                shutdown_event.set()

    def _schedule_gpu_flush(gpu_idx: int) -> None:
        lines = buf_by_gpu[gpu_idx]
        if not lines:
            return
        # Detach synchronously BEFORE yielding so concurrent workers never touch a closing buffer
        buf_by_gpu[gpu_idx] = []
        sidx = shard_idx_by_gpu[gpu_idx]
        shard_idx_by_gpu[gpu_idx] += 1
        payload = "".join(lines).encode("utf-8")
        nrows = len(lines)
        snap_done = state["completed"]

        async def _do_write() -> None:
            fin_p = await asyncio.to_thread(_write_shard_atomic_excl, out_dir, f"gpu{gpu_idx}", RUN_ID, sidx, payload)
            state["shards_published"] += 1
            log(f"[shard] gpu{gpu_idx} published {fin_p.name} ({nrows} rows, total_done={snap_done}/{len(pending)})")

        t = asyncio.create_task(_do_write())
        flush_tasks.add(t)
        t.add_done_callback(_on_flush_done)

    def _flush_gpu_sync(gpu_idx: int) -> None:
        lines = buf_by_gpu[gpu_idx]
        if not lines:
            return
        buf_by_gpu[gpu_idx] = []
        sidx = shard_idx_by_gpu[gpu_idx]
        shard_idx_by_gpu[gpu_idx] += 1
        fin_p = _write_shard_atomic_excl(out_dir, f"gpu{gpu_idx}", RUN_ID, sidx, "".join(lines).encode("utf-8"))
        state["shards_published"] += 1
        log(f"[shard] gpu{gpu_idx} final-published {fin_p.name} ({len(lines)} rows, total_done={state['completed']}/{len(pending)})")

    t_start = time.monotonic()
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        async def monitor_loop() -> None:
            m_prev = await scrape_all_metrics(session, ports)
            t_prev = time.monotonic()
            low_streak = 0
            while not shutdown_event.is_set():
                for _ in range(30):
                    if shutdown_event.is_set():
                        return
                    if STOP_AFTER_S > 0 and (time.monotonic() - job_t_start) >= STOP_AFTER_S:
                        log(f"[timer] Reached container wall-clock budget ({STOP_AFTER_S:.0f}s from start) — flushing completed shards cleanly!")
                        state["time_limit_reached"] = True
                        shutdown_event.set()
                        return
                    await asyncio.sleep(1.0)
                dead = check_all_servers_alive(servers)
                if dead is not None:
                    log(f"FATAL: vLLM GPU{dead[0]} exited with rc={dead[1]}!")
                    state["server_died"] = True
                    shutdown_event.set()
                    return
                m_now = await scrape_all_metrics(session, ports)
                t_now = time.monotonic()
                if not m_now["ok"] or not m_prev["ok"]:
                    low_streak = 0
                    if m_now["ok"]:
                        m_prev, t_prev = m_now, t_now
                    log("[live] metrics scrape incomplete — skipping delta sample & resetting watchdog streak")
                    continue
                dt_i = max(1e-6, t_now - t_prev)
                gen_s = (m_now["gen_tok"] - m_prev["gen_tok"]) / dt_i
                gen_per_gpu = gen_s / num_gpus
                usd_1m = (HOURLY_USD / (gen_s * 3600.0)) * 1e6 if gen_s > 0 else float("inf")
                log(
                    f"[live] done={state['completed']}/{len(pending)} stop={state['finish_stop']} "
                    f"len={state['finish_length']} err={state['errors']} | "
                    f"GEN={gen_s:.1f} tok/s ({gen_per_gpu:.1f}/GPU) est=${usd_1m:.4f}/M | "
                    f"run={m_now['running']:.0f} wait={m_now['waiting']:.0f} "
                    f"kv_max={m_now['kv_max_pct']:.1f}% preempt={m_now['preempt']:.0f} | {query_gpu_telemetry()}"
                )
                sat_thresh = min(128, max(32, STREAMS_PER_GPU // 2)) * num_gpus
                if MIN_STEADY_TOK_S > 0 and m_now["running"] >= sat_thresh:
                    if gen_per_gpu < MIN_STEADY_TOK_S:
                        low_streak += 1
                        log(f"[watchdog] low steady throughput {gen_per_gpu:.1f} < {MIN_STEADY_TOK_S}/GPU (streak={low_streak}/6)")
                        if low_streak >= 6:
                            log("[watchdog] ABORTING EARLY to prevent wasting GPU-hours on slow config!")
                            state["watchdog_aborted"] = True
                            shutdown_event.set()
                            return
                    else:
                        low_streak = 0
                else:
                    low_streak = 0
                m_prev, t_prev = m_now, t_now

        async def worker(gpu_idx: int, port: int) -> None:
            url = f"http://127.0.0.1:{port}/v1/chat/completions"
            while not shutdown_event.is_set():
                try:
                    idx, item = work_q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                rid = str(item["id"]).strip()
                ident_fields = _extract_validated_identity(item, rid)
                effort = str(item.get("reasoning_effort") or DEFAULT_EFFORT).strip() or DEFAULT_EFFORT
                messages: list[dict[str, str]] = []
                sys_p = item.get("system_prompt")
                if isinstance(sys_p, str) and sys_p.strip():
                    messages.append({"role": "system", "content": sys_p})
                messages.append({"role": "user", "content": item["prompt"]})

                # STRICTLY UNCAPPED: `max_tokens` omitted!
                body = {
                    "model": "inkling-2-mini",
                    "messages": messages,
                    "return_token_ids": True,
                    "reasoning_effort": effort,
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "seed": BASE_SEED + idx,
                }
                req_t0 = time.monotonic()
                data = None
                last_err = None
                for attempt in range(4):
                    if shutdown_event.is_set():
                        return
                    try:
                        async with session.post(url, json=body) as resp:
                            raw = await resp.text()
                            if resp.status == 400:
                                last_err = f"HTTP 400: {raw[:240]}"
                                break
                            if resp.status != 200:
                                last_err = f"HTTP {resp.status}: {raw[:240]}"
                                await asyncio.sleep(min(2.0 * (attempt + 1), 10.0))
                                continue
                            data = json.loads(raw)
                            break
                    except asyncio.CancelledError:
                        return
                    except Exception as exc:
                        last_err = repr(exc)
                        await asyncio.sleep(min(2.0 * (attempt + 1), 10.0))

                if data is None:
                    if not shutdown_event.is_set():
                        state["errors"] += 1
                        log(f"[err] gpu{gpu_idx} id={rid} err={last_err}")
                    continue

                choice = (data.get("choices") or [{}])[0]
                p_ids = data.get("prompt_token_ids") or []
                a_ids = choice.get("token_ids") or []
                usage = data.get("usage") or {}
                fr = choice.get("finish_reason")
                if (
                    not _is_valid_int_id_list(p_ids)
                    or not _is_valid_int_id_list(a_ids)
                    or len(p_ids) != usage.get("prompt_tokens")
                    or len(a_ids) != usage.get("completion_tokens")
                    or fr not in ("stop", "length")
                ):
                    state["errors"] += 1
                    log(
                        f"[err] gpu{gpu_idx} id={rid} bad_ids_or_fr fr={fr!r} "
                        f"lens=({len(p_ids)},{len(a_ids)}) usage={usage}"
                    )
                    continue

                msg = choice.get("message") or {}
                has_reasoning = bool(str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip())
                rec: dict[str, Any] = {
                    "id": rid,
                    "model": MODEL_ID,
                    "model_revision": MODEL_REV,
                    "api_backend": "hf_jobs_vllm_nvfp4",
                    "source": str(item.get("source") or "hf_jobs_varied"),
                    "domain": str(item.get("domain") or ""),
                    "task": str(item.get("task") or ""),
                    "kind": str(item.get("kind") or "generated"),
                    "context_band": str(item.get("context_band") or "short_med"),
                    "reasoning_effort": effort,
                    "finish_reason": fr,
                    "has_reasoning": has_reasoning,
                    "strip_system_in_pack": bool(item.get("strip_system_in_pack", False)),
                    "prompt_token_ids": p_ids,
                    "token_ids": a_ids,
                    "request_seconds": round(time.monotonic() - req_t0, 2),
                    "at": time.time(),
                    **ident_fields,
                }

                buf_by_gpu[gpu_idx].append(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                state["completed"] += 1
                state["in_tokens"] += len(p_ids)
                state["out_tokens"] += len(a_ids)
                if fr == "stop":
                    state["finish_stop"] += 1
                else:
                    state["finish_length"] += 1
                if len(buf_by_gpu[gpu_idx]) >= SHARD_ROWS:
                    _schedule_gpu_flush(gpu_idx)

        mon_task = asyncio.create_task(monitor_loop())
        workers = [
            asyncio.create_task(worker(gpu_idx, port))
            for gpu_idx, port, _proc, _lp in servers
            for _ in range(STREAMS_PER_GPU)
        ]
        all_workers = asyncio.gather(*workers, return_exceptions=True)
        shut_waiter = asyncio.create_task(shutdown_event.wait())
        try:
            done_set, _ = await asyncio.wait({all_workers, shut_waiter}, return_when=asyncio.FIRST_COMPLETED)
            if shut_waiter in done_set:
                if not state["server_died"] and not state["watchdog_aborted"] and not state["time_limit_reached"]:
                    state["interrupted"] = True
                log("Shutdown triggered — immediately cancelling in-flight workers and flushing buffered shards...")
                for w in workers:
                    w.cancel()
                results_w = await all_workers
                for res in results_w:
                    if isinstance(res, Exception) and not isinstance(res, asyncio.CancelledError):
                        raise res
            else:
                shut_waiter.cancel()
                await asyncio.gather(shut_waiter, return_exceptions=True)
                # Surface any unexpected worker exception fail-closed
                for res in all_workers.result():
                    if isinstance(res, Exception) and not isinstance(res, asyncio.CancelledError):
                        raise res
        finally:
            shutdown_event.set()
            mon_task.cancel()
            await asyncio.gather(mon_task, return_exceptions=True)
            if flush_tasks:
                await asyncio.gather(*list(flush_tasks), return_exceptions=True)
            for g in range(num_gpus):
                try:
                    _flush_gpu_sync(g)
                except Exception as exc:
                    flush_errors.append(exc)
                    log(f"FATAL: final shard flush failed on gpu{g}: {exc!r}")
            if flush_errors:
                raise flush_errors[0]

    if check_all_servers_alive(servers) is not None:
        state["server_died"] = True

    dt = max(1e-6, time.monotonic() - t_start)
    out_tok_s = state["out_tokens"] / dt
    summary = {
        **state,
        "pending_requested": len(pending),
        "already_done": len(done_ids),
        "wall_s": round(dt, 1),
        "completed_out_tok_s": round(out_tok_s, 1),
        "completed_out_tok_s_per_gpu": round(out_tok_s / num_gpus, 1),
        "est_usd_per_1m_out": round((HOURLY_USD / (out_tok_s * 3600.0)) * 1e6, 4) if out_tok_s > 0 else None,
        "run_id": RUN_ID,
    }
    if state["server_died"]:
        rc = 1
    elif state["watchdog_aborted"]:
        rc = 3
    elif state["interrupted"]:
        rc = 143
    elif state["time_limit_reached"]:
        rc = 0 if (state["errors"] == 0 and state["completed"] > 0) else 2
    elif state["errors"] > 0 or state["completed"] < len(pending):
        rc = 2
    else:
        rc = 0
    return rc, summary


def main() -> int:
    t_start = time.monotonic()
    gpus = query_gpus()
    log(f"Detected {len(gpus)} GPU(s): {json.dumps(gpus)}")
    if len(gpus) != EXPECTED_GPUS:
        raise RuntimeError(f"Expected {EXPECTED_GPUS} GPUs for flavor, detected {len(gpus)}")

    try:
        df_out = subprocess.check_output(["df", "-h", "/", "/tmp", "/dev/shm"], text=True, stderr=subprocess.STDOUT).strip()
        log("DISK/SHM:\n" + df_out)
    except Exception as exc:
        log(f"DISK/SHM probe skipped: {exc!r}")

    cc = gpus[0]["cc"]
    if cc.startswith("12."):
        patch_sm120_kernels(enable_mtp=ENABLE_MTP, patch_dspark=PATCH_DSPARK_SM120)
    else:
        log(f"GPU compute_cap={cc} (non-SM120) — skipping SM120 kernel patches")

    # Pre-download model weights ONCE before launching N per-GPU servers so N workers never race on HF cache!
    if len(gpus) > 1:
        log(f"Pre-downloading {MODEL_ID}@{MODEL_REV} once before launching {len(gpus)} GPU servers...")
        from huggingface_hub import snapshot_download
        t_dl = time.monotonic()
        snapshot_download(MODEL_ID, revision=MODEL_REV)
        log(f"Model cached in {time.monotonic() - t_dl:.1f}s")

    servers: list[tuple[int, int, subprocess.Popen, Path]] = []
    log_handles = []
    pgids: list[int] = []
    boot_signal = [0]

    def cleanup_all() -> None:
        for pgid in pgids:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for _g, _p, proc, _lp in servers:
            try:
                proc.wait(timeout=15)
            except Exception:
                pass
        for pgid in pgids:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for fh in log_handles:
            try:
                fh.close()
            except Exception:
                pass

    def _on_boot_signal(signum: int, _frame: Any) -> None:
        boot_signal[0] = signum
        log(f"Received signal {signum} during startup — aborting cleanly...")
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_boot_signal)
    signal.signal(signal.SIGINT, _on_boot_signal)

    try:
        # Pre-validate generate paths/queue BEFORE launching vLLM so bad config fails in 1s, not 4 minutes!
        if MODE == "generate":
            q_p, o_p = Path(QUEUE_PATH), Path(OUT_DIR)
            if _paths_overlap(q_p, o_p):
                raise RuntimeError(f"Queue path {q_p} overlaps output directory {o_p}")
            _verify_output_dir_atomic(o_p)
            _load_verified_queue(q_p, QUEUE_SHA256)
            _scan_done_ids(o_p, queue_path=q_p)
        for g in range(len(gpus)):
            port = 8000 + g
            lp = Path(f"/tmp/vllm_gpu{g}.log")
            fh = lp.open("w", encoding="utf-8")
            log_handles.append(fh)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            cmd = [
                "vllm", "serve", MODEL_ID,
                "--revision", MODEL_REV,
                "--served-model-name", "inkling-2-mini",
                "--reasoning-parser", "inkling",
                "--language-model-only",
                "--tensor-parallel-size", "1",
                "--disable-custom-all-reduce",
                "--enable-prefix-caching",
                "--kv-cache-dtype", "fp8_e4m3",
                "--max-model-len", str(MAX_LEN),
                "--max-num-seqs", str(MAX_NUM_SEQS),
                "--max-num-batched-tokens", str(MAX_BATCHED_TOKENS),
                "--gpu-memory-utilization", str(GPU_UTIL),
                "--host", "127.0.0.1",
                "--port", str(port),
            ]
            if ENABLE_MTP:
                cmd += [
                    "--speculative-config",
                    '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}',
                ]
            # Mask SIGTERM/SIGINT across Popen + pgid registration so no child can escape cleanup_all()!
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT})
            try:
                proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                pgids.append(proc.pid)
                servers.append((g, port, proc, lp))
            finally:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT})
            log(f"Launched vLLM GPU{g} pid={proc.pid} port={port} (MTP={ENABLE_MTP}, max_seqs={MAX_NUM_SEQS})")

        ready = [False] * len(servers)
        for tick in range(240):
            for idx, (g, port, proc, lp) in enumerate(servers):
                if ready[idx]:
                    continue
                if proc.poll() is not None:
                    log_handles[idx].flush()
                    log(f"vLLM GPU{g} exited early with rc={proc.returncode}!")
                    dump_vllm_startup_diag(lp, g, full_tail=True)
                    return 1
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                        if r.status == 200:
                            ready[idx] = True
                            log(f"vLLM GPU{g} READY in {time.monotonic() - t_start:.1f}s!")
                except Exception:
                    pass
            if all(ready):
                break
            if tick > 0 and tick % 15 == 0:
                log(f"Waiting for vLLM readiness ({sum(ready)}/{len(servers)} ready, {tick * 3}s elapsed)...")
            time.sleep(3)

        if not all(ready):
            log("Timed out waiting for vLLM readiness!")
            for g, _port, _proc, lp in servers:
                dump_vllm_startup_diag(lp, g, full_tail=True)
            return 1

        # ALWAYS print startup diagnostics for GPU0 (and any warnings/errors on others)
        for idx, (g, _port, _proc, lp) in enumerate(servers):
            log_handles[idx].flush()
            if g == 0:
                dump_vllm_startup_diag(lp, g, full_tail=False)

        async def _dispatch() -> tuple[int, dict[str, Any]]:
            shutdown_ev = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, shutdown_ev.set)
            if MODE == "bench":
                return await run_bench_mode(servers, shutdown_ev)
            if MODE == "generate":
                return await run_generate_mode(servers, shutdown_ev, t_start)
            raise ValueError(f"Unknown MODE={MODE!r}")

        rc, payload = asyncio.run(_dispatch())
        total_s = time.monotonic() - t_start
        summary = {
            "mode": MODE,
            "gpus": gpus,
            "enable_mtp": ENABLE_MTP,
            "max_model_len": MAX_LEN,
            "max_num_seqs": MAX_NUM_SEQS,
            "max_num_batched_tokens": MAX_BATCHED_TOKENS,
            "boot_plus_run_s": round(total_s, 1),
            "billed_job_est_usd": round((total_s / 3600.0) * HOURLY_USD, 4),
            "result": payload,
        }
        print("=== HF_JOBS_SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        if rc != 0:
            for idx, (g, _port, _proc, lp) in enumerate(servers):
                log_handles[idx].flush()
                dump_vllm_startup_diag(lp, g, full_tail=True)
        return rc
    finally:
        cleanup_all()


if __name__ == "__main__":
    raise SystemExit(main())
''').lstrip()


def _load_hf_token(secrets_file: Path | None = DEFAULT_SECRETS_FILE) -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if secrets_file is None:
        raise RuntimeError("HuggingFace token not set in env HF_TOKEN and no --secrets-file / SECRETS_FILE provided")
    fd = os.open(str(secrets_file), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        raw = os.fdopen(fd, "r", encoding="utf-8", errors="ignore").read()
    except Exception:
        os.close(fd)
        raise
    lines = [ln.strip() for ln in raw.splitlines()]
    for i, ln in enumerate(lines):
        m = re.match(r"^huggingface\s*:\s*(.*)$", ln, re.I)
        if m:
            val = m.group(1).strip()
            if val:
                return val
            if i + 1 < len(lines) and lines[i + 1] and ":" not in lines[i + 1]:
                return lines[i + 1]
    raise RuntimeError(f"Could not find HuggingFace token in env HF_TOKEN or {secrets_file}")


def _parse_timeout_seconds(spec: str) -> int:
    m = TIMEOUT_RE.fullmatch(spec.strip())
    if not m:
        raise ValueError(f"Invalid timeout format {spec!r}; expected e.g. '15m', '2h', '900s'")
    val = int(m.group(1))
    unit = m.group(2)
    mult = {"s": 1, "m": 60, "h": 3600}[unit]
    secs = val * mult
    if secs < 300 or secs > 6 * 3600:
        raise ValueError(f"Timeout {spec!r} ({secs}s) outside safe range [300s, 6h]")
    return secs


def _validate_relpath(rel: str, name: str) -> str:
    clean = rel.strip().lstrip("/")
    if not clean or ".." in Path(clean).parts or not SAFE_RELPATH_RE.fullmatch(clean):
        raise ValueError(f"Unsafe {name}: {rel!r}")
    return clean


def _sha256_file(path: Path) -> str:
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        with os.fdopen(fd, "rb") as fh:
            h = hashlib.sha256()
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
            return h.hexdigest()
    except Exception:
        os.close(fd)
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--action",
        choices=("bench", "generate", "upload-queue", "download-shards"),
        required=True,
        help="bench: high-batch Prometheus sweep; generate: multi-GPU bucket trace harvest; upload/download bucket sync",
    )
    ap.add_argument("--secrets-file", type=Path, default=DEFAULT_SECRETS_FILE)
    ap.add_argument("--flavor", choices=sorted(FLAVOR_SPECS.keys()), default="rtx-pro-6000")
    ap.add_argument("--timeout", default="20m", help="HF Job hard ceiling (e.g. 20m, 2h)")
    ap.add_argument(
        "--max-cost-usd",
        type=float,
        default=1.50,
        help="Hard worst-case ceiling = (timeout_h * hourly_usd); refuses submission if exceeded",
    )
    ap.add_argument("--max-len", type=int, default=65536)
    ap.add_argument("--max-num-seqs", type=int, default=512)
    ap.add_argument("--max-batched-tokens", type=int, default=16384)
    ap.add_argument("--gpu-util", type=float, default=0.95)
    ap.add_argument("--enable-mtp", action="store_true", help="Enable DSpark 7-token speculative decoding")
    ap.add_argument("--no-patch-dspark-sm120", action="store_true", help="Disable SM120 Triton RMSNorm fallback for DSpark")

    # Bench args
    ap.add_argument("--bench-batches", default="128,256,384,512", help="Comma-separated per-GPU batch sizes to sweep")
    ap.add_argument("--bench-warmup-s", type=float, default=25.0)
    ap.add_argument("--bench-window-s", type=float, default=60.0)
    ap.add_argument("--bench-effort", choices=("low", "medium", "high"), default="high")

    # Bucket / Generate args
    ap.add_argument("--bucket-id", default="", help="Private HF Storage Bucket id, e.g. JohnVaught/synkling-traces")
    ap.add_argument("--local-queue", type=Path, default=None, help="Local queue JSONL (for upload-queue or SHA derivation)")
    ap.add_argument("--bucket-queue-path", default="", help="Relative path inside bucket, e.g. queues/varied_4800.jsonl")
    ap.add_argument("--queue-sha256", default="", help="Expected SHA-256 of queue JSONL (fail-closed in container)")
    ap.add_argument("--bucket-out-dir", default="", help="Relative output dir inside bucket, e.g. runs/varied_4800_v1")
    ap.add_argument("--local-out-dir", type=Path, default=None, help="Local destination dir for --action download-shards")
    ap.add_argument("--streams-per-gpu", type=int, default=384)
    ap.add_argument("--shard-rows", type=int, default=64)
    ap.add_argument("--default-effort", choices=("low", "medium", "high"), default="high")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--stop-after-s", type=float, default=0.0, help="Soft wall-clock stop inside job (0=run to completion; exits 0 cleanly before HF timeout)")
    ap.add_argument("--min-steady-tok-s", type=float, default=2500.0, help="Early-abort threshold per GPU when saturated (0=off)")
    ap.add_argument("--dry-run", action="store_true", help="Validate auth, cost ceiling, and payload without billable launch")
    args = ap.parse_args()

    tok = _load_hf_token(args.secrets_file)
    api = HfApi(token=tok)
    who = api.whoami()
    hf_user = str(who.get("name") or "")

    # ------------------------------------------------------------------
    # Bucket utility actions (upload-queue / download-shards)
    # ------------------------------------------------------------------
    if args.action == "upload-queue":
        if not BUCKET_ID_RE.fullmatch(args.bucket_id):
            raise ValueError(f"Invalid --bucket-id: {args.bucket_id!r}")
        if args.local_queue is None or not args.local_queue.is_file():
            raise FileNotFoundError(f"Missing --local-queue: {args.local_queue}")
        rel_q = _validate_relpath(args.bucket_queue_path, "--bucket-queue-path")
        sha = _sha256_file(args.local_queue)
        if args.dry_run:
            sys.stdout.write(json.dumps({
                "mode": "dry-run-upload-queue",
                "hf_user": hf_user,
                "bucket_id": args.bucket_id,
                "local_queue": str(args.local_queue),
                "bucket_queue_path": rel_q,
                "queue_sha256": sha,
            }, indent=2) + "\n")
            return 0
        api.create_bucket(bucket_id=args.bucket_id, private=True, exist_ok=True)
        api.batch_bucket_files(bucket_id=args.bucket_id, add=[(args.local_queue, rel_q)])
        sys.stdout.write(json.dumps({
            "mode": "uploaded-queue",
            "bucket_id": args.bucket_id,
            "bucket_queue_path": rel_q,
            "queue_sha256": sha,
            "size_bytes": args.local_queue.stat().st_size,
        }, indent=2) + "\n")
        return 0

    if args.action == "download-shards":
        if not BUCKET_ID_RE.fullmatch(args.bucket_id):
            raise ValueError(f"Invalid --bucket-id: {args.bucket_id!r}")
        rel_out = _validate_relpath(args.bucket_out_dir, "--bucket-out-dir")
        if args.local_out_dir is None:
            raise ValueError("--local-out-dir is required for --action download-shards")
        tree = list(api.list_bucket_tree(bucket_id=args.bucket_id, prefix=rel_out, recursive=True))
        files = [
            f for f in tree
            if getattr(f, "type", "") == "file" and f.path.endswith(".jsonl") and not Path(f.path).name.startswith(".")
        ]
        if args.dry_run:
            sys.stdout.write(json.dumps({
                "mode": "dry-run-download-shards",
                "bucket_id": args.bucket_id,
                "prefix": rel_out,
                "shard_count": len(files),
                "total_bytes": sum(int(getattr(f, "size", 0) or 0) for f in files),
            }, indent=2) + "\n")
            return 0
        # Fail-closed destination confinement: stage inside a private 0o700 tempdir under base_resolved,
        # then install via O_NOFOLLOW directory walk + os.replace (rejects root target & symlink TOCTOU).
        base_out = args.local_out_dir
        cur = Path("/") if base_out.is_absolute() else Path.cwd()
        for part in base_out.parts:
            if part == "/":
                continue
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f"Refusing symlink path in --local-out-dir: {cur}")
        base_out.mkdir(parents=True, exist_ok=True)
        base_resolved = base_out.resolve(strict=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=f".dl_{os.getpid()}_{secrets.token_hex(4)}_", dir=base_resolved))
        os.chmod(stage_dir, 0o700)
        try:
            stage_pairs: list[tuple[Any, Path]] = []
            install_plan: list[tuple[Path, Path]] = []
            for f in files:
                safe_f = _validate_relpath(str(f.path), "bucket file path")
                rel_sub = Path(safe_f).relative_to(rel_out)
                if not rel_sub.parts or ".." in rel_sub.parts or rel_sub.is_absolute():
                    raise ValueError(f"Unsafe bucket relative path: {f.path!r}")
                dst = base_resolved / rel_sub
                dst_resolved = dst.resolve(strict=False)
                if dst_resolved == base_resolved or not dst_resolved.is_relative_to(base_resolved):
                    raise ValueError(f"Download path escapes --local-out-dir: {dst_resolved}")
                st_dst = stage_dir / rel_sub
                st_dst.parent.mkdir(parents=True, exist_ok=True)
                stage_pairs.append((f, st_dst))
                install_plan.append((st_dst, rel_sub))
            if stage_pairs:
                api.download_bucket_files(bucket_id=args.bucket_id, files=stage_pairs)
            dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
            for st_src, rel_sub in install_plan:
                parent_fd = os.open(str(base_resolved), dir_flags)
                try:
                    for comp in rel_sub.parts[:-1]:
                        with contextlib.suppress(FileExistsError):
                            os.mkdir(comp, 0o700, dir_fd=parent_fd)
                        next_fd = os.open(comp, dir_flags, dir_fd=parent_fd)
                        os.close(parent_fd)
                        parent_fd = next_fd
                    leaf = rel_sub.parts[-1]
                    try:
                        st = os.lstat(leaf, dir_fd=parent_fd)
                        if stat.S_ISLNK(st.st_mode) or stat.S_ISDIR(st.st_mode):
                            raise ValueError(f"Refusing symlink/dir destination leaf: {rel_sub}")
                    except FileNotFoundError:
                        pass
                    os.replace(str(st_src), leaf, dst_dir_fd=parent_fd)
                finally:
                    os.close(parent_fd)
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
        sys.stdout.write(json.dumps({
            "mode": "downloaded-shards",
            "bucket_id": args.bucket_id,
            "prefix": rel_out,
            "shard_count": len(stage_pairs),
            "local_out_dir": str(args.local_out_dir),
        }, indent=2) + "\n")
        return 0

    # ------------------------------------------------------------------
    # Billable HF Jobs actions (`bench` / `generate`)
    # ------------------------------------------------------------------
    if not who.get("canPay"):
        raise RuntimeError(f"HF account {hf_user!r} has canPay={who.get('canPay')!r}")
    if not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0.0:
        raise ValueError(f"--max-cost-usd must be finite > 0, got {args.max_cost_usd!r}")

    num_gpus, hourly_usd = FLAVOR_SPECS[args.flavor]
    timeout_s = _parse_timeout_seconds(args.timeout)
    worst_case_usd = (timeout_s / 3600.0) * hourly_usd
    if worst_case_usd > args.max_cost_usd:
        raise ValueError(
            f"Worst-case cost ${worst_case_usd:.4f} ({args.flavor} @ ${hourly_usd:.2f}/hr x {args.timeout}) "
            f"exceeds --max-cost-usd=${args.max_cost_usd:.4f}!"
        )
    if not (8192 <= args.max_len <= 262144):
        raise ValueError(f"--max-len out of safe range: {args.max_len}")
    if not (32 <= args.max_num_seqs <= 1024):
        raise ValueError(f"--max-num-seqs out of safe range: {args.max_num_seqs}")
    if not (2048 <= args.max_batched_tokens <= 65536):
        raise ValueError(f"--max-batched-tokens out of safe range: {args.max_batched_tokens}")
    if not (0.5 <= args.gpu_util <= 0.98):
        raise ValueError(f"--gpu-util out of safe range: {args.gpu_util}")

    env: dict[str, str] = {
        "INKLING_MODEL_ID": PINNED_MODEL_ID,
        "INKLING_MODEL_REV": PINNED_MODEL_REV,
        "INKLING_MODE": args.action,
        "INKLING_EXPECTED_GPUS": str(num_gpus),
        "INKLING_HOURLY_USD": str(hourly_usd),
        "INKLING_MAX_LEN": str(args.max_len),
        "INKLING_MAX_NUM_SEQS": str(args.max_num_seqs),
        "INKLING_MAX_BATCHED_TOKENS": str(args.max_batched_tokens),
        "INKLING_GPU_UTIL": str(args.gpu_util),
        "INKLING_ENABLE_MTP": "1" if args.enable_mtp else "0",
        "INKLING_PATCH_DSPARK_SM120": "0" if args.no_patch_dspark_sm120 else "1",
        "INKLING_TEMPERATURE": str(args.temperature),
        "INKLING_TOP_P": str(args.top_p),
        "INKLING_SEED": str(args.seed),
    }
    volumes: list[Volume] | None = None

    if args.action == "bench":
        batches = [int(x.strip()) for x in args.bench_batches.split(",") if x.strip()]
        if not batches or any(b < 1 or b > args.max_num_seqs for b in batches):
            raise ValueError(f"Invalid --bench-batches={args.bench_batches!r} for max_num_seqs={args.max_num_seqs}")
        if not (5.0 <= args.bench_warmup_s <= 120.0) or not (15.0 <= args.bench_window_s <= 300.0):
            raise ValueError("Bench warmup/window outside safe bounds")
        env["INKLING_BENCH_BATCHES"] = ",".join(str(b) for b in batches)
        env["INKLING_BENCH_WARMUP_S"] = str(args.bench_warmup_s)
        env["INKLING_BENCH_WINDOW_S"] = str(args.bench_window_s)
        env["INKLING_BENCH_EFFORT"] = args.bench_effort
    else:
        if not BUCKET_ID_RE.fullmatch(args.bucket_id):
            raise ValueError(f"Invalid --bucket-id: {args.bucket_id!r}")
        rel_q = _validate_relpath(args.bucket_queue_path, "--bucket-queue-path")
        rel_out = _validate_relpath(args.bucket_out_dir, "--bucket-out-dir")
        pq, po = Path("/outputs") / rel_q, Path("/outputs") / rel_out
        if pq == po or pq.is_relative_to(po) or po.is_relative_to(pq):
            raise ValueError(f"--bucket-queue-path {rel_q!r} overlaps --bucket-out-dir {rel_out!r}")
        q_sha = args.queue_sha256.lower()
        if not q_sha and args.local_queue is not None and args.local_queue.is_file():
            q_sha = _sha256_file(args.local_queue)
        if not HEX64_RE.fullmatch(q_sha):
            raise ValueError("--queue-sha256 (exact 64-hex, no whitespace) or readable --local-queue is required for generate")
        if not (16 <= args.streams_per_gpu <= args.max_num_seqs):
            raise ValueError(f"--streams-per-gpu={args.streams_per_gpu} must be in [16, {args.max_num_seqs}]")
        if not (1 <= args.shard_rows <= 512):
            raise ValueError(f"--shard-rows out of range: {args.shard_rows}")
        if not math.isfinite(args.stop_after_s) or args.stop_after_s < 0.0:
            raise ValueError(f"--stop-after-s must be finite >= 0, got {args.stop_after_s!r}")
        if args.stop_after_s > 0.0 and args.stop_after_s > timeout_s - 300:
            raise ValueError(f"--stop-after-s={args.stop_after_s} must leave at least 300s margin below --timeout ({timeout_s}s)")
        env["INKLING_QUEUE_PATH"] = f"/outputs/{rel_q}"
        env["INKLING_QUEUE_SHA256"] = q_sha
        env["INKLING_OUT_DIR"] = f"/outputs/{rel_out}"
        env["INKLING_STREAMS_PER_GPU"] = str(args.streams_per_gpu)
        env["INKLING_SHARD_ROWS"] = str(args.shard_rows)
        env["INKLING_DEFAULT_EFFORT"] = args.default_effort
        env["INKLING_MAX_ROWS"] = str(args.max_rows)
        env["INKLING_STOP_AFTER_S"] = str(args.stop_after_s)
        env["INKLING_MIN_STEADY_TOK_S"] = str(args.min_steady_tok_s)
        volumes = [Volume(type="bucket", source=args.bucket_id, mount_path="/outputs", read_only=False)]

    if args.dry_run:
        info = {
            "mode": f"dry-run-{args.action}",
            "hf_user": hf_user,
            "billing_mode": who.get("billingMode"),
            "can_pay": who.get("canPay"),
            "flavor": args.flavor,
            "num_gpus": num_gpus,
            "hourly_usd": hourly_usd,
            "timeout": args.timeout,
            "worst_case_cost_usd": round(worst_case_usd, 4),
            "max_cost_usd_cap": args.max_cost_usd,
            "image": PINNED_VLLM_IMAGE,
            "model": f"{PINNED_MODEL_ID}@{PINNED_MODEL_REV}",
            "volumes": [v.to_dict() for v in volumes] if volumes else [],
            "env": env,
        }
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
        return 0

    # Zero HF_TOKEN passed into remote container: model is public/ungated and bucket volume is mounted by HF Jobs!
    job = run_job(
        image=PINNED_VLLM_IMAGE,
        command=["python3", "-u", "-c", REMOTE_WORKER_SCRIPT],
        flavor=args.flavor,
        timeout=args.timeout,
        env=env,
        volumes=volumes,
        token=tok,
    )
    out = {
        "mode": f"submitted-{args.action}",
        "job_id": job.id,
        "url": job.url,
        "flavor": args.flavor,
        "num_gpus": num_gpus,
        "hourly_usd": hourly_usd,
        "timeout": args.timeout,
        "worst_case_cost_usd": round(worst_case_usd, 4),
        "image": PINNED_VLLM_IMAGE,
        "model": f"{PINNED_MODEL_ID}@{PINNED_MODEL_REV}",
    }
    sys.stdout.write(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

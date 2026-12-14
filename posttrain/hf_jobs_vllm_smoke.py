#!/usr/bin/env python3
"""10-minute 1x RTX PRO 6000 (96 GB Blackwell, $2.75/hr) HF Jobs vLLM smoke benchmark
for `thinkingmachines/Inkling-2-Mini` (NVFP4 + FP8 KV + DSpark MTP 7-token speculative decoding).

Verifies:
  1. HF Jobs bills cleanly off the account's prepaid compute wallet (hard 20m timeout ceiling < $0.92).
  2. Official pinned Blackwell vLLM image boots `Inkling-2-Mini` natively on SM120 with
     the `MAX_CTAS` Triton JIT patch and returns exact native `prompt_token_ids` + `token_ids`.
  3. Exact batched uncapped (`max_tokens` omitted, `finish_reason == "stop"`) throughput (`out_tok_s`),
     MTP acceptance rate, KV cache pressure, and true `$/1M output tokens` before scaling to x4/x8.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
from pathlib import Path

from huggingface_hub import HfApi, run_job

os.umask(0o077)

DEFAULT_SECRETS_FILE: Path | None = (
    Path(os.environ["SECRETS_FILE"]) if os.environ.get("SECRETS_FILE") else None
)
PINNED_VLLM_IMAGE = (
    "vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
)
PINNED_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
PINNED_MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
FLAVOR = "rtx-pro-6000"
HOURLY_USD = 2.75

# Remote container script: patches SM120 MAX_CTAS if needed, starts vLLM with DSpark MTP + FP8 KV,
# runs 32 uncapped concurrent clean public prompts, reports exact tok/s & $/1M, and exits cleanly.
REMOTE_BENCH_SCRIPT = textwrap.dedent(r'''
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL_ID = os.environ["INKLING_MODEL_ID"]
MODEL_REV = os.environ["INKLING_MODEL_REV"]
MAX_LEN = int(os.environ.get("INKLING_MAX_LEN", "65536"))
ENABLE_MTP = os.environ.get("INKLING_ENABLE_MTP", "1") == "1"
CONCURRENCY = int(os.environ.get("INKLING_CONCURRENCY", "32"))
HOURLY_USD = float(os.environ.get("INKLING_HOURLY_USD", "2.75"))

PROMPTS = [
    "Prove that if p > 3 is prime, then p^2 - 1 is divisible by 24, and generalize to the exact power of 2 and 3 dividing p^2 - 1.",
    "Write a Python 3 implementation of Dinic's maximum flow algorithm with scaling and analyze its worst-case complexity on unit-capacity networks.",
    "Explain why Serializable Snapshot Isolation (SSI) detects dangerous rw-antidependency cycles instead of locking ranges, and give a concrete false-positive abort example.",
    "Prove Cheeger's inequality relating the edge expansion of a finite d-regular graph to the second smallest eigenvalue of its normalized Laplacian.",
    "Analyze the rhetorical shift in Thucydides' Melian Dialogue from Athenian power realism to the irony of the subsequent Sicilian Expedition.",
    "Design a wait-free single-producer single-consumer ring buffer in C11 using acquire/release atomics and prove linearizability.",
    "Derive the Euler-Lagrange equations for a double pendulum in generalized coordinates and discuss the onset of chaotic trajectories.",
    "Write an optimal Python 3 solution for finding the longest palindromic subsequence and reconstructing one valid witness in O(n^2) time.",
    "Compare TLS 1.3 handshake key derivation via HKDF-Extract/Expand-Label against TLS 1.2, focusing on forward secrecy and 0-RTT replay constraints.",
    "Prove that x^5 - 6x + 3 over Q has Galois group S_5 and is therefore not solvable by radicals.",
    "Derive online-softmax FlashAttention forward rescaling recurrences for tiled Q, K, V blocks and explain why numerical stability holds in BF16.",
    "Examine Ivan Karamazov's Grand Inquisitor chapter as an internal dialectic between freedom, security, and Christ's silence.",
    "Write a Python 3 suffix automaton supporting online distinct-substring counting and longest common substring queries in linear time.",
    "Explain the molecular mechanisms of beta-lactam antibiotic resistance across ESBLs, carbapenemases, PBP remodeling, and porin loss.",
    "Prove that every finite division ring is a field (Wedderburn's little theorem) using cyclotomic polynomials and the class equation.",
    "Walk through Linux epoll edge-triggered mode pitfalls when draining non-blocking sockets and show a bug-free C event loop skeleton.",
    "Derive Simpson's paradox algebraically with a 2x2x2 contingency table and explain confounding versus collider bias via Pearl's backdoor criterion.",
    "Write a clean Python 3 implementation of Tarjan's strongly connected components and 2-SAT solver with full proof of correctness.",
    "Compare Raft and Multi-Paxos on leader election, Figure-8 prior-term commitment safety, and linearizable ReadIndex reads.",
    "Analyze John Stuart Mill's four arguments for freedom of opinion in On Liberty and test the strongest objection to his dead-dogma claim.",
    "Derive the KKT optimality conditions for continuous convex rate-distortion bit allocation under a sum-rate constraint and box bounds.",
    "Write a Python 3 heavy-light decomposition supporting path-sum queries and subtree updates on a rooted tree of 2e5 nodes.",
    "Explain how RPKI Route Origin Validation and ASPA protect BGP-4 against prefix hijacks versus route leaks, and where gaps remain.",
    "Derive the partition function and heat capacity of a 1D Ising chain in zero field using the transfer-matrix method.",
    "Contrast Adam Smith's Book I analysis of division of labor and market extent with his Book V concerns about worker monotony.",
    "Write a Python 3 Aho-Corasick automaton with failure links and output links for multi-pattern streaming search.",
    "Explain the memory-safety bugs prevented by checked integer arithmetic in a length-prefixed C99 binary frame parser, and write one.",
    "Prove that the harmonic series diverges and derive the Euler-Mascheroni constant asymptotic expansion up to O(1/n^2).",
    "Analyze Herman Melville's escalation from natural-history taxonomy to epistemological dread in Chapter 42 of Moby-Dick.",
    "Write a Python 3 implementation of Persistent Segment Tree for answering offline k-th order statistics on subarray ranges.",
    "Compare paired block bootstrap, studentized bootstrap-t, and BCa confidence intervals for serially correlated document-level KL scores.",
    "Explain how TCP CUBIC congestion window growth behaves on high-BDP links compared to Reno and BBR, including TCP-friendliness regions.",
]


def log(msg: str) -> None:
    print(f"[hf-smoke {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def patch_max_ctas_sm120() -> None:
    """Validate BOTH SM120 Triton ops files before writing either; fail closed on unexpected layout."""
    ops_candidates = list(Path("/usr/local/lib").glob("python*/dist-packages/vllm/models/inkling2/nvidia/ops"))
    if not ops_candidates:
        raise RuntimeError("inkling2 nvidia/ops dir not found under /usr/local/lib")
    ops_dir = ops_candidates[0]
    p_sm120 = ops_dir / "moe_sm120.py"
    p_moe = ops_dir / "moe.py"
    if not p_sm120.is_file() or not p_moe.is_file():
        raise RuntimeError(f"Missing SM120 ops files under {ops_dir}")

    txt = p_sm120.read_text(encoding="utf-8")
    n_sm120 = txt.count("MAX_CTAS: tl.constexpr,")
    if n_sm120 == 2:
        new_sm120: str | None = txt.replace("MAX_CTAS: tl.constexpr,", "MAX_CTAS,")
    elif n_sm120 == 0 and txt.count("MAX_CTAS,") >= 2:
        new_sm120 = None
    else:
        raise RuntimeError(f"Unexpected MAX_CTAS layout in {p_sm120}: constexpr_count={n_sm120}")

    m = p_moe.read_text(encoding="utf-8")
    repls = [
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
    if (
        "MAX_CTAS: tl.constexpr" not in m
        and all(m.count(new) == 1 and old not in m for old, new in repls)
    ):
        new_moe: str | None = None
    else:
        bad = [(i, m.count(old)) for i, (old, _) in enumerate(repls) if m.count(old) != 1]
        if bad:
            raise RuntimeError(f"Unexpected layout in {p_moe}: expected count==1 for all hunks, got {bad}")
        new_moe = m
        for old, new in repls:
            new_moe = new_moe.replace(old, new, 1)
        if "MAX_CTAS: tl.constexpr" in new_moe or not all(new_moe.count(new) == 1 for _, new in repls):
            raise RuntimeError(f"Post-patch verification failed for {p_moe}")

    # Only write AFTER both files passed validation completely
    if new_sm120 is not None:
        p_sm120.write_text(new_sm120, encoding="utf-8")
        log(f"Patched {p_sm120}")
    if new_moe is not None:
        p_moe.write_text(new_moe, encoding="utf-8")
        log(f"Patched {p_moe}")
    if new_sm120 is None and new_moe is None:
        log("SM120 MAX_CTAS patch already applied")


def parse_metric(text: str, name: str) -> float:
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith(name + "{") or line.startswith(name + " "):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    return float(parts[1])
                except ValueError:
                    pass
    return float("nan")


def scrape_metrics() -> dict[str, float]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=5) as r:
            txt = r.read().decode("utf-8", errors="ignore")
    except Exception:
        return {}
    return {
        "kv_pct": parse_metric(txt, "vllm:kv_cache_usage_perc"),
        "mtp_accept": parse_metric(txt, "vllm:spec_decode_num_accepted_tokens_total"),
        "mtp_draft": parse_metric(txt, "vllm:spec_decode_num_draft_tokens_total"),
    }


async def run_bench() -> dict:
    import aiohttp

    connector = aiohttp.TCPConnector(limit=CONCURRENCY + 16, force_close=False)
    timeout = aiohttp.ClientTimeout(total=None, connect=30, sock_read=600)
    results = []
    t0 = time.monotonic()

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as sess:
        sem = asyncio.Semaphore(CONCURRENCY)

        async def one(idx: int, prompt: str) -> None:
            # STRICTLY UNCAPPED: `max_tokens` is omitted so the model finishes naturally (`stop`).
            payload = {
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": prompt}],
                "return_token_ids": True,
                "reasoning_effort": "high",
                "temperature": 0.7,
                "top_p": 0.95,
                "seed": 20261202 + idx,
            }
            async with sem:
                req_t0 = time.monotonic()
                try:
                    async with sess.post("http://127.0.0.1:8000/v1/chat/completions", json=payload) as resp:
                        raw = await resp.text()
                        if resp.status != 200:
                            results.append({"ok": False, "idx": idx, "err": f"HTTP {resp.status}: {raw[:200]}"})
                            return
                        data = json.loads(raw)
                except Exception as exc:
                    results.append({"ok": False, "idx": idx, "err": repr(exc)})
                    return
                choice = (data.get("choices") or [{}])[0]
                p_ids = data.get("prompt_token_ids") or []
                a_ids = choice.get("token_ids") or []
                usage = data.get("usage") or {}
                results.append({
                    "ok": True,
                    "idx": idx,
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": int(usage.get("prompt_tokens") or len(p_ids)),
                    "completion_tokens": int(usage.get("completion_tokens") or len(a_ids)),
                    "has_native_ids": bool(p_ids and a_ids),
                    "id_len_match": (len(p_ids) == usage.get("prompt_tokens") and len(a_ids) == usage.get("completion_tokens")),
                    "elapsed_s": round(time.monotonic() - req_t0, 2),
                })

        await asyncio.gather(*(one(i, p) for i, p in enumerate(PROMPTS)))

    dt = max(1e-6, time.monotonic() - t0)
    ok_rows = [r for r in results if r["ok"]]
    err_rows = [r for r in results if not r["ok"]]
    in_tok = sum(r["prompt_tokens"] for r in ok_rows)
    out_tok = sum(r["completion_tokens"] for r in ok_rows)
    out_tok_s = out_tok / dt
    tot_tok_s = (in_tok + out_tok) / dt
    usd_per_1m_out = (HOURLY_USD / (out_tok_s * 3600.0)) * 1e6 if out_tok_s > 0 else float("inf")
    m = scrape_metrics()
    mtp_rate = None
    if m.get("mtp_draft", 0) > 0:
        mtp_rate = round(m["mtp_accept"] / m["mtp_draft"], 3)
    return {
        "prompts_total": len(PROMPTS),
        "ok": len(ok_rows),
        "errors": len(err_rows),
        "sample_errors": [r["err"] for r in err_rows[:3]],
        "finish_stop": sum(1 for r in ok_rows if r["finish_reason"] == "stop"),
        "finish_length": sum(1 for r in ok_rows if r["finish_reason"] == "length"),
        "native_ids_exact": sum(1 for r in ok_rows if r["has_native_ids"] and r["id_len_match"]),
        "in_tokens": in_tok,
        "out_tokens": out_tok,
        "mean_out_tokens": round(out_tok / max(1, len(ok_rows)), 1),
        "bench_wall_s": round(dt, 2),
        "out_tok_s": round(out_tok_s, 1),
        "tot_tok_s": round(tot_tok_s, 1),
        "est_usd_per_1m_out": round(usd_per_1m_out, 4),
        "est_100m_out_usd": round(usd_per_1m_out * 100.0, 2),
        "est_100m_out_hours_1gpu": round(100e6 / max(out_tok_s * 3600.0, 1.0), 2),
        "est_100m_out_hours_8gpu": round(100e6 / max(out_tok_s * 3600.0 * 8.0, 1.0), 2),
        "mtp_accept_rate": mtp_rate,
    }


def main() -> int:
    t_start = time.monotonic()
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()
    log(f"GPU: {gpu_info}")
    try:
        df_out = subprocess.check_output(["df", "-h", "/", "/tmp", "/dev/shm"], text=True, stderr=subprocess.STDOUT).strip()
        log("DISK/SHM:\n" + df_out)
    except Exception as exc:
        log(f"DISK/SHM probe skipped: {exc!r}")
    patch_max_ctas_sm120()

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
        "--max-num-seqs", "256",
        "--max-num-batched-tokens", "16384",
        "--gpu-memory-utilization", "0.95",
        "--host", "127.0.0.1",
        "--port", "8000",
    ]
    if ENABLE_MTP:
        cmd += [
            "--speculative-config",
            '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}',
        ]
    log("Launching vLLM server...")
    vllm_log = open("/tmp/vllm_smoke.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=vllm_log, stderr=subprocess.STDOUT, start_new_session=True)
    # Retain process group ID immediately at launch (start_new_session sets pgid == proc.pid)
    vllm_pgid = proc.pid

    def cleanup_vllm() -> None:
        try:
            os.killpg(vllm_pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=15)
        except Exception:
            pass
        try:
            os.killpg(vllm_pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def _on_signal(signum: int, _frame) -> None:
        log(f"Received signal {signum}; terminating vLLM process group {vllm_pgid}")
        cleanup_vllm()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    def dump_vllm_log() -> None:
        txt = Path("/tmp/vllm_smoke.log").read_text(encoding="utf-8", errors="ignore")
        lines = txt.splitlines()
        log(f"vLLM log total lines={len(lines)}, bytes={len(txt)}")
        err_hits = [
            f"L{idx}: {ln}"
            for idx, ln in enumerate(lines, start=1)
            if any(k in ln for k in ("ERROR", "Traceback", "Exception", "Error:", "EngineCore", "CUDA", "OOM", "Killed"))
        ]
        if err_hits:
            print("=== VLLM ERROR/ENGINECORE LINES ===", flush=True)
            print("\n".join(err_hits[-80:]), flush=True)
        print("=== VLLM LOG TAIL (last 180 lines) ===", flush=True)
        print("\n".join(lines[-180:]), flush=True)

    try:
        ready = False
        for i in range(180):
            if proc.poll() is not None:
                vllm_log.flush()
                log(f"vLLM exited early with rc={proc.returncode}!")
                dump_vllm_log()
                return 1
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                    if r.status == 200:
                        ready = True
                        log(f"vLLM READY in {time.monotonic() - t_start:.1f}s!")
                        break
            except Exception:
                pass
            if i > 0 and i % 15 == 0:
                log(f"Still loading vLLM ({i * 3}s elapsed)...")
            time.sleep(3)
        if not ready:
            log("Timed out waiting for vLLM readiness!")
            dump_vllm_log()
            return 1

        summary = asyncio.run(run_bench())
        total_s = time.monotonic() - t_start
        summary["gpu"] = gpu_info
        summary["boot_plus_bench_s"] = round(total_s, 1)
        summary["billed_job_est_usd"] = round((total_s / 3600.0) * HOURLY_USD, 4)
        summary["billed_total_usd_per_1m_out"] = (
            round((summary["billed_job_est_usd"] / max(summary["out_tokens"], 1)) * 1e6, 4)
            if summary["out_tokens"] > 0
            else float("inf")
        )
        summary["enable_mtp"] = ENABLE_MTP
        summary["max_model_len"] = MAX_LEN
        summary["concurrency"] = CONCURRENCY
        print("=== HF_JOBS_SMOKE_SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        all_ok = (
            summary["errors"] == 0
            and summary["finish_stop"] == len(PROMPTS)
            and summary["finish_length"] == 0
            and summary["native_ids_exact"] == len(PROMPTS)
        )
        return 0 if all_ok else 2
    finally:
        cleanup_vllm()
        vllm_log.close()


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--secrets-file", type=Path, default=DEFAULT_SECRETS_FILE)
    ap.add_argument("--max-len", type=int, default=65536)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--disable-mtp", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Validate auth & config without submitting a billable job")
    args = ap.parse_args()

    # Hard-pinned smoke flavor & timeout ceiling: 20m on rtx-pro-6000 @ $2.75/hr <= $0.9167 max!
    pinned_flavor = FLAVOR
    pinned_timeout = "20m"
    hourly = HOURLY_USD

    if args.max_len < 8192 or args.max_len > 262144:
        raise ValueError(f"--max-len out of safe range: {args.max_len}")
    if args.concurrency < 1 or args.concurrency > 128:
        raise ValueError(f"--concurrency out of safe range: {args.concurrency}")

    tok = _load_hf_token(args.secrets_file)
    api = HfApi(token=tok)
    who = api.whoami()
    if not who.get("canPay"):
        raise RuntimeError(f"HF account {who.get('name')!r} has canPay={who.get('canPay')!r}")

    env = {
        "INKLING_MODEL_ID": PINNED_MODEL_ID,
        "INKLING_MODEL_REV": PINNED_MODEL_REV,
        "INKLING_MAX_LEN": str(args.max_len),
        "INKLING_ENABLE_MTP": "0" if args.disable_mtp else "1",
        "INKLING_CONCURRENCY": str(args.concurrency),
        "INKLING_HOURLY_USD": str(hourly),
    }

    if args.dry_run:
        info = {
            "mode": "dry-run",
            "hf_user": who.get("name"),
            "billing_mode": who.get("billingMode"),
            "can_pay": who.get("canPay"),
            "flavor": pinned_flavor,
            "hourly_usd": hourly,
            "timeout": pinned_timeout,
            "max_cost_usd": round((20.0 / 60.0) * hourly, 4),
            "image": PINNED_VLLM_IMAGE,
            "model": f"{PINNED_MODEL_ID}@{PINNED_MODEL_REV}",
            "env": env,
        }
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
        return 0

    # Note: `thinkingmachines/Inkling-2-Mini` is public/ungated, so NO HF_TOKEN is passed into the container!
    job = run_job(
        image=PINNED_VLLM_IMAGE,
        command=["python3", "-u", "-c", REMOTE_BENCH_SCRIPT],
        flavor=pinned_flavor,
        timeout=pinned_timeout,
        env=env,
        token=tok,
    )
    out = {
        "mode": "submitted",
        "job_id": job.id,
        "url": job.url,
        "flavor": pinned_flavor,
        "timeout": pinned_timeout,
        "hourly_usd": hourly,
        "max_cost_usd": round((20.0 / 60.0) * hourly, 4),
        "image": PINNED_VLLM_IMAGE,
        "model": f"{PINNED_MODEL_ID}@{PINNED_MODEL_REV}",
    }
    sys.stdout.write(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

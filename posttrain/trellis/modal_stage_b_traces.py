#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Stage B: Native `thinkingmachines/Inkling-2-Mini` vLLM trace generator on Modal 1x H100.

Runs the official Thinking Machines `vllm/vllm-openai` image (with native `--reasoning-parser inkling`
and `dspark` MTP speculative decoding) against `/vol/models/Inkling-2-Mini` on persistent Modal Volume
`synhalo-public-v945` (shared directly with Stage C `modal_refit_public_v945.py` so weights download once).
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

MODEL_REPO = "thinkingmachines/Inkling-2-Mini"
MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
VLLM_IMAGE_REF = "vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"

app = modal.App("synhalo-public-v3-stage-b-traces")
vol = modal.Volume.from_name("synhalo-public-v945", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(VLLM_IMAGE_REF)
    .entrypoint([])
    .run_commands(
        "ln -sf \"$(command -v python3)\" /usr/local/bin/python && "
        "python -c 'import aiohttp, huggingface_hub, vllm; print(\"vllm ok:\", vllm.__version__)'"
    )
)


def _normalize_effort(val) -> str:
    """Map numeric Inkling reasoning_effort to exact canonical OpenAI-compatible string matching chat_template.jinja."""
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("low", "medium", "high"):
            return s
        try:
            val = float(s)
        except ValueError:
            return "high"
    try:
        f = float(val)
    except Exception:
        return "high"
    if f >= 0.8:
        return "high"    # chat_template.jinja maps "high" -> 0.9
    if f >= 0.45:
        return "medium"  # chat_template.jinja maps "medium" -> 0.7
    return "low"         # chat_template.jinja maps "low" -> 0.2


async def _run_shard_client(
    *,
    queue_path: Path,
    out_dir: Path,
    base_url: str = "http://127.0.0.1:8000/v1",
    model: str = "inkling-2-mini",
    max_model_len: int = 32768,
    streams: int = 64,
    shard_rows: int = 64,
    seed: int = 20261126,
    retries: int = 4,
    timeout_s: int = 1200,
) -> dict:
    import aiohttp

    out_dir.mkdir(parents=True, exist_ok=True)
    skip: set[str] = set()
    existing_shards = sorted(out_dir.glob("[0-9]*.jsonl"))
    shard_idx = 0
    for sp in existing_shards:
        try:
            shard_idx = max(shard_idx, int(sp.stem) + 1)
        except ValueError:
            pass
        with sp.open("r", encoding="utf-8") as fh:
            for ln in fh:
                try:
                    skip.add(json.loads(ln)["id"])
                except Exception:
                    pass
    print(f"[Stage B] Resuming at shard {shard_idx:06d}, skipping {len(skip)} already-published IDs", flush=True)

    connector = aiohttp.TCPConnector(limit=streams + 32, limit_per_host=streams + 32, force_close=False, keepalive_timeout=120)
    timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_connect=60, sock_read=timeout_s)
    rows = [json.loads(ln) for ln in queue_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pending = [(idx, item) for idx, item in enumerate(rows) if item["id"] not in skip]
    print(f"[Stage B] Queue total={len(rows)}, pending={len(pending)}, streams={streams}", flush=True)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as client:
        async def post_with_retry(endpoint: str, body: dict):
            last_err = None
            for attempt in range(retries + 1):
                try:
                    async with client.post(endpoint, json=body) as r:
                        if r.status == 400:
                            return None, await r.text()
                        r.raise_for_status()
                        return await r.json(), None
                except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                    last_err = repr(e)
                    if attempt == retries:
                        return None, last_err
                    await asyncio.sleep(min(2.0 * (attempt + 1), 10.0))
            return None, last_err or "exhausted"

        # 1-row preflight smoke test BEFORE launching full concurrency so schema/effort errors fail fast!
        if pending:
            smoke_idx, smoke_item = pending[0]
            smoke_eff = _normalize_effort(smoke_item.get("reasoning_effort", 0.9))
            smoke_body = {
                "model": model,
                "messages": [{"role": "user", "content": smoke_item["prompt"]}],
                "return_token_ids": True,
                "max_tokens": min(128, int(smoke_item.get("max_output_tokens") or 3584)),
                "reasoning_effort": smoke_eff,
                "seed": seed + smoke_idx,
            }
            s_res, s_err = await post_with_retry(f"{base_url}/chat/completions", smoke_body)
            if s_res is None:
                raise RuntimeError(f"1-row preflight smoke FAILED: {s_err}")
            s_ch = s_res["choices"][0]
            if not s_res.get("prompt_token_ids") or not s_ch.get("token_ids"):
                raise RuntimeError(f"1-row preflight missing token_ids: keys={list(s_res.keys())} choice={list(s_ch.keys())}")
            print(
                f"[Stage B] 1-row smoke PASS: p_tok={len(s_res['prompt_token_ids'])}, "
                f"a_tok={len(s_ch['token_ids'])}, finish={s_ch.get('finish_reason')}, effort={smoke_eff}",
                flush=True,
            )

        rows_iter = iter(pending)
        completed = out_tokens = in_tokens = skipped_err = 0
        first_errors: list[str] = []
        shard = None
        shard_rows_written = 0
        start = time.monotonic()

        def publish() -> None:
            nonlocal shard, shard_idx, shard_rows_written
            if shard is None:
                return
            fh_to_close = shard
            shard = None
            shard_rows_written = 0
            shard_idx += 1
            p = Path(fh_to_close.name)
            fh_to_close.flush()
            fh_to_close.close()
            final_p = p.with_suffix("")
            p.rename(final_p)
            dt = max(1e-6, time.monotonic() - start)
            print(
                json.dumps(
                    {
                        "shard": final_p.stem,
                        "completed": completed,
                        "pending_total": len(pending),
                        "in_tokens": in_tokens,
                        "out_tokens": out_tokens,
                        "out_tok_s": round(out_tokens / dt, 1),
                        "tot_tok_s": round((in_tokens + out_tokens) / dt, 1),
                        "errors": skipped_err,
                        "elapsed_s": round(dt, 1),
                    }
                ),
                flush=True,
            )

        async def worker() -> None:
            nonlocal shard, shard_rows_written, completed, out_tokens, in_tokens, skipped_err
            for index, item in rows_iter:
                req_t0 = time.monotonic()
                effort = _normalize_effort(item.get("reasoning_effort", 0.9))
                messages = []
                if item.get("system_prompt"):
                    messages.append({"role": "system", "content": item["system_prompt"]})
                messages.append({"role": "user", "content": item["prompt"]})
                est_p = int(item.get("prompt_tokens") or (len(item["prompt"]) // 3 + 128))
                avail = max_model_len - est_p - 64
                if avail < 256:
                    skipped_err += 1
                    continue
                out_cap = min(avail, int(item.get("max_output_tokens") or 3584))
                body = {
                    "model": model,
                    "messages": messages,
                    "return_token_ids": True,
                    "max_tokens": out_cap,
                    "reasoning_effort": effort,
                    "seed": seed + index,
                }
                res, err = await post_with_retry(f"{base_url}/chat/completions", body)
                if res is None:
                    skipped_err += 1
                    if len(first_errors) < 5:
                        first_errors.append(f"{item['id']}: {err}")
                    continue
                choice = res["choices"][0]
                p_ids = res.get("prompt_token_ids")
                a_ids = choice.get("token_ids")
                usage = res.get("usage", {})
                if not p_ids or not a_ids or (len(p_ids), len(a_ids)) != (usage.get("prompt_tokens"), usage.get("completion_tokens")):
                    skipped_err += 1
                    if len(first_errors) < 5:
                        first_errors.append(f"{item['id']}: token_id/usage mismatch")
                    continue
                if choice.get("finish_reason") not in ("stop", "length"):
                    skipped_err += 1
                    continue

                if shard is None:
                    shard = (out_dir / f"{shard_idx:06d}.jsonl.partial").open("w", encoding="utf-8")

                rec = {
                    "id": item["id"],
                    "model": model,
                    "prompt_token_ids": p_ids,
                    "token_ids": a_ids,
                    "finish_reason": choice["finish_reason"],
                    "output_cap": out_cap,
                    "reasoning_effort": effort,
                    "domain": item.get("domain", "unknown"),
                    "source": item.get("source", "unknown"),
                    "task": item.get("task", "unknown"),
                    "context_band": item.get("context_band", "short_med"),
                    "kind": item.get("kind", "generated"),
                    "target_split": item.get("target_split", ""),
                    "at": time.time(),
                    "request_seconds": round(time.monotonic() - req_t0, 2),
                }
                shard.write(json.dumps(rec, separators=(",", ":")) + "\n")
                shard_rows_written += 1
                completed += 1
                in_tokens += len(p_ids)
                out_tokens += len(a_ids)
                if shard_rows_written >= shard_rows:
                    publish()

        try:
            async with asyncio.TaskGroup() as tg:
                for _ in range(streams):
                    tg.create_task(worker())
            publish()
        finally:
            if shard is not None:
                shard.close()

    dt = max(1e-6, time.monotonic() - start)
    summary = {
        "total_queue": len(rows),
        "previously_done": len(skip),
        "completed_this_run": completed,
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "out_tok_s": round(out_tokens / dt, 1),
        "tot_tok_s": round((in_tokens + out_tokens) / dt, 1),
        "errors": skipped_err,
        "first_errors": first_errors,
        "elapsed_s": round(dt, 1),
    }
    print("[Stage B] SUMMARY:", json.dumps(summary, indent=2), flush=True)
    if completed == 0 and len(pending) > 0:
        raise RuntimeError(f"Stage B completed 0/{len(pending)} rows! Errors: {first_errors}")
    return summary


@app.function(
    image=image,
    gpu="B200",
    timeout=3600,
    volumes={"/vol": vol},
)
def run_stage_b_on_h100(
    run_tag: str = "public_long1_v3_clean",
    streams: int = 128,
    max_model_len: int = 32768,
    enable_mtp: bool = True,
) -> dict:
    import urllib.request

    t0 = time.time()
    model_dir = Path("/vol/models/Inkling-2-Mini")
    queue_path = Path(f"/vol/data/{run_tag}_stage_a/public_trace_queue.jsonl")
    out_dir = Path(f"/vol/data/{run_tag}_native_traces")
    log_path = Path("/tmp/vllm_stage_b.log")

    if not queue_path.is_file():
        raise FileNotFoundError(f"Missing uploaded queue: {queue_path}")

    # Ensure pinned public Inkling-2-Mini is cached on shared `/vol/models/Inkling-2-Mini`!
    if not (model_dir / "config.json").is_file() or not (model_dir / "model-00001-of-00001.safetensors").is_file():
        from huggingface_hub import snapshot_download

        print(f"[Stage B] Downloading {MODEL_REPO}@{MODEL_REV} -> {model_dir} ...", flush=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=MODEL_REPO, revision=MODEL_REV, local_dir=str(model_dir))
        vol.commit()
    else:
        print(f"[Stage B] Reusing cached {MODEL_REPO} in {model_dir}", flush=True)

    vllm_cmd = [
        "vllm",
        "serve",
        str(model_dir),
        "--served-model-name",
        "inkling-2-mini",
        "--reasoning-parser",
        "inkling",
        "--language-model-only",
        "--tensor-parallel-size",
        "1",
        "--disable-custom-all-reduce",
        "--enable-prefix-caching",
        "--kv-cache-dtype",
        "auto",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(streams),
        "--max-num-batched-tokens",
        "32768",
        "--gpu-memory-utilization",
        "0.90",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]
    if enable_mtp:
        vllm_cmd += [
            "--speculative-config",
            '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}',
        ]

    print(f"[Stage B] Launching vLLM: {' '.join(vllm_cmd)}", flush=True)
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(vllm_cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        ready = False
        for i in range(180):
            if proc.poll() is not None:
                log_fh.flush()
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-220:])
                raise RuntimeError(f"vLLM exited early (rc={proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                    if r.status == 200:
                        ready = True
                        print(f"[Stage B] vLLM READY after {(i + 1) * 3}s!", flush=True)
                        break
            except Exception:
                pass
            time.sleep(3)
        if not ready:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
            raise RuntimeError(f"vLLM did not become ready within 540s:\n{tail}")

        res = asyncio.run(
            _run_shard_client(
                queue_path=queue_path,
                out_dir=out_dir,
                max_model_len=max_model_len,
                streams=streams,
            )
        )
        vol.commit()
        res["total_wall_s"] = round(time.time() - t0, 1)
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()


@app.local_entrypoint()
def main(
    queue_file: str = os.environ.get(
        "INKLING_STAGE_A_QUEUE", "public_data/public_long1_v3_clean_stage_a/public_trace_queue.jsonl"
    ),
    local_out_dir: str = os.environ.get(
        "INKLING_STAGE_B_OUT_DIR", "public_data/public_long1_v3_clean_native_traces"
    ),
    run_tag: str = "public_long1_v3_clean",
    streams: int = 64,
    max_model_len: int = 32768,
    enable_mtp: bool = True,
) -> None:
    qpath = Path(queue_file).resolve()
    if not qpath.is_file():
        raise SystemExit(f"Missing queue file: {qpath}")
    print(f"[Modal Stage B] Uploading {qpath} ({qpath.stat().st_size / 1e6:.1f} MB) -> vol://synhalo-public-v945/data/{run_tag}_stage_a/", flush=True)
    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(qpath), f"/data/{run_tag}_stage_a/public_trace_queue.jsonl")

    res = run_stage_b_on_h100.remote(run_tag=run_tag, streams=streams, max_model_len=max_model_len, enable_mtp=enable_mtp)
    print("\n=== STAGE B COMPLETE ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)

    # Download all generated native trace shards locally for `curate_public_v3.py --mode finalize`!
    out_local = Path(local_out_dir).resolve()
    out_local.mkdir(parents=True, exist_ok=True)
    print(f"[Modal Stage B] Downloading shards -> {out_local} ...", flush=True)
    for entry in vol.listdir(f"/data/{run_tag}_native_traces"):
        ep = entry.path
        if ep.endswith(".jsonl"):
            dst = out_local / Path(ep).name
            with dst.open("wb") as fh:
                for chunk in vol.read_file(ep):
                    fh.write(chunk)
    shards = sorted(out_local.glob("*.jsonl"))
    print(f"[Modal Stage B] Downloaded {len(shards)} trace shards to {out_local}", flush=True)

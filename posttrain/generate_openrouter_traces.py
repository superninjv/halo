#!/usr/bin/env python3
"""High-Concurrency Async OpenRouter Native `Inkling-2-Mini` Trace Generator (`64K` & `1M`).

Generates native `thinkingmachines/inkling-2-mini` reasoning traces (`include_reasoning=True`,
full `1,048,576` context) from JSONL prompt queues (`fresh_queue_64k.jsonl`, `fresh_queue_1m.jsonl`,
or custom BCD queues), re-tokenizing bit-exact via `Inkling-2-Mini`'s `chat_template.jinja` so
every output JSONL row drops directly into `heal.pack_shards` (`prompt_token_ids` + `token_ids`).

Safety & reliability invariants:
  - Loads the OpenRouter API key from `OPENROUTER_API_KEY` env var (or optional `--secrets-file` / `SECRETS_FILE`)
    and actively redacts the key, any `sk-or-...` token, and any `Bearer ...` header from ALL
    error strings, logs, and receipts.
  - Enforces a true cumulative dollar budget ceiling (`--max-budget-usd`) across BOTH prior spend
    (from `.jsonl` + `.errors.jsonl`) AND live session spend + conservative per-attempt in-flight
    reservations using exact pre-tokenized prompt lengths and worst-case OpenRouter endpoint pricing.
    Transient reservation pressure waits via `asyncio.Condition` instead of prematurely halting.
  - Repairs any torn trailing JSONL line before appending, deduplicates pending queue IDs, verifies
    exact `prompt_token_ids` prefix equality (fail-closed), and validates `strip_system_in_pack`
    compatibility with `heal.pack_shards.strip_first_system_block` before issuing any paid request.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp
from transformers import AutoTokenizer

POSTTRAIN_DIR = Path(__file__).resolve().parent
TRELLIS_DIR = POSTTRAIN_DIR / "trellis"
for _p in (str(POSTTRAIN_DIR), str(TRELLIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_public_heal_data import is_preachy_or_refusal_text  # noqa: E402
from heal.pack_shards import strip_first_system_block  # noqa: E402
from prose_slop_filter import score_prose_slop  # noqa: E402

os.umask(0o077)

DEFAULT_MODEL_DIR = Path(os.environ.get("INKLING_MODEL_DIR", str(Path.cwd() / "models" / "Inkling-2-Mini")))
DEFAULT_SECRETS_FILE: Path | None = (
    Path(os.environ["SECRETS_FILE"]) if os.environ.get("SECRETS_FILE") else None
)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_MODEL_ID = "thinkingmachines/inkling-2-mini"
HF_IONET_MODEL_ID = "thinkingmachines/Inkling-2-Mini:io-net"
HF_IONET_MAX_CONTEXT = 262144

# Upper-bound OpenRouter endpoint pricing across all Inkling-2-Mini providers (highest tier: $0.15/$0.60)
# used for fallback; NVFP4-only provider pricing is calibrated directly per allowed provider.
UPPER_BOUND_INPUT_USD_PER_M = 0.16
UPPER_BOUND_OUTPUT_USD_PER_M = 0.65
# Strictly NVFP4 endpoints ONLY (rejecting PrimeIntellect/DeepInfra fp4).
ALLOWED_NVFP4_PROVIDERS = frozenset({"Darkbloom", "Io Net"})
NVFP4_PROVIDER_UPPER_BOUND_USD_PER_M: dict[str, tuple[float, float]] = {
    "Darkbloom": (0.030, 0.120),  # live: $0.02625/M in, $0.105/M out
    "Io Net": (0.130, 0.500),  # live: $0.120/M in, $0.450/M out
}
DEFAULT_MAX_COMPLETION_TOKENS = 65536
HARD_MAX_WIRE_BODY_BYTES = 1_850_000
ALLOWED_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
_SECRET_TOKEN_RE = re.compile(
    r"(?:sk-or-[A-Za-z0-9_\-]{16,}|(?<![A-Za-z0-9_])hf_(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*[a-z])[A-Za-z0-9]{20,}\b|(?i:Bearer)\s+(?=[A-Za-z0-9._\-]*[0-9._\-])[A-Za-z0-9._\-]{16,})"
)


def redact_secrets(text: str, api_key: str = "") -> str:
    """Scrub exact API key and any bearer / sk-or-* / hf_* tokens from logs and error payloads."""
    s = str(text)
    if api_key:
        s = s.replace(api_key, "[REDACTED_KEY]")
    s = _SECRET_TOKEN_RE.sub("[REDACTED_SECRET]", s)
    return s


def _contains_secret(text: str, api_key: str = "") -> bool:
    if not text:
        return False
    if api_key and api_key in text:
        return True
    return bool(_SECRET_TOKEN_RE.search(text))


def load_openrouter_api_key(secrets_path: Path | None = DEFAULT_SECRETS_FILE) -> str:
    """Load OpenRouter API key from `OPENROUTER_API_KEY` or an explicit secrets file without ever exposing it in logs."""
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        return env_key
    if secrets_path is None or not secrets_path.is_file() or secrets_path.is_symlink():
        raise FileNotFoundError(
            f"OpenRouter API key not set in OPENROUTER_API_KEY and secrets file {secrets_path!r} not provided or missing"
        )
    lines = secrets_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^openrouter\s*[:=]\s*(.*)$", s, flags=re.I)
        if m:
            inline = m.group(1).strip()
            if inline.startswith("sk-or-"):
                return inline
            for nxt in lines[i + 1 : i + 4]:
                cand = nxt.strip()
                if not cand:
                    continue
                if cand.startswith("sk-or-"):
                    return cand
                break
    raise RuntimeError("Could not locate an OpenRouter API key (sk-or-...) in secrets file")


def load_hf_api_key(secrets_path: Path | None = DEFAULT_SECRETS_FILE) -> str:
    """Load Hugging Face router token from `HF_TOKEN` or an explicit secrets file without ever exposing it in logs."""
    for env_name in ("HF_TOKEN", "HUGGINGFACE_API_KEY"):
        env_key = os.environ.get(env_name, "").strip()
        if env_key:
            return env_key
    if secrets_path is None or not secrets_path.is_file() or secrets_path.is_symlink():
        raise FileNotFoundError(
            f"HF token not set in HF_TOKEN and secrets file {secrets_path!r} not provided or missing"
        )
    lines = secrets_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^(?:huggingface|hf)\s*[:=]?\s*(.*)$", s, flags=re.I)
        if m:
            inline = m.group(1).strip()
            if inline.startswith("hf_"):
                return inline
            for nxt in lines[i + 1 : i + 4]:
                cand = nxt.strip()
                if not cand:
                    continue
                if cand.startswith("hf_"):
                    return cand
                break
    raise RuntimeError("Could not locate a Hugging Face token (hf_...) in secrets file")


def repair_torn_jsonl_tail(path: Path) -> bool:
    """Repair a file that does not end in a newline: append `\\n` if the trailing line is valid JSON,
    otherwise truncate the torn partial fragment cleanly."""
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size == 0:
        return False
    with open(path, "rb+") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) == b"\n":
            return False
        pos = size
        last_nl = 0
        while pos > 0:
            chunk_sz = min(65536, pos)
            pos -= chunk_sz
            fh.seek(pos)
            buf = fh.read(chunk_sz)
            idx = buf.rfind(b"\n")
            if idx != -1:
                last_nl = pos + idx + 1
                break
        fh.seek(last_nl)
        tail_bytes = fh.read()
        is_valid_dict = False
        try:
            obj = json.loads(tail_bytes.decode("utf-8"))
            is_valid_dict = isinstance(obj, dict)
        except (UnicodeDecodeError, json.JSONDecodeError):
            is_valid_dict = False
        if is_valid_dict:
            # Outside parse try/except: I/O failure appending newline propagates instead of truncating valid data!
            fh.seek(0, os.SEEK_END)
            fh.write(b"\n")
            fh.flush()
            return True
        fh.truncate(last_nl)
        fh.flush()
    return True


def _extract_reasoning_text(msg: dict[str, Any]) -> str:
    for key in ("reasoning", "reasoning_content"):
        val = msg.get(key)
        if isinstance(val, str) and val.strip():
            return val
    details = msg.get("reasoning_details")
    if isinstance(details, list):
        parts: list[str] = []
        for item in details:
            if isinstance(item, dict):
                txt = item.get("text") or item.get("summary")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        if parts:
            return "\n".join(parts)
    return ""


def _extract_delta_reasoning_text(delta: dict[str, Any]) -> str:
    """Extract incremental reasoning text from ONE SSE delta chunk without double-counting overlapping fields."""
    for key in ("reasoning", "reasoning_content"):
        val = delta.get(key)
        if isinstance(val, str) and val:
            return val
    details = delta.get("reasoning_details")
    if isinstance(details, list):
        parts: list[str] = []
        for item in details:
            if isinstance(item, dict):
                txt = item.get("text") or item.get("summary")
                if isinstance(txt, str) and txt:
                    parts.append(txt)
        if parts:
            return "".join(parts)
    return ""


async def _read_sse_completion(
    resp: aiohttp.ClientResponse,
    requested_providers: frozenset[str],
) -> dict[str, Any]:
    """Consume an OpenRouter SSE stream into a standard chat-completion response dict.

    Aborts immediately if a non-requested provider appears in any chunk so the caller halts admissions.
    Uses `iter_chunked` (immune to aiohttp's 64 KB `readline` chunk limit).
    """
    buf = bytearray()
    provider = ""
    usage: dict[str, Any] | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = ""
    saw_error_finish_reason = False
    saw_done = False
    stream_err: Any = None
    mismatched_provider = ""

    def _process_line(raw_line: bytes) -> bool:
        """Process one SSE line; return True to stop reading stream immediately."""
        nonlocal provider, usage, finish_reason, saw_error_finish_reason, saw_done, stream_err, mismatched_provider
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":"):
            return False
        if not line.startswith("data:"):
            return False
        data_str = line[5:].strip()
        if not data_str:
            return False
        if data_str == "[DONE]":
            saw_done = True
            return True
        ev = json.loads(data_str)
        if not isinstance(ev, dict):
            return False
        if "provider" in ev:
            raw_prov = ev["provider"]
            if not isinstance(raw_prov, str) or not raw_prov.strip():
                mismatched_provider = f"malformed:{type(raw_prov).__name__}"
                provider = mismatched_provider
                if isinstance(ev.get("usage"), dict):
                    usage = ev["usage"]
                return True
            cand = "Io Net" if raw_prov.strip().lower() == "io-net" else raw_prov.strip()
            if cand not in requested_providers:
                mismatched_provider = cand
                provider = cand
                if isinstance(ev.get("usage"), dict):
                    usage = ev["usage"]
                return True
            provider = cand
        if isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
        if "error" in ev and ev["error"] is not None:
            if stream_err is None:
                stream_err = ev["error"]
            return False
        choices = ev.get("choices")
        if isinstance(choices, list) and choices:
            for idx_pos, ch in enumerate(choices):
                if not isinstance(ch, dict):
                    continue
                fr = ch.get("finish_reason")
                if isinstance(fr, str) and fr.strip():
                    fr_clean = fr.strip()
                    if fr_clean == "error":
                        saw_error_finish_reason = True
                    if idx_pos == 0:
                        finish_reason = fr_clean
                if idx_pos == 0:
                    delta = ch.get("delta")
                    if isinstance(delta, dict):
                        c_val = delta.get("content")
                        if isinstance(c_val, str) and c_val:
                            content_parts.append(c_val)
                        r_val = _extract_delta_reasoning_text(delta)
                        if r_val:
                            reasoning_parts.append(r_val)
        return False

    async for chunk in resp.content.iter_chunked(65536):
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl == -1:
                break
            raw_line = bytes(buf[:nl])
            del buf[: nl + 1]
            if _process_line(raw_line):
                buf.clear()
                break
        if mismatched_provider or saw_done:
            break

    if buf and not (mismatched_provider or saw_done):
        _process_line(bytes(buf))

    out: dict[str, Any] = {}
    if provider:
        out["provider"] = provider
    if usage is not None:
        out["usage"] = usage
    if mismatched_provider:
        out["error"] = f"unexpected_provider_mid_stream:{mismatched_provider}"
        return out
    if stream_err is not None:
        out["error"] = stream_err
        return out
    if not saw_done:
        out["error"] = "stream_truncated_before_done"
        return out
    msg: dict[str, Any] = {"content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning"] = "".join(reasoning_parts)
    final_fr = "error" if saw_error_finish_reason else (finish_reason or "unknown")
    out["choices"] = [{"message": msg, "finish_reason": final_fr}]
    return out


def render_prompt_ids_exact(
    tok: Any,
    *,
    user_prompt: str,
    system_prompt: str,
    reasoning_effort: str,
) -> tuple[str, list[int]]:
    eff = reasoning_effort if reasoning_effort in ALLOWED_EFFORTS else "medium"
    prompt_msgs: list[dict[str, Any]] = []
    if system_prompt:
        prompt_msgs.append({"role": "system", "content": system_prompt})
    prompt_msgs.append({"role": "user", "content": user_prompt})
    prompt_rendered = tok.apply_chat_template(
        prompt_msgs,
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort=eff,
    )
    p_ids = tok.encode(prompt_rendered, add_special_tokens=False)
    if not p_ids:
        raise RuntimeError("Empty prompt tokenization")
    return prompt_rendered, p_ids


def tokenize_turn_exact(
    tok: Any,
    *,
    user_prompt: str,
    system_prompt: str,
    reasoning_text: str,
    answer_text: str,
    reasoning_effort: str,
) -> tuple[list[int], list[int]]:
    """Tokenize prompt and assistant response bit-exact via `Inkling-2-Mini` `chat_template.jinja` (fail-closed)."""
    eff = reasoning_effort if reasoning_effort in ALLOWED_EFFORTS else "medium"
    prompt_msgs: list[dict[str, Any]] = []
    if system_prompt:
        prompt_msgs.append({"role": "system", "content": system_prompt})
    prompt_msgs.append({"role": "user", "content": user_prompt})

    asst_msg: dict[str, Any] = {"role": "assistant", "content": answer_text}
    if reasoning_text:
        asst_msg["reasoning_content"] = reasoning_text

    prompt_rendered, p_ids = render_prompt_ids_exact(
        tok, user_prompt=user_prompt, system_prompt=system_prompt, reasoning_effort=eff
    )
    full_rendered = tok.apply_chat_template(
        prompt_msgs + [asst_msg],
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort=eff,
    )
    if not full_rendered.startswith(prompt_rendered):
        raise RuntimeError("chat_template rendered full turn without exact prompt prefix!")
    full_ids = tok.encode(full_rendered, add_special_tokens=False)
    if full_ids[: len(p_ids)] != p_ids:
        raise RuntimeError("Non-bit-exact BPE boundary split between prompt and assistant tokens!")
    a_ids = full_ids[len(p_ids) :]
    if not a_ids:
        raise RuntimeError("Empty assistant tokenization")
    return p_ids, a_ids


def _upper_bound_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    in_usd_per_m: float = UPPER_BOUND_INPUT_USD_PER_M,
    out_usd_per_m: float = UPPER_BOUND_OUTPUT_USD_PER_M,
) -> float:
    return (
        max(0, prompt_tokens) * (in_usd_per_m / 1e6)
        + max(0, completion_tokens) * (out_usd_per_m / 1e6)
    )


def _actual_cost_usd(
    data: dict[str, Any],
    prompt_tokens: int,
    reserve_completion_tokens: int,
    *,
    in_usd_per_m: float = UPPER_BOUND_INPUT_USD_PER_M,
    out_usd_per_m: float = UPPER_BOUND_OUTPUT_USD_PER_M,
) -> float:
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    for k in ("cost", "total_cost"):
        v = usage.get(k)
        if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0:
            return float(v)
    # Missing or malformed explicit cost/tokens: fall back safely to exact prompt_tokens / reserve_completion_tokens!
    raw_ptok = usage.get("prompt_tokens")
    u_ptok = raw_ptok if (type(raw_ptok) is int and raw_ptok >= 0) else prompt_tokens
    raw_ctok = usage.get("completion_tokens")
    u_ctok = raw_ctok if (type(raw_ctok) is int and raw_ctok >= 0) else reserve_completion_tokens
    return _upper_bound_cost_usd(
        u_ptok, u_ctok, in_usd_per_m=in_usd_per_m, out_usd_per_m=out_usd_per_m
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _extract_validated_trace_identity(row: dict[str, Any], rid: str) -> dict[str, Any]:
    """Fail-closed validation & extraction of durable exclusion identity fields from a queue row."""
    extra: dict[str, Any] = {}
    if "orig_id" in row:
        orig_id = row["orig_id"]
        if not isinstance(orig_id, str) or not orig_id.strip():
            raise ValueError(f"Malformed orig_id on queue row {rid!r}: {orig_id!r}")
        extra["orig_id"] = orig_id.strip()
    for sha_key in ("raw_prompt_sha256", "prompt_sha256"):
        if sha_key in row:
            val = row[sha_key]
            if not isinstance(val, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", val.strip()):
                raise ValueError(f"Malformed {sha_key} on queue row {rid!r}: {val!r}")
            extra[sha_key] = val.strip().lower()
    if "source_keys" in row:
        skeys = row["source_keys"]
        if (
            not isinstance(skeys, list)
            or not skeys
            or not all(isinstance(s, str) and s.strip() for s in skeys)
        ):
            raise ValueError(f"Malformed source_keys on queue row {rid!r}: {skeys!r}")
        extra["source_keys"] = [s.strip() for s in skeys]
    return extra


def _scan_prior_jsonl(out_path: Path, err_path: Path) -> tuple[set[str], float]:
    """Repair any torn tails and recover completed IDs + total prior spend across output AND error logs."""
    repair_torn_jsonl_tail(out_path)
    repair_torn_jsonl_tail(err_path)
    done_ids: set[str] = set()
    spent_prior = 0.0
    if out_path.is_file():
        with open(out_path, "r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                rid = str(rec.get("id") or "").strip()
                if rid:
                    done_ids.add(rid)
                c = rec.get("openrouter_cost_usd")
                if isinstance(c, (int, float)) and math.isfinite(float(c)) and float(c) >= 0.0:
                    spent_prior += float(c)
    if err_path.is_file():
        with open(err_path, "r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                c = rec.get("openrouter_cost_usd")
                if isinstance(c, (int, float)) and math.isfinite(float(c)) and float(c) >= 0.0:
                    spent_prior += float(c)
    return done_ids, spent_prior


async def run_generation(args: argparse.Namespace) -> int:
    if not math.isfinite(args.max_budget_usd) or args.max_budget_usd <= 0.0:
        raise ValueError(f"--max-budget-usd must be finite > 0, got {args.max_budget_usd!r}")
    if args.concurrency < 1 or args.concurrency > 128:
        raise ValueError(f"--concurrency must be in [1, 128], got {args.concurrency}")
    if args.max_tokens < 0 or args.max_tokens > DEFAULT_MAX_COMPLETION_TOKENS:
        raise ValueError(f"--max-tokens must be in [0, {DEFAULT_MAX_COMPLETION_TOKENS}] (0 = uncapped), got {args.max_tokens}")
    if args.max_wire_body_bytes < 1 or args.max_wire_body_bytes > HARD_MAX_WIRE_BODY_BYTES:
        raise ValueError(
            f"--max-wire-body-bytes must be in [1, {HARD_MAX_WIRE_BODY_BYTES}], got {args.max_wire_body_bytes}"
        )
    backend = str(getattr(args, "backend", "openrouter")).strip().lower()
    if backend not in ("openrouter", "hf-io-net"):
        raise ValueError(f"Unsupported --backend {backend!r}; expected 'openrouter' or 'hf-io-net'")

    if backend == "hf-io-net":
        api_url = HF_ROUTER_URL
        api_model = HF_IONET_MODEL_ID
        provider_list = ["Io Net"]
        requested_providers = frozenset({"Io Net"})
        api_key = load_hf_api_key(args.secrets_file)
    else:
        api_url = OPENROUTER_URL
        api_model = args.model
        if args.model != DEFAULT_MODEL_ID:
            raise ValueError(
                f"Upper-bound budget pricing is calibrated strictly for {DEFAULT_MODEL_ID!r}, got {args.model!r}"
            )
        provider_list = [p.strip() for p in args.provider_order.split(",") if p.strip()]
        if not provider_list:
            raise ValueError("--provider-order must name at least one NVFP4 provider (e.g. Darkbloom)")
        bad_providers = [p for p in provider_list if p not in ALLOWED_NVFP4_PROVIDERS]
        if bad_providers:
            raise ValueError(
                f"Refusing non-NVFP4 provider(s) {bad_providers!r}; allowed={sorted(ALLOWED_NVFP4_PROVIDERS)}"
            )
        requested_providers = frozenset(provider_list)
        api_key = load_openrouter_api_key(args.secrets_file)

    reserve_completion_tokens = int(args.max_tokens) if args.max_tokens > 0 else DEFAULT_MAX_COMPLETION_TOKENS
    tok = AutoTokenizer.from_pretrained(args.model_dir)

    if not args.queue_jsonl.is_file():
        raise FileNotFoundError(f"Queue JSONL not found: {args.queue_jsonl}")
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    err_path = args.out_jsonl.with_suffix(".errors.jsonl")
    receipt_path = args.out_jsonl.with_suffix(".receipt.json")

    done_ids, spent_prior_usd = _scan_prior_jsonl(args.out_jsonl, err_path)

    # Deduplicate pending queue by ID AND validate prompt + strip_system_in_pack BEFORE spending a cent!
    seen_pending: set[str] = set()
    pending: list[dict[str, Any]] = []
    skipped_invalid = 0
    with open(args.queue_jsonl, "r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            row = json.loads(ln)
            rid = str(row.get("id") or "").strip()
            prompt_txt = row.get("prompt")
            if not rid or rid in done_ids or rid in seen_pending:
                continue
            if not isinstance(prompt_txt, str) or not prompt_txt.strip():
                skipped_invalid += 1
                continue
            _extract_validated_trace_identity(row, rid)
            seen_pending.add(rid)
            pending.append(row)
            if args.limit > 0 and len(pending) >= args.limit:
                break

    print(
        f"[OpenRouter] backend={backend} model={api_model} queue={args.queue_jsonl.name} "
        f"already_done={len(done_ids)} pending={len(pending)} skipped_invalid={skipped_invalid} "
        f"budget_cap=${args.max_budget_usd:.2f} (prior_spent=${spent_prior_usd:.4f}) "
        f"concurrency={args.concurrency} providers={','.join(provider_list)}",
        flush=True,
    )
    if not pending:
        print("[OpenRouter] Nothing pending — exiting cleanly.", flush=True)
        return 0
    if spent_prior_usd >= args.max_budget_usd:
        print(
            f"[OpenRouter] Prior spend (${spent_prior_usd:.4f}) already >= --max-budget-usd (${args.max_budget_usd:.2f}) — halting.",
            flush=True,
        )
        return 0

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://huggingface.co",
        "X-Title": "Synkling-2.1-Mini-Public-Heal",
    }

    budget_cond = asyncio.Condition()
    t0 = time.time()
    state: dict[str, Any] = {
        "spent_session_usd": 0.0,
        "reserved_usd": 0.0,
        "budget_exhausted": False,
        "completed": 0,
        "errors": 0,
        "refusal_flagged": 0,
        "missing_reasoning": 0,
        "prompt_tokens_total": 0,
        "completion_tokens_total": 0,
        "providers": collections.Counter(),
    }

    idx_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for row in pending:
        idx_queue.put_nowait(row)

    use_stream = not bool(getattr(args, "no_stream", False))
    sock_read_s = min(300, int(args.request_timeout_s)) if use_stream else int(args.request_timeout_s)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout_s, sock_connect=30, sock_read=sock_read_s)
    connector = aiohttp.TCPConnector(limit=args.concurrency + 8, ttl_dns_cache=300)

    out_fh = open(args.out_jsonl, "a", encoding="utf-8")
    err_fh = open(err_path, "a", encoding="utf-8")

    def _total_spent() -> float:
        return spent_prior_usd + state["spent_session_usd"]

    def _write_receipt() -> None:
        dt = max(1e-3, time.time() - t0)
        _atomic_write_json(
            receipt_path,
            {
                "model": args.model,
                "queue_jsonl": str(args.queue_jsonl),
                "out_jsonl": str(args.out_jsonl),
                "completed_this_run": state["completed"],
                "already_done_before_run": len(done_ids),
                "errors_this_run": state["errors"],
                "refusal_flagged": state["refusal_flagged"],
                "missing_reasoning": state["missing_reasoning"],
                "prompt_tokens_this_run": state["prompt_tokens_total"],
                "completion_tokens_this_run": state["completion_tokens_total"],
                "gen_tok_s": round(state["completion_tokens_total"] / dt, 1),
                "spent_session_usd": round(state["spent_session_usd"], 6),
                "spent_total_usd": round(_total_spent(), 6),
                "max_budget_usd": args.max_budget_usd,
                "budget_exhausted": state["budget_exhausted"],
                "providers": dict(state["providers"]),
                "wall_s": round(dt, 1),
            },
        )

    async def _acquire_attempt_budget(est_cost: float) -> bool:
        """Wait for transient in-flight reservations; fail closed only when remaining real budget < est_cost."""
        async with budget_cond:
            while True:
                if state["budget_exhausted"] or (_total_spent() + est_cost > args.max_budget_usd):
                    state["budget_exhausted"] = True
                    budget_cond.notify_all()
                    return False
                if _total_spent() + state["reserved_usd"] + est_cost <= args.max_budget_usd:
                    state["reserved_usd"] += est_cost
                    return True
                # Transiently blocked by other in-flight reservations: wait for one to settle!
                await budget_cond.wait()

    async def _settle_attempt_budget(reserved_amt: float, actual_cost: float) -> None:
        async with budget_cond:
            state["reserved_usd"] = max(0.0, state["reserved_usd"] - reserved_amt)
            state["spent_session_usd"] += max(0.0, actual_cost)
            budget_cond.notify_all()

    async def _notify_budget_waiters() -> None:
        async with budget_cond:
            budget_cond.notify_all()

    async def worker(session: aiohttp.ClientSession, _wid: int) -> None:
        while True:
            try:
                row = idx_queue.get_nowait()
            except asyncio.QueueEmpty:
                return

            rid = str(row["id"]).strip()
            safe_rid = redact_secrets(rid, api_key)
            user_prompt = str(row["prompt"])
            row_sys = str(row.get("system_prompt") or "")
            if _contains_secret(json.dumps(row, ensure_ascii=False), api_key) or _contains_secret(
                str(args.system_prompt or ""), api_key
            ):
                async with budget_cond:
                    state["errors"] += 1
                    err_fh.write(json.dumps({"id": safe_rid, "error": "secret_detected_in_input_row", "openrouter_cost_usd": 0.0, "at": time.time()}) + "\n")
                    err_fh.flush()
                idx_queue.task_done()
                continue
            is_audited_row = any(
                k in row for k in ("prompt_sha256", "wire_body_bytes", "source_keys", "system_prompt", "system_prompt_sha256", "strip_system_in_pack")
            )
            if args.system_prompt is not None and is_audited_row:
                async with budget_cond:
                    state["errors"] += 1
                    err_fh.write(json.dumps({"id": safe_rid, "error": "cli_system_prompt_override_forbidden_on_audited_row"}) + "\n")
                    err_fh.flush()
                idx_queue.task_done()
                continue
            sys_prompt = row_sys or str(args.system_prompt or "")
            effort = str(row.get("reasoning_effort") or args.default_effort or "medium").strip().lower()
            if effort not in ALLOWED_EFFORTS:
                effort = "medium"

            row_strip = bool(row.get("strip_system_in_pack", False)) or bool(args.strip_system_in_pack)
            row_kind_raw = str(args.kind or row.get("kind") or "").strip()

            # Pre-tokenize prompt BEFORE any reservation so prompt length is exact and strip_system_in_pack is verified!
            try:
                _, pre_p_ids = render_prompt_ids_exact(
                    tok, user_prompt=user_prompt, system_prompt=sys_prompt, reasoning_effort=effort
                )
            except Exception as exc:
                async with budget_cond:
                    state["errors"] += 1
                    err_fh.write(json.dumps({"id": safe_rid, "error": redact_secrets(f"pre_tokenize:{exc}", api_key)[:200]}) + "\n")
                    err_fh.flush()
                idx_queue.task_done()
                continue

            if row_strip:
                if not sys_prompt:
                    async with budget_cond:
                        state["errors"] += 1
                        err_fh.write(json.dumps({"id": safe_rid, "error": "strip_system_in_pack_without_system_prompt"}) + "\n")
                        err_fh.flush()
                    idx_queue.task_done()
                    continue
                exp_sys_sha = str(row.get("system_prompt_sha256") or "").strip()
                if not exp_sys_sha:
                    async with budget_cond:
                        state["errors"] += 1
                        err_fh.write(json.dumps({"id": safe_rid, "error": "strip_system_in_pack_missing_system_prompt_sha256"}) + "\n")
                        err_fh.flush()
                    idx_queue.task_done()
                    continue
                if hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest() != exp_sys_sha:
                    async with budget_cond:
                        state["errors"] += 1
                        err_fh.write(json.dumps({"id": safe_rid, "error": "system_prompt_sha256_mismatch"}) + "\n")
                        err_fh.flush()
                    idx_queue.task_done()
                    continue
                stripped = strip_first_system_block(pre_p_ids)
                _, no_sys_ids = render_prompt_ids_exact(
                    tok, user_prompt=user_prompt, system_prompt="", reasoning_effort=effort
                )
                if stripped != no_sys_ids:
                    async with budget_cond:
                        state["errors"] += 1
                        err_fh.write(json.dumps({"id": safe_rid, "error": "strip_first_system_block_exact_suffix_mismatch"}) + "\n")
                        err_fh.flush()
                    idx_queue.task_done()
                    continue

            if backend == "hf-io-net" and len(pre_p_ids) > HF_IONET_MAX_CONTEXT - 1024:
                async with budget_cond:
                    state["errors"] += 1
                    err_fh.write(
                        json.dumps(
                            {
                                "id": safe_rid,
                                "error": f"over_hf_ionet_context:{len(pre_p_ids)}>{HF_IONET_MAX_CONTEXT - 1024}",
                                "openrouter_cost_usd": 0.0,
                                "at": time.time(),
                            }
                        )
                        + "\n"
                    )
                    err_fh.flush()
                idx_queue.task_done()
                continue

            # Always reserve conservative all-provider upper bound so ceiling holds even on misrouting.
            attempt_est = _upper_bound_cost_usd(len(pre_p_ids), reserve_completion_tokens)

            msgs: list[dict[str, str]] = []
            if sys_prompt:
                msgs.append({"role": "system", "content": sys_prompt})
            msgs.append({"role": "user", "content": user_prompt})

            if backend == "hf-io-net":
                payload = {
                    "model": api_model,
                    "messages": msgs,
                    "temperature": float(args.temperature),
                    "top_p": float(args.top_p),
                    "reasoning_effort": effort,
                }
            else:
                payload = {
                    "model": api_model,
                    "messages": msgs,
                    "temperature": float(args.temperature),
                    "top_p": float(args.top_p),
                    "include_reasoning": True,
                    "reasoning": {"effort": effort},
                    "usage": {"include": True},
                    "provider": {
                        "order": provider_list,
                        "allow_fallbacks": False,
                    },
                }
            if use_stream:
                payload["stream"] = True
                payload["stream_options"] = {"include_usage": True}
            if args.max_tokens > 0:
                payload["max_tokens"] = int(args.max_tokens)

            # Serialize ONCE (`ensure_ascii=True`) and enforce exact wire-body byte cap BEFORE any POST!
            wire_body_bytes = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            if len(wire_body_bytes) > args.max_wire_body_bytes:
                async with budget_cond:
                    state["errors"] += 1
                    err_fh.write(
                        json.dumps(
                            {
                                "id": safe_rid,
                                "error": f"over_wire_body_cap:{len(wire_body_bytes)}>{args.max_wire_body_bytes}",
                                "openrouter_cost_usd": 0.0,
                                "at": time.time(),
                            }
                        )
                        + "\n"
                    )
                    err_fh.flush()
                idx_queue.task_done()
                continue

            last_err = ""
            resp_data: dict[str, Any] | None = None
            row_cost_acc = 0.0
            persisted_err_cost = 0.0

            def _persist_err_cost_sync(err_label: str, delta_cost: float) -> None:
                nonlocal persisted_err_cost
                err_fh.write(
                    json.dumps(
                        {
                            "id": safe_rid,
                            "error": redact_secrets(err_label, api_key)[:220],
                            "openrouter_cost_usd": round(max(0.0, delta_cost), 8),
                            "at": time.time(),
                        }
                    )
                    + "\n"
                )
                err_fh.flush()
                persisted_err_cost += max(0.0, delta_cost)

            def _settle_failed_attempt_sync(err_label: str, cost: float) -> None:
                """Atomically persist non-zero failed-attempt spend AND settle in-memory state with ZERO `await`s."""
                nonlocal row_cost_acc
                c = max(0.0, cost)
                row_cost_acc += c
                if c > 0.0:
                    _persist_err_cost_sync(err_label, c)
                state["reserved_usd"] = max(0.0, state["reserved_usd"] - attempt_est)
                state["spent_session_usd"] += c

            for attempt in range(args.max_retries + 1):
                if not await _acquire_attempt_budget(attempt_est):
                    last_err = "budget_exhausted"
                    break

                attempt_settled = False
                should_break = False
                try:
                    async with session.post(api_url, headers=headers, data=wire_body_bytes) as resp:
                        if resp.status == 200:
                            ctype = (resp.headers.get("Content-Type") or "").lower()
                            if use_stream and "text/event-stream" in ctype:
                                parsed = await _read_sse_completion(resp, requested_providers)
                                raw_txt = ""
                            else:
                                raw_txt = await resp.text()
                                parsed = json.loads(raw_txt)
                            has_prov_key = isinstance(parsed, dict) and ("provider" in parsed)
                            malformed_prov = False
                            resp_provider = ""
                            if has_prov_key:
                                raw_prov = parsed["provider"]
                                if not isinstance(raw_prov, str) or not raw_prov.strip():
                                    malformed_prov = True
                                    resp_provider = f"malformed:{type(raw_prov).__name__}"
                                else:
                                    resp_provider = (
                                        "Io Net" if raw_prov.strip().lower() == "io-net" else raw_prov.strip()
                                    )
                            elif backend == "hf-io-net":
                                # Infer `Io Net` ONLY when `"provider"` is strictly absent on HF Router (`:io-net` pin).
                                resp_provider = "Io Net"

                            if malformed_prov or (resp_provider and resp_provider not in requested_providers):
                                state["budget_exhausted"] = True
                                should_break = True
                                try:
                                    c_amt = (
                                        _actual_cost_usd(parsed, len(pre_p_ids), reserve_completion_tokens)
                                        if (isinstance(parsed, dict) and (isinstance(parsed.get("usage"), dict) or parsed.get("choices")))
                                        else attempt_est
                                    )
                                except Exception:
                                    c_amt = attempt_est
                                last_err = f"unexpected_provider:{resp_provider}"
                                _settle_failed_attempt_sync(f"fatal_attempt_{attempt}:{last_err}", c_amt)
                                attempt_settled = True
                            elif isinstance(parsed, dict) and "error" in parsed:
                                err_obj = parsed["error"]
                                is_rate_limit_429 = (
                                    isinstance(err_obj, dict)
                                    and type(err_obj.get("code")) is int
                                    and err_obj.get("code") == 429
                                    and not isinstance(parsed.get("usage"), dict)
                                )
                                # Pre-execution 429 rate limits incur zero billable cost; other ambiguous errors charge upper bound.
                                c_amt = (
                                    0.0
                                    if is_rate_limit_429
                                    else (
                                        _actual_cost_usd(parsed, len(pre_p_ids), reserve_completion_tokens)
                                        if isinstance(parsed.get("usage"), dict)
                                        else attempt_est
                                    )
                                )
                                last_err = f"api_error:{redact_secrets(str(parsed['error']), api_key)[:200]}"
                                _settle_failed_attempt_sync(f"retry_attempt_{attempt}:{last_err}", c_amt)
                                attempt_settled = True
                            elif isinstance(parsed, dict) and parsed.get("choices"):
                                if resp_provider not in requested_providers:
                                    state["budget_exhausted"] = True
                                    should_break = True
                                    try:
                                        c_amt = _actual_cost_usd(parsed, len(pre_p_ids), reserve_completion_tokens)
                                    except Exception:
                                        c_amt = attempt_est
                                    last_err = f"unexpected_provider:{resp_provider or 'unknown'}"
                                    _settle_failed_attempt_sync(f"fatal_attempt_{attempt}:{last_err}", c_amt)
                                    attempt_settled = True
                                else:
                                    p_in, p_out = NVFP4_PROVIDER_UPPER_BOUND_USD_PER_M[resp_provider]
                                    c_amt = _actual_cost_usd(
                                        parsed,
                                        len(pre_p_ids),
                                        reserve_completion_tokens,
                                        in_usd_per_m=p_in,
                                        out_usd_per_m=p_out,
                                    )
                                    choices_list = parsed["choices"]
                                    valid_shape = (
                                        isinstance(choices_list, list)
                                        and len(choices_list) > 0
                                        and isinstance(choices_list[0], dict)
                                        and isinstance(choices_list[0].get("message"), dict)
                                    )
                                    has_err_fr = isinstance(choices_list, list) and any(
                                        isinstance(ch, dict) and str(ch.get("finish_reason") or "").strip() == "error"
                                        for ch in choices_list
                                    )
                                    if not valid_shape:
                                        last_err = f"malformed_choices:{resp_provider}"
                                        _settle_failed_attempt_sync(f"retry_attempt_{attempt}:{last_err}", c_amt)
                                        attempt_settled = True
                                    elif has_err_fr:
                                        last_err = f"finish_reason_error:{resp_provider}"
                                        _settle_failed_attempt_sync(f"retry_attempt_{attempt}:{last_err}", c_amt)
                                        attempt_settled = True
                                    else:
                                        parsed["provider"] = resp_provider
                                        row_cost_acc += c_amt
                                        await _settle_attempt_budget(attempt_est, c_amt)
                                        attempt_settled = True
                                        resp_data = parsed
                                        should_break = True
                            else:
                                c_amt = _actual_cost_usd(
                                    parsed if isinstance(parsed, dict) else {},
                                    len(pre_p_ids),
                                    reserve_completion_tokens,
                                )
                                last_err = f"empty_choices:{redact_secrets(raw_txt or str(parsed), api_key)[:200]}"
                                _settle_failed_attempt_sync(f"retry_attempt_{attempt}:{last_err}", c_amt)
                                attempt_settled = True
                        else:
                            raw_txt = await resp.text()
                            if resp.status == 429:
                                # Rate-limited before execution: zero billable cost
                                last_err = f"http_429:{redact_secrets(raw_txt, api_key)[:160]}"
                                _settle_failed_attempt_sync(f"retry_attempt_{attempt}:{last_err}", 0.0)
                                attempt_settled = True
                            elif resp.status == 408 or resp.status >= 500:
                                # Ambiguous server/gateway timeout or 5xx (incl. Cloudflare 524/520/522): charge upper bound!
                                last_err = f"http_{resp.status}:{redact_secrets(raw_txt, api_key)[:160]}"
                                _settle_failed_attempt_sync(f"retry_attempt_{attempt}:{last_err}", attempt_est)
                                attempt_settled = True
                            else:
                                last_err = f"fatal_http_{resp.status}:{redact_secrets(raw_txt, api_key)[:200]}"
                                _settle_failed_attempt_sync(f"fatal_attempt_{attempt}:{last_err}", 0.0)
                                attempt_settled = True
                                should_break = True
                except aiohttp.ClientConnectorError as exc:
                    if not attempt_settled:
                        last_err = f"connect_err:{redact_secrets(str(exc), api_key)[:160]}"
                        _settle_failed_attempt_sync(f"retry_attempt_{attempt}:{last_err}", 0.0)
                        attempt_settled = True
                except Exception as exc:
                    if not attempt_settled:
                        # Timeout or mid-stream error may have already billed upstream: charge conservative estimate!
                        last_err = f"exc:{type(exc).__name__}:{redact_secrets(str(exc), api_key)[:160]}"
                        _settle_failed_attempt_sync(f"retry_attempt_{attempt}:{last_err}", attempt_est)
                        attempt_settled = True
                finally:
                    if not attempt_settled:
                        _settle_failed_attempt_sync("cancelled_inflight", attempt_est)
                        attempt_settled = True
                        try:
                            asyncio.get_running_loop().create_task(_notify_budget_waiters())
                        except RuntimeError:
                            pass

                # Wake any workers waiting on transient reservation pressure (including on fatal exits!)
                async with budget_cond:
                    budget_cond.notify_all()

                if should_break:
                    break

                if attempt < args.max_retries:
                    backoff = min(45.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.2))
                    await asyncio.sleep(backoff)

            unpersisted_cost = max(0.0, row_cost_acc - persisted_err_cost)

            if resp_data is None:
                async with budget_cond:
                    if last_err != "budget_exhausted":
                        state["errors"] += 1
                    _persist_err_cost_sync(last_err, unpersisted_cost)
                idx_queue.task_done()
                continue

            out_persisted = False
            try:
                choice = resp_data["choices"][0]
                msg = choice.get("message") or {}
                answer_text = str(msg.get("content") or "")
                reasoning_text = _extract_reasoning_text(msg)
                finish_reason = str(choice.get("finish_reason") or "unknown").strip()
                provider_used = str(resp_data.get("provider") or "unknown").strip()

                if provider_used not in requested_providers:
                    async with budget_cond:
                        state["errors"] += 1
                        _persist_err_cost_sync(f"unexpected_provider:{provider_used}", unpersisted_cost)
                    idx_queue.task_done()
                    continue

                if _contains_secret(answer_text, api_key) or _contains_secret(reasoning_text, api_key):
                    async with budget_cond:
                        state["errors"] += 1
                        _persist_err_cost_sync(f"secret_detected_in_response:{provider_used}", unpersisted_cost)
                    idx_queue.task_done()
                    continue

                if not answer_text.strip() and not reasoning_text.strip():
                    async with budget_cond:
                        state["errors"] += 1
                        _persist_err_cost_sync(f"empty_completion:{provider_used}", unpersisted_cost)
                    idx_queue.task_done()
                    continue

                p_ids, a_ids = tokenize_turn_exact(
                    tok,
                    user_prompt=user_prompt,
                    system_prompt=sys_prompt,
                    reasoning_text=reasoning_text,
                    answer_text=answer_text,
                    reasoning_effort=effort,
                )

                refusal_flag = is_preachy_or_refusal_text(answer_text)
                slop_rep = score_prose_slop(answer_text)
                tot_len = len(p_ids) + len(a_ids)
                is_ultra = tot_len > 65536
                if row_strip:
                    kind = "defensive_bcd"
                elif row_kind_raw:
                    kind = row_kind_raw
                else:
                    kind = "ultra_1m" if is_ultra else "generated"

                # Record ONLY unpersisted cost on output row (any failed retry attempt costs are already
                # recorded in `.errors.jsonl`, so `_scan_prior_jsonl` sums exact total spend without double-counting!)
                out_rec: dict[str, Any] = {
                    "id": rid,
                    "model": "thinkingmachines/Inkling-2-Mini",
                    "api_backend": backend,
                    "openrouter_provider": provider_used,
                    "openrouter_cost_usd": round(unpersisted_cost, 8),
                    "source": str(row.get("source") or "openrouter_fresh"),
                    "domain": str(row.get("domain") or ""),
                    "task": str(row.get("task") or ""),
                    "kind": kind,
                    "finish_reason": finish_reason,
                    "context_band": str(row.get("context_band") or ("ultra_1m" if is_ultra else "long_64k")),
                    "reasoning_effort": effort,
                    "has_reasoning": bool(reasoning_text.strip()),
                    "refusal_flagged": bool(refusal_flag),
                    "prose_slop_rate": slop_rep.slop_per_100_words,
                    "prose_postpositives": slop_rep.total_postpositives,
                    "prompt_token_ids": p_ids,
                    "token_ids": a_ids,
                }
                out_rec.update(_extract_validated_trace_identity(row, rid))
                if row_strip:
                    out_rec["strip_system_in_pack"] = True
                    out_rec["system_prompt_used"] = True
                    out_rec["system_prompt_sha256"] = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()

                serialized_out = json.dumps(out_rec, ensure_ascii=False)
                if _contains_secret(serialized_out, api_key):
                    async with budget_cond:
                        state["errors"] += 1
                        _persist_err_cost_sync(f"secret_detected_in_serialized_row:{provider_used}", unpersisted_cost)
                    idx_queue.task_done()
                    continue

                async with budget_cond:
                    state["completed"] += 1
                    state["prompt_tokens_total"] += len(p_ids)
                    state["completion_tokens_total"] += len(a_ids)
                    state["providers"][provider_used] += 1
                    if refusal_flag:
                        state["refusal_flagged"] += 1
                    if not reasoning_text.strip():
                        state["missing_reasoning"] += 1
                    out_fh.write(serialized_out + "\n")
                    out_fh.flush()
                    out_persisted = True

                    if state["completed"] % args.log_every == 0 or state["completed"] == len(pending):
                        dt = max(1e-3, time.time() - t0)
                        print(
                            f"  [{state['completed']}/{len(pending)}] "
                            f"in={state['prompt_tokens_total']/1e6:.2f}M out={state['completion_tokens_total']/1e6:.2f}M "
                            f"({state['completion_tokens_total']/dt:.0f} out_tok/s) "
                            f"spent=${_total_spent():.4f}/${args.max_budget_usd:.2f} "
                            f"ref={state['refusal_flagged']} no_think={state['missing_reasoning']} err={state['errors']} "
                            f"prov={dict(state['providers'])}",
                            flush=True,
                        )
                        _write_receipt()
            except Exception as exc:
                async with budget_cond:
                    state["errors"] += 1
                    _persist_err_cost_sync(
                        f"post_settle_err:{type(exc).__name__}:{exc}",
                        0.0 if out_persisted else unpersisted_cost,
                    )
                idx_queue.task_done()
                continue

            idx_queue.task_done()

    workers: list[asyncio.Task[None]] = []
    try:
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            workers = [asyncio.create_task(worker(session, w)) for w in range(args.concurrency)]
            try:
                await asyncio.gather(*workers)
            except BaseException:
                for w in workers:
                    if not w.done():
                        w.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                raise
    finally:
        out_fh.close()
        err_fh.close()
        _write_receipt()

    print(
        f"[OpenRouter] DONE: completed={state['completed']} errors={state['errors']} "
        f"spent_total=${_total_spent():.4f}/${args.max_budget_usd:.2f} "
        f"budget_exhausted={state['budget_exhausted']} -> {args.out_jsonl}",
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue-jsonl", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--secrets-file", type=Path, default=DEFAULT_SECRETS_FILE)
    ap.add_argument(
        "--backend",
        type=str,
        default="openrouter",
        choices=("openrouter", "hf-io-net"),
        help="API backend: openrouter (Darkbloom/Io Net NVFP4) or hf-io-net (HF Router pinned :io-net NVFP4)",
    )
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    ap.add_argument("--provider-order", type=str, default="Darkbloom", help="Comma-separated NVFP4-only providers (Darkbloom, Io Net)")
    ap.add_argument("--no-provider-fallback", action="store_true", help="Always enforced (fallbacks to non-NVFP4 providers are permanently disabled)")
    ap.add_argument("--max-tokens", type=int, default=0, help="Optional completion cap; 0 (default) omits max_tokens completely (uncapped)")
    ap.add_argument("--max-wire-body-bytes", type=int, default=HARD_MAX_WIRE_BODY_BYTES)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--default-effort", type=str, default="medium")
    ap.add_argument("--system-prompt", type=str, default=None)
    ap.add_argument("--strip-system-in-pack", action="store_true")
    ap.add_argument("--kind", type=str, default="", help="Optional override kind (e.g. defensive_bcd)")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-budget-usd", type=float, default=3.50)
    ap.add_argument("--no-stream", action="store_true", help="Disable SSE streaming (SSE streaming is default to avoid 300s proxy 504 timeouts)")
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--request-timeout-s", type=int, default=1800)
    ap.add_argument("--limit", type=int, default=0, help="If >0, process at most N pending rows (smoke test)")
    ap.add_argument("--log-every", type=int, default=20)
    args = ap.parse_args()
    return asyncio.run(run_generation(args))


if __name__ == "__main__":
    raise SystemExit(main())

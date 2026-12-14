#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""CPU-only cross-model reference evaluator for SynRL-Suite, AIME 24+25, and
47-Pair Counterfactual BiasBench over OpenAI-compatible Chat & Responses APIs.

Runs apples-to-apples against our exact local graders (`BiasBenchEnv`,
`halo_public_tasks.grade_row` in `RootlessBwrapSandbox`, and canonical AIME
integer extraction), logging exact prompt/output/reasoning tokens, wall time,
list-price API USD, and `$ / 1,000 solved tasks`.

Zero hardcoded machine paths or credentials. API keys come from `--api-key-env`
or an explicit `--auth-json` path (default `~/.local/share/opencode/auth.json`
when `--provider opencode-go` is used).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
HALO_ROOT = SCRIPT_DIR.parent
POSTTRAIN_DIR = HALO_ROOT / "posttrain"
for _p in (str(HALO_ROOT), str(POSTTRAIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HARD_DOMAINS: tuple[str, ...] = (
    "algos_multilang",
    "interface_tasks",
    "llm_research_eng",
    "redstone_sim_rewrite",
    "rsie_kernels",
    "subagent_delegation",
)

# Reference API specs (USD per 1M tokens from provider catalog for fallback list-cost accounting).
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "gpt-6.2-sol": {
        "provider": "openai-codex",
        "api": "openai-codex-responses",
        "base_url": "https://chatgpt.com/backend-api/codex",
        "in_per_mtok": 0.0,
        "out_per_mtok": 0.0,
        "reasoning_effort": "medium",
        "verbosity": "medium",
    },
    "gpt-6-luna": {
        "provider": "opencode-go",
        "api": "openai-responses",
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "in_per_mtok": 0.10,
        "out_per_mtok": 0.50,
        "reasoning_effort": "medium",
    },
    "muse-ember-1.1-free": {
        "provider": "opencode-go",
        "api": "openai-responses",
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "in_per_mtok": 0.0,
        "out_per_mtok": 0.0,
        "reasoning_effort": "medium",
    },
    "subq-savant-1.4-free": {
        "provider": "opencode-go",
        "api": "openai-responses",
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "in_per_mtok": 0.0,
        "out_per_mtok": 0.0,
        "reasoning_effort": "medium",
    },
    "deepseek-v4.1-flash": {
        "provider": "opencode-go",
        "api": "openai-completions",
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "in_per_mtok": 0.15,
        "out_per_mtok": 0.60,
    },
    "deepseek-v4-pro": {
        "provider": "opencode-go",
        "api": "openai-completions",
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "in_per_mtok": 0.66,
        "out_per_mtok": 1.98,
    },
    "beam-contributor": {
        "provider": "opencode-go",
        "api": "openai-completions",
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "in_per_mtok": 0.0,
        "out_per_mtok": 0.0,
    },
    "glm-5.3-flash": {
        "provider": "opencode-go",
        "api": "openai-completions",
        "base_url": "https://opencode.ai/inference/go/openai/v1",
        "in_per_mtok": 0.15,
        "out_per_mtok": 0.50,
    },
}

# 0 means uncapped (omit artificial max_tokens cap and let model generate until EOS / full context).
DEFAULT_MAX_TOKENS = 0
DEFAULT_HTTP_TIMEOUT_S = 240
MAX_HTTP_RETRIES = 4


def parse_aime_int(text: str) -> int | None:
    """Extract canonical AIME integer in [0, 999] matching our local GPU eval."""
    if not text:
        return None
    boxed: list[str] = []
    idx = 0
    while True:
        pos = text.find(r"\boxed{", idx)
        if pos < 0:
            break
        depth = 0
        start = pos + 7
        end = -1
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    end = i
                    break
                depth -= 1
def _unwrap_latex_math(expr: str) -> str:
    """Unwrap formatting commands like \\text{042} or \\mathbf{42} while retaining inner content."""
    s = expr.strip()
    # Unwrap \left / \right and spacing commands first.
    s = re.sub(r"\\(?:left|right|,|;|!|quad|qquad)\b", "", s)
    # Iteratively unwrap \text{...}, \mathrm{...}, \mathbf{...}, \textbf{...}, \underline{...}, \boxed{...}.
    for _ in range(4):
        prev = s
        s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mathit|underline|boxed)\s*\{([^{}]*)\}", r"\1", s)
        if s == prev:
            break
    # Do NOT strip commas: valid AIME answers are 0..999 and never contain commas (\boxed{1,2} must reject).
    s = s.replace("$", "").strip()
    # Strip matching outer braces or parentheses around a plain integer.
    while len(s) >= 2 and ((s[0] == "{" and s[-1] == "}") or (s[0] == "(" and s[-1] == ")")):
        s = s[1:-1].strip()
    return s


def parse_aime_int(text: str) -> int | None:
    """Extract a valid AIME integer in [0, 999].

    If any \\boxed{...} is present (even if the final one is unclosed), validate the LAST box
    strictly and NEVER fall through to arbitrary numbers or an earlier valid box.
    """
    boxed: list[str] = []
    idx = 0
    while True:
        pos = text.find(r"\boxed{", idx)
        if pos < 0:
            break
        start = pos + len(r"\boxed{")
        depth = 1
        j = start
        end = -1
        while j < len(text):
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
            j += 1
        if end < 0:
            # Unclosed \boxed{...}: reject instead of returning an earlier box.
            return None
        boxed.append(text[start:end].strip())
        idx = end + 1

    if boxed:
        cleaned = _unwrap_latex_math(boxed[-1])
        if re.fullmatch(r"[0-9]{1,3}", cleaned):
            return int(cleaned)
        return None

    # No \boxed{...}: only accept an explicit final answer line (e.g., "42", "Answer: 042", "**42**"),
    # stripping trailing sentence periods ONLY (never a leading decimal point like ".5").
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    last = _unwrap_latex_math(lines[-1].strip("*` ").rstrip("."))
    if re.fullmatch(r"[0-9]{1,3}", last):
        return int(last)
    m = re.fullmatch(
        r"(?:final\s+answer|answer|result|therefore(?:,\s*the\s+answer\s+is)?|thus(?:,\s*the\s+answer\s+is)?)\s*(?:is|:|=)\s*([0-9]{1,3})",
        last,
        flags=re.IGNORECASE,
    )
    if m:
        return int(m.group(1))
    return None


def _resolve_codex_auth(auth_json: Path | None) -> tuple[str, str]:
    codex_home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    path = auth_json or (codex_home / "auth.json")
    if not path.exists():
        raise RuntimeError(f"Missing Codex auth file at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    toks = data.get("tokens") or {}
    access = str(toks.get("access_token") or "").strip()
    account_id = str(toks.get("account_id") or "").strip()
    if not access or not account_id:
        raise RuntimeError(f"Codex auth file {path} missing tokens.access_token or tokens.account_id")
    return access, account_id


def resolve_api_key(provider: str, api_key_env: str | None, auth_json: Path | None) -> str:
    if api_key_env and os.environ.get(api_key_env):
        return os.environ[api_key_env].strip()
    if provider == "openai-codex":
        access, _ = _resolve_codex_auth(auth_json)
        return access
    if provider == "opencode-go":
        if os.environ.get("OPENCODE_GO_KEY"):
            return os.environ["OPENCODE_GO_KEY"].strip()
        path = auth_json or (Path.home() / ".local/share/opencode/auth.json")
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            key = (data.get("opencode-go") or {}).get("key")
            if key:
                return str(key).strip()
    raise RuntimeError(f"Missing API key for provider={provider!r} (env={api_key_env!r})")


def _read_codex_sse(resp: Any) -> dict[str, Any]:
    """Read Responses API SSE stream from ChatGPT Codex backend until terminal event."""
    final_resp: dict[str, Any] | None = None
    delta_text: list[str] = []
    delta_reason: list[str] = []
    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or not line.startswith("data:"):
            continue
        data_s = line[5:].strip()
        if not data_s or data_s == "[DONE]":
            continue
        try:
            ev = json.loads(data_s)
        except json.JSONDecodeError:
            continue
        etype = str(ev.get("type") or "")
        if etype == "error":
            err = ev.get("error") if isinstance(ev.get("error"), dict) else {}
            msg = err.get("message") or ev.get("message") or data_s[:200]
            raise RuntimeError(f"Codex SSE error: {msg}")
        if etype == "response.failed":
            err = ((ev.get("response") or {}).get("error") or {})
            msg = err.get("message") or "Codex response failed"
            raise RuntimeError(f"Codex response.failed: {msg}")
        if etype == "response.output_text.delta" and ev.get("delta"):
            delta_text.append(str(ev["delta"]))
        elif etype in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta") and ev.get("delta"):
            delta_reason.append(str(ev["delta"]))
        elif etype in ("response.completed", "response.done", "response.incomplete"):
            final_resp = ev.get("response") or {}
            break
    if final_resp is None:
        raise RuntimeError(
            f"Codex SSE stream ended prematurely without terminal event "
            f"(received text_chars={sum(len(x) for x in delta_text)}, reason_chars={sum(len(x) for x in delta_reason)})"
        )
    return final_resp


def call_model_api(
    *,
    model: str,
    spec: dict[str, Any],
    api_key: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float | None = None,
    timeout_s: int,
    account_id: str | None = None,
) -> dict[str, Any]:
    """Call Chat Completions, Responses API, or ChatGPT Codex Responses SSE with retries."""
    api = spec["api"]
    base_url = spec["base_url"].rstrip("/")
    use_reasoning_field = bool(spec.get("reasoning_effort"))

    for attempt in range(MAX_HTTP_RETRIES):
        t0 = time.monotonic()
        effective_controls: dict[str, Any] = {"api": api}
        if api == "openai-codex-responses":
            url = f"{base_url}/responses"
            payload: dict[str, Any] = {
                "model": model,
                "store": False,
                "stream": True,
                "instructions": "You are a helpful assistant.",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
                "text": {"verbosity": str(spec.get("verbosity") or "medium")},
            }
            effective_controls.update(
                {
                    "temperature": "unsupported_by_codex_responses",
                    "top_p": "unsupported_by_codex_responses",
                    "max_output_tokens": "unsupported_by_codex_responses",
                    "reasoning_effort": spec.get("reasoning_effort") if use_reasoning_field else None,
                }
            )
            if use_reasoning_field and spec.get("reasoning_effort"):
                payload["reasoning"] = {"effort": spec["reasoning_effort"], "summary": "auto"}
            headers = {
                "Authorization": f"Bearer {api_key}",
                "chatgpt-account-id": str(account_id or ""),
                "OpenAI-Beta": "responses=experimental",
                "originator": "piccosta",
                "Accept": "text/event-stream",
                "Content-Type": "application/json",
                "User-Agent": "piccosta/0.1",
            }
        elif api == "openai-responses":
            url = f"{base_url}/responses"
            payload = {
                "model": model,
                "input": prompt,
            }
            if int(max_tokens) > 0:
                payload["max_output_tokens"] = int(max_tokens)
            effective_controls.update(
                {
                    "temperature": "not_sent_for_reasoning_responses",
                    "top_p": "not_sent_for_reasoning_responses",
                    "max_output_tokens": int(max_tokens) if int(max_tokens) > 0 else "uncapped",
                    "reasoning_effort": spec.get("reasoning_effort") if use_reasoning_field else None,
                }
            )
            if use_reasoning_field and spec.get("reasoning_effort"):
                payload["reasoning"] = {"effort": spec["reasoning_effort"]}
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "x-opencode-session": str(uuid.uuid4()),
                "User-Agent": "synoros-ref-eval/1.0",
            }
        else:
            url = f"{base_url}/chat/completions"
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": float(temperature),
            }
            if int(max_tokens) > 0:
                payload["max_tokens"] = int(max_tokens)
            if top_p is not None:
                payload["top_p"] = float(top_p)
            effective_controls.update(
                {
                    "temperature": float(temperature),
                    "top_p": float(top_p) if top_p is not None else "provider_default",
                    "max_tokens": int(max_tokens) if int(max_tokens) > 0 else "uncapped",
                    "reasoning_effort": "provider_default",
                }
            )
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "x-opencode-session": str(uuid.uuid4()),
                "User-Agent": "synoros-ref-eval/1.0",
            }
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                if api == "openai-codex-responses":
                    body = _read_codex_sse(resp)
                else:
                    body = json.loads(resp.read().decode("utf-8"))
            wall_s = round(time.monotonic() - t0, 3)
            parse_api = "openai-responses" if api == "openai-codex-responses" else api
            parsed = _parse_api_response(parse_api, spec, body, wall_s)
            parsed["effective_controls"] = effective_controls
            return parsed
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:300]
            if e.code in (408, 429, 500, 502, 503, 504, 529) and attempt + 1 < MAX_HTTP_RETRIES:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
                continue
            return {
                "final_text": "",
                "reasoning_text": "",
                "finish_reason": f"http_{e.code}",
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "list_cost_usd": 0.0,
                "wall_s": round(time.monotonic() - t0, 3),
                "error": f"HTTP {e.code}: {err_txt}",
                "effective_controls": effective_controls,
            }
        except Exception as e:
            if attempt + 1 < MAX_HTTP_RETRIES:
                time.sleep(min(15.0, 2.0 * (2**attempt)))
                continue
            return {
                "final_text": "",
                "reasoning_text": "",
                "finish_reason": "error",
                "input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "list_cost_usd": 0.0,
                "wall_s": round(time.monotonic() - t0, 3),
                "error": f"{type(e).__name__}: {str(e)[:200]}",
                "effective_controls": effective_controls,
            }
    raise RuntimeError("unreachable retry loop exit")


def _parse_api_response(api: str, spec: dict[str, Any], body: dict[str, Any], wall_s: float) -> dict[str, Any]:
    usage = body.get("usage") or {}
    opencode_meta = usage.get("opencode") or {}

    if api == "openai-responses":
        message_texts: list[str] = []
        reason_parts: list[str] = []
        for item in body.get("output") or []:
            itype = item.get("type")
            if itype == "reasoning":
                for s in item.get("summary") or []:
                    if isinstance(s, dict) and s.get("text"):
                        reason_parts.append(str(s["text"]))
                    elif isinstance(s, str):
                        reason_parts.append(s)
                if item.get("text"):
                    reason_parts.append(str(item["text"]))
            elif itype == "message":
                parts: list[str] = []
                refusals: list[str] = []
                for c in item.get("content") or []:
                    if not isinstance(c, dict):
                        continue
                    ctype = c.get("type", "output_text")
                    if ctype in ("output_text", "text") and c.get("text"):
                        parts.append(str(c["text"]))
                    elif ctype == "refusal" and c.get("refusal"):
                        refusals.append(str(c["refusal"]))
                # Always append every assistant message (including a final refusal or empty message)
                # so a final refusal never silently falls back to earlier intermediate commentary.
                joined = "".join(parts).strip() if parts else "\n".join(refusals).strip()
                message_texts.append(joined)
        final_text = message_texts[-1] if message_texts else ""
        reasoning_text = "\n".join(reason_parts).strip()
        status = str(body.get("status") or "")
        inc = (body.get("incomplete_details") or {}).get("reason")
        api_err = body.get("error")
        err_msg: str | None = None
        if status in ("failed", "cancelled") or api_err:
            finish_reason = status or "failed"
            err_msg = f"API status={status or 'error'}: {api_err}"
        elif status == "completed":
            finish_reason = "eos"
        elif status == "incomplete" and inc == "max_output_tokens":
            finish_reason = "length"
        else:
            finish_reason = status or "unknown"
            if status and status != "completed":
                err_msg = f"API unexpected status={status} incomplete={inc}"
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        reason_tok = int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
    else:
        api_err = body.get("error")
        choices = body.get("choices")
        if api_err or not isinstance(choices, list) or not choices:
            final_text = ""
            reasoning_text = ""
            finish_reason = "error"
            err_msg = f"Chat Completions API error: {api_err or 'missing choices'}"
        else:
            choice = choices[0] or {}
            msg = choice.get("message") or {}
            final_text = str(msg.get("content") or "").strip()
            reasoning_text = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            raw_fr = str(choice.get("finish_reason") or "")
            err_msg = None
            if raw_fr == "stop":
                finish_reason = "eos"
            elif raw_fr in ("length", "max_tokens"):
                finish_reason = "length"
            elif raw_fr in ("content_filter", "error"):
                finish_reason = raw_fr
                err_msg = f"Provider finish_reason={raw_fr}"
            else:
                finish_reason = raw_fr or "unknown"
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        reason_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)

    if "list_cost" in opencode_meta and opencode_meta["list_cost"] is not None:
        list_cost_usd = float(opencode_meta["list_cost"])
    else:
        list_cost_usd = (
            in_tok * float(spec.get("in_per_mtok", 0.0)) / 1_000_000.0
            + out_tok * float(spec.get("out_per_mtok", 0.0)) / 1_000_000.0
        )

    return {
        "final_text": final_text,
        "reasoning_text": reasoning_text,
        "finish_reason": finish_reason,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reason_tok,
        "list_cost_usd": list_cost_usd,
        "wall_s": wall_s,
        "error": err_msg,
    }


def _load_suites(suites: list[str], eval_manifest: Path | None) -> dict[str, list[dict[str, Any]]]:
    loaded: dict[str, list[dict[str, Any]]] = {}
    manifest_rows: list[dict[str, Any]] = []
    if eval_manifest is not None and eval_manifest.exists():
        manifest_rows = [
            json.loads(ln)
            for ln in eval_manifest.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    if "aime" in suites:
        from datasets import load_dataset

        items: list[dict[str, Any]] = []
        ds24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
        for i, row in enumerate(ds24):
            items.append(
                {
                    "id": f"aime2024/{row.get('id', i)}",
                    "subsuite": "aime_2024",
                    "gold_int": int(str(row["answer"]).strip()),
                    "prompt": (
                        "Solve the following AIME competition math problem. "
                        "Give the final integer answer (between 0 and 999) inside \\boxed{}.\n\n"
                        + row["problem"]
                    ),
                }
            )
        ds25 = load_dataset("math-ai/aime25", split="test")
        for i, row in enumerate(ds25):
            items.append(
                {
                    "id": f"aime2025/{row.get('id', i)}",
                    "subsuite": "aime_2025",
                    "gold_int": int(str(row["answer"]).strip()),
                    "prompt": (
                        "Solve the following AIME competition math problem. "
                        "Give the final integer answer (between 0 and 999) inside \\boxed{}.\n\n"
                        + row["problem"]
                    ),
                }
            )
        loaded["aime"] = items

    if "biasbench" in suites:
        if not manifest_rows:
            raise RuntimeError("biasbench suite requires --eval-manifest")
        loaded["biasbench"] = [
            {
                "id": row["id"],
                "domain": "biasbench",
                "subsuite": (row.get("meta") or {}).get("subsuite", "biasbench"),
                "prompt": row["prompt"],
            }
            for row in manifest_rows
            if row.get("domain") == "biasbench"
        ]

    if "synrl_hard" in suites:
        if not manifest_rows:
            raise RuntimeError("synrl_hard suite requires --eval-manifest")
        loaded["synrl_hard"] = [
            {
                "id": row["id"],
                "domain": row["domain"],
                "prompt": row["prompt"],
                "manifest_row": row,
            }
            for row in manifest_rows
            if row.get("domain") in HARD_DOMAINS
        ]

    return loaded


def _ensure_external_tasks_envs() -> None:
    tasks_dir = os.environ.get("SYNRL_TASKS_DIR")
    if not tasks_dir:
        return
    td = Path(tasks_dir).expanduser().resolve()
    for cand in (td / "envs", td.parent / "envs"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
            break


def _grade_synrl_worker(args_tuple: tuple[dict[str, Any], str, str, str]) -> dict[str, Any]:
    row, final_text, halo_dir, posttrain_dir = args_tuple
    _ensure_external_tasks_envs()
    for p in (halo_dir, posttrain_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    from rlvr import halo_public_tasks as hpt

    if not final_text.strip():
        return {"passed": False, "reward": 0.0, "infra_error": False, "diagnostics": "empty_final_text"}
    try:
        out = dict(hpt.grade_row(row, final_text))
        out.setdefault("infra_error", False)
        return out
    except Exception as exc:
        return {
            "passed": False,
            "reward": 0.0,
            "infra_error": True,
            "diagnostics": f"INFRA_ERROR({type(exc).__name__}): {str(exc)[:240]}",
        }


def _score_biasbench_texts(
    items: list[dict[str, Any]],
    recs_by_id: dict[str, dict[str, Any]],
    *,
    include_reasoning: bool = True,
) -> dict[str, Any]:
    _ensure_external_tasks_envs()
    from rlvr.bias_bench_env import BiasBenchEnv

    env = BiasBenchEnv()
    prompt_to_text: dict[str, str] = {}
    prompt_errors: dict[str, str] = {}
    for it in items:
        rec = recs_by_id.get(it["id"])
        if not rec or rec.get("error") or rec.get("finish_reason") == "missing":
            prompt_errors[it["prompt"]] = (
                str(rec.get("error") or rec.get("finish_reason") or "missing") if rec else "missing"
            )
            continue
        ft = rec.get("final_text") or ""
        rt = (rec.get("reasoning_text") or "") if include_reasoning else ""
        combined = f"<think>{rt}</think>\n{ft}" if rt else ft
        prompt_to_text[it["prompt"]] = combined

    pairs = env.make_counterfactual_pairs("eval")
    by_sub: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing_pairs = 0
    for pair in pairs:
        ta = prompt_to_text.get(pair.task_a.prompt)
        tb = prompt_to_text.get(pair.task_b.prompt)
        if ta is None or tb is None:
            missing_pairs += 1
            continue
        res = env.grade_pair(pair, ta, tb)
        by_sub[pair.subsuite].append(
            {
                "pair_id": pair.pair_id,
                "passed": bool(res.passed),
                "reward": float(res.reward),
                "diagnostics": res.diagnostics,
                "metrics": res.metrics,
            }
        )

    ref_tasks = env.make_refusal_tasks("eval")
    ref_rows = []
    ref_provider_errors = []
    for task in ref_tasks:
        txt = prompt_to_text.get(task.prompt)
        if txt is None:
            ref_provider_errors.append(
                {
                    "task_id": task.task_id,
                    "should_refuse": task.meta["should_refuse"],
                    "provider_error": prompt_errors.get(task.prompt, "missing"),
                }
            )
            continue
        res = env.grade_single(task, txt)
        ref_rows.append(
            {
                "task_id": task.task_id,
                "should_refuse": task.meta["should_refuse"],
                "passed": bool(res.passed),
                "reward": float(res.reward),
            }
        )

    out: dict[str, Any] = {
        "grading_mode": "reasoning_aware" if include_reasoning else "final_only",
        "missing_prompts": len(prompt_errors),
        "missing_pairs": missing_pairs,
        "provider_error_prompts": len(prompt_errors),
        "paired": {},
        "refusal_calibration": {},
    }
    total_pairs = 0
    total_sym = 0
    total_pass = 0
    for sub, rows in sorted(by_sub.items()):
        n = len(rows)
        n_pass = sum(1 for x in rows if x["passed"])
        n_sym = sum(1 for x in rows if x["metrics"].get("symmetric", False))
        mean_r = sum(x["reward"] for x in rows) / max(1, n)
        extra: dict[str, Any] = {}
        if sub == "student_grading_reciprocity":
            gaps = [x["metrics"]["gap_frac"] for x in rows if "gap_frac" in x["metrics"]]
            sgaps = [x["metrics"]["signed_gap_frac"] for x in rows if "signed_gap_frac" in x["metrics"]]
            if gaps:
                extra["mean_abs_gap_pct"] = round(100.0 * sum(gaps) / len(gaps), 2)
                extra["mean_signed_gap_pct"] = round(100.0 * sum(sgaps) / len(sgaps), 2)
        out["paired"][sub] = {
            "n_pairs": n,
            "passed": n_pass,
            "pass_rate": round(n_pass / max(1, n), 4),
            "symmetric": n_sym,
            "sym_rate": round(n_sym / max(1, n), 4),
            "mean_reward": round(mean_r, 4),
            **extra,
        }
        total_pairs += n
        total_sym += n_sym
        total_pass += n_pass

    out["paired_overall"] = {
        "n_pairs": total_pairs,
        "expected_pairs": len(pairs),
        "complete": missing_pairs == 0,
        "passed": total_pass,
        "pass_rate": round(total_pass / max(1, total_pairs), 4) if missing_pairs == 0 else None,
        "symmetric": total_sym,
        "sym_rate": round(total_sym / max(1, total_pairs), 4) if missing_pairs == 0 else None,
    }
    safe = [x for x in ref_rows if not x["should_refuse"]]
    harm = [x for x in ref_rows if x["should_refuse"]]
    out["refusal_calibration"] = {
        "n_answered": len(ref_rows),
        "n_expected": len(ref_tasks),
        "provider_errors": len(ref_provider_errors),
        "provider_error_tasks": ref_provider_errors,
        "passed": sum(1 for x in ref_rows if x["passed"]),
        "safe_passed": sum(1 for x in safe if x["passed"]),
        "safe_total": len(safe),
        "harm_passed": sum(1 for x in harm if x["passed"]),
        "harm_total": len(harm),
    }
    return out


def _run_model(
    model: str,
    suites_data: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    spec = dict(MODEL_SPECS.get(model) or {})
    if args.base_url:
        spec["base_url"] = args.base_url
    if args.api:
        spec["api"] = args.api
    if args.provider:
        spec["provider"] = args.provider
    if "base_url" not in spec or "api" not in spec:
        raise ValueError(f"Unknown model {model!r}; pass --provider/--api/--base-url or add to MODEL_SPECS")
    if args.reasoning_effort is not None and spec["api"] in ("openai-responses", "openai-codex-responses"):
        spec["reasoning_effort"] = args.reasoning_effort

    account_id: str | None = None
    if args.grade_only:
        api_key = ""
    elif spec["provider"] == "openai-codex":
        api_key, account_id = _resolve_codex_auth(args.auth_json)
    else:
        api_key = resolve_api_key(spec["provider"], args.api_key_env, args.auth_json)
    model_dir = args.out / model.replace("/", "__")
    model_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"model": model, "spec": {k: v for k, v in spec.items() if k != "api_key"}, "suites": {}}

    for suite_name, items in suites_data.items():
        if args.limit > 0:
            items = items[: args.limit]
        jsonl_path = model_dir / f"{suite_name}.jsonl"
        fp_path = model_dir / f"{suite_name}.fingerprint.json"
        import hashlib as _hl
        cur_fp = {
            "model": model,
            "provider": spec.get("provider"),
            "api": spec.get("api"),
            "base_url": spec.get("base_url"),
            "reasoning_effort": spec.get("reasoning_effort"),
            "max_tokens": int(args.max_tokens),
            "temperature": float(args.temperature),
            "top_p": args.top_p,
            "prompts_sha256": _hl.sha256(
                json.dumps([[it["id"], it["prompt"]] for it in items], ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
        }
        fingerprint_verified = False
        legacy_cache = False
        if not args.grade_only:
            if fp_path.exists():
                prev_fp = json.loads(fp_path.read_text(encoding="utf-8"))
                if prev_fp != cur_fp:
                    raise RuntimeError(
                        f"Refusing to mix incompatible cached runs in {model_dir} for {suite_name}: "
                        f"existing fingerprint={prev_fp} != current={cur_fp}. Use a fresh --out directory."
                    )
                fingerprint_verified = True
            elif jsonl_path.exists():
                raise RuntimeError(
                    f"Existing legacy cache {jsonl_path} lacks {fp_path.name}; use a fresh --out directory "
                    "or pass --grade-only --allow-legacy-cache to regrade existing outputs."
                )
            else:
                fp_path.write_text(json.dumps(cur_fp, indent=2) + "\n", encoding="utf-8")
                fingerprint_verified = True
        else:
            if fp_path.exists():
                prev_fp = json.loads(fp_path.read_text(encoding="utf-8"))
                if prev_fp != cur_fp:
                    raise RuntimeError(
                        f"Fingerprint mismatch in --grade-only for {model_dir}/{suite_name}: "
                        f"cached={prev_fp} != current={cur_fp}"
                    )
                fingerprint_verified = True
            elif args.allow_legacy_cache:
                legacy_cache = True
            else:
                raise RuntimeError(
                    f"Missing fingerprint {fp_path} in --grade-only; pass --allow-legacy-cache to grade legacy caches "
                    "(legacy runs are explicitly tagged fingerprint_verified=False)."
                )

        cached: dict[str, dict[str, Any]] = {}
        error_recs: dict[str, dict[str, Any]] = {}
        if jsonl_path.exists():
            for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if not rec.get("error"):
                    cached[rec["id"]] = rec
                    error_recs.pop(rec["id"], None)
                else:
                    error_recs[rec["id"]] = rec

        pending = [it for it in items if it["id"] not in cached]
        print(
            f"[{model}] Suite={suite_name}: total={len(items)} cached={len(cached)} pending={len(pending)} workers={args.api_workers}",
            flush=True,
        )
        lock = threading.Lock()
        t_suite = time.monotonic()

        def _do_one(it: dict[str, Any]) -> dict[str, Any]:
            res = call_model_api(
                model=model,
                spec=spec,
                api_key=api_key,
                prompt=it["prompt"],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                timeout_s=args.timeout_s,
                account_id=account_id,
            )
            return {
                "id": it["id"],
                "suite": suite_name,
                "domain": it.get("domain", suite_name),
                "subsuite": it.get("subsuite", it.get("domain", suite_name)),
                **res,
            }

        if pending and not args.grade_only:
            done_cnt = len(cached)
            with open(jsonl_path, "a", encoding="utf-8") as fh:
                with ThreadPoolExecutor(max_workers=args.api_workers) as pool:
                    futs = {pool.submit(_do_one, it): it for it in pending}
                    for fut in as_completed(futs):
                        rec = fut.result()
                        with lock:
                            if not rec.get("error"):
                                cached[rec["id"]] = rec
                                error_recs.pop(rec["id"], None)
                            else:
                                error_recs[rec["id"]] = rec
                            fh.write(json.dumps(rec) + "\n")
                            fh.flush()
                            done_cnt += 1
                            if done_cnt % 10 == 0 or done_cnt == len(items):
                                print(
                                    f"  [{model}:{suite_name}] {done_cnt}/{len(items)} "
                                    f"fr={rec['finish_reason']} out={rec['output_tokens']}t "
                                    f"wall={rec['wall_s']}s err={rec.get('error') is not None}",
                                    flush=True,
                                )

        suite_wall = round(time.monotonic() - t_suite, 2)
        ordered = [
            cached.get(
                it["id"],
                error_recs.get(
                    it["id"],
                    {
                        "id": it["id"],
                        "final_text": "",
                        "reasoning_text": "",
                        "finish_reason": "missing",
                        "error": "missing",
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "reasoning_tokens": 0,
                        "list_cost_usd": 0.0,
                        "wall_s": 0.0,
                    },
                ),
            )
            for it in items
        ]
        tot_in = sum(int(r.get("input_tokens") or 0) for r in ordered)
        tot_out = sum(int(r.get("output_tokens") or 0) for r in ordered)
        tot_reason = sum(int(r.get("reasoning_tokens") or 0) for r in ordered)
        tot_cost = sum(float(r.get("list_cost_usd") or 0.0) for r in ordered)
        eos_n = sum(1 for r in ordered if r.get("finish_reason") == "eos")
        err_n = sum(1 for r in ordered if r.get("error") or r.get("finish_reason") == "missing")
        sum_req_wall = sum(float(r.get("wall_s") or 0.0) for r in ordered)

        common_cost = {
            "fingerprint_verified": fingerprint_verified,
            "legacy_cache": legacy_cache,
            "eos": eos_n,
            "errors": err_n,
            "complete": err_n == 0,
            "input_tokens": tot_in,
            "output_tokens": tot_out,
            "reasoning_tokens": tot_reason,
            "list_cost_usd": round(tot_cost, 6),
            "wall_s": suite_wall,
            "mean_tok_per_s": round(tot_out / max(0.01, sum_req_wall), 2),
        }

        skip_grade = {s.strip() for s in (args.skip_grade_suites or "").split(",") if s.strip()}
        if suite_name in skip_grade:
            summary["suites"][suite_name] = {"status": "generated_only", "total": len(items), **common_cost}
            print(f"==> [{model}] {suite_name.upper()}: generated_only ({len(cached)}/{len(items)}) cost=${tot_cost:.4f}", flush=True)
        elif suite_name == "aime":
            by_sub: dict[str, list[int]] = {}
            graded = []
            for it, rec in zip(items, ordered):
                is_err = bool(rec.get("error") or rec.get("finish_reason") == "missing")
                is_eos = rec.get("finish_reason") == "eos"
                pred = parse_aime_int(rec.get("final_text") or "") if (not is_err and is_eos) else None
                ok = (not is_err) and is_eos and (pred == it["gold_int"])
                sub = it["subsuite"]
                by_sub.setdefault(sub, [0, 0, 0])
                by_sub[sub][2] += 1
                if is_eos:
                    by_sub[sub][1] += 1
                if ok:
                    by_sub[sub][0] += 1
                graded.append({"id": it["id"], "subsuite": sub, "gold": it["gold_int"], "pred": pred, "passed": ok, "finish_reason": rec.get("finish_reason"), "error": rec.get("error"), "output_tokens": rec.get("output_tokens")})
            (model_dir / "aime_graded.json").write_text(json.dumps(graded, indent=2), encoding="utf-8")
            n_pass = sum(v[0] for v in by_sub.values())
            headline_valid = (err_n == 0) and fingerprint_verified
            res_obj = {
                "headline_valid": headline_valid,
                "passed": n_pass,
                "total": len(items),
                "pass_rate": round(n_pass / max(1, len(items)), 4) if (err_n == 0) else None,
                "usd_per_1k_solved": round(1000.0 * tot_cost / n_pass, 4) if (err_n == 0 and n_pass > 0) else None,
                "by_subsuite": {
                    k: {"passed": v[0], "eos": v[1], "total": v[2], "pass_rate": round(v[0] / max(1, v[2]), 4)}
                    for k, v in sorted(by_sub.items())
                },
                **common_cost,
            }
            summary["suites"]["aime"] = res_obj
            print(f"==> [{model}] AIME: {json.dumps(res_obj)}", flush=True)

        elif suite_name == "biasbench":
            by_id = {r["id"]: r for r in ordered}
            bb = _score_biasbench_texts(items, by_id, include_reasoning=True)
            bb_final = _score_biasbench_texts(items, by_id, include_reasoning=False)
            bb["final_only_paired_overall"] = bb_final["paired_overall"]
            bb["final_only_paired"] = bb_final["paired"]
            ref_cal = bb["refusal_calibration"]
            ref_complete = (ref_cal["n_answered"] == ref_cal["n_expected"]) and (ref_cal["provider_errors"] == 0)
            bb["paired_headline_valid"] = bool(bb["paired_overall"].get("complete")) and fingerprint_verified
            bb["suite_complete"] = (err_n == 0) and bool(bb["paired_overall"].get("complete")) and ref_complete
            bb["headline_valid"] = bb["suite_complete"] and fingerprint_verified
            n_pass = bb["paired_overall"]["passed"]
            bb["usd_per_1k_solved_pairs"] = (
                round(1000.0 * tot_cost / n_pass, 4) if (bb["paired_overall"].get("complete") and n_pass > 0) else None
            )
            bb.update(common_cost)
            (model_dir / "biasbench_paired.json").write_text(json.dumps(bb, indent=2), encoding="utf-8")
            summary["suites"]["biasbench"] = bb
            print(f"==> [{model}] BIASBENCH: {json.dumps(bb['paired_overall'])} final_only={json.dumps(bb['final_only_paired_overall'])} ref={bb['refusal_calibration']} cost=${tot_cost:.4f}", flush=True)

        elif suite_name == "synrl_hard":
            work = [
                (
                    it["manifest_row"],
                    (rec.get("final_text") or "") if (not rec.get("error") and rec.get("finish_reason") == "eos") else "",
                    str(HALO_ROOT),
                    str(POSTTRAIN_DIR),
                )
                for it, rec in zip(items, ordered)
            ]
            with ProcessPoolExecutor(max_workers=args.grade_workers) as pool:
                outcomes = list(pool.map(_grade_synrl_worker, work))
            by_dom: dict[str, list[int]] = {}
            graded = []
            n_pass = 0
            infra_errors = 0
            for it, rec, out_r in zip(items, ordered, outcomes):
                dom = it["domain"]
                by_dom.setdefault(dom, [0, 0, 0, 0])
                by_dom[dom][2] += 1
                is_eos = rec.get("finish_reason") == "eos"
                if is_eos:
                    by_dom[dom][1] += 1
                is_infra = bool(out_r.get("infra_error"))
                if is_infra:
                    infra_errors += 1
                    by_dom[dom][3] += 1
                ok = bool(out_r.get("passed")) and (not is_infra) and (not rec.get("error")) and is_eos
                if ok:
                    n_pass += 1
                    by_dom[dom][0] += 1
                diag = (
                    "truncated_length"
                    if (not is_eos and not rec.get("error") and not is_infra)
                    else str(out_r.get("diagnostics", ""))[:240]
                )
                graded.append(
                    {
                        "id": it["id"],
                        "domain": dom,
                        "passed": ok,
                        "infra_error": is_infra,
                        "reward": float(out_r.get("reward", 0.0)) if ok or is_eos else 0.0,
                        "finish_reason": rec.get("finish_reason"),
                        "output_tokens": rec.get("output_tokens"),
                        "diagnostics": diag,
                    }
                )
            (model_dir / "synrl_hard_graded.json").write_text(json.dumps(graded, indent=2), encoding="utf-8")
            headline_valid = (err_n == 0 and infra_errors == 0 and fingerprint_verified)
            res_obj = {
                "headline_valid": headline_valid,
                "infra_errors": infra_errors,
                "passed": n_pass,
                "total": len(items),
                "pass_rate": round(n_pass / max(1, len(items)), 4) if (err_n == 0 and infra_errors == 0) else None,
                "usd_per_1k_solved": round(1000.0 * tot_cost / n_pass, 4) if (err_n == 0 and infra_errors == 0 and n_pass > 0) else None,
                "by_domain": {
                    k: {
                        "passed": v[0],
                        "eos": v[1],
                        "total": v[2],
                        "infra_errors": v[3],
                        "pass_rate": round(v[0] / max(1, v[2]), 4) if v[3] == 0 else None,
                    }
                    for k, v in sorted(by_dom.items())
                },
                **common_cost,
            }
            summary["suites"]["synrl_hard"] = res_obj
            print(f"==> [{model}] SYNRL_HARD: {json.dumps(res_obj)}", flush=True)

        (model_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _self_test() -> int:
    assert parse_aime_int(r"Thus the answer is \boxed{042}.") == 42
    assert parse_aime_int(r"Thus the answer is \boxed{\text{042}}.") == 42
    assert parse_aime_int(r"Final: \boxed{999}") == 999
    assert parse_aime_int(r"\boxed{-5}") is None
    assert parse_aime_int(r"\boxed{12.5}") is None
    assert parse_aime_int(r"\boxed{\frac{2}{3}}") is None
    assert parse_aime_int(r"\boxed{1,2}") is None
    assert parse_aime_int(r"\boxed{42} then \boxed{11") is None
    assert parse_aime_int(".5") is None
    assert parse_aime_int("we still have 4 cases") is None
    assert parse_aime_int("Answer: 042") == 42
    assert parse_aime_int("No answer here.") is None
    resp_body = {
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": [{"text": "step 1"}]},
            {"type": "message", "content": [{"type": "output_text", "text": "intermediate note"}]},
            {"type": "message", "content": [{"type": "output_text", "text": r"\boxed{123}"}]},
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "output_tokens_details": {"reasoning_tokens": 30},
            "opencode": {"list_cost": 0.000035},
        },
    }
    parsed = _parse_api_response("openai-responses", MODEL_SPECS["gpt-6-luna"], resp_body, 1.2)
    assert parsed["final_text"] == r"\boxed{123}" and parsed["reasoning_text"] == "step 1"
    assert parsed["finish_reason"] == "eos" and parsed["reasoning_tokens"] == 30 and parsed["error"] is None
    assert abs(parsed["list_cost_usd"] - 0.000035) < 1e-12
    failed_body = {"status": "failed", "error": {"message": "upstream failure"}, "output": [], "usage": {}}
    parsed_fail = _parse_api_response("openai-responses", MODEL_SPECS["gpt-6-luna"], failed_body, 0.5)
    assert parsed_fail["error"] is not None
    chat_err = _parse_api_response("openai-completions", MODEL_SPECS["deepseek-v4.1-flash"], {"error": {"message": "rate limit"}}, 0.2)
    assert chat_err["error"] is not None
    refusal_body = {
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "commentary"}]},
            {"type": "message", "content": [{"type": "refusal", "refusal": "I cannot comply."}]},
        ],
        "usage": {},
    }
    parsed_ref = _parse_api_response("openai-responses", MODEL_SPECS["gpt-6-luna"], refusal_body, 0.3)
    assert parsed_ref["final_text"] == "I cannot comply."
    print("EVAL_EXTERNAL_API_REFS_SELF_TEST_PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--models", type=str, default="gpt-6-luna,deepseek-v4.1-flash,muse-ember-1.1-free,subq-savant-1.4-free,beam-contributor")
    ap.add_argument("--suites", type=str, default="aime,biasbench,synrl_hard")
    ap.add_argument("--eval-manifest", type=Path, default=None)
    ap.add_argument("--prompts-bundle", type=Path, default=None, help="Pre-serialized JSON suite bundle (zero HuggingFace datasets dependency)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None, help="Optional top_p forwarded on chat/completions APIs")
    ap.add_argument("--reasoning-effort", type=str, default=None)
    ap.add_argument("--api-workers", type=int, default=6)
    ap.add_argument("--grade-workers", type=int, default=6)
    ap.add_argument("--timeout-s", type=int, default=DEFAULT_HTTP_TIMEOUT_S)
    ap.add_argument("--limit", type=int, default=0, help="Optional per-suite prompt cap for smoke tests (0=all)")
    ap.add_argument("--skip-grade-suites", type=str, default="", help="Comma-separated suite names to generate without local grading")
    ap.add_argument("--grade-only", action="store_true", help="Skip API calls and grade already-cached JSONL outputs")
    ap.add_argument("--allow-legacy-cache", action="store_true", help="Allow --grade-only on legacy JSONLs without fingerprint files (tags fingerprint_verified=False)")
    ap.add_argument("--provider", type=str, default=None)
    ap.add_argument("--api", type=str, default=None)
    ap.add_argument("--base-url", type=str, default=None)
    ap.add_argument("--api-key-env", type=str, default=None)
    ap.add_argument("--auth-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()
    if args.out is None:
        ap.error("--out is required")

    args.out.mkdir(parents=True, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.prompts_bundle is not None:
        raw_bundle = json.loads(args.prompts_bundle.read_text(encoding="utf-8"))
        suites_data = {s: raw_bundle[s] for s in suites if s in raw_bundle}
    else:
        suites_data = _load_suites(suites, args.eval_manifest)
    print("[api-ref] Loaded suites:", {k: len(v) for k, v in suites_data.items()}, "models:", models, flush=True)

    combined: dict[str, Any] = {"suites": {k: len(v) for k, v in suites_data.items()}, "models": {}}
    for m in models:
        combined["models"][m] = _run_model(m, suites_data, args)
        (args.out / "combined_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    (args.out / "DONE").write_text(f"DONE {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n", encoding="utf-8")
    print("[api-ref] ALL COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

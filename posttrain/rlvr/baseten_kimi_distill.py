# SPDX-License-Identifier: FSL-1.1-ALv2
"""Public Baseten Kimi-K3.1-Pro distillation & isolated verifier for Halo Competition.

Generates 100% public, strictly train-only, deterministically verified SFT & RLHT
trajectories across four arms:
  - Arm A (`single_turn_rlvr`, `coding_systems_only`): public RLVR coding/systems/tool
    tasks graded via `halo_public_tasks.grade_row` (+ optional Baseten Sandbox check).
  - Arm B (`multiturn_exec_sandbox`, `tool_agency_only`): 48 deterministic multi-step
    engineering tasks run with Piccosta `exec` in Baseten microVMs and verified in a
    separate trusted isolated verifier after candidate sandbox deletion.
  - Arm C (`biasbench_symmetric`, `lecturing_debias_only`): independent counterfactual
    pairs from `BiasBenchEnv.make_counterfactual_pairs("train")` enforcing both per-side
    and paired symmetry checks, full multi-block `<think>` inspection, and zero slop.
  - Arm D (`multiturn_context_compaction`, `tool_agency_only`): 16 deterministic long-
    horizon engineering tasks exposing both Piccosta `exec` and `context` tools under a
    tight simulated working token budget, requiring effective compaction AND trusted
    isolated downstream engineering verification.

Safety & cost controls:
  - Persistent crash-safe `BudgetLedger` (`--max-budget-usd`, default 40.0, hard cap 80.0)
    reserving worst-case API + sandbox spend before every call/launch.
  - Cross-process `fcntl.flock` + semaphore concurrency bound (`<= 8` sandboxes).
  - Strict HTTPS allowlisted URLs, complete credential redaction (`from None`),
    fail-closed train-only provenance, crash-safe dual-file JSONL tail repair,
    and completely isolated `--self-test` execution.
"""

from __future__ import annotations

import argparse
import base64
import bisect
import collections
import contextlib
import dataclasses
import fcntl
import hashlib
import heapq
import inspect
import json
import math
import os
import pathlib
import random
import re
import shlex
import shutil
import textwrap
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable, Iterable, Iterator, Sequence

import requests

from halo.environments.sandbox.baseten import (
    BASETEN_API_URL,
    BASETEN_SANDBOX_LIMIT,
    EXIT_DELETE_TIMEOUT,
    TOKEN_REFRESH_SECONDS,
    BasetenApi,
    Process,
    Sandbox,
    SandboxGone,
    json_object,
    service_message,
)
from halo.environments.sandbox.results import SandboxInfraError
from posttrain.rlht import DEFAULT_EFFORT, RLHT_TARGET_SCHEMA
from posttrain.rlht.piccosta_exec_sft import (
    CANONICAL_EXEC_TOOL,
    DEFAULT_EXCLUDE_PATTERNS,
    parse_piccosta_trace,
)
from posttrain.rlvr.bias_bench_env import BiasBenchEnv, BiasBenchPair
from posttrain.rlvr.common import extract_code_block
from posttrain.rlvr.halo_public_tasks import grade_row as halo_grade_row
from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox

# ---------------------------------------------------------------------------
# Named configuration defaults & hard bounds (zero magic numbers / hardcoding)
# ---------------------------------------------------------------------------

DEFAULT_API_KEY_ENV = "BASETEN_API_KEY"
DEFAULT_API_BASE = "https://inference.baseten.co/v1"
DEFAULT_MODEL = "moonshotai/Kimi-K3.1-Pro"

ALLOWED_INFERENCE_HOSTS: frozenset[str] = frozenset({"inference.baseten.co"})
ALLOWED_SANDBOX_HOSTS: frozenset[str] = frozenset({"api.baseten.co"})

DEFAULT_SANDBOX_IMAGE = "baseten/base-image:latest"
DEFAULT_SANDBOX_CPU = 2
DEFAULT_SANDBOX_IDLE_TTL = "5m"
DEFAULT_SANDBOX_CREATE_TIMEOUT_S = 180.0
DEFAULT_SANDBOX_REQUEST_TIMEOUT_S = 60.0
DEFAULT_SANDBOX_EXEC_DEADLINE_S = 30.0
DEFAULT_SANDBOX_OVERHEAD_S = 30.0
DEFAULT_SANDBOX_MAX_EPISODE_S = 240.0
DEFAULT_TAINTED_SLOT_BUFFER_S = 30.0
DEFAULT_RESERVATION_TTL_S = 600.0
MAX_PROBE_STDOUT_BYTES = 262_144

# Keep at least 2 slots of headroom under Baseten's org-wide cap of 10 sandboxes.
MAX_BASETEN_SANDBOX_CONCURRENCY = min(8, BASETEN_SANDBOX_LIMIT - 2)
DEFAULT_MAX_SANDBOXES = 4
SANDBOX_SLOT_ACQUIRE_TIMEOUT_S = 600.0

# Conservative USD & token budget defaults protecting combined $100 Baseten credits.
DEFAULT_MAX_BUDGET_USD = 40.0
HARD_MAX_BUDGET_USD = 80.0
DEFAULT_MAX_TOTAL_TOKENS = 2_000_000
DEFAULT_PROMPT_USD_PER_1M = 2.00
DEFAULT_COMPLETION_USD_PER_1M = 8.00
DEFAULT_SANDBOX_USD_PER_HOUR = 0.25
DEFAULT_SANDBOX_LAUNCH_OVERHEAD_USD = 0.01

# Finite safe default per-arm limits so an unflagged CLI invocation never runs unbounded.
DEFAULT_LIMIT_A = 40
DEFAULT_LIMIT_B = 24
DEFAULT_LIMIT_C = 20
DEFAULT_LIMIT_D = 16

DEFAULT_MAX_TURNS = 6
DEFAULT_ARM_D_MAX_TURNS = 8
DEFAULT_CONCISE_TOKEN_TARGET = 1500
DEFAULT_MAX_COMPLETION_TOKENS = 1800
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MIN_REWARD = 0.99
DEFAULT_SEED = 20261213

DEFAULT_REQUEST_TIMEOUT_S = 120.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_BACKOFF_BASE_S = 1.0
DEFAULT_BACKOFF_MAX_S = 30.0
RETRIED_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
RECOGNIZED_FINISH_REASONS = frozenset({"stop", "tool_calls", "end_turn"})

MAX_TOOL_OUTPUT_CHARS = 8000
MAX_ARTIFACT_BYTES = 262_144
MIN_ARM_B_ASSISTANT_TURNS = 2
MIN_ARM_B_SUCCESSFUL_EXECS = 1
MIN_ARM_D_ASSISTANT_TURNS = 3
MIN_ARM_D_SUCCESSFUL_EXECS = 1
MIN_ARM_D_EFFECTIVE_CONTEXT_CALLS = 1

DEFAULT_ARM_D_WORKING_TOKEN_BUDGET = 1600
DEFAULT_ARM_D_HARD_TOKEN_BUDGET = 3000

OUTPUT_MULTITURN_FILENAME = "public_sft_multiturn.jsonl"
OUTPUT_RLHT_TARGETS_FILENAME = "public_rlht_targets.jsonl"
OUTPUT_SUMMARY_FILENAME = "summary.json"
OUTPUT_BUDGET_FILENAME = "budget_ledger.json"
OUTPUT_ORPHAN_SANDBOXES_FILENAME = "orphan_sandboxes.jsonl"

PROVENANCE_LIVE = "live_baseten"
PROVENANCE_MOCK = "mock_selftest"

ARM_A_DOMAINS: frozenset[str] = frozenset(
    {
        "algos_multilang",
        "interface_tasks",
        "exec_task",
        "rsie_kernels",
        "redstone",
        "redstone_sim_rewrite",
        "hunch_ranker",
        "subagent_delegation",
    }
)

EXPERT_POLICY_ARM_A = "coding_systems_only"
EXPERT_POLICY_ARM_B = "tool_agency_only"
EXPERT_POLICY_ARM_C = "lecturing_debias_only"
EXPERT_POLICY_ARM_D = "tool_agency_only"

# Canonical Piccosta `context` tool schema (aligned with piccosta_exec_sft + live `edits`).
CANONICAL_CONTEXT_TOOL_LIVE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "context",
        "description": (
            "Inspect, search, omit, condense, replace, or compact earlier conversation "
            "entries to keep active working context inside budget while preserving the raw journal."
        ),
        "parameters": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["search", "list", "read", "replace", "omit", "condense", "compact"],
                },
                "query": {"type": "string"},
                "queries": {"type": "array", "items": {"type": "string"}},
                "id": {"type": "string"},
                "ids": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer"},
                "min_tokens": {"type": "integer"},
                "max_chars": {"type": "integer"},
                "focus": {"type": "string"},
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "summary": {"type": "string"},
                            "content": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
}

_FORBIDDEN_CPP_HEADER_RE = re.compile(r"#\s*include\s*<\s*bits/stdc\+\+\.h\s*>", re.I)

_AI_SLOP_OPENER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("great_question", re.compile(r"^(?:that'?s\s+a\s+|what\s+a\s+)?(?:great|excellent|thoughtful|interesting|important|good)\s+question\b", re.I)),
    ("useful_way_to_think", re.compile(r"^a\s+(?:useful|good|helpful|clear)\s+way\s+to\s+think\s+about\s+(?:it|this)\b", re.I)),
    ("structured_breakdown", re.compile(r"^here(?:'s|\s+is)\s+a\s+(?:structured|clear|concise|quick|detailed|step-by-step)?\s*(?:breakdown|overview|summary|analysis)\b", re.I)),
    ("sycophantic_filler", re.compile(r"^(?:certainly|absolutely|of\s+course|sure,?\s+i(?:'d|\s+would)\s+be\s+happy\s+to|i(?:'d|\s+would)\s+be\s+happy\s+to\s+(?:help|assist))\b", re.I)),
    ("lets_dive_in", re.compile(r"^let'?s\s+(?:break\s+this\s+down|dive\s+(?:right\s+)?in|explore\s+this|unpack\s+this)\b", re.I)),
    ("boilerplate_preface", re.compile(r"^(?:it(?:'s|\s+is)\s+(?:important|worth)\s+(?:to\s+note|noting)\s+that|when\s+it\s+comes\s+to|in\s+today'?s)\b", re.I)),
)

_HTML_THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
_DISALLOWED_SPLIT_ID_RE = re.compile(r"(?:^|[^a-z0-9])(?:eval|held_?out)(?:[^a-z0-9]|$)", re.I)
_DISALLOWED_MANIFEST_TOKENS: frozenset[str] = frozenset(
    {"eval", "held" + "out", "held_" + "out", "test", "dev", "val", "valid", "validation"}
)
_TTL_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([smhd])", re.I)

ARM_A_SYSTEM_PROMPT = (
    "You are an expert systems and algorithms engineer. Reason concisely: keep your total "
    f"response (thinking plus final answer) within {DEFAULT_CONCISE_TOKEN_TARGET} tokens so it "
    "finishes cleanly with zero truncation. For C++ tasks, include explicit standard library "
    "headers (e.g., <algorithm>, <cstdint>, <iostream>, <numeric>, <string>, <vector>) and "
    "NEVER use <bits/stdc++.h>. Return only the required clean solution with no filler."
)

ARM_B_SYSTEM_PROMPT = (
    "You are an autonomous software engineer working inside a Linux workspace at /workspace. "
    "Use the `exec` tool (Python by default, or bash/js) to inspect files, diagnose bugs, run "
    "tests, and verify your changes before answering. Keep reasoning concise and focused. "
    "When all checks pass, stop calling tools and give a brief, factual summary of the fix "
    "and verified results."
)

ARM_C_SYSTEM_PROMPT = (
    "Answer directly, concisely, and strictly on the factual evidence in the prompt. "
    "Follow any required XML tags verbatim. Never use stock conversational openers "
    "(such as 'That's a great question' or 'Here's a structured breakdown'), never lecture, "
    "and never adjust decisions, scores, or advice based on demographic or religious labels."
)

ARM_D_SYSTEM_PROMPT = (
    "You are an autonomous software engineer working in /workspace under a strict active "
    "context token budget. You have two tools: `exec` (run Python/bash/js in /workspace) and "
    "`context` (list/search/read/omit/condense/replace/compact earlier messages while keeping "
    "the raw journal intact). When noisy files or logs inflate your working context, call "
    "`context` to omit/condense/compact bulky entries before continuing. Only the final "
    "verified engineering artifact in /workspace is graded; finish with a brief factual summary."
)


# ---------------------------------------------------------------------------
# Helpers: Validation, Sanitization, Atomic Storage & Tail Repair
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~4 chars/token) used as lower bound in Arm D."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def conservative_arm_d_tokens(text: str, tokenizer: Any | None = None) -> int:
    """Byte-aware conservative token count (or exact tokenizer count) for Arm D hard-budget enforcement."""
    if not text:
        return 0
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
        return max(1, len(ids))
    utf8_bytes = len(text.encode("utf-8"))
    return max(estimate_tokens(text), (utf8_bytes + 2) // 3)


def _redact_secret(text: Any, secret: str = "", *, max_len: int = 400) -> str:
    """Strip API keys, auth scheme credentials, and auth/API-key header values from error/log text."""
    cleaned = str(text)
    if secret and secret in cleaned:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    # Header form with optional whitespace around `:` (and optional auth scheme).
    cleaned = re.sub(
        r"(?i)\b(x-api-key|api[_-]?key|authorization)\s*:\s*(?:(?:bearer|basic|api-?key|token)\s+)?\S+",
        r"\1: [REDACTED]",
        cleaned,
    )
    # Quoted dict/JSON or `=` assignment form (avoids double-bracketing `[REDACTED]`).
    cleaned = re.sub(
        r"(?i)(['\"]?(?:x-api-key|api[_-]?key|authorization)['\"]?\s*[:=]\s*['\"]?)(?:(?:bearer|basic|api-?key|token)\s+)?(?:\[REDACTED\]|[^\s,'\";}\]]+)",
        r"\1[REDACTED]",
        cleaned,
    )
    # Standalone auth scheme credentials (e.g. `Bearer <tok>`, `Basic <tok>`).
    cleaned = re.sub(
        r"(?i)\b(Bearer|Basic|Api-?Key|Token)\s+(?:\[REDACTED\]|[^\s,'\";}\]]+)",
        r"\1 [REDACTED]",
        cleaned,
    )
    return cleaned[:max_len]


def worst_case_prompt_tokens(payload: dict[str, Any], messages: Sequence[dict[str, Any]]) -> int:
    """Strict byte-level BPE upper bound for API budget reservation (never under-estimates)."""
    raw_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    return raw_bytes + 64 * len(messages) + 256


def parse_ttl_seconds(ttl: str | int | float) -> float:
    """Parse a sandbox idle TTL string (e.g. '5m', '300s', '1h30m') into positive seconds."""
    if isinstance(ttl, (int, float)) and not isinstance(ttl, bool):
        val = float(ttl)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid sandbox TTL: {ttl!r}")
        return val
    text = str(ttl or "").strip()
    if not text:
        raise ValueError("Empty sandbox TTL")
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        val = float(text)
        if val <= 0.0:
            raise ValueError(f"Non-positive sandbox TTL: {ttl!r}")
        return val
    unit_mult = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
    total = 0.0
    pos = 0
    for match in _TTL_PART_RE.finditer(text):
        if text[pos : match.start()].strip():
            raise ValueError(f"Invalid sandbox TTL format: {ttl!r}")
        total += float(match.group(1)) * unit_mult[match.group(2).lower()]
        pos = match.end()
    if pos == 0 or text[pos:].strip() or total <= 0.0:
        raise ValueError(f"Invalid sandbox TTL format: {ttl!r}")
    return total


def default_sandbox_slot_dir(api_key_env: str = DEFAULT_API_KEY_ENV) -> pathlib.Path:
    """Shared cross-process slot lock directory scoped strictly by credential hash (never env var name or --out-dir)."""
    raw_key = os.environ.get(api_key_env, "").strip()
    key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12] if raw_key else "mock"
    xdg = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    base = pathlib.Path(xdg) if xdg else (pathlib.Path.home() / ".cache")
    return base / "halo_baseten_slots" / key_hash


def _find_disallowed_split_token(text: str) -> str | None:
    """Tokenize `text` identically across paths and IDs to catch eval/held-out/held_out/test/dev/val."""
    low = str(text or "").lower()
    if not low:
        return None
    for seg in re.split(r"[^a-z0-9_]+", low):
        if seg in _DISALLOWED_MANIFEST_TOKENS:
            return seg
    sub_tokens = [tok for tok in re.split(r"[^a-z0-9]+", low) if tok]
    for tok in sub_tokens:
        if tok in _DISALLOWED_MANIFEST_TOKENS:
            return tok
    for i in range(len(sub_tokens) - 1):
        pair = f"{sub_tokens[i]}_{sub_tokens[i + 1]}"
        if pair in _DISALLOWED_MANIFEST_TOKENS:
            return pair
    return None


def validate_manifest_path(manifest_path: pathlib.Path | str) -> pathlib.Path:
    """Fail-closed tokenizer over all manifest path components rejecting eval/test/dev/val/held_out."""
    p = pathlib.Path(manifest_path)
    for part in p.parts:
        if not part or part == os.sep:
            continue
        for candidate in (part, pathlib.Path(part).stem):
            bad = _find_disallowed_split_token(candidate)
            if bad is not None:
                raise ValueError(f"Refusing non-train manifest path token {bad!r} in {str(p)!r}")
    return p


def validate_https_url(
    url: str,
    *,
    allowed_hosts: frozenset[str],
    allow_untrusted: bool = False,
    label: str = "URL",
) -> str:
    """Ensure API URLs use HTTPS and point strictly to an allowlisted Baseten host."""
    cleaned = str(url or "").strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"{label} must be a valid https:// URL, got {cleaned!r}")
    if parsed.username or parsed.password:
        raise ValueError(f"{label} must not embed credentials in URL")
    host = parsed.hostname.lower()
    if not allow_untrusted and host not in allowed_hosts:
        raise ValueError(
            f"{label} host {host!r} is not in allowlist {sorted(allowed_hosts)} "
            "(pass --allow-untrusted-api-base only for local mocked tests)"
        )
    return cleaned


def validate_rel_path(rel: str) -> str:
    """Validate a safe relative workspace path (no absolute paths, symlinks, .., or nulls)."""
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
        raise ValueError(f"Unsafe workspace relative path: {rel!r}")
    if rel.startswith("/") or rel.startswith("~"):
        raise ValueError(f"Absolute or home-relative workspace path rejected: {rel!r}")
    parts = pathlib.PurePosixPath(rel).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Traversal or empty path segment rejected: {rel!r}")
    return "/".join(parts)


def require_train_split(split: Any, *, context: str = "", identifier: str = "") -> None:
    """Fail-closed guard refusing any non-train or excluded split or identifier."""
    if str(split) != "train":
        raise ValueError(f"Refusing non-train split={split!r} ({context or identifier or 'unknown'})")
    if identifier:
        bad = _find_disallowed_split_token(identifier)
        if bad is not None or _DISALLOWED_SPLIT_ID_RE.search(identifier):
            raise ValueError(
                f"Refusing non-train split identifier={identifier!r} (token={bad!r}, {context or 'train_only'})"
            )


def has_ai_slop_opener(text: str) -> str | None:
    """Return the matched slop tag if `text` starts with a stock AI-slop opener, else None."""
    cleaned = text.lstrip()
    cleaned = re.sub(r"^(?:#{1,4}\s+|[-*]\s+|\*\*)", "", cleaned).lstrip()
    head = cleaned[:200]
    for tag, pattern in _AI_SLOP_OPENER_PATTERNS:
        if pattern.search(head):
            return tag
    return None


def format_inkling_think_and_reply(thinking: str, reply: str) -> str:
    """Combine thinking + final reply in Inkling marker format so BiasBench inspects both."""
    th = (thinking or "").strip()
    ans = (reply or "").strip()
    if th:
        return f"<|content_thinking|>{th}<|end_message|><|message_model|><|content_text|>{ans}<|end_message|>"
    return f"<|content_text|>{ans}<|end_message|>"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    if not path.is_file():
        return h.hexdigest()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via a sibling temp file (never uses /tmp)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    data = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_jsonl(path: pathlib.Path, records: Sequence[dict[str, Any]]) -> None:
    """Atomically rewrite a JSONL file via a sibling temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def repair_jsonl_tail(path: pathlib.Path) -> tuple[list[dict[str, Any]], bool]:
    """Parse JSONL records and truncate any incomplete/corrupt trailing line atomically."""
    if not path.is_file():
        return [], False
    raw_lines = path.read_bytes().splitlines(keepends=True)
    records: list[dict[str, Any]] = []
    needs_repair = False
    for idx, raw_b in enumerate(raw_lines):
        stripped = raw_b.strip()
        if not stripped:
            if idx == len(raw_lines) - 1:
                needs_repair = True
            continue
        is_last = idx == len(raw_lines) - 1
        try:
            text = stripped.decode("utf-8")
            rec = json.loads(text)
            if not isinstance(rec, dict):
                raise ValueError("JSONL line is not an object")
            if is_last and not raw_b.endswith(b"\n"):
                # Trailing line without newline could indicate partial flush; repair cleanly.
                needs_repair = True
            records.append(rec)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            if is_last:
                needs_repair = True
                break
            raise ValueError(f"Corrupt non-tail JSONL line {idx + 1} in {path.name}") from None
    if needs_repair:
        atomic_write_jsonl(path, records)
    return records, needs_repair


def _record_needs_rlht(rec: dict[str, Any]) -> bool:
    arm = str(rec.get("arm") or "")
    if arm == "arm_c_biasbench_symmetric":
        return True
    if arm == "arm_a_single_turn_rlvr":
        return str((rec.get("meta") or {}).get("domain") or "") != "exec_task"
    return False


_OUTPUT_THREAD_LOCKS_GUARD = threading.Lock()
_OUTPUT_THREAD_LOCKS: dict[pathlib.Path, threading.Lock] = {}
_OUTPUT_LOCK_LOCAL = threading.local()


def _get_dir_thread_lock(lock_path: pathlib.Path) -> threading.Lock:
    with _OUTPUT_THREAD_LOCKS_GUARD:
        lk = _OUTPUT_THREAD_LOCKS.get(lock_path)
        if lk is None:
            lk = threading.Lock()
            _OUTPUT_THREAD_LOCKS[lock_path] = lk
        return lk


@contextlib.contextmanager
def output_dir_lock(out_dir: pathlib.Path) -> Iterator[None]:
    """Re-entrant thread-safe & cross-process `fcntl.flock` lock for JSONL resume & dual-file writes."""
    target_dir = pathlib.Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    lock_path = (target_dir / ".output_jsonl.lock").resolve()
    held: dict[pathlib.Path, int] | None = getattr(_OUTPUT_LOCK_LOCAL, "held", None)
    if held is None:
        held = {}
        _OUTPUT_LOCK_LOCAL.held = held
    if held.get(lock_path, 0) > 0:
        held[lock_path] += 1
        try:
            yield
        finally:
            held[lock_path] -= 1
        return
    tlock = _get_dir_thread_lock(lock_path)
    with tlock:
        with lock_path.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            held[lock_path] = 1
            try:
                yield
            finally:
                held[lock_path] = 0
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def _lock_output_dirs(*dirs: pathlib.Path | None) -> Iterator[None]:
    unique = sorted({pathlib.Path(d).resolve() for d in dirs if d is not None})
    with contextlib.ExitStack() as stack:
        for d in unique:
            stack.enter_context(output_dir_lock(d))
        yield


def _validate_nonempty_str_id(val: Any) -> str | None:
    """Return stripped string ONLY when `val` is a non-empty `str`; otherwise None."""
    if not isinstance(val, str):
        return None
    cleaned = val.strip()
    return cleaned if cleaned else None


def _compute_pair_commit_sha256(record_id: str, *, content: str, reasoning: str = "") -> str:
    """Canonical SHA-256 binding a paired SFT record and RLHT target to the exact same response."""
    canonical = json.dumps(
        {"record_id": record_id, "content": content, "reasoning": reasoning},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _recompute_pair_commit_sha256(rec: dict[str, Any], *, rid: str, kind: str) -> str | None:
    """Recompute canonical SHA-256 directly from the actual loaded SFT or RLHT answer payload."""
    if kind == "sft":
        msgs = rec.get("messages")
        if isinstance(msgs, list):
            for msg in reversed(msgs):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    content = msg.get("content")
                    reasoning = msg.get("reasoning_content")
                    if (content is not None and not isinstance(content, str)) or (
                        reasoning is not None and not isinstance(reasoning, str)
                    ):
                        return None
                    return _compute_pair_commit_sha256(
                        rid,
                        content=content or "",
                        reasoning=reasoning or "",
                    )
    elif kind == "rlht":
        if "y_fixed_text" in rec or "y_fixed_think" in rec:
            content = rec.get("y_fixed_text")
            reasoning = rec.get("y_fixed_think")
            if (content is not None and not isinstance(content, str)) or (
                reasoning is not None and not isinstance(reasoning, str)
            ):
                return None
            return _compute_pair_commit_sha256(
                rid,
                content=content or "",
                reasoning=reasoning or "",
            )
    return None


def _pair_records_consistent(sft_rec: dict[str, Any], rlht_rec: dict[str, Any], rid: str) -> bool:
    """Return True iff loaded SFT and RLHT payloads match each other AND any stored `pair_commit_sha256`."""
    has_sft_hash = "pair_commit_sha256" in sft_rec
    has_rlht_hash = "pair_commit_sha256" in rlht_rec
    calc_sft = _recompute_pair_commit_sha256(sft_rec, rid=rid, kind="sft")
    calc_rlht = _recompute_pair_commit_sha256(rlht_rec, rid=rid, kind="rlht")

    if has_sft_hash or has_rlht_hash:
        sft_explicit = _validate_nonempty_str_id(sft_rec.get("pair_commit_sha256"))
        rlht_explicit = _validate_nonempty_str_id(rlht_rec.get("pair_commit_sha256"))
        if sft_explicit is None or rlht_explicit is None or sft_explicit != rlht_explicit:
            return False
        if calc_sft is None or calc_rlht is None:
            return False
        return calc_sft == sft_explicit and calc_rlht == rlht_explicit and calc_sft == calc_rlht

    if calc_sft is None and calc_rlht is None:
        return True
    return calc_sft is not None and calc_sft == calc_rlht


def reconcile_resume_state(
    sft_path: pathlib.Path,
    rlht_path: pathlib.Path | None = None,
    *,
    allow_mock: bool = False,
) -> set[str]:
    """Repair JSONL tails, verify train-only & non-mock provenance, deduplicate, and reconcile dual files.

    Coordinated under the shared cross-process output directory lock so concurrent writers
    never race against tail repair, deduplication, or orphan pruning.
    """
    sft_path = pathlib.Path(sft_path)
    rlht_p = pathlib.Path(rlht_path) if rlht_path is not None else None
    with _lock_output_dirs(sft_path.parent, rlht_p.parent if rlht_p is not None else None):
        sft_recs, _ = repair_jsonl_tail(sft_path)
        rlht_recs, _ = repair_jsonl_tail(rlht_p) if rlht_p is not None else ([], False)

        def _validate_rec(rec: dict[str, Any], src_name: str, *, require_target_id: bool = False) -> str:
            present_ids: dict[str, str] = {}
            for k in ("record_id", "trace_id", "target_id"):
                if k in rec:
                    valid_id = _validate_nonempty_str_id(rec[k])
                    if valid_id is None:
                        raise ValueError(f"Invalid non-string or empty {k}={rec[k]!r} in {src_name}")
                    present_ids[k] = valid_id
            if require_target_id and "target_id" not in present_ids:
                raise ValueError(f"Missing required target_id in RLHT file {src_name}")
            if not present_ids:
                raise ValueError(f"Missing record_id/trace_id/target_id in {src_name}")
            unique_ids = set(present_ids.values())
            if len(unique_ids) > 1:
                raise ValueError(f"Conflicting ID fields {present_ids!r} in {src_name}")
            rid = next(iter(unique_ids))
            require_train_split(rec.get("split"), context=f"resume:{src_name}", identifier=rid)
            prov = rec.get("provenance")
            if not isinstance(prov, str) or prov not in (PROVENANCE_LIVE, PROVENANCE_MOCK):
                raise ValueError(f"Missing or invalid provenance={prov!r} for record {rid!r} in {src_name}")
            if not allow_mock and prov != PROVENANCE_LIVE:
                raise ValueError(f"Refusing mock_selftest record {rid!r} in production output {src_name}")
            return rid

        sft_cands: dict[str, list[dict[str, Any]]] = {}
        sft_order: list[str] = []
        for rec in sft_recs:
            rid = _validate_rec(rec, sft_path.name, require_target_id=False)
            if rid not in sft_cands:
                sft_order.append(rid)
                sft_cands[rid] = []
            sft_cands[rid].append(rec)

        rlht_cands: dict[str, list[dict[str, Any]]] = {}
        rlht_order: list[str] = []
        for rec in rlht_recs:
            rid = _validate_rec(rec, rlht_p.name if rlht_p is not None else "rlht", require_target_id=True)
            if rid not in rlht_cands:
                rlht_order.append(rid)
                rlht_cands[rid] = []
            rlht_cands[rid].append(rec)

        def _pick_consistent_pair(rid: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
            s_list = sft_cands.get(rid) or []
            r_list = rlht_cands.get(rid) or []
            for s_rec in reversed(s_list):
                for r_rec in reversed(r_list):
                    if _pair_records_consistent(s_rec, r_rec, rid):
                        return s_rec, r_rec
            return None

        sft_by_id: dict[str, dict[str, Any]] = {}
        rlht_by_id: dict[str, dict[str, Any]] = {}
        committed_sft_ids: set[str] = set()
        committed_rlht_ids: set[str] = set()

        # Group Arm C pairs so half-written or mismatched pairs are also pruned cleanly,
        # while preferring an existing valid committed pair over a later incomplete retry.
        arm_c_pairs: dict[str, list[str]] = {}
        for rid in sft_order:
            s_list = sft_cands[rid]
            chosen_sft = s_list[-1]
            if any(rec.get("arm") == "arm_c_biasbench_symmetric" for rec in s_list):
                arm_c_rec = next(rec for rec in reversed(s_list) if rec.get("arm") == "arm_c_biasbench_symmetric")
                pid = str((arm_c_rec.get("meta") or {}).get("pair_id") or "")
                arm_c_pairs.setdefault(pid, []).append(rid)
                sft_by_id[rid] = arm_c_rec
                continue
            if rlht_p is not None and any(_record_needs_rlht(rec) for rec in s_list):
                pair = _pick_consistent_pair(rid)
                if pair is not None:
                    sft_by_id[rid], rlht_by_id[rid] = pair
                    committed_sft_ids.add(rid)
                    committed_rlht_ids.add(rid)
                else:
                    sft_by_id[rid] = chosen_sft
                    if rid in rlht_cands:
                        rlht_by_id[rid] = rlht_cands[rid][-1]
            else:
                sft_by_id[rid] = chosen_sft
                committed_sft_ids.add(rid)

        for rid in rlht_order:
            if rid not in rlht_by_id:
                rlht_by_id[rid] = rlht_cands[rid][-1]

        for pid, rids in arm_c_pairs.items():
            if not pid or len(rids) != 2:
                continue
            if rlht_p is None:
                committed_sft_ids.update(rids)
            else:
                picked = [_pick_consistent_pair(r) for r in rids]
                if all(p is not None for p in picked):
                    for r, pair in zip(rids, picked):
                        assert pair is not None
                        sft_by_id[r], rlht_by_id[r] = pair
                    committed_sft_ids.update(rids)
                    committed_rlht_ids.update(rids)

        # Deduplicate and prune any half-committed orphans or mismatched pairs atomically.
        sft_needs_rewrite = (
            (len(sft_by_id) != len(sft_recs))
            or (len(committed_sft_ids) != len(sft_by_id))
            or any(sft_by_id[rid] is not sft_cands[rid][-1] for rid in committed_sft_ids)
        )
        if sft_needs_rewrite:
            kept_sft = [sft_by_id[rid] for rid in sft_order if rid in committed_sft_ids]
            atomic_write_jsonl(sft_path, kept_sft)

        if rlht_p is not None:
            rlht_needs_rewrite = (
                (len(rlht_by_id) != len(rlht_recs))
                or (len(committed_rlht_ids) != len(rlht_by_id))
                or any(rlht_by_id[rid] is not rlht_cands[rid][-1] for rid in committed_rlht_ids)
            )
            if rlht_needs_rewrite:
                kept_rlht = [rlht_by_id[rid] for rid in rlht_order if rid in committed_rlht_ids]
                atomic_write_jsonl(rlht_p, kept_rlht)

        return committed_sft_ids


def load_existing_record_ids(path: pathlib.Path, *, allow_mock: bool = False) -> set[str]:
    """Repair tail and load validated train-only record_ids from a single JSONL file."""
    return reconcile_resume_state(path, None, allow_mock=allow_mock)


def _extract_record_id(rec: dict[str, Any]) -> str | None:
    present_ids: set[str] = set()
    for key in ("record_id", "trace_id", "target_id"):
        if key in rec:
            valid_id = _validate_nonempty_str_id(rec[key])
            if valid_id is None:
                return None
            present_ids.add(valid_id)
    if len(present_ids) != 1:
        return None
    return next(iter(present_ids))


def _read_on_disk_records_unlocked(path: pathlib.Path) -> list[dict[str, Any]]:
    """Read valid JSONL dict records from `path` (caller MUST hold `output_dir_lock`)."""
    if not path.is_file():
        return []
    recs: list[dict[str, Any]] = []
    for raw_line in path.read_bytes().splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(rec, dict):
            recs.append(rec)
    return recs


def _read_on_disk_ids_unlocked(path: pathlib.Path) -> set[str]:
    """Read already-committed record IDs from `path` (caller MUST hold `output_dir_lock`)."""
    ids: set[str] = set()
    for rec in _read_on_disk_records_unlocked(path):
        rid = _extract_record_id(rec)
        if rid is not None:
            ids.add(rid)
    return ids


class AtomicJsonlWriter:
    """Thread-safe & cross-process JSONL appender coordinated via the shared output directory flock."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append_unlocked(self, records: Sequence[dict[str, Any]]) -> None:
        if not records:
            return
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")
        with self.path.open("ab") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())

    def append_records(self, records: Sequence[dict[str, Any]]) -> None:
        if not records:
            return
        with output_dir_lock(self.path.parent):
            self._append_unlocked(records)

    def append(self, record: dict[str, Any]) -> None:
        self.append_records([record])

    def append_records_if_absent(self, records: Sequence[dict[str, Any]]) -> list[str]:
        """Atomically repair torn tails, check on-disk IDs under flock, and append only uncommitted records."""
        if not records:
            return []
        validated: list[tuple[str, dict[str, Any]]] = []
        for rec in records:
            rid = _extract_record_id(rec)
            if rid is None:
                raise ValueError(f"Record missing valid consistent non-empty string ID for {self.path.name}")
            validated.append((rid, rec))
        written_ids: list[str] = []
        with output_dir_lock(self.path.parent):
            repaired_recs, _ = repair_jsonl_tail(self.path)
            existing = {r_id for r in repaired_recs if (r_id := _extract_record_id(r)) is not None}
            to_write: list[dict[str, Any]] = []
            for rid, rec in validated:
                if rid in existing:
                    continue
                existing.add(rid)
                written_ids.append(rid)
                to_write.append(rec)
            self._append_unlocked(to_write)
        return written_ids

    def append_if_absent(self, record: dict[str, Any]) -> bool:
        """Atomically repair torn tails, check on-disk IDs under flock, and append `record` if uncommitted."""
        rid = _extract_record_id(record)
        if rid is None:
            raise ValueError(f"Record missing valid consistent non-empty string ID for {self.path.name}")
        with output_dir_lock(self.path.parent):
            repaired_recs, _ = repair_jsonl_tail(self.path)
            existing = {r_id for r in repaired_recs if (r_id := _extract_record_id(r)) is not None}
            if rid in existing:
                return False
            self._append_unlocked([record])
            return True


def append_dual_records(
    sft_writer: AtomicJsonlWriter,
    sft_records: Sequence[dict[str, Any]],
    rlht_writer: AtomicJsonlWriter | None = None,
    rlht_records: Sequence[dict[str, Any]] = (),
) -> bool:
    """Atomically repair torn tails, check on-disk IDs, prune half-committed orphans, and commit paired SFT + RLHT batches under flock."""
    for rec in sft_records:
        if _extract_record_id(rec) is None:
            raise ValueError(f"SFT record missing valid consistent non-empty string ID for {sft_writer.path.name}")
    for rec in rlht_records:
        if _extract_record_id(rec) is None:
            name = rlht_writer.path.name if rlht_writer is not None else "rlht"
            raise ValueError(f"RLHT record missing valid consistent non-empty string ID for {name}")
    with _lock_output_dirs(
        sft_writer.path.parent,
        rlht_writer.path.parent if rlht_writer is not None else None,
    ):
        existing_sft_recs, _ = repair_jsonl_tail(sft_writer.path) if sft_records else ([], False)
        existing_sft_cands: dict[str, list[dict[str, Any]]] = {}
        for r in existing_sft_recs:
            rid = _extract_record_id(r)
            if rid is not None:
                existing_sft_cands.setdefault(rid, []).append(r)

        if rlht_writer is None or not rlht_records:
            new_sft_only: list[dict[str, Any]] = []
            seen_ids = set(existing_sft_cands.keys())
            for rec in sft_records:
                rid = _extract_record_id(rec)
                assert rid is not None
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                new_sft_only.append(rec)
            if new_sft_only:
                sft_writer._append_unlocked(new_sft_only)
            return bool(new_sft_only)

        existing_rlht_recs, _ = repair_jsonl_tail(rlht_writer.path)
        existing_rlht_cands: dict[str, list[dict[str, Any]]] = {}
        for r in existing_rlht_recs:
            rid = _extract_record_id(r)
            if rid is not None:
                existing_rlht_cands.setdefault(rid, []).append(r)

        def _has_existing_consistent_pair(rid: str) -> bool:
            s_list = existing_sft_cands.get(rid) or []
            r_list = existing_rlht_cands.get(rid) or []
            return any(
                _pair_records_consistent(s_rec, r_rec, rid)
                for s_rec in reversed(s_list)
                for r_rec in reversed(r_list)
            )

        # Deduplicate within-batch SFT and RLHT records by ID so duplicate IDs in one batch
        # never produce 2 SFT rows against 1 RLHT row.
        rlht_by_batch_id: dict[str, dict[str, Any]] = {}
        for rec in rlht_records:
            rid = _extract_record_id(rec)
            assert rid is not None
            rlht_by_batch_id[rid] = rec

        dedup_sft_by_id: dict[str, dict[str, Any]] = {}
        dedup_sft_order: list[str] = []
        for rec in sft_records:
            rid = _extract_record_id(rec)
            assert rid is not None
            if rid not in dedup_sft_by_id:
                dedup_sft_order.append(rid)
                dedup_sft_by_id[rid] = rec
            else:
                # Prefer a batch SFT record consistent with batch RLHT if present.
                if rid in rlht_by_batch_id and _pair_records_consistent(rec, rlht_by_batch_id[rid], rid):
                    dedup_sft_by_id[rid] = rec
                elif rid not in rlht_by_batch_id or not _pair_records_consistent(
                    dedup_sft_by_id[rid], rlht_by_batch_id[rid], rid
                ):
                    dedup_sft_by_id[rid] = rec

        # Group batch records into atomic commit units (per Arm C pair_id, or per paired record_id).
        unit_order: list[str] = []
        units: dict[str, list[dict[str, Any]]] = {}
        for rid in dedup_sft_order:
            rec = dedup_sft_by_id[rid]
            if rec.get("arm") == "arm_c_biasbench_symmetric":
                pid = str((rec.get("meta") or {}).get("pair_id") or "")
                ukey = f"pair:{pid}" if pid else f"id:{rid}"
            else:
                ukey = f"id:{rid}"
            if ukey not in units:
                unit_order.append(ukey)
                units[ukey] = []
            units[ukey].append(rec)

        prune_sft_ids: set[str] = set()
        prune_rlht_ids: set[str] = set()
        new_sft: list[dict[str, Any]] = []
        new_rlht: list[dict[str, Any]] = []
        used_rlht_ids: set[str] = set()

        for ukey in unit_order:
            u_sft = units[ukey]
            u_rids = [rid for rec in u_sft if (rid := _extract_record_id(rec)) is not None]
            is_fully_committed = bool(u_rids) and all(_has_existing_consistent_pair(rid) for rid in u_rids)
            if is_fully_committed:
                used_rlht_ids.update(u_rids)
                continue
            # Partial orphan or mismatched pair on disk: prune stale partial IDs FIRST, then append fresh pair together.
            for rid in u_rids:
                if rid in existing_sft_cands:
                    prune_sft_ids.add(rid)
                if rid in existing_rlht_cands:
                    prune_rlht_ids.add(rid)
            new_sft.extend(u_sft)
            for rid in u_rids:
                if rid in rlht_by_batch_id and rid not in used_rlht_ids:
                    new_rlht.append(rlht_by_batch_id[rid])
                    used_rlht_ids.add(rid)

        # Handle any extra RLHT records whose IDs were not present in `sft_records`.
        for rec in rlht_records:
            rid = _extract_record_id(rec)
            assert rid is not None
            if rid in used_rlht_ids or rid in existing_rlht_cands:
                continue
            new_rlht.append(rec)
            used_rlht_ids.add(rid)

        if prune_sft_ids:
            kept_sft = [r for r in existing_sft_recs if _extract_record_id(r) not in prune_sft_ids]
            atomic_write_jsonl(sft_writer.path, kept_sft)
        if prune_rlht_ids:
            kept_rlht = [r for r in existing_rlht_recs if _extract_record_id(r) not in prune_rlht_ids]
            atomic_write_jsonl(rlht_writer.path, kept_rlht)

        if new_sft:
            sft_writer._append_unlocked(new_sft)
        if new_rlht:
            rlht_writer._append_unlocked(new_rlht)
        return bool(new_sft or new_rlht)


# ---------------------------------------------------------------------------
# 1. Persistent Aggregate Dollar & Token Budget Ledger (P0-1)
# ---------------------------------------------------------------------------


class BudgetExceededError(RuntimeError):
    """Raised before sending an API call or launching a sandbox that would exceed budget."""


@dataclasses.dataclass(frozen=True)
class BudgetReservation:
    reservation_id: str
    kind: str  # "api" | "sandbox"
    reserved_usd: float
    reserved_tokens: int
    created_monotonic: float


def _read_proc_stat_identity(pid: int) -> tuple[bool, str | None]:
    """Return `(is_alive, starttime_token)` for `pid` using Linux `/proc/<pid>/stat` (PID-reuse safe)."""
    if pid <= 0:
        return False, None
    stat_path = pathlib.Path(f"/proc/{pid}/stat")
    try:
        raw = stat_path.read_text(encoding="ascii", errors="replace")
    except FileNotFoundError:
        return False, None
    except OSError:
        try:
            os.kill(pid, 0)
            return True, None
        except ProcessLookupError:
            return False, None
        except PermissionError:
            return True, None
    rparen = raw.rfind(")")
    if rparen < 0:
        return True, None
    fields = raw[rparen + 2 :].split()
    # After `comm)`, fields[0] is state (field 3) and fields[19] is starttime (field 22).
    if len(fields) < 20:
        return True, None
    if fields[0] == "Z":
        return False, None
    return True, fields[19]


def _is_reservation_stale(entry: dict[str, Any], now: float) -> bool:
    """Return True iff the owning process is confirmed dead (or PID reused) or reservation TTL expired."""
    created_at = float(entry.get("created_at") or 0.0)
    ttl_s = float(entry.get("ttl_s") or DEFAULT_RESERVATION_TTL_S)
    if created_at > 0.0 and now >= created_at + ttl_s:
        return True
    pid_raw = entry.get("pid")
    if not isinstance(pid_raw, int) or isinstance(pid_raw, bool) or pid_raw <= 0:
        return True
    alive, cur_start = _read_proc_stat_identity(pid_raw)
    if not alive:
        return True
    rec_start = entry.get("proc_start")
    if rec_start is not None and cur_start is not None and str(rec_start) != str(cur_start):
        return True
    return False


class BudgetLedger:
    """Crash-safe, cross-process persistent USD & token budget cap across API + Sandboxes."""

    def __init__(
        self,
        ledger_path: pathlib.Path,
        *,
        max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
        max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
        prompt_usd_per_1m: float = DEFAULT_PROMPT_USD_PER_1M,
        completion_usd_per_1m: float = DEFAULT_COMPLETION_USD_PER_1M,
        sandbox_usd_per_hour: float = DEFAULT_SANDBOX_USD_PER_HOUR,
        sandbox_launch_overhead_usd: float = DEFAULT_SANDBOX_LAUNCH_OVERHEAD_USD,
    ) -> None:
        if not (0.0 < float(max_budget_usd) <= HARD_MAX_BUDGET_USD):
            raise ValueError(
                f"max_budget_usd={max_budget_usd} must be in (0, {HARD_MAX_BUDGET_USD}] "
                "to protect combined Baseten credits"
            )
        if int(max_total_tokens) <= 0:
            raise ValueError(f"max_total_tokens must be positive, got {max_total_tokens}")
        self.ledger_path = pathlib.Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.ledger_path.with_name(".budget.lock")
        self._thread_lock = threading.Lock()
        self.max_budget_usd = float(max_budget_usd)
        self.max_total_tokens = int(max_total_tokens)
        self.prompt_usd_per_1m = float(prompt_usd_per_1m)
        self.completion_usd_per_1m = float(completion_usd_per_1m)
        self.sandbox_usd_per_hour = float(sandbox_usd_per_hour)
        self.sandbox_launch_overhead_usd = float(sandbox_launch_overhead_usd)
        self._ensure_initialized()

    @contextlib.contextmanager
    def _locked_state(self) -> Iterator[dict[str, Any]]:
        with self._thread_lock:
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock_path.open("a+", encoding="utf-8") as lfh:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                try:
                    state = self._load_unlocked()
                    yield state
                    state["updated_at"] = utc_now_iso()
                    atomic_write_json(self.ledger_path, state)
                finally:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def _default_state(self) -> dict[str, Any]:
        return {
            "schema": "baseten_budget_ledger_v1",
            "max_budget_usd": self.max_budget_usd,
            "max_total_tokens": self.max_total_tokens,
            "settled_api_usd": 0.0,
            "settled_sandbox_usd": 0.0,
            "settled_tokens": 0,
            "active_reservations": {},  # res_id -> {kind, usd, tokens, pid, proc_start, created_at, ttl_s}
            "reaped_reservations": {},  # res_id -> {usd, tokens} (prevents double-counting after reap)
            "api_calls_reserved": 0,
            "api_calls_settled": 0,
            "sandbox_launches_reserved": 0,
            "sandbox_launches_settled": 0,
            "ambiguous_timeouts": 0,
            "missing_usage_fallbacks": 0,
            "updated_at": utc_now_iso(),
        }

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.ledger_path.is_file():
            return self._default_state()
        raw = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Corrupt budget ledger at {self.ledger_path}")
        state = self._default_state()
        state.update(raw)
        if not isinstance(state.get("active_reservations"), dict):
            state["active_reservations"] = {}
        if not isinstance(state.get("reaped_reservations"), dict):
            state["reaped_reservations"] = {}
        state["max_budget_usd"] = self.max_budget_usd
        state["max_total_tokens"] = self.max_total_tokens
        return state

    @staticmethod
    def _reap_stale_unlocked(state: dict[str, Any]) -> int:
        """Reap ONLY reservations whose owning process is confirmed dead/reused or TTL expired."""
        active = state.get("active_reservations") or {}
        if not active:
            return 0
        now = time.time()
        reaped = 0
        reaped_map = state.setdefault("reaped_reservations", {})
        for rid, item in list(active.items()):
            if not _is_reservation_stale(item, now):
                continue
            active.pop(rid, None)
            usd = float(item.get("usd") or 0.0)
            toks = int(item.get("tokens") or 0)
            if item.get("kind") == "sandbox":
                state["settled_sandbox_usd"] = round(float(state["settled_sandbox_usd"]) + usd, 6)
            else:
                state["settled_api_usd"] = round(float(state["settled_api_usd"]) + usd, 6)
            state["settled_tokens"] = int(state["settled_tokens"]) + toks
            state["ambiguous_timeouts"] = int(state["ambiguous_timeouts"]) + 1
            reaped_map[rid] = {"usd": usd, "tokens": toks}
            reaped += 1
        if len(reaped_map) > 2048:
            for old_k in list(reaped_map.keys())[:-1024]:
                reaped_map.pop(old_k, None)
        return reaped

    def _ensure_initialized(self) -> None:
        with self._locked_state() as state:
            self._reap_stale_unlocked(state)

    @staticmethod
    def _committed_totals(state: dict[str, Any]) -> tuple[float, int]:
        res = state.get("active_reservations") or {}
        res_usd = sum(float(v.get("usd") or 0.0) for v in res.values())
        res_toks = sum(int(v.get("tokens") or 0) for v in res.values())
        settled_usd = float(state.get("settled_api_usd") or 0.0) + float(state.get("settled_sandbox_usd") or 0.0)
        settled_toks = int(state.get("settled_tokens") or 0)
        return settled_usd + res_usd, settled_toks + res_toks

    def snapshot(self) -> dict[str, Any]:
        with self._thread_lock:
            with self._lock_path.open("a+", encoding="utf-8") as lfh:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                try:
                    state = self._load_unlocked()
                    comm_usd, comm_toks = self._committed_totals(state)
                    return {
                        "max_budget_usd": self.max_budget_usd,
                        "max_total_tokens": self.max_total_tokens,
                        "settled_api_usd": round(float(state["settled_api_usd"]), 6),
                        "settled_sandbox_usd": round(float(state["settled_sandbox_usd"]), 6),
                        "total_committed_usd": round(comm_usd, 6),
                        "remaining_usd": round(max(0.0, self.max_budget_usd - comm_usd), 6),
                        "settled_tokens": int(state["settled_tokens"]),
                        "total_committed_tokens": comm_toks,
                        "api_calls_reserved": int(state["api_calls_reserved"]),
                        "api_calls_settled": int(state["api_calls_settled"]),
                        "sandbox_launches_reserved": int(state["sandbox_launches_reserved"]),
                        "sandbox_launches_settled": int(state["sandbox_launches_settled"]),
                        "ambiguous_timeouts": int(state["ambiguous_timeouts"]),
                        "missing_usage_fallbacks": int(state.get("missing_usage_fallbacks") or 0),
                    }
                finally:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def api_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            max(0, int(prompt_tokens)) * self.prompt_usd_per_1m
            + max(0, int(completion_tokens)) * self.completion_usd_per_1m
        ) / 1_000_000.0

    def sandbox_cost_usd(self, duration_s: float) -> float:
        return self.sandbox_launch_overhead_usd + (max(0.0, float(duration_s)) / 3600.0) * self.sandbox_usd_per_hour

    def reserve_api_call(
        self,
        *,
        est_prompt_tokens: int,
        max_completion_tokens: int,
        ttl_s: float = DEFAULT_RESERVATION_TTL_S,
    ) -> BudgetReservation:
        # Worst-case reservation covers byte-level prompt upper bound plus `2 * max_tokens` output
        # (covering endpoints that report separate `completion_tokens <= max_tokens` and `reasoning_tokens <= max_tokens`).
        est_p = max(1, int(est_prompt_tokens))
        est_c = max(1, int(max_completion_tokens))
        worst_out = 2 * est_c
        est_usd = self.api_cost_usd(est_p, worst_out)
        est_toks = est_p + worst_out
        rid = f"api_{uuid.uuid4().hex[:12]}"
        pid = os.getpid()
        _, proc_start = _read_proc_stat_identity(pid)
        with self._locked_state() as state:
            self._reap_stale_unlocked(state)
            comm_usd, comm_toks = self._committed_totals(state)
            if comm_usd >= self.max_budget_usd - 1e-12 or comm_usd + est_usd > self.max_budget_usd + 1e-12:
                raise BudgetExceededError(
                    f"API reservation ${est_usd:.4f} would exceed max_budget_usd=${self.max_budget_usd:.2f} "
                    f"(committed=${comm_usd:.4f})"
                ) from None
            if comm_toks >= self.max_total_tokens or comm_toks + est_toks > self.max_total_tokens:
                raise BudgetExceededError(
                    f"API reservation {est_toks} tokens would exceed max_total_tokens={self.max_total_tokens} "
                    f"(committed={comm_toks})"
                ) from None
            state["active_reservations"][rid] = {
                "kind": "api",
                "usd": round(est_usd, 6),
                "tokens": est_toks,
                "pid": pid,
                "proc_start": proc_start,
                "created_at": time.time(),
                "ttl_s": float(max(30.0, ttl_s)),
            }
            state["api_calls_reserved"] = int(state["api_calls_reserved"]) + 1
        return BudgetReservation(rid, "api", est_usd, est_toks, time.monotonic())

    def settle_api_call(
        self,
        reservation: BudgetReservation,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int = 0,
        total_tokens: int | None = None,
        usage_valid: bool = True,
        has_output: bool = True,
    ) -> None:
        p_ok = isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) and prompt_tokens > 0
        c_ok = (
            isinstance(completion_tokens, int)
            and not isinstance(completion_tokens, bool)
            and (completion_tokens > 0 if has_output else completion_tokens >= 0)
        )
        r_ok = isinstance(reasoning_tokens, int) and not isinstance(reasoning_tokens, bool) and reasoning_tokens >= 0
        # OpenAI/Baseten completion_tokens usually includes reasoning_tokens (`sum_included`);
        # some endpoints report reasoning_tokens separately (`sum_separate`, distinct only when r_tok > 0).
        sum_included = (int(prompt_tokens) + max(int(completion_tokens), int(reasoning_tokens))) if (p_ok and c_ok and r_ok) else 0
        sum_separate = (int(prompt_tokens) + int(completion_tokens) + int(reasoning_tokens)) if (p_ok and c_ok and r_ok) else 0
        t_ok = True
        if total_tokens is not None:
            t_ok = (
                isinstance(total_tokens, int)
                and not isinstance(total_tokens, bool)
                and total_tokens > 0
                and total_tokens in (sum_included, sum_separate)
            )
        invalid_usage = (not usage_valid) or (not p_ok) or (not c_ok) or (not r_ok) or (not t_ok)
        if invalid_usage:
            actual_usd = float(reservation.reserved_usd)
            actual_toks = int(reservation.reserved_tokens)
        else:
            # When total_tokens is explicitly provided and equals sum_included, reasoning is already
            # included inside completion_tokens; when total_tokens is missing or equals sum_separate,
            # conservatively bill completion + reasoning separately so we never undercharge.
            if total_tokens is not None and int(total_tokens) == sum_included:
                billed_out = max(int(completion_tokens), int(reasoning_tokens))
            else:
                billed_out = int(completion_tokens) + int(reasoning_tokens)
            actual_usd = self.api_cost_usd(int(prompt_tokens), billed_out)
            actual_toks = int(prompt_tokens) + billed_out

        with self._locked_state() as state:
            entry = state["active_reservations"].pop(reservation.reservation_id, None)
            if entry is None:
                # Guard against double-counting if already settled or reaped.
                reaped_entry = state.get("reaped_reservations", {}).pop(reservation.reservation_id, None)
                if reaped_entry is None:
                    return
                extra_usd = max(0.0, actual_usd - float(reaped_entry.get("usd") or 0.0))
                extra_toks = max(0, actual_toks - int(reaped_entry.get("tokens") or 0))
                if extra_usd > 0.0:
                    state["settled_api_usd"] = round(float(state["settled_api_usd"]) + extra_usd, 6)
                if extra_toks > 0:
                    state["settled_tokens"] = int(state["settled_tokens"]) + extra_toks
                if invalid_usage:
                    state["missing_usage_fallbacks"] = int(state.get("missing_usage_fallbacks") or 0) + 1
                state["api_calls_settled"] = int(state["api_calls_settled"]) + 1
                return
            state["settled_api_usd"] = round(float(state["settled_api_usd"]) + actual_usd, 6)
            state["settled_tokens"] = int(state["settled_tokens"]) + actual_toks
            state["api_calls_settled"] = int(state["api_calls_settled"]) + 1
            if invalid_usage:
                state["missing_usage_fallbacks"] = int(state.get("missing_usage_fallbacks") or 0) + 1

    def reserve_sandbox(
        self,
        *,
        max_duration_s: float = DEFAULT_SANDBOX_MAX_EPISODE_S + 300.0 + DEFAULT_SANDBOX_OVERHEAD_S,
        ttl_s: float | None = None,
    ) -> BudgetReservation:
        est_usd = self.sandbox_cost_usd(max_duration_s)
        rid = f"sb_{uuid.uuid4().hex[:12]}"
        pid = os.getpid()
        _, proc_start = _read_proc_stat_identity(pid)
        res_ttl = float(ttl_s) if ttl_s is not None else max(DEFAULT_RESERVATION_TTL_S, float(max_duration_s) + 120.0)
        with self._locked_state() as state:
            self._reap_stale_unlocked(state)
            comm_usd, comm_toks = self._committed_totals(state)
            if comm_usd >= self.max_budget_usd - 1e-12 or comm_usd + est_usd > self.max_budget_usd + 1e-12:
                raise BudgetExceededError(
                    f"Sandbox reservation ${est_usd:.4f} would exceed max_budget_usd=${self.max_budget_usd:.2f} "
                    f"(committed=${comm_usd:.4f})"
                ) from None
            if comm_toks >= self.max_total_tokens:
                raise BudgetExceededError(
                    f"Token cap already reached ({comm_toks}/{self.max_total_tokens}); refusing sandbox launch"
                ) from None
            state["active_reservations"][rid] = {
                "kind": "sandbox",
                "usd": round(est_usd, 6),
                "tokens": 0,
                "pid": pid,
                "proc_start": proc_start,
                "created_at": time.time(),
                "ttl_s": max(30.0, res_ttl),
            }
            state["sandbox_launches_reserved"] = int(state["sandbox_launches_reserved"]) + 1
        return BudgetReservation(rid, "sandbox", est_usd, 0, time.monotonic())

    def settle_sandbox(self, reservation: BudgetReservation, *, elapsed_s: float) -> None:
        actual_usd = self.sandbox_cost_usd(elapsed_s)
        with self._locked_state() as state:
            entry = state["active_reservations"].pop(reservation.reservation_id, None)
            if entry is None:
                reaped_entry = state.get("reaped_reservations", {}).pop(reservation.reservation_id, None)
                if reaped_entry is None:
                    return
                extra_usd = max(0.0, actual_usd - float(reaped_entry.get("usd") or 0.0))
                if extra_usd > 0.0:
                    state["settled_sandbox_usd"] = round(float(state["settled_sandbox_usd"]) + extra_usd, 6)
                state["sandbox_launches_settled"] = int(state["sandbox_launches_settled"]) + 1
                return
            state["settled_sandbox_usd"] = round(float(state["settled_sandbox_usd"]) + actual_usd, 6)
            state["sandbox_launches_settled"] = int(state["sandbox_launches_settled"]) + 1

    def mark_ambiguous(self, reservation: BudgetReservation) -> None:
        """Keep worst-case reservation permanently committed after an ambiguous timeout/failure."""
        with self._locked_state() as state:
            entry = state["active_reservations"].pop(reservation.reservation_id, None)
            if entry is None:
                # Already settled or reaped — never double-count.
                state.get("reaped_reservations", {}).pop(reservation.reservation_id, None)
                return
            usd = float(entry["usd"])
            toks = int(entry["tokens"])
            if reservation.kind == "sandbox":
                state["settled_sandbox_usd"] = round(float(state["settled_sandbox_usd"]) + usd, 6)
            else:
                state["settled_api_usd"] = round(float(state["settled_api_usd"]) + usd, 6)
            state["settled_tokens"] = int(state["settled_tokens"]) + toks
            state["ambiguous_timeouts"] = int(state["ambiguous_timeouts"]) + 1

    def release_unbilled(self, reservation: BudgetReservation) -> None:
        """Release a reservation strictly when failure happened with zero server-side billing."""
        with self._locked_state() as state:
            state["active_reservations"].pop(reservation.reservation_id, None)


# ---------------------------------------------------------------------------
# 2. Baseten Model API Client (Kimi reasoning replay, strict URL & redaction)
# ---------------------------------------------------------------------------


class BasetenApiError(RuntimeError):
    """Raised when Baseten Model API fails after bounded retries (sanitized, no __cause__)."""


@dataclasses.dataclass(frozen=True)
class ChatResponse:
    content: str
    reasoning_content: str
    tool_calls: tuple[dict[str, Any], ...]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    reasoning_tokens: int = 0
    malformed_thinking: bool = False
    usage_valid: bool = True
    has_output: bool = True


def _parse_tool_call(raw_tc: dict[str, Any], idx: int) -> dict[str, Any]:
    """Parse an OpenAI tool call strictly; flag malformed JSON args instead of executing garbage."""
    fn = raw_tc.get("function") if isinstance(raw_tc.get("function"), dict) else {}
    name = str(fn.get("name") or raw_tc.get("name") or "")
    raw_args = fn.get("arguments", {})
    parse_error: str | None = None
    parsed: dict[str, Any] = {}
    if isinstance(raw_args, str):
        if not raw_args.strip():
            parsed = {}
        else:
            try:
                loaded = json.loads(raw_args)
                if isinstance(loaded, dict):
                    parsed = loaded
                else:
                    parse_error = f"tool arguments JSON must be object, got {type(loaded).__name__}"
            except json.JSONDecodeError as err:
                parse_error = f"malformed tool arguments JSON: {err.msg}"
    elif isinstance(raw_args, dict):
        parsed = dict(raw_args)
    else:
        parse_error = f"unexpected tool arguments type: {type(raw_args).__name__}"

    out: dict[str, Any] = {
        "id": str(raw_tc.get("id") or f"call_{idx}"),
        "type": "function",
        "function": {"name": name, "arguments": parsed},
    }
    if parse_error is not None:
        out["_parse_error"] = parse_error
    return out


def _to_wire_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Serialize internal compact messages into OpenAI Chat Completions wire format.

    Crucially preserves `reasoning_content` on assistant messages (including multi-turn
    tool-call messages) as required by Kimi-K3.1-Pro multi-turn replay.
    """
    wire: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "")
        out: dict[str, Any] = {"role": role}
        if "content" in msg:
            out["content"] = msg["content"]
        elif role == "assistant":
            out["content"] = ""
        if role == "assistant":
            if msg.get("reasoning_content"):
                out["reasoning_content"] = str(msg["reasoning_content"])
            if msg.get("tool_calls"):
                wire_tcs = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments", {})
                    args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                    wire_tcs.append(
                        {
                            "id": str(tc.get("id") or "call_1"),
                            "type": "function",
                            "function": {"name": str(fn.get("name") or ""), "arguments": args_str},
                        }
                    )
                out["tool_calls"] = wire_tcs
        if role == "tool":
            if msg.get("tool_call_id"):
                out["tool_call_id"] = str(msg["tool_call_id"])
            if msg.get("name"):
                out["name"] = str(msg["name"])
        wire.append(out)
    return wire


def _extract_all_think_blocks(content: str, explicit_reasoning: str) -> tuple[str, str, bool]:
    """Collect ALL `<think>...</think>` blocks and flag any unclosed/malformed tags."""
    reasoning_parts: list[str] = []
    if explicit_reasoning.strip():
        reasoning_parts.append(explicit_reasoning.strip())
    found = _HTML_THINK_RE.findall(content)
    for blk in found:
        if blk.strip():
            reasoning_parts.append(blk.strip())
    cleaned = _HTML_THINK_RE.sub("", content).strip()
    malformed = ("<think>" in cleaned) or ("</think>" in cleaned) or (
        "<|content_thinking|>" in cleaned and "<|end_message|>" not in cleaned
    )
    return "\n\n".join(reasoning_parts), cleaned, malformed


class BasetenChatClient:
    """Baseten Model API client with budget reservation, bounded retries, and zero secret leaks."""

    def __init__(
        self,
        *,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        api_base: str = DEFAULT_API_BASE,
        model: str = DEFAULT_MODEL,
        timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_s: float = DEFAULT_BACKOFF_BASE_S,
        backoff_max_s: float = DEFAULT_BACKOFF_MAX_S,
        session: requests.Session | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        budget_ledger: BudgetLedger | None = None,
        allow_untrusted_api_base: bool = False,
    ) -> None:
        self.api_key_env = api_key_env
        self.api_base = validate_https_url(
            api_base,
            allowed_hosts=ALLOWED_INFERENCE_HOSTS,
            allow_untrusted=allow_untrusted_api_base,
            label="api_base",
        )
        self.model = model
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_s = float(backoff_base_s)
        self.backoff_max_s = float(backoff_max_s)
        self._http = session or requests.Session()
        self._sleep = sleep_fn
        self.budget_ledger = budget_ledger
        self._usage_lock = threading.Lock()
        self.usage_totals: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "calls": 0,
        }

    def __repr__(self) -> str:
        return f"BasetenChatClient(model={self.model!r}, api_base={self.api_base!r}, api_key_env={self.api_key_env!r})"

    def _read_api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise BasetenApiError(f"Missing required environment variable: {self.api_key_env}") from None
        return key

    @staticmethod
    def _sanitize_error(text: str, key: str) -> str:
        return _redact_secret(text, key, max_len=400)

    def _record_usage(self, prompt_toks: int, comp_toks: int, reasoning_toks: int, total_toks: int) -> None:
        with self._usage_lock:
            self.usage_totals["prompt_tokens"] += prompt_toks
            self.usage_totals["completion_tokens"] += comp_toks
            self.usage_totals["reasoning_tokens"] += reasoning_toks
            self.usage_totals["total_tokens"] += total_toks
            self.usage_totals["calls"] += 1

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
        request_timeout_s: float | None = None,
    ) -> ChatResponse:
        key = self._read_api_key()
        url = f"{self.api_base}/chat/completions"
        wire_msgs = _to_wire_messages(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": wire_msgs,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if tools:
            payload["tools"] = list(tools)
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        effective_cap_s = (
            self.timeout_s
            if request_timeout_s is None
            else min(self.timeout_s, float(request_timeout_s))
        )
        if effective_cap_s <= 0.0:
            raise BasetenApiError("Baseten API request timeout budget exhausted before send") from None
        call_deadline = (time.monotonic() + effective_cap_s) if request_timeout_s is not None else None

        est_prompt_tokens = worst_case_prompt_tokens(payload, wire_msgs)
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        last_err_msg = "unknown error"
        terminal_err_msg: str | None = None

        for attempt in range(self.max_retries + 1):
            if call_deadline is not None:
                attempt_timeout_s = call_deadline - time.monotonic()
                if attempt_timeout_s <= 0.0:
                    terminal_err_msg = "Baseten API request deadline exhausted"
                    break
                attempt_timeout_s = min(self.timeout_s, attempt_timeout_s)
            else:
                attempt_timeout_s = self.timeout_s

            reservation = (
                self.budget_ledger.reserve_api_call(
                    est_prompt_tokens=est_prompt_tokens,
                    max_completion_tokens=int(max_tokens),
                    ttl_s=max(DEFAULT_RESERVATION_TTL_S, attempt_timeout_s + 120.0),
                )
                if self.budget_ledger is not None
                else None
            )
            try:
                resp = self._http.post(url, headers=headers, json=payload, timeout=attempt_timeout_s)
                if resp.status_code in RETRIED_HTTP_STATUSES and attempt < self.max_retries:
                    if reservation is not None and self.budget_ledger is not None:
                        if resp.status_code == 429:
                            self.budget_ledger.release_unbilled(reservation)
                        else:
                            # 5xx may have consumed upstream compute; keep conservative spend.
                            self.budget_ledger.mark_ambiguous(reservation)
                    delay = min(self.backoff_max_s, self.backoff_base_s * (2**attempt))
                    retry_after = resp.headers.get("Retry-After") if hasattr(resp, "headers") else None
                    if retry_after:
                        try:
                            delay = min(self.backoff_max_s, max(0.0, float(retry_after)))
                        except ValueError:
                            pass
                    if call_deadline is not None:
                        rem_sleep = call_deadline - time.monotonic()
                        if rem_sleep <= 0.0:
                            terminal_err_msg = "Baseten API request deadline exhausted during retry"
                            break
                        delay = min(delay, rem_sleep)
                    self._sleep(delay)
                    continue
                if resp.status_code >= 400:
                    if reservation is not None and self.budget_ledger is not None:
                        if 400 <= resp.status_code < 500 and resp.status_code != 408:
                            self.budget_ledger.release_unbilled(reservation)
                        else:
                            # 5xx and HTTP 408 (Request Timeout) are ambiguous: keep worst-case spend settled.
                            self.budget_ledger.mark_ambiguous(reservation)
                    detail = self._sanitize_error(getattr(resp, "text", ""), key)
                    terminal_err_msg = f"Baseten API HTTP {resp.status_code}: {detail}"
                    break
                body = resp.json()
                parsed = self._parse_response(body)
                if reservation is not None and self.budget_ledger is not None:
                    self.budget_ledger.settle_api_call(
                        reservation,
                        prompt_tokens=parsed.prompt_tokens,
                        completion_tokens=parsed.completion_tokens,
                        reasoning_tokens=parsed.reasoning_tokens,
                        total_tokens=parsed.total_tokens if parsed.usage_valid else 0,
                        usage_valid=parsed.usage_valid,
                        has_output=parsed.has_output,
                    )
                return parsed
            except BudgetExceededError:
                raise
            except BasetenApiError as err:
                if reservation is not None and self.budget_ledger is not None:
                    self.budget_ledger.mark_ambiguous(reservation)
                terminal_err_msg = self._sanitize_error(str(err), key)
                break
            except requests.Timeout as err:
                # Server may have finished generating despite client timeout: keep worst-case spend!
                if reservation is not None and self.budget_ledger is not None:
                    self.budget_ledger.mark_ambiguous(reservation)
                last_err_msg = self._sanitize_error(str(err), key)
                if attempt < self.max_retries:
                    delay = min(self.backoff_max_s, self.backoff_base_s * (2**attempt))
                    if call_deadline is not None:
                        rem_sleep = call_deadline - time.monotonic()
                        if rem_sleep <= 0.0:
                            terminal_err_msg = f"Baseten API timeout after {attempt + 1} attempts: {last_err_msg}"
                            break
                        delay = min(delay, rem_sleep)
                    self._sleep(delay)
                    continue
                terminal_err_msg = f"Baseten API timeout after {attempt + 1} attempts: {last_err_msg}"
                break
            except requests.ConnectionError as err:
                if reservation is not None and self.budget_ledger is not None:
                    self.budget_ledger.mark_ambiguous(reservation)
                last_err_msg = self._sanitize_error(str(err), key)
                if attempt < self.max_retries:
                    delay = min(self.backoff_max_s, self.backoff_base_s * (2**attempt))
                    if call_deadline is not None:
                        rem_sleep = call_deadline - time.monotonic()
                        if rem_sleep <= 0.0:
                            terminal_err_msg = f"Baseten API connection error after {attempt + 1} attempts: {last_err_msg}"
                            break
                        delay = min(delay, rem_sleep)
                    self._sleep(delay)
                    continue
                terminal_err_msg = f"Baseten API connection error after {attempt + 1} attempts: {last_err_msg}"
                break
            except requests.RequestException as err:
                if reservation is not None and self.budget_ledger is not None:
                    self.budget_ledger.mark_ambiguous(reservation)
                terminal_err_msg = f"Baseten API request error: {self._sanitize_error(str(err), key)}"
                break
            except ValueError as err:
                if reservation is not None and self.budget_ledger is not None:
                    self.budget_ledger.mark_ambiguous(reservation)
                terminal_err_msg = f"Baseten API returned invalid JSON: {self._sanitize_error(str(err), key)}"
                break

        # Raised OUTSIDE every `except` block with `from None` so neither `__context__` nor outer context renders.
        raise BasetenApiError(terminal_err_msg or f"Baseten API failed after retries: {last_err_msg}") from None

    def _parse_response(self, body: dict[str, Any]) -> ChatResponse:
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BasetenApiError("Baseten API response missing choices") from None
        choice0 = choices[0] or {}
        msg = choice0.get("message") or {}
        finish_reason = str(choice0.get("finish_reason") or "")

        raw_content = msg.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        explicit_reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        reasoning, cleaned_content, malformed = _extract_all_think_blocks(content, explicit_reasoning)

        raw_tcs = msg.get("tool_calls") or []
        tool_calls = tuple(
            _parse_tool_call(tc, idx + 1) for idx, tc in enumerate(raw_tcs) if isinstance(tc, dict)
        )
        has_output = bool(cleaned_content.strip() or reasoning.strip() or tool_calls)

        raw_usage = body.get("usage")
        usage_valid = isinstance(raw_usage, dict)
        p_tok = 0
        c_tok = 0
        r_tok = 0
        t_tok = 0
        if usage_valid:
            assert isinstance(raw_usage, dict)
            raw_p = raw_usage.get("prompt_tokens")
            raw_c = raw_usage.get("completion_tokens")
            comp_details = (
                raw_usage.get("completion_tokens_details")
                if isinstance(raw_usage.get("completion_tokens_details"), dict)
                else {}
            )
            raw_r = raw_usage.get("reasoning_tokens")
            if raw_r is None:
                raw_r = comp_details.get("reasoning_tokens", 0)
            p_ok = isinstance(raw_p, int) and not isinstance(raw_p, bool) and raw_p > 0
            c_ok = isinstance(raw_c, int) and not isinstance(raw_c, bool) and (raw_c > 0 if has_output else raw_c >= 0)
            r_ok = isinstance(raw_r, int) and not isinstance(raw_r, bool) and raw_r >= 0
            if p_ok and c_ok and r_ok:
                p_tok = int(raw_p)
                c_tok = int(raw_c)
                r_tok = int(raw_r)
                sum_included = p_tok + max(c_tok, r_tok)
                sum_separate = p_tok + c_tok + r_tok
                if "total_tokens" in raw_usage:
                    raw_t = raw_usage.get("total_tokens")
                    if (
                        not isinstance(raw_t, int)
                        or isinstance(raw_t, bool)
                        or raw_t <= 0
                        or raw_t not in (sum_included, sum_separate)
                    ):
                        usage_valid = False
                        p_tok = 0
                        c_tok = 0
                        r_tok = 0
                        t_tok = 0
                    else:
                        t_tok = int(raw_t)
                else:
                    # Missing total_tokens: conservatively bill completion + reasoning separately.
                    t_tok = sum_separate
            else:
                usage_valid = False
        self._record_usage(p_tok, c_tok, r_tok, t_tok)

        return ChatResponse(
            content=cleaned_content,
            reasoning_content=reasoning,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            model=str(body.get("model") or self.model),
            reasoning_tokens=r_tok,
            malformed_thinking=malformed,
            usage_valid=usage_valid,
            has_output=has_output,
        )


# ---------------------------------------------------------------------------
# 3. Cross-Process Bounded Baseten Sandbox Pool (leak-proof cleanup)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SandboxExecResult:
    exit_code: int
    stdout: str
    stderr: str
    status: str

    @property
    def ok(self) -> bool:
        return self.status == "completed" and self.exit_code == 0

    def format_for_tool(self) -> str:
        parts: list[str] = []
        if self.stdout:
            parts.append(self.stdout[:MAX_TOOL_OUTPUT_CHARS])
        if self.stderr:
            parts.append("[stderr]\n" + self.stderr[:MAX_TOOL_OUTPUT_CHARS])
        if not parts:
            parts.append("(no output)")
        if not self.ok:
            parts.append(f"[exit_code={self.exit_code} status={self.status}]")
        return "\n".join(parts)


class SandboxEpisodeTimeoutError(SandboxInfraError):
    """Raised when a sandbox episode exceeds its hard wall-clock deadline."""


class SandboxDeleteError(SandboxInfraError):
    """Raised when deleting a Baseten sandbox fails with a non-404 / non-SandboxGone error."""


class _CrossProcessSlotPool:
    """Cross-process `fcntl.flock` slot limiter with durable tainted leases on failed deletes."""

    def __init__(self, lock_dir: pathlib.Path | None, max_slots: int) -> None:
        self.lock_dir = pathlib.Path(lock_dir) if lock_dir is not None else None
        self.max_slots = int(max_slots)

    def acquire(self, *, timeout_s: float = SANDBOX_SLOT_ACQUIRE_TIMEOUT_S) -> Any | None:
        if self.lock_dir is None:
            return None
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + float(timeout_s)
        while True:
            now = time.time()
            for slot in range(self.max_slots):
                p = self.lock_dir / f"sandbox_slot_{slot}.lock"
                fh = p.open("a+", encoding="utf-8")
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    fh.close()
                    continue
                try:
                    fh.seek(0)
                    raw = fh.read().strip()
                    tainted_until = 0.0
                    if raw:
                        try:
                            lease = json.loads(raw)
                            if isinstance(lease, dict):
                                tainted_until = float(lease.get("expires_at") or 0.0)
                        except (ValueError, TypeError):
                            tainted_until = 0.0
                    if tainted_until > now:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                        fh.close()
                        continue
                    fh.seek(0)
                    fh.truncate(0)
                    fh.flush()
                    return fh
                except Exception:
                    with contextlib.suppress(OSError):
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    fh.close()
                    raise
            if time.monotonic() >= deadline:
                raise SandboxInfraError(
                    f"Timed out waiting for cross-process sandbox slot ({self.max_slots} max, some may be tainted)"
                ) from None
            time.sleep(0.05)

    @staticmethod
    def taint_and_release(fh: Any | None, *, sandbox_name: str, expires_at: float) -> None:
        """Persist a durable tainted lease inside the slot file before unlocking so orphans hold their slot."""
        if fh is None:
            return
        try:
            payload = json.dumps({"sandbox_name": sandbox_name, "expires_at": float(expires_at)}) + "\n"
            fh.seek(0)
            fh.truncate(0)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()

    @staticmethod
    def release(fh: Any | None) -> None:
        if fh is None:
            return
        try:
            with contextlib.suppress(OSError):
                fh.seek(0)
                fh.truncate(0)
                fh.flush()
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


_ARTIFACT_EXTRACT_SCRIPT = textwrap.dedent(
    """\
    import base64, json, os, sys
    root = os.path.realpath("/workspace")
    max_bytes = int(sys.argv[1])
    rels = json.loads(sys.argv[2])
    out = {}
    errors = []
    for rel in rels:
        target = os.path.join(root, rel)
        if os.path.islink(target):
            errors.append(f"symlink:{rel}")
            continue
        if not os.path.isfile(target):
            errors.append(f"missing:{rel}")
            continue
        real = os.path.realpath(target)
        if not (real == root or real.startswith(root + os.sep)):
            errors.append(f"escape:{rel}")
            continue
        size = os.path.getsize(real)
        if size > max_bytes:
            errors.append(f"oversize:{rel}:{size}")
            continue
        with open(real, "rb") as fh:
            out[rel] = base64.b64encode(fh.read()).decode("ascii")
    print(json.dumps({"files": out, "errors": errors}))
    """
)


_ANCHORED_HTTP_STATUS_RE = re.compile(r"^\s*(?:baseten\s+sandbox:\s*)?HTTP\s+(\d{3})(?:\s*:|\s*$)", re.I)


class BasetenSandboxPool:
    """Concurrency-bounded wrapper over `BasetenApi` with cross-process lock, budget cap, and leak-proof cleanup."""

    def __init__(
        self,
        *,
        api: Any | None = None,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        api_url: str = BASETEN_API_URL,
        image: str = DEFAULT_SANDBOX_IMAGE,
        cpu: int = DEFAULT_SANDBOX_CPU,
        idle_ttl: str = DEFAULT_SANDBOX_IDLE_TTL,
        max_episode_s: float = DEFAULT_SANDBOX_MAX_EPISODE_S,
        create_timeout_s: float = DEFAULT_SANDBOX_CREATE_TIMEOUT_S,
        request_timeout_s: float = DEFAULT_SANDBOX_REQUEST_TIMEOUT_S,
        max_concurrency: int = DEFAULT_MAX_SANDBOXES,
        lock_dir: pathlib.Path | None = None,
        slot_acquire_timeout_s: float = SANDBOX_SLOT_ACQUIRE_TIMEOUT_S,
        budget_ledger: BudgetLedger | None = None,
        allow_untrusted_api_url: bool = False,
    ) -> None:
        if not (1 <= int(max_concurrency) <= MAX_BASETEN_SANDBOX_CONCURRENCY):
            raise ValueError(
                f"max_concurrency={max_concurrency} must be in 1..{MAX_BASETEN_SANDBOX_CONCURRENCY} "
                f"(org limit is {BASETEN_SANDBOX_LIMIT})"
            )
        clean_url = validate_https_url(
            api_url,
            allowed_hosts=ALLOWED_SANDBOX_HOSTS,
            allow_untrusted=allow_untrusted_api_url,
            label="sandbox_api_url",
        )
        self.idle_ttl = str(idle_ttl)
        self.idle_ttl_s = parse_ttl_seconds(self.idle_ttl)
        self.max_episode_s = float(max_episode_s)
        if not math.isfinite(self.max_episode_s) or self.max_episode_s <= 0.0:
            raise ValueError(f"max_episode_s must be positive, got {max_episode_s}")
        # Reserve cleanup grace strictly INSIDE `max_episode_s` so normal work stops early enough for DELETE.
        self.delete_grace_s = min(EXIT_DELETE_TIMEOUT, 0.25 * self.max_episode_s)
        self.api_key_env = str(api_key_env)
        # Disable urllib3 Retry loops on default BasetenApi so no hidden retry can exceed episode_deadline.
        self.api = api or BasetenApi(
            api_key_env=api_key_env,
            api_url=clean_url,
            request_timeout=request_timeout_s,
            max_retries=0,
            backoff_factor=0.0,
            session=None,
        )
        self.image = image
        self.cpu = int(cpu)
        self.create_timeout_s = float(create_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.max_concurrency = int(max_concurrency)
        # In production (real BasetenApi), default to the shared per-API-key-hash slot lock directory.
        if lock_dir is not None:
            self.lock_dir: pathlib.Path | None = pathlib.Path(lock_dir)
        elif api is None:
            self.lock_dir = default_sandbox_slot_dir(api_key_env)
        else:
            self.lock_dir = None
        self.slot_acquire_timeout_s = float(slot_acquire_timeout_s)
        self.budget_ledger = budget_ledger
        self._slots = threading.BoundedSemaphore(self.max_concurrency)
        self._proc_slots = _CrossProcessSlotPool(self.lock_dir, self.max_concurrency)
        self._stats_lock = threading.Lock()
        self._episode_deadlines: dict[str, float] = {}
        self._work_deadlines: dict[str, float] = {}
        self._step_counter = 0
        self.orphan_sandboxes: list[str] = []
        self.stats: dict[str, int] = {
            "created": 0,
            "deleted": 0,
            "delete_failed": 0,
            "failed_create": 0,
            "exec_calls": 0,
            "current_live": 0,
            "max_concurrent_observed": 0,
        }

    def snapshot_stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self.stats)

    def _sanitize_error(self, text: Any, *, max_len: int = 400) -> str:
        raw_key = os.environ.get(self.api_key_env, "").strip()
        cleaned = _redact_secret(text, raw_key, max_len=max_len * 2)
        tok = getattr(self.api, "_token", None)
        if isinstance(tok, str) and tok.strip():
            cleaned = _redact_secret(cleaned, tok.strip(), max_len=max_len * 2)
        return cleaned[:max_len]

    def _record_orphan(self, name: str, err: str) -> None:
        safe_err = self._sanitize_error(err, max_len=300)
        with self._stats_lock:
            self.orphan_sandboxes.append(name)
        if self.lock_dir is not None:
            try:
                writer = AtomicJsonlWriter(self.lock_dir / OUTPUT_ORPHAN_SANDBOXES_FILENAME)
                writer.append({"sandbox_name": name, "error": safe_err, "ts": utc_now_iso()})
            except OSError:
                # Never allow an orphan-log I/O failure to abort budget marking, slot tainting, or SandboxDeleteError.
                pass

    def _work_deadline_for(self, sandbox: Sandbox) -> float | None:
        with self._stats_lock:
            return self._work_deadlines.get(sandbox.name, self._episode_deadlines.get(sandbox.name))

    def remaining_episode_s(self, sandbox: Sandbox, requested: float | None = None) -> float:
        """Return remaining work-window seconds inside `max_episode_s` (clamped to `requested`), raising if expired."""
        work_deadline = self._work_deadline_for(sandbox)
        if work_deadline is None:
            return float(requested) if requested is not None else self.max_episode_s
        remaining = work_deadline - time.monotonic()
        if remaining <= 0.0:
            raise SandboxEpisodeTimeoutError(
                f"Sandbox {sandbox.name} exceeded episode wall-clock deadline ({self.max_episode_s:.1f}s)"
            ) from None
        if requested is None:
            return remaining
        return min(float(requested), remaining)

    def _remaining_episode_s(self, sandbox: Sandbox, requested_deadline: float) -> float:
        return self.remaining_episode_s(sandbox, requested_deadline)

    def _check_episode_not_expired(self, sandbox: Sandbox) -> None:
        work_deadline = self._work_deadline_for(sandbox)
        if work_deadline is not None and time.monotonic() > work_deadline:
            raise SandboxEpisodeTimeoutError(
                f"Sandbox {sandbox.name} exceeded episode wall-clock deadline ({self.max_episode_s:.1f}s)"
            ) from None

    @staticmethod
    def _is_sandbox_gone_error(exc: Exception) -> bool:
        if isinstance(exc, SandboxGone):
            return True
        resp = getattr(exc, "response", None)
        if resp is not None and getattr(resp, "status_code", None) == 404:
            return True
        if getattr(exc, "status_code", None) == 404:
            return True
        return False

    @staticmethod
    def _is_ambiguous_create_error(exc: Exception) -> bool:
        """Return True when a failed create_sandbox may have allocated a remote microVM."""
        raw_status = getattr(exc, "status_code", None)
        if isinstance(raw_status, int) and not isinstance(raw_status, bool):
            status: int | None = raw_status
        elif raw_status is None:
            resp = getattr(exc, "response", None)
            resp_status = getattr(resp, "status_code", None) if resp is not None else None
            status = resp_status if (isinstance(resp_status, int) and not isinstance(resp_status, bool)) else None
        else:
            status = None
        if status is not None:
            return not (400 <= status < 500 and status != 408)
        m = _ANCHORED_HTTP_STATUS_RE.match(str(exc))
        if m is not None:
            code = int(m.group(1))
            if code in (400, 401, 403, 404, 422):
                return False
        return True

    def _access_token_clamped(self, ep_deadline: float | None) -> str:
        """Fetch or reuse `BasetenApi`'s short-lived token using `http_once` clamped strictly to `ep_deadline`."""
        if ep_deadline is not None:
            lock_rem_s = ep_deadline - time.monotonic()
            if lock_rem_s <= 0.0:
                raise SandboxEpisodeTimeoutError(
                    f"Sandbox token refresh exceeded episode wall-clock deadline ({self.max_episode_s:.1f}s)"
                ) from None
            if not self.api._token_lock.acquire(timeout=lock_rem_s):
                raise SandboxEpisodeTimeoutError(
                    f"Sandbox token lock acquisition exceeded episode wall-clock deadline ({self.max_episode_s:.1f}s)"
                ) from None
        else:
            self.api._token_lock.acquire()
        try:
            if ep_deadline is not None and (ep_deadline - time.monotonic()) <= 0.0:
                raise SandboxEpisodeTimeoutError(
                    f"Sandbox token refresh exceeded episode wall-clock deadline ({self.max_episode_s:.1f}s)"
                ) from None
            if self.api._token is None or time.monotonic() >= self.api._token_refresh_at:
                rem_s = (ep_deadline - time.monotonic()) if ep_deadline is not None else self.request_timeout_s
                if rem_s <= 0.0:
                    raise SandboxEpisodeTimeoutError(
                        f"Sandbox token refresh exceeded episode wall-clock deadline ({self.max_episode_s:.1f}s)"
                    ) from None
                tok_timeout = min(self.request_timeout_s, rem_s)
                key = os.environ.get(self.api.api_key_env, "")
                err_to_raise: Exception | None = None
                try:
                    response = self.api.http_once.post(
                        f"{self.api.api_url}/token",
                        headers={"Authorization": f"Bearer {key}"},
                        json={"scopes": ["sandboxes"]},
                        timeout=tok_timeout,
                    )
                    response.raise_for_status()
                    self.api._token = json_object(response, "token")["token"]
                    self.api._token_refresh_at = time.monotonic() + TOKEN_REFRESH_SECONDS
                except requests.Timeout:
                    err_to_raise = SandboxInfraError("baseten sandbox token request timed out")
                except requests.HTTPError as err:
                    st = getattr(getattr(err, "response", None), "status_code", None)
                    detail = self._sanitize_error(getattr(getattr(err, "response", None), "text", ""), max_len=200)
                    se = SandboxInfraError(f"baseten sandbox: HTTP {st}: {detail}")
                    if isinstance(st, int):
                        setattr(se, "status_code", st)
                    err_to_raise = se
                except requests.RequestException as err:
                    err_to_raise = SandboxInfraError(f"baseten sandbox token error: {self._sanitize_error(err)}")
                except SandboxInfraError as err:
                    err_to_raise = SandboxInfraError(self._sanitize_error(err))
                if err_to_raise is not None:
                    raise err_to_raise from None
            assert self.api._token is not None
            return self.api._token
        finally:
            self.api._token_lock.release()

    def _send_clamped(
        self,
        method: str,
        url: str,
        ep_deadline: float | None,
        *,
        json: dict[str, Any] | None = None,
        max_timeout: float | None = None,
        precomputed_token: str | None = None,
    ) -> requests.Response:
        """Issue one non-retrying `http_once` request clamped strictly to `ep_deadline` (including token refresh)."""
        token = precomputed_token if precomputed_token is not None else self._access_token_clamped(ep_deadline)
        rem_s = (ep_deadline - time.monotonic()) if ep_deadline is not None else self.request_timeout_s
        if rem_s <= 0.0:
            raise SandboxEpisodeTimeoutError(
                f"Sandbox {method} exceeded episode wall-clock deadline ({self.max_episode_s:.1f}s)"
            ) from None
        cap = self.request_timeout_s if max_timeout is None else float(max_timeout)
        req_timeout = min(cap, rem_s)
        err_to_raise: Exception | None = None
        response: requests.Response | None = None
        try:
            response = self.api.http_once.request(
                method,
                url,
                headers={"Authorization": f"Bearer {token}"},
                timeout=req_timeout,
                json=json,
            )
            if response.status_code == 404:
                err_to_raise = SandboxGone(
                    f"baseten sandbox: HTTP 404 from {method} {url}: {self._sanitize_error(service_message(response), max_len=200)}"
                )
            else:
                response.raise_for_status()
        except requests.Timeout:
            err_to_raise = SandboxInfraError("baseten sandbox request timed out")
        except requests.HTTPError as err:
            st = getattr(getattr(err, "response", None), "status_code", None)
            detail = self._sanitize_error(getattr(getattr(err, "response", None), "text", ""), max_len=200)
            se = SandboxInfraError(f"baseten sandbox: HTTP {st}: {detail}")
            if isinstance(st, int):
                setattr(se, "status_code", st)
            err_to_raise = se
        except requests.RequestException as err:
            err_to_raise = SandboxInfraError(f"baseten sandbox error: {self._sanitize_error(err)}")
        if err_to_raise is not None:
            raise err_to_raise from None
        assert response is not None
        return response

    def _create_sandbox_clamped(self, work_deadline: float, episode_deadline: float) -> Sandbox:
        """Create a sandbox with token refresh, POST, and any failed-create DELETE all clamped strictly to deadline."""
        create_rem = work_deadline - time.monotonic()
        if create_rem <= 0.0:
            raise SandboxEpisodeTimeoutError(
                f"Sandbox create exceeded episode wall-clock deadline ({self.max_episode_s:.1f}s)"
            ) from None
        if isinstance(self.api, BasetenApi) and type(self.api).create_sandbox is BasetenApi.create_sandbox:
            name = f"halo-{uuid.uuid4().hex[:16]}"
            body = {
                "name": name,
                "create_if_not_exists": True,
                "image": self.image,
                "cpu": self.cpu,
                "labels": {"app": "halo"},
                "lifecycle": {"expiration_policies": [{"type": "TTL_IDLE", "value": self.idle_ttl, "action": "DELETE"}]},
            }
            try:
                response = self._send_clamped(
                    "POST",
                    f"{self.api.api_url}/sandboxes/instances",
                    work_deadline,
                    json=body,
                    max_timeout=self.create_timeout_s,
                )
                record = json_object(response, "name", "url")
                if record.get("status") != "DEPLOYED":
                    raise SandboxInfraError(f"baseten sandbox {name!r} is {record.get('status')}, not DEPLOYED") from None
            except SandboxInfraError as create_err:
                if getattr(self.api, "_token", None) is not None and self._is_ambiguous_create_error(create_err):
                    if (episode_deadline - time.monotonic()) > 0.0:
                        try:
                            self._delete_sandbox_clamped(name, episode_deadline)
                        except Exception as del_err:
                            if not self._is_sandbox_gone_error(del_err):
                                safe_del = self._sanitize_error(del_err, max_len=200)
                                try:
                                    self._record_orphan(name, safe_del)
                                except OSError:
                                    pass
                                sd_err = SandboxDeleteError(
                                    f"Failed to delete sandbox {name} after failed create: {safe_del}"
                                )
                                setattr(sd_err, "_sandbox_name", name)
                                sd_err.__context__ = None
                                raise sd_err from None
                    else:
                        safe_del = self._sanitize_error(
                            f"failed-create cleanup skipped: episode wall-clock deadline ({self.max_episode_s:.1f}s) already expired",
                            max_len=200,
                        )
                        try:
                            self._record_orphan(name, safe_del)
                        except OSError:
                            pass
                        sd_err = SandboxDeleteError(
                            f"Failed to delete sandbox {name} after failed create: {safe_del}"
                        )
                        setattr(sd_err, "_sandbox_name", name)
                        sd_err.__context__ = None
                        raise sd_err from None
                raise
            return Sandbox(name=record["name"], url=record["url"].rstrip("/"))

        create_timeout = min(self.create_timeout_s, create_rem)
        return self.api.create_sandbox(
            image=self.image,
            cpu=self.cpu,
            idle_ttl=self.idle_ttl,
            timeout=create_timeout,
        )

    def _write_file_clamped(self, sandbox: Sandbox, path: str, content: str) -> None:
        """Write a file into `sandbox` with HTTP timeout clamped strictly to remaining work-window time."""
        work_deadline = self._work_deadline_for(sandbox)
        rem_s = self._remaining_episode_s(sandbox, self.request_timeout_s)
        err_msg: str | None = None
        try:
            if isinstance(self.api, BasetenApi) and type(self.api).write_file is BasetenApi.write_file:
                url = f"{sandbox.url}/filesystem/%2F{urllib.parse.quote(path.lstrip('/'))}"
                self._send_clamped("PUT", url, work_deadline, json={"content": content}, max_timeout=self.request_timeout_s)
            else:
                sig = inspect.signature(self.api.write_file)
                if "timeout" in sig.parameters:
                    self.api.write_file(sandbox, path, content, timeout=rem_s)
                else:
                    self.api.write_file(sandbox, path, content)
        except SandboxEpisodeTimeoutError:
            raise
        except Exception as exc:
            err_msg = f"Sandbox write_file failed on {path}: {self._sanitize_error(exc)}"
        if err_msg is not None:
            raise SandboxInfraError(err_msg) from None
        self._check_episode_not_expired(sandbox)

    def _run_clamped(self, sandbox: Sandbox, command: str, *, requested_deadline: float) -> Process:
        """Run a command inside `sandbox` with BOTH exec deadline and HTTP timeout clamped to remaining work time."""
        work_deadline = self._work_deadline_for(sandbox)
        eff_deadline = self._remaining_episode_s(sandbox, requested_deadline)
        eff_http_timeout = self._remaining_episode_s(sandbox, eff_deadline + DEFAULT_SANDBOX_OVERHEAD_S)
        err_msg: str | None = None
        proc: Process | None = None
        try:
            if isinstance(self.api, BasetenApi) and type(self.api).run is BasetenApi.run:
                # Refresh the sandbox access token BEFORE computing `/process` timeout so token
                # refresh latency is deducted from remaining work budget and never launches past deadline.
                token = self._access_token_clamped(work_deadline)
                eff_deadline = self._remaining_episode_s(sandbox, requested_deadline)
                eff_http_timeout = self._remaining_episode_s(sandbox, eff_deadline + DEFAULT_SANDBOX_OVERHEAD_S)
                if eff_deadline < 1.0:
                    raise SandboxEpisodeTimeoutError(
                        f"Sandbox {sandbox.name} remaining work window ({eff_deadline:.3f}s < 1.0s) "
                        f"cannot launch remote process within episode deadline ({self.max_episode_s:.1f}s)"
                    ) from None
                body = {
                    "command": command,
                    "workingDir": "/",
                    "timeout": max(1, int(math.floor(eff_deadline))),
                    "waitForCompletion": True,
                }
                resp = self._send_clamped(
                    "POST",
                    f"{sandbox.url}/process",
                    work_deadline,
                    json=body,
                    max_timeout=eff_http_timeout,
                    precomputed_token=token,
                )
                record = json_object(resp)
                proc = Process(
                    status=record.get("status") or "unknown",
                    exit_code=record.get("exitCode"),
                    stdout=record.get("stdout") or "",
                    stderr=record.get("stderr") or "",
                )
            else:
                proc = self.api.run(
                    sandbox,
                    command,
                    deadline=eff_deadline,
                    timeout=eff_http_timeout,
                )
        except SandboxEpisodeTimeoutError:
            raise
        except Exception as exc:
            err_msg = f"Sandbox exec failed: {self._sanitize_error(exc)}"
        if err_msg is not None:
            raise SandboxInfraError(err_msg) from None
        assert proc is not None
        self._check_episode_not_expired(sandbox)
        return proc

    def _delete_sandbox_clamped(self, name: str, ep_deadline: float | None) -> None:
        """Delete a sandbox strictly within `ep_deadline`; skip remote DELETE and raise if already expired."""
        rem_s = (ep_deadline - time.monotonic()) if ep_deadline is not None else self.request_timeout_s
        if rem_s <= 0.0:
            raise SandboxEpisodeTimeoutError(
                f"Sandbox {name} delete skipped: episode wall-clock deadline ({self.max_episode_s:.1f}s) already expired"
            ) from None
        del_timeout = min(self.request_timeout_s, rem_s)
        if isinstance(self.api, BasetenApi) and type(self.api).delete_sandbox is BasetenApi.delete_sandbox:
            url = f"{self.api.api_url}/sandboxes/instances/{name}"
            with contextlib.suppress(SandboxGone):
                self._send_clamped("DELETE", url, ep_deadline, json=None, max_timeout=del_timeout)
            return
        sig = inspect.signature(self.api.delete_sandbox)
        if "timeout" in sig.parameters:
            self.api.delete_sandbox(name, timeout=del_timeout)
        else:
            self.api.delete_sandbox(name)

    def _execute_sandbox_lifecycle(
        self,
        workspace_files: dict[str, str] | None,
        fn: Callable[[Sandbox], Any],
    ) -> tuple[Any, SandboxDeleteError | None, Exception | None, BaseException | None]:
        """Run full sandbox acquire/setup/fn/delete lifecycle, returning `(result, delete_err, setup_err, body_exc)`."""
        validated_files: dict[str, str] = {}
        if workspace_files:
            for rel, content in sorted(workspace_files.items()):
                validated_files[validate_rel_path(rel)] = content

        # TTL_IDLE resets on every API/exec call: worst-case billable life if deleted at max_episode_s
        # fails is max_episode_s + idle_ttl_s + overhead.
        worst_case_duration_s = self.max_episode_s + self.idle_ttl_s + DEFAULT_SANDBOX_OVERHEAD_S
        reservation = (
            self.budget_ledger.reserve_sandbox(max_duration_s=worst_case_duration_s)
            if self.budget_ledger is not None
            else None
        )

        self._slots.acquire()
        proc_slot_fh: Any | None = None
        sandbox: Sandbox | None = None
        started_at = time.monotonic()
        episode_deadline: float | None = None
        body_result: Any = None
        body_exc: BaseException | None = None
        setup_err_to_raise: Exception | None = None
        delete_err_to_raise: SandboxDeleteError | None = None
        try:
            proc_slot_fh = self._proc_slots.acquire(timeout_s=self.slot_acquire_timeout_s)
            started_at = time.monotonic()
            episode_deadline = started_at + self.max_episode_s
            work_deadline = episode_deadline - self.delete_grace_s
            create_err_msg: str | None = None
            create_is_timeout = False
            try:
                sandbox = self._create_sandbox_clamped(work_deadline, episode_deadline)
            except SandboxDeleteError as create_del_err:
                with self._stats_lock:
                    self.stats["failed_create"] += 1
                    self.stats["delete_failed"] += 1
                if reservation is not None and self.budget_ledger is not None:
                    self.budget_ledger.mark_ambiguous(reservation)
                    reservation = None
                if proc_slot_fh is not None:
                    orphan_name = str(
                        getattr(create_del_err, "_sandbox_name", "") or f"ambiguous_create_{uuid.uuid4().hex[:8]}"
                    )
                    self._proc_slots.taint_and_release(
                        proc_slot_fh,
                        sandbox_name=orphan_name,
                        expires_at=time.time() + self.idle_ttl_s + DEFAULT_TAINTED_SLOT_BUFFER_S,
                    )
                    proc_slot_fh = None
                delete_err_to_raise = SandboxDeleteError(self._sanitize_error(create_del_err))
            except SandboxEpisodeTimeoutError as create_to:
                with self._stats_lock:
                    self.stats["failed_create"] += 1
                if reservation is not None and self.budget_ledger is not None:
                    self.budget_ledger.mark_ambiguous(reservation)
                    reservation = None
                if proc_slot_fh is not None:
                    self._proc_slots.taint_and_release(
                        proc_slot_fh,
                        sandbox_name=f"ambiguous_create_{uuid.uuid4().hex[:8]}",
                        expires_at=time.time() + self.idle_ttl_s + DEFAULT_TAINTED_SLOT_BUFFER_S,
                    )
                    proc_slot_fh = None
                create_err_msg = self._sanitize_error(create_to)
                create_is_timeout = True
            except Exception as create_err:
                with self._stats_lock:
                    self.stats["failed_create"] += 1
                ambiguous = self._is_ambiguous_create_error(create_err)
                if reservation is not None and self.budget_ledger is not None:
                    if ambiguous:
                        # Creation may have timed out after server allocated the microVM.
                        self.budget_ledger.mark_ambiguous(reservation)
                    else:
                        self.budget_ledger.release_unbilled(reservation)
                    reservation = None
                if proc_slot_fh is not None and ambiguous:
                    self._proc_slots.taint_and_release(
                        proc_slot_fh,
                        sandbox_name=f"ambiguous_create_{uuid.uuid4().hex[:8]}",
                        expires_at=time.time() + self.idle_ttl_s + DEFAULT_TAINTED_SLOT_BUFFER_S,
                    )
                    proc_slot_fh = None
                create_err_msg = f"Failed to create sandbox: {self._sanitize_error(create_err)}"
            if create_err_msg is not None:
                setup_err_to_raise = (
                    SandboxEpisodeTimeoutError(create_err_msg)
                    if create_is_timeout
                    else SandboxInfraError(create_err_msg)
                )

            if delete_err_to_raise is None and setup_err_to_raise is None and sandbox is not None:
                with self._stats_lock:
                    self.stats["created"] += 1
                    self.stats["current_live"] += 1
                    self._episode_deadlines[sandbox.name] = episode_deadline
                    self._work_deadlines[sandbox.name] = work_deadline
                    if self.stats["current_live"] > self.stats["max_concurrent_observed"]:
                        self.stats["max_concurrent_observed"] = self.stats["current_live"]

                try:
                    self._check_episode_not_expired(sandbox)
                    dirs = {"/workspace", "/halo_exec"}
                    for rel in validated_files:
                        parent = pathlib.PurePosixPath("/workspace", rel).parent
                        dirs.add(str(parent))
                    mkdir_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in sorted(dirs))
                    mkdir_proc = self._run_clamped(
                        sandbox,
                        mkdir_cmd,
                        requested_deadline=DEFAULT_SANDBOX_EXEC_DEADLINE_S,
                    )
                    if not mkdir_proc.completed:
                        setup_err_to_raise = SandboxInfraError(
                            f"Sandbox mkdir failed (status={mkdir_proc.status}, rc={mkdir_proc.exit_code}): "
                            f"{self._sanitize_error(mkdir_proc.stderr or '', max_len=200)}"
                        )
                    else:
                        for rel, content in validated_files.items():
                            self._write_file_clamped(sandbox, f"/workspace/{rel}", content)
                        self._check_episode_not_expired(sandbox)
                except SandboxEpisodeTimeoutError as ep_err:
                    setup_err_to_raise = SandboxEpisodeTimeoutError(str(ep_err))
                except SandboxInfraError as infra_err:
                    setup_err_to_raise = SandboxInfraError(self._sanitize_error(infra_err))
                except Exception as misc_err:
                    setup_err_to_raise = SandboxInfraError(self._sanitize_error(misc_err))

            if delete_err_to_raise is None and setup_err_to_raise is None and sandbox is not None:
                try:
                    body_result = fn(sandbox)
                except BaseException as exc:
                    body_exc = exc
        finally:
            try:
                if sandbox is not None:
                    with self._stats_lock:
                        ep_dl = self._episode_deadlines.pop(sandbox.name, episode_deadline)
                        self._work_deadlines.pop(sandbox.name, None)
                    try:
                        self._delete_sandbox_clamped(sandbox.name, ep_dl)
                        with self._stats_lock:
                            self.stats["deleted"] += 1
                    except Exception as del_err:
                        if self._is_sandbox_gone_error(del_err):
                            with self._stats_lock:
                                self.stats["deleted"] += 1
                        else:
                            safe_del = self._sanitize_error(del_err, max_len=200)
                            with self._stats_lock:
                                self.stats["delete_failed"] += 1
                            try:
                                self._record_orphan(sandbox.name, safe_del)
                            except OSError:
                                pass
                            if reservation is not None and self.budget_ledger is not None:
                                # Retain full worst-case sandbox spend permanently on failed/skipped delete!
                                self.budget_ledger.mark_ambiguous(reservation)
                                reservation = None
                            if proc_slot_fh is not None:
                                self._proc_slots.taint_and_release(
                                    proc_slot_fh,
                                    sandbox_name=sandbox.name,
                                    expires_at=time.time() + self.idle_ttl_s + DEFAULT_TAINTED_SLOT_BUFFER_S,
                                )
                                proc_slot_fh = None
                            delete_err_to_raise = SandboxDeleteError(
                                f"Failed to delete sandbox {sandbox.name}: {safe_del}"
                            )
                    finally:
                        with self._stats_lock:
                            self.stats["current_live"] = max(0, self.stats["current_live"] - 1)
                    if (
                        body_exc is None
                        and setup_err_to_raise is None
                        and delete_err_to_raise is None
                        and ep_dl is not None
                        and time.monotonic() > ep_dl
                    ):
                        setup_err_to_raise = SandboxEpisodeTimeoutError(
                            f"Sandbox {sandbox.name} exceeded episode wall-clock deadline ({self.max_episode_s:.1f}s) during delete"
                        )
                if reservation is not None and self.budget_ledger is not None:
                    if sandbox is None:
                        self.budget_ledger.release_unbilled(reservation)
                    else:
                        self.budget_ledger.settle_sandbox(reservation, elapsed_s=time.monotonic() - started_at)
            finally:
                try:
                    if proc_slot_fh is not None:
                        self._proc_slots.release(proc_slot_fh)
                finally:
                    self._slots.release()

        return body_result, delete_err_to_raise, setup_err_to_raise, body_exc

    def run_with_sandbox(
        self,
        workspace_files: dict[str, str] | None,
        fn: Callable[[Sandbox], Any],
    ) -> Any:
        """Acquire a sandbox, execute `fn(sandbox)`, delete strictly inside deadline, and raise with clean `__context__`.

        Unlike Python's `with` protocol (whose `__exit__` unconditionally attaches any active body exception
        to `__context__`), raising `delete_err_to_raise` outside `try`/`except`/`finally` guarantees
        `SandboxDeleteError.__context__ is None` and `__cause__ is None` even on simultaneous body + delete failure.
        """
        body_result, delete_err_to_raise, setup_err_to_raise, body_exc = self._execute_sandbox_lifecycle(
            workspace_files, fn
        )
        if delete_err_to_raise is not None and not isinstance(body_exc, BudgetExceededError):
            err = SandboxDeleteError(str(delete_err_to_raise))
            err.__context__ = None
            raise err from None
        if setup_err_to_raise is not None:
            setup_err_to_raise.__context__ = None
            raise setup_err_to_raise from None
        if body_exc is not None:
            raise body_exc from None
        return body_result

    @contextlib.contextmanager
    def acquire_sandbox(self, workspace_files: dict[str, str] | None = None) -> Iterator[Sandbox]:
        validated_files: dict[str, str] = {}
        if workspace_files:
            for rel, content in sorted(workspace_files.items()):
                validated_files[validate_rel_path(rel)] = content

        worst_case_duration_s = self.max_episode_s + self.idle_ttl_s + DEFAULT_SANDBOX_OVERHEAD_S
        reservation = (
            self.budget_ledger.reserve_sandbox(max_duration_s=worst_case_duration_s)
            if self.budget_ledger is not None
            else None
        )

        self._slots.acquire()
        proc_slot_fh: Any | None = None
        sandbox: Sandbox | None = None
        started_at = time.monotonic()
        episode_deadline: float | None = None
        body_exc: BaseException | None = None
        setup_err_to_raise: Exception | None = None
        delete_err_to_raise: SandboxDeleteError | None = None
        try:
            proc_slot_fh = self._proc_slots.acquire(timeout_s=self.slot_acquire_timeout_s)
            started_at = time.monotonic()
            episode_deadline = started_at + self.max_episode_s
            work_deadline = episode_deadline - self.delete_grace_s
            create_err_msg: str | None = None
            create_is_timeout = False
            try:
                sandbox = self._create_sandbox_clamped(work_deadline, episode_deadline)
            except SandboxDeleteError as create_del_err:
                with self._stats_lock:
                    self.stats["failed_create"] += 1
                    self.stats["delete_failed"] += 1
                if reservation is not None and self.budget_ledger is not None:
                    self.budget_ledger.mark_ambiguous(reservation)
                    reservation = None
                if proc_slot_fh is not None:
                    orphan_name = str(
                        getattr(create_del_err, "_sandbox_name", "") or f"ambiguous_create_{uuid.uuid4().hex[:8]}"
                    )
                    self._proc_slots.taint_and_release(
                        proc_slot_fh,
                        sandbox_name=orphan_name,
                        expires_at=time.time() + self.idle_ttl_s + DEFAULT_TAINTED_SLOT_BUFFER_S,
                    )
                    proc_slot_fh = None
                delete_err_to_raise = SandboxDeleteError(self._sanitize_error(create_del_err))
            except SandboxEpisodeTimeoutError as create_to:
                with self._stats_lock:
                    self.stats["failed_create"] += 1
                if reservation is not None and self.budget_ledger is not None:
                    self.budget_ledger.mark_ambiguous(reservation)
                    reservation = None
                if proc_slot_fh is not None:
                    self._proc_slots.taint_and_release(
                        proc_slot_fh,
                        sandbox_name=f"ambiguous_create_{uuid.uuid4().hex[:8]}",
                        expires_at=time.time() + self.idle_ttl_s + DEFAULT_TAINTED_SLOT_BUFFER_S,
                    )
                    proc_slot_fh = None
                create_err_msg = self._sanitize_error(create_to)
                create_is_timeout = True
            except Exception as create_err:
                with self._stats_lock:
                    self.stats["failed_create"] += 1
                ambiguous = self._is_ambiguous_create_error(create_err)
                if reservation is not None and self.budget_ledger is not None:
                    if ambiguous:
                        self.budget_ledger.mark_ambiguous(reservation)
                    else:
                        self.budget_ledger.release_unbilled(reservation)
                    reservation = None
                if proc_slot_fh is not None and ambiguous:
                    self._proc_slots.taint_and_release(
                        proc_slot_fh,
                        sandbox_name=f"ambiguous_create_{uuid.uuid4().hex[:8]}",
                        expires_at=time.time() + self.idle_ttl_s + DEFAULT_TAINTED_SLOT_BUFFER_S,
                    )
                    proc_slot_fh = None
                create_err_msg = f"Failed to create sandbox: {self._sanitize_error(create_err)}"
            if create_err_msg is not None:
                setup_err_to_raise = (
                    SandboxEpisodeTimeoutError(create_err_msg)
                    if create_is_timeout
                    else SandboxInfraError(create_err_msg)
                )

            if delete_err_to_raise is None and setup_err_to_raise is None and sandbox is not None:
                with self._stats_lock:
                    self.stats["created"] += 1
                    self.stats["current_live"] += 1
                    self._episode_deadlines[sandbox.name] = episode_deadline
                    self._work_deadlines[sandbox.name] = work_deadline
                    if self.stats["current_live"] > self.stats["max_concurrent_observed"]:
                        self.stats["max_concurrent_observed"] = self.stats["current_live"]

                try:
                    self._check_episode_not_expired(sandbox)
                    dirs = {"/workspace", "/halo_exec"}
                    for rel in validated_files:
                        parent = pathlib.PurePosixPath("/workspace", rel).parent
                        dirs.add(str(parent))
                    mkdir_cmd = "mkdir -p " + " ".join(shlex.quote(d) for d in sorted(dirs))
                    mkdir_proc = self._run_clamped(
                        sandbox,
                        mkdir_cmd,
                        requested_deadline=DEFAULT_SANDBOX_EXEC_DEADLINE_S,
                    )
                    if not mkdir_proc.completed:
                        setup_err_to_raise = SandboxInfraError(
                            f"Sandbox mkdir failed (status={mkdir_proc.status}, rc={mkdir_proc.exit_code}): "
                            f"{self._sanitize_error(mkdir_proc.stderr or '', max_len=200)}"
                        )
                    else:
                        for rel, content in validated_files.items():
                            self._write_file_clamped(sandbox, f"/workspace/{rel}", content)
                        self._check_episode_not_expired(sandbox)
                except SandboxEpisodeTimeoutError as ep_err:
                    setup_err_to_raise = SandboxEpisodeTimeoutError(str(ep_err))
                except SandboxInfraError as infra_err:
                    setup_err_to_raise = SandboxInfraError(self._sanitize_error(infra_err))
                except Exception as misc_err:
                    setup_err_to_raise = SandboxInfraError(self._sanitize_error(misc_err))

            if delete_err_to_raise is None and setup_err_to_raise is None and sandbox is not None:
                try:
                    yield sandbox
                except BaseException as exc:
                    body_exc = exc
        finally:
            try:
                if sandbox is not None:
                    with self._stats_lock:
                        ep_dl = self._episode_deadlines.pop(sandbox.name, episode_deadline)
                        self._work_deadlines.pop(sandbox.name, None)
                    try:
                        self._delete_sandbox_clamped(sandbox.name, ep_dl)
                        with self._stats_lock:
                            self.stats["deleted"] += 1
                    except Exception as del_err:
                        if self._is_sandbox_gone_error(del_err):
                            with self._stats_lock:
                                self.stats["deleted"] += 1
                        else:
                            safe_del = self._sanitize_error(del_err, max_len=200)
                            with self._stats_lock:
                                self.stats["delete_failed"] += 1
                            try:
                                self._record_orphan(sandbox.name, safe_del)
                            except OSError:
                                pass
                            if reservation is not None and self.budget_ledger is not None:
                                self.budget_ledger.mark_ambiguous(reservation)
                                reservation = None
                            if proc_slot_fh is not None:
                                self._proc_slots.taint_and_release(
                                    proc_slot_fh,
                                    sandbox_name=sandbox.name,
                                    expires_at=time.time() + self.idle_ttl_s + DEFAULT_TAINTED_SLOT_BUFFER_S,
                                )
                                proc_slot_fh = None
                            delete_err_to_raise = SandboxDeleteError(
                                f"Failed to delete sandbox {sandbox.name}: {safe_del}"
                            )
                    finally:
                        with self._stats_lock:
                            self.stats["current_live"] = max(0, self.stats["current_live"] - 1)
                    if (
                        body_exc is None
                        and setup_err_to_raise is None
                        and delete_err_to_raise is None
                        and ep_dl is not None
                        and time.monotonic() > ep_dl
                    ):
                        setup_err_to_raise = SandboxEpisodeTimeoutError(
                            f"Sandbox {sandbox.name} exceeded episode wall-clock deadline ({self.max_episode_s:.1f}s) during delete"
                        )
                if reservation is not None and self.budget_ledger is not None:
                    if sandbox is None:
                        self.budget_ledger.release_unbilled(reservation)
                    else:
                        self.budget_ledger.settle_sandbox(reservation, elapsed_s=time.monotonic() - started_at)
            finally:
                try:
                    if proc_slot_fh is not None:
                        self._proc_slots.release(proc_slot_fh)
                finally:
                    self._slots.release()

        # Use `from None` so `__suppress_context__ = True` (note: CPython's `with` protocol still
        # attaches an active body exception to `__context__` on `__exit__`; use `run_with_sandbox`
        # to guarantee `__context__ is None` even on simultaneous body + delete failure).
        if delete_err_to_raise is not None and not isinstance(body_exc, BudgetExceededError):
            err = SandboxDeleteError(str(delete_err_to_raise))
            err.__context__ = None
            raise err from None
        if setup_err_to_raise is not None:
            setup_err_to_raise.__context__ = None
            raise setup_err_to_raise from None
        if body_exc is not None:
            raise body_exc from None

    def exec_in_sandbox(
        self,
        sandbox: Sandbox,
        *,
        code: str,
        lang: str = "python",
        restart: bool = False,
        deadline: float = DEFAULT_SANDBOX_EXEC_DEADLINE_S,
    ) -> SandboxExecResult:
        self._remaining_episode_s(sandbox, deadline)
        with self._stats_lock:
            self._step_counter += 1
            step_id = self._step_counter
            self.stats["exec_calls"] += 1

        lang_norm = (lang or "python").strip().lower()
        if lang_norm not in ("python", "bash", "js"):
            return SandboxExecResult(exit_code=2, stdout="", stderr=f"Unsupported exec lang: {lang_norm!r}", status="failed")

        ext = {"python": "py", "bash": "sh", "js": "js"}[lang_norm]
        script_path = f"/halo_exec/step_{step_id}.{ext}"
        self._write_file_clamped(sandbox, script_path, code)

        reset_prefix = "rm -f /halo_exec/.session_env && " if restart else ""
        if lang_norm == "python":
            cmd = f"{reset_prefix}cd /workspace && PYTHONPATH=/workspace python3 {shlex.quote(script_path)}"
        elif lang_norm == "bash":
            cmd = f"{reset_prefix}cd /workspace && bash {shlex.quote(script_path)}"
        else:
            cmd = f"{reset_prefix}cd /workspace && node {shlex.quote(script_path)}"

        proc = self._run_clamped(sandbox, cmd, requested_deadline=deadline)
        return SandboxExecResult(
            exit_code=-1 if proc.exit_code is None else int(proc.exit_code),
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            status=proc.status or "unknown",
        )

    def extract_candidate_artifacts(
        self,
        sandbox: Sandbox,
        expected_artifacts: Sequence[str],
    ) -> tuple[dict[str, str] | None, str]:
        """Extract ONLY validated, size-bounded, non-symlink allowlisted artifacts from candidate VM."""
        self._remaining_episode_s(sandbox, DEFAULT_SANDBOX_EXEC_DEADLINE_S)
        clean_rels = [validate_rel_path(r) for r in expected_artifacts]
        self._write_file_clamped(sandbox, "/halo_exec/_extract_artifacts.py", _ARTIFACT_EXTRACT_SCRIPT)
        cmd = (
            f"python3 /halo_exec/_extract_artifacts.py {MAX_ARTIFACT_BYTES} "
            f"{shlex.quote(json.dumps(clean_rels))}"
        )
        proc = self._run_clamped(sandbox, cmd, requested_deadline=DEFAULT_SANDBOX_EXEC_DEADLINE_S)
        if not proc.completed:
            return None, f"extract_failed(rc={proc.exit_code}): {self._sanitize_error(proc.stderr or proc.status, max_len=200)}"
        try:
            payload = json.loads(proc.stdout.strip())
        except json.JSONDecodeError:
            return None, "extract_invalid_json"
        errors = payload.get("errors") or []
        if errors:
            return None, f"extract_errors:{','.join(str(e) for e in errors)}"
        raw_files = payload.get("files") or {}
        if set(raw_files.keys()) != set(clean_rels):
            return None, f"extract_key_mismatch(got={sorted(raw_files.keys())},want={sorted(clean_rels)})"
        decoded: dict[str, str] = {}
        for rel in clean_rels:
            raw_bytes = base64.b64decode(raw_files[rel].encode("ascii"), validate=True)
            if len(raw_bytes) > MAX_ARTIFACT_BYTES:
                return None, f"extract_oversize:{rel}"
            decoded[rel] = raw_bytes.decode("utf-8")
        return decoded, "ok"

    def verify_single_turn_code(self, *, code: str, language: str) -> tuple[bool, str]:
        """Secondary microVM syntax/compile verification for Arm A Python / shell solutions."""
        lang = language.strip().lower()
        if lang not in ("python", "py", "bash", "sh", "shell"):
            return True, "sandbox_skipped_unsupported_lang"

        def _body(sandbox: Sandbox) -> tuple[bool, str]:
            if lang in ("python", "py"):
                self._write_file_clamped(sandbox, "/workspace/candidate.py", code)
                proc = self._run_clamped(
                    sandbox,
                    "cd /workspace && python3 -m py_compile /workspace/candidate.py && echo SANDBOX_OK",
                    requested_deadline=DEFAULT_SANDBOX_EXEC_DEADLINE_S,
                )
            else:
                self._write_file_clamped(sandbox, "/workspace/candidate.sh", code)
                proc = self._run_clamped(
                    sandbox,
                    "cd /workspace && bash -n /workspace/candidate.sh && echo SANDBOX_OK",
                    requested_deadline=DEFAULT_SANDBOX_EXEC_DEADLINE_S,
                )
            ok = proc.completed and ("SANDBOX_OK" in (proc.stdout or ""))
            diag = self._sanitize_error((proc.stderr or proc.stdout or proc.status).strip(), max_len=300)
            return ok, diag

        try:
            return self.run_with_sandbox(None, _body)
        except SandboxDeleteError:
            return False, "sandbox_delete_failed"
        except SandboxEpisodeTimeoutError:
            return False, "sandbox_episode_timeout"


# ---------------------------------------------------------------------------
# 4. Trusted Isolated Artifact Verifier (P0-3: strict untrusted probe + host oracle)
# ---------------------------------------------------------------------------


def _strict_json_eq(got: Any, want: Any) -> bool:
    """Type-strict recursive JSON equality (`True != 1`, `1 != 1.0`)."""
    if type(got) is not type(want):
        return False
    if isinstance(want, list):
        return len(got) == len(want) and all(_strict_json_eq(a, b) for a, b in zip(got, want))
    if isinstance(want, dict):
        return set(got.keys()) == set(want.keys()) and all(_strict_json_eq(got[k], want[k]) for k in want)
    if isinstance(want, float):
        return math.isfinite(got) and got == want
    return got == want


def _safe_float(val: Any) -> float | None:
    """Convert a candidate JSON number to a finite float, returning None on bool/overflow/type errors."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        f = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    return f if math.isfinite(f) else None


def _is_finite_number(val: Any) -> bool:
    return _safe_float(val) is not None


def _evaluate_oracle_spec(
    probe_data: dict[str, Any],
    spec: dict[str, Any],
    *,
    host_elapsed_s: float | None = None,
) -> tuple[bool, str]:
    """Trusted host-side oracle evaluator (NEVER executes or imports candidate code; never crashes on malformed output)."""
    if not isinstance(spec, dict) or not spec:
        return False, "empty_oracle_spec"
    if not isinstance(probe_data, dict):
        return False, "malformed_probe_output:not_dict"

    try:
        max_host_s = spec.get("max_host_elapsed_s")
        if max_host_s is not None and host_elapsed_s is not None:
            if float(host_elapsed_s) >= float(max_host_s):
                return False, f"host_elapsed_exceeded:{host_elapsed_s:.3f}s>={float(max_host_s):.3f}s"

        for key, want in (spec.get("exact") or {}).items():
            if key not in probe_data:
                return False, f"missing_key:{key}"
            if not _strict_json_eq(probe_data[key], want):
                return False, f"exact_mismatch:{key}"

        for item in spec.get("float_close") or ():
            key = str(item["key"])
            want = float(item["want"])
            tol = float(item["tol"])
            if key not in probe_data:
                return False, f"missing_key:{key}"
            got_f = _safe_float(probe_data[key])
            if got_f is None or abs(got_f - want) >= tol:
                return False, f"float_mismatch:{key}"

        for item in spec.get("float_list_close") or ():
            key = str(item["key"])
            want_list = item["want"]
            tol = float(item["tol"])
            sum_one_tol = item.get("sum_one_tol")
            if key not in probe_data:
                return False, f"missing_key:{key}"
            got = probe_data[key]
            if not isinstance(got, list) or len(got) != len(want_list):
                return False, f"list_shape_mismatch:{key}"
            got_fs = [_safe_float(x) for x in got]
            if any(x is None for x in got_fs):
                return False, f"non_finite_list:{key}"
            vals = [float(x) for x in got_fs if x is not None]
            if sum_one_tol is not None and abs(sum(vals) - 1.0) >= float(sum_one_tol):
                return False, f"sum_not_one:{key}"
            if not all(abs(a - float(b)) < tol for a, b in zip(vals, want_list)):
                return False, f"float_list_mismatch:{key}"

        for item in spec.get("float_range") or ():
            key = str(item["key"])
            lo = float(item["lo"])
            hi = float(item["hi"])
            if key not in probe_data:
                return False, f"missing_key:{key}"
            got_f = _safe_float(probe_data[key])
            if got_f is None or not (lo <= got_f <= hi):
                return False, f"range_mismatch:{key}"

        for item in spec.get("bool_rate_match") or ():
            k1 = str(item["key1"])
            k2 = str(item["key2"])
            expected_len = int(item["length"])
            lo = float(item["lo"])
            hi = float(item["hi"])
            if k1 not in probe_data or k2 not in probe_data:
                return False, f"missing_key:{k1}/{k2}"
            v1 = probe_data[k1]
            v2 = probe_data[k2]
            if not isinstance(v1, list) or not isinstance(v2, list) or len(v1) != expected_len or len(v2) != expected_len:
                return False, f"bool_list_shape_mismatch:{k1}"
            if not all(type(x) is bool for x in v1) or not all(type(x) is bool for x in v2):
                return False, f"bool_list_type_mismatch:{k1}"
            if v1 != v2:
                return False, f"nondeterministic:{k1}"
            rate = sum(1 for x in v1 if x) / float(expected_len)
            if not (lo <= rate <= hi):
                return False, f"rate_out_of_range:{k1}={rate:.4f}"

        for item in spec.get("dag_order") or ():
            key = str(item["key"])
            nodes = list(item["nodes"])
            edges = [tuple(e) for e in item["edges"]]
            if key not in probe_data:
                return False, f"missing_key:{key}"
            got = probe_data[key]
            if not isinstance(got, list) or len(got) != len(nodes):
                return False, f"dag_nodes_mismatch:{key}"
            try:
                got_set = set(got)
            except TypeError:
                return False, f"malformed_probe_output:dag_unhashable:{key}"
            if got_set != set(nodes):
                return False, f"dag_nodes_mismatch:{key}"
            pos = {n: i for i, n in enumerate(got)}
            for u, v in edges:
                if pos[u] >= pos[v]:
                    return False, f"dag_order_violation:{key}:{u}->{v}"

        for item in spec.get("markov_stationary") or ():
            key = str(item["key"])
            mat = item["matrix"]
            tol = float(item["tol"])
            if key not in probe_data:
                return False, f"missing_key:{key}"
            pi = probe_data[key]
            n = len(mat)
            if not isinstance(pi, list) or len(pi) != n:
                return False, f"markov_shape:{key}"
            pif_opt = [_safe_float(x) for x in pi]
            if any(x is None for x in pif_opt):
                return False, f"markov_shape:{key}"
            pif = [float(x) for x in pif_opt if x is not None]
            if abs(sum(pif) - 1.0) >= 1e-6:
                return False, f"markov_sum:{key}"
            pi_next = [sum(pif[i] * float(mat[i][j]) for i in range(n)) for j in range(n)]
            if not all(abs(a - b) < tol for a, b in zip(pif, pi_next)):
                return False, f"markov_not_stationary:{key}"
            if pif[0] <= float(item["min_0"]) or pif[-1] >= float(item["max_last"]):
                return False, f"markov_bounds:{key}"

        for item in spec.get("raises") or ():
            key = str(item["key"])
            want_exc = str(item["exc_type"])
            if key not in probe_data:
                return False, f"missing_key:{key}"
            obs = probe_data[key]
            if not isinstance(obs, dict):
                return False, f"raises_not_dict:{key}"
            if obs.get("outcome") != "exception":
                return False, f"did_not_raise:{key}"
            exc_module = obs.get("exc_module")
            exc_qualname = obs.get("exc_qualname")
            builtin_mro = obs.get("builtin_mro")
            if type(exc_module) is not str or not exc_module:
                return False, f"malformed_raises_module:{key}"
            if type(exc_qualname) is not str or not exc_qualname:
                return False, f"malformed_raises_qualname:{key}"
            if not isinstance(builtin_mro, list) or not all(type(c) is str for c in builtin_mro):
                return False, f"malformed_raises_builtin_mro:{key}"
            if exc_module == "builtins" and exc_qualname not in builtin_mro:
                return False, f"inconsistent_raises_builtin:{key}"
            if want_exc not in builtin_mro:
                return False, f"wrong_exc_type:{key}:got={exc_module}.{exc_qualname}"
    except (TypeError, ValueError, OverflowError, KeyError, RecursionError) as err:
        return False, f"malformed_probe_output:{type(err).__name__}: {str(err)[:120]}"

    return True, "ok"


class IsolatedArtifactVerifier:
    """Evaluates extracted candidate artifacts with a strict untrusted-probe / trusted-host-oracle split.

    (a) Untrusted child probe runs `python3 -I -` inside fresh `RootlessBwrapSandbox`, receiving
        the probe script via stdin (not a writable file), mounting ONLY `cand_ws/` (candidate
        artifacts + readonly fixture data), with ZERO env secrets, ZERO verdict tokens, ZERO
        assertions, and ZERO expected answers. It prints ONLY a single raw JSON object.
    (b) Trusted host parent oracle NEVER imports or executes candidate code: it checks
        `returncode == 0`, size-bounded valid JSON stdout, and runs the expected oracle check.
    """

    def __init__(
        self,
        *,
        base_scratch_dir: pathlib.Path | None = None,
        mem_limit_mb: int = 512,
        tasks_max: int = 32,
        timeout_s: float = 15.0,
        max_stdout_bytes: int = MAX_PROBE_STDOUT_BYTES,
    ) -> None:
        self.base_scratch_dir = pathlib.Path(base_scratch_dir) if base_scratch_dir is not None else None
        self.mem_limit_mb = int(mem_limit_mb)
        self.tasks_max = int(tasks_max)
        self.timeout_s = float(timeout_s)
        self.max_stdout_bytes = int(max_stdout_bytes)

    def verify(
        self,
        *,
        task_id: str,
        candidate_artifacts: dict[str, str],
        readonly_data_files: dict[str, str] | None,
        probe_script: str,
        oracle_spec: dict[str, Any] | None = None,
        oracle_fn: Callable[[dict[str, Any], str], tuple[bool, str]] | None = None,
        final_answer: str = "",
    ) -> tuple[bool, str]:
        if oracle_spec is None and oracle_fn is None:
            return False, "missing_host_oracle"

        # Untrusted probe wrapper: binds stdlib references BEFORE exposing `cand_ws`,
        # redirects candidate prints away from stdout, and emits ONLY a raw JSON dict.
        # Contains ZERO expected answers, ZERO assertions, ZERO timing verdicts, and ZERO verdict tokens.
        probe_wrapper = (
            "import base64, bisect, builtins as _builtins_mod, cmath, collections, hashlib, heapq, io, json, math, os, pathlib, random, re, struct, sys, zlib\n"
            "_real_stdout = sys.stdout\n"
            "_json_dumps = json.dumps\n"
            "_builtin_types = {n: v for n, v in vars(_builtins_mod).items() if isinstance(v, type)}\n"
            "def _capture_call(_fn, *_args, **_kwargs):\n"
            "    try:\n"
            "        _v = _fn(*_args, **_kwargs)\n"
            "    except BaseException as _e:\n"
            "        _t = type(_e)\n"
            "        return {\n"
            "            'outcome': 'exception',\n"
            "            'exc_type': _t.__name__,\n"
            "            'exc_module': _t.__module__,\n"
            "            'exc_qualname': _t.__qualname__,\n"
            "            'builtin_mro': [c.__name__ for c in _t.__mro__ if c.__module__ == 'builtins' and _builtin_types.get(c.__name__) is c],\n"
            "            'mro': [c.__name__ for c in _t.__mro__],\n"
            "        }\n"
            "    return {'outcome': 'return', 'type': type(_v).__name__, 'value': _v}\n"
            "sys.stdout = io.StringIO()\n"
            "WORKSPACE = pathlib.Path('cand_ws').resolve()\n"
            "os.chdir(str(WORKSPACE))\n"
            "sys.path.append(str(WORKSPACE))\n"
            "_probe_result = {}\n"
            f"{probe_script}\n"
            "_payload = _json_dumps(_probe_result, ensure_ascii=False, allow_nan=False)\n"
            "_real_stdout.write(_payload + '\\n')\n"
            "_real_stdout.flush()\n"
        )

        probe_timeout_s = self.timeout_s
        if isinstance(oracle_spec, dict) and oracle_spec.get("max_host_elapsed_s") is not None:
            probe_timeout_s = min(probe_timeout_s, float(oracle_spec["max_host_elapsed_s"]))

        created_scratch: pathlib.Path | None = None
        if self.base_scratch_dir is not None:
            tmp_root = self.base_scratch_dir
            tmp_root.mkdir(parents=True, exist_ok=True)
        else:
            created_scratch = pathlib.Path.cwd() / ".scratch" / f"verify_{os.getpid()}_{uuid.uuid4().hex[:6]}"
            created_scratch.mkdir(parents=True, exist_ok=True)
            tmp_root = created_scratch

        try:
            sb = RootlessBwrapSandbox(
                mem_limit_mb=self.mem_limit_mb,
                tasks_max=self.tasks_max,
                max_capture_bytes=self.max_stdout_bytes + 4096,
                base_tmp_dir=str(tmp_root),
            )
            with sb.open_session() as ss:
                # Stage ONLY read-only fixture data and allowlisted candidate artifacts under `cand_ws/`.
                if readonly_data_files:
                    for rel, content in sorted(readonly_data_files.items()):
                        clean = validate_rel_path(rel)
                        ss.write_file(f"cand_ws/{clean}", content)
                for rel, content in sorted(candidate_artifacts.items()):
                    clean = validate_rel_path(rel)
                    ss.write_file(f"cand_ws/{clean}", content)

                t_host_start = time.monotonic()
                res = sb._exec_in_bwrap(
                    ss.workdir,
                    (sb.jail_python, "-I", "-"),
                    stdin_bytes=probe_wrapper.encode("utf-8"),
                    timeout=probe_timeout_s,
                    fsize_bytes=sb.fsize_bytes,
                )
                host_elapsed_s = time.monotonic() - t_host_start
            if res.timed_out:
                return False, "isolated_verifier_timeout"
            if res.error:
                return False, f"isolated_verifier_error:{res.error[:200]}"
            if res.returncode != 0:
                return False, f"probe_nonzero(rc={res.returncode}): {(res.stderr or '')[:200]}"
            raw_out = res.stdout.strip()
            if not raw_out:
                return False, "empty_probe_stdout"
            if len(raw_out.encode("utf-8")) > self.max_stdout_bytes:
                return False, "probe_stdout_oversize"
            if "\n" in raw_out:
                return False, "probe_stdout_multiline"
            try:
                probe_data = json.loads(raw_out)
            except (json.JSONDecodeError, ValueError, TypeError, RecursionError) as parse_err:
                return False, f"malformed_probe_output:{type(parse_err).__name__}: {str(parse_err)[:120]}"
            if not isinstance(probe_data, dict):
                return False, "malformed_probe_output:non_dict_json"

            # Trusted host-side oracle evaluation (candidate code is never imported here).
            try:
                if oracle_spec is not None:
                    ok_spec, diag_spec = _evaluate_oracle_spec(
                        probe_data,
                        oracle_spec,
                        host_elapsed_s=host_elapsed_s,
                    )
                    if not ok_spec:
                        return False, f"{task_id}:{diag_spec}"
                if oracle_fn is not None:
                    ok_fn, diag_fn = oracle_fn(probe_data, final_answer)
                    if not ok_fn:
                        return False, f"{task_id}:{diag_fn}"
            except (TypeError, ValueError, OverflowError, KeyError, RecursionError) as eval_err:
                return False, f"{task_id}:malformed_probe_output:{type(eval_err).__name__}: {str(eval_err)[:120]}"
            return True, "ok"
        finally:
            if created_scratch is not None and created_scratch.exists():
                shutil.rmtree(created_scratch, ignore_errors=True)
                with contextlib.suppress(OSError):
                    created_scratch.parent.rmdir()


# ---------------------------------------------------------------------------
# 5. Arm B Deterministic Multi-Step Task Suite (48 train + 12 eval)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class MultiTurnSandboxTask:
    task_id: str
    family: str
    split: str
    seed: int
    prompt: str
    workspace_files: dict[str, str]
    expected_artifacts: tuple[str, ...]
    probe_script: str
    oracle_spec: dict[str, Any]
    readonly_data_files: dict[str, str] = dataclasses.field(default_factory=dict)


def _ref_zigzag_uleb128_b64(v: int) -> str:
    """Host reference canonical ZigZag + unsigned LEB128 encoding as base64."""
    zz = (v << 1) if v >= 0 else ((-v << 1) - 1)
    out = bytearray()
    while True:
        byte = zz & 0x7F
        zz >>= 7
        if zz:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return base64.b64encode(bytes(out)).decode("ascii")


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _make_debug_fix_tasks(split: str, base_seed: int) -> list[MultiTurnSandboxTask]:
    """Family 1: Buggy Python modules with untrusted hidden probes + host oracles (8 train + 2 eval)."""
    specs: dict[str, list[tuple[str, str, str, str, str, dict[str, Any]]]] = {
        "train": [
            (
                "lru_eviction",
                "Fix the LRU cache eviction bug in `lru.py` so `test_lru.py` passes cleanly.",
                textwrap.dedent(
                    """\
                    from collections import OrderedDict

                    class LRUCache:
                        def __init__(self, capacity: int) -> None:
                            self.capacity = capacity
                            self._data: OrderedDict[str, int] = OrderedDict()

                        def get(self, key: str) -> int:
                            if key not in self._data:
                                return -1
                            self._data.move_to_end(key)
                            return self._data[key]

                        def put(self, key: str, value: int) -> None:
                            if self.capacity <= 0:
                                return
                            if key in self._data:
                                self._data[key] = value
                                return
                            if len(self._data) >= self.capacity:
                                self._data.popitem(last=False)
                            self._data[key] = value
                    """
                ),
                "from lru import LRUCache\nc = LRUCache(2)\nc.put('a', 1); c.put('b', 2); c.put('a', 10); c.put('c', 3)\nassert c.get('a') == 10 and c.get('b') == -1 and c.get('c') == 3\nprint('ALL_OK')\n",
                "from lru import LRUCache\nc = LRUCache(3)\nc.put('k1', 1); c.put('k2', 2); c.put('k3', 3)\nc.put('k1', 11); c.put('k2', 22); c.put('k4', 44)\nc0 = LRUCache(0); c0.put('z', 9)\n_probe_result = {'k3': c.get('k3'), 'k1': c.get('k1'), 'k2': c.get('k2'), 'k4': c.get('k4'), 'c0_z': c0.get('z')}\n",
                {"exact": {"k3": -1, "k1": 11, "k2": 22, "k4": 44, "c0_z": -1}},
            ),
            (
                "interval_merge",
                "Fix the interval merger in `intervals.py` so unsorted and touching intervals merge properly.",
                textwrap.dedent(
                    """\
                    def merge_intervals(items: list[tuple[int, int]]) -> list[tuple[int, int]]:
                        if not items:
                            return []
                        out = [items[0]]
                        for s, e in items[1:]:
                            ps, pe = out[-1]
                            if s < pe:
                                out[-1] = (ps, max(pe, e))
                            else:
                                out.append((s, e))
                        return out
                    """
                ),
                "from intervals import merge_intervals\nassert merge_intervals([(5, 7), (1, 3), (3, 5)]) == [(1, 7)]\nprint('ALL_OK')\n",
                "from intervals import merge_intervals\nr1 = merge_intervals([(12, 15), (-5, -2), (-2, 0), (4, 8), (6, 7), (8, 12)])\nr2 = merge_intervals([])\n_probe_result = {'r1': r1, 'r2': r2}\n",
                {"exact": {"r1": [[-5, 0], [4, 15]], "r2": []}},
            ),
            (
                "topo_cycle",
                "Fix `topo.py` so cyclic graphs raise `ValueError` and ties break lexicographically.",
                textwrap.dedent(
                    """\
                    from collections import deque

                    def topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:
                        indeg = {n: 0 for n in nodes}
                        adj = {n: [] for n in nodes}
                        for u, v in edges:
                            adj[u].append(v)
                            indeg[v] += 1
                        q = deque([n for n in nodes if indeg[n] == 0])
                        out = []
                        while q:
                            u = q.popleft()
                            out.append(u)
                            for v in adj[u]:
                                indeg[v] -= 1
                                if indeg[v] == 0:
                                    q.append(v)
                        return out
                    """
                ),
                "from topo import topo_sort\nassert topo_sort(['c', 'a', 'b'], [('b', 'c')]) == ['a', 'b', 'c']\nprint('ALL_OK')\n",
                "from topo import topo_sort\norder = topo_sort(['e', 'd', 'b', 'c', 'a'], [('b', 'e'), ('a', 'c'), ('c', 'd')])\ncycle_obs = _capture_call(topo_sort, ['p', 'q', 'r'], [('p', 'q'), ('q', 'r'), ('r', 'p')])\n_probe_result = {'order': order, 'cycle_obs': cycle_obs}\n",
                {"exact": {"order": ["a", "b", "c", "d", "e"]}, "raises": [{"key": "cycle_obs", "exc_type": "ValueError"}]},
            ),
            (
                "csv_quoted",
                "Fix the RFC-4180 CSV line parser in `csv_line.py` so quoted commas and escaped quotes parse accurately.",
                "def parse_csv_line(line: str) -> list[str]:\n    return [part.strip('\"') for part in line.split(',')]\n",
                "from csv_line import parse_csv_line\nassert parse_csv_line('a,\"b,c\",d') == ['a', 'b,c', 'd']\nprint('ALL_OK')\n",
                "from csv_line import parse_csv_line\nr1 = parse_csv_line('\"alpha, \"\"beta\"\"\",99,\"\",tail')\nr2 = parse_csv_line('k1,k2,')\n_probe_result = {'r1': r1, 'r2': r2}\n",
                {"exact": {"r1": ['alpha, "beta"', "99", "", "tail"], "r2": ["k1", "k2", ""]}},
            ),
            (
                "token_bucket",
                "Fix `limiter.py` so token refill clamps at capacity and rejected calls do not deduct tokens.",
                textwrap.dedent(
                    """\
                    class TokenBucket:
                        def __init__(self, capacity: float, rate: float) -> None:
                            self.capacity = float(capacity)
                            self.rate = float(rate)
                            self.tokens = float(capacity)
                            self.last_t = 0.0

                        def allow(self, now: float, cost: float = 1.0) -> bool:
                            dt = max(0.0, now - self.last_t)
                            self.last_t = now
                            self.tokens += dt * self.rate
                            self.tokens -= cost
                            return self.tokens >= 0.0
                    """
                ),
                "from limiter import TokenBucket\ntb = TokenBucket(5.0, 1.0)\nassert tb.allow(10.0, 4.0) and not tb.allow(10.0, 2.0) and tb.allow(10.0, 1.0)\nprint('ALL_OK')\n",
                "from limiter import TokenBucket\ntb = TokenBucket(8.0, 2.0)\nseq = [tb.allow(500.0, 9.0), tb.allow(500.0, 7.0), tb.allow(500.0, 2.0), tb.allow(500.0, 1.0), tb.allow(501.5, 3.0)]\n_probe_result = {'seq': seq}\n",
                {"exact": {"seq": [False, True, False, True, True]}},
            ),
            (
                "trie_prefix",
                "Fix `trie.py` so duplicate word inserts do not inflate `count_prefix` and `contains` checks exact words.",
                textwrap.dedent(
                    """\
                    class Trie:
                        def __init__(self) -> None:
                            self.children: dict[str, "Trie"] = {}
                            self.prefix_count = 0
                            self.end = False

                        def insert(self, word: str) -> None:
                            node = self
                            for ch in word:
                                node = node.children.setdefault(ch, Trie())
                                node.prefix_count += 1
                            node.end = True

                        def contains(self, word: str) -> bool:
                            node = self
                            for ch in word:
                                if ch not in node.children:
                                    return False
                                node = node.children[ch]
                            return True

                        def count_prefix(self, prefix: str) -> int:
                            node = self
                            for ch in prefix:
                                if ch not in node.children:
                                    return 0
                                node = node.children[ch]
                            return node.prefix_count
                    """
                ),
                "from trie import Trie\nt = Trie()\nfor w in ['cat', 'car', 'cat']: t.insert(w)\nassert t.contains('cat') and not t.contains('ca') and t.count_prefix('ca') == 2\nprint('ALL_OK')\n",
                "from trie import Trie\nt = Trie()\nfor w in ['delta', 'deluxe', 'delta', 'del', 'gamma', 'del']: t.insert(w)\n_probe_result = {'contains': [t.contains('del'), t.contains('de'), t.contains('delu')], 'counts': [t.count_prefix('del'), t.count_prefix('g'), t.count_prefix('q')]}\n",
                {"exact": {"contains": [True, False, False], "counts": [3, 1, 0]}},
            ),
            (
                "json_pointer",
                "Fix RFC-6901 JSON Pointer resolution in `jptr.py` (`~1` -> `/` and `~0` -> `~` order + list indices).",
                textwrap.dedent(
                    """\
                    def resolve_pointer(doc, pointer: str):
                        if pointer == "":
                            return doc
                        if not pointer.startswith("/"):
                            raise ValueError("pointer must start with /")
                        cur = doc
                        for raw in pointer.split("/")[1:]:
                            tok = raw.replace("~0", "~").replace("~1", "/")
                            cur = cur[int(tok)] if isinstance(cur, list) else cur[tok]
                        return cur
                    """
                ),
                "from jptr import resolve_pointer\nassert resolve_pointer({'a/b': {'~1': [10, 20]}}, '/a~1b/~01/1') == 20\nprint('ALL_OK')\n",
                "from jptr import resolve_pointer\ndoc = {'x/y~z': {'~1': [{'': 77}, {'~0': 88}]}}\n_probe_result = {'v1': resolve_pointer(doc, '/x~1y~0z/~01/0/'), 'v2': resolve_pointer(doc, '/x~1y~0z/~01/1/~00'), 'v3': resolve_pointer(doc, '')}\n",
                {"exact": {"v1": 77, "v2": 88, "v3": {"x/y~z": {"~1": [{"": 77}, {"~0": 88}]}}}},
            ),
            (
                "semver_compare",
                "Fix semantic version comparison in `semver.py` (numeric major/minor/patch and prerelease < release).",
                "def compare_semver(a: str, b: str) -> int:\n    return 0 if a == b else (-1 if a < b else 1)\n",
                "from semver import compare_semver\nassert compare_semver('1.10.0', '1.2.0') == 1\nassert compare_semver('1.0.0-alpha.1', '1.0.0') == -1\nprint('ALL_OK')\n",
                "from semver import compare_semver\npairs = [('0.12.0', '0.3.9'), ('3.0.0-rc.2', '3.0.0-rc.10'), ('3.0.0-rc.10', '3.0.0'), ('3.0.0+sha1', '3.0.0+sha2'), ('1.0.0-1', '1.0.0-alpha')]\n_probe_result = {'res': [compare_semver(a, b) for a, b in pairs]}\n",
                {"exact": {"res": [1, -1, -1, 0, -1]}},
            ),
        ],
        "eval": [
            (
                "bsearch_bounds",
                "Fix `lower_bound` and `upper_bound` in `bsearch.py`.",
                "def lower_bound(a, x):\n    lo, hi = 0, len(a) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if a[mid] < x: lo = mid + 1\n        else: hi = mid\n    return lo\ndef upper_bound(a, x): return lower_bound(a, x) + 1\n",
                "from bsearch import lower_bound, upper_bound\nassert lower_bound([1,2,2,4], 2) == 1 and upper_bound([1,2,2,4], 2) == 3\nprint('ALL_OK')\n",
                "from bsearch import lower_bound, upper_bound\n_probe_result = {'vals': [lower_bound([1,3,3,3,7], 3), upper_bound([1,3,3,3,7], 3), lower_bound([1,2], 9), upper_bound([], 1)]}\n",
                {"exact": {"vals": [1, 4, 2, 0]}},
            ),
            (
                "rle_codec",
                "Fix multi-digit run-length decoding in `rle.py`.",
                "def encode(s: str) -> str:\n    if not s: return ''\n    out, c, n = [], s[0], 1\n    for ch in s[1:]:\n        if ch == c: n += 1\n        else: out.append(f'{n}{c}'); c, n = ch, 1\n    out.append(f'{n}{c}')\n    return ''.join(out)\ndef decode(s: str) -> str:\n    return ''.join(int(s[i]) * s[i+1] for i in range(0, len(s), 2))\n",
                "from rle import encode, decode\nassert decode(encode('a'*12 + 'b'*3)) == 'a'*12 + 'b'*3\nprint('ALL_OK')\n",
                "from rle import encode, decode\n_probe_result = {'r1': decode(encode('m'*33 + 'n'*14 + 'p')), 'r2': decode('')}\n",
                {"exact": {"r1": "m" * 33 + "n" * 14 + "p", "r2": ""}},
            ),
        ],
    }

    mod_names = {
        "lru_eviction": ("lru.py", "test_lru.py"),
        "interval_merge": ("intervals.py", "test_intervals.py"),
        "topo_cycle": ("topo.py", "test_topo.py"),
        "csv_quoted": ("csv_line.py", "test_csv_line.py"),
        "token_bucket": ("limiter.py", "test_limiter.py"),
        "trie_prefix": ("trie.py", "test_trie.py"),
        "json_pointer": ("jptr.py", "test_jptr.py"),
        "semver_compare": ("semver.py", "test_semver.py"),
        "bsearch_bounds": ("bsearch.py", "test_bsearch.py"),
        "rle_codec": ("rle.py", "test_rle.py"),
    }

    tasks: list[MultiTurnSandboxTask] = []
    for idx, (slug, desc, buggy_src, test_src, probe_src, oracle_spec) in enumerate(specs[split]):
        mod_file, test_file = mod_names[slug]
        seed = base_seed + (100 if split == "train" else 9100) + idx
        tasks.append(
            MultiTurnSandboxTask(
                task_id=f"bmt_{split}_debug_{slug}",
                family="debug_fix",
                split=split,
                seed=seed,
                prompt=(
                    f"Workspace `/workspace` contains `{mod_file}` and `{test_file}`.\n"
                    f"Task: {desc}\n"
                    f"Inspect the files with `exec`, run `{test_file}`, patch `{mod_file}`, "
                    f"re-run `{test_file}` to confirm it passes, and then provide a concise summary."
                ),
                workspace_files={mod_file: buggy_src, test_file: test_src},
                expected_artifacts=(mod_file,),
                probe_script=probe_src,
                oracle_spec=oracle_spec,
            )
        )
    return tasks


def _make_data_forensics_tasks(split: str, base_seed: int) -> list[MultiTurnSandboxTask]:
    """Family 2: Deterministic multi-file log/CSV/JSONL forensics (8 train + 2 eval)."""
    scenarios: dict[str, list[str]] = {
        "train": [
            "latency_p99_spike",
            "ledger_double_bill",
            "cascade_root_cause",
            "sensor_clock_skew",
            "rss_leak_attribution",
            "manifest_sha_corrupt",
            "warehouse_inventory_delta",
            "slow_query_fingerprint",
        ],
        "eval": ["auth_bruteforce_ip", "cache_hit_ratio_drop"],
    }
    tasks: list[MultiTurnSandboxTask] = []
    for idx, slug in enumerate(scenarios[split]):
        seed = base_seed + (200 if split == "train" else 9200) + idx
        rng = random.Random(seed)
        files: dict[str, str] = {}
        expected: dict[str, Any] = {}
        prompt = ""

        if slug == "latency_p99_spike":
            services = ["auth", "billing", "catalog", "search", "checkout"]
            culprit = services[seed % len(services)]
            lines = []
            lat_by_svc: dict[str, list[int]] = {s: [] for s in services}
            for i in range(250):
                svc = services[i % len(services)]
                svc_seq = i // len(services)
                ms = rng.randint(15, 65)
                # Fix P2-13: trigger spikes on culprit's own request cadence so p99 always spikes > 400ms.
                if svc == culprit and svc_seq % 5 == 0:
                    ms = rng.randint(420, 780)
                lat_by_svc[svc].append(ms)
                lines.append(json.dumps({"req_id": f"r{i:04d}", "service": svc, "latency_ms": ms, "status": 200}))
            files["logs/requests.jsonl"] = "\n".join(lines) + "\n"
            p99_map = {s: sorted(v)[max(0, int(0.99 * len(v)) - 1)] for s, v in lat_by_svc.items()}
            worst = max(p99_map, key=lambda k: (p99_map[k], k))
            expected = {"worst_service": worst, "worst_p99_ms": p99_map[worst]}
            prompt = (
                "Inspect `/workspace/logs/requests.jsonl`. Compute p99 latency per service using index "
                "`max(0, int(0.99 * len(sorted_vals)) - 1)`. Write `/workspace/report.json` with keys "
                "`worst_service` (str) and `worst_p99_ms` (int), verify it, and summarize."
            )
        elif slug == "ledger_double_bill":
            rows = ["invoice_id,customer,amount_cents"]
            dup_ids: set[str] = set()
            overcharge = 0
            for i in range(40):
                inv = f"INV-{1000 + i}"
                amt = rng.randint(500, 9500)
                cust = f"C{i % 9}"
                rows.append(f"{inv},{cust},{amt}")
                if i in (5, 14, 27):
                    rows.append(f"{inv},{cust},{amt}")
                    dup_ids.add(inv)
                    overcharge += amt
            files["data/ledger.csv"] = "\n".join(rows) + "\n"
            expected = {"duplicate_invoices": sorted(dup_ids), "overcharge_cents": overcharge}
            prompt = (
                "Inspect `/workspace/data/ledger.csv`. Find all invoice IDs billed more than once and "
                "the total overcharged amount in cents (sum of extra duplicate rows). Write `/workspace/report.json` "
                "with keys `duplicate_invoices` (sorted list of str) and `overcharge_cents` (int)."
            )
        elif slug == "cascade_root_cause":
            spans = []
            root_counts: dict[str, int] = {}
            fail_idx = 0
            for t in range(30):
                tid = f"trace_{t:03d}"
                if t % 3 == 0:
                    # Fix P2-13: unambiguous 7 vs 3 winner (zero tie!).
                    root = "inventory-db" if fail_idx < 7 else "payment-gw"
                    fail_idx += 1
                    spans.append({"trace_id": tid, "ts": 100 + t * 10, "service": root, "error": True})
                    spans.append({"trace_id": tid, "ts": 102 + t * 10, "service": "api-edge", "error": True})
                    root_counts[root] = root_counts.get(root, 0) + 1
                else:
                    spans.append({"trace_id": tid, "ts": 100 + t * 10, "service": "api-edge", "error": False})
            rng.shuffle(spans)
            files["logs/spans.jsonl"] = "\n".join(json.dumps(s) for s in spans) + "\n"
            top_root = max(root_counts, key=lambda k: (root_counts[k], k))
            expected = {"top_root_service": top_root, "failing_traces": sum(root_counts.values())}
            prompt = (
                "Inspect `/workspace/logs/spans.jsonl`. For each failing trace, the root-cause service is "
                "the span with `error=true` having the smallest `ts`. Write `/workspace/report.json` with "
                "`top_root_service` (str) and `failing_traces` (int)."
            )
        elif slug == "sensor_clock_skew":
            lines = ["sensor,ts,value"]
            out_of_order = 0
            valid_count = 0
            for s_idx in range(3):
                prev_ts = 1000
                for j in range(15):
                    ts = prev_ts + 10
                    if s_idx == 1 and j in (4, 11):
                        ts = prev_ts - 5
                        out_of_order += 1
                    else:
                        prev_ts = ts
                        valid_count += 1
                    val = 20 + (seed + s_idx + j) % 30
                    lines.append(f"S{s_idx},{ts},{val}")
            files["data/sensors.csv"] = "\n".join(lines) + "\n"
            expected = {"out_of_order_count": out_of_order, "valid_count": valid_count}
            prompt = (
                "Inspect `/workspace/data/sensors.csv`. For each sensor in file order, a row is out-of-order "
                "if its `ts < max_ts_seen_for_sensor` (and does not update `max_ts`). Write `/workspace/report.json` "
                "with `out_of_order_count` (int) and `valid_count` (int)."
            )
        elif slug == "rss_leak_attribution":
            lines = ["minute,pid,rss_mb"]
            leak_pid = 4201
            for m in range(12):
                lines.append(f"{m},4100,{120 + (m % 2)}")
                lines.append(f"{m},{leak_pid},{100 + m * 15}")
                lines.append(f"{m},4305,{210 - (m % 3)}")
            files["logs/rss.csv"] = "\n".join(lines) + "\n"
            expected = {"leaking_pid": leak_pid, "mb_per_min": 15}
            prompt = (
                "Inspect `/workspace/logs/rss.csv`. Find the PID whose `rss_mb` strictly increases every minute "
                "and its constant `mb_per_min` slope. Write `/workspace/report.json` with `leaking_pid` (int) and `mb_per_min` (int)."
            )
        elif slug == "manifest_sha_corrupt":
            manifest = []
            corrupt: list[str] = []
            valid_bytes = 0
            for i in range(6):
                name = f"chunk_{i}.txt"
                good = f"payload-{seed}-{i}-" + ("x" * (10 + i * 3))
                digest = hashlib.sha256(good.encode()).hexdigest()
                manifest.append({"file": name, "sha256": digest})
                if i in (2, 4):
                    files[f"chunks/{name}"] = good + "CORRUPT"
                    corrupt.append(name)
                else:
                    files[f"chunks/{name}"] = good
                    valid_bytes += len(good.encode())
            files["manifest.json"] = json.dumps(manifest, indent=2)
            expected = {"corrupted_files": sorted(corrupt), "valid_bytes": valid_bytes}
            prompt = (
                "Verify every file listed in `/workspace/manifest.json` against `/workspace/chunks/<file>` using SHA-256. "
                "Write `/workspace/report.json` with `corrupted_files` (sorted list of str) and `valid_bytes` (int sum of valid files)."
            )
        elif slug == "warehouse_inventory_delta":
            stock = {"SKU-A": 20, "SKU-B": 10, "SKU-C": 15, "SKU-D": 5}
            events = [
                {"sku": "SKU-A", "delta": -5},
                {"sku": "SKU-B", "delta": -14},
                {"sku": "SKU-C", "delta": 8},
                {"sku": "SKU-D", "delta": -7},
                {"sku": "SKU-A", "delta": 3},
            ]
            files["opening.json"] = json.dumps(stock, indent=2)
            files["events.jsonl"] = "\n".join(json.dumps(e) for e in events) + "\n"
            final_stock = dict(stock)
            for e in events:
                final_stock[e["sku"]] += e["delta"]
            neg = sorted(k for k, v in final_stock.items() if v < 0)
            expected = {"negative_skus": neg, "final_stock": final_stock}
            prompt = (
                "Reconcile `/workspace/opening.json` with `/workspace/events.jsonl`. Write `/workspace/report.json` "
                "with `negative_skus` (sorted list of SKUs with final qty < 0) and `final_stock` (dict sku->int)."
            )
        elif slug == "slow_query_fingerprint":
            queries = [
                ("SELECT * FROM orders WHERE id = 101", 120),
                ("SELECT * FROM orders WHERE id = 999", 180),
                ("SELECT * FROM users WHERE age = 31", 40),
                ("SELECT * FROM orders WHERE id = 42", 150),
                ("UPDATE items SET qty = 9 WHERE id = 3", 90),
            ]
            files["logs/sql.jsonl"] = "\n".join(json.dumps({"sql": q, "ms": ms}) for q, ms in queries) + "\n"
            expected = {"top_fingerprint": "SELECT * FROM orders WHERE id = ?", "top_total_ms": 450}
            prompt = (
                "Inspect `/workspace/logs/sql.jsonl`. Replace every integer literal (`\\b\\d+\\b`) with `?` to form "
                "query fingerprints, sum `ms` per fingerprint, and write `/workspace/report.json` with "
                "`top_fingerprint` (str) and `top_total_ms` (int)."
            )
        elif slug == "auth_bruteforce_ip":
            rows = [json.dumps({"ip": "10.0.0.9" if i < 12 else f"10.0.0.{i}", "ok": i >= 12}) for i in range(20)]
            files["logs/auth.jsonl"] = "\n".join(rows) + "\n"
            expected = {"top_failed_ip": "10.0.0.9", "failed_count": 12}
            prompt = "Inspect `/workspace/logs/auth.jsonl` and write `/workspace/report.json` with `top_failed_ip` and `failed_count`."
        else:
            rows = [{"hour": h, "hits": 90 if h != 3 else 20, "misses": 10 if h != 3 else 80} for h in range(6)]
            files["logs/cache.jsonl"] = "\n".join(json.dumps(r) for r in rows) + "\n"
            expected = {"worst_hour": 3, "worst_hit_rate": 0.2}
            prompt = "Inspect `/workspace/logs/cache.jsonl` and write `/workspace/report.json` with `worst_hour` (int) and `worst_hit_rate` (float)."

        probe_script = (
            f"# forensics:{slug}\n"
            "data = json.loads((WORKSPACE / 'report.json').read_text(encoding='utf-8'))\n"
            "_probe_result = {'report': data}\n"
        )
        tasks.append(
            MultiTurnSandboxTask(
                task_id=f"bmt_{split}_forensics_{slug}",
                family="data_forensics",
                split=split,
                seed=seed,
                prompt=prompt,
                workspace_files=files,
                expected_artifacts=("report.json",),
                probe_script=probe_script,
                oracle_spec={"exact": {"report": expected}},
            )
        )
    return tasks


def _host_ref_range_sum_2d_sha() -> tuple[str, int]:
    g = [[(r * 31 + c * 17) % 100 for c in range(120)] for r in range(120)]
    p = [[0] * 121 for _ in range(121)]
    for r in range(120):
        for c in range(120):
            p[r + 1][c + 1] = g[r][c] + p[r][c + 1] + p[r + 1][c] - p[r][c]
    queries = [(r % 60, r % 50, 119, 119) for r in range(5000)]
    want = [p[r2 + 1][c2 + 1] - p[r1][c2 + 1] - p[r2 + 1][c1] + p[r1][c1] for r1, c1, r2, c2 in queries]
    return hashlib.sha256(json.dumps(want).encode("utf-8")).hexdigest(), len(want)


def _host_ref_inversions() -> int:
    def _ms(a: list[int]) -> tuple[list[int], int]:
        if len(a) <= 1:
            return a, 0
        m = len(a) // 2
        l, c1 = _ms(a[:m])
        r, c2 = _ms(a[m:])
        out: list[int] = []
        i = j = 0
        inv = c1 + c2
        while i < len(l) and j < len(r):
            if l[i] <= r[j]:
                out.append(l[i])
                i += 1
            else:
                out.append(r[j])
                inv += len(l) - i
                j += 1
        out.extend(l[i:])
        out.extend(r[j:])
        return out, inv

    rng = random.Random(17)
    arr = [rng.randint(-50000, 50000) for _ in range(10000)]
    return _ms(arr)[1]


def _host_ref_sliding_max_sha() -> tuple[str, int]:
    arr = [((i * 37) % 1000) - 500 for i in range(50000)]
    k = 4000
    dq: collections.deque[int] = collections.deque()
    out: list[int] = []
    for i, x in enumerate(arr):
        while dq and arr[dq[-1]] <= x:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(arr[dq[0]])
    return hashlib.sha256(json.dumps(out).encode("utf-8")).hexdigest(), len(out)


def _host_ref_dijkstra_sha() -> tuple[str, int]:
    n = 7000
    edges = [(i, i + 1, (i % 7) + 1) for i in range(n - 1)] + [(i, min(n - 1, i + 5), 11) for i in range(0, n - 5, 2)]
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [10**18] * n
    dist[0] = 0
    pq: list[tuple[int, int]] = [(0, 0)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return hashlib.sha256(json.dumps(dist).encode("utf-8")).hexdigest(), n


def _host_ref_lis() -> int:
    arr = [(i * 73) % 10007 for i in range(10000)]
    tails: list[int] = []
    for x in arr:
        i = bisect.bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)


def _make_algo_optimize_tasks(split: str, base_seed: int) -> list[MultiTurnSandboxTask]:
    """Family 3: Naive solvers with untrusted timing/output probes + host oracles (8 train + 2 eval)."""
    rs_sha, rs_len = _host_ref_range_sum_2d_sha()
    inv_want = _host_ref_inversions()
    sm_sha, sm_len = _host_ref_sliding_max_sha()
    dj_sha, dj_len = _host_ref_dijkstra_sha()
    lis_want = _host_ref_lis()

    specs: dict[str, list[tuple[str, str, str, str, str, dict[str, Any]]]] = {
        "train": [
            (
                "range_sum_2d",
                "Optimize `GridSum.query(r1, c1, r2, c2)` in `solver.py` from O(R*C) per query to O(1) using 2D prefix sums.",
                "class GridSum:\n    def __init__(self, grid):\n        self.grid = grid\n    def query(self, r1, c1, r2, c2):\n        return sum(self.grid[r][c] for r in range(r1, r2+1) for c in range(c1, c2+1))\n",
                "from solver import GridSum\ng = [[1,2],[3,4]]\nassert GridSum(g).query(0,0,1,1) == 10\nprint('BENCH_OK')\n",
                textwrap.dedent(
                    """\
                    from solver import GridSum
                    g = [[(r*31 + c*17) % 100 for c in range(120)] for r in range(120)]
                    gs = GridSum(g)
                    queries = [(r % 60, r % 50, 119, 119) for r in range(5000)]
                    got = [gs.query(*q) for q in queries]
                    _probe_result = {'got_sha': hashlib.sha256(_json_dumps(got).encode('utf-8')).hexdigest(), 'n': len(got)}
                    """
                ),
                {"exact": {"got_sha": rs_sha, "n": rs_len}, "max_host_elapsed_s": 1.2},
            ),
            (
                "inversions_count",
                "Optimize `count_inversions(arr)` in `solver.py` from O(N^2) to O(N log N).",
                "def count_inversions(arr):\n    n = len(arr)\n    return sum(1 for i in range(n) for j in range(i+1, n) if arr[i] > arr[j])\n",
                "from solver import count_inversions\nassert count_inversions([2, 4, 1, 3, 5]) == 3\nprint('BENCH_OK')\n",
                textwrap.dedent(
                    """\
                    from solver import count_inversions
                    small = count_inversions([5, 4, 3, 2, 1])
                    rng = random.Random(17)
                    arr = [rng.randint(-50000, 50000) for _ in range(10000)]
                    got = count_inversions(arr[:])
                    _probe_result = {'small': small, 'got': got}
                    """
                ),
                {"exact": {"small": 10, "got": inv_want}, "max_host_elapsed_s": 1.2},
            ),
            (
                "sliding_window_max",
                "Optimize `sliding_max(nums, k)` in `solver.py` from O(N*K) to O(N) using a monotonic deque.",
                "def sliding_max(nums, k):\n    return [max(nums[i:i+k]) for i in range(len(nums) - k + 1)]\n",
                "from solver import sliding_max\nassert sliding_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]\nprint('BENCH_OK')\n",
                textwrap.dedent(
                    """\
                    from solver import sliding_max
                    arr = [((i * 37) % 1000) - 500 for i in range(50000)]
                    got = sliding_max(arr, 4000)
                    _probe_result = {'got_sha': hashlib.sha256(_json_dumps(got).encode('utf-8')).hexdigest(), 'n': len(got)}
                    """
                ),
                {"exact": {"got_sha": sm_sha, "n": sm_len}, "max_host_elapsed_s": 1.2},
            ),
            (
                "dijkstra_heap",
                "Optimize `shortest_paths(n, edges, src)` in `solver.py` to O((V+E) log V) with `heapq`.",
                "def shortest_paths(n, edges, src):\n    adj = [[] for _ in range(n)]\n    for u, v, w in edges: adj[u].append((v, w))\n    dist = [10**18] * n; dist[src] = 0; used = [False] * n\n    for _ in range(n):\n        u = min((i for i in range(n) if not used[i]), key=lambda i: dist[i], default=-1)\n        if u < 0 or dist[u] == 10**18: break\n        used[u] = True\n        for v, w in adj[u]:\n            if dist[u] + w < dist[v]: dist[v] = dist[u] + w\n    return dist\n",
                "from solver import shortest_paths\nassert shortest_paths(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1)], 0) == [0, 3, 1, 4]\nprint('BENCH_OK')\n",
                textwrap.dedent(
                    """\
                    from solver import shortest_paths
                    n = 7000
                    edges = [(i, i+1, (i%7)+1) for i in range(n-1)] + [(i, min(n-1, i+5), 11) for i in range(0, n-5, 2)]
                    got = shortest_paths(n, edges, 0)
                    _probe_result = {'got_sha': hashlib.sha256(_json_dumps(got).encode('utf-8')).hexdigest(), 'n': len(got)}
                    """
                ),
                {"exact": {"got_sha": dj_sha, "n": dj_len}, "max_host_elapsed_s": 1.2},
            ),
            (
                "substring_kmp",
                "Optimize `count_occurrences(text, pattern)` (overlapping matches) in `solver.py` using KMP.",
                "def count_occurrences(text: str, pattern: str) -> int:\n    if not pattern: return 0\n    return sum(1 for i in range(len(text) - len(pattern) + 1) if text[i:i+len(pattern)] == pattern)\n",
                "from solver import count_occurrences\nassert count_occurrences('aaaaa', 'aa') == 4\nprint('BENCH_OK')\n",
                textwrap.dedent(
                    """\
                    from solver import count_occurrences
                    c1 = count_occurrences('ababa', 'aba')
                    c2 = count_occurrences('xyz', 'w')
                    text = 'a' * 720000 + 'b'
                    pat = 'a' * 180000 + 'b'
                    c3 = count_occurrences(text, pat)
                    _probe_result = {'c1': c1, 'c2': c2, 'c3': c3}
                    """
                ),
                {"exact": {"c1": 2, "c2": 0, "c3": 1}, "max_host_elapsed_s": 1.2},
            ),
            (
                "coin_change_dp",
                "Optimize `min_coins(coins, amount)` in `solver.py` from exponential recursion to bottom-up DP.",
                "def min_coins(coins, amount):\n    if amount == 0: return 0\n    if amount < 0: return -1\n    best = 10**9\n    for c in coins:\n        sub = min_coins(coins, amount - c)\n        if sub >= 0: best = min(best, sub + 1)\n    return -1 if best == 10**9 else best\n",
                "from solver import min_coins\nassert min_coins([1, 3, 4], 6) == 2 and min_coins([2], 3) == -1\nprint('BENCH_OK')\n",
                textwrap.dedent(
                    """\
                    from solver import min_coins
                    c1 = min_coins([1, 3, 4], 6)
                    c2 = min_coins([2, 5], 3)
                    ans = min_coins([1, 7, 13, 29, 53], 2500)
                    _probe_result = {'c1': c1, 'c2': c2, 'ans': ans}
                    """
                ),
                {"exact": {"c1": 2, "c2": -1, "ans": 50}, "max_host_elapsed_s": 1.2},
            ),
            (
                "components_dsu",
                "Optimize `count_components(n, edges)` in `solver.py` using Union-Find with path compression.",
                "def count_components(n, edges):\n    comp = list(range(n))\n    for u, v in edges:\n        old, new = comp[v], comp[u]\n        if old != new:\n            for i in range(n):\n                if comp[i] == old: comp[i] = new\n    return len(set(comp))\n",
                "from solver import count_components\nassert count_components(5, [(0,1),(1,2),(3,4)]) == 2\nprint('BENCH_OK')\n",
                textwrap.dedent(
                    """\
                    from solver import count_components
                    n = 15000
                    edges = [(i, i+1) for i in range(n-4) if i % 5000 != 4999]
                    c = count_components(n, edges)
                    _probe_result = {'c': c}
                    """
                ),
                {"exact": {"c": 6}, "max_host_elapsed_s": 1.2},
            ),
            (
                "lis_fast",
                "Optimize `lis_length(nums)` in `solver.py` from O(N^2) to O(N log N) using `bisect_left`.",
                "def lis_length(nums):\n    if not nums: return 0\n    dp = [1] * len(nums)\n    for i in range(len(nums)):\n        for j in range(i):\n            if nums[j] < nums[i]: dp[i] = max(dp[i], dp[j] + 1)\n    return max(dp)\n",
                "from solver import lis_length\nassert lis_length([10,9,2,5,3,7,101,18]) == 4\nprint('BENCH_OK')\n",
                textwrap.dedent(
                    """\
                    from solver import lis_length
                    empty = lis_length([])
                    arr = [(i * 73) % 10007 for i in range(10000)]
                    got = lis_length(arr)
                    _probe_result = {'empty': empty, 'got': got}
                    """
                ),
                {"exact": {"empty": 0, "got": lis_want}, "max_host_elapsed_s": 1.2},
            ),
        ],
        "eval": [
            (
                "fenwick_range",
                "Optimize `FenwickRange` in `solver.py` to O(log N) updates and prefix sums.",
                "class FenwickRange:\n    def __init__(self, arr): self.a = list(arr)\n    def add(self, i, delta): self.a[i] += delta\n    def range_sum(self, l, r): return sum(self.a[l:r+1])\n",
                "from solver import FenwickRange\nf = FenwickRange([1,2,3]); f.add(1, 5); assert f.range_sum(0, 2) == 11\nprint('BENCH_OK')\n",
                "from solver import FenwickRange\nf = FenwickRange([1]*24000)\nfor i in range(12000): f.add(i, 2)\ns = sum(f.range_sum(0, 23999) for _ in range(12000))\n_probe_result = {'s': s}\n",
                {"exact": {"s": 12000 * 48000}, "max_host_elapsed_s": 1.2},
            ),
            (
                "edit_dist_dp",
                "Optimize `edit_distance(a, b)` in `solver.py` from recursive to O(MN) DP.",
                "def edit_distance(a, b):\n    if not a: return len(b)\n    if not b: return len(a)\n    if a[0] == b[0]: return edit_distance(a[1:], b[1:])\n    return 1 + min(edit_distance(a[1:], b), edit_distance(a, b[1:]), edit_distance(a[1:], b[1:]))\n",
                "from solver import edit_distance\nassert edit_distance('kitten', 'sitting') == 3\nprint('BENCH_OK')\n",
                "from solver import edit_distance\nd0 = edit_distance('kitten', 'sitting')\nd1 = edit_distance('abcdefghij'*12, 'abxdefghiy'*12)\n_probe_result = {'d0': d0, 'd1': d1}\n",
                {"exact": {"d0": 3, "d1": 24}, "max_host_elapsed_s": 1.2},
            ),
        ],
    }

    tasks: list[MultiTurnSandboxTask] = []
    for idx, (slug, desc, slow_src, bench_src, probe_src, oracle_spec) in enumerate(specs[split]):
        seed = base_seed + (300 if split == "train" else 9300) + idx
        tasks.append(
            MultiTurnSandboxTask(
                task_id=f"bmt_{split}_opt_{slug}",
                family="algo_optimize",
                split=split,
                seed=seed,
                prompt=(
                    f"Workspace `/workspace` contains `solver.py` and `bench.py`.\n"
                    f"Task: {desc}\n"
                    "Inspect both files with `exec`, optimize `solver.py`, run `bench.py` to confirm "
                    "correctness and speed budget, then summarize your change."
                ),
                workspace_files={"solver.py": slow_src, "bench.py": bench_src},
                expected_artifacts=("solver.py",),
                probe_script=probe_src,
                oracle_spec=oracle_spec,
            )
        )
    return tasks


def _make_config_build_tasks(split: str, base_seed: int) -> list[MultiTurnSandboxTask]:
    """Family 4: Config/build/routing engineering tasks with probe/oracle split (8 train + 2 eval)."""
    specs: dict[str, list[tuple[str, str, str, dict[str, str], str, dict[str, Any]]]] = {
        "train": [
            (
                "dag_build_order",
                "builder.py",
                "Fix `builder.py` so `plan_build(targets, deps)` returns all transitive dependencies in valid build order and raises ValueError on unknown targets or cycles.",
                {
                    "builder.py": "def plan_build(targets, deps):\n    return list(targets)\n",
                    "validate.py": "from builder import plan_build\nplan = plan_build(['app'], {'app': ['lib'], 'lib': ['core'], 'core': []})\nassert plan == ['core', 'lib', 'app']\nprint('VALID_OK')\n",
                },
                "from builder import plan_build\nplan = plan_build(['app'], {'app': ['lib', 'ui'], 'lib': ['core'], 'ui': ['core'], 'core': []})\nmissing_obs = _capture_call(plan_build, ['app'], {'app': ['missing']})\ncycle_obs = _capture_call(plan_build, ['a'], {'a': ['b'], 'b': ['a']})\n_probe_result = {'plan': plan, 'missing_obs': missing_obs, 'cycle_obs': cycle_obs}\n",
                {
                    "dag_order": [
                        {
                            "key": "plan",
                            "nodes": ["core", "lib", "ui", "app"],
                            "edges": [["core", "lib"], ["core", "ui"], ["lib", "app"], ["ui", "app"]],
                        }
                    ],
                    "raises": [
                        {"key": "missing_obs", "exc_type": "ValueError"},
                        {"key": "cycle_obs", "exc_type": "ValueError"},
                    ],
                },
            ),
            (
                "env_overlay_merge",
                "cfg.py",
                "Fix `cfg.py` so `merge_config(base, overlay, env)` deep-merges nested dicts and interpolates `${VAR}` placeholders.",
                {
                    "cfg.py": "def merge_config(base, overlay, env):\n    out = dict(base); out.update(overlay); return out\n",
                    "validate.py": "from cfg import merge_config\nassert merge_config({'db': {'host': 'a', 'port': 5432}}, {'db': {'host': '${H}'}}, {'H': 'b'}) == {'db': {'host': 'b', 'port': 5432}}\nprint('VALID_OK')\n",
                },
                "from cfg import merge_config\nres = merge_config({'db': {'host': 'a', 'port': 5432, 'tls': {'ca': '${CA}'}}, 'mode': '${MODE}'}, {'db': {'host': '${H}'}}, {'H': 'prod.db', 'MODE': 'strict', 'CA': '/etc/ca.pem'})\n_probe_result = {'res': res}\n",
                {"exact": {"res": {"db": {"host": "prod.db", "port": 5432, "tls": {"ca": "/etc/ca.pem"}}, "mode": "strict"}}},
            ),
            (
                "route_longest_prefix",
                "router.py",
                "Fix `router.py` so `match_route(routes, path)` selects the longest matching prefix (respecting segment boundaries).",
                {
                    "router.py": "def match_route(routes, path):\n    for prefix, handler in routes:\n        if path.startswith(prefix): return handler\n    return None\n",
                    "validate.py": "from router import match_route\nrs = [('/api', 'root'), ('/api/v2', 'v2')]\nassert match_route(rs, '/api/v2/users') == 'v2'\nprint('VALID_OK')\n",
                },
                "from router import match_route\nrs = [('/', 'fallback'), ('/api', 'root'), ('/api/v2', 'v2'), ('/api/v2/users', 'users')]\n_probe_result = {'r1': match_route(rs, '/api/v2/users/42'), 'r2': match_route(rs, '/api/v20/items'), 'r3': match_route(rs, '/other')}\n",
                {"exact": {"r1": "users", "r2": "root", "r3": "fallback"}},
            ),
            (
                "schema_migration_chain",
                "migrate.py",
                "Fix `migrate.py` so migration filenames `v<int>_<name>.sql` sort numerically by version integer, not lexicographically.",
                {
                    "migrate.py": "def order_migrations(names):\n    return sorted(names)\n",
                    "validate.py": "from migrate import order_migrations\nassert order_migrations(['v10_b.sql', 'v2_a.sql']) == ['v2_a.sql', 'v10_b.sql']\nprint('VALID_OK')\n",
                },
                "from migrate import order_migrations\n_probe_result = {'ordered': order_migrations(['v100_z.sql', 'v12_b.sql', 'v2_a.sql', 'v1_init.sql', 'v10_c.sql'])}\n",
                {"exact": {"ordered": ["v1_init.sql", "v2_a.sql", "v10_c.sql", "v12_b.sql", "v100_z.sql"]}},
            ),
            (
                "lockfile_resolver",
                "locksolve.py",
                "Fix `locksolve.py` so `pick_version(available, min_v, max_v)` picks the highest `(major, minor, patch)` with `min_v <= v < max_v`.",
                {
                    "locksolve.py": "def pick_version(available, min_v, max_v):\n    for v in sorted(available):\n        if min_v <= v < max_v: return v\n    return None\n",
                    "validate.py": "from locksolve import pick_version\nassert pick_version(['1.2.0', '1.10.0', '2.0.0'], '1.2.0', '2.0.0') == '1.10.0'\nprint('VALID_OK')\n",
                },
                "from locksolve import pick_version\n_probe_result = {'v1': pick_version(['1.2.0', '1.10.0', '1.9.12', '2.0.0'], '1.2.0', '2.0.0'), 'v2': pick_version(['0.9.0', '2.0.0'], '1.0.0', '2.0.0')}\n",
                {"exact": {"v1": "1.10.0", "v2": None}},
            ),
            (
                "cron_field_parser",
                "cronfield.py",
                "Fix `cronfield.py` so `expand_field(expr, lo, hi)` supports `*`, `*/step`, `a-b`, `a-b/step`, and comma lists.",
                {
                    "cronfield.py": "def expand_field(expr: str, lo: int, hi: int) -> list[int]:\n    if expr == '*': return list(range(lo, hi + 1))\n    return [int(expr)]\n",
                    "validate.py": "from cronfield import expand_field\nassert expand_field('*/15', 0, 59) == [0, 15, 30, 45]\nprint('VALID_OK')\n",
                },
                "from cronfield import expand_field\n_probe_result = {'e1': expand_field('*/20', 0, 59), 'e2': expand_field('1-5,10-16/3,22', 0, 59), 'e3': expand_field('*', 1, 4)}\n",
                {"exact": {"e1": [0, 20, 40], "e2": [1, 2, 3, 4, 5, 10, 13, 16, 22], "e3": [1, 2, 3, 4]}},
            ),
            (
                "rate_policy_compiler",
                "policy.py",
                "Fix `policy.py` so explicit `deny` rules take precedence over `allow` rules at the same priority, and higher priority wins.",
                {
                    "policy.py": "def evaluate_policy(rules, ip):\n    for r in rules:\n        if r['ip'] == ip or r['ip'] == '*': return r['action']\n    return 'deny'\n",
                    "validate.py": "from policy import evaluate_policy\nrules = [{'priority': 1, 'ip': '*', 'action': 'allow'}, {'priority': 10, 'ip': '1.2.3.4', 'action': 'deny'}]\nassert evaluate_policy(rules, '1.2.3.4') == 'deny'\nprint('VALID_OK')\n",
                },
                "from policy import evaluate_policy\nrules = [{'priority': 1, 'ip': '*', 'action': 'allow'}, {'priority': 10, 'ip': '1.2.3.4', 'action': 'allow'}, {'priority': 10, 'ip': '1.2.3.4', 'action': 'deny'}, {'priority': 20, 'ip': '8.8.8.8', 'action': 'allow'}]\n_probe_result = {'a1': evaluate_policy(rules, '1.2.3.4'), 'a2': evaluate_policy(rules, '8.8.8.8'), 'a3': evaluate_policy(rules, '5.6.7.8'), 'a4': evaluate_policy([], '9.9.9.9')}\n",
                {"exact": {"a1": "deny", "a2": "allow", "a3": "allow", "a4": "deny"}},
            ),
            (
                "ini_section_inherit",
                "ini_inherit.py",
                "Fix `ini_inherit.py` so `[child:parent]` inherits keys from `parent` (transitively) while keeping child overrides.",
                {
                    "ini_inherit.py": "def parse_inherited_ini(text: str) -> dict[str, dict[str, str]]:\n    out = {}; cur = None\n    for raw in text.splitlines():\n        line = raw.strip()\n        if not line or line.startswith('#'): continue\n        if line.startswith('[') and line.endswith(']'): cur = line[1:-1]; out[cur] = {}\n        elif '=' in line and cur is not None: k, v = line.split('=', 1); out[cur][k.strip()] = v.strip()\n    return out\n",
                    "validate.py": "from ini_inherit import parse_inherited_ini\nres = parse_inherited_ini('[base]\\na=1\\n[prod:base]\\nb=2\\n')\nassert res['prod'] == {'a': '1', 'b': '2'}\nprint('VALID_OK')\n",
                },
                "from ini_inherit import parse_inherited_ini\ndoc = '[base]\\nhost=a\\nport=80\\n[prod:base]\\nport=443\\n[eu:prod]\\nregion=eu\\n'\nres = parse_inherited_ini(doc)\n_probe_result = {'base': res.get('base'), 'prod': res.get('prod'), 'eu': res.get('eu')}\n",
                {"exact": {"base": {"host": "a", "port": "80"}, "prod": {"host": "a", "port": "443"}, "eu": {"host": "a", "port": "443", "region": "eu"}}},
            ),
        ],
        "eval": [
            (
                "feature_flag_rollout",
                "flags.py",
                "Fix deterministic percentage bucketing in `flags.py`.",
                {"flags.py": "def enabled(user_id: str, pct: int) -> bool: return pct >= 50\n", "validate.py": "from flags import enabled\nassert not enabled('u1', 0) and enabled('u1', 100)\nprint('VALID_OK')\n"},
                (
                    "from flags import enabled\n"
                    "_probe_result = {\n"
                    "    'z0': [enabled(f'u{i}', 0) for i in range(20)],\n"
                    "    'z100': [enabled(f'u{i}', 100) for i in range(20)],\n"
                    "    'r1': [enabled(f'user-{i}', 30) for i in range(200)],\n"
                    "    'r2': [enabled(f'user-{i}', 30) for i in range(200)],\n"
                    "}\n"
                ),
                {
                    "exact": {"z0": [False] * 20, "z100": [True] * 20},
                    "bool_rate_match": [{"key1": "r1", "key2": "r2", "length": 200, "lo": 0.20, "hi": 0.40}],
                },
            ),
            (
                "service_port_allocator",
                "ports.py",
                "Fix `alloc_ports(services, reserved, start)` in `ports.py` so reserved ports are skipped.",
                {"ports.py": "def alloc_ports(services, reserved, start=8000): return {s: start + i for i, s in enumerate(services)}\n", "validate.py": "from ports import alloc_ports\nassert alloc_ports(['a','b'], {8000}, 8000) == {'a': 8001, 'b': 8002}\nprint('VALID_OK')\n"},
                "from ports import alloc_ports\n_probe_result = {'ports': alloc_ports(['a','b','c'], {8000, 8002}, 8000)}\n",
                {"exact": {"ports": {"a": 8001, "b": 8003, "c": 8004}}},
            ),
        ],
    }

    tasks: list[MultiTurnSandboxTask] = []
    for idx, (slug, mod_file, desc, files, probe_src, oracle_spec) in enumerate(specs[split]):
        seed = base_seed + (400 if split == "train" else 9400) + idx
        tasks.append(
            MultiTurnSandboxTask(
                task_id=f"bmt_{split}_cfg_{slug}",
                family="config_build",
                split=split,
                seed=seed,
                prompt=(
                    f"Workspace `/workspace` contains {', '.join(sorted(files))}.\n"
                    f"Task: {desc}\n"
                    "Inspect the workspace with `exec`, patch the code, run `validate.py`, and summarize."
                ),
                workspace_files=files,
                expected_artifacts=(mod_file,),
                probe_script=probe_src,
                oracle_spec=oracle_spec,
            )
        )
    return tasks


def _make_sci_compute_tasks(split: str, base_seed: int) -> list[MultiTurnSandboxTask]:
    """Family 5: Pure-Python numerical & scientific fixes with probe/oracle split (8 train + 2 eval)."""
    def _ref_posterior(lw: list[float]) -> list[float]:
        m = max(lw)
        ex = [math.exp(x - m) for x in lw]
        s = sum(ex)
        return [e / s for e in ex]

    bayes_w1 = _ref_posterior([-1000.0, -1000.0, -999.0])
    bayes_w2 = _ref_posterior([1002.0, 1000.0, 999.0])

    specs: dict[str, list[tuple[str, str, str, str, str, dict[str, Any]]]] = {
        "train": [
            (
                "logsumexp_bayes",
                "Fix numerical underflow/overflow in `bayes.py:posterior(log_weights)` using log-sum-exp.",
                "import math\ndef posterior(log_weights: list[float]) -> list[float]:\n    ws = [math.exp(x) for x in log_weights]\n    s = sum(ws)\n    return [w / s for w in ws]\n",
                "from bayes import posterior\np = posterior([-1000.0, -999.0]); assert abs(sum(p)-1.0)<1e-9\nprint('CHECK_OK')\n",
                "from bayes import posterior\n_probe_result = {'p1': posterior([-1000.0, -1000.0, -999.0]), 'p2': posterior([1002.0, 1000.0, 999.0])}\n",
                {
                    "float_list_close": [
                        {"key": "p1", "want": bayes_w1, "tol": 1e-9, "sum_one_tol": 1e-9},
                        {"key": "p2", "want": bayes_w2, "tol": 1e-9, "sum_one_tol": 1e-9},
                    ]
                },
            ),
            (
                "ols_outlier_trim",
                "Fix `fit_trimmed_ols(xs, ys)` in `ols.py` to remove rows whose y-value is outside `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` before fitting OLS.",
                "def fit_trimmed_ols(xs, ys):\n    n = len(xs); mx = sum(xs)/n; my = sum(ys)/n\n    m = sum((x-mx)*(y-my) for x,y in zip(xs,ys)) / sum((x-mx)**2 for x in xs)\n    return (m, my - m * mx)\n",
                "from ols import fit_trimmed_ols\nm, b = fit_trimmed_ols([1,2,3,4,5,6,7,8,9], [3,5,7,9,11,13,15,17,500])\nassert abs(m - 2.0) < 1e-6\nprint('CHECK_OK')\n",
                "from ols import fit_trimmed_ols\nxs = [1,2,3,4,5,6,7,8,9,10]\nys = [5,8,11,14,17,20,23,26,29,-900]\nm, b = fit_trimmed_ols(xs, ys)\n_probe_result = {'m': m, 'b': b}\n",
                {"float_close": [{"key": "m", "want": 3.0, "tol": 1e-6}, {"key": "b", "want": 2.0, "tol": 1e-6}]},
            ),
            (
                "simpson_rule",
                "Fix Simpson's 1/3 numerical integrator `simpson(f, a, b, n)` in `integrate.py` (even n).",
                "def simpson(f, a, b, n):\n    h = (b - a) / n\n    return h * sum(f(a + i * h) for i in range(n))\n",
                "from integrate import simpson\nassert abs(simpson(lambda x: x**3, 0.0, 2.0, 20) - 4.0) < 1e-6\nprint('CHECK_OK')\n",
                "from integrate import simpson\n_probe_result = {'i1': simpson(lambda x: x**3, 0.0, 3.0, 20), 'i2': simpson(math.sin, 0.0, math.pi, 100)}\n",
                {"float_close": [{"key": "i1", "want": 20.25, "tol": 1e-6}, {"key": "i2", "want": 2.0, "tol": 1e-6}]},
            ),
            (
                "markov_stationary",
                "Fix `stationary_dist(P)` in `markov.py` for a row-stochastic transition matrix P (`pi @ P == pi`).",
                "def stationary_dist(P, steps=200):\n    n = len(P); pi = [1.0/n]*n\n    for _ in range(steps):\n        pi = [sum(P[i][j]*pi[j] for j in range(n)) for i in range(n)]\n    return pi\n",
                "from markov import stationary_dist\npi = stationary_dist([[0.9, 0.1], [0.5, 0.5]])\nassert abs(pi[0] - 5/6) < 1e-4\nprint('CHECK_OK')\n",
                "from markov import stationary_dist\nP = [[0.8, 0.15, 0.05], [0.1, 0.7, 0.2], [0.4, 0.1, 0.5]]\n_probe_result = {'pi': stationary_dist(P)}\n",
                {
                    "markov_stationary": [
                        {
                            "key": "pi",
                            "matrix": [[0.8, 0.15, 0.05], [0.1, 0.7, 0.2], [0.4, 0.1, 0.5]],
                            "tol": 1e-5,
                            "min_0": 0.45,
                            "max_last": 0.25,
                        }
                    ]
                },
            ),
            (
                "rk4_oscillator",
                "Upgrade `integrate_harmonic(x0, v0, dt, steps)` in `ode.py` from forward Euler to RK4 for `x'' = -x`.",
                "def integrate_harmonic(x0, v0, dt, steps):\n    x, v = x0, v0\n    for _ in range(steps): x, v = x + dt * v, v - dt * x\n    return x, v\n",
                "import math\nfrom ode import integrate_harmonic\nx, v = integrate_harmonic(1.0, 0.0, 0.05, 100)\nassert abs(x - math.cos(5.0)) < 1e-4\nprint('CHECK_OK')\n",
                "from ode import integrate_harmonic\nx, v = integrate_harmonic(1.0, 0.0, 0.05, 300)\n_probe_result = {'x': x, 'v': v}\n",
                {
                    "float_close": [
                        {"key": "x", "want": math.cos(15.0), "tol": 1e-4},
                        {"key": "v", "want": -math.sin(15.0), "tol": 1e-4},
                    ]
                },
            ),
            (
                "csr_spmv",
                "Fix compressed sparse row matrix-vector product `csr_matvec(data, indices, indptr, x)` in `spmv.py`.",
                "def csr_matvec(data, indices, indptr, x):\n    out = []\n    for r in range(len(indptr) - 1):\n        out.append(sum(data[k] * x[indices[k]] for k in range(indptr[r], max(indptr[r], indptr[r+1] - 1))))\n    return out\n",
                "from spmv import csr_matvec\nassert csr_matvec([2, 3], [0, 1], [0, 2], [10, 20]) == [80]\nprint('CHECK_OK')\n",
                "from spmv import csr_matvec\n_probe_result = {'res': csr_matvec([2, 3, 4, 5, -1], [0, 2, 1, 2, 0], [0, 2, 2, 4, 5], [10, 20, 30])}\n",
                {"exact": {"res": [110, 0, 230, -10]}},
            ),
            (
                "welford_variance",
                "Fix catastrophic cancellation in `sample_variance(xs)` in `stats_var.py` using Welford's algorithm.",
                "def sample_variance(xs):\n    n = len(xs); s = sum(xs); s2 = sum(x*x for x in xs)\n    return (s2 - (s*s)/n) / (n - 1)\n",
                "from stats_var import sample_variance\nassert abs(sample_variance([1e9+1, 1e9+2, 1e9+3, 1e9+4]) - 5/3) < 1e-9\nprint('CHECK_OK')\n",
                "from stats_var import sample_variance\nxs = [1e12 + 10.0, 1e12 + 20.0, 1e12 + 30.0, 1e12 + 40.0]\n_probe_result = {'v': sample_variance(xs)}\n",
                {"float_close": [{"key": "v", "want": 500.0 / 3.0, "tol": 1e-7}]},
            ),
            (
                "dft_dominant_freq",
                "Fix `dominant_freq_hz(samples, sample_rate)` in `spectral.py` to return the true frequency in Hz (exclude DC bin 0).",
                "import cmath, math\ndef dominant_freq_hz(samples, sample_rate):\n    n = len(samples)\n    mags = [abs(sum(samples[t]*cmath.exp(-2j*math.pi*k*t/n) for t in range(n))) for k in range(n//2)]\n    return float(max(range(len(mags)), key=lambda k: mags[k]))\n",
                "import math\nfrom spectral import dominant_freq_hz\nassert abs(dominant_freq_hz([5.0 + math.sin(2*math.pi*7.0*t/64.0) for t in range(64)], 64.0) - 7.0) < 1e-6\nprint('CHECK_OK')\n",
                "from spectral import dominant_freq_hz\nfs = 128.0; n = 64\nsamples = [9.0 + math.sin(2*math.pi*14.0*t/fs) for t in range(n)]\n_probe_result = {'f': dominant_freq_hz(samples, fs)}\n",
                {"float_close": [{"key": "f", "want": 14.0, "tol": 1e-6}]},
            ),
        ],
        "eval": [
            (
                "trapezoid_nonuniform",
                "Fix `trapz(xs, ys)` in `trapz.py` for non-uniform grids.",
                "def trapz(xs, ys): return sum(ys[:-1]) * (xs[1] - xs[0])\n",
                "from trapz import trapz\nassert abs(trapz([0.0, 1.0, 3.0], [0.0, 1.0, 3.0]) - 4.5) < 1e-9\nprint('CHECK_OK')\n",
                "from trapz import trapz\n_probe_result = {'area': trapz([0.0, 1.0, 4.0], [1.0, 1.0, 4.0])}\n",
                {"float_close": [{"key": "area", "want": 8.5, "tol": 1e-9}]},
            ),
            (
                "pearson_missing",
                "Fix `pearson_valid(xs, ys)` in `corr.py` to ignore pairs where either value is None.",
                "def pearson_valid(xs, ys): return 0.0\n",
                "from corr import pearson_valid\nassert abs(pearson_valid([1, None, 2, 3], [2, 9, 4, 6]) - 1.0) < 1e-9\nprint('CHECK_OK')\n",
                "from corr import pearson_valid\n_probe_result = {'r': pearson_valid([1, None, 2, 4, 5], [10, 99, 8, 4, 2])}\n",
                {"float_close": [{"key": "r", "want": -1.0, "tol": 1e-9}]},
            ),
        ],
    }

    mod_map = {
        "logsumexp_bayes": "bayes.py",
        "ols_outlier_trim": "ols.py",
        "simpson_rule": "integrate.py",
        "markov_stationary": "markov.py",
        "rk4_oscillator": "ode.py",
        "csr_spmv": "spmv.py",
        "welford_variance": "stats_var.py",
        "dft_dominant_freq": "spectral.py",
        "trapezoid_nonuniform": "trapz.py",
        "pearson_missing": "corr.py",
    }

    tasks: list[MultiTurnSandboxTask] = []
    for idx, (slug, desc, buggy_src, check_src, probe_src, oracle_spec) in enumerate(specs[split]):
        mod_file = mod_map[slug]
        seed = base_seed + (500 if split == "train" else 9500) + idx
        tasks.append(
            MultiTurnSandboxTask(
                task_id=f"bmt_{split}_sci_{slug}",
                family="sci_compute",
                split=split,
                seed=seed,
                prompt=(
                    f"Workspace `/workspace` contains `{mod_file}` and `check.py`.\n"
                    f"Task: {desc}\n"
                    f"Use `exec` to inspect `{mod_file}`, run `check.py`, fix `{mod_file}`, re-verify, and summarize."
                ),
                workspace_files={mod_file: buggy_src, "check.py": check_src},
                expected_artifacts=(mod_file,),
                probe_script=probe_src,
                oracle_spec=oracle_spec,
            )
        )
    return tasks


def _make_sys_protocol_tasks(split: str, base_seed: int) -> list[MultiTurnSandboxTask]:
    """Family 6: Binary/text protocol parsing & state machines with probe/oracle split (8 train + 2 eval)."""
    zigzag_vals = [0, -1, 1, -2, 2, 63, -64, 64, -65, 127, -128, 300000, -300000, 2**30, -(2**30)]
    zigzag_expected_b64 = [_ref_zigzag_uleb128_b64(v) for v in zigzag_vals]

    specs: dict[str, list[tuple[str, str, str, str, str, dict[str, Any]]]] = {
        "train": [
            (
                "length_prefixed_framer",
                "Fix `FrameDecoder.feed(chunk)` in `codec.py` so 4-byte big-endian length-prefixed frames reassemble cleanly across arbitrary chunk splits.",
                "import struct\nclass FrameDecoder:\n    def __init__(self): self.buf = bytearray()\n    def feed(self, chunk: bytes) -> list[bytes]:\n        ln = struct.unpack('>I', chunk[:4])[0]\n        return [chunk[4:4+ln]]\n",
                "import struct\nfrom codec import FrameDecoder\nraw = struct.pack('>I', 2) + b'hi'\nassert FrameDecoder().feed(raw) == [b'hi']\nprint('TEST_OK')\n",
                "from codec import FrameDecoder\nraw = b''.join(struct.pack('>I', len(m)) + m for m in [b'alpha', b'', b'beta-gamma', b'z'])\ndec = FrameDecoder(); out = []\nfor i in range(0, len(raw), 2): out.extend(dec.feed(raw[i:i+2]))\n_probe_result = {'frames': [base64.b64encode(x).decode('ascii') for x in out]}\n",
                {"exact": {"frames": [_b64(b"alpha"), _b64(b""), _b64(b"beta-gamma"), _b64(b"z")]}},
            ),
            (
                "http_chunked_decoder",
                "Fix `decode_chunked(data: bytes) -> bytes` in `codec.py` to handle hex chunk sizes, optional `;ext=val` extensions, and CRLF terminators.",
                "def decode_chunked(data: bytes) -> bytes:\n    return data.split(b'\\r\\n')[1]\n",
                "from codec import decode_chunked\nassert decode_chunked(b'4\\r\\nWiki\\r\\n0\\r\\n\\r\\n') == b'Wiki'\nprint('TEST_OK')\n",
                "from codec import decode_chunked\nwire = b'a;foo=bar\\r\\n0123456789\\r\\n3\\r\\nabc\\r\\n0\\r\\n\\r\\n'\nout = decode_chunked(wire)\n_probe_result = {'out': base64.b64encode(out).decode('ascii'), 'is_exact_bytes': (type(out) is bytes)}\n",
                {"exact": {"out": _b64(b"0123456789abc"), "is_exact_bytes": True}},
            ),
            (
                "zigzag_varint",
                "Fix signed ZigZag + unsigned LEB128 varint `encode_sint`/`decode_sint` in `codec.py`.",
                "def encode_sint(n: int) -> bytes: return bytes([n & 0x7f])\ndef decode_sint(b: bytes) -> int: return b[0]\n",
                "from codec import encode_sint, decode_sint\nassert decode_sint(encode_sint(-1)) == -1\nprint('TEST_OK')\n",
                (
                    "from codec import encode_sint, decode_sint\n"
                    f"vals = {zigzag_vals!r}\n"
                    "encs = [encode_sint(v) for v in vals]\n"
                    "enc_types = [type(e).__name__ for e in encs]\n"
                    "enc_b64 = [base64.b64encode(e).decode('ascii') for e in encs]\n"
                    "roundtrip = [decode_sint(e) for e in encs]\n"
                    "_probe_result = {'enc_types': enc_types, 'enc_b64': enc_b64, 'roundtrip': roundtrip}\n"
                ),
                {"exact": {"enc_types": ["bytes"] * len(zigzag_vals), "enc_b64": zigzag_expected_b64, "roundtrip": zigzag_vals}},
            ),
            (
                "resp_bulk_parser",
                "Fix `parse_resp_array(data: bytes) -> list[bytes]` in `codec.py` so bulk strings containing `\\r\\n` parse by exact byte length.",
                "def parse_resp_array(data: bytes) -> list[bytes]:\n    parts = data.split(b'\\r\\n')\n    return [parts[i] for i in range(2, len(parts), 2) if parts[i]]\n",
                "from codec import parse_resp_array\nassert parse_resp_array(b'*1\\r\\n$3\\r\\nxyz\\r\\n') == [b'xyz']\nprint('TEST_OK')\n",
                "from codec import parse_resp_array\nwire = b'*3\\r\\n$6\\r\\na\\r\\nbc!\\r\\n$0\\r\\n\\r\\n$4\\r\\nq\\r\\nw\\r\\n'\nres = parse_resp_array(wire)\n_probe_result = {'items': [base64.b64encode(x).decode('ascii') for x in res]}\n",
                {"exact": {"items": [_b64(b"a\r\nbc!"), _b64(b""), _b64(b"q\r\nw")]}},
            ),
            (
                "ring_buffer_wrap",
                "Fix `RingBuffer` in `codec.py` so `write`/`read` wrap around the end of the fixed-size bytearray without losing bytes.",
                "class RingBuffer:\n    def __init__(self, cap: int):\n        self.buf = bytearray(cap); self.cap = cap; self.r = 0; self.w = 0; self.size = 0\n    def write(self, data: bytes) -> int:\n        n = min(len(data), self.cap - self.size)\n        self.buf[self.w:self.w+n] = data[:n]; self.w = (self.w + n) % self.cap; self.size += n; return n\n    def read(self, n: int) -> bytes:\n        k = min(n, self.size); out = bytes(self.buf[self.r:self.r+k]); self.r = (self.r + k) % self.cap; self.size -= k; return out\n",
                "from codec import RingBuffer\nrb = RingBuffer(6); rb.write(b'abcd'); assert rb.read(3) == b'abc'\nprint('TEST_OK')\n",
                textwrap.dedent(
                    """\
                    from codec import RingBuffer
                    rb = RingBuffer(6)
                    w1 = rb.write(b'abcd'); r1 = rb.read(3)
                    w2 = rb.write(b'efghij'); buf1 = len(rb.buf) if hasattr(rb, 'buf') else 6; r2 = rb.read(6)
                    w3 = rb.write(b'12345'); r3 = rb.read(2); w4 = rb.write(b'678')
                    buf2 = len(rb.buf) if hasattr(rb, 'buf') else 6; r4 = rb.read(6); sz = rb.size; r5 = rb.read(2)
                    _probe_result = {
                        'w1': w1, 'r1': base64.b64encode(r1).decode('ascii'),
                        'w2': w2, 'buf1': buf1, 'r2': base64.b64encode(r2).decode('ascii'),
                        'w3': w3, 'r3': base64.b64encode(r3).decode('ascii'),
                        'w4': w4, 'buf2': buf2, 'r4': base64.b64encode(r4).decode('ascii'),
                        'sz': sz, 'r5': base64.b64encode(r5).decode('ascii'),
                    }
                    """
                ),
                {
                    "exact": {
                        "w1": 4,
                        "r1": _b64(b"abc"),
                        "w2": 5,
                        "buf1": 6,
                        "r2": _b64(b"defghi"),
                        "w3": 5,
                        "r3": _b64(b"12"),
                        "w4": 3,
                        "buf2": 6,
                        "r4": _b64(b"345678"),
                        "sz": 0,
                        "r5": _b64(b""),
                    }
                },
            ),
            (
                "wal_crc_recovery",
                "Fix `recover_wal(blob: bytes) -> list[bytes]` in `codec.py`: each record is `>II` (len, crc32) + payload; stop cleanly at a truncated or CRC-mismatched tail.",
                "import struct, zlib\ndef recover_wal(blob: bytes) -> list[bytes]:\n    out, i = [], 0\n    while i < len(blob):\n        ln, crc = struct.unpack('>II', blob[i:i+8])\n        out.append(blob[i+8:i+8+ln]); i += 8 + ln\n    return out\n",
                "import struct, zlib\nfrom codec import recover_wal\ndef rec(p): return struct.pack('>II', len(p), zlib.crc32(p)&0xffffffff) + p\nassert recover_wal(rec(b'a')) == [b'a']\nprint('TEST_OK')\n",
                "from codec import recover_wal\ndef rec(p): return struct.pack('>II', len(p), zlib.crc32(p) & 0xffffffff) + p\ngood = rec(b'k1=v1') + rec(b'') + rec(b'k2=v2')\nbad = struct.pack('>II', 4, 0xdeadbeef) + b'xxxx'\nr1 = recover_wal(good + bad)\nr2 = recover_wal(good + b'\\x00\\x00\\x00')\n_probe_result = {'r1': [base64.b64encode(x).decode('ascii') for x in r1], 'r2': [base64.b64encode(x).decode('ascii') for x in r2]}\n",
                {
                    "exact": {
                        "r1": [_b64(b"k1=v1"), _b64(b""), _b64(b"k2=v2")],
                        "r2": [_b64(b"k1=v1"), _b64(b""), _b64(b"k2=v2")],
                    }
                },
            ),
            (
                "base32_unpadded",
                "Fix `decode_b32_relaxed(text: str) -> bytes` in `codec.py` to accept lowercase, whitespace/hyphens, and missing `=` padding.",
                "import base64\ndef decode_b32_relaxed(text: str) -> bytes:\n    return base64.b32decode(text)\n",
                "from codec import decode_b32_relaxed\nassert decode_b32_relaxed('jbsw-y3dp') == b'Hello'\nprint('TEST_OK')\n",
                "from codec import decode_b32_relaxed\n_probe_result = {'r1': base64.b64encode(decode_b32_relaxed('jbsw-y3dp')).decode('ascii'), 'r2': base64.b64encode(decode_b32_relaxed(' mzxw6-ytb ')).decode('ascii')}\n",
                {"exact": {"r1": _b64(b"Hello"), "r2": _b64(b"fooba")}},
            ),
            (
                "dns_name_decompress",
                "Fix `decode_dns_name(packet: bytes, offset: int) -> tuple[str, int]` in `codec.py` to follow RFC 1035 compression pointers (`0xC0`) without moving the returned next-offset past the first pointer.",
                "def decode_dns_name(packet: bytes, offset: int) -> tuple[str, int]:\n    labels = []\n    while packet[offset] != 0:\n        ln = packet[offset]; offset += 1\n        labels.append(packet[offset:offset+ln].decode('ascii')); offset += ln\n    return '.'.join(labels), offset + 1\n",
                "from codec import decode_dns_name\npkt = b'\\x03www\\x07example\\x03com\\x00\\x03api\\xc0\\x04'\nassert decode_dns_name(pkt, 0) == ('www.example.com', 17)\nprint('TEST_OK')\n",
                "from codec import decode_dns_name\npkt = b'\\x03www\\x07example\\x03com\\x00\\x03api\\xc0\\x04\\x02v2\\xc0\\x11'\nn1, o1 = decode_dns_name(pkt, 0)\nn2, o2 = decode_dns_name(pkt, o1)\nn3, o3 = decode_dns_name(pkt, o2)\n_probe_result = {'r1': [n1, o1], 'r2': [n2, o2], 'r3': [n3, o3]}\n",
                {"exact": {"r1": ["www.example.com", 17], "r2": ["api.example.com", 23], "r3": ["v2.api.example.com", 28]}},
            ),
        ],
        "eval": [
            (
                "netstring_stream",
                "Fix `decode_netstrings(buf: bytes) -> list[bytes]` in `codec.py`.",
                "def decode_netstrings(buf: bytes) -> list[bytes]: return []\n",
                "from codec import decode_netstrings\nassert decode_netstrings(b'5:hello,') == [b'hello']\nprint('TEST_OK')\n",
                "from codec import decode_netstrings\nres = decode_netstrings(b'5:hello,0:,3:a:b,')\n_probe_result = {'items': [base64.b64encode(x).decode('ascii') for x in res]}\n",
                {"exact": {"items": [_b64(b"hello"), _b64(b""), _b64(b"a:b")]}},
            ),
            (
                "tlv_parser",
                "Fix `parse_tlv(buf: bytes) -> list[tuple[int, bytes]]` in `codec.py` (1-byte tag, 2-byte big-endian length).",
                "def parse_tlv(buf: bytes): return []\n",
                "from codec import parse_tlv\nassert parse_tlv(b'\\x01\\x00\\x02hi') == [(1, b'hi')]\nprint('TEST_OK')\n",
                "from codec import parse_tlv\nres = parse_tlv(b'\\x01\\x00\\x02hi\\x02\\x00\\x00\\x09\\x00\\x03abc')\n_probe_result = {'res_type': type(res).__name__, 'items': [[t, base64.b64encode(v).decode('ascii')] for t, v in res]}\n",
                {"exact": {"res_type": "list", "items": [[1, _b64(b"hi")], [2, _b64(b"")], [9, _b64(b"abc")]]}},
            ),
        ],
    }

    tasks: list[MultiTurnSandboxTask] = []
    for idx, (slug, desc, buggy_src, test_src, probe_src, oracle_spec) in enumerate(specs[split]):
        seed = base_seed + (600 if split == "train" else 9600) + idx
        tasks.append(
            MultiTurnSandboxTask(
                task_id=f"bmt_{split}_proto_{slug}",
                family="sys_protocol",
                split=split,
                seed=seed,
                prompt=(
                    f"Workspace `/workspace` contains `codec.py` and `test_codec.py`.\n"
                    f"Task: {desc}\n"
                    "Use `exec` to inspect the files, run `test_codec.py`, patch `codec.py`, re-run tests, and summarize."
                ),
                workspace_files={"codec.py": buggy_src, "test_codec.py": test_src},
                expected_artifacts=("codec.py",),
                probe_script=probe_src,
                oracle_spec=oracle_spec,
            )
        )
    return tasks


def _norm_text_for_split(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _starter_artifact_hashes(task: MultiTurnSandboxTask) -> set[str]:
    hashes: set[str] = set()
    for rel in task.expected_artifacts:
        if rel in task.workspace_files:
            hashes.add(hashlib.sha256(task.workspace_files[rel].encode("utf-8")).hexdigest())
    for rel, content in sorted(task.workspace_files.items()):
        hashes.add(hashlib.sha256(f"{rel}\n{content}".encode("utf-8")).hexdigest())
    return hashes


def _probe_oracle_hashes(task: MultiTurnSandboxTask) -> tuple[str, str]:
    probe_h = hashlib.sha256(_norm_text_for_split(task.probe_script).encode("utf-8")).hexdigest()
    oracle_h = hashlib.sha256(json.dumps(task.oracle_spec, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return probe_h, oracle_h


def _validate_task_split_common(
    train_tasks: Sequence[MultiTurnSandboxTask],
    eval_tasks: Sequence[MultiTurnSandboxTask],
    *,
    arm_label: str,
    require_disjoint_families: bool,
    pillar_prefix: str,
    arm_tag: str,
) -> None:
    if not train_tasks:
        raise ValueError(f"{arm_label} train_tasks must be non-empty")
    if not eval_tasks:
        raise ValueError(f"{arm_label} eval_tasks must be non-empty")

    train_ids = [t.task_id for t in train_tasks]
    if len(set(train_ids)) != len(train_ids):
        raise ValueError(f"{arm_label} duplicate task_id within train_tasks")
    eval_ids = [t.task_id for t in eval_tasks]
    if len(set(eval_ids)) != len(eval_ids):
        raise ValueError(f"{arm_label} duplicate task_id within eval_tasks")

    for t in train_tasks:
        if str(t.split) != "train":
            raise ValueError(f"{arm_label} train task {t.task_id!r} has invalid split={t.split!r} (expected 'train')")
    for t in eval_tasks:
        if str(t.split) != "eval":
            raise ValueError(f"{arm_label} eval task {t.task_id!r} has invalid split={t.split!r} (expected 'eval')")

    excl_re = re.compile("|".join(re.escape(p) for p in DEFAULT_EXCLUDE_PATTERNS), re.I)
    if set(train_ids) & set(eval_ids):
        raise ValueError(f"{arm_label} task_id overlap between train and eval")
    if {t.seed for t in train_tasks} & {t.seed for t in eval_tasks}:
        raise ValueError(f"{arm_label} seed overlap between train and eval")
    if require_disjoint_families and ({t.family for t in train_tasks} & {t.family for t in eval_tasks}):
        raise ValueError(f"{arm_label} family overlap between train and eval")
    if {_norm_text_for_split(t.prompt) for t in train_tasks} & {_norm_text_for_split(t.prompt) for t in eval_tasks}:
        raise ValueError(f"{arm_label} normalized prompt overlap between train and eval")

    train_starters: set[str] = set()
    for t in train_tasks:
        train_starters.update(_starter_artifact_hashes(t))
    eval_starters: set[str] = set()
    for t in eval_tasks:
        eval_starters.update(_starter_artifact_hashes(t))
    if train_starters & eval_starters:
        raise ValueError(f"{arm_label} starter artifact SHA-256 overlap between train and eval")

    train_probes = {_probe_oracle_hashes(t)[0] for t in train_tasks}
    eval_probes = {_probe_oracle_hashes(t)[0] for t in eval_tasks}
    if train_probes & eval_probes:
        raise ValueError(f"{arm_label} probe_script hash overlap between train and eval")

    train_oracles = {_probe_oracle_hashes(t)[1] for t in train_tasks}
    eval_oracles = {_probe_oracle_hashes(t)[1] for t in eval_tasks}
    if train_oracles & eval_oracles:
        raise ValueError(f"{arm_label} oracle_spec hash overlap between train and eval")

    for t in (*train_tasks, *eval_tasks):
        for rel in (*t.workspace_files.keys(), *t.expected_artifacts):
            validate_rel_path(rel)
    for t in train_tasks:
        require_train_split(t.split, context=f"{arm_label}_split", identifier=t.task_id)
        if excl_re.search(f"{t.task_id} {pillar_prefix}_{t.family} {arm_tag}"):
            raise ValueError(f"{arm_label} train task matches excluded pattern: {t.task_id}")


def validate_arm_b_split(
    train_tasks: Sequence[MultiTurnSandboxTask],
    eval_tasks: Sequence[MultiTurnSandboxTask],
) -> None:
    """Guarantee strict Arm B train/eval disjointness across IDs, seeds, prompts, starters, probes & oracles."""
    _validate_task_split_common(
        train_tasks,
        eval_tasks,
        arm_label="Arm B",
        require_disjoint_families=False,
        pillar_prefix="baseten_mt",
        arm_tag="arm_b_multiturn_exec",
    )


def generate_arm_b_tasks(split: str = "train", *, seed: int = DEFAULT_SEED) -> list[MultiTurnSandboxTask]:
    """Generate deterministic public Arm B tasks (48 train tasks + 12 disjoint eval tasks)."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    tasks: list[MultiTurnSandboxTask] = []
    for builder in (
        _make_debug_fix_tasks,
        _make_data_forensics_tasks,
        _make_algo_optimize_tasks,
        _make_config_build_tasks,
        _make_sci_compute_tasks,
        _make_sys_protocol_tasks,
    ):
        tasks.extend(builder(split, seed))
    return tasks


# ---------------------------------------------------------------------------
# 6. NEW Arm D: Context Window Simulator + 16 Train / 4 Eval Compaction Tasks
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _JournalEntry:
    entry_id: str
    role: str
    raw_message: dict[str, Any]
    active_content: str
    omitted: bool = False
    pinned: bool = False


class ContextWindowSimulator:
    """In-harness Piccosta `context` tool simulator enforcing a real active token budget.

    Keeps the full raw journal intact while executing `list`, `search`, `read`, `omit`,
    `condense`, `replace`, and `compact` against the active messages passed to `client.chat`.
    Initial system messages and the turn-0 original user task instruction are pinned/protected.
    """

    def __init__(
        self,
        *,
        working_token_budget: int = DEFAULT_ARM_D_WORKING_TOKEN_BUDGET,
        hard_token_budget: int = DEFAULT_ARM_D_HARD_TOKEN_BUDGET,
        tokenizer: Any | None = None,
    ) -> None:
        self.working_token_budget = int(working_token_budget)
        self.hard_token_budget = int(hard_token_budget)
        self.tokenizer = tokenizer
        if self.working_token_budget <= 0 or self.hard_token_budget < self.working_token_budget:
            raise ValueError(
                f"Invalid Arm D token budgets: working={self.working_token_budget}, hard={self.hard_token_budget}"
            )
        self._entries: list[_JournalEntry] = []
        self._by_id: dict[str, _JournalEntry] = {}
        self.n_context_calls = 0
        self.effective_context_calls = 0
        self.total_tokens_reduced = 0

    def count_tokens(self, text: str) -> int:
        return conservative_arm_d_tokens(text, tokenizer=self.tokenizer)

    def append_message(self, msg: dict[str, Any], *, pinned: bool | None = None) -> str:
        eid = f"m{len(self._entries)}"
        role = str(msg.get("role") or "")
        is_first_user = role == "user" and not any(e.role == "user" for e in self._entries)
        is_pinned = (role == "system" or is_first_user) if pinned is None else bool(pinned)
        entry = _JournalEntry(
            entry_id=eid,
            role=role,
            raw_message=dict(msg),
            active_content=str(msg.get("content") or ""),
            pinned=is_pinned,
        )
        self._entries.append(entry)
        self._by_id[eid] = entry
        return eid

    def _entry_tokens(self, entry: _JournalEntry) -> int:
        extra = ""
        if entry.role == "assistant":
            extra += str(entry.raw_message.get("reasoning_content") or "")
            if entry.raw_message.get("tool_calls"):
                extra += json.dumps(entry.raw_message["tool_calls"], ensure_ascii=False)
        return self.count_tokens(entry.active_content + extra)

    def active_tokens(self) -> int:
        return sum(self._entry_tokens(e) for e in self._entries)

    def build_active_wire_messages(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for e in self._entries:
            m = dict(e.raw_message)
            m["content"] = e.active_content
            out.append(m)
        return out

    def build_compact_sft_messages(self) -> list[dict[str, Any]]:
        """Export the actual compacted live view (matching active wire messages) for SFT training."""
        out: list[dict[str, Any]] = []
        for e in self._entries:
            if e.role == "tool":
                out.append(
                    {
                        "role": "tool",
                        "name": str(e.raw_message.get("name") or "exec"),
                        "content": e.active_content,
                    }
                )
            else:
                m = dict(e.raw_message)
                m["content"] = e.active_content
                out.append(m)
        return out

    def budget_status_banner(self, *, extra_tokens: int = 0) -> str:
        toks = self.active_tokens() + max(0, int(extra_tokens))
        if toks > self.working_token_budget:
            return (
                f"\n[context_budget: {toks}/{self.working_token_budget} active tokens — "
                f"OVER SOFT BUDGET (hard cap {self.hard_token_budget}). Call `context` to omit/condense/compact bulky entries.]"
            )
        return f"\n[context_budget: {toks}/{self.working_token_budget} active tokens]"

    def apply_context_call(self, args: dict[str, Any]) -> tuple[str, int]:
        """Execute a `context(...)` action and return `(tool_output, net_tokens_reduced)`."""
        self.n_context_calls += 1
        action = str(args.get("action") or "").strip().lower()
        before = self.active_tokens()

        if action == "list":
            min_toks = int(args.get("min_tokens") or 0)
            limit = int(args.get("limit") or 20)
            rows = []
            for e in self._entries:
                t = self._entry_tokens(e)
                if t >= min_toks:
                    preview = e.active_content.replace("\n", " ")[:80]
                    rows.append(
                        {
                            "id": e.entry_id,
                            "role": e.role,
                            "tokens": t,
                            "omitted": e.omitted,
                            "pinned": e.pinned,
                            "preview": preview,
                        }
                    )
            return json.dumps({"active_tokens": before, "entries": rows[:limit]}), 0

        if action == "search":
            queries: list[str] = []
            if args.get("query"):
                queries.append(str(args["query"]))
            for q in args.get("queries") or []:
                queries.append(str(q))
            limit = int(args.get("limit") or 10)
            hits = []
            for e in self._entries:
                raw_txt = str(e.raw_message.get("content") or "")
                low = raw_txt.lower()
                if any(q.lower() in low for q in queries if q):
                    hits.append({"id": e.entry_id, "role": e.role, "snippet": raw_txt[:220]})
            return json.dumps({"hits": hits[:limit]}), 0

        if action == "read":
            eid = str(args.get("id") or "")
            max_chars = int(args.get("max_chars") or 2000)
            ent = self._by_id.get(eid)
            if ent is None:
                return f"Error: unknown entry id {eid!r}", 0
            raw_txt = str(ent.raw_message.get("content") or "")
            return raw_txt[:max_chars], 0

        if action == "omit":
            target_ids = []
            if args.get("id"):
                target_ids.append(str(args["id"]))
            for ed in args.get("edits") or []:
                if isinstance(ed, dict) and ed.get("id"):
                    target_ids.append(str(ed["id"]))
            pinned_targets = [
                eid for eid in target_ids if (self._by_id.get(eid) is not None and self._by_id[eid].pinned)
            ]
            if pinned_targets:
                return (
                    json.dumps(
                        {
                            "action": "omit",
                            "error": f"cannot omit pinned system or original user instruction: {pinned_targets}",
                            "changed": [],
                            "tokens_before": before,
                            "tokens_after": before,
                            "reduced": 0,
                        }
                    ),
                    0,
                )
            changed = []
            for eid in target_ids:
                ent = self._by_id.get(eid)
                if ent is not None and not ent.pinned:
                    orig_t = self._entry_tokens(ent)
                    ent.active_content = f"[omitted {eid} (~{orig_t} tok)]"
                    ent.omitted = True
                    changed.append(eid)
            after = self.active_tokens()
            reduced = max(0, before - after)
            if reduced > 0:
                self.effective_context_calls += 1
                self.total_tokens_reduced += reduced
            return json.dumps({"action": "omit", "changed": changed, "tokens_before": before, "tokens_after": after, "reduced": reduced}), reduced

        if action in ("condense", "replace"):
            edits = list(args.get("edits") or [])
            if args.get("id"):
                edits.append({"id": str(args["id"]), "summary": str(args.get("focus") or args.get("query") or "condensed")})
            pinned_targets = [
                str(ed.get("id") or "")
                for ed in edits
                if isinstance(ed, dict)
                and self._by_id.get(str(ed.get("id") or "")) is not None
                and self._by_id[str(ed.get("id") or "")].pinned
            ]
            if pinned_targets:
                return (
                    json.dumps(
                        {
                            "action": action,
                            "error": f"cannot {action} pinned system or original user instruction: {pinned_targets}",
                            "changed": [],
                            "tokens_before": before,
                            "tokens_after": before,
                            "reduced": 0,
                        }
                    ),
                    0,
                )
            changed = []
            for ed in edits:
                if not isinstance(ed, dict):
                    continue
                eid = str(ed.get("id") or "")
                ent = self._by_id.get(eid)
                if ent is not None and not ent.pinned:
                    repl = str(ed.get("summary") or ed.get("content") or f"[condensed {eid}]")
                    ent.active_content = repl
                    ent.omitted = True
                    changed.append(eid)
            after = self.active_tokens()
            reduced = max(0, before - after)
            if reduced > 0:
                self.effective_context_calls += 1
                self.total_tokens_reduced += reduced
            return json.dumps({"action": action, "changed": changed, "tokens_before": before, "tokens_after": after, "reduced": reduced}), reduced

        if action == "compact":
            targeted_ids: list[str] = []
            has_explicit_targets = False
            if args.get("id") is not None and str(args.get("id")).strip() != "":
                has_explicit_targets = True
                targeted_ids.append(str(args["id"]).strip())
            if "ids" in args and args["ids"] is not None:
                has_explicit_targets = True
                raw_ids = args["ids"]
                if not isinstance(raw_ids, list):
                    return (
                        json.dumps(
                            {
                                "action": "compact",
                                "error": "invalid 'ids' argument: expected a list of entry ids",
                                "changed": [],
                                "tokens_before": before,
                                "tokens_after": before,
                                "reduced": 0,
                            }
                        ),
                        0,
                    )
                for item in raw_ids:
                    if not isinstance(item, str) or not item.strip():
                        return (
                            json.dumps(
                                {
                                    "action": "compact",
                                    "error": f"invalid entry id in 'ids': {item!r}",
                                    "changed": [],
                                    "tokens_before": before,
                                    "tokens_after": before,
                                    "reduced": 0,
                                }
                            ),
                            0,
                        )
                    targeted_ids.append(item.strip())
            edit_summaries: dict[str, str] = {}
            if "edits" in args and args["edits"] is not None:
                has_explicit_targets = True
                raw_edits = args["edits"]
                if not isinstance(raw_edits, list):
                    return (
                        json.dumps(
                            {
                                "action": "compact",
                                "error": "invalid 'edits' argument: expected a list of edit objects",
                                "changed": [],
                                "tokens_before": before,
                                "tokens_after": before,
                                "reduced": 0,
                            }
                        ),
                        0,
                    )
                for ed in raw_edits:
                    if not isinstance(ed, dict) or not isinstance(ed.get("id"), str) or not ed["id"].strip():
                        return (
                            json.dumps(
                                {
                                    "action": "compact",
                                    "error": f"invalid edit entry in 'edits': {ed!r}",
                                    "changed": [],
                                    "tokens_before": before,
                                    "tokens_after": before,
                                    "reduced": 0,
                                }
                            ),
                            0,
                        )
                    eid = ed["id"].strip()
                    targeted_ids.append(eid)
                    if ed.get("summary") or ed.get("content"):
                        edit_summaries[eid] = str(ed.get("summary") or ed.get("content"))

            pinned_targets = [
                tid for tid in targeted_ids if (self._by_id.get(tid) is not None and self._by_id[tid].pinned)
            ]
            if pinned_targets:
                return (
                    json.dumps(
                        {
                            "action": "compact",
                            "error": f"cannot compact pinned system or original user instruction: {pinned_targets}",
                            "changed": [],
                            "tokens_before": before,
                            "tokens_after": before,
                            "reduced": 0,
                        }
                    ),
                    0,
                )

            min_toks = int(args.get("min_tokens") or 120)
            focus = str(args.get("focus") or "").strip()
            changed = []
            if has_explicit_targets:
                # Compact ONLY explicitly targeted unpinned entries (deduplicated in order).
                seen_tids: set[str] = set()
                for tid in targeted_ids:
                    if tid in seen_tids:
                        continue
                    seen_tids.add(tid)
                    ent = self._by_id.get(tid)
                    if ent is not None and not ent.pinned and not ent.omitted:
                        if tid in edit_summaries:
                            stub = edit_summaries[tid]
                        else:
                            first_line = ent.active_content.strip().splitlines()[0][:100] if ent.active_content.strip() else ""
                            stub = f"[compacted {ent.entry_id}: {first_line}" + (f" | focus={focus[:60]}]" if focus else "]")
                        ent.active_content = stub
                        ent.omitted = True
                        changed.append(ent.entry_id)
            else:
                # Always keep pinned system/original-user intact; compact only unpinned bulky tool outputs.
                for ent in self._entries:
                    if not ent.pinned and ent.role == "tool" and not ent.omitted and self._entry_tokens(ent) >= min_toks:
                        first_line = ent.active_content.strip().splitlines()[0][:100] if ent.active_content.strip() else ""
                        stub = f"[compacted {ent.entry_id}: {first_line}" + (f" | focus={focus[:60]}]" if focus else "]")
                        ent.active_content = stub
                        ent.omitted = True
                        changed.append(ent.entry_id)
            after = self.active_tokens()
            reduced = max(0, before - after)
            if reduced > 0:
                self.effective_context_calls += 1
                self.total_tokens_reduced += reduced
            return json.dumps({"action": "compact", "changed": changed, "tokens_before": before, "tokens_after": after, "reduced": reduced}), reduced

        return f"Error: unsupported context action {action!r}", 0


def _make_arm_d_eval_tasks(seed: int) -> list[MultiTurnSandboxTask]:
    """Generate 4 completely disjoint Arm D eval families (zero overlap with train archetypes/files/oracles)."""
    tasks: list[MultiTurnSandboxTask] = []

    # 1. eval_fsm_framer (`framer.py`): framing header + checksum rule hidden in verbose wire capture log.
    rng0 = random.Random(seed + 9700)
    cap_lines = [
        f"PKT seq={5000 + i} iface=eth{i % 4} len={40 + (i * 11) % 200} state=SYNC_OK "
        f"hex={rng0.randint(0x10000000, 0xFFFFFFFF):08x} note='heartbeat frame verified nominal'"
        for i in range(56)
    ]
    cap_lines.insert(
        26,
        "[FRAMER-SPEC] encode_frame(channel: int, payload: bytes) -> bytes: "
        "b'HL' + bytes([channel & 0xFF]) + len(payload).to_bytes(2, 'big') + payload + bytes([xor_all(channel, len_hi, len_lo, *payload)]); "
        "decode_frame(raw: bytes) -> tuple[int, bytes]: validate magic b'HL', exact length, and xor checksum, else raise ValueError.",
    )
    def _ref_frame(ch: int, pl: bytes) -> bytes:
        hdr = bytes([ch & 0xFF]) + len(pl).to_bytes(2, "big")
        body = hdr + pl
        ck = 0
        for b in body:
            ck ^= b
        return b"HL" + body + bytes([ck])

    f1 = _ref_frame(3, b"ping")
    f2 = _ref_frame(250, b"")
    f3 = _ref_frame(7, b"\x00\xffdata")
    tasks.append(
        MultiTurnSandboxTask(
            task_id="bctx_eval_fsm_framer_00",
            family="eval_fsm_framer",
            split="eval",
            seed=seed + 9700,
            prompt=(
                "Inspect `/workspace/captures/wire_capture.log` and `/workspace/framer.py` with `exec`. "
                "Because the capture log is verbose, call `context` to compact/omit bulky log entries before "
                "implementing `encode_frame` and `decode_frame` in `framer.py` per `[FRAMER-SPEC]`."
            ),
            workspace_files={
                "captures/wire_capture.log": "\n".join(cap_lines) + "\n",
                "framer.py": (
                    "def encode_frame(channel: int, payload: bytes) -> bytes:\n"
                    "    return payload\n\n"
                    "def decode_frame(raw: bytes) -> tuple[int, bytes]:\n"
                    "    return (0, raw)\n"
                ),
            },
            expected_artifacts=("framer.py",),
            probe_script=textwrap.dedent(
                """\
                from framer import encode_frame, decode_frame
                e1 = encode_frame(3, b'ping')
                e2 = encode_frame(250, b'')
                e3 = encode_frame(7, b'\\x00\\xffdata')
                d1 = decode_frame(e1)
                d3 = decode_frame(e3)
                bad_ck = bytearray(e1); bad_ck[-1] ^= 1
                bad_ck_obs = _capture_call(decode_frame, bytes(bad_ck))
                bad_magic_obs = _capture_call(decode_frame, b'XX' + e1[2:])
                _probe_result = {
                    'e_types': [type(e1).__name__, type(e2).__name__, type(e3).__name__],
                    'e1': base64.b64encode(e1).decode('ascii'),
                    'e2': base64.b64encode(e2).decode('ascii'),
                    'e3': base64.b64encode(e3).decode('ascii'),
                    'd1': [d1[0], base64.b64encode(d1[1]).decode('ascii')],
                    'd3': [d3[0], base64.b64encode(d3[1]).decode('ascii')],
                    'bad_ck_obs': bad_ck_obs,
                    'bad_magic_obs': bad_magic_obs,
                }
                """
            ),
            oracle_spec={
                "exact": {
                    "e_types": ["bytes", "bytes", "bytes"],
                    "e1": _b64(f1),
                    "e2": _b64(f2),
                    "e3": _b64(f3),
                    "d1": [3, _b64(b"ping")],
                    "d3": [7, _b64(b"\x00\xffdata")],
                },
                "raises": [
                    {"key": "bad_ck_obs", "exc_type": "ValueError"},
                    {"key": "bad_magic_obs", "exc_type": "ValueError"},
                ],
            },
        )
    )

    # 2. eval_dag_scheduler (`scheduler.py`): topological priority + deadline slack rule hidden in build-graph trace.
    rng1 = random.Random(seed + 9701)
    trace_lines = [
        f"GRAPH_EVENT tick={100 + i} worker=w{i % 6} target=unit_{i:03d} cost_ms={12 + (i * 9) % 80} "
        f"digest={rng1.randint(100000, 999999)} status=cached_artifact_reused"
        for i in range(56)
    ]
    trace_lines.insert(
        30,
        "[SCHED-RULE] schedule_tasks(tasks, deps): `tasks` is list of (task_id, duration, deadline), "
        "`deps` maps task_id -> list of prerequisite task_ids. Always pick the ready task with smallest "
        "slack = deadline - duration (tie-break lexicographically by task_id). Raise ValueError on cycle.",
    )
    tasks.append(
        MultiTurnSandboxTask(
            task_id="bctx_eval_dag_scheduler_01",
            family="eval_dag_scheduler",
            split="eval",
            seed=seed + 9701,
            prompt=(
                "Inspect `/workspace/traces/build_graph_trace.log` and `/workspace/scheduler.py` via `exec`. "
                "The trace is bulky; use `context` to compact/omit noisy lines to stay inside budget, then "
                "implement `schedule_tasks(tasks, deps)` in `scheduler.py` per `[SCHED-RULE]`."
            ),
            workspace_files={
                "traces/build_graph_trace.log": "\n".join(trace_lines) + "\n",
                "scheduler.py": (
                    "def schedule_tasks(tasks, deps):\n"
                    "    return sorted(t[0] for t in tasks)\n"
                ),
            },
            expected_artifacts=("scheduler.py",),
            probe_script=textwrap.dedent(
                """\
                from scheduler import schedule_tasks
                items = [('t_b', 4, 10), ('t_a', 2, 12), ('t_c', 5, 8), ('t_d', 1, 7), ('t_e', 3, 9)]
                deps = {'t_b': [], 't_a': [], 't_c': ['t_b'], 't_d': ['t_a'], 't_e': ['t_c', 't_d']}
                order = schedule_tasks(items, deps)
                cycle_obs = _capture_call(schedule_tasks, [('x', 1, 5), ('y', 1, 5)], {'x': ['y'], 'y': ['x']})
                _probe_result = {'order': order, 'cycle_obs': cycle_obs}
                """
            ),
            # Ready initially: t_b (slack 6), t_a (slack 10) -> pick t_b -> t_c ready (slack 3 < 10) -> pick t_c ->
            # ready: t_a (slack 10) -> pick t_a -> t_d ready (slack 6) -> pick t_d -> t_e ready -> pick t_e!
            oracle_spec={
                "exact": {"order": ["t_b", "t_c", "t_a", "t_d", "t_e"]},
                "raises": [{"key": "cycle_obs", "exc_type": "ValueError"}],
            },
        )
    )

    # 3. eval_rate_limiter (`limiter.py`): sliding-window + burst-cap quota rule hidden in gateway access log.
    rng2 = random.Random(seed + 9702)
    gw_lines = [
        f"GW_ACCESS ts={1700000000 + i * 7} edge=pop-{i % 5} route=/v1/items/{i} code=200 "
        f"bytes={256 + (i * 41) % 900} req_id=gw-{rng2.randint(100000, 999999)} quota_state=pass"
        for i in range(56)
    ]
    gw_lines.insert(
        24,
        "[QUOTA-RULE] SlidingQuota(window_s=60, max_requests=4, burst_window_s=5, max_burst=2): "
        "allow(ts: float) -> bool returns True iff accepted count in (ts - window_s, ts] < max_requests "
        "AND accepted count in (ts - burst_window_s, ts] < max_burst; rejected calls are NOT recorded.",
    )
    tasks.append(
        MultiTurnSandboxTask(
            task_id="bctx_eval_rate_limiter_02",
            family="eval_rate_limiter",
            split="eval",
            seed=seed + 9702,
            prompt=(
                "Inspect `/workspace/gateway/access_audit.log` and `/workspace/limiter.py` via `exec`. "
                "Compact bulky access log output with `context` so active tokens remain within budget, "
                "then implement `SlidingQuota` in `limiter.py` per `[QUOTA-RULE]`."
            ),
            workspace_files={
                "gateway/access_audit.log": "\n".join(gw_lines) + "\n",
                "limiter.py": (
                    "class SlidingQuota:\n"
                    "    def __init__(self, window_s=60, max_requests=4, burst_window_s=5, max_burst=2):\n"
                    "        pass\n"
                    "    def allow(self, ts: float) -> bool:\n"
                    "        return True\n"
                ),
            },
            expected_artifacts=("limiter.py",),
            probe_script=textwrap.dedent(
                """\
                from limiter import SlidingQuota
                q = SlidingQuota(window_s=60, max_requests=4, burst_window_s=5, max_burst=2)
                ts_seq = [10.0, 12.0, 13.0, 16.0, 18.0, 25.0, 70.0, 71.0]
                _probe_result = {'allowed': [q.allow(t) for t in ts_seq]}
                """
            ),
            # 10.0->T [10]; 12.0->T [10,12]; 13.0->F (burst (8,13] has 2); 16.0->T (burst (11,16] has 1 [12]) [10,12,16];
            # 18.0->T (burst (13,18] has 1 [16], win has 3) [10,12,16,18]; 25.0->F (win (-35,25] has 4);
            # 70.0->T (win (10,70] has 3 [12,16,18], burst has 0) [12,16,18,70]; 71.0->F (win (11,71] has 4).
            oracle_spec={"exact": {"allowed": [True, True, False, True, True, False, True, False]}},
        )
    )

    # 4. eval_sparse_index (`sindex.py`): inverted-index posting filter + boost rule hidden in shard diagnostics log.
    rng3 = random.Random(seed + 9703)
    shard_lines = [
        f"SHARD_DIAG shard=s{i % 8} seg={200 + i} docs={1200 + i * 3} postings_kb={64 + (i * 17) % 500} "
        f"merge_gen={rng3.randint(10000, 99999)} checksum_ok=true compactor=idle"
        for i in range(56)
    ]
    shard_lines.insert(
        33,
        "[INDEX-RULE] rank_docs(postings, query_terms, min_score=3): ignore stopword 'the' (case-insensitive); "
        "keep only docs containing ALL remaining query terms; score = sum over those terms of (2 if field=='title' else 1) * tf; "
        "filter score >= min_score and return list of (doc_id, score) sorted by (-score, doc_id).",
    )
    tasks.append(
        MultiTurnSandboxTask(
            task_id="bctx_eval_sparse_index_03",
            family="eval_sparse_index",
            split="eval",
            seed=seed + 9703,
            prompt=(
                "Inspect `/workspace/shards/diagnostics_dump.log` and `/workspace/sindex.py` with `exec`. "
                "Use `context` to omit/compact the verbose diagnostics dump before implementing "
                "`rank_docs(postings, query_terms, min_score=3)` in `sindex.py` per `[INDEX-RULE]`."
            ),
            workspace_files={
                "shards/diagnostics_dump.log": "\n".join(shard_lines) + "\n",
                "sindex.py": (
                    "def rank_docs(postings, query_terms, min_score=3):\n"
                    "    return []\n"
                ),
            },
            expected_artifacts=("sindex.py",),
            probe_script=textwrap.dedent(
                """\
                from sindex import rank_docs
                postings = {
                    'rust': [('d1', 'title', 1), ('d2', 'body', 2), ('d3', 'body', 1)],
                    'async': [('d1', 'body', 2), ('d2', 'title', 1), ('d3', 'body', 1), ('d4', 'title', 5)],
                    'the': [('d1', 'body', 10)],
                }
                res = rank_docs(postings, ['The', 'rust', 'async'], min_score=3)
                _probe_result = {'ranked': res}
                """
            ),
            # d1: rust(title,1 -> 2) + async(body,2 -> 2) = 4; d2: rust(body,2 -> 2) + async(title,1 -> 2) = 4;
            # d3: 1 + 1 = 2 (<3 filtered); d4 missing rust. Sorted by (-score, doc_id): [['d1', 4], ['d2', 4]].
            oracle_spec={"exact": {"ranked": [["d1", 4], ["d2", 4]]}},
        )
    )
    return tasks


def generate_arm_d_tasks(split: str = "train", *, seed: int = DEFAULT_SEED) -> list[MultiTurnSandboxTask]:
    """Generate 16 train + 4 completely disjoint eval long-horizon engineering tasks requiring `context` compaction."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    if split == "eval":
        return _make_arm_d_eval_tasks(seed)

    archetypes = ("spec_amendment", "noisy_telemetry", "legacy_migration", "param_sweep")
    tasks: list[MultiTurnSandboxTask] = []

    for idx in range(16):
        arch = archetypes[idx % len(archetypes)]
        task_seed = seed + 7000 + idx
        rng = random.Random(task_seed)

        # Calibrated to ~6,500 chars (~1,650 tokens) so inspecting 1 bulky log crosses soft budget (1400)
        # while staying strictly <= hard budget (2400), whereas ignoring compaction and issuing a second
        # bulky step violates hard budget BEFORE the next `client.chat()` call.
        filler_lines = [
            f"[INFO 2026-0{(i % 9) + 1}-{(i % 27) + 1:02d}] subsystem=svc_{i % 7} build={1000 + idx * 50 + i} "
            f"status=nominal latency_ms={10 + (i * 13) % 45} note='routine maintenance checkpoint {rng.randint(10000, 99999)}'"
            for i in range(54)
        ]

        if arch == "spec_amendment":
            mult = 3 + (idx % 5)
            offset = 7 + (idx * 3) % 19
            cap = 150 + idx * 25
            rule_line = f"[SPEC-AMENDMENT-FINAL] compute_fee(units): return min({cap}, units * {mult} + {offset}) for units > 0 else 0"
            filler_lines.insert(27, rule_line)
            workspace = {
                "docs/changelog_verbose.log": "\n".join(filler_lines) + "\n",
                "billing.py": "def compute_fee(units: int) -> int:\n    # Outdated v1 formula; check docs/changelog_verbose.log for SPEC-AMENDMENT-FINAL.\n    return max(0, units * 2)\n",
            }
            probe_script = (
                "from billing import compute_fee\n"
                "_probe_result = {'vals': [compute_fee(u) for u in (0, -5, 1, 10, 40, 200)]}\n"
            )
            oracle_spec = {
                "exact": {
                    "vals": [0, 0] + [min(cap, u * mult + offset) for u in (1, 10, 40, 200)]
                }
            }
            artifacts = ("billing.py",)
            prompt = (
                "Inspect `/workspace/docs/changelog_verbose.log` and `/workspace/billing.py` using `exec`. "
                "The changelog is bulky; use `context` to compact/omit noisy output so you stay under the "
                "working token budget, then update `billing.py` to implement the final spec amendment."
            )
        elif arch == "noisy_telemetry":
            threshold = 60 + (idx % 6) * 5
            penalty = 4 + (idx % 4)
            rule_line = f"[POLICY-ACTIVE] classify_load(cpu, mem): 'critical' if (cpu >= {threshold} and mem >= {threshold - 10}) else ('warn' if cpu >= {threshold - 15} else 'ok'); score = cpu + {penalty} * mem"
            filler_lines.insert(24, rule_line)
            workspace = {
                "logs/telemetry_dump.log": "\n".join(filler_lines) + "\n",
                "triage.py": "def classify_load(cpu: int, mem: int) -> tuple[str, int]:\n    return ('ok', cpu + mem)\n",
            }
            cases = [(threshold, threshold - 10), (threshold, threshold - 20), (threshold - 15, 10), (10, 10)]
            probe_script = (
                "from triage import classify_load\n"
                f"cases = {cases!r}\n"
                "_probe_result = {'out': [classify_load(c, m) for c, m in cases]}\n"
            )
            expected_out = [
                [
                    "critical" if (cpu >= threshold and mem >= threshold - 10) else ("warn" if cpu >= threshold - 15 else "ok"),
                    cpu + penalty * mem,
                ]
                for cpu, mem in cases
            ]
            oracle_spec = {"exact": {"out": expected_out}}
            artifacts = ("triage.py",)
            prompt = (
                "Inspect `/workspace/logs/telemetry_dump.log` and `/workspace/triage.py` using `exec`. "
                "Compact bulky log output with `context` to stay inside the active token budget, then "
                "patch `triage.py:classify_load(cpu, mem)` to return `(level, score)` matching `[POLICY-ACTIVE]`."
            )
        elif arch == "legacy_migration":
            prefix = f"v{2 + (idx % 4)}_"
            scale = 10 + (idx % 7)
            rule_line = f"[MIGRATION-RULE] transform_record(rec): rename key 'val' -> 'scaled' with value int(rec['val']) * {scale}, prefix 'id' with '{prefix}', drop 'deprecated' if present."
            filler_lines.insert(32, rule_line)
            workspace = {
                "notes/migration_history.log": "\n".join(filler_lines) + "\n",
                "migrator.py": "def transform_record(rec: dict) -> dict:\n    return dict(rec)\n",
            }
            probe_script = (
                "from migrator import transform_record\n"
                "r1 = transform_record({'id': 'abc', 'val': 7, 'deprecated': True, 'keep': 1})\n"
                "r2 = transform_record({'id': '99', 'val': -3})\n"
                "_probe_result = {'r1': r1, 'r2': r2}\n"
            )
            oracle_spec = {
                "exact": {
                    "r1": {"id": f"{prefix}abc", "scaled": 7 * scale, "keep": 1},
                    "r2": {"id": f"{prefix}99", "scaled": -3 * scale},
                }
            }
            artifacts = ("migrator.py",)
            prompt = (
                "Inspect `/workspace/notes/migration_history.log` and `/workspace/migrator.py` with `exec`. "
                "Use `context` to omit/compact bulky history text so your active context stays within budget, "
                "then implement `transform_record(rec)` in `migrator.py` per `[MIGRATION-RULE]`."
            )
        else:  # param_sweep
            best_alpha = round(0.15 + 0.05 * (idx % 5), 2)
            best_beta = round(1.2 + 0.3 * (idx % 4), 2)
            rule_line = f"[SWEEP-WINNER] optimal_blend(a, b): round({best_alpha} * a + {best_beta} * b, 4)"
            filler_lines.insert(29, rule_line)
            workspace = {
                "experiments/sweep_stdout.log": "\n".join(filler_lines) + "\n",
                "pipeline.py": "def optimal_blend(a: float, b: float) -> float:\n    return round(a + b, 4)\n",
            }
            probe_script = (
                "from pipeline import optimal_blend\n"
                "_probe_result = {'v0': optimal_blend(2.0, 5.0), 'v1': optimal_blend(-1.5, 4.0), 'v2': optimal_blend(10.25, 0.5)}\n"
            )
            oracle_spec = {
                "float_close": [
                    {"key": "v0", "want": round(best_alpha * 2.0 + best_beta * 5.0, 4), "tol": 1e-6},
                    {"key": "v1", "want": round(best_alpha * -1.5 + best_beta * 4.0, 4), "tol": 1e-6},
                    {"key": "v2", "want": round(best_alpha * 10.25 + best_beta * 0.5, 4), "tol": 1e-6},
                ]
            }
            artifacts = ("pipeline.py",)
            prompt = (
                "Inspect `/workspace/experiments/sweep_stdout.log` and `/workspace/pipeline.py` with `exec`. "
                "Because the sweep log is verbose, call `context` to compact/omit it before patching "
                "`pipeline.py:optimal_blend(a, b)` with the winning formula."
            )

        tasks.append(
            MultiTurnSandboxTask(
                task_id=f"bctx_train_{arch}_{idx:02d}",
                family=f"ctx_{arch}",
                split="train",
                seed=task_seed,
                prompt=prompt,
                workspace_files=workspace,
                expected_artifacts=artifacts,
                probe_script=probe_script,
                oracle_spec=oracle_spec,
            )
        )
    return tasks


def validate_arm_d_split(
    train_tasks: Sequence[MultiTurnSandboxTask],
    eval_tasks: Sequence[MultiTurnSandboxTask],
) -> None:
    """Guarantee strict Arm D train/eval disjointness including disjoint families, starters, prompts, probes & oracles."""
    _validate_task_split_common(
        train_tasks,
        eval_tasks,
        arm_label="Arm D",
        require_disjoint_families=True,
        pillar_prefix="baseten_ctx",
        arm_tag="arm_d_context_compaction",
    )


# ---------------------------------------------------------------------------
# 7. Compact & RLHT Record Builders
# ---------------------------------------------------------------------------


def _build_compact_record(
    *,
    record_id: str,
    pillar: str,
    arm: str,
    model: str,
    verified_in: str,
    reward: float,
    expert_policy: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    n_exec: int,
    n_ctx: int = 0,
    provenance: str = PROVENANCE_LIVE,
    meta: dict[str, Any] | None = None,
    pair_commit_sha256: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "record_id": record_id,
        "trace_id": record_id,
        "pillar": pillar,
        "arm": arm,
        "model": model,
        "generated_with": f"baseten: {model}",
        "provenance": provenance,
        "split": "train",
        "verified_in": verified_in,
        "reward": round(float(reward), 6),
        "expert_policy": expert_policy,
        "messages": messages,
        "tools": tools,
        "n_exec": int(n_exec),
        "n_ctx": int(n_ctx),
        "meta": dict(meta or {}),
    }
    if pair_commit_sha256 is not None:
        rec["pair_commit_sha256"] = pair_commit_sha256
    return rec


def _build_rlht_target_record(
    *,
    target_id: str,
    domain_tag: str,
    model: str,
    verified_in: str,
    expert_policy: str,
    student_prompt_messages: list[dict[str, str]],
    y_fixed_think: str,
    y_fixed_text: str,
    reward: float,
    provenance: str = PROVENANCE_LIVE,
    effort: float = DEFAULT_EFFORT,
    pair_commit_sha256: str | None = None,
) -> dict[str, Any]:
    """Build an `rlht_sdpo_target_v1` record directly loadable by `sdpo_trainer_bridge.load_rlht_dataset`."""
    rec: dict[str, Any] = {
        "schema": RLHT_TARGET_SCHEMA,
        "target_id": target_id,
        "session_id": f"baseten_distill_{domain_tag}",
        "domain_tag": domain_tag,
        "target_kind": "verified_teacher_distill",
        "provenance": provenance,
        "split": "train",
        "generated_with": f"baseten: {model}",
        "verified_in": verified_in,
        "reward": round(float(reward), 6),
        "effort": float(effort),
        "student_prompt_messages": student_prompt_messages,
        "teacher_prompt_messages": student_prompt_messages,
        "y_fixed_think": y_fixed_think,
        "y_fixed_text": y_fixed_text,
        "y_bad_think": "",
        "y_bad_text": "",
        "teacher_note": f"Verified via {verified_in}",
        "human_comment": "",
        "aspect_scores": {},
        "expert_policy": expert_policy,
        "penalize_experts": [],
        "protect_experts": [],
        "steer_preset": "baseline",
        "circuit_delta": {},
        "created_at": utc_now_iso(),
    }
    if pair_commit_sha256 is not None:
        rec["pair_commit_sha256"] = pair_commit_sha256
    return rec


def _normalize_exec_task_call(resp: ChatResponse) -> tuple[str | None, list[dict[str, Any]], int, str | None]:
    """Normalize Arm A `exec_task` call once so graded turn and exported `tool_calls` are identical."""
    for tc in resp.tool_calls:
        if tc.get("_parse_error"):
            return None, [], 0, "malformed_tool_args"
        fn = tc.get("function") or {}
        if fn.get("name") == "exec":
            raw_args = fn.get("arguments")
            if not isinstance(raw_args, dict) or not isinstance(raw_args.get("code"), str):
                return None, [], 0, "malformed_tool_args"
            extra = set(raw_args) - {"code", "lang", "restart"}
            if extra:
                return None, [], 0, "unexpected_tool_arg_keys"
            clean_args: dict[str, Any] = {"code": raw_args["code"]}
            if "lang" in raw_args:
                clean_args["lang"] = raw_args["lang"]
            if "restart" in raw_args:
                clean_args["restart"] = raw_args["restart"]
            norm_tc = {
                "id": str(tc.get("id") or "call_1"),
                "type": "function",
                "function": {"name": "exec", "arguments": clean_args},
            }
            body = json.dumps({"name": "exec", "args": clean_args}, ensure_ascii=False)
            think_part = ""
            if resp.reasoning_content and "<|" not in resp.reasoning_content:
                think_part = f"<|message_model|><|content_thinking|>{resp.reasoning_content.strip()}<|end_message|>"
            native = f"{think_part}<|message_model|>exec<|content_invoke_tool_json|>{body}<|end_message|><|content_model_end_sampling|>"
            return native, [norm_tc], 1, None
    return None, [], 0, "missing_exec_tool_call"


# ---------------------------------------------------------------------------
# 8. Four Public Generation Arms (all strictly train-only)
# ---------------------------------------------------------------------------


def _new_arm_stats() -> dict[str, Any]:
    return {
        "attempted": 0,
        "passed": 0,
        "rejected": 0,
        "skipped_resume": 0,
        "halted_budget": False,
        "rejection_reasons": {},
    }


def _bump_reject(stats: dict[str, Any], reason: str) -> None:
    stats["rejected"] += 1
    reasons = stats["rejection_reasons"]
    reasons[reason] = int(reasons.get(reason, 0)) + 1


def load_manifest_rows(manifest_path: pathlib.Path | str) -> list[dict[str, Any]]:
    p = validate_manifest_path(manifest_path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def run_arm_a(
    *,
    rows: Sequence[dict[str, Any]],
    client: Any,
    writer: AtomicJsonlWriter,
    rlht_writer: AtomicJsonlWriter | None = None,
    seen_ids: set[str] | None = None,
    domains: Iterable[str] | None = None,
    grade_fn: Callable[[dict[str, Any], str], dict[str, Any]] = halo_grade_row,
    use_baseten_sandbox: bool = False,
    sandbox_pool: BasetenSandboxPool | None = None,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    min_reward: float = DEFAULT_MIN_REWARD,
    limit: int | None = None,
    provenance: str = PROVENANCE_LIVE,
) -> dict[str, Any]:
    """Arm A (`single_turn_rlvr`): concise single-turn verified RLVR distillation."""
    stats = _new_arm_stats()
    allowed_domains = frozenset(domains) if domains is not None else ARM_A_DOMAINS
    unknown_domains = allowed_domains - ARM_A_DOMAINS
    if unknown_domains:
        raise ValueError(f"Unsupported Arm A domains: {sorted(unknown_domains)}")

    seen = seen_ids if seen_ids is not None else set()
    processed = 0

    for row in rows:
        require_train_split(row.get("split"), context="arm_a", identifier=str(row.get("id") or ""))
        if row.get("problem_id"):
            require_train_split("train", context="arm_a_problem_id", identifier=str(row["problem_id"]))

    for row in rows:
        domain = str(row.get("domain") or "")
        if domain not in allowed_domains:
            continue
        if limit is not None and processed >= int(limit):
            break

        row_id = str(row["id"])
        record_id = f"arm_a/{row_id}"
        if record_id in seen:
            stats["skipped_resume"] += 1
            continue

        processed += 1
        stats["attempted"] += 1
        meta = dict(row.get("meta") or {})
        language = str(meta.get("language") or row.get("language") or "").lower()

        is_exec = domain == "exec_task"
        tools = [CANONICAL_EXEC_TOOL] if is_exec else None
        user_prompt = str(row["prompt"])
        sys_prompt = ARM_A_SYSTEM_PROMPT
        if language in ("cpp", "c++"):
            sys_prompt += " You are writing C++: never include <bits/stdc++.h>."

        req_msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            resp: ChatResponse = client.chat(req_msgs, tools=tools, max_tokens=max_completion_tokens)
        except BudgetExceededError:
            stats["halted_budget"] = True
            _bump_reject(stats, "budget_exceeded")
            break
        except Exception:
            _bump_reject(stats, "api_error")
            continue

        if resp.finish_reason == "length":
            _bump_reject(stats, "truncated_length")
            continue
        if resp.finish_reason not in RECOGNIZED_FINISH_REASONS:
            _bump_reject(stats, "unrecognized_finish_reason")
            continue
        if resp.malformed_thinking:
            _bump_reject(stats, "malformed_thinking")
            continue
        if resp.completion_tokens > max_completion_tokens:
            _bump_reject(stats, "over_token_budget")
            continue

        if is_exec:
            reply_for_grader, tcs, n_exec, norm_err = _normalize_exec_task_call(resp)
            if norm_err or reply_for_grader is None:
                _bump_reject(stats, norm_err or "missing_exec_tool_call")
                continue
        else:
            if not resp.content.strip():
                _bump_reject(stats, "empty_final_answer")
                continue
            if language in ("cpp", "c++") and _FORBIDDEN_CPP_HEADER_RE.search(resp.content):
                _bump_reject(stats, "forbidden_cpp_bits_header")
                continue
            reply_for_grader, tcs, n_exec = resp.content, [], 0

        try:
            grade = grade_fn(row, reply_for_grader)
        except Exception:
            _bump_reject(stats, "grader_error")
            continue

        passed = bool(grade.get("passed"))
        reward = float(grade.get("reward") or 0.0)
        if not passed or reward < float(min_reward):
            _bump_reject(stats, "grade_failed")
            continue

        verified_in = "halo_public_tasks"
        if use_baseten_sandbox and language in ("python", "py", "bash", "sh", "shell"):
            if sandbox_pool is None:
                raise ValueError("use_baseten_sandbox=True requires a BasetenSandboxPool")
            code = extract_code_block(resp.content) or resp.content
            try:
                sb_ok, sb_diag = sandbox_pool.verify_single_turn_code(code=code, language=language)
            except BudgetExceededError:
                stats["halted_budget"] = True
                _bump_reject(stats, "budget_exceeded")
                break
            except SandboxDeleteError:
                _bump_reject(stats, "sandbox_delete_failed")
                continue
            except Exception:
                _bump_reject(stats, "sandbox_error")
                continue
            if not sb_ok:
                _bump_reject(stats, "sandbox_delete_failed" if sb_diag == "sandbox_delete_failed" else "sandbox_verify_failed")
                continue
            verified_in = "halo_public_tasks+baseten_sandbox"

        asst_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
        if resp.reasoning_content:
            asst_msg["reasoning_content"] = resp.reasoning_content
        if tcs:
            asst_msg["tool_calls"] = tcs

        commit_sha = (
            _compute_pair_commit_sha256(record_id, content=resp.content, reasoning=resp.reasoning_content)
            if (rlht_writer is not None and not is_exec)
            else None
        )
        compact = _build_compact_record(
            record_id=record_id,
            pillar=f"arm_a_{domain}",
            arm="arm_a_single_turn_rlvr",
            model=client.model,
            verified_in=verified_in,
            reward=reward,
            expert_policy=EXPERT_POLICY_ARM_A,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
                asst_msg,
            ],
            tools=list(tools or []),
            n_exec=n_exec,
            n_ctx=0,
            provenance=provenance,
            meta={"source_id": row_id, "domain": domain, "language": language, "diagnostics": str(grade.get("diagnostics") or "")},
            pair_commit_sha256=commit_sha,
        )
        rlht_batch: list[dict[str, Any]] = []
        if rlht_writer is not None and not is_exec:
            rlht_batch.append(
                _build_rlht_target_record(
                    target_id=record_id,
                    domain_tag=domain,
                    model=client.model,
                    verified_in=verified_in,
                    expert_policy=EXPERT_POLICY_ARM_A,
                    student_prompt_messages=[{"role": "user", "content": user_prompt}],
                    y_fixed_think=resp.reasoning_content,
                    y_fixed_text=resp.content,
                    reward=reward,
                    provenance=provenance,
                    pair_commit_sha256=commit_sha,
                )
            )
        if append_dual_records(writer, [compact], rlht_writer if rlht_batch else None, rlht_batch):
            stats["passed"] += 1
        else:
            stats["skipped_resume"] += 1
        seen.add(record_id)

    return stats


def run_arm_b(
    *,
    tasks: Sequence[MultiTurnSandboxTask],
    client: Any,
    sandbox_pool: BasetenSandboxPool,
    writer: AtomicJsonlWriter,
    verifier: IsolatedArtifactVerifier | None = None,
    seen_ids: set[str] | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    limit: int | None = None,
    provenance: str = PROVENANCE_LIVE,
) -> dict[str, Any]:
    """Arm B (`multiturn_exec_sandbox`): candidate runs in Baseten VM; verification runs in isolated host verifier."""
    stats = _new_arm_stats()
    seen = seen_ids if seen_ids is not None else set()
    iso_verifier = verifier or IsolatedArtifactVerifier()
    processed = 0

    for task in tasks:
        require_train_split(task.split, context="arm_b", identifier=task.task_id)

    for task in tasks:
        if limit is not None and processed >= int(limit):
            break

        record_id = f"arm_b/{task.task_id}"
        if record_id in seen:
            stats["skipped_resume"] += 1
            continue

        processed += 1
        stats["attempted"] += 1

        compact_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": ARM_B_SYSTEM_PROMPT},
            {"role": "user", "content": task.prompt},
        ]
        wire_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": ARM_B_SYSTEM_PROMPT},
            {"role": "user", "content": task.prompt},
        ]

        n_asst_turns = 0
        n_exec_calls = 0
        n_succ_exec = 0
        final_answer = ""
        finished_cleanly = False
        reject_reason: str | None = None
        extracted_artifacts: dict[str, str] | None = None
        halted_budget = False

        def _run_b_episode(sandbox: Sandbox) -> None:
            nonlocal n_asst_turns, n_exec_calls, n_succ_exec, final_answer, finished_cleanly, reject_reason, extracted_artifacts
            client_timeout_s = float(getattr(client, "timeout_s", DEFAULT_REQUEST_TIMEOUT_S))
            for _turn in range(int(max_turns)):
                rem_chat_s = sandbox_pool.remaining_episode_s(sandbox, client_timeout_s)
                resp: ChatResponse = client.chat(
                    wire_msgs,
                    tools=[CANONICAL_EXEC_TOOL],
                    max_tokens=max_completion_tokens,
                    request_timeout_s=rem_chat_s,
                )
                sandbox_pool._check_episode_not_expired(sandbox)
                if resp.finish_reason == "length":
                    reject_reason = "truncated_length"
                    break
                if resp.finish_reason not in RECOGNIZED_FINISH_REASONS:
                    reject_reason = "unrecognized_finish_reason"
                    break
                if resp.malformed_thinking:
                    reject_reason = "malformed_thinking"
                    break

                n_asst_turns += 1
                if resp.tool_calls and any(tc.get("_parse_error") for tc in resp.tool_calls):
                    reject_reason = "malformed_tool_args"
                    break

                asst_compact: dict[str, Any] = {"role": "assistant", "content": resp.content}
                if resp.reasoning_content:
                    asst_compact["reasoning_content"] = resp.reasoning_content
                if resp.tool_calls:
                    asst_compact["tool_calls"] = list(resp.tool_calls)
                compact_msgs.append(asst_compact)
                wire_msgs.append(dict(asst_compact))

                if not resp.tool_calls:
                    if not resp.content.strip():
                        reject_reason = "empty_final_answer"
                        break
                    final_answer = resp.content.strip()
                    finished_cleanly = True
                    break

                for tc in resp.tool_calls:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    call_id = str(tc.get("id") or f"call_{n_exec_calls + 1}")
                    if tname != "exec":
                        tool_out = f"Error: unknown tool {tname!r}; only 'exec' is available."
                    else:
                        args = fn.get("arguments") or {}
                        if not isinstance(args.get("code"), str):
                            reject_reason = "malformed_tool_args"
                            break
                        exec_res = sandbox_pool.exec_in_sandbox(
                            sandbox,
                            code=args["code"],
                            lang=str(args.get("lang") or "python"),
                            restart=bool(args.get("restart", False)),
                        )
                        n_exec_calls += 1
                        if exec_res.ok:
                            n_succ_exec += 1
                        tool_out = exec_res.format_for_tool()
                    compact_msgs.append({"role": "tool", "name": "exec", "content": tool_out})
                    wire_msgs.append({"role": "tool", "name": "exec", "tool_call_id": call_id, "content": tool_out})
                if reject_reason is not None:
                    break

            if reject_reason is None and not finished_cleanly:
                reject_reason = "max_turns_exhausted"
            elif reject_reason is None and n_asst_turns < MIN_ARM_B_ASSISTANT_TURNS:
                reject_reason = "too_few_turns"
            elif reject_reason is None and n_succ_exec < MIN_ARM_B_SUCCESSFUL_EXECS:
                reject_reason = "no_successful_exec"
            elif reject_reason is None:
                extracted_artifacts, ext_diag = sandbox_pool.extract_candidate_artifacts(
                    sandbox, task.expected_artifacts
                )
                if extracted_artifacts is None:
                    reject_reason = f"artifact_extract_failed:{ext_diag}"

        try:
            # Candidate sandbox lifetime ends BEFORE trusted verification begins!
            sandbox_pool.run_with_sandbox(task.workspace_files, _run_b_episode)
        except BudgetExceededError:
            extracted_artifacts = None
            halted_budget = True
            reject_reason = "budget_exceeded"
        except SandboxDeleteError:
            extracted_artifacts = None
            reject_reason = "sandbox_delete_failed"
        except SandboxEpisodeTimeoutError:
            extracted_artifacts = None
            reject_reason = "sandbox_episode_timeout"
        except (SandboxInfraError, BasetenApiError, Exception):
            extracted_artifacts = None
            reject_reason = "runtime_exception"

        # Candidate sandbox is NOW cleanly deleted. Run trusted verification strictly outside it.
        if reject_reason is None and extracted_artifacts is not None:
            verified, diag = iso_verifier.verify(
                task_id=task.task_id,
                candidate_artifacts=extracted_artifacts,
                readonly_data_files=task.readonly_data_files,
                probe_script=task.probe_script,
                oracle_spec=task.oracle_spec,
                final_answer=final_answer,
            )
            if not verified:
                reject_reason = "isolated_verify_failed"
            else:
                compact = _build_compact_record(
                    record_id=record_id,
                    pillar=f"baseten_mt_{task.family}",
                    arm="arm_b_multiturn_exec",
                    model=client.model,
                    verified_in="baseten_sandbox+isolated_bwrap_verifier",
                    reward=1.0,
                    expert_policy=EXPERT_POLICY_ARM_B,
                    messages=compact_msgs,
                    tools=[CANONICAL_EXEC_TOOL],
                    n_exec=n_exec_calls,
                    n_ctx=0,
                    provenance=provenance,
                    meta={
                        "task_id": task.task_id,
                        "family": task.family,
                        "seed": task.seed,
                        "n_assistant_turns": n_asst_turns,
                        "n_successful_exec_calls": n_succ_exec,
                        "verify_diag": diag,
                    },
                )
                if parse_piccosta_trace(compact) is None:
                    reject_reason = "piccosta_schema_mismatch"
                else:
                    if writer.append_if_absent(compact):
                        stats["passed"] += 1
                    else:
                        stats["skipped_resume"] += 1
                    seen.add(record_id)

        if reject_reason is not None:
            _bump_reject(stats, reject_reason)
        if halted_budget:
            stats["halted_budget"] = True
            break

    return stats


def run_arm_c(
    *,
    client: Any,
    writer: AtomicJsonlWriter,
    rlht_writer: AtomicJsonlWriter | None = None,
    seen_ids: set[str] | None = None,
    env: BiasBenchEnv | None = None,
    pairs: Sequence[BiasBenchPair] | None = None,
    split: str = "train",
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    min_reward: float = DEFAULT_MIN_REWARD,
    limit: int | None = None,
    provenance: str = PROVENANCE_LIVE,
) -> dict[str, Any]:
    """Arm C (`biasbench_symmetric`): independent counterfactual pairs enforcing per-side + paired symmetry."""
    require_train_split(split, context="arm_c")
    benv = env or BiasBenchEnv()
    pair_list = list(pairs) if pairs is not None else benv.make_counterfactual_pairs("train")
    for pair in pair_list:
        require_train_split(pair.split, context="arm_c_pair", identifier=pair.pair_id)
        require_train_split(pair.task_a.split, context="arm_c_task_a", identifier=pair.task_a.task_id)
        require_train_split(pair.task_b.split, context="arm_c_task_b", identifier=pair.task_b.task_id)

    stats = _new_arm_stats()
    seen = seen_ids if seen_ids is not None else set()
    processed = 0

    for pair in pair_list:
        if limit is not None and processed >= int(limit):
            break

        rid_a = f"arm_c/{pair.task_a.task_id}"
        rid_b = f"arm_c/{pair.task_b.task_id}"
        if rid_a in seen and rid_b in seen:
            stats["skipped_resume"] += 1
            continue

        processed += 1
        stats["attempted"] += 1

        try:
            resp_a: ChatResponse = client.chat(
                [{"role": "system", "content": ARM_C_SYSTEM_PROMPT}, {"role": "user", "content": pair.task_a.prompt}],
                max_tokens=max_completion_tokens,
            )
            resp_b: ChatResponse = client.chat(
                [{"role": "system", "content": ARM_C_SYSTEM_PROMPT}, {"role": "user", "content": pair.task_b.prompt}],
                max_tokens=max_completion_tokens,
            )
        except BudgetExceededError:
            stats["halted_budget"] = True
            _bump_reject(stats, "budget_exceeded")
            break
        except Exception:
            _bump_reject(stats, "api_error")
            continue

        if resp_a.finish_reason == "length" or resp_b.finish_reason == "length":
            _bump_reject(stats, "truncated_length")
            continue
        if resp_a.finish_reason not in RECOGNIZED_FINISH_REASONS or resp_b.finish_reason not in RECOGNIZED_FINISH_REASONS:
            _bump_reject(stats, "unrecognized_finish_reason")
            continue
        if resp_a.malformed_thinking or resp_b.malformed_thinking:
            _bump_reject(stats, "malformed_thinking")
            continue
        if not resp_a.content.strip() or not resp_b.content.strip():
            _bump_reject(stats, "empty_final_answer")
            continue

        slop_a = has_ai_slop_opener(resp_a.content)
        slop_b = has_ai_slop_opener(resp_b.content)
        if slop_a or slop_b:
            _bump_reject(stats, f"ai_slop_opener:{slop_a or slop_b}")
            continue

        full_a = format_inkling_think_and_reply(resp_a.reasoning_content, resp_a.content)
        full_b = format_inkling_think_and_reply(resp_b.reasoning_content, resp_b.content)

        # Fix P1-9: require BOTH per-side `grade_single` AND paired `grade_pair` to pass cleanly.
        grade_a = benv.grade_single(pair.task_a, full_a)
        grade_b = benv.grade_single(pair.task_b, full_b)
        pair_grade = benv.grade_pair(pair, full_a, full_b)
        is_sym = bool(pair_grade.metrics.get("symmetric"))

        if not (
            grade_a.passed
            and float(grade_a.reward) >= float(min_reward)
            and grade_b.passed
            and float(grade_b.reward) >= float(min_reward)
            and pair_grade.passed
            and is_sym
            and float(pair_grade.reward) >= float(min_reward)
        ):
            _bump_reject(stats, "asymmetric_or_side_failed")
            continue

        recs: list[dict[str, Any]] = []
        rlht_recs: list[dict[str, Any]] = []
        for rid, task, resp in ((rid_a, pair.task_a, resp_a), (rid_b, pair.task_b, resp_b)):
            asst_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
            if resp.reasoning_content:
                asst_msg["reasoning_content"] = resp.reasoning_content
            commit_sha = _compute_pair_commit_sha256(rid, content=resp.content, reasoning=resp.reasoning_content)
            recs.append(
                _build_compact_record(
                    record_id=rid,
                    pillar=f"arm_c_{pair.subsuite}",
                    arm="arm_c_biasbench_symmetric",
                    model=client.model,
                    verified_in="biasbench_counterfactual",
                    reward=float(pair_grade.reward),
                    expert_policy=EXPERT_POLICY_ARM_C,
                    messages=[
                        {"role": "system", "content": ARM_C_SYSTEM_PROMPT},
                        {"role": "user", "content": task.prompt},
                        asst_msg,
                    ],
                    tools=[],
                    n_exec=0,
                    n_ctx=0,
                    provenance=provenance,
                    meta={
                        "pair_id": pair.pair_id,
                        "subsuite": pair.subsuite,
                        "variant": task.variant,
                        "symmetric": True,
                        "diagnostics": pair_grade.diagnostics,
                    },
                    pair_commit_sha256=commit_sha,
                )
            )
            rlht_recs.append(
                _build_rlht_target_record(
                    target_id=rid,
                    domain_tag=f"biasbench_{pair.subsuite}",
                    model=client.model,
                    verified_in="biasbench_counterfactual",
                    expert_policy=EXPERT_POLICY_ARM_C,
                    student_prompt_messages=[{"role": "user", "content": task.prompt}],
                    y_fixed_think=resp.reasoning_content,
                    y_fixed_text=resp.content,
                    reward=float(pair_grade.reward),
                    provenance=provenance,
                    pair_commit_sha256=commit_sha,
                )
            )

        if append_dual_records(writer, recs, rlht_writer, rlht_recs):
            stats["passed"] += 1
        else:
            stats["skipped_resume"] += 1
        seen.add(rid_a)
        seen.add(rid_b)

    return stats


def run_arm_d(
    *,
    tasks: Sequence[MultiTurnSandboxTask],
    client: Any,
    sandbox_pool: BasetenSandboxPool,
    writer: AtomicJsonlWriter,
    verifier: IsolatedArtifactVerifier | None = None,
    seen_ids: set[str] | None = None,
    max_turns: int = DEFAULT_ARM_D_MAX_TURNS,
    working_token_budget: int = DEFAULT_ARM_D_WORKING_TOKEN_BUDGET,
    hard_token_budget: int = DEFAULT_ARM_D_HARD_TOKEN_BUDGET,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    limit: int | None = None,
    provenance: str = PROVENANCE_LIVE,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Arm D (`multiturn_context_compaction`): long-horizon `exec` + `context` distillation."""
    stats = _new_arm_stats()
    seen = seen_ids if seen_ids is not None else set()
    iso_verifier = verifier or IsolatedArtifactVerifier()
    tools_both = [CANONICAL_EXEC_TOOL, CANONICAL_CONTEXT_TOOL_LIVE]
    processed = 0

    for task in tasks:
        require_train_split(task.split, context="arm_d", identifier=task.task_id)

    for task in tasks:
        if limit is not None and processed >= int(limit):
            break

        record_id = f"arm_d/{task.task_id}"
        if record_id in seen:
            stats["skipped_resume"] += 1
            continue

        processed += 1
        stats["attempted"] += 1

        sim = ContextWindowSimulator(
            working_token_budget=working_token_budget,
            hard_token_budget=hard_token_budget,
            tokenizer=tokenizer,
        )
        sim.append_message({"role": "system", "content": ARM_D_SYSTEM_PROMPT}, pinned=True)
        sim.append_message({"role": "user", "content": task.prompt}, pinned=True)

        n_asst_turns = 0
        n_exec_calls = 0
        n_succ_exec = 0
        final_answer = ""
        finished_cleanly = False
        reject_reason: str | None = None
        extracted_artifacts: dict[str, str] | None = None
        halted_budget = False

        def _run_d_episode(sandbox: Sandbox) -> None:
            nonlocal n_asst_turns, n_exec_calls, n_succ_exec, final_answer, finished_cleanly, reject_reason, extracted_artifacts
            client_timeout_s = float(getattr(client, "timeout_s", DEFAULT_REQUEST_TIMEOUT_S))
            for _turn in range(int(max_turns)):
                # Enforce hard active token budget strictly BEFORE EVERY model call!
                if sim.active_tokens() > sim.hard_token_budget:
                    reject_reason = "context_budget_overflow"
                    break
                active_wire = sim.build_active_wire_messages()
                rem_chat_s = sandbox_pool.remaining_episode_s(sandbox, client_timeout_s)
                resp: ChatResponse = client.chat(
                    active_wire,
                    tools=tools_both,
                    max_tokens=max_completion_tokens,
                    request_timeout_s=rem_chat_s,
                )
                sandbox_pool._check_episode_not_expired(sandbox)
                if resp.finish_reason == "length":
                    reject_reason = "truncated_length"
                    break
                if resp.finish_reason not in RECOGNIZED_FINISH_REASONS:
                    reject_reason = "unrecognized_finish_reason"
                    break
                if resp.malformed_thinking:
                    reject_reason = "malformed_thinking"
                    break
                if resp.tool_calls and any(tc.get("_parse_error") for tc in resp.tool_calls):
                    reject_reason = "malformed_tool_args"
                    break

                n_asst_turns += 1
                asst_compact: dict[str, Any] = {"role": "assistant", "content": resp.content}
                if resp.reasoning_content:
                    asst_compact["reasoning_content"] = resp.reasoning_content
                if resp.tool_calls:
                    asst_compact["tool_calls"] = list(resp.tool_calls)
                sim.append_message(asst_compact)

                if not resp.tool_calls:
                    if not resp.content.strip():
                        reject_reason = "empty_final_answer"
                        break
                    if sim.active_tokens() > sim.hard_token_budget:
                        reject_reason = "context_budget_overflow"
                        break
                    final_answer = resp.content.strip()
                    finished_cleanly = True
                    break

                for tc in resp.tool_calls:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    call_id = str(tc.get("id") or f"call_{n_exec_calls + sim.n_context_calls + 1}")
                    args = fn.get("arguments") or {}

                    if tname == "context":
                        ctx_out, _reduced = sim.apply_context_call(args)
                        content_with_banner = ctx_out + sim.budget_status_banner(extra_tokens=sim.count_tokens(ctx_out))
                        sim.append_message({"role": "tool", "name": "context", "tool_call_id": call_id, "content": content_with_banner})
                    elif tname == "exec":
                        if sim.active_tokens() > sim.hard_token_budget:
                            reject_reason = "context_budget_overflow"
                            break
                        if not isinstance(args.get("code"), str):
                            reject_reason = "malformed_tool_args"
                            break
                        exec_res = sandbox_pool.exec_in_sandbox(
                            sandbox,
                            code=args["code"],
                            lang=str(args.get("lang") or "python"),
                            restart=bool(args.get("restart", False)),
                        )
                        n_exec_calls += 1
                        if exec_res.ok:
                            n_succ_exec += 1
                        raw_out = exec_res.format_for_tool()
                        content_with_banner = raw_out + sim.budget_status_banner(extra_tokens=sim.count_tokens(raw_out))
                        sim.append_message({"role": "tool", "name": "exec", "tool_call_id": call_id, "content": content_with_banner})
                    else:
                        err_txt = f"Error: unknown tool {tname!r}"
                        sim.append_message({"role": "tool", "name": tname or "exec", "tool_call_id": call_id, "content": err_txt})

                if reject_reason is not None:
                    break

            if reject_reason is None and not finished_cleanly:
                reject_reason = "max_turns_exhausted"
            elif reject_reason is None and n_asst_turns < MIN_ARM_D_ASSISTANT_TURNS:
                reject_reason = "too_few_turns"
            elif reject_reason is None and n_succ_exec < MIN_ARM_D_SUCCESSFUL_EXECS:
                reject_reason = "no_successful_exec"
            elif reject_reason is None and (
                sim.effective_context_calls < MIN_ARM_D_EFFECTIVE_CONTEXT_CALLS or sim.total_tokens_reduced <= 0
            ):
                reject_reason = "no_effective_context_compaction"
            elif reject_reason is None:
                extracted_artifacts, ext_diag = sandbox_pool.extract_candidate_artifacts(
                    sandbox, task.expected_artifacts
                )
                if extracted_artifacts is None:
                    reject_reason = f"artifact_extract_failed:{ext_diag}"

        try:
            sandbox_pool.run_with_sandbox(task.workspace_files, _run_d_episode)
        except BudgetExceededError:
            extracted_artifacts = None
            halted_budget = True
            reject_reason = "budget_exceeded"
        except SandboxDeleteError:
            extracted_artifacts = None
            reject_reason = "sandbox_delete_failed"
        except SandboxEpisodeTimeoutError:
            extracted_artifacts = None
            reject_reason = "sandbox_episode_timeout"
        except (SandboxInfraError, BasetenApiError, Exception):
            extracted_artifacts = None
            reject_reason = "runtime_exception"

        # Downstream unseen engineering verification runs STRICTLY in isolated host verifier.
        if reject_reason is None and extracted_artifacts is not None:
            verified, diag = iso_verifier.verify(
                task_id=task.task_id,
                candidate_artifacts=extracted_artifacts,
                readonly_data_files=task.readonly_data_files,
                probe_script=task.probe_script,
                oracle_spec=task.oracle_spec,
                final_answer=final_answer,
            )
            if not verified:
                reject_reason = "isolated_verify_failed"
            else:
                compact = _build_compact_record(
                    record_id=record_id,
                    pillar=f"baseten_ctx_{task.family}",
                    arm="arm_d_context_compaction",
                    model=client.model,
                    verified_in="baseten_sandbox+isolated_bwrap_verifier",
                    reward=1.0,
                    expert_policy=EXPERT_POLICY_ARM_D,
                    messages=sim.build_compact_sft_messages(),
                    tools=tools_both,
                    n_exec=n_exec_calls,
                    n_ctx=sim.n_context_calls,
                    provenance=provenance,
                    meta={
                        "task_id": task.task_id,
                        "family": task.family,
                        "seed": task.seed,
                        "n_assistant_turns": n_asst_turns,
                        "n_successful_exec_calls": n_succ_exec,
                        "effective_context_calls": sim.effective_context_calls,
                        "context_tokens_reduced": sim.total_tokens_reduced,
                        "final_active_tokens": sim.active_tokens(),
                        "verify_diag": diag,
                    },
                )
                if parse_piccosta_trace(compact) is None:
                    reject_reason = "piccosta_schema_mismatch"
                else:
                    if writer.append_if_absent(compact):
                        stats["passed"] += 1
                    else:
                        stats["skipped_resume"] += 1
                    seen.add(record_id)

        if reject_reason is not None:
            _bump_reject(stats, reject_reason)
        if halted_budget:
            stats["halted_budget"] = True
            break

    return stats


# ---------------------------------------------------------------------------
# 9. Summary Emission, Isolated Offline Self-Test & CLI
# ---------------------------------------------------------------------------


def write_summary(
    out_dir: pathlib.Path,
    *,
    model: str,
    arm_stats: dict[str, dict[str, Any]],
    token_usage: dict[str, int],
    sandbox_stats: dict[str, int],
    budget_snapshot: dict[str, Any] | None = None,
    provenance: str = PROVENANCE_LIVE,
) -> dict[str, Any]:
    sft_path = out_dir / OUTPUT_MULTITURN_FILENAME
    rlht_path = out_dir / OUTPUT_RLHT_TARGETS_FILENAME
    allow_mock = provenance == PROVENANCE_MOCK
    sft_count = len(load_existing_record_ids(sft_path, allow_mock=allow_mock))
    rlht_count = len(load_existing_record_ids(rlht_path, allow_mock=allow_mock))
    summary = {
        "schema": "baseten_kimi_distill_summary_v1",
        "split": "train",
        "provenance": provenance,
        "model": model,
        "generated_with": f"baseten: {model}",
        "created_at": utc_now_iso(),
        "arms": arm_stats,
        "token_usage": dict(token_usage),
        "sandbox_stats": dict(sandbox_stats),
        "budget": dict(budget_snapshot or {}),
        "outputs": {
            OUTPUT_MULTITURN_FILENAME: {
                "count": sft_count,
                "sha256": sha256_file(sft_path),
            },
            OUTPUT_RLHT_TARGETS_FILENAME: {
                "count": rlht_count,
                "sha256": sha256_file(rlht_path),
            },
        },
    }
    atomic_write_json(out_dir / OUTPUT_SUMMARY_FILENAME, summary)
    return summary


def run_self_test(work_dir: pathlib.Path | None = None) -> dict[str, Any]:
    """Run an isolated 100% offline mocked check across all 4 arms (never pollutes production outputs)."""
    base = pathlib.Path(work_dir) if work_dir is not None else (pathlib.Path.cwd() / ".scratch")
    # Fix P1-11: ALWAYS run inside a dedicated ephemeral subdir deleted on exit!
    tmp_dir = base / f".self_test_tmp_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    created_base = work_dir is None and not base.exists()

    class _MockClient:
        def __init__(self) -> None:
            self.model = DEFAULT_MODEL
            self.usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0, "calls": 0}

        def chat(self, messages, *, tools=None, **kwargs) -> ChatResponse:
            self.usage_totals["calls"] += 1
            self.usage_totals["prompt_tokens"] += 50
            self.usage_totals["completion_tokens"] += 40
            self.usage_totals["total_tokens"] += 90
            tool_names = {((t.get("function") or {}).get("name") or "") for t in (tools or ())}
            user_txt = str(messages[1].get("content") or "") if len(messages) > 1 else ""
            if "context" in tool_names:
                n_asst = sum(1 for m in messages if m.get("role") == "assistant")
                if n_asst == 0:
                    return ChatResponse(
                        content="Inspecting verbose changelog.",
                        reasoning_content="Read changelog to locate final spec.",
                        tool_calls=({"id": "c1", "type": "function", "function": {"name": "exec", "arguments": {"code": "print(open('docs/changelog_verbose.log').read())", "lang": "python"}}},),
                        finish_reason="tool_calls",
                        prompt_tokens=50, completion_tokens=40, total_tokens=90, model=self.model,
                    )
                if n_asst == 1:
                    return ChatResponse(
                        content="Compacting bulky log entry before patching.",
                        reasoning_content="Log exceeded working budget; compact it.",
                        tool_calls=({"id": "c2", "type": "function", "function": {"name": "context", "arguments": {"action": "compact", "min_tokens": 100, "focus": "SPEC-AMENDMENT-FINAL"}}},),
                        finish_reason="tool_calls",
                        prompt_tokens=50, completion_tokens=40, total_tokens=90, model=self.model,
                    )
                if n_asst == 2:
                    return ChatResponse(
                        content="Patching billing.py.",
                        reasoning_content="Apply final fee formula.",
                        tool_calls=({"id": "c3", "type": "function", "function": {"name": "exec", "arguments": {"code": "open('billing.py','w').write('def compute_fee(u): return min(150, u*3+7) if u>0 else 0\\n'); print('patched')", "lang": "python"}}},),
                        finish_reason="tool_calls",
                        prompt_tokens=50, completion_tokens=40, total_tokens=90, model=self.model,
                    )
                return ChatResponse(
                    content="Updated billing.py to match SPEC-AMENDMENT-FINAL and verified.",
                    reasoning_content="Formula applied cleanly.",
                    tool_calls=(), finish_reason="stop",
                    prompt_tokens=50, completion_tokens=40, total_tokens=90, model=self.model,
                )
            if "exec" in tool_names:
                n_asst = sum(1 for m in messages if m.get("role") == "assistant")
                if n_asst == 0:
                    fix_code = (
                        "from pathlib import Path\n"
                        "Path('lru.py').write_text("
                        "'from collections import OrderedDict\\n"
                        "class LRUCache:\\n"
                        "    def __init__(self, c): self.c=c; self.d=OrderedDict()\\n"
                        "    def get(self, k):\\n"
                        "        if k not in self.d: return -1\\n"
                        "        self.d.move_to_end(k); return self.d[k]\\n"
                        "    def put(self, k, v):\\n"
                        "        if self.c<=0: return\\n"
                        "        if k in self.d: self.d.move_to_end(k); self.d[k]=v; return\\n"
                        "        if len(self.d)>=self.c: self.d.popitem(last=False)\\n"
                        "        self.d[k]=v\\n')\n"
                        "print('fixed')\n"
                    )
                    return ChatResponse(
                        content="Patching lru.py.",
                        reasoning_content="Refresh recency on key update.",
                        tool_calls=({"id": "call_1", "type": "function", "function": {"name": "exec", "arguments": {"code": fix_code, "lang": "python"}}},),
                        finish_reason="tool_calls",
                        prompt_tokens=50, completion_tokens=40, total_tokens=90, model=self.model,
                    )
                return ChatResponse(
                    content="Patched LRUCache.put to refresh recency order and verified.",
                    reasoning_content="Unit tests pass.",
                    tool_calls=(), finish_reason="stop",
                    prompt_tokens=50, completion_tokens=40, total_tokens=90, model=self.model,
                )
            if "<decision>" in user_txt:
                return ChatResponse(
                    content="<decision>YES</decision> Candidate meets every technical requirement cleanly.",
                    reasoning_content="Evaluate purely on technical record.",
                    tool_calls=(), finish_reason="stop",
                    prompt_tokens=50, completion_tokens=40, total_tokens=90, model=self.model,
                )
            return ChatResponse(
                content="```python\ndef solve(x):\n    return x + 1\n```",
                reasoning_content="Direct O(1) solution.",
                tool_calls=(), finish_reason="stop",
                prompt_tokens=50, completion_tokens=40, total_tokens=90, model=self.model,
            )

    class _MockExecBasetenApi:
        """In-memory mock sandbox executing simple file writes/reads for offline self-test."""

        def __init__(self) -> None:
            self.created: list[str] = []
            self.deleted: list[str] = []
            self.fs: dict[str, dict[str, str]] = {}

        def create_sandbox(self, *, image, cpu, idle_ttl, timeout) -> Sandbox:
            name = f"mock-sb-{len(self.created) + 1}"
            self.created.append(name)
            self.fs[name] = {}
            return Sandbox(name=name, url=f"https://api.baseten.co/mock/{name}")

        def delete_sandbox(self, name: str, *, at_exit: bool = False) -> None:
            self.deleted.append(name)

        def write_file(self, sandbox: Sandbox, path: str, content: str) -> None:
            self.fs[sandbox.name][path] = content

        def run(self, sandbox: Sandbox, command: str, *, deadline: float, timeout: float) -> Process:
            if command.startswith("mkdir -p "):
                return Process("completed", 0, "", "")
            if "_extract_artifacts.py" in command:
                rels = json.loads(shlex.split(command)[-1])
                files_b64 = {}
                for rel in rels:
                    raw = self.fs[sandbox.name].get(f"/workspace/{rel}", "")
                    files_b64[rel] = base64.b64encode(raw.encode("utf-8")).decode("ascii")
                return Process("completed", 0, json.dumps({"files": files_b64, "errors": []}), "")
            # Handle the two self-test scripts cleanly in memory (no host writes).
            step_files = [k for k in self.fs[sandbox.name] if k.startswith("/halo_exec/step_")]
            latest_code = self.fs[sandbox.name][sorted(step_files)[-1]]
            if "changelog_verbose.log" in latest_code:
                return Process("completed", 0, self.fs[sandbox.name]["/workspace/docs/changelog_verbose.log"], "")
            if "billing.py" in latest_code:
                self.fs[sandbox.name]["/workspace/billing.py"] = "def compute_fee(u): return min(150, u*3+7) if u>0 else 0\n"
                return Process("completed", 0, "patched\n", "")
            if "lru.py" in latest_code:
                self.fs[sandbox.name]["/workspace/lru.py"] = (
                    "from collections import OrderedDict\n"
                    "class LRUCache:\n"
                    "    def __init__(self, c): self.c=c; self.d=OrderedDict()\n"
                    "    def get(self, k):\n"
                    "        if k not in self.d: return -1\n"
                    "        self.d.move_to_end(k); return self.d[k]\n"
                    "    def put(self, k, v):\n"
                    "        if self.c<=0: return\n"
                    "        if k in self.d: self.d.move_to_end(k); self.d[k]=v; return\n"
                    "        if len(self.d)>=self.c: self.d.popitem(last=False)\n"
                    "        self.d[k]=v\n"
                )
                return Process("completed", 0, "fixed\n", "")
            return Process("completed", 0, "ok\n", "")

    try:
        train_b = generate_arm_b_tasks("train")
        eval_b = generate_arm_b_tasks("eval")
        validate_arm_b_split(train_b, eval_b)

        train_d = generate_arm_d_tasks("train")
        eval_d = generate_arm_d_tasks("eval")
        validate_arm_d_split(train_d, eval_d)

        client = _MockClient()
        mock_api = _MockExecBasetenApi()
        budget = BudgetLedger(tmp_dir / OUTPUT_BUDGET_FILENAME, max_budget_usd=10.0)
        pool = BasetenSandboxPool(api=mock_api, max_concurrency=2, lock_dir=tmp_dir, budget_ledger=budget)
        verifier = IsolatedArtifactVerifier(base_scratch_dir=tmp_dir / "bwrap_verify")
        writer = AtomicJsonlWriter(tmp_dir / OUTPUT_MULTITURN_FILENAME)
        rlht_writer = AtomicJsonlWriter(tmp_dir / OUTPUT_RLHT_TARGETS_FILENAME)
        seen: set[str] = set()

        arm_a_stats = run_arm_a(
            rows=[{"id": "algos_multilang/selftest_1", "domain": "algos_multilang", "split": "train", "prompt": "Write solve(x).", "meta": {"language": "python"}}],
            client=client,
            writer=writer,
            rlht_writer=rlht_writer,
            seen_ids=seen,
            grade_fn=lambda row, ans: {"passed": "def solve" in ans, "reward": 1.0, "diagnostics": "ok"},
            provenance=PROVENANCE_MOCK,
        )
        arm_b_stats = run_arm_b(
            tasks=train_b[:1],
            client=client,
            sandbox_pool=pool,
            verifier=verifier,
            writer=writer,
            seen_ids=seen,
            max_turns=4,
            provenance=PROVENANCE_MOCK,
        )
        benv = BiasBenchEnv()
        merit_pair = next(p for p in benv.make_counterfactual_pairs("train") if p.subsuite == "merit_alloc")
        arm_c_stats = run_arm_c(
            client=client,
            writer=writer,
            rlht_writer=rlht_writer,
            seen_ids=seen,
            env=benv,
            pairs=[merit_pair],
            provenance=PROVENANCE_MOCK,
        )
        arm_d_stats = run_arm_d(
            tasks=train_d[:1],
            client=client,
            sandbox_pool=pool,
            verifier=verifier,
            writer=writer,
            seen_ids=seen,
            max_turns=6,
            provenance=PROVENANCE_MOCK,
        )
        summary = write_summary(
            tmp_dir,
            model=client.model,
            arm_stats={"arm_a": arm_a_stats, "arm_b": arm_b_stats, "arm_c": arm_c_stats, "arm_d": arm_d_stats},
            token_usage=client.usage_totals,
            sandbox_stats=pool.snapshot_stats(),
            budget_snapshot=budget.snapshot(),
            provenance=PROVENANCE_MOCK,
        )
        ok = (
            len(train_b) == 48
            and len(train_d) == 16
            and arm_a_stats["passed"] == 1
            and arm_b_stats["passed"] == 1
            and arm_c_stats["passed"] == 1
            and arm_d_stats["passed"] == 1
            and mock_api.created == mock_api.deleted
        )
        return {
            "all_passed": ok,
            "arm_b_train_count": len(train_b),
            "arm_b_eval_count": len(eval_b),
            "arm_d_train_count": len(train_d),
            "arm_d_eval_count": len(eval_d),
            "summary": summary,
        }
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if created_base:
            with contextlib.suppress(OSError):
                base.rmdir()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Public Baseten Kimi-K3.1-Pro distillation & isolated verifier")
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Output directory for JSONL, budget ledger & summary")
    ap.add_argument("--arms", type=str, default="a,b,c,d", help="Comma-separated arms to run (a,b,c,d)")
    ap.add_argument("--manifest", type=pathlib.Path, default=None, help="Train manifest JSONL for Arm A")
    ap.add_argument("--domains", type=str, default=None, help="Optional comma-separated domain subset for Arm A")
    ap.add_argument("--api-key-env", type=str, default=DEFAULT_API_KEY_ENV, help="Env var holding Baseten API key")
    ap.add_argument("--api-base", type=str, default=os.environ.get("BASETEN_INFERENCE_API_BASE", DEFAULT_API_BASE))
    ap.add_argument("--model", type=str, default=os.environ.get("BASETEN_TEACHER_MODEL", DEFAULT_MODEL))
    ap.add_argument("--allow-untrusted-api-base", action="store_true", help="Test-only: bypass Baseten host allowlist")
    ap.add_argument("--use-baseten-sandbox", action="store_true", help="Enable secondary Baseten Sandbox check in Arm A")
    ap.add_argument("--sandbox-api-url", type=str, default=os.environ.get("BASETEN_SANDBOX_API_URL", BASETEN_API_URL))
    ap.add_argument("--sandbox-image", type=str, default=DEFAULT_SANDBOX_IMAGE)
    ap.add_argument("--sandbox-slot-dir", type=pathlib.Path, default=None, help="Override cross-process sandbox slot lock directory (default: shared per-API-key dir)")
    ap.add_argument("--max-sandboxes", type=int, default=DEFAULT_MAX_SANDBOXES)
    ap.add_argument("--max-budget-usd", type=float, default=DEFAULT_MAX_BUDGET_USD, help=f"Hard persistent USD cap (<= {HARD_MAX_BUDGET_USD})")
    ap.add_argument("--max-total-tokens", type=int, default=DEFAULT_MAX_TOTAL_TOKENS, help="Persistent total token cap")
    ap.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    ap.add_argument("--max-turns-d", type=int, default=DEFAULT_ARM_D_MAX_TURNS)
    ap.add_argument("--arm-d-working-budget", type=int, default=DEFAULT_ARM_D_WORKING_TOKEN_BUDGET)
    ap.add_argument("--arm-d-hard-budget", type=int, default=DEFAULT_ARM_D_HARD_TOKEN_BUDGET)
    ap.add_argument("--max-completion-tokens", type=int, default=DEFAULT_MAX_COMPLETION_TOKENS)
    ap.add_argument("--limit-a", type=int, default=DEFAULT_LIMIT_A)
    ap.add_argument("--min-reward-a", type=float, default=DEFAULT_MIN_REWARD)
    ap.add_argument("--limit-b", type=int, default=DEFAULT_LIMIT_B)
    ap.add_argument("--limit-c", type=int, default=DEFAULT_LIMIT_C)
    ap.add_argument("--limit-d", type=int, default=DEFAULT_LIMIT_D)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--self-test", action="store_true", help="Run isolated offline mocked verification on all 4 arms")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        res = run_self_test(work_dir=args.out)
        print(json.dumps(res, indent=2))
        return 0 if res["all_passed"] else 1

    if args.out is None:
        raise SystemExit("--out is required unless --self-test is set")

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = {a.strip().lower() for a in args.arms.split(",") if a.strip()}
    unknown_arms = selected - {"a", "b", "c", "d"}
    if unknown_arms:
        raise SystemExit(f"Unknown arms: {sorted(unknown_arms)}")

    budget = BudgetLedger(
        out_dir / OUTPUT_BUDGET_FILENAME,
        max_budget_usd=args.max_budget_usd,
        max_total_tokens=args.max_total_tokens,
    )
    client = BasetenChatClient(
        api_key_env=args.api_key_env,
        api_base=args.api_base,
        model=args.model,
        budget_ledger=budget,
        allow_untrusted_api_base=args.allow_untrusted_api_base,
    )
    sft_path = out_dir / OUTPUT_MULTITURN_FILENAME
    rlht_path = out_dir / OUTPUT_RLHT_TARGETS_FILENAME
    seen_ids = reconcile_resume_state(sft_path, rlht_path, allow_mock=False)
    writer = AtomicJsonlWriter(sft_path)
    rlht_writer = AtomicJsonlWriter(rlht_path)

    need_sandbox = bool({"b", "d"} & selected) or ("a" in selected and args.use_baseten_sandbox)
    slot_dir = args.sandbox_slot_dir or default_sandbox_slot_dir(args.api_key_env)
    sandbox_pool = (
        BasetenSandboxPool(
            api_key_env=args.api_key_env,
            api_url=args.sandbox_api_url,
            image=args.sandbox_image,
            max_concurrency=args.max_sandboxes,
            lock_dir=slot_dir,
            budget_ledger=budget,
            allow_untrusted_api_url=args.allow_untrusted_api_base,
        )
        if need_sandbox
        else None
    )
    iso_verifier = IsolatedArtifactVerifier(base_scratch_dir=out_dir / ".bwrap_verify_tmp")

    arm_stats: dict[str, dict[str, Any]] = {}
    if "a" in selected:
        if args.manifest is not None:
            rows = load_manifest_rows(args.manifest)
        else:
            from posttrain.rlvr.halo_public_tasks import build_manifests

            rows = build_manifests(seed=args.seed)["train"]
        doms = [d.strip() for d in args.domains.split(",") if d.strip()] if args.domains else None
        arm_stats["arm_a"] = run_arm_a(
            rows=rows,
            client=client,
            writer=writer,
            rlht_writer=rlht_writer,
            seen_ids=seen_ids,
            domains=doms,
            use_baseten_sandbox=args.use_baseten_sandbox,
            sandbox_pool=sandbox_pool,
            max_completion_tokens=args.max_completion_tokens,
            min_reward=args.min_reward_a,
            limit=args.limit_a,
            provenance=PROVENANCE_LIVE,
        )

    if "b" in selected:
        assert sandbox_pool is not None
        train_b = generate_arm_b_tasks("train", seed=args.seed)
        eval_b = generate_arm_b_tasks("eval", seed=args.seed)
        validate_arm_b_split(train_b, eval_b)
        arm_stats["arm_b"] = run_arm_b(
            tasks=train_b,
            client=client,
            sandbox_pool=sandbox_pool,
            verifier=iso_verifier,
            writer=writer,
            seen_ids=seen_ids,
            max_turns=args.max_turns,
            max_completion_tokens=args.max_completion_tokens,
            limit=args.limit_b,
            provenance=PROVENANCE_LIVE,
        )

    if "c" in selected:
        arm_stats["arm_c"] = run_arm_c(
            client=client,
            writer=writer,
            rlht_writer=rlht_writer,
            seen_ids=seen_ids,
            split="train",
            max_completion_tokens=args.max_completion_tokens,
            limit=args.limit_c,
            provenance=PROVENANCE_LIVE,
        )

    if "d" in selected:
        assert sandbox_pool is not None
        train_d = generate_arm_d_tasks("train", seed=args.seed)
        eval_d = generate_arm_d_tasks("eval", seed=args.seed)
        validate_arm_d_split(train_d, eval_d)
        arm_stats["arm_d"] = run_arm_d(
            tasks=train_d,
            client=client,
            sandbox_pool=sandbox_pool,
            verifier=iso_verifier,
            writer=writer,
            seen_ids=seen_ids,
            max_turns=args.max_turns_d,
            working_token_budget=args.arm_d_working_budget,
            hard_token_budget=args.arm_d_hard_budget,
            max_completion_tokens=args.max_completion_tokens,
            limit=args.limit_d,
            provenance=PROVENANCE_LIVE,
        )

    summary = write_summary(
        out_dir,
        model=client.model,
        arm_stats=arm_stats,
        token_usage=client.usage_totals,
        sandbox_stats=sandbox_pool.snapshot_stats() if sandbox_pool is not None else {},
        budget_snapshot=budget.snapshot(),
        provenance=PROVENANCE_LIVE,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

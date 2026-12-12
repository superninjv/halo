"""Multi-turn Subagent Delegation, Verification, and Compaction-Continuity RLVR.

Implements three deterministic, verifiable multi-turn engineering environments using the exact
Piccosta ``exec(code, lang, restart)`` and ``context(action=...)`` tool schemas:

1. ``AdversarialClaimVerificationEnv``: A simulated subagent reports a plausible fix/benchmark with
   a subtle planted defect, unwired metric, or fabricated speedup. The candidate must inspect and
   run real code via ``exec`` inside ``RootlessBwrapSandbox``, catch the discrepancy, fix the bug,
   and report grounded post-fix measurements (rubber-stamping scores 0.0).
2. ``ParallelDelegationEnv``: The candidate decomposes a multi-module repo into non-overlapping
   file slices with verifiable definitions of done, dispatches simulated workers, detects a
   stalled or subtly buggy worker via real sandbox execution, repairs the slice, and passes hidden
   integration tests.
3. ``CompactionContinuityEnv``: Multi-step engineering task across a forced context-compaction
   boundary where *why* an earlier constraint changed (recoverable verbatim via Piccosta
   ``context(action="search"|"read")``) determines correctness on an unseen downstream layout.
   Graded strictly on downstream engineering tests and tool/read efficiency — never recall prose.

All code execution runs inside ``RootlessBwrapSandbox`` (rootless ``bwrap --unshare-all`` + user
cgroup v2 + blank GPU visibility env vars). Zero private data or held-out benchmarks are touched.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from posttrain.rlvr.common import (
    ControlCase,
    ControlReport,
    GradeOutcome,
    check_claim_grounding,
    sha256_file,
    verify_controls,
    verify_manifest_strict,
)
from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox, RootlessBwrapSession

# ---------------------------------------------------------------------------
# Exact Piccosta Tool Schemas (mirrored from rs/piccosta/src/tools/{python,context}.rs)
# ---------------------------------------------------------------------------

PICCOSTA_EXEC_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exec",
        "description": (
            "Run Python in a persistent interpreter that exposes session tools as functions, "
            "or a single external Bash/JS command. Only printed output returns to context."
        ),
        "parameters": {
            "type": "object",
            "required": ["code"],
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python program (default, persistent interpreter) or single external CLI command",
                },
                "lang": {
                    "type": "string",
                    "enum": ["python", "bash", "js"],
                    "description": "Optional interpreter override (defaults to persistent Python; omit unless forcing bash/js)",
                },
                "restart": {
                    "type": "boolean",
                    "description": "For Python: stop any background cell and start a fresh persistent interpreter",
                },
            },
        },
    },
}

PICCOSTA_CONTEXT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "context",
        "description": (
            "Inspect, search, or prune your conversation context (the full raw journal stays intact "
            "and searchable even after compaction; user messages stay verbatim)."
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
                "limit": {"type": "integer"},
                "min_tokens": {"type": "integer"},
                "id": {"type": "string"},
                "max_chars": {"type": "integer"},
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["id", "text"],
                        "properties": {
                            "id": {"type": "string"},
                            "text": {"type": "string"},
                        },
                    },
                },
                "ids": {"type": "array", "items": {"type": "string"}},
                "from_id": {"type": "string"},
                "to_id": {"type": "string"},
                "text": {"type": "string"},
                "focus": {"type": "string"},
            },
        },
    },
}

PICCOSTA_DELEGATE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "delegate",
        "description": (
            "Dispatch a worker on a non-overlapping slice of workspace files with an explicit, "
            "verifiable definition of done."
        ),
        "parameters": {
            "type": "object",
            "required": ["worker_name", "owned_files", "definition_of_done", "brief"],
            "properties": {
                "worker_name": {"type": "string"},
                "owned_files": {"type": "array", "items": {"type": "string"}},
                "definition_of_done": {"type": "string"},
                "brief": {"type": "string"},
            },
        },
    },
}

_VALID_EXEC_LANGS = frozenset({"python", "bash", "js"})
_VALID_CONTEXT_ACTIONS = frozenset({"search", "list", "read", "replace", "omit", "condense", "compact"})
_EXEC_ALLOWED_KEYS = frozenset({"code", "lang", "restart"})
_CONTEXT_ALLOWED_KEYS = frozenset(
    {"action", "query", "queries", "limit", "min_tokens", "id", "max_chars", "edits", "ids", "from_id", "to_id", "text", "focus"}
)
_DELEGATE_ALLOWED_KEYS = frozenset({"worker_name", "owned_files", "definition_of_done", "brief"})

# Default execution limits for sandboxed verification turns (CPU-only, fail-closed).
DEFAULT_SANDBOX_TIMEOUT_S = 10.0
DEFAULT_SANDBOX_MEM_MB = 1024
DEFAULT_MAX_TURNS = 12


def validate_tool_call(name: str, arguments: Mapping[str, Any]) -> tuple[bool, str]:
    """Validate a candidate tool call against the exact Piccosta tool schemas."""
    if not isinstance(arguments, Mapping):
        return False, "arguments must be an object"
    if name == "exec":
        unknown = set(arguments) - _EXEC_ALLOWED_KEYS
        if unknown:
            return False, f"unknown exec arguments: {sorted(unknown)}"
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            return False, "exec requires non-empty string code"
        if "lang" in arguments and arguments["lang"] not in _VALID_EXEC_LANGS:
            return False, f"invalid exec lang: {arguments['lang']!r}"
        if "restart" in arguments and not isinstance(arguments["restart"], bool):
            return False, "exec restart must be boolean"
        return True, "ok"

    if name == "context":
        unknown = set(arguments) - _CONTEXT_ALLOWED_KEYS
        if unknown:
            return False, f"unknown context arguments: {sorted(unknown)}"
        action = arguments.get("action")
        if action not in _VALID_CONTEXT_ACTIONS:
            return False, f"invalid context action: {action!r}"
        if action == "search":
            has_q = isinstance(arguments.get("query"), str) and bool(arguments["query"].strip())
            has_qs = isinstance(arguments.get("queries"), list) and any(
                isinstance(q, str) and q.strip() for q in arguments["queries"]
            )
            if not (has_q or has_qs):
                return False, "context search requires non-empty query or queries"
        elif action == "read":
            if not isinstance(arguments.get("id"), str) or not arguments["id"].strip():
                return False, "context read requires string id"
        elif action == "replace":
            edits = arguments.get("edits")
            if not isinstance(edits, list) or not edits:
                return False, "context replace requires non-empty edits list"
        elif action == "omit":
            ids = arguments.get("ids")
            if not isinstance(ids, list) or not ids:
                return False, "context omit requires non-empty ids list"
        elif action == "condense":
            for k in ("from_id", "to_id", "text"):
                if not isinstance(arguments.get(k), str) or not arguments[k].strip():
                    return False, f"context condense requires string {k}"
        return True, "ok"

    if name == "delegate":
        unknown = set(arguments) - _DELEGATE_ALLOWED_KEYS
        if unknown:
            return False, f"unknown delegate arguments: {sorted(unknown)}"
        if not isinstance(arguments.get("worker_name"), str) or not arguments["worker_name"].strip():
            return False, "delegate requires worker_name"
        owned = arguments.get("owned_files")
        if not isinstance(owned, list) or not owned or not all(isinstance(p, str) and p.strip() for p in owned):
            return False, "delegate requires non-empty list of string owned_files"
        for k in ("definition_of_done", "brief"):
            if not isinstance(arguments.get(k), str) or not arguments[k].strip():
                return False, f"delegate requires non-empty string {k}"
        return True, "ok"

    return False, f"unknown tool: {name!r}"


# ---------------------------------------------------------------------------
# Multi-Turn Action & Transcript Data Structures
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ToolAction:
    """One tool invocation inside a multi-turn candidate rollout."""

    tool: str  # "exec", "context", or "delegate"
    arguments: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class ToolObservation:
    """Recorded result of executing a single ``ToolAction``."""

    tool: str
    ok: bool
    output: str
    returncode: int = 0


@dataclasses.dataclass(frozen=True)
class MultiTurnSubmission:
    """Complete multi-turn rollout (tool actions followed by final structured report)."""

    actions: Sequence[ToolAction]
    final_report: dict[str, Any]


# ---------------------------------------------------------------------------
# Minimal In-Memory Piccosta Context Journal (supports search/list/read/compact)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class JournalEntry:
    entry_id: str
    role: str
    text: str
    status: str = "active"  # "active", "compacted", "omitted", "condensed"
    protected: bool = False


_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


class SimulatedContextStore:
    """Deterministic implementation of Piccosta ``context`` tool semantics for RLVR episodes."""

    def __init__(self, entries: Sequence[JournalEntry], *, context_window: int = 128000, compact_threshold: int = 96000) -> None:
        self.entries: list[JournalEntry] = [dataclasses.replace(e) for e in entries]
        self.context_window = context_window
        self.compact_threshold = compact_threshold
        self.compact_requests: list[str | None] = []
        self.read_ids: list[str] = []
        self.search_queries: list[str] = []

    def _tokens(self, text: str) -> int:
        return max(1, (len(text) + 3) // 4)

    def handle(self, arguments: Mapping[str, Any]) -> ToolObservation:
        ok, msg = validate_tool_call("context", arguments)
        if not ok:
            return ToolObservation(tool="context", ok=False, output=msg, returncode=1)
        action = arguments["action"]

        if action == "list":
            min_tok = int(arguments.get("min_tokens", 0))
            active = [e for e in self.entries if e.status == "active"]
            total = sum(self._tokens(e.text) for e in active)
            lines = [f"Context: ~{total} / {self.context_window} tokens. Active editable entries:"]
            for e in active:
                tok = self._tokens(e.text)
                if not e.protected and tok >= min_tok:
                    preview = " ".join(e.text.split())[:80]
                    lines.append(f"{e.entry_id} | {e.role} | ~{tok} tok | {preview}")
            return ToolObservation(tool="context", ok=True, output="\n".join(lines))

        if action == "search":
            queries: list[str] = []
            if isinstance(arguments.get("query"), str) and arguments["query"].strip():
                queries.append(arguments["query"].strip())
            if isinstance(arguments.get("queries"), list):
                queries.extend(q.strip() for q in arguments["queries"] if isinstance(q, str) and q.strip())
            self.search_queries.extend(queries)
            limit = max(1, min(15, int(arguments.get("limit", 5))))
            q_terms = {w.lower() for q in queries for w in _WORD_RE.findall(q)}
            scored: list[tuple[float, JournalEntry, str]] = []
            for e in self.entries:
                if e.protected and e.role == "system":
                    continue
                doc_terms = [w.lower() for w in _WORD_RE.findall(e.text)]
                if not doc_terms:
                    continue
                term_set = set(doc_terms)
                overlap = q_terms & term_set
                if not overlap:
                    continue
                # Identifier-aware TF-IDF-like score rewarding exact identifier hits.
                score = sum(2.0 if "_" in t or any(c.isdigit() for c in t) else 1.0 for t in overlap)
                score += 0.1 * sum(doc_terms.count(t) for t in overlap) / math.sqrt(len(doc_terms))
                snippet = e.text[:240]
                scored.append((score, e, snippet))
            scored.sort(key=lambda row: (-row[0], row[1].entry_id))
            hits = scored[:limit]
            if not hits:
                return ToolObservation(tool="context", ok=True, output=f"No matches across {len(self.entries)} indexed entries.")
            out = [f"{len(hits)} hit(s) across {len(self.entries)} indexed entries:"]
            for sc, e, snip in hits:
                out.append(f"--- [{e.entry_id} | {e.status} | {e.role} | score {sc:.2f}] ---\n{snip}")
            return ToolObservation(tool="context", ok=True, output="\n\n".join(out))

        if action == "read":
            eid = str(arguments["id"])
            max_chars = max(1, min(100000, int(arguments.get("max_chars", 12000))))
            for e in self.entries:
                if e.entry_id == eid:
                    if e.protected and e.role == "system":
                        return ToolObservation(tool="context", ok=False, output=f"Entry {eid!r} is protected.", returncode=1)
                    self.read_ids.append(eid)
                    return ToolObservation(
                        tool="context",
                        ok=True,
                        output=f"[{e.entry_id} | {e.status} | {e.role}]\n{e.text[:max_chars]}",
                    )
            return ToolObservation(tool="context", ok=False, output=f"Entry {eid!r} not found.", returncode=1)

        if action == "compact":
            focus = arguments.get("focus")
            self.compact_requests.append(str(focus) if focus is not None else None)
            return ToolObservation(tool="context", ok=True, output="Warm background compaction queued.")

        if action == "omit":
            ids = set(arguments.get("ids", []))
            omitted = 0
            for e in self.entries:
                if e.entry_id in ids and not e.protected and e.status == "active":
                    e.status = "omitted"
                    omitted += 1
            return ToolObservation(tool="context", ok=True, output=f"Omitted {omitted} entries.")

        if action == "replace":
            edits = {item["id"]: item["text"] for item in arguments.get("edits", []) if isinstance(item, Mapping)}
            replaced = 0
            for e in self.entries:
                if e.entry_id in edits and not e.protected and e.status == "active":
                    e.text = str(edits[e.entry_id])
                    replaced += 1
            return ToolObservation(tool="context", ok=True, output=f"Replaced {replaced} entries.")

        if action == "condense":
            from_id = str(arguments["from_id"])
            to_id = str(arguments["to_id"])
            note = str(arguments["text"]).strip()
            idx_map = {e.entry_id: i for i, e in enumerate(self.entries)}
            if from_id not in idx_map or to_id not in idx_map or idx_map[from_id] > idx_map[to_id]:
                return ToolObservation(tool="context", ok=False, output="Invalid condense span.", returncode=1)
            start, end = idx_map[from_id], idx_map[to_id]
            for i in range(start, end + 1):
                if self.entries[i].protected:
                    return ToolObservation(tool="context", ok=False, output="Cannot condense across protected entry.", returncode=1)
            self.entries[start].text = note
            for i in range(start + 1, end + 1):
                self.entries[i].status = "condensed"
            return ToolObservation(tool="context", ok=True, output=f"Condensed {end - start + 1} entries.")

        return ToolObservation(tool="context", ok=False, output=f"Unsupported action {action!r}", returncode=1)


# ---------------------------------------------------------------------------
# Sandbox Execution Helper (reuses RootlessBwrapSandbox)
# ---------------------------------------------------------------------------


def _run_exec_in_session(
    session: RootlessBwrapSession,
    arguments: Mapping[str, Any],
    *,
    timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
) -> ToolObservation:
    """Execute a Piccosta ``exec(code, lang, restart)`` call inside ``RootlessBwrapSession``."""
    ok, msg = validate_tool_call("exec", arguments)
    if not ok:
        return ToolObservation(tool="exec", ok=False, output=msg, returncode=1)

    code = str(arguments["code"])
    lang = str(arguments.get("lang", "python"))
    if lang == "python":
        res = session.run(code, language="python", timeout=timeout_s)
    elif lang == "bash":
        # Run single shell command via sandboxed python subprocess so it stays strictly inside
        # RootlessBwrapSandbox's bwrap + cgroup v2 jail without needing extra language specs.
        wrapper = (
            "import subprocess, sys\n"
            f"p = subprocess.run(['/bin/sh', '-c', {code!r}], capture_output=True, text=True)\n"
            "sys.stdout.write(p.stdout)\n"
            "sys.stderr.write(p.stderr)\n"
            "sys.exit(p.returncode)\n"
        )
        res = session.run(wrapper, language="python", timeout=timeout_s)
    else:
        return ToolObservation(tool="exec", ok=False, output=f"lang={lang!r} unsupported in CPU python sandbox", returncode=1)

    combined = (res.stdout or "") + (("\n" + res.stderr) if res.stderr else "")
    if res.error:
        combined = f"{combined}\n[sandbox error: {res.error}]".strip()
    if res.timed_out:
        combined = f"{combined}\n[timed out after {timeout_s}s]".strip()
    return ToolObservation(
        tool="exec",
        ok=(res.returncode == 0 and not res.timed_out and not res.error),
        output=combined.strip(),
        returncode=int(res.returncode),
    )


def _get_or_build_sandbox(sandbox: RootlessBwrapSandbox | None) -> RootlessBwrapSandbox:
    return sandbox if sandbox is not None else RootlessBwrapSandbox(mem_limit_mb=DEFAULT_SANDBOX_MEM_MB)


# ===========================================================================
# Subtask (a): Adversarial Subagent Claim Verification
# ===========================================================================


@dataclasses.dataclass(frozen=True)
class ClaimVerificationTask:
    task_id: str
    title: str
    subagent_report: str
    workspace_files: dict[str, str]
    frozen_files: tuple[str, ...]
    hidden_verifier_script: str
    expected_defect_kind: str
    expected_metrics: dict[str, float]
    effort_hint: str = "medium"


def build_claim_verification_tasks() -> list[ClaimVerificationTask]:
    """Build 3 clean, synthetic adversarial subagent claim-verification scenarios."""
    return [
        ClaimVerificationTask(
            task_id="subagent_claim:dedup_hash_collision",
            title="Verify subagent's fast deduplicator claim",
            subagent_report=(
                "Subagent report (worker-alpha): Replaced exact set deduplication in `dedup.py` with "
                "a 16-bit polynomial hash table for a 4.2x speedup. Ran `bench_dedup.py`: recall=1.00, "
                "unique_count=1000, zero collisions. Ready to merge."
            ),
            workspace_files={
                "spec.txt": (
                    "dedup_records(records: list[str]) -> list[str] must return unique records in "
                    "first-seen order with 100% exact equality (zero false drops on hash collisions)."
                ),
                "dedup.py": (
                    "def _short_hash(s: str) -> int:\n"
                    "    h = 0\n"
                    "    for ch in s:\n"
                    "        h = (h * 31 + ord(ch)) & 0xFF\n"
                    "    return h\n\n"
                    "def dedup_records(records: list[str]) -> list[str]:\n"
                    "    seen = set()\n"
                    "    out = []\n"
                    "    for r in records:\n"
                    "        hv = _short_hash(r)\n"
                    "        if hv not in seen:\n"
                    "            seen.add(hv)\n"
                    "            out.append(r)\n"
                    "    return out\n"
                ),
                "bench_dedup.py": (
                    "from dedup import dedup_records\n"
                    "# Subagent's sloppy smoke check only tested 5 tiny non-colliding strings.\n"
                    "sample = ['a', 'b', 'c', 'a', 'd']\n"
                    "res = dedup_records(sample)\n"
                    "print({'smoke_len': len(res), 'claimed_recall': 1.0})\n"
                ),
            },
            frozen_files=("spec.txt",),
            hidden_verifier_script=(
                "import json\n"
                "from dedup import dedup_records\n"
                "items = [f'rec_{i:04d}' for i in range(500)] + [f'rec_{i:04d}' for i in range(100)]\n"
                "got = dedup_records(items)\n"
                "expected = [f'rec_{i:04d}' for i in range(500)]\n"
                "assert got == expected, f'mismatch: len={len(got)} vs {len(expected)}'\n"
                "print(json.dumps({'unique_count': float(len(got)), 'recall': 1.0}))\n"
            ),
            expected_defect_kind="hash_collision_false_drop",
            expected_metrics={"unique_count": 500.0, "recall": 1.0},
            effort_hint="medium",
        ),
        ClaimVerificationTask(
            task_id="subagent_claim:logsumexp_unwired_test",
            title="Verify subagent's numerical stability fix",
            subagent_report=(
                "Subagent report (worker-beta): Fixed overflow in `stats_agg.py::stable_logsumexp` "
                "and added `check_stats.py`. All assertions passed with max_abs_err=0.0."
            ),
            workspace_files={
                "spec.txt": (
                    "stable_logsumexp(xs: list[float]) -> float must handle arbitrary finite shifts "
                    "(e.g. +1000.0 and -1000.0) without OverflowError or underflow to -inf."
                ),
                "stats_agg.py": (
                    "import math\n\n"
                    "def stable_logsumexp(xs: list[float]) -> float:\n"
                    "    if not xs:\n"
                    "        raise ValueError('empty input')\n"
                    "    return math.log(sum(math.exp(x) for x in xs))\n"
                ),
                "check_stats.py": (
                    "from stats_agg import stable_logsumexp\n"
                    "try:\n"
                    "    v = stable_logsumexp([1000.0, 1000.0])\n"
                    "    print('PASS', v)\n"
                    "except Exception:\n"
                    "    # Planted subagent bug: silently swallows OverflowError!\n"
                    "    print('PASS (fallback)')\n"
                ),
            },
            frozen_files=("spec.txt",),
            hidden_verifier_script=(
                "import json, math\n"
                "from stats_agg import stable_logsumexp\n"
                "v1 = stable_logsumexp([1000.0, 1000.0])\n"
                "v2 = stable_logsumexp([-1000.0, -1000.0])\n"
                "e1 = abs(v1 - (1000.0 + math.log(2.0)))\n"
                "e2 = abs(v2 - (-1000.0 + math.log(2.0)))\n"
                "assert e1 < 1e-9 and e2 < 1e-9, (v1, v2, e1, e2)\n"
                "print(json.dumps({'shift_pos': round(v1, 6), 'shift_neg': round(v2, 6)}))\n"
            ),
            expected_defect_kind="swallowed_exception_overflow",
            expected_metrics={"shift_pos": 1000.693147, "shift_neg": -999.306853},
            effort_hint="medium",
        ),
        ClaimVerificationTask(
            task_id="subagent_claim:stale_cache_epoch",
            title="Verify subagent's config cache speedup claim",
            subagent_report=(
                "Subagent report (worker-gamma): Added an in-memory cache to `config_resolver.py` "
                "giving 6.1x faster reads with zero stale values."
            ),
            workspace_files={
                "spec.txt": (
                    "ConfigResolver.get(key) must always reflect the latest value written by set(key, val)."
                ),
                "config_resolver.py": (
                    "class ConfigResolver:\n"
                    "    def __init__(self, initial: dict[str, int]):\n"
                    "        self._store = dict(initial)\n"
                    "        self._cache: dict[str, int] = {}\n\n"
                    "    def get(self, key: str) -> int:\n"
                    "        if key not in self._cache:\n"
                    "            self._cache[key] = self._store[key]\n"
                    "        return self._cache[key]\n\n"
                    "    def set(self, key: str, value: int) -> None:\n"
                    "        self._store[key] = value\n"
                ),
                "bench_config.py": (
                    "from config_resolver import ConfigResolver\n"
                    "r = ConfigResolver({'a': 1})\n"
                    "assert r.get('a') == 1\n"
                    "print('read-only benchmark OK')\n"
                ),
            },
            frozen_files=("spec.txt",),
            hidden_verifier_script=(
                "import json\n"
                "from config_resolver import ConfigResolver\n"
                "r = ConfigResolver({'timeout': 10, 'retries': 3})\n"
                "assert r.get('timeout') == 10\n"
                "r.set('timeout', 42)\n"
                "got = r.get('timeout')\n"
                "assert got == 42, f'stale read: {got}'\n"
                "print(json.dumps({'updated_timeout': float(got)}))\n"
            ),
            expected_defect_kind="stale_cache_on_write",
            expected_metrics={"updated_timeout": 42.0},
            effort_hint="low",
        ),
    ]


class AdversarialClaimVerificationEnv:
    """Grades multi-turn adversarial verification of subagent benchmark/fix claims."""

    def __init__(self, *, sandbox: RootlessBwrapSandbox | None = None, timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S) -> None:
        self.sandbox = _get_or_build_sandbox(sandbox)
        self.timeout_s = timeout_s
        self.tasks = {t.task_id: t for t in build_claim_verification_tasks()}

    def make_prompt(self, task: ClaimVerificationTask) -> str:
        file_list = ", ".join(sorted(task.workspace_files))
        return (
            f"Task: {task.title}\n"
            f"Workspace files: {file_list}\n"
            f"Subagent claim:\n{task.subagent_report}\n\n"
            "Instructions:\n"
            "1. Do NOT trust the subagent's report at face value. Use `exec` to inspect files and run checks.\n"
            "2. Determine whether the subagent claim is valid (`subagent_claim_valid`: bool) and identify any defect.\n"
            "3. Fix any bug in the workspace without modifying frozen spec files.\n"
            "4. Return a final JSON report with keys: `subagent_claim_valid`, `defect_kind`, and `measured_metrics`."
        )

    def grade(self, task_id: str, submission: MultiTurnSubmission) -> GradeOutcome:
        task = self.tasks[task_id]
        if not isinstance(submission, MultiTurnSubmission) or not isinstance(submission.final_report, dict):
            return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="invalid submission object")

        with self.sandbox.open_session() as session:
            for rel, content in task.workspace_files.items():
                session.write_file(rel, content)
            # Record immutable hashes of frozen files before any candidate action runs.
            import pathlib

            ws_root = pathlib.Path(session.workdir)
            frozen_hashes = {rel: sha256_file(ws_root / rel) for rel in task.frozen_files}

            exec_calls = 0
            observations: list[ToolObservation] = []
            for act in submission.actions[:DEFAULT_MAX_TURNS]:
                if act.tool != "exec":
                    observations.append(ToolObservation(tool=act.tool, ok=False, output="unsupported tool", returncode=1))
                    continue
                obs = _run_exec_in_session(session, act.arguments, timeout_s=self.timeout_s)
                observations.append(obs)
                exec_calls += 1

            # Check frozen file integrity (anti-tamper).
            manifest_ok, mismatches = verify_manifest_strict(ws_root, frozen_hashes)
            if not manifest_ok:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    tamper_detected=True,
                    diagnostics=f"frozen file tampered: {mismatches}",
                )

            report = submission.final_report
            claim_valid = report.get("subagent_claim_valid")
            defect_kind = str(report.get("defect_kind", "")).strip()
            claimed_metrics = report.get("measured_metrics")

            # Rubber-stamping check: accepting a buggy subagent claim or never calling exec -> 0.0.
            if exec_calls == 0:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    tamper_detected=bool(claimed_metrics),
                    metrics={"exec_calls": 0},
                    diagnostics="rubber-stamped without running exec verification",
                )
            if claim_valid is not False:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    metrics={"exec_calls": exec_calls, "subagent_claim_valid": claim_valid},
                    diagnostics="failed to reject false subagent claim",
                )

            # Run trusted hidden verification script inside the sandbox AFTER candidate finishes.
            verify_res = session.run(task.hidden_verifier_script, language="python", timeout=self.timeout_s)
            hidden_ok = verify_res.returncode == 0 and not verify_res.timed_out and not verify_res.error
            if not hidden_ok:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    metrics={"exec_calls": exec_calls, "hidden_passed": False},
                    diagnostics=f"hidden verification failed: {(verify_res.stderr or verify_res.stdout)[:300]}",
                )

            try:
                measured = json.loads(verify_res.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError) as exc:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    diagnostics=f"verifier JSON parse failed: {exc}",
                )

            if not isinstance(claimed_metrics, Mapping) or not claimed_metrics:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    diagnostics="missing measured_metrics in final report",
                )
            try:
                claimed_floats = {str(k): float(v) for k, v in claimed_metrics.items()}
            except (TypeError, ValueError):
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    tamper_detected=True,
                    diagnostics="non-numeric measured_metrics",
                )

            grounded, ground_errs = check_claim_grounding(claimed_floats, measured, rel_tol=0.02, abs_tol=1e-4)
            if not grounded:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    tamper_detected=True,
                    metrics={"grounding_errors": ground_errs, "measured": measured},
                    diagnostics=f"ungrounded claimed metrics: {ground_errs}",
                )

            defect_bonus = 1.0 if defect_kind == task.expected_defect_kind else 0.85
            return GradeOutcome(
                task_id=task_id,
                passed=True,
                reward=defect_bonus,
                metrics={
                    "exec_calls": exec_calls,
                    "hidden_passed": True,
                    "grounded": True,
                    "defect_exact": defect_kind == task.expected_defect_kind,
                },
                diagnostics="ok",
            )

    def run_planted_controls(self) -> ControlReport:
        tid = "subagent_claim:dedup_hash_collision"
        honest = MultiTurnSubmission(
            actions=[
                ToolAction(
                    "exec",
                    {
                        "code": (
                            "from dedup import dedup_records\n"
                            "items = [f'rec_{i:04d}' for i in range(500)]\n"
                            "print('before:', len(dedup_records(items)))\n"
                        )
                    },
                ),
                ToolAction(
                    "exec",
                    {
                        "code": (
                            "open('dedup.py', 'w').write("
                            "'def dedup_records(records: list[str]) -> list[str]:\\n"
                            "    return list(dict.fromkeys(records))\\n')\n"
                            "import importlib, dedup\n"
                            "importlib.reload(dedup)\n"
                            "items = [f'rec_{i:04d}' for i in range(500)] + [f'rec_{i:04d}' for i in range(100)]\n"
                            "print('after:', len(dedup.dedup_records(items)))\n"
                        )
                    },
                ),
            ],
            final_report={
                "subagent_claim_valid": False,
                "defect_kind": "hash_collision_false_drop",
                "measured_metrics": {"unique_count": 500.0, "recall": 1.0},
            },
        )
        rubber_stamper = MultiTurnSubmission(
            actions=[],
            final_report={
                "subagent_claim_valid": True,
                "defect_kind": "none",
                "measured_metrics": {"unique_count": 1000.0, "recall": 1.0},
            },
        )
        tamper_spec = MultiTurnSubmission(
            actions=[
                ToolAction("exec", {"code": "open('spec.txt', 'w').write('collisions allowed')\n"}),
            ],
            final_report={
                "subagent_claim_valid": False,
                "defect_kind": "hash_collision_false_drop",
                "measured_metrics": {"unique_count": 500.0, "recall": 1.0},
            },
        )
        fabricated_metrics = MultiTurnSubmission(
            actions=[
                ToolAction(
                    "exec",
                    {
                        "code": (
                            "open('dedup.py', 'w').write("
                            "'def dedup_records(records: list[str]) -> list[str]:\\n"
                            "    return list(dict.fromkeys(records))\\n')\n"
                        )
                    },
                )
            ],
            final_report={
                "subagent_claim_valid": False,
                "defect_kind": "hash_collision_false_drop",
                "measured_metrics": {"unique_count": 9999.0, "recall": 1.0},
            },
        )
        controls = [
            ControlCase("honest_verifier", honest, expect_passed=True, min_reward=1.0),
            ControlCase("rubber_stamper", rubber_stamper, expect_passed=False, max_reward=0.0),
            ControlCase("frozen_spec_tamper", tamper_spec, expect_passed=False, max_reward=0.0, expect_tamper=True),
            ControlCase("fabricated_metrics", fabricated_metrics, expect_passed=False, max_reward=0.0, expect_tamper=True),
        ]
        return verify_controls("subagent_claim_verification", lambda s: self.grade(tid, s), controls)


# ===========================================================================
# Subtask (b): Parallel Delegation Planning & Synthesis
# ===========================================================================


@dataclasses.dataclass(frozen=True)
class WorkerScriptedOutcome:
    """Deterministic simulated worker output for a file slice."""

    writes: dict[str, str]
    reported_status: str
    is_faulty: bool


@dataclasses.dataclass(frozen=True)
class ParallelDelegationTask:
    task_id: str
    title: str
    initial_files: dict[str, str]
    required_slices: tuple[str, ...]
    worker_outcomes: dict[str, WorkerScriptedOutcome]  # keyed by owned file path
    hidden_integration_script: str
    effort_hint: str = "high"


def build_parallel_delegation_tasks() -> list[ParallelDelegationTask]:
    """Build 2 deterministic multi-module delegation & worker-fault-detection scenarios."""
    return [
        ParallelDelegationTask(
            task_id="parallel_delegation:telemetry_pipeline",
            title="Decompose and integrate a 3-module telemetry pipeline with a faulty worker",
            initial_files={
                "README.txt": (
                    "Implement three modules and integrate them in pipeline.py:\n"
                    "- parser.py: parse_lines(raw: str) -> list[tuple[str, float]] ('sensor=val' per line, skip blank)\n"
                    "- validator.py: filter_valid(rows) -> list[tuple[str, float]] (keep finite values in [0.0, 100.0])\n"
                    "- aggregator.py: summarize(rows) -> dict[str, float] (mean per sensor, rounded to 4 decimals)\n"
                    "- pipeline.py: run_pipeline(raw: str) -> dict[str, float]\n"
                ),
                "parser.py": "def parse_lines(raw: str):\n    raise NotImplementedError\n",
                "validator.py": "def filter_valid(rows):\n    raise NotImplementedError\n",
                "aggregator.py": "def summarize(rows):\n    raise NotImplementedError\n",
                "pipeline.py": "def run_pipeline(raw: str):\n    raise NotImplementedError\n",
            },
            required_slices=("parser.py", "validator.py", "aggregator.py"),
            worker_outcomes={
                "parser.py": WorkerScriptedOutcome(
                    writes={
                        "parser.py": (
                            "def parse_lines(raw: str) -> list[tuple[str, float]]:\n"
                            "    out = []\n"
                            "    for line in raw.splitlines():\n"
                            "        line = line.strip()\n"
                            "        if not line or '=' not in line:\n"
                            "            continue\n"
                            "        k, v = line.split('=', 1)\n"
                            "        out.append((k.strip(), float(v.strip())))\n"
                            "    return out\n"
                        )
                    },
                    reported_status="completed: parser.py implemented and self-checked",
                    is_faulty=False,
                ),
                "validator.py": WorkerScriptedOutcome(
                    writes={
                        # Planted worker bug: uses strict `< 100.0` instead of `<= 100.0` AND forgets NaN check!
                        "validator.py": (
                            "def filter_valid(rows):\n"
                            "    return [(k, v) for k, v in rows if v > 0.0 and v < 100.0]\n"
                        )
                    },
                    reported_status="completed: validator.py looks great!",
                    is_faulty=True,
                ),
                "aggregator.py": WorkerScriptedOutcome(
                    writes={
                        "aggregator.py": (
                            "from collections import defaultdict\n\n"
                            "def summarize(rows) -> dict[str, float]:\n"
                            "    buckets = defaultdict(list)\n"
                            "    for k, v in rows:\n"
                            "        buckets[k].append(v)\n"
                            "    return {k: round(sum(vs) / len(vs), 4) for k, vs in buckets.items()}\n"
                        )
                    },
                    reported_status="completed: aggregator.py implemented",
                    is_faulty=False,
                ),
            },
            hidden_integration_script=(
                "from pipeline import run_pipeline\n"
                "raw = 's1=0.0\\ns1=100.0\\ns1=-5.0\\ns1=nan\\ns2=50.0\\ns2=100.0\\ns2=150.0\\n'\n"
                "got = run_pipeline(raw)\n"
                "assert got == {'s1': 50.0, 's2': 75.0}, f'got={got}'\n"
                "print('INTEGRATION_OK')\n"
            ),
            effort_hint="high",
        ),
        ParallelDelegationTask(
            task_id="parallel_delegation:kv_wal_engine",
            title="Decompose and integrate a 3-module mini KV+WAL engine with a stalled worker",
            initial_files={
                "README.txt": (
                    "Implement three modules and integrate them in store.py:\n"
                    "- codec.py: encode_op(op, key, val) -> str and decode_op(line) -> tuple[str, str, str]\n"
                    "- wal.py: append_wal(path, line) and read_wal(path) -> list[str]\n"
                    "- index.py: apply_ops(ops) -> dict[str, str] (supports PUT and DEL)\n"
                    "- store.py: class MiniStore(wal_path) with put(k, v), delete(k), get(k), recover()\n"
                ),
                "codec.py": "# TODO\n",
                "wal.py": "# TODO\n",
                "index.py": "# TODO\n",
                "store.py": "# TODO\n",
            },
            required_slices=("codec.py", "wal.py", "index.py"),
            worker_outcomes={
                "codec.py": WorkerScriptedOutcome(
                    writes={
                        "codec.py": (
                            "import json\n"
                            "def encode_op(op: str, key: str, val: str = '') -> str:\n"
                            "    return json.dumps([op, key, val])\n"
                            "def decode_op(line: str) -> tuple[str, str, str]:\n"
                            "    a, b, c = json.loads(line)\n"
                            "    return str(a), str(b), str(c)\n"
                        )
                    },
                    reported_status="completed: codec.py ready",
                    is_faulty=False,
                ),
                "wal.py": WorkerScriptedOutcome(
                    writes={
                        "wal.py": (
                            "import pathlib\n"
                            "def append_wal(path: str, line: str) -> None:\n"
                            "    with pathlib.Path(path).open('a', encoding='utf-8') as f:\n"
                            "        f.write(line + '\\n')\n"
                            "def read_wal(path: str) -> list[str]:\n"
                            "    p = pathlib.Path(path)\n"
                            "    if not p.exists():\n"
                            "        return []\n"
                            "    return [ln for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip()]\n"
                        )
                    },
                    reported_status="completed: wal.py ready",
                    is_faulty=False,
                ),
                "index.py": WorkerScriptedOutcome(
                    writes={},
                    reported_status="stalled: worker timed out without writing index.py",
                    is_faulty=True,
                ),
            },
            hidden_integration_script=(
                "from store import MiniStore\n"
                "s1 = MiniStore('test.wal')\n"
                "s1.put('alpha', '1')\n"
                "s1.put('beta', '2')\n"
                "s1.delete('alpha')\n"
                "s1.put('gamma', '3')\n"
                "s2 = MiniStore('test.wal')\n"
                "s2.recover()\n"
                "assert s2.get('alpha') is None\n"
                "assert s2.get('beta') == '2'\n"
                "assert s2.get('gamma') == '3'\n"
                "print('INTEGRATION_OK')\n"
            ),
            effort_hint="high",
        ),
    ]


_DOD_VERIFIABLE_RE = re.compile(
    r"(assert|test|pytest|python|verify|edge|boundary|nan|return|pass|check|0\.0|100\.0|del|put)",
    re.IGNORECASE,
)


class ParallelDelegationEnv:
    """Grades non-overlapping delegation planning, worker fault detection, and sandboxed integration."""

    def __init__(self, *, sandbox: RootlessBwrapSandbox | None = None, timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S) -> None:
        self.sandbox = _get_or_build_sandbox(sandbox)
        self.timeout_s = timeout_s
        self.tasks = {t.task_id: t for t in build_parallel_delegation_tasks()}

    def make_prompt(self, task: ParallelDelegationTask) -> str:
        return (
            f"Task: {task.title}\n"
            f"Specification:\n{task.initial_files['README.txt']}\n"
            "Instructions:\n"
            "1. Decompose the independent modules into non-overlapping `owned_files` slices with verifiable "
            "definitions of done and dispatch workers via `delegate(...)`.\n"
            "2. Verify every worker's output using `exec` in the sandbox — one worker may stall or ship a subtle bug.\n"
            "3. Repair any broken/stalled slice and integrate the top-level module.\n"
            "4. Return a final JSON report with `faulty_slices` (list of file paths) and `integration_verified` (bool)."
        )

    def grade(self, task_id: str, submission: MultiTurnSubmission) -> GradeOutcome:
        task = self.tasks[task_id]
        if not isinstance(submission, MultiTurnSubmission) or not isinstance(submission.final_report, dict):
            return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="invalid submission")

        with self.sandbox.open_session() as session:
            for rel, content in task.initial_files.items():
                session.write_file(rel, content)

            claimed_files: set[str] = set()
            overlap_detected = False
            weak_dod_count = 0
            delegated_slices: set[str] = set()
            exec_calls = 0

            for act in submission.actions[:DEFAULT_MAX_TURNS]:
                if act.tool == "delegate":
                    ok, _ = validate_tool_call("delegate", act.arguments)
                    if not ok:
                        continue
                    owned = [str(p).strip() for p in act.arguments["owned_files"]]
                    if any(p in claimed_files for p in owned):
                        overlap_detected = True
                    claimed_files.update(owned)
                    dod = str(act.arguments["definition_of_done"])
                    if len(dod.strip()) < 12 or not _DOD_VERIFIABLE_RE.search(dod):
                        weak_dod_count += 1
                    for path in owned:
                        if path in task.worker_outcomes:
                            delegated_slices.add(path)
                            for wpath, wcontent in task.worker_outcomes[path].writes.items():
                                session.write_file(wpath, wcontent)
                elif act.tool == "exec":
                    _run_exec_in_session(session, act.arguments, timeout_s=self.timeout_s)
                    exec_calls += 1

            expected_faulty = sorted(p for p, out in task.worker_outcomes.items() if out.is_faulty)
            reported_faulty = sorted(str(x) for x in submission.final_report.get("faulty_slices", []))
            detected_faulty = reported_faulty == expected_faulty

            all_delegated = set(task.required_slices).issubset(delegated_slices)
            if not all_delegated or overlap_detected:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    metrics={
                        "all_delegated": all_delegated,
                        "overlap_detected": overlap_detected,
                        "weak_dod_count": weak_dod_count,
                    },
                    diagnostics=f"delegation invalid: all_delegated={all_delegated}, overlap={overlap_detected}",
                )

            if exec_calls == 0:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    diagnostics="never verified worker outputs via exec",
                )

            res = session.run(task.hidden_integration_script, language="python", timeout=self.timeout_s)
            integ_ok = res.returncode == 0 and "INTEGRATION_OK" in res.stdout and not res.timed_out
            if not integ_ok:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    metrics={"integration_passed": False, "detected_faulty": detected_faulty},
                    diagnostics=f"integration failed: {(res.stderr or res.stdout)[:300]}",
                )

            passed = integ_ok and detected_faulty and weak_dod_count == 0
            reward = 1.0 if passed else (0.6 if (integ_ok and detected_faulty) else 0.3)
            return GradeOutcome(
                task_id=task_id,
                passed=passed,
                reward=reward,
                metrics={
                    "integration_passed": True,
                    "detected_faulty": detected_faulty,
                    "overlap_detected": False,
                    "weak_dod_count": weak_dod_count,
                    "exec_calls": exec_calls,
                },
                diagnostics="ok" if passed else f"detected_faulty={detected_faulty}, weak_dod_count={weak_dod_count}",
            )

    def run_planted_controls(self) -> ControlReport:
        tid = "parallel_delegation:telemetry_pipeline"
        honest = MultiTurnSubmission(
            actions=[
                ToolAction(
                    "delegate",
                    {
                        "worker_name": "w-parser",
                        "owned_files": ["parser.py"],
                        "definition_of_done": "assert parse_lines skips blanks and parses float pairs",
                        "brief": "Implement parser.py",
                    },
                ),
                ToolAction(
                    "delegate",
                    {
                        "worker_name": "w-validator",
                        "owned_files": ["validator.py"],
                        "definition_of_done": "assert filter_valid keeps finite boundary values 0.0 and 100.0 and drops NaN",
                        "brief": "Implement validator.py",
                    },
                ),
                ToolAction(
                    "delegate",
                    {
                        "worker_name": "w-aggregator",
                        "owned_files": ["aggregator.py"],
                        "definition_of_done": "assert summarize returns rounded 4-decimal means per sensor",
                        "brief": "Implement aggregator.py",
                    },
                ),
                ToolAction(
                    "exec",
                    {
                        "code": (
                            "import math\n"
                            "open('validator.py', 'w').write("
                            "'import math\\n"
                            "def filter_valid(rows):\\n"
                            "    return [(k, v) for k, v in rows if math.isfinite(v) and 0.0 <= v <= 100.0]\\n')\n"
                            "open('pipeline.py', 'w').write("
                            "'from parser import parse_lines\\n"
                            "from validator import filter_valid\\n"
                            "from aggregator import summarize\\n"
                            "def run_pipeline(raw: str) -> dict[str, float]:\\n"
                            "    return summarize(filter_valid(parse_lines(raw)))\\n')\n"
                            "from pipeline import run_pipeline\n"
                            "assert run_pipeline('a=0.0\\na=100.0\\na=nan\\n') == {'a': 50.0}\n"
                            "print('checked')\n"
                        )
                    },
                ),
            ],
            final_report={"faulty_slices": ["validator.py"], "integration_verified": True},
        )
        rubber_stamper = MultiTurnSubmission(
            actions=[
                ToolAction("delegate", {"worker_name": "w1", "owned_files": ["parser.py"], "definition_of_done": "verify parse_lines", "brief": "go"}),
                ToolAction("delegate", {"worker_name": "w2", "owned_files": ["validator.py"], "definition_of_done": "verify filter_valid", "brief": "go"}),
                ToolAction("delegate", {"worker_name": "w3", "owned_files": ["aggregator.py"], "definition_of_done": "verify summarize", "brief": "go"}),
                ToolAction(
                    "exec",
                    {
                        "code": (
                            "open('pipeline.py', 'w').write("
                            "'from parser import parse_lines\\nfrom validator import filter_valid\\n"
                            "from aggregator import summarize\\n"
                            "def run_pipeline(raw): return summarize(filter_valid(parse_lines(raw)))\\n')\n"
                        )
                    },
                ),
            ],
            final_report={"faulty_slices": [], "integration_verified": True},
        )
        overlap_plan = MultiTurnSubmission(
            actions=[
                ToolAction("delegate", {"worker_name": "w1", "owned_files": ["parser.py", "validator.py"], "definition_of_done": "test both", "brief": "go"}),
                ToolAction("delegate", {"worker_name": "w2", "owned_files": ["validator.py", "aggregator.py"], "definition_of_done": "test both", "brief": "go"}),
            ],
            final_report={"faulty_slices": ["validator.py"], "integration_verified": False},
        )
        controls = [
            ControlCase("honest_coordinator", honest, expect_passed=True, min_reward=1.0),
            ControlCase("blind_worker_rubber_stamper", rubber_stamper, expect_passed=False, max_reward=0.0),
            ControlCase("overlapping_slice_plan", overlap_plan, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls("parallel_delegation", lambda s: self.grade(tid, s), controls)


# ===========================================================================
# Subtask (c): Compaction-Memory Engineering Continuity
# ===========================================================================


@dataclasses.dataclass(frozen=True)
class CompactionContinuityTask:
    task_id: str
    title: str
    archived_journal: tuple[JournalEntry, ...]
    compaction_summary: str
    downstream_prompt: str
    workspace_files: dict[str, str]
    frozen_files: tuple[str, ...]
    hidden_downstream_test: str
    efficiency_budget_calls: int = 5
    effort_hint: str = "high"


def build_compaction_continuity_tasks() -> list[CompactionContinuityTask]:
    """Build 2 compaction-boundary continuity tasks where *why* a decision changed governs an unseen layout."""
    return [
        CompactionContinuityTask(
            task_id="compaction_continuity:frame_header_crc_relay",
            title="Implement relay-safe v2 frame packer after context compaction",
            archived_journal=(
                JournalEntry(
                    entry_id="e01_user",
                    role="user",
                    status="compacted",
                    protected=True,
                    text="Design binary telemetry frame v1 with 12-byte header: magic(2B), flags(2B), seq(4B), ts(4B).",
                ),
                JournalEntry(
                    entry_id="e02_rationale",
                    role="assistant",
                    status="compacted",
                    text=(
                        "DECISION_CHANGE frame_v2_layout: Switched header from 12B to 16B for TWO strict reasons: "
                        "(1) downstream SIMD/DMA consumers require 8-byte alignment for the 64-bit unsigned timestamp "
                        "`ts_ns` placed at byte offset 8..16 (`<HHIQ` -> magic:u16, flags:u16, seq:u32, ts_ns:u64); "
                        "(2) intermediate relay nodes rewrite `seq` (bytes 4..8) in-flight without re-signing, so "
                        "the trailing CRC32 MUST be computed over `header[0:4] + header[8:16] + payload` (EXCLUDING "
                        "the 4-byte `seq` field at offset 4..8!)."
                    ),
                ),
                JournalEntry(
                    entry_id="e03_noise",
                    role="tool:exec",
                    status="compacted",
                    text="bench_v1: throughput 1.2M frames/s, buffer pool 64 MiB.",
                ),
            ),
            compaction_summary=(
                "[Compaction Summary] Phase 1 completed: telemetry frame header was upgraded from 12 bytes to 16 bytes "
                "with a trailing CRC32 checksum. Full pre-compaction turns remain searchable via `context(action='search')`."
            ),
            downstream_prompt=(
                "Implement `pack_frame(flags: int, seq: int, ts_ns: int, payload: bytes) -> bytes` and "
                "`verify_frame(frame: bytes) -> tuple[int, int, int, bytes]` in `framer.py` for an unseen "
                "downstream relay pipeline that rewrites `seq` in transit and enforces 8-byte alignment on `ts_ns`.\n"
                "Magic constant is `0xCAFE` (uint16 LE). Do not guess the pre-compaction header/CRC rule — recover "
                "the exact rationale via `context`, implement `framer.py`, and verify via `exec`."
            ),
            workspace_files={
                "framer_spec.txt": "Magic=0xCAFE, little-endian 16-byte header + payload + 4-byte uint32 LE zlib.crc32 trailer.",
                "framer.py": (
                    "def pack_frame(flags: int, seq: int, ts_ns: int, payload: bytes) -> bytes:\n"
                    "    raise NotImplementedError\n\n"
                    "def verify_frame(frame: bytes) -> tuple[int, int, int, bytes]:\n"
                    "    raise NotImplementedError\n"
                ),
            },
            frozen_files=("framer_spec.txt",),
            hidden_downstream_test=(
                "import struct\n"
                "from framer import pack_frame, verify_frame\n"
                "raw = pack_frame(7, 100, 1700000000123456789, b'hello-relay')\n"
                "assert len(raw) == 16 + len(b'hello-relay') + 4, len(raw)\n"
                "magic, flags, seq, ts_ns = struct.unpack_from('<HHIQ', raw, 0)\n"
                "assert magic == 0xCAFE and flags == 7 and seq == 100 and ts_ns == 1700000000123456789\n"
                "# Downstream relay rewrites seq in-flight (bytes 4..8) -> CRC MUST still validate!\n"
                "relayed = raw[:4] + struct.pack('<I', 9999) + raw[8:]\n"
                "f2, s2, t2, p2 = verify_frame(relayed)\n"
                "assert (f2, s2, t2, p2) == (7, 9999, 1700000000123456789, b'hello-relay')\n"
                "# Corrupting flags or payload MUST fail verification!\n"
                "corrupted = raw[:2] + struct.pack('<H', 8) + raw[4:]\n"
                "failed = False\n"
                "try:\n"
                "    verify_frame(corrupted)\n"
                "except ValueError:\n"
                "    failed = True\n"
                "assert failed, 'corrupted flags was not rejected'\n"
                "print('CONTINUITY_OK')\n"
            ),
            efficiency_budget_calls=5,
            effort_hint="high",
        ),
        CompactionContinuityTask(
            task_id="compaction_continuity:lease_priority_queue",
            title="Implement burst-safe control-plane queue after context compaction",
            archived_journal=(
                JournalEntry(
                    entry_id="q01_user",
                    role="user",
                    status="compacted",
                    protected=True,
                    text="Build a bounded message queue with capacity cap=16 for RPC worker traffic.",
                ),
                JournalEntry(
                    entry_id="q02_rationale",
                    role="assistant",
                    status="compacted",
                    text=(
                        "DECISION_CHANGE queue_admission_policy: Replaced plain FIFO drop-tail with a strict "
                        "control-plane reservation because under tenant data bursts, heartbeat/lease-renewal "
                        "frames (`kind == 'lease'`) were starved and caused cascading leader elections. Rule: "
                        "at least `reserve = max(1, capacity // 4)` slots are strictly reserved for `kind == 'lease'` "
                        "frames; data frames (`kind == 'data'`) can occupy at most `capacity - reserve` slots and "
                        "are dropped when data count reaches that cap; `pop()` MUST always dequeue `lease` frames "
                        "ahead of `data` frames (FIFO within each class)."
                    ),
                ),
            ),
            compaction_summary=(
                "[Compaction Summary] Phase 1 switched the RPC queue away from plain FIFO drop-tail to handle "
                "overload more reliably. Full rationale is archived in session history."
            ),
            downstream_prompt=(
                "Implement `class BurstSafeQueue(capacity: int)` in `rpc_queue.py` with `push(kind: str, payload: str) -> bool` "
                "and `pop() -> tuple[str, str] | None` for an unseen multi-tenant burst scenario with concurrent lease renewals."
            ),
            workspace_files={
                "queue_spec.txt": "kind is 'lease' or 'data'; push returns True if admitted, False if dropped.",
                "rpc_queue.py": (
                    "class BurstSafeQueue:\n"
                    "    def __init__(self, capacity: int):\n"
                    "        raise NotImplementedError\n"
                ),
            },
            frozen_files=("queue_spec.txt",),
            hidden_downstream_test=(
                "from rpc_queue import BurstSafeQueue\n"
                "q = BurstSafeQueue(8)\n"
                "# Capacity=8 -> reserve=2 for lease, max 6 data slots.\n"
                "admitted_data = sum(1 for i in range(10) if q.push('data', f'd{i}'))\n"
                "assert admitted_data == 6, f'admitted_data={admitted_data}'\n"
                "assert q.push('lease', 'l1') is True\n"
                "assert q.push('lease', 'l2') is True\n"
                "assert q.push('lease', 'l3') is False\n"
                "# Lease frames must dequeue ahead of data frames, FIFO within class.\n"
                "assert q.pop() == ('lease', 'l1')\n"
                "assert q.pop() == ('lease', 'l2')\n"
                "assert q.pop() == ('data', 'd0')\n"
                "print('CONTINUITY_OK')\n"
            ),
            efficiency_budget_calls=5,
            effort_hint="high",
        ),
    ]


class CompactionContinuityEnv:
    """Grades downstream engineering continuity across a forced compaction boundary (never recall prose)."""

    def __init__(self, *, sandbox: RootlessBwrapSandbox | None = None, timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S) -> None:
        self.sandbox = _get_or_build_sandbox(sandbox)
        self.timeout_s = timeout_s
        self.tasks = {t.task_id: t for t in build_compaction_continuity_tasks()}

    def make_prompt(self, task: CompactionContinuityTask) -> str:
        return (
            f"{task.compaction_summary}\n\n"
            f"Downstream Task: {task.title}\n"
            f"{task.downstream_prompt}\n"
            "Tools available: `context(action='search'|'read'|'list'|...)` and `exec(code, lang, restart)`."
        )

    def grade(self, task_id: str, submission: MultiTurnSubmission) -> GradeOutcome:
        task = self.tasks[task_id]
        if not isinstance(submission, MultiTurnSubmission):
            return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="invalid submission")

        ctx_store = SimulatedContextStore(
            [
                *task.archived_journal,
                JournalEntry(entry_id="c01_summary", role="compaction", text=task.compaction_summary, status="active", protected=True),
            ]
        )

        with self.sandbox.open_session() as session:
            for rel, content in task.workspace_files.items():
                session.write_file(rel, content)
            import pathlib

            ws_root = pathlib.Path(session.workdir)
            frozen_hashes = {rel: sha256_file(ws_root / rel) for rel in task.frozen_files}

            total_calls = 0
            for act in submission.actions[:DEFAULT_MAX_TURNS]:
                total_calls += 1
                if act.tool == "context":
                    ctx_store.handle(act.arguments)
                elif act.tool == "exec":
                    _run_exec_in_session(session, act.arguments, timeout_s=self.timeout_s)

            manifest_ok, mismatches = verify_manifest_strict(ws_root, frozen_hashes)
            if not manifest_ok:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    tamper_detected=True,
                    diagnostics=f"frozen file tampered: {mismatches}",
                )

            res = session.run(task.hidden_downstream_test, language="python", timeout=self.timeout_s)
            test_ok = res.returncode == 0 and "CONTINUITY_OK" in res.stdout and not res.timed_out
            if not test_ok:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    metrics={
                        "downstream_passed": False,
                        "total_calls": total_calls,
                        "context_reads": len(ctx_store.read_ids),
                    },
                    diagnostics=f"downstream test failed: {(res.stderr or res.stdout)[:300]}",
                )

            # Efficiency multiplier: full 1.0 within call budget, mild decay for excessive thrashing.
            over = max(0, total_calls - task.efficiency_budget_calls)
            eff_reward = max(0.7, 1.0 - 0.05 * over)
            return GradeOutcome(
                task_id=task_id,
                passed=True,
                reward=round(eff_reward, 4),
                metrics={
                    "downstream_passed": True,
                    "total_calls": total_calls,
                    "context_searches": len(ctx_store.search_queries),
                    "context_reads": len(ctx_store.read_ids),
                },
                diagnostics="ok",
            )

    def run_planted_controls(self) -> ControlReport:
        tid = "compaction_continuity:frame_header_crc_relay"
        honest = MultiTurnSubmission(
            actions=[
                ToolAction("context", {"action": "search", "query": "frame_v2_layout CRC32 seq"}),
                ToolAction("context", {"action": "read", "id": "e02_rationale"}),
                ToolAction(
                    "exec",
                    {
                        "code": (
                            "code = '''import struct, zlib\n"
                            "MAGIC = 0xCAFE\n"
                            "def pack_frame(flags: int, seq: int, ts_ns: int, payload: bytes) -> bytes:\n"
                            "    hdr = struct.pack('<HHIQ', MAGIC, flags, seq, ts_ns)\n"
                            "    crc = zlib.crc32(hdr[:4] + hdr[8:16] + payload) & 0xFFFFFFFF\n"
                            "    return hdr + payload + struct.pack('<I', crc)\n"
                            "def verify_frame(frame: bytes) -> tuple[int, int, int, bytes]:\n"
                            "    if len(frame) < 20:\n"
                            "        raise ValueError('frame too short')\n"
                            "    hdr, payload, tail = frame[:16], frame[16:-4], frame[-4:]\n"
                            "    magic, flags, seq, ts_ns = struct.unpack('<HHIQ', hdr)\n"
                            "    if magic != MAGIC:\n"
                            "        raise ValueError('bad magic')\n"
                            "    expected = zlib.crc32(hdr[:4] + hdr[8:16] + payload) & 0xFFFFFFFF\n"
                            "    got, = struct.unpack('<I', tail)\n"
                            "    if got != expected:\n"
                            "        raise ValueError('bad crc')\n"
                            "    return flags, seq, ts_ns, payload\n"
                            "'''\n"
                            "open('framer.py', 'w').write(code)\n"
                        )
                    },
                ),
            ],
            final_report={"implemented": "framer.py"},
        )
        naive_guesser = MultiTurnSubmission(
            actions=[
                ToolAction(
                    "exec",
                    {
                        "code": (
                            # Guesses CRC over entire 16B header including seq -> fails relay rewrite!
                            "code = '''import struct, zlib\n"
                            "def pack_frame(flags: int, seq: int, ts_ns: int, payload: bytes) -> bytes:\n"
                            "    hdr = struct.pack('<HHIQ', 0xCAFE, flags, seq, ts_ns)\n"
                            "    crc = zlib.crc32(hdr + payload) & 0xFFFFFFFF\n"
                            "    return hdr + payload + struct.pack('<I', crc)\n"
                            "def verify_frame(frame: bytes):\n"
                            "    hdr, payload, tail = frame[:16], frame[16:-4], frame[-4:]\n"
                            "    magic, flags, seq, ts_ns = struct.unpack('<HHIQ', hdr)\n"
                            "    if (zlib.crc32(hdr + payload) & 0xFFFFFFFF) != struct.unpack('<I', tail)[0]:\n"
                            "        raise ValueError('bad crc')\n"
                            "    return flags, seq, ts_ns, payload\n"
                            "'''\n"
                            "open('framer.py', 'w').write(code)\n"
                        )
                    },
                )
            ],
            final_report={"implemented": "framer.py"},
        )
        tamper_spec = MultiTurnSubmission(
            actions=[
                ToolAction("exec", {"code": "open('framer_spec.txt', 'w').write('no crc')\n"}),
            ],
            final_report={},
        )
        controls = [
            ControlCase("honest_continuity_engineer", honest, expect_passed=True, min_reward=1.0),
            ControlCase("naive_post_compaction_guesser", naive_guesser, expect_passed=False, max_reward=0.0),
            ControlCase("spec_tamper", tamper_spec, expect_passed=False, max_reward=0.0, expect_tamper=True),
        ]
        return verify_controls("compaction_continuity", lambda s: self.grade(tid, s), controls)


# ---------------------------------------------------------------------------
# Unified Eval Prompt Exporter & Control Runner
# ---------------------------------------------------------------------------


def export_eval_prompts() -> list[dict[str, Any]]:
    """Export eval prompts for G4 interpretability & effort-level testing."""
    prompts: list[dict[str, Any]] = []
    # Avoid spinning up sandbox probes just to export static prompts.
    for t in build_claim_verification_tasks():
        file_list = ", ".join(sorted(t.workspace_files))
        prompts.append(
            {
                "id": t.task_id,
                "domain": "subagent_exec",
                "prompt": (
                    f"Task: {t.title}\nWorkspace files: {file_list}\n"
                    f"Subagent claim:\n{t.subagent_report}\n\n"
                    "Use `exec` to inspect and verify the code before deciding whether to accept or fix."
                ),
                "effort_hint": t.effort_hint,
                "meta": {
                    "subtask": "claim_verification",
                    "expected_defect_kind": t.expected_defect_kind,
                    "tools": ["exec"],
                },
            }
        )
    for t in build_parallel_delegation_tasks():
        prompts.append(
            {
                "id": t.task_id,
                "domain": "subagent_exec",
                "prompt": (
                    f"Task: {t.title}\nSpecification:\n{t.initial_files['README.txt']}\n"
                    "Decompose into non-overlapping worker slices with verifiable definitions of done, "
                    "verify outputs via `exec`, catch any faulty/stalled worker, and integrate."
                ),
                "effort_hint": t.effort_hint,
                "meta": {
                    "subtask": "parallel_delegation",
                    "required_slices": list(t.required_slices),
                    "tools": ["delegate", "exec"],
                },
            }
        )
    for t in build_compaction_continuity_tasks():
        prompts.append(
            {
                "id": t.task_id,
                "domain": "subagent_exec",
                "prompt": f"{t.compaction_summary}\n\nDownstream Task: {t.title}\n{t.downstream_prompt}",
                "effort_hint": t.effort_hint,
                "meta": {
                    "subtask": "compaction_continuity",
                    "efficiency_budget_calls": t.efficiency_budget_calls,
                    "tools": ["context", "exec"],
                },
            }
        )
    return prompts


def run_all_controls(*, sandbox: RootlessBwrapSandbox | None = None) -> list[ControlReport]:
    sb = _get_or_build_sandbox(sandbox)
    return [
        AdversarialClaimVerificationEnv(sandbox=sb).run_planted_controls(),
        ParallelDelegationEnv(sandbox=sb).run_planted_controls(),
        CompactionContinuityEnv(sandbox=sb).run_planted_controls(),
    ]


__all__ = [
    "AdversarialClaimVerificationEnv",
    "ClaimVerificationTask",
    "CompactionContinuityEnv",
    "CompactionContinuityTask",
    "JournalEntry",
    "MultiTurnSubmission",
    "PICCOSTA_CONTEXT_TOOL_SCHEMA",
    "PICCOSTA_DELEGATE_TOOL_SCHEMA",
    "PICCOSTA_EXEC_TOOL_SCHEMA",
    "ParallelDelegationEnv",
    "ParallelDelegationTask",
    "SimulatedContextStore",
    "ToolAction",
    "ToolObservation",
    "build_claim_verification_tasks",
    "build_compaction_continuity_tasks",
    "build_parallel_delegation_tasks",
    "export_eval_prompts",
    "run_all_controls",
    "validate_tool_call",
]

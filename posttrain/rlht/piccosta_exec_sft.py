"""Multi-turn Piccosta ``exec`` / ``context`` Pure-CE SFT & Trajectory Tokenization.

Converts secret-screened Piccosta benchmark trajectories (``rl_traces.jsonl``) into
exact native Inkling-2-Mini multi-turn token sequences with an exact assistant-only
loss mask (``1`` strictly inside ``<|message_model|>...<|content_model_end_sampling|>``
assistant turns, ``0`` on all ``<|message_system|>``, ``<|message_user|>``, and
``<|message_tool|>`` turns).

Zero hardcoded machine paths: trace files and exclusions are passed explicitly.
Supports ``StandaloneInklingStage`` with full-parameter ``--train-codes`` (24.46B)
and per-policy ``apply_expert_grad_mask`` (default ``tool_agency_only`` or
``all_non_harm``).
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import pathlib
import random
import re
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn.functional as F

from .expert_policy import apply_expert_grad_mask, resolve_allowed_experts

# Canonical Piccosta schemas (kept aligned with rs/piccosta/src/tools/{python,context}.rs)
CANONICAL_EXEC_TOOL: dict[str, Any] = {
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
                "code": {"type": "string", "description": "Python program (default) or single Bash/JS command"},
                "lang": {"type": "string", "enum": ["python", "bash", "js"]},
                "restart": {"type": "boolean"},
            },
        },
    },
}

CANONICAL_CONTEXT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "context",
        "description": "Inspect, search, or prune conversation context while keeping the raw journal intact.",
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
                "focus": {"type": "string"},
            },
        },
    },
}

# Default held-out patterns strictly excluded from SFT so Before/After eval stays clean.
DEFAULT_EXCLUDE_PATTERNS: tuple[str, ...] = (
    "continuity",
    "slci",
    "redstone",
    "factorio",
    "s3007",
    "s3008",
    "s40",
    "lc2-2003",
    "longctx256",
)


@dataclasses.dataclass(frozen=True)
class MultiTurnExecExample:
    trace_id: str
    pillar: str
    arm: str
    model: str
    reward: float
    input_ids: tuple[int, ...]
    loss_mask: tuple[bool, ...]
    n_assistant_turns: int
    n_exec_calls: int
    n_context_calls: int
    truncated: bool


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text":
                t = str(blk.get("text") or "")
                if t:
                    parts.append(t)
        return "\n".join(parts)
    return ""


def _normalize_tools(raw_tools: Any, *, remap_python_to_exec: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for t in raw_tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = str(fn.get("name") or "")
        if not name:
            continue
        if remap_python_to_exec and name == "python":
            if "exec" not in seen_names:
                out.append(CANONICAL_EXEC_TOOL)
                seen_names.add("exec")
            continue
        if name in seen_names:
            continue
        seen_names.add(name)
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(fn.get("description") or ""),
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                },
            }
        )
    if "exec" not in seen_names:
        out.insert(0, CANONICAL_EXEC_TOOL)
    return out


_INKLING_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|message_model|>",
    "<|content_model_end_sampling|>",
    "<|message_system|>",
    "<|message_user|>",
    "<|message_tool|>",
)

_BOLD_ONLY_SUMMARY_RE = re.compile(r"^\s*(?:\*\*[^*\n]{2,120}\*\*\s*)+$")


def _is_bold_only_summary(text: str) -> bool:
    """Detect encrypted-reasoning bold heading stubs (e.g. '**Fixing try-depth logic**')."""
    s = text.strip()
    return bool(s) and bool(_BOLD_ONLY_SUMMARY_RE.match(s))


def _contains_inkling_marker(text: str) -> bool:
    return any(tok in text for tok in _INKLING_SPECIAL_TOKENS)


def _sanitize_trace_messages(msgs: Sequence[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Sanitize public multi-turn traces so broken turns never poison SFT loss masks.

    - Rejects traces whose user/tool/system text contains literal Inkling special tokens
      (which would hijack marker-based `loss_mask` and supervise raw tool stdout).
    - Strips encrypted bold-only reasoning summary headers (`**...**`).
    - Drops empty-text, zero-tool-call assistant turns (thinking-only stubs ending in EOS).
    - Rejects adjacent back-to-back assistant turns (`<|content_model_end_sampling|><|message_model|>`).
    """
    cleaned: list[dict[str, Any]] = []
    for raw_m in msgs:
        role = str(raw_m.get("role") or "")
        if role in ("system", "user", "tool"):
            txt = str(raw_m.get("content") or "")
            if _contains_inkling_marker(txt):
                return None
            cleaned.append(dict(raw_m))
        elif role == "assistant":
            ct = str(raw_m.get("content") or "")
            rc = str(raw_m.get("reasoning_content") or "")
            tcs = list(raw_m.get("tool_calls") or ())
            if _contains_inkling_marker(ct) or _contains_inkling_marker(rc):
                return None
            if any(_contains_inkling_marker(json.dumps(tc, ensure_ascii=False)) for tc in tcs):
                return None
            if _is_bold_only_summary(rc):
                rc = ""
            # Drop malformed thinking-only assistant stubs that emit neither text nor a tool call.
            if not ct.strip() and not tcs:
                continue
            # Never emit back-to-back assistant turns without an intervening user/tool turn.
            if cleaned and cleaned[-1].get("role") == "assistant":
                return None
            am: dict[str, Any] = {"role": "assistant", "content": ct}
            if rc.strip():
                am["reasoning_content"] = rc.strip()
            if tcs:
                am["tool_calls"] = tcs
            cleaned.append(am)
        else:
            cleaned.append(dict(raw_m))
    # Drop any orphaned tool results that no longer follow an assistant turn.
    pruned: list[dict[str, Any]] = []
    for m in cleaned:
        if m.get("role") == "tool" and (not pruned or pruned[-1].get("role") not in ("assistant", "tool")):
            continue
        pruned.append(m)
    return pruned if pruned else None


def parse_piccosta_trace(
    record: dict[str, Any],
    *,
    remap_python_to_exec: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int] | None:
    """Parse one `rl_traces.jsonl` (or pre-parsed compact) record into `(messages, tools, n_exec, n_ctx)`."""
    if isinstance(record.get("messages"), list) and "entries" not in record:
        msgs = _sanitize_trace_messages(list(record["messages"]))
        if not msgs:
            return None
        tools = _normalize_tools(record.get("tools"), remap_python_to_exec=remap_python_to_exec)
        n_exec, n_ctx = _count_msg_tool_calls(msgs)
        n_sub = sum(
            1
            for m in msgs
            if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or ())
            if str((tc.get("function") or {}).get("name") or "") in ("subagent", "delegate")
        )
        return (msgs, tools, n_exec, n_ctx) if (n_exec > 0 or n_ctx > 0 or n_sub > 0) else None
    msgs: list[dict[str, Any]] = []
    n_exec = 0
    n_ctx = 0
    call_idx = 0

    for entry in record.get("entries") or []:
        if entry.get("type") != "message":
            continue
        m = entry.get("message") or {}
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            txt = _extract_text(content).strip()
            if txt:
                msgs.append({"role": "system", "content": txt})
        elif role == "user":
            txt = _extract_text(content)
            if txt.strip():
                msgs.append({"role": "user", "content": txt})
        elif role == "assistant":
            think_parts: list[str] = []
            text_parts: list[str] = []
            tcs: list[dict[str, Any]] = []
            if isinstance(content, list):
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "thinking":
                        th = str(blk.get("thinking") or "").strip()
                        if th:
                            think_parts.append(th)
                    elif bt == "text":
                        tx = str(blk.get("text") or "").strip()
                        if tx:
                            text_parts.append(tx)
                    elif bt in ("toolCall", "tool_use"):
                        tn = str(blk.get("name") or "")
                        args = blk.get("arguments")
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                args = {"code": args}
                        if not isinstance(args, dict):
                            args = {}
                        if remap_python_to_exec and tn == "python":
                            tn = "exec"
                            if "code" not in args:
                                code_val = args.get("script") or args.get("source") or ""
                                args = {"code": str(code_val)}
                        if tn == "exec":
                            n_exec += 1
                        elif tn == "context":
                            n_ctx += 1
                        call_idx += 1
                        tcs.append(
                            {
                                "id": str(blk.get("id") or f"call_{call_idx}"),
                                "type": "function",
                                "function": {"name": tn, "arguments": args},
                            }
                        )
            elif isinstance(content, str) and content.strip():
                text_parts.append(content.strip())
            if not (think_parts or text_parts or tcs):
                continue
            am: dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
            if think_parts:
                am["reasoning_content"] = "\n".join(think_parts)
            if tcs:
                am["tool_calls"] = tcs
            msgs.append(am)
        elif role == "toolResult":
            tn = str(m.get("toolName") or "exec")
            if remap_python_to_exec and tn == "python":
                tn = "exec"
            txt = _extract_text(content)
            msgs.append({"role": "tool", "name": tn, "content": txt})

    msgs = _sanitize_trace_messages(msgs) or []
    n_exec, n_ctx = _count_msg_tool_calls(msgs)
    if not msgs or (n_exec == 0 and n_ctx == 0):
        return None
    tools = _normalize_tools(record.get("tools_schema"), remap_python_to_exec=remap_python_to_exec)
    return msgs, tools, n_exec, n_ctx


def _count_msg_tool_calls(messages: Sequence[dict[str, Any]]) -> tuple[int, int]:
    """Count exact `exec` and `context` tool calls strictly across retained assistant messages."""
    n_exec = 0
    n_ctx = 0
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or ():
            name = str((tc.get("function") or {}).get("name") or "")
            if name == "exec":
                n_exec += 1
            elif name == "context":
                n_ctx += 1
    return n_exec, n_ctx


_TOOL_INVOKE_RE = re.compile(r"<\|content_invoke_tool_json\|>(\{.*?\})<\|end_message\|>", re.DOTALL)


def _count_token_span_tool_calls(tok: Any, ids: Sequence[int], mask: Sequence[bool]) -> tuple[int, int]:
    """Count exact `exec` and `context` calls strictly inside supervised (`mask=True`) token spans."""
    sup_ids = [tid for tid, keep in zip(ids, mask, strict=True) if keep]
    if not sup_ids:
        return 0, 0
    text = tok.decode(sup_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    n_exec = 0
    n_ctx = 0
    for m in _TOOL_INVOKE_RE.finditer(text):
        try:
            payload = json.loads(m.group(1))
        except Exception:
            continue
        name = str(payload.get("name") or "")
        if name == "exec":
            n_exec += 1
        elif name == "context":
            n_ctx += 1
    return n_exec, n_ctx


def _has_inkling_markers(tok: Any) -> bool:
    if not hasattr(tok, "convert_tokens_to_ids"):
        return False
    unk = getattr(tok, "unk_token_id", None)
    toks = (
        "<|message_model|>",
        "<|content_model_end_sampling|>",
        "<|message_system|>",
        "<|message_user|>",
        "<|message_tool|>",
    )
    ids: list[int] = []
    for name in toks:
        tid = tok.convert_tokens_to_ids(name)
        if not isinstance(tid, int) or tid < 0 or (unk is not None and tid == unk):
            return False
        ids.append(tid)
    return len(set(ids)) == len(toks)


def tokenize_multiturn_with_assistant_mask(
    tok: Any,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None,
    *,
    effort: float = 0.6,
    max_seq_len: int = 16384,
) -> tuple[tuple[int, ...], tuple[bool, ...], int, bool, int, int] | None:
    """Render Inkling native chat template and compute exact per-token assistant loss mask.

    Uses single-pass O(T) native special-token scanning when Inkling role markers are
    present in the tokenizer (bit-exact with prefix diffing), falling back to incremental
    turn-boundary prefix diffing for generic/mock tokenizers.
    Returns `(input_ids, loss_mask, n_asst_turns, truncated, n_exec_kept, n_ctx_kept)`
    where tool counts are recounted strictly over the retained supervised turns.
    """
    if _has_inkling_markers(tok):
        return _tokenize_by_inkling_markers(tok, messages, tools, effort=effort, max_seq_len=max_seq_len)

    full_ids: list[int] = []
    loss_mask: list[bool] = []
    msg_lens: list[int] = []
    kept_msgs: list[dict[str, Any]] = []
    n_asst = 0
    truncated = False

    def _render_prefix(sub_msgs: Sequence[dict[str, Any]]) -> list[int]:
        out = tok.apply_chat_template(
            list(sub_msgs),
            tools=list(tools) if tools else None,
            reasoning_effort=float(effort),
            tokenize=True,
            add_generation_prompt=False,
        )
        return list(out["input_ids"]) if not isinstance(out, list) else list(out)

    prev_ids: list[int] = []
    for idx in range(len(messages)):
        sub = messages[: idx + 1]
        cur_ids = _render_prefix(sub)
        if len(cur_ids) < len(prev_ids) or cur_ids[: len(prev_ids)] != prev_ids:
            # Template rewrote an earlier boundary (e.g. first message adds system header);
            # fall back to scanning Inkling special-token delimiters directly.
            return _tokenize_by_inkling_markers(tok, messages, tools, effort=effort, max_seq_len=max_seq_len)
        delta = cur_ids[len(prev_ids) :]
        is_asst = messages[idx].get("role") == "assistant"
        if len(full_ids) + len(delta) > max_seq_len:
            truncated = True
            break
        full_ids.extend(delta)
        loss_mask.extend([is_asst] * len(delta))
        msg_lens.append(len(delta))
        kept_msgs.append(messages[idx])
        if is_asst:
            n_asst += 1
        prev_ids = cur_ids

    if truncated:
        # Trim any trailing system/user/tool messages so truncated trajectories end cleanly
        # on the final completed assistant `<|content_model_end_sampling|>` turn.
        while kept_msgs and kept_msgs[-1].get("role") != "assistant":
            drop_n = msg_lens.pop()
            kept_msgs.pop()
            if drop_n > 0:
                del full_ids[-drop_n:]
                del loss_mask[-drop_n:]

    if n_asst == 0 or not any(loss_mask):
        return None
    n_exec_kept, n_ctx_kept = _count_msg_tool_calls(kept_msgs)
    return tuple(full_ids), tuple(loss_mask), n_asst, truncated, n_exec_kept, n_ctx_kept


def _tokenize_by_inkling_markers(
    tok: Any,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None,
    *,
    effort: float = 0.6,
    max_seq_len: int = 16384,
) -> tuple[tuple[int, ...], tuple[bool, ...], int, bool, int, int] | None:
    """Fallback exact assistant mask using Inkling-2-Mini native special tokens."""
    out = tok.apply_chat_template(
        list(messages),
        tools=list(tools) if tools else None,
        reasoning_effort=float(effort),
        tokenize=True,
        add_generation_prompt=False,
    )
    ids = list(out["input_ids"]) if not isinstance(out, list) else list(out)
    msg_model = int(tok.convert_tokens_to_ids("<|message_model|>"))
    end_samp = int(tok.convert_tokens_to_ids("<|content_model_end_sampling|>"))
    msg_sys = int(tok.convert_tokens_to_ids("<|message_system|>"))
    msg_user = int(tok.convert_tokens_to_ids("<|message_user|>"))
    msg_tool = int(tok.convert_tokens_to_ids("<|message_tool|>"))
    non_model = {msg_sys, msg_user, msg_tool}

    # Trim at a clean `<|content_model_end_sampling|>` boundary if over `max_seq_len`.
    truncated = False
    if len(ids) > max_seq_len:
        truncated = True
        cut = -1
        for i in range(max_seq_len - 1, -1, -1):
            if ids[i] == end_samp:
                cut = i + 1
                break
        if cut <= 0:
            return None
        ids = ids[:cut]

    mask: list[bool] = []
    in_asst = False
    n_asst = 0
    for tid in ids:
        if tid == msg_model:
            if not in_asst:
                n_asst += 1
            in_asst = True
            mask.append(True)
        elif tid in non_model:
            in_asst = False
            mask.append(False)
        elif tid == end_samp:
            mask.append(in_asst)
            in_asst = False
        else:
            mask.append(in_asst)

    if n_asst == 0 or not any(mask):
        return None
    n_exec_kept, n_ctx_kept = _count_token_span_tool_calls(tok, ids, mask)
    return tuple(ids), tuple(mask), n_asst, truncated, n_exec_kept, n_ctx_kept


def _build_late_turn_window(
    messages: Sequence[dict[str, Any]],
    *,
    anchor_idx: int,
    preceding_msgs: int = 2,
) -> list[dict[str, Any]]:
    """Build a clean turn-boundary continuation window anchored on a later `context`/`exec` turn."""
    head: list[dict[str, Any]] = []
    first_user_text = ""
    for m in messages:
        role = m.get("role")
        if role == "system" and not head:
            head.append(m)
        elif role == "user":
            first_user_text = str(m.get("content") or "").strip()
            break
    brief = first_user_text[:400].strip()
    if len(first_user_text) > 400:
        brief += " ..."
    bridge = (
        f"{brief}\n\n[Earlier workspace turns omitted; continue from the current tool state.]"
        if brief
        else "[Earlier workspace turns omitted; continue from the current tool state.]"
    )
    head.append({"role": "user", "content": bridge})
    start_idx = max(0, anchor_idx - preceding_msgs)
    # Never start a continuation slice directly on an orphaned `tool` result without its `assistant` call.
    while start_idx < anchor_idx and messages[start_idx].get("role") == "tool":
        start_idx += 1
    if start_idx == 0:
        return list(messages)
    return head + list(messages[start_idx:])


def load_piccosta_exec_sft_dataset(
    jsonl_paths: Iterable[pathlib.Path | str],
    tok: Any,
    *,
    min_reward: float = 0.99,
    effort: float = 0.6,
    max_seq_len: int = 16384,
    remap_python_to_exec: bool = True,
    exclude_patterns: Sequence[str] = DEFAULT_EXCLUDE_PATTERNS,
    max_examples: int | None = None,
    include_late_windows: bool = True,
    shuffle_seed: int | None = None,
) -> list[MultiTurnExecExample]:
    """Load deduplicated passing multi-turn `exec`/`context` traces excluding held-out seeds.

    Recounts `n_exec_calls` and `n_context_calls` strictly over retained supervised tokens.
    When a trace exceeds `max_seq_len` and `include_late_windows=True`, also extracts a
    clean turn-boundary continuation window around the first dropped `context` call (or a
    late `exec` call) so long-horizon context management is not wiped out by prefix truncation.
    """
    limit: int | None = int(max_examples) if (max_examples is not None and int(max_examples) > 0) else None
    seen_ids: set[str] = set()
    examples: list[MultiTurnExecExample] = []
    excl_re = re.compile("|".join(re.escape(p) for p in exclude_patterns), re.I) if exclude_patterns else None

    raw_records: list[dict[str, Any]] = []
    for path in jsonl_paths:
        p = pathlib.Path(path)
        if not p.exists():
            continue
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                tid = str(rec.get("trace_id") or "")
                if not tid or tid in seen_ids:
                    continue
                seen_ids.add(tid)
                pillar = str(rec.get("pillar") or "")
                arm = str(rec.get("arm") or "")
                rew = float(rec.get("reward") or 0.0)
                if rew < float(min_reward):
                    continue
                if excl_re is not None and excl_re.search(f"{tid} {pillar} {arm}"):
                    continue
                raw_records.append(rec)

    if shuffle_seed is not None and len(raw_records) > 1:
        rng = random.Random(int(shuffle_seed))
        # Stratify so rare context-compaction and subagent traces are guaranteed representation
        # (up to 25% of max_examples) rather than drowned out by plain exec traces.
        special = [r for r in raw_records if int(r.get("n_ctx") or 0) > 0 or int(r.get("n_subagent") or 0) > 0]
        regular = [r for r in raw_records if not (int(r.get("n_ctx") or 0) > 0 or int(r.get("n_subagent") or 0) > 0)]
        rng.shuffle(special)
        rng.shuffle(regular)
        if limit is not None and special:
            spec_cap = max(1, limit // 4)
            chosen_special = special[:spec_cap]
            leftover = special[spec_cap:] + regular
            rng.shuffle(leftover)
            raw_records = chosen_special + leftover
        else:
            raw_records = special + regular
            rng.shuffle(raw_records)

    for rec in raw_records:
        tid = str(rec.get("trace_id") or "")
        pillar = str(rec.get("pillar") or "")
        arm = str(rec.get("arm") or "")
        model = str(rec.get("model") or "")
        rew = float(rec.get("reward") or 0.0)
        parsed = parse_piccosta_trace(rec, remap_python_to_exec=remap_python_to_exec)
        if parsed is None:
            continue
        msgs, tools, n_exec_raw, n_ctx_raw = parsed
        tok_res = tokenize_multiturn_with_assistant_mask(
            tok, msgs, tools, effort=effort, max_seq_len=max_seq_len
        )
        prefix_ctx = 0
        prefix_trunc = True
        if tok_res is not None:
            ids, mask, n_asst, trunc, n_exec_kept, n_ctx_kept = tok_res
            prefix_ctx = n_ctx_kept
            prefix_trunc = trunc
            examples.append(
                MultiTurnExecExample(
                    trace_id=tid,
                    pillar=pillar,
                    arm=arm,
                    model=model,
                    reward=rew,
                    input_ids=ids,
                    loss_mask=mask,
                    n_assistant_turns=n_asst,
                    n_exec_calls=n_exec_kept,
                    n_context_calls=n_ctx_kept,
                    truncated=trunc,
                )
            )
            if limit is not None and len(examples) >= limit:
                return examples

        if include_late_windows and prefix_trunc:
            # Prefer anchoring on the first `context` call if any context call was truncated out;
            # otherwise anchor on a late `exec` turn in the second half of the trajectory.
            ctx_indices = [
                mi
                for mi, m in enumerate(msgs)
                if m.get("role") == "assistant"
                and any((tc.get("function") or {}).get("name") == "context" for tc in (m.get("tool_calls") or ()))
            ]
            anchor_idx: int | None = None
            suffix_tag = ""
            if n_ctx_raw > prefix_ctx and ctx_indices:
                anchor_idx = ctx_indices[0]
                suffix_tag = "#ctx_window"
            elif tok_res is None or n_exec_raw > (tok_res[4] if tok_res is not None else 0):
                exec_indices = [
                    mi
                    for mi, m in enumerate(msgs)
                    if m.get("role") == "assistant"
                    and any((tc.get("function") or {}).get("name") == "exec" for tc in (m.get("tool_calls") or ()))
                ]
                late_exec = [mi for mi in exec_indices if mi >= len(msgs) // 2]
                if late_exec:
                    anchor_idx = late_exec[0]
                    suffix_tag = "#tail_window"
            if anchor_idx is not None and anchor_idx > 1:
                win_msgs = _build_late_turn_window(msgs, anchor_idx=anchor_idx, preceding_msgs=2)
                win_res = tokenize_multiturn_with_assistant_mask(
                    tok, win_msgs, tools, effort=effort, max_seq_len=max_seq_len
                )
                if win_res is not None:
                    w_ids, w_mask, w_asst, w_trunc, w_exec, w_ctx = win_res
                    if w_exec > 0 or w_ctx > 0:
                        examples.append(
                            MultiTurnExecExample(
                                trace_id=f"{tid}{suffix_tag}",
                                pillar=pillar,
                                arm=arm,
                                model=model,
                                reward=rew,
                                input_ids=w_ids,
                                loss_mask=w_mask,
                                n_assistant_turns=w_asst,
                                n_exec_calls=w_exec,
                                n_context_calls=w_ctx,
                                truncated=w_trunc,
                            )
                        )
                        if limit is not None and len(examples) >= limit:
                            return examples
    return examples


def backward_multiturn_exec_ce(
    stage: Any,
    example: MultiTurnExecExample,
    *,
    forward_fn: Callable[[Any, list[int], list[list[int]]], torch.Tensor],
    capped_log_probs_fn: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
    weight: float = 1.0,
    chunk: int = 512,
    policy: str = "tool_agency_only",
    atlas_roles: dict[tuple[int, int], str] | None = None,
    host_optimizer: Any = None,
    protect_experts: Iterable[str | tuple[int, int]] = (),
    allowed_by_layer: dict[int, set[int]] | None = None,
    expert_rates_by_layer: dict[int, dict[int, float]] | None = None,
    freeze_shared: bool | None = None,
) -> dict[str, Any]:
    """Chunked exact pure-CE backward strictly over assistant tokens of a multi-turn trajectory.

    Matches `run_box12_exec.packed_forward(stage, prefix, completions)` and
    `run_box12_exec.capped_log_probs(hidden, unembed_weight, cap)` so `[T, V]` logits are
    never materialized in VRAM.
    """
    unembed = stage.unembed_weight() if callable(stage.unembed_weight) else stage.unembed_weight
    dev = unembed.device
    ids = list(example.input_ids)
    if len(ids) < 2:
        return {"ce_loss": 0.0, "n_sup_tokens": 0, "seq_len": len(ids)}

    # Next-token shift: `packed_forward(stage, ids[:1], [ids[1:]])` returns `[T-1, H]`
    # predictor states where row `t` predicts `ids[t + 1]`, supervised iff `loss_mask[t + 1]`.
    mask = torch.tensor(example.loss_mask[1:], dtype=torch.bool, device=dev)
    targets = torch.tensor(ids[1:], dtype=torch.long, device=dev)
    n_sup = int(mask.sum().item())
    if n_sup == 0:
        return {"ce_loss": 0.0, "n_sup_tokens": 0, "seq_len": len(ids)}

    hidden = forward_fn(stage, ids[:1], [ids[1:]])  # [T-1, H]
    if hidden.shape[0] != len(ids) - 1:
        raise ValueError(f"expected {len(ids) - 1} predictor states, got {tuple(hidden.shape)}")
    leaf = hidden.detach().requires_grad_(True)
    cap = float(stage.config.final_logit_cap)

    total_nll = 0.0
    for s in range(0, leaf.shape[0], chunk):
        e = min(leaf.shape[0], s + chunk)
        m_c = mask[s:e]
        if not bool(m_c.any()):
            continue
        idx = torch.nonzero(m_c, as_tuple=False).squeeze(-1)
        h_c = leaf[s:e].index_select(0, idx)
        t_c = targets[s:e].index_select(0, idx)
        lp = capped_log_probs_fn(h_c, unembed, cap).gather(1, t_c[:, None]).squeeze(1)
        nll = (-lp).sum()
        ((float(weight) / float(n_sup)) * nll).backward()
        total_nll += float(nll.detach().item())

    hidden.backward(leaf.grad)

    mask_stats: dict[str, int] = {}
    eff_policy = policy if (policy and policy != "none") else "all_non_harm"
    if allowed_by_layer is not None:
        allowed = allowed_by_layer
        eff_freeze_shared = bool(freeze_shared) if freeze_shared is not None else False
    else:
        allowed, eff_freeze_shared = resolve_allowed_experts(
            eff_policy, atlas_roles=atlas_roles, protect_experts=protect_experts
        )
    mask_stats = apply_expert_grad_mask(
        stage,
        allowed,
        freeze_shared=eff_freeze_shared,
        host_optimizer=host_optimizer,
        expert_rates_by_layer=expert_rates_by_layer,
    )

    return {
        "ce_loss": round(total_nll / float(n_sup), 6),
        "n_sup_tokens": n_sup,
        "seq_len": len(ids),
        "n_assistant_turns": example.n_assistant_turns,
        "n_exec_calls": example.n_exec_calls,
        "truncated": example.truncated,
        "expert_policy": eff_policy,
        **mask_stats,
    }

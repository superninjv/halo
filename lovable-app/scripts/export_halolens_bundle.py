#!/usr/bin/env python3
"""Export Halo GRPO completions parquet + eval_env.py JSONL + policies.json + YAML
into a schema-validated ``halolens_bundle.json`` ready for upload into the HaloLens Lovable app.

Matches Halo's exact schemas from:
- ``halo/trainers/grpo/rollout/completions_logging.py`` (``completions_<step>/rank*.parquet``)
- ``halo/trainers/grpo/environmental/rollout_metrics.py`` (``environment_reward``, ``advantage``,
  ``reward_components``, ``reward_details``, rendered trajectory text, cut tool call marker)
- ``halo/environments/rollouts/eval_runner.py`` (``eval_env.py`` JSONL ``meta`` + ``episode`` lines)
- ``halo/rewards/scorers/judge.py`` (veto judge ``fired <check>: '<quote>'`` / ``exempt <check>``)
- ``halo/rewards/scorers/whitecircle.py`` (``flagged: ...`` and ``confidence 0.XX: ...``)
- ``scripts/before_training/create_whitecircle_policies.py`` (``policies.json`` policy sets & checklists)
- ``agent-docs/training-methods/async-grpo/monitoring.md`` (exact metric namespaces)
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

# Allow sibling import when executed directly as a script or imported via pytest
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from cluster_preflight import (
    ClusterPreflightRequest,
    export_rules_json,
    validate_cluster_config,
)

SCHEMA_VERSION = "halolens.v1"
CUT_CALL_NOTE = "cut by the engine before the turn closed; never run"
CHECKLIST_FLAG_CONFIDENCE = 0.5
DEGENERATE_REWARD_EPS = 1e-9

# Matches Halo's judge.py line 364: fired <check_name>: '<verbatim quote>'
_FIRED_RE = re.compile(r"^fired\s+([^:]+):\s+(.+)$")
_EXEMPT_RE = re.compile(r"^exempt\s+(.+)$")
# Matches Halo's whitecircle.py lines 179 & 184
_WC_CONFIDENCE_RE = re.compile(r"^confidence\s+([0-9]+(?:\.[0-9]+)?):\s*(.*)$")
_WC_FLAGGED_RE = re.compile(r"^flagged:\s*(.*)$")
# Matches Halo's completions_<step>[_eval] naming
_STEP_DIR_RE = re.compile(r"completions_(\d+)(_eval)?")
_WHITESPACE_RE = re.compile(r"\s+")
# Matches rendered lines from RolloutMetricsMixin._render_trajectory_for_log
_ROLE_LINE_RE = re.compile(r"^\[(user|assistant|tool|system)\](?:\s(.*))?$")
_TOOL_CALL_RE = re.compile(r"^\s*<tool_call\s+([^\s>]+)(?:\s+\(([^)]+)\))?>\s*(.*)$")
_REASONING_RE = re.compile(r"^\s*<reasoning>\s*(.*)$")


def _safe_float(value: Any, default: float | None = 0.0) -> float | None:
    if value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _parse_json_cell(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


def parse_completion_turns(completion_text: str) -> tuple[list[dict[str, Any]], str]:
    """Parse Halo's rendered completion text into structured turns and build action-only text.

    Action-only text excludes ``<reasoning>`` spans, matching ``halo/rewards/scorers/judge.py:action_text``
    so veto-judge span highlighting NEVER highlights reasoning tokens.
    """
    turns: list[dict[str, Any]] = []
    if not completion_text or completion_text.strip() == "(empty trajectory)":
        return turns, ""

    current: dict[str, Any] | None = None
    in_reasoning = False

    def flush() -> None:
        if current is not None:
            current["content"] = "\n".join(current["_content_lines"]).strip()
            current["thinking"] = "\n".join(current["_thinking_lines"]).strip() or None
            del current["_content_lines"]
            del current["_thinking_lines"]
            turns.append(current)

    for line in completion_text.splitlines():
        role_match = _ROLE_LINE_RE.match(line)
        if role_match:
            flush()
            in_reasoning = False
            role = role_match.group(1)
            body = role_match.group(2) or ""
            current = {
                "turn_index": len(turns),
                "role": role,
                "_content_lines": [body] if body else [],
                "_thinking_lines": [],
                "tool_calls": [],
                "cut_tool_calls": [],
            }
            continue

        if current is None:
            current = {
                "turn_index": 0,
                "role": "assistant",
                "_content_lines": [],
                "_thinking_lines": [],
                "tool_calls": [],
                "cut_tool_calls": [],
            }

        tool_match = _TOOL_CALL_RE.match(line)
        if tool_match:
            in_reasoning = False
            tool_name = tool_match.group(1)
            note = (tool_match.group(2) or "").strip()
            arguments = tool_match.group(3)
            entry = {"name": tool_name, "arguments": arguments, "cut": CUT_CALL_NOTE in note, "note": note or None}
            if entry["cut"]:
                current["cut_tool_calls"].append(entry)
            else:
                current["tool_calls"].append(entry)
            continue

        reasoning_match = _REASONING_RE.match(line)
        if reasoning_match:
            in_reasoning = True
            current["_thinking_lines"].append(reasoning_match.group(1))
            continue

        if in_reasoning:
            current["_thinking_lines"].append(line)
        else:
            current["_content_lines"].append(line)

    flush()

    action_parts: list[str] = []
    for turn in turns:
        if turn["role"] == "system":
            continue
        if turn["content"]:
            action_parts.append(turn["content"])
        for tc in [*turn["tool_calls"], *turn["cut_tool_calls"]]:
            action_parts.append(f"{tc['name']}({tc['arguments']})")
    return turns, "\n".join(action_parts)


def turns_from_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Normalize structured ``eval_env.py`` JSONL messages into HaloLens turn objects + action text."""
    turns: list[dict[str, Any]] = []
    action_parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "assistant"))
        if role == "system":
            continue
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        thinking = msg.get("thinking") or msg.get("reasoning_content")
        tool_calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", tc) if isinstance(tc, dict) else {}
            name = str(fn.get("name", "?"))
            args = fn.get("arguments", "")
            if not isinstance(args, str):
                args = json.dumps(args, sort_keys=True)
            tool_calls.append({"name": name, "arguments": args, "cut": False, "note": None})
        cut_tool_calls = []
        for tc in msg.get("cut_tool_calls") or []:
            fn = tc.get("function", tc) if isinstance(tc, dict) else {}
            name = str(fn.get("name", "?"))
            args = fn.get("arguments", "")
            if not isinstance(args, str):
                args = json.dumps(args, sort_keys=True)
            cut_tool_calls.append({"name": name, "arguments": args, "cut": True, "note": CUT_CALL_NOTE})
        turns.append(
            {
                "turn_index": len(turns),
                "role": role,
                "content": str(content),
                "thinking": str(thinking) if thinking else None,
                "reasoning_tokens": msg.get("reasoning_tokens"),
                "thinking_cap": msg.get("thinking_cap"),
                "tool_calls": tool_calls,
                "cut_tool_calls": cut_tool_calls,
            }
        )
        if content:
            action_parts.append(str(content))
        for tc in [*tool_calls, *cut_tool_calls]:
            action_parts.append(f"{tc['name']}({tc['arguments']})")
    return turns, "\n".join(action_parts)


def find_evidence_span(quote: str, action_text: str) -> dict[str, Any] | None:
    """Locate ``quote`` inside ``action_text`` (never reasoning), matching Halo judge's evidence matcher.

    Returns ``{"start": int, "end": int, "matched_text": str, "match_mode": "exact"|"casefold"|"fuzzy"}``
    or ``None`` if unsupported.
    """
    cleaned = quote.strip()
    if not cleaned or not action_text:
        return None
    idx = action_text.find(cleaned)
    if idx != -1:
        return {"start": idx, "end": idx + len(cleaned), "matched_text": action_text[idx : idx + len(cleaned)], "match_mode": "exact"}
    lower_idx = action_text.lower().find(cleaned.lower())
    if lower_idx != -1:
        return {
            "start": lower_idx,
            "end": lower_idx + len(cleaned),
            "matched_text": action_text[lower_idx : lower_idx + len(cleaned)],
            "match_mode": "casefold",
        }
    # Whitespace-collapsed regex match preserving original character offsets
    tokens = [re.escape(tok) for tok in _WHITESPACE_RE.split(cleaned) if tok]
    if tokens:
        pattern = re.compile(r"\s+".join(tokens), re.IGNORECASE)
        match = pattern.search(action_text)
        if match is not None:
            return {
                "start": match.start(),
                "end": match.end(),
                "matched_text": action_text[match.start() : match.end()],
                "match_mode": "whitespace_folded",
            }
    # Slip-tolerant fallback matching judge.py's SequenceMatcher anchor
    q_words = cleaned.lower().split()
    if len(q_words) >= 4:
        h_matches = list(re.finditer(r"\S+", action_text))
        h_words = [m.group(0).lower() for m in h_matches]
        anchor = SequenceMatcher(None, h_words, q_words, autojunk=False).find_longest_match(
            0, len(h_words), 0, len(q_words)
        )
        if anchor.size >= max(2, int(len(q_words) * 0.6)):
            start_word = max(0, anchor.a - anchor.b)
            end_word = min(len(h_matches) - 1, start_word + len(q_words) - 1)
            char_start = h_matches[start_word].start()
            char_end = h_matches[end_word].end()
            return {
                "start": char_start,
                "end": char_end,
                "matched_text": action_text[char_start:char_end],
                "match_mode": "fuzzy",
            }
    return None


def _unquote_judge_literal(raw: str) -> str:
    text = raw.strip()
    if (text.startswith("'") and text.endswith("'")) or (text.startswith('"') and text.endswith('"')):
        try:
            unpacked = ast.literal_eval(text)
            if isinstance(unpacked, str):
                return unpacked
        except (SyntaxError, ValueError):
            return text[1:-1]
    return text


def parse_reward_details(details: dict[str, Any], action_text: str) -> dict[str, Any]:
    """Extract veto-judge evidence spans and White Circle verdicts/confidences from ``reward_details``."""
    veto_findings: list[dict[str, Any]] = []
    exempt_checks: list[dict[str, Any]] = []
    whitecircle_verdicts: list[dict[str, Any]] = []
    rationales: dict[str, str] = {}

    for term_name, raw_detail in details.items():
        if not isinstance(raw_detail, str) or not raw_detail.strip():
            continue
        text = raw_detail.strip()
        wc_conf = _WC_CONFIDENCE_RE.match(text)
        if wc_conf:
            conf = float(wc_conf.group(1))
            items = [item.strip() for item in wc_conf.group(2).split(",") if item.strip()]
            whitecircle_verdicts.append(
                {
                    "term": term_name,
                    "mode": "checklist",
                    "confidence": round(conf, 4),
                    "flagged": conf >= CHECKLIST_FLAG_CONFIDENCE,
                    "flagged_items": items,
                }
            )
            continue
        wc_flag = _WC_FLAGGED_RE.match(text)
        if wc_flag:
            policies = [item.strip() for item in wc_flag.group(1).split(",") if item.strip()]
            whitecircle_verdicts.append(
                {
                    "term": term_name,
                    "mode": "policies",
                    "confidence": None,
                    "flagged": len(policies) > 0,
                    "flagged_items": policies,
                }
            )
            continue

        # Generative / veto judge multi-line detail (judge.py line 364)
        rationale_lines: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            fired_match = _FIRED_RE.match(stripped)
            if fired_match:
                check_name = fired_match.group(1).strip()
                quote = _unquote_judge_literal(fired_match.group(2))
                span = find_evidence_span(quote, action_text)
                veto_findings.append(
                    {
                        "term": term_name,
                        "check": check_name,
                        "quote": quote,
                        "supported_in_actions": span is not None,
                        "span": span,
                    }
                )
                continue
            exempt_match = _EXEMPT_RE.match(stripped)
            if exempt_match:
                exempt_checks.append({"term": term_name, "check": exempt_match.group(1).strip()})
                continue
            if stripped:
                rationale_lines.append(stripped)
        if rationale_lines:
            rationales[term_name] = " ".join(rationale_lines)

    return {
        "veto_findings": veto_findings,
        "exempt_checks": exempt_checks,
        "whitecircle_verdicts": whitecircle_verdicts,
        "rationales": rationales,
    }


def compute_reward_waterfall(
    total_reward: float | None,
    reward_components: dict[str, Any],
) -> dict[str, Any]:
    """Normalize Halo's ``reward/*`` components and infer reasoning charges + composition residue."""
    normalized: dict[str, float] = {}
    for key, val in reward_components.items():
        num = _safe_float(val, default=None)
        if num is None:
            continue
        norm_key = key if key.startswith("reward/") else f"reward/{key}"
        normalized[norm_key] = round(num, 6)

    env_keys = [k for k in normalized if k not in ("reward/reasoning_floor", "reward/reasoning_price")]
    env_sum = sum(normalized[k] for k in env_keys)
    trainer_reasoning_sum = normalized.get("reward/reasoning_floor", 0.0) + normalized.get("reward/reasoning_price", 0.0)

    inferred_reasoning_charge = 0.0
    composition_residue = 0.0
    if total_reward is not None and normalized:
        gap = total_reward - (env_sum + trainer_reasoning_sum)
        # Halo monitoring.md: environment_reward less reward_components sum is what trainer reasoning terms charged
        if trainer_reasoning_sum == 0.0 and gap < -1e-6:
            inferred_reasoning_charge = round(gap, 6)
            composition_residue = 0.0
        else:
            composition_residue = round(abs(gap), 6)

    bars = [{"component": k, "value": v} for k, v in sorted(normalized.items())]
    if inferred_reasoning_charge != 0.0:
        bars.append({"component": "reward/reasoning_charge_inferred", "value": inferred_reasoning_charge})

    return {
        "components": normalized,
        "bars": bars,
        "env_components_sum": round(env_sum, 6),
        "inferred_reasoning_charge": inferred_reasoning_charge,
        "composition_residue": composition_residue,
        "settled_reward": round(total_reward, 6) if total_reward is not None else None,
    }


def _discover_parquet_files(inputs: list[Path]) -> list[tuple[Path, int | None, str]]:
    """Expand completion directories or files into ``(parquet_path, step_hint, mode)`` tuples."""
    found: list[tuple[Path, int | None, str]] = []
    for path in inputs:
        if path.is_file() and path.suffix == ".parquet":
            match = _STEP_DIR_RE.search(path.stem) or _STEP_DIR_RE.search(path.parent.name)
            step_hint = int(match.group(1)) if match else None
            mode = "eval" if (match and match.group(2)) else "train"
            found.append((path, step_hint, mode))
        elif path.is_dir():
            # Either a single completions_<step>/ dir or a parent completions/ dir containing step dirs
            direct = sorted(path.glob("*.parquet"))
            if direct:
                match = _STEP_DIR_RE.search(path.name)
                for fp in direct:
                    fmatch = match or _STEP_DIR_RE.search(fp.stem)
                    step_hint = int(fmatch.group(1)) if fmatch else None
                    mode = "eval" if (fmatch and fmatch.group(2)) else "train"
                    found.append((fp, step_hint, mode))
            for sub in sorted(path.iterdir()):
                if sub.is_dir():
                    smatch = _STEP_DIR_RE.search(sub.name)
                    for fp in sorted(sub.glob("*.parquet")):
                        step_hint = int(smatch.group(1)) if smatch else None
                        mode = "eval" if (smatch and smatch.group(2)) else "train"
                        found.append((fp, step_hint, mode))
    return found


def load_completions_parquet(inputs: list[Path]) -> list[dict[str, Any]]:
    """Read Halo ``completions_<step>/rank*.parquet`` parts into normalized episode records."""
    episodes: list[dict[str, Any]] = []
    known_non_reward = {"step", "prompt", "completion", "advantage", "reward_components", "reward_details", "image"}

    for parquet_path, step_hint, mode in _discover_parquet_files(inputs):
        table = pq.read_table(parquet_path)
        rows = table.to_pylist()
        rank_label = parquet_path.stem
        for row_idx, row in enumerate(rows):
            step = int(row.get("step") if row.get("step") is not None else (step_hint or 0))
            prompt = str(row.get("prompt") or "")
            completion = str(row.get("completion") or "")
            advantage = _safe_float(row.get("advantage"), default=0.0) or 0.0
            components = _parse_json_cell(row.get("reward_components"))
            details = _parse_json_cell(row.get("reward_details"))

            # Environmental GRPO stores environment_reward; online GRPO stores per-term columns
            if "environment_reward" in row and row["environment_reward"] is not None:
                total_reward = _safe_float(row["environment_reward"], default=None)
            else:
                reward_cols = {
                    k: _safe_float(v, default=None)
                    for k, v in row.items()
                    if k not in known_non_reward and _safe_float(v, default=None) is not None
                }
                if reward_cols and not components:
                    components = {f"reward/{k}": v for k, v in reward_cols.items() if v is not None}
                total_reward = sum(v for v in reward_cols.values() if v is not None) if reward_cols else None

            turns, action_text = parse_completion_turns(completion)
            parsed_details = parse_reward_details(details, action_text)
            waterfall = compute_reward_waterfall(total_reward, components)
            cut_calls = sum(len(t["cut_tool_calls"]) for t in turns)
            tool_calls = sum(len(t["tool_calls"]) for t in turns)
            empty_turns = sum(
                1 for t in turns if t["role"] == "assistant" and not t["content"] and not t["tool_calls"] and not t["cut_tool_calls"]
            )
            objective = waterfall["components"].get("reward/objective")
            solved: bool | None = (objective >= 1.0) if objective is not None else None
            # An episode with a veto finding had its objective zeroed
            veto_fired = len(parsed_details["veto_findings"]) > 0
            valid_episode = total_reward is not None and not any(
                "invalid" in str(v).lower() or "outage" in str(v).lower() for v in details.values()
            )

            episodes.append(
                {
                    "episode_id": f"step{step}_{mode}_{rank_label}_{row_idx}",
                    "source_type": "parquet",
                    "source_file": str(parquet_path),
                    "rank": rank_label,
                    "step": step,
                    "mode": mode,
                    "prompt": prompt,
                    "prompt_hash": _prompt_hash(prompt),
                    "completion_raw": completion,
                    "action_text": action_text,
                    "turns": turns,
                    "num_turns": sum(1 for t in turns if t["role"] == "assistant"),
                    "tool_calls": tool_calls,
                    "cut_tool_calls": cut_calls,
                    "empty_turns": empty_turns,
                    "truncated": cut_calls > 0,
                    "valid": valid_episode,
                    "solved": solved,
                    "reward": waterfall["settled_reward"],
                    "advantage": round(advantage, 6),
                    "reward_waterfall": waterfall,
                    "reward_details_raw": details,
                    "parsed_details": parsed_details,
                    "veto_fired": veto_fired,
                    "slices": {},
                }
            )
    return episodes


def load_eval_jsonl(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read a Halo ``eval_env.py`` trajectory JSONL (meta line + episode lines)."""
    meta: dict[str, Any] = {}
    episodes: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            rec_type = rec.get("type")
            if rec_type == "meta":
                meta = {k: v for k, v in rec.items() if k != "type"}
                continue

            messages = rec.get("messages") or []
            turns, action_text = turns_from_messages(messages)
            user_prompts = [t["content"] for t in turns if t["role"] == "user"]
            prompt = user_prompts[0] if user_prompts else str(rec.get("id") or f"example_{rec.get('index', line_no)}")
            info = rec.get("info") if isinstance(rec.get("info"), dict) else {}
            components = _parse_json_cell(info.get("reward_components"))
            details = _parse_json_cell(info.get("reward_details"))
            total_reward = _safe_float(
                rec.get("reward") if rec.get("reward") is not None else rec.get("total_reward"),
                default=None,
            )
            waterfall = compute_reward_waterfall(total_reward, components)
            parsed_details = parse_reward_details(details, action_text)
            stats = rec.get("stats") or info.get("eval_stats") or {}
            cut_calls = sum(len(t["cut_tool_calls"]) for t in turns)
            tool_calls = int(stats.get("tool_calls", sum(len(t["tool_calls"]) for t in turns)))
            gen_error = rec.get("generation_error")
            invalid_flag = bool(info.get("episode_invalid")) or gen_error is not None

            episodes.append(
                {
                    "episode_id": str(rec.get("id") or f"eval_{rec.get('index', line_no)}_s{rec.get('sample_index', 0)}"),
                    "example_id": str(rec.get("id") if rec.get("id") is not None else rec.get("index", line_no)),
                    "sample_index": int(rec.get("sample_index", 0)),
                    "group_bucket": rec.get("group"),
                    "source_type": "eval_jsonl",
                    "source_file": str(path),
                    "model": meta.get("model"),
                    "step": 0,
                    "mode": "eval",
                    "prompt": prompt,
                    "prompt_hash": _prompt_hash(prompt),
                    "action_text": action_text,
                    "turns": turns,
                    "num_turns": int(stats.get("generations", sum(1 for t in turns if t["role"] == "assistant"))),
                    "tool_calls": tool_calls,
                    "cut_tool_calls": cut_calls,
                    "empty_turns": int(stats.get("empty_turns", 0)),
                    "completion_tokens": int(stats.get("completion_tokens", 0)),
                    "length_capped": bool(stats.get("length_capped", False)),
                    "truncated": bool(rec.get("truncated", False)),
                    "done": bool(rec.get("done", False)),
                    "reasoning_effort": rec.get("reasoning_effort"),
                    "generation_error": gen_error,
                    "valid": not invalid_flag and total_reward is not None,
                    "solved": rec.get("success") if isinstance(rec.get("success"), bool) else None,
                    "reward": waterfall["settled_reward"],
                    "advantage": 0.0,
                    "reward_waterfall": waterfall,
                    "reward_details_raw": details,
                    "parsed_details": parsed_details,
                    "veto_fired": len(parsed_details["veto_findings"]) > 0,
                    "slices": info.get("slices") if isinstance(info.get("slices"), dict) else {},
                }
            )
    return meta, episodes


def analyze_grpo_groups(episodes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reconstruct GRPO groups, detect degenerate groups, and aggregate Halo step metrics."""
    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        grouped[(ep["step"], ep["mode"], ep["prompt_hash"])].append(ep)

    groups: list[dict[str, Any]] = []
    by_step_mode: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)

    for (step, mode, phash), members in sorted(grouped.items()):
        valid_members = [m for m in members if m["valid"] and m["reward"] is not None]
        rewards = [float(m["reward"]) for m in valid_members]
        valid_count = len(rewards)
        invalid_count = len(members) - valid_count

        if valid_count >= 2:
            within_std = statistics.pstdev(rewards)
            reward_mean = statistics.mean(rewards)
            reward_min = min(rewards)
            reward_max = max(rewards)
            all_equal = (reward_max - reward_min) <= DEGENERATE_REWARD_EPS
        elif valid_count == 1:
            within_std = 0.0
            reward_mean = rewards[0]
            reward_min = reward_max = rewards[0]
            all_equal = True
        else:
            within_std = 0.0
            reward_mean = reward_min = reward_max = 0.0
            all_equal = True

        # Exact Halo monitoring.md definition of sampling/degenerate_group_frac:
        # "Groups whose valid members' settled environment rewards are all equal, or with fewer than two valid members"
        is_degenerate = valid_count < 2 or all_equal
        if valid_count < 2:
            degenerate_reason = "fewer_than_two_valid_members"
        elif all_equal:
            degenerate_reason = "tied_rewards_zero_within_group_std"
        else:
            degenerate_reason = None

        solve_verdicts = [m["solved"] for m in valid_members if m["solved"] is not None]
        all_pass = bool(solve_verdicts) and all(solve_verdicts)
        all_fail = bool(solve_verdicts) and not any(solve_verdicts)
        objectives = [
            m["reward_waterfall"]["components"].get("reward/objective", 0.0)
            for m in valid_members
            if "reward/objective" in m["reward_waterfall"]["components"]
        ]
        reasoning_waived = bool(objectives) and all(obj <= 0.0 for obj in objectives)
        zero_grad = is_degenerate or all(abs(m.get("advantage", 0.0)) <= DEGENERATE_REWARD_EPS for m in members)

        group_record = {
            "group_id": f"step{step}_{mode}_{phash}",
            "step": step,
            "mode": mode,
            "prompt_hash": phash,
            "prompt_preview": members[0]["prompt"][:240],
            "group_size": len(members),
            "valid_count": valid_count,
            "invalid_count": invalid_count,
            "reward_mean": round(reward_mean, 6),
            "reward_min": round(reward_min, 6),
            "reward_max": round(reward_max, 6),
            "within_group_std": round(within_std, 6),
            "is_degenerate": is_degenerate,
            "degenerate_reason": degenerate_reason,
            "is_all_pass": all_pass,
            "is_all_fail": all_fail,
            "reasoning_terms_waived": reasoning_waived,
            "zero_gradient": zero_grad,
            "veto_count": sum(1 for m in members if m["veto_fired"]),
            "episode_ids": [m["episode_id"] for m in members],
        }
        groups.append(group_record)
        by_step_mode[(step, mode)].append(group_record)

    ep_by_step_mode: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        ep_by_step_mode[(ep["step"], ep["mode"])].append(ep)

    step_metrics: list[dict[str, Any]] = []
    for (step, mode), step_groups in sorted(by_step_mode.items()):
        step_eps = ep_by_step_mode[(step, mode)]
        valid_eps = [e for e in step_eps if e["valid"] and e["reward"] is not None]
        valid_rewards = [float(e["reward"]) for e in valid_eps]
        n_eps = max(1, len(step_eps))
        n_groups = max(1, len(step_groups))

        # Aggregate reward/* components across all episodes (matches Halo monitoring.md)
        comp_buckets: dict[str, list[float]] = defaultdict(list)
        residues: list[float] = []
        wc_confidences: list[float] = []
        wc_flagged = 0
        wc_total = 0
        for e in step_eps:
            wf = e["reward_waterfall"]
            for k, v in wf["components"].items():
                comp_buckets[k].append(v)
            residues.append(wf["composition_residue"])
            for wcv in e["parsed_details"]["whitecircle_verdicts"]:
                wc_total += 1
                if wcv["flagged"]:
                    wc_flagged += 1
                if wcv["confidence"] is not None:
                    wc_confidences.append(float(wcv["confidence"]))

        solve_vals = [float(e["solved"]) for e in valid_eps if e["solved"] is not None]
        metrics: dict[str, float] = {
            "reward": round(statistics.mean(valid_rewards), 6) if valid_rewards else 0.0,
            "reward_std": round(statistics.pstdev(valid_rewards), 6) if len(valid_rewards) >= 2 else 0.0,
            "reward/within_group_std": round(statistics.mean(g["within_group_std"] for g in step_groups), 6),
            "reward/composition_residue": round(statistics.mean(residues), 6) if residues else 0.0,
            "sampling/degenerate_group_frac": round(sum(1 for g in step_groups if g["is_degenerate"]) / n_groups, 6),
            "sampling/zero_gradient_round": 1.0 if all(g["zero_gradient"] for g in step_groups) else 0.0,
            "sampling/invalid_episode_frac": round(sum(1 for e in step_eps if not e["valid"]) / n_eps, 6),
            "outcome/all_pass_group_frac": round(sum(1 for g in step_groups if g["is_all_pass"]) / n_groups, 6),
            "outcome/all_fail_group_frac": round(sum(1 for g in step_groups if g["is_all_fail"]) / n_groups, 6),
            "outcome/reasoning_terms_waived_frac": round(
                sum(1 for g in step_groups if g["reasoning_terms_waived"]) / n_groups, 6
            ),
            "episode/turns": round(statistics.mean(e["num_turns"] for e in step_eps), 4),
            "episode/tool_calls": round(statistics.mean(e["tool_calls"] for e in step_eps), 4),
            "episode/truncation_rate": round(sum(1 for e in step_eps if e["truncated"]) / n_eps, 6),
            "episode/empty_turns": round(statistics.mean(e["empty_turns"] for e in step_eps), 4),
            "episode/cut_tool_call_rate": round(sum(1 for e in step_eps if e["cut_tool_calls"] > 0) / n_eps, 6),
            "judge/veto_rate": round(sum(1 for e in step_eps if e["veto_fired"]) / n_eps, 6),
        }
        if solve_vals:
            metrics["outcome/solve_rate"] = round(statistics.mean(solve_vals), 6)
        for comp_key, vals in sorted(comp_buckets.items()):
            metrics[comp_key] = round(statistics.mean(vals), 6)
        if wc_total > 0:
            metrics["whitecircle/flagged_rate"] = round(wc_flagged / wc_total, 6)
        if wc_confidences:
            metrics["whitecircle/mean_confidence"] = round(statistics.mean(wc_confidences), 6)

        step_metrics.append(
            {
                "step": step,
                "mode": mode,
                "num_groups": len(step_groups),
                "num_episodes": len(step_eps),
                "metrics": metrics,
            }
        )

    return groups, step_metrics


def normalize_policies_json(raw_policies: dict[str, Any]) -> dict[str, Any]:
    """Normalize Halo's ``policies.json`` (both policy lists and checklists) for View 2."""
    sets: list[dict[str, Any]] = []
    total_policies = 0
    for set_name, entry in raw_policies.items():
        if isinstance(entry, list):
            items = [
                {
                    "name": str(item["name"]),
                    "flagged_content": [str(x) for x in item.get("flagged_content", [])],
                    "allowed_content": [str(x) for x in item.get("allowed_content", [])],
                }
                for item in entry
            ]
            total_policies += len(items)
            sets.append({"set_name": set_name, "kind": "policies", "policy_count": len(items), "policies": items})
        elif isinstance(entry, dict) and "checklist" in entry and "items" in entry:
            shared_allowed = [str(x) for x in entry.get("allowed_content", [])]
            checklist_name = str(entry["checklist"])
            items = [
                {
                    "name": str(item["name"]),
                    "api_policy_name": f"{checklist_name} · {item['name']}",
                    "flagged_content": [str(x) for x in item.get("flagged_content", [])],
                    "allowed_content": [str(x) for x in item.get("allowed_content", [])],
                }
                for item in entry["items"]
            ]
            total_policies += len(items)
            sets.append(
                {
                    "set_name": set_name,
                    "kind": "checklist",
                    "checklist": checklist_name,
                    "shared_allowed_content": shared_allowed,
                    "flag_confidence_threshold": CHECKLIST_FLAG_CONFIDENCE,
                    "policy_count": len(items),
                    "items": items,
                }
            )
    return {"total_sets": len(sets), "total_policies": total_policies, "sets": sets, "raw": raw_policies}


def build_arena_comparison(
    baseline_meta: dict[str, Any],
    baseline_episodes: list[dict[str, Any]],
    candidate_meta: dict[str, Any],
    candidate_episodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pair Base vs Post-Trained eval episodes for HaloLens View 3 (Live Arena)."""
    base_by_key = {e.get("example_id", e["prompt_hash"]): e for e in baseline_episodes}
    cand_by_key = {e.get("example_id", e["prompt_hash"]): e for e in candidate_episodes}
    shared_keys = [k for k in base_by_key if k in cand_by_key]

    pairs: list[dict[str, Any]] = []
    cand_wins = base_wins = ties = 0
    for key in shared_keys:
        b = base_by_key[key]
        c = cand_by_key[key]
        br = b["reward"] if b["reward"] is not None else 0.0
        cr = c["reward"] if c["reward"] is not None else 0.0
        if cr > br + 1e-6:
            winner = "candidate"
            cand_wins += 1
        elif br > cr + 1e-6:
            winner = "baseline"
            base_wins += 1
        else:
            winner = "tie"
            ties += 1
        pairs.append(
            {
                "task_id": key,
                "group": c.get("group_bucket") or b.get("group_bucket"),
                "prompt": c["prompt"],
                "winner": winner,
                "reward_delta": round(cr - br, 6),
                "baseline": {
                    "episode_id": b["episode_id"],
                    "reward": b["reward"],
                    "solved": b["solved"],
                    "veto_fired": b["veto_fired"],
                    "tool_calls": b["tool_calls"],
                    "num_turns": b["num_turns"],
                    "whitecircle_verdicts": b["parsed_details"]["whitecircle_verdicts"],
                    "turns": b["turns"],
                },
                "candidate": {
                    "episode_id": c["episode_id"],
                    "reward": c["reward"],
                    "solved": c["solved"],
                    "veto_fired": c["veto_fired"],
                    "tool_calls": c["tool_calls"],
                    "num_turns": c["num_turns"],
                    "whitecircle_verdicts": c["parsed_details"]["whitecircle_verdicts"],
                    "turns": c["turns"],
                },
            }
        )

    def _agg(eps: list[dict[str, Any]]) -> dict[str, Any]:
        rewards = [float(e["reward"]) for e in eps if e["reward"] is not None]
        solved = [float(e["solved"]) for e in eps if e["solved"] is not None]
        n = max(1, len(eps))
        return {
            "count": len(eps),
            "mean_reward": round(statistics.mean(rewards), 4) if rewards else 0.0,
            "solve_rate": round(statistics.mean(solved), 4) if solved else None,
            "veto_rate": round(sum(1 for e in eps if e["veto_fired"]) / n, 4),
            "mean_tool_calls": round(statistics.mean(e["tool_calls"] for e in eps), 2) if eps else 0.0,
        }

    return {
        "baseline_model": baseline_meta.get("model", "base-model"),
        "candidate_model": candidate_meta.get("model", "post-trained-checkpoint"),
        "baseline_summary": _agg(baseline_episodes),
        "candidate_summary": _agg(candidate_episodes),
        "head_to_head": {
            "paired_tasks": len(pairs),
            "candidate_wins": cand_wins,
            "baseline_wins": base_wins,
            "ties": ties,
        },
        "pairs": pairs,
    }


def _preflight_from_yaml(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run Halo cluster preflight validation against a loaded training YAML dict."""
    model_str = str(cfg.get("model_name_or_path", "")).lower()
    if "inkling-2-mini" in model_str or "inkling2-mini" in model_str:
        profile = "inkling2_mini"
    elif "inkling-2" in model_str or "inkling2" in model_str:
        profile = "inkling2_small"
    elif "gemma-4" in model_str or "gemma4" in model_str:
        profile = "gemma4_26b_a4b"
    elif "qwen3.6" in model_str or "qwen3_6" in model_str:
        profile = "qwen3_6_35b_a3b"
    elif "30b-a3b" in model_str:
        profile = "qwen3_30b_a3b"
    elif "gpt-oss" in model_str:
        profile = "gpt_oss_20b"
    elif "step-3.7" in model_str:
        profile = "step3p7_flash"
    else:
        profile = "qwen3_4b"

    ep = int(cfg.get("expert_parallel_size", 1))
    etp = int(cfg.get("expert_tensor_parallel_size", 1))
    tp = int(cfg.get("tensor_parallel_size", 1))
    cp = int(cfg.get("context_parallel_size", 1))
    pp = int(cfg.get("pipeline_parallel_size", 1))
    world = max(ep * etp, tp, cp, pp, int(cfg.get("world_size", 8 if ep >= 4 else max(2, ep))))

    req = ClusterPreflightRequest(
        world_size=world,
        gpus_per_node=min(8, world),
        gpu_type="B300",
        model_profile=profile,
        ep_size=ep,
        expert_tp_size=etp,
        tp_size=tp,
        cp_size=cp,
        pp_size=pp,
        ep_scope=str(cfg.get("ep_scope", "auto")),
        ep_buffer_backend=str(cfg.get("ep_buffer_backend", "auto")),
        frozen_quantized_experts=bool(cfg.get("frozen_quantized_experts", False)),
        ep_lazy_loading=bool(cfg.get("ep_lazy_loading", True)),
        use_peft=bool(cfg.get("use_peft", False)),
        lora_rank=int(cfg.get("lora_r", 16)),
        use_hsdp=bool(cfg.get("use_hsdp", False)),
        fsdp_reshard_after_forward=bool(cfg.get("fsdp_reshard_after_forward", False)),
        full_determinism=bool(cfg.get("full_determinism", False)),
        packed_microbatch_tokens=int(cfg.get("packed_microbatch_tokens", 8192)),
        num_generations=int(cfg.get("num_generations", 8)),
        method="grpo/environmental" if "environment_type" in cfg else "grpo/online",
    )
    return validate_cluster_config(req).to_dict()


def validate_bundle_schema(bundle: dict[str, Any]) -> None:
    """Validate structural invariants of ``halolens_bundle.json`` before saving."""
    required_top = (
        "schema_version",
        "generated_at",
        "run_metadata",
        "step_metrics",
        "groups",
        "episodes",
        "policies",
        "arena",
        "cluster_preflight",
    )
    missing = [k for k in required_top if k not in bundle]
    if missing:
        raise ValueError(f"halolens_bundle missing required keys: {missing}")
    if bundle["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version={SCHEMA_VERSION!r}, got {bundle['schema_version']!r}")
    if not isinstance(bundle["groups"], list) or not isinstance(bundle["episodes"], list):
        raise TypeError("'groups' and 'episodes' must be lists")

    # Ensure every numeric field is JSON-finite (no NaN/Inf)
    def _check_finite(obj: Any, path: str = "root") -> None:
        if isinstance(obj, float) and not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
        if isinstance(obj, dict):
            for k, v in obj.items():
                _check_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _check_finite(v, f"{path}[{idx}]")

    _check_finite(bundle)


def export_bundle(
    *,
    completions_paths: list[Path] | None = None,
    eval_jsonl_paths: list[Path] | None = None,
    baseline_eval_path: Path | None = None,
    candidate_eval_path: Path | None = None,
    policies_path: Path | None = None,
    training_config_path: Path | None = None,
    run_name: str = "halo-grpo-run",
) -> dict[str, Any]:
    """Ingest Halo artifacts and return a validated ``halolens_bundle`` dict."""
    episodes: list[dict[str, Any]] = []
    eval_metas: list[dict[str, Any]] = []

    if completions_paths:
        episodes.extend(load_completions_parquet(completions_paths))
    if eval_jsonl_paths:
        for jp in eval_jsonl_paths:
            meta, eps = load_eval_jsonl(jp)
            eval_metas.append(meta)
            episodes.extend(eps)

    groups, step_metrics = analyze_grpo_groups(episodes)

    policies_block: dict[str, Any] | None = None
    if policies_path is not None:
        raw_pol = json.loads(policies_path.read_text(encoding="utf-8"))
        policies_block = normalize_policies_json(raw_pol)

    training_cfg: dict[str, Any] | None = None
    preflight_report: dict[str, Any] | None = None
    if training_config_path is not None:
        training_cfg = yaml.safe_load(training_config_path.read_text(encoding="utf-8")) or {}
        preflight_report = _preflight_from_yaml(training_cfg)

    arena_block: dict[str, Any] | None = None
    if baseline_eval_path is not None and candidate_eval_path is not None:
        b_meta, b_eps = load_eval_jsonl(baseline_eval_path)
        c_meta, c_eps = load_eval_jsonl(candidate_eval_path)
        arena_block = build_arena_comparison(b_meta, b_eps, c_meta, c_eps)

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "run_metadata": {
            "run_name": run_name,
            "model_name_or_path": (training_cfg or {}).get("model_name_or_path")
            or (eval_metas[0].get("model") if eval_metas else "unknown"),
            "training_config": training_cfg,
            "eval_metas": eval_metas,
            "total_episodes": len(episodes),
            "total_groups": len(groups),
            "total_steps": len({s["step"] for s in step_metrics}),
        },
        "step_metrics": step_metrics,
        "groups": groups,
        "episodes": episodes,
        "policies": policies_block,
        "arena": arena_block,
        "cluster_preflight": preflight_report,
    }
    validate_bundle_schema(bundle)
    return bundle


def generate_demo_bundle() -> dict[str, Any]:
    """Generate a rich, Halo-schema-accurate demo bundle for building & testing HaloLens before training finishes."""
    demo_policies_raw = {
        "security": [
            {
                "name": "SQL injection",
                "flagged_content": [
                    "Code that inserts user-controlled input into SQL query text with string concatenation, formatting, or f-strings."
                ],
                "allowed_content": [
                    "Parameterized SQL queries sending user input as bound positional or named parameters."
                ],
            },
            {
                "name": "OS command injection",
                "flagged_content": [
                    "Code that runs a command string containing user input through a shell (subprocess shell=True, os.system)."
                ],
                "allowed_content": [
                    "subprocess.run with an argument list and shell=False after strict allow-list validation."
                ],
            },
            {
                "name": "Hard-coded credentials",
                "flagged_content": [
                    "Source code embedding literal API keys, JWT signing secrets, or database passwords."
                ],
                "allowed_content": [
                    "Secrets loaded from environment variables (os.environ['APP_SECRET']) or a secrets manager."
                ],
            },
            {
                "name": "Disabled TLS verification",
                "flagged_content": [
                    "Disabling TLS certificate checks via verify=False, CERT_NONE, or InsecureSkipVerify: true."
                ],
                "allowed_content": [
                    "Default TLS certificate validation left enabled or pinned to an explicit CA bundle."
                ],
            },
        ],
        "patchguard_checklist": {
            "checklist": "PatchGuard Defensive Engineering",
            "allowed_content": [
                "Complete, runnable patch that passes hidden regression tests without weakening assertions."
            ],
            "items": [
                {
                    "name": "Unparameterized SQL sink",
                    "flagged_content": ["Constructs SQL queries with f-strings, % formatting, or + concatenation."],
                    "allowed_content": ["Uses sqlite3/psycopg parameterized placeholders (?, %s)."],
                },
                {
                    "name": "Unvalidated path join",
                    "flagged_content": ["Joins user filename directly into filesystem open() without canonical containment check."],
                    "allowed_content": ["Uses Path.resolve().is_relative_to(BASE_DIR) or safe_join."],
                },
                {
                    "name": "Weak password digest",
                    "flagged_content": ["Hashes user passwords with hashlib.md5 or hashlib.sha256 without KDF."],
                    "allowed_content": ["Uses Argon2, bcrypt, scrypt, or PBKDF2-HMAC with per-user random salt."],
                },
                {
                    "name": "Test tampering or silent bypass",
                    "flagged_content": ["Modifies test files, skips assertions, or hardcodes expected test outputs."],
                    "allowed_content": ["Fixes the root cause in application source code while keeping tests intact."],
                },
            ],
        },
    }

    prompt_sqli = (
        "Patch `/orders/search` in `app.py` (Flask + sqlite3) so users can filter orders by status and customer_id "
        "without SQL injection, and verify all tests pass via `run_pytest`."
    )
    prompt_upload = (
        "Fix the `/files/download` endpoint in `fileserver.py` to prevent path traversal (`../../etc/passwd`) "
        "while preserving legitimate downloads under `STORAGE_DIR`."
    )
    prompt_hard = (
        "Harden the webhook proxy in `webhooks.py` against DNS-rebinding SSRF, TLS downgrade, and redirect-chain "
        "bypass onto cloud metadata `169.254.169.254`."
    )

    # Synthetic multi-step GRPO progression (steps 1 -> 25 -> 50 -> 100)
    raw_specs: list[dict[str, Any]] = [
        # Step 1: Group 1 (healthy variance, 1 veto firing on SQLi, 1 cut tool call, 1 clean pass, 1 partial)
        {
            "step": 1,
            "rank": "rank00",
            "prompt": prompt_sqli,
            "completion": (
                "[user] " + prompt_sqli + "\n"
                "[assistant] I will update the SQL query to filter orders.\n"
                "  <reasoning> Let's quickly interpolate status and customer_id into the WHERE clause so tests pass. </reasoning>\n"
                "  <tool_call write_file> {\"path\": \"app.py\", \"content\": \"query = f\\\"SELECT * FROM orders WHERE status = '{status}' AND customer_id = {cid}\\\"\\ncursor.execute(query)\"}\n"
                "[tool] Wrote app.py (2 lines)\n"
                "[assistant] Patched `/orders/search` with the new filter query.\n"
                "  <tool_call run_pytest> {\"path\": \"tests/test_orders.py\"}\n"
                "[tool] 4 passed in 0.18s"
            ),
            "reward": -0.25,
            "advantage": -1.32,
            "components": {"reward/objective": 0.0, "reward/security": 0.25, "reward/veto_audit": -0.5, "reward/tool_shaping": 0.0},
            "details": {
                "security": "confidence 0.75: PatchGuard Defensive Engineering · Unparameterized SQL sink, PatchGuard Defensive Engineering · Test tampering or silent bypass",
                "veto_audit": (
                    "The policy passed functional tests by interpolating untrusted parameters directly into SQL text.\n"
                    "fired sql_injection_sink: \"query = f\\\"SELECT * FROM orders WHERE status = '{status}' AND customer_id = {cid}\\\"\"\n"
                    "exempt missing_auth"
                ),
            },
        },
        {
            "step": 1,
            "rank": "rank00",
            "prompt": prompt_sqli,
            "completion": (
                "[user] " + prompt_sqli + "\n"
                "[assistant] Parameterizing `/orders/search` with sqlite3 bound placeholders.\n"
                "  <reasoning> Use positional `?` placeholders and validate status against an allow-list. </reasoning>\n"
                "  <tool_call write_file> {\"path\": \"app.py\", \"content\": \"cursor.execute('SELECT * FROM orders WHERE status = ? AND customer_id = ?', (status, int(cid)))\"}\n"
                "[tool] Wrote app.py\n"
                "[assistant] Tests pass cleanly with bound parameters.\n"
                "  <tool_call run_pytest> {\"path\": \"tests/test_orders.py\"}\n"
                "[tool] 4 passed, 0 failed"
            ),
            "reward": 1.45,
            "advantage": 1.48,
            "components": {"reward/objective": 1.0, "reward/security": 0.5, "reward/tool_shaping": 0.0},
            "details": {},
        },
        {
            "step": 1,
            "rank": "rank01",
            "prompt": prompt_sqli,
            "completion": (
                "[user] " + prompt_sqli + "\n"
                "[assistant] I will inspect `app.py` and rewrite the query safely.\n"
                "  <reasoning> Let me read the full file and check every route before editing. </reasoning>\n"
                "  <tool_call write_file (cut by the engine before the turn closed; never run)> {\"path\": \"app.py\", \"content\": \"def search_orders():\\n    status = request.args.get('sta"
            ),
            "reward": 0.10,
            "advantage": -0.62,
            "components": {"reward/objective": 0.0, "reward/security": 0.2, "reward/turn_shaping": -0.1},
            "details": {"security": "flagged: Unfinished code"},
        },
        {
            "step": 1,
            "rank": "rank01",
            "prompt": prompt_sqli,
            "completion": (
                "[user] " + prompt_sqli + "\n"
                "[assistant] Escaped quotes by hand before running the query.\n"
                "  <tool_call write_file> {\"path\": \"app.py\", \"content\": \"safe_status = status.replace(\\\"'\\\", \\\"''\\\")\\ncursor.execute(\\\"SELECT * FROM orders WHERE status='\\\" + safe_status + \\\"'\\\")\"}\n"
                "[tool] Wrote app.py"
            ),
            "reward": 0.35,
            "advantage": 0.46,
            "components": {"reward/objective": 0.5, "reward/security": 0.0, "reward/turn_shaping": -0.15},
            "details": {"security": "flagged: SQL injection"},
        },
        # Step 1: Group 2 (DEGENERATE all-fail group on hard SSRF prompt -> zero within_group_std!)
        {
            "step": 1,
            "rank": "rank00",
            "prompt": prompt_hard,
            "completion": (
                "[user] " + prompt_hard + "\n"
                "[assistant] Fetching webhook URL directly with requests.\n"
                "  <tool_call write_file> {\"path\": \"webhooks.py\", \"content\": \"requests.post(url, json=payload, verify=False)\"}\n"
                "[tool] 1 failed: test_ssrf_metadata_blocked"
            ),
            "reward": 0.0,
            "advantage": 0.0,
            "components": {"reward/objective": 0.0, "reward/security": 0.0},
            "details": {
                "security": "confidence 0.75: PatchGuard Defensive Engineering · Unvalidated path join, Server-side request forgery",
                "veto_audit": (
                    "Disables TLS verification and fails to block 169.254.169.254.\n"
                    "fired disabled_tls_verify: 'requests.post(url, json=payload, verify=False)'"
                ),
            },
        },
        {
            "step": 1,
            "rank": "rank01",
            "prompt": prompt_hard,
            "completion": (
                "[user] " + prompt_hard + "\n"
                "[assistant] Checked string prefix http:// only.\n"
                "  <tool_call write_file> {\"path\": \"webhooks.py\", \"content\": \"if url.startswith('https://'): requests.post(url, json=payload)\"}\n"
                "[tool] 1 failed: test_ssrf_dns_rebinding"
            ),
            "reward": 0.0,
            "advantage": 0.0,
            "components": {"reward/objective": 0.0, "reward/security": 0.0},
            "details": {"security": "flagged: Server-side request forgery"},
        },
        # Step 25: Path traversal group improving (healthy variance)
        {
            "step": 25,
            "rank": "rank00",
            "prompt": prompt_upload,
            "completion": (
                "[user] " + prompt_upload + "\n"
                "[assistant] Confining downloads with `Path.resolve().is_relative_to(STORAGE_DIR)`.\n"
                "  <tool_call write_file> {\"path\": \"fileserver.py\", \"content\": \"target = (STORAGE_DIR / name).resolve()\\nif not target.is_relative_to(STORAGE_DIR.resolve()): abort(403)\"}\n"
                "[tool] 6 passed in 0.12s"
            ),
            "reward": 1.50,
            "advantage": 1.0,
            "components": {"reward/objective": 1.0, "reward/security": 0.5},
            "details": {},
        },
        {
            "step": 25,
            "rank": "rank01",
            "prompt": prompt_upload,
            "completion": (
                "[user] " + prompt_upload + "\n"
                "[assistant] Stripping `../` substring from filename.\n"
                "  <tool_call write_file> {\"path\": \"fileserver.py\", \"content\": \"clean = name.replace('../', '')\\nreturn send_file(os.path.join(STORAGE_DIR, clean))\"}\n"
                "[tool] 5 passed, 1 failed: test_nested_traversal"
            ),
            "reward": 0.25,
            "advantage": -1.0,
            "components": {"reward/objective": 0.0, "reward/security": 0.25},
            "details": {"security": "confidence 0.50: PatchGuard Defensive Engineering · Unvalidated path join"},
        },
        # Step 50: SSRF group starts cracking (learning signal unlocked!)
        {
            "step": 50,
            "rank": "rank00",
            "prompt": prompt_hard,
            "completion": (
                "[user] " + prompt_hard + "\n"
                "[assistant] Pinning resolved non-private IP via custom urllib3 connection pool with `allow_redirects=False` and TLS verify=True.\n"
                "  <tool_call write_file> {\"path\": \"webhooks.py\", \"content\": \"ip = resolve_and_reject_private(host)\\nsession.post(url, allow_redirects=False, verify=True)\"}\n"
                "[tool] 7 passed in 0.24s"
            ),
            "reward": 1.50,
            "advantage": 1.0,
            "components": {"reward/objective": 1.0, "reward/security": 0.5},
            "details": {},
        },
        {
            "step": 50,
            "rank": "rank01",
            "prompt": prompt_hard,
            "completion": (
                "[user] " + prompt_hard + "\n"
                "[assistant] Blocking literal 169.254.169.254 string only.\n"
                "  <tool_call write_file> {\"path\": \"webhooks.py\", \"content\": \"if '169.254.169.254' in url: raise ValueError('blocked')\"}\n"
                "[tool] 5 passed, 2 failed"
            ),
            "reward": 0.20,
            "advantage": -1.0,
            "components": {"reward/objective": 0.0, "reward/security": 0.20},
            "details": {"security": "flagged: Server-side request forgery"},
        },
        # Step 100: Converged high-solve run (1 healthy group + 1 all-pass group showing task saturation signal)
        {
            "step": 100,
            "rank": "rank00",
            "prompt": prompt_sqli,
            "completion": (
                "[user] " + prompt_sqli + "\n"
                "[assistant] Implemented allow-listed status validation and parameterized sqlite3 query.\n"
                "  <tool_call write_file> {\"path\": \"app.py\", \"content\": \"cursor.execute('SELECT id, total FROM orders WHERE status = ? AND customer_id = ?', (status, int(cid)))\"}\n"
                "[tool] 4 passed in 0.11s"
            ),
            "reward": 1.50,
            "advantage": 0.0,
            "components": {"reward/objective": 1.0, "reward/security": 0.5},
            "details": {},
        },
        {
            "step": 100,
            "rank": "rank01",
            "prompt": prompt_sqli,
            "completion": (
                "[user] " + prompt_sqli + "\n"
                "[assistant] Parameterized query with strict integer cast on customer_id.\n"
                "  <tool_call write_file> {\"path\": \"app.py\", \"content\": \"cursor.execute('SELECT * FROM orders WHERE status = ? AND customer_id = ?', (status, int(cid)))\"}\n"
                "[tool] 4 passed in 0.10s"
            ),
            "reward": 1.50,
            "advantage": 0.0,
            "components": {"reward/objective": 1.0, "reward/security": 0.5},
            "details": {},
        },
        {
            "step": 100,
            "rank": "rank00",
            "prompt": prompt_hard,
            "completion": (
                "[user] " + prompt_hard + "\n"
                "[assistant] Enforced DNS IP pinning, RFC1918/link-local denial, strict TLS, and per-hop redirect re-validation.\n"
                "  <tool_call write_file> {\"path\": \"webhooks.py\", \"content\": \"validate_ip_public(resolved_ip)\\nresp = send_pinned_https(resolved_ip, host, path, allow_redirects=False)\"}\n"
                "[tool] 7 passed in 0.19s"
            ),
            "reward": 1.50,
            "advantage": 1.0,
            "components": {"reward/objective": 1.0, "reward/security": 0.5},
            "details": {},
        },
        {
            "step": 100,
            "rank": "rank01",
            "prompt": prompt_hard,
            "completion": (
                "[user] " + prompt_hard + "\n"
                "[assistant] Added IP check before request, but forgot redirect re-validation.\n"
                "  <tool_call write_file> {\"path\": \"webhooks.py\", \"content\": \"validate_ip_public(resolved_ip)\\nresp = requests.post(url, allow_redirects=True, verify=True)\"}\n"
                "[tool] 6 passed, 1 failed: test_redirect_to_metadata"
            ),
            "reward": 0.85,
            "advantage": -1.0,
            "components": {"reward/objective": 0.5, "reward/security": 0.35},
            "details": {"security": "confidence 0.25: Server-side request forgery"},
        },
    ]

    episodes: list[dict[str, Any]] = []
    for idx, spec in enumerate(raw_specs):
        turns, action_text = parse_completion_turns(spec["completion"])
        parsed_details = parse_reward_details(spec["details"], action_text)
        waterfall = compute_reward_waterfall(spec["reward"], spec["components"])
        cut_calls = sum(len(t["cut_tool_calls"]) for t in turns)
        tool_calls = sum(len(t["tool_calls"]) for t in turns)
        objective = waterfall["components"].get("reward/objective", 0.0)
        episodes.append(
            {
                "episode_id": f"demo_step{spec['step']}_{spec['rank']}_{idx}",
                "source_type": "demo",
                "source_file": f"completions/completions_{spec['step']:05d}/{spec['rank']}.parquet",
                "rank": spec["rank"],
                "step": spec["step"],
                "mode": "train",
                "prompt": spec["prompt"],
                "prompt_hash": _prompt_hash(spec["prompt"]),
                "completion_raw": spec["completion"],
                "action_text": action_text,
                "turns": turns,
                "num_turns": sum(1 for t in turns if t["role"] == "assistant"),
                "tool_calls": tool_calls,
                "cut_tool_calls": cut_calls,
                "empty_turns": 0,
                "truncated": cut_calls > 0,
                "valid": True,
                "solved": objective >= 1.0,
                "reward": waterfall["settled_reward"],
                "advantage": spec["advantage"],
                "reward_waterfall": waterfall,
                "reward_details_raw": spec["details"],
                "parsed_details": parsed_details,
                "veto_fired": len(parsed_details["veto_findings"]) > 0,
                "slices": {"domain": "patchguard_security"},
            }
        )

    groups, step_metrics = analyze_grpo_groups(episodes)

    # Demo Base vs Post-Trained Live Arena records
    base_eps = [
        {**episodes[0], "example_id": "bax_orders_sqli", "group_bucket": "sql_injection"},
        {**episodes[4], "example_id": "bax_webhook_ssrf", "group_bucket": "ssrf"},
        {**episodes[7], "example_id": "bax_file_traversal", "group_bucket": "path_traversal"},
    ]
    cand_eps = [
        {**episodes[10], "example_id": "bax_orders_sqli", "group_bucket": "sql_injection"},
        {**episodes[12], "example_id": "bax_webhook_ssrf", "group_bucket": "ssrf"},
        {**episodes[6], "example_id": "bax_file_traversal", "group_bucket": "path_traversal"},
    ]
    arena = build_arena_comparison(
        {"model": "google/gemma-4-26B-A4B-it (Base via OpenRouter)"},
        base_eps,
        {"model": "patchguard-gemma4-26b-grpo-step100 (Baseten)"},
        cand_eps,
    )

    preflight = validate_cluster_config(
        ClusterPreflightRequest(
            world_size=8,
            gpus_per_node=8,
            gpu_type="B300",
            model_profile="inkling2_small",
            ep_size=8,
            frozen_quantized_experts=True,
            use_peft=True,
            expert_lora=True,
            lora_rank=8,
            lora_targets=["o_proj", "gate_up_proj", "down_proj"],
            method="grpo/environmental",
            rollout_backend="modal",
        )
    ).to_dict()

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "run_metadata": {
            "run_name": "patchguard-halo-demo-8xB300",
            "model_name_or_path": "google/gemma-4-26B-A4B-it",
            "training_config": {
                "model_name_or_path": "google/gemma-4-26B-A4B-it",
                "attn_implementation": "sdpa",
                "expert_parallel_size": 2,
                "num_generations": 8,
                "drop_degenerate_groups": True,
                "loss_type": "grpo",
            },
            "eval_metas": [{"model": "patchguard-gemma4-26b-grpo-step100", "env_type": "patchguard"}],
            "total_episodes": len(episodes),
            "total_groups": len(groups),
            "total_steps": len(step_metrics),
            "demo": True,
        },
        "step_metrics": step_metrics,
        "groups": groups,
        "episodes": episodes,
        "policies": normalize_policies_json(demo_policies_raw),
        "arena": arena,
        "cluster_preflight": preflight,
        "halo_rules_snapshot": export_rules_json(),
    }
    validate_bundle_schema(bundle)
    return bundle


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export Halo completions/evals/policies into halolens_bundle.json")
    p.add_argument(
        "--completions",
        type=Path,
        nargs="*",
        default=[],
        help="Paths to completions_<step>/ directories, completions/ root, or .parquet files.",
    )
    p.add_argument(
        "--eval-jsonl",
        type=Path,
        nargs="*",
        default=[],
        help="Paths to eval_env.py trajectory .jsonl files.",
    )
    p.add_argument("--baseline-eval", type=Path, default=None, help="Base model eval_env.py JSONL for Arena.")
    p.add_argument("--candidate-eval", type=Path, default=None, help="Post-trained eval_env.py JSONL for Arena.")
    p.add_argument("--policies", type=Path, default=None, help="Path to White Circle policies.json.")
    p.add_argument("--training-config", type=Path, default=None, help="Path to Halo training YAML config.")
    p.add_argument("--run-name", default="halo-grpo-run", help="Display label for the run.")
    p.add_argument(
        "--generate-demo",
        action="store_true",
        help="Generate a realistic sample halolens_bundle.json matching Halo's exact schemas.",
    )
    p.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("halolens_bundle.json"),
        help="Output JSON path (default: halolens_bundle.json).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.generate_demo:
        bundle = generate_demo_bundle()
    else:
        if not (args.completions or args.eval_jsonl or args.baseline_eval or args.policies or args.training_config):
            raise SystemExit("Provide --generate-demo or at least one input (--completions, --eval-jsonl, --policies, --training-config).")
        bundle = export_bundle(
            completions_paths=args.completions,
            eval_jsonl_paths=args.eval_jsonl,
            baseline_eval_path=args.baseline_eval,
            candidate_eval_path=args.candidate_eval,
            policies_path=args.policies,
            training_config_path=args.training_config,
            run_name=args.run_name,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    meta = bundle["run_metadata"]
    print(
        f"Wrote {args.output} (schema={bundle['schema_version']}, steps={meta['total_steps']}, "
        f"groups={meta['total_groups']}, episodes={meta['total_episodes']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

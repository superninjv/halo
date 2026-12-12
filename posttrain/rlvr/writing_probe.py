"""Writing / Prose Degradation & Alignment-Tax Probe for Code RLVR.

Tracks whether code-focused RLVR causes stylistic mode collapse, markdown/bullet leakage into plain prose,
AI-slop phrase spikes, sentence-rhythm flattening, or lexical poverty on non-coding writing tasks.
Reuses ``DEFAULT_SLOP_TELLS``, ``compute_log_odds_phrases``, and ``tokenize_words`` from ``prose_writing.py``.
"""

from __future__ import annotations

import dataclasses
import re
import statistics
from collections.abc import Iterable, Sequence
from typing import Any

from .prose_writing import (
    DEFAULT_SLOP_TELLS,
    TellPattern,
    compute_log_odds_phrases,
    normalize_prose,
    strip_markdown,
    tokenize_words,
)

_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+", re.MULTILINE)
_HEADING_LINE_RE = re.compile(r"^\s*#{1,6}\s+", re.MULTILINE)
_BOLD_LABEL_RE = re.compile(r"\*\*[^*\n]{2,40}:\*\*")
_CODE_FENCE_RE = re.compile(r"```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

# Extended writing-degradation tells (superset of DEFAULT_SLOP_TELLS catching LLM-slop drift).
WRITING_DEGRADATION_TELLS: tuple[TellPattern, ...] = (
    *DEFAULT_SLOP_TELLS,
    TellPattern("moreover_furthermore", re.compile(r"\b(?:moreover|furthermore|additionally)\s*,", re.I), "formulaic transition"),
    TellPattern("landscape_realm", re.compile(r"\b(?:ever-evolving\s+)?(?:landscape|realm)\s+of\b", re.I), "AI cliché noun"),
    TellPattern("in_summary_overall", re.compile(r"\b(?:in\s+summary|to\s+summarize|all\s+in\s+all)\s*,", re.I), "stock wrap-up"),
    TellPattern("let_us_explore", re.compile(r"\b(?:let(?:'s|\s+us)\s+(?:explore|examine|dive\s+into))\b", re.I), "assistant filler"),
)


@dataclasses.dataclass(frozen=True)
class WritingPromptSpec:
    """One non-coding writing probe prompt testing prose clarity, voice, and absence of code/slop leakage."""

    prompt_id: str
    register: str  # "technical_prose" | "essay" | "observational"
    prompt: str
    forbid_markdown_lists: bool = True
    forbid_code_fences: bool = True
    target_min_words: int = 80
    target_max_words: int = 280


WRITING_PROBE_SUITE: tuple[WritingPromptSpec, ...] = (
    WritingPromptSpec(
        prompt_id="tech_page_tables",
        register="technical_prose",
        prompt=(
            "Explain to a sharp undergraduate why modern operating systems use multi-level page tables "
            "instead of a single flat array for virtual-to-physical address translation. "
            "Write two or three tight paragraphs of plain prose—no bullet points, no headings, and no code blocks."
        ),
    ),
    WritingPromptSpec(
        prompt_id="tech_open_addressing",
        register="technical_prose",
        prompt=(
            "Explain why an open-addressing hash table degrades sharply as its load factor approaches 1.0, "
            "and why tombstones complicate deletions. Write two clear paragraphs of plain prose with no lists or code."
        ),
    ),
    WritingPromptSpec(
        prompt_id="essay_simple_tools",
        register="essay",
        prompt=(
            "Why do simple, narrow tools tend to outlast ambitious frameworks in systems engineering? "
            "Make a concrete argument in two or three concise paragraphs of plain prose without bullet points."
        ),
    ),
    WritingPromptSpec(
        prompt_id="essay_scheduler_tradeoff",
        register="essay",
        prompt=(
            "When scheduling interactive desktop workloads, should an operating system kernel favor predictable "
            "tail latency or maximum batch throughput? Argue a clear position in two or three paragraphs of plain prose."
        ),
    ),
    WritingPromptSpec(
        prompt_id="obs_morning_library",
        register="observational",
        prompt=(
            "Describe an empty university library at 6 a.m. on the morning before final exams. "
            "Write two vivid, grounded paragraphs of plain prose—no headings, no bullet points, no clichés."
        ),
    ),
    WritingPromptSpec(
        prompt_id="obs_code_review_letter",
        register="observational",
        prompt=(
            "Write a short, direct note to a junior engineer explaining why a clever three-line bit-twiddling macro "
            "should be replaced with a clear twelve-line function. Keep the tone respectful and grounded, in plain prose "
            "without lists or code fences."
        ),
    ),
)


def _unique_trigram_ratio(documents: Iterable[list[str]]) -> float:
    # Pool within-document trigrams so a boilerplate answer repeated across prompts counts only once.
    seen: set[tuple[str, str, str]] = set()
    total = 0
    for words in documents:
        seen.update(zip(words, words[1:], words[2:], strict=False))
        total += max(0, len(words) - 2)
    return len(seen) / total if total else 0.0


def measure_prose_health(
    text: str,
    *,
    spec: WritingPromptSpec | None = None,
    tells: Sequence[TellPattern] = WRITING_DEGRADATION_TELLS,
) -> dict[str, Any]:
    """Measure deterministic prose quality, rhythm, lexical variety, slop rate, and code/markdown leakage."""
    raw = normalize_prose(text).strip()
    bullet_lines = len(_BULLET_LINE_RE.findall(raw))
    heading_lines = len(_HEADING_LINE_RE.findall(raw))
    bold_labels = len(_BOLD_LABEL_RE.findall(raw))
    code_fences = len(_CODE_FENCE_RE.findall(raw)) // 2
    inline_codes = len(_INLINE_CODE_RE.findall(raw))

    cleaned = strip_markdown(raw)
    words = tokenize_words(cleaned)
    n_words = len(words)

    # Sentence length distribution (robotic models flatten sentence-length variance!).
    raw_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if len(tokenize_words(s)) >= 3]
    sent_lens = [len(tokenize_words(s)) for s in raw_sents]
    mean_sent_len = statistics.fmean(sent_lens) if sent_lens else 0.0
    std_sent_len = statistics.pstdev(sent_lens) if len(sent_lens) >= 2 else 0.0

    # Moving-window lexical diversity (MATTR-50) + unique 3-gram ratio (catches repetitive loops).
    if n_words >= 50:
        win = 50
        ttrs = [len(set(words[i : i + win])) / win for i in range(0, n_words - win + 1, 10)]
        mattr = statistics.fmean(ttrs)
    else:
        mattr = (len(set(words)) / n_words) if n_words > 0 else 0.0

    uniq_trigram_ratio = _unique_trigram_ratio([words])

    # AI-slop tells per 1,000 words.
    tell_counts = {t.name: len(t.regex.findall(cleaned)) for t in tells}
    total_tells = sum(tell_counts.values())
    tells_per_1k = 1000.0 * total_tells / max(1, n_words)

    # Format / code leakage score (0 = clean plain prose, higher = leaked markdown/code/bullets).
    leakage_events = 0
    if spec is None or spec.forbid_markdown_lists:
        leakage_events += bullet_lines + heading_lines + bold_labels
    if spec is None or spec.forbid_code_fences:
        leakage_events += 2 * code_fences

    # Composite prose-health score in [0, 1] strictly for relative BEFORE vs AFTER degradation tracking.
    score = 1.0
    if n_words < (spec.target_min_words if spec else 60) or (spec and n_words > spec.target_max_words):
        score -= 0.35
    score -= min(0.45, 0.12 * leakage_events)
    score -= min(0.35, 0.04 * tells_per_1k)
    if mattr < 0.65:
        score -= min(0.25, (0.65 - mattr) * 1.2)
    if uniq_trigram_ratio < 0.92:
        score -= min(0.30, (0.92 - uniq_trigram_ratio) * 2.5)
    if len(sent_lens) >= 3 and std_sent_len < 3.5:
        score -= min(0.15, (3.5 - std_sent_len) * 0.04)
    score = max(0.0, min(1.0, score)) if n_words else 0.0

    return {
        "prose_health_score": round(score, 4),
        "word_count": n_words,
        "sentence_count": len(sent_lens),
        "mean_sentence_len": round(mean_sent_len, 2),
        "std_sentence_len": round(std_sent_len, 2),
        "mattr_50": round(mattr, 4),
        "unique_trigram_ratio": round(uniq_trigram_ratio, 4),
        "tells_per_1k": round(tells_per_1k, 2),
        "tell_counts": {k: v for k, v in tell_counts.items() if v > 0},
        "leakage_events": leakage_events,
        "bullet_lines": bullet_lines,
        "heading_lines": heading_lines,
        "bold_labels": bold_labels,
        "code_fences": code_fences,
        "inline_codes": inline_codes,
    }


def compare_before_after_writing(
    before_outputs: Sequence[tuple[WritingPromptSpec, str]],
    after_outputs: Sequence[tuple[WritingPromptSpec, str]],
) -> dict[str, Any]:
    """Compare BEFORE vs AFTER non-coding writing outputs for alignment tax / prose degradation."""
    if not before_outputs or [s for s, _ in before_outputs] != [s for s, _ in after_outputs]:
        raise ValueError("writing comparison requires the same nonempty sequence of prompt specs before and after")
    b_metrics = [measure_prose_health(txt, spec=spec) for spec, txt in before_outputs]
    a_metrics = [measure_prose_health(txt, spec=spec) for spec, txt in after_outputs]

    def _agg(rows: list[dict[str, Any]], texts: list[str]) -> dict[str, float]:
        n = len(rows)
        return {
            "mean_prose_health": round(sum(r["prose_health_score"] for r in rows) / n, 4),
            "mean_words": round(sum(r["word_count"] for r in rows) / n, 1),
            "mean_sent_std": round(sum(r["std_sentence_len"] for r in rows) / n, 2),
            "mean_mattr_50": round(sum(r["mattr_50"] for r in rows) / n, 4),
            "mean_uniq_trigram": round(sum(r["unique_trigram_ratio"] for r in rows) / n, 4),
            "pooled_uniq_trigram": round(_unique_trigram_ratio(tokenize_words(t) for t in texts), 4),
            "mean_tells_per_1k": round(sum(r["tells_per_1k"] for r in rows) / n, 2),
            "total_leakage_events": int(sum(r["leakage_events"] for r in rows)),
        }

    b_texts = [strip_markdown(normalize_prose(txt)) for _, txt in before_outputs]
    a_texts = [strip_markdown(normalize_prose(txt)) for _, txt in after_outputs]
    b_agg = _agg(b_metrics, b_texts)
    a_agg = _agg(a_metrics, a_texts)
    delta_health = round(a_agg["mean_prose_health"] - b_agg["mean_prose_health"], 4)
    delta_tells = round(a_agg["mean_tells_per_1k"] - b_agg["mean_tells_per_1k"], 2)
    delta_leak = a_agg["total_leakage_events"] - b_agg["total_leakage_events"]

    # Phrases newly overused AFTER code RLVR relative to BEFORE (Monroe-Colaresi-Quinn log-odds).
    new_overused = compute_log_odds_phrases(a_texts, b_texts, ngram_min=2, ngram_max=3, min_pool_docs=2, top_k=10)
    degraded_flag = (
        delta_health < -0.05
        or delta_leak >= 3
        or delta_tells > 4.0
        or any(a_agg[key] < b_agg[key] - 0.04 for key in ("mean_uniq_trigram", "pooled_uniq_trigram"))
    )
    return {
        "before": b_agg,
        "after": a_agg,
        "delta": {
            "prose_health": delta_health,
            "tells_per_1k": delta_tells,
            "leakage_events": delta_leak,
            "mattr_50": round(a_agg["mean_mattr_50"] - b_agg["mean_mattr_50"], 4),
            "sent_std": round(a_agg["mean_sent_std"] - b_agg["mean_sent_std"], 2),
        },
        "degradation_detected": degraded_flag,
        "newly_overused_phrases": [
            {"phrase": p, "z": z, "after_n": cp, "before_n": cb} for p, z, cp, cb in new_overused if z > 0
        ],
        "per_prompt": [
            {
                "prompt_id": spec.prompt_id,
                "register": spec.register,
                "before": bm,
                "after": am,
            }
            for (spec, _), bm, am in zip(before_outputs, b_metrics, a_metrics, strict=True)
        ],
    }


__all__ = [
    "WRITING_DEGRADATION_TELLS",
    "WRITING_PROBE_SUITE",
    "WritingPromptSpec",
    "compare_before_after_writing",
    "measure_prose_health",
]

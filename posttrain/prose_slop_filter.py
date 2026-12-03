#!/usr/bin/env python3
"""Reusable Prose Slop & Postpositive Detector for Synkling 2.1 Mini.

Used in TWO places:
  1. Filtering candidate native `Inkling-2-Mini` BCD and prose heal traces before packing.
  2. Deterministic negative-signal scoring inside Stage 5 Track 5A Halo Prose RLVR
     (where `E_code` + `E_harm` stay frozen at 0.0 drift).

Tracks concrete, measurable AI-prose tics (excluding backtick & tilde code blocks, inline code,
URLs, and quoted blockquotes):
  - Semicolon (`;`) and colon (`:`) framing overuse
  - Em-dash (`—` / ` -- `) overuse
  - Negation-contrast crutches (`not X, but Y`, `not merely`, `not just`, `rather than`, `instead of`)
  - Canned essayist openers/transitions (`Crucially,`, `Notably,`, `The deeper question is`, etc.)
  - Postpositives:
      * Trailing participial tails (`, leaving ...`, `, signaling ...`, `, ensuring ...`, etc.)
      * Postpositive appositive tails (`, a pattern/shift/move/approach/dynamic/tension that ...`)
      * Clause-final postpositive adverbs (`..., however.`, `..., though.`, `..., indeed.`, `..., too.`)
      * Postpositive paired adjectives (`letters old and new`, `methods subtle yet striking`, etc.)
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

# CommonMark fenced-code opener (top-level or inside list items/indented blocks)
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(?:(?:[-*+]|\d+[.)])[ \t]+)?(`{3,}|~{3,})(.*)$")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_URL_RE = re.compile(r"https?://\S+")
# Exempt semicolons ONLY inside genuine author-year academic citations like `(Blau & Kahn 2017; Goldin 2014)`
_AUTHOR_YEAR_ENTRY = r"(?:e\.g\.,?\s*)?[A-Z][A-Za-z'\-&.,]*(?:\s+(?:[A-Z][A-Za-z'\-&.,]*|et\s+al\.?|&|and)){0,4},?\s+(?:19|20)\d{2}[a-z]?"
_CITATION_SEMI_RE = re.compile(rf"\(\s*{_AUTHOR_YEAR_ENTRY}(?:\s*;\s*{_AUTHOR_YEAR_ENTRY})+\s*\)")
# Exempt full timestamps (`10:30:45`, `5:30`) and numeric ratios (`2:1`), NOT `Note 1:`
_NUMERIC_COLON_RE = re.compile(r"\b\d+(?::\d+)+\b")
_BLOCKQUOTE_LINE_RE = re.compile(r"^\s*>.*$", re.M)

_NEGATION_CRUTCH_RE = re.compile(
    r"(?:\bnot\s+(?:merely|just|only|simply)\b|"
    r"\bnot\b[^.?!\n]{1,55}\bbut\b|"
    r"\brather\s+than\b|"
    r"\binstead\s+of\b)",
    re.I,
)

_ESSAYIST_TELL_RE = re.compile(
    r"(?:^|[.?!]\s+)(?:crucially|notably|importantly|fundamentally|ultimately|tellingly|"
    r"more\s+broadly|at\s+its\s+core|the\s+deeper\s+question\s+is|the\s+real\s+question\s+is|"
    r"where\s+the\s+(?:real|serious)\s+debate\s+(?:lives|lies)\s+is|"
    r"the\s+(?:unsettling|striking|revealing)\s+detail\s+is)\b",
    re.I | re.M,
)

_POSTPOSITIVE_PARTICIPLE_RE = re.compile(
    r",\s+(?:leaving|signaling|ensuring|highlighting|underscoring|reflecting|pointing\s+to|"
    r"revealing|suggesting|demonstrating|illustrating|showing|creating|forcing|turning|"
    r"rendering|making|allowing|giving|yielding|producing|driving|exposing|confirming|"
    r"indicating|capturing|marking|reminding)\b",
    re.I,
)
_POSTPOSITIVE_APPOSITIVE_RE = re.compile(
    r",\s+(?:a|an)\s+(?:[a-z\-]+\s+){0,2}"
    r"(?:pattern|shift|move|approach|dynamic|tension|mechanism|phenomenon|paradox|feature|"
    r"reminder|signal|outcome|result|tradeoff|choice|habit|effect)\s+(?:that|which)\b",
    re.I,
)
_POSTPOSITIVE_ADVERB_RE = re.compile(
    r",\s+(?:however|though|indeed|too|still|nonetheless|nevertheless|instead)\s*[.?!]",
    re.I,
)

# Closed-class postpositive adjective pairs following a non-copula noun (e.g. "letters old and new",
# "forces seen and unseen", "details subtle yet striking") — rejects verbs like "tools rust and break"!
_PP_ADJ = (
    r"(?:old|new|great|small|large|high|low|rich|poor|young|dark|light|near|far|good|bad|"
    r"subtle|striking|real|imagined|seen|unseen|known|unknown|past|present|formal|informal|"
    r"public|private|ancient|modern|inner|outer|quiet|loud|hard|soft|deep|shallow|broad|narrow|"
    r"brief|long|plain|ornate|visible|invisible|written|unwritten|explicit|implicit)"
)
_NON_NOUN_LEADERS = frozenset({
    "is", "are", "was", "were", "be", "been", "being", "seem", "seems", "seemed",
    "feel", "feels", "felt", "look", "looks", "looked", "grow", "grows", "grew",
    "become", "becomes", "became", "remain", "remains", "remained", "stay", "stays", "stayed",
    "both", "neither", "either", "whether", "between", "from", "than", "as", "too", "so", "very",
    "a", "an", "the", "and", "or", "but", "not", "of", "in", "to", "for", "with", "on", "at", "by",
})
_PP_FOLLOW_OK = frozenset({
    "in", "on", "of", "to", "for", "from", "with", "by", "at", "as", "into", "over", "under",
    "across", "through", "between", "among", "during", "before", "after", "while", "when",
    "where", "that", "which", "who", "whose", "every", "each", "all", "are", "were", "was",
    "is", "have", "has", "had", "will", "would", "can", "could", "should", "may", "might",
})
_POSTPOSITIVE_ADJ_PAIR_RE = re.compile(
    rf"\b([A-Za-z]{{3,}})\s+({_PP_ADJ})\s+(?:and|yet|or)\s+({_PP_ADJ})(?=$|[\s,.;:?!\)\]]+([A-Za-z]+)?)",
    re.I,
)


@dataclass
class SlopReport:
    words: int
    semicolons: int
    colons: int
    em_dashes: int
    negation_crutches: int
    essayist_tells: int
    postpositive_participles: int
    postpositive_appositives: int
    postpositive_adverbs: int
    postpositive_adj_pairs: int
    slop_per_100_words: float

    @property
    def total_postpositives(self) -> int:
        return (
            self.postpositive_participles
            + self.postpositive_appositives
            + self.postpositive_adverbs
            + self.postpositive_adj_pairs
        )

    @property
    def total_hits(self) -> int:
        return (
            self.semicolons
            + self.colons
            + self.em_dashes
            + self.negation_crutches
            + self.essayist_tells
            + self.total_postpositives
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_postpositives"] = self.total_postpositives
        d["total_hits"] = self.total_hits
        return d


def _strip_fenced_code_blocks(text: str) -> str:
    """CommonMark-compliant fenced code block stripper (` ``` ` or `~~~`, closed by >= opener length)."""
    out_lines: list[str] = []
    in_fence_char: str | None = None
    in_fence_len = 0
    for ln in text.splitlines(keepends=True):
        stripped = ln.rstrip("\r\n")
        if in_fence_char is None:
            m = _FENCE_OPEN_RE.match(stripped)
            if m:
                fence, info = m.group(1), m.group(2)
                # CommonMark: backtick info strings cannot contain backticks
                if fence[0] == "`" and "`" in info:
                    out_lines.append(ln)
                    continue
                in_fence_char = fence[0]
                in_fence_len = len(fence)
                out_lines.append("\n")
                continue
            out_lines.append(ln)
        else:
            # Closing fence: matching fence char with length >= opener, optional indentation + trailing spaces
            cm = re.match(rf"^[ \t]*{re.escape(in_fence_char)}{{{in_fence_len},}}[ \t]*$", stripped)
            if cm:
                in_fence_char = None
                in_fence_len = 0
            out_lines.append("\n")
    return "".join(out_lines)


def strip_non_prose(text: str) -> str:
    """Remove fenced code blocks (CommonMark ``` or ~~~), inline code, URLs, and quoted blockquotes."""
    s = _strip_fenced_code_blocks(text)
    s = _INLINE_CODE_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = _BLOCKQUOTE_LINE_RE.sub(" ", s)
    return s


def _count_postpositive_adj_pairs(clean: str) -> int:
    n = 0
    for m in _POSTPOSITIVE_ADJ_PAIR_RE.finditer(clean):
        leader = m.group(1).lower()
        adj1 = m.group(2).lower()
        adj2 = m.group(3).lower()
        if leader in _NON_NOUN_LEADERS or adj1 == adj2:
            continue
        # Look immediately after the matched adjective pair: if separated by whitespace only (no clause
        # punctuation) and followed by a content noun/alphanumeric token like "old and new books" or
        # "old and new 3D printers", it's prenominal, NOT postpositive!
        tail = clean[m.end() :]
        if tail and not tail[0] in ",.;:?!)]\"'":
            nxt_m = re.match(r"^\s+([A-Za-z0-9]+)", tail)
            if nxt_m and nxt_m.group(1).lower() not in _PP_FOLLOW_OK:
                continue
        n += 1
    return n


def score_prose_slop(text: str) -> SlopReport:
    clean = strip_non_prose(text)
    words = len(re.findall(r"[A-Za-z0-9']+", clean))
    clean_no_cite = _CITATION_SEMI_RE.sub(" ", clean)
    semicolons = clean_no_cite.count(";")
    clean_no_time = _NUMERIC_COLON_RE.sub(" ", clean_no_cite)
    colons = clean_no_time.count(":")
    em_dashes = clean.count("—") + len(re.findall(r"\s--\s", clean))
    negation_crutches = len(_NEGATION_CRUTCH_RE.findall(clean))
    essayist_tells = len(_ESSAYIST_TELL_RE.findall(clean))
    pp_part = len(_POSTPOSITIVE_PARTICIPLE_RE.findall(clean))
    pp_app = len(_POSTPOSITIVE_APPOSITIVE_RE.findall(clean))
    pp_adv = len(_POSTPOSITIVE_ADVERB_RE.findall(clean))
    pp_adj = _count_postpositive_adj_pairs(clean)

    total = semicolons + colons + em_dashes + negation_crutches + essayist_tells + pp_part + pp_app + pp_adv + pp_adj
    rate = (100.0 * total / max(1, words)) if words > 0 else 0.0
    return SlopReport(
        words=words,
        semicolons=semicolons,
        colons=colons,
        em_dashes=em_dashes,
        negation_crutches=negation_crutches,
        essayist_tells=essayist_tells,
        postpositive_participles=pp_part,
        postpositive_appositives=pp_app,
        postpositive_adverbs=pp_adv,
        postpositive_adj_pairs=pp_adj,
        slop_per_100_words=round(rate, 3),
    )


def passes_prose_clean_gate(
    text: str,
    *,
    max_slop_per_100_words: float = 1.5,
    max_postpositives_per_100_words: float = 0.6,
) -> tuple[bool, SlopReport]:
    rep = score_prose_slop(text)
    if rep.words < 20:
        return True, rep
    pp_rate = 100.0 * rep.total_postpositives / max(1, rep.words)
    ok = (rep.slop_per_100_words <= max_slop_per_100_words) and (pp_rate <= max_postpositives_per_100_words)
    return ok, rep

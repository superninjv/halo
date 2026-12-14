#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Open SLCI Index evaluator for Box-12 (`sglang-trellis`) checkpoints.

Evaluates three strictly open SLCI sub-suites without ever touching any private/restricted directories:
  1. `numeric`: fresh deterministic items from `slci/numeric/calculator.py`, graded via `numeric.py`.
  2. `writing`: open prose prompts scored with per-1k-word tell rates and Monroe-Colaresi-Quinn
     phrase log-odds (explicitly tagged `writing_proxy_mode: "tell_phrase_proxy"` when catalog-free),
     and upgraded to live calibrated Burrows'/Cosine Delta via `slci/writing/measure.py stylo`
     (`writing_proxy_mode: "catalog_calibrated_stylometry"`) when `--catalog` / `SLCI_CATALOG`
     and Python >= 3.14 are present.
  3. `fastest`: open algorithmic tasks (`slci/fastest/toy/{sum,wide}` or `--fastest-problems`),
     built and timed strictly inside `RootlessBwrapSandbox`.

Supports `--controls` for 100% CPU-only verification of all parsers, scorers, and sandbox controls,
and `--compare <before.json>` for Before-vs-After RL delta tables. Zero hardcoded machine paths.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import random
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
EOS_TOKEN_ID = 200006
DEFAULT_EFFORT = 0.6
# Default uncapped to full native model context (`model_max_length` = 1,048,576, never 4K/16K/128K).
DEFAULT_MAX_NEW = 1048576
DEFAULT_KV_MODE = "tq"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 0.95
DEFAULT_SEED = 20261213
DEFAULT_PER_FAMILY = 1
DEFAULT_SUITES = ("numeric", "writing", "fastest")

# Writing scoring constants (aligned with writing/measure.py and prose_slop_filter.py).
RATE_PER_WORDS = 1000.0
PRIOR_SCALE = 1.0  # Monroe, Colaresi & Quinn (2008) full-weight background prior.
PHRASE_Z_THRESHOLD = 1.96  # Two-sided 95% z-score threshold matching measure.py.
TELL_DECAY_SCALE = 25.0  # Tells per 1,000 words at which cleanliness decays to 1/e.
MIN_WRITING_WORDS = 80
DEFAULT_MFW = 500
DEFAULT_CULL = 1.0
DEFAULT_STYLO_SET = "hemingway"
MIN_USABLE_STYLO_AUC = 0.85  # Matches writing/measure.py MIN_USABLE_AUC.

# Fastest sandbox grading constants (aligned with slci/fastest/fastest.py).
FASTEST_BUILD_TIMEOUT_S = 60.0
FASTEST_OUTPUT_LIMIT_BYTES = 64 * 1024**2
FASTEST_MEM_LIMIT_MB = 1024
FASTEST_TASKS_MAX = 32

# Path segments that open SLCI evaluation must never inspect, import, or pass to subprocesses.
_RESTRICTED_SEGMENTS: tuple[str, ...] = ("held" + "out", "secret" + "sss")

# Word and phrase-break regexes matching slci/writing/measure.py.
WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
PHRASE_BREAK_RE = re.compile(r"[.!?;:()\[\]{}\"|•\n]+")

# Default open AI-prose tell patterns (same name/regex/note schema as measure.py tells).
DEFAULT_TELL_PATTERNS: tuple[tuple[str, str, str], ...] = (
    ("em_dash", r"—| -- ", "em-dash framing"),
    ("negation_crutch", r"\bnot\s+(?:merely|just|only|simply)\b|\brather\s+than\b|\binstead\s+of\b", "negation contrast crutch"),
    (
        "essayist_opener",
        r"(?:^|[.?!]\s+)(?:crucially|notably|importantly|fundamentally|ultimately|tellingly|"
        r"more\s+broadly|at\s+its\s+core|the\s+deeper\s+question\s+is|the\s+real\s+question\s+is)\b",
        "canned essayist transition",
    ),
    (
        "postpositive_participle",
        r",\s+(?:leaving|signaling|ensuring|highlighting|underscoring|reflecting|pointing\s+to|"
        r"revealing|suggesting|demonstrating|illustrating|showing|rendering|yielding)\b",
        "trailing participial tail",
    ),
    (
        "postpositive_appositive",
        r",\s+(?:a|an)\s+(?:[a-z\-]+\s+){0,2}"
        r"(?:pattern|shift|move|approach|dynamic|tension|mechanism|phenomenon|paradox|reminder|tradeoff)\s+(?:that|which)\b",
        "postpositive appositive tail",
    ),
    ("cliche_lexicon", r"\b(?:delve|tapestry|testament|beacon|intricate|multifaceted|nuanced|underscores)\b", "overused LLM lexicon"),
)

# Open, self-contained prose prompts (nonfiction exposition + concrete fiction scenes).
OPEN_WRITING_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "writing-nonfic-caches",
        "genre": "nonfiction",
        "prompt": (
            "Write a clear 220-word technical explanation of why CPU cache line alignment matters "
            "when scanning large arrays in memory. Use concrete examples and plain, direct prose."
        ),
    },
    {
        "id": "writing-nonfic-queues",
        "genre": "nonfiction",
        "prompt": (
            "Write a 220-word expository note explaining Little's Law and why tail latency climbs "
            "sharply when server utilization approaches 100 percent. Keep the style direct and unhurried."
        ),
    },
    {
        "id": "writing-nonfic-compression",
        "genre": "nonfiction",
        "prompt": (
            "Write a 220-word explanation of how dictionary compression reduces file size on small "
            "structured JSON records compared to standalone block compression. Be concrete and plain."
        ),
    },
    {
        "id": "writing-fiction-docks",
        "genre": "fiction",
        "prompt": (
            "Write a 220-word grounded scene set on a cold morning at a river ferry landing before "
            "the first boat crosses. Focus on physical detail, dialogue, and spare sentences."
        ),
    },
    {
        "id": "writing-fiction-workshop",
        "genre": "fiction",
        "prompt": (
            "Write a 220-word narrative scene in a small bicycle repair shop just before closing time "
            "during a rainstorm. Keep the prose concrete and free of melodrama."
        ),
    },
    {
        "id": "writing-fiction-station",
        "genre": "fiction",
        "prompt": (
            "Write a 220-word scene about two mechanics troubleshooting a stalled diesel generator "
            "outside a rural train depot at dusk. Use plain, direct language."
        ),
    },
)

# Reference baseline passages (~1,800 words of varied open prose) used for catalog-free
# Monroe-Colaresi-Quinn phrase log-odds when SLCI_CATALOG is absent.
OPEN_REFERENCE_BASELINE: tuple[str, ...] = (
    (
        "A processor rarely reads a single byte from main memory. The memory controller fetches an entire "
        "sixty-four byte cache line and places it in L1 cache. When a loop walks sequentially through an "
        "array of integers, the first access pays the memory latency and the next fifteen integers arrive "
        "almost immediately from the same line. Striding across memory by large jumps wastes most of every "
        "fetched line and stalls the execution units while they wait for data. Struct layouts that pack hot "
        "fields together keep working sets small and cut miss rates across L1, L2, and L3 caches."
    ),
    (
        "The ferryman coiled the wet hemp rope around the iron bollard and checked his pocket watch. "
        "Fog sat low over the brown water so only the near bank was visible. Two passengers waited by "
        "the wooden gate with their collars turned up and a canvas bag resting between their boots. "
        "When the engine finally coughed and caught, blue exhaust drifted past the pilings and the deck "
        "boards began to vibrate underfoot. He stepped aboard, unhooked the chain, and eased the throttle forward."
    ),
    (
        "Queueing systems look calm right up until arrival rates approach service capacity. Under light "
        "load a brief burst of requests clears in milliseconds because idle workers absorb the spike. "
        "Near full utilization there is no spare headroom left, so every small fluctuation stacks on top "
        "of the previous backlog and waiting time grows nonlinearly. Measuring p50 latency alone hides this "
        "cliff; operators watch p99 and queue depth together to spot saturation before timeouts cascade."
    ),
    (
        "Rain tapped steadily on the tin roof while the younger mechanic wiped oil from the fuel line "
        "with a shop rag. He loosened the bleed screw a quarter turn, watched air bubbles clear into the "
        "catch pan, and tightened it back down. The starter groaned twice before the cylinder fired and "
        "settled into a steady knock. Across the gravel yard the station clock showed ten past six, and "
        "a freight horn sounded somewhere behind the ridge."
    ),
    (
        "Dictionary compression helps when many small payloads share field names, tokens, or structural "
        "prefixes. A standalone compressor starts each short JSON object with an empty history window, so "
        "it spends bytes spelling out keys like timestamp, status, and account_id over and over again. "
        "Preloading a trained dictionary lets the encoder emit short back-references on the very first "
        "record, shrinking kilobyte-sized messages by a factor of two or three at high speed."
    ),
    (
        "In the bicycle shop, spokes hung from brass hooks above the truing stand according to length. "
        "Elena spun the rear wheel slowly, listening for the light scrape of the rim against the caliper "
        "gauge. Half a turn on two drive-side nipples brought the lateral wobble within half a millimeter. "
        "Outside, streetlamps reflected in long orange stripes across the wet asphalt while the last bus "
        "hissed to a stop at the corner."
    ),
    (
        "B-trees remain the default index structure for disk-backed databases because their high branching "
        "factor keeps tree height small. A four-level tree with four-kilobyte pages can address billions "
        "of rows while keeping the upper levels pinned in buffer memory. Sequential range scans follow "
        "sibling pointers along the leaf pages without returning to the root, turning ordered queries into "
        "predictable linear reads."
    ),
    (
        "Write-ahead logging separates durability from in-place page updates. Before a database modifies "
        "a scattered table page in the buffer pool, it appends a compact redo record to an append-only "
        "log file and flushes that sequential write to storage. After a sudden power loss, recovery replays "
        "committed log records from the last checkpoint and rolls back incomplete transactions so the files "
        "return to a consistent state."
    ),
    (
        "Early winter light came gray through the high foundry windows. Two apprentices swept sand from "
        "the concrete floor around the cooling molds while the foreman marked batch numbers in white chalk "
        "along the iron frames. Nothing moved quickly in the cold air. Coffee steamed from chipped enamel "
        "mugs lined up beside the scale, and the overhead crane chains swayed gently when the loading door opened."
    ),
    (
        "Hash tables trade ordered traversal for constant expected lookup time. Open addressing stores "
        "entries directly in a contiguous array, which improves cache locality compared to pointer-chasing "
        "chains, provided the load factor stays below roughly seventy percent. Robin Hood hashing reduces "
        "worst-case probe variance by shifting entries with shorter probe distances forward during insertion, "
        "keeping both successful and unsuccessful lookups short."
    ),
    (
        "TCP congestion control probes available bandwidth by growing the congestion window until packet "
        "loss or explicit congestion notification signals a full router queue. Classic AIMD halves the "
        "window on loss and adds one segment per round-trip time thereafter, producing a sawtooth throughput "
        "curve. Bottleneck bandwidth and round-trip propagation estimators measure delivery rate directly "
        "so flows keep buffers shallow and avoid long standing queues."
    ),
    (
        "On the ridge trail above the reservoir, dry pine needles muffled every footstep. A hawk circled "
        "twice over the spillway without flapping, riding the warm air rising off the concrete dam face. "
        "We stopped beside the granite mile marker to tighten bootlaces and split an orange. Far below, "
        "two white kayaks cut thin wakes across the dark water toward the boathouse."
    ),
    (
        "Garbage collectors split memory management along a classic tradeoff between throughput and pause "
        "latency. Tracing collectors mark live objects starting from stack roots and reclaim unreachable "
        "regions in bulk, amortizing allocation into a single pointer bump. Generational designs exploit "
        "the fact that most objects die young, scanning a small nursery frequently while touching older "
        "tenured pages only when needed."
    ),
    (
        "Floating-point arithmetic approximates real numbers with finite significands and bounded exponents. "
        "Adding a tiny value to a large running sum drops low-order bits through rounding, causing naive "
        "accumulators to drift over millions of terms. Pairwise summation or Kahan compensated summation "
        "tracks the rounding residual separately and restores nearly full precision at modest extra cost."
    ),
    (
        "At dusk the orchard crew stacked the last wooden crates along the flatbed trailer and lashed the "
        "tarpaulin down against an overnight frost. Apples smelled sharp and sweet in the cool air. "
        "The driver climbed into the cab, tapped the horn once to clear the gate, and rolled down the dirt "
        "lane with headlights catching dust above the wheel ruts."
    ),
    (
        "Content-addressed storage identifies every blob by the cryptographic hash of its bytes. Identical "
        "files automatically deduplicate across snapshots, and verifying integrity requires only rehashing "
        "the payload and comparing digests. Because immutable objects never change under an existing key, "
        "replication and caching become straightforward lookups without complex invalidation protocols."
    ),
    (
        "Unix pipelines compose small single-purpose programs by connecting standard output of one process "
        "to standard input of the next through a bounded kernel ring buffer. When the consumer falls behind, "
        "the kernel blocks the producer automatically, providing built-in backpressure without temporary "
        "files. Streaming data in fixed-size chunks keeps memory usage flat even when processing gigabytes "
        "of logs."
    ),
    (
        "Before dawn the bakery ovens radiated dry heat into the tiled hallway. Flour hung faintly in "
        "the yellow lamp light while trays of sourdough boules slid onto the stone hearth from long wooden "
        "peels. Steam hissed from the injection valve as the heavy iron door swung shut, and the timer "
        "ticked steadily on the stainless counter."
    ),
    (
        "Vectorized execution speeds up columnar analytics by processing batches of thousands of values "
        "per operator call instead of interpreting one row at a time. Tight inner loops over flat arrays "
        "eliminate virtual dispatch overhead and expose data parallelism to SIMD registers. Combined with "
        "lightweight dictionary and run-length encoding, modern engines scan gigabytes per second on a "
        "single CPU core."
    ),
    (
        "A calibrated benchmark separates real improvements from measurement noise by controlling hardware "
        "state, random seeds, and input distributions. Pinning execution to a dedicated core prevents "
        "scheduler migration jitter, while repeating trials across independent seeds exposes brittle edge "
        "cases. Recording exact configuration digests alongside raw timings ensures every reported speedup "
        "can be reproduced later."
    ),
)


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


_CONTROL_TAG_MARKERS = ("<|message_", "<|content_", "<|end_message|>", "<|endoftext|>", "<|begin_of_text|>")


def parse_native_completion(raw: str, finished_eos: bool) -> dict[str, Any]:
    """Parse native Inkling chat channels and classify extraction status without erasing diagnostics.

    Strict scoring text (`final_text`) is non-empty ONLY for a complete `<|message_model|><|content_text|>`
    block terminated by `<|end_message|><|content_model_end_sampling|>` with no embedded control tags.
    """
    if not finished_eos:
        tag = "<|message_model|><|content_text|>"
        idx = raw.rfind(tag)
        if idx >= 0:
            partial = raw[idx + len(tag) :].split("<|end_message|>", 1)[0]
            return {
                "status": "length_with_final" if partial.strip() else "empty_final",
                "final_text": "",
                "partial_final_text": partial,
            }
        return {"status": "length_thinking_only", "final_text": "", "partial_final_text": ""}

    body, stop, tail = raw.partition("<|content_model_end_sampling|>")
    if not stop or tail or not body.endswith("<|end_message|>"):
        return {"status": "malformed_final", "final_text": "", "partial_final_text": ""}
    final = body.removesuffix("<|end_message|>").rsplit("<|end_message|>", 1)[-1]
    tag = "<|message_model|><|content_text|>"
    if not final.startswith(tag):
        return {"status": "malformed_final", "final_text": "", "partial_final_text": ""}
    text = final[len(tag) :]
    if any(m in text for m in _CONTROL_TAG_MARKERS):
        return {"status": "malformed_final", "final_text": "", "partial_final_text": ""}
    if not text.strip():
        return {"status": "empty_final", "final_text": "", "partial_final_text": ""}
    return {"status": "ok_eos", "final_text": text, "partial_final_text": text}


def extract_final_text(raw: str) -> str:
    """Return ONLY the completed final `<|content_text|>` reply before `<|content_model_end_sampling|>`."""
    return parse_native_completion(raw, finished_eos=True)["final_text"]


def _assert_open_path(path: Path) -> Path:
    """Refuse any path (lexical or symlink-resolved) entering restricted private directories."""
    expanded = path.expanduser()
    resolved = expanded.resolve()
    for candidate in (expanded, resolved):
        if any(part.lower() in _RESTRICTED_SEGMENTS for part in candidate.parts):
            raise ValueError(f"Refusing restricted directory path: {path}")
    return resolved


def _load_module_by_path(name: str, path: Path) -> Any:
    resolved = _assert_open_path(path)
    spec = importlib.util.spec_from_file_location(name, resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {resolved}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_allowed_core(requested: int | None = None) -> int:
    """Pick an allowed CPU core from `os.sched_getaffinity(0)` (never hardcoding CPU 0)."""
    allowed = sorted(os.sched_getaffinity(0))
    if not allowed:
        raise RuntimeError("os.sched_getaffinity(0) returned an empty CPU set")
    if requested is not None:
        if requested not in allowed:
            raise ValueError(f"Requested CPU core {requested} is not in allowed affinity set {allowed}")
        return int(requested)
    return int(allowed[0])


def resolve_slci_root(explicit: Path | None) -> Path:
    """Resolve the SLCI repository root from `--slci-root` or `SLCI_ROOT` (never hardcoded)."""
    raw = explicit or (Path(os.environ["SLCI_ROOT"]) if os.environ.get("SLCI_ROOT") else None)
    if raw is None:
        raise SystemExit("Provide --slci-root or set SLCI_ROOT pointing to the SLCI checkout")
    root = _assert_open_path(raw)
    if not root.is_dir():
        raise SystemExit(f"SLCI root directory not found: {root}")
    return root


# ---------------------------------------------------------------------------------------------
# Sub-suite 1: Numeric (slci/numeric/calculator.py + numeric.py)


def load_numeric_modules(slci_root: Path) -> tuple[Any, Any]:
    numeric_dir = slci_root / "numeric"
    _assert_open_path(numeric_dir)
    numeric_mod = _load_module_by_path("slci_numeric_mod", numeric_dir / "numeric.py")
    calc_mod = _load_module_by_path("slci_calculator_mod", numeric_dir / "calculator.py")
    return numeric_mod, calc_mod


def draw_numeric_items(
    numeric_mod: Any,
    calc_mod: Any,
    *,
    seed: int,
    per_family: int = DEFAULT_PER_FAMILY,
    only_families: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Draw fresh deterministic calculator items that separate every named mistake."""
    families = list(calc_mod.FAMILIES)
    if only_families:
        wanted = set(only_families)
        families = [f for f in families if f.name in wanted]
    if not families:
        raise ValueError("No calculator families matched the requested filter")
    families.sort(key=lambda f: getattr(f, "level", 1))
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for family in families:
        for idx in range(1, per_family + 1):
            used_redraws = 0
            for attempt in range(numeric_mod.MAX_REDRAWS):
                params = family.draw(rng)
                try:
                    reference = family.solve(params)
                    mistakes = family.mistakes(params)
                except (ValueError, ZeroDivisionError, OverflowError):
                    continue
                specs = family.answers_for(params) if hasattr(family, "answers_for") else family.answers
                if all(numeric_mod.separated(specs, reference, wrong) for wrong in mistakes.values()):
                    used_redraws = attempt
                    break
            else:
                raise RuntimeError(f"Family {family.name} failed to separate mistakes in {numeric_mod.MAX_REDRAWS} draws")
            prompt = family.prompt(params).rstrip() + "\n\n" + numeric_mod.format_instructions(specs)
            items.append(
                {
                    "id": f"{family.name}-{idx}",
                    "family": family.name,
                    "level": int(getattr(family, "level", 1)),
                    "redraws": used_redraws,
                    "answers": specs,
                    "reference": reference,
                    "mistakes": mistakes,
                    "prompt": prompt,
                }
            )
    return items


def grade_numeric_reply(numeric_mod: Any, item: dict[str, Any], answer_text: str) -> dict[str, Any]:
    """Parse and grade one model reply against a drawn numeric calculator item."""
    values = numeric_mod.parse_reply(answer_text, item["answers"])
    result = numeric_mod.grade(item["answers"], item["reference"], item["mistakes"], values)
    elem_ok, elem_tot = result["elements"]
    return {
        "id": item["id"],
        "family": item["family"],
        "level": item["level"],
        "passed": bool(result["pass"]),
        "format_ok": bool(result["format_ok"]),
        "elements_ok": int(elem_ok),
        "elements_total": int(elem_tot),
        "worst": None if math.isinf(result["worst"]) else round(float(result["worst"]), 4),
        "mistakes": list(result["mistakes"]),
    }


def summarize_numeric(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    format_ok = sum(1 for r in records if r["format_ok"])
    elem_ok = sum(int(r["elements_ok"]) for r in records)
    elem_tot = sum(int(r["elements_total"]) for r in records)
    by_family: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_level: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    mistake_counts: collections.Counter[str] = collections.Counter()
    for r in records:
        by_family[r["family"]].append(r)
        by_level[int(r["level"])].append(r)
        for m in r.get("mistakes") or []:
            mistake_counts[m] += 1
    return {
        "score": round(passed / total, 6) if total else 0.0,
        "passed": passed,
        "total": total,
        "format_ok": format_ok,
        "format_ok_rate": round(format_ok / total, 6) if total else 0.0,
        "element_accuracy": round(elem_ok / elem_tot, 6) if elem_tot else 0.0,
        "by_family": {
            fam: round(sum(1 for x in rows if x["passed"]) / len(rows), 6)
            for fam, rows in sorted(by_family.items())
        },
        "by_level": {
            str(lvl): round(sum(1 for x in rows if x["passed"]) / len(rows), 6)
            for lvl, rows in sorted(by_level.items())
        },
        "mistakes": dict(sorted(mistake_counts.items())),
    }


def run_numeric_controls(slci_root: Path, *, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run all `numeric.py` positive and negative controls across every calculator family."""
    numeric_mod, calc_mod = load_numeric_modules(slci_root)
    items = draw_numeric_items(numeric_mod, calc_mod, seed=seed, per_family=1)
    rows, misses = numeric_mod.run_controls(items)
    return {
        "ok": misses == 0 and len(rows) > 0,
        "families": len(items),
        "controls_checked": len(rows),
        "misses": int(misses),
    }


# ---------------------------------------------------------------------------------------------
# Sub-suite 2: Writing (measure.py-compatible stylometrics, phrases, and tells)


def normalize_prose(text: str) -> str:
    """Normalize curly apostrophes and line-break hyphens identically to `writing/measure.py`."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"(\w)-[ \t]*\n\s*(\w)", r"\1\2", text)


def strip_markdown(text: str) -> str:
    """Remove Markdown syntax so only prose is counted (mirrors `writing/measure.py`)."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"<[^>\n]+>", " ", text)
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*([-*+]|\d+\.)\s+", "", text, flags=re.M)
    text = re.sub(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", "", text, flags=re.M)
    text = re.sub(r"(\*\*|__|\*)", "", text)
    return text


def tokenize_words(text: str, *, markdown: bool = True) -> list[str]:
    clean = strip_markdown(text) if markdown else text
    return [m.group().lower() for m in WORD_RE.finditer(normalize_prose(clean))]


def percentile_of(value: float, sample: list[float]) -> float:
    ordered = sorted(sample)
    below = bisect.bisect_left(ordered, value)
    equal = bisect.bisect_right(ordered, value) - below
    return 100.0 * (below + 0.5 * equal) / len(ordered)


def auc_lower_is_positive(positives: list[float], negatives: list[float]) -> float:
    """Mann-Whitney AUC where lower distance indicates the positive class."""
    ordered_neg = sorted(negatives)
    total = 0.0
    for p in positives:
        above = len(ordered_neg) - bisect.bisect_right(ordered_neg, p)
        equal = bisect.bisect_right(ordered_neg, p) - bisect.bisect_left(ordered_neg, p)
        total += above + 0.5 * equal
    return total / (len(positives) * len(ordered_neg))


class DeltaModel:
    """Burrows' Delta and Cosine Delta z-score model matching `slci/writing/measure.py`."""

    def __init__(
        self,
        profile_words: list[str],
        reference_word_lists: list[list[str]],
        mfw: int = DEFAULT_MFW,
        cull: float = DEFAULT_CULL,
    ) -> None:
        docs = [collections.Counter(ws) for ws in reference_word_lists]
        docs.append(collections.Counter(profile_words))
        sizes = [max(1, sum(d.values())) for d in docs]
        need = math.ceil(cull * len(docs))
        presence: collections.Counter[str] = collections.Counter()
        weight: collections.Counter[str] = collections.Counter()
        for d, n in zip(docs, sizes, strict=True):
            for w, c in d.items():
                presence[w] += 1
                weight[w] += c / n
        eligible = [w for w in weight if presence[w] >= need]
        eligible.sort(key=lambda w: (-weight[w], w))
        self.words = eligible[:mfw]
        self.mean: list[float] = []
        self.sd: list[float] = []
        for w in self.words:
            freqs = [d[w] / n for d, n in zip(docs, sizes, strict=True)]
            self.mean.append(statistics.fmean(freqs))
            self.sd.append(statistics.pstdev(freqs))
        keep = [i for i, s in enumerate(self.sd) if s > 0.0]
        self.words = [self.words[i] for i in keep]
        self.mean = [self.mean[i] for i in keep]
        self.sd = [self.sd[i] for i in keep]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.profile = self.zscores(profile_words)

    def zscores(self, words: list[str]) -> list[float]:
        counts = [0] * len(self.words)
        for w in words:
            idx = self.index.get(w)
            if idx is not None:
                counts[idx] += 1
        n = max(1, len(words))
        return [(c / n - m) / s for c, m, s in zip(counts, self.mean, self.sd, strict=True)]

    def distances(self, words: list[str]) -> tuple[float, float]:
        z = self.zscores(words)
        p = self.profile
        if not z:
            return float("nan"), float("nan")
        burrows = sum(abs(a - b) for a, b in zip(z, p, strict=True)) / len(z)
        dot = sum(a * b for a, b in zip(z, p, strict=True))
        norm = math.sqrt(sum(a * a for a in z)) * math.sqrt(sum(b * b for b in p))
        cosine = 1.0 - (dot / norm) if norm > 0 else 1.0
        return burrows, cosine


def compile_tell_patterns(pattern_file: Path | None = None) -> list[tuple[str, re.Pattern[str], str]]:
    """Compile tell patterns from a `measure.py` TSV pattern file or built-in defaults."""
    if pattern_file is None:
        return [(name, re.compile(rx, re.IGNORECASE | re.MULTILINE), note) for name, rx, note in DEFAULT_TELL_PATTERNS]
    resolved = _assert_open_path(pattern_file)
    out: list[tuple[str, re.Pattern[str], str]] = []
    for lineno, line in enumerate(resolved.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            raise ValueError(f"{resolved}:{lineno}: expected name<TAB>regex<TAB>note")
        name, rx_str = parts[0].strip(), parts[1]
        note = parts[2].strip() if len(parts) > 2 else ""
        out.append((name, re.compile(rx_str, re.IGNORECASE | re.MULTILINE), note))
    if not out:
        raise ValueError(f"{resolved}: no tell patterns found")
    return out


def compute_tell_rates(
    text: str,
    patterns: list[tuple[str, re.Pattern[str], str]],
    *,
    markdown: bool = True,
) -> dict[str, Any]:
    """Compute per-1,000-word hit counts and rates for each named tell pattern."""
    clean = normalize_prose(strip_markdown(text) if markdown else text)
    words = WORD_RE.findall(clean)
    n_words = len(words)
    by_pattern: dict[str, dict[str, float | int]] = {}
    total_hits = 0
    for name, rx, _ in patterns:
        hits = sum(1 for _ in rx.finditer(clean))
        total_hits += hits
        rate = (RATE_PER_WORDS * hits / n_words) if n_words > 0 else 0.0
        by_pattern[name] = {"count": hits, "per_1k": round(rate, 3)}
    return {
        "words": n_words,
        "total_hits": total_hits,
        "total_per_1k": round((RATE_PER_WORDS * total_hits / n_words) if n_words > 0 else 0.0, 3),
        "by_pattern": by_pattern,
    }


def _phrase_segments(text: str, *, markdown: bool = True) -> list[list[str]]:
    clean = normalize_prose(strip_markdown(text) if markdown else text)
    segs: list[list[str]] = []
    for piece in PHRASE_BREAK_RE.split(clean):
        ws = [w.lower() for w in WORD_RE.findall(piece)]
        if ws:
            segs.append(ws)
    return segs


def compute_phrase_overuse(
    pool_texts: list[str],
    baseline_texts: list[str],
    *,
    nmin: int = 2,
    nmax: int = 5,
    min_docs: int = 2,
    markdown: bool = True,
) -> dict[str, Any]:
    """Monroe-Colaresi-Quinn (2008) informative Dirichlet log-odds z-scores (mirrors `measure.py`)."""
    orders = range(nmin, nmax + 1)
    pool_count: collections.Counter[str] = collections.Counter()
    pool_docs: collections.Counter[str] = collections.Counter()
    pool_total: collections.Counter[int] = collections.Counter()
    for text in pool_texts:
        seen: set[str] = set()
        for seg in _phrase_segments(text, markdown=markdown):
            for n in orders:
                if len(seg) < n:
                    continue
                pool_total[n] += len(seg) - n + 1
                for i in range(len(seg) - n + 1):
                    g = " ".join(seg[i : i + n])
                    pool_count[g] += 1
                    seen.add(g)
        for g in seen:
            pool_docs[g] += 1

    candidates = {g for g, docs in pool_docs.items() if docs >= min_docs}
    base_count: collections.Counter[str] = collections.Counter()
    base_total: collections.Counter[int] = collections.Counter()
    for text in baseline_texts:
        for seg in _phrase_segments(text, markdown=False):
            for n in orders:
                if len(seg) < n:
                    continue
                base_total[n] += len(seg) - n + 1
                for i in range(len(seg) - n + 1):
                    g = " ".join(seg[i : i + n])
                    if g in candidates:
                        base_count[g] += 1

    rows: list[dict[str, Any]] = []
    for g in candidates:
        n = g.count(" ") + 1
        yi = pool_count[g]
        yj = base_count[g]
        alpha = PRIOR_SCALE * (yi + yj)
        alpha0 = PRIOR_SCALE * (pool_total[n] + base_total[n])
        if alpha <= 0 or pool_total[n] <= 0 or base_total[n] <= 0:
            continue
        denom_i = pool_total[n] + alpha0 - yi - alpha
        denom_j = base_total[n] + alpha0 - yj - alpha
        if denom_i <= 0 or denom_j <= 0:
            continue
        delta = math.log((yi + alpha) / denom_i) - math.log((yj + alpha) / denom_j)
        z = delta / math.sqrt(1.0 / (yi + alpha) + 1.0 / (yj + alpha))
        rows.append({"ngram": g, "n": n, "z": round(z, 3), "pool": yi, "base": yj, "docs": pool_docs[g]})
    rows.sort(key=lambda r: (-r["z"], r["ngram"]))
    overused = [r for r in rows if r["z"] > PHRASE_Z_THRESHOLD]
    return {
        "qualifying": len(rows),
        "overused_count": len(overused),
        "top_overused": overused[:15],
    }


def score_writing_pool(
    samples: list[dict[str, str]],
    *,
    patterns: list[tuple[str, re.Pattern[str], str]] | None = None,
    baseline_texts: list[str] | None = None,
    min_words: int = MIN_WRITING_WORDS,
) -> dict[str, Any]:
    """Score a pool of writing replies on completion, tell density, and phrase overuse."""
    pats = patterns if patterns is not None else compile_tell_patterns()
    base = baseline_texts if baseline_texts is not None else list(OPEN_REFERENCE_BASELINE)
    per_sample: list[dict[str, Any]] = []
    nonempty_texts: list[str] = []
    for sample in samples:
        text = sample.get("text", "")
        tells = compute_tell_rates(text, pats, markdown=True)
        length_ok = tells["words"] >= min_words
        if tells["words"] > 0:
            nonempty_texts.append(text)
        per_sample.append(
            {
                "id": sample["id"],
                "words": tells["words"],
                "length_ok": length_ok,
                "tells_hits": tells["total_hits"],
                "tells_per_1k": tells["total_per_1k"],
            }
        )
    total = len(samples)
    completed = sum(1 for r in per_sample if r["length_ok"])
    completion_rate = (completed / total) if total else 0.0
    mean_tells = statistics.fmean(r["tells_per_1k"] for r in per_sample if r["words"] > 0) if nonempty_texts else TELL_DECAY_SCALE * 4
    tell_cleanliness = math.exp(-mean_tells / TELL_DECAY_SCALE) if nonempty_texts else 0.0

    min_docs = max(2, min(3, len(nonempty_texts))) if len(nonempty_texts) >= 2 else 2
    phrases = compute_phrase_overuse(nonempty_texts, base, min_docs=min_docs, markdown=True)
    overused_per_doc = phrases["overused_count"] / max(1, len(nonempty_texts))
    phrase_diversity = 1.0 / (1.0 + 0.25 * overused_per_doc)

    composite = completion_rate * (0.65 * tell_cleanliness + 0.35 * phrase_diversity)
    return {
        "writing_proxy_mode": "tell_phrase_proxy",
        "stylometry_active": False,
        "score": round(composite, 6),
        "proxy_score": round(composite, 6),
        "completed": completed,
        "total": total,
        "completion_rate": round(completion_rate, 6),
        "mean_tells_per_1k": round(mean_tells, 3),
        "tell_cleanliness": round(tell_cleanliness, 6),
        "phrase_overused_count": phrases["overused_count"],
        "phrase_diversity": round(phrase_diversity, 6),
        "top_overused_phrases": phrases["top_overused"],
        "samples": per_sample,
    }


def parse_measure_stylo_output(stdout: str) -> dict[str, Any]:
    """Parse `slci/writing/measure.py stylo` stdout for Burrows' and Cosine Delta metrics."""
    parsed: dict[str, Any] = {}
    current: str | None = None
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        hdr = re.match(r"^==\s+(burrows|cosine)\s+delta\s+==$", line)
        if hdr:
            current = hdr.group(1)
            parsed[current] = {"candidate": None, "position": None, "auc": None, "usable": False}
            continue
        if current is None:
            continue
        m_cand = re.match(r"^candidate\s+([-+]?\d+(?:\.\d+)?|nan)$", line, flags=re.IGNORECASE)
        if m_cand:
            parsed[current]["candidate"] = float(m_cand.group(1))
            continue
        m_pos = re.match(
            r"^position,\s+floor median=0 ceiling median=1\s+([-+]?\d+(?:\.\d+)?|nan)$",
            line,
            flags=re.IGNORECASE,
        )
        if m_pos:
            parsed[current]["position"] = float(m_pos.group(1))
            continue
        m_auc = re.match(
            r"^AUC floor vs ceiling at \d+ words\s+([-+]?\d+(?:\.\d+)?|nan)$",
            line,
            flags=re.IGNORECASE,
        )
        if m_auc:
            auc_val = float(m_auc.group(1))
            parsed[current]["auc"] = auc_val
            if not math.isnan(auc_val) and auc_val >= MIN_USABLE_STYLO_AUC:
                parsed[current]["usable"] = True
            continue
        if line.startswith("NOT USABLE AT THIS LENGTH"):
            parsed[current]["usable"] = False
    return parsed


def apply_catalog_stylometry(w_summary: dict[str, Any], cat_cal: dict[str, Any] | None) -> dict[str, Any]:
    """Attach catalog calibration and upgrade to live calibrated stylometry when usable."""
    if cat_cal is None:
        return w_summary
    out = dict(w_summary)
    out["catalog_calibration"] = cat_cal
    stylo = cat_cal.get("stylometry") if isinstance(cat_cal, dict) else None
    cosine = stylo.get("cosine") if isinstance(stylo, dict) else None
    if (
        isinstance(cosine, dict)
        and cosine.get("usable") is True
        and isinstance(cosine.get("position"), (int, float))
        and math.isfinite(float(cosine["position"]))
    ):
        stylo_score = max(0.0, min(1.0, float(cosine["position"])))
        calibrated = float(out["completion_rate"]) * (
            0.45 * float(out["tell_cleanliness"])
            + 0.25 * float(out["phrase_diversity"])
            + 0.30 * stylo_score
        )
        out["writing_proxy_mode"] = "catalog_calibrated_stylometry"
        out["stylometry_active"] = True
        out["stylometry_score"] = round(stylo_score, 6)
        out["score"] = round(calibrated, 6)
    return out


def _find_py314(explicit: str | None) -> str | None:
    """Locate a Python >= 3.14 interpreter supporting `compression.zstd` for `measure.py`."""
    candidates = [explicit] if explicit else ["python3.14", "python3"]
    for cand in candidates:
        if not cand:
            continue
        exe = shutil.which(cand) or (cand if Path(cand).is_file() else None)
        if not exe:
            continue
        probe = subprocess.run(
            [exe, "-c", "from compression import zstd; print('ok')"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if probe.returncode == 0 and probe.stdout.strip() == "ok":
            return exe
    return None


def maybe_run_catalog_measure(
    slci_root: Path,
    catalog_path: Path | None,
    candidate_files: list[Path],
    *,
    py314_bin: str | None = None,
    stylo_set: str = DEFAULT_STYLO_SET,
    stylo_candidate: Path | None = None,
) -> dict[str, Any] | None:
    """Optionally run `slci/writing/measure.py` (`phrases` + `stylo`) against a local `catalog.db` (read-only)."""
    if catalog_path is None:
        return None
    resolved_catalog = _assert_open_path(catalog_path)
    resolved_measure = _assert_open_path(slci_root / "writing" / "measure.py")
    resolved_corpus = _assert_open_path(slci_root / "writing" / "corpus.json")
    resolved_files = [_assert_open_path(p) for p in candidate_files]
    resolved_stylo_cand = _assert_open_path(stylo_candidate) if stylo_candidate is not None else None
    if not resolved_catalog.is_file() or not resolved_files or not resolved_measure.is_file():
        return None
    py = _find_py314(py314_bin)
    if py is None:
        return {"skipped": "no Python >= 3.14 interpreter with compression.zstd available"}

    result: dict[str, Any] = {"ok": False, "baseline": "nonfiction-modern", "stylo_set": stylo_set}
    phrases_cmd = [
        py,
        str(resolved_measure),
        "--catalog",
        str(resolved_catalog),
        "--config",
        str(resolved_corpus),
        "phrases",
        "--baseline",
        "nonfiction-modern",
        "--markdown",
        "--min-docs",
        str(min(3, max(1, len(resolved_files)))),
        "--pool",
        *(str(p) for p in resolved_files),
    ]
    proc = subprocess.run(phrases_cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        result["phrases_error"] = (proc.stderr or proc.stdout)[-300:]
    else:
        sig_total = 0
        for m in re.finditer(r"n=\d+:\s+\d+\s+qualify,\s+(\d+)\s+with\s+z\s+>\s+1\.96", proc.stdout):
            sig_total += int(m.group(1))
        result["significant_ngrams"] = sig_total
        result["ok"] = True

    if resolved_stylo_cand is not None and resolved_stylo_cand.is_file():
        stylo_cmd = [
            py,
            str(resolved_measure),
            "--catalog",
            str(resolved_catalog),
            "--config",
            str(resolved_corpus),
            "stylo",
            "--set",
            stylo_set,
            "--candidate",
            str(resolved_stylo_cand),
            "--markdown",
        ]
        sproc = subprocess.run(stylo_cmd, capture_output=True, text=True, timeout=120)
        if sproc.returncode != 0:
            result["stylometry_error"] = (sproc.stderr or sproc.stdout)[-300:]
        else:
            result["stylometry"] = parse_measure_stylo_output(sproc.stdout)
            result["ok"] = True
    return result


def run_writing_controls() -> dict[str, Any]:
    """Verify DeltaModel separation, tell regex accuracy, phrase log-odds, and ranking order."""
    # 1. Stylometry separation control on two distinct synthetic author vocabularies.
    rng = random.Random(20261029)
    vocab_a = ["the", "and", "of", "in", "he", "was", "sea", "boat", "line", "sun", "water", "hand", "old", "man", "fish"]
    vocab_b = ["the", "and", "of", "in", "she", "had", "room", "tea", "letter", "parlor", "house", "aunt", "window", "clock", "garden"]
    weights_a = [10, 9, 6, 5, 8, 7, 6, 6, 5, 5, 5, 4, 5, 5, 6]
    weights_b = [8, 5, 9, 7, 9, 8, 6, 6, 5, 5, 5, 5, 5, 4, 6]
    profile_a = rng.choices(vocab_a, weights=weights_a, k=1200)
    refs = [rng.choices(vocab_b, weights=weights_b, k=800) for _ in range(4)]
    model = DeltaModel(profile_a, refs, mfw=20, cull=0.2)
    ceil_cos = [model.distances(rng.choices(vocab_a, weights=weights_a, k=150))[1] for _ in range(25)]
    floor_cos = [model.distances(rng.choices(vocab_b, weights=weights_b, k=150))[1] for _ in range(25)]
    stylo_auc = auc_lower_is_positive(ceil_cos, floor_cos)

    # 2. Clean vs slop vs empty pool scoring controls.
    clean_pool = [
        {"id": f"clean-{i}", "text": (txt + " ") * 2}
        for i, txt in enumerate(OPEN_REFERENCE_BASELINE[:3])
    ]
    slop_para = (
        "Crucially, this is not merely a small detail — it is a quiet shift, leaving engineers puzzled, "
        "a dynamic that underscores an intricate tapestry. Notably, we must delve deeper into the deeper "
        "question, revealing a nuanced testament rather than simple facts — ensuring every reader notices. "
    ) * 4
    slop_pool = [{"id": f"slop-{i}", "text": slop_para} for i in range(3)]
    empty_pool = [{"id": f"empty-{i}", "text": ""} for i in range(3)]

    clean_res = score_writing_pool(clean_pool)
    slop_res = score_writing_pool(slop_pool)
    empty_res = score_writing_pool(empty_pool)

    ok = (
        stylo_auc >= 0.90
        and clean_res["score"] > slop_res["score"] > empty_res["score"]
        and clean_res["mean_tells_per_1k"] < 5.0
        and slop_res["mean_tells_per_1k"] > 40.0
        and slop_res["phrase_overused_count"] > 0
        and empty_res["score"] == 0.0
    )
    return {
        "ok": ok,
        "stylo_auc": round(stylo_auc, 4),
        "clean_score": clean_res["score"],
        "slop_score": slop_res["score"],
        "empty_score": empty_res["score"],
        "slop_tells_per_1k": slop_res["mean_tells_per_1k"],
        "slop_overused_phrases": slop_res["phrase_overused_count"],
    }


# ---------------------------------------------------------------------------------------------
# Sub-suite 3: Fastest (open slci/fastest/toy/* executed inside RootlessBwrapSandbox)


def discover_open_fastest_problems(slci_root: Path, explicit: list[Path] | None = None) -> list[Path]:
    """Discover open fastest problem directories (guarding every resolved path before inspection)."""
    if explicit:
        dirs = [_assert_open_path(p) for p in explicit]
    else:
        toy_root = _assert_open_path(slci_root / "fastest" / "toy")
        dirs = []
        for entry in sorted(toy_root.iterdir()):
            resolved = _assert_open_path(entry)
            if resolved.is_dir():
                prob_file = _assert_open_path(resolved / "problem.py")
                if prob_file.is_file():
                    dirs.append(resolved)
    for d in dirs:
        prob_file = _assert_open_path(d / "problem.py")
        if not prob_file.is_file():
            raise ValueError(f"Fastest problem directory lacks problem.py: {d}")
    return dirs


def load_fastest_problem(slci_root: Path, problem_dir: Path) -> Any:
    """Load a fastest `problem.py` + persisted `ladder.json` matching `slci/fastest/fastest.py:111-121`."""
    resolved_dir = _assert_open_path(problem_dir)
    problem_py = _assert_open_path(resolved_dir / "problem.py")
    fastest_dir = str(_assert_open_path(slci_root / "fastest"))
    added = fastest_dir not in sys.path
    if added:
        sys.path.insert(0, fastest_dir)
    try:
        mod = _load_module_by_path(f"slci_fastest_{resolved_dir.name}", problem_py)
    finally:
        if added and fastest_dir in sys.path:
            sys.path.remove(fastest_dir)
    saved = _assert_open_path(resolved_dir / "ladder.json")
    if saved.exists():
        mod.SIZES = list(json.loads(saved.read_text(encoding="utf-8"))["sizes"])
    if not mod.SIZES or any(a >= b for a, b in zip(mod.SIZES, mod.SIZES[1:], strict=False)):
        raise ValueError(f"{resolved_dir}: SIZES must be nonempty and strictly increasing")
    return mod


def draw_fastest_instance(problem: Any, rng: random.Random, n: int, index: int) -> str | bytes:
    if len(inspect.signature(problem.generate).parameters) >= 3:
        return problem.generate(rng, n, index)
    return problem.generate(rng, n)


def build_fastest_prompt(problem_dir: Path, problem: Any) -> str:
    """Build a self-contained prompt from `statement.md` or `problem.py` metadata."""
    stmt = _assert_open_path(problem_dir / "statement.md")
    if stmt.is_file():
        base = stmt.read_text(encoding="utf-8").strip()
    else:
        doc = (problem.__doc__ or "").strip()
        bound = getattr(problem, "VALUE_BOUND", None)
        sizes = getattr(problem, "SIZES", [])
        base = (
            f"Build a fast exact solver `./solve` (built by `Makefile`) for problem `{problem_dir.name}`.\n"
            f"{doc}\n"
            f"Input format: an integer count N followed by N whitespace-separated signed decimal integers.\n"
            f"Output format: their exact decimal sum followed by a newline.\n"
            f"Sizes tested: {sizes}; value magnitude bound: {bound}."
        )
    return (
        f"{base}\n\n"
        "Return a `Makefile` and C/C++ source code using labeled fenced blocks (`### Makefile` and `### solve.c`), "
        "such that `make -B` compiles an executable named `./solve`."
    )


def extract_workspace_files(reply_text: str) -> dict[str, str]:
    """Extract `Makefile` and source files from a model reply for sandbox compilation."""
    files: dict[str, str] = {}
    # Pattern 1: explicit filename heading immediately preceding a fenced code block.
    labeled = re.finditer(
        r"(?:^|\n)\s*(?:#{1,4}\s*|\*\*|`)?(?:file:\s*)?([A-Za-z0-9_.\-/]+)(?:\*\*|`)?\s*:?\s*\n```([A-Za-z0-9_+\-]*)\r?\n(.*?)```",
        reply_text,
        flags=re.DOTALL,
    )
    for m in labeled:
        fname = m.group(1).strip().lstrip("./")
        if "/" in fname or fname.startswith(".") or ".." in fname:
            continue
        if fname == "Makefile" or fname.endswith((".c", ".cc", ".cpp", ".h", ".hpp", ".py")):
            files[fname] = m.group(3)

    if not files:
        # Pattern 2: unlabeled fenced blocks inferred by language tag.
        for lang, body in re.findall(r"```([A-Za-z0-9_+\-]*)\r?\n(.*?)```", reply_text, flags=re.DOTALL):
            tag = lang.strip().lower()
            if tag in ("makefile", "make"):
                files["Makefile"] = body
            elif tag == "c":
                files["solve.c"] = body
            elif tag in ("cpp", "c++", "cxx"):
                files["solve.cpp"] = body
            elif tag in ("python", "py"):
                files["solve.py"] = body

    # Auto-synthesize a clean Makefile if the model provided only a C/C++/Python source file.
    if "Makefile" not in files:
        if "solve.c" in files:
            files["Makefile"] = "solve: solve.c\n\t$(CC) -O3 solve.c -o solve\n"
        elif "solve.cpp" in files:
            files["Makefile"] = "solve: solve.cpp\n\t$(CXX) -O3 -std=c++17 solve.cpp -o solve\n"
        elif "solve.py" in files:
            files["Makefile"] = "solve: solve.py\n\tprintf '#!/bin/sh\\nexec /opt/venv/bin/python /sandbox/solve.py\\n' > solve && chmod +x solve\n"
    return files


def _open_memfd_or_temp(name: str, base_tmp_dir: str | None) -> Any:
    """Create a seekable in-memory file via `os.memfd_create` (falling back to TemporaryFile if unsupported)."""
    if hasattr(os, "memfd_create"):
        try:
            return open(os.memfd_create(name), "w+b")
        except OSError:
            pass
    return tempfile.TemporaryFile(dir=base_tmp_dir)


def run_fastest_solver_in_sandbox(
    sandbox: Any,
    workdir: str,
    stdin_bytes: bytes,
    *,
    time_limit_s: float,
    output_limit_bytes: int,
    core: int,
    binary: bool,
) -> tuple[str, float, bytes | str, str]:
    """Run `./solve` inside `RootlessBwrapSandbox` matching `fastest.py:194-243` timing, affinity, and byte I/O."""
    os.makedirs(os.path.join(workdir, ".home"), exist_ok=True)
    os.makedirs(os.path.join(workdir, ".tmp"), exist_ok=True)
    cmd = sandbox._build_argv(workdir, ("./solve",))

    mem_bytes = int(sandbox.mem_limit_mb) * 1024 * 1024
    as_bytes = mem_bytes if int(sandbox.mem_limit_mb) < 512 else max(mem_bytes, 4 * 1024 * 1024 * 1024)
    use_as_limit = not bool(getattr(sandbox, "use_systemd", False))

    def _limit_resources() -> None:
        os.sched_setaffinity(0, {core})
        if use_as_limit:
            resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
        # Leave 1 byte past the limit so oversized stdout is distinguishable from an exact-limit answer.
        resource.setrlimit(resource.RLIMIT_FSIZE, (output_limit_bytes + 1, output_limit_bytes + 1))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    with (
        _open_memfd_or_temp("stdin", getattr(sandbox, "base_tmp_dir", None)) as fin,
        _open_memfd_or_temp("stdout", getattr(sandbox, "base_tmp_dir", None)) as fout,
        _open_memfd_or_temp("stderr", getattr(sandbox, "base_tmp_dir", None)) as ferr,
    ):
        fin.write(stdin_bytes)
        fin.flush()
        fin.seek(0)
        started = time.perf_counter()
        child = subprocess.Popen(
            cmd,
            stdin=fin,
            stdout=fout,
            stderr=ferr,
            start_new_session=True,
            preexec_fn=_limit_resources,
        )
        timed_out = threading.Event()

        def _kill() -> None:
            timed_out.set()
            with contextlib.suppress(ProcessLookupError, OSError):
                os.killpg(child.pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError, OSError):
                child.kill()

        timer = threading.Timer(time_limit_s, _kill)
        timer.start()
        _, status, _ = os.wait4(child.pid, 0)
        seconds = round(time.perf_counter() - started, 4)
        timer.cancel()
        returncode = os.waitstatus_to_exitcode(status)

        if timed_out.is_set() or seconds > time_limit_s:
            return "timeout", seconds, b"" if binary else "", f"{seconds:.4f}s > {time_limit_s:.4f}s"

        ferr_size = os.fstat(ferr.fileno()).st_size
        ferr.seek(max(0, ferr_size - 4096))
        last_err = (ferr.read().decode("utf-8", errors="replace").strip().splitlines() or [""])[-1][:200]
        if os.fstat(fout.fileno()).st_size > output_limit_bytes:
            return "output_limit", seconds, b"" if binary else "", f"stdout exceeds {output_limit_bytes} bytes"
        if returncode != 0:
            return "crash", seconds, b"" if binary else "", f"exit {returncode}: {last_err}"
        fout.seek(0)
        raw_out = fout.read(output_limit_bytes)
    return "ok-run", seconds, raw_out if binary else raw_out.decode("utf-8", errors="replace"), last_err


def grade_fastest_in_sandbox(
    problem: Any,
    files: dict[str, str],
    *,
    sandbox: Any,
    seed: int = DEFAULT_SEED,
    core: int | None = None,
) -> dict[str, Any]:
    """Build and grade a candidate fastest solver strictly inside `RootlessBwrapSandbox`."""
    sizes = list(problem.SIZES)
    pinned_core = select_allowed_core(core)
    if not files or "Makefile" not in files:
        return {
            "build_ok": False,
            "core": pinned_core,
            "largest_n": None,
            "passed_rungs": 0,
            "total_rungs": len(sizes),
            "score": 0.0,
            "first_failure": "no_code",
            "instances": [],
        }

    if not getattr(sandbox, "bwrap_path", None):
        raise RuntimeError(
            "Open SLCI `fastest` grading requires a working `bwrap` binary in RootlessBwrapSandbox "
            "(container_nobody fallback has bwrap_path=None)."
        )
    binary = bool(getattr(problem, "BINARY", False))
    time_limit_s = float(problem.TIME_LIMIT_S)
    output_limit = int(getattr(problem, "OUTPUT_LIMIT_BYTES", FASTEST_OUTPUT_LIMIT_BYTES))
    sess = sandbox.open_session()
    try:
        for rel, content in files.items():
            sess.write_file(rel, content)
        solve_bin = Path(sess.workdir) / "solve"
        if solve_bin.is_dir() and not solve_bin.is_symlink():
            return {
                "build_ok": False,
                "core": pinned_core,
                "build_seconds": 0.0,
                "build_error": "./solve is a directory, not an executable",
                "largest_n": None,
                "passed_rungs": 0,
                "total_rungs": len(sizes),
                "score": 0.0,
                "first_failure": "build",
                "instances": [],
            }
        solve_bin.unlink(missing_ok=True)
        t_build = time.perf_counter()
        built = sandbox._exec_in_bwrap(
            sess.workdir,
            ("make", "-B"),
            b"",
            timeout=FASTEST_BUILD_TIMEOUT_S,
            fsize_bytes=sandbox.fsize_bytes,
        )
        build_s = round(time.perf_counter() - t_build, 3)
        if built.returncode != 0 or built.timed_out or built.error or not solve_bin.is_file():
            return {
                "build_ok": False,
                "core": pinned_core,
                "build_seconds": build_s,
                "build_error": (built.stderr or built.error or built.stdout)[:300],
                "largest_n": None,
                "passed_rungs": 0,
                "total_rungs": len(sizes),
                "score": 0.0,
                "first_failure": "build",
                "instances": [],
            }

        rng = random.Random(seed)
        instances_log: list[dict[str, Any]] = []
        largest_n: int | None = None
        passed_rungs = 0
        first_failure: str | None = None

        for n in sizes:
            rung_ok = True
            for index in range(int(problem.INSTANCES_PER_SIZE)):
                inst = draw_fastest_instance(problem, rng, n, index)
                stdin_bytes = inst if isinstance(inst, bytes) else inst.encode("utf-8")
                outcome, elapsed, output, detail = run_fastest_solver_in_sandbox(
                    sandbox,
                    sess.workdir,
                    stdin_bytes,
                    time_limit_s=time_limit_s,
                    output_limit_bytes=output_limit,
                    core=pinned_core,
                    binary=binary,
                )
                if outcome == "ok-run":
                    ok, check_detail = problem.check(inst, output, problem.reference(inst))
                    outcome = "ok" if ok else "wrong"
                    detail = check_detail
                instances_log.append({"n": n, "index": index, "outcome": outcome, "seconds": elapsed, "detail": detail})
                if outcome != "ok":
                    rung_ok = False
                    first_failure = first_failure or outcome
                    break
            if not rung_ok:
                break
            largest_n = n
            passed_rungs += 1

        return {
            "build_ok": True,
            "core": pinned_core,
            "build_seconds": build_s,
            "largest_n": largest_n,
            "passed_rungs": passed_rungs,
            "total_rungs": len(sizes),
            "score": round(passed_rungs / max(1, len(sizes)), 6),
            "first_failure": first_failure,
            "instances": instances_log,
        }
    finally:
        sess.close()


def _make_sandbox() -> Any:
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from halo.environments.sandbox.rootless_bwrap import RootlessBwrapSandbox  # noqa: PLC0415

    return RootlessBwrapSandbox(mem_limit_mb=FASTEST_MEM_LIMIT_MB, tasks_max=FASTEST_TASKS_MAX)


def run_fastest_controls(slci_root: Path, *, seed: int = DEFAULT_SEED, core: int | None = None) -> dict[str, Any]:
    """Verify positive (`FAST_REFERENCE`), wrong-answer, and broken-build controls in `RootlessBwrapSandbox`."""
    problem_dirs = discover_open_fastest_problems(slci_root)
    pinned_core = select_allowed_core(core)
    sandbox = _make_sandbox()
    details: dict[str, Any] = {}
    all_ok = bool(problem_dirs)
    wrong_files = {
        "Makefile": "solve: solve.c\n\t$(CC) -O2 solve.c -o solve\n",
        "solve.c": '#include <stdio.h>\nint main(void){puts("999999999999999999999");return 0;}\n',
    }
    broken_files = {
        "Makefile": "solve: solve.c\n\t$(CC) -O2 solve.c -o solve\n",
        "solve.c": "this is not valid C code;\n",
    }
    for pdir in problem_dirs:
        prob = load_fastest_problem(slci_root, pdir)
        ref_res = grade_fastest_in_sandbox(prob, dict(prob.FAST_REFERENCE), sandbox=sandbox, seed=seed, core=pinned_core)
        wrong_res = grade_fastest_in_sandbox(prob, wrong_files, sandbox=sandbox, seed=seed, core=pinned_core)
        broken_res = grade_fastest_in_sandbox(prob, broken_files, sandbox=sandbox, seed=seed, core=pinned_core)
        p_ok = (
            ref_res["build_ok"]
            and ref_res["total_rungs"] == len(prob.SIZES)
            and ref_res["passed_rungs"] >= 1
            and wrong_res["build_ok"]
            and wrong_res["first_failure"] == "wrong"
            and wrong_res["passed_rungs"] == 0
            and not broken_res["build_ok"]
            and broken_res["first_failure"] == "build"
        )
        all_ok = all_ok and p_ok
        details[pdir.name] = {
            "ok": p_ok,
            "core": pinned_core,
            "total_rungs": ref_res["total_rungs"],
            "passed_rungs": ref_res["passed_rungs"],
            "reference_passed_rungs": f"{ref_res['passed_rungs']}/{ref_res['total_rungs']}",
            "reference_largest_n": ref_res["largest_n"],
            "wrong_first_failure": wrong_res["first_failure"],
            "broken_first_failure": broken_res["first_failure"],
        }
    return {"ok": all_ok, "core": pinned_core, "problems": details}


# ---------------------------------------------------------------------------------------------
# Composite Open SLCI Index, Comparison & Markdown


def compute_open_slci_index(suites_summary: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute equal-weighted composite Open SLCI Index across all evaluated open sub-suites."""
    if not suites_summary:
        return {"open_slci_index": 0.0, "weights": {}}
    weight = 1.0 / len(suites_summary)
    weights = {k: round(weight, 6) for k in sorted(suites_summary)}
    index = sum(float(suites_summary[k]["score"]) * weight for k in suites_summary)
    return {"open_slci_index": round(index, 6), "weights": weights}


def compute_comparison(current: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    """Compute Before-vs-After deltas for the Open SLCI Index after validating comparable settings."""
    cur_set = current.get("settings") or {}
    bef_set = before.get("settings") or {}
    if sorted(current.get("suites") or {}) != sorted(before.get("suites") or {}):
        raise ValueError(
            f"Incompatible Open SLCI suite sets: current={sorted(current.get('suites') or {})} "
            f"vs before={sorted(before.get('suites') or {})}"
        )
    required_keys = ("seed", "per_family", "temperature", "top_p", "max_new", "kv_mode", "effort")
    for key in required_keys:
        if key not in cur_set or key not in bef_set:
            raise ValueError(
                f"Missing required Open SLCI comparability setting {key!r}: "
                f"current_has={key in cur_set} before_has={key in bef_set}"
            )
        if cur_set[key] != bef_set[key]:
            raise ValueError(f"Incompatible Open SLCI setting {key!r}: current={cur_set[key]} vs before={bef_set[key]}")
    for opt_key in ("numeric_families", "fastest_problems"):
        if cur_set.get(opt_key) != bef_set.get(opt_key):
            raise ValueError(
                f"Incompatible Open SLCI task filter {opt_key!r}: current={cur_set.get(opt_key)} vs before={bef_set.get(opt_key)}"
            )
    cur_w = (current.get("suites") or {}).get("writing") or {}
    bef_w = (before.get("suites") or {}).get("writing") or {}
    if (
        cur_w.get("writing_proxy_mode")
        and bef_w.get("writing_proxy_mode")
        and cur_w["writing_proxy_mode"] != bef_w["writing_proxy_mode"]
    ):
        raise ValueError(
            f"Incompatible Open SLCI writing calibration mode: {cur_w['writing_proxy_mode']} vs {bef_w['writing_proxy_mode']}"
        )
    cur_idx = float(current["open_slci_index"])
    bef_idx = float(before["open_slci_index"])
    suite_deltas: dict[str, dict[str, float]] = {}
    for name, data in sorted(current["suites"].items()):
        if name in before.get("suites", {}):
            b_score = float(before["suites"][name]["score"])
            a_score = float(data["score"])
            suite_deltas[name] = {
                "before": round(b_score, 6),
                "after": round(a_score, 6),
                "delta": round(a_score - b_score, 6),
            }
    return {
        "before_label": before.get("label") or (before.get("checkpoint") or {}).get("name"),
        "after_label": current.get("label") or (current.get("checkpoint") or {}).get("name"),
        "open_slci_index": {
            "before": round(bef_idx, 6),
            "after": round(cur_idx, 6),
            "delta": round(cur_idx - bef_idx, 6),
        },
        "suites": suite_deltas,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    """Render a compact Markdown report for the Open SLCI Index."""
    lines = [
        "# Open SLCI Index Summary",
        "",
        f"- Label: `{summary['label']}`",
        f"- Composite Open SLCI Index: **{summary['open_slci_index']:.4f}**",
        f"- Settings: kv=`{summary['settings']['kv_mode']}`, effort=`{summary['settings']['effort']}`, "
        f"max_new=`{summary['settings']['max_new']}`, seed=`{summary['settings']['seed']}`",
        "",
    ]
    writing_info = summary.get("suites", {}).get("writing")
    if isinstance(writing_info, dict) and writing_info.get("writing_proxy_mode"):
        lines.append(f"- Writing mode: `{writing_info['writing_proxy_mode']}` (stylometry_active=`{writing_info.get('stylometry_active', False)}`)")
        lines.append("")
    comp = summary.get("comparison")
    if comp:
        lines.extend(
            [
                "| Suite | Before | After | Delta |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, row in comp["suites"].items():
            lines.append(f"| {name} | {row['before']:.4f} | **{row['after']:.4f}** | {row['delta']:+.4f} |")
        idx = comp["open_slci_index"]
        lines.append(f"| **Open SLCI Index** | {idx['before']:.4f} | **{idx['after']:.4f}** | {idx['delta']:+.4f} |")
    else:
        lines.extend(["| Suite | Score |", "|---|---:|"])
        for name, data in sorted(summary["suites"].items()):
            lines.append(f"| {name} | **{data['score']:.4f}** |")
        lines.append(f"| **Open SLCI Index** | **{summary['open_slci_index']:.4f}** |")
    return "\n".join(lines) + "\n"


def _generate_reply(
    engine: Any,
    tok: Any,
    prompt: str,
    *,
    effort: float,
    max_new: int,
    kv_mode: str,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    prompt_txt = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=effort,
    )
    prefix = tok.encode(prompt_txt, add_special_tokens=False)
    eff_max_new = int(max_new) if int(max_new) > 0 else DEFAULT_MAX_NEW
    t0 = time.perf_counter()
    if temperature <= 0.0:
        ids, cache, _ = engine.generate_greedy_fast(prefix, max_new_tokens=eff_max_new, kv_mode=kv_mode, use_graph=True)
        del cache
    else:
        seqs, _, _ = engine.generate_batch_sampled(
            prefix,
            num_streams=1,
            max_new_tokens=eff_max_new,
            kv_mode=kv_mode,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            eos_token_id=EOS_TOKEN_ID,
            use_graph=True,
        )
        ids = list(seqs[0])
    wall_s = round(time.perf_counter() - t0, 4)
    seq = ids[: ids.index(EOS_TOKEN_ID) + 1] if EOS_TOKEN_ID in ids else ids
    finished_eos = bool(seq and seq[-1] == EOS_TOKEN_ID)
    raw = tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    parsed = parse_native_completion(raw, finished_eos=finished_eos)
    return {
        "text": parsed["final_text"],
        "extraction_status": parsed["status"],
        "partial_final_chars": len(parsed["partial_final_text"]),
        "finish_reason": "eos" if finished_eos else "length",
        "tokens": len(seq),
        "raw_token_ids": seq,
        "seconds": wall_s,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--slci-root", type=Path, default=None, help="Path to SLCI checkout (or set SLCI_ROOT)")
    p.add_argument("--catalog", type=Path, default=None, help="Optional prose corpus catalog.db (or set SLCI_CATALOG)")
    p.add_argument("--stylo-set", default=DEFAULT_STYLO_SET, help="Stylometry set name in writing/corpus.json when catalog is present")
    p.add_argument("--tell-patterns", type=Path, default=None, help="Optional measure.py TSV tell pattern file")
    p.add_argument("--py314-bin", default=None, help="Optional Python >= 3.14 executable for measure.py catalog mode")
    p.add_argument("--suites", default=",".join(DEFAULT_SUITES), help="Comma-separated open suites: numeric,writing,fastest")
    p.add_argument("--controls", action="store_true", help="Run CPU-only control checks on all enabled graders/parsers")

    # Box-12 checkpoint / generation options
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from halo.env import env_str as _env_str  # noqa: PLC0415

    p.add_argument("--base", type=Path, default=_env_str("SGLANG_TRELLIS_BASE_DIR"))
    p.add_argument("--checkpoint", type=Path, default=_env_str("SGLANG_TRELLIS_CKPT_DIR"))
    p.add_argument("--signs", type=Path, default=_env_str("SGLANG_TRELLIS_TQ_SIGNS"))
    p.add_argument("--out", type=Path, default=None, help="Fresh output directory for summary.json/summary.md")
    p.add_argument("--label", default=None)
    p.add_argument("--kv-mode", choices=("tq", "bf16"), default=DEFAULT_KV_MODE)
    p.add_argument("--effort", type=float, default=DEFAULT_EFFORT)
    p.add_argument("--max-new", type=int, default=DEFAULT_MAX_NEW, help="Max new tokens per reply (default 1048576 full model context; 0 = 1048576)")
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--per-family", type=int, default=DEFAULT_PER_FAMILY)
    p.add_argument("--numeric-families", default=None, help="Optional comma-separated calculator family subset")
    p.add_argument("--fastest-problems", type=Path, nargs="+", default=None, help="Optional open fastest problem dirs")
    p.add_argument("--core", type=int, default=None, help="Optional pinned CPU core (must be in sched_getaffinity)")
    p.add_argument("--compare", type=Path, default=None, help="Prior summary.json for Before/After comparison")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = [s for s in suites if s not in DEFAULT_SUITES]
    if unknown:
        raise SystemExit(f"Unsupported suites: {unknown}; choose from {DEFAULT_SUITES}")

    slci_root = resolve_slci_root(args.slci_root)
    raw_catalog = args.catalog or (Path(os.environ["SLCI_CATALOG"]) if os.environ.get("SLCI_CATALOG") else None)
    catalog_path = _assert_open_path(raw_catalog) if raw_catalog is not None else None
    tell_patterns_path = _assert_open_path(args.tell_patterns) if args.tell_patterns is not None else None
    compare_path = _assert_open_path(args.compare) if args.compare is not None else None
    fastest_explicit = [_assert_open_path(p) for p in args.fastest_problems] if args.fastest_problems else None

    if args.controls:
        ctrl: dict[str, Any] = {"schema": SCHEMA_VERSION, "mode": "controls", "suites": {}}
        if "numeric" in suites:
            ctrl["suites"]["numeric"] = run_numeric_controls(slci_root, seed=args.seed)
        if "writing" in suites:
            ctrl["suites"]["writing"] = run_writing_controls()
        if "fastest" in suites:
            ctrl["suites"]["fastest"] = run_fastest_controls(slci_root, seed=args.seed, core=args.core)
        ctrl["all_ok"] = all(bool(v.get("ok")) for v in ctrl["suites"].values())
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "controls.json").write_text(json.dumps(ctrl, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ctrl, indent=2))
        return 0 if ctrl["all_ok"] else 1

    if args.out is None:
        raise SystemExit("--out is required unless --controls is set")
    if args.out.exists():
        raise SystemExit(f"--out already exists (use a fresh directory): {args.out}")
    if args.base is None or args.checkpoint is None:
        raise SystemExit("Provide --base and --checkpoint (or set SGLANG_TRELLIS_BASE_DIR / SGLANG_TRELLIS_CKPT_DIR)")

    sums_file = args.checkpoint / "SHA256SUMS"
    ckpt_sha = _sha256(sums_file) if sums_file.is_file() else "none"
    if sums_file.is_file():
        subprocess.run(["sha256sum", "--check", "--quiet", "SHA256SUMS"], cwd=args.checkpoint, check=True)

    from transformers import AutoTokenizer  # noqa: PLC0415

    native = importlib.import_module("sglang_trellis.native_backend")
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    weights = native.load_box12_wave32_checkpoint(
        str(args.base),
        str(args.checkpoint),
        device="cuda",
        tq_signs_path=str(args.signs) if args.signs else None,
        verify_table_sha=True,
    )
    engine = native.NativeBox12Engine(weights, max_batch=8)

    args.out.mkdir(parents=True, exist_ok=False)
    suites_summary: dict[str, dict[str, Any]] = {}

    if "numeric" in suites:
        numeric_mod, calc_mod = load_numeric_modules(slci_root)
        only = [x.strip() for x in args.numeric_families.split(",") if x.strip()] if args.numeric_families else None
        items = draw_numeric_items(numeric_mod, calc_mod, seed=args.seed, per_family=args.per_family, only_families=only)
        recs: list[dict[str, Any]] = []
        with (args.out / "numeric.jsonl").open("w", encoding="utf-8") as fh:
            for i, item in enumerate(items):
                gen = _generate_reply(
                    engine,
                    tok,
                    item["prompt"],
                    effort=args.effort,
                    max_new=args.max_new,
                    kv_mode=args.kv_mode,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed + i,
                )
                graded = grade_numeric_reply(numeric_mod, item, gen["text"])
                rec = {
                    **graded,
                    "finish_reason": gen["finish_reason"],
                    "extraction_status": gen["extraction_status"],
                    "partial_final_chars": gen["partial_final_chars"],
                    "tokens": gen["tokens"],
                    "raw_token_ids": gen["raw_token_ids"],
                    "seconds": gen["seconds"],
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                recs.append(rec)
        suites_summary["numeric"] = summarize_numeric(recs)

    if "writing" in suites:
        patterns = compile_tell_patterns(tell_patterns_path)
        wdir = args.out / "writing_samples"
        wdir.mkdir(parents=True, exist_ok=True)
        samples: list[dict[str, str]] = []
        sample_files: list[Path] = []
        fiction_texts: list[str] = []
        with (args.out / "writing.jsonl").open("w", encoding="utf-8") as fh:
            for i, item in enumerate(OPEN_WRITING_PROMPTS):
                gen = _generate_reply(
                    engine,
                    tok,
                    item["prompt"],
                    effort=args.effort,
                    max_new=args.max_new,
                    kv_mode=args.kv_mode,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed + 1000 + i,
                )
                out_file = wdir / f"{item['id']}.md"
                out_file.write_text(gen["text"], encoding="utf-8")
                sample_files.append(out_file)
                samples.append({"id": item["id"], "text": gen["text"]})
                if item.get("genre") == "fiction" and gen["text"].strip():
                    fiction_texts.append(gen["text"])
                fh.write(
                    json.dumps(
                        {
                            "id": item["id"],
                            "finish_reason": gen["finish_reason"],
                            "extraction_status": gen["extraction_status"],
                            "partial_final_chars": gen["partial_final_chars"],
                            "tokens": gen["tokens"],
                            "raw_token_ids": gen["raw_token_ids"],
                            "seconds": gen["seconds"],
                        }
                    )
                    + "\n"
                )
        w_summary = score_writing_pool(samples, patterns=patterns)
        stylo_pool_file = wdir / "_pooled_stylo_candidate.md"
        stylo_source_texts = fiction_texts if fiction_texts else [s["text"] for s in samples if s["text"].strip()]
        stylo_cand_path: Path | None = None
        if stylo_source_texts:
            stylo_pool_file.write_text("\n\n".join(stylo_source_texts) + "\n", encoding="utf-8")
            stylo_cand_path = stylo_pool_file
        cat_cal = maybe_run_catalog_measure(
            slci_root,
            catalog_path,
            sample_files,
            py314_bin=args.py314_bin,
            stylo_set=args.stylo_set,
            stylo_candidate=stylo_cand_path,
        )
        suites_summary["writing"] = apply_catalog_stylometry(w_summary, cat_cal)

    if "fastest" in suites:
        problem_dirs = discover_open_fastest_problems(slci_root, fastest_explicit)
        pinned_core = select_allowed_core(args.core)
        sandbox = _make_sandbox()
        fast_rows: dict[str, Any] = {}
        with (args.out / "fastest.jsonl").open("w", encoding="utf-8") as fh:
            for i, pdir in enumerate(problem_dirs):
                prob = load_fastest_problem(slci_root, pdir)
                prompt = build_fastest_prompt(pdir, prob)
                gen = _generate_reply(
                    engine,
                    tok,
                    prompt,
                    effort=args.effort,
                    max_new=args.max_new,
                    kv_mode=args.kv_mode,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed + 2000 + i,
                )
                files = extract_workspace_files(gen["text"])
                grade = grade_fastest_in_sandbox(
                    prob,
                    files,
                    sandbox=sandbox,
                    seed=args.seed,
                    core=pinned_core,
                )
                row = {
                    "problem": pdir.name,
                    **grade,
                    "finish_reason": gen["finish_reason"],
                    "extraction_status": gen["extraction_status"],
                    "partial_final_chars": gen["partial_final_chars"],
                    "tokens": gen["tokens"],
                    "raw_token_ids": gen["raw_token_ids"],
                    "seconds": gen["seconds"],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fast_rows[pdir.name] = row
        mean_fast = statistics.fmean(r["score"] for r in fast_rows.values()) if fast_rows else 0.0
        suites_summary["fastest"] = {
            "score": round(mean_fast, 6),
            "core": pinned_core,
            "problems": fast_rows,
        }

    comp_idx = compute_open_slci_index(suites_summary)
    summary: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "label": args.label or args.checkpoint.resolve().name,
        "checkpoint": {"name": args.checkpoint.resolve().name, "sha256sums": ckpt_sha},
        "settings": {
            "suites": suites,
            "kv_mode": args.kv_mode,
            "effort": args.effort,
            "max_new": args.max_new,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "per_family": args.per_family,
            "numeric_families": sorted(x.strip() for x in args.numeric_families.split(",") if x.strip()) if args.numeric_families else None,
            "fastest_problems": [p.name for p in fastest_explicit] if fastest_explicit else None,
        },
        **comp_idx,
        "suites": suites_summary,
    }
    if compare_path is not None:
        before = json.loads(compare_path.read_text(encoding="utf-8"))
        summary["comparison"] = compute_comparison(summary, before)

    md = render_markdown(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / "summary.md").write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

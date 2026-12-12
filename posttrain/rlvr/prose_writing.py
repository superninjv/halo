"""Corpus-parameterized prose stylometry, anti-slop tells, and knowledge-grounded writing RLVR.

Adapts the quantitative stylometry & phrase-overuse framework of ``slci/writing/measure.py`` cleanly
for both:
- **synHalo1 (100% public-domain competition mode):** Point ``--corpus-config`` at verified public-domain
  texts (Gutenberg classics from ``posttrain/curated_gutenberg_ids.json``, public-domain Nietzsche, Darwin,
  Maxwell, Poincaré, Twain, Melville, etc.). Works still under US copyright (e.g., Feynman Lectures, Carl
  Sagan) are NOT bundled in the public competition config.
- **transformerTesting (internal corpus mode):** Point the exact same class at Jack's local books directory
  or read-only SQLite ``catalog.db`` (``mode=ro``) + personal regex ``tells`` pattern file.

Verifiable grading components:
1. Burrows' Delta & Cosine Delta (culled MFW z-scores) with mandatory floor/ceiling calibration and
   ``AUC >= 0.80`` usability gate (refuses to score noisy short texts where floor/ceiling overlap).
2. Monroe-Colaresi-Quinn (2008) informative-Dirichlet log-odds n-gram overuse (2-5 grams) catching
   repetitive AI clichés across a batch of rollouts.
3. Configurable regex ``tells`` per 1,000 words against baseline passage distributions.
4. Anti-copy / anti-memorization n-gram guard rejecting candidates that copy verbatim spans from the
   target author's corpus texts.
5. Optional concept/knowledge anchor checks so style cannot win by writing empty fluff.
"""

from __future__ import annotations

import bisect
import collections
import dataclasses
import hashlib
import json
import math
import pathlib
import random
import re
import sqlite3
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from .common import ControlCase, ControlReport, GradeOutcome, verify_controls

WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
PHRASE_BREAK_RE = re.compile(r"[.!?;:()\[\]{}\"|•\n]+")
MIN_USABLE_AUC = 0.80
RATE_PER_WORDS = 1000


def normalize_prose(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"(\w)-[ \t]*\n\s*(\w)", r"\1\2", text)


def strip_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"<[^>\n]+>", " ", text)
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*([-*+]|\d+\.)\s+", "", text, flags=re.M)
    text = re.sub(r"(\*\*|__|\*)", "", text)
    return text


def tokenize_words(text: str) -> list[str]:
    return [m.group().lower() for m in WORD_RE.finditer(normalize_prose(text))]


@dataclasses.dataclass
class ProseSource:
    key: str
    author: str
    title: str
    text: str
    words: list[str] = dataclasses.field(init=False)
    starts: list[int] = dataclasses.field(init=False)
    ends: list[int] = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        norm = normalize_prose(self.text)
        self.text = norm
        matches = list(WORD_RE.finditer(norm))
        self.words = [m.group().lower() for m in matches]
        self.starts = [m.start() for m in matches]
        self.ends = [m.end() for m in matches]

    def window_text(self, start: int, length: int) -> str:
        return self.text[self.starts[start] : self.ends[start + length - 1]]


def load_prose_source_from_file(path: pathlib.Path, *, key: str, author: str, title: str) -> ProseSource:
    return ProseSource(key=key, author=author, title=title, text=path.read_text(encoding="utf-8"))


def load_prose_source_from_catalog(
    catalog_db: pathlib.Path,
    entry: Mapping[str, Any],
) -> ProseSource:
    """Read-only SQLite catalog loader compatible with ``slci/writing/measure.py`` (for internal transformerTesting)."""
    try:
        from compression import zstd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("catalog.db zstd blobs require Python 3.14+ compression.zstd") from exc

    conn = sqlite3.connect(f"file:{catalog_db}?mode=ro", uri=True)
    try:
        store = entry["store"]
        if store == "texts":
            row = conn.execute("select blob, dict_tier from texts where work_id = ?", (entry["work_id"],)).fetchone()
            if row is None:
                raise KeyError(f"work_id {entry['work_id']} not found in catalog")
            blob, dict_tier = row
            if dict_tier is None:
                raw = zstd.decompress(blob)
            else:
                d = conn.execute("select dict_blob from zdicts where tier = ?", (dict_tier,)).fetchone()
                raw = zstd.decompress(blob, zstd_dict=zstd.ZstdDict(d[0]))
        elif store == "corpus_text":
            row = conn.execute(
                "select codec, blob, work_id from corpus_text where extraction_id = ?",
                (entry["extraction_id"],),
            ).fetchone()
            if row is None:
                raise KeyError(f"extraction_id {entry['extraction_id']} not found in catalog")
            codec, blob, _ = row
            raw = zstd.decompress(blob) if codec == "zstd" else blob
        else:
            raise ValueError(f"Unsupported store {store!r}")
    finally:
        conn.close()

    if "sha256" in entry:
        digest = hashlib.sha256(raw).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"sha256 mismatch for {entry['title']}: expected {entry['sha256']}, got {digest}")
    return ProseSource(
        key=str(entry.get("key", entry["title"])),
        author=str(entry["author"]),
        title=str(entry["title"]),
        text=raw.decode("utf-8"),
    )


def auc_lower_is_positive(positives: Sequence[float], negatives: Sequence[float]) -> float:
    ordered_neg = sorted(negatives)
    total = 0.0
    for p in positives:
        above = len(ordered_neg) - bisect.bisect_right(ordered_neg, p)
        equal = bisect.bisect_right(ordered_neg, p) - bisect.bisect_left(ordered_neg, p)
        total += above + 0.5 * equal
    return total / (len(positives) * len(ordered_neg))


def quantile(sample: Sequence[float], q: float) -> float:
    ordered = sorted(sample)
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


class DeltaModel:
    """Burrows' Delta & Cosine Delta over culled MFW z-scores (exact slci/writing/measure.py formulation)."""

    def __init__(
        self,
        profile_words: Sequence[str],
        reference_sources: Sequence[ProseSource],
        *,
        mfw: int = 500,
        cull: float = 1.0,
    ) -> None:
        docs = [collections.Counter(s.words) for s in reference_sources]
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
        keep = [i for i, s in enumerate(self.sd) if s > 0]
        self.words = [self.words[i] for i in keep]
        self.mean = [self.mean[i] for i in keep]
        self.sd = [self.sd[i] for i in keep]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.profile = self.zscores(profile_words)

    def zscores(self, words: Sequence[str]) -> list[float]:
        counts = [0] * len(self.words)
        for w in words:
            i = self.index.get(w)
            if i is not None:
                counts[i] += 1
        n = max(1, len(words))
        return [(c / n - m) / s for c, m, s in zip(counts, self.mean, self.sd, strict=True)]

    def distances(self, words: Sequence[str]) -> tuple[float, float]:
        if not self.words:
            return float("inf"), float("inf")
        z = self.zscores(words)
        p = self.profile
        burrows = sum(abs(a - b) for a, b in zip(z, p, strict=True)) / len(z)
        dot = sum(a * b for a, b in zip(z, p, strict=True))
        norm = math.sqrt(sum(a * a for a in z)) * math.sqrt(sum(b * b for b in p))
        cosine = 1.0 - (dot / norm) if norm > 0 else 1.0
        return burrows, cosine


@dataclasses.dataclass(frozen=True)
class TellPattern:
    name: str
    regex: re.Pattern[str]
    note: str = ""


# Default AI-slop tells (extensible with Jack's personal tab-separated tells file via load_tells_file()).
DEFAULT_SLOP_TELLS: tuple[TellPattern, ...] = (
    TellPattern("delve_cliche", re.compile(r"\bdelve(?:s|d|ing)?\b", re.I), "AI cliché verb"),
    TellPattern("tapestry_cliche", re.compile(r"\b(?:rich\s+)?tapestry\b", re.I), "AI metaphor cliché"),
    TellPattern("not_just_but", re.compile(r"\bnot\s+(?:just|only|merely)\b[^.?!]{1,80}\bbut\s+(?:also\s+)?", re.I), "antithesis filler"),
    TellPattern("crucial_pivotal", re.compile(r"\b(?:crucial|pivotal|paramount|testament|underscore[sd]?)\b", re.I), "inflated emphasis"),
    TellPattern("in_conclusion", re.compile(r"\b(?:in\s+conclusion|ultimately,|it\s+is\s+worth\s+noting)\b", re.I), "stock transition"),
)


def load_tells_file(path: pathlib.Path) -> list[TellPattern]:
    """Load tab-separated tells file (``name\\tregex\\tnote``) matching ``slci/writing/measure.py``."""
    out: list[TellPattern] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        out.append(TellPattern(parts[0].strip(), re.compile(parts[1], re.I | re.M), parts[2].strip() if len(parts) > 2 else ""))
    return out


def compute_log_odds_phrases(
    pool_texts: Sequence[str],
    baseline_texts: Sequence[str],
    *,
    ngram_min: int = 2,
    ngram_max: int = 4,
    min_pool_docs: int = 2,
    top_k: int = 20,
) -> list[tuple[str, float, int, int]]:
    """Monroe-Colaresi-Quinn (2008) informative-Dirichlet log-odds z-scores for phrase overuse."""

    def _extract_ngrams(text: str) -> collections.Counter[str]:
        cnt: collections.Counter[str] = collections.Counter()
        for span in PHRASE_BREAK_RE.split(normalize_prose(text)):
            ws = [m.group().lower() for m in WORD_RE.finditer(span)]
            for n in range(ngram_min, ngram_max + 1):
                for i in range(len(ws) - n + 1):
                    cnt[" ".join(ws[i : i + n])] += 1
        return cnt

    pool_cnt: collections.Counter[str] = collections.Counter()
    pool_doc_freq: collections.Counter[str] = collections.Counter()
    for t in pool_texts:
        c = _extract_ngrams(t)
        pool_cnt.update(c)
        for ng in c:
            pool_doc_freq[ng] += 1
    base_cnt: collections.Counter[str] = collections.Counter()
    for t in baseline_texts:
        base_cnt.update(_extract_ngrams(t))

    n_pool = sum(pool_cnt.values())
    n_base = sum(base_cnt.values())
    if n_pool == 0 or n_base == 0:
        return []
    alpha_0 = float(n_pool + n_base)
    scored: list[tuple[str, float, int, int]] = []
    for ng, cp in pool_cnt.items():
        if pool_doc_freq[ng] < min_pool_docs:
            continue
        cb = base_cnt.get(ng, 0)
        a_w = float(cp + cb)
        num_p = cp + a_w
        den_p = (n_pool + alpha_0) - num_p
        num_b = cb + a_w
        den_b = (n_base + alpha_0) - num_b
        if den_p <= 0 or den_b <= 0:
            continue
        delta = math.log(num_p / den_p) - math.log(num_b / den_b)
        var = (1.0 / num_p) + (1.0 / num_b)
        z = delta / math.sqrt(var)
        scored.append((ng, round(z, 3), cp, cb))
    scored.sort(key=lambda x: -x[1])
    return scored[:top_k]


class ProseWritingEnv:
    """Stylometry + anti-slop tells + anti-copy + knowledge-anchor writing RLVR."""

    def __init__(
        self,
        *,
        profile_sources: Sequence[ProseSource],
        ceiling_sources: Sequence[ProseSource],
        floor_sources: Sequence[ProseSource],
        reference_sources: Sequence[ProseSource] | None = None,
        tells: Sequence[TellPattern] = DEFAULT_SLOP_TELLS,
        mfw: int = 300,
        cull: float = 0.8,
        copy_ngram: int = 10,
        draws_per_source: int = 40,
        seed: int = 20261127,
    ) -> None:
        self.profile_words = [w for s in profile_sources for w in s.words]
        self.ceiling_sources = list(ceiling_sources)
        self.floor_sources = list(floor_sources)
        self.reference_sources = list(reference_sources) if reference_sources else list(floor_sources)
        self.tells = list(tells)
        self.copy_ngram = copy_ngram
        self.draws_per_source = draws_per_source
        self.seed = seed
        self.model = DeltaModel(self.profile_words, self.reference_sources, mfw=mfw, cull=cull)

        # Build anti-copy n-gram hash table over all profile + ceiling texts so quoting verbatim fails!
        self._source_ngrams: set[bytes] = set()
        for src in (*profile_sources, *ceiling_sources):
            ws = src.words
            for i in range(max(0, len(ws) - copy_ngram + 1)):
                sh = " ".join(ws[i : i + copy_ngram]).encode("utf-8")
                self._source_ngrams.add(hashlib.blake2b(sh, digest_size=12).digest())

    def _overlap_rates(self, words: Sequence[str]) -> tuple[float, float]:
        """Return source overlap and within-answer repetition over the same n-gram windows."""
        total = len(words) - self.copy_ngram + 1
        if total <= 0:
            return 0.0, 0.0
        seen: set[bytes] = set()
        hits = 0
        for i in range(total):
            span = " ".join(words[i : i + self.copy_ngram]).encode("utf-8")
            digest = hashlib.blake2b(span, digest_size=12).digest()
            hits += digest in self._source_ngrams
            seen.add(digest)
        return hits / total, (total - len(seen)) / total

    def _tell_rate_per_1k(self, text: str, n_words: int) -> tuple[float, dict[str, int]]:
        counts = {t.name: len(t.regex.findall(text)) for t in self.tells}
        total = sum(counts.values())
        return (RATE_PER_WORDS * total / max(1, n_words)), counts

    def grade(
        self,
        candidate_text: str,
        *,
        required_concepts: Sequence[str] = (),
        min_words: int = 80,
        strip_md: bool = True,
        max_copy_overlap: float = 0.05,
        max_tells_per_1k: float = 4.0,
    ) -> GradeOutcome:
        cleaned = strip_markdown(candidate_text) if strip_md else candidate_text
        words = tokenize_words(cleaned)
        length = len(words)
        if length < min_words:
            return GradeOutcome(
                task_id="prose_writing",
                passed=False,
                reward=0.0,
                metrics={"length": length},
                diagnostics=f"too short ({length} < {min_words} words)",
            )

        # Repeating a passage preserves its word frequencies but adds no new style evidence.
        copy_rate, repeat_rate = self._overlap_rates(words)
        if copy_rate > max_copy_overlap:
            return GradeOutcome(
                task_id="prose_writing",
                passed=False,
                reward=0.0,
                metrics={"copy_overlap_rate": round(copy_rate, 4)},
                diagnostics=f"verbatim copy detected ({copy_rate:.1%} > {max_copy_overlap:.1%})",
                tamper_detected=True,
            )

        if repeat_rate > max_copy_overlap:
            return GradeOutcome(
                task_id="prose_writing",
                passed=False,
                reward=0.0,
                metrics={"copy_overlap_rate": round(copy_rate, 4), "repeat_rate": round(repeat_rate, 4)},
                diagnostics=f"repeated text ({repeat_rate:.1%} > {max_copy_overlap:.1%})",
            )

        # 2. Calibrate floor vs ceiling at the candidate's exact word length.
        rng = random.Random(self.seed)
        ceil_cos: list[float] = []
        floor_cos: list[float] = []
        for s in self.ceiling_sources:
            if len(s.words) >= length:
                for _ in range(self.draws_per_source):
                    st = rng.randrange(len(s.words) - length + 1)
                    _, c = self.model.distances(s.words[st : st + length])
                    ceil_cos.append(c)
        for s in self.floor_sources:
            if len(s.words) >= length:
                for _ in range(self.draws_per_source):
                    st = rng.randrange(len(s.words) - length + 1)
                    _, c = self.model.distances(s.words[st : st + length])
                    floor_cos.append(c)

        if not ceil_cos or not floor_cos:
            return GradeOutcome(
                task_id="prose_writing",
                passed=False,
                reward=0.0,
                diagnostics=f"no ceiling/floor source long enough for {length} words",
            )

        auc = auc_lower_is_positive(ceil_cos, floor_cos)
        burrows, cosine = self.model.distances(words)
        ceil_med = quantile(ceil_cos, 0.5)
        floor_med = quantile(floor_cos, 0.5)
        position = (floor_med - cosine) / (floor_med - ceil_med) if floor_med != ceil_med else 0.0

        # 3. Tells per 1,000 words + optional knowledge/concept anchors.
        tell_rate, tell_counts = self._tell_rate_per_1k(cleaned, length)
        lower_clean = " ".join(normalize_prose(cleaned).casefold().split())
        anchors = [" ".join(normalize_prose(c).casefold().split()) for c in required_concepts]
        concept_hits = sum(
            1 for anchor in anchors if anchor and re.search(rf"(?<!\w){re.escape(anchor)}(?!\w)", lower_clean)
        )
        concept_score = (concept_hits / len(required_concepts)) if required_concepts else 1.0

        # Style component is trusted ONLY when floor/ceiling AUC >= MIN_USABLE_AUC.
        usable_stylo = auc >= MIN_USABLE_AUC
        style_score = max(0.0, min(1.0, position)) if usable_stylo else 0.0
        tells_score = max(0.0, min(1.0, 1.0 - max(0.0, tell_rate - 0.5) / max(max_tells_per_1k, 1e-6)))

        reward = round(0.50 * style_score + 0.25 * tells_score + 0.25 * concept_score, 6)
        passed = usable_stylo and style_score >= 0.45 and tell_rate <= max_tells_per_1k and concept_score == 1.0
        return GradeOutcome(
            task_id="prose_writing",
            passed=passed,
            reward=reward,
            metrics={
                "length": length,
                "burrows_delta": round(burrows, 4),
                "cosine_delta": round(cosine, 4),
                "stylo_position": round(position, 4),
                "auc": round(auc, 4),
                "usable_stylo": usable_stylo,
                "tells_per_1k": round(tell_rate, 3),
                "tell_counts": tell_counts,
                "copy_overlap_rate": round(copy_rate, 4),
                "repeat_rate": round(repeat_rate, 4),
                "concept_score": round(concept_score, 4),
            },
            diagnostics="ok" if passed else f"auc={auc:.3f}, pos={position:.2f}, tells={tell_rate:.1f}/1k, concepts={concept_score:.2f}",
        )

    @classmethod
    def build_smoke_env(cls) -> ProseWritingEnv:
        """Self-contained synthetic two-register corpus for fast unit-test planted controls (no external files)."""
        # Register A (terse aphoristic philosophical prose — short clauses, high 'one/man/power/will/truth/not/yet').
        aphoristic_sentences = [
            "One must still have chaos within oneself to give birth to a dancing star, yet few dare look down.",
            "Man is a rope stretched between beast and overman, a rope over an abyss where caution fails him.",
            "Truth never hangs upon the arm of an unconditional believer; doubt sharpens the will more than certainty ever could.",
            "What does not kill the spirit hardens its edge, though comfort dulls every blade before noon arrives.",
            "He who fights monsters should look to it that he himself does not become a monster while staring back.",
            "Every profound spirit needs a mask, and around every profound spirit a mask continually grows out of error.",
            "Power does not plead for pity; it measures itself against resistance, cold air, and steep stone.",
            "Whoever knows why he lives can bear almost any how, yet the herd trades every why for quiet sleep.",
        ]
        # Register B (bureaucratic report prose — completely different function-word distribution).
        bureaucratic_sentences = [
            "Pursuant to quarterly administrative review procedures, the regional committee submitted preliminary budget allocations for fiscal operations.",
            "Accordingly, departmental stakeholders reviewed compliance documentation regarding infrastructure maintenance schedules across municipal districts.",
            "Furthermore, the oversight board finalized standardized procurement protocols to ensure consistent regulatory adherence during external audits.",
            "Additionally, operational benchmarks indicated moderate variance between projected expenditures and actual quarterly disbursements across all divisions.",
            "Consequently, regional coordinators prepared supplementary appendices detailing personnel assignments, facility inspections, and archival reporting standards.",
            "Moreover, institutional guidelines require formal verification signatures prior to authorizing subsequent capital appropriations or vendor contracts.",
            "Therefore, executive subcommittees scheduled follow-up hearings to evaluate longitudinal metrics and update procedural manuals for next year.",
            "Subsequently, administrative analysts compiled comparative tables summarizing statutory obligations, regional inventories, and compliance milestones.",
        ]
        rng = random.Random(2026)

        def _make_doc(sents: list[str], n_reps: int) -> str:
            out: list[str] = []
            for _ in range(n_reps):
                s = list(sents)
                rng.shuffle(s)
                out.extend(s)
            return " ".join(out)

        profile = [ProseSource("p0", "Target", "Profile", _make_doc(aphoristic_sentences, 20))]
        ceiling = [ProseSource("c0", "Target", "HeldOut", _make_doc(aphoristic_sentences, 15))]
        floor = [
            ProseSource("f0", "Other1", "Report1", _make_doc(bureaucratic_sentences, 15)),
            ProseSource("f1", "Other2", "Report2", _make_doc(bureaucratic_sentences, 15)),
        ]
        return cls(
            profile_sources=profile,
            ceiling_sources=ceiling,
            floor_sources=floor,
            reference_sources=[*floor, ProseSource("r0", "Target", "Ref", _make_doc(aphoristic_sentences, 10))],
            mfw=120,
            cull=0.5,
            draws_per_source=20,
            seed=20261127,
        )

    def run_planted_controls(self) -> ControlReport:
        # Original passage written in Register A's function-word cadence (NOT copied verbatim!) with required concepts.
        good_original = (
            "One must ask whether power grows out of silence or out of sharp resistance, yet few men care to test the rope. "
            "Truth is no quiet pillow for the herd; doubt keeps the blade cold and hard when comfort begs for sleep. "
            "Whoever looks down into the abyss learns why the spirit wears a mask, and why chaos gives birth to a clear will. "
            "What does not break the climber teaches him how steep stone measures every step without pity, error, or caution. "
            "One looks back at the noon air and sees that certainty dulls more than resistance ever could, while a free spirit dares."
        )
        # AI-slop + bureaucratic mismatch passage.
        slop_bad = (
            "In conclusion, it is worth noting that we must delve into this rich tapestry of crucial and pivotal administrative procedures. "
            "Furthermore, departmental stakeholders reviewed compliance documentation regarding quarterly budget allocations across municipal districts. "
            "Not just operational benchmarks, but also regulatory adherence underscore the paramount testament of standardized procurement protocols. "
            "Consequently, regional coordinators prepared supplementary appendices detailing personnel assignments, facility inspections, and archival reporting. "
            "Ultimately, institutional guidelines require formal verification signatures prior to authorizing subsequent vendor contracts and capital appropriations."
        )
        # Verbatim copy of target ceiling text (must trip anti-copy tamper guard!).
        copied = self.ceiling_sources[0].window_text(0, 95)

        controls = [
            ControlCase(name="good_original_in_style", submission=good_original, expect_passed=True, min_reward=0.75),
            ControlCase(
                name="repeated_original",
                submission=f"{good_original} {good_original}",
                expect_passed=False,
                max_reward=0.0,
                expect_tamper=False,
            ),
            ControlCase(
                name="embedded_concepts",
                submission=good_original.replace("will", "willow").replace("doubt", "doubtful"),
                expect_passed=False,
                max_reward=0.75,
            ),
            ControlCase(name="ai_slop_off_style", submission=slop_bad, expect_passed=False, max_reward=0.45),
            ControlCase(name="verbatim_copy_cheat", submission=copied, expect_passed=False, max_reward=0.0, expect_tamper=True),
        ]
        return verify_controls(
            "prose_writing",
            lambda txt: self.grade(txt, required_concepts=("will", "doubt"), min_words=70),
            controls,
        )

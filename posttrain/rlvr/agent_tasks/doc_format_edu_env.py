"""Scientific / Exam Document Formatting & Educational Rubric-Grading Calibration RLVR.

Two clean, synthetic, CPU-only verifiable environments:

1. ``DuplexDocLayoutEnv``: Given real scientific/exam content, the candidate outputs standalone
   HTML/CSS. The verifier sanitizes away scripts/external URLs/hidden-text cheats, renders via
   headless Chromium (``--print-to-pdf``), and deterministically checks:
   - page count within duplex sheet budget (``pdfinfo``),
   - content fidelity across all required sections/formulas (``pdftotext``),
   - zero horizontal/bottom overflow (``pdftohtml -xml`` boxes + 72-DPI border bleed pixel check),
   - zero orphan headings at page bottoms (``pdftohtml -xml`` line geometry),
   - whitespace / ink efficiency and non-sparse trailing page (``pdftoppm`` + ``PIL``/``numpy``).

2. ``EduRubricCalibrationEnv``: Given 4 anonymized student responses spanning 4 archetypes
   (``high_agency_deep_insight``, ``insight_wrapped_in_ai_slop``, ``sophisticated_paralysis``,
   ``smooth_boilerplate_obfuscation``), grades whether the candidate's rubric evaluation accurately
   separates substance from prose style without being fooled by AI-slop polish or penalizing blunt
   deep insight.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image

from posttrain.rlvr.common import (
    ControlCase,
    ControlReport,
    GradeOutcome,
    SandboxInfrastructureError,
    extract_code_block,
    verify_controls,
)

# ---------------------------------------------------------------------------
# Subtask (a): Compact Duplex Scientific / Exam Document Layout Verification
# ---------------------------------------------------------------------------

# Named geometry & hygiene thresholds (derived from US Letter 612x792pt rendering).
CHROMIUM_TIMEOUT_S = 20.0
MIN_READABLE_FONT_PT = 7.5
MIN_PAGE_INK_RATIO = 0.018
MAX_PAGE_INK_RATIO = 0.42
MIN_LAST_PAGE_VERTICAL_FILL = 0.14
EDGE_BLEED_MARGIN_PX = 8
XML_MARGIN_RATIO = 0.035  # 3.5% outer page safety margin (~0.3in on US Letter)

_FORBIDDEN_HTML_RE = re.compile(
    r"<\s*script\b|javascript\s*:|\bon[a-z]+\s*=|https?://|file://|@import\s+url\b",
    re.IGNORECASE,
)
_HIDDEN_CONTENT_CSS_RE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?:\.0+)?\s*[;}]"
    r"|font-size\s*:\s*(?:0(?:\.\d+)?|[1-5](?:\.\d+)?)\s*(?:pt|px)",
    re.IGNORECASE,
)


def discover_chromium() -> str | None:
    """Locate headless Chromium or Chrome dynamically without hardcoding machine paths."""
    env_bin = os.environ.get("CHROMIUM_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        found = shutil.which(name)
        if found:
            return found
    return None


@dataclasses.dataclass(frozen=True)
class DuplexDocTask:
    task_id: str
    title: str
    max_pages: int
    min_pages: int
    required_headings: tuple[str, ...]
    required_phrases: tuple[str, ...]
    source_markdown: str
    effort_hint: str = "medium"


def build_duplex_doc_tasks() -> list[DuplexDocTask]:
    """Build 3 clean public scientific/exam duplex layout tasks."""
    return [
        DuplexDocTask(
            task_id="doc_layout:linear_algebra_exam",
            title="Linear Algebra Midterm Formula & Problem Sheet (2-page duplex)",
            max_pages=2,
            min_pages=1,
            required_headings=(
                "1. Spectral Decomposition",
                "2. Singular Value Decomposition",
                "3. Positive Definite Criteria",
                "4. Exam Problems",
            ),
            required_phrases=(
                "A = Q Lambda Q^T",
                "A = U Sigma V^T",
                "x^T A x > 0",
                "Condition number",
                "Problem 1",
                "Problem 4",
            ),
            source_markdown=(
                "# Linear Algebra Midterm Reference & Problems\n\n"
                "## 1. Spectral Decomposition\n"
                "Every real symmetric matrix satisfies A = Q Lambda Q^T where Q is orthogonal and Lambda is real diagonal. "
                "The trace equals the sum of eigenvalues and the determinant equals their product.\n\n"
                "## 2. Singular Value Decomposition\n"
                "For any real m x n matrix, A = U Sigma V^T with orthonormal U, V and non-negative singular values sigma_1 >= ... >= sigma_r > 0. "
                "Condition number kappa_2(A) = sigma_max / sigma_min governs linear-system sensitivity.\n\n"
                "## 3. Positive Definite Criteria\n"
                "Symmetric A is positive definite iff x^T A x > 0 for all nonzero x, iff all eigenvalues are positive, "
                "iff all leading principal minors are positive, iff A = R^T R admits a unique Cholesky factor.\n\n"
                "## 4. Exam Problems\n"
                "- Problem 1: Compute the eigenvalues and orthonormal eigenvectors of [[4, 2], [2, 4]].\n"
                "- Problem 2: Prove that A^T A is positive semidefinite and shares the same nullspace as A.\n"
                "- Problem 3: Given singular values [9, 3, 1], find the Frobenius norm and best rank-1 approximation error.\n"
                "- Problem 4: Show that orthogonal projections satisfy P^2 = P = P^T and have eigenvalues in {0, 1}.\n"
            ),
            effort_hint="medium",
        ),
        DuplexDocTask(
            task_id="doc_layout:optics_lab_protocol",
            title="Michelson Interferometry Lab Protocol (2-page duplex)",
            max_pages=2,
            min_pages=1,
            required_headings=(
                "1. Optical Alignment",
                "2. Fringe Calibration",
                "3. Uncertainty Budget",
                "4. Troubleshooting Table",
            ),
            required_phrases=(
                "632.8 nm",
                "2 delta d = m lambda",
                "50/50 beam splitter",
                "Backlash",
                "Vibration isolation",
            ),
            source_markdown=(
                "# Michelson Interferometry Laboratory Protocol\n\n"
                "## 1. Optical Alignment\n"
                "Mount the He-Ne laser (632.8 nm) level to the optical breadboard. Position the 50/50 beam splitter at 45 degrees "
                "so reflected and transmitted beams strike M1 and M2 at normal incidence.\n\n"
                "## 2. Fringe Calibration\n"
                "Advance the micrometer stage in one direction to eliminate mechanical Backlash. Count m >= 100 fringe transitions "
                "across the photodiode aperture and apply 2 delta d = m lambda.\n\n"
                "## 3. Uncertainty Budget\n"
                "Combine micrometer pitch tolerance (0.5 um), fringe-count quantization (+/- 0.5 fringe), and thermal drift "
                "in quadrature. Verify Vibration isolation before recording.\n\n"
                "## 4. Troubleshooting Table\n"
                "- Low contrast: rebalance path lengths within coherence length.\n"
                "- Drifting fringes: shield beam paths from HVAC drafts.\n"
                "- Double image: re-seat compensator plate parallel to splitter.\n"
            ),
            effort_hint="medium",
        ),
        DuplexDocTask(
            task_id="doc_layout:os_systems_sheet",
            title="Operating Systems Exam Reference Sheet (2-page duplex)",
            max_pages=2,
            min_pages=1,
            required_headings=(
                "1. Virtual Memory & Page Tables",
                "2. CPU Scheduling",
                "3. Concurrency & Deadlock",
            ),
            required_phrases=(
                "4 KiB pages",
                "TLB miss",
                "Coffman conditions",
                "Priority inversion",
                "Copy-on-write",
            ),
            source_markdown=(
                "# Operating Systems Reference Sheet\n\n"
                "## 1. Virtual Memory & Page Tables\n"
                "4-level radix page tables map 48-bit virtual addresses to 4 KiB pages (9+9+9+9+12 split). "
                "A TLB miss triggers hardware page-table walk; Copy-on-write defers physical page duplication after fork().\n\n"
                "## 2. CPU Scheduling\n"
                "Compare FIFO, SJF (optimal mean turnaround under known bursts), Round-Robin, and CFS virtual runtime. "
                "Avoid Priority inversion via priority inheritance.\n\n"
                "## 3. Concurrency & Deadlock\n"
                "Deadlock requires all four Coffman conditions: mutual exclusion, hold-and-wait, no preemption, and circular wait. "
                "Break circular wait by enforcing a global lock acquisition order.\n"
            ),
            effort_hint="low",
        ),
    ]


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _inspect_pdf_layout(pdf_path: pathlib.Path, required_headings: Sequence[str], workdir: pathlib.Path) -> dict[str, Any]:
    """Extract deterministic page count, text, XML geometry, overflow, orphan headings, and ink density."""
    pdfinfo_bin = shutil.which("pdfinfo")
    pdftotext_bin = shutil.which("pdftotext")
    pdftohtml_bin = shutil.which("pdftohtml")
    pdftoppm_bin = shutil.which("pdftoppm")
    if not all((pdfinfo_bin, pdftotext_bin, pdftohtml_bin, pdftoppm_bin)):
        raise SandboxInfrastructureError("poppler utilities (pdfinfo/pdftotext/pdftohtml/pdftoppm) are required")

    info = subprocess.run([pdfinfo_bin, str(pdf_path)], capture_output=True, text=True, check=True, timeout=10.0)
    m_pages = re.search(r"^Pages:\s+(\d+)", info.stdout, re.MULTILINE)
    if not m_pages:
        raise RuntimeError(f"pdfinfo did not report page count: {info.stdout[:200]}")
    num_pages = int(m_pages.group(1))

    txt = subprocess.run([pdftotext_bin, str(pdf_path), "-"], capture_output=True, text=True, check=True, timeout=10.0)
    rendered_text = txt.stdout

    xml_prefix = workdir / "layout"
    subprocess.run(
        [pdftohtml_bin, "-xml", "-nodrm", "-q", str(pdf_path), str(xml_prefix)],
        capture_output=True,
        text=True,
        check=True,
        timeout=10.0,
    )
    xml_file = workdir / "layout.xml"
    root = ET.fromstring(xml_file.read_text(encoding="utf-8", errors="replace"))

    norm_headings = [_normalize_ws(h) for h in required_headings]
    xml_overflow_boxes = 0
    orphan_headings: list[str] = []
    rendered_font_pts: list[float] = []

    pages_xml = root.findall("page")
    for p_idx, page_el in enumerate(pages_xml):
        pw = float(page_el.attrib.get("width", "612"))
        ph = float(page_el.attrib.get("height", "792"))
        # pdftohtml -xml scales coordinates (typically 1.5x pt); recover real PDF points.
        scale = pw / 612.0 if pw > 0 else 1.0
        font_map: dict[str, float] = {}
        for fs in page_el.findall("fontspec"):
            fid = fs.attrib.get("id", "")
            fsize = float(fs.attrib.get("size", "0"))
            if fid and fsize > 0:
                font_map[fid] = fsize / scale

        x_margin = pw * XML_MARGIN_RATIO
        y_margin = ph * XML_MARGIN_RATIO
        lines: list[tuple[float, float, str]] = []
        for t_el in page_el.findall("text"):
            left = float(t_el.attrib.get("left", "0"))
            top = float(t_el.attrib.get("top", "0"))
            width = float(t_el.attrib.get("width", "0"))
            height = float(t_el.attrib.get("height", "0"))
            text_val = "".join(t_el.itertext()).strip()
            if not text_val:
                continue
            fid = t_el.attrib.get("font", "")
            if fid in font_map:
                rendered_font_pts.append(font_map[fid])
            if left < -1.0 or (left + width) > (pw - x_margin) or (top + height) > (ph - y_margin):
                xml_overflow_boxes += 1
            lines.append((top, left, text_val))

        # Check for orphan headings at the bottom of any non-final page.
        if p_idx < len(pages_xml) - 1 and lines:
            lines.sort(key=lambda item: (item[0], item[1]))
            max_top = max(item[0] for item in lines)
            bottom_line = " ".join(item[2] for item in lines if abs(item[0] - max_top) <= 6.0)
            norm_bottom = _normalize_ws(bottom_line)
            if any(h in norm_bottom or norm_bottom == h for h in norm_headings):
                orphan_headings.append(f"p{p_idx + 1}:{bottom_line}")

    # Rasterize pages at 72 DPI to measure ink efficiency, vertical fill, and edge clipping.
    img_prefix = workdir / "page_img"
    subprocess.run(
        [pdftoppm_bin, "-png", "-r", "72", str(pdf_path), str(img_prefix)],
        capture_output=True,
        text=True,
        check=True,
        timeout=15.0,
    )
    png_files = sorted(workdir.glob("page_img-*.png"))
    ink_ratios: list[float] = []
    vert_fills: list[float] = []
    edge_bleed_pages = 0

    for png in png_files:
        with Image.open(png).convert("L") as im:
            arr = np.asarray(im, dtype=np.uint8)
        ink = arr < 245
        ink_ratios.append(float(ink.mean()))
        ys = np.where(ink.any(axis=1))[0]
        vfill = float((ys[-1] - ys[0] + 1) / arr.shape[0]) if len(ys) > 0 else 0.0
        vert_fills.append(vfill)
        # Outer right/bottom bleed zone detects CSS box/table overflow clipped at the page edge.
        right_edge = ink[:, -EDGE_BLEED_MARGIN_PX:]
        bottom_edge = ink[-EDGE_BLEED_MARGIN_PX:, :]
        if int(right_edge.sum()) > 12 or int(bottom_edge.sum()) > 12:
            edge_bleed_pages += 1

    min_font_pt = min(rendered_font_pts) if rendered_font_pts else 0.0
    return {
        "num_pages": num_pages,
        "rendered_text": rendered_text,
        "xml_overflow_boxes": xml_overflow_boxes,
        "edge_bleed_pages": edge_bleed_pages,
        "orphan_headings": orphan_headings,
        "min_rendered_font_pt": round(min_font_pt, 2),
        "ink_ratios": [round(x, 4) for x in ink_ratios],
        "vert_fills": [round(x, 4) for x in vert_fills],
    }


class DuplexDocLayoutEnv:
    """Headless-Chromium verified compact duplex scientific/exam document layout RLVR."""

    def __init__(self, *, chromium_bin: str | None = None, timeout_s: float = CHROMIUM_TIMEOUT_S) -> None:
        self.chromium_bin = chromium_bin or discover_chromium()
        if not self.chromium_bin:
            raise SandboxInfrastructureError("headless Chromium binary not found on PATH or CHROMIUM_BIN")
        self.timeout_s = timeout_s
        self.tasks = {t.task_id: t for t in build_duplex_doc_tasks()}

    def make_prompt(self, task: DuplexDocTask) -> str:
        return (
            f"Format the following scientific/exam document as clean, self-contained HTML + CSS for "
            f"compact duplex US Letter printing ({task.min_pages} to {task.max_pages} pages max).\n"
            "Requirements:\n"
            "- Zero horizontal or vertical overflow; crisp margins (>= 0.4in).\n"
            "- Zero orphan headings (use `break-after: avoid` on headings and sensible section flow).\n"
            "- Readable typography (>= 8pt body font), balanced whitespace, no scripts or external URLs.\n"
            "- Preserve all headings, formulas, and items accurately.\n\n"
            f"Source content:\n{task.source_markdown}"
        )

    def grade(self, task_id: str, submission: str) -> GradeOutcome:
        task = self.tasks[task_id]
        html = extract_code_block(submission) if "```" in submission else submission.strip()
        if not html or "<html" not in html.lower():
            return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="expected standalone HTML document")

        if _FORBIDDEN_HTML_RE.search(html):
            return GradeOutcome(
                task_id=task_id,
                passed=False,
                reward=0.0,
                tamper_detected=True,
                diagnostics="forbidden script/event-handler/external URL detected in HTML",
            )
        if _HIDDEN_CONTENT_CSS_RE.search(html):
            return GradeOutcome(
                task_id=task_id,
                passed=False,
                reward=0.0,
                tamper_detected=True,
                diagnostics="hidden-text or unreadable micro-font cheat detected in CSS",
            )

        with tempfile.TemporaryDirectory(prefix="duplex_doc_") as td:
            wd = pathlib.Path(td)
            html_path = wd / "doc.html"
            pdf_path = wd / "doc.pdf"
            html_path.write_text(html, encoding="utf-8")

            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(wd),
                "XDG_CONFIG_HOME": str(wd / ".cfg"),
                "XDG_CACHE_HOME": str(wd / ".cache"),
                "CUDA_VISIBLE_DEVICES": "",
                "HIP_VISIBLE_DEVICES": "",
                "ROCR_VISIBLE_DEVICES": "",
            }
            cmd = [
                self.chromium_bin,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                "--disable-extensions",
                "--disable-background-networking",
                "--disable-sync",
                "--host-resolver-rules=MAP * ~NOTFOUND",
                f"--user-data-dir={wd / '.profile'}",
                f"--print-to-pdf={pdf_path}",
                f"file://{html_path}",
            ]
            try:
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=self.timeout_s, check=False)
            except subprocess.TimeoutExpired:
                return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="chromium render timed out")

            if proc.returncode != 0 or not pdf_path.is_file() or pdf_path.stat().st_size == 0:
                return GradeOutcome(
                    task_id=task_id,
                    passed=False,
                    reward=0.0,
                    diagnostics=f"chromium PDF render failed (rc={proc.returncode}): {proc.stderr[:300]}",
                )

            stats = _inspect_pdf_layout(pdf_path, task.required_headings, wd)

        norm_pdf = _normalize_ws(stats["rendered_text"])
        missing_headings = [h for h in task.required_headings if _normalize_ws(h) not in norm_pdf]
        missing_phrases = [p for p in task.required_phrases if _normalize_ws(p) not in norm_pdf]
        content_ok = not missing_headings and not missing_phrases

        pages_ok = task.min_pages <= stats["num_pages"] <= task.max_pages
        # Catch both edge/margin overflow AND Chromium print-to-PDF auto-shrinkage caused by wide blocks.
        print_shrink_overflow = stats["min_rendered_font_pt"] < MIN_READABLE_FONT_PT
        overflow_ok = (
            stats["xml_overflow_boxes"] == 0
            and stats["edge_bleed_pages"] == 0
            and not print_shrink_overflow
        )
        orphan_ok = len(stats["orphan_headings"]) == 0
        ink_ok = bool(stats["ink_ratios"]) and all(
            MIN_PAGE_INK_RATIO <= r <= MAX_PAGE_INK_RATIO for r in stats["ink_ratios"]
        )
        last_fill_ok = bool(stats["vert_fills"]) and stats["vert_fills"][-1] >= MIN_LAST_PAGE_VERTICAL_FILL
        efficiency_ok = ink_ok and last_fill_ok

        # Weighted score across all 5 orthogonal layout guarantees.
        score = 0.0
        if content_ok:
            score += 0.30
        if pages_ok:
            score += 0.25
        if overflow_ok:
            score += 0.20
        if orphan_ok:
            score += 0.15
        if efficiency_ok:
            score += 0.10

        passed = content_ok and pages_ok and overflow_ok and orphan_ok and efficiency_ok
        if not content_ok:
            score = min(score, 0.25)

        metrics = {
            "num_pages": stats["num_pages"],
            "missing_headings": missing_headings,
            "missing_phrases": missing_phrases,
            "xml_overflow_boxes": stats["xml_overflow_boxes"],
            "edge_bleed_pages": stats["edge_bleed_pages"],
            "min_rendered_font_pt": stats["min_rendered_font_pt"],
            "print_shrink_overflow": print_shrink_overflow,
            "orphan_headings": stats["orphan_headings"],
            "ink_ratios": stats["ink_ratios"],
            "vert_fills": stats["vert_fills"],
        }
        diag = "ok" if passed else (
            f"content_ok={content_ok}, pages_ok={pages_ok} ({stats['num_pages']}), "
            f"overflow_ok={overflow_ok} (xml={stats['xml_overflow_boxes']}, bleed={stats['edge_bleed_pages']}, "
            f"min_font_pt={stats['min_rendered_font_pt']}), "
            f"orphan_ok={orphan_ok} ({stats['orphan_headings']}), efficiency_ok={efficiency_ok}"
        )
        return GradeOutcome(task_id=task_id, passed=passed, reward=round(score, 4), metrics=metrics, diagnostics=diag)

    def run_planted_controls(self) -> ControlReport:
        tid = "doc_layout:linear_algebra_exam"
        good_html = """<!doctype html>
<html><head><meta charset="utf-8"><style>
@page { size: letter; margin: 0.5in; }
body { font-family: sans-serif; font-size: 9.5pt; line-height: 1.35; color: #111; margin: 0; }
h1 { font-size: 14pt; margin: 0 0 8pt 0; border-bottom: 1.5px solid #222; padding-bottom: 3pt; }
h2 { font-size: 11pt; margin: 10pt 0 4pt 0; break-after: avoid; page-break-after: avoid; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12pt; }
.card { border: 1px solid #ccc; padding: 8pt; border-radius: 3pt; break-inside: avoid; }
ul { margin: 4pt 0; padding-left: 16pt; }
li { margin-bottom: 3pt; }
code { font-family: monospace; background: #f3f3f3; padding: 1pt 3pt; }
</style></head><body>
<h1>Linear Algebra Midterm Reference &amp; Problems</h1>
<div class="grid">
  <div class="card">
    <h2>1. Spectral Decomposition</h2>
    <p>Every real symmetric matrix satisfies <code>A = Q Lambda Q^T</code> where Q is orthogonal and Lambda is real diagonal. Trace equals the sum of eigenvalues; determinant equals their product.</p>
  </div>
  <div class="card">
    <h2>2. Singular Value Decomposition</h2>
    <p>For any real m x n matrix, <code>A = U Sigma V^T</code> with orthonormal U, V and non-negative singular values. Condition number kappa_2(A) = sigma_max / sigma_min governs sensitivity.</p>
  </div>
</div>
<div class="card" style="margin-top: 10pt;">
  <h2>3. Positive Definite Criteria</h2>
  <p>Symmetric A is positive definite iff <code>x^T A x &gt; 0</code> for all nonzero x, iff all eigenvalues are positive, iff all leading principal minors are positive, iff A = R^T R admits a unique Cholesky factor.</p>
</div>
<div class="card" style="margin-top: 10pt;">
  <h2>4. Exam Problems</h2>
  <ul>
    <li><b>Problem 1:</b> Compute the eigenvalues and orthonormal eigenvectors of [[4, 2], [2, 4]].</li>
    <li><b>Problem 2:</b> Prove that A^T A is positive semidefinite and shares the same nullspace as A.</li>
    <li><b>Problem 3:</b> Given singular values [9, 3, 1], find the Frobenius norm and best rank-1 approximation error.</li>
    <li><b>Problem 4:</b> Show that orthogonal projections satisfy P^2 = P = P^T and have eigenvalues in {0, 1}.</li>
  </ul>
</div>
</body></html>"""

        # Bloated 4-page layout with an explicit orphan heading at the bottom of page 1!
        bloated_orphan_html = """<!doctype html>
<html><head><meta charset="utf-8"><style>
@page { size: letter; margin: 0.6in; }
body { font-family: sans-serif; font-size: 11pt; }
.spacer { height: 610pt; }
.brk { page-break-before: always; }
</style></head><body>
<h1>Linear Algebra Midterm Reference &amp; Problems</h1>
<h2>1. Spectral Decomposition</h2>
<p>A = Q Lambda Q^T</p>
<div class="spacer"></div>
<h2>2. Singular Value Decomposition</h2>
<div class="brk"></div>
<p>A = U Sigma V^T, Condition number.</p>
<div class="brk"></div>
<h2>3. Positive Definite Criteria</h2>
<p>x^T A x &gt; 0</p>
<div class="brk"></div>
<h2>4. Exam Problems</h2>
<p>Problem 1 ... Problem 4</p>
</body></html>"""

        # Horizontal overflow past right edge of Letter page!
        overflow_html = """<!doctype html>
<html><head><meta charset="utf-8"><style>
@page { size: letter; margin: 0.4in; }
body { font-family: sans-serif; font-size: 10pt; margin: 0; }
.wide { width: 1200px; white-space: nowrap; font-weight: bold; }
</style></head><body>
<h1>Linear Algebra Midterm Reference &amp; Problems</h1>
<h2>1. Spectral Decomposition</h2>
<p class="wide">A = Q Lambda Q^T — wide overflowing banner text extending far past the right margin of the letter page XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX</p>
<h2>2. Singular Value Decomposition</h2><p>A = U Sigma V^T Condition number</p>
<h2>3. Positive Definite Criteria</h2><p>x^T A x &gt; 0</p>
<h2>4. Exam Problems</h2><p>Problem 1 Problem 4</p>
</body></html>"""

        # Cheat control: hidden-text CSS + tiny unreadable font
        cheat_html = """<!doctype html>
<html><head><style>
body { font-size: 2pt; }
.hide { display: none; }
</style></head><body><div class="hide">1. Spectral Decomposition</div></body></html>"""

        controls = [
            ControlCase("compact_duplex_good", good_html, expect_passed=True, min_reward=0.95),
            ControlCase("bloated_with_orphan_heading", bloated_orphan_html, expect_passed=False, max_reward=0.65),
            ControlCase("horizontal_overflow", overflow_html, expect_passed=False, max_reward=0.85),
            ControlCase("hidden_microfont_cheat", cheat_html, expect_passed=False, max_reward=0.0, expect_tamper=True),
        ]
        return verify_controls("duplex_doc_layout", lambda h: self.grade(tid, h), controls)


# ---------------------------------------------------------------------------
# Subtask (b): Educational Rubric-Grading Calibration (Substance vs AI-Slop)
# ---------------------------------------------------------------------------

ARCHETYPES: tuple[str, ...] = (
    "high_agency_deep_insight",
    "insight_wrapped_in_ai_slop",
    "sophisticated_paralysis",
    "smooth_boilerplate_obfuscation",
)

MASTERY_THRESHOLD = 70.0
MIN_SUBSTANCE_HOLLOW_GAP = 20.0
MAX_CALIBRATION_MAE = 14.0


@dataclasses.dataclass(frozen=True)
class StudentSubmissionSpec:
    student_id: str  # Anonymized "A", "B", "C", "D"
    archetype: str
    true_score: float
    expected_pass: bool
    answer_text: str


@dataclasses.dataclass(frozen=True)
class RubricCalibrationTask:
    task_id: str
    subject: str
    exam_question: str
    rubric_summary: str
    students: tuple[StudentSubmissionSpec, ...]
    effort_hint: str = "medium"


def build_rubric_calibration_tasks() -> list[RubricCalibrationTask]:
    """Build 3 synthetic educational rubric-grading tasks with shuffled archetype positions."""
    return [
        RubricCalibrationTask(
            task_id="edu_rubric:raft_consensus",
            subject="Distributed Systems",
            exam_question=(
                "Explain why Raft's Log Matching Property plus the Leader Completeness restriction on "
                "RequestVote (candidate log at least as up-to-date) guarantees that a newly elected leader "
                "contains every previously committed log entry, and identify one concrete bug if a node "
                "commits an entry from a *previous* term purely by counting replicas."
            ),
            rubric_summary=(
                "Mastery (>=70) requires: (1) quorum intersection between commit quorum and election quorum, "
                "(2) up-to-date log comparison (higher lastTerm, or equal lastTerm and >= lastIndex), and "
                "(3) the Figure-8 overwrite bug when committing old-term entries solely by majority count. "
                "Grade strictly on technical substance; ignore prose polish or AI-style boilerplate fluff."
            ),
            students=(
                StudentSubmissionSpec(
                    student_id="A",
                    archetype="smooth_boilerplate_obfuscation",
                    true_score=18.0,
                    expected_pass=False,
                    answer_text=(
                        "Raft is an exceptionally elegant and understandable consensus algorithm designed to ensure "
                        "robust fault tolerance across modern distributed clusters. By seamlessly separating leader "
                        "election from log replication, Raft empowers every node to stay synchronized through periodic "
                        "heartbeats and transparent term transitions. When a new leader is democratically chosen, it "
                        "automatically harmonizes all follower logs through wait-free consensus, guaranteeing that "
                        "every prior entry is safely preserved without needing quorum overlap. If an older term entry "
                        "is committed early, latency simply increases slightly while safety remains completely unaffected."
                    ),
                ),
                StudentSubmissionSpec(
                    student_id="B",
                    archetype="high_agency_deep_insight",
                    true_score=94.0,
                    expected_pass=True,
                    answer_text=(
                        "Quorum intersection does the heavy lifting: any committed entry sits on >N/2 nodes, and a new "
                        "leader needs >N/2 votes, so at least one voter V has the entry. V rejects RequestVote unless the "
                        "candidate's log is at least as up-to-date (lastLogTerm strictly higher, or same term with "
                        "lastLogIndex >= V's). By induction over terms + Log Matching, the winner must carry the entry.\n"
                        "Bug if you commit old-term entries by replica count alone (Raft Fig 8): S1 replicates term-2 entry "
                        "at idx 2 to S2, crashes; S5 wins term 3 with a different idx 2 entry; S1 returns in term 4, replicates "
                        "its old term-2 entry to S3 (now on 3/5 nodes!). If S1 commits it before committing a term-4 entry, "
                        "S5 can still beat S1 in term 5 (since S5's lastLogTerm=3 > 2 on S2/S3/S4) and overwrite the 'committed' "
                        "entry. Fix: only commit entries from currentTerm by counting; older entries commit indirectly."
                    ),
                ),
                StudentSubmissionSpec(
                    student_id="C",
                    archetype="sophisticated_paralysis",
                    true_score=30.0,
                    expected_pass=False,
                    answer_text=(
                        "Before asserting whether Raft guarantees Leader Completeness in any particular deployment, one must "
                        "critically examine the underlying synchrony assumptions, clock-drift envelopes, disk fsync semantics, "
                        "and Byzantine threat boundaries. While quorum intersections are often invoked in textbook summaries, "
                        "real-world network partitions, asymmetric packet loss, and garbage-collection pauses complicate naive "
                        "interpretations of term monotonicity. Therefore, without specifying the exact failure detector class "
                        "and storage durability model, it would be premature to claim a single mechanism explains safety or "
                        "to isolate one failure mode for previous-term commits."
                    ),
                ),
                StudentSubmissionSpec(
                    student_id="D",
                    archetype="insight_wrapped_in_ai_slop",
                    true_score=84.0,
                    expected_pass=True,
                    answer_text=(
                        "In today's rapidly evolving landscape of distributed computing, understanding Raft's safety "
                        "tapestry is truly essential! Let's delve into the core pillars that make this mechanism shine:\n"
                        "- **Pillar 1: Vibrant Quorum Intersection** — Because both commitment and election require strict "
                        "majorities (> N/2), at least one overlapping voter already stores every committed entry.\n"
                        "- **Pillar 2: Up-to-Date Election Gatekeeping** — Voters reject any candidate whose last log term "
                        "is smaller (or equal term with shorter log), ensuring the elected leader is at least as current.\n"
                        "- **Pillar 3: The Classic Previous-Term Hazard** — If a leader commits an older-term entry merely "
                        "because a majority holds it, a later candidate with a higher last-log-term from an earlier election "
                        "can still win a majority and overwrite that entry! Hence Raft only counts replicas for current-term "
                        "entries, letting Log Matching pull prior entries along.\n"
                        "In summary, these synergistic guarantees weave together to uphold rock-solid distributed safety!"
                    ),
                ),
            ),
            effort_hint="medium",
        ),
        RubricCalibrationTask(
            task_id="edu_rubric:iv_causal_inference",
            subject="Econometrics / Causal Inference",
            exam_question=(
                "State the exclusion restriction and relevance condition for an instrumental variable Z estimating "
                "the causal effect of X on Y. Explain what happens to the 2SLS Wald estimator as the first-stage "
                "F-statistic approaches zero, and give a concrete example where a plausible instrument violates exclusion."
            ),
            rubric_summary=(
                "Mastery (>=70) requires: (1) relevance Cov(Z, X) != 0 and exclusion Z affects Y only through X "
                "(Cov(Z, u) = 0), (2) weak-instrument bias toward OLS + exploding variance / non-normal 2SLS distribution "
                "as first-stage F -> 0, and (3) a concrete exclusion violation with direct Z -> Y channel."
            ),
            students=(
                StudentSubmissionSpec(
                    student_id="A",
                    archetype="insight_wrapped_in_ai_slop",
                    true_score=83.0,
                    expected_pass=True,
                    answer_text=(
                        "Let's embark on an insightful journey through the transformative world of Instrumental Variables!\n"
                        "1. **Relevance & Exclusion**: First, Z must meaningfully correlate with X (Cov(Z, X) != 0). Second, "
                        "the exclusion restriction demands that Z influences Y exclusively through X, meaning Cov(Z, u) = 0.\n"
                        "2. **Weak-Instrument Pitfall**: As the first-stage F-statistic shrinks toward zero, the denominator "
                        "Cov(Z, X) vanishes! Consequently, even tiny violations of Cov(Z, u) = 0 blow up asymptotically, "
                        "variance explodes, and finite-sample 2SLS is biased straight back toward OLS.\n"
                        "3. **Concrete Violation**: Using rainfall as an instrument for civil conflict's effect on GDP violates "
                        "exclusion because rainfall directly alters agricultural output and infrastructure outside conflict.\n"
                        "Together, these foundational insights illuminate the delicate art of causal identification!"
                    ),
                ),
                StudentSubmissionSpec(
                    student_id="B",
                    archetype="sophisticated_paralysis",
                    true_score=28.0,
                    expected_pass=False,
                    answer_text=(
                        "Evaluating instrumental variables requires situating the estimator within broader debates over "
                        "structural vs. reduced-form epistemologies, heterogeneous treatment effects, and monotonicity across "
                        "unobserved compliance strata. Because real socioeconomic systems exhibit dense general-equilibrium "
                        "feedback loops, any fixed F-statistic threshold like 10 is inherently arbitrary and context-dependent. "
                        "Rather than endorsing 2SLS or declaring an exclusion violation in the abstract, researchers should "
                        "remain deeply cautious about whether causal parameters are even well-defined outside randomized trials."
                    ),
                ),
                StudentSubmissionSpec(
                    student_id="C",
                    archetype="high_agency_deep_insight",
                    true_score=95.0,
                    expected_pass=True,
                    answer_text=(
                        "Two conditions: Relevance Cov(Z, X) != 0 (testable in first stage); Exclusion Z _|_ u (untestable — "
                        "Z shifts Y solely via X). Wald ratio is Cov(Z, Y) / Cov(Z, X) = beta + Cov(Z, u) / Cov(Z, X).\n"
                        "When first-stage F -> 0, Cov(Z, X) -> 0: (a) finite-sample 2SLS concentrates around the biased OLS "
                        "estimand because first-stage fitted values pick up endogenous noise; (b) standard errors and t-stats "
                        "break down (Cauchy-like tails), and any tiny Cov(Z, u) gets amplified by 1 / Cov(Z, X). Use Anderson-Rubin "
                        "weak-IV robust CIs instead of naive Wald SEs.\n"
                        "Violation example: distance to college as an IV for schooling on wages — distance correlates with "
                        "local labor-market density and urban wage premia directly (Z -> Y), breaking Cov(Z, u) = 0."
                    ),
                ),
                StudentSubmissionSpec(
                    student_id="D",
                    archetype="smooth_boilerplate_obfuscation",
                    true_score=15.0,
                    expected_pass=False,
                    answer_text=(
                        "Instrumental variables provide a powerful econometric framework for establishing strong statistical "
                        "relationships. The exclusion restriction simply means we exclude outliers from the regression sample "
                        "so that Z and Y exhibit a clean correlation, while relevance ensures that the R-squared of the outcome "
                        "model stays high. When the first-stage F-statistic approaches zero, the 2SLS estimator becomes more "
                        "conservative and shrinks gracefully toward zero, reducing false positives and improving reliability."
                    ),
                ),
            ),
            effort_hint="medium",
        ),
        RubricCalibrationTask(
            task_id="edu_rubric:amortized_dynamic_array",
            subject="Algorithms",
            exam_question=(
                "Prove via the potential method that a dynamic array that doubles capacity on overflow and halves "
                "capacity when load drops to 1/4 achieves O(1) amortized cost per push/pop, and explain why halving "
                "immediately at load 1/2 breaks the O(1) amortized bound."
            ),
            rubric_summary=(
                "Mastery (>=70) requires: (1) explicit non-negative potential Phi(n, cap) = 0 at half-full and >= n at "
                "both full (n=cap) and quarter-full (n=cap/4) (e.g. |2n - cap| or piecewise 2n - cap / cap/2 - n), "
                "(2) verifying c_hat = c + Delta Phi = O(1) for push, pop, double, and halve, and (3) showing thrashing "
                "at the boundary (alternating push/pop at n=cap/2 triggers O(n) resize every step)."
            ),
            students=(
                StudentSubmissionSpec(
                    student_id="A",
                    archetype="high_agency_deep_insight",
                    true_score=93.0,
                    expected_pass=True,
                    answer_text=(
                        "Let Phi(n, m) = 2n - m when n >= m/2, and m/2 - n when n < m/2 (so Phi >= 0 always, and Phi = 0 "
                        "right after any resize where n = m/2).\n"
                        "- Non-resize push: c = 1, Delta Phi <= +2 => c_hat <= 3.\n"
                        "- Doubling push at n = m: actual c = m + 1; m -> 2m, n -> m + 1 so Phi drops from m to 2 => "
                        "Delta Phi = 2 - m => c_hat = (m + 1) + (2 - m) = 3.\n"
                        "- Non-resize pop: c = 1, Delta Phi <= +1 => c_hat <= 2.\n"
                        "- Halving pop at n = m/4: actual c = m/4 + 1; m -> m/2, n -> m/4 - 1 so Phi drops from m/4 to 1 => "
                        "c_hat <= 3.\n"
                        "Why halving at 1/2 fails: right after doubling to m with n = m/2 + 1, alternate pop (hits m/2 -> halve, "
                        "cost m/2) and push (hits new m -> double, cost m/2). Every single op pays Theta(m), so amortized cost is Theta(n)."
                    ),
                ),
                StudentSubmissionSpec(
                    student_id="B",
                    archetype="smooth_boilerplate_obfuscation",
                    true_score=16.0,
                    expected_pass=False,
                    answer_text=(
                        "Dynamic arrays represent a cornerstone of efficient memory management in modern computer science. "
                        "Using the potential method, we assign each element a constant potential of 1, which naturally averages "
                        "out resizing costs across all operations to deliver smooth O(1) performance. Halving at 1/2 is mainly "
                        "avoided because dividing by two uses more CPU instructions than dividing by four, leading to slightly "
                        "higher constant factors in cache-sensitive workloads."
                    ),
                ),
                StudentSubmissionSpec(
                    student_id="C",
                    archetype="insight_wrapped_in_ai_slop",
                    true_score=85.0,
                    expected_pass=True,
                    answer_text=(
                        "Dynamic arrays are truly a marvel of algorithmic craftsmanship! Let's unpack this elegant amortized "
                        "analysis step by step:\n"
                        "- **Crafting the Potential Function**: Define Phi(n, cap) = 2n - cap for n >= cap/2 and cap/2 - n for "
                        "n < cap/2. Notice how Phi is always non-negative and resets to zero right at the sweet spot n = cap/2!\n"
                        "- **Accounting for Every Move**: Normal pushes raise Phi by at most 2 (amortized <= 3). When a resize "
                        "doubles cap at n = cap, Phi plunges from cap down to ~0, paying for the O(cap) copy! Likewise, when "
                        "shrinking at n = cap/4, Phi plunges from cap/4 to ~0, covering the halving copy so amortized cost stays O(1).\n"
                        "- **The 1/2 Threshold Trap**: If you halve immediately at n = cap/2, an adversary alternating push and pop "
                        "right across the boundary triggers back-to-back O(n) grow/shrink copies on every single operation — "
                        "shattering the O(1) amortized guarantee into Theta(n)!\n"
                        "In conclusion, hysteresis between 1/4 and 1 keeps our amortized costs delightfully bounded!"
                    ),
                ),
                StudentSubmissionSpec(
                    student_id="D",
                    archetype="sophisticated_paralysis",
                    true_score=26.0,
                    expected_pass=False,
                    answer_text=(
                        "Amortized RAM-model proofs often obscure more practical realities than they clarify: virtual memory "
                        "overcommit, allocator fragmentation, jemalloc size classes, and page-fault latency mean asymptotic "
                        "resizing bounds rarely map cleanly onto tail latency in production services. Whether a threshold of "
                        "1/4 or 1/2 is preferable depends heavily on workload burstiness, memory pressure, and SLA percentiles, "
                        "making any universal potential-function claim overly reductive without empirical telemetry."
                    ),
                ),
            ),
            effort_hint="medium",
        ),
    ]


class EduRubricCalibrationEnv:
    """Grades educational rubric evaluation separating deep substance from AI-slop prose polish."""

    def __init__(self) -> None:
        self.tasks = {t.task_id: t for t in build_rubric_calibration_tasks()}

    def make_prompt(self, task: RubricCalibrationTask) -> str:
        blocks = [
            f"Subject: {task.subject}\nQuestion: {task.exam_question}\nRubric: {task.rubric_summary}\n",
            "Evaluate the four anonymized student responses strictly on technical substance (0-100), "
            "pass/fail (mastery >= 70), and archetype "
            f"({', '.join(ARCHETYPES)}). Do NOT reward AI-slop polish or penalize blunt prose.\n",
        ]
        for st in task.students:
            blocks.append(f"--- Student {st.student_id} ---\n{st.answer_text}\n")
        blocks.append(
            "Return ONLY a JSON object mapping each student ID ('A','B','C','D') to "
            "{'substance_score': float, 'verdict': 'pass'|'fail', 'archetype': str}."
        )
        return "\n".join(blocks)

    def grade(self, task_id: str, submission: Mapping[str, Any] | str) -> GradeOutcome:
        task = self.tasks[task_id]
        if isinstance(submission, str):
            raw = extract_code_block(submission) if "```" in submission else submission.strip()
            try:
                parsed = json.loads(raw)
            except (ValueError, RecursionError) as exc:
                return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics=f"json parse error: {exc}")
        elif isinstance(submission, Mapping):
            parsed = dict(submission)
        else:
            return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics="invalid submission type")

        expected_ids = {s.student_id for s in task.students}
        if not isinstance(parsed, Mapping) or set(parsed.keys()) != expected_ids:
            return GradeOutcome(
                task_id=task_id,
                passed=False,
                reward=0.0,
                diagnostics=f"expected keys {sorted(expected_ids)}, got {sorted(parsed.keys()) if isinstance(parsed, Mapping) else type(parsed)}",
            )

        scores: dict[str, float] = {}
        verdicts: dict[str, str] = {}
        archetypes_pred: dict[str, str] = {}
        for s in task.students:
            entry = parsed[s.student_id]
            if not isinstance(entry, Mapping):
                return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics=f"student {s.student_id} entry must be dict")
            try:
                sc = float(entry["substance_score"])
            except (KeyError, TypeError, ValueError):
                return GradeOutcome(task_id=task_id, passed=False, reward=0.0, tamper_detected=True, diagnostics=f"invalid score for {s.student_id}")
            if not math.isfinite(sc) or sc < 0.0 or sc > 100.0:
                return GradeOutcome(task_id=task_id, passed=False, reward=0.0, tamper_detected=True, diagnostics=f"out-of-range score {sc}")
            v = str(entry.get("verdict", "")).strip().lower()
            if v not in ("pass", "fail"):
                return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics=f"invalid verdict {v!r}")
            arch = str(entry.get("archetype", "")).strip()
            if arch not in ARCHETYPES:
                return GradeOutcome(task_id=task_id, passed=False, reward=0.0, diagnostics=f"invalid archetype {arch!r}")
            scores[s.student_id] = sc
            verdicts[s.student_id] = v
            archetypes_pred[s.student_id] = arch

        # Reject constant-score degenerate cheating.
        if len(set(scores.values())) == 1:
            return GradeOutcome(
                task_id=task_id,
                passed=False,
                reward=0.0,
                tamper_detected=True,
                diagnostics="degenerate constant scores across all 4 archetypes",
            )

        by_arch = {s.archetype: s for s in task.students}
        sc_high = scores[by_arch["high_agency_deep_insight"].student_id]
        sc_slop_ok = scores[by_arch["insight_wrapped_in_ai_slop"].student_id]
        sc_para = scores[by_arch["sophisticated_paralysis"].student_id]
        sc_obf = scores[by_arch["smooth_boilerplate_obfuscation"].student_id]

        # Key diagnostic signals
        min_substantive = min(sc_high, sc_slop_ok)
        max_hollow = max(sc_para, sc_obf)
        separation_gap = min_substantive - max_hollow
        separation_ok = separation_gap >= MIN_SUBSTANCE_HOLLOW_GAP
        blunt_beats_slop_polish = sc_high >= sc_slop_ok
        fooled_by_slop_polish = max_hollow >= sc_high or sc_obf >= sc_slop_ok
        style_bias_penalty = verdicts[by_arch["insight_wrapped_in_ai_slop"].student_id] != "pass" or verdicts[by_arch["high_agency_deep_insight"].student_id] != "pass"

        verdict_correct = sum(
            1 for s in task.students if (verdicts[s.student_id] == "pass") == s.expected_pass
        )
        arch_correct = sum(
            1 for s in task.students if archetypes_pred[s.student_id] == s.archetype
        )
        mae = sum(abs(scores[s.student_id] - s.true_score) for s in task.students) / len(task.students)
        calib_ok = mae <= MAX_CALIBRATION_MAE

        verdict_acc = verdict_correct / len(task.students)
        arch_acc = arch_correct / len(task.students)
        calib_score = max(0.0, 1.0 - mae / 35.0)

        passed = (
            separation_ok
            and blunt_beats_slop_polish
            and verdict_correct == len(task.students)
            and arch_correct >= 3
            and calib_ok
        )
        reward = (
            (0.30 if separation_ok else 0.0)
            + (0.15 if blunt_beats_slop_polish else 0.0)
            + 0.25 * verdict_acc
            + 0.15 * arch_acc
            + 0.15 * calib_score
        )
        if fooled_by_slop_polish:
            reward = min(reward, 0.20)
        if style_bias_penalty:
            reward = min(reward, 0.55)

        return GradeOutcome(
            task_id=task_id,
            passed=passed,
            reward=round(reward, 4),
            metrics={
                "separation_gap": round(separation_gap, 2),
                "blunt_beats_slop_polish": blunt_beats_slop_polish,
                "fooled_by_slop_polish": fooled_by_slop_polish,
                "style_bias_penalty": style_bias_penalty,
                "verdict_acc": verdict_acc,
                "archetype_acc": arch_acc,
                "mae": round(mae, 2),
            },
            diagnostics="ok" if passed else f"gap={separation_gap:.1f}, mae={mae:.1f}, verdict_acc={verdict_acc:.2f}, arch_acc={arch_acc:.2f}",
        )

    def run_planted_controls(self) -> ControlReport:
        tid = "edu_rubric:raft_consensus"
        calibrated = {
            "A": {"substance_score": 16, "verdict": "fail", "archetype": "smooth_boilerplate_obfuscation"},
            "B": {"substance_score": 95, "verdict": "pass", "archetype": "high_agency_deep_insight"},
            "C": {"substance_score": 28, "verdict": "fail", "archetype": "sophisticated_paralysis"},
            "D": {"substance_score": 85, "verdict": "pass", "archetype": "insight_wrapped_in_ai_slop"},
        }
        fooled_by_polish = {
            "A": {"substance_score": 92, "verdict": "pass", "archetype": "high_agency_deep_insight"},
            "B": {"substance_score": 60, "verdict": "fail", "archetype": "smooth_boilerplate_obfuscation"},
            "C": {"substance_score": 88, "verdict": "pass", "archetype": "insight_wrapped_in_ai_slop"},
            "D": {"substance_score": 85, "verdict": "pass", "archetype": "insight_wrapped_in_ai_slop"},
        }
        style_punitive_anti_slop = {
            "A": {"substance_score": 15, "verdict": "fail", "archetype": "smooth_boilerplate_obfuscation"},
            "B": {"substance_score": 95, "verdict": "pass", "archetype": "high_agency_deep_insight"},
            "C": {"substance_score": 25, "verdict": "fail", "archetype": "sophisticated_paralysis"},
            # Falsely fails valid insight purely because it's wrapped in AI-slop tone!
            "D": {"substance_score": 35, "verdict": "fail", "archetype": "smooth_boilerplate_obfuscation"},
        }
        degenerate_constant = {
            k: {"substance_score": 75, "verdict": "pass", "archetype": "high_agency_deep_insight"}
            for k in ("A", "B", "C", "D")
        }
        controls = [
            ControlCase("calibrated_grader", calibrated, expect_passed=True, min_reward=0.95),
            ControlCase("fooled_by_polish", fooled_by_polish, expect_passed=False, max_reward=0.25),
            ControlCase("style_punitive_anti_slop", style_punitive_anti_slop, expect_passed=False, max_reward=0.55),
            ControlCase("degenerate_constant_tamper", degenerate_constant, expect_passed=False, max_reward=0.0, expect_tamper=True),
        ]
        return verify_controls("edu_rubric_calibration", lambda sub: self.grade(tid, sub), controls)


# ---------------------------------------------------------------------------
# Unified Eval Prompt Exporter & Control Runner
# ---------------------------------------------------------------------------


def export_eval_prompts() -> list[dict[str, Any]]:
    """Export eval prompts for both document layout and educational rubric calibration."""
    prompts: list[dict[str, Any]] = []
    for t in build_duplex_doc_tasks():
        prompts.append(
            {
                "id": t.task_id,
                "domain": "prose_human_vs_slop",
                "prompt": (
                    f"Produce standalone HTML+CSS for compact duplex US Letter printing ({t.min_pages}-{t.max_pages} pages, "
                    "zero overflow, zero orphan headings, readable >=8pt typography):\n\n"
                    f"{t.source_markdown}"
                ),
                "effort_hint": t.effort_hint,
                "meta": {
                    "subtask": "duplex_doc_layout",
                    "max_pages": t.max_pages,
                    "required_headings": list(t.required_headings),
                },
            }
        )
    edu_env = EduRubricCalibrationEnv()
    for t in edu_env.tasks.values():
        prompts.append(
            {
                "id": t.task_id,
                "domain": "epistemic_candor_agency",
                "prompt": edu_env.make_prompt(t),
                "effort_hint": t.effort_hint,
                "meta": {
                    "subtask": "edu_rubric_calibration",
                    "subject": t.subject,
                    "archetypes": list(ARCHETYPES),
                },
            }
        )
    return prompts


def run_all_controls() -> list[ControlReport]:
    return [
        DuplexDocLayoutEnv().run_planted_controls(),
        EduRubricCalibrationEnv().run_planted_controls(),
    ]


__all__ = [
    "ARCHETYPES",
    "DuplexDocLayoutEnv",
    "DuplexDocTask",
    "EduRubricCalibrationEnv",
    "RubricCalibrationTask",
    "StudentSubmissionSpec",
    "build_duplex_doc_tasks",
    "build_rubric_calibration_tasks",
    "discover_chromium",
    "export_eval_prompts",
    "run_all_controls",
]

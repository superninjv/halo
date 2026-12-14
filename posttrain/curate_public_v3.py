#!/usr/bin/env python3
"""Curate `public_long1_v3` — Jack's exact 100%-public, zero-Caselaw, zero-weak-model calibration & eval suite
for refitting `thinkingmachines/Inkling-2-Mini` (`v945-bw-b5c`) with TRUE native `Inkling-2-Mini` traces.

Two-stage workflow:
  1. `--mode stage-a --stage-a-dir <dir>` (CPU, $0, ~3 min):
       - Pillar 1 (`stem_papers`, 25% = 3.5M cal): Prioritizes Jack's 2,450 curated arXiv IDs (`curated_arxiv_ids.json`)
         in `common-pile/arxiv_papers_filtered` + remaining hard-STEM papers strictly gated by `HARD_STEM_TITLE_RE`,
         `NON_STEM_BLOCK_RE`, and `EVAL_CONTAMINATION_RE` (`4K-32K` tok).
       - Pillar 2 (`systems_formal_code`, 20% = 2.8M cal): Disjoint repositories (`lean4`, `sqlite`, `cpython`, `numpy`,
         `tokio` for cal/probe; strictly disjoint `curl`, `llama.cpp`, `tinygrad` for held_raw), license headers stripped,
         authenticated git commit blobs (`--no-replace-objects`), `4K-32K` tok coherent multi-file dossiers.
       - Pillar 4 (`classic_prose_monographs`, 20% = 2.8M cal): STRICTLY restricted to Jack's 991 curated Gutenberg IDs
         (`curated_gutenberg_ids.json`) via `common-pile/project_gutenberg_filtered` + matching proofread Standard Ebooks.
       - Pillar 5 (`technical_specs_manuals`, 15% = 2.1M cal, ZERO Caselaw): 120+ landmark IETF RFCs (BCP-78 stripped) +
         Python PEPs + Firecrawl NIST SPs + CPython Reference/Library docs + Rust Reference (MIT/Apache-2.0).
       - Emits `public_trace_queue.jsonl` (precomputed `prompt_tokens`, drop-in for `shard_fast.py` + `vllm serve`
         native `Inkling-2-Mini`) built from curated long-context passages + fresh public SLCI-style primary-text /
         statistical / defensive-security / scientific-chart prompts (zero overlap with `held_raw`!).
  2. `--mode finalize --stage-a-dir <dir> --native-traces-dir <shards_dir> --output-dir <new_dir>`:
       - Ingests native `Inkling-2-Mini` vLLM token IDs (`prompt_token_ids + token_ids`, zero re-tokenization!)
         as Pillar 3 (`20%` cal = `2.8M`, `36K` probe, `400K` `public_held1_replies.ids`).
       - Runs EXACT stride-1 32-token rolling-hash + slice-verified decontamination across ALL 6 split pairs
         on rendered content spans (resetting at framing boundaries, excluding system-effort header).
       - Enforces strict 100% per-pillar + total completeness gates & zero local absolute paths in receipt.
       - Atomically publishes `<new_dir>` with `DATASET_PROVENANCE_RECEIPT.json` + `SHA256SUMS`.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
CURATED_GUTENBERG_PATH = SCRIPT_DIR / "curated_gutenberg_ids.json"
CURATED_ARXIV_PATH = SCRIPT_DIR / "curated_arxiv_ids.json"

# Jack's exact hard-STEM & anti-contamination regexes from `build_public_dataset.py`
EVAL_CONTAMINATION_RE = re.compile(
    r"livecodebench|humaneval|\bmbpp\b|swe[-_ ]?bench|olympiadbench|matharena|"
    r"imo[_ ]?2025|project[_ ]?euler|processbench|\bgpqa\b|aime[_ ]?202[456]",
    re.IGNORECASE,
)
HARD_STEM_TITLE_RE = re.compile(
    r"\b(?:physics|quantum|mathematics|mathematical|algebra|calculus|differential equations|"
    r"fourier|topology|geometry|probability|statistics|statistical|stochastic|thermodynamics|"
    r"mechanics|electromagnet|optics|photonics|algorithms?|compiler|operating systems?|cryptography|"
    r"computer science|computer architecture|chemistry|chemical|biochemistry|molecular biology|"
    r"genetics|genomics|evolutionary|signal processing|control theory|fluid dynamics|numerical|"
    r"optimization|machine learning|neural networks?|transformer|attention|robotics|materials science|"
    r"astrophysics|astronomy|cosmology|semiconductor|circuits?|acoustics|geophysics|hydrology|"
    r"aerodynamics|plasma|spectroscopy|crystallography|graph theory|number theory|combinatorics|"
    r"linear systems|finite element|dynamical systems|information theory|coding theory|theorem|lemma|proof)\b",
    re.IGNORECASE,
)
NON_STEM_BLOCK_RE = re.compile(
    r"\b(?:sociolog|anthropolog|diversit|inclusi|equity|identit|gender|queer|feminis|women'?s|"
    r"race|racial|racism|colonial|decolonial|postcolonial|intersectional|critical theory|"
    r"social justice|pedagog|education|teaching|curriculum|cultural|humanities|"
    r"media studies|journalism|politic|governance|public administration|marketing|management|"
    r"entrepreneur|leadership|nursing|clinical|patient|diabetes|hormone|disease|cancer|surgery|"
    r"psycholog|psychiatr|psychoanalysis|mental health|therapy|theolog|religio|church|sermon|"
    r"jurisprudence|migration|urban studies|citizenship|democracy|welfare|inequality|"
    r"poverty|housing|tourism|art history|cinema|museum|climate justice|activis|protest)",
    re.IGNORECASE,
)

# Strictly DISJOINT code repositories: cal/probe repos NEVER appear in held_raw!
CODE_REPOS_CAL_PROBE: list[tuple[str, str, str, tuple[str, ...]]] = [
    ("lean4", "https://github.com/leanprover/lean4.git", "Apache-2.0", (".lean", ".cpp", ".h")),
    ("sqlite", "https://github.com/sqlite/sqlite.git", "Public-Domain", (".c", ".h")),
    ("cpython", "https://github.com/python/cpython.git", "PSF-2.0", (".c", ".h", ".py")),
    ("numpy", "https://github.com/numpy/numpy.git", "BSD-3-Clause", (".py", ".c", ".h", ".pyx")),
    ("tokio", "https://github.com/tokio-rs/tokio.git", "MIT", (".rs",)),
]
CODE_REPOS_HELD_ONLY: list[tuple[str, str, str, tuple[str, ...]]] = [
    ("curl", "https://github.com/curl/curl.git", "curl-MIT", (".c", ".h")),
    ("llama_cpp", "https://github.com/ggml-org/llama.cpp.git", "MIT", (".cpp", ".c", ".h", ".cu", ".py")),
    ("tinygrad", "https://github.com/tinygrad/tinygrad.git", "MIT", (".py",)),
]

# Proofread Standard Ebooks classics matching Jack's classical philosophy/literature/science canon
STANDARD_EBOOKS_REPOS: list[tuple[str, str]] = [
    ("se_nietzsche_bge", "https://github.com/standardebooks/friedrich-nietzsche_beyond-good-and-evil_helen-zimmern.git"),
    ("se_nietzsche_gom", "https://github.com/standardebooks/friedrich-nietzsche_the-genealogy-of-morals_horace-b-samuel.git"),
    ("se_dostoevsky_karamazov", "https://github.com/standardebooks/fyodor-dostoevsky_the-brothers-karamazov_constance-garnett.git"),
    ("se_dostoevsky_underground", "https://github.com/standardebooks/fyodor-dostoevsky_notes-from-underground_constance-garnett.git"),
    ("se_melville_moby_dick", "https://github.com/standardebooks/herman-melville_moby-dick.git"),
    ("se_aurelius_meditations", "https://github.com/standardebooks/marcus-aurelius_meditations_george-long.git"),
    ("se_tolstoy_anna_karenina", "https://github.com/standardebooks/leo-tolstoy_anna-karenina_constance-garnett.git"),
    ("se_aristotle_ethics", "https://github.com/standardebooks/aristotle_nicomachean-ethics_f-h-peters.git"),
    ("se_shelley_frankenstein", "https://github.com/standardebooks/mary-shelley_frankenstein.git"),
    ("se_austen_pride", "https://github.com/standardebooks/jane-austen_pride-and-prejudice.git"),
    ("se_smith_wealth", "https://github.com/standardebooks/adam-smith_the-wealth-of-nations.git"),
    ("se_mill_liberty", "https://github.com/standardebooks/john-stuart-mill_on-liberty.git"),
    ("se_thoreau_walden", "https://github.com/standardebooks/henry-david-thoreau_walden.git"),
    ("se_machiavelli_prince", "https://github.com/standardebooks/niccolo-machiavelli_the-prince_w-k-marriott.git"),
    ("se_thucydides_peloponnesian", "https://github.com/standardebooks/thucydides_history-of-the-peloponnesian-war_richard-crawley.git"),
]

# Gutenberg IDs & title substrings corresponding to STANDARD_EBOOKS_REPOS — excluded from Pillar 4B so
# the same book can NEVER appear across different splits via both Standard Ebooks and Project Gutenberg!
STANDARD_EBOOKS_GUTENBERG_IDS: frozenset[int] = frozenset(
    {4363, 52319, 28054, 600, 2701, 2680, 1399, 8438, 84, 1342, 3300, 34901, 205, 1232, 7142}
)
STANDARD_EBOOKS_TITLE_MARKERS: tuple[str, ...] = (
    "beyond good and evil",
    "genealogy of morals",
    "brothers karamazov",
    "notes from underground",
    "moby-dick",
    "moby dick",
    "meditations",
    "anna karenina",
    "nicomachean ethics",
    "frankenstein",
    "pride and prejudice",
    "wealth of nations",
    "on liberty",
    "walden",
    "the prince",
    "peloponnesian war",
)
LANDMARK_RFCS: list[int] = [
    768, 791, 792, 793, 826, 1034, 1035, 1122, 1321, 1661, 1918, 1950, 1951, 1952, 2104,
    2119, 2131, 2181, 2328, 2460, 2549, 2616, 2818, 2821, 2822, 3161, 3261, 3339, 3492, 3550,
    3629, 3986, 4033, 4034, 4035, 4120, 4122, 4251, 4252, 4253, 4254, 4271, 4291, 4301, 4303,
    4648, 4861, 4862, 5116, 5234, 5246, 5280, 5321, 5322, 5340, 5389, 5681, 5741, 5766, 5849,
    5869, 5905, 6234, 6265, 6298, 6376, 6455, 6585, 6749, 6750, 6762, 6763, 6838, 6960, 6962,
    6979, 7230, 7231, 7232, 7233, 7234, 7235, 7296, 7323, 7515, 7516, 7517, 7518, 7519, 7539,
    7540, 7541, 7636, 7693, 7748, 7858, 7914, 7932, 8017, 8032, 8174, 8200, 8259, 8439, 8445,
    8446, 8484, 8615, 8705, 8878, 8949, 8986, 9000, 9001, 9002, 9052, 9106, 9110, 9111, 9112,
    9113, 9114, 9147, 9180, 9204, 9293, 9300, 9420, 9457, 9562,
]

NIST_PUBLIC_URLS: list[tuple[str, str]] = [
    ("nist_csf_2_0", "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf"),
    ("nist_ai_rmf_1_0", "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"),
    ("nist_sp800_218_ssdf", "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-218.pdf"),
    ("nist_sp800_190_containers", "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-190.pdf"),
    ("nist_sp800_63b_auth", "https://pages.nist.gov/800-63-3/sp800-63b.html"),
    ("nist_sp800_63a_enroll", "https://pages.nist.gov/800-63-3/sp800-63a.html"),
    ("nist_sp800_63c_fed", "https://pages.nist.gov/800-63-3/sp800-63c.html"),
    ("nist_sp800_207_zta", "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf"),
]

# Technical manual repos replacing Caselaw (100% crisp engineering/specification prose!)
MANUAL_REPOS: list[tuple[str, str, str, str, tuple[str, ...]]] = [
    ("rust_reference", "https://github.com/rust-lang/reference.git", "MIT/Apache-2.0", "src/", (".md",)),
    ("cpython_docs", "https://github.com/python/cpython.git", "PSF-2.0", "Doc/reference/", (".rst",)),
    ("cpython_lib_docs", "https://github.com/python/cpython.git", "PSF-2.0", "Doc/library/", (".rst",)),
]

# Fresh 100%-public SLCI-style & craft prompts (zero private data) to accompany long-context passage prompts
PUBLIC_CRAFT_PROMPTS: list[tuple[str, str, str]] = [
    ("craft_nietzsche_gm", "primary_text", "Analyze Friedrich Nietzsche's distinction between 'good and bad' versus 'good and evil' in the First Essay of *On the Genealogy of Morals*. Quote two brief public-domain passages accurately and trace how his philological claim supports his psychological argument without moralizing."),
    ("craft_dostoevsky_inquisitor", "primary_text", "Examine Ivan Karamazov's 'Grand Inquisitor' prose poem in Dostoevsky's *The Brothers Karamazov*. Contrast the Inquisitor's three powers (miracle, mystery, authority) with Christ's silence and show how Dostoevsky constructs the chapter as an internal dialectic."),
    ("craft_thucydides_melian", "primary_text", "Analyze the Melian Dialogue in Book V of Thucydides' *History of the Peloponnesian War*. How does Thucydides contrast Athenian power realism with Melian appeals to justice and fortune, and how does the subsequent Sicilian Expedition ironize Athens's thesis?"),
    ("craft_melville_whiteness", "primary_text", "Perform a close reading of Chapter 42 ('The Whiteness of the Whale') in Herman Melville's *Moby-Dick*. Trace the rhetorical escalation from empirical natural-history cataloguing to epistemological dread."),
    ("craft_mill_liberty", "primary_text", "Reconstruct John Stuart Mill's four distinct arguments for freedom of opinion in Chapter II of *On Liberty*. Identify the strongest philosophical objection to his 'dead dogma' thesis and how his framework handles it."),
    ("craft_aristotle_phronesis", "primary_text", "Explain Aristotle's distinction between *episteme*, *techne*, and *phronesis* in Book VI of the *Nicomachean Ethics*, and why he argues practical wisdom cannot be reduced to deductive rules."),
    ("craft_machiavelli_fortuna", "primary_text", "Analyze Niccolo Machiavelli's concepts of *virtu* and *fortuna* in Chapters VI, VII, and XXV of *The Prince*, focusing on his historical case studies rather than moral commentary."),
    ("craft_smith_division", "primary_text", "Explain Adam Smith's analysis of the division of labor, market extent, and real versus nominal price in Book I of *The Wealth of Nations*, noting both his productivity mechanisms and his Book V caveats."),
    ("craft_stat_nuclear", "statistical_analysis", "Analyze the quantitative drivers behind the cost divergence of nuclear power plant construction in the US since 1975 compared to France's Messmer plan and South Korea's APR-1400 program. Separate overnight capital cost, learning-curve standardization, regulatory redesigns, and financing cost of capital directly."),
    ("craft_stat_grid", "statistical_analysis", "Compare nuclear fission, combined-cycle natural gas, utility-scale solar+4h LFP storage, and enhanced geothermal across capacity factor, effective load-carrying capability (ELCC), transmission intensity, capital structure, and synchronous inertia."),
    ("craft_stat_simpson", "statistical_analysis", "Derive Simpson's paradox algebraically with a concrete 2x2x2 contingency table, explain when conditioning on a covariate removes confounding vs. introduces collider bias using Pearl's backdoor criterion, and state the exact statistical identification assumptions."),
    ("craft_stat_bootstrap", "statistical_analysis", "Compare the paired block bootstrap, studentized bootstrap-t, and BCa confidence intervals for estimating KL divergence differences across variable-length documents where token errors are serially correlated. Derive the variance bias of naive token-level i.i.d. standard errors."),
    ("craft_stat_housing", "statistical_analysis", "Decompose the empirical drivers of metro-level housing price-to-income divergence across elastic sunbelt vs. supply-constrained coastal US metros: land-use supply elasticity, permitting lag, construction productivity, real mortgage rates, and agglomeration wage growth."),
    ("craft_stat_antibiotics", "statistical_analysis", "Explain the molecular mechanisms of beta-lactam resistance (ESBLs, carbapenemases, PBP remodeling, porin loss, efflux) alongside the economic push/pull incentive gap behind novel antibiotic R&D."),
    ("craft_sec_ssdf", "defensive_security", "Map NIST SP 800-218 (SSDF) practices PO, PS, PW, and RV onto an ML inference engine containing C++/CUDA/HIP kernels and Python bindings. Give concrete CI verification gates, deterministic build provenance, memory-safety fuzz targets, and supply-chain checks."),
    ("craft_sec_parser", "defensive_security", "Compare ASLR, CFI, PAC/BTI, MTE, and ASan/UBSan/MSan for hardening a C99 binary protocol parser against out-of-bounds reads and integer overflows. Write a hardened C99 length-prefixed frame parser demonstrating checked arithmetic."),
    ("craft_sec_tls13", "defensive_security", "Trace the full TLS 1.3 (RFC 8446) handshake key schedule (Early Secret, Handshake Secret, Master Secret via HKDF-Extract/Expand-Label), transcript hashing, 0-RTT replay limitations, and downgrade protection sentinels."),
    ("craft_sec_bgp", "defensive_security", "Explain BGP-4 (RFC 4271) path selection, Gao-Rexford valley-free routing, prefix hijacks versus route leaks, and how RPKI Route Origin Validation (ROV) and ASPA address distinct inter-domain threats."),
    ("craft_sci_latex", "scientific_paper", "Write a publication-grade two-column LaTeX benchmark section (`booktabs`, `siunitx`, and a self-contained `pgfplots` Pareto plot) comparing 4 quantization schedules across held-out KL, active bandwidth (GB/tok), and decode throughput (tok/s) with crisp Tufte typography."),
    ("craft_sci_matplotlib", "scientific_paper", "Write a self-contained Python `matplotlib` script producing a NeurIPS-grade vector PDF Pareto frontier figure (Okabe-Ito colorblind-safe palette, direct curve labels, despined axes, log-scale ticks, error bars) comparing 5 quantization & KV-compression configurations."),
    ("craft_sci_ablation", "scientific_paper", "Design a rigorous ablation experiment comparing global refusal-direction abliteration versus surgical MoE expert excision (freezing real-harm and core-code experts) on a 128-expert MoE. Specify metrics, paired bootstrap tests, decontamination checks, and failure criteria."),
    ("craft_math_cheeger", "math_proof", "Prove Cheeger's inequality h(G)^2 / (2d) <= lambda_2 <= 2 h(G) for a finite d-regular graph G = (V, E), where lambda_2 is the second smallest eigenvalue of L = dI - A. Prove both directions completely."),
    ("craft_math_kkt_rd", "math_proof", "Derive KKT optimality and strong duality for the continuous relaxation minimizing sum_i w_i D_i(b_i) over convex decreasing D_i subject to sum_i c_i b_i <= B and box constraints b_min <= b_i <= b_max, then prove when greedy marginal-slope allocation over the lower convex hull of discrete bit-widths is optimal."),
    ("craft_math_galois", "math_proof", "Prove that f(x) = x^5 - 6x + 3 over Q has Galois group S_5 and is not solvable by radicals. Prove every step (Eisenstein irreducibility, derivative analysis for exactly 3 real roots, transposition + 5-cycle generate S_5)."),
    ("craft_sys_spsc", "systems_code", "Implement a wait-free SPSC ring buffer in C11 using `<stdatomic.h>` with minimal acquire/release/relaxed memory orderings, cache-line padding against false sharing, and a happens-before linearizability proof."),
    ("craft_sys_flash", "systems_code", "Derive online-softmax FlashAttention-2 forward and backward passes for packed variable-length sequences (`cu_seqlens`) with split-D tiling for wide heads (`d_k = 512`), writing the exact blockwise rescaling recurrences."),
    ("craft_sys_viterbi", "systems_code", "Derive 8-state convolutional trellis Viterbi quantization weighted by an upper-triangular Cholesky inverse Hessian factor in GPTQ block updates, including exact look-ahead residual propagation."),
    ("craft_sys_lean4", "systems_code", "Write a self-contained Lean 4 development defining binary search trees with an extrinsic ordering predicate, implementing insertion, and proving insertion preserves the BST invariant."),
    ("craft_sys_mvcc", "systems_code", "Explain Serializable Snapshot Isolation (SSI) in PostgreSQL: rw-antidependency tracking, SIREAD predicate locks, dangerous structures (two consecutive rw-edges), false-positive aborts, and tradeoffs versus 2PL."),
    ("craft_sys_raft", "systems_code", "Compare Raft and Multi-Paxos on leader election, the Figure-8 prior-term commitment safety invariant, joint-consensus reconfiguration, and linearizable ReadIndex vs. leader leases."),
]

# Short (<20 tokens each!) long-context task instructions so shared framing NEVER triggers a 32-token overlap!
LONGCTX_TASK_TEMPLATES: dict[str, list[str]] = {
    "stem_papers": [
        "Summarize the core claim, key math step, and main limitation:\n\n{passage}",
        "Extract the methodology, key equations, and scaling edge cases:\n\n{passage}",
    ],
    "systems_formal_code": [
        "Audit the module invariants, critical path, and boundary checks:\n\n{passage}",
        "Specify the public interface, complexity, and failure semantics:\n\n{passage}",
    ],
    "classic_prose_monographs": [
        "Quote two brief phrases and trace the central argument directly:\n\n{passage}",
        "Analyze the thesis, evidence, and internal tension in this text:\n\n{passage}",
    ],
    "technical_specs_manuals": [
        "List normative requirements, state transitions, and test cases:\n\n{passage}",
        "Summarize exact semantics, edge cases, and security pitfalls:\n\n{passage}",
    ],
}

# ---- TOCTOU-free O_NOFOLLOW filesystem & verified git helpers -------------------------------------
def _open_abs_dir_nofollow(dir_path: Path, *, create: bool = False) -> int:
    if not dir_path.is_absolute():
        raise RuntimeError(f"Expected absolute directory path: {dir_path}")
    o_dir = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open("/", o_dir)
    try:
        for part in dir_path.parts[1:]:
            try:
                nxt_fd = os.open(part, o_dir, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create:
                    raise
                os.mkdir(part, 0o755, dir_fd=cur_fd)
                nxt_fd = os.open(part, o_dir, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _open_subdir_nofollow(cache_root: Path, rel_parts: tuple[str, ...], *, create: bool = False) -> int:
    o_dir = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = _open_abs_dir_nofollow(cache_root, create=False)
    try:
        for part in rel_parts:
            if part in ("", ".", ".."):
                raise RuntimeError(f"Illegal relative path segment: {part!r}")
            try:
                nxt_fd = os.open(part, o_dir, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create:
                    raise
                os.mkdir(part, 0o700, dir_fd=cur_fd)
                nxt_fd = os.open(part, o_dir, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _relative_cache_parts(path: Path, cache_root: Path) -> tuple[tuple[str, ...], str]:
    rel = path.relative_to(cache_root)
    if not rel.parts:
        raise RuntimeError(f"Cache path equals cache_root: {path}")
    return rel.parts[:-1], rel.parts[-1]


def safe_read_text(path: Path, cache_root: Path) -> str:
    parent_parts, fname = _relative_cache_parts(path, cache_root)
    dir_fd = _open_subdir_nofollow(cache_root, parent_parts, create=False)
    try:
        fd = os.open(fname, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
    finally:
        os.close(dir_fd)
    with os.fdopen(fd, "r", encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def safe_write_text(path: Path, text: str, cache_root: Path) -> None:
    parent_parts, fname = _relative_cache_parts(path, cache_root)
    tmp_name = f".{fname}.tmp.{os.getpid()}.{time.time_ns()}.{os.urandom(6).hex()}"
    dir_fd = _open_subdir_nofollow(cache_root, parent_parts, create=True)
    try:
        fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600, dir_fd=dir_fd)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, fname, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def load_firecrawl_key(secrets_path: Path | None) -> str:
    key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not key and secrets_path is not None and secrets_path.exists():
        lines = [ln.strip() for ln in secrets_path.read_text(encoding="utf-8", errors="ignore").splitlines()]
        for i, ln in enumerate(lines):
            m = re.match(r"^firecrawl\s*:\s*(.*)$", ln, flags=re.I)
            if m:
                val = m.group(1).strip()
                if val:
                    return val
                if i + 1 < len(lines) and lines[i + 1] and ":" not in lines[i + 1]:
                    return lines[i + 1]
    return key


def _git_cmd(repo_dir: Path, *git_args: str) -> list[str]:
    return ["git", "--no-replace-objects", "--git-dir", str(repo_dir / ".git"), *git_args]


def shallow_clone_verified(repo_url: str, dest: Path, cache_root: Path) -> tuple[bool, str]:
    parent_parts, dname = _relative_cache_parts(dest, cache_root)
    os.close(_open_subdir_nofollow(cache_root, parent_parts, create=True))
    try:
        ls_remote = subprocess.check_output(["git", "--no-replace-objects", "ls-remote", repo_url, "HEAD"], text=True, timeout=30).strip()
        upstream_sha = ls_remote.split()[0] if ls_remote else ""
        if len(upstream_sha) != 40:
            return False, "ls_remote_failed"
    except Exception:
        return False, "ls_remote_failed"

    if dest.exists() or dest.is_symlink():
        os.close(_open_subdir_nofollow(cache_root, (*parent_parts, dname, ".git"), create=False))
        try:
            origin = subprocess.check_output(_git_cmd(dest, "remote", "get-url", "origin"), text=True, timeout=10).strip()
            if origin.rstrip("/") != repo_url.rstrip("/"):
                raise RuntimeError(f"Cached repo origin mismatch at {dest}: {origin} != {repo_url}")
            has_obj = subprocess.run(_git_cmd(dest, "cat-file", "-e", f"{upstream_sha}^{{commit}}"), capture_output=True, timeout=10)
            if has_obj.returncode != 0:
                fetch = subprocess.run(_git_cmd(dest, "fetch", "--depth", "1", "--quiet", "origin", upstream_sha), capture_output=True, text=True, timeout=180)
                if fetch.returncode != 0:
                    return False, "fetch_failed"
            return True, upstream_sha
        except RuntimeError:
            raise
        except Exception:
            return False, "verify_failed"

    res = subprocess.run(["git", "--no-replace-objects", "clone", "--depth", "1", "--quiet", repo_url, str(dest)], capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        return False, "clone_failed"
    os.close(_open_subdir_nofollow(cache_root, (*parent_parts, dname, ".git"), create=False))
    cloned_sha = subprocess.check_output(_git_cmd(dest, "rev-parse", "HEAD"), text=True, timeout=10).strip()
    if cloned_sha != upstream_sha:
        fetch = subprocess.run(_git_cmd(dest, "fetch", "--depth", "1", "--quiet", "origin", upstream_sha), capture_output=True, text=True, timeout=180)
        if fetch.returncode != 0:
            return False, "fetch_failed"
    return True, upstream_sha


def read_tracked_git_blobs(
    repo_dir: Path,
    commit_sha: str,
    *,
    exts: tuple[str, ...],
    min_bytes: int = 400,
    max_bytes: int = 300_000,
    path_prefix: str = "",
) -> list[tuple[str, str]]:
    ls_out = subprocess.check_output(_git_cmd(repo_dir, "ls-tree", "-r", "-l", "-z", commit_sha), timeout=30)
    wanted: list[tuple[str, str]] = []
    for entry in ls_out.split(b"\x00"):
        if not entry:
            continue
        meta_b, _, path_b = entry.partition(b"\t")
        parts = meta_b.decode("ascii").split()
        if len(parts) < 4:
            continue
        mode, obj_type, oid, size_s = parts[0], parts[1], parts[2], parts[3]
        if obj_type != "blob" or mode not in ("100644", "100755") or not size_s.isdigit():
            continue
        sz = int(size_s)
        if sz < min_bytes or sz > max_bytes:
            continue
        rel_path = path_b.decode("utf-8", errors="ignore")
        if path_prefix and not rel_path.startswith(path_prefix):
            continue
        p = Path(rel_path)
        if p.suffix.lower() not in exts:
            continue
        if any(seg.startswith(".") or seg in ("test_data", "third_party", "vendor", "build") for seg in p.parts):
            continue
        wanted.append((oid, rel_path))
    if not wanted:
        return []
    proc = subprocess.Popen(_git_cmd(repo_dir, "cat-file", "--batch"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None
    raw_out, _ = proc.communicate("".join(f"{oid}\n" for oid, _ in wanted).encode("ascii"), timeout=120)
    if proc.returncode != 0:
        return []
    results: list[tuple[str, str]] = []
    pos = 0
    for _oid, rel_path in wanted:
        nl = raw_out.find(b"\n", pos)
        if nl < 0:
            break
        hdr = raw_out[pos:nl].decode("ascii", errors="ignore").split()
        pos = nl + 1
        if len(hdr) < 3 or hdr[1] != "blob":
            continue
        blen = int(hdr[2])
        blob = raw_out[pos : pos + blen]
        pos += blen + 1
        if b"\x00" in blob:
            continue
        try:
            text = blob.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            continue
        results.append((rel_path, text))
    return results


# ---- Text cleaning & slicing helpers -------------------------------------------------------------
def canonical_hash_key(namespace: str, canonical_id: str) -> str:
    return f"{namespace}:{canonical_id}"


def hash_bucket(hash_key: str) -> int:
    return int(hashlib.sha256(hash_key.encode("utf-8")).hexdigest(), 16) % 100


def split_of_bucket(bucket: int) -> str:
    if bucket < 85:
        return "cal"
    if bucket < 90:
        return "probe"
    return "held"


def clean_gutenberg_text(text: str) -> str:
    """Clean Project Gutenberg plain text: strip PG header/footer, Produced-by / Transcriber's Note /
    centered title-page filler, and unwrap 72-column hard mid-paragraph line breaks into clean prose."""
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I)
    if start_m:
        text = text[start_m.end() :]
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text, re.I)
    if end_m:
        text = text[: end_m.start()]
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Drop leading credits / transcriber notes / distributed proofreaders / illustration lists / TOC frontmatter
    paras = re.split(r"\n\s*\n+", text.strip())
    clean_paras: list[str] = []
    in_transcriber = False
    for idx, para in enumerate(paras):
        raw_lines = [ln.rstrip() for ln in para.splitlines() if ln.strip()]
        if not raw_lines:
            continue
        joined_check = " ".join(ln.strip() for ln in raw_lines)
        low = joined_check.lower()
        # Strip PG credit lines and transcriber's notes anywhere in the front/back matter
        if idx < 25 and re.search(
            r"^(?:produced by|e-?text prepared by|transcribed by|scanned by|updated editions|distributed proofreaders|"
            r"this file was produced|online distributed proofreading|illustrations?:|contents\.?$|"
            r"table of contents|list of illustrations)",
            low,
        ):
            continue
        if re.match(r"^\[?\s*transcriber'?s\s+notes?\b", low):
            in_transcriber = not joined_check.rstrip().endswith("]")
            continue
        if in_transcriber:
            if "]" in joined_check or idx > 30:
                in_transcriber = False
            continue
        # Drop centered ASCII title-page fragments in the first 15 paragraphs (short heavily-indented uppercase lines)
        if idx < 15 and all(len(ln) - len(ln.lstrip()) >= 6 and len(ln.strip()) <= 50 for ln in raw_lines):
            continue
        # Drop footnote/page-number markers like `[Pg 142]` or `[Illustration: ...]`
        if re.fullmatch(r"\[(?:pg\.?|page|illustration)\b[^\]]*\]", low):
            continue
        # Unwrap 72-col hard mid-sentence line wraps while preserving verse/headings (short uniform lines)
        stripped_lines = [re.sub(r"\[Pg\s*\d+\]", "", ln).strip() for ln in raw_lines]
        stripped_lines = [ln for ln in stripped_lines if ln]
        if not stripped_lines:
            continue
        avg_len = sum(len(ln) for ln in stripped_lines) / len(stripped_lines)
        if len(stripped_lines) >= 2 and avg_len >= 45:
            # Prose paragraph: join wrapped lines cleanly (de-hyphenating end-of-line splits only when lowercase)
            unwrapped = stripped_lines[0]
            for nxt in stripped_lines[1:]:
                if unwrapped.endswith("-") and not unwrapped.endswith("--") and nxt and nxt[0].islower():
                    unwrapped = unwrapped[:-1] + nxt
                else:
                    unwrapped = unwrapped + " " + nxt
            clean_paras.append(re.sub(r"[ \t]{2,}", " ", unwrapped))
        else:
            clean_paras.append("\n".join(stripped_lines))
    return "\n\n".join(clean_paras).strip()


def clean_nist_markdown(md: str) -> str:
    """Clean Firecrawl NIST markdown: drop squished cross-reference markdown table rows and boilerplate links."""
    out_lines: list[str] = []
    for ln in md.replace("\r\n", "\n").splitlines():
        s = ln.strip()
        # Drop dense markdown table rows (cross-reference mappings like `| BSAFSS: ... | BSIMM: ... |`)
        if s.startswith("|") and s.count("|") >= 3:
            continue
        if re.fullmatch(r"[\|\-\:\s\*]+", s):
            continue
        if re.match(r"^this publication is available free of charge", s, re.I):
            continue
        out_lines.append(ln.rstrip())
    text = "\n".join(out_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_leading_license_header(code: str) -> str:
    s = code.lstrip()
    m_blk = re.match(r"^(/\*.*?\*/|/-.*?-/)(\s*)", s, flags=re.S)
    if m_blk and re.search(r"copyright|license|spdx|permission is hereby granted|redistribution", m_blk.group(1), re.I):
        return s[m_blk.end() :].lstrip()
    lines = s.splitlines()
    i = 0
    while i < len(lines) and re.match(r"^\s*(//|#|--|\*)", lines[i]):
        i += 1
    if i >= 3:
        hdr = "\n".join(lines[:i])
        if re.search(r"copyright|license|spdx|permission is hereby granted|redistribution", hdr, re.I):
            return "\n".join(lines[i:]).lstrip()
    return code.strip()


def clean_rfc_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n[^\n]*\[Page \d+\]\s*\x0c\s*\nRFC \d+[^\n]*\n+", "\n\n", text)
    text = text.replace("\x0c", "\n")
    text = re.sub(r"\nStatus of [Tt]his Memo\n.*?(?=\n(?:Table of Contents|1\.\s+Introduction|Copyright Notice))", "\n\n", text, flags=re.S)
    text = re.sub(r"\nCopyright Notice\n.*?(?=\n(?:Table of Contents|1\.\s+|Abstract\n))", "\n\n", text, flags=re.S)
    for tail_marker in ("\nFull Copyright Statement", "\nIntellectual Property", "\nCopyright (C) The Internet Society"):
        idx = text.find(tail_marker)
        if idx > len(text) // 2:
            text = text[:idx]
    # Strip trailing whitespace on every line and collapse excess vertical blank-line padding!
    lines = [ln.rstrip() for ln in text.splitlines()]
    # Dedent uniform 3-space RFC body margin while keeping diagrams/tables aligned
    non_empty = [ln for ln in lines if ln.strip()]
    if non_empty:
        min_indent = min(len(ln) - len(ln.lstrip(" ")) for ln in non_empty)
        if min_indent > 0:
            lines = [ln[min_indent:] if len(ln) >= min_indent else "" for ln in lines]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def slice_token_chunks(tok_ids: list[int], *, min_tokens: int, max_tokens: int, max_chunks_per_doc: int = 4) -> list[list[int]]:
    n = len(tok_ids)
    if n < min_tokens:
        return []
    if n <= max_tokens:
        return [tok_ids]
    chunks: list[list[int]] = []
    n_slices = min(max_chunks_per_doc, n // min_tokens)
    stride = max(max_tokens, n // max(1, n_slices))
    for i in range(n_slices):
        start = i * stride
        end = min(n, start + max_tokens)
        if end - start >= min_tokens:
            chunks.append(tok_ids[start:end])
    return chunks


@dataclass
class DocRecord:
    pillar: str
    source_id: str
    license: str
    upstream: str
    hash_keys: list[str]
    unit_key: str
    split: str  # "cal", "probe", "held_raw", "held_replies"
    token_ids: list[int]
    content_spans: list[list[int]]
    raw_text: str = ""
    is_chat: bool = False


@dataclass
class BudgetTracker:
    cal_target: int
    probe_target: int
    held_target: int
    buffer_mult: float = 1.65
    held_buffer_mult: float = 2.60  # Extra headroom so held_replies draws ONLY from strictly reserved surplus docs!
    cal_tokens: int = 0
    probe_tokens: int = 0
    held_tokens: int = 0
    docs: list[DocRecord] = field(default_factory=list)

    def _cap(self, split: str) -> int:
        if split == "cal":
            return int(self.cal_target * self.buffer_mult)
        if split == "probe":
            return int(self.probe_target * self.buffer_mult)
        return int(self.held_target * self.held_buffer_mult)

    def need(self, split: str) -> bool:
        if split == "cal":
            return self.cal_tokens < self._cap("cal")
        if split == "probe":
            return self.probe_tokens < self._cap("probe")
        return self.held_tokens < self._cap("held")

    def done(self) -> bool:
        return not (self.need("cal") or self.need("probe") or self.need("held"))

    def add(self, doc: DocRecord) -> bool:
        n = len(doc.token_ids)
        if doc.split == "cal":
            if self.cal_tokens >= self._cap("cal"):
                return False
            self.cal_tokens += n
        elif doc.split == "probe":
            if self.probe_tokens >= self._cap("probe"):
                return False
            self.probe_tokens += n
        else:
            if self.held_tokens >= self._cap("held"):
                return False
            self.held_tokens += n
        self.docs.append(doc)
        return True


def extract_rendered_chat_content_spans(
    full_ids: list[int],
    *,
    special_ids: set[int],
    system_role_id: int,
    end_msg_id: int,
) -> list[list[int]]:
    if system_role_id < 0 or end_msg_id < 0:
        raise ValueError(f"Invalid Inkling framing markers: system={system_role_id}, end={end_msg_id}")
    spans: list[list[int]] = []
    cur: list[int] = []
    in_system = False
    for tid in full_ids:
        if tid == system_role_id:
            if cur:
                spans.append(cur)
                cur = []
            in_system = True
            continue
        if in_system:
            if tid == end_msg_id:
                in_system = False
            continue
        if tid in special_ids:
            if cur:
                spans.append(cur)
                cur = []
        else:
            cur.append(tid)
    if cur:
        spans.append(cur)
    return spans


# ===================================================================================================
# PILLAR 1: Jack's Curated ArXiv Papers (`curated_arxiv_ids.json`) + Hard-STEM Filtered Common-Pile
# ===================================================================================================
def collect_pillar1_curated_papers(
    tok: Any,
    tracker: BudgetTracker,
    *,
    min_tokens: int,
    max_tokens: int,
    max_scan: int = 35000,
) -> dict[str, Any]:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    curated_cfg = json.loads(CURATED_ARXIV_PATH.read_text(encoding="utf-8"))
    curated_ids: set[str] = set(curated_cfg["arxiv_ids"])
    cal_ccby_bases: set[str] = {re.sub(r"v\d+$", "", x) for x in curated_cfg.get("arxiv_cal_ccby_ids", [])}
    eval_ccby_bases: set[str] = {re.sub(r"v\d+$", "", x) for x in curated_cfg.get("arxiv_eval_ccby_ids", [])}

    rev = HfApi().dataset_info("common-pile/arxiv_papers_filtered").sha
    meta: dict[str, Any] = {
        "source_id": "curated_hard_stem_arxiv",
        "upstream": f"https://huggingface.co/datasets/common-pile/arxiv_papers_filtered@{rev[:12]}",
        "revision": rev,
        "curated_allowlist_count": len(curated_ids),
        "curated_id_hits": 0,
        "hard_stem_gated_hits": 0,
        "scanned": 0,
        "accepted_docs": 0,
    }
    print(f"[Pillar 1] Streaming common-pile/arxiv_papers_filtered@{rev[:12]} (prioritizing {len(curated_ids)} curated arXiv IDs + hard-STEM gate)...", flush=True)

    curated_records: list[DocRecord] = []
    fallback_records: dict[str, list[DocRecord]] = {"cal": [], "probe": [], "held_raw": []}
    fallback_tok = {"cal": 0, "probe": 0, "held_raw": 0}
    fallback_cap = {
        "cal": tracker._cap("cal"),
        "probe": tracker._cap("probe"),
        "held_raw": tracker._cap("held_raw"),
    }

    ds = load_dataset("common-pile/arxiv_papers_filtered", split="train", revision=rev, streaming=True)
    it = iter(ds)
    try:
        for row in it:
            if meta["scanned"] >= max_scan:
                break
            meta["scanned"] += 1
            text = (row.get("text") or "").strip()
            if len(text) < min_tokens * 3:
                continue
            # Check benchmark contamination across the ENTIRE document text (not only prefix)!
            if EVAL_CONTAMINATION_RE.search(text):
                continue
            raw_id = str(row.get("id") or "").strip()
            base_id = re.sub(r"v\d+$", "", raw_id)
            is_curated = base_id in curated_ids

            if not is_curated:
                # Strict hard-STEM gate on title/abstract header (`[:1200]`) with prefix-matching NON_STEM_BLOCK_RE
                title_abs = text[:1200]
                if NON_STEM_BLOCK_RE.search(title_abs) or not HARD_STEM_TITLE_RE.search(title_abs):
                    continue

            doc_id = base_id or hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
            hkey = canonical_hash_key("arxiv", doc_id)
            if base_id in eval_ccby_bases:
                out_split = "held_raw"
            elif base_id in cal_ccby_bases:
                out_split = "cal"
            else:
                sp = split_of_bucket(hash_bucket(hkey))
                out_split = "held_raw" if sp == "held" else sp

            if not is_curated and fallback_tok[out_split] >= fallback_cap[out_split]:
                # Keep scanning for curated hits if we haven't scanned enough yet, else break early once full
                if meta["scanned"] >= 12000 and all(fallback_tok[k] >= fallback_cap[k] for k in fallback_tok):
                    break
                continue

            row_meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            item_lic = str(row_meta.get("license") or "Common-Pile-Permissive")
            ids = tok.encode(text, add_special_tokens=False)
            for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=2)):
                rec = DocRecord(
                    pillar="stem_papers",
                    source_id="curated_arxiv_papers" if is_curated else "hard_stem_arxiv_papers",
                    license=item_lic,
                    upstream=f"https://huggingface.co/datasets/common-pile/arxiv_papers_filtered@{rev[:12]}",
                    hash_keys=[hkey],
                    unit_key=f"{hkey}#c{ci}",
                    split=out_split,
                    token_ids=ch,
                    content_spans=[ch],
                    raw_text=tok.decode(ch, skip_special_tokens=False),
                )
                if is_curated:
                    curated_records.append(rec)
                else:
                    fallback_records[out_split].append(rec)
                    fallback_tok[out_split] += len(ch)
            if meta["scanned"] % 3000 == 0:
                print(
                    f"  [Pillar 1] scanned={meta['scanned']} curated_hits={len(curated_records)} "
                    f"fb_cal={fallback_tok['cal']:,} fb_probe={fallback_tok['probe']:,} fb_held={fallback_tok['held_raw']:,}",
                    flush=True,
                )
    finally:
        del it, ds

    # Add curated hits FIRST, then top up remaining hard-STEM slots cleanly!
    for rec in curated_records:
        if tracker.add(rec):
            meta["curated_id_hits"] += 1
            meta["accepted_docs"] += 1
    for out_split in ("cal", "probe", "held_raw"):
        for rec in fallback_records[out_split]:
            if tracker.add(rec):
                meta["hard_stem_gated_hits"] += 1
                meta["accepted_docs"] += 1

    print(
        f"  [Pillar 1] DONE scanned={meta['scanned']} curated={meta['curated_id_hits']} hard_stem={meta['hard_stem_gated_hits']} "
        f"cal={tracker.cal_tokens:,}/{tracker.cal_target:,} probe={tracker.probe_tokens:,}/{tracker.probe_target:,} "
        f"held={tracker.held_tokens:,}/{tracker.held_target:,}",
        flush=True,
    )
    return meta


# ===================================================================================================
# PILLAR 2: Strictly Disjoint Systems & Formal Code Repos (cal/probe repos != held_raw repos!)
# ===================================================================================================
def collect_pillar2_disjoint_code(
    tok: Any,
    tracker: BudgetTracker,
    cache_dir: Path,
    *,
    min_tokens: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    metas: list[dict[str, Any]] = []
    dossiers_by_split: dict[str, list[tuple[str, str, str, str, str, str]]] = {"cal": [], "probe": [], "held_raw": []}

    def _ingest_repo(repo_id: str, url: str, lic: str, exts: tuple[str, ...], force_held: bool) -> None:
        dest = cache_dir / "repos" / repo_id
        print(f"[Pillar 2] Verifying/cloning {repo_id} ({'HELD-ONLY' if force_held else 'CAL/PROBE'}, {lic})...", flush=True)
        ok, sha = shallow_clone_verified(url, dest, cache_dir)
        metas.append({"source_id": repo_id, "upstream": url, "license": lic, "commit": sha, "ok": ok, "role": "held_only" if force_held else "cal_probe"})
        if not ok:
            return
        blobs = read_tracked_git_blobs(dest, sha, exts=exts, min_bytes=400, max_bytes=300_000)
        dir_groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for rel_path, text in blobs:
            parts = Path(rel_path).parts
            group_key = "/".join(parts[:2]) if len(parts) > 2 else parts[0]
            dir_groups[group_key].append((rel_path, text))

        for gkey, files in sorted(dir_groups.items()):
            hkey = canonical_hash_key(f"code:{repo_id}", gkey)
            if force_held:
                out_split = "held_raw"
            else:
                b = hash_bucket(hkey)
                out_split = "probe" if b >= 88 else "cal"
            buf: list[str] = []
            buf_chars = 0
            part_idx = 0
            for rel_s, content in files:
                cleaned = strip_leading_license_header(content)
                if len(cleaned) < 250:
                    continue
                entry = f"// === Repository: {repo_id} | File: {rel_s} ===\n{cleaned}\n\n"
                buf.append(entry)
                buf_chars += len(entry)
                if buf_chars >= 48_000:
                    dossiers_by_split[out_split].append((repo_id, lic, f"{url}@{sha[:12]}", hkey, f"{hkey}#p{part_idx}", "".join(buf)))
                    buf, buf_chars = [], 0
                    part_idx += 1
            if buf_chars >= 18_000:
                dossiers_by_split[out_split].append((repo_id, lic, f"{url}@{sha[:12]}", hkey, f"{hkey}#p{part_idx}", "".join(buf)))

    for r in CODE_REPOS_CAL_PROBE:
        _ingest_repo(*r, force_held=False)
    for r in CODE_REPOS_HELD_ONLY:
        _ingest_repo(*r, force_held=True)

    for out_split in ("cal", "probe", "held_raw"):
        by_repo: dict[str, list[tuple[str, str, str, str, str, str]]] = defaultdict(list)
        for item in dossiers_by_split[out_split]:
            by_repo[item[0]].append(item)
        repos = sorted(by_repo.keys())
        idx = 0
        while tracker.need(out_split) and any(by_repo.values()):
            repo_id = repos[idx % len(repos)]
            idx += 1
            if not by_repo[repo_id]:
                continue
            r_id, lic, upstream, hkey, ukey, text = by_repo[repo_id].pop(0)
            ids = tok.encode(text, add_special_tokens=False)
            for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=2)):
                tracker.add(
                    DocRecord(
                        pillar="systems_formal_code",
                        source_id=f"code_{r_id}",
                        license=lic,
                        upstream=upstream,
                        hash_keys=[hkey],
                        unit_key=f"{ukey}#c{ci}",
                        split=out_split,
                        token_ids=ch,
                        content_spans=[ch],
                        raw_text=tok.decode(ch, skip_special_tokens=False),
                    )
                )
    print(
        f"  [Pillar 2] DONE cal={tracker.cal_tokens:,}/{tracker.cal_target:,} "
        f"probe={tracker.probe_tokens:,}/{tracker.probe_target:,} held={tracker.held_tokens:,}/{tracker.held_target:,}",
        flush=True,
    )
    return metas


# ===================================================================================================
# PILLAR 4: Jack's Exact 991 Curated Gutenberg IDs + Proofread Standard Ebooks Classics
# ===================================================================================================
def extract_standard_ebook_from_commit(repo_dir: Path, commit_sha: str) -> list[tuple[str, str]]:
    blobs = read_tracked_git_blobs(repo_dir, commit_sha, exts=(".xhtml",), min_bytes=500, max_bytes=5_000_000, path_prefix="src/epub/text/")
    chapters: list[tuple[str, str]] = []
    skip_stems = {"colophon", "imprint", "titlepage", "uncopyright", "loi", "halftitlepage", "endnotes"}
    for rel_path, raw in sorted(blobs):
        stem = Path(rel_path).stem
        if stem.lower() in skip_stems:
            continue
        try:
            root = ET.fromstring(raw)
            body = next((el for el in root.iter() if el.tag.endswith("body")), None)
            if body is None:
                continue
            paras = []
            for el in body.iter():
                tag = el.tag.rsplit("}", 1)[-1].lower()
                if tag in ("p", "h1", "h2", "h3", "h4", "blockquote", "li"):
                    txt = re.sub(r"\s+", " ", html.unescape("".join(el.itertext()).strip()))
                    if txt:
                        paras.append(txt)
            joined = "\n\n".join(paras).strip()
            if len(joined) >= 1000:
                chapters.append((stem, joined))
        except Exception:
            continue
    return chapters


def collect_pillar4_curated_prose(
    tok: Any,
    tracker: BudgetTracker,
    cache_dir: Path,
    *,
    min_tokens: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    curated_gids: set[int] = set(int(x) for x in json.loads(CURATED_GUTENBERG_PATH.read_text(encoding="utf-8"))["gutenberg_ids"])
    metas: list[dict[str, Any]] = []

    print("[Pillar 4A] Verifying/cloning Standard Ebooks proofread classics...", flush=True)
    for book_id, url in STANDARD_EBOOKS_REPOS:
        if tracker.done():
            break
        dest = cache_dir / "standardebooks" / book_id
        ok, sha = shallow_clone_verified(url, dest, cache_dir)
        bmeta = {"source_id": book_id, "upstream": url, "license": "CC0/Public-Domain", "commit": sha, "ok": ok, "docs": 0}
        if ok:
            chapters = extract_standard_ebook_from_commit(dest, sha)
            hkey = canonical_hash_key("standardebooks", book_id)
            sp = split_of_bucket(hash_bucket(hkey))
            out_split = "held_raw" if sp == "held" else sp
            if chapters and tracker.need(out_split):
                full_book = "\n\n".join(ch_txt for _, ch_txt in chapters)
                ids = tok.encode(full_book, add_special_tokens=False)
                for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=5)):
                    if tracker.add(
                        DocRecord(
                            pillar="classic_prose_monographs",
                            source_id=book_id,
                            license="Public-Domain/CC0",
                            upstream=f"{url}@{sha[:12]}",
                            hash_keys=[hkey],
                            unit_key=f"{hkey}#arc{ci}",
                            split=out_split,
                            token_ids=ch,
                            content_spans=[ch],
                            raw_text=tok.decode(ch, skip_special_tokens=False),
                        )
                    ):
                        bmeta["docs"] += 1
        metas.append(bmeta)

    # 4B: STRICTLY Jack's 991 curated Gutenberg IDs ONLY (ZERO unfiltered Gutenberg!)
    if not tracker.done():
        pg_rev = HfApi().dataset_info("common-pile/project_gutenberg_filtered").sha
        print(f"[Pillar 4B] Streaming common-pile/project_gutenberg_filtered@{pg_rev[:12]} (STRICTLY {len(curated_gids)} curated_gutenberg_ids)...", flush=True)
        pg_meta = {
            "source_id": "curated_gutenberg_canon",
            "upstream": f"https://huggingface.co/datasets/common-pile/project_gutenberg_filtered@{pg_rev[:12]}",
            "revision": pg_rev,
            "curated_allowlist_count": len(curated_gids),
            "license": "Public-Domain",
            "scanned": 0,
            "matched_books": 0,
            "accepted_docs": 0,
        }
        ds = load_dataset("common-pile/project_gutenberg_filtered", split="train", revision=pg_rev, streaming=True)
        it = iter(ds)
        try:
            for row in it:
                if tracker.done() or pg_meta["scanned"] >= 55000:
                    break
                pg_meta["scanned"] += 1
                raw_id = str(row.get("id") or "").strip()
                if not raw_id.isdigit():
                    continue
                gid_int = int(raw_id)
                if gid_int not in curated_gids or gid_int in STANDARD_EBOOKS_GUTENBERG_IDS:
                    continue
                row_meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                title_low = str(row_meta.get("title") or "").lower()
                if any(m in title_low for m in STANDARD_EBOOKS_TITLE_MARKERS):
                    continue
                pg_meta["matched_books"] += 1
                text = clean_gutenberg_text(str(row.get("text") or ""))
                if len(text) < min_tokens * 4:
                    continue
                hkey = canonical_hash_key("curated_gutenberg", raw_id)
                sp = split_of_bucket(hash_bucket(hkey))
                out_split = "held_raw" if sp == "held" else sp
                if not tracker.need(out_split):
                    continue
                ids = tok.encode(text, add_special_tokens=False)
                for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=3)):
                    if tracker.add(
                        DocRecord(
                            pillar="classic_prose_monographs",
                            source_id="curated_gutenberg_canon",
                            license="Public-Domain",
                            upstream=f"https://huggingface.co/datasets/common-pile/project_gutenberg_filtered@{pg_rev[:12]}",
                            hash_keys=[hkey],
                            unit_key=f"{hkey}#c{ci}",
                            split=out_split,
                            token_ids=ch,
                            content_spans=[ch],
                            raw_text=tok.decode(ch, skip_special_tokens=False),
                        )
                    ):
                        pg_meta["accepted_docs"] += 1
                if pg_meta["scanned"] % 5000 == 0:
                    print(
                        f"  [Pillar 4B] scanned={pg_meta['scanned']} matched_books={pg_meta['matched_books']} "
                        f"cal={tracker.cal_tokens:,}/{tracker.cal_target:,} probe={tracker.probe_tokens:,}/{tracker.probe_target:,} "
                        f"held={tracker.held_tokens:,}/{tracker.held_target:,}",
                        flush=True,
                    )
        finally:
            del it, ds
        metas.append(pg_meta)

    print(
        f"  [Pillar 4] DONE cal={tracker.cal_tokens:,}/{tracker.cal_target:,} "
        f"probe={tracker.probe_tokens:,}/{tracker.probe_target:,} held={tracker.held_tokens:,}/{tracker.held_target:,}",
        flush=True,
    )
    return metas


# ===================================================================================================
# PILLAR 5: Pure Technical Specs & Manuals (RFCs + PEPs + Firecrawl NIST + Rust/CPython Docs; ZERO Caselaw!)
# ===================================================================================================
def fetch_url_text(url: str, timeout: int = 30) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": "synHalo1-public-curation"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", errors="ignore")
    except Exception:
        return None


def firecrawl_scrape_markdown(api_key: str, url: str) -> str | None:
    req = urllib.request.Request(
        "https://api.firecrawl.dev/v1/scrape",
        data=json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": True}).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "User-Agent": "synHalo1-public-curation"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.loads(r.read().decode("utf-8"))
            return ((data.get("data") or {}).get("markdown") or "").strip() or None
    except Exception as e:
        print(f"    [Firecrawl warn] {url}: {type(e).__name__}", flush=True)
        return None


def collect_pillar5_technical_specs(
    tok: Any,
    tracker: BudgetTracker,
    cache_dir: Path,
    firecrawl_key: str,
    *,
    min_tokens: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    metas: list[dict[str, Any]] = []

    # 5A: Landmark IETF RFCs (cap 45% so PEPs, NIST, and Rust/CPython docs all contribute cleanly!)
    print(f"[Pillar 5A] Fetching {len(LANDMARK_RFCS)} landmark IETF RFCs (BCP-78 stripped)...", flush=True)
    rfc_dir = cache_dir / "rfcs"
    rfc_count = 0
    rfc_cal_cap = int(tracker.cal_target * 0.55)
    rfc_probe_cap = int(tracker.probe_target * 0.55)
    for rfc_num in LANDMARK_RFCS:
        if tracker.done():
            break
        hkey = canonical_hash_key("ietf_rfc", f"rfc{rfc_num}")
        sp = split_of_bucket(hash_bucket(hkey))
        out_split = "held_raw" if sp == "held" else sp
        if not tracker.need(out_split):
            continue
        if out_split == "cal" and tracker.cal_tokens >= rfc_cal_cap:
            continue
        if out_split == "probe" and tracker.probe_tokens >= rfc_probe_cap:
            continue
        local_f = rfc_dir / f"rfc{rfc_num}.txt"
        try:
            txt = clean_rfc_text(safe_read_text(local_f, cache_dir))
        except FileNotFoundError:
            raw = fetch_url_text(f"https://www.rfc-editor.org/rfc/rfc{rfc_num}.txt")
            if not raw:
                continue
            txt = clean_rfc_text(raw)
            safe_write_text(local_f, txt, cache_dir)
        ids = tok.encode(txt, add_special_tokens=False)
        for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=2)):
            if tracker.add(
                DocRecord(
                    pillar="technical_specs_manuals",
                    source_id="ietf_rfc",
                    license="IETF-Public-Standard",
                    upstream=f"https://www.rfc-editor.org/rfc/rfc{rfc_num}.txt",
                    hash_keys=[hkey],
                    unit_key=f"{hkey}#c{ci}",
                    split=out_split,
                    token_ids=ch,
                    content_spans=[ch],
                    raw_text=tok.decode(ch, skip_special_tokens=False),
                )
            ):
                rfc_count += 1
    metas.append({"source_id": "ietf_rfcs", "upstream": "https://www.rfc-editor.org/rfc/", "license": "IETF-Public", "accepted_docs": rfc_count})

    # 5B: Python PEPs (verified commit blobs)
    print("[Pillar 5B] Verifying/cloning Python PEPs...", flush=True)
    pep_dir = cache_dir / "repos" / "python_peps"
    ok_pep, pep_sha = shallow_clone_verified("https://github.com/python/peps.git", pep_dir, cache_dir)
    pep_docs = 0
    pep_cal_cap = int(tracker.cal_target * 0.85)
    if ok_pep:
        pep_blobs = sorted(read_tracked_git_blobs(pep_dir, pep_sha, exts=(".rst",), min_bytes=500, max_bytes=500_000, path_prefix="peps/pep-"))
        for bi in range(0, len(pep_blobs), 10):
            group = pep_blobs[bi : bi + 10]
            gkey = f"{Path(group[0][0]).stem}_to_{Path(group[-1][0]).stem}"
            hkey = canonical_hash_key("python_peps", gkey)
            sp = split_of_bucket(hash_bucket(hkey))
            out_split = "held_raw" if sp == "held" else sp
            if not tracker.need(out_split) or (out_split == "cal" and tracker.cal_tokens >= pep_cal_cap):
                continue
            joined = "\n\n".join(f"=== {Path(rp).name} ===\n{txt.strip()}" for rp, txt in group)
            ids = tok.encode(joined, add_special_tokens=False)
            for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=1)):
                if tracker.add(
                    DocRecord(
                        pillar="technical_specs_manuals",
                        source_id="python_peps",
                        license="CC0-1.0/Public-Domain",
                        upstream=f"https://github.com/python/peps@{pep_sha[:12]}",
                        hash_keys=[hkey],
                        unit_key=f"{hkey}#c{ci}",
                        split=out_split,
                        token_ids=ch,
                        content_spans=[ch],
                        raw_text=tok.decode(ch, skip_special_tokens=False),
                    )
                ):
                    pep_docs += 1
    metas.append({"source_id": "python_peps", "upstream": "https://github.com/python/peps", "commit": pep_sha, "license": "CC0/PD", "accepted_docs": pep_docs})

    # 5C: NIST Cybersecurity & AI RMF Standards (ALWAYS read cached NIST markdown even if firecrawl_key is absent!)
    nist_dir = cache_dir / "nist_firecrawl"
    nist_docs = 0
    print(f"[Pillar 5C] Loading/scraping {len(NIST_PUBLIC_URLS)} public NIST standards...", flush=True)
    for nid, url in NIST_PUBLIC_URLS:
        local_md = nist_dir / f"{nid}.md"
        try:
            md = safe_read_text(local_md, cache_dir)
        except FileNotFoundError:
            if not firecrawl_key:
                continue
            md = firecrawl_scrape_markdown(firecrawl_key, url) or ""
            if md:
                safe_write_text(local_md, md, cache_dir)
        md = clean_nist_markdown(md)
        if len(md) < 8000:
            continue
        hkey = canonical_hash_key("nist_sp", nid)
        sp = split_of_bucket(hash_bucket(hkey))
        out_split = "held_raw" if sp == "held" else sp
        if not tracker.need(out_split):
            continue
        ids = tok.encode(md, add_special_tokens=False)
        for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=3)):
            if tracker.add(
                DocRecord(
                    pillar="technical_specs_manuals",
                    source_id="nist_security_standards",
                    license="US-Gov-Public-Domain",
                    upstream=url,
                    hash_keys=[hkey],
                    unit_key=f"{hkey}#c{ci}",
                    split=out_split,
                    token_ids=ch,
                    content_spans=[ch],
                    raw_text=tok.decode(ch, skip_special_tokens=False),
                )
            ):
                nist_docs += 1
    metas.append({"source_id": "nist_security_standards", "upstream": "https://nvlpubs.nist.gov/", "license": "US-Gov-Public-Domain", "accepted_docs": nist_docs})

    # 5D: Clean Engineering Reference Manuals (Rust Reference + CPython Reference & Stdlib Docs — ZERO Caselaw!)
    for man_id, url, lic, prefix, exts in MANUAL_REPOS:
        if tracker.done():
            break
        repo_name = "cpython" if "cpython" in url else man_id
        dest = cache_dir / "repos" / repo_name
        print(f"[Pillar 5D] Reading technical manual {man_id} ({prefix})...", flush=True)
        ok, sha = shallow_clone_verified(url, dest, cache_dir)
        man_docs = 0
        if ok:
            blobs = sorted(read_tracked_git_blobs(dest, sha, exts=exts, min_bytes=1200, max_bytes=400_000, path_prefix=prefix))
            # Group 4 contiguous manual chapters into 8K-24K coherent manual sections
            for bi in range(0, len(blobs), 4):
                group = blobs[bi : bi + 4]
                gkey = f"{man_id}_{Path(group[0][0]).stem}_to_{Path(group[-1][0]).stem}"
                hkey = canonical_hash_key("tech_manual", gkey)
                sp = split_of_bucket(hash_bucket(hkey))
                out_split = "held_raw" if sp == "held" else sp
                if not tracker.need(out_split):
                    continue
                joined = "\n\n".join(f"=== {rp} ===\n{txt.strip()}" for rp, txt in group)
                ids = tok.encode(joined, add_special_tokens=False)
                for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=2)):
                    if tracker.add(
                        DocRecord(
                            pillar="technical_specs_manuals",
                            source_id=man_id,
                            license=lic,
                            upstream=f"{url}@{sha[:12]}",
                            hash_keys=[hkey],
                            unit_key=f"{hkey}#c{ci}",
                            split=out_split,
                            token_ids=ch,
                            content_spans=[ch],
                            raw_text=tok.decode(ch, skip_special_tokens=False),
                        )
                    ):
                        man_docs += 1
        metas.append({"source_id": man_id, "upstream": url, "commit": sha, "license": lic, "accepted_docs": man_docs})

    print(
        f"  [Pillar 5] DONE cal={tracker.cal_tokens:,}/{tracker.cal_target:,} "
        f"probe={tracker.probe_tokens:,}/{tracker.probe_target:,} held={tracker.held_tokens:,}/{tracker.held_target:,}",
        flush=True,
    )
    return metas


# ===================================================================================================
# Stage A -> Build Drop-In `public_trace_queue.jsonl` for Native `Inkling-2-Mini` (`shard_fast.py`)
# ===================================================================================================
def build_native_trace_queue(
    tok: Any,
    raw_docs: list[DocRecord],
    out_queue_path: Path,
    *,
    held_raw_pillar_targets: dict[str, int],
    cal_prompts: int = 380,
    probe_prompts: int = 32,
    held_prompts: int = 90,
) -> dict[str, int]:
    """Build a 100%-public prompt queue JSONL (`shard_fast.py` format) for native `Inkling-2-Mini` vLLM generation.

    CRITICAL DISJOINTNESS:
      - `cal` trace prompts draw ONLY from `cal` docs (buckets < 85), NEVER from `probe` or `held_raw`.
      - `probe` trace prompts draw from `probe` docs (buckets 85..89) + probe-bucket craft prompts.
      - `held_replies` trace prompts draw STRICTLY from surplus held docs BEYOND each pillar's front-trimmed
        `public_held1_raw` budget (ZERO docs shared with `public_held1_raw`!).
    """
    rows: list[dict[str, Any]] = []
    counts = {"cal": 0, "probe": 0, "held_replies": 0}

    for pid, domain, prompt in PUBLIC_CRAFT_PROMPTS:
        hkey = canonical_hash_key("public_craft", pid)
        sp = split_of_bucket(hash_bucket(hkey))
        target_split = "held_replies" if sp == "held" else sp
        prompt_ids = tok.encode(prompt, add_special_tokens=False)
        rows.append(
            {
                "id": f"nat_craft::{target_split}::{pid}",
                "prompt": prompt,
                "prompt_tokens": len(prompt_ids) + 48,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "max_output_tokens": 3584,
                "reasoning_effort": 0.9,
                "domain": domain,
                "source": "public_craft_prompts",
                "task": f"craft_{domain}",
                "context_band": "short_med",
                "kind": "generated",
                "target_split": target_split,
                "hash_key": hkey,
            }
        )
        counts[target_split] += 1

    by_split_pillar: dict[tuple[str, str], list[DocRecord]] = defaultdict(list)
    for d in raw_docs:
        by_split_pillar[(d.split, d.pillar)].append(d)

    # Strictly partition held docs per pillar: front docs reserved for `public_held1_raw`, ONLY surplus beyond target
    # (and disjoint hash_keys!) enters `held_replies_surplus`!
    for p, hr_tgt in held_raw_pillar_targets.items():
        lst = by_split_pillar.get(("held_raw", p), [])
        reserved_front = trim_to_budget(lst, hr_tgt)
        reserved_hkeys = {hk for d in reserved_front for hk in d.hash_keys}
        surplus = [d for d in lst[len(reserved_front) :] if not (set(d.hash_keys) & reserved_hkeys)]
        by_split_pillar[("held_replies_surplus", p)] = surplus

    def _add_passage_prompts(src_split: str, target_split: str, limit: int) -> None:
        pillars = sorted(LONGCTX_TASK_TEMPLATES.keys())
        cursors = {p: 0 for p in pillars}
        added = 0
        while added < limit:
            progressed = False
            for p in pillars:
                if added >= limit:
                    break
                lst = by_split_pillar.get((src_split, p), [])
                ci = cursors[p]
                if ci >= len(lst):
                    continue
                d = lst[ci]
                cursors[p] = ci + 1
                progressed = True
                text = d.raw_text.strip()
                if len(text) < 12_000:
                    continue
                passage = text[:28_000]
                tmpl_list = LONGCTX_TASK_TEMPLATES[p]
                tmpl = tmpl_list[added % len(tmpl_list)]
                prompt = tmpl.format(passage=passage)
                prompt_ids = tok.encode(prompt, add_special_tokens=False)
                ptoks = len(prompt_ids) + 64
                if ptoks > 16384:
                    continue
                rid = f"nat_ctx::{target_split}::{p}::{d.unit_key}"
                rows.append(
                    {
                        "id": rid,
                        "prompt": prompt,
                        "prompt_tokens": ptoks,
                        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                        "max_output_tokens": 3584,
                        "reasoning_effort": 0.9,
                        "domain": p,
                        "source": d.source_id,
                        "task": f"analyze_{p}",
                        "context_band": "long_8k_16k",
                        "kind": "highctx",
                        "target_split": target_split,
                        "hash_key": d.hash_keys[0],
                    }
                )
                counts[target_split] += 1
                added += 1
            if not progressed:
                break

    _add_passage_prompts("cal", "cal", cal_prompts)
    _add_passage_prompts("probe", "probe", probe_prompts)
    _add_passage_prompts("held_replies_surplus", "held_replies", held_prompts)

    with out_queue_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return counts


# ===================================================================================================
# EXACT Stride-1 32-Token Rolling-Hash Decontamination (ALL 6 split pairs!)
# ===================================================================================================
_MASK64 = (1 << 64) - 1
_BASE = 1000003


def _build_32gram_index(docs: list[DocRecord], *, n: int = 32) -> dict[int, list[tuple[int, int, int]]]:
    base_pow = pow(_BASE, n - 1, 1 << 64)
    index: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for di, d in enumerate(docs):
        for si, seq in enumerate(d.content_spans):
            if len(seq) < n:
                continue
            h = 0
            for t in seq[:n]:
                h = (h * _BASE + (t + 1)) & _MASK64
            index[h].append((di, si, 0))
            for pos in range(1, len(seq) - n + 1):
                h = ((h - (seq[pos - 1] + 1) * base_pow) * _BASE + (seq[pos + n - 1] + 1)) & _MASK64
                index[h].append((di, si, pos))
    return index


def decontaminate_exact_stride1(
    candidate_docs: list[DocRecord],
    reference_docs: list[DocRecord],
    *,
    n: int = 32,
) -> tuple[list[DocRecord], int]:
    ref_index = _build_32gram_index(reference_docs, n=n)
    if not ref_index:
        return list(candidate_docs), 0
    base_pow = pow(_BASE, n - 1, 1 << 64)
    kept: list[DocRecord] = []
    dropped = 0
    for d in candidate_docs:
        hit = False
        for seq in d.content_spans:
            if len(seq) < n:
                continue
            h = 0
            for t in seq[:n]:
                h = (h * _BASE + (t + 1)) & _MASK64
            for pos in range(len(seq) - n + 1):
                if pos > 0:
                    h = ((h - (seq[pos - 1] + 1) * base_pow) * _BASE + (seq[pos + n - 1] + 1)) & _MASK64
                bucket = ref_index.get(h)
                if bucket is not None:
                    cand_slice = seq[pos : pos + n]
                    for ref_di, ref_si, ref_pos in bucket:
                        if reference_docs[ref_di].content_spans[ref_si][ref_pos : ref_pos + n] == cand_slice:
                            hit = True
                            break
                if hit:
                    break
            if hit:
                break
        if hit:
            dropped += 1
        else:
            kept.append(d)
    return kept, dropped


def trim_to_budget(docs: list[DocRecord], target_tokens: int) -> list[DocRecord]:
    out: list[DocRecord] = []
    tot = 0
    for d in docs:
        if tot >= target_tokens and out:
            break
        out.append(d)
        tot += len(d.token_ids)
    return out


def interleave_by_pillar(docs_by_pillar: dict[str, list[DocRecord]]) -> list[DocRecord]:
    queues = {pn: list(docs_by_pillar[pn]) for pn in sorted(docs_by_pillar.keys())}
    out: list[DocRecord] = []
    while any(queues.values()):
        for pn in sorted(queues.keys()):
            if queues[pn]:
                out.append(queues[pn].pop(0))
    return out


def length_stats(docs: list[DocRecord]) -> dict[str, Any]:
    if not docs:
        return {"docs": 0, "tokens": 0}
    lens = sorted(len(d.token_ids) for d in docs)
    n = len(lens)
    return {
        "docs": n,
        "tokens": sum(lens),
        "min_tok": lens[0],
        "p10_tok": lens[int(0.10 * (n - 1))],
        "p50_tok": lens[int(0.50 * (n - 1))],
        "p90_tok": lens[int(0.90 * (n - 1))],
        "max_tok": lens[-1],
        "mean_tok": round(sum(lens) / n, 1),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def load_pinned_tokenizer(tokenizer_arg: str, tokenizer_revision: str) -> tuple[Any, dict[str, Any]]:
    local_p = Path(tokenizer_arg)
    if local_p.is_dir():
        tok = AutoTokenizer.from_pretrained(str(local_p))
        canon_name = "thinkingmachines/Inkling-2-Mini" if local_p.name == "Inkling-2-Mini" else local_p.name
        meta: dict[str, Any] = {"source": canon_name, "revision": "verified_local_artifacts", "vocab_size": len(tok)}
        for fn in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
            fp = local_p / fn
            if not fp.exists():
                raise SystemExit(f"Local tokenizer dir missing required {fn}: {local_p}")
            meta[f"{fn}_sha256"] = sha256_file(fp)
        return tok, meta

    from huggingface_hub import HfApi, hf_hub_download

    resolved_sha = HfApi().model_info(tokenizer_arg, revision=tokenizer_revision).sha
    tok = AutoTokenizer.from_pretrained(tokenizer_arg, revision=resolved_sha)
    meta = {"source": tokenizer_arg, "revision": resolved_sha, "vocab_size": len(tok)}
    for fn in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
        downloaded = Path(hf_hub_download(repo_id=tokenizer_arg, filename=fn, revision=resolved_sha))
        meta[f"{fn}_sha256"] = sha256_file(downloaded)
    return tok, meta


def write_split_artifacts(
    out_dir: Path,
    stem: str,
    docs: list[DocRecord],
    *,
    vocab_size: int,
    min_tokens: int,
    max_tokens: int,
) -> dict[str, str]:
    ids_path = out_dir / f"{stem}.ids"
    jsonl_path = out_dir / f"{stem}.jsonl"
    with ids_path.open("w", encoding="utf-8") as f_ids, jsonl_path.open("w", encoding="utf-8") as f_jl:
        for d in docs:
            n = len(d.token_ids)
            if n < min_tokens or n > max_tokens:
                raise ValueError(f"Doc {d.unit_key} length {n} outside [{min_tokens}, {max_tokens}]")
            if any(t < 0 or t >= vocab_size for t in d.token_ids):
                raise ValueError(f"Out-of-vocab token ID in {d.unit_key}")
            f_ids.write(" ".join(map(str, d.token_ids)) + "\n")
            f_jl.write(
                json.dumps(
                    {
                        "pillar": d.pillar,
                        "source_id": d.source_id,
                        "license": d.license,
                        "upstream": d.upstream,
                        "hash_keys": d.hash_keys,
                        "unit_key": d.unit_key,
                        "split": d.split,
                        "is_chat": d.is_chat,
                        "num_tokens": n,
                        "text": d.raw_text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return {ids_path.name: sha256_file(ids_path), jsonl_path.name: sha256_file(jsonl_path)}


def run_stage_a(args: argparse.Namespace) -> int:
    t0 = time.time()
    stage_dir = Path(os.path.abspath(str(args.stage_a_dir)))
    if stage_dir.is_symlink() or stage_dir.exists():
        raise SystemExit(f"Refusing existing/symlink --stage-a-dir {stage_dir}; pass a fresh path.")
    cache_dir = Path(os.path.abspath(str(args.cache_dir)))
    os.close(_open_abs_dir_nofollow(cache_dir, create=True))

    tok, tok_meta = load_pinned_tokenizer(args.tokenizer, args.tokenizer_revision)
    fc_key = load_firecrawl_key(args.secrets_file)
    print(f"[Stage A] Tokenizer ready (vocab={len(tok)}); firecrawl={'present' if fc_key else 'absent'}", flush=True)

    pillar_specs = {
        "stem_papers": (int(args.cal_tokens * 0.25), int(args.probe_tokens * 0.25), int(args.held_raw_tokens * 0.30)),
        "systems_formal_code": (int(args.cal_tokens * 0.20), int(args.probe_tokens * 0.20), int(args.held_raw_tokens * 0.25)),
        "classic_prose_monographs": (int(args.cal_tokens * 0.20), int(args.probe_tokens * 0.20), int(args.held_raw_tokens * 0.25)),
        "technical_specs_manuals": (int(args.cal_tokens * 0.15), int(args.probe_tokens * 0.15), int(args.held_raw_tokens * 0.20)),
    }
    p1 = BudgetTracker(*pillar_specs["stem_papers"])
    p2 = BudgetTracker(*pillar_specs["systems_formal_code"])
    p4 = BudgetTracker(*pillar_specs["classic_prose_monographs"])
    p5 = BudgetTracker(*pillar_specs["technical_specs_manuals"])

    prov: dict[str, Any] = {}
    prov["pillar1_curated_stem_papers"] = collect_pillar1_curated_papers(
        tok, p1, min_tokens=args.min_doc_tokens, max_tokens=args.max_doc_tokens
    )
    prov["pillar2_disjoint_systems_code"] = collect_pillar2_disjoint_code(
        tok, p2, cache_dir, min_tokens=args.min_doc_tokens, max_tokens=args.max_doc_tokens
    )
    prov["pillar4_curated_gutenberg_and_se"] = collect_pillar4_curated_prose(
        tok, p4, cache_dir, min_tokens=args.min_doc_tokens, max_tokens=args.max_doc_tokens
    )
    prov["pillar5_technical_specs_zero_caselaw"] = collect_pillar5_technical_specs(
        tok, p5, cache_dir, fc_key, min_tokens=args.min_doc_tokens, max_tokens=args.max_doc_tokens
    )

    raw_docs = p1.docs + p2.docs + p4.docs + p5.docs
    stage_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = stage_dir.parent / f".{stage_dir.name}.staging.{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=False)
    try:
        # Save Stage A raw docs + metadata for `--mode finalize`
        with (tmp_dir / "stage_a_docs.jsonl").open("w", encoding="utf-8") as fh:
            for d in raw_docs:
                fh.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")

        q_counts = build_native_trace_queue(
            tok,
            raw_docs,
            tmp_dir / "public_trace_queue.jsonl",
            held_raw_pillar_targets={pn: sp[2] for pn, sp in pillar_specs.items()},
            cal_prompts=args.cal_trace_prompts,
            probe_prompts=args.probe_trace_prompts,
            held_prompts=args.held_trace_prompts,
        )
        meta_out = {
            "schema_version": "halo.public_v3_stage_a.v1",
            "tokenizer": tok_meta,
            "cal_tokens": args.cal_tokens,
            "probe_tokens": args.probe_tokens,
            "held_raw_tokens": args.held_raw_tokens,
            "held_replies_tokens": args.held_replies_tokens,
            "min_doc_tokens": args.min_doc_tokens,
            "max_doc_tokens": args.max_doc_tokens,
            "trace_queue_counts": q_counts,
            "raw_doc_counts_by_pillar": {
                pn: {
                    sp: sum(len(d.token_ids) for d in raw_docs if d.pillar == pn and d.split == sp)
                    for sp in ("cal", "probe", "held_raw")
                }
                for pn in sorted(pillar_specs.keys())
            },
            "provenance": prov,
            "wall_seconds": round(time.time() - t0, 1),
        }
        (tmp_dir / "stage_a_manifest.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")
        os.mkdir(stage_dir, 0o755)
        try:
            for item in sorted(tmp_dir.iterdir()):
                os.rename(item, stage_dir / item.name)
            tmp_dir.rmdir()
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    print(f"\n=== STAGE A COMPLETE ({round(time.time() - t0, 1)}s) -> {stage_dir} ===", flush=True)
    print(f"  Trace queue prompts ready for native Inkling-2-Mini (shard_fast.py): {q_counts}", flush=True)
    for pn, sp_map in meta_out["raw_doc_counts_by_pillar"].items():
        print(f"  {pn:28s} cal={sp_map['cal']:10,d} probe={sp_map['probe']:8,d} held_raw={sp_map['held_raw']:9,d}", flush=True)
    return 0


def run_finalize(args: argparse.Namespace) -> int:
    t0 = time.time()
    stage_dir = Path(os.path.abspath(str(args.stage_a_dir)))
    traces_dir = Path(os.path.abspath(str(args.native_traces_dir)))
    raw_out = args.output_dir
    if raw_out.is_symlink() or raw_out.exists():
        raise SystemExit(f"Refusing existing/symlink --output-dir {raw_out}")
    out_dir = Path(os.path.abspath(str(raw_out)))

    stage_mf = json.loads((stage_dir / "stage_a_manifest.json").read_text(encoding="utf-8"))
    tok, tok_meta = load_pinned_tokenizer(args.tokenizer, args.tokenizer_revision)
    # Verify Stage-A tokenizer artifact hashes match Finalize tokenizer bit-for-bit!
    for fn in ("tokenizer.json_sha256", "chat_template.jinja_sha256", "tokenizer_config.json_sha256"):
        if stage_mf["tokenizer"].get(fn) != tok_meta.get(fn):
            raise SystemExit(
                f"Tokenizer mismatch between Stage A and Finalize on {fn}: "
                f"{stage_mf['tokenizer'].get(fn)} != {tok_meta.get(fn)}"
            )
    vocab_size = len(tok)
    special_ids = set(tok.all_special_ids)
    vocab = tok.get_vocab()
    sys_id = vocab.get("<|message_system|>")
    end_id = vocab.get("<|end_message|>")
    unk_id = getattr(tok, "unk_token_id", None)
    if not (
        isinstance(sys_id, int) and sys_id >= 0 and sys_id != unk_id and sys_id in special_ids
        and isinstance(end_id, int) and end_id >= 0 and end_id != unk_id and end_id in special_ids
    ):
        raise SystemExit("Tokenizer missing required Inkling special framing markers.")

    # Load queue metadata for hash_key + target_split + prompt identity verification
    q_meta: dict[str, dict[str, Any]] = {}
    with (stage_dir / "public_trace_queue.jsonl").open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                obj = json.loads(ln)
                q_meta[obj["id"]] = obj

    # Load Stage A raw docs
    raw_docs: list[DocRecord] = []
    with (stage_dir / "stage_a_docs.jsonl").open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                raw_docs.append(DocRecord(**json.loads(ln)))

    # Ingest TRUE NATIVE `Inkling-2-Mini` vLLM traces (`prompt_token_ids + token_ids`, zero re-tokenization!)
    min_tok = int(stage_mf["min_doc_tokens"])
    max_tok = int(stage_mf["max_doc_tokens"])
    native_docs: list[DocRecord] = []
    trace_files = sorted(traces_dir.glob("*.jsonl")) if traces_dir.is_dir() else [traces_dir]
    if not trace_files:
        raise SystemExit(f"No native trace JSONL shards found in {traces_dir}")

    short_by_split: dict[str, list[tuple[str, list[int], list[list[int]]]]] = defaultdict(list)
    seen_rids: set[str] = set()
    ingested_rows = 0
    for tf in trace_files:
        with tf.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                rid = str(rec.get("id") or "")
                qm = q_meta.get(rid)
                if qm is None or rid in seen_rids:
                    continue
                # Verify trace actually came from native Inkling-2-Mini (reject foreign/weak model shards!)
                model_name = str(rec.get("model") or "").lower()
                if "inkling-2-mini" not in model_name and "inkling_2_mini" not in model_name:
                    raise SystemExit(f"Refusing non-native trace model {rec.get('model')!r} in {tf.name} (id={rid})")
                p_ids = rec.get("prompt_token_ids") or []
                a_ids = rec.get("token_ids") or []
                if not p_ids or not a_ids:
                    continue
                # Verify prompt_token_ids actually contains the queued prompt text!
                decoded_prompt = tok.decode(p_ids, skip_special_tokens=True)
                queued_prefix = qm["prompt"][:200].strip()
                if queued_prefix and queued_prefix not in decoded_prompt:
                    raise SystemExit(f"Prompt content mismatch on trace id={rid} in {tf.name}!")
                seen_rids.add(rid)
                full_ids = [int(x) for x in p_ids] + [int(x) for x in a_ids]
                if len(full_ids) > max_tok:
                    continue
                spans = extract_rendered_chat_content_spans(
                    full_ids, special_ids=special_ids, system_role_id=sys_id, end_msg_id=end_id
                )
                target_split = str(qm["target_split"])
                hkey = str(qm["hash_key"])
                ingested_rows += 1
                if len(full_ids) >= min_tok:
                    native_docs.append(
                        DocRecord(
                            pillar="native_inkling2_traces",
                            source_id=f"native_inkling2_{qm['domain']}",
                            license="Native-Inkling-2-Mini-On-Public-Prompts (Apache-2.0)",
                            upstream="https://huggingface.co/thinkingmachines/Inkling-2-Mini",
                            hash_keys=[hkey],
                            unit_key=rid,
                            split=target_split,
                            token_ids=full_ids,
                            content_spans=spans,
                            raw_text=tok.decode(full_ids, skip_special_tokens=False),
                            is_chat=True,
                        )
                    )
                else:
                    short_by_split[target_split].append((hkey, full_ids, spans))

    # Concatenate short native craft traces strictly within the same split into [min_tok, max_tok] multi-example docs
    for sp_name, items in short_by_split.items():
        cur_keys: list[str] = []
        cur_ids: list[int] = []
        cur_spans: list[list[int]] = []
        gi = 0
        for hkey, fids, spans in items:
            if cur_ids and len(cur_ids) + len(fids) > max_tok:
                if len(cur_ids) >= min_tok:
                    native_docs.append(
                        DocRecord(
                            pillar="native_inkling2_traces",
                            source_id="native_inkling2_craft_packed",
                            license="Native-Inkling-2-Mini-On-Public-Prompts (Apache-2.0)",
                            upstream="https://huggingface.co/thinkingmachines/Inkling-2-Mini",
                            hash_keys=list(cur_keys),
                            unit_key=f"nat_craft_pack:{sp_name}#g{gi}",
                            split=sp_name,
                            token_ids=list(cur_ids),
                            content_spans=list(cur_spans),
                            raw_text=tok.decode(cur_ids, skip_special_tokens=False),
                            is_chat=True,
                        )
                    )
                    gi += 1
                cur_keys, cur_ids, cur_spans = [hkey], list(fids), list(spans)
            else:
                cur_keys.append(hkey)
                cur_ids.extend(fids)
                cur_spans.extend(spans)
        if len(cur_ids) >= min_tok:
            native_docs.append(
                DocRecord(
                    pillar="native_inkling2_traces",
                    source_id="native_inkling2_craft_packed",
                    license="Native-Inkling-2-Mini-On-Public-Prompts (Apache-2.0)",
                    upstream="https://huggingface.co/thinkingmachines/Inkling-2-Mini",
                    hash_keys=list(cur_keys),
                    unit_key=f"nat_craft_pack:{sp_name}#g{gi}",
                    split=sp_name,
                    token_ids=list(cur_ids),
                    content_spans=list(cur_spans),
                    raw_text=tok.decode(cur_ids, skip_special_tokens=False),
                    is_chat=True,
                )
            )

    print(f"[Finalize] Ingested {ingested_rows} native Inkling-2-Mini traces -> {len(native_docs)} lengthy docs", flush=True)

    cal_tok_tgt = int(stage_mf["cal_tokens"])
    probe_tok_tgt = int(stage_mf["probe_tokens"])
    held_raw_tgt = int(stage_mf["held_raw_tokens"])
    held_rep_tgt = int(stage_mf["held_replies_tokens"])

    pillar_specs = {
        "stem_papers": (int(cal_tok_tgt * 0.25), int(probe_tok_tgt * 0.25), int(held_raw_tgt * 0.30)),
        "systems_formal_code": (int(cal_tok_tgt * 0.20), int(probe_tok_tgt * 0.20), int(held_raw_tgt * 0.25)),
        "native_inkling2_traces": (int(cal_tok_tgt * 0.20), int(probe_tok_tgt * 0.20), held_rep_tgt),
        "classic_prose_monographs": (int(cal_tok_tgt * 0.20), int(probe_tok_tgt * 0.20), int(held_raw_tgt * 0.25)),
        "technical_specs_manuals": (int(cal_tok_tgt * 0.15), int(probe_tok_tgt * 0.15), int(held_raw_tgt * 0.20)),
    }

    all_docs = raw_docs + native_docs
    cal_docs = [d for d in all_docs if d.split == "cal"]
    probe_docs = [d for d in all_docs if d.split == "probe"]
    held_raw_all = [d for d in all_docs if d.split == "held_raw"]
    held_replies_docs = [d for d in all_docs if d.split == "held_replies"]

    # Trim held_raw FIRST from the front per pillar (remember held_replies prompts were built from the BACK of the 1.65x buffer!)
    held_raw_by_pillar: dict[str, list[DocRecord]] = defaultdict(list)
    for d in held_raw_all:
        held_raw_by_pillar[d.pillar].append(d)
    for pn, (_, _, hr_tgt) in pillar_specs.items():
        if pn != "native_inkling2_traces":
            held_raw_by_pillar[pn] = trim_to_budget(held_raw_by_pillar[pn], hr_tgt)
    interleaved_held_raw = interleave_by_pillar(held_raw_by_pillar)

    # EXACT stride-1 32-token decontamination across ALL 6 split pairs!
    held_replies_docs, dropped_held_cross = decontaminate_exact_stride1(held_replies_docs, interleaved_held_raw, n=32)
    held_replies_final = trim_to_budget(held_replies_docs, held_rep_tgt)

    probe_docs, dropped_probe = decontaminate_exact_stride1(probe_docs, interleaved_held_raw + held_replies_final, n=32)
    probe_by_pillar: dict[str, list[DocRecord]] = defaultdict(list)
    for d in probe_docs:
        probe_by_pillar[d.pillar].append(d)
    for pn, (_, pr_tgt, _) in pillar_specs.items():
        probe_by_pillar[pn] = trim_to_budget(probe_by_pillar[pn], pr_tgt)
    interleaved_probe = interleave_by_pillar(probe_by_pillar)

    cal_docs, dropped_cal = decontaminate_exact_stride1(cal_docs, interleaved_probe + interleaved_held_raw + held_replies_final, n=32)
    cal_by_pillar: dict[str, list[DocRecord]] = defaultdict(list)
    for d in cal_docs:
        cal_by_pillar[d.pillar].append(d)
    for pn, (c_tgt, _, _) in pillar_specs.items():
        cal_by_pillar[pn] = trim_to_budget(cal_by_pillar[pn], c_tgt)
    interleaved_cal = interleave_by_pillar(cal_by_pillar)

    # Strict 100% per-pillar AND explicit total-budget gates on ALL 4 splits!
    failures: list[str] = []
    for pn, (c_tgt, pr_tgt, hr_tgt) in pillar_specs.items():
        gc = sum(len(d.token_ids) for d in cal_by_pillar[pn])
        gp = sum(len(d.token_ids) for d in probe_by_pillar[pn])
        if gc < c_tgt:
            failures.append(f"cal pillar '{pn}' underfilled: {gc:,} < {c_tgt:,}")
        if gp < pr_tgt:
            failures.append(f"probe pillar '{pn}' underfilled: {gp:,} < {pr_tgt:,}")
        if pn != "native_inkling2_traces":
            gh = sum(len(d.token_ids) for d in held_raw_by_pillar[pn])
            if gh < hr_tgt:
                failures.append(f"held_raw pillar '{pn}' underfilled: {gh:,} < {hr_tgt:,}")

    tot_cal = sum(len(d.token_ids) for d in interleaved_cal)
    tot_probe = sum(len(d.token_ids) for d in interleaved_probe)
    tot_held_raw = sum(len(d.token_ids) for d in interleaved_held_raw)
    tot_held_rep = sum(len(d.token_ids) for d in held_replies_final)
    if tot_cal < cal_tok_tgt:
        failures.append(f"Total cal underfilled: {tot_cal:,} < {cal_tok_tgt:,}")
    if tot_probe < probe_tok_tgt:
        failures.append(f"Total probe underfilled: {tot_probe:,} < {probe_tok_tgt:,}")
    if tot_held_raw < held_raw_tgt:
        failures.append(f"Total held_raw underfilled: {tot_held_raw:,} < {held_raw_tgt:,}")
    if tot_held_rep < held_rep_tgt:
        failures.append(f"Total held_replies underfilled: {tot_held_rep:,} < {held_rep_tgt:,}")

    if failures:
        print("FATAL: Strict 100% gates FAILED:", flush=True)
        for f in failures:
            print(f"  - {f}", flush=True)
        return 2

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = out_dir.parent / f".{out_dir.name}.staging.{os.getpid()}"
    staging_dir.mkdir(parents=True, exist_ok=False)
    try:
        file_hashes: dict[str, str] = {}
        for stem, docs in (
            ("public_long1_cal", interleaved_cal),
            ("public_probe", interleaved_probe),
            ("public_held1_raw", interleaved_held_raw),
            ("public_held1_replies", held_replies_final),
        ):
            file_hashes.update(write_split_artifacts(staging_dir, stem, docs, vocab_size=vocab_size, min_tokens=min_tok, max_tokens=max_tok))

        receipt = {
            "schema_version": "halo.public_parity_cal.v3.0",
            "source_policy": "curated_public_only_zero_caselaw_native_inkling2_traces",
            "tokenizer": tok_meta,
            "wall_seconds": round(time.time() - t0, 1),
            "decontamination": {
                "method": "exact_stride1_32token_rolling_hash_with_slice_verify_on_rendered_content_spans",
                "ngram_tokens": 32,
                "dropped_held_replies_vs_held_raw": dropped_held_cross,
                "dropped_probe_vs_held": dropped_probe,
                "dropped_cal_vs_probe_and_held": dropped_cal,
            },
            "splits": {
                "public_long1_cal": length_stats(interleaved_cal),
                "public_probe": length_stats(interleaved_probe),
                "public_held1_raw": length_stats(interleaved_held_raw),
                "public_held1_replies": length_stats(held_replies_final),
            },
            "by_pillar": {
                "cal": {pn: length_stats(cal_by_pillar[pn]) for pn in sorted(pillar_specs.keys())},
                "probe": {pn: length_stats(probe_by_pillar[pn]) for pn in sorted(pillar_specs.keys())},
                "held_raw": {pn: length_stats(held_raw_by_pillar[pn]) for pn in sorted(held_raw_by_pillar.keys())},
            },
            "files_sha256": file_hashes,
            "provenance": {
                **stage_mf["provenance"],
                "pillar3_native_inkling2_traces": {
                    "generator_model": "thinkingmachines/Inkling-2-Mini",
                    "ingested_trace_rows": ingested_rows,
                    "lengthy_docs": len(native_docs),
                },
            },
        }
        receipt_path = staging_dir / "DATASET_PROVENANCE_RECEIPT.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        sha_lines = [f"{dig}  {fn}" for fn, dig in sorted(file_hashes.items())]
        sha_lines.append(f"{sha256_file(receipt_path)}  DATASET_PROVENANCE_RECEIPT.json")
        (staging_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

        os.mkdir(out_dir, 0o755)
        try:
            for item in sorted(staging_dir.iterdir()):
                if item.name in ("DATASET_PROVENANCE_RECEIPT.json", "SHA256SUMS"):
                    continue
                os.rename(item, out_dir / item.name)
            os.rename(staging_dir / "DATASET_PROVENANCE_RECEIPT.json", out_dir / "DATASET_PROVENANCE_RECEIPT.json")
            os.rename(staging_dir / "SHA256SUMS", out_dir / "SHA256SUMS")
            staging_dir.rmdir()
        except Exception:
            shutil.rmtree(out_dir, ignore_errors=True)
            raise
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    print(f"\n=== PUBLIC_LONG1_V3 FINALIZED (100% GATES PASSED) -> {out_dir} ===", flush=True)
    for sp_name, st in receipt["splits"].items():
        print(f"  {sp_name:24s} docs={st['docs']:4d} tokens={st['tokens']:10,d} min={st.get('min_tok',0):6d} p50={st.get('p50_tok',0):6d} max={st.get('max_tok',0):6d}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("stage-a", "finalize"), required=True)
    ap.add_argument("--stage-a-dir", type=Path, required=True)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("INKLING_CACHE_DIR", str(Path.cwd() / "public_data" / "_cache_v2"))),
    )
    ap.add_argument("--native-traces-dir", type=Path, default=None, help="Output shard dir from shard_fast.py (required for finalize)")
    ap.add_argument("--output-dir", type=Path, default=None, help="Final output dir (required for finalize)")
    ap.add_argument("--tokenizer", default=os.environ.get("INKLING_TOKENIZER_DIR", "thinkingmachines/Inkling-2-Mini"))
    ap.add_argument("--tokenizer-revision", default="main")
    ap.add_argument("--secrets-file", type=Path, default=None)
    ap.add_argument("--cal-tokens", type=int, default=14_000_000)
    ap.add_argument("--probe-tokens", type=int, default=180_000)
    ap.add_argument("--held-raw-tokens", type=int, default=850_000)
    ap.add_argument("--held-replies-tokens", type=int, default=400_000)
    ap.add_argument("--min-doc-tokens", type=int, default=4096)
    ap.add_argument("--max-doc-tokens", type=int, default=32768)
    ap.add_argument("--cal-trace-prompts", type=int, default=380)
    ap.add_argument("--probe-trace-prompts", type=int, default=32)
    ap.add_argument("--held-trace-prompts", type=int, default=90)
    args = ap.parse_args()

    if args.mode == "stage-a":
        return run_stage_a(args)
    if args.native_traces_dir is None or args.output_dir is None:
        raise SystemExit("--mode finalize requires --native-traces-dir and --output-dir")
    return run_finalize(args)


if __name__ == "__main__":
    raise SystemExit(main())

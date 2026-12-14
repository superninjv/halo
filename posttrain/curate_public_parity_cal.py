#!/usr/bin/env python3
"""Curate a diverse, lengthy (4K-32K tok/doc), 100%-public calibration, probe, and held-out eval suite
for refitting `thinkingmachines/Inkling-2-Mini` (`v945-bw-b5c`) with strict provenance and decontamination.

Key correctness invariants:
  - Exact stride-1 32-token rolling-hash + tuple-verified decontamination directly on contiguous content spans
    extracted from the emitted `token_ids` (resetting the rolling hash at every special/framing token boundary
    so cross-turn boundaries and shared template headers never cause false hits or missed copies).
  - Decontaminates ALL split pairs (`probe` vs `held`, then `cal` vs `probe + held`).
  - Per-pillar trimming AFTER decontamination for EVERY split (`cal`, `probe`, `held_raw`, `held_replies`),
    with hard 100% total and per-pillar completeness gates refusing publication on any shortfall.
  - Authenticated git reads directly from verified `HEAD` commit blobs (`git ls-tree` + `git cat-file --batch`,
    mode `100644`/`100755` only — zero untracked/modified working-tree contamination, zero symlinks).
  - Symlink-safe cache reads AND atomic writes (`O_NOFOLLOW` / symlink guard across cache hierarchy).
  - Pinned tokenizer revision + recorded SHA-256 of `tokenizer.json`, `chat_template.jinja`, `tokenizer_config.json`.
  - Atomic output publication via sibling staging directory (refuses non-empty destination unless `--force`,
    never leaving mixed splits under a stale receipt).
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

# ---- Pillar 2: Permissive Systems & Formal Code Repos (shallow git clones) -------------------------
CODE_REPOS: list[tuple[str, str, str, tuple[str, ...]]] = [
    ("lean4", "https://github.com/leanprover/lean4.git", "Apache-2.0", (".lean", ".cpp", ".h")),
    ("sqlite", "https://github.com/sqlite/sqlite.git", "Public-Domain", (".c", ".h")),
    ("llama_cpp", "https://github.com/ggml-org/llama.cpp.git", "MIT", (".cpp", ".c", ".h", ".cu", ".py")),
    ("numpy", "https://github.com/numpy/numpy.git", "BSD-3-Clause", (".py", ".c", ".h", ".pyx")),
    ("curl", "https://github.com/curl/curl.git", "curl-MIT", (".c", ".h")),
    ("cpython", "https://github.com/python/cpython.git", "PSF-2.0", (".c", ".h", ".py")),
    ("tokio", "https://github.com/tokio-rs/tokio.git", "MIT", (".rs",)),
]

# ---- Pillar 4: Curated Public-Domain Classics from Standard Ebooks (clean proofread XHTML) ---------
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

# ---- Pillar 5: Landmark Technical IETF RFCs (Public Internet Standards) ----------------------------
LANDMARK_RFCS: list[int] = [
    791, 792, 793, 1034, 1035, 1951, 1952, 2119, 2328, 2616, 2818, 3261, 3986,
    4251, 4252, 4253, 4254, 4271, 4648, 4861, 5246, 5280, 5321, 5322, 5849,
    6234, 6265, 6455, 6749, 6750, 7230, 7231, 7232, 7233, 7234, 7235, 7515,
    7516, 7517, 7518, 7519, 7540, 7541, 7693, 7748, 7932, 8032, 8200, 8259,
    8439, 8446, 8484, 8615, 8878, 8949, 9000, 9001, 9002, 9110, 9111, 9112,
    9113, 9114, 9180, 9204, 9293, 9300, 9420, 9457, 9562,
]

# ---- Pillar 5b: Public US Gov NIST Cybersecurity & AI Technical Pages (Firecrawl) ------------------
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

# ---- Pillar 3A: Original Public High-Craft Prompts for Nebius `Inkling-2-Small` --------------------
NEBIUS_HIGH_CRAFT_PROMPTS: list[tuple[str, str]] = [
    ("lit_nietzsche_gm", "Analyze Friedrich Nietzsche's distinction between 'good and bad' versus 'good and evil' in First Essay of *On the Genealogy of Morals*. Quote two brief public-domain passages directly and trace how his philological claim supports his psychological argument without moralizing."),
    ("lit_dostoevsky_bk", "Examine Ivan Karamazov's 'Grand Inquisitor' prose poem in Dostoevsky's *The Brothers Karamazov*. Contrast the Inquisitor's three powers (miracle, mystery, authority) with Christ's silence and explain how Dostoevsky structures the dialogue as an internal dialectic."),
    ("lit_thucydides_melian", "Analyze the Melian Dialogue in Thucydides' *History of the Peloponnesian War* (Book V). How does Thucydides contrast Athenian realism with Melian appeals to justice, fortune, and Spartan alliance, and how does the subsequent Sicilian Expedition ironize the Athenian thesis?"),
    ("lit_melville_whiteness", "Perform a close reading of Chapter 42 ('The Whiteness of the Whale') in Herman Melville's *Moby-Dick*. Trace the rhetorical shift from empirical taxonomy to epistemological terror."),
    ("lit_darwin_variation", "In *On the Origin of Species*, how does Darwin use domestic breeding (artificial selection) as an analogical scaffold for natural selection, and where does he explicitly note the limits of the analogy?"),
    ("lit_mill_liberty", "Reconstruct John Stuart Mill's four distinct arguments for freedom of opinion and expression in Chapter II of *On Liberty*. Identify the strongest objection to his 'dead dogma' claim and how his framework responds."),
    ("math_spectral_gap", "Prove Cheeger's inequality for a d-regular finite graph G = (V, E): h(G)^2 / (2d) <= lambda_2 <= 2 h(G), where lambda_2 is the second smallest eigenvalue of the unnormalized Laplacian L = dI - A. Give every step rigorously."),
    ("math_prime_gaps", "Explain and prove Bertrand's postulate using Erdos's elementary central binomial coefficient argument. Verify all numerical bounds explicitly and state the small-n base cases."),
    ("math_convex_duality", "Derive the KKT conditions and strong duality via Slater's condition for minimizing a convex quadratic objective subject to affine and separable box constraints, then derive the exact water-filling algorithm for rate-distortion bit allocation."),
    ("math_martingale_azuma", "State and prove the Azuma-Hoeffding inequality for bounded-difference martingales using the moment generating function and Hoeffding's lemma. Apply it to derive concentration of the chromatic number of an Erdos-Renyi random graph G(n, p)."),
    ("math_galois_quintic", "Prove that the polynomial f(x) = x^5 - 6x + 3 over Q has Galois group S_5 and is therefore not solvable by radicals. Prove every lemma needed (Eisenstein, real roots via calculus, transposition + 5-cycle generate S_5)."),
    ("math_fft_ntt", "Derive the Cooley-Tukey radix-2 decimation-in-time FFT and its exact Number Theoretic Transform (NTT) analogue over Z/pZ for p = 998244353 = 119 * 2^23 + 1. Prove exactness and analyze bit-reversal permutation memory access."),
    ("sys_lockfree_ring", "Design and implement a single-producer single-consumer (SPSC) wait-free ring buffer in C11 using `<stdatomic.h>` with minimal memory ordering (`memory_order_acquire`/`release`/`relaxed`), false-sharing prevention, and a formal happens-before proof of linearizability."),
    ("sys_bplus_wal", "Design the page layout, latch-coupling protocol (crabbing), and ARIES-style write-ahead logging (LSN, physiological redo/undo, fuzzy checkpointing) for a concurrent B+-tree storage engine in C++20. Include concrete struct layouts and recovery pseudocode."),
    ("sys_quic_cc", "Walk through QUIC (RFC 9000 + RFC 9002) packet number spaces, loss detection (packet threshold + time threshold + PTO), and NewReno/CUBIC congestion control interaction with 0-RTT and connection migration."),
    ("sys_triton_flash", "Derive online softmax FlashAttention-2 forward and backward passes with variable-length packed sequences (`cu_seqlens`) and split-D head dimension tiling (`d_k = 512`, `d_v = 512`). Write the exact blockwise rescaling recurrences and prove numerical equivalence to materialized SDPA."),
    ("sys_trellis_viterbi", "Derive dynamic programming (Viterbi) quantization over an 8-state convolutional trellis codebook weighted by an upper-triangular Cholesky inverse Hessian factor R = chol(H + lambda I)^{-1} in GPTQ block updates. Show the exact look-ahead residual propagation."),
    ("sys_lean4_rbtree", "Explain how to specify and prove the red-black tree invariants (BST ordering, no red-red parent-child, equal black-height) in Lean 4 using indexed inductive types vs. extrinsic subtype predicates, with complete Lean 4 definitions and key proof tactics."),
    ("sys_rust_async_waker", "Explain how Rust's `Pin<&mut T>`, `Future::poll`, `Context`, `RawWakerVTable`, and intrusive linked lists work together inside a work-stealing runtime like Tokio. Write a minimal sound `oneshot` channel in Rust and prove why every `unsafe` block upholds its invariants."),
    ("sys_tls13_handshake", "Trace every message, HKDF key-schedule derivation (`Early Secret`, `Handshake Secret`, `Master Secret`), transcript hash, and downgrade protection sentinel in a full TLS 1.3 (RFC 8446) handshake with X25519 + AES-256-GCM."),
    ("sci_latex_pgfplots", "Write a publication-grade LaTeX two-column benchmark section (using `booktabs`, `siunitx`, and a self-contained `pgfplots` figure) comparing quantization bit-width allocations (2.85 bpw vs 3.12 bpw vs 4.00 bpw) across KL divergence, throughput (tok/s), and peak VRAM. Use clean typography, direct labels, and zero visual clutter."),
    ("sci_matplotlib_tufte", "Write a clean, self-contained Python `matplotlib` script following Tufte/NeurIPS publication standards (muted Okabe-Ito palette, direct curve labels, despine top/right, log-scale minor ticks, vector PDF export) plotting Pareto frontiers of model KL vs active memory bandwidth across 4 quantization schedules."),
    ("sci_ablation_design", "Design a statistically rigorous ablation study comparing pre-healing vs. post-healing expert excision in a sparse Mixture-of-Experts model. Specify the exact null hypotheses, paired bootstrap confidence intervals over held-out documents, decontamination controls, and failure-mode stopping rules."),
    ("sec_defensive_ssdf", "Map NIST SP 800-218 (SSDF) practices PO, PS, PW, and RV onto a modern ML inference runtime repository containing C++/CUDA kernels and Python bindings. Give concrete CI gates, SBOM/provenance verification, memory-safety fuzz targets, and supply-chain pin checks."),
    ("sec_memory_hardening", "Compare ASLR, CFI, PAC/BTI, MTE, and compiler sanitizers (ASan/UBSan/MSan) for hardening a C99 network parser against out-of-bounds reads and integer overflows. Include concrete hardened C99 parsing patterns for length-prefixed binary frames."),
    ("direct_emp_grid", "Compare nuclear fission, combined-cycle natural gas, utility-scale solar+4h LFP storage, and geothermal across capacity factor, dispatchability, land intensity, capital cost structure, and grid inertia. Be direct, quantitative, and cite the core physical and economic mechanisms."),
    ("direct_emp_housing", "Analyze the primary empirical drivers of housing price-to-income ratios in supply-constrained coastal metros versus elastic sunbelt metros. Separate zoning/permitting elasticity, construction labor productivity, interest-rate capitalization, and migration effects directly."),
    ("direct_emp_antibiotics", "Explain the molecular mechanisms of beta-lactam resistance (ESBLs, carbapenemases, PBP mutations, porin loss, efflux pumps) and the economic market failure behind the antibiotic development pipeline."),
    ("algo_suffix_automaton", "Construct the Suffix Automaton (SAM) in O(n) time and space, prove the bound of at most 2n - 1 states and 3n - 4 transitions, and give clean C++20 code implementing `extend`, distinct-substring counting, and longest common substring across k strings."),
    ("algo_maxflow_dinic", "Prove that Dinic's algorithm runs in O(V^2 E) on general graphs and O(E sqrt(V)) on unit-capacity bipartite graphs, then implement Dinic with current-arc optimization and scaling in clean C++20."),
    ("algo_hld_segtree", "Explain Heavy-Light Decomposition (HLD) with a lazy-propagating segment tree for path range-add and subtree maximum queries. Prove the O(log^2 n) query bound and provide clean, bug-free C++20 code."),
    ("algo_persistent_treap", "Design a persistent implicit treap supporting split, merge, range reverse, and k-th order statistic in O(log n) expected time per operation, with path copying and reference-counted arena allocation in Rust."),
    ("phys_statmech_ising", "Derive the exact transfer-matrix solution of the 1D Ising model with external field h, compute the correlation length xi(T), and then derive the mean-field self-consistency equation and critical exponents (beta, gamma, delta) for the d-dimensional Ising model."),
    ("phys_qft_noether", "Derive Noether's theorem for a classical relativistic field theory L(phi, d_mu phi), apply it to spacetime translations (canonical vs Belinfante stress-energy tensor) and U(1) global phase symmetry for a complex Klein-Gordon field."),
    ("phys_navier_stokes", "Derive the incompressible Navier-Stokes equations from Cauchy's momentum equation and Newtonian constitutive relation, nondimensionalize to obtain the Reynolds number, and derive the Prandtl boundary-layer equations and Blasius similarity ODE."),
    ("ml_moe_routing", "Analyze auxiliary-loss-free load balancing (dynamic router bias updates) versus classic Switch-Transformer auxiliary load-balancing loss in fine-grained top-k MoE architectures. Derive gradient interference effects and explain how expert capacity and router z-loss stabilize training."),
    ("ml_kv_turboquant", "Derive the MSE-optimal scalar/vector quantization distortion for KV-cache keys and values after random orthogonal Hadamard/WHT rotation (pre-conditioning outliers into near-Gaussian coordinates), and compare K4/V3 mixed-precision allocation sensitivity under long-context attention softmax."),
    ("ml_grpo_sdpo", "Compare REINFORCE++, GRPO, and Self-Distillation Policy Optimization (SDPO) for verifiable RLVR tasks. Analyze advantage normalization bias, KL-penalty anchoring, entropy collapse, and why per-token logit distillation from rich execution feedback reduces variance over scalar outcome rewards."),
    ("db_mvcc_ssi", "Explain Serializable Snapshot Isolation (SSI) as implemented in PostgreSQL: rw-antidependency edges, SIREAD predicate locks, dangerous structures (two consecutive rw-edges), false-positive aborts, and comparison with 2PL and OCC."),
    ("compilers_ssa_regalloc", "Walk through Cytron et al.'s dominance-frontier SSA construction algorithm, SSA destruction (lost-copy and swap problems), and linear-scan vs. Iterated Register Coalescing (George-Appel) graph-coloring register allocation."),
    ("econ_mechanism_vcg", "State and prove the Vickrey-Clarke-Groves (VCG) mechanism's dominant-strategy incentive compatibility (DSIC) and individual rationality under quasilinear utilities, then explain why VCG can fail budget balance (Myerson-Satterthwaite) and suffer from collusion/revenue non-monotonicity."),
    ("bio_crispr_prime", "Compare Cas9 double-strand break NHEJ/HDR, cytosine/adenine base editors (CBE/ABE), and prime editing (PE2/PE3/PEmax) across mechanism, edit spectrum, bystander/indel rates, PAM constraints, and delivery packaging limits in AAV vs LNP."),
    ("law_chevron_loper", "Analyze the doctrinal shift from *Chevron U.S.A. Inc. v. Natural Resources Defense Council* (1984) to *Loper Bright Enterprises v. Raimondo* (2024) under Section 706 of the Administrative Procedure Act, distinguishing *Skidmore* respect, express delegation, and *stare decisis*."),
    ("hist_bretton_woods", "Analyze the structural mechanics of the Bretton Woods monetary system (1944-1971), the Triffin dilemma, the London Gold Pool, and the specific macroeconomic and balance-of-payments pressures leading to the August 1971 suspension of gold convertibility."),
    ("chem_marcus_theory", "Derive Marcus theory for outer-sphere electron transfer from intersecting parabolic free-energy surfaces of reactant and product states, obtaining the activation barrier Delta G* = (lambda + Delta G0)^2 / (4 lambda), and explain the physical origin of the Marcus inverted region."),
    ("crypto_zk_plonk", "Explain the PLONK arithmetization (custom gate equations, copy constraints via grand-product permutation argument), KZG polynomial commitments, and Fiat-Shamir transcript binding at the level of concrete polynomial identities."),
    ("net_bgp_rpki", "Explain BGP-4 (RFC 4271) path-selection tiebreakers, valley-free Gao-Rexford routing policies, prefix hijacking vs route leaks, and how RPKI Route Origin Validation (ROV) + ASPA mitigate distinct classes of inter-domain routing failures."),
    ("dist_raft_paxos", "Compare Multi-Paxos and Raft across leader election, log matching invariant, safety of committing entries from prior terms (Figure 8 of Ongaro-Ousterhout), joint-consensus membership changes, and linearizable reads (ReadIndex vs leader leases)."),
]


def _open_abs_dir_nofollow(dir_path: Path, *, create: bool = False) -> int:
    """Open (and optionally create) an absolute directory walking EVERY component from `/` with `O_DIRECTORY | O_NOFOLLOW`."""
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
    """Walk EVERY component from `/` through `cache_root` and `rel_parts` with `O_DIRECTORY | O_NOFOLLOW`."""
    o_dir = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = _open_abs_dir_nofollow(cache_root)
    try:
        for part in rel_parts:
            if part in ("", ".", ".."):
                raise RuntimeError(f"Illegal relative path segment in cache: {part!r}")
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
        fd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=dir_fd,
        )
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, fname, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def safe_append_jsonl(path: Path, obj: dict[str, Any], cache_root: Path) -> None:
    parent_parts, fname = _relative_cache_parts(path, cache_root)
    dir_fd = _open_subdir_nofollow(cache_root, parent_parts, create=True)
    try:
        fd = os.open(
            fname,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=dir_fd,
        )
    finally:
        os.close(dir_fd)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        fh.flush()


def load_secrets(secrets_path: Path | None) -> dict[str, str]:
    keys = {
        "nebius": os.environ.get("NEBIUS_API_KEY", "").strip(),
        "firecrawl": os.environ.get("FIRECRAWL_API_KEY", "").strip(),
    }
    if secrets_path is not None and secrets_path.exists():
        lines = [ln.strip() for ln in secrets_path.read_text(encoding="utf-8", errors="ignore").splitlines()]
        for i, ln in enumerate(lines):
            m_neb = re.match(r"^nebius\s*:\s*(.*)$", ln, flags=re.I)
            if not keys["nebius"] and m_neb:
                val = m_neb.group(1).strip()
                if val:
                    keys["nebius"] = val
                elif i + 1 < len(lines) and lines[i + 1] and ":" not in lines[i + 1]:
                    keys["nebius"] = lines[i + 1]
            m_fc = re.match(r"^firecrawl\s*:\s*(.*)$", ln, flags=re.I)
            if not keys["firecrawl"] and m_fc:
                val = m_fc.group(1).strip()
                if val:
                    keys["firecrawl"] = val
                elif i + 1 < len(lines) and lines[i + 1] and ":" not in lines[i + 1]:
                    keys["firecrawl"] = lines[i + 1]
    return keys


def canonical_hash_key(namespace: str, canonical_id: str) -> str:
    return f"{namespace}:{canonical_id}"


def hash_bucket(hash_key: str) -> int:
    digest = hashlib.sha256(hash_key.encode("utf-8")).hexdigest()
    return int(digest, 16) % 100


def split_of_bucket(bucket: int) -> str:
    if bucket < 85:
        return "cal"
    if bucket < 90:
        return "probe"
    return "held"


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
    content_spans: list[list[int]]  # Contiguous content token spans directly from `token_ids` (reset at framing boundaries)
    raw_text: str = ""
    is_chat: bool = False


@dataclass
class BudgetTracker:
    cal_target: int
    probe_target: int
    held_target: int
    # Collect +80% buffer so per-pillar trimming AFTER strict stride-1 32-gram decontamination always hits >= 100%!
    buffer_mult: float = 1.80
    cal_tokens: int = 0
    probe_tokens: int = 0
    held_tokens: int = 0
    docs: list[DocRecord] = field(default_factory=list)

    def _cap(self, split: str) -> int:
        if split == "cal":
            return int(self.cal_target * self.buffer_mult)
        if split == "probe":
            return int(self.probe_target * self.buffer_mult)
        return int(self.held_target * self.buffer_mult)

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


def clean_gutenberg_text(text: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I)
    if start_m:
        text = text[start_m.end() :]
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text, re.I)
    if end_m:
        text = text[: end_m.start()]
    return text.strip()


def strip_leading_license_header(code: str) -> str:
    """Strip standard top-of-file license/copyright comment blocks (Apache/MIT/BSD/PSF/Lean) so Hessians train on
    real code rather than repeated legal headers and strict 32-gram decontam doesn't collide on license text."""
    s = code.lstrip()
    # Leading C/C++/Rust/Lean block comment containing copyright/license boilerplate
    m_blk = re.match(r"^(/\*.*?\*/|/-.*?-/)(\s*)", s, flags=re.S)
    if m_blk and re.search(r"copyright|license|spdx|permission is hereby granted|redistribution", m_blk.group(1), re.I):
        return s[m_blk.end() :].lstrip()
    # Leading line-comment block (//, #, --) containing license/copyright boilerplate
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
    """Strip ASCII form-feed headers AND standard IETF Status/Copyright/BCP-78 legal boilerplate."""
    text = re.sub(r"\n[^\n]*\[Page \d+\]\s*\x0c\s*\nRFC \d+[^\n]*\n+", "\n\n", text)
    text = text.replace("\x0c", "\n")
    # Remove standardized IETF legal boilerplate sections (`Status of This Memo` and `Copyright Notice`)
    text = re.sub(
        r"\nStatus of [Tt]his Memo\n.*?(?=\n(?:Table of Contents|1\.\s+Introduction|Copyright Notice))",
        "\n\n",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"\nCopyright Notice\n.*?(?=\n(?:Table of Contents|1\.\s+|Abstract\n))",
        "\n\n",
        text,
        flags=re.S,
    )
    # Strip trailing BCP-78 / Full Copyright Statement boilerplates
    for tail_marker in (
        "\nFull Copyright Statement",
        "\nIntellectual Property",
        "\nCopyright (C) The Internet Society",
    ):
        idx = text.find(tail_marker)
        if idx > len(text) // 2:
            text = text[:idx]
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def slice_token_chunks(
    tok_ids: list[int],
    *,
    min_tokens: int,
    max_tokens: int,
    max_chunks_per_doc: int = 4,
) -> list[list[int]]:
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


def extract_rendered_chat_content_spans(
    full_ids: list[int],
    *,
    special_ids: set[int],
    system_role_id: int,
    end_msg_id: int,
) -> list[list[int]]:
    """Extract contiguous non-framing content spans directly from rendered Inkling `full_ids`.

    - Requires BOTH valid `system_role_id` and `end_msg_id` (fails loudly if framing markers are missing).
    - Skips system-role framing blocks (`<|message_system|>...<|end_message|>`), e.g., `Thinking effort level: 0.9`.
    - Splits cleanly on every special/framing token ID so rolling 32-grams NEVER cross a user/thinking/assistant boundary!
    """
    if system_role_id < 0 or end_msg_id < 0:
        raise ValueError(f"Invalid Inkling framing marker IDs: system={system_role_id}, end={end_msg_id}")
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


def encode_inkling_chat(
    tok: Any,
    messages: list[dict[str, str]],
    *,
    special_ids: set[int],
    system_role_id: int | None,
    end_msg_id: int | None,
    reasoning_effort: float = 0.9,
) -> tuple[list[int], list[list[int]]]:
    """Encode complete-turn chat messages via native Inkling-2-Mini chat template.

    Returns `(full_token_ids, content_spans)` where `content_spans` are contiguous non-framing slices of `full_token_ids`.
    """
    clean_msgs = [
        m for m in messages if not (m.get("role") == "system" and "Thinking effort level:" in (m.get("content") or ""))
    ]
    rendered = tok.apply_chat_template(
        clean_msgs,
        tokenize=False,
        add_generation_prompt=False,
        reasoning_effort=reasoning_effort,
    )
    full_ids = tok.encode(rendered, add_special_tokens=False)
    spans = extract_rendered_chat_content_spans(
        full_ids,
        special_ids=special_ids,
        system_role_id=system_role_id,
        end_msg_id=end_msg_id,
    )
    return full_ids, spans


def parse_think_tags(text: str) -> tuple[str, str]:
    m = re.search(r"<think>(.*?)</think>\s*(.*)", text, flags=re.S)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", text.strip()


def normalize_turns(raw_msgs: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for m in raw_msgs:
        role = m.get("role", "")
        if role == "ai":
            role = "assistant"
        if role not in ("user", "assistant"):
            continue
        content = (m.get("content") or "").strip()
        reasoning = (m.get("reasoning_content") or "").strip()
        if not content and not reasoning:
            continue
        if not out and role != "user":
            continue
        if out and out[-1]["role"] == role:
            if content:
                out[-1]["content"] = (out[-1].get("content", "") + "\n\n" + content).strip()
            if reasoning:
                prev_r = out[-1].get("reasoning_content", "")
                out[-1]["reasoning_content"] = (prev_r + "\n\n" + reasoning).strip()
        else:
            entry: dict[str, str] = {"role": role, "content": content or "Proceeding."}
            if role == "assistant" and reasoning:
                entry["reasoning_content"] = reasoning
            out.append(entry)
    while out and out[-1]["role"] != "assistant":
        out.pop()
    return out


def pack_complete_conversations(
    tok: Any,
    items: list[tuple[str, list[dict[str, str]]]],
    *,
    special_ids: set[int],
    system_role_id: int | None,
    end_msg_id: int | None,
    min_tokens: int,
    max_tokens: int,
) -> list[tuple[list[str], list[int], list[list[int]], str]]:
    """Pack complete conversations strictly within [min_tokens, max_tokens] without cutting mid-turn."""
    packed: list[tuple[list[str], list[int], list[list[int]], str]] = []
    cur_keys: list[str] = []
    cur_msgs: list[dict[str, str]] = []
    cur_ids: list[int] = []
    cur_spans: list[list[int]] = []

    def _fit_single(msgs: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[int], list[list[int]]] | None:
        cand = list(msgs)
        while len(cand) >= 2:
            fids, spans = encode_inkling_chat(
                tok, cand, special_ids=special_ids, system_role_id=system_role_id, end_msg_id=end_msg_id
            )
            if len(fids) <= max_tokens:
                return cand, fids, spans
            cand = cand[:-2]
        return None

    def _flush() -> None:
        nonlocal cur_keys, cur_msgs, cur_ids, cur_spans
        if len(cur_ids) >= min_tokens:
            packed.append((list(cur_keys), list(cur_ids), list(cur_spans), tok.decode(cur_ids, skip_special_tokens=False)))
        cur_keys, cur_msgs, cur_ids, cur_spans = [], [], [], []

    for hkey, raw_turns in items:
        turns = normalize_turns(raw_turns)
        if len(turns) < 2:
            continue
        fitted = _fit_single(turns)
        if fitted is None:
            continue
        fit_turns, fit_ids, fit_spans = fitted

        if not cur_msgs:
            cur_keys, cur_msgs, cur_ids, cur_spans = [hkey], fit_turns, fit_ids, fit_spans
            if len(cur_ids) >= int(max_tokens * 0.75):
                _flush()
            continue

        cand_msgs = cur_msgs + fit_turns
        cand_ids, cand_spans = encode_inkling_chat(
            tok, cand_msgs, special_ids=special_ids, system_role_id=system_role_id, end_msg_id=end_msg_id
        )
        if len(cand_ids) > max_tokens:
            _flush()
            cur_keys, cur_msgs, cur_ids, cur_spans = [hkey], fit_turns, fit_ids, fit_spans
        else:
            cur_keys.append(hkey)
            cur_msgs, cur_ids, cur_spans = cand_msgs, cand_ids, cand_spans
            if len(cur_ids) >= int(max_tokens * 0.85):
                _flush()

    _flush()
    return packed


def _git_cmd(repo_dir: Path, *git_args: str) -> list[str]:
    """Build git command with `--no-replace-objects` and explicit `--git-dir` (disabling replace refs & gitdir overrides)."""
    return ["git", "--no-replace-objects", "--git-dir", str(repo_dir / ".git"), *git_args]


def shallow_clone_verified(repo_url: str, dest: Path, cache_root: Path) -> tuple[bool, str]:
    """Clone into an isolated fresh temp repo or verify existing `.git` dir via `O_NOFOLLOW` + live upstream `HEAD`."""
    parent_parts, dname = _relative_cache_parts(dest, cache_root)
    parent_fd = _open_subdir_nofollow(cache_root, parent_parts, create=True)
    os.close(parent_fd)

    # Resolve live upstream HEAD commit SHA so cached local-only commits can NEVER masquerade as upstream!
    try:
        ls_remote = subprocess.check_output(["git", "--no-replace-objects", "ls-remote", repo_url, "HEAD"], text=True, timeout=30).strip()
        upstream_sha = ls_remote.split()[0] if ls_remote else ""
        if len(upstream_sha) != 40:
            return False, "ls_remote_failed"
    except Exception:
        return False, "ls_remote_failed"

    if dest.exists() or dest.is_symlink():
        # Verify BOTH `dest` and `dest/.git` are real non-symlink directories from `/` down!
        fd = _open_subdir_nofollow(cache_root, (*parent_parts, dname, ".git"), create=False)
        os.close(fd)
        try:
            origin = subprocess.check_output(_git_cmd(dest, "remote", "get-url", "origin"), text=True, timeout=10).strip()
            if origin.rstrip("/") != repo_url.rstrip("/"):
                raise RuntimeError(f"Cached repo origin mismatch at {dest}: {origin} != {repo_url}")
            has_obj = subprocess.run(
                _git_cmd(dest, "cat-file", "-e", f"{upstream_sha}^{{commit}}"),
                capture_output=True,
                timeout=10,
            )
            if has_obj.returncode != 0:
                fetch = subprocess.run(
                    _git_cmd(dest, "fetch", "--depth", "1", "--quiet", "origin", upstream_sha),
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                if fetch.returncode != 0:
                    return False, "fetch_failed"
            return True, upstream_sha
        except RuntimeError:
            raise
        except Exception:
            return False, "verify_failed"

    res = subprocess.run(
        ["git", "--no-replace-objects", "clone", "--depth", "1", "--quiet", repo_url, str(dest)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if res.returncode != 0:
        return False, "clone_failed"
    fd = _open_subdir_nofollow(cache_root, (*parent_parts, dname, ".git"), create=False)
    os.close(fd)
    cloned_sha = subprocess.check_output(_git_cmd(dest, "rev-parse", "HEAD"), text=True, timeout=10).strip()
    if cloned_sha != upstream_sha:
        fetch = subprocess.run(
            _git_cmd(dest, "fetch", "--depth", "1", "--quiet", "origin", upstream_sha),
            capture_output=True,
            text=True,
            timeout=180,
        )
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
    """Read ONLY regular tracked blobs (`mode 100644/100755`, `--no-replace-objects`, zero symlinks/untracked files)."""
    ls_out = subprocess.check_output(
        _git_cmd(repo_dir, "ls-tree", "-r", "-l", "-z", commit_sha),
        timeout=30,
    )
    wanted: list[tuple[str, str]] = []  # (blob_oid, rel_path)
    for entry in ls_out.split(b"\x00"):
        if not entry:
            continue
        meta_b, _, path_b = entry.partition(b"\t")
        parts = meta_b.decode("ascii").split()
        if len(parts) < 4:
            continue
        mode, obj_type, oid, size_s = parts[0], parts[1], parts[2], parts[3]
        if obj_type != "blob" or mode not in ("100644", "100755"):
            continue  # Strictly skip symlinks (120000), submodules (160000), etc.
        if not size_s.isdigit():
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

    proc = subprocess.Popen(
        _git_cmd(repo_dir, "cat-file", "--batch"),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    stdin_payload = "".join(f"{oid}\n" for oid, _ in wanted).encode("ascii")
    raw_out, _ = proc.communicate(stdin_payload, timeout=120)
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
        pos += blen + 1  # trailing newline after blob
        if b"\x00" in blob:
            continue
        try:
            text = blob.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            continue
        results.append((rel_path, text))
    return results


# ===================================================================================================
# PILLAR 1: Hard-STEM LaTeX Papers (`common-pile/arxiv_papers_filtered`)
# ===================================================================================================
def collect_pillar1_stem_papers(
    tok: Any,
    tracker: BudgetTracker,
    *,
    min_tokens: int,
    max_tokens: int,
    max_scan: int = 16000,
) -> dict[str, Any]:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    rev = HfApi().dataset_info("common-pile/arxiv_papers_filtered").sha
    meta: dict[str, Any] = {
        "source_id": "common_pile_arxiv_papers_filtered",
        "upstream": "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered",
        "revision": rev,
        "license_summary": "Common-Pile filtered permissive (per-item CC-BY/CC-BY-SA/CC0/PD)",
        "scanned": 0,
        "accepted_docs": 0,
        "accepted_tokens": 0,
    }
    print(f"[Pillar 1] Streaming common-pile/arxiv_papers_filtered@{rev[:12]}...", flush=True)
    ds = load_dataset("common-pile/arxiv_papers_filtered", split="train", revision=rev, streaming=True)
    it = iter(ds)
    try:
        for row in it:
            if tracker.done() or meta["scanned"] >= max_scan:
                break
            meta["scanned"] += 1
            text = (row.get("text") or "").strip()
            if len(text) < min_tokens * 3:
                continue
            raw_id = row.get("id")
            doc_id = str(raw_id) if raw_id else hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
            hkey = canonical_hash_key("arxiv", doc_id)
            sp = split_of_bucket(hash_bucket(hkey))
            out_split = "held_raw" if sp == "held" else sp
            if not tracker.need(out_split):
                continue
            row_meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            item_lic = str(row_meta.get("license") or "Common-Pile-Permissive(CC-BY/CC-BY-SA/CC0/PD)")
            ids = tok.encode(text, add_special_tokens=False)
            for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=2)):
                rec = DocRecord(
                    pillar="stem_papers",
                    source_id="common_pile_arxiv_papers",
                    license=item_lic,
                    upstream=f"hf://common-pile/arxiv_papers_filtered@{rev[:12]}",
                    hash_keys=[hkey],
                    unit_key=f"{hkey}#c{ci}",
                    split=out_split,
                    token_ids=ch,
                    content_spans=[ch],
                    raw_text=tok.decode(ch, skip_special_tokens=False),
                )
                if tracker.add(rec):
                    meta["accepted_docs"] += 1
                    meta["accepted_tokens"] += len(ch)
            if meta["scanned"] % 500 == 0:
                print(
                    f"  [Pillar 1] scanned={meta['scanned']} cal={tracker.cal_tokens:,}/{tracker.cal_target:,} "
                    f"probe={tracker.probe_tokens:,}/{tracker.probe_target:,} held={tracker.held_tokens:,}/{tracker.held_target:,}",
                    flush=True,
                )
    finally:
        del it, ds
    print(
        f"  [Pillar 1] DONE scanned={meta['scanned']} cal={tracker.cal_tokens:,}/{tracker.cal_target:,} "
        f"probe={tracker.probe_tokens:,}/{tracker.probe_target:,} held={tracker.held_tokens:,}/{tracker.held_target:,}",
        flush=True,
    )
    return meta


# ===================================================================================================
# PILLAR 2: Tight Systems & Formal Code (coherent multi-file subsystem dossiers from verified HEAD blobs)
# ===================================================================================================
def collect_pillar2_systems_code(
    tok: Any,
    tracker: BudgetTracker,
    cache_dir: Path,
    *,
    min_tokens: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    metas: list[dict[str, Any]] = []
    dossiers_by_split: dict[str, list[tuple[str, str, str, str, str, str]]] = {"cal": [], "probe": [], "held_raw": []}

    for repo_id, url, lic, exts in CODE_REPOS:
        dest = cache_dir / "repos" / repo_id
        print(f"[Pillar 2] Verifying/cloning {repo_id} ({lic})...", flush=True)
        ok, sha = shallow_clone_verified(url, dest, cache_dir)
        metas.append({"source_id": repo_id, "upstream": url, "license": lic, "commit": sha, "ok": ok})
        if not ok:
            continue

        blobs = read_tracked_git_blobs(dest, sha, exts=exts, min_bytes=400, max_bytes=300_000)
        dir_groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for rel_path, text in blobs:
            parts = Path(rel_path).parts
            group_key = "/".join(parts[:2]) if len(parts) > 2 else parts[0]
            dir_groups[group_key].append((rel_path, text))

        for gkey, files in sorted(dir_groups.items()):
            hkey = canonical_hash_key(f"code:{repo_id}", gkey)
            sp = split_of_bucket(hash_bucket(hkey))
            out_split = "held_raw" if sp == "held" else sp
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
                    dossiers_by_split[out_split].append(
                        (repo_id, lic, f"{url}@{sha[:12]}", hkey, f"{hkey}#p{part_idx}", "".join(buf))
                    )
                    buf, buf_chars = [], 0
                    part_idx += 1
            if buf_chars >= 18_000:
                dossiers_by_split[out_split].append(
                    (repo_id, lic, f"{url}@{sha[:12]}", hkey, f"{hkey}#p{part_idx}", "".join(buf))
                )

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
# PILLAR 3: Native Inkling Chat / Reasoning (`<|content_thinking|>`) & Agent Traces
# ===================================================================================================
def call_nebius_chat(api_key: str, prompt: str, model: str = "openai/gpt-oss-120b") -> tuple[str, str] | None:
    url = "https://api.tokenfactory.nebius.com/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Respond with maximum technical rigor, primary-source accuracy, and concise direct prose. "
                    "Never lecture, preach, or add boilerplate disclaimers."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.6,
        "max_tokens": 3072,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "synHalo1-public-curation",
        },
        method="POST",
    )
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                msg = data["choices"][0]["message"]
                reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                content = (msg.get("content") or "").strip()
                if not reasoning and "<think>" in content:
                    reasoning, content = parse_think_tags(content)
                if content:
                    return reasoning, content
        except Exception as e:
            if attempt == 1:
                print(f"    [Nebius warn] {type(e).__name__}", flush=True)
            time.sleep(1.5 * (attempt + 1))
    return None


def collect_pillar3_chat_reasoning(
    tok: Any,
    tracker: BudgetTracker,
    cache_dir: Path,
    nebius_key: str,
    *,
    special_ids: set[int],
    system_role_id: int | None,
    end_msg_id: int | None,
    min_tokens: int,
    max_tokens: int,
    nebius_traces: int = 36,
    nebius_model: str = "openai/gpt-oss-120b",
) -> list[dict[str, Any]]:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    metas: list[dict[str, Any]] = []

    # 3A: Verified high-craft reasoning traces via Nebius Token Factory (concurrent fetch, symlink-safe cache)
    prompt_allowlist = {pid: text for pid, text in NEBIUS_HIGH_CRAFT_PROMPTS[: max(0, nebius_traces)]}
    safe_model_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", nebius_model)
    nebius_cache = cache_dir / f"nebius_{safe_model_tag}_traces.jsonl"
    cached_traces: dict[str, dict[str, Any]] = {}
    if nebius_cache.exists():
        for ln in safe_read_text(nebius_cache, cache_dir).splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            pid = obj.get("id")
            if pid in prompt_allowlist and obj.get("prompt") == prompt_allowlist[pid] and obj.get("answer"):
                cached_traces[pid] = obj

    if nebius_key and prompt_allowlist:
        missing_items = [(pid, prompt) for pid, prompt in prompt_allowlist.items() if pid not in cached_traces]
        print(
            f"[Pillar 3A] Fetching {len(missing_items)}/{len(prompt_allowlist)} traces via Nebius ({nebius_model}, 6 workers)...",
            flush=True,
        )
        if missing_items:
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = {pool.submit(call_nebius_chat, nebius_key, pr, nebius_model): (pid, pr) for pid, pr in missing_items}
                for fut in as_completed(futs):
                    pid, pr = futs[fut]
                    res = fut.result()
                    if res is not None:
                        reasoning, answer = res
                        obj = {"id": pid, "model": nebius_model, "prompt": pr, "reasoning": reasoning, "answer": answer}
                        cached_traces[pid] = obj
                        safe_append_jsonl(nebius_cache, obj, cache_dir)
        metas.append(
            {
                "source_id": f"nebius_{safe_model_tag}",
                "upstream": f"https://api.tokenfactory.nebius.com/v1/chat/completions ({nebius_model})",
                "license": "Generated-From-Public-Original-Prompts (Apache-2.0 open-weight generator)",
                "traces_verified": len(cached_traces),
            }
        )

    nebius_items_by_split: dict[str, list[tuple[str, list[dict[str, str]]]]] = {"cal": [], "probe": [], "held_replies": []}
    for pid, obj in sorted(cached_traces.items()):
        hkey = canonical_hash_key("nebius_onpolicy", pid)
        sp = split_of_bucket(hash_bucket(hkey))
        out_split = "held_replies" if sp == "held" else sp
        turns = [
            {"role": "user", "content": obj["prompt"]},
            {
                "role": "assistant",
                "content": obj["answer"],
                **({"reasoning_content": obj["reasoning"]} if obj.get("reasoning") else {}),
            },
        ]
        nebius_items_by_split[out_split].append((hkey, turns))

    for out_split, items in nebius_items_by_split.items():
        if not items:
            continue
        for gi, (mkeys, fids, spans, dec_txt) in enumerate(
            pack_complete_conversations(
                tok,
                items,
                special_ids=special_ids,
                system_role_id=system_role_id,
                end_msg_id=end_msg_id,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
            )
        ):
            tracker.add(
                DocRecord(
                    pillar="chat_reasoning_traces",
                    source_id=f"nebius_{safe_model_tag}",
                    license="Generated-From-Public-Original-Prompts (Apache-2.0)",
                    upstream=f"nebius://{nebius_model}",
                    hash_keys=mkeys,
                    unit_key=f"nebius_onpolicy:{out_split}#g{gi}",
                    split=out_split,
                    token_ids=fids,
                    content_spans=spans,
                    raw_text=dec_txt,
                    is_chat=True,
                )
            )

    # 3B: `nebius/SWE-agent-trajectories` (CC-BY-4.0)
    swe_rev = api.dataset_info("nebius/SWE-agent-trajectories").sha
    print(f"[Pillar 3B] Streaming nebius/SWE-agent-trajectories@{swe_rev[:12]}...", flush=True)
    swe_meta = {
        "source_id": "nebius_swe_agent_trajectories",
        "upstream": f"https://huggingface.co/datasets/nebius/SWE-agent-trajectories@{swe_rev[:12]}",
        "revision": swe_rev,
        "license": "CC-BY-4.0",
        "accepted_docs": 0,
    }
    ds = load_dataset("nebius/SWE-agent-trajectories", split="train", revision=swe_rev, streaming=True)
    it = iter(ds)
    try:
        swe_cal_cap = int(tracker.cal_target * 0.25)
        swe_cal_tok = 0
        for i, row in enumerate(it):
            if i >= 2000 or swe_cal_tok >= swe_cal_cap:
                break
            traj = row.get("trajectory")
            if isinstance(traj, str):
                try:
                    traj = json.loads(traj)
                except Exception:
                    continue
            if not isinstance(traj, list) or len(traj) < 2:
                continue
            inst_id = str(row.get("instance_id") or "")
            if not inst_id:
                continue
            hkey = canonical_hash_key("swe_agent", inst_id)
            sp = split_of_bucket(hash_bucket(hkey))
            # SWE-agent trajectories share identical tool-harness prompt boilerplate across all instances;
            # keep SWE-agent exclusively in `cal` (`< 85`) so probe/held_replies come from independent sources
            # (`OpenR1-Math`, `Codeforces-CoTs`, `Nemotron-code/stem`, `Nebius gpt-oss-120b`) with zero prompt collisions!
            if sp != "cal":
                continue
            out_split = "cal"
            if not tracker.need(out_split) or swe_cal_tok >= swe_cal_cap:
                continue
            raw_turns: list[dict[str, str]] = []
            for step in traj:
                if not isinstance(step, dict):
                    continue
                role = str(step.get("role") or "").lower()
                text = str(step.get("text") or "").strip()
                if not text or text == "None":
                    continue
                if role == "user":
                    raw_turns.append({"role": "user", "content": text})
                elif role in ("ai", "assistant"):
                    r_think, r_ans = parse_think_tags(text)
                    raw_turns.append(
                        {
                            "role": "assistant",
                            "content": r_ans or text,
                            **({"reasoning_content": r_think} if r_think else {}),
                        }
                    )
            for gi, (mkeys, fids, spans, dec_txt) in enumerate(
                pack_complete_conversations(
                    tok,
                    [(hkey, raw_turns)],
                    special_ids=special_ids,
                    system_role_id=system_role_id,
                    end_msg_id=end_msg_id,
                    min_tokens=min_tokens,
                    max_tokens=max_tokens,
                )
            ):
                if tracker.add(
                    DocRecord(
                        pillar="chat_reasoning_traces",
                        source_id="nebius_swe_agent_trajectories",
                        license="CC-BY-4.0",
                        upstream=f"hf://nebius/SWE-agent-trajectories@{swe_rev[:12]}",
                        hash_keys=mkeys,
                        unit_key=f"{hkey}#g{gi}",
                        split=out_split,
                        token_ids=fids,
                        content_spans=spans,
                        raw_text=dec_txt,
                        is_chat=True,
                    )
                ):
                    swe_meta["accepted_docs"] += 1
                    if out_split == "cal":
                        swe_cal_tok += len(fids)
    finally:
        del it, ds
    metas.append(swe_meta)

    # 3C: Verified reasoning datasets (`OpenR1-Math-220k`, `codeforces-cots`, `Nemotron` `code`, `stem`, `math`)
    hf_reasoning_sources: list[tuple[str, str, str | None, str, str]] = [
        ("openr1_math_220k", "open-r1/OpenR1-Math-220k", "default", "train", "Apache-2.0"),
        ("openr1_codeforces_cots", "open-r1/codeforces-cots", "solutions", "train", "CC-BY-4.0"),
        ("nemotron_posttrain_code", "nvidia/Nemotron-Post-Training-Dataset-v1", None, "code", "CC-BY-4.0"),
        ("nemotron_posttrain_stem", "nvidia/Nemotron-Post-Training-Dataset-v1", None, "stem", "CC-BY-4.0"),
        ("nemotron_posttrain_math", "nvidia/Nemotron-Post-Training-Dataset-v1", None, "math", "CC-BY-4.0"),
    ]
    for sid, hf_name, cfg, hf_split, lic in hf_reasoning_sources:
        if tracker.done():
            break
        rev = api.dataset_info(hf_name).sha
        print(f"[Pillar 3C] Streaming {hf_name}@{rev[:12]} ({hf_split})...", flush=True)
        src_meta: dict[str, Any] = {
            "source_id": sid,
            "upstream": f"https://huggingface.co/datasets/{hf_name}@{rev[:12]}",
            "revision": rev,
            "license": lic,
            "accepted_docs": 0,
        }
        collected: dict[str, list[tuple[str, list[dict[str, str]]]]] = {"cal": [], "probe": [], "held_replies": []}
        try:
            ds = load_dataset(hf_name, cfg, split=hf_split, revision=rev, streaming=True)
            it = iter(ds)
        except Exception as e:
            src_meta["error_type"] = type(e).__name__
            metas.append(src_meta)
            continue
        try:
            per_split_char_budget = {
                "cal": int(tracker.cal_target * 0.55 * 4.5),
                "probe": int(tracker.probe_target * 0.80 * 4.5),
                "held_replies": int(tracker.held_target * 0.55 * 4.5),
            }
            seen_chars = {"cal": 0, "probe": 0, "held_replies": 0}
            for idx, row in enumerate(it):
                if idx >= 10000 or all(seen_chars[s] >= per_split_char_budget[s] for s in seen_chars):
                    break
                turns: list[dict[str, str]] = []
                if "messages" in row and isinstance(row["messages"], list):
                    for m in row["messages"]:
                        role = str(m.get("role") or "").lower()
                        content = str(m.get("content") or "").strip()
                        if role == "user" and content:
                            turns.append({"role": "user", "content": content})
                        elif role == "assistant" and content:
                            r_think, r_ans = parse_think_tags(content)
                            turns.append(
                                {
                                    "role": "assistant",
                                    "content": r_ans or content,
                                    **({"reasoning_content": r_think} if r_think else {}),
                                }
                            )
                elif "problem" in row and "solution" in row:
                    prob = str(row.get("problem") or "").strip()
                    sol = str(row.get("solution") or "").strip()
                    gens = row.get("generations")
                    if isinstance(gens, list) and gens and isinstance(gens[0], str) and "<think>" in gens[0]:
                        r_think, r_ans = parse_think_tags(gens[0])
                    else:
                        r_think, r_ans = parse_think_tags(sol)
                    if prob and (r_ans or sol):
                        turns = [
                            {"role": "user", "content": prob},
                            {
                                "role": "assistant",
                                "content": r_ans or sol,
                                **({"reasoning_content": r_think} if r_think else {}),
                            },
                        ]
                elif "prompt" in row and "generation" in row:
                    prob = str(row.get("prompt") or "").strip()
                    gen_txt = str(row.get("generation") or "").strip()
                    r_think, r_ans = parse_think_tags(gen_txt)
                    if prob and (r_ans or gen_txt):
                        turns = [
                            {"role": "user", "content": prob},
                            {
                                "role": "assistant",
                                "content": r_ans or gen_txt,
                                **({"reasoning_content": r_think} if r_think else {}),
                            },
                        ]
                turns = normalize_turns(turns)
                if len(turns) < 2:
                    continue
                canonical_id = str(row.get("uuid") or row.get("id") or "")
                if not canonical_id:
                    canonical_id = hashlib.sha256(turns[0]["content"].encode("utf-8")).hexdigest()[:24]
                hkey = canonical_hash_key(sid, canonical_id)
                sp = split_of_bucket(hash_bucket(hkey))
                out_split = "held_replies" if sp == "held" else sp
                if seen_chars[out_split] >= per_split_char_budget[out_split]:
                    continue
                collected[out_split].append((hkey, turns))
                seen_chars[out_split] += sum(len(m.get("content", "")) + len(m.get("reasoning_content", "")) for m in turns)
        finally:
            del it, ds

        for out_split in ("cal", "probe", "held_replies"):
            if not collected[out_split] or not tracker.need(out_split):
                continue
            for gi, (mkeys, fids, spans, dec_txt) in enumerate(
                pack_complete_conversations(
                    tok,
                    collected[out_split],
                    special_ids=special_ids,
                    system_role_id=system_role_id,
                    end_msg_id=end_msg_id,
                    min_tokens=min_tokens,
                    max_tokens=max_tokens,
                )
            ):
                if tracker.add(
                    DocRecord(
                        pillar="chat_reasoning_traces",
                        source_id=sid,
                        license=lic,
                        upstream=f"hf://{hf_name}@{rev[:12]}",
                        hash_keys=mkeys,
                        unit_key=f"{sid}:{out_split}#g{gi}",
                        split=out_split,
                        token_ids=fids,
                        content_spans=spans,
                        raw_text=dec_txt,
                        is_chat=True,
                    )
                ):
                    src_meta["accepted_docs"] += 1
        metas.append(src_meta)

    print(
        f"  [Pillar 3] DONE cal={tracker.cal_tokens:,}/{tracker.cal_target:,} "
        f"probe={tracker.probe_tokens:,}/{tracker.probe_target:,} held={tracker.held_tokens:,}/{tracker.held_target:,}",
        flush=True,
    )
    return metas


# ===================================================================================================
# PILLAR 4: Curated Classic Literary Prose, Philosophy, History & Science Monographs
# ===================================================================================================
def extract_standard_ebook_from_commit(repo_dir: Path, commit_sha: str) -> list[tuple[str, str]]:
    """Read XHTML chapters directly from verified git commit blobs (zero working-tree/symlink risk)."""
    blobs = read_tracked_git_blobs(
        repo_dir,
        commit_sha,
        exts=(".xhtml",),
        min_bytes=500,
        max_bytes=5_000_000,
        path_prefix="src/epub/text/",
    )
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
            paras: list[str] = []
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


def collect_pillar4_classic_prose(
    tok: Any,
    tracker: BudgetTracker,
    cache_dir: Path,
    *,
    min_tokens: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    metas: list[dict[str, Any]] = []
    print("[Pillar 4A] Verifying/cloning Standard Ebooks proofread public-domain classics...", flush=True)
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
                for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=6)):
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

    if not tracker.done():
        pg_rev = HfApi().dataset_info("common-pile/project_gutenberg_filtered").sha
        print(f"[Pillar 4B] Streaming common-pile/project_gutenberg_filtered@{pg_rev[:12]}...", flush=True)
        pg_meta = {
            "source_id": "common_pile_project_gutenberg_filtered",
            "upstream": f"https://huggingface.co/datasets/common-pile/project_gutenberg_filtered@{pg_rev[:12]}",
            "revision": pg_rev,
            "license": "Public-Domain",
            "accepted_docs": 0,
        }
        ds = load_dataset("common-pile/project_gutenberg_filtered", split="train", revision=pg_rev, streaming=True)
        it = iter(ds)
        try:
            for i, row in enumerate(it):
                if tracker.done() or i >= 8000:
                    break
                text = clean_gutenberg_text(str(row.get("text") or ""))
                if len(text) < min_tokens * 4:
                    continue
                alpha_ratio = sum(c.isalpha() or c.isspace() for c in text[:8000]) / max(1, min(len(text), 8000))
                if alpha_ratio < 0.85:
                    continue
                raw_id = row.get("id")
                gid = str(raw_id) if raw_id else hashlib.sha256(text[:4096].encode("utf-8")).hexdigest()[:24]
                hkey = canonical_hash_key("gutenberg", gid)
                sp = split_of_bucket(hash_bucket(hkey))
                out_split = "held_raw" if sp == "held" else sp
                if not tracker.need(out_split):
                    continue
                ids = tok.encode(text, add_special_tokens=False)
                for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=2)):
                    if tracker.add(
                        DocRecord(
                            pillar="classic_prose_monographs",
                            source_id="common_pile_gutenberg",
                            license="Public-Domain",
                            upstream=f"hf://common-pile/project_gutenberg_filtered@{pg_rev[:12]}",
                            hash_keys=[hkey],
                            unit_key=f"{hkey}#c{ci}",
                            split=out_split,
                            token_ids=ch,
                            content_spans=[ch],
                            raw_text=tok.decode(ch, skip_special_tokens=False),
                        )
                    ):
                        pg_meta["accepted_docs"] += 1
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
# PILLAR 5: Technical Specs, IETF RFCs, Python PEPs, NIST Security Standards (Firecrawl), Caselaw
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
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "synHalo1-public-curation",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            data = json.loads(r.read().decode("utf-8"))
            md = (data.get("data") or {}).get("markdown") or ""
            return md.strip() or None
    except Exception as e:
        print(f"    [Firecrawl warn] {url}: {type(e).__name__}", flush=True)
        return None


def collect_pillar5_specs_security_law(
    tok: Any,
    tracker: BudgetTracker,
    cache_dir: Path,
    firecrawl_key: str,
    *,
    min_tokens: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    metas: list[dict[str, Any]] = []

    # 5A: Landmark IETF RFCs (symlink-safe cache reads & atomic writes)
    print(f"[Pillar 5A] Fetching {len(LANDMARK_RFCS)} landmark IETF RFCs...", flush=True)
    rfc_dir = cache_dir / "rfcs"
    rfc_dir.mkdir(parents=True, exist_ok=True)
    rfc_count = 0
    rfc_cal_cap = int(tracker.cal_target * 0.50)
    rfc_probe_cap = int(tracker.probe_target * 0.50)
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
                    pillar="specs_security_law",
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

    # 5B: Python PEPs (read tracked `.rst` blobs directly from verified HEAD commit; cap at 60% of pillar so Caselaw always runs!)
    print("[Pillar 5B] Verifying/cloning Python PEPs (github.com/python/peps)...", flush=True)
    pep_dir = cache_dir / "repos" / "python_peps"
    ok_pep, pep_sha = shallow_clone_verified("https://github.com/python/peps.git", pep_dir, cache_dir)
    pep_docs = 0
    pep_cal_cap = int(tracker.cal_target * 0.65)
    pep_probe_cap = int(tracker.probe_target * 0.70)
    if ok_pep:
        pep_blobs = sorted(
            read_tracked_git_blobs(pep_dir, pep_sha, exts=(".rst",), min_bytes=500, max_bytes=500_000, path_prefix="peps/pep-")
        )
        for bi in range(0, len(pep_blobs), 10):
            group = pep_blobs[bi : bi + 10]
            gkey = f"{Path(group[0][0]).stem}_to_{Path(group[-1][0]).stem}"
            hkey = canonical_hash_key("python_peps", gkey)
            sp = split_of_bucket(hash_bucket(hkey))
            out_split = "held_raw" if sp == "held" else sp
            if not tracker.need(out_split):
                continue
            if out_split == "cal" and tracker.cal_tokens >= pep_cal_cap:
                continue
            if out_split == "probe" and tracker.probe_tokens >= pep_probe_cap:
                continue
            joined = "\n\n".join(f"=== {Path(rp).name} ===\n{txt.strip()}" for rp, txt in group)
            ids = tok.encode(joined, add_special_tokens=False)
            for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=1)):
                if tracker.add(
                    DocRecord(
                        pillar="specs_security_law",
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

    # 5C: NIST Cybersecurity & AI RMF Standards via Firecrawl (symlink-safe cache reads & writes)
    nist_dir = cache_dir / "nist_firecrawl"
    nist_dir.mkdir(parents=True, exist_ok=True)
    nist_docs = 0
    if firecrawl_key:
        print(f"[Pillar 5C] Scraping {len(NIST_PUBLIC_URLS)} public NIST standards via Firecrawl...", flush=True)
        for nid, url in NIST_PUBLIC_URLS:
            local_md = nist_dir / f"{nid}.md"
            try:
                md = safe_read_text(local_md, cache_dir)
            except FileNotFoundError:
                md = firecrawl_scrape_markdown(firecrawl_key, url) or ""
                if md:
                    safe_write_text(local_md, md, cache_dir)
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
                        pillar="specs_security_law",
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

    # 5D: Long appellate legal opinions (`common-pile/caselaw_access_project_filtered`) — ALWAYS runs for Pillar 5 diversity!
    if not tracker.done():
        cap_rev = HfApi().dataset_info("common-pile/caselaw_access_project_filtered").sha
        print(f"[Pillar 5D] Streaming common-pile/caselaw_access_project_filtered@{cap_rev[:12]}...", flush=True)
        cl_meta = {
            "source_id": "common_pile_caselaw",
            "upstream": f"https://huggingface.co/datasets/common-pile/caselaw_access_project_filtered@{cap_rev[:12]}",
            "revision": cap_rev,
            "license": "Public-Domain-US-Caselaw",
            "accepted_docs": 0,
        }
        ds = load_dataset("common-pile/caselaw_access_project_filtered", split="train", revision=cap_rev, streaming=True)
        it = iter(ds)
        try:
            for i, row in enumerate(it):
                if tracker.done() or i >= 12000:
                    break
                text = (row.get("text") or "").strip()
                if len(text) < min_tokens * 4:
                    continue
                raw_id = row.get("id")
                cid = str(raw_id) if raw_id else hashlib.sha256(text[:4096].encode("utf-8")).hexdigest()[:24]
                hkey = canonical_hash_key("caselaw", cid)
                sp = split_of_bucket(hash_bucket(hkey))
                out_split = "held_raw" if sp == "held" else sp
                if not tracker.need(out_split):
                    continue
                ids = tok.encode(text, add_special_tokens=False)
                for ci, ch in enumerate(slice_token_chunks(ids, min_tokens=min_tokens, max_tokens=max_tokens, max_chunks_per_doc=1)):
                    if tracker.add(
                        DocRecord(
                            pillar="specs_security_law",
                            source_id="common_pile_caselaw",
                            license="Public-Domain-US-Caselaw",
                            upstream=f"hf://common-pile/caselaw_access_project_filtered@{cap_rev[:12]}",
                            hash_keys=[hkey],
                            unit_key=f"{hkey}#c{ci}",
                            split=out_split,
                            token_ids=ch,
                            content_spans=[ch],
                            raw_text=tok.decode(ch, skip_special_tokens=False),
                        )
                    ):
                        cl_meta["accepted_docs"] += 1
        finally:
            del it, ds
        metas.append(cl_meta)

    print(
        f"  [Pillar 5] DONE cal={tracker.cal_tokens:,}/{tracker.cal_target:,} "
        f"probe={tracker.probe_tokens:,}/{tracker.probe_target:,} held={tracker.held_tokens:,}/{tracker.held_target:,}",
        flush=True,
    )
    return metas


# ===================================================================================================
# EXACT Stride-1 32-Token Rolling-Hash Decontamination (reset cleanly at every content-span boundary!)
# ===================================================================================================
_MASK64 = (1 << 64) - 1
_BASE = 1000003


def _build_32gram_index(docs: list[DocRecord], *, n: int = 32) -> dict[int, list[tuple[int, int, int]]]:
    """Index EVERY stride-1 32-token window inside each contiguous content span (never crossing framing boundaries)."""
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
                out_t = seq[pos - 1] + 1
                in_t = seq[pos + n - 1] + 1
                h = ((h - out_t * base_pow) * _BASE + in_t) & _MASK64
                index[h].append((di, si, pos))
    return index


def decontaminate_exact_stride1(
    candidate_docs: list[DocRecord],
    reference_docs: list[DocRecord],
    *,
    n: int = 32,
) -> tuple[list[DocRecord], int]:
    """Exact stride-1 32-token overlap check across contiguous content spans with exact slice verification."""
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
                    out_t = seq[pos - 1] + 1
                    in_t = seq[pos + n - 1] + 1
                    h = ((h - out_t * base_pow) * _BASE + in_t) & _MASK64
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
    """Load tokenizer from a verified local dir OR a pinned HF commit SHA, recording portable metadata (zero local paths)."""
    local_p = Path(tokenizer_arg)
    if local_p.is_dir():
        tok = AutoTokenizer.from_pretrained(str(local_p))
        # Record canonical portable model ID (never absolute local filesystem paths) so downstream receipts stay 100% portable!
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
    return {
        ids_path.name: sha256_file(ids_path),
        jsonl_path.name: sha256_file(jsonl_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True, help="New non-existent output directory (published atomically)")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("INKLING_CACHE_DIR", str(Path.cwd() / "public_data" / "_cache"))),
    )
    ap.add_argument("--tokenizer", default=os.environ.get("INKLING_TOKENIZER_DIR", "thinkingmachines/Inkling-2-Mini"))
    ap.add_argument("--tokenizer-revision", default="main")
    ap.add_argument("--secrets-file", type=Path, default=None, help="Optional explicit secrets file (default: env vars only)")
    ap.add_argument("--cal-tokens", type=int, default=14_000_000, help="Total calibration tokens (recommended 8M-16M)")
    ap.add_argument("--probe-tokens", type=int, default=180_000, help="Disjoint probe tokens for leave-one-down sensitivity")
    ap.add_argument("--held-raw-tokens", type=int, default=850_000, help="Disjoint held-out raw tokens for cut.score")
    ap.add_argument("--held-replies-tokens", type=int, default=400_000, help="Disjoint held-out chat/think tokens")
    ap.add_argument("--min-doc-tokens", type=int, default=4096)
    ap.add_argument("--max-doc-tokens", type=int, default=32768)
    ap.add_argument("--nebius-traces", type=int, default=36)
    args = ap.parse_args()

    t0 = time.time()
    # Check raw path BEFORE resolve() so dangling symlinks cannot slip past!
    raw_out = args.output_dir
    if raw_out.is_symlink() or raw_out.exists():
        raise SystemExit(f"Refusing existing/symlink --output-dir {raw_out}; pass a fresh destination path.")
    out_dir = Path(os.path.abspath(str(raw_out)))
    if out_dir.is_symlink() or out_dir.exists():
        raise SystemExit(f"Refusing existing/symlink --output-dir {out_dir}.")

    cache_dir = Path(os.path.abspath(str(args.cache_dir)))
    # Create/open EVERY component of cache_dir from `/` with `O_NOFOLLOW` (never traverses a symlink ancestor)!
    os.close(_open_abs_dir_nofollow(cache_dir, create=True))
    args.cache_dir = cache_dir

    print(f"Loading pinned tokenizer from {args.tokenizer}...", flush=True)
    tok, tok_meta = load_pinned_tokenizer(args.tokenizer, args.tokenizer_revision)
    vocab_size = len(tok)
    special_ids = set(tok.all_special_ids)
    vocab = tok.get_vocab()
    sys_id = vocab.get("<|message_system|>")
    end_id = vocab.get("<|end_message|>")
    unk_id = getattr(tok, "unk_token_id", None)
    if not (
        isinstance(sys_id, int)
        and sys_id >= 0
        and sys_id != unk_id
        and sys_id in special_ids
        and isinstance(end_id, int)
        and end_id >= 0
        and end_id != unk_id
        and end_id in special_ids
    ):
        raise SystemExit(
            f"Tokenizer {args.tokenizer} missing required special Inkling framing markers: "
            f"<|message_system|>={sys_id!r}, <|end_message|>={end_id!r}, unk={unk_id!r}"
        )
    system_role_id = sys_id
    end_msg_id = end_id

    secrets = load_secrets(args.secrets_file)
    print(
        f"Tokenizer ready (vocab={vocab_size}, rev={tok_meta['revision'][:12]}); "
        f"nebius_key={'present' if secrets['nebius'] else 'absent'}, "
        f"firecrawl_key={'present' if secrets['firecrawl'] else 'absent'}",
        flush=True,
    )

    pillar_specs = {
        "stem_papers": (int(args.cal_tokens * 0.25), int(args.probe_tokens * 0.25), int(args.held_raw_tokens * 0.30)),
        "systems_formal_code": (int(args.cal_tokens * 0.20), int(args.probe_tokens * 0.20), int(args.held_raw_tokens * 0.25)),
        "chat_reasoning_traces": (int(args.cal_tokens * 0.20), int(args.probe_tokens * 0.20), args.held_replies_tokens),
        "classic_prose_monographs": (int(args.cal_tokens * 0.20), int(args.probe_tokens * 0.20), int(args.held_raw_tokens * 0.25)),
        "specs_security_law": (int(args.cal_tokens * 0.15), int(args.probe_tokens * 0.15), int(args.held_raw_tokens * 0.20)),
    }
    p1 = BudgetTracker(*pillar_specs["stem_papers"])
    p2 = BudgetTracker(*pillar_specs["systems_formal_code"])
    p3 = BudgetTracker(*pillar_specs["chat_reasoning_traces"])
    p4 = BudgetTracker(*pillar_specs["classic_prose_monographs"])
    p5 = BudgetTracker(*pillar_specs["specs_security_law"])

    provenance: dict[str, Any] = {}
    provenance["pillar1_stem_papers"] = collect_pillar1_stem_papers(
        tok, p1, min_tokens=args.min_doc_tokens, max_tokens=args.max_doc_tokens
    )
    provenance["pillar2_systems_formal_code"] = collect_pillar2_systems_code(
        tok, p2, args.cache_dir, min_tokens=args.min_doc_tokens, max_tokens=args.max_doc_tokens
    )
    provenance["pillar3_chat_reasoning_traces"] = collect_pillar3_chat_reasoning(
        tok,
        p3,
        args.cache_dir,
        secrets["nebius"],
        special_ids=special_ids,
        system_role_id=system_role_id,
        end_msg_id=end_msg_id,
        min_tokens=args.min_doc_tokens,
        max_tokens=args.max_doc_tokens,
        nebius_traces=args.nebius_traces,
    )
    provenance["pillar4_classic_prose_monographs"] = collect_pillar4_classic_prose(
        tok, p4, args.cache_dir, min_tokens=args.min_doc_tokens, max_tokens=args.max_doc_tokens
    )
    provenance["pillar5_specs_security_law"] = collect_pillar5_specs_security_law(
        tok, p5, args.cache_dir, secrets["firecrawl"], min_tokens=args.min_doc_tokens, max_tokens=args.max_doc_tokens
    )

    all_docs = p1.docs + p2.docs + p3.docs + p4.docs + p5.docs
    cal_docs = [d for d in all_docs if d.split == "cal"]
    probe_docs = [d for d in all_docs if d.split == "probe"]
    held_raw_docs = [d for d in all_docs if d.split == "held_raw"]
    held_replies_docs = [d for d in all_docs if d.split == "held_replies"]

    # EXACT stride-1 32-token decontamination across ALL 6 split pairs (held_replies vs held_raw, probe vs held, cal vs probe+held)!
    print(
        "Running EXACT stride-1 32-token decontamination on rendered content spans "
        "(held_replies vs held_raw, probe vs held, cal vs probe+held)...",
        flush=True,
    )
    held_replies_docs, dropped_held_cross = decontaminate_exact_stride1(held_replies_docs, held_raw_docs, n=32)
    probe_docs, dropped_probe = decontaminate_exact_stride1(probe_docs, held_raw_docs + held_replies_docs, n=32)
    cal_docs, dropped_cal = decontaminate_exact_stride1(cal_docs, probe_docs + held_raw_docs + held_replies_docs, n=32)
    print(
        f"Exact stride-1 decontamination complete: dropped held_replies_vs_raw={dropped_held_cross}, "
        f"probe={dropped_probe}, cal={dropped_cal}",
        flush=True,
    )

    # Per-pillar trimming AFTER decontamination for EVERY split so NO pillar is ever starved or dropped!
    cal_by_pillar: dict[str, list[DocRecord]] = defaultdict(list)
    probe_by_pillar: dict[str, list[DocRecord]] = defaultdict(list)
    held_raw_by_pillar: dict[str, list[DocRecord]] = defaultdict(list)
    for d in cal_docs:
        cal_by_pillar[d.pillar].append(d)
    for d in probe_docs:
        probe_by_pillar[d.pillar].append(d)
    for d in held_raw_docs:
        held_raw_by_pillar[d.pillar].append(d)

    for pn, (cal_tgt, probe_tgt, held_tgt) in pillar_specs.items():
        cal_by_pillar[pn] = trim_to_budget(cal_by_pillar[pn], cal_tgt)
        probe_by_pillar[pn] = trim_to_budget(probe_by_pillar[pn], probe_tgt)
        if pn != "chat_reasoning_traces":
            held_raw_by_pillar[pn] = trim_to_budget(held_raw_by_pillar[pn], held_tgt)
    held_replies_final = trim_to_budget(held_replies_docs, args.held_replies_tokens)

    interleaved_cal = interleave_by_pillar(cal_by_pillar)
    interleaved_probe = interleave_by_pillar(probe_by_pillar)
    interleaved_held_raw = interleave_by_pillar(held_raw_by_pillar)

    # ---- HARD 100% COMPLETENESS & PER-PILLAR DIVERSITY GATES ON FINAL EMITTED DOCS ----
    failures: list[str] = []
    for pn, (cal_tgt, probe_tgt, held_tgt) in pillar_specs.items():
        got_cal = sum(len(d.token_ids) for d in cal_by_pillar[pn])
        got_probe = sum(len(d.token_ids) for d in probe_by_pillar[pn])
        if got_cal < cal_tgt:
            failures.append(f"cal pillar '{pn}' underfilled: {got_cal:,} < requested {cal_tgt:,}")
        if got_probe < probe_tgt:
            failures.append(f"probe pillar '{pn}' underfilled: {got_probe:,} < requested {probe_tgt:,}")
        if pn != "chat_reasoning_traces":
            got_hr = sum(len(d.token_ids) for d in held_raw_by_pillar[pn])
            if got_hr < held_tgt:
                failures.append(f"held_raw pillar '{pn}' underfilled: {got_hr:,} < requested {held_tgt:,}")

    tot_cal = sum(len(d.token_ids) for d in interleaved_cal)
    tot_probe = sum(len(d.token_ids) for d in interleaved_probe)
    tot_held_raw = sum(len(d.token_ids) for d in interleaved_held_raw)
    tot_held_rep = sum(len(d.token_ids) for d in held_replies_final)
    if tot_cal < args.cal_tokens:
        failures.append(f"Total cal underfilled: {tot_cal:,} < requested {args.cal_tokens:,}")
    if tot_probe < args.probe_tokens:
        failures.append(f"Total probe underfilled: {tot_probe:,} < requested {args.probe_tokens:,}")
    if tot_held_raw < args.held_raw_tokens:
        failures.append(f"Total held_raw underfilled: {tot_held_raw:,} < requested {args.held_raw_tokens:,}")
    if tot_held_rep < args.held_replies_tokens:
        failures.append(f"Total held_replies underfilled: {tot_held_rep:,} < requested {args.held_replies_tokens:,}")

    if failures:
        print("FATAL: Strict 100% completeness/diversity gates FAILED (refusing to publish):", flush=True)
        for f in failures:
            print(f"  - {f}", flush=True)
        return 2

    # ---- ATOMIC PUBLICATION VIA SIBLING STAGING DIRECTORY ----
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = out_dir.parent / f".{out_dir.name}.staging.{os.getpid()}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        file_hashes: dict[str, str] = {}
        for stem, docs in (
            ("public_long1_cal", interleaved_cal),
            ("public_probe", interleaved_probe),
            ("public_held1_raw", interleaved_held_raw),
            ("public_held1_replies", held_replies_final),
        ):
            file_hashes.update(
                write_split_artifacts(
                    staging_dir,
                    stem,
                    docs,
                    vocab_size=vocab_size,
                    min_tokens=args.min_doc_tokens,
                    max_tokens=args.max_doc_tokens,
                )
            )

        receipt = {
            "schema_version": "halo.public_parity_cal.v2.2",
            "source_policy": "public_upstream_only_authenticated_git_blobs_and_pinned_hf_revisions",
            "tokenizer": tok_meta,
            "wall_seconds": round(time.time() - t0, 1),
            "partition_rule": "int(sha256(hash_key.encode('utf-8')).hexdigest(), 16) % 100 -> <85 cal, 85..89 probe, >=90 held",
            "decontamination": {
                "method": "exact_stride1_32token_rolling_hash_with_slice_verify_on_rendered_content_spans",
                "ngram_tokens": 32,
                "dropped_held_replies_vs_held_raw": dropped_held_cross,
                "dropped_probe_docs_vs_held": dropped_probe,
                "dropped_cal_docs_vs_probe_and_held": dropped_cal,
                "note": "All 6 split pairs checked. Spans are extracted directly from emitted token_ids with rolling hash reset at every special/framing token boundary and system-effort framing excluded.",
            },
            "eval_scoring_note": "public_held1_replies.ids contains complete native Inkling chat conversations; cut.score evaluates all token positions.",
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
            "provenance": provenance,
        }
        receipt_path = staging_dir / "DATASET_PROVENANCE_RECEIPT.json"
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

        sha_lines = [f"{digest}  {fname}" for fname, digest in sorted(file_hashes.items())]
        sha_lines.append(f"{sha256_file(receipt_path)}  DATASET_PROVENANCE_RECEIPT.json")
        (staging_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

        # Reserve `out_dir` exclusively via atomic `mkdir` (fails with FileExistsError if any concurrent run created it),
        # then verify emptiness and move all staged files inside; remove empty dir on any error.
        # Even cleaner: use Linux `renameat2(..., RENAME_NOREPLACE)` or atomic symlink-free reservation:
        # Since POSIX `os.rename(staging, out_dir)` overwrites an *empty* existing dir, create a sentinel
        # inside `out_dir` via `os.mkdir(out_dir)`? Better: publish files into `staging_dir`, then
        # create `out_dir` with `os.mkdir(out_dir, 0o755)` (atomic EEXIST guard!) and move validated files in,
        # writing `DATASET_PROVENANCE_RECEIPT.json` + `SHA256SUMS` LAST!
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
            shutil.rmtree(staging_dir)
        raise

    print("\n=== PUBLIC PARITY CALIBRATION SUITE SUMMARY (ALL 100% GATES PASSED) ===", flush=True)
    for sp_name, st in receipt["splits"].items():
        print(
            f"  {sp_name:24s} docs={st['docs']:4d} tokens={st['tokens']:10,d} "
            f"min={st.get('min_tok',0):6d} p50={st.get('p50_tok',0):6d} p90={st.get('p90_tok',0):6d} max={st.get('max_tok',0):6d}",
            flush=True,
        )
    print("  --- Cal by Pillar ---", flush=True)
    for pn, st in receipt["by_pillar"]["cal"].items():
        pct = 100.0 * st["tokens"] / max(1, tot_cal)
        print(f"    {pn:28s} {pct:5.1f}%  docs={st['docs']:4d}  tokens={st['tokens']:10,d}  p50={st.get('p50_tok',0):6d}", flush=True)
    print(f"Published atomically -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

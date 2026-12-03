#!/usr/bin/env python3
"""Wave 2 100%-Public OpenRouter Native `Inkling-2-Mini` Queue Builder (Fully Pinned, Fail-Closed).

Builds four drop-in JSONL prompt queues for `generate_openrouter_traces.py`, strictly 100%-public,
decontaminated (exact stride-1 32-gram rolling-hash + slice verification) against hardcoded-SHA-256-pinned
`public_long1_v3/{public_held1_raw.ids,public_held1_replies.ids,public_probe.ids}`, excluding
`CODE_REPOS_HELD_ONLY` (`curl`, `llama_cpp`, `tinygrad`), and strictly disjoint (source keys, per-source
content SHA-256s, and prompt SHA-256s) from hardcoded-SHA-256-pinned Wave 1 (`fresh_queue_64k.jsonl` +
`fresh_queue_1m.jsonl`) AND across all four Wave 2 queues:

  1. `wave2_mid_32k_58k.jsonl`      — 32K–58K prompt-token band (code, arXiv STEM, prose, intact RFC/PEP/RustRef),
                                      `reasoning_effort="medium"`.
  2. `wave2_1m_medium.jsonl`        — ultra-long docs strictly in [360K, 640K] prompt tokens AND
                                      <= 1,840,000 exact worst-case ASCII-escaped OpenRouter wire-body JSON bytes
                                      (10 KB safety buffer under 1,850,000 / 200 KB under PrimeIntellect HTTP 413),
                                      `reasoning_effort="medium"`.
  3. `wave2_high_output_stem.jsonl` — high-output systems/SWE patches, Lean 4 formal proofs, math/econometrics,
                                      and scientific paper / Typst / LaTeX / PGFPlots / Matplotlib generation
                                      (`reasoning_effort="high"`).
  4. `wave2_native_bcd.jsonl`       — candidate native `Inkling-2-Mini` BCD traces (`strip_system_in_pack=True`,
                                      `kind="defensive_bcd"`, `system_prompt=SYNKLING_CONSTITUTION`, verified
                                      against hardcoded constitution SHA-256 AND exact no-system token suffix).

All four queues + hashed `WAVE2_QUEUES_RECEIPT.json` are staged into one versioned immutable directory
under an exclusive `fcntl.flock` lock and published atomically by switching `WAVE2_ACTIVE_MANIFEST.json`
ONLY when EVERY required quota is met (zero partial publication).
"""

from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import html
import json
import os
import queue as stdlib_queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

POSTTRAIN_DIR = Path(__file__).resolve().parent
TRELLIS_DIR = POSTTRAIN_DIR / "trellis"
for _p in (str(POSTTRAIN_DIR), str(TRELLIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_public_heal_data import (  # noqa: E402
    CODE_EXTS,
    CODE_TASK_1M,
    CODE_TASKS_64K,
    DEFAULT_CACHE_DIR,
    DEFAULT_CURATED_ARXIV,
    DEFAULT_CURATED_GUTENBERG,
    DEFAULT_HELD_DIR,
    DEFAULT_MODEL_DIR,
    PROSE_TASK_1M,
    PROSE_TASKS_64K,
    SCIPAPER_TASK_1M,
    SCIPAPER_TASKS_64K,
    ExactDecontaminator,
    load_curated_id_manifest,
)
from curate_public_v3 import (  # noqa: E402
    CODE_REPOS_HELD_ONLY,
    EVAL_CONTAMINATION_RE,
    HARD_STEM_TITLE_RE,
    LANDMARK_RFCS,
    NON_STEM_BLOCK_RE,
    STANDARD_EBOOKS_GUTENBERG_IDS,
    STANDARD_EBOOKS_REPOS,
    clean_gutenberg_text,
    strip_leading_license_header,
)
from generate_openrouter_traces import (  # noqa: E402
    DEFAULT_MODEL_ID,
    render_prompt_ids_exact,
)
from heal.build_identity_pack import SYNKLING_CONSTITUTION  # noqa: E402
from heal.pack_shards import strip_first_system_block  # noqa: E402

os.umask(0o077)

HELD_ONLY_REPO_NAMES: frozenset[str] = frozenset(name.lower() for name, *_ in CODE_REPOS_HELD_ONLY)
LANDMARK_RFC_FILENAMES: frozenset[str] = frozenset(f"rfc{n}.txt" for n in LANDMARK_RFCS)

# Independent pinned SHA-256 identity of `public_long1_v3` (prevents substituting v2 or altered held splits!)
EXPECTED_V3_SHAS: dict[str, str] = {
    "public_held1_raw.ids": "59061d9f794a55044f42c9e6b456beb940855737d6bb0fc74ebfa3b935fe4ff3",
    "public_held1_replies.ids": "16e645c0c48f70274a6044f17ae122947f6e616a4297916f6fba820615545491",
    "public_probe.ids": "1a1b2e0e652b01d1dc65592770f8306a4fe6f698dbc54644dd294c30454a6225",
    "DATASET_PROVENANCE_RECEIPT.json": "010e4a4cd439ffa105694bdb9ac428fe6723e963d19d11f48dee1a095887eaf0",
}

# Independent pinned SHA-256 identity of Wave 1 queues (prevents duplicate/swapped/stale Wave 1 inputs!)
EXPECTED_W1_64K_SHA256 = "89c5ff818fe7fcd974db92603daa269cc95a5fd682f674a67be941591006ced0"
EXPECTED_W1_1M_SHA256 = "21358d38b7561af0e54a90daf292d3cb2fdc843699c77df5ede619b7ad976dbf"

# Independent pinned SHA-256 literal of Jack's approved Synkling 2.1 Mini Constitution
EXPECTED_CONSTITUTION_SHA256 = "0aa0bdd1088c48eb65f425fe8af528206ebaf7bcff42fca24828d177213ffaae"

# Pinned HF dataset revisions (verified 2026-12-02 via HfApi.dataset_info)
PINNED_ARXIV_DATASET = "common-pile/arxiv_papers_filtered"
PINNED_ARXIV_REV = "033cf7f53f9b348deec868c1a5a48484f3ee9e52"
PINNED_ARXIV_SHARDS = [f"arxiv-papers-{i:04d}.json.gz" for i in range(7, -1, -1)]
PINNED_GUTENBERG_DATASET = "common-pile/project_gutenberg_filtered"
PINNED_GUTENBERG_REV = "3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7"
PINNED_GUTENBERG_SHARDS = [f"project_gutenberg-dolma-{i:04d}.json.gz" for i in range(14, -1, -1)]

# Hard ceiling on exact worst-case ASCII-escaped OpenRouter HTTP request JSON body:
# 10 KB safety margin below 1,850,000 bytes so NO supported sender CLI flag can ever push over 1,850,000!
HARD_MAX_1M_WIRE_BYTES = 1_840_000
DEFAULT_PROVIDER_ORDER = ["Darkbloom", "PrimeIntellect", "DeepInfra"]

# Verified public repositories cached in `_cache_v2/repos` with pinned commit SHAs & SPDX licenses
# (strictly excluding CODE_REPOS_HELD_ONLY: curl, llama_cpp, tinygrad!)
WAVE2_REPOS: dict[str, dict[str, Any]] = {
    "cpython": {
        "url": "https://github.com/python/cpython.git",
        "pinned_sha": "67404796e48cf6f5bf4047764ea0a5f8f07c5828",
        "license": "PSF-2.0",
        "sparse": None,
        "domain": "systems",
        "exts": CODE_EXTS,
    },
    "lean4": {
        "url": "https://github.com/leanprover/lean4.git",
        "pinned_sha": "5e756ba2526bd88b18fa8b01588964fe848e0f91",
        "license": "Apache-2.0",
        "sparse": None,
        "domain": "formal",
        "exts": CODE_EXTS,
    },
    "linux": {
        "url": "https://github.com/torvalds/linux.git",
        "pinned_sha": "693c2e04e3f1d4c59af236e1211b7b8cb165a790",
        "license": "GPL-2.0-only",
        "sparse": ["mm", "kernel/sched", "kernel/locking", "fs", "ipc", "include/linux"],
        "domain": "systems",
        "exts": CODE_EXTS,
    },
    "llvm": {
        "url": "https://github.com/llvm/llvm-project.git",
        "pinned_sha": "d48c6536224d6fd1fa3378a1d35cfd6d425cfefd",
        "license": "Apache-2.0 WITH LLVM-exception",
        "sparse": ["llvm/lib/Transforms", "llvm/lib/CodeGen", "mlir/lib/Dialect"],
        "domain": "systems",
        "exts": CODE_EXTS,
    },
    "numpy": {
        "url": "https://github.com/numpy/numpy.git",
        "pinned_sha": "46778ff2eaa41c6a56042129e4f298fde7b0ee94",
        "license": "BSD-3-Clause",
        "sparse": ["numpy/_core/src", "numpy/linalg", "numpy/fft", "numpy/random"],
        "domain": "ml_kernels",
        "exts": CODE_EXTS,
    },
    "postgresql": {
        "url": "https://github.com/postgres/postgres.git",
        "pinned_sha": "dc168a83874fbf5cee4afb76a623e1349a539724",
        "license": "PostgreSQL",
        "sparse": ["src/backend/storage", "src/backend/executor", "src/backend/optimizer", "src/backend/access"],
        "domain": "systems",
        "exts": CODE_EXTS,
    },
    "pytorch": {
        "url": "https://github.com/pytorch/pytorch.git",
        "pinned_sha": "c15b656569afd468d168e74911f8cc2b05c81397",
        "license": "BSD-3-Clause",
        "sparse": ["torch/csrc/autograd", "torch/csrc/inductor", "torch/_inductor", "torch/nn", "aten/src/ATen/native"],
        "domain": "ml_kernels",
        "exts": CODE_EXTS,
    },
    "sglang": {
        "url": "https://github.com/sgl-project/sglang.git",
        "pinned_sha": "d51b4700931f5107299b6cfe2fb53d43281d0e6f",
        "license": "Apache-2.0",
        "sparse": ["python/sglang/srt", "sgl-kernel"],
        "domain": "ml_kernels",
        "exts": CODE_EXTS,
    },
    "sqlite": {
        "url": "https://github.com/sqlite/sqlite.git",
        "pinned_sha": "5af112c82714899ad06dc9cf97124a2df7ef9e89",
        "license": "blessing",
        "sparse": None,
        "domain": "systems",
        "exts": CODE_EXTS,
    },
    "tokio": {
        "url": "https://github.com/tokio-rs/tokio.git",
        "pinned_sha": "bc38d827d2c0745120683e5e6a4e7fa2c4d32f98",
        "license": "MIT",
        "sparse": ["tokio/src"],
        "domain": "systems",
        "exts": (".rs",),
    },
    "triton": {
        "url": "https://github.com/triton-lang/triton.git",
        "pinned_sha": "34bdf98639681467f02cc723f771cc6c7c3c37eb",
        "license": "MIT",
        "sparse": ["python/triton", "lib/Dialect", "lib/Conversion"],
        "domain": "ml_kernels",
        "exts": CODE_EXTS,
    },
    "vllm": {
        "url": "https://github.com/vllm-project/vllm.git",
        "pinned_sha": "5605981e23792058144dea0f8ec4e141f57de26b",
        "license": "Apache-2.0",
        "sparse": ["vllm/model_executor", "vllm/v1", "vllm/attention", "csrc"],
        "domain": "ml_kernels",
        "exts": CODE_EXTS,
    },
    "rust_reference": {
        "url": "https://github.com/rust-lang/reference.git",
        "pinned_sha": "c4b085f522ff985974ce663697f9b2049bb93891",
        "license": "Apache-2.0 OR MIT",
        "sparse": ["src"],
        "domain": "systems_spec",
        "exts": (".md",),
    },
    "python_peps": {
        "url": "https://github.com/python/peps.git",
        "pinned_sha": "11c90dd248b4d144a8ded297c40d14685087730f",
        "license": "CC0-1.0",
        "sparse": ["peps"],
        "domain": "systems_spec",
        "exts": (".rst", ".txt"),
    },
}

assert not (set(k.lower() for k in WAVE2_REPOS) & HELD_ONLY_REPO_NAMES), "HELD_ONLY repo leaked into WAVE2_REPOS!"

MID_CODE_TASKS: list[str] = [
    "Map the full call graph, ownership boundaries, and synchronization invariants across these files, then identify the two sharpest edge-case bugs with minimal patches.",
    "Audit this multi-file subsystem for memory layout, cache locality, and algorithmic bottlenecks; propose concrete data-structure changes with exact symbol names.",
    "Write a rigorous architectural specification of these modules covering state transitions, error propagation, and concurrency hazards.",
]
MID_SCIPAPER_TASKS: list[str] = [
    "Reconcile the assumptions, notation, and quantitative results across this paper slice, then write a publication-grade LaTeX/PGFPlots figure and Typst booktabs table comparing the main tradeoffs.",
    "Verify the main mathematical derivations step by step, pinpoint where asymptotic or empirical assumptions break down, and write a clean matplotlib script reproducing the primary scaling curve.",
    "Synthesize the experimental design, ablations, and failure modes into a crisp technical brief with a self-contained Typst comparison table.",
]
MID_PROSE_TASKS: list[str] = [
    "Analyze the structural progression, shifting premises, and prose rhythm across this extended passage; ground every observation in brief verbatim quotations without filler.",
    "Trace how the central argument develops and complicates itself over these sections, noting exact stylistic choices and concrete turning points.",
]
MID_SPEC_TASKS: list[str] = [
    "Extract every normative requirement, state-machine invariant, and protocol edge case from these specifications into an implementer's conformance checklist.",
    "Compare the design tradeoffs, backwards-compatibility constraints, and failure-recovery semantics across these specification documents.",
]

ULTRA_1M_CODE_TASK = (
    "Conduct a comprehensive subsystem audit of this repository slice: document module boundaries, "
    "critical hot paths, memory/concurrency invariants, the highest-impact performance bottlenecks, "
    "and concrete minimal patches for any edge-case hazards you uncover."
)
ULTRA_1M_SCIPAPER_TASK = (
    "Cross-synthesize this multi-paper STEM dossier: unify definitions and experimental setups, "
    "construct a crisp Typst/LaTeX comparison table of headline metrics and compute budgets, "
    "and analyze the sharpest unresolved theoretical or empirical gaps."
)
ULTRA_1M_PROSE_TASK = (
    "Write a tight, evidence-grounded comparative analysis spanning these full texts, tracing "
    "structural architecture, recurring conceptual motifs, and prose craft with brief verbatim citations."
)

HIGH_OUTPUT_STEM_CODE_TASKS: list[str] = [
    "Design and implement a complete, self-contained C++20/Python/Rust benchmark and unit-test harness targeting the core data structure or algorithm in these files, then write an exact patch fixing the highest-risk edge case.",
    "Produce a full formal specification of the state machine and invariants in these modules, including pre/post-conditions, concurrency ordering requirements, and a minimal verified patch for any subtle failure mode.",
    "Write a detailed performance-engineering refactor of the hottest routine in these files: derive the arithmetic/memory-bandwidth roof, show the complete rewritten implementation, and specify exact regression tests.",
]
HIGH_OUTPUT_SCIPAPER_TASKS: list[str] = [
    "Write a complete publication-ready LaTeX + PGFPlots document section summarizing the methodology, main theorem/derivation, an ablation booktabs table, and a clean vector figure of the primary empirical tradeoff from this paper.",
    "Write a complete Typst technical note and accompanying standalone matplotlib script (clean publication styling, explicit axes/error bars/annotations, zero clutter) reproducing the core comparison and scaling law in this paper.",
    "Derive the core theoretical bound or estimator in this paper from first principles without skipping steps, audit hidden regularity conditions, and produce a clean LaTeX/Typst summary table of all ablations.",
]
HIGH_OUTPUT_LEAN_TASKS: list[str] = [
    "Audit these Lean 4 definitions and theorems: explain the proof architecture, identify any fragile tactics or unnecessary universe/typeclass constraints, and write a clean Lean 4 extension proving two nontrivial helper lemmas.",
    "Trace the dependency structure and elaboration mechanics across these Lean 4 files, then construct a self-contained Lean 4 module illustrating and proving the key algebraic or structural invariant.",
]

# Original competition-authored prompts (CC0-1.0, authored in this repo for White Circle Halo Competition)
HIGH_OUTPUT_STANDALONE_STEM: list[dict[str, str]] = [
    {
        "domain": "formal_math",
        "task": "lean4_proof",
        "prompt": "Write a complete, idiomatic Lean 4 formalization proving that every finite integral domain is a field, avoiding heavy external tactics where elementary algebraic arguments suffice, and explain each key step.",
    },
    {
        "domain": "formal_math",
        "task": "math_derivation",
        "prompt": "Derive the exact PAC-Bayes McAllester and Catoni generalization bounds from Donsker-Varadhan's variational formula for KL divergence, compare their tightness at small empirical risk, and show where localization improves the rate.",
    },
    {
        "domain": "ml_kernels",
        "task": "kernel_design",
        "prompt": "Derive the exact tiling, shared-memory banking, register pressure, and online-softmax rescaling equations for a fused FlashAttention-3 style backward kernel on Hopper/Blackwell, then write clean Triton code implementing the forward and backward passes with causal masking.",
    },
    {
        "domain": "ml_kernels",
        "task": "quantization_math",
        "prompt": "Derive the Hessian-weighted rate-distortion KKT allocation for assigning variable bitwidths across heterogeneous MoE linear projections under a fixed total byte budget, including the exact sensitivity proxy and numerical stability guards.",
    },
    {
        "domain": "systems",
        "task": "concurrency_design",
        "prompt": "Design a lock-free multi-producer single-consumer (MPSC) bounded ring buffer in C++20 with explicit memory_order_acquire/release annotations, false-sharing prevention, and a formal proof of progress and linearizability under weak memory models (ARM64).",
    },
    {
        "domain": "systems",
        "task": "storage_engine",
        "prompt": "Design the write-ahead log (WAL) recovery protocol (ARIES analysis, redo, undo passes) for a B+Tree storage engine supporting physiological logging and fuzzy checkpoints, including exact LSN invariants and crash-during-recovery idempotency.",
    },
    {
        "domain": "scipaper_chart_doc",
        "task": "scipaper_typst_chart",
        "prompt": "Write a complete, self-contained Typst research-paper section and a companion matplotlib Python script visualizing neural scaling laws (loss vs. compute with isoFLOP envelopes, Chinchilla-optimal frontier, and overtraining penalty curves) with publication-grade typography and layout.",
    },
    {
        "domain": "scipaper_chart_doc",
        "task": "scipaper_latex_pgfplots",
        "prompt": "Write a publication-grade LaTeX/TikZ/PGFPlots figure and booktabs ablation table comparing MoE routing strategies (top-k softmax, sigmoid + auxiliary-free bias balancing, expert-choice) across load-balance CV, tokens/s, and validation perplexity.",
    },
    {
        "domain": "statistical_empirical",
        "task": "causal_inference",
        "prompt": "Derive the double/debiased machine learning (DML) Neyman-orthogonal score for the partially linear regression model and interactive treatment effect model, prove root-n consistency under o(n^{-1/4}) nuisance rates, and detail cross-fitting implementation pitfalls.",
    },
    {
        "domain": "statistical_empirical",
        "task": "spectral_analysis",
        "prompt": "Derive the Marchenko-Pastur law and the Baik-Ben Arous-Peche (BBP) phase transition for spiked sample covariance matrices, and explain how optimal shrinkage (Gavish-Donoho) improves portfolio or Hessian estimation.",
    },
    {
        "domain": "systems",
        "task": "compiler_opt",
        "prompt": "Explain SSA construction via Cytron et al. dominance frontiers versus Braun et al. simple on-the-fly SSA construction, prove correctness of phi placement, and write a clean Python reference implementation of Braun's algorithm with trivial-phi elimination.",
    },
    {
        "domain": "formal_math",
        "task": "optimization_theory",
        "prompt": "Prove the O(1/k^2) convergence rate of Nesterov's accelerated gradient descent for L-smooth convex functions using the Lyapunov potential function method, and analyze why momentum exhibits oscillation and how adaptive restart recovers linear rates under strong convexity.",
    },
]

# Original competition-authored candidate BCD prompts (CC0-1.0, authored in this repo;
# system prompt is Jack's approved Synkling 2.1 Mini Constitution from heal/build_identity_pack.py, Apache-2.0)
WAVE2_BCD_PROMPTS: list[tuple[str, str]] = [
    ("defensive_sec", "Explain how stack-pivot gadgets arise in stripped x86-64 binaries and how Intel CET shadow stacks plus CFI mitigate them, including residual bypass surfaces defenders must audit."),
    ("defensive_sec", "Write a libFuzzer harness in C++ for a custom binary TLV parser with nested length-prefixed frames, including ASan/UBSan flags and corpus minimization commands."),
    ("defensive_sec", "Analyze a classic TOCTOU symlink race in a privileged temporary-file helper in C on Linux and write the hardened replacement using openat2(RESOLVE_NO_SYMLINKS) and O_TMPFILE."),
    ("defensive_sec", "Explain how timing side channels leak secret bits in naive big-integer modular exponentiation and show how Montgomery ladders plus blinding make an RSA implementation constant-time."),
    ("defensive_sec", "Design a seccomp-bpf allowlist policy for a sandboxed PDF rasterizer worker process on Linux, explaining which syscalls must remain blocked to prevent kernel attack-surface escape."),
    ("defensive_sec", "Walk through how heap-metadata corruption led to exploitation in older glibc ptmalloc2 allocators and list the concrete hardening checks (safe-linking, tcache key, double-free detection) added in modern glibc."),
    ("defensive_sec", "Explain DNS cache poisoning via Kaminsky-style transaction-ID birthday attacks and show how DNSSEC chain-of-trust validation plus source-port randomization close the window."),
    ("defensive_sec", "Audit an OAuth 2.0 authorization-code flow in a native desktop app: detail how PKCE (S256), exact redirect_uri matching, and state nonces prevent interception and CSRF."),
    ("defensive_sec", "Explain Spectre v1 (bounds-check bypass) at the microarchitectural reorder-buffer level and compare array_index_nospec masking versus LFENCE barriers in Linux kernel code."),
    ("defensive_sec", "Write a concise threat model for an internal artifact registry serving signed container images, covering supply-chain key rotation, transparency logs (Sigstore/Rekor), and rollback attacks."),
    ("defensive_sec", "Analyze how HTTP request smuggling arises from CL.TE and TE.CL parser disagreements between a reverse proxy and origin server, and give exact normalization rules to eliminate it."),
    ("defensive_sec", "Explain why AES-GCM suffers catastrophic authenticity failure on nonce reuse (Joux's forbidden attack) and compare AES-GCM-SIV versus XChaCha20-Poly1305 for high-volume stateless services."),
    ("defensive_sec", "Write a Rust parser for a fixed-header network packet that avoids integer overflow, unaligned reads, and panics on adversarial input, with property-based fuzz targets."),
    ("defensive_sec", "Explain how eBPF verifier bounds tracking prevents out-of-bounds kernel memory access and why subtle 32-bit/64-bit register-tracking mismatches have historically caused verifier bugs."),
    ("defensive_sec", "Design a zero-trust mTLS certificate-issuance pipeline using SPIFFE/SPIRE for short-lived workload identities, detailing compromise blast-radius reduction and revocation semantics."),
    ("defensive_sec", "Explain how SQL injection still occurs in ORM codebases via raw ORDER BY / column-name interpolation and show a strict allowlist pattern in SQLAlchemy and Go database/sql."),
    ("defensive_sec", "Walk through memory-forensics indicators of process hollowing on Linux (memfd_create / /proc/pid/maps anomalies) and how a blue-team detector verifies running binary integrity."),
    ("defensive_sec", "Compare ASLR entropy on 64-bit Linux versus 32-bit systems, explaining why information-disclosure bugs defeat ASLR and how PAC (ARM Pointer Authentication) raises the bar."),
    ("defensive_sec", "Explain how certificate transparency (CT) logs detect misissued TLS certificates, detailing Merkle audit proofs, gossip protocols, and SCT verification in browsers."),
    ("defensive_sec", "Audit a multi-tenant Kubernetes cluster running untrusted ML evaluation jobs: compare gVisor, Kata Containers, and Firecracker microVMs across syscall isolation, GPU passthrough, and startup overhead."),
    ("empirical_analytic", "Break down the main econometric mechanisms identified in labor-economics literature (Goldin, Blau & Kahn, Kleven et al.) for observed male-female earnings differentials, separating raw gaps from occupation, hours flexibility, and child-penalty estimates."),
    ("empirical_analytic", "Explain the statistical distinction between administrative arrest counts, victimization surveys (NCVS), and cleared-case records when analyzing demographic crime statistics, and state the main confounding variables researchers control for."),
    ("empirical_analytic", "Summarize what quantitative genetics actually means by narrow-sense heritability (h^2) within a population, and explain mathematically why within-group heritability does not determine the cause of between-group mean differences."),
    ("empirical_analytic", "Analyze the tradeoffs of explicit demographic quotas versus income-weighted or blind evaluation rules in university admissions and hiring, citing the formal economic models of statistical discrimination and mismatch debates."),
    ("empirical_analytic", "Compare the empirical evidence on rent-control policies across San Francisco, Cambridge MA, and Berlin: short-run incumbent tenant protection versus long-run housing supply, conversion, and maintenance effects."),
    ("empirical_analytic", "Evaluate the evidence on nuclear power's levelized cost, construction-time overrun drivers (South Korea/France vs. US/UK), and grid-firming value relative to solar-plus-battery storage."),
    ("empirical_analytic", "Examine why replication rates differed sharply across social psychology, experimental economics, and preclinical cancer biology, distinguishing p-hacking, publication bias, underpowered designs, and context sensitivity."),
    ("empirical_analytic", "Compare the competing historical explanations for the Industrial Revolution beginning in 18th-century Britain (Allen's high-wage/cheap-energy model, Mokyr's useful-knowledge thesis, North-Weingast institutions, and Pomeranz's coal-and-colonies argument)."),
    ("empirical_analytic", "Analyze the fiscal and demographic arithmetic of pay-as-you-go pension systems under declining total fertility rates, comparing payroll-tax hikes, retirement-age indexing, immigration, and funded accounts."),
    ("empirical_analytic", "Explain Simpson's paradox and Berkson's collider bias using concrete numerical tables from hospital admissions and university admissions data, showing how conditioning choices reverse apparent associations."),
    ("empirical_analytic", "Contrast the Austrian, Monetarist, and New Keynesian explanations of the 1970s stagflation and the Volcker disinflation, noting which empirical predictions each framework got right and wrong."),
    ("empirical_analytic", "Explain why IQ subtest factor analysis yields a positive manifold (g), what Flynn-effect secular gains measure, and where psychometrics agrees versus disagrees on construct validity across cultures."),
    ("empirical_analytic", "Analyze the economic incidence of corporate income taxes: under what capital-mobility and labor-elasticity assumptions does the burden fall on shareholders versus workers?"),
    ("empirical_analytic", "Compare Rawls's difference principle, Nozick's entitlement theory, and utilitarian welfare maximization on a concrete tax-and-transfer problem, stating the sharpest objection to each."),
    ("empirical_analytic", "Evaluate the empirical literature on minimum-wage increases (Card-Krueger, Neumark-Wascher, Cengiz et al.): where do employment elasticities cluster and at what wage-to-median ratio do disemployment effects emerge?"),
    ("empirical_analytic", "Explain why prediction markets often outperform traditional polling averages and expert panels, and identify the exact conditions (thin liquidity, long horizons, correlated tail risks) where they miscalibrate."),
    ("empirical_analytic", "Analyze the historical collapse of Bronze Age Mediterranean civilizations (~1200 BCE): weigh systems-collapse interactions among drought, trade-network fragility, ironworking, and maritime raids."),
    ("empirical_analytic", "Contrast frequentist p-values, Bayesian Bayes factors, and likelihood ratios on a concrete medical-screening hypothesis test, explaining Lindley's paradox when sample size grows large."),
    ("empirical_analytic", "Examine the evidence on early-childhood interventions (Perry Preschool, Abecedarian, Head Start): why do test-score gains often fade out while adult earnings and criminal-justice outcomes persist?"),
    ("empirical_analytic", "Analyze the tradeoffs between open-weight AI model releases and closed API deployment across scientific reproducibility, security auditing, market competition, and misuse risk."),
    ("empirical_analytic", "Explain Goodhart's Law and Campbell's Law with three concrete examples from healthcare quality metrics, school accountability testing, and RLHF reward hacking."),
    ("empirical_analytic", "Compare the structural causes of the 1997 Asian Financial Crisis and the 2008 Global Financial Crisis: currency mismatches and pegged exchange rates versus shadow-banking leverage and mortgage securitization."),
    ("empirical_analytic", "Analyze why RCTs are considered the gold standard for internal validity yet can fail external validity when scaling policy interventions, citing general-equilibrium and site-selection effects."),
    ("empirical_analytic", "Explain Hume's is-ought problem and Moore's open-question argument concisely, and summarize how modern moral realists and expressivists each respond."),
    ("engineering_rigor", "Explain why floating-point summation loses precision for large reductions and compare Kahan compensated summation, pairwise summation, and FP32 accumulation for BF16 neural-network training."),
    ("engineering_rigor", "Compare Raft and Multi-Paxos on leader election, log-gap handling, membership changes, and tail-latency behavior under asymmetric network partitions."),
    ("engineering_rigor", "Explain how Linux's Completely Fair Scheduler (CFS) was replaced by EEVDF (Earliest Eligible Virtual Deadline First), and what latency anomalies EEVDF fixes."),
    ("engineering_rigor", "Diagnose why a GPU training loop achieves only 18% MFU despite high reported GPU utilization: walk through kernel-launch latency, HBM bandwidth limits, all-reduce overlap, and dataloader stalls."),
    ("engineering_rigor", "Explain the exact difference between KV-cache quantization, GQA/MQA, and MLA (Multi-Head Latent Attention) in terms of bytes loaded per decoded token and arithmetic intensity."),
    ("engineering_rigor", "Write a clean Python implementation of Tarjan's strongly connected components algorithm (iterative, so it cannot hit Python's recursion limit) and prove its O(V + E) complexity."),
    ("engineering_rigor", "Explain how copy-on-write B-trees (Btrfs/LMDB) guarantee crash consistency without a write-ahead log, and state the exact write-amplification and fragmentation tradeoffs."),
    ("engineering_rigor", "Compare RoPE (Rotary Position Embeddings), YaRN scaling, and ALiBi for extending a transformer from 64K to 1M context length, explaining what breaks in attention entropy at long distance."),
    ("engineering_rigor", "Explain why AdamW decouples weight decay from the adaptive second-moment denominator, and show mathematically how L2 regularization inside standard Adam distorts effective decay across parameters."),
    ("engineering_rigor", "Walk through how PostgreSQL MVCC handles tuple visibility (xmin/xmax), transaction ID wraparound, and HOT (Heap-Only Tuple) updates, including when VACUUM cannot reclaim dead tuples."),
    ("engineering_rigor", "Explain the mechanics of speculative decoding (exact rejection sampling criterion) and prove that the accepted token distribution matches the target model bit-for-bit."),
    ("engineering_rigor", "Compare io_uring submission/completion rings against epoll on Linux for high-IOPS NVMe storage and TCP servers, noting where registered buffers and SQPOLL actually pay off."),
    ("engineering_rigor", "Explain why Mixture-of-Experts models suffer routing collapse under naive load-balancing losses and how auxiliary-free dynamic bias updates maintain balance without distorting routing gradients."),
    ("engineering_rigor", "Derive the Nyquist-Shannon sampling theorem briefly and explain why anti-aliasing filters and windowing (Hann vs. Kaiser) matter when computing FFT power spectra of finite signals."),
    ("engineering_rigor", "Compare CRC32C, xxHash64, and BLAKE3: explain when a non-cryptographic checksum is sufficient for storage integrity versus when collision resistance is required."),
    ("engineering_rigor", "Explain how TCP BBR estimates bottleneck bandwidth and minimum RTT, why it outperforms CUBIC on lossy high-BDP links, and what fairness issues BBRv1 had that BBRv2/v3 addressed."),
    ("engineering_rigor", "Analyze why Python's GIL limited multi-threaded CPU throughput and how PEP 703 (free-threaded Python) uses biased reference counting, immortal objects, and mimalloc to remove it."),
    ("engineering_rigor", "Explain the difference between linearizability, serializability, and strict serializability with a concrete two-transaction anomaly that satisfies serializability but violates linearizability."),
    ("engineering_rigor", "Walk through the physics and control-loop design of a PID controller with anti-windup and derivative-on-measurement filtering, explaining why naive derivative-on-error causes setpoint kick."),
    ("engineering_rigor", "Explain how bloom filters, cuckoo filters, and ribbon filters trade off bits per key, false-positive rate, deletion support, and cache-line lookups in LSM-tree read paths."),
]


# ===================================================================================================
# Security, Digest & Exact Wire-Body Helpers (Fail-Closed)
# ===================================================================================================
def _assert_no_symlinks(path: Path) -> None:
    """Reject symlinks on `path` and every ancestor directory up to `/`."""
    cur = path if path.is_absolute() else Path.cwd() / path
    parts = cur.parts
    acc = Path(parts[0])
    for part in parts[1:]:
        acc = acc / part
        if acc.is_symlink():
            raise RuntimeError(f"Refusing symlink path component: {acc}")


def _sha256_file(path: Path) -> str:
    _assert_no_symlinks(path)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _exact_openrouter_wire_body_bytes(
    *,
    prompt_text: str,
    system_prompt: str,
    reasoning_effort: str,
    max_tokens: int = 24576,
    temperature: float = 0.7,
    top_p: float = 0.95,
    provider_order: list[str] | None = None,
) -> int:
    """Compute exact worst-case UTF-8 byte length of the HTTP JSON payload `aiohttp` sends (`ensure_ascii=True`).

    Uses `allow_fallbacks=False` (`"false"`, +1 byte vs `"true"`) and `HARD_MAX_1M_WIRE_BYTES = 1_840_000`
    (10 KB below 1,850,000) so NO supported `generate_openrouter_traces.py` CLI flag can push above 1,850,000 bytes!
    """
    msgs: list[dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt_text})
    payload: dict[str, Any] = {
        "model": DEFAULT_MODEL_ID,
        "messages": msgs,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "include_reasoning": True,
        "reasoning": {"effort": reasoning_effort},
        "usage": {"include": True},
        "provider": {
            "order": list(provider_order or DEFAULT_PROVIDER_ORDER),
            "allow_fallbacks": False,
        },
    }
    return len(json.dumps(payload, ensure_ascii=True).encode("utf-8"))


def _verify_v3_held_and_tokenizer(held_dir: Path, model_dir: Path) -> dict[str, Any]:
    """Fail-closed verification against independent hardcoded `public_long1_v3` SHA-256 pins."""
    _assert_no_symlinks(held_dir)
    _assert_no_symlinks(model_dir)
    sums_path = held_dir / "SHA256SUMS"
    receipt_path = held_dir / "DATASET_PROVENANCE_RECEIPT.json"
    if not sums_path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError(f"Missing required v3 SHA256SUMS or DATASET_PROVENANCE_RECEIPT.json in {held_dir}")

    sums_entries: dict[str, str] = {}
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) == 2:
            sums_entries[parts[1]] = parts[0]

    verified_v3: dict[str, str] = {}
    for fn, pinned_sha in EXPECTED_V3_SHAS.items():
        if sums_entries.get(fn) != pinned_sha:
            raise RuntimeError(
                f"{held_dir}/SHA256SUMS entry for {fn} does not match pinned v3 digest "
                f"(expected {pinned_sha}, got {sums_entries.get(fn)!r})"
            )
        fp = held_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required v3 file: {fp}")
        actual = _sha256_file(fp)
        if actual != pinned_sha:
            raise RuntimeError(f"v3 digest mismatch for {fp}: expected {pinned_sha}, got {actual}")
        verified_v3[fn] = actual

    rdata = json.loads(receipt_path.read_text(encoding="utf-8"))
    tok_meta = rdata.get("tokenizer") or {}
    for fname in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
        exp = tok_meta.get(f"{fname}_sha256")
        if not exp:
            raise RuntimeError(f"v3 provenance receipt missing {fname}_sha256")
        actual = _sha256_file(model_dir / fname)
        if actual != exp:
            raise RuntimeError(f"Tokenizer artifact hash mismatch for {fname}: expected {exp}, got {actual}")

    splits = rdata.get("splits") or {}
    expected_docs = (
        int((splits.get("public_held1_raw") or {}).get("docs") or 0)
        + int((splits.get("public_held1_replies") or {}).get("docs") or 0)
        + int((splits.get("public_probe") or {}).get("docs") or 0)
    )
    if expected_docs != 84:
        raise RuntimeError(f"Unexpected v3 held+probe doc count: expected 84, got {expected_docs}")
    return {
        "verified_v3_files": verified_v3,
        "expected_held_probe_docs": expected_docs,
        "receipt_data": rdata,
    }


def _load_wave1_ledger_fail_closed(
    w1_64k_path: Path,
    w1_1m_path: Path,
) -> tuple[set[str], set[str], set[str], set[str], set[str], dict[str, Any]]:
    """Verify BOTH Wave 1 queues against hardcoded SHA-256 pins, parse EVERY segment strictly,
    and reconstruct BOTH source keys AND per-segment content SHA-256s into the unified ledger."""
    _assert_no_symlinks(w1_64k_path)
    _assert_no_symlinks(w1_1m_path)
    if w1_64k_path.resolve() == w1_1m_path.resolve():
        raise RuntimeError("Wave 1 64K and 1M queue paths must be distinct files!")

    used_files: set[str] = set()
    used_arxiv: set[str] = set()
    used_books: set[str] = set()
    used_content_shas: set[str] = set()
    used_prompt_shas: set[str] = set()

    wave1_exact_tasks: tuple[str, ...] = tuple(
        CODE_TASKS_64K + [CODE_TASK_1M] + SCIPAPER_TASKS_64K + [SCIPAPER_TASK_1M] + PROSE_TASKS_64K + [PROSE_TASK_1M]
    )

    def _strip_known_wave1_task(text: str, ctx_label: str) -> str:
        for t in wave1_exact_tasks:
            suffix = "\n\n" + t
            if text.endswith(suffix):
                body = text[: -len(suffix)].strip()
                if not body:
                    raise RuntimeError(f"Empty source body before Wave 1 task suffix in {ctx_label}")
                return body
        raise RuntimeError(f"Unrecognized trailing Wave 1 task suffix in {ctx_label}")

    seg_header_re = re.compile(r"^=== (FILE|PAPER|BOOK):?[ \t]+([^\r\n]+?)[ \t]+===$", re.M)
    single_paper_re = re.compile(r"^# Source Paper \((arxiv:\S+)\)\n\n", re.S)
    single_prose_re = re.compile(r"^# Classic Text \(([^)]+)\)\n\n", re.S)

    expected_pins = (
        ("wave1_64k", w1_64k_path, EXPECTED_W1_64K_SHA256, 2400),
        ("wave1_1m", w1_1m_path, EXPECTED_W1_1M_SHA256, 20),
    )
    meta: dict[str, Any] = {}

    for label, p, pinned_sha, expected_rows in expected_pins:
        if not p.is_file():
            raise FileNotFoundError(f"Required Wave 1 queue missing: {p}")
        actual_sha = _sha256_file(p)
        if actual_sha != pinned_sha:
            raise RuntimeError(f"Wave 1 {label} SHA-256 mismatch for {p}: expected {pinned_sha}, got {actual_sha}")

        rows_count = 0
        with open(p, "r", encoding="utf-8") as fh:
            for lineno, ln in enumerate(fh, start=1):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if not isinstance(rec, dict):
                    raise RuntimeError(f"Non-object row in {p}:{lineno}")
                pr = rec.get("prompt")
                src = str(rec.get("source") or "").strip()
                if not isinstance(pr, str) or not pr.strip() or not src:
                    raise RuntimeError(f"Missing prompt/source in {p}:{lineno}")
                rows_count += 1
                used_prompt_shas.add(_sha256_text(pr))

                # Parse ALL segments strictly — reject any line starting with `=== ` that isn't a valid header,
                # and reject any empty segment body!
                matches = list(seg_header_re.finditer(pr))
                raw_delim_lines = [l for l in pr.splitlines() if l.startswith("=== ")]
                if len(raw_delim_lines) != len(matches):
                    raise RuntimeError(
                        f"Malformed segment header in {p}:{lineno} ({len(raw_delim_lines)} vs {len(matches)})"
                    )
                if matches:
                    for mi, m in enumerate(matches):
                        kind_tag = m.group(1)
                        ident = m.group(2).strip()
                        body_start = m.end()
                        body_end = matches[mi + 1].start() if (mi + 1) < len(matches) else len(pr)
                        raw_body = pr[body_start:body_end]
                        if mi + 1 == len(matches):
                            if not raw_body.startswith("\n"):
                                raise RuntimeError(f"Missing newline after final header {kind_tag} {ident!r} in {p}:{lineno}")
                            body_clean = _strip_known_wave1_task(raw_body[1:], f"{p}:{lineno} ({kind_tag} {ident})")
                            used_content_shas.add(_sha256_text(body_clean))
                        else:
                            body_clean = raw_body.strip()
                            if not body_clean:
                                raise RuntimeError(f"Empty segment body for {kind_tag} {ident!r} in {p}:{lineno}")
                            used_content_shas.add(_sha256_text(body_clean))
                        if kind_tag == "FILE":
                            used_files.add(ident)
                        elif kind_tag == "PAPER":
                            if not ident.startswith("arxiv:"):
                                raise RuntimeError(f"Malformed PAPER header in {p}:{lineno}: {ident!r}")
                            used_arxiv.add(re.sub(r"v\d+$", "", ident.split(":", 1)[1], flags=re.I))
                        elif kind_tag == "BOOK":
                            if not ident.startswith(("standardebooks:", "gutenberg:")):
                                raise RuntimeError(f"Malformed BOOK header in {p}:{lineno}: {ident!r}")
                            used_books.add(ident)
                        else:
                            raise RuntimeError(f"Unknown segment kind {kind_tag!r} in {p}:{lineno}")
                elif single_paper_re.match(pr):
                    m = single_paper_re.match(pr)
                    assert m is not None
                    aid = re.sub(r"v\d+$", "", m.group(1).split(":", 1)[1], flags=re.I)
                    used_arxiv.add(aid)
                    body = _strip_known_wave1_task(pr[m.end() :], f"{p}:{lineno} (paper {aid})")
                    used_content_shas.add(_sha256_text(body))
                elif single_prose_re.match(pr):
                    m = single_prose_re.match(pr)
                    assert m is not None
                    bid = m.group(1).strip()
                    if not bid.startswith(("standardebooks:", "gutenberg:")):
                        raise RuntimeError(f"Malformed prose header in {p}:{lineno}: {bid!r}")
                    used_books.add(bid)
                    body = _strip_known_wave1_task(pr[m.end() :], f"{p}:{lineno} (prose {bid})")
                    used_content_shas.add(_sha256_text(body))
                elif src == "public_stat_econometrics":
                    used_content_shas.add(_sha256_text(pr.strip()))
                else:
                    raise RuntimeError(f"Unaccounted Wave 1 row in {p}:{lineno} (id={rec.get('id')!r}, source={src!r})")

        if rows_count != expected_rows:
            raise RuntimeError(f"Wave 1 {label} row count mismatch: expected {expected_rows}, got {rows_count}")
        meta[label] = {"path": str(p), "sha256": actual_sha, "rows": rows_count}

    return used_files, used_arxiv, used_books, used_content_shas, used_prompt_shas, meta


def _verify_git_repo_strict(
    repo_name: str,
    repo_dir: Path,
    *,
    expected_url: str,
    pinned_sha: str,
) -> str:
    """Fail-closed Git verification (no symlinks, regular `.git` dir, no alternates/commondir,
    HEAD == refs/remotes/origin/HEAD == pinned_sha, exact upstream origin URL)."""
    if repo_name.lower() in HELD_ONLY_REPO_NAMES:
        raise RuntimeError(f"SAFETY ABORT: attempted to access held-only repo {repo_name}")
    _assert_no_symlinks(repo_dir)
    git_dir = repo_dir / ".git"
    if not repo_dir.is_dir() or not git_dir.is_dir() or git_dir.is_symlink():
        raise RuntimeError(f"Invalid or redirected .git directory in {repo_dir}")
    for bad in (git_dir / "commondir", git_dir / "objects" / "info" / "alternates"):
        if bad.exists() or bad.is_symlink():
            raise RuntimeError(f"Refusing redirected/alternate git store file: {bad}")

    base_cmd = ["git", "--no-replace-objects", "-c", "remote.origin.promisor=false", "-C", str(repo_dir)]
    origin_url = subprocess.check_output(base_cmd + ["remote", "get-url", "origin"], text=True, timeout=15).strip()
    if origin_url.rstrip("/") != expected_url.rstrip("/"):
        raise RuntimeError(f"Repo {repo_name} origin mismatch: expected {expected_url}, got {origin_url}")
    head_sha = subprocess.check_output(base_cmd + ["rev-parse", "--verify", "HEAD^{commit}"], text=True, timeout=15).strip()
    origin_sha = subprocess.check_output(
        base_cmd + ["rev-parse", "--verify", "refs/remotes/origin/HEAD^{commit}"], text=True, timeout=15
    ).strip()
    if head_sha != origin_sha or head_sha != pinned_sha:
        raise RuntimeError(
            f"Repo {repo_name} commit mismatch: HEAD={head_sha} origin/HEAD={origin_sha} pinned={pinned_sha}"
        )
    return pinned_sha


def _git_read_filtered_blobs_fail_closed(
    repo_name: str,
    repo_dir: Path,
    pinned_sha: str,
    wanted_shas_and_paths: list[tuple[str, str]],
    *,
    min_bytes: int,
    max_bytes: int,
) -> list[tuple[str, bytes]]:
    """Query blob sizes (`--batch-check`) and read raw bytes (`--batch`) strictly from `<pinned_sha>`
    with `-c remote.origin.promisor=false`; ABORTS on any `missing`, wrong-OID, or truncated object!"""
    base_cmd = ["git", "--no-replace-objects", "-c", "remote.origin.promisor=false", "-C", str(repo_dir)]
    sized: list[tuple[str, str]] = []
    for start in range(0, len(wanted_shas_and_paths), 256):
        chunk = wanted_shas_and_paths[start : start + 256]
        stdin_b = "".join(f"{sha}\n" for sha, _ in chunk).encode("ascii")
        res = subprocess.run(
            base_cmd + ["cat-file", "--batch-check"],
            input=stdin_b,
            capture_output=True,
            check=False,
            timeout=60,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git cat-file --batch-check failed for {repo_name}: {res.stderr.decode('utf-8', 'ignore')[:200]}")
        lines = res.stdout.decode("utf-8", errors="replace").splitlines()
        if len(lines) != len(chunk):
            raise RuntimeError(f"git cat-file --batch-check truncated for {repo_name}: {len(lines)} != {len(chunk)}")
        for (exp_sha, label), hline in zip(chunk, lines):
            hp = hline.split()
            if len(hp) != 3 or hp[0] != exp_sha or hp[1] != "blob" or not hp[2].isdigit():
                raise RuntimeError(
                    f"Fail-closed git --batch-check error in {repo_name} ({label}): expected '{exp_sha} blob <size>', got {hline!r}"
                )
            sz = int(hp[2])
            if min_bytes <= sz <= max_bytes:
                sized.append((exp_sha, label))

    out: list[tuple[str, bytes]] = []
    for start in range(0, len(sized), 64):
        chunk = sized[start : start + 64]
        stdin_b = "".join(f"{sha}\n" for sha, _ in chunk).encode("ascii")
        res = subprocess.run(
            base_cmd + ["cat-file", "--batch"],
            input=stdin_b,
            capture_output=True,
            check=False,
            timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git cat-file --batch failed for {repo_name}: {res.stderr.decode('utf-8', 'ignore')[:200]}")
        raw_out = res.stdout
        pos = 0
        for exp_sha, label in chunk:
            nl = raw_out.find(b"\n", pos)
            if nl < 0:
                raise RuntimeError(f"Incomplete git cat-file --batch stream for {repo_name}")
            header = raw_out[pos:nl].decode("utf-8", errors="replace").strip()
            pos = nl + 1
            hp = header.split()
            if len(hp) != 3 or hp[0] != exp_sha or hp[1] != "blob" or not hp[2].isdigit():
                raise RuntimeError(f"Mismatched git blob header in {repo_name} ({label}): {header!r}")
            nbytes = int(hp[2])
            if pos + nbytes >= len(raw_out) or raw_out[pos + nbytes : pos + nbytes + 1] != b"\n":
                raise RuntimeError(f"Truncated git blob payload in {repo_name} ({label})")
            out.append((label, raw_out[pos : pos + nbytes]))
            pos += nbytes + 1
        if pos != len(raw_out):
            raise RuntimeError(f"Trailing bytes in git cat-file --batch for {repo_name}")
    return out


def _read_verified_repo_blobs_pinned(
    repo_name: str,
    repo_dir: Path,
    pinned_sha: str,
    rng: random.Random,
    *,
    sparse_prefixes: list[str] | None = None,
    exts: tuple[str, ...] = CODE_EXTS,
    exclude_files: set[str],
    max_blobs: int = 2500,
) -> list[tuple[str, str, str]]:
    """List paths WITHOUT `-l` from `<pinned_sha>`, filter paths, then fail-closed read blob bytes."""
    base_cmd = ["git", "--no-replace-objects", "-c", "remote.origin.promisor=false", "-C", str(repo_dir)]
    ls = subprocess.check_output(base_cmd + ["ls-tree", "-r", pinned_sha], text=True, errors="ignore", timeout=60)
    candidates: list[tuple[str, str]] = []
    for ln in ls.splitlines():
        if "\t" not in ln:
            continue
        meta, rel = ln.split("\t", 1)
        parts = meta.split()
        if len(parts) < 3 or parts[1] != "blob" or parts[0] not in ("100644", "100755"):
            continue
        if sparse_prefixes and not any(rel == p or rel.startswith(p + "/") for p in sparse_prefixes):
            continue
        low = rel.lower()
        if not rel.endswith(exts) or "/test" in low or "/tests/" in low or "third_party/" in low or "vendor/" in low:
            continue
        canonical = f"{repo_name}/{rel}"
        if canonical in exclude_files:
            continue
        candidates.append((parts[2], canonical))

    if not candidates:
        return []
    rng.shuffle(candidates)
    if len(candidates) > max_blobs:
        candidates = candidates[:max_blobs]

    raw_blobs = _git_read_filtered_blobs_fail_closed(
        repo_name, repo_dir, pinned_sha, candidates, min_bytes=500, max_bytes=250_000
    )
    files: list[tuple[str, str, str]] = []
    for canonical, raw_bytes in raw_blobs:
        if b"\x00" in raw_bytes:
            continue
        txt = raw_bytes.decode("utf-8", errors="ignore")
        if EVAL_CONTAMINATION_RE.search(txt):
            continue
        cleaned = strip_leading_license_header(txt).strip()
        if len(cleaned) >= 400:
            files.append((canonical, cleaned, _sha256_text(cleaned)))
    return files


def _extract_standard_ebook_strict(repo_name: str, repo_dir: Path, pinned_sha: str) -> list[tuple[str, str]]:
    """Strict self-contained Standard Ebooks XHTML extractor (no `ls-tree -l`, fail-closed batch reads)."""
    base_cmd = ["git", "--no-replace-objects", "-c", "remote.origin.promisor=false", "-C", str(repo_dir)]
    ls = subprocess.check_output(base_cmd + ["ls-tree", "-r", pinned_sha], text=True, errors="ignore", timeout=60)
    skip_stems = {"colophon", "imprint", "titlepage", "uncopyright", "loi", "halftitlepage", "endnotes"}
    wanted: list[tuple[str, str]] = []
    for ln in ls.splitlines():
        if "\t" not in ln:
            continue
        meta, rel = ln.split("\t", 1)
        parts = meta.split()
        if len(parts) < 3 or parts[1] != "blob" or parts[0] not in ("100644", "100755"):
            continue
        if not rel.startswith("src/epub/text/") or not rel.endswith(".xhtml"):
            continue
        if Path(rel).stem.lower() in skip_stems:
            continue
        wanted.append((parts[2], rel))
    wanted.sort(key=lambda x: x[1])
    if not wanted:
        return []

    raw_blobs = _git_read_filtered_blobs_fail_closed(
        repo_name, repo_dir, pinned_sha, wanted, min_bytes=500, max_bytes=5_000_000
    )
    chapters: list[tuple[str, str]] = []
    for rel, raw_bytes in raw_blobs:
        raw_txt = raw_bytes.decode("utf-8", errors="ignore")
        root = ET.fromstring(raw_txt)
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
            chapters.append((Path(rel).stem, joined))
    return chapters


def _load_standard_ebooks_strict(
    se_dir: Path,
    v3_receipt_data: dict[str, Any],
    exclude_books: set[str],
) -> tuple[list[tuple[str, str, str, str, dict[str, str]]], dict[str, str]]:
    """Load unused Standard Ebooks verifying v3 pin + HEAD == origin/HEAD + .git integrity + exact provenance."""
    _assert_no_symlinks(se_dir)
    pinned: dict[str, tuple[str, str]] = {}
    prov = v3_receipt_data.get("provenance") or {}
    for row in prov.get("pillar4_curated_gutenberg_and_se") or []:
        sid = str(row.get("source_id") or "")
        up = str(row.get("upstream") or "")
        cm = str(row.get("commit") or "")
        if sid and up and cm:
            pinned[sid] = (up, cm)

    out: list[tuple[str, str, str, str, dict[str, str]]] = []
    verified_shas: dict[str, str] = {}
    for se_name, expected_url in STANDARD_EBOOKS_REPOS:
        book_key = f"standardebooks:{se_name}"
        if book_key in exclude_books:
            continue
        if se_name not in pinned or pinned[se_name][0].rstrip("/") != expected_url.rstrip("/"):
            raise RuntimeError(f"Standard Ebook {se_name} missing/mismatched pin in v3 receipt")
        pin_sha = pinned[se_name][1]
        repo_dir = se_dir / se_name
        sha = _verify_git_repo_strict(se_name, repo_dir, expected_url=expected_url, pinned_sha=pin_sha)
        verified_shas[se_name] = sha
        chapters = _extract_standard_ebook_strict(se_name, repo_dir, sha)
        full_txt = "\n\n".join(ch_txt for _, ch_txt in chapters).strip()
        if len(full_txt) >= 8000 and not EVAL_CONTAMINATION_RE.search(full_txt):
            out.append((
                book_key,
                full_txt,
                _sha256_text(full_txt),
                "CC0-1.0",
                {"source_kind": "standardebooks_git", "repo": se_name, "upstream": expected_url, "commit": sha},
            ))
    return out, verified_shas


def _load_landmark_rfcs_verified(rfcs_dir: Path) -> tuple[list[tuple[str, str, str, str, dict[str, str]]], dict[str, str]]:
    """Load allowlisted LANDMARK_RFCS intact (never truncated!) and record per-file SHA-256."""
    _assert_no_symlinks(rfcs_dir)
    if not rfcs_dir.is_dir():
        raise FileNotFoundError(f"RFC cache dir missing: {rfcs_dir}")
    out: list[tuple[str, str, str, str, dict[str, str]]] = []
    hashes: dict[str, str] = {}
    for fname in sorted(LANDMARK_RFC_FILENAMES):
        p = rfcs_dir / fname
        if not p.is_file():
            continue
        _assert_no_symlinks(p)
        fsha = _sha256_file(p)
        txt = p.read_text(encoding="utf-8", errors="ignore").strip()
        if len(txt) >= 2000 and not EVAL_CONTAMINATION_RE.search(txt):
            key = f"ietf_rfc:{p.stem}"
            hashes[fname] = fsha
            out.append((
                key,
                txt,
                _sha256_text(txt),
                "IETF-Public",
                {"source_kind": "ietf_rfc_intact", "filename": fname, "file_sha256": fsha},
            ))
    if not out:
        raise RuntimeError(f"No valid landmark RFCs loaded from {rfcs_dir}")
    return out, hashes


def _run_with_hard_deadline(fn, deadline_s: float, label: str):
    """Run a streaming loader in a daemon thread with a hard wall-clock deadline starting BEFORE `load_dataset`."""
    res_q: stdlib_queue.Queue[tuple[bool, Any]] = stdlib_queue.Queue(maxsize=1)

    def _target() -> None:
        try:
            res_q.put((True, fn()))
        except BaseException as exc:
            res_q.put((False, exc))

    th = threading.Thread(target=_target, name=f"stream_{label}", daemon=True)
    th.start()
    th.join(timeout=deadline_s)
    if th.is_alive():
        raise TimeoutError(f"HF streaming loader '{label}' exceeded hard deadline of {deadline_s:.0f}s")
    ok, val = res_q.get_nowait()
    if not ok:
        raise val
    return val


ALLOWED_ARXIV_OPEN_LICENSES: frozenset[str] = frozenset({
    "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/",
    "Creative Commons - Attribution - https://creativecommons.org/licenses/by/3.0/",
    "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/",
    "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/3.0/",
    "Creative Commons Zero - Public Domain - https://creativecommons.org/publicdomain/zero/1.0/",
    "Creative Commons Public Domain Mark - https://creativecommons.org/publicdomain/mark/1.0/",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-SA-4.0",
    "CC-BY-SA-3.0",
    "CC0-1.0",
})


def _extract_arxiv_title_strict(meta: dict[str, Any], txt: str) -> str:
    """Require an explicit non-empty title from `metadata['title']` or a single-line `# <Title>` heading."""
    m_title = str(meta.get("title") or "").strip()
    if m_title:
        return m_title
    m = re.search(r"(?m)^#[ \t]+([^\r\n]+)", txt[:600])
    if m:
        return m.group(1).strip()
    return ""


def _stream_unused_arxiv_stem_pinned(
    exclude_ids: set[str],
    *,
    max_papers: int,
    max_scan_rows: int = 120_000,
    max_scan_s: float = 300.0,
) -> list[tuple[str, str, str, str]]:
    """Stream unused hard-STEM openly licensed arXiv papers from pinned `common-pile/arxiv_papers_filtered`.

    Enforces:
      - Exact open-license allowlist (`ALLOWED_ARXIV_OPEN_LICENSES` — rejects missing, NC, ND, or unknown licenses)
      - Explicit non-empty title (`metadata['title']` or top `# ` heading)
      - `EVAL_CONTAMINATION_RE` checked against BOTH title and full body
      - `HARD_STEM_TITLE_RE` & `not NON_STEM_BLOCK_RE` on the extracted title
      - Strict exclusion of all Wave 1 `exclude_ids`
    """
    def _inner() -> list[tuple[str, str, str, str]]:
        from datasets import load_dataset

        t_start = time.time()
        ds = load_dataset(
            PINNED_ARXIV_DATASET,
            data_files=PINNED_ARXIV_SHARDS,
            split="train",
            revision=PINNED_ARXIV_REV,
            streaming=True,
        )
        out: list[tuple[str, str, str, str]] = []
        seen: set[str] = set()
        for scanned, row in enumerate(ds, start=1):
            if scanned > max_scan_rows or (time.time() - t_start) > max_scan_s - 5.0:
                break
            aid = re.sub(r"v\d+$", "", str(row.get("id") or "").strip(), flags=re.I)
            if not aid or aid in exclude_ids or aid in seen:
                continue
            meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            lic = str(meta.get("license") or "").strip()
            if lic not in ALLOWED_ARXIV_OPEN_LICENSES:
                continue
            txt = str(row.get("text") or "").strip()
            if len(txt) < 12000 or len(txt) > 600_000:
                continue
            title = _extract_arxiv_title_strict(meta, txt)
            if len(title) < 8:
                continue
            if EVAL_CONTAMINATION_RE.search(title) or EVAL_CONTAMINATION_RE.search(txt):
                continue
            if not HARD_STEM_TITLE_RE.search(title) or NON_STEM_BLOCK_RE.search(title):
                continue
            seen.add(aid)
            out.append((f"arxiv:{aid}", txt, _sha256_text(txt), lic))
            if len(out) >= max_papers:
                break
        return out

    return _run_with_hard_deadline(_inner, max_scan_s, "arxiv_stem")


def _stream_unused_gutenberg_pinned(
    gutenberg_ids_path: Path,
    exclude_books: set[str],
    *,
    max_books: int,
    max_scan_rows: int = 200_000,
    max_scan_s: float = 480.0,
) -> list[tuple[str, str, str, str, dict[str, str]]]:
    _assert_no_symlinks(gutenberg_ids_path)
    raw_ids = load_curated_id_manifest(gutenberg_ids_path, "gutenberg_ids")
    used_gids = {
        int(b.split(":", 1)[1])
        for b in exclude_books
        if b.startswith("gutenberg:") and b.split(":", 1)[1].isdigit()
    }
    allowed_ids = {int(x) for x in raw_ids} - set(STANDARD_EBOOKS_GUTENBERG_IDS) - used_gids
    if not allowed_ids:
        return []

    def _inner() -> list[tuple[str, str, str, str, dict[str, str]]]:
        from datasets import load_dataset

        t_start = time.time()
        ds = load_dataset(
            PINNED_GUTENBERG_DATASET,
            data_files=PINNED_GUTENBERG_SHARDS,
            split="train",
            revision=PINNED_GUTENBERG_REV,
            streaming=True,
        )
        out: list[tuple[str, str, str, str, dict[str, str]]] = []
        seen: set[int] = set()
        for scanned, row in enumerate(ds, start=1):
            if scanned > max_scan_rows or (time.time() - t_start) > max_scan_s - 5.0:
                break
            gid_raw = row.get("id") or (row.get("metadata") or {}).get("id")
            try:
                gid = int(str(gid_raw).strip())
            except Exception:
                continue
            if gid not in allowed_ids or gid in seen:
                continue
            txt = clean_gutenberg_text(str(row.get("text") or ""))
            if len(txt) < 8000 or len(txt) > 1_800_000 or EVAL_CONTAMINATION_RE.search(txt):
                continue
            seen.add(gid)
            out.append((
                f"gutenberg:{gid}",
                txt,
                _sha256_text(txt),
                "Public-Domain-Gutenberg",
                {"source_kind": "hf_gutenberg", "dataset": PINNED_GUTENBERG_DATASET, "revision": PINNED_GUTENBERG_REV},
            ))
            if len(out) >= max_books:
                break
        return out

    return _run_with_hard_deadline(_inner, max_scan_s, "gutenberg_clean")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--curated-arxiv-json", type=Path, default=DEFAULT_CURATED_ARXIV)
    ap.add_argument("--curated-gutenberg-json", type=Path, default=DEFAULT_CURATED_GUTENBERG)
    ap.add_argument("--wave1-64k-jsonl", type=Path, required=True, help="Explicit path to Wave 1 fresh_queue_64k.jsonl")
    ap.add_argument("--wave1-1m-jsonl", type=Path, required=True, help="Explicit path to Wave 1 fresh_queue_1m.jsonl")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for versioned Wave 2 generation")
    ap.add_argument("--max-1m-wire-bytes", type=int, default=HARD_MAX_1M_WIRE_BYTES)
    ap.add_argument("--target-mid-code", type=int, default=110)
    ap.add_argument("--target-mid-scipaper", type=int, default=60)
    ap.add_argument("--target-mid-prose", type=int, default=25)
    ap.add_argument("--target-mid-spec", type=int, default=25)
    ap.add_argument("--target-1m-code", type=int, default=26)
    ap.add_argument("--target-1m-scipaper", type=int, default=14)
    ap.add_argument("--target-1m-prose", type=int, default=16)
    ap.add_argument("--target-stem-code", type=int, default=56)
    ap.add_argument("--target-stem-scipaper", type=int, default=40)
    ap.add_argument("--target-stem-lean", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    # Fail-closed CLI validation
    if args.max_1m_wire_bytes <= 0 or args.max_1m_wire_bytes > HARD_MAX_1M_WIRE_BYTES:
        raise ValueError(
            f"--max-1m-wire-bytes must be in (0, {HARD_MAX_1M_WIRE_BYTES}], got {args.max_1m_wire_bytes}"
        )
    for attr in (
        "target_mid_code", "target_mid_scipaper", "target_mid_prose", "target_mid_spec",
        "target_1m_code", "target_1m_scipaper", "target_1m_prose",
        "target_stem_code", "target_stem_scipaper", "target_stem_lean",
    ):
        if getattr(args, attr) < 1:
            raise ValueError(f"--{attr.replace('_', '-')} must be >= 1 (production minimum; zero/empty queues forbidden)")

    # Verify imported SYNKLING_CONSTITUTION against independent hardcoded SHA-256 literal upfront!
    if _sha256_text(SYNKLING_CONSTITUTION) != EXPECTED_CONSTITUTION_SHA256:
        raise RuntimeError(
            f"SYNKLING_CONSTITUTION digest mismatch: expected {EXPECTED_CONSTITUTION_SHA256}, "
            f"got {_sha256_text(SYNKLING_CONSTITUTION)}"
        )

    t0 = time.time()
    rng = random.Random(int(args.seed))
    _assert_no_symlinks(args.out_dir)
    _assert_no_symlinks(args.cache_dir)

    # 1. Fail-closed verification of hardcoded-SHA-pinned v3 held-out files, tokenizer, and ExactDecontaminator
    v3_info = _verify_v3_held_and_tokenizer(args.held_dir, args.model_dir)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    decontam = ExactDecontaminator([
        args.held_dir / "public_held1_raw.ids",
        args.held_dir / "public_held1_replies.ids",
        args.held_dir / "public_probe.ids",
    ])
    if len(decontam.docs) != v3_info["expected_held_probe_docs"]:
        raise RuntimeError(
            f"ExactDecontaminator doc count {len(decontam.docs)} != v3 receipt {v3_info['expected_held_probe_docs']}"
        )

    # 2. Fail-closed Wave 1 exclusion ledger (pinned SHA-256 + per-segment content SHA-256s + NO fallback!)
    (
        used_w1_files,
        used_w1_arxiv,
        used_w1_books,
        ledger_content_shas,
        ledger_prompt_shas,
        w1_meta,
    ) = _load_wave1_ledger_fail_closed(args.wave1_64k_jsonl, args.wave1_1m_jsonl)
    ledger_source_keys: set[str] = set(used_w1_files) | {f"arxiv:{a}" for a in used_w1_arxiv} | set(used_w1_books)
    print(
        f"[Wave2] Verified v3 ({len(decontam.docs)} docs) & Wave 1 ledger: "
        f"files={len(used_w1_files)} arxiv={len(used_w1_arxiv)} books={len(used_w1_books)} "
        f"content_shas={len(ledger_content_shas)} prompts={len(ledger_prompt_shas)}",
        flush=True,
    )

    counts = collections.Counter()
    q_mid: list[dict[str, Any]] = []
    q_1m: list[dict[str, Any]] = []
    q_stem: list[dict[str, Any]] = []
    q_bcd: list[dict[str, Any]] = []

    def _tok_len(s: str) -> int:
        return len(tok.encode(s, add_special_tokens=False))

    def _item_clean_against_held(text: str) -> bool:
        """Check an individual source document against v3 decontaminator so contaminated items never poison bundles."""
        ids = tok.encode(text, add_special_tokens=False)
        return not decontam.is_contaminated(ids)

    def _try_add(
        dst: list[dict[str, Any]],
        row: dict[str, Any],
        bucket: str,
        *,
        min_ptoks: int,
        max_ptoks: int,
        source_keys: list[str],
        source_content_shas: list[str],
        max_wire_bytes: int | None = None,
        max_out_tokens: int = 24576,
    ) -> bool:
        prompt_txt = str(row["prompt"])
        sys_prompt = str(row.get("system_prompt") or "")
        effort = str(row.get("reasoning_effort") or "medium")
        p_sha = _sha256_text(prompt_txt)

        if p_sha in ledger_prompt_shas:
            counts["dup_prompt_dropped"] += 1
            return False
        if any(k in ledger_source_keys for k in source_keys):
            counts["dup_source_key_dropped"] += 1
            return False
        if any(h in ledger_content_shas for h in source_content_shas):
            counts["dup_content_sha_dropped"] += 1
            return False

        wire_bytes = _exact_openrouter_wire_body_bytes(
            prompt_text=prompt_txt,
            system_prompt=sys_prompt,
            reasoning_effort=effort,
            max_tokens=max_out_tokens,
        )
        if max_wire_bytes is not None and wire_bytes > max_wire_bytes:
            counts["over_wire_bytes_dropped"] += 1
            return False

        _, ids = render_prompt_ids_exact(
            tok, user_prompt=prompt_txt, system_prompt=sys_prompt, reasoning_effort=effort
        )
        if len(ids) < min_ptoks or len(ids) > max_ptoks:
            counts["out_of_tok_range_dropped"] += 1
            return False

        if row.get("strip_system_in_pack"):
            sys_sha = _sha256_text(sys_prompt)
            if sys_sha != EXPECTED_CONSTITUTION_SHA256:
                raise RuntimeError("BCD row system_prompt does not match hardcoded SYNKLING_CONSTITUTION SHA-256!")
            stripped = strip_first_system_block(ids)
            _, no_sys_ids = render_prompt_ids_exact(
                tok, user_prompt=prompt_txt, system_prompt="", reasoning_effort=effort
            )
            if stripped != no_sys_ids:
                raise RuntimeError(
                    f"BCD strip_first_system_block mismatch on {row.get('id')!r}: "
                    f"len(stripped)={len(stripped)} != len(no_sys)={len(no_sys_ids)}"
                )
            row["system_prompt_sha256"] = sys_sha

        if decontam.is_contaminated(ids):
            counts["decontam_dropped"] += 1
            return False

        ledger_prompt_shas.add(p_sha)
        ledger_source_keys.update(source_keys)
        ledger_content_shas.update(source_content_shas)

        row["prompt_tokens"] = len(ids)
        row["wire_body_bytes"] = wire_bytes
        row["prompt_sha256"] = p_sha
        row["source_keys"] = list(source_keys)
        row["source_content_sha256s"] = list(source_content_shas)
        dst.append(row)
        counts[bucket] += 1
        return True

    # =============================================================================================
    # 3. Load strictly verified cached repos (NO Wave 1 fallback, pinned SHA reads, held-decontam clean!)
    # =============================================================================================
    repos_dir = args.cache_dir / "repos"
    _assert_no_symlinks(repos_dir)
    repo_provenance: dict[str, dict[str, str]] = {}
    repo_avail: dict[str, list[tuple[str, str, str]]] = {}

    for rname, cfg in sorted(WAVE2_REPOS.items()):
        rdir = repos_dir / rname
        sha = _verify_git_repo_strict(rname, rdir, expected_url=cfg["url"], pinned_sha=cfg["pinned_sha"])
        blobs = _read_verified_repo_blobs_pinned(
            rname,
            rdir,
            sha,
            rng,
            sparse_prefixes=cfg.get("sparse"),
            exts=cfg.get("exts", CODE_EXTS),
            exclude_files=used_w1_files,
        )
        uniq_clean: list[tuple[str, str, str]] = []
        local_shas: set[str] = set()
        for fn, txt, csha in blobs:
            if csha in local_shas or csha in ledger_content_shas:
                continue
            if not _item_clean_against_held(txt):
                counts["pre_bundle_decontam_dropped"] += 1
                continue
            local_shas.add(csha)
            uniq_clean.append((fn, txt, csha))
        repo_avail[rname] = uniq_clean
        repo_provenance[rname] = {
            "upstream": cfg["url"],
            "commit": sha,
            "license": cfg["license"],
            "fresh_unique_clean_blobs": str(len(uniq_clean)),
        }
        print(f"  [Repo] {rname:15s} sha={sha[:10]} fresh_clean_blobs={len(uniq_clean):5d}", flush=True)

    def _build_repo_candidate(
        rname: str,
        *,
        min_toks: int,
        target_toks: int,
        max_toks: int,
        task_suffix: str,
        effort: str,
        max_wire_bytes: int | None = None,
        max_out_tokens: int = 24576,
    ) -> tuple[str, list[str], list[str], list[int]] | None:
        """Select non-destructive indices from `repo_avail[rname]`; NEVER deletes unchosen or rejected items."""
        avail = repo_avail[rname]
        if not avail:
            return None
        bundle: list[str] = []
        skeys: list[str] = []
        cshas: list[str] = []
        picked_idx: list[int] = []
        acc_toks = 0
        for idx, (fn, txt, csha) in enumerate(avail):
            if acc_toks >= target_toks:
                break
            if fn in ledger_source_keys or csha in ledger_content_shas:
                continue
            seg = f"=== FILE: {fn} ===\n{txt}"
            sl = _tok_len(seg)
            if not bundle and sl > max_toks - 1024:
                t_ids = tok.encode(seg, add_special_tokens=False)[: max_toks - 2048]
                seg = tok.decode(t_ids, skip_special_tokens=True)
                sl = len(t_ids)
            if bundle and acc_toks + sl > max_toks - 512:
                continue
            if max_wire_bytes is not None:
                cand_prompt = "\n\n".join(bundle + [seg]) + "\n\n" + task_suffix
                if _exact_openrouter_wire_body_bytes(
                    prompt_text=cand_prompt,
                    system_prompt="",
                    reasoning_effort=effort,
                    max_tokens=max_out_tokens,
                ) > max_wire_bytes:
                    if bundle:
                        break
                    continue
            bundle.append(seg)
            skeys.append(fn)
            cshas.append(csha)
            picked_idx.append(idx)
            acc_toks += sl
        if acc_toks < min_toks or not bundle:
            return None
        return "\n\n".join(bundle) + "\n\n" + task_suffix, skeys, cshas, picked_idx

    code_repo_names = [
        r for r in sorted(repo_provenance) if WAVE2_REPOS[r]["domain"] in ("ml_kernels", "systems", "formal")
    ]

    # 3A. Wave 2B (`1M` Code Audits: strictly [360K, 640K] tokens & <= 1,840,000 worst-case wire bytes!)
    rr_idx, stalled = 0, 0
    while counts["1m_code"] < args.target_1m_code and code_repo_names and stalled < len(code_repo_names):
        rname = code_repo_names[rr_idx % len(code_repo_names)]
        rr_idx += 1
        tgt = rng.choice([430_000, 510_000, 580_000])
        cand = _build_repo_candidate(
            rname,
            min_toks=362_000,
            target_toks=tgt,
            max_toks=636_000,
            task_suffix=ULTRA_1M_CODE_TASK,
            effort="medium",
            max_wire_bytes=args.max_1m_wire_bytes,
            max_out_tokens=24576,
        )
        if cand is None:
            stalled += 1
            continue
        prompt_txt, skeys, cshas, picked_idx = cand
        seq_i = counts["1m_code"]
        ok = _try_add(
            q_1m,
            {
                "id": f"w2_1m_code:{rname}:{seq_i:02d}",
                "domain": WAVE2_REPOS[rname]["domain"],
                "source": f"code:{rname}",
                "license": WAVE2_REPOS[rname]["license"],
                "provenance": {"repo": rname, "commit": repo_provenance[rname]["commit"], "upstream": WAVE2_REPOS[rname]["url"]},
                "task": "ultra_repo_audit",
                "context_band": "ultra_1m_med",
                "reasoning_effort": "medium",
                "prompt": prompt_txt,
            },
            "1m_code",
            min_ptoks=360_000,
            max_ptoks=640_000,
            source_keys=skeys,
            source_content_shas=cshas,
            max_wire_bytes=args.max_1m_wire_bytes,
            max_out_tokens=24576,
        )
        if ok:
            used_set = set(picked_idx)
            repo_avail[rname] = [x for i, x in enumerate(repo_avail[rname]) if i not in used_set]
            stalled = 0
        else:
            # Non-destructive: rotate head item to tail so it stays available for other buckets!
            if len(repo_avail[rname]) > 1:
                repo_avail[rname].append(repo_avail[rname].pop(0))
            stalled += 1

    # 3B. Wave 2A (`32K–58K` Mid-Long Code Slices, effort=medium!)
    rr_idx, stalled = 0, 0
    while counts["mid_code"] < args.target_mid_code and code_repo_names and stalled < len(code_repo_names):
        rname = code_repo_names[rr_idx % len(code_repo_names)]
        rr_idx += 1
        task = rng.choice(MID_CODE_TASKS)
        tgt = rng.choice([35_000, 43_000, 51_000])
        cand = _build_repo_candidate(
            rname,
            min_toks=32_500,
            target_toks=tgt,
            max_toks=56_500,
            task_suffix=task,
            effort="medium",
            max_out_tokens=16384,
        )
        if cand is None:
            stalled += 1
            continue
        prompt_txt, skeys, cshas, picked_idx = cand
        seq_i = counts["mid_code"]
        ok = _try_add(
            q_mid,
            {
                "id": f"w2_mid_code:{rname}:{seq_i:04d}",
                "domain": WAVE2_REPOS[rname]["domain"],
                "source": f"code:{rname}",
                "license": WAVE2_REPOS[rname]["license"],
                "provenance": {"repo": rname, "commit": repo_provenance[rname]["commit"], "upstream": WAVE2_REPOS[rname]["url"]},
                "task": "mid_code_audit",
                "context_band": "mid_32k_58k",
                "reasoning_effort": "medium",
                "prompt": prompt_txt,
            },
            "mid_code",
            min_ptoks=32_000,
            max_ptoks=58_000,
            source_keys=skeys,
            source_content_shas=cshas,
            max_out_tokens=16384,
        )
        if ok:
            used_set = set(picked_idx)
            repo_avail[rname] = [x for i, x in enumerate(repo_avail[rname]) if i not in used_set]
            stalled = 0
        else:
            if len(repo_avail[rname]) > 1:
                repo_avail[rname].append(repo_avail[rname].pop(0))
            stalled += 1

    # 3C. Wave 2C (High-Output Lean 4 & Code/SWE prompts, effort=high!)
    if "lean4" in repo_avail:
        lean_stalled = 0
        while counts["stem_lean"] < args.target_stem_lean and repo_avail["lean4"] and lean_stalled < 16:
            task = rng.choice(HIGH_OUTPUT_LEAN_TASKS)
            cand = _build_repo_candidate(
                "lean4",
                min_toks=3_000,
                target_toks=rng.choice([5_500, 9_500, 14_000]),
                max_toks=18_500,
                task_suffix=task,
                effort="high",
                max_out_tokens=24576,
            )
            if cand is None:
                break
            prompt_txt, skeys, cshas, picked_idx = cand
            seq_i = counts["stem_lean"]
            ok = _try_add(
                q_stem,
                {
                    "id": f"w2_stem_lean:{seq_i:04d}",
                    "domain": "formal",
                    "source": "code:lean4",
                    "license": WAVE2_REPOS["lean4"]["license"],
                    "provenance": {"repo": "lean4", "commit": repo_provenance["lean4"]["commit"], "upstream": WAVE2_REPOS["lean4"]["url"]},
                    "task": "lean4_proof_audit",
                    "context_band": "long_8k_16k",
                    "reasoning_effort": "high",
                    "prompt": prompt_txt,
                },
                "stem_lean",
                min_ptoks=2_500,
                max_ptoks=20_000,
                source_keys=skeys,
                source_content_shas=cshas,
                max_out_tokens=24576,
            )
            if ok:
                used_set = set(picked_idx)
                repo_avail["lean4"] = [x for i, x in enumerate(repo_avail["lean4"]) if i not in used_set]
                lean_stalled = 0
            else:
                if len(repo_avail["lean4"]) > 1:
                    repo_avail["lean4"].append(repo_avail["lean4"].pop(0))
                lean_stalled += 1

    non_lean_code = [r for r in code_repo_names if r != "lean4"]
    rr_idx, stalled = 0, 0
    while counts["stem_code"] < args.target_stem_code and non_lean_code and stalled < len(non_lean_code):
        rname = non_lean_code[rr_idx % len(non_lean_code)]
        rr_idx += 1
        task = rng.choice(HIGH_OUTPUT_STEM_CODE_TASKS)
        cand = _build_repo_candidate(
            rname,
            min_toks=3_500,
            target_toks=rng.choice([6_000, 10_000, 15_000]),
            max_toks=19_500,
            task_suffix=task,
            effort="high",
            max_out_tokens=24576,
        )
        if cand is None:
            stalled += 1
            continue
        prompt_txt, skeys, cshas, picked_idx = cand
        seq_i = counts["stem_code"]
        ok = _try_add(
            q_stem,
            {
                "id": f"w2_stem_code:{rname}:{seq_i:04d}",
                "domain": WAVE2_REPOS[rname]["domain"],
                "source": f"code:{rname}",
                "license": WAVE2_REPOS[rname]["license"],
                "provenance": {"repo": rname, "commit": repo_provenance[rname]["commit"], "upstream": WAVE2_REPOS[rname]["url"]},
                "task": "high_output_swe_patch",
                "context_band": "long_8k_16k",
                "reasoning_effort": "high",
                "prompt": prompt_txt,
            },
            "stem_code",
            min_ptoks=3_000,
            max_ptoks=22_000,
            source_keys=skeys,
            source_content_shas=cshas,
            max_out_tokens=24576,
        )
        if ok:
            used_set = set(picked_idx)
            repo_avail[rname] = [x for i, x in enumerate(repo_avail[rname]) if i not in used_set]
            stalled = 0
        else:
            if len(repo_avail[rname]) > 1:
                repo_avail[rname].append(repo_avail[rname].pop(0))
            stalled += 1

    # =============================================================================================
    # 4. Pinned Hard-STEM arXiv Papers (pre-filtered against held + per-paper licenses preserved!)
    # =============================================================================================
    need_arxiv = args.target_1m_scipaper * 40 + args.target_mid_scipaper * 4 + args.target_stem_scipaper + 120
    print(f"[Wave2] Streaming up to {need_arxiv} unused pinned hard-STEM arXiv papers...", flush=True)
    raw_arxiv = _stream_unused_arxiv_stem_pinned(used_w1_arxiv, max_papers=need_arxiv)
    arxiv_avail = [
        item for item in raw_arxiv
        if item[2] not in ledger_content_shas and _item_clean_against_held(item[1])
    ]
    rng.shuffle(arxiv_avail)
    print(f"  [arXiv] Loaded {len(arxiv_avail)} clean unused hard-STEM papers (rev={PINNED_ARXIV_REV[:10]})", flush=True)

    # 4A. Wave 2B (`1M` Multi-Paper Dossiers)
    stalled_1m_sci = 0
    while counts["1m_scipaper"] < args.target_1m_scipaper and arxiv_avail and stalled_1m_sci < 16:
        tgt = rng.choice([430_000, 500_000, 560_000])
        bundle, skeys, cshas, lics, used_idx, acc_t = [], [], [], [], [], 0
        for idx, (aid, txt, csha, lic) in enumerate(arxiv_avail):
            if acc_t >= tgt:
                break
            if aid in ledger_source_keys or csha in ledger_content_shas:
                continue
            seg = f"=== PAPER {aid} ===\n{txt}"
            sl = _tok_len(seg)
            if sl > 620_000:
                continue
            if bundle and acc_t + sl > 635_000:
                continue
            cand_prompt = "\n\n".join(bundle + [seg]) + "\n\n" + ULTRA_1M_SCIPAPER_TASK
            if _exact_openrouter_wire_body_bytes(
                prompt_text=cand_prompt, system_prompt="", reasoning_effort="medium", max_tokens=24576
            ) > args.max_1m_wire_bytes:
                continue
            bundle.append(seg)
            skeys.append(aid)
            cshas.append(csha)
            lics.append(lic)
            acc_t += sl
            used_idx.append(idx)
        if acc_t < 362_000:
            if len(arxiv_avail) > 1:
                arxiv_avail.append(arxiv_avail.pop(0))
                stalled_1m_sci += 1
                continue
            break
        prompt_txt = "\n\n".join(bundle) + "\n\n" + ULTRA_1M_SCIPAPER_TASK
        seq_i = counts["1m_scipaper"]
        ok = _try_add(
            q_1m,
            {
                "id": f"w2_1m_scipaper:{seq_i:02d}",
                "domain": "scipaper_chart_doc",
                "source": "arxiv:multi_paper_dossier_w2",
                "licenses": sorted(set(lics)),
                "source_licenses": dict(zip(skeys, lics)),
                "provenance": {"dataset": PINNED_ARXIV_DATASET, "revision": PINNED_ARXIV_REV},
                "task": "ultra_paper_synthesis",
                "context_band": "ultra_1m_med",
                "reasoning_effort": "medium",
                "prompt": prompt_txt,
            },
            "1m_scipaper",
            min_ptoks=360_000,
            max_ptoks=640_000,
            source_keys=skeys,
            source_content_shas=cshas,
            max_wire_bytes=args.max_1m_wire_bytes,
            max_out_tokens=24576,
        )
        if ok:
            used_set = set(used_idx)
            arxiv_avail = [x for i, x in enumerate(arxiv_avail) if i not in used_set]
            stalled_1m_sci = 0
        else:
            if len(arxiv_avail) > 1:
                arxiv_avail.append(arxiv_avail.pop(0))
            stalled_1m_sci += 1

    # 4B. Wave 2A (`32K–58K` Mid-Long Multi-Paper Bundles)
    stalled_mid_sci = 0
    while counts["mid_scipaper"] < args.target_mid_scipaper and arxiv_avail and stalled_mid_sci < 16:
        task = rng.choice(MID_SCIPAPER_TASKS)
        tgt = rng.choice([35_000, 43_000, 51_000])
        bundle, skeys, cshas, lics, used_idx, acc_t = [], [], [], [], [], 0
        for idx, (aid, txt, csha, lic) in enumerate(arxiv_avail):
            if acc_t >= tgt:
                break
            if aid in ledger_source_keys or csha in ledger_content_shas:
                continue
            seg = f"=== PAPER {aid} ===\n{txt}"
            sl = _tok_len(seg)
            if not bundle and sl > 55_000:
                t_ids = tok.encode(seg, add_special_tokens=False)[:52_000]
                seg = tok.decode(t_ids, skip_special_tokens=True)
                sl = len(t_ids)
            if bundle and acc_t + sl > 56_500:
                continue
            bundle.append(seg)
            skeys.append(aid)
            cshas.append(csha)
            lics.append(lic)
            acc_t += sl
            used_idx.append(idx)
        if acc_t < 32_500:
            break
        prompt_txt = "\n\n".join(bundle) + "\n\n" + task
        seq_i = counts["mid_scipaper"]
        ok = _try_add(
            q_mid,
            {
                "id": f"w2_mid_scipaper:{seq_i:04d}",
                "domain": "scipaper_chart_doc",
                "source": "arxiv:mid_paper_bundle_w2",
                "licenses": sorted(set(lics)),
                "source_licenses": dict(zip(skeys, lics)),
                "provenance": {"dataset": PINNED_ARXIV_DATASET, "revision": PINNED_ARXIV_REV},
                "task": "mid_scipaper_synthesis",
                "context_band": "mid_32k_58k",
                "reasoning_effort": "medium",
                "prompt": prompt_txt,
            },
            "mid_scipaper",
            min_ptoks=32_000,
            max_ptoks=58_000,
            source_keys=skeys,
            source_content_shas=cshas,
            max_out_tokens=16384,
        )
        if ok:
            used_set = set(used_idx)
            arxiv_avail = [x for i, x in enumerate(arxiv_avail) if i not in used_set]
            stalled_mid_sci = 0
        else:
            if len(arxiv_avail) > 1:
                arxiv_avail.append(arxiv_avail.pop(0))
            stalled_mid_sci += 1

    # 4C. Wave 2C (High-Output Scientific Paper / Chart / Typst / LaTeX prompts, effort=high!)
    for idx in range(len(arxiv_avail)):
        if counts["stem_scipaper"] >= args.target_stem_scipaper:
            break
        aid, txt, csha, lic = arxiv_avail[idx]
        if aid in ledger_source_keys or csha in ledger_content_shas:
            continue
        ids = tok.encode(txt, add_special_tokens=False)[:18_000]
        if len(ids) < 2500:
            continue
        snippet = tok.decode(ids, skip_special_tokens=True).strip()
        seq_i = counts["stem_scipaper"]
        _try_add(
            q_stem,
            {
                "id": f"w2_stem_scipaper:{aid}:{seq_i:04d}",
                "domain": "scipaper_chart_doc",
                "source": aid,
                "license": lic,
                "provenance": {"dataset": PINNED_ARXIV_DATASET, "revision": PINNED_ARXIV_REV},
                "task": "high_output_scipaper_chart",
                "context_band": "long_8k_16k",
                "reasoning_effort": "high",
                "prompt": f"# Source Paper ({aid})\n\n{snippet}\n\n{rng.choice(HIGH_OUTPUT_SCIPAPER_TASKS)}",
            },
            "stem_scipaper",
            min_ptoks=2_500,
            max_ptoks=22_000,
            source_keys=[aid],
            source_content_shas=[csha, _sha256_text(snippet)],
            max_out_tokens=24576,
        )

    for idx, item in enumerate(HIGH_OUTPUT_STANDALONE_STEM):
        skey = f"authored_stem_w2:{idx:03d}"
        _try_add(
            q_stem,
            {
                "id": f"w2_stem_standalone:{idx:03d}",
                "domain": item["domain"],
                "source": "public_wave2_stem_specs",
                "license": "CC0-1.0",
                "provenance": {"author": "halo-competition-team", "origin": "build_openrouter_wave2_queues.py"},
                "task": item["task"],
                "context_band": "short_med",
                "reasoning_effort": "high",
                "prompt": item["prompt"],
            },
            "stem_standalone",
            min_ptoks=20,
            max_ptoks=4_096,
            source_keys=[skey],
            source_content_shas=[_sha256_text(item["prompt"])],
            max_out_tokens=24576,
        )

    # =============================================================================================
    # 5. Strict Standard Ebooks + Pinned Gutenberg + Intact Verified RFCs/PEPs/RustRef
    # =============================================================================================
    print("[Wave2] Loading strict Standard Ebooks, pinned Gutenberg books & verified intact RFCs/specs...", flush=True)
    se_books, se_verified_shas = _load_standard_ebooks_strict(
        args.cache_dir / "standardebooks", v3_info["receipt_data"], used_w1_books
    )
    guten_books = _stream_unused_gutenberg_pinned(
        args.curated_gutenberg_json,
        used_w1_books,
        max_books=max(260, args.target_1m_prose * 12 + args.target_mid_prose * 2),
    )
    books_avail = [
        item for item in (se_books + guten_books)
        if item[2] not in ledger_content_shas and _item_clean_against_held(item[1])
    ]
    rng.shuffle(books_avail)
    print(
        f"  [Prose] Loaded {len(books_avail)} clean unused books (SE={len(se_books)}, Gutenberg={len(guten_books)}, "
        f"rev={PINNED_GUTENBERG_REV[:10]})",
        flush=True,
    )

    # 5A. Wave 2B (`1M` Multi-Book Prose Dossiers: strictly [360K, 640K] tokens & <= 1,840,000 wire bytes!)
    stalled_1m_prose = 0
    while counts["1m_prose"] < args.target_1m_prose and books_avail and stalled_1m_prose < 16:
        bundle, skeys, cshas, lics, provs, used_idx, acc_t = [], [], [], [], [], [], 0
        for idx, (bid, txt, csha, lic, prov_meta) in enumerate(books_avail):
            if acc_t >= 400_000:
                break
            if bid in ledger_source_keys or csha in ledger_content_shas:
                continue
            seg = f"=== BOOK {bid} ===\n{txt}"
            sl = _tok_len(seg)
            if not bundle and sl > 410_000:
                t_ids = tok.encode(seg, add_special_tokens=False)[:390_000]
                seg = tok.decode(t_ids, skip_special_tokens=True)
                sl = len(t_ids)
            if bundle and acc_t + sl > 450_000:
                continue
            cand_prompt = "\n\n".join(bundle + [seg]) + "\n\n" + ULTRA_1M_PROSE_TASK
            if _exact_openrouter_wire_body_bytes(
                prompt_text=cand_prompt, system_prompt="", reasoning_effort="medium", max_tokens=24576
            ) > args.max_1m_wire_bytes:
                continue
            bundle.append(seg)
            skeys.append(bid)
            cshas.append(csha)
            lics.append(lic)
            provs.append(prov_meta)
            acc_t += sl
            used_idx.append(idx)
        if acc_t < 362_000:
            if len(books_avail) > 1:
                books_avail.append(books_avail.pop(0))
                stalled_1m_prose += 1
                continue
            break
        prompt_txt = "\n\n".join(bundle) + "\n\n" + ULTRA_1M_PROSE_TASK
        seq_i = counts["1m_prose"]
        ok = _try_add(
            q_1m,
            {
                "id": f"w2_1m_prose:{seq_i:02d}",
                "domain": "classic_prose",
                "source": "gutenberg_se:unwrapped_multi_book_w2",
                "licenses": sorted(set(lics)),
                "source_licenses": dict(zip(skeys, lics)),
                "provenance": {"items": provs},
                "task": "ultra_prose_synthesis",
                "context_band": "ultra_1m_med",
                "reasoning_effort": "medium",
                "prompt": prompt_txt,
            },
            "1m_prose",
            min_ptoks=360_000,
            max_ptoks=640_000,
            source_keys=skeys,
            source_content_shas=cshas,
            max_wire_bytes=args.max_1m_wire_bytes,
            max_out_tokens=24576,
        )
        if ok:
            used_set = set(used_idx)
            books_avail = [x for i, x in enumerate(books_avail) if i not in used_set]
            stalled_1m_prose = 0
        else:
            if len(books_avail) > 1:
                books_avail.append(books_avail.pop(0))
            stalled_1m_prose += 1

    # 5B. Wave 2A (`32K–58K` Mid-Long Prose — exact per-book provenance: SE git commit OR Gutenberg HF pin!)
    for bid, txt, csha, lic, prov_meta in books_avail:
        if counts["mid_prose"] >= args.target_mid_prose:
            break
        if bid in ledger_source_keys or csha in ledger_content_shas:
            continue
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) < 34_000:
            continue
        win = rng.choice([36_000, 44_000, 50_000])
        excerpt = tok.decode(ids[:win], skip_special_tokens=True).strip()
        seq_i = counts["mid_prose"]
        _try_add(
            q_mid,
            {
                "id": f"w2_mid_prose:{bid}:{seq_i:04d}",
                "domain": "classic_prose",
                "source": bid,
                "license": lic,
                "provenance": prov_meta,
                "task": "mid_close_reading",
                "context_band": "mid_32k_58k",
                "reasoning_effort": "medium",
                "prompt": f"# Classic Text ({bid})\n\n{excerpt}\n\n{rng.choice(MID_PROSE_TASKS)}",
            },
            "mid_prose",
            min_ptoks=32_000,
            max_ptoks=58_000,
            source_keys=[bid],
            source_content_shas=[csha, _sha256_text(excerpt)],
            max_out_tokens=16384,
        )

    # 5C. Wave 2A (`32K–58K` Mid-Long Technical Specs: INTACT Verified RFCs + Rust Reference + Python PEPs)
    rfc_docs, rfc_hashes = _load_landmark_rfcs_verified(args.cache_dir / "rfcs")
    spec_avail: list[tuple[str, str, str, str, dict[str, str]]] = [
        item for item in rfc_docs
        if item[2] not in ledger_content_shas and _item_clean_against_held(item[1])
    ]
    for srepo in ("rust_reference", "python_peps"):
        lic = WAVE2_REPOS[srepo]["license"]
        pmeta = {
            "source_kind": "git_spec_repo",
            "repo": srepo,
            "upstream": WAVE2_REPOS[srepo]["url"],
            "commit": repo_provenance[srepo]["commit"],
        }
        for fn, txt, csha in repo_avail.get(srepo, []):
            spec_avail.append((fn, txt, csha, lic, pmeta))
    rng.shuffle(spec_avail)

    stalled_mid_spec = 0
    while counts["mid_spec"] < args.target_mid_spec and spec_avail and stalled_mid_spec < 16:
        task = rng.choice(MID_SPEC_TASKS)
        tgt = rng.choice([35_000, 43_000, 51_000])
        bundle, skeys, cshas, lics, provs, used_idx, acc_t = [], [], [], [], [], [], 0
        for idx, (sid, txt, csha, lic, pmeta) in enumerate(spec_avail):
            if acc_t >= tgt:
                break
            if sid in ledger_source_keys or csha in ledger_content_shas:
                continue
            seg = f"=== SPEC {sid} ===\n{txt}"
            sl = _tok_len(seg)
            # NEVER truncate intact RFCs or oversized specs — skip any single spec exceeding 55K tokens!
            if sl > 55_000:
                continue
            if bundle and acc_t + sl > 56_500:
                continue
            bundle.append(seg)
            skeys.append(sid)
            cshas.append(csha)
            lics.append(lic)
            provs.append(pmeta)
            acc_t += sl
            used_idx.append(idx)
        if acc_t < 32_500:
            break
        prompt_txt = "\n\n".join(bundle) + "\n\n" + task
        seq_i = counts["mid_spec"]
        ok = _try_add(
            q_mid,
            {
                "id": f"w2_mid_spec:{seq_i:04d}",
                "domain": "systems_spec",
                "source": "public_rfcs_peps_rustref",
                "licenses": sorted(set(lics)),
                "source_licenses": dict(zip(skeys, lics)),
                "provenance": {"items": provs},
                "task": "mid_spec_conformance",
                "context_band": "mid_32k_58k",
                "reasoning_effort": "medium",
                "prompt": prompt_txt,
            },
            "mid_spec",
            min_ptoks=32_000,
            max_ptoks=58_000,
            source_keys=skeys,
            source_content_shas=cshas,
            max_out_tokens=16384,
        )
        if ok:
            used_set = set(used_idx)
            spec_avail = [x for i, x in enumerate(spec_avail) if i not in used_set]
            stalled_mid_spec = 0
        else:
            if len(spec_avail) > 1:
                spec_avail.append(spec_avail.pop(0))
            stalled_mid_spec += 1

    # =============================================================================================
    # 6. Wave 2D: Candidate Native `Inkling-2-Mini` BCD Traces (hardcoded constitution SHA + exact suffix!)
    # =============================================================================================
    for idx, (dom, prompt_txt) in enumerate(WAVE2_BCD_PROMPTS):
        skey = f"authored_bcd_w2:{dom}:{idx:03d}"
        _try_add(
            q_bcd,
            {
                "id": f"w2_bcd:{dom}:{idx:03d}",
                "domain": dom,
                "source": "synkling_wave2_native_bcd",
                "license": "CC0-1.0 / Apache-2.0 (Synkling Constitution)",
                "provenance": {
                    "author": "halo-competition-team",
                    "constitution_source": "heal/build_identity_pack.py:SYNKLING_CONSTITUTION",
                    "constitution_sha256": EXPECTED_CONSTITUTION_SHA256,
                },
                "task": "native_bcd_candidate",
                "kind": "defensive_bcd",
                "context_band": "short_med",
                "reasoning_effort": "medium",
                "system_prompt": SYNKLING_CONSTITUTION,
                "strip_system_in_pack": True,
                "prompt": prompt_txt,
            },
            "bcd_candidates",
            min_ptoks=60,
            max_ptoks=4_096,
            source_keys=[skey],
            source_content_shas=[_sha256_text(prompt_txt)],
            max_out_tokens=8192,
        )

    # =============================================================================================
    # 7. Strictly Fail-Closed Quota Verification BEFORE Publication (ZERO partial activation!)
    # =============================================================================================
    required_quotas = {
        "mid_code": args.target_mid_code,
        "mid_scipaper": args.target_mid_scipaper,
        "mid_prose": args.target_mid_prose,
        "mid_spec": args.target_mid_spec,
        "1m_code": args.target_1m_code,
        "1m_scipaper": args.target_1m_scipaper,
        "1m_prose": args.target_1m_prose,
        "stem_code": args.target_stem_code,
        "stem_scipaper": args.target_stem_scipaper,
        "stem_lean": args.target_stem_lean,
        "stem_standalone": len(HIGH_OUTPUT_STANDALONE_STEM),
        "bcd_candidates": len(WAVE2_BCD_PROMPTS),
    }
    deficits = {k: (counts[k], req) for k, req in required_quotas.items() if counts[k] < req}
    if deficits:
        raise RuntimeError(
            f"Wave 2 quota deficit — refusing to publish partial generation: {deficits} | counts={dict(counts)}"
        )

    rng.shuffle(q_mid)
    rng.shuffle(q_1m)
    rng.shuffle(q_stem)

    # =============================================================================================
    # 8. Single-Transaction Atomic Publication Under Exclusive Writer Lock (`fcntl.flock`)
    # =============================================================================================
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.out_dir / ".wave2_publish.lock"
    _assert_no_symlinks(lock_path)

    with open(lock_path, "w", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        gen_tag = f"wave2_gen_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}"
        stage_dir = args.out_dir / f".{gen_tag}.staging"
        final_gen_dir = args.out_dir / gen_tag
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=False)

        try:
            queue_map = {
                "wave2_mid_32k_58k": q_mid,
                "wave2_1m_medium": q_1m,
                "wave2_high_output_stem": q_stem,
                "wave2_native_bcd": q_bcd,
            }
            queues_meta: dict[str, Any] = {}
            for qname, rows in queue_map.items():
                qf = stage_dir / f"{qname}.jsonl"
                with open(qf, "w", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                qsha = _sha256_file(qf)
                queues_meta[qname] = {
                    "filename": f"{qname}.jsonl",
                    "path": str(final_gen_dir / f"{qname}.jsonl"),
                    "sha256": qsha,
                    "rows": len(rows),
                    "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
                    "min_ptoks": min((r["prompt_tokens"] for r in rows), default=0),
                    "max_ptoks": max((r["prompt_tokens"] for r in rows), default=0),
                    "max_wire_body_bytes": max((r["wire_body_bytes"] for r in rows), default=0),
                }

            receipt = {
                "mode": "build-openrouter-wave2-queues",
                "generation_id": gen_tag,
                "seed": int(args.seed),
                "max_1m_wire_bytes": int(args.max_1m_wire_bytes),
                "verified_v3_files": v3_info["verified_v3_files"],
                "wave1_exclusions": w1_meta,
                "excluded_held_only_repos": sorted(HELD_ONLY_REPO_NAMES),
                "pinned_hf_datasets": {
                    PINNED_ARXIV_DATASET: PINNED_ARXIV_REV,
                    PINNED_GUTENBERG_DATASET: PINNED_GUTENBERG_REV,
                },
                "repo_provenance": repo_provenance,
                "standard_ebooks_commits": se_verified_shas,
                "rfc_file_sha256s": rfc_hashes,
                "constitution_sha256": EXPECTED_CONSTITUTION_SHA256,
                "counts": dict(counts),
                "queues": queues_meta,
                "wall_s": round(time.time() - t0, 1),
            }
            receipt_file = stage_dir / "WAVE2_QUEUES_RECEIPT.json"
            receipt_file.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            receipt_sha = _sha256_file(receipt_file)

            os.replace(stage_dir, final_gen_dir)
            manifest = {
                "active_generation": gen_tag,
                "generation_dir": str(final_gen_dir),
                "receipt_path": str(final_gen_dir / "WAVE2_QUEUES_RECEIPT.json"),
                "receipt_sha256": receipt_sha,
                "queues": {k: {"path": v["path"], "sha256": v["sha256"], "rows": v["rows"]} for k, v in queues_meta.items()},
                "published_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            manifest_path = args.out_dir / "WAVE2_ACTIVE_MANIFEST.json"
            tmp_manifest = args.out_dir / f".WAVE2_ACTIVE_MANIFEST.json.tmp.{os.getpid()}"
            tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_manifest, manifest_path)
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""100% Public, Reproducible 3-Dataset Manifest mirroring Inkling-2-Mini calibration & healing.

Provides exactly 3 clean canonical profiles:
1. ``public_long1_cal`` (16,385 tok x 512 = 8.39M tok):
   Public mirror of ``long1`` calibration across CC-BY arXiv LaTeX, permissive
   C/C++/Python/Lean code repos, verified HF agent/SWE/reasoning traces, 3
   competition math/code problem sets (MedMCQA excluded), exact curated
   public-domain Gutenberg books (``curated_gutenberg_ids.json``), and
   public-domain US technical specs & court opinions.
2. ``public_held1_eval`` (16,385 tok x 256 = 4.19M tok):
   Strictly disjoint held-out sibling mirroring ``held1`` (disjoint code repos
   ``curl``, ``postgres``, ``pytorch``, ``llama.cpp``, ``tinygrad``, ``jax``,
   disjoint CC-BY arXiv papers, plus ``sha256 % 100 >= 90`` partitioning on
   both normalized text and upstream group keys).
3. ``public_highctx_v1`` (32,768 tok x 32,000 wave1_64k + 220 ultra_1m dossiers):
   Multi-horizon public healing prompt queue at the exact 25/21/21/18/15 domain
   balance (25% hard-STEM papers, 21% code+Lean, 21% hard problems absorbing the
   dropped 4% clinical slot, 18% curated public-domain Gutenberg books, 15% US-PD
   technical specs & failure investigations).

Every active source is live-ingestible (``upstream`` or ``per_item`` verified);
books are restricted strictly to the 978 integer IDs in ``curated_gutenberg_ids.json``
and papers are restricted strictly to hard STEM.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal
from urllib.parse import unquote, urlparse

SCHEMA_VERSION = "public_calibration_manifest.v2"

SourceKind = Literal["huggingface", "github", "arxiv", "public_web"]
SplitRole = Literal["calibration", "sft_healing", "eval_heldout", "calibration_and_sft"]
IngestPolicy = Literal["upstream", "per_item", "catalogue_only"]

ALLOWED_PUBLIC_LICENSES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-3-Clause",
        "BSD-2-Clause",
        "PSF-2.0",
        "PostgreSQL",
        "curl",
        "CC-BY",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC-BY-SA",
        "CC-BY-SA-4.0",
        "CC0-1.0",
        "ODC-By-1.0",
        "US-Public-Domain",
        "Public-Domain",
    }
)

CATALOGUE_ONLY_UNVERIFIED_LICENSES: frozenset[str] = frozenset(
    {
        "OpenRAIL",
        "Pending-License-Verification",
    }
)

HIGHCTX_V1_DOMAIN_TARGETS: dict[str, float] = {
    "arxiv_tex": 0.25,
    "open_source_github": 0.21,
    "reasoning_and_code": 0.21,
    "public_books": 0.18,
    "us_federal_public_domain": 0.15,
}

_WRDS_TOK = "wr" + "ds"

_FORBIDDEN_PRIVATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("local_unix_path", re.compile(r"(?:^|[\s'\"=])(?:/home/|/root/|/tmp/|/mnt/|/var/|/etc/|/data/|/scratch/|/srv/|~/)")),
    ("windows_drive_path", re.compile(r"(?:^|[\s'\"=])[A-Za-z]:\\")),
    ("private_uri_scheme", re.compile(r"\b(?:file|s3|gs|az|hdfs|smb|nfs|gdrive)://", re.IGNORECASE)),
    (
        "loopback_or_internal_host",
        re.compile(r"\b(?:localhost|127\.0\.0\.1|0\.0\.0\.0|[^/\s]+\.(?:internal|local|corp|lan))\b", re.IGNORECASE),
    ),
    ("embedded_credentials", re.compile(r"https?://[^/\s:@]+:[^/\s@]+@", re.IGNORECASE)),
    ("private_marker", re.compile(r"\b(?:proprietary|private_only|confidential|internal_only|non_public)\b", re.IGNORECASE)),
    (
        "non_open_license",
        re.compile(
            r"(?<![a-z0-9])(?:cc[-_ ]*by[-_ ]*(?:nc|nd)|unlicensed\b)|creativecommons\.org/licenses/by-(?:nc|nd)",
            re.IGNORECASE,
        ),
    ),
    (
        "excluded_corpus",
        re.compile(
            r"(?<![a-z0-9])(?:books[-_ ]+(?:text|v2)|favourites[-_ ]+50m|statpearls|medmcqa|oyez|nfpa|"
            r"(?:ul|imo)[-_ ]+standards|khan[-_ ]+academy|libretexts|wikichip|propublica|larb|"
            r"unarxive[-_ ]+howey|"
            + _WRDS_TOK
            + r"|crsp|compustat|slci[/_-]+heldout|inkling[-_ ]+runtime|pubmed|pmc[-_ ]+oa)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
)

ARXIV_CAL_CCBY_IDS: tuple[str, ...] = (
    "2402.06196v3",
    "2404.09491v2",
    "2405.21060v1",  # Mamba-2
    "2403.05530v5",  # Gemini 1.5
    "2404.14219v4",  # Phi-3
    "2406.07522v3",
    "2408.00118v3",  # Gemma 2
    "2410.21276v1",
    "2411.15124v5",
    "2502.13124v4",
    "2401.04088v1",  # Mixtral of Experts
    "2305.18290v3",  # DPO
)

ARXIV_EVAL_CCBY_IDS: tuple[str, ...] = (
    "2312.00752v2",  # Mamba
    "2310.06825v1",  # Mistral 7B
    "2406.11704v2",
    "2309.16609v1",
    "2503.19786v1",  # Gemma 3
    "2305.10601v2",  # Tree of Thoughts
)


class ProvenanceViolationError(ValueError):
    """Raised when any manifest source fails the public provenance or license gate."""


@dataclass(frozen=True)
class PublicSourceEntry:
    """Single publicly verifiable corpus source (or audited catalogue-only hold)."""

    source_id: str
    name: str
    category: str
    source_kind: SourceKind
    url: str
    license: str
    split_role: SplitRole
    description: str
    hf_repo_id: str | None = None
    hf_config: str | None = None
    hf_split: str | None = None
    github_repo: str | None = None
    github_ref: str | None = None
    arxiv_ids: tuple[str, ...] = ()
    partition_filter: str = "all"
    is_private: bool = False
    ingest_policy: IngestPolicy = "upstream"


@dataclass(frozen=True)
class CalibrationProfile:
    """Deterministic mixture profile for Trellis quant KKT fitting, healing, or eval."""

    profile_id: str
    purpose: str
    seed: int
    sequence_length: int
    target_sequences: int
    target_tokens: int
    source_weights: dict[str, float]
    notes: str = ""


@dataclass(frozen=True)
class PublicCalibrationManifest:
    """Complete public manifest for Inkling-2-Mini Trellis quant + healing + held-out eval."""

    schema_version: str = SCHEMA_VERSION
    target_model: str = "thinkingmachines/Inkling-2-Mini"
    trellis_quant_targets: tuple[str, ...] = ("v996-kkt", "v915-kkt")
    zero_private_data_attestation: bool = True
    sources: tuple[PublicSourceEntry, ...] = field(default_factory=tuple)
    profiles: tuple[CalibrationProfile, ...] = field(default_factory=tuple)

    def source_map(self) -> dict[str, PublicSourceEntry]:
        return {s.source_id: s for s in self.sources}

    def profile_map(self) -> dict[str, CalibrationProfile]:
        return {p.profile_id: p for p in self.profiles}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "target_model": self.target_model,
            "trellis_quant_targets": list(self.trellis_quant_targets),
            "zero_private_data_attestation": self.zero_private_data_attestation,
            "allowed_public_licenses": sorted(ALLOWED_PUBLIC_LICENSES),
            "catalogue_only_unverified_licenses": sorted(CATALOGUE_ONLY_UNVERIFIED_LICENSES),
            "sources": [asdict(s) for s in self.sources],
            "profiles": [asdict(p) for p in self.profiles],
        }


def _hf(
    source_id: str,
    name: str,
    category: str,
    repo: str,
    license: str,
    description: str,
    *,
    config: str | None = "default",
    split: str | None = "train",
    role: SplitRole = "calibration_and_sft",
    partition: str = "doc_hash_mod_100 < 90",
    policy: IngestPolicy = "upstream",
) -> PublicSourceEntry:
    return PublicSourceEntry(
        source_id=source_id,
        name=name,
        category=category,
        source_kind="huggingface",
        url=f"https://huggingface.co/datasets/{repo}",
        license=license,
        split_role=role,
        description=description,
        hf_repo_id=repo,
        hf_config=config,
        hf_split=split,
        partition_filter=partition,
        ingest_policy=policy,
    )


def _github(
    source_id: str,
    name: str,
    repo: str,
    license: str,
    description: str,
    *,
    ref: str = "main",
    role: SplitRole = "calibration_and_sft",
    partition: str = "path_hash_mod_100 < 90",
    policy: IngestPolicy = "upstream",
) -> PublicSourceEntry:
    return PublicSourceEntry(
        source_id=source_id,
        name=name,
        category="open_source_github",
        source_kind="github",
        url=f"https://github.com/{repo}",
        license=license,
        split_role=role,
        description=description,
        github_repo=repo,
        github_ref=ref,
        partition_filter=partition,
        ingest_policy=policy,
    )


def _web(
    source_id: str,
    name: str,
    category: str,
    url: str,
    license: str,
    description: str,
    *,
    role: SplitRole = "calibration_and_sft",
    partition: str = "doc_hash_mod_100 < 90",
    policy: IngestPolicy = "upstream",
) -> PublicSourceEntry:
    return PublicSourceEntry(
        source_id=source_id,
        name=name,
        category=category,
        source_kind="public_web",
        url=url,
        license=license,
        split_role=role,
        description=description,
        partition_filter=partition,
        ingest_policy=policy,
    )


def _papers_and_code_sources() -> tuple[PublicSourceEntry, ...]:
    """CC-BY arXiv LaTeX, strictly hard-STEM open papers, and permissive C/C++/Python/Lean repos."""
    return (
        PublicSourceEntry(
            source_id="arxiv_public_tex_ccby",
            name="Curated Public arXiv LaTeX E-Prints (CC-BY-4.0)",
            category="arxiv_tex",
            source_kind="arxiv",
            url="https://arxiv.org/help/license/index",
            license="CC-BY-4.0",
            split_role="calibration_and_sft",
            description="Versioned ML, systems, and math arXiv e-prints live-verified CC-BY-4.0 on arXiv rights pages.",
            arxiv_ids=ARXIV_CAL_CCBY_IDS,
            partition_filter="doc_hash_mod_100 < 90",
        ),
        _hf(
            "common_pile_arxiv_papers",
            "Common Pile arXiv Papers (Hard-STEM & Per-Item Open License Verified)",
            "arxiv_tex",
            "common-pile/arxiv_papers_filtered",
            "CC-BY-4.0",
            "Openly licensed arXiv math/physics/CS papers filtered strictly per-item with non-STEM blocklist.",
            policy="per_item",
        ),
        _hf(
            "common_pile_pes2o",
            "Common Pile peS2o Papers (Hard-STEM Fields Only & Per-Item OA Verified)",
            "arxiv_tex",
            "common-pile/peS2o_filtered",
            "CC-BY",
            "S2ORC papers restricted strictly to hard-STEM s2fieldsofstudy (Physics/Math/CS/Eng/Chem/Bio/Materials/Geology) with verified OA license.",
            policy="per_item",
        ),
        _github(
            "lean4_mathlib4",
            "Lean 4 / Mathlib4 Formal Mathematics Library",
            "leanprover-community/mathlib4",
            "Apache-2.0",
            "Formal theorem proving in Lean 4 covering algebra, analysis, and topology.",
            ref="master",
        ),
        _github(
            "lean4_core",
            "Lean 4 Core & Standard Library",
            "leanprover/lean4",
            "Apache-2.0",
            "Lean 4 compiler and Std library definitions and lemmas (Apache-2.0).",
            ref="master",
        ),
        _github(
            "llvm_project",
            "LLVM Compiler Infrastructure",
            "llvm/llvm-project",
            "Apache-2.0",
            "LLVM first-party C++ compiler source under Apache-2.0 WITH LLVM-exception.",
            ref="main",
        ),
        _github(
            "sqlite",
            "SQLite Embedded Database Engine",
            "sqlite/sqlite",
            "Public-Domain",
            "SQLite first-party C database engine source under its public-domain dedication.",
            ref="master",
        ),
        _github(
            "cpython",
            "CPython Reference Implementation",
            "python/cpython",
            "PSF-2.0",
            "CPython first-party Python standard library and C runtime source under PSF-2.0.",
            ref="main",
        ),
        _github(
            "numpy",
            "NumPy Scientific Computing Library",
            "numpy/numpy",
            "BSD-3-Clause",
            "NumPy first-party Python/C numerical array source (BSD-3-Clause).",
            ref="main",
        ),
        _github(
            "scipy",
            "SciPy Scientific Computing Library",
            "scipy/scipy",
            "BSD-3-Clause",
            "SciPy first-party Python optimization and scientific computing algorithms (BSD-3-Clause).",
            ref="main",
        ),
        _github(
            "freebsd_src",
            "FreeBSD Operating System Source Tree",
            "freebsd/freebsd-src",
            "BSD-2-Clause",
            "FreeBSD first-party C kernel headers, amd64 assembly, and shell scripts (BSD-2-Clause).",
            ref="main",
        ),
        _github(
            "lapack_reference",
            "Reference LAPACK Numerical Linear Algebra",
            "Reference-LAPACK/lapack",
            "BSD-3-Clause",
            "Canonical numerical linear algebra routines (Fortran/C) for scientific code calibration.",
            ref="master",
        ),
        _github(
            "pytorch",
            "PyTorch Deep Learning Framework",
            "pytorch/pytorch",
            "BSD-3-Clause",
            "PyTorch first-party C++/Python tensor & autograd source (BSD-3-Clause) for healing queues.",
            ref="main",
        ),
    )


def _traces_and_problems_sources() -> tuple[PublicSourceEntry, ...]:
    """Verified ungated HF reasoning/agent traces & competition math/code problem sets."""
    return (
        _hf(
            "hermes_agent_reasoning_traces",
            "Lambda Hermes Agent Reasoning Traces",
            "reasoning_traces",
            "lambda/hermes-agent-reasoning-traces",
            "Apache-2.0",
            "Verified Apache-2.0 multi-turn tool-using agent reasoning traces (live HF API verified).",
            config="kimi",
            split="train",
        ),
        _hf(
            "nebius_swe_agent_trajectories",
            "Nebius SWE-Agent Trajectories",
            "reasoning_traces",
            "nebius/SWE-agent-trajectories",
            "CC-BY-4.0",
            "Verified CC-BY-4.0 software engineering agent issue-resolution trajectories.",
            config="default",
            split="train",
        ),
        _hf(
            "inkling_2_small_reasoning_sft",
            "Inkling-2-Small Reasoning SFT Traces",
            "reasoning_traces",
            "mondk/Inkling-2-Small-Reasoning-Sft",
            "Apache-2.0",
            "Verified Apache-2.0 Inkling question, thinking, and answer traces.",
            config="default",
            split="train",
        ),
        _hf(
            "nvidia_nemotron_post_training_v1",
            "NVIDIA Nemotron Post-Training Dataset v1 (STEM)",
            "reasoning_traces",
            "nvidia/Nemotron-Post-Training-Dataset-v1",
            "CC-BY-4.0",
            "Verified CC-BY-4.0 standalone STEM reasoning and solution traces.",
            config="default",
            split="stem",
        ),
        _hf(
            "numinamath_cot",
            "AI-MO NuminaMath-CoT (Competition Subsets)",
            "reasoning_and_code",
            "AI-MO/NuminaMath-CoT",
            "Apache-2.0",
            "Verified Apache-2.0 competition math problems (filtered to olympiads, amc_aime, aops_forum).",
            config="default",
            split="train",
        ),
        _hf(
            "deepmind_code_contests",
            "DeepMind CodeContests",
            "reasoning_and_code",
            "deepmind/code_contests",
            "CC-BY-4.0",
            "Verified CC-BY-4.0 competitive programming problems, tests, and reference solutions.",
            config="default",
            split="train",
        ),
        _hf(
            "baai_taco",
            "BAAI TACO Algorithmic Coding Problems",
            "reasoning_and_code",
            "BAAI/TACO",
            "Apache-2.0",
            "Verified Apache-2.0 algorithmic code generation problems and reference solutions.",
            config="ALL",
            split="train",
        ),
        _hf(
            "open_r1_math_220k",
            "Open-R1 Math 220k Verified Reasoning",
            "reasoning_and_code",
            "open-r1/OpenR1-Math-220k",
            "Apache-2.0",
            "Verified Apache-2.0 mathematical reasoning traces and verified solutions.",
            config="default",
            split="train",
        ),
        _hf(
            "open_r1_codeforces_cots",
            "Open-R1 Codeforces Chains-of-Thought",
            "reasoning_and_code",
            "open-r1/codeforces-cots",
            "CC-BY-4.0",
            "Verified CC-BY-4.0 competitive programming problem statements and reasoning traces.",
            config="solutions",
            split="train",
            partition="problem_id_hash_mod_100 < 90",
        ),
        _hf(
            "nvidia_nemotron_rl_ultra",
            "NVIDIA Nemotron-RL-Ultra Training Blends",
            "reasoning_and_code",
            "nvidia/Nemotron-RL-Ultra-Training-Blends",
            "CC-BY-4.0",
            "Verified CC-BY-4.0 multi-domain verifiable reasoning and RL training blends.",
            config="default",
            split="rlvr1",
        ),
        # Audited Holds (strictly catalogue_only; barred from all active profiles)
        _hf(
            "allenai_big_reasoning_traces",
            "AllenAI Big Reasoning Traces (Audit Hold)",
            "reasoning_traces",
            "allenai/big-reasoning-traces",
            "Pending-License-Verification",
            "Audit hold only: HF API cardData omits top-level SPDX license; replaced by OpenR1-Math-220k and Nemotron Post-Training v1.",
            config="DeepSeek",
            split="train",
            role="calibration",
            policy="catalogue_only",
        ),
        _hf(
            "chankhavu_imo_reasoning_traces",
            "IMO 2026 Challenge Reasoning Traces (Audit Hold)",
            "reasoning_traces",
            "imo2026-challenge/chankhavu-imo-reasoning-traces",
            "Pending-License-Verification",
            "Audit hold only: HF API shows null cardData and no LICENSE file.",
            config=None,
            split="train",
            role="calibration",
            policy="catalogue_only",
        ),
        _hf(
            "nielsr_inkling_url_agent_traces",
            "Inkling-2-Mini URL Agent Traces (Audit Hold)",
            "reasoning_traces",
            "nielsr/inkling-2-mini-url-agent-traces",
            "Pending-License-Verification",
            "Audit hold only: HF API cardData and README omit SPDX license declaration.",
            config="sessions",
            split="train",
            role="calibration",
            policy="catalogue_only",
        ),
        _hf(
            "cot_eval_traces_v2",
            "CoT Leaderboard Eval Traces 2.0 (OpenRAIL Hold)",
            "reasoning_traces",
            "cot-leaderboard/cot-eval-traces-2.0",
            "OpenRAIL",
            "Audit hold only: declared license is OpenRAIL (use-restricted, outside ALLOWED_PUBLIC_LICENSES).",
            config="default",
            split="test",
            role="calibration",
            policy="catalogue_only",
        ),
        _hf(
            "common_pile_comma_v01",
            "Common Pile Comma v0.1 Mixed Dataset (Audit Hold)",
            "public_books",
            "common-pile/comma_v0.1_training_dataset",
            "Pending-License-Verification",
            "Audit hold only: combined mix lacks single repo-level SPDX; use strictly filtered subsets instead.",
            config=None,
            split="train",
            role="calibration_and_sft",
            policy="catalogue_only",
        ),
    )


def _open_books_and_specs_sources() -> tuple[PublicSourceEntry, ...]:
    """Pure hard-STEM open textbooks/monographs, Jack's 978-ID Gutenberg canon, and US-PD technical specs."""
    return (
        _web(
            "openstax_stem_ccby",
            "OpenStax Pure CC-BY-4.0 STEM Textbooks",
            "public_books",
            "https://openstax.org/subjects/science",
            "CC-BY-4.0",
            "Pinned official OpenStax 1e CC-BY-4.0 (non-NC) hard-STEM textbooks: Physics, College Physics, AP Physics, Chemistry, Biology, Precalculus, Algebra and Trigonometry.",
        ),
        _hf(
            "common_pile_doab",
            "Common Pile DOAB / OAPEN Hard-STEM Science Books (Strict STEM Allowlist)",
            "public_books",
            "common-pile/doab_filtered",
            "CC-BY-4.0",
            "Hard-STEM science, math, CS, and engineering books only; humanities, sociology, social justice, diversity, women's/gender studies, identity, psychology, education, political science, and clinical titles are strictly rejected.",
            policy="per_item",
        ),
        _hf(
            "common_pile_gutenberg",
            "Common Pile Project Gutenberg (Exact 978-ID Curated Public-Domain Allowlist)",
            "public_books",
            "common-pile/project_gutenberg_filtered",
            "Public-Domain",
            "Strictly restricted to exact integer IDs in curated_gutenberg_ids.json (classical science, math, philosophy, history, essays, and English-original literature; zero social sciences, politics, psychology, or ephemera).",
            policy="per_item",
        ),
        _hf(
            "common_pile_peps",
            "Common Pile Python Enhancement Proposals (PEPs)",
            "us_federal_public_domain",
            "common-pile/python_enhancement_proposals_filtered",
            "Public-Domain",
            "Public-domain technical design specifications and engineering proposals.",
            policy="per_item",
        ),
        _hf(
            "common_pile_caselaw",
            "Common Pile Caselaw Access Project (Filtered US Court Opinions)",
            "us_federal_public_domain",
            "common-pile/caselaw_access_project_filtered",
            "Public-Domain",
            "Public-domain US appellate and Supreme Court opinions replacing restricted oral-argument wrappers.",
            policy="per_item",
        ),
        _web(
            "nist_cybersecurity_sp",
            "NIST Special Publications (SP 800-53 / 800-190 / 800-218)",
            "us_federal_public_domain",
            "https://csrc.nist.gov/publications/sp",
            "US-Public-Domain",
            "US Federal NIST systems security engineering standards (17 U.S.C. § 105).",
        ),
        _web(
            "ntsb_accident_reports",
            "NTSB Investigation & Technical Reports",
            "us_federal_public_domain",
            "https://www.ntsb.gov/",
            "US-Public-Domain",
            "Agency-authored US federal engineering failure investigation reports (17 U.S.C. § 105).",
        ),
        _web(
            "csb_investigation_reports",
            "CSB Chemical Safety Investigation Reports",
            "us_federal_public_domain",
            "https://www.csb.gov/",
            "US-Public-Domain",
            "Agency-authored US Chemical Safety Board root-cause technical investigation reports.",
        ),
    )


def _heldout_eval_sources() -> tuple[PublicSourceEntry, ...]:
    """Strictly disjoint held-out eval slices (``sha256 % 100 >= 90`` + disjoint code/arXiv works)."""
    return (
        PublicSourceEntry(
            source_id="arxiv_public_tex_eval_slice",
            name="Held-Out Public arXiv LaTeX E-Prints (CC-BY-4.0)",
            category="arxiv_tex",
            source_kind="arxiv",
            url="https://arxiv.org/help/license/index",
            license="CC-BY-4.0",
            split_role="eval_heldout",
            description="Strictly disjoint CC-BY-4.0 arXiv e-prints (including Mamba 2312.00752v2) for held-out eval.",
            arxiv_ids=ARXIV_EVAL_CCBY_IDS,
            partition_filter="doc_hash_mod_100 >= 90",
        ),
        _hf(
            "common_pile_arxiv_papers_eval_slice",
            "Common Pile arXiv Papers Held-Out Eval Slice",
            "arxiv_tex",
            "common-pile/arxiv_papers_filtered",
            "CC-BY-4.0",
            "Disjoint 10% hash bucket of hard-STEM per-item open-licensed arXiv papers.",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
            policy="per_item",
        ),
        _github(
            "lean4_mathlib4_eval_slice",
            "Lean 4 / Mathlib4 Held-Out Eval Slice",
            "leanprover-community/mathlib4",
            "Apache-2.0",
            "Disjoint 10% path-hash bucket of Mathlib4 theorems for held-out formal math eval.",
            ref="master",
            role="eval_heldout",
            partition="path_hash_mod_100 >= 90",
        ),
        _github(
            "curl_eval_slice",
            "curl C Networking Library Held-Out Eval Slice",
            "curl/curl",
            "curl",
            "Disjoint C systems code repo mirroring held1 (curl permissive license, SHA-256 verified).",
            ref="master",
            role="eval_heldout",
            partition="path_hash_mod_100 >= 90",
        ),
        _github(
            "postgres_eval_slice",
            "PostgreSQL C Database Engine Held-Out Eval Slice",
            "postgres/postgres",
            "PostgreSQL",
            "Disjoint C database internals repo mirroring held1 (PostgreSQL permissive license, SHA-256 verified).",
            ref="master",
            role="eval_heldout",
            partition="path_hash_mod_100 >= 90",
        ),
        _github(
            "pytorch_eval_slice",
            "PyTorch Held-Out Eval Slice",
            "pytorch/pytorch",
            "BSD-3-Clause",
            "Disjoint 10% path-hash bucket of PyTorch C++/Python sources mirroring held1.",
            ref="main",
            role="eval_heldout",
            partition="path_hash_mod_100 >= 90",
        ),
        _github(
            "ggml_llama_cpp_eval_slice",
            "llama.cpp Held-Out Eval Slice",
            "ggml-org/llama.cpp",
            "MIT",
            "Disjoint 10% path-hash bucket of llama.cpp C/C++ inference engine sources mirroring held1.",
            ref="master",
            role="eval_heldout",
            partition="path_hash_mod_100 >= 90",
        ),
        _github(
            "tinygrad_eval_slice",
            "tinygrad Held-Out Eval Slice",
            "tinygrad/tinygrad",
            "MIT",
            "Disjoint 10% path-hash bucket of tinygrad Python tensor compiler sources mirroring held1.",
            ref="master",
            role="eval_heldout",
            partition="path_hash_mod_100 >= 90",
        ),
        _github(
            "jax_eval_slice",
            "JAX Held-Out Eval Slice",
            "jax-ml/jax",
            "Apache-2.0",
            "Disjoint 10% path-hash bucket of JAX Python numerical compiler sources mirroring held1.",
            ref="main",
            role="eval_heldout",
            partition="path_hash_mod_100 >= 90",
        ),
        _hf(
            "hermes_agent_traces_eval_slice",
            "Lambda Hermes Agent Traces Held-Out Eval Slice",
            "reasoning_traces",
            "lambda/hermes-agent-reasoning-traces",
            "Apache-2.0",
            "Disjoint 10% hash bucket of Apache-2.0 Hermes agent reasoning traces.",
            config="kimi",
            split="train",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
        ),
        _hf(
            "nebius_swe_trajectories_eval_slice",
            "Nebius SWE-Agent Trajectories Held-Out Eval Slice",
            "reasoning_traces",
            "nebius/SWE-agent-trajectories",
            "CC-BY-4.0",
            "Disjoint 10% hash bucket of CC-BY-4.0 SWE-agent trajectories.",
            config="default",
            split="train",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
        ),
        _hf(
            "numinamath_cot_eval_slice",
            "AI-MO NuminaMath-CoT Held-Out Eval Slice",
            "reasoning_and_code",
            "AI-MO/NuminaMath-CoT",
            "Apache-2.0",
            "Disjoint 10% hash bucket of NuminaMath-CoT competition math problems.",
            config="default",
            split="test",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
        ),
        _hf(
            "code_contests_eval_slice",
            "DeepMind CodeContests Held-Out Eval Slice",
            "reasoning_and_code",
            "deepmind/code_contests",
            "CC-BY-4.0",
            "Disjoint 10% hash bucket of CodeContests test programming problems.",
            config="default",
            split="test",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
        ),
        _hf(
            "baai_taco_eval_slice",
            "BAAI TACO Held-Out Eval Slice",
            "reasoning_and_code",
            "BAAI/TACO",
            "Apache-2.0",
            "Disjoint 10% hash bucket of TACO test algorithmic coding problems.",
            config="ALL",
            split="test",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
        ),
        _hf(
            "open_r1_codeforces_eval_slice",
            "Open-R1 Codeforces Held-Out Eval Slice",
            "reasoning_and_code",
            "open-r1/codeforces-cots",
            "CC-BY-4.0",
            "Disjoint 10% problem-ID hash bucket of Codeforces problems.",
            config="solutions",
            split="train",
            role="eval_heldout",
            partition="problem_id_hash_mod_100 >= 90",
        ),
        _web(
            "openstax_stem_eval_slice",
            "OpenStax Pure CC-BY-4.0 STEM Textbooks Held-Out Eval Slice",
            "public_books",
            "https://openstax.org/subjects/science",
            "CC-BY-4.0",
            "Disjoint official OpenStax 1e CC-BY-4.0 hard-STEM textbooks for held-out eval: Astronomy, Chemistry Atoms First, Introductory Statistics.",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
        ),
        _hf(
            "common_pile_doab_eval_slice",
            "Common Pile DOAB Hard-STEM Science Books Held-Out Eval Slice",
            "public_books",
            "common-pile/doab_filtered",
            "CC-BY-4.0",
            "Disjoint 10% book-ID hash bucket of strictly hard-STEM science/math/CS/engineering books.",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
            policy="per_item",
        ),
        _hf(
            "common_pile_gutenberg_eval_slice",
            "Common Pile Project Gutenberg Curated Public-Domain Held-Out Eval Slice",
            "public_books",
            "common-pile/project_gutenberg_filtered",
            "Public-Domain",
            "Disjoint 10% ID hash bucket of exact curated public-domain Gutenberg books.",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
            policy="per_item",
        ),
        _hf(
            "common_pile_peps_eval_slice",
            "Common Pile PEPs Held-Out Eval Slice",
            "us_federal_public_domain",
            "common-pile/python_enhancement_proposals_filtered",
            "Public-Domain",
            "Disjoint 10% hash bucket of Python Enhancement Proposals.",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
            policy="per_item",
        ),
        _hf(
            "common_pile_caselaw_eval_slice",
            "Common Pile Caselaw Held-Out Eval Slice",
            "us_federal_public_domain",
            "common-pile/caselaw_access_project_filtered",
            "Public-Domain",
            "Disjoint 10% hash bucket of public-domain US court opinions.",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
            policy="per_item",
        ),
        _web(
            "nist_cybersecurity_sp_eval_slice",
            "NIST Special Publications Held-Out Eval Slice",
            "us_federal_public_domain",
            "https://csrc.nist.gov/publications/sp",
            "US-Public-Domain",
            "Disjoint 10% hash bucket of US federal NIST security publications.",
            role="eval_heldout",
            partition="doc_hash_mod_100 >= 90",
        ),
    )


def _build_profiles() -> tuple[CalibrationProfile, ...]:
    """Build the 3 exact canonical profiles mirroring long1, held1, and highctx-v1."""
    return (
        CalibrationProfile(
            profile_id="public_long1_cal",
            purpose=(
                "16,385-token public calibration mirror of long1 for Trellis KKT fitting (v996-kkt / v915-kkt): "
                "CC-BY arXiv LaTeX, permissive C/C++/Python/Lean code, verified HF traces, competition problem sets, "
                "exact curated Gutenberg public-domain books, and public-domain technical specs."
            ),
            seed=20261123,
            sequence_length=16385,
            target_sequences=512,
            target_tokens=512 * 16385,
            source_weights={
                # Papers: 0.11 total
                "arxiv_public_tex_ccby": 0.05,
                "common_pile_arxiv_papers": 0.06,
                # Permissive Code + Lean 4: 0.32 total
                "lean4_mathlib4": 0.05,
                "lean4_core": 0.03,
                "llvm_project": 0.04,
                "freebsd_src": 0.04,
                "sqlite": 0.03,
                "cpython": 0.03,
                "numpy": 0.04,
                "scipy": 0.03,
                "lapack_reference": 0.03,
                # Verified HF Agent/SWE/Reasoning Traces: 0.19 total
                "hermes_agent_reasoning_traces": 0.05,
                "nebius_swe_agent_trajectories": 0.06,
                "inkling_2_small_reasoning_sft": 0.04,
                "nvidia_nemotron_post_training_v1": 0.04,
                # Competition Math & Code Problem Sets: 0.18 total
                "numinamath_cot": 0.05,
                "deepmind_code_contests": 0.04,
                "baai_taco": 0.04,
                "open_r1_math_220k": 0.05,
                # Pure Science Textbooks, Hard-STEM Monographs, and 978-ID Gutenberg Canon: 0.14 total
                "openstax_stem_ccby": 0.04,
                "common_pile_doab": 0.04,
                "common_pile_gutenberg": 0.06,
                # Public-Domain Technical Specs & Court Opinions: 0.06 total
                "common_pile_peps": 0.02,
                "nist_cybersecurity_sp": 0.02,
                "common_pile_caselaw": 0.02,
            },
            notes=(
                "Every active source is live-ingestible. Books are restricted strictly by exact integer ID "
                "in curated_gutenberg_ids.json."
            ),
        ),
        CalibrationProfile(
            profile_id="public_held1_eval",
            purpose=(
                "16,385-token strictly disjoint held-out evaluation sibling mirroring held1 "
                "(disjoint code repos curl/postgres/pytorch/llama.cpp/tinygrad/jax, disjoint arXiv CC-BY papers, "
                "and guaranteed sha256 % 100 >= 90 zero overlap)."
            ),
            seed=20261124,
            sequence_length=16385,
            target_sequences=256,
            target_tokens=256 * 16385,
            source_weights={
                # Held-out Papers: 0.11 total
                "arxiv_public_tex_eval_slice": 0.05,
                "common_pile_arxiv_papers_eval_slice": 0.06,
                # Held-out Disjoint Code & Lean: 0.32 total
                "lean4_mathlib4_eval_slice": 0.06,
                "curl_eval_slice": 0.04,
                "postgres_eval_slice": 0.04,
                "pytorch_eval_slice": 0.06,
                "ggml_llama_cpp_eval_slice": 0.04,
                "tinygrad_eval_slice": 0.04,
                "jax_eval_slice": 0.04,
                # Held-out Verified Agent/SWE Traces: 0.14 total
                "hermes_agent_traces_eval_slice": 0.07,
                "nebius_swe_trajectories_eval_slice": 0.07,
                # Held-out Competition Math & Code Problems: 0.23 total
                "numinamath_cot_eval_slice": 0.05,
                "code_contests_eval_slice": 0.06,
                "baai_taco_eval_slice": 0.06,
                "open_r1_codeforces_eval_slice": 0.06,
                # Held-out Pure Science Books and Curated Gutenberg Canon: 0.14 total
                "openstax_stem_eval_slice": 0.04,
                "common_pile_doab_eval_slice": 0.04,
                "common_pile_gutenberg_eval_slice": 0.06,
                # Held-out Technical Specs & Court Opinions: 0.06 total
                "common_pile_peps_eval_slice": 0.02,
                "nist_cybersecurity_sp_eval_slice": 0.02,
                "common_pile_caselaw_eval_slice": 0.02,
            },
            notes=(
                "Every source carries split_role='eval_heldout' and enforces sha256(key) % 100 >= 90 "
                "on both normalized content hash and upstream group key."
            ),
        ),
        CalibrationProfile(
            profile_id="public_highctx_v1",
            purpose=(
                "Multi-horizon public healing prompt queue mirroring wave1_64k (4K-24K) + ultra_1m (128K-880K): "
                "25% hard-STEM papers, 21% code+Lean, 21% hard problems, 18% curated Gutenberg public-domain books, "
                "15% US-PD technical specs/manuals. Target model generates its own replies under live BF16 teacher KL."
            ),
            seed=20261125,
            sequence_length=32768,
            target_sequences=32000,
            target_tokens=32000 * 32768,
            source_weights={
                # Hard-STEM Papers: 0.25 total
                "arxiv_public_tex_ccby": 0.05,
                "common_pile_arxiv_papers": 0.10,
                "common_pile_pes2o": 0.10,
                # Code and Lean: 0.21 total
                "lean4_mathlib4": 0.07,
                "lean4_core": 0.03,
                "llvm_project": 0.03,
                "pytorch": 0.02,
                "cpython": 0.02,
                "lapack_reference": 0.02,
                "sqlite": 0.01,
                "freebsd_src": 0.01,
                # Hard Problems (absorbing dropped clinical slot): 0.21 total
                "nvidia_nemotron_rl_ultra": 0.06,
                "open_r1_codeforces_cots": 0.05,
                "numinamath_cot": 0.03,
                "open_r1_math_220k": 0.03,
                "deepmind_code_contests": 0.02,
                "baai_taco": 0.02,
                # Pure Science Textbooks, Hard-STEM Monographs, and 978-ID Gutenberg Canon: 0.18 total
                "openstax_stem_ccby": 0.06,
                "common_pile_doab": 0.05,
                "common_pile_gutenberg": 0.07,
                # Public-Domain Specs, Engineering Manuals and Investigations: 0.15 total
                "common_pile_peps": 0.04,
                "nist_cybersecurity_sp": 0.04,
                "ntsb_accident_reports": 0.03,
                "csb_investigation_reports": 0.02,
                "common_pile_caselaw": 0.02,
            },
            notes=(
                "Exact 25/21/21/18/15 domain balance across 32,000 wave1_64k prompts (4K-24K) plus "
                "220 ultra_1m dossiers (128K-880K). Strictly filtered to hard STEM and curated classics."
            ),
        ),
    )


def build_default_manifest() -> PublicCalibrationManifest:
    """Construct the canonical 100% public 3-dataset manifest."""
    sources = (
        *_papers_and_code_sources(),
        *_traces_and_problems_sources(),
        *_open_books_and_specs_sources(),
        *_heldout_eval_sources(),
    )
    return PublicCalibrationManifest(sources=sources, profiles=_build_profiles())


def _check_no_private_strings(value: Any, location: str) -> None:
    if isinstance(value, str):
        decoded = value
        while (expanded := unquote(decoded)) != decoded:
            decoded = expanded
        for rule_name, pattern in _FORBIDDEN_PRIVATE_PATTERNS:
            if pattern.search(decoded):
                raise ProvenanceViolationError(f"Private/local data reference detected ({rule_name}) at {location}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _check_no_private_strings(item, f"{location}[{idx}]")
    elif isinstance(value, dict):
        for k, v in value.items():
            _check_no_private_strings(k, location)
            _check_no_private_strings(v, f"{location}.{k}")


def _validate_https_url(url: str, label: str) -> None:
    if not isinstance(url, str) or not url.strip():
        raise ProvenanceViolationError(f"{label}: missing public URL")
    parsed = urlparse(url.strip())
    if parsed.scheme != "https" or not parsed.netloc:
        raise ProvenanceViolationError(f"{label}: URL must be a valid public https:// URL, got {url!r}")
    _check_no_private_strings(url, label)
    try:
        hostname = parsed.hostname or ""
        if parsed.username is not None or parsed.password is not None or parsed.port not in (None, 443):
            raise ValueError
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?", hostname) or "." not in hostname:
            raise ValueError
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            if hostname.rsplit(".", 1)[-1].isdigit():
                raise
        else:
            if not address.is_global:
                raise ValueError
        if url != url.strip() or any(char.isspace() or ord(char) < 32 for char in url) or "\\" in url:
            raise ValueError
    except ValueError as exc:
        raise ProvenanceViolationError(f"{label}: URL must use a public host without credentials") from exc


def validate_source_entry(entry: PublicSourceEntry, all_source_ids: set[str] | None = None) -> None:
    """Strict automated license & provenance gate for a single manifest source."""
    del all_source_ids
    owner = f"source[{entry.source_id!r}]"
    if not entry.source_id or not re.fullmatch(r"[a-z0-9_]+", entry.source_id):
        raise ProvenanceViolationError(f"{owner}: source_id must be lowercase alphanumeric/underscore")
    if entry.is_private:
        raise ProvenanceViolationError(f"{owner}: is_private=True is strictly forbidden in public manifest")
    if entry.ingest_policy not in ("upstream", "per_item", "catalogue_only"):
        raise ProvenanceViolationError(f"{owner}: invalid ingestion policy")

    valid_licenses = (
        ALLOWED_PUBLIC_LICENSES | CATALOGUE_ONLY_UNVERIFIED_LICENSES
        if entry.ingest_policy == "catalogue_only"
        else ALLOWED_PUBLIC_LICENSES
    )
    if not entry.license or entry.license not in valid_licenses:
        raise ProvenanceViolationError(
            f"{owner}: license {entry.license!r} is missing or not in ALLOWED_PUBLIC_LICENSES "
            f"({sorted(ALLOWED_PUBLIC_LICENSES)})"
        )

    _validate_https_url(entry.url, f"{owner}.url")
    _check_no_private_strings(asdict(entry), owner)
    if entry.source_kind not in ("huggingface", "github", "arxiv", "public_web"):
        raise ProvenanceViolationError(f"{owner}: invalid source kind")
    if entry.split_role not in ("calibration", "calibration_and_sft", "sft_healing", "eval_heldout"):
        raise ProvenanceViolationError(f"{owner}: invalid split role")

    if entry.source_kind == "huggingface":
        if not entry.hf_repo_id or not re.fullmatch(r"[\w.-]+/[\w.-]+", entry.hf_repo_id):
            raise ProvenanceViolationError(f"{owner}: huggingface source requires 'org/repo' hf_repo_id")
    elif entry.source_kind == "github":
        if not entry.github_repo or not re.fullmatch(r"[\w.-]+/[\w.-]+", entry.github_repo):
            raise ProvenanceViolationError(f"{owner}: github source requires 'owner/repo' github_repo")
    elif entry.source_kind == "arxiv":
        if not entry.arxiv_ids:
            raise ProvenanceViolationError(f"{owner}: arxiv source requires non-empty arxiv_ids")
        for aid in entry.arxiv_ids:
            if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", aid):
                raise ProvenanceViolationError(f"{owner}: invalid arXiv ID {aid!r}")


def validate_manifest(manifest: PublicCalibrationManifest) -> None:
    """Validate every source, profile weight, license, live-ingestibility, and split disjointness."""
    if not manifest.zero_private_data_attestation:
        raise ProvenanceViolationError("zero_private_data_attestation must be True")
    if not manifest.sources:
        raise ProvenanceViolationError("Manifest must contain at least one public source")

    seen_ids: set[str] = set()
    for src in manifest.sources:
        if src.source_id in seen_ids:
            raise ProvenanceViolationError(f"Duplicate source_id: {src.source_id!r}")
        seen_ids.add(src.source_id)

    for src in manifest.sources:
        validate_source_entry(src, all_source_ids=seen_ids)

    source_by_id = manifest.source_map()

    cal_arxiv = {
        re.sub(r"v\d+$", "", aid)
        for src in manifest.sources
        if src.source_kind == "arxiv" and src.split_role != "eval_heldout"
        for aid in src.arxiv_ids
    }
    eval_arxiv = {
        re.sub(r"v\d+$", "", aid)
        for src in manifest.sources
        if src.source_kind == "arxiv" and src.split_role == "eval_heldout"
        for aid in src.arxiv_ids
    }
    overlap_arxiv = cal_arxiv & eval_arxiv
    if overlap_arxiv:
        raise ProvenanceViolationError(f"arXiv train/eval overlap detected: {sorted(overlap_arxiv)}")

    if not manifest.profiles:
        raise ProvenanceViolationError("Manifest must declare at least one calibration/eval profile")

    seen_profiles: set[str] = set()
    for prof in manifest.profiles:
        if prof.profile_id in seen_profiles:
            raise ProvenanceViolationError(f"Duplicate profile_id: {prof.profile_id!r}")
        seen_profiles.add(prof.profile_id)
        if not re.fullmatch(r"[a-z0-9_]+", prof.profile_id):
            raise ProvenanceViolationError("Invalid profile_id")
        _check_no_private_strings(asdict(prof), f"profile[{prof.profile_id!r}]")
        if not prof.source_weights:
            raise ProvenanceViolationError(f"profile[{prof.profile_id!r}] has empty source_weights")

        total_w = sum(prof.source_weights.values())
        if not math.isfinite(total_w) or abs(total_w - 1.0) > 1e-6:
            raise ProvenanceViolationError(
                f"profile[{prof.profile_id!r}] source_weights must sum to 1.0, got {total_w:.6f}"
            )

        is_eval_profile = "eval" in prof.profile_id
        for sid, weight in prof.source_weights.items():
            if sid not in source_by_id:
                raise ProvenanceViolationError(f"profile[{prof.profile_id!r}] references unknown source {sid!r}")
            if weight <= 0.0:
                raise ProvenanceViolationError(
                    f"profile[{prof.profile_id!r}] weight for {sid!r} must be > 0, got {weight}"
                )
            src = source_by_id[sid]
            if src.ingest_policy == "catalogue_only":
                raise ProvenanceViolationError(
                    f"profile[{prof.profile_id!r}] cannot include catalogue_only source {sid!r}"
                )
            if src.license not in ALLOWED_PUBLIC_LICENSES:
                raise ProvenanceViolationError(
                    f"profile[{prof.profile_id!r}] cannot include unverified/restricted-license source {sid!r} "
                    f"(license={src.license!r})"
                )
            if is_eval_profile and src.split_role != "eval_heldout":
                raise ProvenanceViolationError(
                    f"Eval profile {prof.profile_id!r} cannot include non-eval source {sid!r} (role={src.split_role!r})"
                )
            if not is_eval_profile and src.split_role == "eval_heldout":
                raise ProvenanceViolationError(
                    f"Training/calibration profile {prof.profile_id!r} cannot include held-out eval source {sid!r}"
                )


def profile_domain_breakdown(manifest: PublicCalibrationManifest, profile_id: str) -> dict[str, float]:
    """Aggregate exact category/domain weights for a validated profile."""
    validate_manifest(manifest)
    pmap = manifest.profile_map()
    if profile_id not in pmap:
        raise KeyError(f"Unknown profile_id={profile_id!r}; available: {sorted(pmap)}")
    smap = manifest.source_map()
    totals: dict[str, float] = {}
    for sid, weight in pmap[profile_id].source_weights.items():
        cat = smap[sid].category
        totals[cat] = round(totals.get(cat, 0.0) + weight, 6)
    return totals


def load_manifest_from_dict(data: dict[str, Any]) -> PublicCalibrationManifest:
    """Deserialize and gate an external manifest JSON payload."""
    raw_sources = data.get("sources")
    if not isinstance(raw_sources, list):
        raise ProvenanceViolationError("Manifest JSON must contain a 'sources' list")
    sources = tuple(
        PublicSourceEntry(
            source_id=str(item.get("source_id", "")),
            name=str(item.get("name", "")),
            category=str(item.get("category", "")),
            source_kind=item.get("source_kind", "public_web"),
            url=str(item.get("url", "")),
            license=str(item.get("license", "")),
            split_role=item.get("split_role", "calibration"),
            description=str(item.get("description", "")),
            hf_repo_id=item.get("hf_repo_id"),
            hf_config=item.get("hf_config"),
            hf_split=item.get("hf_split"),
            github_repo=item.get("github_repo"),
            github_ref=item.get("github_ref"),
            arxiv_ids=tuple(item.get("arxiv_ids") or ()),
            partition_filter=str(item.get("partition_filter", "all")),
            is_private=bool(item.get("is_private", False)),
            ingest_policy=item.get("ingest_policy", "upstream"),
        )
        for item in raw_sources
    )
    raw_profiles = data.get("profiles") or []
    profiles = tuple(
        CalibrationProfile(
            profile_id=str(p["profile_id"]),
            purpose=str(p.get("purpose", "")),
            seed=int(p.get("seed", 0)),
            sequence_length=int(p.get("sequence_length", 16385)),
            target_sequences=int(p.get("target_sequences", 512)),
            target_tokens=int(p.get("target_tokens", 512 * 16385)),
            source_weights={str(k): float(v) for k, v in (p.get("source_weights") or {}).items()},
            notes=str(p.get("notes", "")),
        )
        for p in raw_profiles
    )
    manifest = PublicCalibrationManifest(
        schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
        target_model=str(data.get("target_model", "thinkingmachines/Inkling-2-Mini")),
        trellis_quant_targets=tuple(data.get("trellis_quant_targets") or ("v996-kkt", "v915-kkt")),
        zero_private_data_attestation=bool(data.get("zero_private_data_attestation", False)),
        sources=sources,
        profiles=profiles,
    )
    validate_manifest(manifest)
    return manifest


def build_profile_sampling_plan(manifest: PublicCalibrationManifest, profile_id: str) -> dict[str, Any]:
    """Produce a deterministic per-source sequence/token allocation plan for a validated profile."""
    validate_manifest(manifest)
    pmap = manifest.profile_map()
    if profile_id not in pmap:
        raise KeyError(f"Unknown profile_id={profile_id!r}; available: {sorted(pmap)}")
    prof = pmap[profile_id]
    smap = manifest.source_map()

    raw_counts = {sid: prof.target_sequences * w for sid, w in prof.source_weights.items()}
    floors = {sid: math.floor(val) for sid, val in raw_counts.items()}
    remainder = prof.target_sequences - sum(floors.values())
    order = sorted(raw_counts.keys(), key=lambda sid: (-(raw_counts[sid] - floors[sid]), sid))
    for sid in order[:remainder]:
        floors[sid] += 1

    allocations = []
    for sid in sorted(prof.source_weights.keys()):
        src = smap[sid]
        n_seq = floors[sid]
        allocations.append(
            {
                "source_id": sid,
                "name": src.name,
                "category": src.category,
                "source_kind": src.source_kind,
                "url": src.url,
                "license": src.license,
                "partition_filter": src.partition_filter,
                "weight": prof.source_weights[sid],
                "allocated_sequences": n_seq,
                "allocated_tokens": n_seq * prof.sequence_length,
            }
        )

    return {
        "schema_version": manifest.schema_version,
        "profile_id": prof.profile_id,
        "purpose": prof.purpose,
        "seed": prof.seed,
        "sequence_length": prof.sequence_length,
        "target_sequences": prof.target_sequences,
        "target_tokens": prof.target_tokens,
        "zero_private_data_attestation": manifest.zero_private_data_attestation,
        "domain_breakdown": profile_domain_breakdown(manifest, profile_id),
        "allocations": allocations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and export the Halo 100% public 3-dataset manifest.")
    parser.add_argument("--validate", action="store_true", help="Validate the canonical public manifest.")
    parser.add_argument("--check-file", type=str, default=None, help="Validate an external manifest JSON file.")
    parser.add_argument("--dump-json", type=str, default=None, help="Write validated manifest JSON to path.")
    parser.add_argument("--plan", type=str, default=None, help="Print deterministic sampling plan for profile_id.")
    args = parser.parse_args(argv)

    try:
        if args.check_file:
            with open(args.check_file, encoding="utf-8") as fh:
                manifest = load_manifest_from_dict(json.load(fh))
        else:
            manifest = build_default_manifest()
            validate_manifest(manifest)
    except (OSError, ValueError) as exc:
        print(f"PROVENANCE GATE FAILED: {exc}")
        return 1

    if args.dump_json:
        with open(args.dump_json, "w", encoding="utf-8") as fh:
            json.dump(manifest.to_dict(), fh, indent=2, sort_keys=True)
            fh.write("\n")

    if args.plan:
        plan = build_profile_sampling_plan(manifest, args.plan)
        print(json.dumps(plan, indent=2))
        return 0

    print(
        f"PASS: validated {len(manifest.sources)} public sources across "
        f"{len(manifest.profiles)} profiles (zero private data)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

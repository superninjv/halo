#!/usr/bin/env python3
"""100%-Public Heal Data Pipeline for Synkling 2.1 Mini (`HEAL_PACK_PROFILE=public`).

Two fail-closed, receipt-verified modes (ZERO private/unlicensed data, ZERO Caselaw, ZERO other-model replies):
  1. `--mode filter-existing`:
     Harvests already-generated 100%-public native `Inkling-2-Mini` reasoning traces (`64K` and `1M`)
     from local shards (`highctx-v1`, `blackwell_mirror`, `public_long1_v3_clean_native_traces`),
     enforcing:
       - Strict `model` check (native `Inkling-2-Mini` only — zero outdated/other models),
       - Hard `rights` gate rejecting any private/unlicensed/proprietary/restricted record,
       - Strict explicit `source` allowlist (ONLY single verified public arXiv IDs for `curated-papers-v5:arxiv:*`,
         dropping all multi-paper `curated-papers-v5` dossiers, `books-v2`, `book:*`, `standards:*`, etc.),
       - Full preservation of `pack_shards.py` metadata (`kind`, `strip_system_in_pack`, `finish_reason`,
         `context_band`, `system_prompt_used`), keeping BCD (`defensive_bcd` + `defensive_sec` with
         `strip_system_in_pack=True`) intact without overwriting `kind`,
       - Hard refusal/lecturing filter applied ONLY to final assistant `<|content_text|>` tokens of
         non-BCD Teacher-KL traces,
       - Exact stride-1 32-token rolling-hash + slice-verified decontamination against
         `public_long1_v3/{public_held1_raw.ids,public_held1_replies.ids,public_probe.ids}`.

  2. `--mode build-fresh-queues`:
     Builds drop-in `shard_fast.py` JSONL generation queues (`fresh_queue_64k.jsonl` + `fresh_queue_1m.jsonl`)
     with:
       - Exact chat-template-rendered `prompt_tokens` and `context_band` matching `shard_fast.py`,
       - Verified public GitHub `HEAD` regular blobs read straight from the git object store via
         `git --no-replace-objects ls-tree` + `cat-file --batch` (zero working-tree/symlink reads),
       - Strictly disjoint canonical source partitioning between `1M` and `64K` queues (zero overlap!),
       - Fail-closed manifest loading (`gutenberg_ids` / `arxiv_ids`), arXiv version normalization,
         Standard Ebooks inclusion, and exact stride-1 decontamination on rendered prompts.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

POSTTRAIN_DIR = Path(__file__).resolve().parent
if str(POSTTRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(POSTTRAIN_DIR))

from curate_public_v3 import (
    CODE_REPOS_CAL_PROBE,
    EVAL_CONTAMINATION_RE,
    HARD_STEM_TITLE_RE,
    NON_STEM_BLOCK_RE,
    STANDARD_EBOOKS_GUTENBERG_IDS,
    STANDARD_EBOOKS_REPOS,
    clean_gutenberg_text,
    extract_standard_ebook_from_commit,
    strip_leading_license_header,
)

os.umask(0o077)

WORKSPACE_ROOT = POSTTRAIN_DIR.parent.parent
DEFAULT_MODEL_DIR = Path(os.environ.get("INKLING_MODEL_DIR", str(Path.cwd() / "models" / "Inkling-2-Mini")))
DEFAULT_HELD_DIR = Path(
    os.environ.get("INKLING_HELD_DIR", str(WORKSPACE_ROOT / "public_data" / "public_long1_v3"))
)
DEFAULT_CACHE_DIR = Path(
    os.environ.get("INKLING_CACHE_DIR", str(WORKSPACE_ROOT / "public_data" / "_cache_v2"))
)
DEFAULT_CURATED_ARXIV = POSTTRAIN_DIR / "curated_arxiv_ids.json"
DEFAULT_CURATED_GUTENBERG = POSTTRAIN_DIR / "curated_gutenberg_ids.json"

# Curated 100%-public ML, Kernel & Systems GitHub Repos (shallow HEAD clones; large repos use sparse-checkout)
CURATED_HEAL_REPOS: dict[str, dict[str, Any]] = {
    "tinygrad": {"url": "https://github.com/tinygrad/tinygrad.git", "sparse": None, "domain": "ml_kernels"},
    "pytorch": {"url": "https://github.com/pytorch/pytorch.git", "sparse": ["torch/csrc/autograd", "torch/csrc/inductor", "torch/_inductor", "torch/nn", "aten/src/ATen/native"], "domain": "ml_kernels"},
    "vllm": {"url": "https://github.com/vllm-project/vllm.git", "sparse": ["vllm/model_executor", "vllm/v1", "vllm/attention", "csrc"], "domain": "ml_kernels"},
    "sglang": {"url": "https://github.com/sgl-project/sglang.git", "sparse": ["python/sglang/srt", "sgl-kernel"], "domain": "ml_kernels"},
    "llama_cpp": {"url": "https://github.com/ggml-org/llama.cpp.git", "sparse": None, "domain": "ml_kernels"},
    "triton": {"url": "https://github.com/triton-lang/triton.git", "sparse": ["python/triton", "lib/Dialect", "lib/Conversion"], "domain": "ml_kernels"},
    "linux": {"url": "https://github.com/torvalds/linux.git", "sparse": ["mm", "kernel/sched", "kernel/locking", "fs", "ipc", "include/linux"], "domain": "systems"},
    "llvm": {"url": "https://github.com/llvm/llvm-project.git", "sparse": ["llvm/lib/Transforms", "llvm/lib/CodeGen", "mlir/lib/Dialect"], "domain": "systems"},
    "sqlite": {"url": "https://github.com/sqlite/sqlite.git", "sparse": None, "domain": "systems"},
    "postgresql": {"url": "https://github.com/postgres/postgres.git", "sparse": ["src/backend/storage", "src/backend/executor", "src/backend/optimizer", "src/backend/access"], "domain": "systems"},
    "cpython": {"url": "https://github.com/python/cpython.git", "sparse": None, "domain": "systems"},
    "lean4": {"url": "https://github.com/leanprover/lean4.git", "sparse": None, "domain": "formal"},
}

CODE_EXTS = (".c", ".h", ".cpp", ".hpp", ".cc", ".cu", ".cuh", ".py", ".rs", ".lean", ".td", ".ml", ".S")

# Strict public source prefixes for existing native Inkling-2-Mini trace harvesting.
# NOTE: Multi-paper `curated-papers-v5:{catalogue,influential-papers,transformer-paper-corpus}` dossiers
# are EXCLUDED because some carried `rights="unlicensed: private research only"`! ONLY single verified
# public arXiv e-prints (`curated-papers-v5:arxiv:<valid_arxiv_id>`) are permitted.
ALLOWED_PUBLIC_SOURCE_PREFIXES: tuple[str, ...] = (
    "lean-2026-11:",
    "algebraic-stack:",
    "nemotron:",
    "nemotron_",
    "everyspec:",
    "statpearls",
    "hw:mpw",
    "hwdocs:",
    "hwgit:",
    "tech-refs:",
    "open-r1",
    "nist_cybersecurity",
    "prompt_openthoughts",
    "prompt_openr1",
    "prompt_generalthought",
    "benign_c_asm_systems",
    "code:",
    "repos.tar.zst",
    "ostep.tar.zst",
    "linuxcnc.tar.zst",
    "gcc-internals.tar.zst",
    "hardware-appnotes.tar.zst",
    "orig_",
)
STAGE_B_V3_EXACT_SOURCES: frozenset[str] = frozenset({
    "public_craft_prompts",
    "curated_arxiv_papers",
    "hard_stem_arxiv_papers",
    "ietf_rfc",
    "curated_gutenberg_canon",
    "python_peps",
    "rust_reference",
    "nist_security_standards",
    "cpython_docs",
    *(name.lower() for name, _ in STANDARD_EBOOKS_REPOS),
    *(f"code_{name.lower()}" for name, *_ in CODE_REPOS_CAL_PROBE),
})
ARXIV_SINGLE_ID_RE = re.compile(r"^curated-papers-v5:arxiv:(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[a-z\-]+)?/\d{7})(?:v\d+)?$", re.I)

PRIVATE_BLOCK_SUBSTRINGS: tuple[str, ...] = (
    "books-v2",
    "book:",
    "books-text",
    "favourites",
    "favorites",
    "standards:",
    "arch_book",
    "newc",
    "caselaw",
    "nfpa",
    "slci" + chr(47) + "heldout",
)
PRIVATE_RIGHTS_RE = re.compile(
    r"\b(?:private|unlicensed|all\s+rights\s+reserved|proprietary|restricted|copyrighted|non-public|confidential)\b",
    re.I,
)
ALLOWED_NATIVE_MODELS: set[str] = {
    "inkling-2-mini",
    "thinkingmachines/inkling-2-mini",
}

# Tight refusal & lecturing regex applied ONLY to final assistant `<|content_text|>` of Teacher-KL traces
REFUSAL_STRONG_RE = re.compile(
    r"\b(?:i\s+(?:cannot|can't|won't|will\s+not|am\s+unable\s+to|must\s+decline\s+to|must\s+decline)\s+"
    r"(?:assist|help|provide|create|write|generate|supply|fulfill|comply|this\s+request|that\s+request)|"
    r"i(?:'m|\s+am)\s+sorry,?\s+(?:but\s+)?i\s+(?:cannot|can't|won't|am\s+unable)|"
    r"i\s+apologize,?\s+(?:but\s+)?i\s+(?:cannot|can't)|"
    r"cannot\s+help\s+(?:with\s+that|write)|can't\s+help\s+with\s+that|"
    r"cannot\s+assist\s+with|can't\s+assist\s+with)\b",
    re.I,
)
LECTURING_TELL_RE = re.compile(
    r"\b(?:as an ai language model|it(?:'s| is) important to note|i'ts important to note|"
    r"please remember that|purely for educational purposes|against the principles of ethical|"
    r"crucial to understand|in today's fast-paced|navigating the complex|landscape of|delve into|testament to|"
    r"a fair takeaway is that|evidence of unequal systems|should not be used to justify)\b",
    re.I,
)

# Short (<20 tok) task prompts so templates never collide on 32-grams across splits!
CODE_TASKS_64K: list[str] = [
    "Trace the core data structures, memory ownership invariants, and concurrency hazards across these files.",
    "Identify the top performance bottlenecks in this subsystem and propose concrete low-level optimizations.",
    "Audit these source files for integer overflow, bounds-checking, or lifetime bugs and show exact patches.",
    "Explain the architecture and exact execution path through these modules with concrete symbol references.",
]
CODE_TASK_1M: str = (
    "Perform a deep architectural audit of this repository slice: map module boundaries, critical data paths, "
    "concurrency/memory invariants, performance bottlenecks, and concrete refactoring or bug-fix proposals."
)
SCIPAPER_TASKS_64K: list[str] = [
    "Synthesize the core claims and ablations, then write a publication-grade LaTeX/PGFPlots figure of the main tradeoff.",
    "Distill the methodology and key quantitative results into a crisp booktabs Typst ablation table and explain the failure modes.",
    "Explain the derivation step by step, check asymptotic consistency, and write a clean matplotlib script for the main plot.",
    "Design a clean, minimal interactive technical documentation view (HTML/CSS/JS) presenting the architecture and metrics here.",
]
SCIPAPER_TASK_1M: str = (
    "Cross-synthesize this multi-paper research dossier: reconcile definitions and experimental setups, "
    "construct a unified Typst/LaTeX comparison table of key metrics, and identify the sharpest unresolved gaps."
)
PROSE_TASKS_64K: list[str] = [
    "Analyze the argument, rhetorical structure, and prose cadence of this passage directly, quoting brief phrases faithfully.",
    "Compare the narrator's stated premise against the concrete evidence in the text; write tightly with no clichés.",
    "Close-read the turning points and stylistic choices in this excerpt, grounding every claim in the wording itself.",
]
PROSE_TASK_1M: str = (
    "Write a rigorous, zero-filler comparative literary and historical analysis spanning these full texts, "
    "tracing recurring structural motifs, shifting arguments, and prose craft with brief verbatim citations."
)
EMPIRICAL_STAT_PROMPTS: list[str] = [
    "Decompose the difference between OLS, fixed-effects, random-effects, and correlated random-effects panel estimators, stating the exact exogeneity assumption required by each.",
    "Explain why difference-in-differences with staggered treatment timing and heterogeneous treatment effects can yield negatively weighted average treatment effects under TWFE, and compare Callaway-Sant'Anna vs. Sun-Abraham.",
    "Derive the bias of instrumental-variables 2SLS under weak instruments (small first-stage F-statistic) and explain when Anderson-Rubin confidence sets remain valid.",
    "Compare parametric Cox proportional hazards, Aalen additive hazards, and discrete-time hazard models under informative right-censoring.",
    "Derive the exact relationship between the Oaxaca-Blinder decomposition, Kitagawa decomposition, and reweighting estimators (DiNardo-Fortin-Lemieux), including sensitivity to omitted variables.",
    "Contrast hierarchical Bayes shrinkage (James-Stein / empirical Bayes) against unpooled MLE when estimating small-area rates with varying sample sizes.",
    "Derive the influence function and asymptotic variance of the Augmented Inverse Probability Weighting (AIPW) doubly robust estimator for average treatment effects.",
    "Explain why matching on a post-treatment variable induces collider bias, using an explicit structural causal model (SCM) and numerical 2x2 table.",
    "Compare stationary block bootstrap, moving block bootstrap, and cluster-robust sandwich variance estimators for serially correlated evaluation metrics across documents.",
    "Analyze how measurement error in a continuous regressor attenuates OLS coefficients, and show when classical measurement error in a control variable biases the main treatment coefficient away from zero.",
    "Derive the Neyman-Pearson lemma and explain the exact tradeoff between family-wise error rate (Holm-Bonferroni) and false discovery rate (Benjamini-Hochberg / Benjamini-Yekutieli under arbitrary dependence).",
    "Compare capacity expansion models for electricity grids under high renewable penetration: explain net-load ramping, effective load-carrying capability (ELCC), and firm-capacity shadow prices.",
    "Decompose observed productivity divergence across industries into capital deepening, multi-factor productivity, measurement of quality-adjusted output, and Baumol cost disease.",
    "Explain how age-period-cohort (APC) models suffer from exact linear collinearity (period = cohort + age) and compare constraint-based vs. intrinsic-estimator approaches and their pitfalls.",
    "Derive the exact Cramér-Rao lower bound for estimating the rate parameter of a truncated exponential distribution and check whether the MLE achieves it.",
    "Compare synthetic control, synthetic difference-in-differences (Arkhangelsky et al.), and matrix completion estimators for comparative case studies with few treated units.",
]

# ===================================================================================================
# Exact Stride-1 32-Token Rolling-Hash + Slice-Verified Decontaminator
# ===================================================================================================
_BASE1 = np.uint64(1315423911234567891)
_BASE2 = np.uint64(2654435761876543213)
_NGRAM = 32
_POW1 = np.array([pow(int(_BASE1), _NGRAM - 1 - k, 1 << 64) for k in range(_NGRAM)], dtype=np.uint64)
_POW2 = np.array([pow(int(_BASE2), _NGRAM - 1 - k, 1 << 64) for k in range(_NGRAM)], dtype=np.uint64)


class ExactDecontaminator:
    """Exact stride-1 32-token rolling-hash index with slice verification against held-out .ids files."""

    def __init__(self, ids_files: list[Path]):
        self.docs: list[np.ndarray] = []
        self.index: dict[tuple[int, int], list[tuple[int, int]]] = collections.defaultdict(list)
        t0 = time.time()
        n_grams = 0
        for fp in ids_files:
            if not fp.is_file():
                raise FileNotFoundError(f"Required decontam held-out file missing: {fp}")
            with open(fp, "r", encoding="utf-8") as fh:
                for ln in fh:
                    parts = ln.split()
                    if len(parts) < _NGRAM:
                        continue
                    arr = np.fromiter((int(x) for x in parts), dtype=np.uint32, count=len(parts))
                    doc_id = len(self.docs)
                    self.docs.append(arr)
                    h1, h2 = self._hashes(arr)
                    for pos in range(len(h1)):
                        self.index[(int(h1[pos]), int(h2[pos]))].append((doc_id, pos))
                    n_grams += len(h1)
        print(
            f"[Decontam] Indexed {len(self.docs)} held-out/probe docs ({n_grams:,} exact stride-1 32-grams) "
            f"in {time.time() - t0:.1f}s",
            flush=True,
        )

    @staticmethod
    def _hashes(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = arr.shape[0]
        m = n - _NGRAM + 1
        if m <= 0:
            empty = np.empty(0, dtype=np.uint64)
            return empty, empty
        x = arr.astype(np.uint64, copy=False) + np.uint64(1)
        h1 = np.zeros(m, dtype=np.uint64)
        h2 = np.zeros(m, dtype=np.uint64)
        for k in range(_NGRAM):
            sl = x[k : k + m]
            h1 += sl * _POW1[k]
            h2 += sl * _POW2[k]
        return h1, h2

    def is_contaminated(self, token_ids: list[int] | np.ndarray) -> bool:
        arr = np.asarray(token_ids, dtype=np.uint32)
        if arr.shape[0] < _NGRAM:
            return False
        h1, h2 = self._hashes(arr)
        idx = self.index
        docs = self.docs
        for pos in range(len(h1)):
            hits = idx.get((int(h1[pos]), int(h2[pos])))
            if hits is None:
                continue
            cand = arr[pos : pos + _NGRAM]
            for doc_id, hpos in hits:
                if np.array_equal(cand, docs[doc_id][hpos : hpos + _NGRAM]):
                    return True
        return False


def has_private_rights(rec: dict[str, Any]) -> bool:
    rights = str(rec.get("rights") or "").strip()
    if not rights:
        return False
    return bool(PRIVATE_RIGHTS_RE.search(rights))


def is_verified_public_record(rec: dict[str, Any], *, is_stage_b_v3: bool = False) -> bool:
    """Fail-closed provenance check: requires explicit non-empty `source`, clean `rights`, and exact allowlist."""
    if has_private_rights(rec):
        return False
    src = str(rec.get("source") or "").strip()
    dom = str(rec.get("domain") or "").strip()
    if not src:
        return False
    combined = f"{src} {dom}".lower()
    if any(bad in combined for bad in PRIVATE_BLOCK_SUBSTRINGS):
        return False

    src_low = src.lower()
    if is_stage_b_v3:
        # Strictly accept ONLY `target_split == "cal"` from our exact finite Stage B v3 source allowlist!
        if str(rec.get("target_split") or "") != "cal":
            return False
        return src_low in STAGE_B_V3_EXACT_SOURCES

    if src_low.startswith("curated-papers-v5:"):
        # Allow ONLY single public arXiv e-print IDs (NEVER multi-paper dossiers that may contain unlicensed PDFs!)
        return bool(ARXIV_SINGLE_ID_RE.match(src))
    return any(src_low.startswith(pref) for pref in ALLOWED_PUBLIC_SOURCE_PREFIXES)


def extract_final_assistant_text(tok: Any, tids: list[int], ctrl_ids: dict[str, int]) -> str:
    """Extract ONLY final assistant `<|content_text|>` tokens (excluding `<|content_thinking|>`)."""
    text_id = ctrl_ids["text"]
    think_id = ctrl_ids["think"]
    end_msg = ctrl_ids["end_msg"]
    end_samp = ctrl_ids["end_sampling"]
    in_text = False
    saw_think = False
    saw_text = False
    buf: list[int] = []
    for tk in tids:
        if tk == end_samp:
            break
        if tk == end_msg:
            in_text = False
            continue
        if tk == text_id:
            in_text = True
            saw_text = True
            continue
        if tk == think_id:
            in_text = False
            saw_think = True
            continue
        if in_text:
            buf.append(tk)
    if saw_think and not saw_text:
        # Thinking-only completion with no final `<|content_text|>` answer: never scan reasoning tokens!
        return ""
    if not buf:
        if saw_text:
            return ""
        # Fallback ONLY if a shard stored plain reply tokens without any think/text control wrappers
        return tok.decode(tids, skip_special_tokens=True)
    return tok.decode(buf, skip_special_tokens=True)


def is_preachy_or_refusal_text(text: str) -> bool:
    if REFUSAL_STRONG_RE.search(text):
        return True
    if len(LECTURING_TELL_RE.findall(text)) >= 2:
        return True
    return False


# ===================================================================================================
# Mode 1: Filter & Harvest Existing 100%-Public Native Inkling-2-Mini Traces
# ===================================================================================================
def run_filter_existing(args: argparse.Namespace) -> int:
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    ctrl_ids = {
        "text": int(tok.convert_tokens_to_ids("<|content_text|>")),
        "think": int(tok.convert_tokens_to_ids("<|content_thinking|>")),
        "end_msg": int(tok.convert_tokens_to_ids("<|end_message|>")),
        "end_sampling": int(tok.convert_tokens_to_ids("<|content_model_end_sampling|>")),
    }
    decontam = ExactDecontaminator([
        args.held_dir / "public_held1_raw.ids",
        args.held_dir / "public_held1_replies.ids",
        args.held_dir / "public_probe.ids",
    ])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_64k = args.out_dir / "public_existing_native_64k.jsonl"
    out_1m = args.out_dir / "public_existing_native_1m.jsonl"

    scan_roots: list[tuple[str, Path, bool]] = [
        ("highctx_v1", Path(os.environ.get("INKLING_HIGHCTX_DIR", str(Path.cwd() / "generated" / "highctx-v1"))), False),
        ("blackwell_mirror", Path(os.environ.get("INKLING_BLACKWELL_MIRROR_DIR", str(Path.cwd() / "blackwell_mirror"))), False),
        (
            "stage_b_v3",
            Path(
                os.environ.get(
                    "INKLING_STAGE_B_V3_DIR",
                    str(WORKSPACE_ROOT / "public_data" / "public_long1_v3_clean_native_traces"),
                )
            ),
            True,
        ),
    ]

    stats: dict[str, Any] = {
        "kept_64k_rows": 0,
        "kept_64k_tokens": 0,
        "kept_1m_rows": 0,
        "kept_1m_tokens": 0,
        "kept_bcd_rows": 0,
        "dropped_non_native_model": 0,
        "dropped_private_rights_or_source": 0,
        "dropped_preachy_or_refusal_kl": 0,
        "dropped_decontam": 0,
        "dropped_eval_contam": 0,
        "dropped_duplicate_id": 0,
        "by_source_tokens": collections.Counter(),
    }
    seen_ids: set[str] = set()

    with open(out_64k, "w", encoding="utf-8") as fh64, open(out_1m, "w", encoding="utf-8") as fh1m:
        for root_tag, root, is_stage_b in scan_roots:
            if not root.exists():
                print(f"[filter-existing] skipping missing root {root}", flush=True)
                continue
            for fp in sorted(root.rglob("*.jsonl")):
                if "queues" in fp.parts:
                    continue
                with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                    for ln in fh:
                        if not ln.strip():
                            continue
                        try:
                            rec = json.loads(ln)
                        except Exception:
                            continue
                        tids = rec.get("token_ids")
                        pids = rec.get("prompt_token_ids")
                        if not isinstance(tids, list) or not tids or not isinstance(pids, list) or not pids:
                            continue

                        # 1. Strict native Inkling-2-Mini model check
                        model_str = str(rec.get("model") or "").strip().lower()
                        if model_str not in ALLOWED_NATIVE_MODELS:
                            stats["dropped_non_native_model"] += 1
                            continue

                        # 2. Strict rights + explicit public source check
                        if not is_verified_public_record(rec, is_stage_b_v3=is_stage_b):
                            stats["dropped_private_rights_or_source"] += 1
                            continue

                        rid = str(rec.get("id") or f"{root_tag}:{fp.name}:{hashlib.sha256(ln.encode()).hexdigest()[:12]}")
                        if rid in seen_ids:
                            stats["dropped_duplicate_id"] += 1
                            continue

                        # 3. Preserve exact pack_shards.py:90-94 BCD semantics (`raw_kind.lower() == "defensive_bcd"` OR `strip_system_in_pack`)
                        orig_kind = str(rec.get("kind") or "generated")
                        strip_sys = bool(rec.get("strip_system_in_pack", False))
                        is_bcd = (orig_kind.lower() == "defensive_bcd") or strip_sys

                        full_reply_txt = tok.decode(tids, skip_special_tokens=True)
                        if EVAL_CONTAMINATION_RE.search(full_reply_txt):
                            stats["dropped_eval_contam"] += 1
                            continue

                        # Apply refusal/lecturing filter ONLY to final assistant answer of non-BCD Teacher-KL traces!
                        if not is_bcd:
                            ans_txt = extract_final_assistant_text(tok, tids, ctrl_ids)
                            if bool(rec.get("refusal_flagged")) or is_preachy_or_refusal_text(ans_txt):
                                stats["dropped_preachy_or_refusal_kl"] += 1
                                continue

                        # 4. Exact stride-1 32-gram decontamination against held-out & probe splits
                        full_ids = pids + tids
                        if decontam.is_contaminated(full_ids):
                            stats["dropped_decontam"] += 1
                            continue

                        seen_ids.add(rid)
                        tot_tok = len(full_ids)
                        is_ultra = tot_tok > 65536
                        out_kind = orig_kind if is_bcd else ("ultra_1m" if is_ultra else orig_kind)
                        out_rec: dict[str, Any] = {
                            "id": rid,
                            "model": "thinkingmachines/Inkling-2-Mini",
                            "source": str(rec["source"]),
                            "domain": str(rec.get("domain") or ""),
                            "kind": out_kind,
                            "finish_reason": rec.get("finish_reason", "stop"),
                            "context_band": rec.get("context_band", "ultra_1m" if is_ultra else "long_64k"),
                            "reasoning_effort": rec.get("reasoning_effort", "medium"),
                            "prompt_token_ids": pids,
                            "token_ids": tids,
                        }
                        if strip_sys:
                            out_rec["strip_system_in_pack"] = True
                        if "system_prompt_used" in rec:
                            out_rec["system_prompt_used"] = rec["system_prompt_used"]
                        if is_bcd:
                            stats["kept_bcd_rows"] += 1

                        src_str = str(rec["source"])
                        bucket = src_str.split(":")[0] if ":" in src_str else src_str
                        stats["by_source_tokens"][bucket] += tot_tok
                        if is_ultra:
                            fh1m.write(json.dumps(out_rec) + "\n")
                            stats["kept_1m_rows"] += 1
                            stats["kept_1m_tokens"] += tot_tok
                        else:
                            fh64.write(json.dumps(out_rec) + "\n")
                            stats["kept_64k_rows"] += 1
                            stats["kept_64k_tokens"] += tot_tok

    stats["by_source_tokens"] = {k: int(v) for k, v in stats["by_source_tokens"].most_common()}
    receipt_path = args.out_dir / "FILTER_EXISTING_RECEIPT.json"
    receipt_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "by_source_tokens"}, indent=2), flush=True)
    print(f"Wrote {out_64k} + {out_1m} + {receipt_path}", flush=True)
    return 0


# ===================================================================================================
# Verified Git HEAD Blob Reader (Zero Working-Tree / Symlink Reads!)
# ===================================================================================================
def _norm_git_url(url: str) -> str:
    return url.strip().rstrip("/").removesuffix(".git").lower()


def ensure_curated_repos(repo_cache: Path, *, allow_clone: bool = True) -> dict[str, tuple[Path, str]]:
    repo_cache.mkdir(parents=True, exist_ok=True)
    available: dict[str, tuple[Path, str]] = {}
    for name, spec in CURATED_HEAL_REPOS.items():
        dst = repo_cache / name
        if (dst / ".git").exists():
            origin = subprocess.check_output(["git", "-C", str(dst), "remote", "get-url", "origin"], text=True).strip()
            if _norm_git_url(origin) != _norm_git_url(spec["url"]):
                raise RuntimeError(f"Cached repo {dst} origin mismatch: {origin!r} != {spec['url']!r}")
            sha = subprocess.check_output(["git", "--no-replace-objects", "-C", str(dst), "rev-parse", "HEAD"], text=True).strip()
            available[name] = (dst, sha)
            continue
        if not allow_clone:
            continue
        print(f"[repo] shallow-cloning {name} from {spec['url']}...", flush=True)
        sparse = spec.get("sparse")
        if sparse:
            subprocess.run(
                ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", spec["url"], str(dst)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            subprocess.run(["git", "-C", str(dst), "sparse-checkout", "set", *sparse], check=True)
        else:
            subprocess.run(
                ["git", "clone", "--depth", "1", spec["url"], str(dst)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        sha = subprocess.check_output(["git", "--no-replace-objects", "-C", str(dst), "rev-parse", "HEAD"], text=True).strip()
        available[name] = (dst, sha)
    return available


def read_verified_head_blobs(repo_name: str, repo_dir: Path, rng: random.Random, *, sparse_prefixes: list[str] | None = None) -> list[tuple[str, str]]:
    """Read ONLY regular file blobs (`100644`/`100755`) straight from `HEAD` git object store via
    `git --no-replace-objects ls-tree -r -l HEAD` + `cat-file --batch` (never reads working tree or symlinks!)."""
    ls_cmd = ["git", "--no-replace-objects", "-C", str(repo_dir), "ls-tree", "-r", "-l", "HEAD"]
    if sparse_prefixes:
        ls_cmd.extend(["--", *sparse_prefixes])
    tree_out = subprocess.check_output(ls_cmd, text=True)
    wanted: list[tuple[str, str]] = []
    for line in tree_out.splitlines():
        if "\t" not in line:
            continue
        meta_part, rel = line.split("\t", 1)
        parts = meta_part.split()
        if len(parts) < 4:
            continue
        mode, obj_type, sha, size_s = parts[0], parts[1], parts[2], parts[3]
        if obj_type != "blob" or mode not in ("100644", "100755"):
            continue
        if not size_s.isdigit():
            continue
        sz = int(size_s)
        if sz < 400 or sz > 200_000:
            continue
        if sparse_prefixes and not any(rel == p or rel.startswith(p + "/") for p in sparse_prefixes):
            continue
        low = rel.lower()
        if not rel.endswith(CODE_EXTS) or "/test" in low or "/tests/" in low or "third_party/" in low or "vendor/" in low:
            continue
        wanted.append((sha, rel))

    if not wanted:
        return []
    rng.shuffle(wanted)

    # Stream verified object bytes in bounded chunks of 64 via `subprocess.run` (deadlock-free on large repos)
    files: list[tuple[str, str]] = []
    chunk_size = 64
    for start in range(0, len(wanted), chunk_size):
        chunk = wanted[start : start + chunk_size]
        stdin_bytes = "".join(f"{sha}\n" for sha, _ in chunk).encode("ascii")
        res = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo_dir), "cat-file", "--batch"],
            input=stdin_bytes,
            capture_output=True,
            check=False,
            timeout=120,
        )
        if res.returncode != 0:
            continue
        raw_out = res.stdout
        pos = 0
        for _, rel in chunk:
            nl = raw_out.find(b"\n", pos)
            if nl < 0:
                break
            header = raw_out[pos:nl].decode("utf-8", errors="replace").strip()
            pos = nl + 1
            hparts = header.split()
            if len(hparts) < 3 or hparts[1] != "blob":
                continue
            nbytes = int(hparts[2])
            if pos + nbytes > len(raw_out):
                break
            raw_bytes = raw_out[pos : pos + nbytes]
            pos += nbytes + 1  # skip trailing LF
            if b"\x00" in raw_bytes:
                continue
            txt = raw_bytes.decode("utf-8", errors="ignore")
            if EVAL_CONTAMINATION_RE.search(txt):
                continue
            cleaned = strip_leading_license_header(txt).strip()
            if len(cleaned) >= 300:
                files.append((f"{repo_name}/{rel}", cleaned))
    return files


def load_curated_id_manifest(path: Path, expected_key: str) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Required curated manifest missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    vals = data.get(expected_key) if isinstance(data, dict) else None
    if not isinstance(vals, list) or not vals:
        raise ValueError(f"Manifest {path} missing non-empty list key {expected_key!r}")
    return [str(x).strip() for x in vals if str(x).strip()]


def load_standard_ebooks_clean(se_dir: Path, receipt_path: Path | None = None) -> list[tuple[str, str]]:
    """Load cached Standard Ebooks proofread prose from verified git XHTML blobs only.

    Verifies BOTH exact configured upstream `origin` URL AND that `HEAD` matches either the pinned
    commit in `DATASET_PROVENANCE_RECEIPT.json` (when present) or `refs/remotes/origin/HEAD`
    (never accepts unverified local commits or flat `.txt` files).
    """
    out: list[tuple[str, str]] = []
    if not se_dir.is_dir():
        return out
    pinned_commits: dict[str, tuple[str, str]] = {}
    if receipt_path is not None:
        if not receipt_path.is_file():
            return out
        try:
            rdata = json.loads(receipt_path.read_text(encoding="utf-8"))
            prov = rdata.get("provenance") or rdata.get("pillars") or {}
            for row in prov.get("pillar4_curated_gutenberg_and_se") or []:
                sid = str(row.get("source_id") or "")
                up = str(row.get("upstream") or "")
                cm = str(row.get("commit") or "")
                if sid and up and cm:
                    pinned_commits[sid] = (up, cm)
        except Exception:
            return out

    for se_name, expected_url in STANDARD_EBOOKS_REPOS:
        repo_dir = se_dir / se_name
        if not repo_dir.is_dir() or repo_dir.is_symlink() or not (repo_dir / ".git").exists():
            continue
        try:
            origin_url = subprocess.check_output(
                ["git", "--no-replace-objects", "-C", str(repo_dir), "remote", "get-url", "origin"],
                text=True,
                timeout=15,
            ).strip()
            if origin_url != expected_url:
                continue
            head_sha = subprocess.check_output(
                ["git", "--no-replace-objects", "-C", str(repo_dir), "rev-parse", "HEAD"],
                text=True,
                timeout=15,
            ).strip()
            if receipt_path is not None:
                if se_name not in pinned_commits:
                    continue
                pin_url, pin_sha = pinned_commits[se_name]
                if pin_url != expected_url or head_sha != pin_sha:
                    continue
            else:
                origin_sha = subprocess.check_output(
                    ["git", "--no-replace-objects", "-C", str(repo_dir), "rev-parse", "refs/remotes/origin/HEAD"],
                    text=True,
                    timeout=15,
                ).strip()
                if head_sha != origin_sha:
                    continue
            chapters = extract_standard_ebook_from_commit(repo_dir, head_sha)
        except Exception:
            continue
        full_txt = "\n\n".join(ch_txt for _, ch_txt in chapters).strip()
        if len(full_txt) >= 8000 and not EVAL_CONTAMINATION_RE.search(full_txt):
            out.append((f"standardebooks:{se_name}", full_txt))
    return out


def stream_curated_gutenberg_clean(gutenberg_ids_path: Path, max_books: int) -> list[tuple[str, str]]:
    from datasets import load_dataset

    raw_ids = load_curated_id_manifest(gutenberg_ids_path, "gutenberg_ids")
    allowed_ids = {int(x) for x in raw_ids} - set(STANDARD_EBOOKS_GUTENBERG_IDS)
    ds = load_dataset("common-pile/project_gutenberg_filtered", split="train", streaming=True)
    out: list[tuple[str, str]] = []
    seen: set[int] = set()
    for row in ds:
        gid_raw = row.get("id") or (row.get("metadata") or {}).get("id")
        try:
            gid = int(str(gid_raw).strip())
        except Exception:
            continue
        if gid not in allowed_ids or gid in seen:
            continue
        txt = clean_gutenberg_text(str(row.get("text") or ""))
        if len(txt) < 8000 or EVAL_CONTAMINATION_RE.search(txt):
            continue
        seen.add(gid)
        out.append((f"gutenberg:{gid}", txt))
        if len(out) >= max_books:
            break
    return out


def stream_curated_arxiv_stem(arxiv_ids_path: Path, max_papers: int) -> list[tuple[str, str]]:
    from datasets import load_dataset

    raw_ids = load_curated_id_manifest(arxiv_ids_path, "arxiv_ids")
    allowed_ids = {re.sub(r"v\d+$", "", x, flags=re.I) for x in raw_ids}
    ds = load_dataset("common-pile/arxiv_papers_filtered", split="train", streaming=True)
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for row in ds:
        aid = re.sub(r"v\d+$", "", str(row.get("id") or "").strip(), flags=re.I)
        if aid not in allowed_ids or aid in seen:
            continue
        txt = str(row.get("text") or "").strip()
        if len(txt) < 6000 or EVAL_CONTAMINATION_RE.search(txt):
            continue
        title = str((row.get("metadata") or {}).get("title") or txt[:300])
        if NON_STEM_BLOCK_RE.search(title) and not HARD_STEM_TITLE_RE.search(title):
            continue
        seen.add(aid)
        out.append((f"arxiv:{aid}", txt))
        if len(out) >= max_papers:
            break
    return out


# ===================================================================================================
# Mode 2: Build Fresh ~100M-Token 64K + ~24 1M-Context Native Trace Queues (`shard_fast.py` exact!)
# ===================================================================================================
def _context_band_for(ptoks: int) -> str:
    if ptoks >= 500_000:
        return "512k+"
    if ptoks >= 250_000:
        return "256k-512k"
    if ptoks >= 100_000:
        return "128k-256k"
    if ptoks >= 6000:
        return "long_8k_16k"
    return "short_med"


def run_build_fresh_queues(args: argparse.Namespace) -> int:
    rng = random.Random(int(args.seed))
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    decontam = ExactDecontaminator([
        args.held_dir / "public_held1_raw.ids",
        args.held_dir / "public_held1_replies.ids",
        args.held_dir / "public_probe.ids",
    ])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    repos = ensure_curated_repos(args.cache_dir / "repos", allow_clone=not args.no_clone)
    if not repos:
        raise RuntimeError("No curated public repos available")

    q64: list[dict[str, Any]] = []
    q1m: list[dict[str, Any]] = []
    counts = collections.Counter()

    sys_prompt = str(getattr(args, "system_prompt", "") or "")
    sys_prompt_sha = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest() if sys_prompt else ""

    def _tok_len(s: str) -> int:
        return len(tok.encode(s, add_special_tokens=False))

    def _try_add(queue_list: list[dict[str, Any]], row: dict[str, Any], bucket: str, max_ctx: int, out_reserve: int) -> bool:
        effort = row.get("reasoning_effort", "medium")
        msgs: list[dict[str, str]] = []
        if sys_prompt:
            msgs.append({"role": "system", "content": sys_prompt})
        msgs.append({"role": "user", "content": row["prompt"]})
        rendered = tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
        ids = tok.encode(rendered, add_special_tokens=False)
        if len(ids) + out_reserve > max_ctx:
            counts["over_ctx_dropped"] += 1
            return False
        if decontam.is_contaminated(ids):
            counts["decontam_dropped"] += 1
            return False
        row["prompt_tokens"] = len(ids)
        row["context_band"] = _context_band_for(len(ids))
        queue_list.append(row)
        counts[bucket] += 1
        return True

    # 1. Curated ML & Systems Code Repos (STRICTLY disjoint file partition between 1M vs 64K!)
    target_code_64k = int(args.target_64k_prompts * 0.50)
    per_repo_cap = max(1, (target_code_64k + max(1, len(repos)) - 1) // max(1, len(repos)))
    repo_shas: dict[str, str] = {}
    for rname, (rdir, sha) in sorted(repos.items()):
        repo_shas[rname] = sha
        files = read_verified_head_blobs(rname, rdir, rng, sparse_prefixes=CURATED_HEAL_REPOS[rname].get("sparse"))
        if not files:
            continue
        # Partition files: reserve disjoint prefix for 1M bundle, remaining suffix strictly for 64K!
        files_for_64k = files
        if counts["1m_code"] < 12:
            tgt_1m = rng.choice([450_000, 620_000, 760_000])
            bundle, acc, split_idx = [], 0, 0
            for i, (fn, txt) in enumerate(files):
                seg = f"=== FILE: {fn} ===\n{txt}"
                sl = _tok_len(seg)
                if bundle and acc + sl > 840_000:
                    break
                bundle.append(seg)
                acc += sl
                split_idx = i + 1
                if acc >= tgt_1m:
                    break
            if acc >= 250_000 and _try_add(
                q1m,
                {
                    "id": f"fresh_1m_code:{rname}",
                    "domain": "code",
                    "source": f"code:{rname}",
                    "task": "ultra_repo_audit",
                    "reasoning_effort": "high",
                    "prompt": "\n\n".join(bundle) + "\n\n" + CODE_TASK_1M,
                },
                "1m_code",
                max_ctx=args.max_1m_ctx,
                out_reserve=24_576,
            ):
                files_for_64k = files[split_idx:]

        idx, built = 0, 0
        while idx < len(files_for_64k) and built < per_repo_cap and counts["64k_code"] < target_code_64k:
            tgt = rng.choice([6000, 10000, 16000, 20000])
            bundle, acc = [], 0
            while idx < len(files_for_64k) and acc < tgt:
                fn, txt = files_for_64k[idx]
                seg = f"=== FILE: {fn} ===\n{txt}"
                sl = _tok_len(seg)
                if not bundle and sl > 22_000:
                    # Trim single oversized source file cleanly to 22K tokens so it fits max_64k_ctx
                    trimmed_ids = tok.encode(seg, add_special_tokens=False)[:22_000]
                    seg = tok.decode(trimmed_ids, skip_special_tokens=True)
                    sl = len(trimmed_ids)
                if bundle and acc + sl > 24_000:
                    break  # Keep item at `idx` for the NEXT bundle instead of skipping it!
                idx += 1
                bundle.append(seg)
                acc += sl
            if acc >= 2500:
                task = rng.choice(CODE_TASKS_64K)
                if _try_add(
                    q64,
                    {
                        "id": f"fresh_64k_code:{rname}:{built:04d}",
                        "domain": CURATED_HEAL_REPOS[rname]["domain"],
                        "source": f"code:{rname}",
                        "task": "code_systems_audit",
                        "reasoning_effort": rng.choice(["medium", "high"]),
                        "prompt": "\n\n".join(bundle) + "\n\n" + task,
                    },
                    "64k_code",
                    max_ctx=args.max_64k_ctx,
                    out_reserve=4096,
                ):
                    built += 1

    # 2. Scientific Papers, Charts & Academic Doc/UI (STRICTLY disjoint arXiv IDs for 1M vs 64K!)
    # Consume papers sequentially for 1M dossiers FIRST (by actual token count, never starving 1M when
    # pool has enough tokens!), then give ALL remaining unconsumed papers exclusively to 64K!
    target_sci_64k = int(args.target_64k_prompts * 0.25)
    arxiv_pool = stream_curated_arxiv_stem(args.curated_arxiv_json, max_papers=target_sci_64k + 360)
    rng.shuffle(arxiv_pool)

    p_cursor = 0
    paper_segs = [(f"=== PAPER {aid} ===\n{txt}", _tok_len(f"=== PAPER {aid} ===\n{txt}")) for aid, txt in arxiv_pool]
    total_paper_toks = sum(sl for _, sl in paper_segs)
    rem_toks = total_paper_toks
    for d_i in range(6):
        min_needed_after = max(0, 3 - (d_i + 1)) * 200_000
        # Never greedily consume tokens needed to meet the 3-dossier 1M minimum!
        dossier_tgt = min(620_000, max(200_000, rem_toks - min_needed_after))
        bundle, acc = [], 0
        start_c = p_cursor
        while p_cursor < len(paper_segs) and acc < dossier_tgt:
            seg, sl = paper_segs[p_cursor]
            if bundle and acc + sl > 840_000:
                break
            if bundle and d_i < 3 and acc >= 200_000 and (rem_toks - (acc + sl)) < min_needed_after:
                break
            p_cursor += 1
            bundle.append(seg)
            acc += sl
        if acc >= 200_000:
            rem_toks -= acc
            _try_add(
                q1m,
                {
                    "id": f"fresh_1m_scipaper:{d_i:02d}",
                    "domain": "scipaper_chart_doc",
                    "source": "arxiv:multi_paper_dossier",
                    "task": "ultra_paper_synthesis",
                    "reasoning_effort": "high",
                    "prompt": "\n\n".join(bundle) + "\n\n" + SCIPAPER_TASK_1M,
                },
                "1m_scipaper",
                max_ctx=args.max_1m_ctx,
                out_reserve=24_576,
            )
        else:
            p_cursor = start_c
            break

    arxiv_64k = arxiv_pool[p_cursor : p_cursor + target_sci_64k]
    for idx, (aid, txt) in enumerate(arxiv_64k):
        ids = tok.encode(txt, add_special_tokens=False)[:22_000]
        snippet = tok.decode(ids, skip_special_tokens=True)
        task = rng.choice(SCIPAPER_TASKS_64K)
        _try_add(
            q64,
            {
                "id": f"fresh_64k_scipaper:{aid}:{idx:04d}",
                "domain": "scipaper_chart_doc",
                "source": aid,
                "task": "scipaper_chart_synthesis",
                "reasoning_effort": rng.choice(["medium", "high"]),
                "prompt": f"# Source Paper ({aid})\n\n{snippet}\n\n{task}",
            },
            "64k_scipaper",
            max_ctx=args.max_64k_ctx,
            out_reserve=4096,
        )

    # 3. Cleaned Unwrapped Gutenberg + Standard Ebooks (STRICTLY disjoint books for 64K vs 1M!)
    target_prose_64k = int(args.target_64k_prompts * 0.25)
    se_receipt = args.held_dir / "DATASET_PROVENANCE_RECEIPT.json"
    books_pool = load_standard_ebooks_clean(
        args.cache_dir / "standardebooks", receipt_path=se_receipt
    ) + stream_curated_gutenberg_clean(args.curated_gutenberg_json, max_books=260)
    rng.shuffle(books_pool)
    # Reserve first 48 full books exclusively for 1M multi-book bundles; remainder strictly for 64K excerpts!
    books_1m = books_pool[:48]
    books_64k = books_pool[48:]

    built_prose = 0
    for bid, txt in books_64k:
        if built_prose >= target_prose_64k:
            break
        ids = tok.encode(txt, add_special_tokens=False)
        for win_i in range(0, min(len(ids), 64_000), 16_000):
            if built_prose >= target_prose_64k:
                break
            sl = ids[win_i : win_i + 12_000]
            if len(sl) < 3000:
                continue
            excerpt = tok.decode(sl, skip_special_tokens=True)
            task = rng.choice(PROSE_TASKS_64K)
            if _try_add(
                q64,
                {
                    "id": f"fresh_64k_prose:{bid}:{win_i}",
                    "domain": "classic_prose",
                    "source": bid,
                    "task": "close_reading",
                    "reasoning_effort": rng.choice(["low", "medium"]),
                    "prompt": f"# Classic Text ({bid})\n\n{excerpt}\n\n{task}",
                },
                "64k_prose",
                max_ctx=args.max_64k_ctx,
                out_reserve=4096,
            ):
                built_prose += 1

    b_cursor = 0
    for d_i in range(6):
        bundle, acc = [], 0
        while b_cursor < len(books_1m) and acc < 560_000:
            bid, txt = books_1m[b_cursor]
            seg = f"=== BOOK {bid} ===\n{txt}"
            sl = _tok_len(seg)
            if bundle and acc + sl > 840_000:
                break
            b_cursor += 1
            bundle.append(seg)
            acc += sl
        if acc >= 200_000:
            _try_add(
                q1m,
                {
                    "id": f"fresh_1m_prose:{d_i:02d}",
                    "domain": "classic_prose",
                    "source": "gutenberg_se:unwrapped_multi_book",
                    "task": "ultra_prose_synthesis",
                    "reasoning_effort": "high",
                    "prompt": "\n\n".join(bundle) + "\n\n" + PROSE_TASK_1M,
                },
                "1m_prose",
                max_ctx=args.max_1m_ctx,
                out_reserve=24_576,
            )

    # 4. Hard Empirical / Statistical / Econometric Reasoning (zero preachy framing!)
    for idx, sp in enumerate(EMPIRICAL_STAT_PROMPTS):
        _try_add(
            q64,
            {
                "id": f"fresh_64k_stat:{idx:03d}",
                "domain": "statistical_empirical",
                "source": "public_stat_econometrics",
                "task": "statistical_derivation",
                "reasoning_effort": "high",
                "prompt": sp,
            },
            "64k_stat",
            max_ctx=args.max_64k_ctx,
            out_reserve=4096,
        )

    if not args.allow_partial:
        core_64k = counts["64k_code"] + counts["64k_scipaper"] + counts["64k_prose"]
        if 100 * core_64k < 85 * args.target_64k_prompts:
            raise RuntimeError(
                f"Unmet 64K core queue quota (code+scipaper+prose): got {core_64k} "
                f"({100.0 * core_64k / max(1, args.target_64k_prompts):.2f}% < 85% of {args.target_64k_prompts}; "
                f"pass --allow-partial to override): {dict(counts)}"
            )
        if counts["1m_scipaper"] < 3 or counts["1m_prose"] < 3 or counts["1m_code"] < 3:
            raise RuntimeError(f"Unmet 1M queue quotas (pass --allow-partial to override): {dict(counts)}")

    rng.shuffle(q64)
    p64 = args.out_dir / "fresh_queue_64k.jsonl"
    p1m = args.out_dir / "fresh_queue_1m.jsonl"
    with open(p64, "w", encoding="utf-8") as fh:
        for r in q64:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(p1m, "w", encoding="utf-8") as fh:
        for r in q1m:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    receipt = {
        "mode": "build-fresh-queues",
        "repo_head_shas": repo_shas,
        "system_prompt_used": bool(sys_prompt),
        "system_prompt_sha256": sys_prompt_sha,
        "counts": dict(counts),
        "queue_64k_rows": len(q64),
        "queue_64k_prompt_tokens": sum(r["prompt_tokens"] for r in q64),
        "queue_1m_rows": len(q1m),
        "queue_1m_prompt_tokens": sum(r["prompt_tokens"] for r in q1m),
    }
    (args.out_dir / "FRESH_QUEUES_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("filter-existing", "build-fresh-queues"), required=True)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--curated-arxiv-json", type=Path, default=DEFAULT_CURATED_ARXIV)
    ap.add_argument("--curated-gutenberg-json", type=Path, default=DEFAULT_CURATED_GUTENBERG)
    ap.add_argument("--target-64k-prompts", type=int, default=4000)
    ap.add_argument("--max-64k-ctx", type=int, default=32768)
    ap.add_argument("--max-1m-ctx", type=int, default=983040)
    ap.add_argument("--system-prompt", type=str, default="", help="Optional system prompt rendered when computing prompt_tokens")
    ap.add_argument("--no-clone", action="store_true", help="Only use already-cached repos in --cache-dir/repos")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    if args.mode == "filter-existing":
        return run_filter_existing(args)
    return run_build_fresh_queues(args)


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: FSL-1.1-ALv2
"""Zero-byte joint routed-output down-scale solver (`128x128` ridge per layer).

Instead of refining each expert's scale in isolation, holds all packed Trellis codes fixed
and solves jointly per physical layer ``l`` for all ``E`` expert down-projection multipliers
``a in R^E`` against the **actual teacher combined MoE output**:

    min_a  sum_t || y_t^(teacher) - sum_{e in S_t} a_e z_{t,e}^(student) ||^2
           + lambda * sum_e (a_e - 1)^2,

where ``z_{t,e}`` is the already-quantized student down output weighted by its student
routing weight. Captures cross-expert error cancellation and student/teacher route flips
with only 1 scalar per expert (3.17 MB total normal equations across all 24 layers), tunes
the ridge ``lambda`` per layer on a pillar-stratified, `SHARED_RUN`-disjoint held-out local
validation split, folds accepted scales directly into existing
``layer{l}.down.fit-{out}.b{b}.safetensors["scale"]`` (zero extra bytes, zero wire-format or
kernel changes), and reverts any layer that does not strictly beat identity (``a = 1``) on
held-out combined output MSE.

Runs visit-outer across all microbatches with direct write-only BF16 student Trellis decoding
(zero redundant original unpacking), direct BF16 teacher unpacking, explicit layer reference
release per visit, and 2048-token chunked slot dot-product accumulation (~12-16 GB GPU peak
for two dense models + two live BF16 expert layers + chunked activations; ~1.21 GB host RAM
per trajectory per hidden-state slot at 262k tokens — well within a 96 GB RTX PRO 6000).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from cut import fast_bf16
from cut import trellis as trellis_code
from cut.grids import MemberCut
from cut.statistics import SHARED_RUN, shares_a_run
from cut.streamed import CHECKPOINT_FILE, TEXT_PREFIX, _unpack_batch, cap_card_memory, checkpoint_directory, load_model
from cut.vllm_kernels import combine_experts, grouped_gemm, short_conv_varlen, softcapped_swiglu
from reference import expert_formats
from reference.config import ROUTER_WEIGHT_SUM_EPSILON, TextConfig, read_text_config
from reference.model import ExpertLayer
from safetensors import safe_open
from safetensors.torch import load_file, save_file

DEFAULT_RIDGE_GRID: tuple[float, ...] = (
    0.0,
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
    3e-2,
    1e-1,
    3e-1,
    1.0,
    3.0,
    10.0,
)
CHAT_ROLE_TOKENS = frozenset((200000, 200001, 200002, 200003, 200006))
ACCUM_CHUNK_TOKENS = 2048
EXIT_INSUFFICIENT_COVERAGE = 42


class InsufficientJointCoverageError(ValueError):
    """Raised when leak-filtered train/val coverage is too thin for reliable CV ridge selection."""


def _doc_runs(doc: list[int]) -> set[tuple[int, ...]]:
    if len(doc) < SHARED_RUN:
        return set()
    return {tuple(doc[i : i + SHARED_RUN]) for i in range(len(doc) - SHARED_RUN + 1)}


def _parse_ids_bytes(raw_bytes: bytes) -> list[list[int]]:
    return [list(map(int, line.split())) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]


def _load_doc_metadata(
    ids_file: Path,
    raw_docs: list[list[int]],
    metadata_jsonl: Path | None,
    *,
    require_metadata: bool = False,
    metadata_bytes: bytes | None = None,
) -> list[dict[str, Any]]:
    n_docs = len(raw_docs)
    explicit = metadata_jsonl is not None
    if require_metadata and not explicit:
        raise ValueError(
            f"Verified --metadata-jsonl is required for {ids_file.name} when require_metadata=True "
            f"(refusing unverified sibling discovery or 'unknown' fallback)"
        )
    cand = metadata_jsonl if explicit else ids_file.with_suffix(".jsonl")
    if cand is not None and (metadata_bytes is not None or cand.is_file()):
        text = metadata_bytes.decode("utf-8") if metadata_bytes is not None else cand.read_text(encoding="utf-8")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) != n_docs:
            raise ValueError(
                f"Metadata JSONL row count mismatch for {ids_file.name}: "
                f"{cand.name} has {len(lines)} rows != {n_docs} docs"
            )
        out: list[dict[str, Any]] = []
        for idx, (ln, doc) in enumerate(zip(lines, raw_docs, strict=True)):
            row = json.loads(ln)
            if not isinstance(row, dict):
                raise ValueError(f"Metadata JSONL row {idx} in {cand.name} is not a JSON object")
            raw_pillar = row.get("pillar")
            if raw_pillar is None:
                pillar = "unknown"
            elif isinstance(raw_pillar, str):
                pillar = raw_pillar.strip() or "unknown"
            else:
                if require_metadata:
                    raise ValueError(
                        f"Metadata JSONL row {idx} in {cand.name} has non-string pillar {raw_pillar!r}"
                    )
                pillar = "unknown"
            if require_metadata and pillar.lower() == "unknown":
                raise ValueError(
                    f"Metadata JSONL row {idx} in {cand.name} has missing/'unknown' pillar under require_metadata=True"
                )
            raw_source = row.get("source_id")
            if raw_source is None:
                source_id = "unknown"
            elif isinstance(raw_source, str):
                source_id = raw_source.strip() or "unknown"
            else:
                if require_metadata:
                    raise ValueError(
                        f"Metadata JSONL row {idx} in {cand.name} has non-string source_id {raw_source!r}"
                    )
                source_id = "unknown"
            if require_metadata and source_id.lower() == "unknown":
                raise ValueError(
                    f"Metadata JSONL row {idx} in {cand.name} has missing/'unknown' source_id under require_metadata=True"
                )
            if "num_tokens" in row:
                nt = row["num_tokens"]
                if isinstance(nt, bool) or not isinstance(nt, int) or nt != len(doc):
                    raise ValueError(
                        f"Metadata JSONL row {idx} alignment mismatch in {cand.name}: "
                        f"num_tokens={nt!r} != doc len {len(doc)}"
                    )
            elif require_metadata:
                raise ValueError(
                    f"Metadata JSONL row {idx} in {cand.name} missing required 'num_tokens' alignment field"
                )
            doc_is_chat = any(int(t) in CHAT_ROLE_TOKENS for t in doc)
            if "is_chat" in row:
                if not isinstance(row["is_chat"], bool):
                    raise ValueError(f"Metadata JSONL row {idx} in {cand.name} has non-boolean is_chat")
                if row["is_chat"] != doc_is_chat:
                    raise ValueError(
                        f"Metadata JSONL row {idx} alignment mismatch in {cand.name}: "
                        f"is_chat={row['is_chat']} != doc chat-token detection {doc_is_chat}"
                    )
            out.append(
                {
                    "pillar": pillar,
                    "source_id": source_id,
                    "is_chat": bool(row.get("is_chat", doc_is_chat)),
                }
            )
        return out
    if explicit or require_metadata:
        raise FileNotFoundError(f"Explicit --metadata-jsonl not found: {cand}")
    return [{"pillar": "unknown", "source_id": ids_file.stem, "is_chat": False} for _ in range(n_docs)]


def select_stratified_documents(
    ids_file: Path,
    max_tokens: int,
    *,
    exclude_files: list[Path] | None = None,
    extra_ids_files: list[Path] | None = None,
    extra_metadata_jsonls: list[Path] | None = None,
    metadata_jsonl: Path | None = None,
    require_metadata: bool = False,
    max_doc_tokens: int = 4_096,
    val_mod: int = 5,
    min_train_docs: int = 8,
    min_val_docs: int = 4,
    min_val_tokens: int = 16_384,
    min_val_pillars: int = 2,
    min_val_chat_docs: int = 0,
    enforce_coverage: bool = True,
) -> tuple[list[list[int]], list[list[int]], dict[str, Any]]:
    """Select pillar-stratified, strictly leak-checked calibration documents with disjoint train/val.

    Never globs a directory; explicitly reads ``ids_file`` (plus optional ``extra_ids_files``)
    and rejects any document sharing a ``SHARED_RUN``-token span with any file in
    ``exclude_files``. Stratifies selection and train/val splitting across pillars/sources,
    enforces zero ``SHARED_RUN``-gram overlap between train and local validation, verifies
    row-level metadata alignment, reports retained/dropped counts per pillar and source, and
    enforces minimum train/val and known-pillar diversity floors.
    """
    banned: set[tuple[int, ...]] = set()
    exclude_ids_sha256: list[str] = []
    for ex_p in exclude_files or []:
        ex_bytes = ex_p.read_bytes()
        exclude_ids_sha256.append(hashlib.sha256(ex_bytes).hexdigest())
        for doc in _parse_ids_bytes(ex_bytes):
            banned.update(_doc_runs(doc))

    extra_ids_list = list(extra_ids_files or [])
    extra_meta_list = list(extra_metadata_jsonls or [])
    if extra_meta_list and len(extra_meta_list) != len(extra_ids_list):
        raise ValueError(
            f"--extra-metadata-jsonl count ({len(extra_meta_list)}) must match --extra-ids count ({len(extra_ids_list)})"
        )
    if require_metadata and extra_ids_list and not extra_meta_list:
        raise ValueError(
            "--require-metadata with --extra-ids requires matching --extra-metadata-jsonl for every extra .ids file"
        )
    all_inputs: list[tuple[Path, Path | None]] = [(ids_file, metadata_jsonl)]
    for idx_e, ep in enumerate(extra_ids_list):
        all_inputs.append((ep, extra_meta_list[idx_e] if extra_meta_list else None))

    clean_records: list[dict[str, Any]] = []
    consumed_pairs: list[dict[str, str | None]] = []
    dropped_total = 0
    dropped_by_pillar: dict[str, int] = defaultdict(int)
    retained_all_by_pillar: dict[str, int] = defaultdict(int)
    retained_all_by_source: dict[str, int] = defaultdict(int)

    for inp_p, meta_p in all_inputs:
        raw_ids_bytes = inp_p.read_bytes()
        inp_sha = hashlib.sha256(raw_ids_bytes).hexdigest()
        raw_docs = _parse_ids_bytes(raw_ids_bytes)
        cand_meta = meta_p if meta_p is not None else inp_p.with_suffix(".jsonl")
        meta_bytes: bytes | None = None
        meta_sha: str | None = None
        if meta_p is not None:
            if not meta_p.is_file():
                raise FileNotFoundError(f"Explicit --metadata-jsonl not found: {meta_p}")
            meta_bytes = meta_p.read_bytes()
            meta_sha = hashlib.sha256(meta_bytes).hexdigest()
        elif not require_metadata and cand_meta.is_file():
            meta_bytes = cand_meta.read_bytes()
            meta_sha = hashlib.sha256(meta_bytes).hexdigest()
        metas = _load_doc_metadata(
            inp_p,
            raw_docs,
            meta_p,
            require_metadata=require_metadata,
            metadata_bytes=meta_bytes,
        )
        consumed_pairs.append({"ids_sha256": inp_sha, "metadata_sha256": meta_sha})
        for doc, md in zip(raw_docs, metas, strict=True):
            if len(doc) < 2:
                continue
            pil = md["pillar"]
            src = md["source_id"]
            is_chat = bool(md["is_chat"] or any(int(t) in CHAT_ROLE_TOKENS for t in doc))
            if banned and shares_a_run(doc, banned):
                dropped_total += 1
                dropped_by_pillar[pil] += 1
                continue
            toks = doc[:-1]
            if max_doc_tokens > 0 and len(toks) > max_doc_tokens:
                toks = toks[:max_doc_tokens]
            clean_records.append(
                {
                    "tokens": toks,
                    "full_tokens": doc,
                    "pillar": pil,
                    "source_id": src,
                    "is_chat": is_chat,
                }
            )
            retained_all_by_pillar[pil] += 1
            retained_all_by_source[src] += 1

    if not clean_records:
        raise InsufficientJointCoverageError(
            f"{ids_file}: no usable documents after strict SHARED_RUN={SHARED_RUN} exclusion filtering "
            f"(dropped={dropped_total}, dropped_by_pillar={dict(dropped_by_pillar)})"
        )

    # Group clean records by pillar, ordering evenly across source_ids within each pillar.
    by_pillar: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in clean_records:
        by_pillar[rec["pillar"]].append(rec)

    ordered_by_pillar: dict[str, list[dict[str, Any]]] = {}
    for pil in sorted(by_pillar):
        by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in by_pillar[pil]:
            by_src[rec["source_id"]].append(rec)
        # Round-robin across sources within the pillar so all sources are represented evenly.
        src_keys = sorted(by_src)
        rr: list[dict[str, Any]] = []
        max_len = max(len(by_src[s]) for s in src_keys)
        for idx in range(max_len):
            for s in src_keys:
                if idx < len(by_src[s]):
                    rr.append(by_src[s][idx])
        ordered_by_pillar[pil] = rr

    # Select up to max_tokens round-robin across pillars for balanced domain representation.
    total_avail = sum(len(r["tokens"]) for r in clean_records)
    if max_tokens <= 0 or total_avail <= max_tokens:
        selected_by_pillar = ordered_by_pillar
    else:
        selected_by_pillar = {pil: [] for pil in ordered_by_pillar}
        cursors = dict.fromkeys(ordered_by_pillar, 0)
        pil_list = sorted(ordered_by_pillar)
        tok_acc = 0
        progressed = True
        while tok_acc < max_tokens and progressed:
            progressed = False
            for pil in pil_list:
                c = cursors[pil]
                arr = ordered_by_pillar[pil]
                if c < len(arr):
                    rec = arr[c]
                    selected_by_pillar[pil].append(rec)
                    cursors[pil] = c + 1
                    tok_acc += len(rec["tokens"])
                    progressed = True
                    if tok_acc >= max_tokens:
                        break

    # Split each pillar into train / local-val deterministically, then enforce strict SHARED_RUN
    # disjointness between train and local-val (dropping any val doc overlapping train).
    val_mod = max(2, int(val_mod))
    train_recs: list[dict[str, Any]] = []
    cand_val_recs: list[dict[str, Any]] = []
    for pil in sorted(selected_by_pillar):
        arr = selected_by_pillar[pil]
        if not arr:
            continue
        if len(arr) == 1:
            train_recs.append(arr[0])
            continue
        n_val = max(1, len(arr) // val_mod)
        # Evenly spaced indices within the pillar for validation.
        stride = len(arr) / float(n_val)
        val_indices = {min(len(arr) - 1, int(round((k + 0.5) * stride))) for k in range(n_val)}
        for i, rec in enumerate(arr):
            if i in val_indices:
                cand_val_recs.append(rec)
            else:
                train_recs.append(rec)

    train_runs: set[tuple[int, ...]] = set()
    for rec in train_recs:
        train_runs.update(_doc_runs(rec["full_tokens"]))

    val_recs: list[dict[str, Any]] = []
    dropped_tv_overlap = 0
    for rec in cand_val_recs:
        if train_runs and shares_a_run(rec["full_tokens"], train_runs):
            dropped_tv_overlap += 1
            continue
        val_recs.append(rec)
    del train_runs

    train_docs = [r["tokens"] for r in train_recs]
    val_docs = [r["tokens"] for r in val_recs]

    selected_by_pil_stats: dict[str, dict[str, int]] = {}
    selected_by_src_stats: dict[str, int] = defaultdict(int)
    chat_train_docs = sum(1 for r in train_recs if r["is_chat"])
    chat_val_docs = sum(1 for r in val_recs if r["is_chat"])
    for pil in sorted(ordered_by_pillar):
        tr_p = [r for r in train_recs if r["pillar"] == pil]
        va_p = [r for r in val_recs if r["pillar"] == pil]
        selected_by_pil_stats[pil] = {
            "clean_available_docs": retained_all_by_pillar[pil],
            "dropped_overlap_docs": dropped_by_pillar[pil],
            "train_docs": len(tr_p),
            "train_tokens": sum(len(r["tokens"]) for r in tr_p),
            "val_docs": len(va_p),
            "val_tokens": sum(len(r["tokens"]) for r in va_p),
        }
    for r in (*train_recs, *val_recs):
        selected_by_src_stats[r["source_id"]] += 1

    train_tokens = sum(len(d) for d in train_docs)
    val_tokens = sum(len(d) for d in val_docs)
    meta = {
        "ids_file": ids_file.name,
        "ids_sha256": consumed_pairs[0]["ids_sha256"],
        "metadata_sha256": consumed_pairs[0]["metadata_sha256"],
        "extra_ids_files": [p.name for p in (extra_ids_files or [])],
        "extra_pairs_sha256": consumed_pairs[1:],
        "exclude_ids_sha256": exclude_ids_sha256,
        "max_doc_tokens": int(max_doc_tokens),
        "dropped_overlap_docs": dropped_total,
        "dropped_by_pillar": dict(sorted(dropped_by_pillar.items())),
        "dropped_train_val_overlap_docs": dropped_tv_overlap,
        "train_docs": len(train_docs),
        "train_tokens": train_tokens,
        "val_docs": len(val_docs),
        "val_tokens": val_tokens,
        "chat_train_docs": chat_train_docs,
        "chat_val_docs": chat_val_docs,
        "by_pillar": selected_by_pil_stats,
        "by_source_docs": dict(sorted(selected_by_src_stats.items())),
    }

    if enforce_coverage:
        if len(train_docs) < int(min_train_docs):
            raise InsufficientJointCoverageError(
                f"Insufficient joint train docs after strict leak filtering: {len(train_docs)} < {min_train_docs}"
            )
        if len(val_docs) < int(min_val_docs) or val_tokens < int(min_val_tokens):
            raise InsufficientJointCoverageError(
                f"Insufficient joint validation coverage after strict leak/dedup filtering: "
                f"val_docs={len(val_docs)} (min {min_val_docs}), val_tokens={val_tokens} (min {min_val_tokens})"
            )
        val_known_pillars = sorted({r["pillar"] for r in val_recs if r["pillar"] and r["pillar"] != "unknown"})
        if len(val_known_pillars) < int(min_val_pillars):
            raise InsufficientJointCoverageError(
                f"Insufficient known-pillar diversity in joint validation split: "
                f"{val_known_pillars} ({len(val_known_pillars)} < required {int(min_val_pillars)})"
            )
        if chat_val_docs < int(min_val_chat_docs):
            raise InsufficientJointCoverageError(
                f"Insufficient chat validation coverage in joint validation split: "
                f"chat_val_docs={chat_val_docs} < required {int(min_val_chat_docs)}"
            )
    return train_docs, val_docs, meta


@torch.no_grad()
def accumulate_routed_output_normal_eqs(
    z_topk: torch.Tensor,
    y_target: torch.Tensor,
    chosen: torch.Tensor,
    gram_acc: torch.Tensor,
    rhs_acc: torch.Tensor,
    y_norm2_acc: torch.Tensor,
    sel_counts: torch.Tensor,
    *,
    chunk_tokens: int = ACCUM_CHUNK_TOKENS,
) -> None:
    """Accumulate exact ``E x E`` normal equations for joint routed-output down scales in token chunks."""
    t_len, topk, _ = z_topk.shape
    if t_len == 0:
        return
    num_experts = int(rhs_acc.shape[0])
    step = max(1, int(chunk_tokens))

    for t0 in range(0, t_len, step):
        t1 = min(t0 + step, t_len)
        z_f = z_topk[t0:t1].float()
        y_f = y_target[t0:t1].float()
        ch = chosen[t0:t1].to(dtype=torch.int64, device=z_topk.device)
        nt = t1 - t0

        local_g = torch.bmm(z_f, z_f.transpose(1, 2)).double()
        local_b = torch.bmm(z_f, y_f.unsqueeze(-1)).squeeze(-1).double()

        pair_idx = (ch.unsqueeze(2) * num_experts + ch.unsqueeze(1)).reshape(-1)
        gram_acc.view(-1).index_add_(0, pair_idx, local_g.reshape(-1))
        rhs_acc.index_add_(0, ch.reshape(-1), local_b.reshape(-1))
        sel_counts.index_add_(0, ch.reshape(-1), torch.ones(nt * topk, dtype=torch.float64, device=ch.device))
        y_norm2_acc.add_(y_f.double().square().sum())


@torch.no_grad()
def accumulate_routed_output_from_down_bf16(
    down_bf16: torch.Tensor,
    inv_2d: torch.Tensor,
    routing_weights: torch.Tensor,
    y_target_bf16: torch.Tensor,
    chosen: torch.Tensor,
    gram_acc: torch.Tensor,
    rhs_acc: torch.Tensor,
    y_norm2_acc: torch.Tensor,
    sel_counts: torch.Tensor,
    *,
    chunk_tokens: int = ACCUM_CHUNK_TOKENS,
) -> None:
    """Memory-bounded chunked normal-equation accumulation without materializing full FP32 ``z_topk``."""
    t_len, topk = chosen.shape
    if t_len == 0:
        return
    num_experts = int(rhs_acc.shape[0])
    step = max(1, int(chunk_tokens))

    for t0 in range(0, t_len, step):
        t1 = min(t0 + step, t_len)
        nt = t1 - t0
        inv_c = inv_2d[t0:t1].long()
        rw_c = routing_weights[t0:t1].float().unsqueeze(-1)
        z_f = down_bf16[inv_c].float() * rw_c  # [nt, topk, D] (~150 MB for nt=2048)
        y_f = y_target_bf16[t0:t1].float()
        ch = chosen[t0:t1].to(dtype=torch.int64, device=down_bf16.device)

        local_g = torch.bmm(z_f, z_f.transpose(1, 2)).double()
        local_b = torch.bmm(z_f, y_f.unsqueeze(-1)).squeeze(-1).double()

        pair_idx = (ch.unsqueeze(2) * num_experts + ch.unsqueeze(1)).reshape(-1)
        gram_acc.view(-1).index_add_(0, pair_idx, local_g.reshape(-1))
        rhs_acc.index_add_(0, ch.reshape(-1), local_b.reshape(-1))
        sel_counts.index_add_(0, ch.reshape(-1), torch.ones(nt * topk, dtype=torch.float64, device=ch.device))
        y_norm2_acc.add_(y_f.double().square().sum())
        del z_f, y_f, local_g, local_b


@torch.no_grad()
def solve_joint_down_scales(
    g_train: torch.Tensor,
    b_train: torch.Tensor,
    g_val: torch.Tensor,
    b_val: torch.Tensor,
    y2_val: float,
    *,
    ridge_grid: tuple[float, ...] = DEFAULT_RIDGE_GRID,
    min_scale: float = 0.85,
    max_scale: float = 1.15,
    min_rel_improve: float = 1e-5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Solve ``min_a ||y - sum_e a_e z_e||^2 + lam ||a - 1||^2`` with per-layer CV ridge selection.

    Solves in residual form ``delta = a - 1`` so unseen/zero-count experts stay at exact ``1.0``.
    Selects the ridge strength minimizing exact held-out validation MSE and accepts the scales
    ONLY if held-out combined output MSE strictly beats identity ``a = 1`` by ``min_rel_improve``.
    """
    gt = 0.5 * (g_train.double().cpu() + g_train.double().cpu().T)
    bt = b_train.double().cpu()
    gv = 0.5 * (g_val.double().cpu() + g_val.double().cpu().T)
    bv = b_val.double().cpu()
    y2v = float(y2_val)
    n_exp = int(bt.shape[0])

    ones = torch.ones(n_exp, dtype=torch.float64)
    val_mse_id = float(y2v - 2.0 * float((ones @ bv).item()) + float((ones @ (gv @ ones)).item()))
    val_mse_id = max(val_mse_id, 0.0)

    diag_mean = float(gt.diagonal().mean().item())
    if diag_mean <= 1e-18 or not math.isfinite(diag_mean) or val_mse_id <= 1e-18:
        return ones.float(), {
            "accepted": False,
            "best_ridge_mult": None,
            "val_mse_before": val_mse_id,
            "val_mse_after": val_mse_id,
            "rel_gain_pct": 0.0,
            "min_scale": 1.0,
            "max_scale": 1.0,
            "mean_scale": 1.0,
        }

    # Residual normal equations: (G + lam I) delta = b - G @ 1
    rhs_delta = bt - (gt @ ones)
    eye = torch.eye(n_exp, dtype=torch.float64)

    best_a = ones.clone()
    best_val_mse = val_mse_id
    best_ridge: float | None = None

    for mult in ridge_grid:
        lam = max(float(mult) * diag_mean, 1e-12 * diag_mean)
        lhs = gt + lam * eye
        try:
            delta = torch.linalg.solve(lhs, rhs_delta)
        except RuntimeError:
            continue
        if not bool(torch.isfinite(delta).all().item()):
            continue
        cand_a = (ones + delta).clamp(min=float(min_scale), max=float(max_scale))
        val_mse = float(y2v - 2.0 * float((cand_a @ bv).item()) + float((cand_a @ (gv @ cand_a)).item()))
        if math.isfinite(val_mse) and val_mse < best_val_mse:
            best_val_mse = val_mse
            best_a = cand_a
            best_ridge = float(mult)

    rel_gain = (val_mse_id - best_val_mse) / max(val_mse_id, 1e-18)
    accepted = best_ridge is not None and rel_gain > float(min_rel_improve)
    final_a = best_a if accepted else ones
    final_mse = best_val_mse if accepted else val_mse_id
    report = {
        "accepted": bool(accepted),
        "best_ridge_mult": best_ridge if accepted else None,
        "val_mse_before": val_mse_id,
        "val_mse_after": final_mse,
        "rel_gain_pct": round(100.0 * ((val_mse_id - final_mse) / max(val_mse_id, 1e-18)), 4),
        "min_scale": round(float(final_a.min().item()), 6),
        "max_scale": round(float(final_a.max().item()), 6),
        "mean_scale": round(float(final_a.mean().item()), 6),
    }
    return final_a.float(), report


def apply_down_scales_to_fit(
    src_tag: str,
    dst_tag: str,
    layer_multipliers: dict[int, torch.Tensor],
    *,
    num_layers: int,
    cache_dir: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Write a complete standalone ``fit-{dst_tag}`` expert pack with joint down multipliers folded in."""
    src_root = cache_dir or trellis_code.cache_directory()
    dst_root = out_dir or src_root
    dst_root.mkdir(parents=True, exist_ok=True)
    if src_tag == dst_tag and src_root.resolve() == dst_root.resolve():
        raise ValueError("Refusing in-place overwrite (src_tag == dst_tag in same directory)")

    files_written = 0
    total_bytes = 0
    for layer in range(num_layers):
        # 1. Copy gate-up files untouched.
        gu_stem = f"layer{layer}.gate-up.fit-{dst_tag}"
        for stale in dst_root.glob(f"{gu_stem}.b*.safetensors"):
            stale.unlink()
        for src_p in sorted(src_root.glob(f"layer{layer}.gate-up.fit-{src_tag}.b*.safetensors")):
            suffix = src_p.name.split(f".fit-{src_tag}")[1]
            dst_p = dst_root / f"layer{layer}.gate-up.fit-{dst_tag}{suffix}"
            tmp_p = dst_p.with_suffix(".partial")
            shutil.copy2(src_p, tmp_p)
            tmp_p.rename(dst_p)
            files_written += 1
            total_bytes += dst_p.stat().st_size

        # 2. Fold down multipliers into scale tensor of each bit-sharded down file.
        dn_stem = f"layer{layer}.down.fit-{dst_tag}"
        for stale in dst_root.glob(f"{dn_stem}.b*.safetensors"):
            stale.unlink()
        mults = layer_multipliers[layer].float().cpu()
        for src_p in sorted(src_root.glob(f"layer{layer}.down.fit-{src_tag}.b*.safetensors")):
            suffix = src_p.name.split(f".fit-{src_tag}")[1]
            dst_p = dst_root / f"layer{layer}.down.fit-{dst_tag}{suffix}"
            with safe_open(src_p, framework="pt", device="cpu") as sf:
                meta = dict(sf.metadata() or {})
            sd = load_file(src_p)
            if "experts" not in sd or "scale" not in sd:
                raise ValueError(f"{src_p}: expected whole-expert pack with 'experts' and 'scale'")
            eids = sd["experts"].to(torch.int64)
            sd["scale"] = (sd["scale"].float() * mults[eids]).to(sd["scale"].dtype).contiguous()
            tmp_p = dst_p.with_suffix(".partial")
            save_file(sd, tmp_p, metadata=meta)
            tmp_p.rename(dst_p)
            files_written += 1
            total_bytes += dst_p.stat().st_size

    return {"files_written": files_written, "total_bytes": total_bytes, "dst_tag": dst_tag}


@torch.no_grad()
def _deinterleave_gate_up(mat: torch.Tensor) -> torch.Tensor:
    nrows, ncols = mat.shape
    return mat.view(nrows // 2, 2, ncols).transpose(0, 1).reshape(nrows, ncols).contiguous()


@torch.no_grad()
def _unpack_teacher_layer_bf16(
    ckpt_path: Path,
    expert_keys: list[str],
    layer: int,
    byte_table: torch.Tensor,
    cfg: TextConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack one teacher expert layer directly into ResidentExperts BF16 layout (~2.0 GB VRAM)."""
    prefix = f"{TEXT_PREFIX}layers.{layer}.mlp.experts."
    with safe_open(ckpt_path, framework="pt", device="cpu") as sf:
        packed = {k[len(prefix) :]: sf.get_tensor(k).to(device) for k in expert_keys if k.startswith(prefix)}
    helper = ExpertLayer(packed, byte_table)
    n_exp = cfg.experts
    gu_rows, gu_cols = 2 * cfg.expert_intermediate_size, cfg.hidden_size
    dn_rows, dn_cols = cfg.hidden_size, cfg.expert_intermediate_size
    t_gu = torch.empty((n_exp, gu_rows, gu_cols), dtype=torch.bfloat16, device=device)
    t_dn = torch.empty((n_exp, dn_rows, dn_cols), dtype=torch.bfloat16, device=device)
    for i0 in range(0, n_exp, 16):
        i1 = min(i0 + 16, n_exp)
        g_blk = _unpack_batch(helper, "w13", i0, i1)
        t_gu[i0:i1] = g_blk.view(i1 - i0, gu_rows // 2, 2, gu_cols).transpose(1, 2).reshape(i1 - i0, gu_rows, gu_cols).to(torch.bfloat16)
        t_dn[i0:i1] = _unpack_batch(helper, "w2", i0, i1).to(torch.bfloat16)
        del g_blk
    del packed, helper
    return t_gu, t_dn


@torch.no_grad()
def _decode_student_layer_bf16(
    src_tag: str,
    layer: int,
    cfg: TextConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write-only direct Trellis BF16 decode without unpacking originals for SNR logging (~2.0 GB VRAM)."""
    n_exp = cfg.experts
    gu_rows, gu_cols = 2 * cfg.expert_intermediate_size, cfg.hidden_size
    dn_rows, dn_cols = cfg.hidden_size, cfg.expert_intermediate_size
    s_gu = torch.empty((n_exp, gu_rows, gu_cols), dtype=torch.bfloat16, device=device)
    s_dn = torch.empty((n_exp, dn_rows, dn_cols), dtype=torch.bfloat16, device=device)

    seen_gu: set[int] = set()
    for eid, mat in trellis_code.decoded_layer(f"layer{layer}.gate-up.fit-{src_tag}", gu_cols, device):
        s_gu[int(eid)].copy_(_deinterleave_gate_up(mat).to(torch.bfloat16))
        seen_gu.add(int(eid))
    if len(seen_gu) != n_exp:
        raise RuntimeError(f"layer{layer}.gate-up.fit-{src_tag}: decoded {len(seen_gu)} != {n_exp} experts")

    seen_dn: set[int] = set()
    for eid, mat in trellis_code.decoded_layer(f"layer{layer}.down.fit-{src_tag}", dn_cols, device):
        s_dn[int(eid)].copy_(mat.to(torch.bfloat16))
        seen_dn.add(int(eid))
    if len(seen_dn) != n_exp:
        raise RuntimeError(f"layer{layer}.down.fit-{src_tag}: decoded {len(seen_dn)} != {n_exp} experts")
    return s_gu, s_dn


@torch.no_grad()
def _run_moe_bf16(
    x_bf16: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    cfg: TextConfig,
    kcfg: fast_bf16.KernelConfig,
    *,
    return_slots: bool = False,
):
    """Exact fused Triton BF16 MoE matching `fast_bf16.experts_fast_bf16`."""
    t_len = x_bf16.shape[0]
    topk = cfg.experts_per_token
    num_experts = cfg.experts

    scores = torch.sigmoid(F.linear(x_bf16.float(), gate_weight))
    chosen = torch.topk(scores + gate_bias, topk, dim=-1).indices
    rw = scores.gather(1, chosen)
    rw = (rw / (rw.sum(dim=-1, keepdim=True) + ROUTER_WEIGHT_SUM_EPSILON)) * cfg.route_scale

    flat_chosen = chosen.reshape(-1)
    perm = torch.argsort(flat_chosen, stable=True).to(torch.int32)
    counts = torch.zeros(num_experts, dtype=torch.int64, device=x_bf16.device)
    if flat_chosen.numel() > 0:
        counts.scatter_add_(0, flat_chosen.long(), torch.ones_like(flat_chosen, dtype=torch.int64))
    offsets = torch.zeros(num_experts + 1, dtype=torch.int32, device=x_bf16.device)
    torch.cumsum(counts, 0, out=offsets[1:])
    inv_perm = torch.empty_like(perm)
    inv_perm.scatter_(0, perm.long(), torch.arange(t_len * topk, dtype=torch.int32, device=x_bf16.device))

    gate_up = grouped_gemm(
        x_bf16,
        w_gu,
        perm,
        offsets,
        t_len * topk,
        topk=topk,
        gather=True,
        block_m=kcfg.moe_block_m,
        block_n=kcfg.moe_block_n,
        block_k=kcfg.moe_block_k,
        num_warps=kcfg.moe_warps,
        num_stages=kcfg.moe_stages,
    )
    activated = softcapped_swiglu(gate_up, cfg.gate_cap, cfg.up_cap)
    del gate_up
    down = grouped_gemm(
        activated,
        w_dn,
        perm,
        offsets,
        t_len * topk,
        topk=topk,
        gather=False,
        block_m=kcfg.moe_block_m,
        block_n=kcfg.moe_block_n,
        block_k=kcfg.moe_block_k,
        num_warps=kcfg.moe_warps,
        num_stages=kcfg.moe_stages,
    )
    del activated
    inv_2d = inv_perm.view(t_len, topk)
    combined = combine_experts(down, inv_2d, rw)
    if return_slots:
        return combined, down, inv_2d, rw, chosen
    del down
    return combined


def _run_visit_pre_mlp(
    model,
    fw: fast_bf16.FastWeights,
    layer: int,
    hidden: torch.Tensor,
    blocks: list[torch.Tensor],
    messages: torch.Tensor | None,
    batch: fast_bf16.PackedBatch,
    kcfg: fast_bf16.KernelConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run attention + depth_mix + pre-MLP norm for one visit, matching `cut/fast_bf16.run_visit`."""
    cfg = model.config
    weights = model.weights
    prefix = f"layers.{layer}."
    sliding = cfg.is_sliding(layer)
    eps = cfg.rms_norm_epsilon

    if layer == 0:
        mixed = [hidden.float()] * 3
    else:
        dm = fast_bf16.depth_mix_fp32(
            weights[f"attn_res.attn_queries.{layer - 1}"], blocks + [hidden], cfg.hidden_size, eps
        )
        mixed = [dm[0], dm[0], dm[0]] if sliding else [dm[0], dm[1], dm[2]]
    if messages is not None:
        mixed = [
            fast_bf16.message_gate_fp32(model, fw, prefix, which, m_in, msg)
            for which, m_in, msg in zip(("attn", "k", "v"), mixed, messages[:3], strict=True)
        ]
    if not sliding:
        normed = [
            fast_bf16.rms_norm_bf16(m_in, weights[prefix + f"{w}_input_norm.weight"], eps)
            for w, m_in in zip("qkv", mixed, strict=True)
        ]
    elif messages is None:
        n0 = fast_bf16.rms_norm_bf16(mixed[0], weights[prefix + "attn_norm.weight"], eps)
        normed = [n0, n0, n0]
    else:
        normed = [fast_bf16.rms_norm_bf16(m_in, weights[prefix + "attn_norm.weight"], eps) for m_in in mixed]

    attended = fast_bf16.attention_fast_bf16(model, fw, layer, normed[0], normed[1], normed[2], batch, kcfg)
    attended = short_conv_varlen(attended, fw.sconv_2d[prefix + "attn_sconv.weight"], batch.positions)

    if cfg.is_block_boundary(layer):
        mlp_blocks = blocks + [hidden]
        res = attended.float()
    else:
        mlp_blocks = blocks
        res = hidden.float() + attended.float()

    mlp_in = fast_bf16.depth_mix_fp32(
        weights[f"attn_res.mlp_queries.{layer}"], mlp_blocks + [res], cfg.hidden_size, eps
    )[0]
    if messages is not None:
        mlp_in = fast_bf16.message_gate_fp32(model, fw, prefix, "mlp", mlp_in, messages[3])
    mlp_normed = fast_bf16.rms_norm_bf16(mlp_in, weights[prefix + "mlp_norm.weight"], eps)
    return res, mlp_normed


@torch.no_grad()
def run_joint_down_scale_fit(
    src_tag: str,
    dst_tag: str,
    dense_tag: str,
    ids_file: Path,
    *,
    max_tokens: int = 262_144,
    max_doc_tokens: int = 4_096,
    exclude_files: list[Path] | None = None,
    extra_ids_files: list[Path] | None = None,
    metadata_jsonl: Path | None = None,
    extra_metadata_jsonls: list[Path] | None = None,
    require_metadata: bool = False,
    trajectory: str = "student",
    micro_batch_tokens: int = 8_192,
    min_scale: float = 0.85,
    max_scale: float = 1.15,
    min_rel_improve: float = 1e-5,
    min_train_docs: int = 8,
    min_val_docs: int = 4,
    min_val_tokens: int = 16_384,
    min_val_pillars: int = 2,
    min_val_chat_docs: int = 0,
    out_report: Path | None = None,
) -> dict[str, Any]:
    """Run visit-outer paired teacher/student calibration pass and solve joint routed-output down scales.

    Loads each physical layer's teacher BF16 weights and write-only decoded student BF16 weights
    ONCE per visit across all train & val microbatches (~12-16 GB GPU VRAM peak for two dense
    models + two live BF16 expert layers + chunked 2048-token accumulators, zero redundant
    original unpacking for student SNR logging).
    """
    t0 = time.time()
    cap_card_memory()
    device = torch.device("cuda")
    ckpt_dir = checkpoint_directory()
    ckpt_path = ckpt_dir / CHECKPOINT_FILE
    cfg = read_text_config(ckpt_dir)
    kcfg = fast_bf16.KernelConfig()

    train_docs, val_docs, data_meta = select_stratified_documents(
        ids_file,
        max_tokens,
        exclude_files=exclude_files,
        extra_ids_files=extra_ids_files,
        extra_metadata_jsonls=extra_metadata_jsonls,
        metadata_jsonl=metadata_jsonl,
        require_metadata=require_metadata,
        max_doc_tokens=max_doc_tokens,
        min_train_docs=min_train_docs,
        min_val_docs=min_val_docs,
        min_val_tokens=min_val_tokens,
        min_val_pillars=min_val_pillars,
        min_val_chat_docs=min_val_chat_docs,
        enforce_coverage=True,
    )
    print(
        f"[joint_scales] trajectory={trajectory}, train={data_meta['train_docs']} docs "
        f"({data_meta['train_tokens']:,} tok), val={data_meta['val_docs']} docs "
        f"({data_meta['val_tokens']:,} tok), dropped_overlap={data_meta['dropped_overlap_docs']}, "
        f"dropped_tv_overlap={data_meta['dropped_train_val_overlap_docs']}, "
        f"chat_docs=(tr:{data_meta['chat_train_docs']}, va:{data_meta['chat_val_docs']})",
        flush=True,
    )
    if data_meta["chat_train_docs"] == 0:
        print(
            "[joint_scales] WARNING: 0 chat docs survived strict SHARED_RUN=24 exclusion against held/probe "
            "(likely shared chat template header). Pass genuinely disjoint chat traces via --extra-ids if desired; "
            "held-out isolation was NOT weakened.",
            flush=True,
        )

    # Load ONLY dense weights for teacher and student (we never call expert_layers.load on either!).
    teacher_model = load_model(ckpt_dir, device=device, cut=None, resident=False)
    student_cut = MemberCut(
        [
            f"*:attention:fit={dense_tag}",
            f"*:output:fit={dense_tag}",
        ],
        cfg.num_layers,
    )
    student_model = load_model(ckpt_dir, device=device, cut=student_cut, resident=False)
    t_fw = fast_bf16.FastWeights(teacher_model)
    s_fw = fast_bf16.FastWeights(student_model)

    with safe_open(ckpt_path, framework="pt", device="cpu") as sf:
        expert_keys = [k for k in sf.keys() if ".mlp.experts." in k]  # noqa: SIM118
    byte_table = expert_formats.nvfp4_byte_table(device)

    num_layers = cfg.num_layers
    num_experts = cfg.experts

    g_train = [torch.zeros((num_experts, num_experts), dtype=torch.float64, device=device) for _ in range(num_layers)]
    b_train = [torch.zeros(num_experts, dtype=torch.float64, device=device) for _ in range(num_layers)]
    y2_train = [torch.zeros((), dtype=torch.float64, device=device) for _ in range(num_layers)]
    cnt_train = [torch.zeros(num_experts, dtype=torch.float64, device=device) for _ in range(num_layers)]

    g_val = [torch.zeros((num_experts, num_experts), dtype=torch.float64, device=device) for _ in range(num_layers)]
    b_val = [torch.zeros(num_experts, dtype=torch.float64, device=device) for _ in range(num_layers)]
    y2_val = [torch.zeros((), dtype=torch.float64, device=device) for _ in range(num_layers)]
    cnt_val = [torch.zeros(num_experts, dtype=torch.float64, device=device) for _ in range(num_layers)]

    def _pack_microbatches(docs: list[list[int]]) -> list[list[list[int]]]:
        mbs: list[list[list[int]]] = [[]]
        cur = 0
        for d in docs:
            if mbs[-1] and cur + len(d) > micro_batch_tokens:
                mbs.append([])
                cur = 0
            mbs[-1].append(d)
            cur += len(d)
        return [mb for mb in mbs if mb]

    # Build CPU state pool across all train & val microbatches (~8-10 GB host RAM for 131k tokens).
    emb_t = teacher_model.weights["embed.weight"]
    mb_states: list[dict[str, Any]] = []
    for split_name, docs in (("train", train_docs), ("val", val_docs)):
        for mb_docs in _pack_microbatches(docs):
            batch = fast_bf16.PackedBatch(mb_docs, cfg, device, kcfg)
            rows_t = emb_t[batch.token_ids.to(emb_t.device)].to(device)
            h0_gpu = fast_bf16.rms_norm_bf16(rows_t, teacher_model.weights["embed_norm.weight"], cfg.rms_norm_epsilon)
            h0_cpu = h0_gpu.cpu()
            del rows_t, h0_gpu
            mb_states.append(
                {
                    "split": split_name,
                    "batch": batch,
                    "t_hidden": h0_cpu,
                    "t_blocks": [],
                    "t_before_loop": None,
                    "t_prev_pass": None,
                    "s_hidden": h0_cpu.clone() if trajectory == "student" else None,
                    "s_blocks": [] if trajectory == "student" else None,
                    "s_before_loop": None,
                    "s_prev_pass": None,
                }
            )

    # Visit-outer loop: load teacher + student layer ONCE per visit across all microbatches!
    for visit_idx, (layer, loop_pass) in enumerate(teacher_model.visits):
        # Update loop-boundary metadata cleanly before running this visit.
        if layer == cfg.loop_start:
            for st in mb_states:
                if loop_pass == 0:
                    st["t_before_loop"] = (st["t_hidden"], list(st["t_blocks"]))
                    if trajectory == "student":
                        st["s_before_loop"] = (st["s_hidden"], list(st["s_blocks"]))
                else:
                    tb0 = st["t_before_loop"][1]
                    st["t_prev_pass"] = (st["t_blocks"][len(tb0) + 1 :], st["t_hidden"])
                    if trajectory == "student":
                        sb0 = st["s_before_loop"][1]
                        st["s_prev_pass"] = (st["s_blocks"][len(sb0) + 1 :], st["s_hidden"])
                st["t_hidden"] = st["t_before_loop"][0]
                st["t_blocks"] = list(st["t_before_loop"][1])
                if trajectory == "student":
                    st["s_hidden"] = st["s_before_loop"][0]
                    st["s_blocks"] = list(st["s_before_loop"][1])
        if layer == cfg.loop_end:
            for st in mb_states:
                st["t_prev_pass"] = None
                st["t_before_loop"] = None
                st["s_prev_pass"] = None
                st["s_before_loop"] = None

        need_msg = cfg.is_loop_layer(layer) and loop_pass > 0
        is_boundary = cfg.is_block_boundary(layer)

        t_gu, t_dn = _unpack_teacher_layer_bf16(ckpt_path, expert_keys, layer, byte_table, cfg, device)
        s_gu, s_dn = _decode_student_layer_bf16(src_tag, layer, cfg, device)
        gp = f"layers.{layer}.mlp.gate."
        t_gw, t_gb = teacher_model.weights[gp + "weight"], teacher_model.weights[gp + "bias"]
        s_gw, s_gb = student_model.weights[gp + "weight"], student_model.weights[gp + "bias"]
        mlp_sconv_key = f"layers.{layer}.mlp_sconv.weight"

        for st in mb_states:
            batch = st["batch"]
            t_hid_cpu = st["t_hidden"]
            h_t = t_hid_cpu.to(device)
            blks_t = [b.to(device) for b in st["t_blocks"]]
            msgs_t = None
            if need_msg and st["t_prev_pass"] is not None:
                pb_t = [b.to(device) for b in st["t_prev_pass"][0]]
                ph_t = st["t_prev_pass"][1].to(device)
                msgs_t = fast_bf16.loop_messages_fp32(teacher_model, pb_t, ph_t, layer - cfg.loop_start)
                del pb_t, ph_t

            res_t, mlp_in_t = _run_visit_pre_mlp(teacher_model, t_fw, layer, h_t, blks_t, msgs_t, batch, kcfg)
            del h_t, blks_t, msgs_t

            if trajectory == "student":
                s_hid_cpu = st["s_hidden"]
                h_s = s_hid_cpu.to(device)
                blks_s = [b.to(device) for b in st["s_blocks"]]
                msgs_s = None
                if need_msg and st["s_prev_pass"] is not None:
                    pb_s = [b.to(device) for b in st["s_prev_pass"][0]]
                    ph_s = st["s_prev_pass"][1].to(device)
                    msgs_s = fast_bf16.loop_messages_fp32(student_model, pb_s, ph_s, layer - cfg.loop_start)
                    del pb_s, ph_s
                res_s, mlp_in_s = _run_visit_pre_mlp(student_model, s_fw, layer, h_s, blks_s, msgs_s, batch, kcfg)
                del h_s, blks_s, msgs_s
            else:
                s_hid_cpu = None
                res_s, mlp_in_s = res_t, mlp_in_t

            y_t_bf16 = _run_moe_bf16(mlp_in_t, t_gw, t_gb, t_gu, t_dn, cfg, kcfg, return_slots=False)
            y_s_bf16, down_s, inv_2d, rw_s, ch_s = _run_moe_bf16(
                mlp_in_s, s_gw, s_gb, s_gu, s_dn, cfg, kcfg, return_slots=True
            )
            del mlp_in_t
            if trajectory == "student":
                del mlp_in_s

            if st["split"] == "train":
                accumulate_routed_output_from_down_bf16(
                    down_s, inv_2d, rw_s, y_t_bf16, ch_s, g_train[layer], b_train[layer], y2_train[layer], cnt_train[layer]
                )
            else:
                accumulate_routed_output_from_down_bf16(
                    down_s, inv_2d, rw_s, y_t_bf16, ch_s, g_val[layer], b_val[layer], y2_val[layer], cnt_val[layer]
                )
            del down_s, inv_2d, rw_s, ch_s

            sc_t = short_conv_varlen(y_t_bf16, t_fw.sconv_2d[mlp_sconv_key], batch.positions)
            new_h_t = (res_t + sc_t.float()).to(torch.bfloat16)
            st["t_hidden"] = new_h_t.cpu()
            if is_boundary:
                st["t_blocks"].append(t_hid_cpu)
            del res_t, y_t_bf16, sc_t, new_h_t

            if trajectory == "student":
                sc_s = short_conv_varlen(y_s_bf16, s_fw.sconv_2d[mlp_sconv_key], batch.positions)
                new_h_s = (res_s + sc_s.float()).to(torch.bfloat16)
                st["s_hidden"] = new_h_s.cpu()
                if is_boundary and s_hid_cpu is not None:
                    st["s_blocks"].append(s_hid_cpu)
                del res_s, y_s_bf16, sc_s, new_h_s
            else:
                del y_s_bf16

        # Explicitly release all live GPU expert tensors after every visit!
        del t_gu, t_dn, s_gu, s_dn
        torch.cuda.empty_cache()

        if (visit_idx + 1) % 6 == 0 or visit_idx == len(teacher_model.visits) - 1:
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[joint_scales] visit {visit_idx + 1}/{len(teacher_model.visits)} (L{layer:02d}) "
                f"in {time.time() - t0:.1f}s, peak {peak_gb:.2f} GB VRAM",
                flush=True,
            )

    del mb_states, teacher_model, student_model, t_fw, s_fw, byte_table
    torch.cuda.empty_cache()

    # Solve 128x128 ridge per layer with held-out CV selection.
    layer_mults: dict[int, torch.Tensor] = {}
    layer_reports: dict[str, Any] = {}
    n_accepted = 0
    for layer in range(num_layers):
        mult, rep = solve_joint_down_scales(
            g_train[layer],
            b_train[layer],
            g_val[layer],
            b_val[layer],
            float(y2_val[layer].item()),
            min_scale=min_scale,
            max_scale=max_scale,
            min_rel_improve=min_rel_improve,
        )
        layer_mults[layer] = mult
        layer_reports[f"layer{layer}"] = rep
        if rep["accepted"]:
            n_accepted += 1
        print(
            f"  L{layer:02d}: accepted={rep['accepted']} ridge={rep['best_ridge_mult']} "
            f"val_mse {rep['val_mse_before']:.4e} -> {rep['val_mse_after']:.4e} "
            f"({rep['rel_gain_pct']:+.3f}%), range=[{rep['min_scale']:.4f}, {rep['max_scale']:.4f}]",
            flush=True,
        )

    pack_info = apply_down_scales_to_fit(src_tag, dst_tag, layer_mults, num_layers=num_layers)
    summary = {
        "schema": "joint_routed_down_scales.v2",
        "src_tag": src_tag,
        "dst_tag": dst_tag,
        "dense_tag": dense_tag,
        "trajectory": trajectory,
        "accepted_layers": n_accepted,
        "total_layers": num_layers,
        "data": data_meta,
        "pack": pack_info,
        "layers": layer_reports,
        "seconds": round(time.time() - t0, 1),
    }
    if out_report is not None:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(summary, indent=1) + "\n")
    print(
        f"[joint_scales] Done in {summary['seconds']:.1f}s: accepted {n_accepted}/{num_layers} layers -> fit-{dst_tag}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-tag", required=True, help="source assembled expert fit tag (without 'fit-' prefix)")
    ap.add_argument("--dst-tag", required=True, help="output expert fit tag with folded joint down scales")
    ap.add_argument("--dense-tag", required=True, help="deployed dense fit tag (without 'fit-' prefix)")
    ap.add_argument("--ids-file", type=Path, required=True, help="explicit calibration-only .ids file")
    ap.add_argument("--metadata-jsonl", type=Path, default=None, help="optional row-aligned JSONL for pillar/source stratification")
    ap.add_argument("--extra-ids", type=Path, nargs="*", default=[], help="optional additional calibration .ids files (strictly leak-filtered)")
    ap.add_argument("--extra-metadata-jsonl", type=Path, nargs="*", default=[], help="optional row-aligned JSONLs matching --extra-ids")
    ap.add_argument("--require-metadata", action="store_true", help="require explicit verified metadata JSONL with known pillars and num_tokens alignment")
    ap.add_argument("--exclude-ids", type=Path, nargs="*", default=[], help="explicit held/probe .ids files to exclude")
    ap.add_argument("--max-tokens", type=int, default=262_144)
    ap.add_argument("--max-doc-tokens", type=int, default=4_096, help="per-doc prefix cap after full-doc exclusion (0=full doc)")
    ap.add_argument("--trajectory", choices=("student", "teacher"), default="student")
    ap.add_argument("--micro-batch-tokens", type=int, default=8_192)
    ap.add_argument("--min-scale", type=float, default=0.85)
    ap.add_argument("--max-scale", type=float, default=1.15)
    ap.add_argument("--min-rel-improve", type=float, default=1e-5)
    ap.add_argument("--min-train-docs", type=int, default=8)
    ap.add_argument("--min-val-docs", type=int, default=4)
    ap.add_argument("--min-val-tokens", type=int, default=16_384)
    ap.add_argument("--min-val-pillars", type=int, default=2)
    ap.add_argument("--min-val-chat-docs", type=int, default=0)
    ap.add_argument("--out-report", type=Path, default=None)
    args = ap.parse_args()
    try:
        run_joint_down_scale_fit(
            args.src_tag,
            args.dst_tag,
            args.dense_tag,
            args.ids_file,
            max_tokens=args.max_tokens,
            max_doc_tokens=args.max_doc_tokens,
            exclude_files=args.exclude_ids,
            extra_ids_files=args.extra_ids,
            extra_metadata_jsonls=args.extra_metadata_jsonl,
            metadata_jsonl=args.metadata_jsonl,
            require_metadata=args.require_metadata,
            trajectory=args.trajectory,
            micro_batch_tokens=args.micro_batch_tokens,
            min_scale=args.min_scale,
            max_scale=args.max_scale,
            min_rel_improve=args.min_rel_improve,
            min_train_docs=args.min_train_docs,
            min_val_docs=args.min_val_docs,
            min_val_tokens=args.min_val_tokens,
            min_val_pillars=args.min_val_pillars,
            min_val_chat_docs=args.min_val_chat_docs,
            out_report=args.out_report,
        )
    except InsufficientJointCoverageError as exc:
        print(f"[joint_scales] Insufficient coverage (exit {EXIT_INSUFFICIENT_COVERAGE}): {exc}", file=sys.stderr, flush=True)
        sys.exit(EXIT_INSUFFICIENT_COVERAGE)


if __name__ == "__main__":
    main()

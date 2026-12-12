#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Standalone, zero-Modal, 100%-public `v945-bw-b5c` Trellis + Dense b5c quant refit runner.

Runs identically on Colab Pro (A100 40GB / G4 / H100), Modal, Vast, or the Halo runtime with
ZERO pre-baked local files, ZERO private paths, and strict end-to-end cryptographic binding.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator

# Ensure standalone `cut.*` and `reference.*` inside `posttrain/trellis/` resolve cleanly.
TRELLIS_ROOT = Path(__file__).resolve().parent
if str(TRELLIS_ROOT) not in sys.path:
    sys.path.insert(0, str(TRELLIS_ROOT))

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from cut.grids import ATTENTION_MATRICES, MemberCut, OUTPUT_TABLE
from cut.score import (
    END_SAMPLING_TOKEN,
    ROLE_ASSISTANT_TOKEN,
    ROLE_NON_ASSISTANT_TOKENS,
    assistant_target_mask,
)
from cut.trellis import table_hash
from reference.config import TextConfig, read_text_config
from reference.model import CHECKPOINT_FILE, Settings

MODEL_REPO_DEFAULT = "thinkingmachines/Inkling-2-Mini"
RECIPE_SCHEMA = "public_v945_bw_b5c_refit.v3"
SENSITIVITY_SCHEMA = "public_real_stack_leave_one_down_3_to_2.v3"
SCORE_GATE_SCHEMA = "public_v945_score_gate.v3"
HF_MANIFEST_SCHEMA = "hf_snapshot_manifest.v2"
STAGING_OWNER_FILE = ".refit_staging_owner"
EXPECTED_NUM_LAYERS = 24
EXPECTED_NUM_EXPERTS = 128
MIN_RESIDENT_STATS_VRAM_GB = 68.0
CHAT_CONTENT_TOKENS = frozenset((200004, 200005))  # <|content_text|>, <|content_image|>
CHAT_CONTROL_TOKENS = (
    ROLE_NON_ASSISTANT_TOKENS
    | frozenset((ROLE_ASSISTANT_TOKEN, END_SAMPLING_TOKEN))
    | CHAT_CONTENT_TOKENS
)

PROBE_METADATA_FILE = "public_probe.jsonl"
REQUIRED_IDS_FILES: tuple[str, ...] = (
    "public_long1_cal.ids",
    "public_probe.ids",
    "public_held1_raw.ids",
    "public_held1_replies.ids",
)
REQUIRED_DATA_FILES: tuple[str, ...] = (*REQUIRED_IDS_FILES, PROBE_METADATA_FILE)

TRELLIS_BITS: tuple[int, ...] = (2, 3, 4, 5)
EXPERT_PARTS: tuple[str, ...] = ("gate-up", "down")

TRELLIS_BOOST = (
    "layer6.gate-up:3.0,layer9.gate-up:1.35,layer8.gate-up:1.35,"
    "layer5.down:1.4,layer23.down:1.4,layer16.down:0.82,layer15.down:0.88"
)
SCALE_MULTS = "2:1.00,3:1.00,4:1.04,5:1.04"
FIT_BLOCK_COLUMNS = 32
FIT_LOOK_AHEAD = 64
DENSE_TAG = "attn-b5c-out-b5c"
EXPERT_TAG = "public-v945-bw-kkt"
STATS_NAME = "public-long1"
MIN_FREE_DISK_GB = 100.0
MIN_FREE_VRAM_GB = 12.0

ALL_STAGES: tuple[str, ...] = (
    "download",
    "tables",
    "stats",
    "dense",
    "banks",
    "sensitivity",
    "rd",
    "score",
    "export",
)

_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_URL_SCHEME_RE = re.compile(r"https?://[^\s'\"\)\]\}>,]+", re.IGNORECASE)
_ABS_LOCAL_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9._~-])/(?:[^\s'\"\)\]\}>,/]|(?=['\"\)\]\}>,]|$))|[A-Za-z]:\\|\\\\[^\\/\s]+\\)"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode("ascii"))
    h.update(data)
    return h.hexdigest()


def digest_file_map(files: list[Path]) -> tuple[str, dict[str, str]]:
    ordered = sorted({p.resolve() for p in files}, key=lambda p: p.name)
    by_name = {p.name: sha256_file(p) for p in ordered}
    raw = json.dumps(by_name, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), by_name


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_ids_documents(ids_path: Path) -> list[list[int]]:
    docs = [list(map(int, line.split())) for line in ids_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not docs or any(len(d) < 2 for d in docs):
        raise ValueError(f"IDS file must contain non-empty documents of length >= 2: {ids_path}")
    return docs


def is_pinned_sha(rev: str) -> bool:
    return bool(_COMMIT_SHA_RE.fullmatch(rev.strip()))


SCORE_MIN_VALID_KL: float = -1e-6


def validate_score_metric_domain(kl: float, agree: float, *, split_tag: str) -> tuple[float, float]:
    """Enforce mathematically valid score domains at BOTH selection and export gates:
    finite KL >= -1e-6 (FP64 nonnegativity floor) and finite top-1 agreement in [0.0, 1.0]."""
    if not math.isfinite(kl) or kl < SCORE_MIN_VALID_KL:
        raise ValueError(
            f"Score domain check FAILED ({split_tag}): invalid kl={kl!r} "
            f"(must be finite and >= {SCORE_MIN_VALID_KL})"
        )
    if not math.isfinite(agree) or agree < 0.0 or agree > 1.0:
        raise ValueError(
            f"Score domain check FAILED ({split_tag}): invalid agree={agree!r} "
            f"(must be finite and in [0.0, 1.0])"
        )
    return kl, agree


def validate_score_thresholds(max_kl: float, min_agree: float, *, split_tag: str) -> tuple[float, float]:
    if isinstance(max_kl, bool) or not isinstance(max_kl, (int, float)) or not math.isfinite(max_kl) or max_kl <= 0.0:
        raise ValueError(f"Invalid non-finite or non-positive max_kl for {split_tag}: {max_kl!r}")
    if (
        isinstance(min_agree, bool)
        or not isinstance(min_agree, (int, float))
        or not math.isfinite(min_agree)
        or not (0.0 < min_agree <= 1.0)
    ):
        raise ValueError(f"Invalid min_agree for {split_tag}: {min_agree!r} (must be finite in (0, 1])")
    return float(max_kl), float(min_agree)


def assert_inkling2_architecture(config: Any) -> tuple[int, int]:
    """Assert the staged model matches Inkling-2-Mini's exact 24-layer / 128-expert architecture."""
    nl = int(getattr(config, "num_layers", -1))
    ne = int(getattr(config, "experts", -1))
    if nl != EXPECTED_NUM_LAYERS or ne != EXPECTED_NUM_EXPERTS:
        raise ValueError(
            f"Unsupported model architecture: num_layers={nl}, experts={ne} "
            f"(expected {EXPECTED_NUM_LAYERS} layers x {EXPECTED_NUM_EXPERTS} experts)"
        )
    return nl, ne


def deinterleave_gate_up_rows(gate_up: torch.Tensor) -> torch.Tensor:
    """Convert checkpoint/Trellis interleaved `[E, 2*I, H]` gate-up rows into ResidentExperts layout."""
    if gate_up.ndim != 3 or (gate_up.shape[1] % 2) != 0:
        raise ValueError(f"Expected 3D gate_up tensor with even nrows, got shape={tuple(gate_up.shape)}")
    n_exp, nrows, ncols = gate_up.shape
    return gate_up.view(n_exp, nrows // 2, 2, ncols).transpose(1, 2).reshape(n_exp, nrows, ncols).contiguous()


def _has_abs_local_path(text: str) -> bool:
    stripped = _URL_SCHEME_RE.sub("", text)
    return bool(_ABS_LOCAL_PATH_RE.search(stripped))


def _find_local_paths_in_json(obj: Any, loc: str = "receipt") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, str):
        if _has_abs_local_path(obj):
            hits.append(f"{loc}={obj!r}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            hits.extend(_find_local_paths_in_json(item, f"{loc}[{i}]"))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and _has_abs_local_path(k):
                hits.append(f"{loc}.<key:{k!r}>")
            hits.extend(_find_local_paths_in_json(v, f"{loc}.{k}"))
    return hits


def verify_public_data_receipt(
    data_dir: Path,
    *,
    allow_local_receipt_paths: bool = False,
) -> tuple[dict[str, Any], str, dict[str, str]]:
    """Verify `DATASET_PROVENANCE_RECEIPT.json`, zero local path leakage, and live SHA-256 of all 4 `.ids` files."""
    receipt_path = data_dir / "DATASET_PROVENANCE_RECEIPT.json"
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Missing required provenance receipt: {receipt_path}")
    receipt_sha = sha256_file(receipt_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise ValueError(f"Invalid JSON object in {receipt_path}")

    for flag in ("zero_private_nc_nd_attestation", "zero_private_data_attestation"):
        if flag in receipt and receipt[flag] is not True:
            raise ValueError(f"Provenance receipt {flag} is not True in {receipt_path}")

    if not allow_local_receipt_paths:
        local_hits = _find_local_paths_in_json(receipt)
        if local_hits:
            raise ValueError(
                f"{receipt_path} contains absolute local machine paths ({local_hits[:3]}); "
                f"re-generate receipt with public HF repo IDs (or pass --allow-local-receipt-paths for local dev)"
            )

    declared_hashes = receipt.get("files_sha256")
    if not isinstance(declared_hashes, dict):
        declared_hashes = receipt.get("files")
    if not isinstance(declared_hashes, dict):
        raise ValueError(f"{receipt_path} missing 'files_sha256' (or 'files') hash table")

    verified_hashes: dict[str, str] = {}
    for fname in REQUIRED_DATA_FILES:
        fpath = data_dir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty required public dataset file: {fpath}")
        expected = declared_hashes.get(fname)
        if not isinstance(expected, str) or not _SHA256_RE.fullmatch(expected):
            raise ValueError(f"Receipt {receipt_path} missing valid SHA-256 entry for {fname!r}")
        actual = sha256_file(fpath)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fpath}: disk={actual} != receipt={expected}")
        verified_hashes[fname] = actual

    return receipt, receipt_sha, verified_hashes


def compute_run_id(
    *,
    model_repo: str,
    resolved_model_sha: str,
    checkpoint_sha256: str,
    receipt_sha256: str,
    ids_sha256: dict[str, str],
    target_expert_gb: float,
    bw_weight: float,
) -> str:
    """Compute deterministic run_id bound to resolved 40-char model SHA (NEVER 'main'), data, and recipe."""
    if not is_pinned_sha(resolved_model_sha):
        raise ValueError(f"refusing to hash unpinned model revision into run_id: {resolved_model_sha!r}")
    if not _SHA256_RE.fullmatch(checkpoint_sha256):
        raise ValueError(f"invalid checkpoint_sha256: {checkpoint_sha256!r}")
    payload = {
        "schema": RECIPE_SCHEMA,
        "model_repo": model_repo,
        "resolved_model_sha": resolved_model_sha,
        "checkpoint_sha256": checkpoint_sha256,
        "receipt_sha256": receipt_sha256,
        "ids_sha256": {k: ids_sha256[k] for k in sorted(ids_sha256)},
        "recipe": {
            "dense_tag": DENSE_TAG,
            "expert_tag": EXPERT_TAG,
            "target_expert_gb": round(float(target_expert_gb), 6),
            "bw_weight": round(float(bw_weight), 6),
            "boost": TRELLIS_BOOST,
            "scale_multipliers": SCALE_MULTS,
            "block": FIT_BLOCK_COLUMNS,
            "look_ahead": FIT_LOOK_AHEAD,
            "sensitivity_mode": "pure_raw_only",
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _is_owned_export_dir(path: Path, *, expected_bundle_name: str, model_repo: str) -> bool:
    """Return True iff `path` holds a runner-owned `REFIT_SUMMARY.json` matching schema, bundle name, and repo."""
    sum_path = path / "REFIT_SUMMARY.json"
    if not sum_path.is_file():
        return False
    try:
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(
        isinstance(summary, dict)
        and summary.get("schema") == RECIPE_SCHEMA
        and summary.get("bundle_name") == expected_bundle_name
        and summary.get("model_repo") == model_repo
        and isinstance(summary.get("quant_artifacts_sha256"), str)
        and _SHA256_RE.fullmatch(summary["quant_artifacts_sha256"])
    )


def validate_export_dir_safety(
    export_dir: Path,
    *,
    protected_roots: list[Path],
    model_repo: str = MODEL_REPO_DEFAULT,
) -> None:
    """Reject overlapping, root, or unowned export destinations so publication can never clobber user data."""
    exp = export_dir.resolve()
    if exp == Path("/") or len(exp.parts) <= 2:
        raise ValueError(f"Refusing unsafe top-level --export-dir: {exp}")
    for root in protected_roots:
        r = root.resolve()
        if exp == r or exp in r.parents or r in exp.parents:
            raise ValueError(f"Refusing overlapping --export-dir {exp} with protected path {r}")
    if exp.exists():
        if not exp.is_dir():
            raise ValueError(f"--export-dir exists and is not a directory: {exp}")
        entries = list(exp.iterdir())
        if entries and not _is_owned_export_dir(exp, expected_bundle_name=exp.name, model_repo=model_repo):
            raise ValueError(
                f"Refusing to overwrite non-empty unowned --export-dir {exp} "
                f"(missing runner-owned REFIT_SUMMARY.json)"
            )


def _fetch_hf_expected_blobs(model_repo: str, revision: str) -> tuple[str, dict[str, dict[str, str | None]]]:
    """Query HF API for pinned 40-char commit SHA and expected LFS SHA-256 / git blob SHA-1 digests."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(model_repo, revision=revision, files_metadata=True)
    if not info.sha or not is_pinned_sha(info.sha):
        raise RuntimeError(f"Failed to resolve {model_repo}@{revision} to a 40-char SHA: {info.sha!r}")
    blobs: dict[str, dict[str, str | None]] = {}
    for sib in getattr(info, "siblings", None) or []:
        rname = getattr(sib, "rfilename", None)
        if not rname:
            continue
        lfs = getattr(sib, "lfs", None)
        lfs_sha = None
        if isinstance(lfs, dict):
            lfs_sha = lfs.get("sha256")
        elif lfs is not None:
            lfs_sha = getattr(lfs, "sha256", None)
        blob_id = getattr(sib, "blob_id", None)
        blobs[rname] = {
            "is_lfs": lfs is not None,
            "lfs_sha256": lfs_sha if isinstance(lfs_sha, str) and _SHA256_RE.fullmatch(lfs_sha) else None,
            "blob_id": blob_id if isinstance(blob_id, str) and _COMMIT_SHA_RE.fullmatch(blob_id) else None,
        }
    return info.sha, blobs


def _verify_config_digest(cfg_path: Path, *, mode: str, expected_digest: str) -> bool:
    if mode == "lfs_sha256":
        return bool(_SHA256_RE.fullmatch(expected_digest)) and sha256_file(cfg_path) == expected_digest
    if mode == "git_blob_sha1":
        return bool(_COMMIT_SHA_RE.fullmatch(expected_digest)) and git_blob_sha1(cfg_path) == expected_digest
    return False


def resolve_and_stage_model(
    model_dir: Path,
    *,
    model_repo: str,
    model_revision: str,
    allow_offline: bool = False,
) -> dict[str, Any]:
    """Pin `model_revision` to a 40-char SHA, verify live checkpoint & config digests against HF metadata, and fail closed."""
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = model_dir / "HF_SNAPSHOT_MANIFEST.json"
    rev_file = model_dir / "RESOLVED_REVISION.txt"
    ckpt_path = model_dir / CHECKPOINT_FILE
    cfg_path = model_dir / "config.json"

    req_rev = model_revision.strip()

    if allow_offline:
        if not manifest_path.is_file():
            raise RuntimeError(
                f"--allow-offline requires a verified {HF_MANIFEST_SCHEMA} {manifest_path}; refusing unverified files"
            )
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        if cached.get("manifest_schema") != HF_MANIFEST_SCHEMA:
            raise RuntimeError(
                f"--allow-offline refusing legacy/unverified manifest schema {cached.get('manifest_schema')!r} "
                f"in {manifest_path} (expected {HF_MANIFEST_SCHEMA!r}); revalidate online"
            )
        cached_repo = cached.get("model_repo")
        cached_sha = str(cached.get("resolved_model_sha", "")).strip()
        pinned_lfs = cached.get("hf_lfs_checkpoint_sha256")
        cfg_mode = cached.get("config_verification_mode")
        cfg_expected = cached.get("hf_config_expected_digest")
        if (
            cached_repo != model_repo
            or not is_pinned_sha(cached_sha)
            or not isinstance(pinned_lfs, str)
            or not _SHA256_RE.fullmatch(pinned_lfs)
            or cfg_mode not in ("lfs_sha256", "git_blob_sha1")
            or not isinstance(cfg_expected, str)
        ):
            raise RuntimeError(f"--allow-offline invalid/unpinned manifest in {manifest_path}")
        if is_pinned_sha(req_rev):
            if req_rev != cached_sha:
                raise RuntimeError(
                    f"--allow-offline requested commit {req_rev}, but {model_dir} holds {cached_sha}; refusing to relabel"
                )
            resolved_sha = req_rev
        else:
            if req_rev != cached.get("requested_revision") and req_rev != "main":
                raise RuntimeError(
                    f"--allow-offline requested revision {req_rev!r} does not match manifest {cached.get('requested_revision')!r}"
                )
            resolved_sha = cached_sha
        if not (cfg_path.is_file() and ckpt_path.is_file()):
            raise FileNotFoundError(f"--allow-offline missing config.json or {CHECKPOINT_FILE} in {model_dir}")
        live_cfg_sha = sha256_file(cfg_path)
        live_ckpt_sha = sha256_file(ckpt_path)
        if (
            live_cfg_sha != cached.get("config_sha256")
            or not _verify_config_digest(cfg_path, mode=cfg_mode, expected_digest=cfg_expected)
            or live_ckpt_sha != pinned_lfs
            or live_ckpt_sha != cached.get("checkpoint_sha256")
        ):
            raise RuntimeError(
                f"--allow-offline live SHA/digest mismatch in {model_dir} against pinned manifest {manifest_path}"
            )
        with safe_open(ckpt_path, framework="pt", device="cpu") as sf:
            if not sf.keys():
                raise ValueError(f"Checkpoint safetensors has zero tensors: {ckpt_path}")
        return cached

    # Online path: resolve commit SHA + mandatory pinned HF LFS checkpoint SHA-256 + mandatory config digest!
    resolved_sha, hf_blobs = _fetch_hf_expected_blobs(model_repo, req_rev)
    ckpt_blob_info = hf_blobs.get(CHECKPOINT_FILE) or {}
    expected_ckpt_lfs_sha = ckpt_blob_info.get("lfs_sha256")
    if not isinstance(expected_ckpt_lfs_sha, str) or not _SHA256_RE.fullmatch(expected_ckpt_lfs_sha):
        raise RuntimeError(
            f"HF API did not return a pinned 64-char LFS SHA-256 for {CHECKPOINT_FILE} at {model_repo}@{resolved_sha}; "
            f"refusing unverified checkpoint"
        )
    cfg_blob_info = hf_blobs.get("config.json") or {}
    if cfg_blob_info.get("is_lfs"):
        if not (isinstance(cfg_blob_info.get("lfs_sha256"), str) and _SHA256_RE.fullmatch(cfg_blob_info["lfs_sha256"])):
            raise RuntimeError(
                f"HF API marked config.json as LFS at {model_repo}@{resolved_sha} without a valid 64-char LFS SHA-256; "
                f"refusing fallback to pointer blob_id"
            )
        cfg_mode = "lfs_sha256"
        cfg_expected = cfg_blob_info["lfs_sha256"]
    elif isinstance(cfg_blob_info.get("blob_id"), str) and _COMMIT_SHA_RE.fullmatch(cfg_blob_info["blob_id"]):
        cfg_mode = "git_blob_sha1"
        cfg_expected = cfg_blob_info["blob_id"]
    else:
        raise RuntimeError(
            f"HF API did not return a valid LFS SHA-256 or git blob SHA-1 for config.json at {model_repo}@{resolved_sha}; "
            f"refusing unverified config"
        )

    def _local_matches_hf() -> bool:
        if not (cfg_path.is_file() and ckpt_path.is_file()):
            return False
        if not _verify_config_digest(cfg_path, mode=cfg_mode, expected_digest=cfg_expected):
            return False
        return sha256_file(ckpt_path) == expected_ckpt_lfs_sha

    if not _local_matches_hf():
        from huggingface_hub import snapshot_download

        print(f"[Stage 0] Downloading {model_repo}@{resolved_sha} -> {model_dir} ...", flush=True)
        snapshot_download(
            repo_id=model_repo,
            revision=resolved_sha,
            local_dir=str(model_dir),
            force_download=False,
        )
        if not _local_matches_hf():
            snapshot_download(
                repo_id=model_repo,
                revision=resolved_sha,
                local_dir=str(model_dir),
                force_download=True,
            )

    if not cfg_path.is_file() or not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing config.json or {CHECKPOINT_FILE} in {model_dir} after download")

    with safe_open(ckpt_path, framework="pt", device="cpu") as sf:
        if not sf.keys():
            raise ValueError(f"Checkpoint safetensors has zero tensors: {ckpt_path}")

    cfg_sha = sha256_file(cfg_path)
    ckpt_sha = sha256_file(ckpt_path)
    if ckpt_sha != expected_ckpt_lfs_sha:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch vs pinned HF LFS blob for {model_repo}@{resolved_sha}: "
            f"disk={ckpt_sha} != hf_lfs={expected_ckpt_lfs_sha}"
        )
    if not _verify_config_digest(cfg_path, mode=cfg_mode, expected_digest=cfg_expected):
        raise RuntimeError(
            f"config.json digest mismatch ({cfg_mode}) vs pinned HF object for {model_repo}@{resolved_sha}"
        )

    meta: dict[str, Any] = {
        "manifest_schema": HF_MANIFEST_SCHEMA,
        "model_repo": model_repo,
        "requested_revision": req_rev,
        "resolved_model_sha": resolved_sha,
        "config_sha256": cfg_sha,
        "config_verification_mode": cfg_mode,
        "hf_config_expected_digest": cfg_expected,
        "checkpoint_file": CHECKPOINT_FILE,
        "checkpoint_size": ckpt_path.stat().st_size,
        "checkpoint_sha256": ckpt_sha,
        "hf_lfs_checkpoint_sha256": expected_ckpt_lfs_sha,
    }
    atomic_write_text(rev_file, resolved_sha + "\n")
    atomic_write_json(manifest_path, meta)
    return meta


def verify_trellis_table(path: Path, bits: int) -> tuple[str, str]:
    """Validate a `trellis-table-{bits}bit.safetensors` codebook and return `(file_sha256, table_sha256)`."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing trellis table: {path}")
    with safe_open(path, framework="pt", device="cpu") as sf:
        if "table" not in sf.keys():
            raise ValueError(f"{path}: missing 'table' tensor")
        tbl = sf.get_tensor("table")
        meta = dict(sf.metadata() or {})
    expected_shape = (512, 1 << (bits - 1))
    if tuple(tbl.shape) != expected_shape or tbl.dtype != torch.float32:
        raise ValueError(f"{path}: expected float32 {expected_shape}, got {tbl.dtype} {tuple(tbl.shape)}")
    if not bool(torch.isfinite(tbl).all().item()):
        raise ValueError(f"{path}: contains NaN/Inf values")
    if float(tbl.std().item()) <= 0.0:
        raise ValueError(f"{path}: degenerate constant table")
    for mk in ("fit_db", "held_out_db"):
        mv = float(meta.get(mk, "nan"))
        if not math.isfinite(mv) or mv <= 0.0:
            raise ValueError(f"{path}: invalid metadata {mk}={meta.get(mk)!r}")
    return sha256_file(path), table_hash(tbl)


def verify_all_trellis_tables(
    cut_cache: Path,
    *,
    expected_model_sha: str,
    expected_ckpt_sha: str,
) -> dict[int, dict[str, str]]:
    """Verify all 4 autonomous trellis tables and their provenance manifest."""
    mf_path = cut_cache / "TABLES_MANIFEST.json"
    if not mf_path.is_file():
        raise FileNotFoundError(f"Missing tables manifest: {mf_path}")
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    if mf.get("resolved_model_sha") != expected_model_sha or mf.get("checkpoint_sha256") != expected_ckpt_sha:
        raise ValueError(f"{mf_path}: model/checkpoint SHA mismatch")
    out: dict[int, dict[str, str]] = {}
    for b in TRELLIS_BITS:
        tp = cut_cache / f"trellis-table-{b}bit.safetensors"
        f_sha, t_sha = verify_trellis_table(tp, b)
        entry = (mf.get("tables") or {}).get(str(b)) or {}
        if entry.get("file_sha256") != f_sha or entry.get("table_sha256") != t_sha:
            raise ValueError(f"{tp}: SHA mismatch against {mf_path}")
        out[b] = {"file_sha256": f_sha, "table_sha256": t_sha}
    return out


def stats_expected_files(stats_dir: Path, *, num_layers: int) -> list[Path]:
    files = [stats_dir / "manifest.json", stats_dir / "final.safetensors"]
    for layer in range(num_layers):
        files.append(stats_dir / f"layer{layer:02d}.moments.safetensors")
        files.append(stats_dir / f"layer{layer:02d}.attention.safetensors")
    return files


def write_stats_receipt(
    stats_dir: Path,
    *,
    num_layers: int,
    run_id: str,
    ids_sha256: str,
    documents: int,
    tokens: int,
) -> str:
    """Hash all 50 stats files (`manifest.json`, `final.safetensors`, 24 moments, 24 attention) into `STATS_RECEIPT.json`."""
    files = stats_expected_files(stats_dir, num_layers=num_layers)
    missing = [p.name for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot write stats receipt for {stats_dir}: missing {missing[:6]}")
    files_digest, files_map = digest_file_map(files)
    rec_path = stats_dir / "STATS_RECEIPT.json"
    atomic_write_json(
        rec_path,
        {
            "schema": "public_stats_receipt.v2",
            "run_id": run_id,
            "ids_file": "public_long1_cal.ids",
            "ids_sha256": ids_sha256,
            "documents": documents,
            "tokens": tokens,
            "stats_files_sha256": files_digest,
            "files_sha256": files_map,
        },
    )
    return sha256_file(rec_path)


def verify_stats_dir(
    stats_dir: Path,
    *,
    num_layers: int,
    expected_run_id: str,
    expected_tokens: int,
    expected_docs: int,
    expected_ids_sha256: str,
) -> tuple[dict[str, Any], str]:
    """Verify completed full-gather `cut.statistics` dir including LIVE SHA-256 of every stats file."""
    mf_path = stats_dir / "manifest.json"
    rec_path = stats_dir / "STATS_RECEIPT.json"
    final_path = stats_dir / "final.safetensors"
    if not (mf_path.is_file() and rec_path.is_file() and final_path.is_file()):
        raise FileNotFoundError(f"Incomplete stats directory: {stats_dir}")
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    if rec.get("schema") != "public_stats_receipt.v2":
        raise ValueError(f"{stats_dir}: missing/legacy STATS_RECEIPT schema {rec.get('schema')!r}")
    if rec.get("run_id") != expected_run_id:
        raise ValueError(f"{stats_dir}: run_id mismatch ({rec.get('run_id')} != {expected_run_id})")
    if rec.get("ids_sha256") != expected_ids_sha256:
        raise ValueError(f"{stats_dir}: ids_sha256 mismatch ({rec.get('ids_sha256')} != {expected_ids_sha256})")
    if int(mf.get("tokens", -1)) != expected_tokens or int(mf.get("documents", -1)) != expected_docs:
        raise ValueError(
            f"{stats_dir}: manifest count mismatch (tokens={mf.get('tokens')}/{expected_tokens}, "
            f"docs={mf.get('documents')}/{expected_docs})"
        )

    files = stats_expected_files(stats_dir, num_layers=num_layers)
    declared_map = rec.get("files_sha256")
    if not isinstance(declared_map, dict) or set(declared_map.keys()) != {p.name for p in files}:
        raise ValueError(f"{stats_dir}: STATS_RECEIPT files_sha256 set mismatch")
    live_digest, live_map = digest_file_map(files)
    if live_digest != rec.get("stats_files_sha256") or live_map != declared_map:
        raise ValueError(f"{stats_dir}: live stats file SHA-256 mismatch against STATS_RECEIPT.json")

    with safe_open(final_path, framework="pt", device="cpu") as sf:
        if "final" not in sf.keys():
            raise ValueError(f"{final_path}: missing 'final' tensor")
        if not bool(torch.isfinite(sf.get_tensor("final")).all().item()):
            raise ValueError(f"{final_path}: non-finite 'final' tensor")
    req_moment_keys = {"gate_up_triu", "down_triu", "tokens", "weight", "weight_squared"}
    req_attn_keys = {"query", "key", "value", "output"}
    for layer in range(num_layers):
        mp = stats_dir / f"layer{layer:02d}.moments.safetensors"
        ap = stats_dir / f"layer{layer:02d}.attention.safetensors"
        with safe_open(mp, framework="pt", device="cpu") as sf:
            missing_m = req_moment_keys - set(sf.keys())
            if missing_m:
                raise ValueError(f"{mp}: missing keys {sorted(missing_m)}")
        with safe_open(ap, framework="pt", device="cpu") as sf:
            missing_a = req_attn_keys - set(sf.keys())
            if missing_a:
                raise ValueError(f"{ap}: missing keys {sorted(missing_a)}")
    return mf, sha256_file(rec_path)


def expected_dense_b5c_shapes(config: TextConfig) -> dict[str, tuple[int, int]]:
    """Return exact `(rows, cols)` shapes for all 145 dense matrices from pinned `TextConfig`."""
    h = int(config.hidden_size)
    q_dim = int(config.query_heads) * int(config.head_size)
    kv_dim = int(config.key_value_heads) * int(config.head_size)
    rel_dim = int(config.query_heads) * int(config.relative_state_size)
    attn_shapes = {
        "wq_du": (q_dim, h),
        "wk_dv": (kv_dim, h),
        "wv_dv": (kv_dim, h),
        "wr_du": (rel_dim, h),
        "gate_attn": (q_dim, h),
        "wo_ud": (h, q_dim),
    }
    shapes: dict[str, tuple[int, int]] = {}
    for layer in range(int(config.num_layers)):
        for mat in ATTENTION_MATRICES:
            shapes[f"layers.{layer}.attn.{mat}.weight"] = attn_shapes[mat]
    shapes[OUTPUT_TABLE] = (int(config.unpadded_vocabulary_size), h)
    return shapes


def verify_dense_b5c(dense_path: Path, *, config: TextConfig) -> str:
    """Verify `dense.fit-attn-b5c-out-b5c.safetensors` has exact 290 block5/g32 keys, dtypes, and model shapes."""
    if not dense_path.is_file():
        raise FileNotFoundError(f"Missing dense fit file: {dense_path}")
    shape_map = expected_dense_b5c_shapes(config)
    expected_keys = {f"{base}.{suf}" for base in shape_map for suf in ("numbers", "scales")}
    with safe_open(dense_path, framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        meta = dict(sf.metadata() or {})
        missing = sorted(expected_keys - keys)
        extra = sorted(keys - expected_keys)
        if missing:
            raise ValueError(f"{dense_path}: missing {len(missing)} required dense tensors (first 6: {missing[:6]})")
        if extra:
            raise ValueError(
                f"{dense_path}: unexpected extra dense tensors (could shadow block5 in fit_dense.load_fitted): "
                f"{extra[:6]}"
            )
        for base, (exp_r, exp_c) in shape_map.items():
            if meta.get(f"{base}.grid") != "block5" or meta.get(f"{base}.group") != "32":
                raise ValueError(
                    f"{dense_path}: unexpected grid/group metadata for {base}: "
                    f"grid={meta.get(f'{base}.grid')!r}, group={meta.get(f'{base}.group')!r}"
                )
            nums = sf.get_tensor(f"{base}.numbers")
            scs = sf.get_tensor(f"{base}.scales")
            if nums.dtype != torch.int8 or scs.dtype != torch.float16:
                raise ValueError(
                    f"{dense_path}: unexpected dtypes for {base}: numbers={nums.dtype}, scales={scs.dtype}"
                )
            if tuple(nums.shape) != (exp_r, exp_c) or tuple(scs.shape) != (exp_r, exp_c // 32):
                raise ValueError(
                    f"{dense_path}: shape mismatch for {base}: numbers={tuple(nums.shape)} (expected {(exp_r, exp_c)}), "
                    f"scales={tuple(scs.shape)} (expected {(exp_r, exp_c // 32)})"
                )
            if scs.numel() == 0 or not bool(torch.isfinite(scs).all().item()):
                raise ValueError(f"{dense_path}: invalid/non-finite scales for {base}")
            n_min = int(nums.min().item())
            n_max = int(nums.max().item())
            if n_min < -15 or n_max > 15:
                raise ValueError(
                    f"{dense_path}: block5 codes out of [-15, 15] range for {base}: [{n_min}, {n_max}] "
                    f"(would wrap in dense_hip.cuh 5-bit packing!)"
                )
    return sha256_file(dense_path)


def verify_dense_receipt(
    dense_path: Path,
    dense_receipt_path: Path,
    *,
    config: TextConfig,
    expected_run_id: str,
    expected_stats_receipt_sha256: str,
) -> str:
    """Verify both `dense.fit-attn-b5c-out-b5c.safetensors` and its provenance binding to this run's stats."""
    if not dense_receipt_path.is_file():
        raise FileNotFoundError(f"Missing dense provenance receipt: {dense_receipt_path}")
    dense_sha = verify_dense_b5c(dense_path, config=config)
    rec = json.loads(dense_receipt_path.read_text(encoding="utf-8"))
    if (
        rec.get("run_id") != expected_run_id
        or rec.get("stats_receipt_sha256") != expected_stats_receipt_sha256
        or rec.get("dense_file") != dense_path.name
        or rec.get("sha256") != dense_sha
    ):
        raise ValueError(f"{dense_receipt_path}: dense provenance receipt mismatch (stale or foreign dense fit)")
    return dense_sha


def assert_no_shadow_single_pack(fit_dir: Path, *, layer: int, part: str, tag: str) -> None:
    """Reject `layerN.PART.fit-TAG.safetensors` which silently shadows `.b*.safetensors` in `cut/trellis.py:282`."""
    shadow = fit_dir / f"layer{layer}.{part}.fit-{tag}.safetensors"
    if shadow.exists():
        raise ValueError(
            f"Shadow single-file pack {shadow} exists and would take precedence over bit-sharded files in cut/trellis.py!"
        )


def verify_uniform_bank(
    cut_cache: Path,
    *,
    bits: int,
    part: str,
    num_layers: int,
    num_experts: int,
    expected_table_sha256: str,
) -> list[Path]:
    """Verify exact 24 layers x 128 experts exist for uniform bank `fit-v{bits}` with zero shadow/stray files."""
    expected_experts = list(range(num_experts))
    req_keys = {"experts", "start_state", "scale", *(f"plane.{p}" for p in range(bits))}
    tag = f"v{bits}"
    paths: list[Path] = []
    for layer in range(num_layers):
        assert_no_shadow_single_pack(cut_cache, layer=layer, part=part, tag=tag)
        all_matches = sorted(cut_cache.glob(f"layer{layer}.{part}.fit-{tag}.b*.safetensors"))
        fpath = cut_cache / f"layer{layer}.{part}.fit-{tag}.b{bits}.safetensors"
        if all_matches != [fpath]:
            raise ValueError(
                f"Uniform bank {tag} layer{layer}.{part}: expected {[fpath.name]}, found {[p.name for p in all_matches]}"
            )
        with safe_open(fpath, framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            missing = req_keys - keys
            if missing:
                raise ValueError(f"{fpath}: missing keys {sorted(missing)}")
            meta = dict(sf.metadata() or {})
            if meta.get("table_sha256") != expected_table_sha256:
                raise ValueError(
                    f"{fpath}: table_sha256={meta.get('table_sha256')} != expected {expected_table_sha256}"
                )
            exps = sf.get_tensor("experts").tolist()
            if sorted(int(e) for e in exps) != expected_experts:
                raise ValueError(f"{fpath}: experts coverage invalid (len={len(exps)})")
            sc = sf.get_tensor("scale")
            if sc.shape[0] != num_experts or not bool(torch.isfinite(sc).all().item()):
                raise ValueError(f"{fpath}: invalid/non-finite scales")
        paths.append(fpath)

    # Also scan for any stray layer files with the EXACT bank tag boundary (never matching e.g. fit-v2-other-*!).
    all_bank_files = sorted(
        {
            *cut_cache.glob(f"layer*.{part}.fit-{tag}.safetensors"),
            *cut_cache.glob(f"layer*.{part}.fit-{tag}.b*.safetensors"),
        }
    )
    if all_bank_files != sorted(paths):
        stray = sorted({p.name for p in all_bank_files} - {p.name for p in paths})
        raise ValueError(f"Unexpected stray files for uniform bank {tag} {part}: {stray[:6]}")
    return paths


def bank_receipt_path(work_dir: Path, *, bits: int, part: str) -> Path:
    return work_dir / f"BANK_RECEIPT_v{bits}_{part.replace('-', '_')}.json"


def write_uniform_bank_receipt(
    work_dir: Path,
    *,
    bits: int,
    part: str,
    run_id: str,
    stats_receipt_sha256: str,
    table_sha256: str,
    bank_files: list[Path],
) -> str:
    bank_digest, file_shas = digest_file_map(bank_files)
    rpath = bank_receipt_path(work_dir, bits=bits, part=part)
    atomic_write_json(
        rpath,
        {
            "schema": "public_bank_receipt.v1",
            "run_id": run_id,
            "bits": bits,
            "part": part,
            "stats_receipt_sha256": stats_receipt_sha256,
            "table_sha256": table_sha256,
            "bank_files_sha256": bank_digest,
            "files_sha256": file_shas,
        },
    )
    return bank_digest


def verify_uniform_bank_with_receipt(
    cut_cache: Path,
    work_dir: Path,
    *,
    bits: int,
    part: str,
    num_layers: int,
    num_experts: int,
    expected_run_id: str,
    expected_stats_receipt_sha256: str,
    expected_table_sha256: str,
) -> list[Path]:
    """Verify uniform bank files AND cryptographic binding to the current fitting `STATS_RECEIPT.json`."""
    rpath = bank_receipt_path(work_dir, bits=bits, part=part)
    if not rpath.is_file():
        raise FileNotFoundError(f"Missing uniform bank receipt: {rpath}")
    paths = verify_uniform_bank(
        cut_cache,
        bits=bits,
        part=part,
        num_layers=num_layers,
        num_experts=num_experts,
        expected_table_sha256=expected_table_sha256,
    )
    rec = json.loads(rpath.read_text(encoding="utf-8"))
    live_digest, live_map = digest_file_map(paths)
    if (
        rec.get("schema") != "public_bank_receipt.v1"
        or rec.get("run_id") != expected_run_id
        or rec.get("bits") != bits
        or rec.get("part") != part
        or rec.get("stats_receipt_sha256") != expected_stats_receipt_sha256
        or rec.get("table_sha256") != expected_table_sha256
        or rec.get("bank_files_sha256") != live_digest
        or rec.get("files_sha256") != live_map
    ):
        raise ValueError(f"{rpath}: uniform bank receipt mismatch (stale bank after stats/table rebuild)")
    return paths


def is_pure_raw_document(ids: list[int]) -> bool:
    """Return True iff `ids` is a valid non-chat document containing zero chat role/control tokens."""
    return len(ids) >= 2 and not any(tok in CHAT_CONTROL_TOKENS for tok in ids)


def select_pure_raw_probe_indices(docs: list[list[int]], probe_jsonl: Path) -> list[int]:
    """Return sorted indices of rows marked `is_chat: false` in hash-verified, row-aligned `public_probe.jsonl`.

    Applies `is_pure_raw_document(ids)` as a mandatory second guard so neither unframed chat rows
    (`is_chat: true` without markers) nor mislabeled chat rows (`is_chat: false` containing chat
    control tokens) can ever enter Stage 5 `delta_kl_raw`.
    """
    if not probe_jsonl.is_file():
        raise FileNotFoundError(f"Missing required probe metadata JSONL: {probe_jsonl}")
    raw_lines = [ln for ln in probe_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(raw_lines) != len(docs):
        raise ValueError(
            f"Probe metadata row-count mismatch: {probe_jsonl} has {len(raw_lines)} rows vs {len(docs)} IDS docs"
        )
    raw_indices: list[int] = []
    for i, (line, ids) in enumerate(zip(raw_lines, docs, strict=True)):
        try:
            row = json.loads(line)
        except Exception as exc:
            raise ValueError(f"Malformed JSON in {probe_jsonl} at row {i}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Non-object JSON row in {probe_jsonl} at row {i}")
        is_chat = row.get("is_chat")
        if type(is_chat) is not bool:
            raise ValueError(f"Missing/non-bool 'is_chat' in {probe_jsonl} at row {i}: {is_chat!r}")
        if row.get("split") != "probe":
            raise ValueError(f"Missing or unexpected split={row.get('split')!r} in {probe_jsonl} at row {i}")
        nt = row.get("num_tokens")
        if type(nt) is not int or nt != len(ids):
            raise ValueError(
                f"Missing or mismatched num_tokens in {probe_jsonl} at row {i}: num_tokens={nt!r} != len(ids)={len(ids)}"
            )
        if not is_chat:
            if not is_pure_raw_document(ids):
                raise ValueError(
                    f"Probe row {i} is marked is_chat=false in {probe_jsonl} but fails pure-raw control-token guard"
                )
            raw_indices.append(i)
    if not raw_indices:
        raise ValueError(
            f"Probe set has 0 pure raw (`is_chat: false`) documents out of {len(docs)} total documents; "
            "refusing to measure Stage 5 delta_kl_raw on chat/user-prompt tokens"
        )
    return raw_indices


def verify_sensitivity_json(
    sens_path: Path,
    *,
    num_layers: int,
    expected_run_id: str,
    expected_probe_sha256: str,
    expected_probe_jsonl_sha256: str,
    expected_probe_docs: int,
    expected_probe_tokens: int,
    expected_probe_raw_docs: int,
    expected_probe_raw_tokens: int,
    expected_table_shas: dict[int, str],
    expected_v2_v3_banks_sha256: str,
) -> dict[str, Any]:
    """Verify 48-part pure-raw leave-one-part-down sensitivity JSON before reuse or RD assembly."""
    if not sens_path.is_file():
        raise FileNotFoundError(f"Missing sensitivity JSON: {sens_path}")
    if expected_probe_raw_docs <= 0 or expected_probe_raw_docs > expected_probe_docs:
        raise ValueError(
            f"Invalid expected_probe_raw_docs={expected_probe_raw_docs} for expected_probe_docs={expected_probe_docs}"
        )
    if expected_probe_raw_tokens < 2 * expected_probe_raw_docs or expected_probe_raw_tokens > expected_probe_tokens:
        raise ValueError(
            f"Invalid expected_probe_raw_tokens={expected_probe_raw_tokens} for expected_probe_tokens={expected_probe_tokens}"
        )
    data = json.loads(sens_path.read_text(encoding="utf-8"))
    if data.get("schema") != SENSITIVITY_SCHEMA:
        raise ValueError(f"{sens_path}: schema mismatch ({data.get('schema')!r} != {SENSITIVITY_SCHEMA!r})")
    if data.get("raw_only") is not True:
        raise ValueError(f"{sens_path}: refusing non-raw-only sensitivity JSON (raw_only={data.get('raw_only')!r})")
    if data.get("run_id") != expected_run_id:
        raise ValueError(f"{sens_path}: run_id mismatch ({data.get('run_id')} != {expected_run_id})")
    if data.get("probe_ids_sha256") != expected_probe_sha256:
        raise ValueError(f"{sens_path}: probe_ids_sha256 mismatch")
    if data.get("probe_jsonl_sha256") != expected_probe_jsonl_sha256:
        raise ValueError(f"{sens_path}: probe_jsonl_sha256 mismatch")
    expected_excluded = expected_probe_docs - expected_probe_raw_docs
    for field, expected_val in (
        ("probe_docs", expected_probe_docs),
        ("probe_tokens", expected_probe_tokens),
        ("probe_raw_docs", expected_probe_raw_docs),
        ("probe_raw_tokens", expected_probe_raw_tokens),
        ("probe_excluded_chat_docs", expected_excluded),
    ):
        got = data.get(field)
        if type(got) is not int or got != expected_val:
            raise ValueError(f"{sens_path}: {field} mismatch ({got!r} != {expected_val})")
    if data.get("v2_v3_banks_sha256") != expected_v2_v3_banks_sha256:
        raise ValueError(f"{sens_path}: v2/v3 fitted bank digest mismatch (stale sensitivity)")
    tbl_meta = data.get("table_sha256") or {}
    for b in (2, 3):
        if tbl_meta.get(str(b)) != expected_table_shas[b]:
            raise ValueError(f"{sens_path}: table_sha256 mismatch for b{b}")
    parts = data.get("parts")
    if not isinstance(parts, dict):
        raise ValueError(f"{sens_path}: missing 'parts' dict")
    expected_keys = {f"layer{layer}.{part}" for layer in range(num_layers) for part in EXPERT_PARTS}
    if set(parts.keys()) != expected_keys:
        raise ValueError(
            f"{sens_path}: expected exact {len(expected_keys)} keys, got {len(parts)} "
            f"(missing={sorted(expected_keys - set(parts.keys()))[:5]})"
        )
    for key in sorted(expected_keys):
        entry = parts[key]
        if not isinstance(entry, dict):
            raise ValueError(f"{sens_path}: malformed part entry for {key}")
        for field in ("delta_kl_raw", "delta_kl_3_to_2", "kl_v2"):
            raw_v = entry.get(field)
            if not isinstance(raw_v, (int, float)) or isinstance(raw_v, bool) or not math.isfinite(float(raw_v)):
                raise ValueError(f"{sens_path}: non-finite {field} for {key}")
        if float(entry["delta_kl_raw"]) != float(entry["delta_kl_3_to_2"]):
            raise ValueError(f"{sens_path}: delta_kl_raw != delta_kl_3_to_2 in pure-raw sensitivity for {key}")
    base_kl = data.get("baseline_v3_kl")
    if not isinstance(base_kl, (int, float)) or isinstance(base_kl, bool) or not math.isfinite(float(base_kl)) or float(base_kl) <= 0.0:
        raise ValueError(f"{sens_path}: invalid baseline_v3_kl ({base_kl!r})")
    return data


def verify_assembled_experts(
    fit_dir: Path,
    *,
    tag: str,
    bits_json_path: Path,
    num_layers: int,
    num_experts: int,
    expected_table_shas: dict[int, str],
) -> list[Path]:
    """Verify exact 48 layer-parts x 128 experts (6,144 matrices) match `bits_json_path` with zero shadow packs."""
    if not bits_json_path.is_file():
        raise FileNotFoundError(f"Missing bits table JSON: {bits_json_path}")
    bits_obj = json.loads(bits_json_path.read_text(encoding="utf-8"))
    experts_map = bits_obj.get("experts")
    if not isinstance(experts_map, dict):
        raise ValueError(f"{bits_json_path}: missing 'experts' map")

    expected_keys = [f"layer{layer}.{part}" for layer in range(num_layers) for part in EXPERT_PARTS]
    if set(experts_map.keys()) != set(expected_keys):
        raise ValueError(f"{bits_json_path}: expected {len(expected_keys)} layer-part keys, got {len(experts_map)}")

    found_files: list[Path] = []
    total_matrices = 0
    for layer in range(num_layers):
        for part in EXPERT_PARTS:
            assert_no_shadow_single_pack(fit_dir, layer=layer, part=part, tag=tag)
            key = f"layer{layer}.{part}"
            expected_bits = [int(x) for x in experts_map[key]]
            if len(expected_bits) != num_experts:
                raise ValueError(f"{bits_json_path}: {key} has {len(expected_bits)} entries != {num_experts}")
            observed: dict[int, int] = {}
            part_files = sorted(fit_dir.glob(f"layer{layer}.{part}.fit-{tag}.b*.safetensors"))
            if not part_files:
                raise FileNotFoundError(f"Missing assembled expert files for {key} (tag={tag}) in {fit_dir}")
            for pf in part_files:
                m = re.search(r"\.b([2-5])\.safetensors$", pf.name)
                if not m:
                    raise ValueError(f"Unexpected bit-width suffix in {pf.name}")
                b = int(m.group(1))
                with safe_open(pf, framework="pt", device="cpu") as sf:
                    meta = dict(sf.metadata() or {})
                    if meta.get("table_sha256") != expected_table_shas[b]:
                        raise ValueError(f"{pf}: table_sha256 mismatch for b{b}")
                    req_keys = {"experts", "start_state", "scale", *(f"plane.{p}" for p in range(b))}
                    missing = req_keys - set(sf.keys())
                    if missing:
                        raise ValueError(f"{pf}: missing keys {sorted(missing)}")
                    exps = [int(e) for e in sf.get_tensor("experts").tolist()]
                    sc = sf.get_tensor("scale")
                    if sc.shape[0] != len(exps) or not bool(torch.isfinite(sc).all().item()):
                        raise ValueError(f"{pf}: invalid/non-finite scales")
                    for e in exps:
                        if e in observed:
                            raise ValueError(f"{key}: duplicate expert {e} across bit-width files")
                        observed[e] = b
                found_files.append(pf)

            if set(observed.keys()) != set(range(num_experts)):
                raise ValueError(f"{key}: expected experts 0..{num_experts - 1}, got {len(observed)} experts")
            diffs = sum(1 for e in range(num_experts) if observed[e] != expected_bits[e])
            if diffs != 0:
                raise ValueError(f"{key}: {diffs}/{num_experts} expert bit-widths disagree with {bits_json_path}")
            total_matrices += num_experts

    expected_total = num_layers * len(EXPERT_PARTS) * num_experts
    if total_matrices != expected_total:
        raise ValueError(f"Expected {expected_total} expert matrices, verified {total_matrices}")

    all_tag_files = sorted(fit_dir.glob(f"layer*.fit-{tag}*.safetensors"))
    if all_tag_files != sorted(found_files):
        stray = sorted({p.name for p in all_tag_files} - {p.name for p in found_files})
        raise ValueError(f"Unexpected stray/shadow files for tag {tag!r} in {fit_dir}: {stray[:6]}")
    return sorted(found_files)


def compute_quant_artifacts_digest(
    expert_files: list[Path],
    dense_file: Path,
    table_files: list[Path],
) -> tuple[str, dict[str, str]]:
    """Compute a single cryptographic digest binding all assembled expert, dense, and table files."""
    return digest_file_map([*expert_files, dense_file, *table_files])


def verify_teacher_final(
    final_path: Path,
    *,
    expected_ids_sha256: str,
    expected_docs: int,
) -> bool:
    """Return True iff cached uncut teacher `.final.safetensors` has exact `final.0..N-1` keys, `ids_sha256`, `cut=[]`, and valid `Settings`."""
    if not final_path.is_file():
        return False
    try:
        with safe_open(final_path, framework="pt", device="cpu") as sf:
            meta = dict(sf.metadata() or {})
            if meta.get("ids_sha256") != expected_ids_sha256:
                return False
            if json.loads(meta.get("cut", '["invalid"]')) != []:
                return False
            made = json.loads(meta.get("made", "{}"))
            if not made.get("fast_bf16", False):
                return False
            sdict = json.loads(meta["settings"])
            sdict["reversed_expert_sum_layers"] = tuple(sdict["reversed_expert_sum_layers"])
            Settings(**sdict)
            expected_keys = {f"final.{i}" for i in range(expected_docs)}
            if set(sf.keys()) != expected_keys:
                return False
    except Exception:
        return False
    return True


def should_use_resident_stats(card_mem_gb: float, *, no_resident_stats: bool = False) -> bool:
    """Enable `--resident` for full expert Hessian gathering when safe VRAM budget >= 68 GB."""
    return (not no_resident_stats) and (card_mem_gb >= MIN_RESIDENT_STATS_VRAM_GB)


def verify_score_report(
    report: dict[str, Any],
    *,
    split_tag: str,
    expected_positions: int,
    max_kl: float,
    min_agree: float,
    expected_assistant_positions: int | None = None,
) -> dict[str, Any]:
    """Enforce exact integer position count, finite thresholds, and finite passing quality metrics.

    When `expected_assistant_positions` is provided (e.g. for chat `replies` splits), validates
    BOTH full-sequence position count / finiteness AND gates pass/fail on `report["assistant"]`
    (assistant-generated tokens `<|message_model|>` through `<|content_model_end_sampling|>`).
    """
    max_kl, min_agree = validate_score_thresholds(max_kl, min_agree, split_tag=split_tag)
    if type(expected_positions) is not int or expected_positions <= 0:
        raise ValueError(f"Invalid expected_positions for {split_tag}: {expected_positions!r}")
    raw_pos = report.get("positions")
    if type(raw_pos) is not int or raw_pos != expected_positions:
        raise ValueError(f"Score gate FAILED ({split_tag}): positions={raw_pos!r} != expected int {expected_positions}")
    raw_kl = report.get("kl")
    raw_agree = report.get("agree")
    if isinstance(raw_kl, bool) or not isinstance(raw_kl, (int, float)):
        raise ValueError(f"Score gate FAILED ({split_tag}): invalid kl={raw_kl!r}")
    if isinstance(raw_agree, bool) or not isinstance(raw_agree, (int, float)):
        raise ValueError(f"Score gate FAILED ({split_tag}): invalid agree={raw_agree!r}")
    full_kl, full_agree = validate_score_metric_domain(float(raw_kl), float(raw_agree), split_tag=split_tag)

    if expected_assistant_positions is not None:
        if type(expected_assistant_positions) is not int or expected_assistant_positions <= 0:
            raise ValueError(
                f"Invalid expected_assistant_positions for {split_tag}: {expected_assistant_positions!r}"
            )
        asst = report.get("assistant")
        if not isinstance(asst, dict):
            raise ValueError(
                f"Score gate FAILED ({split_tag}): missing assistant-turn summary in score report"
            )
        asst_pos = asst.get("positions")
        if type(asst_pos) is not int or asst_pos != expected_assistant_positions:
            raise ValueError(
                f"Score gate FAILED ({split_tag} assistant): positions={asst_pos!r} "
                f"!= expected int {expected_assistant_positions}"
            )
        asst_kl_raw = asst.get("kl")
        asst_agree_raw = asst.get("agree")
        if isinstance(asst_kl_raw, bool) or not isinstance(asst_kl_raw, (int, float)):
            raise ValueError(f"Score gate FAILED ({split_tag} assistant): invalid kl={asst_kl_raw!r}")
        if isinstance(asst_agree_raw, bool) or not isinstance(asst_agree_raw, (int, float)):
            raise ValueError(f"Score gate FAILED ({split_tag} assistant): invalid agree={asst_agree_raw!r}")
        kl, agree = validate_score_metric_domain(
            float(asst_kl_raw), float(asst_agree_raw), split_tag=f"{split_tag} assistant"
        )
        passed = (kl <= max_kl) and (agree >= min_agree)
        verdict = {
            "split": split_tag,
            "metric_scope": "assistant",
            "positions": asst_pos,
            "expected_positions": expected_assistant_positions,
            "kl": kl,
            "agree": agree,
            "full_positions": raw_pos,
            "full_expected_positions": expected_positions,
            "full_kl": full_kl,
            "full_agree": full_agree,
            "max_kl": max_kl,
            "min_agree": min_agree,
            "passed": passed,
        }
        if not passed:
            raise RuntimeError(
                f"Score gate FAILED ({split_tag} assistant): kl={kl:.6f} (max {max_kl:.6f}), "
                f"agree={agree:.5f} (min {min_agree:.5f}) [full_kl={full_kl:.6f}, full_agree={full_agree:.5f}]"
            )
        return verdict

    passed = (full_kl <= max_kl) and (full_agree >= min_agree)
    verdict = {
        "split": split_tag,
        "metric_scope": "full",
        "positions": raw_pos,
        "expected_positions": expected_positions,
        "kl": full_kl,
        "agree": full_agree,
        "max_kl": max_kl,
        "min_agree": min_agree,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(
            f"Score gate FAILED ({split_tag}): kl={full_kl:.6f} (max {max_kl:.6f}), "
            f"agree={full_agree:.5f} (min {min_agree:.5f})"
        )
    return verdict


def verify_score_gate_receipt_for_export(
    *,
    score_gate_path: Path,
    cut_results: Path,
    run_id: str,
    resolved_model_sha: str,
    quant_digest: str,
    ids_sha256: dict[str, str],
    expected_positions_by_split: dict[str, int],
    expected_assistant_positions_by_split: dict[str, int | None],
    thresholds_by_split: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    """Verify `SCORE_GATE_RECEIPT.json` against live report hashes, current finite CLI thresholds, and quant digest."""
    if not score_gate_path.is_file():
        raise RuntimeError(f"Refusing to export without passing score gate receipt: {score_gate_path}")
    if set(expected_assistant_positions_by_split.keys()) != {"raw", "replies"}:
        raise ValueError(
            f"Refusing to verify {SCORE_GATE_SCHEMA} export receipt: expected_assistant_positions_by_split "
            f"must have exact keys {{'raw', 'replies'}} (got {sorted(expected_assistant_positions_by_split.keys())!r})"
        )
    rep_asst_exp = expected_assistant_positions_by_split["replies"]
    if type(rep_asst_exp) is not int or rep_asst_exp <= 0:
        raise ValueError(
            f"Refusing to verify {SCORE_GATE_SCHEMA} export receipt: replies requires positive int "
            f"expected_assistant_positions (got {rep_asst_exp!r})"
        )
    if expected_assistant_positions_by_split["raw"] is not None:
        raise ValueError(
            f"Refusing to verify {SCORE_GATE_SCHEMA} export receipt: raw split must use full-sequence gating "
            f"(expected_assistant_positions must be None, got {expected_assistant_positions_by_split['raw']!r})"
        )
    gate = json.loads(score_gate_path.read_text(encoding="utf-8"))
    if (
        gate.get("schema") != SCORE_GATE_SCHEMA
        or gate.get("run_id") != run_id
        or gate.get("resolved_model_sha") != resolved_model_sha
        or gate.get("quant_artifacts_sha256") != quant_digest
        or gate.get("all_passed") is not True
    ):
        raise RuntimeError(f"Refusing to export: {score_gate_path} is stale or failed verification")

    verified_splits: dict[str, Any] = {}
    for split_tag, ids_key in (("raw", "public_held1_raw.ids"), ("replies", "public_held1_replies.ids")):
        sp = (gate.get("splits") or {}).get(split_tag)
        if not isinstance(sp, dict) or sp.get("passed") is not True:
            raise RuntimeError(f"Refusing to export: split {split_tag!r} did not pass in {score_gate_path}")
        if sp.get("ids_sha256") != ids_sha256[ids_key]:
            raise RuntimeError(f"Refusing to export: split {split_tag!r} ids_sha256 mismatch")
        rep_file = sp.get("report_file")
        rep_sha = sp.get("report_sha256")
        if not isinstance(rep_file, str) or not isinstance(rep_sha, str):
            raise RuntimeError(f"Refusing to export: missing report metadata for {split_tag!r}")
        rep_path = cut_results / rep_file
        if not rep_path.is_file() or sha256_file(rep_path) != rep_sha:
            raise RuntimeError(f"Refusing to export: report file missing or SHA mismatch for {split_tag!r}: {rep_path}")
        report = json.loads(rep_path.read_text(encoding="utf-8"))
        max_kl, min_agree = thresholds_by_split[split_tag]
        expected_scope = "assistant" if split_tag == "replies" else "full"
        verdict = verify_score_report(
            report,
            split_tag=split_tag,
            expected_positions=expected_positions_by_split[split_tag],
            max_kl=max_kl,
            min_agree=min_agree,
            expected_assistant_positions=expected_assistant_positions_by_split.get(split_tag),
        )
        if sp.get("metric_scope") != expected_scope or verdict["metric_scope"] != expected_scope:
            raise RuntimeError(
                f"Refusing to export: split {split_tag!r} metric_scope mismatch "
                f"(receipt={sp.get('metric_scope')!r}, verified={verdict['metric_scope']!r}, expected={expected_scope!r})"
            )
        verdict["ids_sha256"] = ids_sha256[ids_key]
        verdict["report_file"] = rep_file
        verdict["report_sha256"] = rep_sha
        verified_splits[split_tag] = verdict
    return verified_splits


def _resident_half_layer(expert_layers: Any, layer: int):
    hl = expert_layers.layers[layer]
    if hl is not None:
        return hl, True
    if layer in expert_layers.cpu_layers:
        return expert_layers.cpu_layers[layer], False
    raise RuntimeError(f"Layer {layer} not found in ResidentExperts.layers or .cpu_layers")


def _invalidate_resident_scratch(expert_layers: Any, layer: int) -> None:
    if getattr(expert_layers, "scratch_layer", None) == layer:
        expert_layers.scratch_layer = None


def _decode_layer_write_only_bf16(
    name: str,
    *,
    part: str,
    shape: tuple[int, int, int],
    decode_device: torch.device | str,
    out_device: torch.device | str,
) -> torch.Tensor:
    """Write-only decode into a fresh BF16 tensor without reading uninitialized memory for SNR logging."""
    from cut import trellis as trellis_code

    n_exp, nrows, ncols = shape
    out = torch.empty(shape, dtype=torch.bfloat16, device=out_device)
    seen: set[int] = set()
    for eid, mat in trellis_code.decoded_layer(name, ncols, decode_device):
        if mat.shape != (nrows, ncols):
            raise ValueError(f"{name} expert {eid}: shape {tuple(mat.shape)} != {(nrows, ncols)}")
        if part == "gate-up":
            mat = deinterleave_gate_up_rows(mat.unsqueeze(0))[0]
        out[eid].copy_(mat.to(dtype=torch.bfloat16, device=out_device))
        seen.add(int(eid))
    if seen != set(range(n_exp)):
        raise RuntimeError(f"{name}: write-only decode covered {len(seen)}/{n_exp} experts")
    return out


@torch.no_grad()
def _eval_probe_kl_fp64(
    model: Any,
    docs: list[list[int]],
    finals: list[torch.Tensor],
    teacher_finals: list[torch.Tensor],
    teacher_settings: Any,
    uncut_unembed_f32: torch.Tensor,
    *,
    require_pure_raw: bool = True,
) -> tuple[float, float]:
    """Compute exact token-weighted FP64 forward KL and top-1 agreement against uncut BF16 teacher."""
    from cut.score import POSITION_CHUNK, logits_as

    if require_pure_raw:
        for doc_idx, ids in enumerate(docs):
            if not is_pure_raw_document(ids):
                raise ValueError(
                    f"Refusing to score chat/control tokens in pure-raw Stage 5 sensitivity (doc_idx={doc_idx})"
                )

    kl_sum = 0.0
    agree_sum = 0.0
    tok_total = 0
    for ids, fin, t_fin in zip(docs, finals, teacher_finals, strict=True):
        fin_d = fin.to(model.device)
        t_fin_d = t_fin.to(model.device)
        npos = len(ids) - 1
        for s0 in range(0, npos, POSITION_CHUNK):
            s1 = min(s0 + POSITION_CHUNK, npos)
            sl = slice(s0, s1)
            t_lp = torch.log_softmax(logits_as(model, t_fin_d[sl], uncut_unembed_f32, teacher_settings).double(), dim=-1)
            r_lp = torch.log_softmax(logits_as(model, fin_d[sl], uncut_unembed_f32, model.settings).double(), dim=-1)
            kl = (t_lp.exp() * (t_lp - r_lp)).sum(dim=-1)
            agree = (t_lp.argmax(dim=-1) == r_lp.argmax(dim=-1)).double()
            kl_sum += float(kl.sum().item())
            agree_sum += float(agree.sum().item())
            tok_total += s1 - s0
    if tok_total <= 0:
        raise RuntimeError("Probe evaluation produced zero scored tokens")
    mean_kl = kl_sum / tok_total
    mean_agree = agree_sum / tok_total
    if not (math.isfinite(mean_kl) and math.isfinite(mean_agree)):
        raise RuntimeError(f"Non-finite probe evaluation metrics: kl={mean_kl!r}, agree={mean_agree!r}")
    return mean_kl, mean_agree


def _run_subprocess(cmd: list[str], env: dict[str, str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    t0 = time.time()
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(
        cmd,
        env=env,
        cwd=str(TRELLIS_ROOT),
        capture_output=capture,
        text=True,
    )
    if capture:
        if proc.stdout:
            print(proc.stdout, flush=True)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    print(f"<<< DONE ({time.time() - t0:.1f}s): {' '.join(cmd)}", flush=True)
    return proc


@contextlib.contextmanager
def acquire_file_lock(lock_path: Path, *, shared: bool = False) -> Iterator[Any]:
    """Non-blocking flock on `lock_path` preventing concurrent conflicting writers."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    mode = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB
    try:
        try:
            fcntl.flock(fh.fileno(), mode)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process currently holds lock {lock_path}") from exc
        if not shared:
            fh.seek(0)
            fh.truncate()
            fh.write(f"pid={os.getpid()}\n")
            fh.flush()
        yield fh
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def acquire_run_lock(run_root: Path):
    return acquire_file_lock(run_root / ".refit.lock", shared=False)


def _recover_interrupted_dir(
    dst_dir: Path,
    *,
    marker_file: str,
    ownership_check: Any = None,
) -> None:
    """Recover `dst_dir` ONLY if a sole runner-owned `.{name}.old-*` backup exists and `dst_dir` is absent."""
    if dst_dir.exists() or not dst_dir.parent.is_dir():
        return
    candidates = sorted(
        p
        for p in dst_dir.parent.glob(f".{dst_dir.name}.old-*")
        if p.is_dir() and (p / marker_file).is_file()
    )
    if len(candidates) != 1:
        return
    cand = candidates[0]
    if ownership_check is not None and not ownership_check(cand):
        raise RuntimeError(f"Refusing to recover unowned backup directory {cand} into {dst_dir}")
    print(f"[Recovery] Restoring verified backup {cand.name} -> {dst_dir.name}", flush=True)
    os.replace(cand, dst_dir)


def _reclaim_owned_staging_dirs(parent: Path, prefix: str) -> None:
    """Only delete runner-owned staging directories inside `run_root` that carry `STAGING_OWNER_FILE`."""
    if not parent.is_dir():
        return
    for p in parent.glob(f"{prefix}*"):
        if p.is_dir() and (p / STAGING_OWNER_FILE).is_file():
            print(f"[Cleanup] Reclaiming runner-owned staging directory: {p.name}", flush=True)
            shutil.rmtree(p, ignore_errors=True)


def _replace_dir_recoverably(
    staging_dir: Path,
    dst_dir: Path,
    *,
    existing_ownership_check: Any = None,
) -> None:
    """Replace `dst_dir` with `staging_dir` with collision-free backup and ownership check BEFORE unlinking marker."""
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    if dst_dir.exists():
        if not dst_dir.is_dir():
            raise RuntimeError(f"Destination exists and is not a directory: {dst_dir}")
        is_non_empty = any(dst_dir.iterdir())
        if is_non_empty and existing_ownership_check is not None and not existing_ownership_check(dst_dir):
            raise RuntimeError(f"Refusing to replace non-empty unowned existing directory: {dst_dir}")
        backup = dst_dir.with_name(f".{dst_dir.name}.old-{os.getpid()}-{time.time_ns()}")
        if backup.exists():
            raise RuntimeError(f"Backup collision refusing to overwrite existing path: {backup}")
        marker = staging_dir / STAGING_OWNER_FILE
        marker_text = marker.read_text(encoding="utf-8") if marker.is_file() else None
        os.replace(dst_dir, backup)
        try:
            if marker.exists():
                marker.unlink()
            os.replace(staging_dir, dst_dir)
        except Exception:
            if staging_dir.exists() and marker_text is not None and not marker.exists():
                atomic_write_text(marker, marker_text)
            if not dst_dir.exists() and backup.exists():
                os.replace(backup, dst_dir)
            raise
        shutil.rmtree(backup, ignore_errors=True)
    else:
        marker = staging_dir / STAGING_OWNER_FILE
        marker_text = marker.read_text(encoding="utf-8") if marker.is_file() else None
        if marker.exists():
            marker.unlink()
        try:
            os.replace(staging_dir, dst_dir)
        except Exception:
            if staging_dir.exists() and marker_text is not None:
                atomic_write_text(staging_dir / STAGING_OWNER_FILE, marker_text)
            raise


@torch.no_grad()
def run_leave_one_part_down_sensitivity(
    *,
    model_dir: Path,
    cut_cache: Path,
    cut_results: Path,
    probe_ids: Path,
    probe_sha256: str,
    probe_jsonl: Path,
    probe_jsonl_sha256: str,
    sens_json_path: Path,
    run_id: str,
    table_shas: dict[int, str],
    v2_v3_banks_sha256: str,
    positions_at_once: int,
    env: dict[str, str],
) -> dict[str, Any]:
    """Measure exact real-stack 48-part `v3 -> v2` leave-one-part-down KL sensitivity on PURE RAW (`is_chat: false`) docs of `public_probe.ids`."""
    from cut import fast_bf16
    from cut.score import groups_of, load_run
    from cut.streamed import load_model

    docs = read_ids_documents(probe_ids)
    total_tokens = sum(len(d) for d in docs)
    raw_indices = select_pure_raw_probe_indices(docs, probe_jsonl)
    raw_docs = [docs[i] for i in raw_indices]
    raw_tokens = sum(len(d) for d in raw_docs)
    excluded_chat_docs = len(docs) - len(raw_docs)
    config = read_text_config(model_dir)
    num_layers, _ = assert_inkling2_architecture(config)

    teacher_name = "ref-public-probe"
    teacher_final = cut_results / f"{teacher_name}.final.safetensors"
    if not verify_teacher_final(teacher_final, expected_ids_sha256=probe_sha256, expected_docs=len(docs)):
        _run_subprocess(
            [
                sys.executable,
                "-m",
                "cut.score",
                teacher_name,
                "--ids",
                str(probe_ids),
                "--save-final",
                "--fast-bf16",
                "--resident",
                "--positions-at-once",
                str(positions_at_once),
            ],
            env,
        )
    if not verify_teacher_final(teacher_final, expected_ids_sha256=probe_sha256, expected_docs=len(docs)):
        raise RuntimeError(f"Failed to produce valid probe teacher finals: {teacher_final}")

    os.environ["INKLING_WEIGHTS_DIRECTORY_HERE"] = str(model_dir)
    os.environ["INKLING_CUT_CACHE"] = str(cut_cache)
    os.environ["INKLING_CUT_RESULTS"] = str(cut_results)
    os.environ["INKLING_CARD_MEMORY_GB"] = env["INKLING_CARD_MEMORY_GB"]

    teacher_finals, teacher_settings, _ = load_run(teacher_final, probe_ids, teacher=True)
    if len(teacher_finals) != len(docs):
        raise RuntimeError(
            f"Teacher final count mismatch for {probe_ids}: got {len(teacher_finals)}, expected {len(docs)}"
        )
    raw_teacher_finals = [teacher_finals[i] for i in raw_indices]
    del teacher_finals
    raw_inputs = [d[:-1] for d in raw_docs]
    raw_groups = groups_of(raw_inputs, len(raw_inputs), positions_at_once)

    v3_cut = MemberCut([f"0-{num_layers - 1}:gate-up:fit=v3", f"0-{num_layers - 1}:down:fit=v3"], num_layers)
    model = load_model(model_dir, cut=v3_cut, resident=True)
    model.settings = Settings(round_expert_inputs=False, round_to_bfloat16=True)
    model.sixteen_bit = True
    uncut_unembed_f32 = model.host_unembedding.to(model.device).float()

    def eval_current() -> tuple[float, float]:
        finals: list[torch.Tensor] = []
        for grp in raw_groups:
            finals.extend(x.cpu() for x in fast_bf16.final_states(model, grp))
        return _eval_probe_kl_fp64(
            model,
            raw_docs,
            finals,
            raw_teacher_finals,
            teacher_settings,
            uncut_unembed_f32,
            require_pure_raw=True,
        )

    t0 = time.perf_counter()
    base_kl, base_agree = eval_current()
    if not math.isfinite(base_kl) or base_kl <= 0.0:
        raise RuntimeError(f"Invalid baseline v3 probe KL: {base_kl!r}")
    print(
        f"[Stage 5] Baseline v3 on pure-raw public_probe ({len(raw_docs)}/{len(docs)} docs, "
        f"{raw_tokens:,}/{total_tokens:,} tok, excluded {excluded_chat_docs} chat docs): "
        f"KL={base_kl:.6f}, agree={100.0 * base_agree:.2f}% ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    parts_out: dict[str, dict[str, float]] = {}
    for layer in range(num_layers):
        hl, _ = _resident_half_layer(model.expert_layers, layer)
        for part, attr in (("gate-up", "gate_up"), ("down", "down")):
            key = f"layer{layer}.{part}"
            target_tensor: torch.Tensor = getattr(hl, attr)
            backup_cpu = target_tensor.detach().cpu().clone()

            swapped_bf16 = _decode_layer_write_only_bf16(
                f"layer{layer}.{part}.fit-v2",
                part=part,
                shape=tuple(target_tensor.shape),
                decode_device=model.device,
                out_device=target_tensor.device,
            )
            try:
                target_tensor.copy_(swapped_bf16)
                del swapped_bf16
                _invalidate_resident_scratch(model.expert_layers, layer)
                tp = time.perf_counter()
                kl_v2, agree_v2 = eval_current()
            finally:
                target_tensor.copy_(backup_cpu.to(target_tensor.device))
                del backup_cpu
                _invalidate_resident_scratch(model.expert_layers, layer)

            if not math.isfinite(kl_v2):
                raise RuntimeError(f"Non-finite KL during leave-one-down sensitivity for {key}: {kl_v2!r}")
            dkl = kl_v2 - base_kl
            parts_out[key] = {
                "kl_v2": round(kl_v2, 7),
                "agree_v2": round(agree_v2, 6),
                "delta_kl_raw": round(dkl, 7),
                "delta_kl_3_to_2": round(dkl, 7),
                "seconds": round(time.perf_counter() - tp, 2),
            }
            print(
                f"  [Sens] {key:16s} kl_v2={kl_v2:.6f} delta_kl_raw={dkl:+.6f} "
                f"agree={100.0 * agree_v2:.2f}% ({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )

    del model, uncut_unembed_f32, raw_teacher_finals
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {
        "schema": SENSITIVITY_SCHEMA,
        "raw_only": True,
        "run_id": run_id,
        "probe_ids_sha256": probe_sha256,
        "probe_jsonl_sha256": probe_jsonl_sha256,
        "probe_docs": len(docs),
        "probe_tokens": total_tokens,
        "probe_raw_docs": len(raw_docs),
        "probe_raw_tokens": raw_tokens,
        "probe_excluded_chat_docs": excluded_chat_docs,
        "table_sha256": {"2": table_shas[2], "3": table_shas[3]},
        "v2_v3_banks_sha256": v2_v3_banks_sha256,
        "baseline_v3_kl": round(base_kl, 7),
        "baseline_v3_agree": round(base_agree, 6),
        "parts": parts_out,
    }
    atomic_write_json(sens_json_path, payload)
    return verify_sensitivity_json(
        sens_json_path,
        num_layers=num_layers,
        expected_run_id=run_id,
        expected_probe_sha256=probe_sha256,
        expected_probe_jsonl_sha256=probe_jsonl_sha256,
        expected_probe_docs=len(docs),
        expected_probe_tokens=total_tokens,
        expected_probe_raw_docs=len(raw_docs),
        expected_probe_raw_tokens=raw_tokens,
        expected_table_shas=table_shas,
        expected_v2_v3_banks_sha256=v2_v3_banks_sha256,
    )


def auto_card_memory_gb(explicit: float | None, *, free_vram_gb: float | None = None) -> float:
    """Compute safe GPU allocator cap strictly bounded by FREE VRAM (enforced even when explicit is passed)."""
    if explicit is not None and (isinstance(explicit, bool) or not math.isfinite(explicit) or explicit <= 0.0):
        raise ValueError(f"Invalid --card-memory-gb: {explicit!r}")
    if free_vram_gb is None and torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info(0)
        free_vram_gb = free_bytes / 1e9
    if free_vram_gb is not None:
        if free_vram_gb < MIN_FREE_VRAM_GB:
            raise RuntimeError(
                f"GPU VRAM preflight FAILED: only {free_vram_gb:.1f} GB free (< {MIN_FREE_VRAM_GB:.1f} GB minimum)"
            )
        if explicit is not None:
            if explicit > free_vram_gb - 2.0:
                raise RuntimeError(
                    f"GPU VRAM preflight FAILED: requested --card-memory-gb={explicit:.1f} GB exceeds "
                    f"safe free VRAM headroom ({free_vram_gb - 2.0:.1f} GB from {free_vram_gb:.1f} GB free)"
                )
            return float(explicit)
        return round(max(1.0, free_vram_gb - 4.0), 1)
    return float(explicit) if explicit is not None else 13.0


def estimate_stage_disk_requirements(
    *,
    stages: list[str],
    model_dir: Path,
    work_root: Path,
    export_dir: Path | None,
    allow_offline: bool,
    model_repo: str = MODEL_REPO_DEFAULT,
    model_revision: str = "main",
    min_work_floor_gb: float = 0.0,
) -> list[tuple[Path, float]]:
    """Compute cumulative live simultaneous disk requirements across all stages the run may write."""
    del model_repo, model_revision
    reqs: list[tuple[Path, float]] = []
    # Online mode may always re-download the 19.5 GB checkpoint if live HF digest check mismatches: reserve 22 GB!
    if not allow_offline:
        reqs.append((model_dir, 22.0))

    work_gb = 0.0
    if "tables" in stages:
        work_gb += 0.2
    if "stats" in stages:
        work_gb += 45.0
    if "dense" in stages:
        work_gb += 1.5
    if "banks" in stages:
        work_gb += 46.0
    if "sensitivity" in stages:
        work_gb += 1.0
    if "rd" in stages:
        work_gb += 12.0
    if "score" in stages:
        work_gb += 5.0
    if "export" in stages and export_dir is None:
        work_gb += 12.0
    if min_work_floor_gb > 0.0 and work_gb > 0.0:
        work_gb = max(work_gb, min_work_floor_gb)
    if work_gb > 0.0:
        reqs.append((work_root, work_gb))

    if "export" in stages and export_dir is not None:
        reqs.append((export_dir.parent, 12.0))
    return reqs


def check_disk_preflight(paths_with_min_gb: list[tuple[Path, float]]) -> None:
    """Sum simultaneous disk requirements per distinct filesystem (`st_dev`) BEFORE downloads or GPU stages."""
    req_by_dev: dict[int, float] = {}
    probe_by_dev: dict[int, Path] = {}
    for target, need_gb in paths_with_min_gb:
        probe = target
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        dev = probe.stat().st_dev
        req_by_dev[dev] = req_by_dev.get(dev, 0.0) + float(need_gb)
        probe_by_dev.setdefault(dev, probe)
    for dev, req_gb in req_by_dev.items():
        probe = probe_by_dev[dev]
        free_gb = shutil.disk_usage(probe).free / 1e9
        if free_gb < req_gb:
            raise RuntimeError(
                f"Disk preflight FAILED at {probe}: {free_gb:.1f} GB free < cumulative required {req_gb:.1f} GB "
                f"(pass --skip-disk-check only if resuming with existing cached artifacts)"
            )


def run_refit_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    data_dir = args.data_dir.resolve()
    work_root = args.work_dir.resolve()
    model_dir = args.model_dir.resolve()

    stages = list(ALL_STAGES) if args.stages == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}; valid: {list(ALL_STAGES)}")

    # Validate finite CLI score thresholds upfront before doing any work.
    validate_score_thresholds(args.max_raw_kl, args.min_raw_agree, split_tag="raw")
    validate_score_thresholds(args.max_replies_kl, args.min_replies_agree, split_tag="replies")

    # 0A. Verify 100%-public data receipt BEFORE any GPU spend or model download.
    _, receipt_sha, ids_sha256 = verify_public_data_receipt(
        data_dir, allow_local_receipt_paths=args.allow_local_receipt_paths
    )
    cal_ids = data_dir / "public_long1_cal.ids"
    probe_ids = data_dir / "public_probe.ids"
    held_raw_ids = data_dir / "public_held1_raw.ids"
    held_rep_ids = data_dir / "public_held1_replies.ids"

    # 0B. Validate custom --export-dir and run cumulative disk preflight BEFORE model staging!
    if args.export_dir is not None:
        validate_export_dir_safety(
            args.export_dir.resolve(),
            protected_roots=[data_dir, model_dir, work_root, TRELLIS_ROOT],
            model_repo=args.model_repo,
        )
    if not args.skip_disk_check:
        disk_checks = estimate_stage_disk_requirements(
            stages=stages,
            model_dir=model_dir,
            work_root=work_root,
            export_dir=args.export_dir.resolve() if args.export_dir is not None else None,
            allow_offline=args.allow_offline,
            model_repo=args.model_repo,
            model_revision=args.model_revision,
            min_work_floor_gb=args.min_free_disk_gb,
        )
        if disk_checks:
            check_disk_preflight(disk_checks)

    # 0C. Hold exclusive model_dir lock for the entire run so no concurrent writer can replace weights mid-fit!
    model_lock_path = model_dir.parent / f".{model_dir.name}.model.lock"
    with acquire_file_lock(model_lock_path, shared=False):
        model_meta = resolve_and_stage_model(
            model_dir,
            model_repo=args.model_repo,
            model_revision=args.model_revision,
            allow_offline=args.allow_offline,
        )

        resolved_model_sha = model_meta["resolved_model_sha"]
        checkpoint_sha256 = model_meta["checkpoint_sha256"]

        config = read_text_config(model_dir)
        num_layers, num_experts = assert_inkling2_architecture(config)

        # 0D. Derive deterministic run_id isolating all run state.
        run_id = compute_run_id(
            model_repo=args.model_repo,
            resolved_model_sha=resolved_model_sha,
            checkpoint_sha256=checkpoint_sha256,
            receipt_sha256=receipt_sha,
            ids_sha256=ids_sha256,
            target_expert_gb=args.target_expert_gb,
            bw_weight=args.bw_weight,
        )
        run_root = work_root / "runs" / run_id
        cut_cache = run_root / "cut-cache"
        cut_results = run_root / "cut-results"
        work_dir = run_root / "work"
        default_export_dir = run_root / "export" / f"fit-{EXPERT_TAG}-b5c"
        export_dir = args.export_dir.resolve() if args.export_dir else default_export_dir

        with acquire_run_lock(run_root):
            return _run_locked_refit_stages(
                args=args,
                stages=stages,
                data_dir=data_dir,
                model_dir=model_dir,
                run_root=run_root,
                cut_cache=cut_cache,
                cut_results=cut_results,
                work_dir=work_dir,
                export_dir=export_dir,
                cal_ids=cal_ids,
                probe_ids=probe_ids,
                held_raw_ids=held_raw_ids,
                held_rep_ids=held_rep_ids,
                receipt_sha=receipt_sha,
                ids_sha256=ids_sha256,
                model_meta=model_meta,
                resolved_model_sha=resolved_model_sha,
                checkpoint_sha256=checkpoint_sha256,
                config=config,
                num_layers=num_layers,
                num_experts=num_experts,
                run_id=run_id,
                t_start=t_start,
            )


def _run_locked_refit_stages(
    *,
    args: argparse.Namespace,
    stages: list[str],
    data_dir: Path,
    model_dir: Path,
    run_root: Path,
    cut_cache: Path,
    cut_results: Path,
    work_dir: Path,
    export_dir: Path,
    cal_ids: Path,
    probe_ids: Path,
    held_raw_ids: Path,
    held_rep_ids: Path,
    receipt_sha: str,
    ids_sha256: dict[str, str],
    model_meta: dict[str, Any],
    resolved_model_sha: str,
    checkpoint_sha256: str,
    config: TextConfig,
    num_layers: int,
    num_experts: int,
    run_id: str,
    t_start: float,
) -> dict[str, Any]:
    for d in (cut_cache, cut_results, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Recover any interrupted stats replacement (inside run_root only!) and reclaim runner-owned stats staging dirs.
    stats_root = cut_cache / "statistics"
    stats_dir = stats_root / STATS_NAME
    _recover_interrupted_dir(stats_dir, marker_file="STATS_RECEIPT.json")
    _reclaim_owned_staging_dirs(stats_root, f"{STATS_NAME}.staging-")

    card_mem_gb = auto_card_memory_gb(args.card_memory_gb)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{TRELLIS_ROOT}:{existing_pp}" if existing_pp else str(TRELLIS_ROOT)
    env["INKLING_WEIGHTS_DIRECTORY_HERE"] = str(model_dir)
    env["INKLING_CUT_CACHE"] = str(cut_cache)
    env["INKLING_CUT_RESULTS"] = str(cut_results)
    env["INKLING_CARD_MEMORY_GB"] = str(card_mem_gb)
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    print(
        f"=== Standalone Public v945-bw-b5c Refit | run_id={run_id} | "
        f"model={args.model_repo}@{resolved_model_sha[:12]} | card_mem={card_mem_gb} GB ===",
        flush=True,
    )
    atomic_write_json(
        work_dir / "RUN_PROVENANCE.json",
        {
            "schema": RECIPE_SCHEMA,
            "run_id": run_id,
            "model": model_meta,
            "receipt_sha256": receipt_sha,
            "ids_sha256": ids_sha256,
            "stages_requested": stages,
        },
    )

    # Stage 1: Autonomous Trellis codebooks via `cut.fit_trellis` (fail-closed rebuild on mismatch!).
    table_info: dict[int, dict[str, str]] = {}
    need_tables = any(s in stages for s in ("tables", "banks", "sensitivity", "rd", "score", "export"))
    if "tables" in stages:
        try:
            table_info = verify_all_trellis_tables(
                cut_cache,
                expected_model_sha=resolved_model_sha,
                expected_ckpt_sha=checkpoint_sha256,
            )
            print(f"[Stage 1] Verified existing autonomous trellis tables in {cut_cache}", flush=True)
        except Exception:
            built_tables: dict[str, dict[str, str]] = {}
            mf_path = cut_cache / "TABLES_MANIFEST.json"
            if mf_path.exists():
                mf_path.unlink()
            for b in TRELLIS_BITS:
                tp = cut_cache / f"trellis-table-{b}bit.safetensors"
                if tp.exists():
                    tp.unlink()
                _run_subprocess([sys.executable, "-m", "cut.fit_trellis", str(b)], env)
                f_sha, t_sha = verify_trellis_table(tp, b)
                built_tables[str(b)] = {"file_sha256": f_sha, "table_sha256": t_sha}
            atomic_write_json(
                mf_path,
                {
                    "resolved_model_sha": resolved_model_sha,
                    "checkpoint_sha256": checkpoint_sha256,
                    "tables": built_tables,
                },
            )
            table_info = verify_all_trellis_tables(
                cut_cache,
                expected_model_sha=resolved_model_sha,
                expected_ckpt_sha=checkpoint_sha256,
            )
    elif need_tables:
        table_info = verify_all_trellis_tables(
            cut_cache,
            expected_model_sha=resolved_model_sha,
            expected_ckpt_sha=checkpoint_sha256,
        )
    table_shas = {b: table_info[b]["table_sha256"] for b in table_info}

    # Stage 2: Full-gather `cut.statistics` (auto `--resident` on >=68 GB VRAM cards) + live 50-file SHA verification.
    need_stats = any(s in stages for s in ("stats", "dense", "banks", "sensitivity", "rd", "score", "export"))
    stats_receipt_sha: str | None = None
    if need_stats:
        cal_docs = read_ids_documents(cal_ids)
        cal_tokens = sum(len(d) for d in cal_docs)
        if "stats" in stages:
            try:
                _, stats_receipt_sha = verify_stats_dir(
                    stats_dir,
                    num_layers=num_layers,
                    expected_run_id=run_id,
                    expected_tokens=cal_tokens,
                    expected_docs=len(cal_docs),
                    expected_ids_sha256=ids_sha256["public_long1_cal.ids"],
                )
                print(f"[Stage 2] Verified existing full statistics ({cal_tokens:,} tok, {len(cal_docs)} docs)", flush=True)
            except Exception:
                staging_name = f"{STATS_NAME}.staging-{os.getpid()}"
                staging_dir = stats_root / staging_name
                if staging_dir.exists():
                    shutil.rmtree(staging_dir)
                stats_cmd = [
                    sys.executable,
                    "-m",
                    "cut.statistics",
                    staging_name,
                    "--ids-file",
                    str(cal_ids),
                    "--whole",
                    "--streaming",
                    "--positions-at-once",
                    str(args.positions_at_once),
                    "--super-batch-tokens",
                    str(args.super_batch_tokens),
                ]
                if should_use_resident_stats(card_mem_gb, no_resident_stats=getattr(args, "no_resident_stats", False)):
                    stats_cmd.append("--resident")
                _run_subprocess(stats_cmd, env)
                atomic_write_text(staging_dir / STAGING_OWNER_FILE, f"run_id={run_id}\npid={os.getpid()}\n")
                write_stats_receipt(
                    staging_dir,
                    num_layers=num_layers,
                    run_id=run_id,
                    ids_sha256=ids_sha256["public_long1_cal.ids"],
                    documents=len(cal_docs),
                    tokens=cal_tokens,
                )
                _, stats_receipt_sha = verify_stats_dir(
                    staging_dir,
                    num_layers=num_layers,
                    expected_run_id=run_id,
                    expected_tokens=cal_tokens,
                    expected_docs=len(cal_docs),
                    expected_ids_sha256=ids_sha256["public_long1_cal.ids"],
                )
                _replace_dir_recoverably(staging_dir, stats_dir)
        else:
            _, stats_receipt_sha = verify_stats_dir(
                stats_dir,
                num_layers=num_layers,
                expected_run_id=run_id,
                expected_tokens=cal_tokens,
                expected_docs=len(cal_docs),
                expected_ids_sha256=ids_sha256["public_long1_cal.ids"],
            )

    # Stage 3: Dense b5c (`attention` + `output`, block5 --group 32 --clip) + exact 290-key & shape gate.
    dense_path = cut_cache / f"dense.fit-{DENSE_TAG}.safetensors"
    dense_receipt_path = work_dir / "DENSE_RECEIPT.json"
    score_gate_path = work_dir / "SCORE_GATE_RECEIPT.json"
    if "dense" in stages:
        assert stats_receipt_sha is not None
        try:
            verify_dense_receipt(
                dense_path,
                dense_receipt_path,
                config=config,
                expected_run_id=run_id,
                expected_stats_receipt_sha256=stats_receipt_sha,
            )
            print(f"[Stage 3] Verified existing dense b5c ({dense_path.name}, exact 290 tensors)", flush=True)
        except Exception:
            if score_gate_path.exists():
                score_gate_path.unlink()
            if dense_path.exists():
                dense_path.unlink()
            _run_subprocess(
                [
                    sys.executable,
                    "-m",
                    "cut.fit_dense",
                    DENSE_TAG,
                    "--statistics",
                    STATS_NAME,
                    "--part",
                    "attention",
                    "--layers",
                    "*",
                    "--grid",
                    "block5",
                    "--group",
                    "32",
                    "--clip",
                ],
                env,
            )
            _run_subprocess(
                [
                    sys.executable,
                    "-m",
                    "cut.fit_dense",
                    DENSE_TAG,
                    "--statistics",
                    STATS_NAME,
                    "--part",
                    "output",
                    "--grid",
                    "block5",
                    "--group",
                    "32",
                    "--clip",
                ],
                env,
            )
            dense_sha = verify_dense_b5c(dense_path, config=config)
            atomic_write_json(
                dense_receipt_path,
                {
                    "run_id": run_id,
                    "stats_receipt_sha256": stats_receipt_sha,
                    "dense_file": dense_path.name,
                    "sha256": dense_sha,
                    "matrices": num_layers * len(ATTENTION_MATRICES) + 1,
                },
            )

    # Stage 4: Uniform Trellis banks `v2..v5` (`gate-up` & `down`) bound to current `stats_receipt_sha`!
    if "banks" in stages:
        assert stats_receipt_sha is not None
        for b in TRELLIS_BITS:
            for part in EXPERT_PARTS:
                try:
                    verify_uniform_bank_with_receipt(
                        cut_cache,
                        work_dir,
                        bits=b,
                        part=part,
                        num_layers=num_layers,
                        num_experts=num_experts,
                        expected_run_id=run_id,
                        expected_stats_receipt_sha256=stats_receipt_sha,
                        expected_table_sha256=table_shas[b],
                    )
                    print(
                        f"[Stage 4] Verified existing bank v{b} {part} ({num_layers} layers x {num_experts} experts)",
                        flush=True,
                    )
                except Exception:
                    br = bank_receipt_path(work_dir, bits=b, part=part)
                    if br.exists():
                        br.unlink()
                    for stale in cut_cache.glob(f"layer*.{part}.fit-v{b}*.safetensors"):
                        stale.unlink()
                    _run_subprocess(
                        [
                            sys.executable,
                            "-m",
                            "cut.fit",
                            f"v{b}",
                            "--statistics",
                            STATS_NAME,
                            "--layers",
                            f"0-{num_layers - 1}",
                            "--part",
                            part,
                            "--bits",
                            str(b),
                            "--block",
                            str(FIT_BLOCK_COLUMNS),
                            "--look-ahead",
                            str(FIT_LOOK_AHEAD),
                            "--scale-multipliers",
                            SCALE_MULTS,
                        ],
                        env,
                    )
                    bfiles = verify_uniform_bank(
                        cut_cache,
                        bits=b,
                        part=part,
                        num_layers=num_layers,
                        num_experts=num_experts,
                        expected_table_sha256=table_shas[b],
                    )
                    write_uniform_bank_receipt(
                        work_dir,
                        bits=b,
                        part=part,
                        run_id=run_id,
                        stats_receipt_sha256=stats_receipt_sha,
                        table_sha256=table_shas[b],
                        bank_files=bfiles,
                    )

    def verified_bank_digest(bits_subset: tuple[int, ...]) -> str:
        assert stats_receipt_sha is not None
        files: list[Path] = []
        for b in bits_subset:
            for part in EXPERT_PARTS:
                files.extend(
                    verify_uniform_bank_with_receipt(
                        cut_cache,
                        work_dir,
                        bits=b,
                        part=part,
                        num_layers=num_layers,
                        num_experts=num_experts,
                        expected_run_id=run_id,
                        expected_stats_receipt_sha256=stats_receipt_sha,
                        expected_table_sha256=table_shas[b],
                    )
                )
        d, _ = digest_file_map(files)
        return d

    # Stage 5: Real-stack 48-part leave-one-part-down `v3 -> v2` sensitivity on PURE RAW (`is_chat: false`) docs of `public_probe.ids`.
    probe_jsonl = data_dir / PROBE_METADATA_FILE
    sens_json = work_dir / "public_sens_leave1down.json"
    if "sensitivity" in stages:
        probe_docs = read_ids_documents(probe_ids)
        probe_tokens = sum(len(d) for d in probe_docs)
        raw_probe_indices = select_pure_raw_probe_indices(probe_docs, probe_jsonl)
        probe_raw_docs = len(raw_probe_indices)
        probe_raw_tokens = sum(len(probe_docs[i]) for i in raw_probe_indices)
        v2_v3_digest = verified_bank_digest((2, 3))
        try:
            verify_sensitivity_json(
                sens_json,
                num_layers=num_layers,
                expected_run_id=run_id,
                expected_probe_sha256=ids_sha256["public_probe.ids"],
                expected_probe_jsonl_sha256=ids_sha256[PROBE_METADATA_FILE],
                expected_probe_docs=len(probe_docs),
                expected_probe_tokens=probe_tokens,
                expected_probe_raw_docs=probe_raw_docs,
                expected_probe_raw_tokens=probe_raw_tokens,
                expected_table_shas=table_shas,
                expected_v2_v3_banks_sha256=v2_v3_digest,
            )
            print(f"[Stage 5] Verified existing pure-raw 48-part leave-one-down sensitivity: {sens_json}", flush=True)
        except Exception:
            run_leave_one_part_down_sensitivity(
                model_dir=model_dir,
                cut_cache=cut_cache,
                cut_results=cut_results,
                probe_ids=probe_ids,
                probe_sha256=ids_sha256["public_probe.ids"],
                probe_jsonl=probe_jsonl,
                probe_jsonl_sha256=ids_sha256[PROBE_METADATA_FILE],
                sens_json_path=sens_json,
                run_id=run_id,
                table_shas=table_shas,
                v2_v3_banks_sha256=v2_v3_digest,
                positions_at_once=args.positions_at_once,
                env=env,
            )

    # Stage 6: `cut.exact_rd measure` (bound to 50-file stats receipt + all 4 receipt-verified banks!) + assemble.
    costs_st = work_dir / "public_rd_costs.safetensors"
    costs_receipt = work_dir / "RD_COSTS_RECEIPT.json"
    bits_json = work_dir / "bits_public_v945_bw_kkt.json"
    if "rd" in stages:
        if score_gate_path.exists():
            score_gate_path.unlink()
        assert stats_receipt_sha is not None
        probe_docs = read_ids_documents(probe_ids)
        raw_probe_indices = select_pure_raw_probe_indices(probe_docs, probe_jsonl)
        v2_v3_digest = verified_bank_digest((2, 3))
        all_banks_digest = verified_bank_digest(TRELLIS_BITS)
        verify_sensitivity_json(
            sens_json,
            num_layers=num_layers,
            expected_run_id=run_id,
            expected_probe_sha256=ids_sha256["public_probe.ids"],
            expected_probe_jsonl_sha256=ids_sha256[PROBE_METADATA_FILE],
            expected_probe_docs=len(probe_docs),
            expected_probe_tokens=sum(len(d) for d in probe_docs),
            expected_probe_raw_docs=len(raw_probe_indices),
            expected_probe_raw_tokens=sum(len(probe_docs[i]) for i in raw_probe_indices),
            expected_table_shas=table_shas,
            expected_v2_v3_banks_sha256=v2_v3_digest,
        )

        need_costs = True
        if costs_st.is_file() and costs_receipt.is_file():
            try:
                cr = json.loads(costs_receipt.read_text(encoding="utf-8"))
                c = load_file(costs_st)["costs"]
                if (
                    cr.get("run_id") == run_id
                    and cr.get("stats_receipt_sha256") == stats_receipt_sha
                    and cr.get("uniform_banks_sha256") == all_banks_digest
                    and cr.get("costs_sha256") == sha256_file(costs_st)
                    and tuple(c.shape) == (num_layers, 2, num_experts, 4)
                    and bool(torch.isfinite(c).all().item())
                ):
                    need_costs = False
            except Exception:
                need_costs = True
        if need_costs:
            _run_subprocess(
                [
                    sys.executable,
                    "-m",
                    "cut.exact_rd",
                    "measure",
                    "--statistics",
                    STATS_NAME,
                    "--prefix",
                    "v",
                    "--out",
                    str(costs_st),
                ],
                env,
            )
            c = load_file(costs_st)["costs"]
            if tuple(c.shape) != (num_layers, 2, num_experts, 4) or not bool(torch.isfinite(c).all().item()):
                raise RuntimeError(f"Invalid RD costs tensor in {costs_st}: shape={tuple(c.shape)}")
            atomic_write_json(
                costs_receipt,
                {
                    "run_id": run_id,
                    "stats_receipt_sha256": stats_receipt_sha,
                    "uniform_banks_sha256": all_banks_digest,
                    "costs_sha256": sha256_file(costs_st),
                },
            )

        for stale in cut_cache.glob(f"layer*.fit-{EXPERT_TAG}*.safetensors"):
            stale.unlink()
        _run_subprocess(
            [
                sys.executable,
                "-m",
                "cut.exact_rd",
                "assemble",
                "--costs",
                str(costs_st),
                "--sensitivity",
                str(sens_json),
                "--prefix",
                "v",
                "--target-expert-gb",
                str(args.target_expert_gb),
                "--least",
                "2",
                "--most",
                "5",
                "--min-dkl",
                "1e-4",
                "--use-raw-only",
                "--bw-weight",
                str(args.bw_weight),
                "--boost",
                TRELLIS_BOOST,
                "--out-json",
                str(bits_json),
                "--name",
                EXPERT_TAG,
            ],
            env,
        )
        verify_assembled_experts(
            cut_cache,
            tag=EXPERT_TAG,
            bits_json_path=bits_json,
            num_layers=num_layers,
            num_experts=num_experts,
            expected_table_shas=table_shas,
        )

    # Stage 7: Dual-split `cut.score` verification (`raw` AND `replies`) + dense receipt + stale invalidation.
    score_verdicts: dict[str, Any] = {}
    if "score" in stages:
        if score_gate_path.exists():
            score_gate_path.unlink()
        assert stats_receipt_sha is not None

        expert_files = verify_assembled_experts(
            cut_cache,
            tag=EXPERT_TAG,
            bits_json_path=bits_json,
            num_layers=num_layers,
            num_experts=num_experts,
            expected_table_shas=table_shas,
        )
        verify_dense_receipt(
            dense_path,
            dense_receipt_path,
            config=config,
            expected_run_id=run_id,
            expected_stats_receipt_sha256=stats_receipt_sha,
        )
        table_files = [cut_cache / f"trellis-table-{b}bit.safetensors" for b in TRELLIS_BITS]
        quant_digest, _ = compute_quant_artifacts_digest(expert_files, dense_path, table_files)

        split_specs = (
            ("raw", held_raw_ids, ids_sha256["public_held1_raw.ids"], args.max_raw_kl, args.min_raw_agree),
            ("replies", held_rep_ids, ids_sha256["public_held1_replies.ids"], args.max_replies_kl, args.min_replies_agree),
        )
        for split_tag, ids_path, ids_sha, max_kl, min_agree in split_specs:
            split_docs = read_ids_documents(ids_path)
            expected_positions = sum(len(d) - 1 for d in split_docs)
            expected_asst_positions: int | None = None
            if split_tag == "replies":
                expected_asst_positions = sum(sum(assistant_target_mask(d)) for d in split_docs)
                if expected_asst_positions <= 0:
                    raise ValueError(
                        f"{ids_path}: replies split contains 0 assistant-turn tokens (<|message_model|>)"
                    )
            teacher_name = f"ref-public-held-{split_tag}"
            teacher_final = cut_results / f"{teacher_name}.final.safetensors"
            if not verify_teacher_final(teacher_final, expected_ids_sha256=ids_sha, expected_docs=len(split_docs)):
                _run_subprocess(
                    [
                        sys.executable,
                        "-m",
                        "cut.score",
                        teacher_name,
                        "--ids",
                        str(ids_path),
                        "--save-final",
                        "--fast-bf16",
                        "--resident",
                        "--positions-at-once",
                        str(args.positions_at_once),
                    ],
                    env,
                )
            if not verify_teacher_final(teacher_final, expected_ids_sha256=ids_sha, expected_docs=len(split_docs)):
                raise RuntimeError(f"Teacher final failed verification for {split_tag}: {teacher_final}")

            cut_name = f"{EXPERT_TAG}-b5c-{split_tag}"
            rep_path = cut_results / f"{cut_name}.json"
            if rep_path.exists():
                rep_path.unlink()
            _run_subprocess(
                [
                    sys.executable,
                    "-m",
                    "cut.score",
                    cut_name,
                    "--ids",
                    str(ids_path),
                    "--teacher",
                    teacher_name,
                    "--fast-bf16",
                    "--resident",
                    "--positions-at-once",
                    str(args.positions_at_once),
                    "--cut",
                    f"0-{num_layers - 1}:attention:fit={DENSE_TAG}",
                    "--cut",
                    f"*:output:fit={DENSE_TAG}",
                    "--cut",
                    f"0-{num_layers - 1}:gate-up:fit={EXPERT_TAG}",
                    "--cut",
                    f"0-{num_layers - 1}:down:fit={EXPERT_TAG}",
                ],
                env,
            )
            if not rep_path.is_file():
                raise FileNotFoundError(f"cut.score did not write report JSON: {rep_path}")
            report = json.loads(rep_path.read_text(encoding="utf-8"))
            verdict = verify_score_report(
                report,
                split_tag=split_tag,
                expected_positions=expected_positions,
                max_kl=max_kl,
                min_agree=min_agree,
                expected_assistant_positions=expected_asst_positions,
            )
            verdict["ids_sha256"] = ids_sha
            verdict["report_file"] = rep_path.name
            verdict["report_sha256"] = sha256_file(rep_path)
            score_verdicts[split_tag] = verdict
            extra_full = (
                f" [full: KL={verdict['full_kl']:.6f}, agree={100.0 * verdict['full_agree']:.2f}%, pos={verdict['full_positions']:,}]"
                if verdict["metric_scope"] == "assistant"
                else ""
            )
            print(
                f"[Stage 7] PASS {split_tag} ({verdict['metric_scope']}): KL={verdict['kl']:.6f} (<= {max_kl}), "
                f"agree={100.0 * verdict['agree']:.2f}% (>= {100.0 * min_agree:.2f}%), "
                f"positions={verdict['positions']:,}{extra_full}",
                flush=True,
            )

        atomic_write_json(
            score_gate_path,
            {
                "schema": SCORE_GATE_SCHEMA,
                "run_id": run_id,
                "resolved_model_sha": resolved_model_sha,
                "quant_artifacts_sha256": quant_digest,
                "splits": score_verdicts,
                "all_passed": all(v["passed"] for v in score_verdicts.values())
                and set(score_verdicts) == {"raw", "replies"},
            },
        )

    # Stage 8: Destination-locked, ownership-verified export with staged-digest equality & zero local paths.
    export_summary: dict[str, Any] = {}
    if "export" in stages and not args.skip_export:
        assert stats_receipt_sha is not None
        expert_files = verify_assembled_experts(
            cut_cache,
            tag=EXPERT_TAG,
            bits_json_path=bits_json,
            num_layers=num_layers,
            num_experts=num_experts,
            expected_table_shas=table_shas,
        )
        verify_dense_receipt(
            dense_path,
            dense_receipt_path,
            config=config,
            expected_run_id=run_id,
            expected_stats_receipt_sha256=stats_receipt_sha,
        )
        table_files = [cut_cache / f"trellis-table-{b}bit.safetensors" for b in TRELLIS_BITS]
        quant_digest, _ = compute_quant_artifacts_digest(expert_files, dense_path, table_files)

        raw_docs = read_ids_documents(held_raw_ids)
        rep_docs = read_ids_documents(held_rep_ids)
        rep_asst_positions = sum(sum(assistant_target_mask(d)) for d in rep_docs)
        if rep_asst_positions <= 0:
            raise ValueError(
                f"{held_rep_ids}: replies split contains 0 assistant-turn tokens (<|message_model|>)"
            )
        verified_splits = verify_score_gate_receipt_for_export(
            score_gate_path=score_gate_path,
            cut_results=cut_results,
            run_id=run_id,
            resolved_model_sha=resolved_model_sha,
            quant_digest=quant_digest,
            ids_sha256=ids_sha256,
            expected_positions_by_split={
                "raw": sum(len(d) - 1 for d in raw_docs),
                "replies": sum(len(d) - 1 for d in rep_docs),
            },
            expected_assistant_positions_by_split={
                "raw": None,
                "replies": rep_asst_positions,
            },
            thresholds_by_split={
                "raw": (args.max_raw_kl, args.min_raw_agree),
                "replies": (args.max_replies_kl, args.min_replies_agree),
            },
        )

        export_lock_path = export_dir.parent / f".{export_dir.name}.export.lock"
        own_check = lambda p: _is_owned_export_dir(p, expected_bundle_name=export_dir.name, model_repo=args.model_repo)
        with acquire_file_lock(export_lock_path, shared=False):
            _recover_interrupted_dir(export_dir, marker_file="REFIT_SUMMARY.json", ownership_check=own_check)
            if export_dir.exists() and list(export_dir.iterdir()) and not own_check(export_dir):
                raise RuntimeError(f"Refusing to overwrite non-empty unowned export directory: {export_dir}")

            staging_export = export_dir.with_name(f".{export_dir.name}.staging-{os.getpid()}-{time.time_ns()}")
            if staging_export.exists():
                raise RuntimeError(f"Staging path unexpectedly already exists: {staging_export}")
            staging_export.mkdir(parents=True, exist_ok=False)
            atomic_write_text(staging_export / STAGING_OWNER_FILE, f"run_id={run_id}\npid={os.getpid()}\n")

            try:
                copied_safetensors: list[Path] = []
                for src in [*expert_files, dense_path, *table_files]:
                    dst = staging_export / src.name
                    shutil.copy2(src, dst)
                    copied_safetensors.append(dst)

                aux_files = [
                    bits_json,
                    sens_json,
                    data_dir / "DATASET_PROVENANCE_RECEIPT.json",
                    score_gate_path,
                    dense_receipt_path,
                    work_dir / "RUN_PROVENANCE.json",
                    cut_results / f"{EXPERT_TAG}-b5c-raw.json",
                    cut_results / f"{EXPERT_TAG}-b5c-replies.json",
                ]
                copied_aux: list[Path] = []
                for src in aux_files:
                    if not src.is_file():
                        raise FileNotFoundError(f"Required provenance/report artifact missing before export: {src}")
                    dst = staging_export / src.name
                    shutil.copy2(src, dst)
                    copied_aux.append(dst)

                # Unconditionally verify staged dataset receipt equals intake SHA-256 AND has ZERO local paths!
                staged_receipt_path = staging_export / "DATASET_PROVENANCE_RECEIPT.json"
                if sha256_file(staged_receipt_path) != receipt_sha:
                    raise RuntimeError(
                        f"Staged DATASET_PROVENANCE_RECEIPT.json SHA-256 changed during run "
                        f"({sha256_file(staged_receipt_path)} != {receipt_sha})"
                    )
                staged_receipt_obj = json.loads(staged_receipt_path.read_text(encoding="utf-8"))
                staged_hits = _find_local_paths_in_json(staged_receipt_obj)
                if staged_hits:
                    raise RuntimeError(
                        f"Refusing to publish staged DATASET_PROVENANCE_RECEIPT.json containing local paths: "
                        f"{staged_hits[:3]}"
                    )

                staged_experts = verify_assembled_experts(
                    staging_export,
                    tag=EXPERT_TAG,
                    bits_json_path=staging_export / bits_json.name,
                    num_layers=num_layers,
                    num_experts=num_experts,
                    expected_table_shas=table_shas,
                )
                verify_dense_b5c(staging_export / dense_path.name, config=config)
                staged_tables = [staging_export / f"trellis-table-{b}bit.safetensors" for b in TRELLIS_BITS]
                for b, tp in zip(TRELLIS_BITS, staged_tables, strict=True):
                    verify_trellis_table(tp, b)
                staged_quant_digest, _ = compute_quant_artifacts_digest(
                    staged_experts, staging_export / dense_path.name, staged_tables
                )
                if staged_quant_digest != quant_digest:
                    raise RuntimeError(
                        f"Staged export quant digest mismatch vs scored quant: {staged_quant_digest} != {quant_digest}"
                    )

                export_summary = {
                    "schema": RECIPE_SCHEMA,
                    "bundle_name": export_dir.name,
                    "run_id": run_id,
                    "model_repo": args.model_repo,
                    "resolved_model_sha": resolved_model_sha,
                    "expert_files": len(staged_experts),
                    "expert_matrices": num_layers * len(EXPERT_PARTS) * num_experts,
                    "dense_file": dense_path.name,
                    "dense_matrices": num_layers * len(ATTENTION_MATRICES) + 1,
                    "total_safetensors_gb": round(sum(p.stat().st_size for p in copied_safetensors) / 1e9, 4),
                    "quant_artifacts_sha256": staged_quant_digest,
                    "scores": verified_splits,
                    "wall_seconds": round(time.time() - t_start, 1),
                }
                summary_path = staging_export / "REFIT_SUMMARY.json"
                atomic_write_json(summary_path, export_summary)

                sha_entries: list[str] = []
                for fp in sorted([*copied_safetensors, *copied_aux, summary_path], key=lambda p: p.name):
                    sha_entries.append(f"{sha256_file(fp)}  {fp.name}")
                atomic_write_text(staging_export / "SHA256SUMS", "\n".join(sha_entries) + "\n")

                for line in (staging_export / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
                    digest, fname = line.split("  ", 1)
                    if sha256_file(staging_export / fname) != digest:
                        raise RuntimeError(f"Post-write SHA256SUMS check failed for {fname}")

                _replace_dir_recoverably(staging_export, export_dir, existing_ownership_check=own_check)
            except Exception:
                if staging_export.exists() and (staging_export / STAGING_OWNER_FILE).is_file():
                    shutil.rmtree(staging_export, ignore_errors=True)
                raise
            print(f"[Stage 8] Exported verified public v945-bw-b5c bundle -> {export_dir}", flush=True)

    return {
        "run_id": run_id,
        "resolved_model_sha": resolved_model_sha,
        "stages": stages,
        "wall_seconds": round(time.time() - t_start, 1),
        "scores": score_verdicts,
        "export": export_summary,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Standalone, zero-Modal 100%-public Inkling-2-Mini v945-bw-b5c Trellis + Dense b5c refit runner."
    )
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory with verified public *.ids + DATASET_PROVENANCE_RECEIPT.json")
    ap.add_argument("--work-dir", type=Path, required=True, help="Working directory for run-isolated caches, stats, and results")
    ap.add_argument("--model-dir", type=Path, required=True, help="Directory to download/load public Inkling-2-Mini checkpoint")
    ap.add_argument("--export-dir", type=Path, default=None, help="Final verified Box-12 export directory (must not overlap data/model/work dirs)")
    ap.add_argument("--model-repo", default=MODEL_REPO_DEFAULT)
    ap.add_argument("--model-revision", default="main", help="HF branch/tag/SHA (resolved to a 40-char commit SHA before run_id hashing; pin explicitly for split runs)")
    ap.add_argument("--stages", default="all", help=f"Comma-separated subset of {','.join(ALL_STAGES)} or 'all'")
    ap.add_argument("--positions-at-once", type=int, default=16384)
    ap.add_argument("--super-batch-tokens", type=int, default=500000, help="Host-RAM super-batch token budget for cut.statistics (default 500k; raise to 2M on >=160GB RAM hosts)")
    ap.add_argument("--no-resident-stats", action="store_true", help="Disable auto --resident in Stage 2 cut.statistics even on >=68 GB VRAM GPUs")
    ap.add_argument("--card-memory-gb", type=float, default=None, help="Explicit GPU VRAM cap in GB (default: free VRAM - 4 GB headroom)")
    ap.add_argument("--target-expert-gb", type=float, default=8.610)
    ap.add_argument("--bw-weight", type=float, default=1.0)
    ap.add_argument("--max-raw-kl", type=float, default=0.025)
    ap.add_argument("--min-raw-agree", type=float, default=0.94)
    ap.add_argument("--max-replies-kl", type=float, default=0.060, help="Max assistant-turn KL on public_held1_replies.ids")
    ap.add_argument("--min-replies-agree", type=float, default=0.92, help="Min assistant-turn top-1 agreement on public_held1_replies.ids")
    ap.add_argument("--min-free-disk-gb", type=float, default=0.0, help="Optional extra work-dir disk floor in GB (default: exact cumulative stage sum)")
    ap.add_argument("--skip-disk-check", action="store_true")
    ap.add_argument("--allow-local-receipt-paths", action="store_true", help="Dev-only: allow absolute local paths inside DATASET_PROVENANCE_RECEIPT.json")
    ap.add_argument("--allow-offline", action="store_true", help="Verify existing pinned hf_snapshot_manifest.v2 without network access (fail closed on mismatch)")
    ap.add_argument("--skip-export", action="store_true", help="Run stages without writing final export bundle")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    result = run_refit_pipeline(args)
    print("\n=== STANDALONE PUBLIC v945-bw-b5c REFIT SUMMARY ===", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

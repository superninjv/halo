#!/usr/bin/env python3
"""Build Darkbloom-only NVFP4 uncapped recovery queues from existing audited Wave 1/2 queues.

Given an audited input prompt queue and its prior OpenRouter output JSONL(s), writes a recovery
prompt queue containing ONLY rows whose `id` is NOT already accepted by `pack_openrouter_traces.py`'s
exact NVFP4 + `finish_reason == "stop"` acceptance predicate for the target `--seq-len` band.

Strict invariants:
  - Single-read `O_NOFOLLOW` regular-file ingestion via trusted parent `dir_fd` (zero TOCTOU).
  - Strict JSON parsing (`parse_constant` rejects `NaN`/`Infinity`); requires non-empty string `id`
    and rejects duplicate IDs across prior files and within the input queue before filtering.
  - Exact packer parity: reuses `_load_verified_v3_and_tokenizer`, `ALLOWED_NATIVE_MODELS`,
    `ALLOWED_NVFP4_PROVIDERS`, `finish_reason == "stop"`, `refusal_flagged is False`,
    `strip_system_in_pack in (None, False)`, `kind != "defensive_bcd"`, `_validate_id_list`,
    `CONTENT_TEXT_TOKEN_ID`, `_is_defective_trace`, `64 <= len(full_ids) <= seq_len - 1`,
    and `ExactDecontaminator`.
  - Pinned symlink-free output directory descriptor (`_open_dir_nofollow`): temp creation (`O_CREAT|O_EXCL|O_NOFOLLOW`),
    complete-write loop + `fsync`, atomic `os.replace(..., src_dir_fd, dst_dir_fd)`, dir `fsync`, and cleanup
    all run strictly relative to `out_dfd`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

POSTTRAIN_DIR = Path(__file__).resolve().parent
TRELLIS_DIR = POSTTRAIN_DIR / "trellis"
for _p in (str(POSTTRAIN_DIR), str(TRELLIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_openrouter_wave2_queues import DEFAULT_HELD_DIR, DEFAULT_MODEL_DIR, _assert_no_symlinks  # noqa: E402
from build_public_heal_data import ALLOWED_NATIVE_MODELS  # noqa: E402
from heal.pack_shards import CONTENT_TEXT_TOKEN_ID, _is_defective_trace  # noqa: E402
from pack_openrouter_traces import (  # noqa: E402
    ALLOWED_NVFP4_PROVIDERS,
    _canonical_base_id,
    _load_verified_v3_and_tokenizer,
    _open_dir_nofollow,
    _paths_overlap_either_direction,
    _read_regular_file_bytes,
    _validate_id_list,
)

os.umask(0o077)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {token!r}")


def _loads_strict_object(line: str, ctx: str) -> dict[str, Any]:
    obj = json.loads(line, parse_constant=_reject_json_constant)
    if not isinstance(obj, dict):
        raise RuntimeError(f"Non-object JSON line at {ctx}")
    return obj


def _require_nonempty_str_id(rec: dict[str, Any], ctx: str) -> str:
    rid = rec.get("id")
    if not isinstance(rid, str) or not rid.strip():
        raise RuntimeError(f"Missing or non-string id at {ctx}: {rid!r}")
    return rid.strip()


def _load_packer_accepted_ids(
    prior_paths: list[Path],
    *,
    seq_len: int,
    fast_tok: Any,
    vocab_size: int,
    decontam: Any,
    default_kind: str,
) -> tuple[set[str], dict[str, str]]:
    """Single-read validation + exact `pack_openrouter_traces.py` acceptance check across prior files."""
    seen_prior_ids: set[str] = set()
    accepted_ids: set[str] = set()
    seen_base_ids: set[str] = set()
    seen_doc_hashes: set[str] = set()
    shas: dict[str, str] = {}

    for p in prior_paths:
        raw = _read_regular_file_bytes(p)
        shas[str(p)] = hashlib.sha256(raw).hexdigest()
        for lineno, ln in enumerate(raw.decode("utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            ctx = f"{p}:{lineno}"
            rec = _loads_strict_object(ln, ctx)
            rid = _require_nonempty_str_id(rec, ctx)
            if rid in seen_prior_ids:
                raise RuntimeError(f"Duplicate id {rid!r} across prior outputs at {ctx}")
            seen_prior_ids.add(rid)

            # Exact `pack_openrouter_traces._load_clean_docs` acceptance predicate:
            model_name = str(rec.get("model") or "").strip().lower()
            if model_name not in ALLOWED_NATIVE_MODELS:
                continue
            provider_name = rec.get("openrouter_provider")
            if not isinstance(provider_name, str) or provider_name.strip() not in ALLOWED_NVFP4_PROVIDERS:
                continue
            if rec.get("finish_reason") != "stop":
                continue
            strip_flag = rec.get("strip_system_in_pack")
            if not (strip_flag is None or strip_flag is False):
                continue
            raw_kind = str(rec.get("kind") or default_kind).strip().lower()
            if raw_kind == "defensive_bcd":
                continue
            if rec.get("refusal_flagged") is not False:
                continue
            p_ids = rec.get("prompt_token_ids")
            a_ids = rec.get("token_ids")
            if not _validate_id_list(p_ids, vocab_size) or not _validate_id_list(a_ids, vocab_size):
                continue
            if CONTENT_TEXT_TOKEN_ID not in a_ids:
                continue
            if _is_defective_trace(rec, a_ids, fast_tok=fast_tok) is not None:
                continue
            base_id = _canonical_base_id(rid)
            if base_id in seen_base_ids:
                continue
            full_ids = p_ids + a_ids
            if len(full_ids) < 64 or len(full_ids) > seq_len - 1:
                continue
            doc_hash = hashlib.sha256(np.asarray(full_ids, dtype=np.uint32).tobytes()).hexdigest()
            if doc_hash in seen_doc_hashes:
                continue
            if decontam.is_contaminated(full_ids):
                continue

            seen_base_ids.add(base_id)
            seen_doc_hashes.add(doc_hash)
            accepted_ids.add(rid)
            accepted_ids.add(base_id)

    return accepted_ids, shas


def _atomic_write_bytes_dirfd(out_path: Path, payload: bytes) -> None:
    """Create, write, fsync, replace, and fsync dir strictly relative to an existing pinned symlink-free dir_fd."""
    if out_path.name in ("", ".", "..") or "/" in out_path.name or "\\" in out_path.name:
        raise ValueError(f"Invalid output filename: {out_path}")
    out_dfd = _open_dir_nofollow(out_path.parent)
    tmp_name = f".{out_path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    created = False
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp_name, flags, 0o600, dir_fd=out_dfd)
        created = True
        try:
            view = memoryview(payload)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError(f"Short/zero write while persisting {out_path}")
                written += n
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_name, out_path.name, src_dir_fd=out_dfd, dst_dir_fd=out_dfd)
        created = False
        os.fsync(out_dfd)
    finally:
        if created:
            try:
                os.unlink(tmp_name, dir_fd=out_dfd)
            except OSError:
                pass
        os.close(out_dfd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue-jsonl", type=Path, required=True, help="Audited input prompt queue JSONL")
    ap.add_argument("--prior-out-jsonl", type=Path, nargs="+", required=True, help="Prior OpenRouter output JSONL(s)")
    ap.add_argument("--out-queue-jsonl", type=Path, required=True, help="Output recovery queue JSONL (parent dir must exist)")
    ap.add_argument(
        "--seq-len",
        type=int,
        default=65536,
        choices=(65536,),
        help="Target 64K pack band seq_len (first band in pack_openrouter_traces.py so dedup sets match identically)",
    )
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = ap.parse_args()

    _assert_no_symlinks(args.queue_jsonl)
    _assert_no_symlinks(args.out_queue_jsonl)
    for p in args.prior_out_jsonl:
        _assert_no_symlinks(p)
    for other in [args.queue_jsonl, *args.prior_out_jsonl, args.held_dir, args.model_dir]:
        if _paths_overlap_either_direction(args.out_queue_jsonl, other):
            raise ValueError(f"--out-queue-jsonl ({args.out_queue_jsonl}) overlaps {other}")

    decontam, fast_tok, vocab_size, _verified_v3 = _load_verified_v3_and_tokenizer(args.held_dir, args.model_dir)
    default_kind = "ultra_1m" if args.seq_len > 65536 else "generated"
    clean_ids, prior_shas = _load_packer_accepted_ids(
        list(args.prior_out_jsonl),
        seq_len=args.seq_len,
        fast_tok=fast_tok,
        vocab_size=vocab_size,
        decontam=decontam,
        default_kind=default_kind,
    )

    q_bytes = _read_regular_file_bytes(args.queue_jsonl)
    q_sha = hashlib.sha256(q_bytes).hexdigest()

    seen_ids: set[str] = set()
    kept_lines: list[str] = []
    total_rows = 0
    already_clean = 0
    for lineno, ln in enumerate(q_bytes.decode("utf-8").splitlines(), start=1):
        if not ln.strip():
            continue
        ctx = f"{args.queue_jsonl}:{lineno}"
        row = _loads_strict_object(ln, ctx)
        rid = _require_nonempty_str_id(row, ctx)
        if rid in seen_ids:
            raise RuntimeError(f"Duplicate id {rid!r} in {ctx}")
        seen_ids.add(rid)
        total_rows += 1
        if rid in clean_ids or _canonical_base_id(rid) in clean_ids:
            already_clean += 1
            continue
        kept_lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False))

    if not kept_lines:
        raise RuntimeError(f"Recovery queue would be empty (all {total_rows} rows already accepted by packer)")

    out_bytes = ("\n".join(kept_lines) + "\n").encode("utf-8")
    out_sha = hashlib.sha256(out_bytes).hexdigest()
    _atomic_write_bytes_dirfd(args.out_queue_jsonl, out_bytes)

    receipt: dict[str, Any] = {
        "mode": "build-darkbloom-recovery-queue",
        "seq_len": args.seq_len,
        "queue_jsonl": str(args.queue_jsonl),
        "queue_sha256": q_sha,
        "prior_out_shas": prior_shas,
        "out_queue_jsonl": str(args.out_queue_jsonl),
        "out_queue_sha256": out_sha,
        "total_input_rows": total_rows,
        "skipped_already_packer_accepted": already_clean,
        "recovery_rows": len(kept_lines),
        "allowed_providers": sorted(ALLOWED_NVFP4_PROVIDERS),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

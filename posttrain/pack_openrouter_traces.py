#!/usr/bin/env python3
"""Fail-Closed 100%-Public Packer for OpenRouter Native `Inkling-2-Mini` Traces (`64K` & `1M`).

Packs verified native OpenRouter traces (Wave 1 + Wave 2 — strictly excluding `defensive_bcd` /
`strip_system_in_pack`, which stay separate for Jack's verbatim review) into one immutable,
single-transaction versioned generation containing BOTH:
  - `public_openrouter_64k.pack` (`seq_len=65536`)
  - `public_openrouter_1m.pack`  (`seq_len=1048576`)
  - `OPENROUTER_PACKS_RECEIPT.json`
published atomically under `fcntl.flock` by switching `OPENROUTER_PACKS_ACTIVE_MANIFEST.json`.

Strict invariants:
  - Single-read `O_NOFOLLOW` regular-file ingestion via trusted directory descriptors (`dir_fd`):
    every pinned v3 file (`SHA256SUMS`, `DATASET_PROVENANCE_RECEIPT.json`, held/probe `.ids`),
    tokenizer artifact, and input trace JSONL is read ONCE, hashed in memory, and parsed/indexed
    from those exact verified bytes (zero TOCTOU reopen).
  - Hardcoded `public_long1_v3` SHA-256 verification + `ExactDecontaminator` built directly from the
    verified held/probe `.ids` bytes (asserting exact 84 held/probe docs).
  - Strict per-trace gates:
      * `model` in `ALLOWED_NATIVE_MODELS`
      * `openrouter_provider` in `ALLOWED_NVFP4_PROVIDERS` (`Darkbloom`, `Io Net` — strictly rejecting `fp4` providers like `PrimeIntellect` and `DeepInfra`)
      * `finish_reason == "stop"` (strictly rejecting any row truncated by a `max_tokens` cap `finish_reason == "length"` or error)
      * `rec.get("refusal_flagged") is False` (strict boolean identity)
      * `rec.get("strip_system_in_pack") in (None, False)`
      * normalized `kind != "defensive_bcd"`
      * every token ID in `prompt_token_ids` & `token_ids` satisfies `type(x) is int and 0 <= x < vocab_size`
      * `CONTENT_TEXT_TOKEN_ID` (`200004`) present in `token_ids`
      * `heal.pack_shards._is_defective_trace(rec, a_ids, fast_tok=fast_tok) is None`
      * shared cross-band deduplication (`seen_base_ids` + `seen_doc_hashes` shared across 64K & 1M!)
      * exact stride-1 32-gram decontamination on FULL `prompt_token_ids + token_ids` (pre-pack) AND
        across EVERY final packed row (post-pack, asserting 0 overlaps!).
  - Bidirectional preflight path-collision guard against all inputs, `held_dir`, and `model_dir`.
"""

from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import json
import os
import random
import shutil
import stat
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

POSTTRAIN_DIR = Path(__file__).resolve().parent
TRELLIS_DIR = POSTTRAIN_DIR / "trellis"
for _p in (str(POSTTRAIN_DIR), str(TRELLIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_openrouter_wave2_queues import (  # noqa: E402
    DEFAULT_HELD_DIR,
    DEFAULT_MODEL_DIR,
    EXPECTED_V3_SHAS,
    _assert_no_symlinks,
)
from build_public_heal_data import ALLOWED_NATIVE_MODELS, ExactDecontaminator, _NGRAM  # noqa: E402
from heal.pack_shards import (  # noqa: E402
    CONTENT_TEXT_TOKEN_ID,
    DEFAULT_PAD_TOKEN_ID,
    KIND_TO_CODE,
    _is_defective_trace,
    encode_kind_role,
    pack_documents_ffd,
    write_pack_directory,
)

os.umask(0o077)

# Strictly NVFP4 OpenRouter endpoints only (rejecting PrimeIntellect/DeepInfra fp4).
ALLOWED_NVFP4_PROVIDERS = frozenset({"Darkbloom", "Io Net"})


def _open_dir_nofollow(dir_path: Path) -> int:
    """Walk from `/` component-by-component using `dir_fd` + `O_DIRECTORY | O_NOFOLLOW` (zero ancestor TOCTOU)."""
    abs_p = dir_path if dir_path.is_absolute() else (Path.cwd() / dir_path)
    parts = [p for p in abs_p.parts if p not in ("", "/")]
    if any(p in (".", "..") for p in parts):
        raise ValueError(f"Refusing relative dot component in path: {dir_path}")
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open("/", flags)
    try:
        for comp in parts:
            nxt_fd = os.open(comp, flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _read_regular_file_bytes_dirfd(dir_fd: int, filename: str, ctx_label: str) -> bytes:
    """Open `filename` inside `dir_fd` with `O_NOFOLLOW`, verify `S_ISREG`, and read all bytes once."""
    if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
        raise ValueError(f"Invalid filename {filename!r} for dir_fd read ({ctx_label})")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(filename, flags, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Refusing non-regular file: {ctx_label}/{filename}")
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _read_regular_file_bytes(path: Path) -> bytes:
    """Read a regular file once via symlink-free parent `dir_fd` + `O_NOFOLLOW`."""
    _assert_no_symlinks(path)
    parent = path.parent if path.is_absolute() else (Path.cwd() / path).parent
    dfd = _open_dir_nofollow(parent)
    try:
        return _read_regular_file_bytes_dirfd(dfd, path.name, str(parent))
    finally:
        os.close(dfd)


def _build_decontam_from_verified_bytes(ids_blobs: list[bytes]) -> ExactDecontaminator:
    """Build `ExactDecontaminator` directly from already-verified in-memory `.ids` bytes (zero reopen)."""
    dec = object.__new__(ExactDecontaminator)
    dec.docs = []
    dec.index = collections.defaultdict(list)
    for blob in ids_blobs:
        for ln in blob.decode("utf-8").splitlines():
            parts = ln.split()
            if len(parts) < _NGRAM:
                continue
            arr = np.fromiter((int(x) for x in parts), dtype=np.uint32, count=len(parts))
            doc_id = len(dec.docs)
            dec.docs.append(arr)
            h1, h2 = dec._hashes(arr)
            for pos in range(len(h1)):
                dec.index[(int(h1[pos]), int(h2[pos]))].append((doc_id, pos))
    return dec


def _load_verified_v3_and_tokenizer(held_dir: Path, model_dir: Path) -> tuple[ExactDecontaminator, Tokenizer, int, dict[str, str]]:
    """Single-read, `O_NOFOLLOW` verification of pinned v3 held/probe files & tokenizer artifacts."""
    held_fd = _open_dir_nofollow(held_dir)
    try:
        sums_bytes = _read_regular_file_bytes_dirfd(held_fd, "SHA256SUMS", str(held_dir))
        sums_entries: dict[str, str] = {}
        for ln in sums_bytes.decode("utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) == 2:
                sums_entries[parts[1]] = parts[0]

        verified_v3: dict[str, str] = {}
        blobs: dict[str, bytes] = {}
        for fn, pinned_sha in EXPECTED_V3_SHAS.items():
            if sums_entries.get(fn) != pinned_sha:
                raise RuntimeError(f"v3 SHA256SUMS mismatch for {fn}: expected {pinned_sha}, got {sums_entries.get(fn)!r}")
            raw = _read_regular_file_bytes_dirfd(held_fd, fn, str(held_dir))
            actual = hashlib.sha256(raw).hexdigest()
            if actual != pinned_sha:
                raise RuntimeError(f"v3 digest mismatch for {fn}: expected {pinned_sha}, got {actual}")
            verified_v3[fn] = actual
            blobs[fn] = raw
    finally:
        os.close(held_fd)

    rdata = json.loads(blobs["DATASET_PROVENANCE_RECEIPT.json"].decode("utf-8"))
    tok_meta = rdata.get("tokenizer") or {}
    vocab_size = int(tok_meta.get("vocab_size") or 0)
    if vocab_size <= 0:
        raise RuntimeError("Invalid vocab_size in v3 provenance receipt")

    model_fd = _open_dir_nofollow(model_dir)
    try:
        tok_blobs: dict[str, bytes] = {}
        for fname in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
            exp = tok_meta.get(f"{fname}_sha256")
            if not exp:
                raise RuntimeError(f"v3 provenance receipt missing {fname}_sha256")
            raw = _read_regular_file_bytes_dirfd(model_fd, fname, str(model_dir))
            actual = hashlib.sha256(raw).hexdigest()
            if actual != exp:
                raise RuntimeError(f"Tokenizer artifact hash mismatch for {fname}: expected {exp}, got {actual}")
            tok_blobs[fname] = raw
    finally:
        os.close(model_fd)

    fast_tok = Tokenizer.from_str(tok_blobs["tokenizer.json"].decode("utf-8"))
    if fast_tok.get_vocab_size() != vocab_size:
        raise RuntimeError(f"Tokenizer vocab_size {fast_tok.get_vocab_size()} != receipt {vocab_size}")

    decontam = _build_decontam_from_verified_bytes([
        blobs["public_held1_raw.ids"],
        blobs["public_held1_replies.ids"],
        blobs["public_probe.ids"],
    ])
    if len(decontam.docs) != 84:
        raise RuntimeError(f"Expected 84 held/probe docs in pinned v3, got {len(decontam.docs)}")
    return decontam, fast_tok, vocab_size, verified_v3


def _canonical_base_id(rid: str) -> str:
    return rid[:-4] if rid.endswith(":low") else rid


def _validate_id_list(ids: Any, vocab_size: int) -> bool:
    return isinstance(ids, list) and bool(ids) and all(type(x) is int and 0 <= x < vocab_size for x in ids)


def _paths_overlap_either_direction(a: Path, b: Path) -> bool:
    ar, br = a.resolve(), b.resolve()
    return ar == br or ar in br.parents or br in ar.parents


def _load_clean_docs(
    paths: list[Path],
    *,
    seq_len: int,
    fast_tok: Tokenizer,
    vocab_size: int,
    decontam: ExactDecontaminator,
    default_kind: str,
    seen_base_ids: set[str],
    seen_doc_hashes: set[str],
) -> tuple[list[tuple[list[int], list[int]]], dict[str, Any]]:
    docs: list[tuple[list[int], list[int]]] = []
    stats = collections.Counter()
    input_shas: dict[str, str] = {}

    for p in paths:
        raw_bytes = _read_regular_file_bytes(p)
        input_shas[str(p)] = hashlib.sha256(raw_bytes).hexdigest()

        for lineno, ln in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            if not isinstance(rec, dict):
                raise RuntimeError(f"Non-object JSON line at {p}:{lineno}")
            stats["raw_rows"] += 1

            model_name = str(rec.get("model") or "").strip().lower()
            if model_name not in ALLOWED_NATIVE_MODELS:
                stats["drop_wrong_model"] += 1
                continue

            provider_name = rec.get("openrouter_provider")
            if not isinstance(provider_name, str) or provider_name.strip() not in ALLOWED_NVFP4_PROVIDERS:
                stats["drop_non_nvfp4_provider"] += 1
                continue

            finish_reason = rec.get("finish_reason")
            if finish_reason != "stop":
                stats["drop_non_stop_finish_reason"] += 1
                continue

            strip_flag = rec.get("strip_system_in_pack")
            if not (strip_flag is None or strip_flag is False):
                stats["drop_bcd_or_strip_flag"] += 1
                continue

            raw_kind = str(rec.get("kind") or default_kind).strip().lower()
            if raw_kind == "defensive_bcd":
                stats["drop_bcd_excluded"] += 1
                continue

            if rec.get("refusal_flagged") is not False:
                stats["drop_refusal_or_missing_flag"] += 1
                continue

            p_ids = rec.get("prompt_token_ids")
            a_ids = rec.get("token_ids")
            if not _validate_id_list(p_ids, vocab_size) or not _validate_id_list(a_ids, vocab_size):
                stats["drop_invalid_token_ids"] += 1
                continue

            if CONTENT_TEXT_TOKEN_ID not in a_ids:
                stats["drop_no_content_text"] += 1
                continue

            defect = _is_defective_trace(rec, a_ids, fast_tok=fast_tok)
            if defect is not None:
                stats[f"drop_defect_{defect}"] += 1
                continue

            rid = str(rec.get("id") or "").strip()
            if not rid:
                raise RuntimeError(f"Missing id at {p}:{lineno}")
            base_id = _canonical_base_id(rid)
            if base_id in seen_base_ids:
                stats["drop_dup_base_id"] += 1
                continue

            full_ids = p_ids + a_ids
            if len(full_ids) < 64:
                stats["drop_too_short"] += 1
                continue
            if len(full_ids) > seq_len - 1:
                stats["drop_over_seq_len"] += 1
                continue

            doc_hash = hashlib.sha256(np.asarray(full_ids, dtype=np.uint32).tobytes()).hexdigest()
            if doc_hash in seen_doc_hashes:
                stats["drop_dup_doc_hash"] += 1
                continue

            if decontam.is_contaminated(full_ids):
                stats["drop_decontam_prepack"] += 1
                continue

            kind_name = raw_kind if raw_kind in KIND_TO_CODE else default_kind
            prompt_kr = encode_kind_role(kind_name, True)
            reply_kr = encode_kind_role(kind_name, False)
            kr = [prompt_kr] * len(p_ids) + [reply_kr] * len(a_ids)

            seen_base_ids.add(base_id)
            seen_doc_hashes.add(doc_hash)
            docs.append((full_ids, kr))
            stats["accepted_docs"] += 1
            stats["accepted_prompt_tokens"] += len(p_ids)
            stats["accepted_assistant_tokens"] += len(a_ids)

    return docs, {"inputs_sha256": input_shas, "filter_stats": dict(stats)}


def _stage_verified_pack(
    *,
    docs: list[tuple[list[int], list[int]]],
    seq_len: int,
    stage_pack_dir: Path,
    decontam: ExactDecontaminator,
    seed: int,
) -> dict[str, Any]:
    if not docs:
        raise RuntimeError(f"Refusing to stage empty pack at {stage_pack_dir}")

    rng = random.Random(int(seed))
    shuffled = list(docs)
    rng.shuffle(shuffled)

    inp, lbl, pos, kr, pack_stats = pack_documents_ffd(
        shuffled,
        seq_len=seq_len,
        pad_token_id=DEFAULT_PAD_TOKEN_ID,
    )

    # Mandatory post-pack exact stride-1 32-gram verification across EVERY packed row!
    overlaps = 0
    for r_idx in range(int(inp.shape[0])):
        if decontam.is_contaminated(inp[r_idx].tolist()):
            overlaps += 1
    if overlaps != 0:
        raise RuntimeError(f"POST-PACK DECONTAM FAILURE on {stage_pack_dir.name}: {overlaps} overlapping rows!")

    stats = dict(pack_stats)
    stats["source_policy"] = "100pct_public_openrouter_native_inkling2_mini_nvfp4_stop_only"
    stats["allowed_providers"] = sorted(ALLOWED_NVFP4_PROVIDERS)
    stats["required_finish_reason"] = "stop"
    stats["verified_post_pack_overlaps"] = 0
    write_pack_directory(stage_pack_dir, inp, lbl, pos, kr, stats)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jsonl-64k", type=Path, nargs="+", required=True, help="Input 64K-band OpenRouter trace JSONLs")
    ap.add_argument(
        "--jsonl-1m",
        type=Path,
        nargs="+",
        default=[],
        help="Optional input 1M-band OpenRouter trace JSONLs (omit when no clean NVFP4 1M traces exist)",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for versioned generation + manifest")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    t0 = time.time()
    _assert_no_symlinks(args.out_dir)
    all_inputs = list(args.jsonl_64k) + list(args.jsonl_1m)
    for p in all_inputs:
        _assert_no_symlinks(p)
        if _paths_overlap_either_direction(args.out_dir, p):
            raise ValueError(f"--out-dir ({args.out_dir}) overlaps input path {p}")
    for prot in (args.held_dir, args.model_dir):
        _assert_no_symlinks(prot)
        if _paths_overlap_either_direction(args.out_dir, prot):
            raise ValueError(f"--out-dir ({args.out_dir}) overlaps protected dir {prot}")

    decontam, fast_tok, vocab_size, verified_v3 = _load_verified_v3_and_tokenizer(args.held_dir, args.model_dir)

    # Shared cross-band dedup sets so NO trace can enter both 64K and 1M packs!
    shared_base_ids: set[str] = set()
    shared_doc_hashes: set[str] = set()

    docs_64k, meta_64k = _load_clean_docs(
        args.jsonl_64k,
        seq_len=65536,
        fast_tok=fast_tok,
        vocab_size=vocab_size,
        decontam=decontam,
        default_kind="generated",
        seen_base_ids=shared_base_ids,
        seen_doc_hashes=shared_doc_hashes,
    )
    docs_1m: list[tuple[list[int], list[int]]] = []
    meta_1m: dict[str, Any] | None = None
    if args.jsonl_1m:
        docs_1m, meta_1m = _load_clean_docs(
            args.jsonl_1m,
            seq_len=1_048_576,
            fast_tok=fast_tok,
            vocab_size=vocab_size,
            decontam=decontam,
            default_kind="ultra_1m",
            seen_base_ids=shared_base_ids,
            seen_doc_hashes=shared_doc_hashes,
        )

    # Single-transaction immutable generation publish under exclusive `fcntl.flock` (dir_fd + O_NOFOLLOW, no truncate)!
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_dfd = _open_dir_nofollow(args.out_dir)
    lock_fd = -1
    try:
        lock_fd = os.open(
            ".openrouter_packs_publish.lock",
            os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=out_dfd,
        )
        if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
            raise RuntimeError("Publish lock path is not a regular file")
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        gen_tag = f"openrouter_packs_gen_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}"
        stage_dir = Path(tempfile.mkdtemp(prefix=f".{gen_tag}.staging.", dir=args.out_dir))
        final_gen_dir = args.out_dir / gen_tag
        if final_gen_dir.exists() or final_gen_dir.is_symlink():
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise RuntimeError(f"Generation directory already exists: {final_gen_dir}")

        try:
            m_64k = _stage_verified_pack(
                docs=docs_64k,
                seq_len=65536,
                stage_pack_dir=stage_dir / "public_openrouter_64k.pack",
                decontam=decontam,
                seed=args.seed,
            )
            receipt_packs: dict[str, Any] = {
                "public_openrouter_64k": {
                    **meta_64k,
                    "pack_dir": str(final_gen_dir / "public_openrouter_64k.pack"),
                    "manifest": m_64k,
                },
            }
            active_packs: dict[str, Any] = {
                "public_openrouter_64k": {
                    "pack_dir": str(final_gen_dir / "public_openrouter_64k.pack"),
                    "packs": m_64k["packs"],
                    "documents": m_64k["documents"],
                    "real_tokens": m_64k["real_tokens"],
                    "pad_pct": m_64k["pad_pct"],
                },
            }
            if args.jsonl_1m:
                assert meta_1m is not None
                m_1m = _stage_verified_pack(
                    docs=docs_1m,
                    seq_len=1_048_576,
                    stage_pack_dir=stage_dir / "public_openrouter_1m.pack",
                    decontam=decontam,
                    seed=args.seed + 1,
                )
                receipt_packs["public_openrouter_1m"] = {
                    **meta_1m,
                    "pack_dir": str(final_gen_dir / "public_openrouter_1m.pack"),
                    "manifest": m_1m,
                }
                active_packs["public_openrouter_1m"] = {
                    "pack_dir": str(final_gen_dir / "public_openrouter_1m.pack"),
                    "packs": m_1m["packs"],
                    "documents": m_1m["documents"],
                    "real_tokens": m_1m["real_tokens"],
                    "pad_pct": m_1m["pad_pct"],
                }

            receipt = {
                "mode": "pack-openrouter-traces",
                "generation_id": gen_tag,
                "allowed_providers": sorted(ALLOWED_NVFP4_PROVIDERS),
                "required_finish_reason": "stop",
                "verified_v3_files": verified_v3,
                "packs": receipt_packs,
                "wall_s": round(time.time() - t0, 1),
            }
            # Create-only (`O_CREAT|O_EXCL`) immutable receipt with complete-write loop!
            receipt_bytes = (json.dumps(receipt, indent=2) + "\n").encode("utf-8")
            receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
            rfd = os.open(
                str(stage_dir / "OPENROUTER_PACKS_RECEIPT.json"),
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            try:
                view = memoryview(receipt_bytes)
                written = 0
                while written < len(view):
                    n = os.write(rfd, view[written:])
                    if n <= 0:
                        raise OSError("Short/zero write while persisting OPENROUTER_PACKS_RECEIPT.json")
                    written += n
                os.fsync(rfd)
            finally:
                os.close(rfd)

            # Atomically expose the complete immutable generation directory, then switch ONE manifest pointer!
            os.replace(stage_dir, final_gen_dir)

            active_manifest = {
                "active_generation": gen_tag,
                "generation_dir": str(final_gen_dir),
                "receipt_path": str(final_gen_dir / "OPENROUTER_PACKS_RECEIPT.json"),
                "receipt_sha256": receipt_sha,
                "allowed_providers": sorted(ALLOWED_NVFP4_PROVIDERS),
                "required_finish_reason": "stop",
                "packs": active_packs,
                "published_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            manifest_path = args.out_dir / "OPENROUTER_PACKS_ACTIVE_MANIFEST.json"
            _assert_no_symlinks(manifest_path)
            tmp_m: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=args.out_dir,
                    prefix=".OPENROUTER_PACKS_ACTIVE_MANIFEST.",
                    suffix=".tmp",
                    delete=False,
                ) as tfh:
                    tmp_m = Path(tfh.name)
                    tfh.write(json.dumps(active_manifest, indent=2) + "\n")
                    tfh.flush()
                    os.fsync(tfh.fileno())
                os.replace(tmp_m, manifest_path)
                tmp_m = None
            finally:
                if tmp_m is not None and tmp_m.exists():
                    tmp_m.unlink(missing_ok=True)
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise
    finally:
        if lock_fd >= 0:
            os.close(lock_fd)
        os.close(out_dfd)

    print(json.dumps(active_manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

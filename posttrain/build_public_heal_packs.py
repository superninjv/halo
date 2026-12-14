#!/usr/bin/env python3
"""Build 100%-Public, Stride-1 Decontaminated 64K `.pack` Directories for Synkling 2.1 Mini Heal.

Replaces every private/unlicensed heal pack (`prose_books_64k`, `prose_papers_64k`, raw `bf16_short_64k`)
with verified, openly licensed public corpora strictly decontaminated (exact stride-1 32-gram rolling-hash
+ slice verification BOTH pre-pack AND post-pack across final 64K rows!) against
`public_long1_v3/{public_held1_raw.ids,public_held1_replies.ids,public_probe.ids}`:

  - `bf16_short`: Strictly public HF splits (`deepmind/code_contests`, `AI-MO/NuminaMath-CoT`,
    `BAAI/TACO`, `openlifescienceai/medmcqa`) from `bf16-32-max2048-v1` (ZERO `book:*`/`paper:*`/private
    records; native `Inkling-2-Mini` `generated` filtered for refusals/lecturing + canonical human
    `reference`; `--filter-clean`; rejects `strip_system_in_pack`).
  - `lean_code`: Verified public GitHub (`https://github.com/`) Lean 4 / Mathlib git repositories in
    `--lean-root` (or `INKLING_LEAN_ROOT`), reading `.lean` blobs straight from the git object
    store (`git --no-replace-objects ls-tree` + chunked `cat-file --batch`, zero working-tree reads!).
  - `curated_code`: Verified git `HEAD == refs/remotes/origin/HEAD` regular blobs from curated open-source
    ML/systems repos (`pytorch`, `vllm`, `sglang`, `triton`, `linux`, `llvm`, `postgresql`, `sqlite`,
    `cpython`, `lean4`, strictly excluding `CODE_REPOS_HELD_ONLY`) + allowlisted `LANDMARK_RFCS` files.
  - `curated_prose`: All 15 receipt-verified Standard Ebooks (fail-closed assertion on 15/15 pins from
    `DATASET_PROVENANCE_RECEIPT.json`) + cleaned unwrapped Project Gutenberg canon (`curated_gutenberg_ids.json`,
    excluding `STANDARD_EBOOKS_GUTENBERG_IDS`).
  - `curated_papers`: Hard-STEM arXiv papers from `common-pile/arxiv_papers_filtered` filtered by
    `curated_arxiv_ids.json` + `NON_STEM_BLOCK_RE`.
  - `defensive_nist`: Filters US Gov Public Domain `defensive_nist_64k.pack` row-by-row against
    `public_long1_v3` held-out & probe splits (dropping any overlapping 64K pack rows, verifying source
    metadata + symlink-free input, and recomputing exact surviving manifest counts).

Every pack is published atomically (staged in a sibling temp directory and swapped as a complete unit),
and `<out_dir>/PUBLIC_HEAL_PACKS_RECEIPT.json` is replaced atomically via `.tmp.<pid>` + `os.replace`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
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

from build_public_heal_data import (  # noqa: E402
    ALLOWED_NATIVE_MODELS,
    CURATED_HEAL_REPOS,
    DEFAULT_CACHE_DIR,
    DEFAULT_CURATED_ARXIV,
    DEFAULT_CURATED_GUTENBERG,
    DEFAULT_HELD_DIR,
    DEFAULT_MODEL_DIR,
    ExactDecontaminator,
    ensure_curated_repos,
    extract_final_assistant_text,
    has_private_rights,
    is_preachy_or_refusal_text,
    load_standard_ebooks_clean,
    read_verified_head_blobs,
    stream_curated_arxiv_stem,
    stream_curated_gutenberg_clean,
)
from curate_public_v3 import (  # noqa: E402
    CODE_REPOS_HELD_ONLY,
    EVAL_CONTAMINATION_RE,
    LANDMARK_RFCS,
    STANDARD_EBOOKS_REPOS,
)
from heal.pack_shards import (  # noqa: E402
    DEFAULT_PAD_TOKEN_ID,
    _is_defective_trace,
    encode_kind_role,
    pack_documents_ffd,
    write_pack_directory,
)

os.umask(0o077)

DEFAULT_TOKENIZER_JSON = Path(
    os.environ.get("INKLING_TOKENIZER_JSON", str(DEFAULT_MODEL_DIR / "tokenizer.json"))
)
DEFAULT_BF16_SHORT_DIR = Path(
    os.environ.get("INKLING_BF16_SHORT_DIR", str(Path.cwd() / "generated" / "bf16-32-max2048-v1"))
)
DEFAULT_LEAN_ROOT = Path(
    os.environ.get("INKLING_LEAN_ROOT", str(Path.cwd() / "staging" / "lean-2026-11"))
)
DEFAULT_NIST_PACK = Path(
    os.environ.get("INKLING_NIST_PACK", str(Path.cwd() / "tmp_pack" / "defensive_nist_64k.pack"))
)
DEFAULT_NIST_MANIFEST_SHA256 = "1c8c6c917f4ff137869a2614d04b47d4bc0e2f6b88ab21919c80acb2c0b00567"
DEFAULT_BF16_MANIFEST_SHA256 = "97e4221ae4fd685b7d0a4d9d87554242a4a539a601f642b981115a9b94d93aa3"

ALLOWED_BF16_PUBLIC_SOURCES: frozenset[str] = frozenset({
    "deepmind/code_contests",
    "ai-mo/numinamath-cot",
    "baai/taco",
    "openlifescienceai/medmcqa",
})
HELD_ONLY_REPO_NAMES: frozenset[str] = frozenset(name.lower() for name, *_ in CODE_REPOS_HELD_ONLY)
LANDMARK_RFC_FILENAMES: frozenset[str] = frozenset(f"rfc{n}.txt" for n in LANDMARK_RFCS)
ALL_PACK_CHOICES: tuple[str, ...] = (
    "bf16_short",
    "lean_code",
    "curated_code",
    "curated_prose",
    "curated_papers",
    "defensive_nist",
)


def _assert_no_symlinks(path: Path) -> None:
    """Fail-closed symlink guard checking `path` and every ancestor up to `/`."""
    cur = path if path.is_absolute() else Path.cwd() / path
    parts = cur.parts
    acc = Path(parts[0])
    for part in parts[1:]:
        acc = acc / part
        if acc.is_symlink():
            raise RuntimeError(f"Refusing symlink path component: {acc}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _assert_no_symlinks(path)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    _assert_no_symlinks(tmp)
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _rename_exchange_dirs(dir_a: Path, dir_b: Path) -> None:
    """Atomically swap two existing directories in one Linux kernel VFS operation (`RENAME_EXCHANGE`)."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    at_fdcwd = -100
    rename_exchange = 2
    rc = libc.renameat2(at_fdcwd, os.fsencode(dir_a), at_fdcwd, os.fsencode(dir_b), rename_exchange)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(dir_a), None, str(dir_b))


def _verify_and_publish_pack_atomic(
    final_dir: Path,
    inp: np.ndarray,
    lbl: np.ndarray,
    pos: np.ndarray,
    kr: np.ndarray,
    stats: dict[str, Any],
    decontam: ExactDecontaminator,
) -> dict[str, Any]:
    """Verify ZERO 32-gram overlaps on final packed rows, stage in a sibling temp dir, and swap atomically.

    If `final_dir` does not exist, a single `rename()` publishes the complete directory atomically.
    If `final_dir` already exists, Linux `renameat2(RENAME_EXCHANGE)` swaps the staged directory with
    `final_dir` in a single atomic kernel operation (ZERO window where `final_dir` is absent!) and
    deletes the old generation from `tmp_dir` afterward.
    """
    _assert_no_symlinks(final_dir.parent)
    _assert_no_symlinks(final_dir)
    for row_i in range(inp.shape[0]):
        if decontam.is_contaminated(inp[row_i]):
            raise RuntimeError(
                f"POST-PACK DECONTAM FAILURE in {final_dir.name} row {row_i} (cross-document boundary overlap!)"
            )
    stats = dict(stats)
    stats["verified_post_pack_overlaps"] = 0

    tmp_dir = final_dir.parent / f".stage_{final_dir.name}_{os.getpid()}"
    if tmp_dir.exists() or tmp_dir.is_symlink():
        shutil.rmtree(tmp_dir) if tmp_dir.is_dir() and not tmp_dir.is_symlink() else tmp_dir.unlink()

    try:
        write_pack_directory(tmp_dir, inp, lbl, pos, kr, stats)
        if final_dir.exists():
            _rename_exchange_dirs(tmp_dir, final_dir)
            # `tmp_dir` now holds the old generation; delete it safely
            shutil.rmtree(tmp_dir)
        else:
            tmp_dir.rename(final_dir)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return stats


def _chunk_and_filter_raw_doc(
    tok: Tokenizer,
    text: str,
    *,
    kind_name: str,
    decontam: ExactDecontaminator,
    max_doc_tokens: int = 65536,
    min_doc_tokens: int = 128,
) -> tuple[list[tuple[list[int], list[int]]], int]:
    """Tokenize a raw public text into <= `max_doc_tokens` chunks, rejecting any 32-gram decontam overlap."""
    if not text or EVAL_CONTAMINATION_RE.search(text):
        return [], 1
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) < min_doc_tokens:
        return [], 0
    if decontam.is_contaminated(ids):
        return [], 1
    role = encode_kind_role(kind_name, is_prompt=False)
    docs: list[tuple[list[int], list[int]]] = []
    for start in range(0, len(ids), max_doc_tokens):
        chunk = ids[start : start + max_doc_tokens]
        if len(chunk) < min_doc_tokens:
            continue
        docs.append((chunk, [role] * len(chunk)))
    return docs, 0


def _read_git_lean_blobs(repo_dir: Path, rng: random.Random) -> tuple[str, str, list[tuple[str, str]]] | None:
    """Verify public GitHub remote and read locally-present `.lean` blobs straight from the git object store."""
    if repo_dir.is_symlink() or not (repo_dir / ".git").exists():
        return None
    no_lazy_env = {**os.environ, "GIT_NO_LAZY_FETCH": "1"}
    try:
        origin = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(repo_dir), "remote", "get-url", "origin"],
            text=True,
            timeout=10,
            env=no_lazy_env,
        ).strip()
        if not origin.lower().startswith("https://github.com/"):
            return None
        sha = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            timeout=10,
            env=no_lazy_env,
        ).strip()
        origin_sha = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(repo_dir), "rev-parse", "refs/remotes/origin/HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
            env=no_lazy_env,
        ).strip()
        if sha != origin_sha:
            return None
        ls_out = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(repo_dir), "ls-tree", "-r", "HEAD"],
            text=True,
            timeout=20,
            env=no_lazy_env,
        )
    except Exception:
        return None

    wanted: list[tuple[str, str]] = []
    for ln in ls_out.splitlines():
        if "\t" not in ln:
            continue
        meta_s, rel = ln.split("\t", 1)
        parts = meta_s.split()
        if len(parts) < 3:
            continue
        mode, otype, oid = parts[0], parts[1], parts[2]
        if otype != "blob" or mode not in ("100644", "100755") or not rel.endswith(".lean"):
            continue
        wanted.append((oid, rel))
    if not wanted:
        return None
    rng.shuffle(wanted)

    files: list[tuple[str, str]] = []
    for start in range(0, len(wanted), 64):
        chunk = wanted[start : start + 64]
        res = subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo_dir), "cat-file", "--batch"],
            input="".join(f"{oid}\n" for oid, _ in chunk).encode("ascii"),
            capture_output=True,
            check=False,
            timeout=60,
            env=no_lazy_env,
        )
        if res.returncode != 0:
            continue
        raw_out = res.stdout
        pos = 0
        for _, rel in chunk:
            nl = raw_out.find(b"\n", pos)
            if nl < 0:
                break
            hdr = raw_out[pos:nl].decode("utf-8", errors="replace").strip().split()
            pos = nl + 1
            if len(hdr) < 3 or hdr[1] != "blob":
                continue
            nbytes = int(hdr[2])
            if pos + nbytes > len(raw_out):
                break
            blob = raw_out[pos : pos + nbytes]
            pos += nbytes + 1
            if nbytes < 300 or nbytes > 400_000 or b"\x00" in blob:
                continue
            txt = blob.decode("utf-8", errors="ignore").strip()
            if len(txt) >= 300:
                files.append((rel, txt))
    return origin, sha, files


def _ctrl_ids_from_fast_tok(tok: Tokenizer) -> dict[str, int]:
    out: dict[str, int] = {}
    for k, sym in (
        ("text", "<|content_text|>"),
        ("think", "<|content_thinking|>"),
        ("end_msg", "<|end_message|>"),
        ("end_sampling", "<|content_model_end_sampling|>"),
    ):
        tid = tok.token_to_id(sym)
        if tid is None:
            raise RuntimeError(f"Tokenizer missing control token {sym!r}")
        out[k] = int(tid)
    return out


def build_bf16_short_pack(
    out_dir: Path,
    bf16_root: Path,
    decontam: ExactDecontaminator,
    tok: Tokenizer,
    *,
    seq_len: int,
    seed: int,
    expected_manifest_sha256: str = DEFAULT_BF16_MANIFEST_SHA256,
) -> dict[str, Any]:
    _assert_no_symlinks(bf16_root)
    if not bf16_root.is_dir():
        raise FileNotFoundError(f"Missing bf16-short dir: {bf16_root}")
    bf16_manifest = bf16_root / "manifest.json"
    _assert_no_symlinks(bf16_manifest)
    if not bf16_manifest.is_file():
        raise FileNotFoundError(f"Missing bf16-short provenance manifest: {bf16_manifest}")
    actual_manifest_sha = _sha256_file(bf16_manifest)
    if expected_manifest_sha256 and actual_manifest_sha != expected_manifest_sha256:
        raise RuntimeError(
            f"FAIL-CLOSED: bf16-short manifest.json SHA-256 mismatch: {actual_manifest_sha} != {expected_manifest_sha256}"
        )
    ctrl_ids = _ctrl_ids_from_fast_tok(tok)
    docs: list[tuple[list[int], list[int]]] = []
    stats = {
        "kept_native_generated": 0,
        "kept_canonical_reference": 0,
        "dropped_private_or_unlisted": 0,
        "dropped_defective": 0,
        "dropped_preachy_or_refusal_generated": 0,
        "dropped_decontam": 0,
        "dropped_eval_contam": 0,
        "dropped_duplicate_id": 0,
    }
    seen_ids: set[str] = set()

    for fp in sorted(bf16_root.rglob("*.jsonl")):
        if ".incoming" in fp.parts or ".metrics" in fp.parts or fp.is_symlink():
            continue
        with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if has_private_rights(rec):
                    stats["dropped_private_or_unlisted"] += 1
                    continue
                src = str(rec.get("source") or "").strip().lower()
                if src not in ALLOWED_BF16_PUBLIC_SOURCES:
                    stats["dropped_private_or_unlisted"] += 1
                    continue
                if bool(rec.get("strip_system_in_pack", False)):
                    # Never mix stripped-BCD records into Teacher-KL bf16_short pack!
                    stats["dropped_private_or_unlisted"] += 1
                    continue
                tids = rec.get("token_ids")
                pids = rec.get("prompt_token_ids")
                if not isinstance(tids, list) or not tids or not isinstance(pids, list) or not pids:
                    continue
                if rec.get("finish_reason") == "length":
                    stats["dropped_defective"] += 1
                    continue

                raw_kind = str(rec.get("kind") or "").strip().lower()
                model_str = str(rec.get("model") or "").strip().lower()
                if raw_kind == "generated":
                    if model_str not in ALLOWED_NATIVE_MODELS:
                        stats["dropped_private_or_unlisted"] += 1
                        continue
                    kind_name = "generated"
                elif raw_kind == "reference":
                    if model_str:
                        stats["dropped_private_or_unlisted"] += 1
                        continue
                    kind_name = "reference"
                else:
                    stats["dropped_private_or_unlisted"] += 1
                    continue

                rid = str(rec.get("id") or f"{fp.name}:{hashlib.sha256(ln.encode()).hexdigest()[:12]}")
                if rid in seen_ids:
                    stats["dropped_duplicate_id"] += 1
                    continue

                a_ids = [int(x) for x in tids]
                p_ids = [int(x) for x in pids]
                if _is_defective_trace(rec, a_ids) is not None:
                    stats["dropped_defective"] += 1
                    continue
                full_ids = p_ids + a_ids
                if len(full_ids) < 2 or len(full_ids) > seq_len:
                    stats["dropped_defective"] += 1
                    continue
                if decontam.is_contaminated(full_ids):
                    stats["dropped_decontam"] += 1
                    continue
                decoded = tok.decode(a_ids, skip_special_tokens=True)
                if EVAL_CONTAMINATION_RE.search(decoded):
                    stats["dropped_eval_contam"] += 1
                    continue

                # Apply refusal/lecturing filter to Teacher-KL generated rows ONLY (not canonical references!)
                if kind_name == "generated":
                    ans_txt = extract_final_assistant_text(tok, a_ids, ctrl_ids)
                    if bool(rec.get("refusal_flagged")) or is_preachy_or_refusal_text(ans_txt):
                        stats["dropped_preachy_or_refusal_generated"] += 1
                        continue

                seen_ids.add(rid)
                p_role = encode_kind_role(kind_name, is_prompt=True)
                a_role = encode_kind_role(kind_name, is_prompt=False)
                docs.append((full_ids, [p_role] * len(p_ids) + [a_role] * len(a_ids)))
                if kind_name == "generated":
                    stats["kept_native_generated"] += 1
                else:
                    stats["kept_canonical_reference"] += 1

    if not docs:
        raise RuntimeError("No valid public bf16_short docs survived filtering!")
    inp, lbl, pos, kr, pstats = pack_documents_ffd(
        docs, seq_len=seq_len, pad_token_id=DEFAULT_PAD_TOKEN_ID, shuffle_packs=True, seed=seed, allow_split_overlong=False
    )
    pstats["filter_stats"] = stats
    pstats["source_manifest_sha256"] = actual_manifest_sha
    pstats["provenance"] = sorted(ALLOWED_BF16_PUBLIC_SOURCES)
    return _verify_and_publish_pack_atomic(out_dir / "public_bf16_short_64k.pack", inp, lbl, pos, kr, pstats, decontam)


def build_lean_code_pack(
    out_dir: Path,
    lean_root: Path,
    decontam: ExactDecontaminator,
    tok: Tokenizer,
    *,
    seq_len: int,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    _assert_no_symlinks(lean_root)
    if not lean_root.is_dir():
        raise FileNotFoundError(f"Missing lean root: {lean_root}")
    rng = random.Random(seed)
    repo_dirs = sorted(p for p in lean_root.iterdir() if p.is_dir() and not p.is_symlink() and (p / ".git").exists())
    rng.shuffle(repo_dirs)

    docs: list[tuple[list[int], list[int]]] = []
    acc_tok = 0
    dropped_decontam = 0
    verified_repos: dict[str, dict[str, str]] = {}
    for rdir in repo_dirs:
        if acc_tok >= max_tokens:
            break
        loaded = _read_git_lean_blobs(rdir, rng)
        if loaded is None:
            continue
        origin, sha, files = loaded
        used_any = False
        for _rel, txt in files:
            if acc_tok >= max_tokens:
                break
            chunks, drop = _chunk_and_filter_raw_doc(tok, txt, kind_name="code", decontam=decontam, max_doc_tokens=seq_len)
            dropped_decontam += drop
            for ch_ids, ch_roles in chunks:
                if acc_tok >= max_tokens:
                    break
                docs.append((ch_ids, ch_roles))
                acc_tok += len(ch_ids)
                used_any = True
        if used_any:
            verified_repos[rdir.name] = {"origin": origin, "head_sha": sha}

    if not docs:
        raise RuntimeError("No valid public GitHub Lean 4 docs collected!")
    inp, lbl, pos, kr, pstats = pack_documents_ffd(
        docs, seq_len=seq_len, pad_token_id=DEFAULT_PAD_TOKEN_ID, shuffle_packs=True, seed=seed, allow_split_overlong=False
    )
    pstats["dropped_decontam_or_eval"] = dropped_decontam
    pstats["verified_github_repo_count"] = len(verified_repos)
    pstats["verified_github_repos_sample"] = dict(list(sorted(verified_repos.items()))[:25])
    return _verify_and_publish_pack_atomic(out_dir / "public_lean_code_64k.pack", inp, lbl, pos, kr, pstats, decontam)


def build_curated_code_pack(
    out_dir: Path,
    cache_dir: Path,
    decontam: ExactDecontaminator,
    tok: Tokenizer,
    *,
    seq_len: int,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    _assert_no_symlinks(cache_dir)
    _assert_no_symlinks(cache_dir / "repos")
    rng = random.Random(seed)
    repos = ensure_curated_repos(cache_dir / "repos", allow_clone=False)
    docs: list[tuple[list[int], list[int]]] = []
    acc_tok = 0
    dropped_decontam = 0
    used_repos: dict[str, str] = {}

    for rname, (rdir, sha) in sorted(repos.items()):
        if rname.lower() in HELD_ONLY_REPO_NAMES:
            continue
        # Verify HEAD matches remote-tracking refs/remotes/origin/HEAD (fail-closed against local unverified commits!)
        origin_sha = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(rdir), "rev-parse", "refs/remotes/origin/HEAD"],
            text=True,
            timeout=15,
        ).strip()
        if sha != origin_sha:
            raise RuntimeError(f"Curated repo {rname} HEAD ({sha}) != refs/remotes/origin/HEAD ({origin_sha})")
        used_repos[rname] = sha
        blobs = read_verified_head_blobs(rname, rdir, rng, sparse_prefixes=CURATED_HEAL_REPOS[rname].get("sparse"))
        repo_tok = 0
        n_non_held = max(1, sum(1 for k in repos if k.lower() not in HELD_ONLY_REPO_NAMES))
        per_repo_cap = max(8_000_000, max_tokens // n_non_held)
        for fn, txt in blobs:
            if acc_tok >= max_tokens or repo_tok >= per_repo_cap:
                break
            headered = f"// FILE: {fn}\n{txt}"
            chunks, drop = _chunk_and_filter_raw_doc(tok, headered, kind_name="code", decontam=decontam, max_doc_tokens=seq_len)
            dropped_decontam += drop
            for ch_ids, ch_roles in chunks:
                if acc_tok >= max_tokens or repo_tok >= per_repo_cap:
                    break
                docs.append((ch_ids, ch_roles))
                acc_tok += len(ch_ids)
                repo_tok += len(ch_ids)

    # Allowlisted public IETF LANDMARK_RFCS only (`rfc{num}.txt`, symlink-checked)
    rfc_dir = cache_dir / "rfcs"
    rfcs_loaded = 0
    if rfc_dir.is_dir() and not rfc_dir.is_symlink():
        for fp in sorted(rfc_dir.glob("rfc*.txt")):
            if acc_tok >= max_tokens:
                break
            if fp.name.lower() not in LANDMARK_RFC_FILENAMES or fp.is_symlink() or not fp.is_file():
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
            chunks, drop = _chunk_and_filter_raw_doc(tok, txt, kind_name="text", decontam=decontam, max_doc_tokens=seq_len)
            dropped_decontam += drop
            if chunks:
                rfcs_loaded += 1
            for ch_ids, ch_roles in chunks:
                if acc_tok >= max_tokens:
                    break
                docs.append((ch_ids, ch_roles))
                acc_tok += len(ch_ids)

    if not docs:
        raise RuntimeError("No valid curated code docs collected!")
    inp, lbl, pos, kr, pstats = pack_documents_ffd(
        docs, seq_len=seq_len, pad_token_id=DEFAULT_PAD_TOKEN_ID, shuffle_packs=True, seed=seed, allow_split_overlong=False
    )
    pstats["dropped_decontam_or_eval"] = dropped_decontam
    pstats["repo_head_shas"] = used_repos
    pstats["landmark_rfcs_loaded"] = rfcs_loaded
    pstats["excluded_held_only_repos"] = sorted(HELD_ONLY_REPO_NAMES)
    return _verify_and_publish_pack_atomic(out_dir / "public_curated_code_64k.pack", inp, lbl, pos, kr, pstats, decontam)


def build_curated_prose_pack(
    out_dir: Path,
    cache_dir: Path,
    held_dir: Path,
    gutenberg_json: Path,
    decontam: ExactDecontaminator,
    tok: Tokenizer,
    *,
    seq_len: int,
    max_tokens: int,
    max_books: int,
    seed: int,
) -> dict[str, Any]:
    _assert_no_symlinks(cache_dir)
    _assert_no_symlinks(cache_dir / "standardebooks")
    _assert_no_symlinks(gutenberg_json)
    receipt_path = held_dir / "DATASET_PROVENANCE_RECEIPT.json"
    _assert_no_symlinks(receipt_path)
    se_books = load_standard_ebooks_clean(cache_dir / "standardebooks", receipt_path=receipt_path)
    if len(se_books) != len(STANDARD_EBOOKS_REPOS):
        raise RuntimeError(
            f"FAIL-CLOSED: expected all {len(STANDARD_EBOOKS_REPOS)} receipt-verified Standard Ebooks, got {len(se_books)}"
        )
    gut_books = stream_curated_gutenberg_clean(gutenberg_json, max_books=max_books)
    pool = se_books + gut_books
    rng = random.Random(seed)
    rng.shuffle(pool)

    docs: list[tuple[list[int], list[int]]] = []
    acc_tok = 0
    dropped_decontam = 0
    kept_books = 0
    for _bid, txt in pool:
        if acc_tok >= max_tokens:
            break
        chunks, drop = _chunk_and_filter_raw_doc(tok, txt, kind_name="text", decontam=decontam, max_doc_tokens=seq_len)
        dropped_decontam += drop
        if chunks:
            kept_books += 1
        for ch_ids, ch_roles in chunks:
            if acc_tok >= max_tokens:
                break
            docs.append((ch_ids, ch_roles))
            acc_tok += len(ch_ids)

    if not docs:
        raise RuntimeError("No valid curated public prose docs collected!")
    inp, lbl, pos, kr, pstats = pack_documents_ffd(
        docs, seq_len=seq_len, pad_token_id=DEFAULT_PAD_TOKEN_ID, shuffle_packs=True, seed=seed, allow_split_overlong=False
    )
    pstats["standard_ebooks_loaded"] = len(se_books)
    pstats["gutenberg_loaded"] = len(gut_books)
    pstats["kept_books"] = kept_books
    pstats["dropped_decontam_or_eval"] = dropped_decontam
    return _verify_and_publish_pack_atomic(out_dir / "public_curated_prose_64k.pack", inp, lbl, pos, kr, pstats, decontam)


def build_curated_papers_pack(
    out_dir: Path,
    arxiv_json: Path,
    decontam: ExactDecontaminator,
    tok: Tokenizer,
    *,
    seq_len: int,
    max_tokens: int,
    max_papers: int,
    seed: int,
) -> dict[str, Any]:
    _assert_no_symlinks(arxiv_json)
    papers = stream_curated_arxiv_stem(arxiv_json, max_papers=max_papers)
    rng = random.Random(seed)
    rng.shuffle(papers)

    docs: list[tuple[list[int], list[int]]] = []
    acc_tok = 0
    dropped_decontam = 0
    kept_papers = 0
    for _aid, txt in papers:
        if acc_tok >= max_tokens:
            break
        chunks, drop = _chunk_and_filter_raw_doc(tok, txt, kind_name="papers", decontam=decontam, max_doc_tokens=seq_len)
        dropped_decontam += drop
        if chunks:
            kept_papers += 1
        for ch_ids, ch_roles in chunks:
            if acc_tok >= max_tokens:
                break
            docs.append((ch_ids, ch_roles))
            acc_tok += len(ch_ids)

    if not docs:
        raise RuntimeError("No valid curated arXiv papers collected!")
    inp, lbl, pos, kr, pstats = pack_documents_ffd(
        docs, seq_len=seq_len, pad_token_id=DEFAULT_PAD_TOKEN_ID, shuffle_packs=True, seed=seed, allow_split_overlong=False
    )
    pstats["arxiv_loaded"] = len(papers)
    pstats["kept_papers"] = kept_papers
    pstats["dropped_decontam_or_eval"] = dropped_decontam
    return _verify_and_publish_pack_atomic(out_dir / "public_curated_papers_64k.pack", inp, lbl, pos, kr, pstats, decontam)


def verify_and_stage_nist_pack(
    out_dir: Path,
    nist_pack: Path,
    decontam: ExactDecontaminator,
    *,
    expected_manifest_sha256: str = DEFAULT_NIST_MANIFEST_SHA256,
) -> dict[str, Any]:
    """Filter US Gov Public Domain `defensive_nist_64k.pack` row-by-row against `public_long1_v3` held/probe.

    Drops any 64K pack row overlapping `public_long1_v3`, verifies pinned manifest SHA-256, source
    provenance metadata, and symlink-free members, recomputes exact manifest counts, and publishes atomically.
    """
    _assert_no_symlinks(nist_pack)
    req_files = ("manifest.json", "input_ids.u32", "labels.i32", "position_ids.i32", "kind_role.u8")
    for fn in req_files:
        p = nist_pack / fn
        _assert_no_symlinks(p)
        if not p.is_file():
            raise FileNotFoundError(f"Missing required NIST pack file: {p}")

    manifest_path = nist_pack / "manifest.json"
    actual_manifest_sha = _sha256_file(manifest_path)
    if expected_manifest_sha256 and actual_manifest_sha != expected_manifest_sha256:
        raise RuntimeError(
            f"FAIL-CLOSED: defensive_nist_64k manifest.json SHA-256 mismatch: {actual_manifest_sha} != {expected_manifest_sha256}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    src_str = str(manifest.get("source") or "")
    if "nist-cybersecurity-training" not in src_str.lower():
        raise RuntimeError(f"Unexpected NIST pack source metadata: {src_str!r}")
    seq_len = int(manifest["seq_len"])
    n_packs = int(manifest["packs"])
    inp = np.fromfile(nist_pack / "input_ids.u32", dtype=np.uint32).reshape(-1, seq_len)
    lbl = np.fromfile(nist_pack / "labels.i32", dtype=np.int32).reshape(-1, seq_len)
    pos = np.fromfile(nist_pack / "position_ids.i32", dtype=np.int32).reshape(-1, seq_len)
    kr = np.fromfile(nist_pack / "kind_role.u8", dtype=np.uint8).reshape(-1, seq_len)
    if not (inp.shape[0] == lbl.shape[0] == pos.shape[0] == kr.shape[0] == n_packs):
        raise RuntimeError(f"NIST pack array shape mismatch vs manifest packs={n_packs}")

    keep_idx: list[int] = []
    dropped_rows: list[int] = []
    for i in range(n_packs):
        if decontam.is_contaminated(inp[i]):
            dropped_rows.append(i)
        else:
            keep_idx.append(i)
    if not keep_idx:
        raise RuntimeError("All defensive_nist_64k packs dropped during decontamination!")

    keep = np.asarray(keep_idx, dtype=np.int64)
    inp_f = np.ascontiguousarray(inp[keep])
    lbl_f = np.ascontiguousarray(lbl[keep])
    pos_f = np.ascontiguousarray(pos[keep])
    kr_f = np.ascontiguousarray(kr[keep])

    pad_tokens = int((kr_f == 254).sum())
    real_tokens = int(kr_f.size - pad_tokens)
    documents = int((kr_f == 255).sum())
    uniq_vals, uniq_cnts = np.unique(kr_f, return_counts=True)
    role_counts = {str(int(v)): int(c) for v, c in zip(uniq_vals, uniq_cnts)}

    out_manifest = dict(manifest)
    out_manifest["packs"] = int(inp_f.shape[0])
    out_manifest["documents"] = documents
    out_manifest["real_tokens"] = real_tokens
    out_manifest["pad_tokens"] = pad_tokens
    out_manifest["pad_pct"] = round(100.0 * pad_tokens / max(1, kr_f.size), 4)
    out_manifest["role_token_counts"] = role_counts
    out_manifest["source_manifest_sha256"] = _sha256_file(manifest_path)
    out_manifest["dropped_public_long1_v3_overlap_packs"] = len(dropped_rows)
    return _verify_and_publish_pack_atomic(
        out_dir / "public_defensive_nist_64k.pack", inp_f, lbl_f, pos_f, kr_f, out_manifest, decontam
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--packs", type=str, default="bf16_short,lean_code,curated_code,defensive_nist",
                    help=f"Comma-separated subset of {','.join(ALL_PACK_CHOICES)}")
    ap.add_argument("--tokenizer-json", type=Path, default=DEFAULT_TOKENIZER_JSON)
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--bf16-short-dir", type=Path, default=DEFAULT_BF16_SHORT_DIR)
    ap.add_argument("--lean-root", type=Path, default=DEFAULT_LEAN_ROOT)
    ap.add_argument("--nist-pack", type=Path, default=DEFAULT_NIST_PACK)
    ap.add_argument("--curated-gutenberg-json", type=Path, default=DEFAULT_CURATED_GUTENBERG)
    ap.add_argument("--curated-arxiv-json", type=Path, default=DEFAULT_CURATED_ARXIV)
    ap.add_argument("--seq-len", type=int, default=65536)
    ap.add_argument("--max-lean-tokens", type=int, default=90_000_000)
    ap.add_argument("--max-code-tokens", type=int, default=120_000_000)
    ap.add_argument("--max-prose-tokens", type=int, default=140_000_000)
    ap.add_argument("--max-papers-tokens", type=int, default=120_000_000)
    ap.add_argument("--max-books", type=int, default=600)
    ap.add_argument("--max-papers", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    wanted = [p.strip() for p in args.packs.split(",") if p.strip()]
    unknown = [p for p in wanted if p not in ALL_PACK_CHOICES]
    if unknown:
        raise ValueError(f"Unknown pack(s) {unknown}; valid: {ALL_PACK_CHOICES}")

    _assert_no_symlinks(args.out_dir)
    _assert_no_symlinks(args.held_dir)
    _assert_no_symlinks(args.tokenizer_json)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(args.tokenizer_json))

    held_receipt_path = args.held_dir / "DATASET_PROVENANCE_RECEIPT.json"
    _assert_no_symlinks(held_receipt_path)
    if not held_receipt_path.is_file():
        raise FileNotFoundError(f"Required held-out provenance receipt missing: {held_receipt_path}")
    held_receipt = json.loads(held_receipt_path.read_text(encoding="utf-8"))
    pinned_files_sha = held_receipt.get("files_sha256")
    if not isinstance(pinned_files_sha, dict):
        raise RuntimeError(f"Provenance receipt {held_receipt_path} missing files_sha256 dict!")

    held_files = [
        args.held_dir / "public_held1_raw.ids",
        args.held_dir / "public_held1_replies.ids",
        args.held_dir / "public_probe.ids",
    ]
    held_digests: dict[str, str] = {}
    for hf in held_files:
        _assert_no_symlinks(hf)
        if not hf.is_file() or hf.stat().st_size == 0:
            raise RuntimeError(f"Required decontam held-out file missing or empty: {hf}")
        actual_sha = _sha256_file(hf)
        expected_sha = str(pinned_files_sha.get(hf.name) or "")
        if not expected_sha or actual_sha != expected_sha:
            raise RuntimeError(
                f"FAIL-CLOSED: held-out split {hf.name} SHA-256 mismatch vs receipt: "
                f"{actual_sha} != {expected_sha!r}"
            )
        held_digests[hf.name] = actual_sha
    decontam = ExactDecontaminator(held_files)
    if len(decontam.docs) == 0 or len(decontam.index) == 0:
        raise RuntimeError("Decontaminator indexed 0 documents or 0 32-grams — aborting fail-closed!")

    receipt_path = args.out_dir / "PUBLIC_HEAL_PACKS_RECEIPT.json"
    _assert_no_symlinks(receipt_path)
    receipt: dict[str, Any] = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {"packs": {}}
    receipt["decontam_held_sha256"] = held_digests
    receipt["decontam_indexed_docs"] = len(decontam.docs)
    t0 = time.time()

    for pname in wanted:
        pt0 = time.time()
        print(f"\n=== Building public pack: {pname} ===", flush=True)
        if pname == "bf16_short":
            st = build_bf16_short_pack(args.out_dir, args.bf16_short_dir, decontam, tok, seq_len=args.seq_len, seed=args.seed)
        elif pname == "lean_code":
            st = build_lean_code_pack(args.out_dir, args.lean_root, decontam, tok, seq_len=args.seq_len, max_tokens=args.max_lean_tokens, seed=args.seed)
        elif pname == "curated_code":
            st = build_curated_code_pack(args.out_dir, args.cache_dir, decontam, tok, seq_len=args.seq_len, max_tokens=args.max_code_tokens, seed=args.seed)
        elif pname == "curated_prose":
            st = build_curated_prose_pack(
                args.out_dir, args.cache_dir, args.held_dir, args.curated_gutenberg_json, decontam, tok,
                seq_len=args.seq_len, max_tokens=args.max_prose_tokens, max_books=args.max_books, seed=args.seed,
            )
        elif pname == "curated_papers":
            st = build_curated_papers_pack(
                args.out_dir, args.curated_arxiv_json, decontam, tok,
                seq_len=args.seq_len, max_tokens=args.max_papers_tokens, max_papers=args.max_papers, seed=args.seed,
            )
        elif pname == "defensive_nist":
            st = verify_and_stage_nist_pack(args.out_dir, args.nist_pack, decontam)
        else:
            raise AssertionError(pname)
        st["build_wall_s"] = round(time.time() - pt0, 1)
        receipt["packs"][pname] = st
        receipt["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _atomic_write_json(receipt_path, receipt)
        print(
            f"  [{pname}] DONE in {st['build_wall_s']}s: packs={st['packs']:,} real_tokens={st['real_tokens']:,} pad={st.get('pad_pct', 0):.2f}%",
            flush=True,
        )

    print(f"\nALL REQUESTED PACKS DONE in {time.time() - t0:.1f}s -> {receipt_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

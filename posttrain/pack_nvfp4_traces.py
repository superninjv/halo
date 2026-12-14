#!/usr/bin/env python3
"""Fail-Closed Unified 100%-Public Packer for Native `Inkling-2-Mini` NVFP4 Traces.

Ingests verified native `Inkling-2-Mini` NVFP4 trace sources:
  1. OpenRouter NVFP4 endpoints (`Darkbloom`, `Io Net` — strictly rejecting `fp4` endpoints
     such as `PrimeIntellect` and `DeepInfra`), AND
  2. Self-hosted vLLM NVFP4 shards (`api_backend == "hf_jobs_vllm_nvfp4"` pinned to
     `model_revision == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"`).

Packs all clean traces into ONE immutable, single-transaction, crash-durable versioned generation:
  - `public_nvfp4_traces_<short>.pack` (default `seq_len=65536`)
  - `public_nvfp4_traces_<long>.pack`  (default `seq_len=262144`, when >short docs exist)
  - `NVFP4_TRACES_RECEIPT.json`        (per-input, per-queue, per-exclusion, and per-pack SHA-256 digests)
published via `renameat2(RENAME_NOREPLACE)` and bottom-up `fsync` under `fcntl.flock`, switching
`NVFP4_TRACES_ACTIVE_MANIFEST.json` only after the generation directory is durable on disk.

Strict fail-closed invariants:
  - FD-pinned enumeration and single-read ingestion (`O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK` +
    `fstat(S_ISREG)` + global `(dev, ino)` alias registry across ALL input roles: v3 held/probe,
    tokenizer, inventory, approved queues, exclusions, and trace shards).
  - Strict JSON parsing (`parse_constant` rejects `NaN`/`Infinity`, `object_pairs_hook` rejects
    duplicate object keys) on EVERY JSON blob (`tokenizer.json`, `tokenizer_config.json`,
    provenance receipt, inventory, queues, exclusions, and trace JSONLs).
  - Typed public-source allowlist + whole-identity blocklist on structured provenance fields only
    (`source`, `source_id`, `upstream`, `id`, `orig_id`, `bucket`, `dataset`, `source_keys` — never
    free-form task prose): rejects missing/unknown `source`, private rights, conflicting repo
    identities, held-only repos (`CODE_REPOS_HELD_ONLY`: `curl`, `llama_cpp`/`llama.cpp`,
    `tinygrad`), and blocked datasets (`dolly`, `prose_dolly_*`, `databricks_dolly_*`, `ifeval`,
    `books-v2`/`books_v2`, `caselaw`, `slci`, `prose-model/favourites`) with whole-token boundaries.
  - Approved-queue binding (`--approved-queues` required; optional `--queue-sha256` pins &
    `--input-inventory` exact shard set, byte-length, and SHA-256 verification): every accepted
    trace binds to an approved public queue canonical ID & matching `source`, plus validated 64-hex
    `prompt_sha256` and `raw_prompt_sha256` on both sides (waived ONLY for missing legacy OpenRouter
    fields when `--allow-legacy-openrouter-schema` is explicitly passed).
  - Quality & refusal gates:
      * `finish_reason == "stop"` (rejects all `length` truncations & errors)
      * `strip_system_in_pack in (None, False)` and `kind != "defensive_bcd"`
      * valid token IDs (`type(x) is int and 0 <= x < vocab_size`) and non-blank final assistant
        `<|content_text|>` span strictly BEFORE `<|content_model_end_sampling|>` (zero plain-text fallback)
      * `_is_defective_trace` (rejects broken tool token `200049` and stride-4 32-gram repeat > 15%
        heuristic) AND stride-1 8-gram diversity ratio `_uniq8_ratio(a_ids) >= min_uniq8` (computed
        whenever `len(a_ids) >= 8`, enforced policy floor `0.5`)
      * contradictory `refusal_flagged` rejected on both backends AND uniform
        `is_preachy_or_refusal_text` check on extracted final assistant answer
  - Strict fail-closed exclusion indexing (`--exclude-existing`): requires every explicitly named
    target to yield records, and every row to supply a non-empty canonical ID and exact previously
    packed token hash (`token_ids` or `completion_token_ids`, applying `strip_first_system_block`
    when `strip_system_in_pack` is truthy).
  - Exact stride-1, slice-confirmed 32-gram decontamination against pinned `public_long1_v3`
    (84 held/probe docs) both pre-pack (full `prompt + assistant`) and post-pack (every in-memory
    packed row), bound cryptographically to the exact persisted pack files via in-memory SHA-256
    and readback verification from the pinned `pack_dfd`.
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import errno
import fcntl
import hashlib
import json
import math
import os
import random
import re
import secrets
import stat
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import unquote, urlparse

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
)
from build_public_heal_data import (  # noqa: E402
    ALLOWED_NATIVE_MODELS,
    ExactDecontaminator,
    has_private_rights,
    is_preachy_or_refusal_text,
)
from curate_public_v3 import CODE_REPOS_HELD_ONLY  # noqa: E402
from heal.pack_shards import (  # noqa: E402
    CONTENT_TEXT_TOKEN_ID,
    DEFAULT_PAD_TOKEN_ID,
    KIND_TO_CODE,
    SUPPORTED_SEQ_LENS,
    _is_defective_trace,
    classify_trace_kind,
    encode_kind_role,
    pack_documents_ffd,
    strip_first_system_block,
)
from pack_openrouter_traces import (  # noqa: E402
    ALLOWED_NVFP4_PROVIDERS,
    _build_decontam_from_verified_bytes,
    _canonical_base_id,
    _open_dir_nofollow,
    _validate_id_list,
)

os.umask(0o077)

PINNED_INKLING_MINI_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ALLOWED_VLLM_BACKENDS = frozenset({"hf_jobs_vllm_nvfp4"})
MIN_UNIQ8_POLICY_FLOOR = 0.5
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_RENAME_NOREPLACE = 1
_IO_CHUNK = 4 << 20  # 4 MiB streaming write/hash chunks

if _O_NOFOLLOW == 0:
    raise RuntimeError("Platform lacks os.O_NOFOLLOW; refusing fail-open operation")

# Typed public source prefix allowlist (exact normalized prefix before ':' or full source name).
ALLOWED_PUBLIC_SOURCE_PREFIXES: frozenset[str] = frozenset({
    "arxiv",
    "gutenberg",
    "code",
    "public_stat_econometrics",
    "standardebooks",
    "public_rfcs_peps_rustref",
    "public_wave2_stem_specs",
    "nemotron_rlvr1",
    "nemotron_rlvr2",
    "tiger-lab/webinstruct-verified",
    "prompt_openthoughts-114k",
    "nist",
    "spec",
    "ietf_rfc",
})

# Explicit public code/spec git repo allowlist (disjoint from `CODE_REPOS_HELD_ONLY`).
ALLOWED_PUBLIC_CODE_REPOS: frozenset[str] = frozenset({
    "postgresql",
    "sglang",
    "sqlite",
    "cpython",
    "pytorch",
    "linux",
    "lean4",
    "vllm",
    "llvm",
    "triton",
    "numpy",
    "tokio",
    "rust_reference",
    "python_peps",
})


# Explicit canonical aliases from upstream git repository names (`WAVE2_REPOS` / `CURATED_HEAL_REPOS`).
_REPO_CANONICAL_ALIASES: dict[str, str] = {
    "llvm_project": "llvm",
    "postgres": "postgresql",
    "reference": "rust_reference",
    "peps": "python_peps",
}


def _norm_repo_identity(raw: str) -> str:
    s = raw.strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    if "/" in s:
        s = s.split("/", 1)[0]
    s = s.replace("-", "_").replace(".", "_")
    return _REPO_CANONICAL_ALIASES.get(s, s)


HELD_ONLY_CODE_REPOS_NORM: frozenset[str] = frozenset(
    _norm_repo_identity(name) for name, *_ in CODE_REPOS_HELD_ONLY
) | frozenset({"curl", "llama_cpp", "tinygrad"})

if not ALLOWED_PUBLIC_CODE_REPOS.isdisjoint(HELD_ONLY_CODE_REPOS_NORM):
    raise RuntimeError("Configuration bug: ALLOWED_PUBLIC_CODE_REPOS overlaps HELD_ONLY_CODE_REPOS_NORM")

# Whole-token boundaries on EVERY blocked dataset alternative (applied ONLY to structured provenance IDs).
_BLOCKED_DATASET_ID_RE = re.compile(
    r"(?:^|[:/_.\-\s])(?:dolly|ifeval|caselaw|slci|books[-_.]v2|prose[-_.]model[/:\-_.]favourites)(?:$|[:/_.\-\s])",
    re.I,
)
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _is_valid_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and bool(_SHA256_HEX_RE.fullmatch(val))


def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant rejected: {val!r}")


def _reject_dup_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON object key rejected: {k!r}")
        obj[k] = v
    return obj


def _strict_json_loads(raw: str, ctx: str) -> Any:
    try:
        return json.loads(
            raw,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_dup_json_keys,
        )
    except Exception as exc:
        raise RuntimeError(f"Strict JSON parse failure at {ctx}: {exc}") from exc


def _seq_len_tag(seq_len: int) -> str:
    if seq_len % (1024 * 1024) == 0:
        return f"{seq_len // (1024 * 1024)}m"
    if seq_len % 1024 == 0:
        return f"{seq_len // 1024}k"
    return str(seq_len)


def _uniq8_ratio(toks: list[int]) -> float:
    """Compute stride-1 8-gram uniqueness ratio whenever at least one 8-gram exists (`len >= 8`)."""
    if len(toks) < 8:
        return 1.0
    n_grams = len(toks) - 7
    grams = {tuple(toks[i : i + 8]) for i in range(n_grams)}
    return len(grams) / float(n_grams)


def _extract_strict_final_answer_text(
    fast_tok: Tokenizer,
    a_ids: list[int],
    ctrl_ids: dict[str, int],
) -> str | None:
    """Extract ONLY the final `<|content_text|>` span strictly BEFORE `<|content_model_end_sampling|>`.

    Fail-closed:
      - Requires `<|content_model_end_sampling|>` to actually occur in `a_ids`.
      - Resets the captured token buffer on every `<|content_text|>` marker so an empty final
        answer span CANNOT pass on the strength of an earlier non-blank span.
      - Requires the final content section before termination to be `<|content_text|>` (not a
        dangling thought block) with non-blank decoded text (ZERO plain-text fallback).
    """
    text_id = ctrl_ids["text"]
    think_id = ctrl_ids["think"]
    end_msg = ctrl_ids["end_msg"]
    end_samp = ctrl_ids["end_sampling"]

    in_text = False
    saw_end_sampling = False
    last_section: str | None = None
    last_text_span: list[int] = []
    for tk in a_ids:
        if tk == end_samp:
            saw_end_sampling = True
            break
        if tk == end_msg:
            in_text = False
            continue
        if tk == text_id:
            in_text = True
            last_section = "text"
            last_text_span = []
            continue
        if tk == think_id:
            in_text = False
            last_section = "think"
            continue
        if in_text:
            last_text_span.append(tk)

    if not saw_end_sampling or last_section != "text" or not last_text_span:
        return None
    decoded = fast_tok.decode(last_text_span, skip_special_tokens=True)
    if not decoded or not decoded.strip():
        return None
    return decoded


def _read_regular_file_bytes_dirfd_nb(
    dir_fd: int,
    filename: str,
    ctx_label: str,
    *,
    role: str | None = None,
    seen_inodes: dict[tuple[int, int], tuple[str, str]] | None = None,
) -> tuple[bytes, os.stat_result]:
    """Open `filename` inside pinned `dir_fd` with `O_NOFOLLOW | O_NONBLOCK`, assert `S_ISREG`, read once."""
    if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
        raise ValueError(f"Invalid filename {filename!r} for dir_fd read ({ctx_label})")
    fd = os.open(filename, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Refusing non-regular file: {ctx_label}/{filename}")
        if seen_inodes is not None:
            ino_key = (st.st_dev, st.st_ino)
            disp = f"{ctx_label}/{filename}"
            cur_role = role or "file"
            if ino_key in seen_inodes:
                prev_role, prev_path = seen_inodes[ino_key]
                raise RuntimeError(
                    f"Duplicate/aliased inode across {cur_role} ({disp}) and {prev_role} ({prev_path})"
                )
            seen_inodes[ino_key] = (cur_role, disp)
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks), st
    finally:
        os.close(fd)


def _load_verified_v3_and_tokenizer_nb(
    held_dir: Path,
    model_dir: Path,
    *,
    seen_inodes: dict[tuple[int, int], tuple[str, str]],
) -> tuple[ExactDecontaminator, Tokenizer, int, dict[str, str]]:
    """Single-read `O_NOFOLLOW | O_NONBLOCK` verification of pinned v3 held/probe files & tokenizer."""
    held_fd = _open_dir_nofollow(held_dir)
    try:
        sums_bytes, _ = _read_regular_file_bytes_dirfd_nb(
            held_fd, "SHA256SUMS", str(held_dir), role="v3_held", seen_inodes=seen_inodes
        )
        sums_entries: dict[str, str] = {}
        for ln in sums_bytes.decode("utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) == 2:
                sums_entries[parts[1]] = parts[0]

        verified_v3: dict[str, str] = {}
        blobs: dict[str, bytes] = {}
        for fn, pinned_sha in EXPECTED_V3_SHAS.items():
            if sums_entries.get(fn) != pinned_sha:
                raise RuntimeError(
                    f"v3 SHA256SUMS mismatch for {fn}: expected {pinned_sha}, got {sums_entries.get(fn)!r}"
                )
            raw, _ = _read_regular_file_bytes_dirfd_nb(
                held_fd, fn, str(held_dir), role="v3_held", seen_inodes=seen_inodes
            )
            actual = hashlib.sha256(raw).hexdigest()
            if actual != pinned_sha:
                raise RuntimeError(f"v3 digest mismatch for {fn}: expected {pinned_sha}, got {actual}")
            verified_v3[fn] = actual
            blobs[fn] = raw
    finally:
        os.close(held_fd)

    rdata = _strict_json_loads(
        blobs["DATASET_PROVENANCE_RECEIPT.json"].decode("utf-8"),
        f"{held_dir}/DATASET_PROVENANCE_RECEIPT.json",
    )
    tok_meta = rdata.get("tokenizer") or {}
    raw_vs = tok_meta.get("vocab_size")
    if type(raw_vs) is not int or raw_vs <= 0:
        raise RuntimeError("Invalid vocab_size in v3 provenance receipt")
    vocab_size = raw_vs

    model_fd = _open_dir_nofollow(model_dir)
    try:
        tok_blobs: dict[str, bytes] = {}
        for fname in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
            exp = tok_meta.get(f"{fname}_sha256")
            if not exp:
                raise RuntimeError(f"v3 provenance receipt missing {fname}_sha256")
            raw, _ = _read_regular_file_bytes_dirfd_nb(
                model_fd, fname, str(model_dir), role="tokenizer", seen_inodes=seen_inodes
            )
            actual = hashlib.sha256(raw).hexdigest()
            if actual != exp:
                raise RuntimeError(f"Tokenizer artifact hash mismatch for {fname}: expected {exp}, got {actual}")
            tok_blobs[fname] = raw
    finally:
        os.close(model_fd)

    # Strict-JSON validate both verified tokenizer JSON blobs (reject duplicate keys / NaN / Infinity).
    tok_json_str = tok_blobs["tokenizer.json"].decode("utf-8")
    tok_cfg_str = tok_blobs["tokenizer_config.json"].decode("utf-8")
    _strict_json_loads(tok_json_str, f"{model_dir}/tokenizer.json")
    _strict_json_loads(tok_cfg_str, f"{model_dir}/tokenizer_config.json")

    fast_tok = Tokenizer.from_str(tok_json_str)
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


def _resolve_ctrl_ids(fast_tok: Tokenizer) -> dict[str, int]:
    text_id = fast_tok.token_to_id("<|content_text|>")
    think_id = fast_tok.token_to_id("<|content_thinking|>")
    if think_id is None:
        think_id = fast_tok.token_to_id("<|content_thought|>")
    end_msg = fast_tok.token_to_id("<|end_message|>")
    end_sampling = fast_tok.token_to_id("<|content_model_end_sampling|>")
    ctrl = {
        "text": text_id,
        "think": think_id,
        "end_msg": end_msg,
        "end_sampling": end_sampling,
    }
    missing = [k for k, v in ctrl.items() if type(v) is not int]
    if missing:
        raise RuntimeError(f"Tokenizer missing required control token IDs: {missing}")
    if ctrl["text"] != CONTENT_TEXT_TOKEN_ID:
        raise RuntimeError(f"Tokenizer <|content_text|>={ctrl['text']} != expected {CONTENT_TEXT_TOKEN_ID}")
    return {k: int(v) for k, v in ctrl.items()}  # type: ignore[arg-type]


def _iter_pinned_jsonl_files(
    targets: list[Path],
    *,
    role: str,
    seen_inodes: dict[tuple[int, int], tuple[str, str]],
) -> Iterator[tuple[str, bytes, str, os.stat_result]]:
    """FD-pinned deterministic enumeration & single-read ingestion of `.jsonl` regular files.

    Rejects symlinks (`O_NOFOLLOW`), non-regular entries (FIFOs/sockets/devices via `O_NONBLOCK` +
    `fstat(S_ISREG)`), unexpected non-`.jsonl` files, empty files, and cross-role/duplicate inode aliases.
    Each opened child FD has a single cleanup owner so exceptions never cause double-close.
    """

    def _walk_dfd(dfd: int, display_dir: Path) -> Iterator[tuple[str, bytes, str, os.stat_result]]:
        names = sorted(os.listdir(dfd))
        sub_dirs: list[tuple[str, int]] = []
        reg_files: list[str] = []
        try:
            for name in names:
                try:
                    sub_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=dfd)
                except OSError as exc:
                    if exc.errno == errno.ENOTDIR:
                        reg_files.append(name)
                        continue
                    if exc.errno == errno.ELOOP:
                        raise RuntimeError(f"Refusing symlink inside {role} directory: {display_dir / name}") from exc
                    raise
                else:
                    sub_dirs.append((name, sub_fd))

            for name in reg_files:
                if not name.endswith(".jsonl"):
                    raise RuntimeError(f"Unexpected non-.jsonl entry inside {role} directory: {display_dir / name}")
                raw, st = _read_regular_file_bytes_dirfd_nb(
                    dfd, name, str(display_dir), role=role, seen_inodes=seen_inodes
                )
                if not raw:
                    raise RuntimeError(f"Refusing empty .jsonl file in {role}: {display_dir / name}")
                yield str(display_dir / name), raw, hashlib.sha256(raw).hexdigest(), st

            while sub_dirs:
                name, sub_fd = sub_dirs.pop(0)
                try:
                    yield from _walk_dfd(sub_fd, display_dir / name)
                finally:
                    os.close(sub_fd)
        finally:
            while sub_dirs:
                _, rem_fd = sub_dirs.pop()
                os.close(rem_fd)

    for raw_target in targets:
        abs_p = raw_target if raw_target.is_absolute() else (Path.cwd() / raw_target)
        parts = [p for p in abs_p.parts if p not in ("", "/")]
        if not parts or any(p in (".", "..") for p in parts):
            raise ValueError(f"Refusing unsafe/relative-dot path in {role}: {raw_target}")

        parent_dfd = _open_dir_nofollow(abs_p.parent)
        try:
            leaf = abs_p.name
            try:
                leaf_dfd = os.open(leaf, os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=parent_dfd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise RuntimeError(f"Refusing symlink target in {role}: {abs_p}") from exc
                if exc.errno != errno.ENOTDIR:
                    raise
                if not leaf.endswith(".jsonl"):
                    raise RuntimeError(f"Refusing non-.jsonl target file in {role}: {abs_p}")
                raw, st = _read_regular_file_bytes_dirfd_nb(
                    parent_dfd, leaf, str(abs_p.parent), role=role, seen_inodes=seen_inodes
                )
                if not raw:
                    raise RuntimeError(f"Refusing empty .jsonl target file in {role}: {abs_p}")
                yield str(abs_p), raw, hashlib.sha256(raw).hexdigest(), st
            else:
                try:
                    yield from _walk_dfd(leaf_dfd, abs_p)
                finally:
                    os.close(leaf_dfd)
        finally:
            os.close(parent_dfd)


def _extract_repo_identity_from_typed_field(val: str) -> str | None:
    """Extract normalized repo identity from typed prefixes (`code:`, `code_`, `git:` excluding `git://` URLs)."""
    s = val.strip()
    low = s.lower()
    if low.startswith("code:"):
        rest = s[5:].strip()
        return _norm_repo_identity(rest.split(":", 1)[0]) if rest else None
    if low.startswith("code_"):
        rest = s[5:].strip()
        return _norm_repo_identity(rest.split(":", 1)[0]) if rest else None
    if low.startswith("git:") and not low.startswith("git://"):
        rest = s[4:].strip()
        return _norm_repo_identity(rest.split("/", 1)[0].split(":", 1)[0]) if rest else None
    return None


_SCP_GIT_RE = re.compile(r"^(?:[^/\s@]+@[^/\s:]+|[^/\s:]+\.[^/\s:]+):(.+)$")


def _unquote_bounded(s: str, max_rounds: int = 3) -> str:
    cur = s
    for _ in range(max_rounds):
        nxt = unquote(cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


def _extract_repo_identity_from_upstream(val: str) -> str | None:
    """Extract normalized canonical repo identity from a repo URL, SCP git path, `owner/repo`, or plain name."""
    s = val.strip()
    if not s:
        return None
    r_typed = _extract_repo_identity_from_typed_field(s)
    if r_typed is not None:
        return r_typed
    parsed = urlparse(s)
    raw_path = parsed.path.strip()
    if not raw_path:
        return None
    if parsed.scheme in ("http", "https", "ssh", "git") or parsed.netloc:
        path_str = _unquote_bounded(raw_path).strip()
        path_parts = [p for p in path_str.split("/") if p]
    else:
        path_str = _unquote_bounded(raw_path).strip()
        m_scp = _SCP_GIT_RE.match(path_str)
        if m_scp:
            path_str = m_scp.group(1).strip()
        if "/" in path_str:
            path_parts = [p for p in path_str.split("/") if p]
            if len(path_parts) >= 3 and "." in path_parts[0] and ":" not in path_parts[0]:
                path_parts = path_parts[1:]
        elif " " not in path_str:
            return _norm_repo_identity(path_str)
        else:
            return None
    for seg in path_parts:
        rn = _norm_repo_identity(seg)
        if rn in HELD_ONLY_CODE_REPOS_NORM:
            return rn
    if len(path_parts) >= 2:
        return _norm_repo_identity(path_parts[1])
    if path_parts:
        return _norm_repo_identity(path_parts[0])
    return None


def _check_public_source_provenance(rec: dict[str, Any]) -> str | None:
    """Return rejection reason if provenance is unknown/private/held-only/blocked/conflicting, else None."""
    if has_private_rights(rec):
        return "private_rights"

    src = rec.get("source")
    if not isinstance(src, str) or not src.strip():
        return "missing_source"
    src_s = src.strip()
    src_low = src_s.lower()

    # Check ONLY structured provenance identifier fields (NEVER free-form `task` prose).
    structured_ids: list[str] = [src_s]
    for k in ("id", "orig_id", "source_id", "upstream", "bucket", "dataset"):
        v = rec.get(k)
        if v is not None:
            if not isinstance(v, str):
                return f"non_string_{k}"
            structured_ids.append(v.strip())
    skeys = rec.get("source_keys")
    if skeys is not None:
        if not isinstance(skeys, list) or not all(isinstance(x, str) for x in skeys):
            return "invalid_source_keys"
        structured_ids.extend(x.strip() for x in skeys)

    prov_obj = rec.get("provenance")
    if prov_obj is not None:
        if not isinstance(prov_obj, dict):
            return "invalid_provenance_obj"
        for pk in ("source", "source_id", "repo", "upstream", "dataset", "bucket"):
            pv = prov_obj.get(pk)
            if pv is not None:
                if not isinstance(pv, str):
                    return f"non_string_provenance_{pk}"
                structured_ids.append(pv.strip())

    for tok in structured_ids:
        if _BLOCKED_DATASET_ID_RE.search(tok):
            return "blocked_dataset"

    # Typed `source` prefix check (must be in explicit public allowlist).
    if src_low.startswith("code_"):
        prefix = "code"
        src_repo = _extract_repo_identity_from_typed_field(src_s)
    elif ":" in src_low:
        prefix = src_low.split(":", 1)[0]
        src_repo = _extract_repo_identity_from_typed_field(src_s) if prefix in ("code", "git") else None
    else:
        prefix = src_low
        src_repo = None

    if prefix not in ALLOWED_PUBLIC_SOURCE_PREFIXES:
        return "unknown_source_prefix"

    observed_repos: set[str] = set()
    if prefix == "code":
        if not src_repo or src_repo in HELD_ONLY_CODE_REPOS_NORM or src_repo not in ALLOWED_PUBLIC_CODE_REPOS:
            return "blocked_or_unknown_code_repo"
        observed_repos.add(src_repo)

    def _check_source_id_field(val: str, label: str) -> str | None:
        s = val.strip()
        if not s:
            return None
        r_typed = _extract_repo_identity_from_typed_field(s)
        if r_typed is not None:
            if r_typed in HELD_ONLY_CODE_REPOS_NORM or r_typed not in ALLOWED_PUBLIC_CODE_REPOS:
                return f"blocked_or_unknown_repo_in_{label}"
            observed_repos.add(r_typed)
            return None
        # Also catch URLs (`https://github.com/tinygrad/tinygrad`), `owner/repo`, and plain repo names (`tinygrad`, `llama.cpp`).
        r_up = _extract_repo_identity_from_upstream(s)
        if r_up is not None:
            if r_up in HELD_ONLY_CODE_REPOS_NORM:
                return f"held_only_repo_in_{label}"
            if prefix == "code":
                if r_up not in ALLOWED_PUBLIC_CODE_REPOS:
                    return f"unknown_code_repo_in_{label}"
                observed_repos.add(r_up)
        return None

    def _check_upstream_field(val: str, label: str) -> str | None:
        s = val.strip()
        if not s:
            return None
        up_repo = _extract_repo_identity_from_upstream(s)
        if up_repo is not None:
            if up_repo in HELD_ONLY_CODE_REPOS_NORM:
                return f"held_only_repo_in_{label}"
            if prefix == "code":
                if up_repo not in ALLOWED_PUBLIC_CODE_REPOS:
                    return f"unknown_code_repo_in_{label}"
                observed_repos.add(up_repo)
        return None

    # Validate top-level `source_id`, `id`, `orig_id`, `upstream`, and nested `provenance.{source_id,repo,upstream}`.
    if isinstance(rec.get("source_id"), str):
        err = _check_source_id_field(rec["source_id"], "source_id")
        if err is not None:
            return err

    for k in ("id", "orig_id"):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            s = v.strip()
            r0 = _extract_repo_identity_from_typed_field(s)
            if r0 is not None:
                if r0 in HELD_ONLY_CODE_REPOS_NORM or r0 not in ALLOWED_PUBLIC_CODE_REPOS:
                    return f"blocked_or_unknown_repo_in_{k}"
                observed_repos.add(r0)
            if ":" in s:
                parts = s.split(":")
                if len(parts) >= 2 and ("code" in parts[0].lower()):
                    is_nemotron_pycode = (
                        parts[0].lower() == "var_pycode"
                        and prefix in ("nemotron_rlvr1", "nemotron_rlvr2")
                        and src_low == f"{prefix}:comp_python"
                        and parts[1].lower().startswith(f"{prefix}_")
                    )
                    if not is_nemotron_pycode:
                        id_repo = _norm_repo_identity(parts[1])
                        if id_repo in HELD_ONLY_CODE_REPOS_NORM or id_repo not in ALLOWED_PUBLIC_CODE_REPOS:
                            return f"blocked_or_unknown_repo_in_{k}"
                        observed_repos.add(id_repo)

    if isinstance(rec.get("upstream"), str):
        err = _check_upstream_field(rec["upstream"], "upstream")
        if err is not None:
            return err

    if isinstance(prov_obj, dict):
        if isinstance(prov_obj.get("source"), str):
            err = _check_source_id_field(prov_obj["source"], "provenance_source")
            if err is not None:
                return err
        if isinstance(prov_obj.get("source_id"), str):
            err = _check_source_id_field(prov_obj["source_id"], "provenance_source_id")
            if err is not None:
                return err
        if isinstance(prov_obj.get("repo"), str) and prov_obj["repo"].strip():
            pr = _norm_repo_identity(prov_obj["repo"])
            if pr in HELD_ONLY_CODE_REPOS_NORM:
                return "held_only_repo_in_provenance_repo"
            if prefix == "code":
                if pr not in ALLOWED_PUBLIC_CODE_REPOS:
                    return "unknown_code_repo_in_provenance_repo"
                observed_repos.add(pr)
        if isinstance(prov_obj.get("upstream"), str):
            err = _check_upstream_field(prov_obj["upstream"], "provenance_upstream")
            if err is not None:
                return err

    if isinstance(skeys, list):
        for sk in skeys:
            r_norm = _extract_repo_identity_from_typed_field(sk)
            if r_norm is not None:
                if r_norm in HELD_ONLY_CODE_REPOS_NORM or r_norm not in ALLOWED_PUBLIC_CODE_REPOS:
                    return "blocked_or_unknown_source_key_repo"
                observed_repos.add(r_norm)

    # Reject conflicting repo identities (e.g., allowed `source=code:linux` paired with `source_id=code_vllm` or non-code source with code repo!).
    if src_repo is not None and any(r != src_repo for r in observed_repos):
        return "conflicting_repo_identity"
    if prefix != "code" and observed_repos and any(r in HELD_ONLY_CODE_REPOS_NORM for r in observed_repos):
        return "held_only_repo_in_noncode"
    if len(observed_repos) > 1:
        return "conflicting_repo_identity"

    return None


def _load_approved_queues(
    queue_targets: list[Path],
    *,
    pinned_queue_shas: dict[str, str],
    seen_inodes: dict[tuple[int, int], tuple[str, str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load approved 100%-public prompt queues, binding each allowed canonical ID to its source & prompt hashes."""
    approved: dict[str, dict[str, Any]] = {}
    queue_shas: dict[str, str] = {}
    stats = collections.Counter()
    matched_pins: set[str] = set()

    for disp, raw_bytes, sha_hex, _ in _iter_pinned_jsonl_files(
        queue_targets, role="approved_queue", seen_inodes=seen_inodes
    ):
        queue_shas[disp] = sha_hex
        name_key = Path(disp).name
        if disp in pinned_queue_shas:
            if pinned_queue_shas[disp] != sha_hex:
                raise RuntimeError(f"Queue SHA-256 pin mismatch for {disp}: expected {pinned_queue_shas[disp]}, got {sha_hex}")
            matched_pins.add(disp)
        elif name_key in pinned_queue_shas:
            if pinned_queue_shas[name_key] != sha_hex:
                raise RuntimeError(
                    f"Queue SHA-256 pin mismatch for {disp}: expected {pinned_queue_shas[name_key]}, got {sha_hex}"
                )
            matched_pins.add(name_key)

        row_count = 0
        for lineno, ln in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            rec = _strict_json_loads(ln, f"{disp}:{lineno}")
            if not isinstance(rec, dict):
                raise RuntimeError(f"Non-object JSON line in approved queue {disp}:{lineno}")
            row_count += 1
            stats["queue_rows_total"] += 1

            rid = rec.get("id")
            if not isinstance(rid, str) or not rid.strip():
                raise RuntimeError(f"Missing/invalid id in approved queue {disp}:{lineno}")
            base_id = _canonical_base_id(rid.strip())
            if not base_id:
                raise RuntimeError(f"Empty canonical id ({rid!r}) in approved queue {disp}:{lineno}")

            # Skip blocked/held-only rows (e.g. legacy Wave 1 llama_cpp/tinygrad) so they can NEVER be approved.
            prov_err = _check_public_source_provenance(rec)
            if prov_err is not None:
                stats[f"queue_rows_skipped_{prov_err}"] += 1
                continue

            if rec.get("strip_system_in_pack") not in (None, False):
                stats["queue_rows_skipped_strip_system"] += 1
                continue
            if str(rec.get("kind") or "generated").strip().lower() == "defensive_bcd":
                stats["queue_rows_skipped_bcd"] += 1
                continue

            if "prompt_sha256" in rec:
                q_psha = rec["prompt_sha256"]
                if not _is_valid_sha256_hex(q_psha):
                    raise RuntimeError(f"Malformed/null prompt_sha256 in approved queue {disp}:{lineno}")
            else:
                q_psha = None
            if "raw_prompt_sha256" in rec:
                q_rpsha = rec["raw_prompt_sha256"]
                if not _is_valid_sha256_hex(q_rpsha):
                    raise RuntimeError(f"Malformed/null raw_prompt_sha256 in approved queue {disp}:{lineno}")
            else:
                q_rpsha = None

            entry = {
                "source": str(rec["source"]).strip(),
                "prompt_sha256": q_psha,
                "raw_prompt_sha256": q_rpsha,
            }
            if base_id in approved and approved[base_id] != entry:
                raise RuntimeError(f"Conflicting approved-queue definition for {base_id!r} at {disp}:{lineno}")
            approved[base_id] = entry
            stats["queue_rows_approved"] += 1

        if row_count == 0:
            raise RuntimeError(f"Approved queue file contained zero records: {disp}")

    unmatched_pins = sorted(set(pinned_queue_shas.keys()) - matched_pins)
    if unmatched_pins:
        raise RuntimeError(f"--queue-sha256 pin(s) did not match any loaded queue: {unmatched_pins}")
    if not approved:
        raise RuntimeError("No approved public queue rows loaded")

    return approved, {"queues_sha256": queue_shas, "queue_stats": dict(stats)}


def _index_exclusions(
    exclude_targets: list[Path],
    *,
    vocab_size: int,
    seen_inodes: dict[tuple[int, int], tuple[str, str]],
    seen_base_ids: set[str],
    seen_doc_hashes: set[str],
) -> dict[str, Any]:
    """Fail-closed indexing of already-packed JSONL files: every explicit target & row MUST index cleanly."""
    shas: dict[str, str] = {}
    indexed_rows = 0
    file_count = 0

    for target in exclude_targets:
        target_files = 0
        target_rows = 0
        for disp, raw_bytes, sha_hex, _ in _iter_pinned_jsonl_files(
            [target], role="exclude_existing", seen_inodes=seen_inodes
        ):
            target_files += 1
            file_count += 1
            shas[disp] = sha_hex
            file_rows = 0
            for lineno, ln in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
                if not ln.strip():
                    continue
                rec = _strict_json_loads(ln, f"{disp}:{lineno}")
                if not isinstance(rec, dict):
                    raise RuntimeError(f"Non-object JSON line in --exclude-existing at {disp}:{lineno}")
                rid = rec.get("id")
                if not isinstance(rid, str) or not rid.strip():
                    raise RuntimeError(f"Missing/invalid string id in --exclude-existing at {disp}:{lineno}")
                base_id = _canonical_base_id(rid.strip())
                if not base_id:
                    raise RuntimeError(f"Empty canonical id ({rid!r}) in --exclude-existing at {disp}:{lineno}")

                p_ids = rec.get("prompt_token_ids")
                has_t = "token_ids" in rec
                has_c = "completion_token_ids" in rec
                if not (has_t ^ has_c):
                    raise RuntimeError(
                        f"Expected exactly one of token_ids / completion_token_ids in --exclude-existing at {disp}:{lineno}"
                    )
                a_ids = rec["token_ids"] if has_t else rec["completion_token_ids"]
                if not _validate_id_list(p_ids, vocab_size) or not _validate_id_list(a_ids, vocab_size):
                    raise RuntimeError(f"Invalid prompt/assistant token_ids in --exclude-existing at {disp}:{lineno}")

                seen_base_ids.add(base_id)
                raw_full_hash = hashlib.sha256(np.asarray(p_ids + a_ids, dtype=np.uint32).tobytes()).hexdigest()
                seen_doc_hashes.add(raw_full_hash)
                if rec.get("strip_system_in_pack"):
                    stripped_p = strip_first_system_block(p_ids)
                    stripped_hash = hashlib.sha256(
                        np.asarray(stripped_p + a_ids, dtype=np.uint32).tobytes()
                    ).hexdigest()
                    seen_doc_hashes.add(stripped_hash)

                file_rows += 1
                target_rows += 1
                indexed_rows += 1

            if file_rows == 0:
                raise RuntimeError(f"--exclude-existing file contained zero records: {disp}")

        if target_files == 0 or target_rows == 0:
            raise RuntimeError(f"--exclude-existing target yielded zero files/records: {target}")

    return {"exclude_files_sha256": shas, "indexed_files": file_count, "indexed_rows": indexed_rows}


def _load_input_inventory(
    inv_path: Path,
    *,
    seen_inodes: dict[tuple[int, int], tuple[str, str]],
) -> dict[str, dict[str, Any]]:
    """Load optional trusted input shard inventory `{path: {'size': int, 'sha256': hex}}`."""
    abs_p = inv_path if inv_path.is_absolute() else (Path.cwd() / inv_path)
    parts = [p for p in abs_p.parts if p not in ("", "/")]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Refusing unsafe/relative-dot --input-inventory path: {inv_path}")
    parent_dfd = _open_dir_nofollow(abs_p.parent)
    try:
        raw, _ = _read_regular_file_bytes_dirfd_nb(
            parent_dfd, abs_p.name, str(abs_p.parent), role="input_inventory", seen_inodes=seen_inodes
        )
    finally:
        os.close(parent_dfd)
    obj = _strict_json_loads(raw.decode("utf-8"), str(abs_p))
    if not isinstance(obj, dict) or not obj:
        raise RuntimeError(f"Invalid/empty --input-inventory JSON object: {abs_p}")
    out: dict[str, dict[str, Any]] = {}
    for k, v in obj.items():
        if not isinstance(k, str) or not isinstance(v, dict):
            raise RuntimeError(f"Invalid inventory entry {k!r} in {abs_p}")
        sz = v.get("size")
        sha = v.get("sha256")
        if type(sz) is not int or sz <= 0 or not _is_valid_sha256_hex(sha):
            raise RuntimeError(f"Invalid size/sha256 in inventory for {k!r}")
        out[k] = {"size": sz, "sha256": sha}
    return out


def _check_nvfp4_provenance(
    rec: dict[str, Any],
    *,
    allow_legacy_openrouter_schema: bool,
) -> tuple[str | None, str | None]:
    """Return `(provenance_tag, reject_reason)`. Exactly one is non-None."""
    api_backend = rec.get("api_backend")
    provider = rec.get("openrouter_provider")

    if isinstance(provider, str) and provider.strip() in ALLOWED_NVFP4_PROVIDERS:
        if api_backend == "openrouter":
            pass
        elif allow_legacy_openrouter_schema and "api_backend" not in rec:
            pass
        else:
            return None, "drop_untrusted_provenance"
        if rec.get("refusal_flagged") is not False:
            return None, "drop_refusal_flagged"
        return f"openrouter:{provider.strip()}", None

    if api_backend in ALLOWED_VLLM_BACKENDS:
        if provider is not None:
            return None, "drop_untrusted_provenance"
        if rec.get("model_revision") != PINNED_INKLING_MINI_REVISION:
            return None, "drop_untrusted_provenance"
        if rec.get("refusal_flagged") not in (None, False):
            return None, "drop_refusal_flagged"
        return "vllm_nvfp4", None

    return None, "drop_untrusted_provenance"


def _assert_trusted_dir_stat(st: os.stat_result, label: str, my_euid: int) -> None:
    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Expected directory at {label}")
    if st.st_uid not in (0, my_euid):
        raise RuntimeError(f"Untrusted owner uid={st.st_uid} on directory {label} (expected 0 or {my_euid})")
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise RuntimeError(f"Refusing group- or world-writable directory in output ancestry: {label}")


def _open_trusted_output_dir(out_dir: Path) -> tuple[int, Path]:
    """Walk from `/` via `O_DIRECTORY | O_NOFOLLOW`, reject group/world-write ancestry, create leaves safely."""
    abs_p = out_dir if out_dir.is_absolute() else (Path.cwd() / out_dir)
    parts = [p for p in abs_p.parts if p not in ("", "/")]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Refusing unsafe/relative-dot --out-dir: {out_dir}")

    my_euid = os.geteuid()
    flags = os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW
    cur_fd = os.open("/", flags)
    cur_path = Path("/")
    try:
        _assert_trusted_dir_stat(os.fstat(cur_fd), "/", my_euid)
        for comp in parts:
            cur_path = cur_path / comp
            try:
                nxt_fd = os.open(comp, flags, dir_fd=cur_fd)
            except FileNotFoundError:
                os.mkdir(comp, 0o700, dir_fd=cur_fd)
                os.fsync(cur_fd)
                nxt_fd = os.open(comp, flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
            _assert_trusted_dir_stat(os.fstat(cur_fd), str(cur_path), my_euid)
        return cur_fd, abs_p
    except BaseException:
        os.close(cur_fd)
        raise


def _rename_noreplace_dirfd(src_dfd: int, src_name: str, dst_dfd: int, dst_name: str) -> None:
    """Atomically rename `src_name` -> `dst_name` with Linux `renameat2(RENAME_NOREPLACE)`."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    libc.renameat2.restype = ctypes.c_int
    rc = libc.renameat2(src_dfd, os.fsencode(src_name), dst_dfd, os.fsencode(dst_name), _RENAME_NOREPLACE)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), src_name, None, dst_name)


def _unlink_tree_dirfd(parent_dfd: int, name: str) -> None:
    """FD-pinned recursive removal of a directory owned by this run inside `parent_dfd` (zero path resolution)."""
    sub_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=parent_dfd)
    try:
        for child in os.listdir(sub_fd):
            try:
                os.unlink(child, dir_fd=sub_fd)
            except IsADirectoryError:
                _unlink_tree_dirfd(sub_fd, child)
    finally:
        os.close(sub_fd)
    os.rmdir(name, dir_fd=parent_dfd)


def _write_exclusive_fsync_verify(
    dir_fd: int,
    filename: str,
    view: memoryview,
    *,
    on_created: Callable[[], None] | None = None,
) -> tuple[str, int]:
    """Create `filename` exclusively inside `dir_fd`, write+fsync all bytes, and verify persisted SHA-256 readback."""
    byte_view = view.cast("B")
    total_len = len(byte_view)

    in_mem_hash = hashlib.sha256()
    for off in range(0, total_len, _IO_CHUNK):
        in_mem_hash.update(byte_view[off : off + _IO_CHUNK])
    expected_sha = in_mem_hash.hexdigest()

    wfd = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW, 0o600, dir_fd=dir_fd)
    try:
        if on_created is not None:
            on_created()
        written = 0
        while written < total_len:
            chunk = byte_view[written : written + _IO_CHUNK]
            n = os.write(wfd, chunk)
            if n <= 0:
                raise OSError(f"Short/zero write while persisting {filename}")
            written += n
        os.fsync(wfd)
        st = os.fstat(wfd)
        if not stat.S_ISREG(st.st_mode) or st.st_size != total_len:
            raise RuntimeError(f"Persisted size/type mismatch on {filename}: size={st.st_size}, expected={total_len}")
    finally:
        os.close(wfd)

    # Read-back verification from the exact pinned dir_fd (binds persisted file to audited in-memory bytes).
    rfd = os.open(filename, os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK, dir_fd=dir_fd)
    try:
        rst = os.fstat(rfd)
        if not stat.S_ISREG(rst.st_mode) or rst.st_size != total_len:
            raise RuntimeError(f"Read-back size/type mismatch on {filename}")
        disk_hash = hashlib.sha256()
        while True:
            buf = os.read(rfd, _IO_CHUNK)
            if not buf:
                break
            disk_hash.update(buf)
        if disk_hash.hexdigest() != expected_sha:
            raise RuntimeError(f"Read-back SHA-256 mismatch on {filename}")
    finally:
        os.close(rfd)

    return expected_sha, total_len


def _str_mentions_gen(val: str, gen_tag: str) -> bool:
    parts = [p for p in re.split(r"[/\\]+", val.strip()) if p]
    return val.strip() == gen_tag or gen_tag in parts or gen_tag in val


def _obj_mentions_gen(obj: Any, gen_tag: str) -> bool:
    if isinstance(obj, str):
        return _str_mentions_gen(obj, gen_tag)
    if isinstance(obj, dict):
        return any(_obj_mentions_gen(k, gen_tag) or _obj_mentions_gen(v, gen_tag) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_obj_mentions_gen(x, gen_tag) for x in obj)
    return False


def _manifest_proves_gen_unreferenced(out_dfd: int, gen_tag: str) -> bool:
    """Return True ONLY when `NVFP4_TRACES_ACTIVE_MANIFEST.json` is consistent, names another active gen,
    and ZERO fields (`generation_dir_rel`, `receipt_path_rel`, `packs.*.pack_dir_rel`, or any nested value)
    reference `gen_tag`. Preserve `gen_tag` on ANY inconsistency or uncertainty!"""
    try:
        raw, _ = _read_regular_file_bytes_dirfd_nb(
            out_dfd, "NVFP4_TRACES_ACTIVE_MANIFEST.json", "<out_dfd>"
        )
        obj = _strict_json_loads(raw.decode("utf-8"), "NVFP4_TRACES_ACTIVE_MANIFEST.json")
    except Exception:
        return False
    if not isinstance(obj, dict):
        return False
    active = obj.get("active_generation")
    gen_dir_rel = obj.get("generation_dir_rel")
    receipt_rel = obj.get("receipt_path_rel")
    packs = obj.get("packs")
    if not (isinstance(active, str) and active.strip() and active != gen_tag):
        return False
    if not (isinstance(gen_dir_rel, str) and gen_dir_rel.strip() and gen_dir_rel == active):
        return False
    if not (isinstance(receipt_rel, str) and receipt_rel.startswith(f"{active}/")):
        return False
    if not isinstance(packs, dict) or not packs:
        return False
    for pmeta in packs.values():
        if not isinstance(pmeta, dict):
            return False
        pdir = pmeta.get("pack_dir_rel")
        if not (isinstance(pdir, str) and pdir.startswith(f"{active}/")):
            return False
    if _obj_mentions_gen(obj, gen_tag):
        return False
    return True


def _stage_verified_pack_dirfd(
    *,
    docs: list[tuple[list[int], list[int]]],
    seq_len: int,
    stage_dfd: int,
    pack_dirname: str,
    decontam: ExactDecontaminator,
    seed: int,
    min_uniq8: float,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Pack FFD arrays, verify 0 post-pack 32-gram overlaps, persist FD-pinned with fsync & readback digests."""
    if not docs:
        raise RuntimeError(f"Refusing to stage empty pack {pack_dirname}")

    rng = random.Random(int(seed))
    shuffled = list(docs)
    rng.shuffle(shuffled)

    inp, lbl, pos, kr, pack_stats = pack_documents_ffd(
        shuffled,
        seq_len=seq_len,
        pad_token_id=DEFAULT_PAD_TOKEN_ID,
    )

    # Mandatory post-pack exact stride-1, slice-confirmed 32-gram verification across EVERY in-memory packed row!
    overlaps = 0
    for r_idx in range(int(inp.shape[0])):
        if decontam.is_contaminated(inp[r_idx].tolist()):
            overlaps += 1
    if overlaps != 0:
        raise RuntimeError(f"POST-PACK DECONTAM FAILURE on {pack_dirname}: {overlaps} overlapping rows!")

    stats = dict(pack_stats)
    stats["source_policy"] = "100pct_public_native_inkling2_mini_nvfp4_stop_uniq8_zero_held_repo"
    stats["allowed_openrouter_providers"] = sorted(ALLOWED_NVFP4_PROVIDERS)
    stats["allowed_vllm_backends"] = sorted(ALLOWED_VLLM_BACKENDS)
    stats["pinned_vllm_model_revision"] = PINNED_INKLING_MINI_REVISION
    stats["required_finish_reason"] = "stop"
    stats["min_uniq8"] = float(min_uniq8)
    stats["verified_post_pack_overlaps"] = 0

    os.mkdir(pack_dirname, 0o700, dir_fd=stage_dfd)
    pack_dfd = os.open(pack_dirname, os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW, dir_fd=stage_dfd)
    try:
        file_meta: dict[str, dict[str, Any]] = {}
        for fname, arr in (
            ("input_ids.u32", np.ascontiguousarray(inp, dtype=np.uint32)),
            ("labels.i32", np.ascontiguousarray(lbl, dtype=np.int32)),
            ("position_ids.i32", np.ascontiguousarray(pos, dtype=np.int32)),
            ("kind_role.u8", np.ascontiguousarray(kr, dtype=np.uint8)),
        ):
            sha, nbytes = _write_exclusive_fsync_verify(pack_dfd, fname, memoryview(arr))
            file_meta[fname] = {"sha256": sha, "bytes": nbytes}

        manifest_bytes = (json.dumps(stats, indent=2) + "\n").encode("utf-8")
        m_sha, m_bytes = _write_exclusive_fsync_verify(pack_dfd, "manifest.json", memoryview(manifest_bytes))
        file_meta["manifest.json"] = {"sha256": m_sha, "bytes": m_bytes}
        os.fsync(pack_dfd)
    finally:
        os.close(pack_dfd)

    return stats, file_meta


def _parse_queue_sha_pins(pins: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pins:
        if "=" not in item:
            raise ValueError(f"Invalid --queue-sha256 format (expected PATH_OR_NAME=HEX): {item!r}")
        k, v = item.split("=", 1)
        k = k.strip()
        v = v.strip().lower()
        if not k or not _is_valid_sha256_hex(v):
            raise ValueError(f"Invalid --queue-sha256 entry: {item!r}")
        if k in out:
            raise ValueError(f"Duplicate --queue-sha256 key: {k!r}")
        out[k] = v
    return out


def _paths_overlap_static(a: Path, b: Path) -> bool:
    ar = a if a.is_absolute() else (Path.cwd() / a)
    br = b if b.is_absolute() else (Path.cwd() / b)
    return ar == br or ar in br.parents or br in ar.parents


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Input NVFP4 trace `.jsonl` files and/or directories containing `.jsonl` shards",
    )
    ap.add_argument(
        "--approved-queues",
        type=Path,
        nargs="+",
        required=True,
        help="Approved 100%%-public prompt queue `.jsonl` files binding trace IDs, sources, and prompt hashes",
    )
    ap.add_argument(
        "--queue-sha256",
        type=str,
        nargs="*",
        default=[],
        help="Optional `NAME_OR_PATH=SHA256` pins verified against exact single-read queue bytes",
    )
    ap.add_argument(
        "--input-inventory",
        type=Path,
        default=None,
        help="Optional trusted JSON inventory `{path: {size, sha256}}` enforced across all input shards",
    )
    ap.add_argument(
        "--exclude-existing",
        type=Path,
        nargs="*",
        default=[],
        help="Already-packed `.jsonl` files whose IDs and exact packed doc hashes are excluded",
    )
    ap.add_argument(
        "--allow-legacy-openrouter-schema",
        action="store_true",
        help="Allow pre-v2 OpenRouter trace files that lack `api_backend` or echoed `prompt_sha256` fields",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for versioned generation + manifest")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--seq-len-short", type=int, default=65536)
    ap.add_argument("--seq-len-long", type=int, default=262144)
    ap.add_argument("--min-uniq8", type=float, default=MIN_UNIQ8_POLICY_FLOOR)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()

    if args.seq_len_short not in SUPPORTED_SEQ_LENS or args.seq_len_long not in SUPPORTED_SEQ_LENS:
        raise ValueError(f"seq_len must be in {SUPPORTED_SEQ_LENS}")
    if args.seq_len_short >= args.seq_len_long:
        raise ValueError(f"--seq-len-short ({args.seq_len_short}) must be < --seq-len-long ({args.seq_len_long})")
    if not math.isfinite(args.min_uniq8) or not (MIN_UNIQ8_POLICY_FLOOR <= args.min_uniq8 <= 1.0):
        raise ValueError(f"--min-uniq8 must be finite and in [{MIN_UNIQ8_POLICY_FLOOR}, 1.0]")

    pinned_queue_shas = _parse_queue_sha_pins(args.queue_sha256)

    protected_paths = (
        list(args.inputs)
        + list(args.approved_queues)
        + list(args.exclude_existing)
        + [args.held_dir, args.model_dir]
        + ([args.input_inventory] if args.input_inventory is not None else [])
    )
    for p in protected_paths:
        if _paths_overlap_static(args.out_dir, p):
            raise ValueError(f"--out-dir ({args.out_dir}) overlaps input/protected path {p}")

    t0 = time.time()
    # Global inode alias registry spanning EVERY input role from the very first read.
    seen_inodes: dict[tuple[int, int], tuple[str, str]] = {}

    expected_inventory = (
        _load_input_inventory(args.input_inventory, seen_inodes=seen_inodes)
        if args.input_inventory is not None
        else None
    )
    decontam, fast_tok, vocab_size, verified_v3 = _load_verified_v3_and_tokenizer_nb(
        args.held_dir, args.model_dir, seen_inodes=seen_inodes
    )
    ctrl_ids = _resolve_ctrl_ids(fast_tok)

    approved_queues, queue_meta = _load_approved_queues(
        args.approved_queues,
        pinned_queue_shas=pinned_queue_shas,
        seen_inodes=seen_inodes,
    )

    seen_base_ids: set[str] = set()
    seen_doc_hashes: set[str] = set()
    excl_meta = _index_exclusions(
        args.exclude_existing,
        vocab_size=vocab_size,
        seen_inodes=seen_inodes,
        seen_base_ids=seen_base_ids,
        seen_doc_hashes=seen_doc_hashes,
    )

    docs_short: list[tuple[list[int], list[int]]] = []
    docs_long: list[tuple[list[int], list[int]]] = []
    stats = collections.Counter()
    prov_counts = collections.Counter()
    kind_counts = collections.Counter()
    input_inventory_observed: dict[str, dict[str, Any]] = {}

    for disp, raw_bytes, sha_hex, st in _iter_pinned_jsonl_files(
        args.inputs, role="input_trace", seen_inodes=seen_inodes
    ):
        actual_bytes_len = len(raw_bytes)
        if actual_bytes_len != int(st.st_size):
            raise RuntimeError(
                f"Concurrent file modification detected on {disp}: read {actual_bytes_len} bytes != fstat {st.st_size}"
            )
        input_inventory_observed[disp] = {"size": actual_bytes_len, "sha256": sha_hex}
        if expected_inventory is not None:
            exp_entry = expected_inventory.get(disp)
            if exp_entry is None:
                raise RuntimeError(f"Unexpected input shard not listed in --input-inventory: {disp}")
            if exp_entry["size"] != actual_bytes_len or exp_entry["sha256"] != sha_hex:
                raise RuntimeError(
                    f"Input inventory digest/size mismatch on {disp}: "
                    f"expected {exp_entry}, observed size={actual_bytes_len} sha256={sha_hex}"
                )

        file_rows = 0
        for lineno, ln in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            rec = _strict_json_loads(ln, f"{disp}:{lineno}")
            if not isinstance(rec, dict):
                raise RuntimeError(f"Non-object JSON line at {disp}:{lineno}")
            file_rows += 1
            stats["raw_rows"] += 1

            model_name = str(rec.get("model") or "").strip().lower()
            if model_name not in ALLOWED_NATIVE_MODELS:
                stats["drop_wrong_model"] += 1
                continue

            prov_tag, prov_reject = _check_nvfp4_provenance(
                rec, allow_legacy_openrouter_schema=args.allow_legacy_openrouter_schema
            )
            if prov_tag is None:
                stats[prov_reject or "drop_untrusted_provenance"] += 1
                continue

            if rec.get("finish_reason") != "stop":
                stats["drop_non_stop_finish_reason"] += 1
                continue

            strip_flag = rec.get("strip_system_in_pack")
            if not (strip_flag is None or strip_flag is False):
                stats["drop_bcd_or_strip_flag"] += 1
                continue

            if str(rec.get("kind") or "generated").strip().lower() == "defensive_bcd":
                stats["drop_bcd_excluded"] += 1
                continue

            prov_err = _check_public_source_provenance(rec)
            if prov_err is not None:
                stats[f"drop_provenance_{prov_err}"] += 1
                continue

            rid = rec.get("id")
            if not isinstance(rid, str) or not rid.strip():
                raise RuntimeError(f"Missing/invalid string id at {disp}:{lineno}")
            base_id = _canonical_base_id(rid.strip())
            if not base_id:
                raise RuntimeError(f"Empty canonical id ({rid!r}) at {disp}:{lineno}")

            q_entry = approved_queues.get(base_id)
            if q_entry is None:
                stats["drop_not_in_approved_queue"] += 1
                continue
            if str(rec["source"]).strip() != q_entry["source"]:
                stats["drop_queue_source_mismatch"] += 1
                continue

            q_psha = q_entry["prompt_sha256"]
            q_rpsha = q_entry["raw_prompt_sha256"]
            has_t_psha = "prompt_sha256" in rec
            has_t_rpsha = "raw_prompt_sha256" in rec
            t_psha = rec.get("prompt_sha256")
            t_rpsha = rec.get("raw_prompt_sha256")
            if prov_tag == "vllm_nvfp4":
                if not (has_t_psha and _is_valid_sha256_hex(q_psha) and _is_valid_sha256_hex(t_psha) and t_psha == q_psha):
                    stats["drop_vllm_prompt_sha_mismatch"] += 1
                    continue
                if not (has_t_rpsha and _is_valid_sha256_hex(q_rpsha) and _is_valid_sha256_hex(t_rpsha) and t_rpsha == q_rpsha):
                    stats["drop_vllm_raw_prompt_sha_mismatch"] += 1
                    continue
            else:
                if not args.allow_legacy_openrouter_schema:
                    if not (has_t_psha and _is_valid_sha256_hex(q_psha) and _is_valid_sha256_hex(t_psha) and t_psha == q_psha):
                        stats["drop_openrouter_prompt_sha_mismatch"] += 1
                        continue
                    if not (has_t_rpsha and _is_valid_sha256_hex(q_rpsha) and _is_valid_sha256_hex(t_rpsha) and t_rpsha == q_rpsha):
                        stats["drop_openrouter_raw_prompt_sha_mismatch"] += 1
                        continue
                else:
                    # Only an ABSENT key may be waived in legacy mode; explicit JSON `null` or malformed digest is rejected!
                    if has_t_psha:
                        if not (_is_valid_sha256_hex(t_psha) and _is_valid_sha256_hex(q_psha) and t_psha == q_psha):
                            stats["drop_openrouter_prompt_sha_mismatch"] += 1
                            continue
                    if has_t_rpsha:
                        if not (_is_valid_sha256_hex(t_rpsha) and _is_valid_sha256_hex(q_rpsha) and t_rpsha == q_rpsha):
                            stats["drop_openrouter_raw_prompt_sha_mismatch"] += 1
                            continue

            p_ids = rec.get("prompt_token_ids")
            a_ids = rec.get("token_ids")
            if not _validate_id_list(p_ids, vocab_size) or not _validate_id_list(a_ids, vocab_size):
                stats["drop_invalid_token_ids"] += 1
                continue

            asst_txt = _extract_strict_final_answer_text(fast_tok, a_ids, ctrl_ids)
            if asst_txt is None:
                stats["drop_empty_or_missing_final_answer"] += 1
                continue

            defect = _is_defective_trace(rec, a_ids, fast_tok=fast_tok)
            if defect is not None:
                stats[f"drop_defect_{defect}"] += 1
                continue

            if _uniq8_ratio(a_ids) < args.min_uniq8:
                stats["drop_uniq8_loop"] += 1
                continue

            if is_preachy_or_refusal_text(asst_txt):
                stats["drop_preachy_or_refusal_text"] += 1
                continue

            if base_id in seen_base_ids:
                stats["drop_dup_base_id"] += 1
                continue

            full_ids = p_ids + a_ids
            if len(full_ids) < 64:
                stats["drop_too_short"] += 1
                continue
            if len(full_ids) > args.seq_len_long - 1:
                stats["drop_over_seq_len_long"] += 1
                continue

            doc_hash = hashlib.sha256(np.asarray(full_ids, dtype=np.uint32).tobytes()).hexdigest()
            if doc_hash in seen_doc_hashes:
                stats["drop_dup_doc_hash"] += 1
                continue

            if decontam.is_contaminated(full_ids):
                stats["drop_decontam_prepack"] += 1
                continue

            kind_name = classify_trace_kind(rec, len(full_ids))
            if kind_name == "defensive_bcd":
                stats["drop_bcd_classified"] += 1
                continue
            if kind_name not in KIND_TO_CODE:
                kind_name = "generated"

            prompt_kr = encode_kind_role(kind_name, True)
            reply_kr = encode_kind_role(kind_name, False)
            kr = [prompt_kr] * len(p_ids) + [reply_kr] * len(a_ids)

            seen_base_ids.add(base_id)
            seen_doc_hashes.add(doc_hash)
            prov_counts[prov_tag] += 1
            kind_counts[kind_name] += 1

            if len(full_ids) <= args.seq_len_short - 1:
                docs_short.append((full_ids, kr))
                stats["accepted_short_docs"] += 1
                stats["accepted_short_prompt_tokens"] += len(p_ids)
                stats["accepted_short_assistant_tokens"] += len(a_ids)
            else:
                docs_long.append((full_ids, kr))
                stats["accepted_long_docs"] += 1
                stats["accepted_long_prompt_tokens"] += len(p_ids)
                stats["accepted_long_assistant_tokens"] += len(a_ids)

        if file_rows == 0:
            raise RuntimeError(f"Input trace file contained zero records: {disp}")

    if not input_inventory_observed:
        raise RuntimeError("No .jsonl input files ingested from --inputs")
    if expected_inventory is not None:
        missing_inv = sorted(set(expected_inventory.keys()) - set(input_inventory_observed.keys()))
        if missing_inv:
            raise RuntimeError(f"Missing {len(missing_inv)} expected input shard(s) from --input-inventory: {missing_inv[:5]}")
    if not docs_short and not docs_long:
        raise RuntimeError("No clean NVFP4 documents survived filtering")

    short_key = f"public_nvfp4_traces_{_seq_len_tag(args.seq_len_short)}"
    long_key = f"public_nvfp4_traces_{_seq_len_tag(args.seq_len_long)}"

    out_dfd, canonical_out_dir = _open_trusted_output_dir(args.out_dir)
    lock_fd = -1
    try:
        lock_fd = os.open(
            ".nvfp4_traces_publish.lock",
            os.O_RDWR | os.O_CREAT | _O_NOFOLLOW | _O_NONBLOCK,
            0o600,
            dir_fd=out_dfd,
        )
        if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
            raise RuntimeError("Publish lock path is not a regular file")
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        gen_tag = f"nvfp4_traces_gen_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}_{secrets.token_hex(4)}"
        stage_name = f".{gen_tag}.staging.{secrets.token_hex(6)}"
        tmp_manifest_name = f".NVFP4_TRACES_ACTIVE_MANIFEST.{os.getpid()}.{secrets.token_hex(6)}.tmp"

        stage_created = False
        gen_published = False
        tmp_manifest_created = False
        manifest_switch_attempted = False
        manifest_switched = False

        def _mark_tmp_manifest_created() -> None:
            nonlocal tmp_manifest_created
            tmp_manifest_created = True

        try:
            os.mkdir(stage_name, 0o700, dir_fd=out_dfd)
            stage_created = True
            stage_dfd = os.open(stage_name, os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW, dir_fd=out_dfd)
            try:
                receipt_packs: dict[str, Any] = {}
                active_packs: dict[str, Any] = {}

                if docs_short:
                    m_short, files_short = _stage_verified_pack_dirfd(
                        docs=docs_short,
                        seq_len=args.seq_len_short,
                        stage_dfd=stage_dfd,
                        pack_dirname=f"{short_key}.pack",
                        decontam=decontam,
                        seed=args.seed,
                        min_uniq8=args.min_uniq8,
                    )
                    rel_short = f"{gen_tag}/{short_key}.pack"
                    receipt_packs[short_key] = {
                        "pack_dir_rel": rel_short,
                        "manifest": m_short,
                        "files": files_short,
                    }
                    active_packs[short_key] = {
                        "pack_dir_rel": rel_short,
                        "seq_len": args.seq_len_short,
                        "packs": m_short["packs"],
                        "documents": m_short["documents"],
                        "real_tokens": m_short["real_tokens"],
                        "pad_pct": m_short["pad_pct"],
                    }

                if docs_long:
                    m_long, files_long = _stage_verified_pack_dirfd(
                        docs=docs_long,
                        seq_len=args.seq_len_long,
                        stage_dfd=stage_dfd,
                        pack_dirname=f"{long_key}.pack",
                        decontam=decontam,
                        seed=args.seed + 1,
                        min_uniq8=args.min_uniq8,
                    )
                    rel_long = f"{gen_tag}/{long_key}.pack"
                    receipt_packs[long_key] = {
                        "pack_dir_rel": rel_long,
                        "manifest": m_long,
                        "files": files_long,
                    }
                    active_packs[long_key] = {
                        "pack_dir_rel": rel_long,
                        "seq_len": args.seq_len_long,
                        "packs": m_long["packs"],
                        "documents": m_long["documents"],
                        "real_tokens": m_long["real_tokens"],
                        "pad_pct": m_long["pad_pct"],
                    }

                receipt = {
                    "mode": "pack-nvfp4-traces",
                    "generation_id": gen_tag,
                    "allowed_openrouter_providers": sorted(ALLOWED_NVFP4_PROVIDERS),
                    "allowed_vllm_backends": sorted(ALLOWED_VLLM_BACKENDS),
                    "pinned_vllm_model_revision": PINNED_INKLING_MINI_REVISION,
                    "allow_legacy_openrouter_schema": bool(args.allow_legacy_openrouter_schema),
                    "required_finish_reason": "stop",
                    "min_uniq8": float(args.min_uniq8),
                    "verified_v3_files": verified_v3,
                    "approved_queues": queue_meta,
                    "exclusions": excl_meta,
                    "input_inventory_enforced": expected_inventory is not None,
                    "input_files_count": len(input_inventory_observed),
                    "inputs_inventory": input_inventory_observed,
                    "filter_stats": dict(stats),
                    "provenance_counts": dict(prov_counts),
                    "kind_counts": dict(kind_counts),
                    "packs": receipt_packs,
                    "wall_s": round(time.time() - t0, 1),
                }

                receipt_bytes = (json.dumps(receipt, indent=2) + "\n").encode("utf-8")
                receipt_sha, _ = _write_exclusive_fsync_verify(
                    stage_dfd, "NVFP4_TRACES_RECEIPT.json", memoryview(receipt_bytes)
                )
                os.fsync(stage_dfd)
            finally:
                os.close(stage_dfd)

            # Atomically publish immutable generation directory (NO-REPLACE) and fsync parent BEFORE switching manifest!
            _rename_noreplace_dirfd(out_dfd, stage_name, out_dfd, gen_tag)
            gen_published = True
            os.fsync(out_dfd)

            active_manifest = {
                "schema_version": 2,
                "active_generation": gen_tag,
                "generation_dir_rel": gen_tag,
                "receipt_path_rel": f"{gen_tag}/NVFP4_TRACES_RECEIPT.json",
                "receipt_sha256": receipt_sha,
                "allowed_openrouter_providers": sorted(ALLOWED_NVFP4_PROVIDERS),
                "allowed_vllm_backends": sorted(ALLOWED_VLLM_BACKENDS),
                "pinned_vllm_model_revision": PINNED_INKLING_MINI_REVISION,
                "required_finish_reason": "stop",
                "min_uniq8": float(args.min_uniq8),
                "packs": active_packs,
                "published_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            manifest_bytes = (json.dumps(active_manifest, indent=2) + "\n").encode("utf-8")
            _write_exclusive_fsync_verify(
                out_dfd,
                tmp_manifest_name,
                memoryview(manifest_bytes),
                on_created=_mark_tmp_manifest_created,
            )

            try:
                existing_m_st = os.stat(
                    "NVFP4_TRACES_ACTIVE_MANIFEST.json",
                    dir_fd=out_dfd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(existing_m_st.st_mode):
                    raise RuntimeError("Existing NVFP4_TRACES_ACTIVE_MANIFEST.json is not a regular file")

            # Mark switch attempted BEFORE rename so an interrupt right after rename never deletes the active gen!
            manifest_switch_attempted = True
            os.rename(
                tmp_manifest_name,
                "NVFP4_TRACES_ACTIVE_MANIFEST.json",
                src_dir_fd=out_dfd,
                dst_dir_fd=out_dfd,
            )
            manifest_switched = True
            os.fsync(out_dfd)
        except BaseException:
            if tmp_manifest_created and not manifest_switched:
                try:
                    os.unlink(tmp_manifest_name, dir_fd=out_dfd)
                except OSError:
                    pass
            if stage_created and not gen_published:
                try:
                    _unlink_tree_dirfd(out_dfd, stage_name)
                except OSError:
                    pass
            elif gen_published and not manifest_switch_attempted:
                # Manifest switch was never even attempted: safe to clean up unpublished generation.
                try:
                    _unlink_tree_dirfd(out_dfd, gen_tag)
                    os.fsync(out_dfd)
                except OSError:
                    pass
            elif gen_published and manifest_switch_attempted and not manifest_switched:
                # Only remove if the on-disk active manifest under lock PROVES `gen_tag` is unreferenced;
                # on any uncertainty or match, preserve `gen_tag`!
                if _manifest_proves_gen_unreferenced(out_dfd, gen_tag):
                    try:
                        _unlink_tree_dirfd(out_dfd, gen_tag)
                        os.fsync(out_dfd)
                    except OSError:
                        pass
            raise
    finally:
        if lock_fd >= 0:
            os.close(lock_fd)
        os.close(out_dfd)

    print(
        json.dumps(
            {
                "manifest_root": str(canonical_out_dir),
                **active_manifest,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

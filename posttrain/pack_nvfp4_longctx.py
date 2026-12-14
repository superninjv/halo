#!/usr/bin/env python3
"""Fail-Closed Multi-Turn 100%-Public Long-Context Packer for Native `Inkling-2-Mini` NVFP4 Traces.

Ingests verified multi-turn / multi-chapter native `Inkling-2-Mini` NVFP4 shards
(`api_backend == "hf_jobs_vllm_nvfp4"`, `model_revision == "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"`,
`temperature == 1.0`, `top_p == 1.0`, `reasoning_effort in {"xhigh", "max"}`) produced by
`colab_vllm_longctx_traces.py`, reusing all Astra-verified security & durability primitives
from `pack_nvfp4_traces.py` plus strict multi-turn trajectory binding:
  - FD-pinned enumeration, single-read `O_NOFOLLOW | O_NONBLOCK`, global `(dev, ino)` alias registry
  - Strict finite JSON (`parse_constant`, finite `parse_float` rejecting `1e999`, duplicate-key rejection)
  - Required `--input-inventory` + required `--queue-sha256` pin on EVERY approved queue (smoke queues rejected)
  - Cryptographic queue-to-trajectory binding: exact `queue_sha256`, exact row `id`, `source`,
    `prompt_sha256`, `raw_prompt_sha256`, actual Turn 0 `prompt_token_ids` compact-JSON SHA-256,
    full queue ladder `followup_sha256`, turn-by-turn consumed follow-up token-ID match, and
    multi-chapter used provenance (`planned_num_chapters`, `used_num_chapters`, `chapter_*` prefixes,
    with EVERY chapter source checked against the typed public-source allowlist)
  - Per-row queue qualification parity (`reasoning_effort`, `target_context_band`,
    `measured_context_band`, `min_turns <= num_turns <= max_turns`, `len >= min_keep_tokens`,
    `qualifies_for_target_band is True`, finite `stopped_early_reason` regex)
  - Strict native assistant grammar (`[200001, (200008|200004), <ordinary < 199998>*, 200010]+`,
    ending in non-blank `<|content_text|>` + single terminal `200006` with zero interior `200006`
    or embedded user/system/tool message tokens), zero refusal/preachy text, stride-4 32-gram
    repeat <= 0.15, lossless 144-bit 8-gram diversity >= 0.50
  - Anti-prompt-stuffing enforcement: Turn 0 `<= 8,000` tokens, follow-up user turns `<= 8,000`
    ordinary-token-body frames `[200000, 200004, ..., 200010]`, queue planned user fraction <= 14%,
    and trace `assistant_tokens / total_tokens >= 0.85`
  - Per-token alternating multi-turn `kind_role` array (`is_prompt=True` on every user turn,
    `is_prompt=False` on every assistant turn; unshifted because FFD in `pack_shards.py` shifts
    both labels and roles to token `t+1`. NOTE: consuming QAH trainer configs default to
    `highctx_prompt=0.03` / `ultra_1m_prompt=0.05` and must explicitly set `0.0` if strict
    assistant-only loss is desired.)
  - Exact-fit FFD routing (`len(full_ids) <= b_len`: exact `262,144` -> `256k`, `524,288` -> `512k`,
    `1,048,576` -> `1m`; zero padding on exact fit)
  - Exact stride-1 32-gram decontamination against pinned `public_long1_v3` (84 held/probe docs)
    BOTH pre-pack AND post-pack across every in-memory packed row
  - Release completeness gates (`--required-buckets`, `--min-release-tokens`) checked BEFORE
    atomic `renameat2(RENAME_NOREPLACE)` publication and active manifest switch; on ambiguous
    manifest switch failure, the published generation is preserved untouched (never deleted).
"""

from __future__ import annotations

import argparse
import collections
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import stat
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

from build_openrouter_wave2_queues import DEFAULT_HELD_DIR, DEFAULT_MODEL_DIR  # noqa: E402
from build_public_heal_data import ALLOWED_NATIVE_MODELS, is_preachy_or_refusal_text  # noqa: E402
from heal.pack_shards import (  # noqa: E402
    KIND_TO_CODE,
    _is_defective_trace,
    classify_trace_kind,
    encode_kind_role,
)
from pack_nvfp4_traces import (  # noqa: E402
    ALLOWED_VLLM_BACKENDS,
    MIN_UNIQ8_POLICY_FLOOR,
    PINNED_INKLING_MINI_REVISION,
    _O_NOFOLLOW,
    _O_NONBLOCK,
    _check_nvfp4_provenance,
    _check_public_source_provenance,
    _is_valid_sha256_hex,
    _iter_pinned_jsonl_files,
    _load_verified_v3_and_tokenizer_nb,
    _open_trusted_output_dir,
    _parse_queue_sha_pins,
    _paths_overlap_static,
    _read_regular_file_bytes_dirfd_nb,
    _reject_dup_json_keys,
    _reject_json_constant,
    _rename_noreplace_dirfd,
    _resolve_ctrl_ids,
    _stage_verified_pack_dirfd,
    _unlink_tree_dirfd,
    _write_exclusive_fsync_verify,
    strip_first_system_block,
)
from pack_openrouter_traces import _canonical_base_id, _validate_id_list  # noqa: E402

os.umask(0o077)

MESSAGE_USER_TOKEN_ID = 200000
MESSAGE_MODEL_TOKEN_ID = 200001
CONTENT_TEXT_TOKEN_ID = 200004
MODEL_END_SAMPLING_TOKEN_ID = 200006
CONTENT_THINKING_TOKEN_ID = 200008
END_MESSAGE_TOKEN_ID = 200010
BROKEN_TOOL_TOKEN_ID = 200049
SPECIAL_MIN_ID = 199998

MAX_TURN0_USER_TOKENS = 8_000
MAX_FOLLOWUP_USER_TOKENS = 8_000
MIN_ASSISTANT_FRACTION = 0.85
ALLOWED_PROD_EFFORTS = frozenset({"xhigh", "max"})
MASK_144 = (1 << 144) - 1

CHAPTER_PROV_KEYS = (
    "chapter_seed_ids",
    "chapter_sources",
    "chapter_prompt_sha256s",
    "chapter_raw_prompt_sha256s",
)
CHAPTER_META_KEYS = ("multichapter", "num_chapters", "turns_per_chapter") + CHAPTER_PROV_KEYS

EARLY_REASON_RE = re.compile(
    r"\A(?:"
    r"shutdown|soft_stop_drain|exhausted_followups|near_max_model_len|cancelled_hard_stop|"
    r"turn_(?:[1-9]|[1-9][0-9]|1[01][0-9])_(?:"
    r"http_[0-9]{3}|http_error|conn_error|bad_json|shutdown|prompt_ids_mismatch|bad_resp|"
    r"low_asst_frac|invalid_ids|bad_boundaries|broken_tool_200049|missing_final_content_text_ids|"
    r"blank_final_content_text|repeat32_loop|low_uniq8|cross_uniq8|cross_repeat32"
    r"))\Z"
)

PACK_BUCKETS: tuple[tuple[str, int], ...] = (
    ("public_nvfp4_longctx_256k", 262_144),
    ("public_nvfp4_longctx_512k", 524_288),
    ("public_nvfp4_longctx_1m", 1_048_576),
)
BUCKET_NAME_SET = frozenset(k for k, _ in PACK_BUCKETS)

LOSS_MASK_NOTE = (
    "Per-token alternating user/assistant kind_role bytes set is_prompt=True on every user turn "
    "and is_prompt=False on every assistant turn (unshifted; FFD in pack_shards.py shifts labels "
    "and roles to token t+1). Note: consumer trainer defaults highctx_prompt=0.03 and "
    "ultra_1m_prompt=0.05 apply small prompt weights unless overridden to 0.0."
)


def _strict_parse_float(s: str) -> float:
    val = float(s)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON float rejected: {s!r}")
    return val


def _strict_json_loads_finite(raw: str, ctx: str) -> Any:
    try:
        return json.loads(
            raw,
            parse_constant=_reject_json_constant,
            parse_float=_strict_parse_float,
            object_pairs_hook=_reject_dup_json_keys,
        )
    except Exception as exc:
        raise RuntimeError(f"Strict JSON parse failure at {ctx}: {exc}") from exc


def _is_strict_num_eq(val: Any, target: float) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val)) and float(val) == target


def _measured_band_for_len(total_tokens: int) -> str:
    if total_tokens < 131_072:
        return "short_64k"
    if total_tokens < 262_144:
        return "long_256k"
    if total_tokens < 524_288:
        return "long_512k"
    return "long_1m"


def _used_chapter_count(q_entry: dict[str, Any], num_turns: int, planned_chapters: int) -> int:
    tpc = int(q_entry.get("turns_per_chapter", 5))
    return min(planned_chapters, max(1, (num_turns + tpc - 1) // tpc))


def _uniq8_ratio_144(ids: list[int]) -> float:
    """Lossless exact 144-bit packed 8-gram diversity ratio (~5x lower RAM on 1M-token docs)."""
    n = len(ids)
    if n < 8:
        return 1.0
    total = n - 7
    seen: set[int] = set()
    acc = 0
    for i, tid in enumerate(ids):
        if tid < 0 or tid >= (1 << 18):
            raise ValueError(f"Token ID {tid} outside 18-bit range")
        acc = ((acc << 18) | tid) & MASK_144
        if i >= 7:
            seen.add(acc)
    return len(seen) / float(total)


def _load_input_inventory_strict(
    inv_path: Path,
    *,
    seen_inodes: dict[tuple[int, int], tuple[str, str]],
) -> dict[str, dict[str, Any]]:
    """Load required `--input-inventory` JSON via FD-pinned read and finite-float strict JSON."""
    abs_p = inv_path.resolve()
    parent_dfd = os.open(str(abs_p.parent), os.O_RDONLY | os.O_DIRECTORY | _O_NOFOLLOW)
    try:
        raw, st = _read_regular_file_bytes_dirfd_nb(parent_dfd, abs_p.name, str(abs_p))
    finally:
        os.close(parent_dfd)
    ino_key = (int(st.st_dev), int(st.st_ino))
    if ino_key in seen_inodes:
        raise RuntimeError(f"Input inventory aliases already-loaded file {seen_inodes[ino_key]}")
    seen_inodes[ino_key] = ("input_inventory", str(abs_p))
    obj = _strict_json_loads_finite(raw.decode("utf-8"), str(abs_p))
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


def _load_approved_longctx_queues(
    queue_targets: list[Path],
    *,
    pinned_queue_shas: dict[str, str],
    vocab_size: int,
    seen_inodes: dict[tuple[int, int], tuple[str, str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fail-closed loader for SHA-256-pinned production multi-turn / multi-chapter queues.

    Every loaded queue file MUST be explicitly pinned via `--queue-sha256`. Retains full
    per-row qualification contracts, Turn 0 ID digest, verified follow-up wire ladders, and
    multi-chapter provenance (checking EVERY chapter source against the public allowlist).
    """
    if not pinned_queue_shas:
        raise RuntimeError("Production long-context packing requires explicit --queue-sha256 pins for every queue")

    approved: dict[str, dict[str, Any]] = {}
    seen_queue_ch_seeds: set[str] = set()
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
                raise RuntimeError(
                    f"Queue SHA-256 pin mismatch for {disp}: expected {pinned_queue_shas[disp]}, got {sha_hex}"
                )
            matched_pins.add(disp)
        elif name_key in pinned_queue_shas:
            if pinned_queue_shas[name_key] != sha_hex:
                raise RuntimeError(
                    f"Queue SHA-256 pin mismatch for {disp}: expected {pinned_queue_shas[name_key]}, got {sha_hex}"
                )
            matched_pins.add(name_key)
        else:
            raise RuntimeError(
                f"Unpinned approved queue rejected: {disp!r} (provide --queue-sha256 {name_key}={sha_hex})"
            )

        row_count = 0
        for lineno, ln in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            rec = _strict_json_loads_finite(ln, f"{disp}:{lineno}")
            if not isinstance(rec, dict):
                raise RuntimeError(f"Non-object JSON line in approved queue {disp}:{lineno}")
            row_count += 1
            stats["queue_rows_total"] += 1

            rid = rec.get("id")
            if not isinstance(rid, str) or not rid.strip():
                raise RuntimeError(f"Missing/invalid id in approved queue {disp}:{lineno}")
            exact_id = rid.strip()

            if rec.get("is_smoke_queue") is not False:
                raise RuntimeError(f"Smoke or untagged queue row forbidden in production pack: {disp}:{lineno}")
            if rec.get("multiturn") is not True:
                raise RuntimeError(f"Non-multiturn queue row forbidden: {disp}:{lineno}")
            if rec.get("strip_system_in_pack") is not False:
                raise RuntimeError(f"Queue row strip_system_in_pack must be False: {disp}:{lineno}")
            if str(rec.get("kind") or "generated").strip().lower() == "defensive_bcd":
                raise RuntimeError(f"defensive_bcd row forbidden in long-context queue: {disp}:{lineno}")

            prov_err = _check_public_source_provenance(rec)
            if prov_err is not None:
                raise RuntimeError(f"Approved queue row failed public source check ({prov_err}): {disp}:{lineno}")

            effort = rec.get("reasoning_effort")
            if effort not in ALLOWED_PROD_EFFORTS:
                raise RuntimeError(f"Invalid reasoning_effort={effort!r} in {disp}:{lineno}")
            band = rec.get("context_band")
            if not isinstance(band, str) or not band.strip():
                raise RuntimeError(f"Invalid context_band={band!r} in {disp}:{lineno}")
            band = band.strip()

            for sha_k in ("prompt_sha256", "raw_prompt_sha256", "turn0_prompt_ids_sha256", "followup_sha256"):
                if not _is_valid_sha256_hex(rec.get(sha_k)):
                    raise RuntimeError(f"Missing/malformed {sha_k} in {disp}:{lineno}")

            t0_len = rec.get("turn0_prompt_tokens")
            min_turns = rec.get("min_turns")
            max_turns = rec.get("max_turns")
            target_tokens = rec.get("target_tokens")
            min_keep_tokens = rec.get("min_keep_tokens")
            if (
                type(t0_len) is not int
                or t0_len < 20
                or t0_len > MAX_TURN0_USER_TOKENS
                or type(min_turns) is not int
                or type(max_turns) is not int
                or type(target_tokens) is not int
                or type(min_keep_tokens) is not int
                or min_turns < 2
                or max_turns < min_turns
                or min_keep_tokens < 131_072
                or target_tokens < min_keep_tokens
            ):
                raise RuntimeError(f"Invalid turn/token bounds in approved queue {disp}:{lineno}")

            fu_ids = rec.get("followup_token_ids")
            if not isinstance(fu_ids, list) or not fu_ids or max_turns > len(fu_ids) + 1:
                raise RuntimeError(f"Missing/short followup_token_ids in {disp}:{lineno}")
            for fi, tok_list in enumerate(fu_ids):
                if not _validate_id_list(tok_list, vocab_size):
                    raise RuntimeError(f"Invalid followup_token_ids[{fi}] in {disp}:{lineno}")
                if len(tok_list) < 4 or len(tok_list) > MAX_FOLLOWUP_USER_TOKENS:
                    raise RuntimeError(
                        f"followup_token_ids[{fi}] len={len(tok_list)} out of [4, {MAX_FOLLOWUP_USER_TOKENS}] in {disp}:{lineno}"
                    )
                if (
                    tok_list[0] != MESSAGE_USER_TOKEN_ID
                    or tok_list[1] != CONTENT_TEXT_TOKEN_ID
                    or tok_list[-1] != END_MESSAGE_TOKEN_ID
                ):
                    raise RuntimeError(f"Malformed followup_token_ids[{fi}] framing in {disp}:{lineno}")
                if any(tid < 0 or tid >= SPECIAL_MIN_ID for tid in tok_list[2:-1]):
                    raise RuntimeError(f"Special token inside followup_token_ids[{fi}] body in {disp}:{lineno}")

            got_fu_sha = hashlib.sha256(json.dumps(fu_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
            if got_fu_sha != rec["followup_sha256"]:
                raise RuntimeError(f"followup_sha256 mismatch in approved queue {disp}:{lineno}")

            planned_user = t0_len + sum(len(x) for x in fu_ids)
            if "total_planned_user_tokens" in rec:
                decl_pu = rec["total_planned_user_tokens"]
                if type(decl_pu) is not int or decl_pu != planned_user:
                    raise RuntimeError(
                        f"Declared total_planned_user_tokens={decl_pu!r} != computed {planned_user} in {disp}:{lineno}"
                    )
            if planned_user > int(0.14 * target_tokens):
                raise RuntimeError(
                    f"Planned user tokens {planned_user} > 14% of target {target_tokens} in {disp}:{lineno}"
                )

            exact_base = _canonical_base_id(exact_id)
            if not exact_base:
                raise RuntimeError(f"Empty canonical base id for {exact_id!r} in {disp}:{lineno}")

            entry: dict[str, Any] = {
                "queue_sha256": sha_hex,
                "exact_id": exact_id,
                "source": str(rec["source"]).strip(),
                "reasoning_effort": effort,
                "context_band": band,
                "turn0_prompt_tokens": t0_len,
                "min_turns": min_turns,
                "max_turns": max_turns,
                "target_tokens": target_tokens,
                "min_keep_tokens": min_keep_tokens,
                "prompt_sha256": rec["prompt_sha256"],
                "raw_prompt_sha256": rec["raw_prompt_sha256"],
                "turn0_prompt_ids_sha256": rec["turn0_prompt_ids_sha256"],
                "followup_sha256": rec["followup_sha256"],
                "followup_token_ids": [list(x) for x in fu_ids],
            }

            if any(k in rec for k in CHAPTER_META_KEYS):
                tpc = rec.get("turns_per_chapter", 5)
                if type(tpc) is not int or tpc < 1:
                    raise RuntimeError(f"Invalid turns_per_chapter={tpc!r} in {disp}:{lineno}")
                ch_len: int | None = None
                for ck in CHAPTER_PROV_KEYS:
                    cv = rec.get(ck)
                    if not isinstance(cv, list) or not cv or not all(isinstance(x, str) and x.strip() for x in cv):
                        raise RuntimeError(f"Missing/invalid {ck} in {disp}:{lineno}")
                    if ch_len is None:
                        ch_len = len(cv)
                    elif len(cv) != ch_len:
                        raise RuntimeError(f"Mismatched chapter list length on {ck} in {disp}:{lineno}")
                    entry[ck] = [str(x) for x in cv]
                assert ch_len is not None
                if "num_chapters" in rec and (type(rec["num_chapters"]) is not int or rec["num_chapters"] != ch_len):
                    raise RuntimeError(f"num_chapters mismatch in {disp}:{lineno}")
                for hk in ("chapter_prompt_sha256s", "chapter_raw_prompt_sha256s"):
                    if not all(_is_valid_sha256_hex(x) for x in entry[hk]):
                        raise RuntimeError(f"Malformed SHA-256 in {hk} at {disp}:{lineno}")
                # Validate Chapter 1 alignment + canonical cross-chapter disjointness + public allowlist
                if (
                    entry["chapter_seed_ids"][0] != exact_id
                    or entry["chapter_sources"][0] != entry["source"]
                    or entry["chapter_prompt_sha256s"][0] != entry["prompt_sha256"]
                    or entry["chapter_raw_prompt_sha256s"][0] != entry["raw_prompt_sha256"]
                ):
                    raise RuntimeError(f"Chapter 1 provenance diverges from row fields at {disp}:{lineno}")
                ch_base_ids: list[str] = []
                for ci, (ch_sid, ch_src) in enumerate(zip(entry["chapter_seed_ids"], entry["chapter_sources"])):
                    ch_base = _canonical_base_id(ch_sid.strip())
                    if not ch_base:
                        raise RuntimeError(f"Empty canonical chapter seed id {ch_sid!r} at {disp}:{lineno}")
                    if ch_base in ch_base_ids:
                        raise RuntimeError(
                            f"Duplicate canonical chapter seed {ch_sid!r} ({ch_base!r}) within row {exact_id!r} at {disp}:{lineno}"
                        )
                    if ch_sid in seen_queue_ch_seeds or ch_base in seen_queue_ch_seeds:
                        raise RuntimeError(
                            f"Chapter seed {ch_sid!r} ({ch_base!r}) reused across approved queue rows at {disp}:{lineno}"
                        )
                    ch_err = _check_public_source_provenance({"id": ch_sid, "source": ch_src})
                    if ch_err is not None:
                        raise RuntimeError(
                            f"Chapter {ci + 1} ({ch_sid!r} / {ch_src!r}) failed public provenance check ({ch_err}) at {disp}:{lineno}"
                        )
                    ch_base_ids.append(ch_base)
                seen_queue_ch_seeds.update(entry["chapter_seed_ids"])
                seen_queue_ch_seeds.update(ch_base_ids)
                entry["turns_per_chapter"] = tpc
            else:
                if exact_id in seen_queue_ch_seeds or exact_base in seen_queue_ch_seeds:
                    raise RuntimeError(
                        f"Queue row seed {exact_id!r} ({exact_base!r}) reused across approved queue rows at {disp}:{lineno}"
                    )
                seen_queue_ch_seeds.add(exact_id)
                seen_queue_ch_seeds.add(exact_base)

            if exact_id in approved:
                raise RuntimeError(f"Duplicate queue row id {exact_id!r} across approved queues at {disp}:{lineno}")
            approved[exact_id] = entry
            stats["queue_rows_approved"] += 1

        if row_count == 0:
            raise RuntimeError(f"Approved queue file contained zero records: {disp}")

    unmatched_pins = sorted(set(pinned_queue_shas.keys()) - matched_pins)
    if unmatched_pins:
        raise RuntimeError(f"--queue-sha256 pin(s) did not match any loaded queue: {unmatched_pins}")
    if not approved:
        raise RuntimeError("No approved production long-context queue rows loaded")

    return approved, {"queues_sha256": queue_shas, "queue_stats": dict(stats)}


def _index_exclusions_longctx(
    exclude_targets: list[Path],
    *,
    vocab_size: int,
    seen_inodes: dict[tuple[int, int], tuple[str, str]],
    seen_exact_ids: set[str],
    seen_base_ids: set[str],
    seen_doc_hashes: set[str],
) -> dict[str, Any]:
    """Fail-closed indexing of already-packed JSONL files (finite JSON + chapter_seed_ids aware)."""
    shas: dict[str, str] = {}
    indexed_rows = 0
    indexed_chapter_seeds = 0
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
                rec = _strict_json_loads_finite(ln, f"{disp}:{lineno}")
                if not isinstance(rec, dict):
                    raise RuntimeError(f"Non-object JSON line in --exclude-existing at {disp}:{lineno}")
                rid = rec.get("id")
                if not isinstance(rid, str) or not rid.strip():
                    raise RuntimeError(f"Missing/invalid string id in --exclude-existing at {disp}:{lineno}")
                exact_rid = rid.strip()
                base_id = _canonical_base_id(exact_rid)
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

                seen_exact_ids.add(exact_rid)
                seen_base_ids.add(base_id)
                if "chapter_seed_ids" in rec:
                    ch_sids = rec["chapter_seed_ids"]
                    if not isinstance(ch_sids, list) or not all(isinstance(x, str) and x.strip() for x in ch_sids):
                        raise RuntimeError(
                            f"Invalid chapter_seed_ids in --exclude-existing at {disp}:{lineno}"
                        )
                    for csid in ch_sids:
                        c_exact = csid.strip()
                        c_base = _canonical_base_id(c_exact)
                        if not c_base:
                            raise RuntimeError(
                                f"Empty canonical chapter_seed_id ({csid!r}) in --exclude-existing at {disp}:{lineno}"
                            )
                        seen_exact_ids.add(c_exact)
                        seen_base_ids.add(c_base)
                        indexed_chapter_seeds += 1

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

    return {
        "exclude_files_sha256": shas,
        "indexed_files": file_count,
        "indexed_rows": indexed_rows,
        "indexed_chapter_seeds": indexed_chapter_seeds,
    }


def _validate_and_extract_assistant_turn(
    fast_tok: Any,
    seg: list[int],
    ctrl_ids: dict[str, int],
) -> tuple[str | None, str | None]:
    """Validate strict native Inkling-2-Mini assistant span grammar and return `(final_text, err)`.

    Grammar enforced on every assistant turn `seg`:
      - `len(seg) >= 4`, `seg[-1] == MODEL_END_SAMPLING_TOKEN_ID (200006)`
      - ZERO interior `200006` tokens anywhere in `seg[:-1]` (prevents trailing post-stop tokens!)
      - `seg[:-1]` decomposes cleanly into one or more model blocks:
        `[200001 (<|message_model|>), (200008 <thinking> | 200004 <text>), <ordinary < 199998>*, 200010 (<|end_message|>)]`
      - ZERO embedded `<|message_user|>`, `<|message_system|>`, `<|message_tool|>`, `200049`, or
        any other special token (`>= 199998`) inside message bodies
      - Final block MUST be `<|content_text|>` (`200004`) with non-blank decoded text.
    """
    end_samp = ctrl_ids["end_sampling"]
    text_id = ctrl_ids["text"]
    think_id = ctrl_ids["think"]
    end_msg = ctrl_ids["end_msg"]

    if len(seg) < 4 or seg[0] != MESSAGE_MODEL_TOKEN_ID or seg[-1] != end_samp:
        return None, "drop_turn_bad_boundaries"
    if BROKEN_TOOL_TOKEN_ID in seg:
        return None, "drop_turn_broken_tool_200049"

    end = len(seg) - 1
    pos = 0
    last_section: int | None = None
    last_text_span: list[int] = []

    while pos < end:
        if seg[pos] != MESSAGE_MODEL_TOKEN_ID or pos + 2 >= end:
            return None, "drop_turn_malformed_model_grammar"
        sec = seg[pos + 1]
        if sec not in (think_id, text_id):
            return None, "drop_turn_malformed_model_section"
        body_start = pos + 2
        j = body_start
        while j < end and seg[j] < SPECIAL_MIN_ID:
            j += 1
        if j >= end or seg[j] != end_msg:
            if j < end and seg[j] == end_samp:
                return None, "drop_turn_interior_end_sampling"
            return None, "drop_turn_embedded_special_or_unclosed_msg"
        last_section = sec
        if sec == text_id:
            last_text_span = seg[body_start:j]
        else:
            last_text_span = []
        pos = j + 1

    if last_section != text_id or not last_text_span:
        return None, "drop_turn_missing_final_answer"
    decoded = fast_tok.decode(last_text_span, skip_special_tokens=True)
    if not decoded or not decoded.strip():
        return None, "drop_turn_blank_final_answer"
    return decoded, None


def _validate_and_build_multiturn_roles(
    *,
    rec: dict[str, Any],
    q_entry: dict[str, Any],
    p_ids: list[int],
    t_ids: list[int],
    fast_tok: Any,
    ctrl_ids: dict[str, int],
    min_uniq8: float,
    kind_name: str,
) -> tuple[list[int], list[int], int, int, int, str | None]:
    """Validate every turn span fail-closed against `q_entry` and native grammar.
    Returns `(full_ids, kr, num_turns, user_toks, asst_toks, drop_reason)`."""
    full_ids = p_ids + t_ids
    spans = rec.get("turn_spans")
    if not isinstance(spans, list) or len(spans) < 4 or len(spans) % 2 != 0:
        return [], [], 0, 0, 0, "drop_invalid_turn_spans"

    num_turns = len(spans) // 2
    if num_turns < q_entry["min_turns"] or num_turns > q_entry["max_turns"]:
        return [], [], 0, 0, 0, "drop_turns_outside_queue_bounds"

    q_followups: list[list[int]] = q_entry["followup_token_ids"]
    if (num_turns - 1) > len(q_followups):
        return [], [], 0, 0, 0, "drop_turns_exceed_queue_followups"

    prompt_kr = encode_kind_role(kind_name, True)
    reply_kr = encode_kind_role(kind_name, False)
    kr: list[int] = []
    all_asst: list[int] = []
    cursor = 0
    user_toks = 0
    asst_toks = 0

    for si, sp in enumerate(spans):
        if not isinstance(sp, dict):
            return [], [], 0, 0, 0, "drop_non_object_span"
        want_role = "user" if si % 2 == 0 else "assistant"
        if sp.get("role") != want_role:
            return [], [], 0, 0, 0, "drop_bad_span_role"
        ntok = sp.get("n_tokens")
        if type(ntok) is not int or ntok <= 0:
            return [], [], 0, 0, 0, "drop_bad_span_len"
        seg = full_ids[cursor : cursor + ntok]
        if len(seg) != ntok:
            return [], [], 0, 0, 0, "drop_span_overrun"

        if want_role == "user":
            if si == 0:
                if ntok != len(p_ids) or ntok > MAX_TURN0_USER_TOKENS:
                    return [], [], 0, 0, 0, "drop_turn0_user_too_long_or_mismatch"
                if seg[-1] != END_MESSAGE_TOKEN_ID:
                    return [], [], 0, 0, 0, "drop_user_missing_end_message"
            else:
                fu_idx = (si // 2) - 1
                exp_fu = q_followups[fu_idx]
                if seg != exp_fu:
                    return [], [], 0, 0, 0, "drop_followup_token_mismatch_vs_queue"
                if any(tid < 0 or tid >= SPECIAL_MIN_ID for tid in seg[2:-1]):
                    return [], [], 0, 0, 0, "drop_followup_special_body_token"
            kr.extend([prompt_kr] * ntok)
            user_toks += ntok
        else:
            if sp.get("finish_reason") != "stop":
                return [], [], 0, 0, 0, "drop_turn_non_stop"
            turn_txt, gram_err = _validate_and_extract_assistant_turn(fast_tok, seg, ctrl_ids)
            if gram_err is not None or turn_txt is None:
                return [], [], 0, 0, 0, (gram_err or "drop_turn_missing_final_answer")
            if is_preachy_or_refusal_text(turn_txt):
                return [], [], 0, 0, 0, "drop_turn_preachy_or_refusal"
            defect = _is_defective_trace(rec, seg, fast_tok=fast_tok)
            if defect is not None:
                return [], [], 0, 0, 0, f"drop_turn_defect_{defect}"
            if len(seg) >= 8 and _uniq8_ratio_144(seg) < min_uniq8:
                return [], [], 0, 0, 0, "drop_turn_uniq8_loop"
            kr.extend([reply_kr] * ntok)
            all_asst.extend(seg)
            asst_toks += ntok
        cursor += ntok

    if cursor != len(full_ids) or len(kr) != len(full_ids):
        return [], [], 0, 0, 0, "drop_span_sum_mismatch"
    if type(rec.get("num_turns")) is not int or rec.get("num_turns") != num_turns:
        return [], [], 0, 0, 0, "drop_num_turns_mismatch"
    if (
        type(rec.get("total_tokens")) is not int
        or rec.get("total_tokens") != len(full_ids)
        or type(rec.get("user_tokens")) is not int
        or rec.get("user_tokens") != user_toks
        or type(rec.get("assistant_tokens")) is not int
        or rec.get("assistant_tokens") != asst_toks
    ):
        return [], [], 0, 0, 0, "drop_declared_counts_mismatch"

    if (asst_toks / float(len(full_ids))) < MIN_ASSISTANT_FRACTION:
        return [], [], 0, 0, 0, "drop_low_assistant_fraction"
    cross_defect = _is_defective_trace(rec, all_asst, fast_tok=fast_tok)
    if cross_defect is not None:
        return [], [], 0, 0, 0, f"drop_cross_defect_{cross_defect}"
    if len(all_asst) >= 8 and _uniq8_ratio_144(all_asst) < min_uniq8:
        return [], [], 0, 0, 0, "drop_cross_uniq8_loop"

    # Multi-chapter used provenance check (exact prefix matching consumed chapters only)
    if "chapter_seed_ids" in q_entry:
        planned_n = len(q_entry["chapter_seed_ids"])
        exp_used_n = _used_chapter_count(q_entry, num_turns, planned_n)
        if (
            type(rec.get("planned_num_chapters")) is not int
            or rec.get("planned_num_chapters") != planned_n
            or type(rec.get("used_num_chapters")) is not int
            or rec.get("used_num_chapters") != exp_used_n
        ):
            return [], [], 0, 0, 0, "drop_chapter_count_mismatch"
        for ck in CHAPTER_PROV_KEYS:
            if rec.get(ck) != q_entry[ck][:exp_used_n]:
                return [], [], 0, 0, 0, f"drop_chapter_provenance_mismatch_{ck}"
    elif any(ck in rec for ck in CHAPTER_META_KEYS) or "planned_num_chapters" in rec or "used_num_chapters" in rec:
        return [], [], 0, 0, 0, "drop_unexpected_chapter_provenance"

    return full_ids, kr, num_turns, user_toks, asst_toks, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, nargs="+", required=True)
    ap.add_argument("--approved-queues", type=Path, nargs="+", required=True)
    ap.add_argument(
        "--queue-sha256",
        type=str,
        nargs="+",
        required=True,
        help="Required SHA-256 pins (<name_or_path>=<hex64>) for EVERY approved queue file",
    )
    ap.add_argument(
        "--input-inventory",
        type=Path,
        required=True,
        help="Required JSON mapping every expected input shard path to {size, sha256}",
    )
    ap.add_argument("--exclude-existing", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--min-doc-tokens", type=int, default=131_072)
    ap.add_argument("--min-uniq8", type=float, default=MIN_UNIQ8_POLICY_FLOOR)
    ap.add_argument(
        "--required-buckets",
        type=str,
        nargs="+",
        default=[k for k, _ in PACK_BUCKETS],
        choices=sorted(BUCKET_NAME_SET),
        help="Buckets that MUST each have >= 1 surviving document before switching the active manifest",
    )
    ap.add_argument(
        "--min-release-tokens",
        type=int,
        default=50_000_000,
        help="Minimum total real tokens across staged packs required before switching active manifest",
    )
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    if not math.isfinite(args.min_uniq8) or not (MIN_UNIQ8_POLICY_FLOOR <= args.min_uniq8 <= 1.0):
        raise ValueError(f"--min-uniq8 must be finite in [{MIN_UNIQ8_POLICY_FLOOR}, 1.0]")
    if args.min_doc_tokens < 65_536 or args.min_doc_tokens > 1_048_576:
        raise ValueError(f"--min-doc-tokens out of range [65536, 1048576]: {args.min_doc_tokens}")
    if args.min_release_tokens < 1:
        raise ValueError(f"--min-release-tokens must be >= 1, got {args.min_release_tokens}")
    required_buckets = sorted(set(args.required_buckets))

    pinned_queue_shas = _parse_queue_sha_pins(args.queue_sha256)
    protected_paths = (
        list(args.inputs)
        + list(args.approved_queues)
        + list(args.exclude_existing)
        + [args.held_dir, args.model_dir, args.input_inventory]
    )
    for p in protected_paths:
        if _paths_overlap_static(args.out_dir, p):
            raise ValueError(f"--out-dir ({args.out_dir}) overlaps input/protected path {p}")

    t0 = time.time()
    seen_inodes: dict[tuple[int, int], tuple[str, str]] = {}
    expected_inventory = _load_input_inventory_strict(args.input_inventory, seen_inodes=seen_inodes)
    decontam, fast_tok, vocab_size, verified_v3 = _load_verified_v3_and_tokenizer_nb(
        args.held_dir, args.model_dir, seen_inodes=seen_inodes
    )
    ctrl_ids = _resolve_ctrl_ids(fast_tok)
    approved_queues, queue_meta = _load_approved_longctx_queues(
        args.approved_queues,
        pinned_queue_shas=pinned_queue_shas,
        vocab_size=vocab_size,
        seen_inodes=seen_inodes,
    )

    seen_base_ids: set[str] = set()
    seen_exact_ids: set[str] = set()
    seen_doc_hashes: set[str] = set()
    excl_meta = _index_exclusions_longctx(
        args.exclude_existing,
        vocab_size=vocab_size,
        seen_inodes=seen_inodes,
        seen_exact_ids=seen_exact_ids,
        seen_base_ids=seen_base_ids,
        seen_doc_hashes=seen_doc_hashes,
    )

    bucket_docs: dict[str, list[tuple[list[int], list[int]]]] = {k: [] for k, _ in PACK_BUCKETS}
    stats = collections.Counter()
    pillar_counts = collections.Counter()
    kind_counts = collections.Counter()
    input_inventory_observed: dict[str, dict[str, Any]] = {}

    for disp, raw_bytes, sha_hex, st in _iter_pinned_jsonl_files(
        args.inputs, role="input_trace", seen_inodes=seen_inodes
    ):
        actual_bytes_len = len(raw_bytes)
        if actual_bytes_len != int(st.st_size):
            raise RuntimeError(f"Concurrent file modification detected on {disp}")
        input_inventory_observed[disp] = {"size": actual_bytes_len, "sha256": sha_hex}
        exp_entry = expected_inventory.get(disp)
        if exp_entry is None or exp_entry["size"] != actual_bytes_len or exp_entry["sha256"] != sha_hex:
            raise RuntimeError(f"Input inventory mismatch on {disp}")

        file_rows = 0
        for lineno, ln in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
            if not ln.strip():
                continue
            rec = _strict_json_loads_finite(ln, f"{disp}:{lineno}")
            if not isinstance(rec, dict):
                raise RuntimeError(f"Non-object JSON line at {disp}:{lineno}")
            file_rows += 1
            stats["raw_rows"] += 1

            model_name = str(rec.get("model") or "").strip().lower()
            if model_name not in ALLOWED_NATIVE_MODELS:
                stats["drop_wrong_model"] += 1
                continue
            nvfp4_tag, nvfp4_err = _check_nvfp4_provenance(rec, allow_legacy_openrouter_schema=False)
            if nvfp4_err is not None or nvfp4_tag != "vllm_nvfp4":
                stats[nvfp4_err or "drop_untrusted_provenance"] += 1
                continue
            rf = rec.get("refusal_flagged")
            if rf is not None and rf is not False:
                stats["drop_refusal_flagged"] += 1
                continue
            if rec.get("multiturn") is not True or rec.get("finish_reason") != "stop":
                stats["drop_non_multiturn_or_non_stop"] += 1
                continue
            if not _is_strict_num_eq(rec.get("temperature"), 1.0) or not _is_strict_num_eq(rec.get("top_p"), 1.0):
                stats["drop_non_native_sampling"] += 1
                continue
            if rec.get("reasoning_effort") not in ALLOWED_PROD_EFFORTS:
                stats["drop_non_prod_effort"] += 1
                continue
            if rec.get("strip_system_in_pack") is not False:
                stats["drop_strip_system_flag"] += 1
                continue
            if str(rec.get("kind") or "generated").strip().lower() == "defensive_bcd":
                stats["drop_bcd_excluded"] += 1
                continue
            early = rec.get("stopped_early_reason")
            if early is not None and (not isinstance(early, str) or not EARLY_REASON_RE.match(early)):
                stats["drop_invalid_stopped_early_reason"] += 1
                continue

            prov_err = _check_public_source_provenance(rec)
            if prov_err is not None:
                stats[f"drop_provenance_{prov_err}"] += 1
                continue

            rid = rec.get("id")
            if not isinstance(rid, str) or not rid.strip():
                raise RuntimeError(f"Missing/invalid string id at {disp}:{lineno}")
            exact_id = rid.strip()
            base_id = _canonical_base_id(exact_id)
            q_entry = approved_queues.get(exact_id)
            if q_entry is None:
                stats["drop_not_in_approved_queue"] += 1
                continue

            # Strict cryptographic binding to pinned queue row
            if rec.get("queue_sha256") != q_entry["queue_sha256"]:
                stats["drop_queue_sha_mismatch"] += 1
                continue
            if str(rec["source"]).strip() != q_entry["source"]:
                stats["drop_queue_source_mismatch"] += 1
                continue
            if rec.get("reasoning_effort") != q_entry["reasoning_effort"]:
                stats["drop_queue_effort_mismatch"] += 1
                continue
            if rec.get("target_context_band") != q_entry["context_band"]:
                stats["drop_queue_band_mismatch"] += 1
                continue
            if rec.get("qualifies_for_target_band") is not True:
                stats["drop_unqualified_flag"] += 1
                continue
            sha_bad = False
            for sha_k in ("prompt_sha256", "raw_prompt_sha256", "turn0_prompt_ids_sha256", "followup_sha256"):
                tv = rec.get(sha_k)
                if not (_is_valid_sha256_hex(tv) and tv == q_entry[sha_k]):
                    stats[f"drop_{sha_k}_mismatch"] += 1
                    sha_bad = True
                    break
            if sha_bad:
                continue

            p_ids = rec.get("prompt_token_ids")
            t_ids = rec.get("token_ids")
            if not _validate_id_list(p_ids, vocab_size) or not _validate_id_list(t_ids, vocab_size):
                stats["drop_invalid_token_ids"] += 1
                continue
            if len(p_ids) != q_entry["turn0_prompt_tokens"]:
                stats["drop_turn0_len_mismatch"] += 1
                continue
            got_t0_sha = hashlib.sha256(json.dumps(p_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
            if got_t0_sha != q_entry["turn0_prompt_ids_sha256"]:
                stats["drop_turn0_ids_sha_mismatch"] += 1
                continue

            if exact_id in seen_exact_ids or base_id in seen_base_ids:
                stats["drop_dup_id"] += 1
                continue

            tot_len = len(p_ids) + len(t_ids)
            req_min_len = max(args.min_doc_tokens, q_entry["min_keep_tokens"])
            if tot_len < req_min_len:
                stats["drop_below_queue_min_keep"] += 1
                continue
            if tot_len > 1_048_576:
                stats["drop_over_1m"] += 1
                continue
            if rec.get("measured_context_band") != _measured_band_for_len(tot_len):
                stats["drop_measured_band_mismatch"] += 1
                continue

            kind_name = classify_trace_kind(rec, tot_len)
            if kind_name == "defensive_bcd":
                stats["drop_bcd_classified"] += 1
                continue
            if kind_name not in KIND_TO_CODE:
                kind_name = "ultra_1m"

            full_ids, kr, num_turns, u_toks, a_toks, mt_err = _validate_and_build_multiturn_roles(
                rec=rec,
                q_entry=q_entry,
                p_ids=p_ids,
                t_ids=t_ids,
                fast_tok=fast_tok,
                ctrl_ids=ctrl_ids,
                min_uniq8=args.min_uniq8,
                kind_name=kind_name,
            )
            if mt_err is not None:
                stats[mt_err] += 1
                continue

            # Ensure ZERO cross-session chapter seed reuse against exclusions or accepted docs
            used_ch_ids: list[str] = list(rec.get("chapter_seed_ids") or [])
            if any(
                (csid in seen_exact_ids or _canonical_base_id(csid) in seen_base_ids)
                for csid in used_ch_ids
            ):
                stats["drop_dup_chapter_seed_id"] += 1
                continue

            doc_hash = hashlib.sha256(np.asarray(full_ids, dtype=np.uint32).tobytes()).hexdigest()
            if doc_hash in seen_doc_hashes:
                stats["drop_dup_doc_hash"] += 1
                continue
            if decontam.is_contaminated(full_ids):
                stats["drop_decontam_prepack"] += 1
                continue

            # Exact-fit FFD routing (`len(full_ids) <= b_len`): retains exact 262144 / 524288 / 1048576 docs
            chosen_key: str | None = None
            for b_key, b_len in PACK_BUCKETS:
                if len(full_ids) <= b_len:
                    chosen_key = b_key
                    break
            if chosen_key is None:
                stats["drop_over_1m"] += 1
                continue

            seen_exact_ids.add(exact_id)
            seen_base_ids.add(base_id)
            for csid in used_ch_ids:
                seen_exact_ids.add(csid)
                seen_base_ids.add(_canonical_base_id(csid))
            seen_doc_hashes.add(doc_hash)
            bucket_docs[chosen_key].append((full_ids, kr))
            kind_counts[kind_name] += 1
            pillar_counts[str(rec.get("pillar") or rec.get("domain") or "unknown")] += 1
            stats[f"accepted_{chosen_key}_docs"] += 1
            stats[f"accepted_{chosen_key}_user_tokens"] += u_toks
            stats[f"accepted_{chosen_key}_assistant_tokens"] += a_toks
            stats["accepted_total_docs"] += 1
            stats["accepted_total_turns"] += num_turns
            stats["accepted_total_user_tokens"] += u_toks
            stats["accepted_total_assistant_tokens"] += a_toks

        if file_rows == 0:
            raise RuntimeError(f"Input trace file contained zero records: {disp}")

    if not input_inventory_observed:
        raise RuntimeError("No .jsonl input files ingested from --inputs")
    missing_inv = sorted(set(expected_inventory.keys()) - set(input_inventory_observed.keys()))
    if missing_inv:
        raise RuntimeError(f"Missing {len(missing_inv)} expected input shard(s): {missing_inv[:5]}")
    extra_inv = sorted(set(input_inventory_observed.keys()) - set(expected_inventory.keys()))
    if extra_inv:
        raise RuntimeError(f"Unexpected extra input shard(s) not in inventory: {extra_inv[:5]}")

    missing_buckets = [b for b in required_buckets if not bucket_docs[b]]
    if missing_buckets:
        raise RuntimeError(
            f"Incomplete release: required bucket(s) have 0 surviving documents: {missing_buckets} "
            f"(stats={dict(stats)})"
        )
    tot_surviving_tokens = stats["accepted_total_user_tokens"] + stats["accepted_total_assistant_tokens"]
    if tot_surviving_tokens < args.min_release_tokens:
        raise RuntimeError(
            f"Incomplete release: surviving tokens {tot_surviving_tokens} < --min-release-tokens {args.min_release_tokens}"
        )

    out_dfd, canonical_out_dir = _open_trusted_output_dir(args.out_dir)
    lock_fd = -1
    try:
        lock_fd = os.open(
            ".nvfp4_longctx_publish.lock",
            os.O_RDWR | os.O_CREAT | _O_NOFOLLOW | _O_NONBLOCK,
            0o600,
            dir_fd=out_dfd,
        )
        if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
            raise RuntimeError("Publish lock path is not a regular file")
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        gen_tag = f"nvfp4_longctx_gen_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}_{secrets.token_hex(4)}"
        stage_name = f".{gen_tag}.staging.{secrets.token_hex(6)}"
        tmp_manifest_name = f".NVFP4_LONGCTX_ACTIVE_MANIFEST.{os.getpid()}.{secrets.token_hex(6)}.tmp"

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
                staged_real_tokens = 0

                for b_idx, (b_key, b_len) in enumerate(PACK_BUCKETS):
                    docs = bucket_docs[b_key]
                    if not docs:
                        continue
                    m_pack, files_pack = _stage_verified_pack_dirfd(
                        docs=docs,
                        seq_len=b_len,
                        stage_dfd=stage_dfd,
                        pack_dirname=f"{b_key}.pack",
                        decontam=decontam,
                        seed=args.seed + b_idx,
                        min_uniq8=args.min_uniq8,
                    )
                    rel_pack = f"{gen_tag}/{b_key}.pack"
                    receipt_packs[b_key] = {
                        "pack_dir_rel": rel_pack,
                        "manifest": m_pack,
                        "files": files_pack,
                    }
                    active_packs[b_key] = {
                        "pack_dir_rel": rel_pack,
                        "seq_len": b_len,
                        "packs": m_pack["packs"],
                        "documents": m_pack["documents"],
                        "real_tokens": m_pack["real_tokens"],
                        "pad_pct": m_pack["pad_pct"],
                    }
                    staged_real_tokens += int(m_pack["real_tokens"])

                # Re-verify release completeness gates on staged pack manifests BEFORE publication!
                missing_staged = [b for b in required_buckets if b not in active_packs]
                if missing_staged:
                    raise RuntimeError(f"Missing required staged pack bucket(s): {missing_staged}")
                if staged_real_tokens < args.min_release_tokens:
                    raise RuntimeError(
                        f"Staged real_tokens {staged_real_tokens} < --min-release-tokens {args.min_release_tokens}"
                    )

                tot_u = stats["accepted_total_user_tokens"]
                tot_a = stats["accepted_total_assistant_tokens"]
                receipt = {
                    "mode": "pack-nvfp4-longctx",
                    "generation_id": gen_tag,
                    "allowed_vllm_backends": sorted(ALLOWED_VLLM_BACKENDS),
                    "pinned_vllm_model_revision": PINNED_INKLING_MINI_REVISION,
                    "required_finish_reason": "stop",
                    "required_sampling": {"temperature": 1.0, "top_p": 1.0, "efforts": sorted(ALLOWED_PROD_EFFORTS)},
                    "exact_fit_routing": True,
                    "loss_mask_note": LOSS_MASK_NOTE,
                    "min_doc_tokens": int(args.min_doc_tokens),
                    "min_release_tokens": int(args.min_release_tokens),
                    "required_buckets": required_buckets,
                    "staged_real_tokens": staged_real_tokens,
                    "min_assistant_fraction": MIN_ASSISTANT_FRACTION,
                    "actual_assistant_fraction": round(tot_a / max(1, tot_u + tot_a), 4),
                    "min_uniq8": float(args.min_uniq8),
                    "verified_v3_files": verified_v3,
                    "approved_queues": queue_meta,
                    "exclusions": excl_meta,
                    "input_inventory_enforced": True,
                    "input_files_count": len(input_inventory_observed),
                    "inputs_inventory": input_inventory_observed,
                    "filter_stats": dict(stats),
                    "pillar_counts": dict(pillar_counts),
                    "kind_counts": dict(kind_counts),
                    "packs": receipt_packs,
                    "wall_s": round(time.time() - t0, 1),
                }
                receipt_bytes = (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode("utf-8")
                receipt_sha, _ = _write_exclusive_fsync_verify(
                    stage_dfd, "NVFP4_LONGCTX_RECEIPT.json", memoryview(receipt_bytes)
                )
                os.fsync(stage_dfd)
            finally:
                os.close(stage_dfd)

            _rename_noreplace_dirfd(out_dfd, stage_name, out_dfd, gen_tag)
            gen_published = True
            os.fsync(out_dfd)

            active_manifest = {
                "schema_version": 3,
                "active_generation": gen_tag,
                "generation_dir_rel": gen_tag,
                "receipt_path_rel": f"{gen_tag}/NVFP4_LONGCTX_RECEIPT.json",
                "receipt_sha256": receipt_sha,
                "allowed_vllm_backends": sorted(ALLOWED_VLLM_BACKENDS),
                "pinned_vllm_model_revision": PINNED_INKLING_MINI_REVISION,
                "required_finish_reason": "stop",
                "exact_fit_routing": True,
                "loss_mask_note": LOSS_MASK_NOTE,
                "min_uniq8": float(args.min_uniq8),
                "min_assistant_fraction": MIN_ASSISTANT_FRACTION,
                "required_buckets": required_buckets,
                "min_release_tokens": int(args.min_release_tokens),
                "staged_real_tokens": staged_real_tokens,
                "packs": active_packs,
                "published_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            manifest_bytes = (json.dumps(active_manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
            _write_exclusive_fsync_verify(
                out_dfd,
                tmp_manifest_name,
                memoryview(manifest_bytes),
                on_created=_mark_tmp_manifest_created,
            )

            try:
                existing_m_st = os.stat("NVFP4_LONGCTX_ACTIVE_MANIFEST.json", dir_fd=out_dfd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if not stat.S_ISREG(existing_m_st.st_mode):
                    raise RuntimeError("Existing NVFP4_LONGCTX_ACTIVE_MANIFEST.json is not a regular file")

            manifest_switch_attempted = True
            os.rename(
                tmp_manifest_name,
                "NVFP4_LONGCTX_ACTIVE_MANIFEST.json",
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
                try:
                    _unlink_tree_dirfd(out_dfd, gen_tag)
                    os.fsync(out_dfd)
                except OSError:
                    pass
            elif gen_published and manifest_switch_attempted and not manifest_switched:
                # Ambiguous manifest switch: NEVER delete the published generation on uncertain proof!
                print(
                    f"[pack-longctx] WARNING: ambiguous manifest switch failure; preserving generation {gen_tag!r}",
                    file=sys.stderr,
                    flush=True,
                )
            raise
    finally:
        if lock_fd >= 0:
            os.close(lock_fd)
        os.close(out_dfd)

    print(
        json.dumps({"manifest_root": str(canonical_out_dir), **active_manifest}, indent=2, allow_nan=False),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

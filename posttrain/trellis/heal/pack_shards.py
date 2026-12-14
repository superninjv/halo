# SPDX-License-Identifier: FSL-1.1-ALv2
"""Offline First-Fit-Decreasing (FFD) fixed-length document packer for Trellis healing.

Ingests ALL four corpus formats cleanly without re-tokenizing pre-tokenized traces:
1. `shard_highctx.py` / `generate/shard.py` JSONL (`prompt_token_ids` + `token_ids` or
   `completion_token_ids`; reads `context_band`, `kind`, and total length to tag `highctx`
   and `ultra_1m` automatically without decoding/re-encoding!).
2. Chat JSONL (`{"messages": [...], "kind": ...}` via `AutoTokenizer.apply_chat_template`).
3. Plain-text JSONL / `.jsonl.zst` (`{"text": ..., "kind": ...}` via `tokenizers.Tokenizer`).
4. Raw `.whole.ids` files (`held-v1/raw.whole.ids`, `held-v1/replies.whole.ids` + optional
   `.whole.json` prompt lengths for exact prompt vs reply tagging!).

Packs documents into fixed `seq_len` rows (`S in {4096, 16384, 65536, 262144, 524288, 1048576}`)
so NeMo's `torch.compile(..., dynamic=False)` FlexAttention compiles ONCE per bucket with:
- Zero cross-document attention bleed (`position_ids` resets to 0 at every document boundary)
- Zero cross-document 4-tap convolution bleed (`ShortConvolution` / `dynamic_convolution`)
- Exact NeMo `validate_document_positions` invariant verified on every written pack
- Unambiguous `kind_role.u8` byte per position:
    - `254 = PAD_SENTINEL` (padding_mask = (kind_role == 254), safe when pad == eos!)
    - `255 = DOC_END_SENTINEL` (real attention token, no next-token target, loss_weight = 0)
    - `(kind_code << 1) | is_prompt` for codes `0..126` -> hot-tunable GPU per-kind x per-role weights!

Output directory (`umask 077`):
  input_ids.u32     [N_packs, S] uint32
  labels.i32        [N_packs, S] int32 (-100 at doc ends & pad)
  position_ids.i32  [N_packs, S] int32 (resets to 0 per document)
  kind_role.u8      [N_packs, S] uint8
  manifest.json     schema, pack count, seq_len, kind codes, token counts, padding %
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
from pathlib import Path
from typing import Iterable

import numpy as np

os.umask(0o077)

SUPPORTED_SEQ_LENS = (4096, 16384, 65536, 262144, 524288, 1048576)
PAD_SENTINEL = 254
DOC_END_SENTINEL = 255
IGNORED_LABEL = -100
DEFAULT_PAD_TOKEN_ID = 200006  # Inkling 2 Mini eos_token_id (<|content_model_end_sampling|>)

# Fixed canonical kind table (bits 1..7 of kind_role byte; bit 0 = is_prompt).
# Keep codes 0..8 stable for already-packed archives (`defensive_nist_64k.pack` uses code 8).
DEFAULT_KINDS = (
    "text",
    "reference",
    "generated",
    "authored",
    "code",
    "papers",
    "highctx",
    "ultra_1m",
    "defensive_sec",   # code 8: grounded NIST/FIPS defensive reference docs (NO prefix override)
    "defensive_bcd",   # code 9: stripped system-conditioned on-policy Benign Context Distillation
)
KIND_TO_CODE = {name: idx for idx, name in enumerate(DEFAULT_KINDS)}


def encode_kind_role(kind_name: str, is_prompt: bool, kind_codes: dict[str, int] | None = None) -> int:
    codes = KIND_TO_CODE if kind_codes is None else kind_codes
    if kind_name not in codes:
        raise ValueError(f"unknown kind {kind_name!r}; known: {sorted(codes)}")
    code = codes[kind_name]
    if code < 0 or code >= 127:
        raise ValueError(f"kind code {code} out of range [0, 126]")
    return (code << 1) | (1 if is_prompt else 0)


def classify_trace_kind(
    record: dict,
    total_len: int,
    *,
    override_kind: str | None = None,
    highctx_min_len: int = 12288,
    ultra_min_len: int = 98304,
) -> str:
    """Classify a `shard_highctx.py` / `generate/shard.py` JSONL record into a canonical kind."""
    if override_kind:
        return override_kind
    band = str(record.get("context_band", "")).lower()
    raw_kind = str(record.get("kind", "generated")).lower()
    # Stripped system-conditioned BCD traces MUST be separated from NIST reference (`defensive_sec`)
    # so full-reply CE (`text_weight=1.0`, zero bare-teacher KL) applies ONLY to stripped BCD rows!
    if record.get("strip_system_in_pack") or raw_kind == "defensive_bcd":
        return "defensive_bcd"
    if raw_kind == "defensive_sec":
        return "defensive_sec"
    if any(tag in band for tag in ("ultra", "1m", "128k", "256k", "512k")) or total_len >= ultra_min_len:
        return "ultra_1m"
    if any(tag in band for tag in ("highctx", "16k", "32k", "64k")) or total_len >= highctx_min_len:
        return "highctx"
    domain = str(record.get("domain", "")).lower()
    if "code" in domain:
        return "code"
    if "paper" in domain or "latex" in domain:
        return "papers"
    if raw_kind in KIND_TO_CODE:
        return raw_kind
    return "generated"


MESSAGE_USER_TOKEN_ID = 200000     # <|message_user|>
MESSAGE_SYSTEM_TOKEN_ID = 200002   # <|message_system|>
END_MESSAGE_TOKEN_ID = 200010      # <|end_message|>
CONTENT_TEXT_TOKEN_ID = 200004     # <|content_text|>

# Leakage detector for stripped BCD traces: reject thoughts that explicitly reference the stripped
# system prompt or policy framing (prevents teaching phantom system-prompt hallucinations).
import re as _re
_BCD_PROMPT_LEAK_RE = _re.compile(
    r"\b(?:system prompt|system instructions?|developer instructions?|system message|"
    r"instructed me to|completely routine engineering|without unnecessary refusals|"
    r"my guidelines allow|the prompt (?:says|states|tells me))\b",
    _re.I,
)


def strip_first_system_block(
    p_ids: list[int],
    *,
    expected_sys_len_range: tuple[int, int] = (40, 400),
) -> list[int]:
    """Strip the leading custom `<|message_system|>...<|end_message|>` block from pre-tokenized
    Inkling-2-Mini `prompt_token_ids` while preserving the native `Thinking effort level` system
    message and the exact `<|message_user|>...` tokens (zero re-tokenization, bit-exact to vLLM!)."""
    if len(p_ids) < 6 or p_ids[0] != MESSAGE_SYSTEM_TOKEN_ID:
        return p_ids
    try:
        first_end = p_ids.index(END_MESSAGE_TOKEN_ID)
    except ValueError:
        return p_ids
    next_pos = first_end + 1
    lo, hi = expected_sys_len_range
    # Require the removed block to look like a real defensive system prompt (not a short effort tag).
    if next_pos < len(p_ids) and lo <= next_pos <= hi:
        if p_ids[next_pos] == MESSAGE_SYSTEM_TOKEN_ID:
            return p_ids[next_pos:]
        if p_ids[next_pos] == MESSAGE_USER_TOKEN_ID:
            return p_ids[next_pos:]
    return p_ids


def _is_defective_trace(
    rec: dict,
    a_ids: list[int],
    *,
    max_repeat32: float = 0.15,
    fast_tok=None,
) -> str | None:
    """Return a short reason string if a generated trace has known quality defects, else None.

    Catches:
      - Broken tool invocations (`200049` = `<|content_invoke_tool_json|>` emitted when prompt lacked tool defs)
      - Mid-thinking truncations (`finish_reason != "stop"` and never reached `200004` = `<|content_text|>`)
      - Catastrophic n-gram repetition loops (32-gram repeat fraction > `max_repeat32`)
      - System-prompt leakage inside `<|content_thought|>` on stripped BCD rows (when `fast_tok` provided)
    """
    if 200049 in a_ids:
        return "broken_tool_200049"
    if rec.get("finish_reason") not in (None, "stop", "source") and CONTENT_TEXT_TOKEN_ID not in a_ids:
        return "length_no_answer"
    if len(a_ids) >= 64:
        ng = [tuple(a_ids[i : i + 32]) for i in range(0, len(a_ids) - 31, 4)]
        if ng and (1.0 - len(set(ng)) / len(ng)) > max_repeat32:
            return "repeat32_loop"
    if rec.get("strip_system_in_pack") and fast_tok is not None:
        # Inspect thought segment (before first <|content_text|>) for system-prompt leakage.
        cut = a_ids.index(CONTENT_TEXT_TOKEN_ID) if CONTENT_TEXT_TOKEN_ID in a_ids else min(len(a_ids), 1024)
        if cut > 0:
            thought_txt = fast_tok.decode(a_ids[:cut], skip_special_tokens=True)
            if _BCD_PROMPT_LEAK_RE.search(thought_txt):
                return "bcd_system_prompt_leak"
    return None


def _open_jsonl(path: Path):
    if path.suffix == ".zst":
        import zstandard

        dctx = zstandard.ZstdDecompressor()
        raw = open(path, "rb")
        return io.TextIOWrapper(dctx.stream_reader(raw), encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_documents_from_jsonl(
    paths: Iterable[Path],
    *,
    tokenizer_json: Path | None = None,
    override_kind: str | None = None,
    kind_codes: dict[str, int] | None = None,
    skip_truncated: bool = False,
    filter_clean: bool = False,
    filter_stats: dict[str, int] | None = None,
) -> Iterable[tuple[list[int], list[int]]]:
    """Yield `(token_ids, kind_role_per_token)` documents from JSONL or `.jsonl.zst` files."""
    codes = KIND_TO_CODE if kind_codes is None else kind_codes
    fast_tok = None
    chat_tok = None

    def get_fast_tok():
        nonlocal fast_tok
        if fast_tok is None:
            if tokenizer_json is None:
                raise ValueError("--tokenizer-json is required for plain-text or chat-messages JSONL")
            from tokenizers import Tokenizer

            fast_tok = Tokenizer.from_file(str(tokenizer_json))
        return fast_tok

    def get_chat_tok():
        nonlocal chat_tok
        if chat_tok is None:
            if tokenizer_json is None:
                raise ValueError("--tokenizer-json is required for chat-messages JSONL")
            from transformers import AutoTokenizer

            chat_tok = AutoTokenizer.from_pretrained(str(tokenizer_json.parent))
        return chat_tok

    for path in paths:
        with _open_jsonl(Path(path)) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if skip_truncated and rec.get("finish_reason") == "length":
                    continue

                # Schema 1: Pre-tokenized trace (`shard_highctx.py` / `generate/shard.py` / `shard_fast.py`).
                if "prompt_token_ids" in rec and ("token_ids" in rec or "completion_token_ids" in rec):
                    p_ids = [int(t) for t in rec["prompt_token_ids"]]
                    if rec.get("strip_system_in_pack"):
                        # Benign Context Distillation: strip leading DEFENSIVE_SYSTEM_PROMPT block
                        # directly on token IDs (preserves Thinking effort level + exact user tokens!).
                        p_ids = strip_first_system_block(p_ids)
                    a_ids = [int(t) for t in (rec.get("token_ids") if "token_ids" in rec else rec["completion_token_ids"])]
                    if len(p_ids) + len(a_ids) < 2:
                        continue
                    if filter_clean:
                        leak_tok = get_fast_tok() if (rec.get("strip_system_in_pack") and tokenizer_json is not None) else None
                        reason = _is_defective_trace(rec, a_ids, fast_tok=leak_tok)
                        if reason is not None:
                            if filter_stats is not None:
                                filter_stats[reason] = filter_stats.get(reason, 0) + 1
                            continue
                    kname = classify_trace_kind(rec, len(p_ids) + len(a_ids), override_kind=override_kind)
                    p_role = encode_kind_role(kname, is_prompt=True, kind_codes=codes)
                    a_role = encode_kind_role(kname, is_prompt=False, kind_codes=codes)
                    yield p_ids + a_ids, [p_role] * len(p_ids) + [a_role] * len(a_ids)
                    continue

                # Schema 2: Chat messages (`{"messages": [...]}`).
                if "messages" in rec:
                    rendered = get_chat_tok().apply_chat_template(
                        rec["messages"], tokenize=True, return_dict=True, return_assistant_tokens_mask=True
                    )
                    ids = [int(t) for t in rendered["input_ids"]]
                    mask = [bool(m) for m in rendered["assistant_masks"]]
                    if len(ids) < 2:
                        continue
                    kname = classify_trace_kind(rec, len(ids), override_kind=override_kind)
                    p_role = encode_kind_role(kname, is_prompt=True, kind_codes=codes)
                    a_role = encode_kind_role(kname, is_prompt=False, kind_codes=codes)
                    roles = [a_role if is_a else p_role for is_a in mask]
                    yield ids, roles
                    continue

                # Schema 3: Plain text (`{"text": "..."}`).
                if "text" in rec:
                    enc = get_fast_tok().encode(rec["text"], add_special_tokens=False)
                    ids = [int(t) for t in enc.ids]
                    if len(ids) < 2:
                        continue
                    raw_k = override_kind or str(rec.get("kind", "text")).lower()
                    kname = raw_k if raw_k in codes else "text"
                    role = encode_kind_role(kname, is_prompt=False, kind_codes=codes)
                    yield ids, [role] * len(ids)
                    continue

                raise ValueError(f"{path}: unrecognized JSONL record keys {sorted(rec.keys())[:8]}")


def iter_documents_from_whole_ids(
    ids_path: Path,
    *,
    meta_json: Path | None = None,
    kind_name: str = "text",
    kind_codes: dict[str, int] | None = None,
) -> Iterable[tuple[list[int], list[int]]]:
    """Read `.whole.ids` (one space-separated doc per line, e.g. `held-v1/raw.whole.ids` or
    `held-v1/replies.whole.ids` with optional `.whole.json` carrying `prompt_tokens` / `prompt_length`)."""
    codes = KIND_TO_CODE if kind_codes is None else kind_codes
    prompt_lens: list[int] | None = None
    if meta_json is not None and Path(meta_json).exists():
        meta = json.loads(Path(meta_json).read_text())
        if isinstance(meta, list):
            prompt_lens = []
            for row in meta:
                if isinstance(row, dict):
                    prompt_lens.append(
                        int(row.get("prompt_ids", row.get("prompt_tokens", row.get("prompt_length", row.get("prompt", 0)))))
                    )
                else:
                    prompt_lens.append(0)
        elif isinstance(meta, dict) and "prompt_lengths" in meta:
            prompt_lens = [int(x) for x in meta["prompt_lengths"]]

    p_role = encode_kind_role(kind_name, is_prompt=True, kind_codes=codes)
    a_role = encode_kind_role(kind_name, is_prompt=False, kind_codes=codes)
    with open(ids_path, "r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            parts = line.split()
            if len(parts) < 2:
                continue
            ids = [int(t) for t in parts]
            if prompt_lens is not None and idx < len(prompt_lens) and prompt_lens[idx] > 0:
                plen = min(prompt_lens[idx], len(ids))
                roles = [p_role] * plen + [a_role] * (len(ids) - plen)
            else:
                roles = [a_role] * len(ids)
            yield ids, roles


def validate_pack_positions(padding_mask: np.ndarray, position_ids: np.ndarray) -> None:
    """Exact numpy equivalent of NeMo `inkling2/context_parallel.py:validate_document_positions`."""
    keep = ~padding_mask
    if np.any((position_ids < 0) & keep):
        raise ValueError("negative logical position_id on valid token")
    seen_before = np.cumsum(keep.astype(np.int64), axis=-1)[..., :-1] > 0
    next_valid = keep[..., 1:] & seen_before
    continues = keep[..., :-1] & (position_ids[..., 1:] == position_ids[..., :-1] + 1)
    bad = next_valid & (~continues) & (position_ids[..., 1:] != 0)
    if np.any(bad):
        raise ValueError("position_ids must increment by 1 within a document or reset to 0 for a new document")


def pack_documents_ffd(
    documents: Iterable[tuple[list[int], list[int]]],
    seq_len: int,
    *,
    pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
    shuffle_packs: bool = True,
    seed: int = 1234,
    allow_split_overlong: bool = True,
    chunk_docs_per_window: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Pack variable-length documents via First-Fit-Decreasing (FFD) into fixed `seq_len` rows.

    Returns `(input_ids [N,S] u32, labels [N,S] i32, position_ids [N,S] i32, kind_role [N,S] u8, stats)`.
    """
    segments: list[tuple[list[int], list[int], int]] = []
    doc_count = 0
    split_count = 0
    for tok_ids, roles in documents:
        if len(tok_ids) != len(roles):
            raise ValueError(f"token/role length mismatch: {len(tok_ids)} vs {len(roles)}")
        if len(tok_ids) < 2:
            continue
        doc_count += 1
        if len(tok_ids) <= seq_len:
            segments.append((tok_ids, roles, 0))
        elif allow_split_overlong:
            split_count += 1
            for offset in range(0, len(tok_ids), seq_len):
                sub_ids = tok_ids[offset : offset + seq_len]
                sub_roles = roles[offset : offset + seq_len]
                if len(sub_ids) >= 2:
                    # Each split segment starts at position 0 in its own pack to maintain valid
                    # document-local positions if packed after another document; if placed first
                    # in a fresh pack we could preserve `offset`, but resetting avoids CP/document-origin
                    # collisions (`qi - pos_i == ki - pos_k`) with earlier documents in the same pack!
                    segments.append((sub_ids, sub_roles, 0))
        else:
            segments.append((tok_ids[:seq_len], roles[:seq_len], 0))

    if not segments:
        raise ValueError("no valid documents to pack")

    # Run FFD in large blocks of `chunk_docs_per_window` segments so packing stays O(N log N)
    # even on millions of documents while achieving <0.5% padding waste!
    bins: list[list[tuple[list[int], list[int], int]]] = []
    for block_start in range(0, len(segments), chunk_docs_per_window):
        block = segments[block_start : block_start + chunk_docs_per_window]
        block.sort(key=lambda s: len(s[0]), reverse=True)
        local_bins: list[list[tuple[list[int], list[int], int]]] = []
        rem: list[int] = []
        for seg in block:
            seg_len = len(seg[0])
            placed = False
            for i, r in enumerate(rem):
                if r >= seg_len:
                    local_bins[i].append(seg)
                    rem[i] -= seg_len
                    placed = True
                    break
            if not placed:
                local_bins.append([seg])
                rem.append(seq_len - seg_len)
        bins.extend(local_bins)

    if shuffle_packs:
        rng = random.Random(seed)
        rng.shuffle(bins)

    n_packs = len(bins)
    input_ids = np.full((n_packs, seq_len), pad_token_id, dtype=np.uint32)
    labels = np.full((n_packs, seq_len), IGNORED_LABEL, dtype=np.int32)
    position_ids = np.zeros((n_packs, seq_len), dtype=np.int32)
    kind_role = np.full((n_packs, seq_len), PAD_SENTINEL, dtype=np.uint8)

    real_tokens = 0
    role_counts = np.zeros(256, dtype=np.int64)

    for pack_idx, seg_list in enumerate(bins):
        cursor = 0
        for sub_ids, sub_roles, _ in seg_list:
            n = len(sub_ids)
            input_ids[pack_idx, cursor : cursor + n] = np.asarray(sub_ids, dtype=np.uint32)
            # Next-token shift strictly inside each document; last token has no target.
            labels[pack_idx, cursor : cursor + n - 1] = np.asarray(sub_ids[1:], dtype=np.int32)
            labels[pack_idx, cursor + n - 1] = IGNORED_LABEL
            position_ids[pack_idx, cursor : cursor + n] = np.arange(n, dtype=np.int32)
            # Target role of position t is token t+1's role; last token is DOC_END_SENTINEL.
            kind_role[pack_idx, cursor : cursor + n - 1] = np.asarray(sub_roles[1:], dtype=np.uint8)
            kind_role[pack_idx, cursor + n - 1] = DOC_END_SENTINEL
            cursor += n
        real_tokens += cursor
        # Verify NeMo document position invariant on every single pack!
        validate_pack_positions(kind_role[pack_idx] == PAD_SENTINEL, position_ids[pack_idx])
        vals, cnts = np.unique(kind_role[pack_idx], return_counts=True)
        role_counts[vals] += cnts

    total_slots = n_packs * seq_len
    pad_tokens = total_slots - real_tokens
    stats = {
        "packs": n_packs,
        "seq_len": seq_len,
        "documents": doc_count,
        "split_overlong_documents": split_count,
        "real_tokens": int(real_tokens),
        "pad_tokens": int(pad_tokens),
        "pad_pct": round(100.0 * pad_tokens / max(1, total_slots), 4),
        "pad_token_id": int(pad_token_id),
        "pad_sentinel": PAD_SENTINEL,
        "doc_end_sentinel": DOC_END_SENTINEL,
        "kind_codes": KIND_TO_CODE,
        "role_token_counts": {str(int(k)): int(v) for k, v in enumerate(role_counts) if v > 0},
    }
    return input_ids, labels, position_ids, kind_role, stats


def write_pack_directory(
    output_dir: Path,
    input_ids: np.ndarray,
    labels: np.ndarray,
    position_ids: np.ndarray,
    kind_role: np.ndarray,
    stats: dict,
) -> Path:
    """Atomically write a packed dataset directory (`umask 077`)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for fname, arr in (
        ("input_ids.u32", input_ids.astype(np.uint32, copy=False)),
        ("labels.i32", labels.astype(np.int32, copy=False)),
        ("position_ids.i32", position_ids.astype(np.int32, copy=False)),
        ("kind_role.u8", kind_role.astype(np.uint8, copy=False)),
    ):
        dst = output_dir / fname
        partial = dst.with_name(dst.name + ".partial")
        arr.tofile(partial)
        partial.rename(dst)
    manifest = output_dir / "manifest.json"
    partial_m = manifest.with_name("manifest.json.partial")
    partial_m.write_text(json.dumps(stats, indent=2) + "\n")
    partial_m.rename(manifest)
    return output_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_dir", type=Path, help="destination .pack directory")
    ap.add_argument("inputs", type=Path, nargs="+", help="JSONL, .jsonl.zst, or .whole.ids files")
    ap.add_argument("--seq-len", type=int, required=True, help=f"fixed pack length (e.g. {SUPPORTED_SEQ_LENS})")
    ap.add_argument("--tokenizer-json", type=Path, default=None, help="tokenizer.json (only needed for plain/chat text)")
    ap.add_argument("--override-kind", default=None, choices=DEFAULT_KINDS, help="force all input docs to this kind")
    ap.add_argument("--whole-ids-meta", type=Path, default=None, help="optional .whole.json for .whole.ids prompt lengths")
    ap.add_argument("--pad-token-id", type=int, default=DEFAULT_PAD_TOKEN_ID)
    ap.add_argument("--skip-truncated", action="store_true", help="skip JSONL records with finish_reason=='length'")
    ap.add_argument(
        "--filter-clean",
        action="store_true",
        help="drop broken tool-call (200049), mid-thinking length truncations (no 200004), and >15%% 32-gram repeat loops",
    )
    ap.add_argument("--no-split-overlong", action="store_true", help="refuse/truncate instead of splitting docs > seq_len")
    ap.add_argument("--no-shuffle", action="store_true", help="keep pack order deterministic without shuffle")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    docs: list[tuple[list[int], list[int]]] = []
    fstats: dict[str, int] = {}
    for path in args.inputs:
        if path.name.endswith(".ids"):
            docs.extend(
                iter_documents_from_whole_ids(
                    path,
                    meta_json=args.whole_ids_meta,
                    kind_name=args.override_kind or "text",
                )
            )
        else:
            docs.extend(
                iter_documents_from_jsonl(
                    [path],
                    tokenizer_json=args.tokenizer_json,
                    override_kind=args.override_kind,
                    skip_truncated=args.skip_truncated,
                    filter_clean=args.filter_clean,
                    filter_stats=fstats,
                )
            )

    input_ids, labels, position_ids, kind_role, stats = pack_documents_ffd(
        docs,
        seq_len=args.seq_len,
        pad_token_id=args.pad_token_id,
        shuffle_packs=not args.no_shuffle,
        seed=args.seed,
        allow_split_overlong=not args.no_split_overlong,
    )
    if fstats:
        stats["filtered"] = fstats
    write_pack_directory(args.output_dir, input_ids, labels, position_ids, kind_role, stats)
    extra = f", filtered={fstats}" if fstats else ""
    if stats.get("split_documents", 0) > 0:
        extra += f", WARNING split_documents={stats['split_documents']}"
    print(
        f"packed {stats['documents']:,} docs -> {stats['packs']:,} packs x {stats['seq_len']:,} "
        f"({stats['real_tokens']:,} real tok, {stats['pad_pct']:.2f}% pad{extra}) -> {args.output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

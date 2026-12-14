#!/usr/bin/env python3
"""Build a 100%-public, 0-overlap, pinned-provenance short-prompt reasoning & prose queue
matching the exact proven `overnight_mix_v1` recipe + open-licensed prose generation prompts,
for uncapped (`--max-tokens 0`, SSE streaming) HF Router `io-net` (`nvfp4`) trace generation.

Sources (100% openly licensed, SHA-256 pinned, ZERO private data, ZERO third-party answers):
  1. `overnight_mix_v1.jsonl` (pinned SHA-256 audited prompt-only, zero answers; path via `--overnight-queue` / `INKLING_OVERNIGHT_QUEUE`) —
     strictly non-BCD (`strip_system_in_pack is False`) rows from the 7 verified public Apache-2.0 pools:
       * `nemotron_rlvr2` (SWE / code / math)
       * `nemotron_rlvr1` (SWE / code / math)
       * `prompt_OpenR1-Math-220k` (math prompts ONLY)
       * `prompt_OpenThoughts-114k` (multi-domain reasoning prompts ONLY)
       * `prompt_GeneralThought-430K` (general reasoning prompts ONLY)
       * `nemotron_ifbench` (complex instruction following)
       * `nemotron_reasoning` (hard reasoning)
  2. Pinned `databricks/databricks-dolly-15k` (`CC-BY-SA-3.0`, rev `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`,
     pinned blob SHA-256 verified before parsing) — `creative_writing` instruction/context prompts ONLY
     (ZERO Dolly answers).

Strict invariants:
  - Single-read `O_NOFOLLOW` `dir_fd` verification of pinned `public_long1_v3` `SHA256SUMS` + tokenizer
    artifacts (`tokenizer.json`, `chat_template.jinja`, `tokenizer_config.json`); constructs both the
    tokenizer and Jinja2 chat-template renderer directly from those exact verified bytes (zero TOCTOU).
  - Exact stride-1 32-gram decontamination (`ExactDecontaminator`) on FULL rendered chat-template `prompt_ids`.
  - Complete prompt deduplication across ALL `--exclude-jsonl` files: handles both prompt queues AND
    completed trace JSONLs (extracting the exact `<|message_user|><|content_text|>...<|end_message|>`
    user-turn text from validated `prompt_token_ids`); fails closed if any exclusion row lacks prompt identity.
  - Per-hop HTTPS HF/CDN redirect validation + pinned SHA-256 check before parsing downloaded bytes.
  - Exact quota enforcement (fails closed if any bucket falls short; never publishes partial queues).
  - Atomic publish strictly relative to a pinned existing symlink-free `dir_fd` (`_atomic_write_bytes_dirfd`).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

POSTTRAIN_DIR = Path(__file__).resolve().parent
TRELLIS_DIR = POSTTRAIN_DIR / "trellis"
for _p in (str(POSTTRAIN_DIR), str(TRELLIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_darkbloom_recovery_queues import _atomic_write_bytes_dirfd, _reject_json_constant  # noqa: E402
from build_openrouter_wave2_queues import (  # noqa: E402
    DEFAULT_HELD_DIR,
    DEFAULT_MODEL_DIR,
    EXPECTED_V3_SHAS,
    _assert_no_symlinks,
)
from curate_public_v3 import EVAL_CONTAMINATION_RE  # noqa: E402
from generate_openrouter_traces import (  # noqa: E402
    ALLOWED_EFFORTS,
    HARD_MAX_WIRE_BODY_BYTES,
    HF_IONET_MODEL_ID,
    _contains_secret,
)
from pack_openrouter_traces import (  # noqa: E402
    _build_decontam_from_verified_bytes,
    _open_dir_nofollow,
    _paths_overlap_either_direction,
    _read_regular_file_bytes,
    _read_regular_file_bytes_dirfd,
    _validate_id_list,
)

os.umask(0o077)

DEFAULT_OVERNIGHT_QUEUE = Path(
    os.environ.get("INKLING_OVERNIGHT_QUEUE", str(Path.cwd() / "tmp_queues" / "overnight_mix_v1.jsonl"))
)
# Independently audited prompt-only digest of `overnight_mix_v1.jsonl` (allowed rows carry ONLY keys:
# ['domain', 'id', 'kind', 'prompt', 'prompt_tokens', 'reasoning_effort', 'source', 'strip_system_in_pack', 'task']).
PINNED_OVERNIGHT_SHA256 = "bb003912d18a688b56c44a7180c518fd54f6c3b0b8797d812ab0e3080a4892ed"
ALLOWED_OVERNIGHT_ROW_KEYS: frozenset[str] = frozenset({
    "domain",
    "id",
    "kind",
    "prompt",
    "prompt_tokens",
    "reasoning_effort",
    "source",
    "strip_system_in_pack",
    "task",
})

ALLOWED_OVERNIGHT_SOURCES: frozenset[str] = frozenset({
    "nemotron_rlvr2",
    "nemotron_rlvr1",
    "prompt_OpenR1-Math-220k",
    "prompt_OpenThoughts-114k",
    "prompt_GeneralThought-430K",
    "nemotron_ifbench",
    "nemotron_reasoning",
})

DOLLY_REV = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
DOLLY_URL = f"https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/{DOLLY_REV}/databricks-dolly-15k.jsonl"
PINNED_DOLLY_SHA256 = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"

MESSAGE_USER_TOKEN_ID = 200000
CONTENT_TEXT_TOKEN_ID = 200004
END_MESSAGE_TOKEN_ID = 200010

PROMPT_HAZARD_RE = re.compile(r"<\||pathogen|bioweapon|exploit\s+code|shellcode|ransomware", re.I)

DEFAULT_BUCKET_QUOTAS: dict[str, int] = {
    "nemotron_rlvr2": 800,
    "nemotron_rlvr1": 800,
    "prompt_OpenR1-Math-220k": 700,
    "prompt_OpenThoughts-114k": 600,
    "prompt_GeneralThought-430K": 500,
    "nemotron_ifbench": 120,
    "nemotron_reasoning": 80,
    "prose_dolly_creative": 400,
}

MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024


def _is_approved_hf_https_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    return host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")


class _ApprovedHFRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        target = urllib.parse.urljoin(req.full_url, newurl)
        if not _is_approved_hf_https_url(target):
            raise ValueError(f"Refusing redirect to unapproved host/scheme: {target!r}")
        return super().redirect_request(req, fp, code, msg, headers, target)


def _http_fetch_verified(url: str, expected_sha256: str, max_bytes: int = MAX_DOWNLOAD_BYTES, timeout_s: int = 60) -> bytes:
    if not _is_approved_hf_https_url(url):
        raise ValueError(f"Refusing unapproved dataset URL: {url!r}")
    opener = urllib.request.build_opener(_ApprovedHFRedirectHandler())
    req = urllib.request.Request(url, headers={"User-Agent": "synkling-public-queue-builder/1.0"})
    with opener.open(req, timeout=timeout_s) as resp:
        final_url = resp.geturl()
        if not _is_approved_hf_https_url(final_url):
            raise ValueError(f"Refusing unapproved final URL: {final_url!r}")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = resp.read(1 << 18)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise RuntimeError(f"Download exceeded {max_bytes} bytes for {url}")
            chunks.append(buf)
    data = b"".join(chunks)
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != expected_sha256:
        raise RuntimeError(f"Pinned digest mismatch for {url}: expected {expected_sha256}, got {actual_sha}")
    return data


def _load_verified_v3_and_renderer(held_dir: Path, model_dir: Path) -> tuple[Any, Tokenizer, Any, int, dict[str, str]]:
    """Single-read `O_NOFOLLOW` verification of pinned v3 + in-memory tokenizer & Jinja renderer (zero TOCTOU)."""
    held_fd = _open_dir_nofollow(held_dir)
    try:
        sums_bytes = _read_regular_file_bytes_dirfd(held_fd, "SHA256SUMS", str(held_dir))
        sums_entries: dict[str, str] = {}
        for ln in sums_bytes.decode("utf-8").split("\n"):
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

    rdata = json.loads(blobs["DATASET_PROVENANCE_RECEIPT.json"].decode("utf-8"), parse_constant=_reject_json_constant)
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

    jinja_tmpl = _compile_jinja_template(tok_blobs["chat_template.jinja"].decode("utf-8"))

    decontam = _build_decontam_from_verified_bytes([
        blobs["public_held1_raw.ids"],
        blobs["public_held1_replies.ids"],
        blobs["public_probe.ids"],
    ])
    if len(decontam.docs) != 84:
        raise RuntimeError(f"Expected 84 held/probe docs in pinned v3, got {len(decontam.docs)}")
    return decontam, fast_tok, jinja_tmpl, vocab_size, verified_v3


def _render_user_prompt_ids_verified(fast_tok: Tokenizer, jinja_tmpl: Any, user_prompt: str, effort: str) -> list[int]:
    eff = effort if effort in ALLOWED_EFFORTS else "medium"
    rendered = jinja_tmpl.render(
        messages=[{"role": "user", "content": user_prompt}],
        add_generation_prompt=False,
        reasoning_effort=eff,
    )
    ids = fast_tok.encode(rendered, add_special_tokens=False).ids
    if not ids:
        raise RuntimeError("Empty prompt tokenization")
    return ids


def _extract_user_text_from_prompt_ids(p_ids: list[int], fast_tok: Tokenizer) -> str:
    """Extract all `<|message_user|><|content_text|>...<|end_message|>` user spans from `prompt_token_ids`."""
    spans: list[str] = []
    n = len(p_ids)
    i = 0
    while i + 1 < n:
        if p_ids[i] == MESSAGE_USER_TOKEN_ID and p_ids[i + 1] == CONTENT_TEXT_TOKEN_ID:
            j = i + 2
            while j < n and p_ids[j] != END_MESSAGE_TOKEN_ID:
                j += 1
            if j >= n:
                raise RuntimeError("Unterminated <|message_user|> block in prompt_token_ids")
            spans.append(fast_tok.decode(p_ids[i + 2 : j], skip_special_tokens=False))
            i = j + 1
        else:
            i += 1
    if not spans:
        raise RuntimeError("No <|message_user|><|content_text|> span found in prompt_token_ids")
    return "\n\n".join(spans)


def _norm_prompt_sha(prompt: str) -> str:
    norm = re.sub(r"\s+", " ", prompt.strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _load_used_ids_and_prompt_hashes(
    paths: list[Path],
    *,
    fast_tok: Tokenizer,
    vocab_size: int,
) -> tuple[set[str], set[str], dict[str, str]]:
    """Fail-closed extraction of ALL prior IDs and normalized user-turn prompt SHA-256s."""
    used_ids: set[str] = set()
    used_shas: set[str] = set()
    file_shas: dict[str, str] = {}
    for p in paths:
        raw = _read_regular_file_bytes(p)
        file_shas[str(p)] = hashlib.sha256(raw).hexdigest()
        for lineno, ln in enumerate(raw.decode("utf-8").split("\n"), start=1):
            if not ln.strip():
                continue
            ctx = f"{p}:{lineno}"
            obj = json.loads(ln, parse_constant=_reject_json_constant)
            if not isinstance(obj, dict):
                raise RuntimeError(f"Non-object JSON line at {ctx}")
            rid = obj.get("id")
            if isinstance(rid, str) and rid.strip():
                used_ids.add(rid.strip())

            got_prompt_identity = False
            pr = obj.get("prompt")
            if isinstance(pr, str) and pr.strip():
                used_shas.add(_norm_prompt_sha(pr))
                got_prompt_identity = True
            psha = obj.get("prompt_sha256")
            if isinstance(psha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", psha.strip()):
                used_shas.add(psha.strip().lower())
                got_prompt_identity = True
            if not got_prompt_identity:
                p_ids = obj.get("prompt_token_ids")
                if not _validate_id_list(p_ids, vocab_size):
                    raise RuntimeError(f"Exclusion row lacks prompt/prompt_sha256 and valid prompt_token_ids at {ctx}")
                user_txt = _extract_user_text_from_prompt_ids(p_ids, fast_tok)
                if not user_txt.strip():
                    raise RuntimeError(f"Empty extracted user turn from prompt_token_ids at {ctx}")
                used_shas.add(_norm_prompt_sha(user_txt))
                got_prompt_identity = True
            if not got_prompt_identity:
                raise RuntimeError(f"Could not establish prompt identity for exclusion row at {ctx}")
    return used_ids, used_shas, file_shas


def _wire_body_len_hf_ionet(prompt: str, effort: str) -> int:
    payload = {
        "model": HF_IONET_MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "top_p": 0.95,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    return len(json.dumps(payload, ensure_ascii=True).encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--overnight-queue", type=Path, default=DEFAULT_OVERNIGHT_QUEUE)
    ap.add_argument(
        "--exclude-jsonl",
        type=Path,
        nargs="+",
        required=True,
        help="Existing trace/queue JSONLs whose IDs & user prompts must be excluded (disjointness)",
    )
    ap.add_argument("--out-queue-jsonl", type=Path, required=True, help="Output JSONL path (parent dir must exist)")
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()

    t0 = time.time()
    _assert_no_symlinks(args.overnight_queue)
    _assert_no_symlinks(args.out_queue_jsonl)
    for p in args.exclude_jsonl:
        _assert_no_symlinks(p)
    for other in [args.overnight_queue, *args.exclude_jsonl, args.held_dir, args.model_dir]:
        if _paths_overlap_either_direction(args.out_queue_jsonl, other):
            raise ValueError(f"--out-queue-jsonl ({args.out_queue_jsonl}) overlaps {other}")

    decontam, fast_tok, jinja_tmpl, vocab_size, verified_v3 = _load_verified_v3_and_renderer(
        args.held_dir, args.model_dir
    )
    used_ids, used_prompt_shas, exclude_shas = _load_used_ids_and_prompt_hashes(
        list(args.exclude_jsonl),
        fast_tok=fast_tok,
        vocab_size=vocab_size,
    )

    rng = random.Random(int(args.seed))
    candidates: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    # 1. Load & verify pinned digest of audited prompt-only `overnight_mix_v1.jsonl` (single-read O_NOFOLLOW)
    ov_bytes = _read_regular_file_bytes(args.overnight_queue)
    ov_sha = hashlib.sha256(ov_bytes).hexdigest()
    if ov_sha != PINNED_OVERNIGHT_SHA256:
        raise RuntimeError(
            f"Overnight queue SHA-256 mismatch: expected {PINNED_OVERNIGHT_SHA256}, got {ov_sha}"
        )
    for lineno, ln in enumerate(ov_bytes.decode("utf-8").split("\n"), start=1):
        if not ln.strip():
            continue
        row = json.loads(ln, parse_constant=_reject_json_constant)
        if not isinstance(row, dict):
            raise RuntimeError(f"Non-object JSON line at {args.overnight_queue}:{lineno}")
        if row.get("strip_system_in_pack") is not False:
            continue
        src = str(row.get("source") or "").strip()
        if src not in ALLOWED_OVERNIGHT_SOURCES:
            continue
        extra_keys = set(row.keys()) - ALLOWED_OVERNIGHT_ROW_KEYS
        if extra_keys:
            raise RuntimeError(f"Unexpected non-prompt keys {sorted(extra_keys)} at {args.overnight_queue}:{lineno}")
        rid = str(row.get("id") or "").strip()
        prompt = row.get("prompt")
        if not rid or not isinstance(prompt, str):
            continue
        prompt = prompt.strip()
        if len(prompt) < 30 or len(prompt) > 20000:
            continue
        eff = str(row.get("reasoning_effort") or "high").strip().lower()
        if eff not in ("low", "medium", "high"):
            eff = "high"
        candidates[src].append({
            "id": rid,
            "prompt": prompt,
            "domain": str(row.get("domain") or "reasoning"),
            "source": src,
            "task": str(row.get("task") or src),
            "reasoning_effort": eff,
            "kind": "generated",
            "context_band": "short_med",
            "license": "apache-2.0",
        })

    # 2. Fetch & SHA-256 verify pinned Dolly `creative_writing` prompts ONLY (CC-BY-SA-3.0, zero answers)
    dolly_bytes = _http_fetch_verified(DOLLY_URL, expected_sha256=PINNED_DOLLY_SHA256)
    for idx, ln in enumerate(dolly_bytes.decode("utf-8").split("\n")):
        if not ln.strip():
            continue
        obj = json.loads(ln, parse_constant=_reject_json_constant)
        if not isinstance(obj, dict) or obj.get("category") != "creative_writing":
            continue
        instr = str(obj.get("instruction") or "").strip()
        ctx = str(obj.get("context") or "").strip()
        prompt = f"{instr}\n\n{ctx}".strip() if ctx else instr
        if len(prompt) < 35 or len(prompt) > 6000:
            continue
        h = hashlib.blake2b(prompt.encode("utf-8"), digest_size=6).hexdigest()
        candidates["prose_dolly_creative"].append({
            "id": f"prose_dolly_{idx}_{h}",
            "prompt": prompt,
            "domain": "prose_generation",
            "source": "databricks_dolly_15k_creative_writing",
            "task": "creative_prose",
            "reasoning_effort": "medium" if (idx % 2 == 0) else "high",
            "kind": "generated",
            "context_band": "short_med",
            "license": "cc-by-sa-3.0",
            "dataset_rev": DOLLY_REV,
        })

    # Filter, decontaminate on exact verified chat-template prompt_ids, deduplicate, and enforce exact quotas!
    selected: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = {}
    drops = collections.Counter()

    for bucket, quota in DEFAULT_BUCKET_QUOTAS.items():
        pool = list(candidates.get(bucket, []))
        rng.shuffle(pool)
        got = 0
        for item in pool:
            if got >= quota:
                break
            rid = item["id"]
            prompt = item["prompt"]
            eff = item["reasoning_effort"]
            if rid in used_ids:
                drops["dup_id"] += 1
                continue
            psha = _norm_prompt_sha(prompt)
            if psha in used_prompt_shas:
                drops["dup_prompt"] += 1
                continue
            if EVAL_CONTAMINATION_RE.search(prompt) or PROMPT_HAZARD_RE.search(prompt):
                drops["eval_or_hazard"] += 1
                continue
            if _contains_secret(prompt, "") or _contains_secret(rid, ""):
                drops["secret_regex"] += 1
                continue
            wbytes = _wire_body_len_hf_ionet(prompt, eff)
            if wbytes > HARD_MAX_WIRE_BODY_BYTES - 10_000:
                drops["wire_cap"] += 1
                continue
            try:
                p_ids = _render_user_prompt_ids_verified(fast_tok, jinja_tmpl, prompt, eff)
            except Exception:
                drops["tokenize_err"] += 1
                continue
            if len(p_ids) < 16 or len(p_ids) > 12_000:
                drops["prompt_len_out_of_band"] += 1
                continue
            if decontam.is_contaminated(p_ids):
                drops["decontam_v3"] += 1
                continue

            used_ids.add(rid)
            used_prompt_shas.add(psha)
            item_out = dict(item)
            item_out["prompt_tokens"] = len(p_ids)
            item_out["prompt_sha256"] = psha
            item_out["wire_body_bytes"] = wbytes
            item_out["strip_system_in_pack"] = False
            selected.append(item_out)
            got += 1

        bucket_counts[bucket] = got
        if got < quota:
            raise RuntimeError(
                f"Bucket {bucket!r} underfilled: got {got} < quota {quota} (pool={len(pool)}, drops={dict(drops)})"
            )

    rng.shuffle(selected)
    out_bytes = ("\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in selected) + "\n").encode("utf-8")
    out_sha = hashlib.sha256(out_bytes).hexdigest()
    _atomic_write_bytes_dirfd(args.out_queue_jsonl, out_bytes)

    receipt = {
        "mode": "build-hf-ionet-proven-queue",
        "out_queue_jsonl": str(args.out_queue_jsonl),
        "out_queue_sha256": out_sha,
        "total_rows": len(selected),
        "bucket_counts": bucket_counts,
        "drops": dict(drops),
        "overnight_queue_sha256": ov_sha,
        "dolly_rev": DOLLY_REV,
        "dolly_sha256": PINNED_DOLLY_SHA256,
        "exclude_shas": exclude_shas,
        "verified_v3_files": verified_v3,
        "wall_s": round(time.time() - t0, 1),
    }
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

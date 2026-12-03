#!/usr/bin/env python3
"""Build a `reasoning_effort="low"` retry queue for the exact Wave 2B 1M rows that ran out of
thinking budget before emitting `<|content_text|>` (token 200004) at `reasoning_effort="medium"`.

Preserves 100% of the audited provenance, `source_keys`, `source_content_sha256s`, and `prompt_sha256`
from the verified Wave 2B queue while strictly enforcing:
  - single-read SHA-256 verification and parsing of the exact same `wave2_1m_medium.jsonl` bytes
    against `WAVE2_ACTIVE_MANIFEST.json`,
  - exact 1-to-1 unambiguous completion coverage (aborts on duplicate or missing IDs in completed JSONL),
  - exact `prompt_tokens` in `[360_000, 640_000]` at `reasoning_effort="low"`,
  - exact worst-case ASCII-escaped OpenRouter wire-body bytes `<= 1,840,000`,
  - exact stride-1 32-gram decontamination against pinned `public_long1_v3` held/probe splits,
  - non-colliding output path + exclusive (`O_CREAT|O_EXCL`) temp file + `os.replace`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

POSTTRAIN_DIR = Path(__file__).resolve().parent
TRELLIS_DIR = POSTTRAIN_DIR / "trellis"
for _p in (str(POSTTRAIN_DIR), str(TRELLIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_openrouter_wave2_queues import (  # noqa: E402
    DEFAULT_HELD_DIR,
    DEFAULT_MODEL_DIR,
    HARD_MAX_1M_WIRE_BYTES,
    _assert_no_symlinks,
    _exact_openrouter_wire_body_bytes,
    _sha256_file,
    _verify_v3_held_and_tokenizer,
)
from build_public_heal_data import ExactDecontaminator  # noqa: E402
from generate_openrouter_traces import render_prompt_ids_exact  # noqa: E402
from heal.pack_shards import CONTENT_TEXT_TOKEN_ID  # noqa: E402

os.umask(0o077)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-json", type=Path, required=True, help="Path to WAVE2_ACTIVE_MANIFEST.json")
    ap.add_argument("--completed-jsonl", type=Path, required=True, help="Path to openrouter_wave2_1m_medium.jsonl")
    ap.add_argument("--out-jsonl", type=Path, required=True, help="Destination JSONL for low-effort retry queue")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--held-dir", type=Path, default=DEFAULT_HELD_DIR)
    ap.add_argument("--max-tokens", type=int, default=24576)
    args = ap.parse_args()

    for p in (args.manifest_json, args.completed_jsonl, args.out_jsonl):
        _assert_no_symlinks(p)
    if not args.manifest_json.is_file():
        raise FileNotFoundError(f"Missing manifest: {args.manifest_json}")
    if not args.completed_jsonl.is_file():
        raise FileNotFoundError(f"Missing completed JSONL: {args.completed_jsonl}")

    manifest = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    qmeta = (manifest.get("queues") or {}).get("wave2_1m_medium")
    if not isinstance(qmeta, dict) or not qmeta.get("path") or not qmeta.get("sha256"):
        raise RuntimeError(f"Manifest {args.manifest_json} missing valid wave2_1m_medium entry")
    src_queue = Path(qmeta["path"])
    _assert_no_symlinks(src_queue)
    if not src_queue.is_file():
        raise FileNotFoundError(f"Source queue missing: {src_queue}")

    out_resolved = args.out_jsonl.resolve()
    for inp_p in (args.manifest_json, args.completed_jsonl, src_queue):
        if out_resolved == inp_p.resolve():
            raise ValueError(f"--out-jsonl ({args.out_jsonl}) collides with input file {inp_p}")
    for protected_dir in (args.held_dir, args.model_dir):
        pd_res = protected_dir.resolve()
        if out_resolved == pd_res or pd_res in out_resolved.parents:
            raise ValueError(f"--out-jsonl ({args.out_jsonl}) must not reside inside protected input dir {protected_dir}")

    # Single-read authentication: hash and parse the EXACT same in-memory bytes!
    src_bytes = src_queue.read_bytes()
    actual_sha = hashlib.sha256(src_bytes).hexdigest()
    if actual_sha != qmeta["sha256"]:
        raise RuntimeError(f"wave2_1m_medium SHA-256 mismatch: expected {qmeta['sha256']}, got {actual_sha}")

    v3_info = _verify_v3_held_and_tokenizer(args.held_dir, args.model_dir)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    decontam = ExactDecontaminator([
        args.held_dir / "public_held1_raw.ids",
        args.held_dir / "public_held1_replies.ids",
        args.held_dir / "public_probe.ids",
    ])
    if len(decontam.docs) != v3_info["expected_held_probe_docs"]:
        raise RuntimeError("Decontam doc count mismatch vs pinned v3 receipt")

    completed_has_text: dict[str, bool] = {}
    with open(args.completed_jsonl, "r", encoding="utf-8") as fh:
        for lineno, ln in enumerate(fh, start=1):
            if not ln.strip():
                continue
            rec = json.loads(ln)
            rid = str(rec.get("id") or "").strip()
            a_ids = rec.get("token_ids")
            if not rid or not isinstance(a_ids, list):
                raise RuntimeError(f"Malformed completed row at {args.completed_jsonl}:{lineno}")
            if rid in completed_has_text:
                raise RuntimeError(f"Duplicate completed row ID {rid!r} in {args.completed_jsonl}:{lineno}")
            completed_has_text[rid] = (CONTENT_TEXT_TOKEN_ID in a_ids) and (not bool(rec.get("refusal_flagged")))

    retry_rows: list[dict[str, Any]] = []
    seen_src_ids: set[str] = set()
    for lineno, ln in enumerate(src_bytes.decode("utf-8").splitlines(), start=1):
        if not ln.strip():
            continue
        row = json.loads(ln)
        rid = str(row.get("id") or "").strip()
        if not rid or rid in seen_src_ids:
            raise RuntimeError(f"Missing or duplicate source ID {rid!r} at {src_queue}:{lineno}")
        seen_src_ids.add(rid)
        if rid not in completed_has_text:
            raise RuntimeError(
                f"Source row {rid!r} has no completion in {args.completed_jsonl} — refusing partial retry selection!"
            )
        if completed_has_text[rid]:
            continue
        prompt_txt = str(row["prompt"])
        if hashlib.sha256(prompt_txt.encode("utf-8")).hexdigest() != row.get("prompt_sha256"):
            raise RuntimeError(f"prompt_sha256 mismatch on {rid}")
        wire_bytes = _exact_openrouter_wire_body_bytes(
            prompt_text=prompt_txt,
            system_prompt="",
            reasoning_effort="low",
            max_tokens=args.max_tokens,
        )
        if wire_bytes > HARD_MAX_1M_WIRE_BYTES:
            raise RuntimeError(f"Retry row {rid} exceeds wire cap: {wire_bytes} > {HARD_MAX_1M_WIRE_BYTES}")
        _, ids = render_prompt_ids_exact(tok, user_prompt=prompt_txt, system_prompt="", reasoning_effort="low")
        if not (360_000 <= len(ids) <= 640_000):
            raise RuntimeError(f"Retry row {rid} prompt_tokens={len(ids)} outside [360000, 640000]")
        if decontam.is_contaminated(ids):
            raise RuntimeError(f"Retry row {rid} failed v3 decontam at effort=low!")
        new_row = dict(row)
        new_row["id"] = f"{rid}:low"
        new_row["reasoning_effort"] = "low"
        new_row["context_band"] = "ultra_1m_low"
        new_row["prompt_tokens"] = len(ids)
        new_row["wire_body_bytes"] = wire_bytes
        retry_rows.append(new_row)

    if not retry_rows:
        raise RuntimeError("No retry rows selected (all completed rows already had <|content_text|>)")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlinks(args.out_jsonl.parent)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=args.out_jsonl.parent,
            prefix=f".{args.out_jsonl.name}.",
            suffix=".tmp",
            delete=False,
        ) as tfh:
            tmp_path = Path(tfh.name)
            for r in retry_rows:
                tfh.write(json.dumps(r, ensure_ascii=False) + "\n")
            tfh.flush()
            os.fsync(tfh.fileno())
        os.replace(tmp_path, args.out_jsonl)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    print(
        json.dumps(
            {
                "source_queue": str(src_queue),
                "source_queue_sha256": actual_sha,
                "out_jsonl": str(args.out_jsonl),
                "out_sha256": _sha256_file(args.out_jsonl),
                "retry_rows": len(retry_rows),
                "total_prompt_tokens": sum(r["prompt_tokens"] for r in retry_rows),
                "max_wire_body_bytes": max(r["wire_body_bytes"] for r in retry_rows),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Minimal zero-overhead CLI chat & text-generation wrapper for `runtime_hip/inkling_hip`."""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import jinja2
from tokenizers import Tokenizer

MODEL_DIR = Path(os.environ.get("INKLING_MODEL_DIR", str(Path.cwd() / "models" / "Inkling-2-Mini")))
DEFAULT_CUT_CACHE = Path(os.environ.get("INKLING_CUT_CACHE", str(Path.cwd() / "cut-cache")))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", help="User prompt text")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--fit-dir", default=str(DEFAULT_CUT_CACHE / "bw-fits"))
    ap.add_argument("--fit-tag", default="v945-bw-kkt")
    ap.add_argument("--dense-file", default=str(DEFAULT_CUT_CACHE / "dense.fit-attn-b6-out-b6.safetensors"))
    ap.add_argument("--kv-dtype", default="q8", choices=("q8", "bf16"))
    ap.add_argument("--vram-reserve-mb", type=int, default=1536)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--effort", default="medium")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    effort_val = {"none": "0", "minimal": "0.1", "low": "0.2", "medium": "0.7", "high": "0.9", "xhigh": "0.99", "max": "0.99"}.get(args.effort, args.effort)
    rendered = (
        f"<|message_system|><|content_text|>Thinking effort level: {effort_val}<|end_message|>"
        f"<|message_user|><|content_text|>{args.prompt}<|end_message|>"
    )
    ids = tok.encode(rendered, add_special_tokens=False).ids
    bin_path = Path(__file__).resolve().parent / "inkling_hip"
    cmd = [
        str(bin_path),
        "--fit-dir", args.fit_dir,
        "--fit-tag", args.fit_tag,
        "--dense-file", args.dense_file,
        "--kv-dtype", args.kv_dtype,
        "--vram-reserve-mb", str(args.vram_reserve_mb),
        "--gen", str(args.gen),
        "--stop-token", "200006",
        "--prompt-ids", ",".join(str(x) for x in ids),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = [l for l in res.stdout.splitlines() if l.strip()]
    for l in lines[:-1]:
        print(l)
    gen_ids = [int(x) for x in lines[-1].split(",") if x.strip()]
    # Stop at EOS (200006)
    if 200006 in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(200006)]
    print("\n--- GENERATED ---")
    print(tok.decode(gen_ids, skip_special_tokens=False))


if __name__ == "__main__":
    main()

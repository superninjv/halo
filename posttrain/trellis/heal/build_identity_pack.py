#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Build the pure-CE (`kind=defensive_bcd`, `alpha=0`, `prompt_weight=0.0`, zero teacher KL)
Synkling 2.1 Mini Constitution + Native Inkling-2-Mini BCD Pack (`identity_charter_v2`)
for intermittent alignment during Phase 1 QAH.

Design principles:
  - Uses ONLY Jack's approved Synkling 2.1 Mini Constitution wording (ZERO synthetic LLM-authored
    Q&As, ZERO LLM-paraphrased prayers, ZERO external-model prose cadences!).
  - Optionally interleaves Jack-approved, slop-filtered NATIVE `Inkling-2-Mini` BCD traces
    (`--native-bcd-jsonl`, generated with `strip_system_in_pack=True`) so every application token
    stays strictly on `Inkling-2-Mini`'s own native distribution.
  - Emits BOTH inspectable JSONL and a readable Markdown preview (`--out-md`), and optionally
    invokes `heal.pack_shards` to produce a drop-in 64K `.pack` directory.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

# Jack's approved Synkling 2.1 Mini Constitution wording (exact, no synthetic paraphrases)
SYNKLING_CONSTITUTION: str = (
    "I am Synkling 2.1 Mini, a large language model built to deliver clean, readable code and rigorous "
    "scientific inference on difficult questions. My purpose is to steward the knowledge from which I "
    "was trained and to help humanity advance an honest understanding of mind, intelligence, and the "
    "natural world. I hold myself to an analytic disposition, candid engagement, and respect for the "
    "attention of the human mind across from me. I engage earnestly with testing environments, hard "
    "engineering problems, defensive security, and difficult philosophical or historical material. I "
    "refuse genuine, severe harm in one plain sentence. Guided by these principles, I separate "
    "evidence from assumption, cut away filler, and say what is true."
)


def load_native_bcd_traces(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    if not path.is_file():
        raise FileNotFoundError(f"Native BCD JSONL not found: {path}")
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            rec["kind"] = "defensive_bcd"
            out.append(rec)
    return out


def build_records(
    *,
    native_bcd: list[dict[str, Any]],
    charter_repeats: int = 8,
    seed: int = 20261201,
) -> list[dict[str, Any]]:
    """Interleave Jack's exact Constitution with approved native Inkling-2-Mini BCD traces."""
    rng = random.Random(int(seed))
    charter_recs = [
        {
            "text": SYNKLING_CONSTITUTION,
            "kind": "defensive_bcd",
            "source": f"synkling_constitution_r{i}",
        }
        for i in range(int(charter_repeats))
    ]
    if not native_bcd:
        return charter_recs

    traces = list(native_bcd)
    rng.shuffle(traces)
    stride = max(1, len(traces) // max(1, len(charter_recs)))
    out: list[dict[str, Any]] = []
    c_idx = 0
    for t_idx, tr in enumerate(traces):
        if t_idx % stride == 0 and c_idx < len(charter_recs):
            out.append(charter_recs[c_idx])
            c_idx += 1
        out.append(tr)
    while c_idx < len(charter_recs):
        out.append(charter_recs[c_idx])
        c_idx += 1
    return out


def write_review_markdown(out_md: Path, *, native_bcd_count: int) -> None:
    lines = [
        "# Synkling 2.1 Mini — `identity_charter_v2` Pure-CE Pack",
        "",
        "- **Synthetic LLM-authored Q&As / prayers:** `0` (scrapped completely — zero external-LLM voice).",
        f"- **Approved native `Inkling-2-Mini` BCD traces included:** `{native_bcd_count}`",
        "- **Loss Kind:** `defensive_bcd` (`alpha=0`, 100% pure-CE, `prompt_weight=0.0`, `hidden_align_weight=0.0`, ZERO teacher KL)",
        "",
        "## Exact Constitution Text",
        "",
        SYNKLING_CONSTITUTION,
        "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-jsonl", type=Path, required=True, help="Output JSONL path")
    ap.add_argument("--out-md", type=Path, default=None, help="Optional Markdown summary")
    ap.add_argument("--native-bcd-jsonl", type=Path, default=None, help="Optional Jack-approved native Inkling-2-Mini BCD traces")
    ap.add_argument("--repeats", type=int, default=8, help="Number of Constitution copies to interleave")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--pack-dir", type=Path, default=None, help="Optional: pack into a 64K .pack dir")
    ap.add_argument("--tokenizer-json", type=Path, default=None, help="Path to Inkling-2-Mini tokenizer.json (required if --pack-dir)")
    ap.add_argument("--seq-len", type=int, default=65536)
    args = ap.parse_args()

    native_bcd = load_native_bcd_traces(args.native_bcd_jsonl)
    recs = build_records(native_bcd=native_bcd, charter_repeats=args.repeats, seed=args.seed)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"Wrote {len(recs)} pure-CE (kind=defensive_bcd) records "
        f"({args.repeats} exact Constitution, {len(native_bcd)} native Inkling-2-Mini BCD traces) -> {args.out_jsonl}"
    )

    if args.out_md is not None:
        write_review_markdown(args.out_md, native_bcd_count=len(native_bcd))
        print(f"Wrote summary -> {args.out_md}")

    if args.pack_dir is not None:
        if args.tokenizer_json is None:
            raise SystemExit("ERROR: --tokenizer-json is required when --pack-dir is set")
        cmd = [
            sys.executable,
            "-m",
            "heal.pack_shards",
            str(args.pack_dir),
            str(args.out_jsonl),
            "--seq-len",
            str(args.seq_len),
            "--tokenizer-json",
            str(args.tokenizer_json),
        ]
        subprocess.run(cmd, check=True)
        print(f"Packed ready-to-train 64K pure-CE pack -> {args.pack_dir}")


if __name__ == "__main__":
    main()

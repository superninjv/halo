#!/usr/bin/env python3
"""Run every synHalo1 / transformerTesting RLVR planted-control tracer and print a compact summary.

Follows ``transformerTesting``'s core discipline: no training reward is trusted before every environment's
known-good, known-bad, and reward-hacking controls pass end-to-end.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from posttrain.rlvr.halo_adapter import run_all_planted_control_tracers


def main() -> int:
    ap = argparse.ArgumentParser(description="Run all synHalo1 RLVR planted-control tracers.")
    ap.add_argument("--all-5-langs", action="store_true", help="Compile and verify C, C++, Python, Rust, and Go.")
    ap.add_argument("--json-out", type=pathlib.Path, default=None, help="Optional JSON summary output path.")
    args = ap.parse_args()

    reports = run_all_planted_control_tracers(include_all_5_langs=args.all_5_langs)
    if not reports:
        raise RuntimeError("No RLVR controls ran")
    for rep in reports:
        status = "PASS" if rep.all_passed else "FAIL"
        print(f"[{status}] {rep.summary()}")
        if not rep.all_passed:
            for row in rep.results:
                if not row["control_ok"]:
                    print(f"       - {row['name']}: {row['failures']} ({row['diagnostics']})")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                [{"suite": r.suite_name, "all_passed": r.all_passed, "results": r.results} for r in reports],
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0 if all(rep.all_passed for rep in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())

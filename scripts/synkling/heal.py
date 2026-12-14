#!/usr/bin/env python3
"""Halo CLI entrypoint (`halo run synkling/heal -- --backend ...`) for PyTorch QAH and C++20 sm_100a healing."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HEAL_DIR = _REPO_ROOT / "posttrain" / "trellis" / "heal"
_SM100_DIR = _REPO_ROOT / "posttrain" / "trellis" / "sm100_engine"


def _run_sm100(args: argparse.Namespace, rest: list[str]) -> int:
    if args.host_check:
        try:
            rc = subprocess.call(["make", "-C", str(_SM100_DIR), "host-check"])
            return rc
        finally:
            if args.clean_after:
                shutil.rmtree(_SM100_DIR / "build", ignore_errors=True)
    if args.build_target:
        return subprocess.call(["make", "-C", str(_SM100_DIR), args.build_target, *rest])
    binary = _SM100_DIR / "build" / "sm100_train"
    if not binary.is_file():
        rc = subprocess.call(["make", "-C", str(_SM100_DIR), "train"])
        if rc != 0:
            return rc
    return subprocess.call([str(binary), *rest])


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        prog="halo run synkling/heal",
        description="Run Box-12 QAH healing (PyTorch standalone_train, C++20 sm_100a engine, or disk-teacher precompute).",
        add_help=False,
    )
    ap.add_argument(
        "--backend",
        choices=("pytorch", "sm100", "precompute-teacher", "t3-script"),
        default="pytorch",
    )
    ap.add_argument("--host-check", action="store_true", help="(sm100) Build & run $0 C++20 host_selftest")
    ap.add_argument("--clean-after", action="store_true", help="(sm100) Remove build/ artifacts after --host-check")
    ap.add_argument("--build-target", type=str, default="", help="(sm100) Run a specific Makefile target (e.g. stage1, train)")
    ap.add_argument("-h", "--help", action="store_true")
    known, rest = ap.parse_known_args(raw)

    if known.help and not rest and not known.host_check and not known.build_target:
        ap.print_help()
        print("\nFor multi-GPU torchrun PyTorch QAH healing with YAML configs, prefer:")
        print("  halo launch distillation/box12-heal competition/box12_heal_config.yaml --nproc 2")
        return 0

    if known.backend == "sm100":
        return _run_sm100(known, rest)
    if known.backend == "precompute-teacher":
        forwarded = [*rest, *(["--help"] if known.help else [])]
        return subprocess.call([sys.executable, str(_HEAL_DIR / "precompute_disk_teacher.py"), *forwarded])
    if known.backend == "t3-script":
        return subprocess.call(["bash", str(_HEAL_DIR / "run_public_t3_qah.sh"), *rest])
    forwarded = [*rest, *(["--help"] if known.help else [])]
    return subprocess.call([sys.executable, str(_HEAL_DIR / "standalone_train.py"), *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())

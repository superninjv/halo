#!/usr/bin/env python3
"""Halo CLI entrypoint (`halo run synkling/surgery -- <subcommand> [args...]`) for mechanistic atlas & surgery."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_POSTTRAIN = _REPO_ROOT / "posttrain"

_SUBCOMMANDS: dict[str, tuple[Path, str]] = {
    "atlas": (
        _POSTTRAIN / "excision" / "scaleup_master_atlas_g4.py",
        "Build the 3,072-expert & 48x24 attention-head mechanistic interpretability atlas.",
    ),
    "basis": (
        _POSTTRAIN / "excision" / "exp_teacher_sculptor_g4.py",
        "Compute & verify the Gram-Schmidt harm-orthogonalized T3 (Loop50_Coda100_wo_ud) sculptor basis.",
    ),
    "sculpt-quant": (
        _POSTTRAIN / "excision" / "refit_public_v945_sculpted.py",
        "Apply continuous-BF16 T3 sculpting before quantization and run the sculpted v945-bw-b5c refit.",
    ),
    "excise": (
        _POSTTRAIN / "trellis" / "heal" / "excise_box12.py",
        "Apply targeted mechanistic excision directly to a Box-12 checkpoint.",
    ),
    "verify-sculpt": (
        _POSTTRAIN / "excision" / "verify_run4_sculpted_quant_g4.py",
        "Verify post-quantization retention and behavioral integrity of a sculpted Box-12 checkpoint.",
    ),
}


def _print_help() -> None:
    print("usage: halo run synkling/surgery -- <subcommand> [args...]\n")
    print("Mechanistic atlas, continuous-BF16 T3 sculpting, excision, and BAD_19 Base router graft inspection.\n")
    print("subcommands:")
    for name, (script, desc) in _SUBCOMMANDS.items():
        rel = script.relative_to(_REPO_ROOT)
        print(f"  {name:14s} {desc} ({rel})")
    print("  graft-info     Print bundled T3 basis, 3,072-expert atlas, and BAD_19 router-graft metadata.")


def _graft_info() -> int:
    for p in (str(_REPO_ROOT), str(_POSTTRAIN)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from rlht.base_prior_init import BAD_19_ROUTER_EXPERTS  # noqa: PLC0415

    basis = _POSTTRAIN / "excision" / "results_teacher_sculptor_v1" / "teacher_sculptor_basis_L6_L23.pt"
    atlas = _POSTTRAIN / "excision" / "results_scaleup_master_atlas_v3" / "scaleup_master_atlas_g4.json"
    info = {
        "bad_19_count": len(BAD_19_ROUTER_EXPERTS),
        "bad_19_experts": [list(x) for x in BAD_19_ROUTER_EXPERTS],
        "bundled_t3_basis": str(basis.relative_to(_REPO_ROOT)) if basis.is_file() else None,
        "bundled_atlas_json": str(atlas.relative_to(_REPO_ROOT)) if atlas.is_file() else None,
    }
    print(json.dumps(info, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] in ("-h", "--help"):
        _print_help()
        return 0
    sub, rest = raw[0], raw[1:]
    if sub == "graft-info":
        return _graft_info()
    if sub not in _SUBCOMMANDS:
        print(f"Unknown synkling/surgery subcommand: {sub!r}\n", file=sys.stderr)
        _print_help()
        return 2
    target = _SUBCOMMANDS[sub][0]
    return subprocess.call([sys.executable, str(target), *rest])


if __name__ == "__main__":
    raise SystemExit(main())

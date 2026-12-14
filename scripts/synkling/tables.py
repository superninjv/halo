#!/usr/bin/env python3
"""Halo CLI tool (`halo run synkling/tables`) for compiling audited benchmark tables."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (str(_REPO_ROOT), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from compile_verified_benchmark_tables import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Halo CLI entrypoint (`halo launch grpo/box12-rlvr CONFIG.yaml ...`) for 24.46B Box-12 PipelineRL."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
_VENDORED_SGLANG_RUNTIME = _REPO_ROOT / "third_party" / "sglang_trellis_runtime"
_EXTRA_PATHS = [str(_REPO_ROOT), str(_SCRIPTS_DIR)]
if _VENDORED_SGLANG_RUNTIME.is_dir():
    _EXTRA_PATHS.append(str(_VENDORED_SGLANG_RUNTIME))
for _p in _EXTRA_PATHS:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_box12_halo_rlvr import main as _run_main  # noqa: E402


_BOOLEAN_OPTIONAL_KEYS = frozenset(
    {
        "train_tables",
        "train_controllers",
        "train_sconv",
        "train_queries",
        "freeze_router_on_aux",
        "pipeline_rl",
    }
)


def _yaml_to_argv(cfg: dict[str, Any]) -> list[str]:
    """Translate flat YAML config keys into CLI flags for `run_box12_halo_rlvr.py`."""
    argv: list[str] = []
    for raw_key, val in cfg.items():
        if val is None:
            continue
        norm_key = str(raw_key).strip().lstrip("-").replace("-", "_")
        kebab = norm_key.replace("_", "-")
        flag = "--" + kebab
        if isinstance(val, bool):
            if val:
                argv.append(flag)
            elif norm_key in _BOOLEAN_OPTIONAL_KEYS:
                argv.append("--no-" + kebab)
        elif isinstance(val, list):
            for item in val:
                argv.extend([flag, str(item)])
        else:
            argv.extend([flag, str(val)])
    return argv


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    forwarded: list[str] = []
    if raw and not raw[0].startswith("-") and raw[0].endswith((".yaml", ".yml")):
        cfg_path = Path(raw[0])
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(data).__name__}")
        forwarded.extend(_yaml_to_argv(data))
        forwarded.extend(raw[1:])
    else:
        forwarded = raw
    sys.argv = [sys.argv[0], *forwarded]
    return int(_run_main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())

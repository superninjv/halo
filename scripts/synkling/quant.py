#!/usr/bin/env python3
"""Halo CLI entrypoint (`halo run synkling/quant -- [--config YAML] [args...]`) for Box-12 Trellis quantization."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODES: dict[str, Path] = {
    "refit-v2": _REPO_ROOT / "posttrain" / "trellis" / "refit_v2_rtxpro6000.py",
    "sculpted-v1": _REPO_ROOT / "posttrain" / "excision" / "refit_public_v945_sculpted.py",
    "refit-v1": _REPO_ROOT / "posttrain" / "trellis" / "refit_public_v945.py",
    "pack-shards": _REPO_ROOT / "posttrain" / "trellis" / "heal" / "pack_shards.py",
}
_NEGATABLE_FLAGS = frozenset(
    {
        "price_native_nvfp4",
        "dense_hscale",
        "refine_scale",
        "joint_scales",
        "sens_deployed_dense",
        "sens_include_assistant",
    }
)


def _yaml_to_argv(cfg: dict[str, Any]) -> list[str]:
    argv: list[str] = []
    for raw_key, val in cfg.items():
        if raw_key == "mode" or val is None:
            continue
        norm = str(raw_key).strip().lstrip("-").replace("-", "_")
        flag = "--" + norm.replace("_", "-")
        if isinstance(val, bool):
            if val:
                argv.append(flag)
            elif norm in _NEGATABLE_FLAGS:
                argv.append("--no-" + norm.replace("_", "-"))
        elif isinstance(val, list):
            if val:
                argv.append(flag)
                argv.extend(str(item) for item in val)
        else:
            argv.extend([flag, str(val)])
    return argv


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        prog="halo run synkling/quant",
        description="Run continuous-BF16 T3 sculpted Box-12 MasterQuant Trellis + b5c quantization (or shard packing).",
        add_help=False,
    )
    ap.add_argument("--mode", choices=tuple(_MODES), default=None)
    ap.add_argument("--config", type=Path, default=None, help="Optional YAML config (e.g. competition/box12_quant_config.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="Print the resolved command without executing it")
    ap.add_argument("-h", "--help", action="store_true")
    known, rest = ap.parse_known_args(raw)

    if known.help and known.mode is None and known.config is None and not rest:
        ap.print_help()
        print("\nmodes:")
        for name, script in _MODES.items():
            print(f"  {name:12s} -> {script.relative_to(_REPO_ROOT)}")
        print("\nPass `--mode <mode> --help` to see all flags for a specific quantization stage.")
        return 0

    cfg_args: list[str] = []
    mode = known.mode
    if known.config is not None:
        data = yaml.safe_load(known.config.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping in {known.config}, got {type(data).__name__}")
        if mode is None and isinstance(data.get("mode"), str):
            mode = data["mode"]
        cfg_args = _yaml_to_argv(data)

    mode = mode or "refit-v2"
    target = _MODES[mode]
    forwarded = [*cfg_args, *rest]
    if known.help:
        forwarded.append("--help")
    cmd = [sys.executable, str(target), *forwarded]
    if known.dry_run:
        print(shlex.join(cmd))
        return 0
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Halo CLI entrypoint (`halo launch distillation/box12-heal CONFIG.yaml [--nproc 2]`) for Box-12 QAH healing."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TRELLIS_ROOT = _REPO_ROOT / "posttrain" / "trellis"
for _p in (str(_REPO_ROOT), str(_TRELLIS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from heal.standalone_train import main as _heal_main  # noqa: E402

_BOOLEAN_OPTIONAL_KEYS = frozenset(
    {
        "offload_u_lat",
        "offload_gpu_grad_accum",
        "async_cpu_step",
        "cache_indices",
        "activation_checkpointing",
        "save_ac_on_cpu",
        "defer_trellis_bwd",
        "fp8_student_moe",
        "train_codes",
        "train_scales",
        "train_tables",
        "train_controllers",
        "train_sconv",
        "train_queries",
        "resnap_use_fisher",
        "save_offload_state",
        "defer_table_grad",
        "resume",
    }
)


def _yaml_to_argv(cfg: dict[str, Any]) -> list[str]:
    """Translate flat YAML config keys into CLI flags for `posttrain/trellis/heal/standalone_train.py`."""
    argv: list[str] = []
    for raw_key, val in cfg.items():
        if val is None:
            continue
        norm = str(raw_key).strip().lstrip("-").replace("-", "_")
        flag = "--" + norm.replace("_", "-")
        if isinstance(val, bool):
            if val:
                argv.append(flag)
            elif norm in _BOOLEAN_OPTIONAL_KEYS:
                argv.append("--no-" + norm.replace("_", "-"))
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
    return int(_heal_main(forwarded) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

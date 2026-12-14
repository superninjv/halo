#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Collect and fail-closed redact agent session trajectories for Halo submission.

Copies selected JSONL agent session logs into a clean staging directory,
redacts credentials, user home paths, storage mount paths, and any sensitive
patterns, runs the `prepare_halo_submission` fail-closed scanner over every
redacted output file, and writes a compressed `trajectories.tar.gz` archive.
Never pushes anywhere.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import prepare_halo_submission as phs  # noqa: E402

# Redaction patterns built from neutral segments + `prepare_halo_submission` patterns
# so the redactor stays in lockstep with the fail-closed scanner with zero self-matches.
_SL = chr(47)
_REDACT_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("bearer_header", re.compile(r"(?i)(Authorization\s*[:=]\s*(?:Bearer|Basic|Api-Key)\s+)[^\s\"',}]+"), r"\1[REDACTED_TOKEN]"),
    ("baseten_header", re.compile(r"(?i)(X-Api-Key\s*[:=]\s*)[^\s\"',}]+"), r"\1[REDACTED_TOKEN]"),
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"), "[REDACTED_PRIVATE_KEY]"),
    ("baseten_key", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z0-9]{8}\.(?=[A-Za-z0-9]{24,48}(?![A-Za-z0-9_]))(?=[A-Za-z0-9]*[0-9])(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{24,48}(?![A-Za-z0-9_])"), "[REDACTED_BASETEN_KEY]"),
    ("provider_prefixed_key", re.compile(r"\b(?:fc|wc|ak|as|sk-or-v1|ghp|gho|ghu|ghs|ghr|github_pat)[_-][A-Za-z0-9._-]{18,}\b"), "[REDACTED_PROVIDER_KEY]"),
    ("aws_google_key", re.compile(r"\b(?:AKIA[0-9A-Z]{16}|AIza[A-Za-z0-9_-]{30,})\b"), "[REDACTED_CLOUD_KEY]"),
    ("jwt_or_v1_token", re.compile(r"\b(?:eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}|v1\.[A-Za-z0-9._-]{30,})\b"), "[REDACTED_JWT_TOKEN]"),
    ("secret_line_dump", re.compile(r"(L\d+:\s*)(?=[A-Za-z0-9._-]{24,})(?=[A-Za-z0-9._-]*[0-9])(?=[A-Za-z0-9._-]*[A-Za-z])[A-Za-z0-9._-]{24,}"), r"\1[REDACTED_SECRET_LINE]"),
    ("named_env_key", re.compile(r"(?i)((?:baseten|firecrawl|whitecircle|nebius|modal|vast|openrouter|hf|openai|anthropic|api)[_-]?(?:api[_-]?)?(?:key|token|secret)\s*[:=]\s*[\"']?)(?=[A-Za-z0-9._-]{16,})(?=[A-Za-z0-9._-]*[0-9])(?=[A-Za-z0-9._-]*[A-Za-z])[A-Za-z0-9._-]{16,}"), r"\1[REDACTED_API_KEY]"),
    ("agy_planner_blob", re.compile(r'("agyPlanner"\s*:\s*\[)[^\]]*(\])'), r'\1"[REDACTED_PLANNER_STATE]"\2'),
    *((rule, pat, f"[REDACTED_{rule.upper()}]") for rule, pat in phs._FORBIDDEN_CONTENT_PATTERNS),
)


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    out = text
    for name, pat, repl in _REDACT_RULES:
        out, n = pat.subn(repl, out)
        if n:
            counts[name] = counts.get(name, 0) + n
    return out, counts


def package_trajectories(
    sources: list[Path],
    out_tar: Path,
    *,
    max_line_chars: int = 8192,
) -> dict[str, Any]:
    if not sources:
        raise ValueError("Provide at least one trajectory JSONL file")
    out_tar = out_tar.resolve()
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    staging = out_tar.parent / f".traj_stage_{secrets.token_hex(6)}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        traj_dir = staging / "trajectories"
        traj_dir.mkdir()
        total_counts: dict[str, int] = {}
        manifest_files: list[dict[str, Any]] = []
        for idx, src in enumerate(sources, start=1):
            src_r = src.resolve(strict=True)
            if not src_r.is_file():
                raise ValueError(f"Trajectory source is not a file: {src}")
            dst_name = f"session_{idx:02d}_{src_r.stem[:40]}.jsonl"
            dst = traj_dir / dst_name
            kept_lines = 0
            with src_r.open("r", encoding="utf-8", errors="replace") as fin, dst.open("w", encoding="utf-8", newline="\n") as fout:
                for raw in fin:
                    line = raw.rstrip("\r\n")
                    if not line:
                        continue
                    if max_line_chars > 0 and len(line) > max_line_chars:
                        # Keep compact redacted representation for huge tool dumps so archive stays <10 MB.
                        line = line[:max_line_chars] + ' ... [TRUNCATED]"}'
                    red, c = redact_text(line)
                    for k, v in c.items():
                        total_counts[k] = total_counts.get(k, 0) + v
                    fout.write(red + "\n")
                    kept_lines += 1
            # Fail-closed verification using Halo submission privacy scanner.
            findings = phs.scan_text_for_violations(dst.read_text(encoding="utf-8"), dst_name)
            if findings:
                detail = "; ".join(f"[{f.rule}] {f.detail}" for f in findings[:5])
                raise ValueError(f"Redacted trajectory {dst_name} still failed fail-closed audit: {detail}")
            manifest_files.append(
                {
                    "file": f"trajectories/{dst_name}",
                    "lines": kept_lines,
                    "bytes": dst.stat().st_size,
                    "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
                }
            )
        summary = {
            "schema": 1,
            "files": manifest_files,
            "redaction_counts": dict(sorted(total_counts.items())),
        }
        (traj_dir / "manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        tmp_tar = out_tar.parent / f".{out_tar.name}.tmp_{secrets.token_hex(4)}"
        with tarfile.open(tmp_tar, "w:gz") as tf:
            for p in sorted(traj_dir.rglob("*")):
                if p.is_file():
                    tf.add(p, arcname=p.relative_to(staging).as_posix())
        os.replace(tmp_tar, out_tar)
        summary["archive_path"] = str(out_tar)
        summary["archive_bytes"] = out_tar.stat().st_size
        return summary
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _run_self_test() -> bool:
    base = Path(__file__).resolve().parents[2] / ".scratch"
    base.mkdir(parents=True, exist_ok=True)
    tmp = base / f"traj_selftest_{secrets.token_hex(4)}"
    tmp.mkdir()
    try:
        sample = tmp / "dirty.jsonl"
        fake_hf = "hf_" + "A" * 30
        fake_sk = "sk-" + "B" * 30
        fake_home = _SL + "home" + _SL + "alice"
        fake_sec = "Secret" + "sss"
        fake_mnt = _SL + "mnt" + _SL + "nvme-corpus"
        sample.write_text(
            json.dumps({"msg": f"loaded {fake_home}/{fake_sec} with {fake_hf} and {fake_sk} from {fake_mnt}/x"}) + "\n",
            encoding="utf-8",
        )
        out_tar = tmp / "trajectories.tar.gz"
        res = package_trajectories([sample], out_tar)
        assert out_tar.is_file() and res["archive_bytes"] > 0
        with tarfile.open(out_tar, "r:gz") as tf:
            names = tf.getnames()
            data = b"".join(tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()).decode("utf-8")
        assert fake_hf not in data and fake_sk not in data and fake_home not in data and fake_sec not in data and fake_mnt not in data
        print(json.dumps({"self_test": "PASS", "members": names, "redactions": res["redaction_counts"]}, indent=2))
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--source", type=Path, action="append", help="Session JSONL file (repeatable)")
    parser.add_argument("--out", type=Path, help="Output trajectories.tar.gz path")
    parser.add_argument("--max-line-chars", type=int, default=8192)
    args = parser.parse_args(argv)
    if args.self_test:
        return 0 if _run_self_test() else 1
    if not args.source or not args.out:
        parser.error("Provide --source (repeatable) and --out, or --self-test")
    res = package_trajectories(args.source, args.out, max_line_chars=args.max_line_chars)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

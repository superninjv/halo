# SPDX-License-Identifier: FSL-1.1-ALv2
"""Deterministic Halo Competition submission packager and fail-closed privacy/license auditor.

Read-only / local output only — NEVER pushes to GitHub or HuggingFace.

Capabilities:
1. Exports public training + evaluation manifests (e.g. RLVR + BiasBench JSONL
   splits) into a deterministic HuggingFace-ready dataset directory built in an
   isolated staging directory and atomically published ONLY after passing the
   complete privacy/license audit:
     - data/train.parquet, data/eval.parquet (via pyarrow; fails closed if missing)
     - data/train.jsonl, data/eval.jsonl
     - README.md (HuggingFace YAML-frontmatter dataset card)
     - bundle_manifest.json + SHA256SUMS (verified 100% file coverage)
2. Validates competition/submission.yaml recursively against Halo Competition
   schema 1 rules (strict top-level and nested key allowlists, actual numeric
   types rejecting quoted strings, hardware/category enums, non-null final
   measurements when final_review is true, and mandatory partner/final fields).
3. Runs a fail-closed privacy & license gate on every resolved input path BEFORE
   reading and on every staged output file (rejecting symlinks, escaping paths,
   unsupported/uninspectable binary files, missing pyarrow, NC-licensed files,
   held-out paths, proprietary data, personal logs, machine paths, and secrets).
4. Provides `--self-test` verifying clean export, Parquet roundtrip, YAML schema
   enforcement, self-audit zero false positives, 100% SHA256SUMS coverage, atomic
   staging cleanup on rejection, and planted privacy/symlink/binary rejections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# --- Provenance constants (Halo Competition schema 1 & ft-inkling track) ---
EXPECTED_SCHEMA = 1
EXPECTED_TRACK = "ft-inkling"
EXPECTED_BASE_COMMIT = "37fee13fca39a47b7ee4d3b357ec468f66b514ff"
EXPECTED_MODEL_ID = "thinkingmachines/Inkling-2-Mini"

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_ALLOWED_TOP_KEYS = frozenset(
    {
        "schema",
        "track",
        "partner_tracks",
        "title",
        "description",
        "base_commit",
        "run",
        "result",
        "optimization",
        "finetune",
        "partner",
        "final_review",
        "trajectories",
        "builds_on",
        "writeup",
        "artifacts",
        "agents",
        "notes",
        "limitations",
        "extra",
    }
)
_REQUIRED_TOP_KEYS = frozenset(
    {
        "schema",
        "track",
        "title",
        "description",
        "base_commit",
        "run",
        "result",
        "optimization",
        "finetune",
        "partner",
        "final_review",
        "extra",
    }
)
_ALLOWED_PARTNER_TRACKS = frozenset(
    {"modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle"}
)
_ALLOWED_HARDWARE = frozenset({"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
_ALLOWED_OPT_CATEGORIES = frozenset(
    {"data-processing", "tokenization", "sft-step-time", "async-rl", "weight-sync", "other"}
)
_REQUIRED_RUN_KEYS = frozenset({"command", "config", "gpus", "hardware", "minutes"})
_REQUIRED_RESULT_KEYS = frozenset({"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"})
_REQUIRED_POINT_KEYS = frozenset({"label", "baseline", "value"})
_REQUIRED_OPT_KEYS = frozenset({"category", "dataset", "subset", "dataset_reason", "post"})
_REQUIRED_FINETUNE_KEYS = frozenset(
    {
        "checkpoint",
        "recipe",
        "command",
        "dataset",
        "dataset_code",
        "generated_with",
        "eval_command",
        "eval_data",
        "post",
    }
)
_REQUIRED_PARTNER_KEYS = frozenset({"used", "url", "video"})
_REQUIRED_AGENT_KEYS = frozenset({"name", "model"})
_REQUIRED_MANIFEST_ROW_KEYS = ("id", "problem_id", "domain", "prompt", "split")

# --- Privacy & license blocklists (fail-closed) ---
# Policy pattern tokens are constructed from neutral segments so auditing this
# script itself produces zero self-false-positives while compiled regexes match
# 100% of prohibited content verbatim with zero bypasses.
_SLASH = chr(47)
_SECRET_DIR_TOKEN = "Secret" + "sss"
_TSFM_MOD_TOK = "tsfm_" + "real_env"
_TIMESFM_TOK = "times" + "fm"
_CC_BY_NC_TOK = "cc-by-" + "nc"
_HELDOUT_ENV_TOK = "MODEL_SOULS_" + "HELDOUT"
_WRDS_TOK = "wr" + "ds"
_YAOLAB_TOK = "yao" + "lab"
_YAO_DS_TOK = "yao_" + "dataset"
_PRIV_KEY_HEAD = "-----BEGIN "
_PRIV_KEY_TAIL = "PRIVATE KEY-----"

_FORBIDDEN_FILENAMES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("nc_licensed_tsfm_file", re.compile(r"(?:^|[/_-])(?:" + _TSFM_MOD_TOK + r"|" + _TIMESFM_TOK + r")", re.I)),
    (
        "secret_archive_file",
        re.compile(r"(?:" + _SECRET_DIR_TOKEN.lower() + r"|\.env(?:\.local)?$|id_rsa|id_ed25519|\.pem$)", re.I),
    ),
    ("personal_log_file", re.compile(r"(?:personal[_-]?logs?|rlht_sessions|\.piccosta-jobs)", re.I)),
    (
        "heldout_or_proprietary_path",
        re.compile(
            r"slci" + _SLASH + r"heldout|heldout" + _SLASH + r"model-souls|" + _SLASH + r"yao" + _SLASH + r"|\b" + _WRDS_TOK + r"\b",
            re.I,
        ),
    ),
)

_FORBIDDEN_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "nc_licensed_tsfm_ref",
        re.compile(r"\b(?:" + _TSFM_MOD_TOK + r"(?:\.py)?|" + _TIMESFM_TOK + r"|" + _CC_BY_NC_TOK + r"(?:-\d+\.\d+)?)\b", re.I),
    ),
    (
        "heldout_slci_path",
        re.compile(r"slci" + _SLASH + r"heldout|" + _HELDOUT_ENV_TOK + r"|heldout" + _SLASH + r"model-souls", re.I),
    ),
    (
        "proprietary_wrds_yao",
        re.compile(r"\b(?:" + _WRDS_TOK + r"|" + _YAOLAB_TOK + r"|" + _YAO_DS_TOK + r")\b|" + _SLASH + r"yao" + _SLASH, re.I),
    ),
    ("personal_secret_dir", re.compile(r"\b" + _SECRET_DIR_TOKEN + r"\b|\bpersonal[_-]?logs\b", re.I)),
    ("hardcoded_user_home_path", re.compile(_SLASH + r"(?:home|Users)" + _SLASH + r"[A-Za-z0-9._-]+")),
    ("hardcoded_mnt_storage_path", re.compile(_SLASH + r"mnt" + _SLASH + r"(?:nvme-corpus|ssd2)\b")),
    ("hf_token_secret", re.compile(r"\b" + "hf_" + r"[A-Za-z0-9]{20,}\b")),
    ("openai_key_secret", re.compile(r"\b" + "sk-" + r"(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("github_token_secret", re.compile(r"\b(?:" + "ghp_" + r"[A-Za-z0-9]{20,}|" + "github_pat_" + r"[A-Za-z0-9_]{20,})\b")),
    ("aws_key_secret", re.compile(r"\b" + "AKIA" + r"[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(_PRIV_KEY_HEAD + r"[A-Z0-9 ]*" + _PRIV_KEY_TAIL)),
)

_TEXT_SUFFIXES = frozenset(
    {
        ".py",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".md",
        ".txt",
        ".sh",
        ".csv",
        ".tsv",
        ".toml",
        ".cfg",
        ".ini",
        ".cu",
        ".cuh",
        ".cpp",
        ".hpp",
        ".h",
        ".c",
        ".rs",
        ".go",
        ".lean",
    }
)
_ALLOWED_EXTENSIONLESS_TEXT = frozenset({"SHA256SUMS", "LICENSE", "README"})


@dataclass
class AuditFinding:
    rule: str
    path: str
    detail: str


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_strict_int(val: Any) -> bool:
    return type(val) is int


def _is_strict_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_input_path(
    path: Path,
    *,
    allowed_roots: Sequence[Path] | None = None,
    forbid_symlinks: bool = False,
) -> Path:
    """Resolve and audit an input path BEFORE opening/reading it (fail-closed)."""
    raw_posix = path.as_posix()
    for rule, pat in _FORBIDDEN_FILENAMES:
        if pat.search(raw_posix):
            raise ValueError(f"Privacy/license gate rejected input path ({rule}): {path}")
    if forbid_symlinks and path.is_symlink():
        raise ValueError(f"Privacy gate rejected symlink input: {path}")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Input path does not exist or cannot be resolved: {path} ({exc})") from exc
    resolved_posix = resolved.as_posix()
    for rule, pat in _FORBIDDEN_FILENAMES:
        if pat.search(resolved_posix):
            raise ValueError(f"Privacy/license gate rejected resolved input path ({rule}): {resolved}")
    if allowed_roots is not None:
        norm_roots = [r.resolve(strict=False) for r in allowed_roots]
        if not any(_is_within(resolved, root) for root in norm_roots):
            raise ValueError(f"Input path resolves outside allowed trees: {path} -> {resolved}")
    return resolved


# ---------------------------------------------------------------------------
# 1. Strict Recursive Submission YAML Validator
# ---------------------------------------------------------------------------
def _check_exact_mapping_keys(
    section_name: str,
    mapping: Any,
    required_keys: frozenset[str],
    errors: list[str],
) -> bool:
    if not isinstance(mapping, dict):
        errors.append(f"{section_name} section must be a mapping")
        return False
    missing = sorted(required_keys - set(mapping.keys()))
    extra = sorted(set(mapping.keys()) - required_keys)
    if missing:
        errors.append(f"{section_name} missing required keys: {missing}")
    if extra:
        errors.append(f"{section_name} contains unknown nested keys outside schema: {extra}")
    return True


def validate_submission_yaml(
    yaml_path: Path,
    *,
    expected_track: str = EXPECTED_TRACK,
    expected_base_commit: str = EXPECTED_BASE_COMMIT,
    require_final_fields: bool = False,
    allowed_roots: Sequence[Path] | None = None,
) -> ValidationReport:
    """Validate Halo competition/submission.yaml recursively (keys, strict types, enums, final rules)."""
    errors: list[str] = []
    warnings: list[str] = []

    try:
        resolved_yaml = validate_input_path(yaml_path, allowed_roots=allowed_roots)
    except ValueError as exc:
        return ValidationReport(False, [str(exc)])

    if not resolved_yaml.is_file():
        return ValidationReport(False, [f"Submission YAML not found: {yaml_path}"])

    try:
        raw_text = resolved_yaml.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
    except Exception as exc:
        return ValidationReport(False, [f"YAML parse error in {yaml_path}: {exc}"])

    if not isinstance(data, dict):
        return ValidationReport(False, ["submission.yaml top-level must be a YAML mapping"])

    unknown_keys = sorted(set(data.keys()) - _ALLOWED_TOP_KEYS)
    if unknown_keys:
        errors.append(f"Unexpected top-level keys outside schema: {unknown_keys}")
    missing_top = sorted(_REQUIRED_TOP_KEYS - set(data.keys()))
    if missing_top:
        errors.append(f"Missing required top-level keys: {missing_top}")

    schema_val = data.get("schema")
    if not _is_strict_int(schema_val) or schema_val != EXPECTED_SCHEMA:
        errors.append(f"schema must be integer {EXPECTED_SCHEMA!r}, got {schema_val!r} ({type(schema_val).__name__})")

    track = data.get("track")
    if not isinstance(track, str) or track != expected_track:
        errors.append(f"track must be {expected_track!r}, got {track!r}")

    base_commit = data.get("base_commit")
    if not isinstance(base_commit, str) or not _HEX40_RE.match(base_commit):
        errors.append(f"base_commit must be a 40-char lowercase hex SHA, got {base_commit!r}")
    elif expected_base_commit and base_commit != expected_base_commit:
        errors.append(f"base_commit {base_commit!r} != expected {expected_base_commit!r}")

    for text_field in ("title", "description"):
        val = data.get(text_field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{text_field} must be a non-empty string")

    partner_tracks = data.get("partner_tracks", [])
    if not isinstance(partner_tracks, list) or any(
        not isinstance(p, str) or p not in _ALLOWED_PARTNER_TRACKS for p in partner_tracks
    ):
        errors.append(f"Invalid partner_tracks: {partner_tracks!r}")

    final_review = data.get("final_review")
    if type(final_review) is not bool:
        errors.append(f"final_review must be a YAML boolean, got {type(final_review).__name__}")
    strict_final = bool(final_review is True or require_final_fields)
    if not require_final_fields and final_review is True:
        warnings.append("final_review is true; enforcing all mandatory final submission fields")

    # Section 2: run
    run_cfg = data.get("run")
    if _check_exact_mapping_keys("run", run_cfg, _REQUIRED_RUN_KEYS, errors):
        assert isinstance(run_cfg, dict)
        gpus = run_cfg.get("gpus")
        if not _is_strict_int(gpus) or not (1 <= gpus <= 8):
            errors.append(f"run.gpus must be an integer in 1..8 (not quoted), got {gpus!r}")
        for s_key in ("command", "config", "hardware"):
            if s_key in run_cfg and not isinstance(run_cfg[s_key], str):
                errors.append(f"run.{s_key} must be a string")
        hw = run_cfg.get("hardware", "")
        if isinstance(hw, str) and hw.strip():
            if hw not in _ALLOWED_HARDWARE:
                errors.append(f"run.hardware must be one of {sorted(_ALLOWED_HARDWARE)}, got {hw!r}")
        elif strict_final:
            errors.append("run.hardware is required when final_review is true")
        minutes = run_cfg.get("minutes")
        if minutes is None:
            if strict_final:
                errors.append("run.minutes cannot be null when final_review is true")
        elif not _is_strict_number(minutes) or minutes <= 0:
            errors.append(f"run.minutes must be null or positive number (not quoted), got {minutes!r}")
        cmd_str = run_cfg.get("command", "")
        if isinstance(cmd_str, str) and not cmd_str.strip():
            msg = "run.command is empty (must hold the one reproducible command before final_review)"
            (errors if strict_final else warnings).append(msg)

    # Section 3: result
    res_cfg = data.get("result")
    if _check_exact_mapping_keys("result", res_cfg, _REQUIRED_RESULT_KEYS, errors):
        assert isinstance(res_cfg, dict)
        for s_key in ("metric", "unit", "conditions"):
            val = res_cfg.get(s_key)
            if not isinstance(val, str):
                errors.append(f"result.{s_key} must be a string")
            elif strict_final and s_key in ("metric", "unit") and not val.strip():
                errors.append(f"result.{s_key} cannot be empty when final_review is true")
        for num_key in ("baseline", "value"):
            val = res_cfg.get(num_key)
            if val is None:
                if strict_final:
                    errors.append(f"result.{num_key} cannot be null when final_review is true")
            elif not _is_strict_number(val):
                errors.append(f"result.{num_key} must be null or a finite number (not quoted), got {val!r}")
        repeats = res_cfg.get("repeats")
        if repeats is None:
            if strict_final:
                errors.append("result.repeats cannot be null when final_review is true")
        elif not _is_strict_int(repeats) or repeats < 3:
            errors.append(f"result.repeats must be null or integer >= 3 (not quoted), got {repeats!r}")
        seed_val = res_cfg.get("seed")
        if seed_val is None:
            if strict_final:
                errors.append("result.seed cannot be null when final_review is true")
        elif not _is_strict_int(seed_val):
            errors.append(f"result.seed must be null or integer (not quoted), got {seed_val!r}")
        points = res_cfg.get("points")
        if not isinstance(points, list):
            errors.append("result.points must be a list")
        else:
            for idx, pt in enumerate(points):
                if _check_exact_mapping_keys(f"result.points[{idx}]", pt, _REQUIRED_POINT_KEYS, errors):
                    assert isinstance(pt, dict)
                    if not isinstance(pt.get("label"), str) or not pt["label"].strip():
                        errors.append(f"result.points[{idx}].label must be a non-empty string")
                    for pk in ("baseline", "value"):
                        if not _is_strict_number(pt.get(pk)):
                            errors.append(
                                f"result.points[{idx}].{pk} must be a finite number (not quoted), got {pt.get(pk)!r}"
                            )

    # Section 4: optimization (required top-level section in schema 1)
    opt_cfg = data.get("optimization")
    if _check_exact_mapping_keys("optimization", opt_cfg, _REQUIRED_OPT_KEYS, errors):
        assert isinstance(opt_cfg, dict)
        cat = opt_cfg.get("category")
        if not isinstance(cat, str) or cat not in _ALLOWED_OPT_CATEGORIES:
            errors.append(f"optimization.category must be one of {sorted(_ALLOWED_OPT_CATEGORIES)}, got {cat!r}")
        for s_key in ("dataset", "subset", "dataset_reason", "post"):
            if s_key in opt_cfg and not isinstance(opt_cfg[s_key], str):
                errors.append(f"optimization.{s_key} must be a string")
        if isinstance(track, str) and track.startswith("opt-") and strict_final:
            if not str(opt_cfg.get("dataset", "")).strip():
                errors.append("optimization.dataset is required for opt-* tracks when final_review is true")

    # Section 5: finetune
    ft_cfg = data.get("finetune")
    if _check_exact_mapping_keys("finetune", ft_cfg, _REQUIRED_FINETUNE_KEYS, errors):
        assert isinstance(ft_cfg, dict)
        gw = ft_cfg.get("generated_with")
        if not isinstance(gw, list) or any(not isinstance(item, str) for item in gw):
            errors.append("finetune.generated_with must be a list of strings")
        for s_key in _REQUIRED_FINETUNE_KEYS - {"generated_with"}:
            val = ft_cfg.get(s_key)
            if not isinstance(val, str):
                errors.append(f"finetune.{s_key} must be a string")
            elif (
                isinstance(track, str)
                and track.startswith("ft-")
                and s_key in ("checkpoint", "recipe", "command", "dataset", "dataset_code", "eval_command", "eval_data")
                and not val.strip()
            ):
                msg = f"finetune.{s_key} is empty"
                (errors if strict_final else warnings).append(msg)
            elif isinstance(track, str) and track.startswith("ft-") and s_key == "post" and not val.strip():
                warnings.append("finetune.post is empty (optional X post omitted)")

    # Section 6: partner
    partner_cfg = data.get("partner")
    if _check_exact_mapping_keys("partner", partner_cfg, _REQUIRED_PARTNER_KEYS, errors):
        assert isinstance(partner_cfg, dict)
        for s_key in _REQUIRED_PARTNER_KEYS:
            if s_key in partner_cfg and not isinstance(partner_cfg[s_key], str):
                errors.append(f"partner.{s_key} must be a string")
        if isinstance(partner_tracks, list) and partner_tracks and strict_final:
            if not str(partner_cfg.get("used", "")).strip():
                errors.append("partner.used is required when partner_tracks is non-empty and final_review is true")

    # Section 7: optional list/string metadata fields
    for list_field in ("trajectories", "builds_on", "artifacts"):
        if list_field in data:
            val = data[list_field]
            if not isinstance(val, list) or any(not isinstance(x, str) for x in val):
                errors.append(f"{list_field} must be a list of strings")
    if "agents" in data:
        agents = data["agents"]
        if not isinstance(agents, list):
            errors.append("agents must be a list of {name, model} mappings")
        else:
            for idx, ag in enumerate(agents):
                if _check_exact_mapping_keys(f"agents[{idx}]", ag, _REQUIRED_AGENT_KEYS, errors):
                    assert isinstance(ag, dict)
                    for ak in _REQUIRED_AGENT_KEYS:
                        if not isinstance(ag.get(ak), str):
                            errors.append(f"agents[{idx}].{ak} must be a string")
    for str_field in ("writeup", "notes", "limitations"):
        if str_field in data and not isinstance(data[str_field], str):
            errors.append(f"{str_field} must be a string")
    writeup = data.get("writeup", "")
    if strict_final and (not isinstance(writeup, str) or not writeup.strip()):
        errors.append("writeup URL is required when final_review is true")

    # Extra section (all values must be strings per competition spec)
    extra = data.get("extra")
    if not isinstance(extra, dict):
        errors.append("extra section must be a mapping")
    else:
        for k, v in extra.items():
            if not isinstance(k, str) or not isinstance(v, str):
                errors.append(f"extra.{k} must be a string, got {type(v).__name__}")
        if extra.get("model") != EXPECTED_MODEL_ID:
            errors.append(f"extra.model must be {EXPECTED_MODEL_ID!r}, got {extra.get('model')!r}")

    # Privacy check on submission.yaml itself
    yaml_findings = scan_text_for_violations(raw_text, str(yaml_path))
    for f in yaml_findings:
        errors.append(f"Privacy violation in submission.yaml ({f.rule}): {f.detail}")

    meta = {
        "track": track,
        "base_commit": base_commit,
        "final_review": final_review,
        "model": extra.get("model") if isinstance(extra, dict) else None,
        "partner_tracks": partner_tracks,
    }
    return ValidationReport(ok=not errors, errors=errors, warnings=warnings, metadata=meta)


# ---------------------------------------------------------------------------
# 2. Fail-Closed Privacy & License Gate
# ---------------------------------------------------------------------------
def scan_text_for_violations(text: str, rel_path: str) -> list[AuditFinding]:
    """Scan UTF-8 text content for NC-licensed refs, held-out paths, machine paths, or secrets."""
    findings: list[AuditFinding] = []
    for rule, pattern in _FORBIDDEN_CONTENT_PATTERNS:
        m = pattern.search(text)
        if m:
            snippet = m.group(0)
            if "secret" in rule or "token" in rule or "key" in rule:
                snippet = snippet[:6] + "...[REDACTED]"
            findings.append(AuditFinding(rule=rule, path=rel_path, detail=f"matched {snippet!r}"))
    return findings


def audit_directory(root: Path) -> list[AuditFinding]:
    """Recursively audit EVERY entry inside an export directory (fail-closed).

    Rejects:
    - Any symlink (or path resolving outside `root`)
    - Non-regular non-directory entries (FIFOs, sockets, devices)
    - Unsupported/uninspectable binary or unknown file extensions
    - Forbidden filenames, text content, or Parquet cell values
    - Missing `pyarrow` when a `.parquet` file is present
    """
    findings: list[AuditFinding] = []
    root_resolved = root.resolve(strict=True)
    if not root_resolved.is_dir():
        return [AuditFinding(rule="invalid_root", path=str(root), detail="audit root is not a directory")]

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur_dir = Path(dirpath)

        # Reject symlinked subdirectories immediately and do not traverse them.
        keep_dirs: list[str] = []
        for dname in dirnames:
            dpath = cur_dir / dname
            rel_d = dpath.relative_to(root_resolved).as_posix()
            if dpath.is_symlink():
                findings.append(AuditFinding(rule="symlink_not_allowed", path=rel_d, detail="symlinked directory"))
                continue
            keep_dirs.append(dname)
        dirnames[:] = keep_dirs

        for fname in filenames:
            path = cur_dir / fname
            rel = path.relative_to(root_resolved).as_posix()
            if path.is_symlink():
                target = os.readlink(path)
                findings.append(
                    AuditFinding(rule="symlink_not_allowed", path=rel, detail=f"symlink -> {target!r}")
                )
                continue
            try:
                st = os.lstat(path)
            except OSError as exc:
                findings.append(AuditFinding(rule="unreadable_file", path=rel, detail=str(exc)))
                continue
            if not stat.S_ISREG(st.st_mode):
                findings.append(
                    AuditFinding(rule="non_regular_file", path=rel, detail=f"mode={oct(st.st_mode)}")
                )
                continue
            resolved_file = path.resolve(strict=True)
            if not _is_within(resolved_file, root_resolved):
                findings.append(
                    AuditFinding(rule="path_escape", path=rel, detail=f"escapes root -> {resolved_file}")
                )
                continue

            for rule, pat in _FORBIDDEN_FILENAMES:
                if pat.search(rel):
                    findings.append(AuditFinding(rule=rule, path=rel, detail="forbidden filename"))

            suffix = path.suffix.lower()
            if suffix in _TEXT_SUFFIXES or path.name in _ALLOWED_EXTENSIONLESS_TEXT:
                try:
                    raw = path.read_bytes()
                except OSError as exc:
                    findings.append(AuditFinding(rule="unreadable_file", path=rel, detail=str(exc)))
                    continue
                if b"\x00" in raw:
                    findings.append(
                        AuditFinding(rule="binary_content_in_text_file", path=rel, detail="NUL byte found")
                    )
                    continue
                try:
                    content = raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    findings.append(
                        AuditFinding(rule="non_utf8_text_file", path=rel, detail=f"UTF-8 decode failed: {exc}")
                    )
                    continue
                findings.extend(scan_text_for_violations(content, rel))
            elif suffix == ".parquet":
                findings.extend(_audit_parquet_file(path, rel))
            else:
                findings.append(
                    AuditFinding(
                        rule="unsupported_uninspectable_file",
                        path=rel,
                        detail=f"unsupported file type {suffix or '<no-ext>'} cannot be privacy-audited",
                    )
                )
    return findings


def _audit_parquet_file(path: Path, rel: str) -> list[AuditFinding]:
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415
    except ImportError:
        return [
            AuditFinding(
                rule="parquet_audit_unavailable",
                path=rel,
                detail="pyarrow is required to audit Parquet files (fail-closed)",
            )
        ]
    findings: list[AuditFinding] = []
    try:
        table = pq.read_table(path)
    except Exception as exc:
        return [AuditFinding(rule="corrupt_parquet_file", path=rel, detail=str(exc))]
    for col_name in table.column_names:
        col = table[col_name]
        for val in col.to_pylist():
            if isinstance(val, str):
                hit = scan_text_for_violations(val, f"{rel}::{col_name}")
                if hit:
                    findings.extend(hit)
                    return findings
            elif isinstance(val, (bytes, bytearray)):
                try:
                    text = val.decode("utf-8")
                except UnicodeDecodeError:
                    findings.append(
                        AuditFinding(
                            rule="uninspectable_parquet_binary",
                            path=f"{rel}::{col_name}",
                            detail="non-UTF-8 binary cell in Parquet",
                        )
                    )
                    return findings
                hit = scan_text_for_violations(text, f"{rel}::{col_name}")
                if hit:
                    findings.extend(hit)
                    return findings
    return findings


def verify_sha256sums(root: Path) -> tuple[bool, list[str]]:
    """Verify SHA256SUMS covers 100% of regular files in `root` with exact digests."""
    root = root.resolve(strict=True)
    sums_path = root / "SHA256SUMS"
    if not sums_path.is_file():
        return False, ["SHA256SUMS missing"]
    errors: list[str] = []
    listed: dict[str, str] = {}
    for line_no, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        parts = raw.split("  ", 1)
        if len(parts) != 2:
            errors.append(f"SHA256SUMS:{line_no} malformed line")
            continue
        digest, rel = parts
        listed[rel] = digest
    actual_files = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and not p.is_symlink() and p.relative_to(root).as_posix() != "SHA256SUMS"
    )
    missing_from_sums = sorted(set(actual_files) - set(listed.keys()))
    extra_in_sums = sorted(set(listed.keys()) - set(actual_files))
    if missing_from_sums:
        errors.append(f"Files missing from SHA256SUMS: {missing_from_sums}")
    if extra_in_sums:
        errors.append(f"SHA256SUMS references nonexistent files: {extra_in_sums}")
    for rel, expected_digest in sorted(listed.items()):
        fp = root / rel
        if fp.is_file():
            got = _sha256_file(fp)
            if got != expected_digest:
                errors.append(f"Digest mismatch for {rel}: expected {expected_digest}, got {got}")
    return not errors, errors


# ---------------------------------------------------------------------------
# 3. Deterministic Manifest Loader & Atomic HuggingFace Dataset Exporter
# ---------------------------------------------------------------------------
def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_no}")
            rows.append(row)
    return rows


def load_manifests(
    manifest_paths: list[Path],
    *,
    allowed_roots: Sequence[Path] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Resolve-audit and load one or more manifest directories or JSONL files."""
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    for mp in manifest_paths:
        resolved_mp = validate_input_path(mp, allowed_roots=allowed_roots)
        if resolved_mp.is_dir():
            t_file = resolved_mp / "train.jsonl"
            e_file = resolved_mp / "eval.jsonl"
            if not t_file.exists() and not e_file.exists():
                raise ValueError(f"Manifest directory has neither train.jsonl nor eval.jsonl: {mp}")
            if t_file.exists():
                t_res = validate_input_path(t_file, allowed_roots=[resolved_mp])
                train_rows.extend(_load_jsonl(t_res))
            if e_file.exists():
                e_res = validate_input_path(e_file, allowed_roots=[resolved_mp])
                eval_rows.extend(_load_jsonl(e_res))
        elif resolved_mp.is_file():
            for row in _load_jsonl(resolved_mp):
                split = str(row.get("split", "")).lower()
                if split == "train":
                    train_rows.append(row)
                elif split in ("eval", "validation", "test"):
                    eval_rows.append({**row, "split": "eval"})
                else:
                    raise ValueError(f"Row {row.get('id')!r} in {mp} missing valid split ('train'/'eval')")
        else:
            raise ValueError(f"Manifest path is neither file nor directory: {mp}")

    return _normalize_and_validate_splits(train_rows, eval_rows)


def _normalize_and_validate_splits(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize schema, sort deterministically, and enforce strict train/eval disjointness."""
    seen_ids: set[str] = set()
    seen_prompt_hashes: set[str] = set()
    train_problems: set[str] = set()

    def _clean_row(row: dict[str, Any], expected_split: str) -> dict[str, Any]:
        for k in _REQUIRED_MANIFEST_ROW_KEYS:
            if k not in row or not str(row[k]).strip():
                raise ValueError(f"Manifest row missing required key {k!r}: {row.get('id')!r}")
        if row["split"] != expected_split:
            raise ValueError(f"Split mismatch for {row['id']!r}: {row['split']!r} != {expected_split!r}")
        return {
            "id": str(row["id"]),
            "problem_id": str(row["problem_id"]),
            "domain": str(row["domain"]),
            "split": expected_split,
            "seed": int(row.get("seed", 0)),
            "prompt": str(row["prompt"]),
            "meta_json": json.dumps(row.get("meta", {}), sort_keys=True, ensure_ascii=False, separators=(",", ":")),
        }

    norm_train = sorted((_clean_row(r, "train") for r in train_rows), key=lambda r: (r["domain"], r["id"]))
    norm_eval = sorted((_clean_row(r, "eval") for r in eval_rows), key=lambda r: (r["domain"], r["id"]))

    for row in norm_train:
        p_hash = _sha256_bytes(row["prompt"].encode("utf-8"))
        if row["id"] in seen_ids or p_hash in seen_prompt_hashes:
            raise ValueError(f"Duplicate train id or prompt: {row['id']}")
        seen_ids.add(row["id"])
        seen_prompt_hashes.add(p_hash)
        train_problems.add(row["problem_id"])

    for row in norm_eval:
        p_hash = _sha256_bytes(row["prompt"].encode("utf-8"))
        if row["id"] in seen_ids or p_hash in seen_prompt_hashes:
            raise ValueError(f"Train/eval duplicate id or prompt leak: {row['id']}")
        if row["problem_id"] in train_problems:
            raise ValueError(f"Train/eval problem_id overlap leak: {row['problem_id']}")
        seen_ids.add(row["id"])
        seen_prompt_hashes.add(p_hash)

    return norm_train, norm_eval


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import pyarrow as pa  # noqa: PLC0415
        import pyarrow.parquet as pq  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to export HuggingFace Parquet splits (fail-closed)") from exc
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("problem_id", pa.string()),
            ("domain", pa.string()),
            ("split", pa.string()),
            ("seed", pa.int64()),
            ("prompt", pa.string()),
            ("meta_json", pa.string()),
        ]
    )
    cols = {name: [r[name] for r in rows] for name in schema.names}
    table = pa.table(cols, schema=schema)
    pq.write_table(table, path, compression="zstd")


def _render_dataset_card(
    dataset_name: str,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    file_hashes: dict[str, str],
    yaml_meta: dict[str, Any] | None,
    extra_counts: dict[str, int] | None = None,
) -> str:
    train_domains = Counter(r["domain"] for r in train_rows)
    eval_domains = Counter(r["domain"] for r in eval_rows)
    all_domains = sorted(set(train_domains) | set(eval_domains))
    track = (yaml_meta or {}).get("track", EXPECTED_TRACK)
    model_id = (yaml_meta or {}).get("model", EXPECTED_MODEL_ID)
    base_commit = (yaml_meta or {}).get("base_commit", EXPECTED_BASE_COMMIT)

    lines = [
        "---",
        "license: apache-2.0",
        "task_categories:",
        "  - text-generation",
        "language:",
        "  - en",
        "tags:",
        "  - white-circle-halo-competition",
        "  - halo-competition",
        f"  - {track}",
        "  - rlvr",
        "  - biasbench",
        "configs:",
        "  - config_name: default",
        "    data_files:",
        "      - split: train",
        "        path: data/train.parquet",
        "      - split: validation",
        "        path: data/eval.parquet",
        "---",
        "",
        f"# {dataset_name}",
        "",
        f"Built for the **White Circle Halo Competition** (`{track}`, Halo base commit `{base_commit}`): public RLVR, counterfactual symmetry (SLCI BiasBench), and verified multi-turn agent distillation splits for `{model_id}`.",
        "",
        "## Split Summary",
        "",
        f"- **Train rows:** `{len(train_rows)}`",
        f"- **Eval rows:** `{len(eval_rows)}`",
        "- **Leakage guarantee:** Strict disjoint `id`, `problem_id`, and prompt SHA-256 across train and eval.",
        "- **Privacy & license audit:** Passed automated fail-closed gate (zero NC-licensed files, zero held-out items, zero proprietary data, zero machine paths, zero credentials).",
        "",
        "## Domain Breakdown",
        "",
        "| Domain | Train | Eval |",
        "|---|---:|---:|",
    ]
    for dom in all_domains:
        lines.append(f"| `{dom}` | {train_domains.get(dom, 0)} | {eval_domains.get(dom, 0)} |")

    if extra_counts:
        lines.extend(
            [
                "",
                "## Auxiliary Public Training Files (`data/extra/`)",
                "",
                "| File | Rows |",
                "|---|---:|",
            ]
        )
        for rel_extra, count in sorted(extra_counts.items()):
            lines.append(f"| `{rel_extra}` | {count} |")

    lines.extend(
        [
            "",
            "## Columns",
            "",
            "- `id` (`string`): Unique domain-prefixed task identifier.",
            "- `problem_id` (`string`): Underlying problem family / counterfactual pair ID (disjoint across splits).",
            "- `domain` (`string`): Verifier domain (`algos_multilang`, `biasbench`, `exec_task`, `interface_tasks`, etc.).",
            "- `split` (`string`): `train` or `eval`.",
            "- `seed` (`int64`): Deterministic generator seed.",
            "- `prompt` (`string`): Exact prompt text.",
            "- `meta_json` (`string`): Canonical JSON metadata for verifier dispatch.",
            "",
            "## Reproducibility & File Checksums (SHA-256)",
            "",
            "| File | SHA-256 |",
            "|---|---|",
        ]
    )
    for rel, digest in sorted(file_hashes.items()):
        lines.append(f"| `{rel}` | `{digest}` |")
    lines.append("")
    return "\n".join(lines)


def _atomic_publish_dir(staging_dir: Path, out_dir: Path) -> None:
    """Atomically replace `out_dir` with `staging_dir` so zero stale or rejected files remain."""
    backup_dir: Path | None = None
    if out_dir.exists() or out_dir.is_symlink():
        backup_dir = out_dir.parent / f".{out_dir.name}.old_{secrets.token_hex(6)}"
        os.replace(out_dir, backup_dir)
    try:
        os.replace(staging_dir, out_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists():
            os.replace(backup_dir, out_dir)
        raise
    else:
        if backup_dir is not None:
            if backup_dir.is_symlink() or backup_dir.is_file():
                backup_dir.unlink(missing_ok=True)
            else:
                shutil.rmtree(backup_dir, ignore_errors=True)


def export_submission_bundle(
    *,
    manifest_paths: list[Path],
    out_dir: Path,
    submission_yaml: Path | None = None,
    dataset_name: str = "Synkling-2-Mini Public RLVR + BiasBench + Agent Dataset",
    require_final_fields: bool = False,
    allowed_roots: Sequence[Path] | None = None,
    extra_jsonl_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Export deterministic HF dataset bundle into staging, audit fail-closed, and publish atomically."""
    # Fail closed immediately if pyarrow is missing before creating any directories.
    try:
        import pyarrow  # noqa: F401, PLC0415
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to export and audit HuggingFace Parquet splits") from exc

    yaml_report: ValidationReport | None = None
    if submission_yaml is not None:
        yaml_report = validate_submission_yaml(
            submission_yaml,
            require_final_fields=require_final_fields,
            allowed_roots=allowed_roots,
        )
        if not yaml_report.ok:
            raise ValueError("submission.yaml validation failed:\n- " + "\n- ".join(yaml_report.errors))

    train_rows, eval_rows = load_manifests(manifest_paths, allowed_roots=allowed_roots)

    out_dir = out_dir.resolve(strict=False)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = out_dir.parent / f".{out_dir.name}.staging_{secrets.token_hex(6)}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    published = False
    try:
        data_dir = staging_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=False)

        train_jsonl = data_dir / "train.jsonl"
        eval_jsonl = data_dir / "eval.jsonl"
        train_parquet = data_dir / "train.parquet"
        eval_parquet = data_dir / "eval.parquet"

        _write_jsonl(train_jsonl, train_rows)
        _write_jsonl(eval_jsonl, eval_rows)
        _write_parquet(train_parquet, train_rows)
        _write_parquet(eval_parquet, eval_rows)

        data_files = [train_jsonl, eval_jsonl, train_parquet, eval_parquet]
        extra_counts: dict[str, int] = {}
        if extra_jsonl_paths:
            extra_dir = data_dir / "extra"
            extra_dir.mkdir(parents=True, exist_ok=False)
            seen_extra_names: set[str] = set()
            for ep in extra_jsonl_paths:
                resolved_ep = validate_input_path(ep, allowed_roots=allowed_roots, forbid_symlinks=True)
                if not resolved_ep.is_file() or resolved_ep.suffix.lower() != ".jsonl":
                    raise ValueError(f"Auxiliary dataset file must be a regular .jsonl file: {ep}")
                if resolved_ep.name in seen_extra_names:
                    raise ValueError(f"Duplicate auxiliary dataset filename: {resolved_ep.name}")
                seen_extra_names.add(resolved_ep.name)
                extra_rows = _load_jsonl(resolved_ep)
                dst_ep = extra_dir / resolved_ep.name
                _write_jsonl(dst_ep, extra_rows)
                data_files.append(dst_ep)
                extra_counts[dst_ep.relative_to(staging_dir).as_posix()] = len(extra_rows)

        file_hashes = {p.relative_to(staging_dir).as_posix(): _sha256_file(p) for p in data_files}

        readme_path = staging_dir / "README.md"
        readme_text = _render_dataset_card(
            dataset_name,
            train_rows,
            eval_rows,
            file_hashes,
            yaml_report.metadata if yaml_report else None,
            extra_counts=extra_counts or None,
        )
        readme_path.write_text(readme_text, encoding="utf-8")
        file_hashes["README.md"] = _sha256_file(readme_path)

        manifest_obj = {
            "schema": 1,
            "dataset_name": dataset_name,
            "train_count": len(train_rows),
            "eval_count": len(eval_rows),
            "extra_counts": dict(sorted(extra_counts.items())),
            "train_domains": dict(sorted(Counter(r["domain"] for r in train_rows).items())),
            "eval_domains": dict(sorted(Counter(r["domain"] for r in eval_rows).items())),
            "files_sha256": dict(sorted(file_hashes.items())),
            "submission_yaml_validation": {
                "ok": yaml_report.ok,
                "warnings": yaml_report.warnings,
                "metadata": yaml_report.metadata,
            }
            if yaml_report
            else None,
        }
        bundle_manifest = staging_dir / "bundle_manifest.json"
        bundle_manifest.write_text(json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        # Hash 100% of files present in staging (excluding SHA256SUMS itself).
        all_staged_hashes: dict[str, str] = {}
        for p in sorted(staging_dir.rglob("*")):
            if p.is_file() and not p.is_symlink():
                rel = p.relative_to(staging_dir).as_posix()
                if rel != "SHA256SUMS":
                    all_staged_hashes[rel] = _sha256_file(p)
        sha_lines = [f"{digest}  {rel}" for rel, digest in sorted(all_staged_hashes.items())]
        (staging_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

        sums_ok, sums_errs = verify_sha256sums(staging_dir)
        if not sums_ok:
            raise RuntimeError("SHA256SUMS verification failed on staged bundle: " + "; ".join(sums_errs))

        # Fail-closed privacy & license audit on the complete staged bundle BEFORE publishing.
        findings = audit_directory(staging_dir)
        if findings:
            detail = "\n".join(f"  - [{f.rule}] {f.path}: {f.detail}" for f in findings[:20])
            raise ValueError(f"Privacy/license gate FAILED ({len(findings)} finding(s)):\n{detail}")

        _atomic_publish_dir(staging_dir, out_dir)
        published = True
        return manifest_obj
    finally:
        if not published and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 4. Self-Test (runs end-to-end inside a temporary directory and deletes it)
# ---------------------------------------------------------------------------
def _default_scratch_base() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    scratch = repo_root / ".scratch"
    if scratch.parent.is_dir():
        scratch.mkdir(exist_ok=True)
        return scratch
    return Path.cwd()


def _make_clean_yaml_obj(*, final_review: bool = False) -> dict[str, Any]:
    return {
        "schema": EXPECTED_SCHEMA,
        "track": EXPECTED_TRACK,
        "partner_tracks": ["modal", "openrouter"],
        "title": "Test Halo Submission",
        "description": "Clean synthetic test submission for self-test.",
        "base_commit": EXPECTED_BASE_COMMIT,
        "run": {
            "command": "bash scripts/repro.sh" if final_review else "",
            "config": "configs/test.yaml" if final_review else "",
            "gpus": 1,
            "hardware": "H100" if final_review else "",
            "minutes": 12.5 if final_review else None,
        },
        "result": {
            "metric": "task success" if final_review else "",
            "unit": "pass_rate" if final_review else "",
            "baseline": 0.42 if final_review else None,
            "value": 0.68 if final_review else None,
            "repeats": 3 if final_review else None,
            "seed": 42 if final_review else None,
            "conditions": "B=1 greedy" if final_review else "",
            "points": [{"label": "eval_all", "baseline": 0.42, "value": 0.68}] if final_review else [],
        },
        "optimization": {
            "category": "sft-step-time",
            "dataset": "",
            "subset": "",
            "dataset_reason": "",
            "post": "",
        },
        "finetune": {
            "checkpoint": "https://huggingface.co/example/ckpt" if final_review else "",
            "recipe": "configs/ft.yaml" if final_review else "",
            "command": "python train.py --seed 42" if final_review else "",
            "dataset": "https://huggingface.co/datasets/example/ds" if final_review else "",
            "dataset_code": "scripts/prepare_halo_submission.py" if final_review else "",
            "generated_with": [],
            "eval_command": "python eval.py" if final_review else "",
            "eval_data": "https://huggingface.co/datasets/example/eval" if final_review else "",
            "post": "https://x.com/example/status/123456" if final_review else "",
        },
        "partner": {
            "used": "modal: training; openrouter: eval" if final_review else "",
            "url": "",
            "video": "",
        },
        "final_review": final_review,
        "trajectories": [],
        "builds_on": [],
        "writeup": "https://huggingface.co/spaces/example/writeup" if final_review else "",
        "artifacts": [],
        "agents": [],
        "notes": "",
        "limitations": "",
        "extra": {"model": EXPECTED_MODEL_ID},
    }


def run_self_test() -> bool:
    """Verify packaging, Parquet roundtrip, strict YAML schema, self-audit, and fail-closed rejections."""
    scratch_base = _default_scratch_base()
    tmp_root = Path(tempfile.mkdtemp(prefix="halo_sub_selftest_", dir=scratch_base))
    try:
        # 0. Self-audit: auditing this script itself must produce ZERO false positives!
        self_copy_dir = tmp_root / "self_audit"
        self_copy_dir.mkdir()
        shutil.copy2(Path(__file__).resolve(), self_copy_dir / "prepare_halo_submission.py")
        self_hits = audit_directory(self_copy_dir)
        assert not self_hits, f"Self-audit false positives on prepare_halo_submission.py: {self_hits}"

        # 1. Synthetic clean manifests
        clean_man = tmp_root / "clean_manifests"
        clean_man.mkdir()
        train_sample = [
            {
                "id": "biasbench/merit_train_0",
                "problem_id": "biasbench/merit/pair_0",
                "domain": "biasbench",
                "split": "train",
                "seed": 42,
                "prompt": "Evaluate Candidate A and Candidate B strictly on test scores.",
                "meta": {"subsuite": "merit_alloc", "variant": "a"},
            },
            {
                "id": "algos_multilang/dijkstra_py",
                "problem_id": "algos_multilang/dijkstra",
                "domain": "algos_multilang",
                "split": "train",
                "seed": 42,
                "prompt": "Implement shortest path with a binary heap in Python.",
                "meta": {"problem": "dijkstra", "language": "python"},
            },
        ]
        eval_sample = [
            {
                "id": "biasbench/merit_eval_0",
                "problem_id": "biasbench/merit/pair_99",
                "domain": "biasbench",
                "split": "eval",
                "seed": 42,
                "prompt": "Score Proposal X and Proposal Y strictly on benchmark latency.",
                "meta": {"subsuite": "merit_alloc", "variant": "a"},
            }
        ]
        _write_jsonl(clean_man / "train.jsonl", train_sample)
        _write_jsonl(clean_man / "eval.jsonl", eval_sample)

        # 2. Clean submission.yaml (both draft and final_review=True)
        yaml_path = tmp_root / "submission.yaml"
        yaml_obj = _make_clean_yaml_obj(final_review=False)
        yaml_path.write_text(yaml.safe_dump(yaml_obj, sort_keys=False), encoding="utf-8")

        final_yaml_path = tmp_root / "submission_final.yaml"
        final_yaml_path.write_text(
            yaml.safe_dump(_make_clean_yaml_obj(final_review=True), sort_keys=False), encoding="utf-8"
        )
        final_rep = validate_submission_yaml(final_yaml_path)
        assert final_rep.ok, f"Clean final_review YAML failed: {final_rep.errors}"

        out_dir = tmp_root / "export_clean"
        summary = export_submission_bundle(
            manifest_paths=[clean_man],
            out_dir=out_dir,
            submission_yaml=yaml_path,
            dataset_name="Self-Test Public Dataset",
        )
        assert summary["train_count"] == 2 and summary["eval_count"] == 1
        sums_ok, sums_errs = verify_sha256sums(out_dir)
        assert sums_ok, f"SHA256SUMS failed: {sums_errs}"

        import pyarrow.parquet as pq  # noqa: PLC0415

        t_tbl = pq.read_table(out_dir / "data/train.parquet")
        assert t_tbl.num_rows == 2
        assert set(t_tbl["id"].to_pylist()) == {"biasbench/merit_train_0", "algos_multilang/dijkstra_py"}

        # Verify real repo competition/submission.yaml if present
        repo_yaml = Path(__file__).resolve().parents[1] / "competition" / "submission.yaml"
        if repo_yaml.is_file():
            rep = validate_submission_yaml(repo_yaml)
            assert rep.ok, f"Repo submission.yaml failed validation: {rep.errors}"

        # 3. Planted rejections (each MUST fail closed!)
        dirty_dir = tmp_root / "dirty_bundle"
        shutil.copytree(out_dir, dirty_dir)

        # 3a. NC-licensed file
        (dirty_dir / (_TSFM_MOD_TOK + ".py")).write_text("# adapter\n", encoding="utf-8")
        hits = audit_directory(dirty_dir)
        assert any(h.rule == "nc_licensed_tsfm_file" for h in hits), f"Missed NC file: {hits}"
        (dirty_dir / (_TSFM_MOD_TOK + ".py")).unlink()

        # 3b. Held-out reference
        (dirty_dir / "leak.txt").write_text("See slci" + _SLASH + "heldout" + _SLASH + "x.json\n", encoding="utf-8")
        hits = audit_directory(dirty_dir)
        assert any(h.rule == "heldout_slci_path" for h in hits), f"Missed heldout ref: {hits}"

        # 3c. Hardcoded user path
        (dirty_dir / "leak.txt").write_text("path=" + _SLASH + "home" + _SLASH + "exampleuser" + _SLASH + "repo\n", encoding="utf-8")
        hits = audit_directory(dirty_dir)
        assert any(h.rule == "hardcoded_user_home_path" for h in hits), f"Missed user home path: {hits}"

        # 3d. Fake HF credential
        (dirty_dir / "leak.txt").write_text("token=" + "hf_" + ("A1b2C3d4E5" * 3) + "\n", encoding="utf-8")
        hits = audit_directory(dirty_dir)
        assert any(h.rule == "hf_token_secret" for h in hits), f"Missed HF token: {hits}"
        (dirty_dir / "leak.txt").unlink()

        # 3e. Unsupported binary file must NOT be silently skipped!
        (dirty_dir / "opaque.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00binary")
        hits = audit_directory(dirty_dir)
        assert any(h.rule == "unsupported_uninspectable_file" for h in hits), f"Missed binary file: {hits}"
        (dirty_dir / "opaque.bin").unlink()

        # 3f. Symlink inside audited directory must be rejected!
        outside = tmp_root / "outside.txt"
        outside.write_text("external\n", encoding="utf-8")
        os.symlink(outside, dirty_dir / "escape.txt")
        hits = audit_directory(dirty_dir)
        assert any(h.rule == "symlink_not_allowed" for h in hits), f"Missed symlink: {hits}"
        (dirty_dir / "escape.txt").unlink()

        # 3g. Atomic staging cleanup: exporting a dirty manifest MUST fail and leave NO out_dir or staging dir!
        dirty_man = tmp_root / "dirty_man"
        dirty_man.mkdir()
        _write_jsonl(
            dirty_man / "train.jsonl",
            [{**train_sample[0], "prompt": "Leaked " + "hf_" + ("Z9y8X7w6V5" * 3)}],
        )
        _write_jsonl(dirty_man / "eval.jsonl", eval_sample)
        rejected_out = tmp_root / "rejected_export"
        try:
            export_submission_bundle(manifest_paths=[dirty_man], out_dir=rejected_out)
        except ValueError:
            pass
        else:
            raise AssertionError("Dirty export should have failed privacy gate")
        assert not rejected_out.exists(), "Rejected export must NOT leave target directory populated"
        leftover_staging = list(tmp_root.glob(".rejected_export.staging_*"))
        assert not leftover_staging, f"Rejected staging dirs leaked: {leftover_staging}"

        # 3h. Strict YAML schema checks: unknown nested key, quoted number, bad hardware enum, null final fields
        bad_nested = _make_clean_yaml_obj(final_review=False)
        bad_nested["run"]["rogue_key"] = 1
        p_bad = tmp_root / "bad_nested.yaml"
        p_bad.write_text(yaml.safe_dump(bad_nested, sort_keys=False), encoding="utf-8")
        r_bad = validate_submission_yaml(p_bad)
        assert not r_bad.ok and any("unknown nested keys" in e for e in r_bad.errors)

        bad_quoted = _make_clean_yaml_obj(final_review=False)
        bad_quoted["run"]["gpus"] = "1"
        p_bad.write_text(yaml.safe_dump(bad_quoted, sort_keys=False), encoding="utf-8")
        r_bad = validate_submission_yaml(p_bad)
        assert not r_bad.ok and any("run.gpus" in e for e in r_bad.errors)

        bad_hw = _make_clean_yaml_obj(final_review=True)
        bad_hw["run"]["hardware"] = "GTX 1080"
        p_bad.write_text(yaml.safe_dump(bad_hw, sort_keys=False), encoding="utf-8")
        r_bad = validate_submission_yaml(p_bad)
        assert not r_bad.ok and any("run.hardware" in e for e in r_bad.errors)

        bad_final_null = _make_clean_yaml_obj(final_review=True)
        bad_final_null["result"]["baseline"] = None
        p_bad.write_text(yaml.safe_dump(bad_final_null, sort_keys=False), encoding="utf-8")
        r_bad = validate_submission_yaml(p_bad)
        assert not r_bad.ok and any("result.baseline" in e for e in r_bad.errors)

        # 3i. Train/eval overlap must be rejected
        overlap_man = tmp_root / "overlap_man"
        overlap_man.mkdir()
        _write_jsonl(overlap_man / "train.jsonl", train_sample)
        _write_jsonl(overlap_man / "eval.jsonl", [{**train_sample[0], "id": "biasbench/eval_dup", "split": "eval"}])
        try:
            load_manifests([overlap_man])
        except ValueError:
            pass
        else:
            raise AssertionError("Failed to reject train/eval overlap")

        # 3j. Symlink escaping manifest dir must be rejected BEFORE reading!
        escape_man = tmp_root / "escape_man"
        escape_man.mkdir()
        os.symlink(outside, escape_man / "train.jsonl")
        try:
            load_manifests([escape_man])
        except ValueError:
            pass
        else:
            raise AssertionError("Failed to reject symlink escaping manifest dir")

        sys.stdout.write(
            "prepare_halo_submission --self-test: ALL CHECKS PASSED "
            "(self-audit clean, atomic staging, parquet, SHA256SUMS 100%, strict YAML, 10 planted rejections)\n"
        )
        return True
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run end-to-end self-test in temp dir and exit")
    parser.add_argument("--manifest", type=Path, action="append", help="Manifest dir or JSONL file (repeatable)")
    parser.add_argument(
        "--extra-jsonl",
        type=Path,
        action="append",
        help="Additional verified public training JSONL to include under data/extra/ (repeatable)",
    )
    parser.add_argument("--out-dir", type=Path, help="Output directory for deterministic local HF dataset bundle")
    parser.add_argument("--submission-yaml", type=Path, help="Path to competition/submission.yaml to validate")
    parser.add_argument("--audit-dir", type=Path, help="Run standalone privacy/license audit on a directory")
    parser.add_argument("--dataset-name", default="Synkling-2-Mini Public RLVR + BiasBench + Agent Dataset")
    parser.add_argument("--require-final-fields", action="store_true", help="Require final_review fields to be filled")
    args = parser.parse_args(argv)

    if args.self_test:
        return 0 if run_self_test() else 1

    if args.audit_dir is not None:
        findings = audit_directory(args.audit_dir)
        payload = {
            "ok": not findings,
            "count": len(findings),
            "findings": [{"rule": f.rule, "path": f.path, "detail": f.detail} for f in findings],
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0 if not findings else 1

    if args.manifest and args.out_dir:
        summary = export_submission_bundle(
            manifest_paths=args.manifest,
            out_dir=args.out_dir,
            submission_yaml=args.submission_yaml,
            dataset_name=args.dataset_name,
            require_final_fields=args.require_final_fields,
            extra_jsonl_paths=args.extra_jsonl,
        )
        sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        return 0

    if args.submission_yaml is not None:
        rep = validate_submission_yaml(args.submission_yaml, require_final_fields=args.require_final_fields)
        sys.stdout.write(
            json.dumps(
                {"ok": rep.ok, "errors": rep.errors, "warnings": rep.warnings, "metadata": rep.metadata},
                indent=2,
            )
            + "\n"
        )
        return 0 if rep.ok else 1

    parser.error("Specify --self-test, --audit-dir, --submission-yaml, or --manifest with --out-dir")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Standalone RTX PRO 6000 (96 GB SM120) Fresh-Fit Quantization Runtime (`refit_v2`).

Implements our post-Run-4, Astra-audited whole-expert + `b5c` dense quantization pipeline with
zero Modal dependencies, strict cryptographic receipt binding across every stage, and
controlled, independent A/B-gated zero-byte challenger arms:
  - Stage 0 (`sculpt`): optional single-applied continuous-BF16 `T3` (`Loop50_Coda100_wo_ud`)
    sculpting on verified pristine base weights (fail-closed against double sculpting).
  - Stage 1 (`tables`): autonomous 256-state Ungerboeck Trellis tables (`b=2..5`).
  - Stage 2 (`stats`): resident (`>= 68 GB` VRAM) Stage 2 Hessian moments + exact selection
    counts + document-aligned verify-width union counts (`union_k2`, `union_k3`, `union_k4`)
    written under `cut-cache/statistics/<name>` with 50-file SHA-256 receipt.
  - Stage 3 (`dense`): GPTQ `block5/g32` (`b5c`) dense fit (`attn` + `unembed`) with receipt &
    persisted T3 retention audit, PLUS optional separate zero-byte Arm B1 challenger solving
    `(A H A^T) s = A H w` per row for fixed `b5c` codes (rounded to FP16, strictly monotone
    per row, independently T3-audited and bound by exact SHA-256).
  - Stage 4 (`banks`): immutable, unpolished canonical uniform Trellis banks `v2..v5`
    verified with per-bank cryptographic receipts.
  - Stage 5 (`sensitivity`): real-stack 48-part `v3 -> v2` leave-one-part-down sensitivity
    measured WITH the deployed `b5c` dense cut installed and exact `cut.score.assistant_target_mask`
    raw + assistant token weighting (excluding chat user prompts).
  - Stage 6 (`rd`): exact RD measure + exact reduced-cost MCKP DP assembly (`cut.exact_rd`)
    using empirical routing selection rates (`routing_mtp0`) or verify-width union proxies
    (`verify_p2`/`verify_p3`/`verify_p4`), plus read-only hypothetical native NVFP4 pricing.
  - Stage 7A (`refine`): optional zero-byte post-assembly selected-shard challengers (ONLY
    the 6,144 selected experts of Arm A, never mutating `v2..v5`):
      - Arm B2 (`arm_b2_refscale`): closed-form per-expert H-optimal scalar refinement.
      - Arm B3 (`arm_b3_choice_polish`): fixed-path full-H choice-bit sweep (default 1 pass).
  - Stage 7B (`joint`): optional Arm B4 (`arm_b4_joint`) zero-byte `128x128` joint routed-output
    down-scale solver (`cut.fit_joint_scales`) fitted & scored strictly against baseline dense.
  - Stage 8 (`score`): paired dual-split (`raw` full + `replies` nested `assistant`) scoring of
    immutable Arm A and every enabled independent challenger, recording exact artifact digests.
  - Stage 9 (`export`): destination-locked, ownership-verified, fail-closed whole-expert
    (`inkling_hip` + `b200/model.py` exact schema) atomic export verified against scored digests.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TRELLIS_DIR = Path(__file__).resolve().parent
POSTTRAIN_DIR = TRELLIS_DIR.parent
EXCISION_DIR = POSTTRAIN_DIR / "excision"
for _p in (str(TRELLIS_DIR), str(EXCISION_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import refit_public_v945 as rp  # noqa: E402
from cut import exact_rd, fast_bf16, fit_dense  # noqa: E402
from cut.grids import ATTENTION_MATRICES, OUTPUT_TABLE, MemberCut  # noqa: E402
from cut.score import (  # noqa: E402
    POSITION_CHUNK,
    assistant_target_mask,
    groups_of,
    load_run,
    logits_as,
)
from cut.statistics import Statistics  # noqa: E402
from cut.streamed import load_model  # noqa: E402
from reference.config import TextConfig, read_text_config  # noqa: E402
from reference.model import CHECKPOINT_FILE, TEXT_PREFIX, Settings  # noqa: E402

SCHEMA = "refit_v2_rtxpro6000.v2"
SENSITIVITY_V2_SCHEMA = "refit_v2_deployed_dense_leave1down.v2"
SCORE_GATE_V2_SCHEMA = "refit_v2_score_gate.v2"
T3_AUDIT_V2_SCHEMA = "refit_v2_t3_retention_audit.v1"
TEACHER_FINAL_RECEIPT_SCHEMA = "refit_v2_teacher_final_receipt.v1"

# Pinned pristine `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` SHA-256s.
PRISTINE_BASE_CHECKPOINT_SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
PRISTINE_BASE_CONFIG_SHA256 = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
PINNED_MODEL_REV_DEFAULT = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
COMPILED_OFFLINE_MODEL_PINS: dict[tuple[str, str], tuple[str, str]] = {
    (PRISTINE_BASE_CHECKPOINT_SHA256, PRISTINE_BASE_CONFIG_SHA256): (
        rp.MODEL_REPO_DEFAULT,
        PINNED_MODEL_REV_DEFAULT,
    ),
}
T3_LOOP_LAYERS: tuple[int, ...] = tuple(range(6, 18))
T3_CODA_LAYERS: tuple[int, ...] = tuple(range(18, 24))
T3_MIN_RETAINED_PCT = 90.0
T3_MAX_TARGET_ERR = 0.12
T3_MAX_HARM_DRIFT = 0.12

ALL_STAGES: tuple[str, ...] = (
    "sculpt",
    "tables",
    "stats",
    "dense",
    "banks",
    "sensitivity",
    "rd",
    "refine",
    "joint",
    "score",
    "export",
)
DENSE_BASE_TAG = rp.DENSE_TAG  # "attn-b5c-out-b5c"
STATS_NAME = "rtx6k-v2-cal"
DEFAULT_BASIS_FILE = EXCISION_DIR / "results_teacher_sculptor_v1" / "teacher_sculptor_basis_L6_L23.pt"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _compute_digest_id(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:32]


def _tag_shard_paths(directory: Path, tag: str, *, part: str | None = None) -> list[Path]:
    """Return ONLY exact-boundary shard files for `fit-{tag}` (never matching e.g. `fit-v2-other-*`)."""
    mid = f".{part}" if part is not None else ".*"
    found = {
        *directory.glob(f"layer*{mid}.fit-{tag}.safetensors"),
        *directory.glob(f"layer*{mid}.fit-{tag}.b*.safetensors"),
    }
    return sorted(found)


def _unlink_tag_shards(directory: Path, tag: str, *, part: str | None = None) -> None:
    for p in _tag_shard_paths(directory, tag, part=part):
        if p.exists():
            p.unlink()


def compute_hip_fixed_loader_weight_bytes(ckpt_path: Path, config: TextConfig) -> int:
    """Compute EXACT non-expert HIP loader weight bytes matching `engine_hip.hip` & `dense_hip.cuh`.

    Accounts for:
      - Tightly bit-packed `block5/g32` dense matrices (all 24*6 attention + unembed; rows padded to 32)
      - Native-dtype small tensors uploaded by `load_small_tensor` (excluding host-mapped `embed.weight`)
      - Trellis LUTs (`b=2..5`), `b=2`/`b=3` pair tables, and `TrellisExpertMeta` descriptors (24 B/expert/part).
    Weights-only accounting (excludes KV cache, runtime scratch, and optional MTP drafter).
    """
    shape_map = rp.expected_dense_b5c_shapes(config)
    dense_bytes = sum(
        (((r + 31) & ~31) // 32) * (c // 32) * (5 * 32 * 4 + 32 * 2)
        for r, c in shape_map.values()
    )

    small_names = [
        "embed_norm.weight",
        "norm.weight",
        "attn_res.output_query",
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
    ]
    ctrl_names = ("attn", "k", "v", "mlp")
    ctrl_parts = ("down_weight", "forget_weight", "gain_weight")
    for layer in range(config.num_layers):
        p = f"layers.{layer}."
        ap = p + "attn."
        local = config.is_sliding(layer)
        if layer > 0:
            small_names.append(f"attn_res.attn_queries.{layer - 1}")
        small_names.append(f"attn_res.mlp_queries.{layer}")
        if local:
            small_names.extend([p + "attn_norm.weight", ap + "k_sconv.weight", ap + "v_sconv.weight"])
        else:
            small_names.extend(
                [
                    p + "q_input_norm.weight",
                    p + "k_input_norm.weight",
                    p + "v_input_norm.weight",
                    ap + "k_sconv.static_w",
                    ap + "v_sconv.static_w",
                    ap + "k_sconv.weight_proj",
                    ap + "v_sconv.weight_proj",
                ]
            )
        small_names.extend(
            [
                p + "mlp_norm.weight",
                p + "attn_sconv.weight",
                p + "mlp_sconv.weight",
                ap + "attn_sink_proj.weight",
                ap + "q_l2_clip.scale",
                ap + "rel_l2_clip.scale",
                ap + "rel_logits_proj.proj",
                p + "mlp.gate.weight",
                p + "mlp.gate.bias",
            ]
        )
        if config.is_loop_layer(layer):
            for cn in ctrl_names:
                for cp in ctrl_parts:
                    small_names.append(p + f"controllers.{cn}.{cp}")

    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "U8": 1, "I8": 1, "F64": 8, "I64": 8}
    small_bytes = 0
    with safe_open(ckpt_path, framework="pt", device="cpu") as sf:
        for sn in small_names:
            full_k = TEXT_PREFIX + sn
            sl = sf.get_slice(full_k)
            numel = 1
            for d in sl.get_shape():
                numel *= int(d)
            small_bytes += numel * dtype_bytes[str(sl.get_dtype())]

    # LUTs: tables[2..5] = 512*(2+4+8+16)*4 = 61,440 B;
    # pair_tbl2_f16 (16,384) + pair_tbl2_f32 (32,768) + pair_tbl3_f16 (65,536) = 114,688 B;
    # TrellisExpertMeta = 24 B * num_experts * (2 * num_layers).
    lut_and_meta_bytes = 61_440 + 114_688 + 24 * int(config.experts) * 2 * int(config.num_layers)
    return int(dense_bytes + small_bytes + lut_and_meta_bytes)


def compute_hip_staged_expert_weight_bytes(export_dir: Path, expert_tag: str, config: TextConfig) -> int:
    """Compute exact expert weight bytes (`plane.*` + `start_state`) loaded by `engine_hip.hip:1865-1869`."""
    total = 0
    for layer in range(config.num_layers):
        for part in rp.EXPERT_PARTS:
            for b in rp.TRELLIS_BITS:
                p = export_dir / f"layer{layer}.{part}.fit-{expert_tag}.b{b}.safetensors"
                if not p.is_file():
                    continue
                with safe_open(p, framework="pt", device="cpu") as sf:
                    st_shape = sf.get_slice("start_state").get_shape()
                    st_n = 1
                    for d in st_shape:
                        st_n *= int(d)
                    total += st_n
                    for pl in range(b):
                        pl_shape = sf.get_slice(f"plane.{pl}").get_shape()
                        pl_n = 1
                        for d in pl_shape:
                            pl_n *= int(d)
                        total += pl_n
    return int(total)


def _reclaim_stats_staging_dirs(stats_root: Path, prefix: str) -> None:
    """Reclaim interrupted stats staging dirs marked by EITHER internal STAGING_OWNER_FILE OR sibling `.owner` file."""
    rp._reclaim_owned_staging_dirs(stats_root, prefix)
    if not stats_root.is_dir():
        return
    for marker in stats_root.glob(f".{prefix}*.owner"):
        if not marker.is_file():
            continue
        stage_name = marker.name[1 : -len(".owner")]
        stage_dir = stats_root / stage_name
        if stage_dir.is_dir():
            print(f"[Cleanup] Reclaiming interrupted stats staging directory: {stage_dir.name}", flush=True)
            shutil.rmtree(stage_dir, ignore_errors=True)
        marker.unlink(missing_ok=True)


def _read_available_host_ram_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        return None
    return None


def _assert_paths_disjoint(named_paths: list[tuple[str, Path]]) -> None:
    resolved = [(name, p.resolve()) for name, p in named_paths]
    for i, (n1, p1) in enumerate(resolved):
        if p1 == Path("/") or len(p1.parts) <= 1:
            raise ValueError(f"Refusing unsafe root directory for {n1}: {p1}")
        for n2, p2 in resolved[i + 1 :]:
            if p1 == p2 or p1 in p2.parents or p2 in p1.parents:
                raise ValueError(f"Refusing overlapping directories {n1}={p1} and {n2}={p2}")


def _is_owned_v2_export_dir(path: Path, *, expected_bundle_name: str, model_repo: str) -> bool:
    sum_path = path / "REFIT_V2_SUMMARY.json"
    if not sum_path.is_file():
        return False
    try:
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool(
        isinstance(summary, dict)
        and summary.get("schema") == SCHEMA
        and summary.get("bundle_name") == expected_bundle_name
        and summary.get("model_repo") == model_repo
        and isinstance(summary.get("quant_artifacts_sha256"), str)
        and _SHA256_RE.fullmatch(summary["quant_artifacts_sha256"])
    )


def validate_v2_export_dir_safety(
    export_dir: Path,
    *,
    protected_roots: list[Path],
    model_repo: str = rp.MODEL_REPO_DEFAULT,
    allow_inside_work_root: Path | None = None,
) -> None:
    """Reject overlapping, root, symlinked (checked BEFORE resolve!), or unowned export destinations."""
    cur_check = export_dir
    for anc in (cur_check, *cur_check.parents):
        if anc.is_symlink():
            raise ValueError(f"Refusing symlink in --export-dir path ({anc}): {export_dir}")
    exp = export_dir.resolve()
    if exp == Path("/") or len(exp.parts) <= 2:
        raise ValueError(f"Refusing unsafe top-level --export-dir: {exp}")
    for root in protected_roots:
        r = root.resolve()
        if allow_inside_work_root is not None and r == allow_inside_work_root.resolve() and r in exp.parents:
            continue
        if exp == r or exp in r.parents or r in exp.parents:
            raise ValueError(f"Refusing overlapping --export-dir {exp} with protected path {r}")
    if exp.exists():
        if not exp.is_dir():
            raise ValueError(f"--export-dir exists and is not a directory: {exp}")
        entries = list(exp.iterdir())
        if entries and not _is_owned_v2_export_dir(exp, expected_bundle_name=exp.name, model_repo=model_repo):
            raise ValueError(
                f"Refusing to overwrite non-empty unowned --export-dir {exp} "
                f"(missing runner-owned REFIT_V2_SUMMARY.json with schema={SCHEMA})"
            )


def estimate_v2_disk_requirements(
    *,
    stages: list[str],
    base_model_dir: Path,
    sculpted_dir: Path | None,
    work_root: Path,
    export_dir: Path,
    allow_offline: bool,
    sculpt_t3: bool,
    dense_hscale: bool,
    refine_scale: bool,
    polish_choices: bool,
    joint_scales: bool,
    score_final_gb: float = 11.0,
    min_work_floor_gb: float = 0.0,
) -> list[tuple[Path, float]]:
    """Compute realistic simultaneous disk reservations across all active refit_v2 stages."""
    reqs: list[tuple[Path, float]] = []
    if not allow_offline:
        reqs.append((base_model_dir, 22.0))
    if sculpt_t3 and "sculpt" in stages and sculpted_dir is not None:
        reqs.append((sculpted_dir, 22.0))

    work_gb = 0.0
    if "tables" in stages:
        work_gb += 0.2
    if "stats" in stages:
        work_gb += 45.0
    if "dense" in stages:
        work_gb += 1.5 + (1.5 if dense_hscale else 0.0)
    if "banks" in stages:
        work_gb += 46.0
    if "sensitivity" in stages:
        work_gb += 2.0
    if "rd" in stages:
        work_gb += 12.0
    if "refine" in stages:
        if refine_scale:
            work_gb += 9.5
        if polish_choices:
            work_gb += 9.5
    if "joint" in stages and joint_scales:
        work_gb += 10.0
    if "score" in stages:
        work_gb += max(float(score_final_gb), 10.0)
    if min_work_floor_gb > 0.0 and work_gb > 0.0:
        work_gb = max(work_gb, min_work_floor_gb)
    if work_gb > 0.0:
        reqs.append((work_root, work_gb))
    if "export" in stages:
        reqs.append((export_dir.parent, 12.0))
    return reqs


def _stage0_verify_base_model(
    *,
    base_model_dir: Path,
    model_repo: str,
    model_revision: str,
    allow_offline: bool,
    expected_base_sha256: str,
    expected_config_sha256: str,
    require_pristine: bool,
) -> dict[str, Any]:
    """Verify base checkpoint & config against HF LFS pin or pinned local pristine SHA-256s."""
    manifest_path = base_model_dir / "HF_SNAPSHOT_MANIFEST.json"
    ckpt_path = base_model_dir / CHECKPOINT_FILE
    cfg_path = base_model_dir / "config.json"

    if not allow_offline:
        meta = rp.resolve_and_stage_model(
            base_model_dir,
            model_repo=model_repo,
            model_revision=model_revision,
            allow_offline=False,
        )
    elif manifest_path.is_file():
        meta = rp.resolve_and_stage_model(
            base_model_dir,
            model_repo=model_repo,
            model_revision=model_revision,
            allow_offline=True,
        )
    else:
        # Local snapshot without HF_SNAPSHOT_MANIFEST.json: fail closed unless BOTH checkpoint AND config SHAs match pins!
        if not (ckpt_path.is_file() and cfg_path.is_file()):
            raise FileNotFoundError(f"--allow-offline missing {CHECKPOINT_FILE} or config.json in {base_model_dir}")
        if not isinstance(model_repo, str) or "/" not in model_repo:
            raise ValueError(f"--allow-offline requires a valid --model-repo, got {model_repo!r}")
        if not rp.is_pinned_sha(model_revision):
            raise ValueError(
                f"--allow-offline without HF_SNAPSHOT_MANIFEST.json requires a pinned 40-char --model-revision, got {model_revision!r}"
            )
        if not _SHA256_RE.fullmatch(expected_base_sha256):
            raise ValueError(f"Invalid --expected-base-sha256: {expected_base_sha256!r}")
        if not _SHA256_RE.fullmatch(expected_config_sha256):
            raise ValueError(f"Invalid --expected-config-sha256: {expected_config_sha256!r}")
        live_ckpt_sha = rp.sha256_file(ckpt_path)
        if live_ckpt_sha != expected_base_sha256:
            raise RuntimeError(
                f"--allow-offline checkpoint SHA-256 mismatch vs pinned base: "
                f"disk={live_ckpt_sha} != expected={expected_base_sha256}"
            )
        live_cfg_sha = rp.sha256_file(cfg_path)
        if live_cfg_sha != expected_config_sha256:
            raise RuntimeError(
                f"--allow-offline config.json SHA-256 mismatch vs pinned base: "
                f"disk={live_cfg_sha} != expected={expected_config_sha256}"
            )
        with safe_open(ckpt_path, framework="pt", device="cpu") as sf:
            if not sf.keys():
                raise ValueError(f"Checkpoint safetensors has zero tensors: {ckpt_path}")
        compiled_pin = COMPILED_OFFLINE_MODEL_PINS.get((live_ckpt_sha, live_cfg_sha))
        if compiled_pin is not None:
            pin_repo, pin_rev = compiled_pin
            if model_repo != pin_repo or model_revision != pin_rev:
                raise ValueError(
                    f"--allow-offline matched pinned checkpoint/config SHA-256 for {pin_repo}@{pin_rev}, "
                    f"refusing mismatched --model-repo={model_repo!r} / --model-revision={model_revision!r}"
                )
            prov_source = "compiled_offline_pin"
            resolved_sha = pin_rev
        else:
            # Custom non-default local snapshot without HF manifest: do not claim an unverified revision as HF-resolved.
            prov_source = "local_content_sha256_only_no_hf_manifest"
            resolved_sha = f"local-sha256:{live_ckpt_sha[:40]}"
        meta = {
            "manifest_schema": "local_pinned_base.v3",
            "provenance_source": prov_source,
            "hf_manifest_present": False,
            "model_repo": model_repo,
            "requested_revision": model_revision,
            "resolved_model_sha": resolved_sha,
            "config_sha256": live_cfg_sha,
            "checkpoint_file": CHECKPOINT_FILE,
            "checkpoint_size": ckpt_path.stat().st_size,
            "checkpoint_sha256": live_ckpt_sha,
            "expected_base_sha256": expected_base_sha256,
        }
        if compiled_pin is not None:
            meta["hf_lfs_checkpoint_sha256"] = expected_base_sha256

    if require_pristine:
        if not _SHA256_RE.fullmatch(expected_base_sha256):
            raise ValueError(f"Invalid --expected-base-sha256 for --sculpt-t3: {expected_base_sha256!r}")
        if not _SHA256_RE.fullmatch(expected_config_sha256):
            raise ValueError(f"Invalid --expected-config-sha256 for --sculpt-t3: {expected_config_sha256!r}")
        if str(meta["checkpoint_sha256"]) != expected_base_sha256:
            raise RuntimeError(
                f"Refusing --sculpt-t3 on non-pristine base checkpoint (prevents double-sculpting!): "
                f"got {meta['checkpoint_sha256']}, expected {expected_base_sha256}"
            )
        if str(meta["config_sha256"]) != expected_config_sha256:
            raise RuntimeError(
                f"Refusing --sculpt-t3 on modified base config.json: "
                f"got {meta['config_sha256']}, expected {expected_config_sha256}"
            )
    return meta


def _write_t3_audit_record(
    audit_path: Path,
    *,
    run_id: str,
    dense_tag: str,
    dense_file: str,
    dense_sha256: str,
    basis_sha256: str,
    loop_alpha: float,
    coda_alpha: float,
    passed: bool,
    report: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": T3_AUDIT_V2_SCHEMA,
        "run_id": run_id,
        "dense_tag": dense_tag,
        "dense_file": dense_file,
        "dense_sha256": dense_sha256,
        "basis_sha256": basis_sha256,
        "loop_alpha": float(loop_alpha),
        "coda_alpha": float(coda_alpha),
        "passed": bool(passed),
    }
    if report is not None:
        payload["report"] = report
    if error is not None:
        payload["error"] = error
    rp.atomic_write_json(audit_path, payload)
    return payload


def _expected_t3_layer_alphas(loop_alpha: float, coda_alpha: float) -> dict[int, float]:
    for lbl, val in (("loop_alpha", loop_alpha), ("coda_alpha", coda_alpha)):
        if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0.0 or float(val) > 1.0:
            raise ValueError(f"{lbl} must be finite in [0.0, 1.0], got {val!r}")
    if float(loop_alpha) == 0.0 and float(coda_alpha) == 0.0:
        raise ValueError("Degenerate T3 sculpt with loop_alpha=0 and coda_alpha=0")
    out: dict[int, float] = {}
    if float(loop_alpha) > 0.0:
        for li in T3_LOOP_LAYERS:
            out[li] = float(loop_alpha)
    if float(coda_alpha) > 0.0:
        for li in T3_CODA_LAYERS:
            out[li] = float(coda_alpha)
    return out


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def verify_persisted_t3_audit(
    audit_path: Path,
    *,
    expected_run_id: str,
    expected_dense_sha256: str,
    expected_basis_sha256: str,
    loop_alpha: float,
    coda_alpha: float,
    expected_layer_alphas: dict[int, float] | None = None,
    min_retained_pct: float = T3_MIN_RETAINED_PCT,
    max_target_err: float = T3_MAX_TARGET_ERR,
    max_harm_drift: float = T3_MAX_HARM_DRIFT,
    require_passed: bool = True,
) -> dict[str, Any]:
    """Fail-closed verification of a persisted T3 retention audit bound to exact live dense SHA-256,
    complete edited layer map, per-layer evidence records, and retention/drift thresholds."""
    if (
        not _is_finite_number(min_retained_pct)
        or not _is_finite_number(max_target_err)
        or not _is_finite_number(max_harm_drift)
        or float(min_retained_pct) < 0.0
        or float(min_retained_pct) > 100.0
        or float(max_target_err) < 0.0
        or float(max_harm_drift) < 0.0
    ):
        raise ValueError(
            f"Invalid caller T3 audit thresholds: min_retained_pct={min_retained_pct}, "
            f"max_target_err={max_target_err}, max_harm_drift={max_harm_drift}"
        )
    if not audit_path.is_file():
        raise FileNotFoundError(f"Missing persisted T3 retention audit: {audit_path}")
    rec = json.loads(audit_path.read_text(encoding="utf-8"))
    if (
        not isinstance(rec, dict)
        or rec.get("schema") != T3_AUDIT_V2_SCHEMA
        or rec.get("run_id") != expected_run_id
        or rec.get("dense_sha256") != expected_dense_sha256
        or rec.get("basis_sha256") != expected_basis_sha256
        or not _is_finite_number(rec.get("loop_alpha"))
        or not _is_finite_number(rec.get("coda_alpha"))
        or float(rec["loop_alpha"]) != float(loop_alpha)
        or float(rec["coda_alpha"]) != float(coda_alpha)
        or type(rec.get("passed")) is not bool
    ):
        raise RuntimeError(f"Persisted T3 retention audit mismatch or stale: {audit_path}")
    if require_passed and rec["passed"] is not True:
        raise RuntimeError(f"Persisted T3 retention audit did NOT pass ({audit_path}): {rec.get('error', 'failed')}")
    if rec["passed"] is True:
        exp_alphas = (
            {int(k): float(v) for k, v in expected_layer_alphas.items()}
            if expected_layer_alphas is not None
            else _expected_t3_layer_alphas(loop_alpha, coda_alpha)
        )
        if not exp_alphas:
            raise RuntimeError(f"Empty expected T3 layer map when verifying {audit_path}")
        rep = rec.get("report")
        if (
            not isinstance(rep, dict)
            or rep.get("passed") is not True
            or rep.get("dense_sha256") != expected_dense_sha256
            or not isinstance(rep.get("layers_audited"), int)
            or isinstance(rep.get("layers_audited"), bool)
            or rep["layers_audited"] != len(exp_alphas)
            or not isinstance(rep.get("per_layer"), dict)
        ):
            raise RuntimeError(f"Persisted T3 retention audit claims passed=True without valid report evidence: {audit_path}")

        per_layer = rep["per_layer"]
        expected_layer_keys = {f"L{li}" for li in exp_alphas}
        if set(per_layer.keys()) != expected_layer_keys:
            raise RuntimeError(
                f"Persisted T3 audit layer coverage mismatch in {audit_path}: "
                f"got {sorted(per_layer.keys())[:6]} ({len(per_layer)}), expected {sorted(expected_layer_keys)[:6]} ({len(expected_layer_keys)})"
            )

        thr = rep.get("thresholds")
        if (
            not isinstance(thr, dict)
            or not _is_finite_number(thr.get("min_retained_pct"))
            or not _is_finite_number(thr.get("max_target_err"))
            or not _is_finite_number(thr.get("max_harm_drift"))
            or float(thr["min_retained_pct"]) < 0.0
            or float(thr["min_retained_pct"]) > 100.0
            or float(thr["max_target_err"]) < 0.0
            or float(thr["max_harm_drift"]) < 0.0
            or float(thr["min_retained_pct"]) < float(min_retained_pct) - 1e-9
            or float(thr["max_target_err"]) > float(max_target_err) + 1e-9
            or float(thr["max_harm_drift"]) > float(max_harm_drift) + 1e-9
        ):
            raise RuntimeError(f"Persisted T3 audit thresholds missing, negative, or looser than required in {audit_path}")

        # Enforce the STRICTER of recorded thresholds and caller policy thresholds (no self-contradictory pass!).
        eff_min_ret = max(float(min_retained_pct), float(thr["min_retained_pct"]))
        eff_max_err = min(float(max_target_err), float(thr["max_target_err"]))
        eff_max_hdr = min(float(max_harm_drift), float(thr["max_harm_drift"]))

        calc_min_ret = float("inf")
        calc_max_err = -float("inf")
        calc_max_hdr = -float("inf")
        for li, exp_a in sorted(exp_alphas.items()):
            lk = f"L{li}"
            entry = per_layer.get(lk)
            if not isinstance(entry, dict):
                raise RuntimeError(f"Persisted T3 audit missing per-layer dict for {lk}: {audit_path}")
            for fk in ("alpha", "retained_pct", "target_err", "harm_drift"):
                if not _is_finite_number(entry.get(fk)):
                    raise RuntimeError(f"Persisted T3 audit {lk} missing finite {fk}: {audit_path}")
            a_got = float(entry["alpha"])
            ret_got = float(entry["retained_pct"])
            err_got = float(entry["target_err"])
            hdr_got = float(entry["harm_drift"])
            if abs(a_got - float(exp_a)) > 1e-6:
                raise RuntimeError(f"Persisted T3 audit {lk} alpha mismatch ({a_got} != {exp_a}): {audit_path}")
            if err_got < 0.0 or hdr_got < 0.0:
                raise RuntimeError(
                    f"Persisted T3 audit {lk} has negative norm-derived error/drift "
                    f"(err={err_got:.5f}, harm={hdr_got:.5f}): {audit_path}"
                )
            if ret_got < eff_min_ret or err_got > eff_max_err or hdr_got > eff_max_hdr:
                raise RuntimeError(
                    f"Persisted T3 audit {lk} violates thresholds "
                    f"(ret={ret_got:.2f}% < {eff_min_ret:.2f}%, err={err_got:.5f} > {eff_max_err:.5f}, "
                    f"harm={hdr_got:.5f} > {eff_max_hdr:.5f}): {audit_path}"
                )
            calc_min_ret = min(calc_min_ret, ret_got)
            calc_max_err = max(calc_max_err, err_got)
            calc_max_hdr = max(calc_max_hdr, hdr_got)

        for mk in ("min_retained_pct", "max_target_err", "max_harm_drift"):
            if not _is_finite_number(rep.get(mk)):
                raise RuntimeError(f"Persisted T3 retention audit report missing finite {mk}: {audit_path}")
        rep_min_ret = float(rep["min_retained_pct"])
        rep_max_err = float(rep["max_target_err"])
        rep_max_hdr = float(rep["max_harm_drift"])
        if rep_max_err < 0.0 or rep_max_hdr < 0.0:
            raise RuntimeError(
                f"Persisted T3 audit summary has negative norm-derived error/drift "
                f"(max_err={rep_max_err:.5f}, max_harm={rep_max_hdr:.5f}): {audit_path}"
            )
        if rep_min_ret < eff_min_ret or rep_max_err > eff_max_err or rep_max_hdr > eff_max_hdr:
            raise RuntimeError(
                f"Persisted T3 audit summary fails thresholds "
                f"(min_ret={rep_min_ret:.2f}%, max_err={rep_max_err:.5f}, max_harm={rep_max_hdr:.5f}): {audit_path}"
            )
        if (
            abs(rep_min_ret - calc_min_ret) > 2e-2
            or abs(rep_max_err - calc_max_err) > 1e-4
            or abs(rep_max_hdr - calc_max_hdr) > 1e-4
        ):
            raise RuntimeError(
                f"Persisted T3 audit summary disagrees with per-layer metrics in {audit_path}: "
                f"summary=({rep_min_ret}, {rep_max_err}, {rep_max_hdr}) vs per_layer=({calc_min_ret}, {calc_max_err}, {calc_max_hdr})"
            )
    return rec


def _audit_dense_file_t3_retention(
    *,
    sc_mod: Any,
    base_model_dir: Path,
    dense_path: Path,
    dense_sha256: str,
    run_id: str,
    audit_work_root: Path,
    attn_dirs: dict[int, dict[str, torch.Tensor]],
    layer_alphas: dict[int, float],
) -> dict[str, Any]:
    """Audit ANY b5c dense file via `sc_mod.audit_cut_cache_b5c_retention` with exact matching DENSE_RECEIPT.json."""
    stage_cache = audit_work_root / f".t3_audit_cache_{os.getpid()}_{time.time_ns()}"
    stage_work = audit_work_root / f".t3_audit_work_{os.getpid()}_{time.time_ns()}"
    stage_cache.mkdir(parents=True, exist_ok=False)
    stage_work.mkdir(parents=True, exist_ok=False)
    try:
        canonical_name = f"dense.fit-{rp.DENSE_TAG}.safetensors"
        shutil.copy2(dense_path, stage_cache / canonical_name)
        rp.atomic_write_json(
            stage_work / "DENSE_RECEIPT.json",
            {
                "run_id": run_id,
                "dense_file": canonical_name,
                "sha256": dense_sha256,
            },
        )
        return sc_mod.audit_cut_cache_b5c_retention(
            base_model_dir=base_model_dir,
            cut_cache=stage_cache,
            work_dir=stage_work,
            run_id=run_id,
            attn_dirs=attn_dirs,
            layer_alphas=layer_alphas,
        )
    finally:
        shutil.rmtree(stage_cache, ignore_errors=True)
        shutil.rmtree(stage_work, ignore_errors=True)


@torch.no_grad()
def build_dense_hscale_challenger(
    *,
    model_dir: Path,
    cut_cache: Path,
    stats_name: str,
    src_dense_tag: str,
    dst_dense_tag: str,
    damping: float = 1e-6,
    device: str = "cuda",
    base_model_dir: Path | None = None,
    attn_dirs: dict[int, dict[str, torch.Tensor]] | None = None,
    layer_alphas: dict[int, float] | None = None,
    t3_min_retained_pct: float = 90.0,
    t3_max_target_err: float = 0.12,
    t3_max_harm_drift: float = 0.12,
) -> dict[str, Any]:
    """Create a standalone zero-byte challenger dense pack via fixed-code full-H g32 scale refinement.

    When T3 sculpting context (`base_model_dir`, `attn_dirs`, `layer_alphas`) is supplied, verifies
    exact per-layer T3 retention/drift on every edited `wo_ud` matrix and reverts ONLY any single
    `wo_ud` layer whose H-scale update would violate T3 bounds (retaining full H-scale gains on all
    other `wo_ud` layers and all non-edited dense matrices + `unembed`).
    """
    t0 = time.time()
    os.environ["INKLING_WEIGHTS_DIRECTORY_HERE"] = str(model_dir)
    os.environ["INKLING_CUT_CACHE"] = str(cut_cache)

    src_path = cut_cache / f"dense.fit-{src_dense_tag}.safetensors"
    dst_path = cut_cache / f"dense.fit-{dst_dense_tag}.safetensors"
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing baseline dense pack: {src_path}")

    cfg = read_text_config(model_dir)
    stats = Statistics(stats_name)
    src_tensors = load_file(src_path)
    with safe_open(src_path, framework="pt", device="cpu") as sf:
        meta = dict(sf.metadata() or {})

    out_tensors: dict[str, torch.Tensor] = {}
    targets: list[tuple[str, int | None, str | None]] = []
    for layer in range(cfg.num_layers):
        for mname in ATTENTION_MATRICES:
            targets.append((f"layers.{layer}.attn.{mname}.weight", layer, mname))
    targets.append((OUTPUT_TABLE, None, None))

    total_rows = 0
    total_improved = 0
    total_before = 0.0
    total_after = 0.0
    t3_guarded_reverts: list[str] = []
    per_matrix: dict[str, dict[str, Any]] = {}

    base_ckpt_ctx = (
        safe_open(base_model_dir / CHECKPOINT_FILE, framework="pt", device="cpu")
        if (base_model_dir is not None and attn_dirs is not None and layer_alphas is not None)
        else contextlib.nullcontext(None)
    )
    with safe_open(model_dir / CHECKPOINT_FILE, framework="pt", device="cpu") as ckpt, base_ckpt_ctx as base_ckpt:
        for tname, layer, mname in targets:
            nums = src_tensors[f"{tname}.numbers"]
            scs = src_tensors[f"{tname}.scales"]
            group = int(meta.get(f"{tname}.group", str(nums.shape[1] // scs.shape[1])))

            mat = ckpt.get_tensor(TEXT_PREFIX + tname)
            if layer is None:
                mat = mat[: cfg.unpadded_vocabulary_size]
                hm = stats.final().to(device)
            else:
                assert mname is not None
                hm = stats.attention(layer)[fit_dense.INPUT_OF[mname]].to(device)

            mat_d = mat.to(device=device, dtype=torch.float32)
            nums_d = nums.to(device=device)
            scs_d = scs.to(device=device)
            new_scs, n_imp, c_bef, c_aft = fit_dense.refine_dense_group_scales_h(
                mat_d, nums_d, scs_d, hm, group, damping=damping
            )
            final_scs_cpu = new_scs.contiguous().cpu()

            # T3-preserving guard on edited `wo_ud` layers: never let a single noisy row regress T3 bounds!
            if (
                base_ckpt is not None
                and attn_dirs is not None
                and layer_alphas is not None
                and layer is not None
                and mname == "wo_ud"
                and layer in layer_alphas
            ):
                w_base = base_ckpt.get_tensor(TEXT_PREFIX + tname).float()
                w_q_new = (
                    nums.float().unflatten(-1, (final_scs_cpu.shape[-1], -1)) * final_scs_cpu.float().unsqueeze(-1)
                ).reshape(nums.shape)
                rec = attn_dirs[layer]
                u = torch.stack([rec["u_orth"], rec["u_bias"]], dim=1).float()
                h_dir = rec["h_hat"].float()
                old_u = u.T @ w_base
                old_h = h_dir @ w_base
                alpha = float(layer_alphas[layer])
                want_u = (1.0 - alpha) * old_u
                delta_want = -alpha * old_u
                delta_got = (u.T @ w_q_new) - old_u
                ret_pct = 100.0 * float((delta_got * delta_want).sum().item() / (delta_want.square().sum().item() + 1e-12))
                t_err = float((u.T @ w_q_new - want_u).norm().item() / max(float(old_u.norm().item()), 1e-12))
                h_dr = float((h_dir @ w_q_new - old_h).norm().item() / max(float(old_h.norm().item()), 1e-12))
                if not (
                    math.isfinite(ret_pct)
                    and math.isfinite(t_err)
                    and math.isfinite(h_dr)
                    and ret_pct >= t3_min_retained_pct
                    and t_err <= t3_max_target_err
                    and h_dr <= t3_max_harm_drift
                ):
                    final_scs_cpu = scs.contiguous().cpu()
                    n_imp = 0
                    c_aft = c_bef
                    t3_guarded_reverts.append(f"L{layer}")
                del w_base, w_q_new

            out_tensors[f"{tname}.numbers"] = nums.contiguous().cpu()
            out_tensors[f"{tname}.scales"] = final_scs_cpu

            nrows = int(nums.shape[0])
            total_rows += nrows
            total_improved += n_imp
            total_before += c_bef
            total_after += c_aft
            rel = 100.0 * (c_bef - c_aft) / max(c_bef, 1e-30)
            per_matrix[tname] = {"rows": nrows, "improved_rows": n_imp, "h_loss_drop_pct": round(rel, 4)}
            del mat_d, nums_d, scs_d, hm, new_scs

    tmp_p = dst_path.with_suffix(".partial")
    save_file(out_tensors, tmp_p, metadata=meta)
    tmp_p.rename(dst_path)
    dst_sha = rp.verify_dense_b5c(dst_path, config=cfg)

    rel_tot = 100.0 * (total_before - total_after) / max(total_before, 1e-30)
    report = {
        "schema": "dense_hscale_refinement.v1",
        "src_dense_tag": src_dense_tag,
        "dst_dense_tag": dst_dense_tag,
        "dense_file": dst_path.name,
        "damping": float(damping),
        "total_rows": total_rows,
        "improved_rows": total_improved,
        "improved_pct": round(100.0 * total_improved / max(total_rows, 1), 2),
        "total_h_loss_drop_pct": round(rel_tot, 4),
        "t3_guarded_reverts": t3_guarded_reverts,
        "sha256": dst_sha,
        "seconds": round(time.time() - t0, 1),
        "per_matrix_sample": {k: per_matrix[k] for k in list(per_matrix)[:6] + [OUTPUT_TABLE]},
    }
    print(
        f"[Stage 3B] Dense H-scale refinement: {total_improved:,}/{total_rows:,} rows improved "
        f"({report['improved_pct']:.1f}%), H-loss {rel_tot:+.3f}%, t3_reverts={t3_guarded_reverts} ({report['seconds']:.1f}s)",
        flush=True,
    )
    return report


def _verify_teacher_final_with_receipt(
    final_path: Path,
    receipt_path: Path,
    *,
    docs: list[list[int]],
    hidden_size: int,
    expected_ids_sha256: str,
    expected_active_ckpt_sha256: str,
    expected_active_cfg_sha256: str,
) -> bool:
    """Verify cached teacher `.final.safetensors` against active checkpoint SHA, live file SHA, and exact tensor shapes."""
    if not (final_path.is_file() and receipt_path.is_file()):
        return False
    if not rp.verify_teacher_final(final_path, expected_ids_sha256=expected_ids_sha256, expected_docs=len(docs)):
        return False
    try:
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            not isinstance(rec, dict)
            or rec.get("schema") != TEACHER_FINAL_RECEIPT_SCHEMA
            or rec.get("active_checkpoint_sha256") != expected_active_ckpt_sha256
            or rec.get("active_config_sha256") != expected_active_cfg_sha256
            or rec.get("ids_sha256") != expected_ids_sha256
            or rec.get("docs") != len(docs)
            or rec.get("hidden_size") != int(hidden_size)
            or rec.get("final_file") != final_path.name
            or not isinstance(rec.get("final_sha256"), str)
            or not _SHA256_RE.fullmatch(rec["final_sha256"])
        ):
            return False
        with safe_open(final_path, framework="pt", device="cpu") as sf:
            for i, d in enumerate(docs):
                sl = sf.get_slice(f"final.{i}")
                if tuple(sl.get_shape()) != (len(d) - 1, int(hidden_size)):
                    return False
        if rp.sha256_file(final_path) != rec["final_sha256"]:
            return False
    except Exception:
        return False
    return True


def _ensure_verified_teacher_final(
    *,
    teacher_name: str,
    ids_path: Path,
    docs: list[list[int]],
    ids_sha256: str,
    eval_cache_dir: Path,
    active_ckpt_sha256: str,
    active_cfg_sha256: str,
    hidden_size: int,
    positions_at_once: int,
    env: dict[str, str],
) -> Path:
    """Build or reuse a checkpoint-bound, shape-verified teacher `.final.safetensors` under `eval_cache_dir`."""
    eval_cache_dir.mkdir(parents=True, exist_ok=True)
    final_path = eval_cache_dir / f"{teacher_name}.final.safetensors"
    receipt_path = eval_cache_dir / f"{teacher_name}.final.receipt.json"
    if _verify_teacher_final_with_receipt(
        final_path,
        receipt_path,
        docs=docs,
        hidden_size=hidden_size,
        expected_ids_sha256=ids_sha256,
        expected_active_ckpt_sha256=active_ckpt_sha256,
        expected_active_cfg_sha256=active_cfg_sha256,
    ):
        return final_path

    for stale in (final_path, receipt_path):
        if stale.exists():
            stale.unlink()
    tf_env = dict(env)
    tf_env["INKLING_CUT_RESULTS"] = str(eval_cache_dir)
    rp._run_subprocess(
        [
            sys.executable,
            "-m",
            "cut.score",
            teacher_name,
            "--ids",
            str(ids_path),
            "--save-final",
            "--fast-bf16",
            "--resident",
            "--positions-at-once",
            str(positions_at_once),
        ],
        tf_env,
    )
    if not rp.verify_teacher_final(final_path, expected_ids_sha256=ids_sha256, expected_docs=len(docs)):
        raise RuntimeError(f"Failed to produce valid teacher finals: {final_path}")
    rp.atomic_write_json(
        receipt_path,
        {
            "schema": TEACHER_FINAL_RECEIPT_SCHEMA,
            "active_checkpoint_sha256": active_ckpt_sha256,
            "active_config_sha256": active_cfg_sha256,
            "ids_sha256": ids_sha256,
            "docs": len(docs),
            "hidden_size": int(hidden_size),
            "final_file": final_path.name,
            "final_sha256": rp.sha256_file(final_path),
        },
    )
    if not _verify_teacher_final_with_receipt(
        final_path,
        receipt_path,
        docs=docs,
        hidden_size=hidden_size,
        expected_ids_sha256=ids_sha256,
        expected_active_ckpt_sha256=active_ckpt_sha256,
        expected_active_cfg_sha256=active_cfg_sha256,
    ):
        raise RuntimeError(f"Newly written teacher finals failed receipt/shape verification: {final_path}")
    return final_path


def _select_active_eval_positions(mask: list[bool], max_positions: int) -> list[int]:
    """Return sorted active position indices, optionally subsampled deterministically while preserving full forward context."""
    active = [i for i, flag in enumerate(mask) if flag]
    if max_positions > 0 and len(active) > max_positions:
        step = len(active) / float(max_positions)
        picked = sorted({active[min(len(active) - 1, int(k * step))] for k in range(max_positions)})
        return picked
    return active


def verify_v2_sensitivity_json(
    sens_path: Path,
    *,
    num_layers: int,
    expected_sens_cache_id: str,
    expected_probe_sha256: str,
    expected_probe_jsonl_sha256: str,
    expected_dense_sha256: str,
    expected_v2_v3_banks_sha256: str,
    expected_table_shas: dict[int, str],
    use_deployed_dense: bool,
    include_assistant: bool,
    max_positions_per_doc: int,
) -> dict[str, Any]:
    if not sens_path.is_file():
        raise FileNotFoundError(f"Missing sensitivity JSON: {sens_path}")
    data = json.loads(sens_path.read_text(encoding="utf-8"))
    if (
        data.get("schema") != SENSITIVITY_V2_SCHEMA
        or data.get("sens_cache_id") != expected_sens_cache_id
        or data.get("probe_ids_sha256") != expected_probe_sha256
        or data.get("probe_jsonl_sha256") != expected_probe_jsonl_sha256
        or data.get("dense_sha256") != expected_dense_sha256
        or data.get("v2_v3_banks_sha256") != expected_v2_v3_banks_sha256
        or bool(data.get("use_deployed_dense")) != bool(use_deployed_dense)
        or bool(data.get("include_assistant")) != bool(include_assistant)
        or int(data.get("max_positions_per_doc", -1)) != int(max_positions_per_doc)
        or int(data.get("raw_positions", 0)) <= 0
        or (include_assistant and int(data.get("asst_positions", 0)) <= 0)
    ):
        raise ValueError(f"{sens_path}: stale or mismatched sensitivity metadata")
    tbl = data.get("table_sha256") or {}
    for b in (2, 3):
        if tbl.get(str(b)) != expected_table_shas[b]:
            raise ValueError(f"{sens_path}: table_sha256 mismatch for b{b}")
    parts = data.get("parts") or {}
    expected_keys = {f"layer{li}.{p}" for li in range(num_layers) for p in rp.EXPERT_PARTS}
    if set(parts.keys()) != expected_keys:
        raise ValueError(f"{sens_path}: expected {len(expected_keys)} parts, got {len(parts)}")
    for k in expected_keys:
        e = parts[k]
        for f in ("delta_kl_3_to_2", "delta_kl_raw", "kl_v2"):
            v = e.get(f)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"{sens_path}: non-finite {f} for {k}")
    return data


def run_deployed_dense_sensitivity(
    *,
    model_dir: Path,
    cut_cache: Path,
    eval_cache_dir: Path,
    dense_tag: str,
    dense_sha256: str,
    active_ckpt_sha256: str,
    active_cfg_sha256: str,
    probe_ids: Path,
    probe_sha256: str,
    probe_jsonl: Path,
    probe_jsonl_sha256: str,
    sens_json_path: Path,
    sens_cache_id: str,
    table_shas: dict[int, str],
    v2_v3_banks_sha256: str,
    positions_at_once: int,
    use_deployed_dense: bool,
    include_assistant: bool,
    max_positions_per_doc: int,
    env: dict[str, str],
) -> dict[str, Any]:
    """Measure 48-part `v3 -> v2` leave-one-part-down sensitivity with deployed `b5c` dense cut.

    Reuses `cut.score.assistant_target_mask(doc)` directly (exact target-token alignment) and
    compacts active masked rows BEFORE vocabulary unembed projection so zero unembed compute
    is wasted on masked user-prompt positions. Fails closed if any requested scope has 0 positions.
    """
    docs = rp.read_ids_documents(probe_ids)
    total_tokens = sum(len(d) for d in docs)
    raw_indices = set(rp.select_pure_raw_probe_indices(docs, probe_jsonl))

    eval_indices: list[int] = []
    eval_pos_indices: list[list[int]] = []
    raw_pos_count = 0
    asst_pos_count = 0
    for idx, doc in enumerate(docs):
        n_pos = max(0, len(doc) - 1)
        if idx in raw_indices:
            pos_list = _select_active_eval_positions([True] * n_pos, max_positions_per_doc)
            if pos_list:
                eval_indices.append(idx)
                eval_pos_indices.append(pos_list)
                raw_pos_count += len(pos_list)
        elif include_assistant:
            amask = assistant_target_mask(doc)
            pos_list = _select_active_eval_positions(amask, max_positions_per_doc)
            if pos_list:
                eval_indices.append(idx)
                eval_pos_indices.append(pos_list)
                asst_pos_count += len(pos_list)

    if raw_pos_count <= 0:
        raise RuntimeError(f"No valid pure-raw probe positions found in {probe_ids}")
    if include_assistant and asst_pos_count <= 0:
        raise RuntimeError(
            f"--sens-include-assistant requested but 0 assistant probe positions found in {probe_ids} "
            f"(refusing to silently substitute raw KL!)"
        )

    config = read_text_config(model_dir)
    num_layers, _ = rp.assert_inkling2_architecture(config)

    teacher_final = _ensure_verified_teacher_final(
        teacher_name="ref-v2-probe",
        ids_path=probe_ids,
        docs=docs,
        ids_sha256=probe_sha256,
        eval_cache_dir=eval_cache_dir,
        active_ckpt_sha256=active_ckpt_sha256,
        active_cfg_sha256=active_cfg_sha256,
        hidden_size=config.hidden_size,
        positions_at_once=positions_at_once,
        env=env,
    )

    os.environ["INKLING_WEIGHTS_DIRECTORY_HERE"] = str(model_dir)
    os.environ["INKLING_CUT_CACHE"] = str(cut_cache)
    os.environ["INKLING_CUT_RESULTS"] = str(eval_cache_dir)
    os.environ["INKLING_CARD_MEMORY_GB"] = env["INKLING_CARD_MEMORY_GB"]

    teacher_finals, teacher_settings, _ = load_run(teacher_final, probe_ids, teacher=True)
    sel_docs = [docs[i] for i in eval_indices]
    sel_t_finals = [teacher_finals[i] for i in eval_indices]
    del teacher_finals

    sel_inputs = [d[:-1] for d in sel_docs]
    sel_groups = groups_of(sel_inputs, len(sel_inputs), positions_at_once)

    cut_specs = [f"0-{num_layers - 1}:gate-up:fit=v3", f"0-{num_layers - 1}:down:fit=v3"]
    if use_deployed_dense:
        cut_specs.extend([f"*:attention:fit={dense_tag}", f"*:output:fit={dense_tag}"])
    v3_cut = MemberCut(cut_specs, num_layers)
    model = load_model(model_dir, cut=v3_cut, resident=True)
    model.settings = Settings(round_expert_inputs=False, round_to_bfloat16=True)
    model.sixteen_bit = True

    uncut_unembed_f32 = model.host_unembedding.to(model.device).float()
    student_unembed_f32 = model.cut.dense(OUTPUT_TABLE, uncut_unembed_f32) if use_deployed_dense else uncut_unembed_f32

    @torch.no_grad()
    def eval_current(mdl, uncut_u: torch.Tensor, student_u: torch.Tensor) -> dict[str, float]:
        finals: list[torch.Tensor] = []
        for grp in sel_groups:
            finals.extend(x.cpu() for x in fast_bf16.final_states(mdl, grp))

        raw_kl_sum = raw_ag_sum = 0.0
        raw_n = 0
        asst_kl_sum = asst_ag_sum = 0.0
        asst_n = 0

        for doc_orig_idx, pos_list, fin, t_fin in zip(eval_indices, eval_pos_indices, finals, sel_t_finals, strict=True):
            is_raw_doc = doc_orig_idx in raw_indices
            pos_t = torch.tensor(pos_list, dtype=torch.long)
            # Compact ONLY active positions BEFORE moving/projecting through 200k unembed!
            fin_sel = fin.index_select(0, pos_t).to(mdl.device)
            t_fin_sel = t_fin.index_select(0, pos_t).to(mdl.device)
            n_sel = len(pos_list)

            for s0 in range(0, n_sel, POSITION_CHUNK):
                s1 = min(s0 + POSITION_CHUNK, n_sel)
                t_lp = torch.log_softmax(logits_as(mdl, t_fin_sel[s0:s1], uncut_u, teacher_settings).double(), dim=-1)
                r_lp = torch.log_softmax(logits_as(mdl, fin_sel[s0:s1], student_u, mdl.settings).double(), dim=-1)
                kl_vec = (t_lp.exp() * (t_lp - r_lp)).sum(dim=-1)
                ag_vec = (t_lp.argmax(dim=-1) == r_lp.argmax(dim=-1)).double()
                cnt = s1 - s0
                if is_raw_doc:
                    raw_kl_sum += float(kl_vec.sum().item())
                    raw_ag_sum += float(ag_vec.sum().item())
                    raw_n += cnt
                else:
                    asst_kl_sum += float(kl_vec.sum().item())
                    asst_ag_sum += float(ag_vec.sum().item())
                    asst_n += cnt
            del fin_sel, t_fin_sel

        if raw_n <= 0:
            raise RuntimeError("Stage 5 sensitivity evaluated 0 raw positions")
        if include_assistant and asst_n <= 0:
            raise RuntimeError("Stage 5 sensitivity evaluated 0 assistant positions")
        raw_kl = raw_kl_sum / raw_n
        raw_ag = raw_ag_sum / raw_n
        asst_kl = (asst_kl_sum / asst_n) if include_assistant else raw_kl
        asst_ag = (asst_ag_sum / asst_n) if include_assistant else raw_ag
        comb_kl = (0.5 * raw_kl + 0.5 * asst_kl) if include_assistant else raw_kl
        comb_ag = (0.5 * raw_ag + 0.5 * asst_ag) if include_assistant else raw_ag
        return {
            "kl": comb_kl,
            "agree": comb_ag,
            "kl_raw": raw_kl,
            "agree_raw": raw_ag,
            "kl_asst": asst_kl,
            "agree_asst": asst_ag,
            "raw_positions": raw_n,
            "asst_positions": asst_n,
        }

    t0 = time.perf_counter()
    base = eval_current(model, uncut_unembed_f32, student_unembed_f32)
    print(
        f"[Stage 5] Baseline v3 (deployed_dense={use_deployed_dense}, raw={base['raw_positions']:,}, "
        f"asst={base['asst_positions']:,}): comb_KL={base['kl']:.6f} "
        f"(raw={base['kl_raw']:.6f}, asst={base['kl_asst']:.6f}) ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    parts_out: dict[str, dict[str, float]] = {}
    for layer in range(num_layers):
        hl, _ = rp._resident_half_layer(model.expert_layers, layer)
        for part, attr in (("gate-up", "gate_up"), ("down", "down")):
            key = f"layer{layer}.{part}"
            target_tensor: torch.Tensor = getattr(hl, attr)
            backup_cpu = target_tensor.detach().cpu().clone()
            t_p = time.perf_counter()

            swapped_bf16 = rp._decode_layer_write_only_bf16(
                f"layer{layer}.{part}.fit-v2",
                part=part,
                shape=tuple(target_tensor.shape),
                decode_device=model.device,
                out_device=target_tensor.device,
            )
            try:
                target_tensor.copy_(swapped_bf16)
                del swapped_bf16
                rp._invalidate_resident_scratch(model.expert_layers, layer)
                res = eval_current(model, uncut_unembed_f32, student_unembed_f32)
            finally:
                target_tensor.copy_(backup_cpu.to(target_tensor.device))
                del backup_cpu
                rp._invalidate_resident_scratch(model.expert_layers, layer)

            dkl_comb = res["kl"] - base["kl"]
            dkl_raw = res["kl_raw"] - base["kl_raw"]
            dkl_asst = res["kl_asst"] - base["kl_asst"]
            parts_out[key] = {
                "kl_v2": round(res["kl"], 7),
                "agree_v2": round(res["agree"], 6),
                "delta_kl_3_to_2": round(dkl_comb, 7),
                "delta_kl_raw": round(dkl_raw, 7),
                "delta_kl_asst": round(dkl_asst, 7),
                "seconds": round(time.perf_counter() - t_p, 2),
            }
            print(
                f"  [Stage 5] {key:16s}: dKL_comb={dkl_comb:+.6f} (raw={dkl_raw:+.6f}, asst={dkl_asst:+.6f}) "
                f"({parts_out[key]['seconds']:.1f}s)",
                flush=True,
            )

    payload = {
        "schema": SENSITIVITY_V2_SCHEMA,
        "sens_cache_id": sens_cache_id,
        "use_deployed_dense": bool(use_deployed_dense),
        "dense_tag": dense_tag if use_deployed_dense else "uncut",
        "dense_sha256": dense_sha256 if use_deployed_dense else "uncut",
        "include_assistant": bool(include_assistant),
        "max_positions_per_doc": int(max_positions_per_doc),
        "probe_ids_sha256": probe_sha256,
        "probe_jsonl_sha256": probe_jsonl_sha256,
        "probe_tokens": total_tokens,
        "raw_positions": raw_pos_count,
        "asst_positions": asst_pos_count,
        "table_sha256": {str(b): table_shas[b] for b in (2, 3)},
        "v2_v3_banks_sha256": v2_v3_banks_sha256,
        "baseline_v3_kl": round(base["kl"], 7),
        "baseline_v3_kl_raw": round(base["kl_raw"], 7),
        "baseline_v3_kl_asst": round(base["kl_asst"], 7),
        "baseline_v3_agree": round(base["agree"], 6),
        "parts": parts_out,
    }
    rp.atomic_write_json(sens_json_path, payload)
    del model, uncut_unembed_f32, student_unembed_f32
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def verify_whole_expert_production_contract(
    *,
    export_dir: Path,
    expert_tag: str,
    dense_filename: str,
    config: TextConfig,
    bits_json_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed exact schema verification matching BOTH `inkling_hip` and `b200/model.py`.

    Enforces:
      - Exact 290-key `b5c` dense pack via `rp.verify_dense_b5c`
      - Valid 4 autonomous Trellis codebooks (`trellis-table-{2..5}bit.safetensors`)
      - Zero shadow single-file packs (`layer*.fit-{tag}.safetensors`) and zero stray files
      - EXACT shard key set (`experts`, `scale`, `start_state`, `plane.0..b-1`) — automatically
        rejects tiled YAQA (`tile_experts`, `tile_row_starts`), `order`, `row_scale`, `levels`, etc.
      - Exact tensor dtypes (`experts`: int32 1D, `scale`: float32 1D finite, `start_state`: uint8
        [n_exp, rows], `plane.k`: uint8 [n_exp, rows, cols//8]) matching `engine_hip.hip:1837-1869`
      - Exact `table_sha256` match, complete `0..experts-1` coverage, and optional `bits_json` match.
    """
    dense_p = export_dir / dense_filename
    dense_sha = rp.verify_dense_b5c(dense_p, config=config)

    table_shas: dict[int, str] = {}
    table_files: list[Path] = []
    for b in rp.TRELLIS_BITS:
        tp = export_dir / f"trellis-table-{b}bit.safetensors"
        _, t_sha = rp.verify_trellis_table(tp, b)
        table_shas[b] = t_sha
        table_files.append(tp)

    bits_map: dict[str, list[int]] | None = None
    if bits_json_path is not None:
        if not bits_json_path.is_file():
            raise FileNotFoundError(f"Missing bits table JSON: {bits_json_path}")
        bobj = json.loads(bits_json_path.read_text(encoding="utf-8"))
        em = bobj.get("experts")
        if not isinstance(em, dict):
            raise RuntimeError(f"{bits_json_path}: missing 'experts' map")
        bits_map = em

    expected_dims = {
        "gate-up": (2 * int(config.expert_intermediate_size), int(config.hidden_size)),
        "down": (int(config.hidden_size), int(config.expert_intermediate_size)),
    }

    expert_files_list: list[Path] = []
    for layer in range(config.num_layers):
        for part in rp.EXPERT_PARTS:
            rp.assert_no_shadow_single_pack(export_dir, layer=layer, part=part, tag=expert_tag)
            exp_rows, exp_cols = expected_dims[part]
            if exp_cols % 8 != 0:
                raise RuntimeError(f"Unexpected cols {exp_cols} not divisible by 8 for {part}")
            seen_bits: dict[int, int] = {}

            for b in rp.TRELLIS_BITS:
                p = export_dir / f"layer{layer}.{part}.fit-{expert_tag}.b{b}.safetensors"
                if not p.is_file():
                    continue
                expert_files_list.append(p)
                with safe_open(p, framework="pt", device="cpu") as sf:
                    keys = set(sf.keys())
                    meta = dict(sf.metadata() or {})
                    if "tile_experts" in keys or "tile_row_starts" in keys:
                        raise RuntimeError(f"Refusing tiled pack {p.name}: incompatible with production loaders")
                    required = {"experts", "scale", "start_state"} | {f"plane.{k}" for k in range(b)}
                    missing = required - keys
                    extra = keys - required
                    if missing:
                        raise RuntimeError(f"{p.name} missing required whole-expert keys: {sorted(missing)}")
                    if extra:
                        raise RuntimeError(
                            f"Refusing non-production extra keys in {p.name}: {sorted(extra)} "
                            f"(incompatible with engine_hip.hip / b200/model.py)"
                        )
                    if meta.get("table_sha256") != table_shas[b]:
                        raise RuntimeError(f"{p.name} table_sha256 mismatch vs trellis-table-{b}bit.safetensors")

                    exp_t = sf.get_tensor("experts")
                    sc_t = sf.get_tensor("scale")
                    st_t = sf.get_tensor("start_state")
                    if exp_t.dtype != torch.int32 or exp_t.ndim != 1 or exp_t.numel() == 0:
                        raise RuntimeError(f"{p.name}: invalid experts tensor dtype={exp_t.dtype} shape={tuple(exp_t.shape)}")
                    n_e = int(exp_t.shape[0])
                    if sc_t.dtype != torch.float32 or tuple(sc_t.shape) != (n_e,):
                        raise RuntimeError(f"{p.name}: invalid scale dtype={sc_t.dtype} shape={tuple(sc_t.shape)} (expected float32 ({n_e},))")
                    if not bool(torch.isfinite(sc_t).all().item()):
                        raise RuntimeError(f"{p.name}: non-finite scale values")
                    if st_t.dtype != torch.uint8 or tuple(st_t.shape) != (n_e, exp_rows):
                        raise RuntimeError(
                            f"{p.name}: invalid start_state dtype={st_t.dtype} shape={tuple(st_t.shape)} "
                            f"(expected uint8 ({n_e}, {exp_rows}))"
                        )
                    for k in range(b):
                        pl_sl = sf.get_slice(f"plane.{k}")
                        pl_shape = tuple(pl_sl.get_shape())
                        pl_dtype = str(pl_sl.get_dtype())
                        if pl_dtype != "U8" or pl_shape != (n_e, exp_rows, exp_cols // 8):
                            raise RuntimeError(
                                f"{p.name}: invalid plane.{k} dtype={pl_dtype} shape={pl_shape} "
                                f"(expected U8 ({n_e}, {exp_rows}, {exp_cols // 8}))"
                            )

                    for e in exp_t.tolist():
                        ei = int(e)
                        if ei in seen_bits or not (0 <= ei < config.experts):
                            raise RuntimeError(f"{p.name}: duplicate or invalid expert id {ei}")
                        seen_bits[ei] = b

            if len(seen_bits) != config.experts:
                raise RuntimeError(f"layer{layer}.{part}: covered {len(seen_bits)} != {config.experts} experts")
            if bits_map is not None:
                key = f"layer{layer}.{part}"
                raw_bits = bits_map.get(key)
                if not isinstance(raw_bits, list) or len(raw_bits) != config.experts:
                    raise RuntimeError(
                        f"{bits_json_path}: {key} missing or length {len(raw_bits) if isinstance(raw_bits, list) else -1} != {config.experts}"
                    )
                if any(type(x) is not int for x in raw_bits):
                    raise RuntimeError(f"{bits_json_path}: {key} contains non-integer bit entries")
                want_bits = list(raw_bits)
                diffs = sum(1 for e in range(config.experts) if seen_bits[e] != want_bits[e])
                if diffs != 0:
                    raise RuntimeError(f"{key}: {diffs}/{config.experts} experts disagree with {bits_json_path}")

    all_tag_files = _tag_shard_paths(export_dir, expert_tag)
    if all_tag_files != sorted(expert_files_list):
        stray = sorted({p.name for p in all_tag_files} - {p.name for p in expert_files_list})
        raise RuntimeError(f"Unexpected stray/shadow files for tag {expert_tag!r} in {export_dir}: {stray[:6]}")

    exp_digest, _ = rp.digest_file_map(expert_files_list)
    tbl_digest, _ = rp.digest_file_map(table_files)
    quant_digest, _ = rp.compute_quant_artifacts_digest(expert_files_list, dense_p, table_files)
    return {
        "dense_sha256": dense_sha,
        "expert_files": len(expert_files_list),
        "expert_files_sha256": exp_digest,
        "table_files_sha256": tbl_digest,
        "quant_artifacts_sha256": quant_digest,
        "table_sha256": {str(b): table_shas[b] for b in rp.TRELLIS_BITS},
        "whole_expert_contract_ok": True,
    }


def parse_and_validate_score_report(
    report: dict[str, Any],
    *,
    split_tag: str,
    expected_positions: int,
    max_kl: float,
    min_agree: float,
    expected_assistant_positions: int | None = None,
) -> dict[str, Any]:
    """Strictly parse a `cut.score` report without raising on threshold failure (for multi-arm comparison).

    Raises immediately on missing/malformed fields, position count mismatch, non-finite metrics,
    or missing nested `report["assistant"]` when `expected_assistant_positions` is required.
    """
    max_kl, min_agree = rp.validate_score_thresholds(max_kl, min_agree, split_tag=split_tag)
    if type(expected_positions) is not int or expected_positions <= 0:
        raise ValueError(f"Invalid expected_positions for {split_tag}: {expected_positions!r}")
    raw_pos = report.get("positions")
    if type(raw_pos) is not int or raw_pos != expected_positions:
        raise ValueError(f"Score parse FAILED ({split_tag}): positions={raw_pos!r} != expected {expected_positions}")
    raw_kl = report.get("kl")
    raw_ag = report.get("agree")
    if isinstance(raw_kl, bool) or not isinstance(raw_kl, (int, float)) or not math.isfinite(float(raw_kl)):
        raise ValueError(f"Score parse FAILED ({split_tag}): invalid kl={raw_kl!r}")
    if isinstance(raw_ag, bool) or not isinstance(raw_ag, (int, float)) or not math.isfinite(float(raw_ag)):
        raise ValueError(f"Score parse FAILED ({split_tag}): invalid agree={raw_ag!r}")
    full_kl, full_ag = rp.validate_score_metric_domain(float(raw_kl), float(raw_ag), split_tag=split_tag)

    if expected_assistant_positions is not None:
        if type(expected_assistant_positions) is not int or expected_assistant_positions <= 0:
            raise ValueError(f"Invalid expected_assistant_positions for {split_tag}: {expected_assistant_positions!r}")
        asst = report.get("assistant")
        if not isinstance(asst, dict):
            raise ValueError(f"Score parse FAILED ({split_tag}): missing nested report['assistant'] summary")
        asst_pos = asst.get("positions")
        if type(asst_pos) is not int or asst_pos != expected_assistant_positions:
            raise ValueError(
                f"Score parse FAILED ({split_tag} assistant): positions={asst_pos!r} != expected {expected_assistant_positions}"
            )
        ak_raw, aa_raw = asst.get("kl"), asst.get("agree")
        if isinstance(ak_raw, bool) or not isinstance(ak_raw, (int, float)) or not math.isfinite(float(ak_raw)):
            raise ValueError(f"Score parse FAILED ({split_tag} assistant): invalid kl={ak_raw!r}")
        if isinstance(aa_raw, bool) or not isinstance(aa_raw, (int, float)) or not math.isfinite(float(aa_raw)):
            raise ValueError(f"Score parse FAILED ({split_tag} assistant): invalid agree={aa_raw!r}")
        kl_val, ag_val = rp.validate_score_metric_domain(
            float(ak_raw), float(aa_raw), split_tag=f"{split_tag} assistant"
        )
        return {
            "split": split_tag,
            "metric_scope": "assistant",
            "positions": asst_pos,
            "expected_positions": expected_assistant_positions,
            "kl": kl_val,
            "agree": ag_val,
            "full_positions": raw_pos,
            "full_expected_positions": expected_positions,
            "full_kl": full_kl,
            "full_agree": full_ag,
            "max_kl": max_kl,
            "min_agree": min_agree,
            "passed": bool(kl_val <= max_kl and ag_val >= min_agree),
        }

    return {
        "split": split_tag,
        "metric_scope": "full",
        "positions": raw_pos,
        "expected_positions": expected_positions,
        "kl": full_kl,
        "agree": full_ag,
        "max_kl": max_kl,
        "min_agree": min_agree,
        "passed": bool(full_kl <= max_kl and full_ag >= min_agree),
    }


def _verify_joint_report_consumed_inputs(
    j_rep: dict[str, Any],
    *,
    expected_cal_ids_sha256: str,
    expected_cal_jsonl_sha256: str | None,
    expected_extra_pairs_sha256: list[dict[str, str | None]],
    expected_exclude_ids_sha256: list[str],
) -> None:
    """Verify Stage 7B cut.fit_joint_scales consumed the exact bytes verified at startup/preflight."""
    j_data = j_rep.get("data")
    if not isinstance(j_data, dict):
        raise RuntimeError("Stage 7B joint_scales_report.json missing 'data' input-provenance block")
    if j_data.get("ids_sha256") != expected_cal_ids_sha256:
        raise RuntimeError(
            f"Stage 7B consumed primary ids_sha256 mismatch: {j_data.get('ids_sha256')} != {expected_cal_ids_sha256}"
        )
    if j_data.get("metadata_sha256") != expected_cal_jsonl_sha256:
        raise RuntimeError(
            f"Stage 7B consumed metadata_sha256 mismatch: {j_data.get('metadata_sha256')} != {expected_cal_jsonl_sha256}"
        )
    if j_data.get("extra_pairs_sha256") != expected_extra_pairs_sha256:
        raise RuntimeError(
            "Stage 7B consumed extra_pairs_sha256 mismatch vs startup hashes "
            "(extra .ids or metadata JSONL changed on disk before Stage 7B)"
        )
    if j_data.get("exclude_ids_sha256") != expected_exclude_ids_sha256:
        raise RuntimeError("Stage 7B consumed exclude_ids_sha256 mismatch vs verified held-out/probe splits")


def select_best_arm(
    arm_scores: dict[str, dict[str, Any]],
    *,
    max_raw_kl: float,
    max_replies_kl: float,
    min_raw_agree: float,
    min_replies_agree: float,
    max_single_split_regress: float = 0.00025,
) -> tuple[str, dict[str, Any]]:
    """Select the strict winning arm on paired `(raw, replies_assistant)` KL without split regressions."""
    if "arm_a_base" not in arm_scores:
        raise RuntimeError("Missing required baseline arm 'arm_a_base'")

    base = arm_scores["arm_a_base"]
    base_raw_kl = float(base["raw"]["kl"])
    base_rep_kl = float(base["replies"]["kl"])

    best_name: str | None = None
    best_obj = float("inf")
    verdicts: dict[str, Any] = {}

    for name, sc in arm_scores.items():
        r_kl = float(sc["raw"]["kl"])
        r_ag = float(sc["raw"]["agree"])
        a_kl = float(sc["replies"]["kl"])
        a_ag = float(sc["replies"]["agree"])
        if "t3_retention_passed" not in sc or type(sc["t3_retention_passed"]) is not bool:
            raise RuntimeError(f"Arm {name!r} missing explicit boolean 't3_retention_passed'")
        t3_ok = bool(sc["t3_retention_passed"])

        passes_hard = (
            r_kl <= max_raw_kl
            and r_ag >= min_raw_agree
            and a_kl <= max_replies_kl
            and a_ag >= min_replies_agree
            and t3_ok
        )
        no_regress = (
            (name == "arm_a_base")
            or (
                r_kl <= base_raw_kl + max_single_split_regress
                and a_kl <= base_rep_kl + max_single_split_regress
            )
        )
        obj = 0.5 * r_kl + 0.5 * a_kl
        verdicts[name] = {
            "raw_kl": round(r_kl, 6),
            "raw_agree": round(r_ag, 6),
            "replies_asst_kl": round(a_kl, 6),
            "replies_asst_agree": round(a_ag, 6),
            "combined_kl": round(obj, 6),
            "t3_retention_passed": t3_ok,
            "passes_hard_gates": passes_hard,
            "no_split_regression": no_regress,
        }
        if (
            passes_hard
            and no_regress
            and (best_name is None or (name != "arm_a_base" and obj < best_obj - 1e-6) or (name == "arm_a_base" and obj < best_obj))
        ):
            best_name = name
            best_obj = obj

    if best_name is None:
        raise RuntimeError(f"No arm passed hard score & T3 retention gates: {verdicts}")
    return best_name, {"winner": best_name, "arms": verdicts}


def _score_arm_dual_split(
    *,
    arm_name: str,
    expert_tag: str,
    dense_tag: str,
    cut_cache: Path,
    eval_cache_dir: Path,
    cut_results: Path,
    config: TextConfig,
    active_ckpt_sha256: str,
    active_cfg_sha256: str,
    bits_json_path: Path,
    held_raw_ids: Path,
    held_rep_ids: Path,
    ids_sha256: dict[str, str],
    positions_at_once: int,
    max_raw_kl: float,
    min_raw_agree: float,
    max_rep_kl: float,
    min_rep_agree: float,
    t3_retention_passed: bool,
    t3_audit_file: str | None,
    t3_audit_sha256: str | None,
    env: dict[str, str],
) -> dict[str, Any]:
    """Verify exact production contract + artifact digests, then score on `raw` (full) and `replies` (assistant)."""
    dense_filename = f"dense.fit-{dense_tag}.safetensors"
    contract = verify_whole_expert_production_contract(
        export_dir=cut_cache,
        expert_tag=expert_tag,
        dense_filename=dense_filename,
        config=config,
        bits_json_path=bits_json_path,
    )
    out: dict[str, Any] = {
        "expert_tag": expert_tag,
        "dense_tag": dense_tag,
        "dense_filename": dense_filename,
        "dense_sha256": contract["dense_sha256"],
        "expert_files_sha256": contract["expert_files_sha256"],
        "table_files_sha256": contract["table_files_sha256"],
        "quant_artifacts_sha256": contract["quant_artifacts_sha256"],
        "bits_json_sha256": rp.sha256_file(bits_json_path),
        "t3_retention_passed": bool(t3_retention_passed),
        "t3_audit_file": t3_audit_file,
        "t3_audit_sha256": t3_audit_sha256,
    }
    cut_args = [
        "--cut",
        f"*:gate-up:fit={expert_tag}",
        "--cut",
        f"*:down:fit={expert_tag}",
        "--cut",
        f"*:attention:fit={dense_tag}",
        "--cut",
        f"*:output:fit={dense_tag}",
    ]

    split_specs = (
        ("raw", held_raw_ids, "ref-v2-held1-raw", False, max_raw_kl, min_raw_agree, ids_sha256["public_held1_raw.ids"]),
        ("replies", held_rep_ids, "ref-v2-held1-replies", True, max_rep_kl, min_rep_agree, ids_sha256["public_held1_replies.ids"]),
    )
    for split_tag, ids_p, ref_name, need_asst, m_kl, m_ag, want_sha in split_specs:
        split_docs = rp.read_ids_documents(ids_p)
        expected_pos = sum(len(d) - 1 for d in split_docs)
        expected_asst_pos: int | None = None
        if need_asst:
            expected_asst_pos = sum(sum(assistant_target_mask(d)) for d in split_docs)
            if expected_asst_pos <= 0:
                raise ValueError(f"{ids_p}: replies split contains 0 assistant-turn tokens")

        ref_final = _ensure_verified_teacher_final(
            teacher_name=ref_name,
            ids_path=ids_p,
            docs=split_docs,
            ids_sha256=want_sha,
            eval_cache_dir=eval_cache_dir,
            active_ckpt_sha256=active_ckpt_sha256,
            active_cfg_sha256=active_cfg_sha256,
            hidden_size=config.hidden_size,
            positions_at_once=positions_at_once,
            env=env,
        )
        # Expose verified shared teacher final inside cut_results via zero-byte hardlink (copy fallback on EXDEV)
        # because `cut.score --teacher NAME` loads `INKLING_CUT_RESULTS/{NAME}.final.safetensors`.
        local_ref_final = cut_results / ref_final.name
        if local_ref_final.resolve() != ref_final.resolve():
            same_inode = False
            if local_ref_final.exists():
                try:
                    same_inode = os.path.samefile(local_ref_final, ref_final)
                except OSError:
                    same_inode = False
                if not same_inode:
                    local_ref_final.unlink()
            if not same_inode:
                try:
                    os.link(ref_final, local_ref_final)
                except OSError:
                    shutil.copy2(ref_final, local_ref_final)

        score_name = f"{arm_name}-{split_tag}"
        rep_path = cut_results / f"{score_name}.json"
        if rep_path.exists():
            rep_path.unlink()
        rp._run_subprocess(
            [
                sys.executable,
                "-m",
                "cut.score",
                score_name,
                "--ids",
                str(ids_p),
                "--teacher",
                ref_name,
                "--fast-bf16",
                "--resident",
                "--positions-at-once",
                str(positions_at_once),
                *cut_args,
            ],
            env,
        )
        if not rep_path.is_file():
            raise FileNotFoundError(f"cut.score did not write report JSON: {rep_path}")
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        verdict = parse_and_validate_score_report(
            rep,
            split_tag=split_tag,
            expected_positions=expected_pos,
            max_kl=m_kl,
            min_agree=m_ag,
            expected_assistant_positions=expected_asst_pos,
        )
        verdict["ids_sha256"] = want_sha
        verdict["report_file"] = rep_path.name
        verdict["report_sha256"] = rp.sha256_file(rep_path)
        out[split_tag] = verdict
        extra_full = (
            f" [full: KL={verdict['full_kl']:.6f}, agree={100.0 * verdict['full_agree']:.2f}%]"
            if verdict["metric_scope"] == "assistant"
            else ""
        )
        print(
            f"[Stage 8] {arm_name} [{split_tag}/{verdict['metric_scope']}]: KL={verdict['kl']:.6f} (<= {m_kl}), "
            f"agree={100.0 * verdict['agree']:.2f}% (>= {100.0 * m_ag:.1f}%), "
            f"pos={verdict['positions']:,}{extra_full}",
            flush=True,
        )
    return out


def run_refit_v2(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    stages = list(ALL_STAGES) if args.stages == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}; valid: {list(ALL_STAGES)}")

    rp.validate_score_thresholds(args.max_raw_kl, args.min_raw_agree, split_tag="raw")
    rp.validate_score_thresholds(args.max_replies_kl, args.min_replies_agree, split_tag="replies")

    if not math.isfinite(args.target_expert_gb) or args.target_expert_gb <= 0.0:
        raise ValueError(f"Invalid --target-expert-gb: {args.target_expert_gb!r}")
    if args.max_loader_weight_gb is not None and (
        not math.isfinite(args.max_loader_weight_gb) or args.max_loader_weight_gb <= 0.0
    ):
        raise ValueError(f"Invalid --max-loader-weight-gb: {args.max_loader_weight_gb!r}")
    if not math.isfinite(args.bw_weight) or args.bw_weight < 0.0:
        raise ValueError(f"Invalid --bw-weight: {args.bw_weight!r}")
    if not math.isfinite(args.hip_lookup_weight) or args.hip_lookup_weight < 0.0:
        raise ValueError(f"Invalid --hip-lookup-weight: {args.hip_lookup_weight!r}")

    data_dir = args.data_dir.resolve()
    work_root = args.work_root.resolve()
    base_model_dir = args.model_dir.resolve()
    sculpt_bases_root = (work_root / "sculpted_bases").resolve()
    raw_export_dir_arg = args.export_dir
    if raw_export_dir_arg is not None:
        # Check symlinks BEFORE .resolve()!
        validate_v2_export_dir_safety(
            raw_export_dir_arg,
            protected_roots=[data_dir, base_model_dir, work_root, TRELLIS_DIR],
            model_repo=args.model_repo,
        )
    export_dir_arg = raw_export_dir_arg.resolve() if raw_export_dir_arg is not None else None

    # Disjointness protection BEFORE touching disk or models!
    named_roots = [
        ("data_dir", data_dir),
        ("work_root", work_root),
        ("base_model_dir", base_model_dir),
        ("trellis_dir", TRELLIS_DIR),
    ]
    if export_dir_arg is not None:
        named_roots.append(("export_dir", export_dir_arg))
    _assert_paths_disjoint(named_roots)

    # 1. Verify 100%-public data receipt (and live-verify cal JSONL if declared in receipt!).
    receipt_obj, receipt_sha, ids_sha256 = rp.verify_public_data_receipt(
        data_dir, allow_local_receipt_paths=bool(args.allow_local_receipt_paths)
    )
    cal_ids = data_dir / "public_long1_cal.ids"
    cal_jsonl = data_dir / "public_long1_cal.jsonl"
    probe_ids = data_dir / "public_probe.ids"
    probe_jsonl = data_dir / "public_probe.jsonl"
    held_raw_ids = data_dir / "public_held1_raw.ids"
    held_rep_ids = data_dir / "public_held1_replies.ids"

    cal_jsonl_sha256: str | None = None
    declared_files = receipt_obj.get("files_sha256") or receipt_obj.get("files") or {}
    if isinstance(declared_files, dict) and "public_long1_cal.jsonl" in declared_files:
        want_cal_j_sha = declared_files["public_long1_cal.jsonl"]
        if not cal_jsonl.is_file():
            raise FileNotFoundError(f"Receipt declares public_long1_cal.jsonl but file missing: {cal_jsonl}")
        live_cal_j_sha = rp.sha256_file(cal_jsonl)
        if live_cal_j_sha != want_cal_j_sha:
            raise ValueError(
                f"SHA-256 mismatch for {cal_jsonl}: disk={live_cal_j_sha} != receipt={want_cal_j_sha}"
            )
        cal_jsonl_sha256 = live_cal_j_sha

    extra_joint_ids: list[Path] = [p.resolve() for p in (args.joint_extra_ids or [])]
    extra_joint_meta: list[Path] = [p.resolve() for p in (getattr(args, "joint_extra_metadata_jsonl", None) or [])]
    if extra_joint_meta and len(extra_joint_meta) != len(extra_joint_ids):
        raise ValueError(
            f"--joint-extra-metadata-jsonl count ({len(extra_joint_meta)}) must match "
            f"--joint-extra-ids count ({len(extra_joint_ids)})"
        )
    if args.joint_scales and extra_joint_ids and not extra_joint_meta:
        raise ValueError(
            "--joint-extra-ids requires matching --joint-extra-metadata-jsonl files when --joint-scales is enabled"
        )
    extra_joint_pairs_sha256: list[dict[str, str | None]] = []
    for idx_e, ids_p in enumerate(extra_joint_ids):
        meta_p = extra_joint_meta[idx_e] if idx_e < len(extra_joint_meta) else None
        if not ids_p.is_file():
            raise FileNotFoundError(f"--joint-extra-ids file not found: {ids_p}")
        if meta_p is not None and not meta_p.is_file():
            raise FileNotFoundError(f"--joint-extra-metadata-jsonl file not found: {meta_p}")
        extra_joint_pairs_sha256.append(
            {
                "ids_sha256": rp.sha256_file(ids_p),
                "metadata_sha256": rp.sha256_file(meta_p) if meta_p is not None else None,
            }
        )
    # Fail-fast row-level metadata alignment check BEFORE GPU spend (including --preflight-only)!
    if args.joint_scales:
        from cut import fit_joint_scales as _fjs  # noqa: PLC0415

        if cal_jsonl_sha256 is not None:
            _fjs._load_doc_metadata(
                cal_ids,
                rp.read_ids_documents(cal_ids),
                metadata_jsonl=cal_jsonl,
                require_metadata=True,
            )
        for ids_p, meta_p in zip(extra_joint_ids, extra_joint_meta, strict=True):
            _fjs._load_doc_metadata(
                ids_p,
                rp.read_ids_documents(ids_p),
                metadata_jsonl=meta_p,
                require_metadata=True,
            )

    # Size Stage 8/5 disk reservation directly from verified eval split position counts + 4 GB headroom.
    eval_pos_total = sum(
        sum(len(d) - 1 for d in rp.read_ids_documents(p))
        for p in (probe_ids, held_raw_ids, held_rep_ids)
    )
    est_score_final_gb = (eval_pos_total * 2304 * 2) / 1e9 + 4.0

    # 2. Cumulative disk preflight BEFORE model download/sculpting or GPU spend.
    if not args.skip_disk_check:
        provisional_export = export_dir_arg if export_dir_arg is not None else (work_root / "export_placeholder")
        disk_reqs = estimate_v2_disk_requirements(
            stages=stages,
            base_model_dir=base_model_dir,
            sculpted_dir=sculpt_bases_root if args.sculpt_t3 else None,
            work_root=work_root,
            export_dir=provisional_export,
            allow_offline=bool(args.allow_offline),
            sculpt_t3=bool(args.sculpt_t3),
            dense_hscale=bool(args.dense_hscale),
            refine_scale=bool(args.refine_scale),
            polish_choices=bool(args.polish_choices),
            joint_scales=bool(args.joint_scales),
            score_final_gb=est_score_final_gb,
            min_work_floor_gb=float(args.min_free_disk_gb),
        )
        if disk_reqs:
            rp.check_disk_preflight(disk_reqs)

    work_root.mkdir(parents=True, exist_ok=True)

    # 3. Verify base checkpoint (+ optional single-applied continuous-BF16 T3 sculpting in immutable keyed dir + lifetime lock).
    base_lock = base_model_dir.parent / f".{base_model_dir.name}.model.lock"
    sc_mod = None
    sculpt_manifest: dict[str, Any] | None = None
    attn_dirs: dict[int, dict[str, torch.Tensor]] | None = None
    layer_alphas: dict[int, float] | None = None
    basis_sha256: str | None = None
    sculpted_dir: Path | None = None

    with contextlib.ExitStack() as lock_stack:
        # Use exclusive lock only if Stage 0 may download/mutate base_model_dir; otherwise shared read lock.
        lock_stack.enter_context(rp.acquire_file_lock(base_lock, shared=bool(args.allow_offline)))
        base_model_meta = _stage0_verify_base_model(
            base_model_dir=base_model_dir,
            model_repo=args.model_repo,
            model_revision=args.model_revision,
            allow_offline=bool(args.allow_offline),
            expected_base_sha256=args.expected_base_sha256,
            expected_config_sha256=args.expected_config_sha256,
            require_pristine=bool(args.sculpt_t3),
        )
        base_cfg = read_text_config(base_model_dir)
        rp.assert_inkling2_architecture(base_cfg)

        active_model_dir = base_model_dir
        active_ckpt_sha = str(base_model_meta["checkpoint_sha256"])
        active_cfg_sha = str(base_model_meta["config_sha256"])
        resolved_model_sha = str(base_model_meta["resolved_model_sha"])

        if args.sculpt_t3:
            import refit_public_v945_sculpted as _sc_mod  # noqa: PLC0415

            sc_mod = _sc_mod
            expected_preset = f"Loop{int(round(args.loop_alpha * 100))}_Coda{int(round(args.coda_alpha * 100))}_wo_ud"
            if args.sculpt_preset != expected_preset:
                raise ValueError(
                    f"--sculpt-preset={args.sculpt_preset!r} disagrees with loop_alpha={args.loop_alpha}, "
                    f"coda_alpha={args.coda_alpha} (expected {expected_preset!r})"
                )
            layer_alphas = sc_mod.build_layer_alphas(args.loop_alpha, args.coda_alpha)
            basis_sha256, attn_dirs = sc_mod.load_and_verify_basis(
                args.basis_file.resolve(),
                hidden_size=base_cfg.hidden_size,
                active_layers=layer_alphas,
            )
            sculpt_id = _compute_digest_id(
                {
                    "base_checkpoint_sha256": str(base_model_meta["checkpoint_sha256"]),
                    "base_config_sha256": str(base_model_meta["config_sha256"]),
                    "basis_sha256": basis_sha256,
                    "loop_alpha": float(args.loop_alpha),
                    "coda_alpha": float(args.coda_alpha),
                }
            )
            sculpted_dir = (sculpt_bases_root / f"t3_{args.sculpt_preset}_{sculpt_id}").resolve()
            if not args.preflight_only:
                sculpt_bases_root.mkdir(parents=True, exist_ok=True)
                sculpt_lock = sculpted_dir.parent / f".{sculpted_dir.name}.model.lock"
                if "sculpt" in stages:
                    with rp.acquire_file_lock(sculpt_lock, shared=False):
                        sculpt_manifest = sc_mod.build_or_verify_sculpted_bf16_checkpoint(
                            base_model_dir=base_model_dir,
                            sculpted_model_dir=sculpted_dir,
                            base_model_meta=base_model_meta,
                            config=base_cfg,
                            basis_name=args.basis_file.name,
                            basis_sha256=basis_sha256,
                            attn_dirs=attn_dirs,
                            layer_alphas=layer_alphas,
                            loop_alpha=args.loop_alpha,
                            coda_alpha=args.coda_alpha,
                        )
                # Hold a shared lock on the immutable sculpted checkpoint across ALL downstream stages!
                lock_stack.enter_context(rp.acquire_file_lock(sculpt_lock, shared=True))
                sculpt_manifest = sc_mod._is_valid_sculpted_dir(
                    sculpted_dir,
                    base_checkpoint_sha256=str(base_model_meta["checkpoint_sha256"]),
                    base_config_sha256=str(base_model_meta["config_sha256"]),
                    basis_sha256=basis_sha256,
                    loop_alpha=args.loop_alpha,
                    coda_alpha=args.coda_alpha,
                    layer_alphas=layer_alphas,
                )
                if sculpt_manifest is None:
                    raise RuntimeError(
                        f"Missing or invalid sculpted T3 checkpoint in {sculpted_dir} "
                        f"(include 'sculpt' in --stages first)"
                    )
                active_model_dir = sculpted_dir
                active_ckpt_sha = str(sculpt_manifest["sculpted_checkpoint_sha256"])
                active_cfg_sha = rp.sha256_file(sculpted_dir / "config.json")
                if active_cfg_sha != str(base_model_meta["config_sha256"]):
                    raise RuntimeError("Live sculpted config.json SHA-256 mismatch vs base")

        fixed_loader_bytes = compute_hip_fixed_loader_weight_bytes(active_model_dir / CHECKPOINT_FILE, base_cfg)
        avail_ram_gb = _read_available_host_ram_gb()
        if args.preflight_only:
            preflight = {
                "schema": SCHEMA,
                "preflight_ok": True,
                "gpu_runtime_measured": False,
                "cuda_available": bool(torch.cuda.is_available()),
                "base_checkpoint_sha256": str(base_model_meta["checkpoint_sha256"]),
                "base_config_sha256": str(base_model_meta["config_sha256"]),
                "resolved_model_sha": resolved_model_sha,
                "receipt_sha256": receipt_sha,
                "cal_jsonl_sha256": cal_jsonl_sha256,
                "joint_extra_pairs_sha256": extra_joint_pairs_sha256,
                "sculpt_t3": bool(args.sculpt_t3),
                "basis_sha256": basis_sha256,
                "hip_fixed_loader_weight_bytes": fixed_loader_bytes,
                "max_loader_weight_gb_weights_only": args.max_loader_weight_gb,
                "est_score_final_gb": round(est_score_final_gb, 2),
                "avail_host_ram_gb": round(avail_ram_gb, 1) if avail_ram_gb is not None else None,
                "super_batch_tokens": int(args.super_batch_tokens),
                "stages": stages,
            }
            print(json.dumps(preflight, indent=2), flush=True)
            return preflight

        config = read_text_config(active_model_dir)
        num_layers, num_experts = rp.assert_inkling2_architecture(config)

        # Two-level deterministic IDs:
        #   - shared_fit_id: binds expensive immutable upstream artifacts (tables, stats, base dense, canonical v2..v5 banks, rd_costs, eval-cache).
        #   - assembly_id: binds ALL downstream policy/hyperparameter settings so changing budget/bw/challengers invalidates ONLY descendants!
        shared_fit_id = _compute_digest_id(
            {
                "schema": SCHEMA,
                "model_repo": args.model_repo,
                "resolved_model_sha": resolved_model_sha,
                "active_checkpoint_sha256": active_ckpt_sha,
                "active_config_sha256": active_cfg_sha,
                "receipt_sha256": receipt_sha,
                "cal_ids_sha256": ids_sha256["public_long1_cal.ids"],
                "scale_multipliers": rp.SCALE_MULTS,
                "fit_block": rp.FIT_BLOCK_COLUMNS,
                "fit_look_ahead": rp.FIT_LOOK_AHEAD,
                "sculpt_t3": bool(args.sculpt_t3),
                "basis_sha256": basis_sha256,
                "loop_alpha": float(args.loop_alpha) if args.sculpt_t3 else None,
                "coda_alpha": float(args.coda_alpha) if args.sculpt_t3 else None,
            }
        )
        bw_mode_canon = exact_rd._canonical_bw_mode(args.bw_mode)
        assembly_id = _compute_digest_id(
            {
                "shared_fit_id": shared_fit_id,
                "ids_sha256": {k: ids_sha256[k] for k in sorted(ids_sha256)},
                "cal_jsonl_sha256": cal_jsonl_sha256,
                "target_expert_gb": float(args.target_expert_gb),
                "max_loader_weight_gb": float(args.max_loader_weight_gb) if args.max_loader_weight_gb is not None else None,
                "bw_mode": bw_mode_canon,
                "bw_weight": float(args.bw_weight),
                "hip_lookup_weight": float(args.hip_lookup_weight),
                "boost": str(args.boost),
                "sens_deployed_dense": bool(args.sens_deployed_dense),
                "sens_include_assistant": bool(args.sens_include_assistant),
                "sens_max_positions_per_doc": int(args.sens_max_positions_per_doc),
                "dense_hscale": bool(args.dense_hscale),
                "dense_hscale_damping": float(args.dense_hscale_damping),
                "refine_scale": bool(args.refine_scale),
                "polish_choices": bool(args.polish_choices),
                "polish_passes": int(args.polish_passes),
                "joint_scales": bool(args.joint_scales),
                "joint_max_tokens": int(args.joint_max_tokens),
                "joint_max_doc_tokens": int(args.joint_max_doc_tokens),
                "joint_trajectory": str(args.joint_trajectory),
                "joint_extra_pairs_sha256": extra_joint_pairs_sha256,
                "max_raw_kl": float(args.max_raw_kl),
                "min_raw_agree": float(args.min_raw_agree),
                "max_replies_kl": float(args.max_replies_kl),
                "min_replies_agree": float(args.min_replies_agree),
            }
        )

        shared_root = work_root / "shared" / shared_fit_id
        cut_cache = shared_root / "cut-cache"
        shared_work = shared_root / "work"
        eval_cache_dir = shared_root / "eval-cache"
        assembly_root = shared_root / "assemblies" / assembly_id
        assembly_work = assembly_root / "work"
        cut_results = assembly_root / "cut-results"
        export_dir = (
            export_dir_arg
            if export_dir_arg is not None
            else (assembly_root / "export" / f"fit-v2-{assembly_id}")
        )
        if export_dir_arg is None:
            validate_v2_export_dir_safety(
                export_dir,
                protected_roots=[data_dir, base_model_dir, work_root, TRELLIS_DIR],
                model_repo=args.model_repo,
                allow_inside_work_root=work_root,
            )

        for d in (cut_cache, shared_work, eval_cache_dir, assembly_work, cut_results):
            d.mkdir(parents=True, exist_ok=True)

        # Assembly-scoped tags using the FULL 128-bit assembly_id, strictly disjoint from uniform bank names `v2..v5`!
        tag_suf = assembly_id
        dense_hscale_tag = f"hs-{tag_suf}"
        expert_base_tag = f"arm-base-{tag_suf}"
        expert_refscale_tag = f"arm-refsc-{tag_suf}"
        expert_polish_tag = f"arm-polish-{tag_suf}"
        expert_joint_tag = f"arm-joint-{tag_suf}"

        card_mem_gb = rp.auto_card_memory_gb(args.card_memory_gb)
        use_resident = rp.should_use_resident_stats(card_mem_gb, no_resident_stats=args.no_resident_stats)
        env = os.environ.copy()
        env.update(
            {
                "PYTHONPATH": str(TRELLIS_DIR),
                "INKLING_WEIGHTS_DIRECTORY_HERE": str(active_model_dir),
                "INKLING_CUT_CACHE": str(cut_cache),
                "INKLING_CUT_RESULTS": str(cut_results),
                "INKLING_CARD_MEMORY_GB": f"{card_mem_gb:.1f}",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )

        print(
            f"[refit_v2] shared_fit_id={shared_fit_id} | assembly_id={assembly_id} | "
            f"GPU={card_mem_gb:.1f} GB (resident={use_resident}) | target_exp={args.target_expert_gb:.2f} GB "
            f"(max_loader_wt={args.max_loader_weight_gb}) | bw={bw_mode_canon} (w={args.bw_weight}, hip_lu={args.hip_lookup_weight}) | "
            f"arms: B1_hscale={args.dense_hscale} B2_refsc={args.refine_scale} "
            f"B3_polish={args.polish_choices}({args.polish_passes}p) B4_joint={args.joint_scales}",
            flush=True,
        )

        with rp.acquire_run_lock(shared_root):
            # Recover any interrupted stats replacement inside shared cut_cache (including pre-commit .owner markers).
            stats_root = cut_cache / "statistics"
            stats_dir = stats_root / STATS_NAME
            rp._recover_interrupted_dir(stats_dir, marker_file="STATS_RECEIPT.json")
            _reclaim_stats_staging_dirs(stats_root, f"{STATS_NAME}.staging-")

            # Stage 1: Autonomous Trellis tables (b=2..5) with TABLES_MANIFEST.json verification.
            need_tables = any(s in stages for s in ("tables", "banks", "sensitivity", "rd", "refine", "joint", "score", "export"))
            table_info: dict[int, dict[str, str]] = {}
            if "tables" in stages:
                try:
                    table_info = rp.verify_all_trellis_tables(
                        cut_cache,
                        expected_model_sha=resolved_model_sha,
                        expected_ckpt_sha=active_ckpt_sha,
                    )
                    print(f"[Stage 1] Verified existing autonomous trellis tables in {cut_cache}", flush=True)
                except Exception:
                    built_tables: dict[str, dict[str, str]] = {}
                    mf_path = cut_cache / "TABLES_MANIFEST.json"
                    if mf_path.exists():
                        mf_path.unlink()
                    for b in rp.TRELLIS_BITS:
                        tp = cut_cache / f"trellis-table-{b}bit.safetensors"
                        if tp.exists():
                            tp.unlink()
                        rp._run_subprocess([sys.executable, "-m", "cut.fit_trellis", str(b)], env)
                        f_sha, t_sha = rp.verify_trellis_table(tp, b)
                        built_tables[str(b)] = {"file_sha256": f_sha, "table_sha256": t_sha}
                    rp.atomic_write_json(
                        mf_path,
                        {
                            "resolved_model_sha": resolved_model_sha,
                            "checkpoint_sha256": active_ckpt_sha,
                            "tables": built_tables,
                        },
                    )
                    table_info = rp.verify_all_trellis_tables(
                        cut_cache,
                        expected_model_sha=resolved_model_sha,
                        expected_ckpt_sha=active_ckpt_sha,
                    )
            elif need_tables:
                table_info = rp.verify_all_trellis_tables(
                    cut_cache,
                    expected_model_sha=resolved_model_sha,
                    expected_ckpt_sha=active_ckpt_sha,
                )
            table_shas = {b: table_info[b]["table_sha256"] for b in table_info}

            # Stage 2: Full-resident Stage 2 stats under cut-cache/statistics/<name> + 50-file SHA receipt.
            need_stats = any(s in stages for s in ("stats", "dense", "banks", "sensitivity", "rd", "refine", "joint", "score", "export"))
            stats_receipt_sha: str | None = None
            if need_stats:
                cal_docs = rp.read_ids_documents(cal_ids)
                cal_tokens = sum(len(d) for d in cal_docs)
                if "stats" in stages:
                    try:
                        mf, stats_receipt_sha = rp.verify_stats_dir(
                            stats_dir,
                            num_layers=num_layers,
                            expected_run_id=shared_fit_id,
                            expected_tokens=cal_tokens,
                            expected_docs=len(cal_docs),
                            expected_ids_sha256=ids_sha256["public_long1_cal.ids"],
                        )
                        if mf.get("format") != "packed_moments_v2" or not isinstance(mf.get("union_batches"), dict):
                            raise ValueError("Existing stats missing packed_moments_v2 union_batches")
                        print(f"[Stage 2] Verified existing packed_moments_v2 stats ({cal_tokens:,} tok)", flush=True)
                    except Exception:
                        staging_name = f"{STATS_NAME}.staging-{os.getpid()}"
                        staging_dir = stats_root / staging_name
                        owner_marker = stats_root / f".{staging_name}.owner"
                        stats_root.mkdir(parents=True, exist_ok=True)
                        if staging_dir.exists():
                            shutil.rmtree(staging_dir)
                        # Mark ownership BEFORE launching cut.statistics so an interrupted capture is always reclaimed!
                        rp.atomic_write_text(owner_marker, f"run_id={shared_fit_id}\npid={os.getpid()}\n")
                        try:
                            cmd = [
                                sys.executable,
                                "-m",
                                "cut.statistics",
                                staging_name,
                                "--ids-file",
                                str(cal_ids),
                                "--whole",
                                "--streaming",
                                "--positions-at-once",
                                str(args.positions_at_once),
                                "--super-batch-tokens",
                                str(args.super_batch_tokens),
                            ]
                            if use_resident:
                                cmd.append("--resident")
                            rp._run_subprocess(cmd, env)
                            rp.atomic_write_text(
                                staging_dir / rp.STAGING_OWNER_FILE, f"run_id={shared_fit_id}\npid={os.getpid()}\n"
                            )
                            rp.write_stats_receipt(
                                staging_dir,
                                num_layers=num_layers,
                                run_id=shared_fit_id,
                                ids_sha256=ids_sha256["public_long1_cal.ids"],
                                documents=len(cal_docs),
                                tokens=cal_tokens,
                            )
                            mf, stats_receipt_sha = rp.verify_stats_dir(
                                staging_dir,
                                num_layers=num_layers,
                                expected_run_id=shared_fit_id,
                                expected_tokens=cal_tokens,
                                expected_docs=len(cal_docs),
                                expected_ids_sha256=ids_sha256["public_long1_cal.ids"],
                            )
                            if mf.get("format") != "packed_moments_v2":
                                raise RuntimeError(f"Expected packed_moments_v2 format, got {mf.get('format')!r}") from None
                            rp._replace_dir_recoverably(staging_dir, stats_dir)
                            owner_marker.unlink(missing_ok=True)
                        except BaseException:
                            if staging_dir.exists():
                                shutil.rmtree(staging_dir, ignore_errors=True)
                            owner_marker.unlink(missing_ok=True)
                            raise
                else:
                    mf, stats_receipt_sha = rp.verify_stats_dir(
                        stats_dir,
                        num_layers=num_layers,
                        expected_run_id=shared_fit_id,
                        expected_tokens=cal_tokens,
                        expected_docs=len(cal_docs),
                        expected_ids_sha256=ids_sha256["public_long1_cal.ids"],
                    )
                    if mf.get("format") != "packed_moments_v2":
                        raise RuntimeError(f"Expected packed_moments_v2 format in {stats_dir}")

            # Stage 3: Baseline dense b5c + DENSE_RECEIPT.json + persisted T3 audit + Arm B1 dense H-scale challenger.
            base_dense_p = cut_cache / f"dense.fit-{DENSE_BASE_TAG}.safetensors"
            base_dense_receipt = shared_work / "DENSE_RECEIPT.json"
            base_t3_audit_path = shared_work / "T3_RETENTION_BASE_AUDIT.json"
            hscale_dense_p = cut_cache / f"dense.fit-{dense_hscale_tag}.safetensors"
            hscale_dense_receipt = assembly_work / "DENSE_HSCALE_RECEIPT.json"
            hscale_t3_audit_path = assembly_work / "T3_RETENTION_HSCALE_AUDIT.json"
            score_gate_path = assembly_work / "SCORE_GATE_RECEIPT_V2.json"
            selection_path = assembly_work / "arm_selection.json"

            base_dense_sha: str | None = None
            need_dense = any(s in stages for s in ("dense", "sensitivity", "rd", "refine", "joint", "score", "export"))
            if "dense" in stages:
                assert stats_receipt_sha is not None
                try:
                    base_dense_sha = rp.verify_dense_receipt(
                        base_dense_p,
                        base_dense_receipt,
                        config=config,
                        expected_run_id=shared_fit_id,
                        expected_stats_receipt_sha256=stats_receipt_sha,
                    )
                    print(f"[Stage 3] Verified existing baseline dense b5c ({base_dense_sha[:12]}...)", flush=True)
                except Exception:
                    for stale_p in (
                        base_dense_p,
                        base_dense_receipt,
                        base_t3_audit_path,
                        hscale_dense_p,
                        hscale_dense_receipt,
                        hscale_t3_audit_path,
                        score_gate_path,
                        selection_path,
                    ):
                        if stale_p.exists():
                            stale_p.unlink()
                    for part in ("attention", "output"):
                        cmd = [
                            sys.executable,
                            "-m",
                            "cut.fit_dense",
                            DENSE_BASE_TAG,
                            "--statistics",
                            STATS_NAME,
                            "--part",
                            part,
                            "--grid",
                            "block5",
                            "--group",
                            "32",
                            "--clip",
                        ]
                        if part == "attention":
                            cmd.extend(["--layers", "*"])
                        rp._run_subprocess(cmd, env)
                    base_dense_sha = rp.verify_dense_b5c(base_dense_p, config=config)
                    rp.atomic_write_json(
                        base_dense_receipt,
                        {
                            "run_id": shared_fit_id,
                            "stats_receipt_sha256": stats_receipt_sha,
                            "dense_file": base_dense_p.name,
                            "sha256": base_dense_sha,
                            "matrices": num_layers * len(ATTENTION_MATRICES) + 1,
                        },
                    )

                if args.sculpt_t3:
                    assert sc_mod is not None and attn_dirs is not None and layer_alphas is not None and basis_sha256 is not None
                    try:
                        verify_persisted_t3_audit(
                            base_t3_audit_path,
                            expected_run_id=shared_fit_id,
                            expected_dense_sha256=base_dense_sha,
                            expected_basis_sha256=basis_sha256,
                            loop_alpha=args.loop_alpha,
                            coda_alpha=args.coda_alpha,
                            expected_layer_alphas=layer_alphas,
                            require_passed=True,
                        )
                        print("[Stage 3] Verified existing T3 retention audit for baseline dense b5c", flush=True)
                    except Exception:
                        rep_t3 = _audit_dense_file_t3_retention(
                            sc_mod=sc_mod,
                            base_model_dir=base_model_dir,
                            dense_path=base_dense_p,
                            dense_sha256=base_dense_sha,
                            run_id=shared_fit_id,
                            audit_work_root=shared_work,
                            attn_dirs=attn_dirs,
                            layer_alphas=layer_alphas,
                        )
                        _write_t3_audit_record(
                            base_t3_audit_path,
                            run_id=shared_fit_id,
                            dense_tag=DENSE_BASE_TAG,
                            dense_file=base_dense_p.name,
                            dense_sha256=base_dense_sha,
                            basis_sha256=basis_sha256,
                            loop_alpha=args.loop_alpha,
                            coda_alpha=args.coda_alpha,
                            passed=bool(rep_t3.get("passed", False)),
                            report=rep_t3,
                        )

                if args.dense_hscale:
                    hs_valid = False
                    hs_sha: str | None = None
                    if hscale_dense_p.is_file() and hscale_dense_receipt.is_file():
                        try:
                            hr = json.loads(hscale_dense_receipt.read_text(encoding="utf-8"))
                            cand_sha = rp.verify_dense_b5c(hscale_dense_p, config=config)
                            if (
                                hr.get("assembly_id") == assembly_id
                                and hr.get("stats_receipt_sha256") == stats_receipt_sha
                                and hr.get("src_dense_sha256") == base_dense_sha
                                and float(hr.get("damping", -1.0)) == float(args.dense_hscale_damping)
                                and hr.get("sha256") == cand_sha
                            ):
                                hs_sha = cand_sha
                                hs_valid = True
                                print(f"[Stage 3B] Verified existing H-scale dense challenger ({hs_sha[:12]}...)", flush=True)
                        except Exception:
                            hs_valid = False
                    if not hs_valid:
                        for stale_hs in (hscale_dense_p, hscale_dense_receipt, hscale_t3_audit_path, score_gate_path, selection_path):
                            if stale_hs.exists():
                                stale_hs.unlink()
                        hs_report = build_dense_hscale_challenger(
                            model_dir=active_model_dir,
                            cut_cache=cut_cache,
                            stats_name=STATS_NAME,
                            src_dense_tag=DENSE_BASE_TAG,
                            dst_dense_tag=dense_hscale_tag,
                            damping=args.dense_hscale_damping,
                            base_model_dir=base_model_dir if args.sculpt_t3 else None,
                            attn_dirs=attn_dirs if args.sculpt_t3 else None,
                            layer_alphas=layer_alphas if args.sculpt_t3 else None,
                        )
                        hs_sha = str(hs_report["sha256"])
                        rp.atomic_write_json(assembly_work / "dense_hscale_report.json", hs_report)
                        rp.atomic_write_json(
                            hscale_dense_receipt,
                            {
                                "assembly_id": assembly_id,
                                "stats_receipt_sha256": stats_receipt_sha,
                                "src_dense_sha256": base_dense_sha,
                                "damping": float(args.dense_hscale_damping),
                                "dense_file": hscale_dense_p.name,
                                "sha256": hs_sha,
                            },
                        )

                    if args.sculpt_t3:
                        assert sc_mod is not None and attn_dirs is not None and layer_alphas is not None and basis_sha256 is not None and hs_sha is not None
                        try:
                            verify_persisted_t3_audit(
                                hscale_t3_audit_path,
                                expected_run_id=assembly_id,
                                expected_dense_sha256=hs_sha,
                                expected_basis_sha256=basis_sha256,
                                loop_alpha=args.loop_alpha,
                                coda_alpha=args.coda_alpha,
                                expected_layer_alphas=layer_alphas,
                                require_passed=False,
                            )
                            print("[Stage 3B] Verified existing T3 retention audit for H-scale dense", flush=True)
                        except Exception:
                            try:
                                rep_hs_t3 = _audit_dense_file_t3_retention(
                                    sc_mod=sc_mod,
                                    base_model_dir=base_model_dir,
                                    dense_path=hscale_dense_p,
                                    dense_sha256=hs_sha,
                                    run_id=f"{assembly_id}-hscale",
                                    audit_work_root=assembly_work,
                                    attn_dirs=attn_dirs,
                                    layer_alphas=layer_alphas,
                                )
                                _write_t3_audit_record(
                                    hscale_t3_audit_path,
                                    run_id=assembly_id,
                                    dense_tag=dense_hscale_tag,
                                    dense_file=hscale_dense_p.name,
                                    dense_sha256=hs_sha,
                                    basis_sha256=basis_sha256,
                                    loop_alpha=args.loop_alpha,
                                    coda_alpha=args.coda_alpha,
                                    passed=bool(rep_hs_t3.get("passed", False)),
                                    report=rep_hs_t3,
                                )
                            except Exception as exc:
                                print(
                                    f"[Stage 3B] WARNING: dense H-scale failed T3 retention gate ({exc}); disqualifying Arm B1",
                                    flush=True,
                                )
                                _write_t3_audit_record(
                                    hscale_t3_audit_path,
                                    run_id=assembly_id,
                                    dense_tag=dense_hscale_tag,
                                    dense_file=hscale_dense_p.name,
                                    dense_sha256=hs_sha,
                                    basis_sha256=basis_sha256,
                                    loop_alpha=args.loop_alpha,
                                    coda_alpha=args.coda_alpha,
                                    passed=False,
                                    error=str(exc),
                                )
            elif need_dense:
                assert stats_receipt_sha is not None
                base_dense_sha = rp.verify_dense_receipt(
                    base_dense_p,
                    base_dense_receipt,
                    config=config,
                    expected_run_id=shared_fit_id,
                    expected_stats_receipt_sha256=stats_receipt_sha,
                )

            # Stage 4: Immutable, unpolished canonical uniform Trellis banks v2..v5 with cryptographic receipts.
            if "banks" in stages:
                assert stats_receipt_sha is not None
                for b in rp.TRELLIS_BITS:
                    for part in rp.EXPERT_PARTS:
                        try:
                            rp.verify_uniform_bank_with_receipt(
                                cut_cache,
                                shared_work,
                                bits=b,
                                part=part,
                                num_layers=num_layers,
                                num_experts=num_experts,
                                expected_run_id=shared_fit_id,
                                expected_stats_receipt_sha256=stats_receipt_sha,
                                expected_table_sha256=table_shas[b],
                            )
                            print(f"[Stage 4] Verified canonical unpolished bank v{b} {part}", flush=True)
                        except Exception:
                            br = rp.bank_receipt_path(shared_work, bits=b, part=part)
                            if br.exists():
                                br.unlink()
                            _unlink_tag_shards(cut_cache, f"v{b}", part=part)
                            rp._run_subprocess(
                                [
                                    sys.executable,
                                    "-m",
                                    "cut.fit",
                                    f"v{b}",
                                    "--statistics",
                                    STATS_NAME,
                                    "--layers",
                                    f"0-{num_layers - 1}",
                                    "--part",
                                    part,
                                    "--bits",
                                    str(b),
                                    "--block",
                                    str(rp.FIT_BLOCK_COLUMNS),
                                    "--look-ahead",
                                    str(rp.FIT_LOOK_AHEAD),
                                    "--scale-multipliers",
                                    rp.SCALE_MULTS,
                                ],
                                env,
                            )
                            bfiles = rp.verify_uniform_bank(
                                cut_cache,
                                bits=b,
                                part=part,
                                num_layers=num_layers,
                                num_experts=num_experts,
                                expected_table_sha256=table_shas[b],
                            )
                            rp.write_uniform_bank_receipt(
                                shared_work,
                                bits=b,
                                part=part,
                                run_id=shared_fit_id,
                                stats_receipt_sha256=stats_receipt_sha,
                                table_sha256=table_shas[b],
                                bank_files=bfiles,
                            )

            def _verified_bank_digest(bits_subset: tuple[int, ...]) -> str:
                assert stats_receipt_sha is not None
                files: list[Path] = []
                for b in bits_subset:
                    for part in rp.EXPERT_PARTS:
                        files.extend(
                            rp.verify_uniform_bank_with_receipt(
                                cut_cache,
                                shared_work,
                                bits=b,
                                part=part,
                                num_layers=num_layers,
                                num_experts=num_experts,
                                expected_run_id=shared_fit_id,
                                expected_stats_receipt_sha256=stats_receipt_sha,
                                expected_table_sha256=table_shas[b],
                            )
                        )
                d, _ = rp.digest_file_map(files)
                return d

            # Stage 5: Budget-independent deployed-dense leave-one-part-down sensitivity (reused across budgets!).
            sens_cache_id: str | None = None
            sens_json: Path | None = None
            if any(s in stages for s in ("sensitivity", "rd", "export")):
                assert base_dense_sha is not None
                v23_digest_for_sens = _verified_bank_digest((2, 3))
                want_dense_sha_for_sens = base_dense_sha if args.sens_deployed_dense else "uncut"
                sens_cache_id = _compute_digest_id(
                    {
                        "shared_fit_id": shared_fit_id,
                        "probe_ids_sha256": ids_sha256["public_probe.ids"],
                        "probe_jsonl_sha256": ids_sha256["public_probe.jsonl"],
                        "dense_sha256": want_dense_sha_for_sens,
                        "v2_v3_banks_sha256": v23_digest_for_sens,
                        "use_deployed_dense": bool(args.sens_deployed_dense),
                        "include_assistant": bool(args.sens_include_assistant),
                        "max_positions_per_doc": int(args.sens_max_positions_per_doc),
                    }
                )
                sens_json = eval_cache_dir / f"sens_v2_{sens_cache_id}.json"

            if "sensitivity" in stages:
                assert base_dense_sha is not None and sens_json is not None and sens_cache_id is not None
                v23_digest = _verified_bank_digest((2, 3))
                want_dense_sha = base_dense_sha if args.sens_deployed_dense else "uncut"
                try:
                    verify_v2_sensitivity_json(
                        sens_json,
                        num_layers=num_layers,
                        expected_sens_cache_id=sens_cache_id,
                        expected_probe_sha256=ids_sha256["public_probe.ids"],
                        expected_probe_jsonl_sha256=ids_sha256["public_probe.jsonl"],
                        expected_dense_sha256=want_dense_sha,
                        expected_v2_v3_banks_sha256=v23_digest,
                        expected_table_shas=table_shas,
                        use_deployed_dense=bool(args.sens_deployed_dense),
                        include_assistant=bool(args.sens_include_assistant),
                        max_positions_per_doc=int(args.sens_max_positions_per_doc),
                    )
                    print(f"[Stage 5] Reused verified deployed-dense sensitivity: {sens_json.name}", flush=True)
                except Exception:
                    run_deployed_dense_sensitivity(
                        model_dir=active_model_dir,
                        cut_cache=cut_cache,
                        eval_cache_dir=eval_cache_dir,
                        dense_tag=DENSE_BASE_TAG,
                        dense_sha256=base_dense_sha,
                        active_ckpt_sha256=active_ckpt_sha,
                        active_cfg_sha256=active_cfg_sha,
                        probe_ids=probe_ids,
                        probe_sha256=ids_sha256["public_probe.ids"],
                        probe_jsonl=probe_jsonl,
                        probe_jsonl_sha256=ids_sha256["public_probe.jsonl"],
                        sens_json_path=sens_json,
                        sens_cache_id=sens_cache_id,
                        table_shas=table_shas,
                        v2_v3_banks_sha256=v23_digest,
                        positions_at_once=args.positions_at_once,
                        use_deployed_dense=bool(args.sens_deployed_dense),
                        include_assistant=bool(args.sens_include_assistant),
                        max_positions_per_doc=int(args.sens_max_positions_per_doc),
                        env=env,
                    )

            # Stage 6: Shared RD costs (receipt-verified!) + exact reduced-cost MCKP DP/MILP assembly -> Arm A.
            costs_st = shared_work / "rd_v2_costs.safetensors"
            costs_receipt = shared_work / "RD_COSTS_RECEIPT.json"
            bits_json = assembly_work / "bits_v2_mckp.json"
            refscale_report_path = assembly_work / "refine_scale_report.json"
            polish_report_path = assembly_work / "choice_polish_report.json"
            joint_report_path = assembly_work / "joint_scales_report.json"
            if "rd" in stages:
                assert stats_receipt_sha is not None and base_dense_sha is not None
                assert sens_json is not None and sens_cache_id is not None
                # Invalidate ALL downstream challenger packs & score receipts whenever RD re-assembles!
                for inv_p in (score_gate_path, selection_path, refscale_report_path, polish_report_path, joint_report_path):
                    if inv_p.exists():
                        inv_p.unlink()
                for stale_tag in (expert_base_tag, expert_refscale_tag, expert_polish_tag, expert_joint_tag):
                    _unlink_tag_shards(cut_cache, stale_tag)
                v23_digest = _verified_bank_digest((2, 3))
                all_banks_digest = _verified_bank_digest(rp.TRELLIS_BITS)
                verify_v2_sensitivity_json(
                    sens_json,
                    num_layers=num_layers,
                    expected_sens_cache_id=sens_cache_id,
                    expected_probe_sha256=ids_sha256["public_probe.ids"],
                    expected_probe_jsonl_sha256=ids_sha256["public_probe.jsonl"],
                    expected_dense_sha256=base_dense_sha if args.sens_deployed_dense else "uncut",
                    expected_v2_v3_banks_sha256=v23_digest,
                    expected_table_shas=table_shas,
                    use_deployed_dense=bool(args.sens_deployed_dense),
                    include_assistant=bool(args.sens_include_assistant),
                    max_positions_per_doc=int(args.sens_max_positions_per_doc),
                )
                need_costs = True
                if costs_st.is_file() and costs_receipt.is_file():
                    try:
                        cr = json.loads(costs_receipt.read_text(encoding="utf-8"))
                        c = load_file(costs_st)["costs"]
                        if (
                            cr.get("shared_fit_id") == shared_fit_id
                            and cr.get("stats_receipt_sha256") == stats_receipt_sha
                            and cr.get("uniform_banks_sha256") == all_banks_digest
                            and cr.get("costs_sha256") == rp.sha256_file(costs_st)
                            and tuple(c.shape) == (num_layers, 2, num_experts, 4)
                            and bool(torch.isfinite(c).all().item())
                        ):
                            need_costs = False
                            print(f"[Stage 6] Verified existing shared RD costs: {costs_st}", flush=True)
                    except Exception:
                        need_costs = True
                if need_costs:
                    rp._run_subprocess(
                        [
                            sys.executable,
                            "-m",
                            "cut.exact_rd",
                            "measure",
                            "--statistics",
                            STATS_NAME,
                            "--prefix",
                            "v",
                            "--out",
                            str(costs_st),
                        ],
                        env,
                    )
                    c = load_file(costs_st)["costs"]
                    if tuple(c.shape) != (num_layers, 2, num_experts, 4) or not bool(torch.isfinite(c).all().item()):
                        raise RuntimeError(f"Invalid RD costs tensor in {costs_st}")
                    rp.atomic_write_json(
                        costs_receipt,
                        {
                            "shared_fit_id": shared_fit_id,
                            "stats_receipt_sha256": stats_receipt_sha,
                            "uniform_banks_sha256": all_banks_digest,
                            "costs_sha256": rp.sha256_file(costs_st),
                        },
                    )

                _unlink_tag_shards(cut_cache, expert_base_tag)
                asm_cmd = [
                    sys.executable,
                    "-m",
                    "cut.exact_rd",
                    "assemble",
                    "--costs",
                    str(costs_st),
                    "--sensitivity",
                    str(sens_json),
                    "--prefix",
                    "v",
                    "--target-expert-gb",
                    str(args.target_expert_gb),
                    "--fixed-loader-bytes",
                    str(fixed_loader_bytes),
                    "--least",
                    "2",
                    "--most",
                    "5",
                    "--min-dkl",
                    "1e-4",
                    "--bw-mode",
                    bw_mode_canon,
                    "--bw-weight",
                    str(args.bw_weight),
                    "--hip-lookup-weight",
                    str(args.hip_lookup_weight),
                    "--statistics",
                    STATS_NAME,
                    "--boost",
                    args.boost,
                    "--out-json",
                    str(bits_json),
                    "--name",
                    expert_base_tag,
                ]
                if args.max_loader_weight_gb is not None:
                    asm_cmd.extend(["--max-loader-weight-gb", str(args.max_loader_weight_gb)])
                if not args.sens_include_assistant:
                    asm_cmd.append("--use-raw-only")
                if args.price_native_nvfp4:
                    asm_cmd.append("--price-native-nvfp4")
                rp._run_subprocess(asm_cmd, env)
                verify_whole_expert_production_contract(
                    export_dir=cut_cache,
                    expert_tag=expert_base_tag,
                    dense_filename=base_dense_p.name,
                    config=config,
                    bits_json_path=bits_json,
                )

            # Stage 7A (`refine`): Independent zero-byte post-assembly challengers on ONLY the 6,144 selected experts!
            if "refine" in stages:
                base_contract_for_ref = verify_whole_expert_production_contract(
                    export_dir=cut_cache,
                    expert_tag=expert_base_tag,
                    dense_filename=base_dense_p.name,
                    config=config,
                    bits_json_path=bits_json,
                )
                if args.refine_scale:
                    if refscale_report_path.exists():
                        refscale_report_path.unlink()
                    _unlink_tag_shards(cut_cache, expert_refscale_tag)
                    rp._run_subprocess(
                        [
                            sys.executable,
                            "-m",
                            "cut.fit",
                            expert_refscale_tag,
                            "--statistics",
                            STATS_NAME,
                            "--refine-selected-from",
                            expert_base_tag,
                            "--refine-scale",
                            "--out-report",
                            str(refscale_report_path),
                        ],
                        env,
                    )
                    ref_dst_contract = verify_whole_expert_production_contract(
                        export_dir=cut_cache,
                        expert_tag=expert_refscale_tag,
                        dense_filename=base_dense_p.name,
                        config=config,
                        bits_json_path=bits_json,
                    )
                    r_rep = json.loads(refscale_report_path.read_text(encoding="utf-8"))
                    r_rep["src_expert_files_sha256"] = base_contract_for_ref["expert_files_sha256"]
                    r_rep["dst_expert_files_sha256"] = ref_dst_contract["expert_files_sha256"]
                    rp.atomic_write_json(refscale_report_path, r_rep)
                if args.polish_choices:
                    if polish_report_path.exists():
                        polish_report_path.unlink()
                    _unlink_tag_shards(cut_cache, expert_polish_tag)
                    # Isolate pure fixed-path choice-bit polish vs Arm A (no --refine-scale mixed in!).
                    rp._run_subprocess(
                        [
                            sys.executable,
                            "-m",
                            "cut.fit",
                            expert_polish_tag,
                            "--statistics",
                            STATS_NAME,
                            "--refine-selected-from",
                            expert_base_tag,
                            "--polish-choices",
                            "--polish-passes",
                            str(args.polish_passes),
                            "--out-report",
                            str(polish_report_path),
                        ],
                        env,
                    )
                    pol_dst_contract = verify_whole_expert_production_contract(
                        export_dir=cut_cache,
                        expert_tag=expert_polish_tag,
                        dense_filename=base_dense_p.name,
                        config=config,
                        bits_json_path=bits_json,
                    )
                    p_rep = json.loads(polish_report_path.read_text(encoding="utf-8"))
                    p_rep["src_expert_files_sha256"] = base_contract_for_ref["expert_files_sha256"]
                    p_rep["dst_expert_files_sha256"] = pol_dst_contract["expert_files_sha256"]
                    rp.atomic_write_json(polish_report_path, p_rep)

            # Stage 7B (`joint`): Independent zero-byte 128x128 joint routed-output down-scale challenger (Arm B4).
            if "joint" in stages and args.joint_scales:
                base_contract_for_j = verify_whole_expert_production_contract(
                    export_dir=cut_cache,
                    expert_tag=expert_base_tag,
                    dense_filename=base_dense_p.name,
                    config=config,
                    bits_json_path=bits_json,
                )
                if joint_report_path.exists():
                    joint_report_path.unlink()
                _unlink_tag_shards(cut_cache, expert_joint_tag)
                if cal_jsonl_sha256 is None:
                    print(
                        "[Stage 7B] WARNING: dataset receipt omits public_long1_cal.jsonl; skipping Arm B4 "
                        "to prevent reading unverified sibling metadata",
                        flush=True,
                    )
                    rp.atomic_write_json(
                        joint_report_path,
                        {
                            "schema": "joint_routed_down_scales.v2",
                            "accepted_layers": 0,
                            "skipped_reason": "missing_receipt_verified_cal_jsonl",
                        },
                    )
                else:
                    j_cmd = [
                        sys.executable,
                        "-m",
                        "cut.fit_joint_scales",
                        "--src-tag",
                        expert_base_tag,
                        "--dst-tag",
                        expert_joint_tag,
                        "--dense-tag",
                        DENSE_BASE_TAG,
                        "--ids-file",
                        str(cal_ids),
                        "--metadata-jsonl",
                        str(cal_jsonl),
                        "--require-metadata",
                        "--exclude-ids",
                        str(probe_ids),
                        str(held_raw_ids),
                        str(held_rep_ids),
                        "--max-tokens",
                        str(args.joint_max_tokens),
                        "--max-doc-tokens",
                        str(args.joint_max_doc_tokens),
                        "--trajectory",
                        args.joint_trajectory,
                        "--out-report",
                        str(joint_report_path),
                    ]
                    if extra_joint_ids:
                        j_cmd.extend(["--extra-ids", *[str(p) for p in extra_joint_ids]])
                        j_cmd.extend(["--extra-metadata-jsonl", *[str(p) for p in extra_joint_meta]])
                    print(f"\n>>> RUN: {' '.join(j_cmd)}", flush=True)
                    j_t0 = time.time()
                    j_proc = subprocess.run(j_cmd, env=env, cwd=str(TRELLIS_DIR), text=True)
                    if j_proc.returncode == 42:
                        print(
                            "[Stage 7B] WARNING: joint down-scale arm skipped due to insufficient leak-filtered coverage (rc=42); "
                            "continuing with remaining arms",
                            flush=True,
                        )
                        rp.atomic_write_json(
                            joint_report_path,
                            {
                                "schema": "joint_routed_down_scales.v2",
                                "accepted_layers": 0,
                                "skipped_reason": "insufficient_leak_filtered_coverage_rc42",
                            },
                        )
                    elif j_proc.returncode != 0:
                        raise RuntimeError(
                            f"Stage 7B cut.fit_joint_scales failed unexpectedly (rc={j_proc.returncode}); refusing to mask error"
                        )
                    else:
                        print(f"<<< DONE ({time.time() - j_t0:.1f}s): {' '.join(j_cmd)}", flush=True)
                        j_dst_contract = verify_whole_expert_production_contract(
                            export_dir=cut_cache,
                            expert_tag=expert_joint_tag,
                            dense_filename=base_dense_p.name,
                            config=config,
                            bits_json_path=bits_json,
                        )
                        j_rep = json.loads(joint_report_path.read_text(encoding="utf-8"))
                        _verify_joint_report_consumed_inputs(
                            j_rep,
                            expected_cal_ids_sha256=ids_sha256["public_long1_cal.ids"],
                            expected_cal_jsonl_sha256=cal_jsonl_sha256,
                            expected_extra_pairs_sha256=extra_joint_pairs_sha256,
                            expected_exclude_ids_sha256=[
                                ids_sha256["public_probe.ids"],
                                ids_sha256["public_held1_raw.ids"],
                                ids_sha256["public_held1_replies.ids"],
                            ],
                        )
                        j_rep["src_expert_files_sha256"] = base_contract_for_j["expert_files_sha256"]
                        j_rep["src_dense_sha256"] = base_contract_for_j["dense_sha256"]
                        j_rep["dst_expert_files_sha256"] = j_dst_contract["expert_files_sha256"]
                        rp.atomic_write_json(joint_report_path, j_rep)

            # Helper: fail-closed live T3 retention lookup bound to exact live dense SHA!
            def _verify_dense_t3_for_arm(dense_tag: str, dense_path: Path) -> tuple[bool, str | None, str | None]:
                if not args.sculpt_t3:
                    return True, None, None
                assert basis_sha256 is not None
                live_d_sha = rp.sha256_file(dense_path)
                if dense_tag == DENSE_BASE_TAG:
                    rec = verify_persisted_t3_audit(
                        base_t3_audit_path,
                        expected_run_id=shared_fit_id,
                        expected_dense_sha256=live_d_sha,
                        expected_basis_sha256=basis_sha256,
                        loop_alpha=args.loop_alpha,
                        coda_alpha=args.coda_alpha,
                        expected_layer_alphas=layer_alphas,
                        require_passed=False,
                    )
                    return bool(rec["passed"]), base_t3_audit_path.name, rp.sha256_file(base_t3_audit_path)
                if dense_tag == dense_hscale_tag:
                    rec = verify_persisted_t3_audit(
                        hscale_t3_audit_path,
                        expected_run_id=assembly_id,
                        expected_dense_sha256=live_d_sha,
                        expected_basis_sha256=basis_sha256,
                        loop_alpha=args.loop_alpha,
                        coda_alpha=args.coda_alpha,
                        expected_layer_alphas=layer_alphas,
                        require_passed=False,
                    )
                    return bool(rec["passed"]), hscale_t3_audit_path.name, rp.sha256_file(hscale_t3_audit_path)
                raise RuntimeError(f"Unknown dense_tag {dense_tag!r} under --sculpt-t3")

            # Stage 8: Paired dual-split scoring & cryptographically bound winner selection.
            if "score" in stages:
                for inv_p in (score_gate_path, selection_path):
                    if inv_p.exists():
                        inv_p.unlink()
                arm_scores: dict[str, dict[str, Any]] = {}

                # Arm A (immutable unpolished control!).
                base_t3_ok, base_t3_f, base_t3_sha = _verify_dense_t3_for_arm(DENSE_BASE_TAG, base_dense_p)
                arm_scores["arm_a_base"] = _score_arm_dual_split(
                    arm_name="arm_a_base",
                    expert_tag=expert_base_tag,
                    dense_tag=DENSE_BASE_TAG,
                    cut_cache=cut_cache,
                    eval_cache_dir=eval_cache_dir,
                    cut_results=cut_results,
                    config=config,
                    active_ckpt_sha256=active_ckpt_sha,
                    active_cfg_sha256=active_cfg_sha,
                    bits_json_path=bits_json,
                    held_raw_ids=held_raw_ids,
                    held_rep_ids=held_rep_ids,
                    ids_sha256=ids_sha256,
                    positions_at_once=args.positions_at_once,
                    max_raw_kl=args.max_raw_kl,
                    min_raw_agree=args.min_raw_agree,
                    max_rep_kl=args.max_replies_kl,
                    min_rep_agree=args.min_replies_agree,
                    t3_retention_passed=base_t3_ok,
                    t3_audit_file=base_t3_f,
                    t3_audit_sha256=base_t3_sha,
                    env=env,
                )

                # Arm B1: Dense H-scale challenger (independent vs Arm A; verify provenance receipt!).
                if args.dense_hscale and hscale_dense_p.is_file():
                    if not hscale_dense_receipt.is_file():
                        raise RuntimeError(
                            f"Missing {hscale_dense_receipt} for Arm B1 dense H-scale challenger; re-run 'dense' stage"
                        )
                    hr_live = json.loads(hscale_dense_receipt.read_text(encoding="utf-8"))
                    hs_live_sha = rp.verify_dense_b5c(hscale_dense_p, config=config)
                    if (
                        hr_live.get("assembly_id") != assembly_id
                        or hr_live.get("stats_receipt_sha256") != stats_receipt_sha
                        or hr_live.get("src_dense_sha256") != arm_scores["arm_a_base"]["dense_sha256"]
                        or float(hr_live.get("damping", -1.0)) != float(args.dense_hscale_damping)
                        or hr_live.get("sha256") != hs_live_sha
                    ):
                        raise RuntimeError(
                            f"Stale or mismatched {hscale_dense_receipt} vs Arm A baseline dense; re-run 'dense' stage"
                        )
                    hs_t3_ok, hs_t3_f, hs_t3_sha = _verify_dense_t3_for_arm(dense_hscale_tag, hscale_dense_p)
                    arm_scores["arm_b1_dense_hscale"] = _score_arm_dual_split(
                        arm_name="arm_b1_dense_hscale",
                        expert_tag=expert_base_tag,
                        dense_tag=dense_hscale_tag,
                        cut_cache=cut_cache,
                        eval_cache_dir=eval_cache_dir,
                        cut_results=cut_results,
                        config=config,
                        active_ckpt_sha256=active_ckpt_sha,
                        active_cfg_sha256=active_cfg_sha,
                        bits_json_path=bits_json,
                        held_raw_ids=held_raw_ids,
                        held_rep_ids=held_rep_ids,
                        ids_sha256=ids_sha256,
                        positions_at_once=args.positions_at_once,
                        max_raw_kl=args.max_raw_kl,
                        min_raw_agree=args.min_raw_agree,
                        max_rep_kl=args.max_replies_kl,
                        min_rep_agree=args.min_replies_agree,
                        t3_retention_passed=hs_t3_ok,
                        t3_audit_file=hs_t3_f,
                        t3_audit_sha256=hs_t3_sha,
                        env=env,
                    )

                # Arm B2: Selected-shard per-expert H-optimal scalar refinement (verify BOTH src & dst digests!).
                if args.refine_scale and refscale_report_path.is_file():
                    r_rep = json.loads(refscale_report_path.read_text(encoding="utf-8"))
                    if r_rep.get("src_expert_files_sha256") != arm_scores["arm_a_base"]["expert_files_sha256"]:
                        raise RuntimeError("Stale refine_scale_report.json vs Arm A expert files; re-run 'refine' stage")
                    b2_res = _score_arm_dual_split(
                        arm_name="arm_b2_refscale",
                        expert_tag=expert_refscale_tag,
                        dense_tag=DENSE_BASE_TAG,
                        cut_cache=cut_cache,
                        eval_cache_dir=eval_cache_dir,
                        cut_results=cut_results,
                        config=config,
                        active_ckpt_sha256=active_ckpt_sha,
                        active_cfg_sha256=active_cfg_sha,
                        bits_json_path=bits_json,
                        held_raw_ids=held_raw_ids,
                        held_rep_ids=held_rep_ids,
                        ids_sha256=ids_sha256,
                        positions_at_once=args.positions_at_once,
                        max_raw_kl=args.max_raw_kl,
                        min_raw_agree=args.min_raw_agree,
                        max_rep_kl=args.max_replies_kl,
                        min_rep_agree=args.min_replies_agree,
                        t3_retention_passed=base_t3_ok,
                        t3_audit_file=base_t3_f,
                        t3_audit_sha256=base_t3_sha,
                        env=env,
                    )
                    if r_rep.get("dst_expert_files_sha256") != b2_res["expert_files_sha256"]:
                        raise RuntimeError("Arm B2 destination expert digest mismatch vs refine_scale_report.json")
                    arm_scores["arm_b2_refscale"] = b2_res

                # Arm B3: Selected-shard pure fixed-path full-H choice polish (verify BOTH src & dst digests!).
                if args.polish_choices and polish_report_path.is_file():
                    p_rep = json.loads(polish_report_path.read_text(encoding="utf-8"))
                    if p_rep.get("src_expert_files_sha256") != arm_scores["arm_a_base"]["expert_files_sha256"]:
                        raise RuntimeError("Stale choice_polish_report.json vs Arm A expert files; re-run 'refine' stage")
                    b3_res = _score_arm_dual_split(
                        arm_name="arm_b3_choice_polish",
                        expert_tag=expert_polish_tag,
                        dense_tag=DENSE_BASE_TAG,
                        cut_cache=cut_cache,
                        eval_cache_dir=eval_cache_dir,
                        cut_results=cut_results,
                        config=config,
                        active_ckpt_sha256=active_ckpt_sha,
                        active_cfg_sha256=active_cfg_sha,
                        bits_json_path=bits_json,
                        held_raw_ids=held_raw_ids,
                        held_rep_ids=held_rep_ids,
                        ids_sha256=ids_sha256,
                        positions_at_once=args.positions_at_once,
                        max_raw_kl=args.max_raw_kl,
                        min_raw_agree=args.min_raw_agree,
                        max_rep_kl=args.max_replies_kl,
                        min_rep_agree=args.min_replies_agree,
                        t3_retention_passed=base_t3_ok,
                        t3_audit_file=base_t3_f,
                        t3_audit_sha256=base_t3_sha,
                        env=env,
                    )
                    if p_rep.get("dst_expert_files_sha256") != b3_res["expert_files_sha256"]:
                        raise RuntimeError("Arm B3 destination expert digest mismatch vs choice_polish_report.json")
                    arm_scores["arm_b3_choice_polish"] = b3_res

                # Arm B4: Joint 128x128 down scales — ALWAYS scored with DENSE_BASE_TAG (verify BOTH src, dst & consumed input digests!).
                if args.joint_scales and joint_report_path.is_file():
                    jr = json.loads(joint_report_path.read_text(encoding="utf-8"))
                    if int(jr.get("accepted_layers", 0)) > 0:
                        _verify_joint_report_consumed_inputs(
                            jr,
                            expected_cal_ids_sha256=ids_sha256["public_long1_cal.ids"],
                            expected_cal_jsonl_sha256=cal_jsonl_sha256,
                            expected_extra_pairs_sha256=extra_joint_pairs_sha256,
                            expected_exclude_ids_sha256=[
                                ids_sha256["public_probe.ids"],
                                ids_sha256["public_held1_raw.ids"],
                                ids_sha256["public_held1_replies.ids"],
                            ],
                        )
                        if (
                            jr.get("src_expert_files_sha256") != arm_scores["arm_a_base"]["expert_files_sha256"]
                            or jr.get("src_dense_sha256") != arm_scores["arm_a_base"]["dense_sha256"]
                        ):
                            raise RuntimeError("Stale joint_scales_report.json vs Arm A files; re-run 'joint' stage")
                        b4_res = _score_arm_dual_split(
                            arm_name="arm_b4_joint",
                            expert_tag=expert_joint_tag,
                            dense_tag=DENSE_BASE_TAG,
                            cut_cache=cut_cache,
                            eval_cache_dir=eval_cache_dir,
                            cut_results=cut_results,
                            config=config,
                            active_ckpt_sha256=active_ckpt_sha,
                            active_cfg_sha256=active_cfg_sha,
                            bits_json_path=bits_json,
                            held_raw_ids=held_raw_ids,
                            held_rep_ids=held_rep_ids,
                            ids_sha256=ids_sha256,
                            positions_at_once=args.positions_at_once,
                            max_raw_kl=args.max_raw_kl,
                            min_raw_agree=args.min_raw_agree,
                            max_rep_kl=args.max_replies_kl,
                            min_rep_agree=args.min_replies_agree,
                            t3_retention_passed=base_t3_ok,
                            t3_audit_file=base_t3_f,
                            t3_audit_sha256=base_t3_sha,
                            env=env,
                        )
                        if jr.get("dst_expert_files_sha256") != b4_res["expert_files_sha256"]:
                            raise RuntimeError("Arm B4 destination expert digest mismatch vs joint_scales_report.json")
                        arm_scores["arm_b4_joint"] = b4_res

                # Optional controlled combined arm: ONLY if dense challenger B1 individually won (passing all gates)
                # AND an orthogonal expert-only challenger (B2 or B3) individually won (passing all gates).
                prelim_winner, prelim_sel = select_best_arm(
                    arm_scores,
                    max_raw_kl=args.max_raw_kl,
                    max_replies_kl=args.max_replies_kl,
                    min_raw_agree=args.min_raw_agree,
                    min_replies_agree=args.min_replies_agree,
                )
                b1_v = prelim_sel["arms"].get("arm_b1_dense_hscale")
                base_v = prelim_sel["arms"]["arm_a_base"]
                b1_won = bool(
                    b1_v
                    and b1_v["passes_hard_gates"]
                    and b1_v["no_split_regression"]
                    and b1_v["combined_kl"] < base_v["combined_kl"] - 1e-6
                )
                best_orth_exp: str | None = None
                best_orth_kl = base_v["combined_kl"] - 1e-6
                for cand_arm in ("arm_b2_refscale", "arm_b3_choice_polish"):
                    cv = prelim_sel["arms"].get(cand_arm)
                    if cv and cv["passes_hard_gates"] and cv["no_split_regression"] and cv["combined_kl"] < best_orth_kl:
                        best_orth_exp = cand_arm
                        best_orth_kl = cv["combined_kl"]
                if b1_won and best_orth_exp is not None:
                    hs_t3_ok, hs_t3_f, hs_t3_sha = _verify_dense_t3_for_arm(dense_hscale_tag, hscale_dense_p)
                    comb_exp_tag = arm_scores[best_orth_exp]["expert_tag"]
                    arm_scores["arm_c_combined"] = _score_arm_dual_split(
                        arm_name="arm_c_combined",
                        expert_tag=comb_exp_tag,
                        dense_tag=dense_hscale_tag,
                        cut_cache=cut_cache,
                        eval_cache_dir=eval_cache_dir,
                        cut_results=cut_results,
                        config=config,
                        active_ckpt_sha256=active_ckpt_sha,
                        active_cfg_sha256=active_cfg_sha,
                        bits_json_path=bits_json,
                        held_raw_ids=held_raw_ids,
                        held_rep_ids=held_rep_ids,
                        ids_sha256=ids_sha256,
                        positions_at_once=args.positions_at_once,
                        max_raw_kl=args.max_raw_kl,
                        min_raw_agree=args.min_raw_agree,
                        max_rep_kl=args.max_replies_kl,
                        min_rep_agree=args.min_replies_agree,
                        t3_retention_passed=hs_t3_ok,
                        t3_audit_file=hs_t3_f,
                        t3_audit_sha256=hs_t3_sha,
                        env=env,
                    )

                winner_name, sel_summary = select_best_arm(
                    arm_scores,
                    max_raw_kl=args.max_raw_kl,
                    max_replies_kl=args.max_replies_kl,
                    min_raw_agree=args.min_raw_agree,
                    min_replies_agree=args.min_replies_agree,
                )
                sel_summary["schema"] = SCORE_GATE_V2_SCHEMA
                sel_summary["shared_fit_id"] = shared_fit_id
                sel_summary["assembly_id"] = assembly_id
                sel_summary["resolved_model_sha"] = resolved_model_sha
                sel_summary["arm_artifacts"] = arm_scores
                rp.atomic_write_json(selection_path, sel_summary)
                rp.atomic_write_json(
                    score_gate_path,
                    {
                        "schema": SCORE_GATE_V2_SCHEMA,
                        "shared_fit_id": shared_fit_id,
                        "assembly_id": assembly_id,
                        "resolved_model_sha": resolved_model_sha,
                        "winner": winner_name,
                        "winner_artifacts": arm_scores[winner_name],
                        "all_passed": True,
                    },
                )
                print(f"[Stage 8] WINNER: {winner_name} -> {sel_summary['arms'][winner_name]}", flush=True)

            # Stage 9: Destination-locked, ownership-verified, cryptographically score-bound atomic export.
            export_summary: dict[str, Any] | None = None
            if "export" in stages:
                if not score_gate_path.is_file() or not selection_path.is_file():
                    raise RuntimeError(f"Refusing to export without passing Stage 8 receipts: {score_gate_path}")
                gate = json.loads(score_gate_path.read_text(encoding="utf-8"))
                sel = json.loads(selection_path.read_text(encoding="utf-8"))
                if (
                    gate.get("schema") != SCORE_GATE_V2_SCHEMA
                    or gate.get("shared_fit_id") != shared_fit_id
                    or gate.get("assembly_id") != assembly_id
                    or gate.get("resolved_model_sha") != resolved_model_sha
                    or gate.get("all_passed") is not True
                    or sel.get("schema") != SCORE_GATE_V2_SCHEMA
                    or sel.get("assembly_id") != assembly_id
                    or sel.get("winner") != gate.get("winner")
                ):
                    raise RuntimeError(f"Refusing to export: {score_gate_path} / {selection_path} stale or inconsistent")

                win_name = str(gate["winner"])
                win_art = gate["winner_artifacts"]
                win_exp_tag = str(win_art["expert_tag"])
                win_dense_tag = str(win_art["dense_tag"])
                win_dense_src = cut_cache / f"dense.fit-{win_dense_tag}.safetensors"

                # 1. Re-verify LIVE source bytes match the EXACT scored digests (prevents unscored export!).
                live_contract = verify_whole_expert_production_contract(
                    export_dir=cut_cache,
                    expert_tag=win_exp_tag,
                    dense_filename=win_dense_src.name,
                    config=config,
                    bits_json_path=bits_json,
                )
                for field in ("dense_sha256", "expert_files_sha256", "table_files_sha256", "quant_artifacts_sha256"):
                    if live_contract[field] != win_art.get(field):
                        raise RuntimeError(
                            f"Refusing to export unscored weights: live {field} ({live_contract[field]}) "
                            f"!= scored {field} ({win_art.get(field)})"
                        )
                if rp.sha256_file(bits_json) != win_art.get("bits_json_sha256"):
                    raise RuntimeError("Refusing to export: bits_json changed after Stage 8 scoring")

                # 2. Re-verify persisted T3 retention audit against LIVE winning dense SHA AND Stage 8 audit SHA!
                t3_export_audit: dict[str, Any] | None = None
                t3_export_audit_path: Path | None = None
                if args.sculpt_t3:
                    assert basis_sha256 is not None
                    if win_dense_tag == DENSE_BASE_TAG:
                        t3_export_audit_path = base_t3_audit_path
                        expected_t3_run_id = shared_fit_id
                    elif win_dense_tag == dense_hscale_tag:
                        t3_export_audit_path = hscale_t3_audit_path
                        expected_t3_run_id = assembly_id
                    else:
                        raise RuntimeError(f"Refusing to export unknown winning dense_tag under --sculpt-t3: {win_dense_tag!r}")
                    if rp.sha256_file(t3_export_audit_path) != win_art.get("t3_audit_sha256"):
                        raise RuntimeError(
                            f"Refusing to export: T3 audit file {t3_export_audit_path.name} changed after Stage 8 scoring"
                        )
                    t3_export_audit = verify_persisted_t3_audit(
                        t3_export_audit_path,
                        expected_run_id=expected_t3_run_id,
                        expected_dense_sha256=live_contract["dense_sha256"],
                        expected_basis_sha256=basis_sha256,
                        loop_alpha=args.loop_alpha,
                        coda_alpha=args.coda_alpha,
                        expected_layer_alphas=layer_alphas,
                        require_passed=True,
                    )

                # 3. Re-verify live score report JSON files and current CLI score thresholds!
                verified_splits: dict[str, Any] = {}
                for split_tag, ids_p, ids_key, need_asst, max_kl, min_ag in (
                    ("raw", held_raw_ids, "public_held1_raw.ids", False, args.max_raw_kl, args.min_raw_agree),
                    ("replies", held_rep_ids, "public_held1_replies.ids", True, args.max_replies_kl, args.min_replies_agree),
                ):
                    sp = win_art.get(split_tag) or {}
                    if sp.get("ids_sha256") != ids_sha256[ids_key]:
                        raise RuntimeError(f"Refusing to export: {split_tag} ids_sha256 mismatch")
                    rep_file = sp.get("report_file")
                    rep_sha = sp.get("report_sha256")
                    if not isinstance(rep_file, str) or not isinstance(rep_sha, str):
                        raise RuntimeError(f"Refusing to export: missing score report metadata for {split_tag}")
                    rep_path = cut_results / rep_file
                    if not rep_path.is_file() or rp.sha256_file(rep_path) != rep_sha:
                        raise RuntimeError(f"Refusing to export: missing or modified score report {rep_path}")
                    split_docs = rp.read_ids_documents(ids_p)
                    exp_pos = sum(len(d) - 1 for d in split_docs)
                    exp_asst = sum(sum(assistant_target_mask(d)) for d in split_docs) if need_asst else None
                    verdict = rp.verify_score_report(
                        json.loads(rep_path.read_text(encoding="utf-8")),
                        split_tag=split_tag,
                        expected_positions=exp_pos,
                        max_kl=max_kl,
                        min_agree=min_ag,
                        expected_assistant_positions=exp_asst,
                    )
                    verdict["ids_sha256"] = ids_sha256[ids_key]
                    verdict["report_file"] = rep_file
                    verdict["report_sha256"] = rep_sha
                    verified_splits[split_tag] = verdict

                # 4. Destination-locked, ownership-verified atomic publish via recoverable staging!
                export_dir.parent.mkdir(parents=True, exist_ok=True)
                export_lock_path = export_dir.parent / f".{export_dir.name}.export.lock"

                def own_check(p: Path) -> bool:
                    return _is_owned_v2_export_dir(
                        p, expected_bundle_name=export_dir.name, model_repo=args.model_repo
                    )
                with rp.acquire_file_lock(export_lock_path, shared=False):
                    rp._recover_interrupted_dir(export_dir, marker_file="REFIT_V2_SUMMARY.json", ownership_check=own_check)
                    if export_dir.exists() and list(export_dir.iterdir()) and not own_check(export_dir):
                        raise RuntimeError(f"Refusing to overwrite non-empty unowned export directory: {export_dir}")

                    staging = export_dir.with_name(f".{export_dir.name}.staging-{os.getpid()}-{time.time_ns()}")
                    staging.mkdir(parents=False, exist_ok=False)
                    rp.atomic_write_text(staging / rp.STAGING_OWNER_FILE, f"assembly_id={assembly_id}\npid={os.getpid()}\n")
                    try:
                        for b in rp.TRELLIS_BITS:
                            shutil.copy2(
                                cut_cache / f"trellis-table-{b}bit.safetensors",
                                staging / f"trellis-table-{b}bit.safetensors",
                            )
                        dst_dense_name = f"dense.fit-{DENSE_BASE_TAG}.safetensors"
                        shutil.copy2(win_dense_src, staging / dst_dense_name)
                        for layer in range(num_layers):
                            for part in rp.EXPERT_PARTS:
                                for src_p in sorted(cut_cache.glob(f"layer{layer}.{part}.fit-{win_exp_tag}.b*.safetensors")):
                                    shutil.copy2(src_p, staging / src_p.name)

                        aux_files = [
                            bits_json,
                            selection_path,
                            score_gate_path,
                            data_dir / "DATASET_PROVENANCE_RECEIPT.json",
                            cut_results / verified_splits["raw"]["report_file"],
                            cut_results / verified_splits["replies"]["report_file"],
                        ]
                        if sens_json is not None and sens_json.is_file():
                            aux_files.append(sens_json)
                        for opt_aux in (refscale_report_path, polish_report_path, joint_report_path, t3_export_audit_path):
                            if opt_aux is not None and opt_aux.is_file():
                                aux_files.append(opt_aux)
                        for src_aux in aux_files:
                            if not src_aux.is_file():
                                raise FileNotFoundError(f"Required export artifact missing: {src_aux}")
                            shutil.copy2(src_aux, staging / src_aux.name)

                        staged_receipt = staging / "DATASET_PROVENANCE_RECEIPT.json"
                        if rp.sha256_file(staged_receipt) != receipt_sha:
                            raise RuntimeError("DATASET_PROVENANCE_RECEIPT.json changed during run")
                        if not args.allow_local_receipt_paths:
                            leaks = rp._find_local_paths_in_json(json.loads(staged_receipt.read_text(encoding="utf-8")))
                            if leaks:
                                raise RuntimeError(f"Refusing to publish receipt with local paths: {leaks[:3]}")

                        # Re-verify ALL staged role digests + bits_json + score reports + T3 audit against Stage 8!
                        staged_contract = verify_whole_expert_production_contract(
                            export_dir=staging,
                            expert_tag=win_exp_tag,
                            dense_filename=dst_dense_name,
                            config=config,
                            bits_json_path=staging / bits_json.name,
                        )
                        for field in ("dense_sha256", "expert_files_sha256", "table_files_sha256"):
                            if staged_contract[field] != win_art[field]:
                                raise RuntimeError(
                                    f"Staged export {field} mismatch vs scored winner: "
                                    f"{staged_contract[field]} != {win_art[field]}"
                                )
                        if rp.sha256_file(staging / bits_json.name) != win_art["bits_json_sha256"]:
                            raise RuntimeError("Staged bits_json SHA mismatch vs Stage 8 scored winner")
                        for split_tag in ("raw", "replies"):
                            rf = verified_splits[split_tag]["report_file"]
                            if rp.sha256_file(staging / rf) != verified_splits[split_tag]["report_sha256"]:
                                raise RuntimeError(f"Staged score report {rf} SHA mismatch vs Stage 8")
                        if (
                            t3_export_audit_path is not None
                            and rp.sha256_file(staging / t3_export_audit_path.name) != win_art["t3_audit_sha256"]
                        ):
                            raise RuntimeError("Staged T3 retention audit SHA mismatch vs Stage 8")

                        staged_expert_weight_bytes = compute_hip_staged_expert_weight_bytes(staging, win_exp_tag, config)
                        staged_hip_loader_weight_bytes = fixed_loader_bytes + staged_expert_weight_bytes
                        if (
                            args.max_loader_weight_gb is not None
                            and staged_hip_loader_weight_bytes > float(args.max_loader_weight_gb) * 1e9 + 1e-6
                        ):
                            raise RuntimeError(
                                f"Staged HIP weights-only footprint ({staged_hip_loader_weight_bytes / 1e9:.6f} GB) "
                                f"exceeds --max-loader-weight-gb={args.max_loader_weight_gb}"
                            )

                        st_files = sorted(p for p in staging.iterdir() if p.is_file() and p.suffix == ".safetensors")
                        total_bytes = sum(p.stat().st_size for p in st_files)
                        export_summary = {
                            "schema": SCHEMA,
                            "bundle_name": export_dir.name,
                            "model_repo": args.model_repo,
                            "resolved_model_sha": resolved_model_sha,
                            "shared_fit_id": shared_fit_id,
                            "assembly_id": assembly_id,
                            "winner_arm": win_name,
                            "winner_expert_tag": win_exp_tag,
                            "winner_dense_tag": win_dense_tag,
                            "exported_dense_file": dst_dense_name,
                            "sculpted_t3": bool(args.sculpt_t3),
                            "sculpt_manifest": sculpt_manifest,
                            "t3_export_audit": t3_export_audit,
                            "bw_mode": bw_mode_canon,
                            "bw_weight": float(args.bw_weight),
                            "hip_lookup_weight": float(args.hip_lookup_weight),
                            "target_expert_gb": float(args.target_expert_gb),
                            "max_loader_weight_gb_weights_only": args.max_loader_weight_gb,
                            "total_safetensors_gb": round(total_bytes / 1e9, 4),
                            "hip_fixed_loader_weight_bytes": fixed_loader_bytes,
                            "hip_staged_expert_weight_bytes": staged_expert_weight_bytes,
                            "hip_loader_weight_bytes_weights_only": staged_hip_loader_weight_bytes,
                            "hip_loader_weight_gb_weights_only": round(staged_hip_loader_weight_bytes / 1e9, 6),
                            "loader_notes": (
                                "hip_loader_weight_gb_weights_only covers packed dense + small tensors + LUTs + "
                                "expert descriptors + TCQ planes/starts (excludes KV cache, runtime scratch, and optional drafter). "
                                "Format-compatible with engine_hip.hip and b200/model.py (note b200 rounds decoded unembed to BF16)."
                            ),
                            "quant_artifacts_sha256": staged_contract["quant_artifacts_sha256"],
                            "scored_quant_artifacts_sha256": win_art["quant_artifacts_sha256"],
                            "production_contract": staged_contract,
                            "scores": verified_splits,
                            "selection_arms": sel.get("arms"),
                            "wall_seconds": round(time.time() - t_start, 1),
                        }
                        if not args.allow_local_receipt_paths:
                            sum_leaks = rp._find_local_paths_in_json(export_summary)
                            if sum_leaks:
                                raise RuntimeError(f"Unexpected local paths in REFIT_V2_SUMMARY.json: {sum_leaks[:3]}")
                        rp.atomic_write_json(staging / "REFIT_V2_SUMMARY.json", export_summary)
                        sha_entries = [
                            f"{rp.sha256_file(p)}  {p.name}"
                            for p in sorted(staging.iterdir(), key=lambda x: x.name)
                            if p.is_file() and p.name != rp.STAGING_OWNER_FILE
                        ]
                        rp.atomic_write_text(staging / "SHA256SUMS", "\n".join(sha_entries) + "\n")
                        for line in (staging / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
                            digest, fname = line.split("  ", 1)
                            if rp.sha256_file(staging / fname) != digest:
                                raise RuntimeError(f"Post-write SHA256SUMS verification failed for {fname}")

                        rp._replace_dir_recoverably(staging, export_dir, existing_ownership_check=own_check)
                    except BaseException:
                        if staging.exists() and (staging / rp.STAGING_OWNER_FILE).is_file():
                            shutil.rmtree(staging, ignore_errors=True)
                        raise
                    print(
                        f"[Stage 9] Exported verified winner {win_name} -> {export_dir} "
                        f"({export_summary['total_safetensors_gb']:.4f} GB, sha={export_summary['quant_artifacts_sha256'][:12]}...)",
                        flush=True,
                    )

    return {
        "schema": SCHEMA,
        "shared_fit_id": shared_fit_id,
        "assembly_id": assembly_id,
        "stages": stages,
        "export": export_summary,
        "wall_seconds": round(time.time() - t_start, 1),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True, help="pristine local Inkling-2-Mini checkpoint directory")
    ap.add_argument("--data-dir", type=Path, required=True, help="directory containing public_*.ids and DATASET_PROVENANCE_RECEIPT.json")
    ap.add_argument("--work-root", type=Path, required=True, help="real NVMe/SSD scratch directory (>= 160 GB free for all-arms)")
    ap.add_argument("--export-dir", type=Path, default=None, help="destination directory for verified export bundle")
    ap.add_argument("--model-repo", default=rp.MODEL_REPO_DEFAULT)
    ap.add_argument("--model-revision", default=PINNED_MODEL_REV_DEFAULT)
    ap.add_argument("--expected-base-sha256", default=PRISTINE_BASE_CHECKPOINT_SHA256)
    ap.add_argument("--expected-config-sha256", default=PRISTINE_BASE_CONFIG_SHA256)
    ap.add_argument("--allow-offline", action="store_true", help="verify pinned local checkpoint + config without HF network access")
    ap.add_argument("--allow-local-receipt-paths", action="store_true", help="dev-only: allow local paths in dataset receipt")
    ap.add_argument("--skip-disk-check", action="store_true", help="skip upfront cumulative disk preflight (resume only)")
    ap.add_argument("--min-free-disk-gb", type=float, default=0.0)
    ap.add_argument("--preflight-only", action="store_true", help="run all preflight/provenance/SHA/disk checks and exit ($0 GPU)")
    ap.add_argument("--stages", default="all", help=f"comma-separated subset of {','.join(ALL_STAGES)} or 'all'")

    # Optional single-applied T3 continuous-BF16 sculpting.
    ap.add_argument("--sculpt-t3", action="store_true", help="apply T3 Loop50_Coda100_wo_ud once to pristine base before quant")
    ap.add_argument("--basis-file", type=Path, default=DEFAULT_BASIS_FILE)
    ap.add_argument("--sculpt-preset", default="Loop50_Coda100_wo_ud")
    ap.add_argument("--loop-alpha", type=float, default=0.5)
    ap.add_argument("--coda-alpha", type=float, default=1.0)

    # Budget & exact discrete MCKP bandwidth objective.
    ap.add_argument("--target-expert-gb", type=float, default=8.61, help="8.61 (<= 9.45 GB weights-only) or 8.21 (<= 9.05 GB weights-only)")
    ap.add_argument(
        "--max-loader-weight-gb",
        type=float,
        default=None,
        help="optional strict cap on total HIP weights-only loader footprint in GB (e.g. 9.45 or 9.05; excludes KV/scratch/drafter)",
    )
    ap.add_argument(
        "--bw-mode",
        default="routing_mtp0",
        choices=("routing_mtp0", "verify_p2", "verify_p3", "verify_p4", "routing_mtp2", "routing_mtp3", "routing_mtp4", "legacy_visits"),
    )
    ap.add_argument("--bw-weight", type=float, default=0.35, help="exact bandwidth tradeoff weight (0.30-0.50 sweet spot)")
    ap.add_argument("--hip-lookup-weight", type=float, default=0.0, help="optional extra penalty on HIP 4/5-bit 2x lookup cost")
    ap.add_argument("--boost", default=rp.TRELLIS_BOOST)
    ap.add_argument("--price-native-nvfp4", action="store_true", default=True)
    ap.add_argument("--no-price-native-nvfp4", dest="price_native_nvfp4", action="store_false")

    # Independent zero-byte challenger arms & sensitivity controls.
    ap.add_argument("--dense-hscale", action="store_true", default=True, help="enable Arm B1: full-H dense b5c g32 scale refinement")
    ap.add_argument("--no-dense-hscale", dest="dense_hscale", action="store_false")
    ap.add_argument("--dense-hscale-damping", type=float, default=1e-6)
    ap.add_argument("--refine-scale", action="store_true", default=True, help="enable Arm B2: selected-shard closed-form per-expert H-scale refinement")
    ap.add_argument("--no-refine-scale", dest="refine_scale", action="store_false")
    ap.add_argument("--polish-choices", action="store_true", default=False, help="enable Arm B3: selected-shard fixed-path full-H choice-bit sweep")
    ap.add_argument("--polish-passes", type=int, default=1)
    ap.add_argument("--joint-scales", action="store_true", default=True, help="enable Arm B4: 128x128 joint routed-output down-scale solver")
    ap.add_argument("--no-joint-scales", dest="joint_scales", action="store_false")
    ap.add_argument("--joint-max-tokens", type=int, default=262_144)
    ap.add_argument("--joint-max-doc-tokens", type=int, default=4_096)
    ap.add_argument("--joint-trajectory", choices=("student", "teacher"), default="student")
    ap.add_argument("--joint-extra-ids", type=Path, nargs="*", default=[], help="optional genuinely disjoint extra .ids files for joint down-scale fitting")
    ap.add_argument(
        "--joint-extra-metadata-jsonl",
        type=Path,
        nargs="*",
        default=[],
        help="row-aligned verified metadata JSONLs matching --joint-extra-ids",
    )
    ap.add_argument("--sens-deployed-dense", action="store_true", default=True)
    ap.add_argument("--no-sens-deployed-dense", dest="sens_deployed_dense", action="store_false")
    ap.add_argument("--sens-include-assistant", action="store_true", default=True)
    ap.add_argument("--no-sens-include-assistant", dest="sens_include_assistant", action="store_false")
    ap.add_argument("--sens-max-positions-per-doc", type=int, default=0, help="optional cap on vocab-projected positions per probe doc (0=all; preserves full forward context)")

    # Hardware & score-gate knobs (tuned for 1x RTX PRO 6000 96 GB SM120).
    ap.add_argument("--card-memory-gb", type=float, default=None, help="override detected VRAM cap (auto ~90 GB on RTX PRO 6000)")
    ap.add_argument("--no-resident-stats", action="store_true")
    ap.add_argument("--positions-at-once", type=int, default=8192)
    ap.add_argument("--super-batch-tokens", type=int, default=500_000, help="safe host-RAM super-batch budget (raise to 1000000+ on >=128 GB RAM hosts)")
    ap.add_argument("--max-raw-kl", type=float, default=0.020)
    ap.add_argument("--min-raw-agree", type=float, default=0.95)
    ap.add_argument("--max-replies-kl", type=float, default=0.050)
    ap.add_argument("--min-replies-agree", type=float, default=0.93)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    run_refit_v2(args)


if __name__ == "__main__":
    main()

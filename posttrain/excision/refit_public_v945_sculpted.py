#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Sculpted Continuous-BF16 -> Standalone Public `v945-bw-b5c` Trellis + Dense b5c Refit Runner.

Applies our cryptographically pinned Gram-Schmidt harm-orthogonalized `wo_ud` basis
(`teacher_sculptor_basis_L6_L23.pt`) directly to the **continuous BF16 base model**
(`thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) BEFORE quantization,
eliminating quantization dead-zone snapping (99.9%-100.5% retention in 5-bit `b5c` vs 25.9%-78.6%
when editing an already-quantized `b5c` file), and then runs the exact Run 3 `refit_public_v945`
end-to-end refit pipeline (`tables`, `stats`, `dense`, `banks`, `sensitivity`, `rd`, `score`,
`export`) cleanly against the sculpted BF16 checkpoint.

All cryptographic receipts, `run_id`, `RUN_PROVENANCE.json`, `REFIT_SUMMARY.json`, and `SHA256SUMS`
are bound to `sculpted_checkpoint_sha256` while preserving untouched HF LFS verification on the base
checkpoint, storage bit-exact readback on every unedited tensor, and a pre-export GPTQ 5-bit `b5c`
retention gate that blocks Stage 8 publication on any failure.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import os
import shutil
import stat
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
for _cand in (
    Path("/content/trellis"),
    REPO_ROOT / "posttrain" / "trellis",
    Path("/home/jack/projects/halocompetition/halo-private/posttrain/trellis"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import refit_public_v945 as rp  # noqa: E402
from reference.config import TextConfig, read_text_config  # noqa: E402
from reference.model import CHECKPOINT_FILE, TEXT_PREFIX  # noqa: E402

EXPECTED_TEACHER_SCULPTOR_BASIS_SHA256 = "441bf265d85ada855fcefd1f83e443535da802436ddf7e98783d4d3aead0b275"
PINNED_MODEL_REV_DEFAULT = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SCULPT_MANIFEST_FILE = "SCULPT_MANIFEST.json"
SCULPT_MANIFEST_SCHEMA = "inkling2_sculpted_bf16_base.v1"
LOOP_LAYERS: tuple[int, ...] = tuple(range(6, 18))
CODA_LAYERS: tuple[int, ...] = tuple(range(18, 24))
ALL_SCULPT_LAYERS: tuple[int, ...] = tuple(range(6, 24))


def _assert_no_symlinks_in_path(path: Path) -> None:
    cur = Path("/") if path.is_absolute() else Path.cwd()
    parts = path.parts[1:] if path.is_absolute() else path.parts
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing symlink component in path: {cur}")


def _open_verified_dir_fd(dir_path: Path) -> int:
    """Create/traverse `dir_path` component-by-component from `/` using `dir_fd` + `O_NOFOLLOW | O_DIRECTORY`,
    guaranteeing no ancestor symlink redirection between disjointness validation and final exclusive file creation.
    """
    if not dir_path.is_absolute():
        raise ValueError(f"_open_verified_dir_fd requires an absolute path, got {dir_path}")
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in dir_path.parts[1:]:
            if part in ("", ".", ".."):
                raise ValueError(f"Invalid path component {part!r} in {dir_path}")
            try:
                os.mkdir(part, 0o700, dir_fd=cur_fd)
            except FileExistsError:
                pass
            next_fd = os.open(part, flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _write_text_exclusive_dirfd_0600(dir_fd: int, filename: str, text: str) -> None:
    if "/" in filename or filename in ("", ".", ".."):
        raise ValueError(f"Invalid basename for exclusive dir_fd write: {filename!r}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(filename, flags, 0o600, dir_fd=dir_fd)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            os.unlink(filename, dir_fd=dir_fd)
        except OSError:
            pass
        raise


def _assert_paths_disjoint(named_paths: list[tuple[str, Path]]) -> None:
    resolved = [(name, p.resolve()) for name, p in named_paths]
    for i, (n1, p1) in enumerate(resolved):
        if p1 == Path("/") or len(p1.parts) <= 1:
            raise ValueError(f"Refusing unsafe root directory for {n1}: {p1}")
        for n2, p2 in resolved[i + 1 :]:
            if p1 == p2 or p1 in p2.parents or p2 in p1.parents:
                raise ValueError(f"Refusing overlapping directories {n1}={p1} and {n2}={p2}")


def _tensors_bit_exact(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True storage bit-exact comparison (distinguishes +0/-0 and matches identical NaNs across all dtypes)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    ab = a.contiguous().reshape(-1).view(torch.uint8)
    bb = b.contiguous().reshape(-1).view(torch.uint8)
    return bool(torch.equal(ab, bb))


def _sha256_fd(fd: int) -> str:
    os.lseek(fd, 0, os.SEEK_SET)
    h = hashlib.sha256()
    while True:
        chunk = os.read(fd, 1 << 20)
        if not chunk:
            break
        h.update(chunk)
    return h.hexdigest()


def build_layer_alphas(loop_alpha: float, coda_alpha: float) -> dict[int, float]:
    for lbl, val in (("loop_alpha", loop_alpha), ("coda_alpha", coda_alpha)):
        if isinstance(val, bool) or not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"{lbl} must be finite in [0.0, 1.0], got {val!r}")
    if loop_alpha == 0.0 and coda_alpha == 0.0:
        raise ValueError("Refusing degenerate sculpt with both loop_alpha=0 and coda_alpha=0")
    out: dict[int, float] = {}
    if loop_alpha > 0.0:
        for li in LOOP_LAYERS:
            out[li] = float(loop_alpha)
    if coda_alpha > 0.0:
        for li in CODA_LAYERS:
            out[li] = float(coda_alpha)
    return out


def load_and_verify_basis(
    basis_path: Path,
    *,
    hidden_size: int,
    active_layers: dict[int, float],
) -> tuple[str, dict[int, dict[str, torch.Tensor]]]:
    """Read basis bytes ONCE (`O_NOFOLLOW`), enforce compiled SHA-256 pin BEFORE unpickling those exact
    in-memory bytes via `io.BytesIO`, and fail-closed validate unit-norm & pairwise orthogonality.
    """
    _assert_no_symlinks_in_path(basis_path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(basis_path, flags)
    fd_unowned = True
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            raise FileNotFoundError(f"Sculpt basis must be a non-empty regular file: {basis_path}")
        fd_unowned = False
        with os.fdopen(fd, "rb") as fh:
            raw_bytes = fh.read()
    finally:
        if fd_unowned:
            os.close(fd)

    got_sha = hashlib.sha256(raw_bytes).hexdigest()
    if got_sha != EXPECTED_TEACHER_SCULPTOR_BASIS_SHA256:
        raise RuntimeError(
            f"Sculpt basis SHA-256 mismatch vs compiled pin: got {got_sha}, "
            f"expected {EXPECTED_TEACHER_SCULPTOR_BASIS_SHA256}"
        )

    payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "attn_dirs" not in payload:
        raise RuntimeError("Sculpt basis payload missing 'attn_dirs'")
    attn_dirs_raw = payload["attn_dirs"]
    if not isinstance(attn_dirs_raw, dict):
        raise RuntimeError("Sculpt basis 'attn_dirs' must be a dict")

    validated: dict[int, dict[str, torch.Tensor]] = {}
    for li in sorted(active_layers):
        rec = attn_dirs_raw.get(li)
        if rec is None:
            raise RuntimeError(f"Sculpt basis missing layer L{li}")
        vecs: dict[str, torch.Tensor] = {}
        for k in ("h_hat", "u_orth", "u_bias"):
            v = rec.get(k)
            if not isinstance(v, torch.Tensor) or v.ndim != 1 or v.shape[0] != hidden_size:
                raise RuntimeError(f"Invalid basis vector L{li}.{k}: expected 1D [{hidden_size}]")
            vf = v.detach().to(device="cpu", dtype=torch.float64)
            if not bool(torch.isfinite(vf).all().item()):
                raise RuntimeError(f"Non-finite basis vector L{li}.{k}")
            vn = float(vf.norm().item())
            if not math.isfinite(vn) or abs(vn - 1.0) > 1e-5:
                raise RuntimeError(f"Non-unit basis vector L{li}.{k}: norm={vn}")
            vecs[k] = vf.float()

        dot_oh = abs(float((vecs["u_orth"].double() * vecs["h_hat"].double()).sum().item()))
        dot_bh = abs(float((vecs["u_bias"].double() * vecs["h_hat"].double()).sum().item()))
        dot_bo = abs(float((vecs["u_bias"].double() * vecs["u_orth"].double()).sum().item()))
        if not (math.isfinite(dot_oh) and math.isfinite(dot_bh) and math.isfinite(dot_bo)) or max(dot_oh, dot_bh, dot_bo) > 1e-5:
            raise RuntimeError(f"Basis orthogonality check failed at L{li}: {dot_oh}, {dot_bh}, {dot_bo}")
        validated[li] = vecs
    return got_sha, validated


def _is_valid_sculpted_dir(
    sculpted_dir: Path,
    *,
    base_checkpoint_sha256: str,
    base_config_sha256: str,
    basis_sha256: str,
    loop_alpha: float,
    coda_alpha: float,
    layer_alphas: dict[int, float],
) -> dict[str, Any] | None:
    mf_path = sculpted_dir / SCULPT_MANIFEST_FILE
    ckpt_path = sculpted_dir / CHECKPOINT_FILE
    cfg_path = sculpted_dir / "config.json"
    if not (mf_path.is_file() and ckpt_path.is_file() and cfg_path.is_file()):
        return None
    # Reject stale inherited base HF manifests (including dangling symlinks!) in sculpted_dir!
    for forbidden in ("HF_SNAPSHOT_MANIFEST.json", "RESOLVED_REVISION.txt"):
        fp = sculpted_dir / forbidden
        if fp.exists() or fp.is_symlink():
            return None
    try:
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        mf.get("schema") != SCULPT_MANIFEST_SCHEMA
        or mf.get("base_checkpoint_sha256") != base_checkpoint_sha256
        or mf.get("config_sha256") != base_config_sha256
        or mf.get("basis_sha256") != basis_sha256
        or float(mf.get("loop_alpha", -1.0)) != float(loop_alpha)
        or float(mf.get("coda_alpha", -1.0)) != float(coda_alpha)
        or mf.get("layers_edited") != sorted(layer_alphas.keys())
    ):
        return None
    want_sha = mf.get("sculpted_checkpoint_sha256")
    if not isinstance(want_sha, str) or len(want_sha) != 64:
        return None
    if rp.sha256_file(cfg_path) != base_config_sha256:
        return None
    if rp.sha256_file(ckpt_path) != want_sha:
        return None
    return mf


def _is_owned_sculpted_dir(path: Path) -> bool:
    mf_path = path / SCULPT_MANIFEST_FILE
    if not mf_path.is_file():
        return False
    try:
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(mf, dict) and mf.get("schema") == SCULPT_MANIFEST_SCHEMA


def build_or_verify_sculpted_bf16_checkpoint(
    *,
    base_model_dir: Path,
    sculpted_model_dir: Path,
    base_model_meta: dict[str, Any],
    config: TextConfig,
    basis_name: str,
    basis_sha256: str,
    attn_dirs: dict[int, dict[str, torch.Tensor]],
    layer_alphas: dict[int, float],
    loop_alpha: float,
    coda_alpha: float,
) -> dict[str, Any]:
    """Create (or verify an existing) continuous-BF16 sculpted checkpoint directory with full storage
    bit-exact post-write verification of every unedited tensor, config.json SHA-256 verification on
    both build and reuse, and disk-readback verification of all edited `wo_ud` tensors.
    """
    base_ckpt_sha = str(base_model_meta["checkpoint_sha256"])
    base_cfg_sha = str(base_model_meta["config_sha256"])

    rp._recover_interrupted_dir(
        sculpted_model_dir,
        marker_file=SCULPT_MANIFEST_FILE,
        ownership_check=_is_owned_sculpted_dir,
    )
    rp._reclaim_owned_staging_dirs(sculpted_model_dir.parent, f".{sculpted_model_dir.name}.staging-")

    existing = _is_valid_sculpted_dir(
        sculpted_model_dir,
        base_checkpoint_sha256=base_ckpt_sha,
        base_config_sha256=base_cfg_sha,
        basis_sha256=basis_sha256,
        loop_alpha=loop_alpha,
        coda_alpha=coda_alpha,
        layer_alphas=layer_alphas,
    )
    if existing is not None:
        print(
            f"[Sculpt] Verified existing sculpted BF16 checkpoint & config.json in {sculpted_model_dir} "
            f"(sha256={existing['sculpted_checkpoint_sha256'][:16]}...)",
            flush=True,
        )
        return existing

    if sculpted_model_dir.exists() and list(sculpted_model_dir.iterdir()) and not _is_owned_sculpted_dir(sculpted_model_dir):
        raise RuntimeError(
            f"Refusing to overwrite non-empty unowned --sculpted-model-dir: {sculpted_model_dir}"
        )

    expected_wo_shape = (config.hidden_size, config.query_heads * config.head_size)
    target_keys = {f"{TEXT_PREFIX}layers.{li}.attn.wo_ud.weight": li for li in sorted(layer_alphas)}

    staging_dir = sculpted_model_dir.with_name(f".{sculpted_model_dir.name}.staging-{os.getpid()}-{time.time_ns()}")
    sculpted_model_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    rp.atomic_write_text(staging_dir / rp.STAGING_OWNER_FILE, f"pid={os.getpid()}\n")

    try:
        # 1. Copy non-checkpoint files from base_model_dir, explicitly skipping base HF manifests & checkpoint!
        skip_names = {
            CHECKPOINT_FILE,
            "HF_SNAPSHOT_MANIFEST.json",
            "RESOLVED_REVISION.txt",
            "hf_snapshot_manifest.v2",
            ".hf_resolved_revision",
            ".cache",
            ".git",
        }
        for item in sorted(base_model_dir.iterdir(), key=lambda p: p.name):
            if item.name in skip_names or item.name.startswith("."):
                continue
            dst = staging_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dst, symlinks=False)
            elif item.is_file():
                shutil.copy2(item, dst)

        staged_cfg_path = staging_dir / "config.json"
        if not staged_cfg_path.is_file() or rp.sha256_file(staged_cfg_path) != base_cfg_sha:
            raise RuntimeError(f"Staged sculpted config.json missing or SHA-256 mismatch vs base {base_cfg_sha}")

        # 2. Load continuous-BF16 base checkpoint, sculpt ONLY the target `wo_ud` tensors, verify FP32 & BF16
        base_ckpt = base_model_dir / CHECKPOINT_FILE
        t0 = time.perf_counter()
        print(f"[Sculpt] Loading continuous BF16 checkpoint from {base_ckpt}...", flush=True)
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(base_ckpt, framework="pt", device="cpu") as bsf:
            base_meta = dict(bsf.metadata() or {})
            all_keys = list(bsf.keys())
            missing = [k for k in target_keys if k not in all_keys]
            if missing:
                raise RuntimeError(f"Base checkpoint missing target wo_ud keys: {missing[:5]}")
            for k in all_keys:
                tensors[k] = bsf.get_tensor(k)

        max_err_fp32 = 0.0
        max_harm_fp32 = 0.0
        max_err_bf16 = 0.0
        max_harm_bf16 = 0.0
        per_layer_stats: dict[str, dict[str, float]] = {}
        orig_targets_f32: dict[int, tuple[torch.Tensor, torch.Tensor, float, float]] = {}

        for tkey, li in sorted(target_keys.items(), key=lambda kv: kv[1]):
            alpha = float(layer_alphas[li])
            wo = tensors[tkey]
            if wo.dtype != torch.bfloat16:
                raise RuntimeError(f"Expected BF16 dtype for {tkey}, got {wo.dtype}")
            if tuple(wo.shape) != expected_wo_shape:
                raise RuntimeError(f"Unexpected shape for {tkey}: {tuple(wo.shape)}, expected {expected_wo_shape}")
            w_old = wo.float()
            if not bool(torch.isfinite(w_old).all().item()):
                raise RuntimeError(f"Non-finite base wo_ud at L{li}")

            rec = attn_dirs[li]
            u = torch.stack([rec["u_orth"], rec["u_bias"]], dim=1).float()
            h = rec["h_hat"].float()

            old_u = u.T @ w_old
            old_h = h @ w_old
            old_u_norm = float(old_u.norm().item())
            old_h_norm = float(old_h.norm().item())
            if not (math.isfinite(old_u_norm) and math.isfinite(old_h_norm)) or old_u_norm < 1e-8 or old_h_norm < 1e-8:
                raise RuntimeError(f"Degenerate baseline projection norms at L{li}: u={old_u_norm}, h={old_h_norm}")

            w_new = w_old - alpha * (u @ old_u)
            if not bool(torch.isfinite(w_new).all().item()):
                raise RuntimeError(f"Non-finite projected wo_ud at L{li}")
            want_u = (1.0 - alpha) * old_u
            err_fp32 = float((u.T @ w_new - want_u).norm().item() / old_u_norm)
            hdr_fp32 = float((h @ w_new - old_h).norm().item() / old_h_norm)
            if not (math.isfinite(err_fp32) and math.isfinite(hdr_fp32)) or err_fp32 > 1e-5 or hdr_fp32 > 1e-5:
                raise RuntimeError(f"FP32 projection check failed at L{li}: err={err_fp32}, harm={hdr_fp32}")

            w_new_bf16 = w_new.to(torch.bfloat16).contiguous()
            w_bf_f = w_new_bf16.float()
            if not bool(torch.isfinite(w_bf_f).all().item()):
                raise RuntimeError(f"Non-finite BF16 projected wo_ud at L{li}")
            err_bf16 = float((u.T @ w_bf_f - want_u).norm().item() / old_u_norm)
            hdr_bf16 = float((h @ w_bf_f - old_h).norm().item() / old_h_norm)
            if not (math.isfinite(err_bf16) and math.isfinite(hdr_bf16)) or err_bf16 > 5e-3 or hdr_bf16 > 5e-3:
                raise RuntimeError(f"BF16 projection check failed at L{li}: err={err_bf16}, harm={hdr_bf16}")

            max_err_fp32 = max(max_err_fp32, err_fp32)
            max_harm_fp32 = max(max_harm_fp32, hdr_fp32)
            max_err_bf16 = max(max_err_bf16, err_bf16)
            max_harm_bf16 = max(max_harm_bf16, hdr_bf16)
            orig_targets_f32[li] = (want_u, old_h, old_u_norm, old_h_norm)
            per_layer_stats[f"L{li}"] = {
                "alpha": alpha,
                "err_fp32": err_fp32,
                "harm_drift_fp32": hdr_fp32,
                "err_bf16": err_bf16,
                "harm_drift_bf16": hdr_bf16,
            }
            tensors[tkey] = w_new_bf16

        # 3. Write sculpted safetensors atomically and free in-memory dict before independent readback
        out_ckpt = staging_dir / CHECKPOINT_FILE
        tmp_ckpt = staging_dir / f".{CHECKPOINT_FILE}.tmp.{os.getpid()}"
        print(f"[Sculpt] Writing sculpted continuous-BF16 checkpoint ({len(tensors)} tensors)...", flush=True)
        save_file(tensors, str(tmp_ckpt), metadata=base_meta)
        os.replace(tmp_ckpt, out_ckpt)
        del tensors
        gc.collect()

        # 4. Independent disk readback audit: storage bit-exact (uint8 byte view) on EVERY unedited tensor!
        print("[Sculpt] Running independent storage bit-exact disk readback audit...", flush=True)
        max_disk_err = 0.0
        max_disk_harm = 0.0
        verified_unedited = 0
        with safe_open(base_ckpt, framework="pt", device="cpu") as bsf, safe_open(out_ckpt, framework="pt", device="cpu") as ssf:
            if set(ssf.keys()) != set(bsf.keys()):
                raise RuntimeError("Sculpted checkpoint key set differs from base checkpoint!")
            if dict(ssf.metadata() or {}) != base_meta:
                raise RuntimeError("Sculpted checkpoint metadata differs from base checkpoint!")
            for k in sorted(bsf.keys()):
                if k in target_keys:
                    li = target_keys[k]
                    w_d = ssf.get_tensor(k)
                    if w_d.dtype != torch.bfloat16 or tuple(w_d.shape) != expected_wo_shape:
                        raise RuntimeError(f"Disk readback dtype/shape mismatch at {k}: {w_d.dtype}, {tuple(w_d.shape)}")
                    w_df = w_d.float()
                    if not bool(torch.isfinite(w_df).all().item()):
                        raise RuntimeError(f"Non-finite disk readback tensor at {k}")
                    rec = attn_dirs[li]
                    u = torch.stack([rec["u_orth"], rec["u_bias"]], dim=1).float()
                    h = rec["h_hat"].float()
                    want_u, old_h, old_u_norm, old_h_norm = orig_targets_f32[li]
                    d_err = float((u.T @ w_df - want_u).norm().item() / old_u_norm)
                    d_hdr = float((h @ w_df - old_h).norm().item() / old_h_norm)
                    if not (math.isfinite(d_err) and math.isfinite(d_hdr)) or d_err > 5e-3 or d_hdr > 5e-3:
                        raise RuntimeError(f"Disk readback residual check failed at L{li}: err={d_err}, harm={d_hdr}")
                    max_disk_err = max(max_disk_err, d_err)
                    max_disk_harm = max(max_disk_harm, d_hdr)
                else:
                    tb = bsf.get_tensor(k)
                    ts = ssf.get_tensor(k)
                    if not _tensors_bit_exact(tb, ts):
                        raise RuntimeError(f"Unedited tensor storage bits changed in sculpted checkpoint: {k}")
                    verified_unedited += 1

        sculpted_sha = rp.sha256_file(out_ckpt)
        manifest = {
            "schema": SCULPT_MANIFEST_SCHEMA,
            "preset": f"Loop{int(round(loop_alpha * 100))}_Coda{int(round(coda_alpha * 100))}_wo_ud",
            "model_repo": base_model_meta["model_repo"],
            "resolved_model_sha": base_model_meta["resolved_model_sha"],
            "config_sha256": base_cfg_sha,
            "base_checkpoint_sha256": base_ckpt_sha,
            "sculpted_checkpoint_sha256": sculpted_sha,
            "sculpted_checkpoint_size": out_ckpt.stat().st_size,
            "basis_file": basis_name,
            "basis_sha256": basis_sha256,
            "loop_alpha": float(loop_alpha),
            "coda_alpha": float(coda_alpha),
            "layers_edited": sorted(layer_alphas.keys()),
            "verified_unedited_tensors_bit_exact": verified_unedited,
            "max_target_err_fp32": max_err_fp32,
            "max_harm_dir_drift_fp32": max_harm_fp32,
            "max_target_err_bf16_disk": max_disk_err,
            "max_harm_dir_drift_bf16_disk": max_disk_harm,
            "per_layer": per_layer_stats,
            "sculpt_wall_s": round(time.perf_counter() - t0, 1),
        }
        if rp._find_local_paths_in_json(manifest):
            raise RuntimeError(f"Unexpected local path in sculpt manifest: {rp._find_local_paths_in_json(manifest)[:3]}")
        rp.atomic_write_json(staging_dir / SCULPT_MANIFEST_FILE, manifest)
        rp._replace_dir_recoverably(
            staging_dir,
            sculpted_model_dir,
            existing_ownership_check=_is_owned_sculpted_dir,
        )
        print(
            f"[Sculpt] Built & verified sculpted continuous-BF16 base in {manifest['sculpt_wall_s']}s: "
            f"{len(target_keys)} wo_ud edited (max_disk_err={max_disk_err:.3e}, max_disk_harm={max_disk_harm:.3e}), "
            f"{verified_unedited} unedited tensors storage-bit-exact, sha256={sculpted_sha[:16]}...",
            flush=True,
        )
        return manifest
    except BaseException:
        if staging_dir.exists() and (staging_dir / rp.STAGING_OWNER_FILE).is_file():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def audit_cut_cache_b5c_retention(
    *,
    base_model_dir: Path,
    cut_cache: Path,
    work_dir: Path,
    run_id: str,
    attn_dirs: dict[int, dict[str, torch.Tensor]],
    layer_alphas: dict[int, float],
    min_retained_pct: float = 90.0,
    max_target_err: float = 0.12,
    max_harm_drift: float = 0.12,
) -> dict[str, Any]:
    """Decode the run-locked `cut_cache` GPTQ 5-bit `b5c` `wo_ud` bit-exact (`cut/fit_dense.py:load_fitted`),
    bind its exact open-fd SHA-256 to `DENSE_RECEIPT.json`, and fail-closed BEFORE Stage 8 publication
    if any edited layer fails retention or harm-drift bounds.
    """
    base_ckpt = base_model_dir / CHECKPOINT_FILE
    dense_path = cut_cache / f"dense.fit-{rp.DENSE_TAG}.safetensors"
    dense_receipt_path = work_dir / "DENSE_RECEIPT.json"
    if not dense_path.is_file() or not dense_receipt_path.is_file():
        raise FileNotFoundError(f"Missing dense file or receipt before pre-export audit: {dense_path}, {dense_receipt_path}")

    dense_rec = json.loads(dense_receipt_path.read_text(encoding="utf-8"))
    if dense_rec.get("run_id") != run_id or dense_rec.get("dense_file") != dense_path.name:
        raise RuntimeError(f"DENSE_RECEIPT.json mismatch for run_id={run_id}: {dense_rec}")
    expected_dense_sha = str(dense_rec.get("sha256", ""))
    if not rp._SHA256_RE.fullmatch(expected_dense_sha):
        raise RuntimeError(f"Invalid sha256 in DENSE_RECEIPT.json: {expected_dense_sha!r}")

    # Read dense file ONCE via O_NOFOLLOW fd, verify exact SHA-256 vs DENSE_RECEIPT.json, and decode from those exact bytes!
    dense_fd = os.open(dense_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    dense_fd_unowned = True
    try:
        st_before = os.fstat(dense_fd)
        if not stat.S_ISREG(st_before.st_mode) or st_before.st_size <= 0:
            raise FileNotFoundError(f"Dense file must be a non-empty regular file: {dense_path}")
        dense_fd_unowned = False
        with os.fdopen(dense_fd, "rb") as fh:
            dense_bytes = fh.read()
    finally:
        if dense_fd_unowned:
            os.close(dense_fd)

    dense_sha_got = hashlib.sha256(dense_bytes).hexdigest()
    if dense_sha_got != expected_dense_sha:
        raise RuntimeError(
            f"Pre-export dense SHA-256 mismatch vs DENSE_RECEIPT.json: {dense_sha_got} != {expected_dense_sha}"
        )

    dense_tensors = load_safetensors_bytes(dense_bytes)
    del dense_bytes

    per_layer: dict[str, dict[str, float]] = {}
    min_ret = float("inf")
    max_ret = float("-inf")
    max_err = 0.0
    max_hdr = 0.0

    try:
        with safe_open(base_ckpt, framework="pt", device="cpu") as bsf:
            for li, alpha in sorted(layer_alphas.items()):
                w_base = bsf.get_tensor(f"{TEXT_PREFIX}layers.{li}.attn.wo_ud.weight").float()
                tname = f"layers.{li}.attn.wo_ud.weight"
                if f"{tname}.numbers" not in dense_tensors or f"{tname}.scales" not in dense_tensors:
                    raise RuntimeError(f"Exported dense bytes missing b5c keys for {tname}")
                nums = dense_tensors[f"{tname}.numbers"]
                scs = dense_tensors[f"{tname}.scales"].float()
                w_q = (nums.float().unflatten(-1, (scs.shape[-1], -1)) * scs.unsqueeze(-1)).reshape(nums.shape)
                if w_q.shape != w_base.shape or not bool(torch.isfinite(w_q).all().item()):
                    raise RuntimeError(f"Invalid decoded b5c wo_ud at L{li}")

                rec = attn_dirs[li]
                u = torch.stack([rec["u_orth"], rec["u_bias"]], dim=1).float()
                h = rec["h_hat"].float()
                old_u = u.T @ w_base
                old_h = h @ w_base
                old_u_norm = float(old_u.norm().item())
                old_h_norm = float(old_h.norm().item())
                want_u = (1.0 - float(alpha)) * old_u
                delta_want = -float(alpha) * old_u
                delta_got = (u.T @ w_q) - old_u
                ret_pct = 100.0 * float((delta_got * delta_want).sum().item() / (delta_want.square().sum().item() + 1e-12))
                t_err = float((u.T @ w_q - want_u).norm().item() / old_u_norm)
                h_dr = float((h @ w_q - old_h).norm().item() / old_h_norm)
                if not (math.isfinite(ret_pct) and math.isfinite(t_err) and math.isfinite(h_dr)):
                    raise RuntimeError(f"Non-finite pre-export b5c audit metric at L{li}")

                min_ret = min(min_ret, ret_pct)
                max_ret = max(max_ret, ret_pct)
                max_err = max(max_err, t_err)
                max_hdr = max(max_hdr, h_dr)
                per_layer[f"L{li}"] = {
                    "alpha": float(alpha),
                    "retained_pct": round(ret_pct, 2),
                    "target_err": round(t_err, 5),
                    "harm_drift": round(h_dr, 5),
                }
    finally:
        del dense_tensors
        gc.collect()

    passed = (min_ret >= min_retained_pct) and (max_err <= max_target_err) and (max_hdr <= max_harm_drift)
    report = {
        "dense_file": dense_path.name,
        "dense_sha256": expected_dense_sha,
        "layers_audited": len(layer_alphas),
        "min_retained_pct": round(min_ret, 2),
        "max_retained_pct": round(max_ret, 2),
        "max_target_err": round(max_err, 5),
        "max_harm_drift": round(max_hdr, 5),
        "thresholds": {
            "min_retained_pct": min_retained_pct,
            "max_target_err": max_target_err,
            "max_harm_drift": max_harm_drift,
        },
        "passed": passed,
        "per_layer": per_layer,
    }
    if not passed:
        raise RuntimeError(
            f"Pre-export GPTQ b5c retention gate FAILED (Stage 8 export blocked): "
            f"min_ret={min_ret:.2f}%, max_err={max_err:.4f}, max_harm={max_hdr:.4f}"
        )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = rp.build_arg_parser()
    ap.description = "Sculpted continuous-BF16 -> standalone public v945-bw-b5c Trellis + Dense b5c refit runner."
    ap.set_defaults(model_revision=PINNED_MODEL_REV_DEFAULT)
    ap.add_argument(
        "--sculpt-basis",
        type=Path,
        required=True,
        help=f"Path to pinned teacher_sculptor_basis_L6_L23.pt (enforced SHA-256 {EXPECTED_TEACHER_SCULPTOR_BASIS_SHA256[:16]}...)",
    )
    ap.add_argument(
        "--sculpted-model-dir",
        type=Path,
        required=True,
        help="Separate directory to materialize the sculpted continuous-BF16 checkpoint (must not overlap --model-dir)",
    )
    ap.add_argument("--loop-alpha", type=float, default=0.5, help="Gram-Schmidt wo_ud alpha on 3x loop L6..L17 (default 0.5)")
    ap.add_argument("--coda-alpha", type=float, default=1.0, help="Gram-Schmidt wo_ud alpha on Coda L18..L23 (default 1.0)")
    ap.add_argument(
        "--audit-out",
        type=Path,
        required=True,
        help="Fresh non-existent JSON path in a dedicated dir outside all protected roots (0o600 via verified dir_fd)",
    )
    return ap


def run_sculpted_refit_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    os.umask(0o077)
    t_start = time.time()

    if not rp.is_pinned_sha(args.model_revision):
        raise ValueError(f"--model-revision must be a pinned 40-char HF commit SHA, got {args.model_revision!r}")
    layer_alphas = build_layer_alphas(args.loop_alpha, args.coda_alpha)

    data_dir = args.data_dir.resolve()
    work_root = args.work_dir.resolve()
    base_model_dir = args.model_dir.resolve()
    sculpted_model_dir = args.sculpted_model_dir.resolve()
    export_dir_arg = args.export_dir.resolve() if args.export_dir is not None else None
    audit_parent = args.audit_out.parent.resolve()
    audit_filename = args.audit_out.name

    _assert_no_symlinks_in_path(args.audit_out.parent)
    if args.audit_out.exists() or args.audit_out.is_symlink():
        raise FileExistsError(f"--audit-out must be a fresh non-existent path: {args.audit_out}")

    stages = list(rp.ALL_STAGES) if args.stages == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in rp.ALL_STAGES]
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}; valid: {list(rp.ALL_STAGES)}")

    rp.validate_score_thresholds(args.max_raw_kl, args.min_raw_agree, split_tag="raw")
    rp.validate_score_thresholds(args.max_replies_kl, args.min_replies_agree, split_tag="replies")

    named_roots = [
        ("data_dir", data_dir),
        ("work_dir", work_root),
        ("base_model_dir", base_model_dir),
        ("sculpted_model_dir", sculpted_model_dir),
        ("trellis_root", rp.TRELLIS_ROOT),
        ("audit_dir", audit_parent),
    ]
    if export_dir_arg is not None:
        named_roots.append(("export_dir", export_dir_arg))
    _assert_paths_disjoint(named_roots)

    # 0A. Verify 100%-public data receipt & export-dir safety BEFORE any download or GPU spend
    _, receipt_sha, ids_sha256 = rp.verify_public_data_receipt(
        data_dir, allow_local_receipt_paths=args.allow_local_receipt_paths
    )
    if export_dir_arg is not None:
        rp.validate_export_dir_safety(
            export_dir_arg,
            protected_roots=[data_dir, base_model_dir, sculpted_model_dir, work_root, rp.TRELLIS_ROOT, audit_parent],
            model_repo=args.model_repo,
        )

    # 0B. Cumulative disk preflight (includes BOTH base 22 GB + sculpted 22 GB + work + export!)
    if not args.skip_disk_check:
        disk_checks = rp.estimate_stage_disk_requirements(
            stages=stages,
            model_dir=base_model_dir,
            work_root=work_root,
            export_dir=export_dir_arg,
            allow_offline=args.allow_offline,
            model_repo=args.model_repo,
            model_revision=args.model_revision,
            min_work_floor_gb=args.min_free_disk_gb,
        )
        disk_checks.append((sculpted_model_dir, 22.0))
        rp.check_disk_preflight(disk_checks)

    # Hold verified audit directory handle anchored to the exact disjoint `audit_parent` via component-by-component dir_fd traversal!
    audit_dir_fd = _open_verified_dir_fd(audit_parent)
    try:
        # 0C. Lock base_model_dir AND sculpted_model_dir for the entire run
        base_lock = base_model_dir.parent / f".{base_model_dir.name}.model.lock"
        sculpt_lock = sculpted_model_dir.parent / f".{sculpted_model_dir.name}.model.lock"
        with rp.acquire_file_lock(base_lock, shared=False), rp.acquire_file_lock(sculpt_lock, shared=False):
            base_model_meta = rp.resolve_and_stage_model(
                base_model_dir,
                model_repo=args.model_repo,
                model_revision=args.model_revision,
                allow_offline=args.allow_offline,
            )
            config = read_text_config(base_model_dir)
            num_layers, num_experts = rp.assert_inkling2_architecture(config)

            basis_sha256, attn_dirs = load_and_verify_basis(
                args.sculpt_basis,
                hidden_size=config.hidden_size,
                active_layers=layer_alphas,
            )

            sculpt_manifest = build_or_verify_sculpted_bf16_checkpoint(
                base_model_dir=base_model_dir,
                sculpted_model_dir=sculpted_model_dir,
                base_model_meta=base_model_meta,
                config=config,
                basis_name=args.sculpt_basis.name,
                basis_sha256=basis_sha256,
                attn_dirs=attn_dirs,
                layer_alphas=layer_alphas,
                loop_alpha=args.loop_alpha,
                coda_alpha=args.coda_alpha,
            )

            # Re-verify live sculpted config.json matches base config_sha256 before handing to refit stages!
            sculpted_cfg_sha = rp.sha256_file(sculpted_model_dir / "config.json")
            if sculpted_cfg_sha != str(base_model_meta["config_sha256"]):
                raise RuntimeError(
                    f"Live sculpted config.json SHA-256 mismatch vs base: {sculpted_cfg_sha} != {base_model_meta['config_sha256']}"
                )

            resolved_model_sha = str(base_model_meta["resolved_model_sha"])
            sculpted_ckpt_sha = str(sculpt_manifest["sculpted_checkpoint_sha256"])

            sculpted_model_meta = {
                **base_model_meta,
                "base_checkpoint_sha256": base_model_meta["checkpoint_sha256"],
                "checkpoint_sha256": sculpted_ckpt_sha,
                "checkpoint_size": sculpt_manifest["sculpted_checkpoint_size"],
                "sculpt": {
                    "preset": sculpt_manifest["preset"],
                    "basis_file": sculpt_manifest["basis_file"],
                    "basis_sha256": sculpt_manifest["basis_sha256"],
                    "loop_alpha": sculpt_manifest["loop_alpha"],
                    "coda_alpha": sculpt_manifest["coda_alpha"],
                    "layers_edited": sculpt_manifest["layers_edited"],
                    "max_target_err_fp32": sculpt_manifest["max_target_err_fp32"],
                    "max_harm_dir_drift_fp32": sculpt_manifest["max_harm_dir_drift_fp32"],
                    "max_target_err_bf16_disk": sculpt_manifest["max_target_err_bf16_disk"],
                    "max_harm_dir_drift_bf16_disk": sculpt_manifest["max_harm_dir_drift_bf16_disk"],
                },
            }
            if rp._find_local_paths_in_json(sculpted_model_meta):
                raise RuntimeError(
                    f"Unexpected local path in sculpted_model_meta: {rp._find_local_paths_in_json(sculpted_model_meta)[:3]}"
                )

            run_id = rp.compute_run_id(
                model_repo=args.model_repo,
                resolved_model_sha=resolved_model_sha,
                checkpoint_sha256=sculpted_ckpt_sha,
                receipt_sha256=receipt_sha,
                ids_sha256=ids_sha256,
                target_expert_gb=args.target_expert_gb,
                bw_weight=args.bw_weight,
            )
            run_root = work_root / "runs" / run_id
            cut_cache = run_root / "cut-cache"
            cut_results = run_root / "cut-results"
            work_dir = run_root / "work"
            default_export_dir = run_root / "export" / f"fit-{rp.EXPERT_TAG}-b5c"
            export_dir = export_dir_arg if export_dir_arg is not None else default_export_dir

            common_stage_kwargs = dict(
                args=args,
                data_dir=data_dir,
                model_dir=sculpted_model_dir,
                run_root=run_root,
                cut_cache=cut_cache,
                cut_results=cut_results,
                work_dir=work_dir,
                export_dir=export_dir,
                cal_ids=data_dir / "public_long1_cal.ids",
                probe_ids=data_dir / "public_probe.ids",
                held_raw_ids=data_dir / "public_held1_raw.ids",
                held_rep_ids=data_dir / "public_held1_replies.ids",
                receipt_sha=receipt_sha,
                ids_sha256=ids_sha256,
                model_meta=sculpted_model_meta,
                resolved_model_sha=resolved_model_sha,
                checkpoint_sha256=sculpted_ckpt_sha,
                config=config,
                num_layers=num_layers,
                num_experts=num_experts,
                run_id=run_id,
                t_start=t_start,
            )

            want_export = ("export" in stages) and (not args.skip_export)
            pre_export_stages = [s for s in stages if s != "export"]
            pre_export_b5c_audit: dict[str, Any] | None = None

            with rp.acquire_run_lock(run_root):
                refit_result: dict[str, Any] = {}
                if pre_export_stages:
                    refit_result = rp._run_locked_refit_stages(stages=pre_export_stages, **common_stage_kwargs)

                # Run GPTQ 5-bit b5c retention gate BEFORE Stage 8 publication (still inside run_lock)!
                if want_export or ("dense" in pre_export_stages):
                    print("[Audit] Running pre-export GPTQ 5-bit b5c retention gate on cut_cache dense file...", flush=True)
                    pre_export_b5c_audit = audit_cut_cache_b5c_retention(
                        base_model_dir=base_model_dir,
                        cut_cache=cut_cache,
                        work_dir=work_dir,
                        run_id=run_id,
                        attn_dirs=attn_dirs,
                        layer_alphas=layer_alphas,
                    )
                    print(
                        f"[Audit] PASS GPTQ 5-bit b5c retention gate: min={pre_export_b5c_audit['min_retained_pct']:.2f}%, "
                        f"max={pre_export_b5c_audit['max_retained_pct']:.2f}%, "
                        f"max_err={pre_export_b5c_audit['max_target_err']:.4f}, "
                        f"max_harm={pre_export_b5c_audit['max_harm_drift']:.4f}",
                        flush=True,
                    )

                if want_export:
                    export_res = rp._run_locked_refit_stages(stages=["export"], **common_stage_kwargs)
                    # Stage 8 re-verifies dense receipt & staged_quant_digest == quant_digest before atomic publish.
                    # Merge scores cleanly (pre_export_stages had score_verdicts; export_res["export"]["scores"] has verified splits).
                    refit_result = {
                        **refit_result,
                        "run_id": export_res["run_id"],
                        "resolved_model_sha": export_res["resolved_model_sha"],
                        "stages": stages,
                        "wall_seconds": export_res["wall_seconds"],
                        "export": export_res["export"],
                    }

        full_report = {
            "schema": "public_v945_bw_b5c_sculpted_refit_audit.v1",
            "stages_requested": stages,
            "sculpt_manifest": sculpt_manifest,
            "refit_result": refit_result,
            "pre_export_b5c_retention_audit": pre_export_b5c_audit,
            "total_wall_seconds": round(time.time() - t_start, 1),
        }
        _write_text_exclusive_dirfd_0600(audit_dir_fd, audit_filename, json.dumps(full_report, indent=2) + "\n")
        print(f"[Audit] Wrote sculpted refit audit -> {args.audit_out}", flush=True)
        return full_report
    finally:
        os.close(audit_dir_fd)


def main() -> None:
    args = build_arg_parser().parse_args()
    result = run_sculpted_refit_pipeline(args)
    print("\n=== SCULPTED PUBLIC v945-bw-b5c REFIT SUMMARY ===", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

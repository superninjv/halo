#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Thin Modal 1x H100 wrapper calling standalone Astra-GO `posttrain/trellis/refit_public_v945.py` on local NVMe.

Runs all heavy I/O (19.5 GB checkpoint reads, 40.8 GB expert Hessian moments, 42 GB uniform banks)
on local ephemeral NVMe (`/tmp/refit_nvme`, ~5 GB/s) instead of remote Modal FUSE `/vol`, using
160 GB host RAM + `--resident` Stage 2 stats + `--super-batch-tokens 2000000`.
Uses a `try ... finally` block so durable `/tmp/refit_nvme/work` artifacts (on any failure/gate
trip) and the verified 9.5 GB export bundle (on success) ALWAYS persist and `vol.commit()` back
to Modal Volume `synhalo-public-v945`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

import re

TRELLIS_DIR = Path(__file__).resolve().parent
REQUIRED_UPLOAD_FILES = (
    "public_long1_cal.ids",
    "public_probe.ids",
    "public_probe.jsonl",
    "public_held1_raw.ids",
    "public_held1_replies.ids",
    "DATASET_PROVENANCE_RECEIPT.json",
)
_SHA256SUMS_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def _import_refit():
    for candidate in (Path("/workspace/trellis"), TRELLIS_DIR):
        if (candidate / "refit_public_v945.py").is_file():
            s = str(candidate)
            if s not in sys.path:
                sys.path.insert(0, s)
            break
    import refit_public_v945 as refit

    return refit


def _is_ephemeral_name(name: str) -> bool:
    return (
        name == ".refit.lock"
        or name == ".refit_staging_owner"
        or name.endswith(".lock")
        or name.endswith(".partial")
        or ".staging-" in name
        or ".old-" in name
        or ".sync-" in name
        or ".tmp." in name
        or name.endswith(".tmp")
    )


def _assert_no_symlink_path(root: Path, rel: Path | None = None) -> None:
    for anc in (root, *root.parents):
        if anc.is_symlink():
            raise ValueError(f"Refusing to traverse symlinked root or ancestor: {anc} (for {root})")
    if rel is None:
        return
    cur = root
    for part in rel.parts:
        if part in ("", ".", ".."):
            raise ValueError(f"Unsafe relative path component {part!r} in {rel}")
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing to write through or overwrite symlink: {cur}")


def _is_lightweight_rel_path(rel_f: Path) -> bool:
    parts = rel_f.parts
    fname = rel_f.name
    return (
        ("work" in parts)
        or ("cut-results" in parts and fname.endswith(".json"))
        or (
            "cut-cache" in parts
            and (
                fname == "TABLES_MANIFEST.json"
                or (fname.startswith("trellis-table-") and fname.endswith(".safetensors"))
            )
        )
    )


def _sync_tree_atomic(
    src_root: Path,
    dst_root: Path,
    *,
    only_lightweight: bool = False,
    prune_missing: bool = False,
) -> tuple[int, int]:
    """Copy durable real files from `src_root` into `dst_root` via atomic `.sync-*.tmp` renames.

    Skips symlinks and transient lock/partial/staging/old/tmp paths, rejects symlinked ancestors
    above/inside `dst_root` and symlinked temp targets, and when `prune_missing=True` prunes removed
    files BEFORE copying new/updated payloads so invalidated receipts/reports are removed even if a
    later large copy fails. Returns `(files_copied, total_bytes)`.
    """
    if not src_root.is_dir():
        return 0, 0
    _assert_no_symlink_path(src_root)
    _assert_no_symlink_path(dst_root)

    # Pass 1: enumerate all durable source files up front.
    plan: list[tuple[Path, Path]] = []
    kept_rel: set[Path] = set()

    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames if not _is_ephemeral_name(d) and not (cur / d).is_symlink()
        )
        rel_dir = cur.relative_to(src_root)
        for fname in sorted(filenames):
            if _is_ephemeral_name(fname):
                continue
            src_f = cur / fname
            if src_f.is_symlink() or not src_f.is_file():
                continue
            rel_f = rel_dir / fname
            if only_lightweight and not _is_lightweight_rel_path(rel_f):
                continue
            plan.append((src_f, rel_f))
            kept_rel.add(rel_f)

    # Pass 2: prune ALL removed durable files across dst_root FIRST so an invalidated receipt or
    # deleted run directory cannot survive a mid-sync copy error or resurrect on next startup.
    if prune_missing and dst_root.is_dir():
        _assert_no_symlink_path(dst_root)
        for dirpath, dirnames, filenames in os.walk(dst_root, topdown=False, followlinks=False):
            cur = Path(dirpath)
            rel_dir = cur.relative_to(dst_root)
            for fname in filenames:
                if _is_ephemeral_name(fname):
                    continue
                rel_f = rel_dir / fname
                if rel_f not in kept_rel:
                    target = cur / fname
                    if target.is_symlink():
                        raise ValueError(f"Refusing to unlink symlink during prune: {target}")
                    target.unlink()
            for dname in dirnames:
                sub = cur / dname
                if not sub.is_symlink() and sub.is_dir() and not any(sub.iterdir()):
                    sub.rmdir()

    # Pass 3: copy each planned regular file via symlink-checked atomic temp rename.
    files_copied = 0
    total_bytes = 0
    pid = os.getpid()
    for src_f, rel_f in plan:
        _assert_no_symlink_path(dst_root, rel_f)
        dst_f = dst_root / rel_f
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        _assert_no_symlink_path(dst_root, rel_f)
        tmp_f = dst_f.with_name(f".{dst_f.name}.sync-{pid}.tmp")
        if tmp_f.is_symlink():
            raise ValueError(f"Refusing to write through symlinked temp path: {tmp_f}")
        try:
            shutil.copy2(src_f, tmp_f)
            os.replace(tmp_f, dst_f)
        except BaseException:
            if tmp_f.exists() and not tmp_f.is_symlink():
                try:
                    tmp_f.unlink()
                except OSError:
                    pass
            raise
        files_copied += 1
        total_bytes += src_f.stat().st_size

    return files_copied, total_bytes


def _parse_and_verify_export_bundle(
    src_export: Path, *, expected_bundle_name: str, model_repo: str
) -> tuple[dict[str, str], str]:
    """Verify `src_export` has zero symlinks, valid ownership summary, and 100% live SHA256SUMS match.

    Returns `(expected_hashes, sha256sums_file_digest)` so staging verification binds directly to the
    originally verified manifest digests rather than re-reading mutable source payloads.
    """
    refit = _import_refit()
    if not src_export.is_dir() or src_export.is_symlink():
        raise RuntimeError(f"Export source is not a real directory: {src_export}")
    if not refit._is_owned_export_dir(
        src_export, expected_bundle_name=expected_bundle_name, model_repo=model_repo
    ):
        raise RuntimeError(
            f"Refusing to publish export bundle without valid runner-owned REFIT_SUMMARY.json "
            f"(expected bundle_name={expected_bundle_name!r}, model_repo={model_repo!r}): {src_export}"
        )
    sums_path = src_export / "SHA256SUMS"
    if not sums_path.is_file() or sums_path.is_symlink():
        raise RuntimeError(f"Refusing to publish export bundle missing real SHA256SUMS: {src_export}")

    sums_bytes = sums_path.read_bytes()
    sums_sha256 = hashlib.sha256(sums_bytes).hexdigest()
    expected_hashes: dict[str, str] = {}
    for line_no, raw in enumerate(sums_bytes.decode("utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        m = _SHA256SUMS_LINE_RE.match(raw)
        if not m:
            raise RuntimeError(f"Malformed SHA256SUMS line {line_no} in {sums_path}: {raw!r}")
        digest, rel_name = m.group(1), m.group(2)
        if "/" in rel_name or "\\" in rel_name or rel_name in (".", "..", "SHA256SUMS"):
            raise RuntimeError(f"Unsafe or unexpected filename in SHA256SUMS: {rel_name!r}")
        if rel_name in expected_hashes:
            raise RuntimeError(f"Duplicate filename in SHA256SUMS: {rel_name!r}")
        expected_hashes[rel_name] = digest
    if "REFIT_SUMMARY.json" not in expected_hashes:
        raise RuntimeError(f"SHA256SUMS missing REFIT_SUMMARY.json in {src_export}")

    # Verify every entry in src_export is a real regular file accounted for in SHA256SUMS (zero symlinks/extras).
    present_files: set[str] = set()
    for entry in sorted(src_export.iterdir()):
        if entry.is_symlink():
            raise RuntimeError(f"Refusing to publish export bundle containing symlink: {entry}")
        if not entry.is_file():
            raise RuntimeError(f"Refusing to publish export bundle containing non-file entry: {entry}")
        if entry.name != "SHA256SUMS":
            present_files.add(entry.name)
    if present_files != set(expected_hashes.keys()):
        extra = sorted(present_files - set(expected_hashes.keys()))
        missing = sorted(set(expected_hashes.keys()) - present_files)
        raise RuntimeError(
            f"Export bundle files do not match SHA256SUMS in {src_export}: extra={extra}, missing={missing}"
        )
    for rel_name, want_sha in sorted(expected_hashes.items()):
        got_sha = refit.sha256_file(src_export / rel_name)
        if got_sha != want_sha:
            raise RuntimeError(f"SHA256SUMS mismatch for {src_export / rel_name}: {got_sha} != {want_sha}")
    return expected_hashes, sums_sha256


def _replace_export_dir_safely(
    src_export: Path,
    dst_export: Path,
    *,
    model_repo: str | None = None,
) -> None:
    """Publish a verified export bundle to `dst_export` using runner ownership checks & crash-recoverable swap."""
    refit = _import_refit()
    repo = model_repo or refit.MODEL_REPO_DEFAULT
    _assert_no_symlink_path(dst_export)

    own_check = lambda p: refit._is_owned_export_dir(
        p, expected_bundle_name=dst_export.name, model_repo=repo
    )
    dst_export.parent.mkdir(parents=True, exist_ok=True)
    # Recover any prior interrupted swap on /vol/export before checking destination ownership.
    refit._recover_interrupted_dir(dst_export, marker_file="REFIT_SUMMARY.json", ownership_check=own_check)
    if dst_export.exists() and any(dst_export.iterdir()) and not own_check(dst_export):
        raise RuntimeError(f"Refusing to overwrite non-empty unowned export destination: {dst_export}")

    expected_hashes, sums_sha256 = _parse_and_verify_export_bundle(
        src_export, expected_bundle_name=dst_export.name, model_repo=repo
    )
    staging_export = dst_export.with_name(f".{dst_export.name}.staging-{os.getpid()}-{time.time_ns()}")
    if staging_export.exists():
        raise RuntimeError(f"Staging export path already exists: {staging_export}")
    staging_export.mkdir(parents=True, exist_ok=False)
    refit.atomic_write_text(staging_export / refit.STAGING_OWNER_FILE, f"pid={os.getpid()}\n")
    try:
        for rel_name in [*sorted(expected_hashes.keys()), "SHA256SUMS"]:
            shutil.copy2(src_export / rel_name, staging_export / rel_name)
        # Re-verify BOTH staged SHA256SUMS and every staged payload against the originally verified manifest digests!
        if refit.sha256_file(staging_export / "SHA256SUMS") != sums_sha256:
            raise RuntimeError(f"Staged SHA256SUMS digest mismatch in {staging_export}")
        for rel_name, want_sha in sorted(expected_hashes.items()):
            got_sha = refit.sha256_file(staging_export / rel_name)
            if got_sha != want_sha:
                raise RuntimeError(
                    f"Staged export payload digest mismatch for {rel_name}: {got_sha} != {want_sha}"
                )
        refit._replace_dir_recoverably(staging_export, dst_export, existing_ownership_check=own_check)
    except BaseException:
        if staging_export.exists():
            shutil.rmtree(staging_export, ignore_errors=True)
        raise


app = modal.App("synhalo-public-v945-refit")
vol = modal.Volume.from_name("synhalo-public-v945", create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "triton==3.1.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0,<2.3.0",
        "huggingface_hub>=0.26.0",
        "hf_transfer>=0.1.8",
    )
    .add_local_file(
        str(TRELLIS_DIR / "refit_public_v945.py"),
        remote_path="/workspace/trellis/refit_public_v945.py",
    )
    .add_local_dir(
        str(TRELLIS_DIR / "cut"),
        remote_path="/workspace/trellis/cut",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        str(TRELLIS_DIR / "reference"),
        remote_path="/workspace/trellis/reference",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
)


@app.function(
    image=image,
    gpu="H100",
    memory=163840,  # 160 GB host RAM -> fits 2.0M-token super-batches + 40.8 GB in-RAM moments
    timeout=14400,
    volumes={"/vol": vol},
)
def run_refit_on_h100(
    dataset_name: str = "public_long1_v3",
    model_revision: str = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    stages: str = "all",
    positions_at_once: int = 16384,
    super_batch_tokens: int = 2000000,
    no_resident_stats: bool = False,
) -> dict:
    t0 = time.time()
    nvme_root = Path("/tmp/refit_nvme")
    _assert_no_symlink_path(nvme_root)
    nvme_root.mkdir(parents=True, exist_ok=True)
    free_nvme_gb = shutil.disk_usage(nvme_root).free / 1e9
    mem_avail_gb = 0.0
    for ln in Path("/proc/meminfo").read_text().splitlines():
        if ln.startswith("MemAvailable:"):
            mem_avail_gb = int(ln.split()[1]) / 1e6
    print(f"[Modal NVMe] /tmp free={free_nvme_gb:.1f} GB, RAM avail={mem_avail_gb:.1f} GB", flush=True)

    # Resolve the Modal Volume v2 mount point once (`/vol` itself is a Modal runtime symlink to `/__modal/volumes/...`)
    # so strict ancestor-symlink checks still reject any untrusted symlink inside the volume!
    vol_root = Path("/vol").resolve()
    # Use local NVMe when >=180 GB free (avoids remote Modal FUSE latency on heavy I/O).
    use_nvme = free_nvme_gb >= 180.0
    vol_model = vol_root / "models" / "Inkling-2-Mini"
    vol_work = vol_root / "work"
    vol_export = vol_root / "export" / f"fit-{dataset_name}-v945-bw-b5c"

    requested_stages = {s.strip() for s in stages.split(",") if s.strip()}
    export_requested = ("all" in requested_stages) or ("export" in requested_stages)

    if use_nvme:
        data_dir = nvme_root / "data" / dataset_name
        model_dir = nvme_root / "models" / "Inkling-2-Mini"
        work_dir = nvme_root / "work"
        export_dir = nvme_root / "export" / f"fit-{dataset_name}-v945-bw-b5c"
        # Clear any stale local NVMe work/export state from a reused container before restoring from /vol.
        for stale in (work_dir, export_dir):
            if stale.exists():
                shutil.rmtree(stale)
        for d in (data_dir, model_dir, work_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Stage 5 verified data files + cached model + any persisted prior run state from /vol -> NVMe.
        t_st = time.time()
        vol_data = vol_root / "data" / dataset_name
        for fname in REQUIRED_UPLOAD_FILES:
            shutil.copy2(vol_data / fname, data_dir / fname)
        if (vol_model / "model-00001-of-00001.safetensors").is_file() and (vol_model / "HF_SNAPSHOT_MANIFEST.json").is_file():
            for src in vol_model.iterdir():
                if src.is_file() and not src.is_symlink() and not _is_ephemeral_name(src.name):
                    shutil.copy2(src, model_dir / src.name)
            allow_offline = True
        else:
            allow_offline = False

        # Restore any previously persisted durable run artifacts (tables/stats/banks/RD/reports) for instant resume!
        restored_files, restored_bytes = _sync_tree_atomic(
            vol_work / "runs", work_dir / "runs", only_lightweight=False, prune_missing=False
        )
        print(
            f"[Modal NVMe] Staged model + data + {restored_files} prior work files "
            f"({restored_bytes / 1e9:.2f} GB) in {time.time() - t_st:.1f}s (offline={allow_offline})",
            flush=True,
        )
    else:
        print(f"[Modal NVMe] Only {free_nvme_gb:.1f} GB free on /tmp (<180 GB); falling back to /vol directly", flush=True)
        data_dir = vol_root / "data" / dataset_name
        model_dir = vol_model
        work_dir = vol_work
        export_dir = vol_export
        allow_offline = (model_dir / "HF_SNAPSHOT_MANIFEST.json").is_file()

    cmd = [
        sys.executable,
        "/workspace/trellis/refit_public_v945.py",
        "--data-dir",
        str(data_dir),
        "--work-dir",
        str(work_dir),
        "--model-dir",
        str(model_dir),
        "--export-dir",
        str(export_dir),
        "--model-revision",
        model_revision,
        "--stages",
        stages,
        "--positions-at-once",
        str(positions_at_once),
        "--super-batch-tokens",
        str(super_batch_tokens),
    ]
    if allow_offline:
        cmd.append("--allow-offline")
    if no_resident_stats:
        cmd.append("--no-resident-stats")

    env = os.environ.copy()
    env["PYTHONPATH"] = "/workspace/trellis"
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    print(f"\n>>> RUNNING REFIT: {' '.join(cmd)}", flush=True)

    rc: int | None = None
    export_synced_this_run = False
    primary_exc: BaseException | None = None
    try:
        proc = subprocess.run(cmd, env=env, cwd="/workspace/trellis")
        rc = proc.returncode
        if rc != 0:
            raise RuntimeError(f"refit_public_v945.py failed (rc={rc})")

        # Publish verified export bundle (9.5 GB) ONLY when export was explicitly requested in this run!
        if export_requested:
            if not export_dir.is_dir():
                raise RuntimeError(f"Export stage succeeded (rc=0) but export_dir is missing: {export_dir}")
            if use_nvme:
                t_cp = time.time()
                _replace_export_dir_safely(export_dir, vol_export)
                export_synced_this_run = True
                print(f"[Modal NVMe] Synced verified export bundle -> {vol_export} in {time.time() - t_cp:.1f}s", flush=True)
            else:
                export_synced_this_run = True
    except BaseException as exc:
        primary_exc = exc
        raise
    finally:
        # Run model sync, work sync (with deletion propagation), and vol.commit() in ISOLATED blocks
        # so a failure in one NEVER skips work sync or vol.commit(), and NEVER masks primary_exc!
        cleanup_errors: list[Exception] = []
        if use_nvme:
            try:
                if not allow_offline and (model_dir / "HF_SNAPSHOT_MANIFEST.json").is_file():
                    m_files, m_bytes = _sync_tree_atomic(model_dir, vol_model, only_lightweight=False, prune_missing=False)
                    print(
                        f"[Modal NVMe finally] Persisted downloaded model ({m_files} files, {m_bytes / 1e9:.2f} GB) -> {vol_model}",
                        flush=True,
                    )
            except Exception as exc:
                cleanup_errors.append(exc)
                print(f"[Modal NVMe finally] WARNING: model sync failed: {exc}", file=sys.stderr, flush=True)
            try:
                t_sync = time.time()
                lightweight = rc == 0 and export_synced_this_run
                w_files, w_bytes = _sync_tree_atomic(
                    work_dir / "runs",
                    vol_work / "runs",
                    only_lightweight=lightweight,
                    prune_missing=True,
                )
                mode = "lightweight receipts/tables" if lightweight else "FULL durable work state (for resume)"
                print(
                    f"[Modal NVMe finally] Synced {mode} ({w_files} files, {w_bytes / 1e9:.2f} GB) "
                    f"-> {vol_work / 'runs'} in {time.time() - t_sync:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                cleanup_errors.append(exc)
                print(f"[Modal NVMe finally] WARNING: work sync failed: {exc}", file=sys.stderr, flush=True)
        try:
            vol.commit()
            print("[Modal NVMe finally] vol.commit() complete.", flush=True)
        except Exception as exc:
            cleanup_errors.append(exc)
            print(f"[Modal NVMe finally] WARNING: vol.commit() failed: {exc}", file=sys.stderr, flush=True)
        if primary_exc is None and cleanup_errors:
            raise cleanup_errors[0]

    summary: dict | None = None
    if export_requested:
        summary_path = vol_export / "REFIT_SUMMARY.json"
        if not summary_path.is_file():
            raise RuntimeError(f"Expected REFIT_SUMMARY.json missing after export: {summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "wall_seconds": round(time.time() - t0, 1),
        "used_nvme": use_nvme,
        "stages": stages,
        "export_published": export_synced_this_run,
        "super_batch_tokens": super_batch_tokens,
        "vol_export": str(Path("/vol") / vol_export.relative_to(vol_root)) if export_requested else None,
        "summary": summary,
    }


@app.local_entrypoint()
def main(
    data_dir: str = "/home/jack/projects/halocompetition/public_data/public_long1_v3",
    dataset_name: str = "public_long1_v3",
    model_revision: str = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    stages: str = "all",
    positions_at_once: int = 16384,
    super_batch_tokens: int = 2000000,
    no_resident_stats: bool = False,
    skip_upload: bool = False,
) -> None:
    dpath = Path(data_dir).resolve()
    dname = dataset_name or dpath.name
    if not skip_upload:
        sys.path.insert(0, str(TRELLIS_DIR))
        import refit_public_v945 as refit

        refit.verify_public_data_receipt(dpath)
        print(f"[Modal] Uploading 5 verified public files from {dpath} -> vol://synhalo-public-v945/data/{dname}/", flush=True)
        with vol.batch_upload(force=True) as batch:
            for fname in REQUIRED_UPLOAD_FILES:
                batch.put_file(str(dpath / fname), f"/data/{dname}/{fname}")

    res = run_refit_on_h100.remote(
        dataset_name=dname,
        model_revision=model_revision,
        stages=stages,
        positions_at_once=positions_at_once,
        super_batch_tokens=super_batch_tokens,
        no_resident_stats=no_resident_stats,
    )
    print("\n=== MODAL H100 PUBLIC v945-bw-b5c REFIT COMPLETE ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)

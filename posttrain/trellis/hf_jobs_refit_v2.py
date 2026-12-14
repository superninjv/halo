#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""HF Jobs 1x RTX PRO 6000 (96 GB SM120) launcher for standalone `refit_v2` quantization.

Packages exact local `trellis/` + `refit_public_v945_sculpted.py`, `public_long1_v3`, and
pinned `teacher_sculptor_basis_L6_L23.pt` into a private HF Storage Bucket, launches a
non-interruptible `rtx-pro-6000` (96 GB VRAM, 256 GB RAM, 475 GB local NVMe) HF Job on
local NVMe `/tmp/refit_nvme`, runs both `<= 9.45 GB` (max-quality) and `<= 9.05 GB`
(max-speed, reusing Stages 0-5 & eval-cache) cuts, and persists verified exports + receipts
+ diagnostics to `/outputs/runs/<run_tag>/` inside the private HF Storage Bucket.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tarfile
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, Volume, run_job

os.umask(0o077)

TRELLIS_DIR = Path(__file__).resolve().parent
POSTTRAIN_DIR = TRELLIS_DIR.parent
REPO_ROOT = POSTTRAIN_DIR.parent.parent
DEFAULT_SECRETS_FILE: Path | None = (
    Path(os.environ["SECRETS_FILE"]) if os.environ.get("SECRETS_FILE") else None
)
DEFAULT_DATA_DIR = REPO_ROOT / "public_data" / "public_long1_v3"
DEFAULT_BASIS_FILE = POSTTRAIN_DIR / "excision" / "results_teacher_sculptor_v1" / "teacher_sculptor_basis_L6_L23.pt"
DEFAULT_BUCKET_ID = "JohnVaught/synkling-refit-v2"

# Proven SM120 Blackwell image already verified on HF Jobs rtx-pro-6000 (torch + triton + safetensors + numpy + hf_hub).
PINNED_IMAGE = (
    "vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
)
PINNED_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
PINNED_MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

FLAVOR_HOURLY_USD: dict[str, float] = {
    "rtx-pro-6000": 2.75,
    "h200": 5.00,
}
TIMEOUT_RE = re.compile(r"^(\d+)([smh])$")

REMOTE_RUNNER_SCRIPT = textwrap.dedent(r'''
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

t_job0 = time.time()


def log(msg: str) -> None:
    dt = time.time() - t_job0
    print(f"[hf-refit-v2 +{dt:7.1f}s] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(4 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sync_dir_to_bucket(src_dir: Path, dst_dir: Path, *, verify_sha: bool = True) -> dict:
    dst_dir.mkdir(parents=True, exist_ok=True)
    files_meta = {}
    total_bytes = 0
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(src_dir).as_posix()
        dst = dst_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_size = p.stat().st_size
        src_sha = sha256_file(p) if verify_sha else None
        with p.open("rb") as rf, dst.open("wb") as wf:
            shutil.copyfileobj(rf, wf, length=8 << 20)
            wf.flush()
            os.fsync(wf.fileno())
        dst_size = dst.stat().st_size
        if dst_size != src_size:
            raise RuntimeError(f"Bucket copy size mismatch for {rel}: {dst_size} != {src_size}")
        if verify_sha:
            dst_sha = sha256_file(dst)
            if dst_sha != src_sha:
                raise RuntimeError(f"Bucket copy SHA mismatch for {rel}: {dst_sha} != {src_sha}")
        files_meta[rel] = {"size": dst_size, "sha256": src_sha}
        total_bytes += dst_size
    manifest = {
        "source": str(src_dir),
        "destination": str(dst_dir),
        "file_count": len(files_meta),
        "total_bytes": total_bytes,
        "verified_sha256": verify_sha,
        "files": files_meta,
    }
    mf_path = dst_dir / "BUCKET_SYNC_MANIFEST.json"
    mf_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def collect_diagnostics(work_root: Path, diag_dst: Path) -> None:
    diag_dst.mkdir(parents=True, exist_ok=True)
    patterns = (
        "**/*RECEIPT*.json",
        "**/*SUMMARY*.json",
        "**/*AUDIT*.json",
        "**/arm_selection.json",
        "**/rd_exact_report.json",
        "**/bits_exact_v2.json",
        "**/refine_scale_report.json",
        "**/choice_polish_report.json",
        "**/joint_scales_report.json",
        "**/cut-results/*.json",
        "**/sens_*.json",
    )
    copied = 0
    seen = set()
    for pat in patterns:
        for p in sorted(work_root.glob(pat)):
            if not p.is_file() or p in seen:
                continue
            seen.add(p)
            rel = p.relative_to(work_root)
            dst = diag_dst / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            copied += 1
    log(f"Synced {copied} lightweight diagnostic/receipt JSONs to {diag_dst}")


def main() -> int:
    run_tag = os.environ["REFIT_RUN_TAG"]
    bucket_inputs_prefix = os.environ["REFIT_INPUTS_PREFIX"]
    code_sha_want = os.environ["REFIT_CODE_SHA256"]
    data_sha_want = os.environ["REFIT_DATA_SHA256"]
    basis_sha_want = os.environ["REFIT_BASIS_SHA256"]
    model_id = os.environ["REFIT_MODEL_ID"]
    model_rev = os.environ["REFIT_MODEL_REV"]
    run_v905 = os.environ.get("REFIT_RUN_V905", "1") == "1"
    bw_mode = os.environ.get("REFIT_BW_MODE", "routing_mtp0")
    bw_weight = os.environ.get("REFIT_BW_WEIGHT", "0.35")
    hip_lookup_weight = os.environ.get("REFIT_HIP_LOOKUP_WEIGHT", "0.0")
    super_batch_tokens = os.environ.get("REFIT_SUPER_BATCH_TOKENS", "2000000")
    positions_at_once = os.environ.get("REFIT_POSITIONS_AT_ONCE", "8192")
    polish_choices = os.environ.get("REFIT_POLISH_CHOICES", "0") == "1"
    dense_hscale = os.environ.get("REFIT_DENSE_HSCALE", "1") == "1"
    refine_scale = os.environ.get("REFIT_REFINE_SCALE", "1") == "1"
    joint_scales = os.environ.get("REFIT_JOINT_SCALES", "1") == "1"

    bucket_root = Path("/outputs")
    inputs_dir = bucket_root / bucket_inputs_prefix
    run_out_dir = bucket_root / "runs" / run_tag
    run_out_dir.mkdir(parents=True, exist_ok=True)

    nvme = Path("/tmp/refit_nvme")
    nvme.mkdir(parents=True, exist_ok=True)
    code_dir = nvme / "code"
    data_dir = nvme / "data"
    model_dir = nvme / "model"
    work_root = nvme / "work"
    hf_cache = nvme / "hf_cache"
    basis_path = nvme / "teacher_sculptor_basis_L6_L23.pt"
    export_v945 = nvme / "export_v945"
    export_v905 = nvme / "export_v905"

    log("=== Environment & Hardware Check ===")
    subprocess.run(["nvidia-smi"], check=True)
    subprocess.run(["df", "-h", "/tmp", "/outputs"], check=False)
    subprocess.run(["free", "-h"], check=False)

    import huggingface_hub
    import numpy as np
    import safetensors
    import torch
    import triton

    log(
        f"python={sys.version.split()[0]} torch={torch.__version__} triton={triton.__version__} "
        f"safetensors={safetensors.__version__} numpy={np.__version__} hf_hub={huggingface_hub.__version__}"
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available inside GPU job!")
    dev_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    log(f"GPU[0]: {dev_name} cc={cc} vram={total_b / 1e9:.2f} GB (free {free_b / 1e9:.2f} GB)")

    try:
        # 1. Stage & verify inputs from private bucket to local NVMe.
        log("=== Staging & Verifying Code / Data / T3 Basis onto local NVMe ===")
        code_tar = inputs_dir / "code.tar.gz"
        data_tar = inputs_dir / "public_long1_v3.tar.gz"
        basis_src = inputs_dir / "teacher_sculptor_basis_L6_L23.pt"
        for p, want, label in (
            (code_tar, code_sha_want, "code.tar.gz"),
            (data_tar, data_sha_want, "public_long1_v3.tar.gz"),
            (basis_src, basis_sha_want, "teacher_sculptor_basis_L6_L23.pt"),
        ):
            if not p.is_file():
                raise FileNotFoundError(f"Missing bucket input {label}: {p}")
            got = sha256_file(p)
            if got != want:
                raise RuntimeError(f"SHA mismatch for {label}: {got} != {want}")
            log(f"Verified {label}: sha256={got[:16]}... ({p.stat().st_size / 1e6:.2f} MB)")

        code_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(code_tar, "r:gz") as tf:
            tf.extractall(code_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(data_tar, "r:gz") as tf:
            tf.extractall(data_dir)
        shutil.copy2(basis_src, basis_path)

        # 2. Download pinned Inkling-2-Mini weights + config onto local NVMe.
        log(f"=== Downloading {model_id}@{model_rev} onto local NVMe ===")
        os.environ["HF_HOME"] = str(hf_cache)
        t_dl = time.time()
        huggingface_hub.snapshot_download(
            repo_id=model_id,
            revision=model_rev,
            allow_patterns=["model-00001-of-00001.safetensors", "config.json"],
            local_dir=str(model_dir),
        )
        # Ensure local_dir contains regular files (resolve if any symlink was created) and drop hf_cache copy.
        for fn in ("model-00001-of-00001.safetensors", "config.json"):
            fp = model_dir / fn
            if fp.is_symlink():
                real_p = fp.resolve(strict=True)
                tmp_p = model_dir / f".{fn}.real"
                shutil.copy2(real_p, tmp_p)
                fp.unlink()
                tmp_p.rename(fp)
        shutil.rmtree(hf_cache, ignore_errors=True)
        log(f"Downloaded model files in {time.time() - t_dl:.1f}s")
        subprocess.run(["df", "-h", "/tmp"], check=False)

        trellis_dir = code_dir / "trellis"
        excision_dir = code_dir / "excision"
        refit_script = trellis_dir / "refit_v2_rtxpro6000.py"
        if not refit_script.is_file():
            raise FileNotFoundError(f"Missing refit_v2 script after unpack: {refit_script}")

        base_env = os.environ.copy()
        base_env["PYTHONPATH"] = f"{trellis_dir}:{excision_dir}:{base_env.get('PYTHONPATH', '')}"
        base_env["PYTHONUNBUFFERED"] = "1"
        base_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        common_flags = [
            "--model-dir", str(model_dir),
            "--data-dir", str(data_dir),
            "--work-root", str(work_root),
            "--basis-file", str(basis_path),
            "--sculpt-t3",
            "--allow-offline",
            "--bw-mode", bw_mode,
            "--bw-weight", bw_weight,
            "--hip-lookup-weight", hip_lookup_weight,
            "--super-batch-tokens", super_batch_tokens,
            "--positions-at-once", positions_at_once,
        ]
        if not dense_hscale:
            common_flags.append("--no-dense-hscale")
        if not refine_scale:
            common_flags.append("--no-refine-scale")
        if polish_choices:
            common_flags.append("--polish-choices")
        if not joint_scales:
            common_flags.append("--no-joint-scales")

        # 3. Run 1: Primary <= 9.45 GB weights-only max-quality cut.
        log("=== RUN 1: <= 9.45 GB Max-Quality Fresh Fit (T3 + Routing-Aware Exact MCKP + Challengers) ===")
        cmd_945 = [
            sys.executable,
            str(refit_script),
            *common_flags,
            "--target-expert-gb", "8.61",
            "--max-loader-weight-gb", "9.45",
            "--export-dir", str(export_v945),
        ]
        t_r1 = time.time()
        subprocess.run(cmd_945, env=base_env, cwd=str(trellis_dir), check=True)
        log(f"RUN 1 (<= 9.45 GB) COMPLETE in {time.time() - t_r1:.1f}s")

        # Immediately persist Run 1 verified bundle to private HF Storage Bucket!
        log("=== Persisting export_v945 to HF Storage Bucket ===")
        t_s1 = time.time()
        mf_945 = sync_dir_to_bucket(export_v945, run_out_dir / "export_v945", verify_sha=True)
        log(
            f"Synced export_v945: {mf_945['file_count']} files, {mf_945['total_bytes'] / 1e9:.3f} GB "
            f"in {time.time() - t_s1:.1f}s (SHA-256 verified)"
        )
        sum_945 = export_v945 / "REFIT_V2_SUMMARY.json"
        if sum_945.is_file():
            log("=== RUN 1 REFIT_V2_SUMMARY.json ===")
            print(sum_945.read_text(encoding="utf-8"), flush=True)
        # Free local copy of export_v945 before Run 2 (already verified in bucket).
        shutil.rmtree(export_v945, ignore_errors=True)
        collect_diagnostics(work_root, run_out_dir / "diagnostics_after_v945")

        # 4. Run 2: Optional <= 9.05 GB weights-only max-speed cut (reuses Stages 0-5 + eval-cache!).
        if run_v905:
            log("=== RUN 2: <= 9.05 GB Max-Speed Cut (Reusing Shared Fit Banks & Eval-Cache) ===")
            subprocess.run(["df", "-h", "/tmp"], check=False)
            cmd_905 = [
                sys.executable,
                str(refit_script),
                *common_flags,
                "--skip-disk-check",
                "--target-expert-gb", "8.21",
                "--max-loader-weight-gb", "9.05",
                "--export-dir", str(export_v905),
            ]
            t_r2 = time.time()
            subprocess.run(cmd_905, env=base_env, cwd=str(trellis_dir), check=True)
            log(f"RUN 2 (<= 9.05 GB) COMPLETE in {time.time() - t_r2:.1f}s")

            log("=== Persisting export_v905 to HF Storage Bucket ===")
            t_s2 = time.time()
            mf_905 = sync_dir_to_bucket(export_v905, run_out_dir / "export_v905", verify_sha=True)
            log(
                f"Synced export_v905: {mf_905['file_count']} files, {mf_905['total_bytes'] / 1e9:.3f} GB "
                f"in {time.time() - t_s2:.1f}s (SHA-256 verified)"
            )
            sum_905 = export_v905 / "REFIT_V2_SUMMARY.json"
            if sum_905.is_file():
                log("=== RUN 2 REFIT_V2_SUMMARY.json ===")
                print(sum_905.read_text(encoding="utf-8"), flush=True)
            shutil.rmtree(export_v905, ignore_errors=True)

        log(f"=== ALL REQUESTED CUTS FINISHED CLEANLY in {(time.time() - t_job0) / 60.0:.1f} min ===")
        return 0
    finally:
        if work_root.is_dir():
            try:
                collect_diagnostics(work_root, run_out_dir / "diagnostics_final")
            except Exception as exc:
                log(f"WARNING: diagnostic sync error: {exc}")
        subprocess.run(["sync"], check=False)


if __name__ == "__main__":
    raise SystemExit(main())
''').lstrip()


def _load_hf_token(secrets_file: Path | None = DEFAULT_SECRETS_FILE) -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    if secrets_file is None:
        raise RuntimeError("HuggingFace token not set in env HF_TOKEN and no --secrets-file / SECRETS_FILE provided")
    fd = os.open(str(secrets_file), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        raw = os.fdopen(fd, "r", encoding="utf-8", errors="ignore").read()
    except Exception:
        os.close(fd)
        raise
    lines = [ln.strip() for ln in raw.splitlines()]
    for i, ln in enumerate(lines):
        m = re.match(r"^huggingface\s*:\s*(.*)$", ln, re.I)
        if m:
            val = m.group(1).strip()
            if val:
                return val
            if i + 1 < len(lines) and lines[i + 1] and ":" not in lines[i + 1]:
                return lines[i + 1]
    raise RuntimeError(f"Could not find HuggingFace token in env HF_TOKEN or {secrets_file}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_timeout_seconds(spec: str) -> int:
    m = TIMEOUT_RE.fullmatch(spec.strip())
    if not m:
        raise ValueError(f"Invalid timeout format {spec!r}; expected e.g. '4h', '5h'")
    val = int(m.group(1))
    unit = m.group(2)
    return val * {"s": 1, "m": 60, "h": 3600}[unit]


def _build_code_tarball(out_path: Path) -> tuple[str, int]:
    """Package ONLY the exact runtime `.py` + `.sh` files needed by `refit_v2`."""
    include_files: list[tuple[Path, str]] = []
    for sub in (
        TRELLIS_DIR / "refit_v2_rtxpro6000.py",
        TRELLIS_DIR / "refit_public_v945.py",
        TRELLIS_DIR / "run_rtxpro6000_refit.sh",
    ):
        include_files.append((sub, f"trellis/{sub.name}"))
    for sub_dir in ("cut", "reference"):
        d = TRELLIS_DIR / sub_dir
        for p in sorted(d.glob("*.py")):
            include_files.append((p, f"trellis/{sub_dir}/{p.name}"))
    sc = POSTTRAIN_DIR / "excision" / "refit_public_v945_sculpted.py"
    include_files.append((sc, f"excision/{sc.name}"))

    with tarfile.open(out_path, "w:gz") as tf:
        for src, arcname in include_files:
            if not src.is_file():
                raise FileNotFoundError(f"Missing required runtime source file: {src}")
            tf.add(src, arcname=arcname)
    return _sha256_file(out_path), len(include_files)


def _build_data_tarball(data_dir: Path, out_path: Path) -> tuple[str, int]:
    required = [
        "DATASET_PROVENANCE_RECEIPT.json",
        "SHA256SUMS",
        "public_long1_cal.ids",
        "public_long1_cal.jsonl",
        "public_probe.ids",
        "public_probe.jsonl",
        "public_held1_raw.ids",
        "public_held1_raw.jsonl",
        "public_held1_replies.ids",
        "public_held1_replies.jsonl",
    ]
    with tarfile.open(out_path, "w:gz") as tf:
        for fn in required:
            p = data_dir / fn
            if not p.is_file():
                raise FileNotFoundError(f"Missing required dataset file: {p}")
            tf.add(p, arcname=fn)
    return _sha256_file(out_path), len(required)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--secrets-file", type=Path, default=DEFAULT_SECRETS_FILE)
    ap.add_argument("--bucket-id", default=DEFAULT_BUCKET_ID)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--basis-file", type=Path, default=DEFAULT_BASIS_FILE)
    ap.add_argument("--flavor", choices=sorted(FLAVOR_HOURLY_USD.keys()), default="rtx-pro-6000")
    ap.add_argument("--timeout", default="5h")
    ap.add_argument("--max-cost-usd", type=float, default=15.0)
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--no-v905", action="store_true", help="Only run <= 9.45 GB cut, skip <= 9.05 GB cut")
    ap.add_argument("--bw-mode", default="routing_mtp0")
    ap.add_argument("--bw-weight", default="0.35")
    ap.add_argument("--hip-lookup-weight", default="0.0")
    ap.add_argument("--super-batch-tokens", default="2000000")
    ap.add_argument("--positions-at-once", default="8192")
    ap.add_argument("--polish-choices", action="store_true")
    ap.add_argument("--no-dense-hscale", action="store_true")
    ap.add_argument("--no-refine-scale", action="store_true")
    ap.add_argument("--no-joint-scales", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Build tarballs, verify auth & cost ceiling, do NOT upload or launch")
    args = ap.parse_args()

    tok = _load_hf_token(args.secrets_file)
    api = HfApi(token=tok)
    who = api.whoami()
    hf_user = str(who.get("name") or "")
    if not who.get("canPay"):
        raise RuntimeError(f"HF account {hf_user!r} has canPay={who.get('canPay')!r}")

    hourly_usd = FLAVOR_HOURLY_USD[args.flavor]
    timeout_s = _parse_timeout_seconds(args.timeout)
    worst_case_usd = (timeout_s / 3600.0) * hourly_usd
    if worst_case_usd > args.max_cost_usd:
        raise ValueError(
            f"Worst-case cost ${worst_case_usd:.2f} ({args.flavor} @ ${hourly_usd}/hr x {args.timeout}) "
            f"> --max-cost-usd=${args.max_cost_usd:.2f}"
        )

    run_tag = args.run_tag.strip() or f"refit_v2_{time.strftime('%Y%m%d_%H%M%S')}"
    inputs_prefix = f"inputs/{run_tag}"

    with tempfile.TemporaryDirectory(prefix="hf_refit_v2_pkg_") as td:
        td_p = Path(td)
        code_tar = td_p / "code.tar.gz"
        data_tar = td_p / "public_long1_v3.tar.gz"
        code_sha, n_code = _build_code_tarball(code_tar)
        data_sha, n_data = _build_data_tarball(args.data_dir, data_tar)
        basis_sha = _sha256_file(args.basis_file)

        env: dict[str, str] = {
            "REFIT_RUN_TAG": run_tag,
            "REFIT_INPUTS_PREFIX": inputs_prefix,
            "REFIT_CODE_SHA256": code_sha,
            "REFIT_DATA_SHA256": data_sha,
            "REFIT_BASIS_SHA256": basis_sha,
            "REFIT_MODEL_ID": PINNED_MODEL_ID,
            "REFIT_MODEL_REV": PINNED_MODEL_REV,
            "REFIT_RUN_V905": "0" if args.no_v905 else "1",
            "REFIT_BW_MODE": str(args.bw_mode),
            "REFIT_BW_WEIGHT": str(args.bw_weight),
            "REFIT_HIP_LOOKUP_WEIGHT": str(args.hip_lookup_weight),
            "REFIT_SUPER_BATCH_TOKENS": str(args.super_batch_tokens),
            "REFIT_POSITIONS_AT_ONCE": str(args.positions_at_once),
            "REFIT_POLISH_CHOICES": "1" if args.polish_choices else "0",
            "REFIT_DENSE_HSCALE": "0" if args.no_dense_hscale else "1",
            "REFIT_REFINE_SCALE": "0" if args.no_refine_scale else "1",
            "REFIT_JOINT_SCALES": "0" if args.no_joint_scales else "1",
        }

        summary: dict[str, Any] = {
            "hf_user": hf_user,
            "billing_mode": who.get("billingMode"),
            "bucket_id": args.bucket_id,
            "run_tag": run_tag,
            "flavor": args.flavor,
            "hourly_usd": hourly_usd,
            "timeout": args.timeout,
            "worst_case_cost_usd": round(worst_case_usd, 2),
            "image": PINNED_IMAGE,
            "code_tar_files": n_code,
            "code_tar_mb": round(code_tar.stat().st_size / 1e6, 2),
            "code_sha256": code_sha,
            "data_tar_files": n_data,
            "data_tar_mb": round(data_tar.stat().st_size / 1e6, 2),
            "data_sha256": data_sha,
            "basis_sha256": basis_sha,
            "run_v905": not args.no_v905,
        }

        if args.dry_run:
            summary["mode"] = "dry-run"
            print(json.dumps(summary, indent=2), flush=True)
            return 0

        print(f"Creating/verifying private HF bucket {args.bucket_id}...", flush=True)
        api.create_bucket(bucket_id=args.bucket_id, private=True, exist_ok=True)
        print(
            f"Uploading inputs ({summary['code_tar_mb']} MB code + {summary['data_tar_mb']} MB data + 1.0 MB basis) "
            f"to {args.bucket_id}/{inputs_prefix}/...",
            flush=True,
        )
        api.batch_bucket_files(
            bucket_id=args.bucket_id,
            add=[
                (code_tar, f"{inputs_prefix}/code.tar.gz"),
                (data_tar, f"{inputs_prefix}/public_long1_v3.tar.gz"),
                (args.basis_file, f"{inputs_prefix}/teacher_sculptor_basis_L6_L23.pt"),
            ],
        )

    volumes = [Volume(type="bucket", source=args.bucket_id, mount_path="/outputs", read_only=False)]
    job = run_job(
        image=PINNED_IMAGE,
        command=["python3", "-u", "-c", REMOTE_RUNNER_SCRIPT],
        flavor=args.flavor,
        timeout=args.timeout,
        env=env,
        volumes=volumes,
        token=tok,
    )
    summary["mode"] = "submitted"
    summary["job_id"] = job.id
    summary["url"] = job.url
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

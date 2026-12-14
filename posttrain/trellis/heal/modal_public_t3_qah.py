#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Modal 2x B200 (PP=2, 360 GB HBM3e) launcher for 100%-Public T3-Teacher TQ-KV QAH (`run_public_t3_qah.sh`).

Runs all heavy I/O on local ephemeral disk (`/tmp/t3_qah_nvme`, zero symlinks) and durably commits
each completed checkpoint generation & final export to Modal Volume `synhalo-t3-qah` (copy + commit
BEFORE pruning superseded checkpoints).

Authentication & provenance guarantees:
  - Base `thinkingmachines/Inkling-2-Mini@fcd43a42...`: staged from Modal Volume `synhalo-public-v945/models`
    if SHA-256 matches intact pins (`config.json=a7a34960...`, `model.safetensors=65e60f51...`), else
    downloaded at the pinned revision from HF and verified before launch.
  - Run 4 sculpted T3 bundle + basis (`JohnVaught/synkling-run4-sculptT3-v945-bw-b5c`): requires an explicit
    40-hex commit SHA (`--run4-revision`), rejects ANY extra unlisted files (e.g. shadow `*-healed.safetensors`),
    verifies 175/175 `SHA256SUMS`, recomputes live `quant_artifacts_sha256 == f691a630...`, and verifies
    basis SHA-256 `441bf265...`.
  - Clean 834.33M public heal packs (`JohnVaught/synkling-public-heal-packs-v2`): compiled-in pinned commit
    `473ef10914cb1f2ffaf64c8597539fece5a1ff67` (not overridable), verifies every pinned receipt's raw bytes
    SHA-256 and every staged `.pack` file's byte length & SHA-256 (NVFP4 traces, NVFP4 longctx 256K/512K/1M,
    T3 Wave 3, Shisuiki reasoning/agent, Nebius Inkling-2-Small SciCharts/Graphics & 256K/512K longctx),
    and refuses any legacy `openrouter_packs_gen*` artifact.
  - Never prints `HF_TOKEN` and scrubs it from ALL child process environments (including `nvidia-smi` and
    `run_public_t3_qah.sh`).
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import modal

HEAL_DIR = Path(__file__).resolve().parent
TRELLIS_DIR = HEAL_DIR.parent

PINNED_BASE_REPO = "thinkingmachines/Inkling-2-Mini"
PINNED_BASE_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PINNED_BASE_CONFIG_SHA256 = "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"
PINNED_BASE_CKPT_SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"

PINNED_RUN4_REPO = "JohnVaught/synkling-run4-sculptT3-v945-bw-b5c"
PINNED_RUN4_REVISION = "4cfeb57f985ae4d94b09ded0dac83ecbcc3e2a33"
PINNED_RUN4_FIT_TAG = "public-v945-bw-kkt"
PINNED_RUN4_QUANT_SHA256 = "f691a6300f567c5f825ed01b3d186e687576cba995d41dc62b1df1f938eb7bcd"
PINNED_RUN4_EXPECTED_RAW_KL = "0.01098"
PINNED_T3_BASIS_REL = "sculptor_basis/teacher_sculptor_basis_L6_L23.pt"
PINNED_T3_BASIS_SHA256 = "441bf265d85ada855fcefd1f83e443535da802436ddf7e98783d4d3aead0b275"

# Pinned refit_v2 winner (arm_c_combined, export_v945): replies/asst KL=0.011037 (-11.5% vs Run 4), raw KL=0.010993
PINNED_REFIT_V2_945_FIT_TAG = "arm-refsc-42a2e749d0f12f65756e32b5e3520434"
PINNED_REFIT_V2_945_QUANT_SHA256 = "70db4ef7f482fdcf0b371a96cbd26c7a415105e8a0af033783c49287bd8dca1e"
PINNED_REFIT_V2_945_SHA256SUMS_SHA256 = "72ce3d85a98e6b4c4207419eea7ce44a0f4c8bcdec1eeb3b675ed95d0a20cbe7"
PINNED_REFIT_V2_945_QUANT_COUNT = 157
PINNED_REFIT_V2_945_EXPERT_COUNT = 152
PINNED_REFIT_V2_945_BUCKET_ID = "JohnVaught/synkling-refit-v2"
PINNED_REFIT_V2_945_BUCKET_PREFIX = "runs/refit_v2_20261207_211235/export_v945"
PINNED_REFIT_V2_945_BASIS_BUCKET_PATH = "inputs/refit_v2_20261207_211235/teacher_sculptor_basis_L6_L23.pt"
PINNED_REFIT_V2_945_VOL_REL = "export/refit_v2_945"
PINNED_REFIT_V2_945_EXPECTED_RAW_KL = "0.010993"

PINNED_PACKS_REPO = "JohnVaught/synkling-public-heal-packs-v2"
PINNED_PACKS_REVISION = "473ef10914cb1f2ffaf64c8597539fece5a1ff67"
PINNED_NVFP4_GEN = "nvfp4_traces_gen_20261203T111943Z_28989_b293909d"
PINNED_NVFP4_RECEIPT_REL = f"{PINNED_NVFP4_GEN}/NVFP4_TRACES_RECEIPT.json"
PINNED_NVFP4_RECEIPT_SHA256 = "d34f5ef74f2c9423fd5917dce6ac67b0bcd81291332ba7ab019cab9e1a7051ac"
PINNED_NVFP4_LONGCTX_GEN = "nvfp4_longctx_gen_20261206T025155Z_1922852_b9c40b84"
PINNED_NVFP4_LONGCTX_RECEIPT_REL = f"{PINNED_NVFP4_LONGCTX_GEN}/NVFP4_LONGCTX_RECEIPT.json"
PINNED_NVFP4_LONGCTX_RECEIPT_SHA256 = "c89a441e2ec3e651cb352a60af7fcd5dee8d4f362fedb617b81a5b10b8a3563d"
PINNED_T3_WAVE3_RECEIPT_SHA256 = "244da74156da62d6b8a4730aa6824af025c8acf1a3a269b2e8cde884296ae18a"
PINNED_SHISUIKI_RECEIPT_SHA256 = "7eee256d6beda9dd85e6b26ae76496f3c7445bb5725ab9b4bac7b5f56235c3f9"
PINNED_NEBIUS_SCICHARTS_RECEIPT_SHA256 = "a2583fa9d5c3d763665f20ee61c01c2d315d912c39ed38dbd681ae19aca0b7ce"
PINNED_NEBIUS_LONGCTX_RECEIPT_SHA256 = "5517b41c36696989b830fa916ad1150669d6239a3c214f7d18f4e8c929b9b007"

RUN_MODE_LOCK_FILE = "MODAL_RUN_MODE.json"

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256SUMS_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def _validate_hex40(val: str, label: str) -> str:
    s = str(val).strip().lower()
    if not _HEX40_RE.match(s):
        raise ValueError(f"{label} must be a pinned 40-hex git commit SHA (never a floating branch), got {val!r}")
    return s


def _validate_run_id(run_id: str) -> str:
    s = str(run_id).strip()
    if not _RUN_ID_RE.match(s) or ".." in s:
        raise ValueError(f"Unsafe --run-id {run_id!r}; expected match for {_RUN_ID_RE.pattern}")
    return s


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _normalize_root_parts(path: Path) -> list[str]:
    if ".." in path.parts:
        raise RuntimeError(f"Refusing parent traversal '..' in path: {path}")
    if not path.is_absolute() or path.anchor != "/":
        raise RuntimeError(f"Expected absolute POSIX path, got: {path}")
    return [part for part in path.parts[1:] if part not in ("", ".")]


def _ensure_dir_fd_nofollow(path: Path, *, mode: int = 0o700, create: bool = True) -> int:
    """Walk from '/' with O_RDONLY|O_DIRECTORY|O_NOFOLLOW, creating missing dirs safely without following symlinks."""
    parts = _normalize_root_parts(path)
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts:
            if create:
                try:
                    os.mkdir(part, mode, dir_fd=cur_fd)
                except FileExistsError:
                    pass
            next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _assert_no_symlinks_under(root: Path) -> None:
    fd = _ensure_dir_fd_nofollow(root, create=False)
    os.close(fd)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur = Path(dirpath)
        for name in dirnames + filenames:
            p = cur / name
            if p.is_symlink():
                raise RuntimeError(f"Refusing symlink inside staged directory: {p}")


def _is_ephemeral_name(name: str) -> bool:
    return (
        name.endswith(".partial")
        or name.endswith(".tmp")
        or name.endswith(".lock")
        or name.startswith(".staging-")
        or ".sync-" in name
    )


def _is_offload_blob(name: str) -> bool:
    return name.startswith("offload_stage") and name.endswith(".pt")


def _write_file_atomic_dirfd(dst_dir: Path, filename: str, payload: bytes, *, mode: int = 0o600) -> None:
    """Atomically write bytes to `dst_dir/filename` using root-anchored O_DIRECTORY|O_NOFOLLOW dir_fd."""
    if "/" in filename or "\\" in filename or filename in ("", ".", ".."):
        raise ValueError(f"Unsafe filename: {filename!r}")
    dir_fd = _ensure_dir_fd_nofollow(dst_dir, create=True)
    tmp_name = f".{filename}.sync-{os.getpid()}-{time.time_ns()}.tmp"
    w_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    w_fd: int | None = None
    try:
        w_fd = os.open(tmp_name, w_flags, mode, dir_fd=dir_fd)
        with os.fdopen(w_fd, "wb") as fh:
            w_fd = None
            fh.write(payload)
            fh.flush()
        os.replace(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        if w_fd is not None:
            os.close(w_fd)
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(dir_fd)


def _copy_tree_dirfd_nofollow(
    src_root: Path,
    dst_root: Path,
    *,
    include_offload_state: bool = False,
) -> tuple[int, int, set[Path]]:
    """Copy all durable regular files from `src_root` -> `dst_root` via root-anchored O_NOFOLLOW dir_fds.

    Never deletes anything at `dst_root`; caller commits volume BEFORE calling `_prune_tree_dirfd_nofollow`.
    Returns `(files_copied, bytes_copied, kept_rel_paths)`.
    """
    if not src_root.is_dir():
        return 0, 0, set()
    s_check = _ensure_dir_fd_nofollow(src_root, create=False)
    os.close(s_check)
    d_check = _ensure_dir_fd_nofollow(dst_root, create=True)
    os.close(d_check)

    copied = 0
    total_bytes = 0
    kept_rel: set[Path] = set()
    r_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    w_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    pid = os.getpid()

    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        cur = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames if not _is_ephemeral_name(d) and not (cur / d).is_symlink()
        )
        rel_dir = cur.relative_to(src_root)
        target_dir = dst_root / rel_dir
        dst_fd: int | None = None
        src_dir_fd: int | None = None
        try:
            for fname in sorted(filenames):
                if _is_ephemeral_name(fname):
                    continue
                if not include_offload_state and _is_offload_blob(fname):
                    continue
                src_f = cur / fname
                if src_f.is_symlink() or not src_f.is_file():
                    continue
                rel_f = rel_dir / fname
                kept_rel.add(rel_f)

                if src_dir_fd is None:
                    src_dir_fd = _ensure_dir_fd_nofollow(cur, create=False)
                if dst_fd is None:
                    dst_fd = _ensure_dir_fd_nofollow(target_dir, create=True)

                try:
                    s_fd = os.open(fname, r_flags, dir_fd=src_dir_fd)
                except FileNotFoundError:
                    kept_rel.discard(rel_f)
                    continue
                try:
                    st_src = os.fstat(s_fd)
                    if not stat.S_ISREG(st_src.st_mode):
                        continue
                    try:
                        st_dst = os.lstat(fname, dir_fd=dst_fd)
                        if stat.S_ISLNK(st_dst.st_mode):
                            raise RuntimeError(f"Refusing to overwrite symlink: {target_dir / fname}")
                        is_resume_or_meta = ("resume" in rel_dir.parts) or fname.endswith(".json") or fname == "SHA256SUMS"
                        if (
                            not is_resume_or_meta
                            and stat.S_ISREG(st_dst.st_mode)
                            and st_dst.st_size == st_src.st_size
                            and st_dst.st_mtime_ns == st_src.st_mtime_ns
                        ):
                            continue
                    except FileNotFoundError:
                        pass

                    tmp_name = f".{fname}.sync-{pid}-{time.time_ns()}.tmp"
                    w_fd = os.open(tmp_name, w_flags, 0o600, dir_fd=dst_fd)
                    w_unowned = True
                    try:
                        w_unowned = False
                        with os.fdopen(w_fd, "wb") as dst_fh, os.fdopen(os.dup(s_fd), "rb") as src_fh:
                            shutil.copyfileobj(src_fh, dst_fh, length=4 * 1024 * 1024)
                            dst_fh.flush()
                        os.utime(tmp_name, ns=(st_src.st_atime_ns, st_src.st_mtime_ns), dir_fd=dst_fd, follow_symlinks=False)
                        os.replace(tmp_name, fname, src_dir_fd=dst_fd, dst_dir_fd=dst_fd)
                    except BaseException:
                        if w_unowned:
                            os.close(w_fd)
                        try:
                            os.unlink(tmp_name, dir_fd=dst_fd)
                        except OSError:
                            pass
                        raise
                    copied += 1
                    total_bytes += st_src.st_size
                finally:
                    os.close(s_fd)
        finally:
            if src_dir_fd is not None:
                os.close(src_dir_fd)
            if dst_fd is not None:
                os.close(dst_fd)
    return copied, total_bytes, kept_rel


def _prune_tree_dirfd_nofollow(
    dst_root: Path,
    kept_rel: set[Path],
    *,
    include_offload_state: bool = False,
) -> int:
    """Prune superseded durable files from `dst_root` AFTER replacements are durably committed.

    Uses root-anchored O_DIRECTORY|O_NOFOLLOW dir_fds, refuses to unlink symlinks, and NEVER deletes
    excluded `offload_stage*.pt` files when `include_offload_state=False` (exclusion != deletion!).
    """
    if not dst_root.is_dir():
        return 0
    d_check = _ensure_dir_fd_nofollow(dst_root, create=False)
    os.close(d_check)

    removed = 0
    for dirpath, dirnames, filenames in os.walk(dst_root, topdown=False, followlinks=False):
        cur = Path(dirpath)
        rel_dir = cur.relative_to(dst_root)
        cur_fd = _ensure_dir_fd_nofollow(cur, create=False)
        try:
            for fname in filenames:
                if _is_ephemeral_name(fname) or fname == RUN_MODE_LOCK_FILE:
                    continue
                if not include_offload_state and _is_offload_blob(fname):
                    continue
                rel_f = rel_dir / fname
                if rel_f not in kept_rel:
                    st = os.lstat(fname, dir_fd=cur_fd)
                    if stat.S_ISLNK(st.st_mode):
                        raise RuntimeError(f"Refusing to unlink symlink during prune: {cur / fname}")
                    os.unlink(fname, dir_fd=cur_fd)
                    removed += 1
            for dname in dirnames:
                st = os.lstat(dname, dir_fd=cur_fd)
                if stat.S_ISLNK(st.st_mode):
                    continue
                try:
                    os.rmdir(dname, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                        raise
        finally:
            os.close(cur_fd)
    return removed


def _verify_staged_run4_and_basis(run4_dir: Path) -> Path:
    """Verify exact Run 4 directory coverage (zero unlisted weights!), 175/175 SHA256SUMS, live quant digest & T3 basis."""
    _assert_no_symlinks_under(run4_dir)
    sums_path = run4_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing Run 4 SHA256SUMS: {sums_path}")

    manifest_map: dict[str, str] = {}
    for ln_no, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        m = _SHA256SUMS_LINE_RE.match(raw)
        if not m:
            raise RuntimeError(f"Malformed SHA256SUMS line {ln_no}: {raw!r}")
        digest, fname = m.group(1), m.group(2)
        if "/" in fname or "\\" in fname or fname in ("", ".", "..", "SHA256SUMS"):
            raise RuntimeError(f"Unsafe filename in Run 4 SHA256SUMS: {fname!r}")
        if fname in manifest_map:
            raise RuntimeError(f"Duplicate filename in Run 4 SHA256SUMS: {fname!r}")
        manifest_map[fname] = digest

    if len(manifest_map) != 175:
        raise RuntimeError(f"Expected 175 entries in Run 4 SHA256SUMS, got {len(manifest_map)}")

    # Enforce exact directory coverage so no shadow `*-healed.safetensors` or extra weights can ever load!
    actual_rel_files: set[str] = set()
    for dirpath, _dirnames, filenames in os.walk(run4_dir, followlinks=False):
        cur = Path(dirpath)
        for fn in filenames:
            rel = (cur / fn).relative_to(run4_dir).as_posix()
            actual_rel_files.add(rel)
    required_rel = set(manifest_map.keys()) | {"SHA256SUMS", PINNED_T3_BASIS_REL}
    allowed_rel = required_rel | {".gitattributes"}
    missing_rel = sorted(required_rel - actual_rel_files)
    extra_rel = sorted(actual_rel_files - allowed_rel)
    if missing_rel:
        raise RuntimeError(f"Run 4 staged directory missing required files: {missing_rel[:10]}")
    if extra_rel:
        raise RuntimeError(f"Refusing unexpected/unlisted files in Run 4 staged directory: {extra_rel[:10]}")

    for fname, want_sha in sorted(manifest_map.items()):
        got_sha = _sha256_file(run4_dir / fname)
        if got_sha != want_sha:
            raise RuntimeError(f"Run 4 SHA-256 mismatch for {fname}: got {got_sha} != expected {want_sha}")

    # Recompute exact quant_artifacts_sha256 over the 166 quant safetensors files.
    quant_names = sorted(
        fname
        for fname in manifest_map
        if fname.endswith(".safetensors")
        and (
            fname.startswith("layer")
            or fname == "dense.fit-attn-b5c-out-b5c.safetensors"
            or fname.startswith("trellis-table-")
        )
    )
    if len(quant_names) != 166:
        raise RuntimeError(f"Expected 166 quant safetensors in Run 4, got {len(quant_names)}")
    quant_by_name = {n: manifest_map[n] for n in quant_names}
    live_quant_sha = hashlib.sha256(
        json.dumps(quant_by_name, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if live_quant_sha != PINNED_RUN4_QUANT_SHA256:
        raise RuntimeError(
            f"Run 4 live quant_artifacts_sha256 mismatch: got {live_quant_sha} != pinned {PINNED_RUN4_QUANT_SHA256}"
        )

    basis_path = run4_dir / PINNED_T3_BASIS_REL
    got_basis_sha = _sha256_file(basis_path)
    if got_basis_sha != PINNED_T3_BASIS_SHA256:
        raise RuntimeError(
            f"Pinned T3 basis SHA-256 mismatch: got {got_basis_sha} != expected {PINNED_T3_BASIS_SHA256}"
        )
    return basis_path


def _verify_staged_refit_v2_945_and_basis(fit_dir: Path, basis_path: Path | None = None) -> Path:
    """Fail-closed verification of refit_v2 export_v945 (arm_c_combined): exact SHA256SUMS digest,
    168/168 manifest file SHA-256s, zero unlisted weight/shadow files, 157 quant safetensors with exact
    `fit_tag` and live `quant_artifacts_sha256`, and pinned T3 sculptor basis SHA-256."""
    _assert_no_symlinks_under(fit_dir)
    sums_path = fit_dir / "SHA256SUMS"
    if not sums_path.is_file() or sums_path.is_symlink():
        raise FileNotFoundError(f"Missing refit_v2 export_v945 SHA256SUMS: {sums_path}")
    sums_bytes = sums_path.read_bytes()
    got_sums_sha = hashlib.sha256(sums_bytes).hexdigest()
    if got_sums_sha != PINNED_REFIT_V2_945_SHA256SUMS_SHA256:
        raise RuntimeError(
            f"refit_v2 export_v945 SHA256SUMS digest mismatch: "
            f"got {got_sums_sha} != pinned {PINNED_REFIT_V2_945_SHA256SUMS_SHA256}"
        )

    manifest_map: dict[str, str] = {}
    for raw_ln in sums_bytes.decode("utf-8").splitlines():
        if not raw_ln.strip():
            continue
        m = _SHA256SUMS_LINE_RE.match(raw_ln)
        if not m:
            raise RuntimeError(f"Malformed SHA256SUMS line in refit_v2 export_v945: {raw_ln!r}")
        digest, fname = m.group(1), m.group(2)
        if "/" in fname or "\\" in fname or fname in ("", ".", ".."):
            raise RuntimeError(f"Unsafe filename in refit_v2 export_v945 SHA256SUMS: {fname!r}")
        if fname in manifest_map:
            raise RuntimeError(f"Duplicate filename in refit_v2 export_v945 SHA256SUMS: {fname!r}")
        manifest_map[fname] = digest

    actual_rel_files: set[str] = set()
    for dirpath, _dirnames, filenames in os.walk(fit_dir, followlinks=False):
        cur = Path(dirpath)
        for fn in filenames:
            rel = (cur / fn).relative_to(fit_dir).as_posix()
            actual_rel_files.add(rel)

    required_rel = set(manifest_map.keys()) | {"SHA256SUMS"}
    allowed_rel = required_rel | {"BUCKET_SYNC_MANIFEST.json", ".gitattributes", PINNED_T3_BASIS_REL}
    missing_rel = sorted(required_rel - actual_rel_files)
    extra_rel = sorted(actual_rel_files - allowed_rel)
    if missing_rel:
        raise RuntimeError(f"refit_v2 export_v945 staged directory missing required files: {missing_rel[:10]}")
    if extra_rel:
        raise RuntimeError(f"Refusing unexpected/unlisted files in refit_v2 export_v945 staged directory: {extra_rel[:10]}")

    for fname, want_sha in sorted(manifest_map.items()):
        got_sha = _sha256_file(fit_dir / fname)
        if got_sha != want_sha:
            raise RuntimeError(f"refit_v2 export_v945 SHA-256 mismatch for {fname}: got {got_sha} != expected {want_sha}")

    expert_names = sorted(
        fname
        for fname in manifest_map
        if fname.startswith("layer") and fname.endswith(".safetensors")
    )
    expected_tag_token = f".fit-{PINNED_REFIT_V2_945_FIT_TAG}."
    bad_tag = [fn for fn in expert_names if expected_tag_token not in fn]
    if bad_tag or len(expert_names) != PINNED_REFIT_V2_945_EXPERT_COUNT:
        raise RuntimeError(
            f"Expected {PINNED_REFIT_V2_945_EXPERT_COUNT} expert files with tag {PINNED_REFIT_V2_945_FIT_TAG!r}, "
            f"got {len(expert_names)} (bad_tag={bad_tag[:5]})"
        )

    quant_names = sorted(
        fname
        for fname in manifest_map
        if fname.endswith(".safetensors")
        and (
            fname.startswith("layer")
            or fname == "dense.fit-attn-b5c-out-b5c.safetensors"
            or fname.startswith("trellis-table-")
        )
    )
    if len(quant_names) != PINNED_REFIT_V2_945_QUANT_COUNT:
        raise RuntimeError(
            f"Expected {PINNED_REFIT_V2_945_QUANT_COUNT} quant safetensors in refit_v2 export_v945, got {len(quant_names)}"
        )
    quant_by_name = {n: manifest_map[n] for n in quant_names}
    live_quant_sha = hashlib.sha256(
        json.dumps(quant_by_name, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if live_quant_sha != PINNED_REFIT_V2_945_QUANT_SHA256:
        raise RuntimeError(
            f"refit_v2 export_v945 live quant_artifacts_sha256 mismatch: "
            f"got {live_quant_sha} != pinned {PINNED_REFIT_V2_945_QUANT_SHA256}"
        )

    resolved_basis = basis_path if basis_path is not None else (fit_dir / PINNED_T3_BASIS_REL)
    if resolved_basis.is_symlink() or not resolved_basis.is_file():
        raise FileNotFoundError(f"Pinned T3 basis must be a regular non-symlink file: {resolved_basis}")
    got_basis_sha = _sha256_file(resolved_basis)
    if got_basis_sha != PINNED_T3_BASIS_SHA256:
        raise RuntimeError(
            f"Pinned T3 basis SHA-256 mismatch: got {got_basis_sha} != expected {PINNED_T3_BASIS_SHA256}"
        )
    return resolved_basis


def _verify_pack_files_map(pdir: Path, files_map: dict[str, Any], label: str) -> None:
    if not pdir.is_dir():
        raise FileNotFoundError(f"Missing receipt-declared {label} pack dir: {pdir}")
    for fname, finfo in sorted(files_map.items()):
        fp = pdir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing {label} pack file {fp}")
        if fp.stat().st_size != int(finfo["bytes"]):
            raise RuntimeError(f"{label} pack file size mismatch {fp}: {fp.stat().st_size} != {finfo['bytes']}")
        got_sha = _sha256_file(fp)
        if got_sha != str(finfo["sha256"]):
            raise RuntimeError(f"{label} pack file SHA-256 mismatch {fp}: {got_sha} != {finfo['sha256']}")


def _load_verified_receipt(packs_dir: Path, rel_path: str, want_sha256: str, label: str) -> dict[str, Any]:
    rp = packs_dir / rel_path
    if not rp.is_file():
        raise FileNotFoundError(f"Missing pinned {label} receipt file: {rp}")
    raw = rp.read_bytes()
    got_sha = hashlib.sha256(raw).hexdigest()
    if got_sha != want_sha256:
        raise RuntimeError(f"{label} receipt SHA-256 mismatch: got {got_sha} != pinned {want_sha256}")
    return json.loads(raw.decode("utf-8"))


def _verify_staged_packs(
    packs_dir: Path,
    *,
    mode: str,
    enable_phase2a_256k: bool,
    enable_phase2b_512k: bool = True,
) -> None:
    """Verify zero symlinks, zero legacy OpenRouter artifacts, pinned receipts, and every pack file SHA-256."""
    _assert_no_symlinks_under(packs_dir)
    for item in packs_dir.rglob("*"):
        if "openrouter_packs_gen" in item.name or "OPENROUTER_PACKS" in item.name:
            raise RuntimeError(f"Refusing legacy contaminated OpenRouter pack artifact: {item}")

    for req_eval in ("public_held1_raw_64k.pack/manifest.json", "public_held1_replies_64k.pack/manifest.json"):
        if not (packs_dir / req_eval).is_file():
            raise FileNotFoundError(f"Missing required held-out eval pack manifest: {packs_dir / req_eval}")

    if mode in ("smoke", "production"):
        man_path = packs_dir / "NVFP4_TRACES_ACTIVE_MANIFEST.json"
        if not man_path.is_file():
            raise FileNotFoundError(f"Missing NVFP4 active manifest: {man_path}")
        man = json.loads(man_path.read_text(encoding="utf-8"))
        if man.get("generation_dir_rel") != PINNED_NVFP4_GEN:
            raise RuntimeError(
                f"Unexpected NVFP4 active generation: {man.get('generation_dir_rel')!r} != {PINNED_NVFP4_GEN!r}"
            )
        if man.get("receipt_sha256") != PINNED_NVFP4_RECEIPT_SHA256:
            raise RuntimeError(
                f"NVFP4 manifest receipt_sha256 mismatch: {man.get('receipt_sha256')} != {PINNED_NVFP4_RECEIPT_SHA256}"
            )

        receipt = _load_verified_receipt(
            packs_dir, PINNED_NVFP4_RECEIPT_REL, PINNED_NVFP4_RECEIPT_SHA256, "NVFP4_TRACES"
        )
        if receipt.get("generation_id") != PINNED_NVFP4_GEN:
            raise RuntimeError(f"Receipt generation_id mismatch: {receipt.get('generation_id')!r} != {PINNED_NVFP4_GEN!r}")

        required_nv_packs = ["public_nvfp4_traces_64k"]
        if mode == "production":
            required_nv_packs.append("public_nvfp4_traces_256k")
        for pk in required_nv_packs:
            pinfo = receipt["packs"][pk]
            _verify_pack_files_map(packs_dir / str(pinfo["pack_dir_rel"]), pinfo["files"], f"NVFP4/{pk}")

    if mode == "production":
        # Verify NVFP4 long-context (256K/512K/1M) manifest + receipt + all 3 packs
        lc_man_path = packs_dir / "NVFP4_LONGCTX_ACTIVE_MANIFEST.json"
        if not lc_man_path.is_file():
            raise FileNotFoundError(f"Missing NVFP4 longctx active manifest: {lc_man_path}")
        lc_man = json.loads(lc_man_path.read_text(encoding="utf-8"))
        if lc_man.get("generation_dir_rel") != PINNED_NVFP4_LONGCTX_GEN or lc_man.get("receipt_sha256") != PINNED_NVFP4_LONGCTX_RECEIPT_SHA256:
            raise RuntimeError(f"NVFP4 longctx active manifest pin mismatch: {lc_man!r}")
        lc_receipt = _load_verified_receipt(
            packs_dir, PINNED_NVFP4_LONGCTX_RECEIPT_REL, PINNED_NVFP4_LONGCTX_RECEIPT_SHA256, "NVFP4_LONGCTX"
        )
        for pk in ("public_nvfp4_longctx_256k", "public_nvfp4_longctx_512k", "public_nvfp4_longctx_1m"):
            pinfo = lc_receipt["packs"][pk]
            _verify_pack_files_map(packs_dir / str(pinfo["pack_dir_rel"]), pinfo["files"], f"NVFP4_LONGCTX/{pk}")

        # Verify T3-sculpted Wave 3 pack (receipt uses source pack key; uploaded at public_t3_wave3_64k.pack)
        t3_rec = _load_verified_receipt(
            packs_dir, "T3_WAVE3_RECEIPT.json", PINNED_T3_WAVE3_RECEIPT_SHA256, "T3_WAVE3"
        )
        _verify_pack_files_map(
            packs_dir / "public_t3_wave3_64k.pack",
            t3_rec["packs"]["public_nvfp4_traces_64k"]["files"],
            "T3_WAVE3/public_t3_wave3_64k",
        )

        # Verify Shisuiki reasoning + agent_long packs
        sh_rec = _load_verified_receipt(
            packs_dir, "SHISUIKI_PACKS_RECEIPT.json", PINNED_SHISUIKI_RECEIPT_SHA256, "SHISUIKI"
        )
        for pk in ("public_shisuiki_reasoning_64k.pack", "public_shisuiki_agent_long_64k.pack"):
            _verify_pack_files_map(packs_dir / pk, sh_rec["packs"][pk]["files"], f"SHISUIKI/{pk}")

        # Verify Nebius Inkling-2-Small SciCharts/Graphics 64K pack
        sci_rec = _load_verified_receipt(
            packs_dir, "NEBIUS_SCICHARTS_RECEIPT.json", PINNED_NEBIUS_SCICHARTS_RECEIPT_SHA256, "NEBIUS_SCICHARTS"
        )
        _verify_pack_files_map(
            packs_dir / str(sci_rec["pack_name"]), sci_rec["files"], "NEBIUS_SCICHARTS"
        )

        # Verify Nebius Inkling-2-Small 256K/512K long-context packs
        nlc_rec = _load_verified_receipt(
            packs_dir, "NEBIUS_LONGCTX_RECEIPT.json", PINNED_NEBIUS_LONGCTX_RECEIPT_SHA256, "NEBIUS_LONGCTX"
        )
        for pk in ("public_nebius_small_longctx_256k.pack", "public_nebius_small_longctx_512k.pack"):
            _verify_pack_files_map(packs_dir / pk, nlc_rec["packs"][pk]["files"], f"NEBIUS_LONGCTX/{pk}")


def _validate_mix_specs(specs: list[str]) -> str:
    for s in specs:
        p = Path(s.rsplit(":", 1)[0])
        if not (p / "manifest.json").is_file():
            raise FileNotFoundError(f"Missing required training pack manifest: {p / 'manifest.json'}")
    return ",".join(specs)


def _build_public_mix_spec(packs_dir: Path, *, mode: str, include_existing_native_64k: bool) -> str:
    nv_64k = packs_dir / PINNED_NVFP4_GEN / "public_nvfp4_traces_64k.pack"
    if mode == "smoke":
        specs = [
            f"{nv_64k}:1",
            f"{packs_dir / 'public_bf16_short_64k.pack'}:1",
        ]
    else:
        specs = [
            f"{nv_64k}:1.0",
            f"{packs_dir / 'public_t3_wave3_64k.pack'}:2.0",
            f"{packs_dir / 'public_nebius_small_scicharts_64k.pack'}:2.0",
            f"{packs_dir / 'public_shisuiki_reasoning_64k.pack'}:1.0",
            f"{packs_dir / 'public_shisuiki_agent_long_64k.pack'}:0.25",
            f"{packs_dir / 'public_agent_nielsr_64k.pack'}:2.0",
            f"{packs_dir / 'public_bf16_short_64k.pack'}:1.0",
            f"{packs_dir / 'public_curated_code_64k.pack'}:0.75",
            f"{packs_dir / 'public_lean_code_64k.pack'}:0.75",
            f"{packs_dir / 'public_curated_prose_64k.pack'}:0.75",
            f"{packs_dir / 'public_curated_papers_64k.pack'}:1.5",
            f"{packs_dir / 'public_defensive_nist_64k.pack'}:0.35",
        ]
        if include_existing_native_64k:
            specs.append(f"{packs_dir / 'public_existing_native_64k.pack'}:1.0")
    return _validate_mix_specs(specs)


def _build_public_256k_mix_spec(packs_dir: Path) -> str:
    return _validate_mix_specs(
        [
            f"{packs_dir / PINNED_NVFP4_GEN / 'public_nvfp4_traces_256k.pack'}:1.0",
            f"{packs_dir / PINNED_NVFP4_LONGCTX_GEN / 'public_nvfp4_longctx_256k.pack'}:1.0",
            f"{packs_dir / 'public_nebius_small_longctx_256k.pack'}:2.0",
        ]
    )


def _build_public_512k_mix_spec(packs_dir: Path) -> str:
    return _validate_mix_specs(
        [
            f"{packs_dir / PINNED_NVFP4_LONGCTX_GEN / 'public_nvfp4_longctx_512k.pack'}:1.0",
            f"{packs_dir / 'public_nebius_small_longctx_512k.pack'}:1.5",
        ]
    )


def _build_public_1m_mix_spec(packs_dir: Path) -> str:
    return _validate_mix_specs(
        [
            f"{packs_dir / 'public_existing_native_1m.pack'}:1.0",
            f"{packs_dir / PINNED_NVFP4_LONGCTX_GEN / 'public_nvfp4_longctx_1m.pack'}:2.0",
        ]
    )


def _scan_checkpoint_markers(out_dir: Path) -> dict[str, tuple[int, int]]:
    """Return mtime_ns + size map of all committed resume meta.json and final metrics.json markers."""
    markers: dict[str, tuple[int, int]] = {}
    if not out_dir.is_dir():
        return markers
    for pat in ("*/resume/step-*/meta.json", "*/export/final/metrics.json", "step0_verify/step0_metrics.json", "*/eval_metrics.json"):
        for fp in out_dir.glob(pat):
            if fp.is_file() and not fp.is_symlink():
                st = fp.stat()
                markers[fp.relative_to(out_dir).as_posix()] = (int(st.st_mtime_ns), int(st.st_size))
    return markers


app = modal.App("synhalo-public-t3-qah")
base_vol = modal.Volume.from_name("synhalo-public-v945", create_if_missing=False, version=2)
qah_vol = modal.Volume.from_name("synhalo-t3-qah", create_if_missing=True, version=2)
run_leases = modal.Dict.from_name("synhalo-t3-qah-leases", create_if_missing=True)
hf_secret = modal.Secret.from_name("synhalo-hf-token")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("g++", "git", "zstd", "ca-certificates")
    .pip_install(
        "torch==2.14.1",
        index_url="https://download.pytorch.org/whl/cu130",
    )
    .pip_install(
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
        "huggingface_hub>=0.26.0",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONSAFEPATH": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        str(TRELLIS_DIR),
        remote_path="/workspace/trellis",
        ignore=["**/__pycache__", "**/*.pyc", "**/*.pt"],
    )
)


@app.function(
    image=image,
    gpu="B200:2",
    cpu=32.0,
    memory=327680,          # 320 GiB host RAM -> fits Phase 1 int16 CPU offload + Phase 2 1M save_ac_on_cpu
    ephemeral_disk=524288,  # 512 GiB ephemeral local disk -> ample room for base + Run 4 + packs + checkpoints
    max_containers=1,       # Exclusive single-container concurrency -> prevents concurrent same-run_id collisions & double billing
    timeout=43200,          # 12h per invocation; live checkpoint commits persist every save_every steps
    secrets=[hf_secret],
    volumes={"/vol_base": base_vol, "/vol_qah": qah_vol},
)
def run_t3_qah_on_b200x2(
    mode: str = "smoke",
    run_id: str = "t3-qah-b200x2-smoke1",
    run4_revision: str = "",
    fp8_student_moe: bool = False,
    ac_mode: str = "cheap",
    cache_indices: bool = True,
    distill_chunk: int = 8192,
    q_chunk: int = 8192,
    smoke_steps: int = 5,
    smoke_ga: int = 16,
    p1_steps: int = 1440,
    p1_ga: int = 32,
    p1_warmup: int = 60,
    p1_resnap_every: int = 8,
    p1_eval_every: int = 200,
    p1_save_every: int = 120,
    p2a_steps: int = 27,
    p2a_warmup: int = 4,
    p2_steps: int = 12,
    p2_warmup: int = 4,
    p3_steps: int = 402,
    p3_warmup: int = 20,
    p3_eval_every: int = 100,
    p3_save_every: int = 100,
    include_existing_native_64k: bool = False,
    enable_phase2a_256k: bool = True,
    sync_offload_state: str = "auto",
) -> dict[str, Any]:
    os.umask(0o077)
    t0 = time.time()

    if mode not in ("verify-step0", "smoke", "production"):
        raise ValueError(f"Unsupported mode={mode!r}")
    run_id = _validate_run_id(run_id)
    run4_rev = _validate_hex40(run4_revision, "--run4-revision")
    packs_rev = PINNED_PACKS_REVISION
    for name, val in (
        ("distill_chunk", distill_chunk),
        ("q_chunk", q_chunk),
        ("smoke_steps", smoke_steps),
        ("smoke_ga", smoke_ga),
        ("p1_steps", p1_steps),
        ("p1_ga", p1_ga),
        ("p1_eval_every", p1_eval_every),
        ("p1_save_every", p1_save_every),
        ("p2a_steps", p2a_steps),
        ("p2_steps", p2_steps),
        ("p3_steps", p3_steps),
        ("p3_eval_every", p3_eval_every),
        ("p3_save_every", p3_save_every),
    ):
        if int(val) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be > 0, got {val!r}")
    for name, val in (
        ("p1_warmup", p1_warmup),
        ("p1_resnap_every", p1_resnap_every),
        ("p2a_warmup", p2a_warmup),
        ("p2_warmup", p2_warmup),
        ("p3_warmup", p3_warmup),
    ):
        if int(val) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be >= 0, got {val!r}")

    sync_mode = str(sync_offload_state).strip().lower()
    if sync_mode == "auto":
        eff_sync_offload = mode == "production"
    elif sync_mode in ("1", "true", "yes"):
        eff_sync_offload = True
    elif sync_mode in ("0", "false", "no"):
        eff_sync_offload = False
    else:
        raise ValueError(f"Invalid --sync-offload-state={sync_offload_state!r}; expected auto|true|false")

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("Missing HF_TOKEN in Modal secret 'synhalo-hf-token'")

    # Scrub HF token from ALL child process environments upfront (including nvidia-smi & trainer).
    clean_base_env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}

    base_vol.reload()
    base_vol_root = Path("/vol_base").resolve()
    nvme_root = Path("/tmp/t3_qah_nvme")
    nvme_root.mkdir(parents=True, exist_ok=True)
    _assert_no_symlinks_under(nvme_root)

    free_nvme_gb = shutil.disk_usage(nvme_root).free / 1e9
    min_req_gb = 220.0 if mode == "production" else 100.0
    print(f"[Modal B200x2] mode={mode} run_id={run_id} disk_free={free_nvme_gb:.1f} GB (min={min_req_gb:.0f} GB)", flush=True)
    if free_nvme_gb < min_req_gb:
        raise RuntimeError(f"Insufficient ephemeral disk ({free_nvme_gb:.1f} GB < {min_req_gb:.0f} GB)")

    subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"],
        env=clean_base_env,
        check=True,
    )
    subprocess.run(
        [
            "python3",
            "-c",
            (
                "import os, sys, torch, triton; "
                "sys.path.insert(0, '/workspace/trellis'); "
                "from heal.fast_kernels import _probe_torch_grouped_mm; "
                "cap = torch.cuda.get_device_capability(0); "
                "gmm = _probe_torch_grouped_mm(torch.device('cuda:0')); "
                "print(f'[HW Probe] torch={torch.__version__} triton={triton.__version__} "
                "sm={cap[0]}.{cap[1]} ncpu={os.cpu_count()} grouped_mm(fwd,dx,dw)={gmm}', flush=True)"
            ),
        ],
        env=clean_base_env,
        check=True,
    )

    # 0. Acquire atomic cross-launch exclusive lease for `run_id` BEFORE reloading/reading `qah_vol`!
    lease_token = f"{os.environ.get('MODAL_TASK_ID', 'local')}:{os.getpid()}:{time.time_ns()}"
    lease_acquired = bool(
        run_leases.put(
            run_id,
            {"token": lease_token, "mode": mode, "started_at": round(time.time(), 1)},
            skip_if_exists=True,
        )
    )
    if not lease_acquired:
        holder = run_leases.get(run_id)
        raise RuntimeError(
            f"Refusing concurrent launch: run_id={run_id!r} already holds an active cross-launch lease: {holder!r}"
        )

    publish_succeeded = False
    try:
        # Reload volume strictly INSIDE the acquired lease so we never inspect a stale pre-lease view!
        qah_vol.reload()
        qah_vol_root = Path("/vol_qah").resolve()

        # Enforce run-ID mode & configuration compatibility BEFORE touching vol_out_dir!
        vol_out_dir = qah_vol_root / "runs" / run_id
        run_lock_contract: dict[str, Any] = {
            "mode": mode,
            "run4_revision": run4_rev,
            "packs_revision": packs_rev,
            "include_existing_native_64k": bool(include_existing_native_64k),
            "enable_phase2a_256k": bool(enable_phase2a_256k),
            "fp8_student_moe": bool(fp8_student_moe),
        }
        if mode == "smoke":
            run_lock_contract.update(
                {
                    "smoke_steps": int(smoke_steps),
                    "smoke_ga": int(smoke_ga),
                }
            )
        elif mode == "production":
            run_lock_contract.update(
                {
                    "p1_steps": int(p1_steps),
                    "p1_ga": int(p1_ga),
                    "p1_warmup": int(p1_warmup),
                    "p1_resnap_every": int(p1_resnap_every),
                    "p2a_steps": int(p2a_steps),
                    "p2a_warmup": int(p2a_warmup),
                    "p2_steps": int(p2_steps),
                    "p2_warmup": int(p2_warmup),
                    "p3_steps": int(p3_steps),
                    "p3_warmup": int(p3_warmup),
                }
            )
        if vol_out_dir.exists():
            v_fd = _ensure_dir_fd_nofollow(vol_out_dir, create=False)
            try:
                try:
                    lf_fd = os.open(RUN_MODE_LOCK_FILE, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=v_fd)
                except FileNotFoundError:
                    if any(vol_out_dir.iterdir()):
                        raise RuntimeError(
                            f"Refusing to reuse non-empty run directory missing {RUN_MODE_LOCK_FILE}: {vol_out_dir}"
                        )
                else:
                    with os.fdopen(lf_fd, "rb") as lfh:
                        existing_lock = json.loads(lfh.read().decode("utf-8"))
                    if existing_lock != run_lock_contract:
                        raise RuntimeError(
                            f"Refusing incompatible run-ID reuse for {run_id!r}: "
                            f"existing={existing_lock!r} != current={run_lock_contract!r}"
                        )
            finally:
                os.close(v_fd)

        # Safe to release lease on pre-execution errors (no volume writes yet) or after verified final publish!
        publish_flag = [True]
        try:
            res = _execute_leased_t3_qah(
                mode=mode,
                run_id=run_id,
                run4_rev=run4_rev,
                packs_rev=packs_rev,
                eff_sync_offload=eff_sync_offload,
                hf_token=hf_token,
                clean_base_env=clean_base_env,
                base_vol_root=base_vol_root,
                nvme_root=nvme_root,
                vol_out_dir=vol_out_dir,
                run_lock_contract=run_lock_contract,
                fp8_student_moe=fp8_student_moe,
                ac_mode=ac_mode,
                cache_indices=cache_indices,
                distill_chunk=distill_chunk,
                q_chunk=q_chunk,
                smoke_steps=smoke_steps,
                smoke_ga=smoke_ga,
                p1_steps=p1_steps,
                p1_ga=p1_ga,
                p1_warmup=p1_warmup,
                p1_resnap_every=p1_resnap_every,
                p1_eval_every=p1_eval_every,
                p1_save_every=p1_save_every,
                p2a_steps=p2a_steps,
                p2a_warmup=p2a_warmup,
                p2_steps=p2_steps,
                p2_warmup=p2_warmup,
                p3_steps=p3_steps,
                p3_warmup=p3_warmup,
                p3_eval_every=p3_eval_every,
                p3_save_every=p3_save_every,
                include_existing_native_64k=include_existing_native_64k,
                enable_phase2a_256k=enable_phase2a_256k,
                t0=t0,
                publish_ok_flag=publish_flag,
            )
        finally:
            publish_succeeded = bool(publish_flag[0])
        return res
    finally:
        # Release lease ONLY if publication completed cleanly (or never started modifying the volume);
        # if final commit raised, retain the lease to block subsequent launches from reading partial state!
        if publish_succeeded:
            cur_lease = run_leases.get(run_id)
            if isinstance(cur_lease, dict) and cur_lease.get("token") == lease_token:
                run_leases.pop(run_id, None)


def _execute_leased_t3_qah(
    *,
    mode: str,
    run_id: str,
    run4_rev: str,
    packs_rev: str,
    eff_sync_offload: bool,
    hf_token: str,
    clean_base_env: dict[str, str],
    base_vol_root: Path,
    nvme_root: Path,
    vol_out_dir: Path,
    run_lock_contract: dict[str, Any],
    fp8_student_moe: bool,
    ac_mode: str,
    cache_indices: bool,
    distill_chunk: int,
    q_chunk: int,
    smoke_steps: int,
    smoke_ga: int,
    p1_steps: int,
    p1_ga: int,
    p1_warmup: int,
    p1_resnap_every: int,
    p1_eval_every: int,
    p1_save_every: int,
    p2a_steps: int,
    p2a_warmup: int,
    p2_steps: int,
    p2_warmup: int,
    p3_steps: int,
    p3_warmup: int,
    p3_eval_every: int,
    p3_save_every: int,
    include_existing_native_64k: bool,
    enable_phase2a_256k: bool,
    t0: float,
    publish_ok_flag: list[bool],
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download, snapshot_download

    hf_cache_dir = nvme_root / ".hf_cache"
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage & SHA-256 verify intact base Inkling-2-Mini@fcd43a42 onto local disk.
    shipped_dir = nvme_root / "shipped_base"
    shipped_dir.mkdir(parents=True, exist_ok=True)
    vol_cached_base = base_vol_root / "models" / "Inkling-2-Mini"
    for fname, want_sha in (
        ("config.json", PINNED_BASE_CONFIG_SHA256),
        ("model-00001-of-00001.safetensors", PINNED_BASE_CKPT_SHA256),
    ):
        dst = shipped_dir / fname
        if dst.is_file() and not dst.is_symlink() and _sha256_file(dst) == want_sha:
            print(f"[Base] Cached on local disk verified: {fname}", flush=True)
            continue
        cached_src = vol_cached_base / fname
        if cached_src.is_file() and not cached_src.is_symlink():
            print(f"[Base] Copying {fname} from synhalo-public-v945 volume -> local disk...", flush=True)
            tmp_dst = shipped_dir / f".{fname}.copy.{os.getpid()}.tmp"
            shutil.copy2(cached_src, tmp_dst)
            if _sha256_file(tmp_dst) == want_sha:
                os.replace(tmp_dst, dst)
                print(f"[Base] Verified volume copy: {fname}", flush=True)
                continue
            tmp_dst.unlink(missing_ok=True)
            print(f"[Base] Volume copy hash mismatch for {fname}; downloading pinned HF revision...", flush=True)
        print(f"[Base] Downloading {fname} from {PINNED_BASE_REPO}@{PINNED_BASE_REVISION[:12]}...", flush=True)
        hf_hub_download(
            repo_id=PINNED_BASE_REPO,
            filename=fname,
            revision=PINNED_BASE_REVISION,
            local_dir=str(shipped_dir),
            cache_dir=str(hf_cache_dir),
            token=hf_token,
        )
        if (shipped_dir / ".cache").exists():
            shutil.rmtree(shipped_dir / ".cache")
        got_sha = _sha256_file(dst)
        if got_sha != want_sha:
            raise RuntimeError(f"Base {fname} SHA-256 mismatch after HF download: {got_sha} != {want_sha}")
    _assert_no_symlinks_under(shipped_dir)

    # 2. Download & verify Run 4 sculpted T3 bundle + pinned T3 basis (exact directory coverage!).
    run4_dir = nvme_root / f"run4_{run4_rev[:12]}"
    if run4_dir.exists():
        shutil.rmtree(run4_dir)
    run4_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Run4] Downloading {PINNED_RUN4_REPO}@{run4_rev[:12]}...", flush=True)
    snapshot_download(
        repo_id=PINNED_RUN4_REPO,
        repo_type="model",
        revision=run4_rev,
        local_dir=str(run4_dir),
        cache_dir=str(hf_cache_dir),
        token=hf_token,
    )
    if (run4_dir / ".cache").exists():
        shutil.rmtree(run4_dir / ".cache")
    basis_path = _verify_staged_run4_and_basis(run4_dir)
    print(f"[Run4] Verified exact 175/175 SHA256SUMS + 0 unlisted weights + quant_artifacts_sha256 + T3 basis!", flush=True)

    # 3. Download & verify clean 600.87M public heal packs at compiled-in pinned commit SHA.
    packs_dir = nvme_root / f"packs_{packs_rev[:12]}"
    if packs_dir.exists():
        shutil.rmtree(packs_dir)
    packs_dir.mkdir(parents=True, exist_ok=True)
    allow_patterns: list[str] | None = None
    if mode == "verify-step0":
        allow_patterns = [
            "public_held1_raw_64k.pack/**",
            "public_held1_replies_64k.pack/**",
        ]
    elif mode == "smoke":
        allow_patterns = [
            "NVFP4_TRACES_ACTIVE_MANIFEST.json",
            PINNED_NVFP4_RECEIPT_REL,
            "public_held1_raw_64k.pack/**",
            "public_held1_replies_64k.pack/**",
            "public_bf16_short_64k.pack/**",
            f"{PINNED_NVFP4_GEN}/public_nvfp4_traces_64k.pack/**",
        ]
    ignore_patterns = [
        "openrouter_packs_gen*",
        "openrouter_packs_gen*/**",
        "OPENROUTER_PACKS_ACTIVE_MANIFEST.json",
        "*.lock",
        "*.partial",
    ]
    print(f"[Packs] Downloading {PINNED_PACKS_REPO}@{packs_rev[:12]} (mode={mode})...", flush=True)
    snapshot_download(
        repo_id=PINNED_PACKS_REPO,
        repo_type="dataset",
        revision=packs_rev,
        local_dir=str(packs_dir),
        cache_dir=str(hf_cache_dir),
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        token=hf_token,
    )
    if (packs_dir / ".cache").exists():
        shutil.rmtree(packs_dir / ".cache")
    _verify_staged_packs(packs_dir, mode=mode, enable_phase2a_256k=enable_phase2a_256k)
    print(f"[Packs] Verified clean public packs + receipt SHA-256 + NVFP4 pack file hashes!", flush=True)

    # 4. Restore prior run state from Modal Volume -> local disk & stamp MODAL_RUN_MODE.json.
    nvme_out_dir = nvme_root / "runs" / run_id
    if nvme_out_dir.exists():
        shutil.rmtree(nvme_out_dir)
    nvme_out_dir.mkdir(parents=True, exist_ok=True)
    if vol_out_dir.is_dir():
        n_rest, b_rest, _ = _copy_tree_dirfd_nofollow(vol_out_dir, nvme_out_dir, include_offload_state=True)
        print(f"[Resume] Restored {n_rest} files ({b_rest / 1e9:.2f} GB) from synhalo-t3-qah volume.", flush=True)
    lock_bytes = (json.dumps(run_lock_contract, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _write_file_atomic_dirfd(nvme_out_dir, RUN_MODE_LOCK_FILE, lock_bytes)
    # Mark volume dirty BEFORE the very first volume write/commit so any commit failure retains the lease!
    publish_ok_flag[0] = False
    _write_file_atomic_dirfd(vol_out_dir, RUN_MODE_LOCK_FILE, lock_bytes)
    qah_vol.commit()

    # 5. Build scrubbed subprocess env (HF_TOKEN stripped) and run with live checkpoint publishing!
    sub_env = dict(clean_base_env)
    sub_env.update(
        {
            "HEAL_SHIPPED_DIRECTORY": str(shipped_dir),
            "HEAL_PUBLIC_FIT_DIR": str(run4_dir),
            "HEAL_TEACHER_SCULPTOR_BASIS": str(basis_path),
            "HEAL_PUBLIC_EVAL_PACK": str(packs_dir / "public_held1_replies_64k.pack"),
            "HEAL_PUBLIC_RAW_EVAL_PACK": str(packs_dir / "public_held1_raw_64k.pack"),
            "HEAL_WORK_ROOT": str(nvme_root / "work"),
            "HEAL_OUTPUT_DIRECTORY": str(nvme_out_dir),
            "HEAL_RUN_ID": run_id,
            "HEAL_NUM_GPUS": "2",
            "HEAL_PP_SIZE": "2",
            "HEAL_OMP_NUM_THREADS": "16",
            "HEAL_CPU_ADAMW_THREADS": "16",
            "HEAL_KV_QUANT_MODE": "glob8_k4_v3_pk8",
            "HEAL_KV_QUANT_PROB": "0.85",
            "HEAL_KV_QUANT_SIGN_SEED": "20261201",
            "HEAL_AC_MODE": str(ac_mode),
            "HEAL_BF16_WEIGHT_CACHE": ("none" if fp8_student_moe else "all"),
            "HEAL_FP8_STUDENT_MOE": ("1" if fp8_student_moe else "0"),
            "HEAL_FP8_WEIGHT_CACHE": ("all" if fp8_student_moe else "none"),
            "HEAL_CACHE_INDICES": ("1" if cache_indices else "0"),
            "HEAL_DISTILL_CHUNK": str(int(distill_chunk)),
            "HEAL_Q_CHUNK": str(int(q_chunk)),
            "HEAL_DEFER_TRELLIS_BWD": "1",
            "HEAL_PP_SCHEDULE": "ts-1f1b",
            "HEAL_ALLOW_MISSING_OFFLOAD_RESUME": ("0" if eff_sync_offload else "1"),
            "HEAL_SMOKE_STEPS": str(int(smoke_steps)),
            "HEAL_SMOKE_GA": str(int(smoke_ga)),
            "HEAL_SMOKE_WAVE_SIZE": "2",
            "HEAL_P1_STEPS": str(int(p1_steps)),
            "HEAL_P1_WARMUP": str(int(p1_warmup)),
            "HEAL_P1_RESNAP_EVERY": str(int(p1_resnap_every)),
            "HEAL_P1_EVAL_EVERY": str(int(p1_eval_every)),
            "HEAL_P1_SAVE_EVERY": str(int(p1_save_every)),
            "HEAL_P1_GA": str(int(p1_ga)),
            "HEAL_P1_WAVE": "2",
            "HEAL_P2A_STEPS": str(int(p2a_steps)),
            "HEAL_P2A_WARMUP": str(int(p2a_warmup)),
            "HEAL_P2_STEPS": str(int(p2_steps)),
            "HEAL_P2_WARMUP": str(int(p2_warmup)),
            "HEAL_P3_STEPS": str(int(p3_steps)),
            "HEAL_P3_WARMUP": str(int(p3_warmup)),
            "HEAL_P3_EVAL_EVERY": str(int(p3_eval_every)),
            "HEAL_P3_SAVE_EVERY": str(int(p3_save_every)),
        }
    )
    if mode in ("smoke", "production"):
        sub_env["HEAL_PUBLIC_P1_MIX"] = _build_public_mix_spec(
            packs_dir, mode=mode, include_existing_native_64k=include_existing_native_64k
        )
    if mode == "production":
        sub_env["HEAL_PUBLIC_ULTRA_1M_PACK"] = _build_public_1m_mix_spec(packs_dir)
        if enable_phase2a_256k:
            sub_env["HEAL_PUBLIC_256K_PACK"] = _build_public_256k_mix_spec(packs_dir)

    launcher = Path("/workspace/trellis/heal/run_public_t3_qah.sh")
    if not launcher.is_file():
        raise FileNotFoundError(f"Missing launcher inside container image: {launcher}")

    sync_lock = threading.Lock()
    stop_event = threading.Event()
    last_markers = _scan_checkpoint_markers(nvme_out_dir)

    def _verify_export_dir_on_volume(vol_dir: Path, rel_exp_dir: Path, kept_rel: set[Path]) -> bool:
        rel_sums = rel_exp_dir / "SHA256SUMS"
        if rel_sums not in kept_rel:
            return False
        sums_p = vol_dir / rel_sums
        if not sums_p.is_file() or sums_p.is_symlink():
            return False
        lines = [ln for ln in sums_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return False
        for raw_ln in lines:
            m = _SHA256SUMS_LINE_RE.match(raw_ln)
            if not m:
                return False
            want_d, fn = m.group(1), m.group(2)
            rel_exp_f = rel_exp_dir / fn
            fp = vol_dir / rel_exp_f
            if rel_exp_f not in kept_rel or not fp.is_file() or fp.is_symlink() or _sha256_file(fp) != want_d:
                return False
        return True

    def _verify_file_content_parity(src_dir: Path, vol_dir: Path, rel: Path, kept_rel: set[Path]) -> bool:
        if rel not in kept_rel:
            return False
        sf = src_dir / rel
        vf = vol_dir / rel
        if not sf.is_file() or sf.is_symlink() or not vf.is_file() or vf.is_symlink():
            return False
        return _sha256_file(sf) == _sha256_file(vf)

    def _verify_retained_resumes_on_volume(src_dir: Path, vol_dir: Path, kept_rel: set[Path]) -> bool:
        """Verify EVERY retained resume/step-K and final export in `kept_rel` has full content parity on `vol_dir`!

        Checks content SHA-256 parity between `src_dir` and `vol_dir` for meta.json, trainer_stage*.pt,
        rng_rank*.pt, required offload_stage*.pt, plus live export/step-K/SHA256SUMS verification.
        For any phase whose existing volume resume would be pruned via a completed final export, also
        verifies `export/final/metrics.json` content parity + completeness and `export/final/SHA256SUMS`.
        """
        retained_step_dirs: set[Path] = set()
        for rel in kept_rel:
            parts = rel.parts
            if len(parts) >= 4 and parts[1] == "resume" and parts[2].startswith("step-"):
                retained_step_dirs.add(Path(parts[0]) / "resume" / parts[2])

        # Never prune a phase's existing durable resume unless `kept_rel` retains either a verified replacement
        # resume OR a complete, content-verified `export/final` (metrics.json + SHA256SUMS) for that phase!
        for vol_meta in vol_dir.glob("*/resume/step-*/meta.json"):
            phase_name = vol_meta.parent.parent.parent.name
            has_retained_resume = any(d.parts[0] == phase_name for d in retained_step_dirs)
            if has_retained_resume:
                continue
            rel_fin_dir = Path(phase_name) / "export" / "final"
            rel_fin_metrics = rel_fin_dir / "metrics.json"
            if not _verify_file_content_parity(src_dir, vol_dir, rel_fin_metrics, kept_rel):
                return False
            try:
                fin_doc = json.loads((vol_dir / rel_fin_metrics).read_text(encoding="utf-8"))
                if int(fin_doc["completed_steps"]) <= 0 or not fin_doc.get("selected_mode"):
                    return False
            except Exception:
                return False
            if not _verify_export_dir_on_volume(vol_dir, rel_fin_dir, kept_rel):
                return False

        for rel_step_dir in sorted(retained_step_dirs):
            rel_meta = rel_step_dir / "meta.json"
            if not _verify_file_content_parity(src_dir, vol_dir, rel_meta, kept_rel):
                return False
            rmeta = json.loads((vol_dir / rel_meta).read_text(encoding="utf-8"))
            phase_rel = Path(rel_step_dir.parts[0])
            step_name = rel_step_dir.parts[2]
            rel_exp_dir = phase_rel / "export" / step_name
            if not _verify_export_dir_on_volume(vol_dir, rel_exp_dir, kept_rel):
                return False
            pp_sz = int(rmeta["pp_size"])
            dp_sz = int(rmeta["dp_size"])
            if pp_sz != 2 or dp_sz != 1:
                return False
            for s_id in range(pp_sz):
                if not _verify_file_content_parity(src_dir, vol_dir, rel_step_dir / f"trainer_stage{s_id}.pt", kept_rel):
                    return False
                if eff_sync_offload and bool(rmeta.get("saved_offload_state", False)):
                    if not _verify_file_content_parity(src_dir, vol_dir, rel_step_dir / f"offload_stage{s_id}.pt", kept_rel):
                        return False
            for r_id in range(pp_sz * dp_sz):
                if not _verify_file_content_parity(src_dir, vol_dir, rel_step_dir / f"rng_rank{r_id}.pt", kept_rel):
                    return False
        return True

    def _publish_durable(tag: str, *, allow_prune: bool) -> None:
        with sync_lock:
            n_cp, b_cp, kept = _copy_tree_dirfd_nofollow(
                nvme_out_dir, vol_out_dir, include_offload_state=eff_sync_offload
            )
            if n_cp > 0:
                qah_vol.commit()
            n_pruned = 0
            if allow_prune:
                if not _verify_retained_resumes_on_volume(nvme_out_dir, vol_out_dir, kept):
                    raise RuntimeError(
                        f"Final volume resume/export content verification failed for {vol_out_dir}; "
                        "refusing to prune or release cross-launch lease!"
                    )
                n_pruned = _prune_tree_dirfd_nofollow(
                    vol_out_dir, kept, include_offload_state=eff_sync_offload
                )
                if n_pruned > 0:
                    qah_vol.commit()
            if n_cp > 0 or n_pruned > 0:
                print(
                    f"[Persist:{tag}] Committed {n_cp} new/updated files ({b_cp / 1e9:.2f} GB), pruned {n_pruned} superseded files.",
                    flush=True,
                )

    def _watcher() -> None:
        nonlocal last_markers
        while not stop_event.wait(30.0):
            try:
                cur_markers = _scan_checkpoint_markers(nvme_out_dir)
                if cur_markers != last_markers:
                    _publish_durable("checkpoint", allow_prune=False)
                    last_markers = cur_markers
            except Exception as exc:
                print(f"[Persist:watcher] Non-fatal sync warning: {type(exc).__name__}: {exc}", flush=True)

    watch_thread = threading.Thread(target=_watcher, daemon=True)
    watch_thread.start()

    rc_code = -1
    try:
        print(f"[Launch] bash {launcher} --mode {mode}", flush=True)
        proc = subprocess.Popen(["bash", str(launcher), "--mode", mode], env=sub_env)
        rc_code = int(proc.wait())
        if rc_code != 0:
            raise RuntimeError(f"run_public_t3_qah.sh --mode {mode} exited with code {rc_code}")
    finally:
        stop_event.set()
        watch_thread.join(timeout=120.0)
        _publish_durable("final", allow_prune=True)
        publish_ok_flag[0] = True

    trellis_sha256s = {
        rel: _sha256_file(Path("/workspace/trellis") / rel)
        for rel in (
            "reference/config.py",
            "heal/standalone_model.py",
            "heal/standalone_train.py",
            "heal/run_public_t3_qah.sh",
        )
    }
    summary: dict[str, Any] = {
        "mode": mode,
        "run_id": run_id,
        "run4_revision": run4_rev,
        "packs_revision": packs_rev,
        "trellis_sha256s": trellis_sha256s,
        "returncode": rc_code,
        "wall_seconds": round(time.time() - t0, 1),
        "volume_path": f"vol://synhalo-t3-qah/runs/{run_id}",
    }
    for rel_json in (
        "step0_verify/step0_metrics.json",
        "step0_replies_eval/eval_metrics.json",
        "smoke/export/final/metrics.json",
        "smoke_reload/eval_metrics.json",
        "phase1/export/final/metrics.json",
        "phase2a_256k/export/final/metrics.json",
        "phase2/export/final/metrics.json",
        "phase3/export/final/metrics.json",
        "final_reload/eval_metrics.json",
    ):
        fp = nvme_out_dir / rel_json
        if fp.is_file():
            summary[rel_json] = json.loads(fp.read_text(encoding="utf-8"))
    return summary


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    run_id: str = "t3-qah-b200x2-smoke1",
    run4_revision: str = "",
    fp8_student_moe: bool = False,
    ac_mode: str = "cheap",
    cache_indices: bool = True,
    distill_chunk: int = 8192,
    q_chunk: int = 8192,
    smoke_steps: int = 5,
    smoke_ga: int = 16,
    p1_steps: int = 1440,
    p1_ga: int = 32,
    p1_warmup: int = 60,
    p1_resnap_every: int = 8,
    p1_eval_every: int = 200,
    p1_save_every: int = 120,
    p2a_steps: int = 27,
    p2a_warmup: int = 4,
    p2_steps: int = 12,
    p2_warmup: int = 4,
    p3_steps: int = 402,
    p3_warmup: int = 20,
    p3_eval_every: int = 100,
    p3_save_every: int = 100,
    include_existing_native_64k: bool = False,
    enable_phase2a_256k: bool = True,
    sync_offload_state: str = "auto",
) -> None:
    res = run_t3_qah_on_b200x2.remote(
        mode=mode,
        run_id=run_id,
        run4_revision=run4_revision,
        fp8_student_moe=fp8_student_moe,
        ac_mode=ac_mode,
        cache_indices=cache_indices,
        distill_chunk=distill_chunk,
        q_chunk=q_chunk,
        smoke_steps=smoke_steps,
        smoke_ga=smoke_ga,
        p1_steps=p1_steps,
        p1_ga=p1_ga,
        p1_warmup=p1_warmup,
        p1_resnap_every=p1_resnap_every,
        p1_eval_every=p1_eval_every,
        p1_save_every=p1_save_every,
        p2a_steps=p2a_steps,
        p2a_warmup=p2a_warmup,
        p2_steps=p2_steps,
        p2_warmup=p2_warmup,
        p3_steps=p3_steps,
        p3_warmup=p3_warmup,
        p3_eval_every=p3_eval_every,
        p3_save_every=p3_save_every,
        include_existing_native_64k=include_existing_native_64k,
        enable_phase2a_256k=enable_phase2a_256k,
        sync_offload_state=sync_offload_state,
    )
    print(json.dumps(res, indent=2))

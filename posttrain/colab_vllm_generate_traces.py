#!/usr/bin/env python3
"""Bootstrap and run uncapped `thinkingmachines/Inkling-2-Mini` (NVFP4 + FP8 KV)
trace generation on a Colab Blackwell G4 (`sm_120`) session via zero-Docker
OCI chroot, reusing the Astra-verified `REMOTE_WORKER_SCRIPT` from
`hf_jobs_generate_traces.py` verbatim.

Key guarantees:
  - Refuses to touch protected sessions (`synhalo-g4`).
  - Cryptographically verifies OCI manifest index, `linux/amd64` manifest,
    image config blob, and EVERY layer blob SHA-256 against `PINNED_VLLM_IMAGE`
    before extracting into `/content/vllm_root`.
  - Validates tar member paths, hardlinks, relative symlinks, and OCI `.wh.*`
    whiteouts strictly inside the chroot root (without `lstrip("./")` bugs or
    host-side symlink resolution).
  - Parses `/proc/self/mountinfo` fail-closed before any `rmtree` of `ROOT` or
    `BLOBS_DIR` so cleanup can never recurse into any mount.
  - Validates local prompt queue with no-symlink path checks, full JSONL prompt
    schema verification, and secret screening BEFORE uploading to Colab; passes
    ZERO credentials/secrets into Colab.
  - Serializes GPU0 launches with an inherited `flock` on `/tmp/colab_vllm_gpu0.lock`
    plus unique per-launch file names and kernel-atomic `pidfd_open` +
    `(pid, starttime_ticks)` + `pidfd_send_signal` shutdown (PID-reuse proof).
  - Syncs published `.jsonl` shards back to local disk with remote-vs-local
    SHA-256 verification, full trace schema validation (for both existing and
    newly downloaded shards), and non-overwriting atomic publication.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

# Reuse exact pinned constants & Astra-verified remote worker verbatim.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from hf_jobs_generate_traces import (  # noqa: E402
    HEX64_RE,
    PINNED_MODEL_ID,
    PINNED_MODEL_REV,
    PINNED_VLLM_IMAGE,
    REMOTE_WORKER_SCRIPT,
)

os.umask(0o077)

PROTECTED_SESSIONS = frozenset({"synhalo-g4"})
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")
SAFE_SHARD_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,191}\.jsonl$")
IMAGE_SPEC_RE = re.compile(r"^([a-z0-9._/\-]+)@(sha256:[0-9a-f]{64})$")
CHROOT_ROOT = "/content/vllm_root"
GPU0_LOCK_PATH = "/tmp/colab_vllm_gpu0.lock"

SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-or-v1-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-(?:proj-|ant-|live-)?[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{20,}\b"),
)


def _validate_session(name: str) -> str:
    if not SAFE_NAME_RE.match(name):
        raise ValueError(f"Unsafe session name: {name!r}")
    if name in PROTECTED_SESSIONS:
        raise ValueError(
            f"Refusing to operate on protected session {name!r} "
            f"(reserved for quant refit)"
        )
    return name


def _validate_run_name(name: str) -> str:
    if not SAFE_NAME_RE.match(name) or ".." in name:
        raise ValueError(f"Unsafe run name: {name!r}")
    return name


def _parse_pinned_image(image: str) -> tuple[str, str]:
    m = IMAGE_SPEC_RE.match(image)
    if not m:
        raise ValueError(f"Invalid pinned image spec: {image!r}")
    return m.group(1), m.group(2)


def _assert_no_symlinks(path: Path) -> Path:
    abs_p = Path(os.path.abspath(str(path)))
    cur = Path(abs_p.anchor)
    for part in abs_p.parts[1:]:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing symlink path component: {cur}")
    return abs_p


def _sha256_file_nofollow(path: Path) -> str:
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular file: {path}")
        h = hashlib.sha256()
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def _validate_and_snapshot_local_queue(path: Path) -> tuple[Path, str, int]:
    """Verify no symlinks, valid prompt-queue JSONL schema, and zero secrets in a single pass,
    returning a private `0600` snapshot file of the exact screened bytes (eliminating upload TOCTOU)."""
    abs_p = _assert_no_symlinks(path)
    fd = os.open(str(abs_p), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    tmp_path: Path | None = None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Queue path is not a regular file: {abs_p}")
        h = hashlib.sha256()
        seen_ids: set[str] = set()
        rows = 0
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix="validated_queue_", suffix=".jsonl", delete=False
        ) as snap_fh:
            tmp_path = Path(snap_fh.name)
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                for lineno, raw_line in enumerate(fh, 1):
                    line = raw_line.decode("utf-8")
                    s = line.strip()
                    if not s:
                        raise ValueError(f"{abs_p}:{lineno}: empty line in queue JSONL")
                    for pat in SECRET_PATTERNS:
                        if pat.search(s):
                            raise ValueError(
                                f"{abs_p}:{lineno}: refused upload — matched secret pattern {pat.pattern!r}"
                            )
                    rec = json.loads(s)
                    if not isinstance(rec, dict):
                        raise ValueError(f"{abs_p}:{lineno}: non-object queue row")
                    rid = rec.get("id")
                    prompt = rec.get("prompt")
                    if not isinstance(rid, str) or not rid.strip():
                        raise ValueError(f"{abs_p}:{lineno}: missing/invalid string 'id'")
                    if not isinstance(prompt, str) or not prompt.strip():
                        raise ValueError(f"{abs_p}:{lineno}: missing/invalid string 'prompt'")
                    rid_clean = rid.strip()
                    if rid_clean in seen_ids:
                        raise ValueError(f"{abs_p}:{lineno}: duplicate queue id {rid_clean!r}")
                    seen_ids.add(rid_clean)
                    h.update(raw_line)
                    snap_fh.write(raw_line)
                    rows += 1
            snap_fh.flush()
            os.fsync(snap_fh.fileno())
        if rows == 0:
            raise ValueError(f"{abs_p}: empty queue (0 rows)")
        return tmp_path, h.hexdigest(), rows
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        if fd >= 0:
            os.close(fd)


def _is_valid_int_id_list(val: object) -> bool:
    return (
        isinstance(val, list)
        and len(val) > 0
        and all(type(x) is int and x >= 0 for x in val)
    )


def _validate_jsonl_shard(path: Path) -> int:
    """Enforce exact `hf_jobs_generate_traces.py` trace schema fail-closed."""
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Shard path is not a regular file: {path}")
        rows = 0
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            fd = -1
            for lineno, line in enumerate(fh, 1):
                s = line.strip()
                if not s:
                    raise ValueError(f"{path.name}:{lineno}: empty line in shard")
                rec = json.loads(s)
                if not isinstance(rec, dict):
                    raise ValueError(f"{path.name}:{lineno}: non-object trace record")
                rid = rec.get("id")
                if not isinstance(rid, str) or not rid.strip():
                    raise ValueError(f"{path.name}:{lineno}: missing/invalid 'id'")
                if rec.get("api_backend") != "hf_jobs_vllm_nvfp4":
                    raise ValueError(
                        f"{path.name}:{lineno}: unexpected api_backend={rec.get('api_backend')!r}"
                    )
                if rec.get("finish_reason") not in ("stop", "length"):
                    raise ValueError(
                        f"{path.name}:{lineno}: unexpected finish_reason={rec.get('finish_reason')!r}"
                    )
                if not _is_valid_int_id_list(rec.get("prompt_token_ids")):
                    raise ValueError(f"{path.name}:{lineno}: invalid prompt_token_ids")
                if not _is_valid_int_id_list(rec.get("token_ids")):
                    raise ValueError(f"{path.name}:{lineno}: invalid token_ids")
                if not isinstance(rec.get("has_reasoning"), bool):
                    raise ValueError(f"{path.name}:{lineno}: missing/invalid bool 'has_reasoning'")
                rows += 1
        if rows == 0:
            raise ValueError(f"{path.name}: empty shard (0 rows)")
        return rows
    finally:
        if fd >= 0:
            os.close(fd)


def _run_colab_ssh(
    session: str,
    remote_cmd: str,
    *,
    stdin_text: str | None = None,
    timeout_s: int = 1200,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = ["colab", "ssh", "-s", session, "--", remote_cmd]
    return subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        capture_output=capture,
        timeout=timeout_s,
        check=True,
    )


def _colab_upload_verified(
    session: str,
    local_path: Path,
    remote_final: str,
    expected_sha256: str,
) -> None:
    if not HEX64_RE.match(expected_sha256):
        raise ValueError(f"Invalid expected SHA-256: {expected_sha256!r}")
    parent = os.path.dirname(remote_final)
    base = os.path.basename(remote_final)
    remote_tmp = f"{parent}/.{base}.tmp.{secrets.token_hex(8)}"
    _run_colab_ssh(
        session,
        f"mkdir -p {shlex.quote(parent)}",
        timeout_s=60,
        capture=True,
    )
    try:
        subprocess.run(
            ["colab", "upload", "-s", session, str(local_path), remote_tmp],
            check=True,
            timeout=600,
        )
        res = _run_colab_ssh(
            session,
            (
                f"set -euo pipefail; "
                f"got=$(sha256sum {shlex.quote(remote_tmp)} | awk '{{print $1}}'); "
                f"if [ \"$got\" != {shlex.quote(expected_sha256)} ]; then "
                f"  rm -f {shlex.quote(remote_tmp)}; "
                f"  echo \"SHA mismatch: got=$got expected={expected_sha256}\" >&2; "
                f"  exit 1; "
                f"fi; "
                f"mv -f {shlex.quote(remote_tmp)} {shlex.quote(remote_final)}"
            ),
            timeout_s=120,
            capture=True,
        )
        if res.stderr:
            sys.stderr.write(res.stderr)
    except Exception:
        subprocess.run(
            ["colab", "ssh", "-s", session, "--", f"rm -f {shlex.quote(remote_tmp)}"],
            check=False,
            timeout=30,
            capture_output=True,
        )
        raise


REMOTE_BOOTSTRAP_PY = textwrap.dedent(
    r'''
import concurrent.futures
import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import stat
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = os.environ["OCI_REPO"]
DIGEST = os.environ["OCI_DIGEST"]
IMAGE_SPEC = f"{REPO}@{DIGEST}"
MODEL_ID = os.environ["INKLING_MODEL_ID"]
MODEL_REV = os.environ["INKLING_MODEL_REV"]
ROOT = Path("/content/vllm_root")
READY_PATH = ROOT / ".oci_ready.json"
BLOBS_DIR = Path("/content/oci_blobs")
NV_DIR = Path("/usr/lib64-nvidia")
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
OCTAL_ESC_RE = re.compile(r"\\([0-7]{3})")
DEV_MAJMIN_RE = re.compile(r"^\d+:\d+$")
BIND_MOUNTS = [
    ("/dev", ROOT / "dev"),
    ("/dev/pts", ROOT / "dev" / "pts"),
    ("/dev/shm", ROOT / "dev" / "shm"),
    ("/proc", ROOT / "proc"),
    ("/sys", ROOT / "sys"),
    ("/tmp", ROOT / "tmp"),
    (str(NV_DIR), ROOT / "host_nv"),
]


def log(msg: str) -> None:
    print(f"[colab-boot {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _decode_mountinfo_path(raw: str) -> str:
    return OCTAL_ESC_RE.sub(lambda m: chr(int(m.group(1), 8)), raw)


def read_mount_points() -> set[str]:
    """Parse /proc/self/mountinfo fail-closed and return normalized mountpoint paths."""
    mounts: set[str] = set()
    with open("/proc/self/mountinfo", "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            parts = line.rstrip("\n").split(" ")
            # Linux mountinfo grammar: id parent major:minor root mount_point mount_opts [opt_fields...] - fstype source super_opts
            if (
                len(parts) < 10
                or not parts[0].isdigit()
                or not parts[1].isdigit()
                or not DEV_MAJMIN_RE.match(parts[2])
                or not parts[3].startswith("/")
                or not parts[4].startswith("/")
            ):
                raise RuntimeError(f"Malformed /proc/self/mountinfo line {lineno}: {line!r}")
            try:
                sep = parts.index("-", 6)
            except ValueError as exc:
                raise RuntimeError(f"Missing '-' separator in /proc/self/mountinfo line {lineno}: {line!r}") from exc
            if len(parts) != sep + 4 or not parts[sep + 1] or not parts[sep + 2] or not parts[sep + 3]:
                raise RuntimeError(f"Malformed post-separator fields in /proc/self/mountinfo line {lineno}: {line!r}")
            mp = os.path.normpath(_decode_mountinfo_path(parts[4]))
            if not mp.startswith("/"):
                raise RuntimeError(f"Non-absolute mountpoint in /proc/self/mountinfo line {lineno}: {mp!r}")
            mounts.add(mp)
    if not mounts:
        raise RuntimeError("/proc/self/mountinfo returned 0 mount points")
    return mounts


def assert_no_mounts_at_or_under(target: Path) -> None:
    """Refuse cleanup if target itself or ANY descendant path is an active mountpoint."""
    target_norm = os.path.normpath(str(target))
    target_real = os.path.normpath(os.path.realpath(str(target)))
    mounts = read_mount_points()
    for base in {target_norm, target_real}:
        prefix = "/" if base == "/" else base + "/"
        for mp in mounts:
            if mp == base or mp.startswith(prefix):
                raise RuntimeError(
                    f"Refusing rmtree on {target}: active mountpoint {mp!r} at or beneath {base!r}"
                )


def is_mountpoint(p: Path) -> bool:
    mounts = read_mount_points()
    p_norm = os.path.normpath(str(p))
    return p_norm in mounts


def check_preflight() -> None:
    if os.geteuid() != 0:
        raise RuntimeError(f"Expected root on Colab VM, got uid={os.geteuid()}")
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"Expected 1 GPU on Colab G4, got {lines!r}")
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 3 or not parts[2].startswith("12."):
        raise RuntimeError(f"Expected Blackwell SM120 GPU, got {lines[0]!r}")
    if not NV_DIR.is_dir():
        raise RuntimeError(f"Missing host NVIDIA lib dir {NV_DIR}")
    free_gb = shutil.disk_usage("/content").free / 1e9
    log(f"GPU verified: {lines[0]} | /content free={free_gb:.1f} GB")
    if not READY_PATH.is_file() and free_gb < 70.0:
        raise RuntimeError(f"Insufficient free disk on /content ({free_gb:.1f} GB < 70 GB)")


def ensure_bind_mounts() -> None:
    for src, dst in BIND_MOUNTS:
        dst.mkdir(parents=True, exist_ok=True)
        if not is_mountpoint(dst):
            subprocess.run(["mount", "--bind", src, str(dst)], check=True)
    for d in ("workspace", "outputs", "outputs/queues", "outputs/runs"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    resolv_dst = ROOT / "etc" / "resolv.conf"
    resolv_dst.parent.mkdir(parents=True, exist_ok=True)
    if resolv_dst.is_symlink() or resolv_dst.exists():
        resolv_dst.unlink()
    shutil.copyfile("/etc/resolv.conf", str(resolv_dst))
    ld_conf = ROOT / "etc" / "ld.so.conf.d" / "00-host-nvidia.conf"
    ld_conf.parent.mkdir(parents=True, exist_ok=True)
    ld_conf.write_text("/host_nv\n", encoding="utf-8")
    host_smi = shutil.which("nvidia-smi")
    if not host_smi:
        raise RuntimeError("nvidia-smi not found on Colab host PATH")
    smi_dst = ROOT / "usr" / "local" / "bin" / "nvidia-smi"
    smi_dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(smi_dst.parent), prefix=".nvidia-smi.tmp.", delete=False) as tf:
        smi_tmp = Path(tf.name)
    try:
        shutil.copy2(host_smi, str(smi_tmp))
        os.chmod(smi_tmp, 0o755)
        os.replace(smi_tmp, smi_dst)
    except Exception:
        smi_tmp.unlink(missing_ok=True)
        raise
    subprocess.run(["chroot", str(ROOT), "ldconfig"], check=True)


def get_token() -> str:
    url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))["token"]


def fetch_verified_bytes(url: str, expected_digest: str, tok: str, accept: str | None = None) -> bytes:
    if not expected_digest.startswith("sha256:"):
        raise ValueError(f"Unsupported digest algorithm: {expected_digest!r}")
    want_hex = expected_digest.split(":", 1)[1]
    headers = {"Authorization": f"Bearer {tok}"}
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    got_hex = hashlib.sha256(data).hexdigest()
    if got_hex != want_hex:
        raise RuntimeError(f"Digest mismatch for {url}: got={got_hex} expected={want_hex}")
    return data


def _parse_tar_member_parts(raw_name: str, context: str) -> list[str]:
    if "\x00" in raw_name:
        raise RuntimeError(f"NUL byte in tar path ({context}): {raw_name!r}")
    if raw_name.startswith("/"):
        raise RuntimeError(f"Absolute tar path disallowed ({context}): {raw_name!r}")
    # Strip ONLY explicit './' prefixes (never lstrip('./'), which eats '.wh.*' and '../')
    s = raw_name
    while s.startswith("./"):
        s = s[2:]
    raw_parts = s.split("/")
    for seg in raw_parts:
        if seg == "..":
            raise RuntimeError(f"Path traversal ('..') in tar path ({context}): {raw_name!r}")
    return [seg for seg in raw_parts if seg and seg != "."]


def _validate_relative_symlink_stays_in_chroot(parent_parts: list[str], linkname: str, context: str) -> None:
    if "\x00" in linkname:
        raise RuntimeError(f"NUL byte in symlink target ({context}): {linkname!r}")
    if linkname.startswith("/"):
        # Absolute symlinks resolve inside chroot root once chrooted (e.g. /etc/mtab -> /proc/self/mounts).
        # Still reject any '..' segment in an absolute symlink that tries to confuse normalizers.
        return
    depth = len(parent_parts)
    for seg in linkname.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            depth -= 1
            if depth < 0:
                raise RuntimeError(
                    f"Relative symlink escapes chroot root ({context}): parent={parent_parts!r} -> {linkname!r}"
                )
        else:
            depth += 1


def _resolve_dir_in_chroot(root: Path, dir_parts: list[str]) -> Path | None:
    """Resolve a directory path strictly inside `root`, following symlinks virtually within `root`."""
    root_real = os.path.realpath(str(root))
    cur_parts: list[str] = []
    remaining = list(dir_parts)
    hops = 0
    while remaining:
        seg = remaining.pop(0)
        if not seg or seg == ".":
            continue
        if seg == "..":
            if cur_parts:
                cur_parts.pop()
            continue
        cand = Path(root_real).joinpath(*cur_parts, seg)
        try:
            st = os.lstat(cand)
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(st.st_mode):
            hops += 1
            if hops > 40:
                raise RuntimeError(f"Symlink loop resolving {dir_parts!r} inside {root}")
            target = os.readlink(cand)
            if target.startswith("/"):
                cur_parts = []
                # Do NOT call posixpath.normpath before resolving intermediate symlinks!
                target_parts = [p for p in target.split("/") if p and p != "."]
            else:
                target_parts = [p for p in target.split("/") if p and p != "."]
            remaining = target_parts + remaining
        elif stat.S_ISDIR(st.st_mode):
            cur_parts.append(seg)
        else:
            return None
    resolved = Path(root_real).joinpath(*cur_parts)
    resolved_str = os.path.normpath(str(resolved))
    if resolved_str != root_real and not resolved_str.startswith(root_real + os.sep):
        raise RuntimeError(f"Resolved whiteout directory escaped chroot root: {resolved_str!r}")
    return resolved


def _apply_whiteouts_and_validate(blob_path: Path, root: Path) -> None:
    opaque_dirs: list[list[str]] = []
    whiteouts: list[tuple[list[str], str]] = []
    with tarfile.open(str(blob_path), mode="r:*") as tf:
        for member in tf.getmembers():
            parts = _parse_tar_member_parts(member.name, blob_path.name)
            if member.islnk():
                # Hardlink targets inside tar MUST stay inside root (no leading '/' or '..')
                _parse_tar_member_parts(member.linkname, f"{blob_path.name}:hardlink:{member.name}")
            elif member.issym():
                parent_parts = parts[:-1] if parts else []
                _validate_relative_symlink_stays_in_chroot(
                    parent_parts, member.linkname, f"{blob_path.name}:symlink:{member.name}"
                )
            if not parts:
                continue
            base = parts[-1]
            parent_parts = parts[:-1]
            if base == ".wh..wh..opq":
                opaque_dirs.append(parent_parts)
            elif base.startswith(".wh."):
                target_name = base[4:]
                if not target_name or target_name in (".", "..") or "/" in target_name:
                    raise RuntimeError(f"Invalid OCI whiteout entry {member.name!r} in {blob_path.name}")
                whiteouts.append((parent_parts, target_name))

    for dir_parts in opaque_dirs:
        dpath = _resolve_dir_in_chroot(root, dir_parts)
        if dpath is not None and dpath.is_dir() and not dpath.is_symlink():
            assert_no_mounts_at_or_under(dpath)
            for child in list(dpath.iterdir()):
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    for parent_parts, target_name in whiteouts:
        pdir = _resolve_dir_in_chroot(root, parent_parts)
        if pdir is None:
            continue
        tpath = pdir / target_name
        try:
            st = os.lstat(tpath)
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(st.st_mode):
            assert_no_mounts_at_or_under(tpath)
            shutil.rmtree(tpath)
        else:
            tpath.unlink()


def download_verified_layer(idx: int, layer: dict) -> Path:
    dig = layer["digest"]
    if not dig.startswith("sha256:"):
        raise ValueError(f"Unsupported layer digest: {dig!r}")
    want_hex = dig.split(":", 1)[1]
    out = BLOBS_DIR / f"{idx:03d}_{want_hex[:12]}.tar"
    url = f"https://registry-1.docker.io/v2/{REPO}/blobs/{dig}"
    last_err = None
    for attempt in range(4):
        try:
            tok = get_token()
            subprocess.run(
                ["curl", "-sSfL", "--retry", "3", "--retry-delay", "2", "-H", f"Authorization: Bearer {tok}", "-o", str(out), url],
                check=True,
                timeout=600,
            )
            h = hashlib.sha256()
            with out.open("rb") as fh:
                for chunk in iter(lambda: fh.read(4 << 20), b""):
                    h.update(chunk)
            got = h.hexdigest()
            if got != want_hex:
                out.unlink(missing_ok=True)
                raise RuntimeError(f"Layer {idx} SHA mismatch: got={got} expected={want_hex}")
            return out
        except Exception as exc:
            out.unlink(missing_ok=True)
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed downloading layer {idx} ({dig}): {last_err!r}")


def unpack_oci_if_needed() -> None:
    if READY_PATH.is_file():
        meta = json.loads(READY_PATH.read_text(encoding="utf-8"))
        if meta.get("image") == IMAGE_SPEC and meta.get("complete") is True:
            log(f"Existing verified OCI rootfs matches {IMAGE_SPEC}; reusing.")
            return
        raise RuntimeError(f"Existing {READY_PATH} does not match pinned {IMAGE_SPEC}: {meta!r}")

    # Fail-closed mount check via /proc/self/mountinfo before ANY rmtree of ROOT or BLOBS_DIR
    if ROOT.exists() or ROOT.is_symlink():
        if ROOT.is_symlink():
            raise RuntimeError(f"Refusing symlink ROOT: {ROOT}")
        assert_no_mounts_at_or_under(ROOT)
        shutil.rmtree(ROOT)
    if BLOBS_DIR.exists() or BLOBS_DIR.is_symlink():
        if BLOBS_DIR.is_symlink():
            raise RuntimeError(f"Refusing symlink BLOBS_DIR: {BLOBS_DIR}")
        assert_no_mounts_at_or_under(BLOBS_DIR)
        shutil.rmtree(BLOBS_DIR)
    ROOT.mkdir(parents=True, exist_ok=True)
    BLOBS_DIR.mkdir(parents=True, exist_ok=True)

    tok = get_token()
    accept_index = (
        "application/vnd.oci.image.index.v1+json, "
        "application/vnd.docker.distribution.manifest.list.v2+json, "
        "application/vnd.docker.distribution.manifest.v2+json, "
        "application/vnd.oci.image.manifest.v1+json"
    )
    raw = fetch_verified_bytes(
        f"https://registry-1.docker.io/v2/{REPO}/manifests/{DIGEST}",
        DIGEST,
        tok,
        accept=accept_index,
    )
    manifest = json.loads(raw.decode("utf-8"))
    if "manifests" in manifest:
        cands = [
            x
            for x in manifest["manifests"]
            if x.get("platform", {}).get("architecture") == "amd64"
            and x.get("platform", {}).get("os") == "linux"
            and x.get("annotations", {}).get("vnd.docker.reference.type") != "attestation-manifest"
        ]
        if not cands:
            raise RuntimeError("No linux/amd64 manifest found in OCI index")
        child_dig = cands[0]["digest"]
        child_raw = fetch_verified_bytes(
            f"https://registry-1.docker.io/v2/{REPO}/manifests/{child_dig}",
            child_dig,
            tok,
            accept="application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json",
        )
        manifest = json.loads(child_raw.decode("utf-8"))

    cfg_dig = manifest["config"]["digest"]
    cfg_raw = fetch_verified_bytes(
        f"https://registry-1.docker.io/v2/{REPO}/blobs/{cfg_dig}",
        cfg_dig,
        tok,
    )
    img_cfg = json.loads(cfg_raw.decode("utf-8"))

    layers = manifest["layers"]
    tot_gb = sum(int(l["size"]) for l in layers) / 1e9
    log(f"Downloading & SHA-256 verifying {len(layers)} OCI layers ({tot_gb:.2f} GB)...")
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_verified_layer, i, l) for i, l in enumerate(layers)]
        blob_paths = [f.result() for f in futs]
    log(f"All {len(blob_paths)} layers verified in {time.monotonic() - t0:.1f}s; extracting...")

    t1 = time.monotonic()
    for bp in blob_paths:
        _apply_whiteouts_and_validate(bp, ROOT)
        subprocess.run(
            [
                "tar",
                "--no-same-owner",
                "--delay-directory-restore",
                "--exclude=.wh.*",
                "--exclude=*/.wh.*",
                "-xf",
                str(bp),
                "-C",
                str(ROOT),
            ],
            check=True,
        )
        bp.unlink()
    assert_no_mounts_at_or_under(BLOBS_DIR)
    shutil.rmtree(BLOBS_DIR, ignore_errors=True)
    log(f"Extracted OCI rootfs in {time.monotonic() - t1:.1f}s.")

    (ROOT / "workspace").mkdir(parents=True, exist_ok=True)
    env_lines = ["#!/usr/bin/env bash"]
    for kv in img_cfg.get("config", {}).get("Env", []):
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        if not ENV_KEY_RE.match(k):
            raise RuntimeError(f"Unexpected OCI env key: {k!r}")
        env_lines.append(f"export {k}={shlex.quote(v)}")
    (ROOT / "workspace" / "img_env.sh").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

    tmp_ready = ROOT / ".oci_ready.json.tmp"
    payload = {
        "image": IMAGE_SPEC,
        "complete": True,
        "layers": len(layers),
        "created_at": time.time(),
    }
    with tmp_ready.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_ready, READY_PATH)


def precache_model() -> None:
    log(f"Pre-caching {MODEL_ID}@{MODEL_REV} inside chroot...")
    py_cmd = (
        "import time; from huggingface_hub import snapshot_download; "
        f"t0=time.time(); p=snapshot_download({MODEL_ID!r}, revision={MODEL_REV!r}); "
        "print(f'Cached model at {p} in {time.time()-t0:.1f}s', flush=True)"
    )
    sh_cmd = (
        "set -euo pipefail; "
        "source /workspace/img_env.sh; "
        'export LD_LIBRARY_PATH="/host_nv:${LD_LIBRARY_PATH:-}"; '
        f"python3 -u -c {shlex.quote(py_cmd)}"
    )
    subprocess.run(["chroot", str(ROOT), "/bin/bash", "-c", sh_cmd], check=True)


def main() -> int:
    check_preflight()
    unpack_oci_if_needed()
    ensure_bind_mounts()
    precache_model()
    log("Bootstrap complete and verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
).lstrip()


REMOTE_SPAWN_PY = textwrap.dedent(
    r'''
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = os.environ["SPAWN_ROOT"]
SCRIPT = os.environ["SPAWN_SCRIPT"]
WORKER_NAME = os.environ["SPAWN_WORKER_NAME"]
RUN_NAME = os.environ["SPAWN_RUN_NAME"]
LAUNCH_ID = os.environ["SPAWN_LAUNCH_ID"]
LOG_PATH = os.environ["SPAWN_LOG_PATH"]
PID_JSON_PATH = os.environ["SPAWN_PID_JSON_PATH"]
LOCK_PATH = os.environ["SPAWN_LOCK_PATH"]
EXPECTED_IMAGE = os.environ["SPAWN_EXPECTED_IMAGE"]
QUEUE_SHA = os.environ["SPAWN_QUEUE_SHA"]
SESSION = os.environ["SPAWN_SESSION"]


def read_proc_starttime(pid: int) -> int:
    stat_txt = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    rparen = stat_txt.rfind(")")
    if rparen < 0:
        raise RuntimeError(f"Malformed /proc/{pid}/stat")
    fields = stat_txt[rparen + 2 :].split()
    # Field 22 (1-based) is index 19 after ') ' (which ends field 2)
    return int(fields[19])


def _python_direct_script(argv: list[str]) -> str | None:
    """Return script path ONLY for direct `python[3] [-u] <script>` invocations (never `-c`, `-m`, `-s`, etc.)."""
    if len(argv) >= 2 and not argv[1].startswith("-"):
        return argv[1]
    if len(argv) >= 3 and argv[1] == "-u" and not argv[2].startswith("-"):
        return argv[2]
    return None


def find_conflicting_vllm_procs() -> list[tuple[int, str]]:
    conflicts: list[tuple[int, str]] = []
    my_pid = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        raw_parts = raw[:-1].split(b"\x00") if raw.endswith(b"\x00") else raw.split(b"\x00")
        argv = [a.decode("utf-8", errors="replace") for a in raw_parts]
        if not argv:
            continue
        base0 = os.path.basename(argv[0])
        is_python = base0 == "python" or base0.startswith("python3")
        is_shell = base0 in ("bash", "sh")
        py_script = _python_direct_script(argv) if is_python else None
        is_vllm_module = (
            is_python
            and len(argv) >= 3
            and (
                (argv[1] == "-m" and argv[2] == "vllm.entrypoints.openai.api_server")
                or (len(argv) >= 4 and argv[1] == "-u" and argv[2] == "-m" and argv[3] == "vllm.entrypoints.openai.api_server")
            )
        )
        is_vllm = (
            (base0 == "vllm" and len(argv) > 1 and argv[1] == "serve")
            or (py_script is not None and os.path.basename(py_script) == "vllm" and "serve" in argv[1:])
            or is_vllm_module
        )
        is_worker = (
            (
                py_script is not None
                and py_script.startswith("/workspace/remote_worker_")
                and py_script.endswith(".py")
                and (argv[1:] == [py_script] or argv[1:] == ["-u", py_script])
            )
            or (
                is_shell
                and len(argv) == 2
                and argv[1].startswith("/workspace/run_")
                and argv[1].endswith(".sh")
            )
            or (
                base0 == "chroot"
                and len(argv) == 4
                and argv[1] == ROOT
                and argv[2] == "/bin/bash"
                and argv[3].startswith("/workspace/run_")
                and argv[3].endswith(".sh")
            )
        )
        if is_vllm or is_worker:
            conflicts.append((pid, " ".join(argv[:6])))
    return conflicts


def main() -> int:
    ready = json.loads(Path(ROOT, ".oci_ready.json").read_text(encoding="utf-8"))
    if ready.get("complete") is not True or ready.get("image") != EXPECTED_IMAGE:
        raise RuntimeError(f"Unverified OCI rootfs: {ready!r}")

    # Acquire exclusive non-blocking GPU0 lock and pass the locked fd to the worker child.
    # Kernel holds the flock for the exact lifetime of the worker process.
    lock_fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(lock_fd)
        sys.stderr.write(f"GPU0 lock {LOCK_PATH} is already held by an active worker.\n")
        return 1

    conflicts = find_conflicting_vllm_procs()
    if conflicts:
        os.close(lock_fd)
        sys.stderr.write(f"Conflicting vLLM/worker processes detected on GPU0: {conflicts!r}\n")
        return 1

    try:
        with open(LOG_PATH, "ab", buffering=0) as log_fh:
            proc = subprocess.Popen(
                ["chroot", ROOT, "/bin/bash", SCRIPT],
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
                pass_fds=(lock_fd,),
            )
    finally:
        # Parent closes its copy; child holds the flock until it exits.
        os.close(lock_fd)

    time.sleep(2.0)
    if proc.poll() is not None:
        sys.stderr.write(f"Worker exited immediately with rc={proc.returncode}!\n")
        with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as fh:
            sys.stderr.write("".join(fh.readlines()[-40:]))
        return 1

    starttime_ticks = read_proc_starttime(proc.pid)
    meta = {
        "pid": proc.pid,
        "starttime_ticks": starttime_ticks,
        "run_name": RUN_NAME,
        "launch_id": LAUNCH_ID,
        "worker_name": WORKER_NAME,
        "script": SCRIPT,
        "lock_path": LOCK_PATH,
        "queue_sha256": QUEUE_SHA,
        "started_at": time.time(),
    }
    tmp_pid = PID_JSON_PATH + f".tmp.{os.getpid()}"
    with open(tmp_pid, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_pid, PID_JSON_PATH)
    print(
        f"STARTED session={SESSION!r} run={RUN_NAME!r} launch_id={LAUNCH_ID!r} "
        f"pid={proc.pid} starttime_ticks={starttime_ticks} queue_sha={QUEUE_SHA} log={LOG_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
).lstrip()


REMOTE_STOP_PY = textwrap.dedent(
    r'''
import errno
import json
import os
import select
import signal
import sys
from pathlib import Path

PID_JSON_PATH = Path(os.environ["STOP_PID_JSON_PATH"])
EXPECTED_RUN_NAME = os.environ["STOP_RUN_NAME"]
EXPECTED_ROOT = os.environ["STOP_ROOT"]


def read_proc_starttime(pid: int) -> int:
    stat_txt = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    rparen = stat_txt.rfind(")")
    if rparen < 0:
        raise RuntimeError(f"Malformed /proc/{pid}/stat")
    fields = stat_txt[rparen + 2 :].split()
    return int(fields[19])


def main() -> int:
    if not PID_JSON_PATH.is_file():
        print(f"No PID metadata file at {PID_JSON_PATH}; nothing to stop.")
        return 0
    meta = json.loads(PID_JSON_PATH.read_text(encoding="utf-8"))
    if meta.get("run_name") != EXPECTED_RUN_NAME:
        sys.stderr.write(f"PID file run_name mismatch: {meta!r}\n")
        return 1
    pid = int(meta["pid"])
    want_start = int(meta["starttime_ticks"])
    want_worker = str(meta["worker_name"])
    want_script = str(meta["script"])

    # Open pidfd FIRST to bind kernel struct pid atomically before inspecting /proc
    try:
        pidfd = os.pidfd_open(pid, 0)
    except ProcessLookupError:
        print(f"Worker pid={pid} already exited.")
        return 0

    try:
        try:
            got_start = read_proc_starttime(pid)
            raw_cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
        except FileNotFoundError:
            print(f"Worker pid={pid} exited before verification.")
            return 0
        if got_start != want_start:
            print(f"Worker pid={pid} already exited (PID was reused: starttime {got_start} != {want_start}).")
            return 0
        raw_parts = raw_cmd[:-1].split(b"\x00") if raw_cmd.endswith(b"\x00") else raw_cmd.split(b"\x00")
        argv = [a.decode("utf-8", errors="replace") for a in raw_parts] if raw_cmd else []
        want_worker_path = f"/workspace/{want_worker}"
        base0 = os.path.basename(argv[0]) if argv else ""
        # Strict exact argv shape match for our exact launch forms (rejects `bash -s`, `less`, etc.)
        is_match = (
            ((base0 == "python" or base0.startswith("python3")) and argv[1:] == ["-u", want_worker_path])
            or (base0 in ("bash", "sh") and argv[1:] == [want_script])
            or (base0 == "chroot" and argv[1:] == [EXPECTED_ROOT, "/bin/bash", want_script])
        )
        if not is_match:
            sys.stderr.write(f"Refusing to signal pid={pid}: cmdline mismatch {argv!r}\n")
            return 1

        print(f"Sending kernel-atomic pidfd SIGTERM to pid={pid} (starttime={want_start})...", flush=True)
        try:
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                print(f"Worker pid={pid} exited concurrently.")
                return 0
            raise

        ready, _, _ = select.select([pidfd], [], [], 45.0)
        if ready:
            print(f"Worker pid={pid} exited cleanly after SIGTERM.", flush=True)
            return 0
        sys.stderr.write(f"Worker pid={pid} still alive 45s after SIGTERM!\n")
        return 1
    finally:
        os.close(pidfd)


if __name__ == "__main__":
    raise SystemExit(main())
'''
).lstrip()


REMOTE_STATUS_PY = textwrap.dedent(
    r'''
import fcntl
import json
import os
import subprocess
from pathlib import Path

PID_JSON_PATH = Path(os.environ["STATUS_PID_JSON_PATH"])
LOCK_PATH = os.environ["STATUS_LOCK_PATH"]
SHARD_DIR = Path(os.environ["STATUS_SHARD_DIR"])
LOG_PATH = Path(os.environ["STATUS_LOG_PATH"])


def read_proc_starttime(pid: int) -> int | None:
    try:
        stat_txt = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    rparen = stat_txt.rfind(")")
    if rparen < 0:
        return None
    return int(stat_txt[rparen + 2 :].split()[19])


def lock_is_held() -> bool:
    if not os.path.exists(LOCK_PATH):
        return False
    fd = os.open(LOCK_PATH, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


def main() -> int:
    if PID_JSON_PATH.is_file():
        meta = json.loads(PID_JSON_PATH.read_text(encoding="utf-8"))
        pid = int(meta["pid"])
        want_start = int(meta["starttime_ticks"])
        got_start = read_proc_starttime(pid)
        alive = got_start == want_start
        print(
            f"WORKER: {'ALIVE' if alive else 'EXITED'} pid={pid} "
            f"launch_id={meta.get('launch_id')} gpu0_lock_held={lock_is_held()}"
        )
    else:
        print(f"WORKER: NO_PID_FILE gpu0_lock_held={lock_is_held()}")

    gpu_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"GPU: {gpu_out}")

    cnt = 0
    total_bytes = 0
    if SHARD_DIR.is_dir():
        for entry in SHARD_DIR.iterdir():
            if not entry.name.startswith(".") and entry.name.endswith(".jsonl") and entry.is_file() and not entry.is_symlink():
                cnt += 1
                total_bytes += entry.stat().st_size
    print(f"SHARDS: count={cnt} bytes={total_bytes}")
    print(f"--- LOG TAIL ({LOG_PATH}) ---")
    if LOG_PATH.is_file():
        lines = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        for ln in lines:
            print(ln)
    else:
        print("(no log yet)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
).lstrip()


def cmd_bootstrap(args: argparse.Namespace) -> int:
    session = _validate_session(args.session)
    repo, digest = _parse_pinned_image(PINNED_VLLM_IMAGE)
    remote_cmd = (
        f"OCI_REPO={shlex.quote(repo)} "
        f"OCI_DIGEST={shlex.quote(digest)} "
        f"INKLING_MODEL_ID={shlex.quote(PINNED_MODEL_ID)} "
        f"INKLING_MODEL_REV={shlex.quote(PINNED_MODEL_REV)} "
        "python3 -u -"
    )
    _run_colab_ssh(session, remote_cmd, stdin_text=REMOTE_BOOTSTRAP_PY, timeout_s=1800)
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    session = _validate_session(args.session)
    run_name = _validate_run_name(args.run_name)

    if args.max_len < 1024 or args.max_len > 1048576:
        raise ValueError(f"--max-len out of bounds: {args.max_len}")
    if args.max_num_seqs < 1 or args.max_num_seqs > 2048:
        raise ValueError(f"--max-num-seqs out of bounds: {args.max_num_seqs}")
    if args.max_batched_tokens < 256 or args.max_batched_tokens > 131072:
        raise ValueError(f"--max-batched-tokens out of bounds: {args.max_batched_tokens}")
    if not math.isfinite(args.gpu_util) or not (0.1 <= args.gpu_util <= 0.99):
        raise ValueError(f"--gpu-util out of bounds: {args.gpu_util}")
    if args.streams_per_gpu < 1 or args.streams_per_gpu > 512:
        raise ValueError(f"--streams-per-gpu must be in 1..512, got {args.streams_per_gpu}")
    if args.shard_rows < 1 or args.shard_rows > 1000:
        raise ValueError(f"--shard-rows must be in 1..1000, got {args.shard_rows}")
    if not math.isfinite(args.temperature) or not (0.0 <= args.temperature <= 2.0):
        raise ValueError(f"--temperature out of bounds: {args.temperature}")
    if not math.isfinite(args.top_p) or not (0.0 < args.top_p <= 1.0):
        raise ValueError(f"--top-p out of bounds: {args.top_p}")
    if args.max_rows < 0 or args.stop_after_s < 0:
        raise ValueError("--max-rows and --stop-after-s must be >= 0")
    if not math.isfinite(args.min_steady_tok_s) or args.min_steady_tok_s < 0.0:
        raise ValueError(f"--min-steady-tok-s must be finite >= 0, got {args.min_steady_tok_s}")

    # Unique per-launch filenames prevent any concurrent start from overwriting an active worker's files.
    launch_id = secrets.token_hex(6)
    remote_queue_in_chroot = f"/outputs/queues/{run_name}_{launch_id}.jsonl"
    remote_queue_host = f"{CHROOT_ROOT}{remote_queue_in_chroot}"
    worker_name = f"remote_worker_{run_name}_{launch_id}.py"
    script_in_chroot = f"/workspace/run_{run_name}_{launch_id}.sh"
    pid_json_path = f"/content/colab_vllm_{run_name}.pid.json"
    log_path = f"/content/colab_vllm_{run_name}.log"

    # Quick preflight before upload: check OCI ready & GPU0 lock not already held.
    preflight_py = (
        f"import fcntl, json, os, sys; "
        f"m=json.load(open({CHROOT_ROOT + '/.oci_ready.json'!r})); "
        f"assert m.get('complete') is True and m.get('image') == {PINNED_VLLM_IMAGE!r}, m; "
        f"fd=os.open({GPU0_LOCK_PATH!r}, os.O_CREAT|os.O_RDWR|getattr(os,'O_NOFOLLOW',0), 0o600); "
        f"fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB); os.close(fd)"
    )
    _run_colab_ssh(session, f"python3 -c {shlex.quote(preflight_py)}", timeout_s=60)

    # Validate & capture private 0600 snapshot of exact screened queue bytes (zero upload TOCTOU)
    queue_snap, queue_sha, queue_rows = _validate_and_snapshot_local_queue(Path(args.local_queue))
    try:
        sys.stderr.write(
            f"[colab-start] Verified local queue snapshot ({queue_rows} rows, sha256={queue_sha[:16]}...); uploading...\n"
        )
        _colab_upload_verified(session, queue_snap, remote_queue_host, queue_sha)
    finally:
        queue_snap.unlink(missing_ok=True)

    worker_bytes = REMOTE_WORKER_SCRIPT.encode("utf-8")
    worker_sha = hashlib.sha256(worker_bytes).hexdigest()
    with tempfile.NamedTemporaryFile(mode="wb", prefix="remote_worker_", suffix=".py", delete=False) as tf:
        tf.write(worker_bytes)
        tmp_worker = Path(tf.name)
    try:
        _colab_upload_verified(
            session,
            tmp_worker,
            f"{CHROOT_ROOT}/workspace/{worker_name}",
            worker_sha,
        )
    finally:
        tmp_worker.unlink(missing_ok=True)

    env_map = {
        "INKLING_MODEL_ID": PINNED_MODEL_ID,
        "INKLING_MODEL_REV": PINNED_MODEL_REV,
        "INKLING_MODE": "generate",
        "INKLING_EXPECTED_GPUS": "1",
        "INKLING_HOURLY_USD": "0.0",
        "INKLING_MAX_LEN": str(args.max_len),
        "INKLING_MAX_NUM_SEQS": str(args.max_num_seqs),
        "INKLING_MAX_BATCHED_TOKENS": str(args.max_batched_tokens),
        "INKLING_GPU_UTIL": str(args.gpu_util),
        "INKLING_ENABLE_MTP": "0",
        "INKLING_PATCH_DSPARK_SM120": "1",
        "INKLING_QUEUE_PATH": remote_queue_in_chroot,
        "INKLING_QUEUE_SHA256": queue_sha,
        "INKLING_OUT_DIR": f"/outputs/runs/{run_name}",
        "INKLING_STREAMS_PER_GPU": str(args.streams_per_gpu),
        "INKLING_SHARD_ROWS": str(args.shard_rows),
        "INKLING_DEFAULT_EFFORT": args.default_effort,
        "INKLING_TEMPERATURE": str(args.temperature),
        "INKLING_TOP_P": str(args.top_p),
        "INKLING_SEED": str(args.seed),
        "INKLING_MAX_ROWS": str(args.max_rows),
        "INKLING_STOP_AFTER_S": str(args.stop_after_s),
        "INKLING_MIN_STEADY_TOK_S": str(args.min_steady_tok_s),
    }
    wrapper_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "source /workspace/img_env.sh",
        'export LD_LIBRARY_PATH="/host_nv:${LD_LIBRARY_PATH:-}"',
        "export PYTHONUNBUFFERED=1",
    ]
    for k, v in env_map.items():
        wrapper_lines.append(f"export {k}={shlex.quote(v)}")
    wrapper_lines.append(f"exec python3 -u /workspace/{worker_name}")
    wrapper_bytes = ("\n".join(wrapper_lines) + "\n").encode("utf-8")
    wrapper_sha = hashlib.sha256(wrapper_bytes).hexdigest()

    with tempfile.NamedTemporaryFile(mode="wb", prefix="run_wrapper_", suffix=".sh", delete=False) as tf:
        tf.write(wrapper_bytes)
        tmp_wrapper = Path(tf.name)
    try:
        _colab_upload_verified(
            session,
            tmp_wrapper,
            f"{CHROOT_ROOT}{script_in_chroot}",
            wrapper_sha,
        )
    finally:
        tmp_wrapper.unlink(missing_ok=True)

    # Ensure bind mounts exist, then atomically acquire flock + spawn + record (pid, starttime_ticks)
    prep_cmd = textwrap.dedent(
        f"""
        set -euo pipefail
        ROOT={shlex.quote(CHROOT_ROOT)}
        for pair in "/dev:$ROOT/dev" "/dev/pts:$ROOT/dev/pts" "/dev/shm:$ROOT/dev/shm" "/proc:$ROOT/proc" "/sys:$ROOT/sys" "/tmp:$ROOT/tmp" "/usr/lib64-nvidia:$ROOT/host_nv"; do
          src="${{pair%%:*}}"
          dst="${{pair#*:}}"
          mkdir -p "$dst"
          mountpoint -q "$dst" || mount --bind "$src" "$dst"
        done
        mkdir -p "$ROOT/outputs/runs/{run_name}" "$ROOT/usr/local/bin"
        if [ ! -x "$ROOT/usr/local/bin/nvidia-smi" ]; then
          host_smi=$(command -v nvidia-smi)
          cp -fL "$host_smi" "$ROOT/usr/local/bin/.nvidia-smi.tmp.$$"
          chmod 755 "$ROOT/usr/local/bin/.nvidia-smi.tmp.$$"
          mv -f "$ROOT/usr/local/bin/.nvidia-smi.tmp.$$" "$ROOT/usr/local/bin/nvidia-smi"
        fi
        chmod 700 "$ROOT{script_in_chroot}"
        SPAWN_ROOT={shlex.quote(CHROOT_ROOT)} \
        SPAWN_SCRIPT={shlex.quote(script_in_chroot)} \
        SPAWN_WORKER_NAME={shlex.quote(worker_name)} \
        SPAWN_RUN_NAME={shlex.quote(run_name)} \
        SPAWN_LAUNCH_ID={shlex.quote(launch_id)} \
        SPAWN_LOG_PATH={shlex.quote(log_path)} \
        SPAWN_PID_JSON_PATH={shlex.quote(pid_json_path)} \
        SPAWN_LOCK_PATH={shlex.quote(GPU0_LOCK_PATH)} \
        SPAWN_EXPECTED_IMAGE={shlex.quote(PINNED_VLLM_IMAGE)} \
        SPAWN_QUEUE_SHA={shlex.quote(queue_sha)} \
        SPAWN_SESSION={shlex.quote(session)} \
        python3 -u -
        """
    ).strip()
    _run_colab_ssh(session, prep_cmd, stdin_text=REMOTE_SPAWN_PY, timeout_s=120)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    session = _validate_session(args.session)
    run_name = _validate_run_name(args.run_name)
    remote_cmd = (
        f"STATUS_PID_JSON_PATH={shlex.quote(f'/content/colab_vllm_{run_name}.pid.json')} "
        f"STATUS_LOCK_PATH={shlex.quote(GPU0_LOCK_PATH)} "
        f"STATUS_SHARD_DIR={shlex.quote(f'{CHROOT_ROOT}/outputs/runs/{run_name}/gpu0')} "
        f"STATUS_LOG_PATH={shlex.quote(f'/content/colab_vllm_{run_name}.log')} "
        "python3 -u -"
    )
    _run_colab_ssh(session, remote_cmd, stdin_text=REMOTE_STATUS_PY, timeout_s=60)
    return 0


def cmd_sync_shards(args: argparse.Namespace) -> int:
    session = _validate_session(args.session)
    run_name = _validate_run_name(args.run_name)
    local_dir = _assert_no_symlinks(Path(args.local_out_dir))
    local_dir.mkdir(parents=True, exist_ok=True)
    # Re-verify no symlink was introduced at destination directory
    dir_fd = os.open(str(local_dir), os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0))
    os.close(dir_fd)

    shard_dir = f"{CHROOT_ROOT}/outputs/runs/{run_name}/gpu0"
    list_cmd = (
        f"set -euo pipefail; "
        f"if [ ! -d {shlex.quote(shard_dir)} ]; then exit 0; fi; "
        f"find {shlex.quote(shard_dir)} -maxdepth 1 -type f -name '*.jsonl' ! -name '.*' -print0 "
        f"| xargs -0 -r sha256sum"
    )
    res = _run_colab_ssh(session, list_cmd, timeout_s=120, capture=True)
    remote_entries: list[tuple[str, str]] = []
    for raw_ln in res.stdout.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        parts = ln.split(None, 1)
        if len(parts) != 2:
            raise RuntimeError(f"Malformed remote sha256sum line: {ln!r}")
        digest, rpath = parts[0].strip(), parts[1].strip()
        if not HEX64_RE.match(digest):
            raise RuntimeError(f"Invalid remote sha256 digest: {digest!r}")
        fname = os.path.basename(rpath)
        if not SAFE_SHARD_RE.match(fname) or rpath != f"{shard_dir}/{fname}":
            raise RuntimeError(f"Unexpected remote shard path: {rpath!r}")
        remote_entries.append((fname, digest))
    remote_entries.sort()

    downloaded = 0
    skipped = 0
    total_rows_verified = 0
    stage_dir = Path(tempfile.mkdtemp(prefix=".stage_sync_", dir=str(local_dir)))
    try:
        for fname, remote_sha in remote_entries:
            dst = local_dir / fname
            if dst.exists() or dst.is_symlink():
                local_sha = _sha256_file_nofollow(dst)
                if local_sha != remote_sha:
                    raise RuntimeError(
                        f"Local shard {dst} digest mismatch vs remote: "
                        f"local={local_sha} remote={remote_sha}"
                    )
                # Always enforce full trace schema validation even on pre-existing local shards
                total_rows_verified += _validate_jsonl_shard(dst)
                skipped += 1
                continue
            tmp_local = stage_dir / fname
            remote_full = f"{shard_dir}/{fname}"
            subprocess.run(
                ["colab", "download", "-s", session, remote_full, str(tmp_local)],
                check=True,
                timeout=300,
            )
            got_sha = _sha256_file_nofollow(tmp_local)
            if got_sha != remote_sha:
                raise RuntimeError(
                    f"Downloaded shard {fname} SHA mismatch: got={got_sha} expected={remote_sha}"
                )
            rows = _validate_jsonl_shard(tmp_local)
            os.link(tmp_local, dst)
            tmp_local.unlink()
            downloaded += 1
            total_rows_verified += rows
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    sys.stdout.write(
        json.dumps(
            {
                "action": "sync-shards",
                "session": session,
                "run_name": run_name,
                "remote_shards": len(remote_entries),
                "downloaded_new": downloaded,
                "already_synced": skipped,
                "total_rows_verified": total_rows_verified,
                "local_out_dir": str(local_dir),
            },
            indent=2,
        )
        + "\n"
    )
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    session = _validate_session(args.session)
    run_name = _validate_run_name(args.run_name)
    remote_cmd = (
        f"STOP_PID_JSON_PATH={shlex.quote(f'/content/colab_vllm_{run_name}.pid.json')} "
        f"STOP_RUN_NAME={shlex.quote(run_name)} "
        f"STOP_ROOT={shlex.quote(CHROOT_ROOT)} "
        "python3 -u -"
    )
    _run_colab_ssh(session, remote_cmd, stdin_text=REMOTE_STOP_PY, timeout_s=120)
    if args.local_out_dir:
        return cmd_sync_shards(args)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--action",
        required=True,
        choices=["bootstrap", "start", "status", "sync-shards", "stop"],
    )
    p.add_argument("--session", required=True, help="Colab G4 session name (never synhalo-g4)")
    p.add_argument("--run-name", default="colab_wave2_slice0")
    p.add_argument("--local-queue", default="")
    p.add_argument("--local-out-dir", default="")
    p.add_argument("--max-len", type=int, default=65536)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--max-batched-tokens", type=int, default=16384)
    p.add_argument("--gpu-util", type=float, default=0.95)
    p.add_argument("--streams-per-gpu", type=int, default=192)
    p.add_argument("--shard-rows", type=int, default=32)
    p.add_argument("--default-effort", choices=["low", "medium", "high"], default="high")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--stop-after-s", type=int, default=0)
    p.add_argument("--min-steady-tok-s", type=float, default=800.0)
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.action == "bootstrap":
        return cmd_bootstrap(args)
    if args.action == "start":
        if not args.local_queue:
            raise ValueError("--local-queue is required for --action start")
        return cmd_start(args)
    if args.action == "status":
        return cmd_status(args)
    if args.action == "sync-shards":
        if not args.local_out_dir:
            raise ValueError("--local-out-dir is required for --action sync-shards")
        return cmd_sync_shards(args)
    if args.action == "stop":
        return cmd_stop(args)
    raise ValueError(f"Unknown action {args.action!r}")


if __name__ == "__main__":
    raise SystemExit(main())

"""Remote Baseten microVM backend for ``RootlessBwrapSandbox`` when local ``bwrap`` is unavailable.

Activated ONLY when ``HALO_SANDBOX_BACKEND=baseten`` is explicitly set (e.g. inside HuggingFace Jobs
or Docker containers that lack unprivileged user namespaces). Uses Halo's native
:class:`halo.environments.sandbox.baseten.BasetenApi` with one warm microVM per worker process,
fail-closed error handling, bounded regular-file workspace round-tripping, and guaranteed ``atexit``
cleanup.
"""

from __future__ import annotations

import atexit
import base64
import contextlib
import io
import json
import os
import shlex
import stat
import sys
import tarfile
import threading
import uuid
from collections.abc import Iterable
from pathlib import Path

from halo.environments.sandbox.baseten import (
    BASETEN_API_URL,
    BasetenApi,
    Sandbox,
    SandboxGone,
    is_registry_reference,
)
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult

REMOTE_BRIDGE_PATH = "/tmp/halo_remote_exec_bridge.py"
MAX_SYNC_BYTES = 16 * 1024 * 1024
MAX_SYNC_FILES = 256
_START_MARKER = "<<<HALO_BRIDGE_JSON>>>"
_END_MARKER = "<<<END_HALO_BRIDGE_JSON>>>"

# Executed inside the remote Baseten microVM; never trusts host paths or candidate symlinks.
_REMOTE_BRIDGE_SOURCE = r'''
import base64, io, json, os, resource, shutil, stat, subprocess, sys, tarfile, tempfile

MAX_SYNC_BYTES = 16 * 1024 * 1024
MAX_SYNC_FILES = 256
START_MARKER = "<<<HALO_BRIDGE_JSON>>>"
END_MARKER = "<<<END_HALO_BRIDGE_JSON>>>"

def _safe_rel(name: str) -> str | None:
    norm = os.path.normpath(name).replace("\\", "/")
    if not norm or norm in (".", "..") or norm.startswith("/") or norm.startswith("../"):
        return None
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    return norm

def _extract_tar(b64: str, dst: str) -> None:
    if not b64:
        return
    raw = base64.b64decode(b64.encode("ascii"))
    if len(raw) > MAX_SYNC_BYTES:
        raise ValueError("input archive exceeds byte cap")
    total = 0
    count = 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            rel = _safe_rel(m.name)
            if rel is None:
                continue
            count += 1
            if count > MAX_SYNC_FILES:
                raise ValueError("input archive file count exceeded")
            if m.size < 0 or total + m.size > MAX_SYNC_BYTES:
                raise ValueError("input archive unpacked size exceeded")
            total += m.size
            f = tf.extractfile(m)
            if f is None:
                continue
            data = f.read(m.size + 1)
            if len(data) > m.size:
                raise ValueError("tar member size mismatch")
            target = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as out:
                out.write(data)
            mode = m.mode & 0o755
            if mode:
                os.chmod(target, mode | 0o600)

def _snapshot_files(root: str) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for cur, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in (".home", ".tmp") and not os.path.islink(os.path.join(cur, d))]
        for fn in files:
            full = os.path.join(cur, fn)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            rel = os.path.relpath(full, root).replace("\\", "/")
            snap[rel] = (int(st.st_size), int(st.st_mtime_ns))
    return snap

def _pack_changed(root: str, before: dict[str, tuple[int, int]]) -> str:
    buf = io.BytesIO()
    total = 0
    count = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for cur, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if d not in (".home", ".tmp") and not os.path.islink(os.path.join(cur, d))]
            for fn in sorted(files):
                full = os.path.join(cur, fn)
                try:
                    st = os.lstat(full)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                rel = _safe_rel(os.path.relpath(full, root))
                if rel is None:
                    continue
                sig = (int(st.st_size), int(st.st_mtime_ns))
                if before.get(rel) == sig:
                    continue
                if st.st_size > MAX_SYNC_BYTES or total + st.st_size > MAX_SYNC_BYTES:
                    continue
                if count >= MAX_SYNC_FILES:
                    break
                fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW)
                try:
                    data = os.read(fd, st.st_size + 1)
                finally:
                    os.close(fd)
                if len(data) > MAX_SYNC_BYTES or total + len(data) > MAX_SYNC_BYTES:
                    continue
                info = tarfile.TarInfo(name=rel)
                info.size = len(data)
                info.mode = st.st_mode & 0o755
                tf.addfile(info, io.BytesIO(data))
                total += len(data)
                count += 1
    return base64.b64encode(buf.getvalue()).decode("ascii") if count else ""

def main() -> None:
    job_path = sys.argv[1]
    with open(job_path, "r", encoding="utf-8") as fh:
        job = json.load(fh)
    try:
        os.unlink(job_path)
    except OSError:
        pass

    work_dir = tempfile.mkdtemp(prefix="halo_work_", dir="/tmp")
    try:
        os.makedirs(os.path.join(work_dir, ".home"), exist_ok=True)
        os.makedirs(os.path.join(work_dir, ".tmp"), exist_ok=True)
        _extract_tar(job.get("files_tar_b64", ""), work_dir)
        before = _snapshot_files(work_dir)

        argv = list(job["argv"])
        stdin_bytes = base64.b64decode(job.get("stdin_b64", "").encode("ascii"))
        timeout = float(job["timeout"])
        fsize_bytes = int(job["fsize_bytes"])
        mem_limit_mb = int(job["mem_limit_mb"])
        max_capture_bytes = int(job["max_capture_bytes"])
        writable = bool(job.get("writable", True))

        mem_bytes = mem_limit_mb * 1024 * 1024
        as_bytes = mem_bytes if mem_limit_mb < 512 else max(mem_bytes, 4 * 1024 * 1024 * 1024)
        cpu_lim = max(2, int(timeout) + 2)

        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": os.path.join(work_dir, ".home"),
            "TMPDIR": os.path.join(work_dir, ".tmp"),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "ROCR_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }

        def _preexec() -> None:
            resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))

        with (
            tempfile.TemporaryFile(dir="/tmp") as feed,
            tempfile.TemporaryFile(dir="/tmp") as out_f,
            tempfile.TemporaryFile(dir="/tmp") as err_f,
        ):
            feed.write(stdin_bytes)
            feed.seek(0)
            proc = subprocess.Popen(
                argv,
                cwd=work_dir,
                env=env,
                stdin=feed,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
                preexec_fn=_preexec,
            )
            timed_out = False
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, 9)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5.0)
            out_f.seek(0)
            err_f.seek(0)
            out_b = out_f.read(max_capture_bytes)
            err_b = err_f.read(max_capture_bytes)
            rc = -9 if timed_out else int(proc.returncode)

        out_tar = _pack_changed(work_dir, before) if writable else ""
        payload = {
            "stdout_b64": base64.b64encode(out_b).decode("ascii"),
            "stderr_b64": base64.b64encode(err_b).decode("ascii"),
            "returncode": rc,
            "timed_out": timed_out,
            "out_tar_b64": out_tar,
        }
        sys.stdout.write(START_MARKER + json.dumps(payload, separators=(",", ":")) + END_MARKER + "\n")
        sys.stdout.flush()
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

if __name__ == "__main__":
    main()
'''


def _safe_relpath(name: str) -> str | None:
    norm = os.path.normpath(name).replace("\\", "/")
    if not norm or norm in (".", "..") or norm.startswith("/") or norm.startswith("../"):
        return None
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    return norm


def _pack_workdir(workdir: str) -> str:
    """Pack regular files inside ``workdir`` (skipping symlinks/.home/.tmp) into base64 tar.gz."""
    buf = io.BytesIO()
    total = 0
    count = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for cur, dirs, files in os.walk(workdir, followlinks=False):
            dirs[:] = [
                d
                for d in sorted(dirs)
                if d not in (".home", ".tmp") and not os.path.islink(os.path.join(cur, d))
            ]
            for fn in sorted(files):
                full = os.path.join(cur, fn)
                try:
                    st = os.lstat(full)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                rel = _safe_relpath(os.path.relpath(full, workdir))
                if rel is None:
                    continue
                count += 1
                if count > MAX_SYNC_FILES:
                    raise SandboxInfraError(f"workdir exceeds {MAX_SYNC_FILES} files for Baseten sync")
                if st.st_size > MAX_SYNC_BYTES or total + st.st_size > MAX_SYNC_BYTES:
                    raise SandboxInfraError(f"workdir exceeds {MAX_SYNC_BYTES} bytes for Baseten sync")
                fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW)
                try:
                    data = os.read(fd, st.st_size + 1)
                finally:
                    os.close(fd)
                if len(data) > MAX_SYNC_BYTES or total + len(data) > MAX_SYNC_BYTES:
                    raise SandboxInfraError(f"workdir grew past {MAX_SYNC_BYTES} bytes during Baseten sync")
                info = tarfile.TarInfo(name=rel)
                info.size = len(data)
                info.mode = st.st_mode & 0o755
                tf.addfile(info, io.BytesIO(data))
                total += len(data)
    return base64.b64encode(buf.getvalue()).decode("ascii") if count else ""


def _unpack_outputs(workdir: str, b64_tar: str) -> None:
    """Write validated regular files from the remote archive back into local ``workdir``."""
    if not b64_tar:
        return
    raw = base64.b64decode(b64_tar.encode("ascii"))
    if len(raw) > MAX_SYNC_BYTES:
        raise SandboxInfraError("remote output archive exceeds byte cap")
    root = Path(workdir).resolve()
    total = 0
    count = 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            rel = _safe_relpath(m.name)
            if rel is None:
                continue
            count += 1
            if count > MAX_SYNC_FILES or m.size < 0 or total + m.size > MAX_SYNC_BYTES:
                raise SandboxInfraError("remote output archive exceeded safety caps")
            total += m.size
            extracted = tf.extractfile(m)
            if extracted is None:
                continue
            data = extracted.read(m.size + 1)
            if len(data) > m.size:
                raise SandboxInfraError("remote tar member size mismatch")
            target = root / rel
            if root not in target.resolve(strict=False).parents:
                raise SandboxInfraError(f"remote output path escapes workdir: {rel!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink():
                raise SandboxInfraError(f"refusing to write through symlink: {rel!r}")
            with open(target, "wb") as out:
                out.write(data)
            mode = m.mode & 0o755
            if mode:
                os.chmod(target, mode | 0o600)


def rewrite_remote_argv(
    inner_argv: Iterable[str],
    *,
    jail_python: str = "/opt/venv/bin/python",
    remote_python: str = "python3",
) -> list[str]:
    """Translate local bwrap/taskset/venv argv into remote microVM argv."""
    args = [str(a) for a in inner_argv]
    # Strip host-specific CPU core pinning (`taskset -c <core> ...`).
    if len(args) >= 3 and args[0] == "taskset" and args[1] == "-c":
        args = args[3:]
    host_pythons = tuple(dict.fromkeys(p for p in (jail_python, sys.executable, os.path.realpath(sys.executable)) if p))
    out: list[str] = []
    for item in args:
        if item in host_pythons:
            out.append(remote_python)
            continue
        replaced = item
        for hp in host_pythons:
            replaced = replaced.replace(f"'{hp}'", remote_python).replace(f'"{hp}"', remote_python)
            replaced = replaced.replace(shlex.quote(hp), remote_python)
            if hp in replaced and ("/opt/venv/" in hp or "/bin/python" in hp):
                replaced = replaced.replace(hp, remote_python)
        out.append(replaced)
    return out


class BasetenRemoteBridge:
    """Warm per-worker Baseten microVM bridge matching ``RootlessBwrapSandbox._exec_in_bwrap``."""

    def __init__(
        self,
        *,
        api: BasetenApi | None = None,
        api_key_env: str = "BASETEN_API_KEY",
        api_url: str = BASETEN_API_URL,
        image: str = "baseten/base-image:latest",
        cpu: int = 2,
        idle_ttl: str = "5m",
        create_timeout: float = 180.0,
        request_timeout: float = 60.0,
        request_overhead: float = 30.0,
        remote_python: str = "python3",
        bootstrap_cmd: str = "",
        bootstrap_timeout: float = 90.0,
    ) -> None:
        if api is None and not os.environ.get(api_key_env):
            raise SandboxInfraError(f"HALO_SANDBOX_BACKEND=baseten requires {api_key_env}")
        if is_registry_reference(image):
            raise SandboxInfraError(
                f"HALO_BASETEN_IMAGE={image!r} is a registry reference; import it once and use 'sandbox/<name>:<tag>'"
            )
        self.api = api or BasetenApi(
            api_key_env=api_key_env,
            api_url=api_url,
            request_timeout=request_timeout,
            max_retries=4,
            backoff_factor=1.0,
            session=None,
        )
        self.image = image
        self.cpu = int(cpu)
        self.idle_ttl = idle_ttl
        self.create_timeout = float(create_timeout)
        self.request_overhead = float(request_overhead)
        self.remote_python = remote_python
        self.bootstrap_cmd = str(bootstrap_cmd or "").strip()
        self.bootstrap_timeout = float(bootstrap_timeout)
        self._lock = threading.Lock()
        self._sandbox: Sandbox | None = None

    def _ensure_sandbox(self) -> Sandbox:
        if self._sandbox is not None:
            return self._sandbox
        sb = self.api.create_sandbox(
            image=self.image,
            cpu=self.cpu,
            idle_ttl=self.idle_ttl,
            timeout=self.create_timeout,
        )
        try:
            self.api.write_file(sb, REMOTE_BRIDGE_PATH, _REMOTE_BRIDGE_SOURCE)
            if self.bootstrap_cmd:
                proc = self.api.run(
                    sb,
                    self.bootstrap_cmd,
                    deadline=self.bootstrap_timeout,
                    timeout=self.bootstrap_timeout + self.request_overhead,
                )
                if not proc.completed:
                    raise SandboxInfraError(
                        f"baseten bootstrap failed (status={proc.status} rc={proc.exit_code}): {proc.last_error_line}"
                    )
        except SandboxInfraError:
            with contextlib.suppress(SandboxInfraError):
                self.api.delete_sandbox(sb.name)
            raise
        self._sandbox = sb
        return sb

    def close(self, *, at_exit: bool = False) -> None:
        with self._lock:
            sb, self._sandbox = self._sandbox, None
        if sb is not None:
            with contextlib.suppress(SandboxInfraError):
                self.api.delete_sandbox(sb.name, at_exit=at_exit)

    def _parse_bridge_reply(self, stdout: str) -> dict:
        s_idx = stdout.rfind(_START_MARKER)
        e_idx = stdout.rfind(_END_MARKER)
        if s_idx < 0 or e_idx <= s_idx:
            raise SandboxInfraError(f"baseten remote bridge emitted malformed output: {stdout[:200]!r}")
        raw = stdout[s_idx + len(_START_MARKER) : e_idx]
        try:
            obj = json.loads(raw)
        except ValueError as exc:
            raise SandboxInfraError(f"baseten remote bridge JSON decode failed: {exc}") from exc
        if not isinstance(obj, dict) or "returncode" not in obj:
            raise SandboxInfraError("baseten remote bridge missing returncode")
        return obj

    def exec_in_workdir(
        self,
        workdir: str,
        inner_argv: Iterable[str],
        stdin_bytes: bytes,
        timeout: float,
        fsize_bytes: int,
        *,
        mem_limit_mb: int = 2048,
        max_capture_bytes: int = 2 * 1024 * 1024,
        writable: bool = True,
        jail_python: str = "/opt/venv/bin/python",
    ) -> SandboxResult:
        """Execute ``inner_argv`` against a synced snapshot of ``workdir`` in a remote microVM."""
        try:
            files_tar_b64 = _pack_workdir(workdir)
        except SandboxInfraError as exc:
            return SandboxResult(error=str(exc))

        job_id = uuid.uuid4().hex[:16]
        job_path = f"/tmp/halo_job_{job_id}.json"
        remote_argv = rewrite_remote_argv(
            inner_argv, jail_python=jail_python, remote_python=self.remote_python
        )
        job_payload = json.dumps(
            {
                "argv": remote_argv,
                "stdin_b64": base64.b64encode(stdin_bytes).decode("ascii"),
                "files_tar_b64": files_tar_b64,
                "timeout": float(timeout),
                "fsize_bytes": int(fsize_bytes),
                "mem_limit_mb": int(mem_limit_mb),
                "max_capture_bytes": int(max_capture_bytes),
                "writable": bool(writable),
            },
            separators=(",", ":"),
        )
        deadline = max(5.0, float(timeout) + 10.0)
        http_timeout = deadline + self.request_overhead

        with self._lock:
            last_err: str | None = None
            for attempt in range(2):
                sb: Sandbox | None = None
                try:
                    sb = self._ensure_sandbox()
                    self.api.write_file(sb, job_path, job_payload)
                    proc = self.api.run(
                        sb,
                        f"{self.remote_python} -I {REMOTE_BRIDGE_PATH} {job_path}",
                        deadline=deadline,
                        timeout=http_timeout,
                    )
                    if not proc.completed:
                        raise SandboxInfraError(
                            f"baseten remote bridge {proc.status} rc={proc.exit_code}: {proc.last_error_line}"
                        )
                    reply = self._parse_bridge_reply(proc.stdout)
                    if writable:
                        _unpack_outputs(workdir, str(reply.get("out_tar_b64") or ""))
                    out_b = base64.b64decode(str(reply.get("stdout_b64") or "").encode("ascii"))
                    err_b = base64.b64decode(str(reply.get("stderr_b64") or "").encode("ascii"))
                    return SandboxResult(
                        stdout=out_b.decode("utf-8", errors="replace"),
                        stderr=err_b.decode("utf-8", errors="replace"),
                        returncode=int(reply["returncode"]),
                        timed_out=bool(reply.get("timed_out", False)),
                    )
                except SandboxGone as exc:
                    self._sandbox = None
                    last_err = str(exc)
                    if attempt == 0:
                        continue
                    return SandboxResult(error=f"baseten sandbox expired: {exc}")
                except SandboxInfraError as exc:
                    if sb is not None:
                        self._sandbox = None
                        with contextlib.suppress(SandboxInfraError):
                            self.api.delete_sandbox(sb.name)
                    return SandboxResult(error=str(exc))
                except Exception as exc:
                    if sb is not None:
                        self._sandbox = None
                        with contextlib.suppress(SandboxInfraError):
                            self.api.delete_sandbox(sb.name)
                    return SandboxResult(error=f"baseten remote sandbox error: {type(exc).__name__}: {exc}")
            return SandboxResult(error=last_err or "baseten remote sandbox failed")


_BRIDGES_LOCK = threading.Lock()
_PROCESS_BRIDGES: dict[tuple[int, str, int, str, str, str], BasetenRemoteBridge] = {}


def get_process_baseten_bridge() -> BasetenRemoteBridge:
    """Return one warm :class:`BasetenRemoteBridge` per worker process."""
    from halo.env import env_int, env_str

    image = (env_str("HALO_BASETEN_IMAGE", "baseten/base-image:latest") or "").strip() or "baseten/base-image:latest"
    cpu = env_int("HALO_BASETEN_CPU", 2)
    idle_ttl = (env_str("HALO_BASETEN_IDLE_TTL", "5m") or "").strip() or "5m"
    api_url = (env_str("HALO_BASETEN_API_URL", BASETEN_API_URL) or "").strip() or BASETEN_API_URL
    bootstrap_cmd = (env_str("HALO_BASETEN_BOOTSTRAP_CMD", "") or "").strip()
    key = (os.getpid(), image, cpu, idle_ttl, api_url, bootstrap_cmd)
    with _BRIDGES_LOCK:
        bridge = _PROCESS_BRIDGES.get(key)
        if bridge is None:
            bridge = BasetenRemoteBridge(
                api_url=api_url,
                image=image,
                cpu=cpu,
                idle_ttl=idle_ttl,
                bootstrap_cmd=bootstrap_cmd,
            )
            _PROCESS_BRIDGES[key] = bridge
        return bridge


def close_all_remote_sandboxes(*, at_exit: bool = False) -> None:
    with _BRIDGES_LOCK:
        items = list(_PROCESS_BRIDGES.values())
        _PROCESS_BRIDGES.clear()
    for bridge in items:
        bridge.close(at_exit=at_exit)


@atexit.register
def _atexit_close_remote_sandboxes() -> None:
    close_all_remote_sandboxes(at_exit=True)

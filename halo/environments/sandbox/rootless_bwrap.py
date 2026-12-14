"""Rootless bubblewrap (--unshare-all) + user cgroup v2 Halo SandboxExecutor.

Provides fail-closed non-root isolation:
- Namespaces: `bwrap --unshare-all --die-with-parent --clearenv` (user, mount, pid, ipc, uts, net).
- Kernel cgroup v2 caps via `systemd-run --user --scope`: hard `MemoryMax`, `MemorySwapMax=0`,
  and per-execution `TasksMax` (blocks RAM bombs and fork bombs without touching desktop procs).
- Bounded I/O: stdin/stdout/stderr use `TemporaryFile` + kernel `RLIMIT_FSIZE` cap so stdout/stderr
  floods cannot buffer unbounded memory in the host process.
- Minimal read-only mounts: `/usr`, usr-merge symlinks, minimal `/etc` (`ld.so.*`, `localtime`
  only — no `/etc/passwd`, `/etc/hosts`, `/etc/ssh`, or host config), and the active Python venv.
- Explicit blank GPU visibility env vars (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`,
  `ROCR_VISIBLE_DEVICES`) and minimal `--dev /dev` (no `/dev/kfd` or `/dev/dri`).
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import pwd
import resource
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path

from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxExecutor, SandboxSession
from halo.environments.sandbox.languages import INTERPRETER_PLACEHOLDER, LanguageSpec, require_language, utf8_encodable
from halo.environments.sandbox.results import (
    SandboxAgentFault,
    SandboxInfraError,
    SandboxResult,
    compile_failure_verdict,
)
from halo.environments.sandbox.workspace import Workspace

MAX_CAPTURE_BYTES = 2 * 1024 * 1024  # 2 MiB host read limit per stream
DEFAULT_MEM_LIMIT_MB = 2048  # cgroup v2 MemoryMax
DEFAULT_TASKS_MAX = 64  # cgroup v2 TasksMax per execution
DEFAULT_FSIZE_BYTES = 16 * 1024 * 1024
_MINIMAL_ETC_PATHS: tuple[str, ...] = (
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/localtime",
)
_NOBODY_SYNC_MAX_BYTES = 32 * 1024 * 1024
_NOBODY_SYNC_MAX_FILES = 512
_PR_SET_NO_NEW_PRIVS = 38


def _is_container_env() -> bool:
    """Return True only inside an ephemeral container (Docker/Podman/HF Jobs)."""
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return True
    if os.environ.get("HF_JOB_ID") or os.environ.get("SPACE_ID"):
        return True
    try:
        cg = Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="ignore")
        if any(tok in cg for tok in ("docker", "containerd", "kubepods", "lxc", "podman")):
            return True
    except OSError:
        pass
    return False


def _resolve_nobody_ids() -> tuple[int, int]:
    try:
        pw = pwd.getpwnam("nobody")
        return int(pw.pw_uid), int(pw.pw_gid)
    except KeyError:
        return 65534, 65534


def _safe_rel_path(rel: str) -> str | None:
    norm = os.path.normpath(rel).replace("\\", "/")
    if not norm or norm in (".", "..") or norm.startswith("/") or norm.startswith("../"):
        return None
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    return norm


def _copy_regular_tree(src: str, dst: str, *, uid: int, gid: int, writable: bool) -> dict[str, tuple[int, int]]:
    """Copy regular files from ``src`` to ``dst`` (skipping symlinks/.home/.tmp) and chown to ``uid:gid``."""
    snapshot: dict[str, tuple[int, int]] = {}
    total = 0
    count = 0
    for root, dirs, files in os.walk(src, followlinks=False):
        dirs[:] = [d for d in dirs if d not in (".home", ".tmp") and not os.path.islink(os.path.join(root, d))]
        rel_root = os.path.relpath(root, src)
        if rel_root != ".":
            safe_dir = _safe_rel_path(rel_root)
            if safe_dir is None:
                dirs[:] = []
                continue
            dst_sub = os.path.join(dst, safe_dir)
            os.makedirs(dst_sub, mode=0o700, exist_ok=True)
            os.chown(dst_sub, uid, gid)
        for fn in files:
            full = os.path.join(root, fn)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            rel = _safe_rel_path(os.path.relpath(full, src))
            if rel is None:
                continue
            if count >= _NOBODY_SYNC_MAX_FILES or st.st_size > _NOBODY_SYNC_MAX_BYTES or total + st.st_size > _NOBODY_SYNC_MAX_BYTES:
                continue
            dst_file = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(dst_file), mode=0o700, exist_ok=True)
            fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                data = os.read(fd, st.st_size + 1)
            finally:
                os.close(fd)
            if len(data) > _NOBODY_SYNC_MAX_BYTES or total + len(data) > _NOBODY_SYNC_MAX_BYTES:
                continue
            with open(dst_file, "wb") as out:
                out.write(data)
            is_exec = bool(st.st_mode & 0o111)
            mode = (0o700 if is_exec else 0o600) if writable else (0o500 if is_exec else 0o400)
            os.chmod(dst_file, mode)
            os.chown(dst_file, uid, gid)
            dst_st = os.lstat(dst_file)
            snapshot[rel] = (int(dst_st.st_size), int(dst_st.st_mtime_ns))
            total += len(data)
            count += 1
    if not writable:
        for root, dirs, _ in os.walk(dst, topdown=False, followlinks=False):
            dirs[:] = [d for d in dirs if d not in (".home", ".tmp")]
            if os.path.basename(root) in (".home", ".tmp"):
                continue
            with contextlib.suppress(OSError):
                os.chmod(root, 0o500)
    return snapshot


def _sync_changed_regular_tree(src: str, dst: str, before: dict[str, tuple[int, int]]) -> None:
    """Copy newly created or modified regular files back to ``dst`` (never follows symlinks)."""
    total = 0
    count = 0
    for root, dirs, files in os.walk(src, followlinks=False):
        dirs[:] = [d for d in dirs if d not in (".home", ".tmp") and not os.path.islink(os.path.join(root, d))]
        for fn in files:
            full = os.path.join(root, fn)
            try:
                st = os.lstat(full)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            rel = _safe_rel_path(os.path.relpath(full, src))
            if rel is None:
                continue
            sig = (int(st.st_size), int(st.st_mtime_ns))
            if before.get(rel) == sig:
                continue
            if count >= _NOBODY_SYNC_MAX_FILES or st.st_size > _NOBODY_SYNC_MAX_BYTES or total + st.st_size > _NOBODY_SYNC_MAX_BYTES:
                continue
            fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                data = os.read(fd, st.st_size + 1)
            finally:
                os.close(fd)
            if len(data) > _NOBODY_SYNC_MAX_BYTES or total + len(data) > _NOBODY_SYNC_MAX_BYTES:
                continue
            target = os.path.join(dst, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if os.path.islink(target):
                os.unlink(target)
            with open(target, "wb") as out:
                out.write(data)
            if st.st_mode & 0o111:
                os.chmod(target, 0o755)
            total += len(data)
            count += 1


def _alternatives_symlinks() -> list[tuple[str, str]]:
    """Return virtual (--symlink target link_path) pairs when Debian/Ubuntu binaries route via /etc/alternatives."""
    out: list[tuple[str, str]] = []
    seen_links: set[str] = set()
    for start in ("/usr/bin/python3", "/usr/bin/cc", "/usr/bin/c++"):
        cur = Path(start)
        seen: set[Path] = set()
        while cur.is_symlink() and cur not in seen:
            seen.add(cur)
            raw = os.readlink(cur)
            nxt = Path(raw) if os.path.isabs(raw) else Path(os.path.abspath(cur.parent / raw))
            if cur.parent == Path("/etc/alternatives") and str(cur) not in seen_links:
                seen_links.add(str(cur))
                out.append((str(nxt.resolve()), str(cur)))
            cur = nxt
    return out


def _python_mounts() -> tuple[Path, ...]:
    """Mount only the active Python environment and every symlink hop along its chain, never PATH parents."""
    cur = Path(sys.executable)
    roots = [Path(sys.prefix), Path(sys.base_prefix), cur.resolve().parent.parent]
    seen: set[Path] = set()
    while cur.is_symlink() and cur not in seen:
        seen.add(cur)
        target = Path(os.readlink(cur))
        if not target.is_absolute():
            target = Path(os.path.abspath(cur.parent / target))
        roots.append(target.parent.parent)
        cur = target
    forbidden = {Path("/"), Path.home(), Path.home() / ".local"}
    return tuple(dict.fromkeys(p for p in roots if p.resolve() not in forbidden and (p / "bin").is_dir()))


def _resolve_venv_mounts() -> tuple[str, list[tuple[str, str]]]:
    """Bind the active venv separately from the project containing it."""
    venv = (Path(sys.prefix) / "pyvenv.cfg").is_file()
    mounts = []
    for path in _python_mounts():
        if path == Path("/usr") or Path("/usr") in path.parents:
            continue
        destination = "/opt/venv" if venv and path == Path(sys.prefix) else str(path)
        mounts.append((str(path.resolve()), destination))
    return ("/opt/venv/bin/python" if venv else os.path.realpath(sys.executable)), mounts


class RootlessBwrapSession(SandboxSession):
    """Per-episode persistent workspace executed inside rootless `bwrap --unshare-all` + cgroup v2."""

    def __init__(self, workspace: Workspace, executor: RootlessBwrapSandbox) -> None:
        self.workspace = workspace
        self._executor = executor

    @property
    def workdir(self) -> str:
        return self.workspace.path

    def _ensure_dir(self) -> SandboxResult | None:
        try:
            mode = os.lstat(self.workdir).st_mode
        except FileNotFoundError:
            os.makedirs(self.workdir, mode=0o700, exist_ok=True)
            return None
        if stat.S_ISDIR(mode):
            return None
        msg = "the program replaced its working directory"
        return SandboxResult(stderr=msg, returncode=126, agent_fault=msg)

    def _require_intact(self) -> None:
        broken = self._ensure_dir()
        if broken is not None:
            raise SandboxAgentFault(broken.agent_fault)

    def _write_sources(self, spec: LanguageSpec, code: str, files: dict[str, str] | None) -> SandboxResult | None:
        if files:
            refused = self.refused_auxiliary_file(files)
            if refused is not None:
                return refused
            for rel, content in files.items():
                self.workspace.write(rel, utf8_encodable(content))
        self.workspace.write(spec.source_name, utf8_encodable(code))
        return None

    def run(
        self,
        code: str,
        *,
        stdin: str = "",
        timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        language: str = "python",
        files: dict[str, str] | None = None,
    ) -> SandboxResult:
        try:
            spec = require_language(language)
        except ValueError as exc:
            return SandboxResult(error=str(exc))
        broken = self._ensure_dir()
        if broken is not None:
            return broken
        refused = self._write_sources(spec, code, files)
        if refused is not None:
            return refused
        if spec.is_compiled and spec.compile_argv is not None:
            comp = self._executor._exec_in_bwrap(
                self.workdir,
                spec.compile_argv,
                stdin_bytes=b"",
                timeout=max(timeout, 30.0),
                fsize_bytes=self._executor.fsize_bytes,
            )
            if comp.error or comp.timed_out:
                return comp
            if comp.returncode != 0:
                return compile_failure_verdict(comp.stderr, comp.stdout, comp.returncode)
        run_argv = tuple(self._executor.jail_python if a == INTERPRETER_PLACEHOLDER else a for a in spec.run_argv)
        res = self._executor._exec_in_bwrap(
            self.workdir,
            run_argv,
            stdin_bytes=utf8_encodable(stdin).encode("utf-8"),
            timeout=timeout,
            fsize_bytes=self._executor.fsize_bytes,
        )
        return self._ensure_dir() or res

    def write_file(self, path: str, content: str) -> None:
        self.reject_unsafe_path(path)
        self._require_intact()
        text = utf8_encodable(content)
        self.workspace.write(path, text)

    def read_file(self, path: str) -> str | None:
        self.reject_unsafe_path(path)
        self._require_intact()
        return self.workspace.read(path)

    def list_files(self) -> list[str]:
        self._require_intact()
        return self.workspace.files()

    def close(self) -> None:
        try:
            mode = os.lstat(self.workdir).st_mode
        except OSError:
            return
        if stat.S_ISDIR(mode):
            self.workspace.remove()
        else:
            with contextlib.suppress(OSError):
                os.unlink(self.workdir)


class RootlessBwrapSandbox(SandboxExecutor):
    """Fail-closed rootless `bwrap --unshare-all` + cgroup v2 Halo SandboxExecutor."""

    isolated: bool = True
    COMPILES_WITHOUT_TEST_INPUT: bool = True

    def __init__(
        self,
        *,
        mem_limit_mb: int = DEFAULT_MEM_LIMIT_MB,
        tasks_max: int = DEFAULT_TASKS_MAX,
        fsize_bytes: int = DEFAULT_FSIZE_BYTES,
        max_capture_bytes: int = MAX_CAPTURE_BYTES,
        base_tmp_dir: str | None = None,
    ) -> None:
        self.mem_limit_mb = int(mem_limit_mb)
        self.tasks_max = int(tasks_max)
        self.fsize_bytes = int(fsize_bytes)
        self.max_capture_bytes = int(max_capture_bytes)
        if min(self.mem_limit_mb, self.tasks_max, self.fsize_bytes, self.max_capture_bytes) < 1:
            raise ValueError("sandbox limits must be positive")
        self.base_tmp_dir = base_tmp_dir
        self._baseten_bridge = None
        self._use_container_nobody = False
        self._nobody_uid = 65534
        self._nobody_gid = 65534
        self._nobody_apply_nproc = True
        from halo.env import env_str

        backend = (env_str("HALO_SANDBOX_BACKEND", "") or "").strip().lower()
        if backend == "baseten":
            from halo.environments.sandbox.baseten_remote import get_process_baseten_bridge

            self.bwrap_path = None
            self.systemd_run_path = None
            self.isolated = False
            self.use_systemd = False
            self.mount_proc = False
            self.jail_python = "python3"
            self.ro_mounts = []
            self._baseten_bridge = get_process_baseten_bridge()
            return
        if backend == "container_nobody":
            if os.geteuid() != 0 or not _is_container_env():
                raise SandboxInfraError(
                    "HALO_SANDBOX_BACKEND=container_nobody is restricted to root inside an ephemeral container"
                )
            self.bwrap_path = None
            self.systemd_run_path = None
            self.isolated = False
            self.use_systemd = False
            self.mount_proc = False
            self.jail_python = sys.executable
            self.ro_mounts = []
            self._use_container_nobody = True
            # Multi-tenant Kubernetes nodes often already run >512 host-wide threads under
            # UID 65534 (nobody), causing setrlimit(RLIMIT_NPROC)+setuid(65534)->execve to
            # fail with EAGAIN. Prefer a dedicated per-worker unprivileged high UID (49152..59151)
            # so workers neither collide with host `nobody` nor with each other; fall back to
            # `nobody` (with and finally without lowering RLIMIT_NPROC) only if high UIDs are unmapped.
            ded_uid = 49152 + ((os.getpid() * 2654435761) % 10000)
            nob_uid, nob_gid = _resolve_nobody_ids()
            probe_candidates = [
                (ded_uid, ded_uid, True),
                (nob_uid, nob_gid, True),
                (nob_uid, nob_gid, False),
            ]
            last_probe: SandboxResult | None = None
            for cand_uid, cand_gid, cand_nproc in probe_candidates:
                self._nobody_uid = cand_uid
                self._nobody_gid = cand_gid
                self._nobody_apply_nproc = cand_nproc
                with tempfile.TemporaryDirectory(dir=self.base_tmp_dir) as td:
                    probe = self._exec_container_nobody(
                        td,
                        (
                            self.jail_python,
                            "-s",
                            "-E",
                            "-c",
                            "import os; print('ok' if (os.getuid()==os.geteuid()!=0 and 'HF_TOKEN' not in os.environ and 'BASETEN_API_KEY' not in os.environ) else 'PRIV_FAIL')",
                        ),
                        b"",
                        timeout=10.0,
                        fsize_bytes=self.fsize_bytes,
                    )
                last_probe = probe
                if probe.returncode == 0 and probe.stdout.strip() == "ok":
                    return
            raise SandboxInfraError(
                f"container_nobody probe failed: rc={getattr(last_probe, 'returncode', None)} "
                f"out={getattr(last_probe, 'stdout', '')!r} err={getattr(last_probe, 'stderr', '')!r} "
                f"err2={getattr(last_probe, 'error', '')!r}"
            )
        self.bwrap_path = shutil.which("bwrap")
        self.systemd_run_path = shutil.which("systemd-run")
        if not self.bwrap_path:
            raise SandboxInfraError("bwrap not found in PATH; refusing unisolated execution")
        self.jail_python, self.ro_mounts = _resolve_venv_mounts()
        # Prefer full systemd --user cgroup v2 + /proc isolation; fall back only to verified
        # container-namespace bwrap + RLIMIT_AS/FSIZE/CPU when no user systemd bus exists (e.g. Colab/Docker).
        modes: list[tuple[bool, bool]] = []
        if self.systemd_run_path:
            modes.append((True, True))
        modes.append((False, False))
        last_probe: SandboxResult | None = None
        self.use_systemd = False
        self.mount_proc = False
        for use_sd, mount_proc in modes:
            self.use_systemd = use_sd
            self.mount_proc = mount_proc
            with tempfile.TemporaryDirectory(dir=self.base_tmp_dir) as td:
                probe = self._exec_in_bwrap(
                    td,
                    (
                        self.jail_python,
                        "-s",
                        "-E",
                        "-c",
                        "import os; print('ok' if not os.path.exists('/etc/passwd') else 'ETC_LEAK')",
                    ),
                    b"",
                    timeout=10.0,
                    fsize_bytes=self.fsize_bytes,
                )
            last_probe = probe
            if probe.returncode == 0 and probe.stdout.strip() == "ok":
                break
        else:
            assert last_probe is not None
            raise SandboxInfraError(
                f"RootlessBwrapSandbox fail-closed probe failed: rc={last_probe.returncode} out={last_probe.stdout!r} err={last_probe.stderr!r} err2={last_probe.error!r}"
            )

    def open_session(self) -> RootlessBwrapSession:
        td = tempfile.mkdtemp(prefix="rbwrap_ws_", dir=self.base_tmp_dir)
        ws = Workspace(td)
        return RootlessBwrapSession(ws, self)

    def toolchain(self, language: str) -> str | None:
        if language in ("python", "py", "python3"):
            return f"CPython {sys.version_info.major}.{sys.version_info.minor} (rootless bwrap+cgroupv2)"
        return None

    def _build_argv(self, workdir: str, inner_argv: Iterable[str]) -> list[str]:
        assert self.bwrap_path is not None
        cmd: list[str] = []
        if self.use_systemd:
            assert self.systemd_run_path is not None
            cmd.extend(
                [
                    self.systemd_run_path,
                    "--user",
                    "--scope",
                    "-q",
                    "-p",
                    f"MemoryMax={self.mem_limit_mb}M",
                    "-p",
                    "MemorySwapMax=0",
                    "-p",
                    f"TasksMax={self.tasks_max}",
                    "--",
                ]
            )
        ns_flags = (
            ["--unshare-all"]
            if self.use_systemd
            else ["--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-net", "--unshare-uts"]
        )
        cmd.extend(
            [
                self.bwrap_path,
                *ns_flags,
                "--cap-drop",
                "ALL",
                "--die-with-parent",
                "--clearenv",
                "--setenv",
                "PATH",
                "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin",
                "--setenv",
                "HOME",
                "/sandbox/.home",
                "--setenv",
                "TMPDIR",
                "/sandbox/.tmp",
                "--setenv",
                "LANG",
                "C.UTF-8",
                "--setenv",
                "LC_ALL",
                "C.UTF-8",
                "--setenv",
                "PYTHONDONTWRITEBYTECODE",
                "1",
                "--setenv",
                "CUDA_VISIBLE_DEVICES",
                "",
                "--setenv",
                "HIP_VISIBLE_DEVICES",
                "",
                "--setenv",
                "ROCR_VISIBLE_DEVICES",
                "",
                "--setenv",
                "OMP_NUM_THREADS",
                "1",
                "--setenv",
                "OPENBLAS_NUM_THREADS",
                "1",
                "--setenv",
                "MKL_NUM_THREADS",
                "1",
                "--ro-bind",
                "/usr",
                "/usr",
            ]
        )
        # Minimal /etc files only (linker cache + tz) — zero host user/network/ssh configs.
        for etc_p in _MINIMAL_ETC_PATHS:
            if os.path.exists(etc_p):
                cmd.extend(["--ro-bind", etc_p, etc_p])
        for top in ("/bin", "/sbin", "/lib", "/lib64"):
            if os.path.islink(top):
                cmd.extend(["--symlink", os.readlink(top), top])
            elif os.path.exists(top):
                cmd.extend(["--ro-bind", top, top])
        for src, dst in self.ro_mounts:
            cmd.extend(["--ro-bind", src, dst])
        for target, link_path in _alternatives_symlinks():
            cmd.extend(["--symlink", target, link_path])
        if self.mount_proc:
            cmd.extend(["--proc", "/proc"])
        cmd.extend(
            [
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--bind",
                workdir,
                "/sandbox",
                "--chdir",
                "/sandbox",
                "--",
                *inner_argv,
            ]
        )
        return cmd

    def _exec_container_nobody(
        self,
        workdir: str,
        inner_argv: Iterable[str],
        stdin_bytes: bytes,
        timeout: float,
        fsize_bytes: int,
    ) -> SandboxResult:
        """Run inside an ephemeral container after dropping privileges to nobody + NO_NEW_PRIVS + rlimits."""
        uid, gid = self._nobody_uid, self._nobody_gid
        writable = bool(getattr(self, "writable", True))
        exec_dir = tempfile.mkdtemp(prefix="halo_nobody_", dir="/tmp")
        try:
            os.chmod(exec_dir, 0o700)
            os.chown(exec_dir, uid, gid)
            home_dir = os.path.join(exec_dir, ".home")
            tmp_dir = os.path.join(exec_dir, ".tmp")
            os.makedirs(home_dir, mode=0o700, exist_ok=True)
            os.makedirs(tmp_dir, mode=0o700, exist_ok=True)
            os.chown(home_dir, uid, gid)
            os.chown(tmp_dir, uid, gid)
            before = _copy_regular_tree(workdir, exec_dir, uid=uid, gid=gid, writable=writable)

            mem_bytes = self.mem_limit_mb * 1024 * 1024
            if self.mem_limit_mb < 512:
                as_bytes = mem_bytes
            elif self.mem_limit_mb >= 2048:
                # Rust fat-LTO and Go toolchains mmap >4 GiB virtual arenas while staying well within RSS.
                as_bytes = max(mem_bytes, 8 * 1024 * 1024 * 1024)
            else:
                as_bytes = max(mem_bytes, 4 * 1024 * 1024 * 1024)
            # RLIMIT_CPU sums across all threads; give multi-threaded toolchains headroom while wall timeout kills the pgrp.
            cpu_lim = max(4, int(timeout) * 4 + 4) if self.mem_limit_mb >= 1024 else max(2, int(timeout) + 2)
            nproc_lim = max(512, self.tasks_max * 8)

            env = {
                "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
                "HOME": home_dir,
                "TMPDIR": tmp_dir,
                "HALO_SANDBOX_DIR": exec_dir,
                "GOCACHE": os.path.join(tmp_dir, "gocache"),
                "GOPATH": os.path.join(home_dir, "go"),
                "GOMAXPROCS": "2",
                "RAYON_NUM_THREADS": "2",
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
            argv = list(inner_argv)
            if len(argv) >= 3 and argv[0] == "taskset" and argv[1] == "-c" and shutil.which("taskset") is None:
                argv = argv[3:]
            apply_nproc = bool(getattr(self, "_nobody_apply_nproc", True))

            def _preexec() -> None:
                libc = ctypes.CDLL(None, use_errno=True)
                if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
                    raise OSError("prctl(PR_SET_NO_NEW_PRIVS) failed")
                resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
                resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
                if apply_nproc:
                    with contextlib.suppress(ValueError, OSError):
                        resource.setrlimit(resource.RLIMIT_NPROC, (nproc_lim, nproc_lim))
                os.setgroups([])
                os.setgid(gid)
                os.setuid(uid)
                if os.getuid() != uid or os.geteuid() != uid:
                    raise OSError("Failed to drop privileges to nobody")

            with (
                tempfile.TemporaryFile(dir="/tmp") as feed,
                tempfile.TemporaryFile(dir="/tmp") as out_f,
                tempfile.TemporaryFile(dir="/tmp") as err_f,
            ):
                feed.write(stdin_bytes)
                feed.seek(0)
                proc = subprocess.Popen(
                    argv,
                    cwd=exec_dir,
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
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, 9)
                    proc.wait(timeout=5.0)
                out_f.seek(0)
                err_f.seek(0)
                out_b = out_f.read(self.max_capture_bytes)
                err_b = err_f.read(self.max_capture_bytes)
                rc = -9 if timed_out else int(proc.returncode)

            if writable:
                _sync_changed_regular_tree(exec_dir, workdir, before)
            return SandboxResult(
                stdout=out_b.decode("utf-8", errors="replace"),
                stderr=err_b.decode("utf-8", errors="replace"),
                returncode=rc,
                timed_out=timed_out,
            )
        except Exception as exc:
            return SandboxResult(error=f"container_nobody error: {type(exc).__name__}: {exc}")
        finally:
            if not writable:
                with contextlib.suppress(OSError):
                    os.chmod(exec_dir, 0o700)
                for root, dirs, _ in os.walk(exec_dir, followlinks=False):
                    for d in dirs:
                        with contextlib.suppress(OSError):
                            os.chmod(os.path.join(root, d), 0o700)
            shutil.rmtree(exec_dir, ignore_errors=True)

    def _exec_in_bwrap(
        self,
        workdir: str,
        inner_argv: Iterable[str],
        stdin_bytes: bytes,
        timeout: float,
        fsize_bytes: int,
    ) -> SandboxResult:
        if self._use_container_nobody:
            return self._exec_container_nobody(workdir, inner_argv, stdin_bytes, timeout, fsize_bytes)
        if self._baseten_bridge is not None:
            return self._baseten_bridge.exec_in_workdir(
                workdir,
                inner_argv,
                stdin_bytes,
                timeout,
                fsize_bytes,
                mem_limit_mb=self.mem_limit_mb,
                max_capture_bytes=self.max_capture_bytes,
                writable=getattr(self, "writable", True),
                jail_python=self.jail_python,
            )
        os.makedirs(os.path.join(workdir, ".home"), exist_ok=True)
        os.makedirs(os.path.join(workdir, ".tmp"), exist_ok=True)
        cmd = self._build_argv(workdir, inner_argv)

        # Kernel-enforced stdout/stderr cap: RLIMIT_FSIZE applies to the tempfiles passed as FDs 1 & 2,
        # so an unbounded print loop receives SIGXFSZ immediately instead of buffering in host RAM.
        out_fsize = fsize_bytes
        cpu_lim = max(2, int(timeout) + 2)

        mem_bytes = self.mem_limit_mb * 1024 * 1024
        # Go/Rust reserve large virtual arenas (~2-3 GiB) at startup; apply >=4 GiB virtual cap for
        # production limits while preserving exact low caps (<512 MiB) for RAM-bomb negative controls.
        as_bytes = mem_bytes if self.mem_limit_mb < 512 else max(mem_bytes, 4 * 1024 * 1024 * 1024)
        use_as_limit = not self.use_systemd

        def _preexec() -> None:
            if use_as_limit:
                resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))
            resource.setrlimit(resource.RLIMIT_FSIZE, (out_fsize, out_fsize))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))

        try:
            with (
                tempfile.TemporaryFile(dir=self.base_tmp_dir) as feed,
                tempfile.TemporaryFile(dir=self.base_tmp_dir) as out_f,
                tempfile.TemporaryFile(dir=self.base_tmp_dir) as err_f,
            ):
                feed.write(stdin_bytes)
                feed.seek(0)
                proc = subprocess.Popen(
                    cmd,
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
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, 9)
                    proc.wait(timeout=5.0)
                out_f.seek(0)
                err_f.seek(0)
                out_b = out_f.read(self.max_capture_bytes)
                err_b = err_f.read(self.max_capture_bytes)
                return SandboxResult(
                    stdout=out_b.decode("utf-8", errors="replace"),
                    stderr=err_b.decode("utf-8", errors="replace"),
                    returncode=-9 if timed_out else int(proc.returncode),
                    timed_out=timed_out,
                )
        except Exception as exc:
            return SandboxResult(error=f"rootless bwrap error: {type(exc).__name__}: {exc}")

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
import os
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


def _python_mounts() -> tuple[Path, ...]:
    """Mount only the active Python environment and its interpreter symlink chain, never PATH parents."""
    exe = Path(sys.executable)
    roots = [Path(sys.prefix), Path(sys.base_prefix), exe.resolve().parent.parent]
    if exe.is_symlink():
        target = Path(os.readlink(exe))
        if not target.is_absolute():
            target = Path(os.path.abspath(exe.parent / target))
        roots.append(target.parent.parent)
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
    return ("/opt/venv/bin/python" if venv else sys.executable), mounts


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
        self.bwrap_path = shutil.which("bwrap")
        self.systemd_run_path = shutil.which("systemd-run")
        if not self.bwrap_path:
            raise SandboxInfraError("bwrap not found in PATH; refusing unisolated execution")
        if not self.systemd_run_path:
            raise SandboxInfraError("systemd-run not found in PATH; refusing uncapped execution")
        self.mem_limit_mb = int(mem_limit_mb)
        self.tasks_max = int(tasks_max)
        self.fsize_bytes = int(fsize_bytes)
        self.max_capture_bytes = int(max_capture_bytes)
        if min(self.mem_limit_mb, self.tasks_max, self.fsize_bytes, self.max_capture_bytes) < 1:
            raise ValueError("sandbox limits must be positive")
        self.base_tmp_dir = base_tmp_dir
        self.jail_python, self.ro_mounts = _resolve_venv_mounts()
        # Fail-closed startup probe verifying BOTH cgroup v2 scope and bwrap isolation.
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
            if probe.returncode != 0 or probe.stdout.strip() != "ok":
                raise SandboxInfraError(
                    f"RootlessBwrapSandbox fail-closed probe failed: rc={probe.returncode} out={probe.stdout!r} err={probe.stderr!r} err2={probe.error!r}"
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
        assert self.bwrap_path is not None and self.systemd_run_path is not None
        cmd = [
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
            self.bwrap_path,
            "--unshare-all",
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
        cmd.extend(
            [
                "--proc",
                "/proc",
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

    def _exec_in_bwrap(
        self,
        workdir: str,
        inner_argv: Iterable[str],
        stdin_bytes: bytes,
        timeout: float,
        fsize_bytes: int,
    ) -> SandboxResult:
        os.makedirs(os.path.join(workdir, ".home"), exist_ok=True)
        os.makedirs(os.path.join(workdir, ".tmp"), exist_ok=True)
        cmd = self._build_argv(workdir, inner_argv)

        # Kernel-enforced stdout/stderr cap: RLIMIT_FSIZE applies to the tempfiles passed as FDs 1 & 2,
        # so an unbounded print loop receives SIGXFSZ immediately instead of buffering in host RAM.
        out_fsize = fsize_bytes
        cpu_lim = max(2, int(timeout) + 2)

        def _preexec() -> None:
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

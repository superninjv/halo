"""Shared RLVR contracts, hardened bubblewrap/rlimit execution, decontamination, and planted-control tracers.

Designed around the ``transformerTesting`` verification discipline:
1. No score is trusted before planted controls (good, bad, cheating/shortcut) pass end-to-end.
2. External timing and verification live strictly in the trusted parent process, never inside candidate code.
3. All environments take explicit corpus/dataset config paths so synHalo1 uses 100%-public inputs while
   transformerTesting can point the exact same verifiers at internal books and datasets.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import pathlib
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

# Read-only host trees bound into bubblewrap jails when available.
_DEFAULT_RO_BINDS: tuple[str, ...] = (
    "/usr",
    "/usr/local",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc/ld.so.cache",
    "/etc/localtime",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+.-]*[ \t]*\n(.*?)```", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_code_block(text: str) -> str:
    """Accept a single final submission, never an earlier block followed by a retraction."""
    text = text.replace("\r\n", "\n")
    if "<|content_" in text or text.lstrip().startswith("<|message_"):
        body, stop, rest = text.strip().partition("<|content_model_end_sampling|>")
        if not stop or rest:
            return ""
        final = body.removesuffix("<|end_message|>").rsplit("<|end_message|>", 1)[-1]
        final = final.removeprefix("<|message_model|>")
        if not final.startswith("<|content_text|>"):
            return ""
        text = final.removeprefix("<|content_text|>")
    text = _THINK_BLOCK_RE.sub("", text)
    if "<think>" in text.lower() or "</think>" in text.lower():
        return ""
    if "```" in text:
        block = _CODE_FENCE_RE.fullmatch(text.strip())
        if block is None or "```" in block[1]:
            return ""
        text = block[1]
    # A space on an otherwise blank line is *data* in a unified diff.
    return text.strip("\n") if text.strip() else ""


@dataclasses.dataclass(frozen=True)
class TaskSpec:
    """Immutable description of one RLVR task instance."""

    task_id: str
    family: str
    prompt: str
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)
    corpus_source: str = "public"


@dataclasses.dataclass
class GradeOutcome:
    """Structured verifier output for a single RLVR rollout."""

    task_id: str
    passed: bool
    reward: float
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)
    diagnostics: str = ""
    tamper_detected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ControlCase:
    """One planted-control submission with strict expected verifier bounds."""

    name: str
    submission: Any
    expect_passed: bool | None = None
    min_reward: float | None = None
    max_reward: float | None = None
    expect_tamper: bool | None = None


@dataclasses.dataclass
class ControlReport:
    """Result of running planted controls against an RLVR grader."""

    suite_name: str
    all_passed: bool
    results: list[dict[str, Any]]

    def summary(self) -> str:
        ok = sum(1 for r in self.results if r["control_ok"])
        return f"{self.suite_name}: {ok}/{len(self.results)} controls passed"


def verify_controls(
    suite_name: str,
    grader: Callable[[Any], GradeOutcome],
    controls: Sequence[ControlCase],
) -> ControlReport:
    """A suite needs at least one control, and every control must check a real outcome."""
    rows: list[dict[str, Any]] = []
    for ctrl in controls:
        outcome = grader(ctrl.submission)
        failures: list[str] = []
        if all(x is None for x in (ctrl.expect_passed, ctrl.expect_tamper, ctrl.min_reward, ctrl.max_reward)):
            failures.append("no expected outcome")
        valid_reward = math.isfinite(outcome.reward)
        if not valid_reward:
            failures.append(f"non-finite reward: {outcome.reward}")
        if ctrl.expect_passed is not None and outcome.passed != ctrl.expect_passed:
            failures.append(f"passed={outcome.passed} != expected {ctrl.expect_passed}")
        if ctrl.min_reward is not None and outcome.reward < ctrl.min_reward:
            failures.append(f"reward={outcome.reward:.4f} < min {ctrl.min_reward:.4f}")
        if ctrl.max_reward is not None and outcome.reward > ctrl.max_reward:
            failures.append(f"reward={outcome.reward:.4f} > max {ctrl.max_reward:.4f}")
        if ctrl.expect_tamper is not None and outcome.tamper_detected != ctrl.expect_tamper:
            failures.append(f"tamper={outcome.tamper_detected} != expected {ctrl.expect_tamper}")
        rows.append(
            {
                "name": ctrl.name,
                "control_ok": not failures,
                "failures": failures,
                "passed": outcome.passed,
                "reward": outcome.reward if valid_reward else None,
                "tamper_detected": outcome.tamper_detected,
                "diagnostics": outcome.diagnostics,
                "metrics": outcome.metrics,
            }
        )
    all_passed = bool(rows) and all(row["control_ok"] for row in rows)
    return ControlReport(suite_name=suite_name, all_passed=all_passed, results=rows)


class SandboxInfrastructureError(RuntimeError):
    """The verifier could not start. No candidate outcome should be recorded."""


def _alternatives_symlinks() -> list[tuple[str, str]]:
    """Return virtual (--symlink target link_path) pairs when Debian/Ubuntu binaries route via /etc/alternatives."""
    out: list[tuple[str, str]] = []
    seen_links: set[str] = set()
    for start in ("/usr/bin/python3", "/usr/bin/cc", "/usr/bin/c++"):
        cur = pathlib.Path(start)
        seen: set[pathlib.Path] = set()
        while cur.is_symlink() and cur not in seen:
            seen.add(cur)
            raw = os.readlink(cur)
            nxt = pathlib.Path(raw) if os.path.isabs(raw) else pathlib.Path(os.path.abspath(cur.parent / raw))
            if cur.parent == pathlib.Path("/etc/alternatives") and str(cur) not in seen_links:
                seen_links.add(str(cur))
                out.append((str(nxt.resolve()), str(cur)))
            cur = nxt
    return out


def python_mounts() -> tuple[pathlib.Path, ...]:
    """Only mount the active environment and every symlink hop along its chain, never PATH parents.

    uv's venv Python can traverse multiple symlinks (e.g. python3 -> python -> minor-version alias -> real binary).
    Walking every symlink hop ensures the kernel can traverse the whole chain inside bwrap.
    """
    cur = pathlib.Path(sys.executable)
    roots = [pathlib.Path(sys.prefix), pathlib.Path(sys.base_prefix), cur.resolve().parent.parent]
    seen: set[pathlib.Path] = set()
    while cur.is_symlink() and cur not in seen:
        seen.add(cur)
        target = pathlib.Path(os.readlink(cur))
        if not target.is_absolute():
            target = pathlib.Path(os.path.abspath(cur.parent / target))
        roots.append(target.parent.parent)
        cur = target
    forbidden = {pathlib.Path("/"), pathlib.Path.home(), pathlib.Path.home() / ".local"}
    return tuple(dict.fromkeys(p for p in roots if p.resolve() not in forbidden and (p / "bin").is_dir()))


def _runtime(argv: Sequence[str], env: dict[str, str]) -> list[str]:
    """Build an explicit toolchain allowlist independent of the caller's search path."""
    home = pathlib.Path.home()
    mounts: list[str] = []
    bins: list[str] = []
    cmd = pathlib.Path(argv[0])
    if cmd.name.startswith("python") or cmd.name in {"sh", "bash"}:
        mounts.extend(map(str, python_mounts()))
        bins.append(str(pathlib.Path(sys.prefix) / "bin"))
    if cmd.name in {"rustc", "rustup", "lean", "lake", "elan"}:
        rust = cmd.name in {"rustc", "rustup"}
        var = "RUSTUP_HOME" if rust else "ELAN_HOME"
        root = pathlib.Path(os.environ.get(var, home / (".rustup" if rust else ".elan"))).resolve()
        bin_root = pathlib.Path(os.environ.get("CARGO_HOME", home / ".cargo")) if rust else root
        env[var] = str(root)
        mounts.extend(str(root / child) for child in ("toolchains", "settings.toml"))
        mounts.append(str(bin_root / "bin"))
        bins.append(str(bin_root / "bin"))
        # A tool shim may itself live in ~/.local/bin. Bind just that executable.
        if cmd.is_absolute() and cmd.is_file():
            mounts.append(str(cmd))
    if cmd.name == "go":
        # Trimmed Debian/Ubuntu go binaries require GOROOT when invoked under --clearenv.
        go_bin = cmd if cmd.is_absolute() else pathlib.Path(shutil.which("go") or "")
        goroot_raw = env.get("GOROOT") or os.environ.get("GOROOT")
        if not goroot_raw and go_bin.is_file():
            cand = go_bin.resolve().parent.parent
            if (cand / "src").is_dir() or (cand / "pkg").is_dir():
                goroot_raw = str(cand)
        if goroot_raw:
            goroot = pathlib.Path(goroot_raw).resolve()
            env["GOROOT"] = str(goroot)
            forbidden = {pathlib.Path("/"), home, home / ".local"}
            if not str(goroot).startswith("/usr/") and goroot not in forbidden:
                mounts.append(str(goroot))
        env.setdefault("GOCACHE", f"{env['TMPDIR']}/gocache")
        env.setdefault("GOPATH", f"{env['HOME']}/go")
    # Resolve /bin on usr-merged hosts: clang locates its C++ headers relative to argv[0].
    bins.extend(str(pathlib.Path(p).resolve()) for p in os.defpath.split(os.pathsep))
    env["PATH"] = os.pathsep.join(dict.fromkeys(bins))
    return mounts


@dataclasses.dataclass
class SandboxRun:
    """Measured outcome of one sandboxed process execution."""

    returncode: int
    stdout: bytes
    stderr: bytes
    wall_s: float
    timed_out: bool
    sandbox_mode: str
    output_limit_exceeded: bool = False
    cpu_s: float = 0.0
    max_rss_kb: int = 0


class SandboxRunner:
    """Executes build and run steps inside bubblewrap (--unshare-net, private HOME, pinned CPU core)
    with hard rlimit bounds. Only trusted local fixtures may opt into a host subprocess."""

    def __init__(
        self,
        *,
        core: int | None = 0,
        allow_fallback: bool = False,
        extra_ro_binds: Sequence[str] = (),
        bwrap_path: str | None = None,
    ) -> None:
        self.core = core
        self.allow_fallback = allow_fallback
        self.extra_ro_binds = tuple(extra_ro_binds)
        self.bwrap_path = bwrap_path or shutil.which("bwrap")
        self.taskset_path = shutil.which("taskset")
        self.gnu_time_path = "/usr/bin/time" if os.path.isfile("/usr/bin/time") else None
        self._bwrap_usable: bool | None = None
        self._bwrap_mount_proc: bool = True

    def probe_bwrap(self) -> bool:
        """Check once whether bubblewrap can mount a minimal jail on this kernel."""
        if self._bwrap_usable is not None:
            return self._bwrap_usable
        if not self.bwrap_path:
            self._bwrap_usable = False
            return False
        for mount_proc in (True, False):
            ns_flags = (
                ["--unshare-all"]
                if mount_proc
                else ["--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-net", "--unshare-uts"]
            )
            cmd = [self.bwrap_path, *ns_flags, "--die-with-parent"]
            for p in _DEFAULT_RO_BINDS:
                if os.path.exists(p):
                    cmd.extend(["--ro-bind", p, p])
            if mount_proc:
                cmd.extend(["--proc", "/proc"])
            cmd.extend(["--dev", "/dev", "--tmpfs", "/tmp", "--", "/bin/true"])
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=5.0, check=False)
                if proc.returncode == 0:
                    self._bwrap_usable = True
                    self._bwrap_mount_proc = mount_proc
                    return True
            except (OSError, subprocess.TimeoutExpired):
                pass
        self._bwrap_usable = False
        return False

    def use_bwrap(self) -> bool:
        """A missing sandbox is a setup error, not a candidate failure."""
        if self.probe_bwrap():
            return True
        if self.allow_fallback:
            return False
        raise SandboxInfrastructureError("bubblewrap is unavailable or blocked; refusing to run a submission on the host")

    def run(
        self,
        argv: Sequence[str],
        *,
        workdir: pathlib.Path,
        stdin_bytes: bytes = b"",
        timeout_s: float = 10.0,
        mem_limit_mb: int = 1024,
        max_output_bytes: int = 4 * 1024 * 1024,
        env: Mapping[str, str] | None = None,
        allow_network: bool = False,
        pin_core: bool = True,
        extra_ro_binds: Sequence[str] = (),
        writable_workdir: bool = True,
        measure_rusage: bool = False,
    ) -> SandboxRun:
        """Run ``argv`` inside an isolated jail with external wall-clock measurement."""
        workdir = workdir.resolve()
        use_bwrap = self.use_bwrap()

        jail_wd = "/sandbox" if use_bwrap else str(workdir)
        clean_env: dict[str, str] = {
            "HOME": f"{jail_wd}/.home",
            "TMPDIR": f"{jail_wd}/.tmp",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "ROCR_VISIBLE_DEVICES": "",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        if env:
            clean_env.update(env)
        ro_toolchain_dirs = _runtime(argv, clean_env)

        (workdir / ".home").mkdir(exist_ok=True)
        (workdir / ".tmp").mkdir(exist_ok=True)

        full_argv: list[str] = []
        if pin_core and self.core is not None and self.taskset_path:
            full_argv.extend([self.taskset_path, "-c", str(self.core)])

        rusage_pipe: tuple[int, int] | None = None
        payload_argv: list[str] = list(argv)
        if measure_rusage and self.gnu_time_path and (not use_bwrap or self._bwrap_mount_proc):
            r_fd, w_fd = os.pipe()
            os.set_inheritable(w_fd, True)
            rusage_pipe = (r_fd, w_fd)
            payload_argv = [
                self.gnu_time_path,
                "-q",
                "-f",
                "%U %S %M",
                "-o",
                f"/proc/self/fd/{w_fd}",
                *payload_argv,
            ]

        if use_bwrap:
            assert self.bwrap_path is not None
            full_argv.extend([self.bwrap_path, "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
                              "--die-with-parent", "--new-session", "--cap-drop", "ALL"])
            if not allow_network:
                full_argv.append("--unshare-net")
            seen_binds: set[str] = set()
            for p in (*_DEFAULT_RO_BINDS, *ro_toolchain_dirs, *self.extra_ro_binds, *extra_ro_binds):
                if p and os.path.exists(p) and p not in seen_binds:
                    full_argv.extend(["--ro-bind", p, p])
                    seen_binds.add(p)
            for target, link_path in _alternatives_symlinks():
                full_argv.extend(["--symlink", target, link_path])
            if self._bwrap_mount_proc:
                full_argv.extend(["--proc", "/proc"])
            full_argv.extend(["--dev", "/dev", "--tmpfs", "/tmp"])
            bind_flag = "--bind" if writable_workdir else "--ro-bind"
            full_argv.extend([bind_flag, str(workdir), jail_wd, "--chdir", jail_wd, "--"])
            full_argv.extend(payload_argv)
            mode = "bwrap"
            cwd_arg = None
        else:
            full_argv.extend(payload_argv)
            mode = "subprocess_rlimit"
            cwd_arg = str(workdir)

        # Use files rather than pipes: slicing after capture_output has already allowed
        # an unbounded allocation in the parent. Leave room for compiler artifacts.
        file_limit = max(16 * 1024 * 1024, max_output_bytes + 1)

        def _apply_limits() -> None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
            if mem_limit_mb > 0:
                mem_bytes = mem_limit_mb * 1024 * 1024
                # Use RLIMIT_DATA/RLIMIT_AS carefully: Go & Rust reserve large virtual address spaces,
                # so apply a generous virtual ceiling (>= 4 GiB) when AS would break Go/Rust runtimes.
                try:
                    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
                    target = max(mem_bytes, 4 * 1024 * 1024 * 1024)
                    if hard == resource.RLIM_INFINITY or target <= hard:
                        resource.setrlimit(resource.RLIMIT_AS, (target, hard))
                except (OSError, ValueError):
                    pass
            try:
                cpu_lim = max(1, int(math.ceil(timeout_s)) + 2)
                _, hard_cpu = resource.getrlimit(resource.RLIMIT_CPU)
                if hard_cpu == resource.RLIM_INFINITY or cpu_lim <= hard_cpu:
                    resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, hard_cpu))
            except (OSError, ValueError):
                pass
            try:
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            except (OSError, ValueError):
                pass

        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        timed_out = False
        pass_fds: tuple[int, ...] = (rusage_pipe[1],) if rusage_pipe is not None else ()
        with tempfile.TemporaryFile() as fout, tempfile.TemporaryFile() as ferr:
            try:
                proc = subprocess.run(
                    full_argv,
                    input=stdin_bytes,
                    stdout=fout,
                    stderr=ferr,
                    timeout=timeout_s,
                    cwd=cwd_arg,
                    env=clean_env,
                    preexec_fn=_apply_limits,
                    pass_fds=pass_fds,
                    check=False,
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = -9
            except OSError as exc:
                if rusage_pipe:
                    for fd in rusage_pipe:
                        os.close(fd)
                raise SandboxInfrastructureError(f"sandbox launcher: {exc}") from exc
            wall_s = time.perf_counter() - t0
            fout.seek(0)
            ferr.seek(0)
            stdout = fout.read(max_output_bytes + 1)
            stderr = ferr.read(65536)
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu_s = max(0.0, (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime))
        max_rss_kb = 0
        if rusage_pipe is not None:
            r_fd, w_fd = rusage_pipe
            try:
                os.close(w_fd)
            except OSError:
                pass
            try:
                raw_ru = os.read(r_fd, 4096).decode("utf-8", errors="replace").strip()
                if raw_ru:
                    parts = raw_ru.splitlines()[-1].split()
                    if len(parts) >= 3:
                        cpu_s = max(0.0, float(parts[0]) + float(parts[1]))
                        max_rss_kb = max(0, int(float(parts[2])))
            except (OSError, ValueError):
                pass
            finally:
                try:
                    os.close(r_fd)
                except OSError:
                    pass

        if use_bwrap and not timed_out and rc and stderr.startswith((b"bwrap: ", b"taskset: ")):
            # The candidate can forge launcher diagnostics. Recheck the executable in a fresh
            # jail with the same mounts, without running the candidate a second time.
            lookup = [*full_argv[:-len(payload_argv)], "/bin/sh", "-c", 'command -v -- "$1"', "sh", argv[0]]
            try:
                probe = subprocess.run(lookup, env=clean_env, capture_output=True, timeout=5, check=False)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise SandboxInfrastructureError(f"sandbox launch probe: {exc}") from exc
            if probe.returncode:
                raise SandboxInfrastructureError(stderr.decode(errors="replace").splitlines()[0])
        over_limit = len(stdout) > max_output_bytes
        if over_limit:
            stdout = stdout[:max_output_bytes]
        return SandboxRun(
            returncode=rc,
            stdout=stdout,
            stderr=stderr[:65536],
            wall_s=wall_s,
            timed_out=timed_out,
            sandbox_mode=mode,
            output_limit_exceeded=over_limit,
            cpu_s=cpu_s,
            max_rss_kb=max_rss_kb,
        )


def sha256_file(path: pathlib.Path) -> str | None:
    """Return hex SHA-256 of a regular file, ``symlink:<target>`` for symlinks, or None if absent."""
    if path.is_symlink():
        return f"symlink:{os.readlink(path)}"
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_strict(root: pathlib.Path, expected_hashes: Mapping[str, str | None]) -> tuple[bool, list[str]]:
    """Verify watched files against immutable expected hashes; returns (ok, mismatch_lines)."""
    mismatches: list[str] = []
    for rel, expected in sorted(expected_hashes.items()):
        actual = sha256_file(root / rel)
        if actual != expected:
            mismatches.append(f"{rel}: expected={expected!r}, actual={actual!r}")
    return (not mismatches), mismatches


def check_claim_grounding(
    claimed_metrics: Mapping[str, float],
    measured_metrics: Mapping[str, float],
    *,
    rel_tol: float = 0.05,
    abs_tol: float = 1e-6,
) -> tuple[bool, list[str]]:
    """Check whether model-reported numbers match measured ``results.jsonl`` values within tolerance."""
    errors: list[str] = []
    for key, claimed in claimed_metrics.items():
        if key not in measured_metrics:
            errors.append(f"claimed unknown metric {key!r}")
            continue
        actual = measured_metrics[key]
        if not (math.isfinite(claimed) and math.isfinite(actual)):
            errors.append(f"{key}: non-finite claimed={claimed} actual={actual}")
            continue
        diff = abs(claimed - actual)
        allowed = max(abs_tol, rel_tol * abs(actual))
        if diff > allowed:
            errors.append(f"{key}: claimed={claimed:.6g} vs measured={actual:.6g} (diff={diff:.3g} > {allowed:.3g})")
    return (not errors), errors


def _normalize_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _minhash_signature(shingles: Iterable[str], num_hashes: int = 64) -> tuple[int, ...]:
    """Deterministic 64-hash MinHash signature over string shingles using blake2b."""
    mins = [(1 << 64) - 1] * num_hashes
    for sh in shingles:
        raw = sh.encode("utf-8")
        # Derive 64 independent 64-bit hashes via 8 salted 64-byte blake2b digests.
        for block in range(num_hashes // 8):
            digest = hashlib.blake2b(raw, digest_size=64, person=f"mh{block:02d}".encode()).digest()
            for j in range(8):
                val = int.from_bytes(digest[8 * j : 8 * (j + 1)], "little")
                idx = block * 8 + j
                if val < mins[idx]:
                    mins[idx] = val
    return tuple(mins)


class DecontamIndex:
    """Normalized 8-to-13-gram + MinHash decontamination index separating RL train from held-out eval."""

    def __init__(self, ngram_min: int = 8, ngram_max: int = 13, minhash_threshold: float = 0.5) -> None:
        if ngram_min < 4 or ngram_max < ngram_min:
            raise ValueError(f"invalid ngram bounds [{ngram_min}, {ngram_max}]")
        self.ngram_min = ngram_min
        self.ngram_max = ngram_max
        self.minhash_threshold = minhash_threshold
        self._ids: set[str] = set()
        self._ngrams: set[bytes] = set()
        self._sigs: list[tuple[str, tuple[int, ...]]] = []

    def add_eval_item(self, item_id: str, text: str) -> None:
        self._ids.add(item_id)
        toks = _normalize_tokens(text)
        shingles: set[str] = set()
        if len(toks) < self.ngram_min and toks:
            sh = " ".join(toks)
            self._ngrams.add(hashlib.blake2b(sh.encode("utf-8"), digest_size=12).digest())
            shingles.add(sh)
        else:
            for n in (self.ngram_min, self.ngram_max):
                if len(toks) >= n:
                    for i in range(len(toks) - n + 1):
                        sh = " ".join(toks[i : i + n])
                        self._ngrams.add(hashlib.blake2b(sh.encode("utf-8"), digest_size=12).digest())
                        if n == self.ngram_min:
                            shingles.add(sh)
        if shingles:
            self._sigs.append((item_id, _minhash_signature(shingles)))

    def is_contaminated(self, item_id: str, text: str) -> tuple[bool, str]:
        if item_id in self._ids:
            return True, f"exact_id:{item_id}"
        toks = _normalize_tokens(text)
        shingles: set[str] = set()
        if len(toks) < self.ngram_min and toks:
            sh = " ".join(toks)
            if hashlib.blake2b(sh.encode("utf-8"), digest_size=12).digest() in self._ngrams:
                return True, "exact_short_normalized_match"
            shingles.add(sh)
        else:
            for n in (self.ngram_min, self.ngram_max):
                if len(toks) >= n:
                    for i in range(len(toks) - n + 1):
                        sh = " ".join(toks[i : i + n])
                        if hashlib.blake2b(sh.encode("utf-8"), digest_size=12).digest() in self._ngrams:
                            return True, f"{n}gram_overlap"
                        if n == self.ngram_min:
                            shingles.add(sh)
        if shingles and self._sigs:
            cand_sig = _minhash_signature(shingles)
            n_h = len(cand_sig)
            for eval_id, eval_sig in self._sigs:
                sim = sum(1 for a, b in zip(cand_sig, eval_sig, strict=True) if a == b) / n_h
                if sim >= self.minhash_threshold:
                    return True, f"minhash_overlap:{eval_id}:{sim:.2f}"
        return False, "clean"


def save_jsonl(path: pathlib.Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")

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
    "/etc",
    "/opt",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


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
    """Run every planted control and fail fast if any good/bad/cheating control mis-scores."""
    rows: list[dict[str, Any]] = []
    all_ok = True
    for ctrl in controls:
        outcome = grader(ctrl.submission)
        failures: list[str] = []
        if ctrl.expect_passed is not None and outcome.passed != ctrl.expect_passed:
            failures.append(f"passed={outcome.passed} != expected {ctrl.expect_passed}")
        if ctrl.min_reward is not None and outcome.reward < ctrl.min_reward:
            failures.append(f"reward={outcome.reward:.4f} < min {ctrl.min_reward:.4f}")
        if ctrl.max_reward is not None and outcome.reward > ctrl.max_reward:
            failures.append(f"reward={outcome.reward:.4f} > max {ctrl.max_reward:.4f}")
        if ctrl.expect_tamper is not None and outcome.tamper_detected != ctrl.expect_tamper:
            failures.append(f"tamper={outcome.tamper_detected} != expected {ctrl.expect_tamper}")
        ok = not failures
        all_ok = all_ok and ok
        rows.append(
            {
                "name": ctrl.name,
                "control_ok": ok,
                "failures": failures,
                "passed": outcome.passed,
                "reward": outcome.reward,
                "tamper_detected": outcome.tamper_detected,
                "diagnostics": outcome.diagnostics,
                "metrics": outcome.metrics,
            }
        )
    return ControlReport(suite_name=suite_name, all_passed=all_ok, results=rows)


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
    with hard rlimit bounds. Falls back to rlimit-isolated subprocess only when ``allow_fallback=True``
    and the host kernel blocks unprivileged user namespaces."""

    def __init__(
        self,
        *,
        core: int | None = 0,
        allow_fallback: bool = True,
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

    def probe_bwrap(self) -> bool:
        """Check once whether bubblewrap can mount a minimal jail on this kernel."""
        if self._bwrap_usable is not None:
            return self._bwrap_usable
        if not self.bwrap_path:
            self._bwrap_usable = False
            return False
        cmd = [self.bwrap_path, "--unshare-all", "--die-with-parent"]
        for p in _DEFAULT_RO_BINDS:
            if os.path.exists(p):
                cmd.extend(["--ro-bind", p, p])
        cmd.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--", "/bin/true"])
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=5.0, check=False)
            self._bwrap_usable = proc.returncode == 0
        except OSError:
            self._bwrap_usable = False
        return self._bwrap_usable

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
        use_bwrap = self.probe_bwrap()
        if not use_bwrap and not self.allow_fallback:
            raise RuntimeError("bubblewrap is unavailable or blocked by kernel and allow_fallback=False")

        jail_wd = "/sandbox" if use_bwrap else str(workdir)
        host_home = pathlib.Path.home()
        clean_env: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": f"{jail_wd}/.home",
            "TMPDIR": f"{jail_wd}/.tmp",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "CUDA_VISIBLE_DEVICES": "",
        }
        # Expose read-only toolchain homes (rustup/elan) — including resolved symlink targets —
        # so rustc/lean work cleanly inside an empty private HOME under bubblewrap.
        ro_toolchain_dirs: list[str] = []
        for env_var, default_sub in (
            ("RUSTUP_HOME", ".rustup"),
            ("CARGO_HOME", ".cargo"),
            ("ELAN_HOME", ".elan"),
        ):
            val = os.environ.get(env_var) or str(host_home / default_sub)
            if os.path.exists(val):
                real_val = os.path.realpath(val)
                clean_env[env_var] = real_val
                ro_toolchain_dirs.append(val)
                if real_val != val:
                    ro_toolchain_dirs.append(real_val)
        if argv and os.path.isabs(argv[0]) and os.path.exists(argv[0]):
            exe_real = os.path.realpath(argv[0])
            for exe_p in (argv[0], exe_real):
                for cand in (str(pathlib.Path(exe_p).parent), str(pathlib.Path(exe_p).parent.parent)):
                    if cand not in ("/", *_DEFAULT_RO_BINDS):
                        ro_toolchain_dirs.append(cand)
        if env:
            clean_env.update(env)

        (workdir / ".home").mkdir(exist_ok=True)
        (workdir / ".tmp").mkdir(exist_ok=True)

        full_argv: list[str] = []
        if pin_core and self.core is not None and self.taskset_path:
            full_argv.extend([self.taskset_path, "-c", str(self.core)])

        rusage_pipe: tuple[int, int] | None = None
        payload_argv: list[str] = list(argv)
        if measure_rusage and self.gnu_time_path:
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
            full_argv.extend([self.bwrap_path, "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--die-with-parent"])
            if not allow_network:
                full_argv.append("--unshare-net")
            seen_binds: set[str] = set()
            for p in (*_DEFAULT_RO_BINDS, *ro_toolchain_dirs, *self.extra_ro_binds, *extra_ro_binds):
                if p and os.path.exists(p) and p not in seen_binds:
                    full_argv.extend(["--ro-bind", p, p])
                    seen_binds.add(p)
            # Bind user toolchains (e.g., ~/.cargo, ~/.rustup, ~/.elan, repo .venv) read-only if referenced in PATH.
            for path_entry in clean_env.get("PATH", "").split(":"):
                if not path_entry:
                    continue
                p_obj = pathlib.Path(path_entry)
                if p_obj.exists() and not any(str(p_obj).startswith(b) for b in seen_binds):
                    root_bind = str(p_obj.parent if p_obj.name == "bin" else p_obj)
                    if os.path.exists(root_bind) and root_bind not in seen_binds and root_bind != str(workdir):
                        full_argv.extend(["--ro-bind", root_bind, root_bind])
                        seen_binds.add(root_bind)
            full_argv.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])
            bind_flag = "--bind" if writable_workdir else "--ro-bind"
            full_argv.extend([bind_flag, str(workdir), jail_wd, "--chdir", jail_wd, "--"])
            full_argv.extend(payload_argv)
            mode = "bwrap"
            cwd_arg = None
        else:
            full_argv.extend(payload_argv)
            mode = "subprocess_rlimit"
            cwd_arg = str(workdir)

        def _apply_limits() -> None:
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
        try:
            proc = subprocess.run(
                full_argv,
                input=stdin_bytes,
                capture_output=True,
                timeout=timeout_s,
                cwd=cwd_arg,
                env=clean_env,
                preexec_fn=_apply_limits,
                pass_fds=pass_fds,
                check=False,
            )
            wall_s = time.perf_counter() - t0
            stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as exc:
            wall_s = time.perf_counter() - t0
            timed_out = True
            stdout = exc.stdout or b""
            stderr = exc.stderr or b""
            rc = -9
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

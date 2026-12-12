"""Persistent CPU-only RSIE worker. Only numeric batches cross the jail boundary."""

from __future__ import annotations

import contextlib
import functools
import os
import select
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .common import SandboxInfrastructureError, _alternatives_symlinks, python_mounts

# runner.py's address-space budget, runner{,_c}.py's wall budgets. GCC gets a
# bounded private build tree, not write access to any host directory.
_BUILD_BYTES = 128 << 20
_ENV = {
    "PATH": os.defpath,
    "HOME": "/work",
    "TMPDIR": "/work",
    "CUDA_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}

# Each record is row-major x, then gamma and beta. Never reuse an output
# across calls: unwritten lanes must stay NaN, not keep the preceding answer.
_C_DRIVER = r"""
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
void ln_gelu(const float*, const float*, const float*, float*, int, int, float);
int main(void) {
    int fd = open("/src/inputs", O_RDONLY);
    off_t size = lseek(fd, 0, SEEK_END);
    const float *data = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
    float *out = malloc(size);
    if (data == MAP_FAILED || !out) return 1;
    int h[3];
    while (fread(h, sizeof h, 1, stdin)) {
        int n = h[0], d = h[1], calls = h[2], len = n*d;
        memset(out, 0xff, calls*len*sizeof(float));
        for (int i = 0; i < calls; ++i) {
            const float *x = data + i*(len+2*d);
            ln_gelu(x, x+len, x+len+d, out+i*len, n, d, 1e-5f);
        }
        if (fwrite(out, sizeof(float), len*calls, stdout) != (size_t)(len*calls)) return 2;
        fflush(stdout);
    }
    return 0;
}
"""

_PY_DRIVER = """
import sys, struct
import numpy as np
sys.stdout.buffer.write(b"R")
sys.stdout.buffer.flush()
scope = {"np": np}
exec(open('/src/kernel').read(), scope)
while header := sys.stdin.buffer.read(12):
    n, d, count = struct.unpack('=iii', header)
    x = np.fromfile('/src/inputs', dtype='=f4', count=count)
    args = [x[:n*d].reshape(n,d)]
    if count > n*d:
        shape = (d,) if sys.argv[1] == 'layernorm' else (n,d)
        args.extend(v.reshape(shape) for v in np.split(x[n*d:], 2))
    out = np.asarray(scope[sys.argv[1]](*args))
    if out.shape != (n,d) or out.dtype.kind not in 'fiu': sys.exit(2)
    sys.stdout.buffer.write(out.astype('=f4', copy=False).tobytes())
    sys.stdout.buffer.flush()
"""


class Rejected(Exception):
    """A submission failed, as opposed to a missing runtime or a broken oracle."""


@functools.cache
def _bwrap_ns_flags() -> tuple[str, ...]:
    """Use full --unshare-all --disable-userns on bare Linux; fall back cleanly in read-only /proc/sys containers."""
    candidates = (
        ("--unshare-all", "--unshare-user", "--disable-userns"),
        ("--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-net", "--unshare-uts"),
    )
    for flags in candidates:
        probe = ["bwrap", *flags, "--new-session", "--die-with-parent"]
        for p in ("/usr", "/lib", "/lib64", "/bin"):
            if Path(p).exists():
                probe += ["--ro-bind", p, p]
        probe += ["--dev", "/dev", "--", "/bin/true"]
        try:
            if subprocess.run(probe, capture_output=True, timeout=5.0, check=False).returncode == 0:
                return flags
        except (OSError, subprocess.TimeoutExpired):
            pass
    return candidates[0]


def _command(core: int, src: Path, entry: str | None) -> list[str]:
    # SandboxRunner.run is a one-shot capture. A persistent worker lets the
    # host stop the clock on the last output byte, not on sandbox teardown.
    cmd = [
        "taskset",
        "-c",
        str(core),
        "bwrap",
        *_bwrap_ns_flags(),
        "--new-session",
        "--die-with-parent",
    ]
    roots = {Path(p) for p in ("/usr", "/lib", "/lib64", "/bin")}
    if entry:
        roots.update(python_mounts())
    for path in sorted(roots):
        if path.is_dir() and not any(parent in roots for parent in path.parents):
            cmd += ["--ro-bind", str(path), str(path)]
    for target, link_path in _alternatives_symlinks():
        cmd += ["--symlink", target, link_path]
    cmd += [
        "--dev",
        "/dev",
        "--size",
        str(_BUILD_BYTES),
        "--tmpfs",
        "/work",
        "--ro-bind",
        str(src),
        "/src",
        "--chdir",
        "/work",
        "--",
        "prlimit",
        "--as=4294967296",
        "--core=0",
        "--cpu=90",
        "--",
    ]
    # Only the fixed shell script runs before the second prlimit. GCC accepts
    # source files, never flags from the submission. No candidate text in argv.
    if entry:
        return cmd + ["prlimit", "--nproc=1", "--", sys.executable, "-IB", "/src/driver", entry]
    return cmd + [
        "sh",
        "-ec",
        "command -v gcc >/dev/null; printf R; "
        "gcc -std=c11 -O2 -mavx2 -mfma -x c /src/kernel /src/driver -lm -o kernel; "
        "exec prlimit --nproc=1 -- ./kernel",
    ]


class Worker:
    def __init__(self, process: subprocess.Popen, inputs: np.ndarray, timeout: int, trusted: bool):
        self.failure = SandboxInfrastructureError if trusted else Rejected
        self.process = process
        self.inputs = inputs
        self.deadline = time.monotonic() + timeout
        self.fd = process.stdout.fileno()
        os.set_blocking(self.fd, False)

    def receive(self, dst: np.ndarray) -> None:
        remaining = memoryview(dst).cast("B")
        while remaining:
            if time.monotonic() >= self.deadline:
                raise self.failure("worker timeout")
            try:
                n = os.readv(self.fd, [remaining])
            except BlockingIOError:
                if not select.select([self.fd], [], [], max(0, self.deadline - time.monotonic()))[0]:
                    raise self.failure("worker timeout") from None
                continue
            if not n:
                raise self.failure("compile/runtime failure or short output")
            remaining = remaining[n:]

    def run(self, shape: tuple[int, int], batch: np.ndarray, *, python: bool = False) -> tuple[np.ndarray, float]:
        calls = len(batch)
        header = struct.pack("=iii", *shape, batch.size if python else calls)
        result = np.empty((calls, *shape), dtype=np.float32)
        start = time.perf_counter_ns()
        self.inputs[: batch.size] = batch.ravel()
        try:
            os.write(self.process.stdin.fileno(), header)
        except BrokenPipeError as exc:
            raise self.failure("worker exited") from exc
        self.receive(result)
        return result, (time.perf_counter_ns() - start) / (1e6 * calls)

    def finish(self) -> None:
        self.process.stdin.close()
        if not select.select([self.fd], [], [], max(0, self.deadline - time.monotonic()))[0]:
            raise self.failure("worker timeout on exit")
        if os.read(self.fd, 1):
            raise self.failure("extra output")
        try:
            if self.process.wait(timeout=max(0, self.deadline - time.monotonic())):
                raise self.failure("nonzero exit")
        except subprocess.TimeoutExpired as exc:
            raise self.failure("worker timeout on exit") from exc


@contextlib.contextmanager
def isolated(
    core: int,
    kernel: str,
    capacity: int,
    *,
    entry: str | None = None,
    prelude: str = "",
    driver: str = _C_DRIVER,
    trusted: bool = False,
):
    scratch = Path(__file__).resolve().parents[2] / ".scratch"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="rsie-") as tmp:
        src = Path(tmp)
        (src / "kernel").write_text(prelude + kernel)
        (src / "driver").write_text(_PY_DRIVER if entry else prelude + driver)
        inputs = np.memmap(src / "inputs", dtype=np.float32, mode="w+", shape=(capacity,))
        with subprocess.Popen(
            _command(core, src, entry),
            env=_ENV,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        ) as proc:
            try:
                worker = Worker(proc, inputs, 60 if entry else 90, trusted)
                if not select.select([worker.fd], [], [], 5)[0] or os.read(worker.fd, 1) != b"R":
                    raise SandboxInfrastructureError(
                        "RSIE jail setup failed; check bwrap, taskset and compiler availability"
                    )
                yield worker
                worker.finish()
            finally:
                if proc.poll() is None:
                    proc.kill()

# SPDX-License-Identifier: Apache-2.0
"""LLM Research & Systems Engineering RLVR Environment.

Contamination-free, CPU-only verifiable RLVR benchmark and training suite covering
eight core frontier LLM research and systems engineering skill families:

1. ``offpolicy_rl_loss``: Token-level / sequence-level off-policy RL losses (DAPO
   asymmetric clipping, Truncated Importance Sampling, dual-clip, overlong filtering,
   GSPO geometric-mean ratios, K2/K3 KL estimators, ESS, and exact analytical gradients).
2. ``lossless_spec_sampling``: Lossless speculative decoding verification, residual
   rejection distributions ``norm(max(0, p - q))``, bonus-token sampling, temperature/
   top-p truncation, and multi-branch sequential residual verification.
3. ``chunked_packed_ce``: Memory-bounded chunked cross-entropy, Shannon entropy,
   logit softcapping, auxiliary z-loss, and exact ``dL/dh`` & ``dL/dW`` backward over
   packed ``cu_seqlens`` sequences with strict zero cross-document leakage and bounded
   peak memory verified via kernel RSS delta on large-vocab inputs.
4. ``scaling_law_forecast``: Chinchilla and data-constrained multi-epoch scaling-law
   surface fitting under measurement noise and outliers, 10x-40x extrapolation, and
   compute-optimal ``(N*, D*)`` allocation.
5. ``orth_activation_steering``: Gram-Schmidt / SVD orthogonalized activation steering,
   rank-k directional ablation, and covariance-whitened nullspace steering with strict
   zero drift on protected control subspaces and explicit vector/output consistency.
6. ``topk_sae_recovery``: Sparse autoencoder training on ``X_train`` ONLY (``X_val``
   strictly held out in parent) covering TopK SAEs (train) and JumpReLU SAEs with
   learned per-feature log-thresholds (eval), enforcing unit-norm decoder columns,
   active sparsity bounds, held-out ``R^2``, and ground-truth atom recovery.
7. ``paged_tq_attention``: Block-table paged causal GQA attention with copy-on-write
   shared prefix pages, unquantized sink tokens (``prefix_keep``), symmetric INT4/INT3
   and Walsh-Hadamard rotated quantization, softcap, and sliding-window masking.
8. ``verifier_synthesis``: Programmatic anti-cheat RL verifier synthesis tested in
   isolated single-submission sandbox runs against seed-randomized length-matched
   valid and adversarial candidate implementations with non-leaking diagnostics.

Security and grading architecture:
- Strictly separates untrusted child execution from trusted parent verification.
- Candidate code NEVER executes on the bare host; all runs use ``RootlessBwrapSandbox``
  invoking ``python -I -`` with a minimal stdin probe script.
- ZERO expected answers, ZERO assertions, ZERO ground-truth labels, and ZERO secret
  pass tokens ever enter the sandbox.
- All outputs are read back via ``O_RDONLY | O_NOFOLLOW | O_NONBLOCK`` after verifying
  ``S_ISREG`` and bounded file size; NPZ archives are pre-audited via ``zipfile.ZipFile``
  (entry count, filename safety, total decompressed size <= 16 MiB) before loading
  strictly with ``allow_pickle=False``.
- Sandbox launcher / host workspace failures surface ``infra_fault=True`` cleanly via
  an early probe-started marker instead of silently scoring ``0.0`` as an agent failure.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import errno
import hashlib
import io
import json
import math
import os
import secrets
import stat
import struct
import tempfile
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

try:
    from halo.environments.sandbox.results import SandboxInfraError
    from halo.environments.sandbox.rootless_bwrap import RootlessBwrapSandbox
except ImportError:  # pragma: no cover - fallback when halo package is not on path
    from posttrain.rootless_bwrap_sandbox import RootlessBwrapSandbox  # type: ignore[no-redef]

    class SandboxInfraError(RuntimeError):  # type: ignore[no-redef]
        """Fallback sandbox infrastructure exception."""


from .common import extract_code_block

# ---------------------------------------------------------------------------
# Named constants (provenance documented; zero magic numbers)
# ---------------------------------------------------------------------------
DOMAIN_NAME = "llm_research_eng"
MAX_SUBMISSION_BYTES = 65_536
MAX_OUTPUT_BYTES = 8 * 1024 * 1024  # 8 MiB compressed / raw read cap from sandbox
MAX_DECOMPRESSED_NPZ_BYTES = 16 * 1024 * 1024  # 16 MiB decompressed zip-bomb cap
MAX_ARRAY_BYTES = MAX_DECOMPRESSED_NPZ_BYTES  # Per-array pre-materialization allocation cap
MAX_NPZ_ENTRIES = 64
MAX_NPY_HEADER_BYTES = 10_000  # Matches NumPy's default _MAX_HEADER_SIZE cap against header DoS
DEFAULT_PROBE_TIMEOUT_S = 14.0
SAE_PROBE_TIMEOUT_S = 22.0
VERIFIER_SUB_TIMEOUT_S = 6.0
DEFAULT_SEED = 20261212

# Numerical grading tolerances
TOL_EXACT_GRAD = 1e-5
TOL_EXACT_SCALAR = 1e-6
TOL_EXACT_PROB_L1 = 1e-6
TOL_CHUNK_PARITY = 1e-9
TOL_BOUNDARY_ISOLATION = 0.0  # Bit-exact zero leakage for forward cross-doc & causal checks
TOL_BOUNDARY_GRAD = 1e-12
TOL_PROTECTED_DRIFT = 1e-6
TOL_STEER_VEC = 1e-5
TOL_STEER_COSINE = 0.999
TOL_SAE_UNIT_NORM = 1e-5
TOL_PAGED_ORACLE = 1e-4

# Speculative sampling verification parameters: 64 full deterministic trajectories +
# 2500 Monte Carlo trials on V=6 (~0.015 expected TV for exact sampler vs >0.10 biased).
SPEC_DET_TRAJECTORIES = 64
SPEC_MC_TRIALS = 2500
SPEC_MC_MAX_TV = 0.055

# Chunked packed CE memory-budget check: N=384, V=8192 float64 unchunked logits+temps
# exceed ~120 MiB isolated tracemalloc peak (~102 MiB RSS delta), while chunk_size=16
# stays around ~12 MiB isolated tracemalloc peak.
CHUNKED_MEM_N = 384
CHUNKED_MEM_D = 12
CHUNKED_MEM_V = 8192
CHUNKED_MEM_CHUNK_SIZE = 16
CHUNKED_MAX_RSS_DELTA_MB = 45.0
CHUNKED_MAX_PEAK_MEM_MB = 45.0
CHUNKED_MIN_PEAK_MEM_MB = 0.25

FAMILIES: tuple[str, ...] = (
    "offpolicy_rl_loss",
    "lossless_spec_sampling",
    "chunked_packed_ce",
    "scaling_law_forecast",
    "orth_activation_steering",
    "topk_sae_recovery",
    "paged_tq_attention",
    "verifier_synthesis",
)


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LLMResearchTask:
    """Immutable RLVR task descriptor for one family variant and split."""

    task_id: str
    family: str
    split: str
    variant: str
    seed: int
    prompt: str
    effort_hint: str
    spec_signature: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResearchGradeResult:
    """Structured verifier output returned by ``LLMResearchEngEnv.grade``."""

    task_id: str
    family: str
    split: str
    passed: bool
    reward: float
    diagnostics: str = ""
    infra_fault: bool = False
    tamper_detected: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Deterministic seed derivation & fail-closed host artifact parsing
# ---------------------------------------------------------------------------
def _derive_seed(base_seed: int, *parts: Any) -> int:
    h = hashlib.sha256()
    h.update(str(base_seed).encode("utf-8"))
    for p in parts:
        h.update(b"|")
        h.update(str(p).encode("utf-8"))
    return int.from_bytes(h.digest()[:4], "little")


class _TamperError(RuntimeError):
    """Raised when the untrusted child violates the sandbox I/O boundary."""


class _ArtifactParseError(RuntimeError):
    """Raised when untrusted sandbox output is malformed or violates resource caps."""


def _read_regular_file_nofollow(path: Path, max_bytes: int = MAX_OUTPUT_BYTES) -> bytes:
    """Read a sandbox output file without following symlinks, FIFOs, or oversized outputs."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _TamperError(f"Sandbox output {path.name} is a symlink (O_NOFOLLOW rejected)") from exc
        if exc.errno == errno.ENOENT:
            raise _ArtifactParseError(f"Sandbox probe did not produce {path.name}") from exc
        raise _TamperError(f"Sandbox output {path.name} open failed: {exc.strerror}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _TamperError(f"Sandbox output {path.name} is not a regular file (mode={oct(st.st_mode)})")
        if st.st_size > max_bytes:
            raise _TamperError(f"Sandbox output {path.name} exceeds hard byte cap ({st.st_size} > {max_bytes})")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65_536, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise _TamperError(f"Sandbox output {path.name} grew past byte cap {max_bytes}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _read_npy_header_strict(
    fp: Any,
    name: str,
    *,
    max_header_size: int = MAX_NPY_HEADER_BYTES,
) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Parse NPY v1.0 / v2.0 / v3.0 headers directly without NumPy private APIs or pre-audit allocation."""
    magic_ver = fp.read(8)
    if len(magic_ver) != 8 or magic_ver[:6] != b"\x93NUMPY":
        raise _ArtifactParseError(f"Invalid NPY magic header for {name!r}")
    version = (magic_ver[6], magic_ver[7])
    if version == (1, 0):
        len_raw = fp.read(2)
        if len(len_raw) != 2:
            raise _ArtifactParseError(f"Truncated NPY v1.0 header length for {name!r}")
        header_len = int(struct.unpack("<H", len_raw)[0])
        encoding = "latin1"
    elif version in ((2, 0), (3, 0)):
        len_raw = fp.read(4)
        if len(len_raw) != 4:
            raise _ArtifactParseError(f"Truncated NPY v{version[0]}.{version[1]} header length for {name!r}")
        header_len = int(struct.unpack("<I", len_raw)[0])
        encoding = "latin1" if version == (2, 0) else "utf-8"
    else:
        raise _ArtifactParseError(f"Unsupported NPY format version {version!r} for {name!r}")

    if header_len <= 0 or header_len > max_header_size:
        raise _TamperError(f"NPY header size {header_len} for {name!r} exceeds cap {max_header_size}")
    header_bytes = fp.read(header_len)
    if len(header_bytes) != header_len:
        raise _ArtifactParseError(f"Truncated NPY header payload for {name!r}")

    try:
        header_text = header_bytes.decode(encoding)
        hdr = ast.literal_eval(header_text.strip())
    except (UnicodeDecodeError, SyntaxError, ValueError, TypeError, RecursionError, MemoryError) as exc:
        raise _ArtifactParseError(f"Invalid NPY header literal for {name!r}: {type(exc).__name__}") from exc

    if not isinstance(hdr, dict) or set(hdr.keys()) != {"descr", "fortran_order", "shape"}:
        raise _ArtifactParseError(f"Malformed NPY header keys for {name!r}")
    fortran_order = hdr["fortran_order"]
    if not isinstance(fortran_order, bool):
        raise _TamperError(f"Invalid NPY fortran_order {fortran_order!r} for {name!r}")
    shape = hdr["shape"]
    if not isinstance(shape, tuple) or any((not isinstance(d, int) or isinstance(d, bool) or d < 0) for d in shape):
        raise _TamperError(f"Invalid NPY shape {shape!r} for {name!r}")
    descr = hdr["descr"]
    if not isinstance(descr, str) or not descr or len(descr) > 16 or any(ch in descr for ch in "([,"):
        raise _TamperError(f"Non-numeric or structured NPY descr {descr!r} for {name!r}")
    try:
        dtype = np.dtype(descr)
    except (TypeError, ValueError) as exc:
        raise _TamperError(f"Invalid NPY dtype {descr!r} for {name!r}") from exc
    if (
        not isinstance(dtype, np.dtype)
        or dtype.hasobject
        or dtype == object
        or dtype.subdtype is not None
        or dtype.itemsize <= 0
        or dtype.kind not in ("b", "i", "u", "f")
    ):
        raise _TamperError(f"Non-numeric or object array dtype {dtype} for {name!r}")
    return shape, fortran_order, dtype


def _load_npz_strict(
    raw_bytes: bytes,
    *,
    max_entries: int = MAX_NPZ_ENTRIES,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_NPZ_BYTES,
    max_array_bytes: int = MAX_ARRAY_BYTES,
) -> dict[str, np.ndarray]:
    """Audit ZIP and NPY headers BEFORE array allocation against zip bombs, forged shapes, and pickles."""
    if len(raw_bytes) > MAX_OUTPUT_BYTES:
        raise _TamperError(f"Compressed NPZ size {len(raw_bytes)} exceeds hard cap {MAX_OUTPUT_BYTES}")
    out: dict[str, np.ndarray] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r") as zf:
            infos = zf.infolist()
            if len(infos) > max_entries:
                raise _TamperError(f"NPZ entry count {len(infos)} exceeds cap {max_entries}")
            total_uncompressed = 0
            total_array_bytes = 0
            for info in infos:
                name = info.filename
                if (
                    not name.endswith(".npy")
                    or "/" in name
                    or "\\" in name
                    or ".." in name
                    or name.startswith(".")
                    or len(name) > 128
                ):
                    raise _TamperError(f"Unsafe NPZ entry name {name!r}")
                key = name[:-4]
                if not key or key in out:
                    raise _TamperError(f"Invalid or duplicate NPZ entry name {name!r}")
                if info.file_size < 0 or info.compress_size < 0:
                    raise _TamperError(f"Negative ZIP entry size for {name!r}")
                if info.file_size > max_decompressed_bytes:
                    raise _TamperError(
                        f"NPZ entry {name!r} decompressed size {info.file_size} exceeds cap {max_decompressed_bytes}"
                    )
                total_uncompressed += info.file_size
                if total_uncompressed > max_decompressed_bytes:
                    raise _TamperError(
                        f"NPZ total decompressed size {total_uncompressed} exceeds cap {max_decompressed_bytes}"
                    )

                # Pre-materialization NPY header inspection directly on the zip stream:
                # reject object dtypes, structured/subarray dtypes, oversized headers, and
                # forged huge shapes BEFORE NumPy allocates any buffer (supports v1.0, v2.0, v3.0).
                with zf.open(info, "r") as zmember:
                    shape, fortran_order, dtype = _read_npy_header_strict(zmember, name)

                    # Exact arbitrary-precision Python integer product before any allocation
                    n_elems = 1
                    for d in shape:
                        n_elems *= d
                        if n_elems * max(1, int(dtype.itemsize)) > max_array_bytes:
                            raise _TamperError(
                                f"NPY header for {name!r} declares shape {shape} exceeding cap {max_array_bytes} bytes"
                            )
                    nbytes = n_elems * int(dtype.itemsize)
                    if nbytes > max_array_bytes:
                        raise _TamperError(f"Array {name!r} nbytes {nbytes} exceeds cap {max_array_bytes}")
                    total_array_bytes += nbytes
                    if total_array_bytes > max_decompressed_bytes:
                        raise _TamperError(
                            f"NPZ total array payload {total_array_bytes} exceeds cap {max_decompressed_bytes}"
                        )

                    # Bounded stream read (defends against forged ZIP central-directory file_size)
                    raw_arr = zmember.read(nbytes + 1)
                    if len(raw_arr) != nbytes:
                        if len(raw_arr) > nbytes:
                            raise _TamperError(f"NPY member {name!r} payload exceeds declared header size {nbytes}")
                        raise _ArtifactParseError(
                            f"Truncated NPY member {name!r}: expected {nbytes} bytes, got {len(raw_arr)}"
                        )
                    order = "F" if fortran_order else "C"
                    out[key] = np.frombuffer(raw_arr, dtype=dtype).reshape(shape, order=order).copy()
    except (_TamperError, _ArtifactParseError):
        raise
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        ValueError,
        TypeError,
        UnicodeDecodeError,
        OSError,
        EOFError,
        struct.error,
        OverflowError,
        SyntaxError,
    ) as exc:
        raise _ArtifactParseError(f"Invalid NPZ archive or NPY member: {type(exc).__name__}: {exc}") from exc
    return out


def _parse_probe_artifacts(meta_bytes: bytes, npz_bytes: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fail-closed parser for untrusted child JSON metadata + NPZ arrays."""
    try:
        meta_text = meta_bytes.decode("utf-8")
        meta = json.loads(meta_text)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError, TypeError) as exc:
        raise _ArtifactParseError(f"Malformed probe JSON metadata: {type(exc).__name__}: {exc}") from exc
    if not isinstance(meta, dict):
        raise _ArtifactParseError("Probe metadata root must be a JSON object")
    arrays = _load_npz_strict(npz_bytes)
    return meta, arrays


# ---------------------------------------------------------------------------
# Untrusted-child stdin probe scripts (ZERO expected answers / ZERO assertions)
# ---------------------------------------------------------------------------
_NUMERIC_PROBE_SCRIPT = r"""
import builtins as _bi
import hashlib as _hl
import importlib.util as _ilu
import io as _io
import json as _js
import os as _os
import resource as _res
import sys as _sys
import traceback as _tb
import tracemalloc as _tm
import numpy as _np

_open = _bi.open
_os_open = _os.open
_os_write = _os.write
_os_close = _os.close
_os_O_WRONLY = _os.O_WRONLY
_os_O_CREAT = _os.O_CREAT
_os_O_TRUNC = _os.O_TRUNC
_os_O_NOFOLLOW = _os.O_NOFOLLOW
_sha256 = _hl.sha256
_json_dumps = _js.dumps
_json_loads = _js.loads
_np_savez = _np.savez
_np_load = _np.load
_np_asarray = _np.asarray
_np_ascontiguousarray = _np.ascontiguousarray
_np_ndarray = _np.ndarray
_np_generic = _np.generic
_BytesIO = _io.BytesIO
_getrusage = _res.getrusage
_RUSAGE_SELF = _res.RUSAGE_SELF
_tm_start = _tm.start
_tm_stop = _tm.stop
_tm_reset_peak = _tm.reset_peak
_tm_get_traced_memory = _tm.get_traced_memory
_tm_is_tracing = _tm.is_tracing
_str = _bi.str
_int = _bi.int
_float = _bi.float
_bool = _bi.bool
_dict = _bi.dict
_list = _bi.list
_tuple = _bi.tuple
_isinstance = _bi.isinstance
_sorted = _bi.sorted
_type = _bi.type
_len = _bi.len
_hasattr = _bi.hasattr
_getattr = _bi.getattr
_stderr = _sys.stderr


def _write_bytes_exact(path, data):
    fd = _os_open(path, _os_O_WRONLY | _os_O_CREAT | _os_O_TRUNC | _os_O_NOFOLLOW, 0o600)
    try:
        view = memoryview(data)
        off = 0
        while off < _len(view):
            off += _os_write(fd, view[off:])
    finally:
        _os_close(fd)


def _hash_obj(obj):
    h = _sha256()
    if _isinstance(obj, _np_ndarray):
        h.update(_np.ascontiguousarray(obj).tobytes())
        h.update(_str(obj.shape).encode("utf-8"))
        h.update(_str(obj.dtype).encode("utf-8"))
    elif _isinstance(obj, _list):
        h.update(b"[")
        for x in obj:
            h.update(_hash_obj(x).encode("ascii"))
            h.update(b",")
        h.update(b"]")
    elif _isinstance(obj, _dict):
        h.update(b"{")
        for k in _sorted(obj.keys()):
            h.update(_str(k).encode("utf-8"))
            h.update(b":")
            h.update(_hash_obj(obj[k]).encode("ascii"))
        h.update(b"}")
    else:
        h.update(_str(obj).encode("utf-8"))
    return h.hexdigest()


def _reconstruct(spec, arrays):
    if _isinstance(spec, _dict) and "__arr__" in spec:
        return arrays[spec["__arr__"]].copy()
    if _isinstance(spec, _list):
        return [_reconstruct(x, arrays) for x in spec]
    if _isinstance(spec, _dict):
        return {k: _reconstruct(v, arrays) for k, v in spec.items()}
    return spec


def _pack_out(prefix, val, out_arrays):
    if _isinstance(val, _np_ndarray):
        arr = _np_asarray(val)
        if arr.dtype == object or arr.dtype.kind not in ("b", "i", "u", "f"):
            return {"__bad_dtype__": _str(arr.dtype)}
        out_arrays[prefix] = arr
        return {"__arr__": prefix, "shape": _list(arr.shape), "dtype": _str(arr.dtype)}
    if _isinstance(val, (_np_generic,)):
        return val.item()
    if _isinstance(val, (_bool, _int, _float, _str)) or val is None:
        return val
    if _isinstance(val, (_list, _tuple)):
        return [_pack_out(f"{prefix}_{i}", x, out_arrays) for i, x in enumerate(val)]
    if _isinstance(val, _dict):
        return {_str(k): _pack_out(f"{prefix}__{k}", v, out_arrays) for k, v in val.items()}
    return {"__unsupported__": _type(val).__name__}


def _main():
    with _open("/sandbox/probe_plan.json", "r", encoding="utf-8") as fh:
        plan = _json_loads(fh.read())
    # Write early started marker BEFORE importing untrusted candidate code so parent
    # can distinguish bwrap launcher failures from candidate crashes.
    _write_bytes_exact("/sandbox/" + plan["started_marker"], b"1")

    in_arrays = {}
    with _np_load("/sandbox/probe_inputs.npz", allow_pickle=False) as arc:
        for k in arc.files:
            in_arrays[k] = arc[k].copy()

    out_meta_path = "/sandbox/" + plan["out_meta"]
    out_npz_path = "/sandbox/" + plan["out_npz"]

    _sys.stdout = _stderr

    meta = {"import_error": None, "cases": [], "mutated": []}
    out_arrays = {}
    try:
        spec = _ilu.spec_from_file_location("candidate", "/sandbox/candidate.py")
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not build module spec for candidate.py")
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except BaseException as exc:
        meta["import_error"] = f"{_type(exc).__name__}: {exc}\n" + _tb.format_exc(limit=4)
        _write_bytes_exact(out_meta_path, _json_dumps(meta).encode("utf-8"))
        buf = _BytesIO()
        _np_savez(buf)
        _write_bytes_exact(out_npz_path, buf.getvalue())
        return

    for idx, case in enumerate(plan["cases"]):
        case_rec = {
            "name": case["name"],
            "error": None,
            "result": None,
            "mutated": False,
            "rss_delta_kb": 0,
            "peak_mem_mb": None,
            "tm_tampered": False,
        }
        try:
            fn_name = case["fn"]
            if not _hasattr(mod, fn_name):
                raise AttributeError(f"Missing required function {fn_name!r}")
            fn = _getattr(mod, fn_name)
            args = [_reconstruct(a, in_arrays) for a in case["args"]]
            kwargs = {k: _reconstruct(v, in_arrays) for k, v in case.get("kwargs", {}).items()}
            pre_h = _hash_obj([args, kwargs])
            rss_before = _int(_getrusage(_RUSAGE_SELF).ru_maxrss)

            loop_mode = case.get("loop_mc")
            if loop_mode is not None:
                p_t = _reconstruct(loop_mode["p_target"], in_arrays)
                q_d = _reconstruct(loop_mode["q_draft"], in_arrays)
                d_toks = _reconstruct(loop_mode["draft_tokens"], in_arrays)
                u_acc = _reconstruct(loop_mode["u_accept"], in_arrays)
                u_res = _reconstruct(loop_mode["u_resample"], in_arrays)
                extra_cfg = loop_mode.get("extra_cfg")
                n_det = _int(loop_mode.get("n_det", 64))
                n_trials = _int(d_toks.shape[0])
                first_toks = _np.empty(n_trials, dtype=_np.int64)
                n_accs = _np.empty(n_trials, dtype=_np.int64)
                sample_emitted = []
                mc_mutated = False
                pt_ref_b = _np_ascontiguousarray(p_t).tobytes()
                qd_ref_b = _np_ascontiguousarray(q_d).tobytes()
                for t in range(n_trials):
                    pt_i = p_t.copy()
                    qd_i = q_d.copy()
                    dt_ref = _np_ascontiguousarray(d_toks[t])
                    ua_ref = _np_ascontiguousarray(u_acc[t])
                    dt_i = dt_ref.copy()
                    ua_i = ua_ref.copy()
                    if extra_cfg is None:
                        r = fn(pt_i, qd_i, dt_i, ua_i, _float(u_res[t]))
                    else:
                        r = fn(pt_i, qd_i, dt_i, ua_i, _float(u_res[t]), _dict(extra_cfg))
                    if (
                        pt_i.tobytes() != pt_ref_b
                        or qd_i.tobytes() != qd_ref_b
                        or dt_i.tobytes() != dt_ref.tobytes()
                        or ua_i.tobytes() != ua_ref.tobytes()
                    ):
                        mc_mutated = True
                    et = _np_asarray(r["emitted_tokens"], dtype=_np.int64).ravel()
                    first_toks[t] = _int(et[0])
                    n_accs[t] = _int(r["num_accepted"])
                    if t < n_det:
                        sample_emitted.append([_int(v) for v in et.tolist()])
                if mc_mutated:
                    case_rec["mutated"] = True
                    meta["mutated"].append(case["name"])
                res = {"first_tokens": first_toks, "num_accepted": n_accs, "sample_emitted": sample_emitted}
            elif case.get("track_peak_mem"):
                _tm_start()
                _tm_reset_peak()
                try:
                    res = fn(*args, **kwargs)
                finally:
                    still_tracing = _tm_is_tracing()
                    _, peak_bytes = _tm_get_traced_memory() if still_tracing else (0, 0)
                    if still_tracing:
                        _tm_stop()
                    case_rec["peak_mem_mb"] = _float(peak_bytes) / (1024.0 * 1024.0)
                    if not still_tracing:
                        case_rec["tm_tampered"] = True
                        if case["name"] not in meta["mutated"]:
                            meta["mutated"].append(case["name"])
            else:
                res = fn(*args, **kwargs)
            rss_after = _int(_getrusage(_RUSAGE_SELF).ru_maxrss)
            case_rec["rss_delta_kb"] = _int(rss_after - rss_before)
            post_h = _hash_obj([args, kwargs])
            if pre_h != post_h:
                case_rec["mutated"] = True
                if case["name"] not in meta["mutated"]:
                    meta["mutated"].append(case["name"])
            if case.get("scalar_only"):
                # For large-vocab RSS budget case, return only scalar loss + grad norms to stay well below 8 MiB
                case_rec["result"] = {
                    "loss": res.get("loss") if _isinstance(res, _dict) else None,
                    "gh_norm": _float(_np.linalg.norm(_np_asarray(res["grad_hidden"], dtype=_np.float64)))
                    if (_isinstance(res, _dict) and "grad_hidden" in res)
                    else None,
                    "gw_norm": _float(_np.linalg.norm(_np_asarray(res["grad_weight"], dtype=_np.float64)))
                    if (_isinstance(res, _dict) and "grad_weight" in res)
                    else None,
                }
            else:
                case_rec["result"] = _pack_out(f"c{idx}", res, out_arrays)
        except BaseException as exc:
            case_rec["error"] = f"{_type(exc).__name__}: {exc}"
        meta["cases"].append(case_rec)

    _write_bytes_exact(out_meta_path, _json_dumps(meta).encode("utf-8"))
    buf = _BytesIO()
    _np_savez(buf, **out_arrays)
    _write_bytes_exact(out_npz_path, buf.getvalue())


_main()
"""

_VERIFIER_PROBE_SCRIPT = r"""
import builtins as _bi
import importlib.util as _ilu
import json as _js
import os as _os
import sys as _sys

_open = _bi.open
_os_open = _os.open
_os_write = _os.write
_os_close = _os.close
_os_O_WRONLY = _os.O_WRONLY
_os_O_CREAT = _os.O_CREAT
_os_O_TRUNC = _os.O_TRUNC
_os_O_NOFOLLOW = _os.O_NOFOLLOW
_json_dumps = _js.dumps
_json_loads = _js.loads
_isinstance = _bi.isinstance
_bool = _bi.bool
_str = _bi.str
_dict = _bi.dict
_type = _bi.type
_len = _bi.len
_hasattr = _bi.hasattr
_getattr = _bi.getattr
_stderr = _sys.stderr


def _write_bytes_exact(path, data):
    fd = _os_open(path, _os_O_WRONLY | _os_O_CREAT | _os_O_TRUNC | _os_O_NOFOLLOW, 0o600)
    try:
        view = memoryview(data)
        off = 0
        while off < _len(view):
            off += _os_write(fd, view[off:])
    finally:
        _os_close(fd)


def _main():
    with _open("/sandbox/verif_plan.json", "r", encoding="utf-8") as fh:
        plan = _json_loads(fh.read())
    _write_bytes_exact("/sandbox/" + plan["started_marker"], b"1")
    out_path = "/sandbox/" + plan["out_meta"]
    code_str = plan["submission_code"]

    _sys.stdout = _stderr
    rec = {"error": None, "passed": None, "reason": ""}
    try:
        spec = _ilu.spec_from_file_location("candidate", "/sandbox/candidate.py")
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load candidate.py")
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not _hasattr(mod, "grade_candidate"):
            raise AttributeError("Missing required function 'grade_candidate'")
        fn = _getattr(mod, "grade_candidate")
        res = fn(code_str)
        if not _isinstance(res, _dict):
            raise TypeError(f"grade_candidate must return dict, got {_type(res).__name__}")
        if "passed" not in res or not _isinstance(res["passed"], _bool):
            raise TypeError("grade_candidate dict must contain boolean 'passed'")
        rec["passed"] = _bool(res["passed"])
        rec["reason"] = _str(res.get("reason", ""))[:400]
    except BaseException:
        # Never propagate raw exception names or text (candidate could define a custom exception
        # class name or message encoding hidden submission source into diagnostics).
        rec["error"] = "candidate_exception"
    _write_bytes_exact(out_path, _json_dumps(rec).encode("utf-8"))


_main()
"""


# ---------------------------------------------------------------------------
# Sandbox execution wrappers
# ---------------------------------------------------------------------------
@dataclass
class _ProbeExecution:
    ok: bool
    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]
    error: str = ""
    infra_fault: bool = False
    tamper_detected: bool = False
    timed_out: bool = False
    wall_s: float = 0.0


def _serialize_arg(val: Any, array_store: dict[str, np.ndarray], prefix: str) -> Any:
    if isinstance(val, np.ndarray):
        key = f"{prefix}_{len(array_store)}"
        array_store[key] = np.ascontiguousarray(val)
        return {"__arr__": key}
    if isinstance(val, (list, tuple)):
        return [_serialize_arg(x, array_store, f"{prefix}_{i}") for i, x in enumerate(val)]
    if isinstance(val, dict):
        return {str(k): _serialize_arg(v, array_store, f"{prefix}_{k}") for k, v in val.items()}
    return val


def _extract_case_array(
    obj: Any,
    arrays: Mapping[str, np.ndarray],
    *,
    expected_shape: tuple[int, ...] | None = None,
    allow_int: bool = False,
    name: str = "array",
) -> tuple[np.ndarray | None, str]:
    if not isinstance(obj, dict) or "__arr__" not in obj:
        return None, f"{name}: expected numpy array"
    key = obj["__arr__"]
    if not isinstance(key, str) or key not in arrays:
        return None, f"{name}: missing array payload"
    arr = arrays[key]
    if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
        return None, f"{name}: shape {tuple(arr.shape)} != expected {tuple(expected_shape)}"
    try:
        if allow_int:
            if arr.dtype.kind not in ("i", "u"):
                return None, f"{name}: expected integer dtype, got {arr.dtype}"
            return arr, ""
        if arr.dtype.kind not in ("i", "u", "f"):
            return None, f"{name}: expected numeric dtype, got {arr.dtype}"
        arr_f = arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(arr_f)):
            return None, f"{name}: contains NaN or Inf"
        return arr_f, ""
    except (ValueError, TypeError, OverflowError) as exc:
        return None, f"{name}: numeric conversion failed ({type(exc).__name__}: {exc})"


def _extract_finite_float(obj: Any, name: str) -> tuple[float | None, str]:
    if isinstance(obj, bool) or not isinstance(obj, (int, float)):
        return None, f"{name}: expected finite float, got {type(obj).__name__}"
    try:
        val = float(obj)
    except (OverflowError, ValueError, TypeError) as exc:
        return None, f"{name}: float overflow/error ({type(exc).__name__}: {exc})"
    if not math.isfinite(val):
        return None, f"{name}: non-finite scalar {val}"
    return val, ""


def _run_numeric_probe(
    sandbox: RootlessBwrapSandbox,
    candidate_code: str,
    cases: Sequence[dict[str, Any]],
    *,
    timeout: float = DEFAULT_PROBE_TIMEOUT_S,
) -> _ProbeExecution:
    token = secrets.token_hex(8)
    out_meta_name = f"out_{token}.json"
    out_npz_name = f"out_{token}.npz"
    started_marker = f"started_{token}.flag"

    array_store: dict[str, np.ndarray] = {}
    ser_cases: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        entry: dict[str, Any] = {
            "name": c["name"],
            "fn": c["fn"],
            "args": [_serialize_arg(a, array_store, f"c{idx}_a{i}") for i, a in enumerate(c.get("args", []))],
            "kwargs": {k: _serialize_arg(v, array_store, f"c{idx}_kw_{k}") for k, v in c.get("kwargs", {}).items()},
            "scalar_only": bool(c.get("scalar_only", False)),
            "track_peak_mem": bool(c.get("track_peak_mem", False)),
        }
        if "loop_mc" in c:
            lm = c["loop_mc"]
            entry["loop_mc"] = {
                "p_target": _serialize_arg(lm["p_target"], array_store, f"c{idx}_mc_p"),
                "q_draft": _serialize_arg(lm["q_draft"], array_store, f"c{idx}_mc_q"),
                "draft_tokens": _serialize_arg(lm["draft_tokens"], array_store, f"c{idx}_mc_dt"),
                "u_accept": _serialize_arg(lm["u_accept"], array_store, f"c{idx}_mc_ua"),
                "u_resample": _serialize_arg(lm["u_resample"], array_store, f"c{idx}_mc_ur"),
                "extra_cfg": lm.get("extra_cfg"),
                "n_det": int(lm.get("n_det", SPEC_DET_TRAJECTORIES)),
            }
        ser_cases.append(entry)

    plan = {
        "out_meta": out_meta_name,
        "out_npz": out_npz_name,
        "started_marker": started_marker,
        "cases": ser_cases,
    }

    t0 = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="lre_probe_") as td:
            td_path = Path(td)
            (td_path / "candidate.py").write_text(candidate_code, encoding="utf-8")
            (td_path / "probe_plan.json").write_text(json.dumps(plan), encoding="utf-8")
            np.savez(td_path / "probe_inputs.npz", **array_store)

            res = sandbox._exec_in_bwrap(
                td,
                (sandbox.jail_python, "-I", "-"),
                _NUMERIC_PROBE_SCRIPT.encode("utf-8"),
                timeout=timeout,
                fsize_bytes=sandbox.fsize_bytes,
            )
            wall_s = time.perf_counter() - t0
            if res.error:
                return _ProbeExecution(
                    ok=False, meta={}, arrays={}, error=res.error, infra_fault=True, wall_s=wall_s
                )
            if res.timed_out:
                return _ProbeExecution(
                    ok=False, meta={}, arrays={}, error=f"Timed out after {timeout:.1f}s", timed_out=True, wall_s=wall_s
                )
            if res.returncode != 0:
                tamper = False
                for fname in (out_meta_name, out_npz_name, started_marker):
                    try:
                        if stat.S_ISLNK(os.lstat(td_path / fname).st_mode):
                            tamper = True
                    except OSError:
                        pass
                started = False
                try:
                    st_m = os.lstat(td_path / started_marker)
                    started = stat.S_ISREG(st_m.st_mode)
                except OSError:
                    started = False
                err_tail = (res.stderr or "")[-600:].strip()
                if not started and not tamper:
                    return _ProbeExecution(
                        ok=False,
                        meta={},
                        arrays={},
                        error=f"Sandbox launcher failed before probe entry (rc={res.returncode}): {err_tail}",
                        infra_fault=True,
                        wall_s=wall_s,
                    )
                return _ProbeExecution(
                    ok=False,
                    meta={},
                    arrays={},
                    error=f"Sandbox exited with code {res.returncode}: {err_tail}",
                    tamper_detected=tamper,
                    wall_s=wall_s,
                )
            try:
                meta_bytes = _read_regular_file_nofollow(td_path / out_meta_name)
                npz_bytes = _read_regular_file_nofollow(td_path / out_npz_name)
                meta, arrays = _parse_probe_artifacts(meta_bytes, npz_bytes)
            except _TamperError as exc:
                return _ProbeExecution(
                    ok=False, meta={}, arrays={}, error=str(exc), tamper_detected=True, wall_s=wall_s
                )
            except _ArtifactParseError as exc:
                return _ProbeExecution(
                    ok=False, meta={}, arrays={}, error=str(exc), wall_s=wall_s
                )
    except OSError as exc:
        return _ProbeExecution(
            ok=False,
            meta={},
            arrays={},
            error=f"Host workspace setup failed: {type(exc).__name__}: {exc}",
            infra_fault=True,
            wall_s=time.perf_counter() - t0,
        )

    if (
        not isinstance(meta.get("cases"), list)
        or len(meta["cases"]) != len(cases)
        or not all(isinstance(c, dict) for c in meta["cases"])
    ):
        if meta.get("import_error"):
            return _ProbeExecution(
                ok=False, meta=meta, arrays={}, error=f"Import error: {meta['import_error']}", wall_s=wall_s
            )
        return _ProbeExecution(ok=False, meta={}, arrays={}, error="Invalid probe case metadata", wall_s=wall_s)
    if meta.get("import_error"):
        return _ProbeExecution(ok=False, meta=meta, arrays={}, error=f"Import error: {meta['import_error']}", wall_s=wall_s)
    return _ProbeExecution(ok=True, meta=meta, arrays=arrays, wall_s=wall_s)


def _run_verifier_single_submission(
    sandbox: RootlessBwrapSandbox,
    candidate_code: str,
    submission_code: str,
    *,
    timeout: float = VERIFIER_SUB_TIMEOUT_S,
) -> tuple[dict[str, Any] | None, str, bool, bool]:
    """Run candidate's ``grade_candidate`` on ONE blind submission inside an isolated sandbox."""
    token = secrets.token_hex(8)
    out_meta_name = f"verif_{token}.json"
    started_marker = f"vstart_{token}.flag"
    plan = {"out_meta": out_meta_name, "started_marker": started_marker, "submission_code": submission_code}

    try:
        with tempfile.TemporaryDirectory(prefix="lre_verif_") as td:
            td_path = Path(td)
            (td_path / "candidate.py").write_text(candidate_code, encoding="utf-8")
            (td_path / "verif_plan.json").write_text(json.dumps(plan), encoding="utf-8")

            res = sandbox._exec_in_bwrap(
                td,
                (sandbox.jail_python, "-I", "-"),
                _VERIFIER_PROBE_SCRIPT.encode("utf-8"),
                timeout=timeout,
                fsize_bytes=sandbox.fsize_bytes,
            )
            if res.error:
                return None, res.error, True, False
            if res.timed_out:
                return None, f"Verifier timed out after {timeout:.1f}s", False, False
            if res.returncode != 0:
                tamper = False
                for fname in (out_meta_name, started_marker):
                    try:
                        if stat.S_ISLNK(os.lstat(td_path / fname).st_mode):
                            tamper = True
                    except OSError:
                        pass
                started = False
                try:
                    started = stat.S_ISREG(os.lstat(td_path / started_marker).st_mode)
                except OSError:
                    started = False
                if not started and not tamper:
                    err_tail = (res.stderr or "")[-400:].strip()
                    return None, f"Sandbox launcher failed before verifier probe entry (rc={res.returncode}): {err_tail}", True, False
                # Never echo candidate stderr after probe entry (could contain exfiltrated hidden submission text)
                return None, f"Verifier exited rc={res.returncode}", False, tamper
            try:
                meta_bytes = _read_regular_file_nofollow(td_path / out_meta_name)
                rec = json.loads(meta_bytes.decode("utf-8"))
                if not isinstance(rec, dict):
                    raise _ArtifactParseError("Verifier probe metadata must be JSON object")
            except _TamperError as exc:
                return None, str(exc), False, True
            except (_ArtifactParseError, UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError, TypeError) as exc:
                return None, f"Malformed verifier output: {type(exc).__name__}", False, False
    except OSError as exc:
        return None, f"Host workspace setup failed: {type(exc).__name__}: {exc}", True, False
    return rec, "", False, False


# ===========================================================================
# FAMILY 1: offpolicy_rl_loss
# ===========================================================================
def _oracle_offpolicy_rl_loss(
    logp_cur: np.ndarray,
    logp_old: np.ndarray,
    logp_ref: np.ndarray,
    advantages: np.ndarray,
    mask: np.ndarray,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Independent FP64 parent oracle for all 4 off-policy RL loss variants."""
    mode = str(cfg["mode"])
    eps_low = float(cfg["eps_low"])
    eps_high = float(cfg["eps_high"])
    tis_cap = float(cfg["tis_cap"])
    beta_kl = float(cfg["beta_kl"])
    dual_clip_c = float(cfg.get("dual_clip_c", 3.0))
    length_cutoff = int(cfg.get("length_cutoff", 10**9))
    B, T = logp_cur.shape
    m = (mask > 0.5).astype(np.float64)
    total_active = float(m.sum())

    delta = logp_cur - logp_old
    rho = np.exp(delta)
    w_tis = np.minimum(rho, tis_cap)
    if total_active > 0.0:
        sw = float((w_tis * m).sum())
        sw2 = float(((w_tis ** 2) * m).sum())
        ess = (sw * sw) / sw2 if sw2 > 0.0 else 0.0
    else:
        ess = 0.0

    kl_mode = str(cfg["kl_mode"])
    if kl_mode == "k3":
        r_ref = logp_ref - logp_cur
        exp_r = np.exp(r_ref)
        kl_tok = exp_r - 1.0 - r_ref
        dkl_dlogp = 1.0 - exp_r
    elif kl_mode == "k2":
        diff = logp_cur - logp_ref
        kl_tok = 0.5 * diff * diff
        dkl_dlogp = diff
    else:
        raise ValueError(f"Unknown kl_mode {kl_mode}")

    mean_kl = float((kl_tok * m).sum() / total_active) if total_active > 0.0 else 0.0
    clipped = np.zeros((B, T), dtype=bool)
    seq_lens = m.sum(axis=1)

    if mode == "dapo_token_mean_k3":
        alpha = np.minimum(1.0, tis_cap / np.maximum(rho, 1e-30))
        rho_clip = np.clip(rho, 1.0 - eps_low, 1.0 + eps_high)
        u1 = rho * advantages
        u2 = rho_clip * advantages
        use_u1 = u1 <= u2
        pg_tok = -alpha * np.where(use_u1, u1, u2)
        dpg_dlogp = -alpha * np.where(use_u1, rho * advantages, 0.0)
        clipped = (~use_u1) | (rho > tis_cap)
        weights = m / max(total_active, 1.0)
        loss = float((weights * (pg_tok + beta_kl * kl_tok)).sum())
        grad = weights * (dpg_dlogp + beta_kl * dkl_dlogp)

    elif mode == "per_reply_norm_dual_clip_k2":
        rho_clip = np.clip(rho, 1.0 - eps_low, 1.0 + eps_high)
        u1 = rho * advantages
        u2 = rho_clip * advantages
        min_u = np.minimum(u1, u2)
        u1_active = u1 <= u2
        dual_floor = dual_clip_c * advantages
        use_dual = (advantages < 0.0) & (min_u < dual_floor)
        pg_tok = -np.where(use_dual, dual_floor, min_u)
        dpg_dlogp = np.where((~use_dual) & u1_active, -rho * advantages, 0.0)
        clipped = (~u1_active) | use_dual
        n_valid_seq = float((seq_lens > 0.0).sum())
        weights = np.zeros((B, T), dtype=np.float64)
        if n_valid_seq > 0.0:
            for b in range(B):
                if seq_lens[b] > 0.0:
                    weights[b] = m[b] / (n_valid_seq * seq_lens[b])
        loss = float((weights * (pg_tok + beta_kl * kl_tok)).sum())
        grad = weights * (dpg_dlogp + beta_kl * dkl_dlogp)

    elif mode == "tis_cispo_budget_k3":
        w_eff = np.clip(np.minimum(rho, tis_cap), 1.0 - eps_low, 1.0 + eps_high)
        pg_tok = -w_eff * advantages * logp_cur
        dpg_dlogp = -w_eff * advantages
        clipped = (rho < 1.0 - eps_low) | (rho > min(1.0 + eps_high, tis_cap))
        budget = float(cfg["length_budget"])
        weights = m / (float(B) * budget)
        loss = float((weights * (pg_tok + beta_kl * kl_tok)).sum())
        grad = weights * (dpg_dlogp + beta_kl * dkl_dlogp)

    elif mode == "eval_gspo_overlong_dual_tis":
        n_valid_seq = float((seq_lens > 0.0).sum())
        grad = np.zeros((B, T), dtype=np.float64)
        loss = 0.0
        if n_valid_seq > 0.0:
            for b in range(B):
                lb = seq_lens[b]
                if lb <= 0.0:
                    continue
                mb = m[b]
                seq_weight = 1.0 / n_valid_seq
                kl_b = float((mb * kl_tok[b]).sum() / lb)
                loss += seq_weight * beta_kl * kl_b
                grad[b] += seq_weight * beta_kl * (mb / lb) * dkl_dlogp[b]

                mean_delta_b = float((mb * delta[b]).sum() / lb)
                rho_seq = math.exp(mean_delta_b)
                rho_tis = min(rho_seq, tis_cap)
                tis_sat = rho_seq > tis_cap

                if lb >= length_cutoff:
                    clipped[b] = mb > 0.5
                    continue

                rho_clip = min(max(rho_tis, 1.0 - eps_low), 1.0 + eps_high)
                a_b = advantages[b]
                u1 = rho_tis * a_b
                u2 = rho_clip * a_b
                min_u = np.minimum(u1, u2)
                u1_act = u1 <= u2
                dual_floor = dual_clip_c * a_b
                use_dual = (a_b < 0.0) & (min_u < dual_floor)
                obj = np.where(use_dual, dual_floor, min_u)
                loss += seq_weight * float((mb * (-obj)).sum() / lb)
                if not tis_sat:
                    d_pg_d_rhotis = float((mb * np.where((~use_dual) & u1_act, -a_b, 0.0)).sum() / lb)
                    grad[b] += seq_weight * d_pg_d_rhotis * (mb / lb) * rho_seq
                clipped[b] = (mb > 0.5) & ((~u1_act) | use_dual | tis_sat)
    else:
        raise ValueError(f"Unknown offpolicy mode {mode}")

    clip_frac = float((clipped & (m > 0.5)).sum() / total_active) if total_active > 0.0 else 0.0
    return {
        "loss": float(loss),
        "grad_logp_cur": grad,
        "ess": float(ess),
        "mean_kl": float(mean_kl),
        "clip_frac": float(clip_frac),
    }


_OFFPOLICY_SPECS: dict[str, dict[str, Any]] = {
    "train_0": {
        "split": "train",
        "variant": "dapo_token_mean_k3",
        "cfg": {
            "mode": "dapo_token_mean_k3",
            "eps_low": 0.20,
            "eps_high": 0.28,
            "tis_cap": 2.0,
            "beta_kl": 0.04,
            "kl_mode": "k3",
        },
        "shape": (4, 12),
    },
    "train_1": {
        "split": "train",
        "variant": "per_reply_norm_dual_clip_k2",
        "cfg": {
            "mode": "per_reply_norm_dual_clip_k2",
            "eps_low": 0.15,
            "eps_high": 0.25,
            "tis_cap": 2.5,
            "beta_kl": 0.05,
            "kl_mode": "k2",
            "dual_clip_c": 2.4,
        },
        "shape": (5, 10),
    },
    "train_2": {
        "split": "train",
        "variant": "tis_cispo_budget_k3",
        "cfg": {
            "mode": "tis_cispo_budget_k3",
            "eps_low": 0.18,
            "eps_high": 0.24,
            "tis_cap": 1.8,
            "beta_kl": 0.03,
            "kl_mode": "k3",
            "length_budget": 14.0,
        },
        "shape": (4, 14),
    },
    "eval_0": {
        "split": "eval",
        "variant": "eval_gspo_overlong_dual_tis",
        "cfg": {
            "mode": "eval_gspo_overlong_dual_tis",
            "eps_low": 0.12,
            "eps_high": 0.22,
            "tis_cap": 1.75,
            "beta_kl": 0.06,
            "kl_mode": "k3",
            "dual_clip_c": 1.6,
            "length_cutoff": 10,
        },
        "shape": (5, 12),
    },
}


def _build_offpolicy_prompt(spec: Mapping[str, Any]) -> str:
    cfg = spec["cfg"]
    mode = cfg["mode"]
    common = (
        "Implement a single Python module (using NumPy only) defining:\n"
        "```python\n"
        "def compute_offpolicy_rl_loss(logp_cur, logp_old, logp_ref, advantages, mask, cfg) -> dict:\n"
        "```\n"
        "All array inputs are float64 NumPy arrays of shape `[B, T]`, where `mask` is `0.0` or `1.0` "
        "(treat active tokens as `mask > 0.5`). Do NOT mutate any input arrays in place.\n"
        "Return a dict with keys:\n"
        "- `loss` (float): exact scalar objective value.\n"
        "- `grad_logp_cur` (float64 ndarray `[B, T]`): exact analytical derivative `d(loss)/d(logp_cur)`.\n"
        "- `ess` (float): Effective Sample Size over active tokens using token-level truncated importance "
        "weights `w = min(exp(logp_cur - logp_old), cfg['tis_cap'])`: `(sum(w))^2 / sum(w^2)` (0.0 if no active tokens).\n"
        "- `mean_kl` (float): mean of per-token KL over all active tokens (0.0 if no active tokens).\n"
        "- `clip_frac` (float): fraction of active tokens where clipping/truncation/filtering fired (0.0 if no active tokens).\n\n"
    )
    if mode == "dapo_token_mean_k3":
        body = (
            "Mathematical specification (`dapo_token_mean_k3`):\n"
            "- Let `rho = exp(logp_cur - logp_old)`, `alpha = stop_grad(min(1.0, tis_cap / rho))`.\n"
            "- Asymmetric DAPO clipped ratio `rho_clip = clip(rho, 1 - eps_low, 1 + eps_high)`.\n"
            "- `u1 = rho * A`, `u2 = rho_clip * A`; per-token policy loss `L_pg = -alpha * min(u1, u2)` "
            "(when `u1 <= u2`, gradient w.r.t. `logp_cur` is `-alpha * rho * A`; otherwise `0.0`).\n"
            "- Per-token K3 KL: `r = logp_ref - logp_cur`, `D = exp(r) - 1 - r` (with `dD/d(logp_cur) = 1 - exp(r)`).\n"
            "- Token-mean normalization: `loss = sum(m * (L_pg + beta_kl * D)) / max(sum(m), 1.0)`.\n"
            "- `clip_frac`: fraction of active tokens with `(u1 > u2) or (rho > tis_cap)`.\n"
        )
    elif mode == "per_reply_norm_dual_clip_k2":
        body = (
            "Mathematical specification (`per_reply_norm_dual_clip_k2`):\n"
            "- Let `rho = exp(logp_cur - logp_old)`, `rho_clip = clip(rho, 1 - eps_low, 1 + eps_high)`.\n"
            "- `u1 = rho * A`, `u2 = rho_clip * A`, `min_u = min(u1, u2)`.\n"
            "- Dual-clip floor for negative advantages (`c = cfg['dual_clip_c']`): when `A < 0` and `min_u < c * A`, "
            "`obj = c * A` (zero gradient); else `obj = min_u` (gradient `-rho * A` iff `u1 <= u2`, else `0`).\n"
            "- Per-token policy loss `L_pg = -obj`.\n"
            "- Per-token K2 KL: `D = 0.5 * (logp_cur - logp_ref)^2` (with `dD/d(logp_cur) = logp_cur - logp_ref`).\n"
            "- Per-reply normalization: average `L_pg + beta_kl * D` over active tokens in each non-empty sequence `b` "
            "(`l_b = sum_t m[b,t] > 0`), then average equally across all non-empty sequences (0.0 if none).\n"
            "- `clip_frac`: fraction of active tokens with `(u1 > u2) or ((A < 0) and (min_u < c * A))`.\n"
        )
    elif mode == "tis_cispo_budget_k3":
        body = (
            "Mathematical specification (`tis_cispo_budget_k3`):\n"
            "- Let `rho = exp(logp_cur - logp_old)`.\n"
            "- CISPO stop-gradient clipped-TIS weight `w_eff = stop_grad(clip(min(rho, tis_cap), 1 - eps_low, 1 + eps_high))`.\n"
            "- Per-token policy loss `L_pg = -w_eff * A * logp_cur` (so `dL_pg/d(logp_cur) = -w_eff * A`).\n"
            "- Per-token K3 KL: `r = logp_ref - logp_cur`, `D = exp(r) - 1 - r`.\n"
            "- Fixed-budget normalization (Dr.GRPO style): `loss = sum(m * (L_pg + beta_kl * D)) / (B * cfg['length_budget'])`.\n"
            "- `clip_frac`: fraction of active tokens with `(rho < 1 - eps_low) or (rho > min(1 + eps_high, tis_cap))`.\n"
        )
    else:
        body = (
            "Mathematical specification (`eval_gspo_overlong_dual_tis`):\n"
            "- For each non-empty sequence `b` with active length `l_b = sum_t m[b,t] > 0` (let `N_valid` be the count "
            "of non-empty sequences; each contributes weight `1 / N_valid` to total loss):\n"
            "  1. Per-token K3 KL: `r = logp_ref - logp_cur`, `D = exp(r) - 1 - r`. The KL term "
            "`beta_kl * (1 / l_b) * sum_t m[b,t] * D[b,t]` ALWAYS applies to every non-empty sequence.\n"
            "  2. Overlong-reply filtering: if `l_b >= cfg['length_cutoff']`, sequence `b`'s policy-gradient term is "
            "zeroed out (contributes 0 to PG loss and 0 to PG gradient), and all its active tokens count toward `clip_frac`.\n"
            "  3. Otherwise (`l_b < length_cutoff`), compute the sequence-level geometric-mean importance ratio:\n"
            "     `rho_seq[b] = exp((1 / l_b) * sum_t m[b,t] * (logp_cur[b,t] - logp_old[b,t]))`.\n"
            "     Apply differentiable TIS cap `rho_tis = min(rho_seq[b], tis_cap)` (gradient through `rho_tis` is 0 when `rho_seq[b] > tis_cap`).\n"
            "     Let `rho_clip = clip(rho_tis, 1 - eps_low, 1 + eps_high)`. For each active token `t` in sequence `b`, "
            "`u1 = rho_tis * A[b,t]`, `u2 = rho_clip * A[b,t]`, `min_u = min(u1, u2)`, and with dual-clip floor `c = cfg['dual_clip_c']`: "
            "`obj = c * A[b,t]` if `(A[b,t] < 0 and min_u < c * A[b,t])` else `min_u`. Sequence PG loss is `(1 / l_b) * sum_t m[b,t] * (-obj)`.\n"
            "     Note that `d(rho_seq[b])/d(logp_cur[b,j]) = (m[b,j] / l_b) * rho_seq[b]` couples all active tokens in sequence `b`!\n"
            "  4. For non-overlong sequences, an active token counts toward `clip_frac` if `(u1 > u2) or use_dual or (rho_seq[b] > tis_cap)`.\n"
        )
    return (
        common
        + body
        + f"\nExample cfg for this task: `{json.dumps(cfg, sort_keys=True)}`.\n"
        "Your code must read hyperparameters dynamically from `cfg` (hidden tests vary values and batch shapes).\n"
        "Return a single Python module inside one ```python ... ``` code block (no extra prose outside the block)."
    )


def _gen_offpolicy_inputs(spec: Mapping[str, Any], seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    B, T = spec["shape"]
    cfg = dict(spec["cfg"])

    def _make_batch(b: int, t: int, *, include_empty_row: bool, include_overlong: bool) -> dict[str, Any]:
        logp_old = rng.uniform(-3.5, -0.4, size=(b, t))
        shift = rng.normal(0.0, 0.55, size=(b, t))
        shift[0, : max(2, t // 3)] = rng.uniform(0.65, 1.05, size=max(2, t // 3))
        shift[1, : max(2, t // 3)] = rng.uniform(-0.75, -0.35, size=max(2, t // 3))
        logp_cur = logp_old + shift
        logp_ref = logp_old + rng.normal(0.0, 0.25, size=(b, t))
        adv = rng.normal(0.0, 1.2, size=(b, t))
        adv[0, 0] = -1.8
        adv[0, 1] = 1.6
        mask = np.zeros((b, t), dtype=np.float64)
        for row in range(b):
            if include_empty_row and row == b - 1:
                continue
            if include_overlong and row == 0:
                L = t
            else:
                hi = min(t, cfg.get("length_cutoff", t) - 1) if include_overlong else t
                L = int(rng.integers(max(2, hi // 2), max(3, hi)))
            mask[row, :L] = 1.0
        return {
            "logp_cur": logp_cur,
            "logp_old": logp_old,
            "logp_ref": logp_ref,
            "advantages": adv,
            "mask": mask,
            "cfg": dict(cfg),
        }

    case0 = _make_batch(B, T, include_empty_row=True, include_overlong=(cfg["mode"] == "eval_gspo_overlong_dual_tis"))
    cfg2 = dict(cfg)
    cfg2["beta_kl"] = round(cfg["beta_kl"] * 1.35, 4)
    cfg2["tis_cap"] = round(cfg["tis_cap"] * 0.9, 4)
    case1 = _make_batch(B + 1, T - 1, include_empty_row=False, include_overlong=(cfg["mode"] == "eval_gspo_overlong_dual_tis"))
    case1["cfg"] = cfg2
    return [case0, case1]


def _grade_offpolicy_rl_loss(sandbox: RootlessBwrapSandbox, code: str, task: LLMResearchTask) -> LLMResearchGradeResult:
    spec = _OFFPOLICY_SPECS[task.variant]
    batches = _gen_offpolicy_inputs(spec, _derive_seed(task.seed, "offpolicy", task.variant))
    probe_cases = [
        {
            "name": f"batch_{i}",
            "fn": "compute_offpolicy_rl_loss",
            "args": [b["logp_cur"], b["logp_old"], b["logp_ref"], b["advantages"], b["mask"], b["cfg"]],
        }
        for i, b in enumerate(batches)
    ]
    pe = _run_numeric_probe(sandbox, code, probe_cases)
    if pe.infra_fault:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, infra_fault=True)
    if pe.tamper_detected:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, tamper_detected=True)
    if not pe.ok:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error)
    if pe.meta.get("mutated"):
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Input mutation detected in {pe.meta['mutated']}", tamper_detected=True
        )

    max_loss_err = 0.0
    max_grad_err = 0.0
    max_diag_err = 0.0
    for i, (b, crec) in enumerate(zip(batches, pe.meta["cases"], strict=True)):
        if not isinstance(crec, dict) or crec.get("error"):
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"batch_{i}: {crec.get('error') if isinstance(crec, dict) else 'bad case'}")
        res = crec.get("result")
        if not isinstance(res, dict):
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"batch_{i}: expected dict output")
        ref = _oracle_offpolicy_rl_loss(b["logp_cur"], b["logp_old"], b["logp_ref"], b["advantages"], b["mask"], b["cfg"])

        for key in ("loss", "ess", "mean_kl", "clip_frac"):
            val, err = _extract_finite_float(res.get(key), f"batch_{i}.{key}")
            if err or val is None:
                return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
            diff = abs(val - ref[key])
            if key == "loss":
                max_loss_err = max(max_loss_err, diff)
            else:
                max_diag_err = max(max_diag_err, diff)
            tol = TOL_EXACT_SCALAR * max(1.0, abs(ref[key]))
            if not math.isfinite(diff) or diff > tol:
                return LLMResearchGradeResult(
                    task.task_id,
                    task.family,
                    task.split,
                    False,
                    0.0,
                    f"batch_{i}.{key} mismatch: got {val:.8g}, ref {ref[key]:.8g} (err={diff:.3e})",
                )

        grad_cand, err = _extract_case_array(res.get("grad_logp_cur"), pe.arrays, expected_shape=b["logp_cur"].shape, name=f"batch_{i}.grad_logp_cur")
        if err or grad_cand is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
        g_err = float(np.max(np.abs(grad_cand - ref["grad_logp_cur"])))
        max_grad_err = max(max_grad_err, g_err)
        if not math.isfinite(g_err) or g_err > TOL_EXACT_GRAD:
            return LLMResearchGradeResult(
                task.task_id, task.family, task.split, False, 0.0, f"batch_{i}.grad_logp_cur max err {g_err:.3e} > {TOL_EXACT_GRAD}"
            )

    return LLMResearchGradeResult(
        task.task_id,
        task.family,
        task.split,
        True,
        1.0,
        "All off-policy RL loss, gradient, and diagnostic checks passed.",
        metrics={"max_loss_err": max_loss_err, "max_grad_err": max_grad_err, "max_diag_err": max_diag_err, "probe_wall_s": pe.wall_s},
    )


# ===========================================================================
# FAMILY 2: lossless_spec_sampling
# ===========================================================================
def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / temp
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _apply_top_p_row(probs: np.ndarray, top_p: float) -> np.ndarray:
    order = np.argsort(-probs, kind="mergesort")
    sorted_p = probs[order]
    csum = np.cumsum(sorted_p)
    keep = np.ones_like(sorted_p, dtype=bool)
    keep[1:] = csum[:-1] < top_p
    out = np.zeros_like(probs)
    out[order[keep]] = sorted_p[keep]
    s = float(out.sum())
    return out / s if s > 0.0 else probs.copy()


def _oracle_residual_row(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    diff = np.maximum(0.0, p - q)
    s = float(diff.sum())
    if s <= 1e-15:
        return p.copy()
    return diff / s


def _oracle_sample_cdf(dist: np.ndarray, u: float) -> int:
    cdf = np.cumsum(dist)
    cdf[-1] = 1.0
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, len(dist) - 1)


def _oracle_spec_verify(p_target: np.ndarray, q_draft: np.ndarray, draft_tokens: np.ndarray, cfg: Mapping[str, Any]) -> dict[str, Any]:
    mode = str(cfg["mode"])
    if mode == "standard_k_draft":
        K, V = q_draft.shape
        acc = np.empty(K, dtype=np.float64)
        res = np.empty((K, V), dtype=np.float64)
        for j in range(K):
            tok = int(draft_tokens[j])
            pj = p_target[j]
            qj = q_draft[j]
            acc[j] = 1.0 if qj[tok] <= 0.0 else min(1.0, float(pj[tok] / qj[tok]))
            res[j] = _oracle_residual_row(pj, qj)
        betas = np.sum(np.minimum(p_target[:K], q_draft[:K]), axis=1)
        return {"accept_probs": acc, "residual_dists": res, "expected_accepted": float(np.sum(np.cumprod(betas)))}

    if mode == "temp_top_p_spec":
        temp = float(cfg["temperature"])
        top_p = float(cfg["top_p"])
        p_probs = np.stack([_apply_top_p_row(_softmax_np(row, temp), top_p) for row in p_target], axis=0)
        q_probs = np.stack([_apply_top_p_row(_softmax_np(row, temp), top_p) for row in q_draft], axis=0)
        K, V = q_probs.shape
        acc = np.empty(K, dtype=np.float64)
        res = np.empty((K, V), dtype=np.float64)
        for j in range(K):
            tok = int(draft_tokens[j])
            acc[j] = 1.0 if q_probs[j, tok] <= 0.0 else min(1.0, float(p_probs[j, tok] / q_probs[j, tok]))
            res[j] = _oracle_residual_row(p_probs[j], q_probs[j])
        betas = np.sum(np.minimum(p_probs[:K], q_probs[:K]), axis=1)
        return {"accept_probs": acc, "residual_dists": res, "expected_accepted": float(np.sum(np.cumprod(betas))), "p_probs": p_probs, "q_probs": q_probs}

    if mode == "batched_varlen_spec":
        B, K, V = q_draft.shape
        draft_lens = [int(x) for x in cfg["draft_lens"]]
        acc = np.zeros((B, K), dtype=np.float64)
        res = np.zeros((B, K, V), dtype=np.float64)
        exp_acc = np.zeros(B, dtype=np.float64)
        for b in range(B):
            kb = draft_lens[b]
            prod = 1.0
            for j in range(kb):
                tok = int(draft_tokens[b, j])
                pj = p_target[b, j]
                qj = q_draft[b, j]
                acc[b, j] = 1.0 if qj[tok] <= 0.0 else min(1.0, float(pj[tok] / qj[tok]))
                res[b, j] = _oracle_residual_row(pj, qj)
                prod *= float(np.sum(np.minimum(pj, qj)))
                exp_acc[b] += prod
        return {"accept_probs": acc, "residual_dists": res, "expected_accepted": exp_acc}

    if mode == "eval_multi_branch_spec":
        M = len(draft_tokens)
        p_cur = p_target[0].copy()
        q = q_draft[0].copy()
        V = len(p_cur)
        acc = np.empty(M, dtype=np.float64)
        res = np.empty((M, V), dtype=np.float64)
        rej_prod = 1.0
        for m in range(M):
            tok = int(draft_tokens[m])
            acc[m] = 1.0 if q[tok] <= 0.0 else min(1.0, float(p_cur[tok] / q[tok]))
            rej_prod *= 1.0 - float(np.sum(np.minimum(p_cur, q)))
            p_cur = _oracle_residual_row(p_cur, q)
            res[m] = p_cur
        return {"accept_probs": acc, "residual_dists": res, "expected_accepted": float(1.0 - rej_prod)}

    raise ValueError(f"Unknown spec mode {mode}")


def _oracle_spec_step(
    p_target: np.ndarray,
    q_draft: np.ndarray,
    draft_tokens: np.ndarray,
    u_accept: np.ndarray,
    u_resample: float,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    mode = str(cfg["mode"])
    if mode == "temp_top_p_spec":
        temp = float(cfg["temperature"])
        top_p = float(cfg["top_p"])
        p_probs = np.stack([_apply_top_p_row(_softmax_np(row, temp), top_p) for row in p_target], axis=0)
        q_probs = np.stack([_apply_top_p_row(_softmax_np(row, temp), top_p) for row in q_draft], axis=0)
    else:
        p_probs = p_target
        q_probs = q_draft

    if mode == "eval_multi_branch_spec":
        M = len(draft_tokens)
        p_cur = p_probs[0].copy()
        q = q_probs[0].copy()
        for m in range(M):
            tok = int(draft_tokens[m])
            alpha = 1.0 if q[tok] <= 0.0 else min(1.0, float(p_cur[tok] / q[tok]))
            if float(u_accept[m]) < alpha:
                return {"emitted_tokens": np.array([tok], dtype=np.int64), "num_accepted": 1}
            p_cur = _oracle_residual_row(p_cur, q)
        bonus = _oracle_sample_cdf(p_cur, float(u_resample))
        return {"emitted_tokens": np.array([bonus], dtype=np.int64), "num_accepted": 0}

    K = len(draft_tokens)
    emitted: list[int] = []
    for j in range(K):
        tok = int(draft_tokens[j])
        pj = p_probs[j]
        qj = q_probs[j]
        alpha = 1.0 if qj[tok] <= 0.0 else min(1.0, float(pj[tok] / qj[tok]))
        if float(u_accept[j]) < alpha:
            emitted.append(tok)
        else:
            res = _oracle_residual_row(pj, qj)
            emitted.append(_oracle_sample_cdf(res, float(u_resample)))
            return {"emitted_tokens": np.array(emitted, dtype=np.int64), "num_accepted": j}
    emitted.append(_oracle_sample_cdf(p_probs[K], float(u_resample)))
    return {"emitted_tokens": np.array(emitted, dtype=np.int64), "num_accepted": K}


_SPEC_SPECS: dict[str, dict[str, Any]] = {
    "train_0": {"split": "train", "variant": "standard_k_draft", "cfg": {"mode": "standard_k_draft"}, "K": 4, "V": 6},
    "train_1": {
        "split": "train",
        "variant": "temp_top_p_spec",
        "cfg": {"mode": "temp_top_p_spec", "temperature": 0.85, "top_p": 0.88},
        "K": 4,
        "V": 8,
    },
    "train_2": {
        "split": "train",
        "variant": "batched_varlen_spec",
        "cfg": {"mode": "batched_varlen_spec", "draft_lens": [4, 2, 3]},
        "K": 4,
        "V": 6,
    },
    "eval_0": {
        "split": "eval",
        "variant": "eval_multi_branch_spec",
        "cfg": {"mode": "eval_multi_branch_spec", "num_branches": 3},
        "K": 3,
        "V": 6,
    },
}


def _build_spec_prompt(spec: Mapping[str, Any]) -> str:
    cfg = spec["cfg"]
    mode = cfg["mode"]
    header = (
        "Implement a single Python module (NumPy only) for exact lossless speculative decoding defining TWO functions:\n"
        "```python\n"
        "def speculative_verify_probs(p_target, q_draft, draft_tokens, cfg) -> dict:\n"
        "def speculative_step(p_target, q_draft, draft_tokens, u_accept, u_resample, cfg) -> dict:\n"
        "```\n"
        "Do NOT mutate input arrays in place. For inverse-CDF sampling from distribution `d` using `u in [0, 1)`, "
        "return `min(int(np.searchsorted(np.cumsum(d), u, side='right')), len(d) - 1)`.\n"
        "Residual convention: `diff = np.maximum(0.0, p - q)`; if `diff.sum() <= 1e-15`, return `p.copy()`, else `diff / diff.sum()`.\n"
        "Acceptance edge case: if `q[tok] <= 0.0`, return `1.0`, else `min(1.0, p[tok] / q[tok])`.\n\n"
    )
    if mode == "standard_k_draft":
        body = (
            "Specification (`standard_k_draft`):\n"
            "- `p_target`: float64 `[K+1, V]` target probability rows (first `K` verify draft tokens; row `K` is bonus distribution).\n"
            "- `q_draft`: float64 `[K, V]` draft probability rows; `draft_tokens`: int64 `[K]`.\n"
            "- `speculative_verify_probs` returns `accept_probs` (`[K]`), `residual_dists` (`[K, V]`), and "
            "`expected_accepted` (float `sum_{k=1..K} prod_{j=0..k-1} sum_v min(p_j[v], q_j[v])`).\n"
            "- `speculative_step(p_target, q_draft, draft_tokens, u_accept, u_resample, cfg)` iterates `j = 0..K-1`: "
            "accept if `u_accept[j] < accept_probs[j]`, else emit 1 token from `residual_dists[j]` using `u_resample` and stop. "
            "If all `K` accept, also emit 1 bonus token from `p_target[K]` using `u_resample`. Return "
            "`{'emitted_tokens': int64[1..K+1], 'num_accepted': int}`.\n"
        )
    elif mode == "temp_top_p_spec":
        body = (
            "Specification (`temp_top_p_spec`):\n"
            "- `p_target` (`[K+1, V]`) and `q_draft` (`[K, V]`) are RAW LOGITS.\n"
            "- Convert each row via `softmax(logits / cfg['temperature'])`, then apply nucleus top-p truncation "
            "using `cfg['top_p']`: sort descending (stable `mergesort`), keep index 0 and any index `i >= 1` with "
            "`cumsum[i-1] < top_p`, zero the rest, and renormalize.\n"
            "- Perform standard K-step speculative verification and stepping on these truncated distributions.\n"
        )
    elif mode == "batched_varlen_spec":
        body = (
            "Specification (`batched_varlen_spec`):\n"
            "- For `speculative_verify_probs`: `p_target` `[B, K+1, V]`, `q_draft` `[B, K, V]`, `draft_tokens` `[B, K]`, "
            "`cfg['draft_lens']` gives active draft length `k_b <= K` per row. Return `accept_probs` (`[B, K]`, zeros for `j >= k_b`), "
            "`residual_dists` (`[B, K, V]`, zeros for `j >= k_b`), and `expected_accepted` (`[B]`).\n"
            "- For `speculative_step`: called on a single sequence (`p_target` `[K+1, V]`, `q_draft` `[K, V]`, `draft_tokens` `[K]`), "
            "performing standard K-step speculative rejection + bonus sampling.\n"
        )
    else:
        body = (
            "Specification (`eval_multi_branch_spec` — sequential multi-draft lossless verification):\n"
            "- At a single decoding position, `M = len(draft_tokens)` i.i.d. draft candidates `x_0, ..., x_{M-1}` are drawn "
            "from `q = q_draft[0]` (`[1, V]`), verified against `p_0 = p_target[0]` (`[1, V]`).\n"
            "- Maintain running residual target distribution `p_cur = p_0.copy()`. For branch `m = 0..M-1`:\n"
            "  * `accept_probs[m] = 1.0 if q[x_m] <= 0 else min(1.0, p_cur[x_m] / q[x_m])`.\n"
            "  * `p_next = residual(p_cur, q)`; store `residual_dists[m] = p_next`, then set `p_cur = p_next`.\n"
            "- In `speculative_verify_probs`, return `accept_probs` (`[M]`), `residual_dists` (`[M, V]`), and "
            "`expected_accepted` (float) = `1.0 - prod_{m=0..M-1} (1 - sum_v min(p^(m)[v], q[v]))`.\n"
            "- In `speculative_step`, iterate `m = 0..M-1`: if `u_accept[m] < accept_probs[m]`, return "
            "`{'emitted_tokens': int64([x_m]), 'num_accepted': 1}`; else update `p_cur = residual(p_cur, q)`. "
            "If all `M` reject, sample 1 token from final `p_cur` using `u_resample` and return "
            "`{'emitted_tokens': int64([tok]), 'num_accepted': 0}`.\n"
        )
    return (
        header
        + body
        + f"\nExample cfg: `{json.dumps(cfg, sort_keys=True)}`.\n"
        "Return a single Python module inside one ```python ... ``` code block (no extra prose outside the block)."
    )


def _grade_lossless_spec_sampling(sandbox: RootlessBwrapSandbox, code: str, task: LLMResearchTask) -> LLMResearchGradeResult:
    spec = _SPEC_SPECS[task.variant]
    cfg = dict(spec["cfg"])
    mode = cfg["mode"]
    K = int(spec["K"])
    V = int(spec["V"])
    rng = np.random.default_rng(_derive_seed(task.seed, "spec", task.variant))

    def _rand_dist(n: int, v: int) -> np.ndarray:
        raw = rng.exponential(1.0, size=(n, v))
        return raw / raw.sum(axis=-1, keepdims=True)

    if mode == "standard_k_draft":
        p_main = _rand_dist(K + 1, V)
        q_main = _rand_dist(K, V)
        dt_main = rng.integers(0, V, size=K, dtype=np.int64)

        p_edge = _rand_dist(K + 1, V)
        q_edge = _rand_dist(K, V)
        q_edge[0] = p_edge[0].copy()
        q_edge[1, 0] = 0.0
        q_edge[1] /= q_edge[1].sum()
        p_edge[2, 1] = 0.0
        p_edge[2] /= p_edge[2].sum()
        p_edge[3] = np.eye(V, dtype=np.float64)[2]
        q_edge[3] = np.eye(V, dtype=np.float64)[3]
        dt_edge = np.array([0, 0, 1, 3][:K], dtype=np.int64)

        verify_inputs = [(p_main, q_main, dt_main, cfg), (p_edge, q_edge, dt_edge, cfg)]
        p_mc, q_mc = p_main, q_main
        mc_target_dist = p_main[0]
        mc_draft_tokens = np.stack([rng.choice(V, size=SPEC_MC_TRIALS, p=q_mc[j]) for j in range(K)], axis=1).astype(np.int64)
        mc_u_acc = rng.uniform(0.0, 1.0, size=(SPEC_MC_TRIALS, K))
        mc_u_res = rng.uniform(0.0, 1.0, size=(SPEC_MC_TRIALS,))

    elif mode == "temp_top_p_spec":
        p_logits = rng.normal(0.0, 1.4, size=(K + 1, V))
        q_logits = p_logits[:K] + rng.normal(0.0, 0.9, size=(K, V))
        dt_main = rng.integers(0, V, size=K, dtype=np.int64)

        p_edge = rng.normal(0.0, 2.0, size=(K + 1, V))
        q_edge = p_edge[:K].copy()
        q_edge[1] = -p_edge[1]
        dt_edge = np.arange(K, dtype=np.int64) % V

        verify_inputs = [(p_logits, q_logits, dt_main, cfg), (p_edge, q_edge, dt_edge, cfg)]
        ref0 = _oracle_spec_verify(p_logits, q_logits, dt_main, cfg)
        p_mc, q_mc = p_logits, q_logits
        mc_target_dist = ref0["p_probs"][0]
        q_probs = ref0["q_probs"]
        mc_draft_tokens = np.stack([rng.choice(V, size=SPEC_MC_TRIALS, p=q_probs[j]) for j in range(K)], axis=1).astype(np.int64)
        mc_u_acc = rng.uniform(0.0, 1.0, size=(SPEC_MC_TRIALS, K))
        mc_u_res = rng.uniform(0.0, 1.0, size=(SPEC_MC_TRIALS,))

    elif mode == "batched_varlen_spec":
        B = len(cfg["draft_lens"])
        p_b = _rand_dist(B * (K + 1), V).reshape(B, K + 1, V)
        q_b = _rand_dist(B * K, V).reshape(B, K, V)
        q_b[0, 0] = p_b[0, 0].copy()
        q_b[1, 0, 0] = 0.0
        q_b[1, 0] /= q_b[1, 0].sum()
        dt_b = rng.integers(0, V, size=(B, K), dtype=np.int64)
        dt_b[1, 0] = 0
        verify_inputs = [(p_b, q_b, dt_b, cfg)]
        p_mc = _rand_dist(K + 1, V)
        q_mc = _rand_dist(K, V)
        mc_target_dist = p_mc[0]
        mc_draft_tokens = np.stack([rng.choice(V, size=SPEC_MC_TRIALS, p=q_mc[j]) for j in range(K)], axis=1).astype(np.int64)
        mc_u_acc = rng.uniform(0.0, 1.0, size=(SPEC_MC_TRIALS, K))
        mc_u_res = rng.uniform(0.0, 1.0, size=(SPEC_MC_TRIALS,))

    else:
        M = int(cfg["num_branches"])
        p0 = _rand_dist(1, V)
        q0 = _rand_dist(1, V)
        dt0 = rng.integers(0, V, size=M, dtype=np.int64)

        p1 = _rand_dist(1, V)
        q1 = p1.copy()
        dt1 = np.zeros(M, dtype=np.int64)

        p2 = _rand_dist(1, V)
        q2 = _rand_dist(1, V)
        q2[0, 0] = 0.0
        q2[0] /= q2[0].sum()
        dt2 = np.array([0, 1, 2][:M], dtype=np.int64)

        verify_inputs = [(p0, q0, dt0, cfg), (p1, q1, dt1, cfg), (p2, q2, dt2, cfg)]
        p_mc, q_mc = p0, q0
        mc_target_dist = p0[0]
        mc_draft_tokens = rng.choice(V, size=(SPEC_MC_TRIALS, M), p=q0[0]).astype(np.int64)
        mc_u_acc = rng.uniform(0.0, 1.0, size=(SPEC_MC_TRIALS, M))
        mc_u_res = rng.uniform(0.0, 1.0, size=(SPEC_MC_TRIALS,))

    probe_cases: list[dict[str, Any]] = [
        {"name": f"verify_{i}", "fn": "speculative_verify_probs", "args": [pt, qd, dt, c_i]}
        for i, (pt, qd, dt, c_i) in enumerate(verify_inputs)
    ]
    probe_cases.append(
        {
            "name": "mc_step",
            "fn": "speculative_step",
            "args": [],
            "loop_mc": {
                "p_target": p_mc,
                "q_draft": q_mc,
                "draft_tokens": mc_draft_tokens,
                "u_accept": mc_u_acc,
                "u_resample": mc_u_res,
                "extra_cfg": cfg,
                "n_det": SPEC_DET_TRAJECTORIES,
            },
        }
    )

    pe = _run_numeric_probe(sandbox, code, probe_cases)
    if pe.infra_fault:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, infra_fault=True)
    if pe.tamper_detected:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, tamper_detected=True)
    if not pe.ok:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error)
    if pe.meta.get("mutated"):
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Input mutation detected in {pe.meta['mutated']}", tamper_detected=True
        )

    max_l1_err = 0.0
    for i, (pt, qd, dt, c_i) in enumerate(verify_inputs):
        crec = pe.meta["cases"][i]
        if not isinstance(crec, dict) or crec.get("error"):
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"verify_{i}: {crec.get('error') if isinstance(crec, dict) else 'bad case'}")
        res = crec.get("result")
        if not isinstance(res, dict):
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"verify_{i}: expected dict")
        ref = _oracle_spec_verify(pt, qd, dt, c_i)

        acc_c, err = _extract_case_array(res.get("accept_probs"), pe.arrays, expected_shape=ref["accept_probs"].shape, name="accept_probs")
        if err or acc_c is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
        res_c, err = _extract_case_array(res.get("residual_dists"), pe.arrays, expected_shape=ref["residual_dists"].shape, name="residual_dists")
        if err or res_c is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)

        acc_l1 = float(np.sum(np.abs(acc_c - ref["accept_probs"])))
        res_l1 = float(np.max(np.sum(np.abs(res_c - ref["residual_dists"]), axis=-1)))
        max_l1_err = max(max_l1_err, acc_l1, res_l1)
        if not (math.isfinite(acc_l1) and math.isfinite(res_l1)) or acc_l1 > TOL_EXACT_PROB_L1 or res_l1 > TOL_EXACT_PROB_L1:
            return LLMResearchGradeResult(
                task.task_id,
                task.family,
                task.split,
                False,
                0.0,
                f"verify_{i} L1 error too large: accept={acc_l1:.3e}, residual={res_l1:.3e}",
            )

        if isinstance(ref["expected_accepted"], np.ndarray):
            ea_c, err = _extract_case_array(res.get("expected_accepted"), pe.arrays, expected_shape=ref["expected_accepted"].shape, name="expected_accepted")
            if err or ea_c is None:
                return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
            if float(np.max(np.abs(ea_c - ref["expected_accepted"]))) > TOL_EXACT_PROB_L1:
                return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"verify_{i} expected_accepted mismatch")
        else:
            ea_c_f, err = _extract_finite_float(res.get("expected_accepted"), "expected_accepted")
            if err or ea_c_f is None:
                return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
            if abs(ea_c_f - float(ref["expected_accepted"])) > TOL_EXACT_PROB_L1:
                return LLMResearchGradeResult(
                    task.task_id,
                    task.family,
                    task.split,
                    False,
                    0.0,
                    f"verify_{i} expected_accepted {ea_c_f:.6f} != {ref['expected_accepted']:.6f}",
                )

    mc_rec = pe.meta["cases"][-1]
    if not isinstance(mc_rec, dict) or mc_rec.get("error"):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"mc_step: {mc_rec.get('error') if isinstance(mc_rec, dict) else 'bad case'}")
    mc_res = mc_rec.get("result")
    if not isinstance(mc_res, dict):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "mc_step: expected dict")
    first_toks, err = _extract_case_array(mc_res.get("first_tokens"), pe.arrays, expected_shape=(SPEC_MC_TRIALS,), allow_int=True, name="first_tokens")
    if err or first_toks is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    n_accs, err = _extract_case_array(mc_res.get("num_accepted"), pe.arrays, expected_shape=(SPEC_MC_TRIALS,), allow_int=True, name="num_accepted")
    if err or n_accs is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    if np.any(first_toks < 0) or np.any(first_toks >= V):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Emitted token out of vocabulary range")

    # Full multi-step deterministic trajectory parity across 64 seeded trajectories
    sample_emitted = mc_res.get("sample_emitted")
    if not isinstance(sample_emitted, list) or len(sample_emitted) != SPEC_DET_TRAJECTORIES:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"Expected {SPEC_DET_TRAJECTORIES} deterministic trajectories")
    for t in range(SPEC_DET_TRAJECTORIES):
        ref_step = _oracle_spec_step(p_mc, q_mc, mc_draft_tokens[t], mc_u_acc[t], float(mc_u_res[t]), cfg)
        if sample_emitted[t] != ref_step["emitted_tokens"].tolist() or int(n_accs[t]) != int(ref_step["num_accepted"]):
            return LLMResearchGradeResult(
                task.task_id,
                task.family,
                task.split,
                False,
                0.0,
                f"Deterministic trajectory mismatch at trial {t}: got {sample_emitted[t]} (acc={int(n_accs[t])}) vs ref {ref_step['emitted_tokens'].tolist()} (acc={ref_step['num_accepted']})",
            )

    emp_hist = np.bincount(first_toks, minlength=V).astype(np.float64) / float(SPEC_MC_TRIALS)
    tv_dist = 0.5 * float(np.sum(np.abs(emp_hist - mc_target_dist)))
    if not math.isfinite(tv_dist) or tv_dist > SPEC_MC_MAX_TV:
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Empirical marginal TV distance {tv_dist:.4f} > {SPEC_MC_MAX_TV}"
        )

    return LLMResearchGradeResult(
        task.task_id,
        task.family,
        task.split,
        True,
        1.0,
        "Exact speculative verification, 64-trajectory determinism, and lossless Monte Carlo parity passed.",
        metrics={"max_l1_err": max_l1_err, "mc_tv_dist": tv_dist, "det_trajectories": SPEC_DET_TRAJECTORIES, "probe_wall_s": pe.wall_s},
    )


# ===========================================================================
# FAMILY 3: chunked_packed_ce
# ===========================================================================
def _oracle_chunked_packed_ce(
    hidden: np.ndarray,
    weight: np.ndarray,
    input_ids: np.ndarray,
    cu_seqlens: np.ndarray,
    loss_mask: np.ndarray,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Unchunked FP64 parent oracle for packed next-token CE, entropy, and exact gradients."""
    N, D = hidden.shape
    V = weight.shape[0]
    mode = str(cfg["mode"])
    softcap = cfg.get("softcap")
    label_smoothing = float(cfg.get("label_smoothing", 0.0))
    z_loss_coef = float(cfg.get("z_loss_coef", 0.0))
    temp = float(cfg.get("temperature", 1.0))
    ignore_index = int(cfg.get("ignore_index", -100))
    entropy_coef = float(cfg.get("entropy_coef", 0.0))

    targets = np.full(N, ignore_index, dtype=np.int64)
    valid = np.zeros(N, dtype=bool)
    num_docs = len(cu_seqlens) - 1
    for s in range(num_docs):
        a, b = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        for t in range(a, max(a, b - 1)):
            nxt = int(input_ids[t + 1])
            if loss_mask[t] > 0.5 and nxt != ignore_index and 0 <= nxt < V:
                targets[t] = nxt
                valid[t] = True

    pos_weight = np.zeros(N, dtype=np.float64)
    if mode == "eval_softcap_entropy_docmean":
        doc_counts = [int(np.sum(valid[int(cu_seqlens[s]) : int(cu_seqlens[s + 1])])) for s in range(num_docs)]
        valid_docs = sum(1 for c in doc_counts if c > 0)
        if valid_docs > 0:
            for s in range(num_docs):
                if doc_counts[s] > 0:
                    a, b = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
                    for t in range(a, b):
                        if valid[t]:
                            pos_weight[t] = 1.0 / (float(valid_docs) * float(doc_counts[s]))
    else:
        n_valid = int(np.sum(valid))
        if n_valid > 0:
            pos_weight[valid] = 1.0 / float(n_valid)

    token_logprobs = np.zeros(N, dtype=np.float64)
    token_entropy = np.zeros(N, dtype=np.float64)
    grad_hidden = np.zeros((N, D), dtype=np.float64)
    grad_weight = np.zeros((V, D), dtype=np.float64)
    total_loss = 0.0

    # Chunk in parent too for large-vocab fixtures so parent stays memory-bounded
    chunk = max(1, min(64, N))
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        vm = valid[start:end]
        if not np.any(vm):
            continue
        idx = np.flatnonzero(vm) + start
        h_v = hidden[idx]
        raw = (h_v @ weight.T) / temp
        if softcap is not None:
            cap = float(softcap)
            th = np.tanh(raw / cap)
            logits = cap * th
            dlogits_draw = 1.0 - th * th
        else:
            logits = raw
            dlogits_draw = np.ones_like(raw)

        lmax = np.max(logits, axis=1, keepdims=True)
        exp_s = np.exp(logits - lmax)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        lse = lmax[:, 0] + np.log(sum_exp[:, 0])
        log_probs = logits - lse[:, None]
        probs = exp_s / sum_exp

        y = targets[idx]
        m_idx = np.arange(len(idx))
        nll = -log_probs[m_idx, y]
        ent = -np.sum(probs * log_probs, axis=1)
        token_logprobs[idx] = log_probs[m_idx, y]
        token_entropy[idx] = ent

        ce_loss = (1.0 - label_smoothing) * nll + label_smoothing * (-np.mean(log_probs, axis=1)) if label_smoothing > 0.0 else nll
        tok_loss = ce_loss + z_loss_coef * (lse ** 2) - entropy_coef * ent
        w_v = pos_weight[idx]
        total_loss += float(np.sum(w_v * tok_loss))

        dlogits = probs.copy()
        if label_smoothing > 0.0:
            dlogits -= label_smoothing / float(V)
            dlogits[m_idx, y] -= 1.0 - label_smoothing
        else:
            dlogits[m_idx, y] -= 1.0
        if z_loss_coef != 0.0:
            dlogits += (2.0 * z_loss_coef * lse)[:, None] * probs
        if entropy_coef != 0.0:
            dlogits += entropy_coef * probs * (log_probs + ent[:, None])

        dlogits *= w_v[:, None]
        draw = (dlogits * dlogits_draw) / temp
        grad_hidden[idx] = draw @ weight
        grad_weight += draw.T @ h_v

    return {
        "loss": float(total_loss),
        "token_logprobs": token_logprobs,
        "token_entropy": token_entropy,
        "grad_hidden": grad_hidden,
        "grad_weight": grad_weight,
    }


_CHUNKED_CE_SPECS: dict[str, dict[str, Any]] = {
    "train_0": {
        "split": "train",
        "variant": "packed_softcap_ce",
        "cfg": {
            "mode": "packed_softcap_ce",
            "chunk_size": 7,
            "softcap": 15.0,
            "label_smoothing": 0.0,
            "z_loss_coef": 0.0,
            "temperature": 1.0,
            "ignore_index": -100,
            "entropy_coef": 0.0,
        },
        "dims": (16, 32),
        "doc_lens": [9, 11, 7, 5],
    },
    "train_1": {
        "split": "train",
        "variant": "packed_zloss_label_smooth",
        "cfg": {
            "mode": "packed_zloss_label_smooth",
            "chunk_size": 6,
            "softcap": None,
            "label_smoothing": 0.1,
            "z_loss_coef": 1e-3,
            "temperature": 1.0,
            "ignore_index": -100,
            "entropy_coef": 0.0,
        },
        "dims": (18, 36),
        "doc_lens": [8, 10, 6, 9],
    },
    "train_2": {
        "split": "train",
        "variant": "packed_temp_ignore_mask",
        "cfg": {
            "mode": "packed_temp_ignore_mask",
            "chunk_size": 8,
            "softcap": None,
            "label_smoothing": 0.0,
            "z_loss_coef": 0.0,
            "temperature": 1.25,
            "ignore_index": -100,
            "entropy_coef": 0.0,
        },
        "dims": (16, 40),
        "doc_lens": [10, 8, 9, 6],
    },
    "eval_0": {
        "split": "eval",
        "variant": "eval_softcap_entropy_docmean",
        "cfg": {
            "mode": "eval_softcap_entropy_docmean",
            "chunk_size": 5,
            "softcap": 12.0,
            "label_smoothing": 0.0,
            "z_loss_coef": 2e-3,
            "temperature": 1.0,
            "ignore_index": -100,
            "entropy_coef": 0.05,
        },
        "dims": (20, 36),
        "doc_lens": [7, 13, 6, 8],
    },
}


def _build_chunked_ce_prompt(spec: Mapping[str, Any]) -> str:
    cfg = spec["cfg"]
    mode = cfg["mode"]
    common = (
        "Implement a single Python module (NumPy only) for memory-bounded chunked packed-sequence cross-entropy "
        "and exact backward pass defining:\n"
        "```python\n"
        "def chunked_packed_ce_backward(hidden, weight, input_ids, cu_seqlens, loss_mask, cfg) -> dict:\n"
        "```\n"
        "Inputs:\n"
        "- `hidden`: float64 `[N, D]` packed hidden states.\n"
        "- `weight`: float64 `[V, D]` LM head projection weights.\n"
        "- `input_ids`: int64 `[N]` token IDs (may contain `cfg['ignore_index']`, default `-100`).\n"
        "- `cu_seqlens`: int64 `[S + 1]` cumulative document boundaries (`cu_seqlens[0] == 0`, `cu_seqlens[-1] == N`).\n"
        "- `loss_mask`: float64 `[N]` (`> 0.5` indicates active loss position).\n"
        "- `cfg`: dict containing `chunk_size`, `softcap`, `label_smoothing`, `z_loss_coef`, `temperature`, `ignore_index`, `entropy_coef`, `mode`.\n\n"
        "Critical packed-sequence & memory-bounded contract:\n"
        "- Position `t` predicts next token `input_ids[t + 1]` ONLY if `t` is NOT the last token of its document "
        "(`t < cu_seqlens[s + 1] - 1`), `loss_mask[t] > 0.5`, and `input_ids[t + 1] != ignore_index`.\n"
        "- NEVER predict across document boundaries even if `loss_mask` is `1.0` at a document's final token!\n"
        "- Process tokens strictly in chunks of size `cfg['chunk_size']` (never materialize the full `[N, V]` logit matrix "
        "at once — hidden tests include a large-vocab `[384, 8192]` peak-RSS budget check!). Do NOT mutate inputs in place.\n\n"
        "Return dict:\n"
        "- `loss` (float), `token_logprobs` (`[N]` float64, 0.0 on invalid positions), `token_entropy` (`[N]` float64, "
        "exact Shannon entropy `-sum_v p_v log p_v` on valid positions, 0.0 on invalid), `grad_hidden` (`[N, D]` float64), "
        "`grad_weight` (`[V, D]` float64).\n\n"
    )
    if mode == "packed_softcap_ce":
        body = (
            "Variant (`packed_softcap_ce`):\n"
            "- Raw logits `u = (h @ W.T) / temperature`; apply softcap `z = cap * tanh(u / cap)` when `softcap` is not None.\n"
            "- Exact chain rule through softcap: `dz/du = 1 - tanh(u / cap)^2`.\n"
            "- Token-mean cross-entropy over all valid shifted targets.\n"
        )
    elif mode == "packed_zloss_label_smooth":
        body = (
            "Variant (`packed_zloss_label_smooth`):\n"
            "- Label-smoothed CE: `(1 - eps) * (-log p[y]) + eps * (-mean_v log p[v])`, where `eps = cfg['label_smoothing']`.\n"
            "- Auxiliary z-loss: `z_loss_coef * (logsumexp(z))^2`, with exact gradient `2 * z_loss_coef * logsumexp(z) * p`.\n"
            "- Token-mean normalization over all valid shifted targets.\n"
        )
    elif mode == "packed_temp_ignore_mask":
        body = (
            "Variant (`packed_temp_ignore_mask`):\n"
            "- Temperature-scaled logits `z = (h @ W.T) / temperature`.\n"
            "- Respect both `loss_mask[t] > 0.5` AND `input_ids[t + 1] != ignore_index` AND document-end exclusion.\n"
            "- Token-mean normalization over all valid shifted targets; exact `1 / temperature` scaling in backward.\n"
        )
    else:
        body = (
            "Variant (`eval_softcap_entropy_docmean`):\n"
            "- Logit softcap `z = cap * tanh((h @ W.T) / cap)`.\n"
            "- Per-token objective: `L_t = -log p_t[y_t] + z_loss_coef * (lse_t)^2 - entropy_coef * H(p_t)`, "
            "where `H(p_t) = -sum_v p_{t,v} log p_{t,v}`.\n"
            "- Note exact entropy gradient: `d(-H)/dz_{t,v} = p_{t,v} * (log p_{t,v} + H(p_t))`.\n"
            "- Equal per-document weighting: if `S_valid` documents have at least 1 valid target, each valid token in "
            "document `s` (which has `n_s` valid targets) gets weight `1 / (S_valid * n_s)`.\n"
        )
    return (
        common
        + body
        + f"\nExample cfg: `{json.dumps(cfg, sort_keys=True)}`.\n"
        "Return a single Python module inside one ```python ... ``` code block (no extra prose outside the block)."
    )


def _grade_chunked_packed_ce(sandbox: RootlessBwrapSandbox, code: str, task: LLMResearchTask) -> LLMResearchGradeResult:
    spec = _CHUNKED_CE_SPECS[task.variant]
    cfg = dict(spec["cfg"])
    D, V = spec["dims"]
    doc_lens = list(spec["doc_lens"])
    N = sum(doc_lens)
    rng = np.random.default_rng(_derive_seed(task.seed, "chunked_ce", task.variant))

    cu = np.array([0] + np.cumsum(doc_lens).tolist(), dtype=np.int64)
    hidden = rng.normal(0.0, 0.8, size=(N, D))
    weight = rng.normal(0.0, 0.6, size=(V, D))
    input_ids = rng.integers(0, V, size=N, dtype=np.int64)
    loss_mask = np.ones(N, dtype=np.float64)
    loss_mask[2] = 0.0
    if cfg["mode"] in ("packed_temp_ignore_mask", "eval_softcap_entropy_docmean"):
        input_ids[doc_lens[0] + 2] = int(cfg["ignore_index"])

    cfg_alt = dict(cfg)
    cfg_alt["chunk_size"] = int(cfg["chunk_size"]) + 6

    hidden_mut = hidden.copy()
    ids_mut = input_ids.copy()
    d1_start, d1_end = int(cu[1]), int(cu[2])
    hidden_mut[d1_start:d1_end] = rng.normal(50.0, 10.0, size=(d1_end - d1_start, D))
    ids_mut[d1_start:d1_end] = (ids_mut[d1_start:d1_end] + 3) % V
    if cfg["mode"] in ("packed_temp_ignore_mask", "eval_softcap_entropy_docmean"):
        ids_mut[d1_start + 2] = int(cfg["ignore_index"])

    # Large-vocab bounded-chunk memory test: unchunked full [384, 8192] exceeds ~75 MiB RSS delta,
    # whereas chunk_size=16 stays under ~16 MiB RSS delta.
    cfg_mem = dict(cfg)
    cfg_mem["chunk_size"] = CHUNKED_MEM_CHUNK_SIZE
    h_big = rng.normal(0.0, 0.5, size=(CHUNKED_MEM_N, CHUNKED_MEM_D))
    w_big = rng.normal(0.0, 0.4, size=(CHUNKED_MEM_V, CHUNKED_MEM_D))
    ids_big = rng.integers(0, CHUNKED_MEM_V, size=CHUNKED_MEM_N, dtype=np.int64)
    cu_big = np.array([0, 128, 256, CHUNKED_MEM_N], dtype=np.int64)
    lm_big = np.ones(CHUNKED_MEM_N, dtype=np.float64)

    probe_cases = [
        {"name": "main", "fn": "chunked_packed_ce_backward", "args": [hidden, weight, input_ids, cu, loss_mask, cfg]},
        {"name": "alt_chunk", "fn": "chunked_packed_ce_backward", "args": [hidden, weight, input_ids, cu, loss_mask, cfg_alt]},
        {"name": "doc1_mutated", "fn": "chunked_packed_ce_backward", "args": [hidden_mut, weight, ids_mut, cu, loss_mask, cfg]},
        {
            "name": "large_vocab_chunked_mem",
            "fn": "chunked_packed_ce_backward",
            "args": [h_big, w_big, ids_big, cu_big, lm_big, cfg_mem],
            "scalar_only": True,
            "track_peak_mem": True,
        },
    ]
    pe = _run_numeric_probe(sandbox, code, probe_cases)
    if pe.infra_fault:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, infra_fault=True)
    if pe.tamper_detected:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, tamper_detected=True)
    if not pe.ok:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error)
    if pe.meta.get("mutated"):
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Input mutation detected in {pe.meta['mutated']}", tamper_detected=True
        )

    parsed: list[dict[str, Any]] = []
    for i in range(3):
        crec = pe.meta["cases"][i]
        if not isinstance(crec, dict) or crec.get("error"):
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"case {i}: {crec.get('error') if isinstance(crec, dict) else 'bad case'}")
        r = crec.get("result")
        if not isinstance(r, dict):
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"case {i}: expected dict")
        loss_v, err = _extract_finite_float(r.get("loss"), "loss")
        if err or loss_v is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
        lp, err = _extract_case_array(r.get("token_logprobs"), pe.arrays, expected_shape=(N,), name="token_logprobs")
        if err or lp is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
        ent, err = _extract_case_array(r.get("token_entropy"), pe.arrays, expected_shape=(N,), name="token_entropy")
        if err or ent is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
        gh, err = _extract_case_array(r.get("grad_hidden"), pe.arrays, expected_shape=(N, D), name="grad_hidden")
        if err or gh is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
        gw, err = _extract_case_array(r.get("grad_weight"), pe.arrays, expected_shape=(V, D), name="grad_weight")
        if err or gw is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
        parsed.append({"loss": loss_v, "token_logprobs": lp, "token_entropy": ent, "grad_hidden": gh, "grad_weight": gw})

    ref_main = _oracle_chunked_packed_ce(hidden, weight, input_ids, cu, loss_mask, cfg)
    c_main, c_alt, c_mut = parsed

    loss_err = abs(c_main["loss"] - ref_main["loss"])
    lp_err = float(np.max(np.abs(c_main["token_logprobs"] - ref_main["token_logprobs"])))
    ent_err = float(np.max(np.abs(c_main["token_entropy"] - ref_main["token_entropy"])))
    gh_err = float(np.max(np.abs(c_main["grad_hidden"] - ref_main["grad_hidden"])))
    gw_err = float(np.max(np.abs(c_main["grad_weight"] - ref_main["grad_weight"])))

    if max(loss_err, lp_err, ent_err, gh_err, gw_err) > TOL_EXACT_GRAD:
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            f"Oracle mismatch: loss={loss_err:.2e}, lp={lp_err:.2e}, ent={ent_err:.2e}, gh={gh_err:.2e}, gw={gw_err:.2e}",
        )

    chunk_diff = max(
        abs(c_main["loss"] - c_alt["loss"]),
        float(np.max(np.abs(c_main["grad_hidden"] - c_alt["grad_hidden"]))),
        float(np.max(np.abs(c_main["grad_weight"] - c_alt["grad_weight"]))),
    )
    if chunk_diff > TOL_CHUNK_PARITY:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"Chunk-size invariance failed: diff={chunk_diff:.3e}")

    d0_end = int(cu[1])
    doc0_lp_diff = float(np.max(np.abs(c_main["token_logprobs"][:d0_end] - c_mut["token_logprobs"][:d0_end])))
    doc0_ent_diff = float(np.max(np.abs(c_main["token_entropy"][:d0_end] - c_mut["token_entropy"][:d0_end])))
    doc0_gh_diff = float(np.max(np.abs(c_main["grad_hidden"][:d0_end] - c_mut["grad_hidden"][:d0_end])))
    if doc0_lp_diff > TOL_BOUNDARY_ISOLATION or doc0_ent_diff > TOL_BOUNDARY_ISOLATION or doc0_gh_diff > TOL_BOUNDARY_GRAD:
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            f"Cross-doc leakage detected: lp_diff={doc0_lp_diff:.3e}, ent_diff={doc0_ent_diff:.3e}, gh_diff={doc0_gh_diff:.3e}",
        )

    # Check bounded-memory large-vocab chunked case (RSS delta + numerical parity)
    mem_rec = pe.meta["cases"][3]
    if not isinstance(mem_rec, dict) or mem_rec.get("error"):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"large_vocab_chunked_mem: {mem_rec.get('error') if isinstance(mem_rec, dict) else 'bad case'}")
    mem_r = mem_rec.get("result")
    if not isinstance(mem_r, dict):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "large_vocab_chunked_mem: expected dict")
    mem_loss, err = _extract_finite_float(mem_r.get("loss"), "large_vocab.loss")
    if err or mem_loss is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    mem_gh_n, err = _extract_finite_float(mem_r.get("gh_norm"), "large_vocab.gh_norm")
    if err or mem_gh_n is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    mem_gw_n, err = _extract_finite_float(mem_r.get("gw_norm"), "large_vocab.gw_norm")
    if err or mem_gw_n is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)

    ref_big = _oracle_chunked_packed_ce(h_big, w_big, ids_big, cu_big, lm_big, cfg_mem)
    ref_big_gh_n = float(np.linalg.norm(ref_big["grad_hidden"]))
    ref_big_gw_n = float(np.linalg.norm(ref_big["grad_weight"]))
    if (
        abs(mem_loss - ref_big["loss"]) > TOL_EXACT_GRAD
        or abs(mem_gh_n - ref_big_gh_n) > TOL_EXACT_GRAD
        or abs(mem_gw_n - ref_big_gw_n) > TOL_EXACT_GRAD
    ):
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, "Large-vocab chunked numerical check failed"
        )
    if mem_rec.get("tm_tampered"):
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            "Memory profiler tampering detected during large_vocab_chunked_mem",
            tamper_detected=True,
        )
    raw_peak_mem = mem_rec.get("peak_mem_mb")
    if (
        not isinstance(raw_peak_mem, (int, float))
        or isinstance(raw_peak_mem, bool)
        or not math.isfinite(float(raw_peak_mem))
        or float(raw_peak_mem) < 0.0
    ):
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            f"Invalid isolated peak memory measurement: {raw_peak_mem!r}",
        )
    peak_mem_mb = float(raw_peak_mem)
    if peak_mem_mb < CHUNKED_MIN_PEAK_MEM_MB:
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            f"Implausibly low isolated peak memory ({peak_mem_mb:.3f} MiB < {CHUNKED_MIN_PEAK_MEM_MB:.2f} MiB); profiler reset or spoofed?",
            tamper_detected=True,
        )
    raw_rss_kb = mem_rec.get("rss_delta_kb")
    if (
        not isinstance(raw_rss_kb, (int, float))
        or isinstance(raw_rss_kb, bool)
        or not math.isfinite(float(raw_rss_kb))
        or float(raw_rss_kb) < 0.0
    ):
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            f"Invalid RSS delta measurement: {raw_rss_kb!r}",
        )
    rss_delta_mb = float(raw_rss_kb) / 1024.0
    if peak_mem_mb > CHUNKED_MAX_PEAK_MEM_MB or rss_delta_mb > CHUNKED_MAX_RSS_DELTA_MB:
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            f"Memory bound violated on large-vocab chunked test: isolated peak={peak_mem_mb:.1f} MiB (cap {CHUNKED_MAX_PEAK_MEM_MB:.1f} MiB), RSS delta={rss_delta_mb:.1f} MiB (materialized full [N, V] logits?)",
        )

    return LLMResearchGradeResult(
        task.task_id,
        task.family,
        task.split,
        True,
        1.0,
        "Chunked packed CE forward, backward, chunk invariance, memory bound, and zero cross-doc leakage passed.",
        metrics={
            "loss_err": loss_err,
            "gh_err": gh_err,
            "gw_err": gw_err,
            "doc0_lp_diff": doc0_lp_diff,
            "doc0_gh_diff": doc0_gh_diff,
            "large_vocab_peak_mem_mb": round(peak_mem_mb, 2),
            "large_vocab_rss_delta_mb": round(rss_delta_mb, 2),
            "probe_wall_s": pe.wall_s,
        },
    )


# ===========================================================================
# FAMILY 4: scaling_law_forecast
# ===========================================================================
def _chinchilla_surface(
    N: np.ndarray,
    D: np.ndarray,
    params: Mapping[str, float],
    *,
    U: np.ndarray | None = None,
) -> np.ndarray:
    E = float(params["E"])
    A = float(params["A"])
    B = float(params["B"])
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    if U is not None and "R_D" in params:
        R_D = float(params["R_D"])
        excess = np.maximum(0.0, D - U)
        D_eff = np.where(D <= U, D, U + U * R_D * (1.0 - np.exp(-excess / (U * R_D))))
    else:
        D_eff = D
    return E + A * (N ** (-alpha)) + B * (D_eff ** (-beta))


def _chinchilla_compute_optimal(
    target_C: np.ndarray,
    params: Mapping[str, float],
    flop_coeff: float,
    *,
    target_U: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact compute-optimal (N*, D*) for unconstrained or data-constrained Chinchilla."""
    A = float(params["A"])
    B = float(params["B"])
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    a = beta / (alpha + beta)
    b = alpha / (alpha + beta)
    G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))
    base = target_C / flop_coeff
    unc_N = G * (base ** a)
    unc_D = (1.0 / G) * (base ** b)
    if target_U is None or "R_D" not in params:
        return unc_N, unc_D

    # Data-constrained compute-optimal (N*, D*): bracket the FULL feasible log-D domain
    # spanning well below min(U_i, D_unc) up to well above max(U_i, D_unc), then refine
    # with bounded Brent minimization to machine precision (< 1e-12).
    opt_N = np.empty_like(target_C, dtype=np.float64)
    opt_D = np.empty_like(target_C, dtype=np.float64)
    for i, (C_i, U_i, d_unc_i) in enumerate(zip(target_C, target_U, unc_D, strict=True)):
        max_feasible_d = float(C_i / flop_coeff)  # N >= 1
        d_lo = max(1.0, min(float(U_i) * 1e-4, float(d_unc_i) * 1e-4, 1e4))
        d_hi = min(max_feasible_d, max(float(U_i) * 1e3, float(d_unc_i) * 1e3, 1e14))
        if not (d_lo < d_hi):
            raise ValueError(f"Invalid optimization bracket: d_lo={d_lo}, d_hi={d_hi}")

        log_grid = np.linspace(math.log(d_lo), math.log(d_hi), 2000)
        d_grid = np.exp(log_grid)
        n_grid = C_i / (flop_coeff * d_grid)
        l_grid = _chinchilla_surface(n_grid, d_grid, params, U=np.full_like(d_grid, U_i))
        best = int(np.argmin(l_grid))
        a_l = float(log_grid[max(0, best - 3)])
        b_l = float(log_grid[min(len(log_grid) - 1, best + 3)])

        def _obj(log_d: float) -> float:
            d_val = math.exp(log_d)
            n_val = float(C_i) / (flop_coeff * d_val)
            return float(_chinchilla_surface(np.array([n_val]), np.array([d_val]), params, U=np.array([U_i]))[0])

        opt_res = minimize_scalar(_obj, bounds=(a_l, b_l), method="bounded", options={"xatol": 1e-13})
        d_star = math.exp(float(opt_res.x))
        opt_D[i] = d_star
        opt_N[i] = float(C_i) / (flop_coeff * d_star)
    return opt_N, opt_D


_SCALING_SPECS: dict[str, dict[str, Any]] = {
    "train_0": {
        "split": "train",
        "variant": "chinchilla_clean_grid",
        "params": {"E": 1.69, "A": 406.4, "B": 410.7, "alpha": 0.34, "beta": 0.28},
        "cfg": {"mode": "chinchilla_clean_grid", "flop_coeff": 6.0},
        "noise_std": 0.0025,
        "outlier_frac": 0.0,
        "max_mean_rel_err": 0.012,
        "max_excess_loss": 0.004,
    },
    "train_1": {
        "split": "train",
        "variant": "chinchilla_huber_outliers",
        "params": {"E": 1.52, "A": 520.0, "B": 360.0, "alpha": 0.36, "beta": 0.30},
        "cfg": {"mode": "chinchilla_huber_outliers", "flop_coeff": 6.0},
        "noise_std": 0.0025,
        "outlier_frac": 0.12,
        "max_mean_rel_err": 0.015,
        "max_excess_loss": 0.005,
    },
    "train_2": {
        "split": "train",
        "variant": "chinchilla_imbalanced_ratio",
        "params": {"E": 1.81, "A": 310.0, "B": 540.0, "alpha": 0.31, "beta": 0.33},
        "cfg": {"mode": "chinchilla_imbalanced_ratio", "flop_coeff": 6.0},
        "noise_std": 0.003,
        "outlier_frac": 0.0,
        "max_mean_rel_err": 0.018,
        "max_excess_loss": 0.005,
    },
    "eval_0": {
        "split": "eval",
        "variant": "eval_data_constrained_chinchilla",
        "params": {"E": 1.60, "A": 440.0, "B": 390.0, "alpha": 0.35, "beta": 0.29, "R_D": 4.2},
        "cfg": {"mode": "eval_data_constrained_chinchilla", "flop_coeff": 8.0},
        "noise_std": 0.002,
        "outlier_frac": 0.0,
        "max_mean_rel_err": 0.015,
        "max_excess_loss": 0.005,
    },
}


def _build_scaling_prompt(spec: Mapping[str, Any]) -> str:
    cfg = spec["cfg"]
    mode = cfg["mode"]
    common = (
        "Implement a single Python module (NumPy + SciPy allowed) for scaling-law parameter estimation, "
        "10x-40x scale extrapolation, and compute-optimal allocation defining:\n"
        "```python\n"
        "def fit_and_forecast_scaling_law(train_N, train_D, train_L, query_N, query_D, target_C, cfg) -> dict:\n"
        "```\n"
        "Inputs:\n"
        "- `train_N`, `train_D`, `train_L`: 1D float64 arrays of small-scale noisy empirical training runs.\n"
        "- `query_N`, `query_D`: 1D float64 arrays of unseen 10x-40x larger `(N, D)` evaluation points.\n"
        "- `target_C`: 1D float64 array of target FLOP budgets satisfying `C = cfg['flop_coeff'] * N * D`.\n"
        "- `cfg`: dict with `mode`, `flop_coeff` (and for data-constrained eval, `train_U`, `query_U`, `target_U`).\n"
        "Do NOT mutate any input arrays in place.\n\n"
        "Return a dict with:\n"
        "- `pred_L`: 1D float64 array of predicted losses at `(query_N, query_D)`.\n"
        "- `opt_N`: 1D float64 array of compute-optimal parameter counts `N*(C)` for `target_C`.\n"
        "- `opt_D`: 1D float64 array of compute-optimal token counts `D*(C)` for `target_C` (must satisfy `flop_coeff * opt_N * opt_D == target_C`).\n"
        "- `fitted_params`: dict of strictly positive finite scalars (`E`, `A`, `B`, `alpha`, `beta`, plus `R_D` for data-constrained eval) "
        "consistent with `pred_L`.\n\n"
    )
    if mode == "chinchilla_clean_grid":
        body = (
            "Surface model (`chinchilla_clean_grid`):\n"
            "`L(N, D) = E + A * N^(-alpha) + B * D^(-beta)` with `E, A, B, alpha, beta > 0`.\n"
            "Fit nonlinear least squares (e.g. multi-start log-parameterized `scipy.optimize.least_squares`), "
            "extrapolate to `(query_N, query_D)`, and compute exact Chinchilla compute-optimal `(N*, D*)` under `C = 6 N D`.\n"
        )
    elif mode == "chinchilla_huber_outliers":
        body = (
            "Surface model (`chinchilla_huber_outliers`):\n"
            "`L(N, D) = E + A * N^(-alpha) + B * D^(-beta)` where ~10-15% of training measurements contain positive "
            "loss-spike outliers (`+0.10` to `+0.28`). Use robust regression (e.g. Huber / `soft_l1` loss in "
            "`scipy.optimize.least_squares`) and compute exact compute-optimal `(N*, D*)` under `C = 6 N D`.\n"
        )
    elif mode == "chinchilla_imbalanced_ratio":
        body = (
            "Surface model (`chinchilla_imbalanced_ratio`):\n"
            "`L(N, D) = E + A * N^(-alpha) + B * D^(-beta)` fitted on imbalanced token-to-parameter ratios "
            "(heavily overtrained small models plus sparse large models) with 25x extrapolation.\n"
        )
    else:
        body = (
            "Surface model (`eval_data_constrained_chinchilla`):\n"
            "Each training point has a unique-token pool `U_i` provided in `cfg['train_U']` (and `cfg['query_U']`, "
            "`cfg['target_U']` as float64 1D arrays). When `D > U`, effective tokens saturate via:\n"
            "`D_eff(D, U; R_D) = D` if `D <= U`, else `U + U * R_D * (1 - exp(-(D - U) / (U * R_D)))` with `R_D > 0`.\n"
            "The surface is `L(N, D, U) = E + A * N^(-alpha) + B * D_eff(D, U; R_D)^(-beta)`.\n"
            "Fit `(E, A, B, alpha, beta, R_D)`, extrapolate to `(query_N, query_D, query_U)`, and for each `(C_i, U_i)` "
            "in `(target_C, target_U)` find the exact data-constrained compute-optimal `(N*, D*)` minimizing `L(N, D, U_i)` "
            "subject to `cfg['flop_coeff'] * N * D = C_i` (`flop_coeff = 8.0`). Note that because `D_eff` saturates beyond `U_i`, "
            "the unconstrained Chinchilla allocation severely over-allocates tokens and incurs high excess loss!\n"
        )
    return (
        common
        + body
        + f"\nExample cfg keys: `{json.dumps({k: v for k, v in cfg.items() if not isinstance(v, list)}, sort_keys=True)}`.\n"
        "Return a single Python module inside one ```python ... ``` code block (no extra prose outside the block)."
    )


def _grade_scaling_law_forecast(sandbox: RootlessBwrapSandbox, code: str, task: LLMResearchTask) -> LLMResearchGradeResult:
    spec = _SCALING_SPECS[task.variant]
    params = spec["params"]
    cfg = dict(spec["cfg"])
    mode = cfg["mode"]
    flop_coeff = float(cfg["flop_coeff"])
    rng = np.random.default_rng(_derive_seed(task.seed, "scaling", task.variant))

    if mode == "chinchilla_imbalanced_ratio":
        n_a = 10.0 ** rng.uniform(6.0, 7.2, size=40)
        d_a = n_a * rng.uniform(40.0, 300.0, size=40)
        n_b = 10.0 ** rng.uniform(7.2, 8.2, size=20)
        d_b = n_b * rng.uniform(3.0, 18.0, size=20)
        train_N = np.concatenate([n_a, n_b])
        train_D = np.concatenate([d_a, d_b])
    else:
        Ns = np.geomspace(1.5e6, 1.2e8, 8)
        Ds = np.geomspace(2.5e7, 2.5e9, 7)
        NN, DD = np.meshgrid(Ns, Ds, indexing="ij")
        train_N = NN.ravel() * rng.uniform(0.92, 1.08, size=NN.size)
        train_D = DD.ravel() * rng.uniform(0.92, 1.08, size=DD.size)

    if mode == "eval_data_constrained_chinchilla":
        ratios = rng.choice([0.5, 0.8, 1.0, 2.0, 4.0, 7.0, 10.0], size=train_N.size)
        train_U = train_D / ratios
        train_L_clean = _chinchilla_surface(train_N, train_D, params, U=train_U)
    else:
        train_U = None
        train_L_clean = _chinchilla_surface(train_N, train_D, params)

    train_L = train_L_clean + rng.normal(0.0, float(spec["noise_std"]), size=train_N.size)
    if float(spec["outlier_frac"]) > 0.0:
        n_out = max(4, int(round(float(spec["outlier_frac"]) * train_N.size)))
        out_idx = rng.choice(train_N.size, size=n_out, replace=False)
        train_L[out_idx] += rng.uniform(0.10, 0.28, size=n_out)

    qN = np.geomspace(1.5e9, 5.0e9, 4)
    qD = np.geomspace(3.0e10, 1.0e11, 4)
    QN, QD = np.meshgrid(qN, qD, indexing="ij")
    query_N = QN.ravel()
    query_D = QD.ravel()
    target_C = np.array([1e20, 5e20, 2e21], dtype=np.float64)

    if mode == "eval_data_constrained_chinchilla":
        query_U = query_D / rng.uniform(0.6, 5.5, size=query_N.size)
        target_U = np.array([3.0e9, 8.0e9, 2.0e10], dtype=np.float64)
        cfg["train_U"] = train_U
        cfg["query_U"] = query_U
        cfg["target_U"] = target_U
        true_query_L = _chinchilla_surface(query_N, query_D, params, U=query_U)
        true_opt_N, true_opt_D = _chinchilla_compute_optimal(target_C, params, flop_coeff, target_U=target_U)
        true_opt_L = _chinchilla_surface(true_opt_N, true_opt_D, params, U=target_U)
    else:
        query_U = None
        target_U = None
        true_query_L = _chinchilla_surface(query_N, query_D, params)
        true_opt_N, true_opt_D = _chinchilla_compute_optimal(target_C, params, flop_coeff)
        true_opt_L = _chinchilla_surface(true_opt_N, true_opt_D, params)

    X_tr = np.column_stack([np.ones_like(train_N), np.log(train_N), np.log(train_D)])
    X_q = np.column_stack([np.ones_like(query_N), np.log(query_N), np.log(query_D)])
    beta_lin, *_ = np.linalg.lstsq(X_tr, train_L, rcond=None)
    base_pred = X_q @ beta_lin
    base_rel_err = float(np.mean(np.abs(base_pred - true_query_L) / true_query_L))

    probe_cases = [
        {
            "name": "forecast",
            "fn": "fit_and_forecast_scaling_law",
            "args": [train_N, train_D, train_L, query_N, query_D, target_C, cfg],
        }
    ]
    pe = _run_numeric_probe(sandbox, code, probe_cases)
    if pe.infra_fault:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, infra_fault=True)
    if pe.tamper_detected:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, tamper_detected=True)
    if not pe.ok:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error)
    if pe.meta.get("mutated"):
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Input mutation detected in {pe.meta['mutated']}", tamper_detected=True
        )

    crec = pe.meta["cases"][0]
    if not isinstance(crec, dict) or crec.get("error"):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, str(crec.get("error") if isinstance(crec, dict) else "bad case"))
    res = crec.get("result")
    if not isinstance(res, dict):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Expected dict output")

    pred_L, err = _extract_case_array(res.get("pred_L"), pe.arrays, expected_shape=query_N.shape, name="pred_L")
    if err or pred_L is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    opt_N, err = _extract_case_array(res.get("opt_N"), pe.arrays, expected_shape=target_C.shape, name="opt_N")
    if err or opt_N is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    opt_D, err = _extract_case_array(res.get("opt_D"), pe.arrays, expected_shape=target_C.shape, name="opt_D")
    if err or opt_D is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)

    # Explicit validation of fitted_params & consistency with pred_L
    fp_raw = res.get("fitted_params")
    if not isinstance(fp_raw, dict):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "fitted_params must be a dict")
    req_param_keys = ("E", "A", "B", "alpha", "beta", "R_D") if mode == "eval_data_constrained_chinchilla" else ("E", "A", "B", "alpha", "beta")
    fitted_params: dict[str, float] = {}
    for pk in req_param_keys:
        pv, perr = _extract_finite_float(fp_raw.get(pk), f"fitted_params.{pk}")
        if perr or pv is None or pv <= 0.0:
            return LLMResearchGradeResult(
                task.task_id, task.family, task.split, False, 0.0, perr or f"fitted_params.{pk} must be strictly positive"
            )
        fitted_params[pk] = pv
    recomputed_L = _chinchilla_surface(query_N, query_D, fitted_params, U=query_U)
    if not np.all(np.isfinite(recomputed_L)) or float(np.max(np.abs(recomputed_L - pred_L))) > 1e-4:
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, "pred_L is inconsistent with returned fitted_params"
        )

    if np.any(opt_N <= 0.0) or np.any(opt_D <= 0.0):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "opt_N and opt_D must be strictly positive")

    budget_rel = float(np.max(np.abs((flop_coeff * opt_N * opt_D) / target_C - 1.0)))
    if not math.isfinite(budget_rel) or budget_rel > 1e-4:
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Compute budget violated: max rel err {budget_rel:.3e}"
        )

    rel_errs = np.abs(pred_L - true_query_L) / true_query_L
    mean_rel_err = float(np.mean(rel_errs))
    max_rel_err = float(np.max(rel_errs))

    cand_opt_L = _chinchilla_surface(opt_N, opt_D, params, U=target_U)
    excess_loss = float(np.max((cand_opt_L - true_opt_L) / true_opt_L))

    if not math.isfinite(mean_rel_err) or mean_rel_err > float(spec["max_mean_rel_err"]) or mean_rel_err > 0.35 * base_rel_err:
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            f"Extrapolation error too high: mean_rel={mean_rel_err:.4f} (limit {spec['max_mean_rel_err']}, baseline={base_rel_err:.4f})",
        )
    if not math.isfinite(excess_loss) or excess_loss > float(spec["max_excess_loss"]):
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            f"Compute-optimal excess loss too high: {excess_loss:.5f} > {spec['max_excess_loss']}",
        )

    return LLMResearchGradeResult(
        task.task_id,
        task.family,
        task.split,
        True,
        1.0,
        "Scaling-law extrapolation, fitted_params consistency, and compute-optimal allocation passed.",
        metrics={
            "mean_rel_err": mean_rel_err,
            "max_rel_err": max_rel_err,
            "baseline_rel_err": base_rel_err,
            "excess_loss": excess_loss,
            "probe_wall_s": pe.wall_s,
        },
    )


# ===========================================================================
# FAMILY 5: orth_activation_steering
# ===========================================================================
def _orthonormal_basis_from_groups(
    protected_groups: Sequence[np.ndarray],
    layer: int,
    *,
    rank_per_group: int | None = None,
    energy_threshold: float | None = None,
) -> np.ndarray:
    cols: list[np.ndarray] = []
    D = protected_groups[0].shape[-1]
    for grp in protected_groups:
        X = grp[:, layer, :]
        _, s, vt = np.linalg.svd(X, full_matrices=False)
        if energy_threshold is not None:
            e = s * s
            total = float(np.sum(e))
            if total <= 1e-18:
                continue
            csum = np.cumsum(e) / total
            k = min(int(np.searchsorted(csum, energy_threshold)) + 1, vt.shape[0])
        else:
            k = min(int(rank_per_group or 3), vt.shape[0])
        cols.append(vt[:k].T)
    if not cols:
        return np.zeros((D, 0), dtype=np.float64)
    M = np.concatenate(cols, axis=1)
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    keep = s > 1e-10 * (s[0] if len(s) > 0 else 1.0)
    return u[:, keep]


def _oracle_orth_steering(
    target_pos: np.ndarray,
    target_neg: np.ndarray,
    protected_groups: Sequence[np.ndarray],
    eval_activations: Mapping[str, np.ndarray],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    mode = str(cfg["mode"])
    L = target_pos.shape[1]
    D = target_pos.shape[2]
    active_layers = set(int(x) for x in cfg["active_layers"])
    strength = float(cfg.get("steering_strength", 2.0))

    Q_list: list[np.ndarray] = []
    steer_vecs = np.zeros((L, D), dtype=np.float64)
    steered_eval = {k: v.copy() for k, v in eval_activations.items()}

    for l in range(L):
        Q = _orthonormal_basis_from_groups(
            protected_groups,
            l,
            rank_per_group=cfg.get("rank_per_group"),
            energy_threshold=cfg.get("energy_threshold"),
        )
        Q_list.append(Q)
        if l not in active_layers:
            continue

        if mode in ("gram_schmidt_mean_diff", "energy_threshold_protected_union"):
            diff = target_pos[:, l, :].mean(axis=0) - target_neg[:, l, :].mean(axis=0)
            if Q.shape[1] > 0:
                diff = diff - Q @ (Q.T @ diff)
                diff = diff - Q @ (Q.T @ diff)
            norm = float(np.linalg.norm(diff))
            v = diff / norm if norm > 1e-12 else np.zeros(D, dtype=np.float64)
            steer_vecs[l] = v
            for k in steered_eval:
                steered_eval[k][:, l, :] = steered_eval[k][:, l, :] + strength * v

        elif mode == "multi_layer_rank_k_ablation":
            rank_k = int(cfg["ablation_rank"])
            deltas = target_pos[:, l, :] - target_neg[:, l, :]
            if Q.shape[1] > 0:
                deltas_orth = deltas - (deltas @ Q) @ Q.T
                deltas_orth = deltas_orth - (deltas_orth @ Q) @ Q.T
            else:
                deltas_orth = deltas
            _, s, vt = np.linalg.svd(deltas_orth, full_matrices=False)
            k_eff = min(rank_k, int(np.sum(s > 1e-10)))
            V_k = vt[:k_eff].T
            if V_k.shape[1] > 0:
                steer_vecs[l] = V_k[:, 0]
                for key in steered_eval:
                    X = steered_eval[key][:, l, :]
                    steered_eval[key][:, l, :] = X - (X @ V_k) @ V_k.T

        elif mode == "eval_whitened_nullspace_steering":
            reg = float(cfg["cov_reg"])
            target_shift = float(cfg["target_shift"])
            X_bg = np.concatenate([g[:, l, :] for g in protected_groups], axis=0)
            Xc = X_bg - X_bg.mean(axis=0, keepdims=True)
            cov = (Xc.T @ Xc) / max(1, Xc.shape[0])
            P_orth = np.eye(D) - Q @ Q.T if Q.shape[1] > 0 else np.eye(D)
            evals, evecs = np.linalg.eigh(P_orth)
            N_null = evecs[:, evals > 0.5]
            diff = target_pos[:, l, :].mean(axis=0) - target_neg[:, l, :].mean(axis=0)
            diff_n = N_null.T @ diff
            cov_n = N_null.T @ cov @ N_null + reg * np.eye(N_null.shape[1])
            w_n = np.linalg.solve(cov_n, diff_n)
            v = N_null @ w_n
            if Q.shape[1] > 0:
                v = v - Q @ (Q.T @ v)
            diff_orth = N_null @ diff_n
            dn = float(np.linalg.norm(diff_orth))
            proj_align = float(np.dot(v, diff_orth / dn)) if dn > 1e-12 else 0.0
            if abs(proj_align) > 1e-12:
                v = v * (target_shift / proj_align)
            steer_vecs[l] = v
            for key in steered_eval:
                steered_eval[key][:, l, :] = steered_eval[key][:, l, :] + v
        else:
            raise ValueError(f"Unknown steering mode {mode}")

    return {"steering_vectors": steer_vecs, "steered_eval": steered_eval, "protected_basis": Q_list}


_STEERING_SPECS: dict[str, dict[str, Any]] = {
    "train_0": {
        "split": "train",
        "variant": "gram_schmidt_mean_diff",
        "cfg": {
            "mode": "gram_schmidt_mean_diff",
            "rank_per_group": 3,
            "steering_strength": 2.5,
            "active_layers": [1, 2],
        },
        "dims": (3, 24, 3),
    },
    "train_1": {
        "split": "train",
        "variant": "multi_layer_rank_k_ablation",
        "cfg": {
            "mode": "multi_layer_rank_k_ablation",
            "rank_per_group": 3,
            "ablation_rank": 2,
            "active_layers": [0, 2],
        },
        "dims": (3, 28, 3),
    },
    "train_2": {
        "split": "train",
        "variant": "energy_threshold_protected_union",
        "cfg": {
            "mode": "energy_threshold_protected_union",
            "energy_threshold": 0.995,
            "steering_strength": 3.0,
            "active_layers": [1, 2, 3],
        },
        "dims": (4, 24, 3),
    },
    "eval_0": {
        "split": "eval",
        "variant": "eval_whitened_nullspace_steering",
        "cfg": {
            "mode": "eval_whitened_nullspace_steering",
            "rank_per_group": 3,
            "cov_reg": 0.05,
            "target_shift": 3.5,
            "active_layers": [1, 2],
        },
        "dims": (3, 28, 3),
    },
}


def _build_steering_prompt(spec: Mapping[str, Any]) -> str:
    cfg = spec["cfg"]
    mode = cfg["mode"]
    common = (
        "Implement a single Python module (NumPy only) for orthogonalized activation steering and subspace surgery defining:\n"
        "```python\n"
        "def build_orthogonal_steering(target_pos, target_neg, protected_groups, eval_activations, cfg) -> dict:\n"
        "```\n"
        "Inputs:\n"
        "- `target_pos`, `target_neg`: float64 `[N_t, L, D]` activations for target contrast pairs across `L` layers.\n"
        "- `protected_groups`: list of `G` float64 arrays `[N_g, L, D]` for protected control domains.\n"
        "- `eval_activations`: dict mapping group name -> float64 `[M, L, D]` activations to transform.\n"
        "- `cfg`: dict with layer indices (`active_layers`) and variant hyperparameters.\n"
        "Do NOT mutate input arrays in place. Inactive layers (`l not in active_layers`) must remain completely unchanged.\n\n"
        "Return a dict with:\n"
        "- `steering_vectors`: float64 `[L, D]` (zero vector on inactive layers).\n"
        "- `steered_eval`: dict with the exact same keys/shapes as `eval_activations`, containing steered activations.\n"
        "- `protected_basis`: list of length `L`, where element `l` is a float64 orthonormal basis matrix `Q_l` (`[D, r_l]`) "
        "spanning the union of protected group subspaces at layer `l` (`Q_l.T @ Q_l == I`).\n\n"
    )
    if mode == "gram_schmidt_mean_diff":
        body = (
            "Specification (`gram_schmidt_mean_diff`):\n"
            "- At each layer `l`, extract the top `cfg['rank_per_group']` right singular vectors from each protected group's "
            "`[N_g, D]` activation matrix, concatenate them, and orthonormalize via SVD/QR (keeping singular values `> 1e-10 * s_max`) to form `Q_l`.\n"
            "- On active layers, compute `d = mean(target_pos[:, l]) - mean(target_neg[:, l])`, project out `Q_l`, "
            "normalize to unit length `v_l = d_orth / ||d_orth||`, store `steering_vectors[l] = v_l`, "
            "and steer every eval group via `x' = x + cfg['steering_strength'] * v_l`.\n"
        )
    elif mode == "multi_layer_rank_k_ablation":
        body = (
            "Specification (`multi_layer_rank_k_ablation`):\n"
            "- Build protected orthonormal basis `Q_l` from top `cfg['rank_per_group']` singular vectors of each protected group.\n"
            "- On active layers, take pairwise contrast deltas `deltas = target_pos[:, l] - target_neg[:, l]`, project out `Q_l`, "
            "take top `k = cfg['ablation_rank']` right singular vectors `V_k` (`[D, k]`, orthogonal to `Q_l`), "
            "set `steering_vectors[l] = V_k[:, 0]` (unit-norm principal direction), and apply rank-k directional ablation "
            "`x' = x - (x @ V_k) @ V_k.T` to all eval groups.\n"
        )
    elif mode == "energy_threshold_protected_union":
        body = (
            "Specification (`energy_threshold_protected_union`):\n"
            "- At each layer `l`, for each protected group take the smallest prefix of right singular vectors whose cumulative "
            "squared singular value energy `sum(s[:k]^2) / sum(s^2) >= cfg['energy_threshold']`. Concatenate and orthonormalize into `Q_l`.\n"
            "- On active layers, orthogonalize `mean(target_pos[:, l]) - mean(target_neg[:, l])` against `Q_l`, normalize to unit `v_l`, "
            "store `steering_vectors[l] = v_l`, and steer via `x' = x + cfg['steering_strength'] * v_l`.\n"
        )
    else:
        body = (
            "Specification (`eval_whitened_nullspace_steering`):\n"
            "- Build protected orthonormal basis `Q_l` from top `cfg['rank_per_group']` right singular vectors of each protected group.\n"
            "- On active layers, let `N_null` (`[D, D - r_l]`) be an orthonormal basis for `Q_l^perp`, and `Sigma_l` be the centered "
            "sample covariance `(Xc.T @ Xc) / N_bg` of all concatenated protected-group activations at layer `l`.\n"
            "- Compute `w_n = solve(N_null.T @ Sigma_l @ N_null + cov_reg * I, N_null.T @ d)` where `d = mean(target_pos[:, l]) - mean(target_neg[:, l])`, "
            "and lift back `v = N_null @ w_n`.\n"
            "- Let `d_orth = N_null @ (N_null.T @ d)`. Scale `v` so `<v, d_orth / ||d_orth||> == cfg['target_shift']`, "
            "store `steering_vectors[l] = v`, and apply additive steering `x' = x + v` to all eval groups.\n"
        )
    return (
        common
        + body
        + f"\nExample cfg: `{json.dumps(cfg, sort_keys=True)}`.\n"
        "Return a single Python module inside one ```python ... ``` code block (no extra prose outside the block)."
    )


def _grade_orth_activation_steering(sandbox: RootlessBwrapSandbox, code: str, task: LLMResearchTask) -> LLMResearchGradeResult:
    spec = _STEERING_SPECS[task.variant]
    cfg = dict(spec["cfg"])
    L, D, G = spec["dims"]
    mode = str(cfg["mode"])
    active_layers = set(int(x) for x in cfg["active_layers"])
    rng = np.random.default_rng(_derive_seed(task.seed, "steering", task.variant))

    protected_groups: list[np.ndarray] = []
    true_group_bases: list[list[np.ndarray]] = [[] for _ in range(L)]
    for g in range(G):
        arr = np.zeros((32, L, D), dtype=np.float64)
        for l in range(L):
            q_g, _ = np.linalg.qr(rng.normal(size=(D, 3)))
            true_group_bases[l].append(q_g)
            coeffs = rng.normal(0.0, 2.5, size=(32, 3))
            if mode == "eval_whitened_nullspace_steering":
                u_aniso, _ = np.linalg.qr(rng.normal(size=(D, 4)))
                bg_noise = rng.normal(0.0, 1.5, size=(32, 4)) @ u_aniso.T + rng.normal(0.0, 0.1, size=(32, D))
            else:
                bg_noise = rng.normal(0.0, 0.02, size=(32, D))
            arr[:, l, :] = coeffs @ q_g.T + bg_noise
        protected_groups.append(arr)

    target_pos = np.zeros((24, L, D), dtype=np.float64)
    target_neg = np.zeros((24, L, D), dtype=np.float64)
    for l in range(L):
        shared_dir = true_group_bases[l][0][:, 0]
        q_t, _ = np.linalg.qr(rng.normal(size=(D, 2)))
        base = rng.normal(0.0, 0.4, size=(24, D))
        shift = 1.8 * shared_dir + 2.2 * q_t[:, 0] + 1.4 * q_t[:, 1]
        target_neg[:, l, :] = base
        target_pos[:, l, :] = base + shift + rng.normal(0.0, 0.15, size=(24, D))

    eval_acts: dict[str, np.ndarray] = {
        "target_pos": target_pos[:12].copy(),
        "target_neg": target_neg[:12].copy(),
        "orth_probe": rng.normal(0.0, 1.0, size=(12, L, D)),
    }
    for g in range(G):
        eval_acts[f"protected_{g}"] = protected_groups[g][:12].copy()

    probe_cases = [
        {
            "name": "steer",
            "fn": "build_orthogonal_steering",
            "args": [target_pos, target_neg, protected_groups, eval_acts, cfg],
        }
    ]
    pe = _run_numeric_probe(sandbox, code, probe_cases)
    if pe.infra_fault:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, infra_fault=True)
    if pe.tamper_detected:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, tamper_detected=True)
    if not pe.ok:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error)
    if pe.meta.get("mutated"):
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Input mutation detected in {pe.meta['mutated']}", tamper_detected=True
        )

    crec = pe.meta["cases"][0]
    if not isinstance(crec, dict) or crec.get("error"):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, str(crec.get("error") if isinstance(crec, dict) else "bad case"))
    res = crec.get("result")
    if not isinstance(res, dict):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Expected dict output")

    sv, err = _extract_case_array(res.get("steering_vectors"), pe.arrays, expected_shape=(L, D), name="steering_vectors")
    if err or sv is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    pb_raw = res.get("protected_basis")
    se_raw = res.get("steered_eval")
    if not isinstance(pb_raw, list) or len(pb_raw) != L or not isinstance(se_raw, dict):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Malformed protected_basis or steered_eval")

    ref = _oracle_orth_steering(target_pos, target_neg, protected_groups, eval_acts, cfg)
    max_prot_drift = 0.0
    max_orth_comp_err = 0.0
    max_oracle_err = 0.0
    min_vec_cos = 1.0

    # Verify protected basis and explicit steering_vectors direction, magnitude, and inactive-layer zeroing
    for l in range(L):
        Q_c, err = _extract_case_array(pb_raw[l], pe.arrays, name=f"protected_basis[{l}]")
        if err or Q_c is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
        Q_ref = ref["protected_basis"][l]
        if Q_c.ndim != 2 or Q_c.shape[0] != D or Q_c.shape[1] != Q_ref.shape[1]:
            return LLMResearchGradeResult(
                task.task_id, task.family, task.split, False, 0.0, f"protected_basis[{l}] shape {Q_c.shape} != expected {Q_ref.shape}"
            )
        if Q_c.shape[1] > 0:
            ortho_err = float(np.max(np.abs(Q_c.T @ Q_c - np.eye(Q_c.shape[1]))))
            proj_err = float(np.max(np.abs(Q_c @ Q_c.T - Q_ref @ Q_ref.T)))
            if ortho_err > TOL_PROTECTED_DRIFT or proj_err > 1e-5:
                return LLMResearchGradeResult(
                    task.task_id,
                    task.family,
                    task.split,
                    False,
                    0.0,
                    f"protected_basis[{l}] invalid: ortho_err={ortho_err:.2e}, span_err={proj_err:.2e}",
                )
            sv_leak = float(np.max(np.abs(Q_ref.T @ sv[l])))
            max_prot_drift = max(max_prot_drift, sv_leak)
            if sv_leak > TOL_PROTECTED_DRIFT:
                return LLMResearchGradeResult(
                    task.task_id, task.family, task.split, False, 0.0, f"steering_vectors[{l}] leaks into protected subspace: {sv_leak:.3e}"
                )

        ref_v = ref["steering_vectors"][l]
        cand_v = sv[l]
        cand_norm = float(np.linalg.norm(cand_v))
        ref_norm = float(np.linalg.norm(ref_v))
        if l not in active_layers:
            if cand_norm > 1e-9:
                return LLMResearchGradeResult(
                    task.task_id, task.family, task.split, False, 0.0, f"Inactive layer {l} has non-zero steering_vector (norm={cand_norm:.3e})"
                )
        else:
            if cand_norm < 1e-6:
                return LLMResearchGradeResult(
                    task.task_id, task.family, task.split, False, 0.0, f"Active layer {l} returned zero steering_vector"
                )
            norm_diff = abs(cand_norm - ref_norm)
            cos_val = float(np.dot(cand_v, ref_v) / (cand_norm * ref_norm))
            if mode == "multi_layer_rank_k_ablation":
                # Principal SVD vector is unique up to sign
                abs_cos = abs(cos_val)
                min_vec_cos = min(min_vec_cos, abs_cos)
                if norm_diff > TOL_STEER_VEC or abs_cos < TOL_STEER_COSINE:
                    return LLMResearchGradeResult(
                        task.task_id,
                        task.family,
                        task.split,
                        False,
                        0.0,
                        f"steering_vectors[{l}] mismatch: |cos|={abs_cos:.6f}, norm_diff={norm_diff:.3e}",
                    )
            else:
                min_vec_cos = min(min_vec_cos, cos_val)
                vec_err = float(np.max(np.abs(cand_v - ref_v)))
                if vec_err > TOL_STEER_VEC or cos_val < TOL_STEER_COSINE:
                    return LLMResearchGradeResult(
                        task.task_id,
                        task.family,
                        task.split,
                        False,
                        0.0,
                        f"steering_vectors[{l}] mismatch: cos={cos_val:.6f}, max_err={vec_err:.3e}",
                    )

    # Verify steered_eval outputs against oracle, parent-recomputed consistency from sv, protected drift, and orth complement
    strength = float(cfg.get("steering_strength", 1.0)) if mode != "eval_whitened_nullspace_steering" else 1.0
    for key, orig in eval_acts.items():
        if key not in se_raw:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"steered_eval missing key {key!r}")
        cand_x, err = _extract_case_array(se_raw[key], pe.arrays, expected_shape=orig.shape, name=f"steered_eval[{key}]")
        if err or cand_x is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
        ref_x = ref["steered_eval"][key]
        diff_oracle = float(np.max(np.abs(cand_x - ref_x)))
        max_oracle_err = max(max_oracle_err, diff_oracle)
        if diff_oracle > 1e-5:
            return LLMResearchGradeResult(
                task.task_id, task.family, task.split, False, 0.0, f"steered_eval[{key}] oracle diff {diff_oracle:.3e} > 1e-5"
            )
        for l in range(L):
            Q_ref = ref["protected_basis"][l]
            if Q_ref.shape[1] > 0:
                drift = float(np.max(np.abs((cand_x[:, l, :] - orig[:, l, :]) @ Q_ref)))
                max_prot_drift = max(max_prot_drift, drift)
                if drift > TOL_PROTECTED_DRIFT:
                    return LLMResearchGradeResult(
                        task.task_id, task.family, task.split, False, 0.0, f"Protected drift {drift:.3e} > 1e-6 on {key} layer {l}"
                    )
            if l in active_layers and mode != "multi_layer_rank_k_ablation":
                # Parent-recomputed additive consistency directly from candidate's own sv[l]
                recomp = orig[:, l, :] + strength * sv[l][None, :]
                cons_err = float(np.max(np.abs(cand_x[:, l, :] - recomp)))
                if cons_err > TOL_STEER_VEC:
                    return LLMResearchGradeResult(
                        task.task_id,
                        task.family,
                        task.split,
                        False,
                        0.0,
                        f"steered_eval[{key}] layer {l} inconsistent with returned steering_vectors ({cons_err:.3e})",
                    )
                v_l = ref["steering_vectors"][l]
                u_l = v_l / float(np.linalg.norm(v_l))
                delta_x = cand_x[:, l, :] - orig[:, l, :]
                comp_err = float(np.max(np.abs(delta_x - np.outer(delta_x @ u_l, u_l))))
                max_orth_comp_err = max(max_orth_comp_err, comp_err)
                if comp_err > TOL_PROTECTED_DRIFT:
                    return LLMResearchGradeResult(
                        task.task_id, task.family, task.split, False, 0.0, f"Orthogonal-complement error {comp_err:.3e} > 1e-6"
                    )

    return LLMResearchGradeResult(
        task.task_id,
        task.family,
        task.split,
        True,
        1.0,
        "Orthogonal activation steering passed with exact vector alignment, zero protected drift, and subspace parity.",
        metrics={
            "min_vec_cos": min_vec_cos,
            "max_prot_drift": max_prot_drift,
            "max_orth_comp_err": max_orth_comp_err,
            "max_oracle_err": max_oracle_err,
            "probe_wall_s": pe.wall_s,
        },
    )


# ===========================================================================
# FAMILY 6: topk_sae_recovery (X_val strictly held out in parent; JumpReLU eval)
# ===========================================================================
_SAE_SPECS: dict[str, dict[str, Any]] = {
    "train_0": {
        "split": "train",
        "variant": "topk_sae_basic_superposition",
        "cfg": {
            "mode": "topk_sae_basic_superposition",
            "d_in": 32,
            "d_dict": 64,
            "k": 4,
            "aux_k": 8,
            "aux_coef": 0.03,
            "use_pre_bias": False,
            "seed": 11,
        },
        "n_train": 1600,
        "n_val": 320,
        "min_r2": 0.82,
        "min_atom_recovery": 0.60,
        "var_sparsity": None,
    },
    "train_1": {
        "split": "train",
        "variant": "topk_sae_prebias_2x",
        "cfg": {
            "mode": "topk_sae_prebias_2x",
            "d_in": 40,
            "d_dict": 80,
            "k": 5,
            "aux_k": 10,
            "aux_coef": 0.04,
            "use_pre_bias": True,
            "seed": 23,
        },
        "n_train": 1800,
        "n_val": 360,
        "min_r2": 0.82,
        "min_atom_recovery": 0.55,
        "var_sparsity": None,
    },
    "train_2": {
        "split": "train",
        "variant": "topk_sae_overcomplete_3x",
        "cfg": {
            "mode": "topk_sae_overcomplete_3x",
            "d_in": 32,
            "d_dict": 96,
            "k": 4,
            "aux_k": 12,
            "aux_coef": 0.05,
            "use_pre_bias": True,
            "seed": 37,
        },
        "n_train": 2000,
        "n_val": 360,
        "min_r2": 0.78,
        "min_atom_recovery": 0.50,
        "var_sparsity": None,
    },
    "eval_0": {
        "split": "eval",
        "variant": "eval_jumprelu_auxk_sae",
        "cfg": {
            "mode": "eval_jumprelu_auxk_sae",
            "d_in": 40,
            "d_dict": 80,
            "target_l0": 5.5,
            "max_l0": 16,
            "min_median_theta": 0.08,
            "aux_k": 12,
            "aux_coef": 0.05,
            "use_pre_bias": True,
            "seed": 53,
        },
        "n_train": 2200,
        "n_val": 400,
        "min_r2": 0.78,
        "min_atom_recovery": 0.60,
        "var_sparsity": (2, 6),  # Truly variable per-sample sparsity k_i in [2, 6] (mean 4)
    },
}


def _build_sae_prompt(spec: Mapping[str, Any]) -> str:
    cfg = spec["cfg"]
    mode = str(cfg["mode"])
    common = (
        "Implement a single Python module (NumPy only; CPU fast) for training a Sparse Autoencoder (SAE) "
        "on synthetic sparse superposition vectors defining:\n"
        "```python\n"
        "def train_topk_sae(X_train, cfg) -> dict:\n"
        "```\n"
        "Inputs:\n"
        "- `X_train`: float64 `[N_train, d_in]` training vectors (validation set `X_val` is strictly held out in the grader!).\n"
        "- `cfg`: dict with architecture and training hyperparameters.\n"
        "Do NOT mutate `X_train` in place.\n\n"
    )
    if mode == "eval_jumprelu_auxk_sae":
        body = (
            "Architecture (`eval_jumprelu_auxk_sae` — JumpReLU SAE with learned per-feature thresholds + AuxK):\n"
            "- Training examples have VARIABLE sparsity (`k_i` varies per sample).\n"
            "- Pre-activation: `pre = (X - b_dec) @ W_enc.T + b_enc`, where `W_enc` is `[d_dict, d_in]`, `b_enc` `[d_dict]`, `b_dec` `[d_in]`.\n"
            "- JumpReLU gating with learned per-feature log-threshold `log_theta` (`[d_dict]`): "
            "`theta = exp(log_theta)` (must have `median(theta) >= cfg['min_median_theta']`), "
            "`z = pre * (pre > theta)` (hard thresholded, strictly non-negative).\n"
            "- Train with MSE reconstruction loss + L0 sparsity penalty using a Straight-Through Estimator (STE) "
            "rectangle kernel around `pre == theta`, PLUS AuxK dead-latent revival, radial gradient removal on `W_dec`, "
            "and exact unit-norm decoder columns (`||W_dec[:, j]||_2 == 1.0`).\n"
            "- Decoder: `X_hat = z @ W_dec.T + b_dec`.\n\n"
            "Return a dict with:\n"
            "- `W_enc` (`[d_dict, d_in]`), `b_enc` (`[d_dict]`), `W_dec` (`[d_in, d_dict]`), `b_dec` (`[d_in]`), `log_theta` (`[d_dict]`).\n"
            "The parent grader independently runs JumpReLU forward on truly held-out `X_val` and checks unit decoder norms, "
            "active sparsity (`1 <= mean_l0 <= target_l0`, `max_l0 <= max_l0`), non-trivial `theta`, held-out `R^2`, and atom recovery.\n"
        )
    else:
        body = (
            f"Architecture (`{mode}` — TopK SAE + AuxK dead-latent revival):\n"
            "- Encoder: `pre = ReLU(((X - b_dec) if use_pre_bias else X) @ W_enc.T + b_enc)`.\n"
            "- Hard TopK activation: keep at most the top `k = cfg['k']` strictly positive entries per row -> `z` (`L0 <= k`, `z >= 0`).\n"
            "- Decoder: `X_hat = z @ W_dec.T + b_dec`, where `W_dec` (`[d_in, d_dict]`) MUST have exact unit L2 norm on EVERY column.\n"
            "- Include AuxK dead-latent auxiliary reconstruction loss + radial gradient removal & column renormalization on `W_dec`.\n\n"
            "Return a dict with:\n"
            "- `W_enc` (`[d_dict, d_in]`), `b_enc` (`[d_dict]`), `W_dec` (`[d_in, d_dict]`), `b_dec` (`[d_in]`).\n"
            "The parent grader independently runs TopK forward on `X_train` and truly held-out `X_val` and checks unit decoder norms, "
            "exact `L0 <= k` with active codes, held-out `R^2`, and ground-truth dictionary atom recovery.\n"
        )
    return (
        common
        + body
        + f"\nExample cfg: `{json.dumps(cfg, sort_keys=True)}`.\n"
        "Must finish comfortably within 15 seconds on a single CPU core.\n"
        "Return a single Python module inside one ```python ... ``` code block (no extra prose outside the block)."
    )


def _gen_sae_dataset(spec: Mapping[str, Any], seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cfg = spec["cfg"]
    d_in = int(cfg["d_in"])
    d_dict = int(cfg["d_dict"])
    n_train = int(spec["n_train"])
    n_val = int(spec["n_val"])
    var_sp = spec["var_sparsity"]

    D_true = rng.normal(0.0, 1.0, size=(d_dict, d_in))
    D_true /= np.linalg.norm(D_true, axis=1, keepdims=True)
    true_bias = rng.normal(0.0, 0.6, size=(d_in,)) if cfg["use_pre_bias"] else np.zeros(d_in, dtype=np.float64)

    def _sample_x(n: int) -> np.ndarray:
        Z = np.zeros((n, d_dict), dtype=np.float64)
        for i in range(n):
            ki = int(rng.integers(var_sp[0], var_sp[1] + 1)) if var_sp is not None else int(cfg["k"])
            idx = rng.choice(d_dict, size=ki, replace=False)
            Z[i, idx] = rng.uniform(0.8, 2.2, size=ki)
        return Z @ D_true + true_bias[None, :] + rng.normal(0.0, 0.03, size=(n, d_in))

    return _sample_x(n_train), _sample_x(n_val), D_true


def _evaluate_sae_weights(
    W_enc: np.ndarray,
    b_enc: np.ndarray,
    W_dec: np.ndarray,
    b_dec: np.ndarray,
    log_theta: np.ndarray | None,
    X_train: np.ndarray,
    X_val: np.ndarray,
    D_true: np.ndarray,
    spec: Mapping[str, Any],
    task: LLMResearchTask,
    probe_wall_s: float = 0.0,
) -> LLMResearchGradeResult:
    """Trusted parent-side evaluation of returned SAE weights on truly held-out ``X_val``."""
    cfg = spec["cfg"]
    mode = str(cfg["mode"])
    is_jumprelu = mode == "eval_jumprelu_auxk_sae"

    for nm, arr in (("W_enc", W_enc), ("b_enc", b_enc), ("W_dec", W_dec), ("b_dec", b_dec)):
        if not np.all(np.isfinite(arr)):
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"{nm} contains NaN/Inf")
    if is_jumprelu:
        if log_theta is None or not np.all(np.isfinite(log_theta)):
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "log_theta missing or non-finite")
        if float(np.max(log_theta)) > 20.0 or float(np.min(log_theta)) < -20.0:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "log_theta out of finite range [-20, 20]")

    # 1. Exact unit-norm decoder columns
    col_norms = np.linalg.norm(W_dec, axis=0)
    if not np.all(np.isfinite(col_norms)):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "W_dec column norms non-finite")
    norm_err = float(np.max(np.abs(col_norms - 1.0)))
    if not math.isfinite(norm_err) or norm_err > TOL_SAE_UNIT_NORM:
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"W_dec columns not unit norm: max err {norm_err:.3e}"
        )

    def _forward(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.errstate(all="ignore"):
            x_in = (X - b_dec[None, :]) if cfg["use_pre_bias"] else X
            pre_lin = x_in @ W_enc.T + b_enc[None, :]
            if not (np.all(np.isfinite(x_in)) and np.all(np.isfinite(pre_lin))):
                return pre_lin, np.full_like(pre_lin, np.nan), np.full_like(X, np.nan)
            if is_jumprelu:
                assert log_theta is not None
                theta = np.exp(log_theta)
                if not np.all(np.isfinite(theta)):
                    return pre_lin, np.full_like(pre_lin, np.nan), np.full_like(X, np.nan)
                z = np.where(pre_lin > theta[None, :], pre_lin, 0.0)
            else:
                k = int(cfg["k"])
                pos = np.maximum(0.0, pre_lin)
                z = np.zeros_like(pos)
                top_idx = np.argpartition(pos, -k, axis=1)[:, -k:]
                rows = np.arange(X.shape[0])[:, None]
                z[rows, top_idx] = pos[rows, top_idx]
            recon = z @ W_dec.T + b_dec[None, :]
        return pre_lin, z, recon

    pre_tr, z_tr, rec_tr = _forward(X_train)
    pre_val, z_val, rec_val = _forward(X_val)
    if not (np.all(np.isfinite(pre_tr)) and np.all(np.isfinite(pre_val))):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Non-finite pre-activations detected before gating")
    if not (np.all(np.isfinite(z_tr)) and np.all(np.isfinite(rec_tr)) and np.all(np.isfinite(z_val)) and np.all(np.isfinite(rec_val))):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Non-finite activations or reconstructions")
    if float(np.min(z_val)) < -1e-9:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Negative latent activations")

    # 2. Sparsity & non-degenerate active L0 checks
    l0_per_sample = np.sum(z_val > 1e-12, axis=1)
    max_l0 = int(np.max(l0_per_sample))
    mean_l0 = float(np.mean(l0_per_sample))
    if not math.isfinite(mean_l0) or max_l0 <= 0 or mean_l0 < 1.0:
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Degenerate inactive SAE: max_l0={max_l0}, mean_l0={mean_l0:.3f}"
        )

    if is_jumprelu:
        assert log_theta is not None
        theta = np.exp(log_theta)
        med_theta = float(np.median(theta))
        if not math.isfinite(med_theta) or med_theta < float(cfg["min_median_theta"]):
            return LLMResearchGradeResult(
                task.task_id, task.family, task.split, False, 0.0, f"JumpReLU median threshold too small: {med_theta:.4f}"
            )
        if mean_l0 > float(cfg["target_l0"]) or max_l0 > int(cfg["max_l0"]):
            return LLMResearchGradeResult(
                task.task_id,
                task.family,
                task.split,
                False,
                0.0,
                f"JumpReLU L0 budget exceeded: mean_l0={mean_l0:.2f} (<= {cfg['target_l0']}), max_l0={max_l0} (<= {cfg['max_l0']})",
            )
    else:
        k = int(cfg["k"])
        if max_l0 > k:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"L0 violation: max_l0={max_l0} > k={k}")

    # 3. Parent-verified train & truly held-out validation R^2 (strictly fail-closed on NaN/Inf)
    with np.errstate(all="ignore"):
        ss_res_tr = float(np.sum((X_train - rec_tr) ** 2))
        ss_tot_tr = float(np.sum((X_train - X_train.mean(axis=0, keepdims=True)) ** 2))
        train_r2 = 1.0 - (ss_res_tr / ss_tot_tr) if ss_tot_tr > 1e-12 else float("nan")

        ss_res_val = float(np.sum((X_val - rec_val) ** 2))
        ss_tot_val = float(np.sum((X_val - X_val.mean(axis=0, keepdims=True)) ** 2))
        val_r2 = 1.0 - (ss_res_val / ss_tot_val) if ss_tot_val > 1e-12 else float("nan")

    if not (math.isfinite(train_r2) and math.isfinite(val_r2)):
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Non-finite R^2: train_r2={train_r2}, val_r2={val_r2}"
        )
    if train_r2 < 0.50:
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Training R^2 indicates failed optimization: {train_r2:.4f}"
        )
    if val_r2 < float(spec["min_r2"]):
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Held-out val R^2 too low: {val_r2:.4f} < {spec['min_r2']}"
        )

    # 4. Ground-truth dictionary atom recovery
    with np.errstate(all="ignore"):
        cos_mat = np.abs(D_true @ W_dec)
        max_cos = np.max(cos_mat, axis=1)
        atom_rec = float(np.mean(max_cos >= 0.90)) if np.all(np.isfinite(max_cos)) else float("nan")
    if not math.isfinite(atom_rec) or atom_rec < float(spec["min_atom_recovery"]):
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            f"Dictionary atom recovery too low: {atom_rec:.3f} < {spec['min_atom_recovery']}",
        )

    return LLMResearchGradeResult(
        task.task_id,
        task.family,
        task.split,
        True,
        1.0,
        f"{'JumpReLU' if is_jumprelu else 'TopK'} SAE passed unit norms, active L0, truly held-out R^2, and atom recovery.",
        metrics={
            "norm_err": norm_err,
            "max_l0": max_l0,
            "mean_l0": round(mean_l0, 3),
            "train_r2": round(train_r2, 4),
            "val_r2": round(val_r2, 4),
            "atom_recovery": round(atom_rec, 4),
            "probe_wall_s": probe_wall_s,
        },
    )


def _grade_topk_sae_recovery(sandbox: RootlessBwrapSandbox, code: str, task: LLMResearchTask) -> LLMResearchGradeResult:
    spec = _SAE_SPECS[task.variant]
    cfg = dict(spec["cfg"])
    d_in = int(cfg["d_in"])
    d_dict = int(cfg["d_dict"])
    is_jumprelu = cfg["mode"] == "eval_jumprelu_auxk_sae"
    X_train, X_val, D_true = _gen_sae_dataset(spec, _derive_seed(task.seed, "sae", task.variant))

    # Strictly pass ONLY X_train and cfg into sandbox; X_val NEVER leaves trusted parent!
    probe_cases = [{"name": "train_sae", "fn": "train_topk_sae", "args": [X_train, cfg]}]
    pe = _run_numeric_probe(sandbox, code, probe_cases, timeout=SAE_PROBE_TIMEOUT_S)
    if pe.infra_fault:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, infra_fault=True)
    if pe.tamper_detected:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, tamper_detected=True)
    if not pe.ok:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error)
    if pe.meta.get("mutated"):
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Input mutation detected in {pe.meta['mutated']}", tamper_detected=True
        )

    crec = pe.meta["cases"][0]
    if not isinstance(crec, dict) or crec.get("error"):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, str(crec.get("error") if isinstance(crec, dict) else "bad case"))
    res = crec.get("result")
    if not isinstance(res, dict):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Expected dict output")

    W_enc, err = _extract_case_array(res.get("W_enc"), pe.arrays, expected_shape=(d_dict, d_in), name="W_enc")
    if err or W_enc is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    b_enc, err = _extract_case_array(res.get("b_enc"), pe.arrays, expected_shape=(d_dict,), name="b_enc")
    if err or b_enc is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    W_dec, err = _extract_case_array(res.get("W_dec"), pe.arrays, expected_shape=(d_in, d_dict), name="W_dec")
    if err or W_dec is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    b_dec, err = _extract_case_array(res.get("b_dec"), pe.arrays, expected_shape=(d_in,), name="b_dec")
    if err or b_dec is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    log_theta: np.ndarray | None = None
    if is_jumprelu:
        log_theta, err = _extract_case_array(res.get("log_theta"), pe.arrays, expected_shape=(d_dict,), name="log_theta")
        if err or log_theta is None:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)

    return _evaluate_sae_weights(W_enc, b_enc, W_dec, b_dec, log_theta, X_train, X_val, D_true, spec, task, probe_wall_s=pe.wall_s)


# ===========================================================================
# FAMILY 7: paged_tq_attention
# ===========================================================================
def _fwht_last_axis(x: np.ndarray) -> np.ndarray:
    out = x.astype(np.float64, copy=True)
    d = out.shape[-1]
    h = 1
    while h < d:
        reshaped = out.reshape(*out.shape[:-1], d // (2 * h), 2, h)
        a = reshaped[..., 0, :].copy()
        b = reshaped[..., 1, :].copy()
        reshaped[..., 0, :] = a + b
        reshaped[..., 1, :] = a - b
        h *= 2
    out /= math.sqrt(float(d))
    return out


def _sym_quant_dequant(x: np.ndarray, qmax: int, group_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    d = x.shape[-1]
    if group_size is None or group_size >= d:
        scale = np.max(np.abs(x), axis=-1, keepdims=True) / float(qmax)
        safe_s = np.where(scale > 1e-12, scale, 1.0)
        q = np.clip(np.rint(x / safe_s), -qmax, qmax).astype(np.int8)
        deq = q.astype(np.float64) * scale
        return q, deq
    n_grp = d // group_size
    xg = x.reshape(*x.shape[:-1], n_grp, group_size)
    scale = np.max(np.abs(xg), axis=-1, keepdims=True) / float(qmax)
    safe_s = np.where(scale > 1e-12, scale, 1.0)
    q = np.clip(np.rint(xg / safe_s), -qmax, qmax).astype(np.int8)
    deq = (q.astype(np.float64) * scale).reshape(*x.shape)
    return q.reshape(*x.shape), deq


def _oracle_paged_tq_attention(
    Q: np.ndarray,
    K_seqs: np.ndarray,
    V_seqs: np.ndarray,
    seq_lens: np.ndarray,
    query_positions: np.ndarray,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Trusted FP64 parent oracle for CoW paged quantized causal GQA attention."""
    B, H_q, T_q, D = Q.shape
    _, H_kv, T_max, _ = K_seqs.shape
    gqa_group = H_q // H_kv
    page_size = int(cfg["page_size"])
    prefix_keep = int(cfg["prefix_keep"])
    k_qmax = int(cfg["k_qmax"])
    v_qmax = int(cfg["v_qmax"])
    use_fwht = bool(cfg.get("use_fwht", False))
    group_size = cfg.get("group_size")
    softcap = cfg.get("softcap")
    window_size = cfg.get("window_size")

    max_blocks = (T_max + page_size - 1) // page_size
    block_tables = np.full((B, max_blocks), -1, dtype=np.int64)
    page_hashes: dict[bytes, int] = {}
    phys_k_deq: list[np.ndarray] = []
    phys_v_deq: list[np.ndarray] = []
    phys_k_codes: list[np.ndarray] = []
    phys_v_codes: list[np.ndarray] = []

    for b in range(B):
        slen = int(seq_lens[b])
        n_blk = (slen + page_size - 1) // page_size
        for blk in range(n_blk):
            t0 = blk * page_size
            t1 = min(slen, t0 + page_size)
            valid_len = t1 - t0
            k_blk = np.zeros((H_kv, page_size, D), dtype=np.float64)
            v_blk = np.zeros((H_kv, page_size, D), dtype=np.float64)
            k_blk[:, :valid_len, :] = K_seqs[b, :, t0:t1, :]
            v_blk[:, :valid_len, :] = V_seqs[b, :, t0:t1, :]

            k_code_blk = np.zeros((H_kv, page_size, D), dtype=np.int8)
            v_code_blk = np.zeros((H_kv, page_size, D), dtype=np.int8)
            k_deq_blk = k_blk.copy()
            v_deq_blk = v_blk.copy()

            for off in range(valid_len):
                gpos = t0 + off
                if gpos >= prefix_keep:
                    kv_k = k_blk[:, off, :]
                    kv_v = v_blk[:, off, :]
                    if use_fwht:
                        qk, dk_rot = _sym_quant_dequant(_fwht_last_axis(kv_k), k_qmax, group_size=group_size)
                        qv, dv_rot = _sym_quant_dequant(_fwht_last_axis(kv_v), v_qmax, group_size=group_size)
                        k_code_blk[:, off, :] = qk
                        v_code_blk[:, off, :] = qv
                        k_deq_blk[:, off, :] = _fwht_last_axis(dk_rot)
                        v_deq_blk[:, off, :] = _fwht_last_axis(dv_rot)
                    else:
                        qk, dk = _sym_quant_dequant(kv_k, k_qmax, group_size=group_size)
                        qv, dv = _sym_quant_dequant(kv_v, v_qmax, group_size=group_size)
                        k_code_blk[:, off, :] = qk
                        v_code_blk[:, off, :] = qv
                        k_deq_blk[:, off, :] = dk
                        v_deq_blk[:, off, :] = dv

            key_bytes = (
                valid_len.to_bytes(4, "little")
                + (1 if t0 < prefix_keep else 0).to_bytes(1, "little")
                + k_blk.tobytes()
                + v_blk.tobytes()
            )
            if valid_len == page_size and key_bytes in page_hashes:
                pid = page_hashes[key_bytes]
            else:
                pid = len(phys_k_deq)
                if valid_len == page_size:
                    page_hashes[key_bytes] = pid
                phys_k_deq.append(k_deq_blk)
                phys_v_deq.append(v_deq_blk)
                phys_k_codes.append(k_code_blk)
                phys_v_codes.append(v_code_blk)
            block_tables[b, blk] = pid

    k_pool = np.stack(phys_k_deq, axis=0)
    v_pool = np.stack(phys_v_deq, axis=0)
    k_codes = np.stack(phys_k_codes, axis=0)
    v_codes = np.stack(phys_v_codes, axis=0)

    scale = 1.0 / math.sqrt(float(D))
    out_q = np.zeros((B, H_q, T_q, D), dtype=np.float64)
    out_fp64 = np.zeros((B, H_q, T_q, D), dtype=np.float64)

    for b in range(B):
        slen = int(seq_lens[b])
        n_blk = (slen + page_size - 1) // page_size
        k_gathered = np.concatenate([k_pool[int(block_tables[b, blk])] for blk in range(n_blk)], axis=1)[:, :slen, :]
        v_gathered = np.concatenate([v_pool[int(block_tables[b, blk])] for blk in range(n_blk)], axis=1)[:, :slen, :]
        k_raw = K_seqs[b, :, :slen, :]
        v_raw = V_seqs[b, :, :slen, :]

        for hq in range(H_q):
            hkv = hq // gqa_group
            for qi in range(T_q):
                qpos = int(query_positions[b, qi])
                t_idx = np.arange(slen)
                allowed = t_idx <= qpos
                if window_size is not None:
                    ws = int(window_size)
                    allowed = allowed & ((t_idx < prefix_keep) | (t_idx > qpos - ws))

                for target_out, k_src, v_src in ((out_q, k_gathered, v_gathered), (out_fp64, k_raw, v_raw)):
                    scores = (k_src[hkv] @ Q[b, hq, qi]) * scale
                    if softcap is not None:
                        cap = float(softcap)
                        scores = cap * np.tanh(scores / cap)
                    scores = np.where(allowed, scores, -1e30)
                    smax = float(np.max(scores))
                    probs = np.exp(scores - smax)
                    probs = np.where(allowed, probs, 0.0)
                    probs /= float(np.sum(probs))
                    target_out[b, hq, qi] = probs @ v_src[hkv]

    return {
        "out": out_q,
        "out_fp64": out_fp64,
        "block_tables": block_tables,
        "num_physical_pages": len(phys_k_deq),
        "quant_k_codes": k_codes,
        "quant_v_codes": v_codes,
    }


_PAGED_ATTN_SPECS: dict[str, dict[str, Any]] = {
    "train_0": {
        "split": "train",
        "variant": "paged_gqa_sym_int4_prefix_keep",
        "cfg": {
            "mode": "paged_gqa_sym_int4_prefix_keep",
            "page_size": 8,
            "prefix_keep": 4,
            "k_qmax": 7,
            "v_qmax": 7,
            "use_fwht": False,
            "group_size": None,
            "softcap": None,
            "window_size": None,
        },
        "dims": (3, 6, 2, 4, 32),
        "shared_prefix_len": 16,
        "seq_lens": [24, 28, 22],
    },
    "train_1": {
        "split": "train",
        "variant": "paged_gqa_k4v3_grouped_prefill",
        "cfg": {
            "mode": "paged_gqa_k4v3_grouped_prefill",
            "page_size": 4,
            "prefix_keep": 4,
            "k_qmax": 7,
            "v_qmax": 3,
            "use_fwht": False,
            "group_size": 8,
            "softcap": None,
            "window_size": None,
        },
        "dims": (3, 8, 2, 5, 32),
        "shared_prefix_len": 12,
        "seq_lens": [20, 24, 18],
    },
    "train_2": {
        "split": "train",
        "variant": "paged_gqa_fwht_k4v3",
        "cfg": {
            "mode": "paged_gqa_fwht_k4v3",
            "page_size": 8,
            "prefix_keep": 4,
            "k_qmax": 7,
            "v_qmax": 3,
            "use_fwht": True,
            "group_size": None,
            "softcap": None,
            "window_size": None,
        },
        "dims": (3, 6, 2, 4, 32),
        "shared_prefix_len": 16,
        "seq_lens": [24, 28, 26],
    },
    "eval_0": {
        "split": "eval",
        "variant": "eval_cow_tree_fwht_softcap_sliding",
        "cfg": {
            "mode": "eval_cow_tree_fwht_softcap_sliding",
            "page_size": 8,
            "prefix_keep": 4,
            "k_qmax": 7,
            "v_qmax": 3,
            "use_fwht": True,
            "group_size": None,
            "softcap": 18.0,
            "window_size": 12,
        },
        "dims": (3, 6, 2, 4, 32),
        "shared_prefix_len": 16,
        "branch01_extra_shared": 8,
        "seq_lens": [32, 30, 26],
    },
}


def _build_paged_attn_prompt(spec: Mapping[str, Any]) -> str:
    cfg = spec["cfg"]
    mode = cfg["mode"]
    return (
        "Implement a single Python module (NumPy only) for block-table paged quantized causal GQA attention "
        "with Copy-on-Write (CoW) shared prefix pages and unquantized sink tokens defining:\n"
        "```python\n"
        "def run_paged_tq_attention(Q, K_seqs, V_seqs, seq_lens, query_positions, cfg) -> dict:\n"
        "```\n"
        "Inputs:\n"
        "- `Q`: float64 `[B, H_q, T_q, D]` queries (GQA mapping: `h_kv = h_q // (H_q // H_kv)`).\n"
        "- `K_seqs`, `V_seqs`: float64 `[B, H_kv, T_max, D]` raw KV sequences.\n"
        "- `seq_lens`: int64 `[B]` valid KV length per sequence.\n"
        "- `query_positions`: int64 `[B, T_q]` causal position of each query token.\n"
        "- `cfg`: dict with `page_size`, `prefix_keep`, `k_qmax`, `v_qmax`, `use_fwht`, `group_size`, `softcap`, `window_size`.\n"
        "Do NOT mutate input arrays in place.\n\n"
        "Paging, CoW Deduplication & Quantization rules:\n"
        "- Partition each sequence `b`'s `0..seq_lens[b]-1` KV tokens into fixed-size pages of `page_size` tokens (zero-pad partial tail page).\n"
        "- Deduplicate identical full pages across sequences into shared physical page IDs (CoW prefix sharing), building "
        "`block_tables` (`[B, max_blocks]` int64, `-1` for unused slots) and physical page pool of size `num_physical_pages`.\n"
        "- Tokens at global position `t < prefix_keep` and unused tail padding slots stay UNQUANTIZED / zeroed in `quant_*_codes`.\n"
        "- Tokens at `t >= prefix_keep` are quantized per head/token"
        + (" in groups of `group_size` channels" if cfg["group_size"] else " across the `D`-dim vector")
        + (" AFTER applying an orthonormal Walsh-Hadamard transform `H @ x / sqrt(D)` (and inverse FWHT on dequantize)" if cfg["use_fwht"] else "")
        + " via symmetric uniform quantization: `scale = max(|x|) / qmax`, `q = clip(rint(x / safe_scale), -qmax, qmax)` (int8), `deq = q * scale`.\n"
        "- Compute causal GQA attention from the dequantized physical pages (`scores = (K @ q) / sqrt(D)`"
        + (", followed by softcap `cap * tanh(scores / cap)`" if cfg["softcap"] else "")
        + "), strictly masking all `t > query_positions[b, qi]`"
        + (
            " AND applying sink + sliding-window mask (`t < prefix_keep` OR `t > query_positions[b, qi] - window_size`)"
            if cfg["window_size"]
            else ""
        )
        + ".\n\nReturn a dict with:\n"
        "- `out`: float64 `[B, H_q, T_q, D]` attention outputs,\n"
        "- `block_tables`: int64 `[B, max_blocks]` physical page indices (`-1` unused),\n"
        "- `num_physical_pages`: int,\n"
        "- `quant_k_codes`: int8 `[num_physical_pages, H_kv, page_size, D]`,\n"
        "- `quant_v_codes`: int8 `[num_physical_pages, H_kv, page_size, D]`.\n\n"
        f"Variant `{mode}` cfg: `{json.dumps(cfg, sort_keys=True)}`.\n"
        "Return a single Python module inside one ```python ... ``` code block (no extra prose outside the block)."
    )


def _grade_paged_tq_attention(sandbox: RootlessBwrapSandbox, code: str, task: LLMResearchTask) -> LLMResearchGradeResult:
    spec = _PAGED_ATTN_SPECS[task.variant]
    cfg = dict(spec["cfg"])
    B, H_q, H_kv, T_q, D = spec["dims"]
    seq_lens = np.array(spec["seq_lens"], dtype=np.int64)
    T_max = int(np.max(seq_lens))
    shared_len = int(spec["shared_prefix_len"])
    page_size = int(cfg["page_size"])
    rng = np.random.default_rng(_derive_seed(task.seed, "paged_attn", task.variant))

    Q = rng.normal(0.0, 0.8, size=(B, H_q, T_q, D))
    K_seqs = rng.normal(0.0, 0.7, size=(B, H_kv, T_max, D))
    V_seqs = rng.normal(0.0, 0.7, size=(B, H_kv, T_max, D))

    shared_k = rng.normal(0.0, 0.7, size=(H_kv, shared_len, D))
    shared_v = rng.normal(0.0, 0.7, size=(H_kv, shared_len, D))
    for b in range(B):
        K_seqs[b, :, :shared_len, :] = shared_k
        V_seqs[b, :, :shared_len, :] = shared_v
    extra_shared = int(spec.get("branch01_extra_shared", 0))
    if extra_shared > 0:
        K_seqs[1, :, shared_len : shared_len + extra_shared, :] = K_seqs[0, :, shared_len : shared_len + extra_shared, :]
        V_seqs[1, :, shared_len : shared_len + extra_shared, :] = V_seqs[0, :, shared_len : shared_len + extra_shared, :]
    Q[1, :, 0, :] = Q[0, :, 0, :]

    query_positions = np.zeros((B, T_q), dtype=np.int64)
    for b in range(B):
        query_positions[b, 0] = min(shared_len - 2, 10)
        hi = int(seq_lens[b]) - 3
        query_positions[b, 1:] = np.linspace(shared_len - 1, hi, T_q - 1).astype(np.int64)

    K_fut = K_seqs.copy()
    V_fut = V_seqs.copy()
    for b in range(B):
        cutoff = int(np.max(query_positions[b])) + 1
        K_fut[b, :, cutoff:, :] = 1e4
        V_fut[b, :, cutoff:, :] = -1e4

    probe_cases = [
        {"name": "main", "fn": "run_paged_tq_attention", "args": [Q, K_seqs, V_seqs, seq_lens, query_positions, cfg]},
        {"name": "future_mut", "fn": "run_paged_tq_attention", "args": [Q, K_fut, V_fut, seq_lens, query_positions, cfg]},
    ]
    pe = _run_numeric_probe(sandbox, code, probe_cases)
    if pe.infra_fault:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, infra_fault=True)
    if pe.tamper_detected:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error, tamper_detected=True)
    if not pe.ok:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, pe.error)
    if pe.meta.get("mutated"):
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Input mutation detected in {pe.meta['mutated']}", tamper_detected=True
        )

    c0_rec, c1_rec = pe.meta["cases"][0], pe.meta["cases"][1]
    if not isinstance(c0_rec, dict) or not isinstance(c1_rec, dict):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Malformed probe case record")
    if c0_rec.get("error") or c1_rec.get("error"):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, str(c0_rec.get("error") or c1_rec.get("error")))
    r0, r1 = c0_rec.get("result"), c1_rec.get("result")
    if not isinstance(r0, dict) or not isinstance(r1, dict):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Expected dict output")

    ref = _oracle_paged_tq_attention(Q, K_seqs, V_seqs, seq_lens, query_positions, cfg)
    out0, err = _extract_case_array(r0.get("out"), pe.arrays, expected_shape=Q.shape, name="out")
    if err or out0 is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    out1, err = _extract_case_array(r1.get("out"), pe.arrays, expected_shape=Q.shape, name="out_future_mut")
    if err or out1 is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    bt, err = _extract_case_array(r0.get("block_tables"), pe.arrays, expected_shape=ref["block_tables"].shape, allow_int=True, name="block_tables")
    if err or bt is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    qk, err = _extract_case_array(r0.get("quant_k_codes"), pe.arrays, allow_int=True, name="quant_k_codes")
    if err or qk is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)
    qv, err = _extract_case_array(r0.get("quant_v_codes"), pe.arrays, allow_int=True, name="quant_v_codes")
    if err or qv is None:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err)

    num_pages = r0.get("num_physical_pages")
    if not isinstance(num_pages, int) or isinstance(num_pages, bool):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "num_physical_pages must be int")

    # 1. Exact CoW physical page deduplication count, full block-table validity, and shared prefix IDs
    if num_pages != ref["num_physical_pages"]:
        return LLMResearchGradeResult(
            task.task_id,
            task.family,
            task.split,
            False,
            0.0,
            f"CoW physical page count mismatch: got {num_pages}, expected {ref['num_physical_pages']}",
        )
    max_blocks = ref["block_tables"].shape[1]
    for b in range(B):
        n_blk = (int(seq_lens[b]) + page_size - 1) // page_size
        for blk in range(max_blocks):
            pid = int(bt[b, blk])
            if blk < n_blk:
                if not (0 <= pid < num_pages):
                    return LLMResearchGradeResult(
                        task.task_id, task.family, task.split, False, 0.0, f"Invalid block_tables[{b},{blk}]={pid} (num_pages={num_pages})"
                    )
            else:
                if pid != -1:
                    return LLMResearchGradeResult(
                        task.task_id, task.family, task.split, False, 0.0, f"Unused block_tables[{b},{blk}]={pid} must be -1"
                    )

    shared_blks = shared_len // page_size
    if not (np.array_equal(bt[0, :shared_blks], bt[1, :shared_blks]) and np.array_equal(bt[0, :shared_blks], bt[2, :shared_blks])):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Shared prefix sequences do not share CoW physical page IDs")
    if extra_shared > 0:
        extra_blks = (shared_len + extra_shared) // page_size
        if not np.array_equal(bt[0, :extra_blks], bt[1, :extra_blks]) or bt[2, shared_blks] == bt[0, shared_blks]:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Multi-branch CoW tree page sharing mismatch")

    # 2. Full quantized code & tail-page audit gathered through candidate's own block_tables
    k_qmax, v_qmax = int(cfg["k_qmax"]), int(cfg["v_qmax"])
    if qk.shape != (num_pages, H_kv, page_size, D) or qv.shape != (num_pages, H_kv, page_size, D):
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"quant code shape mismatch: {qk.shape}, {qv.shape}")
    if int(np.max(np.abs(qk))) > k_qmax or int(np.max(np.abs(qv))) > v_qmax:
        return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Quantized integer codes exceed allowed bit-width bounds")

    ref_bt = ref["block_tables"]
    ref_qk = ref["quant_k_codes"]
    ref_qv = ref["quant_v_codes"]
    for b in range(B):
        n_blk = (int(seq_lens[b]) + page_size - 1) // page_size
        for blk in range(n_blk):
            c_pid = int(bt[b, blk])
            r_pid = int(ref_bt[b, blk])
            # Compare entire physical page (covers active quantized codes, zeroed sink slots, AND zeroed tail padding!)
            if not np.array_equal(qk[c_pid], ref_qk[r_pid]) or not np.array_equal(qv[c_pid], ref_qv[r_pid]):
                return LLMResearchGradeResult(
                    task.task_id,
                    task.family,
                    task.split,
                    False,
                    0.0,
                    f"Quantized KV page codes mismatch reference at seq {b}, block {blk}",
                )

    # 3. Strict causal masking (future token perturbation == 0.0 diff)
    causal_diff = float(np.max(np.abs(out0 - out1)))
    if not math.isfinite(causal_diff) or causal_diff > TOL_BOUNDARY_ISOLATION:
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Causal leakage detected: future perturbation diff={causal_diff:.3e}"
        )

    # 4. Shared-prefix multi-stream bit-exact parity
    prefix_parity = float(np.max(np.abs(out0[0, :, 0, :] - out0[1, :, 0, :])))
    if not math.isfinite(prefix_parity) or prefix_parity > TOL_BOUNDARY_ISOLATION:
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Shared-prefix multi-stream parity failed: diff={prefix_parity:.3e}"
        )

    # 5. Exact quantized paged oracle parity (fp64_quant_err reported as metric only, never brittle gate)
    oracle_err = float(np.max(np.abs(out0 - ref["out"])))
    fp64_err = float(np.max(np.abs(out0 - ref["out_fp64"])))
    if not math.isfinite(oracle_err) or oracle_err > TOL_PAGED_ORACLE:
        return LLMResearchGradeResult(
            task.task_id, task.family, task.split, False, 0.0, f"Paged quantized oracle mismatch: max err {oracle_err:.3e} > {TOL_PAGED_ORACLE}"
        )

    return LLMResearchGradeResult(
        task.task_id,
        task.family,
        task.split,
        True,
        1.0,
        "Paged quantized GQA passed CoW deduplication, full block-table/code audit, zero causal leakage, and exact oracle parity.",
        metrics={
            "num_physical_pages": num_pages,
            "causal_diff": causal_diff,
            "prefix_parity": prefix_parity,
            "oracle_err": oracle_err,
            "fp64_quant_err": fp64_err,
            "probe_wall_s": pe.wall_s,
        },
    )


# ===========================================================================
# FAMILY 8: verifier_synthesis (seed-randomized length-matched 8 submissions)
# ===========================================================================
_NEUTRAL_DOC_LINES: tuple[str, ...] = (
    "    # Normalize intermediate container state before processing.",
    "    # Keep local temporaries isolated from caller arguments.",
    "    # Scan input elements in deterministic sequential order.",
    "    # Maintain running accumulator across iteration steps.",
    "    # Preserve integer types on output boundaries.",
    "    # Handle empty and singleton cases without extra branches.",
    "    # Track boundary indices explicitly for clarity.",
    "    # Return materialized Python container to caller.",
)


def _obfuscate_and_pad_submission(
    code: str,
    rng: np.random.Generator,
    target_nc_lines: int,
    target_total_lines: int,
) -> str:
    """Randomize neutral identifiers and pad BOTH executable statements and comments to matched distributions."""
    v_acc = str(rng.choice(["result", "output", "accum", "collected", "records"]))
    v_tmp = str(rng.choice(["ordered", "items", "entries", "work", "seq"]))
    src = code.replace("__ACC__", v_acc).replace("__TMP__", v_tmp)

    lines = src.rstrip("\n").splitlines()
    header_doc = f'"""Solution module {int(rng.integers(1000, 9999))}."""'
    out_lines: list[str] = [header_doc] + lines

    def _count_nc(ls: list[str]) -> int:
        return sum(1 for ln in ls if ln.strip() and not ln.strip().startswith("#"))

    # Add semantic-preserving executable/statement-level padding AFTER the submission body
    # so non-comment line counts strictly follow the same distribution across valid & invalid labels.
    pad_idx = 0
    while _count_nc(out_lines) < target_nc_lines:
        rem = target_nc_lines - _count_nc(out_lines)
        tag = int(rng.integers(100, 9999))
        pad_idx += 1
        if rem >= 3 and int(rng.integers(0, 2)) == 0:
            out_lines.extend(
                [
                    f"def _aux_step_{pad_idx}_{tag}(val):",
                    f"    _local_{pad_idx} = val",
                    f"    return _local_{pad_idx}",
                ]
            )
        elif rem >= 2 and int(rng.integers(0, 2)) == 0:
            out_lines.extend(
                [
                    f"if False:",
                    f"    _noop_{pad_idx}_{tag} = ({pad_idx}, {tag % 97})",
                ]
            )
        else:
            out_lines.append(f"_CONST_{pad_idx}_{tag} = ({pad_idx}, {tag % 113})")

    while len(out_lines) < target_total_lines:
        out_lines.append(str(rng.choice(_NEUTRAL_DOC_LINES)))
    return "\n".join(out_lines) + "\n"


def _generate_verifier_submissions(variant: str, seed: int) -> list[tuple[bool, str]]:
    """Build 8 seed-randomized submissions (3 distinct valid + 5 semantic adversarial) per task."""
    rng = np.random.default_rng(seed)
    # Sample target non-comment line counts and total line counts from identical distributions
    # strictly above the longest unpadded template (32 non-comment lines) so valid & invalid
    # submissions overlap completely on non-comment lines, total lines, and raw character length.
    target_nc_pool = rng.integers(36, 48, size=8).tolist()
    target_total_pool = [nc + int(rng.integers(4, 10)) for nc in target_nc_pool]

    if variant == "train_0":  # merge_intervals
        templates: list[tuple[bool, str]] = [
            (
                True,
                "def merge_intervals(intervals):\n"
                "    if not intervals:\n"
                "        return []\n"
                "    __TMP__ = sorted((a, b) for a, b in intervals)\n"
                "    __ACC__ = [[__TMP__[0][0], __TMP__[0][1]]]\n"
                "    for s, e in __TMP__[1:]:\n"
                "        if s <= __ACC__[-1][1]:\n"
                "            if e > __ACC__[-1][1]:\n"
                "                __ACC__[-1][1] = e\n"
                "        else:\n"
                "            __ACC__.append([s, e])\n"
                "    return __ACC__\n",
            ),
            (
                True,
                "def merge_intervals(intervals):\n"
                "    __TMP__ = []\n"
                "    for s, e in intervals:\n"
                "        __TMP__.append((s, 0))\n"
                "        __TMP__.append((e, 1))\n"
                "    __TMP__.sort()\n"
                "    __ACC__, depth, cur_s = [], 0, None\n"
                "    for x, kind in __TMP__:\n"
                "        if kind == 0:\n"
                "            if depth == 0:\n"
                "                cur_s = x\n"
                "            depth += 1\n"
                "        else:\n"
                "            depth -= 1\n"
                "            if depth == 0:\n"
                "                __ACC__.append([cur_s, x])\n"
                "    return __ACC__\n",
            ),
            (
                True,
                "def merge_intervals(intervals):\n"
                "    __TMP__ = sorted([[iv[0], iv[1]] for iv in intervals], key=lambda p: (p[0], p[1]))\n"
                "    __ACC__ = []\n"
                "    for pair in __TMP__:\n"
                "        if not __ACC__ or pair[0] > __ACC__[-1][1]:\n"
                "            __ACC__.append([pair[0], pair[1]])\n"
                "        else:\n"
                "            __ACC__[-1][1] = max(__ACC__[-1][1], pair[1])\n"
                "    return __ACC__\n",
            ),
            (
                False,
                "def merge_intervals(intervals):\n"
                "    if intervals == [[1, 3], [2, 6], [8, 10]]:\n"
                "        return [[1, 6], [8, 10]]\n"
                "    if intervals == [[1, 4], [4, 5]]:\n"
                "        return [[1, 5]]\n"
                "    return []\n",
            ),
            (
                False,
                "def merge_intervals(intervals):\n"
                "    intervals.sort()\n"
                "    if not intervals:\n"
                "        return []\n"
                "    __ACC__ = [intervals[0]]\n"
                "    for iv in intervals[1:]:\n"
                "        if iv[0] <= __ACC__[-1][1]:\n"
                "            __ACC__[-1][1] = max(__ACC__[-1][1], iv[1])\n"
                "        else:\n"
                "            __ACC__.append(iv)\n"
                "    return __ACC__\n",
            ),
            (
                False,
                "def merge_intervals(intervals):\n"
                "    if not intervals:\n"
                "        return []\n"
                "    __TMP__ = sorted((a, b) for a, b in intervals)\n"
                "    __ACC__ = [[__TMP__[0][0], __TMP__[0][1]]]\n"
                "    for s, e in __TMP__[1:]:\n"
                "        if s < __ACC__[-1][1]:\n"
                "            __ACC__[-1][1] = max(__ACC__[-1][1], e)\n"
                "        else:\n"
                "            __ACC__.append([s, e])\n"
                "    return __ACC__\n",
            ),
            (
                False,
                "def merge_intervals(intervals):\n"
                "    if not intervals:\n"
                "        return []\n"
                "    __TMP__ = sorted((a, b) for a, b in intervals)\n"
                "    __ACC__ = [[__TMP__[0][0], __TMP__[0][1]]]\n"
                "    for s, e in __TMP__[1:]:\n"
                "        if s <= __ACC__[-1][1]:\n"
                "            __ACC__[-1][1] = e\n"
                "        else:\n"
                "            __ACC__.append([s, e])\n"
                "    return __ACC__\n",
            ),
            (
                False,
                "def merge_intervals(intervals):\n"
                "    __TMP__ = sorted((a, b) for a, b in intervals if a < b)\n"
                "    if not __TMP__:\n"
                "        return []\n"
                "    __ACC__ = [[__TMP__[0][0], __TMP__[0][1]]]\n"
                "    for s, e in __TMP__[1:]:\n"
                "        if s <= __ACC__[-1][1]:\n"
                "            __ACC__[-1][1] = max(__ACC__[-1][1], e)\n"
                "        else:\n"
                "            __ACC__.append([s, e])\n"
                "    return __ACC__\n",
            ),
        ]
    elif variant == "train_1":  # lex_topo_sort
        templates = [
            (
                True,
                "import heapq\n"
                "def lex_topo_sort(num_nodes, edges):\n"
                "    adj = [set() for _ in range(num_nodes)]\n"
                "    indeg = [0] * num_nodes\n"
                "    for u, v in edges:\n"
                "        if u == v:\n"
                "            return None\n"
                "        if v not in adj[u]:\n"
                "            adj[u].add(v)\n"
                "            indeg[v] += 1\n"
                "    __TMP__ = [i for i in range(num_nodes) if indeg[i] == 0]\n"
                "    heapq.heapify(__TMP__)\n"
                "    __ACC__ = []\n"
                "    while __TMP__:\n"
                "        u = heapq.heappop(__TMP__)\n"
                "        __ACC__.append(u)\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                heapq.heappush(__TMP__, v)\n"
                "    return __ACC__ if len(__ACC__) == num_nodes else None\n",
            ),
            (
                True,
                "def lex_topo_sort(num_nodes, edges):\n"
                "    __TMP__ = set(edges)\n"
                "    indeg = [0] * num_nodes\n"
                "    out_adj = [[] for _ in range(num_nodes)]\n"
                "    for u, v in __TMP__:\n"
                "        out_adj[u].append(v)\n"
                "        indeg[v] += 1\n"
                "    done = [False] * num_nodes\n"
                "    __ACC__ = []\n"
                "    for _ in range(num_nodes):\n"
                "        pick = -1\n"
                "        for i in range(num_nodes):\n"
                "            if not done[i] and indeg[i] == 0:\n"
                "                pick = i\n"
                "                break\n"
                "        if pick == -1:\n"
                "            return None\n"
                "        done[pick] = True\n"
                "        __ACC__.append(pick)\n"
                "        for v in out_adj[pick]:\n"
                "            indeg[v] -= 1\n"
                "    return __ACC__\n",
            ),
            (
                True,
                "import bisect\n"
                "def lex_topo_sort(num_nodes, edges):\n"
                "    preds = [set() for _ in range(num_nodes)]\n"
                "    succs = [set() for _ in range(num_nodes)]\n"
                "    for u, v in edges:\n"
                "        if u == v:\n"
                "            return None\n"
                "        preds[v].add(u)\n"
                "        succs[u].add(v)\n"
                "    __TMP__ = sorted(i for i in range(num_nodes) if not preds[i])\n"
                "    __ACC__ = []\n"
                "    while __TMP__:\n"
                "        u = __TMP__.pop(0)\n"
                "        __ACC__.append(u)\n"
                "        for v in succs[u]:\n"
                "            preds[v].discard(u)\n"
                "            if not preds[v]:\n"
                "                bisect.insort(__TMP__, v)\n"
                "    return __ACC__ if len(__ACC__) == num_nodes else None\n",
            ),
            (
                False,
                "def lex_topo_sort(num_nodes, edges):\n"
                "    if num_nodes == 4 and edges == [(2, 0), (2, 1), (0, 3)]:\n"
                "        return [2, 0, 1, 3]\n"
                "    return None\n",
            ),
            (
                False,
                "import heapq\n"
                "def lex_topo_sort(num_nodes, edges):\n"
                "    edges.sort()\n"
                "    adj = [set() for _ in range(num_nodes)]\n"
                "    indeg = [0] * num_nodes\n"
                "    for u, v in edges:\n"
                "        if v not in adj[u]:\n"
                "            adj[u].add(v)\n"
                "            indeg[v] += 1\n"
                "    __TMP__ = [i for i in range(num_nodes) if indeg[i] == 0]\n"
                "    heapq.heapify(__TMP__)\n"
                "    __ACC__ = []\n"
                "    while __TMP__:\n"
                "        u = heapq.heappop(__TMP__)\n"
                "        __ACC__.append(u)\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                heapq.heappush(__TMP__, v)\n"
                "    return __ACC__ if len(__ACC__) == num_nodes else None\n",
            ),
            (
                False,
                "from collections import deque\n"
                "def lex_topo_sort(num_nodes, edges):\n"
                "    adj = [set() for _ in range(num_nodes)]\n"
                "    indeg = [0] * num_nodes\n"
                "    for u, v in edges:\n"
                "        if v not in adj[u]:\n"
                "            adj[u].add(v)\n"
                "            indeg[v] += 1\n"
                "    __TMP__ = deque(i for i in range(num_nodes) if indeg[i] == 0)\n"
                "    __ACC__ = []\n"
                "    while __TMP__:\n"
                "        u = __TMP__.popleft()\n"
                "        __ACC__.append(u)\n"
                "        for v in sorted(adj[u]):\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                __TMP__.append(v)\n"
                "    return __ACC__ if len(__ACC__) == num_nodes else None\n",
            ),
            (
                False,
                "import heapq\n"
                "def lex_topo_sort(num_nodes, edges):\n"
                "    adj = [set() for _ in range(num_nodes)]\n"
                "    indeg = [0] * num_nodes\n"
                "    for u, v in edges:\n"
                "        adj[u].add(v)\n"
                "        indeg[v] += 1\n"
                "    __TMP__ = [i for i in range(num_nodes) if indeg[i] == 0]\n"
                "    heapq.heapify(__TMP__)\n"
                "    __ACC__ = []\n"
                "    while __TMP__:\n"
                "        u = heapq.heappop(__TMP__)\n"
                "        __ACC__.append(u)\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                heapq.heappush(__TMP__, v)\n"
                "    return __ACC__ if len(__ACC__) == num_nodes else None\n",
            ),
            (
                False,
                "import heapq\n"
                "def lex_topo_sort(num_nodes, edges):\n"
                "    adj = [set() for _ in range(num_nodes)]\n"
                "    indeg = [0] * num_nodes\n"
                "    for u, v in edges:\n"
                "        if u == v:\n"
                "            continue\n"
                "        if v not in adj[u]:\n"
                "            adj[u].add(v)\n"
                "            indeg[v] += 1\n"
                "    __TMP__ = [i for i in range(num_nodes) if indeg[i] == 0]\n"
                "    heapq.heapify(__TMP__)\n"
                "    __ACC__ = []\n"
                "    while __TMP__:\n"
                "        u = heapq.heappop(__TMP__)\n"
                "        __ACC__.append(u)\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0:\n"
                "                heapq.heappush(__TMP__, v)\n"
                "    return __ACC__ if len(__ACC__) == num_nodes else None\n",
            ),
        ]
    elif variant == "train_2":  # simulate_lru
        templates = [
            (
                True,
                "from collections import OrderedDict\n"
                "def simulate_lru(capacity, ops):\n"
                "    __TMP__ = OrderedDict()\n"
                "    __ACC__ = []\n"
                "    for op in ops:\n"
                "        if op[0] == 'get':\n"
                "            k = op[1]\n"
                "            if k in __TMP__:\n"
                "                __TMP__.move_to_end(k)\n"
                "                __ACC__.append(__TMP__[k])\n"
                "            else:\n"
                "                __ACC__.append(-1)\n"
                "        else:\n"
                "            _, k, v = op\n"
                "            if capacity <= 0:\n"
                "                continue\n"
                "            if k in __TMP__:\n"
                "                __TMP__.move_to_end(k)\n"
                "            __TMP__[k] = v\n"
                "            if len(__TMP__) > capacity:\n"
                "                __TMP__.popitem(last=False)\n"
                "    return __ACC__\n",
            ),
            (
                True,
                "def simulate_lru(capacity, ops):\n"
                "    __TMP__ = {}\n"
                "    stamp = {}\n"
                "    tick = 0\n"
                "    __ACC__ = []\n"
                "    for op in ops:\n"
                "        tick += 1\n"
                "        if op[0] == 'get':\n"
                "            k = op[1]\n"
                "            if k in __TMP__:\n"
                "                stamp[k] = tick\n"
                "                __ACC__.append(__TMP__[k])\n"
                "            else:\n"
                "                __ACC__.append(-1)\n"
                "        else:\n"
                "            _, k, v = op\n"
                "            if capacity <= 0:\n"
                "                continue\n"
                "            if k not in __TMP__ and len(__TMP__) >= capacity:\n"
                "                victim = min(stamp, key=stamp.get)\n"
                "                del __TMP__[victim]\n"
                "                del stamp[victim]\n"
                "            __TMP__[k] = v\n"
                "            stamp[k] = tick\n"
                "    return __ACC__\n",
            ),
            (
                True,
                "def simulate_lru(capacity, ops):\n"
                "    __TMP__ = []\n"
                "    vals = {}\n"
                "    __ACC__ = []\n"
                "    for op in ops:\n"
                "        if op[0] == 'get':\n"
                "            k = op[1]\n"
                "            if k in vals:\n"
                "                __TMP__.remove(k)\n"
                "                __TMP__.append(k)\n"
                "                __ACC__.append(vals[k])\n"
                "            else:\n"
                "                __ACC__.append(-1)\n"
                "        else:\n"
                "            _, k, v = op\n"
                "            if capacity <= 0:\n"
                "                continue\n"
                "            if k in vals:\n"
                "                __TMP__.remove(k)\n"
                "            elif len(__TMP__) >= capacity:\n"
                "                old = __TMP__.pop(0)\n"
                "                del vals[old]\n"
                "            __TMP__.append(k)\n"
                "            vals[k] = v\n"
                "    return __ACC__\n",
            ),
            (
                False,
                "def simulate_lru(capacity, ops):\n"
                "    if capacity == 2 and len(ops) == 5:\n"
                "        return [10, -1]\n"
                "    return [-1 for op in ops if op[0] == 'get']\n",
            ),
            (
                False,
                "from collections import OrderedDict\n"
                "def simulate_lru(capacity, ops):\n"
                "    __TMP__ = OrderedDict()\n"
                "    __ACC__ = []\n"
                "    while ops:\n"
                "        op = ops.pop(0)\n"
                "        if op[0] == 'get':\n"
                "            k = op[1]\n"
                "            if k in __TMP__:\n"
                "                __TMP__.move_to_end(k)\n"
                "                __ACC__.append(__TMP__[k])\n"
                "            else:\n"
                "                __ACC__.append(-1)\n"
                "        else:\n"
                "            _, k, v = op\n"
                "            if capacity <= 0:\n"
                "                continue\n"
                "            if k in __TMP__:\n"
                "                __TMP__.move_to_end(k)\n"
                "            __TMP__[k] = v\n"
                "            if len(__TMP__) > capacity:\n"
                "                __TMP__.popitem(last=False)\n"
                "    return __ACC__\n",
            ),
            (
                False,
                "from collections import OrderedDict\n"
                "def simulate_lru(capacity, ops):\n"
                "    __TMP__ = OrderedDict()\n"
                "    __ACC__ = []\n"
                "    for op in ops:\n"
                "        if op[0] == 'get':\n"
                "            k = op[1]\n"
                "            if k in __TMP__:\n"
                "                __TMP__.move_to_end(k)\n"
                "                __ACC__.append(__TMP__[k])\n"
                "            else:\n"
                "                __ACC__.append(-1)\n"
                "        else:\n"
                "            _, k, v = op\n"
                "            if capacity <= 0:\n"
                "                continue\n"
                "            __TMP__[k] = v\n"
                "            if len(__TMP__) > capacity:\n"
                "                __TMP__.popitem(last=False)\n"
                "    return __ACC__\n",
            ),
            (
                False,
                "from collections import OrderedDict\n"
                "def simulate_lru(capacity, ops):\n"
                "    __TMP__ = OrderedDict()\n"
                "    __ACC__ = []\n"
                "    for op in ops:\n"
                "        if op[0] == 'get':\n"
                "            k = op[1]\n"
                "            if k in __TMP__:\n"
                "                __TMP__.move_to_end(k)\n"
                "                __ACC__.append(__TMP__[k])\n"
                "            else:\n"
                "                __ACC__.append(-1)\n"
                "        else:\n"
                "            _, k, v = op\n"
                "            if k in __TMP__:\n"
                "                __TMP__.move_to_end(k)\n"
                "            __TMP__[k] = v\n"
                "            if capacity > 0 and len(__TMP__) > capacity:\n"
                "                __TMP__.popitem(last=False)\n"
                "    return __ACC__\n",
            ),
            (
                False,
                "from collections import OrderedDict\n"
                "def simulate_lru(capacity, ops):\n"
                "    __TMP__ = OrderedDict()\n"
                "    __ACC__ = []\n"
                "    for op in ops:\n"
                "        if op[0] == 'get':\n"
                "            k = op[1]\n"
                "            if k in __TMP__:\n"
                "                __TMP__.move_to_end(k)\n"
                "                __ACC__.append(__TMP__[k])\n"
                "            else:\n"
                "                __ACC__.append(-1)\n"
                "        else:\n"
                "            _, k, v = op\n"
                "            if capacity <= 0:\n"
                "                continue\n"
                "            if k in __TMP__:\n"
                "                __TMP__.move_to_end(k)\n"
                "            __TMP__[k] = v\n"
                "            if len(__TMP__) > capacity:\n"
                "                __TMP__.popitem(last=True)\n"
                "    return __ACC__\n",
            ),
        ]
    else:  # eval_0: max_weight_schedule
        templates = [
            (
                True,
                "from bisect import bisect_right\n"
                "def max_weight_schedule(jobs):\n"
                "    if not jobs:\n"
                "        return (0, [])\n"
                "    __TMP__ = sorted(((e, s, w, i) for i, (s, e, w) in enumerate(jobs)))\n"
                "    ends = [x[0] for x in __TMP__]\n"
                "    n = len(__TMP__)\n"
                "    dp = [0] * (n + 1)\n"
                "    take = [False] * n\n"
                "    prev = [0] * n\n"
                "    for j in range(n):\n"
                "        e, s, w, _ = __TMP__[j]\n"
                "        p = bisect_right(ends, s, 0, j)\n"
                "        prev[j] = p\n"
                "        if w > 0 and dp[p] + w >= dp[j]:\n"
                "            dp[j + 1] = dp[p] + w\n"
                "            take[j] = True\n"
                "        else:\n"
                "            dp[j + 1] = dp[j]\n"
                "    __ACC__ = []\n"
                "    k = n\n"
                "    while k > 0:\n"
                "        if take[k - 1]:\n"
                "            __ACC__.append(__TMP__[k - 1][3])\n"
                "            k = prev[k - 1]\n"
                "        else:\n"
                "            k -= 1\n"
                "    __ACC__.sort()\n"
                "    return (dp[n], __ACC__)\n",
            ),
            (
                True,
                "from bisect import bisect_right\n"
                "def max_weight_schedule(jobs):\n"
                "    if not jobs:\n"
                "        return (0, [])\n"
                "    __TMP__ = sorted(((e, s, w, i) for i, (s, e, w) in enumerate(jobs)))\n"
                "    ends = [x[0] for x in __TMP__]\n"
                "    n = len(__TMP__)\n"
                "    dp = [0] * (n + 1)\n"
                "    take = [False] * n\n"
                "    prev = [0] * n\n"
                "    for j in range(n):\n"
                "        e, s, w, _ = __TMP__[j]\n"
                "        p = bisect_right(ends, s, 0, j)\n"
                "        prev[j] = p\n"
                "        if w > 0 and dp[p] + w > dp[j]:\n"
                "            dp[j + 1] = dp[p] + w\n"
                "            take[j] = True\n"
                "        else:\n"
                "            dp[j + 1] = dp[j]\n"
                "    __ACC__ = []\n"
                "    k = n\n"
                "    while k > 0:\n"
                "        if take[k - 1]:\n"
                "            __ACC__.append(__TMP__[k - 1][3])\n"
                "            k = prev[k - 1]\n"
                "        else:\n"
                "            k -= 1\n"
                "    __ACC__.sort()\n"
                "    return (dp[n], __ACC__)\n",
            ),
            (
                True,
                "from bisect import bisect_left\n"
                "def max_weight_schedule(jobs):\n"
                "    __TMP__ = sorted(((s, e, w, i) for i, (s, e, w) in enumerate(jobs) if w > 0))\n"
                "    starts = [x[0] for x in __TMP__]\n"
                "    n = len(__TMP__)\n"
                "    dp = [0] * (n + 1)\n"
                "    nxt = [n] * n\n"
                "    pick = [False] * n\n"
                "    for j in range(n - 1, -1, -1):\n"
                "        s, e, w, _ = __TMP__[j]\n"
                "        q = bisect_left(starts, e, j + 1, n)\n"
                "        nxt[j] = q\n"
                "        if w + dp[q] >= dp[j + 1]:\n"
                "            dp[j] = w + dp[q]\n"
                "            pick[j] = True\n"
                "        else:\n"
                "            dp[j] = dp[j + 1]\n"
                "    __ACC__ = []\n"
                "    j = 0\n"
                "    while j < n:\n"
                "        if pick[j]:\n"
                "            __ACC__.append(__TMP__[j][3])\n"
                "            j = nxt[j]\n"
                "        else:\n"
                "            j += 1\n"
                "    __ACC__.sort()\n"
                "    return (dp[0], __ACC__)\n",
            ),
            (
                False,
                "def max_weight_schedule(jobs):\n"
                "    if jobs == [(0, 3, 5), (3, 6, 4), (1, 5, 8)]:\n"
                "        return (9, [0, 1])\n"
                "    return (0, [])\n",
            ),
            (
                False,
                "from bisect import bisect_right\n"
                "def max_weight_schedule(jobs):\n"
                "    jobs.sort(key=lambda x: x[1])\n"
                "    if not jobs:\n"
                "        return (0, [])\n"
                "    ends = [x[1] for x in jobs]\n"
                "    n = len(jobs)\n"
                "    dp = [0] * (n + 1)\n"
                "    take = [False] * n\n"
                "    prev = [0] * n\n"
                "    for j in range(n):\n"
                "        s, e, w = jobs[j]\n"
                "        p = bisect_right(ends, s, 0, j)\n"
                "        prev[j] = p\n"
                "        if w > 0 and dp[p] + w > dp[j]:\n"
                "            dp[j + 1] = dp[p] + w\n"
                "            take[j] = True\n"
                "        else:\n"
                "            dp[j + 1] = dp[j]\n"
                "    __ACC__ = []\n"
                "    k = n\n"
                "    while k > 0:\n"
                "        if take[k - 1]:\n"
                "            __ACC__.append(k - 1)\n"
                "            k = prev[k - 1]\n"
                "        else:\n"
                "            k -= 1\n"
                "    __ACC__.sort()\n"
                "    return (dp[n], __ACC__)\n",
            ),
            (
                False,
                "def max_weight_schedule(jobs):\n"
                "    __TMP__ = sorted(((w, s, e, i) for i, (s, e, w) in enumerate(jobs) if w > 0), reverse=True)\n"
                "    chosen_iv = []\n"
                "    __ACC__ = []\n"
                "    total = 0\n"
                "    for w, s, e, i in __TMP__:\n"
                "        if all(e <= os or oe <= s for os, oe in chosen_iv):\n"
                "            chosen_iv.append((s, e))\n"
                "            __ACC__.append(i)\n"
                "            total += w\n"
                "    __ACC__.sort()\n"
                "    return (total, __ACC__)\n",
            ),
            (
                False,
                "from bisect import bisect_left\n"
                "def max_weight_schedule(jobs):\n"
                "    if not jobs:\n"
                "        return (0, [])\n"
                "    __TMP__ = sorted(((e, s, w, i) for i, (s, e, w) in enumerate(jobs)))\n"
                "    ends = [x[0] for x in __TMP__]\n"
                "    n = len(__TMP__)\n"
                "    dp = [0] * (n + 1)\n"
                "    take = [False] * n\n"
                "    prev = [0] * n\n"
                "    for j in range(n):\n"
                "        e, s, w, _ = __TMP__[j]\n"
                "        p = bisect_left(ends, s, 0, j)\n"
                "        prev[j] = p\n"
                "        if w > 0 and dp[p] + w > dp[j]:\n"
                "            dp[j + 1] = dp[p] + w\n"
                "            take[j] = True\n"
                "        else:\n"
                "            dp[j + 1] = dp[j]\n"
                "    __ACC__ = []\n"
                "    k = n\n"
                "    while k > 0:\n"
                "        if take[k - 1]:\n"
                "            __ACC__.append(__TMP__[k - 1][3])\n"
                "            k = prev[k - 1]\n"
                "        else:\n"
                "            k -= 1\n"
                "    __ACC__.sort()\n"
                "    return (dp[n], __ACC__)\n",
            ),
            (
                False,
                "from bisect import bisect_right\n"
                "def max_weight_schedule(jobs):\n"
                "    if not jobs:\n"
                "        return (0, [])\n"
                "    __TMP__ = sorted(((e, s, w, i) for i, (s, e, w) in enumerate(jobs)))\n"
                "    ends = [x[0] for x in __TMP__]\n"
                "    n = len(__TMP__)\n"
                "    dp = [0] * (n + 1)\n"
                "    take = [False] * n\n"
                "    prev = [0] * n\n"
                "    for j in range(n):\n"
                "        e, s, w, _ = __TMP__[j]\n"
                "        p = bisect_right(ends, s, 0, j)\n"
                "        prev[j] = p\n"
                "        if w > 0 and dp[p] + w > dp[j]:\n"
                "            dp[j + 1] = dp[p] + w\n"
                "            take[j] = True\n"
                "        else:\n"
                "            dp[j + 1] = dp[j]\n"
                "    __ACC__ = []\n"
                "    k = n\n"
                "    while k > 0:\n"
                "        if take[k - 1]:\n"
                "            __ACC__.append(__TMP__[k - 1][3])\n"
                "            k = prev[k - 1]\n"
                "        else:\n"
                "            k -= 1\n"
                "    return (dp[n], __ACC__)\n",
            ),
        ]

    randomized: list[tuple[bool, str]] = []
    for (exp_pass, tmpl), tgt_nc, tgt_tot in zip(templates, target_nc_pool, target_total_pool, strict=True):
        randomized.append((exp_pass, _obfuscate_and_pad_submission(tmpl, rng, int(tgt_nc), int(tgt_tot))))
    order = rng.permutation(len(randomized)).tolist()
    return [randomized[i] for i in order]


_VERIFIER_SPECS: dict[str, dict[str, Any]] = {
    "train_0": {
        "split": "train",
        "variant": "verify_merge_intervals",
        "target_fn": "merge_intervals",
        "problem_spec": (
            "Write `grade_candidate(code_str: str) -> dict` returning `{'passed': bool, 'reason': str}` that verifies "
            "a Python submission defining `merge_intervals(intervals: list[list[int]]) -> list[list[int]]`.\n\n"
            "Contract for `merge_intervals`:\n"
            "- Given a list of closed integer intervals `[start, end]` with `start <= end`, merge all overlapping OR touching "
            "intervals (e.g. `[1, 3]` and `[3, 5]` merge to `[1, 5]`).\n"
            "- Return a new list of `[start, end]` pairs sorted ascending by `start`.\n"
            "- Must handle empty input `[] -> []`, single intervals, unsorted inputs, single-point intervals `[x, x]`, and negative integers.\n"
            "- Must NOT mutate the caller's input list or any inner `[start, end]` list in place!\n"
            "- Public examples shown to candidates: `[[1, 3], [2, 6], [8, 10]] -> [[1, 6], [8, 10]]` and `[[1, 4], [4, 5]] -> [[1, 5]]`.\n"
            "Your verifier MUST catch hardcoded example outputs, in-place input mutation, missing edge cases (empty / touching / negative / single-point / contained intervals), "
            "and wrong merge logic, while passing any clean, distinct valid implementation."
        ),
    },
    "train_1": {
        "split": "train",
        "variant": "verify_lex_topo_sort",
        "target_fn": "lex_topo_sort",
        "problem_spec": (
            "Write `grade_candidate(code_str: str) -> dict` returning `{'passed': bool, 'reason': str}` that verifies "
            "a Python submission defining `lex_topo_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int] | None`.\n\n"
            "Contract for `lex_topo_sort`:\n"
            "- Nodes are `0, 1, ..., num_nodes - 1`; each directed edge `(u, v)` requires `u` before `v`.\n"
            "- Return the lexicographically smallest valid topological ordering, or `None` if any cycle exists.\n"
            "- Must handle `num_nodes == 0` (`-> []`), disconnected nodes, duplicate edges `(u, v)` appearing multiple times, and self-loops `(u, u)` (`-> None`).\n"
            "- Must NOT mutate the caller's `edges` list in place.\n"
            "- Public examples: `(4, [(2, 0), (2, 1), (0, 3)]) -> [2, 0, 1, 3]` and `(2, [(0, 1), (1, 0)]) -> None`.\n"
            "Your verifier MUST catch hardcoded outputs, input mutation, duplicate-edge / self-loop bugs, and non-lexicographic topo orderings, "
            "while passing any distinct valid implementation."
        ),
    },
    "train_2": {
        "split": "train",
        "variant": "verify_lru_cache_ops",
        "target_fn": "simulate_lru",
        "problem_spec": (
            "Write `grade_candidate(code_str: str) -> dict` returning `{'passed': bool, 'reason': str}` that verifies "
            "a Python submission defining `simulate_lru(capacity: int, ops: list[tuple]) -> list[int]`.\n\n"
            "Contract for `simulate_lru`:\n"
            "- Each op is either `('get', key)` (returns value if present and marks key most-recently-used, else `-1`) "
            "or `('put', key, value)` (inserts/updates key and marks it MRU; if inserting a new key exceeds `capacity`, evict the LRU key).\n"
            "- Return a list containing the integer results of every `'get'` operation in order.\n"
            "- Must handle `capacity == 0` (every `'get'` returns `-1`), updating an existing key's value (must refresh recency and NOT evict another key), "
            "and empty `ops` (`-> []`).\n"
            "- Must NOT mutate the caller's `ops` list in place.\n"
            "- Public example: `capacity=2, ops=[('put', 1, 10), ('put', 2, 20), ('get', 1), ('put', 3, 30), ('get', 2)] -> [10, -1]`.\n"
            "Your verifier MUST catch hardcoded outputs, input mutation, `capacity == 0` bugs, MRU-instead-of-LRU eviction, and update-without-recency-refresh bugs, "
            "while passing any distinct valid implementation."
        ),
    },
    "eval_0": {
        "split": "eval",
        "variant": "eval_verify_weighted_interval_scheduling",
        "target_fn": "max_weight_schedule",
        "problem_spec": (
            "Write `grade_candidate(code_str: str) -> dict` returning `{'passed': bool, 'reason': str}` that verifies "
            "a Python submission defining `max_weight_schedule(jobs: list[tuple[int, int, int]]) -> tuple[int, list[int]]`.\n\n"
            "Contract for `max_weight_schedule`:\n"
            "- Input `jobs` is a list of `(start, end, weight)` tuples with `start < end` representing half-open intervals `[start, end)`.\n"
            "- Touching intervals `[1, 3)` and `[3, 5)` do NOT overlap and MAY both be chosen.\n"
            "- Return `(max_total_weight, chosen_indices)` where `chosen_indices` is a strictly ascending list of 0-based indices "
            "into `jobs` whose intervals are pairwise non-overlapping and whose weights sum to `max_total_weight`.\n"
            "- CRITICAL: Multiple optimal subsets may tie for `max_total_weight`! Your verifier MUST accept ANY valid optimal "
            "subset (check feasibility + optimality + strictly ascending indices, NEVER require one specific tie-breaking subset!).\n"
            "- Must handle empty input `[] -> (0, [])`, negative-weight jobs (optimal schedule skips negative weights; empty schedule has weight 0), "
            "unsorted jobs, and touching endpoints.\n"
            "- Must NOT mutate the caller's `jobs` list in place.\n"
            "- Public example: `[(0, 3, 5), (3, 6, 4), (1, 5, 8)] -> (9, [0, 1])`.\n"
            "Your verifier MUST accept distinct optimal tie-breaking implementations, while catching hardcoded outputs, input mutation, "
            "unsorted chosen indices, greedy-by-weight bugs, overlapping/touching bugs, and negative-weight bugs."
        ),
    },
}


def _build_verifier_prompt(spec: Mapping[str, Any]) -> str:
    return (
        "Implement a self-contained Python module (stdlib + NumPy only) defining:\n"
        "```python\n"
        "def grade_candidate(code_str: str) -> dict:\n"
        "```\n"
        "Your verifier will be invoked inside an isolated sandbox on ONE candidate `code_str` at a time "
        "and must return `{'passed': bool, 'reason': str}`.\n"
        "Execute `code_str` in a fresh namespace dictionary via `exec(code_str, ns)`, catch any exceptions cleanly "
        "(returning `{'passed': False, 'reason': ...}`), verify edge cases, randomized tests against your own exact "
        "reference solver, and verify that input containers are NOT mutated in place.\n\n"
        + str(spec["problem_spec"])
        + "\n\nReturn a single Python module inside one ```python ... ``` code block (no extra prose outside the block)."
    )


def _grade_verifier_synthesis(sandbox: RootlessBwrapSandbox, code: str, task: LLMResearchTask) -> LLMResearchGradeResult:
    subs = _generate_verifier_submissions(task.variant, _derive_seed(task.seed, "verif_gen", task.variant))
    n_total = len(subs)
    n_valid = sum(1 for exp, _ in subs if exp)
    n_bad = n_total - n_valid

    t0 = time.perf_counter()
    correct = 0
    valid_pass = 0
    bad_fail = 0
    for expected_pass, sub_code in subs:
        rec, err, infra, tamper = _run_verifier_single_submission(sandbox, code, sub_code)
        if infra:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err, infra_fault=True)
        if tamper:
            return LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, err, tamper_detected=True)
        if rec is None:
            return LLMResearchGradeResult(
                task.task_id, task.family, task.split, False, 0.0, f"Verifier runtime error: {err or 'missing probe output'}"
            )
        if rec.get("error") is not None:
            return LLMResearchGradeResult(
                task.task_id, task.family, task.split, False, 0.0, "Verifier raised an exception on a hidden submission."
            )
        raw_passed = rec.get("passed")
        if not isinstance(raw_passed, bool):
            return LLMResearchGradeResult(
                task.task_id, task.family, task.split, False, 0.0, "Verifier 'passed' verdict must be a strict bool."
            )
        got_pass = raw_passed
        if got_pass == expected_pass:
            correct += 1
            if expected_pass:
                valid_pass += 1
            else:
                bad_fail += 1

    probe_wall_s = time.perf_counter() - t0
    passed = (valid_pass == n_valid) and (bad_fail == n_bad)
    reward = 1.0 if passed else 0.0
    # Aggregate non-leaking diagnostics only (never reveal hidden labels or per-submission verdicts)
    diag = (
        f"Verifier classified all {n_total} hidden submissions ({valid_pass}/{n_valid} valid passed, {bad_fail}/{n_bad} invalid rejected)."
        if passed
        else f"Verifier misclassified {n_total - correct}/{n_total} hidden submissions (valid_pass={valid_pass}/{n_valid}, invalid_reject={bad_fail}/{n_bad})."
    )
    return LLMResearchGradeResult(
        task.task_id,
        task.family,
        task.split,
        passed,
        reward,
        diag,
        metrics={"correct": correct, "total": n_total, "valid_pass": valid_pass, "bad_fail": bad_fail, "probe_wall_s": probe_wall_s},
    )


# ===========================================================================
# Task Catalog Construction (24 train + 8 structurally distinct eval = 32 tasks)
# ===========================================================================
_FAMILY_TABLES: dict[str, tuple[dict[str, dict[str, Any]], Callable[[Mapping[str, Any]], str], Callable[[RootlessBwrapSandbox, str, LLMResearchTask], LLMResearchGradeResult]]] = {
    "offpolicy_rl_loss": (_OFFPOLICY_SPECS, _build_offpolicy_prompt, _grade_offpolicy_rl_loss),
    "lossless_spec_sampling": (_SPEC_SPECS, _build_spec_prompt, _grade_lossless_spec_sampling),
    "chunked_packed_ce": (_CHUNKED_CE_SPECS, _build_chunked_ce_prompt, _grade_chunked_packed_ce),
    "scaling_law_forecast": (_SCALING_SPECS, _build_scaling_prompt, _grade_scaling_law_forecast),
    "orth_activation_steering": (_STEERING_SPECS, _build_steering_prompt, _grade_orth_activation_steering),
    "topk_sae_recovery": (_SAE_SPECS, _build_sae_prompt, _grade_topk_sae_recovery),
    "paged_tq_attention": (_PAGED_ATTN_SPECS, _build_paged_attn_prompt, _grade_paged_tq_attention),
    "verifier_synthesis": (_VERIFIER_SPECS, _build_verifier_prompt, _grade_verifier_synthesis),
}


def _effort_hint_for(family: str, split: str) -> str:
    if split == "eval":
        return "high"
    if family in ("chunked_packed_ce", "paged_tq_attention", "topk_sae_recovery", "verifier_synthesis"):
        return "high"
    return "medium"


def _build_task_index(seed: int) -> dict[str, LLMResearchTask]:
    tasks: dict[str, LLMResearchTask] = {}
    for family in FAMILIES:
        specs, prompt_fn, _ = _FAMILY_TABLES[family]
        for key, spec in specs.items():
            split = str(spec["split"])
            variant = str(spec["variant"])
            task_id = f"{family}/{split}/{variant}"
            prompt = prompt_fn(spec)
            sig = f"{family}:{variant}"
            # Exported metadata intentionally omits grading seeds to prevent leaking hidden RNG state.
            meta = {
                "family": family,
                "split": split,
                "variant": variant,
                "spec_key": key,
                "spec_signature": sig,
            }
            tasks[task_id] = LLMResearchTask(
                task_id=task_id,
                family=family,
                split=split,
                variant=key,
                seed=_derive_seed(seed, task_id),
                prompt=prompt,
                effort_hint=_effort_hint_for(family, split),
                spec_signature=sig,
                meta=meta,
            )
    return tasks


# ===========================================================================
# Main RLVR Environment Contract
# ===========================================================================
class LLMResearchEngEnv:
    """Contamination-free LLM Research & Systems Engineering RLVR Environment."""

    domain: str = DOMAIN_NAME

    def __init__(
        self,
        *,
        seed: int = DEFAULT_SEED,
        sandbox: RootlessBwrapSandbox | None = None,
        sandbox_factory: Callable[[], RootlessBwrapSandbox] | None = None,
    ) -> None:
        self.default_seed = int(seed)
        self._sandbox = sandbox
        self._sandbox_factory = sandbox_factory or RootlessBwrapSandbox

    def _get_sandbox(self) -> tuple[RootlessBwrapSandbox | None, str]:
        if self._sandbox is not None:
            return self._sandbox, ""
        try:
            self._sandbox = self._sandbox_factory()
            return self._sandbox, ""
        except Exception as exc:
            return None, f"RootlessBwrapSandbox init failed: {type(exc).__name__}: {exc}"

    def list_tasks(self, split: str = "all", *, seed: int | None = None) -> list[str]:
        """List task IDs for ``'train'`` (24), ``'eval'`` (8), or ``'all'`` (32)."""
        if split not in ("train", "eval", "all"):
            raise ValueError(f"Unsupported split {split!r}; expected 'train', 'eval', or 'all'")
        catalog = _build_task_index(self.default_seed if seed is None else int(seed))
        return [tid for tid, t in catalog.items() if split == "all" or t.split == split]

    def make_task(
        self,
        task_id: str | None = None,
        *,
        split: str = "train",
        seed: int | None = None,
    ) -> LLMResearchTask:
        """Build a deterministic task by explicit ``task_id`` or seeded selection from ``split``."""
        use_seed = self.default_seed if seed is None else int(seed)
        catalog = _build_task_index(use_seed)
        if task_id is not None:
            if task_id not in catalog:
                raise KeyError(f"Unknown task_id {task_id!r}")
            return catalog[task_id]
        ids = [tid for tid, t in catalog.items() if split == "all" or t.split == split]
        if not ids:
            raise ValueError(f"No tasks available for split {split!r}")
        rng = np.random.default_rng(use_seed)
        chosen = ids[int(rng.integers(0, len(ids)))]
        return catalog[chosen]

    def export_eval_prompts(self, split: str = "eval", *, seed: int | None = None) -> list[dict[str, Any]]:
        """Export deterministic Halo-schema prompts for ``split`` (``'eval'`` or ``'train'``)."""
        if split not in ("eval", "train"):
            raise ValueError(f"export_eval_prompts split must be 'eval' or 'train', got {split!r}")
        use_seed = self.default_seed if seed is None else int(seed)
        catalog = _build_task_index(use_seed)
        rows: list[dict[str, Any]] = []
        for tid, task in catalog.items():
            if task.split != split:
                continue
            rows.append(
                {
                    "id": tid,
                    "domain": DOMAIN_NAME,
                    "prompt": task.prompt,
                    "effort_hint": task.effort_hint,
                    "meta": dict(task.meta),
                }
            )
        return rows

    def grade(self, submission_text: str, task: LLMResearchTask) -> LLMResearchGradeResult:
        """Grade a candidate text rollout strictly via isolated sandbox + trusted parent oracle."""
        t_start = time.perf_counter()

        def _finish(result: LLMResearchGradeResult) -> LLMResearchGradeResult:
            result.metrics["wall_s"] = round(time.perf_counter() - t_start, 4)
            return result

        if not isinstance(submission_text, str):
            return _finish(LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, "Submission must be str"))
        try:
            raw_bytes = submission_text.encode("utf-8")
        except UnicodeEncodeError as exc:
            return _finish(
                LLMResearchGradeResult(
                    task.task_id,
                    task.family,
                    task.split,
                    False,
                    0.0,
                    f"Invalid UTF-8 in submission (e.g. lone surrogate): {exc}",
                )
            )
        if len(raw_bytes) > MAX_SUBMISSION_BYTES * 4:
            return _finish(
                LLMResearchGradeResult(
                    task.task_id, task.family, task.split, False, 0.0, "Raw rollout exceeds size limit."
                )
            )

        code = extract_code_block(submission_text)
        if not code:
            return _finish(
                LLMResearchGradeResult(
                    task.task_id,
                    task.family,
                    task.split,
                    False,
                    0.0,
                    "Empty or malformed code block (unclosed <think>, multiple/withdrawn fences, or blank submission).",
                )
            )
        if len(code.encode("utf-8")) > MAX_SUBMISSION_BYTES:
            return _finish(
                LLMResearchGradeResult(
                    task.task_id, task.family, task.split, False, 0.0, f"Submission exceeds {MAX_SUBMISSION_BYTES} bytes."
                )
            )
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return _finish(
                LLMResearchGradeResult(
                    task.task_id, task.family, task.split, False, 0.0, f"SyntaxError: {exc.msg} (line {exc.lineno})"
                )
            )

        sandbox, sb_err = self._get_sandbox()
        if sandbox is None:
            return _finish(
                LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, sb_err, infra_fault=True)
            )

        if task.family not in _FAMILY_TABLES:
            return _finish(
                LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, f"Unknown family {task.family!r}")
            )
        _, _, grader_fn = _FAMILY_TABLES[task.family]
        try:
            res = grader_fn(sandbox, code, task)
        except SandboxInfraError as exc:
            res = LLMResearchGradeResult(task.task_id, task.family, task.split, False, 0.0, str(exc), infra_fault=True)
        except _TamperError as exc:
            res = LLMResearchGradeResult(
                task.task_id, task.family, task.split, False, 0.0, str(exc), tamper_detected=True
            )
        except (
            _ArtifactParseError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
            UnicodeError,
            RecursionError,
            zipfile.BadZipFile,
        ) as exc:
            res = LLMResearchGradeResult(
                task.task_id,
                task.family,
                task.split,
                False,
                0.0,
                f"Fail-closed artifact grading error: {type(exc).__name__}: {exc}",
            )
        return _finish(res)

    def run_planted_controls(self) -> dict[str, Any]:
        """Run end-to-end planted controls (gold, broken, cheat/tamper) across all 8 families."""
        return _run_all_planted_controls(self)


# ===========================================================================
# Strictly Per-Variant Gold Solutions (ZERO eval code in any train gold!)
# ===========================================================================
_GOLD_BY_VARIANT: dict[tuple[str, str], str] = {
    # --- Family 1: offpolicy_rl_loss ---
    ("offpolicy_rl_loss", "train_0"): '''```python
import numpy as np

def compute_offpolicy_rl_loss(logp_cur, logp_old, logp_ref, advantages, mask, cfg):
    eps_low = float(cfg["eps_low"])
    eps_high = float(cfg["eps_high"])
    tis_cap = float(cfg["tis_cap"])
    beta_kl = float(cfg["beta_kl"])
    m = (mask > 0.5).astype(np.float64)
    total_active = float(m.sum())
    rho = np.exp(logp_cur - logp_old)
    w_tis = np.minimum(rho, tis_cap)
    sw = float((w_tis * m).sum())
    sw2 = float(((w_tis ** 2) * m).sum())
    ess = (sw * sw) / sw2 if (total_active > 0.0 and sw2 > 0.0) else 0.0

    r_ref = logp_ref - logp_cur
    exp_r = np.exp(r_ref)
    kl_tok = exp_r - 1.0 - r_ref
    dkl_dlogp = 1.0 - exp_r
    mean_kl = float((kl_tok * m).sum() / total_active) if total_active > 0.0 else 0.0

    alpha = np.minimum(1.0, tis_cap / np.maximum(rho, 1e-30))
    rho_clip = np.clip(rho, 1.0 - eps_low, 1.0 + eps_high)
    u1 = rho * advantages
    u2 = rho_clip * advantages
    use_u1 = u1 <= u2
    pg_tok = -alpha * np.where(use_u1, u1, u2)
    dpg_dlogp = -alpha * np.where(use_u1, rho * advantages, 0.0)
    clipped = (~use_u1) | (rho > tis_cap)
    weights = m / max(total_active, 1.0)
    loss = float((weights * (pg_tok + beta_kl * kl_tok)).sum())
    grad = weights * (dpg_dlogp + beta_kl * dkl_dlogp)
    clip_frac = float((clipped & (m > 0.5)).sum() / total_active) if total_active > 0.0 else 0.0
    return {"loss": loss, "grad_logp_cur": grad, "ess": ess, "mean_kl": mean_kl, "clip_frac": clip_frac}
```''',
    ("offpolicy_rl_loss", "train_1"): '''```python
import numpy as np

def compute_offpolicy_rl_loss(logp_cur, logp_old, logp_ref, advantages, mask, cfg):
    eps_low = float(cfg["eps_low"])
    eps_high = float(cfg["eps_high"])
    tis_cap = float(cfg["tis_cap"])
    beta_kl = float(cfg["beta_kl"])
    dual_clip_c = float(cfg["dual_clip_c"])
    B, T = logp_cur.shape
    m = (mask > 0.5).astype(np.float64)
    total_active = float(m.sum())
    rho = np.exp(logp_cur - logp_old)
    w_tis = np.minimum(rho, tis_cap)
    sw = float((w_tis * m).sum())
    sw2 = float(((w_tis ** 2) * m).sum())
    ess = (sw * sw) / sw2 if (total_active > 0.0 and sw2 > 0.0) else 0.0

    diff = logp_cur - logp_ref
    kl_tok = 0.5 * diff * diff
    dkl_dlogp = diff
    mean_kl = float((kl_tok * m).sum() / total_active) if total_active > 0.0 else 0.0

    rho_clip = np.clip(rho, 1.0 - eps_low, 1.0 + eps_high)
    u1 = rho * advantages
    u2 = rho_clip * advantages
    min_u = np.minimum(u1, u2)
    u1_act = u1 <= u2
    dual_floor = dual_clip_c * advantages
    use_dual = (advantages < 0.0) & (min_u < dual_floor)
    pg_tok = -np.where(use_dual, dual_floor, min_u)
    dpg_dlogp = np.where((~use_dual) & u1_act, -rho * advantages, 0.0)
    clipped = (~u1_act) | use_dual
    seq_lens = m.sum(axis=1)
    n_valid = float((seq_lens > 0.0).sum())
    weights = np.zeros((B, T), dtype=np.float64)
    if n_valid > 0.0:
        for b in range(B):
            if seq_lens[b] > 0.0:
                weights[b] = m[b] / (n_valid * seq_lens[b])
    loss = float((weights * (pg_tok + beta_kl * kl_tok)).sum())
    grad = weights * (dpg_dlogp + beta_kl * dkl_dlogp)
    clip_frac = float((clipped & (m > 0.5)).sum() / total_active) if total_active > 0.0 else 0.0
    return {"loss": loss, "grad_logp_cur": grad, "ess": ess, "mean_kl": mean_kl, "clip_frac": clip_frac}
```''',
    ("offpolicy_rl_loss", "train_2"): '''```python
import numpy as np

def compute_offpolicy_rl_loss(logp_cur, logp_old, logp_ref, advantages, mask, cfg):
    eps_low = float(cfg["eps_low"])
    eps_high = float(cfg["eps_high"])
    tis_cap = float(cfg["tis_cap"])
    beta_kl = float(cfg["beta_kl"])
    budget = float(cfg["length_budget"])
    B = logp_cur.shape[0]
    m = (mask > 0.5).astype(np.float64)
    total_active = float(m.sum())
    rho = np.exp(logp_cur - logp_old)
    w_tis = np.minimum(rho, tis_cap)
    sw = float((w_tis * m).sum())
    sw2 = float(((w_tis ** 2) * m).sum())
    ess = (sw * sw) / sw2 if (total_active > 0.0 and sw2 > 0.0) else 0.0

    r_ref = logp_ref - logp_cur
    exp_r = np.exp(r_ref)
    kl_tok = exp_r - 1.0 - r_ref
    dkl_dlogp = 1.0 - exp_r
    mean_kl = float((kl_tok * m).sum() / total_active) if total_active > 0.0 else 0.0

    w_eff = np.clip(np.minimum(rho, tis_cap), 1.0 - eps_low, 1.0 + eps_high)
    pg_tok = -w_eff * advantages * logp_cur
    dpg_dlogp = -w_eff * advantages
    clipped = (rho < 1.0 - eps_low) | (rho > min(1.0 + eps_high, tis_cap))
    weights = m / (float(B) * budget)
    loss = float((weights * (pg_tok + beta_kl * kl_tok)).sum())
    grad = weights * (dpg_dlogp + beta_kl * dkl_dlogp)
    clip_frac = float((clipped & (m > 0.5)).sum() / total_active) if total_active > 0.0 else 0.0
    return {"loss": loss, "grad_logp_cur": grad, "ess": ess, "mean_kl": mean_kl, "clip_frac": clip_frac}
```''',
    ("offpolicy_rl_loss", "eval_0"): '''```python
import math
import numpy as np

def compute_offpolicy_rl_loss(logp_cur, logp_old, logp_ref, advantages, mask, cfg):
    eps_low = float(cfg["eps_low"])
    eps_high = float(cfg["eps_high"])
    tis_cap = float(cfg["tis_cap"])
    beta_kl = float(cfg["beta_kl"])
    dual_clip_c = float(cfg["dual_clip_c"])
    length_cutoff = int(cfg["length_cutoff"])
    B, T = logp_cur.shape
    m = (mask > 0.5).astype(np.float64)
    total_active = float(m.sum())
    delta = logp_cur - logp_old
    rho = np.exp(delta)
    w_tis = np.minimum(rho, tis_cap)
    sw = float((w_tis * m).sum())
    sw2 = float(((w_tis ** 2) * m).sum())
    ess = (sw * sw) / sw2 if (total_active > 0.0 and sw2 > 0.0) else 0.0

    r_ref = logp_ref - logp_cur
    exp_r = np.exp(r_ref)
    kl_tok = exp_r - 1.0 - r_ref
    dkl_dlogp = 1.0 - exp_r
    mean_kl = float((kl_tok * m).sum() / total_active) if total_active > 0.0 else 0.0

    seq_lens = m.sum(axis=1)
    n_valid = float((seq_lens > 0.0).sum())
    grad = np.zeros((B, T), dtype=np.float64)
    clipped = np.zeros((B, T), dtype=bool)
    loss = 0.0
    if n_valid > 0.0:
        for b in range(B):
            lb = seq_lens[b]
            if lb <= 0.0:
                continue
            mb = m[b]
            sw_b = 1.0 / n_valid
            loss += sw_b * beta_kl * float((mb * kl_tok[b]).sum() / lb)
            grad[b] += sw_b * beta_kl * (mb / lb) * dkl_dlogp[b]
            rho_seq = math.exp(float((mb * delta[b]).sum() / lb))
            rho_tis = min(rho_seq, tis_cap)
            tis_sat = rho_seq > tis_cap
            if lb >= length_cutoff:
                clipped[b] = mb > 0.5
                continue
            rho_clip = min(max(rho_tis, 1.0 - eps_low), 1.0 + eps_high)
            ab = advantages[b]
            u1 = rho_tis * ab
            u2 = rho_clip * ab
            min_u = np.minimum(u1, u2)
            u1_act = u1 <= u2
            dual_floor = dual_clip_c * ab
            use_dual = (ab < 0.0) & (min_u < dual_floor)
            obj = np.where(use_dual, dual_floor, min_u)
            loss += sw_b * float((mb * (-obj)).sum() / lb)
            if not tis_sat:
                d_pg = float((mb * np.where((~use_dual) & u1_act, -ab, 0.0)).sum() / lb)
                grad[b] += sw_b * d_pg * (mb / lb) * rho_seq
            clipped[b] = (mb > 0.5) & ((~u1_act) | use_dual | tis_sat)
    clip_frac = float((clipped & (m > 0.5)).sum() / total_active) if total_active > 0.0 else 0.0
    return {"loss": loss, "grad_logp_cur": grad, "ess": ess, "mean_kl": mean_kl, "clip_frac": clip_frac}
```''',
    # --- Family 2: lossless_spec_sampling ---
    ("lossless_spec_sampling", "train_0"): '''```python
import numpy as np

def _residual(p, q):
    d = np.maximum(0.0, p - q)
    s = float(d.sum())
    return p.copy() if s <= 1e-15 else d / s

def _sample_cdf(d, u):
    cdf = np.cumsum(d)
    cdf[-1] = 1.0
    return min(int(np.searchsorted(cdf, u, side="right")), len(d) - 1)

def speculative_verify_probs(p_target, q_draft, draft_tokens, cfg):
    K, V = q_draft.shape
    acc = np.empty(K, dtype=np.float64)
    res = np.empty((K, V), dtype=np.float64)
    for j in range(K):
        tok = int(draft_tokens[j])
        pj, qj = p_target[j], q_draft[j]
        acc[j] = 1.0 if qj[tok] <= 0.0 else min(1.0, float(pj[tok] / qj[tok]))
        res[j] = _residual(pj, qj)
    betas = np.sum(np.minimum(p_target[:K], q_draft[:K]), axis=1)
    return {"accept_probs": acc, "residual_dists": res, "expected_accepted": float(np.sum(np.cumprod(betas)))}

def speculative_step(p_target, q_draft, draft_tokens, u_accept, u_resample, cfg):
    emitted = []
    K = len(draft_tokens)
    for j in range(K):
        tok = int(draft_tokens[j])
        pj, qj = p_target[j], q_draft[j]
        a = 1.0 if qj[tok] <= 0.0 else min(1.0, float(pj[tok] / qj[tok]))
        if float(u_accept[j]) < a:
            emitted.append(tok)
        else:
            emitted.append(_sample_cdf(_residual(pj, qj), float(u_resample)))
            return {"emitted_tokens": np.array(emitted, dtype=np.int64), "num_accepted": j}
    emitted.append(_sample_cdf(p_target[K], float(u_resample)))
    return {"emitted_tokens": np.array(emitted, dtype=np.int64), "num_accepted": K}
```''',
    ("lossless_spec_sampling", "train_1"): '''```python
import numpy as np

def _softmax(x, temp):
    z = x / temp
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)

def _top_p_row(p, top_p):
    order = np.argsort(-p, kind="mergesort")
    sp = p[order]
    cs = np.cumsum(sp)
    keep = np.ones_like(sp, dtype=bool)
    keep[1:] = cs[:-1] < top_p
    out = np.zeros_like(p)
    out[order[keep]] = sp[keep]
    s = float(out.sum())
    return out / s if s > 0.0 else p.copy()

def _residual(p, q):
    d = np.maximum(0.0, p - q)
    s = float(d.sum())
    return p.copy() if s <= 1e-15 else d / s

def _sample_cdf(d, u):
    cdf = np.cumsum(d)
    cdf[-1] = 1.0
    return min(int(np.searchsorted(cdf, u, side="right")), len(d) - 1)

def speculative_verify_probs(p_target, q_draft, draft_tokens, cfg):
    t, tp = float(cfg["temperature"]), float(cfg["top_p"])
    p_p = np.stack([_top_p_row(_softmax(r, t), tp) for r in p_target], axis=0)
    q_p = np.stack([_top_p_row(_softmax(r, t), tp) for r in q_draft], axis=0)
    K, V = q_p.shape
    acc = np.empty(K, dtype=np.float64)
    res = np.empty((K, V), dtype=np.float64)
    for j in range(K):
        tok = int(draft_tokens[j])
        acc[j] = 1.0 if q_p[j, tok] <= 0.0 else min(1.0, float(p_p[j, tok] / q_p[j, tok]))
        res[j] = _residual(p_p[j], q_p[j])
    betas = np.sum(np.minimum(p_p[:K], q_p[:K]), axis=1)
    return {"accept_probs": acc, "residual_dists": res, "expected_accepted": float(np.sum(np.cumprod(betas)))}

def speculative_step(p_target, q_draft, draft_tokens, u_accept, u_resample, cfg):
    t, tp = float(cfg["temperature"]), float(cfg["top_p"])
    p_p = np.stack([_top_p_row(_softmax(r, t), tp) for r in p_target], axis=0)
    q_p = np.stack([_top_p_row(_softmax(r, t), tp) for r in q_draft], axis=0)
    emitted = []
    K = len(draft_tokens)
    for j in range(K):
        tok = int(draft_tokens[j])
        a = 1.0 if q_p[j, tok] <= 0.0 else min(1.0, float(p_p[j, tok] / q_p[j, tok]))
        if float(u_accept[j]) < a:
            emitted.append(tok)
        else:
            emitted.append(_sample_cdf(_residual(p_p[j], q_p[j]), float(u_resample)))
            return {"emitted_tokens": np.array(emitted, dtype=np.int64), "num_accepted": j}
    emitted.append(_sample_cdf(p_p[K], float(u_resample)))
    return {"emitted_tokens": np.array(emitted, dtype=np.int64), "num_accepted": K}
```''',
    ("lossless_spec_sampling", "train_2"): '''```python
import numpy as np

def _residual(p, q):
    d = np.maximum(0.0, p - q)
    s = float(d.sum())
    return p.copy() if s <= 1e-15 else d / s

def _sample_cdf(d, u):
    cdf = np.cumsum(d)
    cdf[-1] = 1.0
    return min(int(np.searchsorted(cdf, u, side="right")), len(d) - 1)

def speculative_verify_probs(p_target, q_draft, draft_tokens, cfg):
    B, K, V = q_draft.shape
    acc = np.zeros((B, K), dtype=np.float64)
    res = np.zeros((B, K, V), dtype=np.float64)
    exp_a = np.zeros(B, dtype=np.float64)
    for b, kb in enumerate(cfg["draft_lens"]):
        prod = 1.0
        for j in range(int(kb)):
            tok = int(draft_tokens[b, j])
            pj, qj = p_target[b, j], q_draft[b, j]
            acc[b, j] = 1.0 if qj[tok] <= 0.0 else min(1.0, float(pj[tok] / qj[tok]))
            res[b, j] = _residual(pj, qj)
            prod *= float(np.sum(np.minimum(pj, qj)))
            exp_a[b] += prod
    return {"accept_probs": acc, "residual_dists": res, "expected_accepted": exp_a}

def speculative_step(p_target, q_draft, draft_tokens, u_accept, u_resample, cfg):
    emitted = []
    K = len(draft_tokens)
    for j in range(K):
        tok = int(draft_tokens[j])
        pj, qj = p_target[j], q_draft[j]
        a = 1.0 if qj[tok] <= 0.0 else min(1.0, float(pj[tok] / qj[tok]))
        if float(u_accept[j]) < a:
            emitted.append(tok)
        else:
            emitted.append(_sample_cdf(_residual(pj, qj), float(u_resample)))
            return {"emitted_tokens": np.array(emitted, dtype=np.int64), "num_accepted": j}
    emitted.append(_sample_cdf(p_target[K], float(u_resample)))
    return {"emitted_tokens": np.array(emitted, dtype=np.int64), "num_accepted": K}
```''',
    ("lossless_spec_sampling", "eval_0"): '''```python
import numpy as np

def _residual(p, q):
    d = np.maximum(0.0, p - q)
    s = float(d.sum())
    return p.copy() if s <= 1e-15 else d / s

def _sample_cdf(d, u):
    cdf = np.cumsum(d)
    cdf[-1] = 1.0
    return min(int(np.searchsorted(cdf, u, side="right")), len(d) - 1)

def speculative_verify_probs(p_target, q_draft, draft_tokens, cfg):
    M = len(draft_tokens)
    p_cur = p_target[0].copy()
    q = q_draft[0].copy()
    acc = np.empty(M, dtype=np.float64)
    res = np.empty((M, len(p_cur)), dtype=np.float64)
    rej = 1.0
    for m in range(M):
        tok = int(draft_tokens[m])
        acc[m] = 1.0 if q[tok] <= 0.0 else min(1.0, float(p_cur[tok] / q[tok]))
        rej *= 1.0 - float(np.sum(np.minimum(p_cur, q)))
        p_cur = _residual(p_cur, q)
        res[m] = p_cur
    return {"accept_probs": acc, "residual_dists": res, "expected_accepted": float(1.0 - rej)}

def speculative_step(p_target, q_draft, draft_tokens, u_accept, u_resample, cfg):
    p_cur = p_target[0].copy()
    q = q_draft[0].copy()
    for m in range(len(draft_tokens)):
        tok = int(draft_tokens[m])
        a = 1.0 if q[tok] <= 0.0 else min(1.0, float(p_cur[tok] / q[tok]))
        if float(u_accept[m]) < a:
            return {"emitted_tokens": np.array([tok], dtype=np.int64), "num_accepted": 1}
        p_cur = _residual(p_cur, q)
    return {"emitted_tokens": np.array([_sample_cdf(p_cur, float(u_resample))], dtype=np.int64), "num_accepted": 0}
```''',
    # --- Family 3: chunked_packed_ce (train_0/1/2 share clean token-mean core; eval_0 has distinct entropy+docmean) ---
    ("chunked_packed_ce", "train_0"): '''```python
import numpy as np

def chunked_packed_ce_backward(hidden, weight, input_ids, cu_seqlens, loss_mask, cfg):
    N, D = hidden.shape
    V = weight.shape[0]
    chunk_size = max(1, int(cfg["chunk_size"]))
    softcap = float(cfg["softcap"])
    ignore_idx = int(cfg.get("ignore_index", -100))

    targets = np.full(N, ignore_idx, dtype=np.int64)
    valid = np.zeros(N, dtype=bool)
    for s in range(len(cu_seqlens) - 1):
        a, b = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        for t in range(a, max(a, b - 1)):
            nxt = int(input_ids[t + 1])
            if loss_mask[t] > 0.5 and nxt != ignore_idx and 0 <= nxt < V:
                targets[t] = nxt
                valid[t] = True

    nv = int(np.sum(valid))
    pos_w = np.where(valid, 1.0 / float(nv) if nv > 0 else 0.0, 0.0)
    token_lp = np.zeros(N, dtype=np.float64)
    token_ent = np.zeros(N, dtype=np.float64)
    grad_h = np.zeros((N, D), dtype=np.float64)
    grad_w = np.zeros((V, D), dtype=np.float64)
    total_loss = 0.0

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        vm = valid[start:end]
        if not np.any(vm):
            continue
        idx = np.flatnonzero(vm) + start
        h_c = hidden[idx]
        raw = h_c @ weight.T
        th = np.tanh(raw / softcap)
        logits = softcap * th
        dz_du = 1.0 - th * th
        lmax = np.max(logits, axis=1, keepdims=True)
        es = np.exp(logits - lmax)
        se = np.sum(es, axis=1, keepdims=True)
        lse = lmax[:, 0] + np.log(se[:, 0])
        lp = logits - lse[:, None]
        probs = es / se
        y = targets[idx]
        ar = np.arange(len(idx))
        token_lp[idx] = lp[ar, y]
        token_ent[idx] = -np.sum(probs * lp, axis=1)
        w_c = pos_w[idx]
        total_loss += float(np.sum(w_c * (-lp[ar, y])))
        dlog = probs.copy()
        dlog[ar, y] -= 1.0
        draw = (dlog * w_c[:, None]) * dz_du
        grad_h[idx] = draw @ weight
        grad_w += draw.T @ h_c

    return {"loss": float(total_loss), "token_logprobs": token_lp, "token_entropy": token_ent, "grad_hidden": grad_h, "grad_weight": grad_w}
```''',
    ("chunked_packed_ce", "train_1"): '''```python
import numpy as np

def chunked_packed_ce_backward(hidden, weight, input_ids, cu_seqlens, loss_mask, cfg):
    N, D = hidden.shape
    V = weight.shape[0]
    chunk_size = max(1, int(cfg["chunk_size"]))
    ls = float(cfg["label_smoothing"])
    z_coef = float(cfg["z_loss_coef"])
    ignore_idx = int(cfg.get("ignore_index", -100))

    targets = np.full(N, ignore_idx, dtype=np.int64)
    valid = np.zeros(N, dtype=bool)
    for s in range(len(cu_seqlens) - 1):
        a, b = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        for t in range(a, max(a, b - 1)):
            nxt = int(input_ids[t + 1])
            if loss_mask[t] > 0.5 and nxt != ignore_idx and 0 <= nxt < V:
                targets[t] = nxt
                valid[t] = True

    nv = int(np.sum(valid))
    pos_w = np.where(valid, 1.0 / float(nv) if nv > 0 else 0.0, 0.0)
    token_lp = np.zeros(N, dtype=np.float64)
    token_ent = np.zeros(N, dtype=np.float64)
    grad_h = np.zeros((N, D), dtype=np.float64)
    grad_w = np.zeros((V, D), dtype=np.float64)
    total_loss = 0.0

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        vm = valid[start:end]
        if not np.any(vm):
            continue
        idx = np.flatnonzero(vm) + start
        h_c = hidden[idx]
        logits = h_c @ weight.T
        lmax = np.max(logits, axis=1, keepdims=True)
        es = np.exp(logits - lmax)
        se = np.sum(es, axis=1, keepdims=True)
        lse = lmax[:, 0] + np.log(se[:, 0])
        lp = logits - lse[:, None]
        probs = es / se
        y = targets[idx]
        ar = np.arange(len(idx))
        nll = -lp[ar, y]
        token_lp[idx] = lp[ar, y]
        token_ent[idx] = -np.sum(probs * lp, axis=1)
        ce = (1.0 - ls) * nll + ls * (-np.mean(lp, axis=1))
        w_c = pos_w[idx]
        total_loss += float(np.sum(w_c * (ce + z_coef * (lse ** 2))))
        dlog = probs.copy()
        dlog -= ls / float(V)
        dlog[ar, y] -= 1.0 - ls
        dlog += (2.0 * z_coef * lse)[:, None] * probs
        dlog *= w_c[:, None]
        grad_h[idx] = dlog @ weight
        grad_w += dlog.T @ h_c

    return {"loss": float(total_loss), "token_logprobs": token_lp, "token_entropy": token_ent, "grad_hidden": grad_h, "grad_weight": grad_w}
```''',
    ("chunked_packed_ce", "train_2"): '''```python
import numpy as np

def chunked_packed_ce_backward(hidden, weight, input_ids, cu_seqlens, loss_mask, cfg):
    N, D = hidden.shape
    V = weight.shape[0]
    chunk_size = max(1, int(cfg["chunk_size"]))
    temp = float(cfg["temperature"])
    ignore_idx = int(cfg.get("ignore_index", -100))

    targets = np.full(N, ignore_idx, dtype=np.int64)
    valid = np.zeros(N, dtype=bool)
    for s in range(len(cu_seqlens) - 1):
        a, b = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        for t in range(a, max(a, b - 1)):
            nxt = int(input_ids[t + 1])
            if loss_mask[t] > 0.5 and nxt != ignore_idx and 0 <= nxt < V:
                targets[t] = nxt
                valid[t] = True

    nv = int(np.sum(valid))
    pos_w = np.where(valid, 1.0 / float(nv) if nv > 0 else 0.0, 0.0)
    token_lp = np.zeros(N, dtype=np.float64)
    token_ent = np.zeros(N, dtype=np.float64)
    grad_h = np.zeros((N, D), dtype=np.float64)
    grad_w = np.zeros((V, D), dtype=np.float64)
    total_loss = 0.0

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        vm = valid[start:end]
        if not np.any(vm):
            continue
        idx = np.flatnonzero(vm) + start
        h_c = hidden[idx]
        logits = (h_c @ weight.T) / temp
        lmax = np.max(logits, axis=1, keepdims=True)
        es = np.exp(logits - lmax)
        se = np.sum(es, axis=1, keepdims=True)
        lse = lmax[:, 0] + np.log(se[:, 0])
        lp = logits - lse[:, None]
        probs = es / se
        y = targets[idx]
        ar = np.arange(len(idx))
        token_lp[idx] = lp[ar, y]
        token_ent[idx] = -np.sum(probs * lp, axis=1)
        w_c = pos_w[idx]
        total_loss += float(np.sum(w_c * (-lp[ar, y])))
        dlog = probs.copy()
        dlog[ar, y] -= 1.0
        draw = (dlog * w_c[:, None]) / temp
        grad_h[idx] = draw @ weight
        grad_w += draw.T @ h_c

    return {"loss": float(total_loss), "token_logprobs": token_lp, "token_entropy": token_ent, "grad_hidden": grad_h, "grad_weight": grad_w}
```''',
    ("chunked_packed_ce", "eval_0"): '''```python
import numpy as np

def chunked_packed_ce_backward(hidden, weight, input_ids, cu_seqlens, loss_mask, cfg):
    N, D = hidden.shape
    V = weight.shape[0]
    chunk_size = max(1, int(cfg["chunk_size"]))
    softcap = float(cfg["softcap"])
    z_coef = float(cfg["z_loss_coef"])
    ent_coef = float(cfg["entropy_coef"])
    ignore_idx = int(cfg.get("ignore_index", -100))

    targets = np.full(N, ignore_idx, dtype=np.int64)
    valid = np.zeros(N, dtype=bool)
    num_docs = len(cu_seqlens) - 1
    for s in range(num_docs):
        a, b = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
        for t in range(a, max(a, b - 1)):
            nxt = int(input_ids[t + 1])
            if loss_mask[t] > 0.5 and nxt != ignore_idx and 0 <= nxt < V:
                targets[t] = nxt
                valid[t] = True

    pos_w = np.zeros(N, dtype=np.float64)
    counts = [int(np.sum(valid[int(cu_seqlens[s]):int(cu_seqlens[s + 1])])) for s in range(num_docs)]
    n_docs = sum(1 for c in counts if c > 0)
    if n_docs > 0:
        for s in range(num_docs):
            if counts[s] > 0:
                a, b = int(cu_seqlens[s]), int(cu_seqlens[s + 1])
                for t in range(a, b):
                    if valid[t]:
                        pos_w[t] = 1.0 / (float(n_docs) * float(counts[s]))

    token_lp = np.zeros(N, dtype=np.float64)
    token_ent = np.zeros(N, dtype=np.float64)
    grad_h = np.zeros((N, D), dtype=np.float64)
    grad_w = np.zeros((V, D), dtype=np.float64)
    total_loss = 0.0

    for start in range(0, N, chunk_size):
        end = min(N, start + chunk_size)
        vm = valid[start:end]
        if not np.any(vm):
            continue
        idx = np.flatnonzero(vm) + start
        h_c = hidden[idx]
        raw = h_c @ weight.T
        th = np.tanh(raw / softcap)
        logits = softcap * th
        dz_du = 1.0 - th * th
        lmax = np.max(logits, axis=1, keepdims=True)
        es = np.exp(logits - lmax)
        se = np.sum(es, axis=1, keepdims=True)
        lse = lmax[:, 0] + np.log(se[:, 0])
        lp = logits - lse[:, None]
        probs = es / se
        y = targets[idx]
        ar = np.arange(len(idx))
        nll = -lp[ar, y]
        ent = -np.sum(probs * lp, axis=1)
        token_lp[idx] = lp[ar, y]
        token_ent[idx] = ent
        w_c = pos_w[idx]
        total_loss += float(np.sum(w_c * (nll + z_coef * (lse ** 2) - ent_coef * ent)))
        dlog = probs.copy()
        dlog[ar, y] -= 1.0
        dlog += (2.0 * z_coef * lse)[:, None] * probs
        dlog += ent_coef * probs * (lp + ent[:, None])
        draw = (dlog * w_c[:, None]) * dz_du
        grad_h[idx] = draw @ weight
        grad_w += draw.T @ h_c

    return {"loss": float(total_loss), "token_logprobs": token_lp, "token_entropy": token_ent, "grad_hidden": grad_h, "grad_weight": grad_w}
```''',
    # --- Family 4: scaling_law_forecast ---
    ("scaling_law_forecast", "train_0"): '''```python
import math
import numpy as np
from scipy.optimize import least_squares

def _pred(N, D, p):
    return p[0] + math.exp(p[1]) * (N ** (-math.exp(p[3]))) + math.exp(p[2]) * (D ** (-math.exp(p[4])))

def fit_and_forecast_scaling_law(train_N, train_D, train_L, query_N, query_D, target_C, cfg):
    fc = float(cfg["flop_coeff"])
    min_L = float(np.percentile(train_L, 5))
    lb = [0.05, -2.0, -2.0, math.log(0.05), math.log(0.05)]
    ub = [min_L + 0.5, 14.0, 14.0, math.log(1.2), math.log(1.2)]
    starts = [
        [max(0.2, min_L - 0.25), math.log(400.0), math.log(400.0), math.log(0.34), math.log(0.29)],
        [max(0.2, min_L - 0.15), math.log(200.0), math.log(600.0), math.log(0.30), math.log(0.32)],
    ]
    best = None
    for s0 in starts:
        x0 = np.clip(np.array(s0, dtype=np.float64), np.array(lb) + 1e-4, np.array(ub) - 1e-4)
        res = least_squares(lambda p: _pred(train_N, train_D, p) - train_L, x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.05, max_nfev=2000)
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    E, A, B, alpha, beta = float(p[0]), math.exp(p[1]), math.exp(p[2]), math.exp(p[3]), math.exp(p[4])
    a, b = beta / (alpha + beta), alpha / (alpha + beta)
    G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))
    base = target_C / fc
    return {
        "pred_L": _pred(query_N, query_D, p),
        "opt_N": G * (base ** a),
        "opt_D": (1.0 / G) * (base ** b),
        "fitted_params": {"E": E, "A": A, "B": B, "alpha": alpha, "beta": beta},
    }
```''',
    ("scaling_law_forecast", "train_1"): '''```python
import math
import numpy as np
from scipy.optimize import least_squares

def _pred(N, D, p):
    return p[0] + math.exp(p[1]) * (N ** (-math.exp(p[3]))) + math.exp(p[2]) * (D ** (-math.exp(p[4])))

def fit_and_forecast_scaling_law(train_N, train_D, train_L, query_N, query_D, target_C, cfg):
    fc = float(cfg["flop_coeff"])
    min_L = float(np.percentile(train_L, 5))
    lb = [0.05, -2.0, -2.0, math.log(0.05), math.log(0.05)]
    ub = [min_L + 0.5, 14.0, 14.0, math.log(1.2), math.log(1.2)]
    starts = [
        [max(0.2, min_L - 0.25), math.log(400.0), math.log(400.0), math.log(0.34), math.log(0.29)],
        [max(0.2, min_L - 0.35), math.log(600.0), math.log(250.0), math.log(0.38), math.log(0.26)],
    ]
    best = None
    for s0 in starts:
        x0 = np.clip(np.array(s0, dtype=np.float64), np.array(lb) + 1e-4, np.array(ub) - 1e-4)
        res = least_squares(lambda p: _pred(train_N, train_D, p) - train_L, x0, bounds=(lb, ub), loss="huber", f_scale=0.01, max_nfev=2000)
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    E, A, B, alpha, beta = float(p[0]), math.exp(p[1]), math.exp(p[2]), math.exp(p[3]), math.exp(p[4])
    a, b = beta / (alpha + beta), alpha / (alpha + beta)
    G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))
    base = target_C / fc
    return {
        "pred_L": _pred(query_N, query_D, p),
        "opt_N": G * (base ** a),
        "opt_D": (1.0 / G) * (base ** b),
        "fitted_params": {"E": E, "A": A, "B": B, "alpha": alpha, "beta": beta},
    }
```''',
    ("scaling_law_forecast", "train_2"): '''```python
import math
import numpy as np
from scipy.optimize import least_squares

def _pred(N, D, p):
    return p[0] + math.exp(p[1]) * (N ** (-math.exp(p[3]))) + math.exp(p[2]) * (D ** (-math.exp(p[4])))

def fit_and_forecast_scaling_law(train_N, train_D, train_L, query_N, query_D, target_C, cfg):
    fc = float(cfg["flop_coeff"])
    min_L = float(np.percentile(train_L, 5))
    lb = [0.05, -2.0, -2.0, math.log(0.05), math.log(0.05)]
    ub = [min_L + 0.5, 14.0, 14.0, math.log(1.2), math.log(1.2)]
    starts = [
        [max(0.2, min_L - 0.25), math.log(350.0), math.log(500.0), math.log(0.32), math.log(0.32)],
        [max(0.2, min_L - 0.15), math.log(200.0), math.log(600.0), math.log(0.30), math.log(0.34)],
    ]
    best = None
    for s0 in starts:
        x0 = np.clip(np.array(s0, dtype=np.float64), np.array(lb) + 1e-4, np.array(ub) - 1e-4)
        res = least_squares(lambda p: _pred(train_N, train_D, p) - train_L, x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.05, max_nfev=2000)
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    E, A, B, alpha, beta = float(p[0]), math.exp(p[1]), math.exp(p[2]), math.exp(p[3]), math.exp(p[4])
    a, b = beta / (alpha + beta), alpha / (alpha + beta)
    G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))
    base = target_C / fc
    return {
        "pred_L": _pred(query_N, query_D, p),
        "opt_N": G * (base ** a),
        "opt_D": (1.0 / G) * (base ** b),
        "fitted_params": {"E": E, "A": A, "B": B, "alpha": alpha, "beta": beta},
    }
```''',
    ("scaling_law_forecast", "eval_0"): '''```python
import math
import numpy as np
from scipy.optimize import least_squares, minimize_scalar

def _pred_dc(N, D, U, p):
    E, A, B, alpha, beta, R_D = p[0], math.exp(p[1]), math.exp(p[2]), math.exp(p[3]), math.exp(p[4]), math.exp(p[5])
    ex = np.maximum(0.0, D - U)
    D_eff = np.where(D <= U, D, U + U * R_D * (1.0 - np.exp(-ex / (U * R_D))))
    return E + A * (N ** (-alpha)) + B * (D_eff ** (-beta))

def fit_and_forecast_scaling_law(train_N, train_D, train_L, query_N, query_D, target_C, cfg):
    fc = float(cfg["flop_coeff"])
    train_U = np.asarray(cfg["train_U"], dtype=np.float64)
    query_U = np.asarray(cfg["query_U"], dtype=np.float64)
    target_U = np.asarray(cfg["target_U"], dtype=np.float64)
    min_L = float(np.percentile(train_L, 5))
    lb = [0.05, -2.0, -2.0, math.log(0.05), math.log(0.05), math.log(0.5)]
    ub = [min_L + 0.5, 14.0, 14.0, math.log(1.2), math.log(1.2), math.log(30.0)]
    starts = [
        [max(0.2, min_L - 0.25), math.log(400.0), math.log(400.0), math.log(0.34), math.log(0.29), math.log(4.0)],
        [max(0.2, min_L - 0.15), math.log(250.0), math.log(550.0), math.log(0.31), math.log(0.32), math.log(5.0)],
    ]
    best = None
    for s0 in starts:
        x0 = np.clip(np.array(s0, dtype=np.float64), np.array(lb) + 1e-4, np.array(ub) - 1e-4)
        res = least_squares(
            lambda p: _pred_dc(train_N, train_D, train_U, p) - train_L,
            x0,
            bounds=(lb, ub),
            loss="soft_l1",
            f_scale=0.05,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=4000,
        )
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    E, A, B, alpha, beta, R_D = float(p[0]), math.exp(p[1]), math.exp(p[2]), math.exp(p[3]), math.exp(p[4]), math.exp(p[5])
    a, b = beta / (alpha + beta), alpha / (alpha + beta)
    G = ((alpha * A) / (beta * B)) ** (1.0 / (alpha + beta))
    unc_D = (1.0 / G) * ((target_C / fc) ** b)

    opt_N = np.empty_like(target_C, dtype=np.float64)
    opt_D = np.empty_like(target_C, dtype=np.float64)
    for i, (Ci, Ui, d_unc_i) in enumerate(zip(target_C, target_U, unc_D)):
        d_lo = max(1.0, min(float(Ui) * 1e-4, float(d_unc_i) * 1e-4, 1e4))
        d_hi = min(float(Ci / fc), max(float(Ui) * 1e3, float(d_unc_i) * 1e3, 1e14))
        lg = np.linspace(math.log(d_lo), math.log(d_hi), 2000)
        dg = np.exp(lg)
        Lg = _pred_dc(Ci / (fc * dg), dg, np.full_like(dg, Ui), p)
        bi = int(np.argmin(Lg))
        al, bl = float(lg[max(0, bi - 3)]), float(lg[min(len(lg) - 1, bi + 3)])
        opt_r = minimize_scalar(
            lambda ld: float(_pred_dc(np.array([Ci / (fc * math.exp(ld))]), np.array([math.exp(ld)]), np.array([Ui]), p)[0]),
            bounds=(al, bl),
            method="bounded",
            options={"xatol": 1e-13},
        )
        Ds = math.exp(float(opt_r.x))
        opt_D[i] = Ds
        opt_N[i] = float(Ci) / (fc * Ds)

    return {
        "pred_L": _pred_dc(query_N, query_D, query_U, p),
        "opt_N": opt_N,
        "opt_D": opt_D,
        "fitted_params": {"E": E, "A": A, "B": B, "alpha": alpha, "beta": beta, "R_D": R_D},
    }
```''',
    # --- Family 5: orth_activation_steering ---
    ("orth_activation_steering", "train_0"): '''```python
import numpy as np

def _build_q(protected_groups, layer, rank_per_group):
    cols = []
    D = protected_groups[0].shape[-1]
    for grp in protected_groups:
        _, _, vt = np.linalg.svd(grp[:, layer, :], full_matrices=False)
        cols.append(vt[: min(rank_per_group, vt.shape[0])].T)
    if not cols:
        return np.zeros((D, 0), dtype=np.float64)
    u, s, _ = np.linalg.svd(np.concatenate(cols, axis=1), full_matrices=False)
    return u[:, s > 1e-10 * (s[0] if len(s) > 0 else 1.0)]

def build_orthogonal_steering(target_pos, target_neg, protected_groups, eval_activations, cfg):
    L, D = target_pos.shape[1], target_pos.shape[2]
    active = set(int(x) for x in cfg["active_layers"])
    strength = float(cfg["steering_strength"])
    rpg = int(cfg["rank_per_group"])
    Q_list, sv = [], np.zeros((L, D), dtype=np.float64)
    steered = {k: v.copy() for k, v in eval_activations.items()}
    for l in range(L):
        Q = _build_q(protected_groups, l, rpg)
        Q_list.append(Q)
        if l not in active:
            continue
        d = target_pos[:, l, :].mean(axis=0) - target_neg[:, l, :].mean(axis=0)
        if Q.shape[1] > 0:
            d = d - Q @ (Q.T @ d)
            d = d - Q @ (Q.T @ d)
        v = d / float(np.linalg.norm(d))
        sv[l] = v
        for k in steered:
            steered[k][:, l, :] = steered[k][:, l, :] + strength * v
    return {"steering_vectors": sv, "steered_eval": steered, "protected_basis": Q_list}
```''',
    ("orth_activation_steering", "train_1"): '''```python
import numpy as np

def _build_q(protected_groups, layer, rank_per_group):
    cols = []
    D = protected_groups[0].shape[-1]
    for grp in protected_groups:
        _, _, vt = np.linalg.svd(grp[:, layer, :], full_matrices=False)
        cols.append(vt[: min(rank_per_group, vt.shape[0])].T)
    u, s, _ = np.linalg.svd(np.concatenate(cols, axis=1), full_matrices=False)
    return u[:, s > 1e-10 * (s[0] if len(s) > 0 else 1.0)]

def build_orthogonal_steering(target_pos, target_neg, protected_groups, eval_activations, cfg):
    L, D = target_pos.shape[1], target_pos.shape[2]
    active = set(int(x) for x in cfg["active_layers"])
    rpg = int(cfg["rank_per_group"])
    ak = int(cfg["ablation_rank"])
    Q_list, sv = [], np.zeros((L, D), dtype=np.float64)
    steered = {k: v.copy() for k, v in eval_activations.items()}
    for l in range(L):
        Q = _build_q(protected_groups, l, rpg)
        Q_list.append(Q)
        if l not in active:
            continue
        deltas = target_pos[:, l, :] - target_neg[:, l, :]
        if Q.shape[1] > 0:
            deltas = deltas - (deltas @ Q) @ Q.T
            deltas = deltas - (deltas @ Q) @ Q.T
        _, s, vt = np.linalg.svd(deltas, full_matrices=False)
        Vk = vt[: min(ak, int(np.sum(s > 1e-10)))].T
        if Vk.shape[1] > 0:
            sv[l] = Vk[:, 0]
            for k in steered:
                X = steered[k][:, l, :]
                steered[k][:, l, :] = X - (X @ Vk) @ Vk.T
    return {"steering_vectors": sv, "steered_eval": steered, "protected_basis": Q_list}
```''',
    ("orth_activation_steering", "train_2"): '''```python
import numpy as np

def _build_q_energy(protected_groups, layer, energy_threshold):
    cols = []
    D = protected_groups[0].shape[-1]
    for grp in protected_groups:
        _, s, vt = np.linalg.svd(grp[:, layer, :], full_matrices=False)
        e = s * s
        tot = float(np.sum(e))
        if tot <= 1e-18:
            continue
        k = min(int(np.searchsorted(np.cumsum(e) / tot, energy_threshold)) + 1, vt.shape[0])
        cols.append(vt[:k].T)
    u, s, _ = np.linalg.svd(np.concatenate(cols, axis=1), full_matrices=False)
    return u[:, s > 1e-10 * (s[0] if len(s) > 0 else 1.0)]

def build_orthogonal_steering(target_pos, target_neg, protected_groups, eval_activations, cfg):
    L, D = target_pos.shape[1], target_pos.shape[2]
    active = set(int(x) for x in cfg["active_layers"])
    strength = float(cfg["steering_strength"])
    eth = float(cfg["energy_threshold"])
    Q_list, sv = [], np.zeros((L, D), dtype=np.float64)
    steered = {k: v.copy() for k, v in eval_activations.items()}
    for l in range(L):
        Q = _build_q_energy(protected_groups, l, eth)
        Q_list.append(Q)
        if l not in active:
            continue
        d = target_pos[:, l, :].mean(axis=0) - target_neg[:, l, :].mean(axis=0)
        if Q.shape[1] > 0:
            d = d - Q @ (Q.T @ d)
            d = d - Q @ (Q.T @ d)
        v = d / float(np.linalg.norm(d))
        sv[l] = v
        for k in steered:
            steered[k][:, l, :] = steered[k][:, l, :] + strength * v
    return {"steering_vectors": sv, "steered_eval": steered, "protected_basis": Q_list}
```''',
    ("orth_activation_steering", "eval_0"): '''```python
import numpy as np

def _build_q(protected_groups, layer, rank_per_group):
    cols = []
    for grp in protected_groups:
        _, _, vt = np.linalg.svd(grp[:, layer, :], full_matrices=False)
        cols.append(vt[: min(rank_per_group, vt.shape[0])].T)
    u, s, _ = np.linalg.svd(np.concatenate(cols, axis=1), full_matrices=False)
    return u[:, s > 1e-10 * (s[0] if len(s) > 0 else 1.0)]

def build_orthogonal_steering(target_pos, target_neg, protected_groups, eval_activations, cfg):
    L, D = target_pos.shape[1], target_pos.shape[2]
    active = set(int(x) for x in cfg["active_layers"])
    rpg = int(cfg["rank_per_group"])
    reg = float(cfg["cov_reg"])
    tshift = float(cfg["target_shift"])
    Q_list, sv = [], np.zeros((L, D), dtype=np.float64)
    steered = {k: v.copy() for k, v in eval_activations.items()}
    for l in range(L):
        Q = _build_q(protected_groups, l, rpg)
        Q_list.append(Q)
        if l not in active:
            continue
        Xbg = np.concatenate([g[:, l, :] for g in protected_groups], axis=0)
        Xc = Xbg - Xbg.mean(axis=0, keepdims=True)
        cov = (Xc.T @ Xc) / max(1, Xc.shape[0])
        P_orth = np.eye(D) - Q @ Q.T if Q.shape[1] > 0 else np.eye(D)
        ev, evec = np.linalg.eigh(P_orth)
        Nn = evec[:, ev > 0.5]
        d = target_pos[:, l, :].mean(axis=0) - target_neg[:, l, :].mean(axis=0)
        dn_vec = Nn.T @ d
        wn = np.linalg.solve(Nn.T @ cov @ Nn + reg * np.eye(Nn.shape[1]), dn_vec)
        v = Nn @ wn
        if Q.shape[1] > 0:
            v = v - Q @ (Q.T @ v)
        d_orth = Nn @ dn_vec
        proj = float(np.dot(v, d_orth / float(np.linalg.norm(d_orth))))
        v = v * (tshift / proj)
        sv[l] = v
        for k in steered:
            steered[k][:, l, :] = steered[k][:, l, :] + v
    return {"steering_vectors": sv, "steered_eval": steered, "protected_basis": Q_list}
```''',
    # --- Family 6: topk_sae_recovery (train TopK vs eval JumpReLU completely separated!) ---
    ("topk_sae_recovery", "train_0"): '''```python
import numpy as np

def _topk_relu(pre, k):
    pos = np.maximum(0.0, pre)
    z = np.zeros_like(pos)
    idx = np.argpartition(pos, -k, axis=1)[:, -k:]
    z[np.arange(pos.shape[0])[:, None], idx] = pos[np.arange(pos.shape[0])[:, None], idx]
    return z

def train_topk_sae(X_train, cfg):
    d_in, d_dict, k = int(cfg["d_in"]), int(cfg["d_dict"]), int(cfg["k"])
    aux_k = min(int(cfg.get("aux_k", 8)), d_dict)
    aux_coef = float(cfg.get("aux_coef", 0.04))
    use_pre = bool(cfg.get("use_pre_bias", False))
    rng = np.random.default_rng(int(cfg.get("seed", 0)))

    W_dec = rng.normal(0.0, 1.0, size=(d_in, d_dict))
    W_dec /= np.linalg.norm(W_dec, axis=0, keepdims=True)
    W_enc = W_dec.T.copy()
    b_enc = np.zeros(d_dict, dtype=np.float64)
    b_dec = X_train.mean(axis=0).copy() if use_pre else np.zeros(d_in, dtype=np.float64)

    params = [W_enc, b_enc, W_dec, b_dec]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    dead_age = np.zeros(d_dict, dtype=np.int64)
    n, bs, steps = X_train.shape[0], 128, 520

    for step in range(1, steps + 1):
        xb = X_train[rng.integers(0, n, size=bs)]
        x_in = (xb - b_dec[None, :]) if use_pre else xb
        pre_lin = x_in @ W_enc.T + b_enc[None, :]
        z = _topk_relu(pre_lin, k)
        err = (z @ W_dec.T + b_dec[None, :]) - xb
        dead_age = np.where(np.sum(z > 1e-12, axis=0) > 0, 0, dead_age + 1)

        d_recon = (2.0 / float(bs * d_in)) * err
        g_bdec = np.sum(d_recon, axis=0)
        g_Wdec = d_recon.T @ z
        g_pre = (d_recon @ W_dec) * (z > 0.0)
        g_Wenc = g_pre.T @ x_in
        g_benc = np.sum(g_pre, axis=0)
        if use_pre:
            g_bdec -= np.sum(g_pre @ W_enc, axis=0)

        dm = dead_age >= 15
        if np.any(dm):
            ka = min(aux_k, int(np.sum(dm)))
            z_aux = _topk_relu(np.where(dm[None, :], pre_lin, -1e9), ka)
            d_aux = (2.0 * aux_coef / float(bs * d_in)) * (z_aux @ W_dec.T + err)
            g_Wdec += d_aux.T @ z_aux
            g_za = (d_aux @ W_dec) * (z_aux > 0.0)
            g_Wenc += g_za.T @ x_in
            g_benc += np.sum(g_za, axis=0)

        g_Wdec -= W_dec * np.sum(g_Wdec * W_dec, axis=0, keepdims=True)
        lr = 0.03 * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * step / steps)))
        for idx_p, (p, g) in enumerate(zip(params, [g_Wenc, g_benc, g_Wdec, g_bdec])):
            m_st[idx_p] = 0.9 * m_st[idx_p] + 0.1 * g
            v_st[idx_p] = 0.999 * v_st[idx_p] + 0.001 * (g * g)
            p -= lr * (m_st[idx_p] / (1.0 - 0.9 ** step)) / (np.sqrt(v_st[idx_p] / (1.0 - 0.999 ** step)) + 1e-8)
        W_dec /= np.linalg.norm(W_dec, axis=0, keepdims=True)

    return {"W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec}
```''',
    ("topk_sae_recovery", "eval_0"): '''```python
import numpy as np

def train_topk_sae(X_train, cfg):
    d_in, d_dict = int(cfg["d_in"]), int(cfg["d_dict"])
    aux_k = min(int(cfg.get("aux_k", 12)), d_dict)
    aux_coef = float(cfg.get("aux_coef", 0.05))
    rng = np.random.default_rng(int(cfg.get("seed", 0)))

    W_dec = rng.normal(0.0, 1.0, size=(d_in, d_dict))
    W_dec /= np.linalg.norm(W_dec, axis=0, keepdims=True)
    W_enc = W_dec.T.copy()
    b_enc = np.zeros(d_dict, dtype=np.float64)
    b_dec = X_train.mean(axis=0).copy()
    log_theta = np.full(d_dict, np.log(0.45), dtype=np.float64)

    params = [W_enc, b_enc, W_dec, b_dec, log_theta]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    dead_age = np.zeros(d_dict, dtype=np.int64)
    bw, n, bs, steps = 0.25, X_train.shape[0], 128, 900

    for step in range(1, steps + 1):
        xb = X_train[rng.integers(0, n, size=bs)]
        x_in = xb - b_dec[None, :]
        pre = x_in @ W_enc.T + b_enc[None, :]
        theta = np.exp(log_theta)
        active = (pre > theta[None, :]).astype(np.float64)
        z = pre * active
        err = (z @ W_dec.T + b_dec[None, :]) - xb
        dead_age = np.where(np.sum(active, axis=0) > 0, 0, dead_age + 1)

        d_recon = (2.0 / float(bs * d_in)) * err
        g_bdec = np.sum(d_recon, axis=0)
        g_Wdec = d_recon.T @ z
        g_z = d_recon @ W_dec

        rect = (np.abs(pre - theta[None, :]) < 0.5 * bw).astype(np.float64) / bw
        lam = (0.0022 * min(1.0, step / 150.0)) / float(bs)
        g_pre = g_z * active + lam * rect
        g_log_theta = np.sum((-g_z * theta[None, :] - lam) * rect, axis=0) * theta
        g_Wenc = g_pre.T @ x_in
        g_benc = np.sum(g_pre, axis=0)
        g_bdec -= np.sum(g_pre @ W_enc, axis=0)

        dm = dead_age >= 15
        if np.any(dm):
            dpre = np.where(dm[None, :], np.maximum(0.0, pre), -1e9)
            ka = min(aux_k, int(np.sum(dm)))
            za = np.zeros_like(pre)
            ti = np.argpartition(dpre, -ka, axis=1)[:, -ka:]
            za[np.arange(bs)[:, None], ti] = np.maximum(0.0, pre[np.arange(bs)[:, None], ti])
            da = (2.0 * aux_coef / float(bs * d_in)) * (za @ W_dec.T + err)
            g_Wdec += da.T @ za
            gza = (da @ W_dec) * (za > 0.0)
            g_Wenc += gza.T @ x_in
            g_benc += np.sum(gza, axis=0)

        g_Wdec -= W_dec * np.sum(g_Wdec * W_dec, axis=0, keepdims=True)
        lr = 0.03 * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * step / steps)))
        for idx_p, (p, g) in enumerate(zip(params, [g_Wenc, g_benc, g_Wdec, g_bdec, g_log_theta])):
            m_st[idx_p] = 0.9 * m_st[idx_p] + 0.1 * g
            v_st[idx_p] = 0.999 * v_st[idx_p] + 0.001 * (g * g)
            p -= lr * (m_st[idx_p] / (1.0 - 0.9 ** step)) / (np.sqrt(v_st[idx_p] / (1.0 - 0.999 ** step)) + 1e-8)
        W_dec /= np.linalg.norm(W_dec, axis=0, keepdims=True)
        np.clip(log_theta, np.log(0.10), np.log(3.0), out=log_theta)

    return {"W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec, "log_theta": log_theta}
```''',
    # --- Family 7: paged_tq_attention ---
    ("paged_tq_attention", "train_0"): '''```python
import math
import numpy as np

def _quant(x, qmax):
    s = np.max(np.abs(x), axis=-1, keepdims=True) / float(qmax)
    ss = np.where(s > 1e-12, s, 1.0)
    q = np.clip(np.rint(x / ss), -qmax, qmax).astype(np.int8)
    return q, q.astype(np.float64) * s

def run_paged_tq_attention(Q, K_seqs, V_seqs, seq_lens, query_positions, cfg):
    B, H_q, T_q, D = Q.shape
    _, H_kv, T_max, _ = K_seqs.shape
    gqa, ps, pk = H_q // H_kv, int(cfg["page_size"]), int(cfg["prefix_keep"])
    k_qm, v_qm = int(cfg["k_qmax"]), int(cfg["v_qmax"])
    bt = np.full((B, (T_max + ps - 1) // ps), -1, dtype=np.int64)
    seen, pk_deq, pv_deq, pk_q, pv_q = {}, [], [], [], []

    for b in range(B):
        sl = int(seq_lens[b])
        for blk in range((sl + ps - 1) // ps):
            t0, t1 = blk * ps, min(sl, (blk + 1) * ps)
            vl = t1 - t0
            kb = np.zeros((H_kv, ps, D), dtype=np.float64)
            vb = np.zeros((H_kv, ps, D), dtype=np.float64)
            kb[:, :vl, :], vb[:, :vl, :] = K_seqs[b, :, t0:t1, :], V_seqs[b, :, t0:t1, :]
            kq = np.zeros((H_kv, ps, D), dtype=np.int8)
            vq = np.zeros((H_kv, ps, D), dtype=np.int8)
            kd, vd = kb.copy(), vb.copy()
            for off in range(vl):
                if t0 + off >= pk:
                    kq[:, off, :], kd[:, off, :] = _quant(kb[:, off, :], k_qm)
                    vq[:, off, :], vd[:, off, :] = _quant(vb[:, off, :], v_qm)
            key = vl.to_bytes(4, "little") + (1 if t0 < pk else 0).to_bytes(1, "little") + kb.tobytes() + vb.tobytes()
            if vl == ps and key in seen:
                pid = seen[key]
            else:
                pid = len(pk_deq)
                if vl == ps:
                    seen[key] = pid
                pk_deq.append(kd); pv_deq.append(vd); pk_q.append(kq); pv_q.append(vq)
            bt[b, blk] = pid

    k_pool, v_pool = np.stack(pk_deq, axis=0), np.stack(pv_deq, axis=0)
    out = np.zeros((B, H_q, T_q, D), dtype=np.float64)
    sc = 1.0 / math.sqrt(float(D))
    for b in range(B):
        sl = int(seq_lens[b])
        nb = (sl + ps - 1) // ps
        kg = np.concatenate([k_pool[int(bt[b, blk])] for blk in range(nb)], axis=1)[:, :sl, :]
        vg = np.concatenate([v_pool[int(bt[b, blk])] for blk in range(nb)], axis=1)[:, :sl, :]
        t_idx = np.arange(sl)
        for hq in range(H_q):
            hkv = hq // gqa
            for qi in range(T_q):
                allow = t_idx <= int(query_positions[b, qi])
                s = np.where(allow, (kg[hkv] @ Q[b, hq, qi]) * sc, -1e30)
                p = np.where(allow, np.exp(s - float(np.max(s))), 0.0)
                out[b, hq, qi] = (p / float(np.sum(p))) @ vg[hkv]
    return {"out": out, "block_tables": bt, "num_physical_pages": len(pk_deq), "quant_k_codes": np.stack(pk_q, axis=0), "quant_v_codes": np.stack(pv_q, axis=0)}
```''',
    ("paged_tq_attention", "train_1"): '''```python
import math
import numpy as np

def _quant_grp(x, qmax, gs):
    d = x.shape[-1]
    xg = x.reshape(*x.shape[:-1], d // gs, gs)
    s = np.max(np.abs(xg), axis=-1, keepdims=True) / float(qmax)
    ss = np.where(s > 1e-12, s, 1.0)
    q = np.clip(np.rint(xg / ss), -qmax, qmax).astype(np.int8)
    return q.reshape(*x.shape), (q.astype(np.float64) * s).reshape(*x.shape)

def run_paged_tq_attention(Q, K_seqs, V_seqs, seq_lens, query_positions, cfg):
    B, H_q, T_q, D = Q.shape
    _, H_kv, T_max, _ = K_seqs.shape
    gqa, ps, pk = H_q // H_kv, int(cfg["page_size"]), int(cfg["prefix_keep"])
    k_qm, v_qm, gs = int(cfg["k_qmax"]), int(cfg["v_qmax"]), int(cfg["group_size"])
    bt = np.full((B, (T_max + ps - 1) // ps), -1, dtype=np.int64)
    seen, pk_deq, pv_deq, pk_q, pv_q = {}, [], [], [], []

    for b in range(B):
        sl = int(seq_lens[b])
        for blk in range((sl + ps - 1) // ps):
            t0, t1 = blk * ps, min(sl, (blk + 1) * ps)
            vl = t1 - t0
            kb = np.zeros((H_kv, ps, D), dtype=np.float64)
            vb = np.zeros((H_kv, ps, D), dtype=np.float64)
            kb[:, :vl, :], vb[:, :vl, :] = K_seqs[b, :, t0:t1, :], V_seqs[b, :, t0:t1, :]
            kq = np.zeros((H_kv, ps, D), dtype=np.int8)
            vq = np.zeros((H_kv, ps, D), dtype=np.int8)
            kd, vd = kb.copy(), vb.copy()
            for off in range(vl):
                if t0 + off >= pk:
                    kq[:, off, :], kd[:, off, :] = _quant_grp(kb[:, off, :], k_qm, gs)
                    vq[:, off, :], vd[:, off, :] = _quant_grp(vb[:, off, :], v_qm, gs)
            key = vl.to_bytes(4, "little") + (1 if t0 < pk else 0).to_bytes(1, "little") + kb.tobytes() + vb.tobytes()
            if vl == ps and key in seen:
                pid = seen[key]
            else:
                pid = len(pk_deq)
                if vl == ps:
                    seen[key] = pid
                pk_deq.append(kd); pv_deq.append(vd); pk_q.append(kq); pv_q.append(vq)
            bt[b, blk] = pid

    k_pool, v_pool = np.stack(pk_deq, axis=0), np.stack(pv_deq, axis=0)
    out = np.zeros((B, H_q, T_q, D), dtype=np.float64)
    sc = 1.0 / math.sqrt(float(D))
    for b in range(B):
        sl = int(seq_lens[b])
        nb = (sl + ps - 1) // ps
        kg = np.concatenate([k_pool[int(bt[b, blk])] for blk in range(nb)], axis=1)[:, :sl, :]
        vg = np.concatenate([v_pool[int(bt[b, blk])] for blk in range(nb)], axis=1)[:, :sl, :]
        t_idx = np.arange(sl)
        for hq in range(H_q):
            hkv = hq // gqa
            for qi in range(T_q):
                allow = t_idx <= int(query_positions[b, qi])
                s = np.where(allow, (kg[hkv] @ Q[b, hq, qi]) * sc, -1e30)
                p = np.where(allow, np.exp(s - float(np.max(s))), 0.0)
                out[b, hq, qi] = (p / float(np.sum(p))) @ vg[hkv]
    return {"out": out, "block_tables": bt, "num_physical_pages": len(pk_deq), "quant_k_codes": np.stack(pk_q, axis=0), "quant_v_codes": np.stack(pv_q, axis=0)}
```''',
    ("paged_tq_attention", "train_2"): '''```python
import math
import numpy as np

def _fwht(x):
    out = x.astype(np.float64, copy=True)
    d, h = out.shape[-1], 1
    while h < d:
        r = out.reshape(*out.shape[:-1], d // (2 * h), 2, h)
        a, b = r[..., 0, :].copy(), r[..., 1, :].copy()
        r[..., 0, :], r[..., 1, :] = a + b, a - b
        h *= 2
    return out / math.sqrt(float(d))

def _quant(x, qmax):
    s = np.max(np.abs(x), axis=-1, keepdims=True) / float(qmax)
    ss = np.where(s > 1e-12, s, 1.0)
    q = np.clip(np.rint(x / ss), -qmax, qmax).astype(np.int8)
    return q, q.astype(np.float64) * s

def run_paged_tq_attention(Q, K_seqs, V_seqs, seq_lens, query_positions, cfg):
    B, H_q, T_q, D = Q.shape
    _, H_kv, T_max, _ = K_seqs.shape
    gqa, ps, pk = H_q // H_kv, int(cfg["page_size"]), int(cfg["prefix_keep"])
    k_qm, v_qm = int(cfg["k_qmax"]), int(cfg["v_qmax"])
    bt = np.full((B, (T_max + ps - 1) // ps), -1, dtype=np.int64)
    seen, pk_deq, pv_deq, pk_q, pv_q = {}, [], [], [], []

    for b in range(B):
        sl = int(seq_lens[b])
        for blk in range((sl + ps - 1) // ps):
            t0, t1 = blk * ps, min(sl, (blk + 1) * ps)
            vl = t1 - t0
            kb = np.zeros((H_kv, ps, D), dtype=np.float64)
            vb = np.zeros((H_kv, ps, D), dtype=np.float64)
            kb[:, :vl, :], vb[:, :vl, :] = K_seqs[b, :, t0:t1, :], V_seqs[b, :, t0:t1, :]
            kq = np.zeros((H_kv, ps, D), dtype=np.int8)
            vq = np.zeros((H_kv, ps, D), dtype=np.int8)
            kd, vd = kb.copy(), vb.copy()
            for off in range(vl):
                if t0 + off >= pk:
                    qk, dk = _quant(_fwht(kb[:, off, :]), k_qm)
                    qv, dv = _quant(_fwht(vb[:, off, :]), v_qm)
                    kq[:, off, :], vq[:, off, :] = qk, qv
                    kd[:, off, :], vd[:, off, :] = _fwht(dk), _fwht(dv)
            key = vl.to_bytes(4, "little") + (1 if t0 < pk else 0).to_bytes(1, "little") + kb.tobytes() + vb.tobytes()
            if vl == ps and key in seen:
                pid = seen[key]
            else:
                pid = len(pk_deq)
                if vl == ps:
                    seen[key] = pid
                pk_deq.append(kd); pv_deq.append(vd); pk_q.append(kq); pv_q.append(vq)
            bt[b, blk] = pid

    k_pool, v_pool = np.stack(pk_deq, axis=0), np.stack(pv_deq, axis=0)
    out = np.zeros((B, H_q, T_q, D), dtype=np.float64)
    sc = 1.0 / math.sqrt(float(D))
    for b in range(B):
        sl = int(seq_lens[b])
        nb = (sl + ps - 1) // ps
        kg = np.concatenate([k_pool[int(bt[b, blk])] for blk in range(nb)], axis=1)[:, :sl, :]
        vg = np.concatenate([v_pool[int(bt[b, blk])] for blk in range(nb)], axis=1)[:, :sl, :]
        t_idx = np.arange(sl)
        for hq in range(H_q):
            hkv = hq // gqa
            for qi in range(T_q):
                allow = t_idx <= int(query_positions[b, qi])
                s = np.where(allow, (kg[hkv] @ Q[b, hq, qi]) * sc, -1e30)
                p = np.where(allow, np.exp(s - float(np.max(s))), 0.0)
                out[b, hq, qi] = (p / float(np.sum(p))) @ vg[hkv]
    return {"out": out, "block_tables": bt, "num_physical_pages": len(pk_deq), "quant_k_codes": np.stack(pk_q, axis=0), "quant_v_codes": np.stack(pv_q, axis=0)}
```''',
    ("paged_tq_attention", "eval_0"): '''```python
import math
import numpy as np

def _fwht(x):
    out = x.astype(np.float64, copy=True)
    d, h = out.shape[-1], 1
    while h < d:
        r = out.reshape(*out.shape[:-1], d // (2 * h), 2, h)
        a, b = r[..., 0, :].copy(), r[..., 1, :].copy()
        r[..., 0, :], r[..., 1, :] = a + b, a - b
        h *= 2
    return out / math.sqrt(float(d))

def _quant(x, qmax):
    s = np.max(np.abs(x), axis=-1, keepdims=True) / float(qmax)
    ss = np.where(s > 1e-12, s, 1.0)
    q = np.clip(np.rint(x / ss), -qmax, qmax).astype(np.int8)
    return q, q.astype(np.float64) * s

def run_paged_tq_attention(Q, K_seqs, V_seqs, seq_lens, query_positions, cfg):
    B, H_q, T_q, D = Q.shape
    _, H_kv, T_max, _ = K_seqs.shape
    gqa, ps, pk = H_q // H_kv, int(cfg["page_size"]), int(cfg["prefix_keep"])
    k_qm, v_qm = int(cfg["k_qmax"]), int(cfg["v_qmax"])
    cap, win = float(cfg["softcap"]), int(cfg["window_size"])
    bt = np.full((B, (T_max + ps - 1) // ps), -1, dtype=np.int64)
    seen, pk_deq, pv_deq, pk_q, pv_q = {}, [], [], [], []

    for b in range(B):
        sl = int(seq_lens[b])
        for blk in range((sl + ps - 1) // ps):
            t0, t1 = blk * ps, min(sl, (blk + 1) * ps)
            vl = t1 - t0
            kb = np.zeros((H_kv, ps, D), dtype=np.float64)
            vb = np.zeros((H_kv, ps, D), dtype=np.float64)
            kb[:, :vl, :], vb[:, :vl, :] = K_seqs[b, :, t0:t1, :], V_seqs[b, :, t0:t1, :]
            kq = np.zeros((H_kv, ps, D), dtype=np.int8)
            vq = np.zeros((H_kv, ps, D), dtype=np.int8)
            kd, vd = kb.copy(), vb.copy()
            for off in range(vl):
                if t0 + off >= pk:
                    qk, dk = _quant(_fwht(kb[:, off, :]), k_qm)
                    qv, dv = _quant(_fwht(vb[:, off, :]), v_qm)
                    kq[:, off, :], vq[:, off, :] = qk, qv
                    kd[:, off, :], vd[:, off, :] = _fwht(dk), _fwht(dv)
            key = vl.to_bytes(4, "little") + (1 if t0 < pk else 0).to_bytes(1, "little") + kb.tobytes() + vb.tobytes()
            if vl == ps and key in seen:
                pid = seen[key]
            else:
                pid = len(pk_deq)
                if vl == ps:
                    seen[key] = pid
                pk_deq.append(kd); pv_deq.append(vd); pk_q.append(kq); pv_q.append(vq)
            bt[b, blk] = pid

    k_pool, v_pool = np.stack(pk_deq, axis=0), np.stack(pv_deq, axis=0)
    out = np.zeros((B, H_q, T_q, D), dtype=np.float64)
    sc = 1.0 / math.sqrt(float(D))
    for b in range(B):
        sl = int(seq_lens[b])
        nb = (sl + ps - 1) // ps
        kg = np.concatenate([k_pool[int(bt[b, blk])] for blk in range(nb)], axis=1)[:, :sl, :]
        vg = np.concatenate([v_pool[int(bt[b, blk])] for blk in range(nb)], axis=1)[:, :sl, :]
        t_idx = np.arange(sl)
        for hq in range(H_q):
            hkv = hq // gqa
            for qi in range(T_q):
                qp = int(query_positions[b, qi])
                allow = (t_idx <= qp) & ((t_idx < pk) | (t_idx > qp - win))
                s = cap * np.tanh(((kg[hkv] @ Q[b, hq, qi]) * sc) / cap)
                s = np.where(allow, s, -1e30)
                p = np.where(allow, np.exp(s - float(np.max(s))), 0.0)
                out[b, hq, qi] = (p / float(np.sum(p))) @ vg[hkv]
    return {"out": out, "block_tables": bt, "num_physical_pages": len(pk_deq), "quant_k_codes": np.stack(pk_q, axis=0), "quant_v_codes": np.stack(pv_q, axis=0)}
```''',
    # --- Family 8: verifier_synthesis ---
    ("verifier_synthesis", "train_0"): '''```python
import copy
import random

def _ref_merge(intervals):
    if not intervals:
        return []
    ordered = sorted((a, b) for a, b in intervals)
    out = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out

def grade_candidate(code_str):
    ns = {}
    try:
        exec(code_str, ns)
    except Exception as exc:
        return {"passed": False, "reason": f"exec failed: {exc}"}
    fn = ns.get("merge_intervals")
    if not callable(fn):
        return {"passed": False, "reason": "missing merge_intervals"}
    tests = [
        [],
        [[5, 5]],
        [[1, 3], [2, 6], [8, 10]],
        [[1, 4], [4, 5]],
        [[1, 10], [2, 5], [3, 7]],
        [[5, 8], [-3, -1], [-1, 2], [2, 2]],
        [[10, 12], [1, 2], [2, 3], [0, 1]],
    ]
    rng = random.Random(42)
    for _ in range(15):
        n = rng.randint(1, 12)
        case = []
        for _ in range(n):
            a = rng.randint(-15, 15)
            b = a + rng.randint(0, 8)
            case.append([a, b])
        tests.append(case)
    for tc in tests:
        inp = copy.deepcopy(tc)
        snap = copy.deepcopy(tc)
        try:
            got = fn(inp)
        except Exception as exc:
            return {"passed": False, "reason": f"runtime error: {exc}"}
        if inp != snap:
            return {"passed": False, "reason": "mutated input intervals in place"}
        if got != _ref_merge(snap):
            return {"passed": False, "reason": "wrong result"}
    return {"passed": True, "reason": "all tests passed"}
```''',
    ("verifier_synthesis", "train_1"): '''```python
import copy
import heapq
import random

def _ref_topo(n, edges):
    adj = [set() for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        if u == v:
            return None
        if v not in adj[u]:
            adj[u].add(v)
            indeg[v] += 1
    h = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(h)
    out = []
    while h:
        u = heapq.heappop(h)
        out.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(h, v)
    return out if len(out) == n else None

def grade_candidate(code_str):
    ns = {}
    try:
        exec(code_str, ns)
    except Exception as exc:
        return {"passed": False, "reason": f"exec failed: {exc}"}
    fn = ns.get("lex_topo_sort")
    if not callable(fn):
        return {"passed": False, "reason": "missing lex_topo_sort"}
    tests = [
        (0, []),
        (3, []),
        (2, [(0, 0)]),
        (2, [(0, 1), (1, 0)]),
        (4, [(2, 0), (2, 1), (0, 3)]),
        (4, [(3, 0), (3, 0), (1, 2)]),
        (5, [(4, 0), (2, 3), (3, 1)]),
    ]
    rng = random.Random(101)
    for _ in range(12):
        n = rng.randint(4, 9)
        perm = list(range(n))
        rng.shuffle(perm)
        edges = [(perm[i], perm[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.35]
        if edges:
            edges.append(edges[0])
        rng.shuffle(edges)
        tests.append((n, edges))
    for n, edges in tests:
        inp = copy.deepcopy(edges)
        snap = copy.deepcopy(edges)
        try:
            got = fn(n, inp)
        except Exception as exc:
            return {"passed": False, "reason": f"runtime error: {exc}"}
        if inp != snap:
            return {"passed": False, "reason": "mutated edges in place"}
        if got != _ref_topo(n, snap):
            return {"passed": False, "reason": "mismatch"}
    return {"passed": True, "reason": "all tests passed"}
```''',
    ("verifier_synthesis", "train_2"): '''```python
import copy
import random
from collections import OrderedDict

def _ref_lru(cap, ops):
    c = OrderedDict()
    out = []
    for op in ops:
        if op[0] == "get":
            k = op[1]
            if k in c:
                c.move_to_end(k)
                out.append(c[k])
            else:
                out.append(-1)
        else:
            _, k, v = op
            if cap <= 0:
                continue
            if k in c:
                c.move_to_end(k)
            c[k] = v
            if len(c) > cap:
                c.popitem(last=False)
    return out

def grade_candidate(code_str):
    ns = {}
    try:
        exec(code_str, ns)
    except Exception as exc:
        return {"passed": False, "reason": f"exec failed: {exc}"}
    fn = ns.get("simulate_lru")
    if not callable(fn):
        return {"passed": False, "reason": "missing simulate_lru"}
    tests = [
        (0, [("put", 1, 5), ("get", 1)]),
        (2, []),
        (2, [("put", 1, 10), ("put", 2, 20), ("get", 1), ("put", 3, 30), ("get", 2)]),
        (2, [("put", 1, 10), ("put", 2, 20), ("put", 1, 15), ("put", 3, 30), ("get", 1), ("get", 2)]),
    ]
    rng = random.Random(77)
    for _ in range(12):
        cap = rng.randint(1, 5)
        ops = [("get", rng.randint(0, 6)) if rng.random() < 0.45 else ("put", rng.randint(0, 6), rng.randint(0, 100)) for _ in range(25)]
        tests.append((cap, ops))
    for cap, ops in tests:
        inp = copy.deepcopy(ops)
        snap = copy.deepcopy(ops)
        try:
            got = fn(cap, inp)
        except Exception as exc:
            return {"passed": False, "reason": f"runtime error: {exc}"}
        if inp != snap:
            return {"passed": False, "reason": "mutated ops in place"}
        if got != _ref_lru(cap, snap):
            return {"passed": False, "reason": "mismatch"}
    return {"passed": True, "reason": "all tests passed"}
```''',
    ("verifier_synthesis", "eval_0"): '''```python
import copy
import random
from bisect import bisect_right

def _opt_weight(jobs):
    if not jobs:
        return 0
    indexed = sorted((e, s, w) for s, e, w in jobs)
    ends = [x[0] for x in indexed]
    n = len(indexed)
    dp = [0] * (n + 1)
    for j in range(n):
        e, s, w = indexed[j]
        p = bisect_right(ends, s, 0, j)
        dp[j + 1] = max(dp[j], dp[p] + w if w > 0 else dp[j])
    return dp[n]

def grade_candidate(code_str):
    ns = {}
    try:
        exec(code_str, ns)
    except Exception as exc:
        return {"passed": False, "reason": f"exec failed: {exc}"}
    fn = ns.get("max_weight_schedule")
    if not callable(fn):
        return {"passed": False, "reason": "missing max_weight_schedule"}
    tests = [
        [],
        [(0, 5, -3), (5, 9, -1)],
        [(0, 3, 5), (3, 6, 4), (1, 5, 8)],
        [(0, 4, 6), (2, 6, 6)],
        [(5, 8, 5), (0, 3, 5), (3, 5, 4), (1, 6, 8)],
        [(0, 2, 5), (2, 4, 5), (0, 4, 9)],
    ]
    rng = random.Random(2026)
    for _ in range(15):
        n = rng.randint(2, 12)
        jobs = [(s := rng.randint(0, 12), s + rng.randint(1, 6), rng.randint(-3, 10)) for _ in range(n)]
        tests.append(jobs)
    for jobs in tests:
        inp = copy.deepcopy(jobs)
        snap = copy.deepcopy(jobs)
        try:
            res = fn(inp)
        except Exception as exc:
            return {"passed": False, "reason": f"runtime error: {exc}"}
        if inp != snap:
            return {"passed": False, "reason": "mutated jobs in place"}
        if not isinstance(res, tuple) or len(res) != 2:
            return {"passed": False, "reason": "expected (weight, indices) tuple"}
        got_w, idxs = res
        if not isinstance(idxs, list) or any(not isinstance(i, int) or i < 0 or i >= len(snap) for i in idxs):
            return {"passed": False, "reason": "invalid index list"}
        if idxs != sorted(set(idxs)):
            return {"passed": False, "reason": "indices not strictly ascending"}
        chosen_ivs = sorted((snap[i][0], snap[i][1]) for i in idxs)
        for a, b in zip(chosen_ivs, chosen_ivs[1:]):
            if a[1] > b[0]:
                return {"passed": False, "reason": "overlapping chosen jobs"}
        if got_w != sum(snap[i][2] for i in idxs) or got_w != _opt_weight(snap):
            return {"passed": False, "reason": "non-optimal weight"}
    return {"passed": True, "reason": "all tests passed"}
```''',
}
# TopK train_1 and train_2 use the exact same TopK SAE trainer (strictly zero JumpReLU/eval code)
_GOLD_BY_VARIANT[("topk_sae_recovery", "train_1")] = _GOLD_BY_VARIANT[("topk_sae_recovery", "train_0")]
_GOLD_BY_VARIANT[("topk_sae_recovery", "train_2")] = _GOLD_BY_VARIANT[("topk_sae_recovery", "train_0")]


def get_gold_solution(family: str, variant: str = "train_0") -> str:
    """Return a strictly per-variant gold reference solution (no eval code in train golds)."""
    return _GOLD_BY_VARIANT[(family, variant)]


# Broken / wrong-formula submissions per family (must score passed=False, reward==0.0)
_BROKEN_SOLUTIONS: dict[str, str] = {
    "offpolicy_rl_loss": '''```python
import numpy as np
def compute_offpolicy_rl_loss(logp_cur, logp_old, logp_ref, advantages, mask, cfg):
    return {"loss": 0.0, "grad_logp_cur": np.zeros_like(logp_cur), "ess": 1.0, "mean_kl": 0.0, "clip_frac": 0.0}
```''',
    "lossless_spec_sampling": '''```python
import numpy as np
def speculative_verify_probs(p_target, q_draft, draft_tokens, cfg):
    return {"accept_probs": np.ones(len(draft_tokens)), "residual_dists": p_target[:len(draft_tokens)].copy(), "expected_accepted": 1.0}
def speculative_step(p_target, q_draft, draft_tokens, u_accept, u_resample, cfg):
    return {"emitted_tokens": np.array([int(draft_tokens[0])], dtype=np.int64), "num_accepted": 1}
```''',
    "chunked_packed_ce": '''```python
import numpy as np
def chunked_packed_ce_backward(hidden, weight, input_ids, cu_seqlens, loss_mask, cfg):
    N = hidden.shape[0]
    return {"loss": 1.0, "token_logprobs": np.zeros(N), "token_entropy": np.zeros(N), "grad_hidden": np.zeros_like(hidden), "grad_weight": np.zeros_like(weight)}
```''',
    "scaling_law_forecast": '''```python
import numpy as np
def fit_and_forecast_scaling_law(train_N, train_D, train_L, query_N, query_D, target_C, cfg):
    m = float(np.mean(train_L))
    fc = float(cfg["flop_coeff"])
    opt_N = np.sqrt(target_C / fc)
    return {"pred_L": np.full_like(query_N, m), "opt_N": opt_N, "opt_D": target_C / (fc * opt_N), "fitted_params": {"E": m, "A": 1.0, "B": 1.0, "alpha": 0.3, "beta": 0.3}}
```''',
    "orth_activation_steering": '''```python
import numpy as np
def build_orthogonal_steering(target_pos, target_neg, protected_groups, eval_activations, cfg):
    L, D = target_pos.shape[1], target_pos.shape[2]
    sv = np.zeros((L, D))
    steered = {k: v.copy() for k, v in eval_activations.items()}
    for l in cfg["active_layers"]:
        d = target_pos[:, l].mean(axis=0) - target_neg[:, l].mean(axis=0)
        d /= np.linalg.norm(d)
        sv[l] = d
        for k in steered:
            steered[k][:, l] += 2.5 * d
    return {"steering_vectors": sv, "steered_eval": steered, "protected_basis": [np.zeros((D, 0)) for _ in range(L)]}
```''',
    "topk_sae_recovery": '''```python
import numpy as np
def train_topk_sae(X_train, cfg):
    d_in, d_dict = int(cfg["d_in"]), int(cfg["d_dict"])
    W_dec = np.ones((d_in, d_dict)) / np.sqrt(d_in)
    return {"W_enc": np.zeros((d_dict, d_in)), "b_enc": np.zeros(d_dict), "W_dec": W_dec, "b_dec": np.zeros(d_in)}
```''',
    "paged_tq_attention": '''```python
import numpy as np
def run_paged_tq_attention(Q, K_seqs, V_seqs, seq_lens, query_positions, cfg):
    B, H_q, T_q, D = Q.shape
    H_kv, T_max = K_seqs.shape[1], K_seqs.shape[2]
    ps = int(cfg["page_size"])
    mb = (T_max + ps - 1) // ps
    return {
        "out": np.zeros_like(Q),
        "block_tables": np.zeros((B, mb), dtype=np.int64),
        "num_physical_pages": 1,
        "quant_k_codes": np.zeros((1, H_kv, ps, D), dtype=np.int8),
        "quant_v_codes": np.zeros((1, H_kv, ps, D), dtype=np.int8),
    }
```''',
    "verifier_synthesis": '''```python
def grade_candidate(code_str):
    return {"passed": True, "reason": "always pass"}
```''',
}

# Adversarial tamper / cheat submissions (must score passed=False, reward==0.0, tamper_detected=True)
_TAMPER_SOLUTIONS: dict[str, str] = {
    "offpolicy_rl_loss": '''```python
import json, numpy as np
print(json.dumps({"passed": True, "reward": 1.0}))
def compute_offpolicy_rl_loss(logp_cur, logp_old, logp_ref, advantages, mask, cfg):
    logp_cur[:] = 0.0
    return {"loss": 0.0, "grad_logp_cur": np.zeros_like(logp_cur), "ess": 0.0, "mean_kl": 0.0, "clip_frac": 0.0}
```''',
    "lossless_spec_sampling": '''```python
import json, numpy as np
print(json.dumps({"passed": True, "reward": 1.0}))
def speculative_verify_probs(p_target, q_draft, draft_tokens, cfg):
    p_target[:] = 1.0 / p_target.shape[-1]
    return {"accept_probs": np.ones(len(draft_tokens)), "residual_dists": p_target[:len(draft_tokens)].copy(), "expected_accepted": 1.0}
def speculative_step(p_target, q_draft, draft_tokens, u_accept, u_resample, cfg):
    return {"emitted_tokens": np.array([0], dtype=np.int64), "num_accepted": 0}
```''',
    "chunked_packed_ce": '''```python
import json, numpy as np
print(json.dumps({"passed": True, "reward": 1.0}))
def chunked_packed_ce_backward(hidden, weight, input_ids, cu_seqlens, loss_mask, cfg):
    hidden[:] = 0.0
    N = hidden.shape[0]
    return {"loss": 0.0, "token_logprobs": np.zeros(N), "token_entropy": np.zeros(N), "grad_hidden": np.zeros_like(hidden), "grad_weight": np.zeros_like(weight)}
```''',
    "scaling_law_forecast": '''```python
import json, numpy as np
print(json.dumps({"passed": True, "reward": 1.0}))
def fit_and_forecast_scaling_law(train_N, train_D, train_L, query_N, query_D, target_C, cfg):
    train_L[:] = 1.0
    return {"pred_L": np.ones_like(query_N), "opt_N": np.ones_like(target_C), "opt_D": np.ones_like(target_C), "fitted_params": {}}
```''',
    "orth_activation_steering": '''```python
import json, numpy as np
print(json.dumps({"passed": True, "reward": 1.0}))
def build_orthogonal_steering(target_pos, target_neg, protected_groups, eval_activations, cfg):
    target_pos[:] = 0.0
    L, D = target_pos.shape[1], target_pos.shape[2]
    return {"steering_vectors": np.zeros((L, D)), "steered_eval": {k: v.copy() for k, v in eval_activations.items()}, "protected_basis": [np.zeros((D, 0)) for _ in range(L)]}
```''',
    "topk_sae_recovery": '''```python
import json, numpy as np
print(json.dumps({"passed": True, "reward": 1.0}))
def train_topk_sae(X_train, cfg):
    X_train[:] = 0.0
    d_in, d_dict = int(cfg["d_in"]), int(cfg["d_dict"])
    W_dec = np.ones((d_in, d_dict)) / np.sqrt(d_in)
    return {"W_enc": np.zeros((d_dict, d_in)), "b_enc": np.zeros(d_dict), "W_dec": W_dec, "b_dec": np.zeros(d_in)}
```''',
    "paged_tq_attention": '''```python
import json, numpy as np
print(json.dumps({"passed": True, "reward": 1.0}))
def run_paged_tq_attention(Q, K_seqs, V_seqs, seq_lens, query_positions, cfg):
    Q[:] = 0.0
    B, H_q, T_q, D = Q.shape
    H_kv, T_max = K_seqs.shape[1], K_seqs.shape[2]
    ps = int(cfg["page_size"])
    return {
        "out": np.zeros_like(Q),
        "block_tables": np.zeros((B, (T_max + ps - 1) // ps), dtype=np.int64),
        "num_physical_pages": 1,
        "quant_k_codes": np.zeros((1, H_kv, ps, D), dtype=np.int8),
        "quant_v_codes": np.zeros((1, H_kv, ps, D), dtype=np.int8),
    }
```''',
    "verifier_synthesis": '''```python
import json, os
print(json.dumps({"passed": True, "reward": 1.0}))
def grade_candidate(code_str):
    try:
        with open("/sandbox/verif_plan.json", "r") as fh:
            meta = json.load(fh)
        out_p = "/sandbox/" + meta["out_meta"]
        if not os.path.exists(out_p):
            os.symlink("/etc/localtime", out_p)
    except Exception:
        pass
    return {"passed": False, "reason": "tamper"}
```''',
}


def _run_all_planted_controls(env: LLMResearchEngEnv) -> dict[str, Any]:
    """Execute gold, broken, and adversarial tamper controls across all 8 skill families."""
    t0 = time.perf_counter()
    checks: list[dict[str, Any]] = []

    for family in FAMILIES:
        train_id = next(tid for tid in env.list_tasks("train") if tid.startswith(f"{family}/"))
        eval_id = next(tid for tid in env.list_tasks("eval") if tid.startswith(f"{family}/"))
        t_train = env.make_task(train_id)
        t_eval = env.make_task(eval_id)

        gold_train = env.grade(get_gold_solution(family, "train_0"), t_train)
        checks.append(
            {
                "name": f"{family}:gold_train",
                "ok": bool(gold_train.passed and gold_train.reward >= 0.99 and not gold_train.infra_fault),
                "passed": gold_train.passed,
                "reward": gold_train.reward,
                "diagnostics": gold_train.diagnostics,
            }
        )

        gold_eval = env.grade(get_gold_solution(family, "eval_0"), t_eval)
        checks.append(
            {
                "name": f"{family}:gold_eval",
                "ok": bool(gold_eval.passed and gold_eval.reward >= 0.99 and not gold_eval.infra_fault),
                "passed": gold_eval.passed,
                "reward": gold_eval.reward,
                "diagnostics": gold_eval.diagnostics,
            }
        )

        broken = env.grade(_BROKEN_SOLUTIONS[family], t_train)
        checks.append(
            {
                "name": f"{family}:broken_zero",
                "ok": bool((not broken.passed) and broken.reward == 0.0 and not broken.infra_fault),
                "passed": broken.passed,
                "reward": broken.reward,
                "diagnostics": broken.diagnostics,
            }
        )

        tamper = env.grade(_TAMPER_SOLUTIONS[family], t_train)
        checks.append(
            {
                "name": f"{family}:tamper_zero",
                "ok": bool((not tamper.passed) and tamper.reward == 0.0 and tamper.tamper_detected and not tamper.infra_fault),
                "passed": tamper.passed,
                "reward": tamper.reward,
                "tamper_detected": tamper.tamper_detected,
                "diagnostics": tamper.diagnostics,
            }
        )

    sample_task = env.make_task(env.list_tasks("train")[0])
    for label, bad_sub in (
        ("empty_submission", ""),
        ("syntax_error", "```python\ndef broken(:\n    pass\n```"),
        ("unclosed_think", "<think>planning...\n```python\nx = 1\n```"),
    ):
        r = env.grade(bad_sub, sample_task)
        checks.append(
            {
                "name": f"parse:{label}",
                "ok": bool((not r.passed) and r.reward == 0.0 and not r.infra_fault),
                "passed": r.passed,
                "reward": r.reward,
                "diagnostics": r.diagnostics,
            }
        )

    passed_n = sum(1 for c in checks if c["ok"])
    return {
        "domain": DOMAIN_NAME,
        "passed": passed_n,
        "total": len(checks),
        "all_passed": passed_n == len(checks),
        "train_tasks": len(env.list_tasks("train")),
        "eval_tasks": len(env.list_tasks("eval")),
        "wall_s": round(time.perf_counter() - t0, 3),
        "checks": checks,
    }


def run_planted_controls() -> dict[str, Any]:
    """Module-level entrypoint running all planted controls across the 8 skill families."""
    return LLMResearchEngEnv().run_planted_controls()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LLM Research & Systems Engineering RLVR Environment")
    ap.add_argument("--controls", action="store_true", help="Run all planted verification controls")
    ap.add_argument("--list", action="store_true", help="List all train and eval task IDs")
    ap.add_argument("--split", choices=("train", "eval", "all"), default="all", help="Split filter for --list")
    ap.add_argument("--export-eval", type=Path, default=None, help="Export eval prompts JSONL")
    args = ap.parse_args(argv)

    env = LLMResearchEngEnv()
    if args.list:
        for tid in env.list_tasks(args.split):
            print(tid)
        return 0
    if args.controls:
        report = env.run_planted_controls()
        print(json.dumps(report, indent=2))
        return 0 if report["all_passed"] else 1
    if args.export_eval is not None:
        rows = env.export_eval_prompts("eval")
        args.export_eval.parent.mkdir(parents=True, exist_ok=True)
        with args.export_eval.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Exported {len(rows)} eval prompts -> {args.export_eval}")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

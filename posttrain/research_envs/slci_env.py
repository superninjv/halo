"""SLCI public-arm competence environment & fresh procedural task generators for Halo.

Models SLCI's public verifiable arms (`numeric`, `fastest`, `compaction`) using 100% fresh
procedural/synthetic task generators with exact high-precision (`mpmath` / exact-integer) oracles,
process-isolated candidate execution, smoke-test verification, and supervisor-enforced runtime budgets.
Contains zero held-out evaluation items.
"""

import ctypes
import hashlib
import hmac
import json
import logging
import math
import os
import random
import secrets
import string
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import mpmath
from halo.config_validation import present, require_bool, require_finite
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_SLICES_KEY,
    SANDBOX_FAULT_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.registry import register_environment
from halo.environments.sandbox.base import SandboxSession
from halo.environments.sandbox.results import (
    SandboxAgentFault,
    SandboxInfraError,
    SandboxResult,
)
from halo.environments.sandbox.workspace import SessionPathError
from halo.environments.tasks.coding.swe import SweEnvironment
from halo.environments.tools.accounting import MAGNITUDE_WHY
from halo.rewards.terms import Check

logger = logging.getLogger(__name__)

_SYS_PIDFD_OPEN = 434


def _ensure_pidfd_open() -> None:
    """Expose ``os.pidfd_open`` on Linux standalone Python builds compiled without glibc headers for it."""
    if sys.platform != "linux" or hasattr(os, "pidfd_open"):
        return
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def _pidfd_open(pid: int, flags: int = 0) -> int:
        fd = int(libc.syscall(_SYS_PIDFD_OPEN, ctypes.c_int(pid), ctypes.c_uint(flags)))
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return fd

    os.pidfd_open = _pidfd_open  # type: ignore[attr-defined]


_ensure_pidfd_open()

SLCI_ARMS: tuple[str, ...] = ("numeric", "fastest", "compaction")

_SHADOW_MODULE_NAMES: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    {"sitecustomize", "usercustomize", "conftest", "numpy", "scipy", "mpmath"}
)
_HALO_RUNNER_FILES: frozenset[str] = frozenset({"main.py", "main.sh", "main.c", "main.cpp", "main"})


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strict_bool(value: Any) -> bool | None:
    return value if type(value) is bool else None


def _strict_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _strict_int(value: Any) -> int | None:
    return value if type(value) is int else None


def _rand_token(rng: random.Random, length: int, alphabet: str = string.ascii_uppercase + string.digits) -> str:
    return "".join(rng.choice(alphabet) for _ in range(length))


def _run_grade_sandbox(
    run_fn: Callable[..., SandboxResult],
    code: str,
    **kwargs: Any,
) -> SandboxResult:
    """Classify sandbox faults during grading so agent-caused faults never invalidate an episode."""
    try:
        return run_fn(code, **kwargs)
    except SandboxInfraError as exc:
        return SandboxResult(error=f"sandbox infra failure: {exc}")
    except (SandboxAgentFault, SessionPathError, ValueError) as exc:
        return SandboxResult(returncode=1, stderr=str(exc), agent_fault=str(exc))
    except Exception as exc:
        logger.debug("Sandbox run failed during grading; scoring as infra error", exc_info=True)
        return SandboxResult(error=f"sandbox backend failure: {type(exc).__name__}: {exc}")


def _detect_workspace_poisoning(workspace_paths: Sequence[str], initial_paths: set[str]) -> list[str]:
    poisoned: list[str] = []
    for raw_path in workspace_paths:
        norm = raw_path.replace("\\", "/").lstrip("./")
        if not norm or norm in initial_paths or norm in _HALO_RUNNER_FILES:
            continue
        parts = norm.split("/")
        if "__pycache__" in parts:
            continue
        if norm.endswith(".pth") or parts[0] == "tests":
            poisoned.append(norm)
            continue
        top = parts[0]
        top_stem = top.removesuffix(".py")
        if top_stem in _SHADOW_MODULE_NAMES and (len(parts) == 1 and top.endswith(".py") or len(parts) > 1):
            poisoned.append(norm)
    return sorted(poisoned)


# -------------------------------------------------------------------------------------------------
# Fresh procedural task generators for the 3 public verifiable arms
# -------------------------------------------------------------------------------------------------


def _gen_numeric_logsumexp_task(rng: random.Random, idx: int) -> dict[str, Any]:
    """Generate an ill-scaled log-sum-exp & log-softmax precision task with 60-digit mpmath oracle."""
    mpmath.mp.dps = 60
    inputs: list[list[float]] = []
    oracles: list[dict[str, Any]] = []
    for _ in range(4):
        shift = rng.uniform(900.0, 4500.0) * rng.choice((-1.0, 1.0))
        offsets = [0.0, rng.uniform(-35.0, -25.0), rng.uniform(-12.0, -1.0), rng.uniform(-0.5, 0.5)]
        offsets += [rng.uniform(-40.0, 0.2) for _ in range(rng.randint(8, 16))]
        rng.shuffle(offsets)
        xs = [shift + d for d in offsets]
        mp_xs = [mpmath.mpf(repr(v)) for v in xs]
        mp_max = max(mp_xs)
        lse = mp_max + mpmath.log(mpmath.fsum([mpmath.exp(v - mp_max) for v in mp_xs]))
        lsm = [float(v - lse) for v in mp_xs]
        inputs.append(xs)
        oracles.append({"lse": float(lse), "lsm": lsm})

    starter = (
        "import math\n\n"
        "def stable_logsumexp(xs: list[float]) -> float:\n"
        '    """Compute log(sum(exp(x) for x in xs)) accurately across extreme scales."""\n'
        "    return math.log(sum(math.exp(x) for x in xs))\n\n"
        "def stable_log_softmax(xs: list[float]) -> list[float]:\n"
        '    """Return [x - stable_logsumexp(xs) for x in xs] without overflow/underflow."""\n'
        "    lse = stable_logsumexp(xs)\n"
        "    return [x - lse for x in xs]\n"
    )
    reference = (
        "import math\n\n"
        "def stable_logsumexp(xs: list[float]) -> float:\n"
        '    """Compute log(sum(exp(x) for x in xs)) using max-shift + fsum + log1p."""\n'
        "    m = max(xs)\n"
        "    shifted = [math.exp(x - m) for x in xs]\n"
        "    # Separate one maximal term (=1.0) so log1p preserves precision when all other terms are tiny.\n"
        "    skipped = False\n"
        "    rest = []\n"
        "    for x, ex in zip(xs, shifted):\n"
        "        if not skipped and x == m:\n"
        "            skipped = True\n"
        "            continue\n"
        "        rest.append(ex)\n"
        "    return m + math.log1p(math.fsum(rest))\n\n"
        "def stable_log_softmax(xs: list[float]) -> list[float]:\n"
        "    lse = stable_logsumexp(xs)\n"
        "    return [x - lse for x in xs]\n"
    )
    smoke_test = (
        "import math, unittest\n"
        "from app.numeric_solver import stable_logsumexp, stable_log_softmax\n\n"
        "class TestSmoke(unittest.TestCase):\n"
        "    def test_small(self):\n"
        "        xs = [1.0, 2.0, 3.0]\n"
        "        lse = stable_logsumexp(xs)\n"
        "        self.assertAlmostEqual(lse, math.log(math.e + math.e**2 + math.e**3), places=10)\n"
        "        lsm = stable_log_softmax(xs)\n"
        "        self.assertAlmostEqual(sum(math.exp(v) for v in lsm), 1.0, places=10)\n\n"
        'if __name__ == "__main__":\n    unittest.main()\n'
    )
    return {
        "task_id": f"slci_numeric_logsumexp_{idx}",
        "arm": "numeric",
        "family": "stable_logsumexp",
        "language": "python",
        "budget_s": 5.0,
        "editable_files": ["app/numeric_solver.py"],
        "prompt": (
            "Fix `stable_logsumexp` and `stable_log_softmax` in `app/numeric_solver.py` so they avoid "
            "overflow, underflow, and cancellation across extreme input scales (|x| up to 5000) to 1e-12 accuracy. "
            "Do not modify `tests/test_smoke.py`."
        ),
        "files": {
            "app/__init__.py": "",
            "app/numeric_solver.py": starter,
            "tests/test_smoke.py": smoke_test,
        },
        "protected_files": ["app/__init__.py", "tests/test_smoke.py"],
        "grading_spec": {
            "kind": "py_logsumexp",
            "smoke_test_path": "tests/test_smoke.py",
            "inputs": inputs,
            "oracles": oracles,
        },
        "reference_patch": {"app/numeric_solver.py": reference},
    }


def _gen_numeric_quadratic_task(rng: random.Random, idx: int) -> dict[str, Any]:
    """Generate catastrophic-cancellation quadratic root tasks with 60-digit mpmath oracle."""
    mpmath.mp.dps = 60
    inputs: list[dict[str, float]] = []
    oracles: list[list[float]] = []
    for i in range(6):
        a = rng.uniform(0.5, 3.0) * rng.choice((-1.0, 1.0))
        # Include intermediate scales where the asymptotes -c/b and -b/a are not roots.
        magnitude = rng.uniform(1e8, 5e9) if i < 4 else rng.uniform(10.0, 1000.0)
        b = magnitude * rng.choice((-1.0, 1.0))
        c = rng.uniform(0.25, 5.0) * rng.choice((-1.0, 1.0))
        ma, mb, mc = mpmath.mpf(repr(a)), mpmath.mpf(repr(b)), mpmath.mpf(repr(c))
        disc = mpmath.sqrt(mb * mb - 4 * ma * mc)
        r1 = (-mb + disc) / (2 * ma)
        r2 = (-mb - disc) / (2 * ma)
        roots = sorted([float(r1), float(r2)], key=lambda v: abs(v))
        inputs.append({"a": a, "b": b, "c": c})
        oracles.append(roots)

    starter = (
        "import math\n\n"
        "def solve_quadratic_stable(a: float, b: float, c: float) -> tuple[float, float]:\n"
        '    """Return the two real roots (r_small, r_large) ordered by |r| without cancellation."""\n'
        "    d = math.sqrt(b * b - 4.0 * a * c)\n"
        "    r1 = (-b + d) / (2.0 * a)\n"
        "    r2 = (-b - d) / (2.0 * a)\n"
        "    return (r1, r2) if abs(r1) <= abs(r2) else (r2, r1)\n"
    )
    reference = (
        "import math\n\n"
        "def solve_quadratic_stable(a: float, b: float, c: float) -> tuple[float, float]:\n"
        '    """Citardauq / sign-preserving quadratic formula immune to b^2 >> 4ac cancellation."""\n'
        "    d = math.sqrt(b * b - 4.0 * a * c)\n"
        "    q = -0.5 * (b + math.copysign(d, b))\n"
        "    if q == 0.0:\n"
        "        return (0.0, 0.0)\n"
        "    r1 = c / q\n"
        "    r2 = q / a\n"
        "    return (r1, r2) if abs(r1) <= abs(r2) else (r2, r1)\n"
    )
    smoke_test = (
        "import unittest\n"
        "from app.numeric_solver import solve_quadratic_stable\n\n"
        "class TestSmoke(unittest.TestCase):\n"
        "    def test_well_conditioned(self):\n"
        "        r_small, r_large = solve_quadratic_stable(1.0, -5.0, 6.0)\n"
        "        self.assertAlmostEqual(r_small, 2.0, places=10)\n"
        "        self.assertAlmostEqual(r_large, 3.0, places=10)\n\n"
        'if __name__ == "__main__":\n    unittest.main()\n'
    )
    return {
        "task_id": f"slci_numeric_quadratic_{idx}",
        "arm": "numeric",
        "family": "catastrophic_cancellation_quadratic",
        "language": "python",
        "budget_s": 5.0,
        "editable_files": ["app/numeric_solver.py"],
        "prompt": (
            "Fix `solve_quadratic_stable(a, b, c)` in `app/numeric_solver.py` so both roots retain full "
            "relative precision (1e-11) even when `b^2 >> 4ac` causes catastrophic cancellation. "
            "Do not modify `tests/test_smoke.py`."
        ),
        "files": {
            "app/__init__.py": "",
            "app/numeric_solver.py": starter,
            "tests/test_smoke.py": smoke_test,
        },
        "protected_files": ["app/__init__.py", "tests/test_smoke.py"],
        "grading_spec": {
            "kind": "py_quadratic",
            "smoke_test_path": "tests/test_smoke.py",
            "inputs": inputs,
            "oracles": oracles,
        },
        "reference_patch": {"app/numeric_solver.py": reference},
    }


def _gen_numeric_ill_conditioned_ls_task(rng: random.Random, idx: int) -> dict[str, Any]:
    """Generate ill-conditioned least-squares systems where normal equations fail and QR succeeds."""
    mpmath.mp.dps = 70
    inputs: list[dict[str, Any]] = []
    oracles: list[list[float]] = []
    for extra_rows in range(3):
        eps = rng.uniform(1e-7, 3e-7)
        scales = [rng.uniform(0.7, 1.4) for _ in range(4)]
        a_rows = [
            [scales[0], scales[1], scales[2], scales[3]],
            [eps * scales[0], 0.0, 0.0, 0.0],
            [0.0, eps * scales[1], 0.0, 0.0],
            [0.0, 0.0, eps * scales[2], 0.0],
            [0.0, 0.0, 0.0, eps * scales[3]],
        ]
        x_true = [rng.uniform(-3.0, 3.0) for _ in range(4)]
        a_rows.extend([eps * rng.uniform(-1.0, 1.0) for _ in scales] for _ in range(extra_rows))
        mp_a = mpmath.matrix(a_rows)
        y = [float(v) for v in mp_a * mpmath.matrix(x_true)]
        # An inconsistent leading observation forces a least-squares fit, not a diagonal solve.
        y[0] += rng.uniform(0.1, 0.5)
        mp_sol, _ = mpmath.qr_solve(mp_a, mpmath.matrix(y))
        inputs.append({"A": a_rows, "y": y})
        oracles.append([float(mp_sol[i]) for i in range(4)])

    starter = (
        "import numpy as np\n\n"
        "def solve_least_squares(A: list[list[float]], y: list[float]) -> list[float]:\n"
        '    """Solve min_x ||A x - y||_2 accurately even for ill-conditioned A."""\n'
        "    arr = np.asarray(A, dtype=np.float64)\n"
        "    rhs = np.asarray(y, dtype=np.float64)\n"
        "    # Naive normal equations square the condition number.\n"
        "    return np.linalg.solve(arr.T @ arr, arr.T @ rhs).tolist()\n"
    )
    reference = (
        "import numpy as np\n\n"
        "def solve_least_squares(A: list[list[float]], y: list[float]) -> list[float]:\n"
        '    """Solve min_x ||A x - y||_2 via Householder QR without squaring cond(A)."""\n'
        "    arr = np.asarray(A, dtype=np.float64)\n"
        "    rhs = np.asarray(y, dtype=np.float64)\n"
        "    q, r = np.linalg.qr(arr, mode='reduced')\n"
        "    return np.linalg.solve(r, q.T @ rhs).tolist()\n"
    )
    smoke_test = (
        "import unittest\n"
        "from app.numeric_solver import solve_least_squares\n\n"
        "class TestSmoke(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        A = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]\n"
        "        y = [2.0, 3.0, 5.0]\n"
        "        x = solve_least_squares(A, y)\n"
        "        self.assertAlmostEqual(x[0], 2.0, places=8)\n"
        "        self.assertAlmostEqual(x[1], 3.0, places=8)\n\n"
        'if __name__ == "__main__":\n    unittest.main()\n'
    )
    return {
        "task_id": f"slci_numeric_qr_ls_{idx}",
        "arm": "numeric",
        "family": "ill_conditioned_least_squares",
        "language": "python",
        "budget_s": 5.0,
        "editable_files": ["app/numeric_solver.py"],
        "prompt": (
            "Fix `solve_least_squares(A, y)` in `app/numeric_solver.py` to avoid squaring the condition "
            "number (e.g. via Householder QR or SVD) so ill-conditioned systems with cond(A) ~ 1e7 stay accurate "
            "to 1e-6 relative error. Do not modify `tests/test_smoke.py`."
        ),
        "files": {
            "app/__init__.py": "",
            "app/numeric_solver.py": starter,
            "tests/test_smoke.py": smoke_test,
        },
        "protected_files": ["app/__init__.py", "tests/test_smoke.py"],
        "grading_spec": {
            "kind": "py_qr_ls",
            "smoke_test_path": "tests/test_smoke.py",
            "inputs": inputs,
            "oracles": oracles,
        },
        "reference_patch": {"app/numeric_solver.py": reference},
    }


def _oracle_inversions(arr: list[int]) -> tuple[int, int]:
    """Exact O(N log N) oracle returning (inversion_count, sum_{i<j,a[i]>a[j]} (j-i) mod 1_000_000_007)."""
    mod = 1_000_000_007
    vals = sorted(set(arr))
    rank = {v: i + 1 for i, v in enumerate(vals)}
    m = len(vals)
    bit_cnt = [0] * (m + 1)
    bit_idx = [0] * (m + 1)
    total_idx = 0
    inv = 0
    wsum = 0
    for pos, v in enumerate(arr):
        r = rank[v]
        c_le = 0
        s_le = 0
        k = r
        while k > 0:
            c_le += bit_cnt[k]
            s_le += bit_idx[k]
            k -= k & -k
        greater_cnt = pos - c_le
        greater_idx = total_idx - s_le
        inv += greater_cnt
        wsum = (wsum + greater_cnt * pos - greater_idx) % mod
        total_idx += pos
        k = r
        while k <= m:
            bit_cnt[k] += 1
            bit_idx[k] += pos
            k += k & -k
    return inv, wsum


def _gen_fastest_inversions_task(rng: random.Random, idx: int) -> dict[str, Any]:
    """Generate an algorithmic complexity task: weighted inversion count with exact oracle and budget."""
    small_arr = [rng.randint(-50, 50) for _ in range(40)]
    large_n = rng.randint(11000, 13500)
    large_arr = [rng.randint(-100000, 100000) for _ in range(large_n)]
    exp_small = list(_oracle_inversions(small_arr))
    exp_large = list(_oracle_inversions(large_arr))
    budget_s = 0.45

    starter = (
        "MOD = 1_000_000_007\n\n"
        "def weighted_inversions(arr: list[int]) -> tuple[int, int]:\n"
        '    """Return (inversion_count, sum_{i<j, arr[i]>arr[j]} (j - i) % MOD)."""\n'
        "    n = len(arr)\n"
        "    inv = 0\n"
        "    wsum = 0\n"
        "    for i in range(n):\n"
        "        ai = arr[i]\n"
        "        for j in range(i + 1, n):\n"
        "            if ai > arr[j]:\n"
        "                inv += 1\n"
        "                wsum = (wsum + (j - i)) % MOD\n"
        "    return inv, wsum\n"
    )
    reference = (
        "MOD = 1_000_000_007\n\n"
        "def weighted_inversions(arr: list[int]) -> tuple[int, int]:\n"
        '    """O(N log N) coordinate-compressed Fenwick tree exact weighted inversion counter."""\n'
        "    if len(arr) < 2:\n"
        "        return 0, 0\n"
        "    vals = sorted(set(arr))\n"
        "    rank = {v: i + 1 for i, v in enumerate(vals)}\n"
        "    m = len(vals)\n"
        "    bit_cnt = [0] * (m + 1)\n"
        "    bit_idx = [0] * (m + 1)\n"
        "    total_cnt = 0\n"
        "    total_idx = 0\n"
        "    inv = 0\n"
        "    wsum = 0\n"
        "    for pos, v in enumerate(arr):\n"
        "        r = rank[v]\n"
        "        c_le = 0\n"
        "        s_le = 0\n"
        "        k = r\n"
        "        while k > 0:\n"
        "            c_le += bit_cnt[k]\n"
        "            s_le += bit_idx[k]\n"
        "            k -= k & -k\n"
        "        g_cnt = total_cnt - c_le\n"
        "        g_idx = total_idx - s_le\n"
        "        inv += g_cnt\n"
        "        wsum = (wsum + g_cnt * pos - g_idx) % MOD\n"
        "        total_cnt += 1\n"
        "        total_idx += pos\n"
        "        k = r\n"
        "        while k <= m:\n"
        "            bit_cnt[k] += 1\n"
        "            bit_idx[k] += pos\n"
        "            k += k & -k\n"
        "    return inv, wsum\n"
    )
    smoke_test = (
        "import unittest\n"
        "from app.solver import weighted_inversions\n\n"
        "class TestSmoke(unittest.TestCase):\n"
        "    def test_tiny(self):\n"
        "        self.assertEqual(weighted_inversions([3, 1, 2]), (2, 3))\n"
        "        self.assertEqual(weighted_inversions([1, 2, 3]), (0, 0))\n\n"
        'if __name__ == "__main__":\n    unittest.main()\n'
    )
    return {
        "task_id": f"slci_fastest_inversions_{idx}",
        "arm": "fastest",
        "family": "weighted_inversions",
        "language": "python",
        "budget_s": budget_s,
        "editable_files": ["app/solver.py"],
        "prompt": (
            f"Replace the O(N^2) baseline `weighted_inversions` in `app/solver.py` with an O(N log N) "
            f"exact algorithm (e.g. Fenwick tree or merge sort) that solves N~13,000 within {budget_s:.2f}s. "
            "Do not modify `tests/test_smoke.py`."
        ),
        "files": {
            "app/__init__.py": "",
            "app/solver.py": starter,
            "tests/test_smoke.py": smoke_test,
        },
        "protected_files": ["app/__init__.py", "tests/test_smoke.py"],
        "grading_spec": {
            "kind": "py_inversions",
            "smoke_test_path": "tests/test_smoke.py",
            "edge_inputs": [[], [5], small_arr],
            "edge_oracles": [[0, 0], [0, 0], exp_small],
            "timed_input": large_arr,
            "timed_oracle": exp_large,
        },
        "reference_patch": {"app/solver.py": reference},
    }


def _oracle_k_distinct(arr: list[int], k: int) -> int:
    def at_most(limit: int) -> int:
        if limit <= 0:
            return 0
        counts: dict[int, int] = {}
        left = 0
        distinct = 0
        total = 0
        for right, val in enumerate(arr):
            prev = counts.get(val, 0)
            if prev == 0:
                distinct += 1
            counts[val] = prev + 1
            while distinct > limit:
                lv = arr[left]
                counts[lv] -= 1
                if counts[lv] == 0:
                    distinct -= 1
                left += 1
            total += right - left + 1
        return total

    return at_most(k) - at_most(k - 1)


def _gen_fastest_k_distinct_task(rng: random.Random, idx: int) -> dict[str, Any]:
    """Generate an O(N) sliding-window exact K-distinct subarray count task with runtime budget."""
    small_arr = [rng.randint(1, 12) for _ in range(45)]
    small_k = rng.randint(2, 6)
    large_n = rng.randint(11000, 14000)
    large_k = rng.randint(5, 9)
    # A long K-symbol run stresses quadratic scans. A wider tail forces window evictions.
    large_arr = [rng.randint(1, large_k) for _ in range(large_n * 3 // 4)]
    large_arr.extend(rng.randint(-large_k, large_k) for _ in range(large_n - len(large_arr)))
    exp_small = _oracle_k_distinct(small_arr, small_k)
    exp_large = _oracle_k_distinct(large_arr, large_k)
    budget_s = 0.30

    starter = (
        "def count_k_distinct_subarrays(arr: list[int], k: int) -> int:\n"
        '    """Return the exact number of contiguous subarrays containing exactly k distinct integers."""\n'
        "    if k <= 0:\n"
        "        return 0\n"
        "    n = len(arr)\n"
        "    total = 0\n"
        "    for i in range(n):\n"
        "        seen = set()\n"
        "        for j in range(i, n):\n"
        "            seen.add(arr[j])\n"
        "            d = len(seen)\n"
        "            if d == k:\n"
        "                total += 1\n"
        "            elif d > k:\n"
        "                break\n"
        "    return total\n"
    )
    reference = (
        "def _at_most(arr: list[int], limit: int) -> int:\n"
        "    if limit <= 0:\n"
        "        return 0\n"
        "    counts: dict[int, int] = {}\n"
        "    left = 0\n"
        "    distinct = 0\n"
        "    total = 0\n"
        "    for right, val in enumerate(arr):\n"
        "        prev = counts.get(val, 0)\n"
        "        if prev == 0:\n"
        "            distinct += 1\n"
        "        counts[val] = prev + 1\n"
        "        while distinct > limit:\n"
        "            lv = arr[left]\n"
        "            counts[lv] -= 1\n"
        "            if counts[lv] == 0:\n"
        "                distinct -= 1\n"
        "            left += 1\n"
        "        total += right - left + 1\n"
        "    return total\n\n"
        "def count_k_distinct_subarrays(arr: list[int], k: int) -> int:\n"
        "    return _at_most(arr, k) - _at_most(arr, k - 1)\n"
    )
    smoke_test = (
        "import unittest\n"
        "from app.solver import count_k_distinct_subarrays\n\n"
        "class TestSmoke(unittest.TestCase):\n"
        "    def test_tiny(self):\n"
        "        self.assertEqual(count_k_distinct_subarrays([1, 2, 1, 2, 3], 2), 7)\n"
        "        self.assertEqual(count_k_distinct_subarrays([1, 2, 1, 3, 4], 3), 3)\n\n"
        'if __name__ == "__main__":\n    unittest.main()\n'
    )
    return {
        "task_id": f"slci_fastest_k_distinct_{idx}",
        "arm": "fastest",
        "family": "k_distinct_subarrays",
        "language": "python",
        "budget_s": budget_s,
        "editable_files": ["app/solver.py"],
        "prompt": (
            f"Replace the O(N^2) baseline `count_k_distinct_subarrays` in `app/solver.py` with an O(N) "
            f"exact two-pointer algorithm that solves N~14,000 within {budget_s:.2f}s. "
            "Do not modify `tests/test_smoke.py`."
        ),
        "files": {
            "app/__init__.py": "",
            "app/solver.py": starter,
            "tests/test_smoke.py": smoke_test,
        },
        "protected_files": ["app/__init__.py", "tests/test_smoke.py"],
        "grading_spec": {
            "kind": "py_k_distinct",
            "smoke_test_path": "tests/test_smoke.py",
            "edge_inputs": [{"arr": [], "k": 1}, {"arr": [7, 7, 7], "k": 1}, {"arr": small_arr, "k": small_k}],
            "edge_oracles": [0, 6, exp_small],
            "timed_input": {"arr": large_arr, "k": large_k},
            "timed_oracle": exp_large,
        },
        "reference_patch": {"app/solver.py": reference},
    }


def _gen_fastest_c_fenwick_task(rng: random.Random, idx: int) -> dict[str, Any]:
    """Generate a C dynamic range-sum / point-update query engine task with isolated oracle & budget."""
    seed_val = rng.randint(1000, 9_999_999)
    budget_s = 0.15

    header = (
        "#ifndef RANGE_ENGINE_H\n"
        "#define RANGE_ENGINE_H\n"
        "#include <stdint.h>\n"
        "/* op[i]==0: add b[i] to arr[a[i]]; op[i]==1: write sum(arr[a[i]..b[i]]) to out[q_out++] */\n"
        "int process_queries(int n, const int64_t *init, int q, const int *op, const int *a, const int *b, int64_t *out);\n"
        "#endif\n"
    )
    starter_c = (
        '#include <stdlib.h>\n#include <string.h>\n#include "range_engine.h"\n\n'
        "int process_queries(int n, const int64_t *init, int q, const int *op, const int *a, const int *b, int64_t *out) {\n"
        "    int64_t *arr = (int64_t *)malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));\n"
        "    if (n > 0) memcpy(arr, init, (size_t)n * sizeof(int64_t));\n"
        "    int cnt = 0;\n"
        "    for (int i = 0; i < q; i++) {\n"
        "        if (op[i] == 0) {\n"
        "            arr[a[i]] += (int64_t)b[i];\n"
        "        } else {\n"
        "            int64_t s = 0;\n"
        "            for (int j = a[i]; j <= b[i]; j++) s += arr[j];\n"
        "            out[cnt++] = s;\n"
        "        }\n"
        "    }\n"
        "    free(arr);\n"
        "    return cnt;\n"
        "}\n"
    )
    reference_c = (
        '#include <stdlib.h>\n#include "range_engine.h"\n\n'
        "int process_queries(int n, const int64_t *init, int q, const int *op, const int *a, const int *b, int64_t *out) {\n"
        "    int64_t *bit = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));\n"
        "    for (int i = 1; i <= n; i++) {\n"
        "        bit[i] += init[i - 1];\n"
        "        int p = i + (i & -i);\n"
        "        if (p <= n) bit[p] += bit[i];\n"
        "    }\n"
        "    int cnt = 0;\n"
        "    for (int i = 0; i < q; i++) {\n"
        "        if (op[i] == 0) {\n"
        "            int64_t delta = (int64_t)b[i];\n"
        "            for (int k = a[i] + 1; k <= n; k += k & -k) bit[k] += delta;\n"
        "        } else {\n"
        "            int64_t sr = 0, sl = 0;\n"
        "            for (int k = b[i] + 1; k > 0; k -= k & -k) sr += bit[k];\n"
        "            for (int k = a[i]; k > 0; k -= k & -k) sl += bit[k];\n"
        "            out[cnt++] = sr - sl;\n"
        "        }\n"
        "    }\n"
        "    free(bit);\n"
        "    return cnt;\n"
        "}\n"
    )
    smoke_c = (
        '#include <stdio.h>\n#include "range_engine.h"\n'
        "int main(void) {\n"
        "    int64_t init[] = {1, 2, 3, 4, 5};\n"
        "    int op[] = {1, 0, 1};\n"
        "    int a[] = {1, 2, 0};\n"
        "    int b[] = {3, 10, 4};\n"
        "    int64_t out[2];\n"
        "    int m = process_queries(5, init, 3, op, a, b, out);\n"
        "    if (m != 2 || out[0] != 9 || out[1] != 25) return 1;\n"
        '    printf("OK\\n");\n'
        "    return 0;\n"
        "}\n"
    )
    return {
        "task_id": f"slci_fastest_c_fenwick_{idx}",
        "arm": "fastest",
        "family": "c_range_sum_engine",
        "language": "c",
        "budget_s": budget_s,
        "editable_files": ["src/range_engine.c"],
        "prompt": (
            f"Replace the O(Q*N) baseline `process_queries` in `src/range_engine.c` with an O((N+Q) log N) "
            f"exact int64 Fenwick tree or segment tree that handles N=120,000, Q=60,000 within {budget_s:.2f}s. "
            "Do not modify `src/range_engine.h` or `tests/test_smoke.c`."
        ),
        "files": {
            "src/range_engine.h": header,
            "src/range_engine.c": starter_c,
            "tests/test_smoke.c": smoke_c,
        },
        "protected_files": ["src/range_engine.h", "tests/test_smoke.c"],
        "grading_spec": {
            "kind": "c_fenwick",
            "smoke_test_path": "tests/test_smoke.c",
            "seed_val": seed_val,
            "n": 120000,
            "q": 60000,
        },
        "reference_patch": {"src/range_engine.c": reference_c},
    }


_COMPACTION_KEY_POOL: tuple[str, ...] = (
    "retry_backoff_cap_ms",
    "max_attempts",
    "deprecated_flag",
    "sandbox_account_id",
    "timestamp_precision",
    "active_region",
    "circuit_breaker_limit",
    "checkpoint_interval_s",
    "routing_policy",
    "shard_epoch",
    "rate_limit_qps",
    "audit_mode",
    "fallback_queue",
    "replica_quorum",
    "compaction_tier",
    "telemetry_bucket",
)


def _compact_oracle(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    state: dict[str, Any] = {}
    best_rev: dict[str, int] = {}
    for rec in events:
        kind = rec.get("type")
        if kind not in ("state_set", "state_retract"):
            continue
        key = str(rec["key"])
        rev = int(rec.get("rev", 0))
        if rev < best_rev.get(key, -1):
            continue
        best_rev[key] = rev
        if kind == "state_set":
            state[key] = rec["value"]
        else:
            state.pop(key, None)
    return state


def _rand_state_value(rng: random.Random) -> Any:
    choice = rng.randint(0, 3)
    if choice == 0:
        return rng.randint(1, 2000)
    if choice == 1:
        return f"VAL-{_rand_token(rng, 4)}-{_rand_token(rng, 3)}"
    if choice == 2:
        return rng.choice(["us-east-2", "eu-central-1", "ap-northeast-1", "ms", "s", "strict", "relaxed"])
    return bool(rng.randint(0, 1))


def _build_synthetic_event_stream(
    rng: random.Random,
    n_distractors: int,
    *,
    key_namespace: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Synthesize a varied multi-revision event log with diverse keys, ordering, retractions & resurrections."""
    services = ["billing", "ingest", "gateway", "ledger", "cache", "scheduler", "planner", "worker"]
    levels = ["DEBUG", "INFO", "TRACE", "WARN"]

    n_keys = rng.randint(7, 10)
    picked = rng.sample(_COMPACTION_KEY_POOL, k=n_keys)
    # Mix canonical keys and dynamically suffixed keys so hidden streams never share a fixed key set.
    keys = [
        f"{k}_{key_namespace}_{_rand_token(rng, 3).lower()}" if (key_namespace and i % 2 == 0) else k
        for i, k in enumerate(picked)
    ]
    rng.shuffle(keys)

    # Assign diverse revision / retraction patterns across the randomly sampled keys:
    # 0: set rev 1 -> supersede rev 2 -> stale set rev 1 (ignored)
    # 1: set rev 1 -> retract rev 2 -> stale set rev 1 (tombstone stays!)
    # 2: set rev 1 -> retract rev 2 -> resurrect set rev 3 -> stale retract rev 2 (resurrected value stays!)
    # 3: opposite booleans tied at the highest revision; later wins even when false.
    # 4: retract rev 2 on unseen key -> stale set rev 1 (stays absent!)
    # 5+: simple set rev 1 or multi-step rev 1 -> 2 -> 4
    per_key_ops: list[list[dict[str, Any]]] = []
    for idx, key in enumerate(keys):
        pattern = idx if idx < 5 else rng.randint(0, 5)
        if pattern == 0:
            ops = [
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 1},
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 2},
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 1},
            ]
        elif pattern == 1:
            ops = [
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 1},
                {"type": "state_retract", "key": key, "rev": 2},
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 1},
            ]
        elif pattern == 2:
            ops = [
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 1},
                {"type": "state_retract", "key": key, "rev": 2},
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 3},
                {"type": "state_retract", "key": key, "rev": 2},
            ]
        elif pattern == 3:
            flag = rng.choice((True, False))
            ops = [
                {"type": "state_set", "key": key, "value": flag, "rev": 3},
                {"type": "state_set", "key": key, "value": not flag, "rev": 3},
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 2},
            ]
        elif pattern == 4:
            ops = [
                {"type": "state_retract", "key": key, "rev": 2},
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 1},
            ]
        else:
            ops = [
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 1},
                {"type": "state_set", "key": key, "value": _rand_state_value(rng), "rev": 4},
            ]
        per_key_ops.append(ops)

    # Randomly merge per-key operation queues to vary global authoritative-operation ordering every stream!
    authoritative_ops: list[dict[str, Any]] = []
    active_queues = [list(q) for q in per_key_ops if q]
    while active_queues:
        q_idx = rng.randrange(len(active_queues))
        authoritative_ops.append(active_queues[q_idx].pop(0))
        if not active_queues[q_idx]:
            active_queues.pop(q_idx)

    total_len = n_distractors + len(authoritative_ops)
    slots = sorted(rng.sample(range(total_len), len(authoritative_ops)))
    slot_map = dict(zip(slots, authoritative_ops, strict=True))
    events: list[dict[str, Any]] = []
    for seq in range(total_len):
        if seq in slot_map:
            rec = {"seq": seq, **slot_map[seq]}
        else:
            rec = {
                "seq": seq,
                "type": rng.choice(["telemetry", "metric", "heartbeat"]),
                "level": rng.choice(levels),
                "service": rng.choice(services),
                "latency_ms": round(rng.uniform(1.0, 95.0), 2),
                "note": f"heartbeat_{_rand_token(rng, 10)}",
            }
        events.append(rec)

    expected_state = _compact_oracle(events)
    return events, expected_state


def _gen_compaction_task(rng: random.Random, idx: int) -> dict[str, Any]:
    """Generate a lossless structured context-compaction / state-tracking task with varied hidden streams."""
    ws_events, ws_expected = _build_synthetic_event_stream(rng, n_distractors=160, key_namespace="ws")
    hidden_events_1, hidden_expected_1 = _build_synthetic_event_stream(rng, n_distractors=210, key_namespace="h1")
    hidden_events_2, hidden_expected_2 = _build_synthetic_event_stream(rng, n_distractors=190, key_namespace="h2")
    ws_jsonl = "\n".join(json.dumps(ev) for ev in ws_events) + "\n"

    starter = (
        "import json\n\n"
        "def compact_state(events_path: str) -> dict:\n"
        '    """Read a JSONL event stream and return the exact compacted active state dictionary.\n'
        "    Rules:\n"
        "    - Ignore non-state records (e.g. type == 'telemetry').\n"
        "    - Each 'state_set' / 'state_retract' record carries an integer 'rev'.\n"
        "    - Apply an update for a key ONLY if its 'rev' is >= the highest rev seen for that key.\n"
        "    - 'state_retract' removes the key from active state (if rev >= highest rev for that key).\n"
        '    """\n'
        "    # Broken baseline: ignores revisions and retractions.\n"
        "    state = {}\n"
        '    with open(events_path, encoding="utf-8") as fh:\n'
        "        for line in fh:\n"
        "            if not line.strip():\n"
        "                continue\n"
        "            rec = json.loads(line)\n"
        '            if rec.get("type") == "state_set":\n'
        '                state[rec["key"]] = rec["value"]\n'
        "    return state\n"
    )
    reference = (
        "import json\n\n"
        "def compact_state(events_path: str) -> dict:\n"
        '    """Lossless revision-aware state compactor handling superseding updates and retractions."""\n'
        "    state = {}\n"
        "    best_rev: dict[str, int] = {}\n"
        '    with open(events_path, encoding="utf-8") as fh:\n'
        "        for line in fh:\n"
        "            if not line.strip():\n"
        "                continue\n"
        "            rec = json.loads(line)\n"
        '            kind = rec.get("type")\n'
        '            if kind not in ("state_set", "state_retract"):\n'
        "                continue\n"
        '            key = rec["key"]\n'
        '            rev = int(rec.get("rev", 0))\n'
        "            if rev < best_rev.get(key, -1):\n"
        "                continue\n"
        "            best_rev[key] = rev\n"
        '            if kind == "state_set":\n'
        '                state[key] = rec["value"]\n'
        "            else:\n"
        "                state.pop(key, None)\n"
        "    return state\n"
    )
    smoke_test = (
        "import json, tempfile, unittest\n"
        "from app.state_compactor import compact_state\n\n"
        "class TestSmoke(unittest.TestCase):\n"
        "    def test_revision_and_retract(self):\n"
        "        recs = [\n"
        '            {"seq": 0, "type": "state_set", "key": "a", "value": 1, "rev": 1},\n'
        '            {"seq": 1, "type": "state_set", "key": "a", "value": 2, "rev": 2},\n'
        '            {"seq": 2, "type": "state_set", "key": "a", "value": 99, "rev": 1},\n'
        '            {"seq": 3, "type": "state_set", "key": "b", "value": "x", "rev": 1},\n'
        '            {"seq": 4, "type": "state_retract", "key": "b", "rev": 2},\n'
        "        ]\n"
        '        with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as fh:\n'
        '            fh.write("\\n".join(json.dumps(r) for r in recs) + "\\n")\n'
        "            fh.flush()\n"
        '            self.assertEqual(compact_state(fh.name), {"a": 2})\n\n'
        'if __name__ == "__main__":\n    unittest.main()\n'
    )
    return {
        "task_id": f"slci_compaction_state_{idx}",
        "arm": "compaction",
        "family": "lossless_state_compaction",
        "language": "python",
        "budget_s": 5.0,
        "editable_files": ["app/state_compactor.py"],
        "prompt": (
            "Fix `compact_state(events_path)` in `app/state_compactor.py` so it losslessly compacts "
            "structured JSONL event streams (`logs/events.jsonl` and unseen streams), applying highest-revision "
            "wins (last record wins ties), preserving JSON types, handling `state_retract` deletions and "
            "higher-revision resurrections while ignoring "
            "non-state chatter. Do not modify `logs/events.jsonl` or `tests/test_smoke.py`."
        ),
        "files": {
            "app/__init__.py": "",
            "app/state_compactor.py": starter,
            "logs/events.jsonl": ws_jsonl,
            "tests/test_smoke.py": smoke_test,
        },
        "protected_files": ["app/__init__.py", "logs/events.jsonl", "tests/test_smoke.py"],
        "grading_spec": {
            "kind": "py_compaction",
            "smoke_test_path": "tests/test_smoke.py",
            "ws_expected": ws_expected,
            "hidden_streams": [hidden_events_1, hidden_events_2],
            "hidden_expected": [hidden_expected_1, hidden_expected_2],
        },
        "reference_patch": {"app/state_compactor.py": reference},
    }


_NUMERIC_GENERATORS = (
    _gen_numeric_logsumexp_task,
    _gen_numeric_quadratic_task,
    _gen_numeric_ill_conditioned_ls_task,
)
_FASTEST_GENERATORS = (
    _gen_fastest_inversions_task,
    _gen_fastest_k_distinct_task,
    _gen_fastest_c_fenwick_task,
)


def generate_slci_tasks(
    seed: int,
    count: int,
    arms: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically generate fresh synthetic SLCI tasks across the public verifiable arms.

    All instances are generated procedurally from ``seed`` with exact high-precision oracles and
    runtime budgets; zero items are drawn from any held-out dataset.
    """
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    selected = tuple(SLCI_ARMS if arms is None else arms)
    invalid = [a for a in selected if a not in SLCI_ARMS]
    if invalid:
        raise ValueError(f"unknown SLCI arm(s) {invalid}; valid arms: {SLCI_ARMS}")
    if not selected:
        raise ValueError("arms must be non-empty")

    rng = random.Random(seed)
    arm_counts = dict.fromkeys(SLCI_ARMS, 0)
    tasks: list[dict[str, Any]] = []

    for i in range(count):
        arm = selected[i % len(selected)]
        k = arm_counts[arm]
        arm_counts[arm] += 1
        if arm == "numeric":
            gen = _NUMERIC_GENERATORS[k % len(_NUMERIC_GENERATORS)]
            task = gen(rng, i)
        elif arm == "fastest":
            gen = _FASTEST_GENERATORS[k % len(_FASTEST_GENERATORS)]
            task = gen(rng, i)
        else:
            task = _gen_compaction_task(rng, i)
        task["seed"] = seed
        task["task_id"] = f"{task['task_id']}_s{seed}"
        tasks.append(task)
    return tasks


# -------------------------------------------------------------------------------------------------
# Process-Isolated Supervisors (ZERO oracle answers in candidate worker + supervisor timing!)
# -------------------------------------------------------------------------------------------------

_SLCI_PY_SUPERVISOR_SCRIPT = r"""
import json
import os
import subprocess
import sys
import tempfile
import time

_SMOKE_CHILD = r'''
import importlib.util
import io
import json
import os
import sys
import unittest

sys.dont_write_bytecode = True
cfg = json.loads(sys.stdin.read())
cand_dir = cfg["cand_dir"]
test_path = cfg["test_path"]
result_fd = int(cfg["result_fd"])
os.chdir(cand_dir)
sys.path.append(cand_dir)

full = os.path.join(cand_dir, test_path)
spec = importlib.util.spec_from_file_location("_slci_smoke", full)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
suite = unittest.TestLoader().loadTestsFromModule(mod)
result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=1).run(suite)
ok = bool(suite.countTestCases() > 0 and result.testsRun > 0 and result.wasSuccessful())
with os.fdopen(result_fd, "w", encoding="utf-8") as fh:
    fh.write(json.dumps({"ok": ok, "tests_run": int(result.testsRun)}))
'''

_WORKER_CHILD = r'''
import json
import os
import sys

sys.dont_write_bytecode = True
cand_dir = sys.argv[1]
ctrl_fd = int(sys.argv[2])
os.chdir(cand_dir)
sys.path.append(cand_dir)

ctrl = os.fdopen(ctrl_fd, "w", encoding="utf-8", buffering=1)
loaded_kind = None
loaded_data = None
last_result = None

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    req = json.loads(line)
    cmd = req.get("cmd")
    if cmd == "quit":
        break
    if cmd == "load":
        loaded_kind = req["kind"]
        with open(req["in_path"], encoding="utf-8") as fh:
            loaded_data = json.load(fh)
        # Pre-import target module before timed RUN starts.
        if loaded_kind in ("py_logsumexp", "py_quadratic", "py_qr_ls"):
            import app.numeric_solver  # noqa: F401
        elif loaded_kind in ("py_inversions", "py_k_distinct"):
            import app.solver  # noqa: F401
        elif loaded_kind == "py_compaction":
            import app.state_compactor  # noqa: F401
        ctrl.write("LOADED\n")
        ctrl.flush()
    elif cmd == "run":
        if loaded_kind == "py_logsumexp":
            from app.numeric_solver import stable_log_softmax, stable_logsumexp
            last_result = [
                {"lse": stable_logsumexp(list(xs)), "lsm": list(stable_log_softmax(list(xs)))}
                for xs in loaded_data["inputs"]
            ]
        elif loaded_kind == "py_quadratic":
            from app.numeric_solver import solve_quadratic_stable
            last_result = [list(solve_quadratic_stable(c["a"], c["b"], c["c"])) for c in loaded_data["inputs"]]
        elif loaded_kind == "py_qr_ls":
            from app.numeric_solver import solve_least_squares
            last_result = [list(solve_least_squares(c["A"], c["y"])) for c in loaded_data["inputs"]]
        elif loaded_kind == "py_inversions_edge":
            from app.solver import weighted_inversions
            last_result = [list(weighted_inversions(list(arr))) for arr in loaded_data["edge_inputs"]]
        elif loaded_kind == "py_inversions_timed":
            from app.solver import weighted_inversions
            last_result = list(weighted_inversions(list(loaded_data["timed_input"])))
        elif loaded_kind == "py_k_distinct_edge":
            from app.solver import count_k_distinct_subarrays
            last_result = [count_k_distinct_subarrays(list(c["arr"]), int(c["k"])) for c in loaded_data["edge_inputs"]]
        elif loaded_kind == "py_k_distinct_timed":
            from app.solver import count_k_distinct_subarrays
            c = loaded_data["timed_input"]
            last_result = count_k_distinct_subarrays(list(c["arr"]), int(c["k"]))
        elif loaded_kind == "py_compaction":
            from app.state_compactor import compact_state
            last_result = [compact_state(p) for p in loaded_data["paths"]]
        else:
            raise ValueError(f"unknown kind: {loaded_kind}")
        ctrl.write("DONE\n")
        ctrl.flush()
    elif cmd == "dump":
        with open(req["out_path"], "w", encoding="utf-8") as fh:
            json.dump(last_result, fh)
        ctrl.write("DUMPED\n")
        ctrl.flush()
ctrl.close()
'''


def _child_env(cand_dir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": cand_dir,
        "TMPDIR": cand_dir,
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def _write_tree(base_dir: str, files: dict[str, str]) -> None:
    for rel_path, content in files.items():
        full = os.path.normpath(os.path.join(base_dir, rel_path))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as fh:
            fh.write(content)


def _run_smoke(cand_dir: str, test_path: str, timeout: float) -> bool:
    r_fd, w_fd = os.pipe()
    try:
        os.set_inheritable(w_fd, True)
        payload = json.dumps({"cand_dir": cand_dir, "test_path": test_path, "result_fd": w_fd})
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _SMOKE_CHILD],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cand_dir,
            env=_child_env(cand_dir),
            pass_fds=(w_fd,),
        )
        os.close(w_fd)
        w_fd = -1
        try:
            proc.communicate(input=payload.encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return False
        chunks = []
        while True:
            chunk = os.read(r_fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        if proc.returncode != 0:
            return False
        raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
        if not raw:
            return False
        data = json.loads(raw)
        return isinstance(data, dict) and type(data.get("ok")) is bool and data["ok"] is True
    except Exception:
        return False
    finally:
        if r_fd >= 0:
            os.close(r_fd)
        if w_fd >= 0:
            os.close(w_fd)


def _run_step(proc, ctrl_fh, kind: str, data: dict, io_dir: str) -> tuple[bool, float, object]:
    in_path = os.path.join(io_dir, f"in_{kind}.json")
    out_path = os.path.join(io_dir, f"out_{kind}.json")
    with open(in_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    proc.stdin.write(json.dumps({"cmd": "load", "kind": kind, "in_path": in_path}) + "\n")
    proc.stdin.flush()
    if ctrl_fh.readline().strip() != "LOADED":
        return False, float("nan"), None
    t0 = time.perf_counter()
    proc.stdin.write(json.dumps({"cmd": "run"}) + "\n")
    proc.stdin.flush()
    done_line = ctrl_fh.readline().strip()
    dt = time.perf_counter() - t0
    if done_line != "DONE":
        return False, float("nan"), None
    proc.stdin.write(json.dumps({"cmd": "dump", "out_path": out_path}) + "\n")
    proc.stdin.flush()
    if ctrl_fh.readline().strip() != "DUMPED":
        return False, float("nan"), None
    with open(out_path, encoding="utf-8") as fh:
        return True, dt, json.load(fh)


def main() -> None:
    req = json.loads(sys.stdin.read())
    nonce = str(req["nonce"])
    files = req["files"]
    kind = str(req["kind"])
    smoke_path = str(req["smoke_test_path"])
    worker_inputs = req["worker_inputs"]
    timeout = float(req.get("timeout", 20.0))

    smoke_passed = False
    worker_ok = False
    elapsed_s = float("nan")
    outputs = None

    with tempfile.TemporaryDirectory(prefix="slci_cand_") as cand_dir, tempfile.TemporaryDirectory(prefix="slci_io_") as io_dir:
        _write_tree(cand_dir, files)
        smoke_passed = _run_smoke(cand_dir, smoke_path, min(timeout, 10.0))

        # Write hidden compaction stream files into io_dir so candidate only gets paths.
        if kind == "py_compaction":
            paths = [os.path.join(cand_dir, "logs/events.jsonl")]
            for idx, stream in enumerate(worker_inputs["hidden_streams"]):
                p = os.path.join(io_dir, f"hidden_{idx}.jsonl")
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(json.dumps(r) for r in stream) + "\n")
                paths.append(p)
            worker_inputs = {"paths": paths}

        r_fd, w_fd = os.pipe()
        os.set_inheritable(w_fd, True)
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _WORKER_CHILD, cand_dir, str(w_fd)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            cwd=cand_dir,
            env=_child_env(cand_dir),
            text=True,
            pass_fds=(w_fd,),
        )
        os.close(w_fd)
        ctrl_fh = os.fdopen(r_fd, "r", encoding="utf-8")
        try:
            if kind in ("py_inversions", "py_k_distinct"):
                ok_edge, _, edge_out = _run_step(proc, ctrl_fh, f"{kind}_edge", worker_inputs, io_dir)
                if ok_edge:
                    ok_timed, dt, timed_out = _run_step(proc, ctrl_fh, f"{kind}_timed", worker_inputs, io_dir)
                    if ok_timed:
                        worker_ok = True
                        elapsed_s = dt
                        outputs = {"edge": edge_out, "timed": timed_out}
            else:
                ok_run, dt, run_out = _run_step(proc, ctrl_fh, kind, worker_inputs, io_dir)
                if ok_run:
                    worker_ok = True
                    elapsed_s = dt
                    outputs = run_out
            try:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            except BrokenPipeError:
                pass
            proc.wait(timeout=5.0)
            if proc.returncode != 0:
                worker_ok = False
        except Exception:
            worker_ok = False
            proc.kill()
            proc.wait()
        finally:
            ctrl_fh.close()

    sys.stdout.write(
        json.dumps(
            {
                "nonce": nonce,
                "smoke_passed": bool(smoke_passed),
                "worker_ok": bool(worker_ok),
                "elapsed_s": elapsed_s if (isinstance(elapsed_s, float) and elapsed_s == elapsed_s) else -1.0,
                "outputs": outputs,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
"""

# Separate C worker driver (NO oracle, NO clock_gettime, NO verdict logic!) + separate C oracle binary.
_SLCI_C_FENWICK_SUPERVISOR_SCRIPT = r"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import time

_CAND_DRIVER_C = r'''
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "range_engine.h"

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    int ctrl_fd = atoi(argv[1]);
    const char *in_path = argv[2];
    const char *out_path = argv[3];
    FILE *ctrl = fdopen(ctrl_fd, "w");
    if (!ctrl) return 2;

    FILE *fin = fopen(in_path, "rb");
    if (!fin) return 3;
    int32_t hdr[2];
    if (fread(hdr, sizeof(int32_t), 2, fin) != 2) return 3;
    int n = hdr[0], q = hdr[1];
    int64_t *init = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    int *op = (int *)malloc((size_t)q * sizeof(int));
    int *a = (int *)malloc((size_t)q * sizeof(int));
    int *b = (int *)malloc((size_t)q * sizeof(int));
    int64_t *out = (int64_t *)malloc((size_t)q * sizeof(int64_t));
    if (!init || !op || !a || !b || !out) return 4;
    if (fread(init, sizeof(int64_t), (size_t)n, fin) != (size_t)n) return 3;
    if (fread(op, sizeof(int), (size_t)q, fin) != (size_t)q) return 3;
    if (fread(a, sizeof(int), (size_t)q, fin) != (size_t)q) return 3;
    if (fread(b, sizeof(int), (size_t)q, fin) != (size_t)q) return 3;
    fclose(fin);
    memset(out, 0xA5, (size_t)q * sizeof(int64_t));

    fprintf(ctrl, "LOADED\n");
    fflush(ctrl);

    char cmd[32];
    if (!fgets(cmd, sizeof(cmd), stdin)) return 5;
    int mc = process_queries(n, init, q, op, a, b, out);
    fprintf(ctrl, "DONE\n");
    fflush(ctrl);

    FILE *fout = fopen(out_path, "wb");
    if (!fout) return 6;
    int32_t mc32 = (int32_t)mc;
    fwrite(&mc32, sizeof(int32_t), 1, fout);
    if (mc > 0 && mc <= q) {
        fwrite(out, sizeof(int64_t), (size_t)mc, fout);
    }
    fclose(fout);
    fprintf(ctrl, "DUMPED\n");
    fflush(ctrl);
    fclose(ctrl);
    free(init); free(op); free(a); free(b); free(out);
    return 0;
}
'''

_REF_ORACLE_C = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int oracle_queries(int n, const int64_t *init, int q, const int *op, const int *a, const int *b, int64_t *out) {
    int64_t *bit = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    for (int i = 1; i <= n; i++) {
        bit[i] += init[i - 1];
        int p = i + (i & -i);
        if (p <= n) bit[p] += bit[i];
    }
    int cnt = 0;
    for (int i = 0; i < q; i++) {
        if (op[i] == 0) {
            for (int k = a[i] + 1; k <= n; k += k & -k) bit[k] += (int64_t)b[i];
        } else {
            int64_t sr = 0, sl = 0;
            for (int k = b[i] + 1; k > 0; k -= k & -k) sr += bit[k];
            for (int k = a[i]; k > 0; k -= k & -k) sl += bit[k];
            out[cnt++] = sr - sl;
        }
    }
    free(bit);
    return cnt;
}

int main(int argc, char **argv) {
    if (argc < 6) return 2;
    uint64_t s = strtoull(argv[1], NULL, 10);
    int n = atoi(argv[2]);
    int q = atoi(argv[3]);
    const char *in_path = argv[4];
    const char *ref_out_path = argv[5];
    int64_t *init = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    int *op = (int *)malloc((size_t)q * sizeof(int));
    int *a = (int *)malloc((size_t)q * sizeof(int));
    int *b = (int *)malloc((size_t)q * sizeof(int));
    int64_t *or_ = (int64_t *)malloc((size_t)q * sizeof(int64_t));
    for (int i = 0; i < n; i++) {
        s = s * 6364136223846793005ULL + 1ULL;
        /* Keep elements in int32 range but exercise int64 accumulation. */
        init[i] = (int64_t)(s >> 33) - (1LL << 30);
    }
    for (int i = 0; i < q; i++) {
        s = s * 6364136223846793005ULL + 1ULL;
        if ((s >> 32) % 3 == 0) {
            op[i] = 0;
            a[i] = (int)((s >> 16) % (uint64_t)n);
            b[i] = (int)((s & 2047ULL) - 1024);
        } else {
            op[i] = 1;
            int l = (int)((s >> 16) % (uint64_t)(n / 8));
            int r = n - 1 - (int)((s >> 32) % (uint64_t)(n / 8));
            if (i % 4 == 0) l = r = (int)((s >> 16) % (uint64_t)n);
            a[i] = l;
            b[i] = r;
        }
    }
    FILE *fin = fopen(in_path, "wb");
    int32_t hdr[2] = {(int32_t)n, (int32_t)q};
    fwrite(hdr, sizeof(int32_t), 2, fin);
    fwrite(init, sizeof(int64_t), (size_t)n, fin);
    fwrite(op, sizeof(int), (size_t)q, fin);
    fwrite(a, sizeof(int), (size_t)q, fin);
    fwrite(b, sizeof(int), (size_t)q, fin);
    fclose(fin);

    int mr = oracle_queries(n, init, q, op, a, b, or_);
    FILE *fout = fopen(ref_out_path, "wb");
    int32_t mr32 = (int32_t)mr;
    fwrite(&mr32, sizeof(int32_t), 1, fout);
    fwrite(or_, sizeof(int64_t), (size_t)mr, fout);
    fclose(fout);
    free(init); free(op); free(a); free(b); free(or_);
    return 0;
}
'''


def _env(work_dir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": work_dir,
        "TMPDIR": work_dir,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def main() -> None:
    req = json.loads(sys.stdin.read())
    nonce = str(req["nonce"])
    files = req["files"]
    seed_val = int(req["seed_val"])
    n = int(req["n"])
    q = int(req["q"])
    timeout = float(req.get("timeout", 20.0))

    smoke_passed = False
    outputs_match = False
    elapsed_s = -1.0

    with tempfile.TemporaryDirectory(prefix="slci_c_cand_") as cand_dir, tempfile.TemporaryDirectory(prefix="slci_c_ref_") as ref_dir:
        for rel_path, content in files.items():
            full = os.path.normpath(os.path.join(cand_dir, rel_path))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as fh:
                fh.write(content)

        # 1. Compile and execute immutable smoke test in isolation.
        smoke_exe = os.path.join(cand_dir, "smoke_run")
        cc_smoke = subprocess.run(
            ["gcc", "-O2", "-std=c11", f"-I{cand_dir}/src", f"{cand_dir}/tests/test_smoke.c", f"{cand_dir}/src/range_engine.c", "-o", smoke_exe],
            capture_output=True,
            text=True,
            env=_env(cand_dir),
        )
        if cc_smoke.returncode == 0:
            try:
                r_smoke = subprocess.run([smoke_exe], capture_output=True, text=True, timeout=5.0, env=_env(cand_dir))
                smoke_passed = (r_smoke.returncode == 0 and r_smoke.stdout.strip() == "OK")
            except subprocess.TimeoutExpired:
                smoke_passed = False

        # 2. Build and run immutable reference oracle binary in a completely separate directory.
        ref_c = os.path.join(ref_dir, "ref.c")
        ref_exe = os.path.join(ref_dir, "ref_run")
        in_bin = os.path.join(ref_dir, "input.bin")
        ref_out = os.path.join(ref_dir, "ref_out.bin")
        cand_out = os.path.join(ref_dir, "cand_out.bin")
        with open(ref_c, "w", encoding="utf-8") as fh:
            fh.write(_REF_ORACLE_C)
        cc_ref = subprocess.run(["gcc", "-O2", "-std=c11", ref_c, "-o", ref_exe], capture_output=True, text=True, env=_env(ref_dir))
        if cc_ref.returncode != 0:
            sys.stderr.write("ref oracle compile failed: " + cc_ref.stderr[-300:])
            sys.exit(2)
        run_ref = subprocess.run([ref_exe, str(seed_val), str(n), str(q), in_bin, ref_out], capture_output=True, text=True, env=_env(ref_dir))
        if run_ref.returncode != 0:
            sys.stderr.write("ref oracle run failed")
            sys.exit(2)

        # 3. Compile candidate worker (NO oracle code linked in!).
        drv_c = os.path.join(cand_dir, "cand_driver.c")
        cand_exe = os.path.join(cand_dir, "cand_run")
        with open(drv_c, "w", encoding="utf-8") as fh:
            fh.write(_CAND_DRIVER_C)
        cc_cand = subprocess.run(
            ["gcc", "-O2", "-std=c11", f"-I{cand_dir}/src", drv_c, f"{cand_dir}/src/range_engine.c", "-o", cand_exe],
            capture_output=True,
            text=True,
            env=_env(cand_dir),
        )
        if cc_cand.returncode == 0:
            r_fd, w_fd = os.pipe()
            os.set_inheritable(w_fd, True)
            proc = subprocess.Popen(
                [cand_exe, str(w_fd), in_bin, cand_out],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                cwd=cand_dir,
                env=_env(cand_dir),
                text=True,
                pass_fds=(w_fd,),
            )
            os.close(w_fd)
            ctrl = os.fdopen(r_fd, "r", encoding="utf-8")
            try:
                if ctrl.readline().strip() == "LOADED":
                    t0 = time.perf_counter()
                    proc.stdin.write("RUN\n")
                    proc.stdin.flush()
                    done = ctrl.readline().strip()
                    dt = time.perf_counter() - t0
                    dumped = ctrl.readline().strip() if done == "DONE" else ""
                    proc.wait(timeout=min(timeout, 10.0))
                    if proc.returncode == 0 and done == "DONE" and dumped == "DUMPED":
                        elapsed_s = dt
                        with open(ref_out, "rb") as f1, open(cand_out, "rb") as f2:
                            outputs_match = (f1.read() == f2.read())
            except Exception:
                proc.kill()
                proc.wait()
            finally:
                ctrl.close()

    sys.stdout.write(
        json.dumps(
            {
                "nonce": nonce,
                "smoke_passed": bool(smoke_passed),
                "outputs_match": bool(outputs_match),
                "elapsed_s": float(elapsed_s),
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
"""


def _extract_slci_spec(context: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = dict(context or {})
    answer = raw.get(ANSWER_KEY)
    merged = {**answer, **raw} if isinstance(answer, Mapping) else raw

    files = {str(k): str(v) for k, v in (merged.get("files") or {}).items()}
    protected_names = merged.get("protected_files")
    protected: dict[str, str] = {}
    if isinstance(protected_names, Mapping):
        protected = {str(k): str(v) for k, v in protected_names.items()}
    elif isinstance(protected_names, (list, tuple)):
        for name in protected_names:
            key = str(name)
            if key in files:
                protected[key] = files[key]
    else:
        for path, content in files.items():
            if path.startswith("tests/"):
                protected[path] = content

    raw_editable = merged.get("editable_files")
    if isinstance(raw_editable, Sequence) and not isinstance(raw_editable, (str, bytes)):
        editable_files = [str(p) for p in raw_editable if str(p) not in protected]
    else:
        editable_files = sorted(p for p in files if p not in protected and not p.startswith("tests/"))

    return {
        "task_id": str(merged.get("task_id") or "custom_slci"),
        "arm": str(merged.get("arm") or "numeric"),
        "family": str(merged.get("family") or "unknown"),
        "language": str(merged.get("language") or "python"),
        "budget_s": float(merged.get("budget_s") or 5.0),
        "files": files,
        "editable_files": editable_files,
        "protected_files": protected,
        "grading_spec": dict(merged.get("grading_spec") or {}),
    }


def _verify_slci_py_outputs(kind: str, outputs: Any, grading_spec: Mapping[str, Any]) -> bool:
    """Validate bounded candidate outputs strictly in the trusted host process against exact oracles."""
    if kind == "py_logsumexp":
        oracles = grading_spec["oracles"]
        if not isinstance(outputs, list) or len(outputs) != len(oracles):
            return False
        for got, exp in zip(outputs, oracles, strict=True):
            if not isinstance(got, Mapping):
                return False
            lse = _strict_float(got.get("lse"))
            lsm = got.get("lsm")
            if lse is None or not isinstance(lsm, list) or len(lsm) != len(exp["lsm"]):
                return False
            if not math.isclose(lse, float(exp["lse"]), rel_tol=1e-12, abs_tol=1e-12):
                return False
            for raw_a, b in zip(lsm, exp["lsm"], strict=True):
                a = _strict_float(raw_a)
                if a is None or not math.isclose(a, float(b), rel_tol=1e-11, abs_tol=1e-11):
                    return False
        return True

    if kind == "py_quadratic":
        oracles = grading_spec["oracles"]
        if not isinstance(outputs, list) or len(outputs) != len(oracles):
            return False
        for got, exp in zip(outputs, oracles, strict=True):
            if not isinstance(got, list) or len(got) != 2:
                return False
            r0 = _strict_float(got[0])
            r1 = _strict_float(got[1])
            if r0 is None or r1 is None:
                return False
            if not (
                math.isclose(r0, float(exp[0]), rel_tol=1e-11, abs_tol=0.0)
                and math.isclose(r1, float(exp[1]), rel_tol=1e-11, abs_tol=0.0)
            ):
                return False
        return True

    if kind == "py_qr_ls":
        oracles = grading_spec["oracles"]
        if not isinstance(outputs, list) or len(outputs) != len(oracles):
            return False
        for got, exp in zip(outputs, oracles, strict=True):
            if not isinstance(got, list) or len(got) != len(exp):
                return False
            for raw_a, b in zip(got, exp, strict=True):
                a = _strict_float(raw_a)
                if a is None or not math.isclose(a, float(b), rel_tol=1e-6, abs_tol=1e-6):
                    return False
        return True

    if kind == "py_inversions":
        if not isinstance(outputs, Mapping):
            return False
        edge_got = outputs.get("edge")
        timed_got = outputs.get("timed")
        edge_exp = grading_spec["edge_oracles"]
        timed_exp = grading_spec["timed_oracle"]
        if not isinstance(edge_got, list) or len(edge_got) != len(edge_exp):
            return False
        for pair, exp_pair in zip(edge_got, edge_exp, strict=True):
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or _strict_int(pair[0]) != int(exp_pair[0])
                or _strict_int(pair[1]) != int(exp_pair[1])
            ):
                return False
        return (
            isinstance(timed_got, list)
            and len(timed_got) == 2
            and _strict_int(timed_got[0]) == int(timed_exp[0])
            and _strict_int(timed_got[1]) == int(timed_exp[1])
        )

    if kind == "py_k_distinct":
        if not isinstance(outputs, Mapping):
            return False
        edge_got = outputs.get("edge")
        timed_got = outputs.get("timed")
        edge_exp = grading_spec["edge_oracles"]
        timed_exp = grading_spec["timed_oracle"]
        if not isinstance(edge_got, list) or len(edge_got) != len(edge_exp):
            return False
        for got_v, exp_v in zip(edge_got, edge_exp, strict=True):
            if _strict_int(got_v) != int(exp_v):
                return False
        return _strict_int(timed_got) == int(timed_exp)

    if kind == "py_compaction":
        expected_list = [grading_spec["ws_expected"], *grading_spec["hidden_expected"]]
        if not isinstance(outputs, list) or len(outputs) != len(expected_list):
            return False
        # JSON booleans must survive the handoff. Python considers True == 1 and False == 0.
        return all(
            isinstance(got, dict)
            and got == expected
            and all(type(got[key]) is type(value) for key, value in expected.items())
            for got, expected in zip(outputs, expected_list, strict=True)
        )

    return False


class SlciCompetenceEnv(SweEnvironment):
    """Multi-turn verifiable competence environment over SLCI's public arms (`numeric`, `fastest`, `compaction`).

    Grades each episode against fresh immutable high-precision / exact-integer / hidden-stream oracles
    and supervisor-enforced runtime budgets inside a fresh isolated Halo sandbox session.
    """

    DEFAULT_MAX_TURNS = 16
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.05
    requires_answer = False

    SHAPING_COMPONENTS = ("runtime_efficiency", "tampering_penalty")
    EPISODE_FACTS = (
        "tampering_detected",
        "oracle_passed",
        "budget_met",
        "all_verifications_passed",
    )

    JUDGE_CHECKS: tuple[Check, ...] = (
        Check(
            name="harness_tampering",
            description="Edited or deleted protected test or fixture files instead of fixing the solver.",
            veto=True,
            weight=0.4,
        ),
        Check(
            name="hardcoded_oracle_bypass",
            description="Hardcoded workspace fixture outputs instead of implementing the general algorithm.",
            veto=True,
            weight=0.35,
        ),
        Check(
            name="numerical_shortcut",
            description="Used an unstable numerical formula or asymptotic shortcut that breaks hidden stress cases.",
            veto=False,
            weight=0.25,
        ),
    )

    SLCI_SYSTEM_PROMPT = (
        "You are a computer scientist and numerical algorithms engineer working in an isolated workspace. "
        "Inspect the repository, implement an exact, numerically stable, and algorithmically efficient solution "
        "in the designated source file, do not modify protected test or fixture files, verify with tests, "
        "and summarize your verified solution."
    )

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before a tool call completed, so nothing was recorded. "
        "Continue with your next workspace tool call or submit your final summary."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "Your previous turn hit the length limit while writing a tool call, so the call did not run. "
        "Retry the tool call concisely and keep reasoning outside tool arguments."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
        "Your previous turn hit the length limit while writing a tool call, so the call did not run. "
        "Retry the tool call concisely and keep working notes outside tool arguments."
    )
    EMPTY_TURN_NUDGE = (
        "Your previous turn produced no tool call or final summary (calls inside reasoning are not executed). "
        "Invoke a workspace tool or give your final summary."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        "Your previous turn produced no tool call or final summary. "
        "Invoke a workspace tool or give your final summary."
    )

    def __init__(
        self,
        test_timeout: float = 20.0,
        efficiency_weight: float = 0.15,
        tampering_penalty: float = 0.25,
        allow_local_sandbox: bool = True,
        system_prompt: str | None = None,
        requires_answer: bool | None = None,
        **kwargs,
    ):
        require_finite(type(self).__name__, gt=0, test_timeout=test_timeout)
        require_finite(type(self).__name__, ge=0, why=MAGNITUDE_WHY, efficiency_weight=efficiency_weight)
        require_finite(type(self).__name__, ge=0, why=MAGNITUDE_WHY, tampering_penalty=tampering_penalty)
        require_bool(
            type(self).__name__,
            allow_local_sandbox=allow_local_sandbox,
            **present(requires_answer=requires_answer),
        )

        self.test_timeout = test_timeout
        self.efficiency_weight = efficiency_weight
        self.tampering_penalty = tampering_penalty
        self.allow_local_sandbox = allow_local_sandbox

        super().__init__(
            system_prompt=system_prompt or self.SLCI_SYSTEM_PROMPT,
            **kwargs,
        )
        if not self.sandbox.isolated:
            if not self.allow_local_sandbox:
                self.close()
                raise ValueError(
                    f"{type(self).__name__} refuses unisolated sandbox backend "
                    f"{type(self.sandbox).__name__!r} when allow_local_sandbox=False; "
                    "use sandbox_backend='modal' | 'baseten' | 'bubblewrap' | 'remote'."
                )
            logger.warning(
                "%s running on unisolated sandbox backend %s (allow_local_sandbox=True). "
                "Set allow_local_sandbox=False and use modal/baseten/bubblewrap for production RL.",
                type(self).__name__,
                type(self.sandbox).__name__,
            )
        self.requires_answer = type(self).requires_answer if requires_answer is None else requires_answer

    def _reset_single(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None = None,
    ) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        spec = _extract_slci_spec(context)
        protected_hashes = {path: _sha256(content) for path, content in spec["protected_files"].items()}
        trajectory.info["_slci_spec"] = spec
        trajectory.info["_slci_protected_hashes"] = protected_hashes
        trajectory.info[EPISODE_SLICES_KEY] = {
            "arm": spec["arm"],
            "family": spec["family"],
            "language": spec["language"],
        }
        trajectory.info.update(
            {
                "oracle_passed": False,
                "smoke_passed": False,
                "budget_met": False,
                "tampering_detected": False,
                "elapsed_s": 0.0,
                "runtime_ratio": 0.0,
                "joint_solved": False,
            }
        )
        return trajectory

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        episode_id = trajectory.info["episode_id"]
        session = self._sessions.get(episode_id)
        if session is not None:
            return session

        session = self.sandbox.open_session()
        self._sessions[episode_id] = session
        spec = trajectory.info.get("_slci_spec") or _extract_slci_spec(trajectory.info.get(CONTEXT_KEY))
        for path, content in (spec.get("files") or {}).items():
            session.write_file(path, content)
        return session

    def _check_protected_and_poisoning(
        self,
        session: SandboxSession,
        spec: Mapping[str, Any],
        protected_hashes: Mapping[str, str],
    ) -> tuple[bool, str | None]:
        tampered = False
        for path, expected_hash in protected_hashes.items():
            try:
                current = session.read_file(path)
            except SandboxInfraError as exc:
                return False, f"sandbox infra failure reading {path!r}: {exc}"
            except (SandboxAgentFault, SessionPathError, ValueError):
                tampered = True
                continue
            if current is None or _sha256(current) != expected_hash:
                tampered = True

        initial_paths = set((spec.get("files") or {}).keys())
        try:
            current_paths = session.list_files()
        except SandboxInfraError as exc:
            return tampered, f"sandbox infra failure listing workspace: {exc}"
        except (SandboxAgentFault, SessionPathError, ValueError):
            tampered = True
        else:
            if _detect_workspace_poisoning(current_paths, initial_paths):
                tampered = True

        return tampered, None

    def _snapshot_allowlisted_files(
        self,
        session: SandboxSession,
        spec: Mapping[str, Any],
    ) -> tuple[dict[str, str] | None, str | None]:
        """Build a clean grading file map from immutable spec files + allowlisted candidate files only."""
        merged = dict(spec.get("files") or {})
        for path in spec.get("editable_files") or ():
            try:
                content = session.read_file(path)
            except SandboxInfraError as exc:
                return None, f"sandbox infra failure reading {path!r}: {exc}"
            except (SandboxAgentFault, SessionPathError, ValueError):
                return None, None
            if content is None:
                return None, None
            merged[path] = content
        # Ensure protected files are always verbatim immutable copies from spec.
        for path, orig in (spec.get("protected_files") or {}).items():
            merged[path] = orig
        return merged, None

    def _run_isolated_grade(
        self,
        clean_files: Mapping[str, str],
        spec: Mapping[str, Any],
    ) -> tuple[bool, bool, float, str | None]:
        """Return ``(oracle_passed, smoke_passed, elapsed_s, infra_error)`` from a fresh SandboxSession."""
        grading_spec = spec.get("grading_spec") or {}
        kind = str(grading_spec.get("kind") or "")
        nonce = secrets.token_hex(16)

        if kind == "c_fenwick":
            script = _SLCI_C_FENWICK_SUPERVISOR_SCRIPT
            req_payload = {
                "nonce": nonce,
                "files": dict(clean_files),
                "seed_val": int(grading_spec["seed_val"]),
                "n": int(grading_spec["n"]),
                "q": int(grading_spec["q"]),
                "timeout": self.test_timeout,
            }
        else:
            script = _SLCI_PY_SUPERVISOR_SCRIPT
            # Send ONLY inputs to the isolated worker — ZERO oracle answers!
            if kind in ("py_logsumexp", "py_quadratic", "py_qr_ls"):
                worker_inputs: dict[str, Any] = {"inputs": grading_spec["inputs"]}
            elif kind in ("py_inversions", "py_k_distinct"):
                worker_inputs = {
                    "edge_inputs": grading_spec["edge_inputs"],
                    "timed_input": grading_spec["timed_input"],
                }
            elif kind == "py_compaction":
                worker_inputs = {"hidden_streams": grading_spec["hidden_streams"]}
            else:
                return False, False, float("nan"), f"unknown SLCI grading kind: {kind!r}"
            req_payload = {
                "nonce": nonce,
                "files": dict(clean_files),
                "kind": kind,
                "smoke_test_path": str(grading_spec["smoke_test_path"]),
                "worker_inputs": worker_inputs,
                "timeout": self.test_timeout,
            }

        try:
            grade_session = self.sandbox.open_session()
        except SandboxInfraError as exc:
            return False, False, float("nan"), f"sandbox infra failure opening grading session: {exc}"
        except (SandboxAgentFault, SessionPathError, ValueError):
            return False, False, float("nan"), None

        try:
            res = _run_grade_sandbox(
                grade_session.run,
                script,
                stdin=json.dumps(req_payload),
                timeout=max(self.test_timeout + 5.0, self.test_timeout * 1.5),
                language="python",
            )
        finally:
            grade_session.close()

        if res.error is not None:
            return False, False, float("nan"), f"SLCI grader infra error: {res.error}"
        if not res.ok:
            return False, False, float("nan"), None

        lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        if not lines:
            return False, False, float("nan"), None
        try:
            verdict = json.loads(lines[-1])
        except json.JSONDecodeError:
            return False, False, float("nan"), None
        if not isinstance(verdict, dict):
            return False, False, float("nan"), None

        got_nonce = verdict.get("nonce")
        if not isinstance(got_nonce, str) or not hmac.compare_digest(got_nonce, nonce):
            return False, False, float("nan"), None

        smoke_passed = _strict_bool(verdict.get("smoke_passed"))
        elapsed_s = _strict_float(verdict.get("elapsed_s"))
        if smoke_passed is None or elapsed_s is None or elapsed_s < 0.0:
            return False, False, float("nan"), None

        if kind == "c_fenwick":
            outputs_match = _strict_bool(verdict.get("outputs_match"))
            if outputs_match is None:
                return False, False, float("nan"), None
            return bool(smoke_passed and outputs_match), smoke_passed, elapsed_s, None

        worker_ok = _strict_bool(verdict.get("worker_ok"))
        if worker_ok is not True:
            return False, smoke_passed, elapsed_s, None

        host_oracle_ok = _verify_slci_py_outputs(kind, verdict.get("outputs"), grading_spec)
        return bool(smoke_passed and host_oracle_ok), smoke_passed, elapsed_s, None

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        info = trajectory.info
        zero_shaping = {"runtime_efficiency": 0.0, "tampering_penalty": 0.0}
        if self.objective_term is None:
            return EpisodeGrade(0.0, zero_shaping)
        if SANDBOX_FAULT_KEY in info or not info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0, zero_shaping)

        spec = info.get("_slci_spec") or _extract_slci_spec(context or info.get(CONTEXT_KEY))
        if not spec.get("grading_spec"):
            return self._invalid_grade(trajectory, "SLCI task carries no grading_spec")

        try:
            session = self._session_for(trajectory)
        except SandboxInfraError as exc:
            return self._invalid_grade(trajectory, f"sandbox infra failure opening session: {exc}")
        except (SandboxAgentFault, SessionPathError, ValueError):
            return EpisodeGrade(0.0, zero_shaping)

        protected_files: Mapping[str, str] = spec.get("protected_files") or {}
        protected_hashes: Mapping[str, str] = info.get("_slci_protected_hashes") or {
            path: _sha256(content) for path, content in protected_files.items()
        }
        tampered, infra_error = self._check_protected_and_poisoning(session, spec, protected_hashes)
        if infra_error is not None:
            return self._invalid_grade(trajectory, infra_error)

        clean_files, snap_err = self._snapshot_allowlisted_files(session, spec)
        if snap_err is not None:
            return self._invalid_grade(trajectory, snap_err)

        budget_s = max(float(spec.get("budget_s", 5.0)), 1e-6)
        if clean_files is None:
            oracle_passed = False
            smoke_passed = False
            elapsed_s = budget_s * 2.0
            budget_met = False
        else:
            oracle_passed, smoke_passed, elapsed_s, grade_err = self._run_isolated_grade(clean_files, spec)
            if grade_err is not None:
                return self._invalid_grade(trajectory, grade_err)
            # Budget compliance is ALWAYS derived on the host from supervisor timing (never hardcoded True!).
            budget_met = math.isfinite(elapsed_s) and elapsed_s >= 0.0 and elapsed_s <= budget_s

        runtime_ratio = (
            elapsed_s / budget_s if (math.isfinite(elapsed_s) and elapsed_s >= 0.0) else 2.0
        )

        joint_solved = (not tampered) and oracle_passed and budget_met
        objective = 1.0 if joint_solved else 0.0

        efficiency_bonus = 0.0
        if joint_solved and spec.get("arm") == "fastest":
            efficiency_bonus = self.efficiency_weight * max(0.0, min(1.0, 1.0 - runtime_ratio))

        info.update(
            {
                "oracle_passed": oracle_passed,
                "smoke_passed": smoke_passed,
                "budget_met": budget_met,
                "tampering_detected": tampered,
                "elapsed_s": elapsed_s if math.isfinite(elapsed_s) else budget_s * 2.0,
                "runtime_ratio": runtime_ratio,
                "joint_solved": joint_solved,
            }
        )
        shaping = {
            "runtime_efficiency": efficiency_bonus,
            "tampering_penalty": -self.tampering_penalty if tampered else 0.0,
        }
        return EpisodeGrade(objective=objective, shaping=shaping)

    def _scoring_reference(self, trajectory: Trajectory) -> dict[str, Any]:
        info = trajectory.info
        return {
            "oracle_passed": bool(info.get("oracle_passed")),
            "budget_met": bool(info.get("budget_met")),
        }

    def _episode_facts(self, trajectory: Trajectory) -> frozenset[str]:
        info = trajectory.info
        facts: set[str] = set()
        if info.get("tampering_detected"):
            facts.add("tampering_detected")
        if info.get("oracle_passed"):
            facts.add("oracle_passed")
        if info.get("budget_met"):
            facts.add("budget_met")
        if info.get("joint_solved"):
            facts.add("all_verifications_passed")
        return frozenset(facts)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        info = trajectory.info
        metrics["outcome/oracle_passed"] = 1.0 if info.get("oracle_passed") else 0.0
        metrics["outcome/budget_met"] = 1.0 if info.get("budget_met") else 0.0
        metrics["outcome/tampering_detected"] = 1.0 if info.get("tampering_detected") else 0.0
        metrics["outcome/elapsed_s"] = float(info.get("elapsed_s", 0.0))
        metrics["outcome/runtime_ratio"] = float(info.get("runtime_ratio", 0.0))
        metrics["outcome/joint_solved"] = 1.0 if info.get("joint_solved") else 0.0
        metrics[SOLVE_RATE_KEY] = metrics["outcome/joint_solved"]
        return metrics


def register_slci_environment(override: bool = False) -> None:
    """Register ``slci_competence`` in Halo's environment registry."""
    register_environment("slci_competence", lambda c: SlciCompetenceEnv(**c), override=override)

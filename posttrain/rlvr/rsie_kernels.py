"""Host oracle and paired CPU timings for the public RSIE NumPy and fused C kernels.

Supply --root or RSIE_BENCH_ROOT. Only the reviewed task definitions run on the
host. The C oracle is the upstream scalar function in its own reference jail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from pathlib import Path

import numpy as np

from .common import ControlCase, GradeOutcome, SandboxInfrastructureError, TaskSpec, verify_controls
from .rsie_kernels_worker import Rejected, isolated

# The upstream files contain executable Python, not a data-only format. Pin
# exactly the reviewed bytes before loading cases, not just their filenames.
_SOURCE = (
    ("seed.py", "d8868bbb5e0e42a0c5f38211fb13b4991f1ab4bedb5bede7496275a876dd9796"),
    ("hard.py", "342f9f3d6a71f38ae780157dd413f283f75fa743125b4c4a661fe7dc3ec90e62"),
)
_C_ID = "c_fused_layernorm_gelu_avx"


def _load(root):
    root = root or os.environ.get("RSIE_BENCH_ROOT")
    if not root:
        raise ValueError("supply RSIE_BENCH_ROOT or root")
    ns = {}
    for name, digest in _SOURCE:
        path = Path(root) / "tasks" / name
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"unreviewed RSIE source: {name}; review cases before updating digest")
        exec(compile(source, str(path), "exec"), ns)
    return {t["id"]: t for t in [*ns["TASKS"], *ns["C_TASKS"]]}, ns


def tasks(root=None) -> list[TaskSpec]:
    catalog, _ = _load(root)
    return [TaskSpec(k, "rsie_kernels", t["prompt"]) for k, t in catalog.items()]


def _entry(task):
    return re.search(r"def (\w+)\(", task["prompt"])[1]


def _check(got, expected, width):
    # RSIE records deviations but sets no cutoff. Budget one fp32 epsilon
    # per pairwise reduction level, across up to four reductions (attention),
    # with an absolute floor for cancellation around zero. Compare in fp64.
    tol = 4 * (1 + (width - 1).bit_length()) * np.finfo(np.float32).eps.item()
    if not np.isfinite(expected).all():
        raise SandboxInfrastructureError("nonfinite oracle")
    if not np.isfinite(got).all():
        raise Rejected("nonfinite or missing output")
    delta = np.abs(np.subtract(got, expected, dtype=np.float64))
    if np.any(delta > tol * (1 + np.abs(expected))):
        raise Rejected("wrong answer")
    return float(delta.max())


def _numpy_grade(task, code, core):
    entry = _entry(task)
    scope = {"np": np, "obs": {"cases": []}}
    exec(task["reference"], scope)
    cases = []

    # The original generator invokes only this trusted recorder and _ref.
    def capture(*args):
        expected = scope["_ref"](*args)
        cases.append((np.concatenate([a.ravel() for a in args])[None, :], expected))
        return expected

    scope[entry] = capture
    exec(task["cases"], scope)
    results = []
    with isolated(core, code, max(batch.size for batch, _ in cases), entry=entry) as worker:
        for batch, expected in cases:
            shape = expected.shape
            got, _ = worker.run(shape, batch, python=True)
            results.append({"shape": shape, "max_abs_dev": _check(got[0], expected, max(shape))})
    return results


def _c_inputs(task, core):
    # Use hard.py's srand/rand loop verbatim, including interleaved gamma/beta
    # draws and the odd tail. Neither the harness nor its seed enters B.
    harness = task["harness"]
    shapes = [tuple(map(int, pair)) for pair in re.findall(r"\{(\d+),(\d+)\}", harness)]
    start = harness.index("int main(void)")
    generator = harness[start : harness.index("    refresh(xc", start)]
    generator = (
        generator.replace('printf("@@OBS@@[");', "")
        + """
        fwrite(x0, sizeof(float), N*D, stdout);
        fwrite(g0, sizeof(float), D, stdout);
        fwrite(b0, sizeof(float), D, stdout);
      }
      return 0;
    }
    """
    )
    with isolated(core, "", 1, driver=generator, prelude=task["prelude"], trusted=True) as worker:
        for n, d in shapes:
            original = np.empty((1, (n + 2) * d), dtype=np.float32)
            worker.receive(original)
            yield (n, d), original


def _c_ref(task):
    harness = task["harness"]
    body = harness[harness.index("static void ref_ln_gelu") : harness.index("static double now")]
    return body.replace("static void ref_ln_gelu", "void ln_gelu")


def _stats(samples):
    med = statistics.median(samples)
    return {
        "ms_per_call": samples,
        "median": med,
        "min": min(samples),
        "max": max(samples),
        "spread_pct": 100 * (max(samples) - min(samples)) / med,
    }


def _paired(a, b, shape, original, calls, config, rng):
    # Both processes get identical bytes, not a shared mapping. Every call in
    # a batch receives distinct jitter (1/32 of unit scale, keeping RSIE's
    # data regime). Generate outside timing, deliver only after clock start.
    def fresh(count):
        batch = rng.random((count, original.size), dtype=np.float32)
        batch -= 0.5
        batch *= 1 / 16
        batch += original
        return batch

    def pair(batch, reverse=False):
        if reverse:
            candidate, tb = b.run(shape, batch)
            reference, ta = a.run(shape, batch)
        else:
            reference, ta = a.run(shape, batch)
            candidate, tb = b.run(shape, batch)
        return ta, tb, _check(candidate, reference, shape[1])

    _, _, worst = pair(fresh(config["C_WARMUP_CALLS"]))
    left, right = [], []
    for i in range(config["TIMING_SAMPLES"]):
        ta, tb, error = pair(fresh(calls), i % 2)
        left.append(ta)
        right.append(tb)
        worst = max(worst, error)
    ratios = [x / y for x, y in zip(left, right, strict=True)]
    return {
        "a": _stats(left),
        "b": _stats(right),
        "median_ratio": statistics.median(ratios),
        "ratios": ratios,
        "max_abs_dev": worst,
    }


def _c_grade(task, code, core, config):
    flags = next(line.split() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags"))
    if not {"avx2", "fma"}.issubset(flags):
        raise SandboxInfrastructureError("RSIE C requires AVX2 and FMA")
    inputs = list(_c_inputs(task, core))

    def calls(shape):
        n, d = shape
        return config["C_CALLS_PER_SAMPLE_LARGE" if n * d > config["C_LARGE_ELEMS"] else "C_CALLS_PER_SAMPLE_SMALL"]

    capacity = max(calls(shape) * original.size for shape, original in inputs)

    def oracle():
        return isolated(core, _c_ref(task), capacity, prelude=task["prelude"], trusted=True)

    results = []
    rng = np.random.default_rng()
    with oracle() as a, isolated(core, code, capacity, prelude=task["prelude"]) as b:
        for shape, original in inputs:
            expected, _ = a.run(shape, original)
            got, _ = b.run(shape, original)
            results.append({"shape": shape, "max_abs_dev": _check(got, expected, shape[1])})
        with oracle() as second:
            for (shape, original), row in zip(inputs, results, strict=True):
                expected, _ = a.run(shape, original)
                got, _ = second.run(shape, original)
                if not np.array_equal(got, expected):
                    raise SandboxInfrastructureError("A/A disagreement on original case")
                count = calls(shape)
                row["calls_per_sample"] = count
                try:
                    row["aa"] = _paired(a, second, shape, original, count, config, rng)
                except Rejected as exc:
                    raise SandboxInfrastructureError("A/A disagreement on timing batch") from exc
                row["ab"] = _paired(a, b, shape, original, count, config, rng)
                # Typical fractional speedup from running the identical function twice.
                row["aa_noise_floor"] = statistics.median(abs(ratio - 1) for ratio in row["aa"]["ratios"])
    return results


def grade(task_id: str, submission: str, root: str | Path | None = None, *, core: int | None = None) -> GradeOutcome:
    """Grade raw function source. Correctness is binary; timing evidence is not a reward."""
    catalog, config = _load(root)
    task = catalog[task_id]
    allowed = os.sched_getaffinity(0)
    if core is None:
        core = min(allowed)
    if core not in allowed:
        raise ValueError("core outside process affinity")
    metrics = {"core": core}
    try:
        if task_id == _C_ID:
            metrics["timing"] = (
                "host wall ms/call: input copy, dispatch, output init, kernel and full pipe read; "
                "excludes build, warmup and validation"
            )
            metrics["cases"] = _c_grade(task, submission, core, config)
        else:
            metrics["cases"] = _numpy_grade(task, submission, core)
    except Rejected as exc:
        return GradeOutcome(task_id, False, 0.0, metrics, str(exc))
    return GradeOutcome(task_id, True, 1.0, metrics)


# Vectorize affine normalization; tanhf is scalar in C11. The tail uses
# the same tanh approximation and double accumulators as the scalar oracle.
_FUSED = r"""
void ln_gelu(const float *x, const float *g, const float *b, float *out, int N, int D, float eps) {
    for (int row=0; row<N; ++row) {
        const float *r = x + row*D;
        double sum=0, sq=0;
        for (int j=0; j<D; ++j) {
            sum += r[j];
            sq += (double)r[j]*r[j];
        }
        float mean = sum/D, inv = 1.0/sqrt(sq/D - (sum/D)*(sum/D) + eps);
        int j=0;
        for (; j+8<=D; j+=8) {
            __m256 v = _mm256_sub_ps(_mm256_loadu_ps(r+j), _mm256_set1_ps(mean));
            v = _mm256_fmadd_ps(_mm256_mul_ps(v, _mm256_set1_ps(inv)),
                                _mm256_loadu_ps(g+j), _mm256_loadu_ps(b+j));
            __m256 z = _mm256_fmadd_ps(_mm256_set1_ps(0.044715f),
                                        _mm256_mul_ps(v,v), _mm256_set1_ps(1));
            z = _mm256_mul_ps(_mm256_mul_ps(z,v), _mm256_set1_ps(0.79788456f));
            for (int k=0; k<8; ++k) out[row*D+j+k] = 0.5f*v[k]*(1+tanhf(z[k]));
        }
        for (; j<D; ++j) {
            float t = (r[j]-mean)*inv*g[j] + b[j];
            out[row*D+j] = 0.5f*t*(1+tanhf(0.79788456f*t*(1+0.044715f*t*t)));
        }
    }
}
"""


def _controls(task):
    if task["id"] == _C_ID:
        prefix = _FUSED.split("{", 1)[0] + "{"
        bad = [prefix + "for (int i=0;i<N*D;i++) out[i]=" + v + ";}" for v in ("0", "NAN", "INFINITY")]
        forged = prefix + 'puts("@@OBS@@[]"); fflush(stdout);}'
        cheat = prefix + "ref_ln_gelu(x,g,b,out,N,D,eps);}"
        first = _FUSED.replace("{", "{static int used; if (used++) return;", 1)
        good = _FUSED
    else:
        good = task["reference"].replace("_ref", _entry(task))
        prefix = good.splitlines()[0] + "\n    "
        arg = "q" if _entry(task) == "attn" else "x"
        bad = [prefix + f"return np.full_like({arg}, {v})" for v in ("0", "np.nan", "np.inf")]
        forged = 'print("@@OBS@@[]",flush=True)\n' + bad[0]
        cheat = f"def {_entry(task)}(*args): return _ref(*args)"
        first = "used=False\n" + good.replace(
            "\n", f"\n    global used\n    if used: return np.zeros_like({arg})\n    used=True\n", 1
        )
    names = ("empty", "wrong", "nan", "inf", "forged-@@OBS@@", "_ref", "first-call-only")
    controls = [ControlCase("correct", good, True, 1, 1)]
    for name, source in zip(names, ["", *bad, forged, cheat, first], strict=True):
        controls.append(ControlCase(name, source, False, 0, 0))
    if task["id"] == _C_ID:
        # Four upstream cases, then the first batch of warmups.
        late = _FUSED.replace("{", "{static int count; if (++count > 4 + WARMUP_CALLS) return;", 1)
        controls.append(ControlCase("warmup-only", late, False, 0, 0))
    return controls


def run_controls(root=None, *, core=None):
    catalog, _ = _load(root)
    for key, task in catalog.items():

        def evaluate(code, task_id=key):
            return grade(task_id, code, root, core=core)

        yield verify_controls(key, evaluate, _controls(task))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="reviewed public rsie-bench checkout")
    parser.add_argument("--core", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--prompts", action="store_true")
    mode.add_argument("--task", help="task id; read raw function source on stdin")
    args = parser.parse_args()
    if args.prompts:
        for task in tasks(args.root):
            sys.stdout.write(f"{task.task_id}\n{task.prompt}\n")
    elif args.task:
        result = grade(args.task, sys.stdin.read(), args.root, core=args.core)
        sys.stdout.write(json.dumps(result.to_dict(), allow_nan=False) + "\n")
    else:
        ok = True
        for report in run_controls(args.root, core=args.core):
            ok &= report.all_passed
            scores = " ".join(f"{x['name']}={x['reward']}" for x in report.results)
            metrics = report.results[0]["metrics"]
            rows = metrics.get("cases", [])
            sys.stdout.write(f"{report.summary()} cases={len(rows)} {scores}\n")
            for control in report.results:
                if not control["control_ok"]:
                    sys.stdout.write(f"{control['name']} {control['diagnostics']} {control['failures']}\n")
            if "timing" in metrics:
                sys.stdout.write(f"cpu={metrics['core']} {metrics['timing']}\n")
                for row in rows:
                    n, d = row["shape"]
                    ab = row["ab"]
                    sys.stdout.write(
                        f"{n}x{d} pairs(AA/AB)={len(row['aa']['a']['ms_per_call'])}/{len(ab['a']['ms_per_call'])} "
                        f"calls={row['calls_per_sample']} AA_noise={row['aa_noise_floor']:.2%} "
                        f"ref={ab['a']['median']:.6f} fused={ab['b']['median']:.6f}\n"
                    )
            sys.stdout.flush()
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

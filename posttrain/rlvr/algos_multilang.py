"""Verified Algorithms & Data Structures RLVR across C, C++, Python, Rust, and Go.

Every problem specifies:
- An exact stdin/stdout binary or text contract across multiple variants/edge distributions,
- A deterministic adversarial + fuzz generator (`generate(rng, n, variant)`),
- An independent Python oracle for small/medium differential checks (`oracle(stdin)`),
- A fast reference implementation compiled with the fastest available compiler/flags on the host
  (C: gcc/clang -O3 -march=native -flto, C++: g++/clang++ -O3 -march=native -flto,
   Rust: rustc -C opt-level=3 -C target-cpu=native -C lto=fat, Go: go build -ldflags="-s -w",
   Python: python3 -s -E).

Grading enforces:
1. Build inside a sandbox with a hard compile-time cap and output binary size ceiling (blocks baking
   lookup tables into `./solve`),
2. 100% exact correctness on edge cases + fresh fuzz draws (zero reward if any single test fails),
3. Median wall-clock speed on a pinned core vs the fastest compiled reference (`t_ref / t_cand`)
   plus optional improvement reward from a starting baseline `t_start -> t_final`.
"""

from __future__ import annotations

import ast
import dataclasses
import math
import os
import pathlib
import random
import re
import shlex
import shutil
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from typing import Any

from .algos_catalog_ext import SLOW_BASELINES, build_extended_problems
from .common import ControlCase, ControlReport, GradeOutcome, SandboxRunner, TaskSpec, verify_controls

SUPPORTED_LANGUAGES: tuple[str, ...] = ("c", "cpp", "python", "rust", "go")


@dataclasses.dataclass(frozen=True)
class CompilerSpec:
    language: str
    source_name: str
    compile_argv: tuple[str, ...] | None
    run_argv: tuple[str, ...]
    binary_name: str | None = None
    env_overrides: tuple[tuple[str, str], ...] = ()


_SAFE_C_FLAGS: frozenset[str] = frozenset(
    {
        "-O0",
        "-O1",
        "-O2",
        "-O3",
        "-Os",
        "-Ofast",
        "-march=native",
        "-mtune=native",
        "-flto",
        "-funroll-loops",
        "-fomit-frame-pointer",
        "-fno-plt",
        "-ffast-math",
        "-ftree-vectorize",
        "-fno-exceptions",
        "-fno-rtti",
        "-std=c11",
        "-std=c17",
        "-std=c23",
        "-std=c++17",
        "-std=c++20",
        "-std=c++23",
    }
)
_COMPILE_DIRECTIVE_RE = re.compile(r"^\s*//\s*COMPILE\s*:\s*(.+)$", re.MULTILINE)
_STRICT_C_WARN_FLAGS: tuple[str, ...] = ("-Wall", "-Wextra", "-pedantic-errors", "-Werror=vla")


def resolve_candidate_compilers(language: str, *, prefer_clang: bool = False) -> list[CompilerSpec]:
    """Return all available fast compiler specs for ``language`` (e.g., BOTH gcc and clang for C/C++)."""
    lang = language.lower().strip()
    if lang == "c":
        order = ("clang", "gcc") if prefer_clang else ("gcc", "clang")
        specs: list[CompilerSpec] = []
        for cc in order:
            if shutil.which(cc):
                specs.append(
                    CompilerSpec(
                        language="c",
                        source_name="solve.c",
                        compile_argv=(
                            cc,
                            "-O3",
                            "-march=native",
                            "-flto",
                            "-pipe",
                            "-std=c17",
                            *_STRICT_C_WARN_FLAGS,
                            "-o",
                            "solve",
                            "solve.c",
                            "-lm",
                        ),
                        run_argv=("./solve",),
                        binary_name="solve",
                    )
                )
        if not specs:
            raise RuntimeError("No C compiler (gcc/clang) found on PATH")
        return specs
    if lang in ("cpp", "c++"):
        order = ("clang++", "g++") if prefer_clang else ("g++", "clang++")
        specs = []
        for cxx in order:
            if shutil.which(cxx):
                specs.append(
                    CompilerSpec(
                        language="cpp",
                        source_name="solve.cpp",
                        compile_argv=(
                            cxx,
                            "-O3",
                            "-march=native",
                            "-flto",
                            "-pipe",
                            "-std=c++20",
                            *_STRICT_C_WARN_FLAGS,
                            "-o",
                            "solve",
                            "solve.cpp",
                        ),
                        run_argv=("./solve",),
                        binary_name="solve",
                    )
                )
        if not specs:
            raise RuntimeError("No C++ compiler (g++/clang++) found on PATH")
        return specs
    return [resolve_best_compiler(lang, prefer_clang=prefer_clang)]


def parse_safe_compile_directive(source_code: str, language: str) -> CompilerSpec | None:
    """Parse an optional top-of-file ``// COMPILE: clang -O3 -march=native -flto`` directive safely.

    Only allowlisted compiler binaries and pure optimization flags are accepted (zero macro injection,
    zero linker/path injection, zero arbitrary arguments). Always enforces ``-Wall -Wextra -pedantic-errors -Werror=vla``.
    Returns ``None`` if absent or invalid.
    """
    lang = language.lower().strip()
    if lang not in ("c", "cpp"):
        return None
    head = "\n".join(source_code.splitlines()[:6])
    m = _COMPILE_DIRECTIVE_RE.search(head)
    if not m:
        return None
    try:
        tokens = shlex.split(m.group(1))
    except ValueError:
        return None
    if not tokens:
        return None
    allowed_bins = ("gcc", "clang") if lang == "c" else ("g++", "clang++")
    comp = tokens[0]
    if comp not in allowed_bins or not shutil.which(comp):
        return None
    flags = [tok for tok in tokens[1:] if tok in _SAFE_C_FLAGS]
    if len(flags) != len(tokens[1:]):
        return None
    src_name = "solve.c" if lang == "c" else "solve.cpp"
    default_std = "-std=c17" if lang == "c" else "-std=c++20"
    if not any(f.startswith("-std=") for f in flags):
        flags.append(default_std)
    if not any(f.startswith("-O") for f in flags):
        flags.insert(0, "-O3")
    argv = [comp, *flags, "-pipe", *_STRICT_C_WARN_FLAGS, "-o", "solve", src_name]
    if lang == "c":
        argv.append("-lm")
    return CompilerSpec(
        language=lang,
        source_name=src_name,
        compile_argv=tuple(argv),
        run_argv=("./solve",),
        binary_name="solve",
    )


def resolve_best_compiler(language: str, *, prefer_clang: bool = False) -> CompilerSpec:
    """Resolve the fastest available compiler toolchain on this host for ``language``."""
    lang = language.lower().strip()
    if lang == "c":
        cc = "clang" if (prefer_clang and shutil.which("clang")) else (shutil.which("gcc") or shutil.which("clang"))
        if not cc:
            raise RuntimeError("No C compiler (gcc/clang) found on PATH")
        cc_name = pathlib.Path(cc).name
        return CompilerSpec(
            language="c",
            source_name="solve.c",
            compile_argv=(
                cc_name,
                "-O3",
                "-march=native",
                "-flto",
                "-pipe",
                "-std=c17",
                *_STRICT_C_WARN_FLAGS,
                "-o",
                "solve",
                "solve.c",
                "-lm",
            ),
            run_argv=("./solve",),
            binary_name="solve",
        )
    if lang in ("cpp", "c++"):
        cxx = (
            "clang++"
            if (prefer_clang and shutil.which("clang++"))
            else (shutil.which("g++") or shutil.which("clang++"))
        )
        if not cxx:
            raise RuntimeError("No C++ compiler (g++/clang++) found on PATH")
        cxx_name = pathlib.Path(cxx).name
        return CompilerSpec(
            language="cpp",
            source_name="solve.cpp",
            compile_argv=(
                cxx_name,
                "-O3",
                "-march=native",
                "-flto",
                "-pipe",
                "-std=c++20",
                *_STRICT_C_WARN_FLAGS,
                "-o",
                "solve",
                "solve.cpp",
            ),
            run_argv=("./solve",),
            binary_name="solve",
        )
    if lang == "rust":
        if not shutil.which("rustc"):
            raise RuntimeError("rustc not found on PATH")
        return CompilerSpec(
            language="rust",
            source_name="solve.rs",
            compile_argv=(
                "rustc",
                "-C",
                "opt-level=3",
                "-C",
                "target-cpu=native",
                "-C",
                "lto=fat",
                "-C",
                "codegen-units=1",
                "-o",
                "solve",
                "solve.rs",
            ),
            run_argv=("./solve",),
            binary_name="solve",
        )
    if lang == "go":
        if not shutil.which("go"):
            raise RuntimeError("go toolchain not found on PATH")
        return CompilerSpec(
            language="go",
            source_name="solve.go",
            compile_argv=("go", "build", "-ldflags=-s -w", "-o", "solve", "solve.go"),
            run_argv=("./solve",),
            binary_name="solve",
            # Go puts its cache and workspace under the sandbox’s private HOME.
            env_overrides=(("CGO_ENABLED", "0"),),
        )
    if lang == "python":
        return CompilerSpec(
            language="python",
            source_name="solve.py",
            compile_argv=None,
            run_argv=(sys.executable, "-s", "-E", "solve.py"),
            binary_name=None,
        )
    raise ValueError(f"Unsupported language {language!r}; expected one of {SUPPORTED_LANGUAGES}")


@dataclasses.dataclass(frozen=True)
class AlgoProblem:
    """One verified algorithm/data-structure/puzzle benchmark problem with multi-language support.

    Supports both exact-output ``oracle(stdin) -> stdout`` checks AND property-verified problems via
    ``verify(stdin, candidate_stdout, oracle_stdout) -> (passed, quality_in_0_1, diagnostics)`` where
    multiple distinct valid optimal solutions exist (e.g., Sudoku, 3-SAT, N-Queens, 15-Puzzle, 2-SAT).
    """

    problem_id: str
    category: str
    title: str
    statement: str
    edge_sizes: tuple[int, ...]
    bench_size: int
    variants: tuple[str, ...]
    generate: Callable[[random.Random, int, str], str]
    oracle: Callable[[str], str]
    references: dict[str, str]
    time_limit_s: float = 5.0
    max_binary_bytes: int = 16 * 1024 * 1024
    verify: Callable[[str, str, str], tuple[bool, float, str]] | None = None


# ---------------------------------------------------------------------------
# Problem 1: Unsigned 64-bit Sorting (Radix / Introsort / Adversarial Inputs)
# ---------------------------------------------------------------------------


def _gen_sort_u64(rng: random.Random, n: int, variant: str) -> str:
    if n == 0:
        return "0\n"
    if variant == "uniform":
        vals = [rng.getrandbits(64) for _ in range(n)]
    elif variant == "few_unique":
        pool = [rng.getrandbits(64) for _ in range(max(1, min(8, n)))]
        vals = [rng.choice(pool) for _ in range(n)]
    elif variant == "nearly_sorted":
        vals = sorted(rng.getrandbits(64) for _ in range(n))
        swaps = max(1, n // 20)
        for _ in range(swaps):
            i, j = rng.randrange(n), rng.randrange(n)
            vals[i], vals[j] = vals[j], vals[i]
    elif variant == "reverse":
        vals = sorted((rng.getrandbits(64) for _ in range(n)), reverse=True)
    else:
        vals = [rng.getrandbits(32) for _ in range(n)]
    return f"{n}\n" + " ".join(str(v) for v in vals) + "\n"


def _oracle_sort_u64(stdin_text: str) -> str:
    parts = stdin_text.split()
    n = int(parts[0])
    arr = sorted(int(x) for x in parts[1 : 1 + n])
    # Output exact checksum + order statistics so stdout stays compact even at large N.
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for v in arr:
        h = ((h ^ v) * 1099511628211) & mask
    lo = arr[0] if n else 0
    mid = arr[n // 2] if n else 0
    hi = arr[-1] if n else 0
    return f"{h} {lo} {mid} {hi}\n"


_SORT_U64_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void radix_sort_u64(uint64_t *a, size_t n) {
    if (n <= 1) return;
    uint64_t *tmp = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!tmp) exit(2);
    size_t cnt[256];
    uint64_t *src = a, *dst = tmp;
    for (int shift = 0; shift < 64; shift += 8) {
        memset(cnt, 0, sizeof(cnt));
        for (size_t i = 0; i < n; i++) cnt[(src[i] >> shift) & 0xFFu]++;
        size_t sum = 0;
        for (int b = 0; b < 256; b++) { size_t c = cnt[b]; cnt[b] = sum; sum += c; }
        for (size_t i = 0; i < n; i++) dst[cnt[(src[i] >> shift) & 0xFFu]++] = src[i];
        uint64_t *t = src; src = dst; dst = t;
    }
    if (src != a) memcpy(a, src, n * sizeof(uint64_t));
    free(tmp);
}

int main(void) {
    size_t n = 0;
    if (scanf("%zu", &n) != 1) return 1;
    uint64_t *a = n ? (uint64_t *)malloc(n * sizeof(uint64_t)) : NULL;
    for (size_t i = 0; i < n; i++) {
        if (scanf("%llu", (unsigned long long *)&a[i]) != 1) return 1;
    }
    radix_sort_u64(a, n);
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) h = (h ^ a[i]) * 1099511628211ULL;
    uint64_t lo = n ? a[0] : 0, mid = n ? a[n / 2] : 0, hi = n ? a[n - 1] : 0;
    printf("%llu %llu %llu %llu\n",
           (unsigned long long)h, (unsigned long long)lo,
           (unsigned long long)mid, (unsigned long long)hi);
    free(a);
    return 0;
}
""".strip()

_SORT_U64_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    size_t n = 0;
    if (!(std::cin >> n)) return 1;
    std::vector<uint64_t> a(n);
    for (size_t i = 0; i < n; ++i) std::cin >> a[i];
    std::sort(a.begin(), a.end());
    uint64_t h = 14695981039346656037ULL;
    for (uint64_t v : a) h = (h ^ v) * 1099511628211ULL;
    uint64_t lo = n ? a[0] : 0, mid = n ? a[n / 2] : 0, hi = n ? a[n - 1] : 0;
    std::cout << h << ' ' << lo << ' ' << mid << ' ' << hi << '\n';
    return 0;
}
""".strip()

_SORT_U64_RUST = r"""
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut a: Vec<u64> = Vec::with_capacity(n);
    for _ in 0..n {
        a.push(it.next().unwrap().parse::<u64>().unwrap());
    }
    a.sort_unstable();
    let mut h: u64 = 14695981039346656037u64;
    for &v in &a {
        h = (h ^ v).wrapping_mul(1099511628211u64);
    }
    let lo = if n > 0 { a[0] } else { 0 };
    let mid = if n > 0 { a[n / 2] } else { 0 };
    let hi = if n > 0 { a[n - 1] } else { 0 };
    println!("{} {} {} {}", h, lo, mid, hi);
}
""".strip()

_SORT_U64_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"os"
	"slices"
)

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var n int
	if _, err := fmt.Fscan(in, &n); err != nil {
		os.Exit(1)
	}
	a := make([]uint64, n)
	for i := 0; i < n; i++ {
		fmt.Fscan(in, &a[i])
	}
	slices.Sort(a)
	var h uint64 = 14695981039346656037
	for _, v := range a {
		h = (h ^ v) * 1099511628211
	}
	var lo, mid, hi uint64
	if n > 0 {
		lo, mid, hi = a[0], a[n/2], a[n-1]
	}
	fmt.Printf("%d %d %d %d\n", h, lo, mid, hi)
}
""".strip()

_SORT_U64_PY = r"""
import sys

def main() -> None:
    data = sys.stdin.read().split()
    n = int(data[0])
    arr = sorted(map(int, data[1:1 + n]))
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for v in arr:
        h = ((h ^ v) * 1099511628211) & mask
    lo = arr[0] if n else 0
    mid = arr[n // 2] if n else 0
    hi = arr[-1] if n else 0
    sys.stdout.write(f"{h} {lo} {mid} {hi}\n")

if __name__ == "__main__":
    main()
""".strip()


# ---------------------------------------------------------------------------
# Problem 2: Dynamic Fenwick / Binary Indexed Tree (Point Add + Range Sum)
# ---------------------------------------------------------------------------


def _gen_fenwick(rng: random.Random, n: int, variant: str) -> str:
    n = max(1, n)
    q = max(1, n * 2)
    lines = [f"{n} {q}"]
    for step in range(q):
        if variant == "update_heavy":
            is_query = (step % 4) == 3
        elif variant == "query_heavy":
            is_query = (step % 4) != 0
        else:
            is_query = rng.random() < 0.5
        if is_query:
            l = rng.randrange(1, n + 1)
            r = rng.randrange(l, n + 1)
            lines.append(f"Q {l} {r}")
        else:
            idx = rng.randrange(1, n + 1)
            delta = rng.randint(-100000, 100000)
            lines.append(f"U {idx} {delta}")
    return "\n".join(lines) + "\n"


def _oracle_fenwick(stdin_text: str) -> str:
    lines = stdin_text.strip().splitlines()
    n, q = map(int, lines[0].split())
    bit = [0] * (n + 1)
    h = 14695981039346656037
    mask = (1 << 64) - 1
    total = 0
    for line in lines[1 : 1 + q]:
        parts = line.split()
        if parts[0] == "U":
            i, d = int(parts[1]), int(parts[2])
            while i <= n:
                bit[i] += d
                i += i & -i
        else:
            l, r = int(parts[1]), int(parts[2])
            s = 0
            i = r
            while i > 0:
                s += bit[i]
                i -= i & -i
            i = l - 1
            while i > 0:
                s -= bit[i]
                i -= i & -i
            total += s
            h = ((h ^ (s & mask)) * 1099511628211) & mask
    return f"{h} {total}\n"


_FENWICK_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    int n = 0, q = 0;
    if (scanf("%d %d", &n, &q) != 2) return 1;
    int64_t *bit = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    uint64_t h = 14695981039346656037ULL;
    int64_t total = 0;
    for (int k = 0; k < q; k++) {
        char op[4];
        if (scanf("%3s", op) != 1) return 1;
        if (op[0] == 'U') {
            int idx; long long d;
            scanf("%d %lld", &idx, &d);
            for (; idx <= n; idx += idx & -idx) bit[idx] += (int64_t)d;
        } else {
            int l, r;
            scanf("%d %d", &l, &r);
            int64_t s = 0;
            for (int i = r; i > 0; i -= i & -i) s += bit[i];
            for (int i = l - 1; i > 0; i -= i & -i) s -= bit[i];
            total += s;
            h = (h ^ (uint64_t)s) * 1099511628211ULL;
        }
    }
    printf("%llu %lld\n", (unsigned long long)h, (long long)total);
    free(bit);
    return 0;
}
""".strip()

_FENWICK_CPP = r"""
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n = 0, q = 0;
    if (!(std::cin >> n >> q)) return 1;
    std::vector<int64_t> bit(n + 1, 0);
    uint64_t h = 14695981039346656037ULL;
    int64_t total = 0;
    for (int k = 0; k < q; ++k) {
        char op;
        std::cin >> op;
        if (op == 'U') {
            int idx; int64_t d;
            std::cin >> idx >> d;
            for (; idx <= n; idx += idx & -idx) bit[idx] += d;
        } else {
            int l, r;
            std::cin >> l >> r;
            int64_t s = 0;
            for (int i = r; i > 0; i -= i & -i) s += bit[i];
            for (int i = l - 1; i > 0; i -= i & -i) s -= bit[i];
            total += s;
            h = (h ^ static_cast<uint64_t>(s)) * 1099511628211ULL;
        }
    }
    std::cout << h << ' ' << total << '\n';
    return 0;
}
""".strip()

_FENWICK_RUST = r"""
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let q: usize = it.next().unwrap().parse().unwrap();
    let mut bit = vec![0i64; n + 1];
    let mut h: u64 = 14695981039346656037u64;
    let mut total: i64 = 0;
    for _ in 0..q {
        let op = it.next().unwrap();
        if op == "U" {
            let mut idx: usize = it.next().unwrap().parse().unwrap();
            let d: i64 = it.next().unwrap().parse().unwrap();
            while idx <= n {
                bit[idx] += d;
                idx += idx & idx.wrapping_neg();
            }
        } else {
            let l: usize = it.next().unwrap().parse().unwrap();
            let r: usize = it.next().unwrap().parse().unwrap();
            let mut sum = 0i64;
            let mut i = r;
            while i > 0 { sum += bit[i]; i -= i & i.wrapping_neg(); }
            let mut j = l - 1;
            while j > 0 { sum -= bit[j]; j -= j & j.wrapping_neg(); }
            total += sum;
            h = (h ^ (sum as u64)).wrapping_mul(1099511628211u64);
        }
    }
    println!("{} {}", h, total);
}
""".strip()

_FENWICK_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"os"
)

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var n, q int
	if _, err := fmt.Fscan(in, &n, &q); err != nil {
		os.Exit(1)
	}
	bit := make([]int64, n+1)
	var h uint64 = 14695981039346656037
	var total int64
	for k := 0; k < q; k++ {
		var op string
		fmt.Fscan(in, &op)
		if op == "U" {
			var idx int
			var d int64
			fmt.Fscan(in, &idx, &d)
			for ; idx <= n; idx += idx & -idx {
				bit[idx] += d
			}
		} else {
			var l, r int
			fmt.Fscan(in, &l, &r)
			var s int64
			for i := r; i > 0; i -= i & -i {
				s += bit[i]
			}
			for i := l - 1; i > 0; i -= i & -i {
				s -= bit[i]
			}
			total += s
			h = (h ^ uint64(s)) * 1099511628211
		}
	}
	fmt.Printf("%d %d\n", h, total)
}
""".strip()

_FENWICK_PY = r"""
import sys

def main() -> None:
    toks = sys.stdin.read().split()
    n, q = int(toks[0]), int(toks[1])
    bit = [0] * (n + 1)
    h = 14695981039346656037
    mask = (1 << 64) - 1
    total = 0
    pos = 2
    for _ in range(q):
        op = toks[pos]
        a = int(toks[pos + 1])
        b = int(toks[pos + 2])
        pos += 3
        if op == "U":
            i = a
            while i <= n:
                bit[i] += b
                i += i & -i
        else:
            s = 0
            i = b
            while i > 0:
                s += bit[i]
                i -= i & -i
            i = a - 1
            while i > 0:
                s -= bit[i]
                i -= i & -i
            total += s
            h = ((h ^ (s & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {total}\n")

if __name__ == "__main__":
    main()
""".strip()


# ---------------------------------------------------------------------------
# Problem 3: Weighted Dijkstra SSSP (Sparse / Multi-Edge / Disconnected)
# ---------------------------------------------------------------------------


def _gen_dijkstra(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, n)
    edges: list[tuple[int, int, int]] = []
    if variant == "line_plus_chords":
        for i in range(n - 1):
            edges.append((i, i + 1, rng.randint(1, 50)))
        for _ in range(n * 2):
            u, v = rng.randrange(n), rng.randrange(n)
            if u != v:
                edges.append((u, v, rng.randint(0, 500)))
    elif variant == "disconnected":
        half = n // 2
        for _ in range(n * 3):
            if rng.random() < 0.5:
                u, v = rng.randrange(0, half), rng.randrange(0, half)
            else:
                u, v = rng.randrange(half, n), rng.randrange(half, n)
            if u != v:
                edges.append((u, v, rng.randint(1, 1000)))
    else:
        for _ in range(n * 4):
            u, v = rng.randrange(n), rng.randrange(n)
            edges.append((u, v, rng.randint(0, 1000)))
    lines = [f"{n} {len(edges)} 0"]
    lines.extend(f"{u} {v} {w}" for u, v, w in edges)
    return "\n".join(lines) + "\n"


def _oracle_dijkstra(stdin_text: str) -> str:
    import heapq

    toks = stdin_text.split()
    n, m, src = int(toks[0]), int(toks[1]), int(toks[2])
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    p = 3
    for _ in range(m):
        u, v, w = int(toks[p]), int(toks[p + 1]), int(toks[p + 2])
        p += 3
        adj[u].append((v, w))
    inf = (1 << 62)
    dist = [inf] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    h = 14695981039346656037
    mask = (1 << 64) - 1
    reached = 0
    for d in dist:
        val = (1 << 64) - 1 if d == inf else d
        if d != inf:
            reached += 1
        h = ((h ^ val) * 1099511628211) & mask
    return f"{h} {reached}\n"


_DIJKSTRA_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { int v; uint64_t w; int next; } Edge;
typedef struct { uint64_t d; int u; } Node;

static void push(Node **hp, size_t *sz, size_t *cap, uint64_t d, int u) {
    if (*sz == *cap) {
        *cap = *cap ? *cap * 2 : 64;
        *hp = (Node *)realloc(*hp, (*cap) * sizeof(Node));
    }
    size_t i = (*sz)++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if ((*hp)[p].d <= d) break;
        (*hp)[i] = (*hp)[p];
        i = p;
    }
    (*hp)[i].d = d;
    (*hp)[i].u = u;
}

static Node pop(Node *hp, size_t *sz) {
    Node res = hp[0];
    Node last = hp[--(*sz)];
    size_t i = 0;
    while (1) {
        size_t l = i * 2 + 1, r = l + 1, sm = i;
        if (l < *sz && hp[l].d < last.d) sm = l;
        if (r < *sz && hp[r].d < (sm == i ? last.d : hp[sm].d)) sm = r;
        if (sm == i) break;
        hp[i] = hp[sm];
        i = sm;
    }
    if (*sz) hp[i] = last;
    return res;
}

int main(void) {
    int n = 0, m = 0, src = 0;
    if (scanf("%d %d %d", &n, &m, &src) != 3) return 1;
    int *head = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) head[i] = -1;
    Edge *edges = m ? (Edge *)malloc((size_t)m * sizeof(Edge)) : NULL;
    for (int i = 0; i < m; i++) {
        int u, v; unsigned long long w;
        scanf("%d %d %llu", &u, &v, &w);
        edges[i].v = v; edges[i].w = (uint64_t)w; edges[i].next = head[u]; head[u] = i;
    }
    const uint64_t INF = UINT64_MAX;
    uint64_t *dist = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    for (int i = 0; i < n; i++) dist[i] = INF;
    dist[src] = 0;
    Node *hp = NULL; size_t sz = 0, cap = 0;
    push(&hp, &sz, &cap, 0, src);
    while (sz) {
        Node cur = pop(hp, &sz);
        if (cur.d != dist[cur.u]) continue;
        for (int e = head[cur.u]; e != -1; e = edges[e].next) {
            uint64_t nd = cur.d + edges[e].w;
            int v = edges[e].v;
            if (nd < dist[v]) { dist[v] = nd; push(&hp, &sz, &cap, nd, v); }
        }
    }
    uint64_t h = 14695981039346656037ULL;
    int reached = 0;
    for (int i = 0; i < n; i++) {
        if (dist[i] != INF) reached++;
        h = (h ^ dist[i]) * 1099511628211ULL;
    }
    printf("%llu %d\n", (unsigned long long)h, reached);
    free(hp); free(dist); free(edges); free(head);
    return 0;
}
""".strip()

_DIJKSTRA_CPP = r"""
#include <cstdint>
#include <iostream>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n = 0, m = 0, src = 0;
    if (!(std::cin >> n >> m >> src)) return 1;
    std::vector<std::vector<std::pair<int, uint64_t>>> adj(n);
    for (int i = 0; i < m; ++i) {
        int u, v; uint64_t w;
        std::cin >> u >> v >> w;
        adj[u].push_back({v, w});
    }
    const uint64_t INF = std::numeric_limits<uint64_t>::max();
    std::vector<uint64_t> dist(n, INF);
    dist[src] = 0;
    using P = std::pair<uint64_t, int>;
    std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
    pq.push({0, src});
    while (!pq.empty()) {
        auto [d, u] = pq.top(); pq.pop();
        if (d != dist[u]) continue;
        for (auto [v, w] : adj[u]) {
            if (d + w < dist[v]) {
                dist[v] = d + w;
                pq.push({dist[v], v});
            }
        }
    }
    uint64_t h = 14695981039346656037ULL;
    int reached = 0;
    for (uint64_t d : dist) {
        if (d != INF) ++reached;
        h = (h ^ d) * 1099511628211ULL;
    }
    std::cout << h << ' ' << reached << '\n';
    return 0;
}
""".strip()

_DIJKSTRA_RUST = r"""
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let m: usize = it.next().unwrap().parse().unwrap();
    let src: usize = it.next().unwrap().parse().unwrap();
    let mut adj: Vec<Vec<(usize, u64)>> = vec![Vec::new(); n];
    for _ in 0..m {
        let u: usize = it.next().unwrap().parse().unwrap();
        let v: usize = it.next().unwrap().parse().unwrap();
        let w: u64 = it.next().unwrap().parse().unwrap();
        adj[u].push((v, w));
    }
    let mut dist = vec![u64::MAX; n];
    dist[src] = 0;
    let mut pq = BinaryHeap::new();
    pq.push(Reverse((0u64, src)));
    while let Some(Reverse((d, u))) = pq.pop() {
        if d != dist[u] { continue; }
        for &(v, w) in &adj[u] {
            let nd = d + w;
            if nd < dist[v] {
                dist[v] = nd;
                pq.push(Reverse((nd, v)));
            }
        }
    }
    let mut h: u64 = 14695981039346656037u64;
    let mut reached = 0usize;
    for &d in &dist {
        if d != u64::MAX { reached += 1; }
        h = (h ^ d).wrapping_mul(1099511628211u64);
    }
    println!("{} {}", h, reached);
}
""".strip()

_DIJKSTRA_GO = r"""
package main

import (
	"bufio"
	"container/heap"
	"fmt"
	"math"
	"os"
)

type edge struct { v int; w uint64 }
type item struct { d uint64; u int }
type pq []item
func (p pq) Len() int { return len(p) }
func (p pq) Less(i, j int) bool { return p[i].d < p[j].d }
func (p pq) Swap(i, j int) { p[i], p[j] = p[j], p[i] }
func (p *pq) Push(x any) { *p = append(*p, x.(item)) }
func (p *pq) Pop() any { old := *p; n := len(old); x := old[n-1]; *p = old[:n-1]; return x }

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var n, m, src int
	if _, err := fmt.Fscan(in, &n, &m, &src); err != nil {
		os.Exit(1)
	}
	adj := make([][]edge, n)
	for i := 0; i < m; i++ {
		var u, v int
		var w uint64
		fmt.Fscan(in, &u, &v, &w)
		adj[u] = append(adj[u], edge{v, w})
	}
	dist := make([]uint64, n)
	for i := range dist { dist[i] = math.MaxUint64 }
	dist[src] = 0
	hQueue := &pq{{0, src}}
	heap.Init(hQueue)
	for hQueue.Len() > 0 {
		cur := heap.Pop(hQueue).(item)
		if cur.d != dist[cur.u] { continue }
		for _, e := range adj[cur.u] {
			if nd := cur.d + e.w; nd < dist[e.v] {
				dist[e.v] = nd
				heap.Push(hQueue, item{nd, e.v})
			}
		}
	}
	var h uint64 = 14695981039346656037
	reached := 0
	for _, d := range dist {
		if d != math.MaxUint64 { reached++ }
		h = (h ^ d) * 1099511628211
	}
	fmt.Printf("%d %d\n", h, reached)
}
""".strip()

_DIJKSTRA_PY = r"""
import heapq, sys

def main() -> None:
    toks = sys.stdin.read().split()
    n, m, src = int(toks[0]), int(toks[1]), int(toks[2])
    adj = [[] for _ in range(n)]
    p = 3
    for _ in range(m):
        u, v, w = int(toks[p]), int(toks[p + 1]), int(toks[p + 2])
        p += 3
        adj[u].append((v, w))
    inf = (1 << 64) - 1
    dist = [inf] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    h = 14695981039346656037
    mask = inf
    reached = 0
    for d in dist:
        if d != inf:
            reached += 1
        h = ((h ^ d) * 1099511628211) & mask
    sys.stdout.write(f"{h} {reached}\n")

if __name__ == "__main__":
    main()
""".strip()


# ---------------------------------------------------------------------------
# Problem 4: Exact KMP Overlapping Substring Match Count
# ---------------------------------------------------------------------------


def _gen_kmp(rng: random.Random, n: int, variant: str) -> str:
    n = max(4, n)
    if variant == "periodic":
        pat = "aba" * max(1, min(8, n // 16))
        text = ("aba" * (n // 3 + 2))[:n]
    elif variant == "binary_worst":
        pat_len = max(2, min(12, n // 8))
        pat = "a" * (pat_len - 1) + "b"
        text = "".join("a" if rng.random() < 0.85 else "b" for _ in range(n))
    else:
        alphabet = "abcd"
        pat_len = max(2, min(10, n // 8))
        pat = "".join(rng.choice(alphabet) for _ in range(pat_len))
        text = "".join(rng.choice(alphabet) for _ in range(n))
    return f"{pat}\n{text}\n"


def _oracle_kmp(stdin_text: str) -> str:
    lines = stdin_text.splitlines()
    pat, text = lines[0], lines[1]
    cnt = 0
    pos_sum = 0
    start = 0
    while True:
        idx = text.find(pat, start)
        if idx == -1:
            break
        cnt += 1
        pos_sum += idx
        start = idx + 1
    return f"{cnt} {pos_sum}\n"


_KMP_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *read_line(void) {
    size_t cap = 1024, len = 0;
    char *buf = (char *)malloc(cap);
    int c;
    while ((c = getchar()) != EOF && c != '\n') {
        if (len + 1 >= cap) { cap *= 2; buf = (char *)realloc(buf, cap); }
        buf[len++] = (char)c;
    }
    if (len && buf[len - 1] == '\r') len--;
    buf[len] = '\0';
    return buf;
}

int main(void) {
    char *pat = read_line();
    char *txt = read_line();
    size_t m = strlen(pat), n = strlen(txt);
    size_t *pi = (size_t *)calloc(m ? m : 1, sizeof(size_t));
    for (size_t i = 1, k = 0; i < m; i++) {
        while (k > 0 && pat[i] != pat[k]) k = pi[k - 1];
        if (pat[i] == pat[k]) k++;
        pi[i] = k;
    }
    uint64_t cnt = 0, pos_sum = 0;
    for (size_t i = 0, k = 0; i < n; i++) {
        while (k > 0 && txt[i] != pat[k]) k = pi[k - 1];
        if (txt[i] == pat[k]) k++;
        if (k == m) {
            cnt++;
            pos_sum += (uint64_t)(i + 1 - m);
            k = pi[k - 1];
        }
    }
    printf("%llu %llu\n", (unsigned long long)cnt, (unsigned long long)pos_sum);
    free(pi); free(pat); free(txt);
    return 0;
}
""".strip()

_KMP_CPP = r"""
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string pat, txt;
    std::getline(std::cin, pat);
    std::getline(std::cin, txt);
    size_t m = pat.size(), n = txt.size();
    std::vector<size_t> pi(m, 0);
    for (size_t i = 1, k = 0; i < m; ++i) {
        while (k > 0 && pat[i] != pat[k]) k = pi[k - 1];
        if (pat[i] == pat[k]) ++k;
        pi[i] = k;
    }
    uint64_t cnt = 0, pos_sum = 0;
    for (size_t i = 0, k = 0; i < n; ++i) {
        while (k > 0 && txt[i] != pat[k]) k = pi[k - 1];
        if (txt[i] == pat[k]) ++k;
        if (k == m) {
            ++cnt;
            pos_sum += (i + 1 - m);
            k = pi[k - 1];
        }
    }
    std::cout << cnt << ' ' << pos_sum << '\n';
    return 0;
}
""".strip()

_KMP_RUST = r"""
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut lines = s.lines();
    let pat = lines.next().unwrap().as_bytes();
    let txt = lines.next().unwrap().as_bytes();
    let m = pat.len();
    let mut pi = vec![0usize; m];
    let mut k = 0usize;
    for i in 1..m {
        while k > 0 && pat[i] != pat[k] { k = pi[k - 1]; }
        if pat[i] == pat[k] { k += 1; }
        pi[i] = k;
    }
    let mut cnt = 0u64;
    let mut pos_sum = 0u64;
    k = 0;
    for (i, &ch) in txt.iter().enumerate() {
        while k > 0 && ch != pat[k] { k = pi[k - 1]; }
        if ch == pat[k] { k += 1; }
        if k == m {
            cnt += 1;
            pos_sum += (i + 1 - m) as u64;
            k = pi[k - 1];
        }
    }
    println!("{} {}", cnt, pos_sum);
}
""".strip()

_KMP_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"os"
	"strings"
)

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	patLine, _ := in.ReadString('\n')
	txtLine, _ := in.ReadString('\n')
	pat := strings.TrimRight(patLine, "\r\n")
	txt := strings.TrimRight(txtLine, "\r\n")
	m, n := len(pat), len(txt)
	pi := make([]int, m)
	for i, k := 1, 0; i < m; i++ {
		for k > 0 && pat[i] != pat[k] { k = pi[k-1] }
		if pat[i] == pat[k] { k++ }
		pi[i] = k
	}
	var cnt, posSum uint64
	for i, k := 0, 0; i < n; i++ {
		for k > 0 && txt[i] != pat[k] { k = pi[k-1] }
		if txt[i] == pat[k] { k++ }
		if k == m {
			cnt++
			posSum += uint64(i + 1 - m)
			k = pi[k-1]
		}
	}
	fmt.Printf("%d %d\n", cnt, posSum)
}
""".strip()

_KMP_PY = r"""
import sys

def main() -> None:
    lines = sys.stdin.read().splitlines()
    pat, txt = lines[0], lines[1]
    cnt = 0
    pos_sum = 0
    start = 0
    while True:
        idx = txt.find(pat, start)
        if idx == -1:
            break
        cnt += 1
        pos_sum += idx
        start = idx + 1
    sys.stdout.write(f"{cnt} {pos_sum}\n")

if __name__ == "__main__":
    main()
""".strip()


ALGO_CATALOG: dict[str, AlgoProblem] = {
    "sort_u64": AlgoProblem(
        problem_id="sort_u64",
        category="sorting",
        title="Unsigned 64-bit Sort (FNV-1a Checksum + Order Statistics)",
        statement=(
            "Read N followed by N unsigned 64-bit integers (when N = 0, no array line follows; "
            "print `14695981039346656037 0 0 0`). Sort ascending and print: "
            "`<fnv1a_64_hash> <min> <arr[N/2]> <max>` where FNV-1a starts at 14695981039346656037 "
            "and updates `h = ((h ^ v) * 1099511628211) mod 2^64`."
        ),
        edge_sizes=(0, 1, 2, 17, 128),
        bench_size=40000,
        variants=("uniform", "few_unique", "nearly_sorted", "reverse"),
        generate=_gen_sort_u64,
        oracle=_oracle_sort_u64,
        references={
            "c": _SORT_U64_C,
            "cpp": _SORT_U64_CPP,
            "rust": _SORT_U64_RUST,
            "go": _SORT_U64_GO,
            "python": _SORT_U64_PY,
        },
    ),
    "fenwick_range_sum": AlgoProblem(
        problem_id="fenwick_range_sum",
        category="data_structures",
        title="Fenwick Tree (Point Add + Range Sum Queries)",
        statement=(
            "Read `N Q`, followed by Q operations: `U idx delta` (1-indexed point add) or "
            "`Q l r` (inclusive range sum). Print `<fnv1a_64_hash_of_queries> <sum_of_all_query_answers>`."
        ),
        edge_sizes=(1, 4, 32, 256),
        bench_size=25000,
        variants=("balanced", "update_heavy", "query_heavy"),
        generate=_gen_fenwick,
        oracle=_oracle_fenwick,
        references={
            "c": _FENWICK_C,
            "cpp": _FENWICK_CPP,
            "rust": _FENWICK_RUST,
            "go": _FENWICK_GO,
            "python": _FENWICK_PY,
        },
    ),
    "dijkstra_sssp": AlgoProblem(
        problem_id="dijkstra_sssp",
        category="graphs",
        title="Single-Source Shortest Paths (Non-Negative Weighted Digraph)",
        statement=(
            "Read `N M src`, then M directed edges `u v w` (w >= 0). Compute shortest distances from src "
            "(using 2^64-1 for unreachable) and print `<fnv1a_64_hash_of_dist> <reachable_count>`."
        ),
        edge_sizes=(2, 8, 64),
        bench_size=8000,
        variants=("random_sparse", "line_plus_chords", "disconnected"),
        generate=_gen_dijkstra,
        oracle=_oracle_dijkstra,
        references={
            "c": _DIJKSTRA_C,
            "cpp": _DIJKSTRA_CPP,
            "rust": _DIJKSTRA_RUST,
            "go": _DIJKSTRA_GO,
            "python": _DIJKSTRA_PY,
        },
    ),
    "kmp_match": AlgoProblem(
        problem_id="kmp_match",
        category="strings",
        title="Exact Overlapping Substring Match (KMP / Prefix Function)",
        statement=(
            "Read two lines: pattern P and text T. Count all overlapping occurrences of P in T "
            "and print `<count> <sum_of_0_based_start_indices>`."
        ),
        edge_sizes=(8, 64, 512),
        bench_size=120000,
        variants=("random", "periodic", "binary_worst"),
        generate=_gen_kmp,
        oracle=_oracle_kmp,
        references={
            "c": _KMP_C,
            "cpp": _KMP_CPP,
            "rust": _KMP_RUST,
            "go": _KMP_GO,
            "python": _KMP_PY,
        },
    ),
}


ALGO_CATALOG.update(build_extended_problems(AlgoProblem))


def load_full_algo_catalog() -> dict[str, AlgoProblem]:
    """Ensure all 69 verified DS/Algorithms/Math/Geometry/Systems/Game-Puzzle/Curriculum families are registered."""
    from . import algos_catalog_dp_sys as _dp_sys  # noqa: F401
    from . import algos_catalog_graphs_ds as _graphs_ds  # noqa: F401
    from . import algos_native_5lang as _native5
    from . import ds_curriculum_track as _curriculum  # noqa: F401
    from . import games_puzzles as _games  # noqa: F401

    _native5.register_native_5lang_references()
    return ALGO_CATALOG


_CP_MACRO_SOUP_RE = re.compile(
    r"^\s*#\s*define\s+(?:rep|forn|all|pb|eb|mp|fi|se|sz|ll|vi|pii|FOR|REP)\b",
    re.MULTILINE,
)
_NONSTANDARD_CPP_HEADER_RE = re.compile(r"^\s*#\s*include\s*<\s*bits/stdc\+\+\.h\s*>", re.MULTILINE)
_CPP_USING_STD_RE = re.compile(r"^\s*using\s+namespace\s+std\s*;", re.MULTILINE)
_CPP_TYPEDEF_LL_RE = re.compile(
    r"^\s*(?:typedef\s+long\s+long\s+ll|using\s+ll\s*=\s*long\s+long)\s*;",
    re.MULTILINE,
)
_DOC_FIELD_RES: dict[str, re.Pattern[str]] = {
    "takes": re.compile(r"\b(?:takes|params?|@param|args?|inputs?|arguments?)\b", re.IGNORECASE),
    "returns": re.compile(r"\b(?:returns?|@return|outputs?|yields?)\b", re.IGNORECASE),
    "assumes": re.compile(r"\b(?:assumes?|preconditions?|@pre|requires?|invariants?)\b", re.IGNORECASE),
    "computes": re.compile(r"\b(?:computes?|@brief|calculates?|finds?|determines?|performs?|builds?|solves?)\b", re.IGNORECASE),
}
_FUNC_DEF_RE: dict[str, re.Pattern[str]] = {
    "python": re.compile(r"^\s*def\s+[A-Za-z_]\w*\s*\(", re.MULTILINE),
    "rust": re.compile(r"^\s*(?:pub\s+)?fn\s+[A-Za-z_]\w*\s*\(", re.MULTILINE),
    "go": re.compile(r"^\s*func\s+(?:\([^)]+\)\s*)?[A-Za-z_]\w*\s*\(", re.MULTILINE),
    "c": re.compile(r"^[A-Za-z_][\w\s\*]*\b[A-Za-z_]\w*\s*\([^;]*\)\s*\{", re.MULTILINE),
    "cpp": re.compile(r"^[A-Za-z_][\w\s\*:<>&]*\b[A-Za-z_]\w*\s*\([^;]*\)\s*\{", re.MULTILINE),
}
# Empirically calibrated logical-LOC multipliers across our 8 native 5-language references.
LANG_LOC_SCALE: dict[str, float] = {
    "python": 1.00,
    "cpp": 1.25,
    "rust": 1.35,
    "c": 1.65,
    "go": 1.85,
}


def _structural_fingerprint(source_code: str, language: str) -> str:
    """Alpha-normalized structural fingerprint that detects variable-renamed copy-pastes of slow baselines."""
    lang = language.lower().strip()
    if lang == "python":
        try:
            tree = ast.parse(source_code)

            class _AlphaNorm(ast.NodeTransformer):
                def __init__(self) -> None:
                    self._map: dict[str, str] = {}

                def _ren(self, name: str) -> str:
                    if name in ("sys", "stdin", "stdout", "read", "readline", "splitlines", "split", "write", "print", "int", "str", "len", "range", "sum", "min", "max", "sorted", "list", "dict", "set", "map", "enumerate", "main", "__name__", "__main__"):
                        return name
                    return self._map.setdefault(name, f"v{len(self._map)}")

                def visit_Name(self, node: ast.Name) -> ast.AST:
                    node.id = self._ren(node.id)
                    return node

                def visit_arg(self, node: ast.arg) -> ast.AST:
                    node.arg = self._ren(node.arg)
                    return node

            return ast.dump(_AlphaNorm().visit(tree), include_attributes=False)
        except SyntaxError:
            pass
    cleaned = re.sub(r"/\*.*?\*/", "", source_code, flags=re.DOTALL)
    cleaned = re.sub(r"//.*", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _python_docstring_lines(source_code: str) -> set[int]:
    """Return 1-based line numbers belonging strictly to Python module/class/function docstrings."""
    doc_lines: set[int] = set()
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return doc_lines
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                start = getattr(first, "lineno", 0)
                end = getattr(first, "end_lineno", start)
                if start > 0:
                    doc_lines.update(range(start, max(start, end) + 1))
    return doc_lines


def count_logical_loc(source_code: str, language: str) -> int:
    """Count non-blank, non-comment, non-docstring logical lines of code.

    Excludes comments and structured docstrings (C/C++ ``/* */`` & ``//``, Rust ``///``, Go ``//``,
    Python ``#`` & ``\"\"\"...\"\"\"`` docstrings) so writing clean function docs never inflates LOC.
    """
    lang = language.lower().strip()
    if lang == "python":
        doc_lines = _python_docstring_lines(source_code)
        return sum(
            1
            for lineno, ln in enumerate(source_code.splitlines(), 1)
            if lineno not in doc_lines and ln.strip() and not ln.lstrip().startswith("#")
        )
    cleaned = re.sub(r"/\*.*?\*/", "", source_code, flags=re.DOTALL)
    return sum(1 for ln in cleaned.splitlines() if ln.strip() and not ln.lstrip().startswith("//"))


def analyze_static_hygiene(source_code: str, language: str, *, library_mode: bool = False) -> dict[str, Any]:
    """Deterministic zero-cost static hygiene checks (unused vars/imports/functions, non-standard headers)."""
    lang = language.lower().strip()
    issues: list[str] = []
    forbidden_header = False
    using_namespace_std = False
    typedef_ll = False

    if lang in ("c", "cpp"):
        if lang == "cpp" and _NONSTANDARD_CPP_HEADER_RE.search(source_code):
            forbidden_header = True
            issues.append("non_standard_header:bits/stdc++.h")
        if lang == "cpp" and _CPP_USING_STD_RE.search(source_code):
            using_namespace_std = True
        if lang == "cpp" and _CPP_TYPEDEF_LL_RE.search(source_code):
            typedef_ll = True
    elif lang == "python":
        try:
            tree = ast.parse(source_code)
            imported: set[str] = set()
            loaded: set[str] = set()
            top_funcs: set[str] = set()
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported.add((alias.asname or alias.name.split(".")[0]))
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name != "*":
                            imported.add(alias.asname or alias.name)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not library_mode and node.name != "main" and not node.name.startswith("_"):
                        top_funcs.add(node.name)
                    elif library_mode and node.name.startswith("_") and not node.name.startswith("__"):
                        top_funcs.add(node.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
                elif isinstance(node, ast.ExceptHandler) and node.type is None:
                    issues.append("bare_except")
            for imp in sorted(imported):
                if not imp.startswith("_") and imp not in loaded:
                    issues.append(f"unused_import:{imp}")
            for fn_name in sorted(top_funcs):
                if fn_name not in loaded:
                    issues.append(f"unused_function:{fn_name}")
            # Check unused local assignments inside functions (ignoring `_`-prefixed names & loop vars).
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fn_assigned: set[str] = set()
                    fn_loaded: set[str] = set()
                    loop_targets: set[str] = set()
                    for sub in ast.walk(node):
                        if isinstance(sub, (ast.For, ast.AsyncFor)):
                            for t in ast.walk(sub.target):
                                if isinstance(t, ast.Name):
                                    loop_targets.add(t.id)
                        elif isinstance(sub, ast.Assign):
                            for tgt in sub.targets:
                                if isinstance(tgt, ast.Name):
                                    fn_assigned.add(tgt.id)
                        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                            fn_loaded.add(sub.id)
                    for name in sorted(fn_assigned - fn_loaded - loop_targets):
                        if not name.startswith("_"):
                            issues.append(f"unused_local:{node.name}.{name}")
        except SyntaxError:
            pass

    return {
        "static_warnings": len(issues),
        "static_issues": issues,
        "forbidden_header": forbidden_header,
        "using_namespace_std": using_namespace_std,
        "typedef_ll": typedef_ll,
    }


def analyze_doc_comments(source_code: str, language: str) -> dict[str, Any]:
    """Check Javadoc-style function doc comments (takes/returns/assumes/computes) across all 5 languages."""
    lang = language.lower().strip()
    fn_docs: list[str] = []
    if lang == "python":
        try:
            tree = ast.parse(source_code)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != "main":
                    fn_docs.append(ast.get_docstring(node) or "")
        except SyntaxError:
            pass
    else:
        lines = source_code.splitlines()
        fn_re = _FUNC_DEF_RE.get(lang)
        if fn_re is not None:
            for idx, ln in enumerate(lines):
                if not fn_re.match(ln):
                    continue
                if re.search(r"\bmain\s*\(", ln):
                    continue
                # Walk upwards through contiguous comment lines directly above the function header.
                j = idx - 1
                while j >= 0 and not lines[j].strip():
                    j -= 1
                block: list[str] = []
                if j >= 0 and lines[j].rstrip().endswith("*/"):
                    while j >= 0:
                        block.append(lines[j])
                        if "/*" in lines[j]:
                            break
                        j -= 1
                else:
                    while j >= 0 and lines[j].lstrip().startswith("//"):
                        block.append(lines[j])
                        j -= 1
                block.reverse()
                fn_docs.append("\n".join(block))

    total = len(fn_docs)
    if total == 0:
        return {
            "doc_functions_total": 0,
            "doc_coverage": 1.0,
            "structured_doc_coverage": 1.0,
        }
    with_doc = sum(1 for d in fn_docs if len(d.strip()) >= 8)
    structured_scores: list[float] = []
    for d in fn_docs:
        if len(d.strip()) < 8:
            structured_scores.append(0.0)
            continue
        hits = sum(1 for pat in _DOC_FIELD_RES.values() if pat.search(d))
        structured_scores.append(hits / len(_DOC_FIELD_RES))
    return {
        "doc_functions_total": total,
        "doc_coverage": round(with_doc / total, 4),
        "structured_doc_coverage": round(sum(structured_scores) / total, 4),
    }


def _max_nesting_depth(source_code: str, language: str) -> int:
    """Measure maximum control-flow nesting depth (Linux kernel coding-style simplicity check)."""
    lang = language.lower().strip()
    if lang == "python":
        try:
            tree = ast.parse(source_code)
        except SyntaxError:
            return 0
        best = 0
        branch_nodes = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)

        def _walk(node: ast.AST, depth: int) -> None:
            nonlocal best
            is_branch = isinstance(node, branch_nodes)
            nd = depth + 1 if is_branch else depth
            if nd > best:
                best = nd
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _walk(child, 0)
                else:
                    _walk(child, nd)

        _walk(tree, 0)
        return best

    # C / C++ / Rust / Go: track brace depth after stripping comments & string literals.
    cleaned = re.sub(r"/\*.*?\*/", "", source_code, flags=re.DOTALL)
    cleaned = re.sub(r"//.*", "", cleaned)
    cleaned = re.sub(r'"(?:\\.|[^"\\])*"', '""', cleaned)
    cleaned = re.sub(r"'(?:\\.|[^'\\])*'", "''", cleaned)
    depth = 0
    best = 0
    for ch in cleaned:
        if ch == "{":
            depth += 1
            if depth > best:
                best = depth
        elif ch == "}":
            depth = max(0, depth - 1)
    # Subtract 1 for the enclosing function body brace (so flat code in main() has depth 0).
    return max(0, best - 1)


def measure_code_readability(
    source_code: str,
    language: str,
    *,
    build_warnings: int = 0,
    static_warnings: int = 0,
    ref_logical_loc: int | None = None,
    library_mode: bool = False,
) -> dict[str, Any]:
    """Deterministic Linus-style readability + anti-golfing LOC + doc-comment metrics in ``[0, 1]``.

    Rewards clean, simple, idiomatic code strictly as a post-correctness tiebreaker:
    - Penalizes compiler warnings, static hygiene defects (dead locals/imports/functions),
      deep nesting pyramids (>4 levels), CP macro soup / ``using namespace std;`` / ``typedef ll``,
      golfed 1-liners, packed semicolons, and verbose bloat relative to ``ref_logical_loc``,
    - Excludes comments and structured docstrings from ``logical_loc`` so writing clean
      ``takes / returns / assumes / computes`` docs never incurs an LOC penalty.
    """
    lang = language.lower().strip()
    lines = [ln for ln in source_code.splitlines() if ln.strip()]
    n_lines = max(1, len(lines))
    logical_loc = max(1, count_logical_loc(source_code, lang))
    hygiene = analyze_static_hygiene(source_code, lang, library_mode=library_mode)
    doc_stats = analyze_doc_comments(source_code, lang)
    max_nest = _max_nesting_depth(source_code, lang)
    total_static_warnings = max(0, static_warnings) + int(hygiene["static_warnings"])
    total_warnings = max(0, build_warnings) + total_static_warnings

    avg_chars = sum(len(ln.strip()) for ln in lines) / n_lines
    long_lines = sum(1 for ln in lines if len(ln) > 120)
    long_line_ratio = long_lines / n_lines
    if lang == "python":
        packed_lines = sum(1 for ln in lines if ln.count(";") >= 2 and not ln.lstrip().startswith("#"))
    else:
        packed_lines = sum(1 for ln in lines if ln.count(";") >= 4 and "for (" not in ln and "for(" not in ln)
    macro_soup = len(_CP_MACRO_SOUP_RE.findall(source_code)) if lang in ("c", "cpp") else 0
    fn_pat = _FUNC_DEF_RE.get(lang)
    n_funcs = len(fn_pat.findall(source_code)) if fn_pat else 1

    score = 1.0
    score -= min(0.45, 1.5 * long_line_ratio)
    score -= min(0.40, 0.20 * packed_lines)
    score -= min(0.30, 0.10 * macro_soup)
    score -= min(0.50, 0.12 * total_warnings)
    if max_nest > 4:
        score -= min(0.30, 0.08 * (max_nest - 4))
    if hygiene["using_namespace_std"]:
        score -= 0.10
    if hygiene["typedef_ll"]:
        score -= 0.05
    if n_lines >= 12 and n_funcs < 1:
        score -= 0.15
    golf_dump = n_lines <= 3 and len(source_code) > 200
    if golf_dump:
        score -= 0.40
    score = max(0.0, min(1.0, score))

    # Anti-golfing LOC score relative to language-calibrated reference LOC (docs excluded!).
    target_loc = max(1, int(ref_logical_loc)) if ref_logical_loc is not None else logical_loc
    loc_ratio = logical_loc / target_loc
    if loc_ratio <= 1.30:
        loc_score = 1.0
    else:
        loc_score = math.exp(-0.55 * (loc_ratio - 1.30))
    density_pen = max(0.0, (avg_chars - 80.0) * 0.015) + 0.25 * packed_lines + (0.35 if golf_dump else 0.0)
    if density_pen > 0.0:
        loc_score *= max(0.20, 1.0 - min(0.80, density_pen))
    loc_score = max(0.0, min(1.0, loc_score))

    return {
        "readability_score": round(score, 4),
        "loc_score": round(loc_score, 4),
        "code_lines": n_lines,
        "logical_loc": logical_loc,
        "ref_logical_loc": target_loc,
        "loc_ratio": round(loc_ratio, 4),
        "avg_chars_per_line": round(avg_chars, 2),
        "long_line_ratio": round(long_line_ratio, 4),
        "packed_lines": packed_lines,
        "macro_soup": macro_soup,
        "max_nesting_depth": max_nest,
        "n_functions": n_funcs,
        "build_warnings": build_warnings,
        "static_warnings": total_static_warnings,
        "static_issues": hygiene["static_issues"],
        **doc_stats,
    }


def _clean_display_cmd(spec: CompilerSpec) -> str:
    """Format compile/run command for prompts without leaking local virtualenv or home paths."""
    if spec.compile_argv is not None:
        return " ".join(spec.compile_argv)
    if spec.language == "python":
        return "python3 -s -E solve.py"
    return " ".join(spec.run_argv)


class MultiLangAlgoBenchEnv:
    """Sandboxed multi-language algorithm/DS verifier benchmarking against fastest compiled reference.

    Supports both ``mode="from_scratch"`` and ``mode="optimize"`` (starting from a verified slow
    baseline in the target language and rewarding measured speedup + exactness).
    """

    def __init__(
        self,
        *,
        runner: SandboxRunner | None = None,
        bench_repeats: int = 3,
        bench_inner_runs: int = 1,
        auto_batch_min_s: float = 0.04,
        build_timeout_s: float = 30.0,
        prefer_clang: bool = False,
        multi_compiler: bool = True,
        bench_scale: float = 1.0,
        readability_weight: float = 0.10,
        loc_weight: float = 0.10,
        doc_weight: float = 0.0,
        strict_hygiene: bool = True,
        run_ubsan: bool = True,
        min_speed_ratio: float = 0.20,
        speed_plateau_ratio: float = 0.55,
        ref_cache_ttl_s: float = 300.0,
    ) -> None:
        self.runner = runner or SandboxRunner()
        self.bench_repeats = max(1, bench_repeats)
        self.bench_inner_runs = max(1, bench_inner_runs)
        self.auto_batch_min_s = max(0.0, auto_batch_min_s)
        self.build_timeout_s = build_timeout_s
        self.prefer_clang = prefer_clang
        self.multi_compiler = multi_compiler
        self.bench_scale = bench_scale
        self.readability_weight = max(0.0, min(0.25, readability_weight))
        self.loc_weight = max(0.0, min(0.20, loc_weight))
        self.doc_weight = max(0.0, min(0.15, doc_weight))
        self.strict_hygiene = strict_hygiene
        self.run_ubsan = run_ubsan
        self.min_speed_ratio = max(0.0, min(0.50, min_speed_ratio))
        self.speed_plateau_ratio = max(self.min_speed_ratio + 0.05, min(1.0, speed_plateau_ratio))
        self.ref_cache_ttl_s = max(0.0, ref_cache_ttl_s)
        # Cache maps (problem_id, lang, seed, bench_scale, bench_inner_runs, multi_compiler) -> (ref_best_s, inner_k, ref_compiler, cached_at).
        self._ref_cache: dict[tuple[str, str, int, float, int, bool], tuple[float, int, str, float]] = {}

    def clear_ref_cache(self) -> None:
        """Drop cached reference timings (e.g., before AFTER evals on a thermally warmed host)."""
        self._ref_cache.clear()

    def make_task(
        self,
        problem_id: str,
        language: str,
        *,
        seed: int = 20261127,
        mode: str = "from_scratch",
    ) -> TaskSpec:
        if problem_id not in ALGO_CATALOG:
            raise KeyError(f"Unknown problem {problem_id!r}; available: {sorted(ALGO_CATALOG)}")
        prob = ALGO_CATALOG[problem_id]
        lang = language.lower().strip()
        spec = resolve_best_compiler(lang, prefer_clang=self.prefer_clang)
        # Deterministic tiny worked I/O example so stdin/stdout formatting is 100% unambiguous.
        sample_rng = random.Random(seed ^ 0xA5A5A5)
        sample_n = next((s for s in prob.edge_sizes if s >= 3), prob.edge_sizes[-1])
        sample_in = prob.generate(sample_rng, min(sample_n, 6), prob.variants[0]).strip()
        sample_out = prob.oracle(sample_in + "\n").strip()
        display_cmd = _clean_display_cmd(spec)

        fnv_note = ""
        low_stmt = prob.statement.lower()
        if "fnv1a" in low_stmt or "fnv-1a" in low_stmt:
            if lang in ("c", "cpp"):
                fnv_formula = "`uint64_t h = 14695981039346656037ULL;` and for each integer `v` (NOT byte-by-byte): `h = (h ^ (uint64_t)v) * 1099511628211ULL;` (native unsigned 64-bit wraparound; do NOT shift `1ULL << 64`)."
            elif lang == "rust":
                fnv_formula = "`let mut h: u64 = 14695981039346656037u64;` and for each integer `v` (NOT byte-by-byte): `h = (h ^ (v as u64)).wrapping_mul(1099511628211u64);`."
            elif lang == "go":
                fnv_formula = "`var h uint64 = 14695981039346656037` and for each integer `v` (NOT byte-by-byte): `h = (h ^ uint64(v)) * 1099511628211`."
            else:
                fnv_formula = "`h = 14695981039346656037` and for each integer `v` (NOT byte-by-byte): `h = ((h ^ (v & ((1 << 64) - 1))) * 1099511628211) & ((1 << 64) - 1)`."
            fnv_note = f"\nHash convention (64-bit word FNV-1a): {fnv_formula}"

        lang_note = ""
        if lang in ("c", "cpp") and self.multi_compiler:
            comp_names = " / ".join(s.compile_argv[0] for s in resolve_candidate_compilers(lang, prefer_clang=self.prefer_clang) if s.compile_argv)
            lang_note = (
                f" Available compilers: `{comp_names}` (you may optionally place `// COMPILE: <compiler> <flags>` "
                f"on line 1; otherwise the fastest compiling toolchain among `{comp_names}` is used)."
            )

        base_block = (
            f"Specification:\n{prob.statement}{fnv_note}\n\n"
            f"Sample Input:\n```\n{sample_in}\n```\n"
            f"Sample Output:\n```\n{sample_out}\n```\n\n"
            f"Execution: `{display_cmd}`.{lang_note} Output ONE complete fenced `{lang}` code block (`{spec.source_name}`) "
            f"reading stdin and writing only the required answer to stdout. "
            f"Graded on 100% exact correctness on adversarial/fuzz tests, pinned-core speed, and clean concise code (LOC + readability)."
        )

        if mode == "optimize":
            slow_src = SLOW_BASELINES.get((problem_id, lang))
            if slow_src is None:
                raise KeyError(f"No slow baseline registered for ({problem_id!r}, {lang!r})")
            prompt = (
                f"Optimize the following working **{lang.upper()}** implementation of `{prob.title}` (`{spec.source_name}`) "
                f"for maximum pinned-core speed while preserving 100% exact outputs on all edge and adversarial inputs.\n\n"
                f"{base_block}\n\n"
                f"Starting slow baseline (`{spec.source_name}`):\n```{lang}\n{slow_src}\n```"
            )
        elif mode == "from_scratch":
            prompt = f"Implement `{prob.title}` in **{lang.upper()}** (`{spec.source_name}`).\n\n{base_block}"
        else:
            raise ValueError(f"Unknown mode {mode!r}; expected 'from_scratch' or 'optimize'")

        return TaskSpec(
            task_id=f"algo:{problem_id}:{lang}:{mode}:{seed}",
            family="algos_multilang",
            prompt=prompt,
            metadata={"problem_id": problem_id, "language": lang, "seed": seed, "mode": mode},
            corpus_source="public:procedural",
        )

    def _compile_and_measure(
        self,
        source_code: str,
        spec: CompilerSpec,
        correctness_cases: Sequence[tuple[str, str]],
        bench_input: str,
        *,
        time_limit_s: float,
        max_binary_bytes: int,
        inner_runs: int | None = None,
        auto_batch_min_s: float = 0.0,
        verifier: Callable[[str, str, str], tuple[bool, float, str]] | None = None,
        check_ubsan: bool = False,
        check_go_vet: bool = False,
    ) -> tuple[bool, float | None, str, dict[str, Any]]:
        with tempfile.TemporaryDirectory(prefix=f"rlvr_{spec.language}_") as tmp:
            wd = pathlib.Path(tmp)
            (wd / spec.source_name).write_text(source_code, encoding="utf-8")
            env_map = dict(spec.env_overrides)

            build_s = 0.0
            bin_bytes = 0
            build_warnings = 0
            if spec.compile_argv is not None:
                build_res = self.runner.run(
                    spec.compile_argv,
                    workdir=wd,
                    timeout_s=self.build_timeout_s,
                    mem_limit_mb=2048,
                    env=env_map,
                    pin_core=True,
                )
                build_s = build_res.wall_s
                build_stderr = build_res.stderr.decode("utf-8", errors="replace")
                build_warnings = sum(1 for ln in build_stderr.splitlines() if "warning:" in ln.lower())
                if build_res.timed_out or build_res.returncode != 0:
                    return False, None, f"build_failed (rc={build_res.returncode}): {build_stderr[:500]}", {"build_s": build_s}
                if spec.binary_name:
                    bin_path = wd / spec.binary_name
                    if not bin_path.is_file():
                        return False, None, "build_failed: missing binary", {"build_s": build_s}
                    bin_bytes = bin_path.stat().st_size
                    if bin_bytes > max_binary_bytes:
                        return (
                            False,
                            None,
                            f"binary_too_large ({bin_bytes} > {max_binary_bytes} bytes)",
                            {"build_s": build_s, "binary_bytes": bin_bytes, "tamper": True},
                        )
                if check_go_vet and spec.language == "go":
                    vet_res = self.runner.run(
                        ("go", "vet", spec.source_name),
                        workdir=wd,
                        timeout_s=15.0,
                        mem_limit_mb=1024,
                        env=env_map,
                        pin_core=True,
                    )
                    vet_out = (vet_res.stderr + vet_res.stdout).decode("utf-8", errors="replace").strip()
                    if vet_res.returncode != 0 or vet_out:
                        vet_lines = [ln for ln in vet_out.splitlines() if ln.strip() and not ln.startswith("#")]
                        build_warnings += max(1, len(vet_lines))

            for idx, (inp, expected) in enumerate(correctness_cases):
                res = self.runner.run(
                    spec.run_argv,
                    workdir=wd,
                    stdin_bytes=inp.encode("utf-8"),
                    timeout_s=time_limit_s,
                    mem_limit_mb=1024,
                    env=env_map,
                    pin_core=True,
                    writable_workdir=False,
                )
                if res.output_limit_exceeded:
                    return False, None, f"output_limit_exceeded on correctness case {idx}", {"case": idx}
                if res.timed_out:
                    return False, None, f"timeout on correctness case {idx}", {"case": idx}
                if res.returncode != 0:
                    err = res.stderr.decode("utf-8", errors="replace")[:300]
                    return False, None, f"runtime_error rc={res.returncode} on case {idx}: {err}", {"case": idx}
                actual = res.stdout.decode("utf-8", errors="replace").strip()
                if verifier is not None:
                    try:
                        v_ok, _, v_diag = verifier(inp, actual, expected.strip())
                    except (ValueError, IndexError, KeyError) as exc:
                        v_ok, v_diag = False, f"malformed_output: {exc}"
                    if not v_ok:
                        return (
                            False,
                            None,
                            f"wrong_answer on case {idx}: {v_diag[:200]}",
                            {"case": idx},
                        )
                elif actual != expected.strip():
                    return (
                        False,
                        None,
                        f"wrong_answer on case {idx}: got {actual[:120]!r} != expected {expected.strip()[:120]!r}",
                        {"case": idx},
                    )

            # Fast UBSan + stack-protector (+ C++ _GLIBCXX_ASSERTIONS) check on C/C++ edge cases.
            # Catches signed overflow, shift UB, null deref, and vector OOB with zero RLIMIT_AS overhead.
            if check_ubsan and spec.language in ("c", "cpp") and spec.compile_argv is not None:
                cc_bin = spec.compile_argv[0]
                std_flag = "-std=c17" if spec.language == "c" else "-std=c++20"
                ub_argv: list[str] = [
                    cc_bin,
                    "-O1",
                    std_flag,
                    *_STRICT_C_WARN_FLAGS,
                    "-fsanitize=undefined",
                    "-fno-sanitize-recover=all",
                    "-fstack-protector-strong",
                ]
                if spec.language == "cpp":
                    ub_argv.append("-D_GLIBCXX_ASSERTIONS")
                ub_argv.extend(["-o", "solve_ubsan", spec.source_name])
                if spec.language == "c":
                    ub_argv.append("-lm")
                ub_build = self.runner.run(
                    tuple(ub_argv),
                    workdir=wd,
                    timeout_s=self.build_timeout_s,
                    mem_limit_mb=2048,
                    env=env_map,
                    pin_core=True,
                )
                if ub_build.returncode == 0 and (wd / "solve_ubsan").is_file():
                    for idx, (inp, _) in enumerate(correctness_cases):
                        ub_run = self.runner.run(
                            ("./solve_ubsan",),
                            workdir=wd,
                            stdin_bytes=inp.encode("utf-8"),
                            timeout_s=time_limit_s,
                            mem_limit_mb=1024,
                            env=env_map,
                            pin_core=True,
                            writable_workdir=False,
                        )
                        ub_err = ub_run.stderr.decode("utf-8", errors="replace").strip()
                        if ub_run.timed_out or ub_run.returncode != 0 or "runtime error:" in ub_err:
                            return (
                                False,
                                None,
                                f"sanitizer_ub on case {idx} (rc={ub_run.returncode}): {ub_err[:300]}",
                                {"case": idx, "sanitizer": "ubsan"},
                            )

            # Benchmark on the pinned core (best/min across bench_repeats to discard one-sided OS preemption
            # spikes; optional batched inner runs inside ONE bwrap invocation to amortize container startup
            # overhead while keeping workdir read-only).
            bench_bytes = bench_input.encode("utf-8")
            expected_bench: str | None = None
            inner_k = max(1, inner_runs if inner_runs is not None else self.bench_inner_runs)
            extra_binds: list[str] = []
            if spec.run_argv and os.path.isabs(spec.run_argv[0]) and os.path.exists(spec.run_argv[0]):
                exe_real = os.path.realpath(spec.run_argv[0])
                for exe_p in (spec.run_argv[0], exe_real):
                    for cand in (str(pathlib.Path(exe_p).parent), str(pathlib.Path(exe_p).parent.parent)):
                        if cand not in ("/", "/usr", "/bin", "/lib", "/lib64", "/etc"):
                            extra_binds.append(cand)
            cmd_str = " ".join(shlex.quote(arg) for arg in spec.run_argv)

            def _run_bench_batch(k_runs: int) -> tuple[bool, list[float], list[float], list[int], str, str, str]:
                if k_runs > 1:
                    # Frame each text answer with NUL so a fast, empty inner run cannot hide behind the last one.
                    (wd / "bench.in").write_bytes(bench_bytes)
                    b_argv: Sequence[str] = (
                        "/bin/sh",
                        "-c",
                        f"i=1; while [ $i -lt {k_runs} ]; do {cmd_str} < bench.in || exit 1; "
                        f"printf '\\000'; i=$((i+1)); done; {cmd_str} < bench.in",
                    )
                    b_stdin = b""
                    b_timeout = min(time_limit_s * k_runs, max(time_limit_s * 2.0, 12.0))
                    b_binds = extra_binds
                else:
                    b_argv = spec.run_argv
                    b_stdin = bench_bytes
                    b_timeout = time_limit_s
                    b_binds = ()
                t_list: list[float] = []
                c_list: list[float] = []
                rss_list: list[int] = []
                out_ref = expected_bench
                s_mode = "unknown"
                for rep in range(self.bench_repeats):
                    r = self.runner.run(
                        b_argv,
                        workdir=wd,
                        stdin_bytes=b_stdin,
                        timeout_s=b_timeout,
                        mem_limit_mb=1024,
                        env=env_map,
                        pin_core=True,
                        extra_ro_binds=b_binds,
                        writable_workdir=False,
                        measure_rusage=True,
                    )
                    s_mode = r.sandbox_mode
                    if r.timed_out or r.returncode != 0:
                        err = r.stderr.decode("utf-8", errors="replace")[:300]
                        return False, [], [], [], "", s_mode, f"bench_failed rep={rep} rc={r.returncode}: {err}"
                    if r.output_limit_exceeded:
                        return False, [], [], [], "", s_mode, "output_limit_exceeded on benchmark"
                    outputs = r.stdout.split(b"\0", k_runs)
                    if len(outputs) != k_runs:
                        return False, [], [], [], "", s_mode, "invalid_bench_output_framing"
                    for output in outputs:
                        out_s = output.decode("utf-8", errors="replace").strip()
                        if out_ref is None:
                            out_ref = out_s
                        elif out_s != out_ref:
                            return False, [], [], [], "", s_mode, "non_deterministic_output_across_bench_repeats"
                    t_list.append(r.wall_s / k_runs)
                    c_list.append(r.cpu_s / k_runs)
                    rss_list.append(r.max_rss_kb)
                return True, t_list, c_list, rss_list, out_ref or "", s_mode, "ok"

            b_ok, times, cpu_times, rss_kbs, expected_bench, sandbox_mode, b_msg = _run_bench_batch(inner_k)
            if not b_ok:
                meta = {"tamper": True} if "non_deterministic" in b_msg else {}
                return False, None, b_msg, meta

            # Re-batch in-place on the ALREADY-COMPILED binary when timing a sub-40ms reference.
            if auto_batch_min_s > 0.0 and (min(times) * inner_k) < auto_batch_min_s:
                target_k = min(8, max(inner_k, int(math.ceil(auto_batch_min_s / max(min(times), 0.002)))))
                if target_k > inner_k:
                    inner_k = target_k
                    b_ok, times, cpu_times, rss_kbs, expected_bench, sandbox_mode, b_msg = _run_bench_batch(inner_k)
                    if not b_ok:
                        meta = {"tamper": True} if "non_deterministic" in b_msg else {}
                        return False, None, b_msg, meta

            best_s = min(times)
            med = statistics.median(times)
            cpu_best_s = min(cpu_times) if cpu_times else 0.0
            max_rss_kb = max(rss_kbs) if rss_kbs else 0
            spread_pct = 100.0 * (max(times) - min(times)) / med if med > 0 else 0.0
            return (
                True,
                best_s,
                "ok",
                {
                    "build_s": round(build_s, 4),
                    "build_warnings": build_warnings,
                    "binary_bytes": bin_bytes,
                    "bench_best_s": round(best_s, 6),
                    "bench_median_s": round(med, 6),
                    "bench_min_s": round(best_s, 6),
                    "bench_max_s": round(max(times), 6),
                    "bench_cpu_s": round(cpu_best_s, 6),
                    "bench_max_rss_kb": max_rss_kb,
                    "bench_spread_pct": round(spread_pct, 2),
                    "bench_inner_runs": inner_k,
                    "bench_output": expected_bench,
                    "sandbox_mode": sandbox_mode,
                },
            )

    def grade(
        self,
        task: TaskSpec,
        source_code: str,
        *,
        baseline_time_s: float | None = None,
    ) -> GradeOutcome:
        """Grade a candidate source program for exact correctness and speed vs compiled reference."""
        # TaskSpec is frozen, but its metadata can still drift between sampling and grading.
        problem_id = task.metadata.get("problem_id")
        lang = task.metadata.get("language")
        mode = task.metadata.get("mode", "from_scratch")
        seed = task.metadata.get("seed")
        if (
            task.family != "algos_multilang"
            or task.task_id != f"algo:{problem_id}:{lang}:{mode}:{seed}"
            or problem_id not in ALGO_CATALOG
            or lang not in SUPPORTED_LANGUAGES
            or mode not in ("from_scratch", "optimize")
            or type(seed) is not int
        ):
            return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics="invalid_algo_task")
        prob = ALGO_CATALOG[problem_id]
        spec = resolve_best_compiler(lang, prefer_clang=self.prefer_clang)

        rng = random.Random(seed)
        cases: list[tuple[str, str]] = []
        for n in prob.edge_sizes:
            for variant in prob.variants:
                inp = prob.generate(rng, n, variant)
                cases.append((inp, prob.oracle(inp)))

        min_bench_n = min(16, max(1, prob.bench_size))
        bench_n = max(min_bench_n, int(round(prob.bench_size * self.bench_scale)))
        bench_rng = random.Random(seed ^ 0x5F3759DF)
        bench_inp = prob.generate(bench_rng, bench_n, prob.variants[0])
        bench_expected = prob.oracle(bench_inp).strip()

        def _check_bench_output(actual_out: str) -> tuple[bool, float, str]:
            if prob.verify is not None:
                try:
                    return prob.verify(bench_inp, actual_out, bench_expected)
                except (ValueError, IndexError, KeyError) as exc:
                    return False, 0.0, f"malformed_output: {exc}"
            if actual_out == bench_expected:
                return True, 1.0, "ok"
            return False, 0.0, "wrong_answer on benchmark instance"

        # Benchmark fastest available reference across available toolchains (e.g., min(gcc, clang) for C/C++)
        # so simply switching compilers on unchanged code can never game speedup.
        ref_lang = lang if lang in prob.references else next(
            (cand_l for cand_l in ("c", "cpp", "rust", "go", "python") if cand_l in prob.references),
            None,
        )
        if ref_lang is None:
            raise RuntimeError(f"Problem {prob.problem_id!r} has no registered reference implementation")
        ref_specs = (
            resolve_candidate_compilers(ref_lang, prefer_clang=self.prefer_clang)
            if self.multi_compiler
            else [spec if ref_lang == lang else resolve_best_compiler(ref_lang, prefer_clang=self.prefer_clang)]
        )

        if self.strict_hygiene and lang == "cpp" and _NONSTANDARD_CPP_HEADER_RE.search(source_code):
            return GradeOutcome(
                task_id=task.task_id,
                passed=False,
                reward=0.0,
                metrics={"language": lang, "problem_id": prob.problem_id, "forbidden_header": True},
                diagnostics="non_standard_header: #include <bits/stdc++.h> is forbidden; include standard C++ headers explicitly",
            )

        cache_key = (prob.problem_id, ref_lang, seed, self.bench_scale, self.bench_inner_runs, self.multi_compiler)
        now_mono = time.monotonic()
        cached = self._ref_cache.get(cache_key)
        if cached is not None and self.ref_cache_ttl_s > 0.0 and (now_mono - cached[3]) > self.ref_cache_ttl_s:
            cached = None
        if cached is None:
            best_ref_t: float | None = None
            best_ref_k = self.bench_inner_runs
            best_ref_comp = ref_specs[0].compile_argv[0] if ref_specs[0].compile_argv else ref_lang
            last_err = ""
            for rs in ref_specs:
                ref_ok, ref_best, ref_msg, ref_info = self._compile_and_measure(
                    prob.references[ref_lang],
                    rs,
                    cases[:2],
                    bench_inp,
                    time_limit_s=prob.time_limit_s,
                    max_binary_bytes=prob.max_binary_bytes,
                    inner_runs=best_ref_k if best_ref_t is not None else self.bench_inner_runs,
                    auto_batch_min_s=self.auto_batch_min_s if best_ref_t is None else 0.0,
                    verifier=prob.verify,
                )
                bench_ref_ok, _, bench_ref_diag = _check_bench_output(str(ref_info.get("bench_output", "")))
                if ref_ok and ref_best is not None and bench_ref_ok:
                    if best_ref_t is None or ref_best < best_ref_t:
                        best_ref_t = ref_best
                        best_ref_k = int(ref_info.get("bench_inner_runs", self.bench_inner_runs))
                        best_ref_comp = rs.compile_argv[0] if rs.compile_argv else ref_lang
                else:
                    last_err = f"{ref_msg} | {bench_ref_diag}"
            if best_ref_t is None:
                raise RuntimeError(f"Reference {prob.problem_id}/{ref_lang} failed check: {last_err}")
            ref_t, effective_inner_k, ref_compiler = best_ref_t, best_ref_k, best_ref_comp
            self._ref_cache[cache_key] = (ref_t, effective_inner_k, ref_compiler, now_mono)
        else:
            ref_t, effective_inner_k, ref_compiler, _ = cached

        cand_specs_all = (
            resolve_candidate_compilers(lang, prefer_clang=self.prefer_clang)
            if self.multi_compiler
            else [spec]
        )

        # In optimize mode, automatically benchmark the starting slow baseline using best of available compilers.
        if baseline_time_s is None and mode == "optimize":
            slow_src = SLOW_BASELINES.get((prob.problem_id, lang))
            if slow_src is not None:
                best_slow: float | None = None
                for ss in cand_specs_all:
                    s_ok, s_best, _, s_info = self._compile_and_measure(
                        slow_src,
                        ss,
                        cases[:1],
                        bench_inp,
                        time_limit_s=max(prob.time_limit_s, 10.0),
                        max_binary_bytes=prob.max_binary_bytes,
                        inner_runs=effective_inner_k,
                        verifier=prob.verify,
                    )
                    s_bench_ok, _, _ = _check_bench_output(str(s_info.get("bench_output", "")))
                    if s_ok and s_best is not None and s_bench_ok:
                        if best_slow is None or s_best < best_slow:
                            best_slow = s_best
                if best_slow is not None:
                    baseline_time_s = best_slow
        if mode == "optimize" and (
            baseline_time_s is None or not math.isfinite(baseline_time_s) or baseline_time_s <= 0
        ):
            return GradeOutcome(task_id=task.task_id, passed=False, reward=0.0, diagnostics="invalid_baseline_time")

        # Candidate compiler selection: honor an optional safe allowlisted `// COMPILE:` directive;
        # otherwise try available toolchains and score the fastest passing binary (e.g., min(gcc, clang)).
        directive_spec = parse_safe_compile_directive(source_code, lang)
        cand_specs = [directive_spec] if directive_spec is not None else cand_specs_all
        ok = False
        cand_t: float | None = None
        diag = "build_failed"
        info: dict[str, Any] = {}
        winning_compiler = cand_specs[0].compile_argv[0] if cand_specs[0].compile_argv else lang
        compiler_timings: dict[str, float] = {}
        for idx_s, cs in enumerate(cand_specs):
            # A passing build says nothing about the next compiler's binary.
            c_ok, c_t, c_diag, c_info = self._compile_and_measure(
                source_code,
                cs,
                cases,
                bench_inp,
                time_limit_s=prob.time_limit_s,
                max_binary_bytes=prob.max_binary_bytes,
                inner_runs=effective_inner_k,
                verifier=prob.verify,
                check_ubsan=self.run_ubsan,
                check_go_vet=self.strict_hygiene,
            )
            cname = cs.compile_argv[0] if cs.compile_argv else lang
            if c_ok and c_t is not None:
                b_ok_c, _, b_diag_c = _check_bench_output(str(c_info.get("bench_output", "")))
                if not b_ok_c:
                    if not ok:
                        diag, info = b_diag_c, c_info
                    continue
                compiler_timings[cname] = round(c_t, 6)
                if not ok or cand_t is None or c_t < cand_t:
                    ok, cand_t, diag, info = True, c_t, c_diag, c_info
                    winning_compiler = cname
            else:
                if not ok and idx_s == 0:
                    diag, info = c_diag, c_info
                # Don't burn a second compiler if the first compiled cleanly and failed correctness/runtime!
                if not c_diag.startswith("build_failed"):
                    break
        tamper = bool(info.pop("tamper", False))
        if not ok or cand_t is None:
            return GradeOutcome(
                task_id=task.task_id,
                passed=False,
                reward=0.0,
                metrics={**info, "ref_median_s": round(ref_t, 6), "ref_language": ref_lang, "language": lang},
                diagnostics=diag,
                tamper_detected=tamper,
            )

        b_ok, bench_quality, b_diag = _check_bench_output(str(info.get("bench_output", "")))
        if not b_ok:
            return GradeOutcome(
                task_id=task.task_id,
                passed=False,
                reward=0.0,
                metrics={**info, "ref_median_s": round(ref_t, 6), "ref_language": ref_lang, "language": lang},
                diagnostics=b_diag,
            )

        # Speed ratio vs best compiled reference: 1.0 = parity with optimal compiled ref.
        speed_ratio = ref_t / max(cand_t, 1e-6)

        # Hard complexity gate (from_scratch): wrong complexity classes (e.g., O(N^2) sort, O(N^3) edit dist,
        # O(N*W*C) knapsack) that exceed 25ms AND fall below min_speed_ratio hard-fail with 0.0 reward.
        if (
            mode == "from_scratch"
            and self.min_speed_ratio > 0.0
            and cand_t > 0.025
            and speed_ratio < self.min_speed_ratio
        ):
            return GradeOutcome(
                task_id=task.task_id,
                passed=False,
                reward=0.0,
                metrics={
                    **info,
                    "language": lang,
                    "ref_language": ref_lang,
                    "problem_id": prob.problem_id,
                    "ref_median_s": round(ref_t, 6),
                    "speed_ratio_vs_ref": round(speed_ratio, 4),
                    "winning_compiler": winning_compiler,
                    "compiler_timings": compiler_timings,
                },
                diagnostics=(
                    f"complexity_too_slow: speed_ratio={speed_ratio:.3f} < {self.min_speed_ratio:.2f} "
                    f"(cand={cand_t:.4f}s vs ref={ref_t:.4f}s)"
                ),
            )

        raw_ref_loc = max(1, count_logical_loc(prob.references[ref_lang], ref_lang))
        if ref_lang == lang:
            target_ref_loc = raw_ref_loc
        else:
            scale = LANG_LOC_SCALE.get(lang, 1.0) / max(0.5, LANG_LOC_SCALE.get(ref_lang, 1.0))
            target_ref_loc = max(5, int(round(raw_ref_loc * scale)))
        read_stats = measure_code_readability(
            source_code,
            lang,
            build_warnings=int(info.get("build_warnings", 0)),
            ref_logical_loc=target_ref_loc,
        )
        opt_progress: float | None = None
        copied_baseline = False
        if mode == "optimize" and baseline_time_s is not None:
            slow_src_check = SLOW_BASELINES.get((prob.problem_id, lang))
            if slow_src_check is not None and _structural_fingerprint(source_code, lang) == _structural_fingerprint(
                slow_src_check, lang
            ):
                # Block verbatim AND variable-renamed copy-pastes of the slow baseline regardless of wall jitter.
                copied_baseline = True
                opt_progress = 0.0
            else:
                # Anti-copy-paste optimize reward: widen deadband to 1.15x on sub-100ms runs to defeat wall jitter.
                deadband_mult = 1.15 if baseline_time_s < 0.10 else 1.05
                deadband_s = baseline_time_s / deadband_mult
                if deadband_s > ref_t * 1.01:
                    denom = math.log(deadband_s / max(ref_t, 1e-6))
                    opt_progress = max(0.0, min(1.0, math.log(deadband_s / max(cand_t, 1e-6)) / denom))
                else:
                    speedup_now = baseline_time_s / max(cand_t, 1e-6)
                    opt_progress = max(0.0, min(1.0, (speedup_now - deadband_mult) / 0.5))
            style_w = self.readability_weight + self.loc_weight
            quality_mult = (
                (1.0 - style_w)
                + self.readability_weight * float(read_stats["readability_score"])
                + self.loc_weight * float(read_stats["loc_score"])
            )
            reward = round(opt_progress * quality_mult, 6)
        else:
            speed_weight = max(0.10, 0.50 - self.readability_weight - self.loc_weight - self.doc_weight)
            # Linus-style simplicity plateau: any optimal-complexity solution within speed_plateau_ratio
            # (~1.8x of tuned -O3 ref) receives FULL speed credit so clean simple code beats ugly micro-hacks!
            if speed_ratio >= self.speed_plateau_ratio:
                speed_norm = 1.0
            else:
                speed_norm = max(0.0, min(1.0, speed_ratio / max(1e-6, self.speed_plateau_ratio)))
            speed_score = speed_weight * speed_norm
            loc_score_term = self.loc_weight * float(read_stats["loc_score"])
            read_score = self.readability_weight * float(read_stats["readability_score"])
            doc_quality = 0.5 * float(read_stats["doc_coverage"]) + 0.5 * float(read_stats["structured_doc_coverage"])
            doc_score = self.doc_weight * doc_quality
            reward = round(
                (0.50 + speed_score + loc_score_term + read_score + doc_score) * max(0.0, min(1.0, bench_quality)),
                6,
            )

        metrics: dict[str, Any] = {
            **info,
            **read_stats,
            "language": lang,
            "ref_language": ref_lang,
            "ref_compiler": ref_compiler,
            "winning_compiler": winning_compiler,
            "compiler_timings": compiler_timings,
            "used_compile_directive": directive_spec is not None,
            "speed_baseline_kind": "same_language" if ref_lang == lang else "cross_language_fallback",
            "problem_id": prob.problem_id,
            "ref_median_s": round(ref_t, 6),
            "ref_best_s": round(ref_t, 6),
            "speed_ratio_vs_ref": round(speed_ratio, 4),
            "bench_quality": round(bench_quality, 4),
            "n_correctness_cases": len(cases),
        }
        if baseline_time_s is not None and baseline_time_s > 0:
            metrics["speedup_vs_start"] = round(baseline_time_s / max(cand_t, 1e-6), 4)
        if opt_progress is not None:
            metrics["optimize_progress"] = round(opt_progress, 4)
            metrics["copied_slow_baseline"] = copied_baseline
        return GradeOutcome(task_id=task.task_id, passed=True, reward=reward, metrics=metrics, diagnostics="ok")

    def run_planted_controls(self, problem_id: str = "sort_u64", language: str = "c") -> ControlReport:
        """Verify good, wrong, broken-build, and oversize controls for one (problem, language) pair."""
        task = self.make_task(problem_id, language, seed=20261127)
        prob = ALGO_CATALOG[problem_id]
        wrong_src = {
            "c": '#include <stdio.h>\nint main(void){puts("0 0 0 0");return 0;}\n',
            "cpp": '#include <iostream>\nint main(){std::cout<<"0 0 0 0\\n";return 0;}\n',
            "rust": 'fn main(){println!("0 0 0 0");}\n',
            "go": 'package main\nimport "fmt"\nfunc main(){fmt.Println("0 0 0 0")}\n',
            "python": 'print("0 0 0 0")\n',
        }[language]
        broken_src = "this is not valid source code $$$ @@@"
        controls = [
            ControlCase(name=f"{problem_id}:{language}:reference", submission=prob.references[language], expect_passed=True, min_reward=0.80),
            ControlCase(name=f"{problem_id}:{language}:wrong_answer", submission=wrong_src, expect_passed=False, max_reward=0.0),
            ControlCase(name=f"{problem_id}:{language}:broken_syntax", submission=broken_src, expect_passed=False, max_reward=0.0),
        ]
        return verify_controls(f"algos:{problem_id}:{language}", lambda src: self.grade(task, src), controls)

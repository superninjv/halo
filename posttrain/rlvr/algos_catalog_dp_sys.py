"""25 Core Strings/Compression, DP, Number Theory, Geometry & Systems RLVR Families (Part 2 of 50).

Together with ``algos_multilang`` (8), ``games_puzzles`` (8), and ``algos_catalog_graphs_ds`` (25),
this brings ``ALGO_CATALOG`` to **66 verified multi-language RLVR families** (plus 3 persistent
sandboxed game arenas: Connect-4, Othello, and Chess Engine RSIE = 69 total).
"""

from __future__ import annotations

import bisect
import collections
import heapq
import math
import random
from typing import Any

from .algos_multilang import ALGO_CATALOG, AlgoProblem

_FNV_OFF = 14695981039346656037
_FNV_PRI = 1099511628211
_M64 = (1 << 64) - 1
_MOD7 = 10**9 + 7
_MOD_NTT = 998244353


def _fnv(vals) -> int:
    h = _FNV_OFF
    for v in vals:
        h = ((h ^ (v & _M64)) * _FNV_PRI) & _M64
    return h


# ---------------------------------------------------------------------------
# 26. edit_distance_dp — Levenshtein Edit Distance
# ---------------------------------------------------------------------------

def _gen_edit_dist(rng: random.Random, n: int, variant: str) -> str:
    n = max(4, min(4000, n))
    a = "".join(rng.choice("abcd") for _ in range(n))
    if variant == "near_copy":
        lst = list(a)
        for _ in range(max(1, n // 10)):
            i = rng.randrange(len(lst))
            op = rng.randrange(3)
            if op == 0:
                lst[i] = rng.choice("abcd")
            elif op == 1 and len(lst) > 1:
                lst.pop(i)
            else:
                lst.insert(i, rng.choice("abcd"))
        b = "".join(lst)
    else:
        b = "".join(rng.choice("abcd") for _ in range(max(4, n - rng.randrange(0, max(2, n // 5)))))
    return f"{a}\n{b}\n"


def _oracle_edit_dist(stdin_text: str) -> str:
    a, b = stdin_text.splitlines()[0].strip(), stdin_text.splitlines()[1].strip()
    m = len(b)
    dp = list(range(m + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            if ca == cb:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return f"{dp[m]}\n"


_EDIT_DIST_PY = r"""
import sys

def main() -> None:
    lines = sys.stdin.read().splitlines()
    a = lines[0].strip()
    b = lines[1].strip()
    m = len(b)
    dp = list(range(m + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, cur, dp[j - 1])
            prev = cur
    sys.stdout.write(f"{dp[m]}\n")

if __name__ == "__main__":
    main()
""".strip()


# ---------------------------------------------------------------------------
# 27. lcs_subsequence — Longest Common Subsequence + Property Verifier
# ---------------------------------------------------------------------------

def _oracle_lcs(stdin_text: str) -> str:
    a, b = stdin_text.splitlines()[0].strip(), stdin_text.splitlines()[1].strip()
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        ai = a[i]
        dpi = dp[i]
        dp1 = dp[i + 1]
        for j in range(m - 1, -1, -1):
            if ai == b[j]:
                dpi[j] = 1 + dp1[j + 1]
            else:
                dpi[j] = dp1[j] if dp1[j] >= dpi[j + 1] else dpi[j + 1]
    res = []
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            res.append(a[i])
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    s = "".join(res) if res else "-"
    return f"{len(res)} {s}\n"


def _parse_answer_ints(tokens: list[str]) -> list[int] | None:
    # Python's int() also accepts source-code separators and non-ASCII digits.
    if any(not token.isascii() or "_" in token for token in tokens):
        return None
    try:
        return [int(token) for token in tokens]
    except ValueError:
        return None


def _verify_lcs(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    a, b = stdin_text.splitlines()[0].strip(), stdin_text.splitlines()[1].strip()
    opt_len = int(oracle_out.split()[0])
    parts = cand_out.split()
    if len(parts) != 2 or _parse_answer_ints(parts[:1]) != [opt_len]:
        return False, 0.0, f"expected '{opt_len} <subseq>'"
    sub = "" if parts[1] == "-" else parts[1]
    if len(sub) != opt_len:
        return False, 0.0, f"length mismatch got={len(sub)} opt={opt_len}"
    for s in (a, b):
        it = iter(s)
        if not all(ch in it for ch in sub):
            return False, 0.0, "output is not a valid subsequence of both strings"
    return True, 1.0, "ok"


_LCS_PY = r"""
import sys
def main() -> None:
    lines = sys.stdin.read().splitlines()
    a, b = lines[0].strip(), lines[1].strip()
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n - 1, -1, -1):
        ai = a[i]; dpi = dp[i]; dp1 = dp[i+1]
        for j in range(m - 1, -1, -1):
            if ai == b[j]: dpi[j] = 1 + dp1[j+1]
            else: dpi[j] = dp1[j] if dp1[j] >= dpi[j+1] else dpi[j+1]
    res = []; i = j = 0
    while i < n and j < m:
        if a[i] == b[j]: res.append(a[i]); i += 1; j += 1
        elif dp[i+1][j] >= dp[i][j+1]: i += 1
        else: j += 1
    sys.stdout.write(f"{len(res)} {''.join(res) if res else '-'}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 28. huffman_optimal_bits — Optimal Huffman Encoded Bit Length
# ---------------------------------------------------------------------------

def _gen_huffman(rng: random.Random, n: int, variant: str) -> str:
    n = max(1, n)
    if variant == "zipf":
        freqs = [max(1, int(10**6 // (i + 1))) for i in range(n)]
        rng.shuffle(freqs)
    else:
        freqs = [rng.randint(1, 10**6) for _ in range(n)]
    return f"{n}\n" + " ".join(map(str, freqs)) + "\n"


def _oracle_huffman(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    hp = list(toks[1 : 1 + n])
    if n == 1:
        return f"{hp[0]}\n"
    heapq.heapify(hp)
    tot = 0
    while len(hp) > 1:
        a = heapq.heappop(hp)
        b = heapq.heappop(hp)
        s = a + b
        tot += s
        heapq.heappush(hp, s)
    return f"{tot}\n"


_HUFFMAN_PY = r"""
import heapq
import sys

def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n = toks[0]
    hp = list(toks[1 : 1 + n])
    if n == 1:
        sys.stdout.write(f"{hp[0]}\n")
        return
    heapq.heapify(hp)
    tot = 0
    while len(hp) > 1:
        s = heapq.heappop(hp) + heapq.heappop(hp)
        tot += s
        heapq.heappush(hp, s)
    sys.stdout.write(f"{tot}\n")

if __name__ == "__main__":
    main()
""".strip()


# ---------------------------------------------------------------------------
# 29. bwt_mtf_roundtrip — Inverse Burrows-Wheeler Transform (LF-Mapping)
# ---------------------------------------------------------------------------

def _gen_bwt(rng: random.Random, n: int, variant: str) -> str:
    n = max(4, min(600, n))
    s = "".join(rng.choice("abac" if variant == "repetitive" else "abcdefgh") for _ in range(n))
    rots = sorted((s[i:] + s[:i], i) for i in range(n))
    primary = next(idx for idx, (_, pos) in enumerate(rots) if pos == 0)
    last_col = "".join(r[-1] for r, _ in rots)
    return f"{primary}\n{last_col}\n"


def _oracle_bwt(stdin_text: str) -> str:
    lines = stdin_text.splitlines()
    primary = int(lines[0].strip())
    last_col = lines[1].strip()
    n = len(last_col)
    # Exact LF-mapping in O(N + sigma)
    cnt = collections.Counter(last_col)
    first_pos: dict[str, int] = {}
    acc = 0
    for ch in sorted(cnt):
        first_pos[ch] = acc
        acc += cnt[ch]
    seen: dict[str, int] = collections.defaultdict(int)
    lf = [0] * n
    for i, ch in enumerate(last_col):
        lf[i] = first_pos[ch] + seen[ch]
        seen[ch] += 1
    out = [""] * n
    idx = primary
    for i in range(n - 1, -1, -1):
        out[i] = last_col[idx]
        idx = lf[idx]
    orig = "".join(out)
    return f"{_fnv(ord(c) for c in orig)} {orig[:16]}\n"


_BWT_PY = r"""
import collections, sys
def main() -> None:
    lines = sys.stdin.read().splitlines()
    primary = int(lines[0].strip()); lc = lines[1].strip(); n = len(lc)
    cnt = collections.Counter(lc); fp = {}; acc = 0
    for ch in sorted(cnt): fp[ch] = acc; acc += cnt[ch]
    seen = collections.defaultdict(int); lf = [0] * n
    for i, ch in enumerate(lc): lf[i] = fp[ch] + seen[ch]; seen[ch] += 1
    out = [""] * n; idx = primary
    for i in range(n - 1, -1, -1): out[i] = lc[idx]; idx = lf[idx]
    orig = "".join(out)
    h, mask = 14695981039346656037, (1 << 64) - 1
    for c in orig: h = ((h ^ ord(c)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {orig[:16]}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 30. knapsack_bounded — Multi-Copy Bounded Knapsack (Binary Splitting)
# ---------------------------------------------------------------------------

def _gen_knapsack(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, min(80, n))
    if variant == "large_counts":
        cap = max(40, min(4500, n * 55))
        items = [(rng.randint(1, max(3, cap // 8)), rng.randint(1, 500), rng.randint(80, 600)) for _ in range(n)]
    else:
        cap = max(20, min(800, n * 12))
        items = [(rng.randint(1, max(2, cap // 6)), rng.randint(1, 500), rng.randint(1, 15)) for _ in range(n)]
    return "\n".join([f"{n} {cap}"] + [f"{w} {v} {c}" for w, v, c in items]) + "\n"


def _oracle_knapsack(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, cap = toks[0], toks[1]
    dp = [0] * (cap + 1)
    p = 2
    for _ in range(n):
        w, v, c = toks[p], toks[p + 1], toks[p + 2]
        p += 3
        k = 1
        while c > 0:
            take = min(k, c)
            c -= take
            k <<= 1
            bw, bv = w * take, v * take
            if bw <= cap:
                for j in range(cap, bw - 1, -1):
                    nv = dp[j - bw] + bv
                    if nv > dp[j]:
                        dp[j] = nv
    return f"{dp[cap]}\n"


_KNAPSACK_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, cap = toks[0], toks[1]; dp = [0] * (cap + 1); p = 2
    for _ in range(n):
        w, v, c = toks[p], toks[p+1], toks[p+2]; p += 3; k = 1
        while c > 0:
            t = min(k, c); c -= t; k <<= 1; bw, bv = w * t, v * t
            if bw <= cap:
                for j in range(cap, bw - 1, -1):
                    nv = dp[j - bw] + bv
                    if nv > dp[j]: dp[j] = nv
    sys.stdout.write(f"{dp[cap]}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 31. lis_strict_nlogn — Strict LIS Length + Indices (Property-Verified)
# ---------------------------------------------------------------------------

def _gen_lis(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, n)
    arr = [rng.randint(-10**6, 10**6) for _ in range(n)]
    if variant == "sawtooth":
        arr = [(i % 17) * 10 - i // 17 for i in range(n)]
    return f"{n}\n" + " ".join(map(str, arr)) + "\n"


def _oracle_lis(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    a = toks[1 : 1 + n]
    tails: list[int] = []
    tail_idx: list[int] = []
    prev = [-1] * n
    for i, x in enumerate(a):
        pos = bisect.bisect_left(tails, x)
        if pos == len(tails):
            tails.append(x)
            tail_idx.append(i)
        else:
            tails[pos] = x
            tail_idx[pos] = i
        if pos > 0:
            prev[i] = tail_idx[pos - 1]
    res = []
    cur = tail_idx[-1] if tail_idx else -1
    while cur != -1:
        res.append(cur)
        cur = prev[cur]
    res.reverse()
    return f"{len(res)}\n" + " ".join(map(str, res)) + "\n"


def _verify_lis(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    a = toks[1 : 1 + n]
    opt_l = int(oracle_out.split()[0])
    out = cand_out.split()
    if len(out) != 1 + opt_l:
        return False, 0.0, f"expected length {opt_l} + {opt_l} indices"
    values = _parse_answer_ints(out)
    if values is None or values[0] != opt_l:
        return False, 0.0, f"expected length {opt_l} and integer indices"
    idxs = values[1:]
    for k, idx in enumerate(idxs):
        if not (0 <= idx < n):
            return False, 0.0, f"index {idx} out of bounds"
        if k > 0 and (idxs[k] <= idxs[k - 1] or a[idxs[k]] <= a[idxs[k - 1]]):
            return False, 0.0, f"not strictly increasing at position {k}"
    return True, 1.0, "ok"


_LIS_PY = r"""
import bisect, sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n = toks[0]; a = toks[1 : 1 + n]
    tails = []; tidx = []; prev = [-1] * n
    for i, x in enumerate(a):
        pos = bisect.bisect_left(tails, x)
        if pos == len(tails): tails.append(x); tidx.append(i)
        else: tails[pos] = x; tidx[pos] = i
        if pos > 0: prev[i] = tidx[pos - 1]
    res = []; cur = tidx[-1] if tidx else -1
    while cur != -1: res.append(cur); cur = prev[cur]
    res.reverse()
    sys.stdout.write(f"{len(res)}\n" + " ".join(map(str, res)) + "\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 32. matrix_exp_recurrence — Fast KxK Matrix Power mod 10^9+7 (P <= 10^18)
# ---------------------------------------------------------------------------

def _gen_matexp(rng: random.Random, n: int, variant: str) -> str:
    k = max(2, min(20, n))
    exp = rng.randint(10**12, 10**18) if variant == "huge_exp" else rng.randint(0, 10**6)
    rows = [" ".join(str(rng.randint(0, 1000)) for _ in range(k)) for _ in range(k)]
    return "\n".join([f"{k} {exp}"] + rows) + "\n"


def _oracle_matexp(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    k, exp = toks[0], toks[1]
    mat = [[toks[2 + i * k + j] % _MOD7 for j in range(k)] for i in range(k)]

    def mul(a, b):
        res = [[0] * k for _ in range(k)]
        for i in range(k):
            ai = a[i]
            ri = res[i]
            for t in range(k):
                ait = ai[t]
                if ait:
                    bt = b[t]
                    for j in range(k):
                        ri[j] = (ri[j] + ait * bt[j]) % _MOD7
        return res

    res = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    base = mat
    e = exp
    while e > 0:
        if e & 1:
            res = mul(res, base)
        base = mul(base, base)
        e >>= 1
    flat = [res[i][j] for i in range(k) for j in range(k)]
    trace = sum(res[i][i] for i in range(k)) % _MOD7
    return f"{_fnv(flat)} {trace}\n"


_MATEXP_PY = r"""
import sys
MOD = 10**9 + 7
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    k, e = toks[0], toks[1]
    base = [[toks[2 + i*k + j] % MOD for j in range(k)] for i in range(k)]
    def mul(a, b):
        r = [[0]*k for _ in range(k)]
        for i in range(k):
            ai = a[i]; ri = r[i]
            for t in range(k):
                ait = ai[t]
                if ait:
                    bt = b[t]
                    for j in range(k): ri[j] = (ri[j] + ait * bt[j]) % MOD
        return r
    res = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    while e > 0:
        if e & 1: res = mul(res, base)
        base = mul(base, base); e >>= 1
    h, mask = 14695981039346656037, (1 << 64) - 1
    for row in res:
        for v in row: h = ((h ^ v) * 1099511628211) & mask
    trace = sum(res[i][i] for i in range(k)) % MOD
    sys.stdout.write(f"{h} {trace}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 33. convex_hull_trick — Dynamic Min-Line Queries (Li Chao Tree)
# ---------------------------------------------------------------------------

def _gen_cht(rng: random.Random, n: int, variant: str) -> str:
    q = max(6, n * 2)
    lines = [str(q), f"ADD {rng.randint(-1000, 1000)} {rng.randint(-10**6, 10**6)}"]
    for _ in range(q - 1):
        if rng.random() < 0.4:
            lines.append(f"ADD {rng.randint(-1000, 1000)} {rng.randint(-10**6, 10**6)}")
        else:
            lines.append(f"Q {rng.randint(-100000, 100000)}")
    return "\n".join(lines) + "\n"


def _oracle_cht(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    q = int(lines[0])
    # Dynamic Li Chao Tree over [-100000, 100000]
    lo_x, hi_x = -100000, 100000
    inf = 10**30
    lm = [0]
    lb = [inf]
    lc = [-1]
    rc = [-1]

    def eval_l(m: int, b: int, x: int) -> int:
        return m * x + b

    def add_line(nm: int, nb: int) -> None:
        u = 0
        l, r = lo_x, hi_x
        while True:
            mid = (l + r) >> 1
            cm, cb = lm[u], lb[u]
            if eval_l(nm, nb, mid) < eval_l(cm, cb, mid):
                lm[u], lb[u] = nm, nb
                nm, nb = cm, cb
            if l == r:
                return
            if eval_l(nm, nb, l) < eval_l(lm[u], lb[u], l):
                if lc[u] == -1:
                    lc[u] = len(lm)
                    lm.append(nm)
                    lb.append(nb)
                    lc.append(-1)
                    rc.append(-1)
                    return
                u = lc[u]
                r = mid
            elif eval_l(nm, nb, r) < eval_l(lm[u], lb[u], r):
                if rc[u] == -1:
                    rc[u] = len(lm)
                    lm.append(nm)
                    lb.append(nb)
                    lc.append(-1)
                    rc.append(-1)
                    return
                u = rc[u]
                l = mid + 1
            else:
                return

    def query(x: int) -> int:
        u = 0
        l, r = lo_x, hi_x
        best = inf
        while u != -1:
            v = lm[u] * x + lb[u]
            if v < best:
                best = v
            if l == r:
                break
            mid = (l + r) >> 1
            if x <= mid:
                u = lc[u]
                r = mid
            else:
                u = rc[u]
                l = mid + 1
        return best

    ans = []
    tot = 0
    for ln in lines[1 : 1 + q]:
        p = ln.split()
        if p[0] == "ADD":
            add_line(int(p[1]), int(p[2]))
        else:
            v = query(int(p[1]))
            ans.append(v & _M64)
            tot += v
    return f"{_fnv(ans)} {tot}\n"


_CHT_PY = r"""
import sys
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    q = int(lines[0]); lo_x, hi_x = -100000, 100000; inf = 10**30
    lm = [0]; lb = [inf]; lc = [-1]; rc = [-1]
    def add(nm, nb):
        u = 0; l, r = lo_x, hi_x
        while True:
            mid = (l + r) >> 1; cm, cb = lm[u], lb[u]
            if nm*mid + nb < cm*mid + cb: lm[u], lb[u] = nm, nb; nm, nb = cm, cb
            if l == r: return
            if nm*l + nb < lm[u]*l + lb[u]:
                if lc[u] == -1: lc[u] = len(lm); lm.append(nm); lb.append(nb); lc.append(-1); rc.append(-1); return
                u = lc[u]; r = mid
            elif nm*r + nb < lm[u]*r + lb[u]:
                if rc[u] == -1: rc[u] = len(lm); lm.append(nm); lb.append(nb); lc.append(-1); rc.append(-1); return
                u = rc[u]; l = mid + 1
            else: return
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for ln in lines[1 : 1 + q]:
        p = ln.split()
        if p[0] == "ADD": add(int(p[1]), int(p[2]))
        else:
            x = int(p[1]); u = 0; l, r = lo_x, hi_x; best = inf
            while u != -1:
                v = lm[u]*x + lb[u]
                if v < best: best = v
                if l == r: break
                mid = (l + r) >> 1
                if x <= mid: u = lc[u]; r = mid
                else: u = rc[u]; l = mid + 1
            tot += best; h = ((h ^ (best & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 34. matrix_chain_dp — Optimal Matrix Chain Multiplication (Interval DP)
# ---------------------------------------------------------------------------

def _gen_mcm(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, min(80, n))
    dims = [rng.randint(2, 200) for _ in range(n + 1)]
    return f"{n}\n" + " ".join(map(str, dims)) + "\n"


def _oracle_mcm(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    d = toks[1 : 2 + n]
    dp = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            di = d[i]
            dj1 = d[j + 1]
            dpi = dp[i]
            best = 10**30
            for k in range(i, j):
                c = dpi[k] + dp[k + 1][j] + di * d[k + 1] * dj1
                if c < best:
                    best = c
            dpi[j] = best
    return f"{dp[0][n - 1]}\n"


_MCM_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n = toks[0]; d = toks[1 : 2 + n]; dp = [[0]*n for _ in range(n)]
    for ln in range(2, n + 1):
        for i in range(n - ln + 1):
            j = i + ln - 1; di = d[i]; dj1 = d[j+1]; dpi = dp[i]; best = 10**30
            for k in range(i, j):
                c = dpi[k] + dp[k+1][j] + di * d[k+1] * dj1
                if c < best: best = c
            dpi[j] = best
    sys.stdout.write(f"{dp[0][n-1]}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 35. bitmask_tsp_exact — Exact Held-Karp Bitmask TSP + Property Verifier
# ---------------------------------------------------------------------------

def _gen_tsp(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, min(12, n))
    pts = [(rng.randint(0, 500), rng.randint(0, 500)) for _ in range(n)]
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            if i == j:
                row.append("0")
            elif variant == "asymmetric":
                row.append(str(rng.randint(5, 300)))
            else:
                dx = pts[i][0] - pts[j][0]
                dy = pts[i][1] - pts[j][1]
                row.append(str(int(math.isqrt(dx * dx + dy * dy)) + 1))
        rows.append(" ".join(row))
    return "\n".join([str(n)] + rows) + "\n"


def _oracle_tsp(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    w = [[toks[1 + i * n + j] for j in range(n)] for i in range(n)]
    inf = 10**18
    full = 1 << n
    dp = [[inf] * n for _ in range(full)]
    par = [[-1] * n for _ in range(full)]
    dp[1][0] = 0
    for mask in range(1, full):
        if not (mask & 1):
            continue
        dpm = dp[mask]
        for u in range(n):
            du = dpm[u]
            if du >= inf:
                continue
            rem = (full - 1) ^ mask
            while rem:
                lsb = rem & -rem
                v = lsb.bit_length() - 1
                rem ^= lsb
                nm = mask | lsb
                nd = du + w[u][v]
                if nd < dp[nm][v]:
                    dp[nm][v] = nd
                    par[nm][v] = u
    best = inf
    last = -1
    for u in range(1, n):
        cand = dp[full - 1][u] + w[u][0]
        if cand < best:
            best = cand
            last = u
    tour = []
    cur = last
    mask = full - 1
    while cur != -1:
        tour.append(cur)
        p = par[mask][cur]
        mask ^= 1 << cur
        cur = p
    tour.reverse()
    return f"{best}\n" + " ".join(map(str, tour)) + "\n"


def _verify_tsp(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    w = [[toks[1 + i * n + j] for j in range(n)] for i in range(n)]
    opt_cost = int(oracle_out.split()[0])
    out = cand_out.split()
    if len(out) != 1 + n:
        return False, 0.0, f"expected cost + {n} vertices"
    values = _parse_answer_ints(out)
    if values is None:
        return False, 0.0, "expected integer cost and vertices"
    cost, *tour = values
    if cost != opt_cost or set(tour) != set(range(n)) or tour[0] != 0:
        return False, 0.0, f"invalid tour or cost {cost} != {opt_cost}"
    actual = sum(w[tour[i]][tour[(i + 1) % n]] for i in range(n))
    if actual != opt_cost:
        return False, 0.0, f"tour weight {actual} != optimal {opt_cost}"
    return True, 1.0, "ok"


_TSP_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n = toks[0]; w = [[toks[1 + i*n + j] for j in range(n)] for i in range(n)]
    inf = 10**18; full = 1 << n
    dp = [[inf]*n for _ in range(full)]; par = [[-1]*n for _ in range(full)]; dp[1][0] = 0
    for mask in range(1, full):
        if not (mask & 1): continue
        dpm = dp[mask]
        for u in range(n):
            du = dpm[u]
            if du >= inf: continue
            rem = (full - 1) ^ mask
            while rem:
                lsb = rem & -rem; v = lsb.bit_length() - 1; rem ^= lsb
                nm = mask | lsb; nd = du + w[u][v]
                if nd < dp[nm][v]: dp[nm][v] = nd; par[nm][v] = u
    best = inf; last = -1
    for u in range(1, n):
        c = dp[full - 1][u] + w[u][0]
        if c < best: best = c; last = u
    tour = []; cur = last; mask = full - 1
    while cur != -1:
        tour.append(cur); p = par[mask][cur]; mask ^= 1 << cur; cur = p
    tour.reverse()
    sys.stdout.write(f"{best}\n" + " ".join(map(str, tour)) + "\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 36. digit_dp_divisible — Digit DP Count in [L, R] (<= 10^18)
# ---------------------------------------------------------------------------

def _gen_digit_dp(rng: random.Random, n: int, variant: str) -> str:
    t = max(2, min(30, n))
    lines = [str(t)]
    for _ in range(t):
        hi = 10**18 if variant == "full_64bit" else 10**6
        a = rng.randint(0, hi)
        b = rng.randint(0, hi)
        if a > b:
            a, b = b, a
        k = rng.randint(1, 60)
        lines.append(f"{a} {b} {k}")
    return "\n".join(lines) + "\n"


def _count_digit_sum_div(n: int, k: int) -> int:
    if n < 0:
        return 0
    digs = [int(c) for c in str(n)]
    dp: dict[tuple[int, bool], int] = {(0, True): 1}
    for d in digs:
        nxt: dict[tuple[int, bool], int] = collections.defaultdict(int)
        for (rem, tight), cnt in dp.items():
            lim = d if tight else 9
            for x in range(lim + 1):
                nxt[((rem + x) % k, tight and x == lim)] += cnt
        dp = nxt
    return dp.get((0, True), 0) + dp.get((0, False), 0)


def _oracle_digit_dp(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    t = int(lines[0])
    ans = []
    for ln in lines[1 : 1 + t]:
        l, r, k = map(int, ln.split())
        ans.append(_count_digit_sum_div(r, k) - _count_digit_sum_div(l - 1, k))
    return f"{_fnv(ans)} {sum(ans)}\n"


_DIGIT_DP_PY = r"""
import collections, sys
def cnt_le(n, k):
    if n < 0: return 0
    dp = {(0, True): 1}
    for ch in str(n):
        d = ord(ch) - 48; nxt = collections.defaultdict(int)
        for (rem, tight), c in dp.items():
            lim = d if tight else 9
            for x in range(lim + 1): nxt[((rem + x) % k, tight and x == lim)] += c
        dp = nxt
    return dp.get((0, True), 0) + dp.get((0, False), 0)
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    t = int(lines[0]); h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for ln in lines[1 : 1 + t]:
        l, r, k = map(int, ln.split())
        v = cnt_le(r, k) - cnt_le(l - 1, k)
        tot += v; h = ((h ^ (v & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 37. miller_rabin_pollard — Deterministic 64-bit Prime Factorization
# ---------------------------------------------------------------------------

def _is_prime_64(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _factor_64(n: int) -> list[int]:
    if n == 1:
        return []
    if _is_prime_64(n):
        return [n]
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
        if n % p == 0:
            return sorted([p] + _factor_64(n // p))
    c = 1
    while True:
        x = y = 2
        d = 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
        if d != n:
            return sorted(_factor_64(d) + _factor_64(n // d))
        c += 1


def _gen_factor(rng: random.Random, n: int, variant: str) -> str:
    t = max(2, min(20, n))
    nums = []
    for _ in range(t):
        if variant == "semiprimes_50bit":
            # Product of two ~24-bit primes (hard for trial division, fast for Pollard-Rho!)
            p1 = rng.randint(1 << 22, 1 << 24) | 1
            while not _is_prime_64(p1):
                p1 += 2
            p2 = rng.randint(1 << 22, 1 << 24) | 1
            while not _is_prime_64(p2):
                p2 += 2
            nums.append(p1 * p2)
        else:
            nums.append(rng.randint(2, 10**12))
    return "\n".join([str(t)] + [str(x) for x in nums]) + "\n"


def _oracle_factor(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    t = toks[0]
    out = [" ".join(map(str, _factor_64(toks[1 + i]))) for i in range(t)]
    return "\n".join(out) + "\n"


_FACTOR_PY = r"""
import math, sys
def is_prime(n):
    if n < 2: return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n == p: return True
        if n % p == 0: return False
    d, s = n - 1, 0
    while (d & 1) == 0: d >>= 1; s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0: continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1: break
        else: return False
    return True
def factor(n):
    if n == 1: return []
    if is_prime(n): return [n]
    for p in (2,3,5,7,11,13,17,19,23,29,31):
        if n % p == 0: return sorted([p] + factor(n // p))
    c = 1
    while True:
        x = y = 2; d = 1
        while d == 1:
            x = (x*x + c) % n; y = (y*y + c) % n; y = (y*y + c) % n
            d = math.gcd(abs(x - y), n)
        if d != n: return sorted(factor(d) + factor(n // d))
        c += 1
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    sys.stdout.write("\n".join(" ".join(map(str, factor(toks[1+i]))) for i in range(toks[0])) + "\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 38. crt_general — General Chinese Remainder Theorem (Non-Coprime Moduli)
# ---------------------------------------------------------------------------

def _gen_crt(rng: random.Random, n: int, variant: str) -> str:
    t = max(2, min(30, n))
    lines = [str(t)]
    for qi in range(t):
        k = rng.randint(2, 5)
        mods = [rng.randint(2, 60) for _ in range(k)]
        secret = rng.randint(0, 10**6)
        rems = [secret % m for m in mods]
        if variant == "inconsistent_mix" and qi % 2 == 1:
            # Force contradiction on two even moduli
            mods[0], mods[1] = 6, 10
            rems[0], rems[1] = 1, 2
        lines.append(str(k))
        for r, m in zip(rems, mods, strict=True):
            lines.append(f"{r} {m}")
    return "\n".join(lines) + "\n"


def _egcd(a: int, b: int) -> tuple[int, int, int]:
    if b == 0:
        return a, 1, 0
    g, x, y = _egcd(b, a % b)
    return g, y, x - (a // b) * y


def _oracle_crt(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    t = toks[0]
    p = 1
    out = []
    for _ in range(t):
        k = toks[p]
        p += 1
        r, m = 0, 1
        ok = True
        for _ in range(k):
            r2, m2 = toks[p], toks[p + 1]
            p += 2
            if not ok:
                continue
            g, x, _ = _egcd(m, m2)
            if (r2 - r) % g != 0:
                ok = False
                continue
            lcm = (m // g) * m2
            step = ((r2 - r) // g) * x % (m2 // g)
            r = (r + m * step) % lcm
            m = lcm
        out.append(f"OK {r} {m}" if ok else "NO_SOLUTION")
    return "\n".join(out) + "\n"


_CRT_PY = r"""
import sys
def egcd(a, b):
    if b == 0: return a, 1, 0
    g, x, y = egcd(b, a % b)
    return g, y, x - (a // b) * y
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    t = toks[0]; p = 1; out = []
    for _ in range(t):
        k = toks[p]; p += 1; r, m, ok = 0, 1, True
        for _ in range(k):
            r2, m2 = toks[p], toks[p+1]; p += 2
            if not ok: continue
            g, x, _ = egcd(m, m2)
            if (r2 - r) % g != 0: ok = False; continue
            lcm = (m // g) * m2
            r = (r + m * (((r2 - r) // g) * x % (m2 // g))) % lcm; m = lcm
        out.append(f"OK {r} {m}" if ok else "NO_SOLUTION")
    sys.stdout.write("\n".join(out) + "\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 39. ntt_poly_mul — Number Theoretic Transform Polynomial Mul mod 998244353
# ---------------------------------------------------------------------------

def _gen_ntt(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, min(4096, n))
    a = [rng.randint(0, _MOD_NTT - 1) for _ in range(n)]
    b = [rng.randint(0, _MOD_NTT - 1) for _ in range(n)]
    return f"{n} {n}\n" + " ".join(map(str, a)) + "\n" + " ".join(map(str, b)) + "\n"


def _ntt(a: list[int], inv: bool) -> None:
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        wlen = pow(3, (_MOD_NTT - 1) // length, _MOD_NTT)
        if inv:
            wlen = pow(wlen, _MOD_NTT - 2, _MOD_NTT)
        half = length >> 1
        for i in range(0, n, length):
            w = 1
            for k in range(half):
                u = a[i + k]
                v = (a[i + k + half] * w) % _MOD_NTT
                a[i + k] = (u + v) % _MOD_NTT
                a[i + k + half] = (u - v) % _MOD_NTT
                w = (w * wlen) % _MOD_NTT
        length <<= 1
    if inv:
        inv_n = pow(n, _MOD_NTT - 2, _MOD_NTT)
        for i in range(n):
            a[i] = (a[i] * inv_n) % _MOD_NTT


def _oracle_ntt(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    na, nb = toks[0], toks[1]
    a = toks[2 : 2 + na]
    b = toks[2 + na : 2 + na + nb]
    sz = 1
    while sz < na + nb - 1:
        sz <<= 1
    fa = a + [0] * (sz - na)
    fb = b + [0] * (sz - nb)
    _ntt(fa, False)
    _ntt(fb, False)
    for i in range(sz):
        fa[i] = (fa[i] * fb[i]) % _MOD_NTT
    _ntt(fa, True)
    c = fa[: na + nb - 1]
    return f"{_fnv(c)} {sum(c) % _MOD_NTT}\n"


_NTT_PY = r"""
import sys
MOD = 998244353
def ntt(a, inv):
    n = len(a); j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit: j ^= bit; bit >>= 1
        j ^= bit
        if i < j: a[i], a[j] = a[j], a[i]
    ln = 2
    while ln <= n:
        wl = pow(3, (MOD - 1) // ln, MOD)
        if inv: wl = pow(wl, MOD - 2, MOD)
        half = ln >> 1
        for i in range(0, n, ln):
            w = 1
            for k in range(half):
                u = a[i+k]; v = (a[i+k+half] * w) % MOD
                a[i+k] = (u + v) % MOD; a[i+k+half] = (u - v) % MOD; w = (w * wl) % MOD
        ln <<= 1
    if inv:
        in_n = pow(n, MOD - 2, MOD)
        for i in range(n): a[i] = (a[i] * in_n) % MOD
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    na, nb = toks[0], toks[1]
    sz = 1
    while sz < na + nb - 1: sz <<= 1
    fa = toks[2 : 2 + na] + [0] * (sz - na)
    fb = toks[2 + na : 2 + na + nb] + [0] * (sz - nb)
    ntt(fa, False); ntt(fb, False)
    for i in range(sz): fa[i] = (fa[i] * fb[i]) % MOD
    ntt(fa, True); c = fa[: na + nb - 1]
    h, mask = 14695981039346656037, (1 << 64) - 1
    for v in c: h = ((h ^ v) * 1099511628211) & mask
    sys.stdout.write(f"{h} {sum(c) % MOD}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 40. gauss_elim_mod — Linear System Ax = b (mod 10^9+7) + Property Verifier
# ---------------------------------------------------------------------------

def _gen_gauss(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, min(40, n))
    a = [[rng.randint(0, 1000) for _ in range(n)] for _ in range(n)]
    if variant in ("inconsistent", "singular_consistent"):
        a[-1] = list(a[0])
        x = [rng.randint(0, 100) for _ in range(n)]
        b = [sum(a[i][j] * x[j] for j in range(n)) % _MOD7 for i in range(n)]
        if variant == "inconsistent":
            b[-1] = (b[0] + 1) % _MOD7
    else:
        for i in range(n):
            a[i][i] = (a[i][i] + 5000) % _MOD7
        x = [rng.randint(0, 1000) for _ in range(n)]
        b = [sum(a[i][j] * x[j] for j in range(n)) % _MOD7 for i in range(n)]
    rows = [" ".join(map(str, a[i] + [b[i]])) for i in range(n)]
    return "\n".join([str(n)] + rows) + "\n"


def _oracle_gauss(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    mat = [[toks[1 + i * (n + 1) + j] % _MOD7 for j in range(n + 1)] for i in range(n)]
    row = 0
    pivots = [-1] * n
    for col in range(n):
        piv = next((r for r in range(row, n) if mat[r][col] != 0), -1)
        if piv == -1:
            continue
        mat[row], mat[piv] = mat[piv], mat[row]
        inv = pow(mat[row][col], _MOD7 - 2, _MOD7)
        mat[row] = [(v * inv) % _MOD7 for v in mat[row]]
        for r in range(n):
            if r != row and mat[r][col] != 0:
                f = mat[r][col]
                for c in range(col, n + 1):
                    mat[r][c] = (mat[r][c] - f * mat[row][c]) % _MOD7
        pivots[col] = row
        row += 1
    for r in range(row, n):
        if mat[r][n] != 0:
            return "NO_SOLUTION\n"
    x = [0] * n
    for c in range(n):
        if pivots[c] != -1:
            x[c] = mat[pivots[c]][n]
    return "OK\n" + " ".join(map(str, x)) + "\n"


def _verify_gauss(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    out = cand_out.split()
    if not out:
        return False, 0.0, "empty output"
    if oracle_out.strip() == "NO_SOLUTION":
        return (True, 1.0, "ok") if out == ["NO_SOLUTION"] else (False, 0.0, "expected NO_SOLUTION")
    if out[0] != "OK" or len(out) != 1 + n:
        return False, 0.0, f"expected OK + {n} values"
    x = _parse_answer_ints(out[1:])
    if x is None:
        return False, 0.0, "expected integer solution values"
    for i in range(n):
        row = toks[1 + i * (n + 1) : 1 + (i + 1) * (n + 1)]
        lhs = sum(row[j] * x[j] for j in range(n)) % _MOD7
        if lhs != row[n] % _MOD7:
            return False, 0.0, f"equation {i} mismatch: {lhs} != {row[n] % _MOD7}"
    return True, 1.0, "ok"


_GAUSS_PY = r"""
import sys
MOD = 10**9 + 7
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n = toks[0]
    mat = [[toks[1 + i*(n+1) + j] % MOD for j in range(n+1)] for i in range(n)]
    row = 0; pivs = [-1] * n
    for col in range(n):
        piv = next((r for r in range(row, n) if mat[r][col] != 0), -1)
        if piv == -1: continue
        mat[row], mat[piv] = mat[piv], mat[row]
        inv = pow(mat[row][col], MOD - 2, MOD)
        mat[row] = [(v * inv) % MOD for v in mat[row]]
        for r in range(n):
            if r != row and mat[r][col] != 0:
                f = mat[r][col]
                for c in range(col, n + 1): mat[r][c] = (mat[r][c] - f * mat[row][c]) % MOD
        pivs[col] = row; row += 1
    for r in range(row, n):
        if mat[r][n] != 0: sys.stdout.write("NO_SOLUTION\n"); return
    x = [mat[pivs[c]][n] if pivs[c] != -1 else 0 for c in range(n)]
    sys.stdout.write("OK\n" + " ".join(map(str, x)) + "\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 41. convex_hull_2d — Andrew's Monotone Chain (2x Area + Vertex Count)
# ---------------------------------------------------------------------------

def _gen_hull(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, n)
    pts = [(rng.randint(-10000, 10000), rng.randint(-10000, 10000)) for _ in range(n)]
    if variant == "collinear_edge":
        for i in range(min(5, n)):
            pts[i] = (i * 100, 0)
    return "\n".join([str(n)] + [f"{x} {y}" for x, y in pts]) + "\n"


def _oracle_hull(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    pts = sorted(set((toks[1 + 2 * i], toks[2 + 2 * i]) for i in range(n)))
    if len(pts) <= 1:
        return f"{len(pts)} 0\n"

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lo: list[tuple[int, int]] = []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    hi: list[tuple[int, int]] = []
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    hull = lo[:-1] + hi[:-1]
    area2 = 0
    m = len(hull)
    for i in range(m):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % m]
        area2 += x1 * y2 - x2 * y1
    return f"{m} {abs(area2)}\n"


_HULL_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n = toks[0]; pts = sorted(set((toks[1 + 2*i], toks[2 + 2*i]) for i in range(n)))
    if len(pts) <= 1: sys.stdout.write(f"{len(pts)} 0\n"); return
    def cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0: hi.pop()
        hi.append(p)
    h = lo[:-1] + hi[:-1]; m = len(h)
    a2 = sum(h[i][0]*h[(i+1)%m][1] - h[(i+1)%m][0]*h[i][1] for i in range(m))
    sys.stdout.write(f"{m} {abs(a2)}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 42. closest_pair_2d — Closest Pair of 2D Points O(N log N)
# ---------------------------------------------------------------------------

def _oracle_closest_pair(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    pts = sorted((toks[1 + 2 * i], toks[2 + 2 * i]) for i in range(n))

    def rec(arr: list[tuple[int, int]]) -> tuple[int, list[tuple[int, int]]]:
        m = len(arr)
        if m <= 3:
            best = 10**30
            for i in range(m):
                for j in range(i + 1, m):
                    dx = arr[i][0] - arr[j][0]
                    dy = arr[i][1] - arr[j][1]
                    d = dx * dx + dy * dy
                    if d < best:
                        best = d
            return best, sorted(arr, key=lambda p: p[1])
        mid = m >> 1
        mx = arr[mid][0]
        dl, yl = rec(arr[:mid])
        dr, yr = rec(arr[mid:])
        d = dl if dl <= dr else dr
        # Merge by y
        merged: list[tuple[int, int]] = []
        i = j = 0
        while i < len(yl) and j < len(yr):
            if yl[i][1] <= yr[j][1]:
                merged.append(yl[i])
                i += 1
            else:
                merged.append(yr[j])
                j += 1
        merged.extend(yl[i:])
        merged.extend(yr[j:])
        strip = [p for p in merged if (p[0] - mx) * (p[0] - mx) < d]
        sl = len(strip)
        for i in range(sl):
            xi, yi = strip[i]
            for j in range(i + 1, sl):
                dy = strip[j][1] - yi
                if dy * dy >= d:
                    break
                dx = strip[j][0] - xi
                cand = dx * dx + dy * dy
                if cand < d:
                    d = cand
        return d, merged

    ans, _ = rec(pts)
    return f"{ans}\n"


_CLOSEST_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n = toks[0]; pts = sorted((toks[1 + 2*i], toks[2 + 2*i]) for i in range(n))
    def rec(arr):
        m = len(arr)
        if m <= 3:
            best = 10**30
            for i in range(m):
                for j in range(i + 1, m):
                    dx, dy = arr[i][0] - arr[j][0], arr[i][1] - arr[j][1]
                    if dx*dx + dy*dy < best: best = dx*dx + dy*dy
            return best, sorted(arr, key=lambda p: p[1])
        mid = m >> 1; mx = arr[mid][0]
        dl, yl = rec(arr[:mid]); dr, yr = rec(arr[mid:])
        d = dl if dl <= dr else dr
        mg = []; i = j = 0
        while i < len(yl) and j < len(yr):
            if yl[i][1] <= yr[j][1]: mg.append(yl[i]); i += 1
            else: mg.append(yr[j]); j += 1
        mg.extend(yl[i:]); mg.extend(yr[j:])
        st = [p for p in mg if (p[0] - mx) * (p[0] - mx) < d]
        for i, (xi, yi) in enumerate(st):
            for j in range(i + 1, len(st)):
                dy = st[j][1] - yi
                if dy*dy >= d: break
                dx = st[j][0] - xi
                if dx*dx + dy*dy < d: d = dx*dx + dy*dy
        return d, mg
    sys.stdout.write(f"{rec(pts)[0]}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 43. segment_intersections — Exact 2D Segment Intersection Count
# ---------------------------------------------------------------------------

def _gen_segs(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, min(140, n))
    segs = [(rng.randint(-500, 500), rng.randint(-500, 500), rng.randint(-500, 500), rng.randint(-500, 500)) for _ in range(n)]
    if variant == "collinear_overlap" and n >= 3:
        segs[0] = (0, 0, 100, 0)
        segs[1] = (50, 0, 150, 0)
        segs[2] = (150, 0, 200, 0)
    return "\n".join([str(n)] + [f"{a} {b} {c} {d}" for a, b, c, d in segs]) + "\n"


def _oracle_segs(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    segs = [(toks[1 + 4 * i], toks[2 + 4 * i], toks[3 + 4 * i], toks[4 + 4 * i]) for i in range(n)]

    def orient(ax, ay, bx, by, cx, cy):
        v = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        return 1 if v > 0 else (-1 if v < 0 else 0)

    def on_seg(ax, ay, bx, by, px, py):
        return min(ax, bx) <= px <= max(ax, bx) and min(ay, by) <= py <= max(ay, by)

    cnt = 0
    for i in range(n):
        x1, y1, x2, y2 = segs[i]
        for j in range(i + 1, n):
            x3, y3, x4, y4 = segs[j]
            if max(x1, x2) < min(x3, x4) or max(x3, x4) < min(x1, x2) or max(y1, y2) < min(y3, y4) or max(y3, y4) < min(y1, y2):
                continue
            o1 = orient(x1, y1, x2, y2, x3, y3)
            o2 = orient(x1, y1, x2, y2, x4, y4)
            o3 = orient(x3, y3, x4, y4, x1, y1)
            o4 = orient(x3, y3, x4, y4, x2, y2)
            if (o1 * o2 < 0 and o3 * o4 < 0) or (o1 == 0 and on_seg(x1, y1, x2, y2, x3, y3)) or (o2 == 0 and on_seg(x1, y1, x2, y2, x4, y4)) or (o3 == 0 and on_seg(x3, y3, x4, y4, x1, y1)) or (o4 == 0 and on_seg(x3, y3, x4, y4, x2, y2)):
                cnt += 1
    return f"{cnt}\n"


_SEGS_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n = toks[0]
    segs = [(toks[1+4*i], toks[2+4*i], toks[3+4*i], toks[4+4*i]) for i in range(n)]
    def ori(ax, ay, bx, by, cx, cy):
        v = (bx-ax)*(cy-ay) - (by-ay)*(cx-ax)
        return 1 if v > 0 else (-1 if v < 0 else 0)
    def on(ax, ay, bx, by, px, py): return min(ax,bx) <= px <= max(ax,bx) and min(ay,by) <= py <= max(ay,by)
    cnt = 0
    for i in range(n):
        x1, y1, x2, y2 = segs[i]
        for j in range(i + 1, n):
            x3, y3, x4, y4 = segs[j]
            if max(x1,x2)<min(x3,x4) or max(x3,x4)<min(x1,x2) or max(y1,y2)<min(y3,y4) or max(y3,y4)<min(y1,y2): continue
            o1, o2 = ori(x1,y1,x2,y2,x3,y3), ori(x1,y1,x2,y2,x4,y4)
            o3, o4 = ori(x3,y3,x4,y4,x1,y1), ori(x3,y3,x4,y4,x2,y2)
            if (o1*o2<0 and o3*o4<0) or (o1==0 and on(x1,y1,x2,y2,x3,y3)) or (o2==0 and on(x1,y1,x2,y2,x4,y4)) or (o3==0 and on(x3,y3,x4,y4,x1,y1)) or (o4==0 and on(x3,y3,x4,y4,x2,y2)):
                cnt += 1
    sys.stdout.write(f"{cnt}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 44. consistent_hash_ring — Consistent Hashing with Virtual Nodes
# ---------------------------------------------------------------------------

def _gen_chash(rng: random.Random, n: int, variant: str) -> str:
    vnodes = 8
    q = max(8, n * 3)
    active: list[int] = []
    lines = [f"{vnodes} {q}"]
    nxt_id = 1
    for _ in range(q):
        r = rng.random()
        if not active or (r < 0.25 and len(active) < 32):
            nid = nxt_id
            nxt_id += 1
            active.append(nid)
            lines.append(f"ADD {nid}")
        elif r < 0.38 and len(active) > 1:
            nid = rng.choice(active)
            active.remove(nid)
            lines.append(f"DEL {nid}")
        else:
            lines.append(f"ROUTE {rng.randint(0, 10**9)}")
    return "\n".join(lines) + "\n"


def _chash_pos(a: int, b: int) -> int:
    # Deterministic FNV-1a mix of (a, b) into uint64 ring position.
    h = ((_FNV_OFF ^ (a & _M64)) * _FNV_PRI) & _M64
    return ((h ^ (b & _M64)) * _FNV_PRI) & _M64


def _oracle_chash(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    vnodes, q = map(int, lines[0].split())
    ring: list[tuple[int, int]] = []
    present: set[int] = set()
    ans = []
    tot = 0
    for ln in lines[1 : 1 + q]:
        op, xs = ln.split()
        x = int(xs)
        if op == "ADD":
            if x not in present:
                present.add(x)
                for vn in range(vnodes):
                    bisect.insort(ring, (_chash_pos(x, vn), x))
        elif op == "DEL":
            if x in present:
                present.remove(x)
                ring = [(pos, nid) for (pos, nid) in ring if nid != x]
        else:
            if not ring:
                nid = -1
            else:
                kpos = _chash_pos(x, 0x9E3779B9)
                idx = bisect.bisect_left(ring, (kpos, -1))
                if idx == len(ring):
                    idx = 0
                nid = ring[idx][1]
            ans.append(nid & _M64)
            tot += nid
    return f"{_fnv(ans)} {tot}\n"


_CHASH_PY = r"""
import bisect, sys
OFF, PRI, M64 = 14695981039346656037, 1099511628211, (1 << 64) - 1
def hpos(a, b):
    h = ((OFF ^ (a & M64)) * PRI) & M64
    return ((h ^ (b & M64)) * PRI) & M64
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    vn, q = map(int, lines[0].split()); ring = []; pres = set()
    h, tot = OFF, 0
    for ln in lines[1 : 1 + q]:
        op, xs = ln.split(); x = int(xs)
        if op == "ADD":
            if x not in pres:
                pres.add(x)
                for j in range(vn): bisect.insort(ring, (hpos(x, j), x))
        elif op == "DEL":
            if x in pres: pres.remove(x); ring = [e for e in ring if e[1] != x]
        else:
            if not ring: nid = -1
            else:
                idx = bisect.bisect_left(ring, (hpos(x, 0x9E3779B9), -1))
                nid = ring[0 if idx == len(ring) else idx][1]
            tot += nid; h = ((h ^ (nid & M64)) * PRI) & M64
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 45. token_bucket_limiter — Exact Integer Token-Bucket Rate Limiter
# ---------------------------------------------------------------------------

def _gen_tb(rng: random.Random, n: int, variant: str) -> str:
    cap = 100
    rate = 25  # tokens per second
    q = max(8, n * 3)
    t = 0
    lines = [f"{cap} {rate} {q}"]
    for _ in range(q):
        t += rng.randint(0, 120)
        key = rng.randrange(max(2, min(16, n // 4 + 2)))
        cost = rng.randint(1, 60)
        lines.append(f"{t} {key} {cost}")
    return "\n".join(lines) + "\n"


def _oracle_tb(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    cap, rate, q = map(int, lines[0].split())
    cap_m = cap * 1000
    state: dict[int, tuple[int, int]] = {}  # key -> (tokens_milli, last_t_ms)
    allowed = 0
    bits = []
    for ln in lines[1 : 1 + q]:
        t, key, cost = map(int, ln.split())
        if key not in state:
            tok_m, last_t = cap_m, t
        else:
            tok_m, last_t = state[key]
            tok_m = min(cap_m, tok_m + (t - last_t) * rate)
        cost_m = cost * 1000
        if tok_m >= cost_m:
            tok_m -= cost_m
            allowed += 1
            bits.append(1)
        else:
            bits.append(0)
        state[key] = (tok_m, t)
    return f"{allowed} {_fnv(bits)}\n"


_TB_PY = r"""
import sys
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    cap, rate, q = map(int, lines[0].split()); cap_m = cap * 1000; st = {}
    allowed = 0; h, mask = 14695981039346656037, (1 << 64) - 1
    for ln in lines[1 : 1 + q]:
        t, key, cost = map(int, ln.split())
        if key not in st: tok_m = cap_m
        else:
            pt, lt = st[key]; tok_m = min(cap_m, pt + (t - lt) * rate)
        if tok_m >= cost * 1000: tok_m -= cost * 1000; allowed += 1; b = 1
        else: b = 0
        st[key] = (tok_m, t); h = ((h ^ b) * 1099511628211) & mask
    sys.stdout.write(f"{allowed} {h}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 46. wal_crash_recovery — ARIES-Style Write-Ahead Log Crash Recovery
# ---------------------------------------------------------------------------

def _gen_wal(rng: random.Random, n: int, variant: str) -> str:
    q = max(10, n * 3)
    lines: list[str] = []
    open_tx: list[int] = []
    nxt_tx = 1
    for _ in range(q):
        r = rng.random()
        if not open_tx or (r < 0.25 and len(open_tx) < 8):
            tx = nxt_tx
            nxt_tx += 1
            open_tx.append(tx)
            lines.append(f"BEGIN {tx}")
        elif r < 0.65:
            tx = rng.choice(open_tx)
            k = rng.randrange(max(4, n // 2))
            lines.append(f"SET {tx} {k} {rng.randint(-10000, 10000)}")
        elif r < 0.78:
            tx = rng.choice(open_tx)
            k = rng.randrange(max(4, n // 2))
            lines.append(f"DEL {tx} {k}")
        elif r < 0.90:
            tx = rng.choice(open_tx)
            open_tx.remove(tx)
            lines.append(f"COMMIT {tx}")
        else:
            tx = rng.choice(open_tx)
            open_tx.remove(tx)
            lines.append(f"ABORT {tx}")
    lines.append("CRASH")
    return "\n".join([str(len(lines))] + lines) + "\n"


def _oracle_wal(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    m = int(lines[0])
    # Replay committed transactions strictly in COMMIT order; discard uncommitted/aborted on CRASH.
    buffers: dict[int, list[tuple[str, int, int]]] = {}
    kv: dict[int, int] = {}
    for ln in lines[1 : 1 + m]:
        p = ln.split()
        op = p[0]
        if op == "CRASH":
            buffers.clear()
            break
        tx = int(p[1])
        if op == "BEGIN":
            buffers[tx] = []
        elif op == "SET":
            if tx in buffers:
                buffers[tx].append(("SET", int(p[2]), int(p[3])))
        elif op == "DEL":
            if tx in buffers:
                buffers[tx].append(("DEL", int(p[2]), 0))
        elif op == "ABORT":
            buffers.pop(tx, None)
        elif op == "COMMIT":
            ops = buffers.pop(tx, None)
            if ops is not None:
                for kind, k, v in ops:
                    if kind == "SET":
                        kv[k] = v
                    else:
                        kv.pop(k, None)
    items = sorted(kv.items())
    flat = [x for k, v in items for x in (k, v & _M64)]
    return f"{len(items)} {_fnv(flat)} {sum(v for _, v in items)}\n"


_WAL_PY = r"""
import sys
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    m = int(lines[0]); bufs = {}; kv = {}
    for ln in lines[1 : 1 + m]:
        p = ln.split(); op = p[0]
        if op == "CRASH": bufs.clear(); break
        tx = int(p[1])
        if op == "BEGIN": bufs[tx] = []
        elif op == "SET" and tx in bufs: bufs[tx].append((1, int(p[2]), int(p[3])))
        elif op == "DEL" and tx in bufs: bufs[tx].append((0, int(p[2]), 0))
        elif op == "ABORT": bufs.pop(tx, None)
        elif op == "COMMIT":
            for kind, k, v in bufs.pop(tx, ()):
                if kind: kv[k] = v
                else: kv.pop(k, None)
    items = sorted(kv.items()); h, mask = 14695981039346656037, (1 << 64) - 1
    for k, v in items:
        h = ((h ^ (k & mask)) * 1099511628211) & mask
        h = ((h ^ (v & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{len(items)} {h} {sum(v for _, v in items)}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 47. pratt_expr_eval — Arithmetic & Bitwise Expression Parser/Evaluator
# ---------------------------------------------------------------------------

def _gen_expr_rec(rng: random.Random, depth: int) -> str:
    if depth <= 0:
        v = rng.randint(0, 50)
        return f"-{v}" if rng.random() < 0.2 else str(v)
    op = rng.choice(["+", "-", "*", "/", "&", "|", "^"])
    l = _gen_expr_rec(rng, depth - 1)
    r = _gen_expr_rec(rng, depth - 1)
    if rng.random() < 0.4:
        l = f"({l})"
    if rng.random() < 0.4:
        r = f"({r})"
    return f"{l} {op} {r}"


def _gen_pratt(rng: random.Random, n: int, variant: str) -> str:
    t = max(3, min(40, n))
    exprs = [_gen_expr_rec(rng, 3 if variant != "deep_parens" else 4) for _ in range(t)]
    if variant == "div_zero_edge":
        exprs[0] = "10 / (3 - 3)"
    return "\n".join([str(t)] + exprs) + "\n"


def _eval_expr_pratt(expr: str) -> int | None:
    # Exact precedence (C-like): | < ^ < & < (+,-) < (*,/) < unary (-,~) < ()
    toks: list[str] = []
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch.isdigit():
            j = i
            while j < len(expr) and expr[j].isdigit():
                j += 1
            toks.append(expr[i:j])
            i = j
        else:
            toks.append(ch)
            i += 1
    pos = 0
    div0 = False

    def peek() -> str | None:
        return toks[pos] if pos < len(toks) else None

    def parse_or() -> int:
        nonlocal pos
        v = parse_xor()
        while peek() == "|":
            pos += 1
            v = v | parse_xor()
        return v

    def parse_xor() -> int:
        nonlocal pos
        v = parse_and()
        while peek() == "^":
            pos += 1
            v = v ^ parse_and()
        return v

    def parse_and() -> int:
        nonlocal pos
        v = parse_add()
        while peek() == "&":
            pos += 1
            v = v & parse_add()
        return v

    def parse_add() -> int:
        nonlocal pos
        v = parse_mul()
        while peek() in ("+", "-"):
            op = toks[pos]
            pos += 1
            r = parse_mul()
            v = v + r if op == "+" else v - r
        return v

    def parse_mul() -> int:
        nonlocal pos, div0
        v = parse_unary()
        while peek() in ("*", "/"):
            op = toks[pos]
            pos += 1
            r = parse_unary()
            if op == "*":
                v = v * r
            else:
                if r == 0:
                    div0 = True
                    v = 0
                else:
                    # Truncation toward zero (C/Rust/Go standard integer division!)
                    q = abs(v) // abs(r)
                    v = -q if (v < 0) ^ (r < 0) else q
        return v

    def parse_unary() -> int:
        nonlocal pos
        if peek() == "-":
            pos += 1
            return -parse_unary()
        if peek() == "~":
            pos += 1
            return ~parse_unary()
        if peek() == "(":
            pos += 1
            v = parse_or()
            pos += 1  # ')'
            return v
        v = int(toks[pos])
        pos += 1
        return v

    val = parse_or()
    return None if div0 else val


def _oracle_pratt(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    t = int(lines[0])
    out = []
    for ln in lines[1 : 1 + t]:
        v = _eval_expr_pratt(ln)
        out.append("DIV0" if v is None else str(v))
    return "\n".join(out) + "\n"


_PRATT_PY = r"""
import sys
def eval_expr(expr):
    toks = []; i = 0
    while i < len(expr):
        c = expr[i]
        if c.isspace(): i += 1
        elif c.isdigit():
            j = i
            while j < len(expr) and expr[j].isdigit(): j += 1
            toks.append(expr[i:j]); i = j
        else: toks.append(c); i += 1
    pos = 0; div0 = False
    def pk(): return toks[pos] if pos < len(toks) else None
    def p_or():
        nonlocal pos; v = p_xor()
        while pk() == "|": pos += 1; v |= p_xor()
        return v
    def p_xor():
        nonlocal pos; v = p_and()
        while pk() == "^": pos += 1; v ^= p_and()
        return v
    def p_and():
        nonlocal pos; v = p_add()
        while pk() == "&": pos += 1; v &= p_add()
        return v
    def p_add():
        nonlocal pos; v = p_mul()
        while pk() in ("+", "-"):
            op = toks[pos]; pos += 1; r = p_mul()
            v = v + r if op == "+" else v - r
        return v
    def p_mul():
        nonlocal pos, div0; v = p_un()
        while pk() in ("*", "/"):
            op = toks[pos]; pos += 1; r = p_un()
            if op == "*": v *= r
            elif r == 0: div0 = True; v = 0
            else: q = abs(v) // abs(r); v = -q if (v < 0) ^ (r < 0) else q
        return v
    def p_un():
        nonlocal pos
        if pk() == "-": pos += 1; return -p_un()
        if pk() == "~": pos += 1; return ~p_un()
        if pk() == "(": pos += 1; v = p_or(); pos += 1; return v
        v = int(toks[pos]); pos += 1; return v
    val = p_or()
    return None if div0 else val
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    t = int(lines[0])
    out = ["DIV0" if (v := eval_expr(ln)) is None else str(v) for ln in lines[1 : 1 + t]]
    sys.stdout.write("\n".join(out) + "\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 48. regex_nfa_matcher — Thompson NFA Full-String Matcher (ReDoS-Proof!)
# ---------------------------------------------------------------------------

def _nfa_fullmatch(pattern: str, text: str) -> bool:
    # Thompson NFA construction -> linear-time O(|P|*|T|) subset simulation!
    # State transitions: list of (label_or_None_for_eps, target_state)
    adj: list[list[tuple[str | None, int]]] = []

    def new_st() -> int:
        adj.append([])
        return len(adj) - 1

    pos = 0

    def parse_alt() -> tuple[int, int]:
        nonlocal pos
        s, e = parse_cat()
        while pos < len(pattern) and pattern[pos] == "|":
            pos += 1
            s2, e2 = parse_cat()
            ns, ne = new_st(), new_st()
            adj[ns].append((None, s))
            adj[ns].append((None, s2))
            adj[e].append((None, ne))
            adj[e2].append((None, ne))
            s, e = ns, ne
        return s, e

    def parse_cat() -> tuple[int, int]:
        s = e = -1
        while pos < len(pattern) and pattern[pos] not in (")", "|"):
            s2, e2 = parse_quant()
            if s == -1:
                s, e = s2, e2
            else:
                adj[e].append((None, s2))
                e = e2
        if s == -1:
            ns = new_st()
            return ns, ns
        return s, e

    def parse_quant() -> tuple[int, int]:
        nonlocal pos
        s, e = parse_atom()
        while pos < len(pattern) and pattern[pos] in ("*", "+", "?"):
            op = pattern[pos]
            pos += 1
            ns, ne = new_st(), new_st()
            if op == "*":
                adj[ns].extend([(None, s), (None, ne)])
                adj[e].extend([(None, s), (None, ne)])
            elif op == "+":
                adj[ns].append((None, s))
                adj[e].extend([(None, s), (None, ne)])
            else:
                adj[ns].extend([(None, s), (None, ne)])
                adj[e].append((None, ne))
            s, e = ns, ne
        return s, e

    def parse_atom() -> tuple[int, int]:
        nonlocal pos
        if pattern[pos] == "(":
            pos += 1
            s, e = parse_alt()
            pos += 1  # ')'
            return s, e
        ch = pattern[pos]
        pos += 1
        s, e = new_st(), new_st()
        adj[s].append((ch, e))
        return s, e

    start, accept = parse_alt()

    def eps_close(states: set[int]) -> set[int]:
        stk = list(states)
        seen = set(states)
        while stk:
            u = stk.pop()
            for lbl, v in adj[u]:
                if lbl is None and v not in seen:
                    seen.add(v)
                    stk.append(v)
        return seen

    cur = eps_close({start})
    for ch in text:
        nxt: set[int] = set()
        for u in cur:
            for lbl, v in adj[u]:
                if lbl == ch or lbl == ".":
                    nxt.add(v)
        cur = eps_close(nxt)
        if not cur:
            return False
    return accept in cur


def _gen_regex_nfa(rng: random.Random, n: int, variant: str) -> str:
    # Pair a match with a near miss, then shuffle so neither label has a fixed position.
    cases: list[tuple[str, str]] = []
    if variant == "redos_bomb":
        k = max(18, min(60, n))
        run = "a" * k
        mixed = "ab" * (k // 2)
        pairs = [
            ("(a+)+b", run + "b", run),
            ("(a|aa)+b", run + "b", run + "c"),
            ("(a*)*b", run + "b", run),
            ("((a|b)+)*c", mixed + "c", mixed),
        ]
    else:
        pairs = [
            ("(ab|cd)+e?", "abcde", "abce"),
            ("a.*b(c|d)+", "aebcd", "aebce"),
            ("(a?b+c)*", "abbcbc", "abbcb"),
            ("a(b|c)*d.e", "abcdae", "abcde"),
            ("(ab)+|(ba)+", "baba", "baab"),
        ]
        count = max(4, min(25, n))
        # Keep a random text for roughly every pair to exercise other lengths and paths.
        for _ in range(count - 2 * (count // 3)):
            cases.append((rng.choice(pairs)[0], "".join(rng.choices("abcde", k=rng.randint(2, 16)))))
        pairs = rng.choices(pairs, k=count // 3)
    for pattern, match, miss in pairs:
        alphabet = str.maketrans("abcde", "".join(rng.sample("abcde", 5)))
        for text in (match, miss):
            cases.append((pattern.translate(alphabet), text.translate(alphabet)))
    rng.shuffle(cases)
    return "\n".join([str(len(cases))] + [f"{p} {t}" for p, t in cases]) + "\n"


def _oracle_regex_nfa(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    t = int(lines[0])
    out = []
    for ln in lines[1 : 1 + t]:
        parts = ln.split(" ", 1)
        pat = parts[0]
        txt = parts[1] if len(parts) > 1 else ""
        out.append("1" if _nfa_fullmatch(pat, txt) else "0")
    return "".join(out) + "\n"


_REGEX_NFA_PY = r"""
import sys
def fullmatch(pat, txt):
    adj = []
    def ns(): adj.append([]); return len(adj) - 1
    pos = 0
    def p_alt():
        nonlocal pos; s, e = p_cat()
        while pos < len(pat) and pat[pos] == "|":
            pos += 1; s2, e2 = p_cat(); a, b = ns(), ns()
            adj[a].extend([(None, s), (None, s2)]); adj[e].append((None, b)); adj[e2].append((None, b))
            s, e = a, b
        return s, e
    def p_cat():
        s = e = -1
        while pos < len(pat) and pat[pos] not in (")", "|"):
            s2, e2 = p_q()
            if s == -1: s, e = s2, e2
            else: adj[e].append((None, s2)); e = e2
        if s == -1: a = ns(); return a, a
        return s, e
    def p_q():
        nonlocal pos; s, e = p_atom()
        while pos < len(pat) and pat[pos] in ("*", "+", "?"):
            op = pat[pos]; pos += 1; a, b = ns(), ns()
            if op == "*": adj[a].extend([(None, s), (None, b)]); adj[e].extend([(None, s), (None, b)])
            elif op == "+": adj[a].append((None, s)); adj[e].extend([(None, s), (None, b)])
            else: adj[a].extend([(None, s), (None, b)]); adj[e].append((None, b))
            s, e = a, b
        return s, e
    def p_atom():
        nonlocal pos
        if pat[pos] == "(":
            pos += 1; s, e = p_alt(); pos += 1; return s, e
        ch = pat[pos]; pos += 1; a, b = ns(), ns(); adj[a].append((ch, b)); return a, b
    st, acc = p_alt()
    def close(ss):
        stk = list(ss); seen = set(ss)
        while stk:
            u = stk.pop()
            for lbl, v in adj[u]:
                if lbl is None and v not in seen: seen.add(v); stk.append(v)
        return seen
    cur = close({st})
    for ch in txt:
        nxt = {v for u in cur for lbl, v in adj[u] if lbl == ch or lbl == "."}
        cur = close(nxt)
        if not cur: return False
    return acc in cur
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    t = int(lines[0]); out = []
    for ln in lines[1 : 1 + t]:
        p = ln.split(" ", 1); out.append("1" if fullmatch(p[0], p[1] if len(p) > 1 else "") else "0")
    sys.stdout.write("".join(out) + "\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 49. gc_mark_sweep — Tracing Mark-and-Sweep GC Simulator (Cyclic Graphs)
# ---------------------------------------------------------------------------

def _gen_gc(rng: random.Random, n: int, variant: str) -> str:
    q = max(10, n * 3)
    lines = []
    live_ids: list[int] = []
    roots: set[int] = set()
    nxt_id = 1
    for step in range(q):
        if step == q - 1 or (step > 0 and step % max(5, q // 4) == 0):
            lines.append("GC")
            continue
        r = rng.random()
        if not live_ids or r < 0.35:
            oid = nxt_id
            nxt_id += 1
            live_ids.append(oid)
            lines.append(f"ALLOC {oid} {rng.randint(8, 1024)}")
            if rng.random() < 0.35:
                roots.add(oid)
                lines.append(f"ROOT_ADD {oid}")
        elif r < 0.70 and len(live_ids) >= 2:
            u, v = rng.choice(live_ids), rng.choice(live_ids)
            lines.append(f"LINK {u} {v}")
        elif r < 0.85 and len(live_ids) >= 2:
            u, v = rng.choice(live_ids), rng.choice(live_ids)
            lines.append(f"UNLINK {u} {v}")
        elif roots:
            oid = rng.choice(list(roots))
            roots.remove(oid)
            lines.append(f"ROOT_DEL {oid}")
        else:
            oid = rng.choice(live_ids)
            roots.add(oid)
            lines.append(f"ROOT_ADD {oid}")
    return "\n".join([str(len(lines))] + lines) + "\n"


def _oracle_gc(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    m = int(lines[0])
    objs: dict[int, int] = {}
    edges: dict[int, set[int]] = {}
    roots: set[int] = set()
    stats = []
    tot_reclaimed = 0
    for ln in lines[1 : 1 + m]:
        p = ln.split()
        op = p[0]
        if op == "ALLOC":
            oid, sz = int(p[1]), int(p[2])
            objs[oid] = sz
            edges[oid] = set()
        elif op == "LINK":
            u, v = int(p[1]), int(p[2])
            if u in objs and v in objs:
                edges[u].add(v)
        elif op == "UNLINK":
            u, v = int(p[1]), int(p[2])
            if u in edges:
                edges[u].discard(v)
        elif op == "ROOT_ADD":
            oid = int(p[1])
            if oid in objs:
                roots.add(oid)
        elif op == "ROOT_DEL":
            roots.discard(int(p[1]))
        elif op == "GC":
            marked: set[int] = set()
            stk = [r for r in roots if r in objs]
            marked.update(stk)
            while stk:
                u = stk.pop()
                for v in edges.get(u, ()):
                    if v in objs and v not in marked:
                        marked.add(v)
                        stk.append(v)
            dead = [oid for oid in objs if oid not in marked]
            for oid in dead:
                del objs[oid]
                del edges[oid]
                roots.discard(oid)
            live_bytes = sum(objs.values())
            tot_reclaimed += len(dead)
            stats.extend([len(objs), live_bytes, len(dead)])
    return f"{_fnv(stats)} {tot_reclaimed} {sum(objs.values())}\n"


_GC_PY = r"""
import sys
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    m = int(lines[0]); objs = {}; edges = {}; roots = set()
    h, mask, tot_rec = 14695981039346656037, (1 << 64) - 1, 0
    for ln in lines[1 : 1 + m]:
        p = ln.split(); op = p[0]
        if op == "ALLOC": oid, sz = int(p[1]), int(p[2]); objs[oid] = sz; edges[oid] = set()
        elif op == "LINK":
            u, v = int(p[1]), int(p[2])
            if u in objs and v in objs: edges[u].add(v)
        elif op == "UNLINK":
            u, v = int(p[1]), int(p[2])
            if u in edges: edges[u].discard(v)
        elif op == "ROOT_ADD":
            oid = int(p[1])
            if oid in objs: roots.add(oid)
        elif op == "ROOT_DEL": roots.discard(int(p[1]))
        elif op == "GC":
            stk = [r for r in roots if r in objs]; mk = set(stk)
            while stk:
                u = stk.pop()
                for v in edges.get(u, ()):
                    if v in objs and v not in mk: mk.add(v); stk.append(v)
            dead = [o for o in objs if o not in mk]
            for o in dead: del objs[o]; del edges[o]; roots.discard(o)
            lb = sum(objs.values()); tot_rec += len(dead)
            for v in (len(objs), lb, len(dead)): h = ((h ^ v) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot_rec} {sum(objs.values())}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 50. btree_kv_sim — Ordered Key-Value Index (SET / DEL / RANGE_SUM / LB)
# ---------------------------------------------------------------------------

def _gen_btree(rng: random.Random, n: int, variant: str) -> str:
    q = max(8, n * 3)
    ks = max(20, n * 2)
    lines = [str(q)]
    for _ in range(q):
        r = rng.random()
        if r < 0.45:
            lines.append(f"SET {rng.randint(0, ks)} {rng.randint(-1000, 1000)}")
        elif r < 0.60:
            lines.append(f"DEL {rng.randint(0, ks)}")
        elif r < 0.80:
            a = rng.randint(0, ks)
            b = rng.randint(a, ks)
            lines.append(f"RANGE_SUM {a} {b}")
        else:
            lines.append(f"LB {rng.randint(0, ks)}")
    return "\n".join(lines) + "\n"


def _oracle_btree(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    q = int(lines[0])
    keys: list[int] = []
    vals: dict[int, int] = {}
    ans = []
    tot = 0
    for ln in lines[1 : 1 + q]:
        p = ln.split()
        op = p[0]
        if op == "SET":
            k, v = int(p[1]), int(p[2])
            if k not in vals:
                bisect.insort(keys, k)
            vals[k] = v
        elif op == "DEL":
            k = int(p[1])
            if k in vals:
                del vals[k]
                idx = bisect.bisect_left(keys, k)
                keys.pop(idx)
        elif op == "RANGE_SUM":
            l, r = int(p[1]), int(p[2])
            lo = bisect.bisect_left(keys, l)
            hi = bisect.bisect_right(keys, r)
            s = sum(vals[keys[i]] for i in range(lo, hi))
            ans.append(s & _M64)
            tot += s
        else:
            k = int(p[1])
            idx = bisect.bisect_left(keys, k)
            res = keys[idx] if idx < len(keys) else -1
            ans.append(res & _M64)
            tot += res
    return f"{_fnv(ans)} {tot} {len(keys)}\n"


_BTREE_PY = r"""
import bisect, sys
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    q = int(lines[0]); keys = []; vals = {}
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for ln in lines[1 : 1 + q]:
        p = ln.split(); op = p[0]
        if op == "SET":
            k, v = int(p[1]), int(p[2])
            if k not in vals: bisect.insort(keys, k)
            vals[k] = v
        elif op == "DEL":
            k = int(p[1])
            if k in vals: del vals[k]; keys.pop(bisect.bisect_left(keys, k))
        elif op == "RANGE_SUM":
            lo = bisect.bisect_left(keys, int(p[1])); hi = bisect.bisect_right(keys, int(p[2]))
            s = sum(vals[keys[i]] for i in range(lo, hi))
            tot += s; h = ((h ^ (s & mask)) * 1099511628211) & mask
        else:
            idx = bisect.bisect_left(keys, int(p[1]))
            res = keys[idx] if idx < len(keys) else -1
            tot += res; h = ((h ^ (res & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot} {len(keys)}\n")
if __name__ == "__main__": main()
""".strip()


CORE_DP_SYS_CATALOG: dict[str, AlgoProblem] = {
    "edit_distance_dp": AlgoProblem(
        problem_id="edit_distance_dp", category="strings",
        title="Levenshtein Edit Distance (Insert / Delete / Substitute)",
        statement="Read two lowercase strings A and B on separate lines. Print the exact minimum Levenshtein edit distance.",
        edge_sizes=(6, 24, 64), bench_size=900, variants=("random", "near_copy"),
        generate=_gen_edit_dist, oracle=_oracle_edit_dist, references={"python": _EDIT_DIST_PY},
    ),
    "lcs_subsequence": AlgoProblem(
        problem_id="lcs_subsequence", category="strings",
        title="Longest Common Subsequence Reconstruction (Property-Verified)",
        statement="Read two lowercase strings A and B. Print `<length> <subsequence>` (use `-` if length is 0) for ANY valid longest common subsequence.",
        edge_sizes=(6, 24, 64), bench_size=180, variants=("random", "near_copy"),
        generate=_gen_edit_dist, oracle=_oracle_lcs, verify=_verify_lcs, references={"python": _LCS_PY},
    ),
    "huffman_optimal_bits": AlgoProblem(
        problem_id="huffman_optimal_bits", category="strings",
        title="Optimal Huffman Coding Total Encoded Bit Length",
        statement="Read N + N positive symbol frequencies (for N=1, code length is 1 bit per symbol). Print minimum total encoded bit length.",
        edge_sizes=(1, 4, 32, 128), bench_size=10000, variants=("uniform", "zipf"),
        generate=_gen_huffman, oracle=_oracle_huffman, references={"python": _HUFFMAN_PY},
    ),
    "bwt_mtf_roundtrip": AlgoProblem(
        problem_id="bwt_mtf_roundtrip", category="strings",
        title="Inverse Burrows-Wheeler Transform (O(N) LF-Mapping)",
        statement="Read primary row index I and BWT last-column string L. Reconstruct original string S via LF-mapping and print `<fnv1a_of_ascii_bytes> <first_16_chars>`.",
        edge_sizes=(6, 32, 128), bench_size=500, variants=("random", "repetitive"),
        generate=_gen_bwt, oracle=_oracle_bwt, references={"python": _BWT_PY},
    ),
    "knapsack_bounded": AlgoProblem(
        problem_id="knapsack_bounded", category="dp",
        title="Bounded Multi-Copy Knapsack (Binary Splitting DP)",
        statement="Read `N W` + N item types `weight value count`. Print maximum achievable total value within capacity W.",
        edge_sizes=(4, 16, 40), bench_size=65, variants=("large_counts", "uniform"),
        generate=_gen_knapsack, oracle=_oracle_knapsack, references={"python": _KNAPSACK_PY},
    ),
    "lis_strict_nlogn": AlgoProblem(
        problem_id="lis_strict_nlogn", category="dp",
        title="Longest Strictly Increasing Subsequence + Indices (O(N log N), Property-Verified)",
        statement="Read N + N integers. Print line 1: max strictly increasing subsequence length L; line 2: L strictly increasing 0-based indices whose values strictly increase.",
        edge_sizes=(4, 32, 128), bench_size=8000, variants=("random", "sawtooth"),
        generate=_gen_lis, oracle=_oracle_lis, verify=_verify_lis, references={"python": _LIS_PY},
    ),
    "matrix_exp_recurrence": AlgoProblem(
        problem_id="matrix_exp_recurrence", category="dp",
        title="Fast KxK Matrix Exponentiation mod 10^9+7 (P <= 10^18)",
        statement="Read `K P` + KxK matrix M. Compute R = M^P (mod 10^9+7) and print `<fnv1a_rowmajor_R> <trace_mod_1e9_7>`.",
        edge_sizes=(3, 8, 12), bench_size=18, variants=("medium_exp", "huge_exp"),
        generate=_gen_matexp, oracle=_oracle_matexp, references={"python": _MATEXP_PY},
    ),
    "convex_hull_trick": AlgoProblem(
        problem_id="convex_hull_trick", category="dp",
        title="Dynamic Lower-Envelope Min-Line Queries (Li Chao Tree / CHT)",
        statement="Read Q ops: `ADD m b` inserts line y=m*x+b; `Q x` (x in [-10^5, 10^5]) finds minimum y across all inserted lines. Print `<fnv1a_of_Q> <sum_of_Q>`.",
        edge_sizes=(6, 32, 128), bench_size=2500, variants=("uniform",),
        generate=_gen_cht, oracle=_oracle_cht, references={"python": _CHT_PY},
    ),
    "matrix_chain_dp": AlgoProblem(
        problem_id="matrix_chain_dp", category="dp",
        title="Optimal Matrix Chain Multiplication (Interval DP)",
        statement="Read N + N+1 dimensions d_0..d_N (matrix i is d_i x d_{i+1}). Print minimum scalar multiplications to multiply M_0..M_{N-1}.",
        edge_sizes=(3, 12, 32), bench_size=70, variants=("uniform",),
        generate=_gen_mcm, oracle=_oracle_mcm, references={"python": _MCM_PY},
    ),
    "bitmask_tsp_exact": AlgoProblem(
        problem_id="bitmask_tsp_exact", category="dp",
        title="Exact Held-Karp Bitmask TSP (Property-Verified Tour)",
        statement="Read N + NxN directed weight matrix W. Print line 1: minimum Hamiltonian cycle cost; line 2: permutation starting at 0 achieving that exact cycle weight.",
        edge_sizes=(4, 7, 10), bench_size=12, variants=("metric", "asymmetric"),
        generate=_gen_tsp, oracle=_oracle_tsp, verify=_verify_tsp, references={"python": _TSP_PY},
    ),
    "digit_dp_divisible": AlgoProblem(
        problem_id="digit_dp_divisible", category="dp",
        title="Digit DP: Count Integers in [L, R] with Digit Sum Divisible by K",
        statement="Read T queries `L R K` (0 <= L <= R <= 10^18, 1 <= K <= 60). For each query count integers in [L, R] with digit_sum % K == 0. Print `<fnv1a_of_counts> <sum_of_counts>`.",
        edge_sizes=(3, 8), bench_size=20, variants=("small", "full_64bit"),
        generate=_gen_digit_dp, oracle=_oracle_digit_dp, references={"python": _DIGIT_DP_PY},
    ),
    "miller_rabin_pollard": AlgoProblem(
        problem_id="miller_rabin_pollard", category="math_geometry",
        title="Deterministic 64-bit Prime Factorization (Miller-Rabin + Pollard-Rho)",
        statement="Read T + T integers n >= 2 (including ~50-bit semiprimes). Output T lines, each listing the sorted prime factors of n with multiplicity.",
        edge_sizes=(3, 6), bench_size=15, variants=("mixed", "semiprimes_50bit"),
        generate=_gen_factor, oracle=_oracle_factor, references={"python": _FACTOR_PY},
    ),
    "crt_general": AlgoProblem(
        problem_id="crt_general", category="math_geometry",
        title="General Chinese Remainder Theorem (Non-Coprime Moduli)",
        statement="Read T systems, each K congruences `r_i m_i` (x == r_i mod m_i). Print `NO_SOLUTION` if inconsistent, else `OK <smallest_nonneg_x> <lcm_mod>`.",
        edge_sizes=(4, 12), bench_size=30, variants=("consistent", "inconsistent_mix"),
        generate=_gen_crt, oracle=_oracle_crt, references={"python": _CRT_PY},
    ),
    "ntt_poly_mul": AlgoProblem(
        problem_id="ntt_poly_mul", category="math_geometry",
        title="Fast Polynomial Multiplication mod 998244353 (NTT)",
        statement="Read `NA NB`, NA coefficients of A(x), NB coefficients of B(x). Compute C = A*B (mod 998244353, length NA+NB-1) and print `<fnv1a_of_C> <sum_C_mod_998244353>`.",
        edge_sizes=(4, 32, 128), bench_size=2048, variants=("uniform",),
        generate=_gen_ntt, oracle=_oracle_ntt, references={"python": _NTT_PY},
    ),
    "gauss_elim_mod": AlgoProblem(
        problem_id="gauss_elim_mod", category="math_geometry",
        title="Modular Linear System Solver Ax = b mod 10^9+7 (Property-Verified)",
        statement="Read N + N rows of N+1 integers `[A_i | b_i]`. Print `NO_SOLUTION` if inconsistent, else `OK` followed by N integers x_0..x_{N-1} satisfying Ax == b (mod 10^9+7).",
        edge_sizes=(3, 10, 20), bench_size=36, variants=("nonsingular", "inconsistent", "singular_consistent"),
        generate=_gen_gauss, oracle=_oracle_gauss, verify=_verify_gauss, references={"python": _GAUSS_PY},
    ),
    "convex_hull_2d": AlgoProblem(
        problem_id="convex_hull_2d", category="math_geometry",
        title="2D Convex Hull Area & Strict Vertex Count (Andrew's Monotone Chain)",
        statement="Read N + N integer points `(x, y)`. Compute the strict convex hull (excluding collinear boundary points) and print `<hull_vertex_count> <2x_integer_area>`.",
        edge_sizes=(4, 32, 128), bench_size=6000, variants=("random", "collinear_edge"),
        generate=_gen_hull, oracle=_oracle_hull, references={"python": _HULL_PY},
    ),
    "closest_pair_2d": AlgoProblem(
        problem_id="closest_pair_2d", category="math_geometry",
        title="Closest Pair of 2D Points (O(N log N) Divide & Conquer)",
        statement="Read N + N integer points `(x, y)`. Print the exact minimum squared Euclidean distance `(x1-x2)^2 + (y1-y2)^2` over all distinct pairs.",
        edge_sizes=(4, 32, 128), bench_size=3000, variants=("random", "collinear_edge"),
        generate=_gen_hull, oracle=_oracle_closest_pair, references={"python": _CLOSEST_PY},
    ),
    "segment_intersections": AlgoProblem(
        problem_id="segment_intersections", category="math_geometry",
        title="Exact 2D Line-Segment Intersection Count (Orientation + Collinear Overlap)",
        statement="Read N + N closed segments `x1 y1 x2 y2`. Print the exact number of unordered pairs (i < j) that intersect (including endpoint touch & collinear overlap).",
        edge_sizes=(4, 24, 64), bench_size=130, variants=("random", "collinear_overlap"),
        generate=_gen_segs, oracle=_oracle_segs, references={"python": _SEGS_PY},
    ),
    "consistent_hash_ring": AlgoProblem(
        problem_id="consistent_hash_ring", category="systems",
        title="Consistent Hashing Ring with Virtual Nodes",
        statement="Read `V Q` + Q ops (`ADD node`, `DEL node`, `ROUTE key`). Node virtual pos = FNV1a(node, vn) for vn in 0..V-1; key pos = FNV1a(key, 0x9E3779B9); clockwise successor (or -1 if empty). Print `<fnv1a_of_ROUTE> <sum_of_ROUTE>`.",
        edge_sizes=(6, 32, 128), bench_size=2000, variants=("churn",),
        generate=_gen_chash, oracle=_oracle_chash, references={"python": _CHASH_PY},
    ),
    "token_bucket_limiter": AlgoProblem(
        problem_id="token_bucket_limiter", category="systems",
        title="Deterministic Integer Token-Bucket Rate Limiter Simulator",
        statement="Read `cap rate_per_sec Q` + Q sorted events `t_ms key cost`. Each key starts full (cap*1000 milli-tokens), refills `+dt_ms*rate_per_sec` capped at `cap*1000`, allows iff `tokens >= cost*1000`. Print `<allowed_count> <fnv1a_of_01_decisions>`.",
        edge_sizes=(6, 32, 128), bench_size=4000, variants=("bursty",),
        generate=_gen_tb, oracle=_oracle_tb, references={"python": _TB_PY},
    ),
    "wal_crash_recovery": AlgoProblem(
        problem_id="wal_crash_recovery", category="systems",
        title="ARIES-Style Write-Ahead Log (WAL) Crash Recovery Simulator",
        statement="Read M log records (`BEGIN tx`, `SET tx k v`, `DEL tx k`, `COMMIT tx`, `ABORT tx`, `CRASH`). Reconstruct final KV state from committed txs in commit order, discarding uncommitted/aborted txs on CRASH. Print `<live_keys> <fnv1a_sorted_kv> <sum_of_vals>`.",
        edge_sizes=(8, 32, 128), bench_size=2500, variants=("mixed_tx",),
        generate=_gen_wal, oracle=_oracle_wal, references={"python": _WAL_PY},
    ),
    "pratt_expr_eval": AlgoProblem(
        problem_id="pratt_expr_eval", category="systems",
        title="Pratt / Recursive-Descent Arithmetic & Bitwise Expression Evaluator",
        statement="Read T expressions with integer literals, `()`, unary `-`/`~`, `*`, `/` (trunc toward 0; `DIV0` on zero), `+`, `-`, `&`, `^`, `|` (C precedence). Print each result or `DIV0`.",
        edge_sizes=(4, 12), bench_size=35, variants=("standard", "deep_parens", "div_zero_edge"),
        generate=_gen_pratt, oracle=_oracle_pratt, references={"python": _PRATT_PY},
    ),
    "regex_nfa_matcher": AlgoProblem(
        problem_id="regex_nfa_matcher", category="systems",
        title="Thompson NFA Regex Matcher (Linear-Time, ReDoS-Proof)",
        statement="Read T pairs `<pattern> <text>` supporting literals, `.`, `*`, `+`, `?`, `|`, `()` (full-string match; must survive `(a+)+b` ReDoS bombs in O(|P|*|T|)). Print a T-char binary string of 0/1.",
        edge_sizes=(6, 20), bench_size=45, variants=("standard", "redos_bomb"),
        generate=_gen_regex_nfa, oracle=_oracle_regex_nfa, references={"python": _REGEX_NFA_PY},
    ),
    "gc_mark_sweep": AlgoProblem(
        problem_id="gc_mark_sweep", category="systems",
        title="Tracing Mark-and-Sweep Garbage Collector Simulator (Cyclic Heaps)",
        statement="Read M heap ops (`ALLOC id sz`, `LINK u v`, `UNLINK u v`, `ROOT_ADD id`, `ROOT_DEL id`, `GC`). Links are directed sets; ignore operations on swept IDs. On each GC, sweep objects unreachable from roots and hash `(live_cnt, live_bytes, swept_cnt)` in order. Print `<fnv1a_hash> <total_swept_object_count> <final_live_bytes>`.",
        edge_sizes=(8, 32, 128), bench_size=1500, variants=("cyclic_churn",),
        generate=_gen_gc, oracle=_oracle_gc, references={"python": _GC_PY},
    ),
    "btree_kv_sim": AlgoProblem(
        problem_id="btree_kv_sim", category="systems",
        title="Ordered B-Tree / Sorted-Range Key-Value Engine Simulator",
        statement="Read Q ops: `SET k v`, `DEL k`, `RANGE_SUM l r` (sum of values for keys l <= k <= r), `LB k` (smallest key >= k, or -1). Print `<fnv1a_of_queries> <sum_of_queries> <final_key_count>`.",
        edge_sizes=(8, 32, 128), bench_size=1500, variants=("mixed_kv",),
        generate=_gen_btree, oracle=_oracle_btree, references={"python": _BTREE_PY},
    ),
}

ALGO_CATALOG.update(CORE_DP_SYS_CATALOG)

__all__ = ["CORE_DP_SYS_CATALOG"]

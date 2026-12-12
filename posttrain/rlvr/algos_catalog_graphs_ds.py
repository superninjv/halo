"""25 Core Graphs, Trees, Data Structures & String RLVR Families (Part 1 of 50-family Core Expansion).

Every family runs across C, C++, Python, Rust, and Go via ``MultiLangAlgoBenchEnv`` inside ``bwrap``
with deterministic procedural generators, adversarial edge cases, independent oracles/property
verifiers, and verified reference implementations.
"""

from __future__ import annotations

import bisect
import collections
import heapq
import random
from typing import Any

from .algos_multilang import ALGO_CATALOG, AlgoProblem

_FNV_OFF = 14695981039346656037
_FNV_PRI = 1099511628211
_M64 = (1 << 64) - 1


def _fnv(vals) -> int:
    h = _FNV_OFF
    for v in vals:
        h = ((h ^ (v & _M64)) * _FNV_PRI) & _M64
    return h


# ---------------------------------------------------------------------------
# 1. topo_sort_lex — Lexicographically Smallest Topological Sort (Kahn Heap)
# ---------------------------------------------------------------------------

def _gen_topo(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, n)
    perm = list(range(n))
    rng.shuffle(perm)
    edges: set[tuple[int, int]] = set()
    m_target = min(n * (n - 1) // 2, max(n, n * 2))
    for _ in range(m_target):
        i = rng.randrange(n - 1)
        j = rng.randrange(i + 1, n)
        edges.add((perm[i], perm[j]))
    if variant == "cycle_injected":
        cycle = rng.sample(perm, rng.randint(2, n))
        edges.update(zip(cycle, cycle[1:] + cycle[:1], strict=True))
    el = list(edges)
    rng.shuffle(el)
    return "\n".join([f"{n} {len(el)}"] + [f"{u} {v}" for u, v in el]) + "\n"


def _oracle_topo(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, m = toks[0], toks[1]
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    p = 2
    for _ in range(m):
        u, v = toks[p], toks[p + 1]
        p += 2
        adj[u].append(v)
        indeg[v] += 1
    hp = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(hp)
    order: list[int] = []
    while hp:
        u = heapq.heappop(hp)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(hp, v)
    if len(order) != n:
        return "IMPOSSIBLE\n"
    return f"OK {_fnv(order)} {order[0]} {order[-1]}\n"


_TOPO_PY = r"""
import heapq, sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, m = toks[0], toks[1]
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    p = 2
    for _ in range(m):
        u, v = toks[p], toks[p + 1]; p += 2
        adj[u].append(v); indeg[v] += 1
    hp = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(hp)
    order = []
    while hp:
        u = heapq.heappop(hp)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0: heapq.heappush(hp, v)
    if len(order) != n:
        sys.stdout.write("IMPOSSIBLE\n")
        return
    h, mask = 14695981039346656037, (1 << 64) - 1
    for v in order: h = ((h ^ v) * 1099511628211) & mask
    sys.stdout.write(f"OK {h} {order[0]} {order[-1]}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 2. mst_kruskal — Minimum Spanning Forest (64-bit weights, disconnected)
# ---------------------------------------------------------------------------

def _gen_mst(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, n)
    edges = []
    if variant == "disconnected":
        half = max(1, n // 2)
        for _ in range(n * 2):
            if rng.random() < 0.5:
                u, v = rng.randrange(0, half), rng.randrange(0, half)
            else:
                u, v = rng.randrange(half, n), rng.randrange(half, n)
            edges.append((u, v, rng.randint(1, 10**12)))
    else:
        for i in range(n - 1):
            # Force true 64-bit individual edge weights (> 2^31 - 1) so 32-bit int w fails immediately.
            w = rng.randint(3_000_000_000, 10**12) if i == 0 else rng.randint(1, 10**12)
            edges.append((i, i + 1, w))
        for _ in range(n * 2):
            edges.append((rng.randrange(n), rng.randrange(n), rng.randint(0, 10**12)))
    return "\n".join([f"{n} {len(edges)}"] + [f"{u} {v} {w}" for u, v, w in edges]) + "\n"


def _oracle_mst(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, m = toks[0], toks[1]
    edges = [(toks[2 + 3 * i + 2], toks[2 + 3 * i], toks[2 + 3 * i + 1]) for i in range(m)]
    edges.sort()
    par = list(range(n))
    sz = [1] * n

    def find(x: int) -> int:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    tot = 0
    comps = n
    for w, u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            if sz[ru] < sz[rv]:
                ru, rv = rv, ru
            par[rv] = ru
            sz[ru] += sz[rv]
            tot += w
            comps -= 1
    return f"{tot} {comps}\n"


_MST_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, m = toks[0], toks[1]
    edges = [(toks[4 + 3*i], toks[2 + 3*i], toks[3 + 3*i]) for i in range(m)]
    edges.sort()
    par = list(range(n)); sz = [1] * n
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    tot = 0; comps = n
    for w, u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            if sz[ru] < sz[rv]: ru, rv = rv, ru
            par[rv] = ru; sz[ru] += sz[rv]; tot += w; comps -= 1
    sys.stdout.write(f"{tot} {comps}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 3. dsu_rollback — Union-Find with Snapshots & Rollbacks
# ---------------------------------------------------------------------------

def _gen_dsu_rb(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, n)
    q = max(6, n * 3)
    lines = [f"{n} {q}"]
    snaps = 0
    for step in range(q):
        r = rng.random()
        if snaps > 0 and r < (0.28 if variant == "rollback_heavy" else 0.16):
            lines.append("ROLLBACK")
            snaps -= 1
        elif r < 0.35:
            lines.append("SNAP")
            snaps += 1
        elif r < 0.72:
            lines.append(f"U {rng.randrange(n)} {rng.randrange(n)}")
        else:
            lines.append(f"Q {rng.randrange(n)} {rng.randrange(n)}")
    return "\n".join(lines) + "\n"


def _oracle_dsu_rb(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    n, q = map(int, lines[0].split())
    par = list(range(n))
    sz = [1] * n
    hist: list[tuple[int, int]] = []
    snaps: list[int] = []
    comps = n
    ans: list[int] = []

    def find(x: int) -> int:
        while par[x] != x:
            x = par[x]
        return x

    for ln in lines[1 : 1 + q]:
        parts = ln.split()
        op = parts[0]
        if op == "SNAP":
            snaps.append(len(hist))
        elif op == "ROLLBACK":
            if snaps:
                target = snaps.pop()
                while len(hist) > target:
                    rv, ru = hist.pop()
                    par[rv] = rv
                    sz[ru] -= sz[rv]
                    comps += 1
        elif op == "U":
            ru, rv = find(int(parts[1])), find(int(parts[2]))
            if ru != rv:
                if sz[ru] < sz[rv]:
                    ru, rv = rv, ru
                par[rv] = ru
                sz[ru] += sz[rv]
                hist.append((rv, ru))
                comps -= 1
        else:
            same = 1 if find(int(parts[1])) == find(int(parts[2])) else 0
            ans.append(same * 1000003 + comps)
    return f"{_fnv(ans)} {sum(ans)}\n"


_DSU_RB_PY = r"""
import sys
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    n, q = map(int, lines[0].split())
    par = list(range(n)); sz = [1] * n
    hist = []; snaps = []; comps = n
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    def find(x):
        while par[x] != x: x = par[x]
        return x
    for ln in lines[1 : 1 + q]:
        parts = ln.split(); op = parts[0]
        if op == "SNAP": snaps.append(len(hist))
        elif op == "ROLLBACK":
            if snaps:
                t = snaps.pop()
                while len(hist) > t:
                    rv, ru = hist.pop(); par[rv] = rv; sz[ru] -= sz[rv]; comps += 1
        elif op == "U":
            ru, rv = find(int(parts[1])), find(int(parts[2]))
            if ru != rv:
                if sz[ru] < sz[rv]: ru, rv = rv, ru
                par[rv] = ru; sz[ru] += sz[rv]; hist.append((rv, ru)); comps -= 1
        else:
            v = (1000003 if find(int(parts[1])) == find(int(parts[2])) else 0) + comps
            h = ((h ^ v) * 1099511628211) & mask; tot += v
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 4. bellman_ford_neg — Negative-Weight SSSP + Negative Cycle Detection
# ---------------------------------------------------------------------------

def _gen_bf(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, min(180, n))
    # Reserve vertices 0 and 1 for a negative cycle outside the source component.
    src = 2 if variant == "unreachable_neg_cycle" else 0
    pot = [rng.randint(-50, 50) for _ in range(n)]
    edges = []
    for i in range(src, n - 1):
        w = max(1, rng.randint(1, 30)) + pot[i + 1] - pot[i]
        edges.append((i, i + 1, w))
    for _ in range(n * 2):
        u, v = rng.randrange(src, n), rng.randrange(src, n)
        if u != v:
            w = rng.randint(1, 50) + pot[v] - pot[u]
            edges.append((u, v, w))
    if variant == "neg_cycle":
        edges.extend([(0, 1, 1), (1, 2, -5), (2, 0, 1)])
    elif variant == "unreachable_neg_cycle":
        edges.extend([(0, 1, -2), (1, 0, 1)])
    return "\n".join([f"{n} {len(edges)} {src}"] + [f"{u} {v} {w}" for u, v, w in edges]) + "\n"


def _oracle_bf(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, m, src = toks[0], toks[1], toks[2]
    edges = [(toks[3 + 3 * i], toks[4 + 3 * i], toks[5 + 3 * i]) for i in range(m)]
    inf = 10**18
    dist = [inf] * n
    dist[src] = 0
    for it in range(n):
        upd = False
        for u, v, w in edges:
            if dist[u] < inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                upd = True
        if not upd:
            break
        if it == n - 1:
            return "NEG_CYCLE\n"
    vals = [((1 << 64) - 1) if d == inf else (d & _M64) for d in dist]
    reached = sum(1 for d in dist if d < inf)
    return f"OK {_fnv(vals)} {reached}\n"


_BF_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, m, src = toks[0], toks[1], toks[2]
    edges = [(toks[3 + 3*i], toks[4 + 3*i], toks[5 + 3*i]) for i in range(m)]
    inf = 10**18; dist = [inf] * n; dist[src] = 0
    for it in range(n):
        upd = False
        for u, v, w in edges:
            if dist[u] < inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w; upd = True
        if not upd: break
        if it == n - 1:
            sys.stdout.write("NEG_CYCLE\n"); return
    h, mask, reached = 14695981039346656037, (1 << 64) - 1, 0
    for d in dist:
        if d < inf: reached += 1
        v = mask if d == inf else (d & mask)
        h = ((h ^ v) * 1099511628211) & mask
    sys.stdout.write(f"OK {h} {reached}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 5. floyd_warshall_apsp — All-Pairs Shortest Paths + Negative Cycle Check
# ---------------------------------------------------------------------------

def _gen_fw(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, min(65, n))
    pot = [rng.randint(-30, 30) for _ in range(n)]
    edges = []
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() < 0.35:
                edges.append((u, v, rng.randint(1, 40) + pot[v] - pot[u]))
    if variant == "neg_cycle" and n >= 3:
        edges.extend([(0, 1, 1), (1, 2, -6), (2, 0, 1)])
    return "\n".join([f"{n} {len(edges)}"] + [f"{u} {v} {w}" for u, v, w in edges]) + "\n"


def _oracle_fw(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, m = toks[0], toks[1]
    inf = float("inf")
    d = [[0 if i == j else inf for j in range(n)] for i in range(n)]
    p = 2
    for _ in range(m):
        u, v, w = toks[p], toks[p + 1], toks[p + 2]
        p += 3
        if w < d[u][v]:
            d[u][v] = w
    for k in range(n):
        dk = d[k]
        for i in range(n):
            di = d[i]
            dik = di[k]
            if dik >= inf:
                continue
            for j in range(n):
                nd = dik + dk[j]
                if nd < di[j]:
                    di[j] = nd
    if any(d[i][i] < 0 for i in range(n)):
        return "NEG_CYCLE\n"
    vals = []
    cnt = 0
    for i in range(n):
        for j in range(n):
            if d[i][j] < inf:
                cnt += 1
                vals.append(d[i][j] & _M64)
            else:
                vals.append(_M64)
    return f"OK {_fnv(vals)} {cnt}\n"


_FW_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, m = toks[0], toks[1]
    inf = float("inf")
    d = [[0 if i == j else inf for j in range(n)] for i in range(n)]
    p = 2
    for _ in range(m):
        u, v, w = toks[p], toks[p+1], toks[p+2]; p += 3
        if w < d[u][v]: d[u][v] = w
    for k in range(n):
        dk = d[k]
        for i in range(n):
            di = d[i]; dik = di[k]
            if dik >= inf: continue
            for j in range(n):
                nd = dik + dk[j]
                if nd < di[j]: di[j] = nd
    if any(d[i][i] < 0 for i in range(n)):
        sys.stdout.write("NEG_CYCLE\n"); return
    h, mask, cnt = 14695981039346656037, (1 << 64) - 1, 0
    for row in d:
        for v in row:
            if v < inf: cnt += 1; x = v & mask
            else: x = mask
            h = ((h ^ x) * 1099511628211) & mask
    sys.stdout.write(f"OK {h} {cnt}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 6. bridges_articulation — Tarjan Bridges & Articulation Points (Multigraphs)
# ---------------------------------------------------------------------------

def _gen_bridges(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, n)
    edges = []
    if variant == "barbell_bridges":
        half = n // 2
        for i in range(half - 1):
            edges.append((i, i + 1))
        if half >= 3:
            edges.append((half - 1, 0))
        for i in range(half, n - 1):
            edges.append((i, i + 1))
        if n - half >= 3:
            edges.append((n - 1, half))
        # A loop still consumes an edge ID before the connecting bridge.
        u = rng.randrange(n)
        edges.insert(rng.randrange(len(edges) + 1), (u, u))
        edges.append((half - 1, half))
    else:
        for i in range(n - 1):
            if rng.random() < 0.85:
                edges.append((i, i + 1))
        for _ in range(n):
            u, v = rng.randrange(n), rng.randrange(n)
            if u != v:
                edges.append((u, v))
        if variant == "parallel_edges" and edges:
            # Duplicate some edges so parallel edges are NOT falsely counted as bridges!
            for i in range(0, len(edges), 3):
                edges.append(edges[i])
    return "\n".join([f"{n} {len(edges)}"] + [f"{u} {v}" for u, v in edges]) + "\n"


def _oracle_bridges(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, m = toks[0], toks[1]
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    p = 2
    for eid in range(m):
        u, v = toks[p], toks[p + 1]
        p += 2
        if u != v:
            adj[u].append((v, eid))
            adj[v].append((u, eid))
    tin = [-1] * n
    low = [0] * n
    is_art = [False] * n
    bridges: list[int] = []
    timer = 0
    # Iterative Tarjan for undirected bridges + articulation points
    for root in range(n):
        if tin[root] != -1:
            continue
        tin[root] = low[root] = timer
        timer += 1
        # stack frame: [u, peid, edge_idx, children_cnt]
        stk = [[root, -1, 0, 0]]
        while stk:
            fr = stk[-1]
            u, peid, ei = fr[0], fr[1], fr[2]
            if ei < len(adj[u]):
                fr[2] = ei + 1
                v, eid = adj[u][ei]
                if eid == peid:
                    continue
                if tin[v] == -1:
                    fr[3] += 1
                    tin[v] = low[v] = timer
                    timer += 1
                    stk.append([v, eid, 0, 0])
                else:
                    if tin[v] < low[u]:
                        low[u] = tin[v]
            else:
                stk.pop()
                if stk:
                    par = stk[-1][0]
                    if low[u] < low[par]:
                        low[par] = low[u]
                    if low[u] > tin[par]:
                        bridges.append(peid)
                    if stk[-1][1] != -1 and low[u] >= tin[par]:
                        is_art[par] = True
                else:
                    if fr[3] >= 2:
                        is_art[u] = True
    bridges.sort()
    arts = [i for i in range(n) if is_art[i]]
    return f"{len(bridges)} {len(arts)} {_fnv(bridges)} {_fnv(arts)}\n"


_BRIDGES_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, m = toks[0], toks[1]
    adj = [[] for _ in range(n)]
    p = 2
    for eid in range(m):
        u, v = toks[p], toks[p+1]; p += 2
        if u != v: adj[u].append((v, eid)); adj[v].append((u, eid))
    tin = [-1]*n; low = [0]*n; is_art = [False]*n; bridges = []; timer = 0
    for root in range(n):
        if tin[root] != -1: continue
        tin[root] = low[root] = timer; timer += 1
        stk = [[root, -1, 0, 0]]
        while stk:
            fr = stk[-1]; u, peid, ei = fr[0], fr[1], fr[2]
            if ei < len(adj[u]):
                fr[2] = ei + 1; v, eid = adj[u][ei]
                if eid == peid: continue
                if tin[v] == -1:
                    fr[3] += 1; tin[v] = low[v] = timer; timer += 1
                    stk.append([v, eid, 0, 0])
                elif tin[v] < low[u]: low[u] = tin[v]
            else:
                stk.pop()
                if stk:
                    par = stk[-1][0]
                    if low[u] < low[par]: low[par] = low[u]
                    if low[u] > tin[par]: bridges.append(peid)
                    if stk[-1][1] != -1 and low[u] >= tin[par]: is_art[par] = True
                elif fr[3] >= 2: is_art[u] = True
    bridges.sort()
    arts = [i for i in range(n) if is_art[i]]
    def fnv(arr):
        h, mask = 14695981039346656037, (1 << 64) - 1
        for x in arr: h = ((h ^ x) * 1099511628211) & mask
        return h
    sys.stdout.write(f"{len(bridges)} {len(arts)} {fnv(bridges)} {fnv(arts)}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 7. two_sat — 2-SAT Implication Graph + Property Verifier
# ---------------------------------------------------------------------------

def _gen_two_sat(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, n)
    secret = [rng.choice((True, False)) for _ in range(n + 1)]
    clauses = []
    for _ in range(n * 2):
        a = rng.randint(1, n)
        b = rng.randint(1, n)
        la = a if rng.random() < 0.5 else -a
        lb = b if rng.random() < 0.5 else -b
        va = secret[a] if la > 0 else not secret[a]
        vb = secret[b] if lb > 0 else not secret[b]
        if not (va or vb):
            la = -la
        clauses.append((la, lb))
    if variant == "unsat_forced":
        # Add (x1 v x2), (x1 v ~x2), (~x1 v x2), (~x1 v ~x2) -> guaranteed UNSAT
        clauses.extend([(1, 2), (1, -2), (-1, 2), (-1, -2)])
    return "\n".join([f"{n} {len(clauses)}"] + [f"{a} {b}" for a, b in clauses]) + "\n"


def _oracle_two_sat(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, m = toks[0], toks[1]
    adj: list[list[int]] = [[] for _ in range(2 * n)]

    def lit_node(x: int) -> int:
        v = abs(x) - 1
        return 2 * v if x > 0 else 2 * v + 1

    p = 2
    for _ in range(m):
        a, b = toks[p], toks[p + 1]
        p += 2
        na, nb = lit_node(a), lit_node(b)
        adj[na ^ 1].append(nb)
        adj[nb ^ 1].append(na)

    idx = [-1] * (2 * n)
    low = [0] * (2 * n)
    on_s = [False] * (2 * n)
    comp = [-1] * (2 * n)
    stk: list[int] = []
    cur = 0
    cid = 0
    for s in range(2 * n):
        if idx[s] != -1:
            continue
        idx[s] = low[s] = cur
        cur += 1
        stk.append(s)
        on_s[s] = True
        call = [[s, 0]]
        while call:
            fr = call[-1]
            u, ei = fr[0], fr[1]
            if ei < len(adj[u]):
                fr[1] = ei + 1
                v = adj[u][ei]
                if idx[v] == -1:
                    idx[v] = low[v] = cur
                    cur += 1
                    stk.append(v)
                    on_s[v] = True
                    call.append([v, 0])
                elif on_s[v] and idx[v] < low[u]:
                    low[u] = idx[v]
            else:
                call.pop()
                if call:
                    par = call[-1][0]
                    if low[u] < low[par]:
                        low[par] = low[u]
                if low[u] == idx[u]:
                    while True:
                        w = stk.pop()
                        on_s[w] = False
                        comp[w] = cid
                        if w == u:
                            break
                    cid += 1
    ans = []
    for i in range(n):
        if comp[2 * i] == comp[2 * i + 1]:
            return "UNSAT\n"
        # Tarjan assigns smaller comp id to sink SCC -> true if comp[true] < comp[false]
        ans.append(1 if comp[2 * i] < comp[2 * i + 1] else 0)
    return "SAT\n" + " ".join(map(str, ans)) + "\n"


def _verify_two_sat(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    toks = [int(x) for x in stdin_text.split()]
    n, m = toks[0], toks[1]
    out = cand_out.split()
    if not out:
        return False, 0.0, "empty output"
    if oracle_out.strip() == "UNSAT":
        return (True, 1.0, "ok") if out == ["UNSAT"] else (False, 0.0, "expected UNSAT")
    if out[0] != "SAT" or len(out) != 1 + n:
        return False, 0.0, f"expected SAT + {n} bits"
    vals = [0] + [1 if x == "1" else 0 if x == "0" else -1 for x in out[1:]]
    if -1 in vals:
        return False, 0.0, "non-binary truth value"
    p = 2
    for ci in range(m):
        a, b = toks[p], toks[p + 1]
        p += 2
        va = (vals[abs(a)] == 1) if a > 0 else (vals[abs(a)] == 0)
        vb = (vals[abs(b)] == 1) if b > 0 else (vals[abs(b)] == 0)
        if not (va or vb):
            return False, 0.0, f"clause {ci} ({a}, {b}) violated"
    return True, 1.0, "ok"


_TWO_SAT_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, m = toks[0], toks[1]
    adj = [[] for _ in range(2 * n)]
    def ln(x): v = abs(x) - 1; return 2*v if x > 0 else 2*v + 1
    p = 2
    for _ in range(m):
        na, nb = ln(toks[p]), ln(toks[p+1]); p += 2
        adj[na ^ 1].append(nb); adj[nb ^ 1].append(na)
    idx = [-1]*(2*n); low = [0]*(2*n); on_s = bytearray(2*n); comp = [-1]*(2*n)
    stk = []; cur = 0; cid = 0
    for s in range(2*n):
        if idx[s] != -1: continue
        idx[s] = low[s] = cur; cur += 1; stk.append(s); on_s[s] = 1
        call = [[s, 0]]
        while call:
            fr = call[-1]; u, ei = fr[0], fr[1]
            if ei < len(adj[u]):
                fr[1] = ei + 1; v = adj[u][ei]
                if idx[v] == -1:
                    idx[v] = low[v] = cur; cur += 1; stk.append(v); on_s[v] = 1; call.append([v, 0])
                elif on_s[v] and idx[v] < low[u]: low[u] = idx[v]
            else:
                call.pop()
                if call and low[u] < low[call[-1][0]]: low[call[-1][0]] = low[u]
                if low[u] == idx[u]:
                    while True:
                        w = stk.pop(); on_s[w] = 0; comp[w] = cid
                        if w == u: break
                    cid += 1
    ans = []
    for i in range(n):
        if comp[2*i] == comp[2*i+1]:
            sys.stdout.write("UNSAT\n"); return
        ans.append("1" if comp[2*i] < comp[2*i+1] else "0")
    sys.stdout.write("SAT\n" + " ".join(ans) + "\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 8. hopcroft_karp_matching — Max Bipartite Matching + Property Verifier
# ---------------------------------------------------------------------------

def _gen_matching(rng: random.Random, n: int, variant: str) -> str:
    nl = max(2, n)
    nr = max(2, n if variant != "skewed" else max(2, n // 2))
    edges: set[tuple[int, int]] = set()
    for u in range(nl):
        deg = rng.randint(1, min(nr, 4))
        for v in rng.sample(range(nr), deg):
            edges.add((u, v))
    el = sorted(edges)
    return "\n".join([f"{nl} {nr} {len(el)}"] + [f"{u} {v}" for u, v in el]) + "\n"


def _oracle_matching(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    nl, nr, m = toks[0], toks[1], toks[2]
    adj: list[list[int]] = [[] for _ in range(nl)]
    p = 3
    for _ in range(m):
        adj[toks[p]].append(toks[p + 1])
        p += 2
    match_l = [-1] * nl
    match_r = [-1] * nr
    dist = [0] * nl

    def bfs() -> bool:
        q = collections.deque()
        found = False
        for u in range(nl):
            if match_l[u] == -1:
                dist[u] = 0
                q.append(u)
            else:
                dist[u] = -1
        while q:
            u = q.popleft()
            for v in adj[u]:
                w = match_r[v]
                if w == -1:
                    found = True
                elif dist[w] == -1:
                    dist[w] = dist[u] + 1
                    q.append(w)
        return found

    def dfs(u: int) -> bool:
        for v in adj[u]:
            w = match_r[v]
            if w == -1 or (dist[w] == dist[u] + 1 and dfs(w)):
                match_l[u] = v
                match_r[v] = u
                return True
        dist[u] = -1
        return False

    while bfs():
        for u in range(nl):
            if match_l[u] == -1:
                dfs(u)
    pairs = [(u, match_l[u]) for u in range(nl) if match_l[u] != -1]
    return "\n".join([str(len(pairs))] + [f"{u} {v}" for u, v in pairs]) + "\n"


def _verify_matching(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    toks = [int(x) for x in stdin_text.split()]
    nl, nr, m = toks[0], toks[1], toks[2]
    edge_set = {(toks[3 + 2 * i], toks[4 + 2 * i]) for i in range(m)}
    opt_k = int(oracle_out.splitlines()[0].strip())
    lines = [ln.strip() for ln in cand_out.splitlines() if ln.strip()]
    if not lines:
        return False, 0.0, "empty output"
    k = int(lines[0])
    if k != opt_k or len(lines) != 1 + k:
        return False, 0.0, f"expected {opt_k} matching pairs, got header={k} lines={len(lines)-1}"
    used_l: set[int] = set()
    used_r: set[int] = set()
    for ln in lines[1:]:
        u, v = map(int, ln.split())
        if (u, v) not in edge_set or u in used_l or v in used_r or not (0 <= u < nl and 0 <= v < nr):
            return False, 0.0, f"invalid or conflicting matching edge ({u}, {v})"
        used_l.add(u)
        used_r.add(v)
    return True, 1.0, "ok"


_MATCHING_PY = r"""
import collections, sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    nl, nr, m = toks[0], toks[1], toks[2]
    adj = [[] for _ in range(nl)]
    p = 3
    for _ in range(m): adj[toks[p]].append(toks[p+1]); p += 2
    ml = [-1]*nl; mr = [-1]*nr; dist = [0]*nl
    def bfs():
        q = collections.deque(); ok = False
        for u in range(nl):
            if ml[u] == -1: dist[u] = 0; q.append(u)
            else: dist[u] = -1
        while q:
            u = q.popleft()
            for v in adj[u]:
                w = mr[v]
                if w == -1: ok = True
                elif dist[w] == -1: dist[w] = dist[u] + 1; q.append(w)
        return ok
    def dfs(u):
        for v in adj[u]:
            w = mr[v]
            if w == -1 or (dist[w] == dist[u] + 1 and dfs(w)):
                ml[u] = v; mr[v] = u; return True
        dist[u] = -1; return False
    while bfs():
        for u in range(nl):
            if ml[u] == -1: dfs(u)
    pairs = [f"{u} {ml[u]}" for u in range(nl) if ml[u] != -1]
    sys.stdout.write("\n".join([str(len(pairs))] + pairs) + "\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 9. min_cost_max_flow — Successive Shortest Path MCMF (Potentials + Dijkstra)
# ---------------------------------------------------------------------------

def _gen_mcmf(rng: random.Random, n: int, variant: str) -> str:
    n = max(4, min(40, n))
    edges = []
    for u in range(n - 1):
        for _ in range(2):
            v = rng.randint(u + 1, n - 1)
            edges.append((u, v, rng.randint(1, 20), rng.randint(0, 100)))
    if variant == "parallel_costs":
        for _ in range(n):
            u = rng.randrange(0, n - 1)
            v = rng.randint(u + 1, n - 1)
            edges.append((u, v, rng.randint(1, 10), rng.randint(1, 50)))
    return "\n".join([f"{n} {len(edges)} 0 {n - 1}"] + [f"{u} {v} {c} {w}" for u, v, c, w in edges]) + "\n"


def _oracle_mcmf(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, m, s, t = toks[0], toks[1], toks[2], toks[3]
    adj: list[list[list[int]]] = [[] for _ in range(n)]
    p = 4
    for _ in range(m):
        u, v, cap, cost = toks[p], toks[p + 1], toks[p + 2], toks[p + 3]
        p += 4
        adj[u].append([v, cap, cost, len(adj[v])])
        adj[v].append([u, 0, -cost, len(adj[u]) - 1])
    pot = [0] * n
    flow = 0
    total_cost = 0
    inf = 10**18
    while True:
        dist = [inf] * n
        dist[s] = 0
        par_v = [-1] * n
        par_e = [-1] * n
        hp = [(0, s)]
        while hp:
            d, u = heapq.heappop(hp)
            if d != dist[u]:
                continue
            for ei, e in enumerate(adj[u]):
                v, cap, cost, _ = e
                if cap > 0:
                    nd = d + cost + pot[u] - pot[v]
                    if nd < dist[v]:
                        dist[v] = nd
                        par_v[v] = u
                        par_e[v] = ei
                        heapq.heappush(hp, (nd, v))
        if dist[t] == inf:
            break
        for i in range(n):
            if dist[i] < inf:
                pot[i] += dist[i]
        push = inf
        cur = t
        while cur != s:
            u = par_v[cur]
            e = adj[u][par_e[cur]]
            if e[1] < push:
                push = e[1]
            cur = u
        cur = t
        while cur != s:
            u = par_v[cur]
            e = adj[u][par_e[cur]]
            e[1] -= push
            adj[cur][e[3]][1] += push
            cur = u
        flow += push
        total_cost += push * pot[t]
    return f"{flow} {total_cost}\n"


_MCMF_PY = r"""
import heapq, sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, m, s, t = toks[0], toks[1], toks[2], toks[3]
    adj = [[] for _ in range(n)]
    p = 4
    for _ in range(m):
        u, v, cap, cost = toks[p], toks[p+1], toks[p+2], toks[p+3]; p += 4
        adj[u].append([v, cap, cost, len(adj[v])])
        adj[v].append([u, 0, -cost, len(adj[u]) - 1])
    pot = [0]*n; flow = 0; total_cost = 0; inf = 10**18
    while True:
        dist = [inf]*n; dist[s] = 0; pv = [-1]*n; pe = [-1]*n; hp = [(0, s)]
        while hp:
            d, u = heapq.heappop(hp)
            if d != dist[u]: continue
            for ei, e in enumerate(adj[u]):
                v, cap, cost, _ = e
                if cap > 0:
                    nd = d + cost + pot[u] - pot[v]
                    if nd < dist[v]:
                        dist[v] = nd; pv[v] = u; pe[v] = ei; heapq.heappush(hp, (nd, v))
        if dist[t] == inf: break
        for i in range(n):
            if dist[i] < inf: pot[i] += dist[i]
        push = inf; cur = t
        while cur != s:
            e = adj[pv[cur]][pe[cur]]
            if e[1] < push: push = e[1]
            cur = pv[cur]
        cur = t
        while cur != s:
            u = pv[cur]; e = adj[u][pe[cur]]
            e[1] -= push; adj[cur][e[3]][1] += push; cur = u
        flow += push; total_cost += push * pot[t]
    sys.stdout.write(f"{flow} {total_cost}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 10. lca_binary_lifting — Tree LCA + Weighted Path Distance Queries
# ---------------------------------------------------------------------------

def _gen_lca(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, n)
    q = max(4, n * 2)
    edges = []
    for i in range(1, n):
        p = i - 1 if variant == "deep_chain" else rng.randrange(0, i)
        edges.append((p, i, rng.randint(1, 10000)))
    queries = [(rng.randrange(n), rng.randrange(n)) for _ in range(q)]
    lines = [f"{n} {q}"] + [f"{u} {v} {w}" for u, v, w in edges] + [f"{u} {v}" for u, v in queries]
    return "\n".join(lines) + "\n"


def _oracle_lca(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, q = toks[0], toks[1]
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    p = 2
    for _ in range(n - 1):
        u, v, w = toks[p], toks[p + 1], toks[p + 2]
        p += 3
        adj[u].append((v, w))
        adj[v].append((u, w))
    lg = max(1, n.bit_length())
    up = [[0] * n for _ in range(lg)]
    depth = [0] * n
    dist = [0] * n
    order = [0]
    par = [-1] * n
    for u in order:
        for v, w in adj[u]:
            if v != par[u]:
                par[v] = u
                up[0][v] = u
                depth[v] = depth[u] + 1
                dist[v] = dist[u] + w
                order.append(v)
    for k in range(1, lg):
        prev = up[k - 1]
        cur = up[k]
        for i in range(n):
            cur[i] = prev[prev[i]]
    ans = []
    tot = 0
    for _ in range(q):
        u, v = toks[p], toks[p + 1]
        p += 2
        a, b = u, v
        if depth[a] < depth[b]:
            a, b = b, a
        diff = depth[a] - depth[b]
        for k in range(lg):
            if (diff >> k) & 1:
                a = up[k][a]
        if a != b:
            for k in range(lg - 1, -1, -1):
                if up[k][a] != up[k][b]:
                    a = up[k][a]
                    b = up[k][b]
            a = up[0][a]
        d = dist[u] + dist[v] - 2 * dist[a]
        ans.append(d ^ (a * 1315423911))
        tot += d
    return f"{_fnv(ans)} {tot}\n"


_LCA_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, q = toks[0], toks[1]
    adj = [[] for _ in range(n)]
    p = 2
    for _ in range(n - 1):
        u, v, w = toks[p], toks[p+1], toks[p+2]; p += 3
        adj[u].append((v, w)); adj[v].append((u, w))
    lg = max(1, n.bit_length())
    up = [[0]*n for _ in range(lg)]; depth = [0]*n; dist = [0]*n; par = [-1]*n
    order = [0]
    for u in order:
        for v, w in adj[u]:
            if v != par[u]:
                par[v] = u; up[0][v] = u; depth[v] = depth[u] + 1; dist[v] = dist[u] + w; order.append(v)
    for k in range(1, lg):
        prev = up[k-1]; cur = up[k]
        for i in range(n): cur[i] = prev[prev[i]]
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for _ in range(q):
        u, v = toks[p], toks[p+1]; p += 2
        a, b = u, v
        if depth[a] < depth[b]: a, b = b, a
        diff = depth[a] - depth[b]
        for k in range(lg):
            if (diff >> k) & 1: a = up[k][a]
        if a != b:
            for k in range(lg - 1, -1, -1):
                if up[k][a] != up[k][b]: a = up[k][a]; b = up[k][b]
            a = up[0][a]
        d = dist[u] + dist[v] - 2 * dist[a]
        tot += d
        h = ((h ^ ((d ^ (a * 1315423911)) & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 11. eulerian_path — Hierholzer Directed Eulerian Path + Property Verifier
# ---------------------------------------------------------------------------

def _gen_euler(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, n)
    m = max(n, n * 2)
    walk = [rng.randrange(n)]
    for _ in range(m):
        walk.append(rng.randrange(n))
    if variant == "circuit":
        walk[-1] = walk[0]
    elif variant == "path" and walk[-1] == walk[0]:
        walk[-1] = (walk[0] + rng.randrange(1, n)) % n
    edges = [(walk[i], walk[i + 1]) for i in range(len(walk) - 1)]
    if variant == "impossible":
        # Break degree balance drastically
        edges.extend([(0, 1), (0, 2), (0, 1)])
    rng.shuffle(edges)
    return "\n".join([f"{n} {len(edges)}"] + [f"{u} {v}" for u, v in edges]) + "\n"


def _oracle_euler(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, m = toks[0], toks[1]
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    outdeg = [0] * n
    p = 2
    for _ in range(m):
        u, v = toks[p], toks[p + 1]
        p += 2
        adj[u].append(v)
        outdeg[u] += 1
        indeg[v] += 1
    start = -1
    end_cnt = 0
    for i in range(n):
        diff = outdeg[i] - indeg[i]
        if diff == 1:
            if start != -1:
                return "IMPOSSIBLE\n"
            start = i
        elif diff == -1:
            end_cnt += 1
        elif diff != 0:
            return "IMPOSSIBLE\n"
    if (start == -1) != (end_cnt == 0) or end_cnt > 1:
        return "IMPOSSIBLE\n"
    if start == -1:
        start = next((i for i in range(n) if outdeg[i] > 0), 0)
    stk = [start]
    path: list[int] = []
    while stk:
        u = stk[-1]
        if adj[u]:
            stk.append(adj[u].pop())
        else:
            path.append(stk.pop())
    if len(path) != m + 1:
        return "IMPOSSIBLE\n"
    path.reverse()
    return "OK\n" + " ".join(map(str, path)) + "\n"


def _verify_euler(stdin_text: str, cand_out: str, oracle_out: str) -> tuple[bool, float, str]:
    toks = [int(x) for x in stdin_text.split()]
    n, m = toks[0], toks[1]
    expected_edges = collections.Counter((toks[2 + 2 * i], toks[3 + 2 * i]) for i in range(m))
    out = cand_out.split()
    if not out:
        return False, 0.0, "empty output"
    if oracle_out.strip() == "IMPOSSIBLE":
        return (True, 1.0, "ok") if out == ["IMPOSSIBLE"] else (False, 0.0, "expected IMPOSSIBLE")
    if out[0] != "OK" or len(out) != m + 2:
        return False, 0.0, f"expected OK + {m + 1} vertices"
    path = [int(x) for x in out[1:]]
    if any(v < 0 or v >= n for v in path):
        return False, 0.0, "vertex out of range"
    got_edges = collections.Counter((path[i], path[i + 1]) for i in range(m))
    if got_edges != expected_edges:
        return False, 0.0, "path edge multiset mismatch"
    return True, 1.0, "ok"


_EULER_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, m = toks[0], toks[1]
    adj = [[] for _ in range(n)]; indeg = [0]*n; outdeg = [0]*n
    p = 2
    for _ in range(m):
        u, v = toks[p], toks[p+1]; p += 2
        adj[u].append(v); outdeg[u] += 1; indeg[v] += 1
    start = -1; end_cnt = 0
    for i in range(n):
        d = outdeg[i] - indeg[i]
        if d == 1:
            if start != -1: sys.stdout.write("IMPOSSIBLE\n"); return
            start = i
        elif d == -1: end_cnt += 1
        elif d != 0: sys.stdout.write("IMPOSSIBLE\n"); return
    if (start == -1) != (end_cnt == 0) or end_cnt > 1:
        sys.stdout.write("IMPOSSIBLE\n"); return
    if start == -1: start = next((i for i in range(n) if outdeg[i] > 0), 0)
    stk = [start]; path = []
    while stk:
        u = stk[-1]
        if adj[u]: stk.append(adj[u].pop())
        else: path.append(stk.pop())
    if len(path) != m + 1:
        sys.stdout.write("IMPOSSIBLE\n"); return
    path.reverse()
    sys.stdout.write("OK\n" + " ".join(map(str, path)) + "\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 12. hld_path_max — Heavy-Light Decomposition (Tree Point Update + Path Max)
# ---------------------------------------------------------------------------

def _gen_hld(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, n)
    q = max(4, n * 2)
    vals = [rng.randint(-10000, 10000) for _ in range(n)]
    edges = [(i - 1 if variant == "chain" else rng.randrange(0, i), i) for i in range(1, n)]
    ops = []
    for _ in range(q):
        if rng.random() < 0.4:
            ops.append(f"U {rng.randrange(n)} {rng.randint(-10000, 10000)}")
        else:
            ops.append(f"Q {rng.randrange(n)} {rng.randrange(n)}")
    return "\n".join([f"{n} {q}", " ".join(map(str, vals))] + [f"{u} {v}" for u, v in edges] + ops) + "\n"


def _oracle_hld(stdin_text: str) -> str:
    toks = stdin_text.split()
    n, q = int(toks[0]), int(toks[1])
    vals = [int(x) for x in toks[2 : 2 + n]]
    p = 2 + n
    adj: list[list[int]] = [[] for _ in range(n)]
    for _ in range(n - 1):
        u, v = int(toks[p]), int(toks[p + 1])
        p += 2
        adj[u].append(v)
        adj[v].append(u)
    # Iterative HLD + iterative segment tree
    par = [-1] * n
    depth = [0] * n
    order = [0]
    for u in order:
        for v in adj[u]:
            if v != par[u]:
                par[v] = u
                depth[v] = depth[u] + 1
                order.append(v)
    sz = [1] * n
    heavy = [-1] * n
    for u in reversed(order):
        best = 0
        for v in adj[u]:
            if v != par[u]:
                sz[u] += sz[v]
                if sz[v] > best:
                    best = sz[v]
                    heavy[u] = v
    head = [0] * n
    pos = [0] * n
    cur_pos = 0
    stk = [(0, 0)]
    while stk:
        u, h = stk.pop()
        while u != -1:
            head[u] = h
            pos[u] = cur_pos
            cur_pos += 1
            for v in adj[u]:
                if v != par[u] and v != heavy[u]:
                    stk.append((v, v))
            u = heavy[u]
    seg_n = 1
    while seg_n < n:
        seg_n <<= 1
    neg_inf = -(10**18)
    seg = [neg_inf] * (2 * seg_n)
    for u in range(n):
        seg[seg_n + pos[u]] = vals[u]
    for i in range(seg_n - 1, 0, -1):
        seg[i] = seg[2 * i] if seg[2 * i] >= seg[2 * i + 1] else seg[2 * i + 1]

    def seg_upd(i: int, x: int) -> None:
        i += seg_n
        seg[i] = x
        i >>= 1
        while i:
            seg[i] = seg[2 * i] if seg[2 * i] >= seg[2 * i + 1] else seg[2 * i + 1]
            i >>= 1

    def seg_qry(l: int, r: int) -> int:
        res = neg_inf
        l += seg_n
        r += seg_n
        while l <= r:
            if l & 1:
                if seg[l] > res:
                    res = seg[l]
                l += 1
            if not (r & 1):
                if seg[r] > res:
                    res = seg[r]
                r -= 1
            l >>= 1
            r >>= 1
        return res

    ans = []
    tot = 0
    for _ in range(q):
        op = toks[p]
        a, b = int(toks[p + 1]), int(toks[p + 2])
        p += 3
        if op == "U":
            seg_upd(pos[a], b)
        else:
            u, v = a, b
            res = neg_inf
            while head[u] != head[v]:
                if depth[head[u]] < depth[head[v]]:
                    u, v = v, u
                cand = seg_qry(pos[head[u]], pos[u])
                if cand > res:
                    res = cand
                u = par[head[u]]
            if depth[u] > depth[v]:
                u, v = v, u
            cand = seg_qry(pos[u], pos[v])
            if cand > res:
                res = cand
            ans.append(res & _M64)
            tot += res
    return f"{_fnv(ans)} {tot}\n"


_HLD_PY = r"""
import sys
def main() -> None:
    toks = sys.stdin.read().split()
    n, q = int(toks[0]), int(toks[1])
    vals = [int(x) for x in toks[2 : 2 + n]]
    p = 2 + n
    adj = [[] for _ in range(n)]
    for _ in range(n - 1):
        u, v = int(toks[p]), int(toks[p+1]); p += 2
        adj[u].append(v); adj[v].append(u)
    par = [-1]*n; depth = [0]*n; order = [0]
    for u in order:
        for v in adj[u]:
            if v != par[u]: par[v] = u; depth[v] = depth[u] + 1; order.append(v)
    sz = [1]*n; heavy = [-1]*n
    for u in reversed(order):
        best = 0
        for v in adj[u]:
            if v != par[u]:
                sz[u] += sz[v]
                if sz[v] > best: best = sz[v]; heavy[u] = v
    head = [0]*n; pos = [0]*n; cp = 0; stk = [(0, 0)]
    while stk:
        u, h0 = stk.pop()
        while u != -1:
            head[u] = h0; pos[u] = cp; cp += 1
            for v in adj[u]:
                if v != par[u] and v != heavy[u]: stk.append((v, v))
            u = heavy[u]
    sn = 1
    while sn < n: sn <<= 1
    ninf = -(10**18); seg = [ninf]*(2*sn)
    for u in range(n): seg[sn + pos[u]] = vals[u]
    for i in range(sn - 1, 0, -1): seg[i] = seg[2*i] if seg[2*i] >= seg[2*i+1] else seg[2*i+1]
    def qry(l, r):
        res = ninf; l += sn; r += sn
        while l <= r:
            if l & 1:
                if seg[l] > res: res = seg[l]
                l += 1
            if not (r & 1):
                if seg[r] > res: res = seg[r]
                r -= 1
            l >>= 1; r >>= 1
        return res
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for _ in range(q):
        op = toks[p]; a, b = int(toks[p+1]), int(toks[p+2]); p += 3
        if op == "U":
            i = pos[a] + sn; seg[i] = b; i >>= 1
            while i: seg[i] = seg[2*i] if seg[2*i] >= seg[2*i+1] else seg[2*i+1]; i >>= 1
        else:
            u, v = a, b; res = ninf
            while head[u] != head[v]:
                if depth[head[u]] < depth[head[v]]: u, v = v, u
                c = qry(pos[head[u]], pos[u])
                if c > res: res = c
                u = par[head[u]]
            if depth[u] > depth[v]: u, v = v, u
            c = qry(pos[u], pos[v])
            if c > res: res = c
            tot += res; h = ((h ^ (res & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 13. lru_cache_sim — Exact O(1) LRU Cache
# ---------------------------------------------------------------------------

def _gen_lru(rng: random.Random, n: int, variant: str) -> str:
    cap = max(2, min(64, n // 4 + 2))
    q = max(8, n * 3)
    key_space = max(cap * 2, cap + 4) if variant != "hot_set" else cap + 2
    lines = [f"{cap} {q}"]
    for _ in range(q):
        r = rng.random()
        k = rng.randrange(key_space)
        if r < 0.45:
            lines.append(f"PUT {k} {rng.randint(-10000, 10000)}")
        elif r < 0.88:
            lines.append(f"GET {k}")
        else:
            lines.append(f"DEL {k}")
    return "\n".join(lines) + "\n"


def _oracle_lru(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    cap, q = map(int, lines[0].split())
    od: collections.OrderedDict[int, int] = collections.OrderedDict()
    ans = []
    tot = 0
    for ln in lines[1 : 1 + q]:
        parts = ln.split()
        op = parts[0]
        k = int(parts[1])
        if op == "PUT":
            v = int(parts[2])
            if k in od:
                od.move_to_end(k)
            od[k] = v
            if len(od) > cap:
                od.popitem(last=False)
        elif op == "GET":
            if k in od:
                od.move_to_end(k)
                val = od[k]
            else:
                val = -1
            ans.append(val & _M64)
            tot += val
        else:
            od.pop(k, None)
    return f"{_fnv(ans)} {tot} {len(od)}\n"


_LRU_PY = r"""
import collections, sys
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    cap, q = map(int, lines[0].split())
    od = collections.OrderedDict()
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for ln in lines[1 : 1 + q]:
        p = ln.split(); op = p[0]; k = int(p[1])
        if op == "PUT":
            if k in od: od.move_to_end(k)
            od[k] = int(p[2])
            if len(od) > cap: od.popitem(last=False)
        elif op == "GET":
            if k in od: od.move_to_end(k); v = od[k]
            else: v = -1
            tot += v; h = ((h ^ (v & mask)) * 1099511628211) & mask
        else: od.pop(k, None)
    sys.stdout.write(f"{h} {tot} {len(od)}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 14. lfu_cache_sim — Exact O(1) LFU Cache (LRU Tie-Breaking)
# ---------------------------------------------------------------------------

def _oracle_lfu(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    cap, q = map(int, lines[0].split())
    kv: dict[int, tuple[int, int]] = {}  # k -> (v, freq)
    buckets: dict[int, collections.OrderedDict[int, None]] = collections.defaultdict(collections.OrderedDict)
    min_f = 0

    def touch(k: int) -> int:
        nonlocal min_f
        v, f = kv[k]
        del buckets[f][k]
        if f == min_f and not buckets[f]:
            min_f += 1
        kv[k] = (v, f + 1)
        buckets[f + 1][k] = None
        return v

    ans = []
    tot = 0
    for ln in lines[1 : 1 + q]:
        parts = ln.split()
        op = parts[0]
        k = int(parts[1])
        if op == "PUT":
            v = int(parts[2])
            if cap <= 0:
                continue
            if k in kv:
                touch(k)
                kv[k] = (v, kv[k][1])
            else:
                if len(kv) >= cap:
                    evk, _ = buckets[min_f].popitem(last=False)
                    del kv[evk]
                kv[k] = (v, 1)
                buckets[1][k] = None
                min_f = 1
        elif op == "GET":
            val = touch(k) if k in kv else -1
            ans.append(val & _M64)
            tot += val
        else:
            if k in kv:
                _, f = kv.pop(k)
                buckets[f].pop(k, None)
                if f == min_f and not buckets[f] and kv:
                    min_f = min(fr for fr, bk in buckets.items() if bk)
    return f"{_fnv(ans)} {tot} {len(kv)}\n"


_LFU_PY = r"""
import collections, sys
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    cap, q = map(int, lines[0].split())
    kv = {}; buckets = collections.defaultdict(collections.OrderedDict); min_f = 0
    def touch(k):
        nonlocal min_f
        v, f = kv[k]; del buckets[f][k]
        if f == min_f and not buckets[f]: min_f += 1
        kv[k] = (v, f + 1); buckets[f + 1][k] = None; return v
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for ln in lines[1 : 1 + q]:
        p = ln.split(); op = p[0]; k = int(p[1])
        if op == "PUT":
            v = int(p[2])
            if cap <= 0: continue
            if k in kv: touch(k); kv[k] = (v, kv[k][1])
            else:
                if len(kv) >= cap:
                    evk, _ = buckets[min_f].popitem(last=False); del kv[evk]
                kv[k] = (v, 1); buckets[1][k] = None; min_f = 1
        elif op == "GET":
            v = touch(k) if k in kv else -1
            tot += v; h = ((h ^ (v & mask)) * 1099511628211) & mask
        else:
            if k in kv:
                _, f = kv.pop(k); buckets[f].pop(k, None)
                if f == min_f and not buckets[f] and kv:
                    min_f = min(fr for fr, bk in buckets.items() if bk)
    sys.stdout.write(f"{h} {tot} {len(kv)}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 15. treap_implicit — Range Reverse & Range Sum Queries (Implicit Treap/Rope)
# ---------------------------------------------------------------------------

def _gen_treap(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, n)
    q = max(4, n * 2)
    arr = [rng.randint(-1000, 1000) for _ in range(n)]
    ops = []
    for _ in range(q):
        l = rng.randrange(n)
        r = rng.randrange(l, n)
        if rng.random() < (0.65 if variant == "reverse_heavy" else 0.5):
            ops.append(f"R {l} {r}")
        else:
            ops.append(f"S {l} {r}")
    return "\n".join([f"{n} {q}", " ".join(map(str, arr))] + ops) + "\n"


def _oracle_treap(stdin_text: str) -> str:
    toks = stdin_text.split()
    n, q = int(toks[0]), int(toks[1])
    arr = [int(x) for x in toks[2 : 2 + n]]
    p = 2 + n
    ans = []
    tot = 0
    for _ in range(q):
        op = toks[p]
        l, r = int(toks[p + 1]), int(toks[p + 2])
        p += 3
        if op == "R":
            arr[l : r + 1] = arr[l : r + 1][::-1]
        else:
            s = sum(arr[l : r + 1])
            ans.append(s & _M64)
            tot += s
    return f"{_fnv(ans)} {tot}\n"


_TREAP_PY = r"""
import sys
def main() -> None:
    toks = sys.stdin.read().split()
    n, q = int(toks[0]), int(toks[1])
    arr = [int(x) for x in toks[2 : 2 + n]]
    p = 2 + n; h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for _ in range(q):
        op = toks[p]; l, r = int(toks[p+1]), int(toks[p+2]); p += 3
        if op == "R": arr[l:r+1] = arr[l:r+1][::-1]
        else:
            s = sum(arr[l:r+1]); tot += s
            h = ((h ^ (s & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 16. sparse_table_rmq — Static Range Minimum Query O(1)
# ---------------------------------------------------------------------------

def _gen_rmq(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, n)
    q = max(4, n * 3)
    if variant == "descending":
        arr = [n - i for i in range(n)]
    else:
        arr = [rng.randint(-10**9, 10**9) for _ in range(n)]
    qs = []
    for _ in range(q):
        l = rng.randrange(n)
        r = rng.randrange(l, n)
        qs.append(f"{l} {r}")
    return "\n".join([f"{n} {q}", " ".join(map(str, arr))] + qs) + "\n"


def _oracle_rmq(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, q = toks[0], toks[1]
    arr = toks[2 : 2 + n]
    k_max = n.bit_length()
    st = [arr]
    for k in range(1, k_max):
        prev = st[-1]
        step = 1 << (k - 1)
        st.append([prev[i] if prev[i] <= prev[i + step] else prev[i + step] for i in range(n - (1 << k) + 1)])
    p = 2 + n
    ans = []
    tot = 0
    for _ in range(q):
        l, r = toks[p], toks[p + 1]
        p += 2
        k = (r - l + 1).bit_length() - 1
        a, b = st[k][l], st[k][r - (1 << k) + 1]
        mn = a if a <= b else b
        ans.append(mn & _M64)
        tot += mn
    return f"{_fnv(ans)} {tot}\n"


_RMQ_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, q = toks[0], toks[1]; arr = toks[2 : 2 + n]
    st = [arr]
    for k in range(1, n.bit_length()):
        prev = st[-1]; step = 1 << (k - 1)
        st.append([prev[i] if prev[i] <= prev[i + step] else prev[i + step] for i in range(n - (1 << k) + 1)])
    p = 2 + n; h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for _ in range(q):
        l, r = toks[p], toks[p+1]; p += 2
        k = (r - l + 1).bit_length() - 1
        a, b = st[k][l], st[k][r - (1 << k) + 1]
        mn = a if a <= b else b
        tot += mn; h = ((h ^ (mn & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 17. monotonic_sliding_minmax — O(N) Sliding Window Min & Max
# ---------------------------------------------------------------------------

def _gen_sliding(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, n)
    k = max(1, min(n, n // 4 if variant != "tiny_window" else 3))
    arr = [rng.randint(-10**6, 10**6) for _ in range(n)]
    return f"{n} {k}\n" + " ".join(map(str, arr)) + "\n"


def _oracle_sliding(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, k = toks[0], toks[1]
    a = toks[2 : 2 + n]
    dq_min: collections.deque[int] = collections.deque()
    dq_max: collections.deque[int] = collections.deque()
    vals = []
    tot_span = 0
    for i, x in enumerate(a):
        while dq_min and a[dq_min[-1]] >= x:
            dq_min.pop()
        dq_min.append(i)
        if dq_min[0] <= i - k:
            dq_min.popleft()
        while dq_max and a[dq_max[-1]] <= x:
            dq_max.pop()
        dq_max.append(i)
        if dq_max[0] <= i - k:
            dq_max.popleft()
        if i >= k - 1:
            span = a[dq_max[0]] - a[dq_min[0]]
            tot_span += span
            vals.append(span & _M64)
    return f"{_fnv(vals)} {tot_span}\n"


_SLIDING_PY = r"""
import collections, sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, k = toks[0], toks[1]; a = toks[2 : 2 + n]
    dmn = collections.deque(); dmx = collections.deque()
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for i, x in enumerate(a):
        while dmn and a[dmn[-1]] >= x: dmn.pop()
        dmn.append(i)
        if dmn[0] <= i - k: dmn.popleft()
        while dmx and a[dmx[-1]] <= x: dmx.pop()
        dmx.append(i)
        if dmx[0] <= i - k: dmx.popleft()
        if i >= k - 1:
            sp = a[dmx[0]] - a[dmn[0]]
            tot += sp; h = ((h ^ (sp & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 18. trie_xor_max — Binary Trie Max Pairwise XOR Queries
# ---------------------------------------------------------------------------

def _gen_trie_xor(rng: random.Random, n: int, variant: str) -> str:
    q = max(4, n * 2)
    lines = [str(q), f"ADD {rng.getrandbits(30)}"]
    for _ in range(q - 1):
        if rng.random() < 0.5:
            lines.append(f"ADD {rng.getrandbits(30)}")
        else:
            lines.append(f"Q {rng.getrandbits(30)}")
    return "\n".join(lines) + "\n"


def _oracle_trie_xor(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    q = int(lines[0])
    # Flat binary trie
    ch0 = [-1]
    ch1 = [-1]

    def add(x: int) -> None:
        u = 0
        for b in range(29, -1, -1):
            if (x >> b) & 1:
                if ch1[u] == -1:
                    ch1[u] = len(ch0)
                    ch0.append(-1)
                    ch1.append(-1)
                u = ch1[u]
            else:
                if ch0[u] == -1:
                    ch0[u] = len(ch0)
                    ch0.append(-1)
                    ch1.append(-1)
                u = ch0[u]

    def qry(x: int) -> int:
        u = 0
        res = 0
        for b in range(29, -1, -1):
            bit = (x >> b) & 1
            if bit == 0:
                if ch1[u] != -1:
                    res |= 1 << b
                    u = ch1[u]
                else:
                    u = ch0[u]
            else:
                if ch0[u] != -1:
                    res |= 1 << b
                    u = ch0[u]
                else:
                    u = ch1[u]
        return res

    ans = []
    tot = 0
    for ln in lines[1 : 1 + q]:
        op, xs = ln.split()
        x = int(xs)
        if op == "ADD":
            add(x)
        else:
            v = qry(x)
            ans.append(v)
            tot += v
    return f"{_fnv(ans)} {tot}\n"


_TRIE_XOR_PY = r"""
import sys
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    q = int(lines[0]); c0 = [-1]; c1 = [-1]
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for ln in lines[1 : 1 + q]:
        op, xs = ln.split(); x = int(xs)
        if op == "ADD":
            u = 0
            for b in range(29, -1, -1):
                if (x >> b) & 1:
                    if c1[u] == -1: c1[u] = len(c0); c0.append(-1); c1.append(-1)
                    u = c1[u]
                else:
                    if c0[u] == -1: c0[u] = len(c0); c0.append(-1); c1.append(-1)
                    u = c0[u]
        else:
            u = 0; res = 0
            for b in range(29, -1, -1):
                if (x >> b) & 1:
                    if c0[u] != -1: res |= 1 << b; u = c0[u]
                    else: u = c1[u]
                else:
                    if c1[u] != -1: res |= 1 << b; u = c1[u]
                    else: u = c0[u]
            tot += res; h = ((h ^ res) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 19. median_heap_stream — Streaming Running Median (Two Heaps)
# ---------------------------------------------------------------------------

def _gen_median_stream(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, n)
    arr = [rng.randint(-10**7, 10**7) for _ in range(n)]
    return f"{n}\n" + " ".join(map(str, arr)) + "\n"


def _oracle_median_stream(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n = toks[0]
    lo: list[int] = []  # max-heap (negated)
    hi: list[int] = []  # min-heap
    ans = []
    tot = 0
    for x in toks[1 : 1 + n]:
        if not lo or x <= -lo[0]:
            heapq.heappush(lo, -x)
        else:
            heapq.heappush(hi, x)
        if len(lo) > len(hi) + 1:
            heapq.heappush(hi, -heapq.heappop(lo))
        elif len(hi) > len(lo):
            heapq.heappush(lo, -heapq.heappop(hi))
        med = -lo[0]  # lower median
        ans.append(med & _M64)
        tot += med
    return f"{_fnv(ans)} {tot}\n"


_MEDIAN_PY = r"""
import heapq, sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n = toks[0]; lo = []; hi = []
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for x in toks[1 : 1 + n]:
        if not lo or x <= -lo[0]: heapq.heappush(lo, -x)
        else: heapq.heappush(hi, x)
        if len(lo) > len(hi) + 1: heapq.heappush(hi, -heapq.heappop(lo))
        elif len(hi) > len(lo): heapq.heappush(lo, -heapq.heappop(hi))
        m = -lo[0]; tot += m; h = ((h ^ (m & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 20. interval_union_stab — Sweep-Line Interval Union Length + Max Overlap
# ---------------------------------------------------------------------------

def _gen_intervals(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, n)
    q = max(3, n)
    hi = max(20, n * 10)
    ivs = []
    for _ in range(n):
        l = rng.randint(0, hi)
        r = l + rng.randint(1, max(2, hi // 5))
        ivs.append(f"{l} {r}")
    pts = [str(rng.randint(0, hi + hi // 5)) for _ in range(q)]
    return "\n".join([f"{n} {q}"] + ivs + [" ".join(pts)]) + "\n"


def _oracle_intervals(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, q = toks[0], toks[1]
    ivs = [(toks[2 + 2 * i], toks[3 + 2 * i]) for i in range(n)]
    pts = toks[2 + 2 * n : 2 + 2 * n + q]
    ivs.sort()
    union_len = 0
    cur_l, cur_r = ivs[0]
    for l, r in ivs[1:]:
        if l <= cur_r:
            if r > cur_r:
                cur_r = r
        else:
            union_len += cur_r - cur_l
            cur_l, cur_r = l, r
    union_len += cur_r - cur_l
    starts = sorted(l for l, _ in ivs)
    ends = sorted(r for _, r in ivs)
    # Closed-open [l, r) stabbing count: #(l <= x) - #(r <= x)
    counts = [bisect.bisect_right(starts, x) - bisect.bisect_right(ends, x) for x in pts]
    return f"{union_len} {_fnv(counts)} {sum(counts)}\n"


_INTERVALS_PY = r"""
import bisect, sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, q = toks[0], toks[1]
    ivs = [(toks[2 + 2*i], toks[3 + 2*i]) for i in range(n)]
    pts = toks[2 + 2*n : 2 + 2*n + q]
    ivs.sort()
    ul = 0; cl, cr = ivs[0]
    for l, r in ivs[1:]:
        if l <= cr:
            if r > cr: cr = r
        else: ul += cr - cl; cl, cr = l, r
    ul += cr - cl
    st = sorted(l for l, _ in ivs); en = sorted(r for _, r in ivs)
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for x in pts:
        c = bisect.bisect_right(st, x) - bisect.bisect_right(en, x)
        tot += c; h = ((h ^ c) * 1099511628211) & mask
    sys.stdout.write(f"{ul} {h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 21. kth_subarray_order — Range K-th Smallest Order Statistic (Merge-Sort Tree)
# ---------------------------------------------------------------------------

def _gen_kth(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, n)
    q = max(4, n * 2)
    arr = [rng.randint(-10**6, 10**6) for _ in range(n)]
    qs = []
    for _ in range(q):
        l = rng.randrange(n)
        r = rng.randrange(l, n)
        k = rng.randint(1, r - l + 1)
        qs.append(f"{l} {r} {k}")
    return "\n".join([f"{n} {q}", " ".join(map(str, arr))] + qs) + "\n"


def _oracle_kth(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, q = toks[0], toks[1]
    arr = toks[2 : 2 + n]
    # Coordinate-compressed wavelet / sorted-position binary search (fast in Python).
    uniq = sorted(set(arr))
    comp = [bisect.bisect_left(uniq, x) for x in arr]
    # Merge-sort tree over compressed indices
    sn = 1
    while sn < n:
        sn <<= 1
    tree: list[list[int]] = [[] for _ in range(2 * sn)]
    for i, v in enumerate(comp):
        tree[sn + i] = [v]
    for i in range(sn - 1, 0, -1):
        a, b = tree[2 * i], tree[2 * i + 1]
        if a and b:
            tree[i] = sorted(a + b)
        else:
            tree[i] = a or b
    p = 2 + n
    ans = []
    tot = 0
    u_len = len(uniq)
    for _ in range(q):
        l, r, k = toks[p], toks[p + 1], toks[p + 2]
        p += 3
        nodes = []
        li, ri = l + sn, r + sn
        while li <= ri:
            if li & 1:
                nodes.append(tree[li])
                li += 1
            if not (ri & 1):
                nodes.append(tree[ri])
                ri -= 1
            li >>= 1
            ri >>= 1
        lo, hi = 0, u_len - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            cnt = sum(bisect.bisect_right(nd, mid) for nd in nodes)
            if cnt >= k:
                hi = mid
            else:
                lo = mid + 1
        val = uniq[lo]
        ans.append(val & _M64)
        tot += val
    return f"{_fnv(ans)} {tot}\n"


_KTH_PY = r"""
import bisect, sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, q = toks[0], toks[1]; arr = toks[2 : 2 + n]
    uniq = sorted(set(arr)); comp = [bisect.bisect_left(uniq, x) for x in arr]
    sn = 1
    while sn < n: sn <<= 1
    tr = [[] for _ in range(2 * sn)]
    for i, v in enumerate(comp): tr[sn + i] = [v]
    for i in range(sn - 1, 0, -1):
        a, b = tr[2*i], tr[2*i+1]
        tr[i] = sorted(a + b) if (a and b) else (a or b)
    p = 2 + n; h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0; ulen = len(uniq)
    for _ in range(q):
        l, r, k = toks[p], toks[p+1], toks[p+2]; p += 3
        nds = []; li, ri = l + sn, r + sn
        while li <= ri:
            if li & 1: nds.append(tr[li]); li += 1
            if not (ri & 1): nds.append(tr[ri]); ri -= 1
            li >>= 1; ri >>= 1
        lo, hi = 0, ulen - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if sum(bisect.bisect_right(nd, mid) for nd in nds) >= k: hi = mid
            else: lo = mid + 1
        v = uniq[lo]; tot += v; h = ((h ^ (v & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 22. kd_nearest_2d — 2D Exact Nearest-Neighbor Queries (KD-Tree)
# ---------------------------------------------------------------------------

def _gen_kd2d(rng: random.Random, n: int, variant: str) -> str:
    n = max(3, n)
    q = max(4, n)
    pts = [(rng.randint(-10000, 10000), rng.randint(-10000, 10000)) for _ in range(n)]
    qs = [(rng.randint(-10000, 10000), rng.randint(-10000, 10000)) for _ in range(q)]
    return "\n".join([f"{n} {q}"] + [f"{x} {y}" for x, y in pts] + [f"{x} {y}" for x, y in qs]) + "\n"


def _oracle_kd2d(stdin_text: str) -> str:
    toks = [int(x) for x in stdin_text.split()]
    n, q = toks[0], toks[1]
    pts = [(toks[2 + 2 * i], toks[3 + 2 * i]) for i in range(n)]
    p = 2 + 2 * n

    def build(arr: list[tuple[int, int]], depth: int):
        if not arr:
            return None
        ax = depth & 1
        arr.sort(key=lambda pt: pt[ax])
        mid = len(arr) >> 1
        return (arr[mid][0], arr[mid][1], ax, build(arr[:mid], depth + 1), build(arr[mid + 1 :], depth + 1))

    root = build(pts, 0)
    ans = []
    tot = 0
    for _ in range(q):
        qx, qy = toks[p], toks[p + 1]
        p += 2
        best = 10**30

        def search(node) -> None:
            nonlocal best
            if node is None:
                return
            nx, ny, ax, left, right = node
            dx, dy = qx - nx, qy - ny
            d2 = dx * dx + dy * dy
            if d2 < best:
                best = d2
            diff = dx if ax == 0 else dy
            near, far = (left, right) if diff <= 0 else (right, left)
            search(near)
            if diff * diff < best:
                search(far)

        search(root)
        ans.append(best & _M64)
        tot += best
    return f"{_fnv(ans)} {tot}\n"


_KD2D_PY = r"""
import sys
def main() -> None:
    toks = [int(x) for x in sys.stdin.read().split()]
    n, q = toks[0], toks[1]
    pts = [(toks[2 + 2*i], toks[3 + 2*i]) for i in range(n)]
    p = 2 + 2*n
    def build(arr, d):
        if not arr: return None
        ax = d & 1; arr.sort(key=lambda pt: pt[ax]); mid = len(arr) >> 1
        return (arr[mid][0], arr[mid][1], ax, build(arr[:mid], d + 1), build(arr[mid + 1:], d + 1))
    root = build(pts, 0)
    h, mask, tot = 14695981039346656037, (1 << 64) - 1, 0
    for _ in range(q):
        qx, qy = toks[p], toks[p+1]; p += 2
        best = 10**30
        stk = [root]
        while stk:
            nd = stk.pop()
            if nd is None: continue
            nx, ny, ax, lt, rt = nd
            dx, dy = qx - nx, qy - ny
            d2 = dx*dx + dy*dy
            if d2 < best: best = d2
            diff = dx if ax == 0 else dy
            near, far = (lt, rt) if diff <= 0 else (rt, lt)
            if diff * diff < best: stk.append(far)
            stk.append(near)
        tot += best; h = ((h ^ (best & mask)) * 1099511628211) & mask
    sys.stdout.write(f"{h} {tot}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 23. z_algorithm — Linear Z-Function Checksum & Longest Proper Border
# ---------------------------------------------------------------------------

def _gen_z(rng: random.Random, n: int, variant: str) -> str:
    n = max(4, n)
    if variant == "periodic":
        unit = "".join(rng.choice("ab") for _ in range(max(2, min(7, n // 3))))
        s = (unit * (n // len(unit) + 2))[:n]
    else:
        s = "".join(rng.choice("abcd") for _ in range(n))
    return s + "\n"


def _oracle_z(stdin_text: str) -> str:
    s = stdin_text.strip()
    n = len(s)
    z = [0] * n
    l = r = 0
    for i in range(1, n):
        if i <= r:
            z[i] = min(r - i + 1, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] - 1 > r:
            l, r = i, i + z[i] - 1
    border = max((z[i] for i in range(1, n) if i + z[i] == n), default=0)
    return f"{_fnv(z)} {border} {sum(z)}\n"


_Z_PY = r"""
import sys
def main() -> None:
    s = sys.stdin.read().strip(); n = len(s); z = [0] * n
    l = r = 0
    for i in range(1, n):
        if i <= r: z[i] = min(r - i + 1, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]: z[i] += 1
        if i + z[i] - 1 > r: l, r = i, i + z[i] - 1
    border = max((z[i] for i in range(1, n) if i + z[i] == n), default=0)
    h, mask = 14695981039346656037, (1 << 64) - 1
    for v in z: h = ((h ^ v) * 1099511628211) & mask
    sys.stdout.write(f"{h} {border} {sum(z)}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 24. manacher_palindromes — Linear Longest Palindrome & Total Count
# ---------------------------------------------------------------------------

def _gen_manacher(rng: random.Random, n: int, variant: str) -> str:
    n = max(4, n)
    if variant == "pal_heavy":
        half = "".join(rng.choice("abc") for _ in range(n // 2))
        s = (half + half[::-1] + "a")[:n]
    else:
        s = "".join(rng.choice("abc") for _ in range(n))
    return s + "\n"


def _oracle_manacher(stdin_text: str) -> str:
    s = stdin_text.strip()
    n = len(s)
    d1 = [0] * n
    l, r = 0, -1
    for i in range(n):
        k = 1 if i > r else min(d1[l + r - i], r - i + 1)
        while 0 <= i - k and i + k < n and s[i - k] == s[i + k]:
            k += 1
        d1[i] = k
        if i + k - 1 > r:
            l, r = i - k + 1, i + k - 1
    d2 = [0] * n
    l, r = 0, -1
    for i in range(n):
        k = 0 if i > r else min(d2[l + r - i + 1], r - i + 1)
        while 0 <= i - k - 1 and i + k < n and s[i - k - 1] == s[i + k]:
            k += 1
        d2[i] = k
        if i + k - 1 > r:
            l, r = i - k, i + k - 1
    longest = max(max(2 * k - 1 for k in d1), max(2 * k for k in d2)) if n else 0
    total = sum(d1) + sum(d2)
    return f"{longest} {total}\n"


_MANACHER_PY = r"""
import sys
def main() -> None:
    s = sys.stdin.read().strip(); n = len(s)
    d1 = [0]*n; l, r = 0, -1
    for i in range(n):
        k = 1 if i > r else min(d1[l + r - i], r - i + 1)
        while 0 <= i - k and i + k < n and s[i - k] == s[i + k]: k += 1
        d1[i] = k
        if i + k - 1 > r: l, r = i - k + 1, i + k - 1
    d2 = [0]*n; l, r = 0, -1
    for i in range(n):
        k = 0 if i > r else min(d2[l + r - i + 1], r - i + 1)
        while 0 <= i - k - 1 and i + k < n and s[i - k - 1] == s[i + k]: k += 1
        d2[i] = k
        if i + k - 1 > r: l, r = i - k, i + k - 1
    longest = max(max(2*k - 1 for k in d1), max(2*k for k in d2)) if n else 0
    sys.stdout.write(f"{longest} {sum(d1) + sum(d2)}\n")
if __name__ == "__main__": main()
""".strip()


# ---------------------------------------------------------------------------
# 25. aho_corasick_multi — Multi-Pattern Automaton Occurrence Count
# ---------------------------------------------------------------------------

def _gen_ac(rng: random.Random, n: int, variant: str) -> str:
    k = max(2, min(40, n // 4 + 2))
    pats = ["".join(rng.choice("abcd") for _ in range(rng.randint(2, 6))) for _ in range(k)]
    txt = "".join(rng.choice("abcd") for _ in range(max(10, n * 4)))
    return "\n".join([str(k)] + pats + [txt]) + "\n"


def _oracle_ac(stdin_text: str) -> str:
    lines = [ln.strip() for ln in stdin_text.splitlines() if ln.strip()]
    k = int(lines[0])
    pats = lines[1 : 1 + k]
    txt = lines[1 + k]
    nxt: list[dict[str, int]] = [{}]
    out_cnt = [0]
    for pat in pats:
        u = 0
        for ch in pat:
            if ch not in nxt[u]:
                nxt[u][ch] = len(nxt)
                nxt.append({})
                out_cnt.append(0)
            u = nxt[u][ch]
        out_cnt[u] += 1
    fail = [0] * len(nxt)
    q = collections.deque()
    for ch, v in nxt[0].items():
        q.append(v)
    while q:
        u = q.popleft()
        for ch, v in nxt[u].items():
            f = fail[u]
            while f and ch not in nxt[f]:
                f = fail[f]
            fail[v] = nxt[f].get(ch, 0)
            out_cnt[v] += out_cnt[fail[v]]
            q.append(v)
    u = 0
    tot = 0
    h = _FNV_OFF
    for i, ch in enumerate(txt):
        while u and ch not in nxt[u]:
            u = fail[u]
        u = nxt[u].get(ch, 0)
        if out_cnt[u]:
            tot += out_cnt[u]
            h = ((h ^ ((i + 1) * out_cnt[u])) * _FNV_PRI) & _M64
    return f"{tot} {h}\n"


_AC_PY = r"""
import collections, sys
def main() -> None:
    lines = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    k = int(lines[0]); pats = lines[1 : 1 + k]; txt = lines[1 + k]
    nxt = [{}]; oc = [0]
    for pat in pats:
        u = 0
        for ch in pat:
            if ch not in nxt[u]: nxt[u][ch] = len(nxt); nxt.append({}); oc.append(0)
            u = nxt[u][ch]
        oc[u] += 1
    fail = [0] * len(nxt); q = collections.deque(nxt[0].values())
    while q:
        u = q.popleft()
        for ch, v in nxt[u].items():
            f = fail[u]
            while f and ch not in nxt[f]: f = fail[f]
            fail[v] = nxt[f].get(ch, 0); oc[v] += oc[fail[v]]; q.append(v)
    u = 0; tot = 0; h, mask = 14695981039346656037, (1 << 64) - 1
    for i, ch in enumerate(txt):
        while u and ch not in nxt[u]: u = fail[u]
        u = nxt[u].get(ch, 0)
        if oc[u]: tot += oc[u]; h = ((h ^ ((i + 1) * oc[u])) * 1099511628211) & mask
    sys.stdout.write(f"{tot} {h}\n")
if __name__ == "__main__": main()
""".strip()


CORE_GRAPHS_DS_CATALOG: dict[str, AlgoProblem] = {
    "topo_sort_lex": AlgoProblem(
        problem_id="topo_sort_lex", category="graphs",
        title="Lexicographically Smallest Topological Sort (Kahn Min-Heap)",
        statement="Read `N M` + M directed edges `u v` (0..N-1). Print `IMPOSSIBLE` if a cycle exists, else `OK <fnv1a_order> <first> <last>` for the lex-smallest topological order.",
        edge_sizes=(4, 16, 64), bench_size=4000, variants=("dag_sparse", "cycle_injected"),
        generate=_gen_topo, oracle=_oracle_topo, references={"python": _TOPO_PY},
    ),
    "mst_kruskal": AlgoProblem(
        problem_id="mst_kruskal", category="graphs",
        title="Minimum Spanning Forest (Kruskal DSU, 64-bit Weights)",
        statement="Read `N M` + M undirected weighted edges `u v w`. Print `<min_spanning_forest_weight> <connected_component_count>`.",
        edge_sizes=(4, 16, 64), bench_size=4000, variants=("connected", "disconnected"),
        generate=_gen_mst, oracle=_oracle_mst, references={"python": _MST_PY},
    ),
    "dsu_rollback": AlgoProblem(
        problem_id="dsu_rollback", category="data_structures",
        title="Union-Find with Rollback Snapshots (Dynamic Connectivity)",
        statement="Read `N Q` + Q ops: `U u v`, `Q u v` (records `(same?1:0)*1000003 + num_components`), `SNAP`, `ROLLBACK` (revert to last snapshot). Print `<fnv1a_of_Q> <sum_of_Q>`.",
        edge_sizes=(4, 16, 64), bench_size=3000, variants=("balanced", "rollback_heavy"),
        generate=_gen_dsu_rb, oracle=_oracle_dsu_rb, references={"python": _DSU_RB_PY},
    ),
    "bellman_ford_neg": AlgoProblem(
        problem_id="bellman_ford_neg", category="graphs",
        title="Bellman-Ford Shortest Paths with Negative Edges & Cycle Detection",
        statement="Read `N M src` + M directed edges `u v w` (negative w allowed). Print `NEG_CYCLE` if a reachable negative cycle exists, else `OK <fnv1a_dist_u64> <reachable_count>` (2^64-1 for unreachable).",
        edge_sizes=(4, 16, 48), bench_size=140, variants=("no_neg_cycle", "neg_cycle", "unreachable_neg_cycle"),
        generate=_gen_bf, oracle=_oracle_bf, references={"python": _BF_PY},
    ),
    "floyd_warshall_apsp": AlgoProblem(
        problem_id="floyd_warshall_apsp", category="graphs",
        title="Floyd-Warshall All-Pairs Shortest Paths + Negative Cycle Detection",
        statement="Read `N M` + M directed edges `u v w`. Print `NEG_CYCLE` if any negative cycle exists, else `OK <fnv1a_rowmajor_dist_u64> <reachable_pairs>` (2^64-1 for unreachable).",
        edge_sizes=(4, 12, 24), bench_size=55, variants=("valid_apsp", "neg_cycle"),
        generate=_gen_fw, oracle=_oracle_fw, references={"python": _FW_PY},
    ),
    "bridges_articulation": AlgoProblem(
        problem_id="bridges_articulation", category="graphs",
        title="Tarjan Bridges & Articulation Points (Undirected Multigraphs)",
        statement="Read `N M` + M undirected edges `u v` (indexed 0..M-1; parallel edges & self-loops allowed). Print `<num_bridges> <num_articulation_pts> <fnv1a_sorted_bridge_ids> <fnv1a_sorted_art_vertices>`.",
        edge_sizes=(4, 16, 64), bench_size=3500, variants=("random", "barbell_bridges", "parallel_edges"),
        generate=_gen_bridges, oracle=_oracle_bridges, references={"python": _BRIDGES_PY},
    ),
    "two_sat": AlgoProblem(
        problem_id="two_sat", category="graphs",
        title="2-SAT Implication Graph Solver (Property-Verified)",
        statement="Read `N M` + M clauses `a b` (1..N positive, -N..-1 negated). Print `UNSAT` or `SAT` followed by N space-separated bits (0 or 1) satisfying every clause.",
        edge_sizes=(4, 16, 64), bench_size=2500, variants=("planted_sat", "unsat_forced"),
        generate=_gen_two_sat, oracle=_oracle_two_sat, verify=_verify_two_sat, references={"python": _TWO_SAT_PY},
    ),
    "hopcroft_karp_matching": AlgoProblem(
        problem_id="hopcroft_karp_matching", category="graphs",
        title="Maximum Bipartite Matching (Hopcroft-Karp, Property-Verified)",
        statement="Read `NL NR M` + M bipartite edges `u v` (0<=u<NL, 0<=v<NR). Print max matching size K, followed by K lines `u v` of vertex-disjoint edges from the input.",
        edge_sizes=(4, 16, 48), bench_size=400, variants=("balanced", "skewed"),
        generate=_gen_matching, oracle=_oracle_matching, verify=_verify_matching, references={"python": _MATCHING_PY},
    ),
    "min_cost_max_flow": AlgoProblem(
        problem_id="min_cost_max_flow", category="graphs",
        title="Min-Cost Max-Flow (Successive Shortest Augmenting Path)",
        statement="Read `N M S T` + M directed edges `u v cap cost` (cost >= 0). Print `<max_flow> <min_total_cost>`.",
        edge_sizes=(5, 12, 20), bench_size=36, variants=("dag_flow", "parallel_costs"),
        generate=_gen_mcmf, oracle=_oracle_mcmf, references={"python": _MCMF_PY},
    ),
    "lca_binary_lifting": AlgoProblem(
        problem_id="lca_binary_lifting", category="graphs",
        title="Tree LCA & Weighted Path Distance (Binary Lifting)",
        statement="Read `N Q`, N-1 weighted tree edges `u v w` (root=0), then Q queries `u v`. Let d=dist(u,v), a=lca(u,v); hash `d ^ (a*1315423911)` (mod 2^64). Print `<fnv1a_hash> <sum_of_d>`.",
        edge_sizes=(4, 16, 64), bench_size=3000, variants=("random_tree", "deep_chain"),
        generate=_gen_lca, oracle=_oracle_lca, references={"python": _LCA_PY},
    ),
    "eulerian_path": AlgoProblem(
        problem_id="eulerian_path", category="graphs",
        title="Directed Eulerian Path / Circuit (Hierholzer, Property-Verified)",
        statement="Read `N M` + M directed edges `u v`. Print `IMPOSSIBLE` if no Eulerian path exists, else `OK` followed by M+1 space-separated vertices traversing every edge exactly once.",
        edge_sizes=(4, 12, 48), bench_size=2000, variants=("path", "circuit", "impossible"),
        generate=_gen_euler, oracle=_oracle_euler, verify=_verify_euler, references={"python": _EULER_PY},
    ),
    "hld_path_max": AlgoProblem(
        problem_id="hld_path_max", category="graphs",
        title="Heavy-Light Decomposition (Tree Point Update + Path Max)",
        statement="Read `N Q`, N initial node values, N-1 tree edges, then Q ops: `U u val` (set node u) or `Q u v` (max node value on path u..v). Print `<fnv1a_of_Q> <sum_of_Q>`.",
        edge_sizes=(4, 16, 64), bench_size=2000, variants=("random_tree", "chain"),
        generate=_gen_hld, oracle=_oracle_hld, references={"python": _HLD_PY},
    ),
    "lru_cache_sim": AlgoProblem(
        problem_id="lru_cache_sim", category="data_structures",
        title="Exact O(1) LRU Cache Simulator (PUT / GET / DEL)",
        statement="Read `cap Q` + Q ops: `PUT k v`, `GET k` (-1 if missing), `DEL k`. Evict least-recently-used key when size exceeds cap. Print `<fnv1a_of_GET> <sum_of_GET> <final_size>`.",
        edge_sizes=(8, 32, 128), bench_size=3000, variants=("uniform", "hot_set"),
        generate=_gen_lru, oracle=_oracle_lru, references={"python": _LRU_PY},
    ),
    "lfu_cache_sim": AlgoProblem(
        problem_id="lfu_cache_sim", category="data_structures",
        title="Exact O(1) LFU Cache Simulator (LRU Tie-Breaking)",
        statement="Read `cap Q` + Q ops: `PUT k v`, `GET k` (-1 if missing), `DEL k`. Evict least-frequently-used key (LRU breaks ties). Print `<fnv1a_of_GET> <sum_of_GET> <final_size>`.",
        edge_sizes=(8, 32, 128), bench_size=3000, variants=("uniform", "hot_set"),
        generate=_gen_lru, oracle=_oracle_lfu, references={"python": _LFU_PY},
    ),
    "treap_implicit": AlgoProblem(
        problem_id="treap_implicit", category="data_structures",
        title="Sequence Range Reverse & Range Sum (Implicit Treap / Rope)",
        statement="Read `N Q`, N integers, then Q ops (0-indexed inclusive): `R l r` reverses a[l..r]; `S l r` computes sum(a[l..r]). Print `<fnv1a_of_S> <sum_of_S>`.",
        edge_sizes=(4, 16, 64), bench_size=600, variants=("mixed", "reverse_heavy"),
        generate=_gen_treap, oracle=_oracle_treap, references={"python": _TREAP_PY},
    ),
    "sparse_table_rmq": AlgoProblem(
        problem_id="sparse_table_rmq", category="data_structures",
        title="Static Range Minimum Query (Sparse Table O(1) Query)",
        statement="Read `N Q`, N integers, then Q inclusive queries `l r` (0-indexed). Print `<fnv1a_of_mins> <sum_of_mins>`.",
        edge_sizes=(4, 32, 128), bench_size=4000, variants=("random", "descending"),
        generate=_gen_rmq, oracle=_oracle_rmq, references={"python": _RMQ_PY},
    ),
    "monotonic_sliding_minmax": AlgoProblem(
        problem_id="monotonic_sliding_minmax", category="data_structures",
        title="Sliding Window Min/Max Span (O(N) Monotonic Deque)",
        statement="Read `N K` + N integers. For each contiguous window of length K compute `span = max - min`. Print `<fnv1a_of_spans> <sum_of_spans>`.",
        edge_sizes=(5, 32, 128), bench_size=12000, variants=("random", "tiny_window"),
        generate=_gen_sliding, oracle=_oracle_sliding, references={"python": _SLIDING_PY},
    ),
    "trie_xor_max": AlgoProblem(
        problem_id="trie_xor_max", category="data_structures",
        title="Binary Trie Maximum Pairwise XOR Queries",
        statement="Read Q ops: `ADD x` inserts 30-bit unsigned x; `Q x` outputs max(x XOR y) over inserted y. Print `<fnv1a_of_Q> <sum_of_Q>`.",
        edge_sizes=(6, 32, 128), bench_size=2500, variants=("uniform",),
        generate=_gen_trie_xor, oracle=_oracle_trie_xor, references={"python": _TRIE_XOR_PY},
    ),
    "median_heap_stream": AlgoProblem(
        problem_id="median_heap_stream", category="data_structures",
        title="Streaming Running Lower-Median (Two-Heap Priority Queue)",
        statement="Read N + N integers. After inserting each element (1..N), record the lower median (element at index (k-1)//2 of sorted prefix). Print `<fnv1a_of_medians> <sum_of_medians>`.",
        edge_sizes=(4, 32, 128), bench_size=8000, variants=("uniform",),
        generate=_gen_median_stream, oracle=_oracle_median_stream, references={"python": _MEDIAN_PY},
    ),
    "interval_union_stab": AlgoProblem(
        problem_id="interval_union_stab", category="data_structures",
        title="Interval Union Length & Point-Stabbing Sweep-Line",
        statement="Read `N Q`, N half-open intervals `[l, r)`, then Q query points x. For each x count intervals with l <= x < r. Print `<union_length> <fnv1a_of_counts> <sum_of_counts>`.",
        edge_sizes=(4, 32, 128), bench_size=5000, variants=("uniform",),
        generate=_gen_intervals, oracle=_oracle_intervals, references={"python": _INTERVALS_PY},
    ),
    "kth_subarray_order": AlgoProblem(
        problem_id="kth_subarray_order", category="data_structures",
        title="Static Subarray K-th Smallest Order Statistic (Merge-Sort / Persistent Tree)",
        statement="Read `N Q`, N integers, then Q queries `l r k` (0-indexed inclusive, 1-indexed k). Print `<fnv1a_of_answers> <sum_of_answers>`.",
        edge_sizes=(4, 16, 64), bench_size=600, variants=("uniform",),
        generate=_gen_kth, oracle=_oracle_kth, references={"python": _KTH_PY},
    ),
    "kd_nearest_2d": AlgoProblem(
        problem_id="kd_nearest_2d", category="data_structures",
        title="2D Exact Nearest-Neighbor Search (KD-Tree)",
        statement="Read `N Q`, N integer points `(x, y)`, then Q query points `(qx, qy)`. Compute minimum squared Euclidean distance to the set for each query. Print `<fnv1a_of_d2> <sum_of_d2>`.",
        edge_sizes=(4, 16, 64), bench_size=800, variants=("uniform",),
        generate=_gen_kd2d, oracle=_oracle_kd2d, references={"python": _KD2D_PY},
    ),
    "z_algorithm": AlgoProblem(
        problem_id="z_algorithm", category="strings",
        title="Linear Z-Function Checksum & Longest Proper Border",
        statement="Read a lowercase string S of length N. Compute Z-array (Z[0]=0). Print `<fnv1a_of_Z> <longest_proper_border_len> <sum_of_Z>`.",
        edge_sizes=(6, 32, 128), bench_size=15000, variants=("random", "periodic"),
        generate=_gen_z, oracle=_oracle_z, references={"python": _Z_PY},
    ),
    "manacher_palindromes": AlgoProblem(
        problem_id="manacher_palindromes", category="strings",
        title="Linear Manacher Longest Palindrome & Total Palindromic Substrings",
        statement="Read a lowercase string S. Print `<longest_palindromic_substring_len> <total_palindromic_substring_count>`.",
        edge_sizes=(6, 32, 128), bench_size=12000, variants=("random", "pal_heavy"),
        generate=_gen_manacher, oracle=_oracle_manacher, references={"python": _MANACHER_PY},
    ),
    "aho_corasick_multi": AlgoProblem(
        problem_id="aho_corasick_multi", category="strings",
        title="Multi-Pattern Aho-Corasick Automaton Match Counter",
        statement="Read K, K patterns, and text T. At each 0-based text index i where c_i > 0 patterns end, add c_i to total and hash `(i+1)*c_i` via FNV-1a. Print `<total_matches> <fnv1a_hash>`.",
        edge_sizes=(8, 32, 128), bench_size=4000, variants=("uniform",),
        generate=_gen_ac, oracle=_oracle_ac, references={"python": _AC_PY},
    ),
}

ALGO_CATALOG.update(CORE_GRAPHS_DS_CATALOG)

__all__ = ["CORE_GRAPHS_DS_CATALOG"]

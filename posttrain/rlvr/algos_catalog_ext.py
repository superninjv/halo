"""Extended production Algorithms & Data Structures catalog across C, C++, Python, Rust, and Go.

Adds four harder, non-naive production problems on top of ``algos_multilang``'s initial four:
5. ``tarjan_scc`` — Iterative Tarjan Strongly Connected Components + condensation edge/size stats
   (tests stack safety on long chains, self-loops, multi-edges, and disconnected subgraphs).
6. ``dinic_maxflow`` — Dinic's Maximum Flow with current-arc optimization & 64-bit capacities
   (tests layered networks, anti-Edmonds-Karp diamonds, parallel edges, and 64-bit overflow safety).
7. ``lazy_segtree`` — Lazy-Propagation Segment Tree for range affine updates ``a <- mul*a + add (mod 998244353)``
   and range sum queries (tests tag composition order, zero-multiplier overwrites, and flat array layout).
8. ``suffix_array_lcp`` — O(N log N) Suffix Array + Kasai's O(N) LCP Array (distinct substrings,
   longest repeated substring, and FNV-1a checksum of SA; adversarial all-equal & Fibonacci strings).

Also supplies verified slow naive baselines (``SLOW_BASELINES``) for ``mode="optimize"`` RLVR tasks.
"""

from __future__ import annotations

import collections
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .algos_multilang import AlgoProblem

_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211
_MASK64 = (1 << 64) - 1
_MOD = 998244353


def _fnv1a_u64(values) -> int:
    h = _FNV_OFFSET
    for v in values:
        h = ((h ^ (v & _MASK64)) * _FNV_PRIME) & _MASK64
    return h


# ===========================================================================
# Problem 5: Iterative Tarjan SCC + Condensation Checksum
# ===========================================================================


def _gen_tarjan_scc(rng: random.Random, n: int, variant: str) -> str:
    n = max(1, n)
    edges: list[tuple[int, int]] = []
    if variant == "long_chain_plus_backedge":
        for i in range(n - 1):
            edges.append((i, i + 1))
        if n >= 3:
            edges.append((n - 1, n // 3))
            edges.append((n // 2, 0))
    elif variant == "multi_clique_rings":
        blk = max(2, min(8, n))
        for start in range(0, n, blk):
            end = min(n, start + blk)
            for u in range(start, end):
                edges.append((u, start + ((u - start + 1) % (end - start))))
                if end - start >= 3:
                    edges.append((u, start + ((u - start + 2) % (end - start))))
            if end < n:
                edges.append((end - 1, end))
    elif variant == "disconnected_selfloops":
        for i in range(0, n, 3):
            edges.append((i, i))
        for _ in range(n):
            u = rng.randrange(n)
            v = rng.randrange(n)
            if (u % 2) == (v % 2):
                edges.append((u, v))
    else:  # random_sparse
        m = max(n, min(4 * n, n * 2))
        for _ in range(m):
            edges.append((rng.randrange(n), rng.randrange(n)))
    lines = [f"{n} {len(edges)}"]
    lines.extend(f"{u} {v}" for u, v in edges)
    return "\n".join(lines) + "\n"


def _oracle_tarjan_scc(stdin_text: str) -> str:
    toks = stdin_text.split()
    n, m = int(toks[0]), int(toks[1])
    adj: list[list[int]] = [[] for _ in range(n)]
    edges: list[tuple[int, int]] = []
    it = 2
    for _ in range(m):
        u, v = int(toks[it]), int(toks[it + 1])
        it += 2
        adj[u].append(v)
        edges.append((u, v))

    index = [-1] * n
    low = [0] * n
    on_stk = [False] * n
    comp = [-1] * n
    stk: list[int] = []
    cur_idx = 0
    sizes: list[int] = []

    for start in range(n):
        if index[start] != -1:
            continue
        call_stk: list[tuple[int, int]] = [(start, 0)]
        index[start] = low[start] = cur_idx
        cur_idx += 1
        stk.append(start)
        on_stk[start] = True
        while call_stk:
            u, ei = call_stk[-1]
            if ei < len(adj[u]):
                call_stk[-1] = (u, ei + 1)
                v = adj[u][ei]
                if index[v] == -1:
                    index[v] = low[v] = cur_idx
                    cur_idx += 1
                    stk.append(v)
                    on_stk[v] = True
                    call_stk.append((v, 0))
                elif on_stk[v]:
                    if index[v] < low[u]:
                        low[u] = index[v]
            else:
                call_stk.pop()
                if call_stk:
                    p = call_stk[-1][0]
                    if low[u] < low[p]:
                        low[p] = low[u]
                if low[u] == index[u]:
                    cid = len(sizes)
                    sz = 0
                    while True:
                        w = stk.pop()
                        on_stk[w] = False
                        comp[w] = cid
                        sz += 1
                        if w == u:
                            break
                    sizes.append(sz)

    num_sccs = len(sizes)
    max_sz = max(sizes) if sizes else 0
    cross = sum(1 for u, v in edges if comp[u] != comp[v])
    sq_sum = sum(s * s for s in sizes)
    return f"{num_sccs} {max_sz} {cross} {sq_sum}\n"


_TARJAN_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

static int read_int(void) {
    int c = getchar(), x = 0;
    while (c <= ' ') { if (c == EOF) return 0; c = getchar(); }
    while (c > ' ') { x = x * 10 + (c - '0'); c = getchar(); }
    return x;
}

int main(void) {
    int n = read_int(), m = read_int();
    int *eu = (int *)malloc((size_t)(m + 1) * sizeof(int));
    int *ev = (int *)malloc((size_t)(m + 1) * sizeof(int));
    int *head = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int *nxt = (int *)malloc((size_t)(m + 1) * sizeof(int));
    for (int i = 0; i < n; i++) head[i] = -1;
    for (int i = 0; i < m; i++) {
        int u = read_int(), v = read_int();
        eu[i] = u; ev[i] = v;
        nxt[i] = head[u]; head[u] = i;
    }
    int *idx = (int *)malloc((size_t)n * sizeof(int));
    int *low = (int *)malloc((size_t)n * sizeof(int));
    int *comp = (int *)malloc((size_t)n * sizeof(int));
    unsigned char *on_stk = (unsigned char *)calloc((size_t)n, 1);
    int *stk = (int *)malloc((size_t)n * sizeof(int));
    int *cu = (int *)malloc((size_t)n * sizeof(int));
    int *ce = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = -1;

    int sp = 0, cur = 0, num_sccs = 0, max_sz = 0;
    uint64_t sq_sum = 0;

    for (int s = 0; s < n; s++) {
        if (idx[s] != -1) continue;
        int top = 0;
        cu[top] = s; ce[top] = head[s]; top++;
        idx[s] = low[s] = cur++;
        stk[sp++] = s; on_stk[s] = 1;
        while (top > 0) {
            int u = cu[top - 1];
            int e = ce[top - 1];
            if (e != -1) {
                ce[top - 1] = nxt[e];
                int v = ev[e];
                if (idx[v] == -1) {
                    idx[v] = low[v] = cur++;
                    stk[sp++] = v; on_stk[v] = 1;
                    cu[top] = v; ce[top] = head[v]; top++;
                } else if (on_stk[v]) {
                    if (idx[v] < low[u]) low[u] = idx[v];
                }
            } else {
                top--;
                if (top > 0) {
                    int p = cu[top - 1];
                    if (low[u] < low[p]) low[p] = low[u];
                }
                if (low[u] == idx[u]) {
                    int sz = 0;
                    for (;;) {
                        int w = stk[--sp];
                        on_stk[w] = 0;
                        comp[w] = num_sccs;
                        sz++;
                        if (w == u) break;
                    }
                    num_sccs++;
                    if (sz > max_sz) max_sz = sz;
                    sq_sum += (uint64_t)sz * (uint64_t)sz;
                }
            }
        }
    }
    int cross = 0;
    for (int i = 0; i < m; i++) if (comp[eu[i]] != comp[ev[i]]) cross++;
    printf("%d %d %d %llu\n", num_sccs, max_sz, cross, (unsigned long long)sq_sum);
    return 0;
}
""".strip()

_TARJAN_CPP = r"""
#include <iostream>
#include <vector>
#include <cstdint>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int n, m;
    if (!(cin >> n >> m)) return 0;
    vector<int> eu(m), ev(m), head(n, -1), nxt(m);
    for (int i = 0; i < m; i++) {
        cin >> eu[i] >> ev[i];
        nxt[i] = head[eu[i]];
        head[eu[i]] = i;
    }
    vector<int> idx(n, -1), low(n), comp(n, -1), stk, cu(n), ce(n);
    stk.reserve(n);
    vector<uint8_t> on_stk(n, 0);
    int cur = 0, num_sccs = 0, max_sz = 0;
    uint64_t sq_sum = 0;
    for (int s = 0; s < n; s++) {
        if (idx[s] != -1) continue;
        int top = 0;
        cu[top] = s; ce[top] = head[s]; top++;
        idx[s] = low[s] = cur++;
        stk.push_back(s); on_stk[s] = 1;
        while (top > 0) {
            int u = cu[top - 1], e = ce[top - 1];
            if (e != -1) {
                ce[top - 1] = nxt[e];
                int v = ev[e];
                if (idx[v] == -1) {
                    idx[v] = low[v] = cur++;
                    stk.push_back(v); on_stk[v] = 1;
                    cu[top] = v; ce[top] = head[v]; top++;
                } else if (on_stk[v]) {
                    if (idx[v] < low[u]) low[u] = idx[v];
                }
            } else {
                top--;
                if (top > 0) {
                    int p = cu[top - 1];
                    if (low[u] < low[p]) low[p] = low[u];
                }
                if (low[u] == idx[u]) {
                    int sz = 0;
                    while (true) {
                        int w = stk.back(); stk.pop_back();
                        on_stk[w] = 0;
                        comp[w] = num_sccs;
                        sz++;
                        if (w == u) break;
                    }
                    num_sccs++;
                    if (sz > max_sz) max_sz = sz;
                    sq_sum += (uint64_t)sz * (uint64_t)sz;
                }
            }
        }
    }
    int cross = 0;
    for (int i = 0; i < m; i++) if (comp[eu[i]] != comp[ev[i]]) cross++;
    cout << num_sccs << ' ' << max_sz << ' ' << cross << ' ' << sq_sum << '\n';
    return 0;
}
""".strip()

_TARJAN_RUST = r"""
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace().map(|t| t.parse::<usize>().unwrap());
    let n = match it.next() { Some(v) => v, None => return };
    let m = it.next().unwrap();
    let mut eu = vec![0usize; m];
    let mut ev = vec![0usize; m];
    let mut head = vec![usize::MAX; n];
    let mut nxt = vec![usize::MAX; m];
    for i in 0..m {
        let u = it.next().unwrap();
        let v = it.next().unwrap();
        eu[i] = u; ev[i] = v;
        nxt[i] = head[u]; head[u] = i;
    }
    let mut idx = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut comp = vec![0usize; n];
    let mut on_stk = vec![false; n];
    let mut stk = Vec::with_capacity(n);
    let mut call: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut cur = 0usize;
    let mut num_sccs = 0usize;
    let mut max_sz = 0usize;
    let mut sq_sum = 0u64;

    for start in 0..n {
        if idx[start] != usize::MAX { continue; }
        idx[start] = cur; low[start] = cur; cur += 1;
        stk.push(start); on_stk[start] = true;
        call.push((start, head[start]));
        while let Some((u, e)) = call.last_mut() {
            let u = *u;
            let cur_e = *e;
            if cur_e != usize::MAX {
                *e = nxt[cur_e];
                let v = ev[cur_e];
                if idx[v] == usize::MAX {
                    idx[v] = cur; low[v] = cur; cur += 1;
                    stk.push(v); on_stk[v] = true;
                    call.push((v, head[v]));
                } else if on_stk[v] && idx[v] < low[u] {
                    low[u] = idx[v];
                }
            } else {
                call.pop();
                if let Some(&(p, _)) = call.last() {
                    if low[u] < low[p] { low[p] = low[u]; }
                }
                if low[u] == idx[u] {
                    let mut sz = 0usize;
                    loop {
                        let w = stk.pop().unwrap();
                        on_stk[w] = false;
                        comp[w] = num_sccs;
                        sz += 1;
                        if w == u { break; }
                    }
                    num_sccs += 1;
                    if sz > max_sz { max_sz = sz; }
                    sq_sum += (sz as u64) * (sz as u64);
                }
            }
        }
    }
    let mut cross = 0usize;
    for i in 0..m { if comp[eu[i]] != comp[ev[i]] { cross += 1; } }
    println!("{} {} {} {}", num_sccs, max_sz, cross, sq_sum);
}
""".strip()

_TARJAN_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"os"
)

type fastScanner struct {
	r   *bufio.Reader
	buf []byte
	pos int
	n   int
}

func newScanner() *fastScanner {
	return &fastScanner{r: bufio.NewReaderSize(os.Stdin, 1<<20), buf: make([]byte, 1<<20)}
}

func (fs *fastScanner) readByte() byte {
	if fs.pos >= fs.n {
		n, err := fs.r.Read(fs.buf)
		if n == 0 || err != nil && n == 0 {
			return 0
		}
		fs.n = n
		fs.pos = 0
	}
	b := fs.buf[fs.pos]
	fs.pos++
	return b
}

func (fs *fastScanner) nextInt() int {
	b := fs.readByte()
	for b != 0 && b <= ' ' {
		b = fs.readByte()
	}
	x := 0
	for b > ' ' {
		x = x*10 + int(b-'0')
		b = fs.readByte()
	}
	return x
}

func main() {
	sc := newScanner()
	n := sc.nextInt()
	m := sc.nextInt()
	eu := make([]int, m)
	ev := make([]int, m)
	head := make([]int, n)
	for i := range head {
		head[i] = -1
	}
	nxt := make([]int, m)
	for i := 0; i < m; i++ {
		u := sc.nextInt()
		v := sc.nextInt()
		eu[i], ev[i] = u, v
		nxt[i] = head[u]
		head[u] = i
	}
	idx := make([]int, n)
	for i := range idx {
		idx[i] = -1
	}
	low := make([]int, n)
	comp := make([]int, n)
	onStk := make([]bool, n)
	stk := make([]int, 0, n)
	cu := make([]int, n)
	ce := make([]int, n)
	cur, numSccs, maxSz := 0, 0, 0
	var sqSum uint64

	for s := 0; s < n; s++ {
		if idx[s] != -1 {
			continue
		}
		top := 0
		cu[top], ce[top] = s, head[s]
		top++
		idx[s], low[s] = cur, cur
		cur++
		stk = append(stk, s)
		onStk[s] = true
		for top > 0 {
			u, e := cu[top-1], ce[top-1]
			if e != -1 {
				ce[top-1] = nxt[e]
				v := ev[e]
				if idx[v] == -1 {
					idx[v], low[v] = cur, cur
					cur++
					stk = append(stk, v)
					onStk[v] = true
					cu[top], ce[top] = v, head[v]
					top++
				} else if onStk[v] && idx[v] < low[u] {
					low[u] = idx[v]
				}
			} else {
				top--
				if top > 0 {
					p := cu[top-1]
					if low[u] < low[p] {
						low[p] = low[u]
					}
				}
				if low[u] == idx[u] {
					sz := 0
					for {
						w := stk[len(stk)-1]
						stk = stk[:len(stk)-1]
						onStk[w] = false
						comp[w] = numSccs
						sz++
						if w == u {
							break
						}
					}
					numSccs++
					if sz > maxSz {
						maxSz = sz
					}
					sqSum += uint64(sz) * uint64(sz)
				}
			}
		}
	}
	cross := 0
	for i := 0; i < m; i++ {
		if comp[eu[i]] != comp[ev[i]] {
			cross++
		}
	}
	fmt.Printf("%d %d %d %d\n", numSccs, maxSz, cross, sqSum)
}
""".strip()

_TARJAN_PY = r"""
import sys

def main() -> None:
    data = sys.stdin.buffer.read().split()
    if not data:
        return
    n = int(data[0]); m = int(data[1])
    head = [-1] * n
    eu = [0] * m; ev = [0] * m; nxt = [0] * m
    p = 2
    for i in range(m):
        u = int(data[p]); v = int(data[p + 1]); p += 2
        eu[i] = u; ev[i] = v
        nxt[i] = head[u]; head[u] = i
    idx = [-1] * n; low = [0] * n; comp = [0] * n; on_stk = bytearray(n)
    stk = []
    cur = 0; num_sccs = 0; max_sz = 0; sq_sum = 0
    for s in range(n):
        if idx[s] != -1:
            continue
        idx[s] = low[s] = cur; cur += 1
        stk.append(s); on_stk[s] = 1
        call = [[s, head[s]]]
        while call:
            frame = call[-1]
            u = frame[0]; e = frame[1]
            if e != -1:
                frame[1] = nxt[e]
                v = ev[e]
                if idx[v] == -1:
                    idx[v] = low[v] = cur; cur += 1
                    stk.append(v); on_stk[v] = 1
                    call.append([v, head[v]])
                elif on_stk[v] and idx[v] < low[u]:
                    low[u] = idx[v]
            else:
                call.pop()
                if call:
                    par = call[-1][0]
                    if low[u] < low[par]:
                        low[par] = low[u]
                if low[u] == idx[u]:
                    sz = 0
                    while True:
                        w = stk.pop()
                        on_stk[w] = 0
                        comp[w] = num_sccs
                        sz += 1
                        if w == u:
                            break
                    num_sccs += 1
                    if sz > max_sz:
                        max_sz = sz
                    sq_sum += sz * sz
    cross = sum(1 for i in range(m) if comp[eu[i]] != comp[ev[i]])
    sys.stdout.write(f"{num_sccs} {max_sz} {cross} {sq_sum}\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# Problem 6: Dinic's Maximum Flow (64-bit Capacities)
# ===========================================================================


def _gen_dinic(rng: random.Random, n: int, variant: str) -> str:
    n = max(2, n)
    s, t = 0, n - 1
    edges: list[tuple[int, int, int]] = []
    if variant == "anti_ek_diamond":
        # Classic high-capacity diamond chains with tiny cross edges.
        big = 1_000_000_000
        k = max(1, (n - 2) // 2)
        for i in range(k):
            a = 1 + 2 * i
            b = min(n - 2, a + 1)
            edges.append((s, a, big))
            edges.append((a, t, big))
            if b != a:
                edges.append((s, b, big))
                edges.append((b, t, big))
                edges.append((a, b, 1))
                edges.append((b, a, 1))
    elif variant == "disconnected":
        mid = n // 2
        for _ in range(n):
            u = rng.randrange(0, max(1, mid))
            v = rng.randrange(0, max(1, mid))
            edges.append((u, v, rng.randint(1, 10000)))
    elif variant == "layered_dag":
        layers = max(2, min(6, n))
        buckets = [[] for _ in range(layers)]
        buckets[0].append(s)
        buckets[-1].append(t)
        for v in range(1, n - 1):
            buckets[1 + (v % max(1, layers - 2))].append(v)
        for li in range(layers - 1):
            src_b = buckets[li]
            dst_b = buckets[li + 1]
            if not src_b or not dst_b:
                continue
            for u in src_b:
                for _ in range(min(4, len(dst_b))):
                    v = rng.choice(dst_b)
                    edges.append((u, v, rng.randint(1, 500_000_000)))
    else:  # dense_random
        m = min(6 * n, n * (n - 1))
        for _ in range(m):
            u = rng.randrange(n)
            v = rng.randrange(n)
            if u != v:
                edges.append((u, v, rng.randint(0, 100_000_000)))
    # Preserve the network but require solvers to read the supplied source and sink.
    labels = rng.sample(range(n), n)
    lines = [f"{n} {len(edges)} {labels[s]} {labels[t]}"]
    lines.extend(f"{labels[u]} {labels[v]} {c}" for u, v, c in edges)
    return "\n".join(lines) + "\n"


def _oracle_dinic(stdin_text: str) -> str:
    toks = stdin_text.split()
    n, m, s, t = int(toks[0]), int(toks[1]), int(toks[2]), int(toks[3])
    adj: list[list[list[int]]] = [[] for _ in range(n)]
    p = 4
    for _ in range(m):
        u, v, c = int(toks[p]), int(toks[p + 1]), int(toks[p + 2])
        p += 3
        if u == v or c == 0:
            continue
        adj[u].append([v, c, len(adj[v])])
        adj[v].append([u, 0, len(adj[u]) - 1])

    flow = 0
    while True:
        level = [-1] * n
        level[s] = 0
        q = collections.deque([s])
        while q:
            u = q.popleft()
            for v, cap, _ in adj[u]:
                if cap > 0 and level[v] == -1:
                    level[v] = level[u] + 1
                    q.append(v)
        if level[t] == -1:
            break
        it = [0] * n

        def dfs(u: int, pushed: int) -> int:
            if u == t:
                return pushed
            while it[u] < len(adj[u]):
                e = adj[u][it[u]]
                v, cap, rev = e
                if cap > 0 and level[v] == level[u] + 1:
                    tr = dfs(v, min(pushed, cap))
                    if tr > 0:
                        e[1] -= tr
                        adj[v][rev][1] += tr
                        return tr
                it[u] += 1
            return 0

        while True:
            pushed = dfs(s, 10**18)
            if pushed == 0:
                break
            flow += pushed
    return f"{flow}\n"


_DINIC_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

typedef struct { int to, rev; int64_t cap; } Edge;
static int *head, *nxt, *to, *lvl, *ptr, *que;
static int64_t *cap;
static int ec = 0;

static void add_edge(int u, int v, int64_t c) {
    to[ec] = v; cap[ec] = c; nxt[ec] = head[u]; head[u] = ec++;
    to[ec] = u; cap[ec] = 0; nxt[ec] = head[v]; head[v] = ec++;
}

static int bfs(int n, int s, int t) {
    for (int i = 0; i < n; i++) lvl[i] = -1;
    int qh = 0, qt = 0;
    lvl[s] = 0; que[qt++] = s;
    while (qh < qt) {
        int u = que[qh++];
        for (int e = head[u]; e != -1; e = nxt[e]) {
            if (cap[e] > 0 && lvl[to[e]] == -1) {
                lvl[to[e]] = lvl[u] + 1;
                que[qt++] = to[e];
            }
        }
    }
    return lvl[t] != -1;
}

static int64_t dfs(int u, int t, int64_t pushed) {
    if (pushed == 0 || u == t) return pushed;
    for (int *e = &ptr[u]; *e != -1; *e = nxt[*e]) {
        int id = *e, v = to[id];
        if (cap[id] > 0 && lvl[v] == lvl[u] + 1) {
            int64_t tr = dfs(v, t, pushed < cap[id] ? pushed : cap[id]);
            if (tr > 0) {
                cap[id] -= tr;
                cap[id ^ 1] += tr;
                return tr;
            }
        }
    }
    return 0;
}

int main(void) {
    int n, m, s, t;
    if (scanf("%d %d %d %d", &n, &m, &s, &t) != 4) return 0;
    head = (int *)malloc((size_t)n * sizeof(int));
    lvl = (int *)malloc((size_t)n * sizeof(int));
    ptr = (int *)malloc((size_t)n * sizeof(int));
    que = (int *)malloc((size_t)n * sizeof(int));
    int maxe = 2 * m + 4;
    to = (int *)malloc((size_t)maxe * sizeof(int));
    nxt = (int *)malloc((size_t)maxe * sizeof(int));
    cap = (int64_t *)malloc((size_t)maxe * sizeof(int64_t));
    for (int i = 0; i < n; i++) head[i] = -1;
    for (int i = 0; i < m; i++) {
        int u, v; long long c;
        if (scanf("%d %d %lld", &u, &v, &c) != 3) break;
        if (u != v && c > 0) add_edge(u, v, (int64_t)c);
    }
    int64_t flow = 0;
    while (bfs(n, s, t)) {
        for (int i = 0; i < n; i++) ptr[i] = head[i];
        int64_t pushed;
        while ((pushed = dfs(s, t, (int64_t)4000000000000000000LL)) > 0) flow += pushed;
    }
    printf("%lld\n", (long long)flow);
    return 0;
}
""".strip()

_DINIC_CPP = r"""
#include <iostream>
#include <vector>
#include <cstdint>
using namespace std;

struct Dinic {
    struct E { int to, rev; int64_t cap; };
    int n;
    vector<vector<E>> g;
    vector<int> lvl, ptr, q;
    Dinic(int n) : n(n), g(n), lvl(n), ptr(n), q(n) {}
    void add(int u, int v, int64_t c) {
        g[u].push_back({v, (int)g[v].size(), c});
        g[v].push_back({u, (int)g[u].size() - 1, 0});
    }
    bool bfs(int s, int t) {
        fill(lvl.begin(), lvl.end(), -1);
        int qh = 0, qt = 0;
        lvl[s] = 0; q[qt++] = s;
        while (qh < qt) {
            int u = q[qh++];
            for (const auto &e : g[u]) if (e.cap > 0 && lvl[e.to] == -1) {
                lvl[e.to] = lvl[u] + 1; q[qt++] = e.to;
            }
        }
        return lvl[t] != -1;
    }
    int64_t dfs(int u, int t, int64_t pushed) {
        if (!pushed || u == t) return pushed;
        for (int &cid = ptr[u]; cid < (int)g[u].size(); cid++) {
            auto &e = g[u][cid];
            if (e.cap > 0 && lvl[e.to] == lvl[u] + 1) {
                int64_t tr = dfs(e.to, t, min(pushed, e.cap));
                if (tr > 0) { e.cap -= tr; g[e.to][e.rev].cap += tr; return tr; }
            }
        }
        return 0;
    }
    int64_t maxflow(int s, int t) {
        int64_t flow = 0;
        while (bfs(s, t)) {
            fill(ptr.begin(), ptr.end(), 0);
            while (int64_t p = dfs(s, t, 4000000000000000000LL)) flow += p;
        }
        return flow;
    }
};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int n, m, s, t;
    if (!(cin >> n >> m >> s >> t)) return 0;
    Dinic d(n);
    for (int i = 0; i < m; i++) {
        int u, v; int64_t c;
        cin >> u >> v >> c;
        if (u != v && c > 0) d.add(u, v, c);
    }
    cout << d.maxflow(s, t) << '\n';
    return 0;
}
""".strip()

_DINIC_RUST = r"""
use std::io::{self, Read};

struct Dinic {
    g: Vec<Vec<(usize, usize, i64)>>,
    lvl: Vec<i32>,
    ptr: Vec<usize>,
    q: Vec<usize>,
}

impl Dinic {
    fn new(n: usize) -> Self {
        Self { g: vec![Vec::new(); n], lvl: vec![-1; n], ptr: vec![0; n], q: Vec::with_capacity(n) }
    }
    fn add(&mut self, u: usize, v: usize, c: i64) {
        let ru = self.g[v].len();
        let rv = self.g[u].len();
        self.g[u].push((v, ru, c));
        self.g[v].push((u, rv, 0));
    }
    fn bfs(&mut self, s: usize, t: usize) -> bool {
        self.lvl.fill(-1);
        self.q.clear();
        self.lvl[s] = 0;
        self.q.push(s);
        let mut qh = 0;
        while qh < self.q.len() {
            let u = self.q[qh]; qh += 1;
            for &(v, _, cap) in &self.g[u] {
                if cap > 0 && self.lvl[v] == -1 {
                    self.lvl[v] = self.lvl[u] + 1;
                    self.q.push(v);
                }
            }
        }
        self.lvl[t] != -1
    }
    fn dfs(&mut self, u: usize, t: usize, pushed: i64) -> i64 {
        if pushed == 0 || u == t { return pushed; }
        while self.ptr[u] < self.g[u].len() {
            let cid = self.ptr[u];
            let (v, rev, cap) = self.g[u][cid];
            if cap > 0 && self.lvl[v] == self.lvl[u] + 1 {
                let tr = self.dfs(v, t, pushed.min(cap));
                if tr > 0 {
                    self.g[u][cid].2 -= tr;
                    self.g[v][rev].2 += tr;
                    return tr;
                }
            }
            self.ptr[u] += 1;
        }
        0
    }
    fn maxflow(&mut self, s: usize, t: usize) -> i64 {
        let mut flow = 0i64;
        while self.bfs(s, t) {
            self.ptr.fill(0);
            loop {
                let p = self.dfs(s, t, i64::MAX / 4);
                if p == 0 { break; }
                flow += p;
            }
        }
        flow
    }
}

fn main() {
    let mut s_in = String::new();
    io::stdin().read_to_string(&mut s_in).unwrap();
    let mut it = s_in.split_whitespace();
    let n: usize = match it.next() { Some(x) => x.parse().unwrap(), None => return };
    let m: usize = it.next().unwrap().parse().unwrap();
    let s: usize = it.next().unwrap().parse().unwrap();
    let t: usize = it.next().unwrap().parse().unwrap();
    let mut d = Dinic::new(n);
    for _ in 0..m {
        let u: usize = it.next().unwrap().parse().unwrap();
        let v: usize = it.next().unwrap().parse().unwrap();
        let c: i64 = it.next().unwrap().parse().unwrap();
        if u != v && c > 0 { d.add(u, v, c); }
    }
    println!("{}", d.maxflow(s, t));
}
""".strip()

_DINIC_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"os"
)

type edge struct {
	to, rev int
	cap     int64
}

type dinic struct {
	g   [][]edge
	lvl []int
	ptr []int
	q   []int
}

func (d *dinic) add(u, v int, c int64) {
	d.g[u] = append(d.g[u], edge{v, len(d.g[v]), c})
	d.g[v] = append(d.g[v], edge{u, len(d.g[u]) - 1, 0})
}

func (d *dinic) bfs(s, t int) bool {
	for i := range d.lvl {
		d.lvl[i] = -1
	}
	qh, qt := 0, 0
	d.lvl[s] = 0
	d.q[qt] = s
	qt++
	for qh < qt {
		u := d.q[qh]
		qh++
		for _, e := range d.g[u] {
			if e.cap > 0 && d.lvl[e.to] == -1 {
				d.lvl[e.to] = d.lvl[u] + 1
				d.q[qt] = e.to
				qt++
			}
		}
	}
	return d.lvl[t] != -1
}

func (d *dinic) dfs(u, t int, pushed int64) int64 {
	if pushed == 0 || u == t {
		return pushed
	}
	for ; d.ptr[u] < len(d.g[u]); d.ptr[u]++ {
		e := &d.g[u][d.ptr[u]]
		if e.cap > 0 && d.lvl[e.to] == d.lvl[u]+1 {
			m := pushed
			if e.cap < m {
				m = e.cap
			}
			tr := d.dfs(e.to, t, m)
			if tr > 0 {
				e.cap -= tr
				d.g[e.to][e.rev].cap += tr
				return tr
			}
		}
	}
	return 0
}

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var n, m, s, t int
	if _, err := fmt.Fscan(in, &n, &m, &s, &t); err != nil {
		return
	}
	d := &dinic{g: make([][]edge, n), lvl: make([]int, n), ptr: make([]int, n), q: make([]int, n)}
	for i := 0; i < m; i++ {
		var u, v int
		var c int64
		fmt.Fscan(in, &u, &v, &c)
		if u != v && c > 0 {
			d.add(u, v, c)
		}
	}
	var flow int64
	for d.bfs(s, t) {
		for i := range d.ptr {
			d.ptr[i] = 0
		}
		for {
			p := d.dfs(s, t, 1<<60)
			if p == 0 {
				break
			}
			flow += p
		}
	}
	fmt.Println(flow)
}
""".strip()

_DINIC_PY = r"""
import collections
import sys

def main() -> None:
    sys.setrecursionlimit(100000)
    toks = sys.stdin.buffer.read().split()
    if not toks:
        return
    n = int(toks[0]); m = int(toks[1]); s = int(toks[2]); t = int(toks[3])
    adj = [[] for _ in range(n)]
    p = 4
    for _ in range(m):
        u = int(toks[p]); v = int(toks[p + 1]); c = int(toks[p + 2]); p += 3
        if u != v and c > 0:
            adj[u].append([v, c, len(adj[v])])
            adj[v].append([u, 0, len(adj[u]) - 1])
    flow = 0
    while True:
        lvl = [-1] * n
        lvl[s] = 0
        q = collections.deque([s])
        while q:
            u = q.popleft()
            nu = lvl[u] + 1
            for v, cap, _ in adj[u]:
                if cap > 0 and lvl[v] == -1:
                    lvl[v] = nu
                    q.append(v)
        if lvl[t] == -1:
            break
        it = [0] * n
        def dfs(u: int, pushed: int) -> int:
            if u == t:
                return pushed
            au = adj[u]; lu = lvl[u] + 1
            while it[u] < len(au):
                e = au[it[u]]
                if e[1] > 0 and lvl[e[0]] == lu:
                    tr = dfs(e[0], pushed if pushed < e[1] else e[1])
                    if tr > 0:
                        e[1] -= tr
                        adj[e[0]][e[2]][1] += tr
                        return tr
                it[u] += 1
            return 0
        while True:
            pushed = dfs(s, 1 << 60)
            if not pushed:
                break
            flow += pushed
    sys.stdout.write(f"{flow}\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# Problem 7: Lazy Segment Tree (Range Affine Transform + Range Sum mod 998244353)
# ===========================================================================


def _gen_lazy_segtree(rng: random.Random, n: int, variant: str) -> str:
    n = max(1, n)
    q = max(4, n)
    init = [rng.randrange(_MOD) for _ in range(n)]
    lines = [f"{n} {q}", " ".join(map(str, init))]
    for i in range(q):
        if variant == "full_range_stress":
            # Compose two pending tags, then check both a strict subrange and the total.
            is_q = i % 4 >= 2 or i == q - 1
            l, r = 0, (n - 1) // 2 if i % 4 == 2 else n - 1
        else:
            is_q = i == q - 1 or rng.choice((True, False))
            a, b = rng.randrange(n), rng.randrange(n)
            l, r = (a, b) if a <= b else (b, a)
        if is_q:
            lines.append(f"Q {l} {r}")
        else:
            if variant == "zero_reset_heavy" and rng.random() < 0.45:
                mul = 0
            else:
                mul = rng.randrange(_MOD)
            add = rng.randrange(_MOD)
            lines.append(f"U {l} {r} {mul} {add}")
    return "\n".join(lines) + "\n"


def _oracle_lazy_segtree(stdin_text: str) -> str:
    toks = stdin_text.split()
    n, q = int(toks[0]), int(toks[1])
    arr = [int(toks[2 + i]) % _MOD for i in range(n)]
    p = 2 + n
    # Fast lazy segtree oracle (exact for both small and benchmark sizes).
    size = 1
    while size < n:
        size <<= 1
    tree = [0] * (2 * size)
    lmul = [1] * (2 * size)
    ladd = [0] * (2 * size)
    for i in range(n):
        tree[size + i] = arr[i]
    for i in range(size - 1, 0, -1):
        tree[i] = (tree[2 * i] + tree[2 * i + 1]) % _MOD

    def apply(node: int, length: int, mul: int, add: int) -> None:
        tree[node] = (tree[node] * mul + add * length) % _MOD
        lmul[node] = (lmul[node] * mul) % _MOD
        ladd[node] = (ladd[node] * mul + add) % _MOD

    def push(node: int, length: int) -> None:
        m_v, a_v = lmul[node], ladd[node]
        if m_v != 1 or a_v != 0:
            half = length >> 1
            apply(node << 1, half, m_v, a_v)
            apply((node << 1) | 1, half, m_v, a_v)
            lmul[node] = 1
            ladd[node] = 0

    def update(node: int, nl: int, nr: int, ql: int, qr: int, mul: int, add: int) -> None:
        if ql <= nl and nr <= qr:
            apply(node, nr - nl + 1, mul, add)
            return
        push(node, nr - nl + 1)
        mid = (nl + nr) >> 1
        if ql <= mid:
            update(node << 1, nl, mid, ql, qr, mul, add)
        if qr > mid:
            update((node << 1) | 1, mid + 1, nr, ql, qr, mul, add)
        tree[node] = (tree[node << 1] + tree[(node << 1) | 1]) % _MOD

    def query(node: int, nl: int, nr: int, ql: int, qr: int) -> int:
        if ql <= nl and nr <= qr:
            return tree[node]
        push(node, nr - nl + 1)
        mid = (nl + nr) >> 1
        res = 0
        if ql <= mid:
            res += query(node << 1, nl, mid, ql, qr)
        if qr > mid:
            res += query((node << 1) | 1, mid + 1, nr, ql, qr)
        return res % _MOD

    h = _FNV_OFFSET
    total = 0
    for _ in range(q):
        op = toks[p]
        if op == "U":
            l, r, mul, add = int(toks[p + 1]), int(toks[p + 2]), int(toks[p + 3]), int(toks[p + 4])
            p += 5
            update(1, 0, size - 1, l, r, mul % _MOD, add % _MOD)
        else:
            l, r = int(toks[p + 1]), int(toks[p + 2])
            p += 3
            ans = query(1, 0, size - 1, l, r)
            h = ((h ^ ans) * _FNV_PRIME) & _MASK64
            total = (total + ans) % _MOD
    return f"{h} {total}\n"


_LAZY_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#define MOD 998244353ULL
static uint64_t *tr, *lm, *la;

static void apply(int node, uint64_t len, uint64_t mul, uint64_t add) {
    tr[node] = (tr[node] * mul + add * len) % MOD;
    lm[node] = (lm[node] * mul) % MOD;
    la[node] = (la[node] * mul + add) % MOD;
}

static void push(int node, uint64_t len) {
    if (lm[node] != 1 || la[node] != 0) {
        uint64_t half = len >> 1;
        apply(node << 1, half, lm[node], la[node]);
        apply((node << 1) | 1, half, lm[node], la[node]);
        lm[node] = 1; la[node] = 0;
    }
}

static void upd(int node, int nl, int nr, int ql, int qr, uint64_t mul, uint64_t add) {
    if (ql <= nl && nr <= qr) { apply(node, (uint64_t)(nr - nl + 1), mul, add); return; }
    push(node, (uint64_t)(nr - nl + 1));
    int mid = (nl + nr) >> 1;
    if (ql <= mid) upd(node << 1, nl, mid, ql, qr, mul, add);
    if (qr > mid) upd((node << 1) | 1, mid + 1, nr, ql, qr, mul, add);
    uint64_t s = tr[node << 1] + tr[(node << 1) | 1];
    tr[node] = s >= MOD ? s - MOD : s;
}

static uint64_t qry(int node, int nl, int nr, int ql, int qr) {
    if (ql <= nl && nr <= qr) return tr[node];
    push(node, (uint64_t)(nr - nl + 1));
    int mid = (nl + nr) >> 1;
    uint64_t s = 0;
    if (ql <= mid) s += qry(node << 1, nl, mid, ql, qr);
    if (qr > mid) s += qry((node << 1) | 1, mid + 1, nr, ql, qr);
    return s >= MOD ? s - MOD : s;
}

int main(void) {
    int n, q;
    if (scanf("%d %d", &n, &q) != 2) return 0;
    int sz = 1;
    while (sz < n) sz <<= 1;
    tr = (uint64_t *)calloc((size_t)(2 * sz), sizeof(uint64_t));
    lm = (uint64_t *)malloc((size_t)(2 * sz) * sizeof(uint64_t));
    la = (uint64_t *)calloc((size_t)(2 * sz), sizeof(uint64_t));
    for (int i = 0; i < 2 * sz; i++) lm[i] = 1;
    for (int i = 0; i < n; i++) {
        unsigned long long v;
        if (scanf("%llu", &v) != 1) break;
        tr[sz + i] = v % MOD;
    }
    for (int i = sz - 1; i >= 1; i--) tr[i] = (tr[i << 1] + tr[(i << 1) | 1]) % MOD;
    uint64_t h = 14695981039346656037ULL, tot = 0;
    char op[4];
    for (int i = 0; i < q; i++) {
        if (scanf("%3s", op) != 1) break;
        if (op[0] == 'U') {
            int l, r; unsigned long long mul, add;
            scanf("%d %d %llu %llu", &l, &r, &mul, &add);
            upd(1, 0, sz - 1, l, r, mul % MOD, add % MOD);
        } else {
            int l, r;
            scanf("%d %d", &l, &r);
            uint64_t ans = qry(1, 0, sz - 1, l, r);
            h = (h ^ ans) * 1099511628211ULL;
            tot = (tot + ans) % MOD;
        }
    }
    printf("%llu %llu\n", (unsigned long long)h, (unsigned long long)tot);
    return 0;
}
""".strip()

_LAZY_CPP = r"""
#include <iostream>
#include <vector>
#include <cstdint>
using namespace std;

static constexpr uint64_t MOD = 998244353ULL;

struct LazySeg {
    int sz;
    vector<uint64_t> tr, lm, la;
    LazySeg(const vector<uint64_t> &a) {
        sz = 1;
        while (sz < (int)a.size()) sz <<= 1;
        tr.assign(2 * sz, 0); lm.assign(2 * sz, 1); la.assign(2 * sz, 0);
        for (size_t i = 0; i < a.size(); i++) tr[sz + i] = a[i] % MOD;
        for (int i = sz - 1; i >= 1; i--) tr[i] = (tr[i << 1] + tr[(i << 1) | 1]) % MOD;
    }
    inline void apply(int node, uint64_t len, uint64_t mul, uint64_t add) {
        tr[node] = (tr[node] * mul + add * len) % MOD;
        lm[node] = (lm[node] * mul) % MOD;
        la[node] = (la[node] * mul + add) % MOD;
    }
    inline void push(int node, uint64_t len) {
        if (lm[node] != 1 || la[node] != 0) {
            uint64_t half = len >> 1;
            apply(node << 1, half, lm[node], la[node]);
            apply((node << 1) | 1, half, lm[node], la[node]);
            lm[node] = 1; la[node] = 0;
        }
    }
    void upd(int node, int nl, int nr, int ql, int qr, uint64_t mul, uint64_t add) {
        if (ql <= nl && nr <= qr) { apply(node, (uint64_t)(nr - nl + 1), mul, add); return; }
        push(node, (uint64_t)(nr - nl + 1));
        int mid = (nl + nr) >> 1;
        if (ql <= mid) upd(node << 1, nl, mid, ql, qr, mul, add);
        if (qr > mid) upd((node << 1) | 1, mid + 1, nr, ql, qr, mul, add);
        uint64_t s = tr[node << 1] + tr[(node << 1) | 1];
        tr[node] = s >= MOD ? s - MOD : s;
    }
    uint64_t qry(int node, int nl, int nr, int ql, int qr) {
        if (ql <= nl && nr <= qr) return tr[node];
        push(node, (uint64_t)(nr - nl + 1));
        int mid = (nl + nr) >> 1;
        uint64_t s = 0;
        if (ql <= mid) s += qry(node << 1, nl, mid, ql, qr);
        if (qr > mid) s += qry((node << 1) | 1, mid + 1, nr, ql, qr);
        return s >= MOD ? s - MOD : s;
    }
};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int n, q;
    if (!(cin >> n >> q)) return 0;
    vector<uint64_t> a(n);
    for (int i = 0; i < n; i++) cin >> a[i];
    LazySeg seg(a);
    uint64_t h = 14695981039346656037ULL, tot = 0;
    for (int i = 0; i < q; i++) {
        char op; cin >> op;
        if (op == 'U') {
            int l, r; uint64_t mul, add;
            cin >> l >> r >> mul >> add;
            seg.upd(1, 0, seg.sz - 1, l, r, mul % MOD, add % MOD);
        } else {
            int l, r; cin >> l >> r;
            uint64_t ans = seg.qry(1, 0, seg.sz - 1, l, r);
            h = (h ^ ans) * 1099511628211ULL;
            tot = (tot + ans) % MOD;
        }
    }
    cout << h << ' ' << tot << '\n';
    return 0;
}
""".strip()

_LAZY_RUST = r"""
use std::io::{self, Read};

const MOD: u64 = 998_244_353;

struct LazySeg {
    sz: usize,
    tr: Vec<u64>,
    lm: Vec<u64>,
    la: Vec<u64>,
}

impl LazySeg {
    fn new(a: &[u64]) -> Self {
        let mut sz = 1usize;
        while sz < a.len() { sz <<= 1; }
        let mut tr = vec![0u64; 2 * sz];
        let lm = vec![1u64; 2 * sz];
        let la = vec![0u64; 2 * sz];
        for (i, &v) in a.iter().enumerate() { tr[sz + i] = v % MOD; }
        for i in (1..sz).rev() { tr[i] = (tr[i << 1] + tr[(i << 1) | 1]) % MOD; }
        Self { sz, tr, lm, la }
    }
    fn apply(&mut self, node: usize, len: u64, mul: u64, add: u64) {
        self.tr[node] = (self.tr[node] * mul + add * len) % MOD;
        self.lm[node] = (self.lm[node] * mul) % MOD;
        self.la[node] = (self.la[node] * mul + add) % MOD;
    }
    fn push(&mut self, node: usize, len: u64) {
        let m = self.lm[node];
        let a = self.la[node];
        if m != 1 || a != 0 {
            let half = len >> 1;
            self.apply(node << 1, half, m, a);
            self.apply((node << 1) | 1, half, m, a);
            self.lm[node] = 1;
            self.la[node] = 0;
        }
    }
    fn upd(&mut self, node: usize, nl: usize, nr: usize, ql: usize, qr: usize, mul: u64, add: u64) {
        if ql <= nl && nr <= qr { self.apply(node, (nr - nl + 1) as u64, mul, add); return; }
        self.push(node, (nr - nl + 1) as u64);
        let mid = (nl + nr) >> 1;
        if ql <= mid { self.upd(node << 1, nl, mid, ql, qr, mul, add); }
        if qr > mid { self.upd((node << 1) | 1, mid + 1, nr, ql, qr, mul, add); }
        let s = self.tr[node << 1] + self.tr[(node << 1) | 1];
        self.tr[node] = if s >= MOD { s - MOD } else { s };
    }
    fn qry(&mut self, node: usize, nl: usize, nr: usize, ql: usize, qr: usize) -> u64 {
        if ql <= nl && nr <= qr { return self.tr[node]; }
        self.push(node, (nr - nl + 1) as u64);
        let mid = (nl + nr) >> 1;
        let mut s = 0u64;
        if ql <= mid { s += self.qry(node << 1, nl, mid, ql, qr); }
        if qr > mid { s += self.qry((node << 1) | 1, mid + 1, nr, ql, qr); }
        if s >= MOD { s - MOD } else { s }
    }
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = match it.next() { Some(x) => x.parse().unwrap(), None => return };
    let q: usize = it.next().unwrap().parse().unwrap();
    let mut a = vec![0u64; n];
    for x in &mut a { *x = it.next().unwrap().parse().unwrap(); }
    let mut seg = LazySeg::new(&a);
    let mut h: u64 = 14695981039346656037;
    let mut tot: u64 = 0;
    let sz = seg.sz;
    for _ in 0..q {
        let op = it.next().unwrap();
        if op == "U" {
            let l: usize = it.next().unwrap().parse().unwrap();
            let r: usize = it.next().unwrap().parse().unwrap();
            let mul: u64 = it.next().unwrap().parse::<u64>().unwrap() % MOD;
            let add: u64 = it.next().unwrap().parse::<u64>().unwrap() % MOD;
            seg.upd(1, 0, sz - 1, l, r, mul, add);
        } else {
            let l: usize = it.next().unwrap().parse().unwrap();
            let r: usize = it.next().unwrap().parse().unwrap();
            let ans = seg.qry(1, 0, sz - 1, l, r);
            h = (h ^ ans).wrapping_mul(1099511628211);
            tot = (tot + ans) % MOD;
        }
    }
    println!("{} {}", h, tot);
}
""".strip()

_LAZY_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"os"
)

const mod uint64 = 998244353

type lazySeg struct {
	sz int
	tr []uint64
	lm []uint64
	la []uint64
}

func newLazySeg(a []uint64) *lazySeg {
	sz := 1
	for sz < len(a) {
		sz <<= 1
	}
	tr := make([]uint64, 2*sz)
	lm := make([]uint64, 2*sz)
	la := make([]uint64, 2*sz)
	for i := range lm {
		lm[i] = 1
	}
	for i, v := range a {
		tr[sz+i] = v % mod
	}
	for i := sz - 1; i >= 1; i-- {
		tr[i] = (tr[i<<1] + tr[(i<<1)|1]) % mod
	}
	return &lazySeg{sz: sz, tr: tr, lm: lm, la: la}
}

func (s *lazySeg) apply(node int, length, mul, add uint64) {
	s.tr[node] = (s.tr[node]*mul + add*length) % mod
	s.lm[node] = (s.lm[node] * mul) % mod
	s.la[node] = (s.la[node]*mul + add) % mod
}

func (s *lazySeg) push(node int, length uint64) {
	m, a := s.lm[node], s.la[node]
	if m != 1 || a != 0 {
		half := length >> 1
		s.apply(node<<1, half, m, a)
		s.apply((node<<1)|1, half, m, a)
		s.lm[node] = 1
		s.la[node] = 0
	}
}

func (s *lazySeg) upd(node, nl, nr, ql, qr int, mul, add uint64) {
	if ql <= nl && nr <= qr {
		s.apply(node, uint64(nr-nl+1), mul, add)
		return
	}
	s.push(node, uint64(nr-nl+1))
	mid := (nl + nr) >> 1
	if ql <= mid {
		s.upd(node<<1, nl, mid, ql, qr, mul, add)
	}
	if qr > mid {
		s.upd((node<<1)|1, mid+1, nr, ql, qr, mul, add)
	}
	sum := s.tr[node<<1] + s.tr[(node<<1)|1]
	if sum >= mod {
		sum -= mod
	}
	s.tr[node] = sum
}

func (s *lazySeg) qry(node, nl, nr, ql, qr int) uint64 {
	if ql <= nl && nr <= qr {
		return s.tr[node]
	}
	s.push(node, uint64(nr-nl+1))
	mid := (nl + nr) >> 1
	var sum uint64
	if ql <= mid {
		sum += s.qry(node<<1, nl, mid, ql, qr)
	}
	if qr > mid {
		sum += s.qry((node<<1)|1, mid+1, nr, ql, qr)
	}
	if sum >= mod {
		sum -= mod
	}
	return sum
}

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var n, q int
	if _, err := fmt.Fscan(in, &n, &q); err != nil {
		return
	}
	a := make([]uint64, n)
	for i := 0; i < n; i++ {
		fmt.Fscan(in, &a[i])
	}
	seg := newLazySeg(a)
	var h uint64 = 14695981039346656037
	var tot uint64
	for i := 0; i < q; i++ {
		var op string
		fmt.Fscan(in, &op)
		if op == "U" {
			var l, r int
			var mul, add uint64
			fmt.Fscan(in, &l, &r, &mul, &add)
			seg.upd(1, 0, seg.sz-1, l, r, mul%mod, add%mod)
		} else {
			var l, r int
			fmt.Fscan(in, &l, &r)
			ans := seg.qry(1, 0, seg.sz-1, l, r)
			h = (h ^ ans) * 1099511628211
			tot = (tot + ans) % mod
		}
	}
	fmt.Printf("%d %d\n", h, tot)
}
""".strip()

_LAZY_PY = r"""
import sys

MOD = 998244353
MASK = (1 << 64) - 1

def main() -> None:
    toks = sys.stdin.buffer.read().split()
    if not toks:
        return
    n = int(toks[0]); q = int(toks[1])
    sz = 1
    while sz < n:
        sz <<= 1
    tr = [0] * (2 * sz); lm = [1] * (2 * sz); la = [0] * (2 * sz)
    for i in range(n):
        tr[sz + i] = int(toks[2 + i]) % MOD
    for i in range(sz - 1, 0, -1):
        tr[i] = (tr[i << 1] + tr[(i << 1) | 1]) % MOD

    def apply(node: int, length: int, mul: int, add: int) -> None:
        tr[node] = (tr[node] * mul + add * length) % MOD
        lm[node] = (lm[node] * mul) % MOD
        la[node] = (la[node] * mul + add) % MOD

    def push(node: int, length: int) -> None:
        m = lm[node]; a = la[node]
        if m != 1 or a != 0:
            half = length >> 1
            apply(node << 1, half, m, a)
            apply((node << 1) | 1, half, m, a)
            lm[node] = 1; la[node] = 0

    def upd(node: int, nl: int, nr: int, ql: int, qr: int, mul: int, add: int) -> None:
        if ql <= nl and nr <= qr:
            apply(node, nr - nl + 1, mul, add)
            return
        push(node, nr - nl + 1)
        mid = (nl + nr) >> 1
        if ql <= mid:
            upd(node << 1, nl, mid, ql, qr, mul, add)
        if qr > mid:
            upd((node << 1) | 1, mid + 1, nr, ql, qr, mul, add)
        tr[node] = (tr[node << 1] + tr[(node << 1) | 1]) % MOD

    def qry(node: int, nl: int, nr: int, ql: int, qr: int) -> int:
        if ql <= nl and nr <= qr:
            return tr[node]
        push(node, nr - nl + 1)
        mid = (nl + nr) >> 1
        s = 0
        if ql <= mid:
            s += qry(node << 1, nl, mid, ql, qr)
        if qr > mid:
            s += qry((node << 1) | 1, mid + 1, nr, ql, qr)
        return s % MOD

    p = 2 + n
    h = 14695981039346656037
    tot = 0
    for _ in range(q):
        if toks[p] == b"U":
            l = int(toks[p + 1]); r = int(toks[p + 2])
            mul = int(toks[p + 3]) % MOD; add = int(toks[p + 4]) % MOD
            p += 5
            upd(1, 0, sz - 1, l, r, mul, add)
        else:
            l = int(toks[p + 1]); r = int(toks[p + 2])
            p += 3
            ans = qry(1, 0, sz - 1, l, r)
            h = ((h ^ ans) * 1099511628211) & MASK
            tot = (tot + ans) % MOD
    sys.stdout.write(f"{h} {tot}\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# Problem 8: Suffix Array + Kasai's O(N) LCP Array
# ===========================================================================


def _gen_suffix_array(rng: random.Random, n: int, variant: str) -> str:
    n = max(1, n)
    if variant == "all_equal":
        return ("a" * n) + "\n"
    if variant == "fibonacci_word":
        a, b = "a", "ab"
        while len(b) < n:
            a, b = b, b + a
        return b[:n] + "\n"
    if variant == "periodic_blocks":
        base = "".join(rng.choice("abc") for _ in range(max(2, min(11, n))))
        s = (base * (n // len(base) + 1))[:n]
        # Mutate a few positions to break pure periodicity cleanly.
        chars = list(s)
        for _ in range(max(1, n // 50)):
            chars[rng.randrange(n)] = rng.choice("abcd")
        return "".join(chars) + "\n"
    return "".join(rng.choice("abcdefgh") for _ in range(n)) + "\n"


def _oracle_suffix_array(stdin_text: str) -> str:
    s = stdin_text.strip()
    n = len(s)
    if n == 0:
        return f"0 0 {_FNV_OFFSET}\n"
    # O(N log N) doubling with counting sort (exact & fast for bench_size too).
    sa = list(range(n))
    rk = [ord(c) for c in s]
    tmp = [0] * n
    k = 1
    while True:
        sa.sort(key=lambda i: (rk[i], rk[i + k] if i + k < n else -1))
        tmp[sa[0]] = 0
        classes = 1
        for idx in range(1, n):
            a, b = sa[idx - 1], sa[idx]
            prev_pair = (rk[a], rk[a + k] if a + k < n else -1)
            cur_pair = (rk[b], rk[b + k] if b + k < n else -1)
            if cur_pair != prev_pair:
                classes += 1
            tmp[b] = classes - 1
        rk, tmp = tmp, rk
        if classes == n:
            break
        k <<= 1

    # Kasai O(N) LCP.
    pos = [0] * n
    for i, idx in enumerate(sa):
        pos[idx] = i
    lcp_sum = 0
    max_lcp = 0
    h_len = 0
    for i in range(n):
        r = pos[i]
        if r == n - 1:
            h_len = 0
            continue
        j = sa[r + 1]
        while i + h_len < n and j + h_len < n and s[i + h_len] == s[j + h_len]:
            h_len += 1
        lcp_sum += h_len
        if h_len > max_lcp:
            max_lcp = h_len
        if h_len > 0:
            h_len -= 1

    distinct = n * (n + 1) // 2 - lcp_sum
    sa_hash = _fnv1a_u64(sa)
    return f"{distinct} {max_lcp} {sa_hash}\n"


_SA_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

int main(void) {
    size_t cap = 1 << 16, n = 0;
    char *s = (char *)malloc(cap);
    int c;
    while ((c = getchar()) != EOF) {
        if (c <= ' ') continue;
        if (n + 2 >= cap) { cap <<= 1; s = (char *)realloc(s, cap); }
        s[n++] = (char)c;
    }
    if (n == 0) { printf("0 0 14695981039346656037\n"); return 0; }
    int N = (int)n;
    int alpha = N > 256 ? N + 1 : 256;
    int *sa = (int *)malloc((size_t)N * sizeof(int));
    int *rk = (int *)malloc((size_t)N * sizeof(int));
    int *tmp = (int *)malloc((size_t)N * sizeof(int));
    int *nsa = (int *)malloc((size_t)N * sizeof(int));
    int *cnt = (int *)calloc((size_t)(alpha + 2), sizeof(int));

    for (int i = 0; i < N; i++) cnt[(unsigned char)s[i]]++;
    for (int i = 1; i < 256; i++) cnt[i] += cnt[i - 1];
    for (int i = N - 1; i >= 0; i--) sa[--cnt[(unsigned char)s[i]]] = i;
    rk[sa[0]] = 0;
    int classes = 1;
    for (int i = 1; i < N; i++) {
        if (s[sa[i]] != s[sa[i - 1]]) classes++;
        rk[sa[i]] = classes - 1;
    }
    for (int k = 1; classes < N; k <<= 1) {
        int m = 0;
        for (int i = N - k; i < N; i++) nsa[m++] = i;
        for (int i = 0; i < N; i++) if (sa[i] >= k) nsa[m++] = sa[i] - k;
        memset(cnt, 0, (size_t)classes * sizeof(int));
        for (int i = 0; i < N; i++) cnt[rk[nsa[i]]]++;
        for (int i = 1; i < classes; i++) cnt[i] += cnt[i - 1];
        for (int i = N - 1; i >= 0; i--) sa[--cnt[rk[nsa[i]]]] = nsa[i];
        tmp[sa[0]] = 0;
        int nclasses = 1;
        for (int i = 1; i < N; i++) {
            int a = sa[i - 1], b = sa[i];
            int ra2 = (a + k < N) ? rk[a + k] : -1;
            int rb2 = (b + k < N) ? rk[b + k] : -1;
            if (rk[a] != rk[b] || ra2 != rb2) nclasses++;
            tmp[b] = nclasses - 1;
        }
        int *sw = rk; rk = tmp; tmp = sw;
        classes = nclasses;
    }

    int *pos = nsa;
    for (int i = 0; i < N; i++) pos[sa[i]] = i;
    uint64_t lcp_sum = 0;
    int max_lcp = 0, hlen = 0;
    for (int i = 0; i < N; i++) {
        int r = pos[i];
        if (r == N - 1) { hlen = 0; continue; }
        int j = sa[r + 1];
        while (i + hlen < N && j + hlen < N && s[i + hlen] == s[j + hlen]) hlen++;
        lcp_sum += (uint64_t)hlen;
        if (hlen > max_lcp) max_lcp = hlen;
        if (hlen > 0) hlen--;
    }
    uint64_t distinct = (uint64_t)N * (uint64_t)(N + 1) / 2ULL - lcp_sum;
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < N; i++) h = (h ^ (uint64_t)sa[i]) * 1099511628211ULL;
    printf("%llu %d %llu\n", (unsigned long long)distinct, max_lcp, (unsigned long long)h);
    return 0;
}
""".strip()

_SA_CPP = r"""
#include <iostream>
#include <string>
#include <vector>
#include <cstdint>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    string s;
    if (!(cin >> s)) { cout << "0 0 14695981039346656037\n"; return 0; }
    int n = (int)s.size();
    vector<int> sa(n), rk(n), tmp(n), nsa(n), cnt(max(256, n + 1), 0);
    for (int i = 0; i < n; i++) cnt[(unsigned char)s[i]]++;
    for (int i = 1; i < 256; i++) cnt[i] += cnt[i - 1];
    for (int i = n - 1; i >= 0; i--) sa[--cnt[(unsigned char)s[i]]] = i;
    rk[sa[0]] = 0;
    int classes = 1;
    for (int i = 1; i < n; i++) {
        if (s[sa[i]] != s[sa[i - 1]]) classes++;
        rk[sa[i]] = classes - 1;
    }
    for (int k = 1; classes < n; k <<= 1) {
        int m = 0;
        for (int i = n - k; i < n; i++) nsa[m++] = i;
        for (int i = 0; i < n; i++) if (sa[i] >= k) nsa[m++] = sa[i] - k;
        fill(cnt.begin(), cnt.begin() + classes, 0);
        for (int i = 0; i < n; i++) cnt[rk[nsa[i]]]++;
        for (int i = 1; i < classes; i++) cnt[i] += cnt[i - 1];
        for (int i = n - 1; i >= 0; i--) sa[--cnt[rk[nsa[i]]]] = nsa[i];
        tmp[sa[0]] = 0;
        int nc = 1;
        for (int i = 1; i < n; i++) {
            int a = sa[i - 1], b = sa[i];
            int ra2 = (a + k < n) ? rk[a + k] : -1;
            int rb2 = (b + k < n) ? rk[b + k] : -1;
            if (rk[a] != rk[b] || ra2 != rb2) nc++;
            tmp[b] = nc - 1;
        }
        rk.swap(tmp);
        classes = nc;
    }
    vector<int> pos(n);
    for (int i = 0; i < n; i++) pos[sa[i]] = i;
    uint64_t lcp_sum = 0;
    int max_lcp = 0, hlen = 0;
    for (int i = 0; i < n; i++) {
        int r = pos[i];
        if (r == n - 1) { hlen = 0; continue; }
        int j = sa[r + 1];
        while (i + hlen < n && j + hlen < n && s[i + hlen] == s[j + hlen]) hlen++;
        lcp_sum += (uint64_t)hlen;
        if (hlen > max_lcp) max_lcp = hlen;
        if (hlen > 0) hlen--;
    }
    uint64_t distinct = (uint64_t)n * (uint64_t)(n + 1) / 2ULL - lcp_sum;
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n; i++) h = (h ^ (uint64_t)sa[i]) * 1099511628211ULL;
    cout << distinct << ' ' << max_lcp << ' ' << h << '\n';
    return 0;
}
""".strip()

_SA_RUST = r"""
use std::io::{self, Read};

fn main() {
    let mut raw = String::new();
    io::stdin().read_to_string(&mut raw).unwrap();
    let s = raw.trim().as_bytes();
    let n = s.len();
    if n == 0 { println!("0 0 14695981039346656037"); return; }
    let mut sa = vec![0usize; n];
    let mut rk = vec![0usize; n];
    let mut tmp = vec![0usize; n];
    let mut nsa = vec![0usize; n];
    let mut cnt = vec![0usize; n.max(256) + 1];

    for &b in s { cnt[b as usize] += 1; }
    for i in 1..256 { cnt[i] += cnt[i - 1]; }
    for i in (0..n).rev() { cnt[s[i] as usize] -= 1; sa[cnt[s[i] as usize]] = i; }
    rk[sa[0]] = 0;
    let mut classes = 1usize;
    for i in 1..n {
        if s[sa[i]] != s[sa[i - 1]] { classes += 1; }
        rk[sa[i]] = classes - 1;
    }
    let mut k = 1usize;
    while classes < n {
        let mut m = 0usize;
        for i in (n - k)..n { nsa[m] = i; m += 1; }
        for i in 0..n { if sa[i] >= k { nsa[m] = sa[i] - k; m += 1; } }
        cnt[..classes].fill(0);
        for &idx in &nsa { cnt[rk[idx]] += 1; }
        for i in 1..classes { cnt[i] += cnt[i - 1]; }
        for &idx in nsa.iter().rev() { cnt[rk[idx]] -= 1; sa[cnt[rk[idx]]] = idx; }
        tmp[sa[0]] = 0;
        let mut nc = 1usize;
        for i in 1..n {
            let a = sa[i - 1]; let b = sa[i];
            let ra2 = if a + k < n { rk[a + k] as isize } else { -1 };
            let rb2 = if b + k < n { rk[b + k] as isize } else { -1 };
            if rk[a] != rk[b] || ra2 != rb2 { nc += 1; }
            tmp[b] = nc - 1;
        }
        std::mem::swap(&mut rk, &mut tmp);
        classes = nc;
        k <<= 1;
    }
    let mut pos = vec![0usize; n];
    for (i, &idx) in sa.iter().enumerate() { pos[idx] = i; }
    let mut lcp_sum = 0u64;
    let mut max_lcp = 0usize;
    let mut hlen = 0usize;
    for i in 0..n {
        let r = pos[i];
        if r == n - 1 { hlen = 0; continue; }
        let j = sa[r + 1];
        while i + hlen < n && j + hlen < n && s[i + hlen] == s[j + hlen] { hlen += 1; }
        lcp_sum += hlen as u64;
        if hlen > max_lcp { max_lcp = hlen; }
        if hlen > 0 { hlen -= 1; }
    }
    let distinct = (n as u64) * ((n + 1) as u64) / 2 - lcp_sum;
    let mut h: u64 = 14695981039346656037;
    for &idx in &sa { h = (h ^ (idx as u64)).wrapping_mul(1099511628211); }
    println!("{} {} {}", distinct, max_lcp, h);
}
""".strip()

_SA_GO = r"""
package main

import (
	"bytes"
	"fmt"
	"io"
	"os"
)

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	s := bytes.TrimSpace(raw)
	n := len(s)
	if n == 0 {
		fmt.Println("0 0 14695981039346656037")
		return
	}
	sa := make([]int, n)
	rk := make([]int, n)
	tmp := make([]int, n)
	nsa := make([]int, n)
	alpha := 256
	if n+1 > alpha {
		alpha = n + 1
	}
	cnt := make([]int, alpha)
	for _, b := range s {
		cnt[b]++
	}
	for i := 1; i < 256; i++ {
		cnt[i] += cnt[i-1]
	}
	for i := n - 1; i >= 0; i-- {
		cnt[s[i]]--
		sa[cnt[s[i]]] = i
	}
	rk[sa[0]] = 0
	classes := 1
	for i := 1; i < n; i++ {
		if s[sa[i]] != s[sa[i-1]] {
			classes++
		}
		rk[sa[i]] = classes - 1
	}
	for k := 1; classes < n; k <<= 1 {
		m := 0
		for i := n - k; i < n; i++ {
			nsa[m] = i
			m++
		}
		for i := 0; i < n; i++ {
			if sa[i] >= k {
				nsa[m] = sa[i] - k
				m++
			}
		}
		for i := 0; i < classes; i++ {
			cnt[i] = 0
		}
		for _, idx := range nsa {
			cnt[rk[idx]]++
		}
		for i := 1; i < classes; i++ {
			cnt[i] += cnt[i-1]
		}
		for i := n - 1; i >= 0; i-- {
			idx := nsa[i]
			cnt[rk[idx]]--
			sa[cnt[rk[idx]]] = idx
		}
		tmp[sa[0]] = 0
		nc := 1
		for i := 1; i < n; i++ {
			a, b := sa[i-1], sa[i]
			ra2, rb2 := -1, -1
			if a+k < n {
				ra2 = rk[a+k]
			}
			if b+k < n {
				rb2 = rk[b+k]
			}
			if rk[a] != rk[b] || ra2 != rb2 {
				nc++
			}
			tmp[b] = nc - 1
		}
		rk, tmp = tmp, rk
		classes = nc
	}
	pos := make([]int, n)
	for i, idx := range sa {
		pos[idx] = i
	}
	var lcpSum uint64
	maxLcp, hlen := 0, 0
	for i := 0; i < n; i++ {
		r := pos[i]
		if r == n-1 {
			hlen = 0
			continue
		}
		j := sa[r+1]
		for i+hlen < n && j+hlen < n && s[i+hlen] == s[j+hlen] {
			hlen++
		}
		lcpSum += uint64(hlen)
		if hlen > maxLcp {
			maxLcp = hlen
		}
		if hlen > 0 {
			hlen--
		}
	}
	distinct := uint64(n)*uint64(n+1)/2 - lcpSum
	var h uint64 = 14695981039346656037
	for _, idx := range sa {
		h = (h ^ uint64(idx)) * 1099511628211
	}
	fmt.Printf("%d %d %d\n", distinct, maxLcp, h)
}
""".strip()

_SA_PY = r"""
import sys

def main() -> None:
    s = sys.stdin.read().strip()
    n = len(s)
    if n == 0:
        sys.stdout.write("0 0 14695981039346656037\n")
        return
    sa = list(range(n))
    rk = [ord(c) for c in s]
    tmp = [0] * n
    k = 1
    while True:
        sa.sort(key=lambda i: (rk[i], rk[i + k] if i + k < n else -1))
        tmp[sa[0]] = 0
        classes = 1
        for idx in range(1, n):
            a = sa[idx - 1]; b = sa[idx]
            if rk[a] != rk[b] or (rk[a + k] if a + k < n else -1) != (rk[b + k] if b + k < n else -1):
                classes += 1
            tmp[b] = classes - 1
        rk, tmp = tmp, rk
        if classes == n:
            break
        k <<= 1
    pos = [0] * n
    for i, idx in enumerate(sa):
        pos[idx] = i
    lcp_sum = 0; max_lcp = 0; hlen = 0
    for i in range(n):
        r = pos[i]
        if r == n - 1:
            hlen = 0
            continue
        j = sa[r + 1]
        while i + hlen < n and j + hlen < n and s[i + hlen] == s[j + hlen]:
            hlen += 1
        lcp_sum += hlen
        if hlen > max_lcp:
            max_lcp = hlen
        if hlen > 0:
            hlen -= 1
    distinct = n * (n + 1) // 2 - lcp_sum
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for idx in sa:
        h = ((h ^ idx) * 1099511628211) & mask
    sys.stdout.write(f"{distinct} {max_lcp} {h}\n")

if __name__ == "__main__":
    main()
""".strip()


# ===========================================================================
# Verified Slow Baselines for ``mode="optimize"`` RLVR Tasks
# ===========================================================================

SLOW_BASELINES: dict[tuple[str, str], str] = {
    ("sort_u64", "python"): r"""
import sys

def main() -> None:
    toks = sys.stdin.read().split()
    n = int(toks[0]) if toks else 0
    arr = [int(x) for x in toks[1 : n + 1]]
    # Intentionally slow pure-Python heapsort baseline (no C Timsort) to optimize.
    for start in range(n // 2 - 1, -1, -1):
        root = start
        while True:
            child = 2 * root + 1
            if child >= n:
                break
            if child + 1 < n and arr[child] < arr[child + 1]:
                child += 1
            if arr[root] < arr[child]:
                arr[root], arr[child] = arr[child], arr[root]
                root = child
            else:
                break
    for end in range(n - 1, 0, -1):
        arr[0], arr[end] = arr[end], arr[0]
        root = 0
        while True:
            child = 2 * root + 1
            if child >= end:
                break
            if child + 1 < end and arr[child] < arr[child + 1]:
                child += 1
            if arr[root] < arr[child]:
                arr[root], arr[child] = arr[child], arr[root]
                root = child
            else:
                break
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for v in arr:
        h = ((h ^ v) * 1099511628211) & mask
    if n == 0:
        print(f"{h} 0 0 0")
    else:
        print(f"{h} {arr[0]} {arr[n // 2]} {arr[-1]}")

if __name__ == "__main__":
    main()
""".strip(),
    ("sort_u64", "c"): r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

int main(void) {
    int n;
    if (scanf("%d", &n) != 1) return 0;
    uint64_t *a = (uint64_t *)malloc((size_t)(n + 1) * sizeof(uint64_t));
    for (int i = 0; i < n; i++) scanf("%llu", (unsigned long long *)&a[i]);
    /* Intentionally slow O(N^2) insertion sort baseline to optimize. */
    for (int i = 1; i < n; i++) {
        uint64_t key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n; i++) h = (h ^ a[i]) * 1099511628211ULL;
    if (n == 0) printf("%llu 0 0 0\n", (unsigned long long)h);
    else printf("%llu %llu %llu %llu\n", (unsigned long long)h, (unsigned long long)a[0], (unsigned long long)a[n / 2], (unsigned long long)a[n - 1]);
    return 0;
}
""".strip(),
    ("fenwick_range_sum", "python"): r"""
import sys

def main() -> None:
    toks = sys.stdin.read().split()
    n, q = int(toks[0]), int(toks[1])
    arr = [0] * (n + 1)
    h = 14695981039346656037
    mask = (1 << 64) - 1
    tot = 0
    p = 2
    # Intentionally naive O(N*Q) scan baseline to optimize.
    for _ in range(q):
        if toks[p] == "U":
            arr[int(toks[p + 1])] += int(toks[p + 2])
        else:
            l, r = int(toks[p + 1]), int(toks[p + 2])
            ans = sum(arr[l : r + 1])
            h = ((h ^ (ans & mask)) * 1099511628211) & mask
            tot += ans
        p += 3
    print(f"{h} {tot}")

if __name__ == "__main__":
    main()
""".strip(),
    ("fenwick_range_sum", "c"): r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

int main(void) {
    int n, q;
    if (scanf("%d %d", &n, &q) != 2) return 0;
    int64_t *a = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    uint64_t h = 14695981039346656037ULL;
    int64_t tot = 0;
    char op[4];
    /* Intentionally slow O(N*Q) scan baseline to optimize. */
    for (int i = 0; i < q; i++) {
        scanf("%3s", op);
        if (op[0] == 'U') {
            int idx; long long d; scanf("%d %lld", &idx, &d);
            a[idx] += d;
        } else {
            int l, r; scanf("%d %d", &l, &r);
            int64_t s = 0;
            for (int j = l; j <= r; j++) s += a[j];
            h = (h ^ (uint64_t)s) * 1099511628211ULL;
            tot += s;
        }
    }
    printf("%llu %lld\n", (unsigned long long)h, (long long)tot);
    return 0;
}
""".strip(),
    ("lazy_segtree", "python"): r"""
import sys

MOD = 998244353
MASK = (1 << 64) - 1

def main() -> None:
    toks = sys.stdin.read().split()
    n, q = int(toks[0]), int(toks[1])
    a = [int(x) % MOD for x in toks[2 : 2 + n]]
    p = 2 + n
    h = 14695981039346656037
    tot = 0
    # Intentionally naive O(N*Q) range loop baseline to optimize.
    for _ in range(q):
        if toks[p] == "U":
            l, r = int(toks[p + 1]), int(toks[p + 2])
            mul, add = int(toks[p + 3]) % MOD, int(toks[p + 4]) % MOD
            p += 5
            for i in range(l, r + 1):
                a[i] = (a[i] * mul + add) % MOD
        else:
            l, r = int(toks[p + 1]), int(toks[p + 2])
            p += 3
            ans = sum(a[l : r + 1]) % MOD
            h = ((h ^ ans) * 1099511628211) & MASK
            tot = (tot + ans) % MOD
    print(f"{h} {tot}")

if __name__ == "__main__":
    main()
""".strip(),
    ("lazy_segtree", "c"): r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#define MOD 998244353ULL

int main(void) {
    int n, q;
    if (scanf("%d %d", &n, &q) != 2) return 0;
    uint64_t *a = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    for (int i = 0; i < n; i++) { unsigned long long v; scanf("%llu", &v); a[i] = v % MOD; }
    uint64_t h = 14695981039346656037ULL, tot = 0;
    char op[4];
    /* Intentionally slow O(N*Q) loop baseline to optimize. */
    for (int i = 0; i < q; i++) {
        scanf("%3s", op);
        if (op[0] == 'U') {
            int l, r; unsigned long long mul, add;
            scanf("%d %d %llu %llu", &l, &r, &mul, &add);
            mul %= MOD; add %= MOD;
            for (int j = l; j <= r; j++) a[j] = (a[j] * mul + add) % MOD;
        } else {
            int l, r; scanf("%d %d", &l, &r);
            uint64_t ans = 0;
            for (int j = l; j <= r; j++) ans = (ans + a[j]) % MOD;
            h = (h ^ ans) * 1099511628211ULL;
            tot = (tot + ans) % MOD;
        }
    }
    printf("%llu %llu\n", (unsigned long long)h, (unsigned long long)tot);
    return 0;
}
""".strip(),
}


def build_extended_problems(problem_cls: type[AlgoProblem]) -> dict[str, AlgoProblem]:
    """Instantiate the four extended production problems using ``AlgoProblem`` from ``algos_multilang``."""
    return {
        "tarjan_scc": problem_cls(
            problem_id="tarjan_scc",
            category="graphs",
            title="Strongly Connected Components & Condensation Stats (Iterative Tarjan)",
            statement=(
                "Read `N M`, followed by M directed edges `u v` (0 <= u, v < N; self-loops and parallel edges allowed). "
                "Compute all Strongly Connected Components (use an iterative algorithm to avoid stack overflow on deep chains) "
                "and print `<num_sccs> <largest_scc_size> <cross_scc_edge_count> <sum_of_squared_scc_sizes>`."
            ),
            edge_sizes=(1, 4, 32, 256),
            bench_size=15000,
            variants=("random_sparse", "long_chain_plus_backedge", "multi_clique_rings", "disconnected_selfloops"),
            generate=_gen_tarjan_scc,
            oracle=_oracle_tarjan_scc,
            references={
                "c": _TARJAN_C,
                "cpp": _TARJAN_CPP,
                "rust": _TARJAN_RUST,
                "go": _TARJAN_GO,
                "python": _TARJAN_PY,
            },
        ),
        "dinic_maxflow": problem_cls(
            problem_id="dinic_maxflow",
            category="graphs",
            title="Maximum Flow on Directed Networks (Dinic 64-bit Capacities)",
            statement=(
                "Read `N M S T`, followed by M directed edges `u v cap` (0 <= u, v < N, 0 <= cap <= 10^9; "
                "parallel edges and self-loops allowed). Print the exact 64-bit integer maximum flow from S to T."
            ),
            edge_sizes=(2, 8, 32, 128),
            bench_size=600,
            variants=("layered_dag", "anti_ek_diamond", "dense_random", "disconnected"),
            generate=_gen_dinic,
            oracle=_oracle_dinic,
            references={
                "c": _DINIC_C,
                "cpp": _DINIC_CPP,
                "rust": _DINIC_RUST,
                "go": _DINIC_GO,
                "python": _DINIC_PY,
            },
        ),
        "lazy_segtree": problem_cls(
            problem_id="lazy_segtree",
            category="data_structures",
            title="Lazy Segment Tree (Range Affine Transform + Range Sum mod 998244353)",
            statement=(
                "Read `N Q`, followed by N initial integers a_0..a_{N-1}, then Q operations (0-indexed inclusive ranges): "
                "`U l r mul add` sets a_i = (mul * a_i + add) mod 998244353 for l <= i <= r; "
                "`Q l r` computes sum(a[l..r]) mod 998244353. "
                "Print `<fnv1a_64_hash_of_query_answers> <sum_of_query_answers_mod_998244353>`."
            ),
            edge_sizes=(1, 4, 32, 128),
            bench_size=12000,
            variants=("mixed_affine", "zero_reset_heavy", "full_range_stress"),
            generate=_gen_lazy_segtree,
            oracle=_oracle_lazy_segtree,
            references={
                "c": _LAZY_C,
                "cpp": _LAZY_CPP,
                "rust": _LAZY_RUST,
                "go": _LAZY_GO,
                "python": _LAZY_PY,
            },
        ),
        "suffix_array_lcp": problem_cls(
            problem_id="suffix_array_lcp",
            category="strings",
            title="Suffix Array + Kasai LCP (Distinct Substrings & Longest Repeat)",
            statement=(
                "Read a single lowercase ASCII string S of length N. Build its suffix array SA (0-indexed) and LCP array "
                "and print `<distinct_substring_count> <longest_repeated_substring_len> <fnv1a_64_hash_of_SA>`."
            ),
            edge_sizes=(1, 4, 32, 128),
            bench_size=15000,
            variants=("random_alpha", "fibonacci_word", "all_equal", "periodic_blocks"),
            generate=_gen_suffix_array,
            oracle=_oracle_suffix_array,
            references={
                "c": _SA_C,
                "cpp": _SA_CPP,
                "rust": _SA_RUST,
                "go": _SA_GO,
                "python": _SA_PY,
            },
        ),
    }

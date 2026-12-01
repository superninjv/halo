"""Verified native C, C++, Rust, and Go references for 6 core Easy/Medium algorithm families.

Upgrades `edit_distance_dp`, `huffman_optimal_bits`, `matrix_chain_dp`, `knapsack_bounded`,
`lis_strict_nlogn`, and `mst_kruskal` from Python-only to full 5-language (`c`, `cpp`, `rust`,
`go`, `python`) coverage—enabling same-language `min(gcc, clang)` speed baselines, calibrated
same-language LOC targets, and active Online SDPG privileged-teacher OPD across all 5 languages.
"""

from __future__ import annotations

from .algos_multilang import ALGO_CATALOG

# ---------------------------------------------------------------------------
# 1. edit_distance_dp — O(min(N, M)) Rolling-Row Levenshtein Distance
# ---------------------------------------------------------------------------

_EDIT_DIST_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int min3(int a, int b, int c) {
    int m = a < b ? a : b;
    return m < c ? m : c;
}

int main(void) {
    static char a[8192], b[8192];
    if (scanf("%8191s %8191s", a, b) != 2) return 1;
    size_t n = strlen(a), m = strlen(b);
    int *dp = (int *)malloc((m + 1) * sizeof(int));
    if (!dp) return 2;
    for (size_t j = 0; j <= m; j++) dp[j] = (int)j;
    for (size_t i = 1; i <= n; i++) {
        int prev = dp[0];
        dp[0] = (int)i;
        for (size_t j = 1; j <= m; j++) {
            int cur = dp[j];
            if (a[i - 1] == b[j - 1]) dp[j] = prev;
            else dp[j] = 1 + min3(prev, cur, dp[j - 1]);
            prev = cur;
        }
    }
    printf("%d\n", dp[m]);
    free(dp);
    return 0;
}
""".strip()

_EDIT_DIST_CPP = r"""
#include <algorithm>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::string a, b;
    if (!(std::cin >> a >> b)) return 1;
    const size_t n = a.size(), m = b.size();
    std::vector<int> dp(m + 1);
    std::iota(dp.begin(), dp.end(), 0);
    for (size_t i = 1; i <= n; ++i) {
        int prev = dp[0];
        dp[0] = static_cast<int>(i);
        for (size_t j = 1; j <= m; ++j) {
            int cur = dp[j];
            if (a[i - 1] == b[j - 1]) dp[j] = prev;
            else dp[j] = 1 + std::min({prev, cur, dp[j - 1]});
            prev = cur;
        }
    }
    std::cout << dp[m] << '\n';
    return 0;
}
""".strip()

_EDIT_DIST_RUST = r"""
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let a = it.next().unwrap().as_bytes();
    let b = it.next().unwrap().as_bytes();
    let m = b.len();
    let mut dp: Vec<usize> = (0..=m).collect();
    for (i, &ca) in a.iter().enumerate() {
        let mut prev = dp[0];
        dp[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cur = dp[j + 1];
            dp[j + 1] = if ca == cb {
                prev
            } else {
                1 + prev.min(cur).min(dp[j])
            };
            prev = cur;
        }
    }
    println!("{}", dp[m]);
}
""".strip()

_EDIT_DIST_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"os"
)

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var a, b string
	if _, err := fmt.Fscan(in, &a, &b); err != nil {
		os.Exit(1)
	}
	n, m := len(a), len(b)
	dp := make([]int, m+1)
	for j := 0; j <= m; j++ {
		dp[j] = j
	}
	for i := 1; i <= n; i++ {
		prev := dp[0]
		dp[0] = i
		for j := 1; j <= m; j++ {
			cur := dp[j]
			if a[i-1] == b[j-1] {
				dp[j] = prev
			} else {
				best := prev
				if cur < best {
					best = cur
				}
				if dp[j-1] < best {
					best = dp[j-1]
				}
				dp[j] = 1 + best
			}
			prev = cur
		}
	}
	fmt.Println(dp[m])
}
""".strip()


# ---------------------------------------------------------------------------
# 2. huffman_optimal_bits — Optimal Huffman Encoded Bit Length
# ---------------------------------------------------------------------------

_HUFFMAN_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void sift_down(uint64_t *h, size_t n, size_t i) {
    uint64_t val = h[i];
    while (1) {
        size_t l = (i << 1) + 1, r = l + 1, sm = i;
        if (l < n && h[l] < val) sm = l;
        if (r < n && h[r] < (sm == i ? val : h[sm])) sm = r;
        if (sm == i) break;
        h[i] = h[sm];
        i = sm;
    }
    h[i] = val;
}

int main(void) {
    size_t n = 0;
    if (scanf("%zu", &n) != 1) return 1;
    uint64_t *h = (uint64_t *)malloc(n * sizeof(uint64_t));
    if (!h) return 2;
    for (size_t i = 0; i < n; i++) {
        unsigned long long x = 0;
        if (scanf("%llu", &x) != 1) return 1;
        h[i] = (uint64_t)x;
    }
    if (n == 1) {
        printf("%llu\n", (unsigned long long)h[0]);
        free(h);
        return 0;
    }
    for (size_t i = n / 2; i > 0; i--) sift_down(h, n, i - 1);
    uint64_t tot = 0;
    while (n > 1) {
        uint64_t a = h[0];
        h[0] = h[--n];
        sift_down(h, n, 0);
        uint64_t b = h[0];
        uint64_t s = a + b;
        tot += s;
        h[0] = s;
        sift_down(h, n, 0);
    }
    printf("%llu\n", (unsigned long long)tot);
    free(h);
    return 0;
}
""".strip()

_HUFFMAN_CPP = r"""
#include <cstdint>
#include <functional>
#include <iostream>
#include <queue>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    size_t n = 0;
    if (!(std::cin >> n)) return 1;
    std::vector<uint64_t> vals(n);
    for (size_t i = 0; i < n; ++i) std::cin >> vals[i];
    if (n == 1) {
        std::cout << vals[0] << '\n';
        return 0;
    }
    std::priority_queue<uint64_t, std::vector<uint64_t>, std::greater<uint64_t>> pq(vals.begin(), vals.end());
    uint64_t tot = 0;
    while (pq.size() > 1) {
        uint64_t a = pq.top(); pq.pop();
        uint64_t b = pq.top(); pq.pop();
        uint64_t s = a + b;
        tot += s;
        pq.push(s);
    }
    std::cout << tot << '\n';
    return 0;
}
""".strip()

_HUFFMAN_RUST = r"""
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut pq: BinaryHeap<Reverse<u64>> = BinaryHeap::with_capacity(n);
    for _ in 0..n {
        let v: u64 = it.next().unwrap().parse().unwrap();
        pq.push(Reverse(v));
    }
    if n == 1 {
        println!("{}", pq.pop().unwrap().0);
        return;
    }
    let mut tot: u64 = 0;
    while pq.len() > 1 {
        let a = pq.pop().unwrap().0;
        let b = pq.pop().unwrap().0;
        let sum = a + b;
        tot += sum;
        pq.push(Reverse(sum));
    }
    println!("{}", tot);
}
""".strip()

_HUFFMAN_GO = r"""
package main

import (
	"bufio"
	"container/heap"
	"fmt"
	"os"
)

type minHeap []uint64

func (h minHeap) Len() int           { return len(h) }
func (h minHeap) Less(i, j int) bool { return h[i] < h[j] }
func (h minHeap) Swap(i, j int)      { h[i], h[j] = h[j], h[i] }
func (h *minHeap) Push(x any)        { *h = append(*h, x.(uint64)) }
func (h *minHeap) Pop() any {
	old := *h
	v := old[len(old)-1]
	*h = old[:len(old)-1]
	return v
}

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var n int
	if _, err := fmt.Fscan(in, &n); err != nil {
		os.Exit(1)
	}
	h := make(minHeap, n)
	for i := 0; i < n; i++ {
		fmt.Fscan(in, &h[i])
	}
	if n == 1 {
		fmt.Println(h[0])
		return
	}
	heap.Init(&h)
	var tot uint64
	for len(h) > 1 {
		a := heap.Pop(&h).(uint64)
		b := heap.Pop(&h).(uint64)
		s := a + b
		tot += s
		heap.Push(&h, s)
	}
	fmt.Println(tot)
}
""".strip()


# ---------------------------------------------------------------------------
# 3. matrix_chain_dp — Optimal Matrix Chain Multiplication (Interval DP)
# ---------------------------------------------------------------------------

_MCM_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    int n = 0;
    if (scanf("%d", &n) != 1) return 1;
    uint64_t *d = (uint64_t *)malloc((size_t)(n + 1) * sizeof(uint64_t));
    uint64_t *dp = (uint64_t *)calloc((size_t)n * (size_t)n, sizeof(uint64_t));
    for (int i = 0; i <= n; i++) {
        unsigned long long x = 0;
        if (scanf("%llu", &x) != 1) return 1;
        d[i] = (uint64_t)x;
    }
    for (int len = 2; len <= n; len++) {
        for (int i = 0; i + len <= n; i++) {
            int j = i + len - 1;
            uint64_t best = UINT64_MAX;
            uint64_t prod = d[i] * d[j + 1];
            for (int k = i; k < j; k++) {
                uint64_t cost = dp[i * n + k] + dp[(k + 1) * n + j] + prod * d[k + 1];
                if (cost < best) best = cost;
            }
            dp[i * n + j] = best;
        }
    }
    printf("%llu\n", (unsigned long long)dp[n - 1]);
    free(dp);
    free(d);
    return 0;
}
""".strip()

_MCM_CPP = r"""
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n = 0;
    if (!(std::cin >> n)) return 1;
    std::vector<uint64_t> d(n + 1);
    for (int i = 0; i <= n; ++i) std::cin >> d[i];
    std::vector<uint64_t> dp(static_cast<size_t>(n) * n, 0);
    for (int len = 2; len <= n; ++len) {
        for (int i = 0; i + len <= n; ++i) {
            int j = i + len - 1;
            uint64_t best = std::numeric_limits<uint64_t>::max();
            uint64_t prod = d[i] * d[j + 1];
            for (int k = i; k < j; ++k) {
                uint64_t cost = dp[i * n + k] + dp[(k + 1) * n + j] + prod * d[k + 1];
                if (cost < best) best = cost;
            }
            dp[i * n + j] = best;
        }
    }
    std::cout << dp[n - 1] << '\n';
    return 0;
}
""".strip()

_MCM_RUST = r"""
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut d: Vec<u64> = Vec::with_capacity(n + 1);
    for _ in 0..=n {
        d.push(it.next().unwrap().parse().unwrap());
    }
    let mut dp = vec![0u64; n * n];
    for len in 2..=n {
        for i in 0..=(n - len) {
            let j = i + len - 1;
            let prod = d[i] * d[j + 1];
            let mut best = u64::MAX;
            for k in i..j {
                let cost = dp[i * n + k] + dp[(k + 1) * n + j] + prod * d[k + 1];
                if cost < best {
                    best = cost;
                }
            }
            dp[i * n + j] = best;
        }
    }
    println!("{}", dp[n - 1]);
}
""".strip()

_MCM_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
)

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var n int
	if _, err := fmt.Fscan(in, &n); err != nil {
		os.Exit(1)
	}
	d := make([]uint64, n+1)
	for i := 0; i <= n; i++ {
		fmt.Fscan(in, &d[i])
	}
	dp := make([]uint64, n*n)
	for length := 2; length <= n; length++ {
		for i := 0; i+length <= n; i++ {
			j := i + length - 1
			prod := d[i] * d[j+1]
			var best uint64 = math.MaxUint64
			for k := i; k < j; k++ {
				cost := dp[i*n+k] + dp[(k+1)*n+j] + prod*d[k+1]
				if cost < best {
					best = cost
				}
			}
			dp[i*n+j] = best
		}
	}
	fmt.Println(dp[n-1])
}
""".strip()


# ---------------------------------------------------------------------------
# 4. knapsack_bounded — Multi-Copy Bounded Knapsack (Binary Splitting)
# ---------------------------------------------------------------------------

_KNAPSACK_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    int n = 0, cap = 0;
    if (scanf("%d %d", &n, &cap) != 2) return 1;
    int64_t *dp = (int64_t *)calloc((size_t)(cap + 1), sizeof(int64_t));
    for (int i = 0; i < n; i++) {
        int w = 0, v = 0, c = 0;
        if (scanf("%d %d %d", &w, &v, &c) != 3) return 1;
        for (int k = 1; c > 0; k <<= 1) {
            int take = k < c ? k : c;
            c -= take;
            int bw = w * take;
            int64_t bv = (int64_t)v * take;
            if (bw <= cap) {
                for (int j = cap; j >= bw; j--) {
                    int64_t nv = dp[j - bw] + bv;
                    if (nv > dp[j]) dp[j] = nv;
                }
            }
        }
    }
    printf("%lld\n", (long long)dp[cap]);
    free(dp);
    return 0;
}
""".strip()

_KNAPSACK_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n = 0, cap = 0;
    if (!(std::cin >> n >> cap)) return 1;
    std::vector<int64_t> dp(cap + 1, 0);
    for (int i = 0; i < n; ++i) {
        int w = 0, v = 0, c = 0;
        std::cin >> w >> v >> c;
        for (int k = 1; c > 0; k <<= 1) {
            int take = std::min(k, c);
            c -= take;
            int bw = w * take;
            int64_t bv = static_cast<int64_t>(v) * take;
            if (bw <= cap) {
                for (int j = cap; j >= bw; --j) {
                    dp[j] = std::max(dp[j], dp[j - bw] + bv);
                }
            }
        }
    }
    std::cout << dp[cap] << '\n';
    return 0;
}
""".strip()

_KNAPSACK_RUST = r"""
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let cap: usize = it.next().unwrap().parse().unwrap();
    let mut dp = vec![0i64; cap + 1];
    for _ in 0..n {
        let w: usize = it.next().unwrap().parse().unwrap();
        let v: i64 = it.next().unwrap().parse().unwrap();
        let mut c: usize = it.next().unwrap().parse().unwrap();
        let mut k = 1usize;
        while c > 0 {
            let take = k.min(c);
            c -= take;
            k <<= 1;
            let bw = w * take;
            let bv = v * (take as i64);
            if bw <= cap {
                for j in (bw..=cap).rev() {
                    let nv = dp[j - bw] + bv;
                    if nv > dp[j] {
                        dp[j] = nv;
                    }
                }
            }
        }
    }
    println!("{}", dp[cap]);
}
""".strip()

_KNAPSACK_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"os"
)

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var n, cap int
	if _, err := fmt.Fscan(in, &n, &cap); err != nil {
		os.Exit(1)
	}
	dp := make([]int64, cap+1)
	for i := 0; i < n; i++ {
		var w, c int
		var v int64
		fmt.Fscan(in, &w, &v, &c)
		for k := 1; c > 0; k <<= 1 {
			take := k
			if c < take {
				take = c
			}
			c -= take
			bw := w * take
			bv := v * int64(take)
			if bw > cap {
				continue
			}
			for j := cap; j >= bw; j-- {
				if nv := dp[j-bw] + bv; nv > dp[j] {
					dp[j] = nv
				}
			}
		}
	}
	fmt.Println(dp[cap])
}
""".strip()


# ---------------------------------------------------------------------------
# 5. lis_strict_nlogn — O(N log N) Strict LIS Length + Indices
# ---------------------------------------------------------------------------

_LIS_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static size_t lower_bound_i64(const int64_t *a, size_t n, int64_t x) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (a[mid] < x) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

int main(void) {
    size_t n = 0;
    if (scanf("%zu", &n) != 1) return 1;
    int64_t *tails = (int64_t *)malloc(n * sizeof(int64_t));
    int *tidx = (int *)malloc(n * sizeof(int));
    int *prev = (int *)malloc(n * sizeof(int));
    int *res = (int *)malloc(n * sizeof(int));
    size_t len = 0;
    for (size_t i = 0; i < n; i++) {
        long long x = 0;
        if (scanf("%lld", &x) != 1) return 1;
        size_t pos = lower_bound_i64(tails, len, (int64_t)x);
        tails[pos] = (int64_t)x;
        tidx[pos] = (int)i;
        prev[i] = pos > 0 ? tidx[pos - 1] : -1;
        if (pos == len) len++;
    }
    printf("%zu\n", len);
    int cur = len ? tidx[len - 1] : -1;
    for (size_t k = len; k > 0; k--) {
        res[k - 1] = cur;
        cur = prev[cur];
    }
    for (size_t k = 0; k < len; k++) {
        if (k) putchar(' ');
        printf("%d", res[k]);
    }
    putchar('\n');
    free(res); free(prev); free(tidx); free(tails);
    return 0;
}
""".strip()

_LIS_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    size_t n = 0;
    if (!(std::cin >> n)) return 1;
    std::vector<int64_t> tails;
    std::vector<int> tidx, prev(n, -1);
    tails.reserve(n);
    tidx.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        int64_t x = 0;
        std::cin >> x;
        auto it = std::lower_bound(tails.begin(), tails.end(), x);
        size_t pos = static_cast<size_t>(it - tails.begin());
        if (pos == tails.size()) {
            tails.push_back(x);
            tidx.push_back(static_cast<int>(i));
        } else {
            tails[pos] = x;
            tidx[pos] = static_cast<int>(i);
        }
        if (pos > 0) prev[i] = tidx[pos - 1];
    }
    std::vector<int> res(tails.size());
    int cur = tidx.empty() ? -1 : tidx.back();
    for (size_t k = res.size(); k > 0; --k) {
        res[k - 1] = cur;
        cur = prev[cur];
    }
    std::cout << res.size() << '\n';
    for (size_t k = 0; k < res.size(); ++k) {
        if (k) std::cout << ' ';
        std::cout << res[k];
    }
    std::cout << '\n';
    return 0;
}
""".strip()

_LIS_RUST = r"""
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let mut tails: Vec<i64> = Vec::with_capacity(n);
    let mut tidx: Vec<usize> = Vec::with_capacity(n);
    let mut prev: Vec<isize> = vec![-1; n];
    for i in 0..n {
        let x: i64 = it.next().unwrap().parse().unwrap();
        let pos = tails.partition_point(|&v| v < x);
        if pos == tails.len() {
            tails.push(x);
            tidx.push(i);
        } else {
            tails[pos] = x;
            tidx[pos] = i;
        }
        if pos > 0 {
            prev[i] = tidx[pos - 1] as isize;
        }
    }
    let mut res = Vec::with_capacity(tails.len());
    let mut cur = tidx.last().map(|&v| v as isize).unwrap_or(-1);
    while cur != -1 {
        res.push(cur as usize);
        cur = prev[cur as usize];
    }
    res.reverse();
    println!("{}", res.len());
    let line: Vec<String> = res.iter().map(|v| v.to_string()).collect();
    println!("{}", line.join(" "));
}
""".strip()

_LIS_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
)

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var n int
	if _, err := fmt.Fscan(in, &n); err != nil {
		os.Exit(1)
	}
	tails := make([]int64, 0, n)
	tidx := make([]int, 0, n)
	prev := make([]int, n)
	for i := range prev {
		prev[i] = -1
	}
	for i := 0; i < n; i++ {
		var x int64
		fmt.Fscan(in, &x)
		pos := sort.Search(len(tails), func(k int) bool { return tails[k] >= x })
		if pos == len(tails) {
			tails = append(tails, x)
			tidx = append(tidx, i)
		} else {
			tails[pos] = x
			tidx[pos] = i
		}
		if pos > 0 {
			prev[i] = tidx[pos-1]
		}
	}
	res := make([]int, len(tails))
	cur := -1
	if len(tidx) > 0 {
		cur = tidx[len(tidx)-1]
	}
	for k := len(res) - 1; k >= 0; k-- {
		res[k] = cur
		cur = prev[cur]
	}
	var sb strings.Builder
	sb.WriteString(strconv.Itoa(len(res)))
	sb.WriteByte('\n')
	for i, idx := range res {
		if i > 0 {
			sb.WriteByte(' ')
		}
		sb.WriteString(strconv.Itoa(idx))
	}
	sb.WriteByte('\n')
	os.Stdout.WriteString(sb.String())
}
""".strip()


# ---------------------------------------------------------------------------
# 6. mst_kruskal — Minimum Spanning Forest (Kruskal DSU, 64-bit Weights)
# ---------------------------------------------------------------------------

_MST_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { int u, v; int64_t w; } Edge;

static int cmp_edge(const void *a, const void *b) {
    int64_t wa = ((const Edge *)a)->w, wb = ((const Edge *)b)->w;
    return (wa > wb) - (wa < wb);
}

static int dsu_find(int *par, int x) {
    while (par[x] != x) {
        par[x] = par[par[x]];
        x = par[x];
    }
    return x;
}

int main(void) {
    int n = 0, m = 0;
    if (scanf("%d %d", &n, &m) != 2) return 1;
    Edge *edges = m ? (Edge *)malloc((size_t)m * sizeof(Edge)) : NULL;
    for (int i = 0; i < m; i++) {
        long long w = 0;
        if (scanf("%d %d %lld", &edges[i].u, &edges[i].v, &w) != 3) return 1;
        edges[i].w = (int64_t)w;
    }
    if (m > 1) qsort(edges, (size_t)m, sizeof(Edge), cmp_edge);
    int *par = (int *)malloc((size_t)n * sizeof(int));
    int *sz = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) { par[i] = i; sz[i] = 1; }
    int64_t tot = 0;
    int comps = n;
    for (int i = 0; i < m; i++) {
        int ru = dsu_find(par, edges[i].u);
        int rv = dsu_find(par, edges[i].v);
        if (ru != rv) {
            if (sz[ru] < sz[rv]) { int t = ru; ru = rv; rv = t; }
            par[rv] = ru;
            sz[ru] += sz[rv];
            tot += edges[i].w;
            comps--;
        }
    }
    printf("%lld %d\n", (long long)tot, comps);
    free(sz); free(par); free(edges);
    return 0;
}
""".strip()

_MST_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

struct Edge { int u, v; int64_t w; };

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n = 0, m = 0;
    if (!(std::cin >> n >> m)) return 1;
    std::vector<Edge> edges(m);
    for (int i = 0; i < m; ++i) std::cin >> edges[i].u >> edges[i].v >> edges[i].w;
    std::sort(edges.begin(), edges.end(), [](const Edge &a, const Edge &b) { return a.w < b.w; });
    std::vector<int> par(n), sz(n, 1);
    std::iota(par.begin(), par.end(), 0);
    auto find = [&](int x) {
        while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
        return x;
    };
    int64_t tot = 0;
    int comps = n;
    for (const auto &e : edges) {
        int ru = find(e.u), rv = find(e.v);
        if (ru != rv) {
            if (sz[ru] < sz[rv]) std::swap(ru, rv);
            par[rv] = ru;
            sz[ru] += sz[rv];
            tot += e.w;
            --comps;
        }
    }
    std::cout << tot << ' ' << comps << '\n';
    return 0;
}
""".strip()

_MST_RUST = r"""
use std::io::{self, Read};

fn find(par: &mut [usize], mut x: usize) -> usize {
    while par[x] != x {
        par[x] = par[par[x]];
        x = par[x];
    }
    x
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let m: usize = it.next().unwrap().parse().unwrap();
    let mut edges: Vec<(i64, usize, usize)> = Vec::with_capacity(m);
    for _ in 0..m {
        let u: usize = it.next().unwrap().parse().unwrap();
        let v: usize = it.next().unwrap().parse().unwrap();
        let w: i64 = it.next().unwrap().parse().unwrap();
        edges.push((w, u, v));
    }
    edges.sort_unstable_by_key(|e| e.0);
    let mut par: Vec<usize> = (0..n).collect();
    let mut sz = vec![1usize; n];
    let mut tot: i64 = 0;
    let mut comps = n;
    for (w, u, v) in edges {
        let mut ru = find(&mut par, u);
        let mut rv = find(&mut par, v);
        if ru != rv {
            if sz[ru] < sz[rv] {
                std::mem::swap(&mut ru, &mut rv);
            }
            par[rv] = ru;
            sz[ru] += sz[rv];
            tot += w;
            comps -= 1;
        }
    }
    println!("{} {}", tot, comps);
}
""".strip()

_MST_GO = r"""
package main

import (
	"bufio"
	"fmt"
	"os"
	"slices"
)

type edge struct {
	u, v int
	w    int64
}

func find(par []int, x int) int {
	for par[x] != x {
		par[x] = par[par[x]]
		x = par[x]
	}
	return x
}

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var n, m int
	if _, err := fmt.Fscan(in, &n, &m); err != nil {
		os.Exit(1)
	}
	edges := make([]edge, m)
	for i := 0; i < m; i++ {
		fmt.Fscan(in, &edges[i].u, &edges[i].v, &edges[i].w)
	}
	slices.SortFunc(edges, func(a, b edge) int {
		if a.w < b.w {
			return -1
		}
		if a.w > b.w {
			return 1
		}
		return 0
	})
	par := make([]int, n)
	sz := make([]int, n)
	for i := 0; i < n; i++ {
		par[i] = i
		sz[i] = 1
	}
	var tot int64
	comps := n
	for _, e := range edges {
		ru, rv := find(par, e.u), find(par, e.v)
		if ru != rv {
			if sz[ru] < sz[rv] {
				ru, rv = rv, ru
			}
			par[rv] = ru
			sz[ru] += sz[rv]
			tot += e.w
			comps--
		}
	}
	fmt.Printf("%d %d\n", tot, comps)
}
""".strip()

NATIVE_5LANG_UPGRADES: dict[str, dict[str, str]] = {
    "edit_distance_dp": {"c": _EDIT_DIST_C, "cpp": _EDIT_DIST_CPP, "rust": _EDIT_DIST_RUST, "go": _EDIT_DIST_GO},
    "huffman_optimal_bits": {"c": _HUFFMAN_C, "cpp": _HUFFMAN_CPP, "rust": _HUFFMAN_RUST, "go": _HUFFMAN_GO},
    "matrix_chain_dp": {"c": _MCM_C, "cpp": _MCM_CPP, "rust": _MCM_RUST, "go": _MCM_GO},
    "knapsack_bounded": {"c": _KNAPSACK_C, "cpp": _KNAPSACK_CPP, "rust": _KNAPSACK_RUST, "go": _KNAPSACK_GO},
    "lis_strict_nlogn": {"c": _LIS_C, "cpp": _LIS_CPP, "rust": _LIS_RUST, "go": _LIS_GO},
    "mst_kruskal": {"c": _MST_C, "cpp": _MST_CPP, "rust": _MST_RUST, "go": _MST_GO},
}


def register_native_5lang_references() -> None:
    """Attach verified native C/C++/Rust/Go references onto already-registered ALGO_CATALOG entries."""
    for pid, lang_map in NATIVE_5LANG_UPGRADES.items():
        prob = ALGO_CATALOG.get(pid)
        if prob is not None:
            prob.references.update(lang_map)


register_native_5lang_references()

__all__ = ["NATIVE_5LANG_UPGRADES", "register_native_5lang_references"]

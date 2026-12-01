"""Additional Strictly Held-Out Multi-Language Library Interface Tasks (Batch 2: C, C++, Rust, Go, Python).

Three unseen systems/CS library modules for held-out evaluation:
1. ``topo_dag_scheduler``: Lexicographically Smallest DAG Task Scheduler (min-heap Kahn topological sort),
2. ``consistent_hash_ring``: Consistent Hashing Ring with Virtual Nodes (exact 64-bit word FNV-1a),
3. ``rle_frame_codec``: Lossless Binary Run-Length / Literal Frame Codec (arbitrary bytes + corruption checks).
"""

from __future__ import annotations

from .interface_tasks import INTERFACE_CATALOG, InterfaceTaskSpec, LangInterfaceBundle

# ===========================================================================
# Held-Out Module 7: topo_dag_scheduler — Lexicographically Smallest DAG Scheduler
# ===========================================================================

_TOPO_H = r"""
#ifndef TOPOSCHED_H
#define TOPOSCHED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t from;
    uint32_t to;
} DepEdge;

/* Write lexicographically smallest topological order of tasks 0..n-1 into out[0..n-1].
 * Each edge (from -> to) means `from` must run before `to` (duplicate edges allowed).
 * Return true on success, or false on cycle, self-loop, out-of-range ID, or invalid args. */
bool schedule(size_t n, const DepEdge *edges, size_t m, uint32_t *out);

#endif
""".strip() + "\n"

_TOPO_C_REF = r"""
#include "toposched.h"

#include <stdlib.h>

/**
 * Computes: pushes one task ID onto a binary min-heap.
 * Takes: heap array, pointer to current size, and task id.
 * Assumes: heap has capacity for at least *len + 1 elements.
 * Returns: void.
 */
static void heap_push(uint32_t *heap, size_t *len, uint32_t val) {
    size_t i = (*len)++;
    while (i > 0) {
        size_t parent = (i - 1) / 2;
        if (heap[parent] <= val) break;
        heap[i] = heap[parent];
        i = parent;
    }
    heap[i] = val;
}

/**
 * Computes: pops and returns the smallest task ID from a non-empty binary min-heap.
 * Takes: heap array and pointer to current size.
 * Assumes: *len > 0.
 * Returns: minimum uint32_t element.
 */
static uint32_t heap_pop(uint32_t *heap, size_t *len) {
    uint32_t top = heap[0];
    uint32_t last = heap[--(*len)];
    size_t i = 0;
    while (1) {
        size_t left = 2 * i + 1;
        if (left >= *len) break;
        size_t best = left;
        if (left + 1 < *len && heap[left + 1] < heap[left]) {
            best = left + 1;
        }
        if (last <= heap[best]) break;
        heap[i] = heap[best];
        i = best;
    }
    if (*len > 0) heap[i] = last;
    return top;
}

/**
 * Computes: validates edges and builds CSR adjacency plus in-degree counts.
 * Takes: vertex count n, edge array edges, edge count m, and output arrays.
 * Assumes: indeg, head, and cursor are zero-initialized arrays of size n, n+1, n.
 * Returns: true on valid edges, false on out-of-range ID.
 */
static bool build_csr(size_t n, const DepEdge *edges, size_t m, uint32_t *indeg, size_t *head, size_t *cursor,
                      uint32_t *adj) {
    for (size_t i = 0; i < m; i++) {
        if ((size_t)edges[i].from >= n || (size_t)edges[i].to >= n) return false;
        head[edges[i].from + 1]++;
        indeg[edges[i].to]++;
    }
    for (size_t i = 0; i < n; i++) {
        head[i + 1] += head[i];
        cursor[i] = head[i];
    }
    for (size_t i = 0; i < m; i++) {
        uint32_t u = edges[i].from;
        adj[cursor[u]++] = edges[i].to;
    }
    return true;
}

/**
 * Computes: lexicographically smallest topological schedule via min-heap Kahn's algorithm.
 * Takes: task count n, edge list edges of length m, and output buffer out[0..n-1].
 * Assumes: out holds n entries when n > 0; edges is non-null when m > 0.
 * Returns: true if acyclic and valid, false otherwise.
 */
bool schedule(size_t n, const DepEdge *edges, size_t m, uint32_t *out) {
    if (n == 0) return m == 0;
    if (n > (size_t)UINT32_MAX || !out || (m > 0 && !edges)) return false;

    uint32_t *indeg = (uint32_t *)calloc(n, sizeof(uint32_t));
    size_t *head = (size_t *)calloc(n + 1, sizeof(size_t));
    size_t *cursor = (size_t *)calloc(n, sizeof(size_t));
    uint32_t *heap = (uint32_t *)malloc(n * sizeof(uint32_t));
    uint32_t *adj = m > 0 ? (uint32_t *)malloc(m * sizeof(uint32_t)) : NULL;
    if (!indeg || !head || !cursor || !heap || (m > 0 && !adj)) {
        free(indeg);
        free(head);
        free(cursor);
        free(heap);
        free(adj);
        return false;
    }

    bool ok = build_csr(n, edges, m, indeg, head, cursor, adj);
    size_t hlen = 0;
    size_t produced = 0;
    if (ok) {
        for (size_t u = 0; u < n; u++) {
            if (indeg[u] == 0) heap_push(heap, &hlen, (uint32_t)u);
        }
        while (hlen > 0) {
            uint32_t u = heap_pop(heap, &hlen);
            out[produced++] = u;
            for (size_t e = head[u]; e < head[u + 1]; e++) {
                uint32_t v = adj[e];
                if (--indeg[v] == 0) heap_push(heap, &hlen, v);
            }
        }
        ok = (produced == n);
    }

    free(indeg);
    free(head);
    free(cursor);
    free(heap);
    free(adj);
    return ok;
}
""".strip() + "\n"

_TOPO_C_HARNESS = r"""
#include "toposched.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    assert(schedule(0, NULL, 0, NULL));
    DepEdge bad_e = {0, 0};
    assert(!schedule(0, &bad_e, 1, NULL));

    uint32_t out1[1] = {99};
    assert(schedule(1, NULL, 0, out1) && out1[0] == 0);
    assert(!schedule(1, &bad_e, 1, out1));

    /* Disconnected nodes + min-heap priority jump (3 unlocks 1 before 4) */
    uint32_t out5[5];
    DepEdge e_disc[1] = {{3, 1}};
    assert(schedule(5, e_disc, 1, out5));
    const uint32_t exp5[5] = {0, 2, 3, 1, 4};
    for (size_t i = 0; i < 5; i++) assert(out5[i] == exp5[i]);

    /* Duplicate edges + reverse chain */
    uint32_t out3[3];
    DepEdge e_dup[5] = {{2, 0}, {2, 0}, {2, 0}, {0, 1}, {0, 1}};
    assert(schedule(3, e_dup, 5, out3));
    assert(out3[0] == 2 && out3[1] == 0 && out3[2] == 1);

    /* Cycles & out-of-range IDs */
    DepEdge e_cyc2[2] = {{0, 1}, {1, 0}};
    assert(!schedule(2, e_cyc2, 2, out3));
    DepEdge e_cyc_disc[4] = {{0, 1}, {2, 3}, {3, 4}, {4, 2}};
    assert(!schedule(5, e_cyc_disc, 4, out5));
    DepEdge e_self[2] = {{0, 1}, {2, 2}};
    assert(!schedule(3, e_self, 2, out3));
    DepEdge e_oob[1] = {{0, 3}};
    assert(!schedule(3, e_oob, 1, out3));

    /* 15,000-node DAG stress with 5,000 initially ready nodes & duplicate edges */
    const size_t M = 5000;
    const size_t N = 3 * M;
    DepEdge *big_e = (DepEdge *)malloc(32000 * sizeof(DepEdge));
    uint32_t *big_out = (uint32_t *)malloc(N * sizeof(uint32_t));
    assert(big_e && big_out);
    size_t ec = 0;
    for (size_t k = 0; k < M; k++) {
        uint32_t a = (uint32_t)k;
        uint32_t b = (uint32_t)(M + k);
        uint32_t c = (uint32_t)(2 * M + k);
        big_e[ec++] = (DepEdge){c, b};
        if (k % 5 == 0) big_e[ec++] = (DepEdge){c, b};
        big_e[ec++] = (DepEdge){b, a};
        big_e[ec++] = (DepEdge){c, a};
        if (k + 1 < M) {
            big_e[ec++] = (DepEdge){a, b + 1};
            big_e[ec++] = (DepEdge){c, b + 1};
        }
        if (k + 2 < M) big_e[ec++] = (DepEdge){a, a + 2};
    }
    assert(schedule(N, big_e, ec, big_out));
    for (size_t k = 0; k < M; k++) {
        assert(big_out[3 * k] == (uint32_t)(2 * M + k));
        assert(big_out[3 * k + 1] == (uint32_t)(M + k));
        assert(big_out[3 * k + 2] == (uint32_t)k);
    }
    /* Closing back-edge turns the 15k DAG into a cycle */
    big_e[ec++] = (DepEdge){(uint32_t)(M - 1), (uint32_t)(2 * M)};
    assert(!schedule(N, big_e, ec, big_out));

    free(big_e);
    free(big_out);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_TOPO_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

struct DepEdge {
    std::uint32_t from;
    std::uint32_t to;
};

/* Return lexicographically smallest topological order of tasks 0..n-1.
 * Each edge (from -> to) means `from` must run before `to` (duplicate edges allowed).
 * Return std::nullopt on cycle, self-loop, or out-of-range task ID. */
std::optional<std::vector<std::uint32_t>> schedule(std::size_t n, const std::vector<DepEdge> &edges);
""".strip() + "\n"

_TOPO_CPP_REF = r"""
#include "toposched.hpp"

#include <functional>
#include <limits>
#include <queue>

/**
 * Computes: builds adjacency lists and in-degree counts while validating vertex bounds.
 * Takes: task count n, edge vector, output adjacency list, and output in-degree vector.
 * Assumes: adj and indeg are sized to n and zero-initialized.
 * Returns: true if all edge endpoints are in [0, n), false otherwise.
 */
static bool build_graph(std::size_t n, const std::vector<DepEdge> &edges,
                        std::vector<std::vector<std::uint32_t>> &adj, std::vector<std::uint32_t> &indeg) {
    for (const DepEdge &e : edges) {
        if (e.from >= n || e.to >= n) return false;
        adj[e.from].push_back(e.to);
        ++indeg[e.to];
    }
    return true;
}

/**
 * Computes: lexicographically smallest topological order via min-heap Kahn's algorithm.
 * Takes: task count n and directed prerequisite edges.
 * Assumes: vertex IDs should lie in 0..n-1.
 * Returns: ordered task IDs, or std::nullopt on cycle, self-loop, or invalid vertex ID.
 */
std::optional<std::vector<std::uint32_t>> schedule(std::size_t n, const std::vector<DepEdge> &edges) {
    if (n == 0) {
        if (edges.empty()) return std::vector<std::uint32_t>{};
        return std::nullopt;
    }
    if (n > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) return std::nullopt;

    std::vector<std::vector<std::uint32_t>> adj(n);
    std::vector<std::uint32_t> indeg(n, 0);
    if (!build_graph(n, edges, adj, indeg)) return std::nullopt;

    std::priority_queue<std::uint32_t, std::vector<std::uint32_t>, std::greater<std::uint32_t>> pq;
    for (std::size_t u = 0; u < n; ++u) {
        if (indeg[u] == 0) pq.push(static_cast<std::uint32_t>(u));
    }

    std::vector<std::uint32_t> order;
    order.reserve(n);
    while (!pq.empty()) {
        std::uint32_t u = pq.top();
        pq.pop();
        order.push_back(u);
        for (std::uint32_t v : adj[u]) {
            if (--indeg[v] == 0) pq.push(v);
        }
    }
    if (order.size() != n) return std::nullopt;
    return order;
}
""".strip() + "\n"

_TOPO_CPP_HARNESS = r"""
#include "toposched.hpp"
#include <cassert>
#include <iostream>

int main() {
    auto r0 = schedule(0, {});
    assert(r0.has_value() && r0->empty());
    assert(!schedule(0, {{0, 0}}).has_value());

    auto r1 = schedule(1, {});
    assert(r1.has_value() && *r1 == std::vector<std::uint32_t>({0}));
    assert(!schedule(1, {{0, 0}}).has_value());

    auto r_disc = schedule(5, {{3, 1}});
    assert(r_disc.has_value() && *r_disc == std::vector<std::uint32_t>({0, 2, 3, 1, 4}));

    auto r_dup = schedule(3, {{2, 0}, {2, 0}, {2, 0}, {0, 1}, {0, 1}});
    assert(r_dup.has_value() && *r_dup == std::vector<std::uint32_t>({2, 0, 1}));

    assert(!schedule(2, {{0, 1}, {1, 0}}).has_value());
    assert(!schedule(5, {{0, 1}, {2, 3}, {3, 4}, {4, 2}}).has_value());
    assert(!schedule(3, {{0, 1}, {2, 2}}).has_value());
    assert(!schedule(3, {{0, 3}}).has_value());

    const std::size_t M = 5000;
    const std::size_t N = 3 * M;
    std::vector<DepEdge> edges;
    edges.reserve(32000);
    for (std::size_t k = 0; k < M; ++k) {
        auto a = static_cast<std::uint32_t>(k);
        auto b = static_cast<std::uint32_t>(M + k);
        auto c = static_cast<std::uint32_t>(2 * M + k);
        edges.push_back({c, b});
        if (k % 5 == 0) edges.push_back({c, b});
        edges.push_back({b, a});
        edges.push_back({c, a});
        if (k + 1 < M) {
            edges.push_back({a, b + 1});
            edges.push_back({c, b + 1});
        }
        if (k + 2 < M) edges.push_back({a, a + 2});
    }
    auto big = schedule(N, edges);
    assert(big.has_value() && big->size() == N);
    for (std::size_t k = 0; k < M; ++k) {
        assert((*big)[3 * k] == static_cast<std::uint32_t>(2 * M + k));
        assert((*big)[3 * k + 1] == static_cast<std::uint32_t>(M + k));
        assert((*big)[3 * k + 2] == static_cast<std::uint32_t>(k));
    }
    edges.push_back({static_cast<std::uint32_t>(M - 1), static_cast<std::uint32_t>(2 * M)});
    assert(!schedule(N, edges).has_value());
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_TOPO_RS_IFACE = r"""
/// Return lexicographically smallest topological order of tasks 0..n-1.
/// Each edge (from, to) means `from` must run before `to` (duplicate edges allowed).
/// Return None on cycle, self-loop, or out-of-range task ID.
pub fn schedule(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>>;
""".strip() + "\n"

_TOPO_RS_REF = r"""
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Computes: lexicographically smallest topological order via min-heap Kahn's algorithm.
/// Takes: task count n and directed prerequisite edge slice (from, to).
/// Assumes: task IDs should lie in 0..n.
/// Returns: Some(order) for a valid DAG, or None on cycle, self-loop, or invalid ID.
pub fn schedule(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>> {
    if n == 0 {
        return if edges.is_empty() { Some(Vec::new()) } else { None };
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg: Vec<usize> = vec![0; n];
    for &(u, v) in edges {
        if u >= n || v >= n {
            return None;
        }
        adj[u].push(v);
        indeg[v] += 1;
    }

    let mut heap: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    for (u, &deg) in indeg.iter().enumerate() {
        if deg == 0 {
            heap.push(Reverse(u));
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(u)) = heap.pop() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                heap.push(Reverse(v));
            }
        }
    }
    if order.len() != n {
        return None;
    }
    Some(order)
}
""".strip() + "\n"

_TOPO_RS_HARNESS = r"""
mod candidate;
use candidate::schedule;

fn main() {
    assert_eq!(schedule(0, &[]), Some(vec![]));
    assert_eq!(schedule(0, &[(0, 0)]), None);
    assert_eq!(schedule(1, &[]), Some(vec![0]));
    assert_eq!(schedule(1, &[(0, 0)]), None);

    assert_eq!(schedule(5, &[(3, 1)]), Some(vec![0, 2, 3, 1, 4]));
    assert_eq!(schedule(3, &[(2, 0), (2, 0), (2, 0), (0, 1), (0, 1)]), Some(vec![2, 0, 1]));
    assert_eq!(schedule(2, &[(0, 1), (1, 0)]), None);
    assert_eq!(schedule(5, &[(0, 1), (2, 3), (3, 4), (4, 2)]), None);
    assert_eq!(schedule(3, &[(0, 1), (2, 2)]), None);
    assert_eq!(schedule(3, &[(0, 3)]), None);

    let m = 5000usize;
    let n = 3 * m;
    let mut edges = Vec::with_capacity(32000);
    for k in 0..m {
        let (a, b, c) = (k, m + k, 2 * m + k);
        edges.push((c, b));
        if k % 5 == 0 {
            edges.push((c, b));
        }
        edges.push((b, a));
        edges.push((c, a));
        if k + 1 < m {
            edges.push((a, b + 1));
            edges.push((c, b + 1));
        }
        if k + 2 < m {
            edges.push((a, a + 2));
        }
    }
    let big = schedule(n, &edges).expect("15k DAG must succeed");
    assert_eq!(big.len(), n);
    for k in 0..m {
        assert_eq!(big[3 * k], 2 * m + k);
        assert_eq!(big[3 * k + 1], m + k);
        assert_eq!(big[3 * k + 2], k);
    }
    edges.push((m - 1, 2 * m));
    assert_eq!(schedule(n, &edges), None);
    println!("OK");
}
""".strip() + "\n"

_TOPO_GO_IFACE = r"""
package main

// Edge represents a directed prerequisite From -> To (do NOT define func main).
type Edge struct {
	From int
	To   int
}

// Schedule returns the lexicographically smallest topological order of 0..n-1,
// or (nil, false) on cycle, self-loop, or out-of-range task ID.
func Schedule(n int, edges []Edge) ([]int, bool)
""".strip() + "\n"

_TOPO_GO_REF = r"""
package main

type Edge struct {
	From int
	To   int
}

type intMinHeap []int

// push computes a binary min-heap insertion maintaining the heap property.
// Takes: receiver pointer and integer value v. Assumes: valid heap slice. Returns: none.
func (h *intMinHeap) push(v int) {
	*h = append(*h, v)
	i := len(*h) - 1
	for i > 0 {
		parent := (i - 1) / 2
		if (*h)[parent] <= v {
			break
		}
		(*h)[i] = (*h)[parent]
		i = parent
	}
	(*h)[i] = v
}

// pop computes removal of the smallest element from a non-empty binary min-heap.
// Takes: receiver pointer. Assumes: len(*h) > 0. Returns: smallest int.
func (h *intMinHeap) pop() int {
	s := *h
	top := s[0]
	last := s[len(s)-1]
	s = s[:len(s)-1]
	i := 0
	for {
		left := 2*i + 1
		if left >= len(s) {
			break
		}
		best := left
		if left+1 < len(s) && s[left+1] < s[left] {
			best = left + 1
		}
		if last <= s[best] {
			break
		}
		s[i] = s[best]
		i = best
	}
	if len(s) > 0 {
		s[i] = last
	}
	*h = s
	return top
}

// Schedule computes the lexicographically smallest topological order via min-heap Kahn's algorithm.
// Takes: task count n and directed edges. Assumes: n >= 0 and vertices in 0..n-1.
// Returns: ordered task slice and true, or (nil, false) on cycle, self-loop, or invalid ID.
func Schedule(n int, edges []Edge) ([]int, bool) {
	if n < 0 {
		return nil, false
	}
	if n == 0 {
		if len(edges) == 0 {
			return []int{}, true
		}
		return nil, false
	}

	adj := make([][]int, n)
	indeg := make([]int, n)
	for _, e := range edges {
		if e.From < 0 || e.From >= n || e.To < 0 || e.To >= n {
			return nil, false
		}
		adj[e.From] = append(adj[e.From], e.To)
		indeg[e.To]++
	}

	var heap intMinHeap
	for u := 0; u < n; u++ {
		if indeg[u] == 0 {
			heap.push(u)
		}
	}

	order := make([]int, 0, n)
	for len(heap) > 0 {
		u := heap.pop()
		order = append(order, u)
		for _, v := range adj[u] {
			indeg[v]--
			if indeg[v] == 0 {
				heap.push(v)
			}
		}
	}
	if len(order) != n {
		return nil, false
	}
	return order, true
}
""".strip() + "\n"

_TOPO_GO_HARNESS = r"""
package main

import "os"

func must(cond bool, msg string) {
	if !cond {
		_, _ = os.Stderr.WriteString("FAIL: " + msg + "\n")
		os.Exit(1)
	}
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func main() {
	ord, ok := Schedule(0, nil)
	must(ok && len(ord) == 0, "empty")
	_, ok = Schedule(0, []Edge{{0, 0}})
	must(!ok, "empty-with-edge")
	ord, ok = Schedule(1, nil)
	must(ok && equalInts(ord, []int{0}), "single")
	_, ok = Schedule(1, []Edge{{0, 0}})
	must(!ok, "self-loop")

	ord, ok = Schedule(5, []Edge{{3, 1}})
	must(ok && equalInts(ord, []int{0, 2, 3, 1, 4}), "disc")
	ord, ok = Schedule(3, []Edge{{2, 0}, {2, 0}, {2, 0}, {0, 1}, {0, 1}})
	must(ok && equalInts(ord, []int{2, 0, 1}), "dup")

	_, ok = Schedule(2, []Edge{{0, 1}, {1, 0}})
	must(!ok, "cyc2")
	_, ok = Schedule(5, []Edge{{0, 1}, {2, 3}, {3, 4}, {4, 2}})
	must(!ok, "cyc-disc")
	_, ok = Schedule(3, []Edge{{0, 1}, {2, 2}})
	must(!ok, "self2")
	_, ok = Schedule(3, []Edge{{0, 3}})
	must(!ok, "oob")
	_, ok = Schedule(3, []Edge{{-1, 0}})
	must(!ok, "neg")

	const M = 5000
	const N = 3 * M
	edges := make([]Edge, 0, 32000)
	for k := 0; k < M; k++ {
		a, b, c := k, M+k, 2*M+k
		edges = append(edges, Edge{c, b})
		if k%5 == 0 {
			edges = append(edges, Edge{c, b})
		}
		edges = append(edges, Edge{b, a}, Edge{c, a})
		if k+1 < M {
			edges = append(edges, Edge{a, b + 1}, Edge{c, b + 1})
		}
		if k+2 < M {
			edges = append(edges, Edge{a, a + 2})
		}
	}
	big, ok := Schedule(N, edges)
	must(ok && len(big) == N, "15k")
	for k := 0; k < M; k++ {
		must(big[3*k] == 2*M+k && big[3*k+1] == M+k && big[3*k+2] == k, "15k-order")
	}
	edges = append(edges, Edge{M - 1, 2 * M})
	_, ok = Schedule(N, edges)
	must(!ok, "15k-cycle")
	_, _ = os.Stdout.WriteString("OK\n")
}
""".strip() + "\n"

_TOPO_PY_IFACE = r"""
# Return lexicographically smallest topological order of tasks 0..n-1.
# Each edge (u, v) means u must run before v (duplicate edges allowed).
# Return None on cycle, self-loop, or out-of-range task ID.
def schedule(n: int, edges: list[tuple[int, int]]) -> list[int] | None: ...
""".strip() + "\n"

_TOPO_PY_REF = r'''
import heapq


def schedule(n: int, edges: list[tuple[int, int]]) -> list[int] | None:
    """Computes: lexicographically smallest topological order via min-heap Kahn's algorithm.
    Takes: task count n and directed prerequisite pairs (u, v).
    Assumes: n >= 0 and vertex IDs in 0..n-1.
    Returns: list of task IDs in schedule order, or None on cycle, self-loop, or invalid ID.
    """
    if n < 0:
        return None
    if n == 0:
        return [] if not edges else None

    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        if u < 0 or u >= n or v < 0 or v >= n:
            return None
        adj[u].append(v)
        indeg[v] += 1

    heap = [u for u in range(n) if indeg[u] == 0]
    heapq.heapify(heap)

    order: list[int] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)

    return order if len(order) == n else None
'''.strip() + "\n"

_TOPO_PY_HARNESS = r"""
import candidate

assert candidate.schedule(0, []) == []
assert candidate.schedule(0, [(0, 0)]) is None
assert candidate.schedule(1, []) == [0]
assert candidate.schedule(1, [(0, 0)]) is None

assert candidate.schedule(5, [(3, 1)]) == [0, 2, 3, 1, 4]
assert candidate.schedule(3, [(2, 0), (2, 0), (2, 0), (0, 1), (0, 1)]) == [2, 0, 1]
assert candidate.schedule(2, [(0, 1), (1, 0)]) is None
assert candidate.schedule(5, [(0, 1), (2, 3), (3, 4), (4, 2)]) is None
assert candidate.schedule(3, [(0, 1), (2, 2)]) is None
assert candidate.schedule(3, [(0, 3)]) is None
assert candidate.schedule(3, [(-1, 0)]) is None

M = 5000
N = 3 * M
edges = []
for k in range(M):
    a, b, c = k, M + k, 2 * M + k
    edges.append((c, b))
    if k % 5 == 0:
        edges.append((c, b))
    edges.append((b, a))
    edges.append((c, a))
    if k + 1 < M:
        edges.append((a, b + 1))
        edges.append((c, b + 1))
    if k + 2 < M:
        edges.append((a, a + 2))

big = candidate.schedule(N, edges)
assert big is not None and len(big) == N
for k in range(M):
    assert big[3 * k] == 2 * M + k and big[3 * k + 1] == M + k and big[3 * k + 2] == k

edges.append((M - 1, 2 * M))
assert candidate.schedule(N, edges) is None
print("OK")
""".strip() + "\n"


# ===========================================================================
# Held-Out Module 8: consistent_hash_ring — Consistent Hashing Ring with Virtual Nodes
# ===========================================================================

_CHR_H = r"""
#ifndef HASHRING_H
#define HASHRING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct HashRing HashRing;

/* 64-bit word FNV-1a: h=14695981039346656037ULL; h=(h^a)*1099511628211ULL; h=(h^b)*1099511628211ULL.
 * Vnodes hash (node_id, vn) for vn in 0..vnodes_per_node-1 sorted by (token, node_id).
 * route hashes (key, 0x9E3779B9ULL) and selects clockwise successor (first token >= key_tok, else wrap to 0). */
HashRing *ring_create(size_t vnodes_per_node); /* NULL if vnodes_per_node == 0 */
void ring_destroy(HashRing *r);
bool ring_add_node(HashRing *r, uint64_t node_id);    /* false if already present or null */
bool ring_remove_node(HashRing *r, uint64_t node_id); /* false if absent or null */
bool ring_route(const HashRing *r, uint64_t key, uint64_t *out_node); /* false if empty or null */

#endif
""".strip() + "\n"

_CHR_C_REF = r"""
#include "hashring.h"

#include <stdlib.h>

typedef struct {
    uint64_t token;
    uint64_t node_id;
} RingEntry;

struct HashRing {
    size_t vnodes;
    RingEntry *entries;
    size_t len;
    size_t cap;
    uint64_t *nodes;
    size_t node_len;
    size_t node_cap;
};

/**
 * Computes: exact 64-bit word FNV-1a hash of two 64-bit unsigned words.
 * Takes: unsigned 64-bit words a and b.
 * Assumes: standard wrapping unsigned 64-bit arithmetic.
 * Returns: 64-bit ring token.
 */
static uint64_t fnv1a_pair(uint64_t a, uint64_t b) {
    uint64_t h = 14695981039346656037ULL;
    h = (h ^ a) * 1099511628211ULL;
    h = (h ^ b) * 1099511628211ULL;
    return h;
}

/**
 * Computes: comparator ordering RingEntry values by (token, node_id) ascending.
 * Takes: opaque pointers pa and pb to RingEntry.
 * Assumes: pa and pb are valid non-null RingEntry pointers.
 * Returns: -1, 0, or 1.
 */
static int cmp_entry(const void *pa, const void *pb) {
    const RingEntry *a = (const RingEntry *)pa;
    const RingEntry *b = (const RingEntry *)pb;
    if (a->token != b->token) return a->token < b->token ? -1 : 1;
    if (a->node_id != b->node_id) return a->node_id < b->node_id ? -1 : 1;
    return 0;
}

/**
 * Computes: locates node_id in the ring's active node list.
 * Takes: const ring r and target node_id.
 * Assumes: r is non-null.
 * Returns: index in r->nodes if present, else r->node_len.
 */
static size_t find_node(const HashRing *r, uint64_t node_id) {
    for (size_t i = 0; i < r->node_len; i++) {
        if (r->nodes[i] == node_id) return i;
    }
    return r->node_len;
}

/**
 * Computes: allocates an empty consistent hash ring with vnodes_per_node virtual nodes per node.
 * Takes: positive vnodes_per_node.
 * Assumes: vnodes_per_node > 0, else returns NULL.
 * Returns: allocated HashRing pointer or NULL.
 */
HashRing *ring_create(size_t vnodes_per_node) {
    if (vnodes_per_node == 0) return NULL;
    HashRing *r = (HashRing *)calloc(1, sizeof(HashRing));
    if (!r) return NULL;
    r->vnodes = vnodes_per_node;
    return r;
}

/**
 * Computes: frees all storage associated with a HashRing.
 * Takes: ring pointer r.
 * Assumes: r was created by ring_create or is NULL.
 * Returns: void.
 */
void ring_destroy(HashRing *r) {
    if (!r) return;
    free(r->entries);
    free(r->nodes);
    free(r);
}

/**
 * Computes: inserts a node and its vnodes into the sorted ring.
 * Takes: ring pointer r and uint64_t node_id.
 * Assumes: r is initialized.
 * Returns: true if inserted, false if null, duplicate, or allocation failure.
 */
bool ring_add_node(HashRing *r, uint64_t node_id) {
    if (!r || find_node(r, node_id) < r->node_len) return false;

    if (r->node_len == r->node_cap) {
        size_t ncap = r->node_cap ? r->node_cap * 2 : 8;
        uint64_t *nn = (uint64_t *)realloc(r->nodes, ncap * sizeof(uint64_t));
        if (!nn) return false;
        r->nodes = nn;
        r->node_cap = ncap;
    }
    size_t need = r->len + r->vnodes;
    if (need > r->cap) {
        size_t ncap = r->cap ? r->cap * 2 : r->vnodes * 8;
        while (ncap < need) ncap *= 2;
        RingEntry *ne = (RingEntry *)realloc(r->entries, ncap * sizeof(RingEntry));
        if (!ne) return false;
        r->entries = ne;
        r->cap = ncap;
    }

    r->nodes[r->node_len++] = node_id;
    for (size_t vn = 0; vn < r->vnodes; vn++) {
        r->entries[r->len++] = (RingEntry){fnv1a_pair(node_id, (uint64_t)vn), node_id};
    }
    qsort(r->entries, r->len, sizeof(RingEntry), cmp_entry);
    return true;
}

/**
 * Computes: removes a node and all of its virtual nodes while keeping the ring sorted.
 * Takes: ring pointer r and uint64_t node_id.
 * Assumes: r is initialized.
 * Returns: true if removed, false if null or node_id absent.
 */
bool ring_remove_node(HashRing *r, uint64_t node_id) {
    if (!r) return false;
    size_t idx = find_node(r, node_id);
    if (idx == r->node_len) return false;
    r->nodes[idx] = r->nodes[--r->node_len];

    size_t w = 0;
    for (size_t i = 0; i < r->len; i++) {
        if (r->entries[i].node_id != node_id) {
            r->entries[w++] = r->entries[i];
        }
    }
    r->len = w;
    return true;
}

/**
 * Computes: routes a 64-bit key to its clockwise successor node on the ring.
 * Takes: const ring r, uint64_t key, and output pointer out_node.
 * Assumes: r and out_node are non-null when routing succeeds.
 * Returns: true with *out_node set, or false if ring is empty or pointers null.
 */
bool ring_route(const HashRing *r, uint64_t key, uint64_t *out_node) {
    if (!r || !out_node || r->len == 0) return false;
    uint64_t tok = fnv1a_pair(key, 0x9E3779B9ULL);
    size_t lo = 0;
    size_t hi = r->len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (r->entries[mid].token < tok) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == r->len) lo = 0;
    *out_node = r->entries[lo].node_id;
    return true;
}
""".strip() + "\n"

_CHR_C_HARNESS = r"""
#include "hashring.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t ref_hash(uint64_t a, uint64_t b) {
    uint64_t h = 14695981039346656037ULL;
    h = (h ^ a) * 1099511628211ULL;
    h = (h ^ b) * 1099511628211ULL;
    return h;
}

static uint64_t oracle_route(const uint64_t *nodes, size_t nn, size_t vnodes, uint64_t key) {
    uint64_t tok = ref_hash(key, 0x9E3779B9ULL);
    bool have_ge = false;
    uint64_t ge_tok = 0, ge_node = 0;
    uint64_t min_tok = 0, min_node = 0;
    bool have_min = false;
    for (size_t i = 0; i < nn; i++) {
        for (size_t vn = 0; vn < vnodes; vn++) {
            uint64_t t = ref_hash(nodes[i], (uint64_t)vn);
            if (!have_min || t < min_tok || (t == min_tok && nodes[i] < min_node)) {
                have_min = true;
                min_tok = t;
                min_node = nodes[i];
            }
            if (t >= tok && (!have_ge || t < ge_tok || (t == ge_tok && nodes[i] < ge_node))) {
                have_ge = true;
                ge_tok = t;
                ge_node = nodes[i];
            }
        }
    }
    return have_ge ? ge_node : min_node;
}

int main(void) {
    assert(ring_create(0) == NULL);
    HashRing *r = ring_create(16);
    assert(r != NULL);
    uint64_t out = 0;
    assert(!ring_route(r, 42, &out));
    assert(!ring_remove_node(r, 10));

    const uint64_t init_nodes[5] = {0ULL, 100ULL, 200ULL, 300ULL, UINT64_MAX};
    for (size_t i = 0; i < 5; i++) assert(ring_add_node(r, init_nodes[i]));
    assert(!ring_add_node(r, 200ULL));

    /* Exact formula & wrap-around check against independent oracle */
    uint64_t max_tok = 0;
    for (size_t i = 0; i < 5; i++) {
        for (size_t vn = 0; vn < 16; vn++) {
            uint64_t t = ref_hash(init_nodes[i], (uint64_t)vn);
            if (t > max_tok) max_tok = t;
        }
    }
    size_t wraps = 0;
    for (uint64_t i = 0; i < 300; i++) {
        uint64_t k = i * 0x9E3779B97F4A7C15ULL + 17ULL;
        if (ref_hash(k, 0x9E3779B9ULL) > max_tok) wraps++;
        assert(ring_route(r, k, &out));
        assert(out == oracle_route(init_nodes, 5, 16, k));
    }
    assert(wraps > 0);

    /* Order-independence determinism check */
    HashRing *r2 = ring_create(16);
    const uint64_t rev_nodes[5] = {UINT64_MAX, 200ULL, 0ULL, 300ULL, 100ULL};
    for (size_t i = 0; i < 5; i++) assert(ring_add_node(r2, rev_nodes[i]));
    for (uint64_t i = 0; i < 500; i++) {
        uint64_t k = i * 11400714819323198485ULL ^ 0xCAFEBABEULL;
        uint64_t a = 0, b = 0;
        assert(ring_route(r, k, &a) && ring_route(r2, k, &b) && a == b);
    }
    ring_destroy(r2);

    /* 10,000 lookups + node churn monotonicity invariant */
    const size_t Q = 10000;
    uint64_t *before = (uint64_t *)malloc(Q * sizeof(uint64_t));
    assert(before != NULL);
    for (size_t i = 0; i < Q; i++) {
        uint64_t k = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 12345ULL;
        assert(ring_route(r, k, &before[i]));
    }
    assert(ring_remove_node(r, 200ULL));
    assert(!ring_remove_node(r, 200ULL));
    for (size_t i = 0; i < Q; i++) {
        uint64_t k = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 12345ULL;
        assert(ring_route(r, k, &out));
        assert(out != 200ULL);
        if (before[i] != 200ULL) assert(out == before[i]);
    }
    assert(ring_add_node(r, 200ULL));
    for (size_t i = 0; i < Q; i++) {
        uint64_t k = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 12345ULL;
        assert(ring_route(r, k, &out) && out == before[i]);
    }
    assert(ring_add_node(r, 777ULL));
    size_t moved_to_new = 0;
    for (size_t i = 0; i < Q; i++) {
        uint64_t k = (uint64_t)i * 0x9E3779B97F4A7C15ULL + 12345ULL;
        assert(ring_route(r, k, &out));
        assert(out == before[i] || out == 777ULL);
        if (out == 777ULL) moved_to_new++;
    }
    assert(moved_to_new > 0 && moved_to_new < Q);

    /* Remove all nodes -> empty ring returns false */
    for (size_t i = 0; i < 5; i++) assert(ring_remove_node(r, init_nodes[i]));
    assert(ring_remove_node(r, 777ULL));
    assert(!ring_route(r, 12345ULL, &out));

    free(before);
    ring_destroy(r);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_CHR_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

/* 64-bit word FNV-1a: h=14695981039346656037ULL; h=(h^a)*1099511628211ULL; h=(h^b)*1099511628211ULL.
 * Vnodes hash (node_id, vn) for vn in 0..vnodes_per_node-1 sorted by (token, node_id).
 * route(key) hashes (key, 0x9E3779B9ULL) and returns clockwise successor (std::nullopt if empty). */
class HashRing {
public:
    /* Throw std::invalid_argument if vnodes_per_node == 0. */
    explicit HashRing(std::size_t vnodes_per_node);
    ~HashRing();
    HashRing(const HashRing &) = delete;
    HashRing &operator=(const HashRing &) = delete;

    bool add_node(std::uint64_t node_id);    /* false if already present */
    bool remove_node(std::uint64_t node_id); /* false if absent */
    std::optional<std::uint64_t> route(std::uint64_t key) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
""".strip() + "\n"

_CHR_CPP_REF = r"""
#include "hashring.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <vector>

struct RingEntry {
    std::uint64_t token;
    std::uint64_t node_id;
};

struct HashRing::Impl {
    std::size_t vnodes;
    std::unordered_set<std::uint64_t> nodes;
    std::vector<RingEntry> ring;
};

/**
 * Computes: exact 64-bit word FNV-1a hash of two uint64_t words.
 * Takes: unsigned 64-bit words a and b.
 * Assumes: wrapping unsigned 64-bit arithmetic.
 * Returns: 64-bit ring token.
 */
static std::uint64_t fnv1a_pair(std::uint64_t a, std::uint64_t b) {
    std::uint64_t h = 14695981039346656037ULL;
    h = (h ^ a) * 1099511628211ULL;
    h = (h ^ b) * 1099511628211ULL;
    return h;
}

/**
 * Computes: constructs a consistent hash ring with vnodes_per_node virtual nodes per node.
 * Takes: positive vnodes_per_node.
 * Assumes: vnodes_per_node > 0, else throws std::invalid_argument.
 * Returns: initialized HashRing.
 */
HashRing::HashRing(std::size_t vnodes_per_node) : impl_(std::make_unique<Impl>()) {
    if (vnodes_per_node == 0) {
        throw std::invalid_argument("vnodes_per_node must be positive");
    }
    impl_->vnodes = vnodes_per_node;
}

/**
 * Computes: destroys the HashRing and releases its implementation state.
 * Takes: implicit this pointer.
 * Assumes: valid HashRing instance.
 * Returns: void.
 */
HashRing::~HashRing() = default;

/**
 * Computes: inserts a node and its virtual nodes into the sorted ring.
 * Takes: 64-bit node_id.
 * Assumes: valid ring instance.
 * Returns: true if inserted, false if node_id already exists.
 */
bool HashRing::add_node(std::uint64_t node_id) {
    if (!impl_->nodes.insert(node_id).second) return false;
    impl_->ring.reserve(impl_->ring.size() + impl_->vnodes);
    for (std::size_t vn = 0; vn < impl_->vnodes; ++vn) {
        impl_->ring.push_back(RingEntry{fnv1a_pair(node_id, static_cast<std::uint64_t>(vn)), node_id});
    }
    std::sort(impl_->ring.begin(), impl_->ring.end(), [](const RingEntry &a, const RingEntry &b) {
        return a.token != b.token ? a.token < b.token : a.node_id < b.node_id;
    });
    return true;
}

/**
 * Computes: removes a node and all its virtual nodes from the ring while preserving sorted order.
 * Takes: 64-bit node_id.
 * Assumes: valid ring instance.
 * Returns: true if removed, false if node_id was absent.
 */
bool HashRing::remove_node(std::uint64_t node_id) {
    if (impl_->nodes.erase(node_id) == 0) return false;
    auto it = std::remove_if(impl_->ring.begin(), impl_->ring.end(),
                             [node_id](const RingEntry &e) { return e.node_id == node_id; });
    impl_->ring.erase(it, impl_->ring.end());
    return true;
}

/**
 * Computes: routes a 64-bit key to its clockwise successor on the sorted ring.
 * Takes: 64-bit key.
 * Assumes: valid ring instance.
 * Returns: std::optional containing successor node_id, or std::nullopt if ring is empty.
 */
std::optional<std::uint64_t> HashRing::route(std::uint64_t key) const {
    const auto &ring = impl_->ring;
    if (ring.empty()) return std::nullopt;
    std::uint64_t tok = fnv1a_pair(key, 0x9E3779B9ULL);
    auto it = std::lower_bound(ring.begin(), ring.end(), tok,
                               [](const RingEntry &e, std::uint64_t t) { return e.token < t; });
    if (it == ring.end()) it = ring.begin();
    return it->node_id;
}
""".strip() + "\n"

_CHR_CPP_HARNESS = r"""
#include "hashring.hpp"
#include <cassert>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

static std::uint64_t ref_hash(std::uint64_t a, std::uint64_t b) {
    std::uint64_t h = 14695981039346656037ULL;
    h = (h ^ a) * 1099511628211ULL;
    h = (h ^ b) * 1099511628211ULL;
    return h;
}

static std::uint64_t oracle_route(const std::vector<std::uint64_t> &nodes, std::size_t vn_cnt, std::uint64_t key) {
    std::uint64_t tok = ref_hash(key, 0x9E3779B9ULL);
    bool have_ge = false, have_min = false;
    std::uint64_t ge_tok = 0, ge_node = 0, min_tok = 0, min_node = 0;
    for (std::uint64_t nd : nodes) {
        for (std::size_t vn = 0; vn < vn_cnt; ++vn) {
            std::uint64_t t = ref_hash(nd, static_cast<std::uint64_t>(vn));
            if (!have_min || t < min_tok || (t == min_tok && nd < min_node)) {
                have_min = true; min_tok = t; min_node = nd;
            }
            if (t >= tok && (!have_ge || t < ge_tok || (t == ge_tok && nd < ge_node))) {
                have_ge = true; ge_tok = t; ge_node = nd;
            }
        }
    }
    return have_ge ? ge_node : min_node;
}

int main() {
    bool threw = false;
    try { HashRing bad(0); (void)bad; } catch (const std::invalid_argument &) { threw = true; }
    assert(threw);

    HashRing r(16);
    assert(!r.route(42).has_value());
    assert(!r.remove_node(10));

    const std::uint64_t umax = std::numeric_limits<std::uint64_t>::max();
    std::vector<std::uint64_t> nodes = {0ULL, 100ULL, 200ULL, 300ULL, umax};
    for (auto nd : nodes) assert(r.add_node(nd));
    assert(!r.add_node(200ULL));

    std::uint64_t max_tok = 0;
    for (auto nd : nodes) {
        for (std::size_t vn = 0; vn < 16; ++vn) {
            std::uint64_t t = ref_hash(nd, static_cast<std::uint64_t>(vn));
            if (t > max_tok) max_tok = t;
        }
    }
    std::size_t wraps = 0;
    for (std::uint64_t i = 0; i < 300; ++i) {
        std::uint64_t k = i * 0x9E3779B97F4A7C15ULL + 17ULL;
        if (ref_hash(k, 0x9E3779B9ULL) > max_tok) ++wraps;
        assert(r.route(k) == oracle_route(nodes, 16, k));
    }
    assert(wraps > 0);

    HashRing r2(16);
    for (auto nd : std::vector<std::uint64_t>{umax, 200ULL, 0ULL, 300ULL, 100ULL}) assert(r2.add_node(nd));
    for (std::uint64_t i = 0; i < 500; ++i) {
        std::uint64_t k = i * 11400714819323198485ULL ^ 0xCAFEBABEULL;
        assert(r.route(k) == r2.route(k));
    }

    const std::size_t Q = 10000;
    std::vector<std::uint64_t> before(Q);
    for (std::size_t i = 0; i < Q; ++i) {
        before[i] = *r.route(static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 12345ULL);
    }
    assert(r.remove_node(200ULL) && !r.remove_node(200ULL));
    for (std::size_t i = 0; i < Q; ++i) {
        std::uint64_t got = *r.route(static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 12345ULL);
        assert(got != 200ULL);
        if (before[i] != 200ULL) assert(got == before[i]);
    }
    assert(r.add_node(200ULL));
    for (std::size_t i = 0; i < Q; ++i) {
        assert(*r.route(static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 12345ULL) == before[i]);
    }
    assert(r.add_node(777ULL));
    std::size_t moved = 0;
    for (std::size_t i = 0; i < Q; ++i) {
        std::uint64_t got = *r.route(static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 12345ULL);
        assert(got == before[i] || got == 777ULL);
        if (got == 777ULL) ++moved;
    }
    assert(moved > 0 && moved < Q);

    for (auto nd : nodes) assert(r.remove_node(nd));
    assert(r.remove_node(777ULL));
    assert(!r.route(12345ULL).has_value());
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_CHR_RS_IFACE = r"""
pub struct HashRing { /* private fields */ }

// 64-bit word FNV-1a: h=14695981039346656037u64; h=(h^a).wrapping_mul(1099511628211);
// h=(h^b).wrapping_mul(1099511628211). Vnodes hash (node_id, vn) for vn in 0..vnodes_per_node,
// sorted by (token, node_id). route(key) uses (key, 0x9E3779B9) clockwise successor.
impl HashRing {
    /// Return None if vnodes_per_node == 0.
    pub fn new(vnodes_per_node: usize) -> Option<Self>;
    /// Insert node's virtual nodes; return false if node_id is already present.
    pub fn add_node(&mut self, node_id: u64) -> bool;
    /// Remove node's virtual nodes; return false if node_id is absent.
    pub fn remove_node(&mut self, node_id: u64) -> bool;
    /// Return clockwise successor node_id for key, or None if ring is empty.
    pub fn route(&self, key: u64) -> Option<u64>;
}
""".strip() + "\n"

_CHR_RS_REF = r"""
use std::collections::HashSet;

#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
struct RingEntry {
    token: u64,
    node_id: u64,
}

pub struct HashRing {
    vnodes: usize,
    nodes: HashSet<u64>,
    ring: Vec<RingEntry>,
}

/// Computes: exact 64-bit word FNV-1a hash of two u64 words.
/// Takes: unsigned 64-bit words a and b.
/// Assumes: wrapping 64-bit unsigned multiplication.
/// Returns: 64-bit ring token.
fn fnv1a_pair(a: u64, b: u64) -> u64 {
    let mut h: u64 = 14695981039346656037;
    h = (h ^ a).wrapping_mul(1099511628211);
    h = (h ^ b).wrapping_mul(1099511628211);
    h
}

impl HashRing {
    /// Computes: constructs an empty consistent hash ring.
    /// Takes: positive vnodes_per_node count.
    /// Assumes: vnodes_per_node > 0 (returns None if 0).
    /// Returns: Option<HashRing>.
    pub fn new(vnodes_per_node: usize) -> Option<Self> {
        if vnodes_per_node == 0 {
            return None;
        }
        Some(Self {
            vnodes: vnodes_per_node,
            nodes: HashSet::new(),
            ring: Vec::new(),
        })
    }

    /// Computes: inserts a node and its virtual nodes into the sorted ring.
    /// Takes: mutable self and u64 node_id.
    /// Assumes: initialized HashRing.
    /// Returns: true if added, false if node_id already exists.
    pub fn add_node(&mut self, node_id: u64) -> bool {
        if !self.nodes.insert(node_id) {
            return false;
        }
        self.ring.reserve(self.vnodes);
        for vn in 0..self.vnodes {
            self.ring.push(RingEntry {
                token: fnv1a_pair(node_id, vn as u64),
                node_id,
            });
        }
        self.ring.sort_unstable();
        true
    }

    /// Computes: removes a node and all its virtual nodes while keeping the ring sorted.
    /// Takes: mutable self and u64 node_id.
    /// Assumes: initialized HashRing.
    /// Returns: true if removed, false if node_id was absent.
    pub fn remove_node(&mut self, node_id: u64) -> bool {
        if !self.nodes.remove(&node_id) {
            return false;
        }
        self.ring.retain(|e| e.node_id != node_id);
        true
    }

    /// Computes: routes a 64-bit key to its clockwise successor on the sorted ring.
    /// Takes: shared self and u64 key.
    /// Assumes: ring entries are sorted by (token, node_id).
    /// Returns: Some(node_id) or None if the ring is empty.
    pub fn route(&self, key: u64) -> Option<u64> {
        if self.ring.is_empty() {
            return None;
        }
        let tok = fnv1a_pair(key, 0x9E3779B9);
        let idx = self.ring.partition_point(|e| e.token < tok);
        let pos = if idx == self.ring.len() { 0 } else { idx };
        Some(self.ring[pos].node_id)
    }
}
""".strip() + "\n"

_CHR_RS_HARNESS = r"""
mod candidate;
use candidate::HashRing;

fn ref_hash(a: u64, b: u64) -> u64 {
    let mut h: u64 = 14695981039346656037;
    h = (h ^ a).wrapping_mul(1099511628211);
    h = (h ^ b).wrapping_mul(1099511628211);
    h
}

fn oracle_route(nodes: &[u64], vnodes: usize, key: u64) -> u64 {
    let tok = ref_hash(key, 0x9E3779B9);
    let mut best_ge: Option<(u64, u64)> = None;
    let mut best_min: Option<(u64, u64)> = None;
    for &nd in nodes {
        for vn in 0..vnodes {
            let pair = (ref_hash(nd, vn as u64), nd);
            if best_min.map_or(true, |cur| pair < cur) {
                best_min = Some(pair);
            }
            if pair.0 >= tok && best_ge.map_or(true, |cur| pair < cur) {
                best_ge = Some(pair);
            }
        }
    }
    best_ge.or(best_min).unwrap().1
}

fn main() {
    assert!(HashRing::new(0).is_none());
    let mut r = HashRing::new(16).unwrap();
    assert_eq!(r.route(42), None);
    assert!(!r.remove_node(10));

    let nodes = [0u64, 100, 200, 300, u64::MAX];
    for &nd in &nodes {
        assert!(r.add_node(nd));
    }
    assert!(!r.add_node(200));

    let max_tok = nodes
        .iter()
        .flat_map(|&nd| (0..16usize).map(move |vn| ref_hash(nd, vn as u64)))
        .max()
        .unwrap();
    let mut wraps = 0usize;
    for i in 0..300u64 {
        let k = i.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(17);
        if ref_hash(k, 0x9E3779B9) > max_tok {
            wraps += 1;
        }
        assert_eq!(r.route(k), Some(oracle_route(&nodes, 16, k)));
    }
    assert!(wraps > 0);

    let mut r2 = HashRing::new(16).unwrap();
    for &nd in &[u64::MAX, 200, 0, 300, 100] {
        assert!(r2.add_node(nd));
    }
    for i in 0..500u64 {
        let k = i.wrapping_mul(11400714819323198485) ^ 0xCAFEBABE;
        assert_eq!(r.route(k), r2.route(k));
    }

    let q = 10000usize;
    let before: Vec<u64> = (0..q)
        .map(|i| r.route((i as u64).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(12345)).unwrap())
        .collect();
    assert!(r.remove_node(200) && !r.remove_node(200));
    for i in 0..q {
        let k = (i as u64).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(12345);
        let got = r.route(k).unwrap();
        assert_ne!(got, 200);
        if before[i] != 200 {
            assert_eq!(got, before[i]);
        }
    }
    assert!(r.add_node(200));
    for i in 0..q {
        let k = (i as u64).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(12345);
        assert_eq!(r.route(k), Some(before[i]));
    }
    assert!(r.add_node(777));
    let mut moved = 0usize;
    for i in 0..q {
        let k = (i as u64).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(12345);
        let got = r.route(k).unwrap();
        assert!(got == before[i] || got == 777);
        if got == 777 {
            moved += 1;
        }
    }
    assert!(moved > 0 && moved < q);

    for &nd in &nodes {
        assert!(r.remove_node(nd));
    }
    assert!(r.remove_node(777));
    assert_eq!(r.route(12345), None);
    println!("OK");
}
""".strip() + "\n"

_CHR_GO_IFACE = r"""
package main

// HashRing implements consistent hashing with virtual nodes (do NOT define func main).
// 64-bit word FNV-1a: h=14695981039346656037; h=(h^a)*1099511628211; h=(h^b)*1099511628211.
// Vnodes hash (nodeID, vn) for vn in 0..vnodesPerNode-1 sorted by (token, nodeID).
// Route hashes (key, 0x9E3779B9) and returns clockwise successor, or (0, false) if empty.
type HashRing struct { /* fields */ }

func NewHashRing(vnodesPerNode int) (*HashRing, error)
func (r *HashRing) AddNode(nodeID uint64) bool
func (r *HashRing) RemoveNode(nodeID uint64) bool
func (r *HashRing) Route(key uint64) (uint64, bool)
""".strip() + "\n"

_CHR_GO_REF = r"""
package main

import (
	"errors"
	"sort"
)

type ringEntry struct {
	token  uint64
	nodeID uint64
}

type HashRing struct {
	vnodes int
	nodes  map[uint64]struct{}
	ring   []ringEntry
}

// fnv1aPair computes the exact 64-bit word FNV-1a hash over two uint64 words.
// Takes: uint64 values a and b. Assumes: wrapping 64-bit unsigned arithmetic. Returns: uint64 token.
func fnv1aPair(a, b uint64) uint64 {
	var h uint64 = 14695981039346656037
	h = (h ^ a) * 1099511628211
	h = (h ^ b) * 1099511628211
	return h
}

// NewHashRing computes a new empty consistent hash ring with vnodesPerNode virtual nodes per node.
// Takes: positive vnodesPerNode. Assumes: vnodesPerNode > 0. Returns: initialized HashRing or error.
func NewHashRing(vnodesPerNode int) (*HashRing, error) {
	if vnodesPerNode <= 0 {
		return nil, errors.New("vnodesPerNode must be positive")
	}
	return &HashRing{
		vnodes: vnodesPerNode,
		nodes:  make(map[uint64]struct{}),
	}, nil
}

// AddNode computes insertion of nodeID's virtual nodes into the sorted ring.
// Takes: uint64 nodeID. Assumes: initialized receiver. Returns: true if added, false if already present.
func (r *HashRing) AddNode(nodeID uint64) bool {
	if _, exists := r.nodes[nodeID]; exists {
		return false
	}
	r.nodes[nodeID] = struct{}{}
	for vn := 0; vn < r.vnodes; vn++ {
		r.ring = append(r.ring, ringEntry{token: fnv1aPair(nodeID, uint64(vn)), nodeID: nodeID})
	}
	sort.Slice(r.ring, func(i, j int) bool {
		if r.ring[i].token != r.ring[j].token {
			return r.ring[i].token < r.ring[j].token
		}
		return r.ring[i].nodeID < r.ring[j].nodeID
	})
	return true
}

// RemoveNode computes removal of nodeID and its virtual nodes while keeping the ring sorted.
// Takes: uint64 nodeID. Assumes: initialized receiver. Returns: true if removed, false if absent.
func (r *HashRing) RemoveNode(nodeID uint64) bool {
	if _, exists := r.nodes[nodeID]; !exists {
		return false
	}
	delete(r.nodes, nodeID)
	w := 0
	for _, e := range r.ring {
		if e.nodeID != nodeID {
			r.ring[w] = e
			w++
		}
	}
	r.ring = r.ring[:w]
	return true
}

// Route computes the clockwise successor nodeID for key on the sorted ring.
// Takes: uint64 key. Assumes: initialized receiver with sorted ring. Returns: (nodeID, true) or (0, false) if empty.
func (r *HashRing) Route(key uint64) (uint64, bool) {
	if len(r.ring) == 0 {
		return 0, false
	}
	tok := fnv1aPair(key, 0x9E3779B9)
	idx := sort.Search(len(r.ring), func(i int) bool { return r.ring[i].token >= tok })
	if idx == len(r.ring) {
		idx = 0
	}
	return r.ring[idx].nodeID, true
}
""".strip() + "\n"

_CHR_GO_HARNESS = r"""
package main

import "os"

func must(cond bool, msg string) {
	if !cond {
		_, _ = os.Stderr.WriteString("FAIL: " + msg + "\n")
		os.Exit(1)
	}
}

func refHash(a, b uint64) uint64 {
	var h uint64 = 14695981039346656037
	h = (h ^ a) * 1099511628211
	h = (h ^ b) * 1099511628211
	return h
}

func oracleRoute(nodes []uint64, vnodes int, key uint64) uint64 {
	tok := refHash(key, 0x9E3779B9)
	haveGE, haveMin := false, false
	var geTok, geNode, minTok, minNode uint64
	for _, nd := range nodes {
		for vn := 0; vn < vnodes; vn++ {
			t := refHash(nd, uint64(vn))
			if !haveMin || t < minTok || (t == minTok && nd < minNode) {
				haveMin, minTok, minNode = true, t, nd
			}
			if t >= tok && (!haveGE || t < geTok || (t == geTok && nd < geNode)) {
				haveGE, geTok, geNode = true, t, nd
			}
		}
	}
	if haveGE {
		return geNode
	}
	return minNode
}

func main() {
	_, err := NewHashRing(0)
	must(err != nil, "zero-vnodes")
	r, err := NewHashRing(16)
	must(err == nil, "init")
	_, ok := r.Route(42)
	must(!ok, "empty")
	must(!r.RemoveNode(10), "rem-absent")

	const maxU64 = ^uint64(0)
	nodes := []uint64{0, 100, 200, 300, maxU64}
	for _, nd := range nodes {
		must(r.AddNode(nd), "add")
	}
	must(!r.AddNode(200), "dup-add")

	var maxTok uint64
	for _, nd := range nodes {
		for vn := 0; vn < 16; vn++ {
			if t := refHash(nd, uint64(vn)); t > maxTok {
				maxTok = t
			}
		}
	}
	wraps := 0
	for i := uint64(0); i < 300; i++ {
		k := i*0x9E3779B97F4A7C15 + 17
		if refHash(k, 0x9E3779B9) > maxTok {
			wraps++
		}
		got, ok := r.Route(k)
		must(ok && got == oracleRoute(nodes, 16, k), "oracle")
	}
	must(wraps > 0, "wrap")

	r2, _ := NewHashRing(16)
	for _, nd := range []uint64{maxU64, 200, 0, 300, 100} {
		must(r2.AddNode(nd), "add2")
	}
	for i := uint64(0); i < 500; i++ {
		k := i*11400714819323198485 ^ 0xCAFEBABE
		a, ok1 := r.Route(k)
		b, ok2 := r2.Route(k)
		must(ok1 && ok2 && a == b, "det")
	}

	const Q = 10000
	before := make([]uint64, Q)
	for i := 0; i < Q; i++ {
		k := uint64(i)*0x9E3779B97F4A7C15 + 12345
		got, ok := r.Route(k)
		must(ok, "q1")
		before[i] = got
	}
	must(r.RemoveNode(200) && !r.RemoveNode(200), "rem200")
	for i := 0; i < Q; i++ {
		k := uint64(i)*0x9E3779B97F4A7C15 + 12345
		got, ok := r.Route(k)
		must(ok && got != 200, "no200")
		if before[i] != 200 {
			must(got == before[i], "mono-rem")
		}
	}
	must(r.AddNode(200), "readd200")
	for i := 0; i < Q; i++ {
		k := uint64(i)*0x9E3779B97F4A7C15 + 12345
		got, ok := r.Route(k)
		must(ok && got == before[i], "restore")
	}
	must(r.AddNode(777), "add777")
	moved := 0
	for i := 0; i < Q; i++ {
		k := uint64(i)*0x9E3779B97F4A7C15 + 12345
		got, ok := r.Route(k)
		must(ok && (got == before[i] || got == 777), "mono-add")
		if got == 777 {
			moved++
		}
	}
	must(moved > 0 && moved < Q, "moved")

	for _, nd := range nodes {
		must(r.RemoveNode(nd), "rem-all")
	}
	must(r.RemoveNode(777), "rem777")
	_, ok = r.Route(12345)
	must(!ok, "empty-after")
	_, _ = os.Stdout.WriteString("OK\n")
}
""".strip() + "\n"

_CHR_PY_IFACE = r"""
# 64-bit word FNV-1a (mod 2^64): h=14695981039346656037; h=((h^a)*1099511628211)&M;
# h=((h^b)*1099511628211)&M. Vnodes hash (node_id, vn) for vn in range(vnodes_per_node),
# sorted by (token, node_id). route(key) uses (key, 0x9E3779B9) clockwise successor.
class HashRing:
    def __init__(self, vnodes_per_node: int) -> None: ...  # Raise ValueError if <= 0
    def add_node(self, node_id: int) -> bool: ...          # False if already present
    def remove_node(self, node_id: int) -> bool: ...       # False if absent
    def route(self, key: int) -> int | None: ...           # None if ring is empty
""".strip() + "\n"

_CHR_PY_REF = r'''
import bisect

_MASK64 = (1 << 64) - 1
_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211
_KEY_SALT = 0x9E3779B9


def _fnv1a_pair(a: int, b: int) -> int:
    """Computes: exact 64-bit word FNV-1a hash of two unsigned 64-bit integers.
    Takes: integers a and b.
    Assumes: values represent unsigned 64-bit words.
    Returns: 64-bit unsigned integer token.
    """
    h = _FNV_OFFSET
    h = ((h ^ (a & _MASK64)) * _FNV_PRIME) & _MASK64
    h = ((h ^ (b & _MASK64)) * _FNV_PRIME) & _MASK64
    return h


class HashRing:
    """Consistent hash ring with virtual nodes ordered by (token, node_id)."""

    def __init__(self, vnodes_per_node: int) -> None:
        """Computes: initializes an empty consistent hash ring.
        Takes: positive integer vnodes_per_node.
        Assumes: vnodes_per_node > 0, else raises ValueError.
        Returns: None.
        """
        if vnodes_per_node <= 0:
            raise ValueError("vnodes_per_node must be positive")
        self._vnodes = vnodes_per_node
        self._nodes: set[int] = set()
        self._ring: list[tuple[int, int]] = []

    def add_node(self, node_id: int) -> bool:
        """Computes: inserts node_id and its virtual nodes into the sorted ring.
        Takes: 64-bit unsigned integer node_id.
        Assumes: node_id >= 0.
        Returns: True if inserted, False if already present.
        """
        if node_id in self._nodes:
            return False
        self._nodes.add(node_id)
        for vn in range(self._vnodes):
            self._ring.append((_fnv1a_pair(node_id, vn), node_id))
        self._ring.sort()
        return True

    def remove_node(self, node_id: int) -> bool:
        """Computes: removes node_id and all of its virtual nodes from the ring.
        Takes: 64-bit unsigned integer node_id.
        Assumes: ring is sorted.
        Returns: True if removed, False if node_id was absent.
        """
        if node_id not in self._nodes:
            return False
        self._nodes.remove(node_id)
        self._ring = [entry for entry in self._ring if entry[1] != node_id]
        return True

    def route(self, key: int) -> int | None:
        """Computes: routes a 64-bit key to its clockwise successor on the ring.
        Takes: 64-bit unsigned integer key.
        Assumes: ring is sorted ascending by (token, node_id).
        Returns: successor node_id, or None if the ring is empty.
        """
        if not self._ring:
            return None
        tok = _fnv1a_pair(key, _KEY_SALT)
        idx = bisect.bisect_left(self._ring, (tok, 0))
        if idx == len(self._ring):
            idx = 0
        return self._ring[idx][1]
'''.strip() + "\n"

_CHR_PY_HARNESS = r"""
import candidate

MASK64 = (1 << 64) - 1

def ref_hash(a, b):
    h = 14695981039346656037
    h = ((h ^ (a & MASK64)) * 1099511628211) & MASK64
    h = ((h ^ (b & MASK64)) * 1099511628211) & MASK64
    return h

def oracle_route(nodes, vnodes, key):
    tok = ref_hash(key, 0x9E3779B9)
    entries = sorted((ref_hash(nd, vn), nd) for nd in nodes for vn in range(vnodes))
    for t, nd in entries:
        if t >= tok:
            return nd
    return entries[0][1]

try:
    candidate.HashRing(0)
    raise AssertionError("vnodes=0 must raise")
except ValueError:
    pass

r = candidate.HashRing(16)
assert r.route(42) is None
assert not r.remove_node(10)

nodes = [0, 100, 200, 300, MASK64]
for nd in nodes:
    assert r.add_node(nd)
assert not r.add_node(200)

max_tok = max(ref_hash(nd, vn) for nd in nodes for vn in range(16))
wraps = 0
for i in range(300):
    k = (i * 0x9E3779B97F4A7C15 + 17) & MASK64
    if ref_hash(k, 0x9E3779B9) > max_tok:
        wraps += 1
    assert r.route(k) == oracle_route(nodes, 16, k)
assert wraps > 0

r2 = candidate.HashRing(16)
for nd in [MASK64, 200, 0, 300, 100]:
    assert r2.add_node(nd)
for i in range(500):
    k = ((i * 11400714819323198485) & MASK64) ^ 0xCAFEBABE
    assert r.route(k) == r2.route(k)

Q = 10000
keys = [(i * 0x9E3779B97F4A7C15 + 12345) & MASK64 for i in range(Q)]
before = [r.route(k) for k in keys]
assert r.remove_node(200) and not r.remove_node(200)
for k, b in zip(keys, before):
    got = r.route(k)
    assert got != 200
    if b != 200:
        assert got == b

assert r.add_node(200)
for k, b in zip(keys, before):
    assert r.route(k) == b

assert r.add_node(777)
moved = 0
for k, b in zip(keys, before):
    got = r.route(k)
    assert got == b or got == 777
    if got == 777:
        moved += 1
assert 0 < moved < Q

for nd in nodes:
    assert r.remove_node(nd)
assert r.remove_node(777)
assert r.route(12345) is None
print("OK")
""".strip() + "\n"


# ===========================================================================
# Held-Out Module 9: rle_frame_codec — Lossless Binary Run-Length / Literal Frame Codec
# ===========================================================================

_RLE_H = r"""
#ifndef RLECODEC_H
#define RLECODEC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Frame wire format: sequence of chunks [tag, count, payload...], count in 1..255.
 * tag=0x00: literal (count raw bytes); tag=0x01: run (1 byte repeated count times).
 * Empty input encodes/decodes to 0 bytes.
 * Return true (setting *out_len) on success, or false on corrupt/truncated frame or dst too small. */
bool rle_encode(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len);
bool rle_decode(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len);

#endif
""".strip() + "\n"

_RLE_C_REF = r"""
#include "rlecodec.h"

#include <string.h>

/**
 * Computes: length of a contiguous run of identical bytes starting at pos, capped at 255.
 * Takes: source buffer src, length src_len, and starting index pos.
 * Assumes: pos < src_len and src is valid.
 * Returns: run length in 1..255.
 */
static size_t measure_run(const uint8_t *src, size_t src_len, size_t pos) {
    uint8_t val = src[pos];
    size_t run = 1;
    while (pos + run < src_len && run < 255 && src[pos + run] == val) {
        run++;
    }
    return run;
}

/**
 * Computes: encodes arbitrary binary bytes into [tag, count, payload...] RLE/literal chunks.
 * Takes: src/src_len, destination buffer dst/dst_cap, and out_len pointer.
 * Assumes: out_len non-null; src non-null if src_len > 0; dst non-null if dst_cap > 0.
 * Returns: true on success, false on invalid arguments or insufficient dst_cap.
 */
bool rle_encode(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    if (!out_len || (src_len > 0 && !src) || (dst_cap > 0 && !dst)) return false;
    size_t pos = 0;
    size_t out = 0;

    while (pos < src_len) {
        size_t run = measure_run(src, src_len, pos);
        if (run >= 3) {
            if (dst_cap - out < 3) return false;
            dst[out++] = 0x01;
            dst[out++] = (uint8_t)run;
            dst[out++] = src[pos];
            pos += run;
            continue;
        }
        size_t start = pos;
        while (pos < src_len && pos - start < 255) {
            if (pos + 2 < src_len && src[pos] == src[pos + 1] && src[pos] == src[pos + 2]) break;
            pos++;
        }
        size_t lit = pos - start;
        if (dst_cap - out < 2 + lit) return false;
        dst[out++] = 0x00;
        dst[out++] = (uint8_t)lit;
        memcpy(dst + out, src + start, lit);
        out += lit;
    }

    *out_len = out;
    return true;
}

/**
 * Computes: decodes a framed RLE/literal stream into dst while rejecting corrupt or truncated frames.
 * Takes: encoded src/src_len, destination buffer dst/dst_cap, and out_len pointer.
 * Assumes: out_len non-null; src non-null if src_len > 0; dst non-null if dst_cap > 0.
 * Returns: true on valid decode, false on invalid tag, zero count, truncation, or dst overflow.
 */
bool rle_decode(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap, size_t *out_len) {
    if (!out_len || (src_len > 0 && !src) || (dst_cap > 0 && !dst)) return false;
    size_t pos = 0;
    size_t out = 0;

    while (pos < src_len) {
        if (src_len - pos < 2) return false;
        uint8_t tag = src[pos++];
        size_t cnt = src[pos++];
        if (cnt == 0) return false;
        if (tag == 0x00) {
            if (src_len - pos < cnt || dst_cap - out < cnt) return false;
            memcpy(dst + out, src + pos, cnt);
            pos += cnt;
            out += cnt;
        } else if (tag == 0x01) {
            if (src_len - pos < 1 || dst_cap - out < cnt) return false;
            memset(dst + out, src[pos++], cnt);
            out += cnt;
        } else {
            return false;
        }
    }

    *out_len = out;
    return true;
}
""".strip() + "\n"

_RLE_C_HARNESS = r"""
#include "rlecodec.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void check_roundtrip(const uint8_t *data, size_t n) {
    size_t enc_cap = n * 2 + 16;
    uint8_t *enc = (uint8_t *)malloc(enc_cap);
    uint8_t *dec = (uint8_t *)malloc(n + 16);
    assert(enc && dec);
    size_t enc_len = 0, dec_len = 0;
    assert(rle_encode(data, n, enc, enc_cap, &enc_len));
    assert(rle_decode(enc, enc_len, dec, n + 16, &dec_len));
    assert(dec_len == n);
    if (n > 0) assert(memcmp(data, dec, n) == 0);
    free(enc);
    free(dec);
}

int main(void) {
    size_t out_len = 99;
    assert(rle_encode(NULL, 0, NULL, 0, &out_len) && out_len == 0);
    out_len = 99;
    assert(rle_decode(NULL, 0, NULL, 0, &out_len) && out_len == 0);

    /* All 256 byte values */
    uint8_t all256[256];
    for (size_t i = 0; i < 256; i++) all256[i] = (uint8_t)i;
    check_roundtrip(all256, 256);

    /* Runs across 255-byte boundary */
    const size_t run_lens[7] = {1, 2, 254, 255, 256, 257, 1000};
    for (size_t r = 0; r < 7; r++) {
        uint8_t *buf = (uint8_t *)malloc(run_lens[r]);
        memset(buf, (int)(r * 51), run_lens[r]);
        check_roundtrip(buf, run_lens[r]);
        free(buf);
    }

    /* Hand-crafted wire frame interoperability check */
    const uint8_t wire[11] = {0x00, 0x03, 0x00, 0xFF, 0x01, 0x01, 0x04, 0xAA, 0x01, 0xFF, 0x00};
    uint8_t wdec[300];
    assert(rle_decode(wire, sizeof(wire), wdec, sizeof(wdec), &out_len));
    assert(out_len == 262 && wdec[0] == 0x00 && wdec[1] == 0xFF && wdec[2] == 0x01);
    for (size_t i = 3; i < 7; i++) assert(wdec[i] == 0xAA);
    for (size_t i = 7; i < 262; i++) assert(wdec[i] == 0x00);

    /* Corrupted, truncated, and dst-overflow rejection */
    uint8_t small[8];
    memset(small, 0x5A, sizeof(small));
    const uint8_t b1[1] = {0x00};
    const uint8_t b2[1] = {0x01};
    const uint8_t b3[2] = {0x00, 0x00};
    const uint8_t b4[3] = {0x01, 0x00, 0x41};
    const uint8_t b5[3] = {0x02, 0x01, 0x41};
    const uint8_t b6[2] = {0x01, 0x05};
    const uint8_t b7[4] = {0x00, 0x05, 0x11, 0x22};
    assert(!rle_decode(b1, sizeof(b1), small, sizeof(small), &out_len));
    assert(!rle_decode(b2, sizeof(b2), small, sizeof(small), &out_len));
    assert(!rle_decode(b3, sizeof(b3), small, sizeof(small), &out_len));
    assert(!rle_decode(b4, sizeof(b4), small, sizeof(small), &out_len));
    assert(!rle_decode(b5, sizeof(b5), small, sizeof(small), &out_len));
    assert(!rle_decode(b6, sizeof(b6), small, sizeof(small), &out_len));
    assert(!rle_decode(b7, sizeof(b7), small, sizeof(small), &out_len));
    /* dst too small with guard bytes */
    const uint8_t run10[3] = {0x01, 0x0A, 0xEE};
    assert(!rle_decode(run10, sizeof(run10), small, 4, &out_len));
    assert(small[4] == 0x5A && small[7] == 0x5A);
    assert(!rle_encode(all256, 256, small, 4, &out_len));
    assert(small[4] == 0x5A && small[7] == 0x5A);

    /* 50KB mixed random + repetitive stress test */
    const size_t N = 50000;
    uint8_t *mix = (uint8_t *)malloc(N);
    uint8_t *enc = (uint8_t *)malloc(N * 2 + 64);
    uint8_t *dec = (uint8_t *)malloc(N);
    assert(mix && enc && dec);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    size_t p = 0;
    size_t blk = 0;
    while (p < N) {
        if (blk % 2 == 0) {
            size_t rlen = 80 + (blk * 73) % 450;
            if (p + rlen > N) rlen = N - p;
            uint8_t v = (uint8_t)((blk * 37) & 0xFF);
            memset(mix + p, v, rlen);
            p += rlen;
        } else {
            size_t rlen = 150 + (blk * 29) % 200;
            if (p + rlen > N) rlen = N - p;
            for (size_t i = 0; i < rlen; i++) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                mix[p + i] = (uint8_t)(rng >> 56);
            }
            p += rlen;
        }
        blk++;
    }
    size_t enc_len = 0, dec_len = 0;
    assert(rle_encode(mix, N, enc, N * 2 + 64, &enc_len));
    assert(enc_len < 30000);
    assert(rle_decode(enc, enc_len, dec, N, &dec_len));
    assert(dec_len == N && memcmp(mix, dec, N) == 0);
    assert(!rle_decode(enc, enc_len - 1, dec, N, &dec_len));
    assert(!rle_decode(enc, 1, dec, N, &dec_len));

    free(mix);
    free(enc);
    free(dec);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_RLE_HPP = r"""
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

/* Frame wire format: sequence of chunks [tag, count, payload...], count in 1..255.
 * tag=0x00: literal (count raw bytes); tag=0x01: run (1 byte repeated count times).
 * Empty input encodes/decodes to an empty vector. */
std::vector<std::uint8_t> encode(const std::vector<std::uint8_t> &src);
/* Decode frame; return std::nullopt on unknown tag, count==0, or truncated payload. */
std::optional<std::vector<std::uint8_t>> decode(const std::vector<std::uint8_t> &src);
""".strip() + "\n"

_RLE_CPP_REF = r"""
#include "rlecodec.hpp"

#include <cstddef>

/**
 * Computes: length of a contiguous run of identical bytes at pos, capped at 255.
 * Takes: byte vector src and starting index pos.
 * Assumes: pos < src.size().
 * Returns: run length in 1..255.
 */
static std::size_t measure_run(const std::vector<std::uint8_t> &src, std::size_t pos) {
    const std::uint8_t val = src[pos];
    std::size_t run = 1;
    while (pos + run < src.size() && run < 255 && src[pos + run] == val) {
        ++run;
    }
    return run;
}

/**
 * Computes: encodes arbitrary bytes into framed RLE/literal chunks.
 * Takes: input byte vector src.
 * Assumes: arbitrary binary input of any length.
 * Returns: encoded frame byte vector.
 */
std::vector<std::uint8_t> encode(const std::vector<std::uint8_t> &src) {
    std::vector<std::uint8_t> out;
    std::size_t pos = 0;
    const std::size_t n = src.size();

    while (pos < n) {
        std::size_t run = measure_run(src, pos);
        if (run >= 3) {
            out.push_back(0x01);
            out.push_back(static_cast<std::uint8_t>(run));
            out.push_back(src[pos]);
            pos += run;
            continue;
        }
        std::size_t start = pos;
        while (pos < n && pos - start < 255) {
            if (pos + 2 < n && src[pos] == src[pos + 1] && src[pos] == src[pos + 2]) break;
            ++pos;
        }
        std::size_t lit = pos - start;
        out.push_back(0x00);
        out.push_back(static_cast<std::uint8_t>(lit));
        out.insert(out.end(), src.begin() + static_cast<std::ptrdiff_t>(start),
                   src.begin() + static_cast<std::ptrdiff_t>(pos));
    }
    return out;
}

/**
 * Computes: decodes a framed RLE/literal stream while rejecting corrupt or truncated inputs.
 * Takes: encoded byte vector src.
 * Assumes: untrusted input bytes.
 * Returns: decoded byte vector, or std::nullopt on invalid tag, zero count, or truncation.
 */
std::optional<std::vector<std::uint8_t>> decode(const std::vector<std::uint8_t> &src) {
    std::vector<std::uint8_t> out;
    std::size_t pos = 0;
    const std::size_t n = src.size();

    while (pos < n) {
        if (n - pos < 2) return std::nullopt;
        const std::uint8_t tag = src[pos++];
        const std::size_t cnt = src[pos++];
        if (cnt == 0) return std::nullopt;
        if (tag == 0x00) {
            if (n - pos < cnt) return std::nullopt;
            out.insert(out.end(), src.begin() + static_cast<std::ptrdiff_t>(pos),
                       src.begin() + static_cast<std::ptrdiff_t>(pos + cnt));
            pos += cnt;
        } else if (tag == 0x01) {
            if (n - pos < 1) return std::nullopt;
            out.insert(out.end(), cnt, src[pos++]);
        } else {
            return std::nullopt;
        }
    }
    return out;
}
""".strip() + "\n"

_RLE_CPP_HARNESS = r"""
#include "rlecodec.hpp"
#include <cassert>
#include <iostream>

int main() {
    assert(encode({}).empty());
    auto d0 = decode({});
    assert(d0.has_value() && d0->empty());

    std::vector<std::uint8_t> all256(256);
    for (std::size_t i = 0; i < 256; ++i) all256[i] = static_cast<std::uint8_t>(i);
    assert(decode(encode(all256)) == all256);

    for (std::size_t len : {std::size_t{1}, std::size_t{2}, std::size_t{254}, std::size_t{255},
                            std::size_t{256}, std::size_t{257}, std::size_t{1000}}) {
        std::vector<std::uint8_t> buf(len, static_cast<std::uint8_t>(len & 0xFF));
        assert(decode(encode(buf)) == buf);
    }

    std::vector<std::uint8_t> wire = {0x00, 0x03, 0x00, 0xFF, 0x01, 0x01, 0x04, 0xAA, 0x01, 0xFF, 0x00};
    auto wdec = decode(wire);
    assert(wdec.has_value() && wdec->size() == 262);
    assert((*wdec)[0] == 0x00 && (*wdec)[1] == 0xFF && (*wdec)[2] == 0x01);
    for (std::size_t i = 3; i < 7; ++i) assert((*wdec)[i] == 0xAA);
    for (std::size_t i = 7; i < 262; ++i) assert((*wdec)[i] == 0x00);

    for (const auto &bad : std::vector<std::vector<std::uint8_t>>{
             {0x00}, {0x01}, {0x00, 0x00}, {0x01, 0x00, 0x41}, {0x02, 0x01, 0x41}, {0x01, 0x05}, {0x00, 0x05, 1, 2}}) {
        assert(!decode(bad).has_value());
    }

    const std::size_t N = 50000;
    std::vector<std::uint8_t> mix;
    mix.reserve(N);
    std::uint64_t rng = 0x123456789ABCDEF0ULL;
    std::size_t blk = 0;
    while (mix.size() < N) {
        if (blk % 2 == 0) {
            std::size_t rlen = std::min(N - mix.size(), 80 + (blk * 73) % 450);
            mix.insert(mix.end(), rlen, static_cast<std::uint8_t>((blk * 37) & 0xFF));
        } else {
            std::size_t rlen = std::min(N - mix.size(), 150 + (blk * 29) % 200);
            for (std::size_t i = 0; i < rlen; ++i) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                mix.push_back(static_cast<std::uint8_t>(rng >> 56));
            }
        }
        ++blk;
    }
    auto enc = encode(mix);
    assert(enc.size() < 30000);
    assert(decode(enc) == mix);
    std::vector<std::uint8_t> trunc(enc.begin(), enc.end() - 1);
    assert(!decode(trunc).has_value());
    assert(!decode({enc[0]}).has_value());
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_RLE_RS_IFACE = r"""
// Frame wire format: sequence of chunks [tag, count, payload...], count in 1..=255.
// tag=0x00: literal (count raw bytes); tag=0x01: run (1 byte repeated count times).
// Empty input encodes/decodes to empty Vec.
pub fn encode(src: &[u8]) -> Vec<u8>;
/// Decode frame; return None on unknown tag, count == 0, or truncated payload.
pub fn decode(src: &[u8]) -> Option<Vec<u8>>;
""".strip() + "\n"

_RLE_RS_REF = r"""
/// Computes: length of a contiguous identical-byte run starting at pos, capped at 255.
/// Takes: byte slice src and start index pos.
/// Assumes: pos < src.len().
/// Returns: run length in 1..=255.
fn measure_run(src: &[u8], pos: usize) -> usize {
    let val = src[pos];
    let mut run = 1;
    while pos + run < src.len() && run < 255 && src[pos + run] == val {
        run += 1;
    }
    run
}

/// Computes: encodes arbitrary bytes into framed RLE/literal chunks.
/// Takes: byte slice src.
/// Assumes: arbitrary binary slice.
/// Returns: encoded frame Vec<u8>.
pub fn encode(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0;
    let n = src.len();

    while pos < n {
        let run = measure_run(src, pos);
        if run >= 3 {
            out.push(0x01);
            out.push(run as u8);
            out.push(src[pos]);
            pos += run;
            continue;
        }
        let start = pos;
        while pos < n && pos - start < 255 {
            if pos + 2 < n && src[pos] == src[pos + 1] && src[pos] == src[pos + 2] {
                break;
            }
            pos += 1;
        }
        let lit = pos - start;
        out.push(0x00);
        out.push(lit as u8);
        out.extend_from_slice(&src[start..pos]);
    }
    out
}

/// Computes: decodes a framed RLE/literal stream while rejecting corrupt or truncated inputs.
/// Takes: encoded byte slice src.
/// Assumes: untrusted byte slice.
/// Returns: Some(decoded bytes) or None on unknown tag, zero count, or truncation.
pub fn decode(src: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0;
    let n = src.len();

    while pos < n {
        if n - pos < 2 {
            return None;
        }
        let tag = src[pos];
        let cnt = src[pos + 1] as usize;
        pos += 2;
        if cnt == 0 {
            return None;
        }
        if tag == 0x00 {
            if n - pos < cnt {
                return None;
            }
            out.extend_from_slice(&src[pos..pos + cnt]);
            pos += cnt;
        } else if tag == 0x01 {
            if n - pos < 1 {
                return None;
            }
            let val = src[pos];
            pos += 1;
            out.resize(out.len() + cnt, val);
        } else {
            return None;
        }
    }
    Some(out)
}
""".strip() + "\n"

_RLE_RS_HARNESS = r"""
mod candidate;
use candidate::{decode, encode};

fn main() {
    assert!(encode(&[]).is_empty());
    assert_eq!(decode(&[]), Some(vec![]));

    let all256: Vec<u8> = (0..=255u8).collect();
    assert_eq!(decode(&encode(&all256)), Some(all256));

    for &len in &[1usize, 2, 254, 255, 256, 257, 1000] {
        let buf = vec![(len & 0xFF) as u8; len];
        assert_eq!(decode(&encode(&buf)), Some(buf));
    }

    let wire = [0x00, 0x03, 0x00, 0xFF, 0x01, 0x01, 0x04, 0xAA, 0x01, 0xFF, 0x00];
    let wdec = decode(&wire).unwrap();
    assert_eq!(wdec.len(), 262);
    assert_eq!(&wdec[..3], &[0x00, 0xFF, 0x01]);
    assert!(wdec[3..7].iter().all(|&b| b == 0xAA));
    assert!(wdec[7..].iter().all(|&b| b == 0x00));

    let bad_cases: &[&[u8]] = &[
        &[0x00],
        &[0x01],
        &[0x00, 0x00],
        &[0x01, 0x00, 0x41],
        &[0x02, 0x01, 0x41],
        &[0x01, 0x05],
        &[0x00, 0x05, 1, 2],
    ];
    for &b in bad_cases {
        assert_eq!(decode(b), None);
    }

    let n = 50000usize;
    let mut mix = Vec::with_capacity(n);
    let mut rng: u64 = 0x123456789ABCDEF0;
    let mut blk = 0usize;
    while mix.len() < n {
        if blk % 2 == 0 {
            let rlen = (n - mix.len()).min(80 + (blk * 73) % 450);
            mix.resize(mix.len() + rlen, ((blk * 37) & 0xFF) as u8);
        } else {
            let rlen = (n - mix.len()).min(150 + (blk * 29) % 200);
            for _ in 0..rlen {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                mix.push((rng >> 56) as u8);
            }
        }
        blk += 1;
    }
    let enc = encode(&mix);
    assert!(enc.len() < 30000);
    assert_eq!(decode(&enc), Some(mix));
    assert_eq!(decode(&enc[..enc.len() - 1]), None);
    assert_eq!(decode(&enc[..1]), None);
    println!("OK");
}
""".strip() + "\n"

_RLE_GO_IFACE = r"""
package main

// Frame wire format: chunks [tag, count, payload...], count in 1..255 (do NOT define func main).
// tag=0x00: literal (count raw bytes); tag=0x01: run (1 byte repeated count times).
// Empty input encodes/decodes to an empty slice.
func Encode(src []byte) []byte
// Decode returns an error on unknown tag, count == 0, or truncated payload.
func Decode(src []byte) ([]byte, error)
""".strip() + "\n"

_RLE_GO_REF = r"""
package main

import "errors"

// measureRun computes the length of a contiguous identical-byte run at pos, capped at 255.
// Takes: byte slice src and start index pos. Assumes: pos < len(src). Returns: run length in 1..255.
func measureRun(src []byte, pos int) int {
	val := src[pos]
	run := 1
	for pos+run < len(src) && run < 255 && src[pos+run] == val {
		run++
	}
	return run
}

// Encode computes a framed RLE/literal encoding of arbitrary binary bytes.
// Takes: input slice src. Assumes: arbitrary bytes. Returns: encoded frame slice.
func Encode(src []byte) []byte {
	out := make([]byte, 0)
	pos := 0
	n := len(src)

	for pos < n {
		run := measureRun(src, pos)
		if run >= 3 {
			out = append(out, 0x01, byte(run), src[pos])
			pos += run
			continue
		}
		start := pos
		for pos < n && pos-start < 255 {
			if pos+2 < n && src[pos] == src[pos+1] && src[pos] == src[pos+2] {
				break
			}
			pos++
		}
		lit := pos - start
		out = append(out, 0x00, byte(lit))
		out = append(out, src[start:pos]...)
	}
	return out
}

// Decode computes the decoded bytes of a framed RLE/literal stream while rejecting malformed inputs.
// Takes: encoded slice src. Assumes: untrusted input bytes. Returns: decoded slice or error.
func Decode(src []byte) ([]byte, error) {
	out := make([]byte, 0)
	pos := 0
	n := len(src)

	for pos < n {
		if n-pos < 2 {
			return nil, errors.New("truncated chunk header")
		}
		tag := src[pos]
		cnt := int(src[pos+1])
		pos += 2
		if cnt == 0 {
			return nil, errors.New("zero chunk length")
		}
		if tag == 0x00 {
			if n-pos < cnt {
				return nil, errors.New("truncated literal payload")
			}
			out = append(out, src[pos:pos+cnt]...)
			pos += cnt
		} else if tag == 0x01 {
			if n-pos < 1 {
				return nil, errors.New("truncated run value")
			}
			val := src[pos]
			pos++
			for i := 0; i < cnt; i++ {
				out = append(out, val)
			}
		} else {
			return nil, errors.New("unknown chunk tag")
		}
	}
	return out, nil
}
""".strip() + "\n"

_RLE_GO_HARNESS = r"""
package main

import "os"

func must(cond bool, msg string) {
	if !cond {
		_, _ = os.Stderr.WriteString("FAIL: " + msg + "\n")
		os.Exit(1)
	}
}

func eqBytes(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func repeatByte(v byte, n int) []byte {
	buf := make([]byte, n)
	for i := range buf {
		buf[i] = v
	}
	return buf
}

func main() {
	must(len(Encode(nil)) == 0 && len(Encode([]byte{})) == 0, "enc-empty")
	d0, err := Decode(nil)
	must(err == nil && len(d0) == 0, "dec-empty")

	all256 := make([]byte, 256)
	for i := 0; i < 256; i++ {
		all256[i] = byte(i)
	}
	dec256, err := Decode(Encode(all256))
	must(err == nil && eqBytes(dec256, all256), "all256")

	for _, rlen := range []int{1, 2, 254, 255, 256, 257, 1000} {
		buf := repeatByte(byte(rlen&0xFF), rlen)
		got, err := Decode(Encode(buf))
		must(err == nil && eqBytes(got, buf), "run-rt")
	}

	wire := []byte{0x00, 0x03, 0x00, 0xFF, 0x01, 0x01, 0x04, 0xAA, 0x01, 0xFF, 0x00}
	wdec, err := Decode(wire)
	must(err == nil && len(wdec) == 262, "wire-len")
	must(eqBytes(wdec[:3], []byte{0x00, 0xFF, 0x01}), "wire-lit")
	must(eqBytes(wdec[3:7], repeatByte(0xAA, 4)), "wire-r1")
	must(eqBytes(wdec[7:], repeatByte(0x00, 255)), "wire-r2")

	badCases := [][]byte{
		{0x00}, {0x01}, {0x00, 0x00}, {0x01, 0x00, 0x41}, {0x02, 0x01, 0x41}, {0x01, 0x05}, {0x00, 0x05, 1, 2},
	}
	for _, b := range badCases {
		_, err := Decode(b)
		must(err != nil, "bad-frame")
	}

	const N = 50000
	mix := make([]byte, 0, N)
	var rng uint64 = 0x123456789ABCDEF0
	blk := 0
	for len(mix) < N {
		if blk%2 == 0 {
			rlen := 80 + (blk*73)%450
			if len(mix)+rlen > N {
				rlen = N - len(mix)
			}
			mix = append(mix, repeatByte(byte((blk*37)&0xFF), rlen)...)
		} else {
			rlen := 150 + (blk*29)%200
			if len(mix)+rlen > N {
				rlen = N - len(mix)
			}
			for i := 0; i < rlen; i++ {
				rng = rng*6364136223846793005 + 1442695040888963407
				mix = append(mix, byte(rng>>56))
			}
		}
		blk++
	}
	enc := Encode(mix)
	must(len(enc) < 30000, "compress")
	dec, err := Decode(enc)
	must(err == nil && eqBytes(dec, mix), "50k-rt")
	_, err = Decode(enc[:len(enc)-1])
	must(err != nil, "trunc-tail")
	_, err = Decode(enc[:1])
	must(err != nil, "trunc-head")
	_, _ = os.Stdout.WriteString("OK\n")
}
""".strip() + "\n"

_RLE_PY_IFACE = r"""
# Frame wire format: chunks [tag, count, payload...], count in 1..255 (empty -> b"").
# tag=0x00: literal (count raw bytes); tag=0x01: run (1 byte repeated count times).
def encode(src: bytes | bytearray) -> bytes: ...
# Decode frame; raise ValueError on unknown tag, count == 0, or truncated payload.
def decode(src: bytes | bytearray) -> bytes: ...
""".strip() + "\n"

_RLE_PY_REF = r'''
def _measure_run(src: bytes | bytearray, pos: int) -> int:
    """Computes: length of a contiguous identical-byte run at pos, capped at 255.
    Takes: byte buffer src and starting index pos.
    Assumes: 0 <= pos < len(src).
    Returns: run length in 1..255.
    """
    val = src[pos]
    limit = min(len(src), pos + 255)
    end = pos + 1
    while end < limit and src[end] == val:
        end += 1
    return end - pos


def encode(src: bytes | bytearray) -> bytes:
    """Computes: encodes arbitrary binary bytes into framed RLE/literal chunks.
    Takes: bytes or bytearray src.
    Assumes: arbitrary binary data.
    Returns: encoded bytes frame.
    """
    out = bytearray()
    pos = 0
    n = len(src)

    while pos < n:
        run = _measure_run(src, pos)
        if run >= 3:
            out.append(0x01)
            out.append(run)
            out.append(src[pos])
            pos += run
            continue
        start = pos
        while pos < n and pos - start < 255:
            if pos + 2 < n and src[pos] == src[pos + 1] == src[pos + 2]:
                break
            pos += 1
        out.append(0x00)
        out.append(pos - start)
        out.extend(src[start:pos])
    return bytes(out)


def decode(src: bytes | bytearray) -> bytes:
    """Computes: decodes a framed RLE/literal stream while rejecting corrupt or truncated frames.
    Takes: encoded bytes or bytearray src.
    Assumes: untrusted binary input.
    Returns: decoded bytes, or raises ValueError on malformed/truncated frames.
    """
    out = bytearray()
    pos = 0
    n = len(src)

    while pos < n:
        if n - pos < 2:
            raise ValueError("truncated chunk header")
        tag = src[pos]
        cnt = src[pos + 1]
        pos += 2
        if cnt == 0:
            raise ValueError("zero chunk length")
        if tag == 0x00:
            if n - pos < cnt:
                raise ValueError("truncated literal payload")
            out.extend(src[pos : pos + cnt])
            pos += cnt
            continue
        if tag == 0x01:
            if n - pos < 1:
                raise ValueError("truncated run value")
            out.extend(bytes((src[pos],)) * cnt)
            pos += 1
            continue
        raise ValueError(f"unknown chunk tag {tag:#x}")
    return bytes(out)
'''.strip() + "\n"

_RLE_PY_HARNESS = r"""
import candidate

assert candidate.encode(b"") == b""
assert candidate.decode(b"") == b""

all256 = bytes(range(256))
assert candidate.decode(candidate.encode(all256)) == all256

for rlen in (1, 2, 254, 255, 256, 257, 1000):
    buf = bytes((rlen & 0xFF,)) * rlen
    assert candidate.decode(candidate.encode(buf)) == buf

wire = bytes([0x00, 0x03, 0x00, 0xFF, 0x01, 0x01, 0x04, 0xAA, 0x01, 0xFF, 0x00])
wdec = candidate.decode(wire)
assert wdec == b"\x00\xff\x01" + b"\xaa" * 4 + b"\x00" * 255

for bad in (
    b"\x00",
    b"\x01",
    b"\x00\x00",
    b"\x01\x00A",
    b"\x02\x01A",
    b"\x01\x05",
    b"\x00\x05\x01\x02",
):
    try:
        candidate.decode(bad)
        raise AssertionError(f"should reject {bad!r}")
    except ValueError:
        pass

N = 50000
MASK64 = (1 << 64) - 1
mix = bytearray()
rng = 0x123456789ABCDEF0
blk = 0
while len(mix) < N:
    if blk % 2 == 0:
        rlen = min(N - len(mix), 80 + (blk * 73) % 450)
        mix.extend(bytes(((blk * 37) & 0xFF,)) * rlen)
    else:
        rlen = min(N - len(mix), 150 + (blk * 29) % 200)
        for _ in range(rlen):
            rng = (rng * 6364136223846793005 + 1442695040888963407) & MASK64
            mix.append(rng >> 56)
    blk += 1

raw = bytes(mix)
enc = candidate.encode(raw)
assert len(enc) < 30000
assert candidate.decode(enc) == raw
for cut in (enc[:-1], enc[:1]):
    try:
        candidate.decode(cut)
        raise AssertionError("truncated frame accepted")
    except ValueError:
        pass
print("OK")
""".strip() + "\n"


BATCH_HELDOUT2_TASKS: dict[str, InterfaceTaskSpec] = {
    "topo_dag_scheduler": InterfaceTaskSpec(
        task_id="topo_dag_scheduler",
        split="heldout",
        title="Lexicographically Smallest DAG Task Scheduler",
        ticket=(
            "Implement the deterministic DAG task scheduler declared below using Kahn's algorithm with a min-heap so "
            "ready tasks always run in smallest-ID-first order. Handle disconnected nodes and duplicate edges, and "
            "reject cycles, self-loops, or out-of-range task IDs cleanly."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "toposched.h", _TOPO_H, "test_main.c", _TOPO_C_HARNESS, _TOPO_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "toposched.hpp", _TOPO_HPP, "test_main.cpp", _TOPO_CPP_HARNESS, _TOPO_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _TOPO_RS_IFACE, "test_main.rs", _TOPO_RS_HARNESS, _TOPO_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _TOPO_GO_IFACE, "harness_main.go", _TOPO_GO_HARNESS, _TOPO_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _TOPO_PY_IFACE, "harness.py", _TOPO_PY_HARNESS, _TOPO_PY_REF),
        },
    ),
    "consistent_hash_ring": InterfaceTaskSpec(
        task_id="consistent_hash_ring",
        split="heldout",
        title="Consistent Hashing Ring with Virtual Nodes",
        ticket=(
            "Implement the consistent hash ring with virtual nodes declared below. Hash virtual nodes (node_id, vn) "
            "and lookups (key, 0x9E3779B9) using exact 64-bit word FNV-1a, routing to the clockwise successor on the "
            "sorted ring and handling empty rings and node churn cleanly."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "hashring.h", _CHR_H, "test_main.c", _CHR_C_HARNESS, _CHR_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "hashring.hpp", _CHR_HPP, "test_main.cpp", _CHR_CPP_HARNESS, _CHR_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _CHR_RS_IFACE, "test_main.rs", _CHR_RS_HARNESS, _CHR_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _CHR_GO_IFACE, "harness_main.go", _CHR_GO_HARNESS, _CHR_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _CHR_PY_IFACE, "harness.py", _CHR_PY_HARNESS, _CHR_PY_REF),
        },
    ),
    "rle_frame_codec": InterfaceTaskSpec(
        task_id="rle_frame_codec",
        split="heldout",
        title="Lossless Binary Run-Length / Literal Frame Codec",
        ticket=(
            "Implement the lossless binary run-length / literal frame codec declared below supporting arbitrary bytes "
            "0x00..0xFF, runs over 255 bytes, and empty inputs. Reject truncated or corrupted frames cleanly without "
            "undefined behavior or out-of-bounds memory access."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "rlecodec.h", _RLE_H, "test_main.c", _RLE_C_HARNESS, _RLE_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "rlecodec.hpp", _RLE_HPP, "test_main.cpp", _RLE_CPP_HARNESS, _RLE_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _RLE_RS_IFACE, "test_main.rs", _RLE_RS_HARNESS, _RLE_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _RLE_GO_IFACE, "harness_main.go", _RLE_GO_HARNESS, _RLE_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _RLE_PY_IFACE, "harness.py", _RLE_PY_HARNESS, _RLE_PY_REF),
        },
    ),
}


def register_batch_heldout2_tasks() -> None:
    INTERFACE_CATALOG.update(BATCH_HELDOUT2_TASKS)


register_batch_heldout2_tasks()

__all__ = ["BATCH_HELDOUT2_TASKS", "register_batch_heldout2_tasks"]

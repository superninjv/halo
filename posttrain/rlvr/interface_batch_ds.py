"""Train Batch DS: Multi-Language Data-Structure Library Interface Tasks (C, C++, Rust, Go, Python).

Three train data-structure modules (x 5 languages = 15 cells):
1. ``min_heap_indexed``: Indexed 64-bit Binary Min-Heap with O(log N) push/pop_min/update/decrease_key,
2. ``disjoint_set_rollback``: Rollback Disjoint Set Union (union-by-size without path compression),
3. ``trie_prefix_counter``: Lowercase ASCII Prefix Counter Trie with node reclamation on erase.
"""

from __future__ import annotations

from .interface_tasks import INTERFACE_CATALOG, InterfaceTaskSpec, LangInterfaceBundle

# ===========================================================================
# Train Module DS-1: min_heap_indexed — Indexed 64-bit Binary Min-Heap
# ===========================================================================

_IHEAP_H = r"""
#ifndef IHEAP_H
#define IHEAP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct IndexedHeap IndexedHeap;

IndexedHeap *iheap_create(void);
void iheap_destroy(IndexedHeap *h);
size_t iheap_len(const IndexedHeap *h);
/* Insert (id, prio) in O(log N); return false if id already exists or alloc fails. */
bool iheap_push(IndexedHeap *h, int64_t id, int64_t prio);
/* Update existing id to new_prio in O(log N); return false if id is absent. */
bool iheap_update(IndexedHeap *h, int64_t id, int64_t new_prio);
/* Lower existing id's priority iff new_prio < current; return false if absent or not smaller. */
bool iheap_decrease_key(IndexedHeap *h, int64_t id, int64_t new_prio);
/* Peek min ordered by (prio, id) ascending without removing; return false if empty. */
bool iheap_peek_min(const IndexedHeap *h, int64_t *out_id, int64_t *out_prio);
/* Pop min ordered by (prio, id) ascending in O(log N); return false if empty. */
bool iheap_pop_min(IndexedHeap *h, int64_t *out_id, int64_t *out_prio);

#endif
""".strip() + "\n"

_IHEAP_C_REF = r"""
#include "iheap.h"

#include <stdlib.h>

typedef struct {
    int64_t id;
    int64_t prio;
} HeapEntry;

typedef struct {
    int64_t id;
    size_t pos;
    uint8_t state; /* 0 = empty, 1 = occupied, 2 = tombstone */
} MapSlot;

struct IndexedHeap {
    HeapEntry *heap;
    size_t len;
    size_t cap;
    MapSlot *slots;
    size_t map_cap;
    size_t map_used;
    size_t map_tombs;
};

/**
 * Computes: 64-bit mix hash mapped to a power-of-two slot mask.
 * Takes: 64-bit key id and bitmask mask.
 * Assumes: mask + 1 is a power of two.
 * Returns: bucket index in [0, mask].
 */
static size_t hash_id(int64_t id, size_t mask) {
    uint64_t x = (uint64_t)id;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (size_t)x & mask;
}

/**
 * Computes: strict ordering predicate on (prio, id) ascending without subtraction overflow.
 * Takes: two HeapEntry values a and b.
 * Assumes: arbitrary 64-bit signed priorities and ids.
 * Returns: true iff a precedes b in min-heap order.
 */
static bool entry_less(HeapEntry a, HeapEntry b) {
    return a.prio < b.prio || (a.prio == b.prio && a.id < b.id);
}

/**
 * Computes: locates slot pointer for an existing id in the open-addressing map.
 * Takes: const heap h and 64-bit id.
 * Assumes: h and h->slots are valid with at least one empty slot.
 * Returns: pointer to occupied MapSlot or NULL if absent.
 */
static MapSlot *map_find(const IndexedHeap *h, int64_t id) {
    size_t mask = h->map_cap - 1;
    size_t idx = hash_id(id, mask);
    while (h->slots[idx].state != 0) {
        if (h->slots[idx].state == 1 && h->slots[idx].id == id) {
            return &h->slots[idx];
        }
        idx = (idx + 1) & mask;
    }
    return NULL;
}

/**
 * Computes: reallocates and rehashes the ID-to-position table to new_cap.
 * Takes: heap h and power-of-two new_cap.
 * Assumes: new_cap > h->map_used.
 * Returns: true on success, false on allocation failure.
 */
static bool map_rehash(IndexedHeap *h, size_t new_cap) {
    MapSlot *ns = (MapSlot *)calloc(new_cap, sizeof(MapSlot));
    if (!ns) return false;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < h->map_cap; i++) {
        if (h->slots[i].state != 1) continue;
        size_t idx = hash_id(h->slots[i].id, mask);
        while (ns[idx].state == 1) idx = (idx + 1) & mask;
        ns[idx] = h->slots[i];
    }
    free(h->slots);
    h->slots = ns;
    h->map_cap = new_cap;
    h->map_tombs = 0;
    return true;
}

/**
 * Computes: inserts or updates id -> pos in the open-addressing table.
 * Takes: heap h, 64-bit id, and heap array index pos.
 * Assumes: h is initialized.
 * Returns: true on success, false on allocation failure.
 */
static bool map_set(IndexedHeap *h, int64_t id, size_t pos) {
    if ((h->map_used + h->map_tombs + 1) * 2 >= h->map_cap) {
        size_t next_cap = (h->map_used * 4 >= h->map_cap) ? (h->map_cap * 2) : h->map_cap;
        if (!map_rehash(h, next_cap)) return false;
    }
    size_t mask = h->map_cap - 1;
    size_t idx = hash_id(id, mask);
    MapSlot *tomb = NULL;
    while (h->slots[idx].state != 0) {
        if (h->slots[idx].state == 1 && h->slots[idx].id == id) {
            h->slots[idx].pos = pos;
            return true;
        }
        if (h->slots[idx].state == 2 && !tomb) tomb = &h->slots[idx];
        idx = (idx + 1) & mask;
    }
    MapSlot *dst = tomb ? tomb : &h->slots[idx];
    if (tomb) h->map_tombs--;
    dst->id = id;
    dst->pos = pos;
    dst->state = 1;
    h->map_used++;
    return true;
}

/**
 * Computes: swaps two heap nodes and updates their indexed positions.
 * Takes: heap h and valid heap indices i and j.
 * Assumes: i < h->len and j < h->len.
 * Returns: void.
 */
static void heap_swap(IndexedHeap *h, size_t i, size_t j) {
    if (i == j) return;
    HeapEntry tmp = h->heap[i];
    h->heap[i] = h->heap[j];
    h->heap[j] = tmp;
    MapSlot *si = map_find(h, h->heap[i].id);
    MapSlot *sj = map_find(h, h->heap[j].id);
    if (si) si->pos = i;
    if (sj) sj->pos = j;
}

/**
 * Computes: restores min-heap order upward from index i.
 * Takes: heap h and starting index i.
 * Assumes: i < h->len.
 * Returns: void.
 */
static void sift_up(IndexedHeap *h, size_t i) {
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (!entry_less(h->heap[i], h->heap[p])) break;
        heap_swap(h, i, p);
        i = p;
    }
}

/**
 * Computes: restores min-heap order downward from index i.
 * Takes: heap h and starting index i.
 * Assumes: i < h->len.
 * Returns: void.
 */
static void sift_down(IndexedHeap *h, size_t i) {
    for (;;) {
        size_t left = 2 * i + 1;
        size_t right = left + 1;
        size_t best = i;
        if (left < h->len && entry_less(h->heap[left], h->heap[best])) best = left;
        if (right < h->len && entry_less(h->heap[right], h->heap[best])) best = right;
        if (best == i) break;
        heap_swap(h, i, best);
        i = best;
    }
}

/**
 * Computes: allocates an empty indexed binary min-heap.
 * Takes: void.
 * Assumes: heap memory available.
 * Returns: pointer to IndexedHeap or NULL on allocation failure.
 */
IndexedHeap *iheap_create(void) {
    IndexedHeap *h = (IndexedHeap *)calloc(1, sizeof(IndexedHeap));
    if (!h) return NULL;
    h->cap = 16;
    h->map_cap = 32;
    h->heap = (HeapEntry *)calloc(h->cap, sizeof(HeapEntry));
    h->slots = (MapSlot *)calloc(h->map_cap, sizeof(MapSlot));
    if (!h->heap || !h->slots) {
        free(h->heap);
        free(h->slots);
        free(h);
        return NULL;
    }
    return h;
}

/**
 * Computes: releases all memory held by the indexed heap.
 * Takes: heap pointer h.
 * Assumes: h is valid or NULL.
 * Returns: void.
 */
void iheap_destroy(IndexedHeap *h) {
    if (!h) return;
    free(h->heap);
    free(h->slots);
    free(h);
}

/**
 * Computes: returns current number of elements in the heap.
 * Takes: const heap pointer h.
 * Assumes: h may be NULL.
 * Returns: element count, or 0 if NULL.
 */
size_t iheap_len(const IndexedHeap *h) {
    return h ? h->len : 0;
}

/**
 * Computes: inserts a new (id, prio) entry in O(log N).
 * Takes: heap h, 64-bit id, and 64-bit priority prio.
 * Assumes: h is initialized.
 * Returns: true if inserted, false if duplicate id or allocation fails.
 */
bool iheap_push(IndexedHeap *h, int64_t id, int64_t prio) {
    if (!h || map_find(h, id) != NULL) return false;
    if (h->len == h->cap) {
        size_t ncap = h->cap * 2;
        HeapEntry *nh = (HeapEntry *)realloc(h->heap, ncap * sizeof(HeapEntry));
        if (!nh) return false;
        h->heap = nh;
        h->cap = ncap;
    }
    size_t pos = h->len;
    if (!map_set(h, id, pos)) return false;
    h->heap[pos].id = id;
    h->heap[pos].prio = prio;
    h->len++;
    sift_up(h, pos);
    return true;
}

/**
 * Computes: updates priority of an existing id in O(log N).
 * Takes: heap h, 64-bit id, and new_prio.
 * Assumes: h is initialized.
 * Returns: true if id was present and updated, false otherwise.
 */
bool iheap_update(IndexedHeap *h, int64_t id, int64_t new_prio) {
    if (!h) return false;
    MapSlot *s = map_find(h, id);
    if (!s) return false;
    size_t pos = s->pos;
    int64_t old_prio = h->heap[pos].prio;
    h->heap[pos].prio = new_prio;
    if (new_prio < old_prio) sift_up(h, pos);
    else if (new_prio > old_prio) sift_down(h, pos);
    return true;
}

/**
 * Computes: lowers an existing id's priority iff new_prio < current priority.
 * Takes: heap h, 64-bit id, and new_prio.
 * Assumes: h is initialized.
 * Returns: true if decreased, false if absent or not strictly smaller.
 */
bool iheap_decrease_key(IndexedHeap *h, int64_t id, int64_t new_prio) {
    if (!h) return false;
    MapSlot *s = map_find(h, id);
    if (!s || new_prio >= h->heap[s->pos].prio) return false;
    h->heap[s->pos].prio = new_prio;
    sift_up(h, s->pos);
    return true;
}

/**
 * Computes: inspects minimum (prio, id) entry without removing it.
 * Takes: const heap h, optional out_id and out_prio pointers.
 * Assumes: h is initialized.
 * Returns: true if non-empty, false otherwise.
 */
bool iheap_peek_min(const IndexedHeap *h, int64_t *out_id, int64_t *out_prio) {
    if (!h || h->len == 0) return false;
    if (out_id) *out_id = h->heap[0].id;
    if (out_prio) *out_prio = h->heap[0].prio;
    return true;
}

/**
 * Computes: removes and returns minimum (prio, id) entry in O(log N).
 * Takes: heap h, optional out_id and out_prio pointers.
 * Assumes: h is initialized.
 * Returns: true if an entry was popped, false if empty.
 */
bool iheap_pop_min(IndexedHeap *h, int64_t *out_id, int64_t *out_prio) {
    if (!h || h->len == 0) return false;
    HeapEntry top = h->heap[0];
    if (out_id) *out_id = top.id;
    if (out_prio) *out_prio = top.prio;
    size_t last = h->len - 1;
    if (last > 0) heap_swap(h, 0, last);
    MapSlot *s = map_find(h, top.id);
    if (s) {
        s->state = 2;
        h->map_used--;
        h->map_tombs++;
    }
    h->len--;
    if (h->len > 0) sift_down(h, 0);
    return true;
}
""".strip() + "\n"

_IHEAP_C_HARNESS = r"""
#include "iheap.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    IndexedHeap *h = iheap_create();
    assert(h != NULL && iheap_len(h) == 0);
    int64_t id = 0, pr = 0;
    assert(!iheap_peek_min(h, &id, &pr));
    assert(!iheap_pop_min(h, &id, &pr));
    assert(!iheap_update(h, 1, 10));
    assert(!iheap_decrease_key(h, 1, 10));

    assert(iheap_push(h, 100, 5000000000LL));
    assert(iheap_push(h, 200, -5000000000LL));
    assert(iheap_push(h, -300, 5000000000LL));
    assert(iheap_push(h, 50, 5000000000LL));
    assert(!iheap_push(h, 100, 1));
    assert(iheap_len(h) == 4);
    assert(!iheap_update(h, 999, 1));
    assert(!iheap_decrease_key(h, 999, 1));
    assert(!iheap_decrease_key(h, 100, 5000000000LL));
    assert(!iheap_decrease_key(h, 100, 6000000000LL));
    assert(iheap_decrease_key(h, 100, -6000000000LL));
    assert(iheap_peek_min(h, &id, &pr) && id == 100 && pr == -6000000000LL);
    assert(iheap_update(h, 100, 9000000000LL));
    assert(iheap_peek_min(h, &id, &pr) && id == 200 && pr == -5000000000LL);

    assert(iheap_push(h, 7, INT64_MAX));
    assert(iheap_push(h, 8, INT64_MIN));
    assert(iheap_pop_min(h, &id, &pr) && id == 8 && pr == INT64_MIN);
    assert(iheap_pop_min(h, &id, &pr) && id == 200 && pr == -5000000000LL);
    assert(iheap_pop_min(h, &id, &pr) && id == -300 && pr == 5000000000LL);
    assert(iheap_pop_min(h, &id, &pr) && id == 50 && pr == 5000000000LL);
    assert(iheap_pop_min(h, &id, &pr) && id == 100 && pr == 9000000000LL);
    assert(iheap_pop_min(h, &id, &pr) && id == 7 && pr == INT64_MAX);
    assert(iheap_len(h) == 0 && !iheap_pop_min(h, &id, &pr));
    assert(iheap_push(h, 200, 42) && iheap_pop_min(h, &id, &pr) && id == 200 && pr == 42);
    iheap_destroy(h);

    /* 26k-op stress test with exact ground-truth priority tracking */
    const int N_INIT = 6000;
    const int N_EXTRA = 3000;
    const int N_TOT = N_INIT + N_EXTRA;
    int64_t *exp_p = (int64_t *)calloc((size_t)N_TOT, sizeof(int64_t));
    unsigned char *alive = (unsigned char *)calloc((size_t)N_TOT, 1);
    IndexedHeap *big = iheap_create();
    for (int i = 0; i < N_INIT; i++) {
        int64_t p = ((int64_t)i * 2654435761LL % 1000003LL) * 10000000000LL - 5000000000000000LL;
        assert(iheap_push(big, i, p));
        exp_p[i] = p;
        alive[i] = 1;
    }
    assert(!iheap_push(big, 0, 0) && !iheap_push(big, N_INIT - 1, 0));
    for (int k = 0; k < 8000; k++) {
        int idx = (k * 40503) % N_INIT;
        if (k % 3 == 0) {
            int64_t np = exp_p[idx] - (int64_t)(k + 1) * 1000000000LL;
            assert(iheap_decrease_key(big, idx, np));
            exp_p[idx] = np;
        } else if (k % 3 == 1) {
            assert(!iheap_decrease_key(big, idx, exp_p[idx] + 1));
            int64_t np = exp_p[idx] + (int64_t)(k + 1) * 500000000LL;
            assert(iheap_update(big, idx, np));
            exp_p[idx] = np;
        } else {
            int64_t np = ((int64_t)k * 1000003LL % 500009LL) * 10000000000LL - 2500000000000000LL;
            assert(iheap_update(big, idx, np));
            exp_p[idx] = np;
        }
    }
    for (int k = 0; k < N_EXTRA; k++) {
        assert(iheap_pop_min(big, &id, &pr));
        assert(id >= 0 && id < N_TOT && alive[id] && exp_p[id] == pr);
        alive[id] = 0;
        assert(!iheap_update(big, id, 0));
        int nid = N_INIT + k;
        int64_t np = ((int64_t)nid * 1000003LL % 700001LL) * 10000000000LL - 3000000000000000LL;
        assert(iheap_push(big, nid, np));
        exp_p[nid] = np;
        alive[nid] = 1;
    }
    assert(iheap_len(big) == (size_t)N_INIT);
    int64_t prev_p = INT64_MIN, prev_id = INT64_MIN;
    int popped = 0;
    while (iheap_pop_min(big, &id, &pr)) {
        assert(id >= 0 && id < N_TOT && alive[id] && exp_p[id] == pr);
        if (popped > 0) {
            assert(pr > prev_p || (pr == prev_p && id > prev_id));
        }
        prev_p = pr;
        prev_id = id;
        alive[id] = 0;
        popped++;
    }
    assert(popped == N_INIT && iheap_len(big) == 0);
    for (int i = 0; i < N_TOT; i++) assert(!alive[i]);
    free(exp_p);
    free(alive);
    iheap_destroy(big);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_IHEAP_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

struct HeapItem {
    std::int64_t id;
    std::int64_t prio;
};

class IndexedMinHeap {
public:
    IndexedMinHeap();
    ~IndexedMinHeap();
    IndexedMinHeap(const IndexedMinHeap &) = delete;
    IndexedMinHeap &operator=(const IndexedMinHeap &) = delete;

    std::size_t len() const noexcept;
    /* Insert (id, prio) in O(log N); return false if id already present. */
    bool push(std::int64_t id, std::int64_t prio);
    /* Update existing id to new_prio in O(log N); return false if absent. */
    bool update(std::int64_t id, std::int64_t new_prio);
    /* Lower priority iff id exists and new_prio < current; else false. */
    bool decrease_key(std::int64_t id, std::int64_t new_prio);
    /* Peek min ordered by (prio, id) ascending. */
    std::optional<HeapItem> peek_min() const noexcept;
    /* Pop min ordered by (prio, id) ascending. */
    std::optional<HeapItem> pop_min();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
""".strip() + "\n"

_IHEAP_CPP_REF = r"""
#include "iheap.hpp"

#include <unordered_map>
#include <utility>
#include <vector>

struct IndexedMinHeap::Impl {
    std::vector<HeapItem> heap;
    std::unordered_map<std::int64_t, std::size_t> pos;
};

namespace {

/**
 * Computes: strict ordering on (prio, id) ascending without overflow.
 * Takes: HeapItem a and b.
 * Assumes: valid 64-bit signed fields.
 * Returns: true iff a precedes b.
 */
bool item_less(const HeapItem &a, const HeapItem &b) noexcept {
    return a.prio < b.prio || (a.prio == b.prio && a.id < b.id);
}

/**
 * Computes: swaps two entries in heap and updates position index.
 * Takes: heap vector, pos map, indices i and j.
 * Assumes: i and j are in bounds.
 * Returns: void.
 */
void swap_at(
    std::vector<HeapItem> &heap,
    std::unordered_map<std::int64_t, std::size_t> &pos,
    std::size_t i,
    std::size_t j
) {
    if (i == j) return;
    std::swap(heap[i], heap[j]);
    pos[heap[i].id] = i;
    pos[heap[j].id] = j;
}

/**
 * Computes: restores heap invariant upward from index i.
 * Takes: heap vector, pos map, starting index i.
 * Assumes: i < heap.size().
 * Returns: void.
 */
void sift_up(
    std::vector<HeapItem> &heap,
    std::unordered_map<std::int64_t, std::size_t> &pos,
    std::size_t i
) {
    while (i > 0) {
        const std::size_t p = (i - 1) / 2;
        if (!item_less(heap[i], heap[p])) break;
        swap_at(heap, pos, i, p);
        i = p;
    }
}

/**
 * Computes: restores heap invariant downward from index i.
 * Takes: heap vector, pos map, starting index i.
 * Assumes: i < heap.size().
 * Returns: void.
 */
void sift_down(
    std::vector<HeapItem> &heap,
    std::unordered_map<std::int64_t, std::size_t> &pos,
    std::size_t i
) {
    const std::size_t n = heap.size();
    for (;;) {
        const std::size_t left = 2 * i + 1;
        const std::size_t right = left + 1;
        std::size_t best = i;
        if (left < n && item_less(heap[left], heap[best])) best = left;
        if (right < n && item_less(heap[right], heap[best])) best = right;
        if (best == i) break;
        swap_at(heap, pos, i, best);
        i = best;
    }
}

}  // namespace

/**
 * Computes: constructs an empty indexed binary min-heap.
 * Takes: none.
 * Assumes: memory available.
 * Returns: initialized IndexedMinHeap.
 */
IndexedMinHeap::IndexedMinHeap() : impl_(std::make_unique<Impl>()) {}

/**
 * Computes: destroys the indexed binary min-heap and releases storage.
 * Takes: none.
 * Assumes: valid instance.
 * Returns: void.
 */
IndexedMinHeap::~IndexedMinHeap() = default;

/**
 * Computes: returns current number of elements in the heap.
 * Takes: none.
 * Assumes: valid instance.
 * Returns: element count.
 */
std::size_t IndexedMinHeap::len() const noexcept {
    return impl_->heap.size();
}

/**
 * Computes: inserts (id, prio) in O(log N) if id is absent.
 * Takes: 64-bit id and prio.
 * Assumes: valid instance.
 * Returns: true if inserted, false if id already exists.
 */
bool IndexedMinHeap::push(std::int64_t id, std::int64_t prio) {
    if (impl_->pos.find(id) != impl_->pos.end()) return false;
    const std::size_t idx = impl_->heap.size();
    impl_->heap.push_back(HeapItem{id, prio});
    impl_->pos.emplace(id, idx);
    sift_up(impl_->heap, impl_->pos, idx);
    return true;
}

/**
 * Computes: updates existing id's priority in O(log N).
 * Takes: 64-bit id and new_prio.
 * Assumes: valid instance.
 * Returns: true if id exists, false otherwise.
 */
bool IndexedMinHeap::update(std::int64_t id, std::int64_t new_prio) {
    auto it = impl_->pos.find(id);
    if (it == impl_->pos.end()) return false;
    const std::size_t idx = it->second;
    const std::int64_t old_prio = impl_->heap[idx].prio;
    impl_->heap[idx].prio = new_prio;
    if (new_prio < old_prio) sift_up(impl_->heap, impl_->pos, idx);
    else if (new_prio > old_prio) sift_down(impl_->heap, impl_->pos, idx);
    return true;
}

/**
 * Computes: lowers priority of existing id iff new_prio < current.
 * Takes: 64-bit id and new_prio.
 * Assumes: valid instance.
 * Returns: true if decreased, false if absent or not smaller.
 */
bool IndexedMinHeap::decrease_key(std::int64_t id, std::int64_t new_prio) {
    auto it = impl_->pos.find(id);
    if (it == impl_->pos.end()) return false;
    const std::size_t idx = it->second;
    if (new_prio >= impl_->heap[idx].prio) return false;
    impl_->heap[idx].prio = new_prio;
    sift_up(impl_->heap, impl_->pos, idx);
    return true;
}

/**
 * Computes: peeks minimum (prio, id) entry without removing it.
 * Takes: none.
 * Assumes: valid instance.
 * Returns: optional HeapItem.
 */
std::optional<HeapItem> IndexedMinHeap::peek_min() const noexcept {
    if (impl_->heap.empty()) return std::nullopt;
    return impl_->heap.front();
}

/**
 * Computes: removes and returns minimum (prio, id) entry in O(log N).
 * Takes: none.
 * Assumes: valid instance.
 * Returns: optional HeapItem.
 */
std::optional<HeapItem> IndexedMinHeap::pop_min() {
    if (impl_->heap.empty()) return std::nullopt;
    const HeapItem top = impl_->heap.front();
    const std::size_t last = impl_->heap.size() - 1;
    if (last > 0) swap_at(impl_->heap, impl_->pos, 0, last);
    impl_->pos.erase(top.id);
    impl_->heap.pop_back();
    if (!impl_->heap.empty()) sift_down(impl_->heap, impl_->pos, 0);
    return top;
}
""".strip() + "\n"

_IHEAP_CPP_HARNESS = r"""
#include "iheap.hpp"
#include <cassert>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    IndexedMinHeap h;
    assert(h.len() == 0 && !h.peek_min() && !h.pop_min());
    assert(!h.update(1, 10) && !h.decrease_key(1, 10));

    assert(h.push(100, 5000000000LL));
    assert(h.push(200, -5000000000LL));
    assert(h.push(-300, 5000000000LL));
    assert(h.push(50, 5000000000LL));
    assert(!h.push(100, 1) && h.len() == 4);
    assert(!h.update(999, 1) && !h.decrease_key(999, 1));
    assert(!h.decrease_key(100, 5000000000LL) && !h.decrease_key(100, 6000000000LL));
    assert(h.decrease_key(100, -6000000000LL));
    auto pk = h.peek_min();
    assert(pk && pk->id == 100 && pk->prio == -6000000000LL);
    assert(h.update(100, 9000000000LL));
    pk = h.peek_min();
    assert(pk && pk->id == 200 && pk->prio == -5000000000LL);

    const auto kMin = std::numeric_limits<std::int64_t>::min();
    const auto kMax = std::numeric_limits<std::int64_t>::max();
    assert(h.push(7, kMax) && h.push(8, kMin));
    auto p1 = h.pop_min(); assert(p1 && p1->id == 8 && p1->prio == kMin);
    auto p2 = h.pop_min(); assert(p2 && p2->id == 200 && p2->prio == -5000000000LL);
    auto p3 = h.pop_min(); assert(p3 && p3->id == -300 && p3->prio == 5000000000LL);
    auto p4 = h.pop_min(); assert(p4 && p4->id == 50 && p4->prio == 5000000000LL);
    auto p5 = h.pop_min(); assert(p5 && p5->id == 100 && p5->prio == 9000000000LL);
    auto p6 = h.pop_min(); assert(p6 && p6->id == 7 && p6->prio == kMax);
    assert(h.len() == 0 && !h.pop_min());
    assert(h.push(200, 42));
    auto p7 = h.pop_min(); assert(p7 && p7->id == 200 && p7->prio == 42);

    const int kInit = 6000, kExtra = 3000, kTot = kInit + kExtra;
    std::vector<std::int64_t> exp_p(kTot, 0);
    std::vector<bool> alive(kTot, false);
    IndexedMinHeap big;
    for (int i = 0; i < kInit; ++i) {
        std::int64_t p = (static_cast<std::int64_t>(i) * 2654435761LL % 1000003LL) * 10000000000LL - 5000000000000000LL;
        assert(big.push(i, p));
        exp_p[i] = p;
        alive[i] = true;
    }
    assert(!big.push(0, 0) && !big.push(kInit - 1, 0));
    for (int k = 0; k < 8000; ++k) {
        int idx = (k * 40503) % kInit;
        if (k % 3 == 0) {
            std::int64_t np = exp_p[idx] - static_cast<std::int64_t>(k + 1) * 1000000000LL;
            assert(big.decrease_key(idx, np));
            exp_p[idx] = np;
        } else if (k % 3 == 1) {
            assert(!big.decrease_key(idx, exp_p[idx] + 1));
            std::int64_t np = exp_p[idx] + static_cast<std::int64_t>(k + 1) * 500000000LL;
            assert(big.update(idx, np));
            exp_p[idx] = np;
        } else {
            std::int64_t np = (static_cast<std::int64_t>(k) * 1000003LL % 500009LL) * 10000000000LL - 2500000000000000LL;
            assert(big.update(idx, np));
            exp_p[idx] = np;
        }
    }
    for (int k = 0; k < kExtra; ++k) {
        auto item = big.pop_min();
        assert(item && item->id >= 0 && item->id < kTot && alive[item->id] && exp_p[item->id] == item->prio);
        alive[item->id] = false;
        assert(!big.update(item->id, 0));
        int nid = kInit + k;
        std::int64_t np = (static_cast<std::int64_t>(nid) * 1000003LL % 700001LL) * 10000000000LL - 3000000000000000LL;
        assert(big.push(nid, np));
        exp_p[nid] = np;
        alive[nid] = true;
    }
    assert(big.len() == static_cast<std::size_t>(kInit));
    std::int64_t prev_p = kMin, prev_id = kMin;
    int popped = 0;
    while (auto item = big.pop_min()) {
        assert(item->id >= 0 && item->id < kTot && alive[item->id] && exp_p[item->id] == item->prio);
        if (popped > 0) assert(item->prio > prev_p || (item->prio == prev_p && item->id > prev_id));
        prev_p = item->prio;
        prev_id = item->id;
        alive[item->id] = false;
        ++popped;
    }
    assert(popped == kInit && big.len() == 0);
    for (int i = 0; i < kTot; ++i) assert(!alive[i]);
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_IHEAP_RS_IFACE = r"""
pub struct IndexedMinHeap { /* private fields */ }

impl IndexedMinHeap {
    pub fn new() -> Self;
    pub fn len(&self) -> usize;
    /// Insert (id, prio) in O(log N); return false if id already exists.
    pub fn push(&mut self, id: i64, prio: i64) -> bool;
    /// Update existing id's priority to new_prio; return false if absent.
    pub fn update(&mut self, id: i64, new_prio: i64) -> bool;
    /// Lower existing id's priority iff new_prio < current; else false.
    pub fn decrease_key(&mut self, id: i64, new_prio: i64) -> bool;
    /// Peek min (id, prio) ordered by (prio, id) ascending.
    pub fn peek_min(&self) -> Option<(i64, i64)>;
    /// Pop min (id, prio) ordered by (prio, id) ascending.
    pub fn pop_min(&mut self) -> Option<(i64, i64)>;
}
""".strip() + "\n"

_IHEAP_RS_REF = r"""
use std::collections::HashMap;

pub struct IndexedMinHeap {
    heap: Vec<(i64, i64)>,
    pos: HashMap<i64, usize>,
}

/// Computes: strict ordering on (prio, id) ascending.
/// Takes: two (id, prio) tuples a and b.
/// Assumes: arbitrary 64-bit signed values.
/// Returns: true iff a precedes b.
fn entry_less(a: (i64, i64), b: (i64, i64)) -> bool {
    (a.1, a.0) < (b.1, b.0)
}

/// Computes: swaps two entries and updates their index positions.
/// Takes: mutable heap vec, mutable pos map, indices i and j.
/// Assumes: i and j are in bounds.
/// Returns: ().
fn swap_at(heap: &mut [(i64, i64)], pos: &mut HashMap<i64, usize>, i: usize, j: usize) {
    if i == j {
        return;
    }
    heap.swap(i, j);
    pos.insert(heap[i].0, i);
    pos.insert(heap[j].0, j);
}

/// Computes: restores min-heap invariant upward from i.
/// Takes: mutable heap slice, pos map, starting index i.
/// Assumes: i < heap.len().
/// Returns: ().
fn sift_up(heap: &mut [(i64, i64)], pos: &mut HashMap<i64, usize>, mut i: usize) {
    while i > 0 {
        let p = (i - 1) / 2;
        if !entry_less(heap[i], heap[p]) {
            break;
        }
        swap_at(heap, pos, i, p);
        i = p;
    }
}

/// Computes: restores min-heap invariant downward from i.
/// Takes: mutable heap slice, pos map, starting index i.
/// Assumes: i < heap.len().
/// Returns: ().
fn sift_down(heap: &mut [(i64, i64)], pos: &mut HashMap<i64, usize>, mut i: usize) {
    let n = heap.len();
    loop {
        let left = 2 * i + 1;
        let right = left + 1;
        let mut best = i;
        if left < n && entry_less(heap[left], heap[best]) {
            best = left;
        }
        if right < n && entry_less(heap[right], heap[best]) {
            best = right;
        }
        if best == i {
            break;
        }
        swap_at(heap, pos, i, best);
        i = best;
    }
}

impl IndexedMinHeap {
    /// Computes: constructs an empty indexed binary min-heap.
    /// Takes: none.
    /// Assumes: none.
    /// Returns: empty IndexedMinHeap.
    pub fn new() -> Self {
        Self {
            heap: Vec::new(),
            pos: HashMap::new(),
        }
    }

    /// Computes: returns current number of stored elements.
    /// Takes: shared reference to self.
    /// Assumes: valid heap.
    /// Returns: element count.
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    /// Computes: inserts (id, prio) in O(log N) if id is absent.
    /// Takes: 64-bit id and priority prio.
    /// Assumes: valid heap.
    /// Returns: true if inserted, false if duplicate id.
    pub fn push(&mut self, id: i64, prio: i64) -> bool {
        if self.pos.contains_key(&id) {
            return false;
        }
        let idx = self.heap.len();
        self.heap.push((id, prio));
        self.pos.insert(id, idx);
        sift_up(&mut self.heap, &mut self.pos, idx);
        true
    }

    /// Computes: updates existing id's priority in O(log N).
    /// Takes: 64-bit id and new_prio.
    /// Assumes: valid heap.
    /// Returns: true if id was present, false otherwise.
    pub fn update(&mut self, id: i64, new_prio: i64) -> bool {
        let Some(&idx) = self.pos.get(&id) else {
            return false;
        };
        let old_prio = self.heap[idx].1;
        self.heap[idx].1 = new_prio;
        if new_prio < old_prio {
            sift_up(&mut self.heap, &mut self.pos, idx);
        } else if new_prio > old_prio {
            sift_down(&mut self.heap, &mut self.pos, idx);
        }
        true
    }

    /// Computes: lowers existing id's priority iff new_prio < current.
    /// Takes: 64-bit id and new_prio.
    /// Assumes: valid heap.
    /// Returns: true if decreased, false if absent or not smaller.
    pub fn decrease_key(&mut self, id: i64, new_prio: i64) -> bool {
        let Some(&idx) = self.pos.get(&id) else {
            return false;
        };
        if new_prio >= self.heap[idx].1 {
            return false;
        }
        self.heap[idx].1 = new_prio;
        sift_up(&mut self.heap, &mut self.pos, idx);
        true
    }

    /// Computes: peeks minimum (id, prio) without removing it.
    /// Takes: shared reference to self.
    /// Assumes: valid heap.
    /// Returns: Option<(id, prio)>.
    pub fn peek_min(&self) -> Option<(i64, i64)> {
        self.heap.first().copied()
    }

    /// Computes: removes and returns minimum (id, prio) in O(log N).
    /// Takes: mutable reference to self.
    /// Assumes: valid heap.
    /// Returns: Option<(id, prio)>.
    pub fn pop_min(&mut self) -> Option<(i64, i64)> {
        if self.heap.is_empty() {
            return None;
        }
        let top = self.heap[0];
        let last = self.heap.len() - 1;
        if last > 0 {
            swap_at(&mut self.heap, &mut self.pos, 0, last);
        }
        self.pos.remove(&top.0);
        self.heap.pop();
        if !self.heap.is_empty() {
            sift_down(&mut self.heap, &mut self.pos, 0);
        }
        Some(top)
    }
}
""".strip() + "\n"

_IHEAP_RS_HARNESS = r"""
mod candidate;
use candidate::IndexedMinHeap;

fn main() {
    let mut h = IndexedMinHeap::new();
    assert_eq!(h.len(), 0);
    assert_eq!(h.peek_min(), None);
    assert_eq!(h.pop_min(), None);
    assert!(!h.update(1, 10));
    assert!(!h.decrease_key(1, 10));

    assert!(h.push(100, 5_000_000_000));
    assert!(h.push(200, -5_000_000_000));
    assert!(h.push(-300, 5_000_000_000));
    assert!(h.push(50, 5_000_000_000));
    assert!(!h.push(100, 1));
    assert_eq!(h.len(), 4);
    assert!(!h.update(999, 1));
    assert!(!h.decrease_key(999, 1));
    assert!(!h.decrease_key(100, 5_000_000_000));
    assert!(!h.decrease_key(100, 6_000_000_000));
    assert!(h.decrease_key(100, -6_000_000_000));
    assert_eq!(h.peek_min(), Some((100, -6_000_000_000)));
    assert!(h.update(100, 9_000_000_000));
    assert_eq!(h.peek_min(), Some((200, -5_000_000_000)));

    assert!(h.push(7, i64::MAX));
    assert!(h.push(8, i64::MIN));
    assert_eq!(h.pop_min(), Some((8, i64::MIN)));
    assert_eq!(h.pop_min(), Some((200, -5_000_000_000)));
    assert_eq!(h.pop_min(), Some((-300, 5_000_000_000)));
    assert_eq!(h.pop_min(), Some((50, 5_000_000_000)));
    assert_eq!(h.pop_min(), Some((100, 9_000_000_000)));
    assert_eq!(h.pop_min(), Some((7, i64::MAX)));
    assert_eq!(h.len(), 0);
    assert_eq!(h.pop_min(), None);
    assert!(h.push(200, 42));
    assert_eq!(h.pop_min(), Some((200, 42)));

    const N_INIT: usize = 6000;
    const N_EXTRA: usize = 3000;
    const N_TOT: usize = N_INIT + N_EXTRA;
    let mut exp_p = vec![0i64; N_TOT];
    let mut alive = vec![false; N_TOT];
    let mut big = IndexedMinHeap::new();
    for i in 0..N_INIT {
        let p = ((i as i64) * 2_654_435_761 % 1_000_003) * 10_000_000_000 - 5_000_000_000_000_000;
        assert!(big.push(i as i64, p));
        exp_p[i] = p;
        alive[i] = true;
    }
    assert!(!big.push(0, 0) && !big.push((N_INIT - 1) as i64, 0));
    for k in 0..8000usize {
        let idx = (k * 40503) % N_INIT;
        if k % 3 == 0 {
            let np = exp_p[idx] - ((k + 1) as i64) * 1_000_000_000;
            assert!(big.decrease_key(idx as i64, np));
            exp_p[idx] = np;
        } else if k % 3 == 1 {
            assert!(!big.decrease_key(idx as i64, exp_p[idx] + 1));
            let np = exp_p[idx] + ((k + 1) as i64) * 500_000_000;
            assert!(big.update(idx as i64, np));
            exp_p[idx] = np;
        } else {
            let np = ((k as i64) * 1_000_003 % 500_009) * 10_000_000_000 - 2_500_000_000_000_000;
            assert!(big.update(idx as i64, np));
            exp_p[idx] = np;
        }
    }
    for k in 0..N_EXTRA {
        let (id, pr) = big.pop_min().unwrap();
        let uid = id as usize;
        assert!(id >= 0 && uid < N_TOT && alive[uid] && exp_p[uid] == pr);
        alive[uid] = false;
        assert!(!big.update(id, 0));
        let nid = N_INIT + k;
        let np = ((nid as i64) * 1_000_003 % 700_001) * 10_000_000_000 - 3_000_000_000_000_000;
        assert!(big.push(nid as i64, np));
        exp_p[nid] = np;
        alive[nid] = true;
    }
    assert_eq!(big.len(), N_INIT);
    let mut prev = (i64::MIN, i64::MIN);
    let mut popped = 0usize;
    while let Some((id, pr)) = big.pop_min() {
        let uid = id as usize;
        assert!(id >= 0 && uid < N_TOT && alive[uid] && exp_p[uid] == pr);
        if popped > 0 {
            assert!((pr, id) > prev);
        }
        prev = (pr, id);
        alive[uid] = false;
        popped += 1;
    }
    assert_eq!(popped, N_INIT);
    assert_eq!(big.len(), 0);
    assert!(alive.iter().all(|&a| !a));
    println!("OK");
}
""".strip() + "\n"

_IHEAP_GO_IFACE = r"""
package main

// IndexedMinHeap is an indexed 64-bit min-heap ordered by (prio, id) ascending (do NOT define func main).
type IndexedMinHeap struct { /* fields */ }

func NewIndexedMinHeap() *IndexedMinHeap
func (h *IndexedMinHeap) Len() int
// Push inserts (id, prio); returns false if id already exists.
func (h *IndexedMinHeap) Push(id, prio int64) bool
// Update sets existing id's priority to newPrio; returns false if absent.
func (h *IndexedMinHeap) Update(id, newPrio int64) bool
// DecreaseKey lowers existing id's priority iff newPrio < current; else false.
func (h *IndexedMinHeap) DecreaseKey(id, newPrio int64) bool
// PeekMin returns (id, prio, ok) for minimum (prio, id) without removing.
func (h *IndexedMinHeap) PeekMin() (int64, int64, bool)
// PopMin removes and returns (id, prio, ok) for minimum (prio, id).
func (h *IndexedMinHeap) PopMin() (int64, int64, bool)
""".strip() + "\n"

_IHEAP_GO_REF = r"""
package main

type heapEntry struct {
	id   int64
	prio int64
}

type IndexedMinHeap struct {
	heap []heapEntry
	pos  map[int64]int
}

// NewIndexedMinHeap computes an empty indexed 64-bit min-heap.
// Takes: none. Assumes: none. Returns: initialized *IndexedMinHeap.
func NewIndexedMinHeap() *IndexedMinHeap {
	return &IndexedMinHeap{pos: make(map[int64]int)}
}

// Len computes current number of elements in the heap.
// Takes: receiver h. Assumes: h initialized. Returns: element count.
func (h *IndexedMinHeap) Len() int {
	return len(h.heap)
}

// entryLess computes strict (prio, id) ascending comparison without overflow.
// Takes: heapEntry a and b. Assumes: arbitrary int64 fields. Returns: true iff a precedes b.
func entryLess(a, b heapEntry) bool {
	return a.prio < b.prio || (a.prio == b.prio && a.id < b.id)
}

// swapAt computes an in-place swap of indices i and j and updates index map.
// Takes: indices i and j. Assumes: valid bounds. Returns: none.
func (h *IndexedMinHeap) swapAt(i, j int) {
	if i == j {
		return
	}
	h.heap[i], h.heap[j] = h.heap[j], h.heap[i]
	h.pos[h.heap[i].id] = i
	h.pos[h.heap[j].id] = j
}

// siftUp computes upward heap restoration from index i.
// Takes: starting index i. Assumes: 0 <= i < len(h.heap). Returns: none.
func (h *IndexedMinHeap) siftUp(i int) {
	for i > 0 {
		p := (i - 1) / 2
		if !entryLess(h.heap[i], h.heap[p]) {
			break
		}
		h.swapAt(i, p)
		i = p
	}
}

// siftDown computes downward heap restoration from index i.
// Takes: starting index i. Assumes: 0 <= i < len(h.heap). Returns: none.
func (h *IndexedMinHeap) siftDown(i int) {
	n := len(h.heap)
	for {
		left := 2*i + 1
		right := left + 1
		best := i
		if left < n && entryLess(h.heap[left], h.heap[best]) {
			best = left
		}
		if right < n && entryLess(h.heap[right], h.heap[best]) {
			best = right
		}
		if best == i {
			break
		}
		h.swapAt(i, best)
		i = best
	}
}

// Push computes O(log N) insertion of (id, prio) when id is absent.
// Takes: 64-bit id and prio. Assumes: receiver initialized. Returns: true if inserted.
func (h *IndexedMinHeap) Push(id, prio int64) bool {
	if _, exists := h.pos[id]; exists {
		return false
	}
	idx := len(h.heap)
	h.heap = append(h.heap, heapEntry{id: id, prio: prio})
	h.pos[id] = idx
	h.siftUp(idx)
	return true
}

// Update computes O(log N) priority update for an existing id.
// Takes: 64-bit id and newPrio. Assumes: receiver initialized. Returns: true if present.
func (h *IndexedMinHeap) Update(id, newPrio int64) bool {
	idx, ok := h.pos[id]
	if !ok {
		return false
	}
	oldPrio := h.heap[idx].prio
	h.heap[idx].prio = newPrio
	if newPrio < oldPrio {
		h.siftUp(idx)
	} else if newPrio > oldPrio {
		h.siftDown(idx)
	}
	return true
}

// DecreaseKey computes O(log N) priority decrease iff newPrio < current.
// Takes: 64-bit id and newPrio. Assumes: receiver initialized. Returns: true if lowered.
func (h *IndexedMinHeap) DecreaseKey(id, newPrio int64) bool {
	idx, ok := h.pos[id]
	if !ok || newPrio >= h.heap[idx].prio {
		return false
	}
	h.heap[idx].prio = newPrio
	h.siftUp(idx)
	return true
}

// PeekMin computes the minimum (id, prio) entry without removing it.
// Takes: receiver h. Assumes: h initialized. Returns: (id, prio, ok).
func (h *IndexedMinHeap) PeekMin() (int64, int64, bool) {
	if len(h.heap) == 0 {
		return 0, 0, false
	}
	top := h.heap[0]
	return top.id, top.prio, true
}

// PopMin computes O(log N) extraction of the minimum (id, prio) entry.
// Takes: receiver h. Assumes: h initialized. Returns: (id, prio, ok).
func (h *IndexedMinHeap) PopMin() (int64, int64, bool) {
	n := len(h.heap)
	if n == 0 {
		return 0, 0, false
	}
	top := h.heap[0]
	last := n - 1
	if last > 0 {
		h.swapAt(0, last)
	}
	delete(h.pos, top.id)
	h.heap = h.heap[:last]
	if last > 0 {
		h.siftDown(0)
	}
	return top.id, top.prio, true
}
""".strip() + "\n"

_IHEAP_GO_HARNESS = r"""
package main

import "os"

func must(cond bool, msg string) {
	if !cond {
		_, _ = os.Stderr.WriteString("FAIL: " + msg + "\n")
		os.Exit(1)
	}
}

func main() {
	const maxInt64 int64 = 1<<63 - 1
	const minInt64 int64 = -1 << 63

	h := NewIndexedMinHeap()
	must(h.Len() == 0, "empty")
	_, _, ok := h.PeekMin()
	must(!ok, "peek empty")
	_, _, ok = h.PopMin()
	must(!ok, "pop empty")
	must(!h.Update(1, 10) && !h.DecreaseKey(1, 10), "missing")

	must(h.Push(100, 5000000000), "p1")
	must(h.Push(200, -5000000000), "p2")
	must(h.Push(-300, 5000000000), "p3")
	must(h.Push(50, 5000000000), "p4")
	must(!h.Push(100, 1) && h.Len() == 4, "dup")
	must(!h.Update(999, 1) && !h.DecreaseKey(999, 1), "miss2")
	must(!h.DecreaseKey(100, 5000000000) && !h.DecreaseKey(100, 6000000000), "nondec")
	must(h.DecreaseKey(100, -6000000000), "dec")
	id, pr, ok := h.PeekMin()
	must(ok && id == 100 && pr == -6000000000, "pk1")
	must(h.Update(100, 9000000000), "upd")
	id, pr, ok = h.PeekMin()
	must(ok && id == 200 && pr == -5000000000, "pk2")

	must(h.Push(7, maxInt64) && h.Push(8, minInt64), "ext")
	id, pr, ok = h.PopMin()
	must(ok && id == 8 && pr == minInt64, "o1")
	id, pr, ok = h.PopMin()
	must(ok && id == 200 && pr == -5000000000, "o2")
	id, pr, ok = h.PopMin()
	must(ok && id == -300 && pr == 5000000000, "o3")
	id, pr, ok = h.PopMin()
	must(ok && id == 50 && pr == 5000000000, "o4")
	id, pr, ok = h.PopMin()
	must(ok && id == 100 && pr == 9000000000, "o5")
	id, pr, ok = h.PopMin()
	must(ok && id == 7 && pr == maxInt64, "o6")
	must(h.Len() == 0, "drained")
	must(h.Push(200, 42), "repush")
	id, pr, ok = h.PopMin()
	must(ok && id == 200 && pr == 42, "repop")

	const nInit, nExtra = 6000, 3000
	const nTot = nInit + nExtra
	expP := make([]int64, nTot)
	alive := make([]bool, nTot)
	big := NewIndexedMinHeap()
	for i := 0; i < nInit; i++ {
		p := (int64(i)*2654435761%1000003)*10000000000 - 5000000000000000
		must(big.Push(int64(i), p), "bpush")
		expP[i] = p
		alive[i] = true
	}
	must(!big.Push(0, 0) && !big.Push(int64(nInit-1), 0), "bdup")
	for k := 0; k < 8000; k++ {
		idx := (k * 40503) % nInit
		if k%3 == 0 {
			np := expP[idx] - int64(k+1)*1000000000
			must(big.DecreaseKey(int64(idx), np), "bdec")
			expP[idx] = np
		} else if k%3 == 1 {
			must(!big.DecreaseKey(int64(idx), expP[idx]+1), "bnondec")
			np := expP[idx] + int64(k+1)*500000000
			must(big.Update(int64(idx), np), "bupd1")
			expP[idx] = np
		} else {
			np := (int64(k)*1000003%500009)*10000000000 - 2500000000000000
			must(big.Update(int64(idx), np), "bupd2")
			expP[idx] = np
		}
	}
	for k := 0; k < nExtra; k++ {
		pid, ppr, pok := big.PopMin()
		must(pok && pid >= 0 && pid < nTot && alive[pid] && expP[pid] == ppr, "bpop")
		alive[pid] = false
		must(!big.Update(pid, 0), "popped upd")
		nid := nInit + k
		np := (int64(nid)*1000003%700001)*10000000000 - 3000000000000000
		must(big.Push(int64(nid), np), "bpush2")
		expP[nid] = np
		alive[nid] = true
	}
	must(big.Len() == nInit, "blen")
	var prevP, prevID int64 = minInt64, minInt64
	popped := 0
	for {
		pid, ppr, pok := big.PopMin()
		if !pok {
			break
		}
		must(pid >= 0 && pid < nTot && alive[pid] && expP[pid] == ppr, "drain")
		if popped > 0 {
			must(ppr > prevP || (ppr == prevP && pid > prevID), "order")
		}
		prevP, prevID = ppr, pid
		alive[pid] = false
		popped++
	}
	must(popped == nInit && big.Len() == 0, "done")
	for _, a := range alive {
		must(!a, "alive")
	}
	_, _ = os.Stdout.WriteString("OK\n")
}
""".strip() + "\n"

_IHEAP_PY_IFACE = r"""
class IndexedMinHeap:
    def __init__(self) -> None: ...
    def __len__(self) -> int: ...
    def push(self, item_id: int, prio: int) -> bool: ...              # False if item_id exists
    def update(self, item_id: int, new_prio: int) -> bool: ...        # False if item_id absent
    def decrease_key(self, item_id: int, new_prio: int) -> bool: ...  # True iff strictly lowered
    def peek_min(self) -> tuple[int, int] | None: ...                 # (id, prio) by (prio, id) asc
    def pop_min(self) -> tuple[int, int] | None: ...                  # (id, prio) by (prio, id) asc
""".strip() + "\n"

_IHEAP_PY_REF = r'''
class IndexedMinHeap:
    """Indexed binary min-heap supporting O(log N) push, pop_min, update, and decrease_key."""

    def __init__(self) -> None:
        """Computes: initializes empty heap array and ID-to-index map.
        Takes: none.
        Assumes: none.
        Returns: None.
        """
        self._heap: list[list[int]] = []
        self._pos: dict[int, int] = {}

    def __len__(self) -> int:
        """Computes: returns number of entries in the heap.
        Takes: none.
        Assumes: valid heap state.
        Returns: integer count.
        """
        return len(self._heap)

    def _less(self, i: int, j: int) -> bool:
        """Computes: compares entries at i and j by (prio, id) ascending.
        Takes: heap indices i and j.
        Assumes: i and j are valid indices.
        Returns: True iff entry i precedes entry j.
        """
        a = self._heap[i]
        b = self._heap[j]
        return a[1] < b[1] or (a[1] == b[1] and a[0] < b[0])

    def _swap(self, i: int, j: int) -> None:
        """Computes: swaps two heap nodes and updates position map.
        Takes: heap indices i and j.
        Assumes: i and j are valid indices.
        Returns: None.
        """
        if i == j:
            return
        heap = self._heap
        pos = self._pos
        heap[i], heap[j] = heap[j], heap[i]
        pos[heap[i][0]] = i
        pos[heap[j][0]] = j

    def _sift_up(self, i: int) -> None:
        """Computes: restores heap order upward from index i.
        Takes: starting index i.
        Assumes: 0 <= i < len(self._heap).
        Returns: None.
        """
        while i > 0:
            p = (i - 1) >> 1
            if not self._less(i, p):
                break
            self._swap(i, p)
            i = p

    def _sift_down(self, i: int) -> None:
        """Computes: restores heap order downward from index i.
        Takes: starting index i.
        Assumes: 0 <= i < len(self._heap).
        Returns: None.
        """
        n = len(self._heap)
        while True:
            left = (i << 1) + 1
            right = left + 1
            best = i
            if left < n and self._less(left, best):
                best = left
            if right < n and self._less(right, best):
                best = right
            if best == i:
                break
            self._swap(i, best)
            i = best

    def push(self, item_id: int, prio: int) -> bool:
        """Computes: inserts (item_id, prio) in O(log N) if item_id is absent.
        Takes: integer item_id and prio.
        Assumes: arbitrary integer keys and priorities.
        Returns: True if inserted, False if item_id already exists.
        """
        if item_id in self._pos:
            return False
        idx = len(self._heap)
        self._heap.append([item_id, prio])
        self._pos[item_id] = idx
        self._sift_up(idx)
        return True

    def update(self, item_id: int, new_prio: int) -> bool:
        """Computes: updates priority of an existing item_id in O(log N).
        Takes: integer item_id and new_prio.
        Assumes: valid heap state.
        Returns: True if item_id exists, False otherwise.
        """
        idx = self._pos.get(item_id)
        if idx is None:
            return False
        old_prio = self._heap[idx][1]
        self._heap[idx][1] = new_prio
        if new_prio < old_prio:
            self._sift_up(idx)
        elif new_prio > old_prio:
            self._sift_down(idx)
        return True

    def decrease_key(self, item_id: int, new_prio: int) -> bool:
        """Computes: lowers priority of item_id iff present and new_prio < current.
        Takes: integer item_id and new_prio.
        Assumes: valid heap state.
        Returns: True if decreased, False otherwise.
        """
        idx = self._pos.get(item_id)
        if idx is None or new_prio >= self._heap[idx][1]:
            return False
        self._heap[idx][1] = new_prio
        self._sift_up(idx)
        return True

    def peek_min(self) -> tuple[int, int] | None:
        """Computes: inspects minimum (id, prio) without removing it.
        Takes: none.
        Assumes: valid heap state.
        Returns: (id, prio) tuple or None if empty.
        """
        if not self._heap:
            return None
        top = self._heap[0]
        return (top[0], top[1])

    def pop_min(self) -> tuple[int, int] | None:
        """Computes: removes and returns minimum (id, prio) in O(log N).
        Takes: none.
        Assumes: valid heap state.
        Returns: (id, prio) tuple or None if empty.
        """
        if not self._heap:
            return None
        top_id, top_prio = self._heap[0]
        last = len(self._heap) - 1
        if last > 0:
            self._swap(0, last)
        del self._pos[top_id]
        self._heap.pop()
        if self._heap:
            self._sift_down(0)
        return (top_id, top_prio)
'''.strip() + "\n"

_IHEAP_PY_HARNESS = r"""
import candidate

IndexedMinHeap = candidate.IndexedMinHeap
h = IndexedMinHeap()
assert len(h) == 0 and h.peek_min() is None and h.pop_min() is None
assert not h.update(1, 10) and not h.decrease_key(1, 10)

assert h.push(100, 5_000_000_000)
assert h.push(200, -5_000_000_000)
assert h.push(-300, 5_000_000_000)
assert h.push(50, 5_000_000_000)
assert not h.push(100, 1) and len(h) == 4
assert not h.update(999, 1) and not h.decrease_key(999, 1)
assert not h.decrease_key(100, 5_000_000_000) and not h.decrease_key(100, 6_000_000_000)
assert h.decrease_key(100, -6_000_000_000)
assert h.peek_min() == (100, -6_000_000_000)
assert h.update(100, 9_000_000_000)
assert h.peek_min() == (200, -5_000_000_000)

i64_min = -(1 << 63)
i64_max = (1 << 63) - 1
assert h.push(7, i64_max) and h.push(8, i64_min)
assert h.pop_min() == (8, i64_min)
assert h.pop_min() == (200, -5_000_000_000)
assert h.pop_min() == (-300, 5_000_000_000)
assert h.pop_min() == (50, 5_000_000_000)
assert h.pop_min() == (100, 9_000_000_000)
assert h.pop_min() == (7, i64_max)
assert len(h) == 0 and h.pop_min() is None
assert h.push(200, 42) and h.pop_min() == (200, 42)

n_init, n_extra = 6000, 3000
n_tot = n_init + n_extra
exp_p = [0] * n_tot
alive = [False] * n_tot
big = IndexedMinHeap()
for i in range(n_init):
    p = ((i * 2654435761) % 1000003) * 10_000_000_000 - 5_000_000_000_000_000
    assert big.push(i, p)
    exp_p[i] = p
    alive[i] = True
assert not big.push(0, 0) and not big.push(n_init - 1, 0)
for k in range(8000):
    idx = (k * 40503) % n_init
    if k % 3 == 0:
        np = exp_p[idx] - (k + 1) * 1_000_000_000
        assert big.decrease_key(idx, np)
        exp_p[idx] = np
    elif k % 3 == 1:
        assert not big.decrease_key(idx, exp_p[idx] + 1)
        np = exp_p[idx] + (k + 1) * 500_000_000
        assert big.update(idx, np)
        exp_p[idx] = np
    else:
        np = ((k * 1000003) % 500009) * 10_000_000_000 - 2_500_000_000_000_000
        assert big.update(idx, np)
        exp_p[idx] = np
for k in range(n_extra):
    res = big.pop_min()
    assert res is not None
    pid, ppr = res
    assert 0 <= pid < n_tot and alive[pid] and exp_p[pid] == ppr
    alive[pid] = False
    assert not big.update(pid, 0)
    nid = n_init + k
    np = ((nid * 1000003) % 700001) * 10_000_000_000 - 3_000_000_000_000_000
    assert big.push(nid, np)
    exp_p[nid] = np
    alive[nid] = True
assert len(big) == n_init
prev = None
popped = 0
while True:
    res = big.pop_min()
    if res is None:
        break
    pid, ppr = res
    assert 0 <= pid < n_tot and alive[pid] and exp_p[pid] == ppr
    if prev is not None:
        assert (ppr, pid) > prev
    prev = (ppr, pid)
    alive[pid] = False
    popped += 1
assert popped == n_init and len(big) == 0 and not any(alive)
print("OK")
""".strip() + "\n"


# ===========================================================================
# Train Module DS-2: disjoint_set_rollback — Rollback Disjoint Set Union
# ===========================================================================

_DSU_H = r"""
#ifndef RBDSU_H
#define RBDSU_H

#include <stdbool.h>
#include <stddef.h>

typedef struct RollbackDsu RollbackDsu;

/* Create a rollback DSU over elements 0..n-1 (NULL on alloc failure). */
RollbackDsu *dsu_create(size_t n);
void dsu_destroy(RollbackDsu *d);
size_t dsu_components(const RollbackDsu *d);
/* Return size of x's component (0 if out of bounds). */
size_t dsu_comp_size(const RollbackDsu *d, size_t x);
/* Return true iff a and b are in bounds and in the same component. */
bool dsu_connected(const RollbackDsu *d, size_t a, size_t b);
/* Merge components of a and b (union-by-size, no path compression); return true iff merged. */
bool dsu_unite(RollbackDsu *d, size_t a, size_t b);
/* Capture an O(1) snapshot handle. */
size_t dsu_snapshot(const RollbackDsu *d);
/* Restore exact prior state at snap in O(1) per undone union; return false if snap is invalid. */
bool dsu_rollback(RollbackDsu *d, size_t snap);

#endif
""".strip() + "\n"

_DSU_C_REF = r"""
#include "rbdsu.h"

#include <stdlib.h>

typedef struct {
    size_t root;
    size_t child;
} UndoEntry;

struct RollbackDsu {
    size_t n;
    size_t comps;
    size_t *parent;
    size_t *sz;
    UndoEntry *hist;
    size_t hist_len;
    size_t hist_cap;
};

/**
 * Computes: root representative of x without path compression.
 * Takes: const DSU pointer d and element index x.
 * Assumes: d is non-null and x < d->n.
 * Returns: root element index.
 */
static size_t find_root(const RollbackDsu *d, size_t x) {
    while (d->parent[x] != x) {
        x = d->parent[x];
    }
    return x;
}

/**
 * Computes: allocates a rollback DSU with n singleton components.
 * Takes: element count n.
 * Assumes: heap memory available.
 * Returns: pointer to RollbackDsu or NULL on allocation failure.
 */
RollbackDsu *dsu_create(size_t n) {
    RollbackDsu *d = (RollbackDsu *)calloc(1, sizeof(RollbackDsu));
    if (!d) return NULL;
    d->n = n;
    d->comps = n;
    if (n > 0) {
        d->parent = (size_t *)malloc(n * sizeof(size_t));
        d->sz = (size_t *)malloc(n * sizeof(size_t));
        if (!d->parent || !d->sz) {
            free(d->parent);
            free(d->sz);
            free(d);
            return NULL;
        }
        for (size_t i = 0; i < n; i++) {
            d->parent[i] = i;
            d->sz[i] = 1;
        }
    }
    return d;
}

/**
 * Computes: frees all memory owned by the rollback DSU.
 * Takes: DSU pointer d.
 * Assumes: d is valid or NULL.
 * Returns: void.
 */
void dsu_destroy(RollbackDsu *d) {
    if (!d) return;
    free(d->parent);
    free(d->sz);
    free(d->hist);
    free(d);
}

/**
 * Computes: returns current number of disjoint components.
 * Takes: const DSU pointer d.
 * Assumes: d may be NULL.
 * Returns: component count, or 0 if NULL.
 */
size_t dsu_components(const RollbackDsu *d) {
    return d ? d->comps : 0;
}

/**
 * Computes: returns size of the component containing x.
 * Takes: const DSU pointer d and element index x.
 * Assumes: x may be out of bounds.
 * Returns: component size, or 0 if invalid.
 */
size_t dsu_comp_size(const RollbackDsu *d, size_t x) {
    if (!d || x >= d->n) return 0;
    return d->sz[find_root(d, x)];
}

/**
 * Computes: checks whether elements a and b belong to the same component.
 * Takes: const DSU pointer d and element indices a, b.
 * Assumes: indices may be out of bounds.
 * Returns: true iff both are valid and share a root.
 */
bool dsu_connected(const RollbackDsu *d, size_t a, size_t b) {
    if (!d || a >= d->n || b >= d->n) return false;
    return find_root(d, a) == find_root(d, b);
}

/**
 * Computes: merges components of a and b by size and logs undo record.
 * Takes: DSU pointer d and element indices a, b.
 * Assumes: indices may be out of bounds.
 * Returns: true iff two distinct components were merged.
 */
bool dsu_unite(RollbackDsu *d, size_t a, size_t b) {
    if (!d || a >= d->n || b >= d->n) return false;
    size_t ra = find_root(d, a);
    size_t rb = find_root(d, b);
    if (ra == rb) return false;
    if (d->sz[ra] < d->sz[rb]) {
        size_t tmp = ra;
        ra = rb;
        rb = tmp;
    }
    if (d->hist_len == d->hist_cap) {
        size_t ncap = d->hist_cap ? (d->hist_cap * 2) : 16;
        UndoEntry *nh = (UndoEntry *)realloc(d->hist, ncap * sizeof(UndoEntry));
        if (!nh) return false;
        d->hist = nh;
        d->hist_cap = ncap;
    }
    d->parent[rb] = ra;
    d->sz[ra] += d->sz[rb];
    d->comps--;
    d->hist[d->hist_len].root = ra;
    d->hist[d->hist_len].child = rb;
    d->hist_len++;
    return true;
}

/**
 * Computes: captures an O(1) rollback handle for the current history position.
 * Takes: const DSU pointer d.
 * Assumes: d may be NULL.
 * Returns: snapshot handle.
 */
size_t dsu_snapshot(const RollbackDsu *d) {
    return d ? d->hist_len : 0;
}

/**
 * Computes: reverts all merges performed after snap in O(1) per undo.
 * Takes: DSU pointer d and snapshot handle snap.
 * Assumes: d is initialized.
 * Returns: true on success, false if d is NULL or snap exceeds history length.
 */
bool dsu_rollback(RollbackDsu *d, size_t snap) {
    if (!d || snap > d->hist_len) return false;
    while (d->hist_len > snap) {
        d->hist_len--;
        UndoEntry e = d->hist[d->hist_len];
        d->parent[e.child] = e.child;
        d->sz[e.root] -= d->sz[e.child];
        d->comps++;
    }
    return true;
}
""".strip() + "\n"

_DSU_C_HARNESS = r"""
#include "rbdsu.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    RollbackDsu *d = dsu_create(8);
    assert(d != NULL && dsu_components(d) == 8);
    assert(dsu_comp_size(d, 0) == 1 && dsu_comp_size(d, 8) == 0);
    assert(!dsu_connected(d, 0, 8) && !dsu_unite(d, 0, 8));

    assert(dsu_unite(d, 0, 1) && dsu_unite(d, 2, 3) && !dsu_unite(d, 0, 1));
    size_t s1 = dsu_snapshot(d);
    assert(dsu_unite(d, 0, 2));
    assert(dsu_components(d) == 5 && dsu_comp_size(d, 3) == 4);
    assert(dsu_connected(d, 3, 0) && dsu_connected(d, 1, 3));
    size_t s2 = dsu_snapshot(d);
    assert(dsu_unite(d, 4, 5) && dsu_unite(d, 6, 7) && dsu_unite(d, 4, 6) && dsu_unite(d, 3, 7));
    assert(dsu_components(d) == 1 && dsu_comp_size(d, 5) == 8 && dsu_connected(d, 1, 7));
    size_t s3 = dsu_snapshot(d);

    assert(dsu_rollback(d, s2));
    assert(dsu_components(d) == 5 && dsu_comp_size(d, 3) == 4 && dsu_comp_size(d, 4) == 1);
    assert(!dsu_connected(d, 4, 5) && dsu_connected(d, 3, 0));
    assert(!dsu_rollback(d, s3));

    assert(dsu_rollback(d, s1));
    assert(dsu_components(d) == 6 && dsu_comp_size(d, 0) == 2 && dsu_comp_size(d, 3) == 2);
    assert(dsu_connected(d, 0, 1) && dsu_connected(d, 2, 3));
    assert(!dsu_connected(d, 3, 0) && !dsu_connected(d, 1, 2));

    assert(dsu_rollback(d, 0) && dsu_components(d) == 8);
    assert(!dsu_connected(d, 0, 1) && dsu_comp_size(d, 0) == 1);
    dsu_destroy(d);

    /* 25k+ ops stress test with nested rollbacks and both merge directions */
    RollbackDsu *big = dsu_create(10000);
    for (size_t i = 0; i < 4999; i++) assert(dsu_unite(big, i, i + 1));
    for (size_t i = 0; i < 2499; i++) assert(dsu_unite(big, 9999 - i, 9998 - i));
    assert(dsu_components(big) == 2502);
    size_t base_snap = dsu_snapshot(big);
    for (size_t r = 0; r < 2500; r++) {
        size_t s_out = dsu_snapshot(big);
        size_t u = 5000 + r;
        size_t v = 5000 + ((r + 1) % 2500);
        assert(dsu_unite(big, u, 0));
        size_t s_in = dsu_snapshot(big);
        assert(dsu_unite(big, v, 9999) && dsu_unite(big, 0, 9999));
        assert(dsu_connected(big, u, v) && dsu_connected(big, 4999, 7500));
        assert(dsu_comp_size(big, 4999) == 7502 && dsu_components(big) == 2499);
        assert(dsu_rollback(big, s_in));
        assert(dsu_connected(big, u, 4999) && !dsu_connected(big, u, 7500));
        assert(dsu_comp_size(big, 0) == 5001 && dsu_comp_size(big, 9999) == 2500);
        assert(dsu_components(big) == 2501);
        assert(dsu_rollback(big, s_out));
        assert(!dsu_connected(big, u, 0) && dsu_comp_size(big, u) == 1);
        assert(dsu_comp_size(big, 0) == 5000 && dsu_components(big) == 2502);
    }
    assert(dsu_rollback(big, base_snap) && dsu_components(big) == 2502);
    assert(dsu_rollback(big, 0) && dsu_components(big) == 10000);
    assert(!dsu_connected(big, 0, 1) && !dsu_connected(big, 7500, 9999));
    assert(dsu_comp_size(big, 0) == 1 && dsu_comp_size(big, 9999) == 1);
    dsu_destroy(big);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_DSU_HPP = r"""
#pragma once

#include <cstddef>
#include <memory>

class RollbackDsu {
public:
    /* Initialize n singleton components 0..n-1. */
    explicit RollbackDsu(std::size_t n);
    ~RollbackDsu();
    RollbackDsu(const RollbackDsu &) = delete;
    RollbackDsu &operator=(const RollbackDsu &) = delete;

    std::size_t components() const noexcept;
    /* Size of x's component (0 if out of bounds). */
    std::size_t comp_size(std::size_t x) const noexcept;
    /* True iff a and b are in bounds and in the same component. */
    bool connected(std::size_t a, std::size_t b) const noexcept;
    /* Union-by-size without path compression; return true iff merged. */
    bool unite(std::size_t a, std::size_t b);
    /* Capture an O(1) snapshot handle. */
    std::size_t snapshot() const noexcept;
    /* Restore prior state at snap in O(1) per undo; return false if invalid. */
    bool rollback(std::size_t snap) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
""".strip() + "\n"

_DSU_CPP_REF = r"""
#include "rbdsu.hpp"

#include <numeric>
#include <utility>
#include <vector>

struct RollbackDsu::Impl {
    std::vector<std::size_t> parent;
    std::vector<std::size_t> sz;
    std::vector<std::pair<std::size_t, std::size_t>> hist;
    std::size_t comps = 0;
};

namespace {

/**
 * Computes: finds root of x without path compression.
 * Takes: const parent vector and element index x.
 * Assumes: x < parent.size().
 * Returns: root index.
 */
std::size_t find_root(const std::vector<std::size_t> &parent, std::size_t x) noexcept {
    while (parent[x] != x) {
        x = parent[x];
    }
    return x;
}

}  // namespace

/**
 * Computes: initializes n singleton disjoint sets.
 * Takes: element count n.
 * Assumes: memory available.
 * Returns: initialized RollbackDsu.
 */
RollbackDsu::RollbackDsu(std::size_t n) : impl_(std::make_unique<Impl>()) {
    impl_->parent.resize(n);
    std::iota(impl_->parent.begin(), impl_->parent.end(), std::size_t{0});
    impl_->sz.assign(n, 1);
    impl_->comps = n;
}

/**
 * Computes: destroys the RollbackDsu and frees storage.
 * Takes: none.
 * Assumes: valid instance.
 * Returns: void.
 */
RollbackDsu::~RollbackDsu() = default;

/**
 * Computes: returns current number of disjoint components.
 * Takes: none.
 * Assumes: valid instance.
 * Returns: component count.
 */
std::size_t RollbackDsu::components() const noexcept {
    return impl_->comps;
}

/**
 * Computes: returns size of the component containing x.
 * Takes: element index x.
 * Assumes: x may be out of bounds.
 * Returns: component size, or 0 if out of bounds.
 */
std::size_t RollbackDsu::comp_size(std::size_t x) const noexcept {
    if (x >= impl_->parent.size()) return 0;
    return impl_->sz[find_root(impl_->parent, x)];
}

/**
 * Computes: checks whether a and b belong to the same component.
 * Takes: element indices a and b.
 * Assumes: indices may be out of bounds.
 * Returns: true iff valid and connected.
 */
bool RollbackDsu::connected(std::size_t a, std::size_t b) const noexcept {
    const std::size_t n = impl_->parent.size();
    if (a >= n || b >= n) return false;
    return find_root(impl_->parent, a) == find_root(impl_->parent, b);
}

/**
 * Computes: merges components of a and b by size and records undo entry.
 * Takes: element indices a and b.
 * Assumes: indices may be out of bounds.
 * Returns: true iff two distinct components were merged.
 */
bool RollbackDsu::unite(std::size_t a, std::size_t b) {
    const std::size_t n = impl_->parent.size();
    if (a >= n || b >= n) return false;
    std::size_t ra = find_root(impl_->parent, a);
    std::size_t rb = find_root(impl_->parent, b);
    if (ra == rb) return false;
    if (impl_->sz[ra] < impl_->sz[rb]) std::swap(ra, rb);
    impl_->parent[rb] = ra;
    impl_->sz[ra] += impl_->sz[rb];
    impl_->comps--;
    impl_->hist.emplace_back(ra, rb);
    return true;
}

/**
 * Computes: captures an O(1) snapshot handle.
 * Takes: none.
 * Assumes: valid instance.
 * Returns: current history size.
 */
std::size_t RollbackDsu::snapshot() const noexcept {
    return impl_->hist.size();
}

/**
 * Computes: undoes merges back to snap in O(1) per undo.
 * Takes: snapshot handle snap.
 * Assumes: valid instance.
 * Returns: true on success, false if snap > current history size.
 */
bool RollbackDsu::rollback(std::size_t snap) noexcept {
    if (snap > impl_->hist.size()) return false;
    while (impl_->hist.size() > snap) {
        const auto [root, child] = impl_->hist.back();
        impl_->hist.pop_back();
        impl_->parent[child] = child;
        impl_->sz[root] -= impl_->sz[child];
        impl_->comps++;
    }
    return true;
}
""".strip() + "\n"

_DSU_CPP_HARNESS = r"""
#include "rbdsu.hpp"
#include <cassert>
#include <iostream>

int main() {
    RollbackDsu d(8);
    assert(d.components() == 8 && d.comp_size(0) == 1 && d.comp_size(8) == 0);
    assert(!d.connected(0, 8) && !d.unite(0, 8));

    assert(d.unite(0, 1) && d.unite(2, 3) && !d.unite(0, 1));
    std::size_t s1 = d.snapshot();
    assert(d.unite(0, 2));
    assert(d.components() == 5 && d.comp_size(3) == 4);
    assert(d.connected(3, 0) && d.connected(1, 3));
    std::size_t s2 = d.snapshot();
    assert(d.unite(4, 5) && d.unite(6, 7) && d.unite(4, 6) && d.unite(3, 7));
    assert(d.components() == 1 && d.comp_size(5) == 8 && d.connected(1, 7));
    std::size_t s3 = d.snapshot();

    assert(d.rollback(s2));
    assert(d.components() == 5 && d.comp_size(3) == 4 && d.comp_size(4) == 1);
    assert(!d.connected(4, 5) && d.connected(3, 0));
    assert(!d.rollback(s3));

    assert(d.rollback(s1));
    assert(d.components() == 6 && d.comp_size(0) == 2 && d.comp_size(3) == 2);
    assert(d.connected(0, 1) && d.connected(2, 3) && !d.connected(3, 0) && !d.connected(1, 2));
    assert(d.rollback(0) && d.components() == 8 && !d.connected(0, 1));

    RollbackDsu big(10000);
    for (std::size_t i = 0; i < 4999; ++i) assert(big.unite(i, i + 1));
    for (std::size_t i = 0; i < 2499; ++i) assert(big.unite(9999 - i, 9998 - i));
    assert(big.components() == 2502);
    std::size_t base_snap = big.snapshot();
    for (std::size_t r = 0; r < 2500; ++r) {
        std::size_t s_out = big.snapshot();
        std::size_t u = 5000 + r;
        std::size_t v = 5000 + ((r + 1) % 2500);
        assert(big.unite(u, 0));
        std::size_t s_in = big.snapshot();
        assert(big.unite(v, 9999) && big.unite(0, 9999));
        assert(big.connected(u, v) && big.connected(4999, 7500));
        assert(big.comp_size(4999) == 7502 && big.components() == 2499);
        assert(big.rollback(s_in));
        assert(big.connected(u, 4999) && !big.connected(u, 7500));
        assert(big.comp_size(0) == 5001 && big.comp_size(9999) == 2500 && big.components() == 2501);
        assert(big.rollback(s_out));
        assert(!big.connected(u, 0) && big.comp_size(u) == 1 && big.comp_size(0) == 5000);
        assert(big.components() == 2502);
    }
    assert(big.rollback(base_snap) && big.components() == 2502);
    assert(big.rollback(0) && big.components() == 10000);
    assert(!big.connected(0, 1) && !big.connected(7500, 9999));
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_DSU_RS_IFACE = r"""
pub struct RollbackDsu { /* private fields */ }

impl RollbackDsu {
    /// Initialize n singleton components 0..n-1.
    pub fn new(n: usize) -> Self;
    pub fn components(&self) -> usize;
    /// Size of x's component (0 if out of bounds).
    pub fn comp_size(&self, x: usize) -> usize;
    /// True iff a and b are in bounds and in the same component.
    pub fn connected(&self, a: usize, b: usize) -> bool;
    /// Union-by-size without path compression; return true iff merged.
    pub fn unite(&mut self, a: usize, b: usize) -> bool;
    /// Capture O(1) snapshot handle.
    pub fn snapshot(&self) -> usize;
    /// Restore prior state at snap in O(1) per undo; return false if snap invalid.
    pub fn rollback(&mut self, snap: usize) -> bool;
}
""".strip() + "\n"

_DSU_RS_REF = r"""
pub struct RollbackDsu {
    parent: Vec<usize>,
    sz: Vec<usize>,
    hist: Vec<(usize, usize)>,
    comps: usize,
}

/// Computes: finds root of x without path compression.
/// Takes: parent slice and element index x.
/// Assumes: x < parent.len().
/// Returns: root index.
fn find_root(parent: &[usize], mut x: usize) -> usize {
    while parent[x] != x {
        x = parent[x];
    }
    x
}

impl RollbackDsu {
    /// Computes: initializes n singleton disjoint sets.
    /// Takes: element count n.
    /// Assumes: none.
    /// Returns: initialized RollbackDsu.
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            sz: vec![1; n],
            hist: Vec::new(),
            comps: n,
        }
    }

    /// Computes: returns current number of disjoint components.
    /// Takes: shared reference to self.
    /// Assumes: valid DSU.
    /// Returns: component count.
    pub fn components(&self) -> usize {
        self.comps
    }

    /// Computes: returns size of the component containing x.
    /// Takes: element index x.
    /// Assumes: x may be out of bounds.
    /// Returns: component size, or 0 if out of bounds.
    pub fn comp_size(&self, x: usize) -> usize {
        if x >= self.parent.len() {
            return 0;
        }
        let r = find_root(&self.parent, x);
        self.sz[r]
    }

    /// Computes: checks whether a and b belong to the same component.
    /// Takes: element indices a and b.
    /// Assumes: indices may be out of bounds.
    /// Returns: true iff both are valid and connected.
    pub fn connected(&self, a: usize, b: usize) -> bool {
        let n = self.parent.len();
        if a >= n || b >= n {
            return false;
        }
        find_root(&self.parent, a) == find_root(&self.parent, b)
    }

    /// Computes: merges components of a and b by size and logs undo record.
    /// Takes: element indices a and b.
    /// Assumes: indices may be out of bounds.
    /// Returns: true iff two distinct components were merged.
    pub fn unite(&mut self, a: usize, b: usize) -> bool {
        let n = self.parent.len();
        if a >= n || b >= n {
            return false;
        }
        let mut ra = find_root(&self.parent, a);
        let mut rb = find_root(&self.parent, b);
        if ra == rb {
            return false;
        }
        if self.sz[ra] < self.sz[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra;
        self.sz[ra] += self.sz[rb];
        self.comps -= 1;
        self.hist.push((ra, rb));
        true
    }

    /// Computes: captures an O(1) snapshot handle.
    /// Takes: shared reference to self.
    /// Assumes: valid DSU.
    /// Returns: current history length.
    pub fn snapshot(&self) -> usize {
        self.hist.len()
    }

    /// Computes: reverts merges back to snap in O(1) per undo.
    /// Takes: snapshot handle snap.
    /// Assumes: valid DSU.
    /// Returns: true on success, false if snap > history length.
    pub fn rollback(&mut self, snap: usize) -> bool {
        if snap > self.hist.len() {
            return false;
        }
        while self.hist.len() > snap {
            let (root, child) = self.hist.pop().unwrap();
            self.parent[child] = child;
            self.sz[root] -= self.sz[child];
            self.comps += 1;
        }
        true
    }
}
""".strip() + "\n"

_DSU_RS_HARNESS = r"""
mod candidate;
use candidate::RollbackDsu;

fn main() {
    let mut d = RollbackDsu::new(8);
    assert_eq!(d.components(), 8);
    assert_eq!(d.comp_size(0), 1);
    assert_eq!(d.comp_size(8), 0);
    assert!(!d.connected(0, 8) && !d.unite(0, 8));

    assert!(d.unite(0, 1) && d.unite(2, 3) && !d.unite(0, 1));
    let s1 = d.snapshot();
    assert!(d.unite(0, 2));
    assert_eq!(d.components(), 5);
    assert_eq!(d.comp_size(3), 4);
    assert!(d.connected(3, 0) && d.connected(1, 3));
    let s2 = d.snapshot();
    assert!(d.unite(4, 5) && d.unite(6, 7) && d.unite(4, 6) && d.unite(3, 7));
    assert_eq!(d.components(), 1);
    assert_eq!(d.comp_size(5), 8);
    assert!(d.connected(1, 7));
    let s3 = d.snapshot();

    assert!(d.rollback(s2));
    assert_eq!(d.components(), 5);
    assert_eq!(d.comp_size(3), 4);
    assert_eq!(d.comp_size(4), 1);
    assert!(!d.connected(4, 5) && d.connected(3, 0));
    assert!(!d.rollback(s3));

    assert!(d.rollback(s1));
    assert_eq!(d.components(), 6);
    assert_eq!(d.comp_size(0), 2);
    assert_eq!(d.comp_size(3), 2);
    assert!(d.connected(0, 1) && d.connected(2, 3));
    assert!(!d.connected(3, 0) && !d.connected(1, 2));
    assert!(d.rollback(0));
    assert_eq!(d.components(), 8);

    let mut big = RollbackDsu::new(10_000);
    for i in 0..4999 {
        assert!(big.unite(i, i + 1));
    }
    for i in 0..2499 {
        assert!(big.unite(9999 - i, 9998 - i));
    }
    assert_eq!(big.components(), 2502);
    let base_snap = big.snapshot();
    for r in 0..2500 {
        let s_out = big.snapshot();
        let u = 5000 + r;
        let v = 5000 + ((r + 1) % 2500);
        assert!(big.unite(u, 0));
        let s_in = big.snapshot();
        assert!(big.unite(v, 9999) && big.unite(0, 9999));
        assert!(big.connected(u, v) && big.connected(4999, 7500));
        assert_eq!(big.comp_size(4999), 7502);
        assert_eq!(big.components(), 2499);
        assert!(big.rollback(s_in));
        assert!(big.connected(u, 4999) && !big.connected(u, 7500));
        assert_eq!(big.comp_size(0), 5001);
        assert_eq!(big.comp_size(9999), 2500);
        assert_eq!(big.components(), 2501);
        assert!(big.rollback(s_out));
        assert!(!big.connected(u, 0));
        assert_eq!(big.comp_size(u), 1);
        assert_eq!(big.comp_size(0), 5000);
        assert_eq!(big.components(), 2502);
    }
    assert!(big.rollback(base_snap) && big.components() == 2502);
    assert!(big.rollback(0) && big.components() == 10_000);
    assert!(!big.connected(0, 1) && !big.connected(7500, 9999));
    println!("OK");
}
""".strip() + "\n"

_DSU_GO_IFACE = r"""
package main

// RollbackDsu is a union-by-size DSU with O(1)-per-undo rollback (do NOT define func main).
type RollbackDsu struct { /* fields */ }

func NewRollbackDsu(n int) *RollbackDsu
func (d *RollbackDsu) Components() int
// CompSize returns size of x's component (0 if out of bounds).
func (d *RollbackDsu) CompSize(x int) int
// Connected reports whether a and b are in bounds and in the same component.
func (d *RollbackDsu) Connected(a, b int) bool
// Unite merges components of a and b without path compression; returns true iff merged.
func (d *RollbackDsu) Unite(a, b int) bool
// Snapshot captures an O(1) checkpoint handle.
func (d *RollbackDsu) Snapshot() int
// Rollback restores state to snap in O(1) per undo; returns false if snap is invalid.
func (d *RollbackDsu) Rollback(snap int) bool
""".strip() + "\n"

_DSU_GO_REF = r"""
package main

type undoEntry struct {
	root  int
	child int
}

type RollbackDsu struct {
	parent []int
	sz     []int
	hist   []undoEntry
	comps  int
}

// NewRollbackDsu computes a rollback DSU over elements 0..n-1.
// Takes: element count n. Assumes: n >= 0 (clamped to 0 if negative). Returns: *RollbackDsu.
func NewRollbackDsu(n int) *RollbackDsu {
	if n < 0 {
		n = 0
	}
	parent := make([]int, n)
	sz := make([]int, n)
	for i := 0; i < n; i++ {
		parent[i] = i
		sz[i] = 1
	}
	return &RollbackDsu{parent: parent, sz: sz, comps: n}
}

// findRoot computes root representative of x without path compression.
// Takes: element index x. Assumes: 0 <= x < len(d.parent). Returns: root index.
func (d *RollbackDsu) findRoot(x int) int {
	for d.parent[x] != x {
		x = d.parent[x]
	}
	return x
}

// Components computes current number of disjoint sets.
// Takes: receiver d. Assumes: d initialized. Returns: component count.
func (d *RollbackDsu) Components() int {
	return d.comps
}

// CompSize computes size of x's component.
// Takes: element index x. Assumes: x may be out of bounds. Returns: size or 0 if invalid.
func (d *RollbackDsu) CompSize(x int) int {
	if x < 0 || x >= len(d.parent) {
		return 0
	}
	return d.sz[d.findRoot(x)]
}

// Connected computes whether a and b belong to the same component.
// Takes: element indices a and b. Assumes: indices may be out of bounds. Returns: true iff connected.
func (d *RollbackDsu) Connected(a, b int) bool {
	n := len(d.parent)
	if a < 0 || a >= n || b < 0 || b >= n {
		return false
	}
	return d.findRoot(a) == d.findRoot(b)
}

// Unite computes union-by-size merge of a and b and appends undo entry.
// Takes: element indices a and b. Assumes: indices may be out of bounds. Returns: true iff merged.
func (d *RollbackDsu) Unite(a, b int) bool {
	n := len(d.parent)
	if a < 0 || a >= n || b < 0 || b >= n {
		return false
	}
	ra := d.findRoot(a)
	rb := d.findRoot(b)
	if ra == rb {
		return false
	}
	if d.sz[ra] < d.sz[rb] {
		ra, rb = rb, ra
	}
	d.parent[rb] = ra
	d.sz[ra] += d.sz[rb]
	d.comps--
	d.hist = append(d.hist, undoEntry{root: ra, child: rb})
	return true
}

// Snapshot computes an O(1) rollback handle.
// Takes: receiver d. Assumes: d initialized. Returns: current history length.
func (d *RollbackDsu) Snapshot() int {
	return len(d.hist)
}

// Rollback computes exact state restoration to snap in O(1) per undo.
// Takes: snapshot handle snap. Assumes: d initialized. Returns: false if snap invalid.
func (d *RollbackDsu) Rollback(snap int) bool {
	if snap < 0 || snap > len(d.hist) {
		return false
	}
	for len(d.hist) > snap {
		last := len(d.hist) - 1
		e := d.hist[last]
		d.hist = d.hist[:last]
		d.parent[e.child] = e.child
		d.sz[e.root] -= d.sz[e.child]
		d.comps++
	}
	return true
}
""".strip() + "\n"

_DSU_GO_HARNESS = r"""
package main

import "os"

func must(cond bool, msg string) {
	if !cond {
		_, _ = os.Stderr.WriteString("FAIL: " + msg + "\n")
		os.Exit(1)
	}
}

func main() {
	d := NewRollbackDsu(8)
	must(d.Components() == 8 && d.CompSize(0) == 1 && d.CompSize(8) == 0 && d.CompSize(-1) == 0, "init")
	must(!d.Connected(0, 8) && !d.Unite(0, 8) && !d.Rollback(-1), "oob")

	must(d.Unite(0, 1) && d.Unite(2, 3) && !d.Unite(0, 1), "u1")
	s1 := d.Snapshot()
	must(d.Unite(0, 2) && d.Components() == 5 && d.CompSize(3) == 4, "u2")
	must(d.Connected(3, 0) && d.Connected(1, 3), "c2")
	s2 := d.Snapshot()
	must(d.Unite(4, 5) && d.Unite(6, 7) && d.Unite(4, 6) && d.Unite(3, 7), "u3")
	must(d.Components() == 1 && d.CompSize(5) == 8 && d.Connected(1, 7), "c3")
	s3 := d.Snapshot()

	must(d.Rollback(s2) && d.Components() == 5 && d.CompSize(3) == 4 && d.CompSize(4) == 1, "rb2")
	must(!d.Connected(4, 5) && d.Connected(3, 0) && !d.Rollback(s3), "stale")
	must(d.Rollback(s1) && d.Components() == 6 && d.CompSize(0) == 2 && d.CompSize(3) == 2, "rb1")
	must(d.Connected(0, 1) && d.Connected(2, 3) && !d.Connected(3, 0) && !d.Connected(1, 2), "nocomp")
	must(d.Rollback(0) && d.Components() == 8 && !d.Connected(0, 1), "rb0")

	big := NewRollbackDsu(10000)
	for i := 0; i < 4999; i++ {
		must(big.Unite(i, i+1), "b1")
	}
	for i := 0; i < 2499; i++ {
		must(big.Unite(9999-i, 9998-i), "b2")
	}
	must(big.Components() == 2502, "bcomps")
	baseSnap := big.Snapshot()
	for r := 0; r < 2500; r++ {
		sOut := big.Snapshot()
		u := 5000 + r
		v := 5000 + ((r + 1) % 2500)
		must(big.Unite(u, 0), "bu1")
		sIn := big.Snapshot()
		must(big.Unite(v, 9999) && big.Unite(0, 9999), "bu2")
		must(big.Connected(u, v) && big.Connected(4999, 7500), "bc1")
		must(big.CompSize(4999) == 7502 && big.Components() == 2499, "bs1")
		must(big.Rollback(sIn), "rbin")
		must(big.Connected(u, 4999) && !big.Connected(u, 7500), "bc2")
		must(big.CompSize(0) == 5001 && big.CompSize(9999) == 2500 && big.Components() == 2501, "bs2")
		must(big.Rollback(sOut), "rbout")
		must(!big.Connected(u, 0) && big.CompSize(u) == 1 && big.CompSize(0) == 5000 && big.Components() == 2502, "bs3")
	}
	must(big.Rollback(baseSnap) && big.Components() == 2502, "base")
	must(big.Rollback(0) && big.Components() == 10000, "all")
	must(!big.Connected(0, 1) && !big.Connected(7500, 9999), "reset")
	_, _ = os.Stdout.WriteString("OK\n")
}
""".strip() + "\n"

_DSU_PY_IFACE = r"""
class RollbackDsu:
    def __init__(self, n: int) -> None: ...             # n singleton components 0..n-1
    def components(self) -> int: ...
    def comp_size(self, x: int) -> int: ...              # 0 if out of bounds
    def connected(self, a: int, b: int) -> bool: ...
    def unite(self, a: int, b: int) -> bool: ...         # True iff two components merged
    def snapshot(self) -> int: ...                       # O(1) checkpoint handle
    def rollback(self, snap: int) -> bool: ...           # False if snap is invalid
""".strip() + "\n"

_DSU_PY_REF = r'''
class RollbackDsu:
    """Union-by-size Disjoint Set Union supporting O(1)-per-undo rollback without path compression."""

    def __init__(self, n: int) -> None:
        """Computes: initializes n singleton disjoint sets.
        Takes: non-negative integer n.
        Assumes: n >= 0 (clamped to 0 if negative).
        Returns: None.
        """
        size = max(0, n)
        self._parent = list(range(size))
        self._sz = [1] * size
        self._hist: list[tuple[int, int]] = []
        self._comps = size

    def _find_root(self, x: int) -> int:
        """Computes: root representative of x without path compression.
        Takes: valid element index x.
        Assumes: 0 <= x < len(self._parent).
        Returns: root index.
        """
        parent = self._parent
        while parent[x] != x:
            x = parent[x]
        return x

    def components(self) -> int:
        """Computes: returns current number of disjoint components.
        Takes: none.
        Assumes: valid DSU state.
        Returns: integer component count.
        """
        return self._comps

    def comp_size(self, x: int) -> int:
        """Computes: returns size of the component containing x.
        Takes: integer element index x.
        Assumes: x may be out of bounds.
        Returns: component size, or 0 if out of bounds.
        """
        if x < 0 or x >= len(self._parent):
            return 0
        return self._sz[self._find_root(x)]

    def connected(self, a: int, b: int) -> bool:
        """Computes: checks whether a and b belong to the same component.
        Takes: integer indices a and b.
        Assumes: indices may be out of bounds.
        Returns: True iff both are valid and share a root.
        """
        n = len(self._parent)
        if a < 0 or a >= n or b < 0 or b >= n:
            return False
        return self._find_root(a) == self._find_root(b)

    def unite(self, a: int, b: int) -> bool:
        """Computes: merges components of a and b by size and appends undo record.
        Takes: integer indices a and b.
        Assumes: indices may be out of bounds.
        Returns: True iff two distinct components were merged.
        """
        n = len(self._parent)
        if a < 0 or a >= n or b < 0 or b >= n:
            return False
        ra = self._find_root(a)
        rb = self._find_root(b)
        if ra == rb:
            return False
        if self._sz[ra] < self._sz[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._sz[ra] += self._sz[rb]
        self._comps -= 1
        self._hist.append((ra, rb))
        return True

    def snapshot(self) -> int:
        """Computes: captures an O(1) checkpoint handle.
        Takes: none.
        Assumes: valid DSU state.
        Returns: current history length.
        """
        return len(self._hist)

    def rollback(self, snap: int) -> bool:
        """Computes: restores state to snap in O(1) per undone union.
        Takes: integer snapshot handle snap.
        Assumes: valid DSU state.
        Returns: True on success, False if snap is out of range.
        """
        if snap < 0 or snap > len(self._hist):
            return False
        hist = self._hist
        parent = self._parent
        sz = self._sz
        while len(hist) > snap:
            root, child = hist.pop()
            parent[child] = child
            sz[root] -= sz[child]
            self._comps += 1
        return True
'''.strip() + "\n"

_DSU_PY_HARNESS = r"""
import candidate

RollbackDsu = candidate.RollbackDsu
d = RollbackDsu(8)
assert d.components() == 8 and d.comp_size(0) == 1 and d.comp_size(8) == 0 and d.comp_size(-1) == 0
assert not d.connected(0, 8) and not d.unite(0, 8) and not d.rollback(-1)

assert d.unite(0, 1) and d.unite(2, 3) and not d.unite(0, 1)
s1 = d.snapshot()
assert d.unite(0, 2) and d.components() == 5 and d.comp_size(3) == 4
assert d.connected(3, 0) and d.connected(1, 3)
s2 = d.snapshot()
assert d.unite(4, 5) and d.unite(6, 7) and d.unite(4, 6) and d.unite(3, 7)
assert d.components() == 1 and d.comp_size(5) == 8 and d.connected(1, 7)
s3 = d.snapshot()

assert d.rollback(s2) and d.components() == 5 and d.comp_size(3) == 4 and d.comp_size(4) == 1
assert not d.connected(4, 5) and d.connected(3, 0) and not d.rollback(s3)
assert d.rollback(s1) and d.components() == 6 and d.comp_size(0) == 2 and d.comp_size(3) == 2
assert d.connected(0, 1) and d.connected(2, 3) and not d.connected(3, 0) and not d.connected(1, 2)
assert d.rollback(0) and d.components() == 8 and not d.connected(0, 1)

big = RollbackDsu(10000)
for i in range(4999):
    assert big.unite(i, i + 1)
for i in range(2499):
    assert big.unite(9999 - i, 9998 - i)
assert big.components() == 2502
base_snap = big.snapshot()
for r in range(2500):
    s_out = big.snapshot()
    u = 5000 + r
    v = 5000 + ((r + 1) % 2500)
    assert big.unite(u, 0)
    s_in = big.snapshot()
    assert big.unite(v, 9999) and big.unite(0, 9999)
    assert big.connected(u, v) and big.connected(4999, 7500)
    assert big.comp_size(4999) == 7502 and big.components() == 2499
    assert big.rollback(s_in)
    assert big.connected(u, 4999) and not big.connected(u, 7500)
    assert big.comp_size(0) == 5001 and big.comp_size(9999) == 2500 and big.components() == 2501
    assert big.rollback(s_out)
    assert not big.connected(u, 0) and big.comp_size(u) == 1 and big.comp_size(0) == 5000
    assert big.components() == 2502
assert big.rollback(base_snap) and big.components() == 2502
assert big.rollback(0) and big.components() == 10000
assert not big.connected(0, 1) and not big.connected(7500, 9999)
print("OK")
""".strip() + "\n"


# ===========================================================================
# Train Module DS-3: trie_prefix_counter — Lowercase ASCII Prefix Trie
# ===========================================================================

_TRIE_H = r"""
#ifndef PREFIXTRIE_H
#define PREFIXTRIE_H

#include <stdbool.h>
#include <stddef.h>

typedef struct PrefixTrie PrefixTrie;

/* Create an empty lowercase ASCII ('a'-'z') prefix counter trie. */
PrefixTrie *trie_create(void);
void trie_destroy(PrefixTrie *t);
/* Insert one copy of word ('a'-'z' only, empty allowed); return false if invalid or alloc fails. */
bool trie_insert(PrefixTrie *t, const char *word);
/* Erase one copy of word, pruning zero-count nodes; return false if absent or invalid. */
bool trie_erase(PrefixTrie *t, const char *word);
/* Return exact multiplicity of word (0 if absent or invalid). */
size_t trie_count_exact(const PrefixTrie *t, const char *word);
/* Return total stored words starting with prefix (0 if invalid). */
size_t trie_count_prefix(const PrefixTrie *t, const char *prefix);

#endif
""".strip() + "\n"

_TRIE_C_REF = r"""
#include "prefixtrie.h"

#include <stdlib.h>

typedef struct TrieNode {
    struct TrieNode *child[26];
    size_t pass;
    size_t end;
} TrieNode;

struct PrefixTrie {
    TrieNode *root;
};

/**
 * Computes: validates that a C string contains only lowercase ASCII 'a'-'z'.
 * Takes: NUL-terminated string s.
 * Assumes: s may be NULL.
 * Returns: true if non-null and all bytes are in ['a', 'z'].
 */
static bool is_valid_word(const char *s) {
    if (!s) return false;
    for (size_t i = 0; s[i] != '\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 'a' || c > 'z') return false;
    }
    return true;
}

/**
 * Computes: walks trie along valid string s without mutating structure.
 * Takes: root node and valid lowercase ASCII string s.
 * Assumes: is_valid_word(s) is true.
 * Returns: matching TrieNode pointer or NULL if path does not exist.
 */
static const TrieNode *walk_const(const TrieNode *root, const char *s) {
    const TrieNode *cur = root;
    for (size_t i = 0; cur && s[i] != '\0'; i++) {
        cur = cur->child[(unsigned char)s[i] - 'a'];
    }
    return cur;
}

/**
 * Computes: recursively frees a trie subtree.
 * Takes: TrieNode pointer n.
 * Assumes: n is valid or NULL.
 * Returns: void.
 */
static void free_node(TrieNode *n) {
    if (!n) return;
    for (int i = 0; i < 26; i++) {
        if (n->child[i]) free_node(n->child[i]);
    }
    free(n);
}

/**
 * Computes: allocates an empty prefix trie with an initialized root node.
 * Takes: void.
 * Assumes: heap memory available.
 * Returns: pointer to PrefixTrie or NULL on allocation failure.
 */
PrefixTrie *trie_create(void) {
    PrefixTrie *t = (PrefixTrie *)calloc(1, sizeof(PrefixTrie));
    if (!t) return NULL;
    t->root = (TrieNode *)calloc(1, sizeof(TrieNode));
    if (!t->root) {
        free(t);
        return NULL;
    }
    return t;
}

/**
 * Computes: frees all nodes and the trie handle.
 * Takes: trie pointer t.
 * Assumes: t is valid or NULL.
 * Returns: void.
 */
void trie_destroy(PrefixTrie *t) {
    if (!t) return;
    free_node(t->root);
    free(t);
}

/**
 * Computes: inserts one occurrence of a lowercase ASCII word.
 * Takes: trie pointer t and NUL-terminated word.
 * Assumes: t is initialized.
 * Returns: true on success, false if invalid or allocation fails.
 */
bool trie_insert(PrefixTrie *t, const char *word) {
    if (!t || !is_valid_word(word)) return false;
    TrieNode *cur = t->root;
    for (size_t i = 0; word[i] != '\0'; i++) {
        int idx = (unsigned char)word[i] - 'a';
        if (!cur->child[idx]) {
            cur->child[idx] = (TrieNode *)calloc(1, sizeof(TrieNode));
            if (!cur->child[idx]) return false;
        }
        cur = cur->child[idx];
    }
    cur = t->root;
    cur->pass++;
    for (size_t i = 0; word[i] != '\0'; i++) {
        cur = cur->child[(unsigned char)word[i] - 'a'];
        cur->pass++;
    }
    cur->end++;
    return true;
}

/**
 * Computes: erases one occurrence of word and frees zero-count branch nodes.
 * Takes: trie pointer t and NUL-terminated word.
 * Assumes: t is initialized.
 * Returns: true if an occurrence was erased, false if absent or invalid.
 */
bool trie_erase(PrefixTrie *t, const char *word) {
    if (!t || !is_valid_word(word)) return false;
    const TrieNode *target = walk_const(t->root, word);
    if (!target || target->end == 0) return false;
    TrieNode *cur = t->root;
    cur->pass--;
    for (size_t i = 0; word[i] != '\0'; i++) {
        int idx = (unsigned char)word[i] - 'a';
        TrieNode *nxt = cur->child[idx];
        nxt->pass--;
        if (nxt->pass == 0) {
            cur->child[idx] = NULL;
            TrieNode *dead = nxt;
            for (size_t k = i + 1; word[k] != '\0'; k++) {
                TrieNode *next_dead = dead->child[(unsigned char)word[k] - 'a'];
                free(dead);
                dead = next_dead;
            }
            free(dead);
            return true;
        }
        cur = nxt;
    }
    cur->end--;
    return true;
}

/**
 * Computes: exact stored multiplicity of word.
 * Takes: const trie pointer t and NUL-terminated word.
 * Assumes: t may be NULL and word may contain invalid characters.
 * Returns: exact count, or 0 if absent/invalid.
 */
size_t trie_count_exact(const PrefixTrie *t, const char *word) {
    if (!t || !is_valid_word(word)) return 0;
    const TrieNode *n = walk_const(t->root, word);
    return n ? n->end : 0;
}

/**
 * Computes: total stored words starting with prefix.
 * Takes: const trie pointer t and NUL-terminated prefix.
 * Assumes: t may be NULL and prefix may contain invalid characters.
 * Returns: prefix match count, or 0 if invalid.
 */
size_t trie_count_prefix(const PrefixTrie *t, const char *prefix) {
    if (!t || !is_valid_word(prefix)) return 0;
    const TrieNode *n = walk_const(t->root, prefix);
    return n ? n->pass : 0;
}
""".strip() + "\n"

_TRIE_C_HARNESS = r"""
#include "prefixtrie.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

static void make_word(int id, char out[8]) {
    int b = id % 16;
    out[0] = 'a';
    out[1] = (char)('a' + b);
    uint64_t x = ((uint64_t)id * 2654435761ULL) % 11881376ULL;
    for (int i = 6; i >= 2; i--) {
        out[i] = (char)('a' + (x % 26ULL));
        x /= 26ULL;
    }
    out[7] = '\0';
}

int main(void) {
    PrefixTrie *t = trie_create();
    assert(t != NULL && trie_count_prefix(t, "") == 0 && trie_count_exact(t, "") == 0);
    assert(!trie_erase(t, "") && !trie_erase(t, "a"));
    assert(!trie_insert(t, "Hello") && !trie_insert(t, "abc1") && !trie_insert(t, "a-b"));
    assert(!trie_erase(t, "Hello") && trie_count_exact(t, "Hello") == 0 && trie_count_prefix(t, "A") == 0);

    assert(trie_insert(t, "apple") && trie_insert(t, "apple") && trie_insert(t, "app"));
    assert(trie_insert(t, "application") && trie_insert(t, "banana") && trie_insert(t, ""));
    assert(trie_count_prefix(t, "") == 6 && trie_count_exact(t, "") == 1);
    assert(trie_count_exact(t, "apple") == 2 && trie_count_exact(t, "app") == 1);
    assert(trie_count_prefix(t, "app") == 4 && trie_count_prefix(t, "appl") == 3 && trie_count_prefix(t, "b") == 1);

    assert(!trie_erase(t, "ap") && !trie_erase(t, "apples") && !trie_erase(t, "z"));
    assert(trie_count_prefix(t, "app") == 4 && trie_count_exact(t, "apple") == 2 && trie_count_prefix(t, "") == 6);

    assert(trie_erase(t, "apple") && trie_count_exact(t, "apple") == 1 && trie_count_prefix(t, "appl") == 2);
    assert(trie_erase(t, "apple") && trie_count_exact(t, "apple") == 0 && trie_count_prefix(t, "appl") == 1);
    assert(!trie_erase(t, "apple"));
    assert(trie_erase(t, "application") && trie_count_prefix(t, "appl") == 0 && trie_count_prefix(t, "app") == 1);
    assert(trie_erase(t, "app") && trie_count_prefix(t, "a") == 0);
    assert(trie_erase(t, "") && trie_count_exact(t, "") == 0 && trie_count_prefix(t, "") == 1);
    assert(trie_erase(t, "banana") && trie_count_prefix(t, "") == 0);
    assert(trie_insert(t, "apple") && trie_count_exact(t, "apple") == 1 && trie_count_prefix(t, "a") == 1);
    trie_destroy(t);

    /* 15,000 words stress test with duplicates + full reclamation */
    PrefixTrie *big = trie_create();
    size_t bcnt[16] = {0};
    char w[8];
    for (int i = 0; i < 15000; i++) {
        int id = i % 10000;
        make_word(id, w);
        assert(trie_insert(big, w));
        bcnt[id % 16]++;
    }
    assert(trie_count_prefix(big, "") == 15000);
    for (int b = 0; b < 16; b++) {
        char pref[3] = {'a', (char)('a' + b), '\0'};
        assert(trie_count_prefix(big, pref) == bcnt[b]);
    }
    make_word(0, w); assert(trie_count_exact(big, w) == 2);
    make_word(4999, w); assert(trie_count_exact(big, w) == 2);
    make_word(5000, w); assert(trie_count_exact(big, w) == 1);
    make_word(9999, w); assert(trie_count_exact(big, w) == 1);
    make_word(10000, w); assert(trie_count_exact(big, w) == 0);

    for (int id = 0; id < 10000; id++) {
        make_word(id, w);
        assert(trie_erase(big, w));
    }
    assert(trie_count_prefix(big, "") == 5000);
    for (int id = 0; id < 5000; id += 17) {
        make_word(id, w);
        assert(trie_count_exact(big, w) == 1);
    }
    for (int id = 5000; id < 10000; id += 17) {
        make_word(id, w);
        assert(trie_count_exact(big, w) == 0 && !trie_erase(big, w));
    }
    for (int id = 0; id < 5000; id++) {
        make_word(id, w);
        assert(trie_erase(big, w));
    }
    assert(trie_count_prefix(big, "") == 0);
    for (int b = 0; b < 16; b++) {
        char pref[3] = {'a', (char)('a' + b), '\0'};
        assert(trie_count_prefix(big, pref) == 0);
    }
    make_word(1234, w);
    assert(!trie_erase(big, w) && trie_insert(big, w) && trie_count_exact(big, w) == 1);
    trie_destroy(big);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_TRIE_HPP = r"""
#pragma once

#include <cstddef>
#include <memory>
#include <string_view>

class PrefixTrie {
public:
    PrefixTrie();
    ~PrefixTrie();
    PrefixTrie(const PrefixTrie &) = delete;
    PrefixTrie &operator=(const PrefixTrie &) = delete;

    /* Insert one copy of word ('a'-'z' only, empty allowed); return false if invalid. */
    bool insert(std::string_view word);
    /* Erase one copy of word, pruning zero-count nodes; return false if absent or invalid. */
    bool erase(std::string_view word);
    /* Exact multiplicity of word (0 if absent or invalid). */
    std::size_t count_exact(std::string_view word) const noexcept;
    /* Total stored words starting with prefix (0 if invalid). */
    std::size_t count_prefix(std::string_view prefix) const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
""".strip() + "\n"

_TRIE_CPP_REF = r"""
#include "prefixtrie.hpp"

#include <array>

namespace {

struct Node {
    std::array<std::unique_ptr<Node>, 26> child{};
    std::size_t pass = 0;
    std::size_t end = 0;
};

/**
 * Computes: checks whether s consists solely of lowercase ASCII 'a'-'z'.
 * Takes: string_view s.
 * Assumes: arbitrary byte sequence.
 * Returns: true iff every byte is in ['a', 'z'].
 */
bool is_valid_word(std::string_view s) noexcept {
    for (char ch : s) {
        if (ch < 'a' || ch > 'z') return false;
    }
    return true;
}

/**
 * Computes: walks trie along valid lowercase ASCII string s.
 * Takes: const root pointer and valid string_view s.
 * Assumes: is_valid_word(s) is true.
 * Returns: matching const Node* or nullptr if absent.
 */
const Node *walk_const(const Node *root, std::string_view s) noexcept {
    const Node *cur = root;
    for (char ch : s) {
        cur = cur->child[static_cast<std::size_t>(ch - 'a')].get();
        if (!cur) return nullptr;
    }
    return cur;
}

}  // namespace

struct PrefixTrie::Impl {
    std::unique_ptr<Node> root = std::make_unique<Node>();
};

/**
 * Computes: constructs an empty lowercase ASCII prefix trie.
 * Takes: none.
 * Assumes: memory available.
 * Returns: initialized PrefixTrie.
 */
PrefixTrie::PrefixTrie() : impl_(std::make_unique<Impl>()) {}

/**
 * Computes: destroys the prefix trie and releases all nodes.
 * Takes: none.
 * Assumes: valid instance.
 * Returns: void.
 */
PrefixTrie::~PrefixTrie() = default;

/**
 * Computes: inserts one occurrence of a lowercase ASCII word.
 * Takes: string_view word.
 * Assumes: valid instance.
 * Returns: true if valid and inserted, false otherwise.
 */
bool PrefixTrie::insert(std::string_view word) {
    if (!is_valid_word(word)) return false;
    Node *cur = impl_->root.get();
    cur->pass++;
    for (char ch : word) {
        const std::size_t idx = static_cast<std::size_t>(ch - 'a');
        if (!cur->child[idx]) {
            cur->child[idx] = std::make_unique<Node>();
        }
        cur = cur->child[idx].get();
        cur->pass++;
    }
    cur->end++;
    return true;
}

/**
 * Computes: erases one occurrence of word and prunes zero-count nodes.
 * Takes: string_view word.
 * Assumes: valid instance.
 * Returns: true if erased, false if absent or invalid.
 */
bool PrefixTrie::erase(std::string_view word) {
    if (!is_valid_word(word)) return false;
    const Node *target = walk_const(impl_->root.get(), word);
    if (!target || target->end == 0) return false;
    Node *cur = impl_->root.get();
    cur->pass--;
    for (std::size_t i = 0; i < word.size(); ++i) {
        const std::size_t idx = static_cast<std::size_t>(word[i] - 'a');
        Node *nxt = cur->child[idx].get();
        nxt->pass--;
        if (nxt->pass == 0) {
            auto dead = std::move(cur->child[idx]);
            for (std::size_t k = i + 1; k < word.size() && dead; ++k) {
                dead = std::move(dead->child[static_cast<std::size_t>(word[k] - 'a')]);
            }
            return true;
        }
        cur = nxt;
    }
    cur->end--;
    return true;
}

/**
 * Computes: returns exact multiplicity of word in the trie.
 * Takes: string_view word.
 * Assumes: word may contain invalid characters.
 * Returns: exact count, or 0 if absent/invalid.
 */
std::size_t PrefixTrie::count_exact(std::string_view word) const noexcept {
    if (!is_valid_word(word)) return 0;
    const Node *n = walk_const(impl_->root.get(), word);
    return n ? n->end : 0;
}

/**
 * Computes: returns count of stored words starting with prefix.
 * Takes: string_view prefix.
 * Assumes: prefix may contain invalid characters.
 * Returns: prefix count, or 0 if invalid.
 */
std::size_t PrefixTrie::count_prefix(std::string_view prefix) const noexcept {
    if (!is_valid_word(prefix)) return 0;
    const Node *n = walk_const(impl_->root.get(), prefix);
    return n ? n->pass : 0;
}
""".strip() + "\n"

_TRIE_CPP_HARNESS = r"""
#include "prefixtrie.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>

static std::string make_word(int id) {
    std::string s(7, 'a');
    s[1] = static_cast<char>('a' + (id % 16));
    std::uint64_t x = (static_cast<std::uint64_t>(id) * 2654435761ULL) % 11881376ULL;
    for (int i = 6; i >= 2; --i) {
        s[static_cast<std::size_t>(i)] = static_cast<char>('a' + (x % 26ULL));
        x /= 26ULL;
    }
    return s;
}

int main() {
    PrefixTrie t;
    assert(t.count_prefix("") == 0 && t.count_exact("") == 0 && !t.erase("") && !t.erase("a"));
    assert(!t.insert("Hello") && !t.insert("abc1") && !t.insert("a-b"));
    assert(!t.erase("Hello") && t.count_exact("Hello") == 0 && t.count_prefix("A") == 0);

    assert(t.insert("apple") && t.insert("apple") && t.insert("app"));
    assert(t.insert("application") && t.insert("banana") && t.insert(""));
    assert(t.count_prefix("") == 6 && t.count_exact("") == 1);
    assert(t.count_exact("apple") == 2 && t.count_exact("app") == 1);
    assert(t.count_prefix("app") == 4 && t.count_prefix("appl") == 3 && t.count_prefix("b") == 1);

    assert(!t.erase("ap") && !t.erase("apples") && !t.erase("z"));
    assert(t.count_prefix("app") == 4 && t.count_exact("apple") == 2 && t.count_prefix("") == 6);

    assert(t.erase("apple") && t.count_exact("apple") == 1 && t.count_prefix("appl") == 2);
    assert(t.erase("apple") && t.count_exact("apple") == 0 && t.count_prefix("appl") == 1);
    assert(!t.erase("apple"));
    assert(t.erase("application") && t.count_prefix("appl") == 0 && t.count_prefix("app") == 1);
    assert(t.erase("app") && t.count_prefix("a") == 0);
    assert(t.erase("") && t.count_exact("") == 0 && t.count_prefix("") == 1);
    assert(t.erase("banana") && t.count_prefix("") == 0);
    assert(t.insert("apple") && t.count_exact("apple") == 1 && t.count_prefix("a") == 1);

    PrefixTrie big;
    std::array<std::size_t, 16> bcnt{};
    for (int i = 0; i < 15000; ++i) {
        int id = i % 10000;
        assert(big.insert(make_word(id)));
        bcnt[static_cast<std::size_t>(id % 16)]++;
    }
    assert(big.count_prefix("") == 15000);
    for (int b = 0; b < 16; ++b) {
        std::string pref = {'a', static_cast<char>('a' + b)};
        assert(big.count_prefix(pref) == bcnt[static_cast<std::size_t>(b)]);
    }
    assert(big.count_exact(make_word(0)) == 2 && big.count_exact(make_word(4999)) == 2);
    assert(big.count_exact(make_word(5000)) == 1 && big.count_exact(make_word(9999)) == 1);
    assert(big.count_exact(make_word(10000)) == 0);

    for (int id = 0; id < 10000; ++id) assert(big.erase(make_word(id)));
    assert(big.count_prefix("") == 5000);
    for (int id = 0; id < 5000; id += 17) assert(big.count_exact(make_word(id)) == 1);
    for (int id = 5000; id < 10000; id += 17) {
        std::string w = make_word(id);
        assert(big.count_exact(w) == 0 && !big.erase(w));
    }
    for (int id = 0; id < 5000; ++id) assert(big.erase(make_word(id)));
    assert(big.count_prefix("") == 0);
    for (int b = 0; b < 16; ++b) {
        std::string pref = {'a', static_cast<char>('a' + b)};
        assert(big.count_prefix(pref) == 0);
    }
    std::string w = make_word(1234);
    assert(!big.erase(w) && big.insert(w) && big.count_exact(w) == 1);
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_TRIE_RS_IFACE = r"""
pub struct PrefixTrie { /* private fields */ }

impl PrefixTrie {
    pub fn new() -> Self;
    /// Insert one copy of word (ASCII 'a'..='z', empty allowed); false if invalid.
    pub fn insert(&mut self, word: &str) -> bool;
    /// Erase one copy of word, reclaiming zero-count nodes; false if absent/invalid.
    pub fn erase(&mut self, word: &str) -> bool;
    /// Exact multiplicity of word (0 if absent or invalid).
    pub fn count_exact(&self, word: &str) -> usize;
    /// Total stored words starting with prefix (0 if invalid).
    pub fn count_prefix(&self, prefix: &str) -> usize;
}
""".strip() + "\n"

_TRIE_RS_REF = r"""
struct Node {
    child: [Option<Box<Node>>; 26],
    pass: usize,
    end: usize,
}

impl Node {
    /// Computes: allocates an empty trie node with zero counts.
    /// Takes: none.
    /// Assumes: none.
    /// Returns: empty Node.
    fn new() -> Self {
        Self {
            child: std::array::from_fn(|_| None),
            pass: 0,
            end: 0,
        }
    }
}

pub struct PrefixTrie {
    root: Node,
}

/// Computes: validates that every byte in s is lowercase ASCII 'a'..='z'.
/// Takes: string slice s.
/// Assumes: valid UTF-8 string.
/// Returns: true iff all bytes are in b'a'..=b'z'.
fn is_valid_word(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_lowercase())
}

/// Computes: walks trie along valid lowercase ASCII string s.
/// Takes: root reference and valid string slice s.
/// Assumes: is_valid_word(s) is true.
/// Returns: Option<&Node>.
fn walk_const<'a>(root: &'a Node, s: &str) -> Option<&'a Node> {
    let mut cur = root;
    for b in s.bytes() {
        cur = cur.child[(b - b'a') as usize].as_deref()?;
    }
    Some(cur)
}

impl PrefixTrie {
    /// Computes: constructs an empty lowercase ASCII prefix trie.
    /// Takes: none.
    /// Assumes: none.
    /// Returns: initialized PrefixTrie.
    pub fn new() -> Self {
        Self { root: Node::new() }
    }

    /// Computes: inserts one occurrence of a lowercase ASCII word.
    /// Takes: mutable self and word slice.
    /// Assumes: arbitrary string input.
    /// Returns: true if valid and inserted, false otherwise.
    pub fn insert(&mut self, word: &str) -> bool {
        if !is_valid_word(word) {
            return false;
        }
        let mut cur = &mut self.root;
        cur.pass += 1;
        for b in word.bytes() {
            let idx = (b - b'a') as usize;
            cur = cur.child[idx].get_or_insert_with(|| Box::new(Node::new()));
            cur.pass += 1;
        }
        cur.end += 1;
        true
    }

    /// Computes: erases one occurrence of word and drops zero-count branches.
    /// Takes: mutable self and word slice.
    /// Assumes: arbitrary string input.
    /// Returns: true if erased, false if absent or invalid.
    pub fn erase(&mut self, word: &str) -> bool {
        if !is_valid_word(word) {
            return false;
        }
        let Some(target) = walk_const(&self.root, word) else {
            return false;
        };
        if target.end == 0 {
            return false;
        }
        let bytes = word.as_bytes();
        let mut cur = &mut self.root;
        cur.pass -= 1;
        for (i, &b) in bytes.iter().enumerate() {
            let idx = (b - b'a') as usize;
            if cur.child[idx].as_ref().unwrap().pass == 1 {
                let mut dead = cur.child[idx].take();
                for &nb in &bytes[i + 1..] {
                    dead = dead.and_then(|mut n| n.child[(nb - b'a') as usize].take());
                }
                return true;
            }
            cur = cur.child[idx].as_deref_mut().unwrap();
            cur.pass -= 1;
        }
        cur.end -= 1;
        true
    }

    /// Computes: exact stored multiplicity of word.
    /// Takes: shared self and word slice.
    /// Assumes: arbitrary string input.
    /// Returns: exact count, or 0 if absent/invalid.
    pub fn count_exact(&self, word: &str) -> usize {
        if !is_valid_word(word) {
            return 0;
        }
        walk_const(&self.root, word).map_or(0, |n| n.end)
    }

    /// Computes: total stored words starting with prefix.
    /// Takes: shared self and prefix slice.
    /// Assumes: arbitrary string input.
    /// Returns: prefix count, or 0 if invalid.
    pub fn count_prefix(&self, prefix: &str) -> usize {
        if !is_valid_word(prefix) {
            return 0;
        }
        walk_const(&self.root, prefix).map_or(0, |n| n.pass)
    }
}
""".strip() + "\n"

_TRIE_RS_HARNESS = r"""
mod candidate;
use candidate::PrefixTrie;

fn make_word(id: usize) -> String {
    let mut b = [b'a'; 7];
    b[1] = b'a' + (id % 16) as u8;
    let mut x = ((id as u64) * 2_654_435_761) % 11_881_376;
    for i in (2..7).rev() {
        b[i] = b'a' + (x % 26) as u8;
        x /= 26;
    }
    String::from_utf8(b.to_vec()).unwrap()
}

fn main() {
    let mut t = PrefixTrie::new();
    assert_eq!(t.count_prefix(""), 0);
    assert_eq!(t.count_exact(""), 0);
    assert!(!t.erase("") && !t.erase("a"));
    assert!(!t.insert("Hello") && !t.insert("abc1") && !t.insert("a-b"));
    assert!(!t.erase("Hello") && t.count_exact("Hello") == 0 && t.count_prefix("A") == 0);

    assert!(t.insert("apple") && t.insert("apple") && t.insert("app"));
    assert!(t.insert("application") && t.insert("banana") && t.insert(""));
    assert_eq!(t.count_prefix(""), 6);
    assert_eq!(t.count_exact(""), 1);
    assert_eq!(t.count_exact("apple"), 2);
    assert_eq!(t.count_exact("app"), 1);
    assert_eq!(t.count_prefix("app"), 4);
    assert_eq!(t.count_prefix("appl"), 3);
    assert_eq!(t.count_prefix("b"), 1);

    assert!(!t.erase("ap") && !t.erase("apples") && !t.erase("z"));
    assert_eq!(t.count_prefix("app"), 4);
    assert_eq!(t.count_exact("apple"), 2);
    assert_eq!(t.count_prefix(""), 6);

    assert!(t.erase("apple") && t.count_exact("apple") == 1 && t.count_prefix("appl") == 2);
    assert!(t.erase("apple") && t.count_exact("apple") == 0 && t.count_prefix("appl") == 1);
    assert!(!t.erase("apple"));
    assert!(t.erase("application") && t.count_prefix("appl") == 0 && t.count_prefix("app") == 1);
    assert!(t.erase("app") && t.count_prefix("a") == 0);
    assert!(t.erase("") && t.count_exact("") == 0 && t.count_prefix("") == 1);
    assert!(t.erase("banana") && t.count_prefix("") == 0);
    assert!(t.insert("apple") && t.count_exact("apple") == 1 && t.count_prefix("a") == 1);

    let mut big = PrefixTrie::new();
    let mut bcnt = [0usize; 16];
    for i in 0..15_000usize {
        let id = i % 10_000;
        assert!(big.insert(&make_word(id)));
        bcnt[id % 16] += 1;
    }
    assert_eq!(big.count_prefix(""), 15_000);
    for (b, &cnt) in bcnt.iter().enumerate() {
        let pref = String::from_utf8(vec![b'a', b'a' + b as u8]).unwrap();
        assert_eq!(big.count_prefix(&pref), cnt);
    }
    assert_eq!(big.count_exact(&make_word(0)), 2);
    assert_eq!(big.count_exact(&make_word(4999)), 2);
    assert_eq!(big.count_exact(&make_word(5000)), 1);
    assert_eq!(big.count_exact(&make_word(9999)), 1);
    assert_eq!(big.count_exact(&make_word(10_000)), 0);

    for id in 0..10_000usize {
        assert!(big.erase(&make_word(id)));
    }
    assert_eq!(big.count_prefix(""), 5000);
    for id in (0..5000usize).step_by(17) {
        assert_eq!(big.count_exact(&make_word(id)), 1);
    }
    for id in (5000..10_000usize).step_by(17) {
        let w = make_word(id);
        assert_eq!(big.count_exact(&w), 0);
        assert!(!big.erase(&w));
    }
    for id in 0..5000usize {
        assert!(big.erase(&make_word(id)));
    }
    assert_eq!(big.count_prefix(""), 0);
    for b in 0..16u8 {
        let pref = String::from_utf8(vec![b'a', b'a' + b]).unwrap();
        assert_eq!(big.count_prefix(&pref), 0);
    }
    let w = make_word(1234);
    assert!(!big.erase(&w) && big.insert(&w) && big.count_exact(&w) == 1);
    println!("OK");
}
""".strip() + "\n"

_TRIE_GO_IFACE = r"""
package main

// PrefixTrie is a lowercase ASCII ('a'-'z') prefix counter trie (do NOT define func main).
type PrefixTrie struct { /* fields */ }

func NewPrefixTrie() *PrefixTrie
// Insert adds one copy of word ('a'-'z' only, empty allowed); returns false if invalid.
func (t *PrefixTrie) Insert(word string) bool
// Erase removes one copy of word and prunes zero-count nodes; returns false if absent or invalid.
func (t *PrefixTrie) Erase(word string) bool
// CountExact returns exact multiplicity of word (0 if absent or invalid).
func (t *PrefixTrie) CountExact(word string) int
// CountPrefix returns total stored words starting with prefix (0 if invalid).
func (t *PrefixTrie) CountPrefix(prefix string) int
""".strip() + "\n"

_TRIE_GO_REF = r"""
package main

type trieNode struct {
	child [26]*trieNode
	pass  int
	end   int
}

type PrefixTrie struct {
	root *trieNode
}

// NewPrefixTrie computes an empty lowercase ASCII prefix trie.
// Takes: none. Assumes: none. Returns: initialized *PrefixTrie.
func NewPrefixTrie() *PrefixTrie {
	return &PrefixTrie{root: &trieNode{}}
}

// isValidWord computes whether s contains only lowercase ASCII 'a'-'z'.
// Takes: string s. Assumes: arbitrary byte string. Returns: true iff valid.
func isValidWord(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < 'a' || s[i] > 'z' {
			return false
		}
	}
	return true
}

// walkNode computes the trie node reached by following valid string s.
// Takes: root node and valid string s. Assumes: isValidWord(s) is true. Returns: *trieNode or nil.
func walkNode(root *trieNode, s string) *trieNode {
	cur := root
	for i := 0; i < len(s); i++ {
		cur = cur.child[s[i]-'a']
		if cur == nil {
			return nil
		}
	}
	return cur
}

// Insert computes insertion of one copy of a lowercase ASCII word.
// Takes: string word. Assumes: receiver initialized. Returns: true if valid and inserted.
func (t *PrefixTrie) Insert(word string) bool {
	if !isValidWord(word) {
		return false
	}
	cur := t.root
	cur.pass++
	for i := 0; i < len(word); i++ {
		idx := word[i] - 'a'
		if cur.child[idx] == nil {
			cur.child[idx] = &trieNode{}
		}
		cur = cur.child[idx]
		cur.pass++
	}
	cur.end++
	return true
}

// Erase computes removal of one copy of word and prunes zero-count branches.
// Takes: string word. Assumes: receiver initialized. Returns: true if erased.
func (t *PrefixTrie) Erase(word string) bool {
	if !isValidWord(word) {
		return false
	}
	target := walkNode(t.root, word)
	if target == nil || target.end == 0 {
		return false
	}
	cur := t.root
	cur.pass--
	for i := 0; i < len(word); i++ {
		idx := word[i] - 'a'
		nxt := cur.child[idx]
		nxt.pass--
		if nxt.pass == 0 {
			cur.child[idx] = nil
			return true
		}
		cur = nxt
	}
	cur.end--
	return true
}

// CountExact computes exact multiplicity of word in the trie.
// Takes: string word. Assumes: receiver initialized. Returns: exact count or 0.
func (t *PrefixTrie) CountExact(word string) int {
	if !isValidWord(word) {
		return 0
	}
	n := walkNode(t.root, word)
	if n == nil {
		return 0
	}
	return n.end
}

// CountPrefix computes total stored words starting with prefix.
// Takes: string prefix. Assumes: receiver initialized. Returns: prefix count or 0.
func (t *PrefixTrie) CountPrefix(prefix string) int {
	if !isValidWord(prefix) {
		return 0
	}
	n := walkNode(t.root, prefix)
	if n == nil {
		return 0
	}
	return n.pass
}
""".strip() + "\n"

_TRIE_GO_HARNESS = r"""
package main

import "os"

func must(cond bool, msg string) {
	if !cond {
		_, _ = os.Stderr.WriteString("FAIL: " + msg + "\n")
		os.Exit(1)
	}
}

func makeWord(id int) string {
	var buf [7]byte
	buf[0] = 'a'
	buf[1] = byte('a' + (id % 16))
	x := (uint64(id) * 2654435761) % 11881376
	for i := 6; i >= 2; i-- {
		buf[i] = byte('a' + (x % 26))
		x /= 26
	}
	return string(buf[:])
}

func main() {
	t := NewPrefixTrie()
	must(t.CountPrefix("") == 0 && t.CountExact("") == 0 && !t.Erase("") && !t.Erase("a"), "empty")
	must(!t.Insert("Hello") && !t.Insert("abc1") && !t.Insert("a-b"), "inv1")
	must(!t.Erase("Hello") && t.CountExact("Hello") == 0 && t.CountPrefix("A") == 0, "inv2")

	must(t.Insert("apple") && t.Insert("apple") && t.Insert("app"), "ins1")
	must(t.Insert("application") && t.Insert("banana") && t.Insert(""), "ins2")
	must(t.CountPrefix("") == 6 && t.CountExact("") == 1, "c0")
	must(t.CountExact("apple") == 2 && t.CountExact("app") == 1, "c1")
	must(t.CountPrefix("app") == 4 && t.CountPrefix("appl") == 3 && t.CountPrefix("b") == 1, "c2")

	must(!t.Erase("ap") && !t.Erase("apples") && !t.Erase("z"), "absent")
	must(t.CountPrefix("app") == 4 && t.CountExact("apple") == 2 && t.CountPrefix("") == 6, "intact")

	must(t.Erase("apple") && t.CountExact("apple") == 1 && t.CountPrefix("appl") == 2, "e1")
	must(t.Erase("apple") && t.CountExact("apple") == 0 && t.CountPrefix("appl") == 1, "e2")
	must(!t.Erase("apple"), "e3")
	must(t.Erase("application") && t.CountPrefix("appl") == 0 && t.CountPrefix("app") == 1, "e4")
	must(t.Erase("app") && t.CountPrefix("a") == 0, "e5")
	must(t.Erase("") && t.CountExact("") == 0 && t.CountPrefix("") == 1, "e6")
	must(t.Erase("banana") && t.CountPrefix("") == 0, "e7")
	must(t.Insert("apple") && t.CountExact("apple") == 1 && t.CountPrefix("a") == 1, "reins")

	big := NewPrefixTrie()
	var bcnt [16]int
	for i := 0; i < 15000; i++ {
		id := i % 10000
		must(big.Insert(makeWord(id)), "bins")
		bcnt[id%16]++
	}
	must(big.CountPrefix("") == 15000, "btot")
	for b := 0; b < 16; b++ {
		pref := string([]byte{'a', byte('a' + b)})
		must(big.CountPrefix(pref) == bcnt[b], "bbuck")
	}
	must(big.CountExact(makeWord(0)) == 2 && big.CountExact(makeWord(4999)) == 2, "bex2")
	must(big.CountExact(makeWord(5000)) == 1 && big.CountExact(makeWord(9999)) == 1, "bex1")
	must(big.CountExact(makeWord(10000)) == 0, "bex0")

	for id := 0; id < 10000; id++ {
		must(big.Erase(makeWord(id)), "be1")
	}
	must(big.CountPrefix("") == 5000, "brem")
	for id := 0; id < 5000; id += 17 {
		must(big.CountExact(makeWord(id)) == 1, "brem1")
	}
	for id := 5000; id < 10000; id += 17 {
		w := makeWord(id)
		must(big.CountExact(w) == 0 && !big.Erase(w), "brem0")
	}
	for id := 0; id < 5000; id++ {
		must(big.Erase(makeWord(id)), "be2")
	}
	must(big.CountPrefix("") == 0, "bzero")
	for b := 0; b < 16; b++ {
		pref := string([]byte{'a', byte('a' + b)})
		must(big.CountPrefix(pref) == 0, "bbuck0")
	}
	w := makeWord(1234)
	must(!big.Erase(w) && big.Insert(w) && big.CountExact(w) == 1, "breins")
	_, _ = os.Stdout.WriteString("OK\n")
}
""".strip() + "\n"

_TRIE_PY_IFACE = r"""
class PrefixTrie:
    def __init__(self) -> None: ...
    def insert(self, word: str) -> bool: ...         # 'a'-'z' only (empty allowed); False if invalid
    def erase(self, word: str) -> bool: ...          # Remove one copy & prune; False if absent/invalid
    def count_exact(self, word: str) -> int: ...     # Exact count (0 if absent/invalid)
    def count_prefix(self, prefix: str) -> int: ...  # Total words with prefix (0 if invalid)
""".strip() + "\n"

_TRIE_PY_REF = r'''
class _TrieNode:
    """Internal node storing child map, subtree word count, and terminal word count."""

    __slots__ = ("children", "pass_cnt", "end_cnt")

    def __init__(self) -> None:
        """Computes: initializes empty trie node with zero counters.
        Takes: none.
        Assumes: none.
        Returns: None.
        """
        self.children: dict[str, _TrieNode] = {}
        self.pass_cnt = 0
        self.end_cnt = 0


def _is_valid_word(s: str) -> bool:
    """Computes: checks whether s consists solely of lowercase ASCII 'a'-'z'.
    Takes: string s.
    Assumes: s is a Python str.
    Returns: True iff every character is between 'a' and 'z'.
    """
    return all("a" <= ch <= "z" for ch in s)


class PrefixTrie:
    """Lowercase ASCII ('a'-'z') prefix counter trie with automatic zero-count pruning."""

    def __init__(self) -> None:
        """Computes: constructs an empty prefix trie with root node.
        Takes: none.
        Assumes: none.
        Returns: None.
        """
        self._root = _TrieNode()

    def _walk(self, s: str) -> _TrieNode | None:
        """Computes: follows edges for valid string s without mutating the trie.
        Takes: lowercase ASCII string s.
        Assumes: _is_valid_word(s) is True.
        Returns: matching _TrieNode or None if path is absent.
        """
        cur = self._root
        for ch in s:
            nxt = cur.children.get(ch)
            if nxt is None:
                return None
            cur = nxt
        return cur

    def insert(self, word: str) -> bool:
        """Computes: inserts one occurrence of a lowercase ASCII word.
        Takes: string word.
        Assumes: word is a str (empty string allowed).
        Returns: True if valid and inserted, False otherwise.
        """
        if not _is_valid_word(word):
            return False
        cur = self._root
        cur.pass_cnt += 1
        for ch in word:
            nxt = cur.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                cur.children[ch] = nxt
            cur = nxt
            cur.pass_cnt += 1
        cur.end_cnt += 1
        return True

    def erase(self, word: str) -> bool:
        """Computes: erases one occurrence of word and prunes zero-count child branches.
        Takes: string word.
        Assumes: word is a str.
        Returns: True if erased, False if absent or invalid.
        """
        if not _is_valid_word(word):
            return False
        target = self._walk(word)
        if target is None or target.end_cnt == 0:
            return False
        cur = self._root
        cur.pass_cnt -= 1
        for ch in word:
            nxt = cur.children[ch]
            nxt.pass_cnt -= 1
            if nxt.pass_cnt == 0:
                del cur.children[ch]
                return True
            cur = nxt
        cur.end_cnt -= 1
        return True

    def count_exact(self, word: str) -> int:
        """Computes: returns exact multiplicity of word in the trie.
        Takes: string word.
        Assumes: word may contain invalid characters.
        Returns: exact integer count, or 0 if absent/invalid.
        """
        if not _is_valid_word(word):
            return 0
        node = self._walk(word)
        return node.end_cnt if node is not None else 0

    def count_prefix(self, prefix: str) -> int:
        """Computes: returns total stored words starting with prefix.
        Takes: string prefix.
        Assumes: prefix may contain invalid characters.
        Returns: prefix match count, or 0 if invalid.
        """
        if not _is_valid_word(prefix):
            return 0
        node = self._walk(prefix)
        return node.pass_cnt if node is not None else 0
'''.strip() + "\n"

_TRIE_PY_HARNESS = r"""
import candidate

PrefixTrie = candidate.PrefixTrie


def make_word(word_id: int) -> str:
    chars = ["a", chr(ord("a") + (word_id % 16)), "", "", "", "", ""]
    x = (word_id * 2654435761) % 11881376
    for i in range(6, 1, -1):
        chars[i] = chr(ord("a") + (x % 26))
        x //= 26
    return "".join(chars)


t = PrefixTrie()
assert t.count_prefix("") == 0 and t.count_exact("") == 0 and not t.erase("") and not t.erase("a")
assert not t.insert("Hello") and not t.insert("abc1") and not t.insert("a-b")
assert not t.erase("Hello") and t.count_exact("Hello") == 0 and t.count_prefix("A") == 0

assert t.insert("apple") and t.insert("apple") and t.insert("app")
assert t.insert("application") and t.insert("banana") and t.insert("")
assert t.count_prefix("") == 6 and t.count_exact("") == 1
assert t.count_exact("apple") == 2 and t.count_exact("app") == 1
assert t.count_prefix("app") == 4 and t.count_prefix("appl") == 3 and t.count_prefix("b") == 1

assert not t.erase("ap") and not t.erase("apples") and not t.erase("z")
assert t.count_prefix("app") == 4 and t.count_exact("apple") == 2 and t.count_prefix("") == 6

assert t.erase("apple") and t.count_exact("apple") == 1 and t.count_prefix("appl") == 2
assert t.erase("apple") and t.count_exact("apple") == 0 and t.count_prefix("appl") == 1
assert not t.erase("apple")
assert t.erase("application") and t.count_prefix("appl") == 0 and t.count_prefix("app") == 1
assert t.erase("app") and t.count_prefix("a") == 0
assert t.erase("") and t.count_exact("") == 0 and t.count_prefix("") == 1
assert t.erase("banana") and t.count_prefix("") == 0
assert t.insert("apple") and t.count_exact("apple") == 1 and t.count_prefix("a") == 1

big = PrefixTrie()
bcnt = [0] * 16
for i in range(15000):
    wid = i % 10000
    assert big.insert(make_word(wid))
    bcnt[wid % 16] += 1
assert big.count_prefix("") == 15000
for b, cnt in enumerate(bcnt):
    assert big.count_prefix("a" + chr(ord("a") + b)) == cnt
assert big.count_exact(make_word(0)) == 2 and big.count_exact(make_word(4999)) == 2
assert big.count_exact(make_word(5000)) == 1 and big.count_exact(make_word(9999)) == 1
assert big.count_exact(make_word(10000)) == 0

for wid in range(10000):
    assert big.erase(make_word(wid))
assert big.count_prefix("") == 5000
for wid in range(0, 5000, 17):
    assert big.count_exact(make_word(wid)) == 1
for wid in range(5000, 10000, 17):
    w = make_word(wid)
    assert big.count_exact(w) == 0 and not big.erase(w)
for wid in range(5000):
    assert big.erase(make_word(wid))
assert big.count_prefix("") == 0
for b in range(16):
    assert big.count_prefix("a" + chr(ord("a") + b)) == 0
w = make_word(1234)
assert not big.erase(w) and big.insert(w) and big.count_exact(w) == 1
print("OK")
""".strip() + "\n"


BATCH_DS_TASKS: dict[str, InterfaceTaskSpec] = {
    "min_heap_indexed": InterfaceTaskSpec(
        task_id="min_heap_indexed",
        split="train",
        title="Indexed 64-bit Binary Min-Heap",
        ticket=(
            "Implement the indexed 64-bit binary min-heap declared below with O(log N) push, pop_min, update, "
            "and decrease_key by integer ID. Order entries by (priority, id) ascending, reject duplicate IDs "
            "on push, and return false on missing IDs."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "iheap.h", _IHEAP_H, "test_main.c", _IHEAP_C_HARNESS, _IHEAP_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "iheap.hpp", _IHEAP_HPP, "test_main.cpp", _IHEAP_CPP_HARNESS, _IHEAP_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _IHEAP_RS_IFACE, "test_main.rs", _IHEAP_RS_HARNESS, _IHEAP_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _IHEAP_GO_IFACE, "harness_main.go", _IHEAP_GO_HARNESS, _IHEAP_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _IHEAP_PY_IFACE, "harness.py", _IHEAP_PY_HARNESS, _IHEAP_PY_REF),
        },
    ),
    "disjoint_set_rollback": InterfaceTaskSpec(
        task_id="disjoint_set_rollback",
        split="train",
        title="Rollback Disjoint Set Union",
        ticket=(
            "Implement the rollback disjoint set union declared below using union-by-size without path compression. "
            "Snapshots must be O(1) and rollback must restore exact prior components, sizes, and counts in O(1) per undone union."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "rbdsu.h", _DSU_H, "test_main.c", _DSU_C_HARNESS, _DSU_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "rbdsu.hpp", _DSU_HPP, "test_main.cpp", _DSU_CPP_HARNESS, _DSU_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _DSU_RS_IFACE, "test_main.rs", _DSU_RS_HARNESS, _DSU_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _DSU_GO_IFACE, "harness_main.go", _DSU_GO_HARNESS, _DSU_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _DSU_PY_IFACE, "harness.py", _DSU_PY_HARNESS, _DSU_PY_REF),
        },
    ),
    "trie_prefix_counter": InterfaceTaskSpec(
        task_id="trie_prefix_counter",
        split="train",
        title="Lowercase ASCII Prefix Counter Trie",
        ticket=(
            "Implement the lowercase ASCII ('a'-'z') prefix trie declared below supporting insert, erase, "
            "exact count, and prefix count. Handle duplicate inserts and absent or invalid words safely, "
            "reclaiming zero-count nodes cleanly on erase."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "prefixtrie.h", _TRIE_H, "test_main.c", _TRIE_C_HARNESS, _TRIE_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "prefixtrie.hpp", _TRIE_HPP, "test_main.cpp", _TRIE_CPP_HARNESS, _TRIE_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _TRIE_RS_IFACE, "test_main.rs", _TRIE_RS_HARNESS, _TRIE_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _TRIE_GO_IFACE, "harness_main.go", _TRIE_GO_HARNESS, _TRIE_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _TRIE_PY_IFACE, "harness.py", _TRIE_PY_HARNESS, _TRIE_PY_REF),
        },
    ),
}


def register_batch_ds_tasks() -> None:
    """Register all 3 data-structure interface train tasks into INTERFACE_CATALOG."""
    INTERFACE_CATALOG.update(BATCH_DS_TASKS)


register_batch_ds_tasks()

__all__ = ["BATCH_DS_TASKS", "register_batch_ds_tasks"]

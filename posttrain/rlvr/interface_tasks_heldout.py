"""Strictly Held-Out Multi-Language Library Interface Tasks (C, C++, Rust, Go, Python).

Three unseen systems/CS library modules never used during training:
1. ``fixed_arena``: Generational Slot Pool Allocator (catches use-after-free & double-free in O(1)),
2. ``ordered_bst``: Balanced Ordered 64-bit Map / Tree (put/get/range_count/height via clean interface),
3. ``expr_tokenizer``: Precedence-Climbing 64-bit Integer Expression Evaluator with Error Status.
"""

from __future__ import annotations

from .interface_tasks import INTERFACE_CATALOG, InterfaceTaskSpec, LangInterfaceBundle

# ===========================================================================
# Held-Out Module 4: fixed_arena — Generational Slot Pool Allocator (O(1))
# ===========================================================================

_POOL_H = r"""
#ifndef SLOTPOOL_H
#define SLOTPOOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t index;
    uint32_t gen;
} Handle;

typedef struct SlotPool SlotPool;

/* Allocate a fixed-capacity generational slot pool (NULL if cap == 0). */
SlotPool *pool_create(size_t cap);
void pool_destroy(SlotPool *p);
size_t pool_live(const SlotPool *p);
/* Allocate a slot storing val and write handle to *out; return false if full. */
bool pool_alloc(SlotPool *p, int64_t val, Handle *out);
/* Read value for live handle h; return false on invalid/stale handle. */
bool pool_get(const SlotPool *p, Handle h, int64_t *out_val);
/* Free live handle h (invalidating stale copies); return false if invalid or double-free. */
bool pool_free(SlotPool *p, Handle h);

#endif
""".strip() + "\n"

_POOL_C_REF = r"""
#include "slotpool.h"

#include <stdlib.h>

typedef struct {
    int64_t val;
    uint32_t gen;
    uint32_t next_free;
    bool alive;
} Slot;

struct SlotPool {
    Slot *slots;
    size_t cap;
    size_t live;
    uint32_t free_head;
};

#define POOL_NONE UINT32_MAX

/**
 * Computes: allocates a fixed-capacity generational slot pool.
 * Takes: capacity cap.
 * Assumes: cap > 0 and fits in uint32_t index range.
 * Returns: pointer to SlotPool or NULL on failure.
 */
SlotPool *pool_create(size_t cap) {
    if (cap == 0 || cap >= (size_t)POOL_NONE) return NULL;
    SlotPool *p = (SlotPool *)calloc(1, sizeof(SlotPool));
    if (!p) return NULL;
    p->slots = (Slot *)calloc(cap, sizeof(Slot));
    if (!p->slots) {
        free(p);
        return NULL;
    }
    p->cap = cap;
    p->live = 0;
    p->free_head = 0;
    for (size_t i = 0; i < cap; i++) {
        p->slots[i].gen = 1;
        p->slots[i].next_free = (i + 1 < cap) ? (uint32_t)(i + 1) : POOL_NONE;
        p->slots[i].alive = false;
    }
    return p;
}

void pool_destroy(SlotPool *p) {
    if (!p) return;
    free(p->slots);
    free(p);
}

size_t pool_live(const SlotPool *p) {
    return p ? p->live : 0;
}

/**
 * Computes: allocates one slot in O(1) and stores val.
 * Takes: pool p, 64-bit val, output handle pointer out.
 * Assumes: p and out are non-null.
 * Returns: true on success, false if pool is full or invalid.
 */
bool pool_alloc(SlotPool *p, int64_t val, Handle *out) {
    if (!p || !out || p->free_head == POOL_NONE) return false;
    uint32_t idx = p->free_head;
    Slot *s = &p->slots[idx];
    p->free_head = s->next_free;
    s->val = val;
    s->alive = true;
    p->live++;
    out->index = idx;
    out->gen = s->gen;
    return true;
}

/**
 * Computes: retrieves stored value iff handle is live and matches current generation.
 * Takes: const pool p, handle h, output pointer out_val.
 * Assumes: p is initialized.
 * Returns: true if valid live handle, false otherwise.
 */
bool pool_get(const SlotPool *p, Handle h, int64_t *out_val) {
    if (!p || (size_t)h.index >= p->cap) return false;
    const Slot *s = &p->slots[h.index];
    if (!s->alive || s->gen != h.gen) return false;
    if (out_val) *out_val = s->val;
    return true;
}

/**
 * Computes: frees a live slot, bumping its generation to invalidate stale handles.
 * Takes: pool p and handle h.
 * Assumes: p is initialized.
 * Returns: true on first free, false on invalid or double-free.
 */
bool pool_free(SlotPool *p, Handle h) {
    if (!p || (size_t)h.index >= p->cap) return false;
    Slot *s = &p->slots[h.index];
    if (!s->alive || s->gen != h.gen) return false;
    s->alive = false;
    s->gen++;
    if (s->gen == 0) s->gen = 1;
    s->next_free = p->free_head;
    p->free_head = h.index;
    p->live--;
    return true;
}
""".strip() + "\n"

_POOL_C_HARNESS = r"""
#include "slotpool.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    assert(pool_create(0) == NULL);
    SlotPool *p = pool_create(3);
    Handle h1, h2, h3, h4;
    int64_t v = 0;
    assert(pool_alloc(p, 10000000000LL, &h1));
    assert(pool_alloc(p, -20000000000LL, &h2));
    assert(pool_alloc(p, 30, &h3));
    assert(!pool_alloc(p, 40, &h4));
    assert(pool_live(p) == 3);
    assert(pool_get(p, h1, &v) && v == 10000000000LL);
    assert(pool_free(p, h2));
    assert(!pool_free(p, h2));         /* double-free rejected */
    assert(!pool_get(p, h2, &v));      /* stale read rejected */
    assert(pool_alloc(p, 999, &h4));   /* reuses h2's slot with bumped gen */
    assert(!pool_get(p, h2, &v));      /* old handle STILL rejected after slot reuse! */
    assert(pool_get(p, h4, &v) && v == 999);
    pool_destroy(p);

    /* 50k churn stress test */
    SlotPool *big = pool_create(256);
    Handle live[256];
    size_t nlive = 0;
    for (int i = 0; i < 50000; i++) {
        if (nlive < 256 && (nlive < 64 || (i % 3 != 0))) {
            assert(pool_alloc(big, (int64_t)i * 1000003LL, &live[nlive]));
            nlive++;
        } else if (nlive > 0) {
            size_t k = (size_t)(i % (int)nlive);
            Handle old = live[k];
            assert(pool_free(big, old));
            assert(!pool_get(big, old, &v));
            live[k] = live[--nlive];
        }
    }
    assert(pool_live(big) == nlive);
    pool_destroy(big);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_POOL_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

struct Handle {
    std::uint32_t index;
    std::uint32_t gen;
};

class SlotPool {
public:
    /* Throw std::invalid_argument if cap == 0. */
    explicit SlotPool(std::size_t cap);
    std::size_t live() const noexcept;
    std::optional<Handle> alloc(std::int64_t val);
    std::optional<std::int64_t> get(Handle h) const noexcept;
    bool free(Handle h) noexcept;

private:
    struct Slot {
        std::int64_t val = 0;
        std::uint32_t gen = 1;
        std::uint32_t next_free = 0;
        bool alive = false;
    };
    std::vector<Slot> slots_;
    std::size_t live_ = 0;
    std::uint32_t free_head_ = 0;
};
""".strip() + "\n"

_POOL_CPP_REF = r"""
#include "slotpool.hpp"

#include <limits>
#include <stdexcept>

static constexpr std::uint32_t kPoolNone = std::numeric_limits<std::uint32_t>::max();

/**
 * Computes: initializes a fixed-capacity generational slot pool.
 * Takes: positive cap.
 * Assumes: cap > 0, else throws std::invalid_argument.
 * Returns: initialized SlotPool.
 */
SlotPool::SlotPool(std::size_t cap) : slots_(cap) {
    if (cap == 0 || cap >= kPoolNone) {
        throw std::invalid_argument("capacity must be positive");
    }
    free_head_ = 0;
    for (std::size_t i = 0; i < cap; ++i) {
        slots_[i].gen = 1;
        slots_[i].next_free = (i + 1 < cap) ? static_cast<std::uint32_t>(i + 1) : kPoolNone;
        slots_[i].alive = false;
    }
}

std::size_t SlotPool::live() const noexcept { return live_; }

/**
 * Computes: allocates one slot in O(1) storing val.
 * Takes: 64-bit val.
 * Assumes: valid pool state.
 * Returns: Handle if space remains, else std::nullopt.
 */
std::optional<Handle> SlotPool::alloc(std::int64_t val) {
    if (free_head_ == kPoolNone) return std::nullopt;
    const std::uint32_t idx = free_head_;
    Slot &s = slots_[idx];
    free_head_ = s.next_free;
    s.val = val;
    s.alive = true;
    ++live_;
    return Handle{idx, s.gen};
}

/**
 * Computes: reads slot value iff handle is live and matches generation.
 * Takes: Handle h.
 * Assumes: valid pool state.
 * Returns: std::optional<int64_t>.
 */
std::optional<std::int64_t> SlotPool::get(Handle h) const noexcept {
    if (h.index >= slots_.size()) return std::nullopt;
    const Slot &s = slots_[h.index];
    if (!s.alive || s.gen != h.gen) return std::nullopt;
    return s.val;
}

/**
 * Computes: frees live slot and increments its generation to block use-after-free.
 * Takes: Handle h.
 * Assumes: valid pool state.
 * Returns: true if freed, false on invalid or double-free.
 */
bool SlotPool::free(Handle h) noexcept {
    if (h.index >= slots_.size()) return false;
    Slot &s = slots_[h.index];
    if (!s.alive || s.gen != h.gen) return false;
    s.alive = false;
    s.gen = (s.gen + 1 == 0) ? 1 : s.gen + 1;
    s.next_free = free_head_;
    free_head_ = h.index;
    --live_;
    return true;
}
""".strip() + "\n"

_POOL_CPP_HARNESS = r"""
#include "slotpool.hpp"
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    bool threw = false;
    try { SlotPool bad(0); (void)bad; } catch (const std::invalid_argument &) { threw = true; }
    assert(threw);

    SlotPool p(3);
    auto h1 = p.alloc(10000000000LL);
    auto h2 = p.alloc(-20000000000LL);
    auto h3 = p.alloc(30);
    assert(h1 && h2 && h3 && !p.alloc(40) && p.live() == 3);
    assert(p.get(*h1) == 10000000000LL);
    assert(p.free(*h2) && !p.free(*h2) && !p.get(*h2));
    auto h4 = p.alloc(999);
    assert(h4 && !p.get(*h2) && p.get(*h4) == 999);

    SlotPool big(256);
    std::vector<Handle> live;
    for (int i = 0; i < 50000; ++i) {
        if (live.size() < 256 && (live.size() < 64 || (i % 3 != 0))) {
            auto h = big.alloc(static_cast<std::int64_t>(i) * 1000003LL);
            assert(h.has_value());
            live.push_back(*h);
        } else if (!live.empty()) {
            std::size_t k = static_cast<std::size_t>(i) % live.size();
            Handle old = live[k];
            assert(big.free(old) && !big.get(old));
            live[k] = live.back();
            live.pop_back();
        }
    }
    assert(big.live() == live.size());
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_POOL_RS_IFACE = r"""
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Handle {
    pub index: u32,
    pub gen: u32,
}

pub struct SlotPool { /* private fields */ }

impl SlotPool {
    pub fn new(cap: usize) -> Option<Self>;
    pub fn live(&self) -> usize;
    pub fn alloc(&mut self, val: i64) -> Option<Handle>;
    pub fn get(&self, h: Handle) -> Option<i64>;
    pub fn free(&mut self, h: Handle) -> bool;
}
""".strip() + "\n"

_POOL_RS_REF = r"""
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Handle {
    pub index: u32,
    pub gen: u32,
}

struct Slot {
    val: i64,
    gen: u32,
    next_free: Option<u32>,
    alive: bool,
}

pub struct SlotPool {
    slots: Vec<Slot>,
    live: usize,
    free_head: Option<u32>,
}

impl SlotPool {
    /// Computes: initializes a fixed-capacity generational slot pool.
    /// Takes: capacity cap.
    /// Assumes: cap > 0, else returns None.
    /// Returns: Option<SlotPool>.
    pub fn new(cap: usize) -> Option<Self> {
        if cap == 0 || cap >= u32::MAX as usize {
            return None;
        }
        let mut slots = Vec::with_capacity(cap);
        for i in 0..cap {
            slots.push(Slot {
                val: 0,
                gen: 1,
                next_free: if i + 1 < cap { Some((i + 1) as u32) } else { None },
                alive: false,
            });
        }
        Some(Self { slots, live: 0, free_head: Some(0) })
    }

    pub fn live(&self) -> usize {
        self.live
    }

    /// Computes: allocates one slot in O(1) storing val.
    /// Takes: 64-bit val.
    /// Assumes: valid pool state.
    /// Returns: Option<Handle>.
    pub fn alloc(&mut self, val: i64) -> Option<Handle> {
        let idx = self.free_head?;
        let s = &mut self.slots[idx as usize];
        self.free_head = s.next_free;
        s.val = val;
        s.alive = true;
        self.live += 1;
        Some(Handle { index: idx, gen: s.gen })
    }

    /// Computes: looks up slot value iff handle is live and generation matches.
    /// Takes: Handle h.
    /// Assumes: valid pool state.
    /// Returns: Option<i64>.
    pub fn get(&self, h: Handle) -> Option<i64> {
        let s = self.slots.get(h.index as usize)?;
        if !s.alive || s.gen != h.gen {
            return None;
        }
        Some(s.val)
    }

    /// Computes: frees live slot and bumps generation to invalidate stale handles.
    /// Takes: Handle h.
    /// Assumes: valid pool state.
    /// Returns: true on first free, false on invalid or double-free.
    pub fn free(&mut self, h: Handle) -> bool {
        let Some(s) = self.slots.get_mut(h.index as usize) else {
            return false;
        };
        if !s.alive || s.gen != h.gen {
            return false;
        }
        s.alive = false;
        s.gen = s.gen.wrapping_add(1).max(1);
        s.next_free = self.free_head;
        self.free_head = Some(h.index);
        self.live -= 1;
        true
    }
}
""".strip() + "\n"

_POOL_RS_HARNESS = r"""
mod candidate;
use candidate::{Handle, SlotPool};

fn main() {
    assert!(SlotPool::new(0).is_none());
    let mut p = SlotPool::new(3).unwrap();
    let h1 = p.alloc(10_000_000_000).unwrap();
    let h2 = p.alloc(-20_000_000_000).unwrap();
    let h3 = p.alloc(30).unwrap();
    assert!(p.alloc(40).is_none() && p.live() == 3);
    assert_eq!(p.get(h1), Some(10_000_000_000));
    assert!(p.free(h2) && !p.free(h2) && p.get(h2).is_none());
    let h4 = p.alloc(999).unwrap();
    assert!(p.get(h2).is_none() && p.get(h4) == Some(999) && p.get(h3) == Some(30));

    let mut big = SlotPool::new(256).unwrap();
    let mut live: Vec<Handle> = Vec::new();
    for i in 0..50_000usize {
        if live.len() < 256 && (live.len() < 64 || i % 3 != 0) {
            live.push(big.alloc(i as i64 * 1_000_003).unwrap());
        } else if !live.is_empty() {
            let k = i % live.len();
            let old = live.swap_remove(k);
            assert!(big.free(old) && big.get(old).is_none());
        }
    }
    assert_eq!(big.live(), live.len());
    println!("OK");
}
""".strip() + "\n"

_POOL_GO_IFACE = r"""
package main

// Handle identifies a slot with generation check (do NOT define func main).
type Handle struct {
	Index uint32
	Gen   uint32
}

type SlotPool struct { /* fields */ }

func NewSlotPool(cap int) (*SlotPool, error)
func (p *SlotPool) Live() int
func (p *SlotPool) Alloc(val int64) (Handle, bool)
func (p *SlotPool) Get(h Handle) (int64, bool)
func (p *SlotPool) Free(h Handle) bool
""".strip() + "\n"

_POOL_GO_REF = r"""
package main

import (
	"errors"
	"math"
)

type Handle struct {
	Index uint32
	Gen   uint32
}

type poolSlot struct {
	val      int64
	gen      uint32
	nextFree uint32
	alive    bool
}

type SlotPool struct {
	slots    []poolSlot
	live     int
	freeHead uint32
}

const poolNone uint32 = math.MaxUint32

// NewSlotPool computes a fixed-capacity generational slot pool.
// Takes: cap capacity. Assumes: cap > 0. Returns: initialized pointer or error.
func NewSlotPool(cap int) (*SlotPool, error) {
	if cap <= 0 || cap >= int(poolNone) {
		return nil, errors.New("capacity must be positive")
	}
	slots := make([]poolSlot, cap)
	for i := 0; i < cap; i++ {
		nxt := poolNone
		if i+1 < cap {
			nxt = uint32(i + 1)
		}
		slots[i] = poolSlot{gen: 1, nextFree: nxt}
	}
	return &SlotPool{slots: slots, freeHead: 0}, nil
}

func (p *SlotPool) Live() int { return p.live }

// Alloc computes O(1) allocation of one slot storing val.
// Takes: 64-bit val. Assumes: receiver initialized. Returns: Handle and ok flag.
func (p *SlotPool) Alloc(val int64) (Handle, bool) {
	if p.freeHead == poolNone {
		return Handle{}, false
	}
	idx := p.freeHead
	s := &p.slots[idx]
	p.freeHead = s.nextFree
	s.val = val
	s.alive = true
	p.live++
	return Handle{Index: idx, Gen: s.gen}, true
}

// Get computes lookup of live handle h matching its slot generation.
// Takes: Handle h. Assumes: receiver initialized. Returns: value and ok flag.
func (p *SlotPool) Get(h Handle) (int64, bool) {
	if int(h.Index) >= len(p.slots) {
		return 0, false
	}
	s := &p.slots[h.Index]
	if !s.alive || s.gen != h.Gen {
		return 0, false
	}
	return s.val, true
}

// Free computes O(1) deallocation and bumps generation to invalidate stale handles.
// Takes: Handle h. Assumes: receiver initialized. Returns: true on first free.
func (p *SlotPool) Free(h Handle) bool {
	if int(h.Index) >= len(p.slots) {
		return false
	}
	s := &p.slots[h.Index]
	if !s.alive || s.gen != h.Gen {
		return false
	}
	s.alive = false
	s.gen++
	if s.gen == 0 {
		s.gen = 1
	}
	s.nextFree = p.freeHead
	p.freeHead = h.Index
	p.live--
	return true
}
""".strip() + "\n"

_POOL_GO_HARNESS = r"""
package main

import (
	"fmt"
	"os"
)

func must(cond bool, msg string) {
	if !cond {
		fmt.Fprintln(os.Stderr, "FAIL:", msg)
		os.Exit(1)
	}
}

func main() {
	_, err := NewSlotPool(0)
	must(err != nil, "cap0")
	p, err := NewSlotPool(3)
	must(err == nil, "init")
	h1, ok1 := p.Alloc(10000000000)
	h2, ok2 := p.Alloc(-20000000000)
	_, ok3 := p.Alloc(30)
	_, ok4 := p.Alloc(40)
	must(ok1 && ok2 && ok3 && !ok4 && p.Live() == 3, "allocs")
	v, ok := p.Get(h1)
	must(ok && v == 10000000000, "get1")
	must(p.Free(h2) && !p.Free(h2), "free2")
	_, ok = p.Get(h2)
	must(!ok, "stale1")
	h4, ok := p.Alloc(999)
	must(ok, "reuse")
	_, ok = p.Get(h2)
	must(!ok, "stale2")
	v, ok = p.Get(h4)
	must(ok && v == 999, "get4")

	big, _ := NewSlotPool(256)
	live := make([]Handle, 0, 256)
	for i := 0; i < 50000; i++ {
		if len(live) < 256 && (len(live) < 64 || i%3 != 0) {
			h, ok := big.Alloc(int64(i) * 1000003)
			must(ok, "bigalloc")
			live = append(live, h)
		} else if len(live) > 0 {
			k := i % len(live)
			old := live[k]
			must(big.Free(old), "bigfree")
			_, ok := big.Get(old)
			must(!ok, "bigstale")
			live[k] = live[len(live)-1]
			live = live[:len(live)-1]
		}
	}
	must(big.Live() == len(live), "biglive")
	fmt.Println("OK")
}
""".strip() + "\n"

_POOL_PY_IFACE = r"""
class SlotPool:
    def __init__(self, cap: int) -> None: ...  # Raise ValueError if cap <= 0
    @property
    def live(self) -> int: ...
    def alloc(self, val: int) -> tuple[int, int] | None: ...      # Return (index, gen) or None if full
    def get(self, handle: tuple[int, int]) -> int | None: ...     # Return val or None if stale/invalid
    def free(self, handle: tuple[int, int]) -> bool: ...          # Return True on first free, False on stale/double-free
""".strip() + "\n"

_POOL_PY_REF = r'''
class SlotPool:
    """Fixed-capacity O(1) generational slot pool rejecting stale/double-free handles."""

    def __init__(self, cap: int) -> None:
        """Computes: initializes fixed-size generational slot storage and free stack.
        Takes: positive capacity cap.
        Assumes: cap > 0, else raises ValueError.
        Returns: None.
        """
        if cap <= 0:
            raise ValueError("capacity must be positive")
        self._cap = cap
        self._vals = [0] * cap
        self._gens = [1] * cap
        self._alive = [False] * cap
        self._free_stack = list(range(cap - 1, -1, -1))
        self._live = 0

    @property
    def live(self) -> int:
        return self._live

    def alloc(self, val: int) -> tuple[int, int] | None:
        """Computes: allocates a slot in O(1) storing val.
        Takes: integer val.
        Assumes: pool initialized.
        Returns: (index, gen) handle tuple or None if full.
        """
        if not self._free_stack:
            return None
        idx = self._free_stack.pop()
        self._vals[idx] = val
        self._alive[idx] = True
        self._live += 1
        return (idx, self._gens[idx])

    def get(self, handle: tuple[int, int]) -> int | None:
        """Computes: retrieves value iff handle refers to a live slot of matching generation.
        Takes: (index, gen) handle tuple.
        Assumes: valid 2-tuple of ints.
        Returns: stored value or None.
        """
        idx, gen = handle
        if idx < 0 or idx >= self._cap or not self._alive[idx] or self._gens[idx] != gen:
            return None
        return self._vals[idx]

    def free(self, handle: tuple[int, int]) -> bool:
        """Computes: frees live slot and bumps generation to invalidate stale handles.
        Takes: (index, gen) handle tuple.
        Assumes: valid 2-tuple of ints.
        Returns: True if freed, False if stale or invalid.
        """
        idx, gen = handle
        if idx < 0 or idx >= self._cap or not self._alive[idx] or self._gens[idx] != gen:
            return False
        self._alive[idx] = False
        self._gens[idx] += 1
        self._free_stack.append(idx)
        self._live -= 1
        return True
'''.strip() + "\n"

_POOL_PY_HARNESS = r"""
import candidate
SlotPool = candidate.SlotPool
try:
    SlotPool(0)
    raise AssertionError("cap0")
except ValueError:
    pass
p = SlotPool(3)
h1 = p.alloc(10_000_000_000)
h2 = p.alloc(-20_000_000_000)
h3 = p.alloc(30)
assert h1 and h2 and h3 and p.alloc(40) is None and p.live == 3
assert p.get(h1) == 10_000_000_000
assert p.free(h2) and not p.free(h2) and p.get(h2) is None
h4 = p.alloc(999)
assert h4 and p.get(h2) is None and p.get(h4) == 999

big = SlotPool(256)
live = []
for i in range(40000):
    if len(live) < 256 and (len(live) < 64 or i % 3 != 0):
        h = big.alloc(i * 1_000_003)
        assert h is not None
        live.append(h)
    elif live:
        k = i % len(live)
        old = live[k]
        assert big.free(old) and big.get(old) is None
        live[k] = live[-1]
        live.pop()
assert big.live == len(live)
print("OK")
""".strip() + "\n"


# ===========================================================================
# Held-Out Module 5: ordered_bst — Self-Balancing Ordered 64-bit Map (AVL)
# ===========================================================================

_MAP_H = r"""
#ifndef ORDEREDMAP_H
#define ORDEREDMAP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct OrderedMap OrderedMap;

OrderedMap *omap_create(void);
void omap_destroy(OrderedMap *m);
size_t omap_len(const OrderedMap *m);
/* Insert or update key->val while maintaining O(log N) height even on sorted inserts. */
bool omap_put(OrderedMap *m, int64_t key, int64_t val);
bool omap_get(const OrderedMap *m, int64_t key, int64_t *out_val);
/* Count keys k satisfying lo <= k <= hi in O(log N + k) or O(log N) via subtree sizes. */
size_t omap_range_count(const OrderedMap *m, int64_t lo, int64_t hi);
/* Return height in edges (0 for empty or 1-node tree). */
size_t omap_height(const OrderedMap *m);

#endif
""".strip() + "\n"

_MAP_C_REF = r"""
#include "orderedmap.h"

#include <stdlib.h>

typedef struct Node {
    int64_t key;
    int64_t val;
    int h;
    size_t sz;
    struct Node *left;
    struct Node *right;
} Node;

struct OrderedMap {
    Node *root;
};

static int node_h(const Node *n) { return n ? n->h : 0; }
static size_t node_sz(const Node *n) { return n ? n->sz : 0; }

static void pull(Node *n) {
    int lh = node_h(n->left), rh = node_h(n->right);
    n->h = 1 + (lh > rh ? lh : rh);
    n->sz = 1 + node_sz(n->left) + node_sz(n->right);
}

static Node *rot_right(Node *y) {
    Node *x = y->left;
    y->left = x->right;
    x->right = y;
    pull(y);
    pull(x);
    return x;
}

static Node *rot_left(Node *x) {
    Node *y = x->right;
    x->right = y->left;
    y->left = x;
    pull(x);
    pull(y);
    return y;
}

static Node *rebalance(Node *n) {
    pull(n);
    int bf = node_h(n->left) - node_h(n->right);
    if (bf > 1) {
        if (node_h(n->left->left) < node_h(n->left->right)) {
            n->left = rot_left(n->left);
        }
        return rot_right(n);
    }
    if (bf < -1) {
        if (node_h(n->right->right) < node_h(n->right->left)) {
            n->right = rot_right(n->right);
        }
        return rot_left(n);
    }
    return n;
}

static Node *insert_node(Node *n, int64_t key, int64_t val, bool *ok) {
    if (!n) {
        Node *fresh = (Node *)calloc(1, sizeof(Node));
        if (!fresh) {
            *ok = false;
            return NULL;
        }
        fresh->key = key;
        fresh->val = val;
        fresh->h = 1;
        fresh->sz = 1;
        return fresh;
    }
    if (key < n->key) n->left = insert_node(n->left, key, val, ok);
    else if (key > n->key) n->right = insert_node(n->right, key, val, ok);
    else {
        n->val = val;
        return n;
    }
    return rebalance(n);
}

static void free_nodes(Node *n) {
    if (!n) return;
    free_nodes(n->left);
    free_nodes(n->right);
    free(n);
}

static size_t count_le(const Node *n, int64_t bound) {
    size_t total = 0;
    while (n) {
        if (n->key <= bound) {
            total += node_sz(n->left) + 1;
            n = n->right;
        } else {
            n = n->left;
        }
    }
    return total;
}

/**
 * Computes: creates an empty AVL-balanced 64-bit ordered map.
 * Takes: void.
 * Assumes: heap memory available.
 * Returns: pointer to OrderedMap or NULL.
 */
OrderedMap *omap_create(void) {
    return (OrderedMap *)calloc(1, sizeof(OrderedMap));
}

void omap_destroy(OrderedMap *m) {
    if (!m) return;
    free_nodes(m->root);
    free(m);
}

size_t omap_len(const OrderedMap *m) {
    return m ? node_sz(m->root) : 0;
}

/**
 * Computes: inserts or updates key->val while maintaining AVL balance.
 * Takes: map m, 64-bit key and val.
 * Assumes: m is initialized.
 * Returns: true on success, false on allocation failure.
 */
bool omap_put(OrderedMap *m, int64_t key, int64_t val) {
    if (!m) return false;
    bool ok = true;
    m->root = insert_node(m->root, key, val, &ok);
    return ok;
}

/**
 * Computes: looks up key in O(log N).
 * Takes: const map m, 64-bit key, optional out_val.
 * Assumes: m is initialized.
 * Returns: true if present, false otherwise.
 */
bool omap_get(const OrderedMap *m, int64_t key, int64_t *out_val) {
    const Node *cur = m ? m->root : NULL;
    while (cur) {
        if (key < cur->key) cur = cur->left;
        else if (key > cur->key) cur = cur->right;
        else {
            if (out_val) *out_val = cur->val;
            return true;
        }
    }
    return false;
}

/**
 * Computes: counts stored keys within inclusive [lo, hi] in O(log N).
 * Takes: const map m, bounds lo and hi.
 * Assumes: arbitrary signed 64-bit bounds.
 * Returns: number of keys in [lo, hi].
 */
size_t omap_range_count(const OrderedMap *m, int64_t lo, int64_t hi) {
    if (!m || !m->root || lo > hi) return 0;
    size_t up = count_le(m->root, hi);
    if (lo == INT64_MIN) return up;
    return up - count_le(m->root, lo - 1);
}

size_t omap_height(const OrderedMap *m) {
    if (!m || !m->root) return 0;
    return (size_t)(m->root->h - 1);
}
""".strip() + "\n"

_MAP_C_HARNESS = r"""
#include "orderedmap.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    OrderedMap *m = omap_create();
    int64_t v = 0;
    assert(omap_len(m) == 0 && omap_height(m) == 0);
    assert(omap_put(m, 5000000000LL, 11));
    assert(omap_len(m) == 1 && omap_height(m) == 0);
    assert(omap_put(m, 5000000000LL, 22) && omap_len(m) == 1);
    assert(omap_get(m, 5000000000LL, &v) && v == 22);
    omap_destroy(m);

    /* Adversarial ascending insert of 10,000 keys must stay O(log N) balanced! */
    OrderedMap *big = omap_create();
    for (int64_t i = 0; i < 10000; i++) {
        assert(omap_put(big, i * 1000000LL - 5000000000LL, i * 7));
    }
    assert(omap_len(big) == 10000);
    assert(omap_height(big) <= 20);
    assert(omap_get(big, 0, &v) && v == 5000 * 7);
    assert(omap_range_count(big, 0, 999000000LL) == 1000);
    assert(omap_range_count(big, 10, 5) == 0);
    omap_destroy(big);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_MAP_HPP = r"""
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

class OrderedMap {
public:
    OrderedMap();
    ~OrderedMap();
    OrderedMap(const OrderedMap &) = delete;
    OrderedMap &operator=(const OrderedMap &) = delete;

    std::size_t len() const noexcept;
    /* Insert or update key->val while maintaining O(log N) height on sorted inserts. */
    void put(std::int64_t key, std::int64_t val);
    std::optional<std::int64_t> get(std::int64_t key) const noexcept;
    /* Count stored keys in inclusive [lo, hi]. */
    std::size_t range_count(std::int64_t lo, std::int64_t hi) const noexcept;
    /* Tree height in edges (0 for empty or 1-node tree). */
    std::size_t height() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
""".strip() + "\n"

_MAP_CPP_REF = r"""
#include "orderedmap.hpp"

#include <algorithm>
#include <limits>

namespace {

struct Node {
    std::int64_t key;
    std::int64_t val;
    int h = 1;
    std::size_t sz = 1;
    std::unique_ptr<Node> left;
    std::unique_ptr<Node> right;
};

int node_h(const std::unique_ptr<Node> &n) noexcept { return n ? n->h : 0; }
std::size_t node_sz(const std::unique_ptr<Node> &n) noexcept { return n ? n->sz : 0; }

void pull(Node *n) noexcept {
    n->h = 1 + std::max(node_h(n->left), node_h(n->right));
    n->sz = 1 + node_sz(n->left) + node_sz(n->right);
}

std::unique_ptr<Node> rot_right(std::unique_ptr<Node> y) noexcept {
    auto x = std::move(y->left);
    y->left = std::move(x->right);
    pull(y.get());
    x->right = std::move(y);
    pull(x.get());
    return x;
}

std::unique_ptr<Node> rot_left(std::unique_ptr<Node> x) noexcept {
    auto y = std::move(x->right);
    x->right = std::move(y->left);
    pull(x.get());
    y->left = std::move(x);
    pull(y.get());
    return y;
}

std::unique_ptr<Node> rebalance(std::unique_ptr<Node> n) noexcept {
    pull(n.get());
    const int bf = node_h(n->left) - node_h(n->right);
    if (bf > 1) {
        if (node_h(n->left->left) < node_h(n->left->right)) {
            n->left = rot_left(std::move(n->left));
        }
        return rot_right(std::move(n));
    }
    if (bf < -1) {
        if (node_h(n->right->right) < node_h(n->right->left)) {
            n->right = rot_right(std::move(n->right));
        }
        return rot_left(std::move(n));
    }
    return n;
}

std::unique_ptr<Node> insert_node(std::unique_ptr<Node> n, std::int64_t key, std::int64_t val) {
    if (!n) {
        return std::make_unique<Node>(Node{key, val, 1, 1, nullptr, nullptr});
    }
    if (key < n->key) n->left = insert_node(std::move(n->left), key, val);
    else if (key > n->key) n->right = insert_node(std::move(n->right), key, val);
    else {
        n->val = val;
        return n;
    }
    return rebalance(std::move(n));
}

std::size_t count_le(const Node *n, std::int64_t bound) noexcept {
    std::size_t total = 0;
    while (n) {
        if (n->key <= bound) {
            total += node_sz(n->left) + 1;
            n = n->right.get();
        } else {
            n = n->left.get();
        }
    }
    return total;
}

}  // namespace

struct OrderedMap::Impl {
    std::unique_ptr<Node> root;
};

OrderedMap::OrderedMap() : impl_(std::make_unique<Impl>()) {}
OrderedMap::~OrderedMap() = default;

std::size_t OrderedMap::len() const noexcept { return node_sz(impl_->root); }

/**
 * Computes: inserts or updates key->val in AVL-balanced O(log N) time.
 * Takes: 64-bit key and val.
 * Assumes: valid map state.
 * Returns: void.
 */
void OrderedMap::put(std::int64_t key, std::int64_t val) {
    impl_->root = insert_node(std::move(impl_->root), key, val);
}

/**
 * Computes: looks up key in O(log N).
 * Takes: 64-bit key.
 * Assumes: valid map state.
 * Returns: std::optional<int64_t>.
 */
std::optional<std::int64_t> OrderedMap::get(std::int64_t key) const noexcept {
    const Node *cur = impl_->root.get();
    while (cur) {
        if (key < cur->key) cur = cur->left.get();
        else if (key > cur->key) cur = cur->right.get();
        else return cur->val;
    }
    return std::nullopt;
}

/**
 * Computes: counts stored keys within inclusive [lo, hi] in O(log N).
 * Takes: lo and hi bounds.
 * Assumes: arbitrary 64-bit bounds.
 * Returns: count of keys in range.
 */
std::size_t OrderedMap::range_count(std::int64_t lo, std::int64_t hi) const noexcept {
    if (!impl_->root || lo > hi) return 0;
    const std::size_t up = count_le(impl_->root.get(), hi);
    if (lo == std::numeric_limits<std::int64_t>::min()) return up;
    return up - count_le(impl_->root.get(), lo - 1);
}

std::size_t OrderedMap::height() const noexcept {
    return impl_->root ? static_cast<std::size_t>(impl_->root->h - 1) : 0;
}
""".strip() + "\n"

_MAP_CPP_HARNESS = r"""
#include "orderedmap.hpp"
#include <cassert>
#include <iostream>

int main() {
    OrderedMap m;
    assert(m.len() == 0 && m.height() == 0);
    m.put(5000000000LL, 11);
    assert(m.len() == 1 && m.height() == 0);
    m.put(5000000000LL, 22);
    assert(m.len() == 1 && m.get(5000000000LL) == 22);

    OrderedMap big;
    for (std::int64_t i = 0; i < 10000; ++i) {
        big.put(i * 1000000LL - 5000000000LL, i * 7);
    }
    assert(big.len() == 10000 && big.height() <= 20);
    assert(big.get(0) == 5000 * 7);
    assert(big.range_count(0, 999000000LL) == 1000 && big.range_count(10, 5) == 0);
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_MAP_RS_IFACE = r"""
pub struct OrderedMap { /* private fields */ }

impl OrderedMap {
    pub fn new() -> Self;
    pub fn len(&self) -> usize;
    /// Insert or update key->val keeping O(log N) height even on ascending inserts.
    pub fn put(&mut self, key: i64, val: i64);
    pub fn get(&self, key: i64) -> Option<i64>;
    /// Count keys in inclusive [lo, hi].
    pub fn range_count(&self, lo: i64, hi: i64) -> usize;
    /// Height in edges (0 for empty or 1-node tree).
    pub fn height(&self) -> usize;
}
""".strip() + "\n"

_MAP_RS_REF = r"""
struct Node {
    key: i64,
    val: i64,
    h: i32,
    sz: usize,
    left: Option<Box<Node>>,
    right: Option<Box<Node>>,
}

pub struct OrderedMap {
    root: Option<Box<Node>>,
}

fn node_h(n: &Option<Box<Node>>) -> i32 {
    n.as_ref().map_or(0, |x| x.h)
}

fn node_sz(n: &Option<Box<Node>>) -> usize {
    n.as_ref().map_or(0, |x| x.sz)
}

fn pull(n: &mut Node) {
    n.h = 1 + node_h(&n.left).max(node_h(&n.right));
    n.sz = 1 + node_sz(&n.left) + node_sz(&n.right);
}

fn rot_right(mut y: Box<Node>) -> Box<Node> {
    let mut x = y.left.take().unwrap();
    y.left = x.right.take();
    pull(&mut y);
    x.right = Some(y);
    pull(&mut x);
    x
}

fn rot_left(mut x: Box<Node>) -> Box<Node> {
    let mut y = x.right.take().unwrap();
    x.right = y.left.take();
    pull(&mut x);
    y.left = Some(x);
    pull(&mut y);
    y
}

fn rebalance(mut n: Box<Node>) -> Box<Node> {
    pull(&mut n);
    let bf = node_h(&n.left) - node_h(&n.right);
    if bf > 1 {
        let left = n.left.take().unwrap();
        n.left = Some(if node_h(&left.left) < node_h(&left.right) { rot_left(left) } else { left });
        return rot_right(n);
    }
    if bf < -1 {
        let right = n.right.take().unwrap();
        n.right = Some(if node_h(&right.right) < node_h(&right.left) { rot_right(right) } else { right });
        return rot_left(n);
    }
    n
}

fn insert_node(node: Option<Box<Node>>, key: i64, val: i64) -> Box<Node> {
    let Some(mut n) = node else {
        return Box::new(Node { key, val, h: 1, sz: 1, left: None, right: None });
    };
    if key < n.key {
        n.left = Some(insert_node(n.left.take(), key, val));
    } else if key > n.key {
        n.right = Some(insert_node(n.right.take(), key, val));
    } else {
        n.val = val;
        return n;
    }
    rebalance(n)
}

fn count_le(mut cur: Option<&Box<Node>>, bound: i64) -> usize {
    let mut total = 0;
    while let Some(n) = cur {
        if n.key <= bound {
            total += node_sz(&n.left) + 1;
            cur = n.right.as_ref();
        } else {
            cur = n.left.as_ref();
        }
    }
    total
}

impl OrderedMap {
    pub fn new() -> Self {
        Self { root: None }
    }

    pub fn len(&self) -> usize {
        node_sz(&self.root)
    }

    /// Computes: inserts or updates key->val keeping AVL balance.
    /// Takes: 64-bit key and val.
    /// Assumes: valid map state.
    /// Returns: ().
    pub fn put(&mut self, key: i64, val: i64) {
        self.root = Some(insert_node(self.root.take(), key, val));
    }

    /// Computes: looks up key in O(log N).
    /// Takes: 64-bit key.
    /// Assumes: valid map state.
    /// Returns: Option<i64>.
    pub fn get(&self, key: i64) -> Option<i64> {
        let mut cur = self.root.as_ref();
        while let Some(n) = cur {
            if key < n.key {
                cur = n.left.as_ref();
            } else if key > n.key {
                cur = n.right.as_ref();
            } else {
                return Some(n.val);
            }
        }
        None
    }

    /// Computes: counts keys in inclusive [lo, hi] in O(log N).
    /// Takes: bounds lo and hi.
    /// Assumes: arbitrary 64-bit bounds.
    /// Returns: count of keys in range.
    pub fn range_count(&self, lo: i64, hi: i64) -> usize {
        if self.root.is_none() || lo > hi {
            return 0;
        }
        let up = count_le(self.root.as_ref(), hi);
        if lo == i64::MIN {
            return up;
        }
        up - count_le(self.root.as_ref(), lo - 1)
    }

    pub fn height(&self) -> usize {
        self.root.as_ref().map_or(0, |n| (n.h - 1) as usize)
    }
}
""".strip() + "\n"

_MAP_RS_HARNESS = r"""
mod candidate;
use candidate::OrderedMap;

fn main() {
    let mut m = OrderedMap::new();
    assert_eq!(m.len(), 0);
    assert_eq!(m.height(), 0);
    m.put(5_000_000_000, 11);
    assert_eq!(m.len(), 1);
    assert_eq!(m.height(), 0);
    m.put(5_000_000_000, 22);
    assert_eq!(m.len(), 1);
    assert_eq!(m.get(5_000_000_000), Some(22));

    let mut big = OrderedMap::new();
    for i in 0..10_000i64 {
        big.put(i * 1_000_000 - 5_000_000_000, i * 7);
    }
    assert_eq!(big.len(), 10_000);
    assert!(big.height() <= 20);
    assert_eq!(big.get(0), Some(5000 * 7));
    assert_eq!(big.range_count(0, 999_000_000), 1000);
    assert_eq!(big.range_count(10, 5), 0);
    println!("OK");
}
""".strip() + "\n"

_MAP_GO_IFACE = r"""
package main

// OrderedMap is a self-balancing 64-bit ordered tree map (do NOT define func main).
type OrderedMap struct { /* fields */ }

func NewOrderedMap() *OrderedMap
func (m *OrderedMap) Len() int
func (m *OrderedMap) Put(key, val int64)
func (m *OrderedMap) Get(key int64) (int64, bool)
func (m *OrderedMap) RangeCount(lo, hi int64) int
func (m *OrderedMap) Height() int // Edges on longest root-to-leaf path (0 for empty or 1-node)
""".strip() + "\n"

_MAP_GO_REF = r"""
package main

import "math"

type avlNode struct {
	key   int64
	val   int64
	h     int
	sz    int
	left  *avlNode
	right *avlNode
}

type OrderedMap struct {
	root *avlNode
}

func NewOrderedMap() *OrderedMap { return &OrderedMap{} }

func nodeH(n *avlNode) int {
	if n == nil {
		return 0
	}
	return n.h
}

func nodeSz(n *avlNode) int {
	if n == nil {
		return 0
	}
	return n.sz
}

func pullAvl(n *avlNode) {
	lh, rh := nodeH(n.left), nodeH(n.right)
	if lh > rh {
		n.h = 1 + lh
	} else {
		n.h = 1 + rh
	}
	n.sz = 1 + nodeSz(n.left) + nodeSz(n.right)
}

func rotRight(y *avlNode) *avlNode {
	x := y.left
	y.left = x.right
	x.right = y
	pullAvl(y)
	pullAvl(x)
	return x
}

func rotLeft(x *avlNode) *avlNode {
	y := x.right
	x.right = y.left
	y.left = x
	pullAvl(x)
	pullAvl(y)
	return y
}

func rebalanceAvl(n *avlNode) *avlNode {
	pullAvl(n)
	bf := nodeH(n.left) - nodeH(n.right)
	if bf > 1 {
		if nodeH(n.left.left) < nodeH(n.left.right) {
			n.left = rotLeft(n.left)
		}
		return rotRight(n)
	}
	if bf < -1 {
		if nodeH(n.right.right) < nodeH(n.right.left) {
			n.right = rotRight(n.right)
		}
		return rotLeft(n)
	}
	return n
}

func insertAvl(n *avlNode, key, val int64) *avlNode {
	if n == nil {
		return &avlNode{key: key, val: val, h: 1, sz: 1}
	}
	if key < n.key {
		n.left = insertAvl(n.left, key, val)
	} else if key > n.key {
		n.right = insertAvl(n.right, key, val)
	} else {
		n.val = val
		return n
	}
	return rebalanceAvl(n)
}

func countLeAvl(n *avlNode, bound int64) int {
	total := 0
	for n != nil {
		if n.key <= bound {
			total += nodeSz(n.left) + 1
			n = n.right
		} else {
			n = n.left
		}
	}
	return total
}

func (m *OrderedMap) Len() int { return nodeSz(m.root) }

// Put computes AVL-balanced insertion or update of key->val.
// Takes: 64-bit key and val. Assumes: receiver initialized. Returns: none.
func (m *OrderedMap) Put(key, val int64) { m.root = insertAvl(m.root, key, val) }

// Get computes O(log N) key lookup.
// Takes: 64-bit key. Assumes: receiver initialized. Returns: value and found flag.
func (m *OrderedMap) Get(key int64) (int64, bool) {
	cur := m.root
	for cur != nil {
		if key < cur.key {
			cur = cur.left
		} else if key > cur.key {
			cur = cur.right
		} else {
			return cur.val, true
		}
	}
	return 0, false
}

// RangeCount computes O(log N) count of keys in inclusive [lo, hi].
// Takes: bounds lo and hi. Assumes: receiver initialized. Returns: integer count.
func (m *OrderedMap) RangeCount(lo, hi int64) int {
	if m.root == nil || lo > hi {
		return 0
	}
	up := countLeAvl(m.root, hi)
	if lo == math.MinInt64 {
		return up
	}
	return up - countLeAvl(m.root, lo-1)
}

func (m *OrderedMap) Height() int {
	if m.root == nil {
		return 0
	}
	return m.root.h - 1
}
""".strip() + "\n"

_MAP_GO_HARNESS = r"""
package main

import (
	"fmt"
	"os"
)

func must(cond bool, msg string) {
	if !cond {
		fmt.Fprintln(os.Stderr, "FAIL:", msg)
		os.Exit(1)
	}
}

func main() {
	m := NewOrderedMap()
	must(m.Len() == 0 && m.Height() == 0, "empty")
	m.Put(5000000000, 11)
	must(m.Len() == 1 && m.Height() == 0, "one")
	m.Put(5000000000, 22)
	v, ok := m.Get(5000000000)
	must(m.Len() == 1 && ok && v == 22, "upd")

	big := NewOrderedMap()
	for i := int64(0); i < 10000; i++ {
		big.Put(i*1000000-5000000000, i*7)
	}
	v, ok = big.Get(0)
	must(big.Len() == 10000 && big.Height() <= 20 && ok && v == 5000*7, "big")
	must(big.RangeCount(0, 999000000) == 1000 && big.RangeCount(10, 5) == 0, "range")
	fmt.Println("OK")
}
""".strip() + "\n"

_MAP_PY_IFACE = r"""
class OrderedMap:
    def __init__(self) -> None: ...
    def __len__(self) -> int: ...
    def put(self, key: int, val: int) -> None: ...      # Keep O(log N) height even on sorted inserts
    def get(self, key: int) -> int | None: ...
    def range_count(self, lo: int, hi: int) -> int: ... # Count keys in inclusive [lo, hi]
    def height(self) -> int: ...                        # Height in edges (0 for empty or 1-node tree)
""".strip() + "\n"

_MAP_PY_REF = r'''
class _Node:
    __slots__ = ("key", "val", "h", "sz", "left", "right")

    def __init__(self, key: int, val: int) -> None:
        self.key = key
        self.val = val
        self.h = 1
        self.sz = 1
        self.left: _Node | None = None
        self.right: _Node | None = None


def _h(n: _Node | None) -> int:
    return n.h if n is not None else 0


def _sz(n: _Node | None) -> int:
    return n.sz if n is not None else 0


def _pull(n: _Node) -> None:
    lh, rh = _h(n.left), _h(n.right)
    n.h = 1 + (lh if lh > rh else rh)
    n.sz = 1 + _sz(n.left) + _sz(n.right)


def _rot_right(y: _Node) -> _Node:
    x = y.left
    assert x is not None
    y.left = x.right
    x.right = y
    _pull(y)
    _pull(x)
    return x


def _rot_left(x: _Node) -> _Node:
    y = x.right
    assert y is not None
    x.right = y.left
    y.left = x
    _pull(x)
    _pull(y)
    return y


def _rebalance(n: _Node) -> _Node:
    _pull(n)
    bf = _h(n.left) - _h(n.right)
    if bf > 1:
        assert n.left is not None
        if _h(n.left.left) < _h(n.left.right):
            n.left = _rot_left(n.left)
        return _rot_right(n)
    if bf < -1:
        assert n.right is not None
        if _h(n.right.right) < _h(n.right.left):
            n.right = _rot_right(n.right)
        return _rot_left(n)
    return n


def _insert(n: _Node | None, key: int, val: int) -> _Node:
    if n is None:
        return _Node(key, val)
    if key < n.key:
        n.left = _insert(n.left, key, val)
    elif key > n.key:
        n.right = _insert(n.right, key, val)
    else:
        n.val = val
        return n
    return _rebalance(n)


def _count_le(n: _Node | None, bound: int) -> int:
    total = 0
    while n is not None:
        if n.key <= bound:
            total += _sz(n.left) + 1
            n = n.right
        else:
            n = n.left
    return total


class OrderedMap:
    """Self-balancing AVL ordered map supporting O(log N) lookups and range counts."""

    def __init__(self) -> None:
        self._root: _Node | None = None

    def __len__(self) -> int:
        return _sz(self._root)

    def put(self, key: int, val: int) -> None:
        """Computes: inserts or updates key->val while maintaining AVL balance.
        Takes: integer key and val.
        Assumes: comparable keys.
        Returns: None.
        """
        self._root = _insert(self._root, key, val)

    def get(self, key: int) -> int | None:
        """Computes: O(log N) key lookup.
        Takes: integer key.
        Assumes: comparable keys.
        Returns: stored value or None.
        """
        cur = self._root
        while cur is not None:
            if key < cur.key:
                cur = cur.left
            elif key > cur.key:
                cur = cur.right
            else:
                return cur.val
        return None

    def range_count(self, lo: int, hi: int) -> int:
        """Computes: O(log N) count of stored keys in inclusive [lo, hi].
        Takes: lo and hi integer bounds.
        Assumes: comparable bounds.
        Returns: integer count.
        """
        if self._root is None or lo > hi:
            return 0
        return _count_le(self._root, hi) - _count_le(self._root, lo - 1)

    def height(self) -> int:
        """Computes: tree height in edges (0 for empty or 1-node tree).
        Takes: self.
        Assumes: valid AVL tree.
        Returns: non-negative edge height.
        """
        return 0 if self._root is None else self._root.h - 1
'''.strip() + "\n"

_MAP_PY_HARNESS = r"""
import candidate
OrderedMap = candidate.OrderedMap
m = OrderedMap()
assert len(m) == 0 and m.height() == 0
m.put(5_000_000_000, 11)
assert len(m) == 1 and m.height() == 0
m.put(5_000_000_000, 22)
assert len(m) == 1 and m.get(5_000_000_000) == 22

big = OrderedMap()
for i in range(6000):
    big.put(i * 1_000_000 - 3_000_000_000, i * 7)
assert len(big) == 6000 and big.height() <= 19
assert big.get(0) == 3000 * 7
assert big.range_count(0, 999_000_000) == 1000 and big.range_count(10, 5) == 0
print("OK")
""".strip() + "\n"


# ===========================================================================
# Held-Out Module 6: expr_tokenizer — Safe 64-bit Arithmetic Expression Eval
# ===========================================================================

_EXPR_H = r"""
#ifndef EXPREVAL_H
#define EXPREVAL_H

#include <stdint.h>

typedef enum {
    EXPR_OK = 0,
    EXPR_ERR_SYNTAX = 1,
    EXPR_ERR_DIVZERO = 2
} ExprStatus;

/* Evaluate integer expression with +, -, *, / (trunc toward zero), unary +/-, and parentheses.
 * Write result to *out when returning EXPR_OK; reject malformed input without UB. */
ExprStatus expr_eval(const char *src, int64_t *out);

#endif
""".strip() + "\n"

_EXPR_C_REF = r"""
#include "expreval.h"

#include <ctype.h>
#include <stddef.h>

typedef struct {
    const char *p;
    ExprStatus err;
} Parser;

static void skip_ws(Parser *ps) {
    while (*ps->p && isspace((unsigned char)*ps->p)) ps->p++;
}

static int64_t parse_expr(Parser *ps);

static int64_t parse_factor(Parser *ps) {
    skip_ws(ps);
    if (ps->err != EXPR_OK) return 0;
    if (*ps->p == '+') {
        ps->p++;
        return parse_factor(ps);
    }
    if (*ps->p == '-') {
        ps->p++;
        return -parse_factor(ps);
    }
    if (*ps->p == '(') {
        ps->p++;
        int64_t v = parse_expr(ps);
        skip_ws(ps);
        if (ps->err == EXPR_OK && *ps->p == ')') {
            ps->p++;
            return v;
        }
        if (ps->err == EXPR_OK) ps->err = EXPR_ERR_SYNTAX;
        return 0;
    }
    if (!isdigit((unsigned char)*ps->p)) {
        ps->err = EXPR_ERR_SYNTAX;
        return 0;
    }
    uint64_t acc = 0;
    while (isdigit((unsigned char)*ps->p)) {
        acc = acc * 10u + (uint64_t)(*ps->p - '0');
        ps->p++;
    }
    return (int64_t)acc;
}

static int64_t parse_term(Parser *ps) {
    int64_t lhs = parse_factor(ps);
    while (ps->err == EXPR_OK) {
        skip_ws(ps);
        char op = *ps->p;
        if (op != '*' && op != '/') break;
        ps->p++;
        int64_t rhs = parse_factor(ps);
        if (ps->err != EXPR_OK) return 0;
        if (op == '*') {
            lhs *= rhs;
        } else {
            if (rhs == 0) {
                ps->err = EXPR_ERR_DIVZERO;
                return 0;
            }
            lhs /= rhs;
        }
    }
    return lhs;
}

static int64_t parse_expr(Parser *ps) {
    int64_t lhs = parse_term(ps);
    while (ps->err == EXPR_OK) {
        skip_ws(ps);
        char op = *ps->p;
        if (op != '+' && op != '-') break;
        ps->p++;
        int64_t rhs = parse_term(ps);
        if (ps->err != EXPR_OK) return 0;
        lhs = (op == '+') ? (lhs + rhs) : (lhs - rhs);
    }
    return lhs;
}

/**
 * Computes: parses and evaluates a 64-bit integer arithmetic expression with standard precedence.
 * Takes: NUL-terminated string src and output pointer out.
 * Assumes: src may be null or malformed; out is valid when non-null.
 * Returns: EXPR_OK, EXPR_ERR_SYNTAX, or EXPR_ERR_DIVZERO.
 */
ExprStatus expr_eval(const char *src, int64_t *out) {
    if (!src || !out) return EXPR_ERR_SYNTAX;
    Parser ps = {src, EXPR_OK};
    int64_t v = parse_expr(&ps);
    skip_ws(&ps);
    if (ps.err == EXPR_OK && *ps.p != '\0') ps.err = EXPR_ERR_SYNTAX;
    if (ps.err == EXPR_OK) *out = v;
    return ps.err;
}
""".strip() + "\n"

_EXPR_C_HARNESS = r"""
#include "expreval.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    int64_t v = 0;
    assert(expr_eval("1 + 2 * 3", &v) == EXPR_OK && v == 7);
    assert(expr_eval("(1 + 2) * (10 - 4) / 3", &v) == EXPR_OK && v == 6);
    assert(expr_eval("-7 / 2", &v) == EXPR_OK && v == -3);
    assert(expr_eval("5000000000 * 3 - 10000000000", &v) == EXPR_OK && v == 5000000000LL);
    assert(expr_eval("--5 + +3", &v) == EXPR_OK && v == 8);
    assert(expr_eval("10 / (3 - 3)", &v) == EXPR_ERR_DIVZERO);
    assert(expr_eval("", &v) == EXPR_ERR_SYNTAX);
    assert(expr_eval("1 + * 2", &v) == EXPR_ERR_SYNTAX);
    assert(expr_eval("(1 + 2", &v) == EXPR_ERR_SYNTAX);
    assert(expr_eval("1 + 2)", &v) == EXPR_ERR_SYNTAX);
    puts("OK");
    return 0;
}
""".strip() + "\n"

_EXPR_HPP = r"""
#pragma once

#include <cstdint>
#include <string_view>

enum class ExprStatus { Ok = 0, SyntaxError = 1, DivZero = 2 };

struct ExprResult {
    ExprStatus status;
    std::int64_t value;
};

/* Evaluate integer expression (+, -, *, / trunc-toward-zero, unary +/-, parens). */
ExprResult expr_eval(std::string_view src);
""".strip() + "\n"

_EXPR_CPP_REF = r"""
#include "expreval.hpp"

#include <cctype>

namespace {

struct Parser {
    std::string_view s;
    std::size_t pos = 0;
    ExprStatus err = ExprStatus::Ok;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    std::int64_t parse_factor() {
        skip_ws();
        if (err != ExprStatus::Ok || pos >= s.size()) {
            if (err == ExprStatus::Ok) err = ExprStatus::SyntaxError;
            return 0;
        }
        if (s[pos] == '+') { ++pos; return parse_factor(); }
        if (s[pos] == '-') { ++pos; return -parse_factor(); }
        if (s[pos] == '(') {
            ++pos;
            std::int64_t v = parse_expr();
            skip_ws();
            if (err == ExprStatus::Ok && pos < s.size() && s[pos] == ')') {
                ++pos;
                return v;
            }
            if (err == ExprStatus::Ok) err = ExprStatus::SyntaxError;
            return 0;
        }
        if (!std::isdigit(static_cast<unsigned char>(s[pos]))) {
            err = ExprStatus::SyntaxError;
            return 0;
        }
        std::uint64_t acc = 0;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            acc = acc * 10u + static_cast<std::uint64_t>(s[pos] - '0');
            ++pos;
        }
        return static_cast<std::int64_t>(acc);
    }

    std::int64_t parse_term() {
        std::int64_t lhs = parse_factor();
        while (err == ExprStatus::Ok) {
            skip_ws();
            if (pos >= s.size() || (s[pos] != '*' && s[pos] != '/')) break;
            char op = s[pos++];
            std::int64_t rhs = parse_factor();
            if (err != ExprStatus::Ok) return 0;
            if (op == '*') {
                lhs *= rhs;
            } else {
                if (rhs == 0) {
                    err = ExprStatus::DivZero;
                    return 0;
                }
                lhs /= rhs;
            }
        }
        return lhs;
    }

    std::int64_t parse_expr() {
        std::int64_t lhs = parse_term();
        while (err == ExprStatus::Ok) {
            skip_ws();
            if (pos >= s.size() || (s[pos] != '+' && s[pos] != '-')) break;
            char op = s[pos++];
            std::int64_t rhs = parse_term();
            if (err != ExprStatus::Ok) return 0;
            lhs = (op == '+') ? (lhs + rhs) : (lhs - rhs);
        }
        return lhs;
    }
};

}  // namespace

/**
 * Computes: evaluates a 64-bit integer arithmetic expression with precedence and error status.
 * Takes: string_view src.
 * Assumes: arbitrary UTF-8/ASCII text.
 * Returns: ExprResult{status, value}.
 */
ExprResult expr_eval(std::string_view src) {
    Parser ps{src, 0, ExprStatus::Ok};
    std::int64_t v = ps.parse_expr();
    ps.skip_ws();
    if (ps.err == ExprStatus::Ok && ps.pos != src.size()) ps.err = ExprStatus::SyntaxError;
    return ExprResult{ps.err, ps.err == ExprStatus::Ok ? v : 0};
}
""".strip() + "\n"

_EXPR_CPP_HARNESS = r"""
#include "expreval.hpp"
#include <cassert>
#include <iostream>

int main() {
    auto r1 = expr_eval("1 + 2 * 3");
    assert(r1.status == ExprStatus::Ok && r1.value == 7);
    auto r2 = expr_eval("(1 + 2) * (10 - 4) / 3");
    assert(r2.status == ExprStatus::Ok && r2.value == 6);
    auto r3 = expr_eval("-7 / 2");
    assert(r3.status == ExprStatus::Ok && r3.value == -3);
    auto r4 = expr_eval("5000000000 * 3 - 10000000000");
    assert(r4.status == ExprStatus::Ok && r4.value == 5000000000LL);
    assert(expr_eval("--5 + +3").value == 8);
    assert(expr_eval("10 / (3 - 3)").status == ExprStatus::DivZero);
    assert(expr_eval("").status == ExprStatus::SyntaxError);
    assert(expr_eval("1 + * 2").status == ExprStatus::SyntaxError);
    assert(expr_eval("(1 + 2").status == ExprStatus::SyntaxError);
    assert(expr_eval("1 + 2)").status == ExprStatus::SyntaxError);
    std::cout << "OK\n";
    return 0;
}
""".strip() + "\n"

_EXPR_RS_IFACE = r"""
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ExprError {
    Syntax,
    DivZero,
}

/// Evaluate integer expression (+, -, *, / trunc-toward-zero, unary +/-, parens).
pub fn expr_eval(src: &str) -> Result<i64, ExprError>;
""".strip() + "\n"

_EXPR_RS_REF = r"""
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ExprError {
    Syntax,
    DivZero,
}

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_factor(&mut self) -> Result<i64, ExprError> {
        self.skip_ws();
        if self.pos >= self.b.len() {
            return Err(ExprError::Syntax);
        }
        match self.b[self.pos] {
            b'+' => { self.pos += 1; self.parse_factor() }
            b'-' => { self.pos += 1; Ok(-self.parse_factor()?) }
            b'(' => {
                self.pos += 1;
                let v = self.parse_expr()?;
                self.skip_ws();
                if self.pos >= self.b.len() || self.b[self.pos] != b')' {
                    return Err(ExprError::Syntax);
                }
                self.pos += 1;
                Ok(v)
            }
            c if c.is_ascii_digit() => {
                let mut acc: u64 = 0;
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    acc = acc.wrapping_mul(10).wrapping_add((self.b[self.pos] - b'0') as u64);
                    self.pos += 1;
                }
                Ok(acc as i64)
            }
            _ => Err(ExprError::Syntax),
        }
    }

    fn parse_term(&mut self) -> Result<i64, ExprError> {
        let mut lhs = self.parse_factor()?;
        loop {
            self.skip_ws();
            if self.pos >= self.b.len() || (self.b[self.pos] != b'*' && self.b[self.pos] != b'/') {
                break;
            }
            let op = self.b[self.pos];
            self.pos += 1;
            let rhs = self.parse_factor()?;
            if op == b'*' {
                lhs = lhs.wrapping_mul(rhs);
            } else {
                if rhs == 0 {
                    return Err(ExprError::DivZero);
                }
                lhs /= rhs;
            }
        }
        Ok(lhs)
    }

    fn parse_expr(&mut self) -> Result<i64, ExprError> {
        let mut lhs = self.parse_term()?;
        loop {
            self.skip_ws();
            if self.pos >= self.b.len() || (self.b[self.pos] != b'+' && self.b[self.pos] != b'-') {
                break;
            }
            let op = self.b[self.pos];
            self.pos += 1;
            let rhs = self.parse_term()?;
            lhs = if op == b'+' { lhs.wrapping_add(rhs) } else { lhs.wrapping_sub(rhs) };
        }
        Ok(lhs)
    }
}

/// Computes: parses and evaluates a 64-bit integer arithmetic expression safely.
/// Takes: string slice src.
/// Assumes: arbitrary string input.
/// Returns: Result<i64, ExprError>.
pub fn expr_eval(src: &str) -> Result<i64, ExprError> {
    let mut ps = Parser { b: src.as_bytes(), pos: 0 };
    let v = ps.parse_expr()?;
    ps.skip_ws();
    if ps.pos != ps.b.len() {
        return Err(ExprError::Syntax);
    }
    Ok(v)
}
""".strip() + "\n"

_EXPR_RS_HARNESS = r"""
mod candidate;
use candidate::{expr_eval, ExprError};

fn main() {
    assert_eq!(expr_eval("1 + 2 * 3"), Ok(7));
    assert_eq!(expr_eval("(1 + 2) * (10 - 4) / 3"), Ok(6));
    assert_eq!(expr_eval("-7 / 2"), Ok(-3));
    assert_eq!(expr_eval("5000000000 * 3 - 10000000000"), Ok(5_000_000_000));
    assert_eq!(expr_eval("--5 + +3"), Ok(8));
    assert_eq!(expr_eval("10 / (3 - 3)"), Err(ExprError::DivZero));
    assert_eq!(expr_eval(""), Err(ExprError::Syntax));
    assert_eq!(expr_eval("1 + * 2"), Err(ExprError::Syntax));
    assert_eq!(expr_eval("(1 + 2"), Err(ExprError::Syntax));
    assert_eq!(expr_eval("1 + 2)"), Err(ExprError::Syntax));
    println!("OK");
}
""".strip() + "\n"

_EXPR_GO_IFACE = r"""
package main

import "errors"

// Sentinel errors (re-declare these exact names in candidate.go; do NOT define func main).
var (
	ErrSyntax  = errors.New("syntax error")
	ErrDivZero = errors.New("division by zero")
)

func ExprEval(src string) (int64, error)
""".strip() + "\n"

_EXPR_GO_REF = r"""
package main

import "errors"

var (
	ErrSyntax  = errors.New("syntax error")
	ErrDivZero = errors.New("division by zero")
)

type exprParser struct {
	s   string
	pos int
}

func (p *exprParser) skipWS() {
	for p.pos < len(p.s) && (p.s[p.pos] == ' ' || p.s[p.pos] == '\t' || p.s[p.pos] == '\n' || p.s[p.pos] == '\r') {
		p.pos++
	}
}

func (p *exprParser) factor() (int64, error) {
	p.skipWS()
	if p.pos >= len(p.s) {
		return 0, ErrSyntax
	}
	switch p.s[p.pos] {
	case '+':
		p.pos++
		return p.factor()
	case '-':
		p.pos++
		v, err := p.factor()
		return -v, err
	case '(':
		p.pos++
		v, err := p.expr()
		if err != nil {
			return 0, err
		}
		p.skipWS()
		if p.pos >= len(p.s) || p.s[p.pos] != ')' {
			return 0, ErrSyntax
		}
		p.pos++
		return v, nil
	}
	if p.s[p.pos] < '0' || p.s[p.pos] > '9' {
		return 0, ErrSyntax
	}
	var acc int64
	for p.pos < len(p.s) && p.s[p.pos] >= '0' && p.s[p.pos] <= '9' {
		acc = acc*10 + int64(p.s[p.pos]-'0')
		p.pos++
	}
	return acc, nil
}

func (p *exprParser) term() (int64, error) {
	lhs, err := p.factor()
	if err != nil {
		return 0, err
	}
	for {
		p.skipWS()
		if p.pos >= len(p.s) || (p.s[p.pos] != '*' && p.s[p.pos] != '/') {
			return lhs, nil
		}
		op := p.s[p.pos]
		p.pos++
		rhs, err := p.factor()
		if err != nil {
			return 0, err
		}
		if op == '*' {
			lhs *= rhs
		} else {
			if rhs == 0 {
				return 0, ErrDivZero
			}
			lhs /= rhs
		}
	}
}

func (p *exprParser) expr() (int64, error) {
	lhs, err := p.term()
	if err != nil {
		return 0, err
	}
	for {
		p.skipWS()
		if p.pos >= len(p.s) || (p.s[p.pos] != '+' && p.s[p.pos] != '-') {
			return lhs, nil
		}
		op := p.s[p.pos]
		p.pos++
		rhs, err := p.term()
		if err != nil {
			return 0, err
		}
		if op == '+' {
			lhs += rhs
		} else {
			lhs -= rhs
		}
	}
}

// ExprEval computes a 64-bit integer arithmetic expression with precedence and safe error reporting.
// Takes: input string src. Assumes: arbitrary string. Returns: int64 value or ErrSyntax/ErrDivZero.
func ExprEval(src string) (int64, error) {
	p := &exprParser{s: src}
	v, err := p.expr()
	if err != nil {
		return 0, err
	}
	p.skipWS()
	if p.pos != len(p.s) {
		return 0, ErrSyntax
	}
	return v, nil
}
""".strip() + "\n"

_EXPR_GO_HARNESS = r"""
package main

import (
	"errors"
	"fmt"
	"os"
)

func must(cond bool, msg string) {
	if !cond {
		fmt.Fprintln(os.Stderr, "FAIL:", msg)
		os.Exit(1)
	}
}

func main() {
	v, err := ExprEval("1 + 2 * 3")
	must(err == nil && v == 7, "p1")
	v, err = ExprEval("(1 + 2) * (10 - 4) / 3")
	must(err == nil && v == 6, "p2")
	v, err = ExprEval("-7 / 2")
	must(err == nil && v == -3, "trunc")
	v, err = ExprEval("5000000000 * 3 - 10000000000")
	must(err == nil && v == 5000000000, "64bit")
	v, err = ExprEval("--5 + +3")
	must(err == nil && v == 8, "unary")
	_, err = ExprEval("10 / (3 - 3)")
	must(errors.Is(err, ErrDivZero), "div0")
	for _, bad := range []string{"", "1 + * 2", "(1 + 2", "1 + 2)"} {
		_, err = ExprEval(bad)
		must(errors.Is(err, ErrSyntax), "syn:"+bad)
	}
	fmt.Println("OK")
}
""".strip() + "\n"

_EXPR_PY_IFACE = r"""
# Evaluate integer expression (+, -, *, / trunc-toward-zero, unary +/-, parens).
# Raise ZeroDivisionError on division by zero and ValueError on malformed syntax.
def expr_eval(src: str) -> int: ...
""".strip() + "\n"

_EXPR_PY_REF = r'''
class _Parser:
    def __init__(self, src: str) -> None:
        self.s = src
        self.pos = 0

    def _skip_ws(self) -> None:
        while self.pos < len(self.s) and self.s[self.pos].isspace():
            self.pos += 1

    def factor(self) -> int:
        self._skip_ws()
        if self.pos >= len(self.s):
            raise ValueError("unexpected end of input")
        ch = self.s[self.pos]
        if ch == "+":
            self.pos += 1
            return self.factor()
        if ch == "-":
            self.pos += 1
            return -self.factor()
        if ch == "(":
            self.pos += 1
            val = self.expr()
            self._skip_ws()
            if self.pos >= len(self.s) or self.s[self.pos] != ")":
                raise ValueError("missing closing paren")
            self.pos += 1
            return val
        if not ch.isdigit():
            raise ValueError(f"unexpected char {ch!r}")
        start = self.pos
        while self.pos < len(self.s) and self.s[self.pos].isdigit():
            self.pos += 1
        return int(self.s[start : self.pos])

    def term(self) -> int:
        lhs = self.factor()
        while True:
            self._skip_ws()
            if self.pos >= len(self.s) or self.s[self.pos] not in ("*", "/"):
                return lhs
            op = self.s[self.pos]
            self.pos += 1
            rhs = self.factor()
            if op == "*":
                lhs *= rhs
            else:
                if rhs == 0:
                    raise ZeroDivisionError("division by zero")
                lhs = int(lhs / rhs) if (lhs < 0) ^ (rhs < 0) else lhs // rhs

    def expr(self) -> int:
        lhs = self.term()
        while True:
            self._skip_ws()
            if self.pos >= len(self.s) or self.s[self.pos] not in ("+", "-"):
                return lhs
            op = self.s[self.pos]
            self.pos += 1
            rhs = self.term()
            lhs = lhs + rhs if op == "+" else lhs - rhs


def expr_eval(src: str) -> int:
    """Computes: evaluates an integer arithmetic expression with truncation-toward-zero division.
    Takes: string src.
    Assumes: arbitrary string input (do not use eval).
    Returns: integer result, or raises ValueError/ZeroDivisionError.
    """
    p = _Parser(src)
    val = p.expr()
    p._skip_ws()
    if p.pos != len(p.s):
        raise ValueError("trailing characters")
    return val
'''.strip() + "\n"

_EXPR_PY_HARNESS = r"""
import candidate
assert candidate.expr_eval("1 + 2 * 3") == 7
assert candidate.expr_eval("(1 + 2) * (10 - 4) / 3") == 6
assert candidate.expr_eval("-7 / 2") == -3
assert candidate.expr_eval("5000000000 * 3 - 10000000000") == 5_000_000_000
assert candidate.expr_eval("--5 + +3") == 8
try:
    candidate.expr_eval("10 / (3 - 3)")
    raise AssertionError("div0")
except ZeroDivisionError:
    pass
for bad in ("", "1 + * 2", "(1 + 2", "1 + 2)"):
    try:
        candidate.expr_eval(bad)
        raise AssertionError(f"bad:{bad}")
    except ValueError:
        pass
print("OK")
""".strip() + "\n"


HELDOUT_INTERFACE_TASKS: dict[str, InterfaceTaskSpec] = {
    "fixed_arena": InterfaceTaskSpec(
        task_id="fixed_arena",
        split="heldout",
        title="O(1) Generational Slot Pool Allocator",
        ticket=(
            "Implement the fixed-capacity generational slot pool declared below with O(1) alloc and free. "
            "Freeing a slot must bump its generation so stale handles and double-frees are rejected even after the slot is reused."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "slotpool.h", _POOL_H, "test_main.c", _POOL_C_HARNESS, _POOL_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "slotpool.hpp", _POOL_HPP, "test_main.cpp", _POOL_CPP_HARNESS, _POOL_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _POOL_RS_IFACE, "test_main.rs", _POOL_RS_HARNESS, _POOL_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _POOL_GO_IFACE, "harness_main.go", _POOL_GO_HARNESS, _POOL_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _POOL_PY_IFACE, "harness.py", _POOL_PY_HARNESS, _POOL_PY_REF),
        },
    ),
    "ordered_bst": InterfaceTaskSpec(
        task_id="ordered_bst",
        split="heldout",
        title="Self-Balancing Ordered 64-bit Map",
        ticket=(
            "Implement the self-balancing ordered 64-bit map declared below. "
            "Ascending sorted inserts must remain O(log N) balanced, and range queries must count keys in inclusive [lo, hi]."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "orderedmap.h", _MAP_H, "test_main.c", _MAP_C_HARNESS, _MAP_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "orderedmap.hpp", _MAP_HPP, "test_main.cpp", _MAP_CPP_HARNESS, _MAP_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _MAP_RS_IFACE, "test_main.rs", _MAP_RS_HARNESS, _MAP_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _MAP_GO_IFACE, "harness_main.go", _MAP_GO_HARNESS, _MAP_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _MAP_PY_IFACE, "harness.py", _MAP_PY_HARNESS, _MAP_PY_REF),
        },
    ),
    "expr_tokenizer": InterfaceTaskSpec(
        task_id="expr_tokenizer",
        split="heldout",
        title="Safe 64-bit Arithmetic Expression Evaluator",
        ticket=(
            "Implement the integer arithmetic expression evaluator declared below supporting +, -, *, / (truncating toward zero), "
            "unary +/-, and parentheses. Reject division by zero and malformed syntax cleanly without undefined behavior."
        ),
        bundles={
            "c": LangInterfaceBundle("c", "candidate.c", "expreval.h", _EXPR_H, "test_main.c", _EXPR_C_HARNESS, _EXPR_C_REF),
            "cpp": LangInterfaceBundle("cpp", "candidate.cpp", "expreval.hpp", _EXPR_HPP, "test_main.cpp", _EXPR_CPP_HARNESS, _EXPR_CPP_REF),
            "rust": LangInterfaceBundle("rust", "candidate.rs", None, _EXPR_RS_IFACE, "test_main.rs", _EXPR_RS_HARNESS, _EXPR_RS_REF),
            "go": LangInterfaceBundle("go", "candidate.go", None, _EXPR_GO_IFACE, "harness_main.go", _EXPR_GO_HARNESS, _EXPR_GO_REF),
            "python": LangInterfaceBundle("python", "candidate.py", None, _EXPR_PY_IFACE, "harness.py", _EXPR_PY_HARNESS, _EXPR_PY_REF),
        },
    ),
}


def register_heldout_interface_tasks() -> None:
    INTERFACE_CATALOG.update(HELDOUT_INTERFACE_TASKS)


register_heldout_interface_tasks()

__all__ = ["HELDOUT_INTERFACE_TASKS", "register_heldout_interface_tasks"]
